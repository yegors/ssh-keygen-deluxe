mod keyfile;
mod search;

use clap::{Arg, ArgAction, Command};
use ed25519_dalek::SigningKey;
use search::Matcher;
use ssh_key::private::{Ed25519Keypair, Ed25519PrivateKey};
use ssh_key::public::Ed25519PublicKey;
use ssh_key::rand_core::OsRng;
use ssh_key::{HashAlg, LineEnding, PrivateKey};
use std::error::Error;
use std::io::{self, BufRead, IsTerminal, Write};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::thread;
use std::time::{Duration, Instant};
use zeroize::Zeroizing;

struct Options {
    target: String,
    case_insensitive: bool,
    output: PathBuf,
    force: bool,
    passphrase: bool,
    threads: usize,
}

fn parse_args() -> Options {
    let default_threads = thread::available_parallelism().map_or(1, |n| n.get());
    let matches = Command::new("ssh-keygen")
        .version(env!("CARGO_PKG_VERSION"))
        .about("Generate SSH Ed25519 keys whose public key contains a chosen sequence")
        .arg(
            Arg::new("ci")
                .long("ci")
                .help("Case-insensitive search")
                .action(ArgAction::SetTrue),
        )
        .arg(
            Arg::new("output")
                .short('o')
                .long("output")
                .value_name("PATH")
                .help("Private key file; the public key goes to PATH.pub")
                .default_value("id_ed25519"),
        )
        .arg(
            Arg::new("force")
                .short('f')
                .long("force")
                .help("Overwrite existing key files")
                .action(ArgAction::SetTrue),
        )
        .arg(
            Arg::new("passphrase")
                .short('p')
                .long("passphrase")
                .help("Prompt for a passphrase and encrypt the private key")
                .action(ArgAction::SetTrue),
        )
        .arg(
            Arg::new("threads")
                .short('j')
                .long("threads")
                .value_name("N")
                .help("Number of worker threads [default: all CPU threads]")
                .value_parser(clap::value_parser!(usize)),
        )
        .arg(
            Arg::new("target")
                .help("Sequence to search for in the public key (A-Z a-z 0-9 + /)")
                .required(true)
                .index(1),
        )
        .get_matches();

    Options {
        target: matches.get_one::<String>("target").unwrap().clone(),
        case_insensitive: matches.get_flag("ci"),
        output: PathBuf::from(matches.get_one::<String>("output").unwrap()),
        force: matches.get_flag("force"),
        passphrase: matches.get_flag("passphrase"),
        threads: matches
            .get_one::<usize>("threads")
            .copied()
            .unwrap_or(default_threads),
    }
}

/// Asks for a passphrase without echoing it. When stdin is not a terminal
/// (for example when piped from a script) one line is read from it.
fn read_passphrase() -> Result<Zeroizing<String>, Box<dyn Error>> {
    let passphrase = if io::stdin().is_terminal() {
        let first = Zeroizing::new(rpassword::prompt_password("Enter passphrase: ")?);
        let second = Zeroizing::new(rpassword::prompt_password("Enter same passphrase again: ")?);
        if *first != *second {
            return Err("passphrases do not match".into());
        }
        first
    } else {
        let mut line = Zeroizing::new(String::new());
        io::stdin().lock().read_line(&mut line)?;
        Zeroizing::new(line.trim_end_matches(['\r', '\n']).to_owned())
    };
    if passphrase.is_empty() {
        return Err("passphrase cannot be empty".into());
    }
    Ok(passphrase)
}

fn format_count(n: f64) -> String {
    if n >= 1e12 {
        format!("{:.1} trillion", n / 1e12)
    } else if n >= 1e9 {
        format!("{:.1} billion", n / 1e9)
    } else if n >= 1e6 {
        format!("{:.1} million", n / 1e6)
    } else {
        format!("{n:.0}")
    }
}

/// Prints the attempt rate until `stop` is set. On a terminal it redraws one
/// line every second; otherwise it prints a line every 10 seconds so that logs
/// stay readable.
fn display_progress(total: &AtomicU64, stop: &AtomicBool) {
    let tty = io::stdout().is_terminal();
    let interval = Duration::from_secs(if tty { 1 } else { 10 });
    let start = Instant::now();
    let (mut last, mut last_time) = (0u64, start);
    let mut printed = false;

    'outer: loop {
        // Sleep in short slices so the thread exits promptly once a key is found.
        let wake = Instant::now() + interval;
        while Instant::now() < wake {
            if stop.load(Ordering::Relaxed) {
                break 'outer;
            }
            thread::sleep(Duration::from_millis(50));
        }

        let now = Instant::now();
        let current = total.load(Ordering::Relaxed);
        let rate = (current - last) as f64 / now.duration_since(last_time).as_secs_f64();
        let elapsed = now.duration_since(start);
        let average = current as f64 / elapsed.as_secs_f64();
        let line = format!(
            "Attempts: {} | Rate: {:.0}/s | Avg: {:.0}/s | Elapsed: {}m{:02}s",
            current,
            rate,
            average,
            elapsed.as_secs() / 60,
            elapsed.as_secs() % 60
        );
        if tty {
            print!("\r{line}");
            let _ = io::stdout().flush();
        } else {
            println!("{line}");
        }
        printed = true;
        (last, last_time) = (current, now);
    }
    if tty && printed {
        println!();
    }
}

struct EncodedKeyPair {
    private_pem: Zeroizing<String>,
    public_line: String,
    fingerprint: String,
}

/// Converts the key to OpenSSH's file formats, encrypting the private key if
/// a passphrase was given (bcrypt-pbkdf + AES-256-CTR, as ssh-keygen does).
fn encode_key_pair(key: &SigningKey, passphrase: Option<&str>) -> ssh_key::Result<EncodedKeyPair> {
    let keypair = Ed25519Keypair {
        public: Ed25519PublicKey(key.verifying_key().to_bytes()),
        private: Ed25519PrivateKey::from_bytes(&key.to_bytes()),
    };
    let private = PrivateKey::new(keypair.into(), "")?;
    let public = private.public_key();
    let mut public_line = public.to_openssh()?;
    public_line.push('\n');
    let fingerprint = public.fingerprint(HashAlg::Sha256).to_string();

    let private_pem = match passphrase {
        Some(passphrase) => private
            .encrypt(&mut OsRng, passphrase)?
            .to_openssh(LineEnding::LF)?,
        None => private.to_openssh(LineEnding::LF)?,
    };
    Ok(EncodedKeyPair {
        private_pem,
        public_line,
        fingerprint,
    })
}

fn public_path_for(private: &std::path::Path) -> PathBuf {
    let mut name = private.as_os_str().to_owned();
    name.push(".pub");
    PathBuf::from(name)
}

fn run() -> Result<(), Box<dyn Error>> {
    let options = parse_args();
    if options.threads == 0 {
        return Err("threads must be at least 1".into());
    }
    let matcher = Matcher::new(&options.target, options.case_insensitive)?;

    let mut private_path = options.output.clone();
    let mut public_path = public_path_for(&private_path);
    if !options.force {
        keyfile::check_not_exists(&[&private_path, &public_path])?;
    }

    // Ask up front: the search may finish hours later with nobody watching.
    let passphrase = if options.passphrase {
        Some(read_passphrase()?)
    } else {
        None
    };

    println!(
        "Searching for ed25519 key containing: {} ({})",
        options.target,
        if options.case_insensitive {
            "case-insensitive"
        } else {
            "case-sensitive"
        }
    );
    println!(
        "Using {} worker threads; expect about {} attempts on average",
        options.threads,
        format_count(matcher.expected_attempts())
    );

    let total = AtomicU64::new(0);
    // Leaked so the Ctrl-C handler, which must be 'static, can share them.
    let stop: &'static AtomicBool = Box::leak(Box::new(AtomicBool::new(false)));
    let interrupted: &'static AtomicBool = Box::leak(Box::new(AtomicBool::new(false)));
    ctrlc::set_handler(move || {
        interrupted.store(true, Ordering::Relaxed);
        stop.store(true, Ordering::Relaxed);
    })?;

    let outcome = thread::scope(|scope| {
        let progress = scope.spawn(|| display_progress(&total, stop));
        let workers: Vec<_> = (0..options.threads)
            .map(|_| scope.spawn(|| search::search(&matcher, &total, stop)))
            .collect();

        let mut found: Option<SigningKey> = None;
        let mut failure: Option<String> = None;
        for worker in workers {
            match worker.join() {
                Ok(Ok(Some(key))) => {
                    found.get_or_insert(key);
                }
                Ok(Ok(None)) => {}
                Ok(Err(e)) => failure = Some(e),
                Err(_) => failure = Some("a worker thread panicked".into()),
            }
            // A failed worker must not leave the others running forever.
            if failure.is_some() {
                stop.store(true, Ordering::Relaxed);
            }
        }
        stop.store(true, Ordering::Relaxed);
        let _ = progress.join();
        match (found, failure) {
            (Some(key), _) => Ok(Some(key)),
            (None, Some(e)) => Err(e),
            (None, None) => Ok(None),
        }
    })?;

    let attempts = total.load(Ordering::Relaxed);
    let Some(key) = outcome else {
        debug_assert!(interrupted.load(Ordering::Relaxed));
        return Err(format!("search interrupted after {attempts} attempts").into());
    };

    let encoded = encode_key_pair(&key, passphrase.as_ref().map(|p| p.as_str()))?;
    println!("\nMatch found after {attempts} attempts!");

    if let Err(e) = keyfile::save_key_pair(
        &private_path,
        &public_path,
        encoded.private_pem.as_bytes(),
        encoded.public_line.as_bytes(),
        options.force,
    ) {
        // Do not throw away the result of a long search because the
        // destination became unusable while it ran.
        eprintln!("Error: {e}");
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_secs());
        let mut name = options.output.as_os_str().to_owned();
        name.push(format!(".recovered-{stamp}"));
        private_path = PathBuf::from(name);
        public_path = public_path_for(&private_path);
        keyfile::save_key_pair(
            &private_path,
            &public_path,
            encoded.private_pem.as_bytes(),
            encoded.public_line.as_bytes(),
            false,
        )
        .map_err(|e| format!("could not save the key anywhere: {e}"))?;
        eprintln!("The key was saved under a different name instead.");
    }

    println!(
        "Keys written to {} and {}",
        private_path.display(),
        public_path.display()
    );
    println!("Public key: {}", encoded.public_line.trim());
    println!("Fingerprint: {}", encoded.fingerprint);
    if passphrase.is_none() {
        println!(
            "Note: the private key is not passphrase-protected. Add one with: ssh-keygen -p -f {}",
            private_path.display()
        );
    }
    Ok(())
}

fn main() {
    if let Err(e) = run() {
        eprintln!("Error: {e}");
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ssh_key::rand_core::RngCore;

    fn random_key() -> SigningKey {
        let mut seed = [0u8; 32];
        OsRng.fill_bytes(&mut seed);
        SigningKey::from_bytes(&seed)
    }

    #[test]
    fn unencrypted_key_round_trips() {
        let key = random_key();
        let encoded = encode_key_pair(&key, None).unwrap();
        assert!(encoded.public_line.ends_with('\n'));
        assert!(encoded
            .public_line
            .starts_with("ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAI"));
        assert!(encoded.fingerprint.starts_with("SHA256:"));

        let parsed = PrivateKey::from_openssh(encoded.private_pem.as_str()).unwrap();
        assert!(!parsed.is_encrypted());
        let pair = parsed.key_data().ed25519().unwrap();
        assert_eq!(pair.private.to_bytes(), key.to_bytes());
        assert_eq!(pair.public.0, key.verifying_key().to_bytes());
    }

    #[test]
    fn encrypted_key_needs_the_passphrase() {
        let key = random_key();
        let encoded = encode_key_pair(&key, Some("correct horse")).unwrap();

        let parsed = PrivateKey::from_openssh(encoded.private_pem.as_str()).unwrap();
        assert!(parsed.is_encrypted());
        assert!(parsed.key_data().ed25519().is_none());
        assert!(parsed.decrypt("wrong").is_err());
        let decrypted = parsed.decrypt("correct horse").unwrap();
        assert_eq!(
            decrypted.key_data().ed25519().unwrap().private.to_bytes(),
            key.to_bytes()
        );
    }

    #[test]
    fn public_path_appends_suffix() {
        assert_eq!(
            public_path_for(std::path::Path::new("dir/my.key")),
            PathBuf::from("dir/my.key.pub")
        );
    }
}
