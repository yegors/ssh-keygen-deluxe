#[cfg(feature = "gpu")]
mod gpu;
mod keyfile;
mod mldsa;
mod search;

use clap::{Arg, ArgAction, Command};
use ed25519_dalek::SigningKey;
use search::{KeyType, Matcher};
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
    key_type: KeyType,
    target: String,
    case_insensitive: bool,
    output: PathBuf,
    force: bool,
    passphrase: bool,
    threads: usize,
    device: String,
    gpus: Option<Vec<usize>>,
}

/// Parses a `--gpus` list such as "0,2".
fn parse_gpu_list(value: &str) -> Result<Vec<usize>, String> {
    let mut list = Vec::new();
    for part in value.split(',') {
        let n: usize = part
            .trim()
            .parse()
            .map_err(|_| format!("{part:?} is not a GPU number"))?;
        if list.contains(&n) {
            return Err(format!("GPU {n} is listed twice"));
        }
        list.push(n);
    }
    Ok(list)
}

#[cfg(not(target_os = "macos"))]
const DEVICE_HELP: &str = "Where to search: auto uses an NVIDIA GPU if one works, else the CPU";
#[cfg(target_os = "macos")]
const DEVICE_HELP: &str = "Where to search: auto uses the GPU (Metal) if it works, else the CPU";
#[cfg(not(target_os = "macos"))]
const GPUS_HELP: &str = "GPUs to use, as numbers from nvidia-smi, e.g. 0,2 [default: all]";
#[cfg(target_os = "macos")]
const GPUS_HELP: &str = "GPUs to use, numbered from 0 in the order Metal lists them [default: all]";

fn parse_args() -> Options {
    let default_threads = thread::available_parallelism().map_or(1, |n| n.get());
    let matches = Command::new("ssh-keygen")
        .version(env!("CARGO_PKG_VERSION"))
        .about("Generate SSH keys whose public key contains a chosen sequence")
        .arg(
            Arg::new("type")
                .short('t')
                .long("type")
                .value_name("TYPE")
                .help("Key type; mldsa44-ed25519 is the post-quantum hybrid of OpenSSH 10.6")
                .value_parser(KeyType::NAMES)
                .default_value(KeyType::Ed25519.name()),
        )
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
                .help("Private key file; the public key goes to PATH.pub [default: id_ed25519 or id_mldsa44_ed25519]"),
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
                .help("Number of worker threads for the CPU search [default: all CPU threads]")
                .value_parser(clap::value_parser!(usize)),
        )
        .arg(
            Arg::new("device")
                .short('d')
                .long("device")
                .value_name("DEVICE")
                .help(DEVICE_HELP)
                .value_parser(["auto", "cpu", "gpu"])
                .default_value("auto"),
        )
        .arg(
            Arg::new("gpus")
                .long("gpus")
                .value_name("LIST")
                .help(GPUS_HELP)
                .value_parser(parse_gpu_list),
        )
        .arg(
            Arg::new("target")
                .help("Sequence to search for in the public key (A-Z a-z 0-9 + /)")
                .required(true)
                .index(1),
        )
        .get_matches();

    let key_type = KeyType::parse(matches.get_one::<String>("type").unwrap())
        .expect("clap only accepts known key types");
    Options {
        key_type,
        target: matches.get_one::<String>("target").unwrap().clone(),
        case_insensitive: matches.get_flag("ci"),
        output: PathBuf::from(
            matches
                .get_one::<String>("output")
                .map_or(key_type.default_output(), |path| path.as_str()),
        ),
        force: matches.get_flag("force"),
        passphrase: matches.get_flag("passphrase"),
        threads: matches
            .get_one::<usize>("threads")
            .copied()
            .unwrap_or(default_threads),
        device: matches.get_one::<String>("device").unwrap().clone(),
        gpus: matches.get_one::<Vec<usize>>("gpus").cloned(),
    }
}

enum Engine {
    Cpu(usize),
    #[cfg(feature = "gpu")]
    Gpu(Vec<gpu::Gpu>),
}

#[cfg(feature = "gpu")]
fn open_gpus(selection: Option<&[usize]>) -> Result<Engine, String> {
    let (gpus, skipped) = gpu::open_gpus(selection)?;
    for reason in skipped {
        eprintln!("Skipping {reason}");
    }
    Ok(Engine::Gpu(gpus))
}

fn select_engine(
    key_type: KeyType,
    device: &str,
    threads: usize,
    gpus: Option<&[usize]>,
) -> Result<Engine, String> {
    if gpus.is_some() && device == "cpu" {
        return Err("--gpus cannot be combined with --device cpu".into());
    }
    // Not every GPU backend can search for every key type; the CPU can.
    #[cfg(feature = "gpu")]
    if key_type == KeyType::Mldsa44Ed25519 && !gpu::SEARCHES_MLDSA {
        if device == "gpu" || gpus.is_some() {
            return Err(format!(
                "this build cannot search for {} keys on the GPU; leave out --device gpu and --gpus to search on the CPU",
                key_type.name()
            ));
        }
        return Ok(Engine::Cpu(threads));
    }
    #[cfg(not(feature = "gpu"))]
    let _ = key_type;
    match device {
        "cpu" => Ok(Engine::Cpu(threads)),
        #[cfg(feature = "gpu")]
        "gpu" => open_gpus(gpus),
        #[cfg(not(feature = "gpu"))]
        "gpu" => {
            Err("this build has no GPU support (it was built without the \"gpu\" feature)".into())
        }
        _ => {
            #[cfg(feature = "gpu")]
            match open_gpus(gpus) {
                Ok(engine) => return Ok(engine),
                Err(e) => eprintln!("GPU not used: {e}. Searching on the CPU."),
            }
            #[cfg(not(feature = "gpu"))]
            if gpus.is_some() {
                return Err("this build has no GPU support, so --gpus cannot be used".into());
            }
            Ok(Engine::Cpu(threads))
        }
    }
}

/// Runs `work` once per item, each on its own thread, until one finds a key.
/// A worker that fails sets `stop` itself, so the others end promptly rather
/// than searching forever while nobody is waiting for them.
fn run_workers<T: Sync, K: Send>(
    items: &[T],
    stop: &AtomicBool,
    work: impl Fn(&T) -> Result<Option<K>, String> + Sync,
) -> Result<Option<K>, String> {
    thread::scope(|scope| {
        let workers: Vec<_> = items
            .iter()
            .map(|item| {
                let work = &work;
                scope.spawn(move || {
                    let result = work(item);
                    if result.is_err() {
                        stop.store(true, Ordering::Relaxed);
                    }
                    result
                })
            })
            .collect();

        let mut found: Option<K> = None;
        let mut failure: Option<String> = None;
        for worker in workers {
            match worker.join() {
                Ok(Ok(Some(key))) => {
                    found.get_or_insert(key);
                }
                Ok(Ok(None)) => {}
                Ok(Err(e)) => failure = Some(e),
                Err(_) => {
                    stop.store(true, Ordering::Relaxed);
                    failure = Some("a worker thread panicked".into());
                }
            }
        }
        match (found, failure) {
            (Some(key), _) => Ok(Some(key)),
            (None, Some(e)) => Err(e),
            (None, None) => Ok(None),
        }
    })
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
        Zeroizing::new(clean_piped_passphrase(&line).to_owned())
    };
    if passphrase.is_empty() {
        return Err("passphrase cannot be empty".into());
    }
    Ok(passphrase)
}

/// Removes the line ending and a leading byte-order mark. Windows PowerShell
/// 5.1 starts piped text with a UTF-8 BOM; keeping it would encrypt the key
/// with a passphrase nobody can type.
fn clean_piped_passphrase(line: &str) -> &str {
    let line = line.trim_end_matches(['\r', '\n']);
    line.strip_prefix('\u{feff}').unwrap_or(line)
}

fn format_count(n: f64) -> String {
    if n >= 1e15 {
        format!("{n:.1e}")
    } else if n >= 1e12 {
        format!("{:.1} trillion", n / 1e12)
    } else if n >= 1e9 {
        format!("{:.1} billion", n / 1e9)
    } else if n >= 1e6 {
        format!("{:.1} million", n / 1e6)
    } else {
        format!("{n:.0}")
    }
}

/// "45s", "3m53s", "2h05m10s", "5.4 days", "1.2 years".
fn format_duration(seconds: f64) -> String {
    if !seconds.is_finite() {
        return "forever".into();
    }
    let s = seconds.max(0.0);
    let whole = s.round() as u64;
    if s < 60.0 {
        format!("{whole}s")
    } else if s < 3600.0 {
        format!("{}m{:02}s", whole / 60, whole % 60)
    } else if s < 86_400.0 {
        format!(
            "{}h{:02}m{:02}s",
            whole / 3600,
            whole % 3600 / 60,
            whole % 60
        )
    } else if s < 365.25 * 86_400.0 {
        format!("{:.1} days", s / 86_400.0)
    } else if s < 1e6 * 365.25 * 86_400.0 {
        format!("{:.1} years", s / (365.25 * 86_400.0))
    } else {
        format!("{:.1e} years", s / (365.25 * 86_400.0))
    }
}

/// One progress line. The search is memoryless, so instead of a countdown it
/// gives the average total time at the current speed and the chance that a
/// match would have turned up by now.
fn progress_line(
    attempts: u64,
    rate: f64,
    average: f64,
    elapsed: Duration,
    expected_attempts: f64,
) -> String {
    let average_time = format_duration(expected_attempts / average);
    let chance = 100.0 * (1.0 - (-(attempts as f64) / expected_attempts).exp());
    format!(
        "Attempts: {attempts} | Rate: {:.1}M/s | Avg: {:.1}M/s | Elapsed: {} | ETA: ~{average_time} avg ({chance:.0}% chance by now)",
        rate / 1e6,
        average / 1e6,
        format_duration(elapsed.as_secs_f64().floor()),
    )
}

/// Prints the attempt rate until `stop` is set. On a terminal it redraws one
/// line every second; otherwise it prints a line every 10 seconds so that logs
/// stay readable.
fn display_progress(total: &AtomicU64, stop: &AtomicBool, expected_attempts: f64) {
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
        let line = progress_line(current, rate, average, elapsed, expected_attempts);
        if tty {
            // Clear to the end of the line in case the previous one was longer.
            print!("\r{line}\x1b[K");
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

/// A key that a search found.
enum FoundKey {
    Ed25519(SigningKey),
    Mldsa44Ed25519(mldsa::CompositeKey),
}

pub(crate) struct EncodedKeyPair {
    pub(crate) private_pem: Zeroizing<String>,
    pub(crate) public_line: String,
    pub(crate) fingerprint: String,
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

/// The public key as shown on screen. An ssh-mldsa44-ed25519 key is 1828
/// characters long, so only its start, where the target is, is printed.
fn public_key_summary(
    key_type: KeyType,
    public_line: &str,
    public_path: &std::path::Path,
) -> String {
    let line = public_line.trim();
    match key_type {
        KeyType::Ed25519 => line.to_owned(),
        KeyType::Mldsa44Ed25519 => {
            let shown = mldsa::KEY_TYPE_NAME.len() + 1 + 36 + search::MLDSA_SEARCHABLE_LEN;
            format!(
                "{}... ({} more characters; the whole key is in {})",
                &line[..shown],
                line.len() - shown,
                public_path.display()
            )
        }
    }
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
    let key_type = options.key_type;
    let matcher = Matcher::for_key(key_type, &options.target, options.case_insensitive)?;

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
        "Searching for {} key containing: {} ({})",
        key_type.name(),
        options.target,
        if options.case_insensitive {
            "case-insensitive"
        } else {
            "case-sensitive"
        }
    );
    let engine = select_engine(
        key_type,
        &options.device,
        options.threads,
        options.gpus.as_deref(),
    )?;
    let device = match &engine {
        Engine::Cpu(threads) => format!("{threads} CPU threads"),
        #[cfg(feature = "gpu")]
        Engine::Gpu(gpus) => gpus
            .iter()
            .map(|g| format!("GPU {} ({})", g.ordinal(), g.name()))
            .collect::<Vec<_>>()
            .join(", "),
    };
    println!(
        "Using {device}; expect about {} attempts on average",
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
        let expected = matcher.expected_attempts();
        let total = &total;
        let progress = scope.spawn(move || display_progress(total, stop, expected));
        let outcome = match (&engine, key_type) {
            (Engine::Cpu(threads), KeyType::Ed25519) => {
                run_workers(&vec![(); *threads], stop, |_| {
                    search::search(&matcher, total, stop)
                })
                .map(|key| key.map(FoundKey::Ed25519))
            }
            (Engine::Cpu(threads), KeyType::Mldsa44Ed25519) => {
                run_workers(&vec![(); *threads], stop, |_| {
                    mldsa::search(&matcher, total, stop)
                })
                .map(|key| key.map(FoundKey::Mldsa44Ed25519))
            }
            #[cfg(feature = "gpu")]
            (Engine::Gpu(gpus), KeyType::Ed25519) => {
                run_workers(gpus, stop, |gpu| gpu.search(&matcher, total, stop))
                    .map(|key| key.map(FoundKey::Ed25519))
            }
            #[cfg(feature = "gpu")]
            (Engine::Gpu(gpus), KeyType::Mldsa44Ed25519) => {
                run_workers(gpus, stop, |gpu| gpu.search_mldsa(&matcher, total, stop))
                    .map(|key| key.map(FoundKey::Mldsa44Ed25519))
            }
        };
        stop.store(true, Ordering::Relaxed);
        let _ = progress.join();
        outcome
    })?;

    let attempts = total.load(Ordering::Relaxed);
    let Some(key) = outcome else {
        debug_assert!(interrupted.load(Ordering::Relaxed));
        return Err(format!("search interrupted after {attempts} attempts").into());
    };

    let passphrase_text = passphrase.as_ref().map(|p| p.as_str());
    let encoded = match &key {
        FoundKey::Ed25519(key) => encode_key_pair(key, passphrase_text)?,
        FoundKey::Mldsa44Ed25519(key) => key.encode(passphrase_text)?,
    };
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
    println!(
        "Public key: {}",
        public_key_summary(key_type, &encoded.public_line, &public_path)
    );
    println!("Fingerprint: {}", encoded.fingerprint);
    if passphrase.is_none() {
        println!(
            "Note: the private key is not passphrase-protected. Add one with: ssh-keygen -p -f {}",
            private_path.display()
        );
    }
    if key_type == KeyType::Mldsa44Ed25519 {
        println!(
            "Note: this key type needs OpenSSH 10.6 or newer on both the client and the server."
        );
    }
    Ok(())
}

fn main() {
    // CUDA numbers GPUs fastest-first by default; use PCI order instead so
    // that --gpus matches the numbers nvidia-smi shows. Set here, before any
    // thread exists, and only if the user has not chosen an order.
    #[cfg(all(feature = "gpu", not(target_os = "macos")))]
    if std::env::var_os("CUDA_DEVICE_ORDER").is_none() {
        std::env::set_var("CUDA_DEVICE_ORDER", "PCI_BUS_ID");
    }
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
    fn gpu_list_parsing() {
        assert_eq!(parse_gpu_list("0").unwrap(), vec![0]);
        assert_eq!(parse_gpu_list("0,2, 3").unwrap(), vec![0, 2, 3]);
        assert!(parse_gpu_list("0,0").is_err());
        assert!(parse_gpu_list("a").is_err());
        assert!(parse_gpu_list("1,").is_err());
        assert!(parse_gpu_list("-1").is_err());
    }

    #[test]
    fn durations_are_readable() {
        for (seconds, want) in [
            (0.0, "0s"),
            (45.0, "45s"),
            (233.0, "3m53s"),
            (7_510.0, "2h05m10s"),
            (466_560.0, "5.4 days"),
            (37_869_120.0, "1.2 years"),
            (f64::INFINITY, "forever"),
        ] {
            assert_eq!(format_duration(seconds), want, "{seconds}");
        }
        assert!(format_duration(1e20).ends_with("e12 years"));
    }

    #[test]
    fn progress_line_shows_millions_and_eta() {
        let line = progress_line(
            60_674_539_520,
            260_218_423.0,
            259_811_816.0,
            Duration::from_secs(233),
            1.189e11,
        );
        assert_eq!(
            line,
            "Attempts: 60674539520 | Rate: 260.2M/s | Avg: 259.8M/s | Elapsed: 3m53s | ETA: ~7m38s avg (40% chance by now)"
        );
    }

    /// A failing worker must stop the others; before this was fixed, the main
    /// thread could wait forever on a worker that nobody had told to stop.
    #[test]
    fn failing_worker_stops_the_rest() {
        let stop = AtomicBool::new(false);
        let started = Instant::now();
        let result = run_workers(&[0, 1, 2, 3], &stop, |&i| {
            if i == 3 {
                thread::sleep(Duration::from_millis(50));
                return Err("worker 3 failed".into());
            }
            while !stop.load(Ordering::Relaxed) {
                thread::sleep(Duration::from_millis(5));
            }
            Ok(None::<SigningKey>)
        });
        assert_eq!(result.err().as_deref(), Some("worker 3 failed"));
        assert!(started.elapsed() < Duration::from_secs(5));
    }

    #[test]
    fn found_key_wins_over_failure() {
        let stop = AtomicBool::new(false);
        let key = SigningKey::from_bytes(&[7; 32]);
        let result = run_workers(&[0, 1], &stop, |&i| {
            if i == 0 {
                Err("worker 0 failed".into())
            } else {
                Ok(Some(key.clone()))
            }
        });
        assert_eq!(result.unwrap().unwrap().to_bytes(), key.to_bytes());
    }

    /// Two independent GPU handles on one card exercise the same threaded
    /// path as several cards: shared counter, shared stop, first key wins.
    #[cfg(feature = "gpu")]
    #[test]
    fn several_gpus_search_together() {
        if !gpu::tests::gpu_present() {
            return;
        }
        let (mut gpus, _) = gpu::open_gpus(Some(&[0])).expect("GPU 0 exists but does not work");
        gpus.push(gpu::Gpu::open(0).unwrap());
        let matcher = Matcher::new("Yeg", false).unwrap();
        let total = AtomicU64::new(0);
        let stop = AtomicBool::new(false);
        let key = run_workers(&gpus, &stop, |g| g.search(&matcher, &total, &stop))
            .unwrap()
            .expect("a key");
        assert!(matcher.matches(&key.verifying_key().to_bytes()));
        assert!(stop.load(Ordering::Relaxed));
        assert!(total.load(Ordering::Relaxed) >= gpus[0].keys_per_launch());
    }

    #[cfg(feature = "gpu")]
    #[test]
    fn missing_gpu_number_is_reported() {
        if gpu::device_count().is_err() {
            return;
        }
        let err = gpu::open_gpus(Some(&[99])).err().unwrap();
        assert!(err.starts_with("GPU 99: there is no GPU 99"), "{err}");
    }

    #[test]
    fn piped_passphrase_is_cleaned() {
        for (input, want) in [
            ("secret\n", "secret"),
            ("secret\r\n", "secret"),
            ("secret", "secret"),
            ("\u{feff}secret\r\n", "secret"), // Windows PowerShell 5.1 pipe
            ("  spaced  \n", "  spaced  "),
            ("inner\u{feff}mark\r\n", "inner\u{feff}mark"),
        ] {
            assert_eq!(clean_piped_passphrase(input), want, "{input:?}");
        }
    }

    #[test]
    fn public_path_appends_suffix() {
        assert_eq!(
            public_path_for(std::path::Path::new("dir/my.key")),
            PathBuf::from("dir/my.key.pub")
        );
    }
}
