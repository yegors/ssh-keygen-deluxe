//! The key search: draw seeds, derive public keys, test them against the target.

use base64ct::{Base64, Encoding};
use ed25519_dalek::SigningKey;
use ssh_key::rand_core::{OsRng, RngCore};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use zeroize::Zeroizing;

/// Number of seeds drawn from the operating system per request.
const BATCH: usize = 256;
const SEED_LEN: usize = 32;

// An OpenSSH ed25519 public key blob is 19 fixed header bytes followed by the
// 32 key bytes. The first 18 header bytes encode to 24 base64 characters that
// never change; the last header byte (0x20) plus the key encode to 44 more.
// Of those 44 the first is always 'I', so only the remaining 43 characters
// depend on the key.
const ENCODED_LEN: usize = 44;
pub const SEARCHABLE_LEN: usize = ENCODED_LEN - 1;

/// Tests whether the key-dependent part of an OpenSSH public key contains the
/// target string.
#[derive(Debug, Clone)]
pub struct Matcher {
    needle: Vec<u8>,
    fold: bool,
}

impl Matcher {
    pub fn new(target: &str, case_insensitive: bool) -> Result<Self, String> {
        if target.is_empty() {
            return Err("target sequence cannot be empty".into());
        }
        if target.len() > SEARCHABLE_LEN {
            return Err(format!(
                "target is {} characters, but only {} characters of the public key depend on the key",
                target.len(),
                SEARCHABLE_LEN
            ));
        }
        if let Some(bad) = target
            .chars()
            .find(|c| !(c.is_ascii_alphanumeric() || *c == '+' || *c == '/'))
        {
            return Err(format!(
                "target contains {bad:?}, which can never appear in a public key (allowed: A-Z a-z 0-9 + /)"
            ));
        }
        let mut needle = target.as_bytes().to_vec();
        if case_insensitive {
            needle.make_ascii_lowercase();
        }
        Ok(Self {
            needle,
            fold: case_insensitive,
        })
    }

    /// The target bytes, lowercased for a case-insensitive search.
    #[cfg_attr(not(feature = "gpu"), allow(dead_code))]
    pub fn needle(&self) -> &[u8] {
        &self.needle
    }

    #[cfg_attr(not(feature = "gpu"), allow(dead_code))]
    pub fn case_insensitive(&self) -> bool {
        self.fold
    }

    /// Reports whether the public key's base64 text contains the target.
    /// Does not allocate.
    #[inline]
    pub fn matches(&self, public: &[u8; 32]) -> bool {
        let mut raw = [0u8; 33];
        raw[0] = 0x20; // last byte of the fixed header: length prefix of the key
        raw[1..].copy_from_slice(public);
        let mut encoded = [0u8; ENCODED_LEN];
        Base64::encode(&raw, &mut encoded).expect("buffer is exactly the encoded length");
        let haystack = &mut encoded[1..];
        if self.fold {
            haystack.make_ascii_lowercase();
        }
        haystack
            .windows(self.needle.len())
            .any(|window| window == self.needle.as_slice())
    }

    /// Estimates how many keys must be tried on average.
    pub fn expected_attempts(&self) -> f64 {
        let per_position: f64 = self
            .needle
            .iter()
            .map(|c| {
                if self.fold && c.is_ascii_lowercase() {
                    2.0 / 64.0
                } else {
                    1.0 / 64.0
                }
            })
            .product();
        let positions = (SEARCHABLE_LEN - self.needle.len() + 1) as f64;
        if per_position * positions >= 1.0 {
            1.0
        } else {
            1.0 / (per_position * positions)
        }
    }
}

/// Generates keys until one matches or `stop` is set.
///
/// Every candidate gets its own independent 256-bit seed from the operating
/// system's CSPRNG and is derived by `ed25519-dalek` in the standard way; the
/// only shortcut is that the SSH text form is produced on the stack instead of
/// through heap-allocated SSH objects.
pub fn search(
    matcher: &Matcher,
    total: &AtomicU64,
    stop: &AtomicBool,
) -> Result<Option<SigningKey>, String> {
    // Wiped when the worker returns, so the winning seed does not linger here.
    let mut seeds = Zeroizing::new([0u8; BATCH * SEED_LEN]);

    while !stop.load(Ordering::Relaxed) {
        OsRng
            .try_fill_bytes(&mut seeds[..])
            .map_err(|e| format!("reading system randomness: {e}"))?;

        for (i, seed) in seeds.chunks_exact(SEED_LEN).enumerate() {
            let seed: &[u8; SEED_LEN] = seed.try_into().expect("chunk is SEED_LEN bytes");
            let key = SigningKey::from_bytes(seed);
            if matcher.matches(key.verifying_key().as_bytes()) {
                total.fetch_add(i as u64 + 1, Ordering::Relaxed);
                stop.store(true, Ordering::Relaxed);
                return Ok(Some(key));
            }
        }
        total.fetch_add(BATCH as u64, Ordering::Relaxed);
    }
    Ok(None)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ssh_key::public::{Ed25519PublicKey, KeyData};
    use ssh_key::PublicKey;

    const FIXED_PREFIX: &str = "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAI";

    fn openssh_line(key: &SigningKey) -> String {
        let data = KeyData::Ed25519(Ed25519PublicKey(key.verifying_key().to_bytes()));
        PublicKey::new(data, "").to_openssh().unwrap()
    }

    #[test]
    fn rejects_impossible_targets() {
        let too_long = "a".repeat(44);
        for bad in ["", "ssh-ed25519", "a b", "abc=", "héllo", too_long.as_str()] {
            assert!(Matcher::new(bad, false).is_err(), "{bad:?} was accepted");
        }
        let longest = "a".repeat(43);
        for good in ["a", "Yeg", "a+/9", longest.as_str()] {
            assert!(Matcher::new(good, false).is_ok(), "{good:?} was rejected");
        }
    }

    #[test]
    fn matches_agrees_with_real_public_key_line() {
        for _ in 0..200 {
            let mut seed = [0u8; 32];
            OsRng.fill_bytes(&mut seed);
            let key = SigningKey::from_bytes(&seed);
            let line = openssh_line(&key);
            assert!(line.starts_with(FIXED_PREFIX), "unexpected line {line}");
            let variable = &line[FIXED_PREFIX.len()..];
            assert_eq!(variable.len(), SEARCHABLE_LEN);
            let public = key.verifying_key().to_bytes();

            for n in [1usize, 3, 6] {
                for off in [0usize, 10, SEARCHABLE_LEN - n] {
                    let target = &variable[off..off + n];
                    assert!(Matcher::new(target, false).unwrap().matches(&public));
                    let upper = target.to_ascii_uppercase();
                    assert!(Matcher::new(&upper, true).unwrap().matches(&public));
                }
            }
            // The fixed header must not count as a match.
            let header = Matcher::new("AAAAC3NzaC1lZDI1NTE5AAAAI", false).unwrap();
            assert!(!header.matches(&public));
        }
    }

    #[test]
    fn case_sensitive_search_respects_case() {
        let mut seed = [0u8; 32];
        loop {
            OsRng.fill_bytes(&mut seed);
            let key = SigningKey::from_bytes(&seed);
            let line = openssh_line(&key);
            let variable = &line[FIXED_PREFIX.len()..];
            let Some(pos) = variable.find(|c: char| c.is_ascii_lowercase()) else {
                continue;
            };
            let target = &variable[pos..pos + 1];
            let swapped = target.to_ascii_uppercase();
            if variable.contains(&swapped) {
                continue;
            }
            let public = key.verifying_key().to_bytes();
            assert!(!Matcher::new(&swapped, false).unwrap().matches(&public));
            assert!(Matcher::new(&swapped, true).unwrap().matches(&public));
            break;
        }
    }

    #[test]
    fn search_finds_matching_key() {
        let matcher = Matcher::new("ab", true).unwrap();
        let total = AtomicU64::new(0);
        let stop = AtomicBool::new(false);
        let key = search(&matcher, &total, &stop).unwrap().expect("a key");
        let line = openssh_line(&key);
        assert!(line[FIXED_PREFIX.len()..]
            .to_ascii_lowercase()
            .contains("ab"));
        assert!(total.load(Ordering::Relaxed) > 0);
        assert!(stop.load(Ordering::Relaxed));
    }

    #[test]
    fn search_stops_when_asked() {
        let matcher = Matcher::new(&"z".repeat(40), false).unwrap();
        let total = AtomicU64::new(0);
        let stop = AtomicBool::new(true);
        assert!(search(&matcher, &total, &stop).unwrap().is_none());
    }
}
