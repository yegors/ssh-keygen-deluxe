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

// An ssh-mldsa44-ed25519 public key blob is 27 fixed header bytes, the 1312
// byte ML-DSA-44 public key and the 32 byte Ed25519 public key. The header
// encodes to 36 base64 characters that never change. The ML-DSA key starts
// with its 32 byte public seed "rho", which is a plain hash of the private
// seed; those 256 bits fill the next 42 characters completely. Only these 42
// characters are searched: everything after them needs a full ML-DSA key
// generation, which is far slower than one hash.
pub const MLDSA_SEARCHABLE_LEN: usize = 42;

/// The kind of key to generate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KeyType {
    Ed25519,
    /// The post-quantum hybrid of OpenSSH 10.6: ML-DSA-44 plus Ed25519.
    Mldsa44Ed25519,
}

impl KeyType {
    pub const NAMES: [&'static str; 2] = ["ed25519", "mldsa44-ed25519"];

    /// Parses the name as given to `ssh-keygen -t`.
    pub fn parse(name: &str) -> Option<Self> {
        match name {
            "ed25519" => Some(Self::Ed25519),
            "mldsa44-ed25519" => Some(Self::Mldsa44Ed25519),
            _ => None,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Ed25519 => Self::NAMES[0],
            Self::Mldsa44Ed25519 => Self::NAMES[1],
        }
    }

    /// The private key file name `ssh-keygen` would pick.
    pub fn default_output(self) -> &'static str {
        match self {
            Self::Ed25519 => "id_ed25519",
            Self::Mldsa44Ed25519 => "id_mldsa44_ed25519",
        }
    }

    /// How many characters of the public key text are searched.
    pub fn searchable_len(self) -> usize {
        match self {
            Self::Ed25519 => SEARCHABLE_LEN,
            Self::Mldsa44Ed25519 => MLDSA_SEARCHABLE_LEN,
        }
    }
}

/// Position of a character in the base64 alphabet.
fn base64_value(c: u8) -> Option<u32> {
    match c {
        b'A'..=b'Z' => Some((c - b'A') as u32),
        b'a'..=b'z' => Some((c - b'a') as u32 + 26),
        b'0'..=b'9' => Some((c - b'0') as u32 + 52),
        b'+' => Some(62),
        b'/' => Some(63),
        _ => None,
    }
}

/// Tests whether the searched part of an OpenSSH public key contains the
/// target string.
#[derive(Debug, Clone)]
pub struct Matcher {
    needle: Vec<u8>,
    fold: bool,
    key_type: KeyType,
    /// One entry per target character: bit `v` is set when the base64 digit
    /// with value `v` is acceptable there (two bits for a letter in a
    /// case-insensitive search).
    masks: Vec<u64>,
}

impl Matcher {
    /// A matcher for Ed25519 keys.
    #[cfg_attr(not(feature = "gpu"), allow(dead_code))]
    pub fn new(target: &str, case_insensitive: bool) -> Result<Self, String> {
        Self::for_key(KeyType::Ed25519, target, case_insensitive)
    }

    pub fn for_key(
        key_type: KeyType,
        target: &str,
        case_insensitive: bool,
    ) -> Result<Self, String> {
        if target.is_empty() {
            return Err("target sequence cannot be empty".into());
        }
        let searchable = key_type.searchable_len();
        if target.len() > searchable {
            return Err(match key_type {
                KeyType::Ed25519 => format!(
                    "target is {} characters, but only {searchable} characters of the public key depend on the key",
                    target.len()
                ),
                KeyType::Mldsa44Ed25519 => format!(
                    "target is {} characters, but only the first {searchable} characters after the fixed header are searched for this key type",
                    target.len()
                ),
            });
        }
        if let Some(bad) = target
            .chars()
            .find(|c| !c.is_ascii() || base64_value(*c as u8).is_none())
        {
            return Err(format!(
                "target contains {bad:?}, which can never appear in a public key (allowed: A-Z a-z 0-9 + /)"
            ));
        }
        let mut needle = target.as_bytes().to_vec();
        if case_insensitive {
            needle.make_ascii_lowercase();
        }
        let masks = needle
            .iter()
            .map(|&c| {
                let mut mask = 1u64 << base64_value(c).expect("checked above");
                if case_insensitive && c.is_ascii_lowercase() {
                    mask |= 1u64 << base64_value(c.to_ascii_uppercase()).expect("a letter");
                }
                mask
            })
            .collect();
        Ok(Self {
            needle,
            fold: case_insensitive,
            key_type,
            masks,
        })
    }

    pub fn key_type(&self) -> KeyType {
        self.key_type
    }

    /// Acceptable base64 digits for each target character, as bit masks. Only
    /// the CUDA kernel for ssh-mldsa44-ed25519 keys reads them.
    #[cfg_attr(any(not(feature = "gpu"), target_os = "macos"), allow(dead_code))]
    pub fn masks(&self) -> &[u64] {
        &self.masks
    }

    /// Reports whether the 42 characters that encode `rho`, the first 32
    /// bytes of an ML-DSA-44 public key, contain the target. Works on base64
    /// digits directly: character `i` is bits `6i..6i+6` of `rho`.
    #[inline]
    pub fn matches_rho(&self, rho: &[u8; 32]) -> bool {
        debug_assert_eq!(self.key_type, KeyType::Mldsa44Ed25519);
        let mut digits = [0u8; MLDSA_SEARCHABLE_LEN];
        for (group, bytes) in digits
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .zip(rho.as_chunks::<3>().0)
        {
            let v = (bytes[0] as u32) << 16 | (bytes[1] as u32) << 8 | bytes[2] as u32;
            group[0] = (v >> 18) as u8;
            group[1] = (v >> 12) as u8 & 63;
            group[2] = (v >> 6) as u8 & 63;
            group[3] = v as u8 & 63;
        }
        // 30 bytes made 40 digits; the last two bytes hold two more.
        let tail = (rho[30] as u32) << 8 | rho[31] as u32;
        digits[40] = (tail >> 10) as u8;
        digits[41] = (tail >> 4) as u8 & 63;

        let first = self.masks[0];
        digits.windows(self.masks.len()).any(|window| {
            first >> window[0] & 1 != 0
                && window
                    .iter()
                    .zip(&self.masks)
                    .all(|(digit, mask)| mask >> digit & 1 != 0)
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

    /// Reports whether an Ed25519 public key's base64 text contains the
    /// target. Does not allocate.
    #[inline]
    pub fn matches(&self, public: &[u8; 32]) -> bool {
        debug_assert_eq!(self.key_type, KeyType::Ed25519);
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
        let positions = (self.key_type.searchable_len() - self.needle.len() + 1) as f64;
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

        for (i, seed) in seeds.as_chunks::<SEED_LEN>().0.iter().enumerate() {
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
