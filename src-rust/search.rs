//! What is searched for: the key types and the test of a candidate against
//! the target.

// A public key line of either key type is a fixed base64 header followed by
// the ML-DSA public key. That key starts with its 32 byte public seed "rho",
// which is a plain hash of the private seed; those 256 bits fill the next 42
// characters completely. Only these 42 characters are searched: everything
// after them needs a full ML-DSA key generation, which is far slower than one
// hash.
pub const SEARCHABLE_LEN: usize = 42;

/// The kind of key to generate. Both are post-quantum hybrids: an ML-DSA key
/// and a classical key that must both sign.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KeyType {
    /// ML-DSA-87 plus ECDSA over NIST P-384, added in OpenSSH 10.7.
    Mldsa87P384,
    /// ML-DSA-44 plus Ed25519, added in OpenSSH 10.6.
    Mldsa44Ed25519,
}

impl KeyType {
    pub const ALL: [Self; 2] = [Self::Mldsa87P384, Self::Mldsa44Ed25519];
    pub const DEFAULT: Self = Self::Mldsa87P384;

    /// Parses the name as given to `ssh-keygen -t`.
    pub fn parse(name: &str) -> Result<Self, String> {
        if let Some(key_type) = Self::ALL.into_iter().find(|t| t.name() == name) {
            return Ok(key_type);
        }
        let [newer, older] = Self::ALL;
        let choices = format!(
            "{} (OpenSSH {} or newer) or {} (OpenSSH {} or newer)",
            newer.name(),
            newer.min_openssh(),
            older.name(),
            older.min_openssh()
        );
        Err(if name == "ed25519" {
            format!(
                "ed25519 keys are no longer generated: 256-bit elliptic curves are being phased out. Use {choices}"
            )
        } else {
            format!("unknown key type {name:?}. Use {choices}")
        })
    }

    /// The name as given to `ssh-keygen -t`.
    pub fn name(self) -> &'static str {
        match self {
            Self::Mldsa87P384 => "mldsa87-p384",
            Self::Mldsa44Ed25519 => "mldsa44-ed25519",
        }
    }

    /// The name inside key files and on public key lines.
    pub fn ssh_name(self) -> &'static str {
        match self {
            Self::Mldsa87P384 => "ssh-mldsa87-p384",
            Self::Mldsa44Ed25519 => "ssh-mldsa44-ed25519",
        }
    }

    /// The private key file name `ssh-keygen` would pick.
    pub fn default_output(self) -> &'static str {
        match self {
            Self::Mldsa87P384 => "id_mldsa87_p384",
            Self::Mldsa44Ed25519 => "id_mldsa44_ed25519",
        }
    }

    /// The first OpenSSH release that accepts keys of this type.
    pub fn min_openssh(self) -> &'static str {
        match self {
            Self::Mldsa87P384 => "10.7",
            Self::Mldsa44Ed25519 => "10.6",
        }
    }

    /// The base64 characters every public key of this type starts with: the
    /// type name and the length of what follows. The searched characters come
    /// right after it.
    pub fn fixed_header(self) -> &'static str {
        match self {
            Self::Mldsa87P384 => "AAAAEHNzaC1tbGRzYTg3LXAzODQAAAqF",
            Self::Mldsa44Ed25519 => "AAAAE3NzaC1tbGRzYTQ0LWVkMjU1MTkAAAVA",
        }
    }

    /// Size of the ML-DSA public key in bytes.
    pub fn mldsa_public_len(self) -> usize {
        match self {
            Self::Mldsa87P384 => 2592,
            Self::Mldsa44Ed25519 => 1312,
        }
    }

    /// What follows the 32 byte seed in the SHAKE256 input that yields rho,
    /// as the low bits of a little-endian Keccak lane: the matrix dimensions
    /// k and l of the ML-DSA parameter set (FIPS 204, Algorithm 6, line 1),
    /// then SHAKE's padding byte 0x1f. ML-DSA-87 has k = 8 and l = 7,
    /// ML-DSA-44 has k = l = 4.
    pub fn rho_domain(self) -> u32 {
        match self {
            Self::Mldsa87P384 => 0x1f_07_08,
            Self::Mldsa44Ed25519 => 0x1f_04_04,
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
    key_type: KeyType,
    /// One entry per target character: bit `v` is set when the base64 digit
    /// with value `v` is acceptable there (two bits for a letter in a
    /// case-insensitive search).
    masks: Vec<u64>,
}

impl Matcher {
    pub fn new(key_type: KeyType, target: &str, case_insensitive: bool) -> Result<Self, String> {
        if target.is_empty() {
            return Err("target sequence cannot be empty".into());
        }
        if target.len() > SEARCHABLE_LEN {
            return Err(format!(
                "target is {} characters, but only the first {SEARCHABLE_LEN} characters after the fixed header are searched",
                target.len()
            ));
        }
        if let Some(bad) = target
            .chars()
            .find(|c| !c.is_ascii() || base64_value(*c as u8).is_none())
        {
            return Err(format!(
                "target contains {bad:?}, which can never appear in a public key (allowed: A-Z a-z 0-9 + /)"
            ));
        }
        let masks = target
            .bytes()
            .map(|c| {
                let mut mask = 1u64 << base64_value(c).expect("checked above");
                if case_insensitive && c.is_ascii_alphabetic() {
                    // Both cases of the letter.
                    mask |= 1u64 << base64_value(c ^ 0x20).expect("a letter");
                }
                mask
            })
            .collect();
        Ok(Self { key_type, masks })
    }

    pub fn key_type(&self) -> KeyType {
        self.key_type
    }

    /// Acceptable base64 digits for each target character, as bit masks. The
    /// GPU kernels read them.
    #[cfg_attr(not(feature = "gpu"), allow(dead_code))]
    pub fn masks(&self) -> &[u64] {
        &self.masks
    }

    /// Reports whether the 42 characters that encode `rho`, the first 32
    /// bytes of an ML-DSA public key, contain the target. Works on base64
    /// digits directly: character `i` is bits `6i..6i+6` of `rho`.
    #[inline]
    pub fn matches_rho(&self, rho: &[u8; 32]) -> bool {
        let mut digits = [0u8; SEARCHABLE_LEN];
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

    /// Estimates how many keys must be tried on average.
    pub fn expected_attempts(&self) -> f64 {
        let per_position: f64 = self
            .masks
            .iter()
            .map(|mask| mask.count_ones() as f64 / 64.0)
            .product();
        let positions = (SEARCHABLE_LEN - self.masks.len() + 1) as f64;
        if per_position * positions >= 1.0 {
            1.0
        } else {
            1.0 / (per_position * positions)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use base64ct::{Base64, Encoding};

    #[test]
    fn key_type_names_round_trip() {
        for key_type in KeyType::ALL {
            assert_eq!(KeyType::parse(key_type.name()), Ok(key_type));
            assert_eq!(key_type.ssh_name(), format!("ssh-{}", key_type.name()));
        }
        assert_eq!(KeyType::DEFAULT, KeyType::Mldsa87P384);
    }

    #[test]
    fn classical_key_types_are_refused() {
        let err = KeyType::parse("ed25519").unwrap_err();
        assert_eq!(
            err,
            "ed25519 keys are no longer generated: 256-bit elliptic curves are being phased out. \
             Use mldsa87-p384 (OpenSSH 10.7 or newer) or mldsa44-ed25519 (OpenSSH 10.6 or newer)"
        );
        for other in ["rsa", "ecdsa", "ssh-mldsa87-p384", "MLDSA87-P384", ""] {
            let err = KeyType::parse(other).unwrap_err();
            assert!(err.starts_with("unknown key type"), "{err}");
            assert!(err.contains("mldsa87-p384") && err.contains("mldsa44-ed25519"));
        }
    }

    /// The fixed header is the base64 of the type name and of the length of
    /// the key that follows, both as SSH strings, and it ends on a character
    /// boundary, so that the searched characters hold rho and nothing else.
    #[test]
    fn fixed_headers_encode_name_and_length() {
        for (key_type, classical_len) in [
            (KeyType::Mldsa87P384, 4 + 97), // an SSH string holding 04 || X || Y
            (KeyType::Mldsa44Ed25519, 32),
        ] {
            let name = key_type.ssh_name().as_bytes();
            let mut header = (name.len() as u32).to_be_bytes().to_vec();
            header.extend_from_slice(name);
            let key_len = key_type.mldsa_public_len() + classical_len;
            header.extend_from_slice(&(key_len as u32).to_be_bytes());
            assert_eq!(header.len() % 3, 0, "{key_type:?}");
            assert_eq!(Base64::encode_string(&header), key_type.fixed_header());
        }
    }

    #[test]
    fn rejects_impossible_targets() {
        let too_long = "a".repeat(SEARCHABLE_LEN + 1);
        for key_type in KeyType::ALL {
            for bad in ["", "ssh-mldsa", "a b", "abc=", "héllo", too_long.as_str()] {
                assert!(
                    Matcher::new(key_type, bad, false).is_err(),
                    "{bad:?} was accepted"
                );
            }
            let longest = "a".repeat(SEARCHABLE_LEN);
            for good in ["a", "Yeg", "a+/9", longest.as_str()] {
                assert!(
                    Matcher::new(key_type, good, false).is_ok(),
                    "{good:?} was rejected"
                );
            }
        }
        assert_eq!(
            Matcher::new(KeyType::DEFAULT, &too_long, false).unwrap_err(),
            "target is 43 characters, but only the first 42 characters after the fixed header are searched"
        );
    }

    #[test]
    fn masks_cover_both_cases_only_when_asked() {
        let value = |c: u8| base64_value(c).unwrap();
        let exact = Matcher::new(KeyType::DEFAULT, "aZ9+", false).unwrap();
        assert_eq!(
            exact.masks(),
            [
                1 << value(b'a'),
                1 << value(b'Z'),
                1 << value(b'9'),
                1 << value(b'+')
            ]
        );
        let folded = Matcher::new(KeyType::DEFAULT, "aZ9+", true).unwrap();
        assert_eq!(
            folded.masks(),
            [
                1 << value(b'a') | 1 << value(b'A'),
                1 << value(b'z') | 1 << value(b'Z'),
                1 << value(b'9'),
                1 << value(b'+')
            ]
        );
    }

    #[test]
    fn expected_attempts_follow_the_target() {
        let check = |target: &str, fold, want: f64| {
            let got = Matcher::new(KeyType::DEFAULT, target, fold)
                .unwrap()
                .expected_attempts();
            assert!(
                (got / want - 1.0).abs() < 1e-12,
                "{target}: {got} != {want}"
            );
        };
        // One exact character has 42 places to be in.
        check("a", false, 64.0 / 42.0);
        // In either case it is more likely than not in the first key tried.
        check("a", true, 1.0);
        // Four exact characters fit in 39 positions.
        check("abcd", false, 64f64.powi(4) / 39.0);
        // A letter in either case is twice as likely; a digit is not.
        check("abcd", true, 32f64.powi(4) / 39.0);
        check("ab12", true, 32f64.powi(2) * 64f64.powi(2) / 39.0);
    }
}
