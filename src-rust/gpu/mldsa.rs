//! GPU search for ssh-mldsa44-ed25519 keys.
//!
//! The kernel computes only the public seed rho of each candidate, one
//! Keccak permutation, and tests the 42 characters it fills (see
//! `crate::mldsa`). As for Ed25519, the GPU only proposes: every match is
//! re-derived and checked on the CPU (see [`verify`]) before it is returned.

use super::{chacha_keystream, finish_search, reported_bytes, search_loop, Gpu, RESULT_WORDS};
use crate::mldsa::{self as keys, CompositeKey};
use crate::search::{KeyType, Matcher};
use ssh_key::rand_core::{OsRng, RngCore};
use std::sync::atomic::{AtomicBool, AtomicU64};
use zeroize::Zeroizing;

// Kernel parameter layout in 32-bit words; vanity.cu documents it.
pub(super) const MLDSA_PARAM_WORDS: usize = 98;
const MLDSA_MASK_OFFSET: usize = 14;

impl Gpu {
    /// One launch of the real ML-DSA search kernel: rho and the match
    /// decision for every seed, against the CPU.
    pub(super) fn mldsa_self_test(&self) -> Result<(), String> {
        let mut key = [0u8; 32];
        let mut nonce = [0u8; 12];
        OsRng.fill_bytes(&mut key);
        OsRng.fill_bytes(&mut nonce);
        let matcher = Matcher::for_key(KeyType::Mldsa44Ed25519, "aB", true)?;
        let (rhos, hits) = dump(self, &matcher, &key, &nonce, 1, 4)?;
        let keystream = Zeroizing::new(chacha_keystream(&key, &nonce, 0, (rhos.len() / 2) as u32));
        for (i, (rho, hit)) in rhos.iter().zip(&hits).enumerate() {
            let seed: [u8; 32] = keystream[32 * i..32 * i + 32].try_into().expect("32 bytes");
            if rho != &keys::rho_from_seed(&seed) || *hit != matcher.matches_rho(rho) {
                return Err(
                    "GPU self-test failed (ML-DSA search kernel); not using the GPU".into(),
                );
            }
        }
        Ok(())
    }

    /// Searches for an ssh-mldsa44-ed25519 key until a verified match is
    /// found or `stop` is set.
    pub fn search_mldsa(
        &self,
        matcher: &Matcher,
        total: &AtomicU64,
        stop: &AtomicBool,
    ) -> Result<Option<CompositeKey>, String> {
        self.require(KeyType::Mldsa44Ed25519)?;
        let blocks = self.mldsa_blocks_per_thread();
        let mut session = self.mldsa_session()?;
        let outcome = search_loop(self.mldsa_keys_per_launch(), total, stop, |key, nonce| {
            session.launch(&param_words(key, nonce, matcher, blocks))
        })
        .and_then(|found| match found {
            Some((key, nonce, found)) => verify(matcher, &key, &nonce, &found).map(Some),
            None => Ok(None),
        });
        finish_search(outcome, session.wipe())
    }
}

/// Rebuilds a GPU match on the CPU: the seed from an audited ChaCha20, rho
/// from the CPU's Keccak, the pattern test from [`Matcher`], and then the
/// whole key from the `ml-dsa` crate, which must agree (see
/// [`keys::finish`]).
fn verify(
    matcher: &Matcher,
    key: &[u8; 32],
    nonce: &[u8; 12],
    found: &[u32; RESULT_WORDS],
) -> Result<CompositeKey, String> {
    let (block, half) = (found[1], found[2] as usize);
    if half > 1 {
        return Err("GPU returned an invalid result".into());
    }
    let keystream = Zeroizing::new(chacha_keystream(key, nonce, block, 1));
    let seed: [u8; 32] = keystream[32 * half..32 * half + 32]
        .try_into()
        .expect("32 bytes");
    let seed = Zeroizing::new(seed);

    let reported = reported_bytes(found);
    if keys::rho_from_seed(&seed) != reported {
        return Err("GPU result failed verification (public seed mismatch); this is a bug".into());
    }
    if !matcher.matches_rho(&reported) {
        return Err("GPU result failed verification (pattern mismatch); this is a bug".into());
    }
    keys::finish(matcher, &seed)
}

/// The most ChaCha20 blocks per thread that `threads` threads can use in one
/// launch. Thread t uses blocks t * n to (t + 1) * n - 1, and the block counter
/// has 32 bits, so a larger n would wrap the counter and reuse seeds.
pub(super) fn max_blocks_per_thread(threads: u64) -> u32 {
    (u32::MAX as u64 / threads.max(1)) as u32
}

/// Parameter block of the ML-DSA kernels; the layout is documented in
/// vanity.cu.
pub(super) fn param_words(
    key: &[u8; 32],
    nonce: &[u8; 12],
    matcher: &Matcher,
    blocks_per_thread: u32,
) -> Zeroizing<[u32; MLDSA_PARAM_WORDS]> {
    let mut words = Zeroizing::new([0u32; MLDSA_PARAM_WORDS]);
    for (word, chunk) in words[..8].iter_mut().zip(key.as_chunks::<4>().0) {
        *word = u32::from_le_bytes(*chunk);
    }
    for (word, chunk) in words[8..11].iter_mut().zip(nonce.as_chunks::<4>().0) {
        *word = u32::from_le_bytes(*chunk);
    }
    let masks = matcher.masks();
    words[11] = masks.len() as u32;
    words[12] = blocks_per_thread;
    for (pair, mask) in words[MLDSA_MASK_OFFSET..]
        .as_chunks_mut::<2>()
        .0
        .iter_mut()
        .zip(masks)
    {
        pair[0] = *mask as u32;
        pair[1] = (*mask >> 32) as u32;
    }
    words
}

/// Runs the real search kernel on `grid` blocks but returns every rho it
/// derived and the kernel's own match decision for each.
fn dump(
    gpu: &Gpu,
    matcher: &Matcher,
    key: &[u8; 32],
    nonce: &[u8; 12],
    grid: u32,
    blocks_per_thread: u32,
) -> Result<(Vec<[u8; 32]>, Vec<bool>), String> {
    let words = param_words(key, nonce, matcher, blocks_per_thread);
    gpu.mldsa_dump(&words, grid, blocks_per_thread)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::backend::THREADS_PER_GROUP;
    use crate::gpu::launch_nonce;
    use crate::gpu::tests::{kernel_define, mldsa_gpu as gpu, par_check};
    use crate::search::MLDSA_SEARCHABLE_LEN;
    use base64ct::{Base64, Encoding};
    use std::sync::atomic::Ordering;

    #[test]
    fn layout_constants_match_kernel() {
        assert_eq!(
            kernel_define("MLDSA_SEARCHABLE") as usize,
            MLDSA_SEARCHABLE_LEN
        );
        assert_eq!(
            kernel_define("MLDSA_PARAM_WORDS") as usize,
            MLDSA_PARAM_WORDS
        );
        assert_eq!(
            kernel_define("MLDSA_MASK_OFFSET") as usize,
            MLDSA_MASK_OFFSET
        );
        // One 64-bit mask for each of the 42 characters a target can have.
        assert_eq!(
            MLDSA_MASK_OFFSET + 2 * MLDSA_SEARCHABLE_LEN,
            MLDSA_PARAM_WORDS
        );
    }

    /// Threadgroups for `seeds` seeds at `blocks` ChaCha20 blocks per thread,
    /// so that a test checks the same number of seeds on every backend.
    fn groups_for(seeds: u32, blocks: u32) -> u32 {
        seeds / (THREADS_PER_GROUP * blocks * 2)
    }

    fn mldsa_matcher(target: &str, case_insensitive: bool) -> Matcher {
        Matcher::for_key(KeyType::Mldsa44Ed25519, target, case_insensitive).unwrap()
    }

    /// The 42 searched characters for a rho, from an ordinary base64 encoder.
    fn rho_text(rho: &[u8; 32]) -> String {
        let mut bytes = [0u8; 33];
        bytes[..32].copy_from_slice(rho);
        Base64::encode_string(&bytes)[..MLDSA_SEARCHABLE_LEN].to_owned()
    }

    /// The search kernel (ChaCha20 seeds, Keccak, matching) against the CPU
    /// for every seed it tries. Returns the rhos and the hit count.
    fn check_kernel(
        matcher: &Matcher,
        key: &[u8; 32],
        grid: u32,
        blocks: u32,
    ) -> (Vec<[u8; 32]>, usize) {
        let Some(gpu) = gpu() else {
            return (Vec::new(), 0);
        };
        let nonce = launch_nonce(3);
        let (rhos, hits) = dump(gpu, matcher, key, &nonce, grid, blocks).unwrap();
        assert_eq!(rhos.len(), (grid * THREADS_PER_GROUP * blocks * 2) as usize);
        let keystream = chacha_keystream(key, &nonce, 0, (rhos.len() / 2) as u32);
        par_check(&rhos, |i, rho| {
            let seed: [u8; 32] = keystream[32 * i..32 * i + 32].try_into().unwrap();
            assert_eq!(rho, &keys::rho_from_seed(&seed), "rho {i}");
            assert_eq!(hits[i], matcher.matches_rho(rho), "match decision for {i}");
        });
        let count = hits.iter().filter(|h| **h).count();
        (rhos, count)
    }

    #[test]
    fn kernel_matches_cpu() {
        let mut key = [0u8; 32];
        OsRng.fill_bytes(&mut key);
        // Lengths 1 to 3 exercise the two fast masks and the full check; the
        // characters cover both ends of each class of the base64 alphabet.
        for (target, fold) in [
            ("A", false),
            ("/", false),
            ("Zz", false),
            ("a0", true),
            ("9+", false),
            ("zZ", true),
            ("Ab0", false),
            ("z9/", true),
            ("abcd", true),
        ] {
            let matcher = mldsa_matcher(target, fold);
            let (rhos, hits) = check_kernel(&matcher, &key, groups_for(1 << 16, 8), 8);
            if !rhos.is_empty() && target.len() <= 3 {
                assert!(hits > 0 && hits < rhos.len(), "{target}: {hits} hits");
            }
            // Cross-check the matcher itself against real base64 text.
            for rho in rhos.iter().take(2000) {
                let text = rho_text(rho);
                let found = if fold {
                    text.to_ascii_lowercase()
                        .contains(&target.to_ascii_lowercase())
                } else {
                    text.contains(target)
                };
                assert_eq!(matcher.matches_rho(rho), found, "{target} in {text}");
            }
        }
    }

    /// Long targets taken from keys the kernel will see again, at the start,
    /// the middle and the very end of the searched text.
    #[test]
    fn kernel_finds_long_targets_at_every_position() {
        let mut key = [0u8; 32];
        OsRng.fill_bytes(&mut key);
        let groups = groups_for(1 << 11, 2);
        let (rhos, _) = check_kernel(&mldsa_matcher("A", false), &key, groups, 2);
        if rhos.is_empty() {
            return;
        }
        for (index, start, len) in [
            (0usize, 0usize, MLDSA_SEARCHABLE_LEN),
            (1, 0, 20),
            (rhos.len() / 2, 11, 20),
            (rhos.len() - 1, MLDSA_SEARCHABLE_LEN - 20, 20),
            (7, MLDSA_SEARCHABLE_LEN - 1, 1),
            (9, MLDSA_SEARCHABLE_LEN - 2, 2),
            (11, MLDSA_SEARCHABLE_LEN - 3, 3),
        ] {
            let text = rho_text(&rhos[index]);
            let target = &text[start..start + len];
            for fold in [false, true] {
                let matcher = mldsa_matcher(target, fold);
                assert!(matcher.matches_rho(&rhos[index]));
                // check_kernel compares every decision with the CPU, so this
                // also proves the kernel found key `index`.
                let (_, hits) = check_kernel(&matcher, &key, groups, 2);
                assert!(hits >= 1, "{target}");
            }
        }
    }

    #[test]
    fn search_returns_verified_key() {
        let Some(gpu) = gpu() else { return };
        let matcher = mldsa_matcher("Yegor", true);
        let total = AtomicU64::new(0);
        let stop = AtomicBool::new(false);
        let key = gpu
            .search_mldsa(&matcher, &total, &stop)
            .unwrap()
            .expect("a key");
        assert!(rho_text(key.rho()).to_ascii_lowercase().contains("yegor"));
        assert!(keys::tests::searched_text(&key.public_line())
            .to_ascii_lowercase()
            .contains("yegor"));
        assert!(total.load(Ordering::Relaxed) >= gpu.mldsa_keys_per_launch());
        assert!(stop.load(Ordering::Relaxed));
    }

    #[test]
    fn search_stops_when_asked() {
        let Some(gpu) = gpu() else { return };
        let matcher = mldsa_matcher(&"z".repeat(40), false);
        let stop = AtomicBool::new(true);
        assert!(gpu
            .search_mldsa(&matcher, &AtomicU64::new(0), &stop)
            .unwrap()
            .is_none());
    }

    #[test]
    fn block_counter_cannot_wrap() {
        for threads in [1u64, 64, 1 << 17, 1 << 22, 3_000_017, u32::MAX as u64] {
            let max = max_blocks_per_thread(threads) as u64;
            assert!(max >= 1, "{threads}");
            assert!(threads * max <= u32::MAX as u64, "{threads}");
            assert!(threads * (max + 1) > u32::MAX as u64, "{threads}");
        }
    }

    /// The result words of the search kernel (block, which seed of the block,
    /// rho), checked as a real search checks them, until a match from each
    /// seed of a block has verified. The dump kernel used by the other tests
    /// does not write these words.
    #[test]
    fn search_kernel_reports_matches_that_verify() {
        let Some(gpu) = gpu() else { return };
        // A four-letter target matches about once in a launch of one
        // ChaCha20 block per thread. A more common one matches many times,
        // and then the first match claimed is nearly always the first seed of
        // its block, because each thread tries that seed first.
        let matcher = mldsa_matcher("aB9z", false);
        let mut seen = [false; 2];
        for launch in 0..2000 {
            let mut key = [0u8; 32];
            OsRng.fill_bytes(&mut key);
            let nonce = launch_nonce(launch);
            // A fresh session for each launch, as in a search: the found flag
            // stays set after a match.
            let mut session = gpu.mldsa_session().unwrap();
            let found = session
                .launch(&param_words(&key, &nonce, &matcher, 1))
                .unwrap();
            if found[0] == 0 {
                continue;
            }
            verify(&matcher, &key, &nonce, &found).unwrap();
            seen[found[2] as usize] = true;
            if seen == [true, true] {
                return;
            }
        }
        panic!("2000 launches did not report a match from both seeds of a block");
    }

    #[test]
    fn verify_rejects_tampered_results() {
        let matcher = mldsa_matcher("A", true);
        let mut key = [0u8; 32];
        OsRng.fill_bytes(&mut key);
        let nonce = launch_nonce(0);
        // Find a real match on the CPU, then corrupt the report.
        let keystream = chacha_keystream(&key, &nonce, 0, 64);
        let (index, rho) = (0..128)
            .map(|i| {
                let seed: [u8; 32] = keystream[32 * i..32 * i + 32].try_into().unwrap();
                (i, keys::rho_from_seed(&seed))
            })
            .find(|(_, rho)| matcher.matches_rho(rho))
            .expect("a match among 128 seeds");
        let mut found = [0u32; RESULT_WORDS];
        found[0] = 1;
        found[1] = (index / 2) as u32;
        found[2] = (index % 2) as u32;
        for (word, chunk) in found[3..].iter_mut().zip(rho.as_chunks::<4>().0) {
            *word = u32::from_le_bytes(*chunk);
        }

        let key_pair = verify(&matcher, &key, &nonce, &found).unwrap();
        assert_eq!(key_pair.rho(), &rho);
        let mut wrong_rho = found;
        wrong_rho[3] ^= 1;
        assert!(verify(&matcher, &key, &nonce, &wrong_rho).is_err());
        let mut wrong_half = found;
        wrong_half[2] ^= 1;
        assert!(verify(&matcher, &key, &nonce, &wrong_half).is_err());
        let mut bad_half = found;
        bad_half[2] = 2;
        assert!(verify(&matcher, &key, &nonce, &bad_half).is_err());
        let other = mldsa_matcher(&"z".repeat(30), false);
        assert!(verify(&other, &key, &nonce, &found).is_err());
    }

    /// Long run: about 67 million seeds through the real search kernel, each
    /// checked against the CPU. `cargo test --release -- --ignored`.
    #[test]
    #[ignore]
    fn soak_kernel_against_cpu() {
        if gpu().is_none() {
            return;
        }
        let mut total = 0;
        for round in 0..16 {
            let mut key = [0u8; 32];
            OsRng.fill_bytes(&mut key);
            let matcher = mldsa_matcher(if round % 2 == 0 { "qr" } else { "Q" }, round % 4 < 2);
            total += check_kernel(&matcher, &key, groups_for(1 << 22, 32), 32)
                .0
                .len();
        }
        eprintln!("checked {total} GPU-derived public seeds against the CPU");
        assert!(total >= 64_000_000);
    }
}
