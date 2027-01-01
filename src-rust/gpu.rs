//! Key search on the GPU: NVIDIA GPUs through CUDA on Linux and Windows,
//! Apple GPUs through Metal on macOS.
//!
//! Each backend compiles and launches the kernels. This module holds what the
//! backends share: the kernel parameter layout, the search loop, the self-test
//! and the CPU-side verification. Whether a usable GPU exists is decided at
//! run time; without one the caller falls back to the CPU search.
//!
//! The kernel computes only the public seed rho of each candidate, one Keccak
//! permutation, and tests the 42 characters it fills (see `crate::mldsa`).
//! The GPU only proposes candidates. Every match is re-derived and checked on
//! the CPU (see [`verify`]) before it is returned, so a GPU or driver fault
//! can cost time but cannot produce a wrong or weak key.

#[cfg(not(target_os = "macos"))]
mod cuda;
#[cfg(not(target_os = "macos"))]
use cuda as backend;
#[cfg(target_os = "macos")]
mod metal;
#[cfg(target_os = "macos")]
use metal as backend;

pub use backend::{device_count, Gpu};

use crate::mldsa::{self as keys, CompositeKey};
use crate::search::{KeyType, Matcher};
use chacha20::cipher::{KeyIvInit, StreamCipher, StreamCipherSeek};
use chacha20::ChaCha20;
use ssh_key::rand_core::{OsRng, RngCore};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use zeroize::Zeroizing;

// Kernel parameter and result layout in 32-bit words. The kernels document
// it; `param_words` and `verify` follow it.
const PARAM_WORDS: usize = 98;
/// The ChaCha20 key and nonce, which start the parameters.
const KEY_WORDS: usize = 11;
const DOMAIN_OFFSET: usize = 13;
const MASK_OFFSET: usize = 14;
const RESULT_WORDS: usize = 11;

/// Opens the selected GPUs, or all of them when `selection` is `None`, in
/// parallel, to search for `key_type` keys; each runs its own self-test. A
/// GPU the user named must work. When using all GPUs, one that fails is
/// skipped and reported in the second return value, as long as at least one
/// works.
pub fn open_gpus(
    selection: Option<&[usize]>,
    key_type: KeyType,
) -> Result<(Vec<Gpu>, Vec<String>), String> {
    let ordinals: Vec<usize> = match selection {
        Some(list) => list.to_vec(),
        None => (0..device_count()?).collect(),
    };
    let opened: Vec<(usize, Result<Gpu, String>)> = std::thread::scope(|scope| {
        let handles: Vec<_> = ordinals
            .iter()
            .map(|&ordinal| (ordinal, scope.spawn(move || Gpu::open(ordinal, key_type))))
            .collect();
        handles
            .into_iter()
            .map(|(ordinal, handle)| {
                let result = handle
                    .join()
                    .unwrap_or_else(|_| Err("setup thread panicked".into()));
                (ordinal, result)
            })
            .collect()
    });

    let mut gpus = Vec::new();
    let mut skipped = Vec::new();
    for (ordinal, result) in opened {
        match result {
            Ok(gpu) => gpus.push(gpu),
            Err(e) if selection.is_some() => return Err(format!("GPU {ordinal}: {e}")),
            Err(e) => skipped.push(format!("GPU {ordinal}: {e}")),
        }
    }
    if gpus.is_empty() {
        return Err(skipped.join("; "));
    }
    Ok((gpus, skipped))
}

impl Gpu {
    /// Compares the GPU's ChaCha20 with the `chacha20` crate, and one launch
    /// of the real search kernel with the CPU: rho and the match decision for
    /// every seed. Catches driver or compiler faults before any search runs.
    fn self_test(&self) -> Result<(), String> {
        let fail = |what: &str| format!("GPU self-test failed ({what}); not using the GPU");

        let mut key = [0u8; 32];
        let mut nonce = [0u8; 12];
        OsRng.fill_bytes(&mut key);
        OsRng.fill_bytes(&mut nonce);
        let blocks = self.chacha_blocks(&key_words(&key, &nonce), 1000, 64)?;
        if blocks != chacha_reference(&key, &nonce, 1000, 64) {
            return Err(fail("ChaCha20"));
        }

        let key_type = self.key_type();
        let matcher = Matcher::new(key_type, "aB", true)?;
        let (rhos, hits) = dump(self, &matcher, &key, &nonce, 1, 4)?;
        let keystream = Zeroizing::new(chacha_keystream(&key, &nonce, 0, (rhos.len() / 2) as u32));
        for (i, (rho, hit)) in rhos.iter().zip(&hits).enumerate() {
            let seed: [u8; 32] = keystream[32 * i..32 * i + 32].try_into().expect("32 bytes");
            if rho != &keys::rho_from_seed(key_type, &seed) || *hit != matcher.matches_rho(rho) {
                return Err(fail("search kernel"));
            }
        }
        Ok(())
    }

    /// Fails unless this GPU was opened, and so self-tested, for `key_type`
    /// keys.
    fn require(&self, key_type: KeyType) -> Result<(), String> {
        if self.key_type() == key_type {
            return Ok(());
        }
        Err(format!(
            "GPU {} was opened for {} keys, not {} keys",
            self.ordinal(),
            self.key_type().name(),
            key_type.name()
        ))
    }

    /// Searches for a key of the matcher's type until a verified match is
    /// found or `stop` is set.
    pub fn search(
        &self,
        matcher: &Matcher,
        total: &AtomicU64,
        stop: &AtomicBool,
    ) -> Result<Option<CompositeKey>, String> {
        self.require(matcher.key_type())?;
        let blocks = self.blocks_per_thread();
        let mut session = self.session()?;
        let outcome = search_loop(self.keys_per_launch(), total, stop, |key, nonce| {
            session.launch(&param_words(key, nonce, matcher, blocks))
        })
        .and_then(|found| match found {
            Some((key, nonce, found)) => verify(matcher, &key, &nonce, &found).map(Some),
            None => Ok(None),
        });
        // The ChaCha20 key in the parameter buffer would let anyone reading
        // GPU memory recompute the seeds of the last launch, including a
        // winning one.
        finish_search(outcome, session.wipe())
    }
}

/// A match as the search kernel reports it, with the ChaCha20 key and nonce
/// of the launch that found it.
type Found = (Zeroizing<[u8; 32]>, [u8; 12], [u32; RESULT_WORDS]);

/// Runs `launch` again and again, each time with a fresh ChaCha20 key, until
/// it reports a match or `stop` is set. The match is not verified yet.
fn search_loop(
    keys_per_launch: u64,
    total: &AtomicU64,
    stop: &AtomicBool,
    mut launch: impl FnMut(&[u8; 32], &[u8; 12]) -> Result<[u32; RESULT_WORDS], String>,
) -> Result<Option<Found>, String> {
    let mut launch_index = 0u64;
    while !stop.load(Ordering::Relaxed) {
        // A fresh ChaCha20 key from the OS for every launch, so no keystream
        // block is ever used twice.
        let mut key = Zeroizing::new([0u8; 32]);
        OsRng
            .try_fill_bytes(&mut key[..])
            .map_err(|e| format!("reading system randomness: {e}"))?;
        let nonce = launch_nonce(launch_index);

        let found = launch(&key, &nonce)?;
        total.fetch_add(keys_per_launch, Ordering::Relaxed);

        if found[0] != 0 {
            stop.store(true, Ordering::Relaxed);
            return Ok(Some((key, nonce, found)));
        }
        launch_index += 1;
    }
    Ok(None)
}

/// The result of a search, unless clearing the GPU's copy of the ChaCha20 key
/// failed.
fn finish_search<K>(
    outcome: Result<Option<K>, String>,
    wiped: Result<(), String>,
) -> Result<Option<K>, String> {
    match (outcome, wiped) {
        (Ok(key), Ok(())) => Ok(key),
        (Ok(_), Err(e)) => Err(format!("clearing GPU memory: {e}")),
        (Err(e), _) => Err(e),
    }
}

/// Rebuilds a GPU match on the CPU: the seed from an audited ChaCha20, rho
/// from the CPU's Keccak, the pattern test from [`Matcher`], and then the
/// whole key from the `ml-dsa` crate, which must agree (see
/// [`keys::finish`]). Only a key that passes all of them is ever returned.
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
    if keys::rho_from_seed(matcher.key_type(), &seed) != reported {
        return Err("GPU result failed verification (public seed mismatch); this is a bug".into());
    }
    if !matcher.matches_rho(&reported) {
        return Err("GPU result failed verification (pattern mismatch); this is a bug".into());
    }
    keys::finish(matcher, &seed)
}

/// The rho the search kernel reports with a match (result words 3 to 10).
fn reported_bytes(found: &[u32; RESULT_WORDS]) -> [u8; 32] {
    let mut reported = [0u8; 32];
    for (chunk, word) in reported
        .as_chunks_mut::<4>()
        .0
        .iter_mut()
        .zip(&found[3..11])
    {
        chunk.copy_from_slice(&word.to_le_bytes());
    }
    reported
}

/// The nonce only has to differ between launches that share a key; keys are
/// never shared, so this is defence in depth.
fn launch_nonce(launch_index: u64) -> [u8; 12] {
    let mut nonce = [0u8; 12];
    nonce[..8].copy_from_slice(&launch_index.to_le_bytes());
    nonce
}

/// The most ChaCha20 blocks per thread that `threads` threads can use in one
/// launch. Thread t uses blocks t * n to (t + 1) * n - 1, and the block counter
/// has 32 bits, so a larger n would wrap the counter and reuse seeds.
fn max_blocks_per_thread(threads: u64) -> u32 {
    (u32::MAX as u64 / threads.max(1)) as u32
}

/// The ChaCha20 key and nonce as the kernels take them.
fn key_words(key: &[u8; 32], nonce: &[u8; 12]) -> Zeroizing<[u32; KEY_WORDS]> {
    let mut words = Zeroizing::new([0u32; KEY_WORDS]);
    for (word, chunk) in words[..8].iter_mut().zip(key.as_chunks::<4>().0) {
        *word = u32::from_le_bytes(*chunk);
    }
    for (word, chunk) in words[8..].iter_mut().zip(nonce.as_chunks::<4>().0) {
        *word = u32::from_le_bytes(*chunk);
    }
    words
}

/// Parameter block of the search kernels; the layout is documented in
/// vanity.cu.
fn param_words(
    key: &[u8; 32],
    nonce: &[u8; 12],
    matcher: &Matcher,
    blocks_per_thread: u32,
) -> Zeroizing<[u32; PARAM_WORDS]> {
    let mut words = Zeroizing::new([0u32; PARAM_WORDS]);
    words[..KEY_WORDS].copy_from_slice(&key_words(key, nonce)[..]);
    let masks = matcher.masks();
    words[11] = masks.len() as u32;
    words[12] = blocks_per_thread;
    words[DOMAIN_OFFSET] = matcher.key_type().rho_domain();
    for (pair, mask) in words[MASK_OFFSET..]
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
    gpu.dump(&words, grid, blocks_per_thread)
}

/// `count` ChaCha20 blocks starting at block `first`, from the `chacha20` crate.
fn chacha_keystream(key: &[u8; 32], nonce: &[u8; 12], first: u32, count: u32) -> Vec<u8> {
    let mut cipher = ChaCha20::new(key.into(), nonce.into());
    cipher.seek(first as u64 * 64);
    let mut out = vec![0u8; 64 * count as usize];
    cipher.apply_keystream(&mut out);
    out
}

fn chacha_reference(key: &[u8; 32], nonce: &[u8; 12], first: u32, count: u32) -> Vec<u32> {
    chacha_keystream(key, nonce, first, count)
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| u32::from_le_bytes(*c))
        .collect()
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use crate::gpu::backend::THREADS_PER_GROUP;
    use crate::search::SEARCHABLE_LEN;
    use base64ct::{Base64, Encoding};
    use sha2::{Digest, Sha256};
    use std::sync::OnceLock;

    /// GPU 0, opened for `key_type` keys. Without a GPU the tests pass
    /// trivially, unless REQUIRE_GPU=1 is set. A GPU that exists but does not
    /// open, for example because its kernel does not compile or its self-test
    /// fails, always fails the test.
    pub(in crate::gpu) fn gpu(key_type: KeyType) -> Option<&'static Gpu> {
        static GPUS: [OnceLock<Option<Gpu>>; 2] = [OnceLock::new(), OnceLock::new()];
        let slot = KeyType::ALL
            .iter()
            .position(|t| *t == key_type)
            .expect("a known key type");
        GPUS[slot]
            .get_or_init(|| {
                if !gpu_present() {
                    return None;
                }
                let gpu = Gpu::open(0, key_type)
                    .unwrap_or_else(|e| panic!("GPU 0 exists but does not work: {e}"));
                Some(gpu)
            })
            .as_ref()
    }

    /// Whether the machine has a GPU to test. Panics when it has none and
    /// REQUIRE_GPU is set.
    pub(crate) fn gpu_present() -> bool {
        match device_count() {
            Ok(_) => true,
            Err(e) if std::env::var_os("REQUIRE_GPU").is_some() => {
                panic!("REQUIRE_GPU is set but: {e}")
            }
            Err(e) => {
                eprintln!("skipping GPU test: {e}");
                false
            }
        }
    }

    fn random_key() -> [u8; 32] {
        let mut key = [0u8; 32];
        OsRng.fill_bytes(&mut key);
        key
    }

    /// Runs `check` over `items` on every CPU thread.
    fn par_check<T: Sync>(items: &[T], check: impl Fn(usize, &T) + Sync) {
        let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
        let chunk = items.len().div_ceil(threads).max(1);
        std::thread::scope(|s| {
            for (c, part) in items.chunks(chunk).enumerate() {
                let check = &check;
                s.spawn(move || {
                    for (i, item) in part.iter().enumerate() {
                        check(c * chunk + i, item);
                    }
                });
            }
        });
    }

    /// Reads `#define NAME value` from the backend's kernel source.
    pub(in crate::gpu) fn kernel_define(name: &str) -> u32 {
        define(backend::SOURCE, name)
    }

    fn define(source: &str, name: &str) -> u32 {
        let prefix = format!("#define {name} ");
        let line = source.lines().find(|l| l.starts_with(&prefix)).expect(name);
        line[prefix.len()..].trim().parse().expect(name)
    }

    #[test]
    fn layout_constants_match_kernel() {
        assert_eq!(kernel_define("MLDSA_SEARCHABLE") as usize, SEARCHABLE_LEN);
        assert_eq!(kernel_define("MLDSA_PARAM_WORDS") as usize, PARAM_WORDS);
        assert_eq!(kernel_define("MLDSA_DOMAIN_OFFSET") as usize, DOMAIN_OFFSET);
        assert_eq!(kernel_define("MLDSA_MASK_OFFSET") as usize, MASK_OFFSET);
        // One 64-bit mask for each of the 42 characters a target can have.
        assert_eq!(MASK_OFFSET + 2 * SEARCHABLE_LEN, PARAM_WORDS);
    }

    // Both kernels and the PTX are checked on every OS, so that a change to
    // one kernel fails a test even where the other one is not compiled.
    const CUDA_KERNEL: &str = include_str!("gpu/vanity.cu");
    const METAL_KERNEL: &str = include_str!("gpu/vanity.metal");
    const PTX: &str = include_str!("gpu/vanity.ptx");

    #[test]
    fn ptx_is_built_from_current_source() {
        let source = CUDA_KERNEL.replace("\r\n", "\n");
        let hash: String = Sha256::digest(source.as_bytes())
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        let header = PTX.lines().next().unwrap();
        assert_eq!(
            header,
            format!("// source-sha256: {hash}"),
            "vanity.ptx is stale: run src-rust/gpu/build-ptx.ps1"
        );
    }

    /// The hex literals from `marker` to the end of its initializer, without
    /// integer suffixes.
    fn hex_literals_after(source: &str, marker: &str) -> Vec<String> {
        let start = source.find(marker).expect(marker);
        let end = start + source[start..].find("};").expect(marker);
        source[start..end]
            .split(|c: char| !c.is_ascii_alphanumeric())
            .filter(|token| token.starts_with("0x"))
            .map(|token| token.trim_end_matches(['U', 'L', 'u', 'l']).to_owned())
            .collect()
    }

    /// The even bits and the odd bits of a 64-bit Keccak lane.
    fn interleave(lane: u64) -> (u32, u32) {
        let (mut even, mut odd) = (0u32, 0u32);
        for i in 0..32 {
            even |= ((lane >> (2 * i)) as u32 & 1) << i;
            odd |= ((lane >> (2 * i + 1)) as u32 & 1) << i;
        }
        (even, odd)
    }

    #[test]
    fn kernels_share_constants_and_layout() {
        // Metal keeps the Keccak round constants bit-interleaved: the even
        // bits of each constant, then its odd bits.
        let interleaved: Vec<String> = hex_literals_after(CUDA_KERNEL, "KECCAK_RC[24] =")
            .iter()
            .flat_map(|hex| {
                let (even, odd) = interleave(u64::from_str_radix(&hex[2..], 16).unwrap());
                [format!("0x{even:08x}"), format!("0x{odd:08x}")]
            })
            .collect();
        assert_eq!(interleaved.len(), 48);
        assert_eq!(
            interleaved,
            hex_literals_after(METAL_KERNEL, "KECCAK_RC_INTERLEAVED[24] =")
        );
        for name in [
            "MLDSA_SEARCHABLE",
            "MLDSA_PARAM_WORDS",
            "MLDSA_DOMAIN_OFFSET",
            "MLDSA_MASK_OFFSET",
        ] {
            assert_eq!(
                define(CUDA_KERNEL, name),
                define(METAL_KERNEL, name),
                "{name}"
            );
        }
        // Neither kernel may fix the key type: what is hashed after the seed
        // comes from the parameters.
        for kernel in [CUDA_KERNEL, METAL_KERNEL] {
            assert!(kernel.contains("params[MLDSA_DOMAIN_OFFSET]"));
            assert!(!kernel.contains("0x1f0404U") && !kernel.contains("0x1f0404u"));
        }
    }

    #[test]
    fn chacha20_matches_rfc8439_and_crate() {
        let Some(gpu) = gpu(KeyType::DEFAULT) else {
            return;
        };
        // RFC 8439 section 2.3.2.
        let key: [u8; 32] = core::array::from_fn(|i| i as u8);
        let nonce = [0, 0, 0, 9, 0, 0, 0, 0x4a, 0, 0, 0, 0];
        let expected = "10f1e7e4d13b5915500fdd1fa32071c4c7d1f4c733c068030422aa9ac3d46c4e\
                        d2826446079faa0914c2d705d98b02a2b5129cd1de164eb9cbd083e8a2503c4e";
        let words = gpu.chacha_blocks(&key_words(&key, &nonce), 1, 1).unwrap();
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let hex: String = bytes.iter().map(|b| format!("{b:02x}")).collect();
        assert_eq!(hex, expected);
        assert_eq!(chacha_keystream(&key, &nonce, 1, 1), bytes);

        for _ in 0..8 {
            let key = random_key();
            let mut nonce = [0u8; 12];
            OsRng.fill_bytes(&mut nonce);
            let first = OsRng.next_u32() >> 4;
            assert_eq!(
                gpu.chacha_blocks(&key_words(&key, &nonce), first, 4096)
                    .unwrap(),
                chacha_reference(&key, &nonce, first, 4096)
            );
        }
    }

    /// Threadgroups for `seeds` seeds at `blocks` ChaCha20 blocks per thread,
    /// so that a test checks the same number of seeds on every backend.
    fn groups_for(seeds: u32, blocks: u32) -> u32 {
        seeds / (THREADS_PER_GROUP * blocks * 2)
    }

    /// The 42 searched characters for a rho, from an ordinary base64 encoder.
    fn rho_text(rho: &[u8; 32]) -> String {
        let mut bytes = [0u8; 33];
        bytes[..32].copy_from_slice(rho);
        Base64::encode_string(&bytes)[..SEARCHABLE_LEN].to_owned()
    }

    /// The search kernel (ChaCha20 seeds, Keccak, matching) against the CPU
    /// for every seed it tries. Returns the rhos and the hit count.
    fn check_kernel(
        matcher: &Matcher,
        key: &[u8; 32],
        grid: u32,
        blocks: u32,
    ) -> (Vec<[u8; 32]>, usize) {
        let key_type = matcher.key_type();
        let Some(gpu) = gpu(key_type) else {
            return (Vec::new(), 0);
        };
        let nonce = launch_nonce(3);
        let (rhos, hits) = dump(gpu, matcher, key, &nonce, grid, blocks).unwrap();
        assert_eq!(rhos.len(), (grid * THREADS_PER_GROUP * blocks * 2) as usize);
        let keystream = chacha_keystream(key, &nonce, 0, (rhos.len() / 2) as u32);
        par_check(&rhos, |i, rho| {
            let seed: [u8; 32] = keystream[32 * i..32 * i + 32].try_into().unwrap();
            assert_eq!(rho, &keys::rho_from_seed(key_type, &seed), "rho {i}");
            assert_eq!(hits[i], matcher.matches_rho(rho), "match decision for {i}");
        });
        let count = hits.iter().filter(|h| **h).count();
        (rhos, count)
    }

    #[test]
    fn kernel_matches_cpu() {
        let key = random_key();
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
            for key_type in KeyType::ALL {
                let matcher = Matcher::new(key_type, target, fold).unwrap();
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
    }

    /// The two key types hash the same seeds to different public seeds, and
    /// the kernel must follow the type it is asked for.
    #[test]
    fn kernel_derives_a_different_rho_for_each_key_type() {
        let key = random_key();
        let [newer, older] = KeyType::ALL;
        let groups = groups_for(1 << 11, 2);
        let rhos = |key_type| {
            let matcher = Matcher::new(key_type, "A", false).unwrap();
            check_kernel(&matcher, &key, groups, 2).0
        };
        let (a, b) = (rhos(newer), rhos(older));
        assert_eq!(a.len(), b.len());
        assert!(a.iter().zip(&b).all(|(a, b)| a != b));
    }

    /// Long targets taken from keys the kernel will see again, at the start,
    /// the middle and the very end of the searched text.
    #[test]
    fn kernel_finds_long_targets_at_every_position() {
        let key = random_key();
        let key_type = KeyType::DEFAULT;
        let matcher = |target: &str, fold| Matcher::new(key_type, target, fold).unwrap();
        let groups = groups_for(1 << 11, 2);
        let (rhos, _) = check_kernel(&matcher("A", false), &key, groups, 2);
        if rhos.is_empty() {
            return;
        }
        for (index, start, len) in [
            (0usize, 0usize, SEARCHABLE_LEN),
            (1, 0, 20),
            (rhos.len() / 2, 11, 20),
            (rhos.len() - 1, SEARCHABLE_LEN - 20, 20),
            (7, SEARCHABLE_LEN - 1, 1),
            (9, SEARCHABLE_LEN - 2, 2),
            (11, SEARCHABLE_LEN - 3, 3),
        ] {
            let text = rho_text(&rhos[index]);
            let target = &text[start..start + len];
            for fold in [false, true] {
                let matcher = matcher(target, fold);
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
        for key_type in KeyType::ALL {
            let Some(gpu) = gpu(key_type) else { return };
            let matcher = Matcher::new(key_type, "Yegor", true).unwrap();
            let total = AtomicU64::new(0);
            let stop = AtomicBool::new(false);
            let key = gpu.search(&matcher, &total, &stop).unwrap().expect("a key");
            assert_eq!(key.key_type(), key_type);
            assert!(rho_text(key.rho()).to_ascii_lowercase().contains("yegor"));
            assert!(keys::tests::searched_text(key_type, &key.public_line())
                .to_ascii_lowercase()
                .contains("yegor"));
            assert!(total.load(Ordering::Relaxed) >= gpu.keys_per_launch());
            assert!(stop.load(Ordering::Relaxed));
        }
    }

    #[test]
    fn search_stops_when_asked() {
        let Some(gpu) = gpu(KeyType::DEFAULT) else {
            return;
        };
        let matcher = Matcher::new(KeyType::DEFAULT, &"z".repeat(40), false).unwrap();
        let stop = AtomicBool::new(true);
        assert!(gpu
            .search(&matcher, &AtomicU64::new(0), &stop)
            .unwrap()
            .is_none());
    }

    /// A GPU is self-tested for one key type and searches only for that one.
    #[test]
    fn search_refuses_the_other_key_type() {
        let [newer, older] = KeyType::ALL;
        let Some(gpu) = gpu(newer) else { return };
        let matcher = Matcher::new(older, "A", false).unwrap();
        let stop = AtomicBool::new(false);
        let err = gpu
            .search(&matcher, &AtomicU64::new(0), &stop)
            .err()
            .expect("an error");
        assert!(
            err.contains("was opened for mldsa87-p384 keys, not mldsa44-ed25519 keys"),
            "{err}"
        );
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

    #[test]
    fn parameters_carry_the_key_type() {
        let (key, nonce) = (random_key(), launch_nonce(5));
        for key_type in KeyType::ALL {
            let matcher = Matcher::new(key_type, "ab", true).unwrap();
            let words = param_words(&key, &nonce, &matcher, 77);
            assert_eq!(words[..KEY_WORDS], key_words(&key, &nonce)[..]);
            assert_eq!(words[11], 2);
            assert_eq!(words[12], 77);
            assert_eq!(words[DOMAIN_OFFSET], key_type.rho_domain());
            let masks = matcher.masks();
            assert_eq!(words[MASK_OFFSET] as u64, masks[0] & 0xffff_ffff);
            assert_eq!(words[MASK_OFFSET + 3] as u64, masks[1] >> 32);
            assert!(words[MASK_OFFSET + 4..].iter().all(|w| *w == 0));
        }
    }

    /// The result words of the search kernel (block, which seed of the block,
    /// rho), checked as a real search checks them, until a match from each
    /// seed of a block has verified. The dump kernel used by the other tests
    /// does not write these words.
    #[test]
    fn search_kernel_reports_matches_that_verify() {
        for key_type in KeyType::ALL {
            let Some(gpu) = gpu(key_type) else { return };
            // A four-letter target matches about once in a launch of one
            // ChaCha20 block per thread. A more common one matches many
            // times, and then the first match claimed is nearly always the
            // first seed of its block, because each thread tries that seed
            // first.
            let matcher = Matcher::new(key_type, "aB9z", false).unwrap();
            let mut seen = [false; 2];
            for launch in 0..2000 {
                let key = random_key();
                let nonce = launch_nonce(launch);
                // A fresh session for each launch, as in a search: the found
                // flag stays set after a match.
                let mut session = gpu.session().unwrap();
                let found = session
                    .launch(&param_words(&key, &nonce, &matcher, 1))
                    .unwrap();
                if found[0] == 0 {
                    continue;
                }
                verify(&matcher, &key, &nonce, &found).unwrap();
                seen[found[2] as usize] = true;
                if seen == [true, true] {
                    break;
                }
            }
            assert_eq!(
                seen,
                [true, true],
                "2000 launches did not report a match from both seeds of a block"
            );
        }
    }

    #[test]
    fn verify_rejects_tampered_results() {
        for key_type in KeyType::ALL {
            let matcher = Matcher::new(key_type, "A", true).unwrap();
            let key = random_key();
            let nonce = launch_nonce(0);
            // Find a real match on the CPU, then corrupt the report.
            let keystream = chacha_keystream(&key, &nonce, 0, 64);
            let (index, rho) = (0..128)
                .map(|i| {
                    let seed: [u8; 32] = keystream[32 * i..32 * i + 32].try_into().unwrap();
                    (i, keys::rho_from_seed(key_type, &seed))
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
            assert_eq!(key_pair.key_type(), key_type);
            let mut wrong_rho = found;
            wrong_rho[3] ^= 1;
            assert!(verify(&matcher, &key, &nonce, &wrong_rho).is_err());
            let mut wrong_half = found;
            wrong_half[2] ^= 1;
            assert!(verify(&matcher, &key, &nonce, &wrong_half).is_err());
            let mut bad_half = found;
            bad_half[2] = 2;
            assert!(verify(&matcher, &key, &nonce, &bad_half).is_err());
            let other = Matcher::new(key_type, &"z".repeat(30), false).unwrap();
            assert!(verify(&other, &key, &nonce, &found).is_err());
            // A report made for the other key type has the wrong rho.
            let other_type = KeyType::ALL.into_iter().find(|t| *t != key_type).unwrap();
            let other_type = Matcher::new(other_type, "A", true).unwrap();
            assert!(verify(&other_type, &key, &nonce, &found).is_err());
        }
    }

    /// Long run: about 67 million seeds through the real search kernel, each
    /// checked against the CPU. `cargo test --release -- --ignored`.
    #[test]
    #[ignore]
    fn soak_kernel_against_cpu() {
        if gpu(KeyType::DEFAULT).is_none() {
            return;
        }
        let mut total = 0;
        for round in 0..16 {
            let key = random_key();
            let key_type = KeyType::ALL[round % 2];
            let matcher = Matcher::new(
                key_type,
                if round % 4 < 2 { "qr" } else { "Q" },
                round % 8 < 4,
            )
            .unwrap();
            total += check_kernel(&matcher, &key, groups_for(1 << 22, 32), 32)
                .0
                .len();
        }
        eprintln!("checked {total} GPU-derived public seeds against the CPU");
        assert!(total >= 64_000_000);
    }
}
