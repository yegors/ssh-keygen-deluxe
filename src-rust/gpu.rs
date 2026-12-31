//! Key search on the GPU: NVIDIA GPUs through CUDA on Linux and Windows,
//! Apple GPUs through Metal on macOS.
//!
//! Each backend compiles and launches the kernels. This module holds what the
//! backends share: the kernel parameter layout, the search loop, the self-test
//! and the CPU-side verification. Whether a usable GPU exists is decided at
//! run time; without one the caller falls back to the CPU search.
//!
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

/// The search for ssh-mldsa44-ed25519 keys, on either backend.
mod mldsa;

pub use backend::{device_count, Gpu};

use crate::search::{KeyType, Matcher};
use chacha20::cipher::{KeyIvInit, StreamCipher, StreamCipherSeek};
use chacha20::ChaCha20;
use ed25519_dalek::SigningKey;
use ssh_key::rand_core::{OsRng, RngCore};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use zeroize::Zeroizing;

// Kernel parameter and result sizes in 32-bit words. The kernels document the
// layouts; `param_words` and `verify` follow them.
const PARAM_WORDS: usize = 24;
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
    /// Compares the GPU with the CPU libraries on the RFC 8032 key and on
    /// random seeds, and its ChaCha20 with the `chacha20` crate. Catches
    /// driver or compiler faults before any search runs.
    fn self_test(&self) -> Result<(), String> {
        let fail = |what: &str| format!("GPU self-test failed ({what}); not using the GPU");

        let mut seeds = vec![[0u8; 32]; 256];
        seeds[0] = hex32("9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60");
        for seed in &mut seeds[1..] {
            OsRng.fill_bytes(seed);
        }
        let derived = self.derive_public_keys(&seeds)?;
        if derived[0] != hex32("d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a") {
            return Err(fail("RFC 8032 test vector"));
        }
        for (seed, public) in seeds.iter().zip(&derived) {
            if SigningKey::from_bytes(seed).verifying_key().as_bytes() != public {
                return Err(fail("key derivation"));
            }
        }

        let mut key = [0u8; 32];
        let mut nonce = [0u8; 12];
        OsRng.fill_bytes(&mut key);
        OsRng.fill_bytes(&mut nonce);
        let blocks = self.chacha_blocks(&param_words(&key, &nonce, None), 1000, 64)?;
        if blocks != chacha_reference(&key, &nonce, 1000, 64) {
            return Err(fail("ChaCha20"));
        }

        // One group of the real search kernel: seeds, batched inversion,
        // encoding and the match decision, for every key it produces.
        let matcher = Matcher::new("A", false)?;
        let (pubs, hits) = self.search_dump(&param_words(&key, &nonce, Some(&matcher)), 1)?;
        let keystream = Zeroizing::new(chacha_keystream(&key, &nonce, 0, (pubs.len() / 2) as u32));
        for (i, (public, hit)) in pubs.iter().zip(&hits).enumerate() {
            let seed: [u8; 32] = keystream[32 * i..32 * i + 32].try_into().expect("32 bytes");
            let expected = SigningKey::from_bytes(&seed).verifying_key().to_bytes();
            if public != &expected || *hit != matcher.matches(&expected) {
                return Err(fail("search kernel"));
            }
        }
        Ok(())
    }

    /// Fails unless this GPU was opened, and so self-tested and sized, for
    /// `key_type` keys.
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

    /// Searches for an Ed25519 key until a verified match is found or `stop`
    /// is set.
    pub fn search(
        &self,
        matcher: &Matcher,
        total: &AtomicU64,
        stop: &AtomicBool,
    ) -> Result<Option<SigningKey>, String> {
        self.require(KeyType::Ed25519)?;
        let mut session = self.search_session()?;
        let outcome = search_loop(self.keys_per_launch(), total, stop, |key, nonce| {
            let words = Zeroizing::new(param_words(key, nonce, Some(matcher)));
            session.launch(&words)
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

/// A match as a search kernel reports it, with the ChaCha20 key and nonce of
/// the launch that found it.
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

/// Rebuilds a GPU match on the CPU: the seed from an audited ChaCha20, the
/// key from ed25519-dalek, and the pattern test from [`Matcher`]. Only a key
/// that passes all three is ever returned.
fn verify(
    matcher: &Matcher,
    key: &[u8; 32],
    nonce: &[u8; 12],
    found: &[u32; RESULT_WORDS],
) -> Result<SigningKey, String> {
    let (block, half) = (found[1], found[2] as usize);
    if half > 1 {
        return Err("GPU returned an invalid result".into());
    }
    let keystream = Zeroizing::new(chacha_keystream(key, nonce, block, 1));
    let seed: [u8; 32] = keystream[32 * half..32 * half + 32]
        .try_into()
        .expect("32 bytes");
    let seed = Zeroizing::new(seed);
    let signing = SigningKey::from_bytes(&seed);

    let public = signing.verifying_key().to_bytes();
    if public != reported_bytes(found) {
        return Err("GPU result failed verification (public key mismatch); this is a bug".into());
    }
    if !matcher.matches(&public) {
        return Err("GPU result failed verification (pattern mismatch); this is a bug".into());
    }
    Ok(signing)
}

/// The 32 bytes a search kernel reports with a match (result words 3 to 10).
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

/// Kernel parameter block; the layout is documented in the kernels.
fn param_words(key: &[u8; 32], nonce: &[u8; 12], matcher: Option<&Matcher>) -> [u32; PARAM_WORDS] {
    let mut words = [0u32; PARAM_WORDS];
    for (word, chunk) in words[..8].iter_mut().zip(key.as_chunks::<4>().0) {
        *word = u32::from_le_bytes(*chunk);
    }
    for (word, chunk) in words[8..11].iter_mut().zip(nonce.as_chunks::<4>().0) {
        *word = u32::from_le_bytes(*chunk);
    }
    if let Some(matcher) = matcher {
        let needle = matcher.needle();
        words[11] = needle.len() as u32;
        words[12] = matcher.case_insensitive() as u32;
        let mut bytes = [0u8; 44];
        bytes[..needle.len()].copy_from_slice(needle);
        for (word, chunk) in words[13..].iter_mut().zip(bytes.as_chunks::<4>().0) {
            *word = u32::from_le_bytes(*chunk);
        }
    }
    words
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

fn hex32(s: &str) -> [u8; 32] {
    let mut out = [0u8; 32];
    for (i, byte) in out.iter_mut().enumerate() {
        *byte = u8::from_str_radix(&s[2 * i..2 * i + 2], 16).expect("valid hex");
    }
    out
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use crate::search::SEARCHABLE_LEN;
    use sha2::{Digest, Sha256};
    use ssh_key::public::{Ed25519PublicKey, KeyData};
    use ssh_key::PublicKey;
    use std::sync::OnceLock;

    const FIXED_PREFIX: &str = "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAI";
    const KEYS_PER_GROUP: usize =
        backend::KEYS_PER_THREAD as usize * backend::THREADS_PER_GROUP as usize;

    /// GPU 0, opened for Ed25519 keys. Without a GPU the tests pass
    /// trivially, unless REQUIRE_GPU=1 is set. A GPU that exists but does not
    /// open, for example because its kernel does not compile or its self-test
    /// fails, always fails the test.
    pub(in crate::gpu) fn gpu() -> Option<&'static Gpu> {
        static GPU: OnceLock<Option<Gpu>> = OnceLock::new();
        GPU.get_or_init(|| open_for_tests(KeyType::Ed25519))
            .as_ref()
    }

    /// GPU 0, opened for ssh-mldsa44-ed25519 keys, on the same terms.
    pub(in crate::gpu) fn mldsa_gpu() -> Option<&'static Gpu> {
        static GPU: OnceLock<Option<Gpu>> = OnceLock::new();
        GPU.get_or_init(|| open_for_tests(KeyType::Mldsa44Ed25519))
            .as_ref()
    }

    fn open_for_tests(key_type: KeyType) -> Option<Gpu> {
        if !gpu_present() {
            return None;
        }
        let gpu = Gpu::open(0, key_type)
            .unwrap_or_else(|e| panic!("GPU 0 exists but does not work: {e}"));
        Some(gpu)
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

    fn random_seeds(n: usize) -> Vec<[u8; 32]> {
        let mut seeds = vec![[0u8; 32]; n];
        for seed in &mut seeds {
            OsRng.fill_bytes(seed);
        }
        seeds
    }

    /// Runs `check` over `items` on every CPU thread.
    pub(in crate::gpu) fn par_check<T: Sync>(items: &[T], check: impl Fn(usize, &T) + Sync) {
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

    fn openssh_text(public: &[u8; 32]) -> String {
        let line = PublicKey::new(KeyData::Ed25519(Ed25519PublicKey(*public)), "")
            .to_openssh()
            .unwrap();
        line[FIXED_PREFIX.len()..].to_owned()
    }

    #[test]
    fn layout_constants_match_kernel() {
        assert_eq!(kernel_define("KEYS_PER_THREAD"), backend::KEYS_PER_THREAD);
        assert_eq!(kernel_define("PARAM_WORDS") as usize, PARAM_WORDS);
        assert_eq!(kernel_define("SEARCHABLE") as usize, SEARCHABLE_LEN);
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
        for marker in ["FE_D2 =", "FE_BX =", "FE_BY =", "SHA512_K[80] =", "iv[8] ="] {
            let cuda = hex_literals_after(CUDA_KERNEL, marker);
            assert!(!cuda.is_empty(), "{marker}");
            assert_eq!(cuda, hex_literals_after(METAL_KERNEL, marker), "{marker}");
        }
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
            "KEYS_PER_THREAD",
            "PARAM_WORDS",
            "SEARCHABLE",
            "MAX_NEEDLE",
            "MLDSA_SEARCHABLE",
            "MLDSA_PARAM_WORDS",
            "MLDSA_MASK_OFFSET",
        ] {
            assert_eq!(
                define(CUDA_KERNEL, name),
                define(METAL_KERNEL, name),
                "{name}"
            );
        }
    }

    #[test]
    fn rfc8032_test_vectors() {
        let Some(gpu) = gpu() else { return };
        let vectors = [
            (
                "9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60",
                "d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a",
            ),
            (
                "4ccd089b28ff96da9db6c346ec114e0f5b8a319f35aba624da8cf6ed4fb8a6fb",
                "3d4017c3e843895a92b70aa74d1b7ebc9c982ccf2ec4968cc0cd55f12af4660c",
            ),
            (
                "c5aa8df43f9f837bedb7442f31dcb7b166d38535076f094b85ce3a2e0b4458f7",
                "fc51cd8e6218a1a38da47ed00230f0580816ed13ba3303ac5deb911548908025",
            ),
        ];
        let seeds: Vec<_> = vectors.iter().map(|(s, _)| hex32(s)).collect();
        let derived = gpu.derive_public_keys(&seeds).unwrap();
        for ((seed, expected), got) in vectors.iter().zip(&derived) {
            assert_eq!(got, &hex32(expected), "seed {seed}");
        }
    }

    #[test]
    fn derivation_matches_ed25519_dalek() {
        let Some(gpu) = gpu() else { return };
        let seeds = random_seeds(1 << 18);
        let derived = gpu.derive_public_keys(&seeds).unwrap();
        par_check(&seeds, |i, seed| {
            assert_eq!(
                SigningKey::from_bytes(seed).verifying_key().as_bytes(),
                &derived[i],
                "seed {i}"
            );
        });
    }

    #[test]
    fn derivation_handles_extreme_seeds() {
        let Some(gpu) = gpu() else { return };
        let mut seeds = vec![[0u8; 32], [0xff; 32], [0x80; 32], [0x01; 32]];
        for i in 0..32 {
            let mut s = [0u8; 32];
            s[i] = 1;
            seeds.push(s);
        }
        let derived = gpu.derive_public_keys(&seeds).unwrap();
        for (seed, got) in seeds.iter().zip(&derived) {
            assert_eq!(SigningKey::from_bytes(seed).verifying_key().as_bytes(), got);
        }
    }

    #[test]
    fn chacha20_matches_rfc8439_and_crate() {
        let Some(gpu) = gpu() else { return };
        // RFC 8439 section 2.3.2.
        let key: [u8; 32] = core::array::from_fn(|i| i as u8);
        let nonce = [0, 0, 0, 9, 0, 0, 0, 0x4a, 0, 0, 0, 0];
        let expected = "10f1e7e4d13b5915500fdd1fa32071c4c7d1f4c733c068030422aa9ac3d46c4e\
                        d2826446079faa0914c2d705d98b02a2b5129cd1de164eb9cbd083e8a2503c4e";
        let words = gpu
            .chacha_blocks(&param_words(&key, &nonce, None), 1, 1)
            .unwrap();
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let hex: String = bytes.iter().map(|b| format!("{b:02x}")).collect();
        assert_eq!(hex, expected);
        assert_eq!(chacha_keystream(&key, &nonce, 1, 1), bytes);

        for _ in 0..8 {
            let mut key = [0u8; 32];
            let mut nonce = [0u8; 12];
            OsRng.fill_bytes(&mut key);
            OsRng.fill_bytes(&mut nonce);
            let first = OsRng.next_u32() >> 4;
            assert_eq!(
                gpu.chacha_blocks(&param_words(&key, &nonce, None), first, 4096)
                    .unwrap(),
                chacha_reference(&key, &nonce, first, 4096)
            );
        }
    }

    /// The full search kernel (ChaCha20 seeds, batched inversion, base64,
    /// matching) against the CPU for every key it produces.
    fn check_search_kernel(target: &str, case_insensitive: bool, groups: u32) -> (usize, usize) {
        let Some(gpu) = gpu() else { return (0, 0) };
        let matcher = Matcher::new(target, case_insensitive).unwrap();
        let mut key = [0u8; 32];
        OsRng.fill_bytes(&mut key);
        let nonce = launch_nonce(7);
        let (pubs, hits) = gpu
            .search_dump(&param_words(&key, &nonce, Some(&matcher)), groups)
            .unwrap();
        assert_eq!(pubs.len(), groups as usize * KEYS_PER_GROUP);
        let keystream = chacha_keystream(&key, &nonce, 0, (pubs.len() / 2) as u32);

        par_check(&pubs, |i, public| {
            let seed: [u8; 32] = keystream[32 * i..32 * i + 32].try_into().unwrap();
            let expected = SigningKey::from_bytes(&seed).verifying_key().to_bytes();
            assert_eq!(public, &expected, "key {i}");
            assert_eq!(
                hits[i],
                matcher.matches(&expected),
                "match decision for key {i}"
            );
        });
        // Cross-check the matcher itself against the real OpenSSH text.
        for (public, hit) in pubs.iter().zip(&hits).take(2000) {
            let text = openssh_text(public);
            assert_eq!(text.len(), SEARCHABLE_LEN);
            let found = if case_insensitive {
                text.to_ascii_lowercase()
                    .contains(&target.to_ascii_lowercase())
            } else {
                text.contains(target)
            };
            assert_eq!(*hit, found, "{text}");
        }
        (pubs.len(), hits.iter().filter(|h| **h).count())
    }

    /// Enough groups for about 128K keys, whatever the backend's group size.
    fn test_groups() -> u32 {
        ((1 << 17) / KEYS_PER_GROUP).max(1) as u32
    }

    // Targets cover both ends of each character class (A Z a z 0 9 + /), so an
    // off-by-one in the base64 alphabet or the case folding shows up.
    #[test]
    fn search_kernel_matches_cpu_case_sensitive() {
        for target in ["Ab", "Zz", "a0", "9+", "/A", "zZ"] {
            let (n, hits) = check_search_kernel(target, false, test_groups());
            if n > 0 {
                assert!(hits > 0 && hits < n, "{target}: {hits} of {n} matched");
            }
        }
    }

    #[test]
    fn search_kernel_matches_cpu_case_insensitive() {
        for target in ["xY", "Za", "Az", "zZ", "a9", "+m", "/Q"] {
            let (n, hits) = check_search_kernel(target, true, test_groups());
            if n > 0 {
                assert!(hits > 0 && hits < n, "{target}: {hits} of {n} matched");
            }
        }
    }

    #[test]
    fn search_returns_verified_key() {
        let Some(gpu) = gpu() else { return };
        let matcher = Matcher::new("Yeg", false).unwrap();
        let total = AtomicU64::new(0);
        let stop = AtomicBool::new(false);
        let key = gpu.search(&matcher, &total, &stop).unwrap().expect("a key");
        assert!(openssh_text(&key.verifying_key().to_bytes()).contains("Yeg"));
        assert!(total.load(Ordering::Relaxed) >= gpu.keys_per_launch());
        assert!(stop.load(Ordering::Relaxed));
    }

    #[test]
    fn search_stops_when_asked() {
        let Some(gpu) = gpu() else { return };
        let matcher = Matcher::new(&"z".repeat(40), false).unwrap();
        let stop = AtomicBool::new(true);
        assert!(gpu
            .search(&matcher, &AtomicU64::new(0), &stop)
            .unwrap()
            .is_none());
    }

    #[test]
    fn verify_rejects_tampered_results() {
        let matcher = Matcher::new("A", true).unwrap();
        let mut key = [0u8; 32];
        OsRng.fill_bytes(&mut key);
        let nonce = launch_nonce(0);
        // Find a real match on the CPU, then corrupt the report.
        let keystream = chacha_keystream(&key, &nonce, 0, 64);
        let (index, public) = (0..128)
            .map(|i| {
                let seed: [u8; 32] = keystream[32 * i..32 * i + 32].try_into().unwrap();
                (i, SigningKey::from_bytes(&seed).verifying_key().to_bytes())
            })
            .find(|(_, p)| matcher.matches(p))
            .expect("a match among 128 keys");
        let mut found = [0u32; RESULT_WORDS];
        found[0] = 1;
        found[1] = (index / 2) as u32;
        found[2] = (index % 2) as u32;
        for (word, chunk) in found[3..].iter_mut().zip(public.as_chunks::<4>().0) {
            *word = u32::from_le_bytes(*chunk);
        }

        assert!(verify(&matcher, &key, &nonce, &found).is_ok());
        let mut wrong_key = found;
        wrong_key[3] ^= 1;
        assert!(verify(&matcher, &key, &nonce, &wrong_key).is_err());
        let mut wrong_half = found;
        wrong_half[2] ^= 1;
        assert!(verify(&matcher, &key, &nonce, &wrong_half).is_err());
        let mut bad_half = found;
        bad_half[2] = 2;
        assert!(verify(&matcher, &key, &nonce, &bad_half).is_err());
        let other = Matcher::new(&"z".repeat(30), false).unwrap();
        assert!(verify(&other, &key, &nonce, &found).is_err());
    }

    /// Long run: about 33.5 million keys through the real search kernel, each
    /// checked against ed25519-dalek. `cargo test --release -- --ignored`.
    #[test]
    #[ignore]
    fn soak_search_kernel_against_cpu() {
        if gpu().is_none() {
            return;
        }
        let groups = ((1 << 21) / KEYS_PER_GROUP) as u32;
        let mut total = 0;
        for round in 0..16 {
            let (n, _) = check_search_kernel(
                if round % 2 == 0 { "q" } else { "Q" },
                round % 4 < 2,
                groups,
            );
            total += n;
        }
        eprintln!("checked {total} GPU-derived keys against ed25519-dalek");
        assert!(total >= 16 << 21);
    }
}
