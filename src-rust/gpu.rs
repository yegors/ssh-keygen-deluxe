//! Key search on an NVIDIA GPU through the CUDA driver API.
//!
//! The kernels live in `gpu/vanity.cu` and are embedded as PTX, so building
//! needs no CUDA toolkit and running needs only the NVIDIA driver. Whether a
//! usable GPU exists is decided at run time; without one the caller falls back
//! to the CPU search.
//!
//! The GPU only proposes candidates. Every match is re-derived and checked on
//! the CPU (see [`Gpu::verify`]) before it is returned, so a GPU or driver
//! fault can cost time but cannot produce a wrong or weak key.

use crate::search::Matcher;
use chacha20::cipher::{KeyIvInit, StreamCipher, StreamCipherSeek};
use chacha20::ChaCha20;
use cudarc::driver::sys::CUdevice_attribute;
use cudarc::driver::{
    CudaContext, CudaFunction, CudaSlice, CudaStream, LaunchConfig, PushKernelArg,
};
use cudarc::nvrtc::Ptx;
use ed25519_dalek::SigningKey;
use ssh_key::rand_core::{OsRng, RngCore};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use zeroize::Zeroizing;

const PTX: &str = include_str!("gpu/vanity.ptx");

// These must agree with vanity.cu.
const KEYS_PER_THREAD: u32 = 32;
const TABLE_WORDS: usize = 32 * 256 * 15;
const PARAM_WORDS: usize = 24;
const RESULT_WORDS: usize = 11;

const THREADS_PER_BLOCK: u32 = 128;
const BLOCKS_PER_SM: u32 = 8;
/// CUDA 12.0; the bindings are generated against this API version.
const MIN_DRIVER_VERSION: i32 = 12000;

fn gpu_err(context: &str) -> impl FnOnce(cudarc::driver::DriverError) -> String + '_ {
    move |e| format!("{context}: {e}")
}

/// Checks for the driver library ourselves: cudarc aborts the process if it
/// has to load a library that does not exist.
fn driver_library_present() -> bool {
    ["cuda", "nvcuda"]
        .iter()
        .flat_map(|name| cudarc::get_lib_name_candidates(name))
        // SAFETY: loading the NVIDIA driver library runs only its own
        // initialisation code; the handle is dropped immediately.
        .any(|candidate| unsafe { libloading::Library::new(candidate) }.is_ok())
}

/// Loads the NVIDIA driver and returns how many CUDA GPUs it reports.
pub fn device_count() -> Result<usize, String> {
    if !driver_library_present() {
        return Err("no NVIDIA driver found".into());
    }
    cudarc::driver::result::init().map_err(|e| match e.0 {
        cudarc::driver::sys::CUresult::CUDA_ERROR_NO_DEVICE => "no NVIDIA GPU found".to_string(),
        _ => format!("initialising CUDA: {e}"),
    })?;
    let mut version = 0;
    // SAFETY: cuDriverGetVersion writes one int through a valid pointer.
    unsafe { cudarc::driver::sys::cuDriverGetVersion(&mut version) }
        .result()
        .map_err(gpu_err("reading the driver version"))?;
    if version < MIN_DRIVER_VERSION {
        return Err(format!(
            "NVIDIA driver supports CUDA {}.{}, but 12.0 or newer is needed",
            version / 1000,
            version % 1000 / 10
        ));
    }
    match CudaContext::device_count().map_err(gpu_err("counting GPUs"))? {
        n if n < 1 => Err("no NVIDIA GPU found".into()),
        n => Ok(n as usize),
    }
}

/// Opens the selected GPUs, or all of them when `selection` is `None`, in
/// parallel; each runs its own self-test. A GPU the user named must work.
/// When using all GPUs, one that fails is skipped and reported in the second
/// return value, as long as at least one works.
pub fn open_gpus(selection: Option<&[usize]>) -> Result<(Vec<Gpu>, Vec<String>), String> {
    let ordinals: Vec<usize> = match selection {
        Some(list) => list.to_vec(),
        None => (0..device_count()?).collect(),
    };
    let opened: Vec<(usize, Result<Gpu, String>)> = std::thread::scope(|scope| {
        let handles: Vec<_> = ordinals
            .iter()
            .map(|&ordinal| (ordinal, scope.spawn(move || Gpu::open(ordinal))))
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

pub struct Gpu {
    ordinal: usize,
    name: String,
    stream: Arc<CudaStream>,
    table: CudaSlice<u64>,
    search: CudaFunction,
    search_dump: CudaFunction,
    derive: CudaFunction,
    chacha: CudaFunction,
    grid: u32,
}

impl Gpu {
    /// Opens GPU `ordinal`, builds the precomputed table and runs a self-test.
    pub fn open(ordinal: usize) -> Result<Self, String> {
        let count = device_count()?;
        if ordinal >= count {
            return Err(format!(
                "there is no GPU {ordinal}; the driver reports {count} (numbered from 0)"
            ));
        }
        let ctx = CudaContext::new(ordinal).map_err(gpu_err("opening the GPU"))?;
        let name = ctx.name().map_err(gpu_err("reading the GPU name"))?;
        let sms = ctx
            .attribute(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)
            .map_err(gpu_err("reading the GPU size"))?;
        let stream = ctx.default_stream();
        let module = ctx
            .load_module(Ptx::from_src(PTX))
            .map_err(gpu_err("loading the GPU code (the GPU may be too old)"))?;
        let load = |name: &str| {
            module
                .load_function(name)
                .map_err(gpu_err("loading a GPU kernel"))
        };

        let mut gpu = Self {
            ordinal,
            name,
            table: stream
                .alloc_zeros::<u64>(TABLE_WORDS)
                .map_err(gpu_err("allocating GPU memory"))?,
            search: load("search")?,
            search_dump: load("search_dump")?,
            derive: load("derive")?,
            chacha: load("chacha_blocks")?,
            grid: (sms.max(1) as u32) * BLOCKS_PER_SM,
            stream,
        };

        let build_table = load("build_table")?;
        let mut args = gpu.stream.launch_builder(&build_table);
        args.arg(&mut gpu.table);
        // SAFETY: build_table takes one pointer to TABLE_WORDS u64s.
        unsafe {
            args.launch(LaunchConfig {
                grid_dim: (1, 1, 1),
                block_dim: (32, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .map_err(gpu_err("building the GPU table"))?;
        gpu.stream
            .synchronize()
            .map_err(gpu_err("building the GPU table"))?;

        gpu.self_test()?;
        Ok(gpu)
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn ordinal(&self) -> usize {
        self.ordinal
    }

    pub fn keys_per_launch(&self) -> u64 {
        self.grid as u64 * THREADS_PER_BLOCK as u64 * KEYS_PER_THREAD as u64
    }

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
        let blocks = self.chacha_blocks(&key, &nonce, 1000, 64)?;
        if blocks != chacha_reference(&key, &nonce, 1000, 64) {
            return Err(fail("ChaCha20"));
        }

        // One block of the real search kernel: seeds, batched inversion,
        // encoding and the match decision, for every key it produces.
        let matcher = Matcher::new("A", false)?;
        let (pubs, hits) = self.search_dump(&matcher, &key, &nonce, 1)?;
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

    /// Searches until a verified match is found or `stop` is set.
    pub fn search(
        &self,
        matcher: &Matcher,
        total: &AtomicU64,
        stop: &AtomicBool,
    ) -> Result<Option<SigningKey>, String> {
        let launch_err = gpu_err("running the GPU search");
        let mut params = self
            .stream
            .alloc_zeros::<u32>(PARAM_WORDS)
            .map_err(gpu_err("allocating GPU memory"))?;
        let mut result = self
            .stream
            .alloc_zeros::<u32>(RESULT_WORDS)
            .map_err(gpu_err("allocating GPU memory"))?;

        let mut outcome = Ok(None);
        let mut launch_index = 0u64;
        while !stop.load(Ordering::Relaxed) {
            // A fresh ChaCha20 key from the OS for every launch, so no
            // keystream block is ever used twice.
            let mut key = Zeroizing::new([0u8; 32]);
            if let Err(e) = OsRng.try_fill_bytes(&mut key[..]) {
                outcome = Err(format!("reading system randomness: {e}"));
                break;
            }
            let nonce = launch_nonce(launch_index);
            let words = Zeroizing::new(param_words(&key, &nonce, Some(matcher)));

            let found = (|| -> Result<Vec<u32>, cudarc::driver::DriverError> {
                self.stream.memcpy_htod(&words[..], &mut params)?;
                let mut args = self.stream.launch_builder(&self.search);
                args.arg(&self.table).arg(&params).arg(&mut result);
                // SAFETY: argument types and sizes match `search` in vanity.cu.
                unsafe { args.launch(self.launch_config()) }?;
                self.stream.clone_dtoh(&result)
            })();
            let found = match found {
                Ok(found) => found,
                Err(e) => {
                    outcome = Err(launch_err(e));
                    break;
                }
            };
            total.fetch_add(self.keys_per_launch(), Ordering::Relaxed);

            if found[0] != 0 {
                outcome = Self::verify(matcher, &key, &nonce, &found).map(Some);
                stop.store(true, Ordering::Relaxed);
                break;
            }
            launch_index += 1;
        }

        // The ChaCha20 key in `params` would let anyone reading GPU memory
        // recompute the seeds of the last launch, including a winning one.
        let wiped = self
            .stream
            .memset_zeros(&mut params)
            .and_then(|()| self.stream.memset_zeros(&mut result))
            .and_then(|()| self.stream.synchronize());
        match (outcome, wiped) {
            (Ok(key), Ok(())) => Ok(key),
            (Ok(_), Err(e)) => Err(format!("clearing GPU memory: {e}")),
            (Err(e), _) => Err(e),
        }
    }

    /// Rebuilds a GPU match on the CPU: the seed from an audited ChaCha20, the
    /// key from ed25519-dalek, and the pattern test from [`Matcher`]. Only a
    /// key that passes all three is ever returned.
    fn verify(
        matcher: &Matcher,
        key: &[u8; 32],
        nonce: &[u8; 12],
        found: &[u32],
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

        let mut reported = [0u8; 32];
        for (chunk, word) in reported
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .zip(&found[3..11])
        {
            chunk.copy_from_slice(&word.to_le_bytes());
        }
        let public = signing.verifying_key().to_bytes();
        if public != reported {
            return Err(
                "GPU result failed verification (public key mismatch); this is a bug".into(),
            );
        }
        if !matcher.matches(&public) {
            return Err("GPU result failed verification (pattern mismatch); this is a bug".into());
        }
        Ok(signing)
    }

    fn launch_config(&self) -> LaunchConfig {
        LaunchConfig {
            grid_dim: (self.grid, 1, 1),
            block_dim: (THREADS_PER_BLOCK, 1, 1),
            shared_mem_bytes: 0,
        }
    }

    /// Public keys for the given seeds, computed on the GPU.
    pub(crate) fn derive_public_keys(&self, seeds: &[[u8; 32]]) -> Result<Vec<[u8; 32]>, String> {
        let n = seeds.len() as u32;
        let err = gpu_err("deriving keys on the GPU");
        let flat: Vec<u8> = seeds.iter().flatten().copied().collect();
        let seeds_dev = self.stream.clone_htod(&flat).map_err(err)?;
        let mut pubs_dev = self
            .stream
            .alloc_zeros::<u8>(flat.len())
            .map_err(gpu_err("allocating GPU memory"))?;
        let mut args = self.stream.launch_builder(&self.derive);
        args.arg(&self.table)
            .arg(&seeds_dev)
            .arg(&mut pubs_dev)
            .arg(&n);
        // SAFETY: argument types and sizes match `derive` in vanity.cu.
        unsafe {
            args.launch(LaunchConfig {
                grid_dim: (n.div_ceil(THREADS_PER_BLOCK), 1, 1),
                block_dim: (THREADS_PER_BLOCK, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .map_err(gpu_err("deriving keys on the GPU"))?;
        let pubs = self
            .stream
            .clone_dtoh(&pubs_dev)
            .map_err(gpu_err("deriving keys on the GPU"))?;
        Ok(pubs.as_chunks::<32>().0.to_vec())
    }

    /// Raw ChaCha20 blocks computed on the GPU, as 16 words per block.
    pub(crate) fn chacha_blocks(
        &self,
        key: &[u8; 32],
        nonce: &[u8; 12],
        first: u32,
        count: u32,
    ) -> Result<Vec<u32>, String> {
        let err = || gpu_err("running ChaCha20 on the GPU");
        let params = self
            .stream
            .clone_htod(&param_words(key, nonce, None))
            .map_err(err())?;
        let mut out = self
            .stream
            .alloc_zeros::<u32>(16 * count as usize)
            .map_err(err())?;
        let mut args = self.stream.launch_builder(&self.chacha);
        args.arg(&params).arg(&first).arg(&count).arg(&mut out);
        // SAFETY: argument types and sizes match `chacha_blocks` in vanity.cu.
        unsafe {
            args.launch(LaunchConfig {
                grid_dim: (count.div_ceil(THREADS_PER_BLOCK), 1, 1),
                block_dim: (THREADS_PER_BLOCK, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .map_err(err())?;
        self.stream.clone_dtoh(&out).map_err(err())
    }

    /// Runs the real search kernel but returns every key it derived and the
    /// kernel's own match decision for each, so they can all be checked.
    pub(crate) fn search_dump(
        &self,
        matcher: &Matcher,
        key: &[u8; 32],
        nonce: &[u8; 12],
        grid: u32,
    ) -> Result<(Vec<[u8; 32]>, Vec<bool>), String> {
        let n = grid as usize * THREADS_PER_BLOCK as usize * KEYS_PER_THREAD as usize;
        let err = || gpu_err("running the GPU search");
        let params = self
            .stream
            .clone_htod(&param_words(key, nonce, Some(matcher)))
            .map_err(err())?;
        let mut pubs = self.stream.alloc_zeros::<u8>(32 * n).map_err(err())?;
        let mut hits = self.stream.alloc_zeros::<u8>(n).map_err(err())?;
        let mut args = self.stream.launch_builder(&self.search_dump);
        args.arg(&self.table)
            .arg(&params)
            .arg(&mut pubs)
            .arg(&mut hits);
        // SAFETY: argument types and sizes match `search_dump` in vanity.cu.
        unsafe {
            args.launch(LaunchConfig {
                grid_dim: (grid, 1, 1),
                block_dim: (THREADS_PER_BLOCK, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .map_err(err())?;
        let pubs = self.stream.clone_dtoh(&pubs).map_err(err())?;
        let hits = self.stream.clone_dtoh(&hits).map_err(err())?;
        Ok((
            pubs.as_chunks::<32>().0.to_vec(),
            hits.into_iter().map(|h| h != 0).collect(),
        ))
    }
}

/// The nonce only has to differ between launches that share a key; keys are
/// never shared, so this is defence in depth.
fn launch_nonce(launch_index: u64) -> [u8; 12] {
    let mut nonce = [0u8; 12];
    nonce[..8].copy_from_slice(&launch_index.to_le_bytes());
    nonce
}

/// Kernel parameter block; the layout is documented in vanity.cu.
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
mod tests {
    use super::*;
    use crate::search::SEARCHABLE_LEN;
    use sha2::{Digest, Sha256};
    use ssh_key::public::{Ed25519PublicKey, KeyData};
    use ssh_key::PublicKey;
    use std::sync::OnceLock;

    const FIXED_PREFIX: &str = "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAI";

    /// The GPU under test. Tests pass trivially without one unless
    /// REQUIRE_GPU=1 is set, which turns a missing GPU into a failure.
    fn gpu() -> Option<&'static Gpu> {
        static GPU: OnceLock<Result<Gpu, String>> = OnceLock::new();
        match GPU.get_or_init(|| Gpu::open(0)) {
            Ok(gpu) => Some(gpu),
            Err(e) if std::env::var_os("REQUIRE_GPU").is_some() => {
                panic!("REQUIRE_GPU is set but: {e}")
            }
            Err(e) => {
                eprintln!("skipping GPU test: {e}");
                None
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

    fn openssh_text(public: &[u8; 32]) -> String {
        let line = PublicKey::new(KeyData::Ed25519(Ed25519PublicKey(*public)), "")
            .to_openssh()
            .unwrap();
        line[FIXED_PREFIX.len()..].to_owned()
    }

    #[test]
    fn ptx_is_built_from_current_source() {
        let source = include_str!("gpu/vanity.cu").replace("\r\n", "\n");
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

    #[test]
    fn layout_constants_match_kernel() {
        let source = include_str!("gpu/vanity.cu");
        let define = |name: &str| -> u32 {
            let prefix = format!("#define {name} ");
            let line = source.lines().find(|l| l.starts_with(&prefix)).expect(name);
            line[prefix.len()..].trim().parse().expect(name)
        };
        assert_eq!(define("KEYS_PER_THREAD"), KEYS_PER_THREAD);
        assert_eq!(define("PARAM_WORDS") as usize, PARAM_WORDS);
        assert_eq!(define("WINDOWS") as usize * 256 * 15, TABLE_WORDS);
        assert_eq!(define("SEARCHABLE") as usize, SEARCHABLE_LEN);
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
        let words = gpu.chacha_blocks(&key, &nonce, 1, 1).unwrap();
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
                gpu.chacha_blocks(&key, &nonce, first, 4096).unwrap(),
                chacha_reference(&key, &nonce, first, 4096)
            );
        }
    }

    /// The full search kernel (ChaCha20 seeds, batched inversion, base64,
    /// matching) against the CPU for every key it produces.
    fn check_search_kernel(target: &str, case_insensitive: bool, grid: u32) -> (usize, usize) {
        let Some(gpu) = gpu() else { return (0, 0) };
        let matcher = Matcher::new(target, case_insensitive).unwrap();
        let mut key = [0u8; 32];
        OsRng.fill_bytes(&mut key);
        let nonce = launch_nonce(7);
        let (pubs, hits) = gpu.search_dump(&matcher, &key, &nonce, grid).unwrap();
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

    // Targets cover both ends of each character class (A Z a z 0 9 + /), so an
    // off-by-one in the base64 alphabet or the case folding shows up.
    #[test]
    fn search_kernel_matches_cpu_case_sensitive() {
        for target in ["Ab", "Zz", "a0", "9+", "/A", "zZ"] {
            let (n, hits) = check_search_kernel(target, false, 32);
            if n > 0 {
                assert!(hits > 0 && hits < n, "{target}: {hits} of {n} matched");
            }
        }
    }

    #[test]
    fn search_kernel_matches_cpu_case_insensitive() {
        for target in ["xY", "Za", "Az", "zZ", "a9", "+m", "/Q"] {
            let (n, hits) = check_search_kernel(target, true, 32);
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
        let mut found = vec![1, (index / 2) as u32, (index % 2) as u32];
        found.extend(
            public
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| u32::from_le_bytes(*c)),
        );

        assert!(Gpu::verify(&matcher, &key, &nonce, &found).is_ok());
        let mut wrong_key = found.clone();
        wrong_key[3] ^= 1;
        assert!(Gpu::verify(&matcher, &key, &nonce, &wrong_key).is_err());
        let mut wrong_half = found.clone();
        wrong_half[2] ^= 1;
        assert!(Gpu::verify(&matcher, &key, &nonce, &wrong_half).is_err());
        let other = Matcher::new(&"z".repeat(30), false).unwrap();
        assert!(Gpu::verify(&other, &key, &nonce, &found).is_err());
    }

    /// Long run: about 16.8 million keys through the real search kernel, each
    /// checked against ed25519-dalek. `cargo test --release -- --ignored`.
    #[test]
    #[ignore]
    fn soak_search_kernel_against_cpu() {
        if gpu().is_none() {
            return;
        }
        let mut total = 0;
        for round in 0..16 {
            let (n, _) =
                check_search_kernel(if round % 2 == 0 { "q" } else { "Q" }, round % 4 < 2, 512);
            total += n;
        }
        eprintln!("checked {total} GPU-derived keys against ed25519-dalek");
        assert!(total >= 16_000_000);
    }
}

#[cfg(test)]
mod tuning {
    use super::*;
    use std::time::{Duration, Instant};

    /// Keys per second of the real search kernel at several grid sizes.
    /// `cargo test --release tuning -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn grid_sizes() {
        let mut gpu = Gpu::open(0).expect("GPU");
        let matcher = Matcher::new(&"z".repeat(40), false).unwrap();
        let base = gpu.grid / BLOCKS_PER_SM;
        for per_sm in [2, 4, 8, 16, 32] {
            gpu.grid = base * per_sm;
            let total = AtomicU64::new(0);
            let stop = AtomicBool::new(false);
            let start = Instant::now();
            std::thread::scope(|s| {
                s.spawn(|| {
                    std::thread::sleep(Duration::from_secs(4));
                    stop.store(true, Ordering::Relaxed);
                });
                assert!(gpu.search(&matcher, &total, &stop).unwrap().is_none());
            });
            let rate = total.load(Ordering::Relaxed) as f64 / start.elapsed().as_secs_f64();
            eprintln!("{per_sm:>3} blocks/SM: {:>6.1} M keys/s", rate / 1e6);
        }
    }
}
