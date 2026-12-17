//! CUDA backend: NVIDIA GPUs through the CUDA driver API.
//!
//! The kernels live in `vanity.cu` and are embedded as PTX, so building needs
//! no CUDA toolkit and running needs only the NVIDIA driver.

use super::mldsa::{self, MLDSA_PARAM_WORDS};
use super::{PARAM_WORDS, RESULT_WORDS};
use crate::search::KeyType;
use cudarc::driver::sys::CUdevice_attribute;
use cudarc::driver::{
    CudaContext, CudaFunction, CudaSlice, CudaStream, LaunchConfig, PushKernelArg,
};
use cudarc::nvrtc::Ptx;
use std::sync::Arc;

const PTX: &str = include_str!("vanity.ptx");
#[cfg(test)]
pub(super) const SOURCE: &str = include_str!("vanity.cu");

// These must agree with vanity.cu.
pub(super) const KEYS_PER_THREAD: u32 = 32;
const TABLE_WORDS: usize = 32 * 256 * 15;

pub(super) const THREADS_PER_GROUP: u32 = 128;
const BLOCKS_PER_SM: u32 = 8;
/// ChaCha20 blocks, two seeds each, that one GPU thread works through per
/// launch of the ML-DSA kernel. A candidate there costs one hash instead of an
/// elliptic-curve multiplication, so a launch tries many more of them; with
/// fewer, most of the time would go into starting launches.
const MLDSA_BLOCKS_PER_THREAD: u32 = 512;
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

pub struct Gpu {
    ordinal: usize,
    name: String,
    key_type: KeyType,
    stream: Arc<CudaStream>,
    table: CudaSlice<u64>,
    search: CudaFunction,
    search_dump: CudaFunction,
    derive: CudaFunction,
    chacha: CudaFunction,
    mldsa_search: CudaFunction,
    mldsa_dump: CudaFunction,
    grid: u32,
}

impl Gpu {
    /// Opens GPU `ordinal` to search for `key_type` keys: builds the
    /// precomputed table and runs the self-test of that search.
    pub fn open(ordinal: usize, key_type: KeyType) -> Result<Self, String> {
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
            key_type,
            table: stream
                .alloc_zeros::<u64>(TABLE_WORDS)
                .map_err(gpu_err("allocating GPU memory"))?,
            search: load("search")?,
            search_dump: load("search_dump")?,
            derive: load("derive")?,
            chacha: load("chacha_blocks")?,
            mldsa_search: load("mldsa_search")?,
            mldsa_dump: load("mldsa_dump")?,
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

        match key_type {
            KeyType::Ed25519 => gpu.self_test()?,
            KeyType::Mldsa44Ed25519 => gpu.mldsa_self_test()?,
        }
        Ok(gpu)
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn ordinal(&self) -> usize {
        self.ordinal
    }

    pub(super) fn key_type(&self) -> KeyType {
        self.key_type
    }

    pub fn keys_per_launch(&self) -> u64 {
        self.grid as u64 * THREADS_PER_GROUP as u64 * KEYS_PER_THREAD as u64
    }

    /// ChaCha20 blocks per thread for the ML-DSA kernel, kept low enough that
    /// the 32-bit block counter cannot wrap within a launch.
    pub(super) fn mldsa_blocks_per_thread(&self) -> u32 {
        let threads = self.grid as u64 * THREADS_PER_GROUP as u64;
        MLDSA_BLOCKS_PER_THREAD.min(mldsa::max_blocks_per_thread(threads))
    }

    pub fn mldsa_keys_per_launch(&self) -> u64 {
        self.grid as u64 * THREADS_PER_GROUP as u64 * self.mldsa_blocks_per_thread() as u64 * 2
    }

    fn launch_config(&self) -> LaunchConfig {
        LaunchConfig {
            grid_dim: (self.grid, 1, 1),
            block_dim: (THREADS_PER_GROUP, 1, 1),
            shared_mem_bytes: 0,
        }
    }

    pub(super) fn search_session(&self) -> Result<Session<'_, PARAM_WORDS>, String> {
        self.session(&self.search, Some(&self.table))
    }

    /// A session of the ML-DSA search kernel, which takes no table.
    pub(super) fn mldsa_session(&self) -> Result<Session<'_, MLDSA_PARAM_WORDS>, String> {
        self.session(&self.mldsa_search, None)
    }

    fn session<'a, const N: usize>(
        &'a self,
        kernel: &'a CudaFunction,
        table: Option<&'a CudaSlice<u64>>,
    ) -> Result<Session<'a, N>, String> {
        let alloc = |words| {
            self.stream
                .alloc_zeros::<u32>(words)
                .map_err(gpu_err("allocating GPU memory"))
        };
        Ok(Session {
            gpu: self,
            kernel,
            table,
            params: alloc(N)?,
            result: alloc(RESULT_WORDS)?,
        })
    }

    /// Public keys for the given seeds, computed on the GPU.
    pub(super) fn derive_public_keys(&self, seeds: &[[u8; 32]]) -> Result<Vec<[u8; 32]>, String> {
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
                grid_dim: (n.div_ceil(THREADS_PER_GROUP), 1, 1),
                block_dim: (THREADS_PER_GROUP, 1, 1),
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
    pub(super) fn chacha_blocks(
        &self,
        params: &[u32; PARAM_WORDS],
        first: u32,
        count: u32,
    ) -> Result<Vec<u32>, String> {
        let err = || gpu_err("running ChaCha20 on the GPU");
        let params = self.stream.clone_htod(params).map_err(err())?;
        let mut out = self
            .stream
            .alloc_zeros::<u32>(16 * count as usize)
            .map_err(err())?;
        let mut args = self.stream.launch_builder(&self.chacha);
        args.arg(&params).arg(&first).arg(&count).arg(&mut out);
        // SAFETY: argument types and sizes match `chacha_blocks` in vanity.cu.
        unsafe {
            args.launch(LaunchConfig {
                grid_dim: (count.div_ceil(THREADS_PER_GROUP), 1, 1),
                block_dim: (THREADS_PER_GROUP, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .map_err(err())?;
        self.stream.clone_dtoh(&out).map_err(err())
    }

    /// Runs the real search kernel on `grid` blocks but returns every key it
    /// derived and the kernel's own match decision for each, so they can all
    /// be checked.
    pub(super) fn search_dump(
        &self,
        params: &[u32; PARAM_WORDS],
        grid: u32,
    ) -> Result<(Vec<[u8; 32]>, Vec<bool>), String> {
        let n = grid as usize * THREADS_PER_GROUP as usize * KEYS_PER_THREAD as usize;
        let err = || gpu_err("running the GPU search");
        let params = self.stream.clone_htod(params).map_err(err())?;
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
                block_dim: (THREADS_PER_GROUP, 1, 1),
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

    /// Runs the real ML-DSA search kernel on `grid` blocks but returns every
    /// public seed it derived and the kernel's own match decision for each.
    /// `blocks_per_thread` must be the value in `params`.
    pub(super) fn mldsa_dump(
        &self,
        params: &[u32; MLDSA_PARAM_WORDS],
        grid: u32,
        blocks_per_thread: u32,
    ) -> Result<(Vec<[u8; 32]>, Vec<bool>), String> {
        let n = grid as usize * THREADS_PER_GROUP as usize * blocks_per_thread as usize * 2;
        let err = || gpu_err("running the GPU search");
        let params = self.stream.clone_htod(&params[..]).map_err(err())?;
        let mut rhos = self.stream.alloc_zeros::<u8>(32 * n).map_err(err())?;
        let mut hits = self.stream.alloc_zeros::<u8>(n).map_err(err())?;
        let mut args = self.stream.launch_builder(&self.mldsa_dump);
        args.arg(&params).arg(&mut rhos).arg(&mut hits);
        // SAFETY: argument types and sizes match `mldsa_dump` in vanity.cu.
        unsafe {
            args.launch(LaunchConfig {
                grid_dim: (grid, 1, 1),
                block_dim: (THREADS_PER_GROUP, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .map_err(err())?;
        let rhos = self.stream.clone_dtoh(&rhos).map_err(err())?;
        let hits = self.stream.clone_dtoh(&hits).map_err(err())?;
        Ok((
            rhos.as_chunks::<32>().0.to_vec(),
            hits.into_iter().map(|h| h != 0).collect(),
        ))
    }
}

/// One search kernel and the device buffers of one search with it: its
/// parameters and its result.
pub(super) struct Session<'a, const N: usize> {
    gpu: &'a Gpu,
    kernel: &'a CudaFunction,
    /// The precomputed curve table, for the kernel that takes one.
    table: Option<&'a CudaSlice<u64>>,
    params: CudaSlice<u32>,
    result: CudaSlice<u32>,
}

impl<const N: usize> Session<'_, N> {
    /// Runs one launch of the search kernel and returns its result words.
    pub(super) fn launch(&mut self, words: &[u32; N]) -> Result<[u32; RESULT_WORDS], String> {
        let gpu = self.gpu;
        let found = (|| -> Result<Vec<u32>, cudarc::driver::DriverError> {
            gpu.stream.memcpy_htod(&words[..], &mut self.params)?;
            let mut args = gpu.stream.launch_builder(self.kernel);
            if let Some(table) = self.table {
                args.arg(table);
            }
            args.arg(&self.params).arg(&mut self.result);
            // SAFETY: argument types and sizes match `search` and
            // `mldsa_search` in vanity.cu; each session is built with the
            // table and parameter size of its own kernel.
            unsafe { args.launch(gpu.launch_config()) }?;
            gpu.stream.clone_dtoh(&self.result)
        })()
        .map_err(gpu_err("running the GPU search"))?;
        Ok(found
            .try_into()
            .expect("the result buffer has RESULT_WORDS words"))
    }

    /// Zeroes the parameter and result buffers and waits until that is done.
    pub(super) fn wipe(mut self) -> Result<(), String> {
        let stream = &self.gpu.stream;
        stream
            .memset_zeros(&mut self.params)
            .and_then(|()| stream.memset_zeros(&mut self.result))
            .and_then(|()| stream.synchronize())
            .map_err(|e| e.to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::tests::kernel_define;

    #[test]
    fn table_size_matches_kernel() {
        assert_eq!(kernel_define("WINDOWS") as usize * 256 * 15, TABLE_WORDS);
    }
}

#[cfg(test)]
mod tuning {
    use super::*;
    use crate::search::Matcher;
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
    use std::time::{Duration, Instant};

    /// Keys per second of the real search kernel at several grid sizes.
    /// `cargo test --release tuning -- --ignored --nocapture --test-threads=1`
    /// (one test at a time, or the tuning tests share the GPU)
    #[test]
    #[ignore]
    fn grid_sizes() {
        let mut gpu = Gpu::open(0, KeyType::Ed25519).expect("GPU");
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

    /// The same for the ML-DSA search kernel.
    #[test]
    #[ignore]
    fn mldsa_grid_sizes() {
        let mut gpu = Gpu::open(0, KeyType::Mldsa44Ed25519).expect("GPU");
        let matcher = Matcher::for_key(
            crate::search::KeyType::Mldsa44Ed25519,
            &"z".repeat(40),
            false,
        )
        .unwrap();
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
                assert!(gpu.search_mldsa(&matcher, &total, &stop).unwrap().is_none());
            });
            let rate = total.load(Ordering::Relaxed) as f64 / start.elapsed().as_secs_f64();
            eprintln!(
                "{per_sm:>3} blocks/SM, {} keys/launch: {:>7.1} M keys/s",
                gpu.mldsa_keys_per_launch(),
                rate / 1e6
            );
        }
    }
}
