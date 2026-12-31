//! CUDA backend: NVIDIA GPUs through the CUDA driver API.
//!
//! The kernels live in `vanity.cu` and are embedded as PTX, so building needs
//! no CUDA toolkit and running needs only the NVIDIA driver.

use super::{max_blocks_per_thread, KEY_WORDS, PARAM_WORDS, RESULT_WORDS};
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

pub(super) const THREADS_PER_GROUP: u32 = 128;
const BLOCKS_PER_SM: u32 = 8;
/// ChaCha20 blocks, two seeds each, that one GPU thread works through per
/// launch. A candidate costs one hash, so a launch has to try many of them;
/// with fewer, most of the time would go into starting launches.
const BLOCKS_PER_THREAD: u32 = 512;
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
    search: CudaFunction,
    dump: CudaFunction,
    chacha: CudaFunction,
    grid: u32,
}

impl Gpu {
    /// Opens GPU `ordinal` to search for `key_type` keys: loads the kernels
    /// and runs the self-test of that search.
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

        let gpu = Self {
            ordinal,
            name,
            key_type,
            search: load("mldsa_search")?,
            dump: load("mldsa_dump")?,
            chacha: load("chacha_blocks")?,
            grid: (sms.max(1) as u32) * BLOCKS_PER_SM,
            stream,
        };
        gpu.self_test()?;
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

    /// ChaCha20 blocks per thread, kept low enough that the 32-bit block
    /// counter cannot wrap within a launch.
    pub(super) fn blocks_per_thread(&self) -> u32 {
        let threads = self.grid as u64 * THREADS_PER_GROUP as u64;
        BLOCKS_PER_THREAD.min(max_blocks_per_thread(threads))
    }

    pub fn keys_per_launch(&self) -> u64 {
        self.grid as u64 * THREADS_PER_GROUP as u64 * self.blocks_per_thread() as u64 * 2
    }

    fn launch_config(&self) -> LaunchConfig {
        LaunchConfig {
            grid_dim: (self.grid, 1, 1),
            block_dim: (THREADS_PER_GROUP, 1, 1),
            shared_mem_bytes: 0,
        }
    }

    /// The device buffers of one search.
    pub(super) fn session(&self) -> Result<Session<'_>, String> {
        let alloc = |words| {
            self.stream
                .alloc_zeros::<u32>(words)
                .map_err(gpu_err("allocating GPU memory"))
        };
        Ok(Session {
            gpu: self,
            params: alloc(PARAM_WORDS)?,
            result: alloc(RESULT_WORDS)?,
        })
    }

    /// Raw ChaCha20 blocks computed on the GPU, as 16 words per block.
    pub(super) fn chacha_blocks(
        &self,
        key_and_nonce: &[u32; KEY_WORDS],
        first: u32,
        count: u32,
    ) -> Result<Vec<u32>, String> {
        let err = || gpu_err("running ChaCha20 on the GPU");
        let params = self.stream.clone_htod(&key_and_nonce[..]).map_err(err())?;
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

    /// Runs the real search kernel on `grid` blocks but returns every public
    /// seed it derived and the kernel's own match decision for each, so they
    /// can all be checked. `blocks_per_thread` must be the value in `params`.
    pub(super) fn dump(
        &self,
        params: &[u32; PARAM_WORDS],
        grid: u32,
        blocks_per_thread: u32,
    ) -> Result<(Vec<[u8; 32]>, Vec<bool>), String> {
        let n = grid as usize * THREADS_PER_GROUP as usize * blocks_per_thread as usize * 2;
        let err = || gpu_err("running the GPU search");
        let params = self.stream.clone_htod(&params[..]).map_err(err())?;
        let mut rhos = self.stream.alloc_zeros::<u8>(32 * n).map_err(err())?;
        let mut hits = self.stream.alloc_zeros::<u8>(n).map_err(err())?;
        let mut args = self.stream.launch_builder(&self.dump);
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

/// The device buffers of one search: its parameters and its result.
pub(super) struct Session<'a> {
    gpu: &'a Gpu,
    params: CudaSlice<u32>,
    result: CudaSlice<u32>,
}

impl Session<'_> {
    /// Runs one launch of the search kernel and returns its result words.
    pub(super) fn launch(
        &mut self,
        words: &[u32; PARAM_WORDS],
    ) -> Result<[u32; RESULT_WORDS], String> {
        let gpu = self.gpu;
        let found = (|| -> Result<Vec<u32>, cudarc::driver::DriverError> {
            gpu.stream.memcpy_htod(&words[..], &mut self.params)?;
            let mut args = gpu.stream.launch_builder(&gpu.search);
            args.arg(&self.params).arg(&mut self.result);
            // SAFETY: argument types and sizes match `mldsa_search` in
            // vanity.cu.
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
mod tuning {
    use super::*;
    use crate::search::Matcher;
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
    use std::time::{Duration, Instant};

    /// Keys per second of the real search kernel at several grid sizes, for
    /// each key type.
    /// `cargo test --release tuning -- --ignored --nocapture --test-threads=1`
    #[test]
    #[ignore]
    fn grid_sizes() {
        for key_type in KeyType::ALL {
            let mut gpu = Gpu::open(0, key_type).expect("GPU");
            let matcher = Matcher::new(key_type, &"z".repeat(40), false).unwrap();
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
                eprintln!(
                    "{}: {per_sm:>3} blocks/SM, {} keys/launch: {:>7.1} M keys/s",
                    key_type.name(),
                    gpu.keys_per_launch(),
                    rate / 1e6
                );
            }
        }
    }
}
