//! Metal backend: Apple GPUs on macOS.
//!
//! macOS compiles the shader in `vanity.metal` when a GPU is opened, so
//! building needs no Xcode and running needs nothing beyond the OS.

use super::mldsa::{self, MLDSA_PARAM_WORDS};
use super::{param_words, PARAM_WORDS, RESULT_WORDS};
use crate::search::{KeyType, Matcher};
use objc2::rc::{autoreleasepool, Retained};
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSString;
use objc2_metal::{
    MTLBuffer, MTLCommandBuffer, MTLCommandBufferStatus, MTLCommandEncoder, MTLCommandQueue,
    MTLComputeCommandEncoder, MTLComputePipelineState, MTLCopyAllDevices, MTLDevice, MTLGPUFamily,
    MTLLibrary, MTLResourceOptions, MTLSize,
};
use ssh_key::rand_core::{OsRng, RngCore};
use std::ffi::c_void;
use std::ptr::NonNull;
use std::time::{Duration, Instant};
use zeroize::{Zeroize, Zeroizing};

pub(super) const SOURCE: &str = include_str!("vanity.metal");

// These must agree with vanity.metal.
pub(super) const KEYS_PER_THREAD: u32 = 32;
const WINDOW_BITS: u32 = 20;
const TABLE_CHUNK: u32 = 128;

const WINDOWS: u32 = 255u32.div_ceil(WINDOW_BITS);
const WINDOW_ENTRIES: u32 = (1 << (WINDOW_BITS - 1)) + 1;
/// One table entry is three field elements of five 64-bit limbs.
const TABLE_BYTES: usize = WINDOWS as usize * WINDOW_ENTRIES as usize * 3 * 5 * 8;

pub(super) const THREADS_PER_GROUP: u32 = 64;
/// One search launch should take about this long: long enough that the time
/// between launches does not matter, short enough that Ctrl-C and the
/// display stay responsive on every Mac.
const LAUNCH_TARGET: Duration = Duration::from_millis(100);
/// Launch size for timing the GPU, and the smallest launch: enough to fill
/// an M5 Max.
const CALIBRATION_GROUPS: u32 = 256;
/// The largest launch. Thread t uses ChaCha20 blocks 16t to 16t + 15, so this
/// keeps the 32-bit block counter far from overflowing.
const MAX_GROUPS: u32 = 65536;
/// ChaCha20 blocks per thread for timing the ML-DSA kernel, and the fewest
/// per launch. A candidate there costs one Keccak permutation instead of an
/// elliptic-curve multiplication, so each thread needs many blocks to keep a
/// launch long enough.
const MLDSA_CALIBRATION_BLOCKS: u32 = 16;
/// Threadgroups per launch of the ML-DSA kernel: enough threads to keep every
/// core of a large Apple GPU busy. The ChaCha20 blocks per thread set the
/// length of a launch instead.
const MLDSA_GROUPS: u32 = 2048;
// The calibration launch must fit under the limit of the block counter.
const _: () = assert!(MLDSA_CALIBRATION_BLOCKS <= u32::MAX / (MLDSA_GROUPS * THREADS_PER_GROUP));

type Buffer = Retained<ProtocolObject<dyn MTLBuffer>>;
type Pipeline = Retained<ProtocolObject<dyn MTLComputePipelineState>>;

/// Returns how many Metal GPUs macOS reports.
pub fn device_count() -> Result<usize, String> {
    match MTLCopyAllDevices().count() {
        0 => Err("no Metal GPU found".into()),
        n => Ok(n),
    }
}

pub struct Gpu {
    ordinal: usize,
    name: String,
    key_type: KeyType,
    device: Retained<ProtocolObject<dyn MTLDevice>>,
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    /// The precomputed table of the Ed25519 search. A GPU opened for
    /// ssh-mldsa44-ed25519 keys has none, which saves about 820 MB.
    table: Option<Buffer>,
    search: Pipeline,
    search_dump: Pipeline,
    derive: Pipeline,
    chacha: Pipeline,
    mldsa_search: Pipeline,
    mldsa_dump: Pipeline,
    /// Threadgroups per launch of the search kernel for `key_type`.
    groups: u32,
    /// ChaCha20 blocks per thread in a launch of the ML-DSA search kernel.
    mldsa_blocks: u32,
}

// SAFETY: Metal devices, command queues, pipeline states and buffers are
// thread-safe objects. The table buffer is written once, by the GPU, before
// `open` returns and is only read afterwards. Every other buffer is created
// and used within one call.
unsafe impl Send for Gpu {}
unsafe impl Sync for Gpu {}

/// A kernel argument, bound at the index of its position in the list.
enum Arg<'a> {
    Buffer(&'a ProtocolObject<dyn MTLBuffer>),
    Bytes(&'a [u8]),
}

impl Gpu {
    /// Opens GPU `ordinal` to search for `key_type` keys: compiles the
    /// shader, prepares what that search needs (for Ed25519, the precomputed
    /// table), runs its self-test and sizes its launches.
    pub fn open(ordinal: usize, key_type: KeyType) -> Result<Self, String> {
        let device = apple_silicon_device(ordinal)?;
        let name = device.name().to_string();
        let queue = device
            .newCommandQueue()
            .ok_or("could not create a GPU command queue")?;
        let library = device
            .newLibraryWithSource_options_error(&NSString::from_str(SOURCE), None)
            .map_err(|e| format!("compiling the GPU code: {}", e.localizedDescription()))?;
        let pipeline = |function| new_pipeline(&device, &library, function);

        let build_table = pipeline("build_table")?;
        let mut gpu = Self {
            ordinal,
            name,
            key_type,
            search: pipeline("search")?,
            search_dump: pipeline("search_dump")?,
            derive: pipeline("derive")?,
            chacha: pipeline("chacha_blocks")?,
            mldsa_search: pipeline("mldsa_search")?,
            mldsa_dump: pipeline("mldsa_dump")?,
            groups: CALIBRATION_GROUPS,
            mldsa_blocks: MLDSA_CALIBRATION_BLOCKS,
            table: None,
            device,
            queue,
        };
        match key_type {
            KeyType::Ed25519 => {
                gpu.table = Some(gpu.built_table(&build_table)?);
                gpu.self_test()?;
                gpu.groups = gpu.calibrated_groups()?;
            }
            KeyType::Mldsa44Ed25519 => {
                gpu.groups = MLDSA_GROUPS;
                gpu.mldsa_self_test()?;
                gpu.mldsa_blocks = gpu.calibrated_mldsa_blocks()?;
            }
        }
        Ok(gpu)
    }

    /// The precomputed table, built one window per launch so that no launch
    /// runs long enough to trip the GPU watchdog on a small Mac.
    fn built_table(
        &self,
        kernel: &ProtocolObject<dyn MTLComputePipelineState>,
    ) -> Result<Buffer, String> {
        let table = new_buffer(&self.device, TABLE_BYTES)?;
        let chunks = WINDOW_ENTRIES.div_ceil(TABLE_CHUNK);
        for window in 0..WINDOWS {
            self.run(
                kernel,
                &[Arg::Buffer(&table), Arg::Bytes(&window.to_ne_bytes())],
                chunks.div_ceil(THREADS_PER_GROUP),
                THREADS_PER_GROUP,
            )
            .map_err(|e| format!("building the GPU table: {e}"))?;
        }
        Ok(table)
    }

    /// The precomputed table, which only a GPU opened for Ed25519 keys has.
    fn table(&self) -> Result<&ProtocolObject<dyn MTLBuffer>, String> {
        self.table.as_deref().ok_or_else(|| {
            format!(
                "GPU {} was opened for {} keys and has no Ed25519 table",
                self.ordinal,
                self.key_type.name()
            )
        })
    }

    /// Times the Ed25519 search kernel and returns the number of threadgroups
    /// for a launch of about LAUNCH_TARGET. Apple GPUs range from 7 to 80
    /// cores, so a fixed size would be too short on one and too long on
    /// another.
    fn calibrated_groups(&self) -> Result<u32, String> {
        let unmatchable = Matcher::new(&"z".repeat(40), false)?;
        let key = random_key()?;
        let words = Zeroizing::new(param_words(&key, &[0; 12], Some(&unmatchable)));
        let mut session = self.search_session()?;
        let fastest = fastest_launch(|| session.launch(&words).map(drop))?;
        session.wipe()?;
        Ok(scaled_to_target(CALIBRATION_GROUPS, fastest, MAX_GROUPS))
    }

    /// Times the ML-DSA search kernel and returns the ChaCha20 blocks per
    /// thread for a launch of about LAUNCH_TARGET.
    fn calibrated_mldsa_blocks(&self) -> Result<u32, String> {
        let unmatchable = Matcher::for_key(KeyType::Mldsa44Ed25519, &"z".repeat(40), false)?;
        let key = random_key()?;
        let words = mldsa::param_words(&key, &[0; 12], &unmatchable, MLDSA_CALIBRATION_BLOCKS);
        let mut session = self.mldsa_session()?;
        let fastest = fastest_launch(|| session.launch(&words).map(drop))?;
        session.wipe()?;
        let threads = self.groups as u64 * THREADS_PER_GROUP as u64;
        Ok(scaled_to_target(
            MLDSA_CALIBRATION_BLOCKS,
            fastest,
            mldsa::max_blocks_per_thread(threads),
        ))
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
        self.groups as u64 * THREADS_PER_GROUP as u64 * KEYS_PER_THREAD as u64
    }

    pub(super) fn mldsa_blocks_per_thread(&self) -> u32 {
        self.mldsa_blocks
    }

    pub fn mldsa_keys_per_launch(&self) -> u64 {
        self.groups as u64 * THREADS_PER_GROUP as u64 * self.mldsa_blocks as u64 * 2
    }

    /// Runs `pipeline` on `groups` threadgroups of `group_size` threads and
    /// waits for it to finish.
    fn run(
        &self,
        pipeline: &ProtocolObject<dyn MTLComputePipelineState>,
        args: &[Arg<'_>],
        groups: u32,
        group_size: u32,
    ) -> Result<(), String> {
        // Command buffers and encoders are autoreleased; without a pool per
        // launch they would pile up for as long as the search runs.
        autoreleasepool(|_| {
            let commands = self
                .queue
                .commandBuffer()
                .ok_or("could not create a GPU command buffer")?;
            let encoder = commands
                .computeCommandEncoder()
                .ok_or("could not create a GPU command encoder")?;
            encoder.setComputePipelineState(pipeline);
            for (index, arg) in args.iter().enumerate() {
                match arg {
                    // SAFETY: every caller binds the arguments its kernel in
                    // vanity.metal declares, in order, with the sizes it reads.
                    Arg::Buffer(buffer) => unsafe {
                        encoder.setBuffer_offset_atIndex(Some(buffer), 0, index)
                    },
                    Arg::Bytes(bytes) => unsafe {
                        encoder.setBytes_length_atIndex(
                            NonNull::from(*bytes).cast::<c_void>(),
                            bytes.len(),
                            index,
                        )
                    },
                }
            }
            encoder.dispatchThreadgroups_threadsPerThreadgroup(size(groups), size(group_size));
            encoder.endEncoding();
            commands.commit();
            commands.waitUntilCompleted();
            if commands.status() != MTLCommandBufferStatus::Completed {
                return Err(commands.error().map_or_else(
                    || "the GPU did not finish the work".to_string(),
                    |e| e.localizedDescription().to_string(),
                ));
            }
            Ok(())
        })
    }

    pub(super) fn search_session(&self) -> Result<Session<'_, PARAM_WORDS>, String> {
        self.session(&self.search, Some(self.table()?))
    }

    /// A session of the ML-DSA search kernel, which takes no table.
    pub(super) fn mldsa_session(&self) -> Result<Session<'_, MLDSA_PARAM_WORDS>, String> {
        self.session(&self.mldsa_search, None)
    }

    fn session<'a, const N: usize>(
        &'a self,
        kernel: &'a ProtocolObject<dyn MTLComputePipelineState>,
        table: Option<&'a ProtocolObject<dyn MTLBuffer>>,
    ) -> Result<Session<'a, N>, String> {
        Ok(Session {
            gpu: self,
            kernel,
            table,
            params: zeroed_buffer(&self.device, N * 4)?,
            result: zeroed_buffer(&self.device, RESULT_WORDS * 4)?,
        })
    }

    /// Public keys for the given seeds, computed on the GPU.
    pub(super) fn derive_public_keys(&self, seeds: &[[u8; 32]]) -> Result<Vec<[u8; 32]>, String> {
        let n = seeds.len() as u32;
        let seeds_buf = buffer_with(&self.device, seeds.as_flattened())?;
        let pubs = new_buffer(&self.device, 32 * seeds.len())?;
        self.run(
            &self.derive,
            &[
                Arg::Buffer(self.table()?),
                Arg::Buffer(&seeds_buf),
                Arg::Buffer(&pubs),
                Arg::Bytes(&n.to_ne_bytes()),
            ],
            n.div_ceil(THREADS_PER_GROUP),
            THREADS_PER_GROUP,
        )
        .map_err(|e| format!("deriving keys on the GPU: {e}"))?;
        // SAFETY: the kernel has finished.
        Ok(unsafe { read::<[u8; 32]>(&pubs, seeds.len()) })
    }

    /// Raw ChaCha20 blocks computed on the GPU, as 16 words per block.
    pub(super) fn chacha_blocks(
        &self,
        params: &[u32; PARAM_WORDS],
        first: u32,
        count: u32,
    ) -> Result<Vec<u32>, String> {
        let params = buffer_with(&self.device, params)?;
        let out = new_buffer(&self.device, 64 * count as usize)?;
        self.run(
            &self.chacha,
            &[
                Arg::Buffer(&params),
                Arg::Bytes(&first.to_ne_bytes()),
                Arg::Bytes(&count.to_ne_bytes()),
                Arg::Buffer(&out),
            ],
            count.div_ceil(THREADS_PER_GROUP),
            THREADS_PER_GROUP,
        )
        .map_err(|e| format!("running ChaCha20 on the GPU: {e}"))?;
        // SAFETY: the kernel has finished.
        Ok(unsafe { read::<u32>(&out, 16 * count as usize) })
    }

    /// Runs the real search kernel on `groups` threadgroups but returns every
    /// key it derived and the kernel's own match decision for each, so they
    /// can all be checked.
    pub(super) fn search_dump(
        &self,
        params: &[u32; PARAM_WORDS],
        groups: u32,
    ) -> Result<(Vec<[u8; 32]>, Vec<bool>), String> {
        let n = groups as usize * THREADS_PER_GROUP as usize * KEYS_PER_THREAD as usize;
        let params = buffer_with(&self.device, params)?;
        let pubs = new_buffer(&self.device, 32 * n)?;
        let hits = new_buffer(&self.device, n)?;
        self.run(
            &self.search_dump,
            &[
                Arg::Buffer(self.table()?),
                Arg::Buffer(&params),
                Arg::Buffer(&pubs),
                Arg::Buffer(&hits),
            ],
            groups,
            THREADS_PER_GROUP,
        )
        .map_err(|e| format!("running the GPU search: {e}"))?;
        // SAFETY: the kernel has finished.
        let (pubs, hits) = unsafe { (read::<[u8; 32]>(&pubs, n), read::<u8>(&hits, n)) };
        Ok((pubs, hits.into_iter().map(|h| h != 0).collect()))
    }

    /// Runs the real ML-DSA search kernel on `groups` threadgroups but
    /// returns every public seed it derived and the kernel's own match
    /// decision for each. `blocks_per_thread` must be the value in `params`.
    pub(super) fn mldsa_dump(
        &self,
        params: &[u32; MLDSA_PARAM_WORDS],
        groups: u32,
        blocks_per_thread: u32,
    ) -> Result<(Vec<[u8; 32]>, Vec<bool>), String> {
        let n = groups as usize * THREADS_PER_GROUP as usize * blocks_per_thread as usize * 2;
        let params = buffer_with(&self.device, params)?;
        let rhos = new_buffer(&self.device, 32 * n)?;
        let hits = new_buffer(&self.device, n)?;
        self.run(
            &self.mldsa_dump,
            &[Arg::Buffer(&params), Arg::Buffer(&rhos), Arg::Buffer(&hits)],
            groups,
            THREADS_PER_GROUP,
        )
        .map_err(|e| format!("running the GPU search: {e}"))?;
        // SAFETY: the kernel has finished.
        let (rhos, hits) = unsafe { (read::<[u8; 32]>(&rhos, n), read::<u8>(&hits, n)) };
        Ok((rhos, hits.into_iter().map(|h| h != 0).collect()))
    }
}

/// One search kernel and the buffers of one search with it: its `N`
/// parameter words and its result.
pub(super) struct Session<'a, const N: usize> {
    gpu: &'a Gpu,
    kernel: &'a ProtocolObject<dyn MTLComputePipelineState>,
    /// The precomputed curve table, for the kernel that takes one.
    table: Option<&'a ProtocolObject<dyn MTLBuffer>>,
    params: Buffer,
    result: Buffer,
}

impl<const N: usize> Session<'_, N> {
    /// Runs one launch of the search kernel and returns its result words.
    pub(super) fn launch(&mut self, words: &[u32; N]) -> Result<[u32; RESULT_WORDS], String> {
        // SAFETY: every launch is waited for, so the GPU is not using the
        // buffer.
        unsafe { write(&self.params, words) };
        // The kernels take the table first if they take it at all, then the
        // parameters and the result, as declared in vanity.metal.
        let mut args = Vec::with_capacity(3);
        if let Some(table) = self.table {
            args.push(Arg::Buffer(table));
        }
        args.push(Arg::Buffer(&self.params));
        args.push(Arg::Buffer(&self.result));
        let gpu = self.gpu;
        gpu.run(self.kernel, &args, gpu.groups, THREADS_PER_GROUP)
            .map_err(|e| format!("running the GPU search: {e}"))?;
        // SAFETY: the launch has finished.
        let found = unsafe { read::<u32>(&self.result, RESULT_WORDS) };
        Ok(found.try_into().expect("RESULT_WORDS words"))
    }

    /// Ends the session. Dropping it zeroes the parameter and result buffers
    /// (see the Drop impl), so this cannot fail; it returns a Result because
    /// the CUDA backend's wipe can.
    pub(super) fn wipe(self) -> Result<(), String> {
        Ok(())
    }

    fn clear(&mut self) {
        // SAFETY: every launch is waited for, so the GPU is not using them.
        unsafe {
            zero(&self.params);
            zero(&self.result);
        }
    }
}

/// The parameters hold the ChaCha20 key of the last launch, and the result a
/// match. Zeroing them on drop covers every path out of a search, including
/// an error in the middle of one.
impl<const N: usize> Drop for Session<'_, N> {
    fn drop(&mut self) {
        self.clear();
    }
}

/// Metal GPU `ordinal`, if it is an Apple silicon GPU. The kernel and its
/// table size are tuned and tested for those (M1 and later), which share
/// memory with the CPU.
fn apple_silicon_device(ordinal: usize) -> Result<Retained<ProtocolObject<dyn MTLDevice>>, String> {
    let devices = MTLCopyAllDevices();
    let count = devices.count();
    if count == 0 {
        return Err("no Metal GPU found".into());
    }
    if ordinal >= count {
        return Err(format!(
            "there is no GPU {ordinal}; Metal reports {count} (numbered from 0)"
        ));
    }
    let device = devices.objectAtIndex(ordinal);
    if !device.supportsFamily(MTLGPUFamily::Apple7) {
        return Err(format!(
            "{} is not an Apple silicon GPU, and the Metal search supports only those",
            device.name()
        ));
    }
    Ok(device)
}

/// A compute pipeline for kernel `function` of the compiled shader.
fn new_pipeline(
    device: &ProtocolObject<dyn MTLDevice>,
    library: &ProtocolObject<dyn MTLLibrary>,
    function: &str,
) -> Result<Pipeline, String> {
    let kernel = library
        .newFunctionWithName(&NSString::from_str(function))
        .ok_or_else(|| format!("the GPU code has no kernel {function}"))?;
    let state = device
        .newComputePipelineStateWithFunction_error(&kernel)
        .map_err(|e| {
            format!(
                "preparing GPU kernel {function}: {}",
                e.localizedDescription()
            )
        })?;
    if state.maxTotalThreadsPerThreadgroup() < THREADS_PER_GROUP as usize {
        return Err(format!(
            "GPU kernel {function} cannot run {THREADS_PER_GROUP} threads per group"
        ));
    }
    Ok(state)
}

/// A fresh ChaCha20 key for a calibration launch.
fn random_key() -> Result<Zeroizing<[u8; 32]>, String> {
    let mut key = Zeroizing::new([0u8; 32]);
    OsRng
        .try_fill_bytes(&mut key[..])
        .map_err(|e| format!("reading system randomness: {e}"))?;
    Ok(key)
}

/// The fastest of three timed launches. One launch before them wakes the GPU
/// up, and the fastest is the one least slowed down by other work on the GPU.
fn fastest_launch(mut launch: impl FnMut() -> Result<(), String>) -> Result<Duration, String> {
    launch()?;
    let mut fastest = Duration::MAX;
    for _ in 0..3 {
        let start = Instant::now();
        launch()?;
        fastest = fastest.min(start.elapsed());
    }
    Ok(fastest)
}

/// The launch size that takes about LAUNCH_TARGET, given that a launch of
/// size `base` took `elapsed`. Never below `base`, so that a busy GPU at
/// start cannot shrink the launches, and never above `max`.
fn scaled_to_target(base: u32, elapsed: Duration, max: u32) -> u32 {
    let scale = LAUNCH_TARGET.as_secs_f64() / elapsed.as_secs_f64().max(1e-6);
    (base as f64 * scale).clamp(base as f64, max as f64) as u32
}

fn size(width: u32) -> MTLSize {
    MTLSize {
        width: width as usize,
        height: 1,
        depth: 1,
    }
}

/// A buffer in memory shared by the CPU and the GPU.
fn new_buffer(device: &ProtocolObject<dyn MTLDevice>, bytes: usize) -> Result<Buffer, String> {
    device
        .newBufferWithLength_options(bytes.max(1), MTLResourceOptions::StorageModeShared)
        .ok_or_else(|| {
            format!(
                "could not allocate {} MB of GPU memory",
                bytes.div_ceil(1 << 20)
            )
        })
}

fn zeroed_buffer(device: &ProtocolObject<dyn MTLDevice>, bytes: usize) -> Result<Buffer, String> {
    let buffer = new_buffer(device, bytes)?;
    // SAFETY: the buffer is new, so the GPU has not seen it.
    unsafe { zero(&buffer) };
    Ok(buffer)
}

fn buffer_with<T: Copy>(
    device: &ProtocolObject<dyn MTLDevice>,
    items: &[T],
) -> Result<Buffer, String> {
    let buffer = new_buffer(device, size_of_val(items))?;
    // SAFETY: the buffer is new, so the GPU has not seen it.
    unsafe { write(&buffer, items) };
    Ok(buffer)
}

// Shared-storage buffers are plain memory to the CPU. Touching one while a
// GPU command uses it is a data race, hence the `unsafe` on these three.

/// Copies `items` to the start of `buffer`.
///
/// # Safety
/// The GPU must not be using the buffer.
unsafe fn write<T: Copy>(buffer: &ProtocolObject<dyn MTLBuffer>, items: &[T]) {
    assert!(
        size_of_val(items) <= buffer.length(),
        "write past the end of a GPU buffer"
    );
    // SAFETY: the size was checked above; the caller rules out the GPU.
    unsafe {
        std::ptr::copy_nonoverlapping(
            items.as_ptr(),
            buffer.contents().as_ptr().cast::<T>(),
            items.len(),
        )
    };
}

/// The first `count` items of `buffer`.
///
/// # Safety
/// The GPU must not be writing the buffer, and the bytes must be valid `T`s.
unsafe fn read<T: Copy>(buffer: &ProtocolObject<dyn MTLBuffer>, count: usize) -> Vec<T> {
    assert!(
        count * size_of::<T>() <= buffer.length(),
        "read past the end of a GPU buffer"
    );
    // SAFETY: the size was checked above; the caller rules out the GPU.
    unsafe { std::slice::from_raw_parts(buffer.contents().as_ptr().cast::<T>(), count) }.to_vec()
}

/// Overwrites all of `buffer` with zeros, in a way the compiler cannot drop.
///
/// # Safety
/// The GPU must not be using the buffer.
unsafe fn zero(buffer: &ProtocolObject<dyn MTLBuffer>) {
    // SAFETY: the slice is exactly the buffer; the caller rules out the GPU.
    unsafe {
        std::slice::from_raw_parts_mut(buffer.contents().as_ptr().cast::<u8>(), buffer.length())
    }
    .zeroize();
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::tests::{gpu, kernel_define, mldsa_gpu};

    #[test]
    fn table_layout_matches_kernel() {
        assert_eq!(kernel_define("WINDOW_BITS"), WINDOW_BITS);
        assert_eq!(kernel_define("TABLE_CHUNK"), TABLE_CHUNK);
    }

    #[test]
    fn launch_size_follows_the_timing() {
        let groups = |elapsed| scaled_to_target(CALIBRATION_GROUPS, elapsed, MAX_GROUPS);
        assert_eq!(groups(LAUNCH_TARGET), CALIBRATION_GROUPS);
        assert_eq!(groups(LAUNCH_TARGET / 4), 4 * CALIBRATION_GROUPS);
        // A busy GPU must not shrink the launches below the calibration size,
        // and a fast or zero timing must not overflow the block counter.
        assert_eq!(groups(LAUNCH_TARGET * 10), CALIBRATION_GROUPS);
        assert_eq!(groups(Duration::from_micros(100)), MAX_GROUPS);
        assert_eq!(groups(Duration::ZERO), MAX_GROUPS);
    }

    /// After a launch that found a match, both buffers of a session hold
    /// secrets: the ChaCha20 key and the match. Dropping the session, which
    /// every search does on every path, must zero all of it.
    fn assert_drop_zeroes<const N: usize>(mut session: Session<'_, N>, words: &[u32; N]) {
        let found = session.launch(words).unwrap();
        assert_eq!(found[0], 1, "a one-letter target matches in every launch");
        let (params, result) = (session.params.clone(), session.result.clone());
        // SAFETY: the launch has finished, and the GPU is idle afterwards.
        let words_of = |buffer: &Buffer| unsafe { read::<u32>(buffer, buffer.length() / 4) };
        assert!(
            words_of(&params)[..8].iter().all(|&w| w != 0),
            "the key is there"
        );

        drop(session);
        assert!(words_of(&params).iter().all(|&w| w == 0));
        assert!(words_of(&result).iter().all(|&w| w == 0));
    }

    /// A ChaCha20 key with no zero word, so that a wipe shows in every word.
    fn key_and_nonce() -> ([u8; 32], [u8; 12]) {
        let (mut key, mut nonce) = ([0u8; 32], [0u8; 12]);
        OsRng.fill_bytes(&mut key);
        OsRng.fill_bytes(&mut nonce);
        for byte in key.iter_mut().step_by(4) {
            *byte |= 1;
        }
        (key, nonce)
    }

    #[test]
    fn dropped_ed25519_session_leaves_no_key() {
        let Some(gpu) = gpu() else { return };
        let (key, nonce) = key_and_nonce();
        let always = Matcher::new("A", true).unwrap();
        let words = param_words(&key, &nonce, Some(&always));
        assert_drop_zeroes(gpu.search_session().unwrap(), &words);
    }

    #[test]
    fn dropped_mldsa_session_leaves_no_key() {
        let Some(gpu) = mldsa_gpu() else { return };
        let (key, nonce) = key_and_nonce();
        let always = Matcher::for_key(KeyType::Mldsa44Ed25519, "A", true).unwrap();
        let words = mldsa::param_words(&key, &nonce, &always, 1);
        assert_drop_zeroes(gpu.mldsa_session().unwrap(), &words);
    }

    /// The Ed25519 table costs about 820 MB, so only a GPU opened for
    /// Ed25519 keys builds it, and only such a GPU runs Ed25519 kernels.
    #[test]
    fn only_an_ed25519_gpu_has_the_table() {
        let (Some(ed25519), Some(mldsa)) = (gpu(), mldsa_gpu()) else {
            return;
        };
        assert!(ed25519.table.is_some());
        assert!(mldsa.table.is_none());
        assert!(mldsa.search_session().is_err());
        assert!(mldsa.derive_public_keys(&[[0; 32]]).is_err());
    }
}

#[cfg(test)]
mod tuning {
    use super::*;
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

    /// Keys per second of the real search kernel at several launch sizes.
    /// `cargo test --release tuning -- --ignored --nocapture --test-threads=1`
    /// (one test at a time, or the tuning tests share the GPU)
    #[test]
    #[ignore]
    fn launch_sizes() {
        let mut gpu = Gpu::open(0, KeyType::Ed25519).expect("GPU");
        eprintln!("calibrated launch size: {} groups", gpu.groups);
        let matcher = Matcher::new(&"z".repeat(40), false).unwrap();
        for groups in [256, 512, 1024, 2048, 4096] {
            gpu.groups = groups;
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
            let seconds = start.elapsed().as_secs_f64();
            let keys = total.load(Ordering::Relaxed);
            let launches = keys / gpu.keys_per_launch();
            eprintln!(
                "{groups:>5} groups: {:>6.2} M keys/s, {:>6.1} ms per launch",
                keys as f64 / seconds / 1e6,
                1e3 * seconds / launches as f64
            );
        }
    }

    /// Keys per second of the ML-DSA search kernel at several launch sizes.
    /// `cargo test --release tuning -- --ignored --nocapture --test-threads=1`
    #[test]
    #[ignore]
    fn mldsa_launch_sizes() {
        let mut gpu = Gpu::open(0, KeyType::Mldsa44Ed25519).expect("GPU");
        eprintln!(
            "calibrated: {} groups, {} ChaCha20 blocks per thread",
            gpu.groups, gpu.mldsa_blocks
        );
        let matcher = Matcher::for_key(KeyType::Mldsa44Ed25519, &"z".repeat(40), false).unwrap();
        let calibrated = gpu.mldsa_blocks;
        for blocks in [calibrated / 4, calibrated / 2, calibrated, calibrated * 2] {
            gpu.mldsa_blocks = blocks.max(1);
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
            let seconds = start.elapsed().as_secs_f64();
            let keys = total.load(Ordering::Relaxed);
            let launches = keys / gpu.mldsa_keys_per_launch();
            eprintln!(
                "{:>5} blocks/thread: {:>7.1} M keys/s, {:>6.1} ms per launch",
                gpu.mldsa_blocks,
                keys as f64 / seconds / 1e6,
                1e3 * seconds / launches as f64
            );
        }
    }
}
