//! Metal backend: Apple GPUs on macOS.
//!
//! macOS compiles the shader in `vanity.metal` when a GPU is opened, so
//! building needs no Xcode and running needs nothing beyond the OS.

use super::{max_blocks_per_thread, param_words, KEY_WORDS, PARAM_WORDS, RESULT_WORDS};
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

pub(super) const THREADS_PER_GROUP: u32 = 64;
/// One search launch should take about this long: long enough that the time
/// between launches does not matter, short enough that Ctrl-C and the
/// display stay responsive on every Mac.
const LAUNCH_TARGET: Duration = Duration::from_millis(100);
/// ChaCha20 blocks per thread for timing the search kernel, and the fewest
/// per launch. A candidate costs one Keccak permutation, so each thread needs
/// many blocks to keep a launch long enough.
const CALIBRATION_BLOCKS: u32 = 16;
/// Threadgroups per launch: enough threads to keep every core of a large
/// Apple GPU busy. The ChaCha20 blocks per thread set the length of a launch.
const GROUPS: u32 = 2048;
// The calibration launch must fit under the limit of the block counter.
const _: () = assert!(CALIBRATION_BLOCKS <= u32::MAX / (GROUPS * THREADS_PER_GROUP));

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
    search: Pipeline,
    dump: Pipeline,
    chacha: Pipeline,
    /// Threadgroups per launch of the search kernel.
    groups: u32,
    /// ChaCha20 blocks per thread in a launch of the search kernel.
    blocks: u32,
}

// SAFETY: Metal devices, command queues and pipeline states are thread-safe
// objects. Every buffer is created and used within one call or one session.
unsafe impl Send for Gpu {}
unsafe impl Sync for Gpu {}

/// A kernel argument, bound at the index of its position in the list.
enum Arg<'a> {
    Buffer(&'a ProtocolObject<dyn MTLBuffer>),
    Bytes(&'a [u8]),
}

impl Gpu {
    /// Opens GPU `ordinal` to search for `key_type` keys: compiles the
    /// shader, runs the self-test of that search and sizes its launches.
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

        let mut gpu = Self {
            ordinal,
            name,
            key_type,
            search: pipeline("mldsa_search")?,
            dump: pipeline("mldsa_dump")?,
            chacha: pipeline("chacha_blocks")?,
            groups: GROUPS,
            blocks: CALIBRATION_BLOCKS,
            device,
            queue,
        };
        gpu.self_test()?;
        gpu.blocks = gpu.calibrated_blocks()?;
        Ok(gpu)
    }

    /// Times the search kernel and returns the ChaCha20 blocks per thread for
    /// a launch of about LAUNCH_TARGET. Apple GPUs range from 7 to 80 cores,
    /// so a fixed size would be too short on one and too long on another.
    fn calibrated_blocks(&self) -> Result<u32, String> {
        let unmatchable = Matcher::new(self.key_type, &"z".repeat(40), false)?;
        let key = random_key()?;
        let words = param_words(&key, &[0; 12], &unmatchable, CALIBRATION_BLOCKS);
        let mut session = self.session()?;
        let fastest = fastest_launch(|| session.launch(&words).map(drop))?;
        session.wipe()?;
        let threads = self.groups as u64 * THREADS_PER_GROUP as u64;
        Ok(scaled_to_target(
            CALIBRATION_BLOCKS,
            fastest,
            max_blocks_per_thread(threads),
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

    pub(super) fn blocks_per_thread(&self) -> u32 {
        self.blocks
    }

    pub fn keys_per_launch(&self) -> u64 {
        self.groups as u64 * THREADS_PER_GROUP as u64 * self.blocks as u64 * 2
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

    /// The buffers of one search.
    pub(super) fn session(&self) -> Result<Session<'_>, String> {
        Ok(Session {
            gpu: self,
            params: zeroed_buffer(&self.device, PARAM_WORDS * 4)?,
            result: zeroed_buffer(&self.device, RESULT_WORDS * 4)?,
        })
    }

    /// Raw ChaCha20 blocks computed on the GPU, as 16 words per block.
    pub(super) fn chacha_blocks(
        &self,
        key_and_nonce: &[u32; KEY_WORDS],
        first: u32,
        count: u32,
    ) -> Result<Vec<u32>, String> {
        let params = buffer_with(&self.device, &key_and_nonce[..])?;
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
    /// public seed it derived and the kernel's own match decision for each,
    /// so they can all be checked. `blocks_per_thread` must be the value in
    /// `params`.
    pub(super) fn dump(
        &self,
        params: &[u32; PARAM_WORDS],
        groups: u32,
        blocks_per_thread: u32,
    ) -> Result<(Vec<[u8; 32]>, Vec<bool>), String> {
        let n = groups as usize * THREADS_PER_GROUP as usize * blocks_per_thread as usize * 2;
        let params = buffer_with(&self.device, &params[..])?;
        let rhos = new_buffer(&self.device, 32 * n)?;
        let hits = new_buffer(&self.device, n)?;
        self.run(
            &self.dump,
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

/// The buffers of one search: its parameters and its result.
pub(super) struct Session<'a> {
    gpu: &'a Gpu,
    params: Buffer,
    result: Buffer,
}

impl Session<'_> {
    /// Runs one launch of the search kernel and returns its result words.
    pub(super) fn launch(
        &mut self,
        words: &[u32; PARAM_WORDS],
    ) -> Result<[u32; RESULT_WORDS], String> {
        // SAFETY: every launch is waited for, so the GPU is not using the
        // buffer.
        unsafe { write(&self.params, &words[..]) };
        // The kernel takes the parameters and the result, as declared in
        // vanity.metal.
        let args = [Arg::Buffer(&self.params), Arg::Buffer(&self.result)];
        let gpu = self.gpu;
        gpu.run(&gpu.search, &args, gpu.groups, THREADS_PER_GROUP)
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
impl Drop for Session<'_> {
    fn drop(&mut self) {
        self.clear();
    }
}

/// Metal GPU `ordinal`, if it is an Apple silicon GPU. The kernel is tuned
/// and tested for those (M1 and later), which share memory with the CPU.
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
    use crate::gpu::tests::gpu;

    #[test]
    fn launch_size_follows_the_timing() {
        let max = max_blocks_per_thread(GROUPS as u64 * THREADS_PER_GROUP as u64);
        let blocks = |elapsed| scaled_to_target(CALIBRATION_BLOCKS, elapsed, max);
        assert_eq!(blocks(LAUNCH_TARGET), CALIBRATION_BLOCKS);
        assert_eq!(blocks(LAUNCH_TARGET / 4), 4 * CALIBRATION_BLOCKS);
        // A busy GPU must not shrink the launches below the calibration size,
        // and a fast or zero timing must not overflow the block counter.
        assert_eq!(blocks(LAUNCH_TARGET * 10), CALIBRATION_BLOCKS);
        assert_eq!(blocks(Duration::from_micros(1)), max);
        assert_eq!(blocks(Duration::ZERO), max);
    }

    /// After a launch that found a match, both buffers of a session hold
    /// secrets: the ChaCha20 key and the match. Dropping the session, which
    /// every search does on every path, must zero all of it.
    fn assert_drop_zeroes(mut session: Session<'_>, words: &[u32; PARAM_WORDS]) {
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
    fn dropped_session_leaves_no_key() {
        for key_type in KeyType::ALL {
            let Some(gpu) = gpu(key_type) else { return };
            let (key, nonce) = key_and_nonce();
            let always = Matcher::new(key_type, "A", true).unwrap();
            let words = param_words(&key, &nonce, &always, 1);
            assert_drop_zeroes(gpu.session().unwrap(), &words);
        }
    }
}

#[cfg(test)]
mod tuning {
    use super::*;
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

    /// Keys per second of the search kernel at several launch sizes, for each
    /// key type.
    /// `cargo test --release tuning -- --ignored --nocapture --test-threads=1`
    #[test]
    #[ignore]
    fn launch_sizes() {
        for key_type in KeyType::ALL {
            let mut gpu = Gpu::open(0, key_type).expect("GPU");
            eprintln!(
                "{}: calibrated to {} groups, {} ChaCha20 blocks per thread",
                key_type.name(),
                gpu.groups,
                gpu.blocks
            );
            let matcher = Matcher::new(key_type, &"z".repeat(40), false).unwrap();
            let calibrated = gpu.blocks;
            for blocks in [calibrated / 4, calibrated / 2, calibrated, calibrated * 2] {
                gpu.blocks = blocks.max(1);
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
                    "{:>5} blocks/thread: {:>7.1} M keys/s, {:>6.1} ms per launch",
                    gpu.blocks,
                    keys as f64 / seconds / 1e6,
                    1e3 * seconds / launches as f64
                );
            }
        }
    }
}
