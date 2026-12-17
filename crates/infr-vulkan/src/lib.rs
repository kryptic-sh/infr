//! Vulkan backend (`ash` + SPIR-V). The MVP `Backend` impl.
//!
//! Reference: `ref/llama.cpp/ggml/src/ggml-vulkan/` and its `vulkan-shaders/*.comp`
//! (reuse the tuned quant matmul / dequant / attention shaders). Enable device features
//! `VK_KHR_cooperative_matrix`, `shaderFloat16`, `VK_KHR_16bit_storage`,
//! `VK_KHR_shader_subgroup_extended_types`. See docs/architecture.md.
#![allow(dead_code)]
// GPU kernel record/dispatch APIs bind many distinct buffers (weights, scales, activations,
// scratch) — wide signatures are inherent here, not a refactor smell.
#![allow(clippy::too_many_arguments)]

mod adapter;
mod attn_chunk;
#[cfg(test)]
mod attn_flash_few_rows_tests;
#[cfg(test)]
mod attn_mrows_gqa_tests;
#[cfg(test)]
mod attn_mrows_tests;
pub mod bench;
mod caps;
pub mod ep;
mod gemm;
#[cfg(test)]
mod gemv_variant_tests;
mod gpu_wait;
#[cfg(test)]
mod kernel_precision;
#[cfg(test)]
mod kq_gemm_tests;
pub mod linear;
mod llc;
mod matmul;
mod multi;
mod ops;
pub mod p2p;
pub mod pager;
mod pcache;
pub mod pipeline;
mod pool;
mod precision;
mod precision_table;
#[cfg(test)]
mod precision_tokens;
mod recorder;
mod recycle;
#[cfg(test)]
mod shader_scan;
mod spirv;
pub mod tp;
pub mod tp_allreduce;
pub mod tp_sem;
pub mod tuning;
#[cfg(test)]
mod uma_probe;
mod vkext;
#[cfg(all(test, windows))]
mod wddm_probe;
mod work;

pub use ep::{EpBuffer, ExpertParallelBackend};
pub use gemm::Q2WarpMode;
pub use gpu_wait::{any_backend_poisoned, DEFAULT_GPU_WAIT_TIMEOUT_MS};
pub use llc::LlcFigure;
pub use p2p::{P2pExport, P2pHandleType};
pub use pipeline::{PipelineBackend, PipelineBuffer};
pub use recorder::{check_bda_chunk_cap, FlashStage, RecordedCmd, Recorder};
pub use tp::{TensorParallelBackend, TpBuffer, TpRole};
pub use tp_allreduce::{AllReduce, AllReduceMode};
pub use tp_sem::{TpExportSemaphore, TpImportSemaphore};

/// Shared-memory bytes consumed per query row of a flash-attention prefill tile
/// (`Ss` + `Ps` + `Os` + softmax state + the masked V tiles, at `BN=64` / `HD=128`) of the default
/// builds: the most of `attn_flash` and `attn_flash_partial` (940) and `attn_flash_warp` (972).
/// The opt-in `-DSTAGE` builds hold 908 per row plus a 4096-byte slab instead, 1036 per row at
/// `BM=32` (33152 B), which this does not cover. The tile height is chosen so
/// `rows * FLASH_SHARED_PER_ROW <= maxComputeSharedMemorySize`, else the smallest tile
/// (`BM=32`) is taken; nothing checks that one fits (docs/backlog.md B-FLASH-STAGE-32K). Keep in
/// sync with `attn_flash{,_warp,_partial}.comp`.
pub const FLASH_SHARED_PER_ROW: u32 = 972;
/// Shared-memory bytes consumed per query row of the `attn_flash_own` prefill tile: `Ss`, `Ps`,
/// the per-subgroup rescale scratch, softmax state and the masked V tiles, at `BN=64` /
/// `HD=128`. 588, down from [`FLASH_SHARED_PER_ROW`] because the loop-carried O accumulators
/// need no `Os` slab. Keep in sync with `attn_flash_own.comp`.
pub const FLASH_OWN_SHARED_PER_ROW: u32 = 588;
/// Shared-memory bytes per query row of the GQA-folded `attn_flash_own` tile: identical to
/// [`FLASH_OWN_SHARED_PER_ROW`] (588) because the fold stages Q through `Ps` in `BN`-column
/// passes before the KV loop instead of keeping a dedicated `Qs` slab.
/// Keep in sync with `attn_flash_own.comp`.
pub const FLASH_OWN_FOLD_SHARED_PER_ROW: u32 = FLASH_OWN_SHARED_PER_ROW;
/// Same, for the register-O flash tile (`sfsh` + `Psh` + `pvsh` + state + the masked V tiles);
/// smallest tile is `BR=64`.
/// Keep in sync with `attn_flash_reg.comp`.
pub const FLASH_REG_SHARED_PER_ROW: u32 = 492;

use rayon::prelude::*;
use std::collections::HashMap;
use std::ffi::CStr;
use std::mem::ManuallyDrop;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use ash::vk;
use heapr::Allocation;
use heapr_vulkan::{DedicatedBuffer, Location};

use infr_core::{
    backend::{Bindings, Buffer, BufferUsage, Capabilities, KvAllocCost, KvRowAlign, Plan},
    budget::{spill_report_line, SpillNouns, SpillTally},
    config::Config,
    error::Result,
    graph::Graph,
    Backend, SizeSpec,
};

// ── helpers ───────────────────────────────────────────────────────────────────

/// Terse local shorthand for the shared [`infr_core::error::backend`] constructor.
use infr_core::error::backend as be;

/// Parse an `INFR_DEV` value into the Vulkan device index it asks for (`None` = "use the discrete
/// default"). `INFR_DEV` is the SINGLE device-selection env, sharing the CLI's `--dev` grammar, so
/// it can hold a non-Vulkan spec:
///   * `None` / empty / whitespace → `None` (discrete default),
///   * `metal` / `cpu` (case-insensitive) → `None` — TOLERATED, not an error: a process only
///     reaches the Vulkan constructor when it actually built a Vulkan backend (e.g. a non-macOS
///     build), so a leftover non-Vulkan spec must not hard-fail device selection,
///   * anything else is treated as a Vulkan index (`VulkanN`, `vulkanN`, or a bare `N`). An
///     unparseable value is a HARD ERROR — silently running on a different GPU than asked produces
///     plausible-but-wrong numbers, so a typo must fail loudly.
///
/// The range check is [`resolve_snapshot_index`]'s, against the snapshot the request resolves
/// through.
fn resolve_infr_dev_index(spec: Option<&str>) -> Result<Option<usize>> {
    // Which specs name a Vulkan device at all is `vulkan_dev_spec`'s to say, shared with the
    // test kit's skip policy.
    let (Some(spec), Some(s)) = (spec, infr_core::config::vulkan_dev_spec(spec)) else {
        return Ok(None);
    };
    let lower = s.to_ascii_lowercase();
    let idx_str = lower.strip_prefix("vulkan").unwrap_or(&lower);
    let idx: usize = idx_str.parse().map_err(|_| {
        be(format!(
            "INFR_DEV/--dev: expected `VulkanN` (e.g. Vulkan0, Vulkan1), got `{spec}`"
        ))
    })?;
    Ok(Some(idx))
}

/// What the selection rules know about one enumerated physical device.
#[derive(Debug, Clone, PartialEq)]
struct DeviceId {
    kind: vk::PhysicalDeviceType,
    uuid: Option<[u8; vk::UUID_SIZE]>,
    name: String,
}

/// The process's one Vulkan loader and `VkInstance`, which every backend and every
/// [`VulkanBackend::enumerate_devices`] use: a backend creates and destroys only its own
/// `VkDevice`. Drivers do not survive unbounded instance lifetimes in one process (NVIDIA's stops
/// listing its GPU after a fixed number of them), and creating one is slow, so the process creates
/// one and never destroys it.
///
/// **Lifetime.** Created by the first [`shared_vk`] that succeeds and never destroyed: it is leaked
/// at exit, where the OS reclaims it with the process, as for any process-lifetime singleton. A
/// count of users that destroys it at zero would not do, since tests build backends one after
/// another and every return to zero would cost an instance lifetime. Because it outlives
/// everything, no `VkDevice` (or any object made from one) can outlive it, whatever order
/// backends drop in, and a backend that leaks its device after a GPU hang leaks nothing more.
/// `tests::the_shared_instance_is_never_destroyed` scans the crate's `src/` for a second creation
/// or any destruction of it, or of an instance-level child object; being a text scan, it cannot
/// see a call built by a macro or made outside `src/` (`tests/`, `examples/` and `benches/` are
/// not scanned, and the examples create instances of their own, in their own processes).
///
/// **Instance-level choices** are fixed here, once: Vulkan 1.3, the `infr` app info, no instance
/// extensions and no layers, as every backend asked for; a device listing, which used to send no
/// application or engine name, now sends this one too. Nothing in [`Config`] reaches instance
/// creation, so no backend can ask for a different instance. What the loader reads from the
/// environment at creation (`VK_LOADER_LAYERS_ENABLE`, `VK_INSTANCE_LAYERS`, `VK_DRIVER_FILES`
/// and the like) is read at the first creation only: a process that changes them later runs on
/// the instance they described then.
///
/// **Threads.** `ash::Entry` and `ash::Instance` are `Send + Sync` (function tables, a reference
/// to the loaded library, and the dispatchable handle ash declares both). Vulkan requires external
/// synchronisation of the instance handle only for `vkDestroyInstance`, which is never called; the
/// other instance-level calls used on it (among others `vkEnumeratePhysicalDevices`,
/// `vkEnumerateDeviceExtensionProperties`, the `vkGetPhysicalDevice*` queries,
/// `vkGetInstanceProcAddr` and `vkCreateDevice`) need none, so sharing it takes no lock. The
/// instance has no debug messenger or surface, whose destruction would need one.
struct SharedVk {
    entry: ash::Entry,
    instance: ash::Instance,
}

/// The process's [`SharedVk`], created on first use. A failure (no loader, no driver) is not kept:
/// the next call tries again, which costs no instance lifetime since none was created.
fn shared_vk() -> Result<&'static SharedVk> {
    static SHARED: OnceLock<SharedVk> = OnceLock::new();
    static CREATING: Mutex<()> = Mutex::new(());
    init_once(&SHARED, &CREATING, create_shared_vk)
}

/// The value in `cell`, `create`d when there is none yet, at most once per success however many
/// threads ask at once: `creating` serialises the creators, and a creator that finds the cell
/// filled after taking it returns that value. An `Err` leaves the cell empty.
fn init_once<'a, T>(
    cell: &'a OnceLock<T>,
    creating: &Mutex<()>,
    create: impl FnOnce() -> Result<T>,
) -> Result<&'a T> {
    if let Some(v) = cell.get() {
        return Ok(v);
    }
    // A creator that panicked left nothing in the cell, so the lock guards nothing broken.
    let _guard = creating
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(v) = cell.get() {
        return Ok(v);
    }
    let v = create()?;
    Ok(cell.get_or_init(|| v))
}

/// Load the Vulkan loader and create the shared instance (see [`SharedVk`] for what it is created
/// with). The error texts are the ones the bench harness recognises as "no Vulkan here".
fn create_shared_vk() -> Result<SharedVk> {
    let entry = unsafe { ash::Entry::load() }.map_err(|e| be(format!("ash::Entry::load: {e}")))?;
    let app_info = vk::ApplicationInfo::default()
        .application_name(c"infr")
        .application_version(vk::make_api_version(0, 0, 1, 0))
        .engine_name(c"infr-vulkan")
        .engine_version(vk::make_api_version(0, 0, 1, 0))
        .api_version(vk::API_VERSION_1_3);
    let instance = unsafe {
        entry.create_instance(
            &vk::InstanceCreateInfo::default().application_info(&app_info),
            None,
        )
    }
    .map_err(|e| be(format!("create_instance: {e}")))?;
    Ok(SharedVk { entry, instance })
}

/// The `VulkanN` list as this process first saw it: the device behind each index for the rest of
/// the process. An index is only a position in the loader's answer at that moment, and that answer
/// can change mid-process when a driver stops listing its GPU, after which every index past it
/// would name the next device in line. Resolving every index through this one list keeps
/// `Vulkan0` and `Vulkan1` two devices for the whole run, or makes the gone one an error.
fn device_snapshot_cell() -> &'static OnceLock<Vec<DeviceId>> {
    static SNAPSHOT: OnceLock<Vec<DeviceId>> = OnceLock::new();
    &SNAPSHOT
}

/// The snapshot in `cell`, taking `ids` as it when there is none yet. An empty listing is not
/// taken, so a process that looked before its GPU was there is not left without one.
fn device_snapshot<'a>(cell: &'a OnceLock<Vec<DeviceId>>, ids: &[DeviceId]) -> &'a [DeviceId] {
    match cell.get() {
        Some(snap) => snap,
        None if ids.is_empty() => &[],
        // Two first selections racing both land here; `get_or_init` keeps one list for both.
        None => cell.get_or_init(|| ids.to_vec()),
    }
}

/// `VulkanN` resolved through the snapshot `snap` to a position in today's listing `ids`. Pure, so
/// the rule is testable without a GPU.
///
/// Outside the snapshot: no such device. A snapshot device with a UUID: that UUID wherever it now
/// sits, or an error when it is gone, never the device that took its position. A device without a
/// UUID cannot be found by identity, so it keeps its position, and only while that position still
/// holds a device without a UUID of the same class and name; anything else there is an error, so
/// it cannot alias a device another index names. `what` names the request in the errors.
fn resolve_snapshot_index(
    idx: usize,
    snap: &[DeviceId],
    ids: &[DeviceId],
    what: &str,
) -> Result<usize> {
    let listing = |list: &[DeviceId]| {
        let names: Vec<String> = list
            .iter()
            .enumerate()
            .map(|(i, d)| format!("Vulkan{i}={}", d.name))
            .collect();
        format!("{}: {}", list.len(), names.join(", "))
    };
    let Some(dev) = snap.get(idx) else {
        return Err(be(format!(
            "{what}: no such Vulkan device (this process's device list has {})",
            listing(snap)
        )));
    };
    let found = match dev.uuid {
        Some(uuid) => ids.iter().position(|d| d.uuid == Some(uuid)),
        None => ids
            .get(idx)
            .filter(|d| d.uuid.is_none() && d.kind == dev.kind && d.name == dev.name)
            .map(|_| idx),
    };
    found.ok_or_else(|| {
        let id = match dev.uuid {
            Some(uuid) => {
                let hex: String = uuid.iter().map(|b| format!("{b:02x}")).collect();
                format!("UUID {hex}")
            }
            None => format!("no UUID, position {idx}"),
        };
        be(format!(
            "{what}: the selected Vulkan device {} ({id}) is no longer enumerated (this system \
             now has {}); refusing to bind another device in its place",
            dev.name,
            listing(ids)
        ))
    })
}

/// The request `req` (`Some(N)` = `VulkanN`, `None` = the discrete default) resolved through the
/// snapshot: `(N, position in ids)`. The default is the snapshot's first discrete GPU, else its
/// first device, so it too stays on the device it named first.
fn resolve_device(
    req: Option<usize>,
    snap: &[DeviceId],
    ids: &[DeviceId],
    what: &str,
) -> Result<(usize, usize)> {
    // No snapshot means no GPU was ever listed (one is never taken empty), whatever was asked for.
    // The bench harness skips on exactly this message. With a snapshot, an empty listing is a GPU
    // that went away, and resolves below to the error that names it.
    if snap.is_empty() {
        return Err(be("no Vulkan physical devices"));
    }
    let idx = match req {
        Some(idx) => idx,
        None => snap
            .iter()
            .position(|d| d.kind == vk::PhysicalDeviceType::DISCRETE_GPU)
            .unwrap_or(0),
    };
    Ok((idx, resolve_snapshot_index(idx, snap, ids, what)?))
}

/// Every snapshot index still present in `ids`, as `(N, position in ids)`, in index order: what a
/// listing reports once a snapshot exists. A device that has dropped out is left out and its index
/// stays taken, so the indices shown are the ones `--dev` and `new_on` bind.
fn snapshot_positions(snap: &[DeviceId], ids: &[DeviceId]) -> Vec<(usize, usize)> {
    (0..snap.len())
        .filter_map(|i| {
            resolve_snapshot_index(i, snap, ids, "")
                .ok()
                .map(|pos| (i, pos))
        })
        .collect()
}

/// Downcast `&dyn Buffer` → `&VkBuffer`, CHECKED.
///
/// This used to be an `unsafe fn` that reinterpreted the trait object's data pointer
/// (`b as *const dyn Buffer as *const () as *const VkBuffer`) with no type check at all, its
/// "must only be called with buffers returned by `VulkanBackend::alloc`" contract enforced purely
/// by convention at ~30 call sites. The `Buffer` trait carries `as_any`, so the check is one
/// `TypeId` comparison — and there are now several other `Buffer` impls a `&dyn Buffer` can
/// legitimately be (`TpBuffer`, `EpBuffer`, `PipelineBuffer`, `infr-cpu`'s `CpuBuffer`,
/// `infr-metal`'s `MetalBuffer`). `infr multi` hosts several backends in ONE process and the MTP
/// draft path can mix them, so a mis-routed buffer is no longer a hypothetical: unchecked, it reads
/// a foreign struct's first fields as a `vk::Buffer` handle plus offsets and hands them to the
/// driver — undiagnosable memory corruption or a device loss, arbitrarily far from the routing bug.
/// Checked, it is an ordinary backend error naming the operation.
///
/// Hot path: this runs per dispatch, so the success path must stay a `TypeId` compare and nothing
/// else — the message is built in the failure branch only (`ok_or_else`), never formatted eagerly.
/// `&dyn Buffer` exposes no type name, so the error reports what it CAN see (the logical extent and
/// whether the buffer carries a device address) plus the impls it plausibly was.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
fn as_vk_buf(b: &dyn Buffer) -> Result<&VkBuffer> {
    b.as_any().downcast_ref::<VkBuffer>().ok_or_else(|| {
        be(format!(
            "vulkan: buffer was not allocated by this VulkanBackend ({} bytes, device_addr={}) — \
             it is some other `Buffer` impl (a TpBuffer/EpBuffer/PipelineBuffer wrapper, or another \
             backend's buffer entirely). Unwrap it to the underlying VkBuffer before handing it to \
             a Vulkan op.",
            b.len_bytes(),
            if b.device_addr().is_some() {
                "yes"
            } else {
                "no"
            },
        ))
    })
}

/// Bounds-check ONE side of a device transfer: `bytes` must fit inside a buffer's LOGICAL extent
/// ([`VkBuffer::size`] — what the caller asked for, and what [`Buffer::len_bytes`] reports).
///
/// `size`, NOT the underlying `vk::Buffer`'s extent, is the right bound. A resident-BDA sub-tensor
/// (`Backing::BdaSub`) shares one big arena `vk::Buffer` with its neighbours and lives at
/// `sub_offset` inside it, so the whole-object extent would happily "validate" a transfer that runs
/// straight over the next sub-tensor. Every transfer path already folds `sub_offset` into its copy
/// region and then moves exactly `bytes`, so `bytes <= size` is precisely the condition that keeps
/// the touched range `[sub_offset, sub_offset + bytes)` inside this tensor's own slice of the block.
///
/// `op`/`role` only shape the message (`upload`'s wording, which predates this helper, is the
/// template): "upload: 64 bytes into a 32-byte buffer".
fn check_extent(op: &str, role: &str, bytes: usize, size: usize) -> Result<()> {
    if bytes > size {
        return Err(be(format!(
            "{op}: {bytes} bytes {role} a {size}-byte buffer"
        )));
    }
    Ok(())
}

// ── descriptor range ceiling (process-global) ─────────────────────────────────

/// The SMALLEST `maxStorageBufferRange` any device opened in this process reported — the real
/// ceiling on one descriptor binding's reach, which used to be assumed at 4 GiB and checked only in
/// debug builds.
///
/// Process-global because its consumer is `Recorder::vkb`, the single choke point every descriptor
/// binding goes through, which is reached from ~360 expression positions that hold no backend
/// handle. Taking the MINIMUM keeps it conservative if a process ever opens two devices with
/// different limits (a multi-GPU run) — a bind that fits the smallest device's limit fits every
/// device's.
static MAX_STORAGE_BUFFER_RANGE: AtomicU32 = AtomicU32::new(u32::MAX);

/// See [`MAX_STORAGE_BUFFER_RANGE`]. `u32::MAX` before any device has been opened, i.e. the check
/// it feeds is inert until a real limit has been reported.
pub(crate) fn max_storage_buffer_range() -> u32 {
    MAX_STORAGE_BUFFER_RANGE.load(Ordering::Relaxed)
}

#[cfg(test)]
thread_local! {
    /// Per-test-thread stand-in for [`max_storage_buffer_range`] at buffer creation, so a test can
    /// reach [`check_bindable_size`] with buffers this machine can allocate without lowering the
    /// process-wide limit under the tests running beside it.
    static TEST_BIND_LIMIT: std::cell::Cell<Option<u64>> = const { std::cell::Cell::new(None) };
}

/// Activation and KV-cache buffers are bound `WHOLE_SIZE` (a KV cache as the store→read barrier's
/// inert descriptor), and a whole binding's effective range is the buffer's size, which must fit
/// `maxStorageBufferRange`. Refusing it here, where a `Result` exists, keeps the recorder's
/// infallible bind helpers sound; arena sub-tensors check their own range in `Recorder::vkb`.
/// Staging and readback buffers are not held to it: the large ones (the pager ring) are only ever
/// copy sources.
fn check_bindable_size(bytes: usize) -> Result<()> {
    let limit = max_storage_buffer_range() as u64;
    #[cfg(test)]
    let limit = TEST_BIND_LIMIT.with(|l| l.get()).unwrap_or(limit);
    let span = fill_span(bytes);
    if span > limit {
        return Err(be(format!(
            "a {span}-byte buffer exceeds this device's maxStorageBufferRange ({limit} bytes), the \
             most one descriptor binding may span"
        )));
    }
    Ok(())
}

/// Why [`VulkanBackend::pick_queue_family`] chose the family it did. Each outcome fixes the kind
/// of family that was taken, so [`QueueOutcome::reason`] cannot describe another one than the
/// family printed beside it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum QueueOutcome {
    /// A COMPUTE-only family that writes timestamps, as `auto` or `compute` asked.
    ComputeOnly,
    /// The setting is `graphics`, and the universal family was taken.
    GraphicsAsked,
    /// The setting is `graphics`, but the device has no universal family: a COMPUTE-only one was
    /// taken.
    NoUniversalFamily,
    /// `auto` or `compute`, but the device has no COMPUTE-only family: the universal one was
    /// taken.
    NoComputeFamily,
    /// `auto` or `compute`, but no COMPUTE-only family writes timestamps: the universal one was
    /// taken.
    NoTimestamps,
    /// `auto` or `compute`, no COMPUTE-only family writes timestamps and the device has no
    /// universal family either: a COMPUTE-only family without timestamps was taken.
    OnlyUntimed,
}

/// What reads timestamps from the submit queue, for the outcomes that turn on them.
const QUEUE_TIMESTAMP_READERS: &str =
    "the submit splitter, the work bound, the dropped-work check and the per-op profile";

impl QueueOutcome {
    /// Whether the family taken under this outcome is the universal one (GRAPHICS and COMPUTE)
    /// rather than a COMPUTE-only one.
    fn takes_universal(self) -> bool {
        match self {
            QueueOutcome::GraphicsAsked
            | QueueOutcome::NoComputeFamily
            | QueueOutcome::NoTimestamps => true,
            QueueOutcome::ComputeOnly
            | QueueOutcome::NoUniversalFamily
            | QueueOutcome::OnlyUntimed => false,
        }
    }

    /// The outcome in words, for the startup log and `infr tune show`: the kind of family taken
    /// ([`Self::takes_universal`]), then why.
    fn reason(self) -> String {
        let family = if self.takes_universal() {
            "the universal family"
        } else {
            "a compute-only family"
        };
        match self {
            QueueOutcome::ComputeOnly => format!("{family} that writes timestamps"),
            QueueOutcome::GraphicsAsked => format!("{family}, as set"),
            QueueOutcome::NoUniversalFamily => {
                format!("{family}: this device has no universal family to take as set")
            }
            QueueOutcome::NoComputeFamily => {
                format!("{family}: this device has no compute-only family")
            }
            QueueOutcome::NoTimestamps => format!(
                "{family}: no compute-only family writes timestamps (timestampValidBits 0), \
                 which {QUEUE_TIMESTAMP_READERS} need"
            ),
            QueueOutcome::OnlyUntimed => format!(
                "{family} that writes no timestamps (timestampValidBits 0), which \
                 {QUEUE_TIMESTAMP_READERS} need: no family of this device that can compute \
                 writes them"
            ),
        }
    }

    /// Whether the fallback is worth a warning under `setting`: always when timestamps were the
    /// reason, and for a missing COMPUTE-only family only when `compute` asked for one by name.
    /// `graphics` never warns, whichever family it ends on.
    fn warns(self, setting: tuning::QueueFamily) -> bool {
        match self {
            QueueOutcome::ComputeOnly
            | QueueOutcome::GraphicsAsked
            | QueueOutcome::NoUniversalFamily => false,
            QueueOutcome::NoTimestamps | QueueOutcome::OnlyUntimed => true,
            QueueOutcome::NoComputeFamily => setting == tuning::QueueFamily::Compute,
        }
    }
}

/// Device features the kernels rely on with no fallback: `shaderInt8` for the int8 arithmetic in
/// the quantized kernels, and `computeFullSubgroups` for the `REQUIRE_FULL_SUBGROUPS` flag every
/// subgroup-pinned pipeline is created with (`ops::try_make_compute_kernel`). A device without one
/// is refused here, naming the feature, rather than failing `create_device` or pipeline creation.
fn check_required_features(shader_int8: bool, compute_full_subgroups: bool) -> Result<()> {
    for (have, name) in [
        (shader_int8, "shaderInt8"),
        (compute_full_subgroups, "computeFullSubgroups"),
    ] {
        if !have {
            return Err(be(format!(
                "infr's Vulkan backend requires the {name} device feature, which this device does \
                 not report — falling back to another backend"
            )));
        }
    }
    Ok(())
}

// ── shared GPU state ──────────────────────────────────────────────────────────

/// Device memory snapshot from [`VulkanBackend::vram`]. `available` is live free bytes when
/// `live` is true (VK_EXT_memory_budget present), otherwise it equals `total` (best-effort).
///
/// WHICH HEAPS THIS COUNTS depends on the device class (see `vram_info`): device-local only on a
/// discrete card, ALL heaps on a unified-memory part where they are the same physical DDR.
#[derive(Clone, Copy, Debug)]
pub struct VramInfo {
    pub total: u64,
    pub available: u64,
    pub live: bool,
    /// True when this snapshot counted every heap because the device has unified memory (see
    /// [`Capabilities::unified_memory`]) — only affects how the guard words its error.
    pub uma: bool,
    /// The device's own `total` when `kernels.vulkan.vram_limit` (`INFR_VRAM_LIMIT`) capped this
    /// snapshot below it; `None` when nothing was capped. [`VramInfo::limit_note`] labels the
    /// figures where this crate prints them (the allocation guard's refusal, the `prof.vram`
    /// post-load line) and where `infr-llama` prints them (the `ctx clamp` warning and the "no
    /// usable KV cache fits" refusal); the startup log, `infr devices`, `infr tune show` and
    /// `infr serve`'s `/status` report the configured limit and the device's real total directly.
    pub limited_from: Option<u64>,
    /// The configured `kernels.vulkan.vram_limit` (`INFR_VRAM_LIMIT`) resolved to bytes against
    /// the device's real total whenever a limit is set, even if it is at or above that total and
    /// therefore did not cap `total`; `None` when no limit is configured.
    pub configured_limit: Option<u64>,
    /// Device memory this backend holds that nothing uses, which [`available`](Self::available)
    /// counts as room but the allocation guard counts as in use: the activation buffers held for
    /// reuse (`recycle.rs`, up to `kernels.vulkan.act_recycle_mb`) and, on a device that reports
    /// a live budget, the pool's empty device-local blocks (each memory type's last block, and
    /// those `memory.retain_mib` keeps). Both are still allocated; the guard gives them back only
    /// when an allocation needs them (held buffers come back to the device only with the blocks
    /// every buffer of which is free; empty blocks are destroyed whole). [`alloc_room`] therefore
    /// leaves it out — a plan that counted it as room plans memory the guard refuses — and the
    /// `INFR_KV_OVERFLOW` placement and the unified-memory spill give it back before they send a
    /// buffer off the device for want of it. Zero until the backend has allocated something.
    /// [`VulkanBackend::vram`] sets it; a snapshot built without one carries zero.
    ///
    /// [`alloc_room`]: Self::alloc_room
    /// [`VulkanBackend::vram`]: VulkanBackend::vram
    pub held: u64,
    /// The headroom below the true heap that the allocation guard and the KV-first placement
    /// share (`memory.guard_headroom_mib`), as this backend resolved it. The one value every
    /// headroom subtraction reads: [`alloc_room`](Self::alloc_room) and the guard's own budget.
    pub guard_headroom: u64,
    /// The device memory a live session commits after its KV cache (pipelines, descriptor pools,
    /// command buffers), as this backend resolved `memory.post_kv_reserve_mib`. The seam holds it
    /// back from the post-load re-clamp and every placement budget that follows the cache.
    pub post_kv_reserve: u64,
    /// The share of a weight or pager-arena commitment the pre-load fit adds for first-fit arena
    /// tails and the driver's own memory, in parts per ten thousand
    /// (`memory.weight_overhead_bp`), as this backend resolved it. Every fit and placement that
    /// prices a weight load reads it from here.
    pub weight_overhead_bp: u32,
}

impl Default for VramInfo {
    /// A zero snapshot carrying the generic reserves (`memory.guard_headroom_mib`,
    /// `memory.post_kv_reserve_mib` and `memory.weight_overhead_bp` at their defaults), for code
    /// that has no live reading of its own and for tests.
    fn default() -> Self {
        Self {
            total: 0,
            available: 0,
            live: false,
            uma: false,
            limited_from: None,
            configured_limit: None,
            held: 0,
            guard_headroom: GENERIC_RESERVE,
            post_kv_reserve: GENERIC_RESERVE,
            weight_overhead_bp: GENERIC_WEIGHT_OVERHEAD_BP,
        }
    }
}

impl VramInfo {
    /// The device's real total memory in bytes, before any `kernels.vulkan.vram_limit` cap.
    pub fn device_total(&self) -> u64 {
        self.limited_from.unwrap_or(self.total)
    }

    /// Bytes a new device-local allocation may still take before `VulkanBackend::check_vram_budget`
    /// REFUSES it: this snapshot's free figure minus the unused memory it reports as held
    /// ([`held`](Self::held)) and minus the headroom it carries
    /// ([`guard_headroom`](Self::guard_headroom), resolved from `memory.guard_headroom_mib`).
    ///
    /// **The ONE ceiling every sizing decision budgets against** — the context-fit math
    /// (`SeamModel::kv_fit_ctx`) and the placement sweeps (`vulkan_moe_binder`'s residency /
    /// streaming / MoE-expert budgets) all derive their budget from THIS function, so a planner
    /// cannot place bytes the allocator will refuse. Budgeting against the raw `available` plans
    /// past what can ever be handed out, which surfaces as an allocation failure mid-prefill — the
    /// worst possible place to find out.
    ///
    /// It is a method on the SNAPSHOT rather than on the backend so the seam's placement helpers
    /// are unit-testable without a GPU (they take a `VramInfo` and derive the ceiling themselves);
    /// [`VulkanBackend::alloc_room`] is the live-device spelling of the same thing.
    pub fn alloc_room(&self) -> u64 {
        self.available
            .saturating_sub(self.held)
            .saturating_sub(self.guard_headroom)
    }

    /// This snapshot as a device with `limit` bytes would report it: `total` becomes the limit and
    /// `available` the limit less what is already in use, so the bytes in use are unchanged and
    /// the free figure only ever drops. A limit at or above `total` leaves `total`, `available`
    /// and `limited_from` unchanged while still recording `configured_limit`; `None` returns the
    /// snapshot unchanged with `configured_limit: None`.
    fn capped(self, limit: Option<SizeSpec>) -> VramInfo {
        let Some(spec) = limit else {
            return VramInfo {
                configured_limit: None,
                ..self
            };
        };
        let configured = spec.resolve(self.total);
        if configured >= self.total {
            return VramInfo {
                configured_limit: Some(configured),
                ..self
            };
        }
        let used = self.total.saturating_sub(self.available);
        VramInfo {
            total: configured,
            available: configured.saturating_sub(used),
            limited_from: Some(self.total),
            configured_limit: Some(configured),
            ..self
        }
    }

    /// `" (limited from <device total> by INFR_VRAM_LIMIT)"` when this snapshot was capped, else
    /// empty: the label a message printing this snapshot's figures appends to them.
    pub fn limit_note(&self) -> String {
        match self.limited_from {
            Some(real) => format!(" (limited from {} by INFR_VRAM_LIMIT)", fmt_bytes(real)),
            None => String::new(),
        }
    }
}

/// Refuse a `kernels.vulkan.vram_limit` of zero bytes, from any layer (the environment layer
/// already refuses it with its own message): a limit of nothing is never meant, and it would turn
/// every allocation into a refusal rather than switching the limit off.
fn check_vram_limit(limit: Option<SizeSpec>) -> Result<()> {
    match limit {
        Some(SizeSpec::Bytes(0)) => Err(be(
            "kernels.vulkan.vram_limit is 0 bytes: a limit must leave the device some memory \
             (unset it to run without one)"
                .to_string(),
        )),
        _ => Ok(()),
    }
}

/// The bytes `limit` (`kernels.vulkan.vram_limit`, a percentage of `total`) leaves a device whose
/// guard counts `total` bytes: `None` when there is no limit or it is at or above `total`, where it
/// changes nothing. A limit never raises a figure.
fn vram_cap(limit: Option<SizeSpec>, total: u64) -> Option<u64> {
    let cap = limit?.resolve(total);
    (cap < total).then_some(cap)
}

/// Per-heap budget ceilings applied by [`vram_info`], set once when the backend is built.
#[derive(Clone, Debug)]
enum BudgetCeiling {
    /// Mesa ANV on unified memory ([`probe_budget_ceiling`]): the driver's reported budget grows
    /// with unwritten allocations, so the ceiling is applied BEFORE [`VramInfo::capped`] so
    /// `used = total - available` reflects this process's real usage.
    AnvTracked(Vec<u64>),
    /// Windows WDDM discrete GPU ([`wddm_discrete_budget_ceiling`]): the driver's `heapUsage` is
    /// honest, while `heapBudget` starts near 97% of physical VRAM when idle and can contract
    /// under heavy allocation. [`VramInfo::capped`] runs on the raw driver reading (so a small
    /// `vram_limit` does not mistake the WDDM headroom for already-used VRAM), and `available` is
    /// then clamped to the ceiling, `memory.wddm_budget_pct` of each device-local heap.
    WddmPhysical(Vec<u64>),
}

impl BudgetCeiling {
    fn ceilings(&self) -> &[u64] {
        match self {
            Self::AnvTracked(v) | Self::WddmPhysical(v) => v,
        }
    }
}

struct VulkanShared {
    // NOTE: field declaration order matters for drop.
    // Rust drops struct fields in *declaration order*.  We keep `pool`
    // in a `ManuallyDrop` so we can drop it explicitly before calling
    // `destroy_device` in the `Drop` impl.
    /// The process's shared instance ([`SharedVk`]), which outlives every backend: `Drop` destroys
    /// only the device.
    instance: &'static ash::Instance,
    physical_device: vk::PhysicalDevice,
    device: ash::Device,
    queue: vk::Queue,
    queue_family_index: u32,
    /// The command pool every recorder and one-shot submission allocates from. Every use copies
    /// the handle out and drops the guard in the same statement, so this lock serialises nothing:
    /// Vulkan's external synchronisation of the pool (allocate, record, free) rests on callers not
    /// driving one backend from two threads at once — under `infr serve` that is the per-step GPU
    /// baton (`StepGate`).
    cmd_pool: Mutex<vk::CommandPool>,
    /// The heap of device memory (see `pool`), the only way to reach it, which tells the VRAM guard
    /// whether a pooled buffer opens a block or lands in one already open. Must be dropped before
    /// the device is destroyed.
    pool: ManuallyDrop<pool::Pool>,
    caps: Capabilities,
    /// VK_EXT_memory_budget enabled → `vram()` can report live free bytes (else total only).
    has_mem_budget: bool,
    /// The per-heap ceilings every budget reading is held at ([`heap_free`]), set when the backend
    /// is built ([`probe_budget_ceiling`] or [`wddm_discrete_budget_ceiling`]): `None` where the
    /// driver's free figure drops reliably with this process's allocations, which is the reading
    /// used as it is; else each heap's capped budget. Covers Mesa ANV on a unified-memory iGPU
    /// (whose budget grows with unwritten allocations until pages are touched) and Windows WDDM
    /// discrete cards (whose `heapBudget` starts near 97% of physical VRAM when idle and can
    /// contract under heavy allocation; capped at `memory.wddm_budget_pct`). Unset during
    /// construction, where the readings are used as they are.
    budget_ceiling: OnceLock<Option<BudgetCeiling>>,
    /// `kernels.vulkan.vram_limit`, copied off the backend's `Config` at construction: the cap
    /// [`vram_info`] puts on every snapshot (see [`VramInfo::capped`]).
    vram_limit: Option<SizeSpec>,
    /// `maxMemoryAllocationSize` — the largest single `vkAllocateMemory` this device accepts
    /// (`VkPhysicalDeviceMaintenance3Properties`, ~4 GiB on RADV). The weight arena
    /// (`reserve_weights`) splits its up-front reservation into blocks no larger than this, since a
    /// single alloc of a whole multi-GiB model is impossible. Falls back to a conservative 1 GiB
    /// (the Vulkan-guaranteed floor) if the device reports 0.
    max_mem_alloc_size: u64,
    /// [`Backend::kv_alloc_cost`], with whether any of it was measured: probed when the backend is
    /// built ([`probe_kv_alloc_cost`]), which needs the rest of this struct to exist first.
    kv_alloc_cost: OnceLock<(KvAllocCost, bool)>,
    /// `maxMemoryAllocationCount`: how many `VkDeviceMemory` objects may exist at once. Every KV
    /// cache buffer is one, so a KV allocation that would pass it is refused by name
    /// ([`admit_memory_allocation`]) instead of failing inside the driver.
    max_memory_allocations: u64,
    /// Live `VkDeviceMemory` objects this backend allocated itself rather than through the pool:
    /// every [`Backing::External`] (a P2P export or import, `p2p.rs`, and `uma_probe.rs`'s
    /// host-pointer import), each counted where it is made and balanced in `VkBuffer::drop`. The
    /// backend's mapped placements (`alloc_vram_mapped`) are heap blocks, so they are not here.
    raw_memory_allocations: AtomicU64,
    /// `maxPushConstantsSize` and the compute workgroup limits — every kernel's push block and
    /// `LocalSize` are checked against THESE rather than against the floors Vulkan merely
    /// guarantees (see `ops::try_make_compute_kernel`, which refuses an oversize kernel by name
    /// instead of building a pipeline the spec forbids).
    kernel_limits: crate::caps::KernelLimits,
    /// Declare round-to-nearest-even for 16-bit floats on every kernel that has an f16 type (see
    /// [`spirv::with_rte_f16`]). Set once, during construction and before any such kernel is built,
    /// and only where the driver was OBSERVED to round an f32→f16 conversion some other way — see
    /// [`VulkanBackend::arm_f16_rounding`].
    rte_f16: AtomicBool,
    /// The wave64 path ([`crate::caps::SubgroupMode::Wave64`]): a wave64-only device (GCN), or one
    /// forced onto it by `kernels.vulkan.force_wave64`. Every pipeline pins subgroup 64 and sets
    /// `shaders/wave64.glsl`'s `W64`, which gives the wave32 kernels 32-lane virtual subgroups.
    wave64: bool,
    /// No matrix units and no fast int8 dot: seeds the submit splitter even on a discrete GPU.
    slow_device: bool,
    /// Set once the int8 coopmat accumulator-layout known-answer probe has run on this device:
    /// `Some(layout)` = this driver lays the fragment out in a layout an int8 coopmat GEMM build
    /// reads, `None` = the probe refused. UNSET when the probe was never run, which is every run
    /// that could not dispatch an int8 coopmat GEMM, so the probe's init cost is only paid by a
    /// run that could use one. Read through [`VulkanBackend::i8cm_layout`], where unset means "not
    /// usable".
    i8cm_layout: OnceLock<Option<crate::caps::I8cmLayout>>,
    /// `VK_KHR_push_descriptor` loader, when the device supports it — every dispatch's
    /// descriptor binding then records via `cmd_push_descriptor_set` (recorder.rs
    /// `bind_descriptors`) instead of a pooled `alloc_set` + `update_descriptor_sets` +
    /// `cmd_bind_descriptor_sets` per op. `None` falls back to the pooled path.
    push_descriptor: Option<ash::khr::push_descriptor::Device>,
    /// `VK_KHR_external_memory_fd` loader (`vkGetMemoryFdKHR` / `vkGetMemoryFdPropertiesKHR`), when
    /// the device enabled it. `Some` is the gate for the host-less cross-device P2P transport (a
    /// buffer's memory exported as an fd on one backend and imported on another — see `p2p.rs`).
    /// `None` on any device/driver without the extension, in which case no P2P path is offered and
    /// the default single-device behaviour is unchanged.
    external_memory_fd: Option<ash::khr::external_memory_fd::Device>,
    /// True when this device enabled `VK_EXT_external_memory_dma_buf`, so the P2P export/import may
    /// use the dma-buf handle type (the cross-GPU-portable one on Linux) in addition to opaque-fd.
    has_dma_buf: bool,
    /// True when this device enabled `VK_EXT_external_memory_host`, which only a test build asks
    /// for (the host-pointer import `uma_probe.rs` measures).
    #[cfg(test)]
    external_memory_host: bool,
    /// The device's `VkPhysicalDeviceDriverProperties::driverID`, `None` when the device does not
    /// report one. A P2P import is refused unless both devices report the same driver
    /// (`p2p::import_same_driver`).
    driver_id: Option<vk::DriverId>,
    /// `VK_KHR_external_semaphore_fd` loader — exports/imports a semaphore fd so a tensor-parallel
    /// all-reduce can order a peer's read after this device's GPU-side signal with no host round-trip
    /// (`AllReduceMode::P2pSemaphore`). `None` = the all-reduce uses the host fence (`queue_wait_idle`)
    /// instead. `Some` whenever the device enabled the extension, in which case the semaphore-ordered
    /// all-reduce path is LIVE (see `external_semaphore_supported`); a device that can't import a
    /// cross-device semaphore falls back to the host fence.
    external_semaphore_fd: Option<ash::khr::external_semaphore_fd::Device>,
    /// Generic cache of compute kernels by name (see `ops.rs`).
    kernels: Mutex<HashMap<&'static str, crate::ops::ComputeKernel>>,
    /// `DISPATCH_BASE` twins of kernels whose dispatches the work bound cut into ranges, by
    /// kernel name (see `VulkanBackend::dispatch_base_pipeline`).
    base_pipelines: Mutex<HashMap<&'static str, vk::Pipeline>>,
    /// The work bound on one dispatch and one submit (`crate::work`).
    work: crate::work::WorkModel,
    /// Device pipeline cache, seeded from disk at init and persisted back (see `pcache.rs`) so
    /// pipeline creation after the first-ever launch reuses cached driver binaries. Null when
    /// creation failed (caching is then simply off — Vulkan accepts a null cache everywhere).
    pipeline_cache: vk::PipelineCache,
    /// Disk persistence for `pipeline_cache`; `None` = INFR_NO_PIPELINE_CACHE or no cache dir.
    pcache: Option<crate::pcache::PcachePersist>,
    /// Active weight-load progress bar (see [`VulkanBackend::weight_progress`]). Every
    /// `BufferUsage::Weights` allocation advances it, so no model loader can forget to tick it.
    weight_pb: Mutex<Option<indicatif::ProgressBar>>,
    /// Cumulative device-local bytes THIS backend has committed (pooled/dedicated allocations +
    /// weight-arena blocks). The VRAM budget guard's fallback accounting when
    /// VK_EXT_memory_budget is absent — the live per-heap budget is preferred when present
    /// (it also sees other processes' VRAM).
    device_used: AtomicU64,
    /// Concurrently-live [`BufferUsage::Activations`] bytes, and the high-water mark that figure
    /// has reached since this backend was built ([`VulkanBackend::activation_peak`]).
    ///
    /// The seam's activation reserve is a PREDICTION of `act_peak`, and nothing else in the tree
    /// observes the predicted quantity — so a reserve could be wrong by a factor and only show up
    /// as a mid-prefill allocation failure on some unrelated model. These two counters are what
    /// make the prediction checkable: the runner compares them against what it reserved when a
    /// generation ends. Charged in `make_alloc` (the single funnel every `Activations` allocation
    /// takes) and released in `VkBuffer::drop` via its `act_bytes`.
    act_live: AtomicU64,
    act_peak: AtomicU64,
    /// Dropped `Activations` buffers kept allocated for the next forward to take back
    /// (`recycle.rs`), sized by `kernels.vulkan.act_recycle_mb`. A held buffer is not live
    /// (`act_live` does not count it) and is still allocated, so `device_used` and the pool's
    /// blocks do. Never locked while the pool's lock is held.
    act_recycler: Mutex<recycle::Recycler<recycle::HeldBuf>>,
    /// What `act_recycler` holds, in bytes of allocation: read without its lock.
    act_held: AtomicU64,
    /// The `prof.vram` checkpoints' state ([`vram_checkpoint`]).
    vram_checkpoints: VramCheckpoints,
    /// Record-once decode recordings made since this backend was built
    /// ([`VulkanBackend::decode_recordings`]).
    decode_recordings: AtomicU64,
    /// What each dispatch computed in, once a caller asks for it
    /// ([`VulkanBackend::record_precision`]).
    precision: precision::PrecisionLog,
    /// Countdown to a forced dense placement-epoch move
    /// ([`VulkanBackend::force_dense_epoch_move_after`]); `0` = none pending.
    dense_epoch_move_in: AtomicU64,
    /// What the int8 coopmat K-quant prefill GEMM has recorded ([`VulkanBackend::i8cm_kq_counts`]).
    i8cm_kq_counts: [AtomicU64; 3],
    /// What the multi-row GEMVs and the dp4a K-quant GEMM have recorded
    /// ([`VulkanBackend::linear_tier_counts`]).
    linear_tier_counts: [AtomicU64; 3],
    /// `adapter::execute_static` calls ([`VulkanBackend::static_executes`]).
    static_executes: AtomicU64,
    /// Arena barriers recorded around pager staging copies ([`VulkanBackend::arena_barriers`]).
    arena_barriers: AtomicU64,
    /// SUBMIT SPLITTER: the most dispatches `execute_static` will record into one command buffer
    /// before submitting it and opening the next (`0` = unlimited, never split).
    ///
    /// The GPU hang watchdog is armed per SUBMIT, so a forward pass recorded as one command buffer
    /// is one indivisible watchdog job. On a 2-CU integrated part that job is ~2.05 s of real GPU
    /// work and the device kills it at ~2.06 s — a margin so thin it was a coin flip, which is the
    /// `ring gfx_0.0.0 timeout` -> `VK_ERROR_DEVICE_LOST` this exists to prevent. Splitting the
    /// SAME work across N command buffers divides the per-job duration by N without removing any
    /// work: the segments still run back-to-back on the queue (`finish_nowait`, no host sync), the
    /// watchdog just gets N short jobs to watch instead of one long one.
    ///
    /// Seeded from `infr_core::initial_submit_dispatch_cap` (a cap for integrated and slow
    /// discrete devices, unlimited on every other discrete one — a dGPU forward is tens of ms and
    /// must not pay for barriers it does not need; the slow-discrete seed protects prefill only,
    /// see `split_prefill_only` and `decode_submit_cap`) and then RE-TUNED from measurement after
    /// every forward (`infr_core::submit_cap_from_measurement`), so the bound tracks whatever the
    /// device actually is rather than a table of magic numbers.
    submit_dispatch_cap: AtomicUsize,
    /// Cap is only a `slow_device` seed: decode ignores it until a measured forward tightens it.
    split_prefill_only: AtomicBool,
    /// `device.submit_dispatches = 0` (`INFR_SUBMIT_DISPATCHES=0`) was configured: the splitter
    /// is OFF for the life of the backend, and `observe_forward` never arms it. The variable's
    /// documented meaning ("0 = never split — the kill switch if this ever misjudges a device");
    /// before this flag a configured 0 only seeded the cap and the first slow forward re-armed it.
    submit_split_disabled: bool,
    /// Nanoseconds per timestamp tick for the per-SEGMENT GPU timing every non-persistent
    /// [`Recorder`] writes (a timestamp before its first command and after its last), or `None`
    /// when the compute queue family reports no timestamp bits. See [`ForwardClock`].
    segment_ts_period: Option<f32>,
    /// The queue family's `timestampValidBits`: a timestamp counts modulo two to this power, so
    /// an interval is the difference of two stamps under that mask (`work::ticks_between`).
    segment_ts_bits: u32,
    /// `hostQueryReset` is enabled: query pools are reset from the host at creation, so a
    /// timestamp whose command buffer never ran reads as unavailable rather than undefined.
    host_query_reset: bool,
    /// Sum of every completed segment's GPU interval (ns), added by `Recorder::finish` and
    /// `PendingSegment::wait`. [`ForwardClock`] diffs it around a forward.
    segment_gpu_ns: AtomicU64,
    /// Completed segments that carried no GPU interval (no timestamp support). A forward with any
    /// such segment is judged by its wall time instead — see [`ForwardClock::observe`].
    untimed_segments: AtomicU64,
    /// Segments a forward closed and submitted before its recording ended, by cause — see
    /// [`SegmentCuts`].
    segment_cuts: [AtomicU64; SegmentCut::COUNT],
    /// Dispatches the work bound recorded as several ranges ([`VulkanBackend::work_splits`]).
    work_splits: AtomicU64,
    /// The ranges those dispatches were recorded as ([`VulkanBackend::work_split_ranges`]).
    work_split_ranges: AtomicU64,
    /// The dispatch count of the last forward fed to `VulkanBackend::observe_forward`.
    last_forward_dispatches: AtomicU64,
    /// Estimated GPU time of every dispatch the work bound has counted, ns: what a forward's
    /// report sets beside its measured GPU time ([`ForwardClock`]).
    work_estimated_ns: AtomicU64,
    /// The per-device kernel parameters, resolved once at creation (`tuning::resolve`). Every
    /// kernel choice reads its field here; nothing looks a parameter up by name.
    tuning: tuning::Tuning,
    /// Where each of [`Self::tuning`]'s values came from, for `infr tune show`.
    tuning_report: tuning::TuningReport,
    /// The directory the last-level cache figure is kept in (`crate::llc`): the infr cache
    /// directory, `None` when `kernels.vulkan.pipeline_cache_disk` is off or there is none.
    llc_store: Option<std::path::PathBuf>,
    /// `device.llc_bytes` as settled on first read ([`VulkanBackend::llc`]): a setting or row, a
    /// kept measurement, or a sweep run then. Unset until something reads it, so an open costs
    /// nothing for a figure no decision reads yet.
    llc: OnceLock<llc::LlcFigure>,
    /// UNIFIED-MEMORY parts only (`None` on every discrete GPU): the host-visible memory type on
    /// the non-device-local heap that `GpuOnly` allocations SPILL into once the device-local heap
    /// is full. See [`probe_uma_overflow_type`] for why counting that heap in the budget is not
    /// enough on its own — the bytes have to be able to land there too.
    uma_overflow_type: Option<u32>,
    /// The host-visible memory type on a NON-device-local heap, probed on EVERY device (unlike
    /// `uma_overflow_type`, which is UMA-only). On a discrete card this heap is system RAM across
    /// PCIe. `None` if the device exposes no such type. Used ONLY by the opt-in
    /// `INFR_KV_OVERFLOW` path to place the KV cache in system RAM (read by attention over PCIe
    /// via its device address — the KV read seam is 100% `bufferDeviceAddress`, so the bytes may
    /// live off-device with no shader change). See [`Self::alloc_kv_host`].
    host_overflow_type: Option<u32>,
    /// VRAM-first KV-overflow placement tally (`INFR_KV_OVERFLOW`): how many `BufferUsage::KvCache`
    /// buffers landed in device-local VRAM vs spilled to system RAM, and their byte totals. Purely
    /// for the one-shot placement banner (`kv_overflow_report`) so the user sees the resident/spilled
    /// split; the actual budgeting is `device_used` alone. All 0 when the flag is off. The
    /// bookkeeping (and the cumulative-cap gate) is the shared [`SpillTally`].
    kv_spill: SpillTally,
    /// The device memory `INFR_KV_OVERFLOW`'s VRAM-first placement leaves free below the guard's
    /// budget: a KV buffer goes to device memory only when at least this much is left after it
    /// ([`kv_stays_in_vram`]). Set by the runner before it allocates a session's cache
    /// (`Backend::set_kv_spill_reserve`); `0` until then.
    kv_spill_reserve: AtomicU64,
    /// Reused staging ring for weight uploads (see [`StagingRing`]). Built lazily on
    /// the first staged weight upload of a load and torn down with the weight scope.
    staging_ring: Mutex<Option<StagingRing>>,
    /// Where the weight-load staging ring lives on this device, resolved on first use
    /// ([`VulkanBackend::weight_ring_placement`]) so the price a fit reads and the ring the load
    /// allocates are one answer even if the driver's budget reading moves between them.
    ring_placement: OnceLock<RingPlacement>,
    /// The bound on every host wait for GPU work, and the poisoned state a failed wait leaves
    /// (see `gpu_wait`).
    gpu_wait: gpu_wait::GpuWait,
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl VulkanShared {
    /// Wait for every in-flight staging copy and tear the ring down. Called when the weight-load
    /// scope ends, so all weights are fully resident before any forward is recorded — this is the
    /// synchronization point that replaced the old per-tensor `queue_wait_idle`.
    fn drain_staging_ring(&self) {
        let Some(mut ring) = self
            .staging_ring
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take()
        else {
            return;
        };
        // A poisoned device may still have work in flight; leak the ring rather than freeing its
        // Vulkan objects or sleeping in `wait_for_reclaim`.
        if self.poisoned() {
            std::mem::forget(ring);
            return;
        }
        let pending: Vec<vk::Fence> = (0..RING_SLOTS)
            .filter(|&i| ring.busy[i])
            .map(|i| ring.fences[i])
            .collect();
        // A failed wait poisons the backend, which the next call reports; the copies may still
        // be running, so the ring is leaked rather than freed under them.
        let drained = pending.is_empty()
            || self
                .wait_fences(&pending, &|| {
                    format!("{} weight-upload staging copies", pending.len())
                })
                .is_ok();
        if self.poisoned() || !drained {
            std::mem::forget(ring);
            return;
        }
        // Bytes of the staging ring that sit on heaps `vram_info` counts (every heap on unified
        // memory, device-local heaps on a discrete card). Sample the uncapped driver availability
        // BEFORE freeing `ring.bufs` so we can wait for drivers whose kernel BO reclaim runs
        // asynchronously after `vkFreeMemory` (e.g. `i915` on Intel UMA).
        let uma = self.caps.unified_memory;
        let counted_ring_bytes: u64 = if self.has_mem_budget {
            ring.bufs
                .iter()
                .filter(|b| {
                    uma || match &b.backing {
                        Backing::Pooled(a, _) => self
                            .pool
                            .memory_flags(a)
                            .contains(vk::MemoryPropertyFlags::DEVICE_LOCAL),
                        Backing::Vram { spilled, .. } => !spilled,
                        Backing::BdaSub(_) | Backing::External { .. } => false,
                    }
                })
                .map(|b| b.mem_size)
                .sum()
        } else {
            0
        };
        let before = (counted_ring_bytes > 0).then(|| uncapped_vram_avail(self));
        unsafe {
            let pool = *self
                .cmd_pool
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            self.device.free_command_buffers(pool, &ring.cmds);
            for f in ring.fences.drain(..) {
                self.device.destroy_fence(f, None);
            }
        }
        // Drop `ring` explicitly before waiting so `ring.bufs` run `vkFreeMemory`.
        drop(ring);
        if let Some(before) = before {
            wait_for_reclaim(
                before,
                counted_ring_bytes,
                || uncapped_vram_avail(self),
                std::thread::sleep,
            );
        }
    }

    /// Wait for every staging-ring copy still in flight, keeping the ring for the rest of the load.
    /// Every recorder calls this before it records ([`recorder::Recorder`]'s constructor), so no
    /// compute recorded inside a weight-load scope can be submitted while a copy into a weight it
    /// may read is outstanding: each copy's trailing barrier orders it before later work on the
    /// queue, and this wait makes it complete, not just queued ahead, before the recording starts.
    /// A lock and a check when no load is running.
    fn settle_staging_ring(&self) -> Result<()> {
        let mut guard = self.staging_ring.lock().unwrap();
        let Some(ring) = guard.as_mut() else {
            return Ok(());
        };
        let pending: Vec<vk::Fence> = (0..RING_SLOTS)
            .filter(|&i| ring.busy[i])
            .map(|i| ring.fences[i])
            .collect();
        if pending.is_empty() {
            return Ok(());
        }
        self.wait_fences(&pending, &|| {
            format!(
                "{} weight-upload staging copies before a recording",
                pending.len()
            )
        })?;
        ring.busy.fill(false);
        Ok(())
    }

    /// Whether a staging-ring copy is still unwaited ([`Self::settle_staging_ring`]).
    #[cfg(test)]
    fn staging_ring_busy(&self) -> bool {
        self.staging_ring
            .lock()
            .unwrap()
            .as_ref()
            .is_some_and(|r| r.busy.iter().any(|&b| b))
    }
}

// ash Instances/Devices/handles are Send+Sync per the Vulkan spec when
// accessed through our Mutexes.
unsafe impl Send for VulkanShared {}
unsafe impl Sync for VulkanShared {}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl VulkanShared {
    /// Live `VkDeviceMemory` objects: every block the pool's heap holds (shared, personal and
    /// dedicated, the backend's mapped placements from `alloc_vram_mapped` among them) plus those
    /// this backend allocated itself, which are a P2P export or import (`p2p.rs`,
    /// `Backing::External`) and the UMA probe's imported host memory. Takes the
    /// pool's lock to sum the adapter's per-type counters, so it is for `prof.vram`, tests and the
    /// KV allocation-count check (`admit_memory_allocation`, once per KV buffer), not for every
    /// allocation. [`VulkanBackend::device_memory_allocations`] is this count.
    pub(crate) fn memory_objects(&self) -> u64 {
        self.pool.blocks() + self.raw_memory_allocations.load(Ordering::Relaxed)
    }

    /// What `prof.vram` reads around a forward: [`VulkanShared::memory_objects`] and the blocks
    /// the pool has opened so far ([`pool::Pool::opens`]).
    fn memory_counts(&self) -> MemoryCounts {
        MemoryCounts {
            objects: self.memory_objects(),
            opens: self.pool.opens(),
        }
    }

    /// Debounced disk save of the pipeline cache — call after a NEW pipeline lands so long-lived
    /// processes (serve) persist without waiting for a clean Drop.
    pub(crate) fn persist_pipeline_cache(&self) {
        if let Some(pc) = &self.pcache {
            pc.maybe_save(&self.device, self.pipeline_cache);
        }
    }

    /// Free an allocation of a buffer in `location`, and balance what `make_buf_ex` charged for
    /// it: the budget guard's fallback tally.
    fn free_pooled(&self, alloc: Allocation, location: Location) {
        if location == Location::GpuOnly {
            self.device_used.fetch_sub(alloc.size(), Ordering::Relaxed);
        }
        self.pool.free(alloc);
    }

    /// [`Backend::kv_alloc_cost`] and whether any of it was measured, probing if it has not been
    /// yet ([`probe_kv_alloc_cost`]; the backend's construction does it first).
    fn kv_alloc_cost(&self) -> (KvAllocCost, bool) {
        *self.kv_alloc_cost.get_or_init(|| probe_kv_alloc_cost(self))
    }
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl Drop for VulkanShared {
    fn drop(&mut self) {
        // Also the pipeline cache's TRIPWIRE verdict (see `pcache.rs`): a lost device, or work
        // that never completed, poisons the backend (`gpu_wait`), and that is sticky — so this
        // one bounded drain doubles as "did this run hang the GPU?", with no flag to thread
        // through every submit site.
        let hung = self
            .wait_queue_idle(&|| "the device's outstanding work at teardown".to_string())
            .is_err();
        if hung {
            // Something the GPU may still be running references the device's objects, and
            // destroying an object in use is undefined behaviour unless the device is lost. Only
            // the pipeline-cache verdict runs (it touches no device object when it discards);
            // the device, its allocator and everything else are leaked to the process exit.
            if let Some(pc) = &self.pcache {
                pc.finish(&self.device, self.pipeline_cache, true);
            }
            return;
        }
        // The held activation buffers go back to the allocator while the device and the allocator
        // are both still alive.
        self.drain_recycled();
        unsafe {
            self.gpu_wait.destroy(&self.device);
            {
                let map = self
                    .base_pipelines
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                for p in map.values() {
                    self.device.destroy_pipeline(*p, None);
                }
            }
            {
                let map = self
                    .kernels
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                for k in map.values() {
                    crate::ops::destroy_compute_kernel(&self.device, k);
                }
            }
            // Persist the pipeline cache (final save — the debounced mid-run saves may have
            // missed the tail) and destroy it. On a LOST device this discards the file instead of
            // saving it, and either way it disarms this process's tripwire marker.
            if let Some(pc) = &self.pcache {
                pc.finish(&self.device, self.pipeline_cache, false);
            }
            self.device
                .destroy_pipeline_cache(self.pipeline_cache, None);
            // Destroy command pool.
            let pool = *self
                .cmd_pool
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            self.device.destroy_command_pool(pool, None);
            // Drop the allocator *before* destroying the device.
            ManuallyDrop::drop(&mut self.pool);
            // The device is the last object this backend owns. The instance is the process's
            // (`SharedVk`) and stays: it is never destroyed, so it outlives this device.
            self.device.destroy_device(None);
        }
    }
}

// ── VkBuffer ──────────────────────────────────────────────────────────────────

/// What a dedicated mapped allocation ([`VulkanBackend::alloc_vram_mapped`]) is for, which decides
/// whether it counts against the device-local tally and what the `prof.vram` breakdown calls it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MappedUse {
    /// Counted like any other device allocation: charged to `device_used`, and admitted by the
    /// guard where the caller asks for it.
    Device,
    /// The unified-memory overflow spill or a `kv.overflow` host KV buffer: off the device-local
    /// heap, not charged.
    Spill,
    /// An upload staging slot the backend placed in system memory itself, not charged.
    HostStaging,
}

/// How a `VkBuffer`'s device memory is owned.
enum Backing {
    /// A pool allocation (a shared range, a personal block or a dedicated one), freed back to the
    /// pool on drop (transient buffers, host-visible staging/readback), and where it is in host
    /// memory when its type is [`host_mappable`]. The pointer is read once, at allocation, from the
    /// pool's mapping of the allocation's whole block. A block is unmapped only when it is
    /// destroyed, which happens only after its last allocation is freed, and this buffer owns its
    /// allocation until `drop` frees it (or a recycler holds it with this pointer), so the pointer
    /// is valid exactly as long as the buffer, and nothing needs the pool's lock to read it.
    Pooled(ManuallyDrop<Allocation>, Option<*mut u8>),
    /// A dedicated block of the pool's heap in a memory type the backend chose itself
    /// ([`VulkanBackend::alloc_vram_mapped`], [`MappedUse`]), persistently mapped: the
    /// unified-memory overflow spill (`spilled: true`, see `probe_uma_overflow_type`), a host KV
    /// buffer, or an upload staging slot in system memory. `upload` memcpys straight through
    /// `ptr`, the heap's mapping of the block, which is unmapped only when the block is destroyed:
    /// when `drop` frees the allocation back to the pool, so the pointer is valid exactly as long
    /// as the buffer.
    Vram {
        alloc: ManuallyDrop<Allocation>,
        ptr: *mut u8,
        /// True when this is a UNIFIED-MEMORY SPILL (see `probe_uma_overflow_type`): the memory came
        /// from the non-device-local overflow heap, so it is NOT charged to `device_used` (the
        /// budget guard's device-local tally) — leaving the spill decision to ask "is the
        /// DEVICE-LOCAL heap full?" without the answer being polluted by the bytes it already
        /// spilled elsewhere. A `false` (device-local mapped) buffer is charged to `device_used`
        /// like any other GpuOnly allocation.
        spilled: bool,
    },
    /// A logical BYTE RANGE of a [`BdaWeightArena`] block's single big `vk::Buffer` (resident weight
    /// sub-tensors — see [`VulkanBackend::bda_weight_alloc`]). Unlike every other
    /// variant, `VkBuffer::buffer` here is NOT this handle's own object: it is the block's buffer,
    /// shared byte-for-byte with every other sub-tensor carved from the same block, and with the
    /// block's own keepalive copy. The `Arc` is what keeps the block (and therefore its memory and
    /// buffer handle) alive for as long as any sub-tensor referencing it is alive; dropping this
    /// variant frees NOTHING — no `destroy_buffer`, no memory free — that happens exactly once, when
    /// the last `Arc<BdaBlockHandle>` clone (the arena's own, or the last live sub-tensor's) drops
    /// and `BdaBlockHandle::buf`'s ordinary `VkBuffer::drop` runs.
    ///
    /// Descriptor binds of a sub-tensor (`recorder::Recorder::vkb`) are legal as long as they carry
    /// this tensor's own `(sub_offset, range)`, never `(0, WHOLE_SIZE)` — the latter describes the
    /// whole shared block, not the tensor. A big matmul weight is instead read through its 64-bit
    /// `device_addr()` by a `-DSTREAMED` shader twin, required once the range would exceed
    /// `maxStorageBufferRange`/4 GiB and preferred for the big matmul families regardless.
    BdaSub(Arc<BdaBlockHandle>),
    /// A DEDICATED `VkDeviceMemory` allocated with an EXTERNAL handle type (dma-buf / opaque-fd) —
    /// the cross-device P2P path (see `p2p.rs`). Two flavours share this variant. On the EXPORT
    /// side (device A) the memory is allocated with `VkExportMemoryAllocateInfo` and its fd handed
    /// out by `vkGetMemoryFdKHR`; this buffer keeps the underlying pages alive for device B. On the
    /// IMPORT side (device B) the memory is allocated with `VkImportMemoryFdInfoKHR`, ALIASING
    /// device A's physical bytes — reads/writes here go straight to A's memory over PCIe, no host
    /// copy.
    ///
    /// Never host-mapped (`mapped_ptr` = `None`, so `upload`/`download` use the staging path).
    /// Freed with a plain `vkFreeMemory` on drop (no unmap). Deliberately OUTSIDE the VRAM budget
    /// accounting: this is a gated probe/transport capability, not wired into any model path, and
    /// the import side aliases memory already owned by the exporting backend.
    ///
    /// It is still a live `VkDeviceMemory`, so it counts in `raw_memory_allocations` from the moment
    /// it is made to its drop.
    External { memory: vk::DeviceMemory },
}

struct VkBuffer {
    shared: Arc<VulkanShared>,
    buffer: vk::Buffer,
    backing: Backing,
    /// Logical buffer size (what the caller asked for and what `upload`/`fill_buf` touch).
    size: usize,
    /// Device-memory bytes actually committed for this buffer (`requirements.size`, i.e. `size`
    /// rounded up for alignment). Charged to / released from the VRAM budget guard's accounting
    /// by [`Backing::Vram`], whose dedicated block is exactly this size.
    mem_size: u64,
    location: Location,
    /// Byte offset of this tensor's logical range within `buffer` — `0` for every buffer except a
    /// resident-BDA weight sub-tensor (`Backing::BdaSub`, see [`BdaWeightArena`]), where several
    /// `VkBuffer` handles share ONE big `vk::Buffer` (the arena block) and this field is what tells
    /// them apart. Every upload/download/fill site that touches `buffer` at a byte offset must add
    /// this in, and [`Buffer::device_addr`] is `block_base_addr + sub_offset`.
    sub_offset: usize,
    /// `vkGetBufferDeviceAddress(buffer)` for a buffer that owns ITS OWN `SHADER_DEVICE_ADDRESS`
    /// buffer object (unlike `Backing::BdaSub`, which shares an arena block's handle and derives
    /// its address from the block's `base_addr + sub_offset` instead). Populated by `make_buf_ex`/
    /// `alloc_vram_mapped` whenever they were asked for a device address — today that's the
    /// resident-BDA/paged-MoE arena blocks themselves (`Backing::Pooled`/`Backing::Vram`) and
    /// `BufferUsage::KvCache` allocations (see [`Buffer::device_addr`]). `None` for every buffer
    /// that never requested one.
    own_addr: Option<u64>,
    /// This buffer's charge against [`VulkanShared::act_live`] — its logical size when it was
    /// allocated as [`BufferUsage::Activations`], and `0` for every other usage (weights, KV,
    /// staging, readback), which the activation high-water mark deliberately does not count.
    /// Set by `make_alloc`, released by this buffer's `Drop`.
    act_bytes: u64,
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl VkBuffer {
    /// This buffer as the precision log keys it: its handle and the offset a dispatch binds it at
    /// (`Recorder::vkb`'s: the sub-tensor's offset for a resident-BDA weight, else 0).
    pub(crate) fn precision_key(&self) -> precision::BufKey {
        let offset = match &self.backing {
            Backing::BdaSub(_) => self.sub_offset as u64,
            _ => 0,
        };
        (vk::Handle::as_raw(self.buffer), offset)
    }

    /// Persistently-mapped host pointer for host-visible buffers — pooled host-visible allocations
    /// AND [`Backing::Vram`] weights (device-local VRAM the host can write through, via ReBAR).
    /// `None` for plain device-local or arena buffers, which are filled via a staging copy.
    /// Every "can I just memcpy into this?" decision (`upload`, `fill_buf`) keys off this.
    ///
    /// The pool maps every host-visible block, including a device-local one a `GpuOnly`
    /// buffer lands in; a mapping on a type [`host_mappable`] rejects is not handed out, so such a
    /// buffer takes the staging path. The other backings are refused at allocation on such a type.
    fn mapped_ptr(&self) -> Option<*mut u8> {
        match &self.backing {
            // Recorded at allocation (see `Backing::Pooled`), so no pool lock on the host paths.
            Backing::Pooled(_, mapped) => *mapped,
            Backing::Vram { ptr, .. } => Some(*ptr),
            // Defensive, not currently reachable: `bda_weight_alloc`'s blocks are plain `GpuOnly`
            // dedicated allocations (never host-mapped), so `buf.mapped_ptr()` is `None` today. If a
            // future block ever WERE host-visible, offsetting by `sub_offset` here is what keeps
            // every "can I just memcpy?" call site (`upload`/`fill_buf`) correct without change.
            Backing::BdaSub(block) => block
                .buf
                .mapped_ptr()
                .map(|p| unsafe { p.add(self.sub_offset) }),
            // External P2P memory is never host-mapped — reads/writes route through the staging
            // copy path (device A owns the pages; device B aliases them over PCIe).
            Backing::External { .. } => None,
        }
    }
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl Drop for VkBuffer {
    fn drop(&mut self) {
        // A later buffer may reuse the handle: it must not inherit this one's last rounding.
        self.shared.precision.forget(self.precision_key());
        // Release this buffer's share of the live-activation tally (see `VulkanShared::act_live`).
        // `act_peak` is a high-water mark and deliberately never comes back down.
        if self.act_bytes > 0 {
            self.shared
                .act_live
                .fetch_sub(self.act_bytes, Ordering::Relaxed);
        }
        // Work that never completed may still be reading or writing this memory: leak it rather
        // than free it under the GPU (see `gpu_wait`).
        if self.shared.poisoned() {
            return;
        }
        // An `Activations` buffer in a shared block may be kept for the next forward instead (see
        // `recycle.rs`); then its buffer object and allocation are the cache's, not freed here.
        if self.act_bytes > 0 && self.location == Location::GpuOnly {
            if let Backing::Pooled(alloc, mapped) = &mut self.backing {
                if !alloc.is_dedicated() {
                    // SAFETY: taken once, and this returns without touching `backing` again, as
                    // the `Pooled` arm below takes it once as well.
                    let alloc = unsafe { ManuallyDrop::take(alloc) };
                    let held = recycle::HeldBuf::new(self.buffer, alloc, *mapped, self.mem_size);
                    self.shared.hold_activations(self.size, held);
                    return;
                }
            }
        }
        unsafe {
            match &mut self.backing {
                Backing::Pooled(alloc, _) => {
                    let alloc = ManuallyDrop::take(alloc);
                    self.shared.free_pooled(alloc, self.location);
                }
                // A dedicated block from `alloc_vram_mapped` (`MappedUse`): the UMA overflow
                // spill, a host KV buffer and a system-memory upload staging slot are all
                // `spilled: true`, off the device-local heap and never counted there. Only
                // `MappedUse::Device` (`spilled: false`: a counted mapped buffer, such as the
                // staging ring on unified memory) is charged to `device_used` at allocation, so
                // balance that same charge here. The heap unmaps and frees the block.
                Backing::Vram { alloc, spilled, .. } => {
                    if !*spilled {
                        self.shared
                            .device_used
                            .fetch_sub(self.mem_size, Ordering::Relaxed);
                    }
                    self.shared.pool.free(ManuallyDrop::take(alloc));
                }
                // Shares the block's `vk::Buffer` handle byte-for-byte with every other sub-tensor
                // and the block's own keepalive copy — this handle owns NEITHER the buffer object
                // NOR its memory, only an `Arc` clone. Dropping the `Arc` (below, implicitly, when
                // `self.backing` itself drops) is the whole of this handle's cleanup; the actual
                // `destroy_buffer`/memory-free happens once, inside `BdaBlockHandle::buf`'s own
                // `VkBuffer::drop`, when the last clone goes away.
                Backing::BdaSub(_) => {}
                // A dedicated external-memory allocation (P2P export or import). Never host-mapped,
                // so no unmap — just free the memory. On the export side this releases device A's
                // pages once no importer still references the underlying dma-buf/fd (each side owns
                // an independent `VkDeviceMemory` over the same pages, freed independently).
                Backing::External { memory } => {
                    self.shared.device.free_memory(*memory, None);
                    self.shared
                        .raw_memory_allocations
                        .fetch_sub(1, Ordering::Relaxed);
                }
            }
            // Every OTHER variant owns `self.buffer` outright and must destroy it here. A `BdaSub`
            // handle's `buffer` is an alias of the block's — destroying it here would destroy the
            // block out from under every other sub-tensor still referencing it (and double-free when
            // the block's own `VkBuffer` later drops), so it is the one variant that skips this.
            if !matches!(self.backing, Backing::BdaSub(_)) {
                self.shared.device.destroy_buffer(self.buffer, None);
            }
        }
    }
}

unsafe impl Send for VkBuffer {}
unsafe impl Sync for VkBuffer {}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl Buffer for VkBuffer {
    fn len_bytes(&self) -> usize {
        self.size
    }
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
    fn device_addr(&self) -> Option<u64> {
        if let Some(addr) = self.own_addr {
            return Some(addr);
        }
        match &self.backing {
            Backing::BdaSub(block) => Some(block.base_addr + self.sub_offset as u64),
            _ => None,
        }
    }
}

// ── weight arena ────────────────────────────────────────────────────────────────

/// Buffer usage flags for every device buffer (must match across the arena probe and all
/// allocations so their memory-type bits / alignment agree).
const BUFFER_USAGE: vk::BufferUsageFlags = vk::BufferUsageFlags::from_raw(
    vk::BufferUsageFlags::STORAGE_BUFFER.as_raw()
        | vk::BufferUsageFlags::TRANSFER_SRC.as_raw()
        | vk::BufferUsageFlags::TRANSFER_DST.as_raw()
        // Any buffer may serve as vkCmdDispatchIndirect args (the split-K replay prologue writes
        // the partial pass's workgroup count GPU-side).
        | vk::BufferUsageFlags::INDIRECT_BUFFER.as_raw(),
);

/// On-demand block size floor for a resident-BDA arena block (see [`BdaWeightArena`]) — big enough
/// to amortize a dedicated `vkAllocateMemory` across a run of small tensors, small enough not to
/// waste much on the tail.
const ARENA_OVERFLOW_BLOCK: u64 = 64 * 1024 * 1024;

/// Whether the host may read and write memory of a type with `flags` through a persistent mapping.
/// Nothing in this backend calls `vkFlushMappedMemoryRanges` or `vkInvalidateMappedMemoryRanges`,
/// so the type must be host-coherent as well as host-visible. Every mapped access
/// ([`VkBuffer::mapped_ptr`] and its callers) relies on this: a host-accessed allocation on any
/// other type is refused ([`check_host_mappable`]), and a device-local one is filled and read
/// through a staging copy instead of its mapping.
fn host_mappable(flags: vk::MemoryPropertyFlags) -> bool {
    flags.contains(vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT)
}

/// Whether `buf` is a Vulkan buffer the host reads through a mapping of device-local memory:
/// `Some(true)` there, `Some(false)` for any other buffer this backend allocated, `None` for one
/// it did not. Read from the memory type the buffer was actually placed in, so it holds whatever
/// the allocator chose. A kernel writes device-local memory at device speed; a host-visible type
/// that is not device-local is system memory on the far side of the bus, where a kernel's
/// scattered writes cost far more than one bulk copy. A `Readback` buffer reads `Some(true)` on
/// the Intel Xe1 iGPU, and `Some(false)` on the Raphael iGPU under RADV; a discrete card's goes to
/// host-cached system memory, resizable BAR or not, because the allocator prefers a host-cached
/// type for it.
pub fn mapped_device_local(buf: &dyn Buffer) -> Option<bool> {
    let vk_buf = buf.as_any().downcast_ref::<VkBuffer>()?;
    let device_local = match &vk_buf.backing {
        Backing::Pooled(a, _) => vk_buf
            .shared
            .pool
            .memory_flags(a)
            .contains(vk::MemoryPropertyFlags::DEVICE_LOCAL),
        Backing::Vram { spilled, .. } => !spilled,
        Backing::BdaSub(_) | Backing::External { .. } => false,
    };
    Some(device_local && vk_buf.mapped_ptr().is_some())
}

/// Whether the `logits.decode_row` tuning of `vk` has the LM head write a session's decode logits
/// row straight to its host buffer (`direct`), whatever memory that buffer landed in.
pub fn decode_logits_direct(vk: &VulkanBackend) -> bool {
    vk.tuning().logits_decode_row == tuning::LogitsDecodeRow::Direct
}

/// [`decode_logits_direct`] for the device that owns `buf`; `None` for a buffer this backend did
/// not allocate.
pub fn decode_logits_direct_for(buf: &dyn Buffer) -> Option<bool> {
    let vk_buf = buf.as_any().downcast_ref::<VkBuffer>()?;
    Some(vk_buf.shared.tuning.logits_decode_row == tuning::LogitsDecodeRow::Direct)
}

/// Log a `prof.vram` checkpoint line labelled `at` for the Vulkan device that owns `buf`; nothing
/// for a buffer of another backend, nor for a tensor-, expert- or pipeline-parallel backend's
/// wrapper buffer, which this does not unwrap into its ranks. The caller checks `prof.vram`
/// first.
///
/// For `infr-llama`'s seam, which holds the backend only as `&dyn Backend` and has its own
/// points to mark (the context fit after the weight load): any buffer of the session reaches the
/// device's shared state, so this needs no `Backend` method. Hidden because it is a profiling
/// hook, not an API.
#[doc(hidden)]
pub fn prof_vram_checkpoint(buf: &dyn Buffer, at: &'static str) {
    if let Some(vk_buf) = buf.as_any().downcast_ref::<VkBuffer>() {
        vram_checkpoint(&vk_buf.shared, at, false);
    }
}

/// Log the `prof.vram` lines for a session whose one-time init has finished, for the Vulkan device
/// that owns `buf`: the live `post-load vram in use` figure, from which the VRAM-audit residual
/// math (in use minus the weights and KV estimate) starts, and the `after the session init`
/// checkpoint. Nothing for a buffer of another backend or a multi-device wrapper's buffer, as
/// [`prof_vram_checkpoint`]. The caller checks `prof.vram` first.
#[doc(hidden)]
pub fn prof_vram_session_init(buf: &dyn Buffer) {
    let Some(vk_buf) = buf.as_any().downcast_ref::<VkBuffer>() else {
        return;
    };
    let v = vram_info(&vk_buf.shared, false);
    tracing::info!(
        "post-load vram in use: {:.2} GiB of {:.2} GiB{} ({})",
        v.total.saturating_sub(v.available) as f64 / (1u64 << 30) as f64,
        v.total as f64 / (1u64 << 30) as f64,
        v.limit_note(),
        if v.live { "live" } else { "tracked" },
    );
    vram_checkpoint(&vk_buf.shared, "after the session init", false);
}

/// The bytes of the weight-upload staging ring alive on the Vulkan device that owns `buf` (`0`
/// when none is), or `None` for a buffer of another backend or a multi-device wrapper's buffer.
/// For `infr-llama`'s tests that the session's context fit reads the room after the ring is
/// freed; hidden because it is a test hook, not an API.
#[doc(hidden)]
pub fn staging_ring_bytes(buf: &dyn Buffer) -> Option<u64> {
    let vk_buf = buf.as_any().downcast_ref::<VkBuffer>()?;
    let ring = vk_buf.shared.staging_ring.lock().unwrap();
    Some(
        ring.as_ref()
            .map_or(0, |r| r.bufs.iter().map(|b| b.mem_size).sum()),
    )
}

/// [`VulkanBackend::heap_readings`] of the Vulkan device that owns `buf`, or `None` for a buffer of
/// another backend or a multi-device wrapper's buffer. For `infr-llama`'s tests that show which
/// heap a change in the room came from, at the point the cold init reads it; hidden because it is
/// a test hook, not an API.
#[doc(hidden)]
pub fn heap_readings_of(buf: &dyn Buffer) -> Option<Vec<(u64, bool, u64, u64)>> {
    let vk_buf = buf.as_any().downcast_ref::<VkBuffer>()?;
    Some(heap_readings_from(&vk_buf.shared))
}

/// Each heap's `(size, device-local, heapBudget, heapUsage)`, `0` and `0` without the extension.
fn heap_readings_from(s: &VulkanShared) -> Vec<(u64, bool, u64, u64)> {
    let (mp, reading) = memory_reading(s);
    (0..mp.memory_heap_count as usize)
        .map(|i| {
            let (budget, usage) = reading.get(i).copied().unwrap_or((0, 0));
            let heap = mp.memory_heaps[i];
            (
                heap.size,
                heap.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL),
                budget,
                usage,
            )
        })
        .collect()
}

/// Refuse a host-accessed allocation in memory with `flags` that [`host_mappable`] rejects.
/// `what` names the allocation and, where it is known, its memory type.
fn check_host_mappable(what: &str, flags: vk::MemoryPropertyFlags) -> Result<()> {
    if host_mappable(flags) {
        return Ok(());
    }
    Err(be(format!(
        "{what}: memory with flags {flags:?} is not host-visible and host-coherent, and this \
         backend reads and writes its mappings without flushing or invalidating them"
    )))
}

/// End `cmd` with a dependency that makes every compute-shader and transfer write submitted
/// before it available to the host. The Vulkan specification requires one (destination stage
/// `HOST`, access `HOST_READ`) before the host reads memory the device wrote, even once the fence
/// has signalled; the AMD drivers measured here have not needed it. Every command buffer whose
/// writes the host reads ends through here: a `one_shot`, and every recorder segment. A barrier's
/// first scope is everything earlier in submission order on the queue, so a host read after the
/// wait for such a buffer covers the work queued before it too. The raw ends left are where the
/// host reads nothing back: the staging ring's host-to-device copies, the tensor-parallel peer
/// copies (`tp_sem.rs`), and [`Recorder::discard`](recorder::Recorder::discard), whose buffer is
/// never submitted.
///
/// # Safety
///
/// `cmd` must be in the recording state, from a pool of `device`'s queue family.
unsafe fn end_for_host(device: &ash::Device, cmd: vk::CommandBuffer) -> ash::prelude::VkResult<()> {
    let mb = vk::MemoryBarrier::default()
        .src_access_mask(vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::TRANSFER_WRITE)
        .dst_access_mask(vk::AccessFlags::HOST_READ);
    unsafe {
        device.cmd_pipeline_barrier(
            cmd,
            vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER,
            vk::PipelineStageFlags::HOST,
            vk::DependencyFlags::empty(),
            &[mb],
            &[],
            &[],
        );
        device.end_command_buffer(cmd)
    }
}

/// The UMA OVERFLOW memory type: a host-visible type on a NON-device-local heap. `None` on a
/// discrete GPU (never probed) and on any UMA part that doesn't expose one.
///
/// This is the other half of the unified-memory fix, and without it widening the budget is not
/// merely useless but actively harmful. `vram_info` budgets a UMA part against ALL heaps, but
/// The pool, asked for `Location::GpuOnly` (`heapr_vulkan::memory_type_for`), resolves it to the FIRST
/// DEVICE_LOCAL memory type and never falls back — so every allocation lands on the device-local
/// heap no matter how full it is. RADV does not enforce the heap size (a 41 GiB run of 1 GiB
/// allocations succeeded on a "21.47 GiB" heap), so nothing errors; the kernel simply can no longer
/// validate the buffer list and the next SUBMIT dies with "Not enough memory for command
/// submission" — a device-lost, i.e. exactly the silent-degradation failure the guard exists to
/// prevent, just moved later.
/// MEASURED on RAPHAEL_MENDOCINO with gemma-4-31B: weights + KV + activations cross the
/// device-local heap's 21.47 GiB and the guard sits there reporting 10.70 GiB "available" (which
/// is precisely heap 0's size — capacity nothing could reach) while the submit fails.
///
/// So the overflow must be PLACED, not just counted. On an APU heap 0 is the same DDR as the
/// synthetic device-local heap — the weights are read out of GTT either way (`mem_info_gtt_used`
/// accounts for them on both paths, under RADV) — so the spill moves no bytes out of DDR. That is
/// placement evidence, not a read-bandwidth measurement: under the AMD Windows driver the
/// host-visible types read at a fraction of the device-local one, so a spilled weight decodes
/// slower there (`docs/perf/vulkan-uma-memory.md`); RADV's read bandwidth per heap is not measured.
/// It is only on a DISCRETE card that the non-device-local heap means "across PCIe", which is why
/// this is probed for UMA parts alone.
fn probe_uma_overflow_type(mp: &vk::PhysicalDeviceMemoryProperties) -> Option<u32> {
    (0..mp.memory_type_count).find(|&i| {
        let t = mp.memory_types[i as usize];
        let heap = mp.memory_heaps[t.heap_index as usize];
        host_mappable(t.property_flags)
            && !t
                .property_flags
                .contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
            && !heap.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL)
    })
}

/// On by default: place the KV cache VRAM-FIRST, spilling to system RAM only what does not fit.
/// Each per-layer/per-side KV buffer is tried in device-local VRAM; one that would leave less than
/// the session's spill reserve free ([`kv_stays_in_vram`]) is placed in host RAM instead and read
/// by attention over PCIe via its device address (the KV read seam is 100% `bufferDeviceAddress`,
/// so off-device bytes need no shader change). So a context whose KV overflows VRAM by a modest
/// amount keeps most layers resident and pays PCIe only on the spilled tail; a context that
/// overflows entirely spills entirely (slice-1 whole-host as the limiting case).
/// `INFR_KV_OVERFLOW=1` (config `kv.overflow`). Default ON (`INFR_KV_OVERFLOW=0` or empty = off =
/// VRAM-only); a cache that fits VRAM is placed exactly as without it, and the flag spills only
/// where [`kv_spill_armed`] allows. See [`VulkanBackend::alloc_kv_host`], [`kv_vram_bytes`], and
/// the ctx-clamp ladder's spill rung.
///
/// Read off the backend's `Config`, not the process environment; `budget::flag_from`'s grammar
/// (empty and `"0"` are OFF, unlike every `is_ok()` knob) is preserved by the config layer.
fn kv_overflow_enabled(cfg: &infr_core::config::Config) -> bool {
    cfg.kv.overflow
}

/// Whether `INFR_KV_OVERFLOW` (on by default) can spill on a device: the flag is on, the device is
/// not unified-memory, and the driver reports a live memory budget (`VK_EXT_memory_budget`).
///
/// - On a unified-memory device the system RAM a spilled buffer takes is counted in the same
///   budget as its device memory (`vram_info` sums every heap there), so a spill frees nothing.
/// - Without a live budget, the room the context ladder measures after the load
///   (`VramInfo::alloc_room`, the whole heap then) does not see what this backend has allocated,
///   while the allocation guard counts it: a cache the ladder judged to fit could leave the
///   activations nothing, and the spill's reserve could not be kept. Without the flag such a cache
///   is refused cleanly when it is allocated, so the spill stays off there.
///
/// Where it is not armed the flag places no KV buffer in system RAM and decides no context. The
/// one definition this backend's KV placement and, through `Backend::kv_spill_armed`, the seam's
/// context ladder read.
pub fn kv_spill_armed(overflow: bool, unified_memory: bool, live_budget: bool) -> bool {
    overflow && !unified_memory && live_budget
}

/// One-line startup warning when the user set `kv.overflow` (`INFR_KV_OVERFLOW`, `specified`) on a
/// discrete device whose driver does not report `VK_EXT_memory_budget`, so [`kv_spill_armed`] keeps
/// KV spill off. The flag is on by default, so a key the user never touched does not warn.
///
/// Returns `None` in every other combination (flag off or not set by the user, live budget
/// available, or unified memory where host RAM is already the same memory pool).
pub fn kv_overflow_no_budget_warning(
    overflow: bool,
    specified: bool,
    unified_memory: bool,
    live_budget: bool,
) -> Option<&'static str> {
    (overflow && specified && !unified_memory && !live_budget).then_some(
        "[infr] GPU: kv.overflow (INFR_KV_OVERFLOW) has no effect on this driver: \
         VK_EXT_memory_budget is unavailable, so live VRAM headroom cannot be measured and KV \
         spill stays off",
    )
}

/// Nouns for this backend's KV placement banner (see [`spill_report_line`], which owns the
/// skeleton every spill class shares). The spill clause is Vulkan-specific twice over: the host
/// bytes are ordinary host-visible memory (not page-locked) and attention reaches them
/// by DEVICE ADDRESS, which is the fact that makes off-device KV work at all here.
const KV_SPILL: SpillNouns<'static> = SpillNouns {
    env: "INFR_KV_OVERFLOW",
    noun: "KV buffers",
    resident_note: "no PCIe KV reads.",
    spill_note: "SYSTEM RAM — attention reads those K/V over PCIe by device address (PCIe-bound \
                 on the spilled layers). Spilled KV bytes are exempt from the VRAM budget guard.",
};

/// Diagnostic cap (in MiB) on CUMULATIVE KV bytes the VRAM-first spill will place in device-local
/// VRAM before spilling the rest to host: `INFR_KV_OVERFLOW_VRAM_MB`. Unset ⇒ no cap (spill only
/// when VRAM is genuinely full). `0` ⇒ nothing resident (whole-host, the slice-1 case). Its ONLY
/// purpose is to make the partial-spill mix and the whole-host case reproducible on models that
/// would otherwise fit entirely — for tests and apples-to-apples benchmarking. Gates KV placement
/// alone, never the real VRAM guard. Ignored when `INFR_KV_OVERFLOW` is off.
///
/// Carried on the `Config` in MiB (`kv.overflow_vram_mb`); the byte conversion is this accessor's.
///
/// KEEP (reviewed 2026-08-01; that report was folded into docs/backlog.md and deleted, so the
/// reasoning lives here rather than behind a citation). One read site, and a YAGNI sweep flagged it
/// as measurement scaffolding. It stays for the same reason as `debug.poison_uninit`: it costs
/// nothing when unset, and it is what makes a partial-spill placement reproducible on hardware
/// where the model would otherwise fit — i.e. what lets a placement bug be re-created on a machine
/// that is not the one that hit it. The feature it serves is opt-in either way.
pub fn kv_overflow_vram_cap(cfg: &infr_core::config::Config) -> Option<u64> {
    infr_core::budget::mib_bytes(cfg.kv.overflow_vram_mb)
}

/// `INFR_KV_OVERFLOW`'s placement rule for one KV buffer of `bytes`: it goes to device memory when
/// the diagnostic cap ([`kv_overflow_vram_cap`]) admits it beside the KV bytes `placed` there
/// already ([`SpillTally::admits`]), and, with `used` of the guard's `budget` taken, the
/// `committed` bytes it takes there (`Backend::kv_alloc_cost`) leave `reserve` free **and one more
/// buffer of that size free beyond it**; to system RAM otherwise.
///
/// The second buffer is the placement's granularity: a cache places whole buffers, so the last one
/// that fits takes the room right up to the line, and whatever the device commits past a buffer's
/// price (a host-mapped buffer's GPU page tables, a driver that rounds or re-budgets — docs/backlog.md
/// B13) comes out of the reserve instead. Holding one buffer of room past the reserve absorbs it;
/// the MX550's measured overshoot is recorded with its run in `docs/backlog.md`
/// (`B-MX550-VRAM-RESERVES`). A cache whose whole extent fits with one buffer to spare still
/// places every buffer.
///
/// The allocation decides each buffer with it against the live budget and this backend's tally;
/// [`kv_vram_bytes`] applies it to a whole cache before anything is allocated.
pub fn kv_stays_in_vram(
    used: u64,
    budget: u64,
    reserve: u64,
    committed: u64,
    placed: &SpillTally,
    cap: Option<u64>,
    bytes: u64,
) -> bool {
    let want = committed.saturating_mul(2).saturating_add(reserve);
    placed.admits(cap, bytes) && pool::fits_budget(used, want, budget)
}

/// The device-memory bytes, as committed, of a KV cache whose buffers ask for `bytes` and commit
/// `committed` each (`(bytes, committed)`, in the order they are allocated) that
/// `INFR_KV_OVERFLOW`'s placement keeps in device memory when `room` is free before the first,
/// `reserve` must stay free, one more buffer of a placed buffer's size must stay free past it
/// ([`kv_stays_in_vram`]) and `cap` bounds the KV bytes it places there
/// ([`kv_stays_in_vram`], buffer by buffer: one that does not fit goes to system RAM, and a
/// smaller one after it can still fit). The rest of the cache is what spills. The cap is counted
/// from this cache's first buffer, where the allocation counts it over the backend's life: a cache
/// allocated after another on the same backend has less of it left.
pub fn kv_vram_bytes(
    buffers: impl IntoIterator<Item = (u64, u64)>,
    room: u64,
    reserve: u64,
    cap: Option<u64>,
) -> u64 {
    let placed = SpillTally::default();
    buffers.into_iter().fold(0, |used, (bytes, c)| {
        if kv_stays_in_vram(used, room, reserve, c, &placed, cap, bytes) {
            placed.record_vram(bytes);
            used + c
        } else {
            used
        }
    })
}

/// The generic default of the two `memory.*` VRAM reserves (`memory.guard_headroom_mib` and
/// `memory.post_kv_reserve_mib`), in bytes: what [`VramInfo::default`] carries and what each of
/// those parameters resolves to where no row or override sizes it. A device's table row can set
/// either lower (or higher) from what it measured there.
pub(crate) const GENERIC_RESERVE: u64 = 256 * 1024 * 1024;

/// The generic default of `memory.weight_overhead_bp`, in parts per ten thousand (2%): what
/// [`VramInfo::default`] carries and what the parameter resolves to where no row or override sizes
/// it.
pub const GENERIC_WEIGHT_OVERHEAD_BP: u32 = 200;

/// Smallest buffer [`VulkanBackend::make_buf_ex`] gives its own dedicated `VkDeviceMemory`; a
/// smaller one is sub-allocated from one of the pool's shared blocks. KV cache buffers are
/// dedicated whatever their size (see `make_alloc`), and activation buffers from
/// `memory.act_pool_max_mib`, whose default this is ([`pool::dedicates`]).
const DEDICATED_MIN: u64 = 32 * 1024 * 1024;

/// Why a device is refused for lacking the device-address path: below Vulkan 1.1 the pool cannot
/// chain `VkMemoryAllocateFlagsInfo` (core in 1.1) into its allocations, whatever the feature
/// says; from 1.1 up it is the `bufferDeviceAddress` feature that is missing.
fn device_address_refusal(name: &str, api_version: u32) -> String {
    let (major, minor, patch) = (
        vk::api_version_major(api_version),
        vk::api_version_minor(api_version),
        vk::api_version_patch(api_version),
    );
    if api_version < vk::API_VERSION_1_1 {
        format!(
            "this GPU/driver reports Vulkan {major}.{minor}.{patch}, and infr's device-address \
             path (the paged-MoE arena and the pool's memory blocks) requires Vulkan 1.1 or \
             later — {name}; update the driver or use a newer device."
        )
    } else {
        format!(
            "this GPU/driver does not support bufferDeviceAddress (the 64-bit shader address \
             space), which infr's paged-MoE arena requires — {name} / Vulkan \
             {major}.{minor}.{patch}. bufferDeviceAddress is core in Vulkan 1.2; update the \
             driver or use a device that exposes it."
        )
    }
}

/// One of the two sizes [`kv_alloc_cost_from`] can split [`KvAllocCost`]'s classes at: 2 MiB,
/// the large page GPU MMUs map big allocations with. The probes measure each class separately
/// ([`KV_COST_PROBES`]), so a driver that maps large allocations with large pages does not have
/// that step charged to every small buffer.
const KV_LARGE_FROM: u64 = 2 * 1024 * 1024;

/// A probe size that is an exact multiple of every page up to its own size, so what a driver
/// commits past it is a cost per allocation, or a page coarser than it.
const KV_PROBE_EXACT: u64 = 64 * 1024;

/// A probe size a word past half of [`KV_PROBE_EXACT`]: a driver commits less than
/// [`KV_PROBE_EXACT`] for it only with a page of a quarter of that or less, past whose multiple it
/// then sits a word, so the step its class must take covers that page; [`kv_alloc_cost_from`] can
/// split the classes just past it.
const KV_PROBE_MID: u64 = KV_PROBE_EXACT / 2 + 4;

/// The dedicated allocations [`probe_kv_alloc_cost`] measures: a word (the placeholder's size),
/// [`KV_PROBE_MID`], [`KV_PROBE_EXACT`] and a word past it, and a word past [`KV_LARGE_FROM`].
/// Kept small on purpose: on a unified-memory device the pages a probe frees stay counted as in
/// use by the live budget for a while, so every probed byte is room the context fit does not see
/// (a probe a word past `DEDICATED_MIN` cost about 80 MiB of reported room on the integrated GPU
/// here). A driver that rounds only allocations larger than the largest probe further is not
/// seen; sizes between probes are priced by the step their class measured.
const KV_COST_PROBES: [u64; 5] = [
    4,
    KV_PROBE_MID,
    KV_PROBE_EXACT,
    KV_PROBE_EXACT + 4,
    KV_LARGE_FROM + 4,
];

/// Allocations [`dedicated_commit`] measures per attempt at a probe size.
const KV_COST_PROBE_ROUNDS: usize = 3;

/// How far one attempt's rounds may disagree and still count as one figure
/// ([`dedicated_commit`]): one [`KV_PROBE_EXACT`]. The driver commits the same for each round of
/// one size, so rounds that differ saw something else land in the usage between their readings;
/// when any of them was not, the attempt's figure is off by no more than this.
const KV_COST_PROBE_SPREAD: u64 = KV_PROBE_EXACT;

/// Attempts [`dedicated_commit`] makes before it calls a probe size unmeasured.
const KV_COST_PROBE_ATTEMPTS: usize = 3;

/// The most one probe allocation may add to the usage past its own size and still be taken as
/// what the driver commits for it ([`dedicated_commit`]): far past any per-allocation cost or
/// memory a driver sets up for a heap. A round past it saw something other than the probe's
/// allocation in the process-wide usage, and every round of an attempt can see the same, so
/// agreement alone does not rule it out.
const KV_COST_PROBE_MAX_OVER: u64 = 64 << 20;

/// The small-class step [`kv_alloc_cost_from`] assumes where it measured none (no
/// `VK_EXT_memory_budget`, a heap usage that does not move, or probes the device refused):
/// D3D12's default resource placement alignment, taken as a plausible driver granule. A guess, not
/// a figure measured on any device here.
const KV_SMALL_STEP_UNMEASURED: u64 = 64 * 1024;

/// The large-class step [`kv_alloc_cost_from`] assumes where it measured none: the large page
/// itself ([`KV_LARGE_FROM`]), the most a driver mapping large allocations with large pages
/// would round one up by. A guess, not a figure measured on any device here.
const KV_LARGE_STEP_UNMEASURED: u64 = KV_LARGE_FROM;

/// What this process has allocated on every heap, as `VK_EXT_memory_budget` reports it, or `None`
/// on a device without the extension (`has_mem_budget`), whose usage figures are not filled in.
fn process_heap_usage(s: &VulkanShared) -> Option<u64> {
    if !s.has_mem_budget {
        return None;
    }
    Some(heap_reading(s).iter().map(|&(_, usage)| usage).sum())
}

/// Each allocation [`probe_budget_ceiling`] makes: far above what the desktop moves the free figure
/// by between two readings taken back to back, and small enough to fit any device the backend
/// would run on.
const BUDGET_PROBE_BYTES: u64 = 64 << 20;

/// The drop in the free figure one probe allocation must show for the reading to count as
/// following this process's allocations: half the allocation, so a driver that rounds or
/// reports the allocation a little short still counts, while one whose free figure does not move
/// (Mesa ANV) is far below it.
const BUDGET_PROBE_THRESHOLD: u64 = BUDGET_PROBE_BYTES / 2;

/// The free figure below which a probe round cannot tell the two kinds of driver apart: the free
/// figure stops at zero on each heap, so with less free than the allocation plus
/// [`BUDGET_PROBE_THRESHOLD`] an honest driver could show a drop under the threshold.
const BUDGET_PROBE_MIN_FREE: u64 = BUDGET_PROBE_BYTES + BUDGET_PROBE_THRESHOLD;

/// Allocations [`probe_budget_ceiling`] makes; odd, so the median is one of them.
const BUDGET_PROBE_ROUNDS: usize = 3;

/// The device's memory properties and, from the same query, one `VK_EXT_memory_budget` reading:
/// `(heapBudget, heapUsage)` for each heap, in heap order. The reading is empty on a device
/// without the extension (`has_mem_budget`).
fn memory_reading(s: &VulkanShared) -> (vk::PhysicalDeviceMemoryProperties, Vec<(u64, u64)>) {
    let mut budget = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
    let mut props2 = vk::PhysicalDeviceMemoryProperties2::default();
    if s.has_mem_budget {
        props2 = props2.push_next(&mut budget);
    }
    unsafe {
        s.instance
            .get_physical_device_memory_properties2(s.physical_device, &mut props2)
    };
    let mp = props2.memory_properties;
    let reading = if s.has_mem_budget {
        let heaps = mp.memory_heap_count as usize;
        budget.heap_budget[..heaps]
            .iter()
            .copied()
            .zip(budget.heap_usage[..heaps].iter().copied())
            .collect()
    } else {
        Vec::new()
    };
    (mp, reading)
}

/// [`memory_reading`]'s budget reading alone.
fn heap_reading(s: &VulkanShared) -> Vec<(u64, u64)> {
    memory_reading(s).1
}

/// Heap `i`'s ceiling ([`VulkanShared::budget_ceiling`]), if this device has one.
fn heap_ceiling(s: &VulkanShared, i: usize) -> Option<u64> {
    s.budget_ceiling.get()?.as_ref()?.ceilings().get(i).copied()
}

/// The budget one heap's reading gives the guard: `heapBudget` held at or below `ceiling` (see
/// [`VulkanShared::budget_ceiling`]). What the free figure and every price derived from it read.
fn heap_budget(budget: u64, ceiling: Option<u64>) -> u64 {
    budget.min(ceiling.unwrap_or(u64::MAX))
}

/// The free bytes one heap's budget reading leaves: `budget` less `usage`, with the budget held at
/// or below `ceiling` ([`heap_budget`]) and the result at or below the heap's `size`. The budget is
/// a ceiling on what the process may hold, not free bytes; the clamp to the heap size keeps a
/// driver that reports usage past the heap (RADV on an APU, once something has oversubscribed the
/// synthetic split) from handing back a bogus figure.
fn heap_free(budget: u64, usage: u64, size: u64, ceiling: Option<u64>) -> u64 {
    heap_budget(budget, ceiling).saturating_sub(usage).min(size)
}

/// The per-heap ceilings to hold the budget readings at, or `None` when the driver's free figure
/// already drops by what this process allocates. `read` takes a budget reading
/// ([`heap_reading`]); `allocate` takes [`BUDGET_PROBE_BYTES`] of device memory without writing
/// it, in a memory type of heap `heap`, or `None` when the device refuses, and `free` returns it.
///
/// Each of [`BUDGET_PROBE_ROUNDS`] rounds reads heap `heap`'s free figure (budget less usage)
/// before and after one allocation. Only that heap is measured: the allocation can only move its
/// figure, and free memory on another heap (a discrete card's host heap) says nothing about
/// whether this one has room for the probe to show a drop. Where the median drop is at least
/// [`BUDGET_PROBE_THRESHOLD`], the reading counts this process's allocations, so it is used as it
/// is. Where it is not (Mesa ANV on a unified-memory iGPU, whose budget grows with the usage until
/// the pages are written), the budgets read after the probes are the ceilings: the free figure is
/// then the budget at open less what the process holds now, which drops with every allocation
/// from the moment it is made, and the live budget still lowers it when it falls below that.
///
/// Where the probe cannot tell, the reading is used as it is (`None`): when the allocation is
/// refused (ANV does not back unwritten pages, so a refusal points at an honest driver on a full
/// device), when the probe heap's free figure before a round is below [`BUDGET_PROBE_MIN_FREE`]
/// (on ANV that is under about 107 MiB of host memory available, and the backend then keeps the
/// unheld reading for its life), and when the reading has no heap `heap`.
fn budget_ceiling<H>(
    heap: usize,
    read: impl Fn() -> Vec<(u64, u64)>,
    allocate: impl Fn() -> Option<H>,
    free: impl Fn(H),
) -> Option<Vec<u64>> {
    let free_bytes = |r: Vec<(u64, u64)>| {
        r.get(heap)
            .map(|&(budget, usage)| budget.saturating_sub(usage))
    };
    let mut drops = Vec::with_capacity(BUDGET_PROBE_ROUNDS);
    for _ in 0..BUDGET_PROBE_ROUNDS {
        let before = free_bytes(read())?;
        if before < BUDGET_PROBE_MIN_FREE {
            return None;
        }
        let held = allocate()?;
        let after = free_bytes(read()).unwrap_or(before);
        free(held);
        drops.push(before.saturating_sub(after));
    }
    drops.sort_unstable();
    if drops[BUDGET_PROBE_ROUNDS / 2] >= BUDGET_PROBE_THRESHOLD {
        return None;
    }
    Some(read().into_iter().map(|(budget, _)| budget).collect())
}

/// Whether [`probe_budget_ceiling`] runs on a device: only on Mesa ANV with unified memory, the
/// one driver whose free figure is known not to drop with an allocation. Elsewhere the probe could
/// only confirm the reading is honest, and its allocations are not free of effect on every driver
/// (B-WIN-IGPU-NAN-BUDGET).
fn budget_probe_applies(probe: &crate::caps::DeviceProbe, unified_memory: bool) -> bool {
    unified_memory
        && probe.driver_id_reported
        && probe.driver_id == vk::DriverId::INTEL_OPEN_SOURCE_MESA
}

/// [`budget_ceiling`] for this device, probed with unwritten allocations in the first
/// device-local memory type and measured on that type's heap. `None` without
/// `VK_EXT_memory_budget`, where the guard counts this backend's own allocations instead
/// (`device_used`), and on a device with no device-local type. Run once, when the backend is
/// built; a ceiling it sets is logged at debug level.
fn probe_budget_ceiling(s: &VulkanShared) -> Option<Vec<u64>> {
    if !s.has_mem_budget {
        return None;
    }
    let mp = unsafe {
        s.instance
            .get_physical_device_memory_properties(s.physical_device)
    };
    let ty = (0..mp.memory_type_count).find(|&i| {
        mp.memory_types[i as usize]
            .property_flags
            .contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
    })?;
    let heap = mp.memory_types[ty as usize].heap_index as usize;
    let allocate = || {
        let info = vk::MemoryAllocateInfo::default()
            .allocation_size(BUDGET_PROBE_BYTES)
            .memory_type_index(ty);
        unsafe { s.device.allocate_memory(&info, None) }.ok()
    };
    let free = |memory| unsafe { s.device.free_memory(memory, None) };
    let ceiling = budget_ceiling(heap, || heap_reading(s), allocate, free);
    tracing::debug!(
        ?ceiling,
        "memory budget ceiling (set where the free figure does not drop with an allocation)"
    );
    ceiling
}

/// Which [`BudgetCeiling`] a device gets, decided before any heap is read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CeilingKind {
    /// [`probe_budget_ceiling`]: Mesa ANV on unified memory.
    AnvProbe,
    /// [`wddm_discrete_budget_ceiling`] at this percentage (`memory.wddm_budget_pct`, below 100).
    Wddm(u32),
    /// No ceiling: the driver's reading is used as it is.
    None,
}

/// The [`CeilingKind`] for a device: the ANV probe where [`budget_probe_applies`], else the WDDM
/// cap on a Windows discrete device that reports a memory budget, unless `wddm_pct`
/// (`memory.wddm_budget_pct`) is 100, which holds the budget at the whole heap and so is no cap.
fn ceiling_kind(
    windows: bool,
    probe: &crate::caps::DeviceProbe,
    unified_memory: bool,
    has_mem_budget: bool,
    wddm_pct: u32,
) -> CeilingKind {
    if budget_probe_applies(probe, unified_memory) {
        CeilingKind::AnvProbe
    } else if windows && !unified_memory && has_mem_budget && wddm_pct < 100 {
        CeilingKind::Wddm(wddm_pct)
    } else {
        CeilingKind::None
    }
}

/// Per-heap ceilings for a Windows WDDM discrete GPU: each device-local heap is capped at `pct`
/// percent of its size, and non-device-local (host) heaps are left uncapped at `u64::MAX`.
fn wddm_discrete_heap_ceilings(heaps: &[(u64, bool)], pct: u32) -> Vec<u64> {
    heaps
        .iter()
        .map(|&(size, device_local)| {
            if device_local {
                (size as u128 * u128::from(pct) / 100) as u64
            } else {
                u64::MAX
            }
        })
        .collect()
}

/// [`wddm_discrete_heap_ceilings`] at `pct` for this device's Vulkan memory heaps: WDDM's
/// `VK_EXT_memory_budget` `heapBudget` starts near 97% of physical VRAM when idle and can contract
/// once a process allocates heavily, so capping the pre-load budget at what the driver keeps
/// granting keeps placement, pager sizing, and the post-load re-clamp aligned. `None` without
/// `VK_EXT_memory_budget`, where the guard counts this backend's own allocations instead.
fn wddm_discrete_budget_ceiling(s: &VulkanShared, pct: u32) -> Option<Vec<u64>> {
    if !s.has_mem_budget {
        return None;
    }
    let mp = unsafe {
        s.instance
            .get_physical_device_memory_properties(s.physical_device)
    };
    let heaps: Vec<(u64, bool)> = (0..mp.memory_heap_count as usize)
        .map(|i| {
            let h = mp.memory_heaps[i];
            (h.size, h.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL))
        })
        .collect();
    let ceiling = wddm_discrete_heap_ceilings(&heaps, pct);
    tracing::debug!(
        ?ceiling,
        "memory budget ceiling (Windows WDDM discrete {pct}% device-local heap cap)"
    );
    let idle = heap_reading(s);
    let below_idle = heaps.iter().enumerate().any(|(i, &(_, device_local))| {
        device_local && idle.get(i).is_some_and(|&(budget, _)| ceiling[i] < budget)
    });
    if below_idle {
        tracing::info!(
            "[infr] vulkan: device-local memory budget held at {pct}% of each heap, below the \
             driver's idle budget (memory.wddm_budget_pct; 100 turns the cap off)"
        );
    }
    Some(ceiling)
}

/// What the driver commits for a dedicated allocation of `buffer`'s memory requirements `req`,
/// measured as the process heap usage it adds, made in the first device-local type the buffer
/// accepts (the one the pool picks for a `Location::GpuOnly` request) with the flags a KV
/// buffer's memory carries.
///
/// Measured beside a warm-up allocation of the same size and type, held for the whole
/// measurement: a driver can set memory up for the first allocation a heap holds and release it
/// with the last, and a KV buffer is never a heap's only allocation, since the weights and
/// activations are there first, so priced on such a reading every buffer of a cache would carry
/// that memory. Each attempt makes [`KV_COST_PROBE_ROUNDS`] allocations one after the other, each
/// freed before the next; an attempt counts only when its rounds agree within
/// [`KV_COST_PROBE_SPREAD`], and then gives the largest, since the usage is the whole process's
/// and a free landing between two readings lowers a round as an allocation raises one, and a
/// price below the commitment lets the guard admit what the device then refuses. After
/// [`KV_COST_PROBE_ATTEMPTS`] attempts that disagree or saw a round past
/// [`KV_COST_PROBE_MAX_OVER`], or without a heap usage to read, when the usage does not move, or
/// when the device refuses the allocations: `None`.
fn dedicated_commit(
    s: &VulkanShared,
    buffer: vk::Buffer,
    req: &vk::MemoryRequirements,
) -> Option<u64> {
    let mp = unsafe {
        s.instance
            .get_physical_device_memory_properties(s.physical_device)
    };
    let ty = (0..mp.memory_type_count).find(|&i| {
        req.memory_type_bits & (1 << i) != 0
            && mp.memory_types[i as usize]
                .property_flags
                .contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
    })?;
    let allocate = |dedicated_to: Option<vk::Buffer>| {
        let mut flags =
            vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let mut dedicated = vk::MemoryDedicatedAllocateInfo::default();
        let mut info = vk::MemoryAllocateInfo::default()
            .allocation_size(req.size)
            .memory_type_index(ty)
            .push_next(&mut flags);
        if let Some(b) = dedicated_to {
            dedicated = dedicated.buffer(b);
            info = info.push_next(&mut dedicated);
        }
        unsafe { s.device.allocate_memory(&info, None) }.ok()
    };
    let warm = allocate(None)?;
    let measured = (0..KV_COST_PROBE_ATTEMPTS).find_map(|_| {
        let mut added = Vec::with_capacity(KV_COST_PROBE_ROUNDS);
        for _ in 0..KV_COST_PROBE_ROUNDS {
            let before = process_heap_usage(s)?;
            let memory = allocate(Some(buffer))?;
            let after = process_heap_usage(s);
            unsafe { s.device.free_memory(memory, None) };
            added.push(after?.saturating_sub(before));
        }
        probe_attempt_commit(&added, req.size)
    });
    unsafe { s.device.free_memory(warm, None) };
    measured.filter(|&c| c > 0)
}

/// What one attempt of [`dedicated_commit`] at an allocation of `size` bytes, whose rounds added
/// `rounds` to the usage, says the driver commits: the largest round, when every round lies within
/// [`KV_COST_PROBE_MAX_OVER`] past `size` and they agree within [`KV_COST_PROBE_SPREAD`];
/// otherwise `None`, for the next attempt.
fn probe_attempt_commit(rounds: &[u64], size: u64) -> Option<u64> {
    let (lo, hi) = (*rounds.iter().min()?, *rounds.iter().max()?);
    (hi <= size.saturating_add(KV_COST_PROBE_MAX_OVER) && hi - lo <= KV_COST_PROBE_SPREAD)
        .then_some(hi)
}

/// The smallest power of two, at least `floor`, that rounds `size` up to at least `committed`
/// bytes: the step an estimate must round `size` by so that it is never below what a dedicated
/// allocation of it was measured to commit.
fn rounding_that_covers(size: u64, floor: u64, committed: u64) -> u64 {
    let mut step = floor.max(1).next_power_of_two();
    while size.next_multiple_of(step) < committed {
        step *= 2;
    }
    step
}

/// One measured probe of [`KV_COST_PROBES`]: its size, its memory-requirements alignment, and
/// what a dedicated allocation of it committed (`None` when that could not be measured).
#[derive(Clone, Copy, Debug)]
struct KvProbe {
    size: u64,
    alignment: u64,
    committed: Option<u64>,
}

/// The [`KvAllocCost`] the probes support. Returns whether anything was measured.
///
/// The per-allocation overhead is the least any measured probe committed past its size: a cost
/// every allocation pays is never more than that, and a driver's rounding only adds to it, so the
/// figure can over-state the cost by a probe's rounding but never under-state it. 0 where nothing
/// was measured.
///
/// The classes split just past [`KV_PROBE_MID`] or at [`KV_LARGE_FROM`], whichever prices the
/// measured probes lower in all (a tie keeps [`KV_LARGE_FROM`]): a driver whose pages grow
/// between [`KV_PROBE_MID`] and [`KV_PROBE_EXACT`] would otherwise have the coarser page charged
/// to every small buffer. The finer split is a candidate only where [`KV_PROBE_MID`] was
/// measured and committed less than [`KV_PROBE_EXACT`]: then, as the largest probe of its small
/// class, it sets a step that covers the page at its size, and so every smaller size's, and every
/// size past it takes the large class's step, which over-prices a size between the two probes
/// rather than under-pricing it. Both rest on a driver's pages being powers of two that do not
/// shrink as the size grows. Each class's step is the smallest power of two, at least the class's
/// memory-requirements alignment, that prices every measured probe of the class, overhead added,
/// at no less than it committed; a class with no measured probe takes its unmeasured guess.
fn kv_alloc_cost_from(probes: &[KvProbe]) -> (KvAllocCost, bool) {
    let measured = || probes.iter().filter_map(|p| Some((p.size, p.committed?)));
    let overhead = measured()
        .map(|(size, c)| c.saturating_sub(size))
        .min()
        .unwrap_or(0);
    let cost_at = |large_from: u64| {
        let step = |large: bool, unmeasured: u64| {
            let class = || {
                probes
                    .iter()
                    .filter(move |p| (p.size >= large_from) == large)
            };
            let floor = class()
                .map(|p| p.alignment)
                .fold(fill_span(1), u64::max)
                .next_power_of_two();
            let covering = class()
                .filter_map(|p| {
                    let c = p.committed?;
                    Some(rounding_that_covers(
                        p.size,
                        floor,
                        c.saturating_sub(overhead),
                    ))
                })
                .max();
            (
                covering.unwrap_or(unmeasured).max(floor),
                covering.is_some(),
            )
        };
        let (small, small_measured) = step(false, KV_SMALL_STEP_UNMEASURED);
        let (large, large_measured) = step(true, KV_LARGE_STEP_UNMEASURED);
        (
            KvAllocCost::new(small, large, large_from, overhead),
            small_measured || large_measured,
        )
    };
    let priced =
        |cost: &KvAllocCost| -> u64 { measured().map(|(size, _)| cost.committed(size)).sum() };
    let default = cost_at(KV_LARGE_FROM);
    if !measured().any(|(size, c)| size == KV_PROBE_MID && c < KV_PROBE_EXACT) {
        return default;
    }
    let finer = cost_at(KV_PROBE_MID + 1);
    if priced(&finer.0) < priced(&default.0) {
        finer
    } else {
        default
    }
}

/// [`Backend::kv_alloc_cost`] for this device, measured off dedicated allocations of
/// [`KV_COST_PROBES`] with the KV usage ([`dedicated_commit`], [`kv_alloc_cost_from`]). Every KV
/// buffer has its own `VkDeviceMemory` (`make_alloc`), and Vulkan reports neither the driver's
/// rounding of one nor any cost per allocation, so they are measured. Run once, when the backend
/// is built and before anything reads its memory budget: on a unified-memory device the probes'
/// freed pages lower the live budget for a while, and a probe run between two budget reads of one
/// sizing decision (as running it on first use did) moved a run on the integrated GPU from an
/// f16 to a q8_0 cache at the same limit. Logged at debug level.
fn probe_kv_alloc_cost(s: &VulkanShared) -> (KvAllocCost, bool) {
    let probes: Vec<KvProbe> = KV_COST_PROBES
        .iter()
        .filter_map(|&size| {
            let ci = vk::BufferCreateInfo::default()
                .size(size)
                .usage(BUFFER_USAGE | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS)
                .sharing_mode(vk::SharingMode::EXCLUSIVE);
            let buffer = match unsafe { s.device.create_buffer(&ci, None) } {
                Ok(b) => b,
                Err(e) => {
                    tracing::warn!("KV allocation probe of {size} B: create_buffer: {e}");
                    return None;
                }
            };
            let req = unsafe { s.device.get_buffer_memory_requirements(buffer) };
            let committed = dedicated_commit(s, buffer, &req);
            unsafe { s.device.destroy_buffer(buffer, None) };
            Some(KvProbe {
                size,
                alignment: req.alignment,
                committed,
            })
        })
        .collect();
    let (cost, measured) = kv_alloc_cost_from(&probes);
    tracing::debug!(?probes, ?cost, measured, "KV allocation cost");
    (cost, measured)
}

/// `Ok` when one more `VkDeviceMemory` fits under the device's `limit`
/// (`maxMemoryAllocationCount`), else the error a KV allocation is refused with: every KV cache
/// buffer is its own allocation, so the count grows with layers times slots. `live` is the exact
/// count the heap holds (`VulkanBackend::device_memory_allocations`); the numbers and the message
/// are the only part of the check infr keeps.
fn admit_memory_allocation(live: u64, limit: u64) -> Result<()> {
    if live < limit {
        return Ok(());
    }
    Err(be(format!(
        "KV cache allocation refused: it would be device memory allocation {} of the {limit} this \
         device allows at once (maxMemoryAllocationCount), and every KV cache buffer takes its \
         own. Lower --parallel or INFR_KV_SLOTS (each slot allocates its own KV buffers), or run \
         a model with fewer layers.",
        live + 1,
    )))
}

/// Smallest device-local commitment the VRAM budget guard checks: an allocation of its own (every
/// KV buffer is one) below it is let through unasked, as is a pooled buffer that lands in a shared
/// block already open, which commits nothing; a pooled buffer that opens a block is checked for
/// the whole block. Public so a caller proving that an allocation set MUST be refused (the seam's
/// KV refuse rung) can count exactly the allocations the guard will see.
pub const VRAM_GUARD_MIN_ALLOC: u64 = 1 << 20;

/// Free bytes on the DEVICE-LOCAL heaps alone — what the UMA spill decision keys off (unlike
/// [`vram_info`]'s UMA figure, which spans every heap). Live VK_EXT_memory_budget when present, so
/// a device-local heap another process has filled reads as full here too; otherwise the heap size
/// minus this process's tracked device-local bytes (`device_used`; UMA-spilled bytes never touch
/// `device_used`, so they are correctly excluded).
fn device_local_room(s: &VulkanShared) -> u64 {
    let (mp, reading) = memory_reading(s);
    let (mut size, mut avail) = (0u64, 0u64);
    let heaps = &mp.memory_heaps[..mp.memory_heap_count as usize];
    for (i, heap) in heaps.iter().enumerate() {
        if heap.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL) {
            size += heap.size;
            if let Some(&(budget, usage)) = reading.get(i) {
                avail += heap_free(budget, usage, heap.size, heap_ceiling(s, i));
            }
        }
    }
    if s.has_mem_budget {
        avail
    } else {
        size.saturating_sub(s.device_used.load(Ordering::Relaxed))
    }
}

/// Human byte count for the budget guard's error, in the LARGEST unit that keeps a significant
/// digit. A fixed `{:.2} GiB` printed "0.00 GiB requested" for anything under ~5 MiB — a guard
/// error that reads as nonsense exactly when it fires on a small allocation (the last straw on a
/// budget the big tensors already filled).
fn fmt_bytes(b: u64) -> String {
    const KIB: u64 = 1 << 10;
    const MIB: u64 = 1 << 20;
    const GIB: u64 = 1 << 30;
    match b {
        b if b >= GIB => format!("{:.2} GiB", b as f64 / GIB as f64),
        b if b >= MIB => format!("{:.1} MiB", b as f64 / MIB as f64),
        b if b >= KIB => format!("{:.1} KiB", b as f64 / KIB as f64),
        b => format!("{b} B"),
    }
}

/// Byte span a device-local `vkCmdFillBuffer` must cover to fully zero-init (calloc contract) a
/// buffer whose LOGICAL size is `logical_size`. `vkCmdFillBuffer` requires a 4-byte-multiple size,
/// so round UP — the old `size / 4 * 4` truncation left the trailing 1-3 bytes of a
/// non-multiple-of-4 buffer holding recycled VRAM, violating `Backend::alloc`'s zero-init
/// guarantee. The backing buffer is CREATED at this same rounded size (see `make_buf_ex` /
/// `alloc_kv_host`), so the rounded fill stays in-bounds (`dstOffset + size <= buffer size`).
/// Identity for any 4-aligned size — every current tensor is 4-aligned, so the fill is byte-for-
/// byte what it was before this rounding existed.
fn fill_span(logical_size: usize) -> u64 {
    (logical_size as u64).next_multiple_of(4)
}

/// Human-readable Vulkan device class for the enumeration listing.
fn device_type_str(t: vk::PhysicalDeviceType) -> &'static str {
    match t {
        vk::PhysicalDeviceType::DISCRETE_GPU => "discrete",
        vk::PhysicalDeviceType::INTEGRATED_GPU => "integrated",
        vk::PhysicalDeviceType::VIRTUAL_GPU => "virtual",
        vk::PhysicalDeviceType::CPU => "cpu",
        _ => "other",
    }
}

/// `pd`'s `deviceUUID`, or `None` when it has none to compare: a Vulkan 1.0 device (no
/// `vkGetPhysicalDeviceProperties2` for it) or a driver reporting all zeros.
fn device_uuid(instance: &ash::Instance, pd: vk::PhysicalDevice) -> Option<[u8; vk::UUID_SIZE]> {
    let p = unsafe { instance.get_physical_device_properties(pd) };
    if p.api_version < vk::API_VERSION_1_1 {
        return None;
    }
    let mut id = vk::PhysicalDeviceIDProperties::default();
    {
        let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut id);
        unsafe { instance.get_physical_device_properties2(pd, &mut p2) };
    }
    Some(id.device_uuid).filter(|u| u.iter().any(|&b| b != 0))
}

/// The indices of `uuids` to keep: the first entry for each UUID, and every entry without one.
fn distinct_devices(uuids: &[Option<[u8; vk::UUID_SIZE]>]) -> Vec<usize> {
    let mut seen = Vec::new();
    (0..uuids.len())
        .filter(|&i| match uuids[i] {
            Some(u) if seen.contains(&u) => false,
            Some(u) => {
                seen.push(u);
                true
            }
            None => true,
        })
        .collect()
}

/// The indices of a raw enumeration that make up the `VulkanN` list: every GPU once
/// ([`distinct_devices`]), in enumeration order, without the CPU devices (llvmpipe, lavapipe).
/// The backend refuses those anyway, and listing them gave a CPU rasterizer an index that a
/// vanished GPU's request could fall onto. llama.cpp leaves them out too.
fn listed_devices(raw: &[DeviceId]) -> Vec<usize> {
    let gpus: Vec<usize> = (0..raw.len())
        .filter(|&i| raw[i].kind != vk::PhysicalDeviceType::CPU)
        .collect();
    let uuids: Vec<_> = gpus.iter().map(|&i| raw[i].uuid).collect();
    distinct_devices(&uuids)
        .into_iter()
        .map(|k| gpus[k])
        .collect()
}

/// A physical device as seen by [`VulkanBackend::enumerate_devices`]. `index` is the `VulkanN` /
/// `INFR_DEV` / [`VulkanBackend::new_on`] handle. The `external_memory*` flags report whether the
/// device could, in principle, participate in a host-less GPU↔GPU transfer (dma-buf / fd import) —
/// the P2P feasibility signal for the multi-GPU campaign; they do NOT imply a P2P path is wired.
#[derive(Debug, Clone)]
pub struct DeviceInfo {
    pub index: usize,
    pub name: String,
    pub device_type: &'static str,
    pub integrated: bool,
    /// Sum of DEVICE_LOCAL heap sizes (a UMA part reports its GTT-backed heap here).
    pub vram_bytes: u64,
    /// True for the device `VulkanBackend::new()` would bind today (INFR_DEV, else discrete, else 0).
    pub is_default_pick: bool,
    /// The memory a backend on this device budgets against under `kernels.vulkan.vram_limit`
    /// (`INFR_VRAM_LIMIT`), and the device's own figure it caps — the device-local heaps on a
    /// discrete device, every heap on an integrated one (see `vram_info`). `None` when no limit is
    /// set or it is at or above the device's figure.
    pub vram_limit: Option<(u64, u64)>,
    pub external_memory: bool,
    pub external_memory_fd: bool,
    pub external_memory_dma_buf: bool,
    /// `device.llc_bytes` as far as a listing can tell without opening the device: a setting, a
    /// table row or a kept measurement, else not measured yet ([`LlcFigure`]).
    pub llc: LlcFigure,
}

/// Copy `src` into a persistently-mapped destination, in PARALLEL for large buffers.
///
/// For a ReBAR weight the destination is write-combined VRAM across PCIe, where a single core
/// cannot saturate the link (measured ~8.8 GB/s single-threaded on a 7900 XTX / PCIe 4.0 x16).
/// Splitting the copy across cores lets several write-combine streams be in flight at once. Small
/// buffers copy inline — below the threshold the rayon fork/join costs more than it saves.
fn copy_to_mapped(src: &[u8], dst: *mut u8) {
    /// Below this, a plain memcpy beats paying for fork/join.
    const PAR_MIN: usize = 4 * 1024 * 1024;
    /// Chunk per task: big enough to amortize scheduling, small enough to spread over cores.
    const PAR_CHUNK: usize = 2 * 1024 * 1024;

    if src.len() < PAR_MIN {
        unsafe { std::ptr::copy_nonoverlapping(src.as_ptr(), dst, src.len()) };
        return;
    }
    // `dst` is valid for `src.len()` bytes and the chunks are disjoint, so the per-chunk raw
    // writes never alias. `usize` is carried across the thread boundary because `*mut u8` is
    // not `Send`.
    let base = dst as usize;
    src.par_chunks(PAR_CHUNK).enumerate().for_each(|(i, c)| {
        let off = i * PAR_CHUNK;
        unsafe { std::ptr::copy_nonoverlapping(c.as_ptr(), (base + off) as *mut u8, c.len()) };
    });
}

/// A ring of REUSED, fixed-size staging buffers — the weight-upload path on every device.
///
/// The old path allocated a fresh DEDICATED staging buffer as large as each tensor, memcpy'd into
/// it, submitted a copy, then `vkQueueWaitIdle`'d and freed it — per tensor. That serialized the
/// host memcpy against the DMA and paid an allocate/submit/stall/free cycle 443 times.
///
/// Here the ring is allocated ONCE per load. Big tensors are chunked across slots, and each slot
/// carries its own command buffer + fence, so while slot N's DMA is in flight the host is already
/// memcpy'ing into slot N+1 — the copy engine and the CPU overlap instead of taking turns. A slot
/// is only waited on when it is reused (its fence), never after every tensor. That overlap is the
/// whole point: it hides the PCIe crossing behind a full-speed system-RAM memcpy.
struct StagingRing {
    /// Fixed-size host-visible staging slots (`RING_SLOTS` × `RING_SLOT_BYTES`).
    bufs: Vec<VkBuffer>,
    cmds: Vec<vk::CommandBuffer>,
    fences: Vec<vk::Fence>,
    /// Whether slot `i` has work in flight that its fence must be waited on before reuse.
    busy: Vec<bool>,
    next: usize,
}

/// Staging-ring geometry: enough slots to keep the copy engine fed while the host fills the next.
const RING_SLOTS: usize = 4;
const RING_SLOT_BYTES: usize = 32 * 1024 * 1024;

/// Where the weight-load staging ring's slots are allocated, as `memory.staging_ring` resolves for
/// a device ([`resolve_ring_placement`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RingPlacement {
    /// `Location::CpuToGpu`: the device-local host-visible heap (the BAR) where the slots
    /// fit it, else system memory.
    Bar,
    /// Host-visible system memory outside device-local memory ([`system_ring_type`]), which no
    /// counted heap holds.
    System,
}

/// The placement `memory.staging_ring` (`setting`) gives a device. `lowers_budget` is
/// [`staging_heap_lowers_budget_from`] and the guard's price for the ring doubles
/// ([`VulkanBackend::staging_ring_doubled`]); `has_system_type` is whether the device has a memory
/// type for [`RingPlacement::System`]. `Auto` takes system memory only where the driver lowers
/// the staging heap's budget and the device has such a type, so a device without one keeps the BAR
/// ring it loads with today; `System` is taken as asked, and the load fails naming the setting
/// where there is no type.
fn resolve_ring_placement(
    setting: tuning::StagingRing,
    lowers_budget: bool,
    has_system_type: bool,
) -> RingPlacement {
    match setting {
        tuning::StagingRing::Bar => RingPlacement::Bar,
        tuning::StagingRing::System => RingPlacement::System,
        tuning::StagingRing::Auto if lowers_budget && has_system_type => RingPlacement::System,
        tuning::StagingRing::Auto => RingPlacement::Bar,
    }
}

/// The memory type the system-placed ring's slots go in: host-visible and host-coherent, in a
/// heap and a type that are not device-local, and not one of the AMD-only coherent or uncached
/// types (they need `deviceCoherentMemory`, which the backend does not enable). The first type
/// without `HOST_CACHED` is preferred, the write-combined one the CPU fills fastest; a device that
/// offers only a cached type gets that one. `type_bits` is what a storage buffer accepts.
fn system_ring_type(mp: &vk::PhysicalDeviceMemoryProperties, type_bits: u32) -> Option<u32> {
    use vk::MemoryPropertyFlags as F;
    let amd = F::DEVICE_COHERENT_AMD | F::DEVICE_UNCACHED_AMD;
    let pick = |avoid: F| {
        (0..mp.memory_type_count).find(|&i| {
            let t = mp.memory_types[i as usize];
            let heap = mp.memory_heaps[t.heap_index as usize];
            type_bits & (1 << i) != 0
                && host_mappable(t.property_flags)
                && !t.property_flags.intersects(F::DEVICE_LOCAL | amd | avoid)
                && !heap.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL)
        })
    };
    pick(F::HOST_CACHED).or_else(|| pick(F::empty()))
}

// ── resident-BDA weight arena ──────────────────────────────────────────────────
//
// Allocation-side plumbing for resident weights: they live in big BDA arena blocks addressed by
// 64-bit device address — the same `bufferDeviceAddress` scheme the paged-MoE/dense-streaming
// kernels already read weights through (see `pager.rs`, `alloc_arena_bda`), applied to the RESIDENT
// path. This is the ONLY weight path: every `BufferUsage::Weights` alloc routes through here (see
// `make_alloc`).

/// Byte alignment for resident-BDA weight sub-tensors within a block. Sub-tensors share one buffer
/// object rather than getting their own `VkMemoryRequirements`, so this is a fixed constant rather
/// than a probed one — 256 comfortably covers every access width a weight-reading shader uses (the
/// widest today is a 16-byte vec4 load) with headroom to spare for future wider kernels.
const BDA_WEIGHT_ALIGN: u64 = 256;

/// Minimum size for a resident-BDA arena block (see [`VulkanBackend::bda_weight_alloc`]). Blocks
/// are opened ON DEMAND — one per call that outgrows the current block's remainder — so without a
/// floor a run of small tensors would each pay for a separate dedicated `vkAllocateMemory`. Reuses
/// [`ARENA_OVERFLOW_BLOCK`]'s size: the same "big enough to amortize, small enough not to waste"
/// reasoning applies unchanged.
const BDA_BLOCK_MIN: u64 = ARENA_OVERFLOW_BLOCK;

/// Upper bound on ONE resident-BDA addressing unit's byte size (see [`BdaWeightArena`]'s addressing
/// invariant). The 64-bit promotion protects the arena/expert BASE, but a tensor's (or a per-expert
/// slice's) intra-unit byte offsets ride u32 push-constants / u32 in-kernel indices — a unit >= 4
/// GiB truncates into a coherent-but-wrong pointer. This is also `maxStorageBufferRange` on RADV,
/// the cap on the sub-range a `vkb` descriptor can bind. Enforced today by model reality; a single
/// >4 GiB tensor would need a wider addressing scheme, not just a bigger allocation.
const BDA_ADDRESSING_UNIT_MAX: u64 = 1 << 32;

/// Keepalive + addressing info for one [`BdaWeightArena`] block: a single dedicated
/// `bufferDeviceAddress` buffer (exactly what [`VulkanBackend::alloc_arena_bda`] builds) that
/// resident weight tensors bump-allocate BYTE RANGES within, never separate buffer objects (see
/// [`Backing::BdaSub`]). Held behind an `Arc` so a sub-tensor's `VkBuffer` can keep the block (and
/// therefore its memory and buffer handle) alive without owning it: the block is destroyed by
/// `buf`'s own `Drop` exactly once, when the last `Arc` clone — the arena's own plus every live
/// sub-tensor's — goes away. Never stored directly on `VulkanShared` (see
/// `VulkanBackend::bda_weight_arena`'s doc for why: `buf` holds an `Arc<VulkanShared>` clone, so
/// that would form a reference cycle and leak the whole device, exactly the bug
/// `backend_drop_frees_device_after_moe_pager` guards against for `moe_pager`/`dense_pager`).
struct BdaBlockHandle {
    /// The whole block's buffer: a `force_dedicated`, `device_address` allocation
    /// (`Backing::Pooled`), built by `make_buf_ex` exactly like `alloc_arena_bda`'s paged-MoE arena.
    buf: VkBuffer,
    /// `vkGetBufferDeviceAddress(buf.buffer)` — this block's byte-0 device address. A sub-tensor's
    /// `Buffer::device_addr` is `base_addr + sub_offset`.
    base_addr: u64,
}

/// How a resident weight load is charged against the device's budget beyond its tensors' bytes,
/// from [`VulkanBackend::weight_load_cost`]. The arena rounds each upload up to `align` and places
/// it first-fit in a block; an upload of at least `block_min` bytes gets a block of exactly its
/// size, and a smaller one shares blocks of `block_min` bytes, so the blocks the small uploads open
/// are never fewer than their rounded total divided by `block_min`, rounded up.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WeightLoadCost {
    /// The byte alignment of every upload within its block.
    pub align: u64,
    /// The size of a block opened by an upload smaller than it.
    pub block_min: u64,
    /// The upload staging ring's bytes where the memory it is allocated in counts against the
    /// budget [`VulkanBackend::vram`] reports, else `0`. It is allocated at the first weight upload
    /// and freed when the weight-load scope (`Backend::weight_progress`) ends. Priced at what the
    /// guard charges for it ([`staging_ring_price_from`]), which is twice the ring's bytes where
    /// the budget the guard reads for its heap is below the heap's size.
    pub staging: u64,
}

/// Largest `Location::CpuToGpu` (`BufferUsage::Staging`) allocation that lands on a heap
/// counted by `vram_info`.
///
/// Unified-memory devices count every heap, so any staging allocation is charged (`u64::MAX`).
/// On a discrete card the pool (`heapr_vulkan::allocate`, with gpu-allocator 0.28's choice) places
/// a `CpuToGpu` request in the FIRST memory type carrying
/// `HOST_VISIBLE | HOST_COHERENT | DEVICE_LOCAL` unconditionally (without inspecting heap sizes),
/// refuses `size > memory_heaps[heap_index].size` for it without asking the driver, and retries the
/// refusal in the first `HOST_VISIBLE | HOST_COHERENT` type, system RAM (not counted by
/// `vram_info`, e.g. a 256 MiB pager ring on a 246 MiB non-ReBAR BAR). A request that fits the
/// heap stays in it: the block it takes is capped at the heap, so even a heap under the block
/// schedule's first block holds it. A request bigger than the fallback's heap too is refused as
/// too big for it, and nothing is allocated or counted. Returns `0` when no
/// `DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT` type exists.
fn staging_vram_cap_from(unified_memory: bool, types: &[(vk::MemoryPropertyFlags, u64)]) -> u64 {
    if unified_memory {
        return u64::MAX;
    }
    let staging_type = vk::MemoryPropertyFlags::HOST_VISIBLE
        | vk::MemoryPropertyFlags::HOST_COHERENT
        | vk::MemoryPropertyFlags::DEVICE_LOCAL;
    types
        .iter()
        .find(|&&(flags, _)| flags.contains(staging_type))
        .map_or(0, |&(_, heap_size)| heap_size)
}

/// How many bytes of a `bytes`-sized `BufferUsage::Staging` (`Location::CpuToGpu`)
/// allocation count against [`VulkanBackend::vram`] given its BAR / staging capacity `cap`.
fn staging_vram_bytes_from(cap: u64, bytes: u64) -> u64 {
    if bytes <= cap {
        bytes
    } else {
        0
    }
}

/// Counted VRAM bytes of the weight-load ring at `placement` given a BAR / staging capacity `cap`:
/// what its geometry takes of `cap` in the BAR; in system memory none on a discrete device, but
/// the whole ring on a unified-memory one (`unified`), where the guard counts every heap.
fn weight_ring_counted_bytes(placement: RingPlacement, cap: u64, unified: bool) -> u64 {
    match placement {
        RingPlacement::System if !unified => 0,
        RingPlacement::System => RING_SLOTS as u64 * RING_SLOT_BYTES as u64,
        RingPlacement::Bar => {
            staging_ring_vram_bytes_from(cap, RING_SLOTS as u64, RING_SLOT_BYTES as u64)
        }
    }
}

/// Counted VRAM bytes of a multi-slot staging ring (`slots` separate `slot_bytes` `CpuToGpu`
/// buffers, as `make_staging_ring` allocates) given a BAR / staging capacity `cap`.
fn staging_ring_vram_bytes_from(cap: u64, slots: u64, slot_bytes: u64) -> u64 {
    if slot_bytes == 0 {
        return 0;
    }
    (cap / slot_bytes).min(slots).saturating_mul(slot_bytes)
}

/// Whether the budget the guard reads ([`heap_budget`]) for a separate small device-local staging
/// heap is below that heap's own size, from the device's memory properties, one
/// `VK_EXT_memory_budget` reading and the ceilings the guard holds its readings at (`ceiling` is
/// [`heap_ceiling`]).
///
/// The heap is the one the first `HOST_VISIBLE | HOST_COHERENT | DEVICE_LOCAL` memory type is in:
/// the type the pool places a `CpuToGpu` staging allocation on, the same one
/// [`staging_vram_cap_from`] sizes. `false` when the device has no such type, when that heap is
/// the card's own main VRAM heap (`size >= largest_local`, i.e. ReBAR — desktop VRAM usage always
/// puts `heapBudget < heap.size` there without double-charging the ring), or when the reading has
/// no heap for it (a device without the extension).
fn staging_heap_budget_below_size_from(
    mp: &vk::PhysicalDeviceMemoryProperties,
    reading: &[(u64, u64)],
    ceiling: impl Fn(usize) -> Option<u64>,
) -> bool {
    let staging = vk::MemoryPropertyFlags::HOST_VISIBLE
        | vk::MemoryPropertyFlags::HOST_COHERENT
        | vk::MemoryPropertyFlags::DEVICE_LOCAL;
    let Some(ty) = (0..mp.memory_type_count as usize)
        .find(|&i| mp.memory_types[i].property_flags.contains(staging))
    else {
        return false;
    };
    let heap = mp.memory_types[ty].heap_index as usize;
    let largest_local = (0..mp.memory_heap_count as usize)
        .filter(|&h| {
            mp.memory_heaps[h]
                .flags
                .contains(vk::MemoryHeapFlags::DEVICE_LOCAL)
        })
        .map(|h| mp.memory_heaps[h].size)
        .max()
        .unwrap_or(0);
    if mp.memory_heaps[heap].size >= largest_local {
        return false;
    }
    reading
        .get(heap)
        .is_some_and(|&(budget, _)| heap_budget(budget, ceiling(heap)) < mp.memory_heaps[heap].size)
}

/// Whether the driver itself lowers the budget of a small staging heap, which is what the
/// MX550's driver (620.85.02) does and what `memory.staging_ring = auto` moves the ring for:
/// the heap the first `HOST_VISIBLE | HOST_COHERENT | DEVICE_LOCAL` type is in is a heap of its
/// own, smaller than the largest device-local heap (a BAR window, not the card's memory), and the
/// driver's RAW `heapBudget` for it, with no ceiling applied, is below its size. The ceilings the
/// guard holds its readings at (`memory.wddm_budget_pct` on Windows) are left out on purpose: under
/// WDDM they put every device-local heap's budget below its size whatever the driver does, which
/// says nothing about the ring. A staging type in the card's own heap (ReBAR) is never this case.
fn staging_heap_lowers_budget_from(
    mp: &vk::PhysicalDeviceMemoryProperties,
    reading: &[(u64, u64)],
) -> bool {
    staging_heap_budget_below_size_from(mp, reading, |_| None)
}

/// The device memory the upload staging a load copies through costs the room the guard reports:
/// the price of its `counted` bytes, which is what [`WeightLoadCost::staging`] carries for the
/// weight-load ring. The pager and dense-streaming rings are allocated on the same heap, so they
/// are priced by the same function.
///
/// The guard reads a heap's free figure as `min(heapBudget, ceiling) - heapUsage`, saturated at
/// zero. Where the budget is the whole heap it falls by what is allocated in it, so a ring costs
/// its own bytes. Where the driver reports the budget below the heap's size it also lowers the
/// budget by what is allocated there, so the figure falls by twice the ring's bytes while
/// `budget - usage` stays positive; twice the counted bytes is the upper bound on that fall, and
/// the MX550's reading is recorded in `docs/backlog.md` (`B-MX550-VRAM-RESERVES`).
///
/// Where the ceiling binds (`memory.wddm_budget_pct` of a separate small staging heap on Windows
/// WDDM — ReBAR main VRAM heaps are excluded by the `size < largest_local` guard in
/// `staging_heap_budget_below_size_from`) the budget the guard reads is below the heap's size
/// whatever the driver does with the ring, so the price doubles there too. That is an
/// over-reservation of about one ring's bytes (a little more where the ring is a fraction of the
/// grant), and it is the direction a fit can afford: over-pricing refuses a load the device might
/// have taken, where under-pricing plans into room the guard does not have and strands the load
/// mid-way.
pub fn staging_ring_price_from(counted: u64, budget_below_size: bool) -> u64 {
    if budget_below_size {
        counted.saturating_mul(2)
    } else {
        counted
    }
}

/// Counted VRAM bytes of a `bytes`-sized upload staging ring at `cap` (`staging_vram_bytes_from`)
/// at the price the guard charges for it ([`staging_ring_price_from`]): the seam's pager and
/// dense-streaming rings and the weight-load ring all read this one rule.
pub fn staging_ring_charge_from(cap: u64, bytes: u64, budget_below_size: bool) -> u64 {
    staging_ring_price_from(staging_vram_bytes_from(cap, bytes), budget_below_size)
}

/// One [`BdaWeightArena`] block: the shared keepalive handle plus its live bump cursor. Split apart
/// from `BdaBlockHandle` so the cursor can be mutated (behind `VulkanBackend::bda_weight_arena`'s
/// `Mutex`) while sub-tensors hold their own `Arc` clone of the handle without needing `&mut`
/// through it.
struct BdaArenaBlock {
    handle: Arc<BdaBlockHandle>,
    /// This block's total capacity in bytes (`<= max_mem_alloc_size`).
    size: u64,
    /// Next free byte offset (pre-alignment). Monotonic — sub-tensors are never freed individually.
    cursor: u64,
}

/// The resident-weight sub-allocator (the ONLY weight path — see `make_alloc`). Blocks are created
/// ON DEMAND as `bda_weight_alloc` calls outgrow the current block; this is pure allocation/upload
/// plumbing and doesn't thread a loader's total through this path, so an up-front-sized version can
/// be layered on the same block/bump primitives later. Each block is capped at `max_mem_alloc_size`
/// (a whole multi-GiB model can't be one `vkAllocateMemory`); a tensor never straddles a block
/// boundary — one that doesn't fit the current block's remainder opens a fresh one.
///
/// Sub-tensors CAN be bound as descriptors (unlike the paged-MoE/dense-streaming `alloc_arena_bda`
/// blocks, which are only ever read by device address): `recorder::Recorder::vkb` binds each
/// sub-tensor's own `(sub_offset, range)` rather than the whole block's `(0, WHOLE_SIZE)`, which is
/// what makes it safe for the small unforked weight consumers (norm gammas, biases, rope tables)
/// that have no `-DSTREAMED` twin to read this arena the same way they'd read any ordinary buffer.
///
/// Addressing invariant (audited): the 64-bit promotion protects the arena/expert BASE; intra-tensor
/// offsets remain u32 — each addressing unit (one dense tensor / one per-expert slice) must stay
/// < 4 Gi elements and < 4 GiB bytes; enforced today by model reality, revisit for >4 GiB single
/// tensors.
#[derive(Default)]
struct BdaWeightArena {
    blocks: Vec<BdaArenaBlock>,
}

// ── VulkanBackend ─────────────────────────────────────────────────────────────

/// RoPE frequency tables on the device, keyed by `(theta.to_bits(), rope_dim)`, the only inputs a
/// table depends on (a per-pair divisor is applied per angle, not baked in).
type RopeFreqTables = HashMap<(u32, usize), Arc<dyn Buffer>>;

/// Vulkan device + allocator + pipeline cache.
pub struct VulkanBackend {
    // NOTE: `moe_pager` is declared before `shared` so the session's buffers are freed first on
    // drop (each holds its own `Arc<VulkanShared>` clone, so the device outlives them either way).
    /// Paged MoE expert cache (see `pager::MoePagerSession`) — `Some` only when the loaded model's
    /// expert banks don't fit VRAM and the seam's placement policy chose paging over the legacy
    /// host-visible split (see `infr-llama`'s `generate_dense_vulkan_session`). `None` is the
    /// overwhelming common case (fits resident) and costs nothing beyond one `Mutex` lock check
    /// per `Backend::moe_paged` call.
    ///
    /// Owned by the BACKEND handle, NOT `VulkanShared`: the session's arena/LUT/ring buffers each
    /// hold an `Arc<VulkanShared>` clone, so parking the session on `VulkanShared` formed an Arc
    /// CYCLE — the shared state (device, allocator, weight arena, the pager arenas themselves:
    /// ~23 GiB after a Scout load) never dropped until process exit, and every LATER model load
    /// in the same process hit the VRAM budget guard with "N GiB already in use" (the
    /// `cpu_backend` gpu_ test-suite flake; see `backend_drop_frees_device_after_moe_pager`).
    /// The session still lives exactly as long as a loaded paged model can be generated with:
    /// `infr-llama`'s sessions own the `VulkanBackend`, and a new backend is a new device whose
    /// buffers couldn't read the old session anyway.
    moe_pager: crate::pager::MoePagerCell,
    /// Dense layer-streaming cache (see `pager::DensePagerSession`) — `Some` only when the loaded
    /// DENSE model's per-layer weights don't fit VRAM and the seam's placement chose streaming.
    /// Same drop-ordering/ownership story as `moe_pager` (declared before `shared` so its
    /// arena/ring buffers free first; owned by the backend HANDLE, never `VulkanShared` — the Arc
    /// cycle lesson on `moe_pager`'s doc applies unchanged).
    dense_pager: crate::pager::DensePagerCell,
    /// Resident-weight sub-allocator (see [`BdaWeightArena`]) — `None` until the first weight alloc;
    /// `make_alloc` routes every `BufferUsage::Weights` here (the sole weight path).
    ///
    /// Same drop-ordering/ownership story as `moe_pager`/`dense_pager` above and for the identical
    /// reason: each block's `BdaBlockHandle::buf` holds its own `Arc<VulkanShared>` clone, so
    /// parking this arena ON `VulkanShared` would form the same reference cycle that leaked the
    /// whole device for a paged-MoE session before `moe_pager` was moved off it — see
    /// `backend_drop_frees_device_after_moe_pager`.
    bda_weight_arena: Mutex<Option<BdaWeightArena>>,
    /// The native EXL3 path's `W_hat` scratch (see [`VulkanBackend::provision_exl3_scratch`]):
    /// one device-address buffer shared by every multi-row trellis linear, provisioned at compile,
    /// grown when a graph needs more and otherwise reused. Owned by the backend handle, not
    /// `VulkanShared`, for the reason `bda_weight_arena` gives.
    exl3_scratch: Mutex<Option<std::sync::Arc<dyn Buffer>>>,
    /// Resident replacements for paged MoE expert banks (plan 14, slices A/P): a paged
    /// placeholder's identity -> the owned `Weights` buffer that now holds its layer's bytes (see
    /// `pager::WeightAliases` and [`Self::promote_moe_layer`]). Empty for every run that never
    /// promotes a layer: [`Self::weight_aliases`] takes one uncontended read lock per forward and
    /// hands the adapter `None`, which costs one branch per resolved tensor and no lock per
    /// dispatch.
    ///
    /// Same drop-ordering/ownership story as `moe_pager`/`bda_weight_arena` above: each alias is a
    /// BDA sub-tensor whose block holds an `Arc<VulkanShared>` clone, so it must be dropped before
    /// `shared` (declared last) or the backend leaks the device.
    weight_aliases: std::sync::RwLock<crate::pager::WeightAliases>,
    /// The expert layers still served by `moe_pager`, in layer order: `(placeholder identities,
    /// resident bytes)` per layer (plan 14 Q). Recorded by the seam's weight-load closure
    /// ([`Self::note_paged_layer`]) beside `register_paged_expert`, and removed by a successful
    /// [`Self::promote_moe_layer`], so the safe-point policy's "next un-promoted layer" is the
    /// first entry — a small map read, never a scan of the tensor set. Empty whenever nothing is
    /// paged, and cleared when a pager session is installed.
    moe_paged_layers: Mutex<Vec<(Vec<usize>, u64)>>,
    /// Placeholder for kernel bindings an op leaves unused — see [`Self::unused_binding`].
    unused_binding: OnceLock<Box<dyn Buffer>>,
    /// RoPE frequency tables on the device — see [`Self::rope_freq_table`].
    rope_freq_tables: Mutex<RopeFreqTables>,
    /// The engine configuration this backend reads its knobs from — one value, held for the
    /// backend's whole life, borrowed (never cloned) at every read site.
    ///
    /// Handed in by [`VulkanBackend::new_with`]; the `Config::load_from_env()` bridge that
    /// used to build it inside `new_selected` is GONE. `infr-cli` resolves the four layers once in
    /// `main()` and the `Arc` reaches here through the seam, so nothing on the production path
    /// crosses this boundary through the environment. The env-only [`VulkanBackend::new`] entry
    /// point remains for this crate's own GPU tests and for external library callers.
    cfg: Arc<Config>,
    shared: Arc<VulkanShared>,
}

impl Drop for VulkanBackend {
    fn drop(&mut self) {
        // The last `prof.vram` checkpoint, while the backend's own arenas and pagers still hold
        // their memory: whatever the session freed before this is already out of the figures.
        if self.cfg.prof.vram {
            vram_checkpoint(&self.shared, "end of run", true);
        }
    }
}

/// One Vulkan memory heap's size, device-local flag, and optional `(budget, usage)` reading.
#[derive(Clone, Copy)]
struct HeapSnapshot {
    size: u64,
    device_local: bool,
    reading: Option<(u64, u64)>,
}

/// Whether the allocation guard counts a heap: every heap on unified memory, the device-local
/// heaps alone on a discrete card (see [`vram_info`]). Every reading that has to agree with the
/// guard (`vram_info_from`'s sums, [`VulkanShared::release_recycled`]'s wait) selects heaps
/// through it.
fn heap_counted(uma: bool, device_local: bool) -> bool {
    uma || device_local
}

/// Pure helper for [`vram_info`]: combines per-heap [`HeapSnapshot`] readings with an optional
/// [`BudgetCeiling`] and `vram_limit`.
///
/// - [`BudgetCeiling::AnvTracked`]: ceiling is applied before [`VramInfo::capped`] so ANV's
///   growing budget does not hide this process's usage.
/// - [`BudgetCeiling::WddmPhysical`]: [`VramInfo::capped`] runs on the raw driver reading so a
///   small `vram_limit` sees real driver usage instead of treating the WDDM headroom as
///   already-used VRAM; `available` is then clamped to the `memory.wddm_budget_pct` physical
///   ceiling when `apply_ceiling` is true.
fn vram_info_from(
    heaps: &[HeapSnapshot],
    live: bool,
    uma: bool,
    apply_ceiling: bool,
    budget_ceiling: Option<&BudgetCeiling>,
    vram_limit: Option<SizeSpec>,
) -> VramInfo {
    let mut total = 0u64;
    let mut driver_avail = 0u64;
    let mut held_avail = 0u64;
    for (i, heap) in heaps.iter().enumerate() {
        if heap_counted(uma, heap.device_local) {
            total += heap.size;
            let (raw_free, capped_free) = match heap.reading {
                Some((budget, usage)) => {
                    let raw = heap_free(budget, usage, heap.size, None);
                    let ceil = apply_ceiling
                        .then(|| budget_ceiling.and_then(|c| c.ceilings().get(i).copied()))
                        .flatten();
                    (raw, heap_free(budget, usage, heap.size, ceil))
                }
                None => (heap.size, heap.size),
            };
            driver_avail += raw_free;
            held_avail += capped_free;
        }
    }
    match (apply_ceiling, budget_ceiling) {
        (true, Some(BudgetCeiling::WddmPhysical(_))) => {
            let mut info = VramInfo {
                total,
                available: driver_avail,
                live,
                uma,
                ..VramInfo::default()
            }
            .capped(vram_limit);
            info.available = info.available.min(held_avail);
            info
        }
        _ => VramInfo {
            total,
            available: held_avail,
            live,
            uma,
            ..VramInfo::default()
        }
        .capped(vram_limit),
    }
}

/// Device memory info for a backend's shared state — the body of [`VulkanBackend::vram`],
/// factored out so scopes that only hold the `Arc<VulkanShared>` (e.g. [`prof_vram_session_init`]
/// and [`VulkanShared::drain_staging_ring`]) can read it too.
///
/// WHICH HEAPS COUNT — the whole point of this function, and the difference between refusing a
/// model the box could run and TDR-ing one it could not:
///
/// DISCRETE card — device-local heaps ONLY. The other heap is host RAM reachable over PCIe (GTT).
/// It is NOT capacity: RADV happily accepts a device-local allocation past the VRAM heap's size and
/// quietly spills the excess into GTT — MEASURED on a 7900 XTX, where a 41 GiB run of 1 GiB
/// device-local allocations succeeded and landed as `mem_info_vram_used` 23.08 GiB +
/// `mem_info_gtt_used` 18.01 GiB. Every byte on the GTT side is then read across PCIe at a fraction
/// of VRAM bandwidth. Counting it would turn a clean load error into a mysteriously slow model, so
/// the guard budgets device-local alone. THIS IS THE PRE-EXISTING BEHAVIOR AND MUST NOT CHANGE.
///
/// UNIFIED-MEMORY part (an APU — see [`Capabilities::unified_memory`]) — ALL heaps. There is no
/// VRAM here to spill out of; both heaps are the same DDR, and for capacity the driver's split
/// between them is bookkeeping, not physics. How fast each heap reads is the driver's: the AMD
/// Windows driver reads its host-visible types at a fraction of its device-local one
/// (`docs/perf/vulkan-uma-memory.md`), and no read bandwidth was measured under RADV. MEASURED on
/// RADV RAPHAEL_MENDOCINO: it advertises a 21.47 GiB "DEVICE_LOCAL" heap and a 10.73 GiB
/// host-visible one, which sum to EXACTLY `mem_info_vram_total` (2 GiB carveout) +
/// `mem_info_gtt_total` (30.20 GiB) — RADV synthesizes the device-local heap as 2/3 of (carveout +
/// GTT). The same 41 GiB device-local probe on that device landed as `mem_info_gtt_used` 30.01 GiB
/// and `mem_info_vram_used` 1.03 GiB: the "device-local" heap IS system RAM through the GART, and
/// the 2 GiB carveout is not where the weights go. So the honest capacity is the SUM of the heaps,
/// and budgeting against the device-local slice alone refuses models (gemma-4-31B UD-Q5_K_XL: 20.37
/// GiB of weights against a 21.22 GiB budget) that fit the machine with room to spare.
///
/// Counting the overflow heap is only half of it — `probe_uma_overflow_type` is what lets bytes
/// actually LAND there once the device-local heap is full. Above the summed budget the failure mode
/// is the same on both classes (the driver oversubscribes and starts evicting), which is why the
/// guard exists at all — it just now guards the right number on each.
///
/// `apply_ceiling` selects the device's budget ceiling ([`VulkanShared::budget_ceiling`]), as every
/// admission and sizing decision does; without it the snapshot is the driver's reading as it is.
fn vram_info(s: &VulkanShared, apply_ceiling: bool) -> VramInfo {
    vram_info_with_limit(s, apply_ceiling, s.vram_limit)
}

/// [`vram_info`] with an explicit `vram_limit` override (`None` ignores `s.vram_limit`).
fn vram_info_with_limit(
    s: &VulkanShared,
    apply_ceiling: bool,
    vram_limit: Option<SizeSpec>,
) -> VramInfo {
    let (mp, reading) = memory_reading(s);
    let uma = s.caps.unified_memory;
    // The two reserves this backend resolved from its tuning, carried on every snapshot it hands
    // out (the pure `vram_info_from` has no tuning of its own, so it fills only the generics).
    let (guard_headroom, post_kv_reserve) = (
        u64::from(s.tuning.guard_headroom_mib) << 20,
        u64::from(s.tuning.post_kv_reserve_mib) << 20,
    );

    // Discrete: device-local heaps only. UMA: every heap (they are one pool of DDR). The live
    // VK_EXT_memory_budget figure is used on BOTH — it is what accounts for other processes, and
    // on a shared-memory part that matters more, not less: a second infr holding 21 GiB of the
    // same DDR is exactly the thing a UMA guard must see.
    let heaps: Vec<HeapSnapshot> = mp.memory_heaps[..mp.memory_heap_count as usize]
        .iter()
        .enumerate()
        .map(|(i, heap)| HeapSnapshot {
            size: heap.size,
            device_local: heap.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL),
            reading: reading.get(i).copied(),
        })
        .collect();
    let ceiling = s.budget_ceiling.get().and_then(Option::as_ref);
    VramInfo {
        guard_headroom,
        post_kv_reserve,
        weight_overhead_bp: s.tuning.weight_overhead_bp,
        ..vram_info_from(
            &heaps,
            s.has_mem_budget,
            uma,
            apply_ceiling,
            ceiling,
            vram_limit,
        )
    }
}

/// Raw live driver availability (`budget - usage`) on counted heaps with neither the backend's
/// budget ceiling (`apply_ceiling = false`) nor `vram_limit` (`None`) applied.
///
/// Both clamps must stay off here: a tight `INFR_VRAM_LIMIT` saturating `available` at `0` would
/// hide a post-free reclaim, and on Mesa ANV (`BudgetCeiling::AnvTracked`), raw `heapBudget` sits
/// above `ceiling` while the staging ring is live — clamping `before` down to `ceiling` makes the
/// transient `-128 MiB` dip on `drop(ring)` look like an immediate fake rise equal to
/// `raw_budget - ceiling`, exiting [`wait_for_reclaim`] before `i915` reclaims the freed pages.
fn uncapped_vram_avail(s: &VulkanShared) -> u64 {
    vram_info_with_limit(s, false, None).available
}

/// Polling cadence and cap for [`wait_for_reclaim`]: 2 ms per step, 100 ms cap.
const RECLAIM_POLL_INTERVAL: std::time::Duration = std::time::Duration::from_millis(2);
const RECLAIM_POLL_MAX_STEPS: usize = 50;

/// Wait until the driver's live `VK_EXT_memory_budget` availability reflects at least
/// fifteen-sixteenths of `counted_ring_bytes` freed since `before`, polling every
/// [`RECLAIM_POLL_INTERVAL`] up to [`RECLAIM_POLL_MAX_STEPS`] times.
///
/// The 15/16 threshold (120 MiB for a 128 MiB ring) is strictly above
/// `(RING_SLOTS - 1) / RING_SLOTS` (3/4 = 96 MiB for 4 x 32 MiB slots), so all four ring BOs must
/// reclaim before returning (on RADV / `amdgpu` async TTM reclaim, a 3/4 threshold exited with the
/// 4th 32 MiB slot still unreclaimed in `heapBudget`), while still tolerating up to 1/16 (8 MiB)
/// of concurrent desktop VRAM noise without stalling to the 100 ms timeout.
///
/// Drivers that update `VK_EXT_memory_budget` synchronously on `vkFreeMemory` (such as NVIDIA)
/// satisfy the check on the first read and return with zero sleeps. Drivers whose kernel BO
/// reclaim runs asynchronously on a workqueue (Intel Xe1 under Mesa ANV / `i915` UMA drops both
/// `heapUsage` and `heapBudget` at +0 ms and returns the freed `shmem` pages to `MemAvailable`
/// ~2 ms later; RADV / `amdgpu` TTM reclaim returns freed BOs asynchronously) settle before the
/// post-load context fit reads the room.
fn wait_for_reclaim(
    before: u64,
    counted_ring_bytes: u64,
    mut read_avail: impl FnMut() -> u64,
    mut sleep: impl FnMut(std::time::Duration),
) {
    let target = counted_ring_bytes * 15 / 16;
    if target == 0 {
        return;
    }
    for step in 0..=RECLAIM_POLL_MAX_STEPS {
        if read_avail().saturating_sub(before) >= target {
            return;
        }
        if step < RECLAIM_POLL_MAX_STEPS {
            sleep(RECLAIM_POLL_INTERVAL);
        }
    }
}

/// RAII scope for a weight-load progress bar (see [`VulkanBackend::weight_progress`]). While alive,
/// `BufferUsage::Weights` allocations advance the bar and staged uploads go through the staging
/// ring; on drop the ring is drained and freed, and the bar finishes and clears.
pub struct WeightProgress {
    shared: Arc<VulkanShared>,
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl Drop for WeightProgress {
    fn drop(&mut self) {
        // Drain the staging ring FIRST: its copies may still be in flight (we fence per slot
        // instead of stalling the queue per tensor), and the ring's slots are freed here.
        self.shared.drain_staging_ring();
        if let Some(pb) = self
            .shared
            .weight_pb
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take()
        {
            pb.finish_and_clear();
        }
    }
}

impl infr_core::backend::ProgressScope for WeightProgress {}

/// What the `prof.vram` checkpoints ([`vram_checkpoint`]) and per-forward samples
/// ([`vram_sample_forward`]) remember between lines: which of the once-only checkpoints have
/// logged, how many forwards were sampled, and the running maxima. Touched only with `prof.vram`
/// on.
#[derive(Default)]
struct VramCheckpoints {
    /// The first forward has logged (see [`ForwardClock::observe`]).
    forward: AtomicBool,
    /// Forwards sampled so far; a sample's index is its count at the time.
    forwards: AtomicU64,
    /// The highest figures any checkpoint or forward sample saw.
    peaks: Mutex<VramPeaks>,
}

/// Where a `prof.vram` reading was taken: a named checkpoint, or the `n`th forward sample.
#[derive(Clone, Copy)]
enum VramAt {
    Checkpoint(&'static str),
    Forward(u64),
}

impl std::fmt::Display for VramAt {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            VramAt::Checkpoint(at) => write!(f, "'{at}'"),
            VramAt::Forward(n) => write!(f, "forward {n}"),
        }
    }
}

/// The running maxima of [`VramCheckpoints`], each with where it was reached. A driver without
/// `VK_EXT_memory_budget` leaves `usage` and `untallied` empty.
#[derive(Default)]
struct VramPeaks {
    usage: Option<(u64, VramAt)>,
    device_used: Option<(u64, VramAt)>,
    /// `usage − device_used`.
    untallied: Option<(i64, VramAt)>,
}

impl VramPeaks {
    fn note(&mut self, usage: Option<u64>, device_used: u64, at: VramAt) {
        fn raise<T: PartialOrd + Copy>(peak: &mut Option<(T, VramAt)>, v: T, at: VramAt) {
            if peak.is_none_or(|(p, _)| v > p) {
                *peak = Some((v, at));
            }
        }
        raise(&mut self.device_used, device_used, at);
        if let Some(usage) = usage {
            raise(&mut self.usage, usage, at);
            raise(&mut self.untallied, usage as i64 - device_used as i64, at);
        }
    }
}

/// The heaps the guard counts ([`vram_info`]'s choice: device-local on a discrete card, every
/// heap on unified memory), read once: their memory properties, whether a heap is counted, their
/// total size and the driver's raw `VK_EXT_memory_budget` `(budget, usage)` summed over them
/// (`None` without the extension).
struct CountedHeaps {
    mp: vk::PhysicalDeviceMemoryProperties,
    counted: Vec<bool>,
    total: u64,
    reading: Option<(u64, u64)>,
}

impl CountedHeaps {
    fn read(s: &VulkanShared) -> Self {
        let (mp, reading) = memory_reading(s);
        let uma = s.caps.unified_memory;
        let counted: Vec<bool> = mp.memory_heaps[..mp.memory_heap_count as usize]
            .iter()
            .map(|h| heap_counted(uma, h.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL)))
            .collect();
        let on = |h: &usize| counted[*h];
        let total = (0..counted.len())
            .filter(on)
            .map(|h| mp.memory_heaps[h].size)
            .sum();
        let reading = (!reading.is_empty()).then(|| {
            (0..counted.len())
                .filter(on)
                .fold((0, 0), |(b, u), h| (b + reading[h].0, u + reading[h].1))
        });
        CountedHeaps {
            mp,
            counted,
            total,
            reading,
        }
    }

    /// Per memory type, by index, whether its heap is counted.
    fn counted_types(&self) -> Vec<bool> {
        self.mp.memory_types[..self.mp.memory_type_count as usize]
            .iter()
            .map(|t| self.counted[t.heap_index as usize])
            .collect()
    }
}

/// The counts `prof.vram` reads before and after a forward ([`VulkanShared::memory_counts`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct MemoryCounts {
    /// Live `VkDeviceMemory` objects.
    objects: u64,
    /// Blocks the pool has opened since it was made, live or not.
    opens: u64,
}

/// `run`'s result with `count()` read before and after it: how `prof.vram` brackets a forward.
fn vram_count_around<R, T>(count: impl Fn() -> T, run: impl FnOnce() -> R) -> (R, (T, T)) {
    let before = count();
    let out = run();
    (out, (before, count()))
}

/// The per-forward `prof.vram` line: forward `n` on `device`, with the live `VkDeviceMemory`
/// object count before and after it, the blocks the pool opened in between, and `empty_kept`, the
/// bytes of the device-local empty blocks the pool holds after it ([`pool::Pool::empty_bytes`]).
/// One fixed shape, so two builds' lines can be diffed.
fn vram_forward_line(
    n: u64,
    device: &str,
    (before, after): (MemoryCounts, MemoryCounts),
    empty_kept: u64,
) -> String {
    format!(
        "vram forward {n} on {device}: live memory objects {} -> {}, opened {}, empty kept \
         {:.1} MiB",
        before.objects,
        after.objects,
        after.opens - before.opens,
        empty_kept as f64 / (1u64 << 20) as f64
    )
}

/// One `prof.vram` sample after a forward's `Backend::execute` or `execute_chain` returns: both
/// wait for the forward's last submit to complete before returning, so the GPU work is done and
/// the driver's usage holds everything still allocated at that moment (the session's buffers,
/// pipelines and descriptor pools the forward built). Memory allocated and freed again within
/// the forward is gone by then and is not seen. Only raises the running maxima, which the
/// end-of-run line prints, and logs the forward's `vram forward` line ([`vram_forward_line`]) from
/// `counts`, the live memory object and block-open counts `(before, after)` around the forward
/// ([`vram_count_around`], which brackets only the backend's `execute` call).
/// Counted per call on this device: a multi-device backend calls each rank's `execute` once per
/// segment of its forward, so there `n` counts segments, not forwards.
fn vram_sample_forward(s: &VulkanShared, counts: (MemoryCounts, MemoryCounts)) {
    let n = s.vram_checkpoints.forwards.fetch_add(1, Ordering::Relaxed) + 1;
    tracing::info!(
        "{}",
        vram_forward_line(n, &s.caps.name, counts, s.pool.empty_bytes())
    );
    let usage = CountedHeaps::read(s).reading.map(|(_, usage)| usage);
    let tallied = s.device_used.load(Ordering::Relaxed);
    s.vram_checkpoints
        .peaks
        .lock()
        .unwrap()
        .note(usage, tallied, VramAt::Forward(n));
}

/// One `prof.vram` line at checkpoint `at`: the counted heaps ([`CountedHeaps`]), the driver's
/// budget and usage over them, and what this backend accounts for itself.
///
/// The point is the driver's own memory, which nothing in the backend tallies: `usage −
/// device_used`. `device_used` charges each `GpuOnly` allocation by its own size, a sub-allocation
/// in a pooled block included, never the block whole, so that difference also holds
/// everything on the counted heaps the tally leaves out: the free space of the open blocks, every
/// non-`GpuOnly` allocation (upload staging, readback), the unified-memory spill buffers (`GpuOnly`
/// but uncharged, `spilled`), `kv.overflow` host KV buffers on unified memory and P2P
/// (`Backing::External`) allocations. The open blocks and the bytes their chunks hold are printed
/// beside it so the largest of those can be told apart. `end` adds the running maxima over every
/// checkpoint and forward sample. With the pool's breakdown on, further lines break the live
/// memory down by memory type and allocation kind ([`vram_breakdown_lines`]).
fn vram_checkpoint(s: &VulkanShared, at: &'static str, end: bool) {
    const MIB: f64 = (1u64 << 20) as f64;
    let mib = |b: u64| b as f64 / MIB;
    let heaps = CountedHeaps::read(s);
    let tallied = s.device_used.load(Ordering::Relaxed);
    let counted_types = heaps.counted_types();
    let (blocks, chunks) = s.pool.open_blocks(|ty| counted_types[ty]);
    let blocks = format!(
        "open pool blocks {:.1} MiB, {:.1} MiB of them sub-allocated",
        mib(blocks),
        mib(chunks)
    );
    let act_live = s.act_live.load(Ordering::Relaxed);
    let act_peak = s.act_peak.load(Ordering::Relaxed);
    let act_held = s.act_held.load(Ordering::Relaxed);
    let objects = s.memory_objects();
    let mut peaks = s
        .vram_checkpoints
        .peaks
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    peaks.note(
        heaps.reading.map(|(_, usage)| usage),
        tallied,
        VramAt::Checkpoint(at),
    );
    let driver = match heaps.reading {
        None => "driver budget/usage unknown (no VK_EXT_memory_budget)".to_string(),
        Some((budget, usage)) => format!(
            "driver budget {:.1} MiB, usage {:.1} MiB; usage - device_used {:.1} MiB",
            mib(budget),
            mib(usage),
            (usage as i64 - tallied as i64) as f64 / MIB,
        ),
    };
    let peak = if end {
        let at_most = |p: Option<(u64, VramAt)>| match p {
            Some((v, seen)) => format!("{:.1} MiB at {seen}", mib(v)),
            None => "unknown".to_string(),
        };
        let untallied = match peaks.untallied {
            Some((v, seen)) => format!("{:.1} MiB at {seen}", v as f64 / MIB),
            None => "unknown".to_string(),
        };
        format!(
            "; over {} forward(s) and the checkpoints, highest usage {}, device_used {}, usage - \
             device_used {untallied}",
            s.vram_checkpoints.forwards.load(Ordering::Relaxed),
            at_most(peaks.usage),
            at_most(peaks.device_used),
        )
    } else {
        String::new()
    };
    drop(peaks);
    tracing::info!(
        "vram checkpoint '{at}' on {}: {} heap(s) {:.1} MiB; {driver}; device_used {:.1} MiB \
         (pooled sub-allocations by their own size); {blocks}; activations live {:.1} MiB, peak \
         {:.1} MiB, held for reuse {:.1} MiB (allocated, in device_used and the pool blocks); live \
         memory objects {objects}{peak}",
        s.caps.name,
        if s.caps.unified_memory {
            "unified"
        } else {
            "device-local"
        },
        mib(heaps.total),
        mib(tallied),
        mib(act_live),
        mib(act_peak),
        mib(act_held),
    );
    if let Some(breakdown) = s.pool.breakdown() {
        let types: Vec<(vk::MemoryPropertyFlags, usize)> = heaps.mp.memory_types
            [..heaps.mp.memory_type_count as usize]
            .iter()
            .map(|t| (t.property_flags, t.heap_index as usize))
            .collect();
        let usage = heaps.reading.map(|(_, usage)| usage);
        for line in vram_breakdown_lines(&breakdown, &types, &heaps.counted, usage) {
            tracing::info!("vram checkpoint '{at}' on {}: {line}", s.caps.name);
        }
    }
}

/// A memory type's property flags as the `prof.vram` breakdown prints them: the four that say
/// where the memory lives and how the host reaches it by name, any other bits raw.
fn mem_type_flags(flags: vk::MemoryPropertyFlags) -> String {
    use vk::MemoryPropertyFlags as F;
    let named = [
        (F::DEVICE_LOCAL, "DEVICE_LOCAL"),
        (F::HOST_VISIBLE, "HOST_VISIBLE"),
        (F::HOST_COHERENT, "HOST_COHERENT"),
        (F::HOST_CACHED, "HOST_CACHED"),
    ];
    let mut parts: Vec<String> = named
        .iter()
        .filter(|(f, _)| flags.contains(*f))
        .map(|(_, name)| name.to_string())
        .collect();
    let rest = named
        .iter()
        .fold(flags.as_raw(), |rest, (f, _)| rest & !f.as_raw());
    if rest != 0 {
        parts.push(format!("{rest:#x}"));
    }
    if parts.is_empty() {
        "no flags".to_string()
    } else {
        parts.join("|")
    }
}

/// Where a [`pool::MemKind`] sorts in a breakdown line, and what the line calls it.
fn mem_kind_order_and_name(kind: pool::MemKind) -> ((u8, u8), String) {
    use pool::MemKind as K;
    let loc = |l: Location| match l {
        Location::GpuOnly => 0,
        Location::CpuToGpu => 1,
        Location::GpuToCpu => 2,
    };
    match kind {
        K::Sub(l) => ((0, loc(l)), format!("{l:?}")),
        K::Own(l) => ((1, loc(l)), format!("{l:?} own blocks")),
        K::Mapped => ((2, 0), "mapped by the backend".to_string()),
        K::MappedSpill => ((3, 0), "mapped spill (uncharged)".to_string()),
        K::MappedStaging => ((4, 0), "mapped host staging (uncharged)".to_string()),
    }
}

/// The `prof.vram` breakdown of `b`'s live memory, as lines: one per memory type holding any,
/// with its flags and heap (`types`, by type index) and its bytes, which are its open shared
/// blocks whole plus every allocation with memory of its own; what the shared blocks hold is
/// listed inside them by location. Then the sum over the memory types on the `counted` heaps
/// beside the driver's `usage` of them, and the shared blocks and the tally's own blocks beside
/// the bytes of every block the heap itself holds.
fn vram_breakdown_lines(
    b: &pool::Breakdown,
    types: &[(vk::MemoryPropertyFlags, usize)],
    counted: &[bool],
    usage: Option<u64>,
) -> Vec<String> {
    const MIB: f64 = (1u64 << 20) as f64;
    let mib = |v: u64| format!("{:.1} MiB", v as f64 / MIB);
    let mut lines = Vec::new();
    let mut on_counted = 0u64;
    for (ty, &(flags, heap)) in types.iter().enumerate() {
        let mut kinds: Vec<_> = b
            .live
            .iter()
            .filter(|(t, _, bytes)| *t == ty && *bytes > 0)
            .map(|&(_, kind, bytes)| (mem_kind_order_and_name(kind), kind, bytes))
            .collect();
        kinds.sort_by_key(|(order, _, _)| order.0);
        let blocks = b.blocks.get(ty).copied().unwrap_or(0);
        if kinds.is_empty() && blocks == 0 {
            continue;
        }
        let (subs, owns): (Vec<_>, Vec<_>) = kinds
            .into_iter()
            .partition(|(_, kind, _)| matches!(kind, pool::MemKind::Sub(_)));
        let own: u64 = owns.iter().map(|(_, _, bytes)| bytes).sum();
        let held = subs
            .iter()
            .map(|((_, name), _, bytes)| format!("{name} {}", mib(*bytes)))
            .collect::<Vec<_>>();
        let held = if held.is_empty() {
            "nothing".to_string()
        } else {
            held.join(", ")
        };
        let mut parts = vec![format!("shared blocks {} holding {held}", mib(blocks))];
        parts.extend(
            owns.iter()
                .map(|((_, name), _, bytes)| format!("{name} {}", mib(*bytes))),
        );
        let total = blocks + own;
        let is_counted = counted.get(heap).copied().unwrap_or(false);
        let note = if is_counted { "" } else { ", not counted" };
        let head = format!(
            "memory type {ty} ({}; heap {heap}{note})",
            mem_type_flags(flags)
        );
        if is_counted {
            on_counted += total;
        }
        lines.push(format!("{head}: {} = {}", mib(total), parts.join(" + ")));
    }
    let shared: u64 = b.blocks.iter().sum();
    let own_blocks: u64 = b
        .live
        .iter()
        .filter(|(_, kind, _)| kind.own_block())
        .map(|(_, _, bytes)| bytes)
        .sum();
    let driver = match usage {
        Some(usage) => format!(
            "driver usage {}; usage - by type {:.1} MiB (the driver's own memory and anything \
             allocated outside the backend's allocators)",
            mib(usage),
            (usage as i64 - on_counted as i64) as f64 / MIB
        ),
        None => "driver usage unknown (no VK_EXT_memory_budget)".to_string(),
    };
    let ours = shared + own_blocks;
    let check = if ours == b.reserved {
        "agree".to_string()
    } else {
        format!("DISAGREE: the heap holds {}", mib(b.reserved))
    };
    lines.push(format!(
        "by memory type on the counted heaps {}; {driver}; the heap's blocks by type and tally {} \
         ({check} with the heap's own count)",
        mib(on_counted),
        mib(ours),
    ));
    lines
}

#[cfg(test)]
thread_local! {
    /// Per-test-thread stand-in for the device's [`caps::KernelLimits`], so a test can play a
    /// device with smaller compute limits than this one without changing it for the tests beside
    /// it. Read only through [`VulkanBackend::kernel_limits`].
    pub(crate) static TEST_KERNEL_LIMITS: std::cell::Cell<Option<caps::KernelLimits>> =
        const { std::cell::Cell::new(None) };
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl VulkanBackend {
    /// The limits every kernel is built against and every wide-vs-narrow kernel choice consults.
    pub(crate) fn kernel_limits(&self) -> caps::KernelLimits {
        #[cfg(test)]
        if let Some(l) = TEST_KERNEL_LIMITS.with(std::cell::Cell::get) {
            return l;
        }
        self.shared.kernel_limits
    }

    /// `maxComputeSharedMemorySize` for the active device — the per-workgroup shared-memory budget
    /// the flash-attention tile height is sized against (cheap accessor; avoids cloning caps).
    pub fn max_shared_memory_bytes(&self) -> u32 {
        self.shared.caps.max_shared_memory_bytes
    }

    /// Borrowed capabilities — the kernel-tier fallback ladder's gate (`caps.f16_coopmat`,
    /// `caps.f16`, `caps.i8_dot`). Cheap: a reference, not the [`Backend::capabilities`] clone (which
    /// copies the `name: String`) — safe to call per-op inside the adapter's hot lowering loop.
    pub(crate) fn caps(&self) -> &Capabilities {
        &self.shared.caps
    }

    /// A small zeroed buffer to bind where a kernel ignores the binding (`moe_topk`'s bias and
    /// hash-ids slots when the model has neither). One per backend, so it outlives every
    /// recording that binds it — replay tapes included — and costs no allocation per lowering.
    pub(crate) fn unused_binding(&self) -> Result<&dyn Buffer> {
        if let Some(b) = self.unused_binding.get() {
            return Ok(b.as_ref());
        }
        let b = self.alloc(4, BufferUsage::Activations)?;
        Ok(self.unused_binding.get_or_init(|| b).as_ref())
    }

    /// [`infr_core::math::rope_freqs`]`(theta, rope_dim)` in a device buffer, the per-pair
    /// frequencies every rotary kernel binds, so each angle is the CPU reference's
    /// `pos * freq` bit for bit. Uploaded on the first use of a shape and kept for the backend's
    /// life: recordings that bind it, replay tapes included, never outlive it.
    pub fn rope_freq_table(&self, theta: f32, rope_dim: usize) -> Result<Arc<dyn Buffer>> {
        let mut tables = self.rope_freq_tables.lock().unwrap();
        if let Some(b) = tables.get(&(theta.to_bits(), rope_dim)) {
            return Ok(Arc::clone(b));
        }
        let freqs = infr_core::math::rope_freqs(theta, rope_dim);
        let bytes: &[u8] = bytemuck::cast_slice(&freqs);
        // A zero-sized buffer cannot be bound; a table with no pairs is never read.
        let b = self.alloc(bytes.len().max(4), BufferUsage::Activations)?;
        if !bytes.is_empty() {
            self.upload(b.as_ref(), bytes)?;
        }
        let b: Arc<dyn Buffer> = Arc::from(b);
        tables.insert((theta.to_bits(), rope_dim), Arc::clone(&b));
        Ok(b)
    }

    /// The resolved per-device kernel parameters (see the `tuning` module).
    #[inline]
    pub(crate) fn tuning(&self) -> &tuning::Tuning {
        &self.shared.tuning
    }

    /// Every tuning parameter's value on this device and the level it came from — what `infr tune
    /// show` prints. Its [`tuning::TuningReport::hash`] is in the device banner.
    pub fn tuning_report(&self) -> &tuning::TuningReport {
        &self.shared.tuning_report
    }

    /// Borrowed engine configuration — every knob this backend (and the seam code holding it)
    /// steers on. A REFERENCE, never a clone: the adapter reads it inside per-op lowering.
    ///
    /// `pub` because `infr-llama`'s seam reads the paging/KV knobs off the backend it already
    /// holds rather than growing a second env-sourced config of its own.
    pub fn cfg(&self) -> &Config {
        &self.cfg
    }

    /// Names of every compute kernel this backend has BUILT so far — the `kernel`/`kernel_sg`
    /// cache keys, which are also the `INFR_PROF_OPS` labels. Sorted.
    ///
    /// For tests that need to assert WHICH kernel a dispatch path selected. A parity test between
    /// two kernel variants is vacuous if the selector quietly sent both legs to the same one, and
    /// nothing else in the API makes that observable: the choice happens inside `Recorder` and
    /// leaves no trace in the output (which is the whole point when the variants agree bitwise).
    pub fn built_kernel_names(&self) -> Vec<&'static str> {
        let mut v: Vec<&'static str> = self
            .shared
            .kernels
            .lock()
            .unwrap()
            .keys()
            .copied()
            .collect();
        v.sort_unstable();
        v
    }

    /// Start recording which data type each dispatch computes in, for [`Self::precision`]. Call it
    /// on a fresh backend: a recording made before it is not seen. Off by default, where it costs
    /// one bool per dispatch.
    pub fn record_precision(&self) {
        self.shared.precision.enable();
    }

    /// Which data type the dispatches recorded since [`Self::record_precision`] computed in, per
    /// phase the runner marked (`Backend::op_phase`); empty when recording is off.
    pub fn precision(&self) -> infr_core::precision::PrecisionReport {
        self.shared.precision.report()
    }

    /// Open `op`, the op at `index` of `graph`, in the precision log before it is lowered (a no-op
    /// while it is off).
    pub(crate) fn precision_begin(
        &self,
        graph: &infr_core::Graph,
        index: usize,
        op: &infr_core::Op,
    ) {
        self.shared.precision.begin_op(graph, index, op);
    }

    /// Close the last op of a forward in the precision log.
    pub(crate) fn precision_end(&self) {
        self.shared.precision.end_op();
    }

    pub(crate) fn precision_log(&self) -> &precision::PrecisionLog {
        &self.shared.precision
    }

    /// How many record-once decode recordings this backend has made. A caller that compiles one
    /// decode plan and executes it for every token records it once (again only if a bound buffer
    /// changes); one that compiles a plan per token records once per token on an eligible graph,
    /// and never on an ineligible one. The first is the fast decode path, and the output alone
    /// cannot tell it from the others, so this is how a test sees which one ran.
    pub fn decode_recordings(&self) -> u64 {
        self.shared.decode_recordings.load(Ordering::Relaxed)
    }

    /// Test hook: move the dense streaming session's placement epoch
    /// (`pager::DensePagerSession::placement_epoch`) just before the `n`th decode replay from now
    /// checks it (`n >= 1`; `0` cancels a pending move). Nothing is re-placed, so a correct
    /// replay re-records once and decodes the same tokens; [`Self::decode_recordings`] shows the
    /// second recording. A backend that does not replay a streamed decode never counts down.
    pub fn force_dense_epoch_move_after(&self, n: u64) {
        self.shared.dense_epoch_move_in.store(n, Ordering::Relaxed);
    }

    /// Count one decode replay down toward [`Self::force_dense_epoch_move_after`]'s move: `true`
    /// for the one that reaches it.
    pub(crate) fn take_dense_epoch_move(&self) -> bool {
        self.shared
            .dense_epoch_move_in
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |n| n.checked_sub(1))
            .is_ok_and(|was| was == 1)
    }

    /// How many `adapter::execute_static` calls this backend has made since it was built. The
    /// record-once decode replay also records op by op and is not counted. A layer-major prefill
    /// makes one per (layer, chunk) and a chunk-major one one per chunk, which the output cannot
    /// show, so this is how a test sees which order ran.
    pub fn static_executes(&self) -> u64 {
        self.shared.static_executes.load(Ordering::Relaxed)
    }

    pub(crate) fn note_static_execute(&self) {
        self.shared.static_executes.fetch_add(1, Ordering::Relaxed);
    }

    /// How many arena barriers (`Recorder::arena_stream_barrier`) this backend has recorded since
    /// it was built — the explicit ordering around a pager's staging copies into a pointer-read
    /// arena, dense and MoE alike. A dense streaming forward records two per block it copies and
    /// none for a block that is already resident.
    pub fn arena_barriers(&self) -> u64 {
        self.shared.arena_barriers.load(Ordering::Relaxed)
    }

    pub(crate) fn note_arena_barrier(&self) {
        self.shared.arena_barriers.fetch_add(1, Ordering::Relaxed);
    }

    /// Whether prefill Linears on Q4_K/Q5_K/Q6_K weights take the int8 cooperative-matrix GEMM
    /// on this backend (see `i8cm_kq_ready`): a test asks this to know which numerics it scores,
    /// and to say so when it skips.
    pub fn int8_coopmat_prefill(&self) -> bool {
        self.i8cm_kq_ready()
    }

    /// Whether the int8 cooperative-matrix GEMMs dispatch their gfx12-layout builds, whose kernel
    /// names end in `_gfx12`: the init-time layout probe found this device's accumulator fragment
    /// in the gfx12 (RDNA4) layout. A test that asserts which kernel a Linear took names the
    /// build with it.
    pub fn int8_coopmat_gfx12(&self) -> bool {
        self.i8cm_build_layout() == crate::caps::I8cmLayout::Gfx12Blocked
    }

    /// How many int8 coopmat K-quant GEMMs this backend has recorded, per tile, and how many
    /// activation quant passes their Linears recorded (one fewer per Linear that reused the
    /// previous one's). The output cannot show which GEMM or how many quant passes ran, so this
    /// is how a test sees it.
    pub fn i8cm_kq_counts(&self) -> I8cmKqCounts {
        let c = |i: usize| self.shared.i8cm_kq_counts[i].load(Ordering::Relaxed);
        I8cmKqCounts {
            large_tile: c(0),
            medium_tile: c(1),
            quant_passes: c(2),
        }
    }

    /// Count one recorded int8 coopmat K-quant GEMM, or one activation quant pass of such a
    /// Linear, for [`Self::i8cm_kq_counts`].
    pub(crate) fn note_i8cm_kq(&self, what: I8cmKqEvent) {
        let i = match what {
            I8cmKqEvent::LargeTile => 0,
            I8cmKqEvent::MediumTile => 1,
            I8cmKqEvent::QuantPass => 2,
        };
        self.shared.i8cm_kq_counts[i].fetch_add(1, Ordering::Relaxed);
    }

    /// How many multi-row GEMVs (int8 and dequant, two or more rows) and packed-int8-dot K-quant
    /// GEMMs this backend has recorded. Like [`Self::i8cm_kq_counts`], these are kernel choices
    /// the output cannot show — the alternatives agree to within rounding — so a test reads them
    /// here.
    pub fn linear_tier_counts(&self) -> LinearTierCounts {
        let c = |i: usize| self.shared.linear_tier_counts[i].load(Ordering::Relaxed);
        LinearTierCounts {
            mrow_int8: c(0),
            mrow_dequant: c(1),
            dp4a_kq: c(2),
        }
    }

    /// Count one recorded Linear kernel for [`Self::linear_tier_counts`].
    pub(crate) fn note_linear_tier(&self, what: LinearTierEvent) {
        let i = match what {
            LinearTierEvent::MrowInt8 => 0,
            LinearTierEvent::MrowDequant => 1,
            LinearTierEvent::Dp4aKq => 2,
        };
        self.shared.linear_tier_counts[i].fetch_add(1, Ordering::Relaxed);
    }

    /// Initialize Vulkan: create instance, pick a GPU (prefer discrete), create a logical
    /// device + compute queue with the required extensions/features, set up the allocator.
    /// `Err` on Apple (Vulkan is unsupported there — use the Metal backend), `Ok(())` everywhere
    /// else. Split into two `cfg` bodies so the guard is a runtime `Result` the caller `?`s: that
    /// keeps the Vulkan body in [`new`](Self::new) compiling on macOS while never executing it.
    #[cfg(target_os = "macos")]
    fn reject_on_apple() -> Result<()> {
        Err(be(
            "Vulkan is not supported on Apple. Use the native Metal backend: it is the default on \
             macOS, or select it explicitly with `--dev metal` (or INFR_DEV=metal). (The only \
             Vulkan on Apple is MoltenVK, which this backend deliberately does not target.)",
        ))
    }
    #[cfg(not(target_os = "macos"))]
    fn reject_on_apple() -> Result<()> {
        Ok(())
    }

    /// Every physical GPU once, in enumeration order, without the CPU devices: the list `VulkanN`
    /// indexes ([`listed_devices`]), each with what the selection rules read of it.
    ///
    /// The loader returns one entry per ICD that claims a device, so a box with two installs of
    /// the same vendor driver (one AMD package per GPU, say) lists every card twice, and every
    /// index past the first duplicate shifts. Entries whose `deviceUUID` was already seen are
    /// dropped; the first is kept. A device that cannot report a UUID (pre-1.1, or all zeros) is
    /// always kept, since nothing proves it is a duplicate.
    fn physical_devices(
        instance: &ash::Instance,
    ) -> Result<(Vec<vk::PhysicalDevice>, Vec<DeviceId>)> {
        let all = unsafe { instance.enumerate_physical_devices() }
            .map_err(|e| be(format!("enumerate_physical_devices: {e}")))?;
        let raw: Vec<DeviceId> = all
            .iter()
            .map(|&pd| {
                let p = unsafe { instance.get_physical_device_properties(pd) };
                DeviceId {
                    kind: p.device_type,
                    uuid: device_uuid(instance, pd),
                    name: unsafe { CStr::from_ptr(p.device_name.as_ptr()) }
                        .to_string_lossy()
                        .into_owned(),
                }
            })
            .collect();
        Ok(listed_devices(&raw)
            .into_iter()
            .map(|i| (all[i], raw[i].clone()))
            .unzip())
    }

    /// The device rule, as `(VulkanN, position in ids)`: an explicit index (`new_on`) if given,
    /// else `INFR_DEV=VulkanN` (the CLI's `--dev`, matching llama.cpp's naming) if set, else the
    /// first `DISCRETE_GPU`, else device 0. An out-of-range / unparseable Vulkan index is a hard
    /// error (silently running on a different GPU than asked produces plausible-but-wrong numbers).
    /// Every index, the default's included, means the device it named in the process's first
    /// listing (`snapshot`, taken here when there is none yet), found again by UUID or an error.
    ///
    /// `INFR_DEV` is the SINGLE device-selection env, so it can also hold `metal`/`cpu` (the
    /// non-Vulkan backends). The index resolver ([`resolve_infr_dev_index`]) TOLERATES those — a
    /// `metal`/`cpu` (or empty/unset) value falls back to the discrete default rather than erroring
    /// — since a process that reaches this Vulkan constructor built a Vulkan backend regardless.
    ///
    /// `spec` is `device.dev` off the caller's [`Config`] — the raw string, unparsed, exactly
    /// as `INFR_DEV` delivered it before. The CLI's `parse_dev_spec` and this
    /// crate's [`resolve_infr_dev_index`] are two DIFFERENT parsers of that one string and are
    /// deliberately NOT unified.
    fn pick_device(
        snapshot: &OnceLock<Vec<DeviceId>>,
        ids: &[DeviceId],
        explicit_index: Option<usize>,
        spec: Option<&str>,
    ) -> Result<(usize, usize)> {
        let (req, what) = match explicit_index {
            Some(idx) => (Some(idx), format!("VulkanBackend::new_on({idx})")),
            None => match resolve_infr_dev_index(spec)? {
                Some(idx) => (
                    Some(idx),
                    format!("INFR_DEV/--dev `{}`", spec.unwrap_or("")),
                ),
                None => (None, "the default Vulkan device".to_string()),
            },
        };
        resolve_device(req, device_snapshot(snapshot, ids), ids, &what)
    }

    /// Which queue family inference submits on, out of the device's families, and why: a pure
    /// function of the families' properties and the tuning parameter `queue.family`.
    ///
    /// `auto` and `compute` take the first COMPUTE-only family that writes timestamps: a long
    /// forward then runs on an engine the driver schedules beside graphics (amdgpu's `comp`
    /// rings) instead of on the ring the compositor renders on. A COMPUTE-only family with no
    /// valid timestamp bits is never taken while another family can compute: the submit
    /// splitter's segment timing, the work bound, the dropped-work check and the per-op profile
    /// all read timestamps written on the submit queue. Without a usable one, and under
    /// `graphics`, the universal (GRAPHICS and COMPUTE) family is taken; a device with no
    /// universal family is left with COMPUTE-only ones, a timed one first and an untimed one as
    /// the last resort, which only `auto` and `compute` warn about. `auto` and `compute` differ
    /// only in whether a fallback warns ([`QueueOutcome::warns`]). `None` = the device cannot
    /// compute at all.
    fn pick_queue_family(
        families: &[vk::QueueFamilyProperties],
        setting: tuning::QueueFamily,
    ) -> Option<(u32, QueueOutcome)> {
        let compute =
            |p: &vk::QueueFamilyProperties| p.queue_flags.contains(vk::QueueFlags::COMPUTE);
        let universal = |p: &vk::QueueFamilyProperties| {
            compute(p) && p.queue_flags.contains(vk::QueueFlags::GRAPHICS)
        };
        let compute_only = |p: &vk::QueueFamilyProperties| compute(p) && !universal(p);
        let timed = |p: &vk::QueueFamilyProperties| p.timestamp_valid_bits > 0;
        let asked = if setting == tuning::QueueFamily::Graphics {
            QueueOutcome::GraphicsAsked
        } else if let Some(i) = families.iter().position(|p| compute_only(p) && timed(p)) {
            return Some((i as u32, QueueOutcome::ComputeOnly));
        } else if families.iter().any(compute_only) {
            QueueOutcome::NoTimestamps
        } else {
            QueueOutcome::NoComputeFamily
        };
        if let Some(i) = families.iter().position(universal) {
            return Some((i as u32, asked));
        }
        // No universal family: every family left that can compute is COMPUTE-only, and the
        // outcome has to say so.
        let last_resort = if setting == tuning::QueueFamily::Graphics {
            QueueOutcome::NoUniversalFamily
        } else {
            QueueOutcome::OnlyUntimed
        };
        families
            .iter()
            .position(|p| compute(p) && timed(p))
            .or_else(|| families.iter().position(compute))
            .map(|i| (i as u32, last_resort))
    }

    /// Enumerate the Vulkan GPUs WITHOUT building a backend (`enumerate_physical_devices` on the
    /// process's shared instance, which every backend uses too, so a listing creates no instance
    /// of its own). Feeds the `infr devices` listing and the interconnect probe. Each entry's
    /// `index` is the `VulkanN` / `INFR_DEV` / `new_on` handle; CPU devices (llvmpipe, lavapipe)
    /// are not listed and take no index. The indices are those of the process's first listing, so
    /// they stay stable: a GPU gone since is left out and its index is not reused. Also reports the
    /// external-memory extensions each device exposes — the P2P / host-less-transfer feasibility
    /// signal the multi-GPU campaign needs.
    ///
    /// Takes the caller's [`Config`] because `is_default_pick` marks the device
    /// [`new_with`](Self::new_with) WOULD bind, which `device.dev` (`INFR_DEV`) steers.
    pub fn enumerate_devices(cfg: &Config) -> Result<Vec<DeviceInfo>> {
        Self::reject_on_apple()?;
        let instance = &shared_vk()?.instance;
        let (pdevices, ids) = Self::physical_devices(instance)?;
        let snapshot = device_snapshot_cell();
        let default_pick = Self::pick_device(snapshot, &ids, None, cfg.device.dev.as_deref())
            .ok()
            .map(|(index, _)| index);
        // Indexed as `--dev` and `new_on` bind them: a GPU gone since the process first looked
        // is left out, and its index stays taken.
        let listed = snapshot_positions(device_snapshot(snapshot, &ids), &ids);
        // One read of the user's tuning file for the whole listing, not one per device, and its
        // file- and config-level warnings once too (`llc::listed` resolves each device quietly).
        let tuning_file = tuning::resolve::read_tuning_file(cfg);
        if let Ok(file) = &tuning_file {
            tuning::resolve::check_file(cfg, file.as_ref());
        }
        let mut out = Vec::with_capacity(listed.len());
        for (index, pos) in listed {
            let pd = pdevices[pos];
            let p = unsafe { instance.get_physical_device_properties(pd) };
            let name = ids[pos].name.clone();
            let mp = unsafe { instance.get_physical_device_memory_properties(pd) };
            let vram_bytes: u64 = (0..mp.memory_heap_count as usize)
                .filter(|&h| {
                    mp.memory_heaps[h]
                        .flags
                        .contains(vk::MemoryHeapFlags::DEVICE_LOCAL)
                })
                .map(|h| mp.memory_heaps[h].size)
                .sum();
            // The figure the guard counts on this device (`vram_info`): every heap on a
            // unified-memory part, which is every integrated one.
            let integrated = p.device_type == vk::PhysicalDeviceType::INTEGRATED_GPU;
            let budgeted = if integrated {
                (0..mp.memory_heap_count as usize)
                    .map(|h| mp.memory_heaps[h].size)
                    .sum()
            } else {
                vram_bytes
            };
            let exts =
                unsafe { instance.enumerate_device_extension_properties(pd) }.unwrap_or_default();
            let has = |name: &CStr| {
                exts.iter()
                    .any(|e| unsafe { CStr::from_ptr(e.extension_name.as_ptr()) == name })
            };
            out.push(DeviceInfo {
                index,
                name,
                device_type: device_type_str(p.device_type),
                integrated,
                vram_bytes,
                is_default_pick: default_pick == Some(index),
                vram_limit: vram_cap(cfg.kernels.vulkan.vram_limit, budgeted)
                    .map(|cap| (cap, budgeted)),
                external_memory: has(c"VK_KHR_external_memory"),
                external_memory_fd: has(c"VK_KHR_external_memory_fd"),
                external_memory_dma_buf: has(c"VK_EXT_external_memory_dma_buf"),
                llc: llc::listed(
                    &listing_facts(instance, pd, &p, cfg, &has),
                    cfg,
                    &tuning_file,
                ),
            });
        }
        Ok(out)
    }

    /// **The real constructor.** Build a backend on the default device, reading every
    /// construction-time knob — device pick, capability masking, subgroup preference, the submit
    /// splitter, the VRAM guard, the pipeline-cache and pager diagnostics — from `cfg` instead of
    /// the process environment. The `Arc` is held for the backend's whole life and borrowed
    /// (never cloned) at each read site.
    ///
    /// Device pick: `cfg.device.dev` (`INFR_DEV`) if it names a `VulkanN`, else the first discrete
    /// GPU, else device 0, all counted in the process's first device listing and found again by
    /// UUID: a GPU that has left the enumeration since is an error, never another device. See
    /// [`new_on_with`](Self::new_on_with) to pin a SPECIFIC index.
    pub fn new_with(cfg: Arc<Config>) -> Result<Self> {
        Self::new_selected(None, cfg)
    }

    /// [`new_with`](Self::new_with) pinned to physical-device `index`. See
    /// [`new_on`](Self::new_on) for the index semantics.
    pub fn new_on_with(index: usize, cfg: Arc<Config>) -> Result<Self> {
        Self::new_selected(Some(index), cfg)
    }

    /// Default-device constructor for callers that have no [`Config`] to hand in — this crate's own
    /// `#[cfg(test)]` GPU tests and external library users. Resolves `Default` < environment once
    /// ([`Config::load_from_env`], so `INFR_SUBMIT_DISPATCHES` / the device lists / `INFR_TUNE` /
    /// a malformed number reject a bad value LOUDLY here) and forwards to
    /// [`new_with`](Self::new_with). Every caller inside `infr-llama` and `infr-cli` passes its own
    /// `Arc<Config>` instead.
    pub fn new() -> Result<Self> {
        Self::new_with(Self::cfg_from_env()?)
    }

    /// Construct a backend pinned to physical-device `index` (enumeration order, matching
    /// [`enumerate_devices`](Self::enumerate_devices) and `INFR_DEV=VulkanN`), IGNORING the
    /// `device.dev` spec and the discrete-default rule. Like `INFR_DEV=VulkanN`, the index names the
    /// device that held it in this process's first listing: a later call binds that device by
    /// UUID or fails, never a device that has since taken its position. This is the multi-device
    /// foundation: two backends built with different indices can be held live simultaneously (each
    /// owns its own logical device + allocator, on the process's one shared instance), enabling
    /// later tensor/expert-parallel slices. An out-of-range `index` is a hard error, never a silent
    /// fallback.
    ///
    /// The environment-sourced twin of [`new_on_with`](Self::new_on_with); see [`new`](Self::new).
    pub fn new_on(index: usize) -> Result<Self> {
        Self::new_on_with(index, Self::cfg_from_env()?)
    }

    /// `Default` < environment, for the [`new`](Self::new)/[`new_on`](Self::new_on)/
    /// [`enumerate_devices_from_env`](Self::enumerate_devices_from_env) entry points that are handed
    /// no `Config`.
    ///
    /// No file layer — these knobs were env-only, and a second diagnostics banner would print.
    fn cfg_from_env() -> Result<Arc<Config>> {
        Config::load_from_env()
            .map(Arc::new)
            .map_err(|e| be(e.to_string()))
    }

    /// [`enumerate_devices`](Self::enumerate_devices) for callers with no [`Config`] — see
    /// [`new`](Self::new).
    pub fn enumerate_devices_from_env() -> Result<Vec<DeviceInfo>> {
        let cfg = Self::cfg_from_env()?;
        Self::enumerate_devices(&cfg)
    }

    fn new_selected(explicit_index: Option<usize>, cfg: Arc<Config>) -> Result<Self> {
        // Apple: the Vulkan backend is DELIBERATELY unsupported (the only Vulkan on Apple is
        // MoltenVK, which lacks features this backend depends on — e.g. `bufferDeviceAddress` for
        // the paged MoE arena — and is slower than talking to Metal directly). infr ships a NATIVE
        // Metal backend for Apple GPUs. The `?` on a runtime `Result` here does NOT trip
        // `unreachable_code`, so the Vulkan body below still compiles clean on macOS (it is simply
        // never reached). See `reject_on_apple`.
        Self::reject_on_apple()?;

        // Every knob below is resolved ONCE, here, from the caller's config — the construction-time
        // tier. Borrowed, never cloned (R6); `cfg` itself moves onto the backend at the bottom of
        // this function.
        let vkcfg = &cfg.kernels.vulkan;
        check_vram_limit(vkcfg.vram_limit)?;
        let gpu_wait_timeout_ms =
            gpu_wait::checked_timeout_ms(cfg.device.gpu_wait_timeout_ms).map_err(be)?;

        // ── instance: the process's, shared (see `SharedVk`) ───────────────────
        let SharedVk { entry, instance } = shared_vk()?;

        // RAII cleanup for the partially-built device. `ash::Device` has NO `Drop` (only
        // `VulkanShared::Drop` frees it), so every `Err`/`?` return below `create_device` would
        // otherwise leak the `VkDevice`, command pool, and `VkPipelineCache` (and leave the
        // `.seeded.*` wipe tripwire armed) for the whole process life. That is a RECOVERABLE path
        // (the seam catches the `Err` and falls back to CPU), so the leak is permanent per launch:
        // the subgroup-32 rejection, the `INFR_SUBMIT_DISPATCHES` env guard, `!has_bda`, a failed
        // `create_command_pool`, allocator build, or `GpuWait::new` all return here. The instance
        // is the process's and is never destroyed here. Holds independent handle CLONES (ash
        // handles are trivially copyable and their `Drop` is a no-op), so the success path — which
        // transfers `pcache` out and DISARMS this just before the originals move into
        // `VulkanShared` — never double-frees.
        struct DeviceCleanup {
            device: Option<ash::Device>,
            pool: vk::CommandPool,
            pipeline_cache: vk::PipelineCache,
            pcache: Option<crate::pcache::PcachePersist>,
            armed: bool,
        }
        impl Drop for DeviceCleanup {
            fn drop(&mut self) {
                if !self.armed {
                    return;
                }
                if let Some(pc) = &self.pcache {
                    pc.disarm();
                }
                if let Some(device) = &self.device {
                    unsafe {
                        if self.pipeline_cache != vk::PipelineCache::null() {
                            device.destroy_pipeline_cache(self.pipeline_cache, None);
                        }
                        if self.pool != vk::CommandPool::null() {
                            device.destroy_command_pool(self.pool, None);
                        }
                        device.destroy_device(None);
                    }
                }
            }
        }
        let mut cleanup = DeviceCleanup {
            device: None,
            pool: vk::CommandPool::null(),
            pipeline_cache: vk::PipelineCache::null(),
            pcache: None,
            armed: true,
        };

        // ── physical device: `INFR_DEV` if set, else prefer discrete ──────────
        // `INFR_DEV=VulkanN` (set by the CLI's `--dev`) names the Nth GPU of the process's device
        // snapshot: its first listing, one entry per physical GPU and none for a CPU device (see
        // `physical_devices`), meant to match llama.cpp's `--dev VulkanN` naming so the two tools
        // address the same GPU on a multi-GPU box. Unset => the snapshot's first DISCRETE_GPU,
        // else its device 0. Either way the device is found again by UUID in today's listing.
        //
        // An out-of-range / unparseable INFR_DEV is a hard error, NOT a fallback: silently running
        // on a different GPU than the one asked for produces numbers that look plausible and are
        // wrong, which is far worse than refusing to start. So is a snapshot GPU that is gone,
        // even when nothing at all is listed now (see `pick_device`).
        let (pdevices, ids) = Self::physical_devices(instance)?;

        // Make enumeration VISIBLE (the campaign asked for it): one line per physical device at
        // init — index (the `VulkanN` / `INFR_DEV` / `new_on` handle), name, class, device-local
        // heap. Silent-picking one GPU on a multi-GPU box is exactly what hid device selection.
        let snapshot = device_snapshot_cell();
        for (i, pos) in snapshot_positions(device_snapshot(snapshot, &ids), &ids) {
            let (pd, name) = (pdevices[pos], &ids[pos].name);
            let p = unsafe { instance.get_physical_device_properties(pd) };
            let mp = unsafe { instance.get_physical_device_memory_properties(pd) };
            let dev_local: u64 = (0..mp.memory_heap_count as usize)
                .filter(|&h| {
                    mp.memory_heaps[h]
                        .flags
                        .contains(vk::MemoryHeapFlags::DEVICE_LOCAL)
                })
                .map(|h| mp.memory_heaps[h].size)
                .sum();
            tracing::info!(
                "[infr] vulkan device Vulkan{i}: {name} ({}, {})",
                device_type_str(p.device_type),
                fmt_bytes(dev_local),
            );
        }

        // Explicit index (`new_on`) wins outright and bypasses the env/discrete rule — the
        // multi-device path.
        let (picked, pos) =
            Self::pick_device(snapshot, &ids, explicit_index, cfg.device.dev.as_deref())?;
        let physical_device = pdevices[pos];

        // Fetched once: the selection log, the queue-family choice and the timestamp period all
        // read the same properties.
        let dev_props = unsafe { instance.get_physical_device_properties(physical_device) };

        // Selection log: which of the enumerated devices this backend actually bound.
        tracing::info!(
            "[infr] vulkan: selected Vulkan{picked}={} ({})",
            ids[pos].name,
            device_type_str(dev_props.device_type),
        );

        // ── probe device extensions ────────────────────────────────────────────
        let avail_exts = unsafe { instance.enumerate_device_extension_properties(physical_device) }
            .map_err(|e| be(format!("enumerate device extensions: {e}")))?;

        let has_ext = |name: &CStr| -> bool {
            avail_exts
                .iter()
                .any(|e| unsafe { CStr::from_ptr(e.extension_name.as_ptr()) == name })
        };

        let chain = crate::caps::ChainSupport::from_device(dev_props.api_version, &has_ext);
        let has_coop_matrix_ext = chain.coopmat;
        let has_16bit_storage_ext = has_ext(c"VK_KHR_16bit_storage");
        let has_8bit_storage_ext = has_ext(c"VK_KHR_8bit_storage");
        let has_sgsize_ext = has_ext(c"VK_EXT_subgroup_size_control");
        let has_f16_int8_ext = has_ext(c"VK_KHR_shader_float16_int8");
        let has_memmodel_ext = has_ext(c"VK_KHR_vulkan_memory_model");
        let has_bda_ext = has_ext(c"VK_KHR_buffer_device_address");
        let has_timeline_ext = has_ext(c"VK_KHR_timeline_semaphore");
        let has_host_reset_ext = has_ext(c"VK_EXT_host_query_reset");
        // Packed i8 (int8) dot (dp4a) — the decode i8 `mmv` accumulate. Promoted to core in Vulkan
        // 1.3, so the extension string is needed only below it (`caps::integer_dot_exposed`); gated
        // on hardware acceleration (`integerDotProduct4x8BitPackedSignedAccelerated`) below so
        // emulated paths stay on float.
        let has_i8_dot_ext = has_ext(c"VK_KHR_shader_integer_dot_product");
        // f8 (== fp8, E4M3/E5M2) storage/convert support. ash 0.38 has no constant for the ext, so
        // match the raw name. Absent on RDNA3 → caps.f8 false.
        let has_f8_ext = has_ext(c"VK_EXT_shader_float8");
        // OCP microscaling types (FP4 E2M1, Blackwell / CDNA4+). ash 0.38 predates this ext.
        let has_ocp_ext = has_ext(c"VK_EXT_shader_ocp_microscaling_types");
        // bf16 (bfloat16) storage/convert/dot. ash 0.38 has no constant for the ext → match the
        // raw name. Absent on RDNA3 → caps.bf16 / caps.bf16_dot false; present on RDNA4/Navi44.
        let has_bf16_ext = has_ext(c"VK_KHR_shader_bfloat16");
        // Hardware cooperative-vector GEMV (`VK_NV_cooperative_vector`, Ada/Blackwell).
        let has_coopvec_ext = has_ext(c"VK_NV_cooperative_vector");
        // Hardware subgroup rotate (`VK_KHR_shader_subgroup_rotate`, promoted to Vulkan 1.4 core).
        // Because this backend creates a Vulkan 1.3 instance, the extension string is still
        // required when enabling the feature struct on the logical device.
        let has_subgroup_rotate_ext = has_ext(c"VK_KHR_shader_subgroup_rotate");
        // …and their FEATURE bits, which ash 0.38 also has no struct for (see `vkext`). Skipped
        // individually (leaving their fields false) unless the matching extension is advertised:
        // chaining a struct a driver does not know is UB.
        let post_ash = unsafe {
            crate::vkext::query_post_ash_features(
                instance,
                physical_device,
                has_bf16_ext,
                has_f8_ext,
                has_ocp_ext,
                has_coopvec_ext,
                has_subgroup_rotate_ext,
            )
        };
        let has_subgroup_ext = has_ext(c"VK_KHR_shader_subgroup_extended_types");
        let has_mem_budget = has_ext(c"VK_EXT_memory_budget");
        // External-memory (host-LESS cross-device P2P): export a buffer's memory as an fd on one
        // device and import it on another so device B reads/writes device A's physical bytes over
        // PCIe with no host bounce (see `p2p.rs`). `VK_KHR_external_memory` is core in Vulkan 1.1
        // (this backend targets 1.3), so the `VkExternalMemoryBufferCreateInfo` /
        // `VkExportMemoryAllocateInfo` / `VkImportMemoryFdInfoKHR` structs need no extension enable —
        // only the fd op extension (`vkGetMemoryFdKHR`/`vkGetMemoryFdPropertiesKHR`) and, for the
        // dma-buf handle type (the cross-GPU-portable one on Linux), `VK_EXT_external_memory_dma_buf`.
        // Both are GATED: a device lacking them simply reports no P2P support (`caps` below), the
        // default single-device path is untouched, and no P2P handle type is offered.
        let has_ext_mem_fd = has_ext(c"VK_KHR_external_memory_fd");
        let has_ext_mem_dma_buf = has_ext(c"VK_EXT_external_memory_dma_buf");
        // Host-pointer import, for the unified-memory placement probe (`uma_probe.rs`) alone: no
        // production path imports host memory, so only a test build enables it.
        let has_ext_mem_host = cfg!(test) && has_ext(c"VK_EXT_external_memory_host");
        // External SEMAPHORE fd — the tensor-parallel all-reduce orders a peer's cross-device read
        // after this device's GPU-side signal with NO host round-trip: export a timeline semaphore as
        // an fd here, import it on the peer, signal a value on this device's submit and wait it on the
        // peer's (see `tp_sem.rs`). `VK_KHR_external_semaphore` is core in Vulkan 1.1, so only the fd
        // op extension needs enabling; the timeline-semaphore feature (core 1.2) is probed + enabled
        // below. GATED: a device lacking either reports no support and the all-reduce falls back to
        // the host fence. `VK_EXT_external_semaphore_fd` uses OPAQUE_FD (same-driver cross-device,
        // which the dGPU+iGPU pair here both being RADV satisfies).
        let has_ext_sem_fd = has_ext(c"VK_KHR_external_semaphore_fd");
        // Lets every dispatch bind its buffers with one `cmd_push_descriptor_set` recorded
        // straight into the command buffer instead of `alloc_set` (pool allocate) +
        // `update_descriptor_sets` (a separate driver call) + `cmd_bind_descriptor_sets` per op —
        // measured as a real per-forward host-side cost at small-m shapes (many-op graphs where
        // GPU busy time is small, so the fixed per-dispatch descriptor churn is a bigger fraction
        // of wall time). Near-universally supported (desktop RADV/NVIDIA/Intel); the pooled path
        // stays as a fallback for drivers that lack it (e.g. some portability/MoltenVK builds).
        // `kernels.vulkan.push_desc = false` (`INFR_NO_PUSH_DESC=1`) forces the pooled-classic
        // fallback even when the extension exists — lets a RADV dev box exercise the code path a
        // driver WITHOUT push descriptors takes (field report: teardown validation findings on
        // Intel Arc/ANV that RADV runs never reproduce because the classic pools are never created
        // here). Test/diagnosis knob only.
        let has_push_descriptor = has_ext(c"VK_KHR_push_descriptor") && vkcfg.push_desc;

        // ── probe features (via VK 1.1 get_physical_device_features2) ─────────
        // Memory model and subgroup-size-control are probed rather than assumed: a portability
        // device (MoltenVK) may lack either, and enabling an unsupported feature fails
        // create_device outright.
        let mut f16_feat = vk::PhysicalDeviceShaderFloat16Int8Features::default();
        let mut storage16_feat = vk::PhysicalDevice16BitStorageFeatures::default();
        let mut storage8_feat = vk::PhysicalDevice8BitStorageFeatures::default();
        let mut memmodel_feat = vk::PhysicalDeviceVulkanMemoryModelFeatures::default();
        let mut sgsize_feat = vk::PhysicalDeviceSubgroupSizeControlFeatures::default();
        let mut coopmat_feat = vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default();
        let mut intdot_feat = vk::PhysicalDeviceShaderIntegerDotProductFeatures::default();
        // Buffer-device-address: lets a shader read a buffer via a 64-bit `VkDeviceAddress`
        // (`GL_EXT_buffer_reference`), bypassing one SSBO binding's `maxStorageBufferRange` (~4 GiB
        // on RADV). infr's paged-MoE expert arena REQUIRES it — a per-role pool now spans as much
        // VRAM as the budget allows, addressed by a raw pointer. Core in Vulkan 1.2, so it is
        // hard-required below (not an opt-in ladder like coopmat).
        let mut bda_feat = vk::PhysicalDeviceBufferDeviceAddressFeatures::default();
        // Timeline semaphore (core 1.2) — required by the tensor-parallel external-semaphore
        // all-reduce (a shared timeline signalled on one device, waited on another). Probed so we
        // never try to enable it where absent (which would fail create_device).
        let mut timeline_feat = vk::PhysicalDeviceTimelineSemaphoreFeatures::default();
        // Host query reset (core 1.2, or `VK_EXT_host_query_reset`): a forward segment's
        // timestamps are reset from the host when the pool is created, so a command buffer a
        // watchdog reset discarded leaves them reliably unavailable (`recorder::account_segment`).
        // Without it they are reset in the command buffer, as before.
        let mut host_reset_feat = vk::PhysicalDeviceHostQueryResetFeatures::default();
        // Chaining a struct the driver does not expose (neither promoted to its core API version
        // nor listed in its extension list) is undefined behaviour; gate every struct via `chain`.
        let mut feat2 = vk::PhysicalDeviceFeatures2::default();
        if chain.host_query_reset {
            feat2 = feat2.push_next(&mut host_reset_feat);
        }
        if chain.shader_f16_int8 {
            feat2 = feat2.push_next(&mut f16_feat);
        }
        if chain.storage_16bit {
            feat2 = feat2.push_next(&mut storage16_feat);
        }
        if chain.storage_8bit {
            feat2 = feat2.push_next(&mut storage8_feat);
        }
        if chain.memory_model {
            feat2 = feat2.push_next(&mut memmodel_feat);
        }
        if chain.subgroup_size_control {
            feat2 = feat2.push_next(&mut sgsize_feat);
        }
        if chain.coopmat {
            feat2 = feat2.push_next(&mut coopmat_feat);
        }
        if chain.bda {
            feat2 = feat2.push_next(&mut bda_feat);
        }
        if chain.timeline_semaphore {
            feat2 = feat2.push_next(&mut timeline_feat);
        }
        if chain.integer_dot {
            feat2 = feat2.push_next(&mut intdot_feat);
        }
        unsafe { instance.get_physical_device_features2(physical_device, &mut feat2) };
        // Core Vulkan 1.0 feature (no extension struct — `get_physical_device_features2` always
        // populates the chain's base `.features`). Several KV-cache dequant/attention shaders
        // (dequant_turbo_f16.comp, dequant_q8_f16.comp, attn_*.comp) declare SPIR-V's `Int16`
        // capability (16-bit integer arithmetic, e.g. GL_EXT_shader_explicit_arithmetic_types_int16
        // int16_t/uint16_t locals — distinct from `storageBuffer16BitAccess`, which only covers
        // 16-bit SSBO/UBO *storage*, not arithmetic): VUID-VkShaderModuleCreateInfo-pCode-08740
        // requires `shaderInt16` enabled on the DEVICE for that capability, same class of bug as the
        // `shaderIntegerDotProduct` one fixed below — detected via caps but never chained into
        // `device_ci`, so vkCreateShaderModule for those kernels violated the VUID under validation.
        let has_int16 = feat2.features.shader_int16 != 0;
        // Same 08740 class as `shaderInt16` above, for 64-bit integer arithmetic: the BDA arena
        // helper `native_weight_addr.glsl` (paged-MoE `-DPAGED` builds AND dense-streaming
        // `-DSTREAMED` builds) composes a 64-bit slot address from lo/hi u32 halves
        // (`uint64_t(hi) << 32 | uint64_t(lo)`, `GL_EXT_shader_explicit_arithmetic_types_int64`),
        // which emits SPIR-V's `Int64` capability — so `shaderInt64` MUST be enabled on the device
        // or vkCreateShaderModule for those kernels violates the VUID under validation. Core 1.0
        // feature; RADV/desktop support it universally, probed here for portability devices.
        let has_int64 = feat2.features.shader_int64 != 0;
        // Read AFTER the `feat2.features` access above: `feat2` holds a mutable borrow of every
        // pushed feature struct (incl. `bda_feat`) until its last use, so the pushed structs can
        // only be read once `feat2` itself is done being touched.
        // Vulkan 1.1 or later too: the pool chains `VkMemoryAllocateFlagsInfo` and
        // `VkMemoryDedicatedAllocateInfo` into every `vkAllocateMemory`, core in 1.1 (`Pool::new`).
        let has_bda = chain.bda
            && bda_feat.buffer_device_address != 0
            && dev_props.api_version >= vk::API_VERSION_1_1;
        // The external-semaphore all-reduce needs BOTH the fd extension and the timeline feature
        // (read here, after `feat2`'s last use, for the same borrow reason as `has_bda`).
        let has_ext_sem =
            has_ext_sem_fd && chain.timeline_semaphore && timeline_feat.timeline_semaphore != 0;
        let host_query_reset = chain.host_query_reset && host_reset_feat.host_query_reset != 0;
        let has_16bit_storage =
            chain.storage_16bit && storage16_feat.storage_buffer16_bit_access != 0;
        let has_8bit_storage = chain.storage_8bit && storage8_feat.storage_buffer8_bit_access != 0;
        // Hard requirement, not a fallback: the paged-MoE arena is addressed by a 64-bit device
        // pointer, so a device that cannot hand out one has no 64-bit address space for infr to
        // use. bufferDeviceAddress is core in Vulkan 1.2 and this backend targets 1.3, so on any
        // real target this never fires — it is the clean guard for a driver/portability layer that
        // somehow omits it, failing at init with a clear message instead of miscompiling a shader.
        if !has_bda {
            let p = unsafe { instance.get_physical_device_properties(physical_device) };
            let name = unsafe { CStr::from_ptr(p.device_name.as_ptr()) }
                .to_string_lossy()
                .into_owned();
            return Err(be(device_address_refusal(&name, p.api_version)));
        }
        let has_f16 = chain.shader_f16_int8 && f16_feat.shader_float16 != 0;
        let has_memmodel = chain.memory_model && memmodel_feat.vulkan_memory_model != 0;
        let has_memmodel_dev =
            chain.memory_model && memmodel_feat.vulkan_memory_model_device_scope != 0;
        let has_sgsize = chain.subgroup_size_control && sgsize_feat.subgroup_size_control != 0;
        let has_full_sg = chain.subgroup_size_control && sgsize_feat.compute_full_subgroups != 0;
        // ── subgroup width ── decided before the coopmat tiers below, which wave64 turns off.
        let (sg_mode, sg_ops) = {
            let mut sg_props = vk::PhysicalDeviceSubgroupProperties::default();
            let mut sgsize_props = vk::PhysicalDeviceSubgroupSizeControlProperties::default();
            let mut p2 = vk::PhysicalDeviceProperties2::default();
            if chain.subgroup_props {
                p2 = p2.push_next(&mut sg_props);
            }
            if chain.subgroup_size_control {
                p2 = p2.push_next(&mut sgsize_props);
            }
            unsafe { instance.get_physical_device_properties2(physical_device, &mut p2) };
            let probe = crate::caps::SubgroupProbe {
                size_control: has_sgsize,
                min: if has_sgsize {
                    sgsize_props.min_subgroup_size
                } else {
                    0
                },
                max: if has_sgsize {
                    sgsize_props.max_subgroup_size
                } else {
                    0
                },
                operations: sg_props.supported_operations,
                stages: sg_props.supported_stages,
            };
            let mode = crate::caps::subgroup_mode(&probe, vkcfg.force_wave64)
                .map_err(|e| be(format!("{e} — falling back to another backend")))?;
            (mode, probe.operations)
        };
        let wave64 = matches!(sg_mode, crate::caps::SubgroupMode::Wave64 { .. });
        // i8 (int8) shader storage/math — the same `shaderFloat16Int8` feature struct carries it.
        let has_int8 = chain.shader_f16_int8 && f16_feat.shader_int8 != 0;
        // Extension presence alone doesn't guarantee the FEATURE bit (a driver may advertise
        // VK_KHR_cooperative_matrix with cooperativeMatrix=false — enabling it then fails
        // create_device, the same failure class #32 fixed for memmodel/sgsize). This is the
        // PREREQUISITE (unit exists + usable); which COMPONENT TYPES it accepts is a separate
        // enumeration below — the ext bit does NOT imply f16 support (the spec only promises a unit
        // exists, not that it does f16), so we don't assume it.
        let has_coop_ext_feat = has_coop_matrix_ext && coopmat_feat.cooperative_matrix != 0;

        // Enumerate the device's cooperative-matrix configs ONCE — the AUTHORITATIVE source for
        // which component types AND tile dimensions the matrix unit accepts. Each config lists
        // m/n/k size + a/b/c/result types; the ext's presence alone tells us nothing about them.
        // Empty when the ext/feature is absent. Extract a Copy tuple — the returned structs borrow
        // the loader `cm`, so we can't let them outlive this block.
        type CoopmatConfig = (
            u32,
            u32,
            u32,
            vk::ComponentTypeKHR,
            vk::ComponentTypeKHR,
            vk::ComponentTypeKHR,
            vk::ComponentTypeKHR,
            vk::ScopeKHR,
        );
        let coopmat_configs: Vec<CoopmatConfig> = if has_coop_ext_feat {
            let cm = ash::khr::cooperative_matrix::Instance::new(entry, instance);
            unsafe { cm.get_physical_device_cooperative_matrix_properties(physical_device) }
                .map(|v| {
                    v.iter()
                        .filter(|p| p.scope == vk::ScopeKHR::SUBGROUP)
                        .map(|p| {
                            (
                                p.m_size,
                                p.n_size,
                                p.k_size,
                                p.a_type,
                                p.b_type,
                                p.c_type,
                                p.result_type,
                                p.scope,
                            )
                        })
                        .collect()
                })
                .unwrap_or_default()
        } else {
            Vec::new()
        };
        // Diagnostic: dump every enumerated (M,N,K,aType,bType,cType,resultType) — the definitive
        // list of what the matrix unit accepts, for bringing up new HW (RDNA4 fp8, bf16, Intel's
        // 8/8/16 tiles) and sanity-checking the per-type/per-dim detection below.
        // `debug.coopmat` (`INFR_DEBUG_COOPMAT=1`).
        if cfg.debug.coopmat {
            let raws: Vec<(u32, u32, u32, i32, i32, i32, i32)> = coopmat_configs
                .iter()
                .map(|&(m, n, k, a, b, c, r, _)| {
                    (m, n, k, a.as_raw(), b.as_raw(), c.as_raw(), r.as_raw())
                })
                .collect();
            tracing::info!(
                "[infr] coopmat configs (M,N,K,aType_raw,bType_raw,cType_raw,resultType_raw): \
                 {raws:?}"
            );
        }
        // f16 coopmat: configs with f16 A AND B operands (accumulator/result f16 or f32), reduced
        // to ONE chosen (M,N,K) tile by `select_coopmat_shape`'s preference order: 16x16x16 first
        // (the shape every production coopmat shader is built for — every `coopmat<...,16,16,...>`
        // declaration across gemm_coopmat*/gemm_warp/native_gemm*/attn_*/deltanet_prep), then
        // 8x8x16 (Intel Arc/ANV XMX — ONLY under the `gemm.cm8` tuning parameter, and only the
        // `native_gemm_warp` `_cm8` builds exist at that shape; the pick itself waits for the
        // tuning set, below). Component types alone are NOT sufficient — an Intel A770 (Mesa
        // ANV) advertises f16×f16→f32 only at M=8,N=8,K=16; creating our 16x16x16 pipeline on
        // such a device silently fails vkCreateComputePipelines (the segfault bug — the result
        // wasn't checked, see `create_compute_pipeline` below). Requiring the shape match here
        // makes an unsupported device fall back to the non-coopmat ladder instead of crashing.
        // Derived from the enumeration, not assumed from the ext bit. `has_coop_matrix` (any
        // usable f16 shape) keeps its downstream role (ext-enable, feature chain).
        // ── driver trust: the ONE place a vendor/driver id reaches a decision ────────────────────
        // Every other gate here is capability-first (probe, don't ask who made it), and that is why
        // new hardware needs no code. This exception exists because capability-first assumes the
        // device tells the truth, and llama.cpp has documented two drivers that do not — see
        // `caps::coopmat_trust` for both rules and their upstream citation. The verdict is applied
        // as a FILTER over the enumerated shape list below, so a shape this driver may not be
        // believed about never reaches the tile preference order.
        let device_probe = probe_device_facts(instance, physical_device, &dev_props, &has_ext);
        let device_arch = crate::caps::device_architecture(&device_probe);
        // A driver that never reported an id must not be PRINTED as one either (ash's `DriverId`
        // default is `AMD_PROPRIETARY`).
        let driver_label = if device_probe.driver_id_reported {
            format!("{:?}", device_probe.driver_id)
        } else {
            "driver-unreported".to_string()
        };
        let coopmat_trust = crate::caps::coopmat_trust(&device_probe, device_arch);
        match coopmat_trust {
            crate::caps::CoopmatTrust::Enumerated => {}
            crate::caps::CoopmatTrust::Tile8Only(why) if has_coop_matrix_ext => {
                tracing::warn!(
                    "[infr] cooperative matrix: 16x16x16 REFUSED on this device ({device_arch:?}, \
                     {driver_label}) — {why}"
                );
            }
            crate::caps::CoopmatTrust::Refused(why) if has_coop_matrix_ext => {
                tracing::warn!(
                    "[infr] cooperative matrix REFUSED on this device ({device_arch:?}, \
                     {driver_label}) — {why}"
                );
            }
            // The device enumerates no coopmat at all: nothing to refuse, so stay silent.
            _ => {}
        }
        let trusted = |&&(m, n, k, ..): &&CoopmatConfig| {
            crate::caps::coopmat_shape_trusted(coopmat_trust, (m, n, k))
        };

        // ── VK_NV_cooperative_matrix2 ───────────────────────────────────────────────────────────
        // Gates opt-in coopmat2 kernels (such as `gemm_f8cm.coopmat2`'s `coopMatPerElementNV`
        // epilogue). Runs the full `caps::check_coopmat2_support` gate and reports it on the
        // startup banner — the extension string alone says almost nothing. Warn only when the
        // extension IS advertised and the gate still says no; silent on devices that lack it.
        let coopmat2_probe = probe_coopmat2(entry, instance, physical_device, &has_ext, has_bda);
        let coopmat2 = crate::caps::check_coopmat2_support(&coopmat2_probe);
        if let (true, Err(why)) = (coopmat2_probe.has_ext, &coopmat2) {
            tracing::warn!(
                "[infr] VK_NV_cooperative_matrix2 advertised but NOT usable on this device \
                 ({device_arch:?}, {driver_label}) — {why}"
            );
        }

        // ── capabilities ───────────────────────────────────────────────────────
        // Query base limits + the subgroup-size range together via properties2 (the coopmat GEMM
        // pins requiredSubgroupSize=32, so the fallback ladder needs to know whether 32 is in range).
        let mut sgsize_props = vk::PhysicalDeviceSubgroupSizeControlProperties::default();
        // Maintenance3 (core in Vulkan 1.1) carries `maxMemoryAllocationSize` — the weight arena
        // splits its up-front reservation into blocks no larger than this.
        let mut maint3_props = vk::PhysicalDeviceMaintenance3Properties::default();
        // Float controls (core in Vulkan 1.2) say whether a shader may declare its f16 rounding.
        let mut float_controls = vk::PhysicalDeviceFloatControlsProperties::default();
        let mut props2 = vk::PhysicalDeviceProperties2::default();
        if chain.subgroup_size_control {
            props2 = props2.push_next(&mut sgsize_props);
        }
        if chain.maintenance3 {
            props2 = props2.push_next(&mut maint3_props);
        }
        if chain.float_controls {
            props2 = props2.push_next(&mut float_controls);
        }
        unsafe { instance.get_physical_device_properties2(physical_device, &mut props2) };
        let props = props2.properties;
        let rte_f16_supported = float_controls.shader_rounding_mode_rte_float16 == vk::TRUE;
        // 0 = not reported → fall back to the Vulkan-guaranteed floor (2^30 = 1 GiB).
        let max_mem_alloc_size = if maint3_props.max_memory_allocation_size == 0 {
            1 << 30
        } else {
            maint3_props.max_memory_allocation_size
        };
        let device_name = unsafe { CStr::from_ptr(props.device_name.as_ptr()) }
            .to_string_lossy()
            .into_owned();
        // (0,0) when subgroup-size-control is unsupported: can't pin any size — the adapter treats
        // that as "no 32-pin available" and uses the driver's default subgroup for the fallback.
        // Under `kernels.vulkan.force_wave64` the range reads [64, 64], so every tier decision
        // downstream sees what a wave64-only device would report.
        let (subgroup_min, subgroup_max) = match sg_mode {
            crate::caps::SubgroupMode::Wave64 { forced: true } => (64, 64),
            _ if has_sgsize => (
                sgsize_props.min_subgroup_size,
                sgsize_props.max_subgroup_size,
            ),
            _ => (0, 0),
        };
        // The subgroup width itself was settled above (`sg_mode`), before the coopmat tiers.
        check_required_features(has_int8, has_full_sg)?;
        match sg_mode {
            crate::caps::SubgroupMode::Native => {}
            crate::caps::SubgroupMode::Wave64 { forced: false } => tracing::info!(
                "[infr] wave64-only device: running the wave32 kernels on 32-lane virtual \
                 subgroups; cooperative-matrix tiers off"
            ),
            crate::caps::SubgroupMode::Wave64 { forced: true } => tracing::warn!(
                "[infr] kernels.vulkan.force_wave64: running the wave64 emulation on a device that \
                 can pin 32 (testing only); cooperative-matrix tiers off"
            ),
        }

        // ── integrated GPU + compute-unit count ───────────────────────────────────────────────
        // An iGPU/APU is NOT just "a slow discrete card": it is forced onto the non-coopmat kernel
        // tier (RDNA2/Raphael enumerates no cooperative matrix at all) AND carries ~1/50th the
        // compute, so a prefill chunk sized for a 96-CU card becomes a single multi-SECOND command
        // buffer — past the ~10 s `gfx`-ring watchdog it is a GPU reset, not merely slow. Detect the
        // device class here and let the seam bound its per-submit work (`Capabilities::integrated`).
        let integrated = props.device_type == vk::PhysicalDeviceType::INTEGRATED_GPU;
        // Shader-core count (0 = unknown), from whichever of the four per-vendor sources this
        // device actually reports — see `caps::shader_core_count`, which owns that order. The
        // property structs it reads were already chained by `probe_device_facts` above; nothing here
        // queries the device again.
        let compute_units = crate::caps::shader_core_count(&device_probe);

        // f16 coopmat: the trusted configs with f16 A AND B operands (accumulator/result f16 or
        // f32), reduced to ONE tile by `caps::select_f16_coopmat_shape` (see the shape notes
        // above). The capability masks (`kernels.vulkan.f16` / `coopmat`) and wave64 drop the
        // tier here: f16 is a coopmat prerequisite, so `!f16` ⇒ NO coopmat too — preserve that
        // AND, it is not a bug. A cooperative matrix spans the whole subgroup, so `wave64.glsl`'s
        // 32-lane halves cannot hold the fragment layout every coopmat kernel here is written for.
        // The tile is picked twice: without the 8x8x16 opt-in for the tuning facts (only a
        // 16x16x16 tile sets `matrix_units`, so the opt-in cannot move them), then with the
        // resolved `gemm.cm8` below, which is the tile the device is created with.
        let f16c = vk::ComponentTypeKHR::FLOAT16;
        let trusted_f16: Vec<(u32, u32, u32)> = coopmat_configs
            .iter()
            .filter(trusted)
            .filter(|&&(_, _, _, a, b, _, _, _)| a == f16c && b == f16c)
            .map(|&(m, n, k, ..)| (m, n, k))
            .collect();
        let has_f16 = has_f16 && vkcfg.f16;
        let f16_coopmat_usable = has_f16 && vkcfg.coopmat && !wave64;
        let pins_16 = has_sgsize
            && sgsize_props.min_subgroup_size <= 16
            && 16 <= sgsize_props.max_subgroup_size;
        let f16_shape = |gemm_cm8: bool| {
            crate::caps::select_f16_coopmat_shape(
                trusted_f16.iter().copied(),
                gemm_cm8,
                f16_coopmat_usable,
                pins_16,
            )
        };

        // ── tuning: every per-device kernel parameter, resolved once ──────────────────────────
        // The table's generic defaults, its matching rows, then the user's tuning file, config,
        // environment and command line (`tuning::resolve`). A value the user wrote that fails
        // validation refuses the device here, naming where it came from.
        let facts = tuning::DeviceFacts {
            name: device_name.clone(),
            vendor_id: device_probe.vendor_id,
            device_id: device_probe.device_id,
            driver: device_probe
                .driver_id_reported
                .then(|| tuning::driver_name(device_probe.driver_id)),
            driver_version: props.driver_version,
            arch: tuning::arch_name(device_arch),
            integrated,
            compute_units,
            subgroup_min,
            subgroup_max,
            wave64: matches!(sg_mode, crate::caps::SubgroupMode::Wave64 { .. }),
            max_shared_memory: props.limits.max_compute_shared_memory_size,
            matrix_units: f16_shape(false) == Some(infr_core::COOPMAT_TILE_16),
            dot_accelerated: device_probe.dot4x8_signed_accelerated,
        };
        let tuning::resolve::Resolved {
            tuning: mut tuned,
            report: mut tuning_report,
        } = tuning::resolve::resolve(&facts, &cfg).map_err(be)?;
        let coopmat_f16 = f16_shape(tuned.gemm_cm8);
        // `gemm.cm8` is a tester's A/B switch, so say whether it engaged: on a 16x16x16 device,
        // or one with no usable 8x8x16 f16 tile, it changes nothing and the kernel set is the
        // default one.
        match crate::caps::settle_gemm_cm8(&mut tuned.gemm_cm8, coopmat_f16) {
            Ok(false) => {}
            Ok(true) => tracing::info!(
                "[infr] gemm.cm8: 8x8x16 f16 coopmat selected — native_gemm_warp _cm8 prefill \
                 tier live (other coopmat families stay on their non-coopmat fallbacks)"
            ),
            Err(why) => {
                tracing::warn!("[infr] gemm.cm8 has no effect: {why} — kernel set unchanged");
                tuning_report.note("gemm.cm8", why);
            }
        }
        // f8 coopmat: configs with fp8 E4M3 A AND B operands, 16x16x16 ONLY (`native_gemm_f8cm_q8_0`
        // declares `floate4m3_t` operands, so E5M2-only configs are rejected by
        // `select_coopmat_f8_shape`). Also requires the float8 extension + feature bit. NEVER Some
        // on RDNA3 (enumerates no fp8 config).
        let coopmat_f8 = crate::caps::select_coopmat_f8_shape(
            coopmat_configs
                .iter()
                .filter(trusted)
                .map(|&(m, n, k, a, b, _, _, _)| (m, n, k, a.as_raw(), b.as_raw())),
        )
        // The shader declares `floate4m3_t` coopmat operands, so the tier needs the extension AND
        // `shaderFloat8CooperativeMatrix` — not merely an enumerated fp8 config.
        .filter(|_| has_f8_ext && post_ash.f8_coopmat);
        // f4 coopmat: subgroup-scoped configs with FP4 E2M1 A AND B operands, FLOAT32 C/result +
        // `VK_EXT_shader_ocp_microscaling_types` (`shaderFloat4`). False on all pre-Blackwell /
        // pre-CDNA4 hardware.
        let coopmat_f4 =
            crate::caps::select_coopmat_f4_shape(coopmat_configs.iter().filter(trusted).map(
                |&(m, n, k, a, b, c, r, scope)| (m, n, k, a.as_raw(), b.as_raw(), c, r, scope),
            ))
            .filter(|_| has_ocp_ext && post_ash.f4);
        // bf16 coopmat: BFLOAT16 A AND B operands, 16x16x16 only. Confirmed on RDNA4/Navi44
        // (bf16×bf16→bf16 and →f32); RDNA3 enumerates none. Same discipline as f8/f16 above.
        let coopmat_bf16 = crate::caps::select_coopmat_shape(
            coopmat_configs
                .iter()
                .filter(trusted)
                .filter(|&&(_, _, _, a, b, _, _, _)| {
                    a.as_raw() == crate::caps::CT_BF16 && b.as_raw() == crate::caps::CT_BF16
                })
                .map(|&(m, n, k, ..)| (m, n, k)),
            false,
        )
        // `native_gemm_warp.comp`'s -DBF16CM build declares `bfloat16_t` coopmat operands
        // (GL_EXT_bfloat16), so the tier needs the extension AND `shaderBFloat16CooperativeMatrix`
        // enabled on the device, not just a bf16 config in the enumeration.
        .filter(|_| has_bf16_ext && post_ash.bf16_coopmat);
        // i8 coopmat: configs with SINT8 A AND B operands and a SINT32 result, 16x16x16 only (the
        // shape every int8 coopmat shader here uses) — same discipline as `coopmat_f16`'s shape
        // selection above. DETECTION ONLY (see the `coopmat_i8` doc comment on `Capabilities`): the
        // standalone `coopmat_int8_test` harness confirmed this exact config (SINT8xSINT8->SINT32,
        // subgroup-pinned 32, A RowMajor/B ColumnMajor) dispatches correctly on this driver, but
        // int8 coopmat hung an OLDER Mesa (commit ad82a77) despite enumerating fine there too — so
        // detection alone does NOT make this capability a safe default; the adapter requires
        // `gemm.i8_coopmat_q8` in addition to `caps.i8_coopmat()`, AND that the accumulator-layout
        // known-answer probe recognised this driver's layout (`verify_i8_coopmat_layout`), before
        // ever dispatching the kernel.
        let i8c = vk::ComponentTypeKHR::SINT8;
        let i32c = vk::ComponentTypeKHR::SINT32;
        let coopmat_i8 = crate::caps::select_coopmat_shape(
            coopmat_configs
                .iter()
                .filter(trusted)
                .filter(|&&(_, _, _, a, b, _, r, _)| a == i8c && b == i8c && r == i32c)
                .map(|&(m, n, k, ..)| (m, n, k)),
            false,
        );

        // ── force-disable capabilities for fallback-path testing on capable HW ──
        // These knobs drop a DETECTED capability so the next kernel tier down is exercised on a
        // device that actually has the feature — otherwise the portability fallbacks are only
        // reachable on hardware we may not own. `Capabilities` stays a PROBE result (no config
        // fields on it, nothing downstream re-reads a knob), and the config MASKS the probe at
        // construction: the f16 and coopmat masks in the f16 tile pick above, the rest below.
        // Applied before the ext list / feature chain so a forced-off feature is genuinely NOT
        // enabled on the device (a faithful simulation, not just a caps flag flip). Dropping the
        // f16 tile drops every coopmat sub-tier below with it.
        // `has_coop_matrix` = ANY usable f16 coopmat shape — drives the ext enable + feature
        // chain below. On a 16x16x16 device this is exactly the old boolean; on an 8x8x16-only
        // device it is false unless `gemm.cm8` selected the 8x8x16 shape above (default OFF:
        // the ext is then NOT enabled, byte-identical to the pre-shape-table behavior there).
        let has_coop_matrix = coopmat_f16.is_some();
        // f8 coopmat is a coopmat sub-tier, so dropping coopmat drops it too.
        let coopmat_f8 = coopmat_f8.filter(|_| has_coop_matrix);
        // f4 coopmat: same coopmat sub-tier dependency.
        let coopmat_f4 = coopmat_f4.filter(|_| has_coop_matrix);
        let has_f4_coopmat = coopmat_f4.is_some();
        // bf16 coopmat: same coopmat sub-tier dependency (rides the coopmat device-feature enable).
        let coopmat_bf16 = coopmat_bf16.filter(|_| has_coop_matrix);
        // i8 coopmat rides the SAME device feature enable (coopmat_ci is only chained into
        // device_ci below when `has_coop_matrix`) — without it the extension isn't enabled on the
        // logical device even if int8 configs were enumerated, so this is a real dependency, not
        // just symmetry with coopmat_f8 above. `!coopmat`/`!f16` drop it too.
        let coopmat_i8 = coopmat_i8.filter(|_| has_coop_matrix);
        // Scalar/dot post-ash capabilities (independent of coopmat, so masking coopmat off still
        // keeps scalar/dot bf16 and f8 enabled when supported by the device).
        let has_bf16 = has_bf16_ext && post_ash.bf16_type;
        let has_bf16_dot = has_bf16_ext && post_ash.bf16_dot;
        let has_f8 = has_f8_ext && post_ash.f8;
        let has_coopmat2 = coopmat2.is_ok() && has_coop_matrix;
        let has_coopvec = has_coopvec_ext && post_ash.coopvec;
        // What the coopvec GEMVs need beyond the feature bit: the F16-input / F16-matrix /
        // F32-result combination in the device's property list, and the memory model their SPIR-V
        // declares.
        let has_coopvec_f16_f32 = has_coopvec
            && has_memmodel
            && crate::caps::coopvec_f16_f32_supported(probe_coopvec_combos(
                entry,
                instance,
                physical_device,
                has_coopvec_ext,
            ));
        let has_subgroup_rotate = has_subgroup_rotate_ext && post_ash.subgroup_rotate;
        let enable_bf16_ext = has_bf16 || has_bf16_dot || coopmat_bf16.is_some();
        let enable_f8_ext = has_f8 || coopmat_f8.is_some();
        // Packed i8 dot (dp4a): requires exposure (core 1.3 or the extension), feature bit, AND
        // hardware acceleration (`integerDotProduct4x8BitPackedSignedAccelerated`) — software-
        // emulated paths are slower than native float and are treated as unavailable.
        let i8_dot_detected = crate::caps::i8_dot_available(
            dev_props.api_version,
            has_i8_dot_ext,
            intdot_feat.shader_integer_dot_product != 0,
            device_probe.dot4x8_signed_accelerated,
        );
        let has_i8_dot = i8_dot_detected && vkcfg.i8_dot;
        // Extend the `debug.coopmat` dump with the CHOSEN shape per component type (the raw
        // enumeration is printed above, before selection).
        if cfg.debug.coopmat {
            tracing::info!(
                "[infr] coopmat chosen shapes (M,N,K): f16={coopmat_f16:?} bf16={coopmat_bf16:?} \
                 f8={coopmat_f8:?} f4={coopmat_f4:?} i8={coopmat_i8:?}"
            );
        }

        // ── build extension name list (only available ones) ────────────────────
        let mut ext_ptrs: Vec<*const std::ffi::c_char> = Vec::new();
        if has_coop_matrix {
            ext_ptrs.push(c"VK_KHR_cooperative_matrix".as_ptr());
        }
        if has_16bit_storage && has_16bit_storage_ext {
            ext_ptrs.push(c"VK_KHR_16bit_storage".as_ptr());
        }
        if has_8bit_storage && has_8bit_storage_ext {
            ext_ptrs.push(c"VK_KHR_8bit_storage".as_ptr());
        }
        if (has_f16 || has_int8) && dev_props.api_version < vk::API_VERSION_1_2 && has_f16_int8_ext
        {
            ext_ptrs.push(c"VK_KHR_shader_float16_int8".as_ptr());
        }
        if (has_memmodel || has_memmodel_dev)
            && dev_props.api_version < vk::API_VERSION_1_2
            && has_memmodel_ext
        {
            ext_ptrs.push(c"VK_KHR_vulkan_memory_model".as_ptr());
        }
        if has_bda && dev_props.api_version < vk::API_VERSION_1_2 && has_bda_ext {
            ext_ptrs.push(c"VK_KHR_buffer_device_address".as_ptr());
        }
        if has_ext_sem && dev_props.api_version < vk::API_VERSION_1_2 && has_timeline_ext {
            ext_ptrs.push(c"VK_KHR_timeline_semaphore".as_ptr());
        }
        if host_query_reset && dev_props.api_version < vk::API_VERSION_1_2 && has_host_reset_ext {
            ext_ptrs.push(c"VK_EXT_host_query_reset".as_ptr());
        }
        if (has_sgsize || has_full_sg)
            && dev_props.api_version < vk::API_VERSION_1_3
            && has_sgsize_ext
        {
            ext_ptrs.push(c"VK_EXT_subgroup_size_control".as_ptr());
        }
        if has_subgroup_ext {
            ext_ptrs.push(c"VK_KHR_shader_subgroup_extended_types".as_ptr());
        }
        if has_mem_budget {
            ext_ptrs.push(c"VK_EXT_memory_budget".as_ptr());
        }
        if has_push_descriptor {
            ext_ptrs.push(c"VK_KHR_push_descriptor".as_ptr());
        }
        // The int8 dp4a decode GEMVs (native_mmv.comp, native_mmv_mrow.comp, native_mmv_id_q4_k.comp,
        // mul_mat_vec_q.comp's dotPacked builtins) compile to SPIR-V with the DotProduct /
        // DotProductInput4x8BitPacked capabilities, which VUID-VkShaderModuleCreateInfo-pCode-08740
        // requires `shaderIntegerDotProduct` to be enabled on the DEVICE when `has_i8_dot` is true.
        // On 1.3 the feature is core, so the extension is enabled only where the driver lists it.
        if has_i8_dot && has_i8_dot_ext {
            ext_ptrs.push(c"VK_KHR_shader_integer_dot_product".as_ptr());
        }
        // bf16/fp8: enabled whenever ANY scalar, dot, or coopmat feature bit for the extension is
        // supported (decoupled from coopmat_* so scalar/dot kernels can key off `caps.bf16` /
        // `caps.bf16_dot` / `caps.f8` without VUID violations). The matching feature structs are
        // chained into `device_ci` below with only the active bits set.
        if enable_bf16_ext {
            ext_ptrs.push(c"VK_KHR_shader_bfloat16".as_ptr());
        }
        if enable_f8_ext {
            ext_ptrs.push(c"VK_EXT_shader_float8".as_ptr());
        }
        if has_f4_coopmat {
            ext_ptrs.push(c"VK_EXT_shader_ocp_microscaling_types".as_ptr());
        }
        if has_coopmat2 {
            ext_ptrs.push(c"VK_NV_cooperative_matrix2".as_ptr());
        }
        if has_coopvec {
            ext_ptrs.push(c"VK_NV_cooperative_vector".as_ptr());
        }
        if has_subgroup_rotate {
            ext_ptrs.push(c"VK_KHR_shader_subgroup_rotate".as_ptr());
        }
        // External-memory fd ops + dma-buf handle type for the cross-device P2P transport (gated —
        // see the probe above). `VK_KHR_external_memory` itself is core in 1.1 and needs no enable.
        if has_ext_mem_fd {
            ext_ptrs.push(c"VK_KHR_external_memory_fd".as_ptr());
        }
        if has_ext_mem_dma_buf {
            ext_ptrs.push(c"VK_EXT_external_memory_dma_buf".as_ptr());
        }
        if has_ext_mem_host {
            ext_ptrs.push(c"VK_EXT_external_memory_host".as_ptr());
        }
        // External-semaphore fd ops for the tensor-parallel all-reduce's GPU-side cross-device sync
        // (gated). `VK_KHR_external_semaphore` is core in 1.1 (no enable); the timeline-semaphore
        // feature is enabled via `timeline_sem_ci` chained into `device_ci` below.
        if has_ext_sem {
            ext_ptrs.push(c"VK_KHR_external_semaphore_fd".as_ptr());
        }
        // A portability (layered) device REQUIRES VK_KHR_portability_subset to be enabled when
        // it advertises it (Vulkan valid-usage rule); MoltenVK does.
        if has_ext(c"VK_KHR_portability_subset") {
            ext_ptrs.push(c"VK_KHR_portability_subset".as_ptr());
        }
        // Diagnostics only: lets a lost device say what faulted (`gpu_wait::fault_report`).
        // Enabled wherever offered; nothing reads it until the device is lost.
        let has_device_fault =
            gpu_wait::device_fault_supported(instance, physical_device, &has_ext);
        if has_device_fault {
            ext_ptrs.push(ash::ext::device_fault::NAME.as_ptr());
        }

        // `attn_flash_sg` passes each row's correction by shuffle and votes on the rescale skip,
        // operations the device gate does not require: without them the build falls back to the
        // warp kernel rather than failing to create.
        if let Err(why) = crate::caps::settle_flash_sg_rows(&mut tuned.flash_sg_rows, sg_ops) {
            tuning_report.note("attn_flash.sg_rows", why);
        }
        // The opt-in coopmat2 builds need the coopmat2 gate and their operand tier; without them
        // the dispatch gates keep the parameter from acting, and the report says why.
        if let Err(why) =
            crate::caps::settle_flash_coopmat2(&mut tuned.flash_coopmat2, has_coopmat2, coopmat_f16)
        {
            tuning_report.note("attn_flash.coopmat2", why);
        }
        if let Err(why) = crate::caps::settle_gemm_f8cm_coopmat2(
            &mut tuned.gemm_f8cm_coopmat2,
            has_coopmat2,
            coopmat_f8,
        ) {
            tuning_report.note("gemm_f8cm.coopmat2", why);
        }

        // ── compute queue family ───────────────────────────────────────────────
        // `queue.family` (see `tuning::families`) decides between a COMPUTE-only family and the
        // universal one; `pick_queue_family` holds the rule, including the refusal of a family
        // that writes no timestamps.
        let qf_props =
            unsafe { instance.get_physical_device_queue_family_properties(physical_device) };
        let (queue_family_index, queue_outcome) =
            Self::pick_queue_family(&qf_props, tuned.queue_family)
                .ok_or_else(|| be("no compute queue family found"))?;
        let chosen_family = &qf_props[queue_family_index as usize];
        // One line for the log and for `infr tune show`: the family, and why it was picked.
        let queue_note = format!(
            "queue family {queue_family_index} ({}, timestampValidBits {}): {}",
            if chosen_family.queue_flags.contains(vk::QueueFlags::GRAPHICS) {
                "universal: graphics and compute"
            } else {
                "compute-only"
            },
            chosen_family.timestamp_valid_bits,
            queue_outcome.reason()
        );
        let queue_setting = tuned.queue_family.name();
        if queue_outcome.warns(tuned.queue_family) {
            tracing::warn!("[infr] vulkan: queue.family = {queue_setting}, picked {queue_note}");
        } else {
            tracing::info!("[infr] vulkan: queue.family = {queue_setting}, picked {queue_note}");
        }
        tuning_report.note("queue.family", &format!("picked {queue_note}"));
        // `memory.wddm_budget_pct` caps only a Windows discrete device (`ceiling_kind`); say so
        // where nothing reads it, so `infr tune show` does not print a value that does nothing.
        if !cfg!(windows) {
            tuning_report.note("memory.wddm_budget_pct", "unread: this is not Windows");
        } else if integrated {
            tuning_report.note(
                "memory.wddm_budget_pct",
                "unread: the device has unified memory",
            );
        }
        // `memory.retain_mib` keeps empty blocks the guard sees only through a live budget: without
        // one it charges allocations from `device_used`, which a kept block is not in, so the pool
        // keeps none beyond a type's last (`pool::BlockSizing::from_tuning`).
        if !has_mem_budget {
            if tuned.retain_mib > 0 {
                tracing::warn!(
                    "[infr] vulkan: memory.retain_mib = {} is ignored: the device reports no \
                     VK_EXT_memory_budget, so the guard could not see the blocks it keeps",
                    tuned.retain_mib
                );
            }
            tuning_report.note("memory.retain_mib", "forced to 0: no VK_EXT_memory_budget");
        }
        // Per-segment GPU timing for the submit splitter (`ForwardClock`): usable only when the
        // chosen queue family writes timestamps at all.
        let segment_ts_bits = chosen_family.timestamp_valid_bits;
        let segment_ts_period = (segment_ts_bits > 0)
            .then_some(dev_props.limits.timestamp_period)
            .filter(|p| *p > 0.0);

        // ── logical device ─────────────────────────────────────────────────────
        let priorities = [1.0f32];
        let queue_ci = vk::DeviceQueueCreateInfo::default()
            .queue_family_index(queue_family_index)
            .queue_priorities(&priorities);

        // Feature chain — needed for cooperative-matrix kernels:
        //   shaderFloat16 (f16 math), 16-bit storage (f16 SSBOs), Vulkan memory model
        //   (required by coopmat), cooperativeMatrix itself.
        let mut shader_f16_ci = vk::PhysicalDeviceShaderFloat16Int8Features::default()
            .shader_float16(has_f16)
            .shader_int8(has_int8);
        let mut storage16_ci = vk::PhysicalDevice16BitStorageFeatures::default()
            .storage_buffer16_bit_access(has_16bit_storage);
        let mut storage8_ci = vk::PhysicalDevice8BitStorageFeatures::default()
            .storage_buffer8_bit_access(has_8bit_storage);
        let mut memmodel_ci = vk::PhysicalDeviceVulkanMemoryModelFeatures::default()
            .vulkan_memory_model(has_memmodel)
            .vulkan_memory_model_device_scope(has_memmodel_dev);
        // Chained below only when `has_coop_matrix` (ext AND probed feature) — see the probe.
        let mut coopmat_ci =
            vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default().cooperative_matrix(true);
        // Lets us pin the subgroup size to 32 (RDNA3 coopmat is wave32) for the tiled GEMM.
        let mut sgsize_ci = vk::PhysicalDeviceSubgroupSizeControlFeatures::default()
            .subgroup_size_control(has_sgsize)
            .compute_full_subgroups(has_full_sg);
        // Chained below only when `has_i8_dot` — see the ext_ptrs comment above.
        let mut intdot_ci = vk::PhysicalDeviceShaderIntegerDotProductFeatures::default()
            .shader_integer_dot_product(true);
        // Buffer-device-address — hard-required above, so always enabled (the paged-MoE arena is
        // addressed by a `VkDeviceAddress`). Core in 1.2, promoted from VK_KHR_buffer_device_address,
        // so it needs no device extension on a 1.3 device — only the feature enable.
        let mut bda_ci =
            vk::PhysicalDeviceBufferDeviceAddressFeatures::default().buffer_device_address(true);
        // Timeline semaphore — enabled only when the external-semaphore all-reduce path is available
        // (chained below when `has_ext_sem`).
        let mut timeline_sem_ci =
            vk::PhysicalDeviceTimelineSemaphoreFeatures::default().timeline_semaphore(true);

        // Core 1.0 features (shaderInt16 — see the probe comment above): passed via
        // `enabled_features`, NOT a pNext-chained `PhysicalDeviceFeatures2` (the two are mutually
        // exclusive per the spec; this device_ci never chains `PhysicalDeviceFeatures2` itself, only
        // extension-specific feature structs, so `enabled_features` is the correct, conflict-free
        // slot for it).
        let core_features = vk::PhysicalDeviceFeatures::default()
            .shader_int16(has_int16)
            .shader_int64(has_int64);
        let mut device_ci = vk::DeviceCreateInfo::default()
            .queue_create_infos(std::slice::from_ref(&queue_ci))
            .enabled_extension_names(&ext_ptrs)
            .enabled_features(&core_features);
        if has_f16 || has_int8 {
            device_ci = device_ci.push_next(&mut shader_f16_ci);
        }
        if has_16bit_storage {
            device_ci = device_ci.push_next(&mut storage16_ci);
        }
        if has_8bit_storage {
            device_ci = device_ci.push_next(&mut storage8_ci);
        }
        if has_memmodel || has_memmodel_dev {
            device_ci = device_ci.push_next(&mut memmodel_ci);
        }
        if has_sgsize || has_full_sg {
            device_ci = device_ci.push_next(&mut sgsize_ci);
        }
        if has_bda {
            device_ci = device_ci.push_next(&mut bda_ci);
        }
        if has_i8_dot {
            device_ci = device_ci.push_next(&mut intdot_ci);
        }
        if has_coop_matrix {
            device_ci = device_ci.push_next(&mut coopmat_ci);
        }
        if has_ext_sem {
            device_ci = device_ci.push_next(&mut timeline_sem_ci);
        }
        let mut host_reset_ci =
            vk::PhysicalDeviceHostQueryResetFeatures::default().host_query_reset(true);
        if host_query_reset {
            device_ci = device_ci.push_next(&mut host_reset_ci);
        }
        let mut fault_ci = vk::PhysicalDeviceFaultFeaturesEXT::default().device_fault(true);
        if has_device_fault {
            device_ci = device_ci.push_next(&mut fault_ci);
        }
        // Post-ash feature structs (see `vkext`): chained by hand, asking for only the bits that
        // survived capability selection and masking (so masking coopmat off never requests
        // `shader*CooperativeMatrix` without `VK_KHR_cooperative_matrix`). All structs must
        // outlive `create_device`, which the block below guarantees.
        let post_ash_enable = crate::vkext::PostAshFeatures {
            bf16_type: has_bf16,
            bf16_dot: has_bf16_dot,
            bf16_coopmat: coopmat_bf16.is_some(),
            f8: has_f8,
            f8_coopmat: coopmat_f8.is_some(),
            f4: has_f4_coopmat,
            coopvec: has_coopvec,
            subgroup_rotate: has_subgroup_rotate,
        };
        let mut bf16_ci = crate::vkext::ShaderBfloat16Features::enable(&post_ash_enable);
        let mut f8_ci = crate::vkext::ShaderFloat8Features::enable(&post_ash_enable);
        let mut ocp_ci = crate::vkext::ShaderOcpMicroscalingFeatures::enable(&post_ash_enable);
        let mut coopmat2_ci = crate::vkext::Coopmat2FeaturesNv::enable_all();
        let mut coopvec_ci = crate::vkext::CooperativeVectorFeaturesNv::enable(&post_ash_enable);
        let mut sgrot_ci = crate::vkext::ShaderSubgroupRotateFeatures::enable(&post_ash_enable);
        if enable_bf16_ext {
            unsafe { crate::vkext::chain_into_device_ci(&mut device_ci, &mut bf16_ci) };
        }
        if enable_f8_ext {
            unsafe { crate::vkext::chain_into_device_ci(&mut device_ci, &mut f8_ci) };
        }
        if has_f4_coopmat {
            unsafe { crate::vkext::chain_into_device_ci(&mut device_ci, &mut ocp_ci) };
        }
        if has_coopmat2 {
            unsafe { crate::vkext::chain_into_device_ci(&mut device_ci, &mut coopmat2_ci) };
        }
        if has_coopvec {
            unsafe { crate::vkext::chain_into_device_ci(&mut device_ci, &mut coopvec_ci) };
        }
        if has_subgroup_rotate {
            unsafe { crate::vkext::chain_into_device_ci(&mut device_ci, &mut sgrot_ci) };
        }

        let device = unsafe { instance.create_device(physical_device, &device_ci, None) }
            .map_err(|e| be(format!("create_device: {e}")))?;
        // Register the device so any Err below (subgroup-32/env guards, allocator build) destroys
        // it instead of leaking it — see `DeviceCleanup` above.
        cleanup.device = Some(device.clone());

        let queue = unsafe { device.get_device_queue(queue_family_index, 0) };

        // ── command pool ───────────────────────────────────────────────────────
        let cmd_pool = unsafe {
            device.create_command_pool(
                &vk::CommandPoolCreateInfo::default()
                    .queue_family_index(queue_family_index)
                    .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                None,
            )
        }
        .map_err(|e| be(format!("create_command_pool: {e}")))?;
        // Register the pool too, so a later Err frees it alongside the device.
        cleanup.pool = cmd_pool;

        // ── sg_pref: pinned subgroup size for the decode GEMV/reduction family ────────────────
        // `device.sg_pref`: its generic default is the capability rule in `tuning::families`; a
        // value other than 16 or 32 was refused by the resolver above, which names the setting. A
        // 16 the device cannot pin (e.g. `INFR_TUNE=device.sg_pref=16` on RADV wave32:
        // subgroup_min == 32) already came back as 32, with a warning,
        // so the report and its hash carry the width in use (`tuning::families::in_use`). 32 is
        // always pinnable here (hard-required above).
        let sg_pref = tuned.sg_pref;

        let caps = Capabilities {
            name: device_name,
            f16: has_f16,
            coopmat_f16,
            // Extension AND feature bit, like every other capability here (see `vkext`).
            f8: has_f8,
            coopmat_f8,
            f4_coopmat: has_f4_coopmat,
            i8: has_int8,
            i8_dot: has_i8_dot,
            coopmat_i8,
            bf16: has_bf16,
            bf16_dot: has_bf16_dot,
            coopmat_bf16,
            coopmat2: has_coopmat2,
            coopvec: has_coopvec,
            coopvec_f16_f32: has_coopvec_f16_f32,
            subgroup_min,
            subgroup_max,
            sg_pref,
            subgroup_rotate: has_subgroup_rotate,
            integrated,
            compute_units,
            default_ubatch: Some(tuned.submit_ubatch_rows),
            buffer_device_address: has_bda,
            max_shared_memory_bytes: props.limits.max_compute_shared_memory_size,
            // An INTEGRATED_GPU has no VRAM to be separate FROM: its "device-local" heap is system
            // DDR reached through the GART (proven on RADV RAPHAEL_MENDOCINO — see `vram_info`,
            // which is the only consumer that matters today). A DISCRETE_GPU is never UMA, and
            // that is the class this must not perturb, so key off the device type exactly like
            // `integrated` above (llama.cpp's Vulkan backend sets its `uma` flag the same way).
            // Note this is a strictly WEAKER claim than `integrated`, which additionally means
            // "submits must stay under a TDR watchdog" — the two happen to coincide on Vulkan.
            unified_memory: integrated,
            // The seam adapter records the decode graph once and replays it (params-driven `_dyn`
            // kernels); the runner compiles the eligible qwen3 decode graph once.
            decode_replay: true,
            combined_gu: true,
            embed_gather: true,
            gpu_sample: true,
            argmax_rows: true,
            argmax_prob: true,
            // Fused per-head RMSNorm + SiLU gate multiply (qwen35 DeltaNet z-gate) — the
            // `rmsnorm_gate` kernel (rmsnorm.comp's -DGATE build). Collapses QkNorm→GatedAct's
            // read-after-write barrier into one dispatch. INFR_NO_GATED_RMSNORM forces the split
            // form for A/B.
            gated_rmsnorm: true,
            // Every KV write/read kernel maps position -> row modulo the cache's row capacity
            // (identity on full-context caches), so SWA layers may get window-sized ring caches.
            kv_swa_ring: true,
            // `execute_static`/the replay tape dispatch straight against the bound buffers (only
            // `Internal` handles get backend scratch — see `alloc_scratch`), so an op writing a
            // bound `Input` writes the caller's memory and the next execute sees it.
            graph_input_inplace: true,
            // An EXL3 weight stays packed and runs on the trellis kernels (plan 31 S7d-3), or,
            // with `exl3.native` off, is dequantized on the host at load and uploaded as dense
            // F16 (plan 31 S7d-1).
            exl3: if tuned.exl3_native {
                infr_core::Exl3Weights::Native
            } else {
                infr_core::Exl3Weights::DenseF16Unpadded
            },
        };

        // Publish this device's descriptor-range ceiling before anything can record a binding
        // against it (see `MAX_STORAGE_BUFFER_RANGE`).
        MAX_STORAGE_BUFFER_RANGE
            .fetch_min(props.limits.max_storage_buffer_range, Ordering::Relaxed);

        // One-line device banner (stderr) — the first thing to check on a portability bug report:
        // which GPU was picked and which kernel tiers are live. `y`/`n` per capability + the
        // subgroup range + shared-mem budget. Printed on every `VulkanBackend::new()` (no
        // process-wide dedup): a single run constructing several backends on the same device (an
        // `infr bench` MTP rep loop; a CPU/Vulkan parity check) now genuinely means one construction
        // per printed line, not a duplicate — `DenseSeamChat`'s MTP chat path shares ONE backend
        // across `warmup()` + every turn (see `chat/vulkan.rs`'s `mtp_vk`), so an ordinary
        // `INFR_MTP=1` run prints exactly one banner again without needing this dedup.
        let yn = |b: bool| if b { "y" } else { "n" };
        // `y(off)`: the device has the packed int8 dot and the backend does not use it
        // (`kernels.vulkan.i8_dot`, the config mask that leaves the dot off in the probe).
        let i8_dot_banner = match (i8_dot_detected, caps.i8_dot) {
            (true, false) => "y(off)",
            (_, used) => yn(used),
        };
        tracing::info!(
            "[infr] GPU: {} | {:?}/{} | f16:{} f16cm:{} bf16:{} bf16dot:{} bf16cm:{} f8:{} \
             f8cm:{} f4cm:{} i8:{} i8dot:{} i8cm:{} cm2:{} cvec:{} cvecf16:{} sgrot:{} \
             subgroup:{}-{} sgp:{} cores:{} shared:{}KB tune:{}",
            caps.name,
            device_arch,
            driver_label,
            yn(caps.f16),
            yn(caps.f16_coopmat()),
            yn(caps.bf16),
            yn(caps.bf16_dot),
            yn(caps.bf16_coopmat()),
            yn(caps.f8),
            yn(caps.f8_coopmat()),
            yn(caps.f4_coopmat()),
            yn(caps.i8),
            i8_dot_banner,
            yn(caps.i8_coopmat()),
            yn(caps.coopmat2),
            yn(caps.coopvec),
            yn(caps.coopvec_f16_f32),
            yn(caps.subgroup_rotate),
            caps.subgroup_min,
            caps.subgroup_max,
            caps.sg_pref,
            // Shader cores (AMD CUs / NVIDIA SMs / Intel Xe-cores), "?" when this device reports
            // none — see `caps::shader_core_count`.
            if caps.compute_units > 0 {
                caps.compute_units.to_string()
            } else {
                "?".to_string()
            },
            caps.max_shared_memory_bytes / 1024,
            tuning_report.hash(),
        );
        // The fp8 tier is opt-in and unvalidated (see `native_gemm_f8cm_q8_0.comp`): say so where
        // the tuning parameter is read, so its output is never mistaken for a supported path's.
        if tuned.gemm_f8cm_enabled {
            tracing::warn!(
                "[infr] gemm_f8cm.enabled: EXPERIMENTAL, not validated on hardware — the fp8 Q8_0 \
                 prefill GEMM casts weights to E4M3 without a scale, losing most of their \
                 precision ({} on this device)",
                if caps.f8_coopmat() {
                    "ENGAGED"
                } else {
                    "inert: no fp8 cooperative matrix"
                }
            );
        }
        // Submit splitter (see `VulkanShared::submit_dispatch_cap`): the initial, pre-measurement
        // cap. `device.submit_dispatches` (`INFR_SUBMIT_DISPATCHES`) overrides it (`0` = never
        // split) — the kill switch if this ever misjudges a device. A non-numeric value is still
        // rejected loudly, now by the env layer, with the SAME text
        // (`ConfigError::Env` renders as `INFR_SUBMIT_DISPATCHES: expected a dispatch count …`).
        // A configured 0 is the kill switch: never split, and never let a measurement arm it.
        let submit_split_disabled = cfg.device.submit_dispatches == Some(0);
        // The unset value is the tuning parameter `submit.initial_dispatches` (its default is
        // `infr_core::initial_submit_dispatch_cap` over the device facts, so `infr tune show`
        // says what the first forward runs with and why).
        let slow_device = facts.slow_class();
        // The work bound (`crate::work`).
        let work = crate::work::WorkModel::new(
            tuned.submit_budget_ms,
            tuned.submit_prior_gflops,
            facts.dot_accelerated,
            facts.reset_prone(),
        );
        let submit_dispatch_cap = cfg
            .device
            .submit_dispatches
            .unwrap_or(tuned.submit_initial_dispatches);
        // The slow-class seed (the parameter's derived default) protects prefill only (see
        // `decode_submit_cap`); a cap set anywhere else — `device.submit_dispatches`, or
        // `submit.initial_dispatches` from a tuning row, a tuning file or the user — applies to
        // every forward, as on an integrated device.
        let initial_cap_is_derived = tuning_report
            .params
            .iter()
            .any(|p| p.key == "submit.initial_dispatches" && p.source == "default");
        let split_prefill_only = prefill_only_seed(
            cfg.device.submit_dispatches,
            initial_cap_is_derived,
            caps.integrated,
            slow_device,
            submit_dispatch_cap,
        );
        // Integrated GPUs run a DIFFERENT shape of forward (smaller prefill chunk, and the whole
        // pass split across several submits so no single command buffer can trip the GPU's hang
        // watchdog), so say so out loud: it is the first thing to check when an iGPU run hangs or
        // prefills slowly. Silent on every discrete device (nothing changed there).
        if caps.integrated {
            tracing::info!(
                "[infr] GPU: INTEGRATED (cu:{}) — prefill chunk {} rows, forward split every {} \
                 dispatches to stay under the GPU hang watchdog; INFR_UBATCH / \
                 INFR_SUBMIT_DISPATCHES override",
                if caps.compute_units > 0 {
                    caps.compute_units.to_string()
                } else {
                    "?".to_string()
                },
                tuned.submit_ubatch_rows,
                submit_dispatch_cap,
            );
        }
        // On a unified-memory part the budget guard counts EVERY heap, not just the device-local
        // one (see `vram_info`) — a materially different capacity, and the second thing to check
        // when an iGPU either loads a model you didn't expect to fit or starts swapping. Print the
        // number it will actually budget against. Silent on every discrete device.
        if caps.unified_memory {
            let mp = unsafe { instance.get_physical_device_memory_properties(physical_device) };
            let (mut all, mut dev_local) = (0u64, 0u64);
            for heap in &mp.memory_heaps[..mp.memory_heap_count as usize] {
                all += heap.size;
                if heap.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL) {
                    dev_local += heap.size;
                }
            }
            tracing::info!(
                "[infr] GPU: UNIFIED MEMORY — budgeting against all {} heaps ({}), not the \
                 device-local slice alone ({}); this GPU's memory IS system RAM{}",
                mp.memory_heap_count,
                fmt_bytes(all),
                fmt_bytes(dev_local),
                match vram_cap(cfg.kernels.vulkan.vram_limit, all) {
                    Some(cap) => format!("; INFR_VRAM_LIMIT caps that at {}", fmt_bytes(cap)),
                    None => String::new(),
                },
            );
        }

        // The held-buffer cache's budget, in bytes (`recycle.rs`).
        let act_recycle_bytes = vkcfg.act_recycle_mb.saturating_mul(1 << 20);

        // ── on-disk pipeline cache (see `pcache.rs`) ───────────────────────────
        cleanup.pcache = crate::pcache::PcachePersist::new(&props, vkcfg.pipeline_cache_disk);
        let initial = cleanup
            .pcache
            .as_ref()
            .and_then(|p| p.load())
            .unwrap_or_default();
        let mut pc_info = vk::PipelineCacheCreateInfo::default();
        if !initial.is_empty() {
            pc_info = pc_info.initial_data(&initial);
        }
        // A corrupt-but-well-enveloped blob can still fail creation: retry empty, never fatal.
        let pipeline_cache = unsafe { device.create_pipeline_cache(&pc_info, None) }
            .or_else(|_| unsafe {
                device.create_pipeline_cache(&vk::PipelineCacheCreateInfo::default(), None)
            })
            .unwrap_or(vk::PipelineCache::null());
        cleanup.pipeline_cache = pipeline_cache;

        // Built before `device` moves into `VulkanShared` below.
        let push_descriptor =
            has_push_descriptor.then(|| ash::khr::push_descriptor::Device::new(instance, &device));

        // External-memory fd loader (`vkGetMemoryFdKHR`/`vkGetMemoryFdPropertiesKHR`) — present only
        // when the device extension was enabled above. `Some` here is the sole gate the P2P path
        // checks (`p2p.rs`); `None` = this backend offers no host-less cross-device transport.
        let external_memory_fd =
            has_ext_mem_fd.then(|| ash::khr::external_memory_fd::Device::new(instance, &device));
        // External-semaphore fd loader (`vkGetSemaphoreFdKHR`/`vkImportSemaphoreFdKHR`) — the gate for
        // the tensor-parallel GPU-side all-reduce sync. `Some` only when the fd ext AND the timeline
        // feature are both present (both enabled above); else the all-reduce uses the host fence.
        let external_semaphore_fd =
            has_ext_sem.then(|| ash::khr::external_semaphore_fd::Device::new(instance, &device));

        let mem_props = unsafe { instance.get_physical_device_memory_properties(physical_device) };
        // Probed for UMA parts ONLY — on a discrete card the non-device-local heap is host RAM
        // across PCIe and must never receive a GpuOnly buffer (see `probe_uma_overflow_type`).
        let uma_overflow_type = caps
            .unified_memory
            .then(|| probe_uma_overflow_type(&mem_props))
            .flatten();
        // Same probe, but WITHOUT the UMA gate — on a discrete card this resolves to the GTT
        // host-visible type (system RAM over PCIe). Only the opt-in KV-overflow path uses it.
        let host_overflow_type = probe_uma_overflow_type(&mem_props);

        let gpu_wait = gpu_wait::GpuWait::new(
            &device,
            gpu_wait_timeout_ms,
            has_device_fault.then(|| ash::ext::device_fault::Device::new(instance, &device)),
        )?;

        // Success: the device/pool/pipeline_cache/pcache now move into `VulkanShared` (which owns
        // their destruction and tripwire disarm). Disarm so `cleanup`'s Drop is a no-op and never
        // double-frees them.
        let pcache = cleanup.pcache.take();
        cleanup.armed = false;

        let vram_limit = cfg.kernels.vulkan.vram_limit;
        let vram_breakdown = cfg.prof.vram;
        // SAFETY (`Pool::new`'s contract, where each part is upheld):
        // - `device` outlives the pool, and the GPU is done with every block before it is freed or
        //   the pool is dropped: `VulkanShared` owns both, and its `Drop` drains the queue
        //   (`wait_queue_idle`), returns without touching either when that fails (a hung device
        //   leaks the pool and the device), and otherwise drops the pool (`ManuallyDrop::drop`)
        //   before `destroy_device`. A buffer's memory is freed in `VkBuffer::drop` next to its
        //   `vkDestroyBuffer`, which Vulkan already requires the GPU to be done with, and a
        //   poisoned backend (`gpu_wait`) leaks it instead of freeing it.
        // - the device is Vulkan 1.1 or later, and its
        //   `bufferDeviceAddress` feature is enabled: `has_bda` is hard-required above, and it
        //   includes the 1.1 floor.
        // - `mem_props` are `physical_device`'s.
        // - nothing else frees or unmaps a pooled block: the pool is the only holder of its
        //   `VkDeviceMemory` handles, which are used to bind buffers and nothing else, and the
        //   backend's own allocations (`p2p.rs`, the UMA probe's host import) are never pooled
        //   ones.
        let pool = unsafe {
            pool::Pool::new(
                device.clone(),
                mem_props,
                max_mem_alloc_size,
                pool::BlockSizing::from_tuning(&tuned, has_mem_budget),
                vram_breakdown,
            )
        };
        let llc_store = llc::store_dir(&cfg);
        let backend = Self {
            moe_pager: Mutex::new(None),
            dense_pager: Mutex::new(None),
            bda_weight_arena: Mutex::new(None),
            exl3_scratch: Mutex::new(None),
            weight_aliases: std::sync::RwLock::new(crate::pager::WeightAliases::default()),
            moe_paged_layers: Mutex::new(Vec::new()),
            unused_binding: OnceLock::new(),
            rope_freq_tables: Mutex::new(HashMap::new()),
            cfg,
            shared: Arc::new(VulkanShared {
                instance,
                physical_device,
                device,
                queue,
                queue_family_index,
                cmd_pool: Mutex::new(cmd_pool),
                pool: ManuallyDrop::new(pool),
                caps,
                has_mem_budget,
                budget_ceiling: OnceLock::new(),
                vram_limit,
                max_mem_alloc_size,
                kv_alloc_cost: OnceLock::new(),
                max_memory_allocations: u64::from(props.limits.max_memory_allocation_count),
                raw_memory_allocations: AtomicU64::new(0),
                kernel_limits: crate::caps::KernelLimits::of(&props.limits),
                rte_f16: AtomicBool::new(false),
                wave64,
                slow_device,
                i8cm_layout: OnceLock::new(),
                push_descriptor,
                external_memory_fd,
                has_dma_buf: has_ext_mem_dma_buf,
                #[cfg(test)]
                external_memory_host: has_ext_mem_host,
                driver_id: device_probe
                    .driver_id_reported
                    .then_some(device_probe.driver_id),
                external_semaphore_fd,
                kernels: Mutex::new(HashMap::new()),
                base_pipelines: Mutex::new(HashMap::new()),
                work,
                pipeline_cache,
                pcache,
                weight_pb: Mutex::new(None),
                device_used: AtomicU64::new(0),
                act_live: AtomicU64::new(0),
                act_peak: AtomicU64::new(0),
                act_recycler: Mutex::new(recycle::Recycler::new(act_recycle_bytes)),
                act_held: AtomicU64::new(0),
                vram_checkpoints: VramCheckpoints::default(),
                decode_recordings: AtomicU64::new(0),
                precision: precision::PrecisionLog::default(),
                dense_epoch_move_in: AtomicU64::new(0),
                i8cm_kq_counts: [const { AtomicU64::new(0) }; 3],
                linear_tier_counts: [const { AtomicU64::new(0) }; 3],
                static_executes: AtomicU64::new(0),
                arena_barriers: AtomicU64::new(0),
                submit_dispatch_cap: AtomicUsize::new(submit_dispatch_cap),
                split_prefill_only: AtomicBool::new(split_prefill_only),
                submit_split_disabled,
                segment_ts_period,
                segment_ts_bits,
                host_query_reset,
                tuning: tuned,
                tuning_report,
                llc_store,
                llc: OnceLock::new(),
                segment_gpu_ns: AtomicU64::new(0),
                untimed_segments: AtomicU64::new(0),
                segment_cuts: [const { AtomicU64::new(0) }; SegmentCut::COUNT],
                work_splits: AtomicU64::new(0),
                work_split_ranges: AtomicU64::new(0),
                last_forward_dispatches: AtomicU64::new(0),
                work_estimated_ns: AtomicU64::new(0),
                uma_overflow_type,
                host_overflow_type,
                kv_spill: SpillTally::default(),
                kv_spill_reserve: AtomicU64::new(0),
                staging_ring: Mutex::new(None),
                ring_placement: OnceLock::new(),
                gpu_wait,
            }),
        };

        // Before the backend allocates anything (the probes below are its first allocations), so
        // the line shows what the driver holds for the device, queue and pipeline cache alone.
        if backend.cfg.prof.vram {
            vram_checkpoint(&backend.shared, "backend open", false);
        }
        // Before anything reads the memory budget: see `probe_kv_alloc_cost`.
        backend.shared.kv_alloc_cost();
        // After it, so the ceilings are read with none of its probes held, and before anything
        // else reads the budget.
        let ceiling = match ceiling_kind(
            cfg!(windows),
            &device_probe,
            backend.shared.caps.unified_memory,
            backend.shared.has_mem_budget,
            backend.shared.tuning.wddm_budget_pct,
        ) {
            CeilingKind::AnvProbe => {
                probe_budget_ceiling(&backend.shared).map(BudgetCeiling::AnvTracked)
            }
            CeilingKind::Wddm(pct) => {
                wddm_discrete_budget_ceiling(&backend.shared, pct).map(BudgetCeiling::WddmPhysical)
            }
            CeilingKind::None => None,
        };
        backend.shared.budget_ceiling.get_or_init(|| ceiling);

        // `kernels.vulkan.vram_limit`: say what every budget on this device will be measured
        // against, beside the device's own figure, so a limited run's numbers are not read as the
        // device's — and say so too when the limit is set but changes nothing.
        if let Some(limit) = vram_limit {
            let v = vram_info(&backend.shared, true);
            match v.limited_from {
                Some(real) => tracing::warn!(
                    "[infr] GPU: VRAM LIMIT — budgeting against {} of this device's {} \
                     (INFR_VRAM_LIMIT / kernels.vulkan.vram_limit); the context fit, placement \
                     and the allocation guard all see the limit",
                    fmt_bytes(v.total),
                    fmt_bytes(real),
                ),
                None => tracing::info!(
                    "[infr] GPU: VRAM LIMIT {} is at or above this device's {}: no effect",
                    fmt_bytes(limit.resolve(v.total)),
                    fmt_bytes(v.total),
                ),
            }
        }
        if let Some(msg) = kv_overflow_no_budget_warning(
            kv_overflow_enabled(&backend.cfg),
            backend.cfg.kv.overflow_specified,
            backend.shared.caps.unified_memory,
            backend.shared.has_mem_budget,
        ) {
            tracing::warn!("{msg}");
        }

        // Before any other kernel is built: every f16 kernel compiled from here on is patched or not
        // according to what this finds.
        backend.arm_f16_rounding(rte_f16_supported);
        // The int8 coopmat tier's accumulator-layout check — a real dispatch, so it can only run
        // once the backend exists. No-op unless that tier is actually asked for.
        backend.verify_i8_coopmat_layout();
        // The wave64 path's one assumption about the driver, measured before any kernel relies on
        // it: a failure refuses the device (or the forced path) instead of computing wrong.
        if backend.shared.wave64 {
            let layout = backend
                .run_wave64_probe()
                .and_then(|out| crate::caps::check_wave64_layout(&out).map_err(be));
            if let Err(e) = layout {
                return Err(be(format!(
                    "the wave64 path is unsafe on this driver ({e}) — falling back to another \
                     backend"
                )));
            }
        }

        Ok(backend)
    }

    /// Dispatch `wave64_probe.comp` once and return its readback (see
    /// [`crate::caps::check_wave64_layout`] for what the words mean). Built through the fallible
    /// kernel path, outside the kernel cache, and torn down immediately.
    fn run_wave64_probe(&self) -> Result<Vec<u32>> {
        let k = crate::ops::try_make_compute_kernel(
            &self.shared.device,
            self.shared.pipeline_cache,
            "wave64_probe",
            crate::gemm::wave64_probe_spv(),
            1,
            0,
            None,
            self.shared.push_descriptor.is_some(),
            self.kernel_limits(),
            false,
            self.shared.wave64,
        )?;
        let words = crate::caps::WAVE64_PROBE_INVOCATIONS * 3;
        let run = || -> Result<Vec<u32>> {
            let dst = self.alloc(words * 4, BufferUsage::Readback)?;
            let vk_bufs = [as_vk_buf(dst.as_ref())?.buffer];
            let binding = self.eager_bind(&k, &vk_bufs)?;
            let shared = &self.shared;
            self.one_shot(|cmd| unsafe {
                shared
                    .device
                    .cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, k.pipeline);
                binding.bind(shared, cmd, k.pipeline_layout);
                shared.device.cmd_dispatch(cmd, 1, 1, 1);
            })?;
            let mut got = vec![0u8; words * 4];
            self.download(dst.as_ref(), &mut got)?;
            Ok(bytemuck::cast_slice(&got).to_vec())
        };
        let res = run();
        // A probe whose wait failed may still be running this pipeline (see `gpu_wait`).
        if !self.shared.poisoned() {
            crate::ops::destroy_compute_kernel(&self.shared.device, &k);
        }
        res
    }

    /// Declare round-to-nearest-even on f16 kernels only where the driver does not already do it.
    ///
    /// SPIR-V leaves f32→f16 conversion rounding to the implementation, and AMD's proprietary
    /// driver truncates on RDNA2 while rounding to nearest on RDNA3 (and Mesa RADV rounds to
    /// nearest on both). Declaring the mode everywhere it is supported was tried and is NOT
    /// neutral: on the RDNA3 card, whose conversions were already correct, it still moved a GPU
    /// golden — the declaration changes more than conversions. So the patch is armed only after a
    /// known-answer dispatch shows this device rounding some other way, and every device that
    /// already rounds correctly keeps the exact modules it had.
    ///
    /// The probe itself runs an UNPATCHED `store_f16` (the KV-cache store) built outside the kernel
    /// cache, so nothing it builds survives into the forward. A probe that cannot run leaves the
    /// driver's default in place and says so.
    fn arm_f16_rounding(&self, supported: bool) {
        if !supported {
            return; // the declaration would be invalid on this device; nothing to decide
        }
        match self.f16_conversion_rounds_to_nearest() {
            Ok(true) => {}
            Ok(false) => {
                self.shared.rte_f16.store(true, Ordering::Relaxed);
                tracing::info!(
                    "[infr] this driver truncates f32->f16 conversions by default — declaring \
                     round-to-nearest-even on every f16 kernel"
                );
            }
            Err(e) => tracing::warn!(
                "[infr] f16 rounding probe could not run ({e}) — f16 kernels keep this driver's \
                 default rounding, which may truncate"
            ),
        }
    }

    /// Convert two f32 values that sit 3/4 of an f16 ulp above ±1.0 through an unpatched
    /// `store_f16`, and report whether both came back rounded to nearest (up, away from 1.0) rather
    /// than truncated.
    fn f16_conversion_rounds_to_nearest(&self) -> Result<bool> {
        const THREE_QUARTER_ULP: f32 = 0.75 / 1024.0; // f16 has 10 fraction bits
        let input = [1.0 + THREE_QUARTER_ULP, -(1.0 + THREE_QUARTER_ULP)];
        let k = crate::ops::try_make_compute_kernel(
            &self.shared.device,
            self.shared.pipeline_cache,
            "store_f16_rounding_probe",
            crate::gemm::store_f16_spv(),
            2,
            16,
            None,
            self.shared.push_descriptor.is_some(),
            self.kernel_limits(),
            false,
            self.shared.wave64,
        )?;
        let run = || -> Result<bool> {
            let src = self.alloc(std::mem::size_of_val(&input), BufferUsage::Staging)?;
            let dst = self.alloc(input.len() * 2, BufferUsage::Readback)?;
            self.upload(src.as_ref(), bytemuck::cast_slice(&input))?;
            let vk_bufs = [
                as_vk_buf(src.as_ref())?.buffer,
                as_vk_buf(dst.as_ref())?.buffer,
            ];
            let binding = self.eager_bind(&k, &vk_bufs)?;
            // store_f16's push block: n, dst offset, src offset, ring cap (unused here).
            let push: [u32; 4] = [input.len() as u32, 0, 0, 0];
            let shared = &self.shared;
            self.one_shot(|cmd| unsafe {
                shared
                    .device
                    .cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, k.pipeline);
                binding.bind(shared, cmd, k.pipeline_layout);
                shared.device.cmd_push_constants(
                    cmd,
                    k.pipeline_layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    bytemuck::cast_slice(&push),
                );
                shared.device.cmd_dispatch(cmd, 1, 1, 1);
            })?;
            let mut got = [0u8; 4];
            self.download(dst.as_ref(), &mut got)?;
            let want: Vec<u8> = input
                .iter()
                .flat_map(|&v| half::f16::from_f32(v).to_bits().to_ne_bytes())
                .collect();
            Ok(got[..] == want[..])
        };
        let res = run();
        // A probe whose wait failed may still be running this pipeline (see `gpu_wait`).
        if !self.shared.poisoned() {
            crate::ops::destroy_compute_kernel(&self.shared.device, &k);
        }
        res
    }

    /// The int8 coopmat accumulator layout the init-time probe recognised on this device, which
    /// picks the build of every int8 coopmat GEMM: `None` when the probe refused or never ran, and
    /// then nothing may dispatch one through the adapter (see
    /// [`Self::verify_i8_coopmat_layout`]).
    pub(crate) fn i8cm_layout(&self) -> Option<crate::caps::I8cmLayout> {
        self.shared.i8cm_layout.get().copied().flatten()
    }

    /// The layout whose int8 coopmat GEMM build the recorder dispatches: the probed one, else the
    /// RDNA3 build. The fallback only reaches a direct recorder caller that skips the adapter's
    /// gate, which is the resident-vs-streamed parity test: it compares two spellings of one
    /// build, which holds whatever the device's layout. Every production dispatch goes through
    /// [`Self::i8_coopmat_ready`] or [`Self::i8cm_kq_ready`], which need a probed layout.
    pub(crate) fn i8cm_build_layout(&self) -> crate::caps::I8cmLayout {
        self.i8cm_layout()
            .unwrap_or(crate::caps::I8cmLayout::Rdna3Interleaved)
    }

    /// The int8 cooperative-matrix GEMM tier is usable on this device: the hardware enumerates the
    /// SINT8 16x16x16 config, the caller opted in (`gemm.i8_coopmat_q8`), AND this driver was
    /// MEASURED to lay its accumulator fragment out in a layout the kernel has a build for (see
    /// [`Self::verify_i8_coopmat_layout`]). The adapter's dispatch gate reads exactly this.
    pub(crate) fn i8_coopmat_ready(&self) -> bool {
        self.tuning().gemm_i8_coopmat_q8 && self.i8cm_layout().is_some()
    }

    /// The int8 cooperative-matrix K-quant prefill GEMM (`native_gemm_i8cm_kq.comp`) may be
    /// dispatched: the accumulator-layout probe recognised the layout (the kernel descales
    /// in-fragment exactly like the Q8_0 one), and the `gemm_i8cm_kq.enabled` tuning parameter is
    /// on. Its generic default is off; the built-in table's `amd-proprietary-i8cm-kq` row turns it
    /// on under the AMD proprietary driver (`DriverId::AMD_PROPRIETARY`, which Linux AMDGPU-PRO
    /// reports as well as the Windows driver; only the Windows driver was measured, CHANGELOG),
    /// and `INFR_TUNE=gemm_i8cm_kq.enabled=false` turns it off. RADV stays on the f16 coopmat GEMM
    /// until someone measures it there: int8 coopmat hung an older Mesa (commit ad82a77), and the
    /// earlier Q8_0 int8 coopmat kernel lost to f16 on RDNA4 RADV (docs/perf/playbook.md). An
    /// RDNA4 card stays off under the AMD proprietary driver too (the
    /// `amd-proprietary-rdna4-i8cm-kq-off` row): the kernel was only timed on RDNA3.
    pub(crate) fn i8cm_kq_ready(&self) -> bool {
        self.i8cm_kq_wanted() && self.i8cm_layout().is_some()
    }

    /// Whether this run could dispatch the K-quant int8 coopmat GEMM, before the layout probe.
    fn i8cm_kq_wanted(&self) -> bool {
        self.tuning().i8cm_kq_enabled
    }

    /// Known-answer check of this driver's int8 coopmat accumulator fragment layout, run once at
    /// init when an int8 coopmat GEMM could be dispatched — and the ONLY thing standing between a
    /// driver that lays that fragment out differently and silently wrong GEMM results.
    ///
    /// `native_gemm_i8cm_q8_0.comp` and `native_gemm_i8cm_kq.comp` apply their per-block descale
    /// IN-FRAGMENT, reading `csub[i]` as one matrix element. `KHR_cooperative_matrix` fixes that
    /// mapping per IMPLEMENTATION, not across implementations, so each kernel has one build per
    /// layout it was written for ([`crate::caps::I8cmLayout`]). The tier is only armed once this
    /// device has multiplied two known matrices and its readback named one of those layouts, which
    /// then picks the build; any other layout leaves the tier OFF with a loud error, the one
    /// behaviour that cannot produce plausible wrong numbers on hardware nobody can test.
    ///
    /// Does nothing (and costs nothing) unless a tier is both enumerated and wanted (the Q8_0
    /// opt-in, or [`Self::i8cm_kq_wanted`]), so a run that could not use one pays no init
    /// dispatch.
    fn verify_i8_coopmat_layout(&self) {
        let wanted = self.tuning().gemm_i8_coopmat_q8 || self.i8cm_kq_wanted();
        if !(self.shared.caps.i8_coopmat() && wanted) {
            return; // no int8 coopmat tier reachable this run — nothing to arm, nothing to check
        }
        match self.run_i8_coopmat_layout_probe() {
            Ok(out) => match crate::caps::check_i8_coopmat_layout(&out) {
                Ok(layout) => {
                    let _ = self.shared.i8cm_layout.set(Some(layout));
                    tracing::info!(
                        "[infr] int8 coopmat: accumulator fragment layout verified on this driver \
                         as {} — int8 coopmat GEMM tiers armed",
                        layout.name()
                    );
                }
                Err(why) => {
                    let _ = self.shared.i8cm_layout.set(None);
                    tracing::error!(
                        "[infr] int8 coopmat REFUSED: {why}. The int8 coopmat GEMMs would \
                         return plausible wrong numbers on this driver, so they stay off and the \
                         dp4a/coopmat-f16 tiers run instead."
                    );
                }
            },
            Err(e) => {
                let _ = self.shared.i8cm_layout.set(None);
                tracing::error!(
                    "[infr] int8 coopmat REFUSED: the accumulator layout probe could not run \
                     on this device ({e}) — the int8 coopmat GEMMs stay off."
                );
            }
        }
    }

    /// Dispatch `coopmat_i8_layout.comp` once and return its readback (see
    /// [`crate::caps::check_i8_coopmat_layout`] for what the words mean). Built through the
    /// FALLIBLE kernel path and torn down immediately: a driver that refuses the pipeline for this
    /// coopmat config is answering the probe's question, not crashing the process.
    fn run_i8_coopmat_layout_probe(&self) -> Result<Vec<i32>> {
        let k = crate::ops::try_make_compute_kernel(
            &self.shared.device,
            self.shared.pipeline_cache,
            "coopmat_i8_layout",
            crate::gemm::coopmat_i8_layout_spv(),
            3,
            0,
            // The kernel this probes is dispatched at a pinned subgroup 32, and its lane->element
            // arithmetic only holds there; pin the probe identically.
            Some(32),
            self.shared.push_descriptor.is_some(),
            self.kernel_limits(),
            self.shared.rte_f16.load(Ordering::Relaxed),
            self.shared.wave64,
        )?;
        let run = || -> Result<Vec<i32>> {
            let (a, b) = crate::caps::frag_probe_inputs();
            let abuf = self.alloc(a.len(), BufferUsage::Staging)?;
            let bbuf = self.alloc(b.len(), BufferUsage::Staging)?;
            self.upload(abuf.as_ref(), bytemuck::cast_slice(&a))?;
            self.upload(bbuf.as_ref(), bytemuck::cast_slice(&b))?;
            // Zero-initialised (the `alloc` calloc contract) — which is what makes an element the
            // device never writes detectable as a mismatch rather than as stale VRAM.
            let out = self.alloc(crate::caps::FRAG_PROBE_WORDS * 4, BufferUsage::Readback)?;
            let vk_bufs = [
                as_vk_buf(abuf.as_ref())?.buffer,
                as_vk_buf(bbuf.as_ref())?.buffer,
                as_vk_buf(out.as_ref())?.buffer,
            ];
            let binding = self.eager_bind(&k, &vk_bufs)?;
            let shared = &self.shared;
            self.one_shot(|cmd| unsafe {
                shared
                    .device
                    .cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, k.pipeline);
                binding.bind(shared, cmd, k.pipeline_layout);
                shared.device.cmd_dispatch(cmd, 1, 1, 1);
            })?;
            let mut bytes = vec![0u8; crate::caps::FRAG_PROBE_WORDS * 4];
            self.download(out.as_ref(), &mut bytes)?;
            Ok(bytemuck::cast_slice(&bytes).to_vec())
        };
        let res = run();
        // A probe whose wait failed may still be running this pipeline (see `gpu_wait`).
        if !self.shared.poisoned() {
            crate::ops::destroy_compute_kernel(&self.shared.device, &k);
        }
        res
    }

    /// The submit splitter's current cap — see `VulkanShared::submit_dispatch_cap`. `0` =
    /// unlimited (record the whole forward into one command buffer, the discrete default).
    pub(crate) fn submit_dispatch_cap(&self) -> usize {
        self.shared.submit_dispatch_cap.load(Ordering::Relaxed)
    }

    /// The cap for decode recordings and chains: unlimited while the cap is only a slow-device seed.
    pub(crate) fn decode_submit_cap(&self) -> usize {
        if self.shared.split_prefill_only.load(Ordering::Relaxed) {
            0
        } else {
            self.submit_dispatch_cap()
        }
    }

    /// Start timing one forward for the submit splitter — see [`ForwardClock`].
    pub(crate) fn forward_clock(&self) -> ForwardClock {
        ForwardClock {
            wall: std::time::Instant::now(),
            gpu_ns: self.shared.segment_gpu_ns.load(Ordering::Relaxed),
            untimed: self.shared.untimed_segments.load(Ordering::Relaxed),
            estimated_ns: self.shared.work_estimated_ns.load(Ordering::Relaxed),
        }
    }

    /// Feed a completed forward's measurement back into the submit splitter: `busy_ns` of GPU
    /// time across `dispatches` dispatches (see [`ForwardClock::observe`] for where that number
    /// comes from). Re-tunes the cap so the NEXT forward's segments land inside
    /// `infr_core::SUBMIT_BUDGET_NS` on whatever device this actually is — the loop that makes the
    /// splitter hardware-agnostic instead of a table of per-GPU constants.
    ///
    /// The cap only ever RATCHETS DOWN within a process. A forward's time is a noisy sample (a
    /// cold pipeline compile, a busy host, a first-touch page fault all inflate it), and the
    /// asymmetry of the two mistakes is total: too small a cap costs a few extra submits, too
    /// large a cap costs a device-lost. So a slow sample tightens the bound and a fast one is
    /// simply ignored.
    pub(crate) fn observe_forward(&self, busy_ns: u64, dispatches: usize) {
        self.shared
            .last_forward_dispatches
            .store(dispatches as u64, Ordering::Relaxed);
        let cur = self.submit_dispatch_cap();
        let next = next_submit_cap(cur, busy_ns, dispatches, self.shared.submit_split_disabled);
        if next != cur {
            self.shared
                .submit_dispatch_cap
                .store(next, Ordering::Relaxed);
            self.shared
                .split_prefill_only
                .store(false, Ordering::Relaxed);
            // SAY IT OUT LOUD when a never-split device starts splitting. This transition is
            // latched (the cap only ratchets down) and it is decided by ONE sample, so a slow
            // forward permanently changes the submit structure of every later forward in the
            // process. Two runs of the same command can therefore differ in submit count while
            // dispatching byte-identical kernels, which is invisible in `INFR_PROF_OPS` and looks
            // exactly like unexplained benchmark variance. `infr bench` reports the final cap for
            // the same reason.
            if cur == 0 {
                tracing::warn!(
                    "[infr] submit splitter ARMED: a forward kept the GPU busy {:.0} ms over \
                     {dispatches} dispatches (past the {} ms danger threshold), so forwards now \
                     split every {next} dispatches for the rest of this process. Set \
                     INFR_SUBMIT_DISPATCHES=0 to disable.",
                    busy_ns as f64 / 1e6,
                    infr_core::SUBMIT_DANGER_NS / 1_000_000,
                );
            }
        }
    }

    /// Count the estimated GPU time of one dispatch the work bound was told about.
    pub(crate) fn note_work_estimated(&self, est_ns: u64) {
        self.shared
            .work_estimated_ns
            .fetch_add(est_ns, Ordering::Relaxed);
    }

    /// Count one dispatch the work bound recorded as `ranges` ranges (`crate::work`).
    pub(crate) fn note_work_split(&self, ranges: u32) {
        self.shared.work_splits.fetch_add(1, Ordering::Relaxed);
        self.shared
            .work_split_ranges
            .fetch_add(u64::from(ranges), Ordering::Relaxed);
    }

    /// The ranges recorded for every dispatch [`Self::work_splits`] counts: each range is a
    /// dispatch of its own, so a forward's dispatch count grows by the ranges less the dispatches
    /// they replace.
    pub fn work_split_ranges(&self) -> u64 {
        self.shared.work_split_ranges.load(Ordering::Relaxed)
    }

    /// The dispatch count the last completed forward reported to the submit splitter
    /// (`observe_forward`), the divisor of its measured time per dispatch.
    pub fn last_forward_dispatches(&self) -> u64 {
        self.shared.last_forward_dispatches.load(Ordering::Relaxed)
    }

    /// Dispatches this backend's work bound has recorded as several ranges, because their
    /// estimated GPU time passed `submit.budget_ms`, since the backend was created.
    pub fn work_splits(&self) -> u64 {
        self.shared.work_splits.load(Ordering::Relaxed)
    }

    /// The kernels whose dispatches the work bound has cut into ranges in this backend (each had
    /// a `DISPATCH_BASE` twin built), sorted.
    pub fn split_kernels(&self) -> Vec<&'static str> {
        let mut v: Vec<_> = self
            .shared
            .base_pipelines
            .lock()
            .unwrap()
            .keys()
            .copied()
            .collect();
        v.sort_unstable();
        v
    }

    /// The throughput the work bound has learned for each kernel in this backend, from a timed
    /// dispatch or from a segment's GPU time, in GFLOP/s, sorted by kernel name: what its
    /// estimates use in place of `submit.prior_gflops`.
    pub fn work_measured_gflops(&self) -> Vec<(&'static str, f64)> {
        self.shared.work.measured_gflops()
    }

    /// The estimated work, in ns, at which a forward closes its open segment: `submit.budget_ms`,
    /// or `0` (never) when it is 0 or the kill switch `device.submit_dispatches = 0` is set.
    pub(crate) fn work_cut_budget_ns(&self) -> u64 {
        if self.shared.submit_split_disabled {
            0
        } else {
            self.shared.work.budget_ns()
        }
    }

    /// Count one segment a forward closed and submitted before its recording ended.
    pub(crate) fn note_segment_cut(&self, cut: SegmentCut) {
        self.shared.segment_cuts[cut as usize].fetch_add(1, Ordering::Relaxed);
    }

    /// Segments this backend's forwards have closed and submitted before their recording ended,
    /// by cause, since the backend was created. The counters live on this backend's device state,
    /// so two backends in one process count separately.
    pub fn segment_cuts(&self) -> SegmentCuts {
        let n = |c: SegmentCut| self.shared.segment_cuts[c as usize].load(Ordering::Relaxed);
        SegmentCuts {
            watchdog: n(SegmentCut::Watchdog),
            early: n(SegmentCut::Early),
            rotation: n(SegmentCut::Rotation),
            drain: n(SegmentCut::Drain),
            work: n(SegmentCut::Work),
        }
    }

    /// The submit splitter's cap as it stands NOW, for reporting (`infr bench`'s result line).
    /// `0` = unlimited, i.e. one command buffer per forward — see `Self::observe_forward` for
    /// why this is worth printing next to a throughput number.
    pub fn submit_cap_now(&self) -> usize {
        self.submit_dispatch_cap()
    }

    /// Begin a "loading weights" progress bar covering `total_bytes` (pass `None` for an
    /// indeterminate byte spinner when the total isn't known up front). Every subsequent
    /// `BufferUsage::Weights` allocation advances it automatically — the ticking lives in `alloc`,
    /// so a model loader cannot forget it; it only has to open the scope once. The returned guard
    /// finishes and clears the bar on drop, so the bar's lifetime is the loader's scope.
    fn weight_progress_scope(&self, total_bytes: Option<u64>) -> WeightProgress {
        // Weights are read by 64-bit device address and sub-allocate from the BDA arena
        // (`bda_weight_alloc`, opened lazily on the first `Weights` alloc); there is no separate
        // up-front SSBO reservation or ReBAR direct-write path to arm here. The upload path is the
        // reused, pipelined staging ring (`upload_staged_ring`) on every device.
        let pb = infr_core::progress::bar(
            total_bytes,
            "loading weights",
            infr_core::progress::Unit::Bytes,
        );
        *self.shared.weight_pb.lock().unwrap() = Some(pb);
        WeightProgress {
            shared: self.shared.clone(),
        }
    }

    /// Install this model's paged-MoE session (see `pager::MoePagerSession`), sized but with no
    /// tensors registered yet — called BEFORE the seam's weight-load closure runs (see
    /// `pager::MoePagerLayout`'s doc for why the ordering matters: `Backend::moe_paged` must
    /// already read true by the time that closure's placeholder buffers are bound). Replaces any
    /// previous session (there is only ever one loaded model per process today).
    pub fn init_moe_pager(&self, layout: crate::pager::MoePagerLayout) -> Result<()> {
        // A poisoned backend allocates nothing (see `gpu_wait`).
        self.shared.live()?;
        let session = crate::pager::MoePagerSession::new(self, layout)?;
        *self.moe_pager.lock().unwrap() = Some(session);
        self.moe_paged_layers.lock().unwrap().clear();
        Ok(())
    }

    /// Record one paged layer's role tensor identity, beside
    /// [`Self::register_paged_expert`] in the seam's weight-load closure: `layer`'s layer index,
    /// the placeholder's `buffer_identity`, and the resident bytes promoting that role bank takes
    /// (plan 14 Q). [`Self::paged_moe_layers`] reads it back in layer order, so the promotion
    /// policy asks for its next layer without scanning the tensor set.
    pub fn note_paged_layer(&self, layer: usize, buf_id: usize, bank_bytes: u64) {
        let mut table = self.moe_paged_layers.lock().unwrap();
        if table.len() <= layer {
            table.resize_with(layer + 1, Default::default);
        }
        table[layer].0.push(buf_id);
        table[layer].1 = table[layer].1.saturating_add(bank_bytes);
    }

    /// The expert layers still served by the pager, in layer order — the live table
    /// [`Self::note_paged_layer`] fills and a successful [`Self::promote_moe_layer`] shrinks. Empty
    /// whenever nothing is paged — and empty once the last promotion has dropped the session, since
    /// then every expert layer is resident whatever the table still holds.
    pub fn paged_moe_layers(&self) -> Vec<infr_core::backend::PagedMoeLayer> {
        // The session is the truth: without it nothing can page. This also covers a promotion
        // taken through `promote_moe_layer` directly rather than the `Backend` wrapper, which is
        // what clears the table entry.
        if self.moe_pager.lock().unwrap().is_none() {
            return Vec::new();
        }
        self.moe_paged_layers
            .lock()
            .unwrap()
            .iter()
            .enumerate()
            .filter(|(_, (ids, _))| !ids.is_empty())
            .map(|(layer, (ids, bytes))| infr_core::backend::PagedMoeLayer {
                layer,
                buf_ids: ids.clone(),
                bytes: *bytes,
            })
            .collect()
    }

    /// Register one paged layer's role tensor with the session `init_moe_pager` already installed
    /// — called from the seam's weight-load closure instead of uploading the tensor's full bytes.
    /// Panics if no session is installed (a caller bug: `init_moe_pager` must run first); errors
    /// if the layout has no pool matching the tensor's (role, per-expert bytes).
    pub fn register_paged_expert(
        &self,
        role: crate::pager::Role,
        buf_id: usize,
        source: crate::pager::ExpertSource,
        n_expert: usize,
    ) -> Result<()> {
        self.moe_pager
            .lock()
            .unwrap()
            .as_mut()
            .expect("register_paged_expert called before init_moe_pager")
            .register(role, buf_id, source, n_expert)
    }

    /// Promote ONE paged MoE layer into resident VRAM (plan 14, slice P): upload each of the
    /// layer's role banks into an owned `BufferUsage::Weights` buffer, alias the layer's
    /// placeholder buffers to them (see `pager::WeightAliases`) so the adapter's resident
    /// `MoeFfn` arm reads them, and then unregister the layer from the pager — all roles
    /// together, because the paged check reads only the gate role.
    ///
    /// `buf_ids` are the layer's placeholder identities (`pager::buffer_identity`), one per role
    /// tensor — the set `register_paged_expert` was called with. A layer that is resident or
    /// already promoted has none of them registered: `Ok(())`, nothing done.
    ///
    /// Call it between forwards, never during one. It stops the background fill reader first, so
    /// nothing is read or admitted for a layer the pager is about to stop owning.
    ///
    /// Failure is atomic with respect to the pager: every buffer is allocated and filled before
    /// any alias is installed or any registration removed, so a refused allocation (the VRAM
    /// guard, the addressing cap, the driver) drops the buffers it made and leaves the aliases
    /// untouched and the layer registered and paged exactly as before — the run keeps working the
    /// way it did. That is the failure mode worth guaranteeing: promotion is an optimization a run
    /// may never get.
    ///
    /// The bytes come from where the pager serves them (the mmap'd bank, or the pool's host tier),
    /// never from the arena: an expert may be in either, and one copy of the source is what every
    /// residency state needs.
    pub fn promote_moe_layer(&self, buf_ids: &[usize]) -> Result<()> {
        // One lock section: snapshot what to upload and stop the layer's fills. Nothing holds the
        // session across the uploads below.
        let (stopped, banks) = {
            let mut guard = self.moe_pager.lock().unwrap();
            let Some(sess) = guard.as_mut() else {
                return Ok(()); // no paged model: nothing is paged, nothing to promote
            };
            let banks = sess.layer_banks(buf_ids);
            if banks.is_empty() {
                // Nothing in `buf_ids` is still paged: resident, promoted already, or a stray id.
                // A session whose last layer went resident but whose reader was still held when
                // the drop was first tried gets the drop retried here, so a later safe point can
                // still retire it; otherwise this is the no-op it looks like.
                drop(guard);
                self.retire_pager();
                return Ok(());
            }
            (sess.stop_fills(), banks)
        };
        // Joining the reader thread waits for its read in progress: outside the session's lock.
        drop(stopped);

        let resident = self.upload_resident_layer(&banks);
        // Aliases before unregistration, both only once every role is resident — and under the
        // same lock order the adapter uses (`weight_aliases` then `moe_pager`), so a forward that
        // starts in between finds the alias and records against the resident bank.
        {
            let mut aliases = self.weight_aliases.write().unwrap();
            let mut guard = self.moe_pager.lock().unwrap();
            let sess = guard
                .as_mut()
                .ok_or_else(|| be("promote_moe_layer: the MoE pager session went away"))?;
            sess.commit_promotion(&mut aliases, buf_ids, resident)?;
        }
        // The last paged layer committed: the session has nothing left to serve, so drop it and
        // let the adapter's decode replay come back (plan 14, slice D). The aliases stay — they are
        // now the only way those layers resolve.
        self.retire_pager();
        Ok(())
    }

    /// Drop the paged-MoE session once every layer it registered has been promoted (plan 14, slice
    /// D), so [`Backend::moe_paged`] answers false and the record-once decode replay returns.
    ///
    /// A no-op while any layer is still paged, and no-op-safe when no session is installed. If the
    /// fill reader cannot be stopped — an in-flight recording still reads its staging memory —
    /// the session is kept and paging keeps working; that is reported, never fatal. `true` when
    /// the session is gone.
    fn retire_pager(&self) -> bool {
        let stopped = {
            let mut guard = self.moe_pager.lock().unwrap();
            let Some(sess) = guard.as_mut() else {
                return false;
            };
            if sess.has_paged_layers() {
                return false;
            }
            let Some(stopped) = sess.retire() else {
                tracing::warn!(
                    "[moe pager] every expert layer is resident, but a fill copy still reads the \
                     reader's staging memory; keeping the paged session until it is released"
                );
                return false;
            };
            *guard = None;
            stopped
        };
        // Stopping the reader joins its thread, which waits for a read in progress: outside the
        // session's lock. The pools are already freed above; the reader's own memory goes with it.
        drop(stopped);
        tracing::info!("[moe pager] all expert layers resident; pager session dropped");
        true
    }

    /// Allocate one resident `Weights` buffer per role of `banks` and fill it with that role's
    /// whole expert bank (see [`MoePagerSession::bank_bytes`] for where the bytes come from). The
    /// buffer is padded to a whole `u32` exactly as a resident weight upload is — the resident
    /// kernels read the tail in 4-byte units.
    ///
    /// All-or-nothing: a refused allocation or upload drops whatever was made so far and returns
    /// the error, so the caller can leave the pager untouched (see [`Self::promote_moe_layer`]).
    fn upload_resident_layer(
        &self,
        banks: &[(usize, crate::pager::Role, crate::pager::ExpertSource, usize)],
    ) -> Result<Vec<(usize, Box<dyn Buffer>)>> {
        let mut resident = Vec::with_capacity(banks.len());
        for (buf_id, role, source, n_expert) in banks {
            let bytes = source.stride_bytes.checked_mul(*n_expert).ok_or_else(|| {
                be(format!(
                    "promote_moe_layer: a {role:?} bank of {n_expert} experts x {} bytes overflows",
                    source.stride_bytes
                ))
            })?;
            let bank = {
                let guard = self.moe_pager.lock().unwrap();
                guard
                    .as_ref()
                    .ok_or_else(|| be("promote_moe_layer: the MoE pager session went away"))?
                    .bank_bytes(*buf_id)?
            };
            debug_assert_eq!(
                bank.len(),
                bytes,
                "bank_bytes sized the bank it was asked for"
            );
            let padded = crate::linear::pad_to_u32_align(&bank);
            let buffer = self.alloc_uninit(padded.len(), BufferUsage::Weights)?;
            self.upload(buffer.as_ref(), &padded)?;
            resident.push((*buf_id, buffer));
        }
        Ok(resident)
    }

    /// The resident replacements for promoted expert banks, held for one forward.
    ///
    /// The lock is taken even when the map is empty, and that is the point of returning it rather
    /// than an `Option`: holding it is what keeps a promotion from landing between a forward's
    /// snapshot and its paged-or-resident decision (which would leave it reading a placeholder
    /// after the layer was unregistered). With no aliases — every run that never promotes — it is
    /// an uncontended read lock taken once per forward, no allocation, and the caller's `None`
    /// drops per-resolution cost to one branch.
    pub(crate) fn weight_aliases(
        &self,
    ) -> std::sync::RwLockReadGuard<'_, crate::pager::WeightAliases> {
        self.weight_aliases
            .read()
            .expect("weight alias lock is never poisoned")
    }

    /// `INFR_PAGER_STATS=1` reporting hook — a no-op when no paged model is loaded. Also where
    /// `paging.trace` is flushed, so the trace on disk covers what the printed counters cover.
    ///
    /// A run whose every expert layer was promoted has no session left, but it is not a run that
    /// never paged: the aliases say the layers are resident. That is what the line below reports.
    pub fn print_moe_pager_stats(&self) {
        let promoted = !self.weight_aliases.read().unwrap().is_empty();
        match self.moe_pager.lock().unwrap().as_mut() {
            Some(s) => {
                if let Err(e) = s.flush_trace() {
                    tracing::warn!("[moe pager] {e}");
                }
                s.print_stats_if_enabled();
            }
            None if promoted && self.cfg().paging.stats => {
                tracing::info!("[moe pager] all expert layers resident; pager session dropped");
            }
            None => {}
        }
    }

    /// The paged-MoE session's VRAM counters summed over every pool, and how many experts it
    /// admitted as fills (`pager::MoePagerSession::fills`, also counted among the misses) — or
    /// `None` when no paged model is loaded.
    pub fn moe_pager_totals(&self) -> Option<(infr_core::pager::PagerStats, u64)> {
        let guard = self.moe_pager.lock().unwrap();
        let sess = guard.as_ref()?;
        let mut total = infr_core::pager::PagerStats::default();
        for (_, s, _) in sess.pool_stats() {
            total.hits += s.hits;
            total.misses += s.misses;
            total.evictions += s.evictions;
        }
        Some((total, sess.fills()))
    }

    /// [`Self::moe_pager_totals`]'s dense twin: the dense layer-streaming session's counters summed
    /// over every pool — or `None` when no weight of the loaded model streams. A replayed decode
    /// step stages nothing and is not counted (see `pager::DensePagerSession::pool_stats`).
    pub fn dense_pager_totals(&self) -> Option<crate::pager::DenseTotals> {
        let guard = self.dense_pager.lock().unwrap();
        let sess = guard.as_ref()?;
        let mut t = crate::pager::DenseTotals {
            groups: sess.n_streamed(),
            ..Default::default()
        };
        for (s, host) in sess.pool_stats() {
            t.vram.hits += s.hits;
            t.vram.misses += s.misses;
            t.vram.evictions += s.evictions;
            t.file_reads += host.map_or(0, |h| h.reads);
        }
        Some(t)
    }

    /// Locked access to the paged-MoE session for the adapter's `execute_static` — `pub(crate)`
    /// (only `adapter.rs` reaches into this); see `pager.rs`'s module doc for why this lives
    /// outside the `Graph`/`Bindings` seam instead of a per-op flag.
    pub(crate) fn moe_pager(&self) -> &crate::pager::MoePagerCell {
        &self.moe_pager
    }

    /// Install this model's dense layer-streaming session (see `pager::DensePagerSession`) —
    /// `init_moe_pager`'s dense twin, same call-order contract (BEFORE the seam's weight-load
    /// closure binds the first placeholder, so `Backend::dense_paged` already reads true).
    pub fn init_dense_pager(&self, layout: crate::pager::DensePagerLayout) -> Result<()> {
        // A poisoned backend allocates nothing (see `gpu_wait`).
        self.shared.live()?;
        let session = crate::pager::DensePagerSession::new(self, layout)?;
        *self.dense_pager.lock().unwrap() = Some(session);
        Ok(())
    }

    /// Register one streamed dense block with the session `init_dense_pager` installed — called
    /// from the seam's weight-load closure instead of uploading the block's full bytes. Panics if
    /// no session is installed (a caller bug: `init_dense_pager` must run first).
    pub fn register_dense_stream(
        &self,
        pool: usize,
        buf_id: usize,
        source: crate::pager::DenseSource,
    ) -> Result<()> {
        self.dense_pager
            .lock()
            .unwrap()
            .as_mut()
            .expect("register_dense_stream called before init_dense_pager")
            .register(pool, buf_id, source)
    }

    /// `INFR_PAGER_STATS=1` reporting hook — a no-op when no dense-streamed model is loaded. Also
    /// flushes `paging.trace`, as [`Self::print_moe_pager_stats`] does.
    pub fn print_dense_pager_stats(&self) {
        if let Some(s) = self.dense_pager.lock().unwrap().as_mut() {
            if let Err(e) = s.flush_trace() {
                tracing::warn!("[dense pager] {e}");
            }
            s.print_stats_if_enabled();
        }
    }

    /// [`Self::moe_pager`]'s dense twin — locked access for the adapter's `execute_static`.
    pub(crate) fn dense_pager(&self) -> &crate::pager::DensePagerCell {
        &self.dense_pager
    }

    // ── internal helpers ──────────────────────────────────────────────────────

    /// Create a `vk::Buffer` + pool allocation of the requested size/location.
    /// Device-local VRAM: total heap size and currently-available bytes. `available` comes from
    /// VK_EXT_memory_budget (live, accounts for other processes + our own allocations) when the
    /// extension is present, held at `budget_ceiling` where installed (the Mesa ANV
    /// unified-memory probe where the driver's free figure does not drop with our own
    /// allocations, and the Windows WDDM discrete device-local heap cap,
    /// `memory.wddm_budget_pct`, where idle `heapBudget` can contract under heavy allocation);
    /// otherwise it falls back to the total heap size (best effort).
    /// NOTE: the extension's `heapBudget` is a CEILING (how much this process may use in total),
    /// not free bytes — live free = `heapBudget - heapUsage`. Reporting the raw budget here once
    /// made `available` sit ~constant while we allocated GBs, which let the VRAM guard sail past
    /// a 53 GiB KV cache into VK_ERROR_DEVICE_LOST.
    ///
    /// The memory this backend holds that nothing uses (`VulkanShared::reclaimable`: the held
    /// activation buffers of `recycle.rs` and, with a live budget, the pool's empty device-local
    /// blocks) is added to `available`, as an estimate of the room it gives: an allocation that
    /// needs it gives it back first, but a block returns to the device only once all of it is
    /// free, so a held buffer sharing its block with a live one gives none, and one alone in its
    /// block gives the whole block (see `reclaimable`). It is carried as
    /// [`VramInfo::held`] as well, so [`VramInfo::alloc_room`] — the ceiling every sizing
    /// decision budgets against — leaves it out, exactly as the guard counts it. A reading
    /// changes nothing, so a poll (`infr serve`'s `/status`) does not cost the next forward its
    /// reuse. The guard reads `vram_info` without it, since it must see the device as it is, and
    /// the allocation that finds the room short gives it back and asks again.
    pub fn vram(&self) -> VramInfo {
        let held = self.shared.reclaimable();
        let mut v = vram_info(&self.shared, true);
        v.available = v.available.saturating_add(held).min(v.total);
        v.held = held;
        v
    }

    /// [`vram`](Self::vram) as the driver reports it, without the ceiling this backend holds the
    /// reading at where the driver's free figure does not drop with its own allocations: the
    /// figure a backend opened now would start from. For measuring what the device holds (a test
    /// building a `kernels.vulkan.vram_limit` on the memory in use reads it over time on one
    /// backend); every admission and sizing decision reads [`vram`](Self::vram). Hidden: only a
    /// test calls it.
    #[doc(hidden)]
    pub fn driver_vram(&self) -> VramInfo {
        vram_info(&self.shared, false)
    }

    /// Each heap's `(size, device-local, heapBudget, heapUsage)` as the driver reports it now,
    /// in heap order; budget and usage are `0` without `VK_EXT_memory_budget`. For a test that
    /// shows which heap a change in the room came from. Hidden: only a test calls it.
    #[doc(hidden)]
    pub fn heap_readings(&self) -> Vec<(u64, bool, u64, u64)> {
        heap_readings_from(&self.shared)
    }

    /// Bytes a new device-local allocation may still take before `check_vram_budget` REFUSES it:
    /// [`vram`](Self::vram)'s free figure minus the unused memory it reports as held
    /// ([`VramInfo::held`]) and the guard headroom the snapshot carries
    /// (`memory.guard_headroom_mib`). The live-device spelling of [`VramInfo::alloc_room`], which
    /// carries the full rationale.
    ///
    /// Sizing math must budget against this, not against `vram().available` — the guard enforces
    /// `used + want <= total - guard_headroom`, so the headroom at the bottom of "free" VRAM is
    /// reserved and can never be handed out. A context/placement decision that plans into it
    /// produces a session the allocator then refuses mid-prefill, which is the worst possible
    /// place to find out
    /// (observed on gemma-4-31B UD-Q5_K_XL: a clamped-but-exact 22610-token window died on a 2 MiB
    /// activation alloc at 23.86 GiB in use against a 23.73 GiB budget).
    ///
    /// Exact when the driver reports a live budget (VK_EXT_memory_budget, so `available` already
    /// nets out everything held); on the fallback path `available` is the whole heap, so this is
    /// the room only before this backend has allocated — which is when placement runs.
    pub fn alloc_room(&self) -> u64 {
        self.vram().alloc_room()
    }

    /// [`kv_spill_armed`] for this backend: its `kv.overflow`, whether it is unified-memory, and
    /// whether its driver reports a live budget.
    fn spill_armed(&self) -> bool {
        kv_spill_armed(
            kv_overflow_enabled(&self.cfg),
            self.shared.caps.unified_memory,
            self.shared.has_mem_budget,
        )
    }

    /// Where `kv.overflow`'s VRAM-first placement has put this backend's KV buffers so far: how
    /// many, and how many bytes, in device memory and in system RAM. All zero with the flag off.
    pub fn kv_spill_counts(&self) -> infr_core::budget::SpillCounts {
        self.shared.kv_spill.counts()
    }

    /// Maximum byte size of a `BufferUsage::Staging` (`Location::CpuToGpu`) allocation that
    /// lands on a heap counted by [`vram`](Self::vram).
    ///
    /// Returns `u64::MAX` on unified-memory devices (every heap is counted); on discrete GPUs,
    /// returns the heap size of the first `DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT` memory
    /// type (the BAR), or `0` if none exists. A larger staging buffer falls back to uncounted
    /// host RAM in the pool.
    pub fn staging_vram_cap(&self) -> u64 {
        if self.shared.caps.unified_memory {
            return staging_vram_cap_from(true, &[]);
        }
        let mp = unsafe {
            self.shared
                .instance
                .get_physical_device_memory_properties(self.shared.physical_device)
        };
        let mut types = [(vk::MemoryPropertyFlags::empty(), 0u64); vk::MAX_MEMORY_TYPES];
        let n = (mp.memory_type_count as usize).min(vk::MAX_MEMORY_TYPES);
        for (dst, t) in types[..n].iter_mut().zip(&mp.memory_types[..n]) {
            *dst = (
                t.property_flags,
                mp.memory_heaps[t.heap_index as usize].size,
            );
        }
        staging_vram_cap_from(false, &types[..n])
    }

    /// Bytes of a `bytes`-sized `BufferUsage::Staging` allocation that count against
    /// [`vram`](Self::vram): `bytes` when it fits [`staging_vram_cap`](Self::staging_vram_cap),
    /// `0` when it exceeds the BAR and falls back to uncounted host RAM.
    pub fn staging_vram_bytes(&self, bytes: u64) -> u64 {
        staging_vram_bytes_from(self.staging_vram_cap(), bytes)
    }

    /// Device memory `counted` bytes of counted upload staging cost against
    /// [`alloc_room`](Self::alloc_room): [`staging_ring_price_from`] at this device's price
    /// ([`staging_ring_doubled`](Self::staging_ring_doubled)). The price of the weight-load ring.
    fn staging_ring_price(&self, counted: u64) -> u64 {
        staging_ring_price_from(counted, self.staging_ring_doubled())
    }

    /// Whether the guard charges twice for each byte counted on this device's device-local
    /// host-visible staging heap ([`staging_ring_price_from`]): true only for a separate small BAR
    /// window whose budget, as the guard reads it, is below its size, so placing the ring there
    /// lowers the budget by its bytes on top of the usage they add. `false` on unified memory and
    /// on ReBAR discrete cards where the staging type lives in the card's own main VRAM heap,
    /// where the free figure is charged once.
    ///
    /// A caller that prices a ring it sizes itself reads this: the seam's pager and
    /// dense-streaming holdback is a fixed point of the price (`pager_ring_vram_over` in
    /// `infr-llama`), so it applies the price itself rather than pricing one counted figure.
    pub fn staging_ring_doubled(&self) -> bool {
        // On unified memory (and on ReBAR discrete cards, filtered in
        // `staging_heap_budget_below_size_from`) the staging allocation is not on a separate small
        // BAR heap of its own: the free figure is charged once, by the usage it adds.
        !self.shared.caps.unified_memory && self.staging_heap_budget_below_size()
    }

    /// What a resident weight load takes from [`alloc_room`](Self::alloc_room) besides the
    /// tensors' own bytes, as this backend can say before the load: how the resident-BDA arena
    /// places them (see [`WeightLoadCost`]) and the upload staging ring live while they are copied.
    pub fn weight_load_cost(&self) -> WeightLoadCost {
        WeightLoadCost {
            align: BDA_WEIGHT_ALIGN,
            block_min: BDA_BLOCK_MIN.min(self.shared.max_mem_alloc_size),
            staging: self.staging_ring_price(weight_ring_counted_bytes(
                self.weight_ring_placement(),
                self.staging_vram_cap(),
                self.shared.caps.unified_memory,
            )),
        }
    }

    /// Where the weight-load staging ring is allocated on this device: `memory.staging_ring`
    /// resolved by [`resolve_ring_placement`], once. [`weight_load_cost`](Self::weight_load_cost)
    /// prices the ring at this placement and [`make_staging_ring`](Self::make_staging_ring)
    /// allocates it there.
    fn weight_ring_placement(&self) -> RingPlacement {
        *self.shared.ring_placement.get_or_init(|| {
            let setting = self.shared.tuning.staging_ring;
            let auto = setting == tuning::StagingRing::Auto;
            resolve_ring_placement(
                setting,
                auto && self.staging_ring_doubled() && self.staging_heap_lowers_budget(),
                auto && self.system_ring_memory_type().is_some(),
            )
        })
    }

    /// [`staging_heap_lowers_budget_from`] on this device's live reading.
    fn staging_heap_lowers_budget(&self) -> bool {
        let (mp, reading) = memory_reading(&self.shared);
        staging_heap_lowers_budget_from(&mp, &reading)
    }

    /// The memory type of the system-placed ring ([`system_ring_type`]) on this device, if it has
    /// one.
    fn system_ring_memory_type(&self) -> Option<u32> {
        let mp = unsafe {
            self.shared
                .instance
                .get_physical_device_memory_properties(self.shared.physical_device)
        };
        let ci = vk::BufferCreateInfo::default()
            .size(4096)
            .usage(BUFFER_USAGE | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let bits = unsafe {
            let b = self.shared.device.create_buffer(&ci, None).ok()?;
            let bits = self
                .shared
                .device
                .get_buffer_memory_requirements(b)
                .memory_type_bits;
            self.shared.device.destroy_buffer(b, None);
            bits
        };
        system_ring_type(&mp, bits)
    }

    /// `memory.weight_overhead_bp` as this backend resolved it, in parts per ten thousand: the
    /// share the pre-load fit adds to a weight or pager-arena commitment (`VramInfo::
    /// weight_overhead_bp` carries the same value). Read without a driver query.
    pub fn weight_overhead_bp(&self) -> u32 {
        self.shared.tuning.weight_overhead_bp
    }

    /// Whether the driver reports the staging heap's budget, as the guard reads it, below that
    /// heap's own size, which is where it lowers the budget by what is allocated there and the free
    /// figure the guard reads falls by twice what is placed in it
    /// ([`staging_ring_price_from`]).
    fn staging_heap_budget_below_size(&self) -> bool {
        let (mp, reading) = memory_reading(&self.shared);
        staging_heap_budget_below_size_from(&mp, &reading, |heap| heap_ceiling(&self.shared, heap))
    }

    /// Live `VkDeviceMemory` objects this backend holds, exactly: every block the pool's heap holds
    /// (shared, personal and dedicated; heapr owns them, so its count is the one) plus those the
    /// backend allocated itself (`raw_memory_allocations`, which includes a P2P export or import
    /// and a host-pointer import). Takes the pool's lock to sum the adapter's per-type counters,
    /// so it is for a test, `prof.vram` and the KV allocation-count check
    /// (`admit_memory_allocation`, once per KV buffer), not for every allocation.
    pub fn device_memory_allocations(&self) -> u64 {
        self.shared.memory_objects()
    }

    /// The block tunables this backend's pool was built with, for a test that builds a pool of
    /// its own on the same device.
    #[cfg(test)]
    pub(crate) fn block_sizing(&self) -> pool::BlockSizing {
        pool::BlockSizing::from_tuning(&self.shared.tuning, self.shared.has_mem_budget)
    }

    /// `maxMemoryAllocationCount`, read at construction: how many `VkDeviceMemory` objects this
    /// device allows at once.
    pub fn max_device_memory_allocations(&self) -> u64 {
        self.shared.max_memory_allocations
    }

    /// Device-memory budget guard: hard-error BEFORE a device-local allocation of `want` bytes
    /// that would exceed the budget. Over-committing does not fail cleanly on GPUs — the driver
    /// accepts the allocation and then evicts, which on a discrete card means reading weights back
    /// across PCIe (measured: a 41 GiB device-local run on a 24 GiB 7900 XTX quietly placed 18 GiB
    /// in GTT) and can end in a device-lost (TDR) mid-inference. The only safe failure point is
    /// here, at allocation time (mirrors the Metal backend's working-set guard).
    ///
    /// The budget comes from [`vram_info`], which counts device-local heaps on a discrete card and
    /// EVERY heap on a unified-memory part (where they are one pool of DDR — see its doc). Uses the
    /// LIVE per-heap budget when VK_EXT_memory_budget is present (it accounts for other processes
    /// and everything we already hold); otherwise falls back to this backend's tracked bytes
    /// against the total heap. The snapshot's `guard_headroom` (`memory.guard_headroom_mib`)
    /// absorbs allocation slop (alignment, pool block rounding) and driver-internal
    /// allocations. `INFR_NO_VRAM_GUARD=1` disables the check
    /// (restoring the old fail-late behavior).
    ///
    /// Sub-MiB allocations skip the check (no per-tiny-alloc driver query; they cannot
    /// individually blow the budget and stay covered by the next large allocation's check).
    ///
    /// This is the guard for an allocation of its own of `want` bytes; `make_buf_ex` asks
    /// [`check_vram_commit`](Self::check_vram_commit) with what a pooled buffer commits.
    ///
    /// A refusal gives the held activation buffers (`recycle.rs`) back to the allocator, destroys
    /// the pool's empty blocks, and asks once more, as they are memory the guard counts as in use
    /// that nothing is using.
    fn check_vram_budget(&self, want: u64) -> Result<()> {
        match self.check_vram_commit(pool::Commit::Own(want)) {
            Err(_) if self.release_recycled() > 0 => {
                self.check_vram_commit(pool::Commit::Own(want))
            }
            checked => checked,
        }
    }

    /// [`check_vram_budget`](Self::check_vram_budget) for what an allocation commits (see
    /// [`pool::Commit`]). The live budget counts every pool block whole from the moment
    /// it is opened (held at the budget at open where the driver's own figure does not:
    /// [`VulkanShared::budget_ceiling`]), so a pooled buffer that lands in an open block's free
    /// space is charged nothing, and is let through unasked, while one that opens a block is
    /// charged the whole block, whatever its own size. Exact as far as the heap's plan of its shared blocks
    /// (`pool`) is exact; `make_buf_ex` runs it under the pool's lock, so no other allocation can
    /// take the free range it counted on. The live budget it reads can still move between the
    /// check and the allocation: with other processes, and with this process's own allocations
    /// that do not go through the pool and so do not wait for its lock — P2P exports and imports
    /// (`p2p.rs`) — made on another thread. (The unified-memory spill, `INFR_KV_OVERFLOW`'s host
    /// KV and the system-placed staging ring, `alloc_vram_mapped`, are made under the pool's lock;
    /// the spill's own check, of its size, and the ring's on unified memory run before it takes
    /// the lock.)
    fn check_vram_commit(&self, commit: pool::Commit) -> Result<()> {
        if self.cfg.kernels.vulkan.no_vram_guard {
            return Ok(());
        }
        // The decision is `pool::admits`, over the same snapshot arithmetic as `kv_stays_in_vram`
        // (`budget_snapshot`, `pool::fits_budget`), so the hard guard here and the VRAM-first KV
        // spill can never disagree. The driver is asked only for a commitment the guard checks.
        let mut seen = None;
        let admitted = pool::admits(commit, || {
            let snapshot = self.budget_snapshot();
            seen = Some(snapshot);
            (snapshot.1, snapshot.2)
        });
        if admitted {
            return Ok(());
        }
        let (v, used, budget) = seen.expect("a refused commitment was checked against a reading");
        let want = commit.bytes();
        let heaps = if v.uma {
            "unified memory (all heaps — this GPU shares system RAM)"
        } else {
            "device-local"
        };
        let requested = match commit {
            pool::Commit::NewBlock { block, request } => format!(
                "{} requested (the new shared block a {} buffer opens)",
                fmt_bytes(block),
                fmt_bytes(request),
            ),
            _ => format!("{} requested", fmt_bytes(want)),
        };
        Err(be(format!(
            "{} budget exceeded: {requested} + {} already in use ({}) > {} budget ({} {heaps}{} \
                 minus {} headroom). Refusing to over-commit: exceeding it doesn't fail \
                 cleanly — the driver evicts (weights get read back over the bus) or the device is \
                 lost (TDR) mid-inference. Use a smaller context (INFR_CTX), a smaller/more- \
                 quantized model, close other GPU processes, or run on the CPU backend \
                 (INFR_DEV=cpu). INFR_NO_VRAM_GUARD=1 overrides at your own risk.",
            if v.uma { "Unified-memory" } else { "VRAM" },
            fmt_bytes(used),
            if v.live {
                "live driver budget"
            } else {
                "tracked by this process; no VK_EXT_memory_budget"
            },
            fmt_bytes(budget),
            fmt_bytes(v.total),
            v.limit_note(),
            fmt_bytes(v.guard_headroom),
        )))
    }

    /// Whether `INFR_KV_OVERFLOW`'s VRAM-first placement keeps a KV buffer of `bytes` in device
    /// memory: [`kv_stays_in_vram`] over the used/budget figures
    /// [`check_vram_budget`](Self::check_vram_budget) reads, this backend's KV tally and cap, the
    /// buffer priced at what `Backend::kv_alloc_cost` says the device commits for it, and the
    /// session's spill reserve held free (with one buffer of room past it, the placement's
    /// granularity). It prices the buffer at that commitment where the guard
    /// checks the driver's `requirements.size` for it, and it ignores `INFR_NO_VRAM_GUARD` and the
    /// sub-MiB skip — a placement decision, not a safety gate — so a `true` with a zero reserve is
    /// the guard's admission only as far as the two sizes agree (B13: the driver can take a few KB
    /// more), and a VRAM allocation the guard then refuses goes to system RAM instead.
    ///
    /// Memory the backend holds that nothing uses ([`VulkanShared::reclaimable`]: held activation
    /// buffers, empty pool blocks) is counted as used by that reading, so a buffer it would push
    /// to system RAM is tested again with it counted as room; when that fits, it is given back
    /// ([`VulkanShared::release_recycled`]) and the decision is made on what the device then
    /// reports, as the unified-memory spill decides (`make_buf_ex_once`).
    fn kv_stays_in_vram(&self, bytes: u64) -> bool {
        let committed = self.shared.kv_alloc_cost().0.committed(bytes);
        let reserve = self.shared.kv_spill_reserve.load(Ordering::Relaxed);
        let cap = kv_overflow_vram_cap(&self.cfg);
        let stays = |reclaimed: u64| {
            let (_, used, budget) = self.budget_snapshot();
            kv_stays_in_vram(
                used.saturating_sub(reclaimed),
                budget,
                reserve,
                committed,
                &self.shared.kv_spill,
                cap,
                bytes,
            )
        };
        stays(0) || (stays(self.shared.reclaimable()) && self.release_recycled() > 0 && stays(0))
    }

    /// The device memory snapshot the guard decides against, with the bytes it counts as used
    /// (the live figure, or this backend's own tally without a live budget) and the budget that
    /// `used` is charged against ([`budget_snapshot_of`](Self::budget_snapshot_of)).
    ///
    /// Runs under the pool's lock (the admit closure), so it reads the device as it is, held
    /// activation buffers counted as in use, and never gives them back, which takes that lock.
    fn budget_snapshot(&self) -> (VramInfo, u64, u64) {
        Self::budget_snapshot_of(
            vram_info(&self.shared, true),
            self.shared.device_used.load(Ordering::Relaxed),
        )
    }

    /// [`budget_snapshot`](Self::budget_snapshot)'s arithmetic over a snapshot and this backend's
    /// own byte tally, pure so it is testable without a device.
    ///
    /// The budget is the snapshot's [`alloc_room`](VramInfo::alloc_room) spelled as a whole figure
    /// for [`pool::fits_budget`]: a live `used` is measured from the same free figure the headroom
    /// is taken off, so it is added back on; without a live budget `used` is this backend's own
    /// tally, which `fits_budget` subtracts from the ceiling itself. Either way the headroom is
    /// subtracted exactly once, from the value the snapshot carries.
    fn budget_snapshot_of(v: VramInfo, tracked_used: u64) -> (VramInfo, u64, u64) {
        let used = if v.live {
            v.total.saturating_sub(v.available)
        } else {
            tracked_used
        };
        let budget = if v.live {
            used.saturating_add(v.alloc_room())
        } else {
            v.alloc_room()
        };
        (v, used, budget)
    }

    /// First device-local memory type compatible with `type_bits` (from a buffer's requirements).
    fn find_memory_type(&self, type_bits: u32, props: vk::MemoryPropertyFlags) -> Option<u32> {
        let mp = unsafe {
            self.shared
                .instance
                .get_physical_device_memory_properties(self.shared.physical_device)
        };
        (0..mp.memory_type_count).find(|&i| {
            (type_bits & (1 << i)) != 0
                && mp.memory_types[i as usize].property_flags.contains(props)
        })
    }

    /// Bind `buffer` to a fresh, persistently mapped dedicated block of exactly memory type `ty`,
    /// made in the pool's heap ([`pool::Pool::allocate_in_type`]), so it is one of the heap's
    /// blocks in the live `VkDeviceMemory` count. Its callers are the unified-memory overflow
    /// spill, the host KV buffers (`alloc_kv_host`) and the system-placed upload staging ring
    /// (`alloc_host_mapped`), each named by `usage`. See [`Backing::Vram`].
    ///
    /// The caller owns `buffer`, unbound, and must destroy it if this returns `Err`;
    /// `requirements` are `buffer`'s own (`vkGetBufferMemoryRequirements`), which the dedicated
    /// block is made at. Counted in the heap's blocks whatever `usage` is, and charged to
    /// `device_used` like any other allocation for [`MappedUse::Device`] only (the others live off
    /// the device-local heap and are deliberately not counted against it); `budget_check` asks the
    /// guard to admit the size first, as it does for any counted allocation.
    ///
    /// `device_address` says the buffer was created with `SHADER_DEVICE_ADDRESS` usage (a
    /// paged-MoE `alloc_arena_bda` / resident-BDA `bda_weight_alloc` block that spilled onto the UMA
    /// overflow heap, a host KV buffer, a staging slot), so its address is read into `own_addr`.
    /// The block carries the `DEVICE_ADDRESS` allocate flag either way, as every block of the pool
    /// does (`Pool::new`), so binding such a buffer never violates
    /// VUID-VkMemoryAllocateInfo-flags-03331.
    fn alloc_vram_mapped(
        &self,
        buffer: vk::Buffer,
        size: usize,
        requirements: &vk::MemoryRequirements,
        ty: u32,
        usage: MappedUse,
        device_address: bool,
        budget_check: bool,
    ) -> Result<VkBuffer> {
        let spilled = usage != MappedUse::Device;
        // The KV-overflow path (`alloc_kv_host`) places bytes in SYSTEM RAM across PCIe, not VRAM,
        // so it opts out of the device-local budget guard entirely (`budget_check == false`). The
        // UMA spill keeps it: on a unified part every heap IS the same DDR pool and the guard
        // budgets against all of them.
        if budget_check {
            self.check_vram_budget(requirements.size)?;
        }
        // The host writes and reads this memory through `ptr` with no flush or invalidate.
        let mp = unsafe {
            self.shared
                .instance
                .get_physical_device_memory_properties(self.shared.physical_device)
        };
        check_host_mappable(
            &format!("a mapped allocation in memory type {ty}"),
            mp.memory_types[ty as usize].property_flags,
        )?;

        // SAFETY: the caller hands over `buffer` unbound, with its own requirements (this
        // function's contract), and destroys it only after this returns, so after the heap is done
        // with it; the heap refuses a block whose size differs from `requirements.size`.
        let dedicated = unsafe { DedicatedBuffer::new(buffer, requirements.size) };
        let kind = match usage {
            MappedUse::Device => pool::MemKind::Mapped,
            MappedUse::Spill => pool::MemKind::MappedSpill,
            MappedUse::HostStaging => pool::MemKind::MappedStaging,
        };
        let alloc = self
            .shared
            .pool
            .allocate_in_type(*requirements, ty, dedicated, kind)?;
        // The heap maps every block of a host-visible type, and `ty` is one (checked above).
        let Some(ptr) = self.shared.pool.mapped_ptr(&alloc) else {
            self.shared.pool.free(alloc);
            return Err(be(format!(
                "the dedicated block in memory type {ty} was not mapped"
            )));
        };
        let bound = unsafe {
            self.shared.device.bind_buffer_memory(
                buffer,
                self.shared.pool.memory(&alloc),
                alloc.offset(),
            )
        };
        if let Err(e) = bound {
            self.shared.pool.free(alloc);
            return Err(be(format!("bind_buffer_memory (mapped, type {ty}): {e}")));
        }

        // Charge the device-local budget tally — UNLESS this is a UMA/host spill, which lives off
        // the device-local heap and must not count against it (balanced in `VkBuffer::drop`).
        if !spilled {
            self.shared
                .device_used
                .fetch_add(requirements.size, Ordering::Relaxed);
        }

        // Mirror `make_buf_ex`'s own-address computation: `device_address` here means the caller
        // already added `SHADER_DEVICE_ADDRESS` to the buffer's usage, and the block carries the
        // matching `DEVICE_ADDRESS` memory-allocate flag, so the query is valid.
        let own_addr = device_address.then(|| unsafe {
            self.shared
                .device
                .get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buffer))
        });

        Ok(VkBuffer {
            shared: Arc::clone(&self.shared),
            buffer,
            backing: Backing::Vram {
                alloc: ManuallyDrop::new(alloc),
                ptr,
                spilled,
            },
            // Logical size = what the caller asked for; `requirements.size` only rounds it up for
            // alignment, and `fill_buf`/`upload` must not touch past the logical extent.
            size,
            mem_size: requirements.size,
            location: Location::GpuOnly,
            sub_offset: 0,
            own_addr,
            act_bytes: 0,
        })
    }

    fn make_buf(&self, size: usize, location: Location, label: &str) -> Result<VkBuffer> {
        self.make_buf_ex(size, location, label, false, false)
    }

    /// Allocate one KV-cache buffer in SYSTEM RAM (host-visible, non-device-local heap) WITH a
    /// device address — the opt-in `INFR_KV_OVERFLOW` path. The KV read seam is 100%
    /// `bufferDeviceAddress` (issue #74: `attn_partial`/`attn_kv`/dequant read K/V only
    /// through `k_addr`/`v_addr` pointers), so a KV buffer whose bytes live off-device is read by
    /// attention over PCIe with NO shader change; only the store→read barrier's inert bound
    /// descriptors still bind the same buffer, which is valid on any heap. Same bytes, different
    /// heap ⇒ bit-identical logits to a VRAM KV cache, at PCIe bandwidth.
    ///
    /// This is SYSTEM RAM, not VRAM, so it does NOT go through the device-local budget guard
    /// (`budget_check == false`) and is NOT charged to `device_used` (`spilled == true`) — leaving
    /// the VRAM guard to protect only the weights + activations that live on-device. Requires
    /// `host_overflow_type` (present on RDNA3 = the GTT host-visible type); the caller has already
    /// checked the flag, so a missing type here is a hard error rather than a silent VRAM fallback.
    fn alloc_kv_host(&self, size: usize) -> Result<VkBuffer> {
        let ty =
            self.shared.host_overflow_type.ok_or_else(|| {
                be("INFR_KV_OVERFLOW set but this device exposes no host-visible non-device-local \
                memory type to place the KV cache in — unset it to run in VRAM".to_string())
            })?;
        // KV buffers are addressed by device address (issue #74), so this buffer needs the
        // SHADER_DEVICE_ADDRESS usage exactly like the VRAM KV path (`make_buf_ex(.., true)`).
        let usage = vk::BufferUsageFlags::from_raw(
            BUFFER_USAGE.as_raw() | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS.as_raw(),
        );
        // 4-byte-rounded create size (`fill_span`) — matches `make_buf_ex`; identity for any
        // 4-aligned `size` (all current KV buffers), keeps device-local zero-init in-bounds.
        let buf_ci = vk::BufferCreateInfo::default()
            .size(fill_span(size))
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let buffer = unsafe { self.shared.device.create_buffer(&buf_ci, None) }
            .map_err(|e| be(format!("create_buffer(kv-host): {e}")))?;
        let requirements = unsafe { self.shared.device.get_buffer_memory_requirements(buffer) };
        if requirements.memory_type_bits & (1 << ty) == 0 {
            unsafe { self.shared.device.destroy_buffer(buffer, None) };
            return Err(be(
                "INFR_KV_OVERFLOW: the host-visible overflow memory type is not compatible with a \
                 KV storage buffer on this device"
                    .to_string(),
            ));
        }
        // MappedUse::Spill (NOT charged to device_used), device_address=true,
        // budget_check=false (this is system RAM). On Err, `alloc_vram_mapped` leaves the buffer
        // to us.
        self.alloc_vram_mapped(
            buffer,
            size,
            &requirements,
            ty,
            MappedUse::Spill,
            true,
            false,
        )
        .inspect_err(|_| unsafe { self.shared.device.destroy_buffer(buffer, None) })
    }

    /// Provision the `W_hat` scratch of the native EXL3 path to at least `bytes`: the one buffer
    /// every multi-row trellis linear dequantizes into for the f16 GEMM, which reads it by device
    /// address. `compile` calls this for every graph that has such a linear, so a failure to
    /// allocate surfaces there, before any recording, and `execute` never allocates or grows it
    /// ([`Self::exl3_scratch`] only looks it up). A graph that needs more than the buffer holds
    /// replaces it after the device has finished with the old one. That is safe because no
    /// recording can name the old buffer: a static execute records and submits inside one call, and
    /// the record-once replay tapes are single-row decode graphs, which dequantize nothing.
    ///
    /// Exclusive use: the scratch is one buffer per backend, so two executes running at once would
    /// dequantize into it over each other. They cannot: the backend's command pool is externally
    /// synchronised (see `cmd_pool`), so one backend is never driven from two threads at once, and
    /// under `infr serve --parallel N` the per-step baton (`StepGate`) is what takes the turns; a
    /// step records, submits and waits for its whole forward inside its turn. Every `execute` is
    /// therefore the scratch's only user while it runs. A graph that needs more than the buffer
    /// holds (a span or partial-layer graph has a smaller maximum than a full one compiled after
    /// it) grows it in `compile`, and that is safe for the same reason: `compile` and `execute`
    /// take turns under the baton (the prefill chunk loop in `seam/runner.rs` compiles each
    /// chunk's graph after taking its turn), so no other sequence is recording against the old
    /// buffer while it is replaced.
    ///
    /// The buffer lives as long as the backend, which is as long as the model it serves (each
    /// loaded model owns its backend, like its weight arenas), so unloading the model frees it.
    pub fn provision_exl3_scratch(&self, bytes: usize) -> Result<()> {
        let mut slot = self.exl3_scratch.lock().unwrap();
        if slot.as_ref().is_some_and(|b| b.len_bytes() >= bytes) {
            return Ok(());
        }
        if slot.is_some() {
            Backend::sync(self)?;
            *slot = None;
        }
        *slot = Some(self.alloc_arena_bda(bytes)?.0.into());
        Ok(())
    }

    /// The scratch [`Self::provision_exl3_scratch`] made, at least `bytes` long. An execute that
    /// finds none big enough is a graph that skipped `compile`, and fails loudly rather than
    /// allocating mid-recording.
    pub fn exl3_scratch(&self, bytes: usize) -> Result<std::sync::Arc<dyn Buffer>> {
        self.exl3_scratch
            .lock()
            .unwrap()
            .as_ref()
            .filter(|b| b.len_bytes() >= bytes)
            .cloned()
            .ok_or_else(|| {
                be(format!(
                    "vulkan: the EXL3 W_hat scratch ({bytes} bytes needed) was not provisioned; \
                     `compile` provisions it for every graph with a multi-row trellis linear"
                ))
            })
    }

    /// Allocate the paged-MoE expert arena as a `bufferDeviceAddress` buffer and return it with its
    /// 64-bit `VkDeviceAddress`. Unlike a plain SSBO arena (capped at `maxStorageBufferRange`), the
    /// paged expert kernels read this through a `GL_EXT_buffer_reference` pointer, so it may be as
    /// large as VRAM allows. Always a dedicated GpuOnly allocation, budget-guarded like any weight;
    /// the `SHADER_DEVICE_ADDRESS` usage + the allocator's DEVICE_ADDRESS memory flag are what let
    /// `get_buffer_device_address` succeed.
    pub fn alloc_arena_bda(&self, bytes: usize) -> Result<(Box<dyn Buffer>, u64)> {
        // A poisoned backend allocates nothing (see `gpu_wait`).
        self.shared.live()?;
        let buf = self.make_buf_ex(bytes, Location::GpuOnly, "moe-arena", true, true)?;
        // `make_buf_ex(device_address=true)` already queried + stored this handle's address in
        // `own_addr` — reuse it rather than issuing a second identical `get_buffer_device_address`.
        let addr = buf
            .own_addr
            .expect("moe-arena built with device_address=true carries an own_addr");
        Ok((Box::new(buf) as Box<dyn Buffer>, addr))
    }

    /// Sub-allocate `size` bytes for a resident weight tensor from the BDA arena (see
    /// [`BdaWeightArena`]). Bump-allocates within the current block at [`BDA_WEIGHT_ALIGN`]; when the
    /// request doesn't fit the current block's remainder, opens a fresh dedicated block (never
    /// splitting a tensor across two blocks). Returns a `VkBuffer` that shares the
    /// block's single `vk::Buffer` handle (`Backing::BdaSub`) with `sub_offset` set to this tensor's
    /// offset within it — see that variant's doc for why the handle must never be bound as a
    /// descriptor at its full range.
    fn bda_weight_alloc(&self, size: usize) -> Result<VkBuffer> {
        // Load-time guard for the BYTE half of the addressing invariant (see
        // [`BDA_ADDRESSING_UNIT_MAX`] / [`BdaWeightArena`]): a single arena tensor at or above 4 GiB
        // would wrap the u32 intra-unit byte offsets the STREAMED kernels apply, silently reading
        // the wrong weights. Reject it LOUDLY here rather than let it corrupt output in-kernel. This
        // is distinct from the `max_mem_alloc_size` block error below (a device-allocation limit) —
        // this is an addressing limit that a bigger device or heap does NOT lift. The ELEMENT half
        // of the invariant (< 4 Gi elements, the binding cap for sub-byte quants) needs shape+dtype
        // and is enforced at the geometry chokepoints (`expert_stride_bytes`, the loader seam).
        if size as u64 >= BDA_ADDRESSING_UNIT_MAX {
            return Err(be(format!(
                "resident-BDA weight tensor ({size} bytes) exceeds the u32 addressing unit \
                 ({BDA_ADDRESSING_UNIT_MAX} bytes / 4 GiB) — intra-tensor offsets are u32; a single \
                 tensor this large needs a wider addressing scheme, not a bigger allocation"
            )));
        }
        let want = (size as u64).max(1).next_multiple_of(BDA_WEIGHT_ALIGN);
        let mut guard = self.bda_weight_arena.lock().unwrap();
        let arena = guard.get_or_insert_with(BdaWeightArena::default);

        // First-fit over ALL open blocks, not just the last: a big tensor opens an exact-size
        // (fully consumed) block, so last-block-only would strand every earlier block's tail and
        // open a fresh `BDA_BLOCK_MIN` block for EACH tiny tensor that follows a big one — ~64 MiB
        // stranded per norm gamma, GiBs across a model's layers (caught live: Qwen3-30B-A3B
        // tripped the VRAM guard flag-on while fitting comfortably flag-off).
        for b in arena.blocks.iter_mut() {
            let off = b.cursor.div_ceil(BDA_WEIGHT_ALIGN) * BDA_WEIGHT_ALIGN;
            if off + want <= b.size {
                b.cursor = off + want;
                return Ok(VkBuffer {
                    shared: Arc::clone(&self.shared),
                    buffer: b.handle.buf.buffer,
                    backing: Backing::BdaSub(Arc::clone(&b.handle)),
                    size,
                    mem_size: 0,
                    location: Location::GpuOnly,
                    sub_offset: off as usize,
                    // `device_addr()` derives a `BdaSub`'s address from the block's `base_addr` +
                    // `sub_offset` — no own address needed here.
                    own_addr: None,
                    act_bytes: 0,
                });
            }
        }

        // The current block (if any) has no room: open a fresh dedicated block sized to the
        // request, floored at `BDA_BLOCK_MIN` and capped at `max_mem_alloc_size` — a whole
        // multi-GiB model can't be one `vkAllocateMemory`, same reasoning as `WeightArena`'s block
        // cap. A single tensor bigger than the cap can't be placed at all; report it rather than
        // silently truncating.
        let block_bytes = want.max(BDA_BLOCK_MIN).min(self.shared.max_mem_alloc_size);
        if want > block_bytes {
            return Err(be(format!(
                "resident-BDA weight tensor ({want} bytes) exceeds max_mem_alloc_size ({} bytes) \
                 — cannot fit in a single arena block",
                self.shared.max_mem_alloc_size
            )));
        }
        let block_buf = self.make_buf_ex(
            block_bytes as usize,
            Location::GpuOnly,
            "resident-bda",
            true,
            true,
        )?;
        let buffer = block_buf.buffer;
        // `make_buf_ex(device_address=true)` already stored the block's address in `own_addr`;
        // reuse it instead of a second identical `get_buffer_device_address`.
        let base_addr = block_buf
            .own_addr
            .expect("resident-bda block built with device_address=true carries an own_addr");
        let handle = Arc::new(BdaBlockHandle {
            buf: block_buf,
            base_addr,
        });
        arena.blocks.push(BdaArenaBlock {
            handle: Arc::clone(&handle),
            size: block_bytes,
            cursor: want,
        });
        Ok(VkBuffer {
            shared: Arc::clone(&self.shared),
            buffer,
            backing: Backing::BdaSub(handle),
            size,
            mem_size: 0,
            location: Location::GpuOnly,
            sub_offset: 0,
            own_addr: None,
            act_bytes: 0,
        })
    }

    /// Test-support hook: sub-allocate a resident-BDA weight tensor via `Self::bda_weight_alloc`
    /// directly — the same "construct the arena alloc directly" approach
    /// `resident_bda_weight_arena_roundtrip` (this module's own `#[cfg(test)]`) uses, exposed as
    /// `pub` so an external `tests/*.rs` integration binary (which only links the crate's public
    /// API, never its private items) can build a buffer whose `device_addr()` reports `Some` and
    /// drive dispatch routing on it. Boxed as `Box<dyn Buffer>` since `VkBuffer` itself is
    /// private.
    pub fn bda_weight_alloc_for_test(&self, size: usize) -> Result<Box<dyn Buffer>> {
        self.bda_weight_alloc(size)
            .map(|b| Box::new(b) as Box<dyn Buffer>)
    }

    /// [`make_buf`](Self::make_buf) with an explicit dedicated-allocation override. Post-load
    /// memory hygiene: `force_dedicated` bypasses the pool's shared (sub-allocating)
    /// memory blocks entirely, so a TRANSIENT buffer frees its `VkDeviceMemory` fully on drop.
    /// Without it, sub-block transients grow shared blocks the pool then RETAINS: its policy
    /// (`pool::BlockPolicy`, at its default gpu-allocator 0.28's rule) destroys an emptied shared
    /// block only while another shared block exists in the same memory type, and only a refused
    /// allocation trims the last one (`VulkanShared::release_recycled`) — so the last
    /// host-visible block (up to `pool::MAX_HOST_BLOCK`, and a device-local one of up to
    /// `pool::MAX_DEVICE_BLOCK`) would sit empty in the ReBAR heap until one did. Used by the
    /// weight-upload staging path below and by every KV cache buffer (`make_alloc`); never on a
    /// per-token path (a dedicated allocation costs a `vkAllocateMemory`, fine once per tensor at
    /// load or per KV buffer at a slot's allocation, wrong per token).
    ///
    /// An allocation that is refused, by the guard or by the driver, gives the held activation
    /// buffers (`recycle.rs`) back to the allocator, destroys the pool's empty blocks, and is
    /// tried once more: they are device memory in use that nothing is using.
    fn make_buf_ex(
        &self,
        size: usize,
        location: Location,
        label: &str,
        force_dedicated: bool,
        device_address: bool,
    ) -> Result<VkBuffer> {
        let pool_use = if force_dedicated {
            pool::PoolUse::Dedicated
        } else {
            pool::PoolUse::Other
        };
        self.make_buf_for(size, location, label, pool_use, device_address)
    }

    /// [`make_buf_ex`](Self::make_buf_ex) for a buffer used as `pool_use`, which decides the size
    /// from which it gets a dedicated block ([`pool::dedicates`]): `make_alloc` passes
    /// [`pool::PoolUse::Activations`] for an activation buffer.
    fn make_buf_for(
        &self,
        size: usize,
        location: Location,
        label: &str,
        pool_use: pool::PoolUse,
        device_address: bool,
    ) -> Result<VkBuffer> {
        pool::try_after_release(
            || self.make_buf_ex_once(size, location, label, pool_use, device_address),
            || {
                if location == Location::GpuOnly {
                    self.release_recycled()
                } else {
                    0
                }
            },
        )
    }

    /// One attempt at [`make_buf_ex`](Self::make_buf_ex). A request bigger than the heap its
    /// memory type is in fails as [`pool::Failed`] that a retry cannot cure.
    fn make_buf_ex_once(
        &self,
        size: usize,
        location: Location,
        label: &str,
        pool_use: pool::PoolUse,
        device_address: bool,
    ) -> std::result::Result<VkBuffer, pool::Failed> {
        // `device_address` (the paged-MoE / resident-BDA arena blocks): add SHADER_DEVICE_ADDRESS
        // so the buffer can be handed to a shader as a 64-bit pointer. Its backing memory needs the
        // matching DEVICE_ADDRESS alloc flag — the pool sets it on every block (`Pool::new`), on the
        // pooled path below and on the UMA-overflow spill's (`alloc_vram_mapped`) alike.
        let usage = if device_address {
            vk::BufferUsageFlags::from_raw(
                BUFFER_USAGE.as_raw() | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS.as_raw(),
            )
        } else {
            BUFFER_USAGE
        };
        // Created at the 4-byte-rounded size (`fill_span`) so the device-local zero-init can cover
        // the whole logical extent — see `fill_span`. Identity for any 4-aligned `size` (all current
        // tensors), so `requirements.size`/the address are unchanged on every live path.
        let buf_ci = vk::BufferCreateInfo::default()
            .size(fill_span(size))
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);

        let buffer = unsafe { self.shared.device.create_buffer(&buf_ci, None) }
            .map_err(|e| be(format!("create_buffer: {e}")))?;

        let requirements = unsafe { self.shared.device.get_buffer_memory_requirements(buffer) };

        // Large buffers (KV cache, big weights) get a DEDICATED exact-size VkDeviceMemory;
        // otherwise they sub-allocate into the pool's shared blocks (up to
        // `pool::MAX_DEVICE_BLOCK`) and waste the remainder (e.g. 3×67MB KV buffers per block
        // leave ~55MB unused — ~0.7GB across a long-context KV cache). Small/transient buffers
        // stay sub-allocated (cheap, pooled), and so do activations below
        // `memory.act_pool_max_mib`.
        let dedicated =
            pool::dedicates(pool_use, requirements.size, &self.shared.tuning).then(|| {
                // SAFETY: `buffer` was created above on this device, is not bound to memory and is
                // destroyed only on the failure paths below, after the pool is done with it, and
                // `requirements.size` is what `vkGetBufferMemoryRequirements` reported for it.
                unsafe { DedicatedBuffer::new(buffer, requirements.size) }
            });

        // ── UMA spill: device-local heap full, put this on the other heap ─────────────────────
        // UNIFIED-MEMORY PARTS ONLY (`uma_overflow_type` is `None` on every discrete GPU, so a dGPU
        // never even evaluates this — it falls straight through to the pool exactly as
        // before). Once the synthetic device-local heap is full, the pool would keep resolving
        // GpuOnly to it and RADV would keep saying yes, right up until the kernel can't validate
        // the buffer list and the SUBMIT dies. Place the overflow on the non-device-local heap
        // instead: the same DDR on an APU, though not read as fast under every driver (see
        // `probe_uma_overflow_type`). Decided before the guard, which charges a spilled buffer the
        // memory of its own it takes.
        let spill = match (location, self.shared.uma_overflow_type) {
            (Location::GpuOnly, Some(ty)) => {
                // Leave the device-local heap a little slack rather than filling it to the last
                // byte: the driver makes its own internal allocations there (descriptor pools,
                // pipeline/shader memory, the command buffers themselves), and a heap with zero
                // room is how the "not enough memory for command submission" failure starts.
                const UMA_SPILL_MARGIN: u64 = 256 * 1024 * 1024;
                let need = requirements.size.saturating_add(UMA_SPILL_MARGIN);
                let mut dl_avail = device_local_room(&self.shared);
                // Held activation buffers and empty pool blocks may be room this buffer can use
                // rather than spill (`VulkanShared::reclaimable`), but a block is returned to the
                // device only once all of it is free, so they are given back first and the
                // decision is made on what the device then reports.
                if dl_avail < need
                    && dl_avail.saturating_add(self.shared.reclaimable()) >= need
                    && self.release_recycled() > 0
                {
                    dl_avail = device_local_room(&self.shared);
                }
                let fits_device_local = dl_avail >= need;
                (!fits_device_local && requirements.memory_type_bits & (1 << ty) != 0)
                    .then_some((ty, dl_avail))
            }
            _ => None,
        };

        // Budget guard: fail fast, with a clear error, BEFORE committing device-local memory the
        // budget can't cover (host-visible staging/readback/host-weights are exempt — the guard
        // protects VRAM only). A spilled buffer is charged its size here; a pooled one is
        // checked by `pool.allocate` under its lock, charged what it commits: nothing inside a
        // block already open, the whole block when it opens one.
        if let Some((ty, dl_avail)) = spill {
            if let Err(e) = self.check_vram_commit(pool::Commit::Own(requirements.size)) {
                unsafe { self.shared.device.destroy_buffer(buffer, None) };
                return Err(e.into());
            }
            // Both heaps are out if this fails, so report it rather than retrying on the
            // device-local heap we just established has no room (that path would recurse
            // straight back to here, and RADV would accept the allocation anyway and hand
            // the failure to the next submit as a device-lost — the exact thing this
            // spill exists to prevent).
            return match self.alloc_vram_mapped(
                buffer,
                size,
                &requirements,
                ty,
                MappedUse::Spill,
                device_address,
                // budget_check=false: the guard above already charged this GpuOnly buffer
                // its size — don't repeat it (and its memory-property driver round-trip)
                // here.
                false,
            ) {
                Ok(b) => Ok(b),
                Err(e) => {
                    // `alloc_vram_mapped` leaves the buffer to us on failure.
                    unsafe { self.shared.device.destroy_buffer(buffer, None) };
                    Err(be(format!(
                        "unified memory exhausted: {} for {label} did not fit the \
                         device-local heap ({} free) and the overflow heap rejected it \
                         too ({e})",
                        fmt_bytes(requirements.size),
                        fmt_bytes(dl_avail),
                    ))
                    .into())
                }
            };
        }

        let admit = |commit| match location {
            Location::GpuOnly => self.check_vram_commit(commit),
            _ => Ok(()),
        };
        let allocation = self
            .shared
            .pool
            .allocate(
                requirements,
                location,
                dedicated,
                self.shared.has_mem_budget,
                admit,
            )
            .inspect_err(|_| {
                // Clean up the buffer we created if the guard or the allocation refuses it.
                unsafe { self.shared.device.destroy_buffer(buffer, None) };
            })?;

        // A host-visible location is one the host reads or writes through the mapping.
        // The pool asks for a coherent type there; this holds the rule whatever it picks.
        if location != Location::GpuOnly {
            if let Err(e) = check_host_mappable(label, self.shared.pool.memory_flags(&allocation)) {
                unsafe { self.shared.device.destroy_buffer(buffer, None) };
                self.shared.pool.free(allocation);
                return Err(e.into());
            }
        }

        let bound = unsafe {
            self.shared.device.bind_buffer_memory(
                buffer,
                self.shared.pool.memory(&allocation),
                allocation.offset(),
            )
        };
        if let Err(e) = bound {
            // Nothing owns the buffer or its memory yet, so release both here, as the allocation
            // failure above does for the buffer.
            unsafe { self.shared.device.destroy_buffer(buffer, None) };
            self.shared.pool.free(allocation);
            return Err(be(format!("bind_buffer_memory: {e}")).into());
        }

        // Charge the budget guard's fallback accounting (balanced by `VkBuffer::drop`).
        if location == Location::GpuOnly {
            self.shared
                .device_used
                .fetch_add(allocation.size(), Ordering::Relaxed);
        }

        // `device_address` callers added `SHADER_DEVICE_ADDRESS` to the buffer's usage above; the
        // pool carries the device-address flag on every block (see `Pool::new`), so every block it
        // hands back — pooled sub-allocation, personal or dedicated alike — carries the matching
        // memory-allocate flag and the query below is valid without any extra plumbing.
        let own_addr = device_address.then(|| unsafe {
            self.shared
                .device
                .get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buffer))
        });

        // Read once here: a mapping on a type [`host_mappable`] rejects is not handed out.
        let mapped = host_mappable(self.shared.pool.memory_flags(&allocation))
            .then(|| self.shared.pool.mapped_ptr(&allocation))
            .flatten();

        Ok(VkBuffer {
            shared: Arc::clone(&self.shared),
            buffer,
            backing: Backing::Pooled(ManuallyDrop::new(allocation), mapped),
            size,
            mem_size: requirements.size,
            location,
            sub_offset: 0,
            own_addr,
            act_bytes: 0,
        })
    }

    /// Fill a buffer with the repeated byte `byte` (0x00 = zero-init, 0xFF = poison). Host-visible
    /// buffers are memset through the mapped pointer (no submit); device-local buffers use
    /// `vkCmdFillBuffer` via a one-shot submit. Every OTHER `VkBuffer` owns a distinct `vk::Buffer`
    /// handle addressing its region from offset 0 (plain `WeightArena` buffers included), so filling
    /// `[0, size)` of the handle is correct; a resident-BDA sub-tensor (`Backing::BdaSub`) instead
    /// shares its block's ONE big handle, so the fill must start at `buf.sub_offset` or it would
    /// clobber whatever tensor happens to sit at the block's byte 0.
    fn fill_buf(&self, buf: &VkBuffer, byte: u8) -> Result<()> {
        // Like `upload`: the fill replaces what a dispatch last rounded into the buffer.
        self.shared.precision.forget(buf.precision_key());
        if let Some(ptr) = buf.mapped_ptr() {
            unsafe { std::ptr::write_bytes(ptr, byte, buf.size) };
        } else {
            let word = u32::from_ne_bytes([byte; 4]);
            let size = fill_span(buf.size); // round UP to a 4-byte multiple: cover the whole extent
            if size > 0 {
                let vkbuf = buf.buffer;
                let off = buf.sub_offset as u64;
                let shared = Arc::clone(&self.shared);
                self.one_shot(move |cmd| unsafe {
                    shared.device.cmd_fill_buffer(cmd, vkbuf, off, size, word);
                })?;
            }
        }
        Ok(())
    }

    /// Allocate `sizes.len()` buffers and zero-init them with (at most) ONE submit — the batched
    /// twin of [`Backend::alloc`], same calloc contract. `alloc`'s per-buffer `fill_buf` costs a
    /// one-shot submit + `queue_wait_idle` per device-local buffer; a graph execute's scratch set
    /// (~70 Internal tensors) paid ~2.5ms of pure submit overhead per call on a 7900 XTX. Here
    /// host-visible buffers are memset through their mapped pointer and every device-local fill is
    /// recorded into a single one-shot command buffer.
    pub(crate) fn alloc_zeroed_batch(
        &self,
        sizes: &[usize],
        usage: BufferUsage,
    ) -> Result<Vec<Box<dyn Buffer>>> {
        // A poisoned backend allocates nothing (see `gpu_wait`).
        self.shared.live()?;
        let bufs: Vec<VkBuffer> = sizes
            .iter()
            .map(|&b| self.make_alloc(b, usage))
            .collect::<Result<_>>()?;
        let mut dev: Vec<(vk::Buffer, u64, u64)> = Vec::new();
        for buf in &bufs {
            if let Some(ptr) = buf.mapped_ptr() {
                unsafe { std::ptr::write_bytes(ptr, 0u8, buf.size) };
            } else {
                let size = fill_span(buf.size); // round UP to a 4-byte multiple: cover the whole extent
                if size > 0 {
                    dev.push((buf.buffer, buf.sub_offset as u64, size));
                }
            }
        }
        if !dev.is_empty() {
            let shared = Arc::clone(&self.shared);
            self.one_shot(move |cmd| unsafe {
                for (b, off, size) in dev {
                    shared.device.cmd_fill_buffer(cmd, b, off, size, 0);
                }
            })?;
        }
        Ok(bufs
            .into_iter()
            .map(|b| Box::new(b) as Box<dyn Buffer>)
            .collect())
    }

    /// The shared body of `alloc`/`alloc_uninit`: pick the memory location + tick the weight-load
    /// progress bar. Zero/poison filling is applied by the callers.
    fn make_alloc(&self, bytes: usize, usage: BufferUsage) -> Result<VkBuffer> {
        // Weights are addressed exclusively by 64-bit device address: every `BufferUsage::Weights`
        // alloc sub-allocates from the BDA arena (`bda_weight_alloc`), the ONE weight path. Every
        // other `BufferUsage` takes the pool path in `make_buf` below.
        if matches!(usage, BufferUsage::Activations | BufferUsage::KvCache) {
            check_bindable_size(bytes)?;
        }
        if usage == BufferUsage::Weights {
            let buf = self.bda_weight_alloc(bytes)?;
            if let Some(pb) = self.shared.weight_pb.lock().unwrap().as_ref() {
                pb.inc(bytes as u64);
            }
            return Ok(buf);
        }
        // KV cache: slice 0 of the u64/BDA migration (issue #74) — allocation-only enablement, NO
        // kernel reads this address yet (every attention/store/dequant dispatch still binds these
        // buffers exactly as before `vkb`). Unlike `Weights`, this is deliberately NOT an arena
        // sub-allocation: each `kbufs[l]`/`vbufs[l]` (and its fork/checkpoint/MTP-draft twins)
        // stays its OWN buffer object via the ordinary `make_buf_ex` path — the per-layer/per-side
        // structure is unchanged, it just gains `SHADER_DEVICE_ADDRESS` usage + an `own_addr`.
        // Smallest blast radius: only KV buffers get an address, not every `Activations`
        // scratch/partial/logits allocation in the engine.
        //
        // Every KV buffer also gets its own DEDICATED `VkDeviceMemory`, whatever its size. A pooled
        // one could open a whole pool block that neither the context fit nor the VRAM
        // guard prices; dedicated, the device commits what `Backend::kv_alloc_cost` prices, as far
        // as it was measured. KV buffers are allocated at a slot's cold init, at a fork and at its
        // first recurrent-state snapshot, never per token, so the `vkAllocateMemory` each costs
        // stays off the decode path. Each one counts against `maxMemoryAllocationCount`, checked
        // here first. Best-effort near the limit: the check and the allocation are not atomic
        // (another thread may allocate between them), and only KV allocations are admitted this
        // way — any other class past the limit still fails inside the driver.
        if usage == BufferUsage::KvCache {
            let admit = || {
                admit_memory_allocation(
                    self.device_memory_allocations(),
                    self.shared.max_memory_allocations,
                )
            };
            // The held activation buffers and the empty blocks the pool keeps are allocations
            // too: give them back, trim the empty blocks, and count again.
            match admit() {
                Err(_) if self.shared.release_recycled_unsettled() > 0 => admit()?,
                admitted => admitted?,
            }
            // Overflow (issue: KV-in-system-RAM), VRAM-FIRST: keep this KV buffer resident
            // in device-local VRAM while it leaves the session's spill reserve free (what the run
            // allocates after its cache: activations, the driver's pipelines); else place it in
            // host RAM, read by attention over PCIe via its device address (the read seam is 100%
            // BDA — see `alloc_kv_host`). This bounds PCIe cost to the overflow tail instead of
            // paying it on the whole cache; whole-host (slice-1 behavior) is now just the case
            // where nothing fits. On by default (`kv.overflow = true`); when disabled, KV stays in
            // device-local VRAM without spilling.
            if self.spill_armed() {
                // The placement reads the guard's own budget (`kv_stays_in_vram`), so a `true` here
                // with any reserve means the VRAM alloc's own guard will pass. Guard against the
                // rounding slop between the requested `bytes` and the allocation's aligned size at
                // the exact budget edge by treating a VRAM alloc failure as "spill it" rather than
                // propagating — the whole point of overflow mode is to degrade to host, never to
                // hard-error.
                //
                // `INFR_KV_OVERFLOW_VRAM_MB` (diagnostic) additionally caps CUMULATIVE KV-in-VRAM
                // bytes: it forces a partial (or, at 0, whole-host) spill on a model that would
                // otherwise fit entirely, so the mix path is exercisable on small models and the
                // whole-host case is reproducible apples-to-apples for benchmarking. It gates ONLY
                // this KV placement — never the real guard
                // (`kv_stays_in_vram`/`check_vram_budget`), which keeps protecting weights +
                // activations against true VRAM.
                if self.kv_stays_in_vram(bytes as u64) {
                    if let Ok(buf) =
                        self.make_buf_ex(bytes, Location::GpuOnly, "kv-cache", true, true)
                    {
                        self.shared.kv_spill.record_vram(bytes as u64);
                        return Ok(buf);
                    }
                }
                let buf = self.alloc_kv_host(bytes)?;
                self.shared.kv_spill.record_host(bytes as u64);
                return Ok(buf);
            }
            return self.make_buf_ex(bytes, Location::GpuOnly, "kv-cache", true, true);
        }
        let (location, label) = match usage {
            BufferUsage::Weights => unreachable!("Weights routed to bda_weight_alloc above"),
            BufferUsage::KvCache => unreachable!("KvCache routed to make_buf_ex above"),
            BufferUsage::Activations => (Location::GpuOnly, "activations"),
            BufferUsage::Staging => (Location::CpuToGpu, "staging"),
            BufferUsage::Readback => (Location::GpuToCpu, "readback"),
            // GpuToCpu = HOST_VISIBLE|HOST_CACHED system RAM — the point of the class is NOT
            // living in VRAM.
            BufferUsage::HostWeights => (Location::GpuToCpu, "host-weights"),
        };
        // A forward's transient buffers come back from the cache of the last one's, when it has
        // one of this size (`recycle.rs`).
        let recycled = if usage == BufferUsage::Activations {
            self.recycled_activations(bytes)
        } else {
            None
        };
        let mut buf = match recycled {
            Some(buf) => buf,
            None if usage == BufferUsage::Activations => {
                self.make_buf_for(bytes, location, label, pool::PoolUse::Activations, false)?
            }
            None => self.make_buf(bytes, location, label)?,
        };
        // Advance the weight-load progress bar for host-weights too (the single funnel every
        // weight upload passes through, so no loader can forget to account for a tensor).
        if matches!(usage, BufferUsage::HostWeights) {
            if let Some(pb) = self.shared.weight_pb.lock().unwrap().as_ref() {
                pb.inc(bytes as u64);
            }
        }
        // Charge the live-activation tally and raise the high-water mark (see
        // `VulkanShared::act_live`). The logical `bytes`, not the allocation's aligned size: this
        // measures what the seam's reserve is trying to predict, which is asked for in logical
        // bytes. Released by `VkBuffer::drop` through the `act_bytes` set here.
        if usage == BufferUsage::Activations {
            buf.act_bytes = bytes as u64;
            let live = self
                .shared
                .act_live
                .fetch_add(bytes as u64, Ordering::Relaxed)
                + bytes as u64;
            self.shared.act_peak.fetch_max(live, Ordering::Relaxed);
        }
        Ok(buf)
    }

    /// Copy `src` into device-local `dst_buf` through the REUSED staging ring (see [`StagingRing`])
    /// — the weight-load path on a device without ReBAR.
    ///
    /// The tensor is chunked across fixed-size slots. For each chunk we wait only on the fence of
    /// the slot we are about to REUSE (not on the queue as a whole), memcpy into it, and submit its
    /// copy. With `RING_SLOTS` slots in flight the host's memcpy for chunk N+1 overlaps the DMA of
    /// chunk N, instead of the old `queue_wait_idle`-after-every-tensor lockstep.
    ///
    /// Uploads are not awaited here. Each copy ends with a barrier to later compute and copies on
    /// the queue; a recorder waits for the copies still in flight before it records
    /// ([`VulkanShared::settle_staging_ring`]), and [`WeightProgress::drop`] drains the ring.
    ///
    /// `dst_base` is added to every chunk's destination offset — `0` for an ordinary weight buffer
    /// (the tensor owns `dst_buf` outright, so its region starts at byte 0), or a resident-BDA
    /// sub-tensor's `sub_offset` when `dst_buf` is actually a whole arena BLOCK shared with other
    /// tensors (see [`Backing::BdaSub`]) — without it every such tensor would land at the block's
    /// byte 0 and overwrite whatever the previous tensor wrote there.
    fn upload_staged_ring(&self, dst_buf: vk::Buffer, dst_base: u64, src: &[u8]) -> Result<()> {
        let device = &self.shared.device;
        let mut guard = self.shared.staging_ring.lock().unwrap();
        if guard.is_none() {
            *guard = Some(self.make_staging_ring()?);
        }
        let ring = guard.as_mut().expect("just built");

        let mut off = 0usize;
        while off < src.len() {
            let n = (src.len() - off).min(RING_SLOT_BYTES);
            let i = ring.next;
            ring.next = (ring.next + 1) % RING_SLOTS;

            // Reuse of a slot is the ONLY place we block: wait for its previous copy to land.
            if ring.busy[i] {
                self.shared.wait_fences(&[ring.fences[i]], &|| {
                    "a weight-upload staging copy".to_string()
                })?;
                ring.busy[i] = false;
            }
            unsafe { device.reset_fences(&[ring.fences[i]]) }
                .map_err(|e| be(format!("staging ring reset_fences: {e}")))?;

            let ptr = ring.bufs[i]
                .mapped_ptr()
                .ok_or_else(|| be("staging ring slot is not mapped"))?;
            copy_to_mapped(&src[off..off + n], ptr);

            let cmd = ring.cmds[i];
            unsafe {
                device
                    .reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())
                    .map_err(|e| be(format!("staging ring reset_command_buffer: {e}")))?;
                device
                    .begin_command_buffer(
                        cmd,
                        &vk::CommandBufferBeginInfo::default()
                            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                    )
                    .map_err(|e| be(format!("staging ring begin_command_buffer: {e}")))?;
                device.cmd_copy_buffer(
                    cmd,
                    ring.bufs[i].buffer,
                    dst_buf,
                    &[vk::BufferCopy {
                        src_offset: 0,
                        dst_offset: dst_base + off as u64,
                        size: n as u64,
                    }],
                );
                // Make the copy visible to every later compute read and copy on the queue: a
                // recorder opens with no barrier of its own, and its first dispatch may read
                // this weight.
                let mb = vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                    .dst_access_mask(
                        vk::AccessFlags::SHADER_READ
                            | vk::AccessFlags::SHADER_WRITE
                            | vk::AccessFlags::TRANSFER_READ
                            | vk::AccessFlags::TRANSFER_WRITE,
                    );
                device.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER,
                    vk::DependencyFlags::empty(),
                    &[mb],
                    &[],
                    &[],
                );
                device
                    .end_command_buffer(cmd)
                    .map_err(|e| be(format!("staging ring end_command_buffer: {e}")))?;

                let cmds = [cmd];
                let submit = vk::SubmitInfo::default().command_buffers(&cmds);
                self.shared.live()?;
                device
                    .queue_submit(self.shared.queue, &[submit], ring.fences[i])
                    .map_err(|e| self.shared.submit_failed(e, "a staging-ring copy"))?;
            }
            ring.busy[i] = true;
            off += n;
        }
        Ok(())
    }

    /// Allocate the staging ring's slots, command buffers and fences — ONCE per load.
    fn make_staging_ring(&self) -> Result<StagingRing> {
        match self.weight_ring_placement() {
            RingPlacement::Bar => self.staging_ring_with(|| {
                self.make_buf(RING_SLOT_BYTES, Location::CpuToGpu, "upload_staging")
            }),
            RingPlacement::System => {
                let ty = self.system_ring_memory_type().ok_or_else(|| {
                    be(
                        "memory.staging_ring = system: this device has no host-visible, \
                        host-coherent memory type outside device-local memory for a storage \
                        buffer; set memory.staging_ring to bar or auto"
                            .to_string(),
                    )
                })?;
                let counted = self.shared.caps.unified_memory;
                self.staging_ring_with(|| self.alloc_host_mapped(RING_SLOT_BYTES, ty, counted))
            }
        }
    }

    /// A dedicated, persistently mapped, device-addressed buffer of `bytes` in memory type `ty`,
    /// through [`Self::alloc_vram_mapped`]. It is uncounted by the VRAM guard unless `counted`
    /// (a unified-memory device, where every heap is the guard's): then it is charged to
    /// `device_used` and admitted by the guard like any other allocation. The location is
    /// `CpuToGpu`, host memory the CPU fills. The system-placed staging ring and the placement
    /// probe (`uma_probe.rs`) share it.
    fn alloc_host_mapped(&self, bytes: usize, ty: u32, counted: bool) -> Result<VkBuffer> {
        let ci = vk::BufferCreateInfo::default()
            .size(bytes as u64)
            .usage(BUFFER_USAGE | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let buffer = unsafe { self.shared.device.create_buffer(&ci, None) }
            .map_err(|e| be(format!("create_buffer: {e}")))?;
        let req = unsafe { self.shared.device.get_buffer_memory_requirements(buffer) };
        let made = if req.memory_type_bits & (1 << ty) == 0 {
            Err(be(format!("type {ty} does not accept a storage buffer")))
        } else {
            let usage = if counted {
                MappedUse::Device
            } else {
                MappedUse::HostStaging
            };
            self.alloc_vram_mapped(buffer, bytes, &req, ty, usage, true, counted)
        };
        made.inspect_err(|_| unsafe { self.shared.device.destroy_buffer(buffer, None) })
            .map(|mut buf| {
                buf.location = Location::CpuToGpu;
                buf
            })
    }

    /// [`Self::make_staging_ring`] with each slot's buffer made by `slot`, so the placement probe
    /// (`uma_probe.rs`) can put the slots in a memory type of its choosing.
    fn staging_ring_with(&self, mut slot: impl FnMut() -> Result<VkBuffer>) -> Result<StagingRing> {
        let device = &self.shared.device;
        let pool = *self.shared.cmd_pool.lock().unwrap();
        let cmds = unsafe {
            device.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(RING_SLOTS as u32),
            )
        }
        .map_err(|e| be(format!("staging ring allocate_command_buffers: {e}")))?;

        struct RingCleanup<'a> {
            shared: &'a VulkanShared,
            cmds: Vec<vk::CommandBuffer>,
            fences: Vec<vk::Fence>,
        }
        impl Drop for RingCleanup<'_> {
            fn drop(&mut self) {
                let device = &self.shared.device;
                unsafe {
                    for f in self.fences.drain(..) {
                        device.destroy_fence(f, None);
                    }
                    if !self.cmds.is_empty() {
                        let pool = *self
                            .shared
                            .cmd_pool
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                        device.free_command_buffers(pool, &self.cmds);
                    }
                }
            }
        }
        let mut guard = RingCleanup {
            shared: &self.shared,
            cmds,
            fences: Vec::with_capacity(RING_SLOTS),
        };
        let mut bufs = Vec::with_capacity(RING_SLOTS);
        for _ in 0..RING_SLOTS {
            bufs.push(slot()?);
            guard.fences.push(
                unsafe { device.create_fence(&vk::FenceCreateInfo::default(), None) }
                    .map_err(|e| be(format!("staging ring create_fence: {e}")))?,
            );
        }
        let cmds = std::mem::take(&mut guard.cmds);
        let fences = std::mem::take(&mut guard.fences);
        Ok(StagingRing {
            bufs,
            cmds,
            fences,
            busy: vec![false; RING_SLOTS],
            next: 0,
        })
    }

    /// Record a single command into a one-shot command buffer, submit it to the compute queue,
    /// and block until it and everything submitted before it have completed (its leading global
    /// barrier, then a bounded wait on its own fence).
    ///
    /// The closure receives the command buffer handle to record into. Not serialised against
    /// other users of the pool — see `VulkanShared::cmd_pool`.
    fn one_shot(&self, f: impl FnOnce(vk::CommandBuffer)) -> Result<()> {
        self.shared.live()?;
        let device = &self.shared.device;
        let pool = *self.shared.cmd_pool.lock().unwrap();

        let cmd = unsafe {
            device.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1),
            )
        }
        .map_err(|e| be(format!("allocate_command_buffers: {e}")))?[0];

        struct CmdGuard<'a> {
            shared: &'a VulkanShared,
            cmd: vk::CommandBuffer,
            armed: bool,
        }
        impl Drop for CmdGuard<'_> {
            fn drop(&mut self) {
                if !self.armed {
                    return;
                }
                let pool = *self
                    .shared
                    .cmd_pool
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                unsafe { self.shared.device.free_command_buffers(pool, &[self.cmd]) };
            }
        }
        let mut guard = CmdGuard {
            shared: &self.shared,
            cmd,
            armed: true,
        };

        unsafe {
            device.begin_command_buffer(
                cmd,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )
        }
        .map_err(|e| be(format!("begin_command_buffer: {e}")))?;

        // A global barrier first, over everything submitted before: the wait below is on THIS
        // submit's fence, not the queue's idle, so this is what still makes its completion imply
        // all earlier compute and transfer work's (the ordering `vkQueueWaitIdle` used to give).
        let mb = vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::TRANSFER_WRITE)
            .dst_access_mask(
                vk::AccessFlags::SHADER_READ
                    | vk::AccessFlags::SHADER_WRITE
                    | vk::AccessFlags::TRANSFER_READ
                    | vk::AccessFlags::TRANSFER_WRITE,
            );
        let stages = vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER;
        unsafe {
            device.cmd_pipeline_barrier(
                cmd,
                stages,
                stages,
                vk::DependencyFlags::empty(),
                &[mb],
                &[],
                &[],
            );
        }

        f(cmd);

        // `download` reads its staging copy on the host once this returns.
        unsafe { end_for_host(device, cmd) }.map_err(|e| be(format!("end_command_buffer: {e}")))?;

        let cmds = [cmd];
        // The wait fence rides on this submit. A submit that failed with an ordinary error queued
        // nothing and the buffer is freed; a failure that poisons the backend leaves it to the GPU
        // that may still be executing it: leaked, not freed.
        let waited = self
            .shared
            .submit_wait(&[vk::SubmitInfo::default().command_buffers(&cmds)], &|| {
                "a one-shot command buffer (copy, fill or probe)".to_string()
            });
        if waited.is_err() && self.shared.poisoned() {
            guard.armed = false;
            return waited;
        }
        drop(guard);
        waited
    }

    /// Device-side copy of byte ranges `(src_off, dst_off, bytes)` from `src` into `dst`, in one
    /// `vkCmdCopyBuffer` — no host bounce. Every range is bounds-checked against both buffers;
    /// empty ranges are dropped (Vulkan rejects a zero-size region).
    fn copy_ranges(
        &self,
        src: &dyn Buffer,
        dst: &dyn Buffer,
        ranges: &[(usize, usize, usize)],
    ) -> Result<()> {
        let (s, d) = (as_vk_buf(src)?, as_vk_buf(dst)?);
        // Like `upload`: the copied bytes replace what a dispatch last rounded into `dst`.
        self.shared.precision.forget(d.precision_key());
        // BOTH sides, unlike `upload`/`download` which each have only one device buffer to police.
        // An oversize range here is a `vkCmdCopyBuffer` region that runs off the end of the source
        // and/or the destination — a VUID violation the driver is free to turn into a GPU fault or a
        // silent clobber of whatever sub-tensor happens to sit next in the arena block.
        for &(src_off, dst_off, bytes) in ranges {
            check_extent(
                "copy_buffer",
                "out of",
                src_off.saturating_add(bytes),
                s.size,
            )?;
            check_extent("copy_buffer", "into", dst_off.saturating_add(bytes), d.size)?;
        }
        // `sub_offset` — 0 for every ordinary buffer (all of today's callers pass KV/state
        // Activations buffers, whose handle IS the tensor), but a resident-BDA sub-tensor shares
        // its block's `vk::Buffer` and lives at its offset within it (see `Backing::BdaSub`), so
        // fold each side's `sub_offset` in the same way `upload`/`download`/`fill_buf` do.
        let regions: Vec<vk::BufferCopy> = ranges
            .iter()
            .filter(|&&(_, _, bytes)| bytes > 0)
            .map(|&(src_off, dst_off, bytes)| vk::BufferCopy {
                src_offset: (s.sub_offset + src_off) as u64,
                dst_offset: (d.sub_offset + dst_off) as u64,
                size: bytes as u64,
            })
            .collect();
        if regions.is_empty() {
            return Ok(());
        }
        let (sb, db) = (s.buffer, d.buffer);
        // one_shot's leading barrier and its wait order this copy against prior and later work.
        self.one_shot(move |cmd| unsafe {
            self.shared.device.cmd_copy_buffer(cmd, sb, db, &regions);
        })
    }
}

// ── Backend impl ──────────────────────────────────────────────────────────────

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl Backend for VulkanBackend {
    fn name(&self) -> &str {
        "vulkan"
    }

    fn capabilities(&self) -> Capabilities {
        self.shared.caps.clone()
    }

    /// `moe.int8_experts`, the tuning switch the batched and paged expert GEMMs read; the seam's
    /// prefill chunk cap asks for it because it only sees `Capabilities`.
    fn moe_experts_int8(&self) -> Option<bool> {
        Some(self.tuning().moe_int8_experts)
    }

    /// `VK_EXT_memory_budget` present: the free figure the guard reads is live, so the delta the
    /// safe-point MoE promotion policy measures is meaningful (plan 14 Q).
    fn live_budget(&self) -> bool {
        self.shared.has_mem_budget
    }

    fn moe_paged_layers(&self) -> Vec<infr_core::backend::PagedMoeLayer> {
        self.paged_moe_layers()
    }

    /// [`VulkanBackend::promote_moe_layer`], after which the layer leaves the live paged set the
    /// policy reads (plan 14 Q) — including when the pager no longer holds it, so a stale entry
    /// cannot be asked for on every safe point.
    fn promote_paged_moe_layer(&self, layer: usize, buf_ids: &[usize]) -> Result<()> {
        VulkanBackend::promote_moe_layer(self, buf_ids)?;
        let mut table = self.moe_paged_layers.lock().unwrap();
        if let Some(entry) = table.get_mut(layer) {
            if entry.0 == buf_ids {
                *entry = (Vec::new(), 0);
            }
        }
        Ok(())
    }

    fn kv_alloc_cost(&self) -> KvAllocCost {
        self.shared.kv_alloc_cost().0
    }

    /// The coopmat prefill kernels read KV in `NONFA_KV_TILE`-row tiles and the flash kernels in
    /// `FLASH_KV_TILE` ones, and their read-fit gate admits a kernel only when the padded read
    /// width fits the cache's row capacity. A cache sized for a context that is not already a
    /// multiple of the largest tile therefore refuses both for the last tile's worth of rows —
    /// which is exactly the short-suffix-prefill-at-depth shape (a 32000-token context pads to
    /// 32064 rows against a 32024-row cache, so the deep rows fell back to the split-K partial).
    /// Rounding the capacity up to the largest tile costs under one tile of rows per layer and,
    /// for a context that reaches `attn_flash.min_kv_deep` keys (the depth the short-suffix flash
    /// prefill starts at), makes every prefill that fits the context read-fit, as Metal's caches
    /// already are (`infr_metal::policy::KV_ROW_ALIGN`).
    ///
    /// The padding is for those deep contexts only. A shallower cache keeps the rows the session
    /// asked for: padding it would move the prefill chunk that ends within a tile of the context's
    /// end off the split-K partial (f32 scores and probabilities) onto the coopmat tier (f32
    /// scores, f16 probabilities) for no speed that matters, and would round a short
    /// sliding-window ring up to the context.
    fn kv_row_align(&self) -> KvRowAlign {
        KvRowAlign::from_ctx(
            crate::recorder::NONFA_KV_TILE,
            self.tuning().flash_min_kv_deep,
        )
    }

    fn weight_progress(
        &self,
        total_bytes: Option<u64>,
    ) -> Box<dyn infr_core::backend::ProgressScope> {
        Box::new(self.weight_progress_scope(total_bytes))
    }

    fn alloc(&self, bytes: usize, usage: BufferUsage) -> Result<Box<dyn Buffer>> {
        // A poisoned backend allocates nothing (see `gpu_wait`).
        self.shared.live()?;
        // calloc contract: zero-init so recycled/uninitialized VRAM can't leak into a read-before-write.
        let buf = self.make_alloc(bytes, usage)?;
        self.fill_buf(&buf, 0x00)?;
        Ok(Box::new(buf))
    }

    fn alloc_uninit(&self, bytes: usize, usage: BufferUsage) -> Result<Box<dyn Buffer>> {
        // A poisoned backend allocates nothing (see `gpu_wait`).
        self.shared.live()?;
        // Opt-out: skip the zero-fill (caller guarantees the full extent is written before any read).
        // Debug builds poison with 0xFF (= NaN as f32) so a misuse surfaces loudly in tests;
        // `debug.poison_uninit` (`INFR_POISON_UNINIT=1`) forces the poison in release too — for
        // hunting layout-sensitive read-before-write bugs whose output shifts with unrelated code
        // changes.
        //
        // KEEP (reviewed 2026-08-01; that report was folded into docs/backlog.md and deleted, so
        // the reasoning lives here rather than behind a citation). One read site —
        // the line below — and a YAGNI sweep flagged it as scaffolding. It stays: it costs one
        // branch on an allocation path that runs at load, nothing at all when unset, and it is the
        // only way to reproduce a read-before-write bug in a RELEASE build, where the debug poison
        // is compiled out and the symptom moves with unrelated code. YAGNI is about unused
        // abstraction; this is used, just rarely. Do not delete it for being one line.
        let buf = self.make_alloc(bytes, usage)?;
        #[cfg(debug_assertions)]
        self.fill_buf(&buf, 0xFF)?;
        #[cfg(not(debug_assertions))]
        if self.cfg.debug.poison_uninit {
            self.fill_buf(&buf, 0xFF)?;
        }
        Ok(Box::new(buf))
    }

    /// Copy `src` (host slice) into `dst` (device buffer).
    ///
    /// If `dst` is host-visible (`CpuToGpu`), writes directly through the
    /// Device-side prefix copy (`vkCmdCopyBuffer` region `[0, bytes)`) — no host bounce.
    fn copy_buffer(&self, src: &dyn Buffer, dst: &dyn Buffer, bytes: usize) -> Result<()> {
        // A poisoned backend touches no device memory (see `gpu_wait`).
        self.shared.live()?;
        self.copy_ranges(src, dst, &[(0, 0, bytes)])
    }

    /// The Q8_0 KV cache is PLANAR here (`store_q8.comp`): element `i`'s int8 code at byte `i`, its
    /// block's f16 scale at byte `cap + (i / 32) * 2`. A prefix is therefore two ranges — the
    /// codes and the scales — copied in one submit. Every other KV format is in element (or GGUF
    /// block) order, where the default byte prefix is right.
    fn copy_kv_prefix(
        &self,
        src: &dyn Buffer,
        dst: &dyn Buffer,
        dtype: infr_core::DType,
        elems: usize,
        cap: usize,
    ) -> Result<()> {
        if dtype != infr_core::DType::Q8_0 {
            return self.copy_buffer(src, dst, infr_core::budget::kv_fmt_bytes(dtype, elems));
        }
        // Past `cap` the codes would land on the scales, and the two regions would overlap.
        check_extent("copy_kv_prefix", "past the codes of", elems, cap)?;
        let scales = elems.div_ceil(32) * 2;
        self.copy_ranges(src, dst, &[(0, 0, elems), (cap, cap, scales)])
    }

    /// persistent mapped pointer.  Otherwise, creates a temporary staging buffer,
    /// writes there, then submits a `cmd_copy_buffer` to the compute queue.
    fn upload(&self, dst: &dyn Buffer, src: &[u8]) -> Result<()> {
        // Poisoned: the GPU may still be using that memory (see `gpu_wait`).
        self.shared.live()?;
        let vk_dst = as_vk_buf(dst)?;
        // Same guard as `download`/`copy_buffer`, same wording — this one is the original, the
        // helper just stops the three from drifting apart again.
        check_extent("upload", "into", src.len(), vk_dst.size)?;
        // Vulkan rejects a 0-byte `vkCmdCopyBuffer` region (`VUID-VkBufferCopy-size-01988`).
        if src.is_empty() {
            return Ok(());
        }
        // The host's bytes replace whatever a dispatch last rounded into this buffer.
        self.shared.precision.forget(vk_dst.precision_key());

        // ── Direct write: any PERSISTENTLY MAPPED destination ─────────────────────────────────
        // Host-visible staging/readback buffers, AND a UMA overflow-spill buffer (`Backing::Vram`):
        // the host writes straight through the mapped pointer. One pass over the bytes, no staging
        // buffer, no `vkCmdCopyBuffer`, no queue stall. The memory is HOST_COHERENT (`mapped_ptr`
        // hands out no other mapping) so no explicit flush is needed, and the host writes are
        // made visible to the device by the implicit host-write domain operation that
        // `vkQueueSubmit` performs.
        if let Some(ptr) = vk_dst.mapped_ptr() {
            copy_to_mapped(src, ptr);
            return Ok(());
        }

        // ── Staged write: device-local destination with no host mapping ───────────────────────
        // During a weight load this goes through the REUSED, pipelined staging ring; anywhere else
        // (and for a tensor larger than the ring's slot on a non-load path) it is a single
        // synchronous copy.
        if self.shared.weight_pb.lock().unwrap().is_some() {
            return self.upload_staged_ring(vk_dst.buffer, vk_dst.sub_offset as u64, src);
        }

        let staging = self.make_buf(src.len(), Location::CpuToGpu, "upload_staging")?;
        let stg_ptr = staging
            .mapped_ptr()
            .ok_or_else(|| be("staging buffer is not mapped"))?;
        unsafe { std::ptr::copy_nonoverlapping(src.as_ptr(), stg_ptr, src.len()) };

        let stg_buf = staging.buffer;
        let dst_buf = vk_dst.buffer;
        // `dst.sub_offset` — 0 for every ordinary buffer; a resident-BDA sub-tensor's offset within
        // its block's shared `vk::Buffer` otherwise (see `Backing::BdaSub`).
        let dst_off = vk_dst.sub_offset as u64;
        let size = src.len() as u64;
        // Clone the Arc so the closure is independent of `self`.
        let shared = Arc::clone(&self.shared);
        self.one_shot(move |cmd| {
            let region = vk::BufferCopy {
                src_offset: 0,
                dst_offset: dst_off,
                size,
            };
            unsafe {
                shared
                    .device
                    .cmd_copy_buffer(cmd, stg_buf, dst_buf, &[region])
            };
        })?;
        // `staging` is dropped here → frees vk::Buffer + pool allocation.
        Ok(())
    }

    /// Copy `src` (device buffer) into `dst` (host slice).
    ///
    /// If `src` is host-visible (persistently mapped — `Readback`/`GpuToCpu` OR `Staging`/CpuToGpu),
    /// reads STRAIGHT from the mapped pointer: zero submit/sync. Only a truly device-local
    /// (`GpuOnly`, unmapped) source copies via a temporary readback staging buffer + submit + wait.
    ///
    /// Covering CpuToGpu here matters on the hot decode loop: the record-once replay binds the
    /// device sampler's id output to a `Staging` buffer (`dec_ids_buf`, dual-purposed as the next
    /// iteration's on-device embed-gather input), and the per-token fallback / E2B path reads that
    /// id back every step. The old `GpuToCpu`-only check bounced it through a staging alloc +
    /// one_shot copy + `queue_wait_idle` PER TOKEN — the exact per-token full-sync cost `read_pos0`
    /// already dodges for `positions`. The mapped read carries the same contract the `GpuToCpu`
    /// path always had: the caller must have completed the GPU work that wrote `src` (every decode
    /// site does — `execute`/`replay` end in a wait on their last submit's fence). That command
    /// buffer ends with the host-read dependency (`end_for_host`), and the memory is
    /// HOST_COHERENT, so the write is visible with no explicit invalidate.
    fn download(&self, src: &dyn Buffer, dst: &mut [u8]) -> Result<()> {
        // Poisoned: the memory may be what dropped work never wrote (see `gpu_wait`).
        self.shared.live()?;
        let vk_src = as_vk_buf(src)?;
        // The mirror of `upload`'s guard, and it is the one with TEETH: the mapped fast path below
        // is a raw `copy_nonoverlapping` of `dst.len()` bytes out of the mapping, so an oversize
        // `dst` is an out-of-bounds READ — undefined behaviour that hands the caller whatever
        // happens to follow the buffer (another tensor, another allocation) instead of failing.
        // The staging path's failure is tamer but still wrong: a `vkCmdCopyBuffer` whose `size`
        // overruns the source.
        check_extent("download", "out of", dst.len(), vk_src.size)?;
        // Vulkan rejects a 0-byte `vkCmdCopyBuffer` region (`VUID-VkBufferCopy-size-01988`).
        if dst.is_empty() {
            return Ok(());
        }

        if let Some(ptr) = vk_src.mapped_ptr() {
            // Host-visible (Readback or Staging): direct read from the persistently-mapped pointer.
            unsafe { std::ptr::copy_nonoverlapping(ptr as *const u8, dst.as_mut_ptr(), dst.len()) };
        } else {
            // Readback path: device-local → staging → host.
            let staging = self.make_buf(dst.len(), Location::GpuToCpu, "download_staging")?;

            let src_buf = vk_src.buffer;
            let stg_buf = staging.buffer;
            // `src.sub_offset` — see `upload`'s `dst_off`; a resident-BDA sub-tensor reads from its
            // offset within the block's shared `vk::Buffer`, not from byte 0.
            let src_off = vk_src.sub_offset as u64;
            let size = dst.len() as u64;
            let shared = Arc::clone(&self.shared);
            self.one_shot(move |cmd| {
                let region = vk::BufferCopy {
                    src_offset: src_off,
                    dst_offset: 0,
                    size,
                };
                unsafe {
                    shared
                        .device
                        .cmd_copy_buffer(cmd, src_buf, stg_buf, &[region])
                };
            })?;

            // GPU→staging transfer is complete and available to the host (`one_shot` ends with
            // `end_for_host` and waited for it).
            let ptr = staging
                .mapped_ptr()
                .ok_or_else(|| be("readback staging is not mapped"))?
                as *const u8;
            unsafe { std::ptr::copy_nonoverlapping(ptr, dst.as_mut_ptr(), dst.len()) };
            // `staging` dropped here.
        }
        Ok(())
    }

    /// VRAM-first KV-overflow placement banner (see `make_alloc`'s `KvCache` arm). One shot after the
    /// runner's KV loop: how many KV buffers stayed resident in VRAM vs spilled to system RAM, so the
    /// partial split is visible. All-resident (nothing spilled) and all-spilled (slice-1 whole-host)
    /// are both reported. Nothing printed with the flag off or when no KV was allocated.
    fn kv_overflow_report(&self) {
        if !self.spill_armed() {
            return;
        }
        let counts = self.shared.kv_spill.counts();
        if let Some(line) = spill_report_line(counts, &KV_SPILL, fmt_bytes) {
            // The spill is on by default, so a cache that stayed whole is the ordinary run: below
            // the default level, where a split cache is worth saying.
            if counts.host_bufs == 0 {
                tracing::debug!("{line}");
            } else {
                tracing::info!("{line}");
            }
        }
    }

    /// The dyn-`Backend` spelling of [`alloc_room`](Self::alloc_room) — always `Some` here, because
    /// this backend has a real allocation guard to report. What makes it worth reaching for through
    /// the trait: read AFTER the weights are resident and their upload staging is freed, it prices
    /// the arena's block tails and the driver's own memory as FACT, where every pre-load estimate
    /// of the same bytes is a model (measured on gemma-4-31B UD-Q5_K_XL: the weight footprint alone
    /// is 2.2% under what the arena commits, and 187 MiB of driver-side memory exists that no
    /// footprint has a term for).
    fn device_alloc_room(&self) -> Option<u64> {
        Some(self.alloc_room())
    }

    /// [`VramInfo::held`] as it reads now (`VulkanShared::reclaimable`): what this backend's KV
    /// placement and refused allocations give back before they give up on device memory.
    fn device_reclaimable(&self) -> Option<u64> {
        Some(self.shared.reclaimable())
    }

    /// `VulkanShared::release_recycled`: the held activation buffers and the pool's empty blocks,
    /// given back, and the driver's budget settled on the result.
    fn release_reclaimable(&self) {
        self.shared.release_recycled();
    }

    /// The reserve this backend's snapshot carries (`memory.post_kv_reserve_mib`), so the seam's
    /// post-load fit and every budget that follows the KV cache hold back the device's own value.
    fn post_kv_reserve(&self) -> Option<u64> {
        Some(self.vram().post_kv_reserve)
    }

    fn kv_spill_armed(&self) -> bool {
        self.spill_armed()
    }

    fn set_kv_spill_reserve(&self, bytes: u64) {
        self.shared.kv_spill_reserve.store(bytes, Ordering::Relaxed);
    }

    fn activation_peak(&self) -> Option<u64> {
        Some(self.shared.act_peak.load(Ordering::Relaxed))
    }

    fn compile(&self, graph: &Graph) -> Result<Box<dyn Plan>> {
        // A poisoned backend builds no pipeline (see `gpu_wait`).
        self.shared.live()?;
        adapter::compile(self, graph)
    }

    fn execute(&self, plan: &dyn Plan, bindings: &Bindings) -> Result<()> {
        if !self.cfg.prof.vram {
            return adapter::execute(self, plan, bindings);
        }
        let (done, counts) = vram_count_around(
            || self.shared.memory_counts(),
            || adapter::execute(self, plan, bindings),
        );
        done?;
        vram_sample_forward(&self.shared, counts);
        Ok(())
    }

    /// See `Backend::max_decode_chain`. A device that needs its FORWARD split into several
    /// submits (`submit_dispatch_cap` — every integrated part measured so far) cannot also afford
    /// to pack several decode steps into one: a decode graph is hundreds of dispatches, i.e.
    /// already at or past that cap on its own, so the honest bound there is a chain of ONE. A
    /// device that never splits (every discrete GPU) keeps the unbounded default, and the tuned
    /// chained-decode fast path is untouched.
    fn max_decode_chain(&self) -> usize {
        if self.decode_submit_cap() == 0 {
            usize::MAX
        } else {
            1
        }
    }

    fn execute_chain(
        &self,
        plan: &dyn Plan,
        bindings: &Bindings,
        n: usize,
    ) -> Result<Option<Vec<u32>>> {
        if !self.cfg.prof.vram {
            return adapter::execute_chain(self, plan, bindings, n);
        }
        let (ids, counts) = vram_count_around(
            || self.shared.memory_counts(),
            || adapter::execute_chain(self, plan, bindings, n),
        );
        let ids = ids?;
        // A declined chain (`None`) ran nothing; the caller's per-token `execute` samples instead.
        if ids.is_some() {
            vram_sample_forward(&self.shared, counts);
        }
        Ok(ids)
    }

    /// The same contract as every backend's (`Backend::decode_replay_ready`), and here it is
    /// exactly "the adapter will replay this plan": the adapter's static path records every op
    /// with the positions and lengths baked into the graph and patches none of them from live
    /// state, so a plan it does not replay decodes every token at the baked position. The answer
    /// is the plan's eligibility (`VkDecodePlan::eligible`) unless a pager forces the static path;
    /// the bindings play no part in it.
    fn decode_replay_ready(&self, plan: &dyn Plan, _bindings: &Bindings) -> bool {
        adapter::decode_replay_ready(self, plan)
    }

    /// Every submit goes to the one queue this backend owns, so its idle is the device's idle.
    fn sync(&self) -> Result<()> {
        self.shared
            .wait_queue_idle(&|| "the backend's outstanding work (`sync`)".to_string())
    }

    fn op_phase(&self, phase: infr_core::precision::Phase) {
        self.shared.precision.set_phase(phase);
    }

    fn moe_paged(&self) -> bool {
        self.moe_pager.lock().unwrap().is_some()
    }

    fn dense_paged(&self) -> bool {
        self.dense_pager.lock().unwrap().is_some()
    }

    fn dense_holds_every_block(&self) -> bool {
        self.dense_pager
            .lock()
            .unwrap()
            .as_ref()
            .is_some_and(crate::pager::DensePagerSession::holds_every_block)
    }

    /// Single-row DeltaNet has a strided build (`Recorder::deltanet_strided`); the adapter
    /// refuses the stride on the multi-row paths, which the runner never strides.
    fn deltanet_strided(&self) -> bool {
        true
    }

    /// DiffusionGemma perf slice 3 (docs/models/diffusion-gemma.md): one eager dispatch of
    /// `dg_eb_sample` + a synchronous wait (`Recorder::finish`) — this isn't part of a cached
    /// [`Plan`], it runs once per denoise step right after that step's forward `execute()`, on
    /// the same `logits` buffer the forward just wrote (still GPU-resident).
    fn eb_sample_reduce(
        &self,
        logits: &dyn Buffer,
        u: &dyn Buffer,
        rows: usize,
        dim: usize,
        temp_inv: f32,
        argmax_out: &dyn Buffer,
        entropy_out: &dyn Buffer,
        sampled_out: &dyn Buffer,
    ) -> Result<bool> {
        let rec = self.recorder()?;
        rec.dg_eb_sample(
            logits,
            u,
            argmax_out,
            entropy_out,
            sampled_out,
            rows,
            dim,
            temp_inv,
        );
        rec.finish()?;
        Ok(true)
    }
}

// ── VK_NV_cooperative_matrix2 property structs (ash 0.38 has no bindings for this extension) ───
// Feature struct (`Coopmat2FeaturesNv`) lives in `vkext.rs` alongside the other post-ash feature
// structs. Field order, types and `sType` values transcribed from `vulkan_core.h`. `#[repr(C)]`
// and field ORDER are the driver ABI — do not reorder. Nothing here is ever chained unless the
// device advertises the extension (see `probe_coopmat2`).

const ST_COOPMAT2_FLEXIBLE_DIMENSIONS_NV: i32 = 1_000_593_001;
const ST_COOPMAT2_PROPERTIES_NV: i32 = 1_000_593_002;

#[repr(C)]
#[derive(Clone, Copy)]
struct Coopmat2PropertiesNv {
    s_type: vk::StructureType,
    p_next: *mut std::ffi::c_void,
    workgroup_scope_max_workgroup_size: u32,
    flexible_dimensions_max_dimension: u32,
    workgroup_scope_reserved_shared_memory: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct CoopmatFlexibleDimensionsNv {
    s_type: vk::StructureType,
    p_next: *mut std::ffi::c_void,
    m_granularity: u32,
    n_granularity: u32,
    k_granularity: u32,
    a_type: vk::ComponentTypeKHR,
    b_type: vk::ComponentTypeKHR,
    c_type: vk::ComponentTypeKHR,
    result_type: vk::ComponentTypeKHR,
    saturating_accumulation: vk::Bool32,
    scope: vk::ScopeKHR,
    workgroup_invocations: u32,
}

type PfnGetCoopmatFlexibleDimensionsNv = unsafe extern "system" fn(
    vk::PhysicalDevice,
    *mut u32,
    *mut CoopmatFlexibleDimensionsNv,
) -> vk::Result;

/// Probe `VK_NV_cooperative_matrix2` into the facts [`crate::caps::check_coopmat2_support`] decides
/// over. Pure query, no policy: every early return leaves the corresponding fact at its "not
/// established" value (`has_ext` false, `flexible_dimensions_reported` false), which is what makes
/// the gate refuse.
///
/// NOT VALIDATED against a device that PASSES the gate. The only device on this machine advertising
/// the extension was lavapipe (the software rasterizer), which the gate refused; the discrete
/// RX 7900 XTX on RADV does not advertise it at all, so this function returns at the first line
/// there. What has been run here is the extension-absent path and lavapipe's extension-present
/// path — never a successful one. lavapipe is no longer listed (CPU devices take no `VulkanN`
/// index), so the extension-present path is not exercised any more.
fn probe_coopmat2(
    entry: &ash::Entry,
    instance: &ash::Instance,
    physical_device: vk::PhysicalDevice,
    has_ext: &dyn Fn(&CStr) -> bool,
    buffer_device_address: bool,
) -> crate::caps::Coopmat2Probe {
    let mut probe = crate::caps::Coopmat2Probe {
        buffer_device_address,
        ..Default::default()
    };
    if !has_ext(c"VK_NV_cooperative_matrix2") {
        return probe;
    }
    probe.has_ext = true;

    // Feature bits. ash cannot `push_next` a struct it has no `Extends` impl for, so splice it in
    // as the chain head by raw pointer — `p_next` is a public field in ash 0.38.
    let mut feats = crate::vkext::Coopmat2FeaturesNv::default();
    let mut feat2 = vk::PhysicalDeviceFeatures2::default();
    feats.p_next = feat2.p_next;
    feat2.p_next = std::ptr::addr_of_mut!(feats).cast();
    unsafe { instance.get_physical_device_features2(physical_device, &mut feat2) };
    probe.workgroup_scope = feats.workgroup_scope != 0;
    probe.flexible_dimensions = feats.flexible_dimensions != 0;
    probe.reductions = feats.reductions != 0;
    probe.conversions = feats.conversions != 0;
    probe.per_element_operations = feats.per_element_operations != 0;
    probe.tensor_addressing = feats.tensor_addressing != 0;
    probe.block_loads = feats.block_loads != 0;

    let mut cm2_props = Coopmat2PropertiesNv {
        s_type: vk::StructureType::from_raw(ST_COOPMAT2_PROPERTIES_NV),
        p_next: std::ptr::null_mut(),
        workgroup_scope_max_workgroup_size: 0,
        flexible_dimensions_max_dimension: 0,
        workgroup_scope_reserved_shared_memory: 0,
    };
    let mut props2 = vk::PhysicalDeviceProperties2::default();
    cm2_props.p_next = props2.p_next;
    props2.p_next = std::ptr::addr_of_mut!(cm2_props).cast();
    unsafe { instance.get_physical_device_properties2(physical_device, &mut props2) };
    probe.flexible_dimensions_max_dimension = cm2_props.flexible_dimensions_max_dimension;

    // The flexible-dimension shape list, through a `vkGetInstanceProcAddr` lookup because ash has
    // no wrapper. A missing entry point or a failed call leaves `flexible_dimensions_reported`
    // false, i.e. UNKNOWN, and the gate refuses rather than reading an empty list as agreement.
    let Some(raw) = (unsafe {
        entry.get_instance_proc_addr(
            instance.handle(),
            c"vkGetPhysicalDeviceCooperativeMatrixFlexibleDimensionsPropertiesNV".as_ptr(),
        )
    }) else {
        return probe;
    };
    let get_dims: PfnGetCoopmatFlexibleDimensionsNv = unsafe { std::mem::transmute(raw) };
    let mut count = 0u32;
    if unsafe { get_dims(physical_device, &mut count, std::ptr::null_mut()) } != vk::Result::SUCCESS
    {
        return probe;
    }
    let mut list = vec![
        CoopmatFlexibleDimensionsNv {
            s_type: vk::StructureType::from_raw(ST_COOPMAT2_FLEXIBLE_DIMENSIONS_NV),
            p_next: std::ptr::null_mut(),
            m_granularity: 0,
            n_granularity: 0,
            k_granularity: 0,
            a_type: vk::ComponentTypeKHR::FLOAT16,
            b_type: vk::ComponentTypeKHR::FLOAT16,
            c_type: vk::ComponentTypeKHR::FLOAT16,
            result_type: vk::ComponentTypeKHR::FLOAT16,
            saturating_accumulation: vk::FALSE,
            scope: vk::ScopeKHR::WORKGROUP,
            workgroup_invocations: 0,
        };
        count as usize
    ];
    if count > 0
        && unsafe { get_dims(physical_device, &mut count, list.as_mut_ptr()) }
            != vk::Result::SUCCESS
    {
        return probe;
    }
    list.truncate(count as usize);
    probe.flexible_dimensions_reported = true;
    probe.flexible_dimensions_list = list
        .iter()
        .map(|d| crate::caps::FlexibleDimension {
            m_granularity: d.m_granularity,
            n_granularity: d.n_granularity,
            k_granularity: d.k_granularity,
            a_type: d.a_type,
            b_type: d.b_type,
            c_type: d.c_type,
            result_type: d.result_type,
            saturating_accumulation: d.saturating_accumulation != 0,
            scope: d.scope,
            workgroup_invocations: d.workgroup_invocations,
        })
        .collect();
    probe
}

// ── VK_NV_cooperative_vector property list (ash 0.38 has no bindings for this extension) ────────
// Field order, types and `sType` transcribed from `vulkan_core.h` (`VkCooperativeVectorPropertiesNV`,
// `PFN_vkGetPhysicalDeviceCooperativeVectorPropertiesNV`). `#[repr(C)]` and field ORDER are the
// driver ABI — do not reorder.

const ST_COOPERATIVE_VECTOR_PROPERTIES_NV: i32 = 1_000_491_002;

#[repr(C)]
#[derive(Clone, Copy)]
struct CooperativeVectorPropertiesNv {
    s_type: vk::StructureType,
    p_next: *mut std::ffi::c_void,
    input_type: vk::ComponentTypeKHR,
    input_interpretation: vk::ComponentTypeKHR,
    matrix_interpretation: vk::ComponentTypeKHR,
    bias_interpretation: vk::ComponentTypeKHR,
    result_type: vk::ComponentTypeKHR,
    transpose: vk::Bool32,
}

type PfnGetCooperativeVectorPropertiesNv = unsafe extern "system" fn(
    vk::PhysicalDevice,
    *mut u32,
    *mut CooperativeVectorPropertiesNv,
) -> vk::Result;

/// The device's `VK_NV_cooperative_vector` type combinations, through a `vkGetInstanceProcAddr`
/// lookup because ash has no wrapper. Empty (so the coopvec kernels stay off) when the extension
/// is absent, the entry point is missing or a call fails: an unknown list is never agreement.
///
/// NOT VALIDATED on a device that advertises the extension: none on this machine does, so only
/// the extension-absent return has run here.
fn probe_coopvec_combos(
    entry: &ash::Entry,
    instance: &ash::Instance,
    physical_device: vk::PhysicalDevice,
    has_coopvec_ext: bool,
) -> Vec<crate::caps::CoopvecCombo> {
    if !has_coopvec_ext {
        return Vec::new();
    }
    let Some(raw) = (unsafe {
        entry.get_instance_proc_addr(
            instance.handle(),
            c"vkGetPhysicalDeviceCooperativeVectorPropertiesNV".as_ptr(),
        )
    }) else {
        return Vec::new();
    };
    let get_props: PfnGetCooperativeVectorPropertiesNv = unsafe { std::mem::transmute(raw) };
    let mut count = 0u32;
    if unsafe { get_props(physical_device, &mut count, std::ptr::null_mut()) }
        != vk::Result::SUCCESS
    {
        return Vec::new();
    }
    let blank = CooperativeVectorPropertiesNv {
        s_type: vk::StructureType::from_raw(ST_COOPERATIVE_VECTOR_PROPERTIES_NV),
        p_next: std::ptr::null_mut(),
        input_type: vk::ComponentTypeKHR::FLOAT16,
        input_interpretation: vk::ComponentTypeKHR::FLOAT16,
        matrix_interpretation: vk::ComponentTypeKHR::FLOAT16,
        bias_interpretation: vk::ComponentTypeKHR::FLOAT16,
        result_type: vk::ComponentTypeKHR::FLOAT16,
        transpose: vk::FALSE,
    };
    let mut list = vec![blank; count as usize];
    if count > 0
        && unsafe { get_props(physical_device, &mut count, list.as_mut_ptr()) }
            != vk::Result::SUCCESS
    {
        return Vec::new();
    }
    list.truncate(count as usize);
    list.iter()
        .map(|p| {
            (
                p.input_type,
                p.input_interpretation,
                p.matrix_interpretation,
                p.bias_interpretation,
                p.result_type,
            )
        })
        .collect()
}

/// The tuning facts of a device that is listed but not opened (`infr devices`), for
/// [`llc::listed`]. The facts a table row can match on are read from the physical device as an
/// open reads them, but for the subgroup range: an open takes it from the subgroup-size-control
/// properties only when the device enables that feature, and the listing takes it whenever the
/// properties can be chained. `matrix_units` (the cooperative-matrix tier, which an open settles
/// from the device's enumerated shapes, its trust rules and the config's masks) is left `false`,
/// and `wave64` (the subgroup path) is `true` only where the config forces it. None of these
/// changes what a listing resolves: no row that sets `device.llc_bytes` matches on the subgroup
/// range (`llc::tests::rows_giving_the_figure_match_only_on_listed_facts` holds that), no row can
/// match on the other two, and the figure's default reads no fact.
fn listing_facts(
    instance: &ash::Instance,
    physical_device: vk::PhysicalDevice,
    props: &vk::PhysicalDeviceProperties,
    cfg: &Config,
    has_ext: &dyn Fn(&CStr) -> bool,
) -> tuning::DeviceFacts {
    let probe = probe_device_facts(instance, physical_device, props, has_ext);
    let (subgroup_min, subgroup_max) = if cfg.kernels.vulkan.force_wave64 {
        (64, 64)
    } else {
        (probe.subgroup_min, probe.subgroup_max)
    };
    tuning::DeviceFacts {
        name: unsafe { CStr::from_ptr(props.device_name.as_ptr()) }
            .to_string_lossy()
            .into_owned(),
        vendor_id: probe.vendor_id,
        device_id: probe.device_id,
        driver: probe
            .driver_id_reported
            .then(|| tuning::driver_name(probe.driver_id)),
        driver_version: props.driver_version,
        arch: tuning::arch_name(crate::caps::device_architecture(&probe)),
        integrated: probe.integrated,
        compute_units: crate::caps::shader_core_count(&probe),
        subgroup_min,
        subgroup_max,
        wave64: cfg.kernels.vulkan.force_wave64,
        max_shared_memory: props.limits.max_compute_shared_memory_size,
        matrix_units: false,
        dot_accelerated: probe.dot4x8_signed_accelerated,
    }
}

/// Read the device facts [`crate::caps`]'s decisions are stated over — the PROBE half of the
/// capability split. No policy here: every field is a straight copy of a Vulkan query result.
///
/// Each chained property struct is guarded by the thing that makes chaining it legal — the core
/// version that promoted it, or the extension that defines it. Chaining a struct the driver does
/// not know is undefined behaviour (same rule as the `VK_AMD_shader_core_properties` guard in
/// `new`), and a driver that ignores a struct leaves it at ash's `Default`, which for
/// `DriverId` is `AMD_PROPRIETARY` and NOT a safe "unknown" — hence `driver_id_reported`.
fn probe_device_facts(
    instance: &ash::Instance,
    physical_device: vk::PhysicalDevice,
    base: &vk::PhysicalDeviceProperties,
    has_ext: &dyn Fn(&CStr) -> bool,
) -> crate::caps::DeviceProbe {
    // Core 1.2 (promoted from VK_KHR_driver_properties).
    let want_driver = crate::caps::feature_exposed(
        base.api_version,
        vk::API_VERSION_1_2,
        has_ext(c"VK_KHR_driver_properties"),
    );
    // Core 1.3 (promoted from VK_EXT_subgroup_size_control / VK_KHR_shader_integer_dot_product).
    let want_sgctl = crate::caps::feature_exposed(
        base.api_version,
        vk::API_VERSION_1_3,
        has_ext(c"VK_EXT_subgroup_size_control"),
    );
    let want_intdot = crate::caps::integer_dot_exposed(
        base.api_version,
        has_ext(c"VK_KHR_shader_integer_dot_product"),
    );
    let want_amd_core = has_ext(c"VK_AMD_shader_core_properties");
    let want_nv_sm = has_ext(c"VK_NV_shader_sm_builtins");

    let mut driver = vk::PhysicalDeviceDriverProperties::default();
    let mut sgctl = vk::PhysicalDeviceSubgroupSizeControlProperties::default();
    let mut intdot = vk::PhysicalDeviceShaderIntegerDotProductProperties::default();
    let want_amd_core2 = has_ext(c"VK_AMD_shader_core_properties2");

    let mut amd_core = vk::PhysicalDeviceShaderCorePropertiesAMD::default();
    let mut amd_core2 = vk::PhysicalDeviceShaderCoreProperties2AMD::default();
    let mut nv_sm = vk::PhysicalDeviceShaderSMBuiltinsPropertiesNV::default();
    let mut props2 = vk::PhysicalDeviceProperties2::default();
    if want_driver {
        props2 = props2.push_next(&mut driver);
    }
    if want_sgctl {
        props2 = props2.push_next(&mut sgctl);
    }
    if want_intdot {
        props2 = props2.push_next(&mut intdot);
    }
    if want_amd_core {
        props2 = props2.push_next(&mut amd_core);
    }
    if want_amd_core2 {
        props2 = props2.push_next(&mut amd_core2);
    }
    if want_nv_sm {
        props2 = props2.push_next(&mut nv_sm);
    }
    unsafe { instance.get_physical_device_properties2(physical_device, &mut props2) };

    crate::caps::DeviceProbe {
        vendor_id: base.vendor_id,
        driver_id: driver.driver_id,
        driver_id_reported: want_driver,
        integrated: base.device_type == vk::PhysicalDeviceType::INTEGRATED_GPU,
        subgroup_min: if want_sgctl {
            sgctl.min_subgroup_size
        } else {
            0
        },
        subgroup_max: if want_sgctl {
            sgctl.max_subgroup_size
        } else {
            0
        },
        device_id: base.device_id,
        wavefronts_per_simd: amd_core.wavefronts_per_simd,
        has_amd_shader_core: want_amd_core,
        shader_engine_count: amd_core.shader_engine_count,
        shader_arrays_per_engine_count: amd_core.shader_arrays_per_engine_count,
        compute_units_per_shader_array: amd_core.compute_units_per_shader_array,
        has_amd_shader_core2: want_amd_core2,
        active_compute_unit_count: amd_core2.active_compute_unit_count,
        has_integer_dot: want_intdot,
        dot4x8_signed_accelerated: intdot.integer_dot_product4x8_bit_packed_signed_accelerated != 0,
        dot4x8_mixed_accelerated: intdot
            .integer_dot_product4x8_bit_packed_mixed_signedness_accelerated
            != 0,
        has_shader_float8: has_ext(c"VK_EXT_shader_float8"),
        has_coopmat_ext: has_ext(c"VK_KHR_cooperative_matrix"),
        has_nv_sm_builtins: want_nv_sm,
        warps_per_sm: nv_sm.shader_warps_per_sm,
        sm_count: nv_sm.shader_sm_count,
    }
}

// ── tests ─────────────────────────────────────────────────────────────────────

/// Gate for unit tests that dispatch a cooperative-matrix kernel directly, bypassing the tiering
/// in `adapter.rs` that would never pick one here: false (with a visible skip line) when `be` lacks
/// the f16 coopmat tier. Without it such a test compiles the kernel anyway, and RADV on an RDNA2
/// iGPU aborts inside ACO on the unsupported WMMA opcode, taking the whole test binary down.
#[cfg(test)]
pub(crate) fn test_has_f16_coopmat(be: &VulkanBackend, test: &str) -> bool {
    let ok = be.caps().f16_coopmat();
    if !ok {
        eprintln!("skip: {test} needs the 16x16x16 f16 cooperative matrix tier");
    }
    ok
}

/// The default configuration on the device `INFR_DEV` names — and nothing else from the
/// environment — for unit tests that build a backend from an explicit [`Config`]. Without the
/// device, a run pinned to one GPU silently tests another.
#[cfg(test)]
pub(crate) fn test_config() -> Config {
    let mut cfg = Config::default();
    // The tests that count a forward's frees (the pool's block counts, the allocation tallies') see them
    // happen; the ones of the cache itself turn it on (`pool::gpu_tests::recycling_config`).
    cfg.kernels.vulkan.act_recycle_mb = 0;
    cfg.device.dev = VulkanBackend::cfg_from_env()
        .expect("test environment config")
        .device
        .dev
        .clone();
    cfg
}

/// The Vulkan devices the environment lists (GPUs only: CPU devices take no `VulkanN` index), for
/// the unit tests that use more than one device; `None`, saying so, when the listing fails
/// ([`infr_testkit::gpu_devices_or_skip_noted`]).
#[cfg(test)]
pub(crate) fn test_gpus() -> Option<Vec<DeviceInfo>> {
    infr_testkit::gpu_devices_or_skip_noted(VulkanBackend::enumerate_devices_from_env(), |d| {
        d.is_default_pick
    })
}

/// Whether the initial submit cap protects prefill only (`VulkanShared::split_prefill_only`): only
/// when it is the slow-class seed — the derived default of `submit.initial_dispatches` on a
/// discrete slow-class device, with `device.submit_dispatches` unset — and splits at all. Any cap
/// a person or a tuning row chose applies to every forward. Pure, so the rule is testable without
/// a GPU.
fn prefill_only_seed(
    submit_dispatches: Option<usize>,
    initial_cap_is_derived: bool,
    integrated: bool,
    slow_class: bool,
    cap: usize,
) -> bool {
    submit_dispatches.is_none() && initial_cap_is_derived && !integrated && slow_class && cap > 0
}

/// The submit splitter's cap after one forward: `cur` is the cap now, `busy_ns` the forward's
/// GPU-busy time across `dispatches` dispatches, `disabled` the configured kill switch
/// (`INFR_SUBMIT_DISPATCHES=0`). Pure, so the arming rule is testable without a GPU.
///
/// A never-split device (`cur == 0`, every discrete GPU) arms only on a forward that kept the GPU
/// busy past `infr_core::SUBMIT_DANGER_NS`; a splitting device only ever tightens.
fn next_submit_cap(cur: usize, busy_ns: u64, dispatches: usize, disabled: bool) -> usize {
    if disabled {
        return 0;
    }
    // A device that has never split (every discrete GPU) only starts splitting if a forward
    // actually lands in watchdog territory — see `infr_core::SUBMIT_DANGER_NS`. Without this,
    // the measured cap (finite, just very large) would eventually split a big enough graph on
    // a perfectly healthy dGPU, which is a tuned path this has no business touching.
    if cur == 0 && busy_ns < infr_core::SUBMIT_DANGER_NS {
        return 0;
    }
    let want = infr_core::submit_cap_from_measurement(busy_ns, dispatches);
    if want == 0 {
        return cur; // measurement says "no split needed"; never loosen an existing cap on it
    }
    if cur == 0 {
        want
    } else {
        cur.min(want)
    }
}

/// Why a forward closed the open segment and submitted it before its recording ended — without
/// waiting, except for [`SegmentCut::Drain`], which waits for the queue. `Watchdog`, `Work` and
/// `Early` are `adapter::execute_static`'s cuts at an op boundary, checked in that order by
/// [`segment_cut`]: the splitter's two bounds first, so the early cadence can only ever add cuts
/// to the ones the splitter makes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SegmentCut {
    /// The submit splitter's dispatch cap (`VulkanShared::submit_dispatch_cap`) was reached.
    Watchdog = 0,
    /// The paged forwards' early-submit cadence (`paging.early_submit`) was reached.
    Early = 1,
    /// A paged forward's staging ring half was full (`adapter::rotate_stream`), mid-op.
    Rotation = 2,
    /// A paged MoE layer that was not wholly resident read its router ids back
    /// (`adapter::sync_stream`), submitting the open segment and draining the queue.
    Drain = 3,
    /// The work recorded into the segment reached the work bound (`submit.budget_ms`, see
    /// `crate::work`).
    Work = 4,
}

impl SegmentCut {
    /// How many causes there are: the size of `VulkanShared::segment_cuts`.
    const COUNT: usize = SegmentCut::Work as usize + 1;
}

/// Which cut, if any, a segment holding `dispatches` dispatches and `work_ns` of estimated work
/// takes under the splitter's `watchdog_cap`, its `work_budget_ns` and the paged `early` cadence
/// (each `0` = off). Pure, so the precedence is testable without a GPU.
pub(crate) fn segment_cut(
    dispatches: usize,
    watchdog_cap: usize,
    work_ns: u64,
    work_budget_ns: u64,
    early: usize,
) -> Option<SegmentCut> {
    if watchdog_cap > 0 && dispatches >= watchdog_cap {
        Some(SegmentCut::Watchdog)
    } else if work_budget_ns > 0 && work_ns >= work_budget_ns {
        Some(SegmentCut::Work)
    } else if early > 0 && dispatches >= early {
        Some(SegmentCut::Early)
    } else {
        None
    }
}

/// One backend's counts of the segments its forwards closed and submitted before their recording
/// ended, by cause, from [`VulkanBackend::segment_cuts`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SegmentCuts {
    /// Cuts made by the submit splitter (the GPU hang watchdog bound).
    pub watchdog: u64,
    /// Cuts made by the paged forwards' early-submit cadence.
    pub early: u64,
    /// Staging-ring rotations of a paged forward: the ring half being filled could not hold the
    /// next miss, so the open segment was submitted and staging moved to the other half.
    pub rotation: u64,
    /// Router-id readbacks of paged MoE layers: a decode layer whose experts were not all resident
    /// submitted the open segment and waited for the queue to drain before it could stage its
    /// routed experts.
    pub drain: u64,
    /// Cuts made by the work bound: the estimated GPU time recorded into the segment reached
    /// `submit.budget_ms`.
    pub work: u64,
}

/// One forward's timing for the submit splitter, started by [`VulkanBackend::forward_clock`] and
/// fed back by [`Self::observe`].
///
/// WHAT IT JUDGES: GPU time, not wall time. The splitter exists to keep each SUBMIT under the
/// driver's / OS's GPU hang timeout, which counts the time a command buffer runs on the GPU. A
/// forward's wall time also holds host work the GPU never sees — on a paged model's cold first
/// forward that is seconds of weight page-in (ERNIE-4.5-21B-A3B with `paging.cache=4g`: 8 s of
/// wall over 75 dispatches on an RX 7900 XTX), which used to arm the splitter on a discrete GPU
/// for the rest of the process and cut every later forward into 16-dispatch submits. Every
/// non-persistent [`Recorder`] stamps its command buffer's start and end, the completed segments'
/// intervals are summed on the backend, and this diffs that sum around the forward.
///
/// A segment without timestamps (a queue family that writes none) makes the whole forward fall
/// back to its wall time: over-counting can only split more, which is the safe direction.
pub(crate) struct ForwardClock {
    wall: std::time::Instant,
    gpu_ns: u64,
    untimed: u64,
    /// `VulkanShared::work_estimated_ns` when the forward started.
    estimated_ns: u64,
}

impl ForwardClock {
    /// The time this forward is judged by: its summed GPU segment time, or its wall time when any
    /// of its segments went untimed.
    pub(crate) fn busy_ns(&self, be_: &VulkanBackend) -> u64 {
        let untimed = be_.shared.untimed_segments.load(Ordering::Relaxed) - self.untimed;
        if untimed > 0 {
            self.wall.elapsed().as_nanos() as u64
        } else {
            be_.shared.segment_gpu_ns.load(Ordering::Relaxed) - self.gpu_ns
        }
    }

    /// Feed this forward (`dispatches` across all its segments, every one of them completed) to
    /// [`VulkanBackend::observe_forward`].
    pub(crate) fn observe(self, be_: &VulkanBackend, dispatches: usize) {
        let busy_ns = self.busy_ns(be_);
        // What the splitter did, for a report (`RUST_LOG=infr_vulkan=debug`): the forward's own
        // dispatches, GPU time and the work bound's estimate of it, then the backend's totals so
        // far.
        tracing::debug!(
            "[infr] forward: {dispatches} dispatches, GPU busy {:.1} ms, estimated work {:.1} \
             ms; so far {:?}, {} dispatch(es) cut into ranges, learned GFLOP/s {:?}",
            busy_ns as f64 / 1e6,
            (be_.shared.work_estimated_ns.load(Ordering::Relaxed) - self.estimated_ns) as f64 / 1e6,
            be_.segment_cuts(),
            be_.work_splits(),
            be_.work_measured_gflops(),
        );
        be_.observe_forward(busy_ns, dispatches);
        if be_.cfg.prof.vram
            && !be_
                .shared
                .vram_checkpoints
                .forward
                .swap(true, Ordering::Relaxed)
        {
            vram_checkpoint(&be_.shared, "after the first forward", false);
        }
    }
}

/// [`VulkanBackend::i8cm_kq_counts`]: totals since the backend was built.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct I8cmKqCounts {
    /// GEMMs recorded at the 128x128 tile.
    pub large_tile: u64,
    /// GEMMs recorded at the 64x64 tile.
    pub medium_tile: u64,
    /// Activation quant passes recorded for those GEMMs.
    pub quant_passes: u64,
}

/// What [`VulkanBackend::note_i8cm_kq`] counts.
#[derive(Clone, Copy, Debug)]
pub(crate) enum I8cmKqEvent {
    LargeTile,
    MediumTile,
    QuantPass,
}

/// [`VulkanBackend::linear_tier_counts`]: totals since the backend was built.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LinearTierCounts {
    /// int8 multi-row GEMVs (`Recorder::linear_mmv_mrow_at`) recorded at two or more rows.
    pub mrow_int8: u64,
    /// Dequant multi-row GEMVs (`Recorder::linear_native_mrow_at`).
    pub mrow_dequant: u64,
    /// Packed-int8-dot K-quant GEMMs (`Recorder::matmul_dp4a_kq`).
    pub dp4a_kq: u64,
}

/// What [`VulkanBackend::note_linear_tier`] counts.
#[derive(Clone, Copy, Debug)]
pub(crate) enum LinearTierEvent {
    MrowInt8,
    MrowDequant,
    Dp4aKq,
}

#[cfg(test)]
mod tests {
    use super::*;
    use infr_core::Backend;

    /// Vulkan pads its KV caches to the largest attention tile only for a context that reaches
    /// the deep flash floor, whatever that floor is tuned to: a context one short of it keeps the
    /// rows the session asked for (a prefill chunk ending within a tile of the context's end stays
    /// on the split-K partial, and a short sliding-window ring stays shorter than the context),
    /// and one at the floor gets a whole number of attention tiles, enough for the flash tier's
    /// padded read of the rows it holds.
    #[test]
    #[ignore = "requires a Vulkan GPU"]
    fn kv_rows_pad_to_the_attention_tile_only_at_the_deep_flash_floor() {
        let be = VulkanBackend::new().expect("vulkan init");
        let align = be.kv_row_align();
        let floor = be.tuning().flash_min_kv_deep;
        assert!(floor > 0, "a zero floor pads every context");
        // Below the floor the rows are the session's own, whatever the tuned floor is.
        let shallow = floor - 1;
        assert_eq!(align.capacity(shallow, shallow), shallow);
        // A floor no cache can reach (the parameter's maximum) leaves no deep context to check,
        // and its rows would overflow the arithmetic below.
        let tile = crate::recorder::NONFA_KV_TILE;
        let Some(rows) = floor
            .checked_add(24)
            .filter(|r| *r <= usize::MAX - 2 * tile)
        else {
            return;
        };
        let padded = align.capacity(floor, rows);
        assert_eq!(padded, rows.next_multiple_of(tile));
        assert!(padded >= rows.next_multiple_of(crate::recorder::FLASH_KV_TILE));
    }

    #[test]
    fn vram_forward_line_gives_the_count_before_and_after_the_forward() {
        let live = std::cell::Cell::new(MemoryCounts {
            objects: 7,
            opens: 40,
        });
        let (ran, counts) = vram_count_around(
            || live.get(),
            || {
                live.set(MemoryCounts {
                    objects: 10,
                    opens: 45,
                });
                "done"
            },
        );
        assert_eq!(ran, "done");
        assert_eq!((counts.0.objects, counts.1.objects), (7, 10));
        assert_eq!(
            vram_forward_line(2, "Test GPU", counts, 12 << 20),
            "vram forward 2 on Test GPU: live memory objects 7 -> 10, opened 5, empty kept \
             12.0 MiB"
        );
    }

    /// Collects the message of every `tracing` event, for the test below.
    struct EventLines(Arc<Mutex<Vec<String>>>);

    impl tracing::Subscriber for EventLines {
        fn enabled(&self, metadata: &tracing::Metadata<'_>) -> bool {
            metadata.is_event()
        }
        fn new_span(&self, _: &tracing::span::Attributes<'_>) -> tracing::span::Id {
            tracing::span::Id::from_u64(1)
        }
        fn record(&self, _: &tracing::span::Id, _: &tracing::span::Record<'_>) {}
        fn record_follows_from(&self, _: &tracing::span::Id, _: &tracing::span::Id) {}
        fn event(&self, event: &tracing::Event<'_>) {
            struct Message(String);
            impl tracing::field::Visit for Message {
                fn record_debug(&mut self, f: &tracing::field::Field, v: &dyn std::fmt::Debug) {
                    if f.name() == "message" {
                        self.0 = format!("{v:?}");
                    }
                }
            }
            let mut m = Message(String::new());
            event.record(&mut m);
            self.0.lock().unwrap().push(m.0);
        }
        fn enter(&self, _: &tracing::span::Id) {}
        fn exit(&self, _: &tracing::span::Id) {}
    }

    /// With `prof.vram` on, every `Backend::execute` logs one `vram forward N` line, numbered from
    /// 1, whose counts equal the live object counts read just before and just after that execute;
    /// with it off, none. The Add-only graph allocates nothing in an execute, so every forward
    /// reads `k -> k`: this checks the numbering and that the logged numbers are the reads around
    /// each execute, not which of the two reads is BEFORE. No cheap shape makes the count move
    /// reliably: a dedicated block (a tensor of `DEDICATED_MIN` or more) is freed when the execute
    /// ends, since only a buffer in a shared block is held for reuse (`VkBuffer::drop`), and a
    /// smaller one may or may not open a shared block, which the blocks already open decide.
    /// Run with
    /// `cargo nextest run -p infr-vulkan --locked --run-ignored all -E 'test(=tests::vram_forward_lines_follow_each_execute)'`.
    #[test]
    #[ignore = "requires a Vulkan-capable GPU"]
    fn vram_forward_lines_follow_each_execute() {
        use infr_core::graph::{Graph, Op};
        use infr_core::{DType, TensorDesc};
        const N: usize = 64;
        let mut g = Graph::new();
        let desc = || TensorDesc::new(vec![N], DType::F32);
        let (a, b, dst) = (g.input(desc()), g.input(desc()), g.output(desc()));
        g.push(Op::Add {
            a,
            b,
            dst,
            n: N as u32,
        });
        let ones = infr_testkit::f32_bytes(&[1.0; N]);
        // The logged lines, and the live object counts read around each execute.
        let forwards = |vram: bool| {
            let mut cfg = test_config();
            cfg.prof.vram = vram;
            let be = infr_testkit::gpu_or_skip_noted(VulkanBackend::new_with(Arc::new(cfg)))?;
            let plan = be.compile(&g).expect("compile");
            let bufs: Vec<_> = (0..3)
                .map(|_| {
                    let buf = be.alloc(N * 4, BufferUsage::Activations).expect("alloc");
                    be.upload(buf.as_ref(), &ones).expect("upload");
                    buf
                })
                .collect();
            let mut binds = Bindings::new();
            binds
                .bind(a, bufs[0].as_ref())
                .bind(b, bufs[1].as_ref())
                .bind(dst, bufs[2].as_ref());
            let lines = Arc::new(Mutex::new(Vec::new()));
            let mut read = Vec::new();
            tracing::subscriber::with_default(EventLines(lines.clone()), || {
                for _ in 0..3 {
                    let before = be.shared.memory_counts();
                    be.execute(plan.as_ref(), &binds).expect("execute");
                    read.push((before, be.shared.memory_counts()));
                }
            });
            let lines = lines.lock().unwrap().clone();
            let lines: Vec<String> = lines
                .into_iter()
                .filter(|l| l.starts_with("vram forward "))
                .collect();
            Some((lines, read))
        };
        let Some((on, read)) = forwards(true) else {
            return; // no GPU: self-skip
        };
        assert_eq!(on.len(), 3, "{on:?}");
        for (i, line) in on.iter().enumerate() {
            let (before, after) = read[i];
            let counts = format!(
                ": live memory objects {} -> {}, opened {}, empty kept ",
                before.objects,
                after.objects,
                after.opens - before.opens
            );
            assert!(
                line.starts_with(&format!("vram forward {} on ", i + 1)) && line.contains(&counts),
                "{line} against the counts read around that execute: {counts}"
            );
        }
        assert!(forwards(false).unwrap().0.is_empty());
    }

    /// Each `prof.vram` maximum keeps its own high point and where it was reached, and a reading
    /// without a driver usage raises `device_used` alone.
    #[test]
    fn vram_peaks_keep_each_maximum_where_it_was_reached() {
        const MIB: u64 = 1 << 20;
        let mut p = VramPeaks::default();
        p.note(Some(500 * MIB), 300 * MIB, VramAt::Checkpoint("open"));
        p.note(Some(900 * MIB), 800 * MIB, VramAt::Forward(1));
        p.note(Some(700 * MIB), 200 * MIB, VramAt::Forward(2));
        p.note(None, 850 * MIB, VramAt::Forward(3));
        let at = |v: Option<(u64, VramAt)>| v.map(|(b, at)| (b / MIB, at.to_string()));
        assert_eq!(at(p.usage), Some((900, "forward 1".to_string())));
        assert_eq!(at(p.device_used), Some((850, "forward 3".to_string())));
        let (untallied, seen) = p.untallied.unwrap();
        assert_eq!(
            (untallied, seen.to_string()),
            ((500 * MIB) as i64, "forward 2".to_string())
        );
    }

    /// The `prof.vram` breakdown prints one line per memory type holding memory, in type order,
    /// its shared blocks whole with what they hold by location and every allocation with memory
    /// of its own beside them; sums the types on the counted heaps against the driver's usage;
    /// and holds the tally, the backend's mapped blocks among its own, against the bytes of every
    /// block the heap itself holds.
    #[test]
    fn vram_breakdown_groups_by_memory_type_and_kind() {
        use pool::MemKind::{Mapped, MappedSpill, Own, Sub};
        use vk::MemoryPropertyFlags as F;
        use Location::{CpuToGpu, GpuOnly, GpuToCpu};
        const MIB: u64 = 1 << 20;
        let host = F::HOST_VISIBLE | F::HOST_COHERENT;
        // NVIDIA's discrete layout, plus a device-local type with nothing in it.
        let types = [
            (F::DEVICE_LOCAL, 0),
            (host, 1),
            (host | F::HOST_CACHED, 1),
            (F::DEVICE_LOCAL | host, 0),
            (F::DEVICE_LOCAL, 0),
        ];
        let counted = [true, false];
        // The heap's own count: the shared blocks (448 MiB) and every allocation with a block of
        // its own, the backend's mapped ones included (448 MiB).
        let breakdown = |reserved: u64| pool::Breakdown {
            live: vec![
                (0, Own(GpuOnly), 400 * MIB),
                (0, Sub(GpuOnly), 10 * MIB),
                (1, MappedSpill, 32 * MIB),
                (2, Sub(GpuToCpu), MIB),
                (3, Mapped, 16 * MIB),
                (3, Sub(CpuToGpu), 64 * MIB),
                (3, Sub(GpuOnly), 2 * MIB),
            ],
            blocks: vec![256 * MIB, 0, 64 * MIB, 128 * MIB, 0],
            reserved,
        };
        let lines = vram_breakdown_lines(&breakdown(896 * MIB), &types, &counted, Some(1000 * MIB));
        assert_eq!(
            lines,
            [
                "memory type 0 (DEVICE_LOCAL; heap 0): 656.0 MiB = shared blocks 256.0 MiB \
                 holding GpuOnly 10.0 MiB + GpuOnly own blocks 400.0 MiB",
                "memory type 1 (HOST_VISIBLE|HOST_COHERENT; heap 1, not counted): 32.0 MiB = \
                 shared blocks 0.0 MiB holding nothing + mapped spill (uncharged) 32.0 MiB",
                "memory type 2 (HOST_VISIBLE|HOST_COHERENT|HOST_CACHED; heap 1, not counted): \
                 64.0 MiB = shared blocks 64.0 MiB holding GpuToCpu 1.0 MiB",
                "memory type 3 (DEVICE_LOCAL|HOST_VISIBLE|HOST_COHERENT; heap 0): 144.0 MiB = \
                 shared blocks 128.0 MiB holding GpuOnly 2.0 MiB, CpuToGpu 64.0 MiB + mapped by \
                 the backend 16.0 MiB",
                "by memory type on the counted heaps 800.0 MiB; driver usage 1000.0 MiB; usage - \
                 by type 200.0 MiB (the driver's own memory and anything allocated outside the \
                 backend's allocators); the heap's blocks by type and tally 896.0 MiB \
                 (agree with the heap's own count)",
            ]
        );

        let off = vram_breakdown_lines(&breakdown(900 * MIB), &types, &counted, None);
        assert_eq!(
            off.last().unwrap(),
            "by memory type on the counted heaps 800.0 MiB; driver usage unknown (no \
             VK_EXT_memory_budget); the heap's blocks by type and tally 896.0 MiB \
             (DISAGREE: the heap holds 900.0 MiB with the heap's own count)"
        );
    }

    /// With `prof.vram` on, the breakdown's tally moves by exactly a buffer's committed bytes, in
    /// the kind and memory type the buffer took, for one buffer of each kind the backend makes:
    /// pooled sub-allocations at every location, an own block, and a mapped allocation of its own,
    /// charged and spilled. Each comes back to where it was when the buffer drops, and the tally
    /// agrees with the heap's own count throughout.
    #[test]
    #[ignore = "requires a Vulkan-capable GPU"]
    fn vram_breakdown_tally_follows_each_kind_of_allocation() {
        use pool::MemKind::{Mapped, MappedSpill, Own, Sub};
        let mut cfg = test_config();
        cfg.prof.vram = true;
        let be = VulkanBackend::new_with(Arc::new(cfg)).expect("VulkanBackend");
        let tally = || {
            let b = be.shared.pool.breakdown().expect("the breakdown is on");
            let blocks: u64 = b.blocks.iter().sum();
            let own: u64 = b
                .live
                .iter()
                .filter(|(_, kind, _)| kind.own_block())
                .map(|(_, _, bytes)| bytes)
                .sum();
            assert_eq!(
                blocks + own,
                b.reserved,
                "the tally against the heap's own count"
            );
            b.live
        };
        let bytes = |live: &[pool::Live], ty, kind| {
            live.iter()
                .filter(|&&(t, k, _)| (t, k) == (ty, kind))
                .map(|(_, _, bytes)| bytes)
                .sum::<u64>()
        };
        let mp = unsafe {
            be.shared
                .instance
                .get_physical_device_memory_properties(be.shared.physical_device)
        };
        // The memory type a pooled buffer took.
        let type_of = |buf: &VkBuffer| match &buf.backing {
            Backing::Pooled(a, _) => a.memory_type() as usize,
            _ => unreachable!("only pooled buffers are looked up"),
        };
        let check = |what: &str, make: &dyn Fn() -> (VkBuffer, usize, pool::MemKind)| {
            let before = tally();
            let (buf, ty, kind) = make();
            let during = tally();
            assert_eq!(
                bytes(&during, ty, kind) - bytes(&before, ty, kind),
                buf.mem_size,
                "{what}: the tally of {kind:?} in memory type {ty} moves by the buffer's bytes"
            );
            drop(buf);
            assert_eq!(
                bytes(&tally(), ty, kind),
                bytes(&before, ty, kind),
                "{what}: and comes back when it drops"
            );
        };
        for (usage, loc) in [
            (BufferUsage::Activations, Location::GpuOnly),
            (BufferUsage::Staging, Location::CpuToGpu),
            (BufferUsage::Readback, Location::GpuToCpu),
        ] {
            check(&format!("a pooled {usage:?} buffer"), &|| {
                let buf = be.make_alloc(1 << 20, usage).expect("pooled buffer");
                let ty = type_of(&buf);
                (buf, ty, Sub(loc))
            });
        }
        check("an own block", &|| {
            let buf = be
                .make_alloc(DEDICATED_MIN as usize, BufferUsage::Activations)
                .expect("own block");
            let ty = type_of(&buf);
            (buf, ty, Own(Location::GpuOnly))
        });
        for (usage, kind) in [
            (MappedUse::Device, Mapped),
            (MappedUse::Spill, MappedSpill),
            (MappedUse::HostStaging, pool::MemKind::MappedStaging),
        ] {
            check(&format!("a mapped buffer, {usage:?}"), &|| {
                let size = 1 << 20;
                let ci = vk::BufferCreateInfo::default()
                    .size(size as u64)
                    .usage(BUFFER_USAGE)
                    .sharing_mode(vk::SharingMode::EXCLUSIVE);
                let device = &be.shared.device;
                let buffer = unsafe { device.create_buffer(&ci, None) }.expect("create_buffer");
                let req = unsafe { device.get_buffer_memory_requirements(buffer) };
                let ty = (0..mp.memory_type_count)
                    .find(|&t| {
                        req.memory_type_bits & (1 << t) != 0
                            && host_mappable(mp.memory_types[t as usize].property_flags)
                    })
                    .expect("a host-mappable memory type");
                let buf = be
                    .alloc_vram_mapped(buffer, size, &req, ty, usage, false, false)
                    .expect("mapped buffer");
                (buf, ty as usize, kind)
            });
        }
    }

    /// One queue family with the given flags and 64 valid timestamp bits.
    fn queue_family(flags: vk::QueueFlags) -> vk::QueueFamilyProperties {
        vk::QueueFamilyProperties {
            queue_flags: flags,
            timestamp_valid_bits: 64,
            ..Default::default()
        }
    }

    /// The device's families in the order amdgpu enumerates them: the universal family first, the
    /// compute-only one second.
    fn amd_families() -> [vk::QueueFamilyProperties; 2] {
        [
            queue_family(vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE),
            queue_family(vk::QueueFlags::COMPUTE),
        ]
    }

    /// `auto` and `compute` take the compute-only family; `graphics` never does, wherever the
    /// driver lists it.
    #[test]
    fn the_setting_chooses_between_the_two_families() {
        use tuning::QueueFamily::{Auto, Compute, Graphics};
        let amd = amd_families();
        let swapped = [amd[1], amd[0]];
        for setting in [Auto, Compute] {
            assert_eq!(
                VulkanBackend::pick_queue_family(&amd, setting),
                Some((1, QueueOutcome::ComputeOnly)),
                "{setting:?}"
            );
            assert_eq!(
                VulkanBackend::pick_queue_family(&swapped, setting),
                Some((0, QueueOutcome::ComputeOnly)),
                "{setting:?}"
            );
        }
        assert_eq!(
            VulkanBackend::pick_queue_family(&amd, Graphics),
            Some((0, QueueOutcome::GraphicsAsked))
        );
        assert_eq!(
            VulkanBackend::pick_queue_family(&swapped, Graphics),
            Some((1, QueueOutcome::GraphicsAsked))
        );
    }

    /// A device with only the universal family takes it under every setting; only `compute`,
    /// which asked for the other by name, warns.
    #[test]
    fn a_device_without_a_compute_only_family_falls_back() {
        use tuning::QueueFamily::{Auto, Compute, Graphics};
        let families = [queue_family(
            vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE,
        )];
        for setting in [Auto, Compute] {
            assert_eq!(
                VulkanBackend::pick_queue_family(&families, setting),
                Some((0, QueueOutcome::NoComputeFamily)),
                "{setting:?}"
            );
        }
        assert!(!QueueOutcome::NoComputeFamily.warns(Auto));
        assert!(QueueOutcome::NoComputeFamily.warns(Compute));
        assert_eq!(
            VulkanBackend::pick_queue_family(&families, Graphics),
            Some((0, QueueOutcome::GraphicsAsked))
        );
    }

    /// The segment timing, the work bound, the dropped-work check and the per-op profile read
    /// timestamps from the submit queue, so a COMPUTE-only family that writes none is passed over
    /// while the device has a universal family, and the fallback warns under `auto` and `compute`
    /// alike; a second one that does write them is taken. (With no universal family it is the
    /// last resort: `an_untimed_compute_only_family_is_the_last_resort`.)
    #[test]
    fn a_compute_only_family_without_timestamps_is_refused() {
        use tuning::QueueFamily::{Auto, Compute, Graphics};
        let mut families = amd_families();
        families[1].timestamp_valid_bits = 0;
        let mut three = [families[0], families[1], amd_families()[1]];
        for setting in [Auto, Compute] {
            assert_eq!(
                VulkanBackend::pick_queue_family(&families, setting),
                Some((0, QueueOutcome::NoTimestamps)),
                "{setting:?}"
            );
            assert!(QueueOutcome::NoTimestamps.warns(setting), "{setting:?}");
            assert_eq!(
                VulkanBackend::pick_queue_family(&three, setting),
                Some((2, QueueOutcome::ComputeOnly)),
                "{setting:?}"
            );
        }
        // `graphics`, and only compute-only families can compute: the timed one.
        three[0].queue_flags = vk::QueueFlags::GRAPHICS;
        assert_eq!(
            VulkanBackend::pick_queue_family(&three, Graphics),
            Some((2, QueueOutcome::NoUniversalFamily))
        );
        for quiet in [
            QueueOutcome::ComputeOnly,
            QueueOutcome::GraphicsAsked,
            QueueOutcome::NoUniversalFamily,
        ] {
            for setting in [Auto, Compute, Graphics] {
                assert!(!quiet.warns(setting), "{quiet:?} under {setting:?}");
            }
        }
    }

    /// Every outcome, each reached from the one before it. The match has no wildcard, so a new
    /// variant does not compile until it is given a place in the chain.
    fn every_queue_outcome() -> Vec<QueueOutcome> {
        use QueueOutcome::*;
        let next = |o: &QueueOutcome| match o {
            ComputeOnly => Some(GraphicsAsked),
            GraphicsAsked => Some(NoUniversalFamily),
            NoUniversalFamily => Some(NoComputeFamily),
            NoComputeFamily => Some(NoTimestamps),
            NoTimestamps => Some(OnlyUntimed),
            OnlyUntimed => None,
        };
        std::iter::successors(Some(ComputeOnly), next).collect()
    }

    /// The reason printed beside the picked family describes that family and that device: over
    /// every ordered choice of up to three families out of every kind, and every setting, the
    /// outcome's family kind is the picked family's, its words start with that kind, and what
    /// the outcome says about the device (which kinds of family it has, which write timestamps)
    /// holds for the family list. Every outcome is reached.
    #[test]
    fn the_reason_describes_the_family_that_was_picked() {
        use tuning::QueueFamily::Graphics;
        let can_compute =
            |p: &vk::QueueFamilyProperties| p.queue_flags.contains(vk::QueueFlags::COMPUTE);
        let is_universal = |p: &vk::QueueFamilyProperties| {
            can_compute(p) && p.queue_flags.contains(vk::QueueFlags::GRAPHICS)
        };
        let is_compute_only = |p: &vk::QueueFamilyProperties| can_compute(p) && !is_universal(p);
        let is_timed = |p: &vk::QueueFamilyProperties| p.timestamp_valid_bits > 0;
        let kinds: Vec<vk::QueueFamilyProperties> = [
            vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE,
            vk::QueueFlags::COMPUTE,
            vk::QueueFlags::GRAPHICS,
            vk::QueueFlags::TRANSFER,
        ]
        .into_iter()
        .flat_map(|flags| {
            let timed = queue_family(flags);
            let untimed = vk::QueueFamilyProperties {
                timestamp_valid_bits: 0,
                ..timed
            };
            [timed, untimed]
        })
        .collect();
        let mut devices: Vec<Vec<vk::QueueFamilyProperties>> = Vec::new();
        for a in &kinds {
            devices.push(vec![*a]);
            for b in &kinds {
                devices.push(vec![*a, *b]);
                for c in &kinds {
                    devices.push(vec![*a, *b, *c]);
                }
            }
        }
        let mut reached = Vec::new();
        for families in &devices {
            let has_universal = families.iter().any(is_universal);
            let has_compute_only = families.iter().any(is_compute_only);
            let has_timed_compute_only = families.iter().any(|p| is_compute_only(p) && is_timed(p));
            for (_, setting) in tuning::QueueFamily::ALL {
                let Some((i, outcome)) = VulkanBackend::pick_queue_family(families, setting) else {
                    assert!(
                        !families.iter().any(can_compute),
                        "{setting:?} on {families:?}"
                    );
                    continue;
                };
                let picked = &families[i as usize];
                let what = format!("{setting:?} on {families:?}: family {i}, {outcome:?}");
                assert!(can_compute(picked), "{what}");
                assert_eq!(outcome.takes_universal(), is_universal(picked), "{what}");
                let reason = outcome.reason();
                let kind = if is_universal(picked) {
                    "the universal family"
                } else {
                    "a compute-only family"
                };
                assert!(reason.starts_with(kind), "{what}: {reason}");
                // What each outcome says about the setting and the device, held to both.
                let graphics = setting == Graphics;
                let holds = match outcome {
                    QueueOutcome::ComputeOnly => !graphics && is_timed(picked),
                    QueueOutcome::GraphicsAsked => graphics,
                    QueueOutcome::NoUniversalFamily => graphics && !has_universal,
                    QueueOutcome::NoComputeFamily => !graphics && !has_compute_only,
                    QueueOutcome::NoTimestamps => {
                        !graphics && has_compute_only && !has_timed_compute_only
                    }
                    QueueOutcome::OnlyUntimed => {
                        !graphics
                            && !is_timed(picked)
                            && !families.iter().any(|p| can_compute(p) && is_timed(p))
                    }
                };
                assert!(holds, "{what}: {reason}");
                if !reached.contains(&outcome) {
                    reached.push(outcome);
                }
            }
        }
        for outcome in every_queue_outcome() {
            assert!(reached.contains(&outcome), "{outcome:?} was never reached");
        }
    }

    /// A device whose only families that can compute are COMPUTE-only without timestamps takes
    /// one as the last resort: `auto` and `compute` warn, `graphics` does not.
    #[test]
    fn an_untimed_compute_only_family_is_the_last_resort() {
        use tuning::QueueFamily::{Auto, Compute, Graphics};
        let mut families = [
            queue_family(vk::QueueFlags::GRAPHICS),
            queue_family(vk::QueueFlags::COMPUTE),
        ];
        families[1].timestamp_valid_bits = 0;
        for setting in [Auto, Compute] {
            assert_eq!(
                VulkanBackend::pick_queue_family(&families, setting),
                Some((1, QueueOutcome::OnlyUntimed)),
                "{setting:?}"
            );
            assert!(QueueOutcome::OnlyUntimed.warns(setting), "{setting:?}");
        }
        assert_eq!(
            VulkanBackend::pick_queue_family(&families, Graphics),
            Some((1, QueueOutcome::NoUniversalFamily))
        );
        assert!(!QueueOutcome::NoUniversalFamily.warns(Graphics));
    }

    #[test]
    fn a_family_that_cannot_compute_is_never_picked() {
        let families = [
            queue_family(vk::QueueFlags::GRAPHICS),
            queue_family(vk::QueueFlags::TRANSFER),
        ];
        for (_, setting) in tuning::QueueFamily::ALL {
            assert_eq!(VulkanBackend::pick_queue_family(&families, setting), None);
        }
    }

    /// A `Buffer` impl that is NOT a `VkBuffer` — stands in for what the multi-backend paths can
    /// actually hand a Vulkan op (another backend's buffer, or a `TpBuffer`/`EpBuffer` wrapper).
    struct ForeignBuffer {
        size: usize,
    }
    impl Buffer for ForeignBuffer {
        fn len_bytes(&self) -> usize {
            self.size
        }
        fn as_any(&self) -> &dyn std::any::Any {
            self
        }
    }

    /// `as_vk_buf` must REJECT a buffer this backend did not allocate. Before the checked downcast
    /// it reinterpreted any `&dyn Buffer`'s data pointer as a `VkBuffer` — a foreign struct's
    /// leading bytes became a `vk::Buffer` handle and offsets, which then went to the driver. Since
    /// `infr multi` hosts several backends in one process (and the MTP draft path can mix them),
    /// this is a reachable mis-route, and it must be an `Error::Backend` rather than memory
    /// corruption. Needs no GPU: the downcast is pure type identity.
    #[test]
    fn as_vk_buf_rejects_a_foreign_buffer() {
        let foreign = ForeignBuffer { size: 4096 };
        let err = as_vk_buf(&foreign).map(|_| ());
        match err {
            Err(e) => {
                let msg = e.to_string();
                assert!(
                    msg.contains("not allocated by this VulkanBackend") && msg.contains("4096"),
                    "error should say the buffer is foreign and report what it could see: {msg}"
                );
            }
            Ok(()) => panic!("a non-VkBuffer must not downcast to &VkBuffer"),
        }
    }

    /// One entry per physical GPU: a repeated UUID is the same card seen through a second ICD
    /// (two AMD driver packages listed each GPU twice on the Windows dev box), so only its first
    /// entry keeps an index. An entry with no UUID is never treated as a duplicate.
    #[test]
    fn distinct_devices_drops_repeated_uuids() {
        let (a, b) = (Some([1u8; vk::UUID_SIZE]), Some([2u8; vk::UUID_SIZE]));
        // The dev box: dGPU, dGPU, iGPU, iGPU.
        assert_eq!(distinct_devices(&[a, a, b, b]), vec![0, 2]);
        // Order is kept, and the first of each UUID wins wherever its twin sits.
        assert_eq!(distinct_devices(&[b, a, b]), vec![0, 1]);
        assert_eq!(distinct_devices(&[None, None, a]), vec![0, 1, 2]);
        assert_eq!(distinct_devices(&[]), Vec::<usize>::new());
    }

    /// Finding #2: the device-local zero-init fill must cover the WHOLE logical extent, not the old
    /// `size / 4 * 4` truncation that left the trailing 1-3 bytes of a non-multiple-of-4 buffer
    /// holding recycled VRAM. `fill_span` rounds UP to the 4-byte multiple `vkCmdFillBuffer` needs,
    /// and the buffer is CREATED at that same span so the fill stays in-bounds.
    #[test]
    fn fill_span_covers_the_whole_buffer() {
        // 4-aligned sizes are unchanged (identity) — every current tensor, so the fill is
        // byte-for-byte what it was.
        for aligned in [0usize, 4, 8, 64, 4096] {
            assert_eq!(
                fill_span(aligned),
                aligned as u64,
                "4-aligned size is identity"
            );
        }
        // Non-multiple-of-4 sizes round UP and FULLY cover the logical extent (never truncate).
        for size in [1usize, 2, 3, 5, 6, 7, 13, 4095] {
            let span = fill_span(size);
            assert!(
                span >= size as u64,
                "fill must reach the last byte of size {size}"
            );
            assert!(
                span - size as u64 <= 3,
                "rounds up by at most 3 bytes (size {size})"
            );
            assert_eq!(
                span % 4,
                0,
                "vkCmdFillBuffer size must be a 4-byte multiple"
            );
            // The key regression guard: the OLD truncation would drop the tail.
            assert!(
                span > (size / 4 * 4) as u64,
                "must not truncate the tail of size {size}"
            );
        }
    }

    /// A device missing a feature the kernels need without fallback is refused with the feature
    /// named, and a device with both is accepted.
    #[test]
    fn required_features_are_named_when_missing() {
        assert!(check_required_features(true, true).is_ok());
        for (int8, full_sg, name) in [
            (false, true, "shaderInt8"),
            (true, false, "computeFullSubgroups"),
        ] {
            let msg = check_required_features(int8, full_sg)
                .expect_err("a missing required feature must refuse the device")
                .to_string();
            assert!(msg.contains(name), "error does not name {name}: {msg}");
        }
    }

    /// A buffer the recorder binds whole must fit `maxStorageBufferRange`, so creation refuses a
    /// bigger one with an error rather than leaving the bind to exceed the limit. Weights live in
    /// the arena and are bound by sub-range, and a staging buffer may be a copy-only ring larger
    /// than any binding, so neither is held to it. The limit is lowered on this test's thread
    /// only, since no device here reports one a buffer can exceed.
    #[test]
    #[ignore = "requires a Vulkan GPU"]
    fn buffers_bound_whole_are_refused_past_the_storage_range() {
        let Some(be_) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
            return; // no GPU — self-skip
        };
        const LIMIT: usize = 1 << 20;
        TEST_BIND_LIMIT.with(|l| l.set(Some(LIMIT as u64)));
        assert!(be_.alloc(LIMIT, BufferUsage::Activations).is_ok());
        for usage in [BufferUsage::Activations, BufferUsage::KvCache] {
            let err = match be_.alloc(LIMIT + 4, usage) {
                Ok(_) => panic!("{usage:?}: a buffer past maxStorageBufferRange must be refused"),
                Err(e) => e.to_string(),
            };
            assert!(err.contains("maxStorageBufferRange"), "{usage:?}: {err}");
        }
        for usage in [
            BufferUsage::Weights,
            BufferUsage::Staging,
            BufferUsage::Readback,
        ] {
            assert!(be_.alloc(2 * LIMIT, usage).is_ok(), "{usage:?}");
        }
        TEST_BIND_LIMIT.with(|l| l.set(None));
    }

    /// The host reads and writes mappings without flushing or invalidating them, so only memory
    /// both host-visible and host-coherent counts as mappable.
    #[test]
    fn host_mappable_memory_is_host_visible_and_coherent() {
        use vk::MemoryPropertyFlags as F;
        let cases = [
            (F::HOST_VISIBLE | F::HOST_COHERENT, true),
            (F::HOST_VISIBLE | F::HOST_COHERENT | F::HOST_CACHED, true),
            (F::DEVICE_LOCAL | F::HOST_VISIBLE | F::HOST_COHERENT, true),
            (F::HOST_VISIBLE, false),
            (F::HOST_VISIBLE | F::HOST_CACHED, false),
            (F::DEVICE_LOCAL | F::HOST_VISIBLE, false),
            (F::HOST_COHERENT, false),
            (F::DEVICE_LOCAL, false),
        ];
        for (flags, want) in cases {
            assert_eq!(host_mappable(flags), want, "{flags:?}");
            assert_eq!(
                check_host_mappable("probe", flags).is_ok(),
                want,
                "{flags:?}"
            );
        }
        let err = check_host_mappable("staging", F::HOST_VISIBLE | F::HOST_CACHED)
            .expect_err("a non-coherent type must be refused")
            .to_string();
        assert!(
            err.contains("staging") && err.contains("HOST_CACHED"),
            "the refusal names the allocation and the memory's flags: {err}"
        );
    }

    /// The overflow and KV-overflow placements map their memory, so their type search passes over
    /// a host-visible type that is not coherent, even when it comes first.
    #[test]
    fn overflow_type_skips_non_coherent_host_memory() {
        use vk::MemoryPropertyFlags as F;
        let mut mp = vk::PhysicalDeviceMemoryProperties {
            memory_type_count: 3,
            memory_heap_count: 2,
            ..Default::default()
        };
        mp.memory_heaps[0].flags = vk::MemoryHeapFlags::DEVICE_LOCAL;
        mp.memory_heaps[0].size = 1 << 30;
        mp.memory_heaps[1].size = 1 << 30;
        mp.memory_types[0] = vk::MemoryType {
            property_flags: F::DEVICE_LOCAL,
            heap_index: 0,
        };
        mp.memory_types[1] = vk::MemoryType {
            property_flags: F::HOST_VISIBLE | F::HOST_CACHED,
            heap_index: 1,
        };
        mp.memory_types[2] = vk::MemoryType {
            property_flags: F::HOST_VISIBLE | F::HOST_COHERENT,
            heap_index: 1,
        };
        assert_eq!(probe_uma_overflow_type(&mp), Some(2));
        mp.memory_type_count = 2;
        assert_eq!(probe_uma_overflow_type(&mp), None);
    }

    /// Every command buffer whose writes the host reads ends through `end_for_host`, so a host
    /// read after its wait sees what the GPU wrote. No test can watch the missing dependency fail
    /// on the AMD drivers here, so this holds the rule in the source: a raw `end_command_buffer`
    /// call, in any spelling (`device.end_command_buffer(..)`,
    /// `ash::Device::end_command_buffer(..)`, `(device.fp_v1_0().end_command_buffer)(..)`, a call
    /// split after the method name), is allowed only in the functions listed, where the host reads
    /// nothing back.
    #[test]
    fn submitted_command_buffers_end_with_the_host_read_dependency() {
        // Split so this file's own copy of it is not counted.
        const METHOD: &str = concat!("end_command", "_buffer");
        // Whether a source line calls the method: `.end_command_buffer(` or a path call
        // (`ash::Device::end_command_buffer(`) with any whitespace before the parenthesis, the raw
        // function pointer (`(device.fp_v1_0().end_command_buffer)(..)`), or the name ending a
        // line that continues with it.
        fn calls(line: &str) -> bool {
            let code = line.split("//").next().unwrap_or("");
            code.match_indices(METHOD).any(|(i, _)| {
                (code[..i].ends_with('.') || code[..i].ends_with("::"))
                    && code[i + METHOD.len()..]
                        .trim_start()
                        .chars()
                        .next()
                        .is_none_or(|c| c == '(' || c == ')')
            })
        }
        let m = METHOD;
        assert!(calls(&format!(
            "        unsafe {{ ash::Device::{m}(device, cmd) }}"
        )));
        assert!(calls(&format!(
            "    unsafe {{ (device.fp_v1_0().{m})(cmd) }};"
        )));
        assert!(calls(&format!("            .{m} (cmd)")));
        assert!(calls(&format!("            .{m}")));
        assert!(!calls(&format!("        // device.{m}(cmd)")));
        assert!(!calls(&format!(
            "        be(format!(\"staging ring {m}: {{e}}\"))"
        )));
        // (file under `src/`, enclosing function, why a raw end is right there)
        let allowed: &[(&str, &str, &str)] = &[
            ("lib.rs", "end_for_host", "the helper itself"),
            (
                "lib.rs",
                "upload_staged_ring",
                "host-to-device weight copies; the host reads nothing back",
            ),
            (
                "recorder.rs",
                "discard",
                "a recording abandoned unsubmitted",
            ),
            (
                "tp_sem.rs",
                "tp_record_copies",
                "device-to-device copies between peers, never read by the host",
            ),
        ];
        fn sources(dir: &std::path::Path, out: &mut Vec<std::path::PathBuf>) {
            for e in std::fs::read_dir(dir).expect("read src") {
                let p = e.expect("dir entry").path();
                if p.is_dir() {
                    sources(&p, out);
                } else if p.extension().is_some_and(|x| x == "rs") {
                    out.push(p);
                }
            }
        }
        // The name of the nearest `fn` declared on or above `lines[at]`.
        fn enclosing_fn(lines: &[&str], at: usize) -> String {
            lines[..=at]
                .iter()
                .rev()
                .find_map(|l| {
                    let rest = l.split("fn ").nth(1)?;
                    let code = l.split("//").next().unwrap_or("");
                    code.contains("fn ").then(|| {
                        rest.chars()
                            .take_while(|c| c.is_alphanumeric() || *c == '_')
                            .collect::<String>()
                    })
                })
                .unwrap_or_default()
        }
        let src = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
        let mut files = Vec::new();
        sources(&src, &mut files);
        assert!(files.len() > 10, "found the crate's sources under {src:?}");
        let mut found = Vec::new();
        for f in &files {
            let text = std::fs::read_to_string(f).expect("read source");
            let lines: Vec<&str> = text.lines().collect();
            let rel = f
                .strip_prefix(&src)
                .unwrap()
                .to_string_lossy()
                .replace('\\', "/");
            for (i, l) in lines.iter().enumerate() {
                if calls(l) {
                    found.push((rel.clone(), enclosing_fn(&lines, i)));
                }
            }
        }
        for (file, func) in &found {
            assert!(
                allowed.iter().any(|(f, n, _)| f == file && n == func),
                "{file}: `{func}` ends a command buffer without end_for_host; end one whose \
                 writes the host reads with end_for_host, or list the site here with its reason"
            );
        }
        for (file, func, _) in allowed {
            assert_eq!(
                found.iter().filter(|(f, n)| f == file && n == func).count(),
                1,
                "{file}: `{func}` should hold exactly one raw end"
            );
        }
    }

    /// A recorder opened inside a weight-load scope waits for the staging ring's copies still in
    /// flight, so nothing it records can run before a weight it reads has landed.
    #[test]
    #[ignore = "requires a Vulkan GPU"]
    fn a_recorder_in_a_load_scope_waits_for_staged_uploads() {
        let Some(be_) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
            return; // no GPU — self-skip
        };
        let bytes: Vec<u8> = (0..RING_SLOT_BYTES + 4096)
            .map(|i| (i % 251) as u8)
            .collect();
        let dst = be_.alloc(bytes.len(), BufferUsage::Activations).unwrap();
        assert!(
            as_vk_buf(dst.as_ref()).unwrap().mapped_ptr().is_none(),
            "an Activations buffer is filled by a copy, not through a mapping"
        );
        let scope = be_.weight_progress_scope(None);
        be_.upload(dst.as_ref(), &bytes).unwrap();
        assert!(
            be_.shared.staging_ring_busy(),
            "the upload went through the staging ring and was not waited for"
        );
        let rec = be_.recorder().unwrap();
        assert!(
            !be_.shared.staging_ring_busy(),
            "opening a recorder waits for the ring's copies"
        );
        rec.discard().unwrap();
        drop(scope);
        let mut back = vec![0u8; bytes.len()];
        be_.download(dst.as_ref(), &mut back).unwrap();
        assert!(back == bytes, "the staged upload landed");
    }

    /// `tp_record_copies` builds `vkCmdCopyBuffer` regions from caller byte counts; one that runs
    /// past either buffer must be refused before anything is recorded or submitted.
    #[test]
    #[ignore = "requires a Vulkan GPU"]
    fn tp_copies_reject_out_of_bounds_extents() {
        let Some(be_) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
            return; // no GPU — self-skip
        };
        let small = be_.alloc(256, BufferUsage::Activations).unwrap();
        let big = be_.alloc(1024, BufferUsage::Activations).unwrap();
        // Source too short first, so a missing check only over-reads on the red run.
        let err = be_
            .p2p_gather_copy(small.as_ref(), big.as_ref(), 512)
            .expect_err("a copy reading past its source must be refused");
        assert!(
            err.to_string()
                .contains("512 bytes out of a 256-byte buffer"),
            "{err}"
        );
        let err = be_
            .p2p_gather_copy(big.as_ref(), small.as_ref(), 512)
            .expect_err("a copy writing past its destination must be refused");
        assert!(
            err.to_string().contains("512 bytes into a 256-byte buffer"),
            "{err}"
        );
    }

    /// The transfer bounds guard shared by `upload`/`download`/`copy_buffer` (no GPU needed — this
    /// is why the check is a free function over two `usize`s instead of inline in each method).
    ///
    /// `download` used to have NO guard at all: it `copy_nonoverlapping`'d `dst.len()` bytes out of
    /// the source's mapping, so an oversize host slice read past the end of the buffer. `copy_buffer`
    /// checked neither side. The boundary that matters is `bytes == size` — a full-buffer transfer is
    /// legal and every real caller sits exactly there.
    #[test]
    fn check_extent_rejects_only_out_of_bounds_transfers() {
        // In-bounds, including the exact-fit and empty edges: never an error.
        for bytes in [0usize, 1, 31, 32] {
            assert!(
                check_extent("download", "out of", bytes, 32).is_ok(),
                "{bytes} bytes out of a 32-byte buffer is in bounds"
            );
        }
        // One past the end, and the pathological ask.
        assert!(check_extent("download", "out of", 33, 32).is_err());
        assert!(check_extent("copy_buffer", "into", usize::MAX, 32).is_err());
        // A zero-length buffer accepts only a zero-length transfer.
        assert!(check_extent("upload", "into", 0, 0).is_ok());
        assert!(check_extent("upload", "into", 1, 0).is_err());
        // The message keeps `upload`'s long-standing wording (it is the template the other two
        // callers were written to match), so a failure reads the same whichever path raised it.
        let msg = check_extent("upload", "into", 64, 32)
            .unwrap_err()
            .to_string();
        assert!(
            msg.contains("upload: 64 bytes into a 32-byte buffer"),
            "unexpected message: {msg}"
        );
    }

    /// `INFR_DEV` index resolution (no GPU needed). Now the SINGLE device-selection env, it can hold
    /// `metal`/`cpu` — the Vulkan reader must TOLERATE those (fall back to the discrete default,
    /// `None`) rather than hard-erroring — while still hard-erroring on an out-of-range/garbage
    /// Vulkan index (typo protection preserved).
    #[test]
    fn infr_dev_index_tolerates_non_vulkan_specs() {
        // Unset / empty → discrete default.
        assert_eq!(resolve_infr_dev_index(None).unwrap(), None);
        assert_eq!(resolve_infr_dev_index(Some("")).unwrap(), None);
        assert_eq!(resolve_infr_dev_index(Some("  ")).unwrap(), None);
        // metal / cpu (case-insensitive) → tolerated, discrete default (NOT an error).
        assert_eq!(resolve_infr_dev_index(Some("metal")).unwrap(), None);
        assert_eq!(resolve_infr_dev_index(Some("cpu")).unwrap(), None);
        assert_eq!(resolve_infr_dev_index(Some("Metal")).unwrap(), None);
        assert_eq!(resolve_infr_dev_index(Some("CPU")).unwrap(), None);
        // Valid Vulkan indices (VulkanN / bare N), case-insensitive.
        assert_eq!(resolve_infr_dev_index(Some("Vulkan0")).unwrap(), Some(0));
        assert_eq!(resolve_infr_dev_index(Some("vulkan1")).unwrap(), Some(1));
        assert_eq!(resolve_infr_dev_index(Some("1")).unwrap(), Some(1));
        // Unparseable Vulkan spec → HARD ERROR.
        assert!(resolve_infr_dev_index(Some("VulkanX")).is_err());
        // Out-of-range → HARD ERROR (typo protection), against the listing it is matched with.
        let ids = [gpu(DISCRETE, 1, "A"), gpu(DISCRETE, 2, "B")];
        let err = resolve_device(Some(99), &ids, &ids, "INFR_DEV/--dev `Vulkan99`")
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("no such Vulkan device") && err.contains("Vulkan1=B"),
            "{err}"
        );
    }

    /// A `Config` built as a VALUE reaches `pick_device`: `device.dev` is threaded in
    /// as a parameter, so the two consumers of the one raw string (`infr-cli`'s `parse_dev_spec`
    /// and this crate's index resolver) each keep their own parse and neither reads the
    /// environment. No GPU needed — this pins the plumbing, `dev_from_config_selects_the_device`
    /// below pins the effect.
    #[test]
    fn config_device_dev_feeds_the_index_resolver() {
        let spec = |v: Option<&str>| {
            let mut cfg = Config::default();
            cfg.device.dev = v.map(str::to_string);
            resolve_infr_dev_index(cfg.device.dev.as_deref())
        };
        assert_eq!(spec(None).unwrap(), None, "unset ⇒ the discrete default");
        assert_eq!(spec(Some("Vulkan1")).unwrap(), Some(1));
        assert_eq!(
            spec(Some("metal")).unwrap(),
            None,
            "tolerated, not an error"
        );
        assert!(spec(Some("VulkanX")).is_err(), "typo protection preserved");
    }

    /// Backends built one after another get the one value `init_once` created first: the shared
    /// instance is created once per process, not once per backend.
    #[test]
    fn init_once_creates_once_for_sequential_callers() {
        let (cell, creating) = (OnceLock::new(), Mutex::new(()));
        let calls = AtomicUsize::new(0);
        let first: *const usize =
            init_once(
                &cell,
                &creating,
                || Ok(calls.fetch_add(1, Ordering::SeqCst)),
            )
            .unwrap();
        for _ in 0..30 {
            let again = init_once(
                &cell,
                &creating,
                || Ok(calls.fetch_add(1, Ordering::SeqCst)),
            );
            assert!(std::ptr::eq(again.unwrap(), first));
        }
        assert_eq!(calls.load(Ordering::SeqCst), 1);
    }

    /// Backends built at once on several threads still create it once, and all get that one.
    #[test]
    fn init_once_creates_once_for_concurrent_callers() {
        const THREADS: usize = 8;
        let (cell, creating) = (OnceLock::new(), Mutex::new(()));
        let calls = AtomicUsize::new(0);
        let start = std::sync::Barrier::new(THREADS);
        let got: Vec<usize> = std::thread::scope(|s| {
            let handles: Vec<_> = (0..THREADS)
                .map(|_| {
                    s.spawn(|| {
                        start.wait();
                        let v = init_once(&cell, &creating, || {
                            // Long enough for every thread to reach the cell while it is empty.
                            std::thread::sleep(std::time::Duration::from_millis(50));
                            Ok(calls.fetch_add(1, Ordering::SeqCst))
                        })
                        .unwrap();
                        v as *const usize as usize
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        assert!(got.iter().all(|&p| p == got[0]), "{got:?}");
    }

    /// A failed creation (no loader, no driver) is not kept: the next caller creates again.
    #[test]
    fn init_once_does_not_keep_a_failure() {
        let (cell, creating) = (OnceLock::new(), Mutex::new(()));
        let failed: Result<&u32> = init_once(&cell, &creating, || Err(be("no driver")));
        assert!(failed.is_err());
        assert!(cell.get().is_none());
        assert_eq!(*init_once(&cell, &creating, || Ok(7)).unwrap(), 7);
        assert_eq!(*init_once(&cell, &creating, || Ok(8)).unwrap(), 7);
    }

    /// The crate creates one `VkInstance` and never destroys it or an instance-level child object
    /// (see `SharedVk`): a second creation would bring back an instance per backend, and a
    /// destruction would free the instance under every live backend, or need the lock it is
    /// shared without. A text scan of the crate's `src/`: a destroy function's name anywhere (a
    /// call, a path such as `Instance::name` passed as a value, or the raw function-table field)
    /// fails it, and so does the creation function's name anywhere but the one call and the line
    /// holding its error text. It cannot see a name built by a macro, nor anything outside
    /// `src/`. The names are assembled at run time, so this test does not match itself.
    ///
    /// GPU-free tests cover `init_once` and this scan, not that `shared_vk` reaches the instance
    /// through `init_once`; only the ignored GPU test `many_backends_keep_their_device` covers that
    /// wiring.
    #[test]
    fn the_shared_instance_is_never_destroyed() {
        fn rust_files(dir: &std::path::Path, out: &mut Vec<std::path::PathBuf>) {
            for entry in std::fs::read_dir(dir).expect("read src dir") {
                let path = entry.expect("dir entry").path();
                if path.is_dir() {
                    rust_files(&path, out);
                } else if path.extension().is_some_and(|e| e == "rs") {
                    out.push(path);
                }
            }
        }
        let src = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
        let mut files = Vec::new();
        rust_files(&src, &mut files);
        assert!(
            files.iter().any(|f| f.ends_with("lib.rs")),
            "scanned no lib.rs under {}",
            src.display()
        );
        let lines_where = |is_hit: &dyn Fn(&str) -> bool| -> Vec<String> {
            let mut hits = Vec::new();
            for f in &files {
                let text = std::fs::read_to_string(f).expect("read source");
                for (n, line) in text.lines().enumerate() {
                    if is_hit(line) {
                        hits.push(format!("{}:{}", f.display(), n + 1));
                    }
                }
            }
            hits
        };
        let name = |verb: &str, what: &str| format!("{verb}_{what}");
        let create = name("create", "instance");
        let (call, error_text) = (format!("{create}("), format!("\"{create}: "));
        let created = lines_where(&|l| l.contains(&call));
        assert_eq!(
            created.len(),
            1,
            "one instance creation, in `create_shared_vk`: {created:?}"
        );
        // Any other mention: the function table's field (`fp_v1_0().name`), a path used as a value.
        let stray =
            lines_where(&|l| l.contains(&create) && !l.contains(&call) && !l.contains(&error_text));
        assert!(stray.is_empty(), "{create}: {stray:?}");
        for what in [
            "instance",
            "debug_utils_messenger",
            "debug_report_callback",
            "surface",
        ] {
            let destroy = name("destroy", what);
            let hits = lines_where(&|l| l.contains(&destroy));
            assert!(hits.is_empty(), "{destroy}: {hits:?}");
        }
    }

    const DISCRETE: vk::PhysicalDeviceType = vk::PhysicalDeviceType::DISCRETE_GPU;
    const INTEGRATED: vk::PhysicalDeviceType = vk::PhysicalDeviceType::INTEGRATED_GPU;
    const CPU: vk::PhysicalDeviceType = vk::PhysicalDeviceType::CPU;

    /// A listed device of class `kind` whose UUID is `tag` repeated.
    fn gpu(kind: vk::PhysicalDeviceType, tag: u8, name: &str) -> DeviceId {
        DeviceId {
            kind,
            uuid: Some([tag; vk::UUID_SIZE]),
            name: name.into(),
        }
    }

    /// A CPU device (llvmpipe) takes no `VulkanN` index, wherever the loader puts it, and the
    /// UUID dedupe still applies to what is left. The laptop this was found on enumerates
    /// Intel iGPU, llvmpipe, MX550; llama.cpp lists only the two GPUs.
    #[test]
    fn listed_devices_leave_out_cpu_devices() {
        let (igpu, cpu, dgpu) = (
            gpu(INTEGRATED, 1, "Intel"),
            gpu(CPU, 2, "llvmpipe"),
            gpu(DISCRETE, 3, "MX550"),
        );
        let raw = [igpu.clone(), cpu.clone(), dgpu.clone()];
        assert_eq!(listed_devices(&raw), vec![0, 2]);
        assert_eq!(
            listed_devices(std::slice::from_ref(&cpu)),
            Vec::<usize>::new()
        );
        // The dedupe runs over the GPUs: a repeated GPU UUID is still dropped.
        assert_eq!(listed_devices(&[cpu, dgpu.clone(), igpu, dgpu]), vec![1, 2]);
    }

    /// A snapshot device that has since dropped out of the enumeration is an error naming it —
    /// never the device that slid into its position (on the laptop, llvmpipe took `Vulkan1` when
    /// the MX550 vanished). Covers an index request and the discrete default.
    #[test]
    fn a_snapshot_device_that_vanished_is_an_error() {
        let snap = [gpu(INTEGRATED, 1, "Intel"), gpu(DISCRETE, 3, "MX550")];
        let later = [gpu(INTEGRATED, 1, "Intel"), gpu(INTEGRATED, 4, "Other")];
        for req in [Some(1), None] {
            assert_eq!(resolve_device(req, &snap, &snap, "r").unwrap(), (1, 1));
            let err = resolve_device(req, &snap, &later, "r")
                .unwrap_err()
                .to_string();
            assert!(
                err.contains("MX550")
                    && err.contains(&"03".repeat(vk::UUID_SIZE))
                    && err.contains("no longer enumerated"),
                "{err}"
            );
        }
    }

    /// Two indices never alias one GPU. With `[A, B, C]` first seen, `B` bound as `Vulkan1`, and
    /// then `A` dropping out, `Vulkan0` must fail rather than take position 0, which is `B` now:
    /// the multi-device paths (`infr multi`, the pipeline and expert-parallel backends) would
    /// otherwise put two "devices" on one GPU.
    #[test]
    fn an_index_never_aliases_another_snapshot_device() {
        let (a, b, c) = (
            gpu(DISCRETE, 1, "A"),
            gpu(DISCRETE, 2, "B"),
            gpu(DISCRETE, 3, "C"),
        );
        let snap = [a, b.clone(), c.clone()];
        let later = [b, c];
        assert_eq!(resolve_device(Some(1), &snap, &later, "r").unwrap(), (1, 0));
        let err = resolve_device(Some(0), &snap, &later, "r")
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("no longer enumerated") && err.contains(" A "),
            "{err}"
        );
        assert_eq!(resolve_device(Some(2), &snap, &later, "r").unwrap(), (2, 1));
        // Past the snapshot is no such device, even where today's listing is longer.
        let err = resolve_device(Some(3), &snap, &snap, "r")
            .unwrap_err()
            .to_string();
        assert!(err.contains("no such Vulkan device"), "{err}");
    }

    /// The normal case: a snapshot device is found by UUID wherever it now sits.
    #[test]
    fn a_snapshot_device_is_found_after_a_reorder() {
        let (a, b) = (gpu(INTEGRATED, 1, "Intel"), gpu(DISCRETE, 3, "MX550"));
        let snap = [a.clone(), b.clone()];
        let reordered = [b, a];
        assert_eq!(
            resolve_device(Some(0), &snap, &reordered, "r").unwrap(),
            (0, 1)
        );
        assert_eq!(
            resolve_device(Some(1), &snap, &reordered, "r").unwrap(),
            (1, 0)
        );
        assert_eq!(
            resolve_device(None, &snap, &reordered, "r").unwrap(),
            (1, 0)
        );
    }

    /// A device without a UUID keeps its position only while the same kind of device (no UUID,
    /// same class and name) is still there. Snapshot `[X, A]` with today's `[A]` must not make
    /// `Vulkan0` a second name for `A`, and another UUID-less device in its place is not it either.
    #[test]
    fn a_device_without_a_uuid_never_aliases_another() {
        let anon = |name: &str| DeviceId {
            uuid: None,
            ..gpu(DISCRETE, 0, name)
        };
        let a = gpu(DISCRETE, 1, "A");
        let snap = [anon("X"), a.clone()];
        assert_eq!(resolve_device(Some(0), &snap, &snap, "r").unwrap(), (0, 0));
        let later = [a.clone()];
        let err = resolve_device(Some(0), &snap, &later, "r")
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("X (no UUID, position 0) is no longer enumerated"),
            "{err}"
        );
        assert_eq!(resolve_device(Some(1), &snap, &later, "r").unwrap(), (1, 0));
        assert!(resolve_device(Some(0), &snap, &[anon("Y"), a], "r").is_err());
    }

    /// A process whose GPUs have all gone gets the error naming the device it had, not the
    /// generic "no devices" one, which the bench harness turns into a skip; only a process that
    /// never listed a GPU gets that.
    #[test]
    fn an_empty_listing_after_the_snapshot_names_the_gone_device() {
        let cell = OnceLock::new();
        let none: [DeviceId; 0] = [];
        let msg = |r: Result<(usize, usize)>| r.unwrap_err().to_string();
        let never = msg(VulkanBackend::pick_device(&cell, &none, None, None));
        assert!(never.ends_with("no Vulkan physical devices"), "{never}");
        let gpu0 = gpu(DISCRETE, 3, "MX550");
        VulkanBackend::pick_device(&cell, std::slice::from_ref(&gpu0), None, None).unwrap();
        for (explicit, spec) in [(None, None), (None, Some("Vulkan0")), (Some(0), None)] {
            let gone = msg(VulkanBackend::pick_device(&cell, &none, explicit, spec));
            assert!(
                gone.contains("the selected Vulkan device MX550")
                    && gone.contains("no longer enumerated"),
                "{gone}"
            );
        }
    }

    /// What a listing reports once a snapshot exists: snapshot indices, stable after a dropout.
    /// The gone device is left out and its index is not reused, so each index shown is one
    /// `--dev` and `new_on` bind to the same device.
    #[test]
    fn listing_indices_stay_stable_after_a_dropout() {
        let (a, b, c) = (
            gpu(DISCRETE, 1, "A"),
            gpu(DISCRETE, 2, "B"),
            gpu(DISCRETE, 3, "C"),
        );
        let snap = [a.clone(), b.clone(), c.clone()];
        assert_eq!(
            snapshot_positions(&snap, &snap),
            vec![(0, 0), (1, 1), (2, 2)]
        );
        assert_eq!(
            snapshot_positions(&snap, &[b.clone(), c.clone()]),
            vec![(1, 0), (2, 1)]
        );
        // A device the snapshot never saw takes no index.
        let d = gpu(DISCRETE, 4, "D");
        assert_eq!(snapshot_positions(&snap, &[d, c, b]), vec![(1, 2), (2, 1)]);
    }

    /// The first non-empty listing is the snapshot, and a later listing does not replace it; an
    /// empty one is not taken.
    #[test]
    fn the_first_non_empty_listing_is_the_snapshot() {
        let cell = OnceLock::new();
        let (a, b) = (gpu(DISCRETE, 1, "A"), gpu(DISCRETE, 2, "B"));
        assert!(device_snapshot(&cell, &[]).is_empty());
        assert!(cell.get().is_none(), "an empty listing must not be taken");
        assert_eq!(
            device_snapshot(&cell, &[a.clone(), b.clone()]),
            [a.clone(), b.clone()]
        );
        assert_eq!(device_snapshot(&cell, std::slice::from_ref(&b)), [a, b]);
    }

    /// `pick_device` maps each request onto the snapshot index it asks for, and names it in the
    /// errors: `INFR_DEV=VulkanN` is `N`, `new_on(N)` is `N` whatever `INFR_DEV` says, anything
    /// else (unset, `metal`, `cpu`) the discrete default.
    #[test]
    fn pick_device_maps_each_request_to_its_index() {
        let cell = OnceLock::new();
        let (a, b) = (gpu(INTEGRATED, 1, "A"), gpu(DISCRETE, 2, "B"));
        let ids = [a.clone(), b];
        let pick = |explicit, spec| VulkanBackend::pick_device(&cell, &ids, explicit, spec);
        assert_eq!(pick(None, Some("Vulkan0")).unwrap(), (0, 0));
        assert_eq!(pick(None, Some("vulkan1")).unwrap(), (1, 1));
        assert_eq!(
            pick(Some(0), Some("Vulkan1")).unwrap(),
            (0, 0),
            "new_on wins"
        );
        assert_eq!(pick(None, None).unwrap(), (1, 1), "the discrete default");
        assert_eq!(pick(None, Some("metal")).unwrap(), (1, 1));
        let err = |explicit, spec| pick(explicit, spec).unwrap_err().to_string();
        assert!(err(None, Some("Vulkan5")).contains("INFR_DEV/--dev `Vulkan5`: no such"));
        assert!(err(Some(5), None).contains("VulkanBackend::new_on(5): no such"));
        assert!(err(None, Some("VulkanX")).contains("expected `VulkanN`"));
        // The default's label shows once its device is gone.
        let gone = VulkanBackend::pick_device(&cell, std::slice::from_ref(&a), None, None);
        let msg = gone.unwrap_err().to_string();
        assert!(
            msg.contains("the default Vulkan device: the selected"),
            "{msg}"
        );
    }

    /// `kernels.vulkan.pipeline_cache_disk = false` (`INFR_NO_PIPELINE_CACHE`) must suppress DISK
    /// persistence — the whole knob — while the default keeps it. Driven through the field, not the
    /// environment (R7); no GPU needed since the constructor only reads properties + `$HOME`.
    #[test]
    fn pipeline_cache_disk_flag_gates_persistence() {
        let props = vk::PhysicalDeviceProperties::default();
        assert!(
            crate::pcache::PcachePersist::new(&props, false).is_none(),
            "cleared `pipeline_cache_disk` must disable on-disk persistence"
        );
        // The default is ON; it can still be `None` when the platform has no cache directory to
        // put a blob in, which is not this knob's doing — assert only the knob's direction. Ask
        // the resolver the code itself uses rather than re-deriving it from the environment: a
        // second copy of that rule is how this test started asserting `$HOME`, which Windows does
        // not set, against a `cache_dir()` that resolves there perfectly well.
        let has_cache_dir = infr_core::kernel_cache::cache_dir().is_some();
        assert_eq!(
            crate::pcache::PcachePersist::new(&props, true).is_some(),
            has_cache_dir,
            "with the flag set, persistence is on iff a cache dir exists"
        );
    }

    /// On real hardware: the capability MASKERS are configuration, `Capabilities` stays a
    /// probe result. Clearing `kernels.vulkan.f16` must drop `caps.f16` AND `caps.f16_coopmat()`
    /// (f16 is a coopmat prerequisite — the AND `INFR_NO_F16` has always implied); clearing
    /// `coopmat` alone must drop the coopmat tiers while LEAVING `caps.f16` up; clearing `i8_dot`
    /// must drop `caps.i8_dot` alone. Each backend is built from a VALUE — no env, no `EnvGuard`,
    /// no ordering hazard (R7).
    #[test]
    #[ignore = "requires a Vulkan-capable GPU"]
    fn config_masks_the_capability_probe() {
        let build = |f: &dyn Fn(&mut Config)| {
            let mut cfg = test_config();
            f(&mut cfg);
            VulkanBackend::new_with(Arc::new(cfg)).expect("VulkanBackend::new_with")
        };
        let base = build(&|_| {});
        let (f16, cm, i8dot) = {
            let c = base.caps();
            (c.f16, c.f16_coopmat(), c.i8_dot)
        };
        drop(base);
        println!("baseline caps: f16={f16} f16cm={cm} i8dot={i8dot}");

        let no_f16 = build(&|c| c.kernels.vulkan.f16 = false);
        assert!(!no_f16.caps().f16, "`f16 = false` must clear caps.f16");
        assert!(
            !no_f16.caps().f16_coopmat(),
            "f16 is a coopmat prerequisite: clearing it must drop coopmat too"
        );
        drop(no_f16);

        let no_cm = build(&|c| c.kernels.vulkan.coopmat = false);
        assert!(
            !no_cm.caps().f16_coopmat(),
            "`coopmat = false` must drop the f16 coopmat tier"
        );
        assert_eq!(
            no_cm.caps().f16,
            f16,
            "`coopmat = false` must NOT touch plain f16"
        );
        drop(no_cm);

        // The baseline's own report says the device has the dot; without it the mask below cannot
        // be seen to clear anything.
        assert!(
            i8dot,
            "the device reports no packed int8 dot, so the mask below cannot be seen to clear it"
        );
        let no_i8 = build(&|c| c.kernels.vulkan.i8_dot = false);
        assert!(
            !no_i8.caps().i8_dot,
            "`i8_dot = false` must clear caps.i8_dot"
        );
        assert_eq!(no_i8.caps().f16, f16, "i8_dot must not perturb f16");
    }

    /// The `device.sg_pref` tuning parameter reaches `caps.sg_pref`, and a value the kernel set has
    /// no builds for is still refused LOUDLY — the policy moved to the consumer (R5) but did not
    /// vanish. `16` is only pinnable where the device's subgroup range admits it; on RADV wave32
    /// the documented fallback to 32 applies, so assert the reachable outcome rather than the
    /// request.
    #[test]
    #[ignore = "requires a Vulkan-capable GPU"]
    fn tuned_sg_pref_drives_caps_sg_pref() {
        let build = |sg: Option<u32>| {
            let mut cfg = test_config();
            if let Some(sg) = sg {
                cfg.kernels
                    .vulkan
                    .tune
                    .pin("device.sg_pref", &sg.to_string());
            }
            VulkanBackend::new_with(Arc::new(cfg))
        };
        let be32 = build(Some(32)).expect("sg_pref 32 is always pinnable");
        assert_eq!(be32.caps().sg_pref, 32);
        let (min, max) = (be32.caps().subgroup_min, be32.caps().subgroup_max);
        drop(be32);

        let be16 = build(Some(16)).expect("sg_pref 16 request");
        let want16 = min <= 16 && 16 <= max;
        assert_eq!(
            be16.caps().sg_pref,
            if want16 { 16 } else { 32 },
            "a 16 request is honored iff the range [{min}, {max}] can pin it, else it falls back"
        );
        drop(be16);

        let msg = match build(Some(17)) {
            Ok(_) => panic!("sg_pref 17 must be refused: no subgroup-17 kernel builds exist"),
            Err(e) => e.to_string(),
        };
        assert!(
            msg.contains("must be 16 or 32") && msg.contains("device.sg_pref"),
            "the loud rejection kept its wording: {msg}"
        );
    }

    /// `kernels.vulkan.push_desc = false` (`INFR_NO_PUSH_DESC`) forces the pooled-classic
    /// descriptor path even where `VK_KHR_push_descriptor` exists — the loader must be absent, so
    /// the extension is genuinely not enabled on the logical device (a faithful simulation, not a
    /// flag flip). Skips itself on a device that has no push descriptors to drop.
    #[test]
    #[ignore = "requires a Vulkan-capable GPU"]
    fn config_push_desc_forces_the_pooled_fallback() {
        let build = |on: bool| {
            let mut cfg = test_config();
            cfg.kernels.vulkan.push_desc = on;
            VulkanBackend::new_with(Arc::new(cfg)).expect("VulkanBackend::new_with")
        };
        let dflt = build(true);
        let available = dflt.shared.push_descriptor.is_some();
        drop(dflt);
        if !available {
            eprintln!("skip: this device does not expose VK_KHR_push_descriptor");
            return;
        }
        assert!(
            build(false).shared.push_descriptor.is_none(),
            "`push_desc = false` must drop the push-descriptor loader"
        );
    }

    /// `kernels.vulkan.no_vram_guard` (`INFR_NO_VRAM_GUARD`) — a SANCTIONED negative field.
    /// Set, it turns the alloc-time budget check into a no-op; clear, an ask several times the
    /// device's capacity is refused. Drives `check_vram_budget` directly, so it asserts the guard
    /// itself and allocates nothing.
    #[test]
    #[ignore = "requires a Vulkan-capable GPU"]
    fn config_no_vram_guard_disables_the_budget_check() {
        let build = |off: bool| {
            let mut cfg = test_config();
            cfg.kernels.vulkan.no_vram_guard = off;
            VulkanBackend::new_with(Arc::new(cfg)).expect("VulkanBackend::new_with")
        };
        let guarded = build(false);
        let huge = guarded.vram().total.saturating_mul(4);
        assert!(
            guarded.check_vram_budget(huge).is_err(),
            "the guard must refuse {huge} bytes on a device with {} total",
            guarded.vram().total
        );
        // The sub-MiB skip is unconditional and unchanged.
        assert!(guarded.check_vram_budget(1024).is_ok());
        drop(guarded);

        let unguarded = build(true);
        assert!(
            unguarded.check_vram_budget(huge).is_ok(),
            "`no_vram_guard = true` must make the check a no-op"
        );
    }

    /// `kernels.vulkan.vram_limit` as a snapshot sees it: below the device's figure it becomes the
    /// total, the bytes in use stay what they were, and the free figure shrinks by what the limit
    /// took (to nothing when the limit is below what is in use); a percentage is of the device's
    /// figure; at or above that figure, `total`, `available` and `limited_from` are unchanged while
    /// `configured_limit` records the resolved limit; unset leaves `configured_limit` as `None`.
    /// Pure, so no GPU.
    #[test]
    fn vram_limit_caps_a_snapshot_and_never_raises_it() {
        const GIB: u64 = 1 << 30;
        let snap = VramInfo {
            total: 24 * GIB,
            available: 20 * GIB,
            live: true,
            uma: false,
            ..VramInfo::default()
        };
        let capped = |limit: SizeSpec| snap.capped(Some(limit));

        let six = capped(SizeSpec::Bytes(6 * GIB));
        assert_eq!(
            (
                six.total,
                six.available,
                six.limited_from,
                six.configured_limit
            ),
            (6 * GIB, 2 * GIB, Some(24 * GIB), Some(6 * GIB)),
            "the 4 GiB in use stay in use under the limit"
        );
        assert_eq!(six.device_total(), 24 * GIB);
        assert_eq!(
            six.alloc_room(),
            2 * GIB - VramInfo::default().guard_headroom
        );
        assert_eq!((six.live, six.uma), (snap.live, snap.uma));

        let half = capped(SizeSpec::Percent(0.5));
        assert_eq!(
            (
                half.total,
                half.available,
                half.limited_from,
                half.configured_limit,
                half.device_total()
            ),
            (12 * GIB, 8 * GIB, Some(24 * GIB), Some(12 * GIB), 24 * GIB)
        );

        let under_use = capped(SizeSpec::Bytes(3 * GIB));
        assert_eq!(
            (
                under_use.total,
                under_use.available,
                under_use.limited_from,
                under_use.configured_limit,
                under_use.device_total()
            ),
            (3 * GIB, 0, Some(24 * GIB), Some(3 * GIB), 24 * GIB)
        );

        let unset = snap.capped(None);
        assert_eq!(
            (
                unset.total,
                unset.available,
                unset.limited_from,
                unset.configured_limit,
                unset.device_total()
            ),
            (snap.total, snap.available, None, None, snap.total),
            "None must leave the snapshot unlimited"
        );

        for (spec, expected_configured) in [
            (SizeSpec::Bytes(24 * GIB), 24 * GIB),
            (SizeSpec::Bytes(64 * GIB), 64 * GIB),
            (SizeSpec::Percent(1.5), 36 * GIB),
        ] {
            let same = snap.capped(Some(spec));
            assert_eq!(
                (
                    same.total,
                    same.available,
                    same.limited_from,
                    same.configured_limit,
                    same.device_total()
                ),
                (
                    snap.total,
                    snap.available,
                    None,
                    Some(expected_configured),
                    snap.total
                ),
                "{spec:?} must not cap total/available but must record configured_limit"
            );
        }
    }

    /// All 8 `(overflow, unified_memory, live_budget)` combinations for [`kv_spill_armed`] and
    /// [`kv_overflow_no_budget_warning`]: spill arms only when overflow is on for a discrete device
    /// with a live budget, and the no-budget load warning fires only when overflow is on for a
    /// discrete device without a live budget.
    #[test]
    fn kv_overflow_spill_and_no_budget_warning_cover_all_combinations() {
        let cases = [
            // (overflow, unified, live, expect_armed, expect_warn)
            (false, false, false, false, false),
            (false, false, true, false, false),
            (false, true, false, false, false),
            (false, true, true, false, false),
            (true, false, false, false, true),
            (true, false, true, true, false),
            (true, true, false, false, false),
            (true, true, true, false, false),
        ];
        for (overflow, unified, live, expect_armed, expect_warn) in cases {
            assert_eq!(
                kv_spill_armed(overflow, unified, live),
                expect_armed,
                "kv_spill_armed({overflow}, {unified}, {live})"
            );
            let warn = kv_overflow_no_budget_warning(overflow, true, unified, live);
            assert_eq!(
                warn.is_some(),
                expect_warn,
                "kv_overflow_no_budget_warning({overflow}, true, {unified}, {live})"
            );
            // The default is on, so a key the user never set warns nobody.
            assert!(
                kv_overflow_no_budget_warning(overflow, false, unified, live).is_none(),
                "an unset kv.overflow must not warn ({overflow}, {unified}, {live})"
            );
            if let Some(msg) = warn {
                assert!(msg.contains("kv.overflow"), "{msg}");
                assert!(msg.contains("VK_EXT_memory_budget"), "{msg}");
                assert!(!msg.contains('\n'), "warning must be a single line: {msg}");
            }
        }
    }

    /// A zero-byte limit is refused before any device work; every other spelling is accepted.
    #[test]
    fn a_zero_vram_limit_is_refused() {
        let err = check_vram_limit(Some(SizeSpec::Bytes(0))).expect_err("a 0-byte limit");
        assert!(err.to_string().contains("vram_limit is 0 bytes"), "{err}");
        for ok in [None, Some(SizeSpec::Bytes(1)), Some(SizeSpec::Percent(0.5))] {
            assert!(check_vram_limit(ok).is_ok(), "{ok:?}");
        }
    }

    /// `memory.staging_ring = auto` puts the weight-load ring in system memory only where the
    /// driver lowers the small BAR heap's budget and the device has a type for it; `bar` and
    /// `system` pin it whatever the device says.
    #[test]
    fn the_staging_ring_setting_resolves_to_a_placement() {
        use tuning::StagingRing::{Auto, Bar, System};
        use RingPlacement::{Bar as InBar, System as InSystem};
        // (setting, lowers_budget, has_system_type, placement)
        for (setting, doubled, has_type, want) in [
            (Auto, true, true, InSystem),
            (Auto, false, true, InBar),
            // No system type: auto keeps the ring that loads today.
            (Auto, true, false, InBar),
            (Auto, false, false, InBar),
            (Bar, true, true, InBar),
            (Bar, false, false, InBar),
            (System, false, true, InSystem),
            // Asked for: the load fails naming the setting, rather than a quiet BAR ring.
            (System, false, false, InSystem),
        ] {
            assert_eq!(
                resolve_ring_placement(setting, doubled, has_type),
                want,
                "{setting:?} doubled={doubled} has_type={has_type}"
            );
        }
    }

    /// The weight-load ring prices 0 in system memory, at either price, and what its geometry
    /// takes of the BAR otherwise.
    #[test]
    fn a_system_ring_prices_nothing_and_a_bar_ring_its_geometry() {
        const MIB: u64 = 1 << 20;
        let cap = 246 * MIB;
        let bar = weight_ring_counted_bytes(RingPlacement::Bar, cap, false);
        assert_eq!(
            bar,
            staging_ring_vram_bytes_from(cap, RING_SLOTS as u64, RING_SLOT_BYTES as u64)
        );
        assert_eq!(bar, 4 * 32 * MIB);
        assert_eq!(
            weight_ring_counted_bytes(RingPlacement::System, cap, false),
            0
        );
        assert_eq!(
            weight_ring_counted_bytes(RingPlacement::System, u64::MAX, false),
            0
        );
        for doubled in [false, true] {
            assert_eq!(
                staging_ring_price_from(
                    weight_ring_counted_bytes(RingPlacement::System, cap, false),
                    doubled
                ),
                0
            );
        }
        // On unified memory the guard counts every heap, so a pinned system ring costs its whole
        // size there, as a BAR ring does.
        assert_eq!(
            weight_ring_counted_bytes(RingPlacement::System, u64::MAX, true),
            bar
        );
        assert_eq!(
            weight_ring_counted_bytes(RingPlacement::Bar, u64::MAX, true),
            bar
        );
        assert_eq!(staging_ring_price_from(bar, true), 2 * bar);
        assert_eq!(staging_ring_price_from(bar, false), bar);
    }

    /// The system ring type skips device-local types and heaps and prefers the uncached one.
    #[test]
    fn the_system_ring_type_is_host_memory_preferring_uncached() {
        use vk::MemoryPropertyFlags as F;
        let host = F::HOST_VISIBLE | F::HOST_COHERENT;
        let mut mp = vk::PhysicalDeviceMemoryProperties {
            memory_heap_count: 2,
            ..Default::default()
        };
        mp.memory_heaps[0].flags = vk::MemoryHeapFlags::DEVICE_LOCAL;
        let types = [
            (F::DEVICE_LOCAL | host, 0),
            (host | F::HOST_CACHED, 1),
            (host, 1),
        ];
        mp.memory_type_count = types.len() as u32;
        for (i, (flags, heap)) in types.iter().enumerate() {
            mp.memory_types[i].property_flags = *flags;
            mp.memory_types[i].heap_index = *heap;
        }
        assert_eq!(system_ring_type(&mp, !0), Some(2));
        assert_eq!(system_ring_type(&mp, 0b011), Some(1));
        assert_eq!(system_ring_type(&mp, 0b001), None);

        // The AMD-only coherent and uncached types need `deviceCoherentMemory`, which the backend
        // does not enable, and a type that is not DEVICE_LOCAL but sits in a device-local heap is
        // not system memory: none of them is taken, in either preference pass.
        let mut mp = vk::PhysicalDeviceMemoryProperties {
            memory_heap_count: 2,
            ..Default::default()
        };
        mp.memory_heaps[0].flags = vk::MemoryHeapFlags::DEVICE_LOCAL;
        let types = [
            (host, 0),
            (host | F::DEVICE_COHERENT_AMD, 1),
            (host | F::DEVICE_UNCACHED_AMD, 1),
            (host | F::HOST_CACHED | F::DEVICE_COHERENT_AMD, 1),
        ];
        mp.memory_type_count = types.len() as u32;
        for (i, (flags, heap)) in types.iter().enumerate() {
            mp.memory_types[i].property_flags = *flags;
            mp.memory_types[i].heap_index = *heap;
        }
        assert_eq!(system_ring_type(&mp, !0), None);
        mp.memory_types[3].property_flags = host | F::HOST_CACHED;
        assert_eq!(system_ring_type(&mp, !0), Some(3));
    }

    /// `memory.staging_ring = auto` keys on what the driver does to a small separate staging
    /// heap's budget, read raw, and not on the ceilings the guard holds its readings at. The
    /// MX550-like layout (a 246 MiB BAR heap beside the card's 2 GiB, its budget below its size)
    /// resolves to system memory; the WDDM-ceiling-only case (a budget that is the heap's whole
    /// size, which the 85% cap alone puts below it) and a ReBAR staging type in the card's own
    /// heap resolve to the BAR.
    #[test]
    fn auto_moves_the_ring_only_where_the_driver_lowers_the_small_bar_budget() {
        use tuning::StagingRing::Auto;
        const MIB: u64 = 1 << 20;
        use vk::MemoryPropertyFlags as F;
        let bar = F::DEVICE_LOCAL | F::HOST_VISIBLE | F::HOST_COHERENT;
        let host = F::HOST_VISIBLE | F::HOST_COHERENT;
        // Heaps: 0 the card's, 1 system, 2 the BAR window; the staging type is in `staging_heap`.
        let layout = |staging_heap: u32| {
            let mut mp = vk::PhysicalDeviceMemoryProperties {
                memory_type_count: 2,
                memory_heap_count: 3,
                ..Default::default()
            };
            mp.memory_heaps[0].flags = vk::MemoryHeapFlags::DEVICE_LOCAL;
            mp.memory_heaps[0].size = 2048 * MIB;
            mp.memory_heaps[1].size = 16 << 30;
            mp.memory_heaps[2].flags = vk::MemoryHeapFlags::DEVICE_LOCAL;
            mp.memory_heaps[2].size = 246 * MIB;
            mp.memory_types[0] = vk::MemoryType {
                property_flags: bar,
                heap_index: staging_heap,
            };
            mp.memory_types[1] = vk::MemoryType {
                property_flags: host,
                heap_index: 1,
            };
            mp
        };
        let resolved = |mp: &vk::PhysicalDeviceMemoryProperties,
                        reading: &[(u64, u64)],
                        ceiling: Option<u64>| {
            let price_doubles = staging_heap_budget_below_size_from(mp, reading, |_| ceiling);
            resolve_ring_placement(
                Auto,
                price_doubles && staging_heap_lowers_budget_from(mp, reading),
                true,
            )
        };
        // Readings by heap: the card's, system, the BAR window's `(budget, usage)`.
        let idle = |bar_budget: u64| [(2000 * MIB, 0), (8 << 30, 0), (bar_budget, 0)];

        let mx550 = layout(2);
        assert_eq!(
            resolved(&mx550, &idle(246 * MIB - 12 * MIB), None),
            RingPlacement::System,
            "the MX550's driver lowers the BAR heap's budget"
        );
        // The WDDM cap binds every device-local heap below its size: the price doubles (the
        // existing rule), the driver's own budget is the whole heap, and the ring stays put.
        let wddm = 246 * MIB * 85 / 100;
        assert!(staging_heap_budget_below_size_from(
            &mx550,
            &idle(246 * MIB),
            |_| Some(wddm)
        ));
        assert_eq!(
            resolved(&mx550, &idle(246 * MIB), Some(wddm)),
            RingPlacement::Bar,
            "a ceiling alone does not move the ring"
        );
        // ReBAR: the staging type is in the card's own main VRAM heap, whose budget desktop usage
        // always puts below its size (under a ceiling or not): never a separate small BAR window,
        // so neither double-charged nor moved to system RAM.
        let rebar = layout(0);
        assert!(!staging_heap_budget_below_size_from(
            &rebar,
            &idle(246 * MIB),
            |_| Some(wddm)
        ));
        assert_eq!(
            resolved(&rebar, &idle(246 * MIB), Some(wddm)),
            RingPlacement::Bar
        );
        let mut low = idle(246 * MIB);
        low[0].0 = 1900 * MIB;
        assert!(!staging_heap_budget_below_size_from(&rebar, &low, |_| None));
        assert_eq!(resolved(&rebar, &low, None), RingPlacement::Bar);
        // No reading (no VK_EXT_memory_budget): nothing says the driver lowers it.
        assert_eq!(resolved(&mx550, &[], None), RingPlacement::Bar);
    }

    /// A device below Vulkan 1.1 is refused for its version, not for a feature it may have; from
    /// 1.1 up the message names the feature.
    #[test]
    fn a_device_below_vulkan_1_1_is_refused_for_the_device_address_path() {
        let old = device_address_refusal("old gpu", vk::API_VERSION_1_0);
        assert!(old.contains("requires Vulkan 1.1 or later"), "{old}");
        assert!(old.contains("1.0.0") && old.contains("old gpu"), "{old}");
        let no_feature = device_address_refusal("new gpu", vk::API_VERSION_1_3);
        assert!(
            no_feature.contains("does not support bufferDeviceAddress"),
            "{no_feature}"
        );
        assert!(!no_feature.contains("requires Vulkan 1.1"), "{no_feature}");
        let boundary = device_address_refusal("gpu", vk::API_VERSION_1_1);
        assert!(
            boundary.contains("does not support bufferDeviceAddress"),
            "{boundary}"
        );
    }
    /// `staging_vram_cap_from` and `staging_vram_bytes_from` across UMA, ReBAR discrete,
    /// non-ReBAR discrete (246 MiB BAR), and discrete devices without a host-visible device-local
    /// memory type.
    #[test]
    fn staging_vram_cap_and_bytes_match_device_heaps() {
        const MIB: u64 = 1 << 20;
        const GIB: u64 = 1 << 30;
        let dev = vk::MemoryPropertyFlags::DEVICE_LOCAL;
        let host = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let bar = dev | host;

        // UMA counts every heap, so any staging allocation is charged against VRAM.
        let uma_cap = staging_vram_cap_from(true, &[(host, 16 * GIB)]);
        assert_eq!(uma_cap, u64::MAX);
        assert_eq!(staging_vram_bytes_from(uma_cap, 256 * MIB), 256 * MIB);
        assert_eq!(staging_vram_bytes_from(uma_cap, 2 * GIB), 2 * GIB);

        // ReBAR discrete card (e.g. 24 GiB BAR): large rings fit the BAR and count against VRAM.
        let rebar_types = [(dev, 24 * GIB), (host, 32 * GIB), (bar, 24 * GIB)];
        let rebar_cap = staging_vram_cap_from(false, &rebar_types);
        assert_eq!(rebar_cap, 24 * GIB);
        assert_eq!(staging_vram_bytes_from(rebar_cap, 256 * MIB), 256 * MIB);
        assert_eq!(staging_vram_bytes_from(rebar_cap, 2 * GIB), 2 * GIB);

        // Non-ReBAR discrete card (MX550: 246 MiB BAR): 128 MiB fits, 256 MiB spills to host RAM.
        let non_rebar_types = [
            (dev, 2 * GIB),
            (host, 16 * GIB),
            (bar, 246 * MIB),
            // A second BAR type later in the table must not override the first match.
            (bar | vk::MemoryPropertyFlags::HOST_CACHED, 16 * GIB),
        ];
        let bar_cap = staging_vram_cap_from(false, &non_rebar_types);
        assert_eq!(bar_cap, 246 * MIB);
        assert_eq!(staging_vram_bytes_from(bar_cap, 128 * MIB), 128 * MIB);
        assert_eq!(staging_vram_bytes_from(bar_cap, 246 * MIB), 246 * MIB);
        assert_eq!(staging_vram_bytes_from(bar_cap, 246 * MIB + 1), 0);
        assert_eq!(staging_vram_bytes_from(bar_cap, 256 * MIB), 0);

        // Discrete card with no DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT type: cap is 0.
        let no_bar_types = [
            (dev, 8 * GIB),
            (host, 32 * GIB),
            // DEVICE_LOCAL | HOST_VISIBLE without HOST_COHERENT does not match CpuToGpu.
            (dev | vk::MemoryPropertyFlags::HOST_VISIBLE, 256 * MIB),
        ];
        let no_bar_cap = staging_vram_cap_from(false, &no_bar_types);
        assert_eq!(no_bar_cap, 0);
        assert_eq!(staging_vram_bytes_from(no_bar_cap, 128 * MIB), 0);
        assert_eq!(staging_vram_bytes_from(no_bar_cap, 0), 0);

        // Per-slot weight-upload staging ring (`RING_SLOTS` × `RING_SLOT_BYTES` = 4 × 32 MiB):
        // sub-128 MiB BARs hold as many whole 32 MiB slots as fit.
        let (slots, slot) = (RING_SLOTS as u64, RING_SLOT_BYTES as u64);
        assert_eq!(
            staging_ring_vram_bytes_from(uma_cap, slots, slot),
            slots * slot
        );
        assert_eq!(
            staging_ring_vram_bytes_from(bar_cap, slots, slot),
            slots * slot
        );
        assert_eq!(
            staging_ring_vram_bytes_from(64 * MIB, slots, slot),
            64 * MIB
        );
        assert_eq!(
            staging_ring_vram_bytes_from(95 * MIB, slots, slot),
            64 * MIB
        );
        assert_eq!(staging_ring_vram_bytes_from(16 * MIB, slots, slot), 0);
        assert_eq!(staging_ring_vram_bytes_from(no_bar_cap, slots, slot), 0);

        // A BAR smaller than the ring's slot (the MX550's 246 MiB BAR against a 256 MiB pager
        // ring, here a 16 MiB heap against 32 MiB slots): the pool refuses the slot for the BAR
        // and places it in host RAM, so none of it is counted; a slot that fits is counted whole.
        assert_eq!(staging_vram_bytes_from(16 * MIB, 32 * MIB), 0);
        assert_eq!(staging_vram_bytes_from(48 * MIB, 32 * MIB), 32 * MIB);
        assert_eq!(staging_vram_bytes_from(32 * MIB, 32 * MIB), 32 * MIB);
    }

    /// On real hardware: `kernels.vulkan.vram_limit` reaches the figures every budget reads and the
    /// guard that enforces them. A limit leaving the guard 1 GiB above what is in use refuses an
    /// allocation of that size, with an error naming the device's own figure, where the same
    /// device without the limit lets it through; a limit above the device's memory changes
    /// nothing. Drives `check_vram_budget` and an `alloc` the guard refuses, so it commits nothing.
    #[test]
    #[ignore = "requires a Vulkan-capable GPU"]
    fn config_vram_limit_caps_the_budget_and_the_guard() {
        const GIB: u64 = 1 << 30;
        let build = |limit: Option<SizeSpec>| {
            let mut cfg = test_config();
            cfg.kernels.vulkan.vram_limit = limit;
            VulkanBackend::new_with(Arc::new(cfg)).expect("VulkanBackend::new_with")
        };
        let free = build(None);
        let real = free.vram();
        assert_eq!(real.limited_from, None);
        let used = real.total - real.available;
        assert!(
            free.check_vram_budget(GIB).is_ok(),
            "the device must have 1 GiB to spare for this test: {real:?}"
        );
        drop(free);

        let limit = used + GIB;
        let limited = build(Some(SizeSpec::Bytes(limit)));
        let v = limited.vram();
        assert_eq!((v.total, v.limited_from), (limit, Some(real.total)));
        assert!(
            limited.alloc_room() < GIB,
            "the fit's ceiling under the limit: {}",
            limited.alloc_room()
        );
        let refused = limited
            .check_vram_budget(GIB)
            .expect_err("the guard must refuse what the limit forbids");
        assert!(
            refused.to_string().contains("limited from"),
            "the refusal must say the budget is limited: {refused}"
        );
        assert!(limited
            .alloc(GIB as usize, BufferUsage::Activations)
            .is_err());
        drop(limited);

        let above = build(Some(SizeSpec::Bytes(real.total.saturating_mul(2))));
        let v = above.vram();
        assert_eq!((v.total, v.limited_from), (real.total, None));
        assert!(above.check_vram_budget(GIB).is_ok());
    }

    /// `device.submit_dispatches` (`INFR_SUBMIT_DISPATCHES`) overrides the measured initial submit
    /// cap, `0` meaning "never split"; unset keeps `initial_submit_dispatch_cap(integrated, slow)`.
    /// A configured 0 is also a kill switch: a forward that would arm the splitter does not.
    #[test]
    #[ignore = "requires a Vulkan-capable GPU"]
    fn config_submit_dispatches_zero_is_never_armed() {
        let mut cfg = test_config();
        cfg.device.submit_dispatches = Some(0);
        let be = VulkanBackend::new_with(Arc::new(cfg)).expect("VulkanBackend::new_with");
        be.observe_forward(3 * infr_core::SUBMIT_DANGER_NS, 750);
        assert_eq!(
            be.submit_dispatch_cap(),
            0,
            "INFR_SUBMIT_DISPATCHES=0 re-armed"
        );
    }

    /// A segment is cut by the splitter whenever its cap is reached, whatever the paged early
    /// cadence says; the cadence only cuts below the cap, and either count at `0` is off.
    #[test]
    fn the_watchdog_cut_takes_precedence_over_early_submit() {
        assert_eq!(segment_cut(64, 64, 0, 0, 16), Some(SegmentCut::Watchdog));
        assert_eq!(segment_cut(64, 64, 0, 0, 64), Some(SegmentCut::Watchdog));
        assert_eq!(segment_cut(20, 64, 0, 0, 16), Some(SegmentCut::Early));
        assert_eq!(segment_cut(15, 64, 0, 0, 16), None);
        assert_eq!(segment_cut(20, 0, 0, 0, 16), Some(SegmentCut::Early));
        assert_eq!(segment_cut(20, 16, 0, 0, 0), Some(SegmentCut::Watchdog));
        assert_eq!(segment_cut(1_000_000, 0, 0, 0, 0), None);
    }

    /// The work cut: a segment of FEW dispatches whose estimated work reaches the budget is cut,
    /// which the dispatch count alone (the rule before it) never did; the count cap still comes
    /// first, the early cadence after, and a budget of `0` is off.
    #[test]
    fn the_work_cut_closes_a_heavy_segment_of_few_dispatches() {
        const MS: u64 = 1_000_000;
        assert_eq!(
            segment_cut(3, 128, 250 * MS, 250 * MS, 0),
            Some(SegmentCut::Work)
        );
        assert_eq!(segment_cut(3, 128, 249 * MS, 250 * MS, 0), None);
        assert_eq!(
            segment_cut(128, 128, 900 * MS, 250 * MS, 0),
            Some(SegmentCut::Watchdog)
        );
        assert_eq!(
            segment_cut(20, 0, 300 * MS, 250 * MS, 16),
            Some(SegmentCut::Work)
        );
        assert_eq!(segment_cut(20, 0, 300 * MS, 0, 16), Some(SegmentCut::Early));
        assert_eq!(segment_cut(3, 0, u64::MAX, 0, 0), None);
    }

    /// The arming rule over GPU-busy time: a never-split device arms only past the danger
    /// threshold, a splitting device only tightens, and the kill switch wins over both.
    #[test]
    fn only_the_derived_slow_class_seed_spares_decode() {
        // The slow-class seed: prefill only.
        assert!(prefill_only_seed(None, true, false, true, 64));
        // A cap set by tuning (row, file, user) or `device.submit_dispatches` applies everywhere.
        assert!(!prefill_only_seed(None, false, false, true, 16));
        assert!(!prefill_only_seed(Some(64), true, false, true, 64));
        // Integrated devices, fast devices and a cap of 0 (no split) never take the exemption.
        assert!(!prefill_only_seed(None, true, true, true, 128));
        assert!(!prefill_only_seed(None, true, false, false, 64));
        assert!(!prefill_only_seed(None, true, false, true, 0));
    }

    #[test]
    fn next_submit_cap_arms_only_on_long_gpu_forwards() {
        let danger = infr_core::SUBMIT_DANGER_NS;
        // A healthy discrete forward stays unsplit.
        assert_eq!(next_submit_cap(0, 40_000_000, 750, false), 0);
        // A forward that kept the GPU busy past the threshold arms, at the measured cap.
        let armed = next_submit_cap(0, 3 * danger, 750, false);
        assert_eq!(
            armed,
            infr_core::submit_cap_from_measurement(3 * danger, 750)
        );
        assert!(armed > 0 && armed < 750, "armed cap {armed}");
        // An armed device never loosens on a fast sample, and tightens on a slower one.
        assert_eq!(next_submit_cap(armed, 1_000_000, 750, false), armed);
        assert!(next_submit_cap(armed, 30 * danger, 750, false) < armed);
        // The kill switch.
        assert_eq!(next_submit_cap(0, 3 * danger, 750, true), 0);
    }

    /// The splitter judges a forward by its GPU time: host time inside the forward — what a paged
    /// model's cold page-in is — must not arm it. One "forward" of two segments with a host sleep
    /// past the danger threshold between them, judged through the same `ForwardClock` that
    /// `execute_static` uses; the cap must be exactly what it was (0 on a discrete GPU, the seeded
    /// integrated cap otherwise). Judged by wall time instead, this arms (discrete) or tightens to
    /// the 16-dispatch floor (integrated).
    #[test]
    #[ignore = "requires a Vulkan-capable GPU"]
    fn host_time_in_a_forward_does_not_arm_the_splitter() {
        let be = VulkanBackend::new_with(Arc::new(test_config())).expect("VulkanBackend::new_with");
        let before = be.submit_dispatch_cap();
        let buf = be.alloc(1 << 20, BufferUsage::Activations).unwrap();
        let clock = be.forward_clock();
        let rec = be.recorder().unwrap();
        rec.zero(buf.as_ref(), 1 << 18);
        let seg = rec.finish_nowait().unwrap();
        std::thread::sleep(std::time::Duration::from_nanos(
            infr_core::SUBMIT_DANGER_NS + 200_000_000,
        ));
        seg.wait().unwrap();
        let rec = be.recorder().unwrap();
        rec.seed_barrier();
        rec.zero(buf.as_ref(), 1 << 18);
        rec.finish().unwrap();
        let busy = clock.busy_ns(&be);
        assert!(
            busy < infr_core::SUBMIT_DANGER_NS / 10,
            "judged {busy} ns for two tiny segments"
        );
        clock.observe(&be, 2);
        assert_eq!(
            be.submit_dispatch_cap(),
            before,
            "host time in the forward moved the submit cap"
        );
    }

    /// The segment clock measures GPU work: a forward of real dispatches reports a non-zero GPU
    /// time no larger than its wall time (on a device whose queue writes timestamps — every device
    /// this runs on; an untimed device would fall back to wall time, which this also bounds).
    #[test]
    #[ignore = "requires a Vulkan-capable GPU"]
    fn forward_clock_measures_gpu_time() {
        let be = VulkanBackend::new_with(Arc::new(test_config())).expect("VulkanBackend::new_with");
        let buf = be.alloc(64 << 20, BufferUsage::Activations).unwrap();
        let wall = std::time::Instant::now();
        let clock = be.forward_clock();
        let rec = be.recorder().unwrap();
        for _ in 0..8 {
            rec.zero(buf.as_ref(), 16 << 20);
        }
        rec.finish().unwrap();
        let busy = clock.busy_ns(&be);
        let wall_ns = wall.elapsed().as_nanos() as u64;
        assert!(busy > 0, "no GPU time measured");
        assert!(
            busy <= wall_ns,
            "GPU time {busy} ns exceeds wall {wall_ns} ns"
        );
    }

    /// `finish_timed` and `wait_timed` hand back the closing segment's GPU time on a queue that
    /// writes timestamps (every device this runs on). The `None` arm (a queue family with no
    /// timestamp bits) cannot be forced: `segment_ts_period` is fixed at device creation.
    #[test]
    #[ignore = "requires a Vulkan-capable GPU"]
    fn finish_timed_returns_the_segments_gpu_time() {
        let be = VulkanBackend::new_with(Arc::new(test_config())).expect("VulkanBackend::new_with");
        assert!(
            be.shared.segment_ts_period.is_some(),
            "this device's queue writes no timestamps"
        );
        let buf = be.alloc(64 << 20, BufferUsage::Activations).unwrap();
        let wall = std::time::Instant::now();
        let rec = be.recorder().unwrap();
        for _ in 0..8 {
            rec.zero(buf.as_ref(), 16 << 20);
        }
        let ns = rec.finish_timed().unwrap();
        let wall_ns = wall.elapsed().as_nanos() as u64;
        assert!(
            ns.is_some_and(|t| t > 0 && t <= wall_ns),
            "finish_timed gave {ns:?} against {wall_ns} ns of wall time"
        );

        let wall = std::time::Instant::now();
        let rec = be.recorder().unwrap();
        rec.seed_barrier();
        for _ in 0..8 {
            rec.zero(buf.as_ref(), 16 << 20);
        }
        let ns = rec.finish_nowait().unwrap().wait_timed().unwrap();
        let wall_ns = wall.elapsed().as_nanos() as u64;
        assert!(
            ns.is_some_and(|t| t > 0 && t <= wall_ns),
            "wait_timed gave {ns:?} against {wall_ns} ns of wall time"
        );
    }

    #[test]
    #[ignore = "requires a Vulkan-capable GPU"]
    fn config_submit_dispatches_overrides_the_splitter_cap() {
        let build = |n: Option<usize>| {
            let mut cfg = test_config();
            cfg.device.submit_dispatches = n;
            VulkanBackend::new_with(Arc::new(cfg)).expect("VulkanBackend::new_with")
        };
        let dflt = build(None);
        let integrated = dflt.caps().integrated;
        assert_eq!(
            dflt.submit_dispatch_cap(),
            infr_core::initial_submit_dispatch_cap(integrated, dflt.shared.slow_device)
        );
        drop(dflt);
        assert_eq!(build(Some(7)).submit_dispatch_cap(), 7);
        assert_eq!(build(Some(0)).submit_dispatch_cap(), 0, "0 = no split");
    }

    /// Resident-BDA weight arena: sub-allocate three odd-sized weight buffers directly from
    /// `bda_weight_alloc`, and verify:
    ///   * every sub-tensor reports `Some(device_addr)`,
    ///   * addresses are 256-byte aligned and strictly increasing within the (single, since the
    ///     three sizes together are far under `BDA_BLOCK_MIN`) block,
    ///   * distinct byte patterns uploaded to each round-trip intact — proving the `sub_offset`
    ///     plumbing on both `upload` (staged one-shot path, no weight-load scope open) and
    ///     `download`,
    ///   * a plain `Activations` alloc through the ordinary `Backend::alloc` path still reports
    ///     `device_addr() == None` — only `Weights` allocs route through `bda_weight_alloc`.
    #[test]
    #[ignore = "requires a Vulkan-capable GPU"]
    fn resident_bda_weight_arena_roundtrip() {
        let Some(be) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
            return;
        };
        let sizes = [1000usize, 4096, 300_000];
        let mut addrs = Vec::new();
        let mut bufs = Vec::new();
        for (bi, &sz) in sizes.iter().enumerate() {
            let data: Vec<u8> = (0..sz)
                .map(|i| (i as u8).wrapping_add(bi as u8 * 53))
                .collect();
            let buf = be.bda_weight_alloc(sz).expect("bda_weight_alloc");
            let addr = buf
                .device_addr()
                .expect("resident-BDA sub-tensor must report Some(device_addr)");
            assert_eq!(
                addr % 256,
                0,
                "sub-tensor {bi} device_addr {addr:#x} is not 256-byte aligned"
            );
            if let Some(&prev) = addrs.last() {
                assert!(
                    addr > prev,
                    "sub-tensor {bi} device_addr {addr:#x} did not increase past the previous \
                     tensor's {prev:#x}"
                );
            }
            addrs.push(addr);

            be.upload(&buf, &data).expect("upload");
            let mut back = vec![0u8; sz];
            be.download(&buf, &mut back).expect("download");
            assert_eq!(
                back, data,
                "sub-tensor {bi} (size {sz}) round-trip mismatch"
            );
            bufs.push(buf);
        }
        // All three coexist in distinct byte ranges of the same block — re-check the first after
        // the later uploads landed, proving they didn't overlap/clobber it.
        let mut back0 = vec![0u8; sizes[0]];
        be.download(&bufs[0], &mut back0).expect("re-download");
        assert_eq!(
            back0[1], 1u8,
            "first sub-tensor corrupted by later resident-BDA allocs"
        );

        // A plain Activations alloc is unaffected by any of this — never routed through
        // `bda_weight_alloc`, so it must report no device address.
        let act = be
            .alloc(64, BufferUsage::Activations)
            .expect("Activations alloc");
        assert!(
            act.device_addr().is_none(),
            "an ordinary Activations buffer must not report a device_addr"
        );
    }

    /// The rounding an estimate needs to cover a measured commitment, on the figures RADV gave on
    /// the integrated GPU here (each dedicated allocation rounded up to a 4 KiB page) and on a
    /// driver that would round a large allocation to a 2 MiB page.
    #[test]
    fn rounding_covers_what_was_committed() {
        const PAGE: u64 = 4096;
        const LARGE_PAGE: u64 = 2 << 20;
        // Already covered by the alignment: no page rounding measured.
        assert_eq!(rounding_that_covers(PAGE, 16, PAGE), 16);
        // A 4-byte buffer committing a page needs the page.
        assert_eq!(rounding_that_covers(4, 16, PAGE), PAGE);
        // One word past 2 MiB committing a page more: a page.
        assert_eq!(
            rounding_that_covers(LARGE_PAGE + 4, 16, LARGE_PAGE + PAGE),
            PAGE
        );
        // The same buffer committing two large pages: a large page.
        assert_eq!(
            rounding_that_covers(LARGE_PAGE + 4, 16, 2 * LARGE_PAGE),
            LARGE_PAGE
        );
        // A floor that is not a power of two is raised to one.
        assert_eq!(rounding_that_covers(4, 12, 4), 16);
    }

    /// How a fake driver's `heapBudget` answers ([`FakeHeap`]).
    #[derive(Clone, Copy, PartialEq)]
    enum BudgetShape {
        /// What the other processes leave of the heap: an allocation of this process's lowers
        /// the free figure the moment it is made, as RADV and the discrete drivers do.
        Honest,
        /// Mesa ANV on a unified-memory iGPU, as measured on the RPL-U: the budget is the usage
        /// plus nine tenths of the host's available memory, which an allocation lowers only once
        /// its pages are written.
        Anv,
    }

    /// One heap of a fake driver answering `VK_EXT_memory_budget`.
    struct FakeHeap {
        shape: BudgetShape,
        size: u64,
        /// What everything outside this process holds.
        others: std::cell::Cell<u64>,
        /// What this process has allocated.
        usage: std::cell::Cell<u64>,
        /// What of `usage` has had its pages written.
        written: std::cell::Cell<u64>,
        /// Whether an allocation succeeds.
        allocates: bool,
    }

    impl FakeHeap {
        fn new(shape: BudgetShape, size: u64, others: u64) -> Self {
            FakeHeap {
                shape,
                size,
                others: others.into(),
                usage: 0.into(),
                written: 0.into(),
                allocates: true,
            }
        }

        fn reading(&self) -> Vec<(u64, u64)> {
            let usage = self.usage.get();
            let budget = match self.shape {
                BudgetShape::Honest => self.size - self.others.get(),
                BudgetShape::Anv => {
                    usage + (self.size - self.others.get() - self.written.get()) / 10 * 9
                }
            };
            vec![(budget, usage)]
        }

        fn alloc(&self, bytes: u64) {
            self.usage.set(self.usage.get() + bytes);
        }

        fn free(&self, bytes: u64) {
            self.usage.set(self.usage.get() - bytes);
            self.written.set(self.written.get().min(self.usage.get()));
        }

        /// [`budget_ceiling`] probed on this heap.
        fn ceiling(&self) -> Option<Vec<u64>> {
            budget_ceiling(
                0,
                || self.reading(),
                || {
                    self.allocates.then(|| self.alloc(BUDGET_PROBE_BYTES))?;
                    Some(BUDGET_PROBE_BYTES)
                },
                |bytes| self.free(bytes),
            )
        }

        /// The heap's free figure as `vram_info` reads it under `ceiling`.
        fn room(&self, ceiling: &Option<Vec<u64>>) -> u64 {
            let (budget, usage) = self.reading()[0];
            heap_free(budget, usage, self.size, ceiling.as_ref().map(|c| c[0]))
        }

        /// The free figure as it was read before any ceiling existed: budget less usage, at most
        /// the heap.
        fn unheld_room(&self) -> u64 {
            let (budget, usage) = self.reading()[0];
            budget.saturating_sub(usage).min(self.size)
        }
    }

    /// A driver whose free figure drops with this process's allocations gets no ceiling, so every
    /// reading is what it was before the ceiling existed: after allocations, after their pages
    /// are written, after other processes take memory and after they free it (where the room
    /// grows again).
    #[test]
    fn an_honest_budget_reading_is_used_as_it_is() {
        const GIB: u64 = 1 << 30;
        let heap = FakeHeap::new(BudgetShape::Honest, 24 * GIB, 2 * GIB);
        let ceiling = heap.ceiling();
        assert_eq!(ceiling, None, "an honest reading gets no ceiling");
        let same = |when: &str| {
            assert_eq!(heap.room(&ceiling), heap.unheld_room(), "{when}");
        };
        same("at open");
        assert_eq!(heap.room(&ceiling), 22 * GIB);
        heap.alloc(5 * GIB);
        same("after an allocation");
        assert_eq!(heap.room(&ceiling), 17 * GIB);
        heap.written.set(5 * GIB);
        same("once it is written");
        heap.others.set(6 * GIB);
        same("after another process took memory");
        heap.others.set(GIB);
        same("after other processes freed memory");
        assert_eq!(heap.room(&ceiling), 18 * GIB, "the room grows back");
        heap.free(5 * GIB);
        same("after the free");
    }

    /// A driver shaped like ANV gets the budget read at open as its ceiling, and the free figure
    /// drops by what the process allocates from the moment it allocates — where the reading alone
    /// does not move until the pages are written. Once they are and the host takes more, the live
    /// figure, now the lower, is what counts; a free gives the room back as soon as the usage
    /// drops; and memory the host frees later never raises the room above the budget at open.
    #[test]
    fn a_budget_that_grows_with_the_usage_is_held_at_open() {
        const GIB: u64 = 1 << 30;
        let heap = FakeHeap::new(BudgetShape::Anv, 16 * GIB, 6 * GIB);
        let ceiling = heap.ceiling();
        assert_eq!(
            ceiling,
            Some(vec![9 * GIB]),
            "nine tenths of the 10 GiB available"
        );
        let open = heap.room(&ceiling);
        assert_eq!(open, 9 * GIB);
        heap.alloc(2 * GIB);
        assert_eq!(
            heap.unheld_room(),
            open,
            "the reading alone does not see an unwritten allocation"
        );
        assert_eq!(heap.room(&ceiling), open - 2 * GIB, "held, it does");
        heap.alloc(8 * GIB);
        assert_eq!(heap.room(&ceiling), 0, "no room past the budget at open");
        assert_eq!(
            heap.unheld_room(),
            open,
            "where the reading alone has it all"
        );
        heap.free(8 * GIB);
        heap.written.set(2 * GIB);
        heap.others.set(9 * GIB);
        let live = heap.unheld_room();
        assert!(
            live < open - 2 * GIB,
            "the written pages and the host's own use lower the live figure"
        );
        assert_eq!(heap.room(&ceiling), live, "the lower of the two counts");
        heap.others.set(6 * GIB);
        heap.free(2 * GIB);
        assert_eq!(heap.room(&ceiling), open, "a free gives the room back");
        heap.others.set(2 * GIB);
        assert_eq!(
            heap.room(&ceiling),
            open,
            "memory the host frees later does not raise the room past the budget at open"
        );
        assert!(heap.unheld_room() > open);
    }

    /// A device that refuses the probe's allocation cannot say whether its reading counts
    /// allocations. ANV does not back unwritten pages, so a refusal points at an honest driver on
    /// a full device: the reading is used as it is, with no ceiling.
    #[test]
    fn a_refused_probe_sets_no_ceiling() {
        const GIB: u64 = 1 << 30;
        for shape in [BudgetShape::Honest, BudgetShape::Anv] {
            let mut heap = FakeHeap::new(shape, 24 * GIB, 2 * GIB);
            heap.allocates = false;
            assert_eq!(heap.ceiling(), None);
            assert_eq!(heap.usage.get(), 0, "nothing left allocated");
        }
    }

    /// With less free than the probe can show a drop against ([`BUDGET_PROBE_MIN_FREE`]), the free
    /// figure stops at zero, so an honest driver would show a drop under the threshold: the probe
    /// does not measure, allocates nothing, and sets no ceiling.
    #[test]
    fn too_little_free_to_probe_sets_no_ceiling() {
        const MIB: u64 = 1 << 20;
        let heap = FakeHeap::new(BudgetShape::Honest, 8192 * MIB, 8192 * MIB - 20 * MIB);
        assert!(heap.room(&None) < BUDGET_PROBE_THRESHOLD);
        assert_eq!(heap.ceiling(), None);
        assert_eq!(heap.usage.get(), 0, "nothing left allocated");
    }

    /// [`budget_ceiling`] on an ANV-shaped heap whose free figure is `free` and never moves with
    /// an allocation, with how many allocations the probe made.
    fn anv_ceiling_at(free: u64) -> (Option<Vec<u64>>, u64) {
        let usage = std::cell::Cell::new(0u64);
        let allocations = std::cell::Cell::new(0u64);
        let ceiling = budget_ceiling(
            0,
            || vec![(usage.get() + free, usage.get())],
            || {
                allocations.set(allocations.get() + 1);
                usage.set(usage.get() + BUDGET_PROBE_BYTES);
                Some(())
            },
            |()| usage.set(usage.get() - BUDGET_PROBE_BYTES),
        );
        (ceiling, allocations.get())
    }

    /// The skip's boundary, on a driver whose free figure never drops (so only the skip can say
    /// `None`): one byte under [`BUDGET_PROBE_MIN_FREE`] the probe allocates nothing and sets no
    /// ceiling; at exactly it the probe runs and sets the ceiling.
    #[test]
    fn the_probe_skip_starts_below_its_minimum_free() {
        assert_eq!(anv_ceiling_at(BUDGET_PROBE_MIN_FREE - 1), (None, 0));
        assert_eq!(
            anv_ceiling_at(BUDGET_PROBE_MIN_FREE),
            (
                Some(vec![BUDGET_PROBE_MIN_FREE]),
                BUDGET_PROBE_ROUNDS as u64
            )
        );
    }

    /// Only the heap the probe allocates into is measured. A discrete card with its device-local
    /// heap nearly full beside a free host heap: the sum of the two has room for the probe, but
    /// the probe's heap does not, so an honest driver's drop would stop at the little left there.
    /// No measurement, no ceiling.
    #[test]
    fn a_full_probe_heap_beside_a_free_one_sets_no_ceiling() {
        const MIB: u64 = 1 << 20;
        const GIB: u64 = 1 << 30;
        let vram_usage = std::cell::Cell::new(0u64);
        // Honest: the device-local heap's budget is fixed at 10 MiB above what the process held.
        let read = || vec![(10 * MIB, vram_usage.get()), (16 * GIB, 0)];
        let ceiling = budget_ceiling(
            0,
            read,
            || {
                vram_usage.set(vram_usage.get() + BUDGET_PROBE_BYTES);
                Some(())
            },
            |()| vram_usage.set(vram_usage.get() - BUDGET_PROBE_BYTES),
        );
        assert_eq!(ceiling, None);
        assert_eq!(vram_usage.get(), 0);
    }

    /// The probe leaves nothing allocated, and a drop of exactly [`BUDGET_PROBE_THRESHOLD`] still
    /// counts as tracking.
    #[test]
    fn the_budget_probe_frees_what_it_takes() {
        const GIB: u64 = 1 << 30;
        let heap = FakeHeap::new(BudgetShape::Anv, 16 * GIB, 6 * GIB);
        heap.ceiling();
        assert_eq!(heap.usage.get(), 0);
        let half = std::cell::Cell::new(0u64);
        let ceiling = budget_ceiling(
            0,
            || vec![(10 * GIB, half.get())],
            || {
                half.set(BUDGET_PROBE_THRESHOLD);
                Some(())
            },
            |()| half.set(0),
        );
        assert_eq!(ceiling, None);
    }

    /// The budget probe runs on Mesa ANV with unified memory only: not on another driver, not
    /// without unified memory, and not where the driver id was never reported.
    #[test]
    fn the_budget_probe_runs_on_anv_with_unified_memory_only() {
        let probe = |driver_id, driver_id_reported| crate::caps::DeviceProbe {
            driver_id,
            driver_id_reported,
            ..Default::default()
        };
        let anv = probe(vk::DriverId::INTEL_OPEN_SOURCE_MESA, true);
        assert!(budget_probe_applies(&anv, true));
        assert!(!budget_probe_applies(&anv, false));
        assert!(!budget_probe_applies(
            &probe(vk::DriverId::INTEL_OPEN_SOURCE_MESA, false),
            true
        ));
        for other in [
            vk::DriverId::AMD_PROPRIETARY,
            vk::DriverId::MESA_RADV,
            vk::DriverId::INTEL_PROPRIETARY_WINDOWS,
            vk::DriverId::NVIDIA_PROPRIETARY,
        ] {
            assert!(!budget_probe_applies(&probe(other, true), true));
        }
    }

    /// Which ceiling a device gets follows `memory.wddm_budget_pct`: the WDDM cap on a Windows
    /// discrete device with a memory budget (every driver), none at 100, none off Windows, on
    /// unified memory or without a budget; the ANV probe still comes first. At 90 a 24 GiB heap
    /// is capped at 90% and a host heap is left alone.
    #[test]
    fn the_wddm_ceiling_follows_memory_wddm_budget_pct() {
        let probe = |driver_id| crate::caps::DeviceProbe {
            driver_id,
            driver_id_reported: true,
            ..Default::default()
        };
        let amd = probe(vk::DriverId::AMD_PROPRIETARY);
        let anv = probe(vk::DriverId::INTEL_OPEN_SOURCE_MESA);
        for driver in [
            vk::DriverId::AMD_PROPRIETARY,
            vk::DriverId::NVIDIA_PROPRIETARY,
            vk::DriverId::INTEL_PROPRIETARY_WINDOWS,
        ] {
            assert_eq!(
                ceiling_kind(true, &probe(driver), false, true, 85),
                CeilingKind::Wddm(85),
                "{driver:?}"
            );
        }
        assert_eq!(
            ceiling_kind(true, &amd, false, true, 90),
            CeilingKind::Wddm(90)
        );
        assert_eq!(
            ceiling_kind(true, &amd, false, true, 100),
            CeilingKind::None
        );
        assert_eq!(
            ceiling_kind(false, &amd, false, true, 85),
            CeilingKind::None
        );
        assert_eq!(ceiling_kind(true, &amd, true, true, 85), CeilingKind::None);
        assert_eq!(
            ceiling_kind(true, &amd, false, false, 85),
            CeilingKind::None
        );
        assert_eq!(
            ceiling_kind(false, &anv, true, true, 85),
            CeilingKind::AnvProbe
        );
        assert_eq!(
            ceiling_kind(true, &anv, true, true, 100),
            CeilingKind::AnvProbe
        );

        let vram_24g: u64 = 24 << 30;
        let host_64g: u64 = 64 << 30;
        assert_eq!(
            wddm_discrete_heap_ceilings(&[(host_64g, false), (vram_24g, true)], 90),
            vec![u64::MAX, (vram_24g as u128 * 90 / 100) as u64]
        );
        // A size that `size * pct` does not divide by 100 truncates: 1_000_000_007 * 90 / 100 is
        // 900_000_006.3.
        assert_eq!(
            wddm_discrete_heap_ceilings(&[(1_000_000_007, true)], 90),
            vec![900_000_006]
        );
    }

    /// `wait_for_reclaim` returns immediately with zero sleeps when availability rises right away,
    /// polls until at least 15/16 of the freed bytes appear when kernel BO reclaim is delayed (not
    /// exiting early at 3/4, which leaves 1 of 4 ring slots unreclaimed), is a no-op for zero freed
    /// bytes, and stops at `RECLAIM_POLL_MAX_STEPS` without hanging if the memory never returns.
    #[test]
    fn wait_for_reclaim_handles_immediate_delayed_zero_and_timeout() {
        let before: u64 = 1000 << 20;
        let ring: u64 = 128 << 20;
        let three_quarters: u64 = ring * 3 / 4; // 96 MiB (3 of 4 slots)
        let target: u64 = ring * 15 / 16; // 120 MiB

        // 1. Immediate reclaim: 0 sleeps, 1 read.
        let (mut reads, mut sleeps) = (0usize, 0usize);
        wait_for_reclaim(
            before,
            ring,
            || {
                reads += 1;
                before + ring
            },
            |_| sleeps += 1,
        );
        assert_eq!((reads, sleeps), (1, 0), "immediate reclaim must not sleep");

        // 2. Delayed reclaim: does not exit early at 3/4 (96 MiB), stops as soon as delta >= 15/16.
        let sequence = [
            before,                  // +0 ms: dip still hides freed bytes
            before + three_quarters, // +2 ms: 3 of 4 slots (96 MiB) -> must keep polling
            before + target - 1,     // +4 ms: still 1 byte short of 15/16
            before + target,         // +6 ms: hits 15/16 threshold (120 MiB) -> stop
            before + ring,           // must not be read
        ];
        let (mut idx, mut slept) = (0usize, Vec::new());
        wait_for_reclaim(
            before,
            ring,
            || {
                let v = sequence[idx];
                idx += 1;
                v
            },
            |d| slept.push(d),
        );
        assert_eq!(idx, 4, "must stop on the first reading >= 15/16");
        assert_eq!(slept, vec![RECLAIM_POLL_INTERVAL; 3]);

        // 3. Zero counted bytes: no reads, no sleeps.
        let (mut reads, mut sleeps) = (0usize, 0usize);
        wait_for_reclaim(
            before,
            0,
            || {
                reads += 1;
                before
            },
            |_| sleeps += 1,
        );
        assert_eq!((reads, sleeps), (0, 0), "zero bytes is a no-op");

        // 4. Timeout cap: stops at RECLAIM_POLL_MAX_STEPS sleeps without hanging.
        let (mut reads, mut sleeps) = (0usize, 0usize);
        wait_for_reclaim(
            before,
            ring,
            || {
                reads += 1;
                before
            },
            |_| sleeps += 1,
        );
        assert_eq!(sleeps, RECLAIM_POLL_MAX_STEPS);
        assert_eq!(reads, RECLAIM_POLL_MAX_STEPS + 1);
    }

    /// Windows WDDM discrete heap ceilings cap device-local heaps at the given percentage (85, the
    /// default, here) of their physical size, leave host heaps uncapped at `u64::MAX`, and
    /// compose with `heap_free` so both a lower live budget and the 85% ceiling are honored.
    #[test]
    fn wddm_discrete_heap_ceilings_cap_device_local_heaps_at_the_given_percent() {
        let vram_24g: u64 = 24 << 30;
        let host_64g: u64 = 64 << 30;
        let ceilings = wddm_discrete_heap_ceilings(&[(host_64g, false), (vram_24g, true)], 85);
        let expected_cap = (vram_24g as u128 * 17 / 20) as u64;
        assert_eq!(ceilings, vec![u64::MAX, expected_cap]);

        // Idle WDDM reading (~97% budget, 0.5 GiB usage) is held at the 85% ceiling.
        let idle_budget = (vram_24g as u128 * 97 / 100) as u64;
        let idle_usage = 512 << 20;
        assert_eq!(
            heap_free(idle_budget, idle_usage, vram_24g, Some(ceilings[1])),
            expected_cap - idle_usage,
            "idle 97% WDDM budget must be capped at 85%"
        );

        // A live budget that has already contracted below 85% (e.g. another app holding VRAM) is
        // still honored verbatim.
        let low_budget = (vram_24g as u128 * 75 / 100) as u64;
        let usage = 16 << 30;
        assert_eq!(
            heap_free(low_budget, usage, vram_24g, Some(ceilings[1])),
            low_budget - usage,
            "a live budget below the 85% ceiling must win over the ceiling"
        );

        // Host heap ceiling is `u64::MAX`, so its live budget is passed through untouched.
        let host_budget = 40 << 30;
        let host_usage = 8 << 30;
        assert_eq!(
            heap_free(host_budget, host_usage, host_64g, Some(ceilings[0])),
            host_budget - host_usage,
            "host heaps stay uncapped"
        );

        // Composing `WddmPhysical` with `INFR_VRAM_LIMIT` (`VramInfo::capped`):
        // - A small limit (4 GiB on a 24 GiB card with 0.5 GiB used and 24 GiB idle budget) sees
        //   real driver usage (~3.5 GiB available), NOT 0 from subtracting the 15% WDDM headroom.
        // - A large limit (22 GiB) is still clamped to the 85% WDDM physical ceiling (~19.9 GiB).
        let wddm = BudgetCeiling::WddmPhysical(ceilings);
        let heaps_idle = [
            HeapSnapshot {
                size: host_64g,
                device_local: false,
                reading: Some((host_budget, host_usage)),
            },
            HeapSnapshot {
                size: vram_24g,
                device_local: true,
                reading: Some((vram_24g, idle_usage)),
            },
        ];
        let small = vram_info_from(
            &heaps_idle,
            true,
            false,
            true,
            Some(&wddm),
            Some(SizeSpec::Bytes(4 << 30)),
        );
        assert_eq!(
            small.available,
            (4 << 30) - idle_usage,
            "a 4 GiB vram_limit on a 24 GiB WDDM card must leave ~3.5 GiB, not 0"
        );
        let large = vram_info_from(
            &heaps_idle,
            true,
            false,
            true,
            Some(&wddm),
            Some(SizeSpec::Bytes(22 << 30)),
        );
        assert_eq!(
            large.available,
            expected_cap - idle_usage,
            "a 22 GiB vram_limit on a 24 GiB WDDM card must still be capped at the 85% WDDM ceiling"
        );
    }

    /// The hard allocation guard and the VRAM-first KV placement decide against ONE budget. Every
    /// shape of reading the backend can take — a live driver figure, no live budget (its own
    /// tally), ANV's budget that grows with unwritten allocations, WDDM's idle `heapBudget` below
    /// the heap — with a non-default `memory.guard_headroom_mib`, yields a guard budget whose
    /// room is exactly the snapshot's [`VramInfo::alloc_room`], and [`kv_stays_in_vram`] admits a
    /// buffer one byte on either side of the boundary its own granularity leaves. Breaking either
    /// side's use of the headroom (or letting one subtract a constant of its own) flips a case
    /// here.
    #[test]
    fn the_guard_and_the_kv_placement_read_one_budget() {
        const GIB: u64 = 1 << 30;
        const HEADROOM: u64 = 40 << 20;
        let snap = |total: u64, available: u64, live: bool| VramInfo {
            total,
            available,
            live,
            uma: false,
            guard_headroom: HEADROOM,
            ..VramInfo::default()
        };
        let cases = [
            // A live driver budget (the RX 7900 XTX under RADV): `available` is the free figure.
            ("live", snap(24 * GIB, 20 * GIB, true)),
            // No VK_EXT_memory_budget: `available` is the whole heap and the guard counts this
            // backend's own tally as used.
            ("no-live", snap(2 * GIB, 2 * GIB, false)),
            // Mesa ANV on unified memory: the reported budget grows with unwritten allocations,
            // so its free figure is above the physical one and is still what the ceiling is cut
            // from.
            ("anv", snap(21 * GIB, 17 * GIB, true)),
            // A Windows discrete card: `heapBudget` starts near 97% of the heap.
            (
                "wddm",
                snap(24 * GIB, ((24 * GIB) as u128 * 97 / 100) as u64, true),
            ),
        ];
        let placed = SpillTally::default();
        for (name, v) in cases {
            // This backend's own tally, where it has no live budget; below the ceiling so the
            // room stays positive.
            let tracked = GIB;
            let (_, used, budget) = VulkanBackend::budget_snapshot_of(v, tracked);
            assert_eq!(
                v.alloc_room(),
                v.available - HEADROOM,
                "{name}: the ceiling the fit and the placement size against"
            );
            // The room the guard leaves for a new allocation. A live `used` is measured from the
            // same free figure `alloc_room` cuts the headroom from, so it cancels; without a live
            // budget `used` is this backend's tally, which comes off the ceiling.
            let room = budget - used;
            let expect = if v.live {
                v.alloc_room()
            } else {
                v.alloc_room() - tracked
            };
            assert_eq!(room, expect, "{name}: the guard's room is the ceiling's");
            assert_eq!(
                used,
                if v.live {
                    v.total - v.available
                } else {
                    tracked
                }
            );
            // `kv_stays_in_vram` is the same `pool::fits_budget` over the same figures: a buffer
            // that leaves the reserve and its own size free is placed, one byte larger is not, and
            // every buffer it places is one the guard admits.
            assert!(
                kv_stays_in_vram(used, budget, 0, room / 2, &placed, None, 0),
                "{name}: a buffer leaving room for another of its size must be placed"
            );
            assert!(
                !kv_stays_in_vram(used, budget, 0, room / 2 + 1, &placed, None, 0),
                "{name}: one byte past that must not be placed"
            );
            for want in [0, room / 4, room / 2] {
                assert!(
                    pool::admits(pool::Commit::Own(want), || (used, budget)),
                    "{name}: the guard must admit every buffer the placement takes"
                );
            }
            assert!(!pool::admits(pool::Commit::Own(room + 1), || (
                used, budget
            )));
        }
    }

    /// A snapshot's held activation buffers are room `available` reports and the guard does not
    /// have: [`VramInfo::alloc_room`] leaves them out, so a plan that sizes against it is one
    /// `pool::admits` takes. Pricing the plan against the free figure, as the seam did while it
    /// counted held activations as room, prices one the guard refuses — the MX550 failure this
    /// pins.
    #[test]
    fn held_activations_are_not_room_a_plan_may_count() {
        const GIB: u64 = 1 << 30;
        const HEADROOM: u64 = 40 << 20;
        const HELD: u64 = 64 << 20;
        let driver_free = GIB;
        // The free figure `vram()` reports: the driver's free bytes plus what the recycler holds.
        let v = VramInfo {
            total: 2 * GIB,
            available: driver_free + HELD,
            live: true,
            held: HELD,
            guard_headroom: HEADROOM,
            ..VramInfo::default()
        };
        // The guard's own figures: the live used excludes nothing (held buffers are allocated),
        // and its budget is the driver's free figure less the headroom.
        let used = v.total - driver_free;
        let budget = used + (driver_free - HEADROOM);
        assert_eq!(
            v.alloc_room(),
            driver_free - HEADROOM,
            "the ceiling is the driver's free figure minus the headroom, without the held bytes"
        );
        assert_eq!(
            v.alloc_room(),
            v.available - HELD - HEADROOM,
            "…which is the free figure less the held activations and the headroom"
        );
        assert!(
            pool::admits(pool::Commit::Own(v.alloc_room()), || (used, budget)),
            "a plan filling the ceiling is one the guard admits"
        );
        assert!(
            !pool::admits(pool::Commit::Own(v.alloc_room() + 1), || (used, budget)),
            "one byte past it is refused"
        );
        let counting_held = v.available - HEADROOM;
        assert!(
            counting_held > v.alloc_room(),
            "a plan counting the held activations as room prices past the ceiling: \
             {counting_held} vs {}",
            v.alloc_room()
        );
        assert!(
            !pool::admits(pool::Commit::Own(counting_held), || (used, budget)),
            "…and the guard refuses it, which is the failure this pins"
        );
    }

    /// The upload ring is priced at what the guard charges for it: its own bytes where the driver
    /// reports the staging heap's budget as the whole heap, twice them where it reports the budget
    /// below the heap's size and lowers it by what is allocated there (measured on the MX550,
    /// driver 620.85.02).
    #[test]
    fn the_upload_ring_is_priced_at_what_the_guard_charges_for_it() {
        let counted =
            staging_ring_vram_bytes_from(256 << 20, RING_SLOTS as u64, RING_SLOT_BYTES as u64);
        assert_eq!(counted, 4 * 32 * (1 << 20));
        assert_eq!(
            staging_ring_price_from(counted, false),
            counted,
            "a budget at the heap's size charges the ring its bytes"
        );
        assert_eq!(
            staging_ring_price_from(counted, true),
            2 * counted,
            "a budget below the heap's size, lowered by what is allocated, charges twice"
        );
        assert_eq!(
            staging_ring_price_from(0, true),
            0,
            "no counted ring costs nothing"
        );
        assert_eq!(
            staging_ring_price_from(u64::MAX, true),
            u64::MAX,
            "saturates, never wraps"
        );
    }

    /// The price follows the budget the guard reads — `min(heapBudget, ceiling)` — and not the
    /// driver's raw `heapBudget`: a heap whose reported budget is its whole size still prices a
    /// ring at twice its bytes where the ceiling binds below the size (the Windows WDDM cap), and
    /// at its bytes once where nothing is clamped. Each arm is a synthetic (memory properties,
    /// reading) pair.
    #[test]
    fn the_staging_ring_price_follows_the_budget_the_guard_reads() {
        const MIB: u64 = 1 << 20;
        use vk::MemoryPropertyFlags as F;
        let bar = F::DEVICE_LOCAL | F::HOST_VISIBLE | F::HOST_COHERENT;
        let heap = 246 * MIB;
        let mut mp = vk::PhysicalDeviceMemoryProperties {
            memory_type_count: 2,
            memory_heap_count: 3,
            ..Default::default()
        };
        // Heap 0: separate small BAR window; heap 1: system RAM; heap 2: main device VRAM.
        mp.memory_heaps[0].flags = vk::MemoryHeapFlags::DEVICE_LOCAL;
        mp.memory_heaps[0].size = heap;
        mp.memory_heaps[1].size = 16 << 30;
        mp.memory_heaps[2].flags = vk::MemoryHeapFlags::DEVICE_LOCAL;
        mp.memory_heaps[2].size = 2048 * MIB;
        mp.memory_types[0] = vk::MemoryType {
            property_flags: bar,
            heap_index: 0,
        };
        mp.memory_types[1] = vk::MemoryType {
            property_flags: F::HOST_VISIBLE | F::HOST_COHERENT,
            heap_index: 1,
        };
        let counted = 128 * MIB;
        let price = |reading: &[(u64, u64)], ceiling: Option<u64>| {
            staging_ring_price_from(
                counted,
                staging_heap_budget_below_size_from(&mp, reading, |_| ceiling),
            )
        };
        // The budget is the whole heap and the guard holds no ceiling: the ring costs its bytes.
        assert_eq!(price(&[(heap, 0)], None), counted);
        // The budget is below the heap's size: the driver lowers it by what is allocated there.
        assert_eq!(price(&[(heap - 64 * MIB, 0)], None), 2 * counted);
        // The ceiling binds below the heap's size (the WDDM cap): the budget the guard reads is
        // the ceiling, so the ring is priced at twice its bytes — the conservative direction.
        let wddm = heap * 85 / 100;
        assert_eq!(heap_budget(heap, Some(wddm)), wddm);
        assert_eq!(
            heap_free(heap, 0, heap, Some(wddm)),
            wddm,
            "the ceiling, not the heap, is the guard's budget here"
        );
        assert_eq!(price(&[(heap, 0)], Some(wddm)), 2 * counted);
        // A reading with no figure for the heap (a device without VK_EXT_memory_budget) says
        // nothing about the budget, and a budget above the heap's size is not below it.
        assert_eq!(price(&[], None), counted);
        assert_eq!(price(&[(heap + MIB, 0)], None), counted);
        // ReBAR: when the staging type lives in the main VRAM heap (`size >= largest_local`),
        // desktop VRAM usage puts `heapBudget < heap.size` without double-charging the ring.
        mp.memory_types[0].heap_index = 2;
        assert!(
            !staging_heap_budget_below_size_from(
                &mp,
                &[(heap, 0), (16 << 30, 0), (1900 * MIB, 0)],
                |_| None
            ),
            "ReBAR main VRAM heap is not double-charged when heapBudget < heap.size"
        );
        // No DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT type: no counted staging heap at all.
        mp.memory_types[0].heap_index = 0;
        mp.memory_types[0].property_flags = F::DEVICE_LOCAL;
        assert!(
            !staging_heap_budget_below_size_from(&mp, &[(MIB, 0)], |_| None),
            "a device with no counted staging heap has no budget to read"
        );
    }

    /// An attempt's rounds are taken at their largest when they agree, and not at all when they
    /// disagree or any lies past what one allocation can commit: rounds that all saw the same
    /// gigabytes of another backend's memory land agree, and must still be refused.
    #[test]
    fn a_probe_attempt_takes_agreeing_plausible_rounds_at_their_largest() {
        let size = KV_PROBE_EXACT;
        assert_eq!(
            probe_attempt_commit(&[size, size + 4096, size], size),
            Some(size + 4096)
        );
        assert_eq!(
            probe_attempt_commit(&[size, size + KV_COST_PROBE_SPREAD + 1, size], size),
            None,
            "rounds further apart than the spread"
        );
        let past = size + KV_COST_PROBE_MAX_OVER + 1;
        assert_eq!(
            probe_attempt_commit(&[past, past, past], size),
            None,
            "agreeing rounds past what an allocation can commit"
        );
        assert_eq!(
            probe_attempt_commit(&[size, size + KV_COST_PROBE_SPREAD], size),
            Some(size + KV_COST_PROBE_SPREAD),
            "rounds exactly the spread apart"
        );
        let edge = size + KV_COST_PROBE_MAX_OVER;
        assert_eq!(probe_attempt_commit(&[edge, edge, edge], size), Some(edge));
        assert_eq!(probe_attempt_commit(&[], size), None, "no rounds");
    }

    /// The most a KV buffer of `size` bytes may be priced past what it commits by `cost`: a small
    /// one (below `cost`'s split) one [`KV_PROBE_EXACT`], a large one one [`KV_LARGE_FROM`] (the
    /// most a large-page step rounds it up by) and a [`KV_PRICE_SLACK_PART`]th of its size, for
    /// steps coarser than a large page. A price past that is a probe that measured something
    /// other than the buffer.
    fn kv_price_slack(size: u64, cost: &KvAllocCost) -> u64 {
        if size < cost.large_from() {
            KV_PROBE_EXACT
        } else {
            KV_LARGE_FROM + size / KV_PRICE_SLACK_PART
        }
    }

    /// The share of its size [`kv_price_slack`] lets a large buffer be priced past what it
    /// commits beyond one large page.
    const KV_PRICE_SLACK_PART: u64 = 16;

    /// The cost the probes support, on hand-made drivers, each a commitment for every size and
    /// each probe at memory-requirements alignment 16. Every size of a sweep through both
    /// classes and across both splits, not only the probes, is priced at no less than its driver
    /// commits, and at no more than the GPU test's slack past it; and:
    /// - the figures RADV gave on the integrated GPU (every allocation rounded up to 4 KiB) price
    ///   both classes at 4 KiB with no overhead;
    /// - a driver mapping large allocations with 2 MiB pages charges that step to the large class
    ///   only, so a placeholder still costs a page, not 2 MiB;
    /// - a driver whose pages grow past `KV_PROBE_MID` splits the classes just past it, so a
    ///   placeholder still costs the smaller page, and that growth is not read as a cost per
    ///   allocation; one whose pages grow below it prices its small class at the page there;
    /// - a fixed cost per allocation is added to every buffer, an exact page multiple included,
    ///   also where it is larger than a page;
    /// - nothing measured takes the guesses.
    #[test]
    fn kv_alloc_cost_prices_every_probe_by_its_class() {
        const KIB: u64 = 1 << 10;
        const MIB: u64 = 1 << 20;
        let pages = |small: u64, large: u64, from: u64, overhead: u64| {
            move |size: u64| {
                size.next_multiple_of(if size < from { small } else { large }) + overhead
            }
        };
        // A hand-made driver: its name, what it commits for every size, and the cost pinned for it.
        type Driver = (&'static str, Box<dyn Fn(u64) -> u64>, Option<KvAllocCost>);
        let cases: [Driver; 9] = [
            (
                "4 KiB pages",
                Box::new(pages(4 * KIB, 4 * KIB, 0, 0)),
                Some(KvAllocCost::new(4 * KIB, 4 * KIB, 2 * MIB, 0)),
            ),
            (
                "2 MiB pages from 2 MiB",
                Box::new(pages(4 * KIB, 2 * MIB, 2 * MIB, 0)),
                Some(KvAllocCost::new(4 * KIB, 2 * MIB, 2 * MIB, 0)),
            ),
            (
                "64 KiB pages past 64 KiB",
                Box::new(pages(4 * KIB, 64 * KIB, 64 * KIB + 1, 0)),
                Some(KvAllocCost::new(4 * KIB, 64 * KIB, KV_PROBE_MID + 1, 0)),
            ),
            (
                "64 KiB pages from 32 KiB",
                Box::new(pages(4 * KIB, 64 * KIB, 32 * KIB, 0)),
                Some(KvAllocCost::new(64 * KIB, 64 * KIB, 2 * MIB, 0)),
            ),
            (
                "32 KiB pages from 16 KiB",
                Box::new(pages(4 * KIB, 32 * KIB, 16 * KIB, 0)),
                None,
            ),
            (
                "4 KiB pages below 64 KiB, 256 KiB from it (the AMD Windows driver)",
                Box::new(pages(4 * KIB, 256 * KIB, 64 * KIB, 0)),
                Some(KvAllocCost::new(16, 256 * KIB, KV_PROBE_MID + 1, 4092)),
            ),
            (
                "64 KiB pages, 2 MiB from 2 MiB (the NVIDIA MX550)",
                Box::new(pages(64 * KIB, 2 * MIB, 2 * MIB, 0)),
                Some(KvAllocCost::new(64 * KIB, 2 * MIB, 2 * MIB, 0)),
            ),
            (
                "512 B per allocation",
                Box::new(pages(4 * KIB, 4 * KIB, 0, 512)),
                Some(KvAllocCost::new(4 * KIB, 4 * KIB, 2 * MIB, 512)),
            ),
            (
                "8 KiB per allocation, past the page",
                Box::new(pages(4 * KIB, 4 * KIB, 0, 8 * KIB)),
                Some(KvAllocCost::new(4 * KIB, 4 * KIB, 2 * MIB, 8 * KIB)),
            ),
        ];
        let sweep = [
            4,
            16,
            100,
            4096,
            4100,
            20_000,
            30_000,
            33_000,
            40_000,
            KV_PROBE_EXACT / 2,
            KV_PROBE_MID,
            KV_PROBE_EXACT - 4,
            KV_PROBE_EXACT,
            KV_PROBE_EXACT + 4,
            73_728,
            100_000,
            MIB,
            MIB + 4,
            2 * MIB - 4,
            2 * MIB,
            2 * MIB + 4,
            3 * MIB,
            5 * MIB + 12,
            48 * MIB + 8,
        ];
        let probes = |commit: &dyn Fn(u64) -> u64| -> Vec<KvProbe> {
            KV_COST_PROBES
                .iter()
                .map(|&size| KvProbe {
                    size,
                    alignment: 16,
                    committed: Some(commit(size)),
                })
                .collect()
        };
        for (name, commit, want) in &cases {
            let (cost, measured) = kv_alloc_cost_from(&probes(commit.as_ref()));
            assert!(measured, "{name}");
            if let Some(want) = want {
                assert_eq!(cost, *want, "{name}");
            }
            for size in sweep {
                let (priced, c) = (cost.committed(size), commit(size));
                let slack = kv_price_slack(size, &cost);
                assert!(
                    priced >= c,
                    "{name}: {size} B priced {priced} under the {c} committed, by {cost:?}"
                );
                assert!(
                    priced <= c + slack,
                    "{name}: {size} B priced {priced}, more than {slack} B past the {c} committed, \
                     by {cost:?}"
                );
            }
        }
        assert_eq!(
            KvAllocCost::new(4 * KIB, 4 * KIB, 2 * MIB, 512).committed(64 * KIB),
            64 * KIB + 512
        );
        let unmeasured: Vec<KvProbe> = KV_COST_PROBES
            .iter()
            .map(|&size| KvProbe {
                size,
                alignment: 16,
                committed: None,
            })
            .collect();
        assert_eq!(
            kv_alloc_cost_from(&unmeasured),
            (
                KvAllocCost::new(
                    KV_SMALL_STEP_UNMEASURED,
                    KV_LARGE_STEP_UNMEASURED,
                    KV_LARGE_FROM,
                    0
                ),
                false
            )
        );
    }

    /// A KV allocation is refused by name, with the count and the limit, at the device's
    /// `maxMemoryAllocationCount` (4096 is the minimum Vulkan guarantees), and admitted below it.
    #[test]
    fn kv_allocation_past_the_allocation_count_is_refused() {
        const LIMIT: u64 = 4096;
        assert!(admit_memory_allocation(LIMIT - 1, LIMIT).is_ok());
        for live in [LIMIT, LIMIT + 1] {
            let msg = admit_memory_allocation(live, LIMIT)
                .expect_err("an allocation past the limit must be refused")
                .to_string();
            assert!(
                msg.contains(&format!("allocation {} of the {LIMIT}", live + 1))
                    && msg.contains("maxMemoryAllocationCount"),
                "{msg}"
            );
        }
    }

    /// Every KV buffer has its own allocation, and what the device commits for it is never above
    /// what `Backend::kv_alloc_cost` prices it at — at sizes the probes do not use, in both
    /// classes: a short word, an exact page multiple, an exact multiple the size of a small
    /// recurrent state, a size off any page boundary, an exact 3 MiB, one off a boundary above
    /// 2 MiB, and one past the largest probe. Measured off the process heap usage
    /// (`VK_EXT_memory_budget`), so skipped, saying so, on a device where the cost could not be
    /// measured; where it was, a buffer must move the usage. Before KV buffers were dedicated, the
    /// first small one opened a shared block of the pool's, far past its price, and several
    /// shared one allocation.
    ///
    /// Nor is a buffer priced further past what it commits than [`kv_price_slack`] allows: a price
    /// past that is a probe that measured something other than the buffer, and it refuses
    /// contexts that fit.
    #[test]
    #[ignore = "requires a Vulkan-capable GPU"]
    fn kv_buffers_commit_no_more_than_their_price() {
        let Some(be) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
            return;
        };
        let (cost, measured) = be.shared.kv_alloc_cost();
        if !measured {
            eprintln!(
                "skip: this device reports no usable heap usage, so the KV commitment is \
                 unmeasured (priced by the guess {cost:?})"
            );
            return;
        }
        const N: u64 = 8;
        const ROUNDS: usize = 5;
        let usage = || process_heap_usage(&be.shared).expect("measured, so the usage is read");
        // Memory the driver sets up on a first allocation is not this test's subject.
        drop(
            be.make_alloc(16, BufferUsage::KvCache)
                .expect("KvCache alloc"),
        );
        for size in [
            16usize,
            4096,
            73_728,
            100_000,
            3 << 20,
            (5 << 20) + 12,
            (48 << 20) + 8,
        ] {
            // The heap usage is the whole process's: under nextest (the gate's runner) that is
            // this test alone, but a test thread allocating or freeing beside it under
            // `cargo test` lands in the figure, so the median of a few rounds is taken.
            let mut rounds = Vec::with_capacity(ROUNDS);
            let mut allocs = 0;
            for _ in 0..ROUNDS {
                let (before, allocs_before) = (usage(), be.device_memory_allocations());
                let bufs: Vec<VkBuffer> = (0..N)
                    .map(|_| {
                        be.make_alloc(size, BufferUsage::KvCache)
                            .expect("KvCache alloc")
                    })
                    .collect();
                rounds.push(usage().saturating_sub(before));
                allocs = be.device_memory_allocations() - allocs_before;
                drop(bufs);
            }
            rounds.sort_unstable();
            let committed = rounds[ROUNDS / 2];
            let priced = N * cost.committed(size as u64);
            eprintln!(
                "{N} KV buffers of {size} B: {allocs} allocations, committed {committed} B \
                 ({} B per buffer past its size), priced {priced} B by {cost:?}",
                (committed / N).saturating_sub(size as u64)
            );
            assert_eq!(
                allocs, N,
                "{size} B: every KV buffer must be its own allocation"
            );
            assert!(
                committed >= N * size as u64,
                "{size} B: {N} KV buffers moved the heap usage by only {committed} B"
            );
            assert!(
                committed <= priced,
                "{size} B: {N} KV buffers committed {committed} B, past the {priced} B priced"
            );
            let slack = N * kv_price_slack(size as u64, &cost);
            assert!(
                priced <= committed + slack,
                "{size} B: {N} KV buffers committed {committed} B and are priced {priced} B by \
                 {cost:?}, more than {slack} B past it"
            );
        }
    }

    /// Slice 0 of the KV-cache u64/BDA migration (issue #74): pure allocator-seam enablement — a
    /// `BufferUsage::KvCache` allocation (the exact usage class `infr-llama`'s `kbufs[l]`/
    /// `vbufs[l]`, their `fork()`/MTP-checkpoint/MTP-draft twins all route through as of this
    /// slice) must report `Some(device_addr)`. `kbufs` itself is `pub(super)` inside
    /// `infr_llama::seam` (invisible to any integration test), so this exercises the mechanism
    /// those call sites share rather than a live model session — exactly the "allocator seam
    /// only, zero behavioral change" scope of this slice (no kernel reads this address yet).
    #[test]
    #[ignore = "requires a Vulkan-capable GPU"]
    fn kv_cache_buffer_reports_device_addr() {
        let Some(be) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
            return;
        };
        // Two independent buffers, mirroring a K/V pair for one layer. UNLIKE the resident-weight
        // BDA arena, KV buffers are deliberately NOT consolidated into one shared block (see
        // `make_alloc`'s `KvCache` arm) — each is its own object with its own dedicated
        // allocation, so their addresses must be distinct, non-null VkDeviceAddress values.
        let kbuf = be.alloc(4096, BufferUsage::KvCache).expect("KvCache alloc");
        let vbuf = be.alloc(4096, BufferUsage::KvCache).expect("KvCache alloc");
        let kaddr = kbuf
            .device_addr()
            .expect("kbuf must report Some(device_addr)");
        let vaddr = vbuf
            .device_addr()
            .expect("vbuf must report Some(device_addr)");
        assert_ne!(
            kaddr, 0,
            "device_addr must be a real (non-null) VkDeviceAddress"
        );
        assert_ne!(
            vaddr, 0,
            "device_addr must be a real (non-null) VkDeviceAddress"
        );
        assert_ne!(
            kaddr, vaddr,
            "K and V buffers must be independent objects, not shared/aliased"
        );

        // The buffer is still an ordinary bound-descriptor-usable SSBO — upload/download work
        // exactly as before (zero behavioral change to the actual KV read/write path; this slice
        // only adds the address, no kernel forks on it yet).
        let data: Vec<u8> = (0..4096u32).map(|i| i as u8).collect();
        be.upload(kbuf.as_ref(), &data).expect("upload");
        let mut back = vec![0u8; 4096];
        be.download(kbuf.as_ref(), &mut back).expect("download");
        assert_eq!(
            back, data,
            "KvCache buffer upload/download round-trip mismatch"
        );

        // A plain Activations alloc must still report no address — smallest blast radius: only
        // KvCache buffers gain one, not every scratch/partial/logits allocation in the engine.
        let act = be
            .alloc(64, BufferUsage::Activations)
            .expect("Activations alloc");
        assert!(
            act.device_addr().is_none(),
            "an ordinary Activations buffer must not report a device_addr"
        );
    }

    /// Dropping the backend must actually drop `VulkanShared` (device, allocator, weight arena —
    /// i.e. free the VRAM) even after a paged-MoE session was installed. The session's arena/LUT/
    /// ring buffers each hold an `Arc<VulkanShared>` clone, so parking the session ON
    /// `VulkanShared` formed an Arc cycle that leaked the whole device (~23 GiB after the Scout
    /// paged test) until process exit — every later model load in the same process then hit the
    /// VRAM budget guard with "N GiB already in use" (the cpu_backend gpu_ suite flake).
    #[test]
    #[ignore = "requires a Vulkan-capable GPU"]
    fn backend_drop_frees_device_after_moe_pager() {
        let Some(be) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
            return;
        };
        be.init_moe_pager(crate::pager::MoePagerLayout {
            n_blocks: 4,
            pools: vec![crate::pager::MoePoolSpec {
                role: crate::pager::Role::Gate,
                slot_bytes: 4096,
                n_slots: 2,
                host: None,
            }],
            ring_bytes: 1 << 20,
        })
        .expect("init_moe_pager");
        let weak = Arc::downgrade(&be.shared);
        drop(be);
        assert!(
            weak.upgrade().is_none(),
            "VulkanShared leaked after dropping the backend (Arc cycle via the paged-MoE session)"
        );
    }

    /// GPU f32 matmul correctness: compares `VulkanBackend::matmul_f32` against a CPU
    /// reference; asserts max relative error < 1e-3.
    ///
    /// Run with: `cargo test -p infr-vulkan -- --ignored --nocapture`
    #[test]
    #[ignore = "requires a Vulkan-capable GPU"]
    fn test_matmul_f32() {
        let backend = VulkanBackend::new().expect("VulkanBackend::new failed");
        let caps = backend.capabilities();
        println!("device: {}", caps.name);

        let (m, k, n) = (32usize, 32usize, 32usize);
        let a: Vec<f32> = (0..m * k).map(|i| (i as f32) * 0.01).collect();
        // Different from `a`, so a kernel that read A in place of B cannot match the reference.
        let b: Vec<f32> = (0..k * n).map(|i| 1.0 - (i % 37) as f32 * 0.03).collect();

        // CPU reference
        let mut c_ref = vec![0.0f32; m * n];
        for i in 0..m {
            for j in 0..n {
                let mut sum = 0.0f32;
                for kk in 0..k {
                    sum += a[i * k + kk] * b[kk * n + j];
                }
                c_ref[i * n + j] = sum;
            }
        }

        let c_gpu = backend
            .matmul_f32(&a, &b, m, k, n)
            .expect("matmul_f32 failed");

        let max_abs = c_gpu
            .iter()
            .zip(c_ref.iter())
            .map(|(g, r)| (*g - r).abs())
            .fold(0.0f32, infr_testkit::nan_max);
        let max_ref = c_ref
            .iter()
            .map(|r| r.abs())
            .fold(0.0f32, infr_testkit::nan_max);
        let rel_err = if max_ref > 1e-6 {
            max_abs / max_ref
        } else {
            max_abs
        };

        println!("matmul {m}×{k}×{n}: max_rel_err = {rel_err:.2e}");
        assert!(rel_err < 1e-3, "matmul rel error too large: {rel_err:.2e}");
        println!("matmul GPU test PASS");
    }

    /// End-to-end roundtrip: init → alloc (device-local) → upload → download → assert.
    ///
    /// Marked `#[ignore]` so CI without a GPU passes; run manually with:
    /// ```text
    /// cargo test -p infr-vulkan -- --ignored --nocapture
    /// ```
    #[test]
    #[ignore = "requires a Vulkan-capable GPU"]
    fn roundtrip_upload_download() {
        let backend = VulkanBackend::new().expect("VulkanBackend::new failed");

        let caps = backend.capabilities();
        println!("=== Capabilities ===\n{caps:#?}\n");

        const N: usize = 1024;
        // Pattern: bytes 0x00..0xFF repeating.
        let pattern: Vec<u8> = (0..N).map(|i| (i % 256) as u8).collect();

        // Alloc a device-local buffer (exercises the staging copy path).
        let buf = backend
            .alloc(N, BufferUsage::Weights)
            .expect("alloc Weights buffer");

        backend
            .upload(buf.as_ref(), &pattern)
            .expect("upload host→device");

        let mut got = vec![0u8; N];
        backend
            .download(buf.as_ref(), &mut got)
            .expect("download device→host");

        assert_eq!(pattern, got, "roundtrip data mismatch at 1024 bytes");

        backend.sync().expect("sync");

        println!("roundtrip OK — {N} bytes match");
    }
}

// qwen35 (Qwen3.5) SSM kernels: the GPU conv1d+SiLU and gated-DeltaNet recurrence must match the CPU
// reference. `#[ignore]`d like the rest of the GPU suite: a self-skip without a device would be
// reported as a pass by CI, whose runners have none.
#[cfg(test)]
mod ssm_tests {
    use super::*;
    use infr_core::backend::{Buffer, BufferUsage};

    fn sigmoid(x: f32) -> f32 {
        1.0 / (1.0 + (-x).exp())
    }
    fn softplus(x: f32) -> f32 {
        x.max(0.0) + (-x.abs()).exp().ln_1p()
    }
    fn det(n: usize, seed: f32) -> Vec<f32> {
        (0..n).map(|i| (i as f32 * 0.137 + seed).sin()).collect()
    }
    fn dev(be: &VulkanBackend, data: &[f32]) -> Box<dyn Buffer> {
        let b = be
            .alloc((data.len() * 4).max(4), BufferUsage::Activations)
            .unwrap();
        be.upload(b.as_ref(), bytemuck::cast_slice(data)).unwrap();
        b
    }
    fn read(be: &VulkanBackend, buf: &dyn Buffer, n: usize) -> Vec<f32> {
        let mut bytes = vec![0u8; n * 4];
        be.download(buf, &mut bytes).unwrap();
        bytemuck::cast_slice(&bytes).to_vec()
    }
    fn maxerr(a: &[f32], b: &[f32]) -> f32 {
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0, infr_testkit::nan_max)
    }

    #[test]
    #[ignore = "requires a Vulkan GPU"]
    fn softcap_matches_cpu() {
        let Some(be) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
            return;
        };
        let (n, cap) = (100usize, 30.0f32);
        let x = det(n, 0.5);
        let out_cpu: Vec<f32> = x.iter().map(|&v| cap * (v / cap).tanh()).collect();
        let xb = dev(&be, &x);
        let ob = be.alloc(n * 4, BufferUsage::Activations).unwrap();
        let rec = be.recorder().unwrap();
        rec.softcap(xb.as_ref(), ob.as_ref(), cap, n);
        rec.finish().unwrap();
        let out_gpu = read(&be, ob.as_ref(), n);
        let e = maxerr(&out_cpu, &out_gpu);
        assert!(e < 1e-4, "softcap err {e}");
    }

    #[test]
    #[ignore = "requires a Vulkan GPU"]
    fn deltanet_matches_cpu() {
        let Some(be) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
            return;
        };
        let (nv, nk, kd, vd) = (4usize, 2usize, 8usize, 8usize);
        let eps = 1e-6f32;
        let q = det(nk * kd, 0.1);
        let k = det(nk * kd, 0.7);
        let v = det(nv * vd, 1.3);
        let blog = det(nv, 2.0);
        let alpha = det(nv, 0.5);
        let acoef: Vec<f32> = (0..nv).map(|i| -(0.2 + 0.1 * i as f32)).collect();
        let dtbias = det(nv, -0.3);
        let state0 = det(nv * kd * vd, 0.05);

        // CPU reference (mirrors shaders/deltanet.comp + the qwen35 CPU mixer).
        let qscale = 1.0 / (kd as f32).sqrt();
        let mut s = state0.clone();
        let mut out_cpu = vec![0f32; nv * vd];
        for h in 0..nv {
            let khid = h % nk;
            let mut qh = q[khid * kd..khid * kd + kd].to_vec();
            let mut kh = k[khid * kd..khid * kd + kd].to_vec();
            let qn = (qh.iter().map(|x| x * x).sum::<f32>() + eps).sqrt();
            let kn = (kh.iter().map(|x| x * x).sum::<f32>() + eps).sqrt();
            for x in qh.iter_mut() {
                *x = *x / qn * qscale;
            }
            for x in kh.iter_mut() {
                *x /= kn;
            }
            let beta = sigmoid(blog[h]);
            let decay = (acoef[h] * softplus(alpha[h] + dtbias[h])).exp();
            let sb = h * kd * vd;
            for d in 0..vd {
                let mut kvv = 0.0;
                for kk in 0..kd {
                    let sv = s[sb + kk * vd + d] * decay;
                    s[sb + kk * vd + d] = sv;
                    kvv += kh[kk] * sv;
                }
                let delta = (v[h * vd + d] - kvv) * beta;
                let mut o = 0.0;
                for kk in 0..kd {
                    let sv = s[sb + kk * vd + d] + kh[kk] * delta;
                    s[sb + kk * vd + d] = sv;
                    o += qh[kk] * sv;
                }
                out_cpu[h * vd + d] = o;
            }
        }

        let (qb, kb, vb) = (dev(&be, &q), dev(&be, &k), dev(&be, &v));
        let (bb, ab) = (dev(&be, &blog), dev(&be, &alpha));
        let (acb, dtb) = (dev(&be, &acoef), dev(&be, &dtbias));
        let sbuf = dev(&be, &state0);
        let ob = be.alloc(nv * vd * 4, BufferUsage::Activations).unwrap();
        let rec = be.recorder().unwrap();
        rec.deltanet(
            qb.as_ref(),
            kb.as_ref(),
            vb.as_ref(),
            bb.as_ref(),
            ab.as_ref(),
            acb.as_ref(),
            dtb.as_ref(),
            sbuf.as_ref(),
            ob.as_ref(),
            1, // rows: single-token bespoke path
            nv,
            nk,
            kd,
            vd,
            eps,
        );
        rec.finish().unwrap();
        let out_gpu = read(&be, ob.as_ref(), nv * vd);
        let s_gpu = read(&be, sbuf.as_ref(), nv * kd * vd);
        assert!(
            maxerr(&out_cpu, &out_gpu) < 1e-4,
            "deltanet out err {}",
            maxerr(&out_cpu, &out_gpu)
        );
        assert!(
            maxerr(&s, &s_gpu) < 1e-4,
            "deltanet state err {}",
            maxerr(&s, &s_gpu)
        );
    }

    #[test]
    #[ignore = "requires a Vulkan GPU"]
    fn conv1d_silu_matches_cpu() {
        let Some(be) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
            return;
        };
        let (cc, kconv) = (40usize, 4usize);
        let qkv = det(cc, 0.2);
        let w = det(cc * kconv, 1.1);
        let state0 = det((kconv - 1) * cc, 0.3);

        // CPU reference (mirrors shaders/conv1d_silu.comp).
        let mut st = state0.clone();
        let mut out_cpu = vec![0f32; cc];
        let km1 = kconv - 1;
        for ch in 0..cc {
            let mut acc = 0.0;
            for k in 0..km1 {
                acc += st[k * cc + ch] * w[ch * kconv + k];
            }
            acc += qkv[ch] * w[ch * kconv + km1];
            out_cpu[ch] = acc * sigmoid(acc);
            for k in 0..km1 - 1 {
                st[k * cc + ch] = st[(k + 1) * cc + ch];
            }
            st[(km1 - 1) * cc + ch] = qkv[ch];
        }

        let xb = dev(&be, &qkv);
        // `rec.conv1d_silu` resolves the weight's own BDA device address (resident-BDA — see that
        // fn's doc), so `wb` must be a real `BufferUsage::Weights` allocation, not a plain
        // activation buffer (which has no `device_addr()`).
        let wb = be.upload_weight(&w).unwrap();
        let sbuf = dev(&be, &state0);
        let ob = be.alloc(cc * 4, BufferUsage::Activations).unwrap();
        let rec = be.recorder().unwrap();
        rec.conv1d_silu(
            xb.as_ref(),
            wb.as_ref(),
            sbuf.as_ref(),
            ob.as_ref(),
            1, // rows: single-token bespoke path
            cc,
            kconv,
        );
        rec.finish().unwrap();
        let out_gpu = read(&be, ob.as_ref(), cc);
        let s_gpu = read(&be, sbuf.as_ref(), (kconv - 1) * cc);
        assert!(
            maxerr(&out_cpu, &out_gpu) < 1e-5,
            "conv out err {}",
            maxerr(&out_cpu, &out_gpu)
        );
        assert!(
            maxerr(&st, &s_gpu) < 1e-5,
            "conv state err {}",
            maxerr(&st, &s_gpu)
        );
    }
}
