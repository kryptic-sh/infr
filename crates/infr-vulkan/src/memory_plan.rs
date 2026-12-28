//! Per-device memory placement plan and per-heap accounting.
//!
//! [`MemoryPlan`] is resolved once when a Vulkan device opens, from its
//! `VkPhysicalDeviceMemoryProperties`, whether it is unified memory, and the `memoryTypeBits`
//! reported for storage and device-address buffers. Every allocation queries this plan for its
//! pinned memory type (and optional fallback) instead of letting each call site re-derive a
//! `Location` or re-query memory properties from the driver, and charges/releases its live bytes
//! against the Vulkan heap it actually landed in.

use std::fmt::Write as _;
use std::sync::atomic::{AtomicU64, Ordering};

use ash::vk;
use heapr_vulkan::{Location, memory_type_for};

use crate::tuning::TuningReport;
use crate::{
    fmt_bytes, heap_counted, host_mappable, reported_heaps, reported_types, system_ring_type,
};

const DL: vk::MemoryPropertyFlags = vk::MemoryPropertyFlags::DEVICE_LOCAL;
const HV: vk::MemoryPropertyFlags = vk::MemoryPropertyFlags::HOST_VISIBLE;
const HC: vk::MemoryPropertyFlags = vk::MemoryPropertyFlags::HOST_COHERENT;
const CA: vk::MemoryPropertyFlags = vk::MemoryPropertyFlags::HOST_CACHED;
const AMD_BITS: vk::MemoryPropertyFlags = vk::MemoryPropertyFlags::from_raw(
    vk::MemoryPropertyFlags::DEVICE_COHERENT_AMD.as_raw()
        | vk::MemoryPropertyFlags::DEVICE_UNCACHED_AMD.as_raw(),
);
const HOST_COHERENT: vk::MemoryPropertyFlags =
    vk::MemoryPropertyFlags::from_raw(HV.as_raw() | HC.as_raw());
const DL_HOST_VISIBLE: vk::MemoryPropertyFlags =
    vk::MemoryPropertyFlags::from_raw(DL.as_raw() | HV.as_raw());
const DL_HOST_COHERENT: vk::MemoryPropertyFlags =
    vk::MemoryPropertyFlags::from_raw(DL.as_raw() | HV.as_raw() | HC.as_raw());

/// Logical allocation class for a Vulkan buffer, deciding its pinned memory type, host-mapping
/// contract, and upload mode in [`MemoryPlan`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BufferClass {
    /// Resident weight arena blocks (`BufferUsage::Weights`, `SHADER_DEVICE_ADDRESS`).
    Weights,
    /// Pager and streaming arenas (`alloc_arena_bda`, `SHADER_DEVICE_ADDRESS`), always GPU-only.
    PagerArena,
    /// Forward-pass activation and scratch buffers (`BufferUsage::Activations`).
    Activations,
    /// Device-local KV cache buffers (`BufferUsage::KvCache`, `SHADER_DEVICE_ADDRESS`).
    KvCache,
    /// Host-spilled KV cache buffers (`kv.overflow` in system RAM, `SHADER_DEVICE_ADDRESS`).
    KvCacheHost,
    /// General host-to-device staging buffers (`BufferUsage::Staging`).
    Staging,
    /// Weight-upload staging ring slots (`StagingRing`).
    StagingRing,
    /// Device-to-host readback buffers (`BufferUsage::Readback`).
    Readback,
    /// Host-resident weight buffers (`BufferUsage::HostWeights`).
    HostWeights,
    /// Unified-memory overflow spill buffers (non-device-local host-visible heap).
    UmaSpill,
}

impl BufferClass {
    /// Every [`BufferClass`] in deterministic display order.
    pub const ALL: [Self; 10] = [
        Self::Weights,
        Self::PagerArena,
        Self::Activations,
        Self::KvCache,
        Self::KvCacheHost,
        Self::Staging,
        Self::StagingRing,
        Self::Readback,
        Self::HostWeights,
        Self::UmaSpill,
    ];

    /// Stable slot index into [`MemoryPlan`]'s placement array.
    const fn index(self) -> usize {
        match self {
            Self::Weights => 0,
            Self::PagerArena => 1,
            Self::Activations => 2,
            Self::KvCache => 3,
            Self::KvCacheHost => 4,
            Self::Staging => 5,
            Self::StagingRing => 6,
            Self::Readback => 7,
            Self::HostWeights => 8,
            Self::UmaSpill => 9,
        }
    }

    /// Short kebab-case label used in [`MemoryPlan::dump`].
    pub const fn name(self) -> &'static str {
        match self {
            Self::Weights => "weights",
            Self::PagerArena => "pager-arena",
            Self::Activations => "activations",
            Self::KvCache => "kv-cache",
            Self::KvCacheHost => "kv-cache-host",
            Self::Staging => "staging",
            Self::StagingRing => "staging-ring",
            Self::Readback => "readback",
            Self::HostWeights => "host-weights",
            Self::UmaSpill => "uma-spill",
        }
    }

    /// Default [`BufferClass`] for a legacy [`Location`] call site (`make_buf` / `make_buf_ex`).
    pub const fn from_location(location: Location) -> Self {
        match location {
            Location::GpuOnly => Self::Activations,
            Location::CpuToGpu => Self::Staging,
            Location::GpuToCpu => Self::Readback,
        }
    }
}

/// Requested host-to-device weight upload mode (`memory.upload`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum UploadSetting {
    /// Direct mapped writes on a full-VRAM Resizable BAR heap, staged through system RAM
    /// otherwise. Never enables direct writes on a small BAR window.
    #[default]
    Auto,
    /// Direct mapped writes on any device-local host-visible heap (falling back per allocation
    /// to staged when capacity or budget runs out).
    Direct,
    /// Always stage weight uploads through system RAM (when available) and copy with the GPU.
    Staged,
}

impl UploadSetting {
    /// Short lowercase label used in [`MemoryPlan::dump`].
    pub const fn name(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Direct => "direct",
            Self::Staged => "staged",
        }
    }
}

impl From<crate::tuning::MemoryUpload> for UploadSetting {
    fn from(value: crate::tuning::MemoryUpload) -> Self {
        match value {
            crate::tuning::MemoryUpload::Auto => Self::Auto,
            crate::tuning::MemoryUpload::Direct => Self::Direct,
            crate::tuning::MemoryUpload::Staged => Self::Staged,
        }
    }
}

/// Requested buffer placement mode on integrated GPUs (`memory.placement`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PlacementSetting {
    /// Device-local placement unless a device/driver tuning row selects `system`.
    #[default]
    Auto,
    /// Place weights, KV cache, and activations in device-local memory (with UMA overflow spill
    /// fallback on integrated GPUs).
    DeviceLocal,
    /// Place weights, KV cache, and activations directly in host-visible system memory on
    /// unified-memory GPUs that expose a non-device-local system heap (falling back per
    /// allocation to device-local when the system heap fills). No-op on discrete GPUs and
    /// single-heap integrated GPUs.
    System,
}

impl PlacementSetting {
    /// Short lowercase label used in [`MemoryPlan::dump`].
    pub const fn name(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::DeviceLocal => "device_local",
            Self::System => "system",
        }
    }
}

impl From<crate::tuning::MemoryPlacement> for PlacementSetting {
    fn from(value: crate::tuning::MemoryPlacement) -> Self {
        match value {
            crate::tuning::MemoryPlacement::Auto => Self::Auto,
            crate::tuning::MemoryPlacement::DeviceLocal => Self::DeviceLocal,
            crate::tuning::MemoryPlacement::System => Self::System,
        }
    }
}

/// Resolved buffer placement mode in [`MemoryPlan`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlacementMode {
    /// Weights, KV cache, activations, and pager arenas target device-local memory.
    DeviceLocal,
    /// Weights, KV cache, activations, and pager arenas target host-visible system memory on an
    /// integrated GPU, falling back per allocation to device-local when the system heap fills.
    System,
}

impl PlacementMode {
    /// Short lowercase label used in [`MemoryPlan::dump`].
    pub const fn name(self) -> &'static str {
        match self {
            Self::DeviceLocal => "device_local",
            Self::System => "system",
        }
    }
}

/// How host bytes reach a buffer of a given [`BufferClass`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UploadMode {
    /// Host writes straight through a persistent mapping (`memcpy`, plus flush if non-coherent).
    Direct,
    /// Host writes to a staging buffer and the GPU copies it (`vkCmdCopyBuffer`).
    Staged,
}

impl UploadMode {
    const fn name(self) -> &'static str {
        match self {
            Self::Direct => "direct",
            Self::Staged => "staged",
        }
    }
}

/// Pure capacity and live-budget check for a direct-mapped weight block on a device-local
/// host-visible heap: returns `true` only when `heap_used + req_size <= heap_size` (never
/// violating `VUID-vkAllocateMemory-pAllocateInfo-01713`) and, when a live budget reading is
/// available, `live_free >= req_size`.
pub fn direct_heap_fits(
    heap_size: u64,
    heap_used: u64,
    live_free: Option<u64>,
    req_size: u64,
) -> bool {
    heap_used
        .checked_add(req_size)
        .is_some_and(|total| total <= heap_size)
        && live_free.is_none_or(|free| free >= req_size)
}

/// Static metadata for one Vulkan memory heap on the device.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HeapInfo {
    /// Vulkan heap index (`0..memory_heap_count`).
    pub index: u32,
    /// Heap capacity in bytes (`VkMemoryHeap::size`).
    pub size: u64,
    /// True when `VK_MEMORY_HEAP_DEVICE_LOCAL_BIT` is set.
    pub device_local: bool,
    /// True when the VRAM budget guard counts this heap (`unified_memory || device_local`).
    pub counted: bool,
    /// True when this is a separate small device-local host-visible BAR window (`device_local`,
    /// smaller than the largest device-local heap, and backed by at least one
    /// `DEVICE_LOCAL | HOST_VISIBLE` memory type excluding AMD-private types).
    pub is_small_bar_window: bool,
    /// True when this device-local heap is a discrete Resizable BAR heap (`!unified_memory`,
    /// `device_local`, at least as large as the largest device-local heap, and backed by at least
    /// one `DEVICE_LOCAL | HOST_VISIBLE` memory type excluding AMD-private types).
    pub is_rebar_heap: bool,
}

/// Resolved placement for one [`BufferClass`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ClassPlacement {
    /// Primary Vulkan memory type index, or `None` if this device has no compatible type.
    pub primary_type: Option<u32>,
    /// Fallback Vulkan memory type index (for `Weights` under direct upload, or `Staging` /
    /// `StagingRing` when the primary heap cannot hold the allocation), or `None` when no
    /// fallback applies.
    pub fallback_type: Option<u32>,
    /// Heap index of `primary_type`, if resolved.
    pub heap_index: Option<u32>,
    /// Property flags of `primary_type` (empty if unresolved).
    pub flags: vk::MemoryPropertyFlags,
    /// True when `primary_type` is persistently host-mapped (`HOST_VISIBLE | HOST_COHERENT`, or
    /// `HOST_VISIBLE` with explicit flush/invalidate for direct `Weights`).
    pub mapped: bool,
    /// How host bytes reach a buffer of this class.
    pub upload: UploadMode,
}

/// First memory type in `props` that `type_bits` allows and that carries
/// `HOST_VISIBLE | HOST_COHERENT` (the `Location::CpuToGpu` retry fallback).
fn host_coherent_type(props: &vk::PhysicalDeviceMemoryProperties, type_bits: u32) -> Option<u32> {
    reported_types(props)
        .iter()
        .enumerate()
        .find(|&(i, t)| type_bits & (1 << i) != 0 && t.property_flags.contains(HOST_COHERENT))
        .map(|(i, _)| i as u32)
}

/// First non-device-local `HOST_VISIBLE | HOST_COHERENT` memory type in `props` that `type_bits`
/// permits (excluding AMD-private memory types that require `deviceCoherentMemory`).
fn non_dl_host_coherent_type(
    props: &vk::PhysicalDeviceMemoryProperties,
    type_bits: u32,
) -> Option<u32> {
    reported_types(props)
        .iter()
        .enumerate()
        .find(|&(i, t)| {
            let heap = props.memory_heaps[t.heap_index as usize];
            type_bits & (1 << i) != 0
                && host_mappable(t.property_flags)
                && !t.property_flags.intersects(DL | AMD_BITS)
                && !heap.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL)
        })
        .map(|(i, _)| i as u32)
}

/// Build a [`ClassPlacement`] from its resolved `primary_type` and `fallback_type`.
fn make_placement(
    props: &vk::PhysicalDeviceMemoryProperties,
    primary_type: Option<u32>,
    fallback_type: Option<u32>,
) -> ClassPlacement {
    let types = reported_types(props);
    match primary_type.and_then(|ty| types.get(ty as usize).map(|t| (ty, t))) {
        Some((ty, t)) => {
            let mapped = host_mappable(t.property_flags);
            ClassPlacement {
                primary_type: Some(ty),
                fallback_type,
                heap_index: Some(t.heap_index),
                flags: t.property_flags,
                mapped,
                upload: if mapped {
                    UploadMode::Direct
                } else {
                    UploadMode::Staged
                },
            }
        }
        None => ClassPlacement {
            primary_type: None,
            fallback_type: None,
            heap_index: None,
            flags: vk::MemoryPropertyFlags::empty(),
            mapped: false,
            upload: UploadMode::Staged,
        },
    }
}

/// Build the [`BufferClass::Weights`] [`ClassPlacement`] with an explicit [`UploadMode`]:
/// under `Direct`, any `HOST_VISIBLE` primary type is mapped (with flush/invalidate when
/// non-coherent); under `Staged`, weights stay unmapped so uploads go through the staging ring.
fn make_weight_placement(
    props: &vk::PhysicalDeviceMemoryProperties,
    primary_type: Option<u32>,
    fallback_type: Option<u32>,
    upload: UploadMode,
) -> ClassPlacement {
    let types = reported_types(props);
    match primary_type.and_then(|ty| types.get(ty as usize).map(|t| (ty, t))) {
        Some((ty, t)) => {
            let mapped = upload == UploadMode::Direct && t.property_flags.contains(HV);
            ClassPlacement {
                primary_type: Some(ty),
                fallback_type,
                heap_index: Some(t.heap_index),
                flags: t.property_flags,
                mapped,
                upload: if mapped {
                    UploadMode::Direct
                } else {
                    UploadMode::Staged
                },
            }
        }
        None => ClassPlacement {
            primary_type: None,
            fallback_type: None,
            heap_index: None,
            flags: vk::MemoryPropertyFlags::empty(),
            mapped: false,
            upload: UploadMode::Staged,
        },
    }
}

/// Compact deterministic formatting of `vk::MemoryPropertyFlags`.
fn fmt_mem_flags(flags: vk::MemoryPropertyFlags) -> String {
    let mut parts = Vec::new();
    if flags.contains(DL) {
        parts.push("DL");
    }
    if flags.contains(HV) {
        parts.push("HV");
    }
    if flags.contains(HC) {
        parts.push("HC");
    }
    if flags.contains(CA) {
        parts.push("CA");
    }
    if flags.contains(vk::MemoryPropertyFlags::LAZILY_ALLOCATED) {
        parts.push("LAZY");
    }
    if flags.contains(vk::MemoryPropertyFlags::PROTECTED) {
        parts.push("PROT");
    }
    if flags.contains(vk::MemoryPropertyFlags::DEVICE_COHERENT_AMD) {
        parts.push("AMD_COH");
    }
    if flags.contains(vk::MemoryPropertyFlags::DEVICE_UNCACHED_AMD) {
        parts.push("AMD_UNC");
    }
    if parts.is_empty() {
        "none".to_string()
    } else {
        parts.join("|")
    }
}

/// Format an optional memory type or heap index for [`MemoryPlan::dump`].
fn fmt_opt_u32(v: Option<u32>) -> String {
    match v {
        Some(n) => n.to_string(),
        None => "-".to_string(),
    }
}

/// Per-device memory placement plan and live per-heap byte accounting.
pub struct MemoryPlan {
    props: vk::PhysicalDeviceMemoryProperties,
    unified_memory: bool,
    upload_setting: UploadSetting,
    placement_setting: PlacementSetting,
    placement_mode: PlacementMode,
    heaps: Vec<HeapInfo>,
    placements: [ClassPlacement; BufferClass::ALL.len()],
    system_staging_type: Option<u32>,
    rebar_type: Option<u32>,
    forced_direct_type: Option<u32>,
    heap_used: Vec<AtomicU64>,
}

impl MemoryPlan {
    /// Resolve the placement plan for a device from its memory properties, unified-memory flag,
    /// the `memoryTypeBits` reported for plain storage buffers (`storage_type_bits`) and
    /// device-address buffers (`bda_type_bits`), the requested [`UploadSetting`] (`memory.upload`),
    /// and the requested [`PlacementSetting`] (`memory.placement`).
    ///
    /// Pure function: makes no Vulkan calls and can be tested against synthetic layouts.
    pub fn resolve(
        props: &vk::PhysicalDeviceMemoryProperties,
        unified_memory: bool,
        storage_type_bits: u32,
        bda_type_bits: u32,
        upload_setting: UploadSetting,
        placement_setting: PlacementSetting,
    ) -> Self {
        let reported_h = reported_heaps(props);
        let reported_t = reported_types(props);

        let largest_local = reported_h
            .iter()
            .filter(|h| h.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL))
            .map(|h| h.size)
            .max()
            .unwrap_or(0);

        let mut heap_has_dl_hv = [false; vk::MAX_MEMORY_HEAPS];
        for t in reported_t {
            if t.property_flags.contains(DL_HOST_VISIBLE)
                && !t.property_flags.intersects(AMD_BITS)
                && let Some(slot) = heap_has_dl_hv.get_mut(t.heap_index as usize)
            {
                *slot = true;
            }
        }

        let heaps: Vec<HeapInfo> = reported_h
            .iter()
            .enumerate()
            .map(|(i, h)| {
                let device_local = h.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL);
                let has_dl_hv = heap_has_dl_hv[i];
                let is_small_bar_window = device_local && has_dl_hv && h.size < largest_local;
                let is_rebar_heap =
                    !unified_memory && device_local && has_dl_hv && h.size >= largest_local;
                HeapInfo {
                    index: i as u32,
                    size: h.size,
                    device_local,
                    counted: heap_counted(unified_memory, device_local),
                    is_small_bar_window,
                    is_rebar_heap,
                }
            })
            .collect();

        let system_staging_type = system_ring_type(props, bda_type_bits);
        let system_storage_staging_type = system_ring_type(props, storage_type_bits);

        let find_dl_hv = |require_hc: bool, full_rebar_only: bool| -> Option<u32> {
            let want = if require_hc {
                DL_HOST_COHERENT
            } else {
                DL_HOST_VISIBLE
            };
            reported_t
                .iter()
                .enumerate()
                .find(|&(i, t)| {
                    bda_type_bits & (1 << i) != 0
                        && t.property_flags.contains(want)
                        && !t.property_flags.intersects(AMD_BITS)
                        && heaps.get(t.heap_index as usize).is_some_and(|h| {
                            if full_rebar_only {
                                h.device_local && !h.is_small_bar_window && h.size >= largest_local
                            } else {
                                h.device_local
                            }
                        })
                })
                .map(|(i, _)| i as u32)
        };

        let rebar_type = (!unified_memory)
            .then(|| find_dl_hv(true, true).or_else(|| find_dl_hv(false, true)))
            .flatten();
        let forced_direct_type = rebar_type
            .or_else(|| find_dl_hv(true, false))
            .or_else(|| find_dl_hv(false, false));

        let placement_mode = if unified_memory
            && matches!(placement_setting, PlacementSetting::System)
            && system_staging_type.is_some()
        {
            PlacementMode::System
        } else {
            PlacementMode::DeviceLocal
        };

        let weights_gpu_only = memory_type_for(props, Location::GpuOnly, bda_type_bits);
        let pager_gpu_only = memory_type_for(props, Location::GpuOnly, bda_type_bits);
        let act_gpu_only = memory_type_for(props, Location::GpuOnly, storage_type_bits);
        let kv_gpu_only = memory_type_for(props, Location::GpuOnly, bda_type_bits);
        let uma_bda_fb = unified_memory
            .then(|| non_dl_host_coherent_type(props, bda_type_bits))
            .flatten();
        let uma_storage_fb = unified_memory
            .then(|| non_dl_host_coherent_type(props, storage_type_bits))
            .flatten();
        let host_kv_primary = (!unified_memory)
            .then(|| non_dl_host_coherent_type(props, bda_type_bits))
            .flatten();

        let weights_placement = if placement_mode == PlacementMode::System {
            make_weight_placement(
                props,
                system_staging_type,
                weights_gpu_only.filter(|&fb| Some(fb) != system_staging_type),
                UploadMode::Direct,
            )
        } else {
            match upload_setting {
                UploadSetting::Auto => match rebar_type {
                    Some(ty) => make_weight_placement(
                        props,
                        Some(ty),
                        weights_gpu_only.filter(|&fb| fb != ty),
                        UploadMode::Direct,
                    ),
                    None => make_weight_placement(
                        props,
                        weights_gpu_only,
                        uma_bda_fb.filter(|&fb| Some(fb) != weights_gpu_only),
                        UploadMode::Staged,
                    ),
                },
                UploadSetting::Direct => match forced_direct_type {
                    Some(ty) => make_weight_placement(
                        props,
                        Some(ty),
                        weights_gpu_only
                            .filter(|&fb| fb != ty)
                            .or_else(|| uma_bda_fb.filter(|&fb| fb != ty)),
                        UploadMode::Direct,
                    ),
                    None => make_weight_placement(
                        props,
                        weights_gpu_only,
                        uma_bda_fb.filter(|&fb| Some(fb) != weights_gpu_only),
                        UploadMode::Staged,
                    ),
                },
                UploadSetting::Staged => make_weight_placement(
                    props,
                    weights_gpu_only,
                    uma_bda_fb.filter(|&fb| Some(fb) != weights_gpu_only),
                    UploadMode::Staged,
                ),
            }
        };

        let is_small_bar_type = |ty: u32| -> bool {
            reported_t
                .get(ty as usize)
                .and_then(|t| heaps.get(t.heap_index as usize))
                .is_some_and(|h| h.is_small_bar_window)
        };
        let resolve_staging = |sys_ty: Option<u32>, type_bits: u32| -> (Option<u32>, Option<u32>) {
            if placement_mode == PlacementMode::System
                && let Some(sys) = sys_ty
            {
                let fallback = memory_type_for(props, Location::CpuToGpu, type_bits)
                    .filter(|&fb| fb != sys && !is_small_bar_type(fb));
                return (Some(sys), fallback);
            }
            if weights_placement.upload == UploadMode::Staged {
                if let Some(sys) = sys_ty {
                    return (Some(sys), None);
                }
                let primary = memory_type_for(props, Location::CpuToGpu, type_bits);
                let fallback =
                    host_coherent_type(props, type_bits).filter(|&fb| Some(fb) != primary);
                return (primary, fallback);
            }
            let cpu_to_gpu = memory_type_for(props, Location::CpuToGpu, type_bits);
            if cpu_to_gpu.is_some_and(is_small_bar_type)
                && let Some(sys) = sys_ty
            {
                return (Some(sys), None);
            }
            let fallback = host_coherent_type(props, type_bits)
                .filter(|&fb| Some(fb) != cpu_to_gpu && !is_small_bar_type(fb));
            (cpu_to_gpu, fallback)
        };

        let (staging_primary, staging_fallback) =
            resolve_staging(system_storage_staging_type, storage_type_bits);
        let (ring_primary, ring_fallback) = resolve_staging(system_staging_type, bda_type_bits);

        let mut placements = [ClassPlacement {
            primary_type: None,
            fallback_type: None,
            heap_index: None,
            flags: vk::MemoryPropertyFlags::empty(),
            mapped: false,
            upload: UploadMode::Staged,
        }; BufferClass::ALL.len()];

        placements[BufferClass::Weights.index()] = weights_placement;
        if placement_mode == PlacementMode::System {
            placements[BufferClass::PagerArena.index()] = make_placement(
                props,
                system_staging_type,
                pager_gpu_only.filter(|&fb| Some(fb) != system_staging_type),
            );
            placements[BufferClass::Activations.index()] =
                if let Some(sys) = system_storage_staging_type {
                    make_placement(props, Some(sys), act_gpu_only.filter(|&fb| fb != sys))
                } else {
                    make_placement(props, act_gpu_only, None)
                };
            placements[BufferClass::KvCache.index()] = make_placement(
                props,
                system_staging_type,
                kv_gpu_only.filter(|&fb| Some(fb) != system_staging_type),
            );
        } else {
            placements[BufferClass::PagerArena.index()] = make_placement(
                props,
                pager_gpu_only,
                uma_bda_fb.filter(|&fb| Some(fb) != pager_gpu_only),
            );
            placements[BufferClass::Activations.index()] = make_placement(
                props,
                act_gpu_only,
                uma_storage_fb.filter(|&fb| Some(fb) != act_gpu_only),
            );
            placements[BufferClass::KvCache.index()] = make_placement(
                props,
                kv_gpu_only,
                uma_bda_fb.filter(|&fb| Some(fb) != kv_gpu_only),
            );
        }
        placements[BufferClass::KvCacheHost.index()] = make_placement(props, host_kv_primary, None);
        placements[BufferClass::Staging.index()] =
            make_placement(props, staging_primary, staging_fallback);
        placements[BufferClass::StagingRing.index()] =
            make_placement(props, ring_primary, ring_fallback);
        placements[BufferClass::Readback.index()] = make_placement(
            props,
            memory_type_for(props, Location::GpuToCpu, storage_type_bits),
            None,
        );
        placements[BufferClass::HostWeights.index()] = make_placement(
            props,
            memory_type_for(props, Location::GpuToCpu, storage_type_bits),
            None,
        );
        placements[BufferClass::UmaSpill.index()] = make_placement(props, uma_storage_fb, None);

        let heap_used = (0..heaps.len()).map(|_| AtomicU64::new(0)).collect();

        Self {
            props: *props,
            unified_memory,
            upload_setting,
            placement_setting,
            placement_mode,
            heaps,
            placements,
            system_staging_type,
            rebar_type,
            forced_direct_type,
            heap_used,
        }
    }

    /// Physical device memory properties captured when the plan was resolved.
    pub const fn props(&self) -> &vk::PhysicalDeviceMemoryProperties {
        &self.props
    }

    /// True when the device is a unified-memory (integrated) GPU.
    pub const fn unified_memory(&self) -> bool {
        self.unified_memory
    }

    /// Configured weight upload setting (`memory.upload`).
    pub const fn upload_setting(&self) -> UploadSetting {
        self.upload_setting
    }

    /// Configured buffer placement setting (`memory.placement`).
    pub const fn placement_setting(&self) -> PlacementSetting {
        self.placement_setting
    }

    /// Resolved buffer placement mode (`device_local` or `system`).
    pub const fn placement_mode(&self) -> PlacementMode {
        self.placement_mode
    }

    /// Where `system` placement was asked for and did not resolve, marks `memory.placement` in
    /// `report` as a no-op and returns the reason, for the log line that says the same.
    pub(crate) fn note_placement_noop(&self, report: &mut TuningReport) -> Option<&'static str> {
        if self.placement_setting != PlacementSetting::System
            || self.placement_mode == PlacementMode::System
        {
            return None;
        }
        let why = if self.unified_memory {
            "no non-device-local system memory type, uses device_local"
        } else {
            "discrete GPU uses device_local"
        };
        report.note("memory.placement", &format!("no-op: {why}"));
        Some(why)
    }

    /// Static metadata for every reported Vulkan memory heap, indexed by heap index.
    pub fn heaps(&self) -> &[HeapInfo] {
        &self.heaps
    }

    /// Pinned placement for `class`.
    pub const fn placement(&self, class: BufferClass) -> ClassPlacement {
        self.placements[class.index()]
    }

    /// Logical [`BufferClass`] for a KV-cache buffer (`KvCacheHost` when spilled to system RAM,
    /// else `KvCache`).
    pub const fn kv_class(&self, spill_to_host: bool) -> BufferClass {
        if spill_to_host {
            BufferClass::KvCacheHost
        } else {
            BufferClass::KvCache
        }
    }

    /// System-RAM staging ring memory type (`memory.staging_ring = system`).
    pub const fn system_staging_type(&self) -> Option<u32> {
        self.system_staging_type
    }

    /// Detected Resizable BAR memory type (discrete GPUs only, full-VRAM heap).
    pub const fn rebar_type(&self) -> Option<u32> {
        self.rebar_type
    }

    /// Direct-upload memory type used when `memory.upload = direct` is forced (falls back to any
    /// `DEVICE_LOCAL | HOST_VISIBLE` type, including small BAR windows).
    pub const fn forced_direct_type(&self) -> Option<u32> {
        self.forced_direct_type
    }

    /// Vulkan heap index for `memory_type`, or `None` if out of range.
    pub fn heap_of_type(&self, memory_type: u32) -> Option<u32> {
        reported_types(&self.props)
            .get(memory_type as usize)
            .map(|t| t.heap_index)
    }

    /// Property flags of `memory_type` (empty if out of range).
    pub fn type_flags(&self, memory_type: u32) -> vk::MemoryPropertyFlags {
        reported_types(&self.props)
            .get(memory_type as usize)
            .map_or(vk::MemoryPropertyFlags::empty(), |t| t.property_flags)
    }

    /// Resolve `(primary, fallback)` memory types for one allocation of `class` whose buffer
    /// requirements permit `req_type_bits`.
    ///
    /// Fast path: returns the pinned primary (and fallback, if permitted) when `req_type_bits`
    /// allows the pinned primary type. Otherwise re-applies the class's flag rule against
    /// `req_type_bits`.
    pub fn resolve_for(
        &self,
        class: BufferClass,
        req_type_bits: u32,
    ) -> Option<(u32, Option<u32>)> {
        let pinned = self.placement(class);
        if let Some(primary) = pinned.primary_type
            && req_type_bits & (1 << primary) != 0
        {
            let fallback = pinned
                .fallback_type
                .filter(|&fb| req_type_bits & (1 << fb) != 0);
            return Some((primary, fallback));
        }

        let is_small_bar = |ty: u32| -> bool {
            self.heap_of_type(ty)
                .and_then(|h| self.heaps.get(h as usize))
                .is_some_and(|h| h.is_small_bar_window)
        };

        match class {
            BufferClass::Weights
            | BufferClass::PagerArena
            | BufferClass::Activations
            | BufferClass::KvCache => {
                let dl = memory_type_for(&self.props, Location::GpuOnly, req_type_bits);
                if self.placement_mode == PlacementMode::System
                    && let Some(sys) = system_ring_type(&self.props, req_type_bits)
                {
                    return Some((sys, dl.filter(|&fb| fb != sys)));
                }
                let primary = dl?;
                let fallback = self
                    .unified_memory
                    .then(|| non_dl_host_coherent_type(&self.props, req_type_bits))
                    .flatten()
                    .filter(|&ty| ty != primary);
                Some((primary, fallback))
            }
            BufferClass::Staging | BufferClass::StagingRing => {
                let sys = system_ring_type(&self.props, req_type_bits);
                if self.placement_mode == PlacementMode::System
                    && let Some(ty) = sys
                {
                    let fb = memory_type_for(&self.props, Location::CpuToGpu, req_type_bits)
                        .filter(|&fb| fb != ty && !is_small_bar(fb));
                    return Some((ty, fb));
                }
                if self.placement(BufferClass::Weights).upload == UploadMode::Staged
                    && let Some(ty) = sys
                {
                    return Some((ty, None));
                }
                let primary = memory_type_for(&self.props, Location::CpuToGpu, req_type_bits)?;
                if is_small_bar(primary)
                    && let Some(ty) = sys
                {
                    return Some((ty, None));
                }
                let fallback = host_coherent_type(&self.props, req_type_bits)
                    .filter(|&fb| fb != primary && !is_small_bar(fb));
                Some((primary, fallback))
            }
            BufferClass::Readback | BufferClass::HostWeights => {
                memory_type_for(&self.props, Location::GpuToCpu, req_type_bits).map(|t| (t, None))
            }
            BufferClass::KvCacheHost => (!self.unified_memory)
                .then(|| non_dl_host_coherent_type(&self.props, req_type_bits))
                .flatten()
                .map(|t| (t, None)),
            BufferClass::UmaSpill => self
                .unified_memory
                .then(|| non_dl_host_coherent_type(&self.props, req_type_bits))
                .flatten()
                .map(|t| (t, None)),
        }
    }

    /// Record `bytes` allocated in `memory_type` against its backing Vulkan heap.
    pub fn charge(&self, memory_type: u32, bytes: u64) {
        if let Some(heap) = self.heap_of_type(memory_type)
            && let Some(counter) = self.heap_used.get(heap as usize)
        {
            counter.fetch_add(bytes, Ordering::Relaxed);
        }
    }

    /// Release `bytes` freed from `memory_type` against its backing Vulkan heap.
    pub fn release(&self, memory_type: u32, bytes: u64) {
        if let Some(heap) = self.heap_of_type(memory_type)
            && let Some(counter) = self.heap_used.get(heap as usize)
        {
            counter.fetch_sub(bytes, Ordering::Relaxed);
        }
    }

    /// Live bytes currently charged to `heap` (`0` if `heap` is out of range).
    pub fn heap_used(&self, heap: usize) -> u64 {
        self.heap_used
            .get(heap)
            .map_or(0, |a| a.load(Ordering::Relaxed))
    }

    /// Live bytes currently charged across all device-local heaps.
    pub fn device_local_used(&self) -> u64 {
        self.heaps
            .iter()
            .enumerate()
            .filter(|(_, h)| h.device_local)
            .map(|(i, _)| self.heap_used[i].load(Ordering::Relaxed))
            .sum()
    }

    /// Live bytes currently charged across all heaps counted by the VRAM budget guard.
    pub fn counted_used(&self) -> u64 {
        self.heaps
            .iter()
            .enumerate()
            .filter(|(_, h)| h.counted)
            .map(|(i, _)| self.heap_used[i].load(Ordering::Relaxed))
            .sum()
    }

    /// Deterministic multi-line summary of the device's heaps, per-class placements, and special
    /// memory types.
    pub fn dump(&self, device_name: &str) -> String {
        let mut out = String::new();
        let _ = writeln!(
            out,
            "memory plan for {device_name} (unified_memory={}, placement={} ({}), upload={}, heaps={}, types={})",
            self.unified_memory,
            self.placement_setting.name(),
            self.placement_mode.name(),
            self.upload_setting.name(),
            self.heaps.len(),
            reported_types(&self.props).len(),
        );
        for h in &self.heaps {
            let _ = writeln!(
                out,
                "  heap {}: {} ({}) counted={} small_bar={} rebar={}",
                h.index,
                fmt_bytes(h.size),
                if h.device_local {
                    "DEVICE_LOCAL"
                } else {
                    "HOST"
                },
                h.counted,
                h.is_small_bar_window,
                h.is_rebar_heap,
            );
        }
        for class in BufferClass::ALL {
            let p = self.placement(class);
            let _ = writeln!(
                out,
                "  class {:<13} type={} fallback={} heap={} mapped={} upload={} flags={}",
                class.name(),
                fmt_opt_u32(p.primary_type),
                fmt_opt_u32(p.fallback_type),
                fmt_opt_u32(p.heap_index),
                p.mapped,
                p.upload.name(),
                fmt_mem_flags(p.flags),
            );
        }
        let _ = write!(
            out,
            "  special: system_staging={} rebar={} forced_direct={}",
            fmt_opt_u32(self.system_staging_type),
            fmt_opt_u32(self.rebar_type),
            fmt_opt_u32(self.forced_direct_type),
        );
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MIB: u64 = 1 << 20;
    const GIB: u64 = 1 << 30;

    /// Build synthetic `VkPhysicalDeviceMemoryProperties` where each type has its own 1 GiB heap,
    /// matching `pool::type_tests`.
    fn props_one_heap_per_type(
        types: &[(vk::MemoryPropertyFlags, bool)],
    ) -> vk::PhysicalDeviceMemoryProperties {
        let mut p = vk::PhysicalDeviceMemoryProperties {
            memory_type_count: types.len() as u32,
            memory_heap_count: types.len() as u32,
            ..Default::default()
        };
        for (i, &(flags, device_local)) in types.iter().enumerate() {
            p.memory_types[i].property_flags = flags;
            p.memory_types[i].heap_index = i as u32;
            p.memory_heaps[i].size = GIB;
            if device_local {
                p.memory_heaps[i].flags = vk::MemoryHeapFlags::DEVICE_LOCAL;
            }
        }
        p
    }

    /// Realistic discrete ReBAR layout (24 GiB VRAM heap 0 with DL and DL|HV|HC; 64 GiB host heap 1).
    fn props_rebar_realistic() -> vk::PhysicalDeviceMemoryProperties {
        let mut p = vk::PhysicalDeviceMemoryProperties {
            memory_type_count: 4,
            memory_heap_count: 2,
            ..Default::default()
        };
        p.memory_heaps[0] = vk::MemoryHeap {
            size: 24 * GIB,
            flags: vk::MemoryHeapFlags::DEVICE_LOCAL,
        };
        p.memory_heaps[1] = vk::MemoryHeap {
            size: 64 * GIB,
            flags: vk::MemoryHeapFlags::empty(),
        };
        p.memory_types[0] = vk::MemoryType {
            property_flags: DL,
            heap_index: 0,
        };
        p.memory_types[1] = vk::MemoryType {
            property_flags: HV | HC,
            heap_index: 1,
        };
        p.memory_types[2] = vk::MemoryType {
            property_flags: DL | HV | HC,
            heap_index: 0,
        };
        p.memory_types[3] = vk::MemoryType {
            property_flags: HV | HC | CA,
            heap_index: 1,
        };
        p
    }

    /// Realistic non-ReBAR MX550 layout (2 GiB VRAM heap 0, 16 GiB host heap 1, 246 MiB BAR heap 2).
    fn props_mx550_realistic() -> vk::PhysicalDeviceMemoryProperties {
        let mut p = vk::PhysicalDeviceMemoryProperties {
            memory_type_count: 4,
            memory_heap_count: 3,
            ..Default::default()
        };
        p.memory_heaps[0] = vk::MemoryHeap {
            size: 2 * GIB,
            flags: vk::MemoryHeapFlags::DEVICE_LOCAL,
        };
        p.memory_heaps[1] = vk::MemoryHeap {
            size: 16 * GIB,
            flags: vk::MemoryHeapFlags::empty(),
        };
        p.memory_heaps[2] = vk::MemoryHeap {
            size: 246 * MIB,
            flags: vk::MemoryHeapFlags::DEVICE_LOCAL,
        };
        p.memory_types[0] = vk::MemoryType {
            property_flags: DL,
            heap_index: 0,
        };
        p.memory_types[1] = vk::MemoryType {
            property_flags: HV | HC,
            heap_index: 1,
        };
        p.memory_types[2] = vk::MemoryType {
            property_flags: HV | HC | CA,
            heap_index: 1,
        };
        p.memory_types[3] = vk::MemoryType {
            property_flags: DL | HV | HC,
            heap_index: 2,
        };
        p
    }

    /// AMD Windows Raphael iGPU 3-heap layout:
    /// - Heap 0: 31.56 GiB DEVICE_LOCAL (type 0: DL)
    /// - Heap 1: 31.56 GiB host (type 1: HV|HC, type 3: HV|HC|CA)
    /// - Heap 2: 256 MiB DEVICE_LOCAL window (type 2: DL|HV|HC)
    fn props_amd_windows_raphael() -> vk::PhysicalDeviceMemoryProperties {
        let mut p = vk::PhysicalDeviceMemoryProperties {
            memory_type_count: 4,
            memory_heap_count: 3,
            ..Default::default()
        };
        p.memory_heaps[0] = vk::MemoryHeap {
            size: 32_320 * MIB,
            flags: vk::MemoryHeapFlags::DEVICE_LOCAL,
        };
        p.memory_heaps[1] = vk::MemoryHeap {
            size: 32_320 * MIB,
            flags: vk::MemoryHeapFlags::empty(),
        };
        p.memory_heaps[2] = vk::MemoryHeap {
            size: 256 * MIB,
            flags: vk::MemoryHeapFlags::DEVICE_LOCAL,
        };
        p.memory_types[0] = vk::MemoryType {
            property_flags: DL,
            heap_index: 0,
        };
        p.memory_types[1] = vk::MemoryType {
            property_flags: HV | HC,
            heap_index: 1,
        };
        p.memory_types[2] = vk::MemoryType {
            property_flags: DL | HV | HC,
            heap_index: 2,
        };
        p.memory_types[3] = vk::MemoryType {
            property_flags: HV | HC | CA,
            heap_index: 1,
        };
        p
    }

    /// RADV Raphael iGPU 2-heap layout (Mesa RADV):
    /// - Heap 0: 5.24 GiB host (type 2: HV|HC, type 5: HV|HC|CA)
    /// - Heap 1: 10.49 GiB DEVICE_LOCAL (type 0: DL, type 3: DL|HV|HC)
    fn props_radv_raphael() -> vk::PhysicalDeviceMemoryProperties {
        let mut p = vk::PhysicalDeviceMemoryProperties {
            memory_type_count: 6,
            memory_heap_count: 2,
            ..Default::default()
        };
        p.memory_heaps[0] = vk::MemoryHeap {
            size: 5_368 * MIB,
            flags: vk::MemoryHeapFlags::empty(),
        };
        p.memory_heaps[1] = vk::MemoryHeap {
            size: 10_740 * MIB,
            flags: vk::MemoryHeapFlags::DEVICE_LOCAL,
        };
        p.memory_types[0] = vk::MemoryType {
            property_flags: DL,
            heap_index: 1,
        };
        p.memory_types[1] = vk::MemoryType {
            property_flags: DL,
            heap_index: 1,
        };
        p.memory_types[2] = vk::MemoryType {
            property_flags: HV | HC,
            heap_index: 0,
        };
        p.memory_types[3] = vk::MemoryType {
            property_flags: DL | HV | HC,
            heap_index: 1,
        };
        p.memory_types[4] = vk::MemoryType {
            property_flags: DL | HV | HC,
            heap_index: 1,
        };
        p.memory_types[5] = vk::MemoryType {
            property_flags: HV | HC | CA,
            heap_index: 0,
        };
        p
    }

    fn all_synthetic_layouts() -> Vec<(&'static str, vk::PhysicalDeviceMemoryProperties, bool)> {
        vec![
            (
                "rebar",
                props_one_heap_per_type(&[
                    (DL, true),
                    (HV | HC, false),
                    (DL | HV | HC, true),
                    (HV | HC | CA, false),
                ]),
                false,
            ),
            (
                "mx550",
                props_one_heap_per_type(&[
                    (DL, true),
                    (HV | HC, false),
                    (HV | HC | CA, false),
                    (DL | HV | HC, true),
                ]),
                false,
            ),
            (
                "uma",
                props_one_heap_per_type(&[
                    (DL, true),
                    (DL | HV | HC, true),
                    (DL | HV | HC | CA, true),
                    (HV | HC, false),
                    (HV | HC | CA, false),
                ]),
                true,
            ),
            (
                "no-bar-uncached",
                props_one_heap_per_type(&[(DL, true), (HV | HC, false), (HV, false)]),
                false,
            ),
            ("device-only", props_one_heap_per_type(&[(DL, true)]), false),
            (
                "non-coherent-host",
                props_one_heap_per_type(&[(DL, true), (HV, false), (HV | CA, false)]),
                false,
            ),
            ("amd-windows-raphael", props_amd_windows_raphael(), true),
            ("radv-raphael", props_radv_raphael(), true),
            ("rebar-realistic", props_rebar_realistic(), false),
            ("mx550-realistic", props_mx550_realistic(), false),
        ]
    }

    #[test]
    fn resolved_types_match_heapr_and_probes_for_every_layout_and_mask() {
        for (name, props, uma) in all_synthetic_layouts() {
            let n = props.memory_type_count;
            let all_bits = (1u32 << n) - 1;
            let plan = MemoryPlan::resolve(
                &props,
                uma,
                all_bits,
                all_bits,
                UploadSetting::Auto,
                PlacementSetting::Auto,
            );

            assert_eq!(plan.kv_class(false), BufferClass::KvCache, "{name}");
            assert_eq!(plan.kv_class(true), BufferClass::KvCacheHost, "{name}");
            if uma {
                assert_eq!(
                    plan.placement(BufferClass::KvCacheHost).primary_type,
                    None,
                    "{name}: KvCacheHost must be None on UMA"
                );
                assert_eq!(
                    plan.placement(BufferClass::KvCacheHost).fallback_type,
                    None,
                    "{name}: KvCacheHost fallback"
                );
                assert_eq!(
                    plan.placement(BufferClass::UmaSpill).primary_type,
                    non_dl_host_coherent_type(&props, all_bits),
                    "{name}: UmaSpill on UMA"
                );
                assert_eq!(
                    plan.placement(BufferClass::UmaSpill).fallback_type,
                    None,
                    "{name}: UmaSpill fallback"
                );
            } else {
                assert_eq!(
                    plan.placement(BufferClass::UmaSpill).primary_type,
                    None,
                    "{name}: UmaSpill must be None on dGPU"
                );
                assert_eq!(
                    plan.placement(BufferClass::UmaSpill).fallback_type,
                    None,
                    "{name}: UmaSpill fallback"
                );
                assert_eq!(
                    plan.placement(BufferClass::KvCacheHost).primary_type,
                    non_dl_host_coherent_type(&props, all_bits),
                    "{name}: KvCacheHost on dGPU"
                );
                assert_eq!(
                    plan.placement(BufferClass::KvCacheHost).fallback_type,
                    None,
                    "{name}: KvCacheHost fallback"
                );
                assert_eq!(
                    plan.placement(BufferClass::KvCache).fallback_type,
                    None,
                    "{name}: KvCache must not fall back silently on dGPU"
                );
            }
            assert_eq!(
                plan.system_staging_type(),
                system_ring_type(&props, all_bits),
                "{name}: system_staging_type"
            );

            for mask in 0..(1u32 << n) {
                for (class, loc) in [
                    (BufferClass::PagerArena, Location::GpuOnly),
                    (BufferClass::Activations, Location::GpuOnly),
                    (BufferClass::KvCache, Location::GpuOnly),
                    (BufferClass::Readback, Location::GpuToCpu),
                    (BufferClass::HostWeights, Location::GpuToCpu),
                ] {
                    let got = plan.resolve_for(class, mask).map(|(primary, _)| primary);
                    let want = memory_type_for(&props, loc, mask);
                    assert_eq!(got, want, "{name} {class:?} mask={mask:#b}");
                }

                if !uma {
                    assert_eq!(
                        plan.resolve_for(BufferClass::KvCache, mask)
                            .and_then(|(_, fb)| fb),
                        None,
                        "{name}: KvCache fallback on dGPU mask={mask:#b}"
                    );
                }

                let want_kvh = (!uma)
                    .then(|| non_dl_host_coherent_type(&props, mask))
                    .flatten()
                    .map(|t| (t, None));
                let got_kvh = plan.resolve_for(BufferClass::KvCacheHost, mask);
                assert_eq!(got_kvh, want_kvh, "{name} KvCacheHost mask={mask:#b}");
                if let Some((ty, fb)) = got_kvh {
                    assert_eq!(fb, None);
                    assert_ne!(mask & (1 << ty), 0);
                    let t = props.memory_types[ty as usize];
                    assert!(t.property_flags.contains(HOST_COHERENT));
                    assert!(!t.property_flags.contains(DL));
                    assert!(
                        !props.memory_heaps[t.heap_index as usize]
                            .flags
                            .contains(vk::MemoryHeapFlags::DEVICE_LOCAL)
                    );
                }

                let want_uma = uma
                    .then(|| non_dl_host_coherent_type(&props, mask))
                    .flatten()
                    .map(|t| (t, None));
                let got_uma = plan.resolve_for(BufferClass::UmaSpill, mask);
                assert_eq!(got_uma, want_uma, "{name} UmaSpill mask={mask:#b}");
                if let Some((ty, fb)) = got_uma {
                    assert_eq!(fb, None);
                    assert_ne!(mask & (1 << ty), 0);
                    let t = props.memory_types[ty as usize];
                    assert!(t.property_flags.contains(HOST_COHERENT));
                    assert!(!t.property_flags.contains(DL));
                    assert!(
                        !props.memory_heaps[t.heap_index as usize]
                            .flags
                            .contains(vk::MemoryHeapFlags::DEVICE_LOCAL)
                    );
                }

                // Staging never lands in a small BAR window when system RAM staging is available.
                if let Some((stg_ty, _)) = plan.resolve_for(BufferClass::Staging, mask) {
                    let heap = plan.heap_of_type(stg_ty).unwrap() as usize;
                    if system_ring_type(&props, mask).is_some() {
                        assert!(
                            !plan.heaps()[heap].is_small_bar_window,
                            "{name}: staging landed in small BAR window mask={mask:#b}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn heap_classification_and_rebar_detection_match_hardware_layouts() {
        let rebar = MemoryPlan::resolve(
            &props_rebar_realistic(),
            false,
            0b1111,
            0b1111,
            UploadSetting::Auto,
            PlacementSetting::Auto,
        );
        assert_eq!(rebar.rebar_type(), Some(2));
        assert_eq!(rebar.forced_direct_type(), Some(2));
        assert!(rebar.heaps()[0].is_rebar_heap);
        assert!(!rebar.heaps()[0].is_small_bar_window);
        assert!(rebar.heaps()[0].counted);
        assert!(!rebar.heaps()[1].counted);
        assert_eq!(rebar.placement(BufferClass::Weights).primary_type, Some(2));
        assert_eq!(rebar.placement(BufferClass::Weights).fallback_type, Some(0));
        assert_eq!(
            rebar.placement(BufferClass::Weights).upload,
            UploadMode::Direct
        );
        assert!(rebar.placement(BufferClass::Weights).mapped);
        assert_eq!(
            rebar.placement(BufferClass::PagerArena).primary_type,
            Some(0)
        );
        assert_eq!(
            rebar.placement(BufferClass::PagerArena).upload,
            UploadMode::Staged
        );

        assert_eq!(rebar.placement(BufferClass::KvCache).fallback_type, None);
        assert_eq!(
            rebar.placement(BufferClass::KvCacheHost).primary_type,
            Some(1)
        );
        assert_eq!(
            rebar.placement(BufferClass::KvCacheHost).heap_index,
            Some(1)
        );
        assert_eq!(rebar.placement(BufferClass::UmaSpill).primary_type, None);

        let mx550 = MemoryPlan::resolve(
            &props_mx550_realistic(),
            false,
            0b1111,
            0b1111,
            UploadSetting::Auto,
            PlacementSetting::Auto,
        );
        assert_eq!(mx550.rebar_type(), None);
        assert_eq!(mx550.forced_direct_type(), Some(3));
        assert!(!mx550.heaps()[0].is_small_bar_window);
        assert!(!mx550.heaps()[0].is_rebar_heap);
        assert!(mx550.heaps()[2].is_small_bar_window);
        assert!(!mx550.heaps()[2].is_rebar_heap);
        assert_eq!(mx550.placement(BufferClass::Weights).primary_type, Some(0));
        assert_eq!(
            mx550.placement(BufferClass::Weights).upload,
            UploadMode::Staged
        );
        assert_eq!(mx550.placement(BufferClass::Staging).primary_type, Some(1));
        assert_eq!(mx550.placement(BufferClass::Staging).fallback_type, None);
        assert_eq!(
            mx550.placement(BufferClass::StagingRing).primary_type,
            Some(1)
        );
        assert_eq!(mx550.placement(BufferClass::KvCache).fallback_type, None);
        assert_eq!(
            mx550.placement(BufferClass::KvCacheHost).primary_type,
            Some(1)
        );
        assert_eq!(mx550.placement(BufferClass::UmaSpill).primary_type, None);

        let raphael = MemoryPlan::resolve(
            &props_amd_windows_raphael(),
            true,
            0b1111,
            0b1111,
            UploadSetting::Auto,
            PlacementSetting::Auto,
        );
        assert_eq!(raphael.rebar_type(), None);
        assert_eq!(raphael.forced_direct_type(), Some(2));
        assert_eq!(raphael.heaps().len(), 3);
        assert!(raphael.heaps()[0].device_local && raphael.heaps()[0].counted);
        assert!(!raphael.heaps()[0].is_small_bar_window);
        assert!(!raphael.heaps()[1].device_local && raphael.heaps()[1].counted);
        assert!(raphael.heaps()[2].device_local && raphael.heaps()[2].counted);
        assert!(raphael.heaps()[2].is_small_bar_window);
        assert!(!raphael.heaps()[2].is_rebar_heap);
        assert_eq!(
            raphael.placement(BufferClass::UmaSpill).primary_type,
            Some(1)
        );
        assert_eq!(
            raphael.placement(BufferClass::KvCacheHost).primary_type,
            None
        );
        assert_eq!(raphael.system_staging_type(), Some(1));
        assert_eq!(
            raphael.placement(BufferClass::Weights).upload,
            UploadMode::Staged
        );
        assert_eq!(
            raphael.placement(BufferClass::Staging).primary_type,
            Some(1)
        );
        assert_eq!(
            raphael.placement(BufferClass::StagingRing).primary_type,
            Some(1)
        );
    }

    #[test]
    fn upload_settings_resolve_direct_and_staged_across_hardware_layouts() {
        // ReBAR realistic: Auto/Direct use ReBAR direct; Staged pins weights to DL-only and
        // staging to system RAM.
        let rebar_props = props_rebar_realistic();
        for setting in [UploadSetting::Auto, UploadSetting::Direct] {
            let p = MemoryPlan::resolve(
                &rebar_props,
                false,
                0b1111,
                0b1111,
                setting,
                PlacementSetting::Auto,
            );
            let w = p.placement(BufferClass::Weights);
            assert_eq!(w.primary_type, Some(2), "{setting:?}");
            assert_eq!(w.fallback_type, Some(0), "{setting:?}");
            assert_eq!(w.upload, UploadMode::Direct, "{setting:?}");
            assert!(w.mapped, "{setting:?}");
            assert_eq!(p.placement(BufferClass::Staging).primary_type, Some(2));
            assert_eq!(p.placement(BufferClass::Staging).fallback_type, Some(1));
            assert_eq!(p.placement(BufferClass::Activations).primary_type, Some(0));
            assert_eq!(p.placement(BufferClass::KvCache).primary_type, Some(0));
            assert_eq!(p.placement(BufferClass::PagerArena).primary_type, Some(0));
        }
        let rebar_staged = MemoryPlan::resolve(
            &rebar_props,
            false,
            0b1111,
            0b1111,
            UploadSetting::Staged,
            PlacementSetting::Auto,
        );
        assert_eq!(
            rebar_staged.placement(BufferClass::Weights).primary_type,
            Some(0)
        );
        assert_eq!(
            rebar_staged.placement(BufferClass::Weights).fallback_type,
            None
        );
        assert_eq!(
            rebar_staged.placement(BufferClass::Weights).upload,
            UploadMode::Staged
        );
        assert!(!rebar_staged.placement(BufferClass::Weights).mapped);
        assert_eq!(
            rebar_staged.placement(BufferClass::Staging).primary_type,
            Some(1)
        );
        assert_eq!(
            rebar_staged.placement(BufferClass::Staging).fallback_type,
            None
        );
        assert_eq!(
            rebar_staged
                .placement(BufferClass::StagingRing)
                .primary_type,
            Some(1)
        );

        // MX550 & AMD Windows Raphael: Auto MUST stay Staged (never direct on small BAR);
        // Direct forces the small BAR with DL-only fallback, while Staging stays in system RAM.
        for (name, props, uma, bar_ty, sys_ty) in [
            ("mx550", props_mx550_realistic(), false, 3u32, 1u32),
            ("raphael", props_amd_windows_raphael(), true, 2u32, 1u32),
        ] {
            for setting in [UploadSetting::Auto, UploadSetting::Staged] {
                let p = MemoryPlan::resolve(
                    &props,
                    uma,
                    0b1111,
                    0b1111,
                    setting,
                    PlacementSetting::Auto,
                );
                assert_eq!(
                    p.placement(BufferClass::Weights).upload,
                    UploadMode::Staged,
                    "{name} {setting:?}"
                );
                assert_eq!(
                    p.placement(BufferClass::Weights).primary_type,
                    Some(0),
                    "{name} {setting:?}"
                );
                assert_eq!(
                    p.placement(BufferClass::Staging).primary_type,
                    Some(sys_ty),
                    "{name} {setting:?}"
                );
                assert_eq!(
                    p.placement(BufferClass::StagingRing).primary_type,
                    Some(sys_ty),
                    "{name} {setting:?}"
                );
            }
            let direct = MemoryPlan::resolve(
                &props,
                uma,
                0b1111,
                0b1111,
                UploadSetting::Direct,
                PlacementSetting::Auto,
            );
            assert_eq!(
                direct.placement(BufferClass::Weights).primary_type,
                Some(bar_ty),
                "{name} direct"
            );
            assert_eq!(
                direct.placement(BufferClass::Weights).fallback_type,
                Some(0),
                "{name} direct fallback"
            );
            assert_eq!(
                direct.placement(BufferClass::Weights).upload,
                UploadMode::Direct,
                "{name} direct"
            );
            // Staging NEVER lands in the small BAR window even under Direct.
            assert_eq!(
                direct.placement(BufferClass::Staging).primary_type,
                Some(sys_ty),
                "{name} direct staging"
            );
            assert_eq!(
                direct.placement(BufferClass::StagingRing).primary_type,
                Some(sys_ty),
                "{name} direct staging ring"
            );
        }

        // Layouts without any DL|HV type (no-bar-uncached, device-only, non-coherent-host):
        // even Direct resolves Weights to Staged.
        for (name, props) in [
            (
                "no-bar-uncached",
                props_one_heap_per_type(&[(DL, true), (HV | HC, false), (HV, false)]),
            ),
            ("device-only", props_one_heap_per_type(&[(DL, true)])),
            (
                "non-coherent-host",
                props_one_heap_per_type(&[(DL, true), (HV, false), (HV | CA, false)]),
            ),
        ] {
            let mask = (1u32 << props.memory_type_count) - 1;
            for setting in [
                UploadSetting::Auto,
                UploadSetting::Direct,
                UploadSetting::Staged,
            ] {
                let p =
                    MemoryPlan::resolve(&props, false, mask, mask, setting, PlacementSetting::Auto);
                assert_eq!(
                    p.placement(BufferClass::Weights).upload,
                    UploadMode::Staged,
                    "{name} {setting:?}"
                );
            }
        }

        // Non-coherent ReBAR discrete layout: Auto picks DL|HV (non-coherent) as Direct.
        let nc_rebar = props_one_heap_per_type(&[(DL, true), (HV | HC, false), (DL | HV, true)]);
        let p = MemoryPlan::resolve(
            &nc_rebar,
            false,
            0b111,
            0b111,
            UploadSetting::Auto,
            PlacementSetting::Auto,
        );
        assert_eq!(p.rebar_type(), Some(2));
        let w = p.placement(BufferClass::Weights);
        assert_eq!(w.primary_type, Some(2));
        assert_eq!(w.fallback_type, Some(0));
        assert_eq!(w.upload, UploadMode::Direct);
        assert!(w.mapped);
        assert!(!w.flags.contains(HC));

        // Single-heap UMA (e.g. Intel Xe1 ANV: no system_staging_type): falls back to CpuToGpu
        // for Staging, and Staged keeps Weights unmapped.
        let single_uma = props_one_heap_per_type(&[(DL | HV | HC | CA, true)]);
        let p = MemoryPlan::resolve(
            &single_uma,
            true,
            0b1,
            0b1,
            UploadSetting::Staged,
            PlacementSetting::Auto,
        );
        assert_eq!(p.system_staging_type(), None);
        assert_eq!(p.placement(BufferClass::Staging).primary_type, Some(0));
        assert_eq!(p.placement(BufferClass::Weights).upload, UploadMode::Staged);
        assert!(!p.placement(BufferClass::Weights).mapped);
    }

    #[test]
    fn direct_heap_fits_guards_capacity_and_live_budget() {
        assert!(direct_heap_fits(256 * MIB, 0, None, 64 * MIB));
        assert!(direct_heap_fits(256 * MIB, 192 * MIB, None, 64 * MIB));
        assert!(!direct_heap_fits(256 * MIB, 193 * MIB, None, 64 * MIB));
        assert!(!direct_heap_fits(256 * MIB, 0, None, 256 * MIB + 1));
        assert!(direct_heap_fits(256 * MIB, 0, Some(64 * MIB), 64 * MIB));
        assert!(!direct_heap_fits(
            256 * MIB,
            0,
            Some(64 * MIB - 1),
            64 * MIB
        ));
        // Overflow-safe check.
        assert!(!direct_heap_fits(u64::MAX, u64::MAX, None, 1));
    }

    #[test]
    fn non_coherent_flush_range_aligns_to_atom_and_clamps_to_block() {
        use crate::buffer::aligned_non_coherent_range;
        // Exact alignment.
        assert_eq!(
            aligned_non_coherent_range(0, 4096, 256, 512, 64),
            Some((256, 512))
        );
        // Unaligned start & end expand outward to atom boundaries.
        assert_eq!(
            aligned_non_coherent_range(0, 4096, 100, 50, 64),
            Some((64, 128))
        );
        // Clamps to block_size even when block_size is not an atom multiple (valid per Vulkan spec).
        assert_eq!(
            aligned_non_coherent_range(0, 300, 260, 40, 64),
            Some((256, 44))
        );
        // Non-zero alloc_offset + BdaSub offset.
        assert_eq!(
            aligned_non_coherent_range(128, 1024, 30, 70, 64),
            Some((128, 128))
        );
        // Zero length or past end returns None.
        assert_eq!(aligned_non_coherent_range(0, 4096, 0, 0, 64), None);
        assert_eq!(aligned_non_coherent_range(0, 4096, 4096, 64, 64), None);
        assert_eq!(aligned_non_coherent_range(0, 0, 0, 64, 64), None);
    }

    #[test]
    fn per_heap_accounting_tracks_charges_releases_and_subsets() {
        // Discrete layout: heap 0 is device-local (counted), heap 1 is host (uncounted).
        let discrete = MemoryPlan::resolve(
            &props_rebar_realistic(),
            false,
            0b1111,
            0b1111,
            UploadSetting::Auto,
            PlacementSetting::Auto,
        );
        discrete.charge(0, 100); // heap 0 (DL)
        discrete.charge(2, 50); // heap 0 (DL|HV|HC)
        discrete.charge(1, 200); // heap 1 (HV|HC)
        discrete.charge(99, 999); // out-of-range memory type ignored safely
        assert_eq!(discrete.heap_used(0), 150);
        assert_eq!(discrete.heap_used(1), 200);
        assert_eq!(discrete.heap_used(9), 0);
        assert_eq!(discrete.device_local_used(), 150);
        assert_eq!(discrete.counted_used(), 150);

        discrete.release(0, 100);
        discrete.release(2, 50);
        discrete.release(1, 200);
        discrete.release(99, 999);
        assert_eq!(discrete.heap_used(0), 0);
        assert_eq!(discrete.heap_used(1), 0);
        assert_eq!(discrete.device_local_used(), 0);
        assert_eq!(discrete.counted_used(), 0);

        // UMA layout: all heaps are counted, only device-local heaps are in device_local_used.
        let raphael = MemoryPlan::resolve(
            &props_amd_windows_raphael(),
            true,
            0b1111,
            0b1111,
            UploadSetting::Auto,
            PlacementSetting::Auto,
        );
        raphael.charge(0, 1000); // heap 0 (DL)
        raphael.charge(1, 500); // heap 1 (host)
        raphael.charge(2, 250); // heap 2 (DL small window)
        assert_eq!(raphael.heap_used(0), 1000);
        assert_eq!(raphael.heap_used(1), 500);
        assert_eq!(raphael.heap_used(2), 250);
        assert_eq!(raphael.device_local_used(), 1250);
        assert_eq!(raphael.counted_used(), 1750);
        raphael.release(0, 1000);
        raphael.release(1, 500);
        raphael.release(2, 250);
        assert_eq!(raphael.counted_used(), 0);
    }

    /// What the plan resolved from `placement` (`memory.placement`) on `props` leaves in a tuning
    /// report: the reason it returns, and the parameter's source text.
    fn placement_note(
        props: &vk::PhysicalDeviceMemoryProperties,
        unified_memory: bool,
        placement: &str,
    ) -> (Option<&'static str>, String) {
        let mut cfg = infr_core::config::Config::default();
        cfg.kernels.vulkan.tune.pin("memory.placement", placement);
        let facts = crate::tuning::tests::fixture("unknown");
        let resolved = crate::tuning::resolve::resolve_with_file(&facts, &cfg, None).unwrap();
        let mut report = resolved.report;
        let plan = MemoryPlan::resolve(
            props,
            unified_memory,
            0b111111,
            0b111111,
            UploadSetting::Auto,
            resolved.tuning.placement.into(),
        );
        let why = plan.note_placement_noop(&mut report);
        let param = report.params.iter().find(|p| p.key == "memory.placement");
        (
            why,
            param
                .expect("memory.placement is a parameter")
                .source
                .clone(),
        )
    }

    #[test]
    fn a_system_placement_that_does_not_resolve_is_noted_with_its_reason() {
        let one_heap = props_one_heap_per_type(&[(DL | HV | HC | CA, true)]);
        let (why, source) = placement_note(&one_heap, true, "system");
        let why = why.expect("a one-heap integrated GPU is a no-op");
        assert_eq!(
            why,
            "no non-device-local system memory type, uses device_local"
        );
        assert!(source.ends_with(&format!("; no-op: {why}")), "{source}");

        let (why, source) = placement_note(&props_rebar_realistic(), false, "system");
        let why = why.expect("a discrete GPU is a no-op");
        assert_eq!(why, "discrete GPU uses device_local");
        assert!(source.ends_with(&format!("; no-op: {why}")), "{source}");
    }

    #[test]
    fn a_system_placement_that_takes_effect_or_was_not_asked_for_is_not_noted() {
        let (why, source) = placement_note(&props_radv_raphael(), true, "system");
        assert_eq!(why, None);
        assert!(!source.contains("no-op"), "{source}");

        let one_heap = props_one_heap_per_type(&[(DL | HV | HC | CA, true)]);
        for (props, unified_memory) in [
            (one_heap, true),
            (props_radv_raphael(), true),
            (props_rebar_realistic(), false),
        ] {
            let (why, source) = placement_note(&props, unified_memory, "device_local");
            assert_eq!(why, None);
            assert!(!source.contains("no-op"), "{source}");
        }
    }

    #[test]
    fn placement_mode_resolves_system_on_two_heap_uma_and_falls_back_on_single_heap_and_discrete() {
        // RADV Raphael two-heap UMA: System puts Weights/KvCache/Activations/PagerArena in type 2
        // (uncached HV|HC, heap 0) with DL type 0 fallback, Staging/StagingRing in type 2 with
        // CpuToGpu type 3 fallback, and keeps Readback/HostWeights in type 5 (HOST_CACHED).
        let radv = MemoryPlan::resolve(
            &props_radv_raphael(),
            true,
            0b111111,
            0b111111,
            UploadSetting::Auto,
            PlacementSetting::System,
        );
        assert_eq!(radv.placement_setting(), PlacementSetting::System);
        assert_eq!(radv.placement_mode(), PlacementMode::System);
        for class in [
            BufferClass::Weights,
            BufferClass::KvCache,
            BufferClass::Activations,
            BufferClass::PagerArena,
        ] {
            let p = radv.placement(class);
            assert_eq!(p.primary_type, Some(2), "{class:?}");
            assert_eq!(p.fallback_type, Some(0), "{class:?}");
            assert_eq!(p.heap_index, Some(0), "{class:?}");
            assert!(p.mapped, "{class:?}");
            assert_eq!(p.upload, UploadMode::Direct, "{class:?}");
        }
        for class in [BufferClass::Staging, BufferClass::StagingRing] {
            let p = radv.placement(class);
            assert_eq!(p.primary_type, Some(2), "{class:?}");
            assert_eq!(p.fallback_type, Some(3), "{class:?}");
        }
        for class in [BufferClass::Readback, BufferClass::HostWeights] {
            let p = radv.placement(class);
            assert_eq!(p.primary_type, Some(5), "{class:?}");
            assert!(p.flags.contains(CA), "{class:?}");
        }
        // Restricted mask excluding system types falls back to DL type cleanly.
        assert_eq!(
            radv.resolve_for(BufferClass::Weights, 0b000011),
            Some((0, None))
        );
        assert_eq!(
            radv.resolve_for(BufferClass::KvCache, 0b111111),
            Some((2, Some(0)))
        );

        // RADV Raphael under DeviceLocal: DL primary with UMA overflow (type 2) fallback folded in.
        let radv_dl = MemoryPlan::resolve(
            &props_radv_raphael(),
            true,
            0b111111,
            0b111111,
            UploadSetting::Auto,
            PlacementSetting::DeviceLocal,
        );
        assert_eq!(radv_dl.placement_mode(), PlacementMode::DeviceLocal);
        for class in [
            BufferClass::Weights,
            BufferClass::KvCache,
            BufferClass::Activations,
            BufferClass::PagerArena,
        ] {
            let p = radv_dl.placement(class);
            assert_eq!(p.primary_type, Some(0), "{class:?}");
            assert_eq!(p.fallback_type, Some(2), "{class:?}");
            assert!(!p.mapped, "{class:?}");
            assert_eq!(p.upload, UploadMode::Staged, "{class:?}");
        }

        // AMD Windows Raphael 3-heap UMA: System uses type 1 (heap 1) with DL type 0 fallback.
        let amdwin_sys = MemoryPlan::resolve(
            &props_amd_windows_raphael(),
            true,
            0b1111,
            0b1111,
            UploadSetting::Auto,
            PlacementSetting::System,
        );
        assert_eq!(amdwin_sys.placement_mode(), PlacementMode::System);
        assert_eq!(
            amdwin_sys.placement(BufferClass::Weights).primary_type,
            Some(1)
        );
        assert_eq!(
            amdwin_sys.placement(BufferClass::Weights).fallback_type,
            Some(0)
        );
        assert_eq!(
            amdwin_sys.placement(BufferClass::Staging).primary_type,
            Some(1)
        );
        // Type 2 on AMD Windows Raphael is a 256 MiB small BAR window, so Staging never falls
        // back into it even under forced `system` placement.
        assert_eq!(
            amdwin_sys.placement(BufferClass::Staging).fallback_type,
            None
        );
        assert_eq!(
            amdwin_sys.resolve_for(BufferClass::Staging, 0b1111),
            Some((1, None))
        );
        assert_eq!(
            amdwin_sys.placement(BufferClass::Readback).primary_type,
            Some(3)
        );

        // Single-heap UMA (Intel Xe1 ANV): no off-DL system type -> resolves to DeviceLocal.
        let single_uma = props_one_heap_per_type(&[(DL | HV | HC | CA, true)]);
        let anv = MemoryPlan::resolve(
            &single_uma,
            true,
            0b1,
            0b1,
            UploadSetting::Auto,
            PlacementSetting::System,
        );
        assert_eq!(anv.placement_setting(), PlacementSetting::System);
        assert_eq!(anv.placement_mode(), PlacementMode::DeviceLocal);

        // Discrete GPUs (ReBAR & MX550): System is a no-op -> DeviceLocal.
        for (name, props) in [
            ("rebar", props_rebar_realistic()),
            ("mx550", props_mx550_realistic()),
        ] {
            let p = MemoryPlan::resolve(
                &props,
                false,
                0b1111,
                0b1111,
                UploadSetting::Auto,
                PlacementSetting::System,
            );
            assert_eq!(p.placement_setting(), PlacementSetting::System, "{name}");
            assert_eq!(p.placement_mode(), PlacementMode::DeviceLocal, "{name}");
        }
    }

    #[test]
    fn dump_is_deterministic_and_lists_heaps_classes_and_specials() {
        let plan = MemoryPlan::resolve(
            &props_amd_windows_raphael(),
            true,
            0b1111,
            0b1111,
            UploadSetting::Auto,
            PlacementSetting::Auto,
        );
        let a = plan.dump("Synthetic Raphael");
        let b = plan.dump("Synthetic Raphael");
        assert_eq!(a, b);
        assert!(a.contains(
            "memory plan for Synthetic Raphael (unified_memory=true, placement=auto (device_local), upload=auto, heaps=3, types=4)"
        ));
        assert!(a.contains("heap 2:"));
        assert!(a.contains("small_bar=true"));
        for class in BufferClass::ALL {
            assert!(a.contains(class.name()), "missing class {}", class.name());
        }
        assert!(a.contains("special: system_staging=1 rebar=- forced_direct=2"));
        assert!(!a.contains("uma_overflow="));
        assert!(!a.contains("host_overflow="));
        assert!(a.contains("class kv-cache-host type=-"));
        assert!(a.contains("class uma-spill     type=1"));

        let sys_plan = MemoryPlan::resolve(
            &props_radv_raphael(),
            true,
            0b111111,
            0b111111,
            UploadSetting::Auto,
            PlacementSetting::System,
        );
        let s1 = sys_plan.dump("Synthetic RADV Raphael");
        let s2 = sys_plan.dump("Synthetic RADV Raphael");
        assert_eq!(s1, s2);
        assert!(s1.contains(
            "memory plan for Synthetic RADV Raphael (unified_memory=true, placement=system (system), upload=auto, heaps=2, types=6)"
        ));
    }

    #[test]
    fn kv_cache_host_and_uma_spill_resolve_across_masked_type_bits() {
        // ReBAR dGPU: type 1 = HV|HC, type 3 = HV|HC|CA (both on non-DL heap 1).
        let rebar = MemoryPlan::resolve(
            &props_rebar_realistic(),
            false,
            0b1111,
            0b1111,
            UploadSetting::Auto,
            PlacementSetting::Auto,
        );
        assert_eq!(rebar.kv_class(false), BufferClass::KvCache);
        assert_eq!(rebar.kv_class(true), BufferClass::KvCacheHost);
        assert_eq!(rebar.placement(BufferClass::KvCache).fallback_type, None);
        assert_eq!(
            rebar.resolve_for(BufferClass::KvCacheHost, 0b1111),
            Some((1, None))
        );
        // Masking out uncached type 1 falls back to cached non-DL host-coherent type 3.
        assert_eq!(
            rebar.resolve_for(BufferClass::KvCacheHost, 0b1001),
            Some((3, None))
        );
        // Masking out all non-DL host-coherent types returns None.
        assert_eq!(rebar.resolve_for(BufferClass::KvCacheHost, 0b0101), None);
        assert_eq!(rebar.resolve_for(BufferClass::UmaSpill, 0b1111), None);

        // UMA (RADV Raphael): type 2 = HV|HC, type 5 = HV|HC|CA (both on non-DL heap 0).
        let radv = MemoryPlan::resolve(
            &props_radv_raphael(),
            true,
            0b111111,
            0b111111,
            UploadSetting::Auto,
            PlacementSetting::DeviceLocal,
        );
        assert_eq!(radv.resolve_for(BufferClass::KvCacheHost, 0b111111), None);
        assert_eq!(
            radv.resolve_for(BufferClass::UmaSpill, 0b111111),
            Some((2, None))
        );
        // Masking out type 2 falls back to cached non-DL host-coherent type 5.
        assert_eq!(
            radv.resolve_for(BufferClass::UmaSpill, 0b100001),
            Some((5, None))
        );
        // Masking out all non-DL host-coherent types returns None.
        assert_eq!(radv.resolve_for(BufferClass::UmaSpill, 0b011011), None);
    }

    #[test]
    #[ignore = "requires a Vulkan-capable GPU"]
    fn memory_plan_matches_actual_placements() {
        use infr_core::{Backend, backend::BufferUsage};
        use std::sync::Arc;

        for placement_override in [None, Some("system"), Some("device_local")] {
            let mut cfg = crate::test_config();
            if let Some(mode) = placement_override {
                cfg.kernels.vulkan.tune.pin("memory.placement", mode);
            }
            let be = crate::VulkanBackend::new_with(Arc::new(cfg)).expect("backend");
            let plan = &be.shared.memory_plan;
            eprintln!(
                "--- placement={placement_override:?} ---\n{}",
                be.memory_plan_dump()
            );

            match placement_override {
                Some("system") if plan.unified_memory() && plan.system_staging_type().is_some() => {
                    assert_eq!(plan.placement_mode(), PlacementMode::System);
                    assert!(be.system_placement());
                }
                Some("system") => {
                    // Discrete GPU or single-heap iGPU: system placement is a no-op.
                    assert_eq!(plan.placement_mode(), PlacementMode::DeviceLocal);
                    assert!(!be.system_placement());
                }
                Some("device_local") => {
                    assert_eq!(plan.placement_mode(), PlacementMode::DeviceLocal);
                    assert!(!be.system_placement());
                }
                _ => {}
            }
            // The setting is read from the plan, so that a tuning row that selects `system` is
            // covered too.
            let noop = plan.placement_setting() == PlacementSetting::System
                && plan.placement_mode() != PlacementMode::System;
            let source = &be
                .tuning_report()
                .params
                .iter()
                .find(|p| p.key == "memory.placement")
                .expect("memory.placement is a parameter")
                .source;
            assert_eq!(source.contains("no-op: "), noop, "{source}");

            for h in 0..plan.heaps().len() {
                assert_eq!(plan.heap_used(h), 0, "heap {h} should start at 0");
            }

            let actual_type_and_heap = |buf: &crate::VkBuffer| -> (u32, u32) {
                let ty = match &buf.backing {
                    crate::Backing::Pooled(a, _) => a.memory_type(),
                    crate::Backing::Vram { alloc, .. } => alloc.memory_type(),
                    crate::Backing::BdaSub(block) => match &block.buf.backing {
                        crate::Backing::Pooled(a, _) => a.memory_type(),
                        crate::Backing::Vram { alloc, .. } => alloc.memory_type(),
                        _ => panic!("unexpected BdaSub block backing"),
                    },
                    crate::Backing::ActSub(arena) => match &arena.backing {
                        crate::Backing::Pooled(a, _) => a.memory_type(),
                        crate::Backing::Vram { alloc, .. } => alloc.memory_type(),
                        _ => panic!("unexpected ActSub arena backing"),
                    },
                    crate::Backing::External { .. } => panic!("unexpected External backing"),
                    crate::Backing::Imported { mem_type, .. } => *mem_type,
                };
                let heap = plan.heap_of_type(ty).expect("valid heap index");
                (ty, heap)
            };

            // Non-arena classes: allocate, verify placement and per-heap charge, then drop and
            // verify per-heap accounting returns to 0.
            for (usage, class) in [
                (BufferUsage::Activations, BufferClass::Activations),
                (BufferUsage::KvCache, BufferClass::KvCache),
                (BufferUsage::Staging, BufferClass::Staging),
                (BufferUsage::Readback, BufferClass::Readback),
                (BufferUsage::HostWeights, BufferClass::HostWeights),
            ] {
                let buf = be.alloc(4096, usage).expect("alloc");
                let vk_buf = crate::as_vk_buf(buf.as_ref()).expect("VkBuffer");
                let (ty, heap) = actual_type_and_heap(vk_buf);
                let expected = plan.placement(class);
                assert_eq!(
                    Some(ty),
                    expected.primary_type,
                    "{placement_override:?} {usage:?}: actual memory type {ty} != plan {:?}",
                    expected.primary_type
                );
                assert_eq!(
                    Some(heap),
                    expected.heap_index,
                    "{placement_override:?} {usage:?}: actual heap {heap} != plan {:?}",
                    expected.heap_index
                );
                assert!(
                    plan.heap_used(heap as usize) > 0,
                    "{placement_override:?} {usage:?}: heap {heap} should be charged"
                );
                drop(buf);
                for h in 0..plan.heaps().len() {
                    assert_eq!(
                        plan.heap_used(h),
                        0,
                        "{placement_override:?}: heap {h} should return to 0 after dropping {usage:?}"
                    );
                }
            }

            // Staging ring slot: verify against the device's resolved ring placement.
            let ring_slot = match be.weight_ring_placement() {
                crate::RingPlacement::Bar => be
                    .make_buf_class(
                        crate::RING_SLOT_BYTES,
                        BufferClass::StagingRing,
                        Location::CpuToGpu,
                        "staging-ring-verify",
                        crate::pool::PoolUse::Other,
                        false,
                    )
                    .expect("bar staging slot"),
                crate::RingPlacement::System => {
                    let ty = plan
                        .system_staging_type()
                        .expect("system ring placement requires system_staging_type");
                    be.alloc_host_mapped(crate::RING_SLOT_BYTES, ty, plan.unified_memory())
                        .expect("system staging slot")
                }
            };
            let (ring_ty, ring_heap) = actual_type_and_heap(&ring_slot);
            match be.weight_ring_placement() {
                crate::RingPlacement::Bar => {
                    let expected = plan.placement(BufferClass::StagingRing);
                    assert!(
                        Some(ring_ty) == expected.primary_type
                            || Some(ring_ty) == expected.fallback_type,
                        "{placement_override:?}: staging ring slot landed in type {ring_ty}, expected {:?} or {:?}",
                        expected.primary_type,
                        expected.fallback_type
                    );
                    assert_eq!(plan.heap_of_type(ring_ty), Some(ring_heap));
                }
                crate::RingPlacement::System => {
                    assert_eq!(Some(ring_ty), plan.system_staging_type());
                }
            }
            assert!(plan.heap_used(ring_heap as usize) >= crate::RING_SLOT_BYTES as u64);
            drop(ring_slot);
            for h in 0..plan.heaps().len() {
                assert_eq!(
                    plan.heap_used(h),
                    0,
                    "{placement_override:?}: heap {h} should return to 0 after dropping staging ring slot"
                );
            }

            // PagerArena: matches plan placement.
            let (pager_arena, _) = be.alloc_arena_bda(4096).expect("pager arena");
            let vk_pa = crate::as_vk_buf(pager_arena.as_ref()).expect("VkBuffer");
            let (pa_ty, pa_heap) = actual_type_and_heap(vk_pa);
            let expected_pa = plan.placement(BufferClass::PagerArena);
            assert_eq!(Some(pa_ty), expected_pa.primary_type);
            assert_eq!(Some(pa_heap), expected_pa.heap_index);
            drop(pager_arena);
            for h in 0..plan.heaps().len() {
                assert_eq!(
                    plan.heap_used(h),
                    0,
                    "{placement_override:?}: heap {h} should return to 0 after dropping pager arena"
                );
            }

            // KvCacheHost: non-DL host-coherent BDA placement on discrete GPUs (`None` on UMA).
            let expected_kvh = plan.placement(plan.kv_class(true));
            if plan.unified_memory() {
                assert_eq!(
                    expected_kvh.primary_type, None,
                    "{placement_override:?}: KvCacheHost must be None on UMA"
                );
                assert!(
                    be.alloc_kv_host(4096).is_err(),
                    "{placement_override:?}: alloc_kv_host must fail on UMA"
                );
            } else if let Some(kvh_ty) = expected_kvh.primary_type {
                let kvh_heap = expected_kvh.heap_index.expect("KvCacheHost heap index");
                let dev_used_before = be.shared.device_used.load(Ordering::Relaxed);
                let kv_host = be.alloc_kv_host(4096).expect("alloc_kv_host");
                let (actual_ty, actual_heap) = actual_type_and_heap(&kv_host);
                assert_eq!(actual_ty, kvh_ty);
                assert_eq!(actual_heap, kvh_heap);
                assert_eq!(
                    be.shared.device_used.load(Ordering::Relaxed),
                    dev_used_before,
                    "{placement_override:?}: alloc_kv_host must leave device_used unchanged"
                );
                assert!(
                    plan.heap_used(kvh_heap as usize) > 0,
                    "{placement_override:?}: host heap {kvh_heap} should be charged"
                );
                drop(kv_host);
                for h in 0..plan.heaps().len() {
                    assert_eq!(
                        plan.heap_used(h),
                        0,
                        "{placement_override:?}: heap {h} should return to 0 after dropping KvCacheHost"
                    );
                }
            }

            // Weights: sub-allocated from the BDA weight arena, whose block stays on `be` until
            // drop.
            let w = be.alloc(4096, BufferUsage::Weights).expect("weights");
            let vk_w = crate::as_vk_buf(w.as_ref()).expect("VkBuffer");
            let (w_ty, w_heap) = actual_type_and_heap(vk_w);
            let expected_w = plan.placement(BufferClass::Weights);
            assert!(
                Some(w_ty) == expected_w.primary_type || Some(w_ty) == expected_w.fallback_type,
                "{placement_override:?}: weights landed in type {w_ty}, expected {:?} or {:?}",
                expected_w.primary_type,
                expected_w.fallback_type
            );
            assert_eq!(plan.heap_of_type(w_ty), Some(w_heap));
            assert!(plan.heap_used(w_heap as usize) > 0);
        }
    }
}
