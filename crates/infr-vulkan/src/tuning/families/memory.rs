//! The memory parameters: staging, pools and the shares of VRAM.

use super::types::{Axis, Kind, Param, Ty, Value, uint};
use crate::tuning::{MemoryPlacement, MemoryUpload, StagingRing};

pub(super) const PARAMS: &[Param] = &[
    Param {
        family: "memory",
        name: "wddm_budget_pct",
        kind: Kind::Host,
        ty: uint(1, 100),
        axis: Axis::None,
        doc: "the share, in percent, of each device-local heap that a Windows discrete device's \
              memory budget is held at. The driver's idle `heapBudget` starts near 97% of the \
              heap and can contract once the weights are allocated, so placement, the context \
              fit and the pager are sized against this share instead; 100 turns the cap off. \
              Read only on Windows, on a discrete device that reports VK_EXT_memory_budget",
        rule: "85 (a driver's row sets another share where its budget was measured: 90 for \
               RDNA4 under the AMD Windows driver)",
        default: |_, _| Value::Uint(85),
        get: |t, _| Value::Uint(u64::from(t.wddm_budget_pct)),
        set: |t, _, v| t.wddm_budget_pct = v.u32(),
    },
    Param {
        family: "memory",
        name: "guard_headroom_mib",
        kind: Kind::Host,
        ty: uint(0, 4096),
        axis: Axis::None,
        doc: "the headroom, in MiB, below the true heap that the allocation guard and the \
              KV-first placement share, covering allocation slop and driver-internal memory \
              where the driver reports no live budget; each subtraction reads the one resolved \
              value",
        rule: "256, the fixed headroom the guard and the placement held back before this \
               parameter existed",
        default: |_, _| Value::Uint(crate::GENERIC_RESERVE >> 20),
        get: |t, _| Value::Uint(u64::from(t.guard_headroom_mib)),
        set: |t, _, v| t.guard_headroom_mib = v.u32(),
    },
    Param {
        family: "memory",
        name: "post_kv_reserve_mib",
        kind: Kind::Host,
        ty: uint(0, 4096),
        axis: Axis::None,
        doc: "the device memory, in MiB, a live session commits after its KV cache \
              (pipelines, descriptor pools, command buffers), held back from the re-clamp and \
              the placement budgets",
        rule: "256, the 181 MiB measured on the RX 7900 XTX rounded up and held since; a device \
               row sizes it where the driver's own later memory was measured there",
        default: |_, _| Value::Uint(crate::GENERIC_RESERVE >> 20),
        get: |t, _| Value::Uint(u64::from(t.post_kv_reserve_mib)),
        set: |t, _, v| t.post_kv_reserve_mib = v.u32(),
    },
    Param {
        family: "memory",
        name: "weight_overhead_bp",
        kind: Kind::Host,
        ty: uint(0, 10_000),
        axis: Axis::None,
        doc: "the share, in parts per ten thousand (200 = 2%), that a pre-load fit and every \
              placement that prices a weight load or a pager or streaming arena add to the \
              arena's committed bytes, for first-fit tails past the arena floor and the driver's \
              own memory during the load. The load commits at least the floor, so 0 prices \
              exactly the floor and a load whose commitment passes it is under-priced by the \
              difference",
        rule: "200 (the 0.8% of heapUsage measured on the RX 7900 XTX on a 17.28 GiB load, \
               rounded up to a margin that held on every model tried); a device row sets a \
               smaller share where its driver's overhead was measured to be smaller",
        default: |_, _| Value::Uint(u64::from(crate::GENERIC_WEIGHT_OVERHEAD_BP)),
        get: |t, _| Value::Uint(u64::from(t.weight_overhead_bp)),
        set: |t, _, v| t.weight_overhead_bp = v.u32(),
    },
    Param {
        family: "memory",
        name: "staging_ring",
        kind: Kind::Host,
        ty: Ty::Choice(StagingRing::NAMES),
        axis: Axis::None,
        doc: "which memory the weight-load upload staging ring lives in. auto: system memory \
              where the driver itself reports a small separate device-local host-visible heap's \
              budget (no ceiling applied) below its size, so that the ring costs the guard twice \
              its bytes (the NVIDIA MX550), the device-local heap elsewhere, where it fills \
              faster; the Windows budget cap alone does not move it. \
              bar: always the device-local host-visible heap (a ring that does not fit it falls \
              back to system memory). system: always host-visible system memory outside \
              device-local memory, priced at 0 in the context fit; a device with no such memory \
              type fails the load",
        rule: "auto",
        default: |_, _| Value::Text(StagingRing::Auto.name().to_string()),
        get: |t, _| Value::Text(t.staging_ring.name().to_string()),
        set: |t, _, v| {
            t.staging_ring = StagingRing::from_name(v.text()).expect("validated as a staging ring");
        },
    },
    Param {
        family: "memory",
        name: "upload",
        kind: Kind::Host,
        ty: Ty::Choice(MemoryUpload::NAMES),
        axis: Axis::None,
        doc: "how host weight bytes reach device-local memory. auto: direct mapped writes through \
              a full-VRAM Resizable BAR heap on discrete GPUs, staged through system RAM \
              otherwise (never enables direct writes on a small BAR window). direct: direct \
              mapped writes through any device-local host-visible heap, falling back per \
              allocation to staged when heap capacity or budget runs out. staged: always stage \
              weight uploads through system RAM (when available) and copy with the GPU",
        rule: "auto",
        default: |_, _| Value::Text(MemoryUpload::Auto.name().to_string()),
        get: |t, _| Value::Text(t.upload.name().to_string()),
        set: |t, _, v| {
            t.upload =
                MemoryUpload::from_name(v.text()).expect("validated as a memory upload mode");
        },
    },
    Param {
        family: "memory",
        name: "placement",
        kind: Kind::Host,
        ty: Ty::Choice(MemoryPlacement::NAMES),
        axis: Axis::None,
        doc: "where weights, KV cache, and activations live on an integrated GPU. auto: \
              device_local unless a device/driver tuning row selects system. device_local: \
              device-local memory (with UMA overflow spill fallback on integrated GPUs). system: \
              on unified-memory GPUs with a non-device-local host-visible system heap, place \
              weights, KV cache, and activations directly in system memory (falling back per \
              allocation to device-local when the system heap fills) and disable MoE paging, \
              dense layer streaming, and the host tier; no-op on discrete GPUs and single-heap \
              integrated GPUs",
        rule: "auto (RADV RDNA2 integrated GPUs default to system via table row; AMD Windows \
               Raphael, Intel Xe1 ANV, and all discrete GPUs stay on device_local)",
        default: |_, _| Value::Text(MemoryPlacement::Auto.name().to_string()),
        get: |t, _| Value::Text(t.placement.name().to_string()),
        set: |t, _, v| {
            t.placement =
                MemoryPlacement::from_name(v.text()).expect("validated as a memory placement mode");
        },
    },
    Param {
        family: "memory",
        name: "block_min_mib",
        kind: Kind::Host,
        ty: uint(1, 4096),
        axis: Axis::None,
        doc: "the first shared block, in MiB, the Vulkan pool opens in a memory type that is not \
              host-visible; each further open block of the type doubles it (at most seven \
              times), up to memory.block_max_mib. A minimum above the maximum opens every block \
              at the maximum. Host-visible types keep their own 4 to 64 MiB schedule",
        rule: "4, the first block of the doubling schedule infr has run since aad0c0d6 \
               (gpu-allocator 0.28), which the heapr pool kept",
        default: |_, _| Value::Uint(crate::pool::MIN_DEVICE_BLOCK >> 20),
        get: |t, _| Value::Uint(u64::from(t.block_min_mib)),
        set: |t, _, v| t.block_min_mib = v.u32(),
    },
    Param {
        family: "memory",
        name: "block_max_mib",
        kind: Kind::Host,
        ty: uint(1, 4096),
        axis: Axis::None,
        doc: "the largest shared block, in MiB, a memory type that is not host-visible grows \
              to; a buffer below 32 MiB larger than the block its type would open next gets a \
              block of its own, while a pooled activation of 32 MiB or more \
              (memory.act_pool_max_mib) opens a shared block at least its own size. The \
              device's maxMemoryAllocationSize and the type's heap cap it further",
        rule: "256, gpu-allocator's former fixed device block, the cap of the doubling \
               schedule infr has run since aad0c0d6 (gpu-allocator 0.28)",
        default: |_, _| Value::Uint(crate::pool::MAX_DEVICE_BLOCK >> 20),
        get: |t, _| Value::Uint(u64::from(t.block_max_mib)),
        set: |t, _, v| t.block_max_mib = v.u32(),
    },
    Param {
        family: "memory",
        name: "retain_mib",
        kind: Kind::Host,
        ty: uint(0, 65_536),
        axis: Axis::None,
        doc: "the emptied shared blocks, in MiB per memory type that is device-local and not \
              host-visible, the Vulkan pool keeps open for the next forward instead of \
              destroying them: while a type has more than one block open, the budget caps its \
              empty bytes, the last block's included; a type with one block open keeps it \
              whatever this says. 0 keeps only that last block. Forced to 0 on a device \
              without VK_EXT_memory_budget, whose guard counts allocations by their own size \
              and would never see a kept block",
        rule: "0, gpu-allocator's keep-the-last-block rule, which the heapr pool kept",
        default: |_, _| Value::Uint(0),
        get: |t, _| Value::Uint(u64::from(t.retain_mib)),
        set: |t, _, v| t.retain_mib = v.u32(),
    },
    Param {
        family: "memory",
        name: "act_pool_max_mib",
        kind: Kind::Host,
        ty: uint(1, 4096),
        axis: Axis::None,
        doc: "the size, in MiB, from which an activation buffer gets a dedicated \
              VkDeviceMemory of its own; a smaller one is a range of the Vulkan pool's shared \
              blocks, kept for the next forward by the activation cache and memory.retain_mib. \
              A pooled activation of 32 MiB or more opens a shared block at least its own size. \
              KV cache, weight and arena buffers stay dedicated, and every other buffer is \
              pooled below 32 MiB, whatever this says",
        rule: "32, the size every buffer has been dedicated from since before the heapr pool \
               (DEDICATED_MIN)",
        default: |_, _| Value::Uint(crate::DEDICATED_MIN >> 20),
        get: |t, _| Value::Uint(u64::from(t.act_pool_max_mib)),
        set: |t, _, v| t.act_pool_max_mib = v.u32(),
    },
    Param {
        family: "memory",
        name: "act_arena",
        kind: Kind::Host,
        ty: Ty::Bool,
        axis: Axis::None,
        doc: "pack a static forward's used Internal activation tensors and op-internal scratch \
              into one lifetime-planned arena buffer instead of allocating one buffer per tensor \
              (falls back to Internal-only or separate buffers if the planned arena exceeds \
              maxStorageBufferRange)",
        rule: "true (validated bit-identical across all cached model families on Vulkan with \
               lower activation peak and reserve)",
        default: |_, _| Value::Bool(true),
        get: |t, _| Value::Bool(t.memory_act_arena),
        set: |t, _, v| t.memory_act_arena = v.flag(),
    },
];
