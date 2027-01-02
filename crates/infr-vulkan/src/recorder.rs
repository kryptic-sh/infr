//! Single-command-buffer forward recorder. Records many op dispatches (linear, rmsnorm,
//! rope, attention, silu_mul, add) into ONE command buffer with a conservative global
//! compute→compute barrier between each, then submits once on `finish()`. This collapses
//! the ~per-op submit+wait round-trips (the real bottleneck) to one per forward.
//!
//! Buffers are caller-owned `Box<dyn Buffer>` (from `Backend::alloc`); the recorder only
//! binds them. Reuses the cached kernels in `VulkanShared.kernels`.

use std::cell::RefCell;

use ash::vk;

use crate::precision::{self as om, Q8_OUTLIER, Q8_PLAIN, Q8_ROW, Q8_TWO_CODE};
use crate::precision::{Int8Reading, Outputs};
use infr_core::emulate::order::ReduceOrder;
use infr_core::precision::{Part, Precision, Rounds};
use infr_core::{backend::Buffer, error::Result};

use super::compute_kernel::ComputeKernel;
use super::gpu_wait::SubmitDesc;
use super::lease::{CmdLease, Semaphores, wait_idle};
use super::{Backing, VkBuffer, VulkanBackend, as_vk_buf, be};

mod attention;
mod attention_cm8;
mod attention_kv_store;
mod attention_mla;
pub use attention_mla::{MLA_FLASH_BM, MLA_FLASH_HD_K, MLA_FLASH_HD_V, MLA_FLASH_SHARED_BYTES};
mod attention_prefill;
mod attention_probes;
mod attention_replay;
mod attention_split;
mod bda_chunk;
mod binding;
mod canvas_step;
mod checks;
mod choose;
mod choose_expert;
mod choose_prefill;
#[cfg(test)]
mod chunk_math_tests;
mod construct;
mod dispatch;
mod elementwise;
mod exl3;
pub use exl3::EXL3_MROW_MAX;
#[cfg(test)]
mod exl3_tests;
mod gates;
mod hazard;
mod hyper;
mod index_pool;
mod kda;
mod linear;
mod linear_kq;
mod linear_mmv;
pub use linear_mmv::RowTileCodes;
mod linear_native;
mod marks;
mod matmul;
mod matmul_cm;
mod matmul_experts;
mod matmul_fma;
mod matmul_mmq;
mod mla_indexer;
mod moe;
mod moe_bias;
pub use moe_bias::{ActBias, DownBias, GateUp, Q8Out};
mod msa;
mod norm;
mod op_tap;
mod pending;
mod qk_norm_rope;
mod recorded;
mod recurrent;
mod rope;
mod sample;
mod stamps;
mod submit;
#[cfg(test)]
#[path = "recorder/recorder_tests.rs"]
mod tests;
#[cfg(test)]
pub use tests::takes_shuffle_build;
mod work_cut;
use work_cut::{WatchStamps, account_work};

pub use bda_chunk::bda_weight_breaches;
pub use bda_chunk::check_bda_chunk_cap;
#[cfg(test)]
use bda_chunk::{
    BDA_CHUNK_ROW_ALIGN, BDA_CHUNK_UNIT_MAX, OutRowChunk, bda_out_f_chunks, with_bda_chunk_caps,
};
use bda_chunk::{bda_chunk_caps, bda_gemv_needs_chunk, embed_gather_folds};
pub use binding::STORAGE_OFFSET_ALIGN;
#[cfg(test)]
pub use checks::ATTN_SPLIT_MAX_HD;
pub use checks::{
    ATTN_FLASH_HD256_MAX_HD, ATTN_FLASH_MAX_HD, ATTN_KV_MAX_HD, ATTN_MAX_CHUNKS, ATTN_MROWS_CHUNK,
    ATTN_MROWS_MAX_HD, ATTN_PARTIAL_MAX_CHUNK, DN_MAX_KD, F32_MO_MAX_TPO_LOG2, GEMV_MROW_M16_ROWS,
    GEMV_MROW_ROWS, MLA_MAX_KEY_LEN, MLA_MAX_KV_LORA_RANK, MMV_MROW_M4_ROWS, MMV_MROW_M16_ROWS,
    MMV_MROW_ROWS, QK_NORM_ROPE_MAX_HD, SAMPLE_KMAX, fma_wide_grid_x, kq_fma_grid_x, row_chunks,
};
use checks::{
    ExpertSlots, assert_mrow_rows, assert_residual_rows, assert_shared_limit, assert_split_limits,
    attn_combine_fast_ntile, attn_combine_ntile, check_native_k, expert_gemv_needs, expert_grid_x,
    expert_lut_need, expert_mmv_multi_needs, expert_mmv_needs, nc_gemm_groups,
};
#[cfg(test)]
pub use dispatch::{TestGrids, capture_test_grids, note_test_grid};
pub use kda::KDA_CHUNKED_SHARED_BYTES;
pub use pending::PendingSegment;
use pending::account_segment;
pub use recorded::RecordedCmd;
pub use recorded::RecordedSegment;
#[cfg(test)]
pub use recurrent::DN_PREP_KSTEP;
pub use recurrent::{
    DELTANET_CHUNKED_SHARED_BYTES, DELTANET_PREP_NC_SHARED_BYTES, DELTANET_SCAN_Q8_SHARED_BYTES,
    DELTANET_SPLIT_SHARED_BYTES,
};
use stamps::intern_label;

#[cfg(test)]
use choose::gemm_proj_warp;
#[cfg(test)]
pub use choose::mmv_mrow_order;
pub use choose::{
    MmvO4, kq_fma_gemv_rows, mmv_mrow_declared, mmv_mrow_fuseq_variant, mmv_mrow_variant,
};
use choose::{
    f32_gemv_kernel_name, f32_mo_tpo_log2, gemm_proj_kernel, kq_warp_math, native_id_sg_choice,
    native_rm_choice, native_sg_choice,
};
pub use choose::{gemm_warp_softcap_tile, gemm_warp_tile_choice, gemm_warp_use_wide_off};
pub use choose_expert::moe_mmq_hi_ok;
use choose_expert::{
    moe_mmq_avg_rows, moe_mmq_bm16_ok, moe_mmq_desc, moe_mmq_small_tile, moe_mmq_tile_choice,
};
pub use choose_prefill::{
    FLASH_HD256_BM, flash_bm_checked, flash_fold_plan, flash_hd256_deq_shared_bytes,
    flash_hd256_tile_shared_bytes, flash_min_shared_bytes, flash_own_tile_shared_bytes,
    flash_reg_br, flash_tile_fits, flash_tile_shared_bytes, flash_warp_on, resolve_flash_stage,
};
#[cfg(test)]
pub use choose_prefill::{
    flash_bm, flash_fold_tile_shared_bytes, flash_kernel_name, flash_reg_tile_shared_bytes,
    flash_routed_build,
};
use choose_prefill::{flash_kernel, nonfa_pv_warp, nonfa_qk_warp};

/// Coopmat prefill shmem-staging mode for `attention_prefill_flash` (Levers 2 & 5,
/// kv-decode-perf-levers). `Off` = the default direct coopMatLoad from the bound descriptor.
/// `Stage` (`attn_flash.stage`) stages the f16 K/V tile into shmem and coopMatLoads from there.
/// `Dequant(dt)` (`attn_flash.dequant`) decodes the quantized GGUF block cache `dt` to f16 in the
/// stage, skipping the dequant_kv_f16 prepass. Both route through `attn_flash_partial`'s staged
/// builds and force the split-K partial+combine path.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FlashStage {
    Off,
    Stage,
    Dequant(infr_core::DType),
}

/// State columns carried per subgroup by the token-serial DeltaNet scan; must match
/// `deltanet_seq.comp`'s `NCOL`.
///
/// Raising NCOL cuts the redundant k̂/q̂ cache re-reads (every column-workgroup of a head reads the
/// same row each token, ~1.07 GB/layer of L2 traffic at NCOL=1) and lets the NCOL reductions
/// pipeline — but it divides the wave count by NCOL, and this kernel is latency-bound, so the two
/// effects fight and the curve has an interior optimum. Measured, Ornith-35B pp512, scan total over
/// the 30 DeltaNet layers: NCOL=1 → 10.07ms (2048 waves), NCOL=2 → 8.29ms (1024), NCOL=4 → 9.42ms
/// (512), NCOL=8 → 14.06ms (256, register pressure). NOTE this is NOT a bandwidth-bound kernel: the
/// 4x traffic cut from NCOL=1→4 bought only ~6%, which is what ruled the bandwidth theory out.
pub const DN_SEQ_NCOL: usize = 2;

/// State columns carried per subgroup by the single-token 0-LDS DeltaNet decode kernel; must match
/// `deltanet_decode.comp`'s `NCOL`.
pub const DN_DECODE_NCOL: usize = 2;

/// The batched-MoE expert GEMMs' default column tile ([`infr_core::tensor::MOE_EXPERT_GEMM_TILE_N`],
/// `BN` in the `native_gemm_mmq_*` EXPERT_GRID builds; the wide `_xp128`/`_xp32w` builds double
/// it). The kernels cover `n` in whole tiles only and write nothing past the last one, so `n` must
/// be a multiple of the tile a dispatch picks: [`Recorder::matmul_mmq_experts`] and
/// [`Recorder::matmul_mmq_experts_paged`] refuse one that is not, and the adapter's batched
/// `MoeFfn` arms send such a shape to the small-m id-GEMV path instead
/// ([`infr_core::tensor::moe_expert_gemm_widths_ok`]).
pub const MOE_EXPERT_BN: usize = infr_core::tensor::MOE_EXPERT_GEMM_TILE_N;

/// The chunk `hadamard.comp`'s narrow build (`HAD_S`) holds: the widest block it serves.
pub const HADAMARD_NARROW_BLOCK: usize = 128;
/// The block `hadamard_s512` / `hadamard_s512_q8` build serves (one block per workgroup).
pub const HADAMARD_S512_BLOCK: usize = 512;
/// The block `hadamard_s1024` / `hadamard_s1024_q8` build serves (one block per workgroup).
pub const HADAMARD_S1024_BLOCK: usize = 1024;
/// Ceiling on `n_expert` for the GPU MoE top-k router. It is the host's copy of `moe_topk.comp`'s
/// `ssel_adj` capacity, which that shader sizes from its own chunked-scan headroom; the selection
/// scan indexes every expert unconditionally, so a model above this would write and read past the
/// array — undefined behaviour rather than a refusal. `moe_topk_shader_ceiling_matches_host` is
/// what keeps the two from drifting.
const MOE_TOPK_MAX_EXPERTS: usize = 1024;

/// Ceiling on `n_expert_groups` for the GPU router's group-limited routing: the host's copy of
/// `moe_topk.comp`'s `MOE_TOPK_MAX_GROUPS`, the size of the private per-group arrays the shader
/// indexes by group without a bound check. `moe_topk_group_bound_matches_host` keeps the two
/// together.
const MOE_TOPK_MAX_GROUPS: u32 = 64;

/// Upper bound on the number of buffers any single recorded dispatch binds (the widest kernel
/// binds ≤ ~9). Sizes the stack scratch arrays in `dispatch3`/`dispatch_indirect`/`bind_descriptors`
/// so those hot recording paths never touch the heap; `ComputeKernel::check_call` guards the bound.
pub const MAX_DISPATCH_BINDINGS: usize = 16;

/// Lanes per `rope.comp` workgroup, one workgroup per (token, head). MIRRORS the shader's
/// `local_size_x`; `rope_wg_matches_shader` fails on a drift.
#[cfg(test)]
pub const ROPE_WG: usize = 64;

/// Threads per `attn.comp` workgroup, one per (token, head): an attention grid is this many times
/// fewer workgroups than the (token, head) pairs it covers. MIRRORS the shader's `local_size_x`;
/// `attention_wg_matches_shader` fails on a drift.
pub const ATTENTION_WG: usize = 64;

/// Threads per `splitk_reduce.comp` workgroup, one per output element.
/// MIRRORS the shader's `local_size_x`; `splitk_reduce_wg_matches_shader` fails on a drift.
pub const SPLITK_REDUCE_WG: usize = 64;

/// Threads per `moe_ep_band_remap.comp` workgroup, one per packed (token, slot) assignment.
/// MIRRORS the shader's `local_size_x`; `moe_ep_band_remap_wg_matches_shader` fails on a drift.
pub const MOE_EP_BAND_REMAP_WG: usize = 64;

/// Threads per `moe_paged_hit.comp` workgroup, the lanes that check the routed expert ids.
/// MIRRORS the shader's `local_size_x`; `moe_paged_hit_consts_match_host` fails on a drift.
#[cfg(test)]
pub const MOE_PAGED_HIT_WG: usize = 64;

/// 32-element blocks `quant_q8.comp` quantizes per workgroup, one subgroup each. MIRRORS the
/// shader's `QUANT_Q8_BLOCKS_PER_WG`; `quant_q8_blocks_per_wg_matches_shader` fails on a drift.
pub const QUANT_Q8_BLOCKS_PER_WG: usize = 8;

/// How far a block's largest activation must stand above every other one for `quant_q8.comp`'s
/// `-DHI` build to carry it apart (the CPU's `HI_RATIO`, at one outlier per 32-element block).
/// MIRRORS the shader's `QUANT_Q8_HI_RATIO`; `quant_q8_hi_ratio_matches_shader` fails on a drift.
#[cfg(test)]
pub const QUANT_Q8_HI_RATIO: f32 = infr_core::emulate::HI_RATIO;

/// The second code of the two-code activations (`quant_q8.comp`'s `-DLO`) counts in steps of a
/// block's `dact / QUANT_Q8_LO_DIV`; its consumers scale its term by the reciprocal. MIRRORS the
/// shaders' `quant_lo.glsl`; `quant_q8_lo_div_matches_shader` fails on a drift.
pub const QUANT_Q8_LO_DIV: f32 = infr_core::emulate::LO_DIV;

/// Which causal depthwise conv a shared conv dispatch records: qwen35's conv + SiLU
/// (`Op::Conv1dSilu`) or LFM's gated short convolution (`Op::ShortConv`, the `-DSHORTCONV` builds
/// of the same shaders).
#[derive(Clone, Copy)]
enum ConvKind {
    Silu,
    Short,
}

pub struct Recorder<'a> {
    be: &'a VulkanBackend,
    /// The command buffer being recorded and its pool, on lease for this recorder. `None` only
    /// after ownership transfers into a `PendingSegment` or `RecordedSegment`.
    lease: RefCell<Option<CmdLease>>,
    /// `lease`'s buffer, kept here for the recording calls; replaced together with it.
    cmd: std::cell::Cell<vk::CommandBuffer>,
    /// Descriptor pools, GROWN on exhaustion (a batched-MoE prefill chunk records ~50k dispatches
    /// — far beyond any fixed max_sets). The last entry is the active pool; `alloc_set` appends a
    /// fresh one on ERROR_OUT_OF_POOL_MEMORY. Empty on the push-descriptor path, which never
    /// allocates a set.
    pools: std::cell::RefCell<Vec<vk::DescriptorPool>>,
    /// The ranges read and written since the last barrier, for hazard detection.
    pending: RefCell<hazard::Pending>,
    /// Whether any un-barriered write was produced by a transfer (copy) rather than a shader.
    dirty_transfer: std::cell::Cell<bool>,
    barriers: RefCell<usize>,
    /// The buffer an indirect dispatch being recorded takes its arguments from, so `sync` widens the
    /// barrier to cover the indirect-command read when they were written since the last one.
    indirect_args: std::cell::Cell<Option<vk::Buffer>>,
    /// GPU-written dispatch args ([`Self::attn_live_prologue`], [`Self::moe_paged_hit`]) that no
    /// barrier since has made visible to the indirect-command read: the next barrier `sync`
    /// records covers it, whatever that barrier is for, as it forgets the write the args came from.
    args_unfenced: std::cell::Cell<bool>,
    /// Barriers recorded here that cover the indirect-command read.
    #[cfg(test)]
    indirect_barriers: std::cell::Cell<usize>,
    /// The last hazard barrier's scope and whether it used the `synchronization2` form.
    #[cfg(test)]
    last_hazard: std::cell::Cell<Option<(hazard::HazardScope, bool)>>,
    /// Debug knobs, resolved ONCE at construction from the backend's `Config` — `debug.barrier`,
    /// `debug.full_barrier`, `prof.stages`. Per-dispatch paths read these fields, never a
    /// config tree walk and never the environment.
    barrier: bool,
    full_barrier: bool,
    stages: bool,
    /// Per-op GPU timestamp profiling (INFR_PROF_OPS): a timestamp before EVERY dispatch — labeled
    /// automatically with the dispatched kernel's name at the `dispatch3`/`dispatch_indirect`
    /// chokepoints — plus one at finish. No manual stamp calls; aggregation by label happens at
    /// report time.
    prof_ops: bool,
    /// INFR_PROF_OP_SHAPES (on top of INFR_PROF_OPS): GEMV/GEMM dispatches get shape-itemized labels
    /// (`kind:mM:KxN`) instead of the bare kernel name. Read once at construction.
    op_shapes: bool,
    query_pool: std::cell::Cell<vk::QueryPool>,
    /// Whether transient Vulkan handles (`query_pool`, `seg_query_pool`, `watch`, `pools`) have
    /// already been freed or transferred out to a segment.
    released: std::cell::Cell<bool>,
    /// Two timestamps bracketing this command buffer's GPU execution (index 0 written first,
    /// index 1 by `finish`/`finish_nowait`), for the submit splitter's GPU-time measurement
    /// (`crate::ForwardClock`). Null on a persistent recorder or when the queue writes no
    /// timestamps; the completed segment then counts as untimed.
    seg_query_pool: std::cell::Cell<crate::shared::StampQueryPool>,
    ts_labels: RefCell<Vec<&'static str>>,
    /// Dispatches past the query-pool capacity: counted (and reported) instead of stamped.
    ts_dropped: std::cell::Cell<usize>,
    /// Every decode attention group decision this recording made
    /// ([`Self::attn_decode_replay_kernel`]), which the recorded decode tape keeps to tell when
    /// the live depth has moved a layer into another ladder band.
    gqa: RefCell<Vec<crate::kernels::DecodeGqa>>,
    /// One-shot prof_ops label override: the NEXT dispatch's timestamp uses this instead of the
    /// kernel name, then clears it. Lets a caller attribute a generic kernel (e.g. the lm_head
    /// GEMM vs a projection, expert gate_up vs down) to a distinct bucket without per-op API
    /// plumbing.
    next_label: std::cell::Cell<Option<&'static str>>,
    /// Record-once: when set, the command buffer is begun resubmittable (no ONE_TIME_SUBMIT) and
    /// `finish_record` hands back its cmd buffer + pool (a [`RecordedCmd`]) instead of submitting and
    /// freeing — so the caller can replay it across tokens.
    persistent: bool,
    /// Creation time — INFR_PROF prints the host record time vs the submit+GPU wait in `finish`.
    t0: std::time::Instant,
    /// See [`Self::suppress_sync`]: while set, `sync` holds a command only against what was
    /// pending before the batch's first dispatch, never against the batch's own members.
    suppress: std::cell::Cell<bool>,
    /// Dispatches recorded into THIS command buffer so far (counted at the `stamp` chokepoint).
    /// The submit splitter reads it to decide when the segment has grown to the device's cap —
    /// see `VulkanShared::submit_dispatch_cap` and the adapter's `execute_static`.
    dispatches: std::cell::Cell<usize>,
    /// The first and last kernel recorded into this command buffer, so a submit that never
    /// completes can be named (`gpu_wait::SubmitDesc`).
    first_op: std::cell::Cell<Option<&'static str>>,
    last_op: std::cell::Cell<Option<&'static str>>,
    /// `last_op` before the newest dispatch: a dispatch cut into ranges can open a new command
    /// buffer before its first range, and the one it leaves must not name it.
    prev_last_op: std::cell::Cell<Option<&'static str>>,
    /// `kernels.vulkan.bda_chunk_elems` / `_bytes`, HOISTED here at construction (they used
    /// to be two env-seeded `AtomicU64` memos). Read on the decode GEMV path via
    /// [`Self::chunk_caps`].
    bda_chunk_elem_cap: u64,
    bda_chunk_byte_cap: u64,
    /// Process-unique id of this recording (see [`Self::serial`]).
    serial: u64,
    /// The work bound (`crate::work`): what the next dispatch costs, said by the op recording it
    /// ([`Self::work_next`]) and consumed by that dispatch.
    work_next: std::cell::Cell<Option<crate::work::WorkTag>>,
    /// Estimated GPU time of the dispatches recorded here so far, in ns: the submit splitter's
    /// work trigger ([`Self::work_ns`]).
    work_ns: std::cell::Cell<u64>,
    /// The dispatches timed for the work estimate (`crate::work::WorkModel::watch`).
    watch: RefCell<WatchStamps>,
    /// The estimated work recorded into this command buffer, by kernel, for the model to set
    /// against the buffer's measured GPU time (`crate::work::WorkModel::calibrate`).
    seg_work: RefCell<crate::work::SegmentWork>,
    /// An error met while recording that a dispatch method cannot return: a kernel did not build
    /// ([`ComputeKernel::is_unbuilt`]), a descriptor set could not be allocated, a submit made in
    /// the middle of an op failed ([`Self::rollover`]), an expert GEMM's grid was refused
    /// ([`Self::expert_grid_x_or_refuse`]), a graph's shape was one the kernels cannot read
    /// ([`Self::expert_stride`], [`Self::native_k_fits`]), a binding was shorter than its dispatch
    /// reads or writes ([`Self::bindings_fit`]), a grid was past the device's
    /// `maxComputeWorkGroupCount` ([`crate::caps::KernelLimits::check_grid`]), a call was not the
    /// kernel's ([`ComputeKernel::check_call`]), a copy or fill did not fit its buffers
    /// (`check_copy_ranges`, `check_extent`), or the `DISPATCH_BASE` twin of a dispatch being
    /// cut could not be built ([`VulkanBackend::dispatch_base_pipeline`]). The open command buffer
    /// is then never submitted, and finishing the recorder returns this.
    failed: RefCell<Option<infr_core::error::Error>>,
    /// Command buffers this recorder already submitted itself, oldest first: a dispatch cut into
    /// ranges puts each range in its own submit ([`Self::rollover`]). Finishing the recorder waits
    /// for them before anything that could free what they use.
    flushed: RefCell<crate::segmenter::InFlight<PendingSegment>>,
    /// Dispatches in every command buffer this recorder submitted itself, whether still in
    /// `flushed` or already waited for.
    flushed_dispatches: std::cell::Cell<usize>,
    /// The backend records what each dispatch computes in (`precision`): read once here, so a
    /// recorder of a backend that does not pays one bool per dispatch.
    math_on: bool,
}

/// K/V rows per tile the flash prefill kernels load (their BN): they read K up to `kv_len`
/// rounded up to this (V past `kv_len` they stage as zeros instead).
pub const FLASH_KV_TILE: usize = 64;

/// Shared-memory bytes per query row of the `-DSTAGE` / `-DDEQUANT` flash builds' tile scratch
/// (`Ss` + `Ps` + `Os` + softmax state, without the per-subgroup `Vt` masked-V tiles):
/// `64 * 4 + 64 * 2 + 128 * 4 + 3 * 4 = 908` B/row. Keep in sync with
/// `attn_flash_{partial,warp}.comp`.
const FLASH_STAGE_SHARED_PER_ROW: u32 = 908;

/// The shared-memory slab the `-DSTAGE` / `-DDEQUANT` flash builds hold in place of the masked V
/// tiles (`KVstg[BN*32]` f16 = 4,096 B).
const FLASH_STAGE_SLAB_BYTES: u32 = 64 * 32 * 2;

/// Shared memory `attn_flash_sg` takes: a 1024-float slab for each of its 4 subgroups (16,384 B).
const FLASH_SG_SHARED_BYTES: u32 = 4 * 1024 * 4;

/// K/V rows the non-FA prefill pads `kv_len` to (the 8-warp `attn_qk`'s BN). `attn_qk` reads K up
/// to it; `attn_pv` reads no V row at or past `kv_len`.
pub const NONFA_KV_TILE: usize = 256;
// `attn_softmax` overwrites each row's scores with its f16 P chunk by chunk of 256 keys, which is
// safe only when every row is a whole number of such chunks.
const _: () = assert!(NONFA_KV_TILE.is_multiple_of(256));

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl<'a> Recorder<'a> {
    /// Process-unique id of this recording. Unlike the command buffer handle, never reused, so
    /// state noted against a recording (the weight pagers' staged placements) can be matched to
    /// the one that is later discarded rather than to an earlier, submitted one.
    pub(crate) fn serial(&self) -> u64 {
        self.serial
    }

    /// The backend's resolved tuning set (the native-GEMV routing among it), borrowed.
    #[inline]
    fn tuning(&self) -> &crate::tuning::Tuning {
        self.be.tuning()
    }

    /// The decode attention group decisions made into this recording, drained: a recorded decode
    /// tape keeps them so it can re-record when the live depth changes a band.
    pub(crate) fn take_gqa_decisions(&self) -> Vec<crate::kernels::DecodeGqa> {
        self.gqa.borrow_mut().drain(..).collect()
    }

    /// Pinned subgroup size for the decode GEMV/reduction family (`caps.sg_pref`: 64 on
    /// wave64-only GCN, 16 on Intel, `subgroup_max` on narrower-only devices, 32 elsewhere).
    fn sgp(&self) -> u32 {
        self.be.caps().sg_pref
    }

    /// Whether the decode GEMV family should use its `-DSG=16` SPIR-V twins (`sg_pref == 16`).
    fn sg16(&self) -> bool {
        self.sgp() == 16
    }

    /// Native subgroup width for converted `params.glsl` kernels that previously pinned 32:
    /// `64` on the wave64 path (native 64, `W64 = false`), `subgroup_max` on narrow-only or
    /// forced-narrow devices (`subgroup_max < 32`), and `32` elsewhere (RDNA, NVIDIA, Intel
    /// `[8, 32]`).
    pub(crate) fn native_sg_of(be: &VulkanBackend) -> u32 {
        if be.shared.wave64 {
            return crate::ops::WAVE64_WIDTH;
        }
        let max_sg = be.caps().subgroup_max;
        if max_sg > 0 && max_sg < 32 {
            max_sg
        } else {
            32
        }
    }

    fn native_sg(&self) -> u32 {
        Self::native_sg_of(self.be)
    }

    /// The parameters that run a multi-subgroup `params.glsl` module at the workgroup width it
    /// declares, in subgroups of [`Self::native_sg_of`] lanes: for tests that build one of the
    /// row reductions, or an edited copy, without going through its dispatcher.
    #[cfg(test)]
    pub(crate) fn declared_params_of(be: &VulkanBackend, spv: &[u32]) -> crate::spec::KernelParams {
        let sg = Self::native_sg_of(be);
        let [threads, _, _] = crate::spirv::local_size(spv).expect("a compute module's width");
        crate::spec::KernelParams::multi(sg, threads / sg)
    }

    /// Subgroups per workgroup for a `params.glsl` kernel aiming at `target_wg` invocations at
    /// subgroup width `sg`, capped to `maxComputeWorkGroupInvocations`, `maxComputeWorkGroupSize[0]`,
    /// and (when reported) `maxComputeWorkgroupSubgroups`.
    fn capped_warps(&self, sg: u32, target_wg: u32) -> u32 {
        let limits = self.be.kernel_limits();
        let max_wg = limits.workgroup_invocations.min(limits.workgroup_size[0]);
        let mut warps = (target_wg.min(max_wg) / sg).max(1);
        if limits.workgroup_subgroups > 0 {
            warps = warps.min(limits.workgroup_subgroups);
        }
        warps
    }

    /// The parameters of the subgroup decode GEMV (`native_gemv_sg.comp`) at `rows` output rows a
    /// workgroup: the width `gemv_sg.width` resolved to.
    fn gemv_sg_params(&self, rows: u32) -> crate::spec::KernelParams {
        crate::spec::KernelParams::single(self.tuning().gemv_sg_width, rows)
    }

    /// The parameters of the `reg` decode GEMV (`native_gemv_rm_v2.comp`) over rows of `in_f`
    /// weights. A subgroup takes 32 weights a lane, so a row it covers in one pass leaves any
    /// further subgroup with nothing but barriers to wait at.
    fn gemv_reg_params(&self, in_f: usize) -> crate::spec::KernelParams {
        if in_f <= self.tuning().gemv_reg_single_max_in_f {
            crate::spec::KernelParams::multi(self.sgp(), 1)
        } else {
            self.wg64_params()
        }
    }

    /// Parameters of a 32-invocation (1-warp) multi-subgroup `params.glsl` kernel at `self.sgp()`
    /// (`native_gemv_kq_warp*`, `native_mmv_q2_warp*`): `(64, 1)` on wave64 (native 64),
    /// `(32, 1)` on wave32, `(16, 2)` on Intel, `(8, 4)` / `(4, 8)` on narrower devices.
    fn wg32_params(&self) -> crate::spec::KernelParams {
        let sg = self.sgp();
        crate::spec::KernelParams::multi(sg, self.capped_warps(sg, 32))
    }

    /// Parameters and effective 32-lane strips per workgroup for `exl3_mmv.comp` at a requested
    /// `warps` (1, 2, or 4 strips). On wave64 (`sg = 64`), `warps = 1` rounds up to 1 native
    /// 64-lane wave covering 2 strips; on narrower devices `P_WARPS` scales to keep `32 * warps`
    /// invocations per workgroup.
    fn exl3_mmv_params(&self, warps: usize) -> (crate::spec::KernelParams, usize) {
        let sg = self.native_sg();
        let k_warps = self.capped_warps(sg, 32 * warps as u32);
        let params = crate::spec::KernelParams::multi(sg, k_warps);
        let effective_strips = ((params.sg * params.warps) / 32).max(1) as usize;
        (params, effective_strips)
    }

    /// The parameters of a 64-invocation multi-subgroup `params.glsl` kernel at `self.sgp()`
    /// lanes per subgroup (`P_WARPS = 64 / P_SG`, capped to device limits).
    fn wg64_params(&self) -> crate::spec::KernelParams {
        let sg = self.sgp();
        crate::spec::KernelParams::multi(sg, self.capped_warps(sg, 64))
    }

    /// Parameters of a 256-invocation multi-subgroup `params.glsl` kernel (norms, softmax, row
    /// quantizers) at `self.native_sg()`, capped to device workgroup limits.
    fn wg256_params(&self) -> crate::spec::KernelParams {
        let sg = self.native_sg();
        crate::spec::KernelParams::multi(sg, self.capped_warps(sg, 256))
    }

    /// Parameters of a 256-invocation multi-subgroup `params.glsl` kernel whose shared-memory tree
    /// reduction requires `P_WG_X` to be a power of two (e.g. `dg_eb_sample.comp`).
    fn wg256_pow2_params(&self) -> crate::spec::KernelParams {
        let sg = self.native_sg();
        let warps = self.capped_warps(sg, 256);
        let pow2_warps = 1u32 << warps.ilog2();
        crate::spec::KernelParams::multi(sg, pow2_warps)
    }

    /// Parameters of a 64-invocation multi-subgroup `params.glsl` kernel at `self.native_sg()`
    /// (`attn_kv.comp`, `mamba2.comp`, `msa_attention.comp`).
    fn wg64_native_params(&self) -> crate::spec::KernelParams {
        let sg = self.native_sg();
        crate::spec::KernelParams::multi(sg, self.capped_warps(sg, 64))
    }

    /// Parameters of a 128-invocation multi-subgroup `params.glsl` kernel at `sg`
    /// (`mla.comp -DMLA_SG`). Falls back to `self.native_sg()` if `sg == 0` in synthetic tests.
    /// Does not clamp `warps` below `128 / sg` (`mla.comp` hardcodes a 128-lane stride); if the
    /// device cannot hold `128 / sg` subgroups, `check_workgroup_size` refuses the pipeline.
    fn wg128_params(&self, sg: u32) -> crate::spec::KernelParams {
        let sg = if sg > 0 { sg } else { self.native_sg() };
        crate::spec::KernelParams::multi(sg, (128 / sg).max(1))
    }

    /// Parameters of a 64-invocation multi-subgroup Q8-block `params.glsl` kernel (32-element Q8
    /// blocks): 32 lanes (2 warps) on wave32 devices, 64 lanes (1 warp, native `W64 = false`) on
    /// wave64 devices.
    fn wg64_q8_params(&self) -> crate::spec::KernelParams {
        let sg = self.native_sg().max(32);
        crate::spec::KernelParams::multi(sg, (64 / sg).max(1))
    }

    /// Parameters of a 256-invocation multi-subgroup Q8-block `params.glsl` kernel (32-element Q8
    /// blocks): targets 256 invocations at `self.native_sg().max(32)`, capped to device limits.
    fn wg256_q8_params(&self) -> crate::spec::KernelParams {
        let sg = self.native_sg().max(32);
        crate::spec::KernelParams::multi(sg, self.capped_warps(sg, 256))
    }

    /// Parameters of a 1024-invocation `-DWIDE` multi-subgroup `params.glsl` kernel at
    /// `self.native_sg()`. Callers gate on `self.be.admits(...)` and fall back to
    /// [`Self::wg256_params`] when the device's limits cannot hold 1024 invocations.
    fn wg1024_params(&self) -> crate::spec::KernelParams {
        let sg = self.native_sg();
        crate::spec::KernelParams::multi(sg, (1024 / sg).max(1))
    }

    /// Parameters of a single-subgroup Q8 store kernel (`store_q8`): 32 lanes (1 block/wg) on
    /// wave32 devices, 64 lanes (2 blocks/wg, native `W64 = false`) on wave64 devices.
    fn sg32_params(&self) -> crate::spec::KernelParams {
        crate::spec::KernelParams::single(self.native_sg().max(32), 1)
    }

    /// Parameters of `quant_q8.comp`: targets `QUANT_Q8_BLOCKS_PER_WG` 32-element blocks (256
    /// invocations) at `self.native_sg().max(32)`, capped to device workgroup limits.
    fn quant_q8_params(&self) -> crate::spec::KernelParams {
        let sg = self.native_sg().max(32);
        crate::spec::KernelParams::multi(
            sg,
            self.capped_warps(sg, 32 * QUANT_Q8_BLOCKS_PER_WG as u32),
        )
    }

    /// Parameters of a 16-warp fused-Q8 DeltaNet kernel (`deltanet_decode -DQ8`,
    /// `deltanet_seq -DQ8`), which requires 16 subgroups × 2 columns = 32 columns per Q8 block.
    /// Uses `self.native_sg()` when `sg * 16` fits device limits, else falls back to 32 (emulated
    /// on wave64).
    fn deltanet_q8_params(&self) -> crate::spec::KernelParams {
        let sg = self.native_sg();
        let limits = self.be.kernel_limits();
        let max_wg = limits.workgroup_invocations.min(limits.workgroup_size[0]);
        let fits_subgroups = limits.workgroup_subgroups == 0 || 16 <= limits.workgroup_subgroups;
        let sg = if sg * 16 <= max_wg && fits_subgroups {
            sg
        } else {
            32
        };
        crate::spec::KernelParams::multi(sg, 16)
    }

    /// Largest `top_k` the GPU stochastic sampler handles; above this the caller samples on the host.
    pub const SAMPLE_KMAX: usize = crate::kernels::SAMPLE_KMAX;
}
