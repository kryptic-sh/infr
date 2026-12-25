//! The mixture-of-experts paging session.

use super::*;

mod fills;
mod layer_stream;
mod registry;
mod setup;
mod staging;
mod stats;

pub use layer_stream::{LayerRoles, RoleBank, RoleSlot, WholeLayerBank, WholeLayerLayout};
pub use registry::WeightAliases;
pub(super) use registry::{Registrations, commit_promotion};

// ─── MoE expert-bank paging session: wiring into the execution path ─────────────────
//
// [`GpuPager`] in `pager.rs` is the block-agnostic host<->VRAM cache; this module and
// `pager/fill.rs` are the MoE-specific glue: one [`GpuPager`] POOL per (expert role, per-expert
// byte size) pair, a table mapping a bound weight BUFFER's identity to where its layer's expert
// bytes live (the mmap'd GGUF or the pool's host tier), and the one persistent staging ring every
// pool's uploads share.
//
// Why (role, slot_bytes) pools and not one pager per role: the arena/LUT design requires every
// block sharing an arena to have the SAME byte size (fixed slot offsets + a word-base LUT), and
// the GEMV/GEMM kernels additionally assume the layer's dtype when decoding a slot's bytes. Two
// shapes break a naive per-role pager:
//   - MIXED-dtype roles: unsloth-dynamic (UD) quants bump a SUBSET of layers' banks to a wider
//     format for quality (gemma-4-MoE: down = Q5_1 on 29 layers + Q8_0 on 1; DiffusionGemma:
//     down = Q5_0/Q8_0 16/14; Qwen3.6-UD: down mixes Q4_K/Q6_K). Slot sizes differ per dtype, so
//     one arena can't hold both — but a pool PER byte-size can: each layer registers into the
//     pool matching its own per-expert byte size, and a dispatch only ever reads ids of ONE
//     layer (whose dtype it knows statically from the graph), so blocks of different dtypes that
//     happen to share a byte size may even share a pool safely.
//   - FUSED gate_up banks (gemma-4 MoE / DiffusionGemma `ffn_gate_up_exps`): a fused expert is
//     just a BIGGER uniform block ([ne, 2*n_ff_exp] instead of [ne, n_ff_exp]) — it pages under
//     `Role::Gate` with its own slot size, and the model simply has no `Role::Up` pool.
// Every pool shares the same GLOBAL block-id space (`layer_index * n_expert + local_id`), so the
// paged kernels' `lut[layer_base + expert]` hop is unchanged — a pool's LUT just holds
// NOT_RESIDENT for the layers that live in other pools (they are never asked for).
//
// Design note (see the task doc): `Op::MoeFfn` carries NO `paged` flag. A paged layer's graph is
// byte-for-byte the same shape as a resident one (same tensor roles, same op) — only the ACTUAL
// buffer bound at `gate_exps`/`up_exps`/`down_exps` differs (a tiny placeholder vs the full
// upload). Threading a per-layer paging flag through `generate_dense_backend` (~20 parameters, 16
// call sites shared by CPU/Vulkan/Metal) to recompute at every graph-build call is a much bigger,
// riskier diff than keying off the buffer ACTUALLY bound at execute time — which the adapter
// already has in hand via `Bindings`. So the placement decision lives entirely on this side: the
// seam registers each paged layer's source bytes once at weight-load time, keyed by the stable
// identity of the (tiny, otherwise-unread) placeholder buffer it bound in place of a real upload;
// `execute_static` looks up that identity when it meets a `MoeFfn` op, and only diverts to the
// segmented paged path on a hit. CPU and Metal never call any of this — zero changes there.

/// One paged expert role. A FUSED gate_up bank registers under `Gate` (see the module-section doc
/// above); a fused model simply has no `Up` sources. Roles with mixed per-expert byte sizes
/// across layers span several pools — the (role, slot_bytes) pair, not the role alone, names a
/// pool.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Role {
    Gate,
    Up,
    Down,
}

impl Role {
    pub(super) fn name(self) -> &'static str {
        match self {
            Self::Gate => "gate",
            Self::Up => "up",
            Self::Down => "down",
        }
    }
}

/// Which tier one paged layer's per-role expert bank is read from.
///
/// Either way, "expert `e` is the `e`-th equal-size contiguous slice" holds for every GGUF MoE bank
/// in this codebase (`Op::MoeFfn`'s doc), so `stride_bytes` locates any expert with no
/// quant-format-specific math — the two arms differ only in whether that slice is reached through
/// the mapping or read from the file.
#[derive(Clone)]
pub enum ExpertBytes {
    /// One zero-copy view of the whole per-layer bank; expert `e` is the `e`-th equal-size slice.
    Mmap(Arc<dyn AsRef<[u8]> + Send + Sync>),
    /// The pool's host DRAM tier ([`MoePoolSpec::host`]), which holds ONE BLOCK PER EXPERT under
    /// the same global id the arena uses (`layer_base + local_id`). The bank is never viewed whole
    /// on this path — an expert is read from the model file on its own, which is what lets a model
    /// far larger than host RAM route through a bounded arena.
    Host,
}

/// Where one paged layer's per-role expert bank lives ([`ExpertBytes`]), plus the byte stride of
/// ONE expert within it. The mmap arm keeps the bank alive via `Arc` — see `infr_gguf::TensorBytes`,
/// which that trait object mirrors without infr-vulkan taking a dependency on infr-gguf.
#[derive(Clone)]
pub struct ExpertSource {
    pub bytes: ExpertBytes,
    pub stride_bytes: usize,
    /// This layer's offset into the role's shared LUT/arena block-id space
    /// (`layer_index * n_expert`) — turns a per-layer LOCAL expert id (what the router/top-k
    /// produces, `0..n_expert`) into a GLOBAL `BlockId` unique across every paged layer of this
    /// role, so one `Pager`/LUT can hold experts from many layers at once.
    pub layer_base: u32,
}

/// One arena pool: every block in it shares `slot_bytes` (see the section doc above for why the
/// pool key is `(role, slot_bytes)`, not the role alone).
pub(super) struct Pool {
    role: Role,
    pub(super) slot_bytes: usize,
    pub(super) pager: GpuPager,
    /// This pool's tier BELOW VRAM, holding one block per expert (see [`ExpertBytes::Host`]), or
    /// `None` to read every miss from the mmap.
    pub(super) host: Option<Arc<HostPager>>,
}

/// One model's whole paged-MoE session: the `(role, slot_bytes)` arena pools + the shared
/// persistent staging ring their uploads reuse (the bandwidth probe's headline finding — see
/// `pager.rs`'s module doc and `tests/bandwidth_probe.rs`). Lives on the `VulkanBackend` HANDLE
/// (NOT `VulkanShared` — the session's buffers hold `Arc<VulkanShared>` clones, and parking it on
/// the shared state made an Arc cycle that leaked the device's whole VRAM footprint until process
/// exit; see the `moe_pager` field doc in lib.rs) for as long as the backend that loaded the
/// paged model lives (`VulkanBackend::init_moe_pager`); `None` for every non-paged model — zero
/// cost, zero behavior change on the common (fits-in-VRAM) path.
pub struct MoePagerSession {
    pub(super) pools: Vec<Pool>,
    /// Which placeholder tensors are paged, and each pool's expert count (see [`Registrations`]).
    regs: Registrations,
    /// Pinned staging RING for the recorded-upload path ([`GpuPager::touch_staged`]): two
    /// fence-rotated halves of [`Self::ring_half_bytes`] each, so the CPU stages the next
    /// segment's misses while the GPU executes the previous one (see
    /// the ring rotation in the adapter's `execute_paged_moe`). Sized by
    /// [`MoePagerLayout::ring_bytes`].
    pub(super) ring: Box<dyn Buffer>,
    pub(super) ring_half_bytes: usize,
    /// The ring's 64-bit `VkDeviceAddress`: a whole-layer A/B prefill reads a ring half directly
    /// through it (see [`Self::stage_whole_layer`]).
    pub(super) ring_addr: u64,
    /// Whether the ring landed in device-local host-visible memory (ReBAR/UMA). That is what
    /// enables whole-layer A/B prefill streaming; a host-RAM ring keeps the per-expert ring/LUT
    /// path.
    pub(super) ring_device_local: bool,
    /// Whole-layer A/B prefill layers staged through the ring (tests/diagnostics).
    layer_stream_layers: u64,
    /// Frozen per-(layer, role) LUT windows written to `tape` by [`Self::lut_window`]; stays `0`
    /// for a forward whose `touch_all` layers all took the non-LUT whole-layer A/B path.
    lut_windows: u64,
    /// LUT tape: an append-only run of frozen per-(layer, role) LUT windows (`n_expert` u32 slot
    /// indices each, written by [`Self::lut_window`]). Dispatches read `tape[window + local_id]`
    /// instead of the live pool LUT, so host-side staging for LATER layers can keep mutating the
    /// mirror while EARLIER layers' recorded-but-in-flight dispatches still read a consistent
    /// view — the in-flight-LUT rule that a single mutable device LUT cannot satisfy once
    /// several layers record into one submission. The cursor is the adapter's (reset only after
    /// a full drain).
    tape: Box<dyn Buffer>,
    tape_words: usize,
    pub(super) print_stats: bool,
    /// Whether a `paging.trace` write failure was already reported (see [`flush_traces`]).
    pub(super) trace_failure_reported: bool,
    /// Filling experts no token routed to ([`Self::request_fills`]).
    pub(super) fills: Fills,
}

/// One pool's spec in [`MoePagerLayout`]: slot counts are INDEPENDENT per pool. Each pool's arena
/// is a `bufferDeviceAddress` buffer (`48ad9c1`) addressed by 64-bit pointer — no per-arena
/// `maxStorageBufferRange` ceiling — but per-pool sizing
/// still matters because of unequal per-expert sizes (Scout: gate/up 13.8 MB, down 18 MB): a
/// shared slot count is dragged down to fit the LARGEST pool's per-slot bytes within the VRAM
/// budget and strands budget the smaller pools could have used as real hit rate (Scout: uniform
/// 238 slots everywhere left ~6 GB of a 19 GB budget unused; per-pool sizing gives gate/up 312
/// each). Each pool has its own LRU/LUT and `stage_role` resolves pools independently, so unequal
/// counts are correctness-neutral — a pool with fewer slots just misses more often. Computed by
/// the caller (budget-driven count, then per-pool split — see `seam::moe_fit::moe_pool_slots`).
pub struct MoePoolSpec {
    pub role: Role,
    pub slot_bytes: usize,
    pub n_slots: usize,
    /// This pool's host DRAM tier, or `None` to keep every miss on the mmap (the fast path).
    /// Registered with one block per (layer, expert) under the same global id the arena uses, so
    /// the two tiers need no mapping between them — see [`ExpertBytes::Host`].
    pub host: Option<Arc<HostPager>>,
}

/// Fixed layout for [`MoePagerSession::new`] — sizes every arena/LUT UP FRONT, before any tensor
/// is registered. This split (layout now, registration per tensor later) matters for sequencing:
/// the session must exist and answer `is_paged`/`Backend::moe_paged` truthy BEFORE the seam's
/// weight-load closure runs (so a paged tensor's placeholder buffer is recognized the very first
/// time the adapter executes a graph, not just after the whole model is loaded) — see
/// `infr-llama`'s `generate_dense_vulkan_session` for the call order this enables.
pub struct MoePagerLayout {
    /// Total distinct experts nameable per pool's LUT = `n_paged_layers * n_expert` — the GLOBAL
    /// id space every pool shares (a pool only ever resolves ids of the layers registered into
    /// it; other layers' entries stay `NOT_RESIDENT`).
    pub n_blocks: usize,
    pub pools: Vec<MoePoolSpec>,
    /// Total bytes for the pinned upload ring (two fence-rotated halves — see
    /// [`MoePagerSession`]'s `ring` field). `0` picks the default
    /// ([`ring_bytes`]); either way each half is floored at the largest pool slot so one
    /// miss always fits. The seam's budget math subtracts this before splitting arena shares.
    pub ring_bytes: usize,
}

/// `VulkanBackend::moe_pager`'s field type — a `Mutex` since `stage_role` mutates the LRU/arena and
/// the adapter calls it from `execute_static` (`&VulkanBackend`, not `&mut`).
pub type MoePagerCell = Mutex<Option<MoePagerSession>>;
