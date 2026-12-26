//! The seam placement's residency arithmetic that the integration tests price a resident run with,
//! restated because the originals are private to `infr-llama`'s `seam` module.
//!
//! Shared by `cpu_backend/`, `mapped_release.rs` and `support/forced.rs` (through `#[path]`)
//! and by `seam`'s own tests (through `#[path]` from `src/`), which hold every item here that
//! restates an original equal to it, so the two cannot drift apart unnoticed.

/// `seam::ACT_RESERVE_PAD`: the factor `dense_act_reserve_at` scales its per-row sum by.
pub const ACT_RESERVE_PAD: (u64, u64) = (3, 2);

/// `seam::POST_KV_DEVICE_RESERVE`: what the runner holds back for the driver's own later
/// allocations beside the KV cache and the activations, once the weights are resident; a session
/// is refused when the device has less than the three left after the weights.
pub const POST_KV_DEVICE_RESERVE: u64 = 256 * 1024 * 1024;

/// The 2% default of `memory.weight_overhead_bp` (`infr_vulkan::GENERIC_WEIGHT_OVERHEAD_BP`, parts
/// per ten thousand) as a divisor: the pre-load allowance for BDA first-fit arena tails and Vulkan
/// driver memory overhead during weight/arena allocation. `seam`'s tests hold it equal to the
/// default; a device row that sets the parameter differently is not restated here.
pub const PRELOAD_WEIGHT_OVERHEAD_DIV: u64 = 50;

/// `seam::with_preload_weight_overhead`: `bytes` plus its 2% pre-load weight/driver allowance.
#[allow(
    dead_code,
    reason = "not every program that includes this file uses it"
)]
pub fn with_preload_weight_overhead(bytes: u64) -> u64 {
    bytes.saturating_add(bytes.div_ceil(PRELOAD_WEIGHT_OVERHEAD_DIV))
}

/// Stated load-overhead margin that [`resident_floor`] adds on top of its `model_bytes` for
/// arena block rounding, first-fit tails and driver memory during the weight load (the pre-load
/// fit in `SeamModel::preload_held` prices arena block rounding directly and adds a proportional
/// allowance via `memory.weight_overhead_bp`; this floor is a simpler lower bound for
/// test-skip gating).
pub const RESIDENT_LOAD_ALLOWANCE: u64 = 128 << 20;

/// A floor on the device memory a resident run of a model of `model_bytes` takes besides what
/// opening its backend takes, with no KV cache or activations at all: its weights (`model_bytes`:
/// `infr_llama::weight_footprint_for`'s total, or the file's bytes where those hold every
/// tensor's upload size, which they do not for a model the loader widens, such as BitNet `I2S`),
/// the upload `staging` the backend reports
/// (`WeightLoadCost::staging`, still live when the runner reads the room after the weights),
/// [`POST_KV_DEVICE_RESERVE`] and [`RESIDENT_LOAD_ALLOWANCE`]. Short of it no run of the model is
/// resident at any context: the automatic placement streams or pages the weights where it sees
/// the shortfall before the load, and the runner refuses the session after the weights load where
/// it does not, so a test that needs a resident run skips.
#[allow(
    dead_code,
    reason = "not every file that includes this one prices a resident run by its floor"
)]
pub fn resident_floor(model_bytes: u64, staging: u64) -> u64 {
    model_bytes + staging + POST_KV_DEVICE_RESERVE + RESIDENT_LOAD_ALLOWANCE
}

/// The model shape `seam::dense_act_reserve_at` reads, for a model without its DeltaNet mixer
/// (qwen35) or short convolution (lfm3) terms. `experts` is an MoE model's `(n_used, n_ff_exp)`.
pub struct PlainShape {
    pub vocab: usize,
    pub n_ff: usize,
    pub n_embd: usize,
    pub n_head: usize,
    pub head_dim: usize,
    pub head_dim_swa: usize,
    pub swa_window: usize,
    pub experts: Option<(usize, usize)>,
}

/// `seam::dense_act_reserve_at` for a [`PlainShape`]: the activation reserve the dense placement
/// prices a resident session at, for a `want_ctx`-token context prefilled in `ubatch`-row chunks,
/// on a backend that prices the score tile. On one that does not the placement's figure is no
/// larger at chunks of 256 rows and up, where this over-estimates or is equal; below that rung
/// (a head-128 model's short-turn split-K charge) the placement's figure can be larger, so this
/// can under-estimate there.
pub fn dense_act_reserve_at(s: &PlainShape, want_ctx: usize, ubatch: usize) -> u64 {
    let rows = ubatch.min(want_ctx).max(1).next_multiple_of(64) as u64;
    let hd_shapes = if s.swa_window > 0 && s.head_dim_swa != s.head_dim {
        s.head_dim + s.head_dim_swa
    } else {
        s.head_dim
    };
    let attn_pv = 32 * s.n_head * hd_shapes;
    let max_head_dim = s.head_dim.max(s.head_dim_swa);
    let attn_s = if s.swa_window == 0 && max_head_dim == 128 {
        0
    } else {
        let kv_span = if max_head_dim == 128 {
            want_ctx.min(s.swa_window + ubatch)
        } else {
            want_ctx
        };
        // One chunk's tile allocates at most one binding, a `u32` range
        // (`seam::NONFA_TILE_BIND_MAX_BYTES`).
        (4 * s.n_head * kv_span.next_multiple_of(256)).min((u64::from(u32::MAX) / rows) as usize)
    };
    // The expert scratch, per (row, expert) pair: gate+up and the activated intermediate in f32,
    // the down-projection's f32 result, and the int8 activation-quant pools on both sides.
    let moe = s.experts.map_or(0, |(n_used, n_ff_exp)| {
        n_used * (3 * n_ff_exp * 4 + s.n_embd * 4 + n_ff_exp + s.n_embd)
    });
    let per_row = (12 * s.n_ff + 96 * s.n_embd + attn_pv + attn_s + moe) as u64;
    // The session's decode logits row, an f32 per vocabulary entry (`seam::logits_row_bytes`),
    // and the padded GEMM destination, `rows` rows of `n_embd` f32.
    rows * per_row * ACT_RESERVE_PAD.0 / ACT_RESERVE_PAD.1
        + s.vocab as u64 * 4
        + rows * s.n_embd as u64 * 4
}
