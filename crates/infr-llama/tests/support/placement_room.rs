//! The seam placement's residency arithmetic that the integration tests price a resident run with,
//! restated because the originals are private to `infr-llama`'s `seam` module.
//!
//! Shared by `cpu_backend.rs` (through `#[path]`) and by `seam`'s own tests (through `#[path]`
//! from `src/`), which hold every item here equal to the original it restates, so the two cannot
//! drift apart unnoticed.

/// `seam::MOE_ACT_HEADROOM`: what the MoE placement holds back beside the dense weights and the KV
/// cache before it keeps the experts resident (`seam::moe_expert_budget`).
pub const MOE_ACT_HEADROOM: u64 = 2 * 1024 * 1024 * 1024;

/// `seam::ACT_RESERVE_PAD`: the factor `dense_act_reserve_at` scales its per-row sum by.
pub const ACT_RESERVE_PAD: (u64, u64) = (3, 2);

/// The model shape `seam::dense_act_reserve_at` reads, for a model with none of its
/// architecture-specific terms: no MoE expert scratch, no DeltaNet mixer (qwen35), no short
/// convolution (lfm3).
pub struct PlainShape {
    pub n_ff: usize,
    pub n_embd: usize,
    pub n_head: usize,
    pub head_dim: usize,
    pub head_dim_swa: usize,
    pub swa_window: usize,
}

/// `seam::dense_act_reserve_at` for a [`PlainShape`]: the activation reserve the dense placement
/// prices a resident session at, for a `want_ctx`-token context prefilled in `ubatch`-row chunks.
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
        2 * s.n_head * kv_span.next_multiple_of(256)
    };
    let per_row = (12 * s.n_ff + 96 * s.n_embd + attn_pv + attn_s) as u64;
    rows * per_row * ACT_RESERVE_PAD.0 / ACT_RESERVE_PAD.1
}
