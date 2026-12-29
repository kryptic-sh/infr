//! The mixture-of-experts router, FFN and shared-expert add.

mod bias;
mod down;
mod ffn;
mod gate_up;
mod logs;
mod route;

use super::*;
use crate::moe;
use crate::repack::PackedTile;

#[cfg_attr(feature = "profile", infr_prof::instrument)]
/// Whether this CPU takes the fused Q4_K expert path whose packs fill the repack cache
/// (`kernels.cpu.repack_mib`): the VNNI GEMM, which needs the AVX-512 VNNI tier (under the
/// `kernels.cpu.max_tier` ceiling the backends built so far set). A model with a fused Q4_K
/// gate_up bank can then hold up to that budget in packs on top of its weights, which the seam
/// prices when it sizes a host weight arena.
pub fn q4k_expert_repack_available() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        simd::vnni::<true>()
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl CpuBackend {
    /// Note a staged `Op::MoeFfn` GEMM task's [`moe::expert_gemm_range`] result: the route it
    /// ran cache blocked on, or [`moe::ExpertRoute::Fixed`] where it did not.
    #[inline]
    fn note_expert_task(&self, route: moe::ExpertRoute) {
        if route == moe::ExpertRoute::Fixed {
            return;
        }
        self.moe_blocked_tasks
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        #[cfg(test)]
        {
            *self
                .moe_blocked_routes
                .lock()
                .unwrap()
                .entry(route)
                .or_default() += 1;
        }
    }
}

/// One row's routing.
struct RouteRow {
    /// Selected experts, best selection score first: the order their outputs accumulate in. On a
    /// HASH-routed layer these are the supplied ids in their table order instead (nothing sorts
    /// them).
    idx: Vec<usize>,
    /// Final per-expert weight (renormalized top-k prob × `scale`), aligned to `idx`.
    w: Vec<f32>,
}

/// The rest of what [`route::select_experts`] selects and weighs by: the `Op::MoeFfn` fields of
/// one name.
struct Selection {
    n_expert: usize,
    n_used: usize,
    gating: infr_core::graph::MoeGating,
    n_expert_groups: u32,
    n_expert_groups_used: u32,
    norm_w: bool,
    scale: f32,
}

/// The (row, expert) pairs of one `Op::MoeFfn`, grouped contiguously by expert.
struct ExpertPairs {
    /// (expert, first pair, pair count)
    buckets: Vec<(usize, usize, usize)>,
    pair_row: Vec<usize>,
    pair_bucket: Vec<u32>,
    pair_local: Vec<u32>,
    pair_w: Vec<f32>,
    /// `slot_pair[r][rank]` = flat pair index.
    slot_pair: Vec<Vec<usize>>,
}

/// The activations of a stage's pairs: of `q8`, `q832` and `raw`, those its stage's banks take are
/// filled.
struct PairActs {
    q8: Vec<Q8>,
    q832: Vec<Q8x32>,
    raw: Vec<f32>,
    /// An emulated reference's min-term corrections of the `raw` rows.
    corr: Option<Vec<f32>>,
}

impl PairActs {
    /// One bucket's activations, `width` inputs a row.
    fn bucket(
        &self,
        kind: ActsKind,
        p0: usize,
        count: usize,
        width: usize,
        reference: bool,
    ) -> ExpertActs<'_> {
        match kind {
            ActsKind::Super => ExpertActs::Super(&self.q8[p0..p0 + count]),
            ActsKind::Blk32 => ExpertActs::Blk32(&self.q832[p0..p0 + count]),
            ActsKind::Raw => ExpertActs::Raw {
                x: &self.raw[p0 * width..(p0 + count) * width],
                min_corr: emulation::corr_rows(&self.corr, width, p0, count),
                reference,
            },
        }
    }

    /// The bytes of one token's activation in a stage's `kind`, which size its token blocks. The
    /// f32 activations' sizing is never used: `Raw` is not blocked.
    fn token_bytes(&self, kind: ActsKind, in_f: usize) -> usize {
        match kind {
            ActsKind::Super => self.q8.first().map_or(0, Q8::bytes),
            ActsKind::Blk32 => self.q832.first().map_or(0, Q8x32::bytes),
            ActsKind::Raw => 4 * in_f,
        }
    }
}

/// What the stages of one `Op::MoeFfn` share.
struct FfnStage<'a> {
    pairs: &'a ExpertPairs,
    /// Each bucket's token count.
    counts: &'a [usize],
    emu: Option<EmuForward<'a>>,
    op_idx: usize,
    ne: usize,
    nffx: usize,
    gdt: DType,
    udt: DType,
    ddt: DType,
    fused_gate_up: bool,
    ungated: bool,
    int8_ok: bool,
    moe_blocking: bool,
    largest_first: bool,
    tile: PackedTile,
}

impl CpuBackend {
    // Shared-expert combine: `moe` (routed-MoE output) plus either `sigmoid(gate[r]) * shexp`
    // (qwen35moe) or plain `shexp` (llama4), row-broadcast — see the
    // `Op::MoeSharedExpertAdd` doc. When fused with a following residual `Add`, the epilogue
    // adds the residual in the absorbed Add's operand order via `add_ordered`. Rows
    // independent — spin-pool over rows, mirrors `Op::MulVec` in `exec/arithmetic.rs`.
    pub(super) fn op_moe_shared_expert_add(&self, cx: ExecCtx<'_>, op: &Op) -> Result<()> {
        let ExecCtx {
            vals,
            rc,
            fusion,
            op_idx,
            ..
        } = cx;
        let Op::MoeSharedExpertAdd {
            moe,
            shexp,
            gate,
            dst,
            rows,
            n,
        } = *op
        else {
            unreachable!("`exec_op` sends only `Op::MoeSharedExpertAdd` here")
        };
        let (rows, n) = (rows as usize, n as usize);
        let mv = &vals[moe.0 as usize];
        let sv = &vals[shexp.0 as usize];
        let gv = gate.map(|g| &vals[g.0 as usize]); // [rows] raw pre-sigmoid logits
        let fused = fusion.and_then(|f| f.shared_expert_add.get(&op_idx).copied());
        let rv = fused.map(|fa| &vals[fa.residual.0 as usize]);
        let mut out = rc.zeroed(rows * n);
        self.pool().for_chunks_mut(&mut out, n, 1, &|r, orow| {
            let g = gv.map(|gv| math::sigmoid(gv[r]));
            for (c, o) in orow.iter_mut().enumerate() {
                let inner = match g {
                    Some(g) => mv[r * n + c] + g * sv[r * n + c],
                    None => mv[r * n + c] + sv[r * n + c],
                };
                *o = match (fused, rv) {
                    (Some(fa), Some(rv)) => {
                        super::fusion::add_ordered(inner, rv[r * n + c], fa.dst_is_a)
                    }
                    _ => inner,
                };
            }
        });
        let out_dst = fused.map_or(dst, |fa| fa.dst);
        rc.set(vals, out_dst.0 as usize, out);
        Ok(())
    }
}

#[cfg(test)]
#[path = "moe_tests.rs"]
mod tests;
