//! MoE expert-bank GEMM dispatch: activation-representation selection (`ActsKind` /
//! `expert_acts_kind`) and the per-o-range GEMM (`expert_gemm_range`) that fans out to the
//! quant-specific batch kernels.
use crate::dequant_row::dequant_dot_rows;
use crate::f32_row;
use crate::kernels::{
    vec_dot_q32_batch8, vec_dot_q4k_batch, vec_dot_q4k_batch8, vec_dot_q5_0_32_batch,
    vec_dot_q5k_batch, vec_dot_q6k_batch, vec_dot_q8_0_32_batch, vec_dot_q8_0_batch, Dots, HiBatch,
};
use crate::pool::SpinPool;
use crate::prefill::{Kernel, Shape, Tiling};
use crate::quant::{quantize_q8, quantize_q8_32};
use crate::quant::{Q8x32, Q8};
#[cfg(target_arch = "x86_64")]
use crate::repack::{
    pack_and_gemm_groups, packed_min_tokens, q4k_gemm_group_out, q4k_pack_and_gemm_group,
    q6k_pack_and_gemm_group, GemmOut,
};
use crate::repack::{packed_group_bytes, PackedTile, Q4kPack};
use infr_core::decode_spec::block_layout;
use infr_core::graph::MoeGating;
use infr_core::math;
use infr_core::tensor::DType;

/// Activation batch for [`expert_gemm_range`] — the representation the weight dtype dictates
/// (see [`expert_acts_kind`]). The staged `Op::MoeFfn` pipeline builds these ONCE per stage
/// (each distinct hidden row quantized a single time, then cloned per routed pair) and every
/// o-range task borrows a bucket's slice.
pub(crate) enum ExpertActs<'a> {
    /// 256-super-block int8 (`quantize_q8`): Q4K/Q6K/Q8_0/Q5K weights with `in_f % 256 == 0`.
    Super(&'a [Q8]),
    /// 32-block int8 (`quantize_q8_32`): Q8_0/Q5_0 weights at misaligned `in_f % 32 == 0`
    /// (e.g. DiffusionGemma's down `in_f = 704`).
    Blk32(&'a [Q8x32]),
    /// Row-major f32 `[count, in_f]`: f16/bf16/f32 weights, the dequant fallback, and every bank
    /// in reference mode (`int8_ok == false`). `min_corr`: an emulated reference's correction of
    /// each row's min term (`emulation::LinearEmu::min_corrections`), added to every output.
    Raw {
        x: &'a [f32],
        min_corr: Option<&'a [f32]>,
    },
}

#[derive(Clone, Copy, PartialEq)]
pub(crate) enum ActsKind {
    Super,
    Blk32,
    Raw,
}

/// Which activation representation an expert bank of this `(dtype, in_f)` uses — the SAME
/// dispatch order the old `expert_matvec_batch` fast paths had, so every (weights, activations)
/// pairing lands on the identical kernel.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn expert_acts_kind(dt: DType, in_f: usize, int8_ok: bool) -> ActsKind {
    if int8_ok
        && matches!(dt, DType::Q4K | DType::Q6K | DType::Q8_0 | DType::Q5K)
        && in_f.is_multiple_of(256)
    {
        ActsKind::Super
    } else if int8_ok
        && matches!(dt, DType::Q8_0 | DType::Q5_0)
        && in_f.is_multiple_of(block_layout(dt).0)
    {
        ActsKind::Blk32
    } else {
        ActsKind::Raw
    }
}

/// The router's logits for every row of `rxs` (`[rows, ne]`), row-major `[rows, n_expert]`: ONE
/// batched matvec over every row (the router is tiny, `[n_expert, ne]`), on the pool. Serial it
/// was 12-20ms/layer at 512 rows (134M MAC), long enough that spinning pool workers SMT-throttled
/// it, which is where qwen3moe's phase-3 prefill regression hid (per-op MoeFfn time had IMPROVED).
/// `Op::MoeFfn` and `Op::MoeRoute` both route on these, so the two cannot select differently.
/// `tile` is the packed GEMM's token tile for the router weight, where it takes that route.
#[allow(clippy::too_many_arguments)]
pub(crate) fn router_logits<const CAP: bool>(
    pool: &SpinPool,
    rbytes: &[u8],
    rdt: DType,
    ne: usize,
    n_expert: usize,
    rxs: &[f32],
    rmin_corr: Option<&[f32]>,
    rows: usize,
    int8_ok: bool,
    tile: PackedTile,
) -> Vec<f32> {
    let r_kind = expert_acts_kind(rdt, ne, int8_ok);
    let rq8: Vec<Q8> = if r_kind == ActsKind::Super {
        pool.collect(rows, &|r| quantize_q8(&rxs[r * ne..r * ne + ne]))
    } else {
        Vec::new()
    };
    let rq832: Vec<Q8x32> = if r_kind == ActsKind::Blk32 {
        pool.collect(rows, &|r| quantize_q8_32(&rxs[r * ne..r * ne + ne]))
    } else {
        Vec::new()
    };
    assert!(
        rmin_corr.is_none() || r_kind == ActsKind::Raw,
        "a min-term correction for int8 router activations"
    );
    let racts = match r_kind {
        ActsKind::Super => ExpertActs::Super(&rq8),
        ActsKind::Blk32 => ExpertActs::Blk32(&rq832),
        ActsKind::Raw => ExpertActs::Raw {
            x: rxs,
            min_corr: rmin_corr,
        },
    };
    let mut lt = vec![0f32; n_expert * rows]; // o-major
    pool.for_chunks_mut(&mut lt, 8 * rows, 1, &|c, dst| {
        let o0 = c * 8;
        let o1 = (o0 + 8).min(n_expert);
        expert_gemm_range::<CAP>(
            rbytes,
            rdt,
            ne,
            n_expert,
            &racts,
            None,
            ExpertBlocking::NONE,
            tile,
            o0,
            o1,
            dst,
        );
    });
    let mut logits = vec![0f32; rows * n_expert];
    pool.for_chunks_mut(&mut logits, n_expert, 4, &|r, lrow| {
        for (o, dst) in lrow.iter_mut().enumerate() {
            *dst = lt[o * rows + r];
        }
    });
    logits
}

/// One row's router probabilities: softmax over all experts (qwen3moe/…) or a per-expert
/// sigmoid (llama4). Both are monotone in the logit, so the top-`n_used` selection is identical
/// either way (llama4 selects by raw logits — same set).
pub(crate) fn router_probs(logits: &[f32], gating: MoeGating) -> Vec<f32> {
    match gating {
        MoeGating::Softmax => {
            let maxl = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let mut p = logits.to_vec();
            math::exp_sub_slice(&mut p, maxl);
            let psum: f32 = p.iter().sum();
            for v in p.iter_mut() {
                *v /= psum;
            }
            p
        }
        MoeGating::Sigmoid => {
            let mut p = logits.to_vec();
            math::sigmoid_slice(&mut p);
            p
        }
        MoeGating::SqrtSoftplus => {
            // sqrt(softplus(x)) = sqrt(ln(1 + exp(x))). Monotone like sigmoid;
            // top-k-by-logit picks the same set.
            logits
                .iter()
                .map(|&v| {
                    let sp = if v > 20.0 {
                        v
                    } else {
                        math::ln(1.0_f32 + math::exp(v))
                    };
                    sp.sqrt()
                })
                .collect()
        }
    }
}

/// The score each expert of one row is ranked by: its probability, plus the router bias, with
/// every expert of a group that lost set to negative infinity.
pub(crate) fn selection_scores(
    probs: &[f32],
    bias: Option<&[f32]>,
    n_expert_groups: u32,
    n_expert_groups_used: u32,
) -> Vec<f32> {
    let n_expert = probs.len();
    // DeepSeek V2+: router bias for SELECTION only — add to a copy used for
    // top-k selection; original probs still used for per-expert weights.
    let mut sel_probs: Vec<f32> = if let Some(epb_w) = bias {
        probs
            .iter()
            .enumerate()
            .map(|(e, &p)| p + epb_w[e])
            .collect()
    } else {
        probs.to_vec()
    };
    // DeepSeek V3+: group-limited routing — per-group top-2, top groups,
    // mask the rest to -inf (matching llama.cpp `build_moe_ffn`).
    let ng = n_expert_groups as usize;
    if ng > 1 && n_expert_groups_used > 0 && n_expert > 0 && n_expert.is_multiple_of(ng) {
        let n_exp_per_group = n_expert / ng;
        let ng_used = n_expert_groups_used as usize;
        // Compute per-group score: sum of top-2 within each group.
        let mut gscores = vec![f32::NEG_INFINITY; ng];
        for g in 0..ng {
            let base = g * n_exp_per_group;
            let mut best = [f32::NEG_INFINITY; 2];
            for &s in &sel_probs[base..base + n_exp_per_group] {
                if s > best[0] {
                    best[1] = best[0];
                    best[0] = s;
                } else if s > best[1] {
                    best[1] = s;
                }
            }
            gscores[g] = best[0] + best[1];
        }
        // Top ng_used groups by score.
        let mut gidx: Vec<usize> = (0..ng).collect();
        // `total_cmp`: a NaN score must not panic the backend. Without
        // a NaN it orders as `partial_cmp` did except -0.0 / +0.0; a NaN
        // score ranks first and the routing output is garbage.
        gidx.sort_by(|&a, &b| gscores[b].total_cmp(&gscores[a]));
        gidx.truncate(ng_used);
        // Mask non-chosen groups to -inf.
        let mut chosen = vec![false; ng];
        for &g in &gidx {
            chosen[g] = true;
        }
        for g in 0..ng {
            if !chosen[g] {
                for s in sel_probs[g * n_exp_per_group..(g + 1) * n_exp_per_group].iter_mut() {
                    *s = f32::NEG_INFINITY;
                }
            }
        }
    }
    sel_probs
}

/// The `n_used` experts with the highest [`selection_scores`], best first; the lower id first on
/// an equal score (the sort is stable).
pub(crate) fn top_experts(scores: &[f32], n_used: usize) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..scores.len()).collect();
    idx.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]));
    idx.truncate(n_used);
    idx
}

/// How [`expert_gemm_range`] runs a bank's 256-element (`Super`) or 32-element (`Blk32`) rows
/// at this tier, by how its kernel treats a weight unit, which decides whether the GEMM can hold
/// rows while blocks of the bucket's tokens pass over them (the dense prefill's blocking,
/// [`crate::prefill`]). [`expert_route`] picks it; the unblocked kernels make the same choices.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum ExpertRoute {
    /// The packed AVX-512 VNNI GEMM, each 8-row group packed per call (Q4_K and Q5_K, and Q6_K
    /// at its packed threshold): blocked like the dense packed GEMM.
    #[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
    Packed,
    /// The packed GEMM on a resident [`Q4kPack`] (a fused Q4_K gate/up bank): its groups are
    /// held as they are.
    #[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
    PackedCached,
    /// The decode-once per-row kernels of this format (`kernels::rows`): rows decoded once a
    /// task and held.
    #[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
    DecodeOnce(DType),
    /// A kernel that decodes again on every call (the AVX-512 Q4_K and VNNI 32-block 8-row tiles,
    /// the per-row Q5_K kernel, the 256-element Q8_0 kernel at AVX-512 and the 32-element one,
    /// the scalar tier, every other architecture) or the f32 dots
    /// (`Raw`): every token in one call, as before blocking.
    Fixed,
}

/// The [`ExpertRoute`] of a `dt` bank of `in_f` inputs on `kind` activations, for a bucket of
/// `count` tokens, with a resident pack (`has_pack`) or not: the same choices
/// [`expert_gemm_range`]'s kernels make for the bank's 8-row groups.
#[cfg_attr(not(target_arch = "x86_64"), allow(unused_variables))]
pub(crate) fn expert_route<const CAP: bool>(
    dt: DType,
    kind: ActsKind,
    in_f: usize,
    count: usize,
    has_pack: bool,
) -> ExpertRoute {
    #[cfg(target_arch = "x86_64")]
    {
        use crate::kernels::rows::{Q4kRows, Q5_0Rows, Q6kRows, Q8_0Rows};
        use crate::simd;
        let vnni = simd::vnni::<CAP>();
        match (kind, dt) {
            (ActsKind::Super, DType::Q4K) if vnni && has_pack => ExpertRoute::PackedCached,
            (ActsKind::Super, DType::Q4K | DType::Q5K) if vnni => ExpertRoute::Packed,
            (ActsKind::Super, DType::Q6K) if vnni && count >= packed_min_tokens(dt) => {
                ExpertRoute::Packed
            }
            (ActsKind::Super, DType::Q4K)
                if !simd::avx512::<CAP>() && Q4kRows::<CAP>::new(in_f).is_some() =>
            {
                ExpertRoute::DecodeOnce(dt)
            }
            (ActsKind::Super, DType::Q6K) if Q6kRows::<CAP>::new(in_f).is_some() => {
                ExpertRoute::DecodeOnce(dt)
            }
            (ActsKind::Super, DType::Q8_0)
                if crate::q8_0_decodes_once::<CAP>() && Q8_0Rows::<CAP>::new(in_f).is_some() =>
            {
                ExpertRoute::DecodeOnce(dt)
            }
            (ActsKind::Blk32, DType::Q5_0) if !vnni && Q5_0Rows::<CAP>::new(in_f).is_some() => {
                ExpertRoute::DecodeOnce(dt)
            }
            _ => ExpertRoute::Fixed,
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    ExpertRoute::Fixed
}

/// How one [`expert_gemm_range`] call blocks its bucket's tokens: a task holds `held_rows` of
/// its weight rows (a whole number of 8-row groups on the packed routes) and runs them over the
/// tokens `tokens` at a time, every held row over one block before the next. A bucket of at most
/// `tokens` tokens runs as before blocking. The dense prefill's span level is not applied: a
/// bucket holds at most one chunk's tokens.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ExpertBlocking {
    /// Tokens a task runs over its held rows at a time.
    pub(crate) tokens: usize,
    /// Weight rows a task holds while the token blocks pass.
    pub(crate) held_rows: usize,
}

impl ExpertBlocking {
    /// No blocking: every token in one call.
    pub(crate) const NONE: Self = ExpertBlocking {
        tokens: usize::MAX,
        held_rows: usize::MAX,
    };
}

/// The bytes one row of a decode-once `dt` bank of `in_f` inputs holds decoded.
#[cfg(target_arch = "x86_64")]
fn decoded_row_bytes<const CAP: bool>(dt: DType, in_f: usize) -> usize {
    use crate::kernels::rows::{Q4kRows, Q5_0Rows, Q6kRows, Q8_0Rows, RowDots};
    let bytes = match dt {
        DType::Q4K => Q4kRows::<CAP>::new(in_f).map(|k| k.dec_bytes()),
        DType::Q6K => Q6kRows::<CAP>::new(in_f).map(|k| k.dec_bytes()),
        DType::Q8_0 => Q8_0Rows::<CAP>::new(in_f).map(|k| k.dec_bytes()),
        DType::Q5_0 => Q5_0Rows::<CAP>::new(in_f).map(|k| k.dec_bytes()),
        _ => None,
    };
    bytes.unwrap_or_else(|| panic!("{dt:?} has no decode-once kernel at this tier"))
}

/// The [`ExpertBlocking`] of each bucket of one staged `Op::MoeFfn` GEMM stage: buckets of
/// `counts` tokens of `token_bytes` each over a `dt` bank of `in_f` inputs on `kind` activations,
/// `has_pack(b)` whether bucket `b` has a resident pack. Each route that holds rows is sized once
/// for the stage by `tiling`, as the dense prefill's route of the same kind is, for one task's
/// rows ([`GEMM_TASK_ROWS`]; [`Tiling::blocks_for_task`]) and the stage's largest bucket on that
/// route. A bucket no larger than its token block then runs unblocked, as it would sized alone
/// (a block is capped to the tokens there are). The packed routes' token blocks are whole
/// numbers of `tile`, the packed GEMM's token tile for the bank. A [`ExpertRoute::Fixed`] bucket
/// gets [`ExpertBlocking::NONE`], and so does every bucket unless `on`
/// (`kernels.cpu.moe_blocking`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn stage_blocking<const CAP: bool>(
    tiling: &Tiling,
    dt: DType,
    kind: ActsKind,
    in_f: usize,
    token_bytes: usize,
    counts: &[usize],
    has_pack: &dyn Fn(usize) -> bool,
    on: bool,
    tile: PackedTile,
) -> Vec<ExpertBlocking> {
    let n = counts.len();
    if !on {
        return vec![ExpertBlocking::NONE; n];
    }
    let routes: Vec<ExpertRoute> = (0..n)
        .map(|b| expert_route::<CAP>(dt, kind, in_f, counts[b], has_pack(b)))
        .collect();
    // The largest bucket on the routes `on` picks.
    let most = |on: &dyn Fn(ExpertRoute) -> bool| -> usize {
        (0..n)
            .filter(|&b| on(routes[b]))
            .map(|b| counts[b])
            .max()
            .unwrap_or(0)
    };
    let packed = |r: ExpertRoute| matches!(r, ExpertRoute::Packed | ExpertRoute::PackedCached);
    let packed_blk = match most(&packed) {
        0 => ExpertBlocking::NONE,
        m => {
            let s = Shape {
                units: GEMM_TASK_ROWS / 8,
                unit_rows: 8,
                unit_bytes: packed_group_bytes(dt, in_f / 256),
                token_bytes,
                tile: tile.tokens(),
                kernel: Kernel::Packed,
                m,
            };
            let bl = tiling.blocks_for_task("MoE packed GEMM", dt, s);
            ExpertBlocking {
                tokens: bl.tokens,
                held_rows: 8 * bl.units,
            }
        }
    };
    let decoded = |r: ExpertRoute| matches!(r, ExpertRoute::DecodeOnce(_));
    let decoded_blk = match most(&decoded) {
        0 => ExpertBlocking::NONE,
        #[cfg(target_arch = "x86_64")]
        m => {
            let dec = decoded_row_bytes::<CAP>(dt, in_f);
            let s = Shape::decode_once(GEMM_TASK_ROWS, dec, token_bytes, m);
            let bl = tiling.blocks_for_task("MoE decode-once", dt, s);
            ExpertBlocking {
                tokens: bl.tokens,
                held_rows: bl.units,
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        _ => unreachable!("no decode-once route off x86-64"),
    };
    routes
        .into_iter()
        .map(|r| {
            if packed(r) {
                packed_blk
            } else if decoded(r) {
                decoded_blk
            } else {
                ExpertBlocking::NONE
            }
        })
        .collect()
}

/// Run a decode-once kernel (`k`, `None` where the format has none at this tier) over rows
/// `o0..o1` of a bank (`row(o)` its raw row `o`) for the tokens of `acts`, in `blk`'s blocking,
/// into the o-major `out_t`: each run of `blk.held_rows` rows decoded once and held while the
/// token blocks pass (`prefill::decoded_rows_run`). Returns false, writing nothing, without `k`.
#[cfg(target_arch = "x86_64")]
fn decode_once_rows<'w, K: crate::kernels::rows::RowDots>(
    k: Option<K>,
    row: &dyn Fn(usize) -> &'w [u8],
    acts: &[K::Act],
    blk: ExpertBlocking,
    o0: usize,
    o1: usize,
    out_t: &mut [f32],
) -> bool {
    let Some(k) = k else { return false };
    let count = acts.len();
    let held = blk.held_rows.max(1);
    let mut decs = Vec::new();
    for (i, run) in out_t[..(o1 - o0) * count]
        .chunks_mut(held * count)
        .enumerate()
    {
        let blocks = crate::prefill::ranges(0..count, blk.tokens);
        crate::prefill::decoded_rows_run(&k, row, o0 + i * held, acts, blocks, run, &mut decs);
    }
    true
}

/// The dense part of [`expert_gemm_range`]'s `Super` arm for rows `o0..o1`, blocked by `blk`,
/// where `route` holds rows (see [`ExpertRoute`]); returns false, writing nothing, where it does
/// not. The packed routes run each run of `blk.held_rows` rows' 8-row groups over the token
/// blocks, `tile` tokens a pass (the groups anchored at absolute multiples of eight, as
/// unblocked), and the rows past the last full group on the per-row kernel (`dot_col`) as
/// unblocked; the decode-once route runs every row through [`decode_once_rows`].
#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
fn super_blocked<const CAP: bool>(
    route: ExpertRoute,
    wbytes: &[u8],
    dt: DType,
    in_f: usize,
    out_f: usize,
    q8s: &[Q8],
    q4k_pack: Option<&Q4kPack>,
    blk: ExpertBlocking,
    tile: PackedTile,
    o0: usize,
    o1: usize,
    out_t: &mut [f32],
    dot_col: &dyn Fn(usize, &mut [f32]),
) -> bool {
    use crate::kernels::rows::{Q4kRows, Q6kRows, Q8_0Rows};
    let bpr = wbytes.len() / out_f;
    let count = q8s.len();
    let row = |o: usize| &wbytes[o * bpr..o * bpr + bpr];
    match route {
        ExpertRoute::Packed | ExpertRoute::PackedCached => {
            let tiled_end = o1.min(out_f / 8 * 8).max(o0);
            let groups = (tiled_end - o0) / 8;
            let held = (blk.held_rows / 8).max(1);
            let gout = GemmOut::o_major(&mut out_t[..8 * groups * count], count);
            let rows = |g: usize| -> [&[u8]; 8] { std::array::from_fn(|i| row(o0 + 8 * g + i)) };
            for g0 in (0..groups).step_by(held) {
                let run = g0..(g0 + held).min(groups);
                let blocks = crate::prefill::ranges(0..count, blk.tokens);
                match (route, q4k_pack) {
                    (ExpertRoute::PackedCached, Some(pack)) => {
                        for t in blocks {
                            for g in run.clone() {
                                let pg = &pack.groups[o0 / 8 + g];
                                let out = gout.tokens_from(t.start);
                                // SAFETY: both packed routes are picked only at the AVX-512 VNNI
                                // tier (`expert_route`); `gout` is this call's own block, of
                                // which group `g` writes its rows `8g..8g + 8`.
                                unsafe {
                                    q4k_gemm_group_out(
                                        pg,
                                        pack.nb,
                                        &q8s[t.clone()],
                                        out,
                                        8 * g,
                                        tile,
                                    )
                                };
                            }
                        }
                    }
                    // SAFETY: as above, for the groups of `run`.
                    _ => unsafe {
                        pack_and_gemm_groups(dt, &rows, run, in_f / 256, q8s, blocks, gout, tile)
                    },
                }
            }
            for o in tiled_end..o1 {
                dot_col(o, &mut out_t[(o - o0) * count..(o - o0 + 1) * count]);
            }
            true
        }
        ExpertRoute::DecodeOnce(DType::Q4K) => {
            decode_once_rows(Q4kRows::<CAP>::new(in_f), &row, q8s, blk, o0, o1, out_t)
        }
        ExpertRoute::DecodeOnce(DType::Q6K) => {
            decode_once_rows(Q6kRows::<CAP>::new(in_f), &row, q8s, blk, o0, o1, out_t)
        }
        ExpertRoute::DecodeOnce(DType::Q8_0) => {
            decode_once_rows(Q8_0Rows::<CAP>::new(in_f), &row, q8s, blk, o0, o1, out_t)
        }
        _ => false,
    }
}

/// Output rows one task of a staged `Op::MoeFfn` GEMM computes ([`gemm_tasks`]): a multiple of
/// eight, so every task starts on an 8-row tile.
pub(crate) const GEMM_TASK_ROWS: usize = 64;

/// The flat task list of one staged `Op::MoeFfn` GEMM stage over buckets of `counts` tokens:
/// each bucket's `out_f` output rows cut into 8-aligned chunks of [`GEMM_TASK_ROWS`], as
/// `(bucket, o0, o1)`, each bucket's chunks in row order. Dynamic claiming spreads a hot
/// expert's chunks over every idle thread.
///
/// The buckets come in expert order, or with `largest_first` (`kernels.cpu.moe_largest_first`)
/// by token count, largest first (a stable sort, so equal buckets keep their order): a task's
/// time grows with its bucket's tokens and the pool claims tasks in list order, so a hot
/// expert's chunks start early instead of running last (longest processing time first). Every
/// output is written by exactly one task, so the order changes no value.
pub(crate) fn gemm_tasks(
    counts: &[usize],
    out_f: usize,
    largest_first: bool,
) -> Vec<(u32, u32, u32)> {
    let mut order: Vec<usize> = (0..counts.len()).collect();
    if largest_first {
        order.sort_by_key(|&b| std::cmp::Reverse(counts[b]));
    }
    let mut t = Vec::with_capacity(counts.len() * out_f.div_ceil(GEMM_TASK_ROWS));
    for b in order {
        for o0 in (0..out_f).step_by(GEMM_TASK_ROWS) {
            t.push((b as u32, o0 as u32, (o0 + GEMM_TASK_ROWS).min(out_f) as u32));
        }
    }
    t
}

thread_local! {
    /// Each pool thread's buffer for one GEMM task's o-major block — see [`with_block_scratch`].
    static BLOCK_SCRATCH: std::cell::RefCell<Vec<f32>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Run `f` on this thread's scratch buffer resized to `n` floats, whose contents are
/// unspecified (`f` must write what it reads): a task that computes a block only to scatter it
/// elsewhere needs no allocation of its own. Debug builds fill it with NaN first, so a read of
/// an element `f` never wrote shows up in the results.
pub(crate) fn with_block_scratch<R>(n: usize, f: impl FnOnce(&mut [f32]) -> R) -> R {
    BLOCK_SCRATCH.with_borrow_mut(|v| {
        v.resize(n, 0.0);
        if cfg!(debug_assertions) {
            v.fill(f32::NAN);
        }
        f(&mut v[..n])
    })
}

/// Compute output rows `[o0, o1)` of ONE expert bank into `out_t` — an o-major slice of exactly
/// `(o1-o0) * count` floats (`out_t[(o - o0) * count + r]`). `o0` MUST be 8-aligned: the
/// Q4_K / 32-block 8-row tiles are anchored at `o = 0`, so 8-aligned chunking reproduces the
/// exact tile boundaries (and therefore bit-identical per-element results) of a whole-bank call,
/// no matter how a task list splits the range. The kernels and their dispatch mirror the old
/// `expert_matvec_batch` fast paths 1/2 + fallback one-for-one.
///
/// A bucket of more than `blk.tokens` tokens on a route that can hold rows ([`ExpertRoute`]) runs
/// in `blk`'s blocking, and the call returns that route; otherwise every token goes through each
/// kernel call at once, and it returns [`ExpertRoute::Fixed`]. Each value is still one kernel
/// call's, whose per-token result does not depend on which tokens share the call, so the
/// blocking changes no bits. The packed routes run `tile` tokens a pass over a group, which
/// changes no bits either.
#[allow(clippy::too_many_arguments)]
#[cfg_attr(not(target_arch = "x86_64"), allow(unused_variables))]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn expert_gemm_range<const CAP: bool>(
    wbytes: &[u8],
    dt: DType,
    in_f: usize,
    out_f: usize,
    acts: &ExpertActs,
    q4k_pack: Option<&Q4kPack>,
    blk: ExpertBlocking,
    tile: PackedTile,
    o0: usize,
    o1: usize,
    out_t: &mut [f32],
) -> ExpertRoute {
    debug_assert!(o0.is_multiple_of(8) && o0 <= o1 && o1 <= out_f);
    let bpr = wbytes.len() / out_f;
    let count = if o1 > o0 { out_t.len() / (o1 - o0) } else { 0 };
    let kind = match acts {
        ExpertActs::Super(_) => ActsKind::Super,
        ExpertActs::Blk32(_) => ActsKind::Blk32,
        ExpertActs::Raw { .. } => ActsKind::Raw,
    };
    let route = expert_route::<CAP>(dt, kind, in_f, count, q4k_pack.is_some());
    // Only a bucket past one token block is blocked.
    let held = if count > blk.tokens {
        route
    } else {
        ExpertRoute::Fixed
    };
    match acts {
        ExpertActs::Super(q8s) => {
            let dot_col = |o: usize, col: &mut [f32]| {
                let row = &wbytes[o * bpr..o * bpr + bpr];
                match dt {
                    DType::Q4K => vec_dot_q4k_batch::<CAP>(row, q8s, in_f, col),
                    DType::Q6K => vec_dot_q6k_batch::<CAP>(row, q8s, in_f, col),
                    DType::Q8_0 => vec_dot_q8_0_batch::<CAP>(row, q8s, in_f, col),
                    DType::Q5K => vec_dot_q5k_batch::<CAP>(row, q8s, in_f, col),
                    _ => unreachable!("Super acts imply a 256-super-block quant dtype"),
                }
            };
            #[cfg(target_arch = "x86_64")]
            let blocked = super_blocked::<CAP>(
                held, wbytes, dt, in_f, out_f, q8s, q4k_pack, blk, tile, o0, o1, out_t, &dot_col,
            );
            #[cfg(not(target_arch = "x86_64"))]
            let blocked = false;
            // 8-row tiles: Q4_K always (the cached ilv pack when the caller has one, else the
            // per-call pack or `vec_dot_q4k_batch8`), Q5_K and Q6_K on the packed VNNI GEMM
            // (`route`). Q8_0 runs per-row.
            let packed = matches!(route, ExpertRoute::Packed | ExpertRoute::PackedCached);
            let tiled_end = if dt == DType::Q4K || packed {
                out_f / 8 * 8
            } else {
                0
            };
            // A blocked call has written every row already.
            let mut o = if blocked { o1 } else { o0 };
            while o + 8 <= o1.min(tiled_end) {
                let cols = &mut out_t[(o - o0) * count..(o - o0 + 8) * count];
                let rows: [&[u8]; 8] =
                    std::array::from_fn(|i| &wbytes[(o + i) * bpr..(o + i) * bpr + bpr]);
                #[cfg(target_arch = "x86_64")]
                if packed {
                    let gout = GemmOut::o_major(cols, count);
                    // SAFETY: the packed routes are picked only at the AVX-512 VNNI tier
                    // (`expert_route`); `cols` is this tile's own block.
                    unsafe {
                        match (dt, q4k_pack) {
                            (DType::Q4K, Some(pack)) => {
                                q4k_gemm_group_out(&pack.groups[o / 8], pack.nb, q8s, gout, 0, tile)
                            }
                            (DType::Q6K, _) => {
                                q6k_pack_and_gemm_group(rows, in_f / 256, q8s, gout, 0, tile)
                            }
                            _ => q4k_pack_and_gemm_group(dt, rows, in_f / 256, q8s, gout, 0, tile),
                        }
                    }
                    o += 8;
                    continue;
                }
                let mut it = cols.chunks_mut(count);
                let outs: [&mut [f32]; 8] = std::array::from_fn(|_| it.next().unwrap());
                vec_dot_q4k_batch8::<CAP>(rows, q8s, in_f, outs);
                o += 8;
            }
            while o < o1 {
                dot_col(o, &mut out_t[(o - o0) * count..(o - o0 + 1) * count]);
                o += 1;
            }
            // The sparse activation parts, as every `Q8` route adds them (`vec_dot_hi`'s bits).
            if let Some(hb) = HiBatch::new(dt, in_f, q8s) {
                hb.add_o_major(wbytes, bpr, o0, o1 - o0, out_t, count);
            }
            if blocked {
                held
            } else {
                ExpertRoute::Fixed
            }
        }
        ExpertActs::Blk32(q8s) => {
            let q5 = dt == DType::Q5_0;
            let dot_col = |o: usize, col: &mut [f32]| {
                let row = &wbytes[o * bpr..o * bpr + bpr];
                match dt {
                    DType::Q8_0 => vec_dot_q8_0_32_batch::<CAP>(row, q8s, in_f, col),
                    DType::Q5_0 => vec_dot_q5_0_32_batch::<CAP>(row, q8s, in_f, col),
                    _ => unreachable!("Blk32 acts imply Q8_0/Q5_0"),
                }
            };
            #[cfg(target_arch = "x86_64")]
            let blocked = held == ExpertRoute::DecodeOnce(DType::Q5_0)
                && decode_once_rows(
                    crate::kernels::rows::Q5_0Rows::<CAP>::new(in_f),
                    &|o: usize| &wbytes[o * bpr..o * bpr + bpr],
                    q8s,
                    blk,
                    o0,
                    o1,
                    out_t,
                );
            #[cfg(not(target_arch = "x86_64"))]
            let blocked = false;
            // Both Q8_0 and Q5_0 ride the interleaved 8-row tile (old fast path 2). A blocked
            // call has written every row already.
            let tiled_end = out_f / 8 * 8;
            let mut o = if blocked { o1 } else { o0 };
            while o + 8 <= o1.min(tiled_end) {
                let cols = &mut out_t[(o - o0) * count..(o - o0 + 8) * count];
                let rows: [&[u8]; 8] =
                    std::array::from_fn(|i| &wbytes[(o + i) * bpr..(o + i) * bpr + bpr]);
                let mut it = cols.chunks_mut(count);
                let outs: [&mut [f32]; 8] = std::array::from_fn(|_| it.next().unwrap());
                vec_dot_q32_batch8::<CAP>(rows, q8s, in_f, outs, q5);
                o += 8;
            }
            while o < o1 {
                dot_col(o, &mut out_t[(o - o0) * count..(o - o0 + 1) * count]);
                o += 1;
            }
            if blocked {
                held
            } else {
                ExpertRoute::Fixed
            }
        }
        ExpertActs::Raw { x: xin, min_corr } => {
            let dots = Dots::resolve::<CAP>();
            // f32 dots against raw activation rows: identical math to the old fallback (the
            // weight row is dequantized ONCE, reused across all rows), o-major placement. The
            // quant arm is `dequant_dot_rows`: the same bits without materializing the row.
            let mut accs = Vec::new();
            for o in o0..o1 {
                let row = &wbytes[o * bpr..o * bpr + bpr];
                let col = &mut out_t[(o - o0) * count..(o - o0 + 1) * count];
                match dt {
                    DType::F32 => {
                        // Four rows per `dot_n`: the same per-row result as `dot`, with the
                        // rows' FMA chains overlapped (an f32 router is a whole-batch GEMM).
                        let w32 = f32_row(row);
                        let x_row = |r: usize| &xin[r * in_f..r * in_f + in_f];
                        let (quads, tail) = col.as_chunks_mut::<4>();
                        for (q, dst) in quads.iter_mut().enumerate() {
                            let xs: [&[f32]; 4] = std::array::from_fn(|k| x_row(4 * q + k));
                            *dst = dots.dot_n(&w32, xs);
                        }
                        let done = count / 4 * 4;
                        for (k, dst) in tail.iter_mut().enumerate() {
                            *dst = dots.dot(&w32, x_row(done + k));
                        }
                    }
                    DType::F16 => {
                        for (r, dst) in col.iter_mut().enumerate() {
                            *dst = dots.dot_f16(row, &xin[r * in_f..r * in_f + in_f]);
                        }
                    }
                    DType::Bf16 => {
                        for (r, dst) in col.iter_mut().enumerate() {
                            *dst = dots.dot_bf16(row, &xin[r * in_f..r * in_f + in_f]);
                        }
                    }
                    _ => dequant_dot_rows(dots, row, dt, xin, in_f, col, &mut accs),
                }
                if let Some(c) = min_corr {
                    crate::emulation::add_min_term(dt, row, in_f, c, col);
                }
            }
            ExpertRoute::Fixed
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::{vec_dot_hi, vec_dot_q4k, vec_dot_q5k, vec_dot_q6k};
    use crate::quant::quantize_q8;
    use crate::repack::{packed_min_tokens, MAX_TILE_TOKENS};
    use crate::test_util::det_quant_rows;

    /// Each task list covers every output row of every bucket exactly once, in 8-aligned chunks
    /// of at most [`GEMM_TASK_ROWS`] rows, each bucket's chunks in row order; the buckets in
    /// expert order, or largest first with equal ones in expert order.
    #[test]
    fn gemm_tasks_cover_every_row_once_in_either_order() {
        let counts = [3usize, 50, 1, 50, 0, 7];
        let out_f = 150usize;
        for (largest_first, want) in [
            (false, vec![0, 1, 2, 3, 4, 5]),
            (true, vec![1, 3, 5, 0, 2, 4]),
        ] {
            let tasks = gemm_tasks(&counts, out_f, largest_first);
            let mut seen = vec![vec![0u8; out_f]; counts.len()];
            for &(b, o0, o1) in &tasks {
                let (b, o0, o1) = (b as usize, o0 as usize, o1 as usize);
                assert!(o0.is_multiple_of(8) && o0 < o1 && o1 - o0 <= GEMM_TASK_ROWS);
                for s in &mut seen[b][o0..o1] {
                    *s += 1;
                }
            }
            assert!(seen.iter().flatten().all(|&n| n == 1), "{seen:?}");
            let mut runs: Vec<usize> = tasks.iter().map(|&(b, ..)| b as usize).collect();
            runs.dedup();
            assert_eq!(runs, want, "largest_first={largest_first}");
            for w in tasks.windows(2) {
                if w[0].0 == w[1].0 {
                    assert_eq!(w[0].2, w[1].1, "a bucket's chunks run in row order");
                }
            }
        }
    }

    /// An expert bank's GEMM gives the same bits under every token blocking, every count of held
    /// rows and every packed token tile as unblocked at the narrowest tile
    /// ([`ExpertBlocking::NONE`], whose bits the tests below hold to the single-token kernels),
    /// at every x86-64 tier the host has, on every route that holds rows:
    /// the packed GEMM (Q4_K, Q5_K, and Q6_K at its threshold) and the cached Q4_K pack at AVX-512
    /// VNNI, and the decode-once kernels (Q6_K from AVX2, Q4_K and Q8_0 below AVX-512, Q5_0 below
    /// VNNI). The blockings take one token at a time, sizes that do not divide the bucket, and the
    /// whole bucket; the held rows one group, two, and more than the o-range has. The o-range
    /// starts past the first 8-row group and ends in a partial one, and the activations carry
    /// sparse parts. `expert_route` must pick the route a table of the rules written here gives,
    /// and each call must report blocking on that route exactly where its bucket is past one
    /// token block.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn expert_gemm_range_is_bit_identical_under_every_blocking() {
        use crate::quant::quantize_q8_32;
        use crate::simd::with_tier;
        use crate::test_util::{spiky_row, synth_weights};
        use infr_core::simd::SimdTier;
        let out_f = 44usize;
        let (o0, o1) = (8usize, out_f);
        let plain = |r: usize, in_f: usize| -> Vec<f32> {
            (0..in_f)
                .map(|i| (((i * 29 + r * 13) % 97) as f32 - 48.0) / 31.0)
                .collect()
        };
        let has_avx2 = is_x86_feature_detected!("avx2");
        let mut ran = 0usize;
        for tier in SimdTier::ALL.into_iter().filter(|t| t.supported()) {
            let (avx2, avx512, vnni) = (
                tier >= SimdTier::Avx2,
                tier >= SimdTier::Avx512,
                tier >= SimdTier::Avx512Vnni,
            );
            for (dt, kind, in_f, pack) in [
                (DType::Q4K, ActsKind::Super, 768usize, false),
                (DType::Q4K, ActsKind::Super, 768, true),
                (DType::Q5K, ActsKind::Super, 768, false),
                (DType::Q6K, ActsKind::Super, 768, false),
                (DType::Q8_0, ActsKind::Super, 768, false),
                (DType::Q5_0, ActsKind::Blk32, 288, false),
                (DType::Q8_0, ActsKind::Blk32, 288, false),
            ] {
                if pack && !has_avx2 {
                    continue;
                }
                let w = synth_weights(dt, out_f, in_f, 0x5d, &[(1.0, 1.0), (-0.5, 2.0)]);
                // SAFETY: AVX2 checked above.
                let q4k_pack = pack.then(|| unsafe { crate::repack::q4k_pack(&w, in_f, out_f) });
                for count in [2usize, 19] {
                    let (q8s, q832): (Vec<Q8>, Vec<Q8x32>) = match kind {
                        ActsKind::Super => (
                            (0..count)
                                .map(|r| quantize_q8(&spiky_row(r, in_f)))
                                .collect(),
                            Vec::new(),
                        ),
                        _ => (
                            Vec::new(),
                            (0..count)
                                .map(|r| quantize_q8_32(&plain(r, in_f)))
                                .collect(),
                        ),
                    };
                    let acts = match kind {
                        ActsKind::Super => ExpertActs::Super(&q8s),
                        _ => ExpertActs::Blk32(&q832),
                    };
                    // The route, from the rules: the packed GEMM at VNNI (Q6_K from its threshold,
                    // Q4_K on its pack where it has one), the decode-once kernels of Q6_K from
                    // AVX2, Q4_K and Q8_0 below AVX-512, and Q5_0 below VNNI.
                    let want_route = match (kind, dt) {
                        (ActsKind::Super, DType::Q4K) if vnni && pack => ExpertRoute::PackedCached,
                        (ActsKind::Super, DType::Q4K | DType::Q5K) if vnni => ExpertRoute::Packed,
                        (ActsKind::Super, DType::Q6K)
                            if vnni && count >= crate::repack::Q6K_PACKED_MIN_TOKENS =>
                        {
                            ExpertRoute::Packed
                        }
                        (ActsKind::Super, DType::Q4K | DType::Q8_0) if avx2 && !avx512 => {
                            ExpertRoute::DecodeOnce(dt)
                        }
                        (ActsKind::Super, DType::Q6K) if avx2 => ExpertRoute::DecodeOnce(dt),
                        (ActsKind::Blk32, DType::Q5_0) if avx2 && !vnni => {
                            ExpertRoute::DecodeOnce(dt)
                        }
                        _ => ExpertRoute::Fixed,
                    };
                    let (route, _) = with_tier(tier, || {
                        expert_route::<true>(dt, kind, in_f, count, q4k_pack.is_some())
                    });
                    let at = format!("{dt:?} pack={pack} {tier:?} count={count}");
                    assert_eq!(route, want_route, "{at}: route");
                    let gemm = |blk: ExpertBlocking, tile: PackedTile| {
                        let mut out_t = vec![f32::NAN; (o1 - o0) * count];
                        let (blocked, _) = with_tier(tier, || {
                            expert_gemm_range::<true>(
                                &w,
                                dt,
                                in_f,
                                out_f,
                                &acts,
                                q4k_pack.as_ref(),
                                blk,
                                tile,
                                o0,
                                o1,
                                &mut out_t,
                            )
                        });
                        (out_t, blocked)
                    };
                    let (want, blocked) = gemm(ExpertBlocking::NONE, PackedTile::T4);
                    assert_eq!(blocked, ExpertRoute::Fixed, "{at}: unblocked");
                    let blockings = [1usize, 2, 3, 5, 7, count].into_iter().flat_map(|t| {
                        [8usize, 16, 64].map(|h| ExpertBlocking {
                            tokens: t,
                            held_rows: h,
                        })
                    });
                    for (blk, tile) in std::iter::once(ExpertBlocking::NONE)
                        .chain(blockings)
                        .flat_map(|b| PackedTile::ALL.map(|t| (b, t)))
                    {
                        let (tokens, held_rows) = (blk.tokens, blk.held_rows);
                        let (got, blocked) = gemm(blk, tile);
                        let at = format!("{at} tokens={tokens} held={held_rows} tile={tile}");
                        let want_blocked = if count > tokens {
                            want_route
                        } else {
                            ExpertRoute::Fixed
                        };
                        assert_eq!(blocked, want_blocked, "{at}: the route it ran blocked on");
                        ran += usize::from(blocked != ExpertRoute::Fixed);
                        for (i, (g, e)) in got.iter().zip(&want).enumerate() {
                            assert_eq!(
                                g.to_bits(),
                                e.to_bits(),
                                "{at}: row {} token {}: got {g}, unblocked {e}",
                                o0 + i / count,
                                i % count
                            );
                        }
                    }
                }
            }
        }
        assert!(ran > 0, "no call ran blocked");
    }

    /// An expert bank's GEMM on `Q8` activations (Q4_K, Q5_K, Q6_K, Q8_0) gives, on every
    /// element, the one-row dense kernel plus the sparse part dotted the way it was before the
    /// fast sparse dot (`vec_dot_hi_reference`), at bucket sizes 1, 2, 5 and 19 (both sides of
    /// the packed thresholds) and an o-range that starts past the first 8-row tile and ends in a
    /// partial one, on rows of every spike pattern (`test_util::spike_patterns`).
    #[test]
    fn expert_gemm_range_adds_the_reference_sparse_dot_bitwise() {
        use crate::kernels::{vec_dot_hi_reference, vec_dot_q8_any};
        use crate::test_util::{spiky_row, synth_weights};
        let (in_f, out_f) = (768usize, 28usize);
        let mut split = 0usize;
        for dt in [DType::Q4K, DType::Q5K, DType::Q6K, DType::Q8_0] {
            let w = synth_weights(dt, out_f, in_f, 0x3c, &[(1.0, 1.0), (-0.5, 2.0)]);
            let bpr = w.len() / out_f;
            for count in [1usize, 2, 5, 19] {
                let q8s: Vec<Q8> = (0..count)
                    .map(|r| quantize_q8(&spiky_row(r, in_f)))
                    .collect();
                let (o0, o1) = (8, out_f);
                let mut out_t = vec![f32::NAN; (o1 - o0) * count];
                expert_gemm_range::<false>(
                    &w,
                    dt,
                    in_f,
                    out_f,
                    &ExpertActs::Super(&q8s),
                    None,
                    ExpertBlocking::NONE,
                    PackedTile::T8,
                    o0,
                    o1,
                    &mut out_t,
                );
                for o in o0..o1 {
                    let row = &w[o * bpr..(o + 1) * bpr];
                    for (r, q8) in q8s.iter().enumerate() {
                        let dense = vec_dot_q8_any::<false>(dt, row, q8, in_f);
                        let want = if q8.hi.is_empty() {
                            dense
                        } else {
                            split += 1;
                            dense + vec_dot_hi_reference::<false>(dt, row, q8, in_f)
                        };
                        let got = out_t[(o - o0) * count + r];
                        assert_eq!(
                            got.to_bits(),
                            want.to_bits(),
                            "{dt:?} count={count} o={o} r={r}: got {got}, want {want}"
                        );
                    }
                }
            }
        }
        assert!(split > 0, "no row split");
    }

    /// An expert bank's K-quant GEMM gives the single-token kernel's bits for every bucket size
    /// and packed token tile, on both sides of each dtype's packed threshold
    /// (`packed_min_tokens`) — a bucket of one routed token is common — and for an o-range that
    /// starts past the first 8-row tile and ends in a partial one. Every third row splits
    /// (`Q8::hi`): its value is the dense kernel's plus `vec_dot_hi`.
    #[test]
    fn expert_gemm_range_matches_the_single_token_kernels_bitwise() {
        let (in_f, out_f) = (512usize, 28usize);
        let nb = in_f / 256;
        let mut split = 0usize;
        for (dt, blk, d_offs) in [
            (DType::Q4K, 144usize, &[0usize, 2][..]),
            (DType::Q5K, 176, &[0, 2]),
            (DType::Q6K, 210, &[208]),
        ] {
            let w = det_quant_rows(out_f, nb, blk, d_offs, 7 + blk as u64);
            let bpr = w.len() / out_f;
            let min = packed_min_tokens(dt);
            // Past one and two of the widest tiles; both counts leave a remainder at every width.
            let mut counts = vec![1, min, MAX_TILE_TOKENS + 3, 2 * MAX_TILE_TOKENS + 1];
            if min > 1 {
                counts.push(min - 1);
            }
            for (count, tile) in counts
                .into_iter()
                .flat_map(|c| PackedTile::ALL.map(|t| (c, t)))
            {
                let q8s: Vec<Q8> = (0..count)
                    .map(|r| {
                        // Every third row carries first-token spikes, so it splits.
                        let x: Vec<f32> = (0..in_f)
                            .map(|i| match (r % 3, i) {
                                (1, 5) => 900.0,
                                (1, 300) => -350.0,
                                _ => (((i + 31 * r) * 29 % 97) as f32 - 48.0) / 13.0,
                            })
                            .collect();
                        quantize_q8(&x)
                    })
                    .collect();
                let (o0, o1) = (8, out_f);
                let mut out_t = vec![f32::NAN; (o1 - o0) * count];
                expert_gemm_range::<false>(
                    &w,
                    dt,
                    in_f,
                    out_f,
                    &ExpertActs::Super(&q8s),
                    None,
                    ExpertBlocking::NONE,
                    tile,
                    o0,
                    o1,
                    &mut out_t,
                );
                for o in o0..o1 {
                    let row = &w[o * bpr..(o + 1) * bpr];
                    for (r, q8) in q8s.iter().enumerate() {
                        let dense = match dt {
                            DType::Q4K => vec_dot_q4k::<false>(row, q8, in_f),
                            DType::Q5K => vec_dot_q5k::<false>(row, q8, in_f),
                            _ => vec_dot_q6k::<false>(row, q8, in_f),
                        };
                        let want = if q8.hi.is_empty() {
                            dense
                        } else {
                            split += 1;
                            dense + vec_dot_hi(dt, row, q8, in_f)
                        };
                        let got = out_t[(o - o0) * count + r];
                        assert_eq!(
                            got.to_bits(),
                            want.to_bits(),
                            "{dt:?} count={count} tile={tile} o={o} r={r}: got {got}, want {want}"
                        );
                    }
                }
            }
        }
        assert!(split > 0, "no row split");
    }

    #[test]
    fn selection_scores_guards_degenerate_expert_group_counts() {
        // Empty probs or non-divisible n_expert_groups must not panic or divide by zero.
        assert!(selection_scores(&[], None, 4, 2).is_empty());
        let probs = [0.5f32, 0.3, 0.2];
        assert_eq!(selection_scores(&probs, None, 2, 1), probs);
        assert_eq!(selection_scores(&probs, None, 8, 2), probs);
    }
}
