//! The expert GEMM: the route a bank takes, its token blocking, its task list and the
//! per-o-range kernel dispatch.

use super::{ActsKind, ExpertActs};
use crate::dequant_row::dequant_dot_rows;
use crate::f32_row;
use crate::kernels::{
    Dots, HiBatch, HiBatch32, vec_dot_q4k_batch, vec_dot_q4k_batch8, vec_dot_q5_0_32_batch,
    vec_dot_q5k_batch, vec_dot_q6k_batch, vec_dot_q8_0_32_batch, vec_dot_q8_0_batch,
    vec_dot_q32_batch8,
};
use crate::prefill::{Kernel, Shape, Tiling};
#[cfg(target_arch = "x86_64")]
use crate::quant::Q8;
#[cfg(target_arch = "x86_64")]
use crate::repack::{
    GemmOut, pack_and_gemm_groups, packed_min_tokens, q4k_gemm_group_out, q4k_pack_and_gemm_group,
    q6k_pack_and_gemm_group,
};
use crate::repack::{PackedTile, Q4kPack, packed_group_bytes};
use infr_core::tensor::DType;

/// How [`expert_gemm_range`] runs a bank's 256-element (`Super`) or 32-element (`Blk32`) rows
/// at this tier, by how its kernel treats a weight unit, which decides whether the GEMM can hold
/// rows while blocks of the bucket's tokens pass over them (the dense prefill's blocking,
/// [`crate::prefill`]). [`expert_route`] picks it; the unblocked kernels make the same choices.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ExpertRoute {
    /// The packed AVX-512 VNNI GEMM, each 8-row group packed per call (Q4_K and Q5_K, and Q6_K
    /// at its packed threshold): blocked like the dense packed GEMM.
    #[cfg_attr(
        not(target_arch = "x86_64"),
        expect(dead_code, reason = "only x86-64 chooses a route other than `Fixed`")
    )]
    Packed,
    /// The packed GEMM on a resident [`Q4kPack`] (a fused Q4_K gate/up bank): its groups are
    /// held as they are.
    #[cfg_attr(
        not(target_arch = "x86_64"),
        expect(dead_code, reason = "only x86-64 chooses a route other than `Fixed`")
    )]
    PackedCached,
    /// The decode-once per-row kernels of this format (`kernels::rows`): rows decoded once a
    /// task and held.
    #[cfg_attr(
        not(target_arch = "x86_64"),
        expect(dead_code, reason = "only x86-64 chooses a route other than `Fixed`")
    )]
    DecodeOnce(DType),
    /// A kernel that decodes again on every call (the AVX-512 Q4_K and VNNI 32-block 8-row tiles,
    /// the per-row Q5_K kernel, the 256-element Q8_0 kernel at AVX-512 and the 32-element one,
    /// the scalar tier, every other architecture) or the f32 dots
    /// (`Raw`): every token in one call.
    Fixed,
}

/// The [`ExpertRoute`] of a `dt` bank of `in_f` inputs on `kind` activations, for a bucket of
/// `count` tokens, with a resident pack (`has_pack`) or not: the same choices
/// [`expert_gemm_range`]'s kernels make for the bank's 8-row groups.
#[cfg_attr(
    not(target_arch = "x86_64"),
    expect(
        unused_variables,
        reason = "off x86-64 the answer is `Fixed` whatever the arguments"
    )
)]
fn expert_route<const CAPPED: bool>(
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
        let vnni = simd::vnni::<CAPPED>();
        match (kind, dt) {
            (ActsKind::Super, DType::Q4K) if vnni && has_pack => ExpertRoute::PackedCached,
            (ActsKind::Super, DType::Q4K | DType::Q5K) if vnni => ExpertRoute::Packed,
            (ActsKind::Super, DType::Q6K) if vnni && count >= packed_min_tokens(dt) => {
                ExpertRoute::Packed
            }
            (ActsKind::Super, DType::Q4K)
                if !simd::avx512::<CAPPED>() && Q4kRows::<CAPPED>::new(in_f).is_some() =>
            {
                ExpertRoute::DecodeOnce(dt)
            }
            (ActsKind::Super, DType::Q6K) if Q6kRows::<CAPPED>::new(in_f).is_some() => {
                ExpertRoute::DecodeOnce(dt)
            }
            (ActsKind::Super, DType::Q8_0)
                if crate::q8_0_decodes_once::<CAPPED>()
                    && Q8_0Rows::<CAPPED>::new(in_f).is_some() =>
            {
                ExpertRoute::DecodeOnce(dt)
            }
            (ActsKind::Blk32, DType::Q5_0) if !vnni && Q5_0Rows::<CAPPED>::new(in_f).is_some() => {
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
/// `tokens` tokens runs unblocked, every token in one call. The dense prefill's span level is not
/// applied: a bucket holds at most one chunk's tokens.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExpertBlocking {
    /// Tokens a task runs over its held rows at a time.
    pub(crate) tokens: usize,
    /// Weight rows a task holds while the token blocks pass.
    pub(crate) held_rows: usize,
}

impl ExpertBlocking {
    /// No blocking: every token in one call.
    pub(crate) const NONE: Self = Self {
        tokens: usize::MAX,
        held_rows: usize::MAX,
    };
}

/// The bytes one row of a decode-once `dt` bank of `in_f` inputs holds decoded.
#[cfg(target_arch = "x86_64")]
fn decoded_row_bytes<const CAPPED: bool>(dt: DType, in_f: usize) -> usize {
    use crate::kernels::rows::{Q4kRows, Q5_0Rows, Q6kRows, Q8_0Rows, RowDots};
    let bytes = match dt {
        DType::Q4K => Q4kRows::<CAPPED>::new(in_f).map(|k| k.dec_bytes()),
        DType::Q6K => Q6kRows::<CAPPED>::new(in_f).map(|k| k.dec_bytes()),
        DType::Q8_0 => Q8_0Rows::<CAPPED>::new(in_f).map(|k| k.dec_bytes()),
        DType::Q5_0 => Q5_0Rows::<CAPPED>::new(in_f).map(|k| k.dec_bytes()),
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
#[expect(
    clippy::too_many_arguments,
    reason = "the cache sizes, the bank's dtype, activation kind, width and token bytes, each expert's token count and pack, the blocking switch and the token tile"
)]
pub fn stage_blocking<const CAPPED: bool>(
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
        .map(|b| expert_route::<CAPPED>(dt, kind, in_f, counts[b], has_pack(b)))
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
            let dec = decoded_row_bytes::<CAPPED>(dt, in_f);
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
#[expect(
    clippy::too_many_arguments,
    reason = "the route, the bank's bytes, dtype and shape, the activations, pack, blocking and tile, the output rows and buffer, and the tail rows' kernel"
)]
fn super_blocked<const CAPPED: bool>(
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
            assert!(
                crate::simd::vnni::<CAPPED>(),
                "super_blocked: a packed route needs AVX-512BW and AVX-512 VNNI, which this CPU or \
                 its tier ceiling lacks"
            );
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
                                // SAFETY: the `assert!` at the top of this arm checked AVX-512BW
                                // + VNNI; `gout` is this call's own block, of which group `g`
                                // writes its rows `8g..8g + 8`.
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
            decode_once_rows(Q4kRows::<CAPPED>::new(in_f), &row, q8s, blk, o0, o1, out_t)
        }
        ExpertRoute::DecodeOnce(DType::Q6K) => {
            decode_once_rows(Q6kRows::<CAPPED>::new(in_f), &row, q8s, blk, o0, o1, out_t)
        }
        ExpertRoute::DecodeOnce(DType::Q8_0) => {
            decode_once_rows(Q8_0Rows::<CAPPED>::new(in_f), &row, q8s, blk, o0, o1, out_t)
        }
        _ => false,
    }
}

/// Output rows one task of a staged `Op::MoeFfn` GEMM computes ([`gemm_tasks`]): a multiple of
/// eight, so every task starts on an 8-row tile.
const GEMM_TASK_ROWS: usize = 64;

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
pub fn gemm_tasks(counts: &[usize], out_f: usize, largest_first: bool) -> Vec<(u32, u32, u32)> {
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
pub fn with_block_scratch<R>(n: usize, f: impl FnOnce(&mut [f32]) -> R) -> R {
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
/// no matter how a task list splits the range.
///
/// A bucket of more than `blk.tokens` tokens on a route that can hold rows ([`ExpertRoute`]) runs
/// in `blk`'s blocking, and the call returns that route; otherwise every token goes through each
/// kernel call at once, and it returns [`ExpertRoute::Fixed`]. Each value is still one kernel
/// call's, whose per-token result does not depend on which tokens share the call, so the
/// blocking changes no bits. The packed routes run `tile` tokens a pass over a group, which
/// changes no bits either.
#[expect(
    clippy::too_many_arguments,
    reason = "the bank's bytes, dtype and shape, the activations, pack, blocking and tile, and the output rows and buffer"
)]
#[cfg_attr(
    not(target_arch = "x86_64"),
    expect(
        unused_variables,
        reason = "the packed and decode-once routes that read these are x86-64 only"
    )
)]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn expert_gemm_range<const CAPPED: bool>(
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
    let route = expert_route::<CAPPED>(dt, kind, in_f, count, q4k_pack.is_some());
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
                    DType::Q4K => vec_dot_q4k_batch::<CAPPED>(row, q8s, in_f, col),
                    DType::Q6K => vec_dot_q6k_batch::<CAPPED>(row, q8s, in_f, col),
                    DType::Q8_0 => vec_dot_q8_0_batch::<CAPPED>(row, q8s, in_f, col),
                    DType::Q5K => vec_dot_q5k_batch::<CAPPED>(row, q8s, in_f, col),
                    _ => unreachable!("Super acts imply a 256-super-block quant dtype"),
                }
            };
            #[cfg(target_arch = "x86_64")]
            let blocked = super_blocked::<CAPPED>(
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
                let outs: [&mut [f32]; 8] =
                    std::array::from_fn(|_| it.next().expect("one item per array slot"));
                vec_dot_q4k_batch8::<CAPPED>(rows, q8s, in_f, outs);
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
            if blocked { held } else { ExpertRoute::Fixed }
        }
        ExpertActs::Blk32(q8s) => {
            let q5 = dt == DType::Q5_0;
            let dot_col = |o: usize, col: &mut [f32]| {
                let row = &wbytes[o * bpr..o * bpr + bpr];
                match dt {
                    DType::Q8_0 => vec_dot_q8_0_32_batch::<CAPPED>(row, q8s, in_f, col),
                    DType::Q5_0 => vec_dot_q5_0_32_batch::<CAPPED>(row, q8s, in_f, col),
                    _ => unreachable!("Blk32 acts imply Q8_0/Q5_0"),
                }
            };
            #[cfg(target_arch = "x86_64")]
            let blocked = held == ExpertRoute::DecodeOnce(DType::Q5_0)
                && decode_once_rows(
                    crate::kernels::rows::Q5_0Rows::<CAPPED>::new(in_f),
                    &|o: usize| &wbytes[o * bpr..o * bpr + bpr],
                    q8s,
                    blk,
                    o0,
                    o1,
                    out_t,
                );
            #[cfg(not(target_arch = "x86_64"))]
            let blocked = false;
            // Both Q8_0 and Q5_0 ride the interleaved 8-row tile. A blocked call has written
            // every row already.
            let tiled_end = out_f / 8 * 8;
            let mut o = if blocked { o1 } else { o0 };
            while o + 8 <= o1.min(tiled_end) {
                let cols = &mut out_t[(o - o0) * count..(o - o0 + 8) * count];
                let rows: [&[u8]; 8] =
                    std::array::from_fn(|i| &wbytes[(o + i) * bpr..(o + i) * bpr + bpr]);
                let mut it = cols.chunks_mut(count);
                let outs: [&mut [f32]; 8] =
                    std::array::from_fn(|_| it.next().expect("one item per array slot"));
                vec_dot_q32_batch8::<CAPPED>(rows, q8s, in_f, outs, q5);
                o += 8;
            }
            while o < o1 {
                dot_col(o, &mut out_t[(o - o0) * count..(o - o0 + 1) * count]);
                o += 1;
            }
            // The sparse activation parts, as every `Q8x32` route adds them (`vec_dot_hi_32`'s
            // bits).
            if let Some(hb) = HiBatch32::new(dt, in_f, q8s) {
                hb.add_o_major(wbytes, bpr, o0, o1 - o0, out_t, count);
            }
            if blocked { held } else { ExpertRoute::Fixed }
        }
        ExpertActs::Raw {
            x: xin,
            min_corr,
            reference,
        } => {
            let dots = Dots::resolve_with::<CAPPED>(*reference);
            // f32 dots against raw activation rows, each weight row read ONCE for all of them,
            // o-major placement. The quant arm is `dequant_dot_rows`: the bits of dotting the
            // dequantized row, without materializing it.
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
#[path = "gemm_tests.rs"]
mod tests;
