//! The key/value rows `Op::Attention` reads: [`KvRows`], an f16 or f32 raw cache read in place or
//! the f32 rows materialized from any other cache's valid prefix, and of DeepSeek V4's compressed
//! segment only the rows some query row can give weight to.

use crate::kernels::Dots;
use crate::pool::SpinPool;
use crate::recycle::Recycler;
use infr_core::graph::{comp_visible, CompSegment};
use infr_core::DType;

/// Elements of the f16 KV prefix one pool task widens to f32 in `Op::Attention`: large enough
/// that a task outweighs its claim, small enough to spread a few-thousand-row prefix over
/// every thread.
const KV_WIDEN_CHUNK: usize = 1 << 14;

/// The first `need` elements of a KV cache at its `dt`, as f32.
pub(crate) fn kv_prefix_f32(
    pool: &SpinPool,
    rc: &mut Recycler,
    b: &[u8],
    dt: DType,
    need: usize,
) -> Vec<f32> {
    match dt {
        // The f16 cache (the default) widens across the pool with the hardware conversion rather
        // than serially per element on this thread. Widening is exact, so the values are the
        // same either way.
        DType::F16 => {
            use half::slice::{HalfBitsSliceExt, HalfFloatSliceExt};
            let src: &[half::f16] = bytemuck::cast_slice::<u8, u16>(b)[..need].reinterpret_cast();
            let mut dst = rc.for_overwrite(need);
            pool.for_chunks_mut(&mut dst, KV_WIDEN_CHUNK, 1, &|c, piece| {
                let s0 = c * KV_WIDEN_CHUNK;
                src[s0..s0 + piece.len()].convert_to_f32_slice(piece);
            });
            dst
        }
        DType::Q8_0 => crate::dequant_prefix_q8_0(b, need),
        // TurboQuant blocks store the WHT-rotated values; dequant + inverse WHT recovers the
        // original domain so the f32 SDPA runs unchanged.
        dt @ (DType::Turbo2 | DType::Turbo3 | DType::Turbo4) => {
            crate::turbo::dequant_prefix_orig(dt, b, need)
        }
        // bf16 + mainline low-bit quants: dequant the block-aligned prefix via the shared GGUF
        // dequant (only the valid rows, not the whole cache).
        DType::Bf16 | DType::Q4_0 | DType::Q4_1 | DType::Q5_0 | DType::Q5_1 | DType::Iq4Nl => {
            let pb = infr_gguf::nbytes(dt, need);
            infr_gguf::dequant::dequant_block(dt, &b[..pb]).expect("cpu backend: KV dequant")
        }
        _ => bytemuck::cast_slice::<u8, f32>(b)[..need].to_vec(),
    }
}

/// One side (K or V) of an attention's raw KV rows, read by the element offset of a row.
#[derive(Clone, Copy)]
pub(crate) enum KvRows<'a> {
    /// f32 rows: the materialized prefix, or an f32 cache borrowed as it is.
    F32(&'a [f32]),
    /// An f16 cache's little-endian bytes, widened inside the dot and the axpy so the prefix is
    /// never copied out to f32. Widening is exact, so the arithmetic is the f32 rows' bit for bit.
    F16(&'a [u8]),
}

impl<'a> KvRows<'a> {
    /// Whether a cache of `dt` can be read in place, with no conversion to f32.
    pub(crate) fn readable_in_place(dt: DType) -> bool {
        matches!(dt, DType::F16 | DType::F32)
    }

    /// The first `need` elements of the cache bytes `b`, read in place. `dt` must satisfy
    /// [`KvRows::readable_in_place`].
    pub(crate) fn in_place(b: &'a [u8], dt: DType, need: usize) -> Self {
        match dt {
            DType::F16 => Self::F16(&b[..need * 2]),
            DType::F32 => Self::F32(&bytemuck::cast_slice::<u8, f32>(b)[..need]),
            _ => unreachable!("KvRows::in_place: {dt:?} is not read in place"),
        }
    }

    /// The f32 rows, for the emulation path, which only ever runs on materialized rows.
    pub(crate) fn f32(self) -> &'a [f32] {
        match self {
            Self::F32(v) => v,
            Self::F16(_) => unreachable!("KvRows::f32: the emulation path materializes its rows"),
        }
    }
}

/// The buffers one `Op::Attention` task reuses across its query rows: every head's scores, the
/// heads' softmax denominators and their weights for one key.
#[derive(Default)]
pub(crate) struct AttnScratch {
    pub(crate) sc: Vec<f32>,
    pub(crate) denom: Vec<f32>,
    pub(crate) ps: Vec<f32>,
}

/// Where [`KvRows::score_heads`] writes the scores of the heads of one kv head: head `h`'s row of
/// `stride` scores starts at `sc[h * stride]`.
pub(crate) struct HeadScores<'a> {
    pub(crate) dots: Dots,
    /// The heads' `hd`-wide query rows, one after the other.
    pub(crate) q: &'a [f32],
    pub(crate) hd: usize,
    pub(crate) sc: &'a mut [f32],
    pub(crate) stride: usize,
}

impl HeadScores<'_> {
    /// The heads of `q` against the `K` rows at element offsets `rows`, into column `col` on.
    /// Heads go four at a time, so each row is read once per four.
    fn rows<const K: usize>(&mut self, kv: KvRows<'_>, rows: [usize; K], col: usize) {
        let heads = self.q.len() / self.hd;
        let mut h = 0;
        while h < heads {
            let m = (heads - h).min(4);
            match m {
                4 => self.batch::<4, K>(kv, rows, col, h),
                3 => self.batch::<3, K>(kv, rows, col, h),
                2 => self.batch::<2, K>(kv, rows, col, h),
                _ => self.batch::<1, K>(kv, rows, col, h),
            }
            h += m;
        }
    }

    /// The `M` heads from `h` on against the `K` rows.
    #[inline(always)]
    fn batch<const M: usize, const K: usize>(
        &mut self,
        kv: KvRows<'_>,
        rows: [usize; K],
        col: usize,
        h: usize,
    ) {
        let hd = self.hd;
        let qs: [&[f32]; M] = std::array::from_fn(|m| &self.q[(h + m) * hd..(h + m + 1) * hd]);
        let scores = match kv {
            KvRows::F32(v) => self.dots.dot_mn(qs, rows.map(|i| &v[i..i + hd])),
            KvRows::F16(b) => self
                .dots
                .dot_mn_f16(qs, rows.map(|i| &b[2 * i..2 * (i + hd)])),
        };
        for (m, row) in scores.iter().enumerate() {
            self.sc[(h + m) * self.stride + col..][..K].copy_from_slice(row);
        }
    }
}

impl KvRows<'_> {
    /// Every head's score against each of the `n` rows `at` yields (element offsets), the
    /// `i`-th row's into column `first + i` of the head's score row. Each score is
    /// bit-identical to [`Dots::dot`] of that pair. Rows go `N` at a time, `N` being how many
    /// rows keep the core's FMA chains busy for this many heads.
    pub(crate) fn score_heads(
        self,
        out: &mut HeadScores<'_>,
        mut at: impl Iterator<Item = usize>,
        n: usize,
        first: usize,
    ) {
        if out.q.len() <= 2 * out.hd {
            self.score_rows_n::<4>(out, &mut at, n, first)
        } else {
            self.score_rows_n::<2>(out, &mut at, n, first)
        }
    }

    fn score_rows_n<const N: usize>(
        self,
        out: &mut HeadScores<'_>,
        at: &mut impl Iterator<Item = usize>,
        n: usize,
        first: usize,
    ) {
        let mut i = 0;
        while n - i >= N {
            out.rows::<N>(
                self,
                std::array::from_fn(|_| at.next().expect("n rows")),
                first + i,
            );
            i += N;
        }
        while i < n {
            out.rows(self, [at.next().expect("n rows")], first + i);
            i += 1;
        }
    }

    /// `o[h] += ps[h] * row` for every head `h`: `o` holds the heads' `hd`-wide accumulators one
    /// after the other and the row is the `hd` values at element offset `at`. Each head's result
    /// is bit-identical to [`Dots::axpy`] with its weight; the row is read, and for f16 widened,
    /// once per four heads.
    #[inline(always)]
    pub(crate) fn axpy_heads(self, dots: Dots, o: &mut [f32], at: usize, hd: usize, ps: &[f32]) {
        match self {
            Self::F32(v) => {
                for (oh, &p) in o.chunks_exact_mut(hd).zip(ps) {
                    dots.axpy(oh, &v[at..at + hd], p);
                }
            }
            Self::F16(b) => {
                let row = &b[2 * at..2 * (at + hd)];
                let heads = o.len() / hd;
                let mut h = 0;
                while h < heads {
                    let m = (heads - h).min(4);
                    let (part, ps) = (&mut o[h * hd..(h + m) * hd], &ps[h..h + m]);
                    match m {
                        4 => axpy_f16_batch::<4>(dots, part, row, hd, ps),
                        3 => axpy_f16_batch::<3>(dots, part, row, hd, ps),
                        2 => axpy_f16_batch::<2>(dots, part, row, hd, ps),
                        _ => axpy_f16_batch::<1>(dots, part, row, hd, ps),
                    }
                    h += m;
                }
            }
        }
    }
}

/// `M` heads' accumulators (`part`, `hd` wide each) plus their weights times one f16 row.
#[inline(always)]
fn axpy_f16_batch<const M: usize>(dots: Dots, part: &mut [f32], row: &[u8], hd: usize, ps: &[f32]) {
    let mut accs = part.chunks_exact_mut(hd);
    let os: [&mut [f32]; M] = std::array::from_fn(|_| accs.next().expect("M heads"));
    dots.axpy_m_f16(os, row, ps.try_into().expect("M weights"));
}

/// What one `Op::Attention` reads of its compressed segment.
pub(crate) struct CompRows {
    /// Per query row: the compressed keys it attends, ascending — every visible key, less those
    /// the segment's bias sets to `-inf`.
    pub(crate) keys: Vec<Vec<u32>>,
    /// Per compressed row `j` up to the last one any query keeps: the row of [`CompRows::rows`]
    /// that holds it (meaningless for a row no query keeps).
    pub(crate) slot: Vec<u32>,
    /// The converted rows, each `n_kv * head_dim` wide.
    pub(crate) rows: Vec<f32>,
}

impl CompRows {
    /// The element offset in [`CompRows::rows`] of compressed row `j`'s values for kv head `kvh`.
    #[inline]
    pub(crate) fn offset(&self, j: u32, kvh: usize, head_dim: usize, n_kv: usize) -> usize {
        (self.slot[j as usize] as usize * n_kv + kvh) * head_dim
    }
}

/// Collect the compressed keys each of the `rows` query rows from position `pos` can give weight
/// to, and convert to f32 only the cache rows among them — at long context a top-k bias keeps a
/// small share of the `len` committed rows. `b` is the bound cache at `dt`, rows `row_w` wide.
///
/// An f16 or f32 cache converts row by row; any other dtype converts its prefix up to the last
/// kept row, as [`kv_prefix_f32`] does for the raw cache, the slots then naming every row.
#[allow(clippy::too_many_arguments)]
pub(crate) fn comp_rows(
    pool: &SpinPool,
    rc: &mut Recycler,
    b: &[u8],
    dt: DType,
    row_w: usize,
    bias: Option<&[f32]>,
    rows: usize,
    pos: u32,
    c: CompSegment,
) -> CompRows {
    let len = c.len as usize;
    let keys = pool.collect(rows, &|ti| {
        let n = comp_visible(pos + ti as u32, c.ratio, c.len);
        match bias {
            None => (0..n).collect(),
            Some(b) => {
                let b = &b[ti * len..ti * len + n as usize];
                (0..n)
                    .filter(|&j| b[j as usize] != f32::NEG_INFINITY)
                    .collect()
            }
        }
    });
    let n_rows = keys
        .iter()
        .filter_map(|k: &Vec<u32>| k.last())
        .max()
        .map_or(0, |&j| j as usize + 1);
    let gather = |src_row: &(dyn Fn(usize, &mut [f32]) + Sync), rc: &mut Recycler| {
        let mut used = vec![false; n_rows];
        for &j in keys.iter().flatten() {
            used[j as usize] = true;
        }
        let mut slot = vec![u32::MAX; n_rows];
        let mut order = Vec::new();
        for (j, (s, _)) in slot
            .iter_mut()
            .zip(&used)
            .enumerate()
            .filter(|(_, (_, u))| **u)
        {
            *s = order.len() as u32;
            order.push(j);
        }
        let mut out = rc.for_overwrite(order.len() * row_w);
        let per = (KV_WIDEN_CHUNK / row_w.max(1)).max(1);
        pool.for_chunks_mut(&mut out, per * row_w, 1, &|c, piece| {
            for (dst, &j) in piece.chunks_exact_mut(row_w).zip(&order[c * per..]) {
                src_row(j, dst);
            }
        });
        (slot, out)
    };
    let (slot, rows) = match dt {
        DType::F16 => {
            use half::slice::{HalfBitsSliceExt, HalfFloatSliceExt};
            let src: &[half::f16] =
                bytemuck::cast_slice::<u8, u16>(b)[..n_rows * row_w].reinterpret_cast();
            gather(
                &|j, dst| src[j * row_w..(j + 1) * row_w].convert_to_f32_slice(dst),
                rc,
            )
        }
        DType::F32 => {
            let src = &bytemuck::cast_slice::<u8, f32>(b)[..n_rows * row_w];
            gather(
                &|j, dst| dst.copy_from_slice(&src[j * row_w..(j + 1) * row_w]),
                rc,
            )
        }
        _ => (
            (0..n_rows as u32).collect(),
            kv_prefix_f32(pool, rc, b, dt, n_rows * row_w),
        ),
    };
    CompRows { keys, slot, rows }
}
