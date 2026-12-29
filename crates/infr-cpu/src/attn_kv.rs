//! The key/value rows `Op::Attention` reads: [`KvRows`], an f16 or f32 raw cache read in place or
//! the f32 rows materialized from any other cache's valid prefix, and of DeepSeek V4's compressed
//! segment only the rows some query row can give weight to.

use crate::kernels::Dots;
use crate::pool::SpinPool;
use crate::recycle::Recycler;
use infr_core::DType;
use infr_core::decode_spec::block_layout;
use infr_core::graph::{CompSegment, comp_visible};

/// Elements of the f16 KV prefix one pool task widens to f32 in `Op::Attention`: large enough
/// that a task outweighs its claim, small enough to spread a few-thousand-row prefix over
/// every thread.
const KV_WIDEN_CHUNK: usize = 1 << 14;

/// The first `need` elements of a KV cache at its `dt`, as f32.
pub fn kv_prefix_f32(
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
            let bytes = &b[..need * 2];
            let mut dst = rc.for_overwrite(need);
            if let Ok(u16s) = bytemuck::try_cast_slice::<u8, u16>(bytes) {
                use half::slice::{HalfBitsSliceExt, HalfFloatSliceExt};
                let src: &[half::f16] = u16s.reinterpret_cast();
                pool.for_chunks_mut(&mut dst, KV_WIDEN_CHUNK, 1, &|c, piece| {
                    let s0 = c * KV_WIDEN_CHUNK;
                    src[s0..s0 + piece.len()].convert_to_f32_slice(piece);
                });
            } else {
                let pairs = bytes.as_chunks::<2>().0;
                pool.for_chunks_mut(&mut dst, KV_WIDEN_CHUNK, 1, &|c, piece| {
                    let s0 = c * KV_WIDEN_CHUNK;
                    let len = piece.len();
                    for (o, &pair) in piece.iter_mut().zip(&pairs[s0..s0 + len]) {
                        *o = half::f16::from_le_bytes(pair).to_f32();
                    }
                });
            }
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
        _ => crate::dequant::f32_row(&b[..need * 4]).into_owned(),
    }
}

/// One side (K or V) of an attention's raw KV rows, read by the element offset of a row.
#[derive(Clone)]
pub enum KvRows<'a> {
    /// f32 rows: the materialized prefix, or an f32 cache borrowed when 4-aligned (copied when
    /// the underlying byte buffer is not 4-aligned).
    F32(std::borrow::Cow<'a, [f32]>),
    /// An f16 cache's little-endian bytes, widened inside the dot and the axpy so the prefix is
    /// never copied out to f32. Widening is exact, so the arithmetic is the f32 rows' bit for bit.
    F16(&'a [u8]),
}

impl<'a> KvRows<'a> {
    /// Whether a cache of `dt` can be read in place, with no conversion to f32.
    pub(crate) fn readable_in_place(dt: DType) -> bool {
        matches!(dt, DType::F16 | DType::F32)
    }

    /// The first `need` elements of the cache bytes `b`, read in place (with a copy fallback when
    /// an `F32` cache's byte buffer is not 4-aligned). `dt` must satisfy
    /// [`KvRows::readable_in_place`].
    pub(crate) fn in_place(b: &'a [u8], dt: DType, need: usize) -> Self {
        match dt {
            DType::F16 => Self::F16(&b[..need * 2]),
            DType::F32 => Self::F32(crate::dequant::f32_row(&b[..need * 4])),
            _ => unreachable!("KvRows::in_place: {dt:?} is not read in place"),
        }
    }

    /// The f32 rows, for the emulation path, which only ever runs on materialized rows.
    pub(crate) fn f32(&self) -> &[f32] {
        match self {
            Self::F32(v) => v,
            Self::F16(_) => unreachable!("KvRows::f32: the emulation path materializes its rows"),
        }
    }

    /// `q` against the `hd`-wide rows starting at each element offset of `at`.
    #[inline(always)]
    pub(crate) fn dot_n<const N: usize>(
        &self,
        dots: Dots,
        q: &[f32],
        at: [usize; N],
        hd: usize,
    ) -> [f32; N] {
        match self {
            Self::F32(v) => dots.dot_n(q, at.map(|i| &v[i..i + hd])),
            Self::F16(b) => dots.dot_n_f16(q, at.map(|i| &b[2 * i..2 * (i + hd)])),
        }
    }

    /// `qs` against the `hd`-wide rows starting at each element offset of `at`, sharing each key
    /// load (and f16 widening) across all `M` query heads.
    #[inline(always)]
    pub(crate) fn dot_mn<const M: usize, const N: usize>(
        &self,
        dots: Dots,
        qs: [&[f32]; M],
        at: [usize; N],
        hd: usize,
    ) -> [[f32; N]; M] {
        match self {
            Self::F32(v) => dots.dot_mn(qs, at.map(|i| &v[i..i + hd])),
            Self::F16(b) => dots.dot_mn_f16(qs, at.map(|i| &b[2 * i..2 * (i + hd)])),
        }
    }

    /// `q` against the `hd`-wide row at element offset `at`.
    #[inline(always)]
    pub(crate) fn dot(&self, dots: Dots, q: &[f32], at: usize, hd: usize) -> f32 {
        match self {
            Self::F32(v) => dots.dot(q, &v[at..at + hd]),
            Self::F16(b) => dots.dot_f16_exact(&b[2 * at..2 * (at + hd)], q),
        }
    }

    /// `o += p * row`, the `hd`-wide row at element offset `at`.
    #[inline(always)]
    pub(crate) fn axpy(&self, dots: Dots, o: &mut [f32], at: usize, hd: usize, p: f32) {
        match self {
            Self::F32(v) => dots.axpy(o, &v[at..at + hd], p),
            Self::F16(b) => dots.axpy_f16(o, &b[2 * at..2 * (at + hd)], p),
        }
    }

    /// `os[m] += ps[m] * row` for every `m`, sharing the load (and f16 widening) of the `hd`-wide
    /// row at element offset `at` across all `M` accumulators.
    #[inline(always)]
    pub(crate) fn axpy_m<const M: usize>(
        &self,
        dots: Dots,
        os: [&mut [f32]; M],
        at: usize,
        hd: usize,
        ps: [f32; M],
    ) {
        match self {
            Self::F32(v) => dots.axpy_m(os, &v[at..at + hd], ps),
            Self::F16(b) => dots.axpy_m_f16(os, &b[2 * at..2 * (at + hd)], ps),
        }
    }
}

/// What one `Op::Attention` reads of its compressed segment.
pub struct CompRows {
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
    /// Compressed row `j`'s values for kv head `kvh`.
    #[inline]
    pub(crate) fn row(&self, j: u32, kvh: usize, head_dim: usize, n_kv: usize) -> &[f32] {
        let at = (self.slot[j as usize] as usize * n_kv + kvh) * head_dim;
        &self.rows[at..at + head_dim]
    }
}

/// Collect the compressed keys each of the `rows` query rows from position `pos` can give weight
/// to, and convert to f32 only the cache rows among them — at long context a top-k bias keeps a
/// small share of the `len` committed rows. `b` is the bound cache at `dt`, rows `row_w` wide.
///
/// Every supported KV format (`F32`, `F16`, `Bf16`, `Q8_0`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`,
/// `Iq4Nl`, and TurboQuant's rotated `Turbo2`/`Turbo3`/`Turbo4` blocks) converts row by row when
/// `row_w` is a multiple of the format's block size; any other dtype or unaligned width falls back
/// to converting the prefix up to the last kept row via [`kv_prefix_f32`], with identity slots.
#[expect(
    clippy::too_many_arguments,
    reason = "the pool and recycler, the cache's bytes, dtype and row width, the key bias, the query rows and their position, and the segment"
)]
pub fn comp_rows(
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
        if !out.is_empty() {
            let per = (KV_WIDEN_CHUNK / row_w.max(1)).max(1);
            pool.for_chunks_mut(&mut out, per * row_w, 1, &|c, piece| {
                for (dst, &j) in piece.chunks_exact_mut(row_w).zip(&order[c * per..]) {
                    src_row(j, dst);
                }
            });
        }
        (slot, out)
    };
    let (slot, rows) = match dt {
        DType::F16 => {
            let bytes = &b[..n_rows * row_w * 2];
            if let Ok(u16s) = bytemuck::try_cast_slice::<u8, u16>(bytes) {
                use half::slice::{HalfBitsSliceExt, HalfFloatSliceExt};
                let src: &[half::f16] = u16s.reinterpret_cast();
                gather(
                    &|j, dst| src[j * row_w..(j + 1) * row_w].convert_to_f32_slice(dst),
                    rc,
                )
            } else {
                let row_bytes = row_w * 2;
                gather(
                    &|j, dst| {
                        let src = bytes[j * row_bytes..(j + 1) * row_bytes].as_chunks::<2>().0;
                        for (o, &c) in dst.iter_mut().zip(src) {
                            *o = half::f16::from_le_bytes(c).to_f32();
                        }
                    },
                    rc,
                )
            }
        }
        DType::F32 => {
            let bytes = &b[..n_rows * row_w * 4];
            if let Ok(src) = bytemuck::try_cast_slice::<u8, f32>(bytes) {
                gather(
                    &|j, dst| dst.copy_from_slice(&src[j * row_w..(j + 1) * row_w]),
                    rc,
                )
            } else {
                let row_bytes = row_w * 4;
                gather(
                    &|j, dst| {
                        let src = bytes[j * row_bytes..(j + 1) * row_bytes].as_chunks::<4>().0;
                        for (o, &c) in dst.iter_mut().zip(src) {
                            *o = f32::from_le_bytes(c);
                        }
                    },
                    rc,
                )
            }
        }
        DType::Bf16 => {
            let row_bytes = row_w * 2;
            gather(
                &|j, dst| {
                    let src = &b[j * row_bytes..(j + 1) * row_bytes];
                    for (o, &c) in dst.iter_mut().zip(src.as_chunks::<2>().0) {
                        *o = f32::from_bits((u16::from_le_bytes(c) as u32) << 16);
                    }
                },
                rc,
            )
        }
        DType::Q8_0 if row_w.is_multiple_of(crate::kernels::Q8_0_QK) => {
            let row_bytes = (row_w / crate::kernels::Q8_0_QK) * crate::kernels::Q8_0_BYTES;
            gather(
                &|j, dst| {
                    crate::dequant::dequant_q8_0_into(&b[j * row_bytes..(j + 1) * row_bytes], dst)
                },
                rc,
            )
        }
        dt @ (DType::Turbo2 | DType::Turbo3 | DType::Turbo4)
            if row_w.is_multiple_of(crate::turbo::QK) =>
        {
            let row_bytes = (row_w / crate::turbo::QK) * crate::turbo::block_bytes(dt);
            gather(
                &|j, dst| {
                    crate::turbo::dequant_orig_into(dt, &b[j * row_bytes..(j + 1) * row_bytes], dst)
                },
                rc,
            )
        }
        dt @ (DType::Q4_0 | DType::Q4_1 | DType::Q5_0 | DType::Q5_1)
            if row_w.is_multiple_of(block_layout(dt).0) =>
        {
            let (qpb, bpb) = block_layout(dt);
            let row_bytes = (row_w / qpb) * bpb;
            gather(
                &|j, dst| {
                    infr_gguf::dequant::dequant_affine_into(
                        dt,
                        &b[j * row_bytes..(j + 1) * row_bytes],
                        dst,
                    )
                },
                rc,
            )
        }
        DType::Iq4Nl if row_w.is_multiple_of(block_layout(DType::Iq4Nl).0) => {
            let (qpb, bpb) = block_layout(DType::Iq4Nl);
            let row_bytes = (row_w / qpb) * bpb;
            gather(
                &|j, dst| {
                    let src = &b[j * row_bytes..(j + 1) * row_bytes];
                    for (blk, o) in src.chunks_exact(bpb).zip(dst.chunks_exact_mut(qpb)) {
                        let d = half::f16::from_le_bytes([blk[0], blk[1]]).to_f32();
                        let qs = &blk[2..18];
                        for i in 0..16 {
                            o[i] = d * infr_gguf::dequant::KVALUES_IQ4NL[(qs[i] & 0xF) as usize]
                                as f32;
                            o[i + 16] =
                                d * infr_gguf::dequant::KVALUES_IQ4NL[(qs[i] >> 4) as usize] as f32;
                        }
                    }
                },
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

#[cfg(test)]
mod tests {
    use super::*;
    use infr_core::config::CpuCfg;
    use infr_core::tensor::TensorId;

    fn encode_cache(dt: DType, src: &[f32]) -> Vec<u8> {
        match dt {
            DType::F32 => bytemuck::cast_slice(src).to_vec(),
            DType::F16 => src
                .iter()
                .flat_map(|&v| half::f16::from_f32(v).to_le_bytes())
                .collect(),
            DType::Bf16 => src
                .iter()
                .flat_map(|&v| half::bf16::from_f32(v).to_le_bytes())
                .collect(),
            DType::Q8_0 => {
                let mut dst = vec![0u8; infr_gguf::nbytes(dt, src.len())];
                crate::kvquant::quantize_q8_0_row(src, &mut dst);
                dst
            }
            DType::Q4_0 | DType::Q4_1 | DType::Q5_0 | DType::Q5_1 | DType::Iq4Nl => {
                let mut dst = vec![0u8; infr_gguf::nbytes(dt, src.len())];
                crate::kvquant::quantize_row(dt, src, &mut dst);
                dst
            }
            DType::Turbo2 | DType::Turbo3 | DType::Turbo4 => {
                let bb = crate::turbo::block_bytes(dt);
                let mut dst = vec![0u8; (src.len() / crate::turbo::QK) * bb];
                for (b, chunk) in src.as_chunks::<{ crate::turbo::QK }>().0.iter().enumerate() {
                    crate::turbo::quantize_block(dt, chunk, &mut dst[b * bb..(b + 1) * bb]);
                }
                dst
            }
            _ => unreachable!("unsupported test KV dtype {dt:?}"),
        }
    }

    /// Per-row `comp_rows` dequantization matches `kv_prefix_f32` bit-for-bit across every
    /// supported KV format (float, integer/codebook quants, and TurboQuant rotated blocks) on a
    /// sparse high-index `kept` set, and materializes only the unique kept rows.
    #[test]
    fn comp_rows_per_row_dequant_matches_prefix_bitwise_for_every_kv_format() {
        let pool = SpinPool::new(&CpuCfg::default());
        let (n_kv, hd) = (2usize, 128usize);
        let row_w = n_kv * hd;
        let len = 32usize;
        let rows = 3usize;
        let ratio = 4u32;
        // Position high enough that all `len` compressed rows are visible.
        let pos = len as u32 * ratio;
        let src: Vec<f32> = (0..len * row_w)
            .map(|i| (((i * 37 + 13) % 199) as f32 - 99.0) * 0.03)
            .collect();

        // Sparse high-index kept set:
        //   row 0 keeps [2, 29]
        //   row 1 keeps [15, 29, 31]
        //   row 2 keeps nothing (all -inf)
        // Unique kept rows: {2, 15, 29, 31} (4 rows out of 32).
        let mut bias = vec![f32::NEG_INFINITY; rows * len];
        for &(ti, j) in &[(0usize, 2usize), (0, 29), (1, 15), (1, 29), (1, 31)] {
            bias[ti * len + j] = 0.0;
        }
        let seg = CompSegment {
            cache: TensorId(0),
            len: len as u32,
            ratio,
            bias: None,
        };

        let dtypes = [
            DType::F32,
            DType::F16,
            DType::Bf16,
            DType::Q8_0,
            DType::Q4_0,
            DType::Q4_1,
            DType::Q5_0,
            DType::Q5_1,
            DType::Iq4Nl,
            DType::Turbo2,
            DType::Turbo3,
            DType::Turbo4,
        ];
        for dt in dtypes {
            let bytes = encode_cache(dt, &src);
            let mut rc = Recycler::default();
            let prefix = kv_prefix_f32(&pool, &mut rc, &bytes, dt, len * row_w);
            let got = comp_rows(
                &pool,
                &mut rc,
                &bytes,
                dt,
                row_w,
                Some(&bias),
                rows,
                pos,
                seg,
            );
            assert_eq!(got.keys, vec![vec![2, 29], vec![15, 29, 31], vec![]]);
            // Only the 4 unique kept rows should be materialized, not the 32-row prefix.
            assert_eq!(
                got.rows.len(),
                4 * row_w,
                "{dt:?}: expected 4 materialized rows, got {}",
                got.rows.len() / row_w
            );
            for &j in &[2u32, 15, 29, 31] {
                for kvh in 0..n_kv {
                    let actual = got.row(j, kvh, hd, n_kv);
                    let base = (j as usize * n_kv + kvh) * hd;
                    let expected = &prefix[base..base + hd];
                    for (d, (a, e)) in actual.iter().zip(expected).enumerate() {
                        assert_eq!(
                            a.to_bits(),
                            e.to_bits(),
                            "{dt:?} row {j} kvh {kvh} dim {d}: {a} vs {e}"
                        );
                    }
                }
            }

            // Empty kept set (all -inf) materializes zero rows cleanly.
            let empty_bias = vec![f32::NEG_INFINITY; rows * len];
            let empty = comp_rows(
                &pool,
                &mut rc,
                &bytes,
                dt,
                row_w,
                Some(&empty_bias),
                rows,
                pos,
                seg,
            );
            assert!(
                empty.rows.is_empty(),
                "{dt:?}: empty kept set must produce 0 rows"
            );
            assert!(
                empty.slot.is_empty(),
                "{dt:?}: empty kept set must have 0 slots"
            );
        }
    }

    #[test]
    fn kv_rows_in_place_reads_misaligned_f32_and_f16_bytes() {
        let pool = SpinPool::new(&CpuCfg::default());
        let src = [1.5f32, -2.25, 0.75, 4.125, -0.5, 3.0];
        let mut raw_f32 = vec![0u8; std::mem::size_of_val(&src) + 4];
        let off4 = (1..=3)
            .find(|&o| !(raw_f32.as_ptr() as usize + o).is_multiple_of(4))
            .unwrap();
        let bytes_f32 = &mut raw_f32[off4..off4 + std::mem::size_of_val(&src)];
        for (dst, &v) in bytes_f32.as_chunks_mut::<4>().0.iter_mut().zip(&src) {
            *dst = v.to_le_bytes();
        }
        let rows = KvRows::in_place(bytes_f32, DType::F32, src.len());
        assert_eq!(rows.f32(), &src);

        let mut rc = Recycler::default();
        assert_eq!(
            kv_prefix_f32(&pool, &mut rc, bytes_f32, DType::F32, src.len()),
            src
        );

        let f16_src: Vec<half::f16> = src.iter().map(|&v| half::f16::from_f32(v)).collect();
        let mut raw_f16 = vec![0u8; f16_src.len() * 2 + 4];
        let off2 = (1..=2)
            .find(|&o| !(raw_f16.as_ptr() as usize + o).is_multiple_of(2))
            .unwrap();
        let bytes_f16 = &mut raw_f16[off2..off2 + f16_src.len() * 2];
        for (dst, &v) in bytes_f16.as_chunks_mut::<2>().0.iter_mut().zip(&f16_src) {
            *dst = v.to_le_bytes();
        }
        let want_f16: Vec<f32> = f16_src.iter().map(|v| v.to_f32()).collect();
        assert_eq!(
            kv_prefix_f32(&pool, &mut rc, bytes_f16, DType::F16, f16_src.len()),
            want_f16
        );

        let seg = CompSegment {
            cache: TensorId(0),
            len: 3,
            ratio: 1,
            bias: None,
        };
        let comp_f32 = comp_rows(&pool, &mut rc, bytes_f32, DType::F32, 2, None, 1, 2, seg);
        assert_eq!(comp_f32.rows, src);
        let comp_f16 = comp_rows(&pool, &mut rc, bytes_f16, DType::F16, 2, None, 1, 2, seg);
        assert_eq!(comp_f16.rows, want_f16);
    }
}
