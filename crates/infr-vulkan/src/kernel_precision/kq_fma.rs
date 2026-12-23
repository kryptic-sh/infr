//! The fp32 K-quant prefill GEMM cases: their shapes, pins, inputs and score.

use super::*;

/// One fp32 K-quant prefill GEMM (`native_gemm_kq_fma.comp`) case: `dtype` in {Q4_0, Q4K, Q6K},
/// tile width `bn` in {64, 128}, `m` activation rows, `k` inner dimension, `n` output columns,
/// `w_off` element base (0 or 256, exercising Q6_K's 2-mod-4 byte alignment), and `splits` k
/// slices (1 for the direct tile, > 1 for split-K summed by `splitk_reduce`).
#[derive(Clone, Copy, Debug)]
pub(super) struct KqFmaCase {
    pub(super) dtype: DType,
    pub(super) bn: usize,
    pub(super) m: usize,
    pub(super) k: usize,
    pub(super) n: usize,
    pub(super) w_off: usize,
    pub(super) splits: usize,
}

impl KqFmaCase {
    pub(super) fn stem(&self) -> &'static str {
        match (self.dtype, self.bn) {
            (DType::Q4_0, 64) => "native_gemm_kq_fma_q4_0_t64",
            (DType::Q4_0, 128) => "native_gemm_kq_fma_q4_0_t128",
            (DType::Q4K, 64) => "native_gemm_kq_fma_q4k_t64",
            (DType::Q4K, 128) => "native_gemm_kq_fma_q4k_t128",
            (DType::Q6K, 64) => "native_gemm_kq_fma_q6k_t64",
            (DType::Q6K, 128) => "native_gemm_kq_fma_q6k_t128",
            (dt, bn) => panic!("no native_gemm_kq_fma build for ({dt:?}, t{bn})"),
        }
    }

    /// Tuning parameters that force the adapter onto this exact tile width and split-K mode on
    /// every device regardless of compute-unit count: `wide_fill_per_cu = 64` keeps `n = 128` on
    /// `t64` (`m.div_ceil(128) <= 2 < cu * 64`); `0` takes `t128`; `split_k_per_cu = 64` fills
    /// `splits` up to the kernel's power-of-two cap (`KQ_FMA_MAX_SPLITS = 8`, bounded by the
    /// largest power of two dividing `k / 256`).
    pub(super) fn tune(&self) -> &'static [(&'static str, &'static str)] {
        const DIRECT_T64: &[(&str, &str)] = &[
            ("gemm.kq_fma", "true"),
            ("gemm.kq_fma_split_k", "false"),
            ("gemm_kq_fma.wide_fill_per_cu", "64"),
        ];
        const DIRECT_T128: &[(&str, &str)] = &[
            ("gemm.kq_fma", "true"),
            ("gemm.kq_fma_split_k", "false"),
            ("gemm_kq_fma.wide_fill_per_cu", "0"),
        ];
        const SPLIT_T64: &[(&str, &str)] = &[
            ("gemm.kq_fma", "true"),
            ("gemm.kq_fma_split_k", "true"),
            ("gemm_kq_fma.wide_fill_per_cu", "64"),
            ("gemm_kq_fma.split_k_per_cu", "64"),
        ];
        const SPLIT_T128: &[(&str, &str)] = &[
            ("gemm.kq_fma", "true"),
            ("gemm.kq_fma_split_k", "true"),
            ("gemm_kq_fma.wide_fill_per_cu", "0"),
            ("gemm_kq_fma.split_k_per_cu", "64"),
        ];
        match (self.bn, self.splits > 1) {
            (64, false) => DIRECT_T64,
            (128, false) => DIRECT_T128,
            (64, true) => SPLIT_T64,
            (128, true) => SPLIT_T128,
            (bn, _) => panic!("unexpected bn {bn}"),
        }
    }

    pub(super) fn label(&self) -> String {
        format!(
            "{:?} t{} m={} k={} n={} s={}{}",
            self.dtype,
            self.bn,
            self.m,
            self.k,
            self.n,
            self.splits,
            if self.w_off > 0 { " off" } else { "" }
        )
    }
}

/// Every case of the `kq_fma_gemm` family: all three quantized formats across both tile widths,
/// direct (short, ragged `m > BM` with non-zero `w_off`, `LONG_K`, and gemma-3's `k = 6912`
/// odd-superblock `ffn_down` across two `t128` column tiles) and split-K (`2`, `4`, and `8`
/// slices summed by `splitk_reduce`).
pub(super) fn kq_fma_cases() -> Vec<KqFmaCase> {
    let mut out = Vec::new();
    let shapes = [
        (64, 64, 512, N, 0, 1),
        (128, 130, 512, N, 256, 1),
        (128, 64, LONG_K, N, 0, 1),
        // gemma-3-1b's ffn_down k (27 superblocks, unsplittable) across 2 t128 column tiles.
        (128, 20, 6912, 256, 0, 1),
        // k = 1536 = 6 * 256: divisible by 2 * 256 and not 4 * 256 -> splits = 2 on every GPU.
        (128, 64, 1536, N, 0, 2),
        (64, 64, 1024, N, 0, 4),
        (128, 64, LONG_K, N, 0, 8),
        // A 12-token prompt, a partial 64-row tile: `gemm.kq_fma` takes these rows off the
        // int8 multi-row GEMV and the `mmq` tile.
        (64, 12, 512, N, 0, 1),
        (128, 12, 1536, N, 0, 2),
    ];
    for dtype in [DType::Q4_0, DType::Q4K, DType::Q6K] {
        for (bn, m, k, n, w_off, splits) in shapes {
            out.push(KqFmaCase {
                dtype,
                bn,
                m,
                k,
                n,
                w_off,
                splits,
            });
        }
    }
    out
}

/// Seeded activations (same multi-decade distribution, zero block and outlier as [`inputs`]) and
/// quantized weights (dequantized with `infr_gguf::dequant::dequant_block` for the host reference)
/// for one [`KqFmaCase`].
pub(super) fn kq_fma_inputs(case: &KqFmaCase) -> Inputs {
    let seed = 0x5eed_c0de_u64
        ^ (case.m * 131 + case.k * 7 + case.n * 3 + case.bn + case.splits) as u64
        ^ ((case.dtype as u64) << 32);
    let mut rng = Lcg::new(seed);
    let mut x: Vec<f32> = (0..case.m * case.k)
        .map(|_| rng.value(false, X_DECADES))
        .collect();
    let zero_row = case.m.min(2) - 1;
    x[zero_row * case.k + 32..zero_row * case.k + 64].fill(0.0);
    x[7] = 4096.0;
    let prefix = if case.w_off > 0 {
        int8::weight_bytes(case.dtype, case.w_off, seed as u32 ^ 0xbad0)
    } else {
        Vec::new()
    };
    let rows = int8::weight_bytes(case.dtype, case.n * case.k, seed as u32 ^ 0x5eed);
    let w = infr_gguf::dequant::dequant_block(case.dtype, &rows)
        .expect("valid synthetic weight blocks");
    let w_bytes = int8::tensor_bytes(&prefix, &rows);
    Inputs { x, w, w_bytes }
}

/// Score one `KqFmaCase` run: verify the exact dispatched stem, exact GEMM grid width
/// (`tiles * splits`), `splitk_reduce` presence matching `splits > 1`, and the f64 bound +
/// [`Order::SequentialFma`] host floor.
pub(super) fn score_kq_fma_run(
    case: &KqFmaCase,
    r: &Run,
    inp: &Inputs,
) -> Result<(Score, Order), String> {
    let expect = case.stem();
    let (prec, row) = check_dispatch(&r.tags, expect)?;
    let want_gx = crate::recorder::kq_fma_grid_x(case.m, case.n, case.bn, case.splits, u32::MAX)
        .expect("KqFmaCase grid fits in u32");
    let gemm_grids: Vec<[u32; 3]> = r
        .grids
        .iter()
        .filter(|(k, _)| *k == expect)
        .map(|(_, g)| *g)
        .collect();
    if gemm_grids != [[want_gx, 1, 1]] {
        return Err(format!(
            "`{expect}` dispatched grids {gemm_grids:?}, expected [[{want_gx}, 1, 1]] (bn={} splits={})",
            case.bn, case.splits
        ));
    }
    let has_reduce_tag = r.tags.iter().any(|t| t.kernel == "splitk_reduce");
    let has_reduce_grid = r.grids.iter().any(|(k, _)| *k == "splitk_reduce");
    let want_reduce = case.splits > 1;
    if has_reduce_tag != want_reduce || has_reduce_grid != want_reduce {
        return Err(format!(
            "splitk_reduce tag={has_reduce_tag} grid={has_reduce_grid}, expected {want_reduce} (splits={})",
            case.splits
        ));
    }
    let (want, mag) = reference_n(&prec, &inp.x, &inp.w, (case.m, case.k, case.n))?;
    let order = order_of(expect, r.unit, case.splits);
    let floor = host_floor_n(
        order,
        &prec,
        &inp.x,
        &inp.w,
        (case.m, case.k, case.n),
        &want,
        &mag,
    )?;
    let score = bound::score(&r.got, &want, &mag, case.k, &|v| slack(row, v)).with_floor(floor);
    Ok((score, order))
}
