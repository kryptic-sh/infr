//! The fp32 K-quant prefill GEMM cases: their shapes, pins, inputs and score.

use super::*;

/// One fp32 quantized-weight prefill GEMM (`native_gemm_kq_fma.comp`) case: `dtype` one of the
/// formats it has a build for, tile width `bn` in {64, 128}, `m` activation rows, `k` inner
/// dimension, `n` output columns, `w_off` element base (0 or one k block of the format, which
/// for the 2-aligned block layouts flips the parity of every block's byte offset), and `splits` k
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
        crate::kernels::native_gemm_kq_fma_spv(self.dtype, self.bn)
            .unwrap_or_else(|| {
                panic!(
                    "no native_gemm_kq_fma build for ({:?}, t{})",
                    self.dtype, self.bn
                )
            })
            .0
    }

    /// Tuning parameters that force the adapter onto this exact tile width and split-K mode on
    /// every device regardless of compute-unit count: `wide_fill_per_cu = 64` keeps `n = 128` on
    /// `t64` (`m.div_ceil(128) <= 2 < cu * 64`); `0` takes `t128`; `split_k_per_cu = 64` fills
    /// `splits` up to the kernel's power-of-two cap (`KQ_FMA_MAX_SPLITS = 8`, bounded by the
    /// largest power of two dividing `k` in the format's blocks,
    /// [`crate::kernels::native_gemm_kq_fma_block`]). `mmv_mrow.m16 = false` keeps the 12-row
    /// cases on the tile.
    pub(super) fn tune(&self) -> &'static [(&'static str, &'static str)] {
        const DIRECT_T64: &[(&str, &str)] = &[
            ("gemm.kq_fma", "true"),
            ("gemm.kq_fma_split_k", "false"),
            ("gemm_kq_fma.wide_fill_per_cu", "64"),
            ("mmv_mrow.m16", "false"),
        ];
        const DIRECT_T128: &[(&str, &str)] = &[
            ("gemm.kq_fma", "true"),
            ("gemm.kq_fma_split_k", "false"),
            ("gemm_kq_fma.wide_fill_per_cu", "0"),
            ("mmv_mrow.m16", "false"),
        ];
        const SPLIT_T64: &[(&str, &str)] = &[
            ("gemm.kq_fma", "true"),
            ("gemm.kq_fma_split_k", "true"),
            ("gemm_kq_fma.wide_fill_per_cu", "64"),
            ("gemm_kq_fma.split_k_per_cu", "64"),
            ("mmv_mrow.m16", "false"),
        ];
        const SPLIT_T128: &[(&str, &str)] = &[
            ("gemm.kq_fma", "true"),
            ("gemm.kq_fma_split_k", "true"),
            ("gemm_kq_fma.wide_fill_per_cu", "0"),
            ("gemm_kq_fma.split_k_per_cu", "64"),
            ("mmv_mrow.m16", "false"),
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

/// Every case of the `kq_fma_gemm` family over each format across both tile widths. Q4_K and
/// Q6_K (256-element blocks): direct (short, ragged `m > BM` with non-zero `w_off`, `LONG_K`,
/// and gemma-3's `k = 6912` odd-superblock `ffn_down` across two `t128` column tiles) and split-K
/// (`2`, `4`, and `8` slices). The 32-element formats: the widths only they cover (`k` no multiple
/// of 256, Qwen2.5's 896 and gemma-3's 1152 among them), `LONG_K` run direct, ragged and partial
/// row tiles, a `w_off` of one block, two `t128` column tiles and split-K at `2`, `4` and `8`
/// slices. `Q2_0` and `PQ2_0` run their own shapes with a `w_off` of one block (18 and 34 bytes,
/// which flips the byte parity), and `Q2_0` a width no `PQ2_0` weight has. A split-K depth gives a
/// format as many slices as its block allows, so each names the depths for its 2 and 4 slices.
pub(super) fn kq_fma_cases() -> Vec<KqFmaCase> {
    let mut out = Vec::new();
    // (bn, m, k, n, w_off, splits)
    let superblocks = [
        (64, 64, 512, N, 0, 1),
        (128, 130, 512, N, 256, 1),
        (128, 64, LONG_K, N, 0, 1),
        // gemma-3-1b's ffn_down k (27 superblocks, unsplittable) across 2 t128 column tiles.
        (128, 20, 6912, 256, 0, 1),
        // k = 1536 = 6 * 256: divisible by 2 * 256 and not 4 * 256 -> splits = 2 on every GPU.
        (128, 64, 1536, N, 0, 2),
        (64, 64, 1024, N, 0, 4),
        (128, 64, LONG_K, N, 0, 8),
        // A 12-token prompt, a partial 64-row tile. The route gives 9..=16 rows to the
        // multi-row GEMV before the tiles, so [`KqFmaCase::tune`] turns that band off.
        (64, 12, 512, N, 0, 1),
        (128, 12, 1536, N, 0, 2),
    ];
    let blocks32 = [
        (64, 64, 896, N, 0, 1),
        (64, 12, 1152, N, 32, 1),
        (128, 130, 896, N, 32, 1),
        (128, 20, 1152, 256, 32, 1),
        (128, 12, 96, N, 32, 1),
        (128, 64, LONG_K, N, 0, 1),
        // 1600 = 50 blocks of 32: two slices; 896 = 28 and 1152 = 36: four; 4096 = 128: eight.
        (64, 70, 1600, N, 0, 2),
        (64, 64, 896, N, 32, 4),
        (128, 64, 1152, N, 0, 4),
        (128, 64, LONG_K, N, 32, 8),
    ];
    let q2 = [
        (64, 64, 896, N, 0, 1),
        (64, 12, 1152, N, 64, 1),
        (128, 130, 896, N, 64, 1),
        (128, 20, 1152, 256, 64, 1),
        (128, 12, 128, N, 64, 1),
        (128, 64, LONG_K, N, 0, 1),
        // 960 = 15 blocks of 64, no multiple of 128.
        (64, 64, 960, N, 64, 1),
        (128, 20, 960, 256, 64, 1),
        (64, 70, 1152, N, 0, 2),
        (64, 64, 1280, N, 64, 4),
        (128, 64, 1280, N, 0, 4),
        (128, 64, LONG_K, N, 64, 8),
    ];
    let pq2 = [
        (64, 64, 896, N, 0, 1),
        (64, 12, 1152, N, 128, 1),
        (128, 130, 896, N, 128, 1),
        (128, 20, 1152, 256, 128, 1),
        (128, 12, 128, N, 128, 1),
        (128, 64, LONG_K, N, 0, 1),
        (64, 70, 1280, N, 0, 2),
        (64, 64, 1536, N, 128, 4),
        (128, 64, 1536, N, 0, 4),
        (128, 64, LONG_K, N, 128, 8),
    ];
    // gemma-3-1b's 1152-wide Linears at the tolerance prompts' row counts, one nibble format and
    // Q8_0.
    let real = [(128, 33, 1152, 256, 0, 1), (128, 180, 1152, 256, 0, 1)];
    for (dtypes, shapes) in [
        (
            &[
                DType::Q4K,
                DType::Q5K,
                DType::Q6K,
                DType::Q3K,
                DType::Q2K,
                DType::Iq4Xs,
            ][..],
            &superblocks[..],
        ),
        (
            &[
                DType::Q4_0,
                DType::Q5_0,
                DType::Q8_0,
                DType::Q4_1,
                DType::Q5_1,
                DType::Iq4Nl,
            ][..],
            &blocks32[..],
        ),
        (&[DType::Q5_0, DType::Q8_0][..], &real[..]),
        (&[DType::Q2_0][..], &q2[..]),
        (&[DType::Pq2_0][..], &pq2[..]),
    ] {
        for &dtype in dtypes {
            for &(bn, m, k, n, w_off, splits) in shapes {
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
    zero_block(&mut x, case.m, case.k);
    add_outlier(&mut x);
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
/// [`Order::BlockedFma`] host floor.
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
