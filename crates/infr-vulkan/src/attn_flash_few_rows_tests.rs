//! Accuracy of the coopmat flash prefill (`attn_flash_sg`, and the GQA-folded `attn_flash_own`
//! build at the 16-row tile) at the 2 to 7 query rows over 8192 or more keys that
//! `attn_flash.min_rows` and `attn_flash.min_head_rows` admit when they are lowered (the row
//! `radv-rdna4-flash-few-rows`). Those rows take the per-row split-K pass (`attn_partial_bda`) at
//! the defaults, and nothing else runs either flash build at that row count and depth:
//! `attention_prefill_flash_gqa_fold_matches_cpu` has its first 16/8-head case at 16 rows, and
//! `attn_flash_sg_matches_warp_bitwise` starts at 40.
//!
//! Which build a case takes is `flash_fold_plan`: with `attn_flash.gqa_fold` on, `rows * g` folded
//! rows (`g = nh / nkv`) from 8 fill the 16-row tile, and fewer fall back to `attn_flash_sg`. So
//! 16 over 8 heads (`g = 2`) takes the fold from 4 rows and `attn_flash_sg` at 2 and 3, and 32
//! over 8 heads (`g = 4`) takes the fold from 2 rows. Every case is run under the row's tuning
//! (`gqa_fold` on), where the build is asserted from the dispatched grid, and under `gqa_fold`
//! off, where it is `attn_flash_sg` everywhere, so both builds are covered at every row count.
//!
//! Two tests, each case checked element by element against a bound [`flash_bound`] derived from the
//! kernels' accumulation structure, not fitted to what they produce.
//!
//! # The bound
//!
//! An output is `N / l`: `N = sum_j p_j v_j` over the keys, `l = sum_j p_j`, `p_j = exp(s_j - m)`.
//! The flash kernels differ from the per-row pass in four ways, which add up (`A = sum_j w_j |v_j|`
//! with `w_j = p_j / l`, as in `attn_mrows_tests::pair_bound`):
//!
//! - **`P` is rounded to f16** before `P.V` (`FLASH_P_STORE` casts to `float16_t`), while `l` sums
//!   the f32 `P`. A round to nearest moves a normal `p_j` by a relative `2^-11` at most, so `N`
//!   moves by `2^-11 A` ([`F16_UNIT_ROUNDOFF`]). Below the f16 normal range (`p_j < 2^-14`) the
//!   absolute error is at most half the subnormal spacing, `2^-25`, per key
//!   ([`F16_SUBNORMAL_ERR`]); in output units that is `2^-25 sum_j |v_j| / l`, which
//!   `Reference::abs_v_per_l` carries. (`p_j` is relative to the running maximum, which is at most
//!   the final one, so a later rescale only shrinks both.)
//! - **O is accumulated in f32 across every key of a split**, in coopmat accumulators: one add
//!   per key at worst (`ksplit` of them), the `O *= correction` multiply once per 64-key block, and
//!   that block's `exp` (3 ulp of its own, [`CORR_EXP_ULPS`]; the `2 |x|` part of the `exp` bound,
//!   summed along the chain of maxima, is inside [`EXP_ULPS`]). The combine then adds `n_splits`
//!   terms (`attn_flash_combine`).
//! - **The accumulate may round toward minus infinity** (`B-RDNA4-COOPMAT-ACCUM`; the comment
//!   above `radv-rdna4-float-coopmat-off` in `tuning/table.toml`). A directed round is off by up to
//!   one ulp, not half of one, so every depth counts twice: `gamma(2 d)`, [`DIRECTED`]. The score
//!   `Q.K^T` is a coopmat accumulate over the head dim too, so its error is twice the per-row
//!   pass's (`2 S`).
//! - **The sums run over different chunks**: the split-K ranges of `attn_flash.*`'s policy, read
//!   off the dispatched grid, against the per-row pass's own chunking.
//!
//! A directed round makes the error one-signed, so it does not average out over the keys the way
//! rounding to nearest does: the worst case above is a bound, and the signed mean of the difference
//! to the per-row pass is the check that would see it grow. A bias of that size moves O (which the
//! accumulate floors) and not `l` (a plain f32 sum), so it does not cancel in `N / l`.
//!
//! # The tests
//!
//! The first plants a dominant key per row (`attn_mrows_tests::inputs`), so a mask one position
//! off, a scale off or a wrong head mapping moves the output by far more than the bound, and holds
//! each flash build to the f64 host reference. The second runs noisy inputs, with softmax weights
//! spread as a trained model's are, through each flash build and the per-row pass, and holds each
//! to the f64 reference and the pair to the pair bound, then checks the signed mean of
//! `flash - per-row` over (row, head) groups, per case and pooled, as `attn_mrows_tests` does.
//! A single wrong non-dominant key is below the second test's bound by design (one key's weight is
//! of order `1 / keys`); the first test is the one that sees a shifted mask, the second the one
//! that sees a drifting sum.
#[cfg(test)]
mod tests {
    use crate::attn_mrows_tests::tests::{
        assert_pass1, bias, gamma, inputs, noisy_inputs, pool, reference, route_weight_err,
        run_route, ulp_distance, upload_f16, z_score, Reference, Route, BIAS_SIGMAS, EXP_ULPS,
        PAIR_SEEDS, ULP_FLOOR,
    };
    use crate::recorder::{capture_test_grids, flash_fold_plan, FlashStage, FLASH_KV_TILE};
    use crate::tuning::ATTN_PREFILL_MAX_SPLITS;
    use crate::VulkanBackend;
    use infr_core::backend::{Backend, BufferUsage};

    /// `(nh, nkv, hd)`: Qwen3-1.7B's and 8B's (g = 2 and g = 4). `attn_flash_sg` and the fold are
    /// hd 128 only.
    const SHAPES: &[(usize, usize, usize)] = &[(16, 8, 128), (32, 8, 128)];
    /// The rows `attn_flash.min_rows = 2` admits below the 8 the default does.
    const ROWS: &[usize] = &[2, 3, 4, 5, 6, 7];
    /// Not multiples of the 64-key block or the 256-key chunk; 16449 is the deep gate's length.
    const KV_LENS: &[usize] = &[8192 + 77, 16384 + 65];

    /// f16's unit roundoff, `2^-11`: the relative error of rounding a normal `P` to f16.
    const F16_UNIT_ROUNDOFF: f64 = 1.0 / 2048.0;
    /// Half f16's subnormal spacing, `2^-25`: the absolute error of rounding a `P` below the normal
    /// range.
    const F16_SUBNORMAL_ERR: f64 = 1.0 / 33_554_432.0;
    /// A directed round is off by up to an ulp where rounding to nearest is off by half of one.
    const DIRECTED: usize = 2;
    /// The constant part of `exp`'s 3 + 2 |x| ulp, once per 64-key block's correction.
    const CORR_EXP_ULPS: usize = 3;
    /// Keys one `O += P.V` step of `attn_flash_sg` and `attn_flash_own` covers; the kernels' `BN`.
    const KV_BLOCK: usize = FLASH_KV_TILE;

    /// The flash build a case is expected to dispatch.
    #[derive(Clone, Copy, Debug, PartialEq)]
    enum Pick {
        Sg,
        /// `attn_flash_own` folded at this tile, with this many splits.
        Fold(u32, u32),
    }

    /// One flash prefill's output and what it dispatched.
    struct FlashRun {
        /// `[rows, nh, hd]`.
        out: Vec<f32>,
        kernel: &'static str,
        grid: [u32; 3],
        /// Keys one split covers: `attention_prefill_flash`'s `ksplit`.
        ksplit: usize,
    }

    /// A backend with `attn_flash.sg_rows` on (this card's default) and the fold as given.
    fn backend(gqa_fold: bool) -> VulkanBackend {
        let mut cfg = crate::test_config();
        cfg.kernels.vulkan.tune.pin("attn_flash.sg_rows", "true");
        cfg.kernels.vulkan.tune.pin(
            "attn_flash.gqa_fold",
            if gqa_fold { "true" } else { "false" },
        );
        VulkanBackend::new_with(std::sync::Arc::new(cfg)).unwrap()
    }

    /// The build `attention_prefill_flash` picks for a call on `be`, from the plan it uses.
    fn expected_pick(
        be: &VulkanBackend,
        rows: usize,
        kv_len: usize,
        nh: usize,
        nkv: usize,
    ) -> Pick {
        match flash_fold_plan(
            be.tuning(),
            be.max_shared_memory_bytes(),
            be.caps().compute_units,
            rows,
            nh,
            nkv,
            kv_len,
        ) {
            Some((bm, splits)) => Pick::Fold(bm, splits),
            None => Pick::Sg,
        }
    }

    /// `attention_prefill_flash` on the bound f16 path, on Q padded to whole 64-row tiles and K and
    /// V padded past `kv_len` by a tile (the kernels read K to the tile edge).
    fn run_flash(
        be: &VulkanBackend,
        (q, k, v): (&[f32], &[f32], &[f32]),
        rows: usize,
        kv_len: usize,
        nh: usize,
        nkv: usize,
        hd: usize,
    ) -> FlashRun {
        let mpad = rows.div_ceil(64) * 64;
        let padded = |x: &[f32], n: usize| {
            let mut p = x.to_vec();
            p.resize(n, 0.0);
            p
        };
        let kv_elems = (kv_len + KV_BLOCK) * nkv * hd;
        let bq = upload_f16(be, BufferUsage::Activations, &padded(q, mpad * nh * hd));
        let bk = upload_f16(be, BufferUsage::KvCache, &padded(k, kv_elems));
        let bv = upload_f16(be, BufferUsage::KvCache, &padded(v, kv_elems));
        let o = be
            .alloc(mpad * nh * hd * 4, BufferUsage::Activations)
            .unwrap();
        let scratch_splits =
            (ATTN_PREFILL_MAX_SPLITS as usize).max(be.tuning().flash_fold_max_splits as usize);
        let po = be
            .alloc(
                scratch_splits * mpad * nh * hd * 4,
                BufferUsage::Activations,
            )
            .unwrap();
        let pm = be
            .alloc(scratch_splits * mpad * nh * 4, BufferUsage::Activations)
            .unwrap();
        let pl = be
            .alloc(scratch_splits * mpad * nh * 4, BufferUsage::Activations)
            .unwrap();
        let ((), grids) = capture_test_grids(|| {
            let rec = be.recorder().unwrap();
            rec.attention_prefill_flash(
                bq.as_ref(),
                bk.as_ref(),
                bv.as_ref(),
                o.as_ref(),
                po.as_ref(),
                pm.as_ref(),
                pl.as_ref(),
                rows,
                kv_len,
                nh,
                nkv,
                hd,
                kv_len - rows,
                FlashStage::Off,
                None,
                0.0,
            );
            rec.finish().unwrap();
        });
        let partials: Vec<_> = grids
            .iter()
            .filter(|(name, _)| *name != "attn_flash_combine")
            .collect();
        let [&(kernel, grid)] = partials[..] else {
            panic!("expected one flash partial, dispatched {grids:?}");
        };
        let mut bytes = vec![0u8; mpad * nh * hd * 4];
        be.download(o.as_ref(), &mut bytes).unwrap();
        let out: Vec<f32> = bytemuck::cast_slice::<u8, f32>(&bytes)[..rows * nh * hd].to_vec();
        let n_splits = grid[1] as usize;
        assert!(
            (1..=scratch_splits).contains(&n_splits),
            "{kernel} took {n_splits} splits"
        );
        FlashRun {
            out,
            kernel,
            grid,
            ksplit: kv_len.div_ceil(n_splits).div_ceil(KV_BLOCK) * KV_BLOCK,
        }
    }

    /// The dispatched kernel and grid are the pick's, at the plan's tile and splits.
    fn assert_pick(label: &str, run: &FlashRun, pick: Pick, rows: usize, nh: usize, nkv: usize) {
        let mpad = rows.div_ceil(64) * 64;
        let want = match pick {
            Pick::Sg => ("attn_flash_sg", (mpad / 64 * nh) as u32, None),
            Pick::Fold(bm, splits) => (
                crate::gemm::attn_flash_own_fold_spv(bm).0,
                (rows.div_ceil(bm as usize / (nh / nkv)) * nkv) as u32,
                Some(splits),
            ),
        };
        assert_eq!(
            (run.kernel, run.grid[0], run.grid[2]),
            (want.0, want.1, 1),
            "{label}: dispatched {:?}, expected {pick:?}",
            (run.kernel, run.grid)
        );
        if let Some(splits) = want.2 {
            assert_eq!(run.grid[1], splits, "{label}: the fold's split count");
        }
    }

    /// The most element `e` of a flash build's output can differ from the exact result, in the
    /// terms the module doc derives. `n_splits` and `ksplit` are the dispatch's.
    fn flash_bound(run: &FlashRun, r: &Reference, e: usize) -> f64 {
        let n_splits = run.grid[1] as usize;
        let blocks = run.ksplit / KV_BLOCK;
        let depth = run.ksplit + blocks * (1 + CORR_EXP_ULPS) + n_splits + EXP_ULPS;
        let accumulate = 2.0 * r.abs_sum[e] * gamma(DIRECTED * depth);
        let p_rounding = F16_UNIT_ROUNDOFF * r.abs_sum[e] + F16_SUBNORMAL_ERR * r.abs_v_per_l[e];
        let score = DIRECTED as f64 * r.score_sens[e];
        accumulate + p_rounding + score
    }

    /// The largest `|got - want| / bound` over the elements; a NaN is infinite.
    fn max_ratio(got: &[f32], want: &[f64], bound: impl Fn(usize) -> f64) -> (f64, usize) {
        let mut worst = (0f64, 0usize);
        for e in 0..got.len() {
            let d = (f64::from(got[e]) - want[e]).abs();
            let ratio = if d.is_nan() {
                f64::INFINITY
            } else {
                d / bound(e)
            };
            if ratio > worst.0 {
                worst = (ratio, e);
            }
        }
        worst
    }

    /// Every case runs `attn_flash_sg` on a backend without the fold and the row's tuning (fold
    /// on), whose pick is read off the plan; the plan is also held to the fold's rule so a change
    /// to it fails here and not silently: `rows * g >= 8` folds, at the 16-row tile.
    fn assert_plan_matches_rule(pick: Pick, rows: usize, nh: usize, nkv: usize, label: &str) {
        let folded = rows * (nh / nkv);
        match pick {
            Pick::Fold(bm, _) => assert!(
                folded >= 8 && bm == 16,
                "{label}: folded at tile {bm} for {folded} folded rows"
            ),
            Pick::Sg => assert!(folded < 8, "{label}: no fold for {folded} folded rows"),
        }
    }

    /// Planted dominant keys (`attn_mrows_tests::inputs`): each flash build, on the bound
    /// `attention_prefill_flash` path, against the f64 host reference, every element under
    /// [`flash_bound`].
    #[test]
    #[ignore = "requires a Vulkan GPU with f16 cooperative matrices"]
    fn attn_flash_few_rows_deep_matches_host_reference() {
        const NAME: &str = "attn_flash_few_rows_deep_matches_host_reference";
        let (plain, folded) = (backend(false), backend(true));
        if !crate::test_has_f16_coopmat(&plain, NAME) {
            return;
        }
        let mut worst = 0f64;
        for &(nh, nkv, hd) in SHAPES {
            for &rows in ROWS {
                for &kv_len in KV_LENS {
                    let tag = format!("rows={rows} kv={kv_len} nh={nh}/{nkv}");
                    let x = inputs(rows, kv_len, nh, nkv, hd);
                    let want = reference((&x.0, &x.1, &x.2), rows, kv_len, nh, nkv, hd);
                    let pick = expected_pick(&folded, rows, kv_len, nh, nkv);
                    assert_plan_matches_rule(pick, rows, nh, nkv, &tag);
                    for (be, pick) in [(&plain, Pick::Sg), (&folded, pick)] {
                        let run = run_flash(be, (&x.0, &x.1, &x.2), rows, kv_len, nh, nkv, hd);
                        assert_pick(&tag, &run, pick, rows, nh, nkv);
                        let (ratio, at) =
                            max_ratio(&run.out, &want.o, |e| flash_bound(&run, &want, e));
                        println!(
                            "{} {tag}: max |err|/bound {ratio:.3e} (element {at}, splits {})",
                            run.kernel, run.grid[1]
                        );
                        assert!(
                            ratio < 1.0,
                            "{} {tag}: element {at} is {ratio} of its bound: got {}, want {}",
                            run.kernel,
                            run.out[at],
                            want.o[at]
                        );
                        worst = worst.max(ratio);
                    }
                }
            }
        }
        println!("worst max |err|/bound over every case: {worst:.3e}");
    }

    /// Noisy inputs with no planted key: each flash build and the per-row split-K pass against the
    /// f64 reference, the pair under the pair bound, and the signed mean of `flash - per-row`
    /// within [`BIAS_SIGMAS`] standard errors of zero per case and pooled.
    #[test]
    #[ignore = "requires a Vulkan GPU with f16 cooperative matrices"]
    fn attn_flash_few_rows_matches_per_row_route_on_noisy_inputs() {
        const NAME: &str = "attn_flash_few_rows_matches_per_row_route_on_noisy_inputs";
        let (plain, folded) = (backend(false), backend(true));
        if !crate::test_has_f16_coopmat(&plain, NAME) {
            return;
        }
        let per_row = Route::PerRowBda;
        let (mut max_ref, mut max_pair, mut max_ulp) = (0f64, 0f64, 0u64);
        let (mut z_worst, mut z_sum, mut cases) = (0f64, 0f64, 0f64);
        let (mut errs_flash, mut errs_per_row) = (Vec::new(), Vec::new());
        // Collected, not asserted in the loop, so one run reports every biased case.
        let mut biased = Vec::new();
        for &(nh, nkv, hd) in SHAPES {
            for &rows in ROWS {
                for &kv_len in KV_LENS {
                    for &seed in PAIR_SEEDS {
                        let tag = format!("rows={rows} kv={kv_len} nh={nh}/{nkv} seed={seed}");
                        let x = noisy_inputs(rows, kv_len, nh, nkv, hd, seed);
                        let xs = (&x.0[..], &x.1[..], &x.2[..]);
                        let want = reference(xs, rows, kv_len, nh, nkv, hd);
                        let (got_p, dispatched) =
                            run_route(&plain, per_row, xs, rows, kv_len, nh, nkv, hd);
                        assert_pass1(per_row, &dispatched);
                        let pick = expected_pick(&folded, rows, kv_len, nh, nkv);
                        assert_plan_matches_rule(pick, rows, nh, nkv, &tag);
                        let err = |got: &[f32]| -> Vec<f64> {
                            got.iter()
                                .zip(&want.o)
                                .map(|(a, b)| f64::from(*a) - b)
                                .collect()
                        };
                        let b_p = bias(&err(&got_p), hd);
                        for (be, pick) in [(&plain, Pick::Sg), (&folded, pick)] {
                            let run = run_flash(be, xs, rows, kv_len, nh, nkv, hd);
                            assert_pick(&tag, &run, pick, rows, nh, nkv);
                            let (ratio_ref, at_ref) =
                                max_ratio(&run.out, &want.o, |e| flash_bound(&run, &want, e));
                            let pair_bound = |e: usize| {
                                flash_bound(&run, &want, e)
                                    + route_weight_err(per_row, kv_len, want.abs_sum[e])
                                    + want.score_sens[e]
                            };
                            let got_p64: Vec<f64> = got_p.iter().map(|&x| f64::from(x)).collect();
                            let (ratio_pair, at_pair) = max_ratio(&run.out, &got_p64, pair_bound);
                            for e in 0..run.out.len() {
                                if want.o[e].abs() >= ULP_FLOOR {
                                    max_ulp = max_ulp.max(ulp_distance(run.out[e], got_p[e]));
                                }
                            }
                            let diff: Vec<f64> = run
                                .out
                                .iter()
                                .zip(&got_p)
                                .map(|(a, b)| f64::from(*a) - f64::from(*b))
                                .collect();
                            let (b_d, b_f) = (bias(&diff, hd), bias(&err(&run.out), hd));
                            let z_d = z_score(b_d);
                            println!(
                                "{} {tag} splits={}: max |err|/bound {ratio_ref:.3e}, pair \
                                 {ratio_pair:.3e}; z(flash - per-row) {z_d:+.2}; mean error \
                                 against f64: flash {:+.3e} +- {:.1e}, per-row {:+.3e} +- {:.1e}",
                                run.kernel, run.grid[1], b_f.0, b_f.1, b_p.0, b_p.1
                            );
                            assert!(
                                ratio_ref < 1.0,
                                "{} {tag}: element {at_ref} is {ratio_ref} of its bound \
                                 {:e} against f64: got {}, want {}",
                                run.kernel,
                                flash_bound(&run, &want, at_ref),
                                run.out[at_ref],
                                want.o[at_ref]
                            );
                            assert!(
                                ratio_pair < 1.0,
                                "{} {tag}: element {at_pair} is {ratio_pair} of the pair \
                                 bound {:e} against the per-row pass: got {}, per-row {}",
                                run.kernel,
                                pair_bound(at_pair),
                                run.out[at_pair],
                                got_p[at_pair]
                            );
                            if z_d.abs() > BIAS_SIGMAS {
                                biased.push(format!(
                                    "{} {tag}: the mean of flash - per-row is {z_d:+.2} \
                                     standard errors from zero",
                                    run.kernel
                                ));
                            }
                            max_ref = max_ref.max(ratio_ref);
                            max_pair = max_pair.max(ratio_pair);
                            z_worst = z_worst.max(z_d.abs());
                            (z_sum, cases) = (z_sum + z_d, cases + 1.0);
                            errs_flash.push(b_f);
                            errs_per_row.push(b_p);
                        }
                    }
                }
            }
        }
        let z_pooled = z_sum / cases.sqrt();
        let (pf, pp) = (pool(&errs_flash), pool(&errs_per_row));
        println!(
            "worst over every case: max |err|/bound {max_ref:.3e}, pair {max_pair:.3e}, max ulp \
             distance to per-row {max_ulp} (outputs >= {ULP_FLOOR}), max |z| {z_worst:.2}"
        );
        println!(
            "pooled over {cases} cases: z(flash - per-row) {z_pooled:+.2}; mean error against \
             f64: flash {:+.3e} +- {:.1e}, per-row {:+.3e} +- {:.1e}",
            pf.0, pf.1, pp.0, pp.1
        );
        assert!(
            biased.is_empty(),
            "{} cases of {cases} are biased against the per-row pass:\n{}",
            biased.len(),
            biased.join("\n")
        );
        assert!(
            z_pooled.abs() <= BIAS_SIGMAS,
            "the flash builds differ from per-row by a bias: pooled z {z_pooled:+.2}"
        );
    }
}
