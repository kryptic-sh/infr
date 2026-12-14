//! Accuracy of the coopmat flash prefill at the few query rows (below `attn_flash.min_rows`'s
//! default) over a deep cache that a lowered `attn_flash.min_rows` and `attn_flash.min_head_rows`
//! would send it, where the defaults keep the per-row split-K pass (`attn_partial_bda`). Three
//! builds are covered, each by pinning the tuning that picks it (the admission thresholds are the
//! adapter's, not read at this level):
//!
//! - `attn_flash_sg` (`attn_flash.sg_rows` on, `attn_flash.gqa_fold` off);
//! - the GQA-folded `attn_flash_own_fold*` (`attn_flash.gqa_fold` on), at the cases
//!   `flash_fold_plan` folds: with `g = nh / nkv`, `rows * g` folded rows must fill a tile, so the
//!   `g = 2` shape folds from a few rows up and fewer rows stay on `attn_flash_sg`, and the `g = 4`
//!   shape folds from fewer;
//! - `attn_flash_warp_bm32` (`attn_flash.sg_rows` and `attn_flash.gqa_fold` off), the build AMD
//!   Windows RDNA4 reaches by default. Its P.V accumulate is the same one.
//!
//! The existing flash tests (`attention_prefill_flash_gqa_fold_matches_cpu`,
//! `attn_flash_sg_matches_warp_bitwise`) start at larger row counts than these.
//!
//! # Status on RDNA4
//!
//! `attn_flash_few_rows_matches_per_row_route_on_noisy_inputs` is red on RDNA4 today. The cause is
//! the hardware's accumulate rounding: the coopmat accumulate rounds toward minus infinity
//! (`B-RDNA4-COOPMAT-ACCUM`), so the P.V sum is biased low, one-signed, and the signed mean of
//! `flash - per-row` is far from zero. The figures are in that backlog entry. The test is the
//! gate for the `attn_flash.fresh_acc` variant, still to come, and goes green when the accumulate
//! stops growing a one-signed bias with the keys of a split; that slice updates `expected_pick`
//! and `assert_pick` to the variant's kernel names, which are literal here for the unfolded
//! builds. The other test, and the second bias check of the noisy one, pass today.
//!
//! # The bound
//!
//! An output is `N / l`: `N = sum_j p_j v_j` over the keys, `l = sum_j p_j`, `p_j = exp(s_j - m)`.
//! The flash kernels differ from the per-row pass in ways that add up (`A = sum_j w_j |v_j|` with
//! `w_j = p_j / l`, as in `attn_mrows_tests::pair_bound`):
//!
//! - **`P` is rounded to f16** before `P.V` (`FLASH_P_STORE` casts to `float16_t`), while `l` sums
//!   the f32 `P`. Rounding a normal `p_j` to nearest moves it by a relative `2^-11` at most, so `N`
//!   moves by `2^-11 A` ([`f16_unit_roundoff`]). Below the f16 normal range the absolute error is
//!   at most half the subnormal spacing, `2^-25`, per key ([`f16_subnormal_err`]); in output units
//!   that is `2^-25 sum_j |v_j| / l`, which `Reference::abs_v_per_l` carries. The model assumes
//!   the conversion rounds to nearest even (a round toward zero would be one-signed and twice as
//!   large) and that subnormal f16 values are preserved, not flushed; a device that does neither
//!   fails this test and the assumption is what to look at first.
//! - **O is accumulated in f32 across every key of a split**, in coopmat accumulators: one add per
//!   key at worst (`ksplit` of them), the `O *= correction` multiply once per `FLASH_KV_TILE`-key
//!   block, and that block's `exp` (`EXP_BASE_ULPS` of its own; the `2 |x|` part of the `exp`
//!   allowance, summed along the chain of maxima, is inside `EXP_ULPS`). The combine then adds
//!   `n_splits` terms (`attn_flash_combine`).
//! - **The accumulate may round toward minus infinity**, as on RDNA4. A directed round is off by
//!   up to one ulp where rounding to nearest is off by half of one, so every depth counts twice:
//!   `gamma(2 d)`, [`DIRECTED`]. The score `Q.K^T` is a coopmat accumulate over the head dim too,
//!   so its error is twice the per-row pass's (`2 S`).
//! - **The sums run over different chunks**: the split-K ranges of the flash policy, read off the
//!   dispatched grid, against the per-row pass's own chunking.
//!
//! A directed round makes the error one-signed, so it does not average out over the keys the way
//! rounding to nearest does. The elementwise bound allows it; two signed-mean checks look at it.
//! The first is the gate above: the mean of `flash - per-row` within [`case_sigmas`] standard
//! errors of zero. The second is green on RDNA4 today: the mean error against f64 is at most
//! [`accumulate_term`] plus [`case_sigmas`] standard errors for the zero-mean f16 rounding of `P`.
//! That term is `A gamma(2 d)` on `N` only, since `l` is a plain f32 sum and does not carry the
//! directed round; its depth `d` also counts the `exp` and division allowances (`EXP_ULPS`),
//! which are not one-signed, so it is a generous limit on the accumulate's own bias. It sees a
//! scale error of the output only above that term: a smaller one passes it, and the elementwise
//! bound, which is wider.
//!
//! The per-case checks are many tests of one hypothesis, so their threshold is not a fixed
//! number of standard errors: [`case_sigmas`] raises it with the case count (a Bonferroni bound
//! from the Gaussian tail, [`FAMILY_ALPHA`] over the cases of a build), so a correct build is not
//! flagged by the sheer number of cases. The pooled z is one test per build and keeps
//! [`BIAS_SIGMAS`].
//!
//! # The tests
//!
//! The first plants a dominant key per row (`attn_mrows_tests::inputs`), so a mask one position
//! off, a scale off or a wrong head mapping moves the output by far more than the bound, and holds
//! each flash build to the f64 host reference. The second runs noisy inputs, with softmax weights
//! spread as a trained model's are, through each flash build and the per-row pass, and holds each
//! to the f64 reference and the pair to the pair bound, then checks the two signed means above per
//! case and the first pooled over the cases of one build. The pooled z is per build because the
//! builds see the same inputs and the same per-row run, so their z values are the same
//! measurement and pooling them would count it once per build. The cases of one build draw
//! independent inputs, each case's stream seeded from the seed, shape, rows and depth together
//! ([`case_seed`]; `noisy_inputs` seeded by the seed alone reads shifted slices of one stream),
//! so they pool as independent z scores (their sum over the square root of their number). The
//! warp build runs the same inputs as the subgroup-row one and, in this test, is held to its bits
//! instead; in the planted test it keeps its own bound check. A single wrong non-dominant key is
//! below the second test's bound by design (one key's weight is of order one over the keys); the
//! first test is the one that sees a shifted mask, the second the one that sees a drifting sum.
#[cfg(test)]
mod tests {
    use crate::attn_mrows_tests::tests::{
        assert_pass1, bias, gamma, inputs, noisy_inputs, pool, reference, route_weight_err,
        run_route, ulp_distance, upload_f16, z_score, Reference, Route, BIAS_SIGMAS, EXP_BASE_ULPS,
        EXP_ULPS, PAIR_SEEDS, ULP_FLOOR,
    };
    use crate::recorder::{
        capture_test_grids, flash_bm, flash_fold_plan, FlashStage, FLASH_KV_TILE,
    };
    use crate::tuning::ATTN_PREFILL_MAX_SPLITS;
    use crate::VulkanBackend;
    use infr_core::backend::{Backend, BufferUsage};

    /// `(nh, nkv, hd)`: Qwen3-1.7B's and 8B's (g = 2 and g = 4). The coopmat flash builds are
    /// hd 128 only.
    const SHAPES: &[(usize, usize, usize)] = &[(16, 8, 128), (32, 8, 128)];
    /// Query rows below `attn_flash.min_rows`'s default, where the defaults keep the per-row pass.
    const ROWS: &[usize] = &[2, 3, 4, 5, 6, 7];
    /// Cache depths above `attn_flash.min_kv_deep`'s default, off the `FLASH_KV_TILE` grid and the
    /// rows-batched chunk (`ATTN_MROWS_CHUNK`); the second is the deep gate's prompt length.
    const KV_LENS: &[usize] = &[8192 + 77, 16384 + 65];

    /// f16's unit roundoff, `2^-11`: the relative error of rounding a normal `P` to f16.
    fn f16_unit_roundoff() -> f64 {
        2f64.powi(-11)
    }

    /// Half f16's subnormal spacing, `2^-25`: the absolute error of rounding a `P` below the
    /// normal range.
    fn f16_subnormal_err() -> f64 {
        2f64.powi(-25)
    }

    /// The probability a correct build is flagged by any of its per-case checks: [`case_sigmas`]
    /// spreads it over the cases.
    const FAMILY_ALPHA: f64 = 1e-3;

    /// The per-case threshold, in standard errors, for a build with `cases` cases. A two-sided
    /// Gaussian tail is `erfc(t / sqrt 2) <= exp(-t^2 / 2)`, so `t = sqrt(2 ln(cases / alpha))`
    /// keeps the chance that a correct build exceeds it in any case under [`FAMILY_ALPHA`]
    /// (Bonferroni over the cases). The bound treats `z_score` as Gaussian, but it is a
    /// t-statistic over the (row, head) groups of a case, and the groups of the smallest cases
    /// are few enough that its tails run heavier than the Gaussian's: those cases spend more than
    /// their share of the budget. The family rate stays under [`FAMILY_ALPHA`] because the larger
    /// cases, whose t is close to Gaussian, sit far under theirs. No t quantile is computed here.
    fn case_sigmas(cases: usize) -> f64 {
        (2.0 * (cases as f64 / FAMILY_ALPHA).ln()).sqrt()
    }

    /// The seed of one case's input stream: the seed, shape, rows and depth mixed together, so
    /// cases do not read shifted slices of one stream (`noisy_inputs` is seeded by `seed` alone).
    fn case_seed(seed: u64, nh: usize, nkv: usize, rows: usize, kv_len: usize) -> u64 {
        [nh, nkv, rows, kv_len].into_iter().fold(seed, |mixed, v| {
            rngr::SplitMix64::new(mixed ^ v as u64).next_u64()
        })
    }

    /// A directed round is off by up to an ulp where rounding to nearest is off by half of one.
    const DIRECTED: usize = 2;
    /// Keys one `O += P.V` step of the flash kernels covers; their `BN`.
    const KV_BLOCK: usize = FLASH_KV_TILE;

    /// Which flash build a backend's tuning is meant to reach.
    #[derive(Clone, Copy, Debug, PartialEq)]
    enum Kind {
        Sg,
        Fold,
        Warp,
    }

    /// The build and grid a call is expected to dispatch.
    #[derive(Clone, Copy, Debug, PartialEq)]
    enum Pick {
        Sg,
        /// `attn_flash_own` folded at this tile, with this many splits.
        Fold(u32, u32),
        /// `attn_flash_warp` at this tile.
        Warp(u32),
    }

    impl Pick {
        fn kind(self) -> Kind {
            match self {
                Pick::Sg => Kind::Sg,
                Pick::Fold(..) => Kind::Fold,
                Pick::Warp(_) => Kind::Warp,
            }
        }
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

    /// A backend whose pinned tuning is the one that picks `kind`; every other route to a
    /// different build is pinned off, so the pick does not depend on the device's table.
    fn backend(kind: Kind) -> VulkanBackend {
        let mut cfg = crate::test_config();
        let pins = [
            ("attn_flash.sg_rows", kind != Kind::Warp),
            ("attn_flash.gqa_fold", kind == Kind::Fold),
            ("attn_flash.row_own", false),
            ("attn_flash.coopmat2", false),
            ("attn_flash.warp", true),
        ];
        for (key, on) in pins {
            cfg.kernels
                .vulkan
                .tune
                .pin(key, if on { "true" } else { "false" });
        }
        VulkanBackend::new_with(std::sync::Arc::new(cfg)).unwrap()
    }

    /// The build `attention_prefill_flash` picks for a call on `be`, from its tuning: the fold's
    /// plan where it applies, else the subgroup-row build or the warp build at `flash_bm`'s tile.
    fn expected_pick(
        be: &VulkanBackend,
        rows: usize,
        kv_len: usize,
        nh: usize,
        nkv: usize,
    ) -> Pick {
        let t = be.tuning();
        if let Some((bm, splits)) = flash_fold_plan(
            t,
            be.max_shared_memory_bytes(),
            be.caps().compute_units,
            rows,
            nh,
            nkv,
            kv_len,
        ) {
            Pick::Fold(bm, splits)
        } else if t.flash_sg_rows {
            Pick::Sg
        } else {
            Pick::Warp(flash_bm(
                be.max_shared_memory_bytes(),
                rows,
                t.flash_force_bm32,
                t.flash_row_own,
            ))
        }
    }

    /// The split count the unfolded policy gives a call, from the plain grid
    /// `attention_prefill_flash` sizes it by.
    fn policy_splits(be: &VulkanBackend, rows: usize, kv_len: usize, nh: usize) -> u32 {
        let base_wg = (rows.div_ceil(64) * nh) as u32;
        be.tuning().flash.count(base_wg, kv_len as u32)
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

    /// The dispatched kernel, grid and split count are the pick's: the fold's plan, or the
    /// unfolded policy's count for the other two builds.
    fn assert_pick(
        label: &str,
        be: &VulkanBackend,
        run: &FlashRun,
        pick: Pick,
        shape: (usize, usize, usize, usize),
    ) {
        let (rows, kv_len, nh, nkv) = shape;
        let mpad = rows.div_ceil(64) * 64;
        let (name, groups, splits) = match pick {
            Pick::Sg => (
                "attn_flash_sg",
                mpad / 64 * nh,
                policy_splits(be, rows, kv_len, nh),
            ),
            Pick::Fold(bm, splits) => (
                crate::gemm::attn_flash_own_fold_spv(bm).0,
                rows.div_ceil(bm as usize / (nh / nkv)) * nkv,
                splits,
            ),
            Pick::Warp(bm) => (
                if bm == 32 {
                    "attn_flash_warp_bm32"
                } else {
                    "attn_flash_warp"
                },
                mpad / bm as usize * nh,
                policy_splits(be, rows, kv_len, nh),
            ),
        };
        assert_eq!(
            (run.kernel, run.grid),
            (name, [groups as u32, splits, 1]),
            "{label}: dispatched kernel and grid, expected {pick:?}"
        );
    }

    /// `A gamma(2 d)` for element `e`: a flash build's accumulate error in `N` (the directed round
    /// of the P.V sum, which `l` does not carry), with `d` the depth the module doc derives from
    /// the dispatch's `ksplit` and `n_splits`. The depth also counts the `exp` allowances, so the
    /// term is a limit on the accumulate's bias that is looser than the bias itself.
    fn accumulate_term(run: &FlashRun, r: &Reference, e: usize) -> f64 {
        let n_splits = run.grid[1] as usize;
        let blocks = run.ksplit / KV_BLOCK;
        let depth = run.ksplit + blocks * (1 + EXP_BASE_ULPS) + n_splits + EXP_ULPS;
        r.abs_sum[e] * gamma(DIRECTED * depth)
    }

    /// The most element `e` of a flash build's output can differ from the exact result, in the
    /// terms the module doc derives: `N` and `l` each carry the accumulate term, and the f16
    /// rounding of `P` and the score add to it.
    fn flash_bound(run: &FlashRun, r: &Reference, e: usize) -> f64 {
        let accumulate = 2.0 * accumulate_term(run, r, e);
        let p_rounding =
            f16_unit_roundoff() * r.abs_sum[e] + f16_subnormal_err() * r.abs_v_per_l[e];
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

    /// The flash builds under test, each on a backend pinned to reach it.
    fn builds() -> [(Kind, VulkanBackend); 3] {
        [Kind::Sg, Kind::Fold, Kind::Warp].map(|k| (k, backend(k)))
    }

    /// Whether `be`'s build `kind` runs the case: the fold build only where the plan folds, so a
    /// case that falls back to `attn_flash_sg` is not run twice. Every build is checked to take the
    /// pick its pins promise.
    fn case_pick(
        kind: Kind,
        be: &VulkanBackend,
        (rows, kv_len, nh, nkv): (usize, usize, usize, usize),
    ) -> Option<Pick> {
        let pick = expected_pick(be, rows, kv_len, nh, nkv);
        match (kind, pick.kind()) {
            (Kind::Fold, Kind::Sg) => None,
            (want, got) => {
                assert_eq!(
                    got, want,
                    "rows={rows} kv={kv_len} nh={nh}/{nkv}: the pinned tuning"
                );
                Some(pick)
            }
        }
    }

    /// Planted dominant keys (`attn_mrows_tests::inputs`): each flash build, on the bound
    /// `attention_prefill_flash` path, against the f64 host reference, every element under
    /// [`flash_bound`].
    #[test]
    #[ignore = "requires a Vulkan GPU with f16 cooperative matrices"]
    fn attn_flash_few_rows_deep_matches_host_reference() {
        const NAME: &str = "attn_flash_few_rows_deep_matches_host_reference";
        let builds = builds();
        if !crate::test_has_f16_coopmat(&builds[0].1, NAME) {
            return;
        }
        let mut worst = [0f64; 3];
        let mut ran = [0usize; 3];
        for &(nh, nkv, hd) in SHAPES {
            for &rows in ROWS {
                for &kv_len in KV_LENS {
                    let tag = format!("rows={rows} kv={kv_len} nh={nh}/{nkv}");
                    let x = inputs(rows, kv_len, nh, nkv, hd);
                    let want = reference((&x.0, &x.1, &x.2), rows, kv_len, nh, nkv, hd);
                    for (b, (kind, be)) in builds.iter().enumerate() {
                        let Some(pick) = case_pick(*kind, be, (rows, kv_len, nh, nkv)) else {
                            continue;
                        };
                        let run = run_flash(be, (&x.0, &x.1, &x.2), rows, kv_len, nh, nkv, hd);
                        assert_pick(&tag, be, &run, pick, (rows, kv_len, nh, nkv));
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
                        worst[b] = worst[b].max(ratio);
                        ran[b] += 1;
                    }
                }
            }
        }
        for (b, (kind, _)) in builds.iter().enumerate() {
            assert!(ran[b] > 0, "{kind:?}: no case ran");
            println!(
                "{kind:?}: worst max |err|/bound {:.3e} over {} cases",
                worst[b], ran[b]
            );
        }
    }

    /// What one build's cases add up to.
    #[derive(Default)]
    struct BuildStats {
        z_sum: f64,
        z_worst: f64,
        cases: f64,
        errs_flash: Vec<(f64, f64)>,
        errs_per_row: Vec<(f64, f64)>,
        biased: Vec<String>,
    }

    /// Noisy inputs with no planted key: each flash build and the per-row split-K pass against the
    /// f64 reference, the pair under the pair bound, and two signed-mean checks per case (see the
    /// module doc): `flash - per-row` within [`case_sigmas`] standard errors of zero per case and
    /// [`BIAS_SIGMAS`] pooled per build, and the mean error against f64 within the accumulate
    /// term. The warp build is held to the subgroup-row build's bits, and so to its checks, and
    /// has no pooled z of its own.
    #[test]
    #[ignore = "requires a Vulkan GPU with f16 cooperative matrices"]
    fn attn_flash_few_rows_matches_per_row_route_on_noisy_inputs() {
        const NAME: &str = "attn_flash_few_rows_matches_per_row_route_on_noisy_inputs";
        let builds = builds();
        if !crate::test_has_f16_coopmat(&builds[0].1, NAME) {
            return;
        }
        let per_row = Route::PerRowBda;
        let sigmas = case_sigmas(SHAPES.len() * ROWS.len() * KV_LENS.len() * PAIR_SEEDS.len());
        let mut warp_identical = 0usize;
        let (mut max_ref, mut max_pair, mut max_ulp) = (0f64, 0f64, 0u64);
        let mut stats: Vec<BuildStats> = builds.iter().map(|_| BuildStats::default()).collect();
        for &(nh, nkv, hd) in SHAPES {
            for &rows in ROWS {
                for &kv_len in KV_LENS {
                    for &seed in PAIR_SEEDS {
                        let tag = format!("rows={rows} kv={kv_len} nh={nh}/{nkv} seed={seed}");
                        let x = noisy_inputs(
                            rows,
                            kv_len,
                            nh,
                            nkv,
                            hd,
                            case_seed(seed, nh, nkv, rows, kv_len),
                        );
                        let xs = (&x.0[..], &x.1[..], &x.2[..]);
                        let want = reference(xs, rows, kv_len, nh, nkv, hd);
                        let (got_p, dispatched) =
                            run_route(&builds[0].1, per_row, xs, rows, kv_len, nh, nkv, hd);
                        assert_pass1(per_row, &dispatched);
                        let got_p64: Vec<f64> = got_p.iter().map(|&x| f64::from(x)).collect();
                        let err = |got: &[f32]| -> Vec<f64> {
                            got.iter()
                                .zip(&want.o)
                                .map(|(a, b)| f64::from(*a) - b)
                                .collect()
                        };
                        let b_p = bias(&err(&got_p), hd);
                        let mut sg_out: Option<Vec<f32>> = None;
                        for ((kind, be), st) in builds.iter().zip(&mut stats) {
                            let Some(pick) = case_pick(*kind, be, (rows, kv_len, nh, nkv)) else {
                                continue;
                            };
                            let run = run_flash(be, xs, rows, kv_len, nh, nkv, hd);
                            assert_pick(&tag, be, &run, pick, (rows, kv_len, nh, nkv));
                            match kind {
                                Kind::Sg => sg_out = Some(run.out.clone()),
                                Kind::Warp => {
                                    let sg = sg_out.as_ref().expect("the sg build runs first");
                                    let bits = |v: &[f32]| {
                                        v.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
                                    };
                                    assert_eq!(
                                        bits(&run.out),
                                        bits(sg),
                                        "{} {tag}: the warp output differs from attn_flash_sg's",
                                        run.kernel
                                    );
                                    warp_identical += 1;
                                    continue;
                                }
                                Kind::Fold => {}
                            }
                            let (ratio_ref, at_ref) =
                                max_ratio(&run.out, &want.o, |e| flash_bound(&run, &want, e));
                            let pair_bound = |e: usize| {
                                flash_bound(&run, &want, e)
                                    + route_weight_err(per_row, kv_len, want.abs_sum[e])
                                    + want.score_sens[e]
                            };
                            let (ratio_pair, at_pair) = max_ratio(&run.out, &got_p64, pair_bound);
                            for e in 0..run.out.len() {
                                if want.o[e].abs() >= ULP_FLOOR {
                                    max_ulp = max_ulp.max(ulp_distance(run.out[e], got_p[e]));
                                }
                            }
                            let diff: Vec<f64> = run
                                .out
                                .iter()
                                .zip(&got_p64)
                                .map(|(a, b)| f64::from(*a) - b)
                                .collect();
                            let (b_d, b_f) = (bias(&diff, hd), bias(&err(&run.out), hd));
                            let z_d = z_score(b_d);
                            // The accumulate term, averaged like the mean it limits.
                            let limit = (0..run.out.len())
                                .map(|e| accumulate_term(&run, &want, e))
                                .sum::<f64>()
                                / run.out.len() as f64;
                            println!(
                                "{} {tag} splits={}: max |err|/bound {ratio_ref:.3e}, pair \
                                 {ratio_pair:.3e}; z(flash - per-row) {z_d:+.2}; mean error \
                                 against f64: flash {:+.3e} +- {:.1e} (limit {limit:.1e}), \
                                 per-row {:+.3e} +- {:.1e}",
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
                            assert!(
                                b_f.0.abs() <= limit + sigmas * b_f.1,
                                "{} {tag}: the mean error against f64 is {:+.3e}, past the \
                                 accumulate term {limit:.3e} plus {sigmas:.2} standard errors \
                                 of {:.1e}",
                                run.kernel,
                                b_f.0,
                                b_f.1
                            );
                            if z_d.abs() > sigmas {
                                st.biased.push(format!(
                                    "{} {tag}: the mean of flash - per-row is {z_d:+.2} \
                                     standard errors from zero",
                                    run.kernel
                                ));
                            }
                            max_ref = max_ref.max(ratio_ref);
                            max_pair = max_pair.max(ratio_pair);
                            st.z_worst = st.z_worst.max(z_d.abs());
                            (st.z_sum, st.cases) = (st.z_sum + z_d, st.cases + 1.0);
                            st.errs_flash.push(b_f);
                            st.errs_per_row.push(b_p);
                        }
                    }
                }
            }
        }
        println!(
            "worst over every case: max |err|/bound {max_ref:.3e}, pair {max_pair:.3e}, max ulp \
             distance to per-row {max_ulp} (outputs >= {ULP_FLOOR})"
        );
        assert!(warp_identical > 0, "no warp case ran");
        println!("Warp: bit-identical to Sg on all {warp_identical} cases it ran");
        let mut failures = Vec::new();
        for ((kind, _), st) in builds.iter().zip(&stats) {
            if *kind == Kind::Warp {
                continue;
            }
            assert!(st.cases > 0.0, "{kind:?}: no case ran");
            let z_pooled = st.z_sum / st.cases.sqrt();
            let (pf, pp) = (pool(&st.errs_flash), pool(&st.errs_per_row));
            println!(
                "{kind:?}, pooled over {} cases: z(flash - per-row) {z_pooled:+.2}, max |z| \
                 {:.2}; mean error against f64: flash {:+.3e} +- {:.1e}, per-row {:+.3e} +- {:.1e}",
                st.cases, st.z_worst, pf.0, pf.1, pp.0, pp.1
            );
            if !st.biased.is_empty() {
                failures.push(format!(
                    "{kind:?}: {} of {} cases are biased against the per-row pass:\n{}",
                    st.biased.len(),
                    st.cases,
                    st.biased.join("\n")
                ));
            }
            if z_pooled.abs() > BIAS_SIGMAS {
                failures.push(format!(
                    "{kind:?}: the flash build differs from per-row by a bias: pooled z \
                     {z_pooled:+.2}"
                ));
            }
        }
        assert!(failures.is_empty(), "{}", failures.join("\n"));
    }
}
