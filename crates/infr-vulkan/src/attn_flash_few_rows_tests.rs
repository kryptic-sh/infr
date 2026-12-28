//! Accuracy of the coopmat flash prefill at the few query rows (below `attn_flash.min_rows`'s
//! default) over a deep cache that a lowered `attn_flash.min_rows` and `attn_flash.min_head_rows`
//! would send it, where the defaults keep the per-row split-K pass (`attn_partial_bda`). Three
//! builds are covered, each by pinning the tuning that picks it (the admission thresholds are the
//! adapter's, not read at this level), plain and as its `attn_flash.fresh_acc` twin (`_fa`):
//!
//! - `attn_flash_sg` (`attn_flash.sg_rows` on, `attn_flash.gqa_fold` off), the default on RDNA4
//!   under RADV;
//! - the GQA-folded `attn_flash_own_fold*` (`attn_flash.gqa_fold` on), at the cases
//!   `flash_fold_plan` folds: with `g = nh / nkv`, `rows * g` folded rows must fill a tile, so
//!   the `g = 2` shape folds from a few rows up and fewer rows stay on `attn_flash_sg`, and the
//!   `g = 4` shape folds from fewer;
//! - `attn_flash_warp_bm32` (`attn_flash.sg_rows` and `attn_flash.gqa_fold` off), the build AMD
//!   Windows RDNA4 reaches by default. Its P.V accumulate is the same one.
//!
//! The existing flash tests (`attention_prefill_flash_gqa_fold_matches_cpu`,
//! `attn_flash_sg_matches_warp_bitwise`) start at larger row counts than these.
//!
//! # The fresh-accumulator builds
//!
//! The coopmat accumulate rounds toward minus infinity on RDNA4
//! (docs/backlog/rdna4-coopmat-accumulate.md), so a P.V sum carried in the accumulators across
//! every block of a split is biased low, one-signed, and the signed mean of `flash - per-row` is
//! far from zero. `attn_flash.fresh_acc` takes the `_fa` builds, in which each block's P.V sums in
//! a zeroed tile added into O in f32. The plain builds' bias then grows with the keys a split
//! covers; a twin's tile run is one block long, but each block's one-signed rounding still adds
//! across the blocks, so a residual remains. It is small against the plain bias and not zero, and
//! the data are in that item.
//!
//! Both accumulates run in every test here. The elementwise bounds, the pair bound and the f64
//! mean check are asserted for all of them. The noisy-inputs test
//! (`attn_flash_few_rows_matches_per_row_route_on_noisy_inputs`) adds, per cache depth, three
//! things about the signed mean (see "The signed means"): the `_fa` builds' guard against gross
//! failure, the twin-below-plain gate where the plain bias is resolved, and the zero-null z of
//! every build, printed as information.
//! `attn_flash_few_rows_bias_by_split_count` is the diagnostic that pins the split count and holds
//! the guard at each.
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
//! # The signed means
//!
//! A directed round makes the error one-signed, so it does not average out over the keys the way
//! rounding to nearest does. The elementwise bound allows it. Four things look at it:
//!
//! 1. **The mean error against f64** is at most [`accumulate_term`] plus [`case_sigmas`] standard
//!    errors for the zero-mean f16 rounding of `P`, per case, for every build. This is a limit on
//!    the bias, so the term is `A gamma(2 d)` on `N` only: `l` is a plain f32 sum that rounds to
//!    nearest and carries no directed round. The depth `d` also counts the `exp` and division
//!    allowances (`EXP_ULPS`), which are not one-signed, so it is a generous limit.
//! 2. **The guard** (the `_fa` builds): `|mean(flash - per-row)|` at most [`signed_mean_term`]
//!    plus [`case_sigmas`] standard errors per case and [`BIAS_SIGMAS`] pooled per build and
//!    depth. The term is derived from the twin's structure ([`fresh_accumulate_term`]), and it
//!    is a worst case over the signs of the products, so unlike check 1 it doubles the
//!    accumulate term for `l`, as [`flash_bound`] does. It is wide: it does not resolve the
//!    twin's residual, and the plain builds' bias passes it too. It catches a gross failure of
//!    the twin (a scale or accumulate broken by about its own size), nothing finer.
//! 3. **The twin-below-plain gate** ([`bias_gate`]): where the plain build's mean error against
//!    f64, pooled per depth, is past [`BIAS_SIGMAS`] standard errors of zero, the twin's `|mean|`
//!    plus [`BIAS_SIGMAS`] times both standard errors must be under the plain `|mean|`. Where the
//!    plain bias is not resolved (a device that rounds to nearest) it is printed, not asserted,
//!    and on RDNA4 every cell must have been asserted, so a skip cannot turn the gate off there.
//! 4. **The zero-null z** of `flash - per-row`, every build, printed as information. The twin's
//!    residual is real, so a zero-null assertion would fail it with more cases and no code change.
//!
//! The blind spot: the guard is wide and the gate compares with the plain level, so a partly
//! broken twin whose residual lands between the twin's own and the plain level (a tile reset only
//! every few blocks, say) passes both. The twin's residual itself is characterised by the
//! printed values and docs/testing/gpu-tolerance/findings.md, "The RDNA4 cooperative-matrix accumulate",
//! which holds the figures, not asserted.
//!
//! The per-case checks are many tests of one hypothesis, so their threshold is not a fixed
//! number of standard errors: [`case_sigmas`] raises it with the case count (a Bonferroni bound
//! from the Gaussian tail, [`FAMILY_ALPHA`] over the cases of a build), so a correct build is not
//! flagged by the sheer number of cases. The pooled checks are one test per build and depth and
//! keep [`BIAS_SIGMAS`].
//!
//! # The tests
//!
//! The first plants a dominant key per row (`attn_mrows_tests::inputs`), so a mask one position
//! off, a scale off or a wrong head mapping moves the output by far more than the bound, and holds
//! each flash build to the f64 host reference. The second runs noisy inputs, with softmax weights
//! spread as a trained model's are, through each flash build and the per-row pass, and holds each
//! to the f64 reference and the pair to the pair bound, then runs the signed-mean checks above.
//! The pooled checks are per build and depth because the builds see the same inputs and the same
//! per-row run, so their statistics are the same measurement and pooling them would count it once
//! per build. The cases of one build draw independent inputs, each case's stream seeded from the
//! seed, shape, rows and depth together ([`case_seed`]; `noisy_inputs` seeded by the seed alone
//! reads shifted slices of one stream), so they pool as independent z scores (their sum over the
//! square root of their number). The warp build runs the same inputs as the subgroup-row one and,
//! in this test, is held to its bits instead; in the planted test it keeps its own bound check. A
//! single wrong non-dominant key is below the second test's bound by design (one key's weight is of
//! order one over the keys); the first test is the one that sees a shifted mask, the second the one
//! that sees a drifting sum.
#[cfg(test)]
mod tests {
    use crate::VulkanBackend;
    use crate::attn_mrows_tests::tests::{
        Against, BIAS_SIGMAS, Case, EXP_BASE_ULPS, EXP_ULPS, PAIR_SEEDS, Reference, Route,
        ULP_FLOOR, assert_pass1, bias, gamma, inputs, noisy_inputs, pool, reference,
        route_weight_err, run_route, ulp_distance, upload_f16, z_score,
    };
    use crate::kernel_precision::CoopmatUnit;
    use crate::recorder::{
        FLASH_KV_TILE, FlashStage, capture_test_grids, flash_bm, flash_fold_plan, flash_kernel_name,
    };
    use crate::tuning::ATTN_PREFILL_MAX_SPLITS;
    use infr_core::backend::{Backend, BufferUsage};
    use std::collections::BTreeMap;

    /// `(nh, nkv, hd)`: Qwen3-1.7B's and 8B's (g = 2 and g = 4). The coopmat flash builds are
    /// hd 128 only.
    const SHAPES: &[(usize, usize, usize)] = &[(16, 8, 128), (32, 8, 128)];
    /// Query rows below `attn_flash.min_rows`'s default, where the defaults keep the per-row pass.
    const ROWS: &[usize] = &[2, 3, 4, 5, 6, 7];
    /// Cache depths above `attn_flash.min_kv_deep`'s default, off the `FLASH_KV_TILE` grid and the
    /// rows-batched chunk (`ATTN_MROWS_CHUNK`); the second is the deep gate's prompt length and
    /// the third twice its depth.
    const KV_LENS: &[usize] = &[8192 + 77, 16384 + 65, 32768 + 65];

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
                Self::Sg => Kind::Sg,
                Self::Fold(..) => Kind::Fold,
                Self::Warp(_) => Kind::Warp,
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

    /// A backend whose pinned tuning is the one that picks `kind`, with `attn_flash.fresh_acc` at
    /// `fresh`; every other route to a different build is pinned off, so the pick does not
    /// depend on the device's table. `extra` pins further keys (the split count, say).
    fn backend(kind: Kind, fresh: bool, extra: &[(&str, &str)]) -> VulkanBackend {
        let mut cfg = crate::test_config();
        let pins = [
            ("attn_flash.fresh_acc", fresh),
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
        for &(key, value) in extra {
            cfg.kernels.vulkan.tune.pin(key, value);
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
        let (plain, groups, splits) = match pick {
            Pick::Sg => (
                "attn_flash_sg",
                mpad / 64 * nh,
                policy_splits(be, rows, kv_len, nh),
            ),
            Pick::Fold(bm, splits) => (
                crate::kernels::attn_flash_own_fold_spv(bm).0,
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
        let name = flash_kernel_name(be.tuning(), plain);
        assert_eq!(
            name.ends_with("_fa"),
            be.tuning().flash_fresh_acc,
            "{label}: the fresh-accumulator pin did not route {plain} to its twin"
        );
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

    /// Keys one MMA step of the flash kernels sums into a tile: the `16` of their `16x16x16`
    /// fragments.
    const MMA_STEP_KEYS: usize = 16;
    /// MMA steps one block's P.V takes: a block's tile is a chain of this many accumulates.
    const MMA_STEPS_PER_BLOCK: usize = KV_BLOCK / MMA_STEP_KEYS;
    /// f32 adds of a block's tile into the running O in an `_fa` build: one a block.
    const TILE_ADDS_PER_BLOCK: usize = 1;

    /// The `attn_flash.fresh_acc` twin's counterpart of [`accumulate_term`]: `A gamma(2 d)` on
    /// `N`, with `d` built from the twin's own structure, step by step (`A = sum_j w_j |v_j|` over
    /// a row's keys, `blocks = ksplit / KV_BLOCK` the blocks of a split):
    ///
    /// 1. A block's tile `t_b` starts at zero and sums [`MMA_STEPS_PER_BLOCK`] MMA steps of
    ///    [`MMA_STEP_KEYS`] products, so the directed round covers `MMA_STEPS_PER_BLOCK *
    ///    MMA_STEP_KEYS = KV_BLOCK` keys. Counting one directed add a key, as [`accumulate_term`]
    ///    does, `t_b` carries a relative error of at most `gamma(DIRECTED * KV_BLOCK)` of its own
    ///    `A_b = sum_(j in b) w_j |v_j|`. The blocks partition the keys, and a later block's
    ///    correction only shrinks an earlier one's contribution, so `sum_b A_b <= A`: all the
    ///    tiles together carry at most `gamma(DIRECTED * KV_BLOCK) A`, where the plain build's
    ///    chain, over `ksplit` keys against the running O, carries `gamma(DIRECTED * ksplit) A`.
    /// 2. Each tile is added into O with an f32 add that rounds to nearest, [`TILE_ADDS_PER_BLOCK`]
    ///    a block, `blocks` in all. They are not one-signed; they are counted into the depth, as
    ///    the plain term counts its non-directed terms, so the term stays a limit and not a fit.
    /// 3. The per-block correction multiply and `exp`: `blocks * (1 + EXP_BASE_ULPS)`, as in
    ///    [`accumulate_term`].
    /// 4. The combine: `n_splits` adds and `EXP_ULPS` for the `exp` and the division, as in
    ///    [`accumulate_term`].
    ///
    /// `d = KV_BLOCK + blocks * (TILE_ADDS_PER_BLOCK + 1 + EXP_BASE_ULPS) + n_splits + EXP_ULPS`.
    ///
    /// Not covered here, and added by [`signed_mean_term`]: the score accumulate (`score_sens`, as
    /// in [`flash_bound`], and the per-row pass's own, as in `pair_bound`) and `l`'s own chain (`N`
    /// and `l` each carry the accumulate term, so the sum counts it twice, as `flash_bound` does).
    /// The f16 rounding of `P` rounds to nearest and is left to the standard-error term. The result
    /// is a worst case over the signs of the products, not a prediction: it holds for every split
    /// count (`ksplit` enters through `blocks` alone), and it is wide against both the measured
    /// residual and the plain builds' bias (docs/backlog/rdna4-coopmat-accumulate.md).
    fn fresh_accumulate_term(run: &FlashRun, r: &Reference, e: usize) -> f64 {
        let n_splits = run.grid[1] as usize;
        let blocks = run.ksplit / KV_BLOCK;
        let depth = MMA_STEPS_PER_BLOCK * MMA_STEP_KEYS
            + blocks * (TILE_ADDS_PER_BLOCK + 1 + EXP_BASE_ULPS)
            + n_splits
            + EXP_ULPS;
        r.abs_sum[e] * gamma(DIRECTED * depth)
    }

    /// The most `|mean(flash - per-row)|` can be, averaged over a case's elements like the mean it
    /// limits: twice the flash build's accumulate term (`N` and `l`; the twin's
    /// [`fresh_accumulate_term`], else the plain [`accumulate_term`]), the flash score accumulate
    /// (`DIRECTED * score_sens`), and what the per-row pass adds to the difference, as
    /// `pair_bound` counts it: its weight-sum error ([`route_weight_err`]) and its score error
    /// (`score_sens`).
    fn signed_mean_term(run: &FlashRun, r: &Reference, kv_len: usize, fresh: bool) -> f64 {
        let term = |e: usize| {
            let flash = if fresh {
                fresh_accumulate_term(run, r, e)
            } else {
                accumulate_term(run, r, e)
            };
            2.0 * flash
                + DIRECTED as f64 * r.score_sens[e]
                + r.score_sens[e]
                + route_weight_err(Route::PerRowBda, kv_len, r.abs_sum[e])
        };
        (0..run.out.len()).map(term).sum::<f64>() / run.out.len() as f64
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

    /// One flash build under test: a pick and whether it is the `attn_flash.fresh_acc` twin, on a
    /// backend pinned to reach it.
    struct Build {
        kind: Kind,
        fresh: bool,
        be: VulkanBackend,
    }

    impl Build {
        fn new(kind: Kind, fresh: bool) -> Self {
            Self {
                kind,
                fresh,
                be: backend(kind, fresh, &[]),
            }
        }

        /// `Sg`, `Fold`, `Warp` and a `_fa` suffix where fresh, as the log names it.
        fn label(&self) -> String {
            format!("{:?}{}", self.kind, if self.fresh { "_fa" } else { "" })
        }
    }

    /// The flash builds under test, plain and `_fa`; each warp build follows the sg build of its
    /// accumulate, which it is held bit-identical to.
    fn builds() -> Vec<Build> {
        [false, true]
            .into_iter()
            .flat_map(|fresh| [Kind::Sg, Kind::Fold, Kind::Warp].map(|k| Build::new(k, fresh)))
            .collect()
    }

    /// Whether `be`'s build `kind` runs the case: the fold build only where the plan folds, so a
    /// case that falls back to `attn_flash_sg` is not run twice. Every build is checked to take the
    /// pick its pins promise.
    fn case_pick(
        build: &Build,
        (rows, kv_len, nh, nkv): (usize, usize, usize, usize),
    ) -> Option<Pick> {
        let pick = expected_pick(&build.be, rows, kv_len, nh, nkv);
        match (build.kind, pick.kind()) {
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

    /// Planted dominant keys (`attn_mrows_tests::inputs`): each flash build, plain and
    /// `attn_flash.fresh_acc` twin, on the bound `attention_prefill_flash` path, against the f64
    /// host reference, every element under [`flash_bound`].
    #[test]
    #[ignore = "requires a Vulkan GPU with f16 cooperative matrices"]
    fn attn_flash_few_rows_deep_matches_host_reference() {
        const NAME: &str = "attn_flash_few_rows_deep_matches_host_reference";
        let builds = builds();
        if !crate::test_has_f16_coopmat(&builds[0].be, NAME) {
            return;
        }
        let mut worst = vec![0f64; builds.len()];
        let mut ran = vec![0usize; builds.len()];
        for &(nh, nkv, hd) in SHAPES {
            for &rows in ROWS {
                for &kv_len in KV_LENS {
                    let tag = format!("rows={rows} kv={kv_len} nh={nh}/{nkv}");
                    let x = inputs(rows, kv_len, nh, nkv, hd);
                    let want = reference((&x.0, &x.1, &x.2), rows, kv_len, nh, nkv, hd);
                    for (b, build) in builds.iter().enumerate() {
                        let be = &build.be;
                        let Some(pick) = case_pick(build, (rows, kv_len, nh, nkv)) else {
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
        for (b, build) in builds.iter().enumerate() {
            assert!(ran[b] > 0, "{}: no case ran", build.label());
            println!(
                "{}: worst max |err|/bound {:.3e} over {} cases",
                build.label(),
                worst[b],
                ran[b]
            );
        }
    }

    /// Whether `be`'s device is one whose coopmat accumulate rounds toward minus infinity, so the
    /// plain builds carry a resolved bias there: the architecture the per-kernel harness models as
    /// [`CoopmatUnit::Rdna4`] (docs/backlog/rdna4-coopmat-accumulate.md), by the same selection,
    /// so the two cannot drift.
    fn rounds_one_way(be: &VulkanBackend) -> bool {
        CoopmatUnit::of(be.tuning_report().device.arch) == CoopmatUnit::Rdna4
    }

    /// What [`bias_gate`] decides for one (build, depth) cell.
    #[derive(Debug, PartialEq)]
    enum GateOutcome {
        /// The plain bias is resolved and the twin reads below it: the margin left, in the units
        /// of the means.
        Pass(f64),
        /// The plain bias is resolved and the twin does not read below it: the margin missing.
        Fail(f64),
        /// The plain build shows no resolved bias on this device, so there is nothing for the
        /// twin to be below; the separation is printed and not asserted.
        NotAsserted,
    }

    /// The twin-below-plain gate on `(mean, standard error)` of the mean error against f64 of a
    /// plain build and of its `_fa` twin: where the plain mean is past [`BIAS_SIGMAS`] standard
    /// errors of zero (hardware that rounds the accumulate one way), the twin's `|mean|` plus
    /// [`BIAS_SIGMAS`] times both standard errors must be under the plain `|mean|`. Where it is not
    /// (hardware that rounds to nearest), the gate is not asserted, so a correct device is not
    /// failed for lacking a bias to remove.
    fn bias_gate(plain: (f64, f64), fa: (f64, f64)) -> GateOutcome {
        if plain.0.abs() <= BIAS_SIGMAS * plain.1 {
            return GateOutcome::NotAsserted;
        }
        let margin = plain.0.abs() - (fa.0.abs() + BIAS_SIGMAS * (fa.1 + plain.1));
        if margin > 0.0 {
            GateOutcome::Pass(margin)
        } else {
            GateOutcome::Fail(-margin)
        }
    }

    /// Every branch of [`bias_gate`] on synthetic means: a resolved plain bias with a twin well
    /// below it passes, one with a twin equal to it (a twin that is not a twin) fails, and a plain
    /// build within its own noise of zero is not asserted, whatever the twin reads.
    #[test]
    fn the_bias_gate_asserts_only_where_the_plain_bias_is_resolved() {
        // (mean, standard error)
        let plain = (-3.0e-6, 1.0e-7);
        assert!(matches!(
            bias_gate(plain, (-4.0e-7, 1.2e-7)),
            GateOutcome::Pass(m) if m > 0.0
        ));
        assert!(matches!(
            bias_gate(plain, plain),
            GateOutcome::Fail(m) if m > 0.0
        ));
        // A twin as biased as the plain build, or more, fails; one still inside the margin fails.
        assert!(matches!(
            bias_gate(plain, (-3.5e-6, 1.0e-7)),
            GateOutcome::Fail(_)
        ));
        assert!(matches!(
            bias_gate(plain, (-2.7e-6, 1.0e-7)),
            GateOutcome::Fail(_)
        ));
        // A positive plain bias is a bias too.
        assert!(matches!(
            bias_gate((3.0e-6, 1.0e-7), (1.0e-7, 1.0e-7)),
            GateOutcome::Pass(_)
        ));
        // Unresolved plain: no assertion, even for a twin that reads worse.
        assert_eq!(
            bias_gate((2.0e-8, 1.0e-8), (-1.0e-5, 1.0e-7)),
            GateOutcome::NotAsserted
        );
        assert_eq!(
            bias_gate((0.0, 1.0e-8), (0.0, 1.0e-8)),
            GateOutcome::NotAsserted
        );
        // The edge: exactly BIAS_SIGMAS standard errors is still unresolved.
        assert_eq!(
            bias_gate((BIAS_SIGMAS * 1.0e-8, 1.0e-8), (0.0, 1.0e-9)),
            GateOutcome::NotAsserted
        );
    }

    /// What one build's cases at one depth add up to.
    #[derive(Default)]
    struct DepthStats {
        z_sum: f64,
        z_worst: f64,
        cases: f64,
        errs_flash: Vec<Case>,
        errs_diff: Vec<Case>,
        term_sum: f64,
        biased: Vec<String>,
    }

    /// One case's inputs, the f64 reference, and the per-row pass's output and mean error.
    struct NoisyCase {
        tag: String,
        x: (Vec<f32>, Vec<f32>, Vec<f32>),
        want: Reference,
        got_p: Vec<f32>,
        b_p: (f64, f64),
    }

    /// The per-row route on noisy inputs for one case; `be` runs it, under the device's own
    /// `attn_split.rows_x`: it is here as the pass the flash builds displace on this device, and
    /// the check of each of its kernels is in `attn_mrows_tests`.
    fn noisy_case(
        be: &VulkanBackend,
        (rows, kv_len, nh, nkv, hd): (usize, usize, usize, usize, usize),
        seed: u64,
    ) -> NoisyCase {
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
        let (got_p, dispatched) = run_route(be, Route::PerRowBda, xs, rows, kv_len, nh, nkv, hd);
        assert_pass1(be, Route::PerRowBda, &dispatched);
        let b_p = bias(&signed_err(&got_p, &want.o), hd);
        NoisyCase {
            tag,
            x,
            want,
            got_p,
            b_p,
        }
    }

    /// `got - want` per element.
    fn signed_err(got: &[f32], want: &[f64]) -> Vec<f64> {
        got.iter()
            .zip(want)
            .map(|(a, b)| f64::from(*a) - b)
            .collect()
    }

    /// Noisy inputs with no planted key: each flash build, plain and `attn_flash.fresh_acc` twin,
    /// and the per-row split-K pass against the f64 reference, the pair under the pair bound, and
    /// the signed-mean checks of the module doc ("The signed means"). Every build is held to the
    /// elementwise bounds and the f64 mean check. The `_fa` twins are also held to the guard
    /// (`|mean(flash - per-row)|` within [`signed_mean_term`] plus standard errors, per case and
    /// pooled per depth) and, where the plain build's bias is resolved, to [`bias_gate`]; on RDNA4
    /// every `_fa` cell must have been asserted by it. The zero-null z of every build is printed
    /// as information (docs/backlog/rdna4-coopmat-accumulate.md). A warp build is held to the bits
    /// of the sg build of its accumulate, and so to its checks, and has no stats of its own.
    #[test]
    #[ignore = "requires a Vulkan GPU with f16 cooperative matrices"]
    fn attn_flash_few_rows_matches_per_row_route_on_noisy_inputs() {
        const NAME: &str = "attn_flash_few_rows_matches_per_row_route_on_noisy_inputs";
        let builds = builds();
        if !crate::test_has_f16_coopmat(&builds[0].be, NAME) {
            return;
        }
        let sigmas = case_sigmas(SHAPES.len() * ROWS.len() * KV_LENS.len() * PAIR_SEEDS.len());
        let mut warp_identical = 0usize;
        let (mut max_ref, mut max_pair, mut max_ulp) = (0f64, 0f64, 0u64);
        // Per (build, depth), and the per-row pass per depth.
        let mut stats: BTreeMap<(usize, usize), DepthStats> = BTreeMap::new();
        let mut per_row: BTreeMap<usize, Vec<Case>> = BTreeMap::new();
        for &(nh, nkv, hd) in SHAPES {
            for &rows in ROWS {
                for &kv_len in KV_LENS {
                    for &seed in PAIR_SEEDS {
                        let c = noisy_case(&builds[0].be, (rows, kv_len, nh, nkv, hd), seed);
                        let (tag, want, got_p, b_p) = (&c.tag, &c.want, &c.got_p, c.b_p);
                        let xs = (&c.x.0[..], &c.x.1[..], &c.x.2[..]);
                        let got_p64: Vec<f64> = got_p.iter().map(|&x| f64::from(x)).collect();
                        per_row.entry(kv_len).or_default().push((tag.clone(), b_p));
                        let mut sg_out: [Option<Vec<f32>>; 2] = [None, None];
                        for (b, build) in builds.iter().enumerate() {
                            let be = &build.be;
                            let Some(pick) = case_pick(build, (rows, kv_len, nh, nkv)) else {
                                continue;
                            };
                            let run = run_flash(be, xs, rows, kv_len, nh, nkv, hd);
                            assert_pick(tag, be, &run, pick, (rows, kv_len, nh, nkv));
                            match build.kind {
                                Kind::Sg => sg_out[build.fresh as usize] = Some(run.out.clone()),
                                Kind::Warp => {
                                    let sg = sg_out[build.fresh as usize]
                                        .as_ref()
                                        .expect("the sg build runs first");
                                    let bits = |v: &[f32]| {
                                        v.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
                                    };
                                    assert_eq!(
                                        bits(&run.out),
                                        bits(sg),
                                        "{} {tag}: the warp output differs from the sg build's",
                                        run.kernel
                                    );
                                    warp_identical += 1;
                                    continue;
                                }
                                Kind::Fold => {}
                            }
                            let (ratio_ref, at_ref) =
                                max_ratio(&run.out, &want.o, |e| flash_bound(&run, want, e));
                            let pair_bound = |e: usize| {
                                flash_bound(&run, want, e)
                                    + route_weight_err(Route::PerRowBda, kv_len, want.abs_sum[e])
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
                            let (b_d, b_f) =
                                (bias(&diff, hd), bias(&signed_err(&run.out, &want.o), hd));
                            let z_d = z_score(b_d);
                            // The accumulate term, averaged like the mean it limits.
                            let limit = (0..run.out.len())
                                .map(|e| accumulate_term(&run, want, e))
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
                                flash_bound(&run, want, at_ref),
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
                            let st = stats.entry((b, kv_len)).or_default();
                            let t_case = signed_mean_term(&run, want, kv_len, build.fresh);
                            if b_d.0.abs() > t_case + sigmas * b_d.1 {
                                st.biased.push(format!(
                                    "{} {tag}: the mean of flash - per-row is {:+.3e}, past the \
                                     accumulate term {t_case:.3e} plus {sigmas:.2} standard \
                                     errors of {:.1e}",
                                    run.kernel, b_d.0, b_d.1
                                ));
                            }
                            max_ref = max_ref.max(ratio_ref);
                            max_pair = max_pair.max(ratio_pair);
                            st.z_worst = st.z_worst.max(z_d.abs());
                            (st.z_sum, st.cases) = (st.z_sum + z_d, st.cases + 1.0);
                            let case = format!("{} {tag}", run.kernel);
                            st.errs_flash.push((case.clone(), b_f));
                            st.errs_diff.push((case, b_d));
                            st.term_sum += t_case;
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
        println!("Warp: bit-identical to Sg on all {warp_identical} cases it ran, plain and _fa");
        let mut failures = Vec::new();
        for (kv_len, errs) in &per_row {
            let what = format!("per-row pass, kv {kv_len}, against f64");
            match pool(&what, Against::Reference, errs) {
                Ok((m, se)) => println!(
                    "{what}, pooled over {} cases: mean error {m:+.3e} +- {se:.1e} (z {:+.2})",
                    errs.len(),
                    m / se
                ),
                Err(e) => failures.push(e),
            }
        }
        let mut asserted = 0usize;
        for (&(b, kv_len), st) in &stats {
            let build = &builds[b];
            assert!(
                st.cases > 0.0,
                "{}: no case ran at kv {kv_len}",
                build.label()
            );
            let z_pooled = st.z_sum / st.cases.sqrt();
            if build.fresh && !st.biased.is_empty() {
                failures.push(format!(
                    "{}, kv {kv_len}: {} of {} cases are biased against the per-row pass:\n{}",
                    build.label(),
                    st.biased.len(),
                    st.cases,
                    st.biased.join("\n")
                ));
            }
            let what = format!("{}, kv {kv_len}", build.label());
            let (pf, pd) = match (
                pool(
                    &format!("{what}, flash against f64"),
                    Against::Reference,
                    &st.errs_flash,
                ),
                pool(
                    &format!("{what}, flash - per-row"),
                    Against::PerRow,
                    &st.errs_diff,
                ),
            ) {
                (Ok(pf), Ok(pd)) => (pf, pd),
                (pf, pd) => {
                    failures.extend([pf, pd].into_iter().filter_map(Result::err));
                    continue;
                }
            };
            let term = st.term_sum / st.cases;
            println!(
                "{}, kv {kv_len}, pooled over {} cases: z(flash - per-row) {z_pooled:+.2} \
                 (informational), max |z| {:.2}; mean error against f64: flash {:+.3e} +- {:.1e} \
                 (z {:+.2}); |mean(flash - per-row)| {:.3e} +- {:.1e} against term {term:.3e}{}",
                build.label(),
                st.cases,
                st.z_worst,
                pf.0,
                pf.1,
                pf.0 / pf.1,
                pd.0.abs(),
                pd.1,
                if build.fresh {
                    ""
                } else {
                    " [informational: docs/backlog/rdna4-coopmat-accumulate.md]"
                }
            );
            if !build.fresh {
                continue;
            }
            if pd.0.abs() > term + BIAS_SIGMAS * pd.1 {
                failures.push(format!(
                    "{}, kv {kv_len}: |mean(flash - per-row)| {:.3e} is past the accumulate term \
                     {term:.3e} plus {BIAS_SIGMAS} standard errors of {:.1e}",
                    build.label(),
                    pd.0.abs(),
                    pd.1
                ));
            }
            // The twin restarts the accumulator each block, so where the plain build's bias is
            // resolved the twin must read below it ([`bias_gate`]).
            let plain = &stats[&(b - builds.len() / 2, kv_len)];
            let what = format!("{what}, the plain build against f64");
            let pp = match pool(&what, Against::Reference, &plain.errs_flash) {
                Ok(pp) => pp,
                Err(e) => {
                    failures.push(e);
                    continue;
                }
            };
            match bias_gate(pp, pf) {
                GateOutcome::Pass(m) => {
                    asserted += 1;
                    println!(
                        "gate {}, kv {kv_len}: asserted, plain {:+.3e} +- {:.1e}, twin below by a \
                         margin of {m:.3e} after {BIAS_SIGMAS} standard errors",
                        build.label(),
                        pp.0,
                        pp.1
                    );
                }
                GateOutcome::Fail(m) => {
                    asserted += 1;
                    failures.push(format!(
                        "{}, kv {kv_len}: mean error {:+.3e} +- {:.1e} is not below the plain \
                         build's {:+.3e} +- {:.1e} (short by {m:.3e} after {BIAS_SIGMAS} standard \
                         errors)",
                        build.label(),
                        pf.0,
                        pf.1,
                        pp.0,
                        pp.1
                    ));
                }
                GateOutcome::NotAsserted => println!(
                    "gate {}, kv {kv_len}: not asserted, the plain build shows no resolved bias \
                     here ({:+.3e} +- {:.1e}); twin {:+.3e} +- {:.1e}",
                    build.label(),
                    pp.0,
                    pp.1,
                    pf.0,
                    pf.1
                ),
            }
        }
        // On a device that rounds the accumulate one way, a skipped cell would turn the gate off
        // unseen: every `_fa` cell must have taken the asserted branch.
        if rounds_one_way(&builds[0].be) {
            let fresh_cells = stats.keys().filter(|(b, _)| builds[*b].fresh).count();
            if asserted != fresh_cells {
                failures.push(format!(
                    "the plain bias was expected on this architecture (CoopmatUnit::Rdna4) and \
                     was absent in some cell ({asserted} of {fresh_cells} asserted): the driver \
                     may not lower to the modelled WMMA accumulate, unless a refused figure \
                     above took the cell out. This is not a twin failure; the gate was not \
                     asserted there"
                ));
            }
        }
        assert!(failures.is_empty(), "{}", failures.join("\n"));
    }

    /// Split counts the characterisation pins; `ATTN_PREFILL_MAX_SPLITS` is the most.
    const PINNED_SPLITS: &[&str] = &["1", "2", "4", "8"];

    /// One (accumulate, depth, split count) cell of [`attn_flash_few_rows_bias_by_split_count`].
    #[derive(Default)]
    struct SplitCell {
        z_sum: f64,
        cases: f64,
        errs_flash: Vec<Case>,
        errs_diff: Vec<Case>,
        term_sum: f64,
        ksplit: usize,
    }

    /// The `sg` build, plain and `_fa`, at fixed cache depths with the split count pinned, so the
    /// keys a split covers and the split count move apart. Prints per (accumulate, depth, splits)
    /// the pooled z of `flash - per-row`, the pooled mean error against f64, and
    /// `|mean(flash - per-row)|` against its [`signed_mean_term`] (the twin's term for `_fa`, and
    /// for the plain build too, for scale); and per depth the per-row pass's mean error, which says
    /// whether a residual belongs to the flash kernels or to something both routes share
    /// (`attn_combine`, the exp allowance, the reference). Asserts every case stayed under
    /// [`flash_bound`], that each cell dispatched the build and split count it pinned, and that
    /// every `_fa` cell, down to the one-split cells where a split covers the most blocks, holds
    /// `|mean(flash - per-row)| <= term + BIAS_SIGMAS` standard errors.
    #[test]
    #[ignore = "diagnostic; requires a Vulkan GPU with f16 cooperative matrices"]
    fn attn_flash_few_rows_bias_by_split_count() {
        const NAME: &str = "attn_flash_few_rows_bias_by_split_count";
        let sg: Vec<(bool, &str, VulkanBackend)> = [false, true]
            .into_iter()
            .flat_map(|fresh| PINNED_SPLITS.iter().map(move |&n| (fresh, n)))
            .map(|(fresh, n)| {
                (
                    fresh,
                    n,
                    backend(Kind::Sg, fresh, &[("attn_flash.splits", n)]),
                )
            })
            .collect();
        if !crate::test_has_f16_coopmat(&sg[0].2, NAME) {
            return;
        }
        let mut cells: BTreeMap<(bool, usize, usize), SplitCell> = BTreeMap::new();
        let mut per_row: BTreeMap<usize, Vec<Case>> = BTreeMap::new();
        for &(nh, nkv, hd) in SHAPES {
            for &rows in ROWS {
                for &kv_len in KV_LENS {
                    for &seed in PAIR_SEEDS {
                        let c = noisy_case(&sg[0].2, (rows, kv_len, nh, nkv, hd), seed);
                        let xs = (&c.x.0[..], &c.x.1[..], &c.x.2[..]);
                        per_row
                            .entry(kv_len)
                            .or_default()
                            .push((c.tag.clone(), c.b_p));
                        let got_p64: Vec<f64> = c.got_p.iter().map(|&x| f64::from(x)).collect();
                        for (fresh, pinned, be) in &sg {
                            let run = run_flash(be, xs, rows, kv_len, nh, nkv, hd);
                            let name = if *fresh {
                                "attn_flash_sg_fa"
                            } else {
                                "attn_flash_sg"
                            };
                            assert_eq!(run.kernel, name, "{}: the dispatched build", c.tag);
                            assert_eq!(
                                run.grid[1].to_string(),
                                *pinned,
                                "{}: the dispatched split count",
                                c.tag
                            );
                            let (ratio, at) =
                                max_ratio(&run.out, &c.want.o, |e| flash_bound(&run, &c.want, e));
                            assert!(
                                ratio < 1.0,
                                "{} {}: element {at} is {ratio}",
                                run.kernel,
                                c.tag
                            );
                            let diff: Vec<f64> = run
                                .out
                                .iter()
                                .zip(&got_p64)
                                .map(|(a, b)| f64::from(*a) - b)
                                .collect();
                            let b_d = bias(&diff, hd);
                            let cell = cells
                                .entry((*fresh, kv_len, run.grid[1] as usize))
                                .or_default();
                            cell.z_sum += z_score(b_d);
                            cell.cases += 1.0;
                            let case = format!("{} {}", run.kernel, c.tag);
                            cell.errs_flash
                                .push((case.clone(), bias(&signed_err(&run.out, &c.want.o), hd)));
                            cell.errs_diff.push((case, b_d));
                            cell.term_sum += signed_mean_term(&run, &c.want, kv_len, true);
                            cell.ksplit = run.ksplit;
                        }
                    }
                }
            }
        }
        assert!(!cells.is_empty(), "no case ran");
        let mut failures = Vec::new();
        for (kv_len, errs) in &per_row {
            let what = format!("per-row pass, kv {kv_len}, against f64");
            match pool(&what, Against::Reference, errs) {
                Ok((m, se)) => println!(
                    "{what}, {} cases: mean error {m:+.3e} +- {se:.1e} (z {:+.2})",
                    errs.len(),
                    m / se
                ),
                Err(e) => failures.push(e),
            }
        }
        for ((fresh, kv_len, splits), cell) in &cells {
            let what = format!(
                "sg{} kv {kv_len} splits {splits}",
                if *fresh { "_fa" } else { "" }
            );
            let ((m, se), (d, d_se)) = match (
                pool(
                    &format!("{what}, flash against f64"),
                    Against::Reference,
                    &cell.errs_flash,
                ),
                pool(
                    &format!("{what}, flash - per-row"),
                    Against::PerRow,
                    &cell.errs_diff,
                ),
            ) {
                (Ok(f), Ok(d)) => (f, d),
                (f, d) => {
                    failures.extend([f, d].into_iter().filter_map(Result::err));
                    continue;
                }
            };
            let term = cell.term_sum / cell.cases;
            println!(
                "sg{} kv {kv_len} splits {splits} (ksplit {}), {} cases: z(flash - per-row) \
                 {:+.2}; mean error against f64 {m:+.3e} +- {se:.1e} (z {:+.2}); \
                 |mean(flash - per-row)| {:.3e} +- {d_se:.1e} against term {term:.3e}",
                if *fresh { "_fa" } else { "" },
                cell.ksplit,
                cell.cases,
                cell.z_sum / cell.cases.sqrt(),
                m / se,
                d.abs()
            );
            if *fresh && d.abs() > term + BIAS_SIGMAS * d_se {
                failures.push(format!(
                    "sg_fa kv {kv_len} splits {splits}: |mean(flash - per-row)| {:.3e} is past \
                     the accumulate term {term:.3e} plus {BIAS_SIGMAS} standard errors of \
                     {d_se:.1e}",
                    d.abs()
                ));
            }
        }
        assert!(failures.is_empty(), "{}", failures.join("\n"));
    }
}
