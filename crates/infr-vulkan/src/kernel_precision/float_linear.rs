//! The float GEMV and GEMM cases: their tuning pins, shapes, expected kernels and verdicts.

use super::*;

/// `gemv.kq_fma`: on, the one-row f32 and bf16 Linears take their fp32 decode kernels
/// (`native_gemv_f32_mo`, `native_gemv_bf16_anyk`). `native_gemv_f32_mo`'s threads per output are
/// tunable per device (`gemv_f32.mo_tpo_log2`), and its order model ([`Order::LaneTree`], 64 lanes)
/// assumes 6, so the case pins it. The opt-in GEMV variants (`gemv.bf16_dot` and
/// `gemv.subgroup_rotate` for bf16, `gemv.coopvec` for one-row f16) take their Linear ahead of the
/// default decode kernels, so both sets pin them off.
pub(super) const KQ_FMA: &[(&str, &str)] = &[
    ("gemv.kq_fma", "true"),
    ("gemv_f32.mo_tpo_log2", "6"),
    ("gemv.bf16_dot", "false"),
    ("gemv.subgroup_rotate", "false"),
    ("gemv.coopvec", "false"),
];

/// `gemv.kq_fma` off, which every case that does not pin [`KQ_FMA`] pins: the one-row f32 and
/// bf16 Linears then take `native_gemv_f32_v4` and `native_bf16` on every device. The parameter's
/// default and tuning rows differ by device, so an unpinned case's route would depend on the
/// device it runs on.
pub(super) const NO_KQ_FMA: &[(&str, &str)] = &[
    ("gemv.kq_fma", "false"),
    ("gemv.bf16_dot", "false"),
    ("gemv.subgroup_rotate", "false"),
    ("gemv.coopvec", "false"),
    ("gemv.f16_rows", "1"),
];

/// [`NO_KQ_FMA`] plus `gemm.fma_wide_min_m = 65` so `m = 64` cases explicitly targeting the 64x64
/// `native_gemm_fma_f32` tile (planted faults, sequential order class) stay on it even on devices
/// whose tuning row lowers `gemm.fma_wide_min_m`.
pub(super) const NO_FMA_WIDE: &[(&str, &str)] = &[
    ("gemv.kq_fma", "false"),
    ("gemv.bf16_dot", "false"),
    ("gemv.subgroup_rotate", "false"),
    ("gemv.coopvec", "false"),
    ("gemv.f16_rows", "1"),
    ("gemm.fma_wide_min_m", "65"),
];

/// `gemm.coopmat_fresh_acc` on, with the pins every float case holds ([`NO_KQ_FMA`]) and
/// `gemm.float_coopmat` on, which RDNA3 under RADV (`radv-rdna3-float-coopmat-off`) and RDNA4
/// under RADV and the AMD Windows driver (`radv-rdna4-float-coopmat-off`,
/// `amd-proprietary-rdna4-float-coopmat-off`) turn off by default: the case then reaches the
/// coopmat `_fa` tile on every coopmat device, not the fma GEMM.
pub(super) const FRESH_ACC: &[(&str, &str)] = &[
    ("gemv.kq_fma", "false"),
    ("gemv.bf16_dot", "false"),
    ("gemv.subgroup_rotate", "false"),
    ("gemv.coopvec", "false"),
    ("gemv.f16_rows", "1"),
    ("gemm.float_coopmat", "true"),
    (FRESH_ACC_KEY, "true"),
];

/// The tuning key of the fresh-accumulator twins.
pub(super) const FRESH_ACC_KEY: &str = "gemm.coopmat_fresh_acc";

/// Whether a run with the tuning `tune` pinned takes the fresh-accumulator twins: its own pin of
/// [`FRESH_ACC_KEY`], else the test environment's (`INFR_TUNE=gemm.coopmat_fresh_acc=true`), else
/// off, the parameter's default.
fn fresh_acc_of(tune: &[(&str, &str)]) -> bool {
    let env = infr_testkit::env_config();
    let value = tune
        .iter()
        .rev()
        .find(|(key, _)| *key == FRESH_ACC_KEY)
        .map(|&(_, value)| value)
        .or_else(|| env.kernels.vulkan.tune.value_for(FRESH_ACC_KEY));
    value.is_some_and(|v| crate::tuning::parse_bool(v).expect("a boolean tuning value"))
}

/// The fresh-accumulator twin of the coopmat GEMM `stem` that has a case, or `stem` itself for any
/// other kernel (which has none).
pub(super) fn fresh_acc_twin(stem: &'static str) -> &'static str {
    match stem {
        "native_gemm_f16" => "native_gemm_f16_fa",
        "native_gemm_warp_bf16_n128" => "native_gemm_warp_bf16_n128_fa",
        "native_gemm_warp_f16_sk" => "native_gemm_warp_f16_sk_fa",
        other => other,
    }
}

/// One Linear to run.
#[derive(Clone, Copy, Debug)]
pub(super) struct Case {
    pub(super) dtype: DType,
    /// Activation rows.
    pub(super) m: usize,
    /// The dot product's length.
    pub(super) k: usize,
    /// Run with cooperative matrices masked off, so a coopmat device takes the fma tier.
    pub(super) no_coopmat: bool,
    /// Tuning parameters pinned for the run: [`NO_KQ_FMA`] unless the case pins [`KQ_FMA`].
    pub(super) tune: &'static [(&'static str, &'static str)],
}

impl Case {
    pub(super) const fn new(dtype: DType, m: usize, k: usize) -> Self {
        Self {
            dtype,
            m,
            k,
            no_coopmat: false,
            tune: NO_KQ_FMA,
        }
    }

    pub(super) const fn without_coopmat(self) -> Self {
        Self {
            no_coopmat: true,
            ..self
        }
    }

    pub(super) const fn tuned(self, tune: &'static [(&'static str, &'static str)]) -> Self {
        Self { tune, ..self }
    }

    /// Whether the case pins `gemv.kq_fma` on.
    fn kq_fma(&self) -> bool {
        self.tune.contains(&("gemv.kq_fma", "true"))
    }

    /// Whether the run takes the fresh-accumulator twins of the coopmat GEMMs ([`fresh_acc_of`]).
    pub(super) fn fresh_acc(&self) -> bool {
        fresh_acc_of(self.tune)
    }

    pub(super) fn label(&self) -> String {
        format!(
            "{:?} m={} k={}{}{}{}",
            self.dtype,
            self.m,
            self.k,
            if self.no_coopmat { " no-coopmat" } else { "" },
            if self.kq_fma() { " kq_fma" } else { "" },
            if self.fresh_acc() { " fresh-acc" } else { "" }
        )
    }
}

/// Every case for a device that runs cooperative matrices (`coopmat`) or not. A coopmat device
/// runs the GEMMs twice, once on its coopmat tier and once masked onto the fma tier.
pub(super) fn cases(coopmat: bool) -> Vec<Case> {
    let mut out = Vec::new();
    let dtypes = [DType::F32, DType::F16, DType::Bf16];
    // 1 row is the decode GEMV, 4 the multi-row GEMV (or the GEMM where the device has no
    // multi-row kernel), 64 a whole tile and 130 a ragged one.
    let shapes = [
        (1, 512),
        (4, 512),
        (64, 512),
        (130, 512),
        (1, LONG_K),
        (64, LONG_K),
    ];
    for dtype in dtypes {
        for (m, k) in shapes {
            out.push(Case::new(dtype, m, k));
            if coopmat {
                out.push(Case::new(dtype, m, k).without_coopmat());
            }
        }
    }
    out.push(Case::new(DType::F16, 1, 500));
    out.push(Case::new(DType::F32, 1, 512).tuned(KQ_FMA));
    out.push(Case::new(DType::Bf16, 1, 512).tuned(KQ_FMA));
    // The fresh-accumulator twins of the coopmat GEMMs, on the shapes that reach one: a whole
    // tile, a ragged one and the long dot product (F16's split-K tile).
    if coopmat {
        for dtype in [DType::F16, DType::Bf16] {
            for (m, k) in [(64, 512), (130, 512), (64, LONG_K)] {
                out.push(Case::new(dtype, m, k).tuned(FRESH_ACC));
            }
        }
    }
    out
}

/// The kernel a case dispatches on a device that runs cooperative matrices (`coopmat`, after the
/// case's own masking) or not: the one tagged kernel of its Linear. Read off the adapter's routing
/// (`float_linear`, `nc_gemm_choice`, the multi-row bands, `Recorder::linear_f32_kernel` and
/// `Recorder::linear_native_routed_at` for one row, which `gemv.kq_fma` steers and every case
/// pins) and confirmed on the RX 7900 XTX and the Raphael iGPU; a device that routes differently
/// fails the case, and is told which kernel it ran. With `gemm.coopmat_fresh_acc` on for the case
/// ([`Case::fresh_acc`]) a coopmat GEMM is its `_fa` twin.
pub(super) fn expected_stem(case: &Case, coopmat: bool) -> &'static str {
    let coopmat = coopmat && !case.no_coopmat;
    let stem = plain_expected_stem(case, coopmat);
    if coopmat && case.fresh_acc() {
        fresh_acc_twin(stem)
    } else {
        stem
    }
}

/// [`expected_stem`] before `gemm.coopmat_fresh_acc` picks the twin of a coopmat GEMM; `coopmat`
/// is after the case's own masking.
fn plain_expected_stem(case: &Case, coopmat: bool) -> &'static str {
    let kq = case.kq_fma();
    match (case.dtype, case.m, case.k) {
        (DType::F32, 1, _) if kq => "native_gemv_f32_mo",
        (DType::F32, 1, _) => "native_gemv_f32_v4",
        (DType::F16, 1, k) if k.is_multiple_of(32) => "native_f16",
        (DType::F16, 1, _) => "native_gemv_f16_anyk",
        (DType::Bf16, 1, _) if kq => "native_gemv_bf16_anyk",
        (DType::Bf16, 1, _) => "native_bf16",
        (DType::F32, 4, _) => "native_gemv_f32_mrow4_v4",
        (DType::F32, ..) if coopmat => "native_gemv_f32_mrow8_v4",
        (DType::F32, ..) => "native_gemm_fma_f32",
        (DType::F16, 4, k) if k.is_multiple_of(32) => "native_mrow_f16",
        (DType::F16, _, LONG_K) if coopmat => "native_gemm_warp_f16_sk",
        (DType::F16, ..) if coopmat => "native_gemm_f16",
        (DType::F16, ..) => "native_gemm_fma_f16",
        (DType::Bf16, 4, _) => "native_mrow_bf16",
        (DType::Bf16, ..) if coopmat => "native_gemm_warp_bf16_n128",
        (DType::Bf16, ..) => "native_gemm_fma_bf16",
        (dt, ..) => panic!("no float case over {dt:?} weights"),
    }
}

/// [`expected_stem`] resolved against a live run's wide float FMA plan: for `m >= fma_wide_min_m`
/// on the non-coopmat float FMA path, routes to `native_gemm_fma_wide_{f16,bf16,f32}_t{bn}`
/// whenever `fma_wide_plan` is `Some((bn, _))`.
fn expected_stem_for_run(
    case: &Case,
    coopmat: bool,
    fma_wide_plan: Option<(usize, usize)>,
    fma_wide_min_m: usize,
) -> &'static str {
    let stem = expected_stem(case, coopmat);
    if case.m >= fma_wide_min_m
        && let Some((bn, _)) = fma_wide_plan
    {
        match (stem, bn) {
            ("native_gemm_fma_f32", 64) => return "native_gemm_fma_wide_f32_t64",
            ("native_gemm_fma_f32", 128) => return "native_gemm_fma_wide_f32_t128",
            ("native_gemm_fma_f16", 64) => return "native_gemm_fma_wide_f16_t64",
            ("native_gemm_fma_f16", 128) => return "native_gemm_fma_wide_f16_t128",
            ("native_gemm_fma_bf16", 64) => return "native_gemm_fma_wide_bf16_t64",
            ("native_gemm_fma_bf16", 128) => return "native_gemm_fma_wide_bf16_t128",
            _ => {}
        }
    }
    stem
}

/// The table's case id for the row of `stem`.
pub(super) fn family_of(stem: &str) -> Result<&'static str, String> {
    let row = row_of(TABLE, stem)?;
    row.case
        .ok_or_else(|| format!("the row of `{stem}` names no case"))
}

/// A run's output against the reference its tag's descriptor defines: the dispatch, the bound and
/// the RMS against the case's floor, unjudged, with the order the floor was taken in. `got` is the
/// output to score, which a planted fault replaces.
pub(super) fn score_run(
    case: &Case,
    run: &Run,
    got: &[f32],
    inp: &Inputs,
    expect: &str,
) -> Result<(Score, Order), String> {
    let (prec, row) = check_dispatch(&run.tags, expect)?;
    let (want, mag) = reference(&prec, &inp.x, &inp.w, (case.m, case.k))?;
    let splits = if expect.starts_with("native_gemm_fma_wide_") {
        run.fma_wide_plan.map_or(1, |(_, s)| s)
    } else {
        run.splits
    };
    let order = order_of(expect, run.unit, splits);
    let floor = host_floor(order, &prec, &inp.x, &inp.w, (case.m, case.k), &want, &mag)?;
    let score = bound::score(got, &want, &mag, case.k, &|v| slack(row, v)).with_floor(floor);
    Ok((score, order))
}

/// [`score_run`], and its verdict.
pub(super) fn judge(
    case: &Case,
    run: &Run,
    got: &[f32],
    inp: &Inputs,
    expect: &str,
) -> Result<Score, String> {
    let (score, _) = score_run(case, run, got, inp, expect)?;
    score.verdict()?;
    Ok(score)
}

/// Run every case of the family `id` on this device and hold each to its bound. A family the
/// device cannot run is printed as skipped, with why.
pub(super) fn run_family(id: &str) {
    assert!(CASE_IDS.contains(&id), "{id} is not a case id");
    let Some(probe) = run(
        &Case::new(DType::F32, 1, 512),
        &infr_testkit::gen_f32(512, 1),
        &infr_testkit::f32_bytes(&infr_testkit::gen_f32(N * 512, 2)),
    ) else {
        infr_testkit::note_skip(&format_args!("{id}: no Vulkan device"));
        return;
    };
    let coopmat = probe.coopmat;
    let mut ran = 0;
    let mut failures = Vec::new();
    let (mut worst, mut worst_rms) = (0.0f64, 0.0f64);
    for case in cases(coopmat) {
        let expect = expected_stem(&case, coopmat);
        match family_of(expect) {
            Ok(f) if f == id => {}
            Ok(_) => continue,
            Err(why) => {
                failures.push(format!("{}: {why}", case.label()));
                continue;
            }
        }
        let inp = inputs(case.dtype, case.m, case.k, false);
        let Some(r) = run(&case, &inp.x, &inp.w_bytes) else {
            panic!(
                "{id}: no device opened for `{}` after {ran} cases ran",
                case.label()
            );
        };
        ran += 1;
        let expect = expected_stem_for_run(&case, coopmat, r.fma_wide_plan, r.fma_wide_min_m);
        match score_run(&case, &r, &r.got, &inp, expect) {
            Ok((score, order)) => {
                let verdict = score.verdict();
                // A coopmat tile whose unit has no model is held to the sequential placeholder,
                // which says nothing of that unit: the line says so rather than pass quietly.
                let floor = match (id, r.unit) {
                    ("float_gemm_coopmat", CoopmatUnit::Xe1 | CoopmatUnit::Unmodelled) => {
                        "Sequential placeholder, this tile is unmodelled on this coopmat unit"
                            .to_string()
                    }
                    _ => format!("{order:?}"),
                };
                say!(
                    "{id} {:<28} {expect:<28} {} {score}; floor order {floor}",
                    case.label(),
                    if verdict.is_ok() { "PASS" } else { "FAIL" }
                );
                worst = worst.max(score.worst_ratio);
                worst_rms = worst_rms.max(score.rms_over_floor());
                if let Err(why) = verdict {
                    failures.push(format!("{}: {why}", case.label()));
                }
            }
            Err(why) => failures.push(format!("{}: {why}", case.label())),
        }
    }
    if ran == 0 {
        infr_testkit::note_skip(&format_args!(
            "{id} on {}: the device routes none of its cases there (cooperative matrices: {coopmat})",
            probe.device
        ));
        return;
    }
    say!(
        "RAN {id} on {}: {ran} cases, worst ratio to the bound {worst:.4}, worst RMS over its floor {worst_rms:.3}",
        probe.device
    );
    assert!(failures.is_empty(), "{id}:\n{}", failures.join("\n"));
}
