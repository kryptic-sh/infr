//! One Linear run through a fresh backend with recording on, and the check of what it dispatched.

use super::*;
use std::collections::BTreeSet;

/// The one tagged kernel of a run that dispatched `expect`, and its row, or what is wrong: a tag
/// the table refuses, another kernel, or none or several.
pub(super) fn check_dispatch(
    tags: &[DispatchTag],
    expect: &str,
) -> Result<(Precision, &'static Row), String> {
    let refused: Vec<String> = tags.iter().filter_map(|t| check_tag(t).err()).collect();
    if !refused.is_empty() {
        return Err(refused.join("; "));
    }
    let math: Vec<&DispatchTag> = tags.iter().filter(|t| t.prec.is_some()).collect();
    match math.as_slice() {
        [one] if one.kernel == expect => Ok((
            one.prec.expect("filtered on it"),
            row_of(TABLE, one.kernel)?,
        )),
        [one] => Err(format!("dispatched `{}`, expected `{expect}`", one.kernel)),
        other => Err(format!(
            "{} tagged dispatches ({:?}), expected the one `{expect}`",
            other.len(),
            other.iter().map(|t| t.kernel).collect::<Vec<_>>()
        )),
    }
}

/// Fails unless the built stems that `ours` picks are exactly the picked ones among `cased`, the
/// stems a family's cases dispatch: so a new build without a case is named by its test.
pub(super) fn assert_built_stems_are_cased(
    ours: impl Fn(&str) -> bool,
    cased: impl IntoIterator<Item = &'static str>,
) {
    let built: BTreeSet<&str> = crate::precision_table::BUILT_STEMS
        .iter()
        .copied()
        .filter(|stem| ours(stem))
        .collect();
    let cased: BTreeSet<&str> = cased.into_iter().filter(|stem| ours(stem)).collect();
    assert!(!built.is_empty(), "the filter picks no built stem");
    let without: Vec<_> = built.difference(&cased).collect();
    let unbuilt: Vec<_> = cased.difference(&built).collect();
    assert!(
        without.is_empty() && unbuilt.is_empty(),
        "built without a case: {without:?}; cased but not built: {unbuilt:?}"
    );
}

/// What one run produced.
pub(super) struct Run {
    pub(super) got: Vec<f32>,
    pub(super) tags: Vec<DispatchTag>,
    /// The `(kernel, [gx, gy, gz])` grids dispatched during the run.
    pub(super) grids: crate::recorder::TestGrids,
    /// The subgroup width of each `params.glsl` pipeline of a dispatched kernel.
    pub(super) lanes: Vec<(&'static str, u32)>,
    /// Whether the device ran cooperative matrices for this run.
    pub(super) coopmat: bool,
    /// Whether the `gemm.cm8` GEMM can run: the parameter is on and the device was given the 8x8x16
    /// f16 tile, which `coopmat` leaves out.
    pub(super) f16_cm8: bool,
    /// [`Run::f16_cm8`], for `gemm.float_cm8`.
    pub(super) float_cm8: bool,
    /// Whether the device was given the 8x8x16 bf16 tile, which only `gemm.float_cm8` asks for.
    pub(super) bf16_cm8: bool,
    /// Whether the device has an accelerated packed int8 dot.
    pub(super) i8_dot: bool,
    /// Whether the run could dispatch the int8 cooperative-matrix K-quant GEMM: its tuning
    /// parameter on and the accumulator-layout probe recognising the device's layout.
    pub(super) i8cm_kq: bool,
    /// The device's architecture bucket, by name.
    pub(super) arch: &'static str,
    /// The device's coopmat unit, as far as a floor models it.
    pub(super) unit: CoopmatUnit,
    /// The split-K count the device takes for the case's shape (`split_k_splits`).
    pub(super) splits: usize,
    /// `(bn, splits)` that the wide float FMA tile picks for the case's shape on this device,
    /// or `None` when the device's shared memory or grid limits do not admit it.
    pub(super) fma_wide_plan: Option<(usize, usize)>,
    /// Resolved `gemm.fma_wide_min_m` threshold for this run.
    pub(super) fma_wide_min_m: usize,
    /// `maxComputeSharedMemorySize` reported by the device.
    pub(super) max_shared: u32,
    /// The device's name, architecture bucket and driver, for the report.
    pub(super) device: String,
}

/// Run `case` once on `x` and the weight bytes, on a fresh backend with recording on, or `None`
/// where no device opens.
pub(super) fn run(case: &Case, x: &[f32], w_bytes: &[u8]) -> Option<Run> {
    run_linear(
        &LinearRun {
            dtype: case.dtype,
            m: case.m,
            k: case.k,
            n: N,
            w_off: 0,
            no_coopmat: case.no_coopmat,
            tune: case.tune,
        },
        x,
        w_bytes,
    )
}

/// One `Op::Linear` for [`run_linear`]: `m` rows over the `n × k` weight of `dtype` that starts at
/// element `w_off` of its tensor, with cooperative matrices masked off where `no_coopmat` and the
/// tuning parameters `tune` pinned.
#[derive(Clone, Copy, Debug)]
pub(super) struct LinearRun {
    pub(super) dtype: DType,
    pub(super) m: usize,
    pub(super) k: usize,
    pub(super) n: usize,
    pub(super) w_off: usize,
    pub(super) no_coopmat: bool,
    pub(super) tune: &'static [(&'static str, &'static str)],
}

/// Run `op` once on `x` and the weight tensor's bytes (the `w_off` elements ahead of the weight
/// included), on a fresh backend with recording on, or `None` where no device opens. A weight with
/// no offset is the `[n, k]` tensor; one with an offset is a flat tensor of `w_off + n·k` elements,
/// as a slice of a larger weight is.
pub(super) fn run_linear(op: &LinearRun, x: &[f32], w_bytes: &[u8]) -> Option<Run> {
    run_linear_with(op, false, x, w_bytes)
}

/// Build the backend config for [`run_linear_with`]: mask cooperative matrices and int8 dot as
/// requested, pin the plain float-coopmat route (`gemm.float_coopmat = true`, and
/// `gemm.coopmat_fresh_acc = false` when the test environment does not set it, matching
/// `fresh_acc_of`) before `op.tune` whenever `!op.no_coopmat` so device rows such as
/// `radv-rdna3-float-coopmat-off`, `radv-rdna4-float-coopmat-off`,
/// `amd-proprietary-rdna4-float-coopmat-off` and `radv-rdna4-coopmat-fresh-acc` do not route
/// coopmat cases away from their expected kernel, then apply `op.tune` so explicit case pins
/// (such as [`FRESH_ACC`]) override it.
pub(super) fn linear_run_config(
    mut cfg: infr_core::config::Config,
    op: &LinearRun,
    no_i8_dot: bool,
) -> infr_core::config::Config {
    cfg.kernels.vulkan.coopmat &= !op.no_coopmat;
    cfg.kernels.vulkan.i8_dot &= !no_i8_dot;
    if !op.no_coopmat {
        cfg.kernels.vulkan.tune.pin("gemm.float_coopmat", "true");
        if cfg.kernels.vulkan.tune.value_for(FRESH_ACC_KEY).is_none() {
            cfg.kernels.vulkan.tune.pin(FRESH_ACC_KEY, "false");
        }
    }
    for (key, value) in op.tune {
        cfg.kernels.vulkan.tune.pin(key, value);
    }
    cfg
}

/// [`run_linear`] with an option to mask `i8_dot` off (`no_i8_dot`), forcing float mode on every
/// device.
pub(super) fn run_linear_with(
    op: &LinearRun,
    no_i8_dot: bool,
    x: &[f32],
    w_bytes: &[u8],
) -> Option<Run> {
    let cfg = linear_run_config(infr_testkit::env_config(), op, no_i8_dot);
    run_linear_on(cfg, op, x, w_bytes, None)
}

/// [`run_linear`] followed by an `Op::Add` of `residual` (`m × n`), which the adapter fuses into
/// the Linear's kernel where that has a residual build.
pub(super) fn run_linear_add(
    op: &LinearRun,
    x: &[f32],
    w_bytes: &[u8],
    residual: &[f32],
) -> Option<Run> {
    let mut cfg = linear_run_config(infr_testkit::env_config(), op, false);
    cfg.kernels.vulkan.fuse_add = true;
    run_linear_on(cfg, op, x, w_bytes, Some(residual))
}

/// `op` on a fresh backend of `cfg`, with `residual` added to its result where there is one.
fn run_linear_on(
    cfg: infr_core::config::Config,
    op: &LinearRun,
    x: &[f32],
    w_bytes: &[u8],
    residual: Option<&[f32]>,
) -> Option<Run> {
    let be = infr_testkit::gpu_or_skip_noted(VulkanBackend::new_with(Arc::new(cfg)))?;
    be.record_precision();
    be.op_phase(Phase::Decode);
    let (m, k, n) = (op.m, op.k, op.n);
    let mut g = Graph::new();
    let xid = g.input(TensorDesc::new(vec![m, k], DType::F32));
    let w_shape = if op.w_off == 0 {
        vec![n, k]
    } else {
        vec![op.w_off + n * k]
    };
    let wid = g.weight(TensorDesc::new(w_shape, op.dtype));
    let dst = g.output(TensorDesc::new(vec![m, n], DType::F32));
    let mut bindings = vec![(xid, infr_testkit::f32_bytes(x)), (wid, w_bytes.to_vec())];
    let sum = residual.map(|r| {
        let rid = g.input(TensorDesc::new(vec![m, n], DType::F32));
        bindings.push((rid, infr_testkit::f32_bytes(r)));
        (rid, g.internal(TensorDesc::new(vec![m, n], DType::F32)))
    });
    g.push(Op::Linear {
        x: xid,
        weight: wid,
        dst: sum.map_or(dst, |(_, y)| y),
        m: m as u32,
        in_f: k as u32,
        out_f: n as u32,
        w_off: op.w_off as u32,
    });
    if let Some((a, b)) = sum {
        g.push(Op::Add {
            a,
            b,
            dst,
            n: (m * n) as u32,
        });
    }
    let (got, grids) = crate::recorder::capture_test_grids(|| {
        infr_testkit::run_graph(&be, &g, &bindings, dst, m * n)
    });
    let report = be.precision();
    let phase = report.phase(Phase::Decode);
    assert!(phase.untagged.is_empty(), "untagged dispatches: {phase}");
    assert!(
        phase.inconsistent.is_empty(),
        "inconsistent dispatches: {phase}"
    );
    let facts = &be.tuning_report().device;
    let fma_wide_plan = be.fma_wide_plan(m, k, n);
    let kernels: std::collections::BTreeSet<&str> = grids.iter().map(|(name, _)| *name).collect();
    let lanes = kernels
        .into_iter()
        .flat_map(|name| {
            let built = be.built_kernel_params(name);
            built.into_iter().map(move |p| (name, p.sg))
        })
        .collect();
    Some(Run {
        got,
        lanes,
        tags: be.precision_log().tags(),
        grids,
        coopmat: be.caps().f16_coopmat(),
        f16_cm8: be.caps().f16_coopmat_8x8() && be.tuning().gemm_cm8,
        float_cm8: be.caps().f16_coopmat_8x8() && be.tuning().gemm_float_cm8,
        bf16_cm8: be.caps().bf16_coopmat_8x8(),
        i8_dot: be.caps().i8_dot,
        i8cm_kq: be.i8cm_kq_ready(),
        arch: facts.arch,
        unit: CoopmatUnit::of(facts.arch),
        splits: be.split_k_splits(m, k, n),
        fma_wide_plan,
        fma_wide_min_m: be.tuning().gemm_fma_wide_min_m,
        max_shared: be.caps().max_shared_memory_bytes,
        device: format!(
            "{} ({}, {})",
            facts.name,
            facts.arch,
            facts.driver.as_deref().unwrap_or("no driver id")
        ),
    })
}
