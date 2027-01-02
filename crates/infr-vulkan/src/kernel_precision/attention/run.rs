//! Running an attention case on the GPU and holding its output to the reference and the floor.

use super::*;

/// What one run produced.
pub(super) struct AttnRun {
    pub(super) got: Vec<f32>,
    /// The one kernel the case expects on this device ([`expected_stem`]).
    pub(super) stem: String,
    pub(super) tags: Vec<DispatchTag>,
    /// The device ran cooperative matrices for this run.
    pub(super) coopmat: bool,
    /// `attn_flash_cm8` was ready for this run (`VulkanBackend::attn_cm8_ready`).
    pub(super) attn_cm8: bool,
    /// `mla_sg`'s tier was open to the run (`kernels::mla_sg_tier`: the device pins the subgroup
    /// width its fixup sums, and the case left `mla.sg_enabled` on).
    pub(super) mla_sg: bool,
    /// The subgroup width `attn_mrows` resolved to on this device (16 only where the device can
    /// pin 16; 32 otherwise).
    pub(super) mrows_sg: u32,
    /// The device's coopmat unit, as far as a floor models it.
    pub(super) unit: CoopmatUnit,
    /// The keys a decode chunk took (`attn_split.decode_min_chunk` and the static chunk policy).
    pub(super) chunk: usize,
    /// The device's name, architecture bucket and driver.
    pub(super) device: String,
}

/// A backend for `case`, with recording on, or `None` where no device opens.
fn backend(case: &AttnCase) -> Option<VulkanBackend> {
    let mut cfg = infr_testkit::env_config();
    cfg.kernels.vulkan.coopmat &= !case.no_coopmat;
    for (key, value) in case.tune {
        cfg.kernels.vulkan.tune.pin(key, value);
    }
    let be = infr_testkit::gpu_or_skip_noted(VulkanBackend::new_with(Arc::new(cfg)))?;
    be.record_precision();
    be.op_phase(if case.rows == 1 {
        Phase::Decode
    } else {
        Phase::Prefill
    });
    Some(be)
}

/// The kernel `case` expects on a device with `shared` bytes of shared memory and
/// `attn_flash.force_bm32` at `force_bm32`: `case.stem`, which names a flash case's 64-row build,
/// or the tile the recorder takes instead of it ([`flash_routed_build`]).
pub(super) fn expected_stem(case: &AttnCase, shared: u32, force_bm32: bool) -> String {
    if case.family == "attn_flash" && case.kind != Kind::MlaFlash {
        flash_routed_build(case.stem, shared, case.rows, force_bm32)
    } else {
        case.stem.to_string()
    }
}

/// What a run read off its backend, beside its output.
fn finish(be: &VulkanBackend, case: &AttnCase, got: Vec<f32>) -> AttnRun {
    let report = be.precision();
    let phase = report.phase(if case.rows == 1 {
        Phase::Decode
    } else {
        Phase::Prefill
    });
    assert!(phase.untagged.is_empty(), "untagged dispatches: {phase}");
    assert!(
        phase.inconsistent.is_empty(),
        "inconsistent dispatches: {phase}"
    );
    // Device init turns the parameter off where the tile or its pin is missing, so on here means the
    // layout probe refused a card that has both: a failure, not a kernel the card cannot take.
    assert!(
        !be.tuning().flash_cm8 || be.attn_cm8_ready(),
        "the device has the 8x8x16 tile and its layout probe refused it"
    );
    let facts = &be.tuning_report().device;
    AttnRun {
        got,
        stem: expected_stem(
            case,
            be.max_shared_memory_bytes(),
            be.tuning().flash_force_bm32,
        ),
        tags: be.precision_log().tags(),
        coopmat: be.caps().f16_coopmat(),
        attn_cm8: be.attn_cm8_ready(),
        mla_sg: crate::kernels::mla_sg_tier(be.tuning(), be.caps()),
        mrows_sg: be.tuning().attn_mrows_subgroup,
        unit: CoopmatUnit::of(facts.arch),
        chunk: crate::attn_chunk::static_chunk(case.kv, be.tuning().attn_decode_min_chunk),
        device: format!(
            "{} ({}, {})",
            facts.name,
            facts.arch,
            facts.driver.as_deref().unwrap_or("no driver id")
        ),
    }
}

/// Run an `Op::Attention` case on `inp` with the score scale `scale`. Q is uploaded as f32 and
/// cast to the f16 tensor attention reads (exact: its values are f16), and the output read back
/// through a copy, so Q and the output are internal tensors as the flash tier needs.
pub(super) fn run_attention(case: &AttnCase, inp: &AttnInputs, scale: f32) -> Option<AttnRun> {
    let be = backend(case)?;
    let n = case.rows * case.nh * case.hd;
    let cache = inp.cap * case.nkv * case.hd;
    let mut g = Graph::new();
    let qin = g.input(TensorDesc::new(vec![n], DType::F32));
    let q = g.internal(TensorDesc::new(vec![n], DType::F16));
    let kc = g.input(TensorDesc::new(vec![cache], DType::F16));
    let vc = g.input(TensorDesc::new(vec![cache], DType::F16));
    let dst = g.internal(TensorDesc::new(vec![n], DType::F32));
    let out = g.output(TensorDesc::new(vec![n], DType::F32));
    let copy = |src, dst| Op::Copy {
        src,
        src_off: 0,
        dst,
        dst_off: 0,
        n: n as u32,
    };
    g.push(copy(qin, q));
    g.push(Op::Attention {
        q,
        k_cache: kc,
        v_cache: vc,
        dst,
        rows: case.rows as u32,
        kv_len: case.kv as u32,
        n_head: case.nh as u32,
        n_kv: case.nkv as u32,
        head_dim: case.hd as u32,
        scale,
        mask: AttnMask::Causal,
        pos: case.pos() as u32,
        sinks: None,
        key_bias: None,
        comp: None,
    });
    g.push(copy(dst, out));
    let got = infr_testkit::run_graph(
        &be,
        &g,
        &[
            (qin, infr_testkit::f32_bytes(&inp.q)),
            (kc, infr_testkit::f16_bytes(&inp.k)),
            (vc, infr_testkit::f16_bytes(&inp.v)),
        ],
        out,
        n,
    );
    Some(finish(&be, case, got))
}

/// Run a latent attention case.
fn run_mla(case: &AttnCase, inp: &MlaInputs) -> Option<AttnRun> {
    let be = backend(case)?;
    let qd = MLA_NOPE + MLA_ROPE;
    let key_len = MLA_LORA + MLA_ROPE;
    let n = case.rows * case.nh * MLA_VHD;
    let mut g = Graph::new();
    let q = g.input(TensorDesc::new(vec![case.rows * case.nh * qd], DType::F32));
    let kc = g.input(TensorDesc::new(vec![inp.cap * key_len], DType::F16));
    let wk = g.weight(TensorDesc::new(vec![inp.wk.len()], DType::F32));
    let wv = g.weight(TensorDesc::new(vec![inp.wv.len()], DType::F32));
    let ff = inp
        .freq_factors
        .as_ref()
        .map(|v| g.weight(TensorDesc::new(vec![v.len()], DType::F32)));
    let kb = inp
        .key_bias
        .as_ref()
        .map(|v| g.input(TensorDesc::new(vec![v.len()], DType::F32)));
    let dst = g.output(TensorDesc::new(vec![n], DType::F32));
    g.push(Op::Mla {
        q,
        k_cache: kc,
        wk_b: wk,
        wv_b: wv,
        dst,
        rows: case.rows as u32,
        kv_len: case.kv as u32,
        n_head: case.nh as u32,
        q_head_dim: qd as u32,
        kv_lora_rank: MLA_LORA as u32,
        qk_nope_dim: MLA_NOPE as u32,
        qk_rope_dim: MLA_ROPE as u32,
        v_head_dim: MLA_VHD as u32,
        scale: mla_scale() as f32,
        mask: AttnMask::Causal,
        pos: case.pos() as u32,
        theta: 10_000.0,
        freq_factors: ff,
        key_bias: kb,
        sinks: None,
    });
    let mut bindings = vec![
        (q, infr_testkit::f32_bytes(&inp.q)),
        (kc, infr_testkit::f16_bytes(&inp.cache)),
        (wk, infr_testkit::f32_bytes(&inp.wk)),
        (wv, infr_testkit::f32_bytes(&inp.wv)),
    ];
    if let (Some(id), Some(vals)) = (ff, inp.freq_factors.as_deref()) {
        bindings.push((id, infr_testkit::f32_bytes(vals)));
    }
    if let (Some(id), Some(vals)) = (kb, inp.key_bias.as_deref()) {
        bindings.push((id, infr_testkit::f32_bytes(vals)));
    }
    let got = infr_testkit::run_graph(&be, &g, &bindings, dst, n);
    Some(finish(&be, case, got))
}

/// Run an `attn.comp` case through `Recorder::attention`: Q, K and V in f32, `rows` rows
/// attending themselves.
fn run_online(case: &AttnCase, inp: &AttnInputs) -> Option<AttnRun> {
    let be = backend(case)?;
    let n = case.rows * case.nh * case.hd;
    let kv = case.kv * case.nkv * case.hd;
    let upload = |v: &[f32]| -> Box<dyn Buffer> {
        let b = be
            .alloc(v.len() * 4, BufferUsage::Activations)
            .expect("alloc");
        be.upload(b.as_ref(), bytemuck::cast_slice(v))
            .expect("upload");
        b
    };
    let (q, k, v) = (upload(&inp.q), upload(&inp.k[..kv]), upload(&inp.v[..kv]));
    let o = be.alloc(n * 4, BufferUsage::Activations).expect("alloc");
    // `Recorder::attention` is called directly, not lowered from a graph, so the precision log
    // has no op to file its dispatch under: open one standing for it, as the adapter would.
    let mut g = Graph::new();
    let f32_tensor = |g: &mut Graph, len| g.input(TensorDesc::new(vec![len], DType::F32));
    let (gq, gk, gv) = (
        f32_tensor(&mut g, n),
        f32_tensor(&mut g, kv),
        f32_tensor(&mut g, kv),
    );
    let gdst = g.output(TensorDesc::new(vec![n], DType::F32));
    let op = Op::Attention {
        q: gq,
        k_cache: gk,
        v_cache: gv,
        dst: gdst,
        rows: case.rows as u32,
        kv_len: case.kv as u32,
        n_head: case.nh as u32,
        n_kv: case.nkv as u32,
        head_dim: case.hd as u32,
        scale: (case.hd as f32).sqrt().recip(),
        mask: AttnMask::Causal,
        pos: 0,
        sinks: None,
        key_bias: None,
        comp: None,
    };
    g.push(op.clone());
    be.precision_log().begin_op(&g, 0, &op);
    let rec = be.recorder().expect("a recorder");
    rec.attention(
        q.as_ref(),
        k.as_ref(),
        v.as_ref(),
        o.as_ref(),
        case.rows,
        case.nh,
        case.nkv,
        case.hd,
    );
    rec.finish().expect("the attention dispatch");
    be.precision_log().end_op();
    let mut got = vec![0.0f32; n];
    be.download(o.as_ref(), bytemuck::cast_slice_mut(&mut got))
        .expect("download");
    Some(finish(&be, case, got))
}

/// Run the 576/512 latent-attention flash core (`Recorder::mla_flash_576_512`) directly: Q is
/// `[rows, nh, 576]` f16, K/V share the `[cap, 576]` f16 latent cache (values read from the first
/// 512 columns at row stride 576), output is `[rows, nh, 512]` f32.
pub(super) fn run_mla_flash(case: &AttnCase, inp: &AttnInputs, scale: f32) -> Option<AttnRun> {
    let be = backend(case)?;
    if !be.caps().f16_coopmat() || be.caps().subgroup_min > 32 || 32 > be.caps().subgroup_max {
        return Some(finish(&be, case, Vec::new()));
    }
    let hd_k = case.hd_k();
    let hd_v = case.hd;
    let bm = crate::recorder::MLA_FLASH_BM as usize;
    let mpad = case.rows.div_ceil(bm) * bm;
    let n_splits = case.splits();

    let mut q_pad = vec![0.0f32; mpad * case.nh * hd_k];
    q_pad[..inp.q.len()].copy_from_slice(&inp.q);
    let q_bytes = infr_testkit::f16_bytes(&q_pad);
    let k_bytes = infr_testkit::f16_bytes(&inp.k);

    let q_buf = be
        .alloc(q_bytes.len(), BufferUsage::Activations)
        .expect("alloc q");
    be.upload(q_buf.as_ref(), &q_bytes).expect("upload q");
    let k_buf = be
        .alloc(k_bytes.len(), BufferUsage::Activations)
        .expect("alloc k");
    be.upload(k_buf.as_ref(), &k_bytes).expect("upload k");
    let out_buf = be
        .alloc(mpad * case.nh * hd_v * 4, BufferUsage::Activations)
        .expect("alloc out");
    let pm_buf = be
        .alloc(n_splits * mpad * case.nh * 4, BufferUsage::Activations)
        .expect("alloc pm");
    let pl_buf = be
        .alloc(n_splits * mpad * case.nh * 4, BufferUsage::Activations)
        .expect("alloc pl");
    let po_buf = (n_splits > 1).then(|| {
        be.alloc(
            n_splits * mpad * case.nh * hd_v * 4,
            BufferUsage::Activations,
        )
        .expect("alloc po")
    });

    // `Recorder::mla_flash_576_512` is invoked directly here, so open a precision-log op standing
    // for it, just as `run_online` does for `Recorder::attention`.
    let mut g = Graph::new();
    let gq = g.input(TensorDesc::new(vec![inp.q.len()], DType::F16));
    let gk = g.input(TensorDesc::new(vec![inp.k.len()], DType::F16));
    let gdst = g.output(TensorDesc::new(
        vec![case.rows * case.nh * hd_v],
        DType::F32,
    ));
    let op = Op::Attention {
        q: gq,
        k_cache: gk,
        v_cache: gk,
        dst: gdst,
        rows: case.rows as u32,
        kv_len: case.kv as u32,
        n_head: case.nh as u32,
        n_kv: 1,
        head_dim: hd_v as u32,
        scale,
        mask: AttnMask::Causal,
        pos: case.pos() as u32,
        sinks: None,
        key_bias: None,
        comp: None,
    };
    g.push(op.clone());
    be.precision_log().begin_op(&g, 0, &op);
    let rec = be.recorder().expect("a recorder");
    rec.mla_flash_576_512(
        q_buf.as_ref(),
        k_buf.as_ref(),
        k_buf.as_ref(),
        out_buf.as_ref(),
        po_buf.as_deref(),
        pm_buf.as_ref(),
        pl_buf.as_ref(),
        case.rows as u32,
        case.kv as u32,
        case.nh as u32,
        case.pos() as u32,
        scale,
        n_splits as u32,
    );
    rec.finish().expect("the mla flash dispatch");
    be.precision_log().end_op();

    let mut raw = vec![0.0f32; mpad * case.nh * hd_v];
    be.download(out_buf.as_ref(), bytemuck::cast_slice_mut(&mut raw))
        .expect("download");
    raw.truncate(case.rows * case.nh * hd_v);
    Some(finish(&be, case, raw))
}

/// The inputs a case runs on, by its kind.
pub(super) enum CaseInputs {
    Attention(AttnInputs),
    Mla(MlaInputs),
}

pub(super) fn case_inputs(case: &AttnCase, seed: u64) -> CaseInputs {
    match case.kind {
        Kind::Mla { .. } => CaseInputs::Mla(mla_inputs(case, seed)),
        Kind::Attention | Kind::MlaFlash if case.ramp => {
            CaseInputs::Attention(ramp_inputs(case, seed))
        }
        Kind::Attention | Kind::MlaFlash => CaseInputs::Attention(attn_inputs(case, seed)),
        Kind::Online => CaseInputs::Attention(f32_inputs(case, seed)),
    }
}

/// Run `case` on `inp` (an `Op::Attention` case at `scale`).
pub(super) fn run_case(case: &AttnCase, inp: &CaseInputs, scale: f32) -> Option<AttnRun> {
    match (case.kind, inp) {
        (Kind::Attention, CaseInputs::Attention(a)) => run_attention(case, a, scale),
        (Kind::MlaFlash, CaseInputs::Attention(a)) => run_mla_flash(case, a, scale),
        (Kind::Online, CaseInputs::Attention(a)) => run_online(case, a),
        (Kind::Mla { .. }, CaseInputs::Mla(m)) => run_mla(case, m),
        _ => panic!("{}: inputs of another kind", case.label()),
    }
}

/// What the shape of a case's reference and floor takes from the device that ran it.
#[derive(Clone, Copy)]
pub(super) struct Ran<'a> {
    pub(super) stem: &'a str,
    pub(super) chunk: usize,
    pub(super) unit: CoopmatUnit,
    /// The query rows the reference and the floor cover, or every row.
    pub(super) rows: Option<&'a [usize]>,
}

impl AttnRun {
    pub(super) fn ran(&self) -> Ran<'_> {
        Ran {
            stem: &self.stem,
            chunk: self.chunk,
            unit: self.unit,
            rows: None,
        }
    }
}

/// The reference and the floor of `case` on `inp`, for a run `ran` that dispatched `prec`, with
/// the op given `scale` and the reference taking `ref_scale` (the two differ only in a planted
/// fault).
pub(super) fn reference_and_floor(
    case: &AttnCase,
    inp: &CaseInputs,
    ran: Ran<'_>,
    prec: &Precision,
    scale: f32,
    ref_scale: f64,
) -> Result<(RowRef, Vec<f32>, AttnOrder), String> {
    let order = attn_order_of(ran.stem, case, Some(ran.chunk));
    let rows: Vec<usize> = ran
        .rows
        .map_or_else(|| (0..case.rows).collect(), <[usize]>::to_vec);
    match inp {
        CaseInputs::Attention(a) => {
            let r = roundings(prec)?;
            let reference = attention_reference_rows(case, a, prec, &order, ref_scale, &rows)?;
            let floor = attention_floor_rows(case, a, &r, &order, ran.unit, scale, &rows);
            Ok((reference, floor, order))
        }
        CaseInputs::Mla(m) => Ok((
            mla_reference(case, m, prec, &order, &rows)?,
            mla_floor(case, m, &order, &rows),
            order,
        )),
    }
}

/// A run's output against its reference: the dispatch, the bound, and the RMS against the floor
/// of the kernel's shape. `got` is the output to score, which a planted fault replaces.
fn score_run(
    case: &AttnCase,
    inp: &CaseInputs,
    run: &AttnRun,
    got: &[f32],
) -> Result<Score, String> {
    let (prec, _) = check_dispatch(&run.tags, &run.stem)?;
    let scale = scale_f32(case.hd_k());
    let (reference, floor, _) =
        reference_and_floor(case, inp, run.ran(), &prec, scale, f64::from(scale))?;
    let floor = reference.score(&floor).rms_ratio;
    Ok(reference.score(got).with_floor(floor))
}

/// `got`, the output of `attn.comp` (`attention`) for `t` rows of `nh` heads over themselves
/// (`kv` heads `nkv`, head dim `hd`, Q, K and V in f32), held to the reference of its descriptor
/// and to the floor of its shape, as the `attn_online` cases are. For the tests that drive the
/// kernel through `VulkanBackend::attention` and `Recorder::attention` to check its grid: this is
/// their value check.
pub fn check_online_attention(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    (t, nh, nkv, hd): (usize, usize, usize, usize),
    got: &[f32],
) -> Result<Score, String> {
    let case = AttnCase {
        family: "attn_online",
        kind: Kind::Online,
        rows: t,
        kv: t,
        nh,
        nkv,
        hd,
        stem: "attention",
        no_coopmat: false,
        ramp: false,
        tune: &[],
    };
    let inp = AttnInputs {
        q: q.to_vec(),
        k: k.to_vec(),
        v: v.to_vec(),
        cap: t,
    };
    let prec = crate::precision::ATTN_F32_Q;
    let order = attn_order_of(case.stem, &case, None);
    let reference = attention_reference(&case, &inp, &prec, &order, 1.0 / (hd as f64).sqrt())?;
    let floor = attention_floor(
        &case,
        &inp,
        &roundings(&prec)?,
        &order,
        CoopmatUnit::Unmodelled,
        scale_f32(hd),
    );
    let floor = reference.score(&floor).rms_ratio;
    let score = reference.score(got).with_floor(floor);
    score.verdict()?;
    Ok(score)
}

/// Why a family does not run on a device, or `None` where it does.
pub(super) fn unreachable_reason(case: &AttnCase, run: &AttnRun) -> Option<&'static str> {
    if case.family == "attn_flash" && !run.coopmat {
        return Some("the device runs no cooperative matrices, so prefill takes attn_nc_fa");
    }
    if case.family == "attn_flash_cm8" && !run.attn_cm8 {
        return Some("the device has no verified 8x8x16 f16 cooperative matrix at subgroup 8");
    }
    if case.stem.ends_with("_sg16") && run.mrows_sg != 16 {
        return Some(
            "the device cannot pin subgroup width 16, so attn_mrows runs the 32-lane build",
        );
    }
    (matches!(case.kind, Kind::Mla { sg: true, .. }) && !run.mla_sg).then_some(
        "the device cannot pin the subgroup width mla_sg's fixup sums, so latent attention takes mla",
    )
}

/// Run every case of the family `id` and hold each to its bound. A case whose kernel the device
/// cannot take ([`unreachable_reason`]) is printed as skipped, with why; every other case runs,
/// and a device that stops opening after the first case fails the family.
pub(super) fn run_attention_family(id: &str) {
    assert!(CASE_IDS.contains(&id), "{id} is not an attention case id");
    let (mut ran, mut skipped) = (0, 0);
    let mut failures = Vec::new();
    let (mut worst, mut worst_rms) = (0.0f64, 0.0f64);
    let mut device = None;
    for case in cases().into_iter().filter(|c| c.family == id) {
        match family_of(case.stem) {
            Ok(f) if f == id => {}
            Ok(f) => {
                failures.push(format!(
                    "{}: `{}` is filed under `{f}`",
                    case.label(),
                    case.stem
                ));
                continue;
            }
            Err(why) => {
                failures.push(format!("{}: {why}", case.label()));
                continue;
            }
        }
        let inp = case_inputs(&case, 0x5f);
        let Some(r) = run_case(&case, &inp, scale_f32(case.hd_k())) else {
            assert!(
                ran + skipped == 0,
                "{id}: no device opened for `{}` after {} cases",
                case.label(),
                ran + skipped
            );
            infr_testkit::note_skip(&format_args!("{id}: no Vulkan device"));
            return;
        };
        // A case whose kernel the device cannot take is skipped with why; the rest still run.
        if let Some(why) = unreachable_reason(&case, &r) {
            infr_testkit::note_skip(&format_args!(
                "{id} {} on {}: {why}",
                case.label(),
                r.device
            ));
            skipped += 1;
            device = Some(r.device);
            continue;
        }
        ran += 1;
        match score_run(&case, &inp, &r, &r.got) {
            Ok(score) => {
                let verdict = score.verdict();
                let unit = if matches!(
                    r.unit,
                    CoopmatUnit::Unmodelled | CoopmatUnit::Rdna4 | CoopmatUnit::Xe1
                ) && id == "attn_flash"
                {
                    "; attention tiles are not modelled on this coopmat unit, floored as sequential"
                } else {
                    ""
                };
                say!(
                    "{id} {:<36} {:<22} {} {score}{unit}",
                    case.label(),
                    r.stem,
                    if verdict.is_ok() { "PASS" } else { "FAIL" }
                );
                worst = worst.max(score.worst_ratio);
                worst_rms = worst_rms.max(score.rms_over_floor());
                if let Err(why) = verdict {
                    failures.push(format!("{} `{}`: {why}", case.label(), r.stem));
                }
            }
            Err(why) => failures.push(format!("{} `{}`: {why}", case.label(), r.stem)),
        }
        device = Some(r.device);
    }
    let device = device.as_deref().unwrap_or("no device");
    if ran == 0 && skipped > 0 {
        infr_testkit::note_skip(&format_args!(
            "{id} on {device}: none of its {skipped} cases reaches its kernel there"
        ));
    } else {
        say!(
            "RAN {id} on {device}: {ran} cases ({skipped} skipped), worst ratio to the bound \
             {worst:.4}, worst RMS over its floor {worst_rms:.3}"
        );
    }
    assert!(failures.is_empty(), "{id}:\n{}", failures.join("\n"));
}
