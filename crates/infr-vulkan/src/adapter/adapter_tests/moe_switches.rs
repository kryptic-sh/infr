//! The tuning switches of the MoE routes.

use super::moe_precision::moe_precision;
use super::quant_blocks::{deq_q4k, deq_q8, q4k, q8_0};
use super::*;

/// The tuning parameter `quant_q8.experts_hi` through the batched MoE lowering, Q4_K experts,
/// four token rows carrying a massive activation. On (the default, and set on explicitly) both
/// stages' quantizers and GEMMs take their outlier builds and the output has the same bits
/// either way; off, no outlier build is made, and the rows with a massive activation land at
/// least four times further from the f64 reference of the float experts (dequantized weights,
/// unquantized activations) than the default does. The precision report holds each expert stage
/// to the quantizer that wrote its input, so the outlier GEMMs read outlier codes and the
/// plain ones plain codes ([`moe_precision()`]).
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn moe_ffn_batched_experts_hi_switch() {
    let backend = |hi: Option<bool>| {
        let mut cfg = crate::test_config();
        // Keep batched Q4_K experts on `matmul_mmq_experts_with` so `quant_q8.experts_hi` runs.
        cfg.kernels.vulkan.tune.pin("moe.coopmat_experts", "false");
        if let Some(on) = hi {
            cfg.kernels
                .vulkan
                .tune
                .entries
                .push(infr_core::config::TuneEntry {
                    key: "quant_q8.experts_hi".into(),
                    value: on.to_string(),
                    level: infr_core::config::TuneLevel::Cli,
                });
        }
        infr_testkit::gpu_or_skip_noted(VulkanBackend::new_with(std::sync::Arc::new(cfg)))
    };
    let Some(be_default) = backend(None) else {
        return; // no GPU — self-skip
    };
    if !be_default.caps().i8_dot {
        // The batched expert GEMMs, plain and outlier builds alike, need an int8 dot.
        infr_testkit::note_skip(&"moe_ffn_batched_experts_hi_switch: no int8 dot here");
        return;
    }
    let (ne, n_expert, n_used, nff, rows) = (256usize, 4usize, 2usize, 256usize, 16usize);
    let f = |i: usize, s: f32| (i as f32 * s).sin() * 0.5;
    let router: Vec<f32> = (0..n_expert * ne)
        .map(|i| f(i, 0.037) + (i / ne) as f32 * 0.15)
        .collect();
    let bank = |s: f32, n: usize| (0..n).map(|i| f(i, s) * 0.3).collect::<Vec<f32>>();
    let rq = q8_0(&router);
    let (gq, uq, dq) = (
        q4k(&bank(0.017, n_expert * nff * ne)),
        q4k(&bank(0.023, n_expert * nff * ne)),
        q4k(&bank(0.029, n_expert * ne * nff)),
    );
    let (rd, gd, ud, dd) = (deq_q8(&rq), deq_q4k(&gq), deq_q4k(&uq), deq_q4k(&dq));
    let mut x: Vec<f32> = (0..rows * ne).map(|i| f(i, 0.11) * 0.2 + 0.01).collect();
    // One massive activation at each byte position of a packed word (lane % 4: 3, 0, 1, 2).
    x[7] = 60.0;
    x[3 * ne + 100] = -40.0;
    x[5 * ne + 33] = 50.0;
    x[9 * ne + 66] = -45.0;
    let massive = [0usize, 3, 5, 9];

    // The f64 reference: the router's own selection, float experts, no activation rounding.
    let dot = |w: &[f32], v: &[f64]| w.iter().zip(v).map(|(&a, &b)| a as f64 * b).sum::<f64>();
    let mut want = vec![0f64; rows * ne];
    for t in 0..rows {
        let xr: Vec<f64> = x[t * ne..(t + 1) * ne].iter().map(|&v| v as f64).collect();
        let logits: Vec<f64> = (0..n_expert)
            .map(|e| dot(&rd[e * ne..(e + 1) * ne], &xr))
            .collect();
        let maxl = logits.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let probs: Vec<f64> = logits.iter().map(|&v| (v - maxl).exp()).collect();
        let mut idx: Vec<usize> = (0..n_expert).collect();
        idx.sort_by(|&a, &b| probs[b].total_cmp(&probs[a]));
        idx.truncate(n_used);
        let wsum: f64 = idx.iter().map(|&e| probs[e]).sum();
        for &e in &idx {
            let (gs, ds) = (e * nff * ne, e * ne * nff);
            let act: Vec<f64> = (0..nff)
                .map(|j| {
                    let g = dot(&gd[gs + j * ne..gs + (j + 1) * ne], &xr);
                    let u = dot(&ud[gs + j * ne..gs + (j + 1) * ne], &xr);
                    g / (1.0 + (-g).exp()) * u
                })
                .collect();
            for i in 0..ne {
                want[t * ne + i] +=
                    probs[e] / wsum * dot(&dd[ds + i * nff..ds + (i + 1) * nff], &act);
            }
        }
    }

    let run = |be_: &VulkanBackend| -> (Vec<f32>, Vec<&'static str>) {
        be_.record_precision();
        be_.op_phase(infr_core::precision::Phase::Prefill);
        let mut g = Graph::new();
        let xi = g.input(TensorDesc::new(vec![rows, ne], DType::F32));
        let ri = g.weight(TensorDesc::new(vec![n_expert, ne], DType::Q8_0));
        let gi = g.weight(TensorDesc::new(vec![n_expert, nff, ne], DType::Q4K));
        let ui = g.weight(TensorDesc::new(vec![n_expert, nff, ne], DType::Q4K));
        let di = g.weight(TensorDesc::new(vec![n_expert, ne, nff], DType::Q4K));
        let yi = g.output(TensorDesc::new(vec![rows, ne], DType::F32));
        g.push(Op::MoeFfn {
            x: xi,
            router_x: xi,
            router: ri,
            gate_exps: gi,
            up_exps: ui,
            down_exps: di,
            in_scale: None,
            down_scale: None,
            fused_gate_up: false,
            dst: yi,
            ne: ne as u32,
            n_expert: n_expert as u32,
            n_used: n_used as u32,
            n_ff_exp: nff as u32,
            scale: 1.0,
            act: Activation::Silu,
            gating: infr_core::graph::MoeGating::Softmax,
            norm_w: true,
            weight_before: false,
            ep_band: None,
            exp_probs_b: None,
            router_b: None,
            gate_exps_b: None,
            up_exps_b: None,
            down_exps_b: None,
            n_expert_groups: 0,
            n_expert_groups_used: 0,
            swiglu_clamp: None,
            expert_ids: None,
            ungated: false,
            router_ne: 0,
        });
        let mk = |bytes: &[u8], usage| {
            let b = be_.alloc(bytes.len(), usage).unwrap();
            be_.upload(b.as_ref(), bytes).unwrap();
            b
        };
        let xb = mk(bytemuck::cast_slice(&x), BufferUsage::Activations);
        let (rb, gb) = (mk(&rq, BufferUsage::Weights), mk(&gq, BufferUsage::Weights));
        let (ub, db) = (mk(&uq, BufferUsage::Weights), mk(&dq, BufferUsage::Weights));
        let yb = be_.alloc(rows * ne * 4, BufferUsage::Activations).unwrap();
        let plan = be_.compile(&g).unwrap();
        let mut bind = Bindings::new();
        for (t, b) in [
            (xi, &xb),
            (ri, &rb),
            (gi, &gb),
            (ui, &ub),
            (di, &db),
            (yi, &yb),
        ] {
            bind.bind(t, b.as_ref());
        }
        be_.execute(plan.as_ref(), &bind).unwrap();
        let mut got = vec![0f32; rows * ne];
        be_.download(yb.as_ref(), bytemuck::cast_slice_mut(&mut got))
            .unwrap();
        // Each expert stage's GEMMs computed on the quantizer its kernels were built for.
        let hi = be_.built_kernel_names().iter().any(|k| k.ends_with("_hi"));
        let quant = if hi {
            crate::precision::Q8_OUTLIER
        } else {
            crate::precision::Q8_PLAIN
        };
        for (part, p, k) in moe_precision(be_, infr_core::precision::Phase::Prefill) {
            if part != Part::Router {
                assert_eq!(p, crate::precision::int8(quant), "{part:?} {k}");
            }
        }
        (got, be_.built_kernel_names())
    };
    let (y_default, k_default) = run(&be_default);
    drop(be_default);
    let (y_off, k_off) = run(&backend(Some(false)).expect("the GPU found above"));
    let (y_on, k_on) = run(&backend(Some(true)).expect("the GPU found above"));

    assert!(
        k_off.iter().all(|k| !k.ends_with("_hi")),
        "switch off: built an outlier kernel: {k_off:?}"
    );
    assert_eq!(
        k_on, k_default,
        "switch on: other kernels than the default's"
    );
    let ndiff = y_on
        .iter()
        .zip(&y_default)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    assert_eq!(
        ndiff, 0,
        "switch on: {ndiff} outputs differ from the default's"
    );
    // With the q8 quantize hoisted to once per row, `quant_q8_hi` is the outlier quantizer for
    // both stages (gate/up rows and the packed down input) and `gather_rows` is the hoisted
    // gate/up gather; that the gate/up GEMMs read outlier codes is held above by `moe_precision`'s
    // Q8_OUTLIER claim on `Part::ExpertsGateUp` and by the `_hi` expert GEMM build below.
    for k in ["quant_q8_hi", "gather_rows"] {
        assert!(
            k_default.contains(&k),
            "the default: {k} not built: {k_default:?}"
        );
    }
    assert!(
        k_default
            .iter()
            .any(|k| k.starts_with("native_gemm_mmq_q4k_") && k.ends_with("_hi")),
        "the default: no outlier expert GEMM built: {k_default:?}"
    );
    let err = |y: &[f32], t: usize| {
        (0..ne)
            .map(|i| (y[t * ne + i] as f64 - want[t * ne + i]).powi(2))
            .sum::<f64>()
            .sqrt()
    };
    for t in 0..rows {
        let (def, off) = (err(&y_default, t), err(&y_off, t));
        eprintln!(
            "row {t}: error against the float reference {def:.3e} default, {off:.3e} off \
             (off / default {:.1})",
            off / def
        );
        if massive.contains(&t) {
            assert!(
                def * 4.0 < off,
                "row {t} carries a massive activation: {def:.3e} default, {off:.3e} off"
            );
        }
    }
}

/// Whether a kernel-cache name carries `seg` as one of its `_`-separated parts. A variant
/// suffix can follow the one a test looks for (`native_mmv_mrow_q4k_o4_m4_res_packed_meta` is
/// the fused residual GEMV), so a suffix match misses it.
fn has_name_segment(name: &str, seg: &str) -> bool {
    name.split('_').any(|s| s == seg)
}

/// [`has_name_segment`] against Q4_K int8 decode GEMV names from their selectors, with and
/// without the fused residual: the four-outputs rows<=4 multi-row build, its packed-metadata
/// twin, its fused-quant twin, and the four-warp multi-warp build's `-DSG=16` twin. All but the
/// first carry a variant suffix after `_res`.
#[test]
fn name_segment_finds_res_before_a_variant_suffix() {
    let names = |res: bool| {
        [
            crate::kernels::native_mmv_mrow_variant_spv(DType::Q4K, true, true, res),
            crate::kernels::native_mmv_mrow_packed_meta_spv(DType::Q4K, true, true, res),
            crate::kernels::native_mmv_mrow_variant_fuseq_spv(DType::Q4K, true, true, res),
            crate::kernels::native_mmv_mw_spv(DType::Q4K, res, 4, true),
        ]
        .map(|v| v.expect("a Q4_K build").0)
    };
    for n in names(true) {
        assert!(has_name_segment(n, "res"), "{n}");
    }
    for n in names(false) {
        assert!(!has_name_segment(n, "res"), "{n}");
    }
}

/// Build the config for [`moe_decode_float_switch`]: pin the fp32 K-quant decode GEMVs off
/// (`gemv.kq_warp`, `gemv.kq_fma`) and pin `mmv_mw.decode_int8` to `!off_everywhere` so device
/// rows that bypass or disable Q4_K int8 decode (Intel Xe1, NVIDIA MX550, RDNA4 RADV) do not
/// mask `mmv_mw.moe_float`, while leaving `mmv_mw.moe_float` at its real default when `None`.
fn moe_decode_float_switch_config(
    mut cfg: infr_core::config::Config,
    moe_float: Option<bool>,
    off_everywhere: bool,
) -> infr_core::config::Config {
    cfg.kernels.vulkan.tune.pin("gemv.kq_warp", "false");
    cfg.kernels.vulkan.tune.pin("gemv.kq_fma", "false");
    cfg.kernels.vulkan.tune.pin(
        "mmv_mw.decode_int8",
        if off_everywhere { "false" } else { "true" },
    );
    if let Some(on) = moe_float {
        cfg.kernels
            .vulkan
            .tune
            .entries
            .push(infr_core::config::TuneEntry {
                key: "mmv_mw.moe_float".into(),
                value: on.to_string(),
                level: infr_core::config::TuneLevel::Cli,
            });
    }
    cfg
}

/// [`moe_decode_float_switch_config`] overrides device rows that bypass or disable Q4_K int8
/// decode on Xe1, MX550, RDNA4 RADV and RDNA3 RADV so Q4_K decode routes to `mmv_mw` when
/// `moe_float = false` and leaves it off when `moe_float = true` or `off_everywhere = true`.
#[test]
fn moe_decode_float_switch_config_routes_q4k_to_mmv_on_all_device_rows() {
    for id in [
        "intel-rplu-igpu-anv",
        "mx550-nvidia",
        "rx9060xt-radv",
        "rx7900xtx-radv",
    ] {
        let facts = crate::tuning::tests::fixture(id);
        let caps = infr_core::backend::Capabilities {
            i8_dot: facts.dot_accelerated,
            ..Default::default()
        };
        let resolve = |moe_float, off_everywhere| {
            let cfg = moe_decode_float_switch_config(
                infr_core::config::Config::default(),
                moe_float,
                off_everywhere,
            );
            crate::tuning::resolve::resolve(&facts, &cfg)
                .expect("tuning resolves")
                .tuning
        };

        for (moe_float, off_everywhere) in [
            (None, false),
            (Some(false), false),
            (Some(true), false),
            (None, true),
        ] {
            let t = resolve(moe_float, off_everywhere);
            assert!(
                kq_warp_choice(
                    t.gemv_kq_warp,
                    t.gemv_kq_warp_rows,
                    t.gemv_kq_warp_act,
                    DType::Q4K,
                    1,
                    2048,
                    0,
                    false,
                    false,
                )
                .is_none(),
                "{id}: gemv.kq_warp must be pinned off"
            );
            assert!(
                kq_fma_choice(t.gemv_kq_fma, DType::Q4K, 1, 2048, 0, false, false).is_none(),
                "{id}: gemv.kq_fma must be pinned off"
            );
            let want_decode_int8 = !off_everywhere;
            assert_eq!(
                t.mmv_decode_int8(DType::Q4K),
                want_decode_int8,
                "{id}: mmv_mw.decode_int8@q4_k for off_everywhere={off_everywhere}"
            );
            assert_eq!(
                t.mmv_mw_moe_float,
                moe_float.unwrap_or(true),
                "{id}: mmv_mw.moe_float for moe_float={moe_float:?}"
            );
            for (in_f, out_f, res) in [(2048, 1024, false), (2048, 2048, true)] {
                let mw_choice = mmv_mw_choice(&caps, &t, DType::Q4K, in_f, out_f, res);
                assert_eq!(
                    mw_choice, want_decode_int8,
                    "{id} ({in_f}x{out_f}, res={res}): mmv_mw_choice for off_everywhere={off_everywhere}"
                );
                let moe_uses_int8 = !t.mmv_mw_moe_float && mw_choice;
                let want_moe_int8 = moe_float == Some(false) && !off_everywhere;
                assert_eq!(
                    moe_uses_int8, want_moe_int8,
                    "{id} ({in_f}x{out_f}, res={res}): MoE Q4_K decode int8 route for ({moe_float:?}, {off_everywhere})"
                );
            }
        }
    }
}

/// The tuning parameter `mmv_mw.moe_float` on two decode graphs (one row, two Q4_K `Linear`s
/// at int8-GEMV size, one with its residual `Add` fused in): one also running a routed-expert
/// `MoeFfn`, one without, and the MoE graph cut as the multi-GPU wrappers cut it
/// (`crate::multi::segment`) to a segment holding the `Linear`s and not the `MoeFfn`. On (the
/// default, and set on explicitly), the MoE graph and its segment build exactly the kernels of
/// `mmv_mw.decode_int8 = false` (no int8 GEMV) and get its output bits; the dense graph
/// builds the kernels of the switch set off and gets its bits. Set off, every graph takes the
/// int8 GEMV at both decode sites.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn moe_decode_float_switch() {
    // `None`: the default configuration; `Some(on)`: the parameter set; `mmv_mw.decode_int8`
    // pinned off for every format when `off_everywhere`.
    let backend = |moe_float: Option<bool>, off_everywhere: bool| {
        let cfg = moe_decode_float_switch_config(crate::test_config(), moe_float, off_everywhere);
        infr_testkit::gpu_or_skip_noted(VulkanBackend::new_with(std::sync::Arc::new(cfg)))
    };
    let Some(probe) = backend(None, false) else {
        return; // no GPU — self-skip
    };
    if !probe.caps().i8_dot {
        infr_testkit::note_skip(&"moe_decode_float_switch: no int8 dot here");
        return;
    }
    drop(probe);
    let (ne, out2, n_expert, n_used, nff) = (2048usize, 1024usize, 4usize, 2usize, 256usize);
    let f = |i: usize, s: f32| (i as f32 * s).sin() * 0.5;
    let x: Vec<f32> = (0..ne).map(|i| f(i, 0.11) * 0.2 + 0.01).collect();
    let w1 = q4k(&(0..ne * ne).map(|i| f(i, 0.013) * 0.3).collect::<Vec<_>>());
    let w2 = q4k(&(0..out2 * ne)
        .map(|i| f(i, 0.019) * 0.3)
        .collect::<Vec<_>>());
    let router = q8_0(
        &(0..n_expert * ne)
            .map(|i| f(i, 0.037) + (i / ne) as f32 * 0.15)
            .collect::<Vec<_>>(),
    );
    let bank = |s: f32| {
        q4k(&(0..n_expert * nff * ne)
            .map(|i| f(i, s) * 0.3)
            .collect::<Vec<_>>())
    };
    let (gq, uq, dq) = (bank(0.017), bank(0.023), bank(0.029));
    // The dense int8 decode GEMVs; `native_mmv_id_*` is the id-indexed expert GEMV, which no
    // `Linear` site takes.
    let int8_gemv = |k: &str| k.starts_with("native_mmv_") && !k.starts_with("native_mmv_id_");

    // `cut`: run only the segment of the first three ops (the `Linear`s and the `Add`).
    let run = |be_: &VulkanBackend, moe: bool, cut: bool| -> (Vec<u32>, Vec<&'static str>) {
        let mut g = Graph::new();
        let xi = g.input(TensorDesc::new(vec![1, ne], DType::F32));
        let w1i = g.weight(TensorDesc::new(vec![ne, ne], DType::Q4K));
        let w2i = g.weight(TensorDesc::new(vec![out2, ne], DType::Q4K));
        let hi = g.internal(TensorDesc::new(vec![1, ne], DType::F32));
        let ri = g.output(TensorDesc::new(vec![1, ne], DType::F32));
        let y2i = g.output(TensorDesc::new(vec![1, out2], DType::F32));
        g.push(Op::Linear {
            x: xi,
            weight: w1i,
            dst: hi,
            m: 1,
            in_f: ne as u32,
            out_f: ne as u32,
            w_off: 0,
        });
        g.push(Op::Add {
            a: hi,
            b: xi,
            dst: ri,
            n: ne as u32,
        });
        g.push(Op::Linear {
            x: xi,
            weight: w2i,
            dst: y2i,
            m: 1,
            in_f: ne as u32,
            out_f: out2 as u32,
            w_off: 0,
        });
        let mut outs = vec![(ri, ne), (y2i, out2)];
        let mut weights = vec![(w1i, &w1), (w2i, &w2)];
        if moe {
            let rti = g.weight(TensorDesc::new(vec![n_expert, ne], DType::Q8_0));
            let gi = g.weight(TensorDesc::new(vec![n_expert, nff, ne], DType::Q4K));
            let ui = g.weight(TensorDesc::new(vec![n_expert, nff, ne], DType::Q4K));
            let di = g.weight(TensorDesc::new(vec![n_expert, ne, nff], DType::Q4K));
            let y3i = g.output(TensorDesc::new(vec![1, ne], DType::F32));
            g.push(Op::MoeFfn {
                x: xi,
                router_x: xi,
                router: rti,
                gate_exps: gi,
                up_exps: ui,
                down_exps: di,
                in_scale: None,
                down_scale: None,
                fused_gate_up: false,
                dst: y3i,
                ne: ne as u32,
                n_expert: n_expert as u32,
                n_used: n_used as u32,
                n_ff_exp: nff as u32,
                scale: 1.0,
                act: Activation::Silu,
                gating: infr_core::graph::MoeGating::Softmax,
                norm_w: true,
                weight_before: false,
                ep_band: None,
                exp_probs_b: None,
                router_b: None,
                gate_exps_b: None,
                up_exps_b: None,
                down_exps_b: None,
                n_expert_groups: 0,
                n_expert_groups_used: 0,
                swiglu_clamp: None,
                expert_ids: None,
                ungated: false,
                router_ne: 0,
            });
            outs.push((y3i, ne));
            weights.extend([(rti, &router), (gi, &gq), (ui, &uq), (di, &dq)]);
        }
        let mk = |bytes: &[u8], usage| {
            let b = be_.alloc(bytes.len(), usage).unwrap();
            be_.upload(b.as_ref(), bytes).unwrap();
            b
        };
        let xb = mk(bytemuck::cast_slice(&x), BufferUsage::Activations);
        let wbufs: Vec<_> = weights
            .iter()
            .map(|&(t, w)| (t, mk(w, BufferUsage::Weights)))
            .collect();
        let obufs: Vec<_> = outs
            .iter()
            .map(|&(t, n)| (t, be_.alloc(n * 4, BufferUsage::Activations).unwrap(), n))
            .collect();
        if cut {
            g = crate::multi::segment(&g, 0..3);
            assert!(!g.ops.iter().any(|op| matches!(op, Op::MoeFfn { .. })));
        }
        let plan = be_.compile(&g).unwrap();
        let mut bind = Bindings::new();
        bind.bind(xi, xb.as_ref());
        for (t, b) in wbufs.iter().filter(|(t, _)| g.touched().contains(t)) {
            bind.bind(*t, b.as_ref());
        }
        let obufs: Vec<_> = obufs
            .into_iter()
            .filter(|(t, _, _)| g.outputs.contains(t))
            .collect();
        for (t, b, _) in &obufs {
            bind.bind(*t, b.as_ref());
        }
        be_.execute(plan.as_ref(), &bind).unwrap();
        let mut bits = Vec::new();
        for (_, b, n) in &obufs {
            let mut got = vec![0f32; *n];
            be_.download(b.as_ref(), bytemuck::cast_slice_mut(&mut got))
                .unwrap();
            bits.extend(got.iter().map(|v| v.to_bits()));
        }
        (bits, be_.built_kernel_names())
    };
    let gpu = |moe_float, off_everywhere| backend(moe_float, off_everywhere).expect("the GPU");
    for (moe, cut) in [(true, false), (true, true), (false, false)] {
        let what = match (moe, cut) {
            (true, false) => "MoE graph",
            (true, true) => "MoE graph's segment without the MoeFfn",
            _ => "dense graph",
        };
        let (y_def, k_def) = run(&gpu(None, false), moe, cut);
        let (y_off, k_off) = run(&gpu(Some(false), false), moe, cut);
        let (y_on, k_on) = run(&gpu(Some(true), false), moe, cut);
        let (y_f32, k_f32) = run(&gpu(None, true), moe, cut);
        // Both lowering sites ran on the int8 GEMV with the switch off: the plain and the
        // fused one.
        assert!(
            k_off
                .iter()
                .any(|k| int8_gemv(k) && has_name_segment(k, "res"))
                && k_off
                    .iter()
                    .any(|k| int8_gemv(k) && !has_name_segment(k, "res")),
            "{what}: switch off took no int8 GEMV at one of the decode sites: {k_off:?}"
        );
        assert!(
            !k_f32.iter().any(|k| int8_gemv(k)),
            "{what}: mmv_mw.decode_int8 = false built an int8 GEMV: {k_f32:?}"
        );
        assert_eq!(k_on, k_def, "{what}: switch on built other kernels");
        assert!(y_on == y_def, "{what}: switch on changed the output bits");
        let (want_y, want_k) = if moe {
            (&y_f32, &k_f32)
        } else {
            (&y_off, &k_off)
        };
        assert_eq!(&k_def, want_k, "{what}: the default built other kernels");
        assert!(
            &y_def == want_y,
            "{what}: the default changed the output bits"
        );
    }
}
