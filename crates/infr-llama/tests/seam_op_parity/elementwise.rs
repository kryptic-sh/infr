//! Strided copies and gated activations, the SwiGLU clamps included.

use super::*;

#[test]
#[ignore = "requires a Vulkan GPU"]
fn copystrided_parity() {
    let Some(vk) = gpu() else {
        return;
    };
    let cpu = infr_cpu::CpuBackend::new();
    // convout[rows, cc=q|k|v] → split q (first key_dim) with per-row stride cc.
    let (rows, key_dim, nv_vd) = (3usize, 8usize, 6usize);
    let cc = 2 * key_dim + nv_vd;
    let mut g = Graph::new();
    let src = g.input(f32d(rows * cc));
    let dq = g.output(f32d(rows * key_dim));
    g.push(Op::CopyStrided {
        src,
        src_off: key_dim as u32, // k slice
        src_stride: cc as u32,
        dst: dq,
        dst_off: 0,
        dst_stride: key_dim as u32,
        rows: rows as u32,
        n: key_dim as u32,
    });
    let input = synth(rows * cc, 1);
    let c = run(&cpu, &g, &[(src, &input)], &[], dq, rows * key_dim);
    let v = run(&vk, &g, &[(src, &input)], &[], dq, rows * key_dim);
    println!(
        "CopyStrided max_err={:e}\n cpu={:?}\n vk ={:?}",
        maxerr(&c, &v),
        c,
        v
    );
    assert!(maxerr(&c, &v) < 1e-5, "CopyStrided diverges");
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn gated_sigmoid_parity() {
    let Some(vk) = gpu() else {
        return;
    };
    let cpu = infr_cpu::CpuBackend::new();
    let (rows, nff) = (2usize, 16usize);
    let mut g = Graph::new();
    let gate = g.input(f32d(rows * nff));
    let up = g.input(f32d(rows * nff));
    let dst = g.output(f32d(rows * nff));
    g.push(Op::GatedAct {
        gate,
        up,
        dst,
        rows: rows as u32,
        nff: nff as u32,
        act: Activation::Sigmoid,
        up_off: 0,
        up_stride: 0,
        gate_stride: 0,
        gate_block_width: 0,
        swiglu_clamp: None,
    });
    let gi = synth(rows * nff, 2);
    let ui = synth(rows * nff, 3);
    let c = run(&cpu, &g, &[(gate, &gi), (up, &ui)], &[], dst, rows * nff);
    let v = run(&vk, &g, &[(gate, &gi), (up, &ui)], &[], dst, rows * nff);
    println!("GatedAct(sigmoid) max_err={:e}", maxerr(&c, &v));
    assert!(maxerr(&c, &v) < 1e-3, "GatedAct sigmoid diverges");
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn gated_gelu_offset_parity() {
    // gemma4 E2B's per-layer input mix: `gelu(gate) * up[up_off..]` — the only GatedAct with a
    // nonzero up_off (the layer's slice of the per-layer input vector).
    let Some(vk) = gpu() else {
        return;
    };
    let cpu = infr_cpu::CpuBackend::new();
    let (rows, nff, up_off) = (1usize, 16usize, 32usize);
    let mut g = Graph::new();
    let gate = g.input(f32d(rows * nff));
    let up = g.input(f32d(up_off + rows * nff + 8));
    let dst = g.output(f32d(rows * nff));
    g.push(Op::GatedAct {
        gate,
        up,
        dst,
        rows: rows as u32,
        nff: nff as u32,
        act: Activation::Gelu,
        up_off: up_off as u32,
        up_stride: 0,
        gate_stride: 0,
        gate_block_width: 0,
        swiglu_clamp: None,
    });
    let gi = synth(rows * nff, 2);
    let ui = synth(up_off + rows * nff + 8, 3);
    let c = run(&cpu, &g, &[(gate, &gi), (up, &ui)], &[], dst, rows * nff);
    let v = run(&vk, &g, &[(gate, &gi), (up, &ui)], &[], dst, rows * nff);
    println!("GatedAct(gelu,up_off) max_err={:e}", maxerr(&c, &v));
    assert!(maxerr(&c, &v) < 1e-3, "GatedAct gelu+offset diverges");
}

// ─────────────────────────────────────────────────────────────────────────────────────────────
// DeepSeek V4: per-layer SwiGLU clamping + hash-routed MoE
// (`docs/models/deepseek-v4.md` § "Hash routing and the SwiGLU clamp").
// ─────────────────────────────────────────────────────────────────────────────────────────────

/// The gate values the clamp cases run on. Chosen so the pre-SiLU and post-SiLU orders genuinely
/// disagree: values ABOVE the limit (where clamping the gate changes what SiLU sees) and values
/// BELOW ZERO, which is where SiLU's non-monotone lobe makes the two orders diverge most —
/// `silu(-4) = -0.072`, so clamping after SiLU at limit 0.5 leaves it untouched while clamping
/// before does nothing there either, but at limit `-0.05` (exercised by `limit` sweeps below) the
/// orders separate. The `up` values straddle ±limit so the symmetric bound bites on both signs.
const CLAMP_GATES: [f32; 12] = [
    -6.0, -4.0, -2.5, -1.5, -0.75, -0.25, 0.1, 0.6, 1.2, 2.0, 4.0, 9.0,
];
const CLAMP_UPS: [f32; 12] = [
    3.0, -3.0, 0.4, -0.4, 1.1, -1.1, 0.9, -0.9, 5.0, -5.0, 0.05, -0.05,
];

/// `Op::GatedAct` and `Op::GatedActFused` with DeepSeek V4's per-layer SwiGLU clamp, on the CPU
/// reference and (when a GPU is present) on Vulkan, against `swiglu_clamp_ref`.
///
/// Four things this pins, each shown red before green by injecting the deviation into the CPU arm
/// (`infr-cpu`'s `gated_act_fn`) — see the commit message for the pasted failures:
/// 1. the gate clamp is PRE-activation, not post;
/// 2. the gate clamp is ONE-SIDED (upper bound only);
/// 3. the `up` clamp is SYMMETRIC;
/// 4. `infr_core::graph::swiglu_clamp(limit)` disables at `limit <= 1e-6`, and the disabled path
///    is BIT-identical to a graph built with no clamp at all.
#[test]
fn swiglu_clamp_gated_act_parity() {
    let cpu = infr_cpu::CpuBackend::new();
    let rows = 4usize;
    let nff = CLAMP_GATES.len();
    // One row per (gate, up) rotation so every gate meets several `up` signs/magnitudes.
    let gi: Vec<f32> = (0..rows * nff)
        .map(|i| CLAMP_GATES[i % nff])
        .collect::<Vec<_>>();
    let ui: Vec<f32> = (0..rows * nff)
        .map(|i| CLAMP_UPS[(i + i / nff) % nff])
        .collect();
    let gu: Vec<f32> = (0..rows)
        .flat_map(|r| {
            gi[r * nff..(r + 1) * nff]
                .iter()
                .chain(&ui[r * nff..(r + 1) * nff])
                .copied()
                .collect::<Vec<f32>>()
        })
        .collect();

    for limit in [0.5f32, 1.0, 3.0] {
        let clamp = infr_core::graph::swiglu_clamp(limit);
        assert_eq!(
            clamp,
            Some(infr_core::graph::SwigluClamp::PreAct(limit)),
            "limit {limit} must clamp"
        );
        let want: Vec<f64> = (0..rows * nff)
            .map(|i| swiglu_clamp_ref(gi[i] as f64, ui[i] as f64, Some(limit as f64)))
            .collect();

        // Split gate/up form.
        let mut g = Graph::new();
        let gate = g.input(f32d(rows * nff));
        let up = g.input(f32d(rows * nff));
        let dst = g.output(f32d(rows * nff));
        g.push(Op::GatedAct {
            gate,
            up,
            dst,
            rows: rows as u32,
            nff: nff as u32,
            act: Activation::Silu,
            up_off: 0,
            up_stride: 0,
            gate_stride: 0,
            gate_block_width: 0,
            swiglu_clamp: clamp,
        });
        let ins = [(gate, &gi[..]), (up, &ui[..])];
        let c = run(&cpu, &g, &ins, &[], dst, rows * nff);
        let e = maxerr64(&c, &want);
        println!("GatedAct(clamp={limit}) cpu-vs-ref max_err={e:e}");
        assert!(e < 1e-6, "GatedAct clamp={limit} diverges: max_err={e:e}");
        if let Some(vk) = gpu() {
            let v = run(&vk, &g, &ins, &[], dst, rows * nff);
            let e = maxerr64(&v, &want);
            println!("GatedAct(clamp={limit}) vulkan-vs-ref max_err={e:e}");
            assert!(e < 1e-5, "GatedAct clamp={limit} diverges on Vulkan: {e:e}");
        }

        // Fused [rows, 2*nff] gate|up form — same reference, different buffer layout.
        let mut g2 = Graph::new();
        let gub = g2.input(f32d(rows * 2 * nff));
        let dst2 = g2.output(f32d(rows * nff));
        g2.push(Op::GatedActFused {
            gu: gub,
            dst: dst2,
            rows: rows as u32,
            nff: nff as u32,
            act: Activation::Silu,
            swiglu_clamp: clamp,
        });
        let ins2 = [(gub, &gu[..])];
        let c2 = run(&cpu, &g2, &ins2, &[], dst2, rows * nff);
        let e = maxerr64(&c2, &want);
        println!("GatedActFused(clamp={limit}) cpu-vs-ref max_err={e:e}");
        assert!(e < 1e-6, "GatedActFused clamp={limit} diverges: {e:e}");
        if let Some(vk) = gpu() {
            let v = run(&vk, &g2, &ins2, &[], dst2, rows * nff);
            let e = maxerr64(&v, &want);
            println!("GatedActFused(clamp={limit}) vulkan-vs-ref max_err={e:e}");
            assert!(e < 1e-5, "GatedActFused clamp={limit} on Vulkan: {e:e}");
        }
    }
}

/// The pre-SiLU vs post-SiLU orders are not interchangeable, and the two one-sidedness choices are
/// not either — stated as a property of the REFERENCE so the numbers this suite asserts on are
/// known to be capable of separating the variants. Without this, a backend that clamped in the
/// wrong order could still pass `swiglu_clamp_gated_act_parity` if the inputs happened not to
/// distinguish them.
///
/// One thing worth writing down because it is the opposite of what one expects: for a POSITIVE
/// limit the two orders agree everywhere the gate is negative. `silu(g) < 0 < limit` there, so
/// `min(silu(g), limit) == silu(g) == silu(min(g, limit))` — the whole negative lobe is inert, and
/// the orders separate only where `gate > limit`. The separation therefore grows with the limit
/// (`|silu(l) - l|` times the clamped `up`), not with how far the gate reaches below zero.
#[test]
fn swiglu_clamp_orders_are_distinguishable() {
    let silu = |z: f64| z / (1.0 + (-z).exp());
    for limit in [0.5f64, 1.0, 3.0] {
        // Post-SiLU (every arch but V4): silu first, then clamp the ACTIVATION.
        let post = |gate: f64, up: f64| silu(gate).min(limit) * up.clamp(-limit, limit);
        // Symmetric gate clamp instead of one-sided.
        let sym = |gate: f64, up: f64| silu(gate.clamp(-limit, limit)) * up.clamp(-limit, limit);
        // One-sided `up` clamp instead of symmetric.
        let one_up = |gate: f64, up: f64| silu(gate.min(limit)) * up.min(limit);

        let (mut d_post, mut d_sym, mut d_up) = (0.0f64, 0.0f64, 0.0f64);
        let mut neg_lobe = 0.0f64;
        // Full cross product, matching the parity test's row rotation: pairing each gate with ONE
        // `up` would let the largest gate land on the smallest `|up|` and understate every gap.
        for &gz in CLAMP_GATES.iter() {
            for &uz in CLAMP_UPS.iter() {
                let (gz, uz) = (gz as f64, uz as f64);
                let want = swiglu_clamp_ref(gz, uz, Some(limit));
                d_post = nan_max64(d_post, (want - post(gz, uz)).abs());
                d_sym = nan_max64(d_sym, (want - sym(gz, uz)).abs());
                d_up = nan_max64(d_up, (want - one_up(gz, uz)).abs());
                if gz < 0.0 {
                    neg_lobe = nan_max64(neg_lobe, (want - post(gz, uz)).abs());
                }
            }
        }
        println!(
            "clamp variant separation @limit={limit}: post-SiLU={d_post:e} sym-gate={d_sym:e} \
             one-sided-up={d_up:e} (negative-gate-only post-SiLU={neg_lobe:e})"
        );
        assert!(
            d_post > 1e-2,
            "post-SiLU clamp indistinguishable @{limit}: {d_post:e}"
        );
        assert!(
            d_sym > 1e-2,
            "symmetric gate clamp indistinguishable @{limit}: {d_sym:e}"
        );
        assert!(
            d_up > 1e-2,
            "one-sided up clamp indistinguishable @{limit}: {d_up:e}"
        );
        assert_eq!(
            neg_lobe, 0.0,
            "a positive limit cannot separate the orders on a negative gate — if this fires the \
             reasoning above is wrong, not the number"
        );
    }
}

/// `limit <= 1e-6` is llama.cpp's DISABLED state, not "clamp everything to zero".
/// [`infr_core::graph::swiglu_clamp`] is the single place that gate lives, and a graph built from a
/// disabled per-layer entry must be BIT-identical to one with no clamp field set at all.
#[test]
fn swiglu_clamp_disabled_is_bit_identical() {
    for off in [0.0f32, 1e-9, 1e-7, 1e-6] {
        assert_eq!(
            infr_core::graph::swiglu_clamp(off),
            None,
            "limit {off} must read as DISABLED (llama.cpp gates on `limit > 1e-6`)"
        );
    }
    assert_eq!(
        infr_core::graph::swiglu_clamp(1.1e-6),
        Some(infr_core::graph::SwigluClamp::PreAct(1.1e-6))
    );

    let cpu = infr_cpu::CpuBackend::new();
    let (rows, nff) = (4usize, CLAMP_GATES.len());
    let gi: Vec<f32> = (0..rows * nff).map(|i| CLAMP_GATES[i % nff]).collect();
    let ui: Vec<f32> = (0..rows * nff).map(|i| CLAMP_UPS[i % nff]).collect();
    let build = |clamp: Option<infr_core::graph::SwigluClamp>| {
        let mut g = Graph::new();
        let gate = g.input(f32d(rows * nff));
        let up = g.input(f32d(rows * nff));
        let dst = g.output(f32d(rows * nff));
        g.push(Op::GatedAct {
            gate,
            up,
            dst,
            rows: rows as u32,
            nff: nff as u32,
            act: Activation::Silu,
            up_off: 0,
            up_stride: 0,
            gate_stride: 0,
            gate_block_width: 0,
            swiglu_clamp: clamp,
        });
        (g, gate, up, dst)
    };
    let go = |be: &dyn Backend, clamp: Option<infr_core::graph::SwigluClamp>| -> Vec<f32> {
        let (g, gate, up, dst) = build(clamp);
        run(
            be,
            &g,
            &[(gate, &gi[..]), (up, &ui[..])],
            &[],
            dst,
            rows * nff,
        )
    };
    // `swiglu_clamp(0.0)` is the per-layer array entry a non-clamping V4 layer carries.
    let disabled = go(&cpu, infr_core::graph::swiglu_clamp(0.0));
    let none = go(&cpu, None);
    assert_eq!(
        disabled.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        none.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        "a disabled clamp must be bit-identical to no clamp on CPU"
    );
    if let Some(vk) = gpu() {
        let d = go(&vk, infr_core::graph::swiglu_clamp(0.0));
        let n = go(&vk, None);
        assert_eq!(
            d.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            n.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "a disabled clamp must be bit-identical to no clamp on Vulkan"
        );
    }
}

/// `Op::GatedAct` and `Op::GatedActFused` with [`infr_core::graph::SwigluClamp::PostAct`] on
/// CPU and Vulkan, including the `-DQ8` consumer fusion path (`GatedAct*` feeding a `Q8_0`
/// `Op::Linear`), against `swiglu_clamp_post_ref`.
#[test]
fn swiglu_post_clamp_gated_act_parity() {
    let cpu = infr_cpu::CpuBackend::new();
    let rows = 4usize;
    let nff = 32usize;
    let gi: Vec<f32> = (0..rows * nff)
        .map(|i| CLAMP_GATES[i % CLAMP_GATES.len()])
        .collect();
    let ui: Vec<f32> = (0..rows * nff)
        .map(|i| CLAMP_UPS[(i + i / nff) % CLAMP_UPS.len()])
        .collect();
    let gu: Vec<f32> = (0..rows)
        .flat_map(|r| {
            gi[r * nff..(r + 1) * nff]
                .iter()
                .chain(&ui[r * nff..(r + 1) * nff])
                .copied()
                .collect::<Vec<f32>>()
        })
        .collect();

    for limit in [0.5f32, 1.0, 3.0] {
        let clamp = infr_core::graph::swiglu_clamp_post(limit);
        assert_eq!(
            clamp,
            Some(infr_core::graph::SwigluClamp::PostAct(limit)),
            "limit {limit} must post-clamp"
        );
        let want: Vec<f64> = (0..rows * nff)
            .map(|i| swiglu_clamp_post_ref(gi[i] as f64, ui[i] as f64, Some(limit as f64)))
            .collect();
        let pre_ref: Vec<f64> = (0..rows * nff)
            .map(|i| swiglu_clamp_ref(gi[i] as f64, ui[i] as f64, Some(limit as f64)))
            .collect();
        let sep = want
            .iter()
            .zip(&pre_ref)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f64, nan_max64);
        assert!(
            sep > 1e-2,
            "PostAct vs PreAct separation too small at {limit}: {sep}"
        );

        let mut g = Graph::new();
        let gate = g.input(f32d(rows * nff));
        let up = g.input(f32d(rows * nff));
        let dst = g.output(f32d(rows * nff));
        g.push(Op::GatedAct {
            gate,
            up,
            dst,
            rows: rows as u32,
            nff: nff as u32,
            act: Activation::Silu,
            up_off: 0,
            up_stride: 0,
            gate_stride: 0,
            gate_block_width: 0,
            swiglu_clamp: clamp,
        });
        let ins = [(gate, &gi[..]), (up, &ui[..])];
        let c = run(&cpu, &g, &ins, &[], dst, rows * nff);
        let e = maxerr64(&c, &want);
        println!("GatedAct(PostAct={limit}) cpu-vs-ref max_err={e:e}");
        assert!(
            e < 1e-6,
            "GatedAct PostAct={limit} diverges on CPU: max_err={e:e}"
        );
        if let Some(vk) = gpu() {
            let v = run(&vk, &g, &ins, &[], dst, rows * nff);
            let e = maxerr64(&v, &want);
            println!("GatedAct(PostAct={limit}) vulkan-vs-ref max_err={e:e}");
            assert!(
                e < 1e-5,
                "GatedAct PostAct={limit} diverges on Vulkan: {e:e}"
            );
        }

        let mut g2 = Graph::new();
        let gub = g2.input(f32d(rows * 2 * nff));
        let dst2 = g2.output(f32d(rows * nff));
        g2.push(Op::GatedActFused {
            gu: gub,
            dst: dst2,
            rows: rows as u32,
            nff: nff as u32,
            act: Activation::Silu,
            swiglu_clamp: clamp,
        });
        let ins2 = [(gub, &gu[..])];
        let c2 = run(&cpu, &g2, &ins2, &[], dst2, rows * nff);
        let e = maxerr64(&c2, &want);
        println!("GatedActFused(PostAct={limit}) cpu-vs-ref max_err={e:e}");
        assert!(
            e < 1e-6,
            "GatedActFused PostAct={limit} diverges on CPU: max_err={e:e}"
        );
        if let Some(vk) = gpu() {
            let v = run(&vk, &g2, &ins2, &[], dst2, rows * nff);
            let e = maxerr64(&v, &want);
            println!("GatedActFused(PostAct={limit}) vulkan-vs-ref max_err={e:e}");
            assert!(
                e < 1e-5,
                "GatedActFused PostAct={limit} diverges on Vulkan: {e:e}"
            );
        }
    }

    #[cfg(not(target_os = "macos"))]
    check_swiglu_post_clamp_q8_vulkan(rows, nff, &gi, &ui, &gu, &cpu);
}

#[cfg(not(target_os = "macos"))]
fn check_swiglu_post_clamp_q8_vulkan(
    rows: usize,
    nff: usize,
    gi: &[f32],
    ui: &[f32],
    gu: &[f32],
    cpu: &infr_cpu::CpuBackend,
) {
    // Fused Q8 producer parity: GatedAct(PostAct) / GatedActFused(PostAct) -> Q8_0 Linear must
    // select `silu_mul_q8_post_clamp` / `silu_mul_fused_q8_post_clamp` and match CPU.
    if let Some(vk) = gpu() {
        let out_f = 32usize;
        let mut q8_w = Vec::with_capacity(out_f * (2 + nff));
        for r in 0..out_f {
            let d = half::f16::from_f32(0.02 + 0.003 * (r as f32));
            q8_w.extend_from_slice(&d.to_le_bytes());
            for j in 0..nff {
                let q = (((r * 7 + j * 11) % 21) as i8) - 10;
                q8_w.push(q as u8);
            }
        }
        let clamp = infr_core::graph::swiglu_clamp_post(1.0);
        for fused in [false, true] {
            let mut g = Graph::new();
            let act_out = g.internal(f32d(rows * nff));
            let w = g.weight(TensorDesc::new(vec![out_f, nff], DType::Q8_0));
            let dst = g.output(f32d(rows * out_f));
            let (in_ids, in_data): (Vec<TensorId>, Vec<&[f32]>) = if fused {
                let gu_t = g.input(f32d(rows * 2 * nff));
                g.push(Op::GatedActFused {
                    gu: gu_t,
                    dst: act_out,
                    rows: rows as u32,
                    nff: nff as u32,
                    act: Activation::Silu,
                    swiglu_clamp: clamp,
                });
                (vec![gu_t], vec![gu])
            } else {
                let gt = g.input(f32d(rows * nff));
                let ut = g.input(f32d(rows * nff));
                g.push(Op::GatedAct {
                    gate: gt,
                    up: ut,
                    dst: act_out,
                    rows: rows as u32,
                    nff: nff as u32,
                    act: Activation::Silu,
                    up_off: 0,
                    up_stride: 0,
                    gate_stride: 0,
                    gate_block_width: 0,
                    swiglu_clamp: clamp,
                });
                (vec![gt, ut], vec![gi, ui])
            };
            g.push(Op::Linear {
                x: act_out,
                weight: w,
                dst,
                m: rows as u32,
                in_f: nff as u32,
                out_f: out_f as u32,
                w_off: 0,
            });
            let exec = |be: &dyn Backend| {
                let plan = be.compile(&g).expect("compile");
                let mut keep = Vec::new();
                let mut b = Bindings::new();
                for (&id, &data) in in_ids.iter().zip(&in_data) {
                    let buf = be
                        .alloc(data.len() * 4, BufferUsage::Activations)
                        .expect("alloc");
                    be.upload(buf.as_ref(), bytemuck::cast_slice(data)).unwrap();
                    keep.push((id, buf));
                }
                let wb = be.alloc(q8_w.len(), BufferUsage::Weights).expect("alloc w");
                be.upload(wb.as_ref(), &q8_w).unwrap();
                let ob = be
                    .alloc(rows * out_f * 4, BufferUsage::Readback)
                    .expect("alloc out");
                for (id, buf) in &keep {
                    b.bind(*id, buf.as_ref());
                }
                b.bind(w, wb.as_ref());
                b.bind(dst, ob.as_ref());
                be.execute(plan.as_ref(), &b).expect("execute");
                let mut out = vec![0f32; rows * out_f];
                be.download(ob.as_ref(), bytemuck::cast_slice_mut(&mut out))
                    .unwrap();
                out
            };
            let c_out = exec(cpu);
            let v_out = exec(&vk);
            let built = vk.built_kernel_names();
            let want_stem = if fused {
                "silu_mul_fused_q8_post_clamp"
            } else {
                "silu_mul_q8_post_clamp"
            };
            assert!(
                built.contains(&want_stem),
                "expected fused Q8 post-clamp stem {want_stem}, built {built:?}"
            );
            let e = maxerr(&c_out, &v_out);
            println!("GatedAct(fused={fused}, PostAct, -DQ8) cpu-vs-vulkan max_err={e:e}");
            assert!(
                e < 5e-2,
                "GatedAct(fused={fused}, PostAct, -DQ8) diverges: {e:e}"
            );
        }
    }
}

/// `Op::Ssmax` (`s[h] * ln(pos + r + 1) + b[h]`) on Vulkan against CPU:
/// - `vec4` aligned `head_dim` (64, matching indexer Q) and smaller `head_dim` (24, matching MLA Q)
///   and non-multiple-of-4 tail `head_dim` (7);
/// - multi-row (`pos = 0` and `pos = 5`) with negative/positive scale & bias sign flips;
/// - in-place (`dst == x`) as the runner emits for both attention and indexer queries.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn ssmax_parity() {
    let Some(vk) = gpu() else {
        return;
    };
    let cpu = infr_cpu::CpuBackend::new();
    for (rows, nh, hd, pos) in [
        (4usize, 4usize, 64usize, 0u32),
        (3, 4, 24, 5),
        (2, 3, 7, 11),
    ] {
        let n = rows * nh * hd;
        let xi = synth(n, 41 + hd);
        let si: Vec<f32> = (0..nh)
            .map(|h| if h % 2 == 0 { -0.65 } else { 0.45 } + 0.1 * h as f32)
            .collect();
        let bi: Vec<f32> = (0..nh)
            .map(|h| if h % 3 == 0 { -0.35 } else { 0.85 } - 0.15 * h as f32)
            .collect();

        // Out-of-place.
        let mut g = Graph::new();
        let x = g.input(f32d(n));
        let s = g.weight(f32d(nh));
        let b = g.weight(f32d(nh));
        let dst = g.output(f32d(n));
        g.push(Op::Ssmax {
            x,
            s,
            b,
            dst,
            rows: rows as u32,
            n_head: nh as u32,
            head_dim: hd as u32,
            pos,
        });
        let c = run(&cpu, &g, &[(x, &xi)], &[(s, &si), (b, &bi)], dst, n);
        let v = run(&vk, &g, &[(x, &xi)], &[(s, &si), (b, &bi)], dst, n);
        let err = maxerr(&c, &v);
        println!("Ssmax ({rows}x{nh}x{hd} pos={pos}) out-of-place max_err={err:e}");
        assert!(err < 1e-5, "Ssmax out-of-place diverges: {err}");

        // In-place on an internal buffer (`dst == x`), as emitted by `mla.rs`.
        let mut gi = Graph::new();
        let xi_t = gi.input(f32d(n));
        let si_t = gi.weight(f32d(nh));
        let bi_t = gi.weight(f32d(nh));
        let act = gi.internal(f32d(n));
        let dsti = gi.output(f32d(n));
        gi.push(Op::Copy {
            src: xi_t,
            src_off: 0,
            dst: act,
            dst_off: 0,
            n: n as u32,
        });
        gi.push(Op::Ssmax {
            x: act,
            s: si_t,
            b: bi_t,
            dst: act,
            rows: rows as u32,
            n_head: nh as u32,
            head_dim: hd as u32,
            pos,
        });
        gi.push(Op::Copy {
            src: act,
            src_off: 0,
            dst: dsti,
            dst_off: 0,
            n: n as u32,
        });
        let ci = run(
            &cpu,
            &gi,
            &[(xi_t, &xi)],
            &[(si_t, &si), (bi_t, &bi)],
            dsti,
            n,
        );
        let vi = run(
            &vk,
            &gi,
            &[(xi_t, &xi)],
            &[(si_t, &si), (bi_t, &bi)],
            dsti,
            n,
        );
        assert!(maxerr(&c, &ci) < 1e-6, "Ssmax in-place moves CPU");
        let err_ip = maxerr(&c, &vi);
        println!("Ssmax ({rows}x{nh}x{hd} pos={pos}) in-place max_err={err_ip:e}");
        assert!(err_ip < 1e-5, "Ssmax in-place diverges on Vulkan: {err_ip}");
    }
}

/// `Op::Silu`: CPU vs Vulkan across aligned (`n % 4 == 0`) and scalar-tail (`n % 4 != 0`) sizes,
/// both out-of-place and in-place (`dst == x`).
#[test]
#[ignore = "requires a Vulkan GPU"]
fn silu_parity() {
    let Some(vk) = gpu() else {
        return;
    };
    let cpu = infr_cpu::CpuBackend::new();
    for n in [1usize, 3, 4, 7, 255, 256, 515, 4096] {
        let xi: Vec<f32> = synth(n, 71 + n).into_iter().map(|v| v * 4.0).collect();

        // Out-of-place.
        let mut g = Graph::new();
        let x = g.input(f32d(n));
        let dst = g.output(f32d(n));
        g.push(Op::Silu {
            x,
            dst,
            n: n as u32,
        });
        let c = run(&cpu, &g, &[(x, &xi)], &[], dst, n);
        let v = run(&vk, &g, &[(x, &xi)], &[], dst, n);
        let err = maxerr(&c, &v);
        println!("Silu (n={n}) out-of-place max_err={err:e}");
        assert!(err < 1e-5, "Silu(n={n}) out-of-place diverges: {err}");

        // In-place (`dst == x`).
        let mut gi = Graph::new();
        let xi_t = gi.input(f32d(n));
        let act = gi.internal(f32d(n));
        let dsti = gi.output(f32d(n));
        gi.push(Op::Copy {
            src: xi_t,
            src_off: 0,
            dst: act,
            dst_off: 0,
            n: n as u32,
        });
        gi.push(Op::Silu {
            x: act,
            dst: act,
            n: n as u32,
        });
        gi.push(Op::Copy {
            src: act,
            src_off: 0,
            dst: dsti,
            dst_off: 0,
            n: n as u32,
        });
        let ci = run(&cpu, &gi, &[(xi_t, &xi)], &[], dsti, n);
        let vi = run(&vk, &gi, &[(xi_t, &xi)], &[], dsti, n);
        let erri = maxerr(&ci, &vi);
        println!("Silu (n={n}) in-place max_err={erri:e}");
        assert!(erri < 1e-5, "Silu(n={n}) in-place diverges: {erri}");
    }
}

/// `Op::PleGate`: CPU vs Vulkan across all 8 combinations of `(copysign, hc_scale, valid)`, both
/// `vec4`-aligned and unaligned `n_embd`, plus a zero-dot row that exercises the `copysign` vs
/// `sgn(0) == 0` distinction.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn ple_gate_parity() {
    let Some(vk) = gpu() else {
        return;
    };
    let cpu = infr_cpu::CpuBackend::new();
    for (rows, hc, ne) in [(3usize, 4usize, 128usize), (2, 3, 259), (4, 1, 1024)] {
        let mut ki = synth(rows * hc * ne, 83 + ne);
        let qi = synth(rows * hc * ne, 97 + ne);
        let vi = synth(rows * ne, 109 + ne);
        // Zero out (row=0, hc=0) key so dot == 0.0 and `copysign` vs `sgn` is directly exercised.
        ki[..ne].fill(0.0);
        let hsi: Vec<f32> = synth(hc * ne, 127 + ne)
            .into_iter()
            .map(|v| v * 0.25)
            .collect();
        let vali: Vec<f32> = (0..rows)
            .map(|r| if r % 2 == 0 { 1.0 } else { 0.0 })
            .collect();

        for copysign in [false, true] {
            for use_hs in [false, true] {
                for use_valid in [false, true] {
                    let mut g = Graph::new();
                    let key = g.input(f32d(rows * hc * ne));
                    let query = g.input(f32d(rows * hc * ne));
                    let value = g.input(f32d(rows * ne));
                    let hc_scale = use_hs.then(|| g.weight(f32d(hc * ne)));
                    let valid = use_valid.then(|| g.input(f32d(rows)));
                    let dst = g.output(f32d(rows * hc * ne));
                    g.push(Op::PleGate {
                        key,
                        query,
                        value,
                        hc_scale,
                        valid,
                        dst,
                        rows: rows as u32,
                        hc: hc as u32,
                        n_embd: ne as u32,
                        copysign,
                    });
                    let mut ins: Vec<(TensorId, &[f32])> =
                        vec![(key, &ki), (query, &qi), (value, &vi)];
                    if let Some(vt) = valid {
                        ins.push((vt, &vali));
                    }
                    let mut ws: Vec<(TensorId, &[f32])> = Vec::new();
                    if let Some(ht) = hc_scale {
                        ws.push((ht, &hsi));
                    }
                    let c = run(&cpu, &g, &ins, &ws, dst, rows * hc * ne);
                    let v = run(&vk, &g, &ins, &ws, dst, rows * hc * ne);
                    let err = maxerr(&c, &v);
                    println!(
                        "PleGate ({rows}x{hc}x{ne} copysign={copysign} hs={use_hs} valid={use_valid}) max_err={err:e}"
                    );
                    assert!(
                        err < 1e-5,
                        "PleGate ({rows}x{hc}x{ne} copysign={copysign} hs={use_hs} valid={use_valid}) diverges: {err}"
                    );
                }
            }
        }
    }
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn relu_squared_parity() {
    let Some(vk) = gpu() else {
        return;
    };
    let cpu = infr_cpu::CpuBackend::new();
    for n in [1usize, 3, 4, 7, 255, 256, 259, 1024] {
        let mut xi = synth(n, 141 + n);
        // Ensure negatives, zero, and positives are all exercised.
        if n >= 3 {
            xi[0] = -2.5;
            xi[1] = 0.0;
            xi[2] = 3.25;
        }
        let mut g = Graph::new();
        let x = g.input(f32d(n));
        let dst = g.output(f32d(n));
        g.push(Op::ReluSquared {
            x,
            dst,
            n: n as u32,
        });
        let c = run(&cpu, &g, &[(x, &xi)], &[], dst, n);
        let v = run(&vk, &g, &[(x, &xi)], &[], dst, n);
        let err = maxerr(&c, &v);
        println!("ReluSquared n={n} max_err={err:e}");
        assert!(err < 1e-6, "ReluSquared n={n} diverges: {err}");

        // In-place safety (dst == x on an internal buffer).
        let mut gi = Graph::new();
        let ix = gi.input(f32d(n));
        let mid = gi.internal(f32d(n));
        let idst = gi.output(f32d(n));
        gi.push(Op::Copy {
            src: ix,
            src_off: 0,
            dst: mid,
            dst_off: 0,
            n: n as u32,
        });
        gi.push(Op::ReluSquared {
            x: mid,
            dst: mid,
            n: n as u32,
        });
        gi.push(Op::Copy {
            src: mid,
            src_off: 0,
            dst: idst,
            dst_off: 0,
            n: n as u32,
        });
        let vi = run(&vk, &gi, &[(ix, &xi)], &[], idst, n);
        assert_eq!(
            v, vi,
            "ReluSquared n={n} in-place must be bit-identical to out-of-place"
        );
    }
}

/// `Op::GatedAct` and `Op::GatedActFused` with [`Activation::Situ`] (`linear_beta > 0.0` and
/// `linear_beta == 0.0`), plain and with `-DQ8` consumer fusion (`Q8_0` `Op::Linear`), against
/// CPU and an `f64` reference.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn situ_gated_act_parity() {
    let Some(vk) = gpu() else {
        return;
    };
    let cpu = infr_cpu::CpuBackend::new();
    let (rows, nff, out_f) = (4usize, 64usize, 32usize);
    let gi: Vec<f32> = (0..rows * nff)
        .map(|i| CLAMP_GATES[i % CLAMP_GATES.len()])
        .collect();
    let ui: Vec<f32> = (0..rows * nff)
        .map(|i| CLAMP_UPS[(i + i / nff) % CLAMP_UPS.len()])
        .collect();
    let gu: Vec<f32> = (0..rows)
        .flat_map(|r| {
            gi[r * nff..(r + 1) * nff]
                .iter()
                .chain(&ui[r * nff..(r + 1) * nff])
                .copied()
                .collect::<Vec<f32>>()
        })
        .collect();
    let w_f32: Vec<f32> = synth(out_f * nff, 777)
        .into_iter()
        .map(|v| v * 0.25)
        .collect();
    let w_q8 = {
        let mut out = Vec::with_capacity((w_f32.len() / 32) * 34);
        for blk in w_f32.as_chunks::<32>().0 {
            let amax = blk.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
            let d = amax / 127.0;
            let inv = if d > 0.0 { 1.0 / d } else { 0.0 };
            out.extend_from_slice(&half::f16::from_f32(d).to_le_bytes());
            for &x in blk {
                out.push((x * inv).round().clamp(-127.0, 127.0) as i8 as u8);
            }
        }
        out
    };

    for (beta, linear_beta) in [(2.0f32, 1.5f32), (20.0f32, 0.0f32)] {
        let act = Activation::Situ { beta, linear_beta };
        let want: Vec<f64> = gi
            .iter()
            .zip(&ui)
            .map(|(&g, &u)| {
                let (gd, ud, bd, lbd) = (g as f64, u as f64, beta as f64, linear_beta as f64);
                let a = (bd * (gd / bd).tanh()) / (1.0 + (-gd).exp());
                let uv = if lbd > 0.0 {
                    lbd * (ud / lbd).tanh()
                } else {
                    ud
                };
                a * uv
            })
            .collect();

        // Split GatedAct.
        let mut g = Graph::new();
        let gate = g.input(f32d(rows * nff));
        let up = g.input(f32d(rows * nff));
        let dst = g.output(f32d(rows * nff));
        g.push(Op::GatedAct {
            gate,
            up,
            dst,
            rows: rows as u32,
            nff: nff as u32,
            act,
            up_off: 0,
            up_stride: 0,
            gate_stride: 0,
            gate_block_width: 0,
            swiglu_clamp: None,
        });
        let c = run(&cpu, &g, &[(gate, &gi), (up, &ui)], &[], dst, rows * nff);
        let v = run(&vk, &g, &[(gate, &gi), (up, &ui)], &[], dst, rows * nff);
        let ec = maxerr64(&c, &want);
        let ev = maxerr64(&v, &want);
        println!("GatedAct(Situ beta={beta} lb={linear_beta}): cpu={ec:e} vk={ev:e}");
        assert!(ec < 1e-5, "CPU GatedAct Situ diverges: {ec:e}");
        assert!(ev < 1e-5, "Vulkan GatedAct Situ diverges: {ev:e}");

        // Fused GatedActFused.
        let mut gf = Graph::new();
        let gub = gf.input(f32d(rows * 2 * nff));
        let dstf = gf.output(f32d(rows * nff));
        gf.push(Op::GatedActFused {
            gu: gub,
            dst: dstf,
            rows: rows as u32,
            nff: nff as u32,
            act,
            swiglu_clamp: None,
        });
        let cf = run(&cpu, &gf, &[(gub, &gu)], &[], dstf, rows * nff);
        let vf = run(&vk, &gf, &[(gub, &gu)], &[], dstf, rows * nff);
        let ecf = maxerr64(&cf, &want);
        let evf = maxerr64(&vf, &want);
        println!("GatedActFused(Situ beta={beta} lb={linear_beta}): cpu={ecf:e} vk={evf:e}");
        assert!(ecf < 1e-5, "CPU GatedActFused Situ diverges: {ecf:e}");
        assert!(evf < 1e-5, "Vulkan GatedActFused Situ diverges: {evf:e}");

        // -DQ8 consumer fusion: GatedAct / GatedActFused feeding a Q8_0 Op::Linear.
        for fused in [false, true] {
            let mut gq = Graph::new();
            let mid = gq.internal(f32d(rows * nff));
            let w = gq.weight(TensorDesc::new(vec![out_f, nff], DType::Q8_0));
            let out = gq.output(f32d(rows * out_f));
            let (in_ids, in_data): (Vec<TensorId>, Vec<&[f32]>) = if fused {
                let gub = gq.input(f32d(rows * 2 * nff));
                gq.push(Op::GatedActFused {
                    gu: gub,
                    dst: mid,
                    rows: rows as u32,
                    nff: nff as u32,
                    act,
                    swiglu_clamp: None,
                });
                (vec![gub], vec![&gu[..]])
            } else {
                let g_in = gq.input(f32d(rows * nff));
                let u_in = gq.input(f32d(rows * nff));
                gq.push(Op::GatedAct {
                    gate: g_in,
                    up: u_in,
                    dst: mid,
                    rows: rows as u32,
                    nff: nff as u32,
                    act,
                    up_off: 0,
                    up_stride: 0,
                    gate_stride: 0,
                    gate_block_width: 0,
                    swiglu_clamp: None,
                });
                (vec![g_in, u_in], vec![&gi[..], &ui[..]])
            };
            gq.push(Op::Linear {
                x: mid,
                weight: w,
                dst: out,
                m: rows as u32,
                in_f: nff as u32,
                out_f: out_f as u32,
                w_off: 0,
            });
            let exec_q8 = |be: &dyn Backend| -> Vec<f32> {
                let plan = be.compile(&gq).expect("compile Situ+Q8 Linear");
                let mut bufs = Vec::new();
                for data in &in_data {
                    let b = be.alloc(data.len() * 4, BufferUsage::Activations).unwrap();
                    be.upload(b.as_ref(), bytemuck::cast_slice(data)).unwrap();
                    bufs.push(b);
                }
                let wb = be.alloc(w_q8.len(), BufferUsage::Weights).unwrap();
                be.upload(wb.as_ref(), &w_q8).unwrap();
                let ob = be.alloc(rows * out_f * 4, BufferUsage::Readback).unwrap();
                let mut bind = Bindings::new();
                for (id, buf) in in_ids.iter().zip(&bufs) {
                    bind.bind(*id, buf.as_ref());
                }
                bind.bind(w, wb.as_ref()).bind(out, ob.as_ref());
                be.execute(plan.as_ref(), &bind).unwrap();
                let mut res = vec![0f32; rows * out_f];
                be.download(ob.as_ref(), bytemuck::cast_slice_mut(&mut res))
                    .unwrap();
                res
            };
            let cq = exec_q8(&cpu);
            let vq = exec_q8(&vk);
            let eq = maxerr(&cq, &vq);
            println!(
                "Situ+Q8(fused={fused} beta={beta} lb={linear_beta}) vk-vs-cpu max_err={eq:e}"
            );
            assert!(
                eq < 2e-2,
                "Situ+Q8(fused={fused} beta={beta} lb={linear_beta}) diverges: {eq:e}"
            );
        }
    }
}

/// CPU reference check for `Op::Gelu` (`nomic-bert-moe` dense FFN): verifies tanh-approximated
/// GELU (`ggml_gelu`) out-of-place and bit-identical in-place execution against an `f64` oracle.
#[test]
fn gelu_cpu_parity() {
    let cpu = infr_cpu::CpuBackend::new();
    let xs = vec![-5.0f32, -1.5, -0.25, 0.0, 0.25, 1.5, 4.0, 8.0];
    let k = (2.0f64 / std::f64::consts::PI).sqrt();

    let mut g = Graph::new();
    let x = g.input(f32d(xs.len()));
    let dst = g.output(f32d(xs.len()));
    g.push(Op::Gelu {
        x,
        dst,
        n: xs.len() as u32,
    });
    let got = run(&cpu, &g, &[(x, &xs)], &[], dst, xs.len());
    for (i, &xv) in xs.iter().enumerate() {
        let xf = xv as f64;
        let want = 0.5 * xf * (1.0 + (k * (xf + 0.044715 * xf * xf * xf)).tanh());
        let err = (got[i] as f64 - want).abs();
        assert!(
            err < 1e-6 * want.abs().max(1.0),
            "Op::Gelu[{i}] x={xv}: got {}, want {want} (err={err})",
            got[i]
        );
    }

    let mut gi = Graph::new();
    let xi = gi.input(f32d(xs.len()));
    let buf = gi.internal(f32d(xs.len()));
    let dst_i = gi.output(f32d(xs.len()));
    gi.push(Op::Copy {
        src: xi,
        src_off: 0,
        dst: buf,
        dst_off: 0,
        n: xs.len() as u32,
    });
    gi.push(Op::Gelu {
        x: buf,
        dst: buf,
        n: xs.len() as u32,
    });
    gi.push(Op::Copy {
        src: buf,
        src_off: 0,
        dst: dst_i,
        dst_off: 0,
        n: xs.len() as u32,
    });
    let got_in = run(&cpu, &gi, &[(xi, &xs)], &[], dst_i, xs.len());
    assert_eq!(
        got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        got_in.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        "Op::Gelu in-place must be bit-identical to out-of-place"
    );
}

/// CPU reference check for `Op::Xielu` (`apertus`): verifies the `beta + softplus(alpha_n)` and
/// `softplus(alpha_p)` parameter transform, positive quadratic branch, negative `expm1(min(x,
/// eps))` branch, and in-place execution against an `f64` oracle.
#[test]
fn xielu_cpu_parity() {
    let cpu = infr_cpu::CpuBackend::new();
    let xs = vec![
        -8.0f32, -2.5, -1.0, -0.25, -1e-4, -1e-7, 0.0, 1e-4, 0.3, 1.5, 5.0, 12.0,
    ];
    let softplus = |v: f64| if v > 20.0 { v } else { v.exp().ln_1p() };
    for (alpha_n, alpha_p, beta, eps) in [
        (0.35f32, -0.2f32, 0.5f32, -1e-6f32),
        (-1.4, 25.0, 0.125, -0.05),
    ] {
        let mut g = Graph::new();
        let x = g.input(f32d(xs.len()));
        let dst = g.output(f32d(xs.len()));
        g.push(Op::Xielu {
            x,
            dst,
            n: xs.len() as u32,
            alpha_n,
            alpha_p,
            beta,
            eps,
        });
        let got = run(&cpu, &g, &[(x, &xs)], &[], dst, xs.len());
        let alpha_n_eff = beta as f64 + softplus(alpha_n as f64);
        let alpha_p_eff = softplus(alpha_p as f64);
        for (i, &xv) in xs.iter().enumerate() {
            let xf = xv as f64;
            let want = if xf > 0.0 {
                alpha_p_eff * xf * xf + beta as f64 * xf
            } else {
                let clamped = xf.min(eps as f64);
                (clamped.exp_m1() - xf) * alpha_n_eff + beta as f64 * xf
            };
            let err = (got[i] as f64 - want).abs();
            let tol = 1e-5 * want.abs().max(1.0);
            assert!(
                err < tol,
                "Op::Xielu(alpha_n={alpha_n}, alpha_p={alpha_p}, beta={beta}, eps={eps})[{i}] \
                 x={xv}: got {}, want {want} (err={err})",
                got[i]
            );
        }
    }
}

/// Vulkan-vs-CPU parity for `Op::Xielu` (`apertus`): exercises positive/negative/zero/near-zero
/// inputs across the Taylor/exp boundary, scalar and per-layer `(alpha_n, alpha_p, beta, eps)`,
/// aligned and unaligned widths, in-place execution (`dst == x`), fused `xielu_q8` before a Q8_0
/// `Op::Linear`, and record-once decode-replay bit-identity.
#[cfg(not(target_os = "macos"))]
#[test]
#[ignore = "requires a Vulkan GPU"]
fn xielu_vulkan_parity() {
    let Some(vk) = gpu() else {
        return;
    };
    let cpu = infr_cpu::CpuBackend::new();

    // 1. Standalone `Op::Xielu`: aligned + unaligned widths, multiple parameter sets, in-place.
    let params = [
        (0.35f32, -0.2f32, 0.5f32, -1e-6f32),
        (-1.4, 25.0, 0.125, -0.05),
        (0.0, 0.0, 0.75, -0.25),
    ];
    for &(alpha_n, alpha_p, beta, eps) in &params {
        for n in [1usize, 3, 4, 7, 32, 64, 255, 256, 259, 1024] {
            let mut xi = synth(n, 211 + n);
            let special = [
                -8.0f32, -0.26, -0.25, -0.24, -1e-4, -1e-7, 0.0, 1e-4, 0.3, 1.5, 5.0, 12.0,
            ];
            for (dst_v, &src_v) in xi.iter_mut().zip(special.iter()) {
                *dst_v = src_v;
            }
            let mut g = Graph::new();
            let x = g.input(f32d(n));
            let dst = g.output(f32d(n));
            g.push(Op::Xielu {
                x,
                dst,
                n: n as u32,
                alpha_n,
                alpha_p,
                beta,
                eps,
            });
            let c = run(&cpu, &g, &[(x, &xi)], &[], dst, n);
            let v = run(&vk, &g, &[(x, &xi)], &[], dst, n);
            let err = maxerr(&c, &v);
            let mag = c.iter().fold(0.0f32, |m, &val| m.max(val.abs())).max(1.0);
            let rel = err / mag;
            assert!(
                rel < 1e-5,
                "Op::Xielu n={n} ({alpha_n},{alpha_p},{beta},{eps}) diverges: abs={err:e} rel={rel:e}"
            );

            // In-place safety (dst == x on an internal buffer).
            let mut gi = Graph::new();
            let ix = gi.input(f32d(n));
            let mid = gi.internal(f32d(n));
            let idst = gi.output(f32d(n));
            gi.push(Op::Copy {
                src: ix,
                src_off: 0,
                dst: mid,
                dst_off: 0,
                n: n as u32,
            });
            gi.push(Op::Xielu {
                x: mid,
                dst: mid,
                n: n as u32,
                alpha_n,
                alpha_p,
                beta,
                eps,
            });
            gi.push(Op::Copy {
                src: mid,
                src_off: 0,
                dst: idst,
                dst_off: 0,
                n: n as u32,
            });
            let vi = run(&vk, &gi, &[(ix, &xi)], &[], idst, n);
            assert_eq!(vi, v, "Op::Xielu n={n} in-place differs from out-of-place");
        }
    }

    // 2. Fused `xielu_q8` producer before a Q8_0 `Op::Linear` (m=1 decode and m=4 prefill).
    let encode_q8_0 = |src: &[f32]| -> Vec<u8> {
        let mut out = Vec::with_capacity((src.len() / 32) * 34);
        for blk in src.as_chunks::<32>().0 {
            let amax = blk.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
            let d = amax / 127.0;
            let inv = if d > 0.0 { 1.0 / d } else { 0.0 };
            out.extend_from_slice(&half::f16::from_f32(d).to_le_bytes());
            for &v in blk {
                out.push((v * inv).round().clamp(-127.0, 127.0) as i8 as u8);
            }
        }
        out
    };
    for (m, in_f, out_f) in [(1usize, 64usize, 32usize), (4, 128, 32)] {
        let mut g = Graph::new();
        let x = g.input(f32d(m * in_f));
        let act = g.internal(f32d(m * in_f));
        let w = g.weight(TensorDesc::new(vec![out_f, in_f], DType::Q8_0));
        let dst = g.output(f32d(m * out_f));
        g.push(Op::Xielu {
            x,
            dst: act,
            n: (m * in_f) as u32,
            alpha_n: 0.35,
            alpha_p: -0.2,
            beta: 0.5,
            eps: -1e-4,
        });
        g.push(Op::Linear {
            x: act,
            weight: w,
            dst,
            m: m as u32,
            in_f: in_f as u32,
            out_f: out_f as u32,
            w_off: 0,
        });
        let xi = synth(m * in_f, 307 + m + in_f);
        let wf = synth(out_f * in_f, 409 + m + in_f);
        let wq = encode_q8_0(&wf);
        let run_q = |be: &dyn Backend| {
            let plan = be.compile(&g).expect("compile xielu+linear");
            let xb = be.alloc(xi.len() * 4, BufferUsage::Activations).unwrap();
            be.upload(xb.as_ref(), bytemuck::cast_slice(&xi)).unwrap();
            let wb = be.alloc(wq.len(), BufferUsage::Weights).unwrap();
            be.upload(wb.as_ref(), &wq).unwrap();
            let ob = be.alloc(m * out_f * 4, BufferUsage::Readback).unwrap();
            let mut b = Bindings::new();
            b.bind(x, xb.as_ref())
                .bind(w, wb.as_ref())
                .bind(dst, ob.as_ref());
            be.execute(plan.as_ref(), &b).expect("execute xielu+linear");
            let mut out = vec![0f32; m * out_f];
            be.download(ob.as_ref(), bytemuck::cast_slice_mut(&mut out))
                .unwrap();
            out
        };
        let c = run_q(&cpu);
        let v = run_q(&vk);
        let err = maxerr(&c, &v);
        let mag = c.iter().fold(0.0f32, |mx, &val| mx.max(val.abs())).max(1.0);
        println!(
            "Op::Xielu+Linear(Q8_0) m={m} in_f={in_f}: max_err={err:e} (rel={:e})",
            err / mag
        );
        assert!(
            err / mag < 2e-2,
            "Op::Xielu+Linear(Q8_0) m={m} in_f={in_f} diverges: abs={err:e} rel={:e}",
            err / mag
        );
    }

    // 3. Record-once decode-replay eligibility and bit-identity across advancing decode steps.
    let (hd, cap, nff) = (64usize, 8usize, 64usize);
    let wf = synth(hd * nff, 503);
    let wq = encode_q8_0(&wf);
    let wup_f = synth(nff * hd, 509);
    let wup_q = encode_q8_0(&wup_f);
    let qw_f = synth(hd, 521);
    let kv_f16: Vec<u8> = synth(cap * hd, 541)
        .iter()
        .flat_map(|&v| half::f16::from_f32(v).to_le_bytes())
        .collect();
    let build_decode = |pos_val: u32, kv_len: u32| {
        let mut g = Graph::new();
        let x_in = g.input(TensorDesc::new(vec![1, hd], DType::F32));
        let qw = g.weight(TensorDesc::new(vec![hd], DType::F32));
        let pos = g.input(TensorDesc::new(vec![1], DType::I32));
        let kc = g.input(TensorDesc::new(vec![1, cap, hd], DType::F16));
        let vc = g.input(TensorDesc::new(vec![1, cap, hd], DType::F16));
        let wup = g.weight(TensorDesc::new(vec![nff, hd], DType::Q8_0));
        let wdown = g.weight(TensorDesc::new(vec![hd, nff], DType::Q8_0));
        let qr = g.internal(TensorDesc::new(vec![1, hd], DType::F32));
        let attn_out = g.internal(TensorDesc::new(vec![1, hd], DType::F32));
        let up_out = g.internal(TensorDesc::new(vec![1, nff], DType::F32));
        let act_out = g.internal(TensorDesc::new(vec![1, nff], DType::F32));
        let dst = g.output(TensorDesc::new(vec![1, hd], DType::F32));
        g.push(Op::QkNormRope {
            x: x_in,
            weight: qw,
            positions: pos,
            dst: qr,
            rows: 1,
            n_head: 1,
            head_dim: hd as u32,
            rope_dim: hd as u32,
            theta: 10000.0,
            eps: 1e-6,
            freq_factors: None,
            x_stride: 0,
            x_off: 0,
            x_head_stride: 0,
        });
        g.push(Op::Attention {
            q: qr,
            k_cache: kc,
            v_cache: vc,
            dst: attn_out,
            rows: 1,
            kv_len,
            n_head: 1,
            n_kv: 1,
            head_dim: hd as u32,
            scale: (hd as f32).recip().sqrt(),
            mask: AttnMask::Causal,
            pos: pos_val,
            sinks: None,
            key_bias: None,
            comp: None,
        });
        g.push(Op::Linear {
            x: attn_out,
            weight: wup,
            dst: up_out,
            m: 1,
            in_f: hd as u32,
            out_f: nff as u32,
            w_off: 0,
        });
        g.push(Op::Xielu {
            x: up_out,
            dst: act_out,
            n: nff as u32,
            alpha_n: 0.35,
            alpha_p: -0.2,
            beta: 0.5,
            eps: -1e-4,
        });
        g.push(Op::Linear {
            x: act_out,
            weight: wdown,
            dst,
            m: 1,
            in_f: nff as u32,
            out_f: hd as u32,
            w_off: 0,
        });
        (g, x_in, qw, pos, kc, vc, wup, wdown, dst)
    };
    let run_seq = |replay: bool| {
        let be = infr_vulkan::VulkanBackend::new().expect("vulkan");
        let (g0, x_in, qw, pos, kc, vc, wup, wdown, dst) = build_decode(0, 1);
        let x_b = be.alloc(hd * 4, BufferUsage::Activations).unwrap();
        let qw_b = be.alloc(hd * 4, BufferUsage::Weights).unwrap();
        be.upload(qw_b.as_ref(), bytemuck::cast_slice(&qw_f))
            .unwrap();
        let pos_b = be.alloc(4, BufferUsage::Staging).unwrap();
        let kc_b = be.alloc(kv_f16.len(), BufferUsage::KvCache).unwrap();
        be.upload(kc_b.as_ref(), &kv_f16).unwrap();
        let vc_b = be.alloc(kv_f16.len(), BufferUsage::KvCache).unwrap();
        be.upload(vc_b.as_ref(), &kv_f16).unwrap();
        let wup_b = be.alloc(wup_q.len(), BufferUsage::Weights).unwrap();
        be.upload(wup_b.as_ref(), &wup_q).unwrap();
        let wdown_b = be.alloc(wq.len(), BufferUsage::Weights).unwrap();
        be.upload(wdown_b.as_ref(), &wq).unwrap();
        let dst_b = be.alloc(hd * 4, BufferUsage::Readback).unwrap();
        let mut bind = Bindings::new();
        bind.bind(x_in, x_b.as_ref())
            .bind(qw, qw_b.as_ref())
            .bind(pos, pos_b.as_ref())
            .bind(kc, kc_b.as_ref())
            .bind(vc, vc_b.as_ref())
            .bind(wup, wup_b.as_ref())
            .bind(wdown, wdown_b.as_ref())
            .bind(dst, dst_b.as_ref());
        let replay_plan = replay.then(|| be.compile(&g0).unwrap());
        let mut outs = Vec::new();
        for step in 0..4u32 {
            let xv = synth(hd, 600 + step as usize);
            be.upload(x_b.as_ref(), bytemuck::cast_slice(&xv)).unwrap();
            be.upload(pos_b.as_ref(), &(step as i32).to_le_bytes())
                .unwrap();
            if let Some(p) = replay_plan.as_ref() {
                be.execute(p.as_ref(), &bind).unwrap();
            } else {
                let (gs, ..) = build_decode(step, step + 1);
                let p = be.compile(&gs).unwrap();
                be.execute(p.as_ref(), &bind).unwrap();
            }
            let mut got = vec![0u8; hd * 4];
            be.download(dst_b.as_ref(), &mut got).unwrap();
            outs.push(got);
        }
        if replay {
            assert_eq!(
                be.decode_recordings(),
                1,
                "Op::Xielu decode graph must replay one recording across steps 0..4"
            );
        }
        outs
    };
    let static_outs = run_seq(false);
    let replay_outs = run_seq(true);
    assert_ne!(static_outs[0], static_outs[1], "step 0 vs 1 must differ");
    for step in 0..4 {
        assert_eq!(
            replay_outs[step], static_outs[step],
            "Op::Xielu decode replay diverged from static at step {step}"
        );
    }
}

/// CPU reference checks for `Op::GaussianTopk`, `Op::MatchMagnitude`, and `Op::AltupPredict`
/// (`gemma3n`) against independent `f64` calculations.
#[test]
fn gemma3n_ops_cpu_parity() {
    let cpu = infr_cpu::CpuBackend::new();

    // Op::GaussianTopk
    let (rows, dim, std_mul) = (3usize, 12usize, 1.644_853_4f32);
    let gx = synth(rows * dim, 41);
    let mut g_gt = Graph::new();
    let gx_in = g_gt.input(f32d(rows * dim));
    let g_dst = g_gt.output(f32d(rows * dim));
    g_gt.push(Op::GaussianTopk {
        x: gx_in,
        dst: g_dst,
        rows: rows as u32,
        dim: dim as u32,
        std_mul,
    });
    let got_gt = run(&cpu, &g_gt, &[(gx_in, &gx)], &[], g_dst, rows * dim);
    for r in 0..rows {
        let row = &gx[r * dim..(r + 1) * dim];
        let mean = row.iter().map(|&v| v as f64).sum::<f64>() / dim as f64;
        let var = row
            .iter()
            .map(|&v| {
                let d = v as f64 - mean;
                d * d
            })
            .sum::<f64>()
            / (dim - 1) as f64;
        let cutoff = mean + var.sqrt() * std_mul as f64;
        for c in 0..dim {
            let want = (row[c] as f64 - cutoff).max(0.0);
            assert!(
                (got_gt[r * dim + c] as f64 - want).abs() < 1e-5,
                "GaussianTopk[{r},{c}]: got {}, want {want}",
                got_gt[r * dim + c]
            );
        }
    }

    // Op::MatchMagnitude
    let gt = synth(rows * dim, 42);
    let mut g_mm = Graph::new();
    let mx_in = g_mm.input(f32d(rows * dim));
    let mt_in = g_mm.input(f32d(rows * dim));
    let m_dst = g_mm.output(f32d(rows * dim));
    g_mm.push(Op::MatchMagnitude {
        x: mx_in,
        target: mt_in,
        dst: m_dst,
        rows: rows as u32,
        dim: dim as u32,
    });
    let got_mm = run(
        &cpu,
        &g_mm,
        &[(mx_in, &gx), (mt_in, &gt)],
        &[],
        m_dst,
        rows * dim,
    );
    for r in 0..rows {
        let xr = &gx[r * dim..(r + 1) * dim];
        let tr = &gt[r * dim..(r + 1) * dim];
        let x_mag = xr
            .iter()
            .map(|&v| (v as f64) * (v as f64))
            .sum::<f64>()
            .sqrt();
        let t_mag = tr
            .iter()
            .map(|&v| (v as f64) * (v as f64))
            .sum::<f64>()
            .sqrt();
        for c in 0..dim {
            let want = (xr[c] as f64 * t_mag) / x_mag;
            assert!(
                (got_mm[r * dim + c] as f64 - want).abs() < 1e-5,
                "MatchMagnitude[{r},{c}]: got {}, want {want}",
                got_mm[r * dim + c]
            );
        }
    }

    // Op::AltupPredict
    let (na, ne) = (4usize, 6usize);
    let ax = synth(rows * na * ne, 43);
    let ac = synth(rows * na * na, 44);
    let mut g_ap = Graph::new();
    let ax_in = g_ap.input(f32d(rows * na * ne));
    let ac_in = g_ap.input(f32d(rows * na * na));
    let a_dst = g_ap.output(f32d(rows * na * ne));
    g_ap.push(Op::AltupPredict {
        x: ax_in,
        coefs: ac_in,
        dst: a_dst,
        rows: rows as u32,
        n_altup: na as u32,
        n_embd: ne as u32,
    });
    let got_ap = run(
        &cpu,
        &g_ap,
        &[(ax_in, &ax), (ac_in, &ac)],
        &[],
        a_dst,
        rows * na * ne,
    );
    for t in 0..rows {
        for dst_s in 0..na {
            for d in 0..ne {
                let mut sum = 0.0f64;
                for src_s in 0..na {
                    sum += ax[t * na * ne + src_s * ne + d] as f64
                        * ac[t * na * na + dst_s * na + src_s] as f64;
                }
                let want = sum + ax[t * na * ne + dst_s * ne + d] as f64;
                let got = got_ap[t * na * ne + dst_s * ne + d] as f64;
                assert!(
                    (got - want).abs() < 1e-5,
                    "AltupPredict[{t},{dst_s},{d}]: got {got}, want {want}"
                );
            }
        }
    }
}

/// Vulkan-vs-CPU op parity for `Op::GaussianTopk`, `Op::MatchMagnitude`, and `Op::AltupPredict`
/// (`gemma3n`), covering aligned and tail dimensions, in-place aliasing, and `n_altup == 4` vs
/// general `n_altup`.
#[cfg(not(target_os = "macos"))]
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn gemma3n_ops_vulkan_parity() {
    let Some(vk) = infr_testkit::gpu_or_skip_noted(infr_vulkan::VulkanBackend::new()) else {
        return;
    };
    let cpu = infr_cpu::CpuBackend::new();

    // Op::GaussianTopk: out-of-place and in-place, aligned and tail dims (incl. > 256).
    for (rows, dim, std_mul, in_place) in [
        (3usize, 12usize, 1.644_853_4f32, false),
        (2, 13, 1.644_853_4, true),
        (4, 300, 1.281_551_6, true),
        (2, 301, 0.0, false),
    ] {
        let gx = synth(rows * dim, 51 + dim);
        let mut g = Graph::new();
        let x = g.input(f32d(rows * dim));
        let dst = if in_place {
            let tmp = g.internal(f32d(rows * dim));
            let out = g.output(f32d(rows * dim));
            g.push(Op::Copy {
                src: x,
                src_off: 0,
                dst: tmp,
                dst_off: 0,
                n: (rows * dim) as u32,
            });
            g.push(Op::GaussianTopk {
                x: tmp,
                dst: tmp,
                rows: rows as u32,
                dim: dim as u32,
                std_mul,
            });
            g.push(Op::Copy {
                src: tmp,
                src_off: 0,
                dst: out,
                dst_off: 0,
                n: (rows * dim) as u32,
            });
            out
        } else {
            let out = g.output(f32d(rows * dim));
            g.push(Op::GaussianTopk {
                x,
                dst: out,
                rows: rows as u32,
                dim: dim as u32,
                std_mul,
            });
            out
        };
        let want = run(&cpu, &g, &[(x, &gx)], &[], dst, rows * dim);
        let got = run(&vk, &g, &[(x, &gx)], &[], dst, rows * dim);
        let err = maxerr(&want, &got);
        println!("GaussianTopk({rows}x{dim} in_place={in_place}): vk-vs-cpu max_err={err:e}");
        assert!(
            err < 1e-5,
            "GaussianTopk({rows}x{dim} in_place={in_place}) diverges: {err:e}"
        );
    }

    // Op::MatchMagnitude: out-of-place and in-place, aligned and tail dims.
    for (rows, dim, in_place) in [
        (3usize, 12usize, false),
        (2, 13, true),
        (4, 256, true),
        (2, 259, false),
    ] {
        let mx = synth(rows * dim, 61 + dim);
        let mt = synth(rows * dim, 71 + dim);
        let mut g = Graph::new();
        let x = g.input(f32d(rows * dim));
        let target = g.input(f32d(rows * dim));
        let dst = if in_place {
            let tmp = g.internal(f32d(rows * dim));
            let out = g.output(f32d(rows * dim));
            g.push(Op::Copy {
                src: x,
                src_off: 0,
                dst: tmp,
                dst_off: 0,
                n: (rows * dim) as u32,
            });
            g.push(Op::MatchMagnitude {
                x: tmp,
                target,
                dst: tmp,
                rows: rows as u32,
                dim: dim as u32,
            });
            g.push(Op::Copy {
                src: tmp,
                src_off: 0,
                dst: out,
                dst_off: 0,
                n: (rows * dim) as u32,
            });
            out
        } else {
            let out = g.output(f32d(rows * dim));
            g.push(Op::MatchMagnitude {
                x,
                target,
                dst: out,
                rows: rows as u32,
                dim: dim as u32,
            });
            out
        };
        let want = run(&cpu, &g, &[(x, &mx), (target, &mt)], &[], dst, rows * dim);
        let got = run(&vk, &g, &[(x, &mx), (target, &mt)], &[], dst, rows * dim);
        let err = maxerr(&want, &got);
        println!("MatchMagnitude({rows}x{dim} in_place={in_place}): vk-vs-cpu max_err={err:e}");
        assert!(
            err < 1e-5,
            "MatchMagnitude({rows}x{dim} in_place={in_place}) diverges: {err:e}"
        );
    }

    // Op::AltupPredict: fast path n_altup == 4 (aligned, tail, in-place) + general n_altup == 3.
    for (rows, na, ne, in_place) in [
        (3usize, 4usize, 64usize, false),
        (2, 4, 13, false),
        (2, 4, 64, true),
        (2, 4, 13, true),
        (3, 3, 10, false),
    ] {
        let ax = synth(rows * na * ne, 81 + ne + na);
        let ac = synth(rows * na * na, 91 + ne + na);
        let mut g = Graph::new();
        let x = g.input(f32d(rows * na * ne));
        let coefs = g.input(f32d(rows * na * na));
        let dst = if in_place {
            let tmp = g.internal(f32d(rows * na * ne));
            let out = g.output(f32d(rows * na * ne));
            g.push(Op::Copy {
                src: x,
                src_off: 0,
                dst: tmp,
                dst_off: 0,
                n: (rows * na * ne) as u32,
            });
            g.push(Op::AltupPredict {
                x: tmp,
                coefs,
                dst: tmp,
                rows: rows as u32,
                n_altup: na as u32,
                n_embd: ne as u32,
            });
            g.push(Op::Copy {
                src: tmp,
                src_off: 0,
                dst: out,
                dst_off: 0,
                n: (rows * na * ne) as u32,
            });
            out
        } else {
            let out = g.output(f32d(rows * na * ne));
            g.push(Op::AltupPredict {
                x,
                coefs,
                dst: out,
                rows: rows as u32,
                n_altup: na as u32,
                n_embd: ne as u32,
            });
            out
        };
        let want = run(
            &cpu,
            &g,
            &[(x, &ax), (coefs, &ac)],
            &[],
            dst,
            rows * na * ne,
        );
        let got = run(&vk, &g, &[(x, &ax), (coefs, &ac)], &[], dst, rows * na * ne);
        let err = maxerr(&want, &got);
        println!("AltupPredict({rows}x{na}x{ne} in_place={in_place}): vk-vs-cpu max_err={err:e}");
        assert!(
            err < 1e-5,
            "AltupPredict({rows}x{na}x{ne} in_place={in_place}) diverges: {err:e}"
        );
    }
}

/// CPU and Vulkan parity for `Op::GeluErf`, `Op::GatedAct { act: Activation::GeluErf }`, and
/// `Op::GatedActFused { act: Activation::GeluErf }`.
#[test]
fn gelu_erf_cpu_reference_parity() {
    let cpu = infr_cpu::CpuBackend::new();
    let rows = 3usize;
    let nff = 17usize;
    let gi: Vec<f32> = (0..rows * nff).map(|i| -4.0 + 0.16 * (i as f32)).collect();
    let ui: Vec<f32> = synth(rows * nff, 77);
    let gu: Vec<f32> = (0..rows)
        .flat_map(|r| {
            gi[r * nff..(r + 1) * nff]
                .iter()
                .chain(&ui[r * nff..(r + 1) * nff])
                .copied()
                .collect::<Vec<f32>>()
        })
        .collect();

    let mut g = Graph::new();
    let x = g.input(f32d(rows * nff));
    let dst = g.output(f32d(rows * nff));
    g.push(Op::GeluErf {
        x,
        dst,
        n: (rows * nff) as u32,
    });
    let got = run(&cpu, &g, &[(x, &gi)], &[], dst, rows * nff);
    let want: Vec<f32> = gi.iter().map(|&v| infr_core::math::gelu_erf(v)).collect();
    assert!(maxerr(&got, &want) < 1e-6);
    if let Some(vk) = gpu() {
        let vk_got = run(&vk, &g, &[(x, &gi)], &[], dst, rows * nff);
        let err = maxerr(&got, &vk_got);
        assert!(err < 1e-5, "vulkan Op::GeluErf diverges: {err:e}");
    }

    let want_gated: Vec<f32> = want.iter().zip(&ui).map(|(&a, &u)| a * u).collect();

    let mut g_split = Graph::new();
    let gate = g_split.input(f32d(rows * nff));
    let up = g_split.input(f32d(rows * nff));
    let dst_split = g_split.output(f32d(rows * nff));
    g_split.push(Op::GatedAct {
        gate,
        up,
        dst: dst_split,
        rows: rows as u32,
        nff: nff as u32,
        act: Activation::GeluErf,
        up_off: 0,
        up_stride: 0,
        gate_stride: 0,
        gate_block_width: 0,
        swiglu_clamp: None,
    });
    let got_split = run(
        &cpu,
        &g_split,
        &[(gate, &gi), (up, &ui)],
        &[],
        dst_split,
        rows * nff,
    );
    assert!(maxerr(&got_split, &want_gated) < 1e-6);
    if let Some(vk) = gpu() {
        let vk_split = run(
            &vk,
            &g_split,
            &[(gate, &gi), (up, &ui)],
            &[],
            dst_split,
            rows * nff,
        );
        let err = maxerr(&got_split, &vk_split);
        assert!(err < 1e-5, "vulkan GatedAct(GeluErf) diverges: {err:e}");
    }

    let mut g_fused = Graph::new();
    let gu_in = g_fused.input(f32d(rows * 2 * nff));
    let dst_fused = g_fused.output(f32d(rows * nff));
    g_fused.push(Op::GatedActFused {
        gu: gu_in,
        dst: dst_fused,
        rows: rows as u32,
        nff: nff as u32,
        act: Activation::GeluErf,
        swiglu_clamp: None,
    });
    let got_fused = run(&cpu, &g_fused, &[(gu_in, &gu)], &[], dst_fused, rows * nff);
    assert!(maxerr(&got_fused, &want_gated) < 1e-6);
    if let Some(vk) = gpu() {
        let vk_fused = run(&vk, &g_fused, &[(gu_in, &gu)], &[], dst_fused, rows * nff);
        let err = maxerr(&got_fused, &vk_fused);
        assert!(
            err < 1e-5,
            "vulkan GatedActFused(GeluErf) diverges: {err:e}"
        );
    }
}

/// `Op::Gelu`, `Op::GeluErf`, `Op::GatedAct(GeluErf)`, and `Op::GatedActFused(GeluErf)`
/// Vulkan-vs-CPU parity across aligned (`n % 4 == 0`), scalar-tail (`n % 4 != 0`), in-place,
/// and Q8-fused (`gelu_q8` / `gelu_erf_q8` / `gelu_erf_mul_q8` / `gelu_erf_mul_fused_q8`) paths.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn gelu_and_gelu_erf_vulkan_parity() {
    let Some(vk) = gpu() else {
        return;
    };
    let cpu = infr_cpu::CpuBackend::new();
    for n in [1usize, 3, 4, 7, 32, 255, 256, 515, 4096] {
        // Span [-6, 6] so all three Chebyshev regions + saturation of `erf.glsl` are exercised.
        let xi: Vec<f32> = (0..n)
            .map(|i| -6.0 + 12.0 * (i as f32) / (n.max(2) as f32 - 1.0))
            .collect();
        for erf in [false, true] {
            let label = if erf { "GeluErf" } else { "Gelu" };
            let mut g = Graph::new();
            let x = g.input(f32d(n));
            let dst = g.output(f32d(n));
            g.push(if erf {
                Op::GeluErf {
                    x,
                    dst,
                    n: n as u32,
                }
            } else {
                Op::Gelu {
                    x,
                    dst,
                    n: n as u32,
                }
            });
            let c = run(&cpu, &g, &[(x, &xi)], &[], dst, n);
            let v = run(&vk, &g, &[(x, &xi)], &[], dst, n);
            let err = maxerr(&c, &v);
            println!("{label} (n={n}) out-of-place max_err={err:e}");
            assert!(err < 1e-5, "{label}(n={n}) out-of-place diverges: {err:e}");

            // In-place (`dst == x`).
            let mut gi = Graph::new();
            let xi_t = gi.input(f32d(n));
            let act = gi.internal(f32d(n));
            let dsti = gi.output(f32d(n));
            gi.push(Op::Copy {
                src: xi_t,
                src_off: 0,
                dst: act,
                dst_off: 0,
                n: n as u32,
            });
            gi.push(if erf {
                Op::GeluErf {
                    x: act,
                    dst: act,
                    n: n as u32,
                }
            } else {
                Op::Gelu {
                    x: act,
                    dst: act,
                    n: n as u32,
                }
            });
            gi.push(Op::Copy {
                src: act,
                src_off: 0,
                dst: dsti,
                dst_off: 0,
                n: n as u32,
            });
            let ci = run(&cpu, &gi, &[(xi_t, &xi)], &[], dsti, n);
            let vi = run(&vk, &gi, &[(xi_t, &xi)], &[], dsti, n);
            let erri = maxerr(&ci, &vi);
            println!("{label} (n={n}) in-place max_err={erri:e}");
            assert!(erri < 1e-5, "{label}(n={n}) in-place diverges: {erri:e}");
        }
    }

    // Fused `-DQ8` paths: act -> Q8_0 Linear (m=1 and m=4, in_f=64, out_f=32).
    let (in_f, out_f) = (64usize, 32usize);
    let w_f32 = synth(out_f * in_f, 131);
    let mut w_q8 = Vec::with_capacity((w_f32.len() / 32) * 34);
    for blk in w_f32.as_chunks::<32>().0 {
        let amax = blk.iter().fold(0.0f32, |a, &x| a.max(x.abs()));
        let d = amax / 127.0;
        let inv = if d > 0.0 { 1.0 / d } else { 0.0 };
        w_q8.extend_from_slice(&half::f16::from_f32(d).to_le_bytes());
        for &x in blk {
            w_q8.push((x * inv).round().clamp(-127.0, 127.0) as i8 as u8);
        }
    }
    let run_q8 = |be: &dyn Backend,
                  g: &Graph,
                  ins: &[(TensorId, &[f32])],
                  w_id: TensorId,
                  dst_id: TensorId,
                  out_len: usize|
     -> Vec<f32> {
        let plan = be.compile(g).expect("compile");
        let mut keep: Vec<(TensorId, Box<dyn infr_core::backend::Buffer>)> = Vec::new();
        for &(id, data) in ins {
            let buf = be
                .alloc(data.len() * 4, BufferUsage::Activations)
                .expect("alloc in");
            be.upload(buf.as_ref(), bytemuck::cast_slice(data)).unwrap();
            keep.push((id, buf));
        }
        let wbuf = be.alloc(w_q8.len(), BufferUsage::Weights).expect("alloc w");
        be.upload(wbuf.as_ref(), &w_q8).unwrap();
        let obuf = be
            .alloc(out_len * 4, BufferUsage::Readback)
            .expect("alloc out");
        let mut b = Bindings::new();
        for (id, buf) in &keep {
            b.bind(*id, buf.as_ref());
        }
        b.bind(w_id, wbuf.as_ref());
        b.bind(dst_id, obuf.as_ref());
        be.execute(plan.as_ref(), &b).expect("execute");
        let mut o = vec![0f32; out_len];
        be.download(obuf.as_ref(), bytemuck::cast_slice_mut(&mut o))
            .unwrap();
        o
    };
    for m in [1usize, 4usize] {
        let gi: Vec<f32> = (0..m * in_f)
            .map(|i| -4.5 + 9.0 * (i as f32) / ((m * in_f) as f32))
            .collect();
        let ui = synth(m * in_f, 137 + m);
        let gu: Vec<f32> = (0..m)
            .flat_map(|r| {
                gi[r * in_f..(r + 1) * in_f]
                    .iter()
                    .chain(&ui[r * in_f..(r + 1) * in_f])
                    .copied()
                    .collect::<Vec<f32>>()
            })
            .collect();

        for kind in [
            "gelu_q8",
            "gelu_erf_q8",
            "gelu_erf_mul_q8",
            "gelu_erf_mul_fused_q8",
        ] {
            let mut g = Graph::new();
            let mid = g.internal(f32d(m * in_f));
            let w = g.weight(TensorDesc::new(vec![out_f, in_f], DType::Q8_0));
            let dst = g.output(f32d(m * out_f));
            let mut ins: Vec<(TensorId, &[f32])> = Vec::new();
            match kind {
                "gelu_q8" => {
                    let x = g.input(f32d(m * in_f));
                    g.push(Op::Gelu {
                        x,
                        dst: mid,
                        n: (m * in_f) as u32,
                    });
                    ins.push((x, &gi));
                }
                "gelu_erf_q8" => {
                    let x = g.input(f32d(m * in_f));
                    g.push(Op::GeluErf {
                        x,
                        dst: mid,
                        n: (m * in_f) as u32,
                    });
                    ins.push((x, &gi));
                }
                "gelu_erf_mul_q8" => {
                    let gate = g.input(f32d(m * in_f));
                    let up = g.input(f32d(m * in_f));
                    g.push(Op::GatedAct {
                        gate,
                        up,
                        dst: mid,
                        rows: m as u32,
                        nff: in_f as u32,
                        act: Activation::GeluErf,
                        up_off: 0,
                        up_stride: 0,
                        gate_stride: 0,
                        gate_block_width: 0,
                        swiglu_clamp: None,
                    });
                    ins.push((gate, &gi));
                    ins.push((up, &ui));
                }
                "gelu_erf_mul_fused_q8" => {
                    let gu_t = g.input(f32d(m * 2 * in_f));
                    g.push(Op::GatedActFused {
                        gu: gu_t,
                        dst: mid,
                        rows: m as u32,
                        nff: in_f as u32,
                        act: Activation::GeluErf,
                        swiglu_clamp: None,
                    });
                    ins.push((gu_t, &gu));
                }
                _ => unreachable!(),
            }
            g.push(Op::Linear {
                x: mid,
                weight: w,
                dst,
                m: m as u32,
                in_f: in_f as u32,
                out_f: out_f as u32,
                w_off: 0,
            });
            let c = run_q8(&cpu, &g, &ins, w, dst, m * out_f);
            let v = run_q8(&vk, &g, &ins, w, dst, m * out_f);
            let err = maxerr(&c, &v);
            println!("{kind} (m={m}) -> Q8_0 Linear max_err={err:e}");
            assert!(err < 1e-2, "{kind} (m={m}) diverges from CPU: {err:e}");
        }
    }
}
