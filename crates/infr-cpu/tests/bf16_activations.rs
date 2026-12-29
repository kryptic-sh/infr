//! The production CPU backend's f32 activations stay f32 over BF16 weights: `Op::Linear` of one
//! row and of several, the `Op::MoeFfn` expert GEMMs and the `Op::MoeRoute` router give the
//! values of [`CpuBackend::reference`]'s order to within what summing the same products in f32 in
//! another order can move them, at every SIMD tier the host has. Rounding the activations to
//! bf16 moves them much further.
//!
//! Every bound is computed from the inputs. An f32 sum of `n` fused products, in any order, is
//! within `γ(n)·Σ|w·x|` of the exact sum ([`gamma`]).

use std::sync::{Arc, Mutex};

use infr_core::backend::{Backend, Bindings, BufferUsage};
use infr_core::config::Config;
use infr_core::graph::{Activation, Graph, MoeGating, Op};
use infr_core::math;
use infr_core::simd::{self, SimdTier};
use infr_core::tensor::{DType, TensorDesc, TensorId};
use infr_cpu::CpuBackend;

/// The row counts: the one-row kernel and the prefill one.
const ROWS: [usize; 2] = [1, 5];

/// `n·u / (1 − n·u)`, `u` the f32 unit roundoff: the relative bound on `n` roundings.
fn gamma(n: usize) -> f64 {
    let nu = n as f64 * f64::from(f32::EPSILON) / 2.0;
    nu / (1.0 - nu)
}

/// `n` values in `[-1, 1)` with full f32 mantissas.
fn uniform(seed: u64, n: usize) -> Vec<f32> {
    (0..n)
        .map(|i| {
            let mut z = seed ^ (i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^= z >> 31;
            (z >> 40) as f32 / (1u64 << 23) as f32 - 1.0
        })
        .collect()
}

/// Activations that do not survive a narrowing to bf16.
fn activations(seed: u64, n: usize) -> Vec<f32> {
    let x = uniform(seed, n);
    assert!(x.iter().any(|&v| half::bf16::from_f32(v).to_f32() != v));
    x
}

/// `n` BF16 weights: their bytes, and their values.
fn weights(seed: u64, n: usize) -> (Vec<u8>, Vec<f32>) {
    let w: Vec<half::bf16> = uniform(seed, n)
        .into_iter()
        .map(|v| half::bf16::from_f32(v * 0.25))
        .collect();
    (
        w.iter().flat_map(|v| v.to_le_bytes()).collect(),
        w.iter().map(|v| v.to_f32()).collect(),
    )
}

/// The exact dot (in f64) and the sum of its terms' magnitudes.
fn dot(w: &[f32], x: &[f32]) -> (f64, f64) {
    assert_eq!(w.len(), x.len());
    w.iter().zip(x).fold((0.0, 0.0), |(s, m), (&a, &b)| {
        let p = f64::from(a) * f64::from(b);
        (s + p, m + p.abs())
    })
}

/// Run `g` on `be` with `inputs` uploaded, and read `outputs` back as f32.
fn run(
    be: &CpuBackend,
    g: &Graph,
    inputs: &[(TensorId, &[u8], BufferUsage)],
    outputs: &[(TensorId, usize)],
) -> Vec<Vec<f32>> {
    let plan = be.compile(g).expect("compile");
    let ins: Vec<_> = inputs
        .iter()
        .map(|&(id, bytes, usage)| {
            let b = be.alloc(bytes.len(), usage).expect("alloc");
            be.upload(b.as_ref(), bytes).expect("upload");
            (id, b)
        })
        .collect();
    let outs: Vec<_> = outputs
        .iter()
        .map(|&(id, n)| {
            let b = be.alloc(n * 4, BufferUsage::Readback).expect("alloc out");
            (id, n, b)
        })
        .collect();
    let mut binds = Bindings::new();
    for (id, b) in &ins {
        binds.bind(*id, b.as_ref());
    }
    for (id, _, b) in &outs {
        binds.bind(*id, b.as_ref());
    }
    be.execute(plan.as_ref(), &binds).expect("execute");
    outs.iter()
        .map(|(_, n, b)| {
            let mut o = vec![0f32; *n];
            be.download(b.as_ref(), bytemuck::cast_slice_mut(&mut o))
                .expect("download");
            o
        })
        .collect()
}

/// The largest excess of `got` over `want` past its bound, as a failure message.
fn excess(got: &[f32], want: &[f32], bounds: &[f64]) -> Option<String> {
    assert_eq!(got.len(), bounds.len(), "a bound per value");
    assert_eq!(want.len(), bounds.len(), "a bound per value");
    got.iter()
        .zip(want)
        .zip(bounds)
        .map(|((&a, &b), &bound)| (f64::from((a - b).abs()), bound))
        .filter(|&(d, bound)| d.is_nan() || d > bound)
        .max_by(|a, b| (a.0 / a.1).total_cmp(&(b.0 / b.1)))
        .map(|(d, bound)| format!("{d:e} away, over the bound {bound:e}"))
}

/// `f` over the activations `x`, on the production and the reference backend at every tier the
/// host has, and uncapped: each pair of values must be within its bound in `bounds`. Adds each
/// tier's worst excess to `failures`.
fn at_every_tier(
    what: &str,
    x: &[f32],
    f: impl Fn(&CpuBackend, &[f32]) -> Vec<f32>,
    bounds: &[f64],
    failures: &mut Vec<String>,
) {
    let rounded: Vec<f32> = x
        .iter()
        .map(|&v| half::bf16::from_f32(v).to_f32())
        .collect();
    // The tier ceiling is process-wide: `cargo test` runs a binary's tests as threads of one.
    static CEILING: Mutex<()> = Mutex::new(());
    let _ceiling = CEILING.lock().unwrap_or_else(|e| e.into_inner());
    let mut tiers: Vec<Option<SimdTier>> = SimdTier::ALL
        .into_iter()
        .filter(|t| t.supported())
        .map(Some)
        .collect();
    tiers.push(None);
    for tier in tiers {
        let backend = |reference: bool| {
            let mut cfg = Config::default();
            cfg.kernels.cpu.max_tier = tier;
            cfg.kernels.cpu.reference = reference;
            let be = CpuBackend::new_with(Arc::new(cfg));
            assert_eq!(simd::active(), tier.unwrap_or_else(SimdTier::best));
            be
        };
        let (got, want) = (f(&backend(false), x), f(&backend(true), x));
        assert!(
            want.iter().all(|v| v.is_finite()) && want.iter().any(|&v| v != 0.0),
            "{what}: the reference computes something"
        );
        // Otherwise the bounds would let rounded activations through.
        assert!(
            excess(&f(&backend(true), &rounded), &want, bounds).is_some(),
            "{what}: rounding the activations moves some value past its bound"
        );
        if let Some(e) = excess(&got, &want, bounds) {
            let at = tier.map_or("uncapped", |t| t.name());
            failures.push(format!(
                "{what} at {at}: production against the reference is {e}"
            ));
        }
    }
    simd::set_max(None);
}

#[test]
fn a_bf16_linear_keeps_f32_activations() {
    const OUT_F: usize = 16;
    let mut failures = Vec::new();
    // Widths that leave a remainder after each step of the 16-wide dot (64 and 16 elements).
    for in_f in [51, 179] {
        let (wbytes, w) = weights(1, OUT_F * in_f);
        for m in ROWS {
            let x = activations(2, m * in_f);
            let bounds: Vec<f64> = x
                .chunks_exact(in_f)
                .flat_map(|x| {
                    w.chunks_exact(in_f)
                        .map(move |w| 2.0 * gamma(in_f) * dot(w, x).1)
                })
                .collect();
            let mut g = Graph::new();
            let xin = g.input(TensorDesc::new(vec![m, in_f], DType::F32));
            let weight = g.weight(TensorDesc::new(vec![OUT_F, in_f], DType::Bf16));
            let dst = g.output(TensorDesc::new(vec![m, OUT_F], DType::F32));
            g.push(Op::Linear {
                x: xin,
                weight,
                dst,
                m: m as u32,
                in_f: in_f as u32,
                out_f: OUT_F as u32,
                w_off: 0,
            });
            at_every_tier(
                &format!("Linear in_f {in_f}, {m} rows"),
                &x,
                |be, x| {
                    let inputs = [
                        (xin, bytemuck::cast_slice(x), BufferUsage::Activations),
                        (weight, &wbytes[..], BufferUsage::Weights),
                    ];
                    run(be, &g, &inputs, &[(dst, m * OUT_F)]).remove(0)
                },
                &bounds,
                &mut failures,
            );
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// One expert taking every row with weight one, so the output is `D·(max(G·x, 0)² ⊙ U·x)`: the
/// gate, up and down GEMMs, over an activation whose operations are IEEE ones. The bound carries
/// each GEMM's summation error into the next.
#[test]
fn a_bf16_moe_keeps_f32_activations() {
    const NE: usize = 51;
    const NFF: usize = 40;
    let (gate_bytes, gate) = weights(3, NFF * NE);
    let (up_bytes, up) = weights(4, NFF * NE);
    let (down_bytes, down) = weights(5, NE * NFF);
    let (router_bytes, _) = weights(6, NE);
    let mut failures = Vec::new();
    for m in ROWS {
        let x = activations(7, m * NE);
        let mut bounds = Vec::new();
        for x in x.as_chunks::<NE>().0.iter() {
            // Per inner value `h`: how far a computed one is from the exact one, and how large
            // it can be.
            let h: Vec<(f64, f64)> = gate
                .as_chunks::<NE>()
                .0
                .iter()
                .zip(up.as_chunks::<NE>().0.iter())
                .map(|(g, u)| {
                    let ((a, am), (b, bm)) = (dot(g, x), dot(u, x));
                    let (da, db) = (gamma(NE) * am, gamma(NE) * bm);
                    let exact = a.max(0.0).powi(2) * b;
                    let most = (a.max(0.0) + da).powi(2) * (b.abs() + db);
                    // The square and the product round once each.
                    let err = most - exact.abs() + gamma(2) * most;
                    (err, most * (1.0 + gamma(2)))
                })
                .collect();
            for d in down.as_chunks::<NFF>().0.iter() {
                let carried: f64 = d
                    .iter()
                    .zip(&h)
                    .map(|(&w, &(err, most))| f64::from(w.abs()) * (err + gamma(NFF) * most))
                    .sum();
                bounds.push(2.0 * carried);
            }
        }
        let mut g = Graph::new();
        let xin = g.input(TensorDesc::new(vec![m, NE], DType::F32));
        let router = g.weight(TensorDesc::new(vec![1, NE], DType::Bf16));
        let gate_w = g.weight(TensorDesc::new(vec![1, NFF, NE], DType::Bf16));
        let up_w = g.weight(TensorDesc::new(vec![1, NFF, NE], DType::Bf16));
        let down_w = g.weight(TensorDesc::new(vec![1, NE, NFF], DType::Bf16));
        let dst = g.output(TensorDesc::new(vec![m, NE], DType::F32));
        g.push(Op::MoeFfn {
            x: xin,
            router_x: xin,
            router,
            gate_exps: gate_w,
            up_exps: up_w,
            down_exps: down_w,
            down_scale: None,
            fused_gate_up: false,
            ungated: false,
            router_ne: 0,
            dst,
            ne: NE as u32,
            n_expert: 1,
            n_used: 1,
            n_ff_exp: NFF as u32,
            scale: 1.0,
            act: Activation::ReluSquared,
            swiglu_clamp: None,
            gating: MoeGating::Softmax,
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
            expert_ids: None,
        });
        at_every_tier(
            &format!("MoeFfn, {m} rows"),
            &x,
            |be, x| {
                let inputs = [
                    (xin, bytemuck::cast_slice(x), BufferUsage::Activations),
                    (router, &router_bytes[..], BufferUsage::Weights),
                    (gate_w, &gate_bytes[..], BufferUsage::Weights),
                    (up_w, &up_bytes[..], BufferUsage::Weights),
                    (down_w, &down_bytes[..], BufferUsage::Weights),
                ];
                run(be, &g, &inputs, &[(dst, m * NE)]).remove(0)
            },
            &bounds,
            &mut failures,
        );
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// The router's logits reach the sigmoid scores, and a score is within the sigmoid's span over
/// the interval both logits lie in.
#[test]
fn a_bf16_router_keeps_f32_activations() {
    const NE: usize = 51;
    const N_EXPERT: usize = 16;
    let (router_bytes, router_w) = weights(8, N_EXPERT * NE);
    let mut failures = Vec::new();
    for m in ROWS {
        let x = activations(9, m * NE);
        let bounds: Vec<f64> = x
            .as_chunks::<NE>()
            .0
            .iter()
            .flat_map(|x| {
                router_w.as_chunks::<NE>().0.iter().map(move |w| {
                    let (l, lm) = dot(w, x);
                    let d = gamma(NE) * lm;
                    let lo = math::sigmoid(((l - d) as f32).next_down());
                    let hi = math::sigmoid(((l + d) as f32).next_up());
                    f64::from(hi - lo)
                })
            })
            .collect();
        let mut g = Graph::new();
        let xin = g.input(TensorDesc::new(vec![m, NE], DType::F32));
        let router = g.weight(TensorDesc::new(vec![N_EXPERT, NE], DType::Bf16));
        let ids = g.output(TensorDesc::new(vec![m, 2], DType::F32));
        let scores = g.output(TensorDesc::new(vec![m, N_EXPERT], DType::F32));
        g.push(Op::MoeRoute {
            router_x: xin,
            router,
            exp_probs_b: None,
            router_b: None,
            dst_ids: ids,
            dst_scores: Some(scores),
            ne: NE as u32,
            n_expert: N_EXPERT as u32,
            n_used: 2,
            gating: MoeGating::Sigmoid,
            n_expert_groups: 0,
            n_expert_groups_used: 0,
        });
        at_every_tier(
            &format!("MoeRoute, {m} rows"),
            &x,
            |be, x| {
                let inputs = [
                    (xin, bytemuck::cast_slice(x), BufferUsage::Activations),
                    (router, &router_bytes[..], BufferUsage::Weights),
                ];
                run(be, &g, &inputs, &[(ids, m * 2), (scores, m * N_EXPERT)]).remove(1)
            },
            &bounds,
            &mut failures,
        );
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
