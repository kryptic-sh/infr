//! `Op::MoeFfn` and `Op::MoeRoute` with the router and expert biases and SwigluOai, against an
//! f64 host reference of the whole op.

use super::*;
use infr_core::graph::MoeGating;
use infr_core::tensor::TensorDesc;

const NE: usize = 16;
const NFF: usize = 8;

/// What a reference leaves out or does wrong, to show that the inputs tell it apart.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Mistake {
    no_router_bias: bool,
    router_bias_selects_only: bool,
    router_bias_weighs_only: bool,
    swap_gate_up: bool,
    swap_up_down: bool,
    one_expert_bias: bool,
}

/// One op's sizes and weights. Banks are f32: gate and up `[n_expert, NFF, NE]`, down
/// `[n_expert, NE, NFF]`.
struct Fixture {
    rows: usize,
    n_expert: usize,
    n_used: usize,
    x: Vec<f32>,
    router: Vec<f32>,
    gate: Vec<f32>,
    up: Vec<f32>,
    down: Vec<f32>,
    router_b: Vec<f32>,
    gate_b: Vec<f32>,
    up_b: Vec<f32>,
    down_b: Vec<f32>,
}

/// `n` values in `[-scale, scale)`, deterministic in `seed`.
fn values(seed: u64, n: usize, scale: f32) -> Vec<f32> {
    let mut rng = rngr::XorShift64::new(seed.wrapping_mul(rngr::GOLDEN_GAMMA) | 1);
    (0..n)
        .map(|_| (rng.next_f64() as f32 - 0.5) * 2.0 * scale)
        .collect()
}

impl Fixture {
    fn new(rows: usize, n_expert: usize, n_used: usize) -> Self {
        // Every expert's bias row differs from every other's.
        let per_expert = |width: usize, step: f32| {
            (0..n_expert * width)
                .map(|i| step * ((i / width) as f32 + 1.0) * (1.0 + (i % width) as f32 * 0.13))
                .collect::<Vec<f32>>()
        };
        Self {
            rows,
            n_expert,
            n_used,
            x: values(1, rows * NE, 1.0),
            router: values(2, n_expert * NE, 0.4),
            // Wide enough that gate and up pass the clamps on both sides.
            gate: values(3, n_expert * NFF * NE, 6.0),
            up: values(4, n_expert * NFF * NE, 6.0),
            down: values(5, n_expert * NE * NFF, 0.2),
            router_b: (0..n_expert)
                .map(|e| ((e * 5 + 2) % n_expert) as f32 * 0.9 - 1.5)
                .collect(),
            gate_b: per_expert(NFF, 0.45),
            up_b: per_expert(NFF, -0.3),
            down_b: per_expert(NE, 0.07),
        }
    }

    /// The selected experts and weights of one row, and the biased logits.
    fn route(&self, row: &[f64], m: Mistake) -> (Vec<usize>, Vec<f64>) {
        let logits: Vec<f64> = self
            .router
            .chunks(NE)
            .map(|w| w.iter().zip(row).map(|(&w, &x)| w as f64 * x).sum())
            .collect();
        let biased: Vec<f64> = logits
            .iter()
            .zip(&self.router_b)
            .map(|(&l, &b)| l + b as f64)
            .collect();
        let select = if m.no_router_bias || m.router_bias_weighs_only {
            &logits
        } else {
            &biased
        };
        let weigh = if m.no_router_bias || m.router_bias_selects_only {
            &logits
        } else {
            &biased
        };
        let mut idx: Vec<usize> = (0..self.n_expert).collect();
        idx.sort_by(|&a, &b| select[b].total_cmp(&select[a]));
        idx.truncate(self.n_used);
        let sum: f64 = idx.iter().map(|&e| weigh[e].exp()).sum();
        let w = idx.iter().map(|&e| weigh[e].exp() / sum).collect();
        (idx, w)
    }

    fn reference(&self, m: Mistake) -> Vec<f64> {
        let mut out = vec![0f64; self.rows * NE];
        for r in 0..self.rows {
            let row: Vec<f64> = self.x[r * NE..(r + 1) * NE]
                .iter()
                .map(|&v| v as f64)
                .collect();
            let (idx, w) = self.route(&row, m);
            for (&e, &w) in idx.iter().zip(&w) {
                let b = if m.one_expert_bias { 0 } else { e };
                let proj = |bank: &[f32], f: usize| -> f64 {
                    let at = (e * NFF + f) * NE;
                    (0..NE).map(|k| bank[at + k] as f64 * row[k]).sum()
                };
                let (mut gb, mut ub) = (&self.gate_b, &self.up_b);
                if m.swap_gate_up {
                    std::mem::swap(&mut gb, &mut ub);
                }
                let act: Vec<f64> = (0..NFF)
                    .map(|f| {
                        let ub_f = if m.swap_up_down {
                            self.down_b[b * NE + f]
                        } else {
                            ub[b * NFF + f]
                        };
                        let gate = proj(&self.gate, f) + gb[b * NFF + f] as f64;
                        let up = proj(&self.up, f) + ub_f as f64;
                        let x = gate.min(7.0);
                        x / (1.0 + (-1.702 * x).exp()) * (up.clamp(-7.0, 7.0) + 1.0)
                    })
                    .collect();
                for o in 0..NE {
                    let at = (e * NE + o) * NFF;
                    let y: f64 = (0..NFF)
                        .map(|f| self.down[at + f] as f64 * act[f])
                        .sum::<f64>()
                        + self.down_b[b * NE + o] as f64;
                    out[r * NE + o] += w * y;
                }
            }
        }
        out
    }

    /// The op, with `fused` choosing one gate/up bank over two, and `edit` changing it first.
    fn run(&self, fused: bool, edit: impl FnOnce(&mut Op)) -> Result<Vec<f32>> {
        let (rows, n_expert, n_used) = (self.rows, self.n_expert, self.n_used);
        let be = CpuBackend::new();
        let mut g = Graph::new();
        let x = g.input(TensorDesc::new(vec![rows, NE], DType::F32));
        let router = g.weight(TensorDesc::new(vec![n_expert, NE], DType::F32));
        let gu_rows = if fused { 2 * NFF } else { NFF };
        let gate = g.weight(TensorDesc::new(vec![n_expert, gu_rows, NE], DType::F32));
        let up = if fused {
            gate
        } else {
            g.weight(TensorDesc::new(vec![n_expert, NFF, NE], DType::F32))
        };
        let down = g.weight(TensorDesc::new(vec![n_expert, NE, NFF], DType::F32));
        let mut vector = |n: usize| g.weight(TensorDesc::new(vec![n], DType::F32));
        let router_b = vector(self.router_b.len());
        let gate_b = vector(self.gate_b.len());
        let up_b = vector(self.up_b.len());
        let down_b = vector(self.down_b.len());
        let dst = g.output(TensorDesc::new(vec![rows, NE], DType::F32));
        let mut op = Op::MoeFfn {
            x,
            router_x: x,
            router,
            gate_exps: gate,
            up_exps: up,
            down_exps: down,
            in_scale: None,
            down_scale: None,
            fused_gate_up: fused,
            ungated: false,
            router_ne: 0,
            dst,
            ne: NE as u32,
            n_expert: n_expert as u32,
            n_used: n_used as u32,
            n_ff_exp: NFF as u32,
            scale: 1.0,
            act: Activation::SwigluOai,
            gating: MoeGating::Softmax,
            norm_w: true,
            weight_before: false,
            ep_band: None,
            exp_probs_b: None,
            router_b: Some(router_b),
            gate_exps_b: Some(gate_b),
            up_exps_b: Some(up_b),
            down_exps_b: Some(down_b),
            n_expert_groups: 0,
            n_expert_groups_used: 0,
            swiglu_clamp: None,
            expert_ids: None,
        };
        edit(&mut op);
        g.push(op);
        let gate_data: Vec<f32> = if fused {
            self.gate
                .chunks(NFF * NE)
                .zip(self.up.chunks(NFF * NE))
                .flat_map(|(g, u)| g.iter().chain(u).copied())
                .collect()
        } else {
            self.gate.clone()
        };
        let mut data = vec![
            (x, &self.x),
            (router, &self.router),
            (gate, &gate_data),
            (down, &self.down),
            (router_b, &self.router_b),
            (gate_b, &self.gate_b),
            (up_b, &self.up_b),
            (down_b, &self.down_b),
        ];
        if !fused {
            data.push((up, &self.up));
        }
        run_graph(&be, &g, &data, dst)
    }
}

fn run_graph(
    be: &CpuBackend,
    g: &Graph,
    data: &[(TensorId, &Vec<f32>)],
    dst: TensorId,
) -> Result<Vec<f32>> {
    let bufs: Vec<_> = data
        .iter()
        .map(|(id, v)| {
            let b = be.alloc(v.len() * 4, BufferUsage::Weights).unwrap();
            be.upload(b.as_ref(), bytemuck::cast_slice(v)).unwrap();
            (*id, b)
        })
        .collect();
    let n = g.desc(dst).numel();
    let out = be.alloc(n * 4, BufferUsage::Readback).unwrap();
    let mut bind = Bindings::new();
    for (id, b) in &bufs {
        bind.bind(*id, b.as_ref());
    }
    bind.bind(dst, out.as_ref());
    let plan = be.compile(g)?;
    be.execute(plan.as_ref(), &bind)?;
    let mut bytes = vec![0u8; n * 4];
    be.download(out.as_ref(), &mut bytes)?;
    Ok(bytemuck::cast_slice(&bytes).to_vec())
}

/// The largest difference between `got` and `want`, relative to the largest `want`.
fn distance(got: &[f64], want: &[f64]) -> f64 {
    assert_eq!(got.len(), want.len(), "outputs for reference values");
    let top = want.iter().fold(1f64, |m, v| m.max(v.abs()));
    got.iter()
        .zip(want)
        .fold(0f64, |m, (g, w)| infr_testkit::nan_max64(m, (g - w).abs()))
        / top
}

#[test]
fn a_nan_output_is_no_distance_from_the_reference() {
    let want = [1.0f64, -2.0, 3.0];
    assert_eq!(distance(&want, &want), 0.0);
    for got in infr_testkit::nan_plants(&[1.0, -2.0, 3.0]) {
        let got: Vec<f64> = got.iter().map(|&v| f64::from(v)).collect();
        assert!(distance(&got, &want).is_nan(), "{got:?}");
    }
}

const SHAPES: [(usize, usize, usize); 4] = [(1, 1, 1), (5, 1, 1), (1, 6, 3), (7, 6, 3)];

#[test]
fn biased_swiglu_oai_experts_match_the_f64_reference() {
    for (rows, n_expert, n_used) in SHAPES {
        let f = Fixture::new(rows, n_expert, n_used);
        let want = f.reference(Mistake::default());
        for fused in [false, true] {
            let got = f.run(fused, |_| {}).unwrap();
            let got: Vec<f64> = got.iter().map(|&v| v as f64).collect();
            let d = distance(&got, &want);
            assert!(
                d < 1e-5,
                "rows {rows}, {n_used}/{n_expert} experts, fused {fused}: off by {d}"
            );
        }
    }
}

/// The inputs above tell each way of getting a bias wrong from the right one.
#[test]
fn the_bias_inputs_show_every_mistake() {
    let f = Fixture::new(7, 6, 3);
    let want = f.reference(Mistake::default());
    let on = |edit: fn(&mut Mistake)| {
        let mut m = Mistake::default();
        edit(&mut m);
        m
    };
    for m in [
        on(|m| m.no_router_bias = true),
        on(|m| m.router_bias_selects_only = true),
        on(|m| m.router_bias_weighs_only = true),
        on(|m| m.swap_gate_up = true),
        on(|m| m.swap_up_down = true),
        on(|m| m.one_expert_bias = true),
    ] {
        let d = distance(&f.reference(m), &want);
        assert!(d > 1e-2, "{m:?} moves the output by only {d}");
    }
    // Both clamps are passed, on both sides of the up value.
    let proj: Vec<f32> = [&f.gate, &f.up]
        .iter()
        .flat_map(|bank| bank.chunks(NE))
        .map(|w| w.iter().zip(&f.x[..NE]).map(|(w, x)| w * x).sum())
        .collect();
    let (gate, up) = proj.split_at(proj.len() / 2);
    assert!(gate.iter().any(|&v| v > 7.0));
    assert!(up.iter().any(|&v| v > 7.0) && up.iter().any(|&v| v < -7.0));
}

#[test]
fn the_route_op_selects_and_scores_with_the_router_bias() {
    let f = Fixture::new(7, 6, 3);
    let be = CpuBackend::new();
    let mut g = Graph::new();
    let x = g.input(TensorDesc::new(vec![f.rows, NE], DType::F32));
    let router = g.weight(TensorDesc::new(vec![f.n_expert, NE], DType::F32));
    let router_b = g.weight(TensorDesc::new(vec![f.n_expert], DType::F32));
    let ids = g.output(TensorDesc::new(vec![f.rows, f.n_used], DType::F32));
    let scores = g.output(TensorDesc::new(vec![f.rows, f.n_expert], DType::F32));
    g.push(Op::MoeRoute {
        router_x: x,
        router,
        exp_probs_b: None,
        router_b: Some(router_b),
        dst_ids: ids,
        dst_scores: Some(scores),
        ne: NE as u32,
        n_expert: f.n_expert as u32,
        n_used: f.n_used as u32,
        gating: MoeGating::Softmax,
        n_expert_groups: 0,
        n_expert_groups_used: 0,
    });
    let data = [(x, &f.x), (router, &f.router), (router_b, &f.router_b)];
    let upload = |v: &[f32]| {
        let b = be.alloc(v.len() * 4, BufferUsage::Weights).unwrap();
        be.upload(b.as_ref(), bytemuck::cast_slice(v)).unwrap();
        b
    };
    let bufs: Vec<_> = data.iter().map(|(id, v)| (*id, upload(v))).collect();
    let out_ids = upload(&vec![0f32; f.rows * f.n_used]);
    let out_scores = upload(&vec![0f32; f.rows * f.n_expert]);
    let mut bind = Bindings::new();
    for (id, b) in &bufs {
        bind.bind(*id, b.as_ref());
    }
    bind.bind(ids, out_ids.as_ref());
    bind.bind(scores, out_scores.as_ref());
    let plan = be.compile(&g).unwrap();
    be.execute(plan.as_ref(), &bind).unwrap();
    let read = |b: &dyn Buffer, n: usize| {
        let mut bytes = vec![0u8; n * 4];
        be.download(b, &mut bytes).unwrap();
        bytemuck::cast_slice::<u8, u32>(&bytes).to_vec()
    };
    let got_ids = read(out_ids.as_ref(), f.rows * f.n_used);
    let got_scores = read(out_scores.as_ref(), f.rows * f.n_expert);
    for r in 0..f.rows {
        let row: Vec<f64> = f.x[r * NE..(r + 1) * NE]
            .iter()
            .map(|&v| v as f64)
            .collect();
        let (want, weights) = f.route(&row, Mistake::default());
        let at = r * f.n_used..(r + 1) * f.n_used;
        let got: Vec<usize> = got_ids[at].iter().map(|&v| v as usize).collect();
        assert_eq!(got, want, "row {r}");
        // The scores are the full softmax of the biased logits: over the selected experts they
        // are in the ratios of the weights.
        let score = |e: usize| f32::from_bits(got_scores[r * f.n_expert + e]) as f64;
        let sum: f64 = want.iter().map(|&e| score(e)).sum();
        for (&e, &w) in want.iter().zip(&weights) {
            assert!((score(e) / sum - w).abs() < 1e-5, "row {r}, expert {e}");
        }
    }
}

#[test]
fn what_the_biases_do_not_define_is_refused() {
    let f = Fixture::new(2, 6, 3);
    let refused = |edit: fn(&mut Op), want: &str| {
        let e = f.run(false, edit).expect_err(want).to_string();
        assert!(e.contains(want), "refused for another reason: {e}");
    };
    refused(
        |op| {
            let Op::MoeFfn { swiglu_clamp, .. } = op else {
                unreachable!()
            };
            *swiglu_clamp = Some(infr_core::graph::SwigluClamp::PreAct(4.0));
        },
        "swiglu_clamp is defined",
    );
    refused(
        |op| {
            let Op::MoeFfn { weight_before, .. } = op else {
                unreachable!()
            };
            *weight_before = true;
        },
        "weight_before is not defined",
    );
    refused(
        |op| {
            let Op::MoeFfn {
                weight_before, act, ..
            } = op
            else {
                unreachable!()
            };
            (*weight_before, *act) = (true, Activation::Silu);
        },
        "weight_before is not defined",
    );
    refused(
        |op| {
            let Op::MoeFfn {
                down_scale,
                router_b,
                ..
            } = op
            else {
                unreachable!()
            };
            *down_scale = *router_b;
        },
        "down_scale with down_exps_b",
    );
    // Each bias bound to a tensor of another length.
    refused(
        |op| {
            let Op::MoeFfn {
                router_b,
                gate_exps_b,
                ..
            } = op
            else {
                unreachable!()
            };
            *router_b = *gate_exps_b;
        },
        "router_b holds",
    );
    refused(
        |op| {
            let Op::MoeFfn {
                router_b,
                gate_exps_b,
                ..
            } = op
            else {
                unreachable!()
            };
            *gate_exps_b = *router_b;
        },
        "gate_exps_b holds",
    );
    refused(
        |op| {
            let Op::MoeFfn {
                router_b,
                up_exps_b,
                ..
            } = op
            else {
                unreachable!()
            };
            *up_exps_b = *router_b;
        },
        "up_exps_b holds",
    );
    refused(
        |op| {
            let Op::MoeFfn {
                router_b,
                down_exps_b,
                ..
            } = op
            else {
                unreachable!()
            };
            *down_exps_b = *router_b;
        },
        "down_exps_b holds",
    );
}

/// The dense gated ops compute SwigluOai on the CPU, and refuse a `swiglu_clamp` beside it.
#[test]
fn dense_gated_ops_compute_swiglu_oai_and_take_no_clamp() {
    let be = CpuBackend::new();
    // One row of gate then up: what `GatedActFused` reads, and `GatedAct` in two tensors.
    let (gate, up) = (vec![-2.0f32, 0.5, 9.0, 3.0], vec![1.0f32, -9.0, 2.0, 8.0]);
    let gu: Vec<f32> = gate.iter().chain(&up).copied().collect();
    for fused in [false, true] {
        for swiglu_clamp in [None, Some(infr_core::graph::SwigluClamp::PreAct(4.0))] {
            let mut g = Graph::new();
            let n = gate.len();
            let gi = g.input(TensorDesc::new(vec![1, n], DType::F32));
            let ui = g.input(TensorDesc::new(vec![1, n], DType::F32));
            let gui = g.input(TensorDesc::new(vec![1, 2 * n], DType::F32));
            let dst = g.output(TensorDesc::new(vec![1, n], DType::F32));
            let (rows, nff, act) = (1, n as u32, Activation::SwigluOai);
            g.push(if fused {
                Op::GatedActFused {
                    gu: gui,
                    dst,
                    rows,
                    nff,
                    act,
                    swiglu_clamp,
                }
            } else {
                Op::GatedAct {
                    gate: gi,
                    up: ui,
                    dst,
                    rows,
                    nff,
                    act,
                    up_off: 0,
                    up_stride: 0,
                    gate_stride: 0,
                    gate_block_width: 0,
                    swiglu_clamp,
                }
            });
            let data = if fused {
                vec![(gui, &gu)]
            } else {
                vec![(gi, &gate), (ui, &up)]
            };
            let got = run_graph(&be, &g, &data, dst);
            if swiglu_clamp.is_some() {
                let e = got.expect_err("a clamp beside SwigluOai").to_string();
                assert!(e.contains("swiglu_clamp is defined"), "{e}");
                continue;
            }
            for ((&g, &u), got) in gate.iter().zip(&up).zip(got.unwrap()) {
                let x = (g as f64).min(7.0);
                let want = x / (1.0 + (-1.702 * x).exp()) * ((u as f64).clamp(-7.0, 7.0) + 1.0);
                assert!(
                    (got as f64 - want).abs() <= want.abs() * 1e-6,
                    "fused {fused}, gate {g}, up {u}: {got}, want {want}"
                );
            }
        }
    }
}

/// `Op::MoeFfn` scores a full-width `router_x` against `[n_expert, router_ne]` while running the
/// expert banks over a narrower latent `x` (`ne != router_ne`).
#[test]
fn moe_ffn_routes_full_width_input_over_latent_experts() {
    let (rows, router_ne, latent_ne, n_expert, n_used, nff) = (3, 16, 8, 4, 2, 6);
    let x = values(11, rows * latent_ne, 1.0);
    let router_x = values(12, rows * router_ne, 1.0);
    let router = values(13, n_expert * router_ne, 0.4);
    let gate = values(14, n_expert * nff * latent_ne, 0.5);
    let up = values(15, n_expert * nff * latent_ne, 0.5);
    let down = values(16, n_expert * latent_ne * nff, 0.3);

    let be = CpuBackend::new();
    let mut g = Graph::new();
    let xi = g.input(TensorDesc::new(vec![rows, latent_ne], DType::F32));
    let rxi = g.input(TensorDesc::new(vec![rows, router_ne], DType::F32));
    let rw = g.weight(TensorDesc::new(vec![n_expert, router_ne], DType::F32));
    let gw = g.weight(TensorDesc::new(vec![n_expert, nff, latent_ne], DType::F32));
    let uw = g.weight(TensorDesc::new(vec![n_expert, nff, latent_ne], DType::F32));
    let dw = g.weight(TensorDesc::new(vec![n_expert, latent_ne, nff], DType::F32));
    let dst = g.output(TensorDesc::new(vec![rows, latent_ne], DType::F32));
    g.push(Op::MoeFfn {
        x: xi,
        router_x: rxi,
        router: rw,
        gate_exps: gw,
        up_exps: uw,
        down_exps: dw,
        in_scale: None,
        down_scale: None,
        fused_gate_up: false,
        ungated: false,
        router_ne: router_ne as u32,
        dst,
        ne: latent_ne as u32,
        n_expert: n_expert as u32,
        n_used: n_used as u32,
        n_ff_exp: nff as u32,
        scale: 1.5,
        act: Activation::Silu,
        gating: MoeGating::Sigmoid,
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
    });
    let got = run_graph(
        &be,
        &g,
        &[
            (xi, &x),
            (rxi, &router_x),
            (rw, &router),
            (gw, &gate),
            (uw, &up),
            (dw, &down),
        ],
        dst,
    )
    .expect("latent MoE run");

    for r in 0..rows {
        let rx_row = &router_x[r * router_ne..(r + 1) * router_ne];
        let x_row = &x[r * latent_ne..(r + 1) * latent_ne];
        let mut probs: Vec<(usize, f64)> = router
            .chunks(router_ne)
            .enumerate()
            .map(|(e, w)| {
                let z: f64 = w
                    .iter()
                    .zip(rx_row)
                    .map(|(&wv, &xv)| wv as f64 * xv as f64)
                    .sum();
                (e, 1.0 / (1.0 + (-z).exp()))
            })
            .collect();
        probs.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        probs.truncate(n_used);
        let sum: f64 = probs.iter().map(|&(_, p)| p).sum();
        let mut want = vec![0.0f64; latent_ne];
        for (e, p) in probs {
            let weight = (p / sum) * 1.5;
            for o in 0..latent_ne {
                let mut acc = 0.0f64;
                for f in 0..nff {
                    let gv: f64 = (0..latent_ne)
                        .map(|k| gate[(e * nff + f) * latent_ne + k] as f64 * x_row[k] as f64)
                        .sum();
                    let uv: f64 = (0..latent_ne)
                        .map(|k| up[(e * nff + f) * latent_ne + k] as f64 * x_row[k] as f64)
                        .sum();
                    let silu = gv / (1.0 + (-gv).exp());
                    acc += down[(e * latent_ne + o) * nff + f] as f64 * (silu * uv);
                }
                want[o] += weight * acc;
            }
        }
        for o in 0..latent_ne {
            let diff = (got[r * latent_ne + o] as f64 - want[o]).abs();
            assert!(diff < 1e-5, "row {r} col {o}: diff {diff}");
        }
    }
}
