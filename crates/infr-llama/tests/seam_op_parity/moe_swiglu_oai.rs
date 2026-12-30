//! gpt-oss's routed experts on Vulkan: `Activation::SwigluOai`, the router bias and the per-expert
//! gate, up and down biases, over Q4_K and MXFP4 banks, on the batched and the small-batch expert
//! routes. The reference is an f64 evaluation of the whole op with a bound on each output, computed
//! from the operands: f32 rounding of each sum. Where the down projection reads int8 activations,
//! the reference quantizes them as the quantizer does ([`quantize`]), and the bound adds a code
//! step for each element whose f32 rounding could reach the other side of a half-step.
//!
//! The inputs make the gate/up projections' int8 activations exact: every value is `k / 256` for an
//! integer `k`, and each 32-element block holds a `±127 / 256`, so the block scale is `1 / 256`.

use super::*;
use infr_core::emulate::quantize;
use infr_core::precision::{Int8Block, Int8Quant, Int8Variant, QRound, ScaleType};
use infr_gguf::dequant::{dequant_block, dequant_factored};
#[cfg(not(target_os = "macos"))]
use infr_vulkan::VulkanBackend;
use std::sync::Arc;

const NE: usize = 256;
const NFF: usize = 256;
const N_EXPERT: usize = 6;
const N_USED: usize = 3;
const SCALE: f32 = 1.0 / 256.0;
const BLOCK: usize = 32;
/// Rows that take the small-batch route, one of them decode's, and rows past `moe.small_m` that
/// take the batched one.
const ROWS: [usize; 3] = [1, 3, 24];
const SMALL_M: usize = 8;
/// How far past the bound each mistake must put some output, in every run the GPU is held in.
const SHOWN: f64 = 2.0;

/// One GPU run of every field: its row count and the two tuning switches it pins.
#[derive(Clone, Copy, Debug)]
struct Run {
    rows: usize,
    int8: bool,
    experts_hi: bool,
}

/// The runs of every field over `dt` banks: each row count on the int8 and the f32 expert tier,
/// and for Q4_K the batched path without the outlier quantizer, whose activation then quantizes
/// its own output.
fn runs(dt: DType) -> Vec<Run> {
    let run = |rows, int8, experts_hi| Run {
        rows,
        int8,
        experts_hi,
    };
    let mut out: Vec<Run> = [true, false]
        .into_iter()
        .flat_map(|int8| ROWS.map(|rows| run(rows, int8, true)))
        .collect();
    if dt == DType::Q4K {
        out.push(run(ROWS[ROWS.len() - 1], true, false));
    }
    out
}

/// What a reference leaves out or does wrong, to show that the inputs tell it apart.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Mistake {
    None,
    NoRouterBias,
    RouterBiasSelectsOnly,
    NoGateBias,
    NoUpBias,
    NoDownBias,
    SwapGateUp,
    NoGateClamp,
    NoUpClamp,
    FirstExpertBias,
    SlotBias,
    PairBias,
    /// The gate, or up, projection returns zeros: the biases alone feed that side.
    ZeroGateWeights,
    ZeroUpWeights,
    /// The gate and up projections read another expert's weights.
    OtherExpertWeights,
}

const MISTAKES: [Mistake; 14] = [
    Mistake::NoRouterBias,
    Mistake::RouterBiasSelectsOnly,
    Mistake::NoGateBias,
    Mistake::NoUpBias,
    Mistake::NoDownBias,
    Mistake::SwapGateUp,
    Mistake::NoGateClamp,
    Mistake::NoUpClamp,
    Mistake::FirstExpertBias,
    Mistake::SlotBias,
    Mistake::PairBias,
    Mistake::ZeroGateWeights,
    Mistake::ZeroUpWeights,
    Mistake::OtherExpertWeights,
];

/// Which of the op's optional fields a case sets, and what else it asks.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Fields {
    act: Activation,
    router_b: bool,
    gate_b: bool,
    up_b: bool,
    down_b: bool,
    /// One `[n_expert, 2 * n_ff, ne]` gate|up bank.
    fused: bool,
    /// An `Op::Add` of a residual follows, which the plan folds into the expert sum.
    residual: bool,
}

const ALL: Fields = Fields {
    act: Activation::SwigluOai,
    router_b: true,
    gate_b: true,
    up_b: true,
    down_b: true,
    fused: false,
    residual: false,
};

/// A bank's dense values, and per element the magnitude of its terms, a Q4_K minimum's included
/// (`value = d·sc·code + dmin·m`; MXFP4 has no minimum).
struct Bank {
    bytes: Vec<u8>,
    w: Vec<f64>,
    mag: Vec<f64>,
}

/// The Q4_K block scale and minimum. Larger ones, as the synthetic payload's defaults are, grow
/// the sums' rounding bounds past the mistakes; smaller ones leave the projections so far under
/// the biases that a wrong or missing weight read shows nothing.
const Q4K_SCALES: (f32, f32) = (5e-3, 5e-3);

fn bank(dt: DType, n: usize, seed: u32) -> Bank {
    let mut bytes = infr_testkit::synth_weight(dt, n, seed);
    if dt == DType::Q4K {
        let spec = infr_core::decode_spec::block_spec(dt);
        for block in bytes.chunks_mut(spec.block_bytes) {
            spec.write_scales(block, Q4K_SCALES.0, Q4K_SCALES.1);
        }
    }
    let w: Vec<f64> = dequant_block(dt, &bytes)
        .expect("dequant")
        .iter()
        .map(|&v| v as f64)
        .collect();
    let mag = if dt == DType::Q4K {
        let f = dequant_factored(dt, &bytes).expect("factored");
        (0..n)
            .map(|i| {
                let blk = i / f.dblk;
                let (d, dmin) = (f.dd[2 * blk].to_f64(), f.dd[2 * blk + 1].to_f64());
                let (sc, m) = (f.scm[i / 16 * 2], f.scm[i / 16 * 2 + 1]);
                let min = (dmin * f64::from(m)).abs();
                (d * f64::from(sc)).abs() * f64::from(f.codes[i]) + min
            })
            .collect()
    } else {
        w.iter().map(|v| v.abs()).collect()
    };
    Bank { bytes, w, mag }
}

struct Fixture {
    dt: DType,
    x: Vec<f32>,
    router: Vec<f32>,
    gate: Bank,
    up: Bank,
    down: Bank,
    router_b: Vec<f32>,
    gate_b: Vec<f32>,
    up_b: Vec<f32>,
    down_b: Vec<f32>,
    residual: Vec<f32>,
}

const MAX_ROWS: usize = ROWS[ROWS.len() - 1];

impl Fixture {
    fn new(dt: DType) -> Self {
        let mut rng = infr_testkit::lcg_bytes(11, MAX_ROWS * NE).into_iter();
        let x = (0..MAX_ROWS * NE)
            .map(|i| {
                let k = i32::from(rng.next().expect("a byte") % 255) - 127;
                // Each block's largest: the scale is then exactly `SCALE`.
                let k = if i % BLOCK == 0 { 127 } else { k };
                k as f32 * SCALE
            })
            .collect();
        let bytes = infr_testkit::lcg_bytes(12, N_EXPERT * NE);
        let router = bytes
            .iter()
            .map(|&b| (f32::from(b) - 127.5) / 320.0)
            .collect();
        // Every expert's row differs from every other's, and they reach past the clamps.
        let per_expert = |width: usize, scale: f32, step: f32| -> Vec<f32> {
            (0..N_EXPERT * width)
                .map(|i| scale * ((i / width) as f32 - 2.5) + step * ((i % width) % 7) as f32)
                .collect()
        };
        Self {
            dt,
            x,
            router,
            gate: bank(dt, N_EXPERT * NFF * NE, 21),
            up: bank(dt, N_EXPERT * NFF * NE, 22),
            down: bank(dt, N_EXPERT * NE * NFF, 23),
            router_b: (0..N_EXPERT)
                .map(|e| ((e * 5 + 4) % N_EXPERT) as f32 * 0.9 - 1.5)
                .collect(),
            gate_b: per_expert(NFF, 4.0, 0.3),
            up_b: per_expert(NFF, -3.5, 0.25),
            // Past the int8 bound of the down projection, so that dropping it shows.
            down_b: per_expert(NE, 900.0, 40.0),
            residual: (0..MAX_ROWS * NE).map(|i| (i % 13) as f32 - 6.0).collect(),
        }
    }

    /// The reference output of `rows` rows with `f`'s fields, and each output's bound, the down
    /// projection reading activations quantized as `down_q8`, or f32 ones for `None`.
    fn reference(
        &self,
        rows: usize,
        f: Fields,
        down_q8: Option<Int8Variant>,
        m: Mistake,
    ) -> (Vec<f64>, Vec<f64>) {
        let eps = f64::from(f32::EPSILON);
        let gamma = |n: usize| n as f64 * eps;
        let (mut out, mut bound) = (vec![0f64; rows * NE], vec![0f64; rows * NE]);
        for r in 0..rows {
            let x: Vec<f64> = self.x[r * NE..(r + 1) * NE]
                .iter()
                .map(|&v| f64::from(v))
                .collect();
            let mut logits = Vec::new();
            let mut err = 0f64;
            for (e, row) in self.router.chunks(NE).enumerate() {
                let terms = row.iter().zip(&x).map(|(&w, &x)| f64::from(w) * x);
                let l: f64 = terms.clone().sum();
                let b = if f.router_b && m != Mistake::NoRouterBias {
                    f64::from(self.router_b[e])
                } else {
                    0.0
                };
                err = err.max(gamma(NE + 2) * (terms.map(f64::abs).sum::<f64>() + b.abs()));
                logits.push((l, l + b));
            }
            let mut idx: Vec<usize> = (0..N_EXPERT).collect();
            idx.sort_by(|&a, &b| logits[b].1.total_cmp(&logits[a].1));
            assert!(
                logits[idx[N_USED - 1]].1 - logits[idx[N_USED]].1 > 4.0 * err,
                "row {r}: the selection is within the router's rounding"
            );
            let weigh = |e: usize| {
                if m == Mistake::RouterBiasSelectsOnly {
                    logits[e].0
                } else {
                    logits[e].1
                }
            };
            let sum: f64 = idx[..N_USED].iter().map(|&e| weigh(e).exp()).sum();
            let w_rel = 2.0 * err + 64.0 * eps;
            for (slot, &e) in idx[..N_USED].iter().enumerate() {
                let weight = weigh(e).exp() / sum;
                let b = match m {
                    Mistake::FirstExpertBias => 0,
                    Mistake::SlotBias => slot,
                    Mistake::PairBias => (r * N_USED + slot) % N_EXPERT,
                    _ => e,
                };
                // Each activation, and how far the GPU's f32 one may be from it.
                let (act, act_err): (Vec<f64>, Vec<f64>) = (0..NFF)
                    .map(|j| {
                        let weights_of = if m == Mistake::OtherExpertWeights {
                            (e + 1) % N_EXPERT
                        } else {
                            e
                        };
                        let proj = |bank: &Bank| {
                            let at = (weights_of * NFF + j) * NE;
                            let v: f64 = (0..NE).map(|k| bank.w[at + k] * x[k]).sum();
                            let mag: f64 = (0..NE).map(|k| bank.mag[at + k] * x[k].abs()).sum();
                            (v, gamma(NE + 2) * mag)
                        };
                        let bias = |v: &[f32], on: bool, off: Mistake| {
                            if on && m != off {
                                f64::from(v[b * NFF + j])
                            } else {
                                0.0
                            }
                        };
                        let (mut gb, mut ub) = (
                            bias(&self.gate_b, f.gate_b, Mistake::NoGateBias),
                            bias(&self.up_b, f.up_b, Mistake::NoUpBias),
                        );
                        if m == Mistake::SwapGateUp {
                            std::mem::swap(&mut gb, &mut ub);
                        }
                        let ((mut g, ge), (mut u, ue)) = (proj(&self.gate), proj(&self.up));
                        if m == Mistake::ZeroGateWeights {
                            g = 0.0;
                        }
                        if m == Mistake::ZeroUpWeights {
                            u = 0.0;
                        }
                        let (g, u) = (g + gb, u + ub);
                        let (ge, ue) = (ge + eps * g.abs(), ue + eps * u.abs());
                        if f.act == Activation::Silu {
                            let s = g / (1.0 + (-g).exp());
                            let v = s * u;
                            (v, 1.1 * u.abs() * ge + s.abs() * ue + 64.0 * eps * v.abs())
                        } else {
                            let gc = if m == Mistake::NoGateClamp {
                                g
                            } else {
                                g.min(7.0)
                            };
                            let uc = if m == Mistake::NoUpClamp {
                                u
                            } else {
                                u.clamp(-7.0, 7.0)
                            };
                            let s = gc / (1.0 + (-1.702 * gc).exp());
                            let v = s * (uc + 1.0);
                            // `s` rises by at most 1.1 a unit, times `uc + 1 <= 8`.
                            (v, 9.0 * ge + 8.0 * ue + 64.0 * eps * v.abs())
                        }
                    })
                    .unzip();
                let seen = down_reads(&act, &act_err, down_q8);
                for o in 0..NE {
                    let at = (e * NE + o) * NFF;
                    let (mut y, mut slack, mut mag) = (0f64, 0f64, 0f64);
                    for (j, &(a, err)) in seen.iter().enumerate() {
                        y += self.down.w[at + j] * a;
                        let w = self.down.mag[at + j];
                        mag += w * a.abs();
                        slack += w * err;
                    }
                    let db = if f.down_b && m != Mistake::NoDownBias {
                        f64::from(self.down_b[b * NE + o])
                    } else {
                        0.0
                    };
                    let y = y + db;
                    out[r * NE + o] += weight * y;
                    bound[r * NE + o] +=
                        weight * (slack + gamma(NFF + 8) * (mag + db.abs()) + w_rel * y.abs());
                }
            }
            if f.residual {
                for o in 0..NE {
                    let at = r * NE + o;
                    out[at] += f64::from(self.residual[at]);
                    bound[at] += 2.0 * eps * out[at].abs();
                }
            }
        }
        (out, bound)
    }

    fn graph(&self, rows: usize, f: Fields) -> (Graph, Vec<Binding>, TensorId) {
        let mut g = Graph::new();
        let x = g.input(TensorDesc::new(vec![rows, NE], DType::F32));
        let router = g.weight(TensorDesc::new(vec![N_EXPERT, NE], DType::F32));
        let gu_rows = if f.fused { 2 * NFF } else { NFF };
        let gate = g.weight(TensorDesc::new(vec![N_EXPERT, gu_rows, NE], self.dt));
        let up = if f.fused {
            gate
        } else {
            g.weight(TensorDesc::new(vec![N_EXPERT, NFF, NE], self.dt))
        };
        let down = g.weight(TensorDesc::new(vec![N_EXPERT, NE, NFF], self.dt));
        let floats = |v: &[f32]| bytemuck::cast_slice::<f32, u8>(v).to_vec();
        let mut binds = vec![
            (x, floats(&self.x[..rows * NE]), BufferUsage::Activations),
            (router, floats(&self.router), BufferUsage::Weights),
            (down, self.down.bytes.clone(), BufferUsage::Weights),
        ];
        if f.fused {
            // Each expert's gate rows, then its up rows.
            let row_bytes = self.gate.bytes.len() / (N_EXPERT * NFF);
            let both: Vec<u8> = self
                .gate
                .bytes
                .chunks(NFF * row_bytes)
                .zip(self.up.bytes.chunks(NFF * row_bytes))
                .flat_map(|(g, u)| g.iter().chain(u).copied())
                .collect();
            binds.push((gate, both, BufferUsage::Weights));
        } else {
            binds.push((gate, self.gate.bytes.clone(), BufferUsage::Weights));
            binds.push((up, self.up.bytes.clone(), BufferUsage::Weights));
        }
        let mut bias = |g: &mut Graph, on: bool, v: &[f32]| {
            on.then(|| {
                let id = g.weight(TensorDesc::new(vec![v.len()], DType::F32));
                binds.push((id, floats(v), BufferUsage::Weights));
                id
            })
        };
        let router_b = bias(&mut g, f.router_b, &self.router_b);
        let gate_exps_b = bias(&mut g, f.gate_b, &self.gate_b);
        let up_exps_b = bias(&mut g, f.up_b, &self.up_b);
        let down_exps_b = bias(&mut g, f.down_b, &self.down_b);
        let mut dst = g.output(TensorDesc::new(vec![rows, NE], DType::F32));
        let moe_dst = if f.residual {
            g.internal(TensorDesc::new(vec![rows, NE], DType::F32))
        } else {
            dst
        };
        g.push(Op::MoeFfn {
            x,
            router_x: x,
            router,
            gate_exps: gate,
            up_exps: up,
            down_exps: down,
            in_scale: None,
            down_scale: None,
            fused_gate_up: f.fused,
            ungated: false,
            router_ne: 0,
            dst: moe_dst,
            ne: NE as u32,
            n_expert: N_EXPERT as u32,
            n_used: N_USED as u32,
            n_ff_exp: NFF as u32,
            scale: 1.0,
            act: f.act,
            gating: MoeGating::Softmax,
            norm_w: true,
            weight_before: false,
            ep_band: None,
            exp_probs_b: None,
            router_b,
            gate_exps_b,
            up_exps_b,
            down_exps_b,
            n_expert_groups: 0,
            n_expert_groups_used: 0,
            swiglu_clamp: None,
            expert_ids: None,
        });
        if f.residual {
            let res = g.input(TensorDesc::new(vec![rows, NE], DType::F32));
            binds.push((
                res,
                floats(&self.residual[..rows * NE]),
                BufferUsage::Activations,
            ));
            dst = g.output(TensorDesc::new(vec![rows, NE], DType::F32));
            g.push(Op::Add {
                a: moe_dst,
                b: res,
                dst,
                n: (rows * NE) as u32,
            });
        }
        (g, binds, dst)
    }
}

type Binding = (TensorId, Vec<u8>, BufferUsage);

/// What the down projection reads of the activations `act`, each within `err` of the GPU's f32
/// one: each value and how far the GPU's may be from it.
fn down_reads(act: &[f64], err: &[f64], down_q8: Option<Int8Variant>) -> Vec<(f64, f64)> {
    let Some(variant) = down_q8 else {
        return act.iter().zip(err).map(|(&a, &e)| (a, e)).collect();
    };
    let row: Vec<f32> = act.iter().map(|&a| a as f32).collect();
    let q = quantize(
        Int8Quant {
            block: Int8Block::B32,
            variant,
            scale: ScaleType::F16,
            rounding: QRound::TiesEven,
        },
        &row,
    )
    .expect("a kernel quantizer");
    let mut out = Vec::with_capacity(act.len());
    for (b, (acts, errs)) in act.chunks(BLOCK).zip(err.chunks(BLOCK)).enumerate() {
        let split = q.hres.get(b).copied().flatten();
        let d = f64::from(q.dact[b].abs());
        let top = acts.iter().fold(0f64, |m, a| m.max(a.abs()));
        let drift = errs.iter().fold(0f64, |m, &e| m.max(e)) / top.max(f64::MIN_POSITIVE);
        for (j, (&a, &e)) in acts.iter().zip(errs).enumerate() {
            let mut value = d * f64::from(q.codes[b * BLOCK + j]);
            if let Some((rem, lane)) = split
                && lane as usize == j
            {
                value += f64::from(rem);
            }
            // How far `a / d` is from a half-step, and how far the GPU's may be from it.
            let steps = a / d.max(f64::MIN_POSITIVE);
            let margin = ((steps - steps.floor()) - 0.5).abs();
            let moves = (e + drift * a.abs()) / d.max(f64::MIN_POSITIVE) + 1e-3;
            let flip = if margin < moves { d } else { 0.0 };
            out.push((value, flip + a.abs() / 1024.0));
        }
    }
    out
}

/// The largest `|got - want| / bound`, NaN if any output is.
fn worst(got: &[f64], want: &[f64], bound: &[f64]) -> f64 {
    got.iter()
        .zip(want)
        .zip(bound)
        .fold(0.0, |m, ((g, w), b)| nan_max64(m, (g - w).abs() / b))
}

/// The quantizer the down projection of a case reads, `None` for f32 activations: the batched
/// Q4_K GEMMs take the outlier one while `experts_hi` is on.
fn down_quantizer(
    dt: DType,
    rows: usize,
    int8: bool,
    batched: bool,
    experts_hi: bool,
) -> Option<Int8Variant> {
    if batched {
        let hi = experts_hi && dt == DType::Q4K;
        return Some(if hi {
            Int8Variant::Outlier
        } else {
            Int8Variant::Plain
        });
    }
    (int8 && rows > 1 && dt == DType::Q4K).then_some(Int8Variant::Plain)
}

/// The kernels a case must build, its down projection reading `down`.
#[cfg(not(target_os = "macos"))]
fn expected(f: Fields, batched: bool, down: Option<Int8Variant>) -> Vec<String> {
    let mut want = Vec::new();
    if f.router_b {
        want.push("moe_topk_router_bias".to_string());
    }
    // The activation quantizes its own output for the plain int8 down projection.
    let q8 = down == Some(Int8Variant::Plain);
    let fused = if f.fused { "_fused" } else { "" };
    let q8 = if q8 { "_q8" } else { "" };
    let act = match f.act {
        Activation::SwigluOai => "swiglu_oai_mul",
        _ => "silu_mul",
    };
    want.push(format!("{act}{fused}{q8}"));
    let res = if f.residual { "_res" } else { "" };
    if batched {
        if f.gate_b || f.up_b {
            want.push("moe_bucket_scatter_ids".to_string());
        }
        let bias = if f.down_b { "_bias" } else { "" };
        want.push(format!("moe_scatter_reduce{bias}{res}"));
    } else {
        let bias = if f.down_b { "_bias" } else { "" };
        want.push(format!("moe_accumulate{bias}{res}"));
    }
    want
}

#[cfg(not(target_os = "macos"))]
fn backend(int8: bool, experts_hi: bool) -> Option<VulkanBackend> {
    let mut cfg = infr_testkit::env_config();
    cfg.kernels.vulkan.tune.pin("moe.coopmat_experts", "false");
    cfg.kernels.vulkan.tune.pin("moe.coopmat_mxfp4", "false");
    cfg.kernels.vulkan.tune.pin(
        "quant_q8.experts_hi",
        if experts_hi { "true" } else { "false" },
    );
    if !int8 {
        cfg.kernels.vulkan.tune.pin("moe.int8_experts", "false");
    }
    infr_testkit::gpu_or_skip_noted(VulkanBackend::new_with(Arc::new(cfg)))
}

/// Run `f` in each of `runs`, hold each output to its bound and assert the kernels that ran.
#[cfg(not(target_os = "macos"))]
fn check(fx: &Fixture, f: Fields, runs: &[Run]) {
    for &run in runs {
        let Run {
            rows,
            int8,
            experts_hi,
        } = run;
        // A fresh backend: its built kernels are this case's.
        let Some(vk) = backend(int8, experts_hi) else {
            return;
        };
        let dot = vk.capabilities().i8_dot;
        let batched = rows > SMALL_M && int8 && dot;
        let down = down_quantizer(fx.dt, rows, int8 && dot, batched, experts_hi);
        let (g, binds, dst) = fx.graph(rows, f);
        let got: Vec<f64> = exec_bytes(&vk, &g, &binds, dst, rows * NE)
            .iter()
            .map(|&v| f64::from(v))
            .collect();
        let (want, bound) = fx.reference(rows, f, down, Mistake::None);
        let e = worst(&got, &want, &bound);
        println!("{:?} {run:?} {f:?}: worst error over bound {e:e}", fx.dt);
        assert!(e <= 1.0, "{:?} {run:?} {f:?}: {e}", fx.dt);
        let built = vk.built_kernel_names();
        for k in expected(f, batched, down) {
            assert!(
                built.contains(&k.as_str()),
                "{:?} {run:?} {f:?}: {k} did not run: {built:?}",
                fx.dt
            );
        }
        assert_eq!(
            batched,
            built.iter().any(|k| k.starts_with("native_gemm_mmq_")),
            "{run:?}: the other expert route ran: {built:?}"
        );
    }
}

/// In every run the GPU is held in, the inputs tell each way of getting a bias, the activation or
/// a clamp wrong from the right one, well past that run's bound; and the CPU's f32 reference is
/// inside the f32 bound.
#[test]
fn the_swiglu_oai_bounds_show_every_mistake() {
    let cpu = infr_cpu::CpuBackend::reference();
    let mut hidden = Vec::new();
    for dt in [DType::Q4K, DType::Mxfp4] {
        let fx = Fixture::new(dt);
        for run in runs(dt) {
            let batched = run.rows > SMALL_M && run.int8;
            let down = down_quantizer(dt, run.rows, run.int8, batched, run.experts_hi);
            let (want, bound) = fx.reference(run.rows, ALL, down, Mistake::None);
            let shown: Vec<(Mistake, f64)> = MISTAKES
                .iter()
                .map(|&m| {
                    let (wrong, _) = fx.reference(run.rows, ALL, down, m);
                    (m, worst(&wrong, &want, &bound))
                })
                .collect();
            println!("{dt:?} {run:?}: {shown:.2?}");
            for &(m, e) in &shown {
                // Written so that a NaN, which shows nothing, is listed too.
                if e.is_nan() || e < SHOWN {
                    hidden.push(format!("{dt:?} {run:?} {m:?}: {e:.3}"));
                }
            }
        }
        for rows in ROWS {
            for fused in [false, true] {
                let f = Fields { fused, ..ALL };
                let (g, binds, dst) = fx.graph(rows, f);
                let got: Vec<f64> = exec_bytes(&cpu, &g, &binds, dst, rows * NE)
                    .iter()
                    .map(|&v| f64::from(v))
                    .collect();
                let (want, bound) = fx.reference(rows, f, None, Mistake::None);
                let e = worst(&got, &want, &bound);
                println!("{dt:?} rows={rows} fused={fused} CPU reference: {e:e}");
                assert!(e <= 1.0, "{dt:?} rows={rows} fused={fused}: {e}");
            }
        }
    }
    assert!(hidden.is_empty(), "inside the bound: {hidden:#?}");
}

#[cfg(not(target_os = "macos"))]
#[test]
#[ignore = "requires a Vulkan GPU"]
fn swiglu_oai_q4k_experts_stay_within_the_bound() {
    let fx = Fixture::new(DType::Q4K);
    for fused in [false, true] {
        check(&fx, Fields { fused, ..ALL }, &runs(DType::Q4K));
    }
}

#[cfg(not(target_os = "macos"))]
#[test]
#[ignore = "requires a Vulkan GPU"]
fn swiglu_oai_mxfp4_experts_stay_within_the_bound() {
    let fx = Fixture::new(DType::Mxfp4);
    for fused in [false, true] {
        check(&fx, Fields { fused, ..ALL }, &runs(DType::Mxfp4));
    }
}

/// A decode row and a batch on the int8 tier.
fn one_row_and_a_batch() -> [Run; 2] {
    [ROWS[0], ROWS[ROWS.len() - 1]].map(|rows| Run {
        rows,
        int8: true,
        experts_hi: true,
    })
}

/// The residual `Add` folded into the expert sum, biased or not.
#[cfg(not(target_os = "macos"))]
#[test]
#[ignore = "requires a Vulkan GPU"]
fn swiglu_oai_experts_add_a_folded_residual() {
    let fx = Fixture::new(DType::Mxfp4);
    for down_b in [true, false] {
        let f = Fields {
            residual: true,
            down_b,
            ..ALL
        };
        check(&fx, f, &one_row_and_a_batch());
    }
}

/// Each bias alone and none at all, and the down and router biases beside SiLU.
#[cfg(not(target_os = "macos"))]
#[test]
#[ignore = "requires a Vulkan GPU"]
fn swiglu_oai_experts_with_some_biases_absent() {
    let fx = Fixture::new(DType::Mxfp4);
    let none = Fields {
        router_b: false,
        gate_b: false,
        up_b: false,
        down_b: false,
        ..ALL
    };
    let silu = Fields {
        act: Activation::Silu,
        gate_b: false,
        up_b: false,
        ..ALL
    };
    for f in [
        none,
        Fields {
            gate_b: true,
            ..none
        },
        Fields { up_b: true, ..none },
        silu,
    ] {
        check(&fx, f, &one_row_and_a_batch());
    }
}

/// `Op::MoeRoute` with a router bias selects what the CPU selects.
#[cfg(not(target_os = "macos"))]
#[test]
#[ignore = "requires a Vulkan GPU"]
fn a_router_bias_moves_the_route_op_as_on_the_cpu() {
    let fx = Fixture::new(DType::Mxfp4);
    let rows = 24;
    let route = |bias: bool| {
        let mut g = Graph::new();
        let x = g.input(TensorDesc::new(vec![rows, NE], DType::F32));
        let router = g.weight(TensorDesc::new(vec![N_EXPERT, NE], DType::F32));
        let router_b = bias.then(|| g.weight(TensorDesc::new(vec![N_EXPERT], DType::F32)));
        let dst_ids = g.output(TensorDesc::new(vec![rows, N_USED], DType::F32));
        g.push(Op::MoeRoute {
            router_x: x,
            router,
            exp_probs_b: None,
            router_b,
            dst_ids,
            dst_scores: None,
            ne: NE as u32,
            n_expert: N_EXPERT as u32,
            n_used: N_USED as u32,
            gating: MoeGating::Softmax,
            n_expert_groups: 0,
            n_expert_groups_used: 0,
        });
        let floats = |v: &[f32]| bytemuck::cast_slice::<f32, u8>(v).to_vec();
        let mut binds = vec![
            (x, floats(&fx.x), BufferUsage::Activations),
            (router, floats(&fx.router), BufferUsage::Weights),
        ];
        if let Some(id) = router_b {
            binds.push((id, floats(&fx.router_b), BufferUsage::Weights));
        }
        (g, binds, dst_ids)
    };
    let Some(vk) = backend(true, true) else {
        return;
    };
    let cpu = infr_cpu::CpuBackend::new();
    let run = |be: &dyn Backend, bias: bool| {
        let (g, binds, dst) = route(bias);
        bits(&exec_bytes(be, &g, &binds, dst, rows * N_USED))
    };
    let biased = run(&cpu, true);
    assert_ne!(biased, run(&cpu, false), "the bias moves no selection");
    assert_eq!(run(&vk, true), biased);
    assert!(
        vk.built_kernel_names().contains(&"moe_topk_router_bias"),
        "{:?}",
        vk.built_kernel_names()
    );
}
