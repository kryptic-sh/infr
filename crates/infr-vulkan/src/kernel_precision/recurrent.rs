//! The recurrent families of the per-kernel GPU harness: the causal depthwise
//! convolutions (Qwen3.5's `conv1d_silu` and LFM's gated `shortconv`, each one token at a time and
//! in the batched pass with its history shift) and the gated-DeltaNet recurrence (`deltanet`, one
//! thread per state column over the whole sequence). Each case drives the recorder directly
//! ([`super::direct`]).
//!
//! **The reference and the bound** are the shader's formula over the f32 operands in f64, each
//! step at the Vulkan spec's allowance ([`Bounded`], as the elementwise families): `+`, `-` and `*`
//! at half an ulp, `/` at 2.5, `exp` at `3 + 2·|x|`, `log` at 3 ulp (2^-21 absolute on `[0.5, 2]`),
//! `sqrt` as `1 / inversesqrt`, a sum at `2·γ(n)`. The bound carries through every step, so in the
//! recurrence it carries through every token: each state element's error enters the next token's
//! `kᵀS` and `qᵀS` sums at its full size, which makes the bound grow with the tokens (about twofold
//! a token on these inputs) where the real error does not. The worst-case bound is therefore loose
//! at depth, which is why the cases keep the sequence short and why the RMS is the sharper check
//! where it can be judged.
//!
//! **The convolution.** Output `t` of channel `ch` is the dot of the window `[state ‖ inputs]`
//! from `t` with the channel's `kconv` taps, added tap by tap from the oldest (the sequential and
//! the batched kernels write the same order), then SiLU (`conv1d_silu`) or a multiply by the gate
//! `C` (`shortconv`, whose input is `B·X`, rounded once). The history the kernels leave (the
//! sequential one shifts it each token, `conv1d_shift` rebuilds it after the batched pass) only
//! moves values, and is held to them bit for bit.
//!
//! **DeltaNet.** Per token and head: `q` and `k` L2-normalised (`x / sqrt(Σx² + eps)`, `q` also
//! times `1/√kd`), `β = sigmoid(b)`, `decay = exp(a · softplus(α + dt_bias))` with softplus as
//! `max(z, 0) + log(1 + exp(-|z|))`; then per column `S *= decay`, `kv = kᵀS`, `δ = (v − kv)·β`,
//! `S += k ⊗ δ`, `o = qᵀS`. Both the outputs and the final state are scored.
//!
//! **The RMS** is judged where no transcendental dominates: `shortconv` (a dot of four and a
//! multiply). `conv1d_silu` and `deltanet` pass every output through `exp` (SiLU; `β` and the
//! decay), and [`the_recurrent_rms_is_judged_only_where_a_conforming_exp_stays_under_it`] shows on
//! the host that an `exp` off by the spec's whole allowance moves their RMS past
//! `RMS_MULTIPLE` times the floor, so they are held by the bound alone (the elementwise families'
//! rule, with their measurement). The floor is a host f32 evaluation in the kernel's order, each
//! `acc += a · b` fused ([`RECURRENT_FUSED`]): the taps in order; for DeltaNet each lane's strided
//! squares, the 32 lanes by the shared-memory halving tree, and the state dots in order. Fusing is
//! RADV's choice, not the spec's, so `shortconv`'s cases also check that the written order keeps
//! its RMS within `RMS_MULTIPLE` times the floor's (`super::moe::conforming_floors`).
//!
//! **Planted faults**: the convolution's taps reversed and DeltaNet's decay dropped, each the
//! real kernel run on inputs altered as the fault would alter what it computes, scored against
//! the unaltered reference.
//!
//! **Not covered** (docs/backlog/per-kernel-moe-recurrent-cases.md): the chunked and
//! sequence-split DeltaNet kernels (`deltanet_chunked`, `_prep` on cooperative matrices, `_gates`,
//! `_gates_seq`, `_scan`, `_norm`, `_seq`) and their strided builds (`deltanet_strided`,
//! `deltanet_decode_strided`, `-DSTRIDED` multi-row variants).

use super::Lcg;
use super::direct::{
    DirectCase, Judged, down_f32, measure_direct_orders, record, run_direct_family, up_f32,
};
use super::elementwise::{Bounded, host_exp, silu, spec_exp_high, uniform};
use super::moe::{
    FUSED, Floors, WRITTEN, bounded_score, conforming_floors, differ, ln, order_figures, sigmoid,
    sqrt,
};
use crate::VulkanBackend;
use infr_core::backend::BufferUsage;
use infr_core::emulate::order::halving_tree;
use infr_testkit::bound::{self, Score};

/// The case ids of these families, as the table's rows name them.
pub(super) const CASE_IDS: [&str; 2] = ["conv", "deltanet"];

/// An `exp` for a host evaluation: the host's, or one biased by the spec's allowance.
type Exp = fn(f32) -> f32;

/// Whether the floors fuse each `acc += a · b` into an fma: `measure_reduction_orders` finds RADV's
/// `shortconv` output equal to the fused model bit for bit on both devices (the kernels that pass
/// through `exp` match neither model, the host's `exp` not being the driver's).
const RECURRENT_FUSED: bool = true;

// ─── the convolution ──────────────────────────────────────────────────────────────────────────

/// One convolution case: gated (`shortconv`) or SiLU, sequential or batched, `rows` tokens of
/// `cc` channels and `kconv` taps.
#[derive(Clone, Copy, Debug)]
struct Conv {
    short: bool,
    batch: bool,
    rows: usize,
    cc: usize,
    kconv: usize,
}

impl Conv {
    fn stems(&self) -> Vec<&'static str> {
        match (self.short, self.batch) {
            (false, false) => vec!["conv1d_silu"],
            (true, false) => vec!["shortconv"],
            (false, true) => vec!["conv1d_silu_par", "conv1d_shift"],
            (true, true) => vec!["shortconv_par", "shortconv_shift"],
        }
    }

    /// Whether the RMS is judged: the gated build has no `exp`.
    fn judges_rms(&self) -> bool {
        self.short
    }
}

/// A convolution's operands: the input rows (`[rows, cc]`, or `B | C | X` for the gated build),
/// the taps (`[cc, kconv]`) and the history (`[kconv − 1, cc]`).
struct ConvInputs {
    x: Vec<f32>,
    w: Vec<f32>,
    state: Vec<f32>,
}

fn conv_inputs(c: &Conv, seed: u64) -> ConvInputs {
    let mut rng = Lcg::new(seed);
    let width = if c.short { 3 * c.cc } else { c.cc };
    ConvInputs {
        // Inputs to 10 and taps to 1 keep every sum under 40, inside f32's `exp`: an overflow to
        // infinity in SiLU would be the f32 type's, not the kernel's rounding.
        x: (0..c.rows * width).map(|_| rng.value(false, 2.0)).collect(),
        w: (0..c.cc * c.kconv)
            .map(|_| rng.value(false, 2.0) * 0.1)
            .collect(),
        state: (0..(c.kconv - 1) * c.cc)
            .map(|_| rng.value(false, 2.0))
            .collect(),
    }
}

/// The reference of every output, its `mag`, the host evaluation with `exp32`, and the history
/// the kernels must leave.
fn conv_reference(
    c: &Conv,
    inp: &ConvInputs,
    exp32: Exp,
    fused: bool,
) -> (Vec<Bounded>, Vec<f64>, Vec<f32>, Vec<f32>) {
    let (cc, km1) = (c.cc, c.kconv - 1);
    // The conv input of token `t`: the raw row, or `B·X` rounded once.
    let cur = |t: usize, ch: usize| -> (Bounded, f32) {
        if c.short {
            let (b, x) = (inp.x[t * 3 * cc + ch], inp.x[t * 3 * cc + 2 * cc + ch]);
            (Bounded::exact(b).mul(Bounded::exact(x)), b * x)
        } else {
            let v = inp.x[t * cc + ch];
            (Bounded::exact(v), v)
        }
    };
    let (mut want, mut mag, mut host) = (Vec::new(), Vec::new(), Vec::new());
    for t in 0..c.rows {
        for ch in 0..cc {
            let (mut terms, mut acc) = (Vec::with_capacity(c.kconv), 0f32);
            for k in 0..c.kconv {
                let i = t + k;
                let (x, x32) = if i < km1 {
                    let v = inp.state[i * cc + ch];
                    (Bounded::exact(v), v)
                } else {
                    cur(i - km1, ch)
                };
                let w = inp.w[ch * c.kconv + k];
                terms.push(x.mul(Bounded::exact(w)));
                acc = if fused {
                    x32.mul_add(w, acc)
                } else {
                    acc + x32 * w
                };
            }
            let sum = Bounded::sum(terms.iter().copied());
            let m: f64 = terms.iter().map(|t| t.v.abs() + t.e).sum();
            if c.short {
                let g = inp.x[t * 3 * cc + cc + ch];
                want.push(Bounded::exact(g).mul(sum));
                mag.push(m * f64::from(g).abs());
                host.push(g * acc);
            } else {
                want.push(silu(sum));
                mag.push(m);
                host.push(acc / (1.0 + exp32(-acc)));
            }
        }
    }
    // The history: the last `kconv − 1` conv inputs of the window `[state ‖ inputs]`.
    let mut hist = Vec::with_capacity(km1 * cc);
    for k in 0..km1 {
        let i = c.rows + k;
        for ch in 0..cc {
            hist.push(if i < km1 {
                inp.state[i * cc + ch]
            } else {
                cur(i - km1, ch).1
            });
        }
    }
    (want, mag, host, hist)
}

/// Run the case's kernels on `inp`: the outputs and the history they leave.
fn run_conv(
    be: &VulkanBackend,
    c: &Conv,
    inp: &ConvInputs,
) -> Result<(Vec<f32>, Vec<f32>), String> {
    let bx = up_f32(be, &inp.x, BufferUsage::Activations);
    let bw = up_f32(be, &inp.w, BufferUsage::Weights);
    let bs = up_f32(be, &inp.state, BufferUsage::Activations);
    let out = up_f32(be, &vec![0.0; c.rows * c.cc], BufferUsage::Activations);
    record(be, |rec| {
        let (x, w, s, o) = (bx.as_ref(), bw.as_ref(), bs.as_ref(), out.as_ref());
        match (c.short, c.batch) {
            (false, false) => rec.conv1d_silu(x, w, s, o, c.rows, c.cc, c.kconv),
            (true, false) => rec.shortconv(x, w, s, o, c.rows, c.cc, c.kconv),
            (false, true) => rec.conv1d_silu_batch(x, w, s, o, c.rows, c.cc, c.kconv),
            (true, true) => rec.shortconv_batch(x, w, s, o, c.rows, c.cc, c.kconv),
        }
        Ok(())
    })?;
    Ok((
        down_f32(be, out.as_ref(), c.rows * c.cc),
        down_f32(be, bs.as_ref(), (c.kconv - 1) * c.cc),
    ))
}

/// A conv run's judgement: the outputs to the bound (and the floor), the history bit for bit.
fn judge_conv(c: &Conv, inp: &ConvInputs, got: &[f32], hist: &[f32]) -> Judged {
    let (want, mag, host, want_hist) = conv_reference(c, inp, host_exp, RECURRENT_FUSED);
    let floors: Floors = [(WRITTEN, false), (FUSED, true)]
        .into_iter()
        .map(|(name, f)| (name, conv_reference(c, inp, host_exp, f).2))
        .collect();
    let rms = c.judges_rms();
    let moved = differ(hist, &want_hist).0;
    let adopted = if RECURRENT_FUSED { FUSED } else { WRITTEN };
    let (others, order_fail) = if rms {
        conforming_floors(&floors, adopted, &|h| {
            bounded_score(h, &want, &mag, &|_| 0.0, None).rms_ratio
        })
    } else {
        (String::new(), None)
    };
    let moved_fail = (moved > 0).then(|| {
        format!(
            "{moved} of {} history values are not the inputs they move",
            hist.len()
        )
    });
    Judged {
        score: Some(bounded_score(
            got,
            &want,
            &mag,
            &|_| 0.0,
            rms.then_some(&host[..]),
        )),
        rms,
        fail: moved_fail.or(order_fail),
        note: if others.is_empty() {
            format!("history ({} values) bit for bit", hist.len())
        } else {
            format!("history ({} values) bit for bit; {others}", hist.len())
        },
        order: order_figures(got, &floors),
    }
}

const CONVS: [Conv; 6] = [
    Conv {
        short: false,
        batch: false,
        rows: 1,
        cc: 1000,
        kconv: 4,
    },
    Conv {
        short: false,
        batch: false,
        rows: 5,
        cc: 1000,
        kconv: 4,
    },
    Conv {
        short: false,
        batch: true,
        rows: 16,
        cc: 1000,
        kconv: 4,
    },
    Conv {
        short: true,
        batch: false,
        rows: 1,
        cc: 1000,
        kconv: 3,
    },
    Conv {
        short: true,
        batch: false,
        rows: 5,
        cc: 1000,
        kconv: 3,
    },
    Conv {
        short: true,
        batch: true,
        rows: 16,
        cc: 1000,
        kconv: 3,
    },
];

fn conv_case(c: Conv) -> DirectCase {
    let stems = c.stems();
    DirectCase {
        family: "conv",
        label: format!("rows={} cc={} kconv={}", c.rows, c.cc, c.kconv),
        judged: stems[0],
        stems,
        tune: &[],
        prec: None,
        run: Box::new(move |be| {
            let inp = conv_inputs(&c, (c.rows * 31 + c.kconv) as u64 ^ u64::from(c.short));
            let (got, hist) = run_conv(be, &c, &inp)?;
            Ok(judge_conv(&c, &inp, &got, &hist))
        }),
    }
}

// ─── DeltaNet ─────────────────────────────────────────────────────────────────────────────────

/// One DeltaNet case: `rows` tokens, `nv` value heads over `nk` key heads, head dims `kd`, `vd`.
#[derive(Clone, Copy, Debug)]
struct Delta {
    rows: usize,
    nv: usize,
    nk: usize,
    kd: usize,
    vd: usize,
}

const DELTA_EPS: f32 = 1e-6;

/// The lanes `deltanet.comp` reduces the norms over (`local_size_x`).
const DELTA_LANES: usize = 32;

struct DeltaInputs {
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    blog: Vec<f32>,
    alpha: Vec<f32>,
    acoef: Vec<f32>,
    dtbias: Vec<f32>,
    state: Vec<f32>,
}

fn delta_inputs(c: &Delta, seed: u64) -> DeltaInputs {
    let mut rng = Lcg::new(seed);
    let mut spread = |n: usize, decades: f32, scale: f32| -> Vec<f32> {
        (0..n).map(|_| rng.value(false, decades) * scale).collect()
    };
    let (q, k) = (
        spread(c.rows * c.nk * c.kd, 2.0, 1.0),
        spread(c.rows * c.nk * c.kd, 2.0, 1.0),
    );
    let v = spread(c.rows * c.nv * c.vd, 2.0, 1.0);
    let state = spread(c.nv * c.kd * c.vd, 2.0, 0.1);
    let mut rng = Lcg::new(seed ^ 0xde17a);
    let mut uni = |n: usize, lo: f32, hi: f32| -> Vec<f32> {
        (0..n).map(|_| uniform(&mut rng, lo, hi)).collect()
    };
    DeltaInputs {
        q,
        k,
        v,
        blog: uni(c.rows * c.nv, -3.0, 3.0),
        alpha: uni(c.rows * c.nv, -2.0, 2.0),
        acoef: uni(c.nv, -2.0, -0.1),
        dtbias: uni(c.nv, -1.0, 1.0),
        state,
    }
}

/// The reference of the outputs then the final state, their `mag`, and the host evaluation in the
/// kernel's order with `exp32`.
fn delta_reference(
    c: &Delta,
    inp: &DeltaInputs,
    exp32: Exp,
    fused: bool,
) -> (Vec<Bounded>, Vec<f64>, Vec<f32>) {
    // `a + b · c` as the kernel writes it, or contracted to `fma(b, c, a)`.
    let madd = |a: f32, b: f32, c: f32| if fused { b.mul_add(c, a) } else { a + b * c };
    let (kd, vd) = (c.kd, c.vd);
    let qscale = 1.0 / (kd as f32).sqrt();
    let mut s: Vec<Bounded> = inp.state.iter().map(|&v| Bounded::exact(v)).collect();
    let mut s32 = inp.state.clone();
    let n_out = c.rows * c.nv * vd;
    let (mut want, mut mag, mut host) = (
        vec![Bounded::exact(0.0); n_out],
        vec![0.0; n_out],
        vec![0.0f32; n_out],
    );
    let norm = |x: &[f32], extra: f32| -> (Vec<Bounded>, Vec<f32>) {
        let sq = Bounded::sum(x.iter().map(|&v| Bounded::exact(v).mul(Bounded::exact(v))));
        let n = sqrt(sq.add(Bounded::exact(DELTA_EPS)));
        let lanes: Vec<f32> = (0..DELTA_LANES)
            .map(|t| {
                x.iter()
                    .skip(t)
                    .step_by(DELTA_LANES)
                    .fold(0f32, |a, &v| madd(a, v, v))
            })
            .collect();
        let n32 = (halving_tree(lanes) + DELTA_EPS).sqrt();
        let b = x
            .iter()
            .map(|&v| {
                let d = Bounded::exact(v).div(n);
                if extra == 1.0 {
                    d
                } else {
                    d.mul(Bounded::exact(extra))
                }
            })
            .collect();
        let f = x
            .iter()
            .map(|&v| {
                if extra == 1.0 {
                    v / n32
                } else {
                    v / n32 * extra
                }
            })
            .collect();
        (b, f)
    };
    for t in 0..c.rows {
        for h in 0..c.nv {
            let kh = h % c.nk;
            let qa = &inp.q[(t * c.nk + kh) * kd..][..kd];
            let ka = &inp.k[(t * c.nk + kh) * kd..][..kd];
            let (qn, qn32) = norm(qa, qscale);
            let (kn, kn32) = norm(ka, 1.0);
            let g = t * c.nv + h;
            let beta = sigmoid(Bounded::exact(inp.blog[g]));
            let beta32 = 1.0 / (1.0 + exp32(-inp.blog[g]));
            let z = Bounded::exact(inp.alpha[g]).add(Bounded::exact(inp.dtbias[h]));
            let pos = Bounded {
                v: z.v.max(0.0),
                e: z.e,
            };
            let neg_abs = Bounded {
                v: -z.v.abs(),
                e: z.e,
            };
            let sp = pos.add(ln(Bounded::exact(1.0).add(neg_abs.exp())));
            let decay = Bounded::exact(inp.acoef[h]).mul(sp).exp();
            let z32 = inp.alpha[g] + inp.dtbias[h];
            let sp32 = z32.max(0.0) + (1.0 + exp32(-z32.abs())).ln();
            let decay32 = exp32(inp.acoef[h] * sp32);
            let base = h * kd * vd;
            for d in 0..vd {
                let at = |kk: usize| base + kk * vd + d;
                let (mut kv_terms, mut kv32) = (Vec::with_capacity(kd), 0f32);
                for kk in 0..kd {
                    let sv = s[at(kk)].mul(decay);
                    s[at(kk)] = sv;
                    kv_terms.push(kn[kk].mul(sv));
                    let sv32 = s32[at(kk)] * decay32;
                    s32[at(kk)] = sv32;
                    kv32 = madd(kv32, kn32[kk], sv32);
                }
                let kv = Bounded::sum(kv_terms.iter().copied());
                let o_at = (t * c.nv + h) * vd + d;
                let v = inp.v[o_at];
                let delta = Bounded::exact(v).sub(kv).mul(beta);
                let delta32 = (v - kv32) * beta32;
                let (mut o_terms, mut o32) = (Vec::with_capacity(kd), 0f32);
                for kk in 0..kd {
                    let sv = s[at(kk)].add(kn[kk].mul(delta));
                    s[at(kk)] = sv;
                    o_terms.push(qn[kk].mul(sv));
                    let sv32 = madd(s32[at(kk)], kn32[kk], delta32);
                    s32[at(kk)] = sv32;
                    o32 = madd(o32, qn32[kk], sv32);
                }
                want[o_at] = Bounded::sum(o_terms.iter().copied());
                mag[o_at] = o_terms.iter().map(|t| t.v.abs() + t.e).sum();
                host[o_at] = o32;
            }
        }
    }
    let state_mag: Vec<f64> = s.iter().map(|b| b.v.abs() + b.e).collect();
    want.extend(s);
    mag.extend(state_mag);
    host.extend(s32);
    (want, mag, host)
}

/// Run `deltanet` on `inp`: the outputs then the final state.
fn run_delta(be: &VulkanBackend, c: &Delta, inp: &DeltaInputs) -> Result<Vec<f32>, String> {
    let up = |v: &[f32]| up_f32(be, v, BufferUsage::Activations);
    let bufs = [
        up(&inp.q),
        up(&inp.k),
        up(&inp.v),
        up(&inp.blog),
        up(&inp.alpha),
        up(&inp.acoef),
        up(&inp.dtbias),
        up(&inp.state),
        up(&vec![0.0; c.rows * c.nv * c.vd]),
    ];
    record(be, |rec| {
        let b: Vec<&dyn infr_core::backend::Buffer> = bufs.iter().map(|b| b.as_ref()).collect();
        rec.deltanet(
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7], b[8], c.rows, c.nv, c.nk, c.kd, c.vd,
            DELTA_EPS, false,
        );
        Ok(())
    })?;
    let mut out = down_f32(be, bufs[8].as_ref(), c.rows * c.nv * c.vd);
    out.extend(down_f32(be, bufs[7].as_ref(), c.nv * c.kd * c.vd));
    Ok(out)
}

const DELTAS: [Delta; 3] = [
    // Qwen3.5's decode: one token, 128-wide heads, GQA 2.
    Delta {
        rows: 1,
        nv: 4,
        nk: 2,
        kd: 128,
        vd: 128,
    },
    Delta {
        rows: 4,
        nv: 4,
        nk: 2,
        kd: 128,
        vd: 128,
    },
    // A value head width the 32-column blocks do not divide, and narrower key heads.
    Delta {
        rows: 3,
        nv: 2,
        nk: 2,
        kd: 64,
        vd: 100,
    },
];

fn delta_score(c: &Delta, inp: &DeltaInputs, got: &[f32]) -> Score {
    let (want, mag, _) = delta_reference(c, inp, host_exp, RECURRENT_FUSED);
    bounded_score(got, &want, &mag, &|_| 0.0, None)
}

fn delta_case(c: Delta) -> DirectCase {
    DirectCase {
        family: "deltanet",
        label: format!(
            "rows={} nv={} nk={} kd={} vd={}",
            c.rows, c.nv, c.nk, c.kd, c.vd
        ),
        stems: vec!["deltanet"],
        judged: "deltanet",
        tune: &[],
        prec: None,
        run: Box::new(move |be| {
            let inp = delta_inputs(&c, (c.rows * 131 + c.vd) as u64);
            let got = run_delta(be, &c, &inp)?;
            let floors: Floors = [(WRITTEN, false), (FUSED, true)]
                .into_iter()
                .map(|(name, f)| (name, delta_reference(&c, &inp, host_exp, f).2))
                .collect();
            Ok(Judged {
                score: Some(delta_score(&c, &inp, &got)),
                rms: false,
                fail: None,
                note: format!(
                    "{} outputs then {} state values",
                    c.rows * c.nv * c.vd,
                    c.nv * c.kd * c.vd
                ),
                order: order_figures(&got, &floors),
            })
        }),
    }
}

// ─── the families ─────────────────────────────────────────────────────────────────────────────

fn cases() -> Vec<DirectCase> {
    let mut out: Vec<DirectCase> = CONVS.into_iter().map(conv_case).collect();
    out.extend(DELTAS.into_iter().map(delta_case));
    out
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn conv_matches_its_emulation() {
    run_direct_family("conv", cases());
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn deltanet_matches_its_emulation() {
    run_direct_family("deltanet", cases());
}

/// MEASUREMENT: the convolutions and DeltaNet against their floors' order models, bit for bit
/// (the transcendentals are the host's, so a difference there may be the driver's `exp`).
/// Called by `measure_reduction_orders`.
pub(super) fn measure_recurrent_orders() {
    measure_direct_orders("recurrent", cases());
}

// ─── planted faults ───────────────────────────────────────────────────────────────────────────

/// The convolution's taps reversed: the kernels run on reversed taps, scored against the taps as
/// given.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn a_planted_reversed_conv_taps_exceed_the_bound() {
    let Some(be) = super::elementwise::backend(&[]) else {
        infr_testkit::note_skip(&"the planted reversed taps: no Vulkan device");
        return;
    };
    for c in [CONVS[1], CONVS[5]] {
        let inp = conv_inputs(&c, 0x7a95);
        let mut rev = ConvInputs {
            x: inp.x.clone(),
            w: inp.w.clone(),
            state: inp.state.clone(),
        };
        for taps in rev.w.chunks_mut(c.kconv) {
            taps.reverse();
        }
        let (got, hist) = run_conv(&be, &c, &rev).unwrap();
        let j = judge_conv(&c, &inp, &got, &hist);
        let err = j
            .verdict()
            .expect_err("reversed taps must exceed the bound");
        say!("planted reversed taps ({:?}), caught: {err}", c.stems());
        judge_conv(&c, &rev, &got, &hist)
            .verdict()
            .expect("the same output is right for the taps it ran");
    }
}

/// DeltaNet's decay dropped: the kernel runs with the decay coefficients zero (a decay of 1),
/// scored against the reference with them.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn a_planted_dropped_deltanet_decay_exceeds_the_bound() {
    let Some(be) = super::elementwise::backend(&[]) else {
        infr_testkit::note_skip(&"the planted dropped decay: no Vulkan device");
        return;
    };
    let c = DELTAS[1];
    let inp = delta_inputs(&c, 0xdeca);
    let mut no_decay = delta_inputs(&c, 0xdeca);
    no_decay.acoef.fill(0.0);
    let got = run_delta(&be, &c, &no_decay).unwrap();
    let s = delta_score(&c, &inp, &got);
    let err =
        super::elementwise::verdict(&s, false).expect_err("a dropped decay must exceed the bound");
    say!("planted dropped decay, caught by the bound: {err}");
    let ok = delta_score(&c, &no_decay, &got);
    super::elementwise::verdict(&ok, false).expect("the same output is right for what it ran");
}

// ─── checks that need no GPU ──────────────────────────────────────────────────────────────────

/// Which recurrent cases may judge their RMS: each case evaluated on the host with the host's
/// `exp` and with one off by the spec's whole allowance (the elementwise families' measurement),
/// against the reference. A case judges its RMS exactly where the biased evaluation stays within
/// `RMS_MULTIPLE` times the floor: there a conforming driver cannot fail it by its `exp` alone.
#[test]
fn the_recurrent_rms_is_judged_only_where_a_conforming_exp_stays_under_it() {
    let rms_of = |host: &[f32], want: &[Bounded], mag: &[f64]| {
        bounded_score(host, want, mag, &|_| 0.0, None).rms_ratio
    };
    for c in CONVS {
        let inp = conv_inputs(&c, 1);
        let (want, mag, floor, _) = conv_reference(&c, &inp, host_exp, RECURRENT_FUSED);
        let (_, _, biased, _) = conv_reference(&c, &inp, spec_exp_high, RECURRENT_FUSED);
        let (f, b) = (rms_of(&floor, &want, &mag), rms_of(&biased, &want, &mag));
        say!("conv {c:?}: floor {f:.3}, spec-biased exp {b:.3}");
        assert_eq!(
            c.judges_rms(),
            b <= bound::RMS_MULTIPLE * f,
            "{c:?}: {f} {b}"
        );
    }
    for c in DELTAS {
        let inp = delta_inputs(&c, 1);
        let (want, mag, floor) = delta_reference(&c, &inp, host_exp, RECURRENT_FUSED);
        let (_, _, biased) = delta_reference(&c, &inp, spec_exp_high, RECURRENT_FUSED);
        let (f, b) = (rms_of(&floor, &want, &mag), rms_of(&biased, &want, &mag));
        say!("deltanet {c:?}: floor {f:.3}, spec-biased exp {b:.3}");
        assert!(
            b > bound::RMS_MULTIPLE * f,
            "{c:?} could judge its RMS: {f} {b}"
        );
    }
}

/// The host evaluations sit inside their bounds (a derivation too tight fails here, not on a
/// device), and the convolution's history is the window's last inputs.
#[test]
fn the_recurrent_host_evaluations_sit_inside_their_bounds() {
    for c in CONVS {
        let inp = conv_inputs(&c, 2);
        let (want, mag, host, hist) = conv_reference(&c, &inp, host_exp, RECURRENT_FUSED);
        bounded_score(&host, &want, &mag, &|_| 0.0, Some(&host));
        assert_eq!(hist.len(), (c.kconv - 1) * c.cc);
    }
    for c in DELTAS {
        let inp = delta_inputs(&c, 2);
        let (want, mag, host) = delta_reference(&c, &inp, host_exp, RECURRENT_FUSED);
        let s = bounded_score(&host, &want, &mag, &|_| 0.0, Some(&host));
        say!(
            "deltanet {c:?}: host worst {:.4} of its bound",
            s.worst_ratio
        );
    }
}
