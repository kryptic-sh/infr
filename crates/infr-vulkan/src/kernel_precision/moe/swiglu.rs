//! The routed experts' `SwigluOai` family: `swiglu_oai_mul*`, the gate and up biases added from
//! each row's expert, split and fused. The reference evaluates the shader's formula over
//! [`Bounded`] steps; a quantizing build's codes and scales are also held to the quantizer's
//! emulation over the values the GPU wrote.

use super::*;
use crate::recorder::{ActBias, GateUp, Q8Out};
use infr_core::graph::{SWIGLU_OAI_ALPHA, SWIGLU_OAI_LIMIT};

const ROWS: usize = 12;
const NFF: usize = 256;
const EXPERTS: usize = 5;

/// `x / (1 + exp(-alpha x)) * (clamp(up) + 1)` over `x = min(gate, limit)`, the biases added
/// first.
fn activation(gate: f32, gate_b: f32, up: f32, up_b: f32) -> Bounded {
    let l = SWIGLU_OAI_LIMIT;
    let g = Bounded::exact(gate).add(Bounded::exact(gate_b)).min(l);
    let e = Bounded::exact(-SWIGLU_OAI_ALPHA).mul(g).exp();
    let a = g.div(Bounded::exact(1.0).add(e));
    let u = Bounded::exact(up)
        .add(Bounded::exact(up_b))
        .clamp(-l, l)
        .add(Bounded::exact(1.0));
    a.mul(u)
}

fn case(fused: bool, q8: bool) -> DirectCase {
    let stem = match (fused, q8) {
        (false, false) => "swiglu_oai_mul",
        (false, true) => "swiglu_oai_mul_q8",
        (true, false) => "swiglu_oai_mul_fused",
        (true, true) => "swiglu_oai_mul_fused_q8",
    };
    DirectCase {
        family: "moe_swiglu_oai",
        label: format!("{stem} rows={ROWS} nff={NFF}"),
        stems: vec![stem],
        judged: stem,
        tune: &[],
        prec: None,
        run: Box::new(move |be| {
            let mut rng = Lcg::new(0x5e16 ^ u64::from(fused) << 1 ^ u64::from(q8));
            let n = ROWS * NFF;
            // Past the clamp on both sides, for gate and up.
            let mut draw = |n: usize, m: f32| -> Vec<f32> {
                (0..n).map(|_| uniform(&mut rng, -m, m)).collect()
            };
            let (gate, up) = (draw(n, 10.0), draw(n, 10.0));
            let (gate_b, up_b) = (draw(EXPERTS * NFF, 3.0), draw(EXPERTS * NFF, 3.0));
            let ids: Vec<u32> = (0..ROWS).map(|r| ((r * 3 + 1) % EXPERTS) as u32).collect();
            let act = BufferUsage::Activations;
            let bg = up_f32(be, &gate, act);
            let bu = up_f32(be, &up, act);
            let gu: Vec<f32> = gate
                .chunks(NFF)
                .zip(up.chunks(NFF))
                .flat_map(|(g, u)| g.iter().chain(u).copied())
                .collect();
            let bgu = up_f32(be, &gu, act);
            let bgb = up_f32(be, &gate_b, act);
            let bub = up_f32(be, &up_b, act);
            let bi = up_u32(be, &ids);
            let by = zeros(be, n * 4);
            let q = quant_bufs(be, ROWS, NFF);
            record(be, |rec| {
                let gate_up = if fused {
                    GateUp::Fused(bgu.as_ref())
                } else {
                    GateUp::Split(bg.as_ref(), bu.as_ref())
                };
                let bias = ActBias {
                    gate: Some(bgb.as_ref()),
                    up: Some(bub.as_ref()),
                    row_expert: Some(bi.as_ref()),
                };
                let q8 = q8.then(|| Q8Out {
                    qa: q[0].as_ref(),
                    dact: q[1].as_ref(),
                    sact: q[2].as_ref(),
                });
                rec.swiglu_oai_mul(gate_up, bias, by.as_ref(), q8, ROWS, NFF)
                    .map_err(|e| e.to_string())
            })?;
            let got = down_f32(be, by.as_ref(), n);
            let want: Vec<Bounded> = (0..n)
                .map(|i| {
                    let at = ids[i / NFF] as usize * NFF + i % NFF;
                    activation(gate[i], gate_b[at], up[i], up_b[at])
                })
                .collect();
            let mag: Vec<f64> = want.iter().map(|b| b.v.abs()).collect();
            let mut judged = Judged {
                // `exp` in every output: held by the bound alone, as the elementwise families.
                score: Some(bounded_score(&got, &want, &mag, &|_| 0.0, None)),
                rms: false,
                fail: None,
                note: String::new(),
                order: Vec::new(),
            };
            if q8 {
                let rows: Vec<&[f32]> = got.chunks(NFF).collect();
                let codes = judge_quant(&rows, &stored(be, &q, ROWS, NFF, false), NFF, false);
                judged.fail = codes.verdict().err();
                judged.note = codes.note;
            }
            Ok(judged)
        }),
    }
}

pub(super) fn swiglu_cases() -> impl Iterator<Item = DirectCase> {
    [(false, false), (false, true), (true, false), (true, true)]
        .into_iter()
        .map(|(fused, q8)| case(fused, q8))
}
