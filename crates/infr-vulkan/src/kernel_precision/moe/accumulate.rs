//! The accumulate family: the sums over a token's experts and the weight scale.

use super::*;
use crate::recorder::DownBias;

/// Which accumulate kernel a case runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Acc {
    /// `moe_accumulate`, the weights read (or, `prescaled`, taken as 1).
    Accumulate { prescaled: bool },
    /// `moe_accumulate_res`, adding a residual (`dst_is_a` keeps the graph Add's operand order).
    AccumulateRes { prescaled: bool, dst_is_a: bool },
    /// `moe_accumulate_scaled`: each product also scaled by its expert's down scale.
    Scaled,
    /// `moe_accumulate_scaled_res`, adding a residual.
    ScaledRes { dst_is_a: bool },
    /// `moe_scatter_reduce`: the batched arm's sum over each token's slots, through `inv_pos`.
    Scatter { prescaled: bool },
    /// `moe_scatter_reduce_res`, adding a residual.
    ScatterRes { prescaled: bool, dst_is_a: bool },
    /// `moe_weight_scale`: one multiply per output.
    WeightScale,
    /// `moe_accumulate_bias*`, or with `scatter` `moe_scatter_reduce_bias*`: each expert's down
    /// output biased before it is weighted, `res` adding a residual.
    Biased { scatter: bool, res: bool },
}

impl Acc {
    fn has_residual(self) -> bool {
        matches!(
            self,
            Self::AccumulateRes { .. }
                | Self::ScaledRes { .. }
                | Self::ScatterRes { .. }
                | Self::Biased { res: true, .. }
        )
    }

    fn is_scatter(self) -> bool {
        matches!(
            self,
            Self::Scatter { .. } | Self::ScatterRes { .. } | Self::Biased { scatter: true, .. }
        )
    }
}

pub(super) const ACC_NE: usize = 2048;
pub(super) const ACC_USED: usize = 8;
pub(super) const ACC_ROWS: usize = 4;
const ACC_EXPERTS: usize = 16;

/// One accumulate run: the operands, the GPU's output, the reference, each output's `mag` and the
/// host evaluations in the candidate orders ([`ACC_FLOOR`] first). `drop_slot` zeroes the last
/// slot's weight in what the GPU reads (the planted fault), not in the reference.
pub(super) struct AccRun {
    pub(super) got: Vec<f32>,
    pub(super) want: Vec<Bounded>,
    pub(super) mag: Vec<f64>,
    pub(super) floors: Floors,
}

/// The accumulate kernels' floor: `measure_reduction_orders` finds RADV's output equal to the
/// fused model bit for bit on both devices.
const ACC_FLOOR: &str = FUSED;

pub(super) fn acc_run(be: &VulkanBackend, kind: Acc, drop_slot: bool) -> Result<AccRun, String> {
    let mut rng = Lcg::new(0xacc ^ kind_seed(kind));
    let (rows, k, ne) = (ACC_ROWS, ACC_USED, ACC_NE);
    let slots = rows * k;
    let down: Vec<f32> = (0..slots * ne).map(|_| rng.value(false, 4.0)).collect();
    let mut w: Vec<f32> = (0..slots).map(|_| uniform(&mut rng, 0.01, 0.5)).collect();
    let hidden: Vec<f32> = (0..rows * ne).map(|_| rng.value(false, 4.0)).collect();
    let ids: Vec<u32> = (0..slots)
        .map(|_| (rng.bits() % ACC_EXPERTS as u64) as u32)
        .collect();
    let dscale: Vec<f32> = (0..ACC_EXPERTS)
        .map(|_| uniform(&mut rng, 0.5, 2.0))
        .collect();
    let mut perm: Vec<u32> = (0..slots as u32).collect();
    for i in (1..slots).rev() {
        perm.swap(i, (rng.bits() % (i as u64 + 1)) as usize);
    }
    let down_b: Vec<f32> = (0..ACC_EXPERTS * ne)
        .map(|_| rng.value(false, 4.0))
        .collect();
    let w_ref = w.clone();
    if drop_slot {
        for r in 0..rows {
            w[r * k + k - 1] = 0.0;
        }
    }
    let (mut want, mut mag, mut host, mut fused) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let got = match kind {
        Acc::WeightScale => {
            let (n_rows, width) = (slots, ne / 4);
            let y = &down[..n_rows * width];
            let by = up_f32(be, y, BufferUsage::Activations);
            let bw = up_f32(be, &w, BufferUsage::Activations);
            record(be, |rec| {
                rec.moe_weight_scale(by.as_ref(), bw.as_ref(), n_rows, width);
                Ok(())
            })?;
            for (i, &v) in y.iter().enumerate() {
                let p = Bounded::exact(v).mul(Bounded::exact(w_ref[i / width]));
                want.push(p);
                mag.push(p.v.abs());
                host.push(v * w_ref[i / width]);
                fused.push(v * w_ref[i / width]);
            }
            down_f32(be, by.as_ref(), n_rows * width)
        }
        _ => {
            let bd = up_f32(be, &down, BufferUsage::Activations);
            let bw = up_f32(be, &w, BufferUsage::Activations);
            let out_rows = rows;
            let has_residual = kind.has_residual();
            // Non-residual kernels overwrite `dst`; residual kernels add the separate `br` input.
            // Give `bh` a different initial value in each case so neither path can pass by reading
            // the wrong operand.
            let initial: Vec<f32> = if has_residual {
                vec![0.0; rows * ne]
            } else {
                hidden.clone()
            };
            let bh = up_f32(be, &initial, BufferUsage::Activations);
            let br = has_residual.then(|| up_f32(be, &hidden, BufferUsage::Activations));
            let bi = up_u32(be, &ids);
            let bs = up_f32(be, &dscale, BufferUsage::Activations);
            let bp = up_u32(be, &perm);
            let bb = up_f32(be, &down_b, BufferUsage::Activations);
            record(be, |rec| {
                let r = br.as_deref();
                let bias = DownBias {
                    bias: bb.as_ref(),
                    ids: bi.as_ref(),
                };
                match kind {
                    Acc::Accumulate { prescaled } => rec.moe_accumulate(
                        bd.as_ref(),
                        bw.as_ref(),
                        bh.as_ref(),
                        ne,
                        k,
                        rows,
                        prescaled,
                    ),
                    Acc::AccumulateRes {
                        prescaled,
                        dst_is_a,
                    } => rec.moe_accumulate_res(
                        bd.as_ref(),
                        bw.as_ref(),
                        r.expect("residual buffer"),
                        bh.as_ref(),
                        ne,
                        k,
                        rows,
                        prescaled,
                        dst_is_a,
                    ),
                    Acc::Scaled => rec.moe_accumulate_scaled(
                        bd.as_ref(),
                        bw.as_ref(),
                        bi.as_ref(),
                        bs.as_ref(),
                        bh.as_ref(),
                        ne,
                        k,
                        rows,
                    ),
                    Acc::ScaledRes { dst_is_a } => rec.moe_accumulate_scaled_res(
                        bd.as_ref(),
                        bw.as_ref(),
                        bi.as_ref(),
                        bs.as_ref(),
                        r.expect("residual buffer"),
                        bh.as_ref(),
                        ne,
                        k,
                        rows,
                        dst_is_a,
                    ),
                    Acc::Scatter { prescaled } => rec.moe_scatter_reduce(
                        bd.as_ref(),
                        bw.as_ref(),
                        bp.as_ref(),
                        bh.as_ref(),
                        rows,
                        ne,
                        k,
                        prescaled,
                    ),
                    Acc::ScatterRes {
                        prescaled,
                        dst_is_a,
                    } => rec.moe_scatter_reduce_res(
                        bd.as_ref(),
                        bw.as_ref(),
                        bp.as_ref(),
                        r.expect("residual buffer"),
                        bh.as_ref(),
                        rows,
                        ne,
                        k,
                        prescaled,
                        dst_is_a,
                    ),
                    Acc::Biased { scatter: false, .. } => rec.moe_accumulate_bias(
                        bd.as_ref(),
                        bw.as_ref(),
                        bias,
                        r.map(|r| (r, true)),
                        bh.as_ref(),
                        ne,
                        k,
                        rows,
                    ),
                    Acc::Biased { scatter: true, .. } => rec.moe_scatter_reduce_bias(
                        bd.as_ref(),
                        bw.as_ref(),
                        bp.as_ref(),
                        bias,
                        r.map(|r| (r, true)),
                        bh.as_ref(),
                        rows,
                        ne,
                        k,
                    ),
                    Acc::WeightScale => unreachable!(),
                }
                Ok(())
            })?;
            for r in 0..out_rows {
                for i in 0..ne {
                    let (mut terms, mut acc32, mut accf) = (Vec::with_capacity(k), 0f32, 0f32);
                    for s in 0..k {
                        let (p, weight) = if kind.is_scatter() {
                            let p = perm[r * k + s] as usize;
                            (p, w_ref[p])
                        } else {
                            (r * k + s, w_ref[r * k + s])
                        };
                        let d = down[p * ne + i];
                        // The expert the biased kernels add the bias of: the slot's own, also
                        // where the output is read through `inv_pos`.
                        let b = down_b[ids[r * k + s] as usize * ne + i];
                        // The shader's `acc += a * d`: `a` the weight (1 where prescaled), or the
                        // weight times the expert's down scale, rounded first.
                        let (t, a) = match kind {
                            Acc::Accumulate { prescaled: true }
                            | Acc::AccumulateRes {
                                prescaled: true, ..
                            }
                            | Acc::Scatter { prescaled: true }
                            | Acc::ScatterRes {
                                prescaled: true, ..
                            } => (Bounded::exact(d), 1.0),
                            Acc::Scaled | Acc::ScaledRes { .. } => {
                                let ds = dscale[ids[p] as usize];
                                (
                                    Bounded::exact(weight)
                                        .mul(Bounded::exact(ds))
                                        .mul(Bounded::exact(d)),
                                    weight * ds,
                                )
                            }
                            Acc::Biased { .. } => (
                                Bounded::exact(weight)
                                    .mul(Bounded::exact(d).add(Bounded::exact(b))),
                                weight,
                            ),
                            _ => (Bounded::exact(weight).mul(Bounded::exact(d)), weight),
                        };
                        let d = if matches!(kind, Acc::Biased { .. }) {
                            d + b
                        } else {
                            d
                        };
                        terms.push(t);
                        acc32 += a * d;
                        accf = a.mul_add(d, accf);
                    }
                    let sum = Bounded::sum(terms.iter().copied());
                    let m: f64 = terms.iter().map(|t| t.v.abs()).sum();
                    if has_residual {
                        let h = hidden[r * ne + i];
                        want.push(Bounded::exact(h).add(sum));
                        mag.push(m + f64::from(h).abs());
                        host.push(h + acc32);
                        fused.push(h + accf);
                    } else {
                        want.push(sum);
                        mag.push(m);
                        host.push(acc32);
                        fused.push(accf);
                    }
                }
            }
            down_f32(be, bh.as_ref(), out_rows * ne)
        }
    };
    let mut floors = vec![(WRITTEN, host), (FUSED, fused)];
    floors.sort_by_key(|(name, _)| *name != ACC_FLOOR);
    Ok(AccRun {
        got,
        want,
        mag,
        floors,
    })
}

fn kind_seed(kind: Acc) -> u64 {
    match kind {
        Acc::Accumulate { prescaled } => 1 + u64::from(prescaled),
        Acc::AccumulateRes {
            prescaled,
            dst_is_a,
        } => 10 + 2 * u64::from(prescaled) + u64::from(dst_is_a),
        Acc::Scaled => 3,
        Acc::ScaledRes { dst_is_a } => 20 + u64::from(dst_is_a),
        Acc::Scatter { prescaled } => 4 + u64::from(prescaled),
        Acc::ScatterRes {
            prescaled,
            dst_is_a,
        } => 30 + 2 * u64::from(prescaled) + u64::from(dst_is_a),
        Acc::WeightScale => 6,
        Acc::Biased { scatter, res } => 40 + 2 * u64::from(scatter) + u64::from(res),
    }
}

fn acc_stem(kind: Acc) -> &'static str {
    match kind {
        Acc::Accumulate { .. } => "moe_accumulate",
        Acc::AccumulateRes { .. } => "moe_accumulate_res",
        Acc::Scaled => "moe_accumulate_scaled",
        Acc::ScaledRes { .. } => "moe_accumulate_scaled_res",
        Acc::Scatter { .. } => "moe_scatter_reduce",
        Acc::ScatterRes { .. } => "moe_scatter_reduce_res",
        Acc::WeightScale => "moe_weight_scale",
        Acc::Biased { scatter, res } => match (scatter, res) {
            (false, false) => "moe_accumulate_bias",
            (false, true) => "moe_accumulate_bias_res",
            (true, false) => "moe_scatter_reduce_bias",
            (true, true) => "moe_scatter_reduce_bias_res",
        },
    }
}

pub(super) const ACCS: [Acc; 20] = [
    Acc::Accumulate { prescaled: false },
    Acc::Accumulate { prescaled: true },
    Acc::AccumulateRes {
        prescaled: false,
        dst_is_a: true,
    },
    Acc::AccumulateRes {
        prescaled: false,
        dst_is_a: false,
    },
    Acc::AccumulateRes {
        prescaled: true,
        dst_is_a: true,
    },
    Acc::AccumulateRes {
        prescaled: true,
        dst_is_a: false,
    },
    Acc::Scaled,
    Acc::ScaledRes { dst_is_a: true },
    Acc::ScaledRes { dst_is_a: false },
    Acc::Scatter { prescaled: false },
    Acc::Scatter { prescaled: true },
    Acc::ScatterRes {
        prescaled: false,
        dst_is_a: true,
    },
    Acc::ScatterRes {
        prescaled: false,
        dst_is_a: false,
    },
    Acc::ScatterRes {
        prescaled: true,
        dst_is_a: true,
    },
    Acc::ScatterRes {
        prescaled: true,
        dst_is_a: false,
    },
    Acc::WeightScale,
    Acc::Biased {
        scatter: false,
        res: false,
    },
    Acc::Biased {
        scatter: false,
        res: true,
    },
    Acc::Biased {
        scatter: true,
        res: false,
    },
    Acc::Biased {
        scatter: true,
        res: true,
    },
];

pub(super) fn acc_case(kind: Acc) -> DirectCase {
    let stem = acc_stem(kind);
    DirectCase {
        family: "moe_accumulate",
        label: format!("{kind:?} ne={ACC_NE} n_used={ACC_USED}"),
        stems: vec![stem],
        judged: stem,
        tune: &[],
        prec: None,
        run: Box::new(move |be| {
            let r = acc_run(be, kind, false)?;
            // One multiply per output: no reduction, so the bound alone (the elementwise families'
            // rule).
            let rms = kind != Acc::WeightScale;
            let (note, fail) = if rms {
                conforming_floors(&r.floors, ACC_FLOOR, &|h| {
                    bounded_score(h, &r.want, &r.mag, &|_| 0.0, None).rms_ratio
                })
            } else {
                (String::new(), None)
            };
            Ok(Judged {
                score: Some(bounded_score(
                    &r.got,
                    &r.want,
                    &r.mag,
                    &|_| 0.0,
                    rms.then_some(&r.floors[0].1[..]),
                )),
                rms,
                fail,
                note,
                order: order_figures(&r.got, &r.floors),
            })
        }),
    }
}
