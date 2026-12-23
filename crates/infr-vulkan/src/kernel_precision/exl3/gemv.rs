//! The trellis GEMV and its reduce: the candidate orders, the cases and how each is judged.

use super::*;

/// The order the GEMV's floor takes, measured on RADV (RX 7900 XTX and the Raphael iGPU): the
/// shader's `fma` kept fused and its lanes added as written. The other candidates are in
/// [`MMV_ORDERS`].
const MMV_FLOOR: &str = FUSED;

/// How a column's four lane sums are added at the end.
#[derive(Clone, Copy)]
enum LaneSum {
    /// `((l0 + l1) + l2) + l3`, as the shader writes it.
    Chain,
    /// `(l0 + l1) + (l2 + l3)`.
    Paired,
    /// `((l3 + l2) + l1) + l0`.
    Reversed,
}

/// One candidate order of the GEMV: its name, whether each accumulator (`acc0`, columns 0 to 7
/// of a strip; `acc1`, columns 8 to 15) keeps its `fma` fused, and the lane sum.
pub(super) struct MmvOrder {
    name: &'static str,
    fused: [bool; 2],
    lanes: LaneSum,
}

/// The candidates each GEMV case evaluates, [`MMV_FLOOR`] first: GLSL lets a driver round a
/// non-`precise` `fma`'s product apart, per instruction, so each accumulator fused or not; and the
/// lane sum reassociated two ways.
pub(super) const MMV_ORDERS: [MmvOrder; 6] = [
    MmvOrder {
        name: MMV_FLOOR,
        fused: [true, true],
        lanes: LaneSum::Chain,
    },
    MmvOrder {
        name: WRITTEN,
        fused: [false, false],
        lanes: LaneSum::Chain,
    },
    MmvOrder {
        name: "acc0 fused, acc1 written",
        fused: [true, false],
        lanes: LaneSum::Chain,
    },
    MmvOrder {
        name: "acc0 written, acc1 fused",
        fused: [false, true],
        lanes: LaneSum::Chain,
    },
    MmvOrder {
        name: "fma-contracted, lanes paired",
        fused: [true, true],
        lanes: LaneSum::Paired,
    },
    MmvOrder {
        name: "fma-contracted, lanes reversed",
        fused: [true, true],
        lanes: LaneSum::Reversed,
    },
];

/// How `exl3_reduce_had` may add a column's planes: in order as written (`0 + p0 + p1 + …`), and
/// two reassociations, which differ from it only past two planes.
#[derive(Clone, Copy)]
pub(super) enum PlaneSum {
    InOrder,
    Reversed,
    Paired,
}

/// The plane sums' names, [`PlaneSum::InOrder`] (the floor) first.
pub(super) const PLANE_SUMS: [(&str, PlaneSum); 3] = [
    (WRITTEN, PlaneSum::InOrder),
    ("planes reversed", PlaneSum::Reversed),
    ("planes paired", PlaneSum::Paired),
];

impl PlaneSum {
    fn add(self, p: &[f32]) -> f32 {
        match self {
            PlaneSum::InOrder => p.iter().fold(0f32, |acc, &v| acc + v),
            PlaneSum::Reversed => p.iter().rev().fold(0f32, |acc, &v| acc + v),
            PlaneSum::Paired => {
                let mut v = p.to_vec();
                while v.len() > 1 {
                    v = v.chunks(2).map(|c| c.iter().sum()).collect();
                }
                v[0]
            }
        }
    }
}

/// One trellis GEMV case: the geometry, the build, and the activation at [`OUTLIER_COLUMN`].
/// `rotated` runs `exl3_mmv_rotated` (`exl3_mmv_had_w*` and `exl3_reduce_had`) on un-rotated
/// activations; otherwise `exl3_mmv_w*`, with `splitk_reduce` where `splits > 1`, on activations
/// already rotated.
#[derive(Clone, Copy)]
pub(super) struct Mmv {
    pub(super) in_f: usize,
    pub(super) out_f: usize,
    pub(super) bits: usize,
    pub(super) splits: usize,
    pub(super) warps: usize,
    pub(super) rotated: bool,
    pub(super) magnitude: f32,
}

/// The operands of one [`Mmv`] run.
pub(super) struct MmvInputs {
    pub(super) trellis: Vec<u8>,
    pub(super) x: Vec<f32>,
    pub(super) suh: Vec<f32>,
    pub(super) svh: Vec<f32>,
}

impl Mmv {
    pub(super) fn label(self) -> String {
        format!(
            "{}bits={} in={} out={} splits={} x[{OUTLIER_COLUMN}]={}",
            if self.rotated { "rotated " } else { "" },
            self.bits,
            self.in_f,
            self.out_f,
            self.splits,
            self.magnitude
        )
    }

    pub(super) fn gemv_stem(self) -> &'static str {
        match (self.rotated, self.warps) {
            (false, 1) => "exl3_mmv_w1",
            (false, 2) => "exl3_mmv_w2",
            (false, _) => "exl3_mmv_w4",
            (true, 1) => "exl3_mmv_had_w1",
            (true, 2) => "exl3_mmv_had_w2",
            (true, _) => "exl3_mmv_had_w4",
        }
    }

    fn stems(self) -> Vec<&'static str> {
        match (self.rotated, self.splits) {
            (true, _) => vec![self.gemv_stem(), "exl3_reduce_had"],
            (false, 1) => vec![self.gemv_stem()],
            (false, _) => vec![self.gemv_stem(), "splitk_reduce"],
        }
    }

    pub(super) fn inputs(self) -> MmvInputs {
        let seed = (self.in_f * 31 + self.bits * 7 + self.splits) as u64 + u64::from(self.rotated);
        let mut rng = Lcg::new(seed);
        let x = if self.rotated {
            let mut x: Vec<f32> = (0..self.in_f).map(|_| rng.value(false, 3.0)).collect();
            x[OUTLIER_COLUMN] = self.magnitude;
            x
        } else {
            rotated(1, self.in_f, seed, self.magnitude)
        };
        let suh = (0..self.in_f).map(|_| rng.value(false, 1.0)).collect();
        // The `1 / 128` both unnormalized rotations owe is folded into `svh`, as the loader does.
        let svh = (0..self.out_f)
            .map(|_| rng.value(false, 1.0) / BLOCK as f32)
            .collect();
        MmvInputs {
            trellis: trellis(self.in_f, self.out_f, self.bits, seed),
            x,
            suh,
            svh,
        }
    }

    /// The input tiles split `s` of `splits` reads, as `exl3_mmv.comp` cuts them.
    fn split_tiles(self, s: usize) -> std::ops::Range<usize> {
        let tk = self.in_f / infr_gguf::exl3::TILE;
        let per = tk.div_ceil(self.splits);
        let kt0 = (s * per).min(tk);
        kt0..(kt0 + per).min(tk)
    }

    /// The activation the GEMV multiplies: `x` itself, or `x` through the forward rotation
    /// (`suh` applied, then the butterflies of each 128-block).
    pub(super) fn x_hat(self, inp: &MmvInputs) -> Want {
        if self.rotated {
            rotate(scaled(&inp.x, |i| inp.suh[i]), BLOCK)
        } else {
            as_is(&inp.x)
        }
    }

    /// The GEMV's planes (`splits` of `out_f`) against `w_hat` (`[in][out]`) and the activation
    /// `xh`: each output's bound, its magnitude, and the host's evaluation in each candidate
    /// order of [`MMV_ORDERS`]. Per output column, four lanes each take rows `2t`, `2t + 1`,
    /// `2t + 8`, `2t + 9` of every 16-row tile in the split's range, tile by tile, into one
    /// accumulator; the column is then `((l0 + l1) + l2) + l3`.
    pub(super) fn planes(self, w_hat: &[f32], xh: &Want) -> (Vec<Bounded>, Vec<f64>, Floors) {
        let tile = infr_gguf::exl3::TILE;
        let (n, out_f) = (self.splits * self.out_f, self.out_f);
        let (mut want, mut mag) = (Vec::with_capacity(n), Vec::with_capacity(n));
        let mut floors: Floors = MMV_ORDERS.iter().map(|o| (o.name, Vec::new())).collect();
        for s in 0..self.splits {
            let tiles = self.split_tiles(s);
            for col in 0..out_f {
                let rows = |t: usize| {
                    tiles
                        .clone()
                        .flat_map(move |kt| [0, 1, 8, 9].map(|d| kt * tile + 2 * t + d))
                };
                let terms = (0..4).flat_map(rows).map(|r| {
                    let w = f64::from(w_hat[r * out_f + col]);
                    let b = xh.bounded[r];
                    Bounded {
                        v: w * b.v,
                        e: w.abs() * b.e,
                    }
                });
                want.push(Bounded::sum(terms.clone()));
                mag.push(terms.map(|t| t.v.abs()).sum());
                for (o, (_, host)) in MMV_ORDERS.iter().zip(&mut floors) {
                    let fused = o.fused[(col % tile) / 8];
                    let lane = |t| {
                        rows(t).fold(0f32, |acc, r| {
                            let (w, x) = (w_hat[r * out_f + col], xh.host[r]);
                            if fused {
                                w.mul_add(x, acc)
                            } else {
                                acc + w * x
                            }
                        })
                    };
                    let l = [lane(0), lane(1), lane(2), lane(3)];
                    host.push(match o.lanes {
                        LaneSum::Chain => ((l[0] + l[1]) + l[2]) + l[3],
                        LaneSum::Paired => (l[0] + l[1]) + (l[2] + l[3]),
                        LaneSum::Reversed => ((l[3] + l[2]) + l[1]) + l[0],
                    });
                }
            }
        }
        (want, mag, floors)
    }

    fn run(self, be: &crate::VulkanBackend, inp: &MmvInputs) -> Result<MmvOut, String> {
        let (in_f, out_f, bits, splits) = (self.in_f, self.out_f, self.bits, self.splits);
        let t = up(be, &inp.trellis, BufferUsage::Activations);
        let x = up_f32(be, &inp.x, BufferUsage::Activations);
        let suh = up_f32(be, &inp.suh, BufferUsage::Activations);
        let svh = up_f32(be, &inp.svh, BufferUsage::Activations);
        let partials = zeros(be, splits * out_f * 4);
        let y = zeros(be, out_f * 4);
        record(be, |rec| {
            let (t, x, p, y) = (t.as_ref(), x.as_ref(), partials.as_ref(), y.as_ref());
            if self.rotated {
                rec.exl3_mmv_rotated_warps(
                    t,
                    x,
                    suh.as_ref(),
                    p,
                    svh.as_ref(),
                    y,
                    in_f,
                    out_f,
                    bits,
                    splits,
                    self.warps,
                )
            } else {
                rec.exl3_mmv_warps(t, x, p, y, in_f, out_f, bits, splits, self.warps)
            }
            .map_err(|e| e.to_string())
        })?;
        // The unrotated build writes `y` itself at one split; every other run leaves the planes
        // in `partials`.
        let planes = if !self.rotated && splits == 1 {
            down_f32(be, y.as_ref(), out_f)
        } else {
            down_f32(be, partials.as_ref(), splits * out_f)
        };
        Ok(MmvOut {
            planes,
            dst: down_f32(be, y.as_ref(), out_f),
        })
    }

    /// The GEMV's planes against the bound, the floor in [`MMV_FLOOR`] and the conforming check.
    pub(super) fn judge_planes(self, inp: &MmvInputs, got: &[f32]) -> Judged {
        let w_hat = w_hat_f32(&inp.trellis, self.in_f, self.out_f, self.bits);
        let (want, mag, floors) = self.planes(&w_hat, &self.x_hat(inp));
        let (others, fail) = conforming_floors(&floors, MMV_FLOOR, &|h| {
            bounded_score(h, &want, &mag, &|_| 0.0, None).rms_ratio
        });
        Judged {
            score: Some(bounded_score(
                got,
                &want,
                &mag,
                &|_| 0.0,
                Some(
                    &floors
                        .iter()
                        .find(|(name, _)| *name == MMV_FLOOR)
                        .expect("the floor is a candidate")
                        .1,
                ),
            )),
            rms: true,
            fail,
            note: others,
            order: order_figures(got, &floors),
        }
    }

    /// `exl3_reduce_had`'s output against the planes the GPU wrote: their sum (the host's in
    /// `sum`'s order, or the one plane as read), the butterflies of each 128-block, then `svh`.
    pub(super) fn reduce_want(self, planes: &[f32], svh: &[f32], sum: PlaneSum) -> Want {
        let out_f = self.out_f;
        let plane = |c: usize| (0..self.splits).map(move |s| planes[s * out_f + c]);
        let sums = Want {
            bounded: (0..out_f)
                .map(|c| match self.splits {
                    1 => Bounded::exact(planes[c]),
                    _ => Bounded::sum(plane(c).map(Bounded::exact)),
                })
                .collect(),
            mag: (0..out_f)
                .map(|c| plane(c).map(|p| f64::from(p).abs()).sum())
                .collect(),
            host: (0..out_f)
                .map(|c| match self.splits {
                    1 => planes[c],
                    _ => sum.add(&plane(c).collect::<Vec<_>>()),
                })
                .collect(),
        };
        let mut w = rotate(sums, BLOCK);
        for (c, ((b, f), m)) in w
            .bounded
            .iter_mut()
            .zip(&mut w.host)
            .zip(&mut w.mag)
            .enumerate()
        {
            *b = b.mul(Bounded::exact(svh[c]));
            *f *= svh[c];
            *m *= f64::from(svh[c]).abs();
        }
        w
    }

    /// `exl3_reduce_had`'s output against the planes the GPU wrote. At one or two planes its
    /// order is the only conforming one (`0 + p0 + p1` cannot be reassociated); past two the
    /// reassociated plane sums of [`PLANE_SUMS`] are checked to stay within the RMS multiple of
    /// the in-order floor.
    fn judge_reduce(self, got: &[f32], planes: &[f32], svh: &[f32]) -> Judged {
        let want = self.reduce_want(planes, svh, PlaneSum::InOrder);
        if self.splits <= 2 {
            return judge_one_order(got, &want);
        }
        let floors: Floors = PLANE_SUMS
            .iter()
            .map(|&(name, sum)| (name, self.reduce_want(planes, svh, sum).host))
            .collect();
        let (others, fail) = conforming_floors(&floors, WRITTEN, &|h| {
            bounded_score(h, &want.bounded, &want.mag, &|_| 0.0, None).rms_ratio
        });
        Judged {
            score: Some(bounded_score(
                got,
                &want.bounded,
                &want.mag,
                &|_| 0.0,
                Some(&want.host),
            )),
            rms: true,
            fail,
            note: others,
            order: order_figures(got, &floors),
        }
    }
}

/// What one [`Mmv`] run wrote: the GEMV's planes and the projection's output.
struct MmvOut {
    planes: Vec<f32>,
    dst: Vec<f32>,
}

/// `W_hat` (`[in][out]`) as the f32 values the GEMV multiplies.
pub(super) fn w_hat_f32(t: &[u8], in_f: usize, out_f: usize, bits: usize) -> Vec<f32> {
    infr_gguf::exl3::dequant_exl3_rotated(t, in_f, out_f, bits)
        .expect("a whole trellis")
        .iter()
        .map(|h| h.to_f32())
        .collect()
}

/// The output width of every GEMV case: two rotation blocks, sixteen strips.
pub(super) const MMV_OUT: usize = 256;

/// Every build both ways, at one split and at a split count whose ranges cut the rotation
/// blocks; a long input over many splits with the outlier; and the widest trellis.
pub(super) fn mmvs() -> Vec<Mmv> {
    let mut out = Vec::new();
    for rotated in [false, true] {
        let c = |in_f, bits, splits, warps, magnitude| Mmv {
            in_f,
            out_f: MMV_OUT,
            bits,
            splits,
            warps,
            rotated,
            magnitude,
        };
        for warps in [1, 2, 4] {
            out.push(c(512, 4, 1, warps, ORDINARY_MAX));
            out.push(c(1024, 2, 5, warps, ORDINARY_MAX));
        }
        out.push(c(512, 8, 2, 2, ORDINARY_MAX));
        out.push(c(super::LONG_K, 3, 8, 4, OUTLIER));
    }
    out
}

pub(super) fn mmv_case(c: Mmv) -> DirectCase {
    DirectCase {
        family: "exl3_mmv",
        label: c.label(),
        stems: c.stems(),
        judged: c.gemv_stem(),
        tune: &[],
        prec: Some(F32_LINEAR),
        run: Box::new(move |be| {
            let inp = c.inputs();
            let out = c.run(be, &inp)?;
            Ok(c.judge_planes(&inp, &out.planes))
        }),
    }
}

pub(super) fn reduce_case(c: Mmv) -> DirectCase {
    DirectCase {
        family: "exl3_reduce_had",
        label: c.label(),
        stems: c.stems(),
        judged: "exl3_reduce_had",
        tune: &[],
        prec: None,
        run: Box::new(move |be| {
            let inp = c.inputs();
            let out = c.run(be, &inp)?;
            Ok(c.judge_reduce(&out.dst, &out.planes, &inp.svh))
        }),
    }
}
