//! The norm family.

use super::*;

// ─── norms ────────────────────────────────────────────────────────────────────────────────────

/// Which norm kernel a case runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum NormKind {
    /// `Op::RmsNorm` over several rows: `rmsnorm`.
    Rms,
    /// `Op::RmsNorm` over one row, the decode shape: `rmsnorm_wide` (`rmsnorm.wide` pinned on).
    RmsWide,
    /// `Op::RmsNormAdd`: `rmsnorm_add`.
    RmsAdd,
    /// `Op::QkNorm { weight: None }`: `rmsnorm_nw`.
    RmsNoWeight,
    /// `Op::GatedRmsNorm`: `rmsnorm_gate`.
    RmsGate,
    /// `Op::QkNorm` over an f16 tensor: `rmsnorm_f16`.
    RmsF16,
    /// `Op::LayerNorm`: `layernorm`.
    Layer,
}

impl NormKind {
    pub(super) fn stems(self) -> &'static [&'static str] {
        match self {
            Self::Rms => &["rmsnorm"],
            Self::RmsWide => &["rmsnorm_wide"],
            Self::RmsAdd => &["rmsnorm_add"],
            Self::RmsNoWeight => &["rmsnorm_nw"],
            Self::RmsGate => &["rmsnorm_gate"],
            Self::RmsF16 => &["rmsnorm_f16"],
            Self::Layer => &["layernorm"],
        }
    }

    /// Whether the case's RMS is judged against its floor: not for the f16 store (held by the
    /// bound alone, as every narrow store in the harness), and not for the gated norm, whose
    /// output error is its gate's `exp`, not the reduction's
    /// (`the_rms_is_judged_only_where_a_conforming_exp_stays_under_it`).
    pub(super) fn judges_rms(self) -> bool {
        !matches!(self, Self::RmsF16 | Self::RmsGate)
    }
}

/// The epsilon every norm case runs at: deepseek32's and Qwen's.
pub(super) const NORM_EPS: f32 = 1e-6;

/// The heads a per-head norm case's rows are cut into.
const NORM_HEADS: usize = 32;

/// `rmsnorm.wide` pinned on, so a one-row norm takes the 1024-wide build.
const NORM_WIDE: &[(&str, &str)] = &[("rmsnorm.wide", "true")];

/// One norm case.
#[derive(Clone, Copy, Debug)]
pub(super) struct NormCase {
    pub(super) kind: NormKind,
    pub(super) rows: usize,
    pub(super) dim: usize,
}

/// A norm case's operands: the rows, the weight and bias, the gate and the tensor an add lands
/// in.
pub(super) struct NormInputs {
    pub(super) x: Vec<f32>,
    pub(super) w: Vec<f32>,
    pub(super) b: Vec<f32>,
    pub(super) z: Vec<f32>,
    pub(super) d0: Vec<f32>,
}

/// Seeded operands. Row 0 has a mean near 20 and a spread of about ±2, so a norm that forgot to
/// centre (or centred an RMS norm) is far off; row 1 is near `NORM_EPS` in its mean square (an
/// RMS norm's tiny row of values near 1e-3, a layernorm's `0.5 ± 1/1024`, whose variance is near
/// 9.5e-7), so an epsilon outside the root or of the wrong size moves it by tens of percent. The
/// others span four decades with random signs. Every value of an f16 case is an f16.
pub(super) fn norm_inputs(c: &NormCase, seed: u64) -> NormInputs {
    let mut rng = Lcg::new(seed ^ (c.rows * 7919 + c.dim) as u64);
    let mut x = spread(&mut rng, c.rows * c.dim, 4.0);
    for (i, v) in x[..c.dim].iter_mut().enumerate() {
        *v = 20.0 + ((i * 7) % 13) as f32 * 0.3 - 1.8;
    }
    if c.rows > 1 {
        for (i, v) in x[c.dim..2 * c.dim].iter_mut().enumerate() {
            *v = if c.kind == NormKind::Layer {
                0.5 + if i % 2 == 0 { 1.0 } else { -1.0 } / 1024.0
            } else {
                uniform(&mut rng, 0.5e-3, 1.5e-3) * if i % 3 == 0 { -1.0 } else { 1.0 }
            };
        }
    }
    if c.kind == NormKind::RmsF16 {
        x.iter_mut().for_each(|v| *v = f16::from_f32(*v).to_f32());
    }
    NormInputs {
        w: spread(&mut rng, c.dim, 1.0),
        b: spread(&mut rng, c.dim, 2.0)
            .into_iter()
            .map(|v| v * 0.1)
            .collect(),
        z: (0..c.rows * c.dim)
            .map(|_| uniform(&mut rng, -8.0, 8.0))
            .collect(),
        d0: spread(&mut rng, c.rows * c.dim, 4.0),
        x,
    }
}

/// Run a norm case at `eps`.
pub(super) fn run_norm(be: &VulkanBackend, c: &NormCase, inp: &NormInputs, eps: f32) -> Vec<f32> {
    let (rows, dim) = (c.rows, c.dim);
    let n = rows * dim;
    let heads = |rows: usize| (rows / NORM_HEADS) as u32;
    let mut g = Graph::new();
    match c.kind {
        NormKind::Rms | NormKind::Layer => {
            let x = f32_input(&mut g, n);
            let w = f32_weight(&mut g, dim);
            let dst = f32_output(&mut g, n);
            let (rows, dim32) = (rows as u32, dim as u32);
            let mut bound = vec![(x, bytes(&inp.x)), (w, bytes(&inp.w))];
            if c.kind == NormKind::Layer {
                let b = f32_weight(&mut g, dim);
                g.push(Op::LayerNorm {
                    x,
                    weight: w,
                    bias: b,
                    dst,
                    rows,
                    dim: dim32,
                    eps,
                });
                bound.push((b, bytes(&inp.b)));
            } else {
                g.push(Op::RmsNorm {
                    x,
                    weight: w,
                    dst,
                    rows,
                    dim: dim32,
                    eps,
                });
            }
            run(be, &g, &bound, dst, n)
        }
        // One row a run: the wide build takes only the decode shape.
        NormKind::RmsWide => (0..rows)
            .flat_map(|r| {
                let mut g = Graph::new();
                let x = f32_input(&mut g, dim);
                let w = f32_weight(&mut g, dim);
                let dst = f32_output(&mut g, dim);
                g.push(Op::RmsNorm {
                    x,
                    weight: w,
                    dst,
                    rows: 1,
                    dim: dim as u32,
                    eps,
                });
                let row = &inp.x[r * dim..(r + 1) * dim];
                run(be, &g, &[(x, bytes(row)), (w, bytes(&inp.w))], dst, dim)
            })
            .collect(),
        // `dst += norm(x)`: the tensor it adds into is loaded from `d0` and read back after.
        NormKind::RmsAdd => {
            let x = f32_input(&mut g, n);
            let d0 = f32_input(&mut g, n);
            let w = f32_weight(&mut g, dim);
            let acc = g.internal(TensorDesc::new(vec![n], DType::F32));
            let out = f32_output(&mut g, n);
            let copy = |src, dst| Op::Copy {
                src,
                src_off: 0,
                dst,
                dst_off: 0,
                n: n as u32,
            };
            g.push(copy(d0, acc));
            g.push(Op::RmsNormAdd {
                x,
                weight: w,
                dst: acc,
                rows: rows as u32,
                dim: dim as u32,
                eps,
                scale: 1.0,
            });
            g.push(copy(acc, out));
            let bound = [(x, bytes(&inp.x)), (d0, bytes(&inp.d0)), (w, bytes(&inp.w))];
            run(be, &g, &bound, out, n)
        }
        NormKind::RmsNoWeight => {
            let x = f32_input(&mut g, n);
            let dst = f32_output(&mut g, n);
            g.push(Op::QkNorm {
                x,
                weight: None,
                dst,
                rows: heads(rows),
                n_head: NORM_HEADS as u32,
                head_dim: dim as u32,
                eps,
                x_stride: 0,
            });
            run(be, &g, &[(x, bytes(&inp.x))], dst, n)
        }
        NormKind::RmsGate => {
            let x = f32_input(&mut g, n);
            let z = f32_input(&mut g, n);
            let w = f32_weight(&mut g, dim);
            let dst = f32_output(&mut g, n);
            g.push(Op::GatedRmsNorm {
                x,
                weight: w,
                gate: z,
                dst,
                rows: heads(rows),
                n_head: NORM_HEADS as u32,
                head_dim: dim as u32,
                eps,
            });
            let bound = [(x, bytes(&inp.x)), (z, bytes(&inp.z)), (w, bytes(&inp.w))];
            run(be, &g, &bound, dst, n)
        }
        NormKind::RmsF16 => {
            let x = g.input(TensorDesc::new(vec![n], DType::F16));
            let w = f32_weight(&mut g, dim);
            let dst = g.output(TensorDesc::new(vec![n], DType::F16));
            g.push(Op::QkNorm {
                x,
                weight: Some(w),
                dst,
                rows: heads(rows),
                n_head: NORM_HEADS as u32,
                head_dim: dim as u32,
                eps,
                x_stride: 0,
            });
            let bound = [(x, infr_testkit::f16_bytes(&inp.x)), (w, bytes(&inp.w))];
            run_f16(be, &g, &bound, dst, n)
        }
    }
}

/// An RMS norm's scale over `row`: `inversesqrt(Σx² / dim + eps)`.
fn rms_scale(row: &[f32], eps: f32) -> Bounded {
    let ss = Bounded::sum(
        row.iter()
            .map(|&x| Bounded::exact(x).mul(Bounded::exact(x))),
    );
    ss.div(Bounded::exact(row.len() as f32))
        .add(Bounded::exact(eps))
        .rsqrt()
}

/// The order a `dot(v, v)` adds its four squares in: GLSL leaves it to the driver.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum DotOrder {
    /// `((v₀² + v₁²) + v₂²) + v₃²`.
    InOrder,
    /// `((v₃² + v₂²) + v₁²) + v₀²`, the last component's square first.
    Reversed,
    /// `(v₀² + v₁²) + (v₂² + v₃²)`.
    Pairwise,
    /// `(v₀² + v₂²) + (v₁² + v₃²)`.
    CrossPairs,
}

/// How a norm's threads add their squares into their partial sums (`ss`), one enumerated form. The
/// squares' contractions into `ss` ([`Self::Fused`], and the [`Self::DotFromSs`] chains) are
/// enumerated but ruled out by `precise`, which `glslc` carries from each norm's mean back to them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Squares {
    /// `ss + v·v`, the product rounded: as `rmsnorm.comp` and `layernorm.comp` write it.
    Written,
    /// `fma(v, v, ss)`, the product contracted into the add.
    Fused,
    /// `rmsnorm_wide`'s `ss + dot(v, v)` over a `vec4`, its squares added in `order`, each
    /// rounded, or (`fused`) each after the first of a chain contracted into its add:
    /// `fma(v_b, v_b, v_a²)`.
    Dot { order: DotOrder, fused: bool },
    /// `ss + dot(v, v)` reassociated so the chain starts from `ss`: each square of `order` (in
    /// order or reversed) added to it in turn, rounded or (`fused`) contracted.
    DotFromSs { order: DotOrder, fused: bool },
}

impl Squares {
    /// The elements one thread step takes.
    fn width(self) -> usize {
        match self {
            Self::Dot { .. } | Self::DotFromSs { .. } => 4,
            _ => 1,
        }
    }

    /// `ss` plus the squares of `v` (one element, or one `vec4`), as this form adds them.
    pub(super) fn add(self, ss: f32, v: &[f32]) -> f32 {
        match self {
            Self::Written => ss + v[0] * v[0],
            Self::Fused => v[0].mul_add(v[0], ss),
            Self::Dot { order, fused } => ss + dot4(v, order, fused),
            Self::DotFromSs { order, fused } => {
                let idx: [usize; 4] = match order {
                    DotOrder::InOrder => [0, 1, 2, 3],
                    DotOrder::Reversed => [3, 2, 1, 0],
                    other => panic!("a chain from ss takes its squares in a line, not {other:?}"),
                };
                idx.iter().fold(ss, |a, &i| {
                    if fused {
                        v[i].mul_add(v[i], a)
                    } else {
                        a + v[i] * v[i]
                    }
                })
            }
        }
    }
}

/// `dot(v, v)` over four components in `order`, each square rounded and added, or (`fused`) each
/// pair's or chain's later squares contracted into their adds.
fn dot4(v: &[f32], order: DotOrder, fused: bool) -> f32 {
    let chain = |idx: [usize; 4]| {
        let first = v[idx[0]] * v[idx[0]];
        idx[1..].iter().fold(first, |a, &i| {
            if fused {
                v[i].mul_add(v[i], a)
            } else {
                a + v[i] * v[i]
            }
        })
    };
    let pair = |a: usize, b: usize| {
        let first = v[a] * v[a];
        if fused {
            v[b].mul_add(v[b], first)
        } else {
            first + v[b] * v[b]
        }
    };
    match order {
        DotOrder::InOrder => chain([0, 1, 2, 3]),
        DotOrder::Reversed => chain([3, 2, 1, 0]),
        DotOrder::Pairwise => pair(0, 1) + pair(2, 3),
        DotOrder::CrossPairs => pair(0, 2) + pair(1, 3),
    }
}

/// One enumerated f32 evaluation of a norm ([`Squares`] says which `precise` rules out): how its
/// threads add their squares, and whether its output's final add (`rmsnorm_add`'s
/// `dst + x·scale·w`, `layernorm`'s `… · w + b`) is contracted into an fma. The adopted form of
/// each kind leads [`norm_forms`]' list.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct NormForm {
    pub(super) squares: Squares,
    pub(super) out_fused: bool,
}

const fn norm_form(squares: Squares, out_fused: bool) -> NormForm {
    NormForm { squares, out_fused }
}

/// The forms of a norm whose output takes no add: its squares written or fused.
const PLAIN_NORM_FORMS: [(&str, NormForm); 2] = [
    (WRITTEN, norm_form(Squares::Written, false)),
    (FUSED, norm_form(Squares::Fused, false)),
];

/// The forms of a norm whose output ends in an add: either of its multiply-adds contracted.
const ADDING_NORM_FORMS: [(&str, NormForm); 4] = [
    (WRITTEN, norm_form(Squares::Written, false)),
    ("squares fused", norm_form(Squares::Fused, false)),
    ("output fused", norm_form(Squares::Written, true)),
    ("both fused", norm_form(Squares::Fused, true)),
];

const fn dot_form(order: DotOrder, fused: bool) -> NormForm {
    norm_form(Squares::Dot { order, fused }, false)
}

const fn dot_from_ss(order: DotOrder, fused: bool) -> NormForm {
    norm_form(Squares::DotFromSs { order, fused }, false)
}

/// `rmsnorm_wide`'s forms: every [`DotOrder`] of its `dot(v, v)`, each rounded or fused, and the
/// in-order and reversed chains started from `ss`. The adopted one, `reversed`, is first: RADV
/// matched it before the mean was `precise` and has not been measured since; the Intel Xe1 and
/// the MX550 add in order (`measure_reduction_orders`).
const WIDE_NORM_FORMS: [(&str, NormForm); 12] = [
    ("reversed", dot_form(DotOrder::Reversed, false)),
    ("in order", dot_form(DotOrder::InOrder, false)),
    ("pairwise", dot_form(DotOrder::Pairwise, false)),
    ("cross pairs", dot_form(DotOrder::CrossPairs, false)),
    ("reversed, fused", dot_form(DotOrder::Reversed, true)),
    ("in order, fused", dot_form(DotOrder::InOrder, true)),
    ("pairwise, fused", dot_form(DotOrder::Pairwise, true)),
    ("cross pairs, fused", dot_form(DotOrder::CrossPairs, true)),
    ("reversed from ss", dot_from_ss(DotOrder::Reversed, false)),
    ("in order from ss", dot_from_ss(DotOrder::InOrder, false)),
    (
        "reversed from ss, fused",
        dot_from_ss(DotOrder::Reversed, true),
    ),
    (
        "in order from ss, fused",
        dot_from_ss(DotOrder::InOrder, true),
    ),
];

/// The enumerated forms of `kind`'s f32 evaluation, by name, the adopted one (the floor) first.
/// The lanes' and subgroups' order is not varied: the floor keeps RADV's ([`workgroup_sum`]).
pub(super) fn norm_forms(kind: NormKind) -> &'static [(&'static str, NormForm)] {
    match kind {
        NormKind::RmsWide => &WIDE_NORM_FORMS,
        NormKind::RmsAdd | NormKind::Layer => &ADDING_NORM_FORMS,
        NormKind::Rms | NormKind::RmsNoWeight | NormKind::RmsGate | NormKind::RmsF16 => {
            &PLAIN_NORM_FORMS
        }
    }
}

/// The sum of squares of one row as a workgroup of `threads` threads adds them in `squares`'
/// form: [`workgroup_sum`]'s shape, each thread's steps through `Squares::add`.
pub(super) fn square_sum(row: &[f32], threads: usize, squares: Squares) -> f32 {
    let mut acc = vec![0f32; threads];
    for (i, v) in row.chunks(squares.width()).enumerate() {
        acc[i % threads] = squares.add(acc[i % threads], v);
    }
    lanes_then_subgroups(acc)
}

/// SiLU as the shaders write it: `g / (1 + exp(-g))`.
pub fn silu(g: Bounded) -> Bounded {
    g.div(Bounded::exact(1.0).add(g.neg().exp()))
}

pub(super) fn silu_f32(g: f32, exp32: fn(f32) -> f32) -> f32 {
    g / (1.0 + exp32(-g))
}

/// The host's own `exp`, which the floors take.
pub fn host_exp(x: f32) -> f32 {
    x.exp()
}

/// An `exp` off by the spec's whole allowance (`3 + 2·|x|` ulp) in the direction `sign`, every
/// call the same way: the worst a conforming driver's `exp` may be, as a bias.
fn spec_exp(x: f32, sign: f64) -> f32 {
    let v = f64::from(x).exp();
    let ulps = EXP_ULPS_BASE + EXP_ULPS_PER_ARG * f64::from(x.abs());
    (v + sign * ulps * ulp32(v)) as f32
}

pub fn spec_exp_high(x: f32) -> f32 {
    spec_exp(x, 1.0)
}

pub(super) fn spec_exp_low(x: f32) -> f32 {
    spec_exp(x, -1.0)
}

/// The reference of a norm case at `eps`, each output's `mag`, and the host evaluation in the
/// kernel's adopted form with `exp32` for the gate's `exp` (the floor, where the case judges its
/// RMS).
pub(super) fn norm_reference(
    c: &NormCase,
    inp: &NormInputs,
    eps: f32,
    exp32: fn(f32) -> f32,
) -> (Vec<Bounded>, Vec<f64>, Vec<f32>) {
    let dim = c.dim;
    let (mut want, mut mag) = (Vec::new(), Vec::new());
    for (r, row) in inp.x.chunks(dim).enumerate() {
        let at = |i: usize| r * dim + i;
        if c.kind == NormKind::Layer {
            let mean = Bounded::sum(row.iter().map(|&x| Bounded::exact(x)))
                .div(Bounded::exact(dim as f32));
            let d: Vec<Bounded> = row.iter().map(|&x| Bounded::exact(x).sub(mean)).collect();
            let var = Bounded::sum(d.iter().map(|&d| d.mul(d))).div(Bounded::exact(dim as f32));
            let scale = var.add(Bounded::exact(eps)).rsqrt();
            for i in 0..dim {
                let (w, b) = (Bounded::exact(inp.w[i]), Bounded::exact(inp.b[i]));
                want.push(d[i].mul(scale).mul(w).add(b));
                mag.push(
                    (f64::from(row[i].abs()) + mean.v.abs()) * scale.v * w.v.abs() + b.v.abs(),
                );
            }
            continue;
        }
        let scale = rms_scale(row, eps);
        for (i, &x) in row.iter().enumerate() {
            let xs = Bounded::exact(x).mul(scale);
            let w = Bounded::exact(inp.w[i]);
            let out = match c.kind {
                NormKind::Rms | NormKind::RmsWide | NormKind::RmsF16 => xs.mul(w),
                NormKind::RmsNoWeight => xs,
                NormKind::RmsAdd => Bounded::exact(inp.d0[at(i)]).add(xs.mul(w)),
                NormKind::RmsGate => xs.mul(w).mul(silu(Bounded::exact(inp.z[at(i)]))),
                NormKind::Layer => unreachable!("taken above"),
            };
            mag.push(match c.kind {
                NormKind::RmsAdd => f64::from(inp.d0[at(i)].abs()) + xs.mul(w).v.abs(),
                _ => out.v.abs(),
            });
            want.push(out);
        }
    }
    let floor = norm_host(c, inp, eps, exp32, norm_forms(c.kind)[0].1);
    (want, mag, floor)
}

/// The host f32 evaluation of a norm case at `eps` in `form`, with `exp32` for the gate's `exp`:
/// the kernel's shape, each workgroup sum in [`workgroup_sum`]'s order.
fn norm_host(
    c: &NormCase,
    inp: &NormInputs,
    eps: f32,
    exp32: fn(f32) -> f32,
    form: NormForm,
) -> Vec<f32> {
    let dim = c.dim;
    let threads = if c.kind == NormKind::RmsWide {
        1024
    } else {
        256
    };
    // `a·b + c`, as the form rounds the output's final add.
    let out_add = |a: f32, b: f32, c: f32| {
        if form.out_fused {
            a.mul_add(b, c)
        } else {
            a * b + c
        }
    };
    let mut host = Vec::with_capacity(inp.x.len());
    for (r, row) in inp.x.chunks(dim).enumerate() {
        let at = |i: usize| r * dim + i;
        if c.kind == NormKind::Layer {
            // Two workgroup sums, as `layernorm.comp`'s `wg_sum`.
            let mean32 = workgroup_sum(row, threads) / dim as f32;
            let d32: Vec<f32> = row.iter().map(|&x| x - mean32).collect();
            let ss = square_sum(&d32, threads, form.squares);
            let scale32 = 1.0 / (ss / dim as f32 + eps).sqrt();
            host.extend((0..dim).map(|i| out_add(d32[i] * scale32, inp.w[i], inp.b[i])));
            continue;
        }
        let ss = square_sum(row, threads, form.squares);
        let scale32 = 1.0 / (ss / dim as f32 + eps).sqrt();
        host.extend(row.iter().enumerate().map(|(i, &x)| {
            let x32 = x * scale32;
            match c.kind {
                NormKind::Rms | NormKind::RmsWide | NormKind::RmsF16 => x32 * inp.w[i],
                NormKind::RmsNoWeight => x32,
                NormKind::RmsAdd => out_add(x32, inp.w[i], inp.d0[at(i)]),
                NormKind::RmsGate => x32 * inp.w[i] * silu_f32(inp.z[at(i)], exp32),
                NormKind::Layer => unreachable!("taken above"),
            }
        }));
    }
    host
}

/// The host evaluations of a norm case in every form of [`norm_forms`], the adopted one first.
pub(super) fn norm_floors(c: &NormCase, inp: &NormInputs, eps: f32) -> Floors {
    norm_forms(c.kind)
        .iter()
        .map(|&(name, form)| (name, norm_host(c, inp, eps, host_exp, form)))
        .collect()
}

/// The norm cases: kind, rows and width.
pub(super) const NORM_SHAPES: [(NormKind, usize, usize); 9] = [
    (NormKind::Rms, 128, 300),
    (NormKind::Rms, 64, 4096),
    (NormKind::RmsWide, 32, 4096),
    (NormKind::RmsAdd, 128, 300),
    (NormKind::RmsNoWeight, 128, 128),
    (NormKind::RmsGate, 128, 128),
    (NormKind::RmsF16, 128, 128),
    (NormKind::Layer, 128, 300),
    (NormKind::Layer, 64, 4096),
];

pub(super) fn norm_cases() -> Vec<Case> {
    NORM_SHAPES
        .into_iter()
        .map(|(kind, rows, dim)| {
            let c = NormCase { kind, rows, dim };
            Case {
                family: "norm",
                label: format!("{kind:?} rows={rows} dim={dim}"),
                stems: kind.stems(),
                tune: if kind == NormKind::RmsWide {
                    NORM_WIDE
                } else {
                    &[]
                },
                run: Box::new(move |be| {
                    let inp = norm_inputs(&c, 0x0e5);
                    let got = run_norm(be, &c, &inp, NORM_EPS);
                    let (want, mag, floor) = norm_reference(&c, &inp, NORM_EPS, host_exp);
                    Outcome {
                        got,
                        want,
                        mag,
                        floor: kind.judges_rms().then_some(floor),
                        conforming: kind.judges_rms().then(|| norm_floors(&c, &inp, NORM_EPS)),
                        row_sums: None,
                    }
                }),
            }
        })
        .collect()
}
