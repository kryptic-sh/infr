//! The rope family, and the measurement of the rope workaround.

use super::*;

// ─── rope ─────────────────────────────────────────────────────────────────────────────────────

/// Which rotary build a case runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum RopeKind {
    Norm,
    Neox,
    Back,
    Ff,
    FfNeox,
    FfBack,
    F16,
    F16Ff,
}

impl RopeKind {
    pub(super) fn stems(self) -> &'static [&'static str] {
        match self {
            Self::Norm => &["rope"],
            Self::Neox => &["rope_neox"],
            Self::Back => &["rope_back"],
            Self::Ff => &["rope_ff"],
            Self::FfNeox => &["rope_ff_neox"],
            Self::FfBack => &["rope_ff_back"],
            Self::F16 => &["rope_f16"],
            Self::F16Ff => &["rope_f16_ff"],
        }
    }

    pub(super) fn ff(self) -> bool {
        matches!(self, Self::Ff | Self::FfNeox | Self::FfBack | Self::F16Ff)
    }

    fn neox(self) -> bool {
        matches!(self, Self::Neox | Self::FfNeox)
    }

    fn back(self) -> bool {
        matches!(self, Self::Back | Self::FfBack)
    }

    pub(super) fn f16(self) -> bool {
        matches!(self, Self::F16 | Self::F16Ff)
    }
}

/// Tokens, heads, head width and rotated width of a rope case: the rotated part narrower than
/// the head, so the pass-through tail runs.
const ROPE_T: usize = 8;
pub(super) const ROPE_NH: usize = 4;
pub(super) const ROPE_HD: usize = 128;
pub(super) const ROPE_DIM: usize = 96;
pub(super) const ROPE_THETA: f32 = 10_000.0;

/// The first position of each range a rope case runs at: the start, around 131070 (where
/// Intel's built-ins once missed the CPU's rotation, `8e0a650a`), and the last positions the
/// host accepts, whose pair-0 angle reaches `ROPE_ANGLE_MAX`.
pub(super) fn rope_ranges() -> [(&'static str, u32); 3] {
    let max = infr_core::math::ROPE_ANGLE_MAX as u32;
    [
        ("small", 0),
        ("large", 131_066),
        ("max", max + 1 - ROPE_T as u32),
    ]
}

/// The YaRN-style divisors of `pairs` rotation pairs for the `ff` builds, between 1 and 36.
pub(super) fn rope_divisors(pairs: usize) -> Vec<f32> {
    (0..pairs).map(|p| 1.0 + (p % 8) as f32 * 5.0).collect()
}

/// The angle of pair `p` at `pos`, as the CPU forms it (`infr_core::math::rope_sin_cos`): the
/// product and the quotient each rounded to f32. The GPU's is the same bits: its product is
/// `precise` and its quotient `exact_div`.
fn rope_angle(pos: u32, freq: f32, divisor: Option<f32>) -> f32 {
    let ang = pos as f32 * freq;
    match divisor {
        Some(d) => ang / d,
        None => ang,
    }
}

/// The reference of a rope case over `x` (`[t, nh, hd]`) from position `pos0`, its sine and
/// cosine each within `sincos_abs`, with the divisors `ff` where given.
pub(super) fn rope_reference(
    kind: RopeKind,
    x: &[f32],
    pos0: u32,
    ff: Option<&[f32]>,
    sincos_abs: f64,
) -> Vec<Bounded> {
    let freqs = infr_core::math::rope_freqs(ROPE_THETA, ROPE_DIM);
    let hf = ROPE_DIM / 2;
    let mut out: Vec<Bounded> = x.iter().map(|&v| Bounded::exact(v)).collect();
    for (head, chunk) in x.chunks(ROPE_HD).enumerate() {
        let pos = pos0 + (head / ROPE_NH) as u32;
        let base = head * ROPE_HD;
        for i in 0..hf {
            let theta = rope_angle(pos, freqs[i], ff.map(|f| f[i]));
            let (mut s, c) = sin_cos(theta, sincos_abs);
            if kind.back() {
                s = s.neg();
            }
            let (i0, i1) = if kind.neox() {
                (i, i + hf)
            } else {
                (2 * i, 2 * i + 1)
            };
            let (a, b) = (Bounded::exact(chunk[i0]), Bounded::exact(chunk[i1]));
            out[base + i0] = a.mul(c).sub(b.mul(s));
            out[base + i1] = a.mul(s).add(b.mul(c));
        }
    }
    out
}

/// Run a rope case of `kind` (with or without its divisors, `ff`) over `x` from `pos0`.
pub(super) fn run_rope(
    be: &VulkanBackend,
    kind: RopeKind,
    ff: bool,
    x: &[f32],
    pos0: u32,
) -> Vec<f32> {
    let n = x.len();
    let mut g = Graph::new();
    let xi = f32_input(&mut g, n);
    let pos = g.input(TensorDesc::new(vec![ROPE_T], DType::I32));
    let fid = ff.then(|| f32_weight(&mut g, ROPE_DIM / 2));
    let dst = if kind.f16() {
        g.output(TensorDesc::new(vec![n], DType::F16))
    } else {
        f32_output(&mut g, n)
    };
    g.push(Op::Rope {
        x: xi,
        positions: pos,
        dst,
        rows: ROPE_T as u32,
        n_head: ROPE_NH as u32,
        head_dim: ROPE_HD as u32,
        rope_dim: ROPE_DIM as u32,
        theta: ROPE_THETA,
        freq_factors: fid,
        x_stride: 0,
        neox: kind.neox(),
        backward: kind.back(),
        x_off: 0,
        bias: None,
    });
    let positions: Vec<u8> = (0..ROPE_T as u32)
        .flat_map(|r| ((pos0 + r) as i32).to_le_bytes())
        .collect();
    let mut bound = vec![(xi, bytes(x)), (pos, positions)];
    if let Some(f) = fid {
        bound.push((f, bytes(&rope_divisors(ROPE_DIM / 2))));
    }
    if kind.f16() {
        run_f16(be, &g, &bound, dst, n)
    } else {
        run(be, &g, &bound, dst, n)
    }
}

/// A rope case's activations: four decades, random signs.
pub(super) fn rope_x(seed: u64) -> Vec<f32> {
    spread(&mut Lcg::new(seed), ROPE_T * ROPE_NH * ROPE_HD, 4.0)
}

pub(super) fn rope_cases() -> Vec<Case> {
    use RopeKind::*;
    let mut out = Vec::new();
    for kind in [Norm, Neox, Back, Ff, FfNeox, FfBack, F16, F16Ff] {
        for (range, pos0) in rope_ranges() {
            out.push(Case {
                family: "rope",
                label: format!("{kind:?} {range} pos={pos0}"),
                stems: kind.stems(),
                tune: &[],
                run: Box::new(move |be| {
                    let x = rope_x(0x20e ^ u64::from(pos0));
                    let got = run_rope(be, kind, kind.ff(), &x, pos0);
                    let ff = kind.ff().then(|| rope_divisors(ROPE_DIM / 2));
                    let want = rope_reference(kind, &x, pos0, ff.as_deref(), ROPE_SINCOS_ABS);
                    Outcome {
                        got,
                        mag: own_mag(&want),
                        want,
                        floor: None,
                        conforming: None,
                        row_sums: None,
                    }
                }),
            });
        }
    }
    out
}

// ─── the rope workaround, measured ────────────────────────────────────────────────────────────

/// `rope.comp`'s sine-and-cosine and divisor lines, and the built-ins that would replace them.
pub(super) const SINCOS_LINE: &str = "vec2 sc = rope_sincos(ang);";
const NATIVE_SINCOS_LINE: &str = "vec2 sc = vec2(sin(ang), cos(ang));";
pub(super) const EXACT_DIV_LINE: &str = "ang = exact_div(ang, ff[i]);";
const NATIVE_DIV_LINE: &str = "ang = ang / ff[i];";

/// Tokens per range of the measurement, one head of [`ROPE_HD`] each.
const MEASURE_T: usize = 256;

/// One rope build [`measure_rope_native_sincos`] runs: its label, kernel name and SPIR-V, whether
/// it takes the divisors, and whether its sine and cosine and its `/` are the built-ins.
#[derive(Clone, Copy)]
struct RopeVariant<'a> {
    pub(super) label: &'static str,
    pub(super) name: &'static str,
    spv: &'a [u32],
    ff: bool,
    native_sincos: bool,
    native_div: bool,
}

/// The first position of each range [`measure_rope_native_sincos`] takes.
fn measure_ranges() -> [(&'static str, u32); 4] {
    let max = infr_core::math::ROPE_ANGLE_MAX as u32;
    [
        ("small", 0),
        ("mid", 4096),
        ("large", 131_070 - MEASURE_T as u32 / 2),
        ("max", max + 1 - MEASURE_T as u32),
    ]
}

/// How far the pair `got` lies from `(cos t, sin t)`: the larger of the two errors, infinite
/// where either output is NaN.
fn angle_error(got: &[f32], t: f64) -> f64 {
    let err = infr_testkit::nan_max64(
        (f64::from(got[0]) - t.cos()).abs(),
        (f64::from(got[1]) - t.sin()).abs(),
    );
    if err.is_nan() { f64::INFINITY } else { err }
}

#[test]
fn a_nan_in_either_output_is_an_infinite_angle_error() {
    for got in [[f32::NAN, 0.0], [1.0, f32::NAN]] {
        assert_eq!(angle_error(&got, 0.0), f64::INFINITY, "{got:?}");
    }
}

/// MEASUREMENT, not a gate: what a rope with the `sin`, `cos` and `/` built-ins
/// in place of `rope_angle.glsl`'s workaround (`rope_sincos`, `exact_div`) computes. Edited
/// copies of `rope.comp` (the plain and the divisor builds) run on inputs whose pairs are
/// `(1, 0)`, so each pair's outputs are the kernel's cosine and sine of its angle exactly, over
/// [`MEASURE_T`] positions from each range's start, and are compared with the sine and cosine of
/// the CPU's f32 angle.
///
/// Each variant is judged against the spec's bound for its own formula, per angle: the angle's
/// own error against the CPU's (none where it is the CPU's bits; for a native `/`, its
/// [`DIV_ULPS`] plus the CPU quotient's [`ROUNDED_ULPS`], which sine and cosine carry through at
/// most unchanged) plus the sine's and cosine's
/// (`rope_sincos`'s [`ROPE_SINCOS_ABS`], or the built-ins' [`SPEC_SINCOS_ABS`] on `[-π, π]`).
/// Outside `[-π, π]` the spec gives the built-ins no bound at all, so those angles are counted,
/// not judged. Each line also gives the worst error as a fraction of [`ROPE_SINCOS_ABS`], the
/// bound the rope family holds the built kernels to, which is the workaround's and not the spec's.
///
/// What it asserts: the built kernels stay within [`ROPE_SINCOS_ABS`], so the comparison is
/// against a kernel that meets it.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn measure_rope_native_sincos() {
    let Some(be) = backend(&[]) else {
        infr_testkit::note_skip(&"the rope built-ins measurement: no Vulkan device");
        return;
    };
    let device = device_of(&be);
    let freqs = infr_core::math::rope_freqs(ROPE_THETA, ROPE_HD);
    let ff = rope_divisors(ROPE_HD / 2);
    let native_plain = edited("rope", &[(SINCOS_LINE, NATIVE_SINCOS_LINE)]);
    let native_ff = edited(
        "rope_ff",
        &[
            (SINCOS_LINE, NATIVE_SINCOS_LINE),
            (EXACT_DIV_LINE, NATIVE_DIV_LINE),
        ],
    );
    let native_sincos_ff = edited("rope_ff", &[(SINCOS_LINE, NATIVE_SINCOS_LINE)]);
    let native_div_ff = edited("rope_ff", &[(EXACT_DIV_LINE, NATIVE_DIV_LINE)]);
    let v = |label, name, spv, ff, native_sincos, native_div| RopeVariant {
        label,
        name,
        spv,
        ff,
        native_sincos,
        native_div,
    };
    let variants = [
        v(
            "built rope",
            "rope",
            crate::kernels::rope_spv(),
            false,
            false,
            false,
        ),
        v(
            "native sin/cos",
            "rope_native_sincos",
            &native_plain,
            false,
            true,
            false,
        ),
        v(
            "built rope_ff",
            "rope_ff",
            crate::kernels::rope_ff_spv(),
            true,
            false,
            false,
        ),
        v(
            "ff, native sin/cos",
            "rope_ff_native_sincos",
            &native_sincos_ff,
            true,
            true,
            false,
        ),
        v(
            "ff, native /",
            "rope_ff_native_div",
            &native_div_ff,
            true,
            false,
            true,
        ),
        v(
            "ff, native sin/cos and /",
            "rope_ff_native_all",
            &native_ff,
            true,
            true,
            true,
        ),
    ];
    let x: Vec<f32> = (0..MEASURE_T * ROPE_HD)
        .map(|i| if i % 2 == 0 { 1.0 } else { 0.0 })
        .collect();
    say!(
        "rope built-ins on {device}: worst |error| of sin and cos against the CPU angle's; as a \
         fraction of the spec's bound for the variant's own formula over the angles the spec \
         bounds; and as a fraction of the rope family's ROPE_SINCOS_ABS ({ROPE_SINCOS_ABS:e})"
    );
    for (range, pos0) in measure_ranges() {
        for variant in &variants {
            let RopeVariant {
                label,
                name,
                spv,
                ff: with_ff,
                native_sincos,
                native_div,
            } = *variant;
            let mut push = [0u8; 32];
            push[0..4].copy_from_slice(&(MEASURE_T as u32).to_ne_bytes());
            push[4..8].copy_from_slice(&1u32.to_ne_bytes());
            push[8..12].copy_from_slice(&(ROPE_HD as u32).to_ne_bytes());
            push[12..16].copy_from_slice(&(ROPE_HD as u32).to_ne_bytes());
            push[16..20].copy_from_slice(&ROPE_THETA.to_ne_bytes());
            push[20..24].copy_from_slice(&pos0.to_ne_bytes());
            // `out_base` stays 0; one position a row.
            push[28..32].copy_from_slice(&1u32.to_ne_bytes());
            let n_buf = if with_ff { 4 } else { 3 };
            let k = be.kernel(name, spv, n_buf, 32);
            let inputs: Vec<&[f32]> = if with_ff {
                vec![&x, &freqs, &ff]
            } else {
                vec![&x, &freqs]
            };
            let got = be
                .run_kernel(k, &inputs, x.len(), &push, MEASURE_T as u32)
                .expect("run the rope");
            assert_eq!(
                got.len(),
                x.len(),
                "{label}: output values for input values"
            );
            let (mut worst, mut worst_spec, mut bounded, mut unbounded) =
                (0.0f64, 0.0f64, 0usize, 0usize);
            for (t, out) in got.chunks(ROPE_HD).enumerate() {
                let pos = pos0 + t as u32;
                for i in 0..ROPE_HD / 2 {
                    let theta = rope_angle(pos, freqs[i], with_ff.then(|| ff[i]));
                    let t = f64::from(theta);
                    let err = angle_error(&out[2 * i..2 * i + 2], t);
                    worst = worst.max(err);
                    // The native quotient is within DIV_ULPS of the exact one, the CPU's within
                    // half an ulp of it.
                    let angle_err = if native_div {
                        (DIV_ULPS + ROUNDED_ULPS) * ulp32(t)
                    } else {
                        0.0
                    };
                    let sincos = if !native_sincos {
                        ROPE_SINCOS_ABS
                    } else if t.abs() <= std::f64::consts::PI + angle_err {
                        SPEC_SINCOS_ABS
                    } else {
                        unbounded += 1;
                        continue;
                    };
                    bounded += 1;
                    worst_spec = worst_spec.max(err / (angle_err + sincos));
                }
            }
            say!(
                "  {range:<5} pos {pos0}..{} {label:<26} worst {worst:.3e}; {worst_spec:.4} of its \
                 spec bound over {bounded} angles, {unbounded} angles outside any spec bound; \
                 {:.3} of ROPE_SINCOS_ABS",
                pos0 + MEASURE_T as u32 - 1,
                worst / ROPE_SINCOS_ABS,
            );
            if name == "rope" || name == "rope_ff" {
                assert!(
                    worst <= ROPE_SINCOS_ABS,
                    "the built `{name}` misses the rope bound in range {range}: {worst:e}"
                );
            }
        }
    }
}
