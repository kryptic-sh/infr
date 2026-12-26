//! The activations of the int8 cases, the f64 reference of an output, the count its bound takes
//! and the floor's evaluation of its leaves.

use super::*;

/// Activations the plain quantizer leaves as they are (the int8 module doc says why): per 32-element
/// block an f16 scale whose block's largest magnitude spans [`X_DECADES`] decades centred on 1,
/// codes uniform in ±127, and one lane at ±127. Row `min(m, 2) − 1` has an all-zero block, whose
/// scale and codes are zero.
pub(in crate::kernel_precision) fn activations(m: usize, k: usize, seed: u64) -> Vec<f32> {
    let mut rng = Lcg::new(seed);
    let mut x = Vec::with_capacity(m * k);
    for _ in 0..m * k / BLOCK {
        let d = f16::from_f32(rng.value(true, X_DECADES) / 127.0).to_f32();
        let mut codes: [i32; BLOCK] = std::array::from_fn(|_| (rng.bits() % 255) as i32 - 127);
        let lane = (rng.bits() % BLOCK as u64) as usize;
        codes[lane] = if rng.bits() & 1 == 0 { 127 } else { -127 };
        x.extend(codes.iter().map(|&c| c as f32 * d));
    }
    let zero_row = m.min(2) - 1;
    x[zero_row * k + BLOCK..zero_row * k + 2 * BLOCK].fill(0.0);
    x
}

/// Each activation row as the quantizer of `prec` leaves it, and how the kernel takes a weight's
/// minimum, or why `prec` is not a descriptor these cases hold.
pub(super) fn quantize_rows(
    prec: &Precision,
    x: &[f32],
    k: usize,
) -> Result<(Vec<Quantized>, MinSum), String> {
    let Precision::Linear {
        act: Act::Int8 {
            quant,
            fused: false,
        },
        weight: Weight::Int8Codes { min },
        ..
    } = *prec
    else {
        return Err(format!(
            "{prec:?} is not an int8 GEMM over separately quantized activations"
        ));
    };
    if (quant.block, quant.variant, quant.scale)
        != (Int8Block::B32, Int8Variant::Plain, ScaleType::F16)
    {
        return Err(format!(
            "the {quant:?} quantizer has no case here (docs/backlog/per-kernel-int8-cases.md)"
        ));
    }
    let rows = x
        .chunks(k)
        .map(|row| emulate::quantize(quant, row).map_err(|e| e.to_string()))
        .collect::<Result<_, _>>()?;
    Ok((rows, min))
}

/// The exact value of an output from its terms, and the magnitudes of its leaves summed: each
/// scaled half of a two-scale format, each scaled block otherwise, and each minimum term.
pub fn exact_and_mag(terms: &[BlockTerm], two_scales: bool) -> (f64, f64) {
    let (mut want, mut mag) = (0f64, 0f64);
    for t in terms {
        let p = |h: usize| f64::from(t.da) * f64::from(t.s[h]) * f64::from(t.i[h]);
        let min = f64::from(t.m) * f64::from(t.sa);
        want += p(0) + p(1) - min;
        mag += if two_scales {
            p(0).abs() + p(1).abs()
        } else {
            (p(0) + p(1)).abs()
        } + min.abs();
    }
    (want, mag)
}

/// The leaves of one output over `k` elements of `dtype` ([`exact_and_mag`]'s), the count the
/// bound is taken over.
pub(super) fn leaves(dtype: DType, k: usize) -> usize {
    let per_block = if halves(dtype) { 2 } else { 1 } + usize::from(has_min(dtype));
    k / BLOCK * per_block
}

/// The `k` of [`bound::score`] for an output of `leaves` leaves: `γ` of it bounds the rounding
/// (the int8 module doc derives it).
pub(in crate::kernel_precision) fn bound_k(leaves: usize) -> usize {
    leaves - 1 + INT8_LEAF_MULTIPLIES
}

/// A case's reference and floor: each output's exact value and leaf magnitude, the host f32 value
/// in `order`, the host values in every enumerated form of its term ([`candidates`], the adopted
/// one first), and the bound's `k`.
pub struct Evaluated {
    pub(crate) want: Vec<f64>,
    pub(crate) mag: Vec<f64>,
    pub(crate) host: Vec<f32>,
    pub(crate) floors: Floors,
    pub(crate) bound_k: usize,
}

impl Evaluated {
    /// The same outputs with `residual` added after the reduced sum: one more leaf, and one more
    /// rounded add on every other.
    pub(super) fn add_residual(&mut self, residual: &[f32]) {
        assert_eq!(residual.len(), self.want.len(), "a residual per output");
        for ((want, mag), &r) in self.want.iter_mut().zip(&mut self.mag).zip(residual) {
            *want += f64::from(r);
            *mag += f64::from(r).abs();
        }
        let floors = self.floors.iter_mut().map(|(_, host)| host);
        for host in std::iter::once(&mut self.host).chain(floors) {
            for (h, &r) in host.iter_mut().zip(residual) {
                *h += r;
            }
        }
        self.bound_k += 1;
    }

    /// The RMS ratio the host values `host` score against this reference and bound.
    pub(crate) fn rms_of(&self, host: &[f32]) -> f64 {
        bound::score(host, &self.want, &self.mag, self.bound_k, &|_| 0.0).rms_ratio
    }

    /// Whether every enumerated form keeps its RMS within `RMS_MULTIPLE` times the adopted
    /// floor's, and the ratios ([`conforming_floors`]).
    pub(crate) fn conforming(&self) -> (String, Option<String>) {
        conforming_floors(&self.floors, self.floors[0].0, &|h| self.rms_of(h))
    }
}

/// [`Evaluated`] for activations `x` (`m × k`) against the decoded weight `w` (`n` rows of `k`)
/// of `dtype`, under the dispatch's descriptor `prec`.
pub fn evaluate(
    prec: &Precision,
    order: Int8Order,
    dtype: DType,
    x: &[f32],
    w: &[WBlock],
    (m, k, n): (usize, usize, usize),
) -> Result<Evaluated, String> {
    let (rows, min) = quantize_rows(prec, x, k)?;
    let nb = k / BLOCK;
    assert_eq!(w.len(), n * nb, "{n} weight rows of {nb} blocks");
    let forms = candidates(order.term, has_min(dtype));
    let mut e = Evaluated {
        want: Vec::with_capacity(m * n),
        mag: Vec::with_capacity(m * n),
        host: Vec::with_capacity(m * n),
        floors: forms
            .iter()
            .map(|&(name, _)| (name, Vec::with_capacity(m * n)))
            .collect(),
        bound_k: bound_k(leaves(dtype, k)),
    };
    for q in &rows {
        for wr in w.chunks(nb) {
            let terms = block_terms(q, wr, has_min(dtype).then_some(min))?;
            let (want, mag) = exact_and_mag(&terms, halves(dtype));
            e.want.push(want);
            e.mag.push(mag);
            let adopted = int8_dot_in_order(order, &terms);
            e.host.push(adopted);
            e.floors[0].1.push(adopted);
            for ((_, host), &(_, form)) in e.floors[1..].iter_mut().zip(&forms[1..]) {
                host.push(int8_dot_in_form(order.lanes, form, &terms));
            }
        }
    }
    Ok(e)
}
