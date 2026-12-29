//! How one Linear is emulated: its activations, its weights and its minimum term.

use crate::linear_tap::{ActSim, uses_q8_32};
use infr_core::DType;
use infr_core::emulate::{self, LO_DIV, Unsupported};
use infr_core::precision::{
    Act, Int8Block, Int8Quant, Int8Variant, MinSum, Precision, Round, Weight,
};

/// What happens to a Linear's activations before its dot.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ActEmu {
    /// Taken as they are.
    None,
    /// Rounded to f16 or bf16.
    Round(Round),
    /// Rounded to f16 per row with a power-of-two row scale (`2^e * f16(x * 2^-e)`).
    F16RowScaled,
    /// Quantized by the GPU's int8 quantizer, then decoded as its consumers read them.
    Int8(Int8Quant),
    /// A quantizer for the CPU's quantized weights only (a candidate under study, or the
    /// production one:
    /// [`Emulation::cpu_production_int8`](super::Emulation::cpu_production_int8)): `q8` where
    /// the production CPU quantizes the activation in 256-element blocks, `q8_32` where it uses
    /// 32-element ones ([`uses_q8_32`]).
    Candidate { q8: ActSim, q8_32: ActSim },
}

/// How one Linear (or one part of a routed-expert FFN) is emulated.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LinearEmu {
    pub act: ActEmu,
    /// What the decoded weight is rounded to.
    pub weight: Round,
    /// Where an int8 kernel takes the activation sum the weight's minimum multiplies.
    pub min: MinSum,
}

impl LinearEmu {
    /// The f32 reference: nothing rounded.
    pub const F32: Self = Self {
        act: ActEmu::None,
        weight: Round::None,
        min: MinSum::None,
    };

    /// `precision`, a Linear's declared precision, as an emulation.
    pub(super) fn from_precision(precision: Precision) -> Result<Self, String> {
        let Precision::Linear { act, weight, .. } = precision else {
            return Err(format!("a Linear declared {precision:?}"));
        };
        let act = match act {
            Act::F32 => ActEmu::None,
            Act::F16 => ActEmu::Round(Round::F16),
            Act::F16RowScaled => ActEmu::F16RowScaled,
            Act::Bf16 => ActEmu::Round(Round::Bf16),
            Act::Int8 { quant, .. } => {
                emulate::quantize(quant, &[0.0; emulate::BLOCK]).map_err(|e| e.to_string())?;
                ActEmu::Int8(quant)
            }
            Act::Fp8 => return Err("FP8 activations are not emulated".into()),
        };
        let min = match weight {
            Weight::Int8Codes { min } => min,
            _ => MinSum::None,
        };
        let weight = match weight {
            Weight::F32 | Weight::Widened | Weight::Int8Codes { .. } => Round::None,
            Weight::F16 { exact: false } => Round::F16,
            Weight::Bf16 { exact: false } => Round::Bf16,
            Weight::F16 { exact: true } | Weight::Bf16 { exact: true } => Round::None,
            Weight::Fp8 => return Err("FP8 weights are not emulated".into()),
        };
        Ok(Self { act, weight, min })
    }

    /// Whether this leaves a Linear on a weight of `dt` exactly as the reference computes it.
    pub(crate) fn is_identity(&self, dt: DType) -> bool {
        let act = match self.act {
            ActEmu::None => true,
            ActEmu::Candidate { .. } => is_float(dt),
            ActEmu::Round(_) | ActEmu::F16RowScaled | ActEmu::Int8(_) => false,
        };
        act && self.weight == Round::None && self.min == MinSum::None
    }

    /// Round `w`, a decoded weight row, to the operand the kernel staged it as.
    pub(crate) fn round_weights(&self, w: &mut [f32]) {
        if self.weight != Round::None {
            for v in w {
                *v = emulate::round(self.weight, *v);
            }
        }
    }

    /// `x`, activation rows of `in_f` elements for a weight of `dt`, as this emulation
    /// feeds them to the dot: `None` when it leaves them as they are.
    pub(crate) fn activations(
        &self,
        dt: DType,
        in_f: usize,
        x: &[f32],
    ) -> Result<Option<Vec<f32>>, Unsupported> {
        let rows = || x.chunks(in_f);
        Ok(Some(match self.act {
            ActEmu::None => return Ok(None),
            ActEmu::Round(r) => x.iter().map(|&v| emulate::round(r, v)).collect(),
            ActEmu::F16RowScaled => {
                let mut out = Vec::with_capacity(x.len());
                for r in rows() {
                    emulate::round_f16_row_into(r, &mut out);
                }
                out
            }
            ActEmu::Int8(q) => {
                let mut out = Vec::with_capacity(x.len());
                for r in rows() {
                    out.extend(decode_int8(q, r)?);
                }
                out
            }
            ActEmu::Candidate { .. } if is_float(dt) => return Ok(None),
            ActEmu::Candidate { q8, q8_32 } => {
                let sim = if uses_q8_32(dt, in_f) { q8_32 } else { q8 };
                rows().flat_map(|r| sim.round_trip(r)).collect()
            }
        }))
    }

    /// What [`add_min_term`] adds to a Linear on a weight of `dt` whose activation rows of `in_f`
    /// elements are `x`: per row and 32-element block, the sum the kernel multiplies the block's
    /// minimum by less the sum of the decoded activations ([`Self::activations`]) the dot already
    /// multiplied it by. `None` where the two sums are one: a kernel that takes the decoded sum
    /// ([`MinSum::None`]), a format without a minimum per 32-element block (Q2_K's changes every
    /// 16 elements, and its kernels sum the codes), activations not quantized.
    pub(crate) fn min_corrections(
        &self,
        dt: DType,
        in_f: usize,
        x: &[f32],
    ) -> Result<Option<Vec<f32>>, String> {
        let (MinSum::Stored, ActEmu::Int8(q)) = (self.min, self.act) else {
            return Ok(None);
        };
        if !has_block_min(dt) {
            return Ok(None);
        }
        let mut out = Vec::with_capacity(x.len() / emulate::BLOCK);
        for row in x.chunks(in_f) {
            let e = emulate::quantize(q, row).map_err(|e| e.to_string())?;
            let decoded = decode_quantized(q, &e, row.len());
            for (b, blk) in decoded.chunks(emulate::BLOCK).enumerate() {
                let stored = e.min_sum(b).ok_or_else(|| {
                    format!("the quantizer {q:?} stores no block sum for a min term to read")
                })?;
                out.push(stored - blk.iter().sum::<f32>());
            }
        }
        Ok(Some(out))
    }
}

/// The formats whose minimum is one value per 32-element block: what [`add_min_term`] reads.
fn has_block_min(dt: DType) -> bool {
    matches!(dt, DType::Q4K | DType::Q5K | DType::Q4_1 | DType::Q5_1)
}

/// Add to `out`, one output of the weight row `wrow` (format `dt`, `in_f` elements) per
/// activation row, each 32-element block's minimum times that row's correction in `corr`
/// ([`LinearEmu::min_corrections`]): a dot over the decoded weight multiplies the minimum by the
/// decoded activations' sum, and the kernel by the sum it read instead.
pub fn add_min_term(dt: DType, wrow: &[u8], in_f: usize, corr: &[f32], out: &mut [f32]) {
    let mins = block_mins(dt, wrow, in_f);
    assert_eq!(
        mins.len() * emulate::BLOCK,
        in_f,
        "a {dt:?} row of {in_f} elements"
    );
    for (o, c) in out.iter_mut().zip(corr.chunks(mins.len())) {
        *o += mins.iter().zip(c).map(|(m, c)| m * c).sum::<f32>();
    }
}

/// Rows `p0..p0 + count` of `corr`, [`LinearEmu::min_corrections`] over rows of `in_f`
/// elements.
pub fn corr_rows(corr: &Option<Vec<f32>>, in_f: usize, p0: usize, count: usize) -> Option<&[f32]> {
    let per = in_f / emulate::BLOCK;
    corr.as_deref().map(|c| &c[p0 * per..(p0 + count) * per])
}

/// The minimum of each 32-element block of the weight row `wrow`, as its decode adds it
/// (`infr_gguf::dequant::expand_factored`'s `dmin·m`).
fn block_mins(dt: DType, wrow: &[u8], in_f: usize) -> Vec<f32> {
    let (qpb, bpb) = infr_core::decode_spec::block_layout(dt);
    assert!(
        in_f.is_multiple_of(qpb) && wrow.len() == in_f / qpb * bpb,
        "a {dt:?} row of {in_f} elements is whole blocks of {bpb} bytes, not {} bytes",
        wrow.len()
    );
    let mut codes = vec![0u8; qpb];
    let mut scm = vec![0i16; qpb / 16 * 2];
    let mut mins = Vec::with_capacity(in_f / emulate::BLOCK);
    for blk in wrow.chunks_exact(bpb) {
        let [_, dmin] = infr_gguf::dequant::factor_block(dt, blk, &mut codes, &mut scm);
        let dmin = dmin.to_f32();
        for pair in scm.chunks(4) {
            // A 32-element block is two 16-element runs; both carry its one minimum.
            debug_assert_eq!(pair[1], pair[3], "{dt:?}: one minimum per 32 elements");
            mins.push(dmin * f32::from(pair[1]));
        }
    }
    mins
}

/// The float weight formats, which the reference dots exactly and the CPU never quantizes
/// activations for.
fn is_float(dt: DType) -> bool {
    matches!(dt, DType::F32 | DType::F16 | DType::Bf16)
}

/// `row` through the GPU int8 quantizer `q`, as a consumer reads it back: each code times its
/// block's scale, plus a split block's outlier remainder in its lane and the two-code build's
/// second code.
pub fn decode_int8(q: Int8Quant, row: &[f32]) -> Result<Vec<f32>, Unsupported> {
    let e = emulate::quantize(q, row)?;
    Ok(decode_quantized(q, &e, row.len()))
}

/// `e`, a row of `n` elements quantized by `q`, decoded as [`decode_int8`] reads it.
fn decode_quantized(q: Int8Quant, e: &emulate::Quantized, n: usize) -> Vec<f32> {
    let block = match q.block {
        Int8Block::B32 => emulate::BLOCK,
        Int8Block::Row => n.max(1),
    };
    let mut out: Vec<f32> = e
        .codes
        .iter()
        .enumerate()
        .map(|(i, &c)| f32::from(c) * e.dact[i / block].abs())
        .collect();
    match q.variant {
        Int8Variant::Plain => {}
        Int8Variant::Outlier => {
            for (b, h) in e.hres.iter().enumerate() {
                if let Some((rem, lane)) = h {
                    out[b * block + *lane as usize] += rem;
                }
            }
        }
        Int8Variant::TwoCode => {
            for (i, &c) in e.qlo.iter().enumerate() {
                out[i] += f32::from(c) * e.dact[i / block].abs() / LO_DIV;
            }
        }
    }
    out
}
