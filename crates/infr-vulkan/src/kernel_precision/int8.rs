//! The int8 families of the per-kernel GPU harness (plan 23 S5e): the dp4a GEMVs
//! (`native_mmv_mrow`, the decode and multi-row int8 tier), the dense `mmq` GEMM, the dp4a K-quant
//! GEMM (`native_gemm_dp4a_*`) and the int8 cooperative-matrix GEMM (`native_gemm_i8cm_*`), over
//! Q4_0, Q8_0, Q4_K and Q6_K weights. Each case runs one `Op::Linear` through the adapter, as the
//! float families do, checks the one tagged kernel it dispatched and holds the output to an f64
//! reference.
//!
//! **The inputs hold the GEMM apart from the quantizer.** Every activation block is `code · d`
//! for an f16 scale `d` and int8 codes one of which is ±127, so the plain quantizer
//! (`quant_q8.comp`, [`emulate::quantize`]) gives back exactly those codes and that scale: its
//! largest magnitude is `127·d`, its scale that over 127 exactly, and each element over that
//! scale its code exactly, which rounds to itself. Its stored block sum is the f16 of a sum that
//! is exact in f32 whatever order the GPU adds it in: every partial sum is `d` times an integer
//! under 2^12, which an f32 holds with `d`'s 11 significant bits. The quantizer still runs on the
//! GPU, as the routing has it; on these inputs it has nothing to round, so whatever the case
//! measures is the GEMM's.
//! [`the_activations_are_a_fixed_point_of_the_plain_quantizer`] checks the fixed point.
//!
//! **The reference** is the descriptor's shape in f64: the tag's quantizer applied to the
//! activations (the codes, the f16 scale `dA` and, where the descriptor says
//! [`MinSum::Stored`], the f16 block sum `sA`), and the weight decoded into its integer codes and
//! scales ([`decode`], from the GGUF layouts and checked against the host dequant). Per 32-element
//! block, `dA·(s₀·I₀ + s₁·I₁) − m·sA`, where `Iₕ` is the exact integer dot of a 16-element half,
//! `sₕ` its weight scale (one scale for both halves, except Q6_K's two) and `m` the weight's
//! block minimum (Q4_K's `dmin·mn`). The symmetric formats' kernels have no minimum term, so the
//! reference takes none either and never reads their stored sum.
//!
//! **The bound.** The integer dots are exact, and so are the weight scales and minima the kernels
//! form (`d·sc` and `dmin·mn`, an f16 times a small integer). What rounds is the per-block scale
//! multiply and the f32 accumulate across blocks. Count each scaled half (or each block, for a
//! format with one scale) and each minimum term as a leaf: a kernel forms a leaf with at most
//! [`INT8_LEAF_MULTIPLIES`] rounded multiplies, and adds the leaves in some order, which is at
//! most `leaves − 1` more roundings on any one leaf. So an output lies within
//! `γ(leaves − 1 + INT8_LEAF_MULTIPLIES)·Σ|leaf|` of the reference (Higham §3.1, §4.2), and the
//! check is [`infr_testkit::bound`]'s with that count in place of `k` ([`bound_k`]): `BOUND_FACTOR`
//! times it, the factor again the margin for contraction into an fma. A block is one leaf or two
//! where a float kernel's is 32 products, so the bound is far tighter than the float GEMMs'.
//!
//! **The floor** is the RMS of a host f32 evaluation of the same leaves in the kernel's own shape,
//! [`Int8Order`] (read from each shader by [`int8_order_of`]): how the kernel forms each block's
//! term ([`Term`]: which multiplies round, which are fused, whether a two-scale block's halves are
//! added to the accumulator one by one) and how it spreads the blocks over lanes ([`Lanes`]:
//! sequential, or strided lanes summed by RADV's subgroup tree). That is one driver's choice:
//! Vulkan lets a driver contract `a·b + c` into an fma or not, GLSL lets one round an `fma()` the
//! source writes as two operations, and RADV reassociates Q4_K's minimum term where NVIDIA's
//! driver keeps it as written. So each case also evaluates the other forms of its term that the
//! harness enumerates ([`Form`], listed by [`candidates`]: each multiply-add contracted or not,
//! Q4_K's minimum term taken after or as written, the scaled dot's product reassociated; not
//! every reassociation GLSL allows, nor the lanes' tree, `B-S5E-LEFT`) and checks that each keeps
//! its RMS within `RMS_MULTIPLE` times the adopted floor's ([`super::moe::conforming_floors`]),
//! as S5h's cases do. `measure_reduction_orders` says which of those forms a device's kernel
//! takes, on inputs whose leaves are exact.
//!
//! **What runs where.** Every case is device-independent by its pinned tuning parameters and says
//! which kernel it must dispatch. A family whose tier the device lacks (the GEMVs and the dp4a
//! GEMMs need an accelerated packed int8 dot; the int8 coopmat GEMM needs cooperative matrices and
//! a recognised accumulator layout) prints SKIPPED with why; one that runs any case runs them all.
//! The int8 coopmat cases expect the RDNA3 builds; a device that takes the RDNA4 (`_gfx12`) twins
//! prints the family as skipped, since those have no case yet.
//!
//! **Planted faults** ([`a_planted_wrong_activation_scale_exceeds_the_bound`],
//! [`a_planted_swapped_block_order_exceeds_the_bound`]) run the real kernel on activations
//! altered as the fault would alter what the GEMM reads, and score the output against the
//! unaltered reference; neither edits a shader.

use super::moe::{conforming_floors, forms_note, order_figures, Floors, FUSED, WRITTEN};
use super::{adjacent_tree, check_dispatch, run_linear, Lcg, LinearRun, Run, LONG_K, N, X_DECADES};
use crate::precision::Q8_PLAIN;
use crate::precision_table::{row_of, TABLE};
use half::f16;
use infr_core::emulate::{self, Quantized, BLOCK};
use infr_core::precision::{Act, Int8Block, Int8Variant, MinSum, Precision, ScaleType, Weight};
use infr_core::tensor::DType;
use infr_testkit::bound::{self, Score};

/// The case ids of the int8 families, as the table's rows name them.
pub(super) const CASE_IDS: [&str; 4] = ["int8_mmv", "int8_mmq", "int8_dp4a", "int8_i8cm"];

/// The weight formats the cases run: the two legacy 32-element formats, and the two K-quants a
/// quantized model carries most, one of them (Q6_K) with two scales per 32-element block.
const FORMATS: [DType; 4] = [DType::Q4_0, DType::Q8_0, DType::Q4K, DType::Q6K];

/// The most rounded multiplies any of these kernels puts on one leaf before adding it: the
/// activation scale times the weight scale, then that times the integer dot (`native_mmv_mrow`,
/// `native_gemm_mmq_*`); or the integer dot times the activation scale, then the sum of a block's
/// two scaled halves times its activation scale (Q6_K). The fma kernels round fewer.
pub(super) const INT8_LEAF_MULTIPLIES: usize = 2;

// ─── the weight ───────────────────────────────────────────────────────────────────────────────

/// One 32-element block of a weight as an int8 kernel reads it: the signed codes of its integer
/// dot, the scale of each 16-element half (the same twice for a format with one scale per block),
/// and the minimum it takes off against the activation block's sum (zero for a symmetric format).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct WBlock {
    pub(super) q: [i8; BLOCK],
    pub(super) s: [f32; 2],
    pub(super) m: f32,
}

/// Whether a 32-element block of `dtype` carries a scale per 16-element half.
pub(super) fn halves(dtype: DType) -> bool {
    dtype == DType::Q6K
}

/// Whether a block of `dtype` carries a minimum.
pub(super) fn has_min(dtype: DType) -> bool {
    dtype == DType::Q4K
}

/// The f16 at byte `at` of `b`, widened.
fn f16_at(b: &[u8], at: usize) -> f32 {
    f16::from_le_bytes([b[at], b[at + 1]]).to_f32()
}

/// Q4_K's 6-bit scale and minimum of sub-block `j` from its 12 packed bytes (llama.cpp's
/// `get_scale_min_k4`).
fn q4k_scale_min(sc: &[u8], j: usize) -> (u8, u8) {
    if j < 4 {
        (sc[j] & 63, sc[j + 4] & 63)
    } else {
        (
            (sc[j + 4] & 0xF) | ((sc[j - 4] >> 6) << 4),
            (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4),
        )
    }
}

/// `bytes`, whole blocks of `dtype`, as the 32-element blocks an int8 kernel reads: from the GGUF
/// layouts (llama.cpp's `dequantize_row_*`), element by element, not from the shaders' word-wide
/// unpacking. [`the_weight_decomposition_is_the_host_dequant`] holds it to the host dequant.
pub(super) fn decode(dtype: DType, bytes: &[u8]) -> Vec<WBlock> {
    let (epb, bpb) = infr_gguf::block_layout(dtype);
    assert!(
        bytes.len().is_multiple_of(bpb),
        "{} bytes are not whole {dtype:?} blocks",
        bytes.len()
    );
    let mut out = Vec::with_capacity(bytes.len() / bpb * epb / BLOCK);
    for blk in bytes.chunks(bpb) {
        match dtype {
            DType::Q8_0 => {
                let d = f16_at(blk, 0);
                let q = std::array::from_fn(|j| blk[2 + j] as i8);
                out.push(WBlock {
                    q,
                    s: [d; 2],
                    m: 0.0,
                });
            }
            DType::Q4_0 => {
                let d = f16_at(blk, 0);
                let q = std::array::from_fn(|j| {
                    let byte = blk[2 + j % 16];
                    let nibble = if j < 16 { byte & 0xF } else { byte >> 4 };
                    nibble as i8 - 8
                });
                out.push(WBlock {
                    q,
                    s: [d; 2],
                    m: 0.0,
                });
            }
            DType::Q4K => {
                let (d, dmin) = (f16_at(blk, 0), f16_at(blk, 2));
                let (sc, qs) = (&blk[4..16], &blk[16..144]);
                for j in 0..8 {
                    let (scale, min) = q4k_scale_min(sc, j);
                    let shift = 4 * (j % 2);
                    let q = std::array::from_fn(|e| ((qs[32 * (j / 2) + e] >> shift) & 0xF) as i8);
                    out.push(WBlock {
                        q,
                        s: [d * f32::from(scale); 2],
                        m: dmin * f32::from(min),
                    });
                }
            }
            DType::Q6K => {
                let d = f16_at(blk, 208);
                for b in 0..8 {
                    let (h, part) = (b / 4, b % 4);
                    let ql = &blk[64 * h..64 * h + 64];
                    let qh = &blk[128 + 32 * h..128 + 32 * h + 32];
                    let sc = &blk[192 + 8 * h..192 + 8 * h + 8];
                    let q = std::array::from_fn(|l| {
                        let (low, shift) = match part {
                            0 => (ql[l] & 0xF, 0),
                            1 => (ql[l + 32] & 0xF, 2),
                            2 => (ql[l] >> 4, 4),
                            _ => (ql[l + 32] >> 4, 6),
                        };
                        (low | (((qh[l] >> shift) & 3) << 4)) as i8 - 32
                    });
                    let scale = |i: usize| d * f32::from(sc[i] as i8);
                    out.push(WBlock {
                        q,
                        s: [scale(2 * part), scale(2 * part + 1)],
                        m: 0.0,
                    });
                }
            }
            other => panic!("no int8 case over {other:?} weights"),
        }
    }
    out
}

/// The decades the weights' block scales span.
const W_SCALE_DECADES: f32 = 2.0;

/// The byte offsets of the f16 scales (and the minimum's) in a block of `dtype`.
fn scale_offsets(dtype: DType) -> &'static [usize] {
    match dtype {
        DType::Q8_0 | DType::Q4_0 => &[0],
        DType::Q4K => &[0, 2],
        DType::Q6K => &[208],
        other => panic!("no int8 case over {other:?} weights"),
    }
}

/// A valid weight of `elems` elements of `dtype`: [`infr_testkit::synth_weight`]'s, its f16 scales
/// spread over [`W_SCALE_DECADES`] block by block.
pub(super) fn weight_bytes(dtype: DType, elems: usize, seed: u32) -> Vec<u8> {
    let mut w = infr_testkit::synth_weight(dtype, elems, seed);
    let (_, bpb) = infr_gguf::block_layout(dtype);
    let mut rng = Lcg::new(u64::from(seed) ^ 0x5ca1e);
    for blk in w.chunks_mut(bpb) {
        for &at in scale_offsets(dtype) {
            let v = f16_at(blk, at) * rng.value(true, W_SCALE_DECADES);
            blk[at..at + 2].copy_from_slice(&f16::from_f32(v).to_le_bytes());
        }
    }
    w
}

/// The bytes the kernels may read past a weight's last block: their wide loads take whole
/// 16-byte words from the word the block starts in, so a block ending inside a word reads the
/// rest of it and the next.
const WEIGHT_TAIL: usize = 16;

/// The weight tensor's bytes as uploaded: `prefix` (the weights ahead of the case's, `w_off`
/// elements) then `rows`, zero-padded to whole words plus [`WEIGHT_TAIL`].
pub(super) fn tensor_bytes(prefix: &[u8], rows: &[u8]) -> Vec<u8> {
    let mut v = [prefix, rows].concat();
    v.resize(v.len().next_multiple_of(4) + WEIGHT_TAIL, 0);
    v
}

// ─── the activations and the reference ────────────────────────────────────────────────────────

/// Activations the plain quantizer leaves as they are (the module doc says why): per 32-element
/// block an f16 scale whose block's largest magnitude spans [`X_DECADES`] decades centred on 1,
/// codes uniform in ±127, and one lane at ±127. Row `min(m, 2) − 1` has an all-zero block, whose
/// scale and codes are zero.
fn activations(m: usize, k: usize, seed: u64) -> Vec<f32> {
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
fn quantize_rows(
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
            "the {quant:?} quantizer has no case here (B-S5E-LEFT)"
        ));
    }
    let rows = x
        .chunks(k)
        .map(|row| emulate::quantize(quant, row).map_err(|e| e.to_string()))
        .collect::<Result<_, _>>()?;
    Ok((rows, min))
}

/// One block of one output as the kernel's arithmetic sees it: the activation scale and stored
/// sum, the weight's half scales and minimum, and the exact integer dot of each half.
#[derive(Clone, Copy, Debug)]
pub(super) struct BlockTerm {
    pub(super) da: f32,
    pub(super) sa: f32,
    pub(super) s: [f32; 2],
    pub(super) m: f32,
    pub(super) i: [i32; 2],
}

/// The terms of one output: activation row `q` against the weight row `w`, the minimum taken
/// against the stored block sum as `min` says, or, for a format with no minimum (`None`), not
/// taken at all: those kernels have no minimum term, so a stored sum past f16's range (an
/// infinity) never reaches them.
fn block_terms(q: &Quantized, w: &[WBlock], min: Option<MinSum>) -> Result<Vec<BlockTerm>, String> {
    w.iter()
        .enumerate()
        .map(|(b, wb)| {
            let codes = &q.codes[b * BLOCK..(b + 1) * BLOCK];
            let half = |h: usize| -> i32 {
                (h * 16..(h + 1) * 16)
                    .map(|e| i32::from(codes[e]) * i32::from(wb.q[e]))
                    .sum()
            };
            let sa = match (min, q.min_sum(b)) {
                (None, _) => 0.0,
                (Some(MinSum::Stored), Some(sa)) => sa,
                (min, _) => {
                    return Err(format!(
                        "a weight minimum taken as {min:?}, which no case here models"
                    ))
                }
            };
            Ok(BlockTerm {
                da: q.dact[b],
                sa,
                s: wb.s,
                m: wb.m,
                i: [half(0), half(1)],
            })
        })
        .collect()
}

/// The exact value of an output from its terms, and the magnitudes of its leaves summed: each
/// scaled half of a two-scale format, each scaled block otherwise, and each minimum term.
fn exact_and_mag(terms: &[BlockTerm], two_scales: bool) -> (f64, f64) {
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
fn leaves(dtype: DType, k: usize) -> usize {
    let per_block = if halves(dtype) { 2 } else { 1 } + usize::from(has_min(dtype));
    k / BLOCK * per_block
}

/// The `k` of [`bound::score`] for an output of `leaves` leaves: `γ` of it bounds the rounding
/// (the module doc derives it).
fn bound_k(leaves: usize) -> usize {
    leaves - 1 + INT8_LEAF_MULTIPLIES
}

// ─── the kernels' shapes ──────────────────────────────────────────────────────────────────────

/// How a kernel forms a block's term and adds it to its accumulator, transcribed from the shader
/// (each multiply and add rounded as written, an explicit `fma` rounded once), with one exception
/// that RADV's measured order forces. `I` is the integer dot of the block (the sum of both halves'
/// for a one-scale format), `s` its scale, `m` and `sA` the minimum and the stored sum. The floor
/// is this form ([`Term::form`]); [`candidates`] lists the others a conforming driver may take.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Term {
    /// `acc = (acc + s·dA·I) − m·sA`. The source writes `acc += s·dA·I − m·sA`
    /// (`native_mmv_mrow`'s `f0 * da * float(dp) - f1 * sa`, `native_gemm_mmq_*`'s
    /// `dval * dl * float(qsum) - mm * sval`), but RADV adds the scaled dot to the accumulator
    /// first and takes the minimum term off after, an association the source does not mark
    /// `precise`, as `measure_reduction_orders`' Q4_K classes show. With no minimum (`m = 0`) the
    /// two forms are one.
    ScaledThenMinusMin,
    /// `acc += dA·(s₀·I₀ + s₁·I₁)` (`native_mmv_mrow`'s Q6_K arm).
    HalvesThenScale,
    /// `acc += dA·s₀·I₀; acc += dA·s₁·I₁` (`native_gemm_mmq_q6_k`'s loop over the halves).
    HalvesEachAdded,
    /// `t = fma(I·dA, s, acc); acc = fma(sA, −m, t)` (`native_gemm_dp4a_kq`'s and
    /// `native_gemm_i8cm_kq`'s one-scale arm; a symmetric format's second fma adds zero).
    FmaScaledThenMin,
    /// `dot = fma(I₀, s₀, I₁·s₁); acc = fma(dot, dA, acc)` (their two-scale arm).
    FmaHalves,
}

impl Term {
    /// The form the floor takes this term in.
    pub(super) fn form(self) -> Form {
        match self {
            Term::ScaledThenMinusMin => Form::MinAfter,
            Term::HalvesThenScale => Form::Halves {
                inner: HalfFused::Neither,
                outer_fused: false,
            },
            Term::HalvesEachAdded => Form::EachAdded {
                fused: [false; 2],
                dot_first: false,
            },
            Term::FmaScaledThenMin => Form::FmaMin {
                dot_split: false,
                min_split: false,
            },
            Term::FmaHalves => Form::FmaHalves {
                inner_split: false,
                outer_split: false,
            },
        }
    }
}

/// Which product of `s₀·I₀ + s₁·I₁` a driver fuses into the add.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum HalfFused {
    Neither,
    First,
    Second,
}

/// One evaluation of a block's term a conforming driver may take: how each multiply-add the
/// shader writes rounds, and the reassociations listed. Vulkan lets a driver contract `a·b + c`
/// into an fma or not, and GLSL lets one round an `fma()` outside a `precise` expression as a
/// multiply and an add, or reassociate an expression that is not `precise`; the forms enumerate
/// the contractions, Q4_K's minimum term taken after the scaled dot, and the scaled dot's
/// product taken as `s·(dA·I)`, not every reassociation (`B-S5E-LEFT`). With `x = s·dA`
/// (rounded), `M = m·sA` and the halves' `Iₕ`:
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Form {
    /// `acc + (x·I − M)`, every product rounded: as the one-scale sources write it.
    Written,
    /// `acc + fma(x, I, −M)`.
    WrittenDotFused,
    /// `acc + fma(−m, sA, x·I)`.
    WrittenMinFused,
    /// `(acc + x·I) − M`: the minimum taken after, nothing fused ([`Term::ScaledThenMinusMin`]).
    MinAfter,
    /// `fma(x, I, acc) − M`; with no minimum, the written form's add contracted.
    MinAfterDotFused,
    /// `fma(−m, sA, acc + x·I)`.
    MinAfterMinFused,
    /// `fma(−m, sA, fma(x, I, acc))`.
    MinAfterBothFused,
    /// `acc + (s·(dA·I) − M)`: the written form with the scaled dot's product reassociated.
    WrittenDotFirst,
    /// `(acc + s·(dA·I)) − M`; with no minimum, `acc + s·(dA·I)`.
    MinAfterDotFirst,
    /// `acc + dA·(s₀·I₀ + s₁·I₁)`, with `inner` fused into the halves' add and, where
    /// `outer_fused`, `fma(dA, ·, acc)`.
    Halves { inner: HalfFused, outer_fused: bool },
    /// `acc + (dA·sₕ)·Iₕ` for each half, or `fma(dA·sₕ, Iₕ, acc)` for a half `fused` names; or,
    /// where `dot_first`, `acc + sₕ·(dA·Iₕ)` for each.
    EachAdded { fused: [bool; 2], dot_first: bool },
    /// `t = fma(I·dA, s, acc); acc = fma(sA, −m, t)`, either fma split into a multiply and an add.
    FmaMin { dot_split: bool, min_split: bool },
    /// `fma(fma(I₀, s₀, I₁·s₁), dA, acc)`, either fma split.
    FmaHalves {
        inner_split: bool,
        outer_split: bool,
    },
}

/// `a·b + c` rounded once, or as a multiply then an add where `split`.
fn fma_or_split(a: f32, b: f32, c: f32, split: bool) -> f32 {
    if split {
        a * b + c
    } else {
        a.mul_add(b, c)
    }
}

impl Form {
    /// `acc` plus the block term `t`, as this form rounds it.
    pub(super) fn add(self, acc: f32, t: &BlockTerm) -> f32 {
        let (i0, i1) = (t.i[0] as f32, t.i[1] as f32);
        let i = (t.i[0] + t.i[1]) as f32;
        let x = t.s[0] * t.da;
        let mn = t.m * t.sa;
        match self {
            Form::Written => acc + (x * i - mn),
            Form::WrittenDotFused => acc + x.mul_add(i, -mn),
            Form::WrittenMinFused => acc + (-t.m).mul_add(t.sa, x * i),
            Form::MinAfter => (acc + x * i) - mn,
            Form::MinAfterDotFused => x.mul_add(i, acc) - mn,
            Form::MinAfterMinFused => (-t.m).mul_add(t.sa, acc + x * i),
            Form::MinAfterBothFused => (-t.m).mul_add(t.sa, x.mul_add(i, acc)),
            Form::WrittenDotFirst => acc + (t.s[0] * (t.da * i) - mn),
            Form::MinAfterDotFirst => (acc + t.s[0] * (t.da * i)) - mn,
            Form::Halves { inner, outer_fused } => {
                let halves = match inner {
                    HalfFused::Neither => t.s[0] * i0 + t.s[1] * i1,
                    HalfFused::First => t.s[0].mul_add(i0, t.s[1] * i1),
                    HalfFused::Second => t.s[1].mul_add(i1, t.s[0] * i0),
                };
                if outer_fused {
                    t.da.mul_add(halves, acc)
                } else {
                    acc + t.da * halves
                }
            }
            Form::EachAdded { fused, dot_first } => [0, 1].into_iter().fold(acc, |acc, h| {
                let ih = t.i[h] as f32;
                if dot_first {
                    acc + t.s[h] * (t.da * ih)
                } else if fused[h] {
                    (t.da * t.s[h]).mul_add(ih, acc)
                } else {
                    acc + (t.da * t.s[h]) * ih
                }
            }),
            Form::FmaMin {
                dot_split,
                min_split,
            } => {
                let acc = fma_or_split(i * t.da, t.s[0], acc, dot_split);
                fma_or_split(t.sa, -t.m, acc, min_split)
            }
            Form::FmaHalves {
                inner_split,
                outer_split,
            } => {
                let dot = fma_or_split(i0, t.s[0], i1 * t.s[1], inner_split);
                fma_or_split(dot, t.da, acc, outer_split)
            }
        }
    }
}

/// The forms of Q4_K's one-scale term with its minimum, the adopted [`Form::MinAfter`] first.
const MIN_FORMS: [(&str, Form); 9] = [
    ("min after", Form::MinAfter),
    (WRITTEN, Form::Written),
    ("as written, dot fused", Form::WrittenDotFused),
    ("as written, min fused", Form::WrittenMinFused),
    ("min after, dot fused", Form::MinAfterDotFused),
    ("min after, min fused", Form::MinAfterMinFused),
    ("min after, both fused", Form::MinAfterBothFused),
    (
        "as written, dot product reassociated",
        Form::WrittenDotFirst,
    ),
    (
        "min after, dot product reassociated",
        Form::MinAfterDotFirst,
    ),
];

/// A symmetric format's one-scale term (`m = 0`): as written, its add contracted, or its product
/// reassociated.
const SCALED_FORMS: [(&str, Form); 3] = [
    (WRITTEN, Form::MinAfter),
    (FUSED, Form::MinAfterDotFused),
    ("dot product reassociated", Form::MinAfterDotFirst),
];

const HALVES_FORMS: [(&str, Form); 6] = [
    (
        WRITTEN,
        Form::Halves {
            inner: HalfFused::Neither,
            outer_fused: false,
        },
    ),
    (
        "first half fused",
        Form::Halves {
            inner: HalfFused::First,
            outer_fused: false,
        },
    ),
    (
        "second half fused",
        Form::Halves {
            inner: HalfFused::Second,
            outer_fused: false,
        },
    ),
    (
        "outer fused",
        Form::Halves {
            inner: HalfFused::Neither,
            outer_fused: true,
        },
    ),
    (
        "outer and first half fused",
        Form::Halves {
            inner: HalfFused::First,
            outer_fused: true,
        },
    ),
    (
        "outer and second half fused",
        Form::Halves {
            inner: HalfFused::Second,
            outer_fused: true,
        },
    ),
];

const fn each_added(fused: [bool; 2], dot_first: bool) -> Form {
    Form::EachAdded { fused, dot_first }
}

const EACH_ADDED_FORMS: [(&str, Form); 5] = [
    (WRITTEN, each_added([false; 2], false)),
    (FUSED, each_added([true; 2], false)),
    ("first half fused", each_added([true, false], false)),
    ("second half fused", each_added([false, true], false)),
    ("dot product reassociated", each_added([false; 2], true)),
];

const FMA_MIN_FORMS: [(&str, Form); 4] = [
    (
        WRITTEN,
        Form::FmaMin {
            dot_split: false,
            min_split: false,
        },
    ),
    (
        "dot fma split",
        Form::FmaMin {
            dot_split: true,
            min_split: false,
        },
    ),
    (
        "min fma split",
        Form::FmaMin {
            dot_split: false,
            min_split: true,
        },
    ),
    (
        "both fmas split",
        Form::FmaMin {
            dot_split: true,
            min_split: true,
        },
    ),
];

/// A symmetric format's fma term: its second fma adds zero, so only the first can round apart.
const FMA_SCALED_FORMS: [(&str, Form); 2] = [FMA_MIN_FORMS[0], FMA_MIN_FORMS[1]];

const FMA_HALVES_FORMS: [(&str, Form); 4] = [
    (
        WRITTEN,
        Form::FmaHalves {
            inner_split: false,
            outer_split: false,
        },
    ),
    (
        "inner fma split",
        Form::FmaHalves {
            inner_split: true,
            outer_split: false,
        },
    ),
    (
        "outer fma split",
        Form::FmaHalves {
            inner_split: false,
            outer_split: true,
        },
    ),
    (
        "both fmas split",
        Form::FmaHalves {
            inner_split: true,
            outer_split: true,
        },
    ),
];

/// The enumerated forms of `term` over a format with a minimum (`min`) or not ([`Form`] says
/// which reassociations are among them), by name, the adopted one ([`Term::form`]) first. The
/// lanes are not varied: a subgroup add's order is the driver's too, and the floor keeps RADV's
/// ([`Lanes`], `B-S5E-LEFT`).
pub(super) fn candidates(term: Term, min: bool) -> &'static [(&'static str, Form)] {
    let forms: &[(&str, Form)] = match (term, min) {
        (Term::ScaledThenMinusMin, true) => &MIN_FORMS,
        (Term::ScaledThenMinusMin, false) => &SCALED_FORMS,
        (Term::HalvesThenScale, _) => &HALVES_FORMS,
        (Term::HalvesEachAdded, _) => &EACH_ADDED_FORMS,
        (Term::FmaScaledThenMin, true) => &FMA_MIN_FORMS,
        (Term::FmaScaledThenMin, false) => &FMA_SCALED_FORMS,
        (Term::FmaHalves, _) => &FMA_HALVES_FORMS,
    };
    debug_assert_eq!(forms[0].1, term.form(), "{term:?}: the adopted form leads");
    forms
}

/// How a kernel spreads an output's blocks over its threads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Lanes {
    /// One thread adds every block in order (the tiled GEMMs: each thread owns its outputs).
    Sequential,
    /// `n` lanes, lane `l` adding blocks `l, l + n, ..` in order from zero, then the lanes summed
    /// by a subgroup add, which RADV combines as [`adjacent_tree`] (`native_mmv_mrow`: 16 lanes per
    /// output in the four-output `-DOUTS4` build, `subgroupClusteredAdd(.., 16)`; 64 in the
    /// two-output build, a `subgroupAdd` per subgroup and the subgroups' partials added in order,
    /// which for 32- or 64-wide subgroups is the same tree over 64).
    Strided(usize),
}

/// The reduction order of an int8 kernel: how each block's term is formed and added, and over how
/// many lanes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Int8Order {
    pub(super) lanes: Lanes,
    pub(super) term: Term,
}

/// The order of the int8 kernel `stem`, from its shader. A stem with no entry panics, so a case for
/// a new kernel cannot run with a guessed class.
pub(super) fn int8_order_of(stem: &str) -> Int8Order {
    let order = |lanes, term| Int8Order { lanes, term };
    let (seq, o4, two) = (Lanes::Sequential, Lanes::Strided(16), Lanes::Strided(64));
    match stem {
        "native_mmv_mrow_q4_0_o4_m4"
        | "native_mmv_mrow_q4_0_o4"
        | "native_mmv_mrow_q8_0_o4_m4"
        | "native_mmv_mrow_q8_0_o4"
        | "native_mmv_mrow_q4k_o4_m4_packed_meta"
        | "native_mmv_mrow_q4k_o4_packed_meta" => order(o4, Term::ScaledThenMinusMin),
        "native_mmv_mrow_q4_0_m4"
        | "native_mmv_mrow_q4_0"
        | "native_mmv_mrow_q8_0_m4"
        | "native_mmv_mrow_q8_0"
        | "native_mmv_mrow_q4k_m4"
        | "native_mmv_mrow_q4k" => order(two, Term::ScaledThenMinusMin),
        "native_mmv_mrow_q6k_o4_m4" | "native_mmv_mrow_q6k_o4" => order(o4, Term::HalvesThenScale),
        "native_mmv_mrow_q6k_m4" | "native_mmv_mrow_q6k" => order(two, Term::HalvesThenScale),
        "native_gemm_mmq_q4_0" | "native_gemm_mmq_q8_0" | "native_gemm_mmq_q4k_streamed" => {
            order(seq, Term::ScaledThenMinusMin)
        }
        "native_gemm_mmq_q6k_streamed" => order(seq, Term::HalvesEachAdded),
        "native_gemm_dp4a_q4k"
        | "native_gemm_i8cm_q4_0_m"
        | "native_gemm_i8cm_q4_0_l"
        | "native_gemm_i8cm_q8_0_m"
        | "native_gemm_i8cm_q8_0_l"
        | "native_gemm_i8cm_q4k_m"
        | "native_gemm_i8cm_q4k_l" => order(seq, Term::FmaScaledThenMin),
        "native_gemm_dp4a_q6k" | "native_gemm_i8cm_q6k_m" | "native_gemm_i8cm_q6k_l" => {
            order(seq, Term::FmaHalves)
        }
        other => panic!("no int8 reduction order for `{other}`: read its shader and add it"),
    }
}

/// The f32 value of one output from its block terms in `order`.
fn int8_dot_in_order(order: Int8Order, terms: &[BlockTerm]) -> f32 {
    int8_dot_in_form(order.lanes, order.term.form(), terms)
}

/// The f32 value of one output from its block terms over `lanes`, each term added in `form`.
fn int8_dot_in_form(lanes: Lanes, form: Form, terms: &[BlockTerm]) -> f32 {
    let lane = |blocks: &mut dyn Iterator<Item = &BlockTerm>| {
        blocks.fold(0.0f32, |acc, t| form.add(acc, t))
    };
    match lanes {
        Lanes::Sequential => lane(&mut terms.iter()),
        Lanes::Strided(n) => adjacent_tree(
            (0..n)
                .map(|l| lane(&mut terms.iter().skip(l).step_by(n)))
                .collect(),
        ),
    }
}

/// A case's reference and floor: each output's exact value and leaf magnitude, the host f32 value
/// in `order`, the host values in every enumerated form of its term ([`candidates`], the adopted
/// one first), and the bound's `k`.
pub(super) struct Evaluated {
    pub(super) want: Vec<f64>,
    pub(super) mag: Vec<f64>,
    pub(super) host: Vec<f32>,
    pub(super) floors: Floors,
    pub(super) bound_k: usize,
}

impl Evaluated {
    /// The RMS ratio the host values `host` score against this reference and bound.
    pub(super) fn rms_of(&self, host: &[f32]) -> f64 {
        bound::score(host, &self.want, &self.mag, self.bound_k, &|_| 0.0).rms_ratio
    }

    /// Whether every enumerated form keeps its RMS within `RMS_MULTIPLE` times the adopted
    /// floor's, and the ratios ([`conforming_floors`]).
    pub(super) fn conforming(&self) -> (String, Option<String>) {
        conforming_floors(&self.floors, self.floors[0].0, &|h| self.rms_of(h))
    }
}

/// [`Evaluated`] for activations `x` (`m × k`) against the decoded weight `w` (`n` rows of `k`)
/// of `dtype`, under the dispatch's descriptor `prec`.
pub(super) fn evaluate(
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

// ─── the cases ────────────────────────────────────────────────────────────────────────────────

/// Pinned for the GEMV family: the int8 tier for every format and weight size, the four-output
/// build below [`MMV_O4_MAX_IN_F`] inputs and the two-output one from there on every device (the
/// integrated default takes the four-output build at every width), Q4_K's packed-header twin, the
/// separate quantizer and no fp32 K-quant GEMV ahead of the int8 tier.
pub(super) const MMV_TUNE: &[(&str, &str)] = &[
    ("mmv_mw.decode_int8", "true"),
    ("mmv_mrow.prefill_int8", "true"),
    ("mmv_mw.min_elems", "0"),
    ("mmv_mrow.min_elems", "0"),
    ("mmv_mrow.min_m", "3"),
    ("mmv_mrow.o4_max_in_f", "2048"),
    ("mmv_mrow.o4_all_widths", "false"),
    ("mmv_mrow.q4k_packed_meta", "true"),
    ("mmv_mw.fuse_quant", "false"),
    ("gemv.kq_fma", "false"),
    ("gemv.kq_warp", "false"),
];

/// The input width from which [`MMV_TUNE`] takes the two-output build: its pinned
/// `mmv_mrow.o4_max_in_f`, which [`the_pinned_gemv_width_is_the_one_the_stems_assume`] holds to it.
const MMV_O4_MAX_IN_F: usize = 2048;

/// Output columns of the GEMV cases: odd, so the last workgroup of either build has a tail.
pub(super) const MMV_N: usize = 129;

/// Pinned for the dense `mmq` family: the 64×64 tile for every row count, one code per activation.
const MMQ_TUNE: &[(&str, &str)] = &[
    ("gemm.dp4a_kq", "false"),
    ("gemm.mmq_lo", "false"),
    ("gemm.mmq_wide", "off"),
    ("gemm.kq_fma", "false"),
];

/// Pinned for the dp4a K-quant family: that GEMM past 64 rows, one code per activation.
const DP4A_TUNE: &[(&str, &str)] = &[
    ("gemm.dp4a_kq", "true"),
    ("gemm.dp4a_kq_min_rows", "64"),
    ("gemm.mmq_lo", "false"),
    ("gemm.kq_fma", "false"),
];

/// Pinned for the int8 coopmat family: the K-quant int8 coopmat GEMM on (the Q8_0 measurement
/// kernel off, so Q8_0 takes it too), at the tile the device's fill rule picks.
const I8CM_TUNE: &[(&str, &str)] = &[
    ("gemm_i8cm_kq.enabled", "true"),
    ("gemm.i8_coopmat_q8", "false"),
];

/// [`I8CM_TUNE`] with the large tile taken at any fill.
const I8CM_L_TUNE: &[(&str, &str)] = &[
    ("gemm_i8cm_kq.enabled", "true"),
    ("gemm.i8_coopmat_q8", "false"),
    ("gemm_i8cm_kq.l_fill_per_cu", "0"),
];

/// One int8 Linear and the kernel it must dispatch.
#[derive(Clone, Copy, Debug)]
struct Int8Case {
    family: &'static str,
    dtype: DType,
    m: usize,
    k: usize,
    n: usize,
    no_coopmat: bool,
    tune: &'static [(&'static str, &'static str)],
    stem: &'static str,
}

impl Int8Case {
    /// The case's weight starts one block of its format into the tensor, so its blocks sit where a
    /// slice of a larger weight puts them: a Q4_0 or Q8_0 block, and a Q6_K superblock, on a
    /// 2-mod-4 byte boundary.
    fn w_off(&self) -> usize {
        infr_gguf::block_layout(self.dtype).0
    }

    fn linear(&self) -> LinearRun {
        LinearRun {
            dtype: self.dtype,
            m: self.m,
            k: self.k,
            n: self.n,
            w_off: self.w_off(),
            no_coopmat: self.no_coopmat,
            tune: self.tune,
        }
    }

    fn label(&self) -> String {
        format!("{:?} m={} k={} n={}", self.dtype, self.m, self.k, self.n)
    }

    /// The case's inputs: the activations, the weight tensor's bytes and the case's weight rows
    /// decoded.
    fn inputs(&self) -> (Vec<f32>, Vec<u8>, Vec<WBlock>) {
        let seed = (self.m * 131 + self.k * 7 + self.n) as u64 ^ ((self.dtype as u64) << 32);
        let x = activations(self.m, self.k, seed);
        let prefix = weight_bytes(self.dtype, self.w_off(), seed as u32 ^ 0xbad0);
        let rows = weight_bytes(self.dtype, self.n * self.k, seed as u32 ^ 0x5eed);
        (x, tensor_bytes(&prefix, &rows), decode(self.dtype, &rows))
    }
}

/// The GEMV stem a case of `dtype` over `k` inputs and `m` rows dispatches under [`MMV_TUNE`]:
/// the four-output build below [`MMV_O4_MAX_IN_F`], the row-capped `_m4` build up to 4 rows.
pub(super) fn mmv_stem(dtype: DType, k: usize, m: usize) -> &'static str {
    match (dtype, k < MMV_O4_MAX_IN_F, m <= 4) {
        (DType::Q4_0, true, true) => "native_mmv_mrow_q4_0_o4_m4",
        (DType::Q4_0, true, false) => "native_mmv_mrow_q4_0_o4",
        (DType::Q4_0, false, true) => "native_mmv_mrow_q4_0_m4",
        (DType::Q4_0, false, false) => "native_mmv_mrow_q4_0",
        (DType::Q8_0, true, true) => "native_mmv_mrow_q8_0_o4_m4",
        (DType::Q8_0, true, false) => "native_mmv_mrow_q8_0_o4",
        (DType::Q8_0, false, true) => "native_mmv_mrow_q8_0_m4",
        (DType::Q8_0, false, false) => "native_mmv_mrow_q8_0",
        (DType::Q4K, true, true) => "native_mmv_mrow_q4k_o4_m4_packed_meta",
        (DType::Q4K, true, false) => "native_mmv_mrow_q4k_o4_packed_meta",
        (DType::Q4K, false, true) => "native_mmv_mrow_q4k_m4",
        (DType::Q4K, false, false) => "native_mmv_mrow_q4k",
        (DType::Q6K, true, true) => "native_mmv_mrow_q6k_o4_m4",
        (DType::Q6K, true, false) => "native_mmv_mrow_q6k_o4",
        (DType::Q6K, false, true) => "native_mmv_mrow_q6k_m4",
        (DType::Q6K, false, false) => "native_mmv_mrow_q6k",
        (other, ..) => panic!("no int8 GEMV case over {other:?} weights"),
    }
}

/// Every case of the family `id`. The tiled GEMMs' cases take a partial last token tile and more
/// than one weight-row tile, which the asserts below hold the shapes to.
fn cases_of(id: &'static str) -> Vec<Int8Case> {
    let case = |dtype, (m, k), n, no_coopmat, tune, stem| Int8Case {
        family: id,
        dtype,
        m,
        k,
        n,
        no_coopmat,
        tune,
        stem,
    };
    let mut out = Vec::new();
    match id {
        "int8_mmv" => {
            // The decode row, the narrow and the eight-row multi-row bands, at both builds; the
            // four-output build at a width where each lane loops over several blocks, and the
            // two-output one at the first width that takes it.
            let shapes = [
                (1, 512),
                (3, 1536),
                (4, 512),
                (8, 512),
                (1, MMV_O4_MAX_IN_F),
                (1, LONG_K),
                (8, LONG_K),
            ];
            for dtype in FORMATS {
                for (m, k) in shapes {
                    let stem = mmv_stem(dtype, k, m);
                    out.push(case(dtype, (m, k), MMV_N, false, MMV_TUNE, stem));
                }
            }
        }
        "int8_mmq" => {
            // A whole row tile, a ragged one, and the long dot product.
            for dtype in FORMATS {
                let stem = match dtype {
                    DType::Q4_0 => "native_gemm_mmq_q4_0",
                    DType::Q8_0 => "native_gemm_mmq_q8_0",
                    DType::Q4K => "native_gemm_mmq_q4k_streamed",
                    _ => "native_gemm_mmq_q6k_streamed",
                };
                for shape in [(64, 512), (130, 512), (64, LONG_K)] {
                    out.push(case(dtype, shape, N, true, MMQ_TUNE, stem));
                }
            }
        }
        "int8_dp4a" => {
            // Past one token tile, ragged, and the long dot product.
            let tile = crate::gemm::DP4A_KQ_TILE;
            assert!(N > tile.rows && N.is_multiple_of(tile.rows));
            for (dtype, stem) in [
                (DType::Q4K, "native_gemm_dp4a_q4k"),
                (DType::Q6K, "native_gemm_dp4a_q6k"),
            ] {
                for shape in [(130, 512), (200, 512), (130, LONG_K)] {
                    assert!(shape.0 > tile.tokens && !shape.0.is_multiple_of(tile.tokens));
                    out.push(case(dtype, shape, N, true, DP4A_TUNE, stem));
                }
            }
        }
        "int8_i8cm" => {
            use crate::gemm::I8cmTile;
            // The large tile's case takes two of its weight-row tiles.
            let l_n = 2 * I8cmTile::L.rows();
            assert!(N > I8cmTile::M.rows() && N.is_multiple_of(I8cmTile::M.rows()));
            let ragged =
                |m: usize, tile: I8cmTile| m > tile.tokens() && !m.is_multiple_of(tile.tokens());
            for dtype in FORMATS {
                let (m_tile, l_tile) = match dtype {
                    DType::Q4_0 => ("native_gemm_i8cm_q4_0_m", "native_gemm_i8cm_q4_0_l"),
                    DType::Q8_0 => ("native_gemm_i8cm_q8_0_m", "native_gemm_i8cm_q8_0_l"),
                    DType::Q4K => ("native_gemm_i8cm_q4k_m", "native_gemm_i8cm_q4k_l"),
                    _ => ("native_gemm_i8cm_q6k_m", "native_gemm_i8cm_q6k_l"),
                };
                for shape in [(64, 512), (130, 512), (64, LONG_K)] {
                    out.push(case(dtype, shape, N, false, I8CM_TUNE, m_tile));
                }
                assert!(ragged(130, I8cmTile::M) && ragged(130, I8cmTile::L));
                out.push(case(dtype, (130, 512), l_n, false, I8CM_L_TUNE, l_tile));
            }
        }
        other => panic!("{other} is not an int8 case id"),
    }
    out
}

/// Why the device that ran `probe` (a run of the family `id`'s first case) cannot reach the
/// family's tier, or `None` where it can.
fn unreachable_reason(id: &str, probe: &Run) -> Option<&'static str> {
    match id {
        "int8_i8cm" if !probe.coopmat => {
            Some("no f16 cooperative matrices, so no coopmat GEMM tier to take it")
        }
        "int8_i8cm" if !probe.i8cm_kq => Some(
            "the int8 coopmat GEMM is not armed (no int8 cooperative matrix, or an accumulator \
             layout the probe did not recognise)",
        ),
        "int8_i8cm" if probe.tags.iter().any(|t| t.kernel.ends_with("_gfx12")) => Some(
            "the device takes the RDNA4 (`_gfx12`) builds, which have no case yet (B-S5E-LEFT)",
        ),
        "int8_i8cm" => None,
        _ if !probe.i8_dot => Some("no accelerated packed int8 dot"),
        _ => None,
    }
}

/// What [`score_run`] found: the score against the adopted floor, the floor's order, and the
/// enumerated forms' check ([`Evaluated::conforming`]): its note and its failure, if any.
struct Scored {
    score: Score,
    order: Int8Order,
    others: String,
    fail: Option<String>,
}

/// A run's output against the reference its tag's descriptor defines, unjudged: the dispatch, the
/// bound and the RMS against the case's floor, and every enumerated form's RMS against the floor's.
/// `x` is the activations the reference is of, which a planted fault keeps while the run took
/// altered ones.
fn score_run(case: &Int8Case, run: &Run, x: &[f32], w: &[WBlock]) -> Result<Scored, String> {
    let (prec, row) = check_dispatch(&run.tags, case.stem)?;
    if !row.narrow.is_empty() {
        return Err(format!(
            "`{}` stores {:?}, which no int8 case models",
            case.stem, row.narrow
        ));
    }
    let order = int8_order_of(case.stem);
    let e = evaluate(&prec, order, case.dtype, x, w, (case.m, case.k, case.n))?;
    let score =
        bound::score(&run.got, &e.want, &e.mag, e.bound_k, &|_| 0.0).with_floor(e.rms_of(&e.host));
    let (others, fail) = e.conforming();
    Ok(Scored {
        score,
        order,
        others,
        fail,
    })
}

/// Run every case of the family `id` on this device and hold each to its bound. A family the
/// device cannot reach is printed as skipped, with why.
fn run_int8_family(id: &'static str) {
    let cases = cases_of(id);
    let mut device = String::new();
    let mut failures = Vec::new();
    let (mut worst, mut worst_rms) = (0.0f64, 0.0f64);
    for (i, case) in cases.iter().enumerate() {
        let (x, w_bytes, w) = case.inputs();
        let r = run_linear(&case.linear(), &x, &w_bytes);
        // The first case's run says whether the device reaches the family at all.
        if i == 0 {
            let Some(r) = &r else {
                say!("SKIPPED {id}: no Vulkan device");
                return;
            };
            if let Some(why) = unreachable_reason(id, r) {
                say!("SKIPPED {id} on {}: {why}", r.device);
                return;
            }
            device.clone_from(&r.device);
        }
        let Some(r) = r else {
            panic!("{id}: no device opened for `{}`", case.label());
        };
        match score_run(case, &r, &x, &w) {
            Ok(Scored {
                score,
                order,
                others,
                fail,
            }) => {
                let verdict = score.verdict().and_then(|()| fail.map_or(Ok(()), Err));
                say!(
                    "{id} {:<24} {:<40} {} {score}; floor order {order:?}; {others}",
                    case.label(),
                    case.stem,
                    if verdict.is_ok() { "PASS" } else { "FAIL" }
                );
                worst = worst.max(score.worst_ratio);
                worst_rms = worst_rms.max(score.rms_over_floor());
                if let Err(why) = verdict {
                    failures.push(format!("{}: {why}", case.label()));
                }
            }
            Err(why) => failures.push(format!("{}: {why}", case.label())),
        }
    }
    say!(
        "RAN {id} on {}: {} cases, worst ratio to the bound {worst:.4}, \
         worst RMS over its floor {worst_rms:.3}",
        device,
        cases.len()
    );
    assert!(failures.is_empty(), "{id}:\n{}", failures.join("\n"));
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn int8_mmv_matches_its_emulation() {
    run_int8_family("int8_mmv");
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn int8_mmq_matches_its_emulation() {
    run_int8_family("int8_mmq");
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn int8_dp4a_matches_its_emulation() {
    run_int8_family("int8_dp4a");
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn int8_i8cm_matches_its_emulation() {
    run_int8_family("int8_i8cm");
}

// ─── planted faults ───────────────────────────────────────────────────────────────────────────

/// The case the planted faults alter: the dense `mmq` GEMM over Q4_K (a format with a minimum, so
/// the stored block sum is read too), which every device with a packed int8 dot runs.
const PLANTED: Int8Case = Int8Case {
    family: "int8_mmq",
    dtype: DType::Q4K,
    m: 64,
    k: 512,
    n: N,
    no_coopmat: true,
    tune: MMQ_TUNE,
    stem: "native_gemm_mmq_q4k_streamed",
};

/// The block whose activation scale the planted wrong scale replaces with the next block's.
const PLANTED_BLOCK: usize = 3;

/// Run `altered` (activations made from [`PLANTED`]'s by a fault) and check the output exceeds
/// the bound of the reference of the unaltered activations, and passes against that of the
/// altered ones, so the fault is all that differs. `None` where no device opens.
fn planted_fault(what: &str, alter: impl Fn(&[f32], &Quantized) -> Vec<f32>) -> Option<()> {
    let (x, w_bytes, w) = PLANTED.inputs();
    let k = PLANTED.k;
    let altered: Vec<f32> = x
        .chunks(k)
        .zip(
            quantize_rows(&crate::precision::int8(Q8_PLAIN), &x, k)
                .unwrap()
                .0,
        )
        .flat_map(|(row, q)| alter(row, &q))
        .collect();
    let r = run_linear(&PLANTED.linear(), &altered, &w_bytes)?;
    if let Some(why) = unreachable_reason(PLANTED.family, &r) {
        say!("SKIPPED the planted {what} on {}: {why}", r.device);
        return Some(());
    }
    let caught = score_run(&PLANTED, &r, &x, &w)
        .unwrap_or_else(|why| panic!("the planted {what}: {why}"))
        .score;
    say!("planted {what}, against the unaltered reference: {caught}");
    let err = caught
        .verdict()
        .expect_err("the planted fault must fail its case");
    assert!(
        err.contains("its bound"),
        "caught by the bound itself: {err}"
    );
    let clean = score_run(&PLANTED, &r, &altered, &w).unwrap().score;
    say!("planted {what}, against the reference of what it ran on: {clean}");
    clean
        .verdict()
        .expect("the same output is right for the activations it ran on");
    Some(())
}

/// Block [`PLANTED_BLOCK`] takes its own codes at the next block's scale, which the quantizer
/// gives back exactly, since the block holds a code of 127. That stands in for a GEMM reading the
/// scale from the next block's slot (an index off by one), but is not the same fault: planted in
/// the activations, the wrong scale moves the block's stored sum too, so the whole block term,
/// minimum included, takes it. A shader reading the wrong `dact` would scale only the dot term and
/// leave `m·sA`, and where those two terms cancel, its error is the larger; this plant is the
/// weaker test of the two.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn a_planted_wrong_activation_scale_exceeds_the_bound() {
    let ran = planted_fault("wrong activation scale", |row, q| {
        let mut row = row.to_vec();
        let b = PLANTED_BLOCK;
        let codes = &q.codes[b * BLOCK..(b + 1) * BLOCK];
        for (v, &c) in row[b * BLOCK..(b + 1) * BLOCK].iter_mut().zip(codes) {
            *v = f32::from(c) * q.dact[b + 1];
        }
        row
    });
    if ran.is_none() {
        say!("SKIPPED the planted wrong activation scale: no Vulkan device");
    }
}

/// A GEMM that takes the weight's first two blocks in the other order pairs each with the other's
/// activations: what the real kernel computes on activations whose first two blocks are swapped.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn a_planted_swapped_block_order_exceeds_the_bound() {
    let ran = planted_fault("swapped block order", |row, _| {
        let mut row = row.to_vec();
        let (first, rest) = row.split_at_mut(BLOCK);
        first.swap_with_slice(&mut rest[..BLOCK]);
        row
    });
    if ran.is_none() {
        say!("SKIPPED the planted swapped block order: no Vulkan device");
    }
}

// ─── the two-pass mmq arm's tag ───────────────────────────────────────────────────────────────

/// Pinned for the dense `mmq` tile on two codes per activation (`gemm.mmq_lo`, which the Intel Xe1
/// rows turn on): a format with no `-DACT_LO` build takes it as the plain GEMM run once per code.
const MMQ_TWO_PASS_TUNE: &[(&str, &str)] = &[
    ("gemm.dp4a_kq", "false"),
    ("gemm.mmq_lo", "true"),
    ("gemm.mmq_wide", "off"),
    ("gemm.kq_fma", "false"),
];

/// The two-pass arm of `gemm.mmq_lo` (the plain `mmq` GEMM run on each code of `quant_q8_lo`'s
/// output, the second pass added scaled) declares the two-code quantizer it reads, so the precision
/// report finds the dispatch consistent with its inputs. Q4_0 has no `-DACT_LO` build, so it takes
/// the arm.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn the_two_pass_mmq_declares_the_two_code_quantizer() {
    let case = Int8Case {
        family: "int8_mmq",
        dtype: DType::Q4_0,
        m: 64,
        k: 512,
        n: N,
        no_coopmat: true,
        tune: MMQ_TWO_PASS_TUNE,
        stem: "native_gemm_mmq_q4_0",
    };
    assert!(
        crate::gemm::native_gemm_mmq_lo_spv(case.dtype).is_none(),
        "{:?} has a fused two-code build, so it does not take the two-pass arm",
        case.dtype
    );
    let (x, w_bytes, _) = case.inputs();
    // `run_linear` asserts the run left no inconsistent dispatch.
    let Some(r) = run_linear(&case.linear(), &x, &w_bytes) else {
        say!("SKIPPED the two-pass mmq tag: no Vulkan device");
        return;
    };
    if let Some(why) = unreachable_reason(case.family, &r) {
        say!("SKIPPED the two-pass mmq tag on {}: {why}", r.device);
        return;
    }
    let (prec, _) = check_dispatch(&r.tags, case.stem)
        .unwrap_or_else(|why| panic!("the two-pass mmq run: {why}"));
    assert!(
        r.tags.iter().any(|t| t.kernel == "quant_q8_lo"),
        "the run did not quantize to two codes: {:?}",
        r.tags.iter().map(|t| t.kernel).collect::<Vec<_>>()
    );
    assert_eq!(prec, crate::precision::int8(crate::precision::Q8_TWO_CODE));
    say!(
        "the two-pass mmq on {} declares {prec:?}, consistent with its quantizer",
        r.device
    );
}

// ─── the order model against the GPU ──────────────────────────────────────────────────────────

/// The activation scale of the measurement's two large blocks: a block term of `127` times it
/// times the weight's largest code (and, for Q4_K, [`EXACT_Q4K_BIG_SCALE`]) is past 2^25, where an
/// f32's step is 4, so the small terms added to it round.
const EXACT_BIG_SCALE: f32 = 8192.0;

/// The two blocks of each row whose terms are large and of opposite sign.
const EXACT_BIG_BLOCKS: [usize; 2] = [0, 5];

/// The Q4_K sub-block scale of [`EXACT_BIG_BLOCKS`]: its codes reach only 15, so the large terms
/// need it to pass 2^25.
const EXACT_Q4K_BIG_SCALE: u8 = 4;

/// A Q6_K superblock with `d = 1` and every scale 1, holding the codes `q` (−32..=31).
fn encode_q6k(q: &[i8]) -> Vec<u8> {
    assert_eq!(q.len(), 256);
    let mut b = vec![0u8; 210];
    for h in 0..2 {
        for l in 0..32 {
            let v = |part: usize| (i32::from(q[128 * h + 32 * part + l]) + 32) as u8;
            let (v0, v1, v2, v3) = (v(0), v(1), v(2), v(3));
            b[64 * h + l] = (v0 & 0xF) | ((v2 & 0xF) << 4);
            b[64 * h + l + 32] = (v1 & 0xF) | ((v3 & 0xF) << 4);
            b[128 + 32 * h + l] =
                (v0 >> 4) | ((v1 >> 4) << 2) | ((v2 >> 4) << 4) | ((v3 >> 4) << 6);
        }
    }
    b[192..208].fill(1);
    b[208..210].copy_from_slice(&f16::ONE.to_le_bytes());
    b
}

/// A Q4_K superblock with `d = dmin = 1`, holding the codes `q` (0..=15) and, per sub-block, the
/// scale `sc` and minimum `mn` (each under 16, so every packed field holds it whole).
fn encode_q4k(q: &[i8], sc: &[u8], mn: &[u8]) -> Vec<u8> {
    assert_eq!((q.len(), sc.len(), mn.len()), (256, 8, 8));
    assert!(sc.iter().chain(mn).all(|&v| v < 16) && q.iter().all(|&c| (0..16).contains(&c)));
    let mut b = vec![0u8; 144];
    b[0..2].copy_from_slice(&f16::ONE.to_le_bytes());
    b[2..4].copy_from_slice(&f16::ONE.to_le_bytes());
    for j in 0..4 {
        b[4 + j] = sc[j];
        b[8 + j] = mn[j];
        b[12 + j] = sc[4 + j] | (mn[4 + j] << 4);
    }
    for j in 0..8 {
        for e in 0..BLOCK {
            b[16 + 32 * (j / 2) + e] |= (q[32 * j + e] as u8) << (4 * (j % 2));
        }
    }
    b
}

/// `q`, whole blocks of codes, as a weight of `dtype` whose every scale is exact: 1 for Q8_0 and
/// Q6_K; for Q4_K, `d = dmin = 1` and each block's `(sc, mn)` from `scale_min` (its index in `q`'s
/// blocks).
fn encode_exact(dtype: DType, q: &[i8], scale_min: impl Fn(usize) -> (u8, u8)) -> Vec<u8> {
    match dtype {
        DType::Q8_0 => q
            .chunks(BLOCK)
            .flat_map(|c| {
                f16::ONE
                    .to_le_bytes()
                    .into_iter()
                    .chain(c.iter().map(|&v| v as u8))
            })
            .collect(),
        DType::Q6K => q.chunks(256).flat_map(encode_q6k).collect(),
        DType::Q4K => q
            .chunks(256)
            .enumerate()
            .flat_map(|(sb, c)| {
                let (sc, mn): (Vec<u8>, Vec<u8>) = (0..8).map(|j| scale_min(8 * sb + j)).unzip();
                encode_q4k(c, &sc, &mn)
            })
            .collect(),
        other => panic!("no exact encoding of {other:?}"),
    }
}

/// Inputs whose every leaf is exact in f32 and whose sums round, so an output is determined by the
/// order its kernel adds in. Every activation block has a code of ±127 at element 0, against a
/// weight code of 0, which keeps it a fixed point of the quantizer. [`EXACT_BIG_BLOCKS`] take the
/// activation scale [`EXACT_BIG_SCALE`], the opposite code at element 1 against the weight's
/// largest code, and zeros elsewhere: two large terms of opposite sign, and a block sum of zero.
/// Every other block has scale 1 and small codes, so its stored sum is a small integer an f16
/// holds. Weight scales are 1, but for Q4_K's large blocks ([`EXACT_Q4K_BIG_SCALE`]); Q4_K's
/// minimums are 1 to 3, so its minimum terms are small integers too. Returns the activations, the
/// weight tensor's bytes (the case's `w_off` of zero codes first) and the case's weight rows
/// decoded.
fn exact_int8_inputs(case: &Int8Case) -> (Vec<f32>, Vec<u8>, Vec<WBlock>) {
    let (m, k, n) = (case.m, case.k, case.n);
    let nb = k / BLOCK;
    let mut rng = Lcg::new(0x0dd8 ^ (m * 131 + k) as u64);
    let mut x = Vec::with_capacity(m * k);
    for _ in 0..m {
        for b in 0..nb {
            if let Some(i) = EXACT_BIG_BLOCKS.iter().position(|&big| big == b) {
                let c: i16 = if i == 0 { 127 } else { -127 };
                x.extend([c, -c].map(|c| f32::from(c) * EXACT_BIG_SCALE));
                x.extend([0.0; BLOCK - 2]);
            } else {
                x.push(127.0);
                x.extend((1..BLOCK).map(|_| f32::from((rng.bits() % 7) as i8 - 3)));
            }
        }
    }
    // The largest weight code, and the small ones: Q6_K's run −32..=31, Q4_K's 0..=15.
    let (big, small_lo) = match case.dtype {
        DType::Q6K => (31, -3),
        DType::Q4K => (15, 0),
        _ => (32, -3),
    };
    let mut q = Vec::with_capacity(n * k);
    for _ in 0..n {
        for b in 0..nb {
            for e in 0..BLOCK {
                q.push(match e {
                    0 => 0,
                    1 if EXACT_BIG_BLOCKS.contains(&b) => big,
                    _ => small_lo + (rng.bits() % 7) as i8,
                });
            }
        }
    }
    let scale_min = |b: usize| {
        let sc = if EXACT_BIG_BLOCKS.contains(&(b % nb)) {
            EXACT_Q4K_BIG_SCALE
        } else {
            1
        };
        (sc, 1 + (b % 3) as u8)
    };
    let rows = encode_exact(case.dtype, &q, scale_min);
    let prefix = encode_exact(case.dtype, &vec![0; case.w_off()], |_| (1, 1));
    (x, tensor_bytes(&prefix, &rows), decode(case.dtype, &rows))
}

/// One kernel per int8 reduction order class, with the case that dispatches it and the K lengths
/// it is measured at: `(class, case, ks)`. The four-output GEMV build is measured where it runs,
/// below [`MMV_O4_MAX_IN_F`] inputs, and the two-output one from there. The Q4_K GEMV classes take
/// only widths where a lane adds at least two blocks, the first of them large: with one block a
/// lane, the minimum term's two associations give the same sum, and a match says nothing.
fn int8_order_classes() -> [(&'static str, Int8Case, &'static [usize]); 10] {
    let case = |family, dtype, m, n, no_coopmat, tune, stem| Int8Case {
        family,
        dtype,
        m,
        k: 512,
        n,
        no_coopmat,
        tune,
        stem,
    };
    [
        (
            "int8 lanes 16",
            case(
                "int8_mmv",
                DType::Q8_0,
                1,
                MMV_N,
                false,
                MMV_TUNE,
                "native_mmv_mrow_q8_0_o4_m4",
            ),
            &[512, 1024],
        ),
        (
            "int8 lanes 64",
            case(
                "int8_mmv",
                DType::Q8_0,
                1,
                MMV_N,
                false,
                MMV_TUNE,
                "native_mmv_mrow_q8_0_m4",
            ),
            &[MMV_O4_MAX_IN_F, LONG_K],
        ),
        (
            "int8 sequential",
            case(
                "int8_mmq",
                DType::Q8_0,
                64,
                N,
                true,
                MMQ_TUNE,
                "native_gemm_mmq_q8_0",
            ),
            &[512, LONG_K],
        ),
        (
            "int8 sequential, fma halves",
            case(
                "int8_dp4a",
                DType::Q6K,
                130,
                N,
                true,
                DP4A_TUNE,
                "native_gemm_dp4a_q6k",
            ),
            &[512, LONG_K],
        ),
        (
            "int8 sequential, fma (coopmat)",
            case(
                "int8_i8cm",
                DType::Q8_0,
                64,
                N,
                false,
                I8CM_TUNE,
                "native_gemm_i8cm_q8_0_m",
            ),
            &[512, LONG_K],
        ),
        (
            "int8 lanes 16, min",
            case(
                "int8_mmv",
                DType::Q4K,
                1,
                MMV_N,
                false,
                MMV_TUNE,
                "native_mmv_mrow_q4k_o4_m4_packed_meta",
            ),
            &[1024, 1536],
        ),
        (
            "int8 lanes 64, min",
            case(
                "int8_mmv",
                DType::Q4K,
                1,
                MMV_N,
                false,
                MMV_TUNE,
                "native_mmv_mrow_q4k_m4",
            ),
            &[LONG_K, 6144],
        ),
        (
            "int8 sequential, min",
            case(
                "int8_mmq",
                DType::Q4K,
                64,
                N,
                true,
                MMQ_TUNE,
                "native_gemm_mmq_q4k_streamed",
            ),
            &[512, LONG_K],
        ),
        (
            "int8 sequential, fma min",
            case(
                "int8_dp4a",
                DType::Q4K,
                130,
                N,
                true,
                DP4A_TUNE,
                "native_gemm_dp4a_q4k",
            ),
            &[512, LONG_K],
        ),
        (
            "int8 sequential, fma min (coopmat)",
            case(
                "int8_i8cm",
                DType::Q4K,
                64,
                N,
                false,
                I8CM_TUNE,
                "native_gemm_i8cm_q4k_m",
            ),
            &[512, LONG_K],
        ),
    ]
}

/// For a class whose kernel reassociates the minimum term ([`Term::ScaledThenMinusMin`] on a format
/// with a minimum), on activations `x` and weight rows `w` under the descriptor `prec`: on how
/// many outputs the written form ([`Form::Written`]) gives another sum, or an
/// error where it gives the same sum on every output, which would leave a match with the modelled
/// form saying nothing of which the kernel takes. `None` for every other class. It depends on the
/// inputs alone, so the measurement and
/// [`every_q4k_order_width_tells_the_two_associations_apart`] share it.
fn written_form_differs(
    case: &Int8Case,
    prec: &Precision,
    x: &[f32],
    w: &[WBlock],
) -> Result<Option<usize>, String> {
    let order = int8_order_of(case.stem);
    if !(has_min(case.dtype) && order.term == Term::ScaledThenMinusMin) {
        return Ok(None);
    }
    let (rows, min) = quantize_rows(prec, x, case.k)?;
    let mut differ = 0;
    for q in &rows {
        for wr in w.chunks(case.k / BLOCK) {
            let terms = block_terms(q, wr, Some(min))?;
            let (modelled, as_written) = (
                int8_dot_in_order(order, &terms),
                int8_dot_in_form(order.lanes, Form::Written, &terms),
            );
            differ += usize::from(modelled.to_bits() != as_written.to_bits());
        }
    }
    if differ == 0 {
        return Err(format!(
            "`{}` k={}: the written and reassociated forms agree on every output, so a match \
             says nothing of which the kernel takes",
            case.stem, case.k
        ));
    }
    Ok(Some(differ))
}

/// MEASUREMENT, not a gate: `measure_reduction_orders`' int8 classes. For each, whether the GPU's
/// output equals the host's [`int8_dot_in_order`] in the class's modelled order bit for bit, on
/// [`exact_int8_inputs`], where every leaf is exact and only the accumulation rounds, and which of
/// the term's enumerated forms ([`candidates`]) it equals. On these inputs no product rounds, so a
/// form that differs from another only in what it fuses or how it associates a product gives the
/// same sum: the forms it matches say how the device associates the term's adds, not whether it
/// contracts. What it asserts: the inputs made most sums round, and every class ran or was
/// printed as skipped with why.
pub(super) fn measure_int8_orders() {
    let classes = int8_order_classes();
    let (mut ran, mut skipped) = (0, 0);
    for (class, case, ks) in classes {
        for &k in ks {
            let case = Int8Case { k, ..case };
            let (x, w_bytes, w) = exact_int8_inputs(&case);
            let Some(r) = run_linear(&case.linear(), &x, &w_bytes) else {
                skipped += 1;
                say!(
                    "SKIPPED order {class} (`{}` k={k}): no Vulkan device",
                    case.stem
                );
                continue;
            };
            let unreachable = unreachable_reason(case.family, &r).map(str::to_string);
            let prec = match unreachable.map_or_else(|| check_dispatch(&r.tags, case.stem), Err) {
                Ok((prec, _)) => prec,
                Err(why) => {
                    skipped += 1;
                    say!("SKIPPED order {class} (`{}` k={k}): {why}", case.stem);
                    continue;
                }
            };
            let (rows, min) = quantize_rows(&prec, &x, k).unwrap();
            let order = int8_order_of(case.stem);
            let written =
                written_form_differs(&case, &prec, &x, &w).unwrap_or_else(|e| panic!("{e}"));
            let (mut differ, mut rounded, mut widest) = (0, 0, (0f64, 0f32, 0f32));
            for (row, q) in rows.iter().enumerate() {
                for (o, wr) in w.chunks(k / BLOCK).enumerate() {
                    let terms = block_terms(q, wr, has_min(case.dtype).then_some(min)).unwrap();
                    let (exact, _) = exact_and_mag(&terms, halves(case.dtype));
                    let host = int8_dot_in_order(order, &terms);
                    let got = r.got[row * case.n + o];
                    rounded += usize::from(f64::from(host) != exact);
                    differ += usize::from(host.to_bits() != got.to_bits());
                    if (f64::from(got) - exact).abs() > (f64::from(widest.2) - widest.0).abs() {
                        widest = (exact, host, got);
                    }
                }
            }
            ran += 1;
            let n = case.m * case.n;
            let forms = evaluate(&prec, order, case.dtype, &x, &w, (case.m, k, case.n)).unwrap();
            let figures = order_figures(&r.got, &forms.floors);
            let forms_note = forms_note(&figures);
            let verdict = if differ == 0 {
                "matches bit for bit".to_string()
            } else {
                let (exact, host, got) = widest;
                format!(
                    "{differ} of {n} outputs differ (furthest from exact: {got} where the model \
                     gives {host} and the exact sum is {exact})"
                )
            };
            let written_note = written.map_or(String::new(), |differ| {
                format!("; the written form gives another sum on {differ} of {n}")
            });
            say!(
                "order {class} (`{}` k={k}) on {}: {verdict}; {forms_note}; {rounded} of {n} sums \
                 round{written_note}",
                case.stem,
                r.device
            );
            assert!(
                rounded > n / 2,
                "`{}` k={k}: only {rounded} of {n} sums round, so the inputs say nothing of order",
                case.stem
            );
        }
    }
    let measured: usize = classes.iter().map(|c| c.2.len()).sum();
    assert_eq!(
        ran + skipped,
        measured,
        "every int8 class ran or was listed as skipped"
    );
}

// ─── checks that need no GPU ──────────────────────────────────────────────────────────────────

/// Every width of every order class whose format has a minimum term tells the term's two
/// associations apart on its exact inputs, so the measurement's match there is evidence of which
/// one the kernel takes. The exceptions are [`WRITE_THE_MIN_AS_AN_FMA`]'s families while their
/// stems are modelled as [`Term::FmaScaledThenMin`] ([`writes_the_min_as_an_fma`]): their sources
/// write the minimum as a second fma after the scaled dot and so leave the compiler no
/// association to choose; every other class with a minimum must be checked, so one whose stem is
/// moved off [`Term::ScaledThenMinusMin`] fails here by name.
#[test]
fn every_q4k_order_width_tells_the_two_associations_apart() {
    let prec = crate::precision::int8(Q8_PLAIN);
    let mut unchecked = Vec::new();
    for (class, case, ks) in int8_order_classes() {
        for &k in ks {
            let case = Int8Case { k, ..case };
            let (x, _, w) = exact_int8_inputs(&case);
            match written_form_differs(&case, &prec, &x, &w) {
                Ok(Some(_)) => {}
                Ok(None) if has_min(case.dtype) && !writes_the_min_as_an_fma(&case) => {
                    unchecked.push(format!("{class} (`{}` k={k})", case.stem));
                }
                Ok(None) => {}
                Err(why) => panic!("{class}: {why}"),
            }
        }
    }
    assert!(
        unchecked.is_empty(),
        "classes with a minimum term whose associations went unchecked: {}",
        unchecked.join(", ")
    );
}

/// The int8 families whose shaders write a block's minimum term as an fma of its own after the
/// scaled dot (`native_gemm_dp4a_kq`, `native_gemm_i8cm_kq` through `kq_stage.glsl`), the order
/// [`Term::FmaScaledThenMin`] models.
const WRITE_THE_MIN_AS_AN_FMA: [&str; 2] = ["int8_dp4a", "int8_i8cm"];

/// Whether `case` is one of [`WRITE_THE_MIN_AS_AN_FMA`]'s families and its stem is still modelled
/// that way: a stem of those families moved to another term is checked like any other.
fn writes_the_min_as_an_fma(case: &Int8Case) -> bool {
    WRITE_THE_MIN_AS_AN_FMA.contains(&case.family)
        && int8_order_of(case.stem).term == Term::FmaScaledThenMin
}

/// Every case's kernel is built, has an order, and its row names the case's family and allows the
/// plain quantizer's descriptor; every family has cases.
#[test]
fn every_int8_case_expects_a_built_stem_whose_row_names_its_family() {
    for id in CASE_IDS {
        let cases = cases_of(id);
        assert!(!cases.is_empty(), "{id} has no cases");
        for case in cases {
            assert!(
                crate::precision_table::BUILT_STEMS.contains(&case.stem),
                "{}: `{}` is not a built stem",
                case.label(),
                case.stem
            );
            let row = row_of(TABLE, case.stem).unwrap();
            assert_eq!(
                row.case,
                Some(id),
                "{}: `{}`'s row",
                case.label(),
                case.stem
            );
            assert!(
                row.allowed.contains(&crate::precision::int8(Q8_PLAIN)),
                "`{}`'s row does not allow the plain quantizer",
                case.stem
            );
            int8_order_of(case.stem);
        }
    }
    for (_, case, _) in int8_order_classes() {
        assert!(cases_of(case.family).iter().any(|c| c.stem == case.stem));
    }
}

/// [`decode`] is the host dequant: each element's `s·q − m`, exact in f64, rounds to the f32 the
/// host dequant gives (equal as values: a zero may differ in sign), for every format on varied
/// scales; and the Q6_K and Q4_K encoders the measurement uses give back their codes, scales and
/// minimums.
#[test]
fn the_weight_decomposition_is_the_host_dequant() {
    for dtype in FORMATS {
        let bytes = weight_bytes(dtype, 4 * 256, 7);
        let want = infr_testkit::dequant_oracle(dtype, &bytes);
        let blocks = decode(dtype, &bytes);
        assert_eq!(blocks.len() * BLOCK, want.len());
        for (b, wb) in blocks.iter().enumerate() {
            for e in 0..BLOCK {
                let v = f64::from(wb.s[e / 16]) * f64::from(wb.q[e]) - f64::from(wb.m);
                let w = want[b * BLOCK + e];
                // Equal as values: a zero code under a negative scale is -0 here, +0 there.
                assert_eq!(
                    v as f32, w,
                    "{dtype:?} block {b} element {e}: {v} against {w}"
                );
            }
        }
        assert!(
            blocks.iter().any(|b| b.s[0] != blocks[0].s[0]),
            "{dtype:?}: the scales vary"
        );
    }
    let q: Vec<i8> = (0..512).map(|i| (i % 64) as i8 - 32).collect();
    let back: Vec<i8> = decode(DType::Q6K, &encode_exact(DType::Q6K, &q, |_| (1, 1)))
        .iter()
        .flat_map(|b| b.q)
        .collect();
    assert_eq!(back, q);
    let q: Vec<i8> = (0..512).map(|i| (i % 16) as i8).collect();
    let scale_min = |b: usize| ((b % 15) as u8 + 1, (b % 13) as u8);
    let back = decode(DType::Q4K, &encode_exact(DType::Q4K, &q, scale_min));
    for (b, wb) in back.iter().enumerate() {
        let (sc, mn) = scale_min(b);
        assert_eq!(wb.q[..], q[b * BLOCK..(b + 1) * BLOCK], "Q4_K block {b}");
        assert_eq!(
            (wb.s, wb.m),
            ([f32::from(sc); 2], f32::from(mn)),
            "Q4_K block {b}"
        );
    }
}

/// The activations of every case, and the measurement's, are a fixed point of the plain
/// quantizer: it gives back the codes and scales they were built from, and its stored scale is
/// the block's largest magnitude over 127 exactly.
#[test]
fn the_activations_are_a_fixed_point_of_the_plain_quantizer() {
    let mut checked = 0;
    let mut cases: Vec<(Int8Case, Vec<f32>)> = Vec::new();
    for id in CASE_IDS {
        for case in cases_of(id) {
            cases.push((case, case.inputs().0));
        }
    }
    for (_, case, _) in int8_order_classes() {
        cases.push((case, exact_int8_inputs(&case).0));
    }
    for (case, x) in cases {
        for row in x.chunks(case.k) {
            let q = emulate::quantize(Q8_PLAIN, row).unwrap();
            for (b, blk) in row.chunks(BLOCK).enumerate() {
                let d = q.dact[b];
                let amax = blk.iter().fold(0f32, |a, v| a.max(v.abs()));
                assert_eq!(d, amax / 127.0, "{}: block {b}'s scale", case.label());
                for (e, &v) in blk.iter().enumerate() {
                    assert_eq!(
                        f32::from(q.codes[b * BLOCK + e]) * d,
                        v,
                        "{}: block {b} element {e}",
                        case.label()
                    );
                }
                checked += 1;
            }
        }
    }
    assert!(checked > 1000, "{checked} blocks checked");
}

/// Every enumerated form of every term ([`candidates`]) sums small-integer leaves exactly, and
/// the lane layouts differ from one another where rounding shows.
#[test]
fn the_int8_orders_are_sums_and_differ_where_rounding_shows() {
    let terms = |big: f32| -> Vec<BlockTerm> {
        (0..128usize)
            .map(|b| BlockTerm {
                da: if b == 0 { big } else { 1.0 },
                sa: (b % 5) as f32,
                s: [1.0, if b % 2 == 0 { 1.0 } else { 2.0 }],
                m: (b % 3) as f32,
                i: [(b % 7) as i32 - 3, (b % 11) as i32 - 5],
            })
            .collect()
    };
    let lanes = [Lanes::Sequential, Lanes::Strided(16), Lanes::Strided(64)];
    let two_scale = [
        Term::HalvesThenScale,
        Term::HalvesEachAdded,
        Term::FmaHalves,
    ];
    for l in lanes {
        // The two-scale terms take no minimum, so their sum is the halves' alone.
        for term in two_scale {
            let t: Vec<BlockTerm> = terms(1.0)
                .iter()
                .map(|&t| BlockTerm { m: 0.0, ..t })
                .collect();
            let want: f64 = t
                .iter()
                .map(|t| {
                    f64::from(t.s[0]) * f64::from(t.i[0]) + f64::from(t.s[1]) * f64::from(t.i[1])
                })
                .sum();
            for &(name, form) in candidates(term, false) {
                let got = int8_dot_in_form(l, form, &t);
                assert_eq!(f64::from(got), want, "{l:?} {term:?} {name}");
            }
        }
        // The one-scale terms read one scale for the whole block.
        for term in [Term::ScaledThenMinusMin, Term::FmaScaledThenMin] {
            let t: Vec<BlockTerm> = terms(1.0)
                .iter()
                .map(|&t| BlockTerm {
                    s: [t.s[0]; 2],
                    ..t
                })
                .collect();
            let want: f64 = t
                .iter()
                .map(|t| {
                    f64::from(t.s[0]) * f64::from(t.i[0] + t.i[1])
                        - f64::from(t.m) * f64::from(t.sa)
                })
                .sum();
            for &(name, form) in candidates(term, true) {
                let got = int8_dot_in_form(l, form, &t);
                assert_eq!(f64::from(got), want, "{l:?} {term:?} {name}");
            }
        }
    }
    let hard = terms(3.0e7);
    let sums: Vec<u32> = lanes
        .iter()
        .map(|&lanes| {
            int8_dot_in_order(
                Int8Order {
                    lanes,
                    term: Term::HalvesThenScale,
                },
                &hard,
            )
            .to_bits()
        })
        .collect();
    assert!(
        sums.iter().any(|&b| b != sums[0]),
        "every lane layout summed the hard case alike"
    );
}

/// The margins on the host: on every family's first case, each kernel's modelled f32 sum is inside
/// the bound, while the host emulation of each planted fault (the same sum over the altered
/// activations, scored against the unaltered reference) is over it.
#[test]
fn the_host_models_pass_the_bound_and_the_planted_faults_on_the_host_do_not() {
    let prec = crate::precision::int8(Q8_PLAIN);
    let eval = |case: &Int8Case, x: &[f32], w: &[WBlock]| {
        let order = int8_order_of(case.stem);
        evaluate(&prec, order, case.dtype, x, w, (case.m, case.k, case.n)).unwrap()
    };
    for id in CASE_IDS {
        let case = cases_of(id)[0];
        let (x, _, w) = case.inputs();
        let e = eval(&case, &x, &w);
        let s = bound::score(&e.host, &e.want, &e.mag, e.bound_k, &|_| 0.0);
        assert!(s.worst_ratio <= 1.0, "{} {}: {s}", case.label(), case.stem);
    }
    let (x, _, w) = PLANTED.inputs();
    let k = PLANTED.k;
    let base = eval(&PLANTED, &x, &w);
    let rows = quantize_rows(&prec, &x, k).unwrap().0;
    let wrong_scale: Vec<f32> = x
        .chunks(k)
        .zip(&rows)
        .flat_map(|(row, q)| {
            let mut row = row.to_vec();
            let b = PLANTED_BLOCK;
            for e in 0..BLOCK {
                row[b * BLOCK + e] = f32::from(q.codes[b * BLOCK + e]) * q.dact[b + 1];
            }
            row
        })
        .collect();
    let swapped: Vec<f32> = x
        .chunks(k)
        .flat_map(|row| {
            let mut row = row.to_vec();
            let (first, rest) = row.split_at_mut(BLOCK);
            first.swap_with_slice(&mut rest[..BLOCK]);
            row
        })
        .collect();
    for (what, altered) in [
        ("wrong activation scale", wrong_scale),
        ("swapped block order", swapped),
    ] {
        let faulty = eval(&PLANTED, &altered, &w);
        let s = bound::score(&faulty.host, &base.want, &base.mag, base.bound_k, &|_| 0.0);
        say!("host {what}: {s}");
        assert!(s.worst_ratio > 1.0, "{what}: {s}");
    }
}

/// Every int8 case's enumerated forms ([`candidates`]) keep their host RMS within `RMS_MULTIPLE`
/// times the adopted floor's on the case's own inputs ([`Evaluated::conforming`], which the GPU
/// families also apply). Each form's moved outputs are printed, and the forms must move outputs
/// somewhere, so the ratios measure something. Red if an enumerated form, which a conforming
/// driver may take (the MX550's driver keeps Q4_K's minimum term as written), would fail the RMS
/// against the floor while correct.
#[test]
fn every_enumerated_int8_form_stays_within_the_multiple_of_the_floor() {
    let prec = crate::precision::int8(Q8_PLAIN);
    let (mut checked, mut moved) = (0, 0);
    for id in CASE_IDS {
        for case in cases_of(id) {
            let (x, _, w) = case.inputs();
            let order = int8_order_of(case.stem);
            let e = evaluate(&prec, order, case.dtype, &x, &w, (case.m, case.k, case.n)).unwrap();
            let figures = order_figures(&e.host, &e.floors[1..]);
            moved += figures.iter().filter(|&&(_, d, _)| d > 0).count();
            let figures: Vec<String> = figures
                .iter()
                .map(|(form, d, n)| format!("{form} {d}/{n}"))
                .collect();
            let (note, fail) = e.conforming();
            say!(
                "{id} {:<24} {:<40} {note}; outputs moved off the floor: {}",
                case.label(),
                case.stem,
                figures.join(", ")
            );
            assert!(
                fail.is_none(),
                "{} `{}`: {}",
                case.label(),
                case.stem,
                fail.unwrap()
            );
            checked += 1;
        }
    }
    assert!(checked > 0, "no int8 case was checked");
    assert!(moved > 0, "no enumerated form moved any output");
}

/// [`bound_k`] for a case is the leaf count less one plus [`INT8_LEAF_MULTIPLIES`]: a leaf per
/// block, one more for a second scale or a minimum, so a small fraction of the dot product's
/// length, which the float families' bound counts.
#[test]
fn the_int8_bound_counts_leaves_not_elements() {
    assert_eq!(leaves(DType::Q4K, 512), 32);
    assert_eq!(leaves(DType::Q6K, 512), 32);
    assert_eq!(leaves(DType::Q8_0, 512), 16);
    assert_eq!(bound_k(leaves(DType::Q4_0, 512)), 15 + INT8_LEAF_MULTIPLIES);
    for dtype in FORMATS {
        for k in [512, LONG_K] {
            assert!(bound_k(leaves(dtype, k)) * 8 < k, "{dtype:?} k={k}");
        }
    }
}

/// [`MMV_TUNE`]'s pinned four-output width is [`MMV_O4_MAX_IN_F`], which [`mmv_stem`] and the
/// GEMV order classes assume, and a GEMV case sits on each side of it.
#[test]
fn the_pinned_gemv_width_is_the_one_the_stems_assume() {
    let pinned = MMV_TUNE
        .iter()
        .find(|(key, _)| *key == "mmv_mrow.o4_max_in_f")
        .map(|(_, v)| v.parse::<usize>().expect("a width"));
    assert_eq!(pinned, Some(MMV_O4_MAX_IN_F));
    let ks: Vec<usize> = cases_of("int8_mmv").iter().map(|c| c.k).collect();
    assert!(ks.contains(&MMV_O4_MAX_IN_F) && ks.iter().any(|&k| k < MMV_O4_MAX_IN_F));
}
