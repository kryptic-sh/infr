//! The int8 kernels' block terms, the forms a driver may take them in, and their reduction orders.

use super::{WBlock, adjacent_tree, adjacent_tree_in};
use crate::emulate::{BLOCK, Quantized};
use crate::precision::MinSum;

/// One block of one output as the kernel's arithmetic sees it: the activation scale and stored
/// sum, the weight's half scales and minimum, and the exact integer dot of each half.
#[derive(Clone, Copy, Debug)]
pub struct BlockTerm {
    pub da: f32,
    pub sa: f32,
    pub s: [f32; 2],
    pub m: f32,
    pub i: [i32; 2],
}

/// The terms of one output: activation row `q` against the weight row `w`, the minimum taken
/// against the stored block sum as `min` says, or, for a format with no minimum (`None`), not
/// taken at all: those kernels have no minimum term, so a stored sum past f16's range (an
/// infinity) never reaches them.
pub fn block_terms(
    q: &Quantized,
    w: &[WBlock],
    min: Option<MinSum>,
) -> Result<Vec<BlockTerm>, String> {
    let mut out = Vec::with_capacity(w.len());
    block_terms_into(q, w, min, &mut out)?;
    Ok(out)
}

/// [`block_terms`] into `out`, which is emptied first: for a caller that forms many outputs'.
pub fn block_terms_into(
    q: &Quantized,
    w: &[WBlock],
    min: Option<MinSum>,
    out: &mut Vec<BlockTerm>,
) -> Result<(), String> {
    out.clear();
    for (b, wb) in w.iter().enumerate() {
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
                ));
            }
        };
        out.push(BlockTerm {
            da: q.dact[b],
            sa,
            s: wb.s,
            m: wb.m,
            i: [half(0), half(1)],
        });
    }
    Ok(())
}

/// How a kernel forms a block's term and adds it to its accumulator, transcribed from the shader
/// (each multiply and add rounded as written, an explicit `fma` rounded once), with one exception
/// that RADV's measured association forces. `I` is the integer dot of the block (the sum of both
/// halves' for a one-scale format), `s` its scale, `m` and `sA` the minimum and the stored sum.
/// The per-kernel floor takes this form ([`Term::form`]); `candidates` lists the others a
/// conforming driver may take. What a driver computes is measured apart and declared beside the
/// term ([`ReduceOrder::Int8Lanes`]): RADV on RDNA2, RDNA3 and RDNA4 contracts
/// `native_mmv_mrow`'s multiply-adds.
#[derive(
    Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize, serde::Deserialize,
)]
pub enum Term {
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
    pub fn form(self) -> Form {
        match self {
            Self::ScaledThenMinusMin => Form::MinAfter,
            Self::HalvesThenScale => Form::Halves {
                inner: HalfFused::Neither,
                outer_fused: false,
            },
            Self::HalvesEachAdded => Form::EachAdded {
                fused: [false; 2],
                dot_first: false,
            },
            Self::FmaScaledThenMin => Form::FmaMin {
                dot_split: false,
                min_split: false,
            },
            Self::FmaHalves => Form::FmaHalves {
                inner_split: false,
                outer_split: false,
            },
        }
    }
}

/// Which product of `s₀·I₀ + s₁·I₁` a driver fuses into the add.
#[derive(
    Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize, serde::Deserialize,
)]
pub enum HalfFused {
    Neither,
    First,
    Second,
}

/// One evaluation of a block's term a conforming driver may take: how each multiply-add the
/// shader writes rounds, and the reassociations listed. Vulkan lets a driver contract `a·b + c`
/// into an fma or not, and GLSL lets one round an `fma()` outside a `precise` expression as a
/// multiply and an add, or reassociate an expression that is not `precise`; the forms enumerate
/// the contractions, Q4_K's minimum term taken after the scaled dot, and the scaled dot's
/// product taken as `s·(dA·I)`, not every reassociation. With `x = s·dA`
/// (rounded), `M = m·sA` and the halves' `Iₕ`:
#[derive(
    Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize, serde::Deserialize,
)]
pub enum Form {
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
    if split { a * b + c } else { a.mul_add(b, c) }
}

impl Form {
    /// `acc` plus the block term `t`, as this form rounds it.
    pub fn add(self, acc: f32, t: &BlockTerm) -> f32 {
        let (i0, i1) = (t.i[0] as f32, t.i[1] as f32);
        let i = (t.i[0] + t.i[1]) as f32;
        let x = t.s[0] * t.da;
        let mn = t.m * t.sa;
        match self {
            Self::Written => acc + (x * i - mn),
            Self::WrittenDotFused => acc + x.mul_add(i, -mn),
            Self::WrittenMinFused => acc + (-t.m).mul_add(t.sa, x * i),
            Self::MinAfter => (acc + x * i) - mn,
            Self::MinAfterDotFused => x.mul_add(i, acc) - mn,
            Self::MinAfterMinFused => (-t.m).mul_add(t.sa, acc + x * i),
            Self::MinAfterBothFused => (-t.m).mul_add(t.sa, x.mul_add(i, acc)),
            Self::WrittenDotFirst => acc + (t.s[0] * (t.da * i) - mn),
            Self::MinAfterDotFirst => (acc + t.s[0] * (t.da * i)) - mn,
            Self::Halves { inner, outer_fused } => {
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
            Self::EachAdded { fused, dot_first } => [0, 1].into_iter().fold(acc, |acc, h| {
                let ih = t.i[h] as f32;
                if dot_first {
                    acc + t.s[h] * (t.da * ih)
                } else if fused[h] {
                    (t.da * t.s[h]).mul_add(ih, acc)
                } else {
                    acc + (t.da * t.s[h]) * ih
                }
            }),
            Self::FmaMin {
                dot_split,
                min_split,
            } => {
                let acc = fma_or_split(i * t.da, t.s[0], acc, dot_split);
                fma_or_split(t.sa, -t.m, acc, min_split)
            }
            Self::FmaHalves {
                inner_split,
                outer_split,
            } => {
                let dot = fma_or_split(i0, t.s[0], i1 * t.s[1], inner_split);
                fma_or_split(dot, t.da, acc, outer_split)
            }
        }
    }
}

/// How a kernel spreads an output's blocks over its threads.
#[derive(
    Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize, serde::Deserialize,
)]
pub enum Lanes {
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
#[derive(
    Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize, serde::Deserialize,
)]
pub struct Int8Order {
    pub lanes: Lanes,
    pub term: Term,
}

/// The order a quantizer's subgroup add sums a block's products in, where its scale is an f32
/// and the sum therefore rounds ([`crate::emulate::quantize_summing`]).
#[derive(
    Clone,
    Copy,
    Debug,
    Default,
    PartialEq,
    Eq,
    Hash,
    PartialOrd,
    Ord,
    serde::Serialize,
    serde::Deserialize,
)]
pub enum BlockSum {
    /// Element order: the host's sum, standing for a driver nothing is measured on.
    #[default]
    Elements,
    /// The tree of RADV's `subgroupAdd` over one lane per element ([`adjacent_tree`]):
    /// `quant_q8` pins 32 lanes to a 32-element block.
    SubgroupTree,
}

/// The order one dispatch's kernel sums in, as the backend declares it beside the precision
/// ([`crate::precision::DispatchTag::order`]): the kernel's own part, fixed by its source, and
/// the driver's, measured per device generation; a backend declares nothing where it has not
/// measured the driver's. A reduction shape has a variant here only where a backend declares it.
#[derive(
    Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize, serde::Deserialize,
)]
pub enum ReduceOrder {
    /// The int8 kernels' block terms over their lanes ([`int8_dot_in_form`]).
    Int8Lanes {
        /// The kernel's lanes and block term.
        order: Int8Order,
        /// How the driver computes that term: which multiply-adds it contracts, and how it
        /// associates them.
        form: Form,
        /// The order the driver's quantizer sums a block's stored sum in, which the kernel
        /// reads as the factor of a weight's minimum.
        block_sum: BlockSum,
    },
}

/// The f32 value of one output from its block terms in `order`, each added in the floor's form
/// ([`Term::form`]).
pub fn int8_dot_in_order(order: Int8Order, terms: &[BlockTerm]) -> f32 {
    int8_dot_in_form(order.lanes, order.term.form(), terms)
}

/// The widest [`Lanes::Strided`] whose lane sums [`int8_dot_in_form`] keeps on the stack.
const MAX_STACK_LANES: usize = 64;

/// The f32 value of one output from its block terms over `lanes`, each term added in `form`.
pub fn int8_dot_in_form(lanes: Lanes, form: Form, terms: &[BlockTerm]) -> f32 {
    let lane = |blocks: &mut dyn Iterator<Item = &BlockTerm>| {
        blocks.fold(0.0f32, |acc, t| form.add(acc, t))
    };
    match lanes {
        Lanes::Sequential => lane(&mut terms.iter()),
        Lanes::Strided(n) => {
            let of_lane = |l| lane(&mut terms.iter().skip(l).step_by(n));
            // On the stack for the lane counts the kernels have: this runs once per output of
            // an emulated Linear.
            let mut on_stack = [0.0f32; MAX_STACK_LANES];
            match on_stack.get_mut(..n) {
                Some(sums) => {
                    for (l, sum) in sums.iter_mut().enumerate() {
                        *sum = of_lane(l);
                    }
                    adjacent_tree_in(sums)
                }
                None => adjacent_tree((0..n).map(of_lane).collect()),
            }
        }
    }
}
