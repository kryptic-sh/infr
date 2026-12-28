//! The f32 summation orders of an emulated dot.

/// The f32 accumulation order, and for some orders the product contraction, of each emulated
/// Linear's dot over K. A GPU driver is free in both: it picks which f32 additions happen first,
/// and GLSL contracts `a * b + c` into an FMA unless the variable is `precise`. Every order here
/// is one such choice made on the same rounded operands: none changes a rounding the table asks
/// for.
///
/// Contraction differs between the two kinds. [`Self::Forward`] and [`Self::Reversed`] go through
/// the emulating backend's own dot (`Dots::dot`), which fuses each product into its accumulator
/// with an FMA; every other order goes through [`Self::explicit_dot`], which rounds each product
/// to f32 before it is added. So the set spans fused and unfused multiply-adds as well as
/// accumulation orders.
///
/// An order applies to the emulated Linear dots only: the Linears the emulating CPU backend
/// computes through its reference arm. Attention, the norms, the MoE router Linear
/// (`moe_router_emu`), the routed-expert Linears and the MLA, DeltaNet and indexer dots keep their
/// own sums. That is enough to move f16 roundings downstream: the Linear outputs differ in the
/// last f32 bits, and any value then rounded to f16 (a Q, K or V store, a KV cache write) lands
/// on the other side of a rounding boundary wherever the f32 value sat within an ulp of one, which
/// is the effect a GPU's own accumulation has on its run.
///
/// Where a table declares Int8 activations the dot is still over decoded f32 values, as every
/// emulated Linear's is, so the orders reorder that f32 dot and not the GPU's integer one.
///
/// The shadow gate's per-row order floor takes the spread of these orders for the float classes
/// and for `Int8` on a float KV cache. The emulated Int8 reference itself moves under such
/// reorderings (a reorder shifts quantized activations across code boundaries), so the Int8
/// `kl_max` limit has to include that spread, as the float classes' does; a defect smaller than
/// the spread at a row is not seen at that row. `Int8` with a quantized KV cache takes no floor,
/// for the reason the quantized-KV class takes none: the KV codes flip on rounding boundaries.
/// "The per-row `kl_max` floor" in `docs/testing/gpu-tolerance/precision-and-op-tap.md` says how the floor is taken.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SumOrder {
    /// What the emulating backend computes by default. For a quantized dtype, or a table that
    /// rounds anything, that is the reference arm's `Dots::dot`: eight independent accumulators
    /// over K, each lane's multiply fused into its add (`mul_add`), the lanes added at the end.
    /// For F32, F16 and BF16 weights under an identity table the Linear takes the production
    /// float arm instead, not the reference arm.
    #[default]
    Forward,
    /// The same `Dots::dot` over both operands reversed along K, so each lane and its chain of
    /// additions meet the elements in another order.
    Reversed,
    /// Pairwise (tree) summation of the K products, each rounded first: aligned balanced trees of
    /// the products, their partial sums added smallest block first (see `pairwise`).
    Pairwise,
    /// The `native_gemv` shape: 64 lanes, lane `t` takes the 32-element sub-blocks `t`, `t + 64`,
    /// ... into one accumulator (each sub-block's terms summed in order first), then a halving tree
    /// over the lanes (stride 32 down to 1).
    LaneTree64,
    /// Each 32-element sub-block summed in order, then the sub-block totals summed sequentially.
    Blocked32,
    /// Eight accumulators over `k mod 8`, then added left to right.
    Strided8,
}

/// Elements of one `native_gemv` sub-block ([`SumOrder::LaneTree64`], [`SumOrder::Blocked32`]).
const SUB_BLOCK: usize = 32;
/// Lanes of [`SumOrder::LaneTree64`].
const LANES: usize = 64;
/// Accumulators of [`SumOrder::Strided8`].
const STRIDES: usize = 8;

impl SumOrder {
    /// Every order, [`Self::Forward`] first: the set the shadow gate's per-row floor takes the
    /// spread of.
    pub const ALL: [Self; 6] = [
        Self::Forward,
        Self::Reversed,
        Self::Pairwise,
        Self::LaneTree64,
        Self::Blocked32,
        Self::Strided8,
    ];

    /// Whether [`Self::explicit_dot`] computes this order's dot (every order but the two the
    /// emulating backend's own dot serves).
    pub fn is_explicit(self) -> bool {
        !matches!(self, Self::Forward | Self::Reversed)
    }

    /// `sum(a[i] * b[i])` in this order, in plain f32: each product is rounded to f32 on its own
    /// (a separate `*`, then `+`; Rust never contracts the pair into an FMA), then the products
    /// are added in the order's shape. `None` for [`Self::Forward`] and [`Self::Reversed`], which
    /// the emulating backend computes with its own dot (the second over reversed operands).
    pub fn explicit_dot(self, a: &[f32], b: &[f32]) -> Option<f32> {
        debug_assert_eq!(a.len(), b.len());
        let prod = |i: usize| a[i] * b[i];
        let block = |s: usize| {
            let end = ((s + 1) * SUB_BLOCK).min(a.len());
            (s * SUB_BLOCK..end).fold(0f32, |acc, i| acc + prod(i))
        };
        let blocks = a.len().div_ceil(SUB_BLOCK);
        Some(match self {
            Self::Forward | Self::Reversed => return None,
            Self::Pairwise => pairwise(a, b),
            Self::LaneTree64 => {
                let mut lane = [0f32; LANES];
                for s in 0..blocks {
                    lane[s % LANES] += block(s);
                }
                let mut stride = LANES / 2;
                while stride > 0 {
                    for i in 0..stride {
                        lane[i] += lane[i + stride];
                    }
                    stride /= 2;
                }
                lane[0]
            }
            Self::Blocked32 => (0..blocks).fold(0f32, |acc, s| acc + block(s)),
            Self::Strided8 => {
                let mut acc = [0f32; STRIDES];
                for i in 0..a.len() {
                    acc[i % STRIDES] += prod(i);
                }
                acc.iter().skip(1).fold(acc[0], |t, &x| t + x)
            }
        })
    }
}

/// [`SumOrder::Pairwise`]: the products of `a` and `b` summed as aligned balanced trees, with no
/// allocation. Product `i` is added to its left neighbour whenever `i` is odd, the pair's sum to
/// its own neighbour whenever `i >> 1` is odd, and so on, so each aligned block of `2^l` products
/// is a balanced tree; the blocks left over (one per set bit of the length, the largest first)
/// are then added from the last, smallest block back to the first: `b_0 + (b_1 + (... + b_last))`.
/// For a power-of-two length this is the one balanced tree.
fn pairwise(a: &[f32], b: &[f32]) -> f32 {
    // One partial sum per level; a length below `2^usize::BITS` never uses more.
    let mut level = [0f32; usize::BITS as usize];
    for i in 0..a.len() {
        let mut v = a[i] * b[i];
        let mut l = 0;
        let mut done = i;
        while done & 1 == 1 {
            v += level[l];
            done >>= 1;
            l += 1;
        }
        level[l] = v;
    }
    let mut total: Option<f32> = None;
    for (l, &partial) in level.iter().enumerate() {
        if (a.len() >> l) & 1 == 1 {
            total = Some(total.map_or(partial, |t| partial + t));
        }
    }
    total.unwrap_or(0.0)
}
