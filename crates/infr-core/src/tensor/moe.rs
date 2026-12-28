//! Which dtypes and shapes the batched MoE expert GEMMs take.

use super::DType;

/// SINGLE SOURCE OF TRUTH for the batched-MoE dp4a "mmq" expert-GEMM family's dtype coverage.
/// Vulkan's adapter (which records the batched expert GEMMs) and `infr_llama`'s session setup
/// (which decides whether the seam builds a batched `Op::MoeFfn` node at all) both ask
/// [`moe_mmq_ok`], so a format added here reaches both: a mismatch would silently fall back to
/// the per-token path, or compile a graph the adapter rejects at record time. The kernels are
/// still named per format in `infr-vulkan`, whose `moe_mmq_table_matches_frozen_names` test checks
/// that each listed format has its `_xp`, `_xp32`, `_xpg` and `_xpg32` ones.
///
/// DELIBERATE EXCLUSIONS (these fall back to the looped id-GEMV expert path for prefill —
/// correct, just slower; this doc is the SSOT for why each stays out):
///   * `Tq1_0`/`Tq2_0` (ternary): the values ARE tiny signed ints, but no int8 staging is written
///     for them. TQ1_0's base-3 digits (three packing regions per 256-block) would need their own;
///     the float decode reads them a word at a time, so that is work to do, not a bar. No shipped
///     MoE GGUF quantizes expert banks ternary, so neither earns a kernel until one does.
///   * `Iq1S`/`Iq1M`/`Iq2Xxs`/`Iq2Xs`/`Iq3Xxs` (remaining grid i-quants): NOT ALU-impossible —
///     the original "grid gather + sign staging is ALU-bound" rationale was DISPROVEN by the
///     shared-memory grid-LUT staging fix (grid_init(); see build/codegen.rs::gen_grids) and the
///     shipped `Iq2S`/`Iq3S` mmq kernels (one shared gather serves four staged int8 bytes, reused BM
///     times by the dp4a loop — same ~20% staging overhead Q3_K carries, near-Q3_K throughput
///     measured). These five stay out only because no audited MoE GGUF quantizes expert banks
///     with them (unsloth UD mixes use IQ2_S/IQ3_S/IQ4_XS + K-quants); each maps to the same
///     recipe (IQ2_XS/IQ2_XXS ≙ IQ2_S with KSIGNS-packed signs at BLK=16; IQ3_XXS ≙ IQ3_S with
///     KSIGNS at BLK=32; IQ1_S/IQ1_M add the ±0.125 delta as a per-sub-block `sact`-style
///     correction since Σ±delta·x needs the activation sum). They keep the idm fallback until a
///     real model ships them.
///   * `Bf16`/`F16`/`F32` (float weights): not dp4a material at all — no integer codes to feed
///     the packed int8 dot; they ride the float GEMM/GEMV routes.
pub const MOE_MMQ_DTYPES: &[DType] = &[
    DType::Q4_0,
    DType::Q4_1,
    DType::Q5_0,
    DType::Q5_1,
    DType::Q8_0,
    DType::Q2K,
    DType::Q3K,
    DType::Q4K,
    DType::Q5K,
    DType::Q6K,
    DType::Iq4Nl,
    DType::Iq4Xs,
    DType::Iq2S,
    DType::Iq3S,
    DType::Mxfp4,
    DType::Nvfp4,
    // Q2_0 / PQ2_0 (Bonsai ternary): symmetric small-int — codes-1 = {-1,0,+1,+2} feed dp4a
    // directly (IQ4_NL's treatment minus the codebook); one f16 d per 64-elem (Q2_0) or 128-elem
    // (PQ2_0) block spanning two or four 32-elem activation quant blocks. No shipped MoE GGUF
    // uses them for expert banks yet, but the dense nc_mmq tier derives from this list too, so
    // the dense builds earn the full family.
    DType::Q2_0,
    DType::Pq2_0,
];

/// True for dtypes the batched-MoE dp4a mmq expert-GEMM family covers (gate/up/down each
/// independently — see [`MOE_MMQ_DTYPES`]'s doc for why this is the single source of truth).
pub fn moe_mmq_ok(dt: DType) -> bool {
    MOE_MMQ_DTYPES.contains(&dt)
}

/// Subset of [`MOE_MMQ_DTYPES`] that is min-carrying AND needs the activation's `sact` (each
/// block's code sum, which times `dact` is Σx) to reconstruct the min: Q4_K/Q5_K (K-quant 6-bit
/// min), Q5_1/Q4_1 (legacy min, PLUS convention). Q2_K is ALSO min-carrying but is deliberately
/// excluded — its 16-elem sub-block is HALF the activation's 32-elem `sact` granularity, so it
/// self-computes its own narrower Σx in-shader instead (see `native_gemm_mmq_q2_k.comp`'s doc);
/// Q3_K/Q6_K/Q8_0/Q5_0/Q4_0/IQ4_NL/IQ4_XS/IQ2_S/IQ3_S/MXFP4/NVFP4 are symmetric (no min term at
/// all — the fp4 formats share IQ4_NL's signed-codebook treatment, the grid formats'
/// sign-flipped codes are already signed).
pub const MOE_MMQ_SACT_DTYPES: &[DType] = &[DType::Q4K, DType::Q5K, DType::Q5_1, DType::Q4_1];

/// True for [`MOE_MMQ_DTYPES`] members whose mmq kernel reads the activation's `sact` buffer.
pub fn moe_mmq_needs_sact(dt: DType) -> bool {
    MOE_MMQ_SACT_DTYPES.contains(&dt)
}

/// Subset of [`MOE_MMQ_DTYPES`] with a PAGED (`_xpg`/`_xpg32`) batched expert-GEMM build — i.e.
/// usable in paged-expert-cache prefill, not just the resident-bank path. Mirrors
/// `MOE_MMQ_DTYPES` IN FULL since the pager became the sole MoE offload mechanism (fused gemma-4
/// MoE / DiffusionGemma banks ship Q4_K/Q5_0/Q5_1/Q8_0, UD quants mix Q4_K/Q5_K/Q6_K — any mmq
/// dtype can now end up paged, and a listed-but-unpaged format would silently fall back to the
/// far slower id-GEMV prefill segment). Kept as a separate list (not an alias) so the paged
/// builds' existence stays independently assertable. In `infr-vulkan`, `moe_mmq_drift_test` checks
/// the subset relationship, and `moe_mmq_table_matches_frozen_names` that each batched format has
/// its `_xpg` and `_xpg32` kernels.
pub const MOE_MMQ_PAGED_DTYPES: &[DType] = &[
    DType::Q4_0,
    DType::Q4_1,
    DType::Q5_0,
    DType::Q5_1,
    DType::Q8_0,
    DType::Q2K,
    DType::Q3K,
    DType::Q4K,
    DType::Q5K,
    DType::Q6K,
    DType::Iq4Nl,
    DType::Iq4Xs,
    DType::Iq2S,
    DType::Iq3S,
    DType::Mxfp4,
    DType::Nvfp4,
    DType::Q2_0,
    DType::Pq2_0,
];

/// True for [`MOE_MMQ_DTYPES`] members with a paged (Scout-style GpuPager) batched expert-GEMM
/// build.
pub fn moe_paged_mmq_ok(dt: DType) -> bool {
    MOE_MMQ_PAGED_DTYPES.contains(&dt)
}

/// The column tile of Vulkan's batched-MoE expert GEMMs (`BN` in the `native_gemm_mmq_*`
/// EXPERT_GRID builds; their wide builds double it). They cover an output width in whole tiles
/// and write nothing past the last one.
pub const MOE_EXPERT_GEMM_TILE_N: usize = 64;

/// Whether an `Op::MoeFfn` of model width `ne` and gate/up GEMM width `gate_up_width`
/// (`n_ff_exp`, or twice it when gate and up are fused) can take the batched expert GEMMs: both
/// GEMM widths (`gate_up_width` for gate/up, `ne` for down) must be whole numbers of
/// [`MOE_EXPERT_GEMM_TILE_N`]. A shape that is not takes the small-m expert path instead. The
/// Vulkan adapter's batched arms and the seam's prefill chunk cap ([`MOE_SMALL_M_CHUNK_MAX_ROWS`])
/// both read this.
pub fn moe_expert_gemm_widths_ok(gate_up_width: usize, ne: usize) -> bool {
    gate_up_width.is_multiple_of(MOE_EXPERT_GEMM_TILE_N)
        && ne.is_multiple_of(MOE_EXPERT_GEMM_TILE_N)
}

/// The tallest prefill chunk the seam runs on Vulkan for a MoE model whose widths fail
/// [`moe_expert_gemm_widths_ok`], or for any MoE model on a backend that uses no packed int8 dot
/// (the batched expert GEMMs are dp4a only) or whose `moe.int8_experts` tuning switch is off, so
/// that every chunk goes through the small-m expert path: the top of the row range that path was
/// measured at (the table on
/// `moe_small_m_threshold` in infr-vulkan's adapter), which is also the ceiling of the
/// `moe.small_m` tuning range. Past it nothing has measured the path, and its per-(row, slot,
/// column) workgroups at a full default chunk are what that doc records hanging the GPU.
pub const MOE_SMALL_M_CHUNK_MAX_ROWS: usize = 64;

#[cfg(test)]
mod moe_mmq_drift_tests {
    use super::*;

    /// [`MOE_MMQ_SACT_DTYPES`] must be a strict subset of [`MOE_MMQ_DTYPES`] — a format can't need
    /// `sact` without being an mmq format at all. Catches copy-paste errors when adding a format to
    /// one list but not the other.
    #[test]
    fn sact_dtypes_subset_of_mmq_dtypes() {
        for d in MOE_MMQ_SACT_DTYPES {
            assert!(
                MOE_MMQ_DTYPES.contains(d),
                "{d:?} is in MOE_MMQ_SACT_DTYPES but not MOE_MMQ_DTYPES"
            );
        }
    }

    /// [`MOE_MMQ_PAGED_DTYPES`] must be a subset of [`MOE_MMQ_DTYPES`] — the paged batched-GEMM
    /// build only ever needs to cover a format the resident batched path already covers.
    #[test]
    fn paged_dtypes_subset_of_mmq_dtypes() {
        for d in MOE_MMQ_PAGED_DTYPES {
            assert!(
                MOE_MMQ_DTYPES.contains(d),
                "{d:?} is in MOE_MMQ_PAGED_DTYPES but not MOE_MMQ_DTYPES"
            );
        }
    }

    /// [`MOE_MMQ_PAGED_DTYPES`] "mirrors `MOE_MMQ_DTYPES` IN FULL" (see its doc: the pager is the
    /// SOLE MoE offload mechanism, so any mmq dtype can end up paged). A subset check alone lets a
    /// dtype added to `MOE_MMQ_DTYPES` but NOT the paged list stay green while silently regressing
    /// that dtype's paged prefill to the slow id-GEMV path. Assert SET EQUALITY so that drift fails
    /// the build: every `MOE_MMQ_DTYPES` member must also have a paged (`_xpg`) build listed. If a
    /// future format is deliberately unpaged, remove it here with an explicit exclusion set rather
    /// than leaving the gap silent.
    #[test]
    fn paged_dtypes_equal_mmq_dtypes() {
        for d in MOE_MMQ_DTYPES {
            assert!(
                MOE_MMQ_PAGED_DTYPES.contains(d),
                "{d:?} is in MOE_MMQ_DTYPES but has no paged (_xpg) build in MOE_MMQ_PAGED_DTYPES \
                 — its paged prefill would silently fall back to the slow id-GEMV path"
            );
        }
        // Symmetric with `paged_dtypes_subset_of_mmq_dtypes`: the two directions together pin the
        // lists to EXACTLY the same set (also catches a size drift if a dupe ever slipped a guard).
        assert_eq!(
            MOE_MMQ_PAGED_DTYPES.len(),
            MOE_MMQ_DTYPES.len(),
            "MOE_MMQ_PAGED_DTYPES and MOE_MMQ_DTYPES must be the same set"
        );
    }

    /// No duplicate entries in any of the three lists — a dupe wouldn't break `contains`-based
    /// lookups but would signal a copy-paste mistake at the point a format was added.
    #[test]
    fn no_duplicate_entries() {
        for list in [MOE_MMQ_DTYPES, MOE_MMQ_SACT_DTYPES, MOE_MMQ_PAGED_DTYPES] {
            for (i, a) in list.iter().enumerate() {
                for b in &list[i + 1..] {
                    assert_ne!(a, b, "duplicate {a:?} in an MOE_MMQ_* list");
                }
            }
        }
    }

    /// The helper predicates must agree with their backing lists (guards against the fn body and
    /// the const list drifting apart if either is hand-edited later).
    #[test]
    fn predicates_match_lists() {
        for &d in MOE_MMQ_DTYPES {
            assert!(moe_mmq_ok(d));
        }
        for &d in MOE_MMQ_SACT_DTYPES {
            assert!(moe_mmq_needs_sact(d));
        }
        for &d in MOE_MMQ_PAGED_DTYPES {
            assert!(moe_paged_mmq_ok(d));
        }
        // A format NOT in MOE_MMQ_DTYPES must read as uncovered everywhere.
        assert!(!moe_mmq_ok(DType::Iq2Xxs));
        assert!(!moe_mmq_needs_sact(DType::Iq2Xxs));
        assert!(!moe_paged_mmq_ok(DType::Iq2Xxs));
    }
}
