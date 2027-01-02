//! The attention families of the per-kernel GPU harness: the decode kernels (the
//! scalar `attn_kv` and the split-K `attn_partial` with `attn_combine`), the rows-batched split-K
//! prefill (`attn_partial_mrows_c256` and its 16-lane twin `attn_partial_mrows_c256_sg16`, with
//! `attn_combine`), the cooperative-matrix flash prefill (`attn_flash_own`, `attn_flash_warp`,
//! the head-dim-256 `attn_flash_own_bm16_hd256` and `attn_flash_combine`; the two head-dim-128
//! builds' 32-row tiles where the device's shared memory does not hold the 64-row ones), the flash
//! prefill on 8x8x16 tiles (`attn_flash_cm8`), the fma flash tile `attn_nc_fa`, latent
//! attention (`mla`, `mla_sg`) and the online-softmax `attn.comp` (`attention`). Each case runs one
//! attention op on inputs of its own, checks the one tagged kernel it dispatched and holds every
//! output to an f64 reference over the operands rounded as the tag's descriptor says.
//!
//! **The reference** ([`reference_row`]) is the softmax the descriptor defines, in f64: Q, K and
//! V rounded as declared ([`infr_core::emulate::round`], the rounding the CPU's attention
//! emulation `infr_cpu::attn_emu` applies), the scores `s_j = scale·q·k_j`, and where P is
//! declared narrow, `P_j = round(exp(s_j − m_b))` against the running max `m_b` of the key's
//! block (`kv_tile` keys), restarted at each split-K boundary as the flash kernels restart it,
//! with the row's sum over the unrounded values. The output is `o = N / D` with
//! `N = Σ c_j P_j v_j`, `D = Σ c_j e_j`, `e_j = exp(s_j − m_b)` and `c_j = exp(m_b − M)` for the
//! row's max `M`. The CPU emulation computes in f32 and sits in another crate, so the reference
//! is written here over the same descriptor fields; [`the_reference_rounds_p_against_each_blocks_running_max`]
//! holds it to [`TWO_BLOCK_ROW`], a hand-worked two-block answer whose literal the emulation's
//! own test asserts too.
//!
//! **The bound.** Write the GPU's weights as `e'_j = e_j(1 + ρ_j)` and the block factors as
//! `c'_j = c_j(1 + κ_j)` (a factor the row's final max puts on every term cancels in `N / D`).
//! Then, since `N − o·D = 0`,
//!
//! ```text
//! N' − o·D' = Σ c_j κ_j (P_j v_j − o e_j) + Σ c_j (1 + κ_j)(φ_j v_j − o e_j ρ_j) + r_N − o·r_D
//! ```
//!
//! where `φ_j` is the change in the rounded P (`e_j ρ_j` where P is not rounded) and `r_N`, `r_D`
//! the f32 accumulation of the two sums. Each part is bounded from where the kernel rounds:
//!
//! - **Q·K and the scale.** `|δs_j| <= 2·γ(L)·scale·Σ|q_i k_ji| + SCALE_ULPS·ulp(s_j)` for a dot of
//!   length `L` (any order, the harness's [`bound::BOUND_FACTOR`]), the second term the GPU's own
//!   `1/√hd` and the multiply by it. `Δ = max_j |δs_j|` bounds how far a block's running max
//!   moves.
//! - **The max and the `exp`s.** A weight passes through its own `exp` and, in an online softmax,
//!   the rescales `exp(m_old − m_new)` of the blocks after it and the combine's `exp(m_s − M)`:
//!   at most `chain` more. Each is within the Vulkan spec's `3 + 2·|x|` ulp of the `exp` of its
//!   rounded argument ([`EXP_ULPS_BASE`], [`EXP_ULPS_PER_ARG`]), and the arguments of one weight's
//!   chain sum to `M − s_j`, so `ρ_j` (P not rounded, where block and combine factors act on `N`
//!   and `D` alike) is at most `exp(|δs_j| + 2u·(M − s_j))·(1 + (3·(chain + 1) + 2·(M − s_j))·ulp) − 1`.
//!   Where P is rounded against the block max the two are kept apart: `ρ_j` carries the key's
//!   own `exp` and the block max's move (`Δ`, argument `m_b − s_j`), `κ_j` the rescales after it
//!   (`Δ`, argument `M − m_b`, `chain` of them).
//! - **P's rounding.** The reference rounds P itself, so the kernel's P equals it unless
//!   `e_j(1 ± ρ_j)` straddles a rounding boundary: there `φ_j` is one step of the narrow type,
//!   and zero elsewhere ([`narrow_step`]). The worst-case score error is loose by about `√L`,
//!   and the perturbation it puts on a weight is about twice it, more than a whole f16 step on
//!   these inputs: every key gets a step's allowance, so the worst-case bound is blind to a P
//!   fault up to about bf16 precision (a dropped rounding, P rounded against another block's
//!   max). Only the RMS catches those (below).
//! - **The online-softmax rescale and the combine.** Each block's rescale multiplies the running
//!   sums once, and the combine multiplies and adds once per split: `ops` more roundings on an
//!   output's path besides the adds across the `n` keys, so `|r_N| <= 2·γ(n + ops)·Σ c_j |P_j v_j|`
//!   and `|r_D| <= 2·γ(n + ops)·D` (every term of `D` is positive).
//! - **The normalisation** `acc / l` or `acc · (1/l)`: [`NORM_ULPS`] ulp of the output.
//!
//! So each output is held to `(2·γ(n + ops)·(mag + |o|) + T_s + T_κ) / (1 − δ_D) + NORM_ULPS·ulp(o)`,
//! with `mag = Σ c_j P_j |v_j| / D`, `T_s` the `ρ`/`φ` terms, `T_κ = Σ c_j κ_j |P_j v_j − o e_j| / D`
//! and `δ_D` the most `D` itself can move. Latent attention adds the absorbed query's dot (its
//! error joins `δs_j`) and the `wv_b` projection after the softmax (the latent output's bound
//! carried through `|wv_b|`, plus `2·γ(kv_lora + 2)` of the projection's own terms).
//!
//! **The RMS** of `err / (u · mag)` is held to [`bound::RMS_MULTIPLE`] times
//! a floor: the same RMS of a host f32 evaluation of the kernel in its own shape ([`AttnOrder`],
//! read from each shader by [`attn_order_of`]): its Q·K order, its blocks and splits, the order
//! it sums a row and accumulates P·V in, its combine and normalisation, and on an RDNA3 device
//! the WMMA accumulate of a cooperative-matrix tile
//! ([`infr_core::emulate::order::coopmat_rdna3_dot`]). The host's
//! `exp` is not the GPU's, so the floor holds the class, not the bits. Where P is rounded, a key
//! whose weight sits near a rounding boundary flips by a whole step on the GPU or on the host
//! alike, from their own score and `exp` errors, so the flips stay in both RMS figures; a dropped
//! rounding moves every key by up to half a step, which at a few hundred keys is several times
//! the flips and the f32 noise together. `measure_reduction_orders`
//! ([`measure_attention_orders`]) says whether a device sums P·V, the row and the combine in the
//! modelled order: with Q zero every score is 0 and every P exactly 1, so it checks the order of
//! the adds and nothing of the `exp`, the rescale or P's rounding, and it compares only rows
//! whose key count is a power of two, the only ones whose normalisation is exact.
//!
//! **What runs where.** The decode, 32-lane `attn_mrows`, `attn_nc_fa` (cooperative matrices
//! masked) and `attn.comp` families run on any device; the 16-lane `attn_mrows` (`_sg16`) cases
//! run where the device can pin subgroup width 16 and print SKIPPED elsewhere (such as fixed-32
//! NVIDIA devices); the flash family needs cooperative matrices and prints SKIPPED elsewhere;
//! the `attn_flash_cm8` cases need the 8x8x16 f16 tile and a pinned subgroup width of 8 and print
//! SKIPPED elsewhere, while a device that has both and whose layout probe refuses fails them;
//! latent attention runs both of its tiers where the subgroup tier's width can be pinned. Every
//! case pins the tuning parameters that pick its kernel and says which it must dispatch.
//!
//! Three modules hold what the case list cannot. [`decode`] runs the `attn_decode` builds
//! themselves, and the `attn_partial` builds decode takes with the family off, through the
//! recorder, against `attn_partial`'s shape. [`combine`] runs the replayed combines the same way,
//! at growing lengths of one recording. [`sum_order`] holds `mla_sg` to adding its two running
//! sums in one order, which no reference is needed for.
//!
//! **Planted faults** ([`a_planted_dropped_p_rounding_exceeds_the_bound`],
//! [`decode`]'s `a_planted_wrong_ring_row_exceeds_the_bound`,
//! [`a_planted_wrong_kv_tile_exceeds_the_bound`], [`a_planted_missing_q_scale_exceeds_the_bound`],
//! [`a_planted_missing_q_scale_on_the_hd256_flash_build_exceeds_the_bound`],
//! [`a_planted_mrows_missing_q_scale_exceeds_the_bound`],
//! [`a_planted_mrows_wrong_p_precision_exceeds_the_bound`]) run real kernels and score them
//! against a reference the fault would have to match; none edits a shader.

use super::{
    CoopmatUnit, Lcg, assert_built_stems_are_cased, assert_most_round, check_dispatch, rounded_of,
};
use crate::VulkanBackend;
use crate::precision_table::{TABLE, row_of};
use crate::recorder::flash_routed_build;
use half::{bf16, f16};
use infr_core::backend::{Backend, Buffer, BufferUsage};
use infr_core::emulate;
use infr_core::emulate::order::{
    AttnOrder, Combine, Norm, PvOrder, QkOrder, RowSum, adjacent_tree, coopmat_rdna3_dot,
    coopmat_rdna3_step, halving_tree, qk_lanes, row_sum,
};
use infr_core::graph::{AttnMask, Graph, Op};
use infr_core::precision::{DispatchTag, KvRead, Phase, Precision, Round};
use infr_core::tensor::{DType, TensorDesc};
use infr_testkit::bound::{self, Score};
use std::sync::Arc;

mod cases;
mod combine;
mod decode;
mod floor;
mod inputs;
mod order_checks;
mod reference;
mod run;
mod sum_order;

use cases::{
    AttnCase, DECODE_TUNE, Kind, MLA_SCALAR_TUNE, MLA_SG_TUNE, MROWS_SG16_TUNE, MROWS_SG32_TUNE,
    NC_FA_TUNE, cases, family_of, flash_tune,
};
use floor::{
    attention_floor, attention_floor_rows, attention_floor_sinks, attn_order_of, mla_floor, qk_f32,
    scale_f32,
};
use inputs::{AttnInputs, MlaInputs, attn_inputs, f32_inputs, mla_inputs, ramp_inputs};
use order_checks::compared_outputs;
use reference::{
    Roundings, RowRef, RowSpec, attention_reference, attention_reference_rows,
    attention_reference_sinks, mla_reference, mla_scale, narrow_step, reference_row, roundings,
};
pub use run::check_online_attention;
use run::{
    AttnRun, CaseInputs, Ran, case_inputs, expected_stem, reference_and_floor, run_attention,
    run_attention_family, run_case, run_mla_flash, unreachable_reason,
};

/// The case ids of the attention families, as the table's rows name them.
pub(super) const CASE_IDS: [&str; 7] = [
    "attn_decode",
    "attn_mrows",
    "attn_flash",
    "attn_flash_cm8",
    "attn_nc_fa",
    "attn_mla",
    "attn_online",
];

/// Ulps the Vulkan spec allows `exp(x)` at `x = 0`: its precision is `3 + 2·|x|` ulp.
pub(super) const EXP_ULPS_BASE: f64 = 3.0;

/// Ulps the Vulkan spec adds to `exp(x)` per unit of `|x|`.
pub(super) const EXP_ULPS_PER_ARG: f64 = 2.0;

/// Ulps of a score the scale may move it: a kernel computing its own `1/√hd` takes `inversesqrt`
/// or `sqrt` and a reciprocal (2 and 2.5 ulp in the Vulkan spec, rounded up to the next whole
/// ulp each), then the multiply by it (half an ulp, rounded up to one).
const SCALE_ULPS: f64 = 6.0;

/// Ulps of an output its normalisation may move it: a reciprocal or a division (2.5 ulp in the
/// Vulkan spec) and the multiply by the reciprocal (half an ulp).
const NORM_ULPS: f64 = 3.0;

/// The relative size of one f32 ulp at most: `2^-23`, twice the unit roundoff.
const ULP: f64 = 2.0 * bound::F32_UNIT;

/// Keys per block of the scalar decode kernel `attn_kv` (`attn_kv.comp`'s `TILE`).
const ATTN_KV_TILE: usize = 1024;

/// Fixed chunk width of the rows-batched split-K kernel (`attn_partial_mrows_c256`'s `SC_MAX`).
const ATTN_MROWS_CHUNK: usize = crate::adapter::ATTN_MROWS_CHUNK;

/// The online-softmax block of the flash and `attn_nc_fa` kernels (`BN`), which the flash
/// descriptor declares as its `kv_tile`.
const FLASH_TILE: usize = crate::recorder::FLASH_KV_TILE;

/// The online-softmax block of `attn_flash_cm8` at head dim `hd`, as its descriptor declares it.
fn flash_cm8_tile(hd: usize) -> usize {
    match crate::precision::attn_flash_cm8(hd) {
        Precision::Attention {
            kv_tile: Some(tile),
            ..
        } => tile as usize,
        other => panic!("{other:?} declares no block of keys"),
    }
}

/// Keys per online-softmax batch of `mla_sg` (`mla.comp`'s `MLA_SG_KB`).
const MLA_SG_BATCH: usize = 8;

/// The latent attention shape: DeepSeek V2/V3's ranks.
const MLA_LORA: usize = 512;
const MLA_ROPE: usize = 64;
const MLA_NOPE: usize = 128;
const MLA_VHD: usize = 128;
const MLA_NH: usize = 16;

/// The shallow and the deep KV depth of the cases.
const SHALLOW: usize = 64;
const DEEP: usize = 4096;

#[test]
#[ignore = "requires a Vulkan GPU"]
fn attn_decode_matches_its_emulation() {
    run_attention_family("attn_decode");
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn attn_mrows_matches_its_emulation() {
    run_attention_family("attn_mrows");
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn attn_flash_matches_its_emulation() {
    run_attention_family("attn_flash");
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn attn_flash_cm8_matches_its_emulation() {
    run_attention_family("attn_flash_cm8");
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn attn_nc_fa_matches_its_emulation() {
    run_attention_family("attn_nc_fa");
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn attn_mla_matches_its_emulation() {
    run_attention_family("attn_mla");
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn attn_online_matches_its_emulation() {
    run_attention_family("attn_online");
}

// ─── planted faults ───────────────────────────────────────────────────────────────────────────

/// The flash descriptor of a case: what a kernel rounding P per block declares.
const FLASH_PREC: Precision = crate::precision::ATTN_FLASH;

/// A prefill case every device can run: `attn_nc_fa`, cooperative matrices masked.
const PLANTED_NC_FA: AttnCase = AttnCase::attention(
    "attn_nc_fa",
    (64, 512, 8, 2, 128),
    "attn_nc_fa_hd128_g2",
    NC_FA_TUNE,
)
.without_coopmat();

/// `out` against the reference of `case` on `inp` under the descriptor `prec` and the scale
/// `ref_scale`, with the shape the kernel `case.stem` has.
fn score_against(
    case: &AttnCase,
    inp: &AttnInputs,
    run: &AttnRun,
    prec: &Precision,
    order: &AttnOrder,
    ref_scale: f64,
    out: &[f32],
) -> Score {
    let reference = attention_reference(case, inp, prec, order, ref_scale).expect("a reference");
    let r = roundings(prec).expect("roundings");
    let floor = attention_floor(case, inp, &r, order, run.unit, ref_scale as f32);
    let floor = reference.score(&floor).rms_ratio;
    reference.score(out).with_floor(floor)
}

/// A kernel that drops its f16 P rounding computes the flash softmax with P left in f32: what
/// `attn_nc_fa` computes, in the same 64-key blocks, with no split. So the fault is `attn_nc_fa`'s
/// real output scored against the flash descriptor's reference (P rounded per 64-key block); the
/// same output passes against its own descriptor. Faithful but for the orders: a flash kernel
/// with its cast removed would still sum on its matrix unit, which only moves the f32 noise.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn a_planted_dropped_p_rounding_exceeds_the_bound() {
    let case = PLANTED_NC_FA;
    let inp = attn_inputs(&case, 0xd09);
    let Some(r) = run_attention(&case, &inp, scale_f32(case.hd)) else {
        infr_testkit::note_skip(&"the planted dropped P rounding: no Vulkan device");
        return;
    };
    let (own, _) = check_dispatch(&r.tags, case.stem).expect("the nc_fa dispatch");
    let order = attn_order_of(case.stem, &case, Some(r.chunk));
    let scale = f64::from(scale_f32(case.hd));
    let caught = score_against(&case, &inp, &r, &FLASH_PREC, &order, scale, &r.got);
    let err = caught
        .verdict()
        .expect_err("an f32 P must exceed the f16-P bound");
    say!(
        "planted dropped P rounding on {}, caught by {}: {err}",
        r.device,
        caught_by(&caught)
    );
    let clean = score_against(&case, &inp, &r, &own, &order, scale, &r.got);
    clean
        .verdict()
        .unwrap_or_else(|why| panic!("the same output against its own descriptor: {why}"));
}

/// Which of [`Score::verdict`]'s checks a failing score fails first.
fn caught_by(s: &Score) -> &'static str {
    if s.worst_ratio > 1.0 {
        "the worst-case bound"
    } else {
        "the RMS"
    }
}

/// `prec` with its online-softmax block declared as `tile` keys.
fn with_tile(prec: Precision, tile: usize) -> Precision {
    let Precision::Attention {
        q,
        k,
        v,
        s,
        p,
        acc,
        q_scaled,
        kv_tile_aligned,
        ..
    } = prec
    else {
        panic!("{prec:?} is not an attention precision")
    };
    Precision::Attention {
        q,
        k,
        v,
        s,
        p,
        acc,
        q_scaled,
        kv_tile: Some(tile as u32),
        kv_tile_aligned,
    }
}

/// A kernel that blocks its keys by 32 while it declares 64 rounds P against the running max of
/// each half block. So the fault is a flash kernel's real output scored against the reference of
/// a 32-key tile, on inputs whose scores climb so the max moves inside most half blocks; the same
/// output passes against the declared 64. The floor is the host's in a 32-key tile as well, so the
/// harness models the wrong tile end to end, as it would for a kernel declaring 32. Faithful to a
/// tile-width bug in the softmax; a bug that also moved the split boundaries would move more.
/// It prints the same comparison on the seeded inputs, where the max settles after a few blocks
/// and the fault moves fewer P: the margin the ramp adds, and why the flash family runs each
/// build on it too. Needs a kernel that rounds P per block: on a device without cooperative
/// matrices it prints SKIPPED.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn a_planted_wrong_kv_tile_exceeds_the_bound() {
    let case = AttnCase::attention(
        "attn_flash",
        (64, 512, 8, 2, 128),
        "attn_flash_own",
        flash_tune!("true", "1"),
    );
    let inp = ramp_inputs(&case, 0x711e);
    let Some(r) = run_attention(&case, &inp, scale_f32(case.hd)) else {
        infr_testkit::note_skip(&"the planted wrong KV tile: no Vulkan device");
        return;
    };
    if !r.coopmat {
        infr_testkit::note_skip(&format_args!(
            "the planted wrong KV tile on {}: no kernel there rounds P per block of keys",
            r.device
        ));
        return;
    }
    let (prec, _) = check_dispatch(&r.tags, &r.stem).expect("the flash dispatch");
    let order = attn_order_of(&r.stem, &case, Some(r.chunk));
    let scale = f64::from(scale_f32(case.hd));
    let Precision::Attention { kv_tile, .. } = prec else {
        panic!("{prec:?}")
    };
    assert_eq!(kv_tile, Some(FLASH_TILE as u32));
    let wrong = with_tile(prec, FLASH_TILE / 2);
    // The harness believes the 32-key tile throughout: its floor blocks by 32 too, as the floor of
    // a kernel declaring 32 would. A floor blocking by the kernel's real 64 would carry the fault.
    let wrong_order = AttnOrder {
        tile: FLASH_TILE / 2,
        ..order
    };
    let caught = score_against(&case, &inp, &r, &wrong, &wrong_order, scale, &r.got);
    let err = caught
        .verdict()
        .expect_err("a 64-key tile must exceed the bound of a 32-key one");
    say!(
        "planted wrong KV tile in `{}` on {}, caught by {}: {err}",
        r.stem,
        r.device,
        caught_by(&caught)
    );
    score_against(&case, &inp, &r, &prec, &order, scale, &r.got)
        .verdict()
        .unwrap_or_else(|why| panic!("the same output against the declared tile: {why}"));
    // The same comparison on the seeded inputs, whose running max settles after a few blocks:
    // why the flash family runs each build on the ramp as well. A measurement, not a gate.
    let seeded = attn_inputs(&case, 0x711e);
    let rs = run_attention(&case, &seeded, scale_f32(case.hd)).expect("the device opened above");
    let s = score_against(&case, &seeded, &rs, &wrong, &wrong_order, scale, &rs.got);
    say!(
        "planted wrong KV tile on {}, on the seeded inputs: {} ({s})",
        rs.device,
        match s.verdict() {
            Ok(()) => "passes, unseen".to_string(),
            Err(_) => format!("caught by {}", caught_by(&s)),
        }
    );
}

/// A kernel that never multiplies its scores by the scale computes the softmax of `q·k`: exactly
/// what the real kernel computes when the op's scale is 1. So the fault is the decode split run
/// at scale 1, scored against the reference at `1/√hd`; the same output passes against a
/// reference at 1.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn a_planted_missing_q_scale_exceeds_the_bound() {
    let case = AttnCase::attention(
        "attn_decode",
        (1, 512, 32, 8, 128),
        "attn_partial",
        DECODE_TUNE,
    );
    let inp = attn_inputs(&case, 0x5ca1e);
    let Some(r) = run_attention(&case, &inp, 1.0) else {
        infr_testkit::note_skip(&"the planted missing Q scale: no Vulkan device");
        return;
    };
    let (prec, _) = check_dispatch(&r.tags, case.stem).expect("the decode dispatch");
    let order = attn_order_of(case.stem, &case, Some(r.chunk));
    let caught = score_against(
        &case,
        &inp,
        &r,
        &prec,
        &order,
        f64::from(scale_f32(case.hd)),
        &r.got,
    );
    let err = caught
        .verdict()
        .expect_err("an unscaled score must exceed the bound");
    say!(
        "planted missing Q scale on {}, caught by {}: {err}",
        r.device,
        caught_by(&caught)
    );
    // Unlike a P fault, a missing scale moves the scores far past the worst-case bound.
    assert_eq!(caught_by(&caught), "the worst-case bound", "{err}");
    score_against(&case, &inp, &r, &prec, &order, 1.0, &r.got)
        .verdict()
        .unwrap_or_else(|why| panic!("the same output against a scale of 1: {why}"));
}

/// The same missing-scale fault on the head-dim-256 flash build: run at scale 1, scored against
/// `1/√hd`, past the worst-case bound; the same output passes against scale 1.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn a_planted_missing_q_scale_on_the_hd256_flash_build_exceeds_the_bound() {
    let case = AttnCase::attention(
        "attn_flash",
        (64, 512, 8, 1, 256),
        "attn_flash_own_bm16_hd256",
        flash_tune!("false", "1"),
    );
    let inp = attn_inputs(&case, 0x5ca1e);
    let Some(r) = run_attention(&case, &inp, 1.0) else {
        infr_testkit::note_skip(&"the planted missing Q scale: no Vulkan device");
        return;
    };
    if !r.coopmat {
        infr_testkit::note_skip(&format_args!(
            "the planted missing Q scale on {}: no cooperative matrices for the flash \
             build",
            r.device
        ));
        return;
    }
    let (prec, _) = check_dispatch(&r.tags, &r.stem).expect("the flash dispatch");
    let order = attn_order_of(&r.stem, &case, Some(r.chunk));
    let caught = score_against(
        &case,
        &inp,
        &r,
        &prec,
        &order,
        f64::from(scale_f32(case.hd)),
        &r.got,
    );
    let err = caught
        .verdict()
        .expect_err("an unscaled score must exceed the bound");
    say!(
        "planted missing Q scale on {}, caught by {}: {err}",
        r.device,
        caught_by(&caught)
    );
    assert_eq!(caught_by(&caught), "the worst-case bound", "{err}");
    score_against(&case, &inp, &r, &prec, &order, 1.0, &r.got)
        .verdict()
        .unwrap_or_else(|why| panic!("the same output against a scale of 1: {why}"));
}

/// A planted V-stride fault on the 576/512 latent-attention flash build: scoring the kernel's
/// real output (values read at row stride 576 from the latent KV cache) against a reference that
/// reads values at row stride 512 from the same flat cache buffer fails the worst-case bound,
/// while the exact same output passes against the true stride-576 reference.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn a_planted_wrong_v_stride_on_the_hd576_512_flash_build_exceeds_the_bound() {
    let case = AttnCase::mla_flash(16, SHALLOW, 20, flash_tune!("true", "1"));
    let inp = attn_inputs(&case, 0x576_512);
    let scale = scale_f32(case.hd_k());
    let Some(r) = run_mla_flash(&case, &inp, scale) else {
        infr_testkit::note_skip(&"the planted wrong V stride: no Vulkan device");
        return;
    };
    if !r.coopmat {
        infr_testkit::note_skip(&format_args!(
            "the planted wrong V stride on {}: no cooperative matrices for the flash build",
            r.device
        ));
        return;
    }
    let (prec, _) = check_dispatch(&r.tags, &r.stem).expect("the 576/512 flash dispatch");
    let order = attn_order_of(&r.stem, &case, Some(r.chunk));
    let mut wrong_inp = AttnInputs {
        q: inp.q.clone(),
        k: inp.k.clone(),
        v: vec![0.0f32; inp.v.len()],
        cap: inp.cap,
    };
    // Planted fault: read each row's 512 values at stride 512 instead of stride 576 from `k`.
    let copy_len = (case.kv * case.hd).min(inp.k.len());
    wrong_inp.v[..copy_len].copy_from_slice(&inp.k[..copy_len]);
    let caught = score_against(
        &case,
        &wrong_inp,
        &r,
        &prec,
        &order,
        f64::from(scale),
        &r.got,
    );
    let err = caught
        .verdict()
        .expect_err("a stride-512 V reference must disagree with the stride-576 kernel");
    say!(
        "planted wrong V stride on {}, caught by {}: {err}",
        r.device,
        caught_by(&caught)
    );
    assert_eq!(caught_by(&caught), "the worst-case bound", "{err}");
    score_against(&case, &inp, &r, &prec, &order, f64::from(scale), &r.got)
        .verdict()
        .unwrap_or_else(|why| {
            panic!("the same output against the true stride-576 reference: {why}")
        });
}

/// The rows-batched split-K cases (`sg32` and `sg16`) used by the `attn_mrows` planted faults.
const PLANTED_MROWS_CASES: [AttnCase; 2] = [
    AttnCase::attention(
        "attn_mrows",
        (4, 512, 8, 2, 128),
        "attn_partial_mrows_c256",
        MROWS_SG32_TUNE,
    ),
    AttnCase::attention(
        "attn_mrows",
        (4, 512, 8, 2, 128),
        "attn_partial_mrows_c256_sg16",
        MROWS_SG16_TUNE,
    ),
];

/// Same missing-scale fault as [`a_planted_missing_q_scale_exceeds_the_bound`] on the rows-batched
/// split-K builds (`attn_partial_mrows_c256` and, where the device can pin 16 lanes,
/// `attn_partial_mrows_c256_sg16`): run at scale 1, scored against `1/√hd`, caught by the
/// worst-case bound; the same output passes against scale 1.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn a_planted_mrows_missing_q_scale_exceeds_the_bound() {
    for case in PLANTED_MROWS_CASES {
        let inp = attn_inputs(&case, 0x5ca1e);
        let Some(r) = run_attention(&case, &inp, 1.0) else {
            infr_testkit::note_skip(&format_args!(
                "the planted mrows missing Q scale (`{}`): no Vulkan device",
                case.stem
            ));
            return;
        };
        if let Some(why) = unreachable_reason(&case, &r) {
            infr_testkit::note_skip(&format_args!(
                "the planted mrows missing Q scale (`{}`) on {}: {why}",
                case.stem, r.device
            ));
            continue;
        }
        let (prec, _) = check_dispatch(&r.tags, case.stem).expect("the mrows dispatch");
        let order = attn_order_of(case.stem, &case, Some(r.chunk));
        let caught = score_against(
            &case,
            &inp,
            &r,
            &prec,
            &order,
            f64::from(scale_f32(case.hd)),
            &r.got,
        );
        let err = caught
            .verdict()
            .expect_err("an unscaled mrows score must exceed the bound");
        say!(
            "planted mrows missing Q scale (`{}`) on {}, caught by {}: {err}",
            case.stem,
            r.device,
            caught_by(&caught)
        );
        assert_eq!(caught_by(&caught), "the worst-case bound", "{err}");
        score_against(&case, &inp, &r, &prec, &order, 1.0, &r.got)
            .verdict()
            .unwrap_or_else(|why| panic!("`{}` against a scale of 1: {why}", case.stem));
    }
}

/// A rows-batched split-K build (`attn_partial_mrows_c256` and `_sg16` where supported) keeps P in
/// f32 (`ATTN_F32`): scoring its real output against an f16-P descriptor at its own 256-key chunk
/// width fails by the RMS, while the same output passes against its own declared `ATTN_F32`
/// descriptor.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn a_planted_mrows_wrong_p_precision_exceeds_the_bound() {
    let wrong_p = with_tile(FLASH_PREC, ATTN_MROWS_CHUNK);
    for case in PLANTED_MROWS_CASES {
        let inp = attn_inputs(&case, 0xd09);
        let Some(r) = run_attention(&case, &inp, scale_f32(case.hd)) else {
            infr_testkit::note_skip(&format_args!(
                "the planted mrows wrong P precision (`{}`): no Vulkan device",
                case.stem
            ));
            return;
        };
        if let Some(why) = unreachable_reason(&case, &r) {
            infr_testkit::note_skip(&format_args!(
                "the planted mrows wrong P precision (`{}`) on {}: {why}",
                case.stem, r.device
            ));
            continue;
        }
        let (own, _) = check_dispatch(&r.tags, case.stem).expect("the mrows dispatch");
        let order = attn_order_of(case.stem, &case, Some(r.chunk));
        let scale = f64::from(scale_f32(case.hd));
        let caught = score_against(&case, &inp, &r, &wrong_p, &order, scale, &r.got);
        let err = caught
            .verdict()
            .expect_err("an f32-P mrows output must exceed the f16-P bound");
        say!(
            "planted mrows wrong P precision (`{}`) on {}, caught by {}: {err}",
            case.stem,
            r.device,
            caught_by(&caught)
        );
        assert_eq!(caught_by(&caught), "the RMS", "{err}");
        score_against(&case, &inp, &r, &own, &order, scale, &r.got)
            .verdict()
            .unwrap_or_else(|why| panic!("`{}` against its own descriptor: {why}", case.stem));
    }
}

// ─── the shapes against the GPU ───────────────────────────────────────────────────────────────

/// The value every key but the first carries in [`exact_inputs`], in units of 2^-13: products and
/// partial sums of these are exact in f32 until the first key's [`EXACT_BIG`] joins them, so how
/// the kernel orders its adds decides which round.
const EXACT_QUANTUM: f32 = 1.0 / 8192.0;

/// The first key's value: 2^11, whose f32 spacing (2^-12) is coarser than the quantum.
const EXACT_BIG: f32 = 2048.0;

/// Inputs on which every score is equal: Q zero, so `exp(s - m)` is 1 for every key and every
/// block, and the output is the mean of the values. The values are f16-exact and non-negative (so
/// a masked key's zero product is a positive zero on the matrix unit): the first key's are
/// [`EXACT_BIG`], the others 1 to 3 quanta.
fn exact_inputs(case: &AttnCase) -> CaseInputs {
    let mut rng = Lcg::new(0xe4ac ^ case.kv as u64);
    let mut small = || (1 + rng.bits() % 3) as f32 * EXACT_QUANTUM;
    match case.kind {
        Kind::Mla { .. } => {
            let mut inp = mla_inputs(case, 1);
            inp.q.fill(0.0);
            let key_len = MLA_LORA + MLA_ROPE;
            for (j, row) in inp.cache[..case.kv * key_len]
                .chunks_mut(key_len)
                .enumerate()
            {
                for x in row {
                    *x = if j == 0 { EXACT_BIG } else { small() };
                }
            }
            // `wv_b` the identity on the first `MLA_VHD` latent columns: the output is the
            // latent mean, and the projection's sum is exact.
            inp.wv.fill(0.0);
            for h in 0..case.nh {
                for d in 0..MLA_VHD {
                    inp.wv[h * MLA_LORA * MLA_VHD + d + d * MLA_LORA] = 1.0;
                }
            }
            CaseInputs::Mla(inp)
        }
        Kind::Attention | Kind::Online | Kind::MlaFlash => {
            let mut inp = attn_inputs(case, 1);
            inp.q.fill(0.0);
            let row = case.nkv * case.hd;
            for (j, vrow) in inp.v[..case.kv * row].chunks_mut(row).enumerate() {
                for x in vrow {
                    *x = if j == 0 { EXACT_BIG } else { small() };
                }
            }
            CaseInputs::Attention(inp)
        }
    }
}

/// One case per attention shape, measured at its depths.
fn attn_order_classes() -> Vec<(&'static str, AttnCase)> {
    let a = AttnCase::attention;
    let flash = |stem, kv, tune| a("attn_flash", (64, kv, 8, 2, 128), stem, tune);
    let mla = |sg: bool, stem| AttnCase {
        family: "attn_mla",
        kind: Kind::Mla {
            sg,
            ff: false,
            bias: false,
        },
        rows: 1,
        kv: DEEP,
        nh: MLA_NH,
        nkv: 1,
        hd: MLA_LORA,
        stem,
        no_coopmat: false,
        ramp: false,
        tune: if sg { MLA_SG_TUNE } else { MLA_SCALAR_TUNE },
    };
    vec![
        (
            "attn_kv tile",
            a(
                "attn_decode",
                (1, SHALLOW, 32, 8, 128),
                "attn_kv",
                DECODE_TUNE,
            ),
        ),
        (
            "attn_partial chunks",
            a(
                "attn_decode",
                (1, DEEP, 32, 8, 128),
                "attn_partial",
                DECODE_TUNE,
            ),
        ),
        (
            "attn_partial chunks, hd 256",
            a(
                "attn_decode",
                (1, DEEP, 8, 1, 256),
                "attn_partial",
                DECODE_TUNE,
            ),
        ),
        (
            "attn_partial_mrows sg32 chunks",
            a(
                "attn_mrows",
                (4, DEEP, 8, 2, 128),
                "attn_partial_mrows_c256",
                MROWS_SG32_TUNE,
            ),
        ),
        (
            "attn_partial_mrows sg16 chunks",
            a(
                "attn_mrows",
                (4, DEEP, 8, 2, 128),
                "attn_partial_mrows_c256_sg16",
                MROWS_SG16_TUNE,
            ),
        ),
        (
            "flash own",
            flash("attn_flash_own", SHALLOW, flash_tune!("true", "1")),
        ),
        (
            "flash own, splits",
            flash("attn_flash_own", DEEP, flash_tune!("true", "4")),
        ),
        (
            "flash warp, splits",
            flash("attn_flash_warp", DEEP, flash_tune!("false", "4")),
        ),
        (
            "nc_fa blocks",
            a(
                "attn_nc_fa",
                (64, SHALLOW, 8, 2, 128),
                "attn_nc_fa_hd128_g2",
                NC_FA_TUNE,
            )
            .without_coopmat(),
        ),
        (
            "nc_fa blocks, deep",
            a(
                "attn_nc_fa",
                (64, DEEP, 8, 2, 128),
                "attn_nc_fa_hd128_g2",
                NC_FA_TUNE,
            )
            .without_coopmat(),
        ),
        ("mla_sg batches", mla(true, "mla_sg")),
        ("mla rows", mla(false, "mla")),
        (
            "attn.comp running",
            AttnCase {
                family: "attn_online",
                kind: Kind::Online,
                rows: SHALLOW,
                kv: SHALLOW,
                nh: 8,
                nkv: 2,
                hd: 128,
                stem: "attention",
                no_coopmat: false,
                ramp: false,
                tune: &[],
            },
        ),
    ]
}

/// Per attention shape, whether the GPU's output equals the host evaluation in the modelled shape
/// bit for bit, on [`exact_inputs`], over the rows that attend a power of two keys (whose
/// normalisation is exact). A measurement, called from `measure_reduction_orders`: some of these
/// orders are a compiler's choice. Asserts that the inputs made most of the compared sums round,
/// which [`order_checks`] holds on the host in every run, and that every class ran or was printed
/// as skipped.
pub(super) fn measure_attention_orders() {
    let classes = attn_order_classes();
    let (mut ran, mut skipped) = (0, 0);
    for (class, case) in &classes {
        let inp = exact_inputs(case);
        let Some(r) = run_case(case, &inp, scale_f32(case.hd)) else {
            skipped += 1;
            infr_testkit::note_skip(&format_args!(
                "attention order {class} (`{}`): no Vulkan device",
                case.stem
            ));
            continue;
        };
        let prec = match check_dispatch(&r.tags, &r.stem) {
            Ok((prec, _)) => prec,
            // Only a family the device cannot run skips; a device that runs it and dispatched
            // another kernel is a routing failure, not a missing class.
            Err(why) => match unreachable_reason(case, &r) {
                Some(reason) => {
                    skipped += 1;
                    infr_testkit::note_skip(&format_args!(
                        "attention order {class} (`{}`) on {}: {reason}",
                        case.stem, r.device
                    ));
                    continue;
                }
                None => panic!("attention order {class} on {}: {why}", r.device),
            },
        };
        let scale = scale_f32(case.hd);
        let (reference, floor, _) =
            reference_and_floor(case, &inp, r.ran(), &prec, scale, f64::from(scale))
                .unwrap_or_else(|why| panic!("{class}: {why}"));
        let compared = compared_outputs(case);
        let n = compared.len();
        let differ = compared
            .iter()
            .filter(|&&i| floor[i].to_bits() != r.got[i].to_bits())
            .count();
        let rounding = rounded_of(compared.iter().map(|&i| (reference.want[i], floor[i])));
        ran += 1;
        let verdict = if differ == 0 {
            "matches bit for bit".to_string()
        } else {
            format!("{differ} of {n} outputs differ")
        };
        say!(
            "attention order {class} (`{}` {}) on {}: {verdict}; {rounding} of {n} sums round",
            r.stem,
            case.label(),
            r.device
        );
        assert_most_round(rounding, n, class);
    }
    assert_eq!(
        ran + skipped,
        classes.len(),
        "every class ran or was listed as skipped"
    );
}

// ─── checks that need no GPU ──────────────────────────────────────────────────────────────────

/// Every stem a case expects is built, its row names the case's family and allows only attention
/// precisions, and it has a shape.
#[test]
fn every_attention_case_expects_a_built_stem_whose_row_names_its_family() {
    for case in cases()
        .iter()
        .chain(attn_order_classes().iter().map(|(_, c)| c))
    {
        assert!(
            crate::precision_table::BUILT_STEMS.contains(&case.stem),
            "{}: `{}` is not a built stem",
            case.label(),
            case.stem
        );
        assert_eq!(
            family_of(case.stem).as_deref(),
            Ok(case.family),
            "{}",
            case.stem
        );
        let row = row_of(TABLE, case.stem).unwrap();
        assert!(
            !row.allowed.is_empty()
                && row
                    .allowed
                    .iter()
                    .all(|p| matches!(p, Precision::Attention { .. })),
            "`{}`'s row allows {:?}",
            case.stem,
            row.allowed
        );
        for &p in row.allowed {
            roundings(&p).unwrap_or_else(|why| panic!("`{}`: {why}", case.stem));
        }
        attn_order_of(case.stem, case, Some(64));
    }
}

/// `stem`'s source preprocessed with the arguments the build script builds it with, its whitespace
/// collapsed, so the defines that pick its constants are the build's.
fn built_code(stem: &str) -> String {
    let args = crate::precision_table::BUILT_ARGS
        .iter()
        .find(|(s, _)| *s == stem)
        .unwrap_or_else(|| panic!("no built stem {stem}"))
        .1;
    let text = crate::shader_scan::preprocess(args);
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Every value `code` gives after each occurrence of `lead`, up to the next `end`.
fn values_after<'a>(code: &'a str, lead: &str, end: char) -> Vec<&'a str> {
    code.match_indices(lead)
        .map(|(at, l)| {
            let value = &code[at + l.len()..];
            value[..value.find(end).expect("a value ends")].trim()
        })
        .collect()
}

/// The block widths and subgroup counts [`attn_order_of`] copies from the shaders are the built
/// kernels': `attn_kv`'s `TILE`, `attn_partial_mrows_c256`/`_sg16`'s `SC` (`ATTN_MROWS_CHUNK`)
/// and `_sg16`'s `HV`/`NSG`, `attn_nc_fa`'s `BN` (the flash kernels' is `precision`'s
/// `every_flash_kernel_blocks_keys_by_the_declared_tile`) and the key step of `mla_sg`'s batch
/// loop, `MLA_SG_KB` once the preprocessor has expanded it.
#[test]
fn the_attention_block_widths_are_the_built_kernels() {
    let tile = format!("{ATTN_KV_TILE}u");
    assert_eq!(
        values_after(&built_code("attn_kv"), "const uint TILE =", ';'),
        [tile.as_str()]
    );
    let mrows_sc = format!("{ATTN_MROWS_CHUNK}u");
    for stem in ["attn_partial_mrows_c256", "attn_partial_mrows_c256_sg16"] {
        assert_eq!(
            values_after(&built_code(stem), "const uint SC =", ';'),
            [mrows_sc.as_str()],
            "{stem}"
        );
    }
    let sg16_code = built_code("attn_partial_mrows_c256_sg16");
    assert_eq!(
        values_after(&sg16_code, "const uint HD4_MAX =", ';'),
        ["uint(128) / 4u"]
    );
    assert_eq!(
        values_after(&sg16_code, "const uint HV =", ';'),
        ["HD4_MAX / uint(16)"]
    );
    assert_eq!(
        values_after(&sg16_code, "const uint NSG =", ';'),
        ["64u / uint(16)"]
    );
    let hd256_code = built_code("attn_partial_mrows_c256_hd256");
    assert_eq!(
        values_after(&hd256_code, "const uint HD4_MAX =", ';'),
        ["uint(256) / 4u"]
    );
    assert_eq!(
        values_after(&hd256_code, "const uint HV =", ';'),
        ["HD4_MAX / uint(32)"]
    );
    let bn = format!("{FLASH_TILE}u");
    for stem in [
        "attn_nc_fa_hd128_g2",
        "attn_nc_fa_hd256_g2",
        "attn_nc_fa_hd128_g2_r64",
        "attn_nc_fa_hd256_g2_r64",
    ] {
        assert_eq!(
            values_after(&built_code(stem), "const uint BN =", ';'),
            [bn.as_str()],
            "{stem}"
        );
    }
    for (stem, hd) in [
        ("attn_flash_cm8_hd128", 128),
        ("attn_flash_cm8_hd128_g2", 128),
        ("attn_flash_cm8_hd128_g4", 128),
        ("attn_flash_cm8_hd256", 256),
        ("attn_flash_cm8_hd256_g2", 256),
        ("attn_flash_cm8_hd256_g4", 256),
    ] {
        let bn = format!("{}u", flash_cm8_tile(hd));
        assert_eq!(
            values_after(&built_code(stem), "const uint BN =", ';'),
            [bn.as_str()],
            "{stem}"
        );
    }
    let batch = MLA_SG_BATCH.to_string();
    assert_eq!(
        values_after(
            &built_code("mla_sg"),
            "for (uint jj = 0u; jj < n_keys; jj +=",
            ')'
        ),
        [batch.as_str()]
    );
}

/// Every `mla_sg` build adds a batch into both of its running sums through `mla.comp`'s
/// `running_sum`, whose `precise` holds the order: a plain expression there lets a driver regroup
/// it.
#[test]
fn every_mla_sg_build_adds_into_its_running_sums_through_running_sum() {
    let stems: Vec<&str> = crate::precision_table::BUILT_STEMS
        .iter()
        .copied()
        .filter(|s| s.starts_with("mla_sg"))
        .collect();
    assert_eq!(stems.len(), 16, "{stems:?}");
    for stem in stems {
        let code = built_code(stem);
        for call in [
            "l = running_sum(l, alpha, psum);",
            "next = running_sum(vec2(sv[d], sv[d + 1u]), vec2(alpha), acc);",
        ] {
            assert!(code.contains(call), "{stem}: no `{call}`");
        }
    }
}

/// The rows of `attn_flash_cm8` name its case by prefix, so the case has to run every build under
/// them: a build added without one fails here.
#[test]
fn the_cm8_cases_run_every_cm8_build() {
    let cases = cases();
    let ours = cases.iter().filter(|c| c.family == "attn_flash_cm8");
    assert_built_stems_are_cased(
        |stem| stem.starts_with("attn_flash_cm8"),
        ours.map(|c| c.stem),
    );
}

/// Every case id is a family some case runs.
#[test]
fn every_attention_family_has_cases() {
    for id in CASE_IDS {
        assert!(cases().iter().any(|c| c.family == id), "{id} has no case");
    }
}

/// The hand-worked answer `infr_cpu::attn_emu`'s
/// `a_two_block_online_row_matches_the_hand_worked_answer` asserts too: scores `0, 1, 2, 3`, values
/// `1, 2, 3, 5`, blocks of two keys, P rounded to f16 against each block's max (1, then 3), both
/// blocks' weights `e^-1, 1` (P `0.367919921875, 1`), the first block rescaled by `e^-2`:
/// `(e^-2·(P_0 + 2) + 3·P_0 + 5) / ((1 + e^-1)(1 + e^-2))`. The same literal on both sides, so
/// either drifting goes red.
const TWO_BLOCK_ROW: f64 = 4.136648720443889;

/// The same row as one block of four keys, every P against the row's max 3.
const ONE_BLOCK_ROW: f64 = 4.1366892933128945;

/// The reference's online softmax on the CPU emulation's own known answer
/// (`infr_cpu::attn_emu`'s `a_two_block_online_row_matches_the_hand_worked_answer`): scores
/// 0, 1, 2, 3 and values 1, 2, 3, 5 in blocks of two keys, f16 P against each block's running
/// max, the sum over the unrounded P, held to [`TWO_BLOCK_ROW`], the literal that test asserts.
/// One block of four gives another answer, [`ONE_BLOCK_ROW`].
#[test]
fn the_reference_rounds_p_against_each_blocks_running_max() {
    let scores = [0.0f64, 1.0, 2.0, 3.0];
    let values = [1.0f64, 2.0, 3.0, 5.0];
    // One-element keys of value `s` against a query of 1 at a scale of 1 score `s`.
    let keys: Vec<[f64; 1]> = scores.iter().map(|&s| [s]).collect();
    let vals: Vec<[f64; 1]> = values.iter().map(|&v| [v]).collect();
    let key_refs: Vec<&[f64]> = keys.iter().map(|k| &k[..]).collect();
    let val_refs: Vec<&[f64]> = vals.iter().map(|v| &v[..]).collect();
    let row = |tile: usize, split: Option<usize>| {
        let spec = RowSpec {
            scale: 1.0,
            p: Round::F16,
            tile: Some(tile),
            split,
            dot_len: 1,
            chain: 3,
            ops: 4,
        };
        reference_row(&spec, &[1.0], &key_refs, &val_refs, &[0.0; 4], None).want[0]
    };
    let near = |got: f64, want: f64| assert!((got - want).abs() < 1e-12, "{got} against {want}");
    near(row(2, None), TWO_BLOCK_ROW);
    near(row(4, None), ONE_BLOCK_ROW);
    // A split of two restarts the running max: the first two keys round against their own max,
    // as blocks of two do, and the combine weights them as the rescale does.
    near(row(4, Some(2)), TWO_BLOCK_ROW);
}

/// The rounding allowance is one step of the narrow type where a boundary lies within the
/// perturbation, and nothing elsewhere.
#[test]
fn a_p_rounding_flip_is_allowed_only_within_reach_of_a_boundary() {
    // 1 + 2^-11 is the f16 midpoint between 1 and 1 + 2^-10.
    let mid = 1.0 + 2f64.powi(-11);
    assert_eq!(narrow_step(Round::F16, mid, 1e-7), 2f64.powi(-10));
    assert_eq!(narrow_step(Round::F16, 1.0 + 2f64.powi(-12), 1e-7), 0.0);
    // Unrounded, the step is the perturbation itself.
    assert!((narrow_step(Round::None, mid, 1e-3) / (2e-3 * mid) - 1.0).abs() < 1e-12);
}

/// The host evaluation of each kernel's shape passes the bound on the cases' own inputs: the
/// bound holds f32 arithmetic in that shape, which is what a correct kernel is.
#[test]
fn the_host_shapes_pass_the_bound() {
    for case in cases() {
        if case.kv > DEEP || case.rows * case.kv > 64 * 512 {
            continue; // the deep cases cost minutes on the host; the GPU run holds them
        }
        let prec = row_of(TABLE, case.stem).unwrap().allowed[0];
        let inp = case_inputs(&case, 0x5f);
        let order = attn_order_of(case.stem, &case, Some(64));
        let units: &[CoopmatUnit] = if order.qk == QkOrder::Coopmat || order.pv == PvOrder::Coopmat
        {
            &[
                CoopmatUnit::Rdna3,
                CoopmatUnit::Rdna4,
                CoopmatUnit::Xe1,
                CoopmatUnit::Unmodelled,
            ]
        } else {
            &[CoopmatUnit::Unmodelled]
        };
        for &unit in units {
            let ran = Ran {
                stem: case.stem,
                chunk: crate::attn_chunk::static_chunk(case.kv, 64),
                unit,
                rows: None,
            };
            let scale = scale_f32(case.hd);
            let (reference, floor, _) =
                reference_and_floor(&case, &inp, ran, &prec, scale, f64::from(scale)).unwrap();
            let s = reference.score(&floor);
            assert!(
                s.worst_ratio <= 1.0,
                "{} `{}` {unit:?}: {s}",
                case.label(),
                case.stem
            );
        }
    }
}

/// The planted faults on the host: the shapes with P left in f32, with a 32-key tile against the
/// declared 64, and without the scale, each fail the check of the correct reference (the
/// dropped rounding and the wrong tile by the RMS against the floor of the correct shape, the
/// missing scale by the worst-case bound too), where the correct shape passes it.
#[test]
fn the_planted_faults_on_the_host_exceed_the_bound() {
    let case = PLANTED_NC_FA;
    let inp = attn_inputs(&case, 0xd09);
    let flash = roundings(&FLASH_PREC).unwrap();
    let order = attn_order_of("attn_flash_own", &case, None);
    let scale = scale_f32(case.hd);
    let unit = CoopmatUnit::Unmodelled;
    let reference =
        attention_reference(&case, &inp, &FLASH_PREC, &order, f64::from(scale)).unwrap();
    let floor = reference
        .score(&attention_floor(&case, &inp, &flash, &order, unit, scale))
        .rms_ratio;
    let judge = |what: &str, s: Score| {
        let s = s.with_floor(floor);
        say!("host {what}: {s}");
        s
    };
    let clean = judge(
        "correct shape",
        reference.score(&attention_floor(&case, &inp, &flash, &order, unit, scale)),
    );
    clean.verdict().unwrap();
    let dropped = Roundings {
        p: Round::None,
        ..flash
    };
    let s = judge(
        "dropped P rounding",
        reference.score(&attention_floor(&case, &inp, &dropped, &order, unit, scale)),
    );
    assert!(s.rms_ratio > 2.0 * s.rms_limit(), "{s}");
    // The kernel blocks by 64; the harness believes 32 throughout, its floor included, as the
    // GPU test does.
    let ramp = ramp_inputs(&case, 0x711e);
    let wrong = with_tile(FLASH_PREC, FLASH_TILE / 2);
    let wrong_order = AttnOrder {
        tile: FLASH_TILE / 2,
        ..order
    };
    let wrong_ref =
        attention_reference(&case, &ramp, &wrong, &wrong_order, f64::from(scale)).unwrap();
    let ramp_floor = wrong_ref
        .score(&attention_floor(
            &case,
            &ramp,
            &flash,
            &wrong_order,
            unit,
            scale,
        ))
        .rms_ratio;
    let right = attention_floor(&case, &ramp, &flash, &order, unit, scale);
    let s = wrong_ref.score(&right).with_floor(ramp_floor);
    say!("host wrong KV tile: {s}");
    assert!(s.rms_ratio > 2.0 * s.rms_limit(), "{s}");
    let unscaled = attention_floor(&case, &inp, &flash, &order, unit, 1.0);
    let s = judge("missing Q scale", reference.score(&unscaled));
    assert!(s.worst_ratio > 4.0, "{s}");
}

/// Every flash case, under its own pins, expects one build on each fixture device, named here
/// per device: at head dim 128 the 32-row tiles on the 32 KB ones and the 64-row ones on the 64 KB
/// ones, and the 16-row head-dim-256 build on all of them.
#[test]
fn every_flash_case_expects_the_tile_each_fixture_device_holds() {
    const BM32: (&str, &str) = ("attn_flash_warp_bm32", "attn_flash_own_bm32");
    const BM64: (&str, &str) = ("attn_flash_warp", "attn_flash_own");
    let classes = attn_order_classes();
    for (id, (warp, own)) in [
        ("rx9060xt-amdwin", BM32),
        ("rx7900xtx-amdwin", BM32),
        ("rx9060xt-radv", BM64),
        ("rx7900xtx-radv", BM64),
    ] {
        let facts = crate::tuning::tests::fixture(id);
        let mut seen = 0;
        for case in cases()
            .iter()
            .chain(classes.iter().map(|(_, c)| c))
            .filter(|c| c.family == "attn_flash")
        {
            let mut cfg = infr_core::config::Config::default();
            for (key, value) in case.tune {
                cfg.kernels.vulkan.tune.pin(key, value);
            }
            let tuning = crate::tuning::resolve::resolve(&facts, &cfg)
                .expect("resolves")
                .tuning;
            let want = match case.stem {
                "attn_flash_warp" => warp,
                "attn_flash_own" => own,
                "attn_flash_own_bm16_hd256" => "attn_flash_own_bm16_hd256",
                "attn_flash_own_bm16_hd576_512" => "attn_flash_own_bm16_hd576_512",
                other => panic!("no name listed for `{other}`"),
            };
            let got = expected_stem(case, facts.max_shared_memory, tuning.flash_force_bm32);
            assert_eq!(got, want, "{id}: {}", case.label());
            assert_eq!(family_of(&got).as_deref(), Ok(case.family), "{got}");
            attn_order_of(&got, case, Some(64));
            seen += 1;
        }
        assert!(seen > 0, "{id}: no flash case");
    }
}

/// A 64-row flash build is expected from exactly its shared-memory need up, and its 32-row tile
/// one byte under it.
#[test]
fn the_expected_flash_tile_turns_at_each_builds_shared_memory_need() {
    for (stem, shared, want) in [
        ("attn_flash_warp", 62_207, "attn_flash_warp_bm32"),
        ("attn_flash_warp", 62_208, "attn_flash_warp"),
        ("attn_flash_own", 37_631, "attn_flash_own_bm32"),
        ("attn_flash_own", 37_632, "attn_flash_own"),
    ] {
        assert_eq!(
            flash_routed_build(stem, shared, 64, false),
            want,
            "{stem} with {shared} B"
        );
    }
}

/// On [`exact_inputs`] the shapes' sums round where order matters, and the reference is their
/// exact mean.
#[test]
fn the_exact_inputs_make_the_shapes_round() {
    let case = AttnCase::attention(
        "attn_decode",
        (1, DEEP, 32, 8, 128),
        "attn_partial",
        DECODE_TUNE,
    );
    let CaseInputs::Attention(inp) = exact_inputs(&case) else {
        unreachable!()
    };
    let prec = row_of(TABLE, case.stem).unwrap().allowed[0];
    let r = roundings(&prec).unwrap();
    let order = attn_order_of(case.stem, &case, Some(128));
    let floor = attention_floor(
        &case,
        &inp,
        &r,
        &order,
        CoopmatUnit::Unmodelled,
        scale_f32(case.hd),
    );
    let reference =
        attention_reference(&case, &inp, &prec, &order, f64::from(scale_f32(case.hd))).unwrap();
    let rounding = floor
        .iter()
        .zip(&reference.want)
        .filter(|&(&f, &w)| f64::from(f) != w)
        .count();
    assert!(rounding * 2 > floor.len(), "{rounding} of {}", floor.len());
}

/// The modelled `attn_partial_mrows` 32-lane (`Lanes32` + `BlockSubgroups(2)`) and 16-lane
/// (`Lanes16` + `BlockSubgroups(4)`) orders are genuinely distinct on both Q·K and P·V, so
/// `measure_reduction_orders` tells the two builds apart on [`exact_inputs`], and the host-side
/// planted faults catch a wrong P precision and a missing Q scale on both orders.
#[test]
fn attn_mrows_sg32_and_sg16_orders_are_distinct() {
    let [sg32_case, sg16_case] = PLANTED_MROWS_CASES;
    let prec = row_of(TABLE, sg32_case.stem).unwrap().allowed[0];
    let r = roundings(&prec).unwrap();
    let scale = scale_f32(sg32_case.hd);
    let o32 = attn_order_of(sg32_case.stem, &sg32_case, None);
    let o16 = attn_order_of(sg16_case.stem, &sg16_case, None);

    // 1. On `exact_inputs` (Q = 0, so scores are 0 and P = 1), `BlockSubgroups(2)` and
    //    `BlockSubgroups(4)` both round on most outputs and disagree with each other.
    let exact_case = AttnCase::attention(
        "attn_mrows",
        (4, DEEP, 8, 2, 128),
        "attn_partial_mrows_c256",
        MROWS_SG32_TUNE,
    );
    let CaseInputs::Attention(exact) = exact_inputs(&exact_case) else {
        unreachable!()
    };
    let f32_exact = attention_floor(
        &exact_case,
        &exact,
        &r,
        &o32,
        CoopmatUnit::Unmodelled,
        scale,
    );
    let f16_exact = attention_floor(
        &exact_case,
        &exact,
        &r,
        &o16,
        CoopmatUnit::Unmodelled,
        scale,
    );
    let ref_exact =
        attention_reference(&exact_case, &exact, &prec, &o32, f64::from(scale)).unwrap();
    let last_row = (exact_case.rows - 1) * exact_case.nh * exact_case.hd;
    let n = exact_case.nh * exact_case.hd;
    let round32 = f32_exact[last_row..]
        .iter()
        .zip(&ref_exact.want[last_row..])
        .filter(|&(&f, &w)| f64::from(f) != w)
        .count();
    let round16 = f16_exact[last_row..]
        .iter()
        .zip(&ref_exact.want[last_row..])
        .filter(|&(&f, &w)| f64::from(f) != w)
        .count();
    let differ = f32_exact[last_row..]
        .iter()
        .zip(&f16_exact[last_row..])
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    assert!(round32 * 2 > n, "sg32 rounded {round32} of {n}");
    assert!(round16 * 2 > n, "sg16 rounded {round16} of {n}");
    assert!(
        differ * 2 > n,
        "sg32 and sg16 must disagree on exact_inputs: only {differ} of {n} differ"
    );

    // 2. On seeded hd=128 inputs, `QkOrder::Lanes32` and `QkOrder::Lanes16` disagree.
    let inp = attn_inputs(&sg32_case, 0xd09);
    let q0 = &inp.q[..sg32_case.hd];
    let qk_differ = (0..sg32_case.kv)
        .filter(|&j| {
            let k = &inp.k[j * sg32_case.nkv * sg32_case.hd..][..sg32_case.hd];
            qk_f32(QkOrder::Lanes32, CoopmatUnit::Unmodelled, q0, k).to_bits()
                != qk_f32(QkOrder::Lanes16, CoopmatUnit::Unmodelled, q0, k).to_bits()
        })
        .count();
    assert!(
        qk_differ > 0,
        "Lanes32 and Lanes16 Q·K must differ on hd=128"
    );

    // 3. Host-side planted faults on both orders: wrong P precision (f16 P at mrows's own 256-key
    //    chunk width) fails by RMS, missing Q scale fails by worst-case bound, and clean passes.
    let wrong_p_prec = with_tile(FLASH_PREC, ATTN_MROWS_CHUNK);
    let flash_r = roundings(&wrong_p_prec).unwrap();
    for (case, order) in [(sg32_case, o32), (sg16_case, o16)] {
        let own_ref = attention_reference(&case, &inp, &prec, &order, f64::from(scale)).unwrap();
        let own_out = attention_floor(&case, &inp, &r, &order, CoopmatUnit::Unmodelled, scale);
        let own_floor = own_ref.score(&own_out).rms_ratio;
        own_ref
            .score(&own_out)
            .with_floor(own_floor)
            .verdict()
            .unwrap();

        let flash_ref =
            attention_reference(&case, &inp, &wrong_p_prec, &order, f64::from(scale)).unwrap();
        let flash_floor = flash_ref
            .score(&attention_floor(
                &case,
                &inp,
                &flash_r,
                &order,
                CoopmatUnit::Unmodelled,
                scale,
            ))
            .rms_ratio;
        let wrong_p = flash_ref.score(&own_out).with_floor(flash_floor);
        assert!(
            wrong_p.rms_ratio > 2.0 * wrong_p.rms_limit(),
            "`{}` wrong P: {wrong_p}",
            case.stem
        );

        let unscaled = attention_floor(&case, &inp, &r, &order, CoopmatUnit::Unmodelled, 1.0);
        let missing_scale = own_ref.score(&unscaled).with_floor(own_floor);
        assert!(
            missing_scale.worst_ratio > 4.0,
            "`{}` missing scale: {missing_scale}",
            case.stem
        );
    }
}
