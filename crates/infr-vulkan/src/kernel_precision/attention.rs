//! The attention families of the per-kernel GPU harness (plan 23 S5f): the decode kernels (the
//! scalar `attn_kv` and the split-K `attn_partial` with `attn_combine`), the rows-batched split-K
//! prefill (`attn_partial_mrows_c256` and its 16-lane twin `attn_partial_mrows_c256_sg16`, with
//! `attn_combine`), the cooperative-matrix flash prefill (`attn_flash_own`, `attn_flash_warp` and
//! `attn_flash_combine`; the two flash builds' 32-row tiles where the device's shared memory does
//! not hold the 64-row ones), the fma flash tile `attn_nc_fa`, latent attention (`mla`, `mla_sg`)
//! and the online-softmax `attn.comp` (`attention`). Each case runs one attention op on inputs of
//! its own, checks the one tagged kernel it dispatched and holds every output to an f64 reference
//! over the operands rounded as the tag's descriptor says.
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
//! latent attention runs both of its tiers where the subgroup tier's width can be pinned. Every
//! case pins the tuning parameters that pick its kernel and says which it must dispatch.
//!
//! **Planted faults** ([`a_planted_dropped_p_rounding_exceeds_the_bound`],
//! [`a_planted_wrong_kv_tile_exceeds_the_bound`], [`a_planted_missing_q_scale_exceeds_the_bound`],
//! [`a_planted_mrows_missing_q_scale_exceeds_the_bound`],
//! [`a_planted_mrows_wrong_p_precision_exceeds_the_bound`]) run real kernels and score them
//! against a reference the fault would have to match; none edits a shader.

use super::{check_dispatch, CoopmatUnit, Lcg};
use crate::precision_table::{row_of, TABLE};
use crate::recorder::flash_routed_build;
use crate::VulkanBackend;
use half::{bf16, f16};
use infr_core::backend::{Backend, Buffer, BufferUsage};
use infr_core::emulate;
use infr_core::emulate::order::{
    adjacent_tree, coopmat_rdna3_dot, coopmat_rdna3_step, halving_tree, qk_lanes, row_sum,
    AttnOrder, Combine, Norm, PvOrder, QkOrder, RowSum,
};
use infr_core::graph::{AttnMask, Graph, Op};
use infr_core::precision::{DispatchTag, KvRead, Phase, Precision, Round};
use infr_core::tensor::{DType, TensorDesc};
use infr_testkit::bound::{self, Score};
use std::sync::Arc;

/// The case ids of the attention families, as the table's rows name them.
pub(super) const CASE_IDS: [&str; 6] = [
    "attn_decode",
    "attn_mrows",
    "attn_flash",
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

// ─── cases ────────────────────────────────────────────────────────────────────────────────────

/// What a case dispatches through.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    /// `Op::Attention` through the adapter.
    Attention,
    /// `Op::Mla` through the adapter; `sg` pins the subgroup tier.
    Mla { sg: bool },
    /// `Recorder::attention` (`attn.comp`), which no graph op reaches.
    Online,
}

/// One attention op to run.
#[derive(Clone, Copy, Debug)]
struct AttnCase {
    family: &'static str,
    kind: Kind,
    /// Query rows, the last at position `kv - 1`.
    rows: usize,
    /// Keys in the cache.
    kv: usize,
    nh: usize,
    nkv: usize,
    hd: usize,
    /// The kernel the case must dispatch.
    stem: &'static str,
    /// Cooperative matrices masked off for the run.
    no_coopmat: bool,
    /// Runs on [`ramp_inputs`], whose running max moves inside many half blocks, in place of
    /// [`attn_inputs`].
    ramp: bool,
    /// Tuning parameters pinned for the run.
    tune: &'static [(&'static str, &'static str)],
}

impl AttnCase {
    fn label(&self) -> String {
        match self.kind {
            Kind::Mla { sg } => format!(
                "mla{} rows={} kv={} nh={}",
                if sg { "_sg" } else { "" },
                self.rows,
                self.kv,
                self.nh
            ),
            _ => format!(
                "rows={} kv={} nh={} nkv={} hd={}{}",
                self.rows,
                self.kv,
                self.nh,
                self.nkv,
                self.hd,
                if self.ramp { " ramp" } else { "" }
            ),
        }
    }

    /// The query row's absolute position.
    fn pos(&self) -> usize {
        self.kv - self.rows
    }

    /// The flash split count the case pins (`attn_flash.splits`), or 1.
    fn splits(&self) -> usize {
        self.tune
            .iter()
            .find(|(k, _)| *k == "attn_flash.splits")
            .map_or(1, |(_, v)| v.parse().expect("a split count"))
    }

    const fn attention(
        family: &'static str,
        (rows, kv, nh, nkv, hd): (usize, usize, usize, usize, usize),
        stem: &'static str,
        tune: &'static [(&'static str, &'static str)],
    ) -> Self {
        Self {
            family,
            kind: Kind::Attention,
            rows,
            kv,
            nh,
            nkv,
            hd,
            stem,
            no_coopmat: false,
            ramp: false,
            tune,
        }
    }

    const fn on_ramp(self) -> Self {
        Self { ramp: true, ..self }
    }

    const fn without_coopmat(self) -> Self {
        Self {
            no_coopmat: true,
            ..self
        }
    }
}

/// The decode split's chunk floor, pinned so the chunk does not move with a device's row.
const DECODE_TUNE: &[(&str, &str)] = &[("attn_split.decode_min_chunk", "64")];

/// The rows-batched split-K tier (`attn_partial_mrows_c256`, one head per workgroup, 32-lane
/// subgroups): forces the tier on and raises `attn_flash.min_rows` to 64 so shapes below 64 rows
/// always land on `attn_partial_mrows_c256` regardless of device tuning rows.
const MROWS_SG32_TUNE: &[(&str, &str)] = &[
    ("attn_mrows.mode", "force"),
    ("attn_mrows.gqa_heads", "1"),
    ("attn_mrows.subgroup", "32"),
    ("attn_flash.min_rows", "64"),
];

/// The 16-lane twin (`attn_partial_mrows_c256_sg16`, four 16-lane subgroups per workgroup).
/// Devices that cannot pin subgroup width 16 resolve `attn_mrows.subgroup` back to 32 and skip.
const MROWS_SG16_TUNE: &[(&str, &str)] = &[
    ("attn_mrows.mode", "force"),
    ("attn_mrows.gqa_heads", "1"),
    ("attn_mrows.subgroup", "16"),
    ("attn_flash.min_rows", "64"),
];

/// The flash parameters that pick a build, pinned to one path: `row_own` takes `attn_flash_own`,
/// the rest keep the bm=64 warp tile without the fold, the subgroup-row and cm2 builds.
macro_rules! flash_tune {
    ($row_own:literal, $splits:literal) => {
        &[
            ("attn_flash.row_own", $row_own),
            ("attn_flash.splits", $splits),
            ("attn_flash.warp", "true"),
            ("attn_flash.force_bm32", "false"),
            ("attn_flash.sg_rows", "false"),
            ("attn_flash.gqa_fold", "false"),
            ("attn_flash.coopmat2", "false"),
            ("attn_flash.stage", "false"),
            ("attn_flash.kv_bda", "false"),
            ("attn_flash.fresh_acc", "false"),
        ]
    };
}

/// `attn_nc_fa`'s build: two heads a workgroup of 32 rows and the unrolled P·V loop.
const NC_FA_TUNE: &[(&str, &str)] = &[
    ("attn_nc_fa.gqa_heads", "2"),
    ("attn_nc_fa.rows", "32"),
    ("attn_nc_fa.pv_unroll8", "true"),
];

const MLA_SG_TUNE: &[(&str, &str)] = &[("mla.sg_enabled", "true")];
const MLA_SCALAR_TUNE: &[(&str, &str)] = &[("mla.sg_enabled", "false")];

/// Every case. Head dims and GQA ratios are the models': 128 with 4 query heads a KV head
/// (Qwen3, Llama 3), 64 (Llama 3.2 1B), 256 with 8 (Gemma 3).
fn cases() -> Vec<AttnCase> {
    let a = AttnCase::attention;
    let mla = |rows, kv, sg: bool, stem| AttnCase {
        family: "attn_mla",
        kind: Kind::Mla { sg },
        rows,
        kv,
        nh: MLA_NH,
        nkv: 1,
        hd: MLA_LORA,
        stem,
        no_coopmat: false,
        ramp: false,
        tune: if sg { MLA_SG_TUNE } else { MLA_SCALAR_TUNE },
    };
    let online = |rows, nh, nkv, hd| AttnCase {
        family: "attn_online",
        kind: Kind::Online,
        rows,
        kv: rows,
        nh,
        nkv,
        hd,
        stem: "attention",
        no_coopmat: false,
        ramp: false,
        tune: &[],
    };
    vec![
        // Decode: at most one chunk's keys take the scalar kernel, more the split.
        a(
            "attn_decode",
            (1, SHALLOW, 32, 8, 128),
            "attn_kv",
            DECODE_TUNE,
        ),
        a(
            "attn_decode",
            (1, 512, 32, 8, 128),
            "attn_partial",
            DECODE_TUNE,
        ),
        a(
            "attn_decode",
            (1, DEEP, 32, 8, 128),
            "attn_partial",
            DECODE_TUNE,
        ),
        a(
            "attn_decode",
            (1, DEEP, 32, 8, 64),
            "attn_partial",
            DECODE_TUNE,
        ),
        a(
            "attn_decode",
            (1, DEEP, 8, 1, 256),
            "attn_partial",
            DECODE_TUNE,
        ),
        a(
            "attn_decode",
            (1, 16384, 32, 8, 128),
            "attn_partial",
            DECODE_TUNE,
        ),
        // Rows-batched split-K (`attn_partial_mrows_c256`, 32-lane and 16-lane builds): full 4-row
        // group, ragged last row-group with a non-multiple-of-chunk tail, deep KV at hd 128 and 64
        // (hd 64 exercises the `d4 < hd4` guard on sg16's second vec4), and the default 8192 min_kv.
        a(
            "attn_mrows",
            (4, 512, 8, 2, 128),
            "attn_partial_mrows_c256",
            MROWS_SG32_TUNE,
        ),
        a(
            "attn_mrows",
            (7, 512 + 77, 8, 2, 128),
            "attn_partial_mrows_c256",
            MROWS_SG32_TUNE,
        ),
        a(
            "attn_mrows",
            (4, DEEP, 8, 2, 128),
            "attn_partial_mrows_c256",
            MROWS_SG32_TUNE,
        ),
        a(
            "attn_mrows",
            (4, DEEP, 8, 4, 64),
            "attn_partial_mrows_c256",
            MROWS_SG32_TUNE,
        ),
        a(
            "attn_mrows",
            (4, 8192, 8, 2, 128),
            "attn_partial_mrows_c256",
            MROWS_SG32_TUNE,
        ),
        a(
            "attn_mrows",
            (4, 512, 8, 2, 128),
            "attn_partial_mrows_c256_sg16",
            MROWS_SG16_TUNE,
        ),
        a(
            "attn_mrows",
            (7, 512 + 77, 8, 2, 128),
            "attn_partial_mrows_c256_sg16",
            MROWS_SG16_TUNE,
        ),
        a(
            "attn_mrows",
            (4, DEEP, 8, 2, 128),
            "attn_partial_mrows_c256_sg16",
            MROWS_SG16_TUNE,
        ),
        a(
            "attn_mrows",
            (4, DEEP, 8, 4, 64),
            "attn_partial_mrows_c256_sg16",
            MROWS_SG16_TUNE,
        ),
        a(
            "attn_mrows",
            (4, 8192, 8, 2, 128),
            "attn_partial_mrows_c256_sg16",
            MROWS_SG16_TUNE,
        ),
        // Flash prefill: one split at shallow depth, four at depth; the accumulator-O and the
        // shared-O builds.
        a(
            "attn_flash",
            (64, SHALLOW, 8, 2, 128),
            "attn_flash_own",
            flash_tune!("true", "1"),
        ),
        a(
            "attn_flash",
            (64, DEEP, 8, 2, 128),
            "attn_flash_own",
            flash_tune!("true", "4"),
        ),
        a(
            "attn_flash",
            (64, DEEP, 8, 2, 128),
            "attn_flash_warp",
            flash_tune!("false", "4"),
        ),
        a(
            "attn_flash",
            (128, 512, 8, 2, 128),
            "attn_flash_warp",
            flash_tune!("false", "1"),
        ),
        // Each flash build again on scores that climb along the keys: on the seeded inputs a
        // row's running max settles after a few blocks, so a kernel rounding P against another
        // block's max than it declares moves fewer P there than here, where the max moves inside
        // every half block at 512 keys and many of them at 4096 ([`ramp_inputs`],
        // [`a_planted_wrong_kv_tile_exceeds_the_bound`]).
        a(
            "attn_flash",
            (64, 512, 8, 2, 128),
            "attn_flash_own",
            flash_tune!("true", "1"),
        )
        .on_ramp(),
        a(
            "attn_flash",
            (64, DEEP, 8, 2, 128),
            "attn_flash_own",
            flash_tune!("true", "4"),
        )
        .on_ramp(),
        a(
            "attn_flash",
            (64, DEEP, 8, 2, 128),
            "attn_flash_warp",
            flash_tune!("false", "4"),
        )
        .on_ramp(),
        // The fma flash tile, cooperative matrices masked so every device takes it.
        a(
            "attn_nc_fa",
            (64, SHALLOW, 8, 2, 128),
            "attn_nc_fa_hd128_g2",
            NC_FA_TUNE,
        )
        .without_coopmat(),
        a(
            "attn_nc_fa",
            (64, DEEP, 8, 2, 128),
            "attn_nc_fa_hd128_g2",
            NC_FA_TUNE,
        )
        .without_coopmat(),
        a(
            "attn_nc_fa",
            (64, DEEP, 8, 4, 64),
            "attn_nc_fa_hd128_g2",
            NC_FA_TUNE,
        )
        .without_coopmat(),
        a(
            "attn_nc_fa",
            (64, 512, 8, 1, 256),
            "attn_nc_fa_hd256_g2",
            NC_FA_TUNE,
        )
        .without_coopmat(),
        // Latent attention, both tiers.
        mla(1, SHALLOW, true, "mla_sg"),
        mla(1, DEEP, true, "mla_sg"),
        mla(4, 512, true, "mla_sg"),
        mla(1, SHALLOW, false, "mla"),
        mla(1, DEEP, false, "mla"),
        // `attn.comp` attends its own rows: as many keys as rows.
        online(SHALLOW, 8, 2, 128),
        online(512, 8, 2, 64),
    ]
}

/// The table's case id for the row of `stem`.
fn family_of(stem: &str) -> Result<&'static str, String> {
    let row = row_of(TABLE, stem)?;
    row.case
        .ok_or_else(|| format!("the row of `{stem}` names no case"))
}

// ─── inputs ───────────────────────────────────────────────────────────────────────────────────

/// A value uniform in `[-a, a)` from `rng`, rounded as `round` says.
fn uniform(rng: &mut Lcg, a: f32, round: Round) -> f32 {
    let u = (rng.bits() & 0xFF_FFFF) as f32 / (1u64 << 24) as f32;
    emulate::round(round, (2.0 * u - 1.0) * a)
}

/// A value uniform in `[-a, a)` from `rng`, rounded to f16.
fn uniform_f16(rng: &mut Lcg, a: f32) -> f32 {
    uniform(rng, a, Round::F16)
}

/// The spread of Q's and K's elements: uniform in `[-QK_SPREAD, QK_SPREAD)`, so the scaled
/// scores have a standard deviation near 2 whatever the head dim, and a row's weights run from
/// near one down past `exp(-8)`, as a model's do.
const QK_SPREAD: f32 = 2.5;

/// The decades the values span, with random signs.
const V_DECADES: f32 = 2.0;

/// One attention op's operands, as the GPU reads them: Q `[rows, nh, hd]` (f16 values, uploaded
/// as f32 and cast in the graph), K and V `[cap, nkv, hd]` in f16.
struct AttnInputs {
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    /// The cache's rows: `kv` rounded up to the 256-row tile every kernel may over-read.
    cap: usize,
}

/// The cache rows a case allocates.
fn cache_rows(kv: usize) -> usize {
    kv.div_ceil(256) * 256
}

/// Seeded operands for `case`, f16 values. Rows past `kv` in the cache are zero.
fn attn_inputs(case: &AttnCase, seed: u64) -> AttnInputs {
    inputs_rounded(case, seed, Round::F16)
}

/// Seeded operands for `case` whose values are f32's own, most of them not f16 values: for
/// `attn.comp`, which reads Q, K and V in f32 (`ATTN_F32_Q`), so a kernel that rounded any of
/// them narrower would move its output.
fn f32_inputs(case: &AttnCase, seed: u64) -> AttnInputs {
    inputs_rounded(case, seed, Round::None)
}

fn inputs_rounded(case: &AttnCase, seed: u64, round: Round) -> AttnInputs {
    let mut rng = Lcg::new(seed ^ (case.rows * 7919 + case.kv * 31 + case.hd) as u64);
    let cap = cache_rows(case.kv);
    let q = (0..case.rows * case.nh * case.hd)
        .map(|_| uniform(&mut rng, QK_SPREAD, round))
        .collect();
    let live = case.kv * case.nkv * case.hd;
    let mut k = vec![0.0f32; cap * case.nkv * case.hd];
    let mut v = k.clone();
    for x in &mut k[..live] {
        *x = uniform(&mut rng, QK_SPREAD, round);
    }
    for x in &mut v[..live] {
        *x = emulate::round(round, rng.value(false, V_DECADES));
    }
    AttnInputs { q, k, v, cap }
}

/// Operands whose scores climb along the keys: every Q element near one and every key a ramp
/// that raises the scaled score by `RAMP_SCORES` over the cache, plus noise on each score. Across
/// a 32-key half block the rise is `32·RAMP_SCORES / kv`: at a few hundred keys that is far
/// above the noise, so a row's running max moves inside every half block; at thousands it is
/// near the noise, and the max moves inside many half blocks, not all. A kernel that blocks keys
/// by another width than it declares then rounds much of its P against another max. The rise is
/// gentle enough that a row's weight spreads over a few dozen keys.
const RAMP_SCORES: f32 = 8.0;

/// The noise on the ramp's Q and K elements.
const RAMP_NOISE: f32 = 0.05;

fn ramp_inputs(case: &AttnCase, seed: u64) -> AttnInputs {
    let mut inp = attn_inputs(case, seed);
    let mut rng = Lcg::new(seed ^ 0x7a3d);
    for x in &mut inp.q {
        *x = emulate::round(Round::F16, 1.0 + uniform_f16(&mut rng, RAMP_NOISE));
    }
    let step = RAMP_SCORES / (case.kv as f32 * (case.hd as f32).sqrt());
    let row = case.nkv * case.hd;
    for (j, krow) in inp.k[..case.kv * row].chunks_mut(row).enumerate() {
        for x in krow {
            *x = emulate::round(
                Round::F16,
                step * j as f32 + uniform_f16(&mut rng, RAMP_NOISE),
            );
        }
    }
    inp
}

/// The latent attention operands: Q `[rows, nh, nope + rope]` (f32, its rope half zero), the
/// latent cache `[cap, lora + rope]` in f16, and the f32 absorption and output weights.
struct MlaInputs {
    q: Vec<f32>,
    cache: Vec<f32>,
    wk: Vec<f32>,
    wv: Vec<f32>,
    cap: usize,
}

/// Seeded latent attention operands. The rope half of Q is zero, so the rotation the kernel
/// applies to it (a transcendental pair of plan 23 S5g's) leaves it zero, and the scores are the
/// absorbed query's dot with the latent half alone. The weights are scaled so the absorbed query
/// is about Q's size.
fn mla_inputs(case: &AttnCase, seed: u64) -> MlaInputs {
    let mut rng = Lcg::new(seed ^ (case.rows * 7919 + case.kv) as u64);
    let qd = MLA_NOPE + MLA_ROPE;
    let mut q = vec![0.0f32; case.rows * case.nh * qd];
    for head in q.chunks_mut(qd) {
        for x in &mut head[..MLA_NOPE] {
            *x = uniform_f16(&mut rng, QK_SPREAD);
        }
    }
    let key_len = MLA_LORA + MLA_ROPE;
    let cap = cache_rows(case.kv);
    let mut cache = vec![0.0f32; cap * key_len];
    for x in &mut cache[..case.kv * key_len] {
        *x = uniform_f16(&mut rng, QK_SPREAD);
    }
    let wscale = 1.0 / (MLA_NOPE as f32).sqrt();
    let wk = (0..case.nh * MLA_LORA * MLA_NOPE)
        .map(|_| rng.value(false, 1.0) * wscale)
        .collect();
    let wv = (0..case.nh * MLA_LORA * MLA_VHD)
        .map(|_| rng.value(false, 1.0) / (MLA_LORA as f32).sqrt())
        .collect();
    MlaInputs {
        q,
        cache,
        wk,
        wv,
        cap,
    }
}

// ─── the reference and its bound ──────────────────────────────────────────────────────────────

/// `x` rounded to the narrow type `r` names, from f64 directly.
fn narrow(r: Round, x: f64) -> f64 {
    match r {
        Round::None => x,
        Round::F16 => f16::from_f64(x).to_f64(),
        Round::Bf16 => bf16::from_f64(x).to_f64(),
    }
}

/// How far the rounding of `x` to `r` can move when `x` moves by up to `rel` of itself: zero
/// where no rounding boundary lies within `x(1 ± rel)`, else the distance between the two
/// values the rounding reaches. Rounding is monotone, so the two ends tell.
fn narrow_step(r: Round, x: f64, rel: f64) -> f64 {
    narrow(r, x * (1.0 + rel)) - narrow(r, x * (1.0 - rel))
}

/// What the descriptor says the kernel rounds, as the reference applies it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Roundings {
    q: Round,
    k: Round,
    v: Round,
    p: Round,
    tile: Option<usize>,
}

/// The roundings `prec` declares, or why the reference cannot follow it: the three-pass
/// attention's scaled Q has no case here (`B-S5F-LEFT`).
fn roundings(prec: &Precision) -> Result<Roundings, String> {
    let Precision::Attention {
        q,
        k,
        v,
        s,
        p,
        q_scaled,
        kv_tile,
        ..
    } = *prec
    else {
        return Err(format!("{prec:?} is not an attention precision"));
    };
    if s != Round::None || q_scaled {
        return Err(format!(
            "{prec:?} stores its scores or scales Q: the three-pass attention, which this harness has no case for (B-S5F-LEFT)"
        ));
    }
    // A case's cache is f16 (or f32 for `attn.comp`), so a value read as stored is exact and one
    // decoded inline is rounded to f16.
    let read = |r: KvRead| match r {
        KvRead::Stored => Round::None,
        KvRead::F16Inline => Round::F16,
    };
    Ok(Roundings {
        q,
        k: read(k),
        v: read(v),
        p,
        tile: kv_tile.map(|t| t as usize),
    })
}

/// How the reference forms one row's softmax and how wide its bound is.
#[derive(Clone, Copy, Debug)]
struct RowSpec {
    scale: f64,
    /// What P is rounded to before P·V.
    p: Round,
    /// Keys per online-softmax block, `None` for the row at once.
    tile: Option<usize>,
    /// Keys per split-K partial, each restarting its running max (flash's `ksplit`).
    split: Option<usize>,
    /// The length of the Q·K dot.
    dot_len: usize,
    /// The most rescale `exp`s a weight passes through after its own.
    chain: usize,
    /// Roundings on an output's accumulate path besides the adds across keys.
    ops: usize,
}

/// One row's reference: per output, the value, the magnitude `Σ c_j P_j |v_j| / D` the RMS
/// unit is taken in, and the bound.
#[derive(Clone, Debug, Default)]
struct RowRef {
    want: Vec<f64>,
    mag: Vec<f64>,
    bound: Vec<f64>,
}

impl RowRef {
    fn extend(&mut self, other: RowRef) {
        self.want.extend(other.want);
        self.mag.extend(other.mag);
        self.bound.extend(other.bound);
    }

    /// `got` against the reference. Nothing is taken off the error before the RMS: no attention
    /// kernel here stores its output narrow, and P's flips stay in (the module doc).
    fn score(&self, got: &[f32]) -> Score {
        let none = vec![0.0; got.len()];
        bound::score_each(got, &self.want, &self.mag, &self.bound, &none)
    }
}

/// The f64 softmax of `q` over the attended `keys` and `vals`, and its bound (the module doc).
/// `extra_ds[j]` is any score error besides the dot's own (latent attention's absorbed query).
fn reference_row(
    spec: &RowSpec,
    q: &[f64],
    keys: &[&[f64]],
    vals: &[&[f64]],
    extra_ds: &[f64],
) -> RowRef {
    let n = keys.len();
    assert!(n > 0 && vals.len() == n && extra_ds.len() == n);
    let width = vals[0].len();
    let gamma_dot = bound::BOUND_FACTOR * bound::gamma(spec.dot_len);
    let (mut s, mut ds) = (Vec::with_capacity(n), Vec::with_capacity(n));
    for (k, &extra) in keys.iter().zip(extra_ds) {
        let (mut dot, mut abs) = (0.0f64, 0.0f64);
        for (a, b) in q.iter().zip(k.iter()) {
            dot += a * b;
            abs += (a * b).abs();
        }
        let sj = spec.scale * dot;
        s.push(sj);
        ds.push(gamma_dot * spec.scale * abs + SCALE_ULPS * ULP * sj.abs() + extra);
    }
    let delta = ds.iter().copied().fold(0.0, f64::max);
    let row_max = s.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let rounds = spec.p != Round::None;
    // Each key's running max: its block's, within its split. Without a rounded P the blocks only
    // regroup the same `exp(s_j - M)`, so every key takes the row's.
    let mut m = vec![row_max; n];
    if rounds {
        let seg = spec.split.unwrap_or(n);
        let tile = spec.tile.unwrap_or(n);
        for s0 in (0..n).step_by(seg) {
            let s1 = (s0 + seg).min(n);
            let mut run = f64::NEG_INFINITY;
            for b0 in (s0..s1).step_by(tile) {
                let b1 = (b0 + tile).min(s1);
                run = s[b0..b1].iter().copied().fold(run, f64::max);
                m[b0..b1].fill(run);
            }
        }
    }
    let c: Vec<f64> = m.iter().map(|&mj| (mj - row_max).exp()).collect();
    let e: Vec<f64> = (0..n).map(|j| (s[j] - m[j]).exp()).collect();
    let p: Vec<f64> = e.iter().map(|&x| narrow(spec.p, x)).collect();
    let d: f64 = (0..n).map(|j| c[j] * e[j]).sum();
    let exp_rel = |x: f64, count: f64| (EXP_ULPS_BASE * count + EXP_ULPS_PER_ARG * x) * ULP;
    let (mut rho, mut kappa, mut flip) = (vec![0.0; n], vec![0.0; n], vec![0.0; n]);
    for j in 0..n {
        if rounds {
            let x = m[j] - s[j];
            rho[j] = (ds[j] + delta + ULP * x).exp() * (1.0 + exp_rel(x, 1.0)) - 1.0;
            let y = row_max - m[j];
            kappa[j] = (delta + ULP * y).exp() * (1.0 + exp_rel(y, spec.chain as f64)) - 1.0;
            flip[j] = narrow_step(spec.p, e[j], rho[j]);
        } else {
            let z = row_max - s[j];
            rho[j] = (ds[j] + ULP * z).exp() * (1.0 + exp_rel(z, (spec.chain + 1) as f64)) - 1.0;
        }
    }
    let kmax = kappa.iter().copied().fold(0.0, f64::max);
    let rmax = rho.iter().copied().fold(0.0, f64::max);
    let g_acc = bound::BOUND_FACTOR * bound::gamma(n + spec.ops);
    let shrink = 1.0 / (1.0 - (rmax + kmax + g_acc));
    let mut out = RowRef::default();
    for dim in 0..width {
        let (mut num, mut mag) = (0.0f64, 0.0f64);
        for j in 0..n {
            num += c[j] * p[j] * vals[j][dim];
            mag += (c[j] * p[j] * vals[j][dim]).abs();
        }
        let (o, mag) = (num / d, mag / d);
        let (mut soft, mut flips, mut blocks) = (0.0f64, 0.0f64, 0.0f64);
        for j in 0..n {
            let v = vals[j][dim];
            if rounds {
                soft += c[j] * e[j] * rho[j] * o.abs();
                flips += c[j] * flip[j] * v.abs();
                blocks += c[j] * kappa[j] * (p[j] * v - o * e[j]).abs();
            } else {
                soft += c[j] * e[j] * rho[j] * (v - o).abs();
            }
        }
        let flips = flips * (1.0 + kmax) / d * shrink;
        let soft = soft * (1.0 + kmax) / d;
        let accumulate = g_acc * (mag + o.abs());
        out.want.push(o);
        out.mag.push(mag);
        out.bound
            .push((accumulate + soft + blocks / d) * shrink + flips + NORM_ULPS * ULP * o.abs());
    }
    out
}

/// The reference spec of a kernel's row: its descriptor's roundings, and how many rescales and
/// combine steps its shape puts on a weight and an output (from [`attn_order_of`]).
fn row_spec(order: &AttnOrder, r: &Roundings, scale: f64, dot_len: usize, n: usize) -> RowSpec {
    let tile = order.tile.min(n.max(1));
    let blocks = n.div_ceil(tile).max(1);
    let splits = order.split.map_or(1, |s| n.div_ceil(s).max(1));
    RowSpec {
        scale,
        p: r.p,
        tile: r.tile,
        split: order.split.filter(|_| r.p != Round::None),
        dot_len,
        // The blocks after a weight's own, and the combine's.
        chain: blocks + 1,
        // A rescale multiply per block and a multiply-add per split in the combine, and the
        // combine's own multiply.
        ops: blocks + 2 * splits + 1,
    }
}

/// The f64 copy of `xs` rounded as `r` says.
fn rounded(r: Round, xs: &[f32]) -> Vec<f64> {
    xs.iter()
        .map(|&x| f64::from(emulate::round(r, x)))
        .collect()
}

/// The reference of an `Op::Attention` case run under `prec` with shape `order`: every query row
/// and head, in the output's order. `scale` is the scale the op was given.
fn attention_reference(
    case: &AttnCase,
    inp: &AttnInputs,
    prec: &Precision,
    order: &AttnOrder,
    scale: f64,
) -> Result<RowRef, String> {
    let r = roundings(prec)?;
    let (q, k, v) = (
        rounded(r.q, &inp.q),
        rounded(r.k, &inp.k),
        rounded(r.v, &inp.v),
    );
    let hd = case.hd;
    let mut out = RowRef::default();
    for row in 0..case.rows {
        let n = case.pos() + row + 1;
        for h in 0..case.nh {
            let kvh = h / (case.nh / case.nkv);
            let at = |j: usize| (j * case.nkv + kvh) * hd;
            let keys: Vec<&[f64]> = (0..n).map(|j| &k[at(j)..at(j) + hd]).collect();
            let vals: Vec<&[f64]> = (0..n).map(|j| &v[at(j)..at(j) + hd]).collect();
            let qh = &q[(row * case.nh + h) * hd..][..hd];
            let spec = row_spec(order, &r, scale, hd, n);
            out.extend(reference_row(&spec, qh, &keys, &vals, &vec![0.0; n]));
        }
    }
    Ok(out)
}

/// The reference of a latent attention case: the absorbed query `wk_bᵀ·q_nope` exact, its error
/// bound carried into each score, the softmax over the latent cache, and the `wv_b` projection
/// with the latent output's bound carried through it.
fn mla_reference(
    case: &AttnCase,
    inp: &MlaInputs,
    prec: &Precision,
    order: &AttnOrder,
) -> Result<RowRef, String> {
    let r = roundings(prec)?;
    let key_len = MLA_LORA + MLA_ROPE;
    let qd = MLA_NOPE + MLA_ROPE;
    let q = rounded(r.q, &inp.q);
    let cache = rounded(r.k, &inp.cache);
    let scale = mla_scale();
    let gamma_absorb = bound::BOUND_FACTOR * bound::gamma(MLA_NOPE);
    let gamma_proj = bound::BOUND_FACTOR * bound::gamma(MLA_LORA + 2);
    let mut out = RowRef::default();
    for row in 0..case.rows {
        let n = case.pos() + row + 1;
        let keys: Vec<&[f64]> = (0..n).map(|j| &cache[j * key_len..][..key_len]).collect();
        let vals: Vec<&[f64]> = (0..n).map(|j| &cache[j * key_len..][..MLA_LORA]).collect();
        for h in 0..case.nh {
            let qn = &q[(row * case.nh + h) * qd..][..MLA_NOPE];
            let mut qf = vec![0.0f64; key_len];
            let mut dq = vec![0.0f64; key_len];
            for (lat, (qf, dq)) in qf.iter_mut().zip(&mut dq).take(MLA_LORA).enumerate() {
                let w = &inp.wk[(h * MLA_LORA + lat) * MLA_NOPE..][..MLA_NOPE];
                let (mut sum, mut abs) = (0.0, 0.0);
                for (&a, &b) in w.iter().zip(qn) {
                    sum += f64::from(a) * b;
                    abs += (f64::from(a) * b).abs();
                }
                *qf = sum;
                *dq = gamma_absorb * abs;
            }
            let extra: Vec<f64> = keys
                .iter()
                .map(|k| {
                    scale
                        * dq.iter()
                            .zip(k.iter())
                            .map(|(a, b)| a * b.abs())
                            .sum::<f64>()
                })
                .collect();
            let spec = row_spec(order, &r, scale, key_len, n);
            let lat = reference_row(&spec, &qf, &keys, &vals, &extra);
            for d in 0..MLA_VHD {
                let w = |i: usize| f64::from(inp.wv[h * MLA_LORA * MLA_VHD + i + d * MLA_LORA]);
                let (mut want, mut mag, mut bnd, mut terms) = (0.0, 0.0, 0.0, 0.0);
                for i in 0..MLA_LORA {
                    let wi = w(i);
                    want += lat.want[i] * wi;
                    terms += (lat.want[i] * wi).abs();
                    mag += lat.mag[i] * wi.abs();
                    bnd += lat.bound[i] * wi.abs();
                }
                out.want.push(want);
                out.mag.push(mag + terms);
                out.bound.push(bnd + gamma_proj * terms);
            }
        }
    }
    Ok(out)
}

/// Latent attention's score scale: `1/√(nope + rope)`, as DeepSeek V2/V3 set it.
fn mla_scale() -> f64 {
    1.0 / ((MLA_NOPE + MLA_ROPE) as f64).sqrt()
}

// ─── the floor: each kernel's shape in f32 ────────────────────────────────────────────────────

/// The shape of `stem`, from its shader, for a case of `case` with the flash splits it pins, on a
/// device that took `chunk` keys a decode chunk (read by `attn_partial` alone, which panics
/// without it). A stem with no entry panics, so a case for a new kernel cannot run with a guessed
/// shape.
fn attn_order_of(stem: &str, case: &AttnCase, chunk: Option<usize>) -> AttnOrder {
    let flash_split =
        |kv: usize, splits: usize| (kv.div_ceil(splits)).div_ceil(FLASH_TILE) * FLASH_TILE;
    match stem {
        "attn_kv" => AttnOrder {
            qk: QkOrder::Sequential,
            tile: ATTN_KV_TILE,
            split: None,
            rowsum: RowSum::Halving64,
            pv: PvOrder::BlockSequential,
            combine: Combine::None,
            norm: Norm::MulInv,
        },
        "attn_partial" => {
            let chunk = chunk.expect("`attn_partial`'s shape needs the run's decode chunk");
            AttnOrder {
                qk: QkOrder::Lanes32,
                tile: chunk,
                split: Some(chunk),
                rowsum: RowSum::Halving64,
                pv: if case.hd <= 128 {
                    PvOrder::BlockSubgroups(2)
                } else {
                    PvOrder::BlockSequential
                },
                combine: Combine::Chunks,
                norm: Norm::MulInv,
            }
        }
        "attn_partial_mrows_c256" => AttnOrder {
            qk: QkOrder::Lanes32,
            tile: ATTN_MROWS_CHUNK,
            split: Some(ATTN_MROWS_CHUNK),
            rowsum: RowSum::Halving64,
            pv: PvOrder::BlockSubgroups(2),
            combine: Combine::Chunks,
            norm: Norm::MulInv,
        },
        "attn_partial_mrows_c256_sg16" => AttnOrder {
            qk: QkOrder::Lanes16,
            tile: ATTN_MROWS_CHUNK,
            split: Some(ATTN_MROWS_CHUNK),
            rowsum: RowSum::Halving64,
            pv: PvOrder::BlockSubgroups(4),
            combine: Combine::Chunks,
            norm: Norm::MulInv,
        },
        // A flash tile's rows (`BM_TILE`) size its workgroup and arrays and set `qmax`, so `kvend`:
        // a smaller tile stops sooner, skipping only fully masked blocks. Keys keep their order.
        "attn_flash_own" | "attn_flash_own_bm32" | "attn_flash_warp" | "attn_flash_warp_bm32" => {
            AttnOrder {
                qk: QkOrder::Coopmat,
                tile: FLASH_TILE,
                split: Some(flash_split(case.kv, case.splits())),
                rowsum: RowSum::Cluster4x16,
                pv: PvOrder::Coopmat,
                combine: Combine::Flash,
                norm: Norm::Div,
            }
        }
        "attn_nc_fa_hd128_g2" | "attn_nc_fa_hd256_g2" => AttnOrder {
            qk: QkOrder::Sequential,
            tile: FLASH_TILE,
            split: None,
            rowsum: RowSum::Threads8x8,
            pv: PvOrder::BlockSequential,
            combine: Combine::None,
            norm: Norm::Div,
        },
        "attention" => AttnOrder {
            qk: QkOrder::Sequential,
            tile: 1,
            split: None,
            rowsum: RowSum::Sequential,
            pv: PvOrder::Running,
            combine: Combine::None,
            norm: Norm::Div,
        },
        // Latent attention's score and projection orders are its own ([`mla_floor_head`]); the
        // softmax is one batch of `MLA_SG_BATCH` keys at a time, or the row at once.
        "mla_sg" => AttnOrder {
            qk: QkOrder::Sequential,
            tile: MLA_SG_BATCH,
            split: None,
            rowsum: RowSum::Sequential,
            pv: PvOrder::BlockSequential,
            combine: Combine::None,
            norm: Norm::MulInv,
        },
        "mla" => AttnOrder {
            qk: QkOrder::Sequential,
            tile: usize::MAX,
            split: None,
            rowsum: RowSum::Sequential,
            pv: PvOrder::Running,
            combine: Combine::None,
            norm: Norm::MulInv,
        },
        other => panic!("no attention shape for `{other}`: read its shader and add it"),
    }
}

/// The f32 Q·K of `stem`'s shape, before the scale.
fn qk_f32(order: QkOrder, unit: CoopmatUnit, q: &[f32], k: &[f32]) -> f32 {
    // RDNA4's accumulate is fitted on the GEMM tiles only (`coopmat_rdna4_dot`): an attention tile
    // on it is floored as sequential, like an unmodelled unit.
    match (order, unit) {
        (QkOrder::Sequential, _)
        | (QkOrder::Coopmat, CoopmatUnit::Unmodelled | CoopmatUnit::Rdna4) => {
            q.iter().zip(k).fold(0.0f32, |acc, (a, b)| acc + a * b)
        }
        (QkOrder::Coopmat, CoopmatUnit::Rdna3) => coopmat_rdna3_dot(q, k, 1),
        (QkOrder::Lanes32, _) => qk_lanes(q, k, 32),
        (QkOrder::Lanes16, _) => qk_lanes(q, k, 16),
    }
}

/// One split's online softmax in f32: its max, row sum and P·V accumulator.
struct Partial {
    m: f32,
    l: f32,
    acc: Vec<f32>,
}

/// One row of a kernel of shape `order`, in f32: the scores `s` (scaled) of the attended keys,
/// their values `vals`, P rounded to `p`, on a device whose coopmat unit is `unit`.
fn floor_row(
    order: &AttnOrder,
    unit: CoopmatUnit,
    p_round: Round,
    s: &[f32],
    vals: &[&[f32]],
) -> Vec<f32> {
    let n = s.len();
    let width = vals[0].len();
    let seg = order.split.unwrap_or(n).max(1);
    let partials: Vec<Partial> = (0..n)
        .step_by(seg)
        .map(|s0| {
            let s1 = (s0 + seg).min(n);
            let mut part = Partial {
                m: f32::NEG_INFINITY,
                l: 0.0,
                acc: vec![0.0; width],
            };
            let tile = order.tile.min(s1 - s0).max(1);
            for b0 in (s0..s1).step_by(tile) {
                let b1 = (b0 + tile).min(s1);
                let m_new = s[b0..b1].iter().fold(part.m, |a, &x| a.max(x));
                let corr = if part.m == f32::NEG_INFINITY {
                    0.0
                } else {
                    (part.m - m_new).exp()
                };
                let p: Vec<f32> = s[b0..b1].iter().map(|&x| (x - m_new).exp()).collect();
                part.l = part.l * corr + row_sum(order.rowsum, &p);
                let pr: Vec<f32> = p.iter().map(|&x| emulate::round(p_round, x)).collect();
                for (d, acc) in part.acc.iter_mut().enumerate() {
                    let term = |i: usize| pr[i] * vals[b0 + i][d];
                    *acc = match order.pv {
                        PvOrder::BlockSequential => {
                            *acc * corr + (0..pr.len()).fold(0.0f32, |a, i| a + term(i))
                        }
                        PvOrder::BlockSubgroups(subgroups) => {
                            let part = |sg: usize| {
                                (sg..pr.len())
                                    .step_by(subgroups)
                                    .fold(0.0f32, |a, i| a + term(i))
                            };
                            let sum = (1..subgroups).fold(part(0), |a, sg| a + part(sg));
                            *acc * corr + sum
                        }
                        PvOrder::Running => (0..pr.len()).fold(*acc * corr, |a, i| a + term(i)),
                        PvOrder::Coopmat => {
                            let start = *acc * corr;
                            match unit {
                                CoopmatUnit::Rdna3 => {
                                    pr.chunks(2).enumerate().fold(start, |a, (c, pair)| {
                                        let at = |i: usize| {
                                            pair.get(i).map_or((f16::ZERO, f16::ZERO), |&pv| {
                                                (
                                                    f16::from_f32(pv),
                                                    f16::from_f32(vals[b0 + 2 * c + i][d]),
                                                )
                                            })
                                        };
                                        coopmat_rdna3_step(a, [at(0), at(1)])
                                    })
                                }
                                CoopmatUnit::Unmodelled | CoopmatUnit::Rdna4 => {
                                    (0..pr.len()).fold(start, |a, i| a + term(i))
                                }
                            }
                        }
                    };
                }
                part.m = m_new;
            }
            part
        })
        .collect();
    match order.combine {
        Combine::None => {
            let [part] = partials.as_slice() else {
                panic!("{} partials without a combine", partials.len())
            };
            match order.norm {
                Norm::Div => part.acc.iter().map(|&a| a / part.l).collect(),
                Norm::MulInv => {
                    let inv = 1.0 / part.l;
                    part.acc.iter().map(|&a| a * inv).collect()
                }
            }
        }
        Combine::Chunks | Combine::Flash => {
            let big_m = partials.iter().fold(f32::NEG_INFINITY, |a, p| a.max(p.m));
            let w: Vec<f32> = partials.iter().map(|p| (p.m - big_m).exp()).collect();
            let l = partials
                .iter()
                .zip(&w)
                .fold(0.0f32, |a, (p, &w)| a + p.l * w);
            (0..width)
                .map(|d| {
                    let acc = partials
                        .iter()
                        .zip(&w)
                        .filter(|(_, &w)| w != 0.0)
                        .fold(0.0f32, |a, (p, &w)| a + p.acc[d] * w);
                    if order.combine == Combine::Flash {
                        acc / l
                    } else {
                        acc * (1.0 / l)
                    }
                })
                .collect()
        }
    }
}

/// The scale a kernel multiplies its scores by: the host's `1/√hd` in f32, which the decode
/// kernels are given and the others compute alike up to [`SCALE_ULPS`].
fn scale_f32(hd: usize) -> f32 {
    1.0 / (hd as f32).sqrt()
}

/// The host f32 output of an `Op::Attention` case in its kernel's shape, every row and head.
fn attention_floor(
    case: &AttnCase,
    inp: &AttnInputs,
    r: &Roundings,
    order: &AttnOrder,
    unit: CoopmatUnit,
    scale: f32,
) -> Vec<f32> {
    let hd = case.hd;
    let q: Vec<f32> = inp.q.iter().map(|&x| emulate::round(r.q, x)).collect();
    let k: Vec<f32> = inp.k.iter().map(|&x| emulate::round(r.k, x)).collect();
    let v: Vec<f32> = inp.v.iter().map(|&x| emulate::round(r.v, x)).collect();
    let mut out = Vec::with_capacity(case.rows * case.nh * hd);
    for row in 0..case.rows {
        let n = case.pos() + row + 1;
        for h in 0..case.nh {
            let kvh = h / (case.nh / case.nkv);
            let at = |j: usize| (j * case.nkv + kvh) * hd;
            let qh = &q[(row * case.nh + h) * hd..][..hd];
            let s: Vec<f32> = (0..n)
                .map(|j| qk_f32(order.qk, unit, qh, &k[at(j)..at(j) + hd]) * scale)
                .collect();
            let vals: Vec<&[f32]> = (0..n).map(|j| &v[at(j)..at(j) + hd]).collect();
            out.extend(floor_row(order, unit, r.p, &s, &vals));
        }
    }
    out
}

/// The host f32 output of a latent attention case in its kernel's shape: the absorbed query in
/// order, each score a lane sum (`mla_sg`: 32 lanes of strided columns, a subgroup add, then the
/// 4 subgroups in order; `mla`: 128 lanes and a halving tree), the softmax of [`floor_row`], and
/// the projection `Σ_i (sv_i · inv) · wv_b` in order.
fn mla_floor(case: &AttnCase, inp: &MlaInputs, order: &AttnOrder) -> Vec<f32> {
    let key_len = MLA_LORA + MLA_ROPE;
    let qd = MLA_NOPE + MLA_ROPE;
    let scale = mla_scale() as f32;
    let sg = case.stem == "mla_sg";
    let mut out = Vec::with_capacity(case.rows * case.nh * MLA_VHD);
    for row in 0..case.rows {
        let n = case.pos() + row + 1;
        for h in 0..case.nh {
            let qn = &inp.q[(row * case.nh + h) * qd..][..MLA_NOPE];
            let mut sq = vec![0.0f32; key_len];
            for (lat, x) in sq.iter_mut().take(MLA_LORA).enumerate() {
                let w = &inp.wk[(h * MLA_LORA + lat) * MLA_NOPE..][..MLA_NOPE];
                *x = w.iter().zip(qn).fold(0.0f32, |a, (&w, &q)| a + w * q);
            }
            let lane_part = |k: &[f32], tid: usize| {
                (tid..key_len)
                    .step_by(128)
                    .fold(0.0f32, |a, d| a + sq[d] * k[d])
            };
            let s: Vec<f32> = (0..n)
                .map(|j| {
                    let k = &inp.cache[j * key_len..][..key_len];
                    let dot = if sg {
                        (0..4).fold(0.0f32, |a, g| {
                            a + adjacent_tree((0..32).map(|l| lane_part(k, g * 32 + l)).collect())
                        })
                    } else {
                        halving_tree((0..128).map(|t| lane_part(k, t)).collect())
                    };
                    dot * scale
                })
                .collect();
            let vals: Vec<&[f32]> = (0..n)
                .map(|j| &inp.cache[j * key_len..][..MLA_LORA])
                .collect();
            let lat = floor_row(order, CoopmatUnit::Unmodelled, Round::None, &s, &vals);
            for d in 0..MLA_VHD {
                out.push((0..MLA_LORA).fold(0.0f32, |a, i| {
                    a + lat[i] * inp.wv[h * MLA_LORA * MLA_VHD + i + d * MLA_LORA]
                }));
            }
        }
    }
    out
}

// ─── running a case ───────────────────────────────────────────────────────────────────────────

/// What one run produced.
struct AttnRun {
    got: Vec<f32>,
    /// The one kernel the case expects on this device ([`expected_stem`]).
    stem: String,
    tags: Vec<DispatchTag>,
    /// The device ran cooperative matrices for this run.
    coopmat: bool,
    /// `mla_sg`'s tier was open to the run (`kernels::mla_sg_tier`: the device pins the subgroup
    /// width its fixup sums, and the case left `mla.sg_enabled` on).
    mla_sg: bool,
    /// The subgroup width `attn_mrows` resolved to on this device (16 only where the device can
    /// pin 16; 32 otherwise).
    mrows_sg: u32,
    /// The device's coopmat unit, as far as a floor models it.
    unit: CoopmatUnit,
    /// The keys a decode chunk took (`attn_split.decode_min_chunk` and the static chunk policy).
    chunk: usize,
    /// The device's name, architecture bucket and driver.
    device: String,
}

/// A backend for `case`, with recording on, or `None` where no device opens.
fn backend(case: &AttnCase) -> Option<VulkanBackend> {
    let mut cfg = infr_testkit::env_config();
    cfg.kernels.vulkan.coopmat &= !case.no_coopmat;
    for (key, value) in case.tune {
        cfg.kernels.vulkan.tune.pin(key, value);
    }
    let be = infr_testkit::gpu_or_skip_noted(VulkanBackend::new_with(Arc::new(cfg)))?;
    be.record_precision();
    be.op_phase(if case.rows == 1 {
        Phase::Decode
    } else {
        Phase::Prefill
    });
    Some(be)
}

/// The kernel `case` expects on a device with `shared` bytes of shared memory and
/// `attn_flash.force_bm32` at `force_bm32`: `case.stem`, which names a flash case's 64-row build,
/// or the tile the recorder takes instead of it ([`flash_routed_build`]).
fn expected_stem(case: &AttnCase, shared: u32, force_bm32: bool) -> String {
    if case.family == "attn_flash" {
        flash_routed_build(case.stem, shared, case.rows, force_bm32)
    } else {
        case.stem.to_string()
    }
}

/// What a run read off its backend, beside its output.
fn finish(be: &VulkanBackend, case: &AttnCase, got: Vec<f32>) -> AttnRun {
    let report = be.precision();
    let phase = report.phase(if case.rows == 1 {
        Phase::Decode
    } else {
        Phase::Prefill
    });
    assert!(phase.untagged.is_empty(), "untagged dispatches: {phase}");
    assert!(
        phase.inconsistent.is_empty(),
        "inconsistent dispatches: {phase}"
    );
    let facts = &be.tuning_report().device;
    AttnRun {
        got,
        stem: expected_stem(
            case,
            be.max_shared_memory_bytes(),
            be.tuning().flash_force_bm32,
        ),
        tags: be.precision_log().tags(),
        coopmat: be.caps().f16_coopmat(),
        mla_sg: crate::kernels::mla_sg_tier(be.tuning(), be.caps()),
        mrows_sg: be.tuning().attn_mrows_subgroup,
        unit: CoopmatUnit::of(facts.arch),
        chunk: crate::attn_chunk::static_chunk(case.kv, be.tuning().attn_decode_min_chunk),
        device: format!(
            "{} ({}, {})",
            facts.name,
            facts.arch,
            facts.driver.as_deref().unwrap_or("no driver id")
        ),
    }
}

/// Run an `Op::Attention` case on `inp` with the score scale `scale`. Q is uploaded as f32 and
/// cast to the f16 tensor attention reads (exact: its values are f16), and the output read back
/// through a copy, so Q and the output are internal tensors as the flash tier needs.
fn run_attention(case: &AttnCase, inp: &AttnInputs, scale: f32) -> Option<AttnRun> {
    let be = backend(case)?;
    let n = case.rows * case.nh * case.hd;
    let cache = inp.cap * case.nkv * case.hd;
    let mut g = Graph::new();
    let qin = g.input(TensorDesc::new(vec![n], DType::F32));
    let q = g.internal(TensorDesc::new(vec![n], DType::F16));
    let kc = g.input(TensorDesc::new(vec![cache], DType::F16));
    let vc = g.input(TensorDesc::new(vec![cache], DType::F16));
    let dst = g.internal(TensorDesc::new(vec![n], DType::F32));
    let out = g.output(TensorDesc::new(vec![n], DType::F32));
    let copy = |src, dst| Op::Copy {
        src,
        src_off: 0,
        dst,
        dst_off: 0,
        n: n as u32,
    };
    g.push(copy(qin, q));
    g.push(Op::Attention {
        q,
        k_cache: kc,
        v_cache: vc,
        dst,
        rows: case.rows as u32,
        kv_len: case.kv as u32,
        n_head: case.nh as u32,
        n_kv: case.nkv as u32,
        head_dim: case.hd as u32,
        scale,
        mask: AttnMask::Causal,
        pos: case.pos() as u32,
        sinks: None,
        key_bias: None,
        comp: None,
    });
    g.push(copy(dst, out));
    let got = infr_testkit::run_graph(
        &be,
        &g,
        &[
            (qin, infr_testkit::f32_bytes(&inp.q)),
            (kc, infr_testkit::f16_bytes(&inp.k)),
            (vc, infr_testkit::f16_bytes(&inp.v)),
        ],
        out,
        n,
    );
    Some(finish(&be, case, got))
}

/// Run a latent attention case.
fn run_mla(case: &AttnCase, inp: &MlaInputs) -> Option<AttnRun> {
    let be = backend(case)?;
    let qd = MLA_NOPE + MLA_ROPE;
    let key_len = MLA_LORA + MLA_ROPE;
    let n = case.rows * case.nh * MLA_VHD;
    let mut g = Graph::new();
    let q = g.input(TensorDesc::new(vec![case.rows * case.nh * qd], DType::F32));
    let kc = g.input(TensorDesc::new(vec![inp.cap * key_len], DType::F16));
    let wk = g.weight(TensorDesc::new(vec![inp.wk.len()], DType::F32));
    let wv = g.weight(TensorDesc::new(vec![inp.wv.len()], DType::F32));
    let dst = g.output(TensorDesc::new(vec![n], DType::F32));
    g.push(Op::Mla {
        q,
        k_cache: kc,
        wk_b: wk,
        wv_b: wv,
        dst,
        rows: case.rows as u32,
        kv_len: case.kv as u32,
        n_head: case.nh as u32,
        q_head_dim: qd as u32,
        kv_lora_rank: MLA_LORA as u32,
        qk_nope_dim: MLA_NOPE as u32,
        qk_rope_dim: MLA_ROPE as u32,
        v_head_dim: MLA_VHD as u32,
        scale: mla_scale() as f32,
        mask: AttnMask::Causal,
        pos: case.pos() as u32,
        theta: 10_000.0,
        freq_factors: None,
        key_bias: None,
    });
    let got = infr_testkit::run_graph(
        &be,
        &g,
        &[
            (q, infr_testkit::f32_bytes(&inp.q)),
            (kc, infr_testkit::f16_bytes(&inp.cache)),
            (wk, infr_testkit::f32_bytes(&inp.wk)),
            (wv, infr_testkit::f32_bytes(&inp.wv)),
        ],
        dst,
        n,
    );
    Some(finish(&be, case, got))
}

/// Run an `attn.comp` case through `Recorder::attention`: Q, K and V in f32, `rows` rows
/// attending themselves.
fn run_online(case: &AttnCase, inp: &AttnInputs) -> Option<AttnRun> {
    let be = backend(case)?;
    let n = case.rows * case.nh * case.hd;
    let kv = case.kv * case.nkv * case.hd;
    let upload = |v: &[f32]| -> Box<dyn Buffer> {
        let b = be
            .alloc(v.len() * 4, BufferUsage::Activations)
            .expect("alloc");
        be.upload(b.as_ref(), bytemuck::cast_slice(v))
            .expect("upload");
        b
    };
    let (q, k, v) = (upload(&inp.q), upload(&inp.k[..kv]), upload(&inp.v[..kv]));
    let o = be.alloc(n * 4, BufferUsage::Activations).expect("alloc");
    // `Recorder::attention` is called directly, not lowered from a graph, so the precision log
    // has no op to file its dispatch under: open one standing for it, as the adapter would.
    let mut g = Graph::new();
    let f32_tensor = |g: &mut Graph, len| g.input(TensorDesc::new(vec![len], DType::F32));
    let (gq, gk, gv) = (
        f32_tensor(&mut g, n),
        f32_tensor(&mut g, kv),
        f32_tensor(&mut g, kv),
    );
    let gdst = g.output(TensorDesc::new(vec![n], DType::F32));
    let op = Op::Attention {
        q: gq,
        k_cache: gk,
        v_cache: gv,
        dst: gdst,
        rows: case.rows as u32,
        kv_len: case.kv as u32,
        n_head: case.nh as u32,
        n_kv: case.nkv as u32,
        head_dim: case.hd as u32,
        scale: (case.hd as f32).sqrt().recip(),
        mask: AttnMask::Causal,
        pos: 0,
        sinks: None,
        key_bias: None,
        comp: None,
    };
    g.push(op.clone());
    be.precision_log().begin_op(&g, 0, &op);
    let rec = be.recorder().expect("a recorder");
    rec.attention(
        q.as_ref(),
        k.as_ref(),
        v.as_ref(),
        o.as_ref(),
        case.rows,
        case.nh,
        case.nkv,
        case.hd,
    );
    rec.finish().expect("the attention dispatch");
    be.precision_log().end_op();
    let mut got = vec![0.0f32; n];
    be.download(o.as_ref(), bytemuck::cast_slice_mut(&mut got))
        .expect("download");
    Some(finish(&be, case, got))
}

/// The inputs a case runs on, by its kind.
enum CaseInputs {
    Attention(AttnInputs),
    Mla(MlaInputs),
}

fn case_inputs(case: &AttnCase, seed: u64) -> CaseInputs {
    match case.kind {
        Kind::Mla { .. } => CaseInputs::Mla(mla_inputs(case, seed)),
        Kind::Attention if case.ramp => CaseInputs::Attention(ramp_inputs(case, seed)),
        Kind::Attention => CaseInputs::Attention(attn_inputs(case, seed)),
        Kind::Online => CaseInputs::Attention(f32_inputs(case, seed)),
    }
}

/// Run `case` on `inp` (an `Op::Attention` case at `scale`).
fn run_case(case: &AttnCase, inp: &CaseInputs, scale: f32) -> Option<AttnRun> {
    match (case.kind, inp) {
        (Kind::Attention, CaseInputs::Attention(a)) => run_attention(case, a, scale),
        (Kind::Online, CaseInputs::Attention(a)) => run_online(case, a),
        (Kind::Mla { .. }, CaseInputs::Mla(m)) => run_mla(case, m),
        _ => panic!("{}: inputs of another kind", case.label()),
    }
}

/// The reference and the floor of `case` on `inp`, for a run that dispatched `prec`, with the op
/// given `scale` and the reference taking `ref_scale` (the two differ only in a planted fault).
fn reference_and_floor(
    case: &AttnCase,
    inp: &CaseInputs,
    run: &AttnRun,
    prec: &Precision,
    scale: f32,
    ref_scale: f64,
) -> Result<(RowRef, Vec<f32>, AttnOrder), String> {
    let order = attn_order_of(&run.stem, case, Some(run.chunk));
    match inp {
        CaseInputs::Attention(a) => {
            let r = roundings(prec)?;
            let reference = attention_reference(case, a, prec, &order, ref_scale)?;
            let floor = attention_floor(case, a, &r, &order, run.unit, scale);
            Ok((reference, floor, order))
        }
        CaseInputs::Mla(m) => Ok((
            mla_reference(case, m, prec, &order)?,
            mla_floor(case, m, &order),
            order,
        )),
    }
}

/// A run's output against its reference: the dispatch, the bound, and the RMS against the floor
/// of the kernel's shape. `got` is the output to score, which a planted fault replaces.
fn score_run(
    case: &AttnCase,
    inp: &CaseInputs,
    run: &AttnRun,
    got: &[f32],
) -> Result<Score, String> {
    let (prec, _) = check_dispatch(&run.tags, &run.stem)?;
    let scale = scale_f32(case.hd);
    let (reference, floor, _) =
        reference_and_floor(case, inp, run, &prec, scale, f64::from(scale))?;
    let floor = reference.score(&floor).rms_ratio;
    Ok(reference.score(got).with_floor(floor))
}

/// `got`, the output of `attn.comp` (`attention`) for `t` rows of `nh` heads over themselves
/// (`kv` heads `nkv`, head dim `hd`, Q, K and V in f32), held to the reference of its descriptor
/// and to the floor of its shape, as the `attn_online` cases are. For the tests that drive the
/// kernel through `VulkanBackend::attention` and `Recorder::attention` to check its grid: this is
/// their value check.
pub(crate) fn check_online_attention(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    (t, nh, nkv, hd): (usize, usize, usize, usize),
    got: &[f32],
) -> Result<Score, String> {
    let case = AttnCase {
        family: "attn_online",
        kind: Kind::Online,
        rows: t,
        kv: t,
        nh,
        nkv,
        hd,
        stem: "attention",
        no_coopmat: false,
        ramp: false,
        tune: &[],
    };
    let inp = AttnInputs {
        q: q.to_vec(),
        k: k.to_vec(),
        v: v.to_vec(),
        cap: t,
    };
    let prec = crate::precision::ATTN_F32_Q;
    let order = attn_order_of(case.stem, &case, None);
    let reference = attention_reference(&case, &inp, &prec, &order, 1.0 / (hd as f64).sqrt())?;
    let floor = attention_floor(
        &case,
        &inp,
        &roundings(&prec)?,
        &order,
        CoopmatUnit::Unmodelled,
        scale_f32(hd),
    );
    let floor = reference.score(&floor).rms_ratio;
    let score = reference.score(got).with_floor(floor);
    score.verdict()?;
    Ok(score)
}

/// Why a family does not run on a device, or `None` where it does.
fn unreachable_reason(case: &AttnCase, run: &AttnRun) -> Option<&'static str> {
    if case.family == "attn_flash" && !run.coopmat {
        return Some("the device runs no cooperative matrices, so prefill takes attn_nc_fa");
    }
    if case.stem.ends_with("_sg16") && run.mrows_sg != 16 {
        return Some(
            "the device cannot pin subgroup width 16, so attn_mrows runs the 32-lane build",
        );
    }
    (case.kind == (Kind::Mla { sg: true }) && !run.mla_sg).then_some(
        "the device cannot pin the subgroup width mla_sg's fixup sums, so latent attention takes mla",
    )
}

/// Run every case of the family `id` and hold each to its bound. A case whose kernel the device
/// cannot take ([`unreachable_reason`]) is printed as skipped, with why; every other case runs,
/// and a device that stops opening after the first case fails the family.
fn run_attention_family(id: &str) {
    assert!(CASE_IDS.contains(&id), "{id} is not an attention case id");
    let (mut ran, mut skipped) = (0, 0);
    let mut failures = Vec::new();
    let (mut worst, mut worst_rms) = (0.0f64, 0.0f64);
    let mut device = None;
    for case in cases().into_iter().filter(|c| c.family == id) {
        match family_of(case.stem) {
            Ok(f) if f == id => {}
            Ok(f) => {
                failures.push(format!(
                    "{}: `{}` is filed under `{f}`",
                    case.label(),
                    case.stem
                ));
                continue;
            }
            Err(why) => {
                failures.push(format!("{}: {why}", case.label()));
                continue;
            }
        }
        let inp = case_inputs(&case, 0x5f);
        let Some(r) = run_case(&case, &inp, scale_f32(case.hd)) else {
            assert!(
                ran + skipped == 0,
                "{id}: no device opened for `{}` after {} cases",
                case.label(),
                ran + skipped
            );
            say!("SKIPPED {id}: no Vulkan device");
            return;
        };
        // A case whose kernel the device cannot take is skipped with why; the rest still run.
        if let Some(why) = unreachable_reason(&case, &r) {
            say!("SKIPPED {id} {} on {}: {why}", case.label(), r.device);
            skipped += 1;
            device = Some(r.device);
            continue;
        }
        ran += 1;
        match score_run(&case, &inp, &r, &r.got) {
            Ok(score) => {
                let verdict = score.verdict();
                let unit = if matches!(r.unit, CoopmatUnit::Unmodelled | CoopmatUnit::Rdna4)
                    && id == "attn_flash"
                {
                    "; attention tiles are not modelled on this coopmat unit, floored as sequential"
                } else {
                    ""
                };
                say!(
                    "{id} {:<36} {:<22} {} {score}{unit}",
                    case.label(),
                    r.stem,
                    if verdict.is_ok() { "PASS" } else { "FAIL" }
                );
                worst = worst.max(score.worst_ratio);
                worst_rms = worst_rms.max(score.rms_over_floor());
                if let Err(why) = verdict {
                    failures.push(format!("{} `{}`: {why}", case.label(), r.stem));
                }
            }
            Err(why) => failures.push(format!("{} `{}`: {why}", case.label(), r.stem)),
        }
        device = Some(r.device);
    }
    let device = device.as_deref().unwrap_or("no device");
    if ran == 0 && skipped > 0 {
        say!("SKIPPED {id} on {device}: none of its {skipped} cases reaches its kernel there");
    } else {
        say!(
            "RAN {id} on {device}: {ran} cases ({skipped} skipped), worst ratio to the bound \
             {worst:.4}, worst RMS over its floor {worst_rms:.3}"
        );
    }
    assert!(failures.is_empty(), "{id}:\n{}", failures.join("\n"));
}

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
        say!("SKIPPED the planted dropped P rounding: no Vulkan device");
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
        say!("SKIPPED the planted wrong KV tile: no Vulkan device");
        return;
    };
    if !r.coopmat {
        say!(
            "SKIPPED the planted wrong KV tile on {}: no kernel there rounds P per block of keys",
            r.device
        );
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
        say!("SKIPPED the planted missing Q scale: no Vulkan device");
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
            say!(
                "SKIPPED the planted mrows missing Q scale (`{}`): no Vulkan device",
                case.stem
            );
            return;
        };
        if let Some(why) = unreachable_reason(&case, &r) {
            say!(
                "SKIPPED the planted mrows missing Q scale (`{}`) on {}: {why}",
                case.stem,
                r.device
            );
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
            say!(
                "SKIPPED the planted mrows wrong P precision (`{}`): no Vulkan device",
                case.stem
            );
            return;
        };
        if let Some(why) = unreachable_reason(&case, &r) {
            say!(
                "SKIPPED the planted mrows wrong P precision (`{}`) on {}: {why}",
                case.stem,
                r.device
            );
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
        Kind::Attention | Kind::Online => {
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
        kind: Kind::Mla { sg },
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
/// and that every class ran or was printed as skipped.
pub(super) fn measure_attention_orders() {
    let classes = attn_order_classes();
    let (mut ran, mut skipped) = (0, 0);
    for (class, case) in &classes {
        let inp = exact_inputs(case);
        let Some(r) = run_case(case, &inp, scale_f32(case.hd)) else {
            skipped += 1;
            say!(
                "SKIPPED attention order {class} (`{}`): no Vulkan device",
                case.stem
            );
            continue;
        };
        let prec = match check_dispatch(&r.tags, &r.stem) {
            Ok((prec, _)) => prec,
            // Only a family the device cannot run skips; a device that runs it and dispatched
            // another kernel is a routing failure, not a missing class.
            Err(why) => match unreachable_reason(case, &r) {
                Some(reason) => {
                    skipped += 1;
                    say!(
                        "SKIPPED attention order {class} (`{}`) on {}: {reason}",
                        case.stem,
                        r.device
                    );
                    continue;
                }
                None => panic!("attention order {class} on {}: {why}", r.device),
            },
        };
        let scale = scale_f32(case.hd);
        let (reference, floor, _) =
            reference_and_floor(case, &inp, &r, &prec, scale, f64::from(scale))
                .unwrap_or_else(|why| panic!("{class}: {why}"));
        let width = if matches!(case.kind, Kind::Mla { .. }) {
            MLA_VHD
        } else {
            case.hd
        };
        let (mut n, mut differ, mut rounding) = (0usize, 0usize, 0usize);
        for row in 0..case.rows {
            if !(case.pos() + row + 1).is_power_of_two() {
                continue;
            }
            for i in row * case.nh * width..(row + 1) * case.nh * width {
                n += 1;
                differ += usize::from(floor[i].to_bits() != r.got[i].to_bits());
                rounding += usize::from(f64::from(floor[i]) != reference.want[i]);
            }
        }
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
        assert!(
            rounding * 2 > n,
            "{class}: only {rounding} of {n} sums round, so the inputs say nothing of order"
        );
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
    assert_eq!(values_after(&sg16_code, "const uint HV =", ';'), ["2u"]);
    assert_eq!(values_after(&sg16_code, "const uint NSG =", ';'), ["4u"]);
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
        reference_row(&spec, &[1.0], &key_refs, &val_refs, &[0.0; 4]).want[0]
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
                CoopmatUnit::Unmodelled,
            ]
        } else {
            &[CoopmatUnit::Unmodelled]
        };
        for &unit in units {
            let run = AttnRun {
                got: Vec::new(),
                stem: case.stem.to_string(),
                tags: Vec::new(),
                coopmat: true,
                mla_sg: true,
                mrows_sg: 16,
                unit,
                chunk: crate::attn_chunk::static_chunk(case.kv, 64),
                device: String::new(),
            };
            let scale = scale_f32(case.hd);
            let (reference, floor, _) =
                reference_and_floor(&case, &inp, &run, &prec, scale, f64::from(scale)).unwrap();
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
/// per device: the 32-row tiles on the 32 KB ones, the 64-row ones on the 64 KB ones.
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
        .filter(|(&f, &w)| f64::from(f) != w)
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
        .filter(|(&f, &w)| f64::from(f) != w)
        .count();
    let round16 = f16_exact[last_row..]
        .iter()
        .zip(&ref_exact.want[last_row..])
        .filter(|(&f, &w)| f64::from(f) != w)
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

/// Scratch: the split decode builds by device address, each held to `attn_partial`'s reference,
/// bound and floor.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn scratch_decode_family_errors() {
    // (attended keys, query heads, kv heads, head width, ring rows or 0). A ring case runs at position
    // `2 * ring + keys - 1` with a window of `keys`.
    let shapes = [
        (512, 8, 2, 256, 0),
        (4096, 8, 2, 256, 0),
        (16384, 8, 2, 256, 0),
        (512, 4, 1, 256, 1024),
        (512, 4, 1, 256, 4096),
        (4096, 8, 4, 256, 8192),
        (513, 8, 2, 512, 0),
        (4096, 8, 2, 512, 0),
        (16384, 8, 2, 512, 0),
        (1024, 8, 2, 512, 2048),
        (128, 16, 16, 128, 0),
        (512, 16, 16, 128, 0),
        (2048, 16, 16, 128, 0),
        (4096, 16, 16, 128, 0),
        (16384, 16, 16, 128, 0),
        (32768, 16, 16, 128, 0),
        (512, 32, 8, 128, 0),
        (4096, 32, 8, 128, 0),
        (16384, 32, 8, 128, 0),
        (32768, 32, 8, 128, 0),
        (4096, 16, 8, 128, 0),
        (256, 16, 4, 128, 512),
        (256, 16, 4, 128, 2048),
        (4096, 16, 4, 128, 8192),
        (513, 16, 16, 128, 1024),
        (1024, 16, 8, 128, 2048),
        (4096, 16, 8, 128, 8192),
        (4095, 16, 16, 128, 8192),
    ];
    for (n, nh, nkv, hd, ring) in shapes {
        let case = AttnCase::attention("attn_decode", (1, n, nh, nkv, hd), "attn_partial", DECODE_TUNE);
        let inp = attn_inputs(&case, 0xdec0de);
        let scale = scale_f32(hd);
        // The precision the split declares, whatever build runs: Q, K and V in f16, P in f32. A
        // short case's own run takes `attn_kv`, so the tags come from a run of 512 keys.
        let probe = AttnCase::attention("attn_decode", (1, 512, nh, nkv, hd), "attn_partial", DECODE_TUNE);
        let probe_inp = attn_inputs(&probe, 1);
        let run = run_attention(&probe, &probe_inp, scale).expect("a GPU");
        let (prec, _) = check_dispatch(&run.tags, &run.stem).expect("attn_partial's tag");
        let chunk = crate::attn_chunk::static_chunk(n, 64);
        let order = attn_order_of("attn_partial", &case, Some(chunk));
        let reference =
            attention_reference(&case, &inp, &prec, &order, f64::from(scale)).expect("a reference");
        let floor = attention_floor(&case, &inp, &roundings(&prec).unwrap(), &order, run.unit, scale);
        let floor = reference.score(&floor).rms_ratio;
        // The cache as the kernel reads it: a ring holds attended key i at row (lo + i) % ring.
        let row = nkv * hd;
        let (rows, kv, window) = if ring == 0 { (n, n, 0) } else { (ring, 2 * ring + n / 2 + 7, n) };
        let lo = kv - n;
        let (mut kc, mut vc) = (vec![0f32; rows * row], vec![0f32; rows * row]);
        for i in 0..n {
            let at = ((lo + i) % rows) * row;
            kc[at..at + row].copy_from_slice(&inp.k[i * row..(i + 1) * row]);
            vc[at..at + row].copy_from_slice(&inp.v[i * row..(i + 1) * row]);
        }
        let mut first: Option<Vec<u32>> = None;
        for (enabled, heads) in [("false", "1"), ("true", "1"), ("true", "2"), ("true", "4")] {
            if heads != "1" && (hd != 128 || window != 0 || nh / nkv % heads.parse::<usize>().unwrap() != 0) {
                continue;
            }
            let mut cfg = infr_testkit::env_config();
            cfg.kernels.vulkan.tune.pin("attn_decode.enabled", enabled);
            cfg.kernels.vulkan.tune.pin("attn_split.decode_gqa_heads", heads);
            let be = VulkanBackend::new_with(Arc::new(cfg)).expect("a GPU");
            let up = |x: &[f32], usage| {
                let b = be.alloc(x.len() * 2, usage).unwrap();
                be.upload(b.as_ref(), &infr_testkit::f16_bytes(x)).unwrap();
                b
            };
            let q = up(&inp.q, BufferUsage::Activations);
            let (k, v) = (up(&kc, BufferUsage::KvCache), up(&vc, BufferUsage::KvCache));
            let (ka, va) = (k.device_addr().unwrap(), v.device_addr().unwrap());
            let chunks = n.div_ceil(chunk);
            let act = |b: usize| be.alloc(b, BufferUsage::Activations).unwrap();
            let (pm, pl, pacc) = (act(nh * chunks * 4), act(nh * chunks * 4), act(nh * chunks * hd * 4));
            let cap = if ring == 0 { 0 } else { rows * row };
            for replay in [false, true] {
                let o = act(nh * hd * 4);
                let rec = be.recorder().unwrap();
                if replay {
                    let params = act(8);
                    be.upload(params.as_ref(), bytemuck::cast_slice(&[(kv - 1) as u32, kv as u32])).unwrap();
                    let args = act(16);
                    let gqa = rec.attn_split_replay_gqa_heads(kv, nh, nkv, hd, chunk, window, false, true);
                    rec.attn_live_prologue(params.as_ref(), args.as_ref(), nh / gqa, chunk, window);
                    rec.attn_kv_split_dynac_at(
                        q.as_ref(), k.as_ref(), v.as_ref(), ka, va, o.as_ref(), pm.as_ref(), pl.as_ref(),
                        pacc.as_ref(), params.as_ref(), args.as_ref(), kv, nh, nkv, hd, chunk, chunks, scale,
                        window, false, cap,
                    );
                } else {
                    rec.attn_kv_split_at(
                        q.as_ref(), k.as_ref(), v.as_ref(), ka, va, o.as_ref(), pm.as_ref(), pl.as_ref(),
                        pacc.as_ref(), 1, kv - 1, kv, nh, nkv, hd, chunk, chunks, scale, window, None, false,
                        false, cap, false, None,
                    );
                }
                rec.finish().unwrap();
                let mut got = vec![0f32; nh * hd];
                be.download(o.as_ref(), bytemuck::cast_slice_mut(&mut got)).unwrap();
                let bits: Vec<u32> = got.iter().map(|x| x.to_bits()).collect();
                let s = reference.score(&got).with_floor(floor);
                let max = got
                    .iter()
                    .zip(reference.want.iter().zip(&reference.mag))
                    .map(|(&g, (w, m))| (f64::from(g) - w).abs() / (bound::F32_UNIT * m))
                    .fold(0.0, f64::max);
                let names = be.built_kernel_names();
                let name = names
                    .iter()
                    .rev()
                    .find(|n| n.starts_with("attn_decode") || n.starts_with("attn_partial"))
                    .expect("a split kernel");
                let differ = first.as_ref().map_or(0, |f| f.iter().zip(&bits).filter(|(a, b)| a != b).count());
                first.get_or_insert(bits);
                eprintln!(
                    "FAM hd={hd} keys={n} nh={nh} nkv={nkv} ring={ring} | {name} replay={replay} | rms {:.4} floor {floor:.4} = {:.2}x | max {max:.1} | bound {:.5} | differ from attn_partial {differ}/{} | {}",
                    s.rms_ratio, s.rms_ratio / floor, s.worst_ratio, nh * hd,
                    match s.verdict() { Ok(()) => "PASS", Err(_) => "FAIL" }
                );
            }
        }
    }
}
