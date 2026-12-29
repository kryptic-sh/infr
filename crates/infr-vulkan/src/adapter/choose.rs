//! The adapter's kernel choosers: what turns a tuning set, a dtype and a shape into the kernel,
//! tile or route a lowered op takes, with the constants they read. Free functions, and
//! `VulkanBackend::split_k_splits`. They read the tuning and record nothing.

use super::*;

/// `attn_combine.comp` indexes `shared float wexp[ATTN_MAX_CHUNKS]` by chunk, so a split-K
/// dispatch with a larger chunk COUNT is an OOB shared-memory write. This is the device fact the
/// shared [`infr_core::tier::cap_chunk_count`] / [`infr_core::tier::baked_chunk`] policy is
/// parameterized by.
pub const ATTN_MAX_CHUNKS: usize = crate::recorder::ATTN_MAX_CHUNKS;

/// `attn_partial.comp` stages one chunk's scores in `shared float sc[ATTN_PARTIAL_MAX_CHUNK]`, so a
/// chunk of more keys is an OOB shared-memory write. Every chunk size the adapter hands that kernel
/// is capped here first (the count then rises to cover the span); a span past
/// `ATTN_PARTIAL_MAX_CHUNK * ATTN_MAX_CHUNKS` keys fits neither cap and does not take the split-K
/// kernel.
pub const ATTN_PARTIAL_MAX_CHUNK: usize = crate::recorder::ATTN_PARTIAL_MAX_CHUNK;

/// The rows-batched split-K tier (`attn_partial_mrows_c256`) stages its chunk scores in a shared
/// array sized by its `-DSC_MAX` build define (`build/shaders/attn.rs`): its fixed chunk, and its
/// bound.
pub const ATTN_MROWS_CHUNK: usize = crate::recorder::ATTN_MROWS_CHUNK;

/// Whether a prefill of `rows` query rows over a `kv_len`-deep cache takes the coopmat flash
/// prefill: [`small_m_deep_covers`] with the coopmat floor `attn_flash.min_head_rows`. The rest of
/// `flash_geom` — head size, the KV read fitting the cache, the exact scale, the tensor kinds — is
/// checked at the call site against the graph.
pub(super) fn flash_prefill_covers(
    rows: usize,
    nkv: usize,
    kv_len: usize,
    t: &crate::tuning::Tuning,
) -> bool {
    small_m_deep_covers(rows, nkv, kv_len, t.flash_min_head_rows, t)
}

/// The query rows from which per-row split-K stops being the default tier of a static attention:
/// flash (and, past it, non-FA) always admits this many rows, and `split_ok` serves fewer. Ring,
/// capacity-limited and canvas shapes still take split-K above it.
pub const SPLIT_K_END_ROWS: usize = 64;

/// The bytes of the two scratch buffers the non-FA coopmat prefill binds whole for a chunk, as
/// `(scores, split-K PV partials)`: the `[nh, mpad, kv_pad]` score tile of `score_bytes` a score
/// (4 for f32, 2 for the f16-score build; the softmax overwrites it with its f16 probabilities)
/// and the f32 partial outputs of up to [`crate::tuning::ATTN_PREFILL_MAX_SPLITS`] splits.
pub(super) fn nonfa_scratch_bytes(
    nh: usize,
    rows: usize,
    kv_len: usize,
    hd: usize,
    score_bytes: usize,
) -> (usize, usize) {
    let mpad = rows.div_ceil(64) * 64;
    let kv_pad = kv_len.div_ceil(NONFA_KV_TILE) * NONFA_KV_TILE;
    (
        nh * mpad * kv_pad * score_bytes,
        crate::tuning::ATTN_PREFILL_MAX_SPLITS as usize * mpad * nh * hd * 4,
    )
}

/// Whether both non-FA scratch buffers fit one descriptor binding of `range` bytes
/// (`maxStorageBufferRange`). Past it the chunk takes another tier, since `pooled` refuses the
/// buffer and the whole forward with it.
pub(super) fn nonfa_scratch_fits(
    nh: usize,
    rows: usize,
    kv_len: usize,
    hd: usize,
    score_bytes: usize,
    range: u64,
) -> bool {
    let (scores, partials) = nonfa_scratch_bytes(nh, rows, kv_len, hd, score_bytes);
    scores.max(partials) as u64 <= range
}

/// What serves a prefill chunk that passes every other gate of the non-FA coopmat tier.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum NonfaRoute {
    /// The tier with f32 scores, 4 bytes a score of scratch.
    Nonfa,
    /// Split-K (`attn_partial`, f32 scores), for a tile too big to bind whose partials bind.
    SplitK,
    /// The tier with f16 scores, 2 bytes a score: the layout the tier had before its scores went
    /// f32, for a tile and partials neither of which bind otherwise.
    NonfaF16,
    /// Nothing that binds: the forward goes on to the tiers below, and fails as it always did
    /// where the f16 tile does not bind either.
    AttnKv,
}

/// The route of a chunk of `rows` queries over `kv_len` keys (`span` of them read by split-K, which
/// takes the fixed `batched` chunk when the rows-batched tier is on) for a binding of `range`
/// bytes: the f32 tile where it binds, else split-K where its partials bind, else the f16 tile.
pub(super) fn nonfa_route(
    nh: usize,
    rows: usize,
    kv_len: usize,
    hd: usize,
    span: usize,
    batched: bool,
    range: u64,
) -> NonfaRoute {
    if nonfa_scratch_fits(nh, rows, kv_len, hd, 4, range) {
        return NonfaRoute::Nonfa;
    }
    let (base, max) = if batched {
        (ATTN_MROWS_CHUNK, ATTN_MROWS_CHUNK)
    } else {
        (
            nonfa_refused_split_chunk(span, rows, nh, hd, range),
            ATTN_PARTIAL_MAX_CHUNK,
        )
    };
    let chunk = split_k_chunk_count_cap(span, base);
    let partials = (rows * nh * span.div_ceil(chunk) * hd * 4) as u64;
    if chunk <= max && span > chunk && partials <= range {
        NonfaRoute::SplitK
    } else if nonfa_scratch_fits(nh, rows, kv_len, hd, 2, range) {
        NonfaRoute::NonfaF16
    } else {
        NonfaRoute::AttnKv
    }
}

/// Whether the split-K tier serves a static attention the coopmat tiers do not take: few rows, a
/// canvas mask, a ring past its wrap, a cache short of the non-FA tile read, or a non-FA score
/// tile too big to bind (`nonfa_too_big`). Without it the last case would fall to the scalar
/// `attn_kv`, which at prefill row counts is a device loss.
pub(super) fn split_k_forced(
    rows: usize,
    canvas: bool,
    ring_past: bool,
    cap_short: bool,
    nonfa_too_big: bool,
) -> bool {
    rows < SPLIT_K_END_ROWS || canvas || ring_past || cap_short || nonfa_too_big
}

/// The smallest key chunk from the fixed 512 up, doubling to [`ATTN_PARTIAL_MAX_CHUNK`], whose
/// split-K accumulator partials (`split_pacc`, `[rows, nh, span.div_ceil(chunk), hd]` f32) fit one
/// descriptor binding of `range` bytes. A chunk the non-FA tier refuses for its score tile can be
/// deep enough that the 512-key chunk's partials do not fit either; the largest chunk is returned
/// when none does, and the allocation then fails as it would for any too-deep split-K.
pub(super) fn nonfa_refused_split_chunk(
    span: usize,
    rows: usize,
    nh: usize,
    hd: usize,
    range: u64,
) -> usize {
    let partials = |chunk: usize| (rows * nh * span.div_ceil(chunk) * hd * 4) as u64;
    let mut chunk = 512;
    while chunk < ATTN_PARTIAL_MAX_CHUNK && partials(chunk) > range {
        chunk *= 2;
    }
    chunk
}

/// Whether a chunk the non-FA tier could not serve at all (`NonfaRoute::AttnKv`) is also past
/// split-K's reach because the chunk count cap pushed its chunk past the kernel's stage bound
/// (`chunk > chunk_max`): the forward then fails with an error (as the tiers below fail where
/// the f16 tile does not bind either, as they did before the 4-byte tile), not in the scalar
/// `attn_kv`, which at prefill row counts is a device loss.
pub(super) fn nonfa_unserved(route: Option<NonfaRoute>, chunk: usize, chunk_max: usize) -> bool {
    route == Some(NonfaRoute::AttnKv) && chunk > chunk_max
}

/// Whether a split-K prefill of many rows takes the fixed 512-key chunk, not the adaptive policy,
/// whose ~32 chunks would balloon the `[rows, nh, n_chunks, hd]` partials.
pub(super) fn split_k_fixed_chunk(
    rows: usize,
    ring_past: bool,
    cap_short: bool,
    nonfa_too_big: bool,
) -> bool {
    (ring_past || cap_short || nonfa_too_big) && rows >= SPLIT_K_END_ROWS
}

/// Whether an attention of `rows` query rows must stay on the split-K tier with the decode chunk
/// floor ([`crate::attn_chunk::uses_decode_floor`]): an MTP-verify batch (`Graph::mtp_verify`)
/// whose rows must bit-match the plain decode step, which no other tier's accumulation order does.
/// The decode floor serves only the rows `split_ok` takes, so a verify batch from
/// [`SPLIT_K_END_ROWS`] rows up (the MTP prime over a whole prompt) keeps its ordinary route.
fn keeps_decode_split(rows: usize, mtp_verify: bool) -> bool {
    mtp_verify && rows < SPLIT_K_END_ROWS
}

/// [`flash_prefill_covers`] for a graph, less the MTP-verify batches [`keeps_decode_split`] names.
/// The default `attn_flash.min_rows` already admits those from 8 rows at depth, and a lowered
/// floor admits fewer.
pub(super) fn flash_prefill_admits(
    rows: usize,
    nkv: usize,
    kv_len: usize,
    mtp_verify: bool,
    t: &crate::tuning::Tuning,
) -> bool {
    !keeps_decode_split(rows, mtp_verify) && flash_prefill_covers(rows, nkv, kv_len, t)
}

/// The row floor both flash prefill tiers share: [`SPLIT_K_END_ROWS`] rows always; fewer rows from
/// `attn_flash.min_rows` once `kv_len` reaches `attn_flash.min_kv_deep` and the `rows * nkv`
/// tiles the per-chunk cost is paid over reach `min_head_rows` (each tier's own parameter), since
/// too few tiles leave most of the GPU idle where the split-K tier spreads the keys instead.
fn small_m_deep_covers(
    rows: usize,
    nkv: usize,
    kv_len: usize,
    min_head_rows: usize,
    t: &crate::tuning::Tuning,
) -> bool {
    rows >= SPLIT_K_END_ROWS
        || (rows >= t.flash_min_rows
            && kv_len >= t.flash_min_kv_deep
            && rows.saturating_mul(nkv) >= min_head_rows)
}

/// Whether a device with `max_shared` bytes of shared memory can run the coopmat flash
/// prefill tier for head dim `hd`: the hd<=128 builds' smallest unstaged tile (`BM = 32`, takes
/// `flash_min_shared_bytes()` = 31,104 B), or the hd=256 `BM = 16` accumulator-O build
/// (`flash_hd256_tile_shared_bytes()` = 9,408 B). Below the bound the adapter skips coopmat
/// flash and falls through to the other prefill tiers.
pub(super) fn flash_shared_admits(hd: usize, max_shared: u32) -> bool {
    if hd == crate::recorder::ATTN_FLASH_HD256_MAX_HD {
        max_shared >= crate::recorder::flash_hd256_tile_shared_bytes()
    } else {
        max_shared >= crate::recorder::flash_min_shared_bytes()
    }
}

/// The KV format the coopmat flash prefill decodes in-kernel (dequant-in-flash), or `None` for the
/// `dequant_kv_f16` prepass: the flash geometry must hold, the staged tile (33,152 B at `hd=128`,
/// 12,480 B at `hd=256`) must fit `max_shared`, K and V must share one GGUF low-bit block format
/// (`Q4_0`/`Q4_1`/`Q5_0`/`Q5_1`, the native_decode `dqblk` substrate; Q8_0's planar cache and
/// iq4_nl's codebook stay on the prepass — see attn_flash_partial.comp / build/shaders/attn.rs),
/// and `attn_flash.dequant` must be on.
pub(super) fn flash_dequant_fmt(
    t: &crate::tuning::Tuning,
    flash_geom: bool,
    max_shared: u32,
    hd: usize,
    kdt: infr_core::DType,
    vdt: infr_core::DType,
) -> Option<infr_core::DType> {
    use infr_core::DType::{Q4_0, Q4_1, Q5_0, Q5_1};
    let fits = if hd == crate::recorder::ATTN_FLASH_HD256_MAX_HD {
        max_shared >= crate::recorder::flash_hd256_deq_shared_bytes()
    } else {
        crate::recorder::flash_tile_fits(max_shared, 32, true)
    };
    (flash_geom
        && fits
        && kdt == vdt
        && matches!(kdt, Q4_0 | Q4_1 | Q5_0 | Q5_1)
        && t.flash_dequant)
        .then_some(kdt)
}

/// The coopmat flash prefill's shared-memory staging mode: dequant-in-flash wins (`deq_fmt`, from
/// [`flash_dequant_fmt`]), else the f16 stage where the flash geometry holds, `attn_flash.stage`
/// is on, and the staged 32-row tile (33,152 B) fits `max_shared`, else the direct read.
pub(super) fn flash_stage_mode(
    t: &crate::tuning::Tuning,
    flash_geom: bool,
    max_shared: u32,
    deq_fmt: Option<infr_core::DType>,
) -> crate::recorder::FlashStage {
    if let Some(dt) = deq_fmt {
        crate::recorder::FlashStage::Dequant(dt)
    } else if flash_geom && t.flash_stage && crate::recorder::flash_tile_fits(max_shared, 32, true)
    {
        crate::recorder::FlashStage::Stage
    } else {
        crate::recorder::FlashStage::Off
    }
}

/// Whether the coopmat flash prefill reads the KV cache by device address (the `_bda` builds):
/// only on the direct-read `Off` stage (the staged and dequant builds have no BDA arm), and only
/// where `attn_flash.kv_bda` opts in.
pub(super) fn flash_kv_bda(t: &crate::tuning::Tuning, stage: crate::recorder::FlashStage) -> bool {
    matches!(stage, crate::recorder::FlashStage::Off) && t.flash_kv_bda
}

/// Whether static attention takes the non-coopmat flash tier (`attn_nc_fa`): the coopmat tier's
/// row floor ([`small_m_deep_covers`]) with its own `attn_nc_fa.min_head_rows`, since this
/// kernel's tiles fill a GPU differently, plus the shapes it has builds for.
#[expect(
    clippy::too_many_arguments,
    reason = "each argument is one input of this routing decision"
)]
pub(super) fn nc_fa_admits(
    rows: usize,
    nkv: usize,
    hd: usize,
    kv_len: usize,
    f16_coopmat: bool,
    canvas: bool,
    kv_q8: bool,
    nc_fa_enabled: bool,
    mtp_verify: bool,
    t: &crate::tuning::Tuning,
) -> bool {
    !f16_coopmat
        && !keeps_decode_split(rows, mtp_verify)
        && small_m_deep_covers(rows, nkv, kv_len, t.attn_nc_fa_min_head_rows, t)
        && !canvas
        && hd.is_multiple_of(4)
        && hd <= 512
        && !kv_q8
        && nc_fa_enabled
}

/// Flash-decoding split-K chunk policy: ~32 chunks/head, each 64..`ATTN_PARTIAL_MAX_CHUNK` keys,
/// floor-rounded (the measured Vulkan `attn_partial` shape — see
/// [`infr_core::tier::ChunkRounding`] for why the rounding is config and not a shared constant).
/// Decode rows, and the MTP verify rows that must match them, take the same shape with the floor of
/// the tuning parameter `attn_split.decode_min_chunk` and the ceiling
/// `crate::attn_chunk::ATTN_DECODE_MAX_CHUNK` (512, matching `attn_decode.comp`'s `SC_MAX`).
///
/// The ceiling is the kernel's own stage bound rather than a smaller policy cap. It used to be 512,
/// which a span of 16k keys already reaches: every deeper short prefill then ran twice as many
/// chunks as the target asks for, and a 4/8/16-row turn at 32k spent 92% of its device time in
/// `attn_partial_bda` at half the throughput it could reach. Letting the chunk keep growing to the
/// bound, measured on the RX 7900 XTX under RADV on Qwen3-1.7B Q4_K_M at d=32000: pp8 180.6 ->
/// 286.1 t/s, pp4 159 -> 300.2, pp16 202 -> 352.8, with decode (its own floor) and shallow prefill
/// unchanged (docs/backlog/short-turns-at-depth.md).
pub const ATTN_SPLIT: infr_core::tier::AttnSplitCfg = infr_core::tier::AttnSplitCfg {
    target_chunks: 32,
    min_chunk: 64,
    max_chunk: ATTN_PARTIAL_MAX_CHUNK,
    rounding: infr_core::tier::ChunkRounding::Down,
};

/// Whether static attention takes the rows-batched split-K tier (`attn_partial_mrows_c256`; see the
/// adapter's `batched_attn`) under `attn_mrows.mode`: `off` never, `force` bypassing the heuristic
/// (`attn_mrows.min_rows`, `attn_mrows.min_kv`, and the `hd == 128` `attn_flash.min_head_rows`
/// window), `auto` where that heuristic admits the shape. The tier's fixed [`ATTN_MROWS_CHUNK`]
/// covers at most [`ATTN_MAX_CHUNKS`] chunks, so a longer span is left to the per-row split-K grid,
/// whose chunk grows to its own bound; past that bound too, every tier declines and the scalar
/// kernel runs. An MTP-verify batch [`keeps_decode_split`] names is never admitted, in any mode.
#[expect(
    clippy::too_many_arguments,
    reason = "each argument is one input of this routing decision"
)]
pub(super) fn batched_attn_ok(
    rows: usize,
    nkv: usize,
    hd: usize,
    kv_len: usize,
    att_cap_rows: usize,
    canvas: bool,
    kv_q8: bool,
    mtp_verify: bool,
    t: &crate::tuning::Tuning,
) -> bool {
    use crate::tuning::AttnMrowsMode as Mode;
    rows >= 2
        // An MTP-verify batch scores its rows as the decode step does (the decode chunk floor);
        // this tier's fixed chunk would move the result's last bits, under `force` as well.
        && !keeps_decode_split(rows, mtp_verify)
        && hd <= crate::recorder::ATTN_MROWS_MAX_HD
        && kv_len <= att_cap_rows // the mrows kernel has no ring row mapping
        && kv_len <= ATTN_MROWS_CHUNK * ATTN_MAX_CHUNKS
        && !canvas
        && !kv_q8
        && t.attn_mrows_mode != Mode::Off
        && (t.attn_mrows_mode == Mode::Force
            || (hd <= 128
                && kv_len >= t.attn_mrows_min_kv
                && (rows >= t.attn_mrows_min_rows
                    // Fewer KV heads than the flash prefill's floor wants
                    // (`flash_prefill_covers`'s `rows * nkv >= attn_flash.min_head_rows`) leaves 8
                    // rows on the per-row split-K grid, which re-reads the whole K/V once a row.
                    // Measured on Qwen3-30B-A3B at d=32000, pp8: 113.8 t/s there against 139.5
                    // with this tier (+22.6%), and the flash tier still wins where it is eligible,
                    // so the wider floor only reaches that shape.
                    || (rows >= 8
                        && hd == 128
                        && rows.saturating_mul(nkv) < t.flash_min_head_rows))))
}

/// The DiffusionGemma canvas split-K chunk: the canvas span cut into ~`n` chunks (the
/// `attn_canvas.chunks` tuning parameter, at least 1, so the division is safe), below `kv_len` so the split has at least two chunks, and never past the
/// `attn_partial` bound — a longer canvas takes more chunks, not longer ones.
pub(super) fn canvas_chunk(kv_len: usize, n: usize) -> usize {
    kv_len
        .div_ceil(n)
        .min(kv_len - 1)
        .clamp(1, ATTN_PARTIAL_MAX_CHUNK)
}

/// Cap the static split-K attention chunk COUNT so `n_chunks = span.div_ceil(chunk) <= 1024` (see
/// [`ATTN_MAX_CHUNKS`]). Raises the chunk floor to `span.div_ceil(1024)`; only bites when
/// `span > 512*1024` (≈524k keys, reachable under `INFR_KV_OVERFLOW` huge ctx). Below that it
/// returns `chunk` unchanged, so the recorded dispatch is byte-identical for every realistic span.
pub(super) fn split_k_chunk_count_cap(span: usize, chunk: usize) -> usize {
    infr_core::tier::cap_chunk_count(span, chunk, ATTN_MAX_CHUNKS)
}

/// Narrow-n deep-k split-K count for the coopmat-warp prefill GEMM (see `native_warp_gemm`): a
/// plain tile's grid underfills the device for narrow-n (`n=1024` → 64 wgs on a 96-wg part), so
/// split k across enough extra workgroups to fill, with a fixed-order reduce. Returns 1 (direct
/// tile, no partials round-trip) for wide/filled shapes. Shared by `quant_linear`'s coopmat warp
/// tile and `float_linear`'s F16 split-K arm, resident and streamed alike.
///
/// `window` is [`split_k_window`]: a GEMM whose plain tile grid is below that many workgroups
/// splits, aiming at twice it.
pub(super) fn split_k_plan(
    m: usize,
    in_f: usize,
    out_f: usize,
    window: usize,
    min_k: usize,
    max_splits: usize,
) -> usize {
    let narrow_grid = m.div_ceil(64) * (out_f / 128).max(1);
    let below = window;
    if out_f.is_multiple_of(128) && in_f >= min_k && narrow_grid < below {
        (below.saturating_mul(2) / narrow_grid)
            .checked_next_power_of_two()
            .unwrap_or(usize::MAX)
            .clamp(1, max_splits)
    } else {
        1
    }
}

/// [`split_k_plan`] evaluated from `t`'s resolved tuning parameters and `compute_units`.
pub(super) fn split_k_plan_for(
    t: &crate::tuning::Tuning,
    compute_units: u32,
    m: usize,
    in_f: usize,
    out_f: usize,
) -> usize {
    split_k_plan(
        m,
        in_f,
        out_f,
        split_k_window(t, compute_units),
        t.split_k_min_k,
        t.split_k_max_splits,
    )
}

/// [`split_k_plan`]'s window: `max(split_k.fixed_grid, split_k.fill_per_cu · compute_units)`
/// with `split_k.scale_by_cu` on, else the fixed window alone — so a CU count can only widen it,
/// never shrink it below the fixed window every device ran before. `scale_by_cu` is off by
/// default and on only where the table's `amd-proprietary-split-k` row matches: the AMD
/// proprietary driver, the only driver the scaled window was measured on. RADV (where the fixed
/// window was tuned), NVIDIA and Intel stay on the fixed window until someone measures them
/// (docs/backlog/occupancy-constants-core-count.md says what to run).
pub(super) fn split_k_window(t: &crate::tuning::Tuning, compute_units: u32) -> usize {
    let cu = if t.split_k_scale_by_cu {
        compute_units as usize
    } else {
        0
    };
    t.split_k_fixed_grid
        .max(t.split_k_fill_per_cu.saturating_mul(cu))
}

impl VulkanBackend {
    /// How many K splits the split-K warptile takes for an `m` x `in_f` → `out_f` prefill GEMM on
    /// this device (1 = none): `split_k_plan` at this device's compute-unit window, the decision
    /// the `Op::Linear` dispatch consults. Public so a route test reads it instead of restating it.
    pub fn split_k_splits(&self, m: usize, in_f: usize, out_f: usize) -> usize {
        split_k_plan_for(self.tuning(), self.caps().compute_units, m, in_f, out_f)
    }

    /// `(bn, splits)` that the wide float FMA prefill tile (`native_gemm_fma.comp` `-DWIDE`)
    /// plans for an `m` x `in_f` → `out_f` GEMM on this device, or `None` when the device's
    /// shared memory or grid limits do not admit it.
    pub fn fma_wide_plan(&self, m: usize, in_f: usize, out_f: usize) -> Option<(usize, usize)> {
        super::linear_route::fma_wide_plan(
            m,
            in_f,
            out_f,
            self.caps().compute_units.max(1) as usize,
            self.caps().max_shared_memory_bytes,
            self.kernel_limits().workgroup_count[0],
            super::linear_route::KqFmaFill::fma_wide(self.tuning()),
        )
        .map(|(bn, splits)| {
            let splits = if self.tuning().gemm_kq_fma_split_k {
                splits
            } else {
                1
            };
            (bn, splits)
        })
    }
}

/// The int8 cooperative-matrix K-quant (`Q2_K`–`Q6_K`) / `Q2_0` / `PQ2_0` / `IQ4_NL` / `IQ4_XS` /
/// legacy (`Q8_0`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`) prefill GEMM tile for a Linear
/// (`native_gemm_i8cm_kq.comp`), or
/// `None` when the shape is off every tile and the GEMM it would otherwise take runs (the f16
/// coopmat GEMM, or for `Q4_K` the dp4a mmq GEMM where no warp tile fits). The caller has already
/// checked the device (`VulkanBackend::i8cm_kq_ready`). The large tile reuses each staged block
/// across four times the outputs of the medium one, so it wins once its grid alone fills the
/// device; below that the medium tile's fourfold grid is what keeps the CUs busy.
pub(super) fn i8cm_kq_choice(
    dt: infr_core::DType,
    m: usize,
    in_f: usize,
    out_f: usize,
    w_off: usize,
    compute_units: u32,
    l_fill_per_cu: usize,
) -> Option<crate::kernels::I8cmTile> {
    use crate::kernels::I8cmTile;
    use infr_core::DType::{
        Iq4Nl, Iq4Xs, Pq1_0, Pq2_0, Ptq1_0, Q1_0, Q2_0, Q2K, Q3K, Q4_0, Q4_1, Q4K, Q5_0, Q5_1, Q5K,
        Q6K, Q8_0, Tq1_0,
    };
    let align = match dt {
        Q4K | Q5K | Q6K | Q3K | Q2K | Iq4Xs | Tq1_0 => 256,
        Pq2_0 | Q1_0 | Ptq1_0 => 128,
        Q2_0 | Pq1_0 => 64,
        Q8_0 | Q4_0 | Q4_1 | Q5_0 | Q5_1 | Iq4Nl => 32,
        _ => return None,
    };
    if !in_f.is_multiple_of(align) || !w_off.is_multiple_of(align) {
        return None;
    }
    let k_ok = |t: I8cmTile| (in_f / 32).is_multiple_of(t.k_blocks());
    let grid = |t: I8cmTile| m.div_ceil(t.tokens()) * (out_f / t.rows());
    let tile = if out_f.is_multiple_of(I8cmTile::L.rows())
        && k_ok(I8cmTile::L)
        && grid(I8cmTile::L) >= l_fill_per_cu.saturating_mul(compute_units as usize)
    {
        I8cmTile::L
    } else if out_f.is_multiple_of(I8cmTile::M.rows()) && k_ok(I8cmTile::M) {
        I8cmTile::M
    } else if out_f.is_multiple_of(I8cmTile::L.rows()) && k_ok(I8cmTile::L) {
        I8cmTile::L
    } else {
        return None;
    };
    // The kernel reads its tile from a 1-D workgroup id; a grid past the guaranteed
    // `maxComputeWorkGroupCount[0]` stays on the f16 GEMM rather than truncate.
    (grid(tile) <= Recorder::MAX_GROUP_COUNT_X as usize).then_some(tile)
}

/// mmv (int8 dp4a decode GEMV) size gate for the m≥3 small-m PREFILL mrow path: below this
/// weight-element count the dequant GEMV is already so short (<~10us) that the extra quant_q8
/// dispatch's fixed bubble (~2-3us on a 7900 XTX) eats the kernel saving. Probe data
/// (gemv_vs_mmv, 7900 XTX): 4096x24576 gate+up −38%, 12288x4096 Q6_K down −5.5% (= 48M elements,
/// the smallest clear payer), 4096x4096 o −5% kernel-only but a whole-model LOSS on
/// dispatch-bound decodes (gemma3-1b −2.3%, qwen3moe −6% with no gate).
pub(super) const MMV_MIN_ELEMS: usize = 48 << 20;

/// The multi-row GEMV (`mrow`) bands of the dense `Linear` m-ladder, in selection order. Only the
/// SHAPE arithmetic lives in the shared [`infr_core::tier`] policy; the capability half (an mrow
/// build for the dtype, `caps.i8_dot`, the int8 dtype sets, `INFR_MROW`/`INFR_MROW16`) stays
/// at the `Op::Linear` arm, which is where the measured rationale for each number is written up.
///
/// - [`MROW_BAND`] (m = 2..=8): the small multi-row batch — spec-decode verify rows, a short
///   chat-turn suffix prefill. m=5..8 gates on `out_f <= mmv_mrow.wide_out_f_max` (default 65536).
/// - [`MROW16_BAND`] (m = 9..=16): the int8-only extension for an MTP verify batch carrying
///   committed rows on top of the drafts. Gates on `out_f <= mmv_mrow.m16_wide_out_f_max`
///   (default 65536); NO dequant fallback, hence its extra up-front capability gate.
pub(super) const fn mrow_bands(
    wide_out_f_max: usize,
    m16_wide_out_f_max: usize,
    narrow_max_m: usize,
    max_m: usize,
) -> [infr_core::tier::MultiRowBand; 2] {
    let band0_max = if max_m < 8 { max_m } else { 8 };
    let band0_narrow = if narrow_max_m < band0_max {
        narrow_max_m
    } else {
        band0_max
    };
    let band1_narrow = if narrow_max_m >= 9 { narrow_max_m } else { 0 };
    [
        infr_core::tier::MultiRowBand {
            min_m: 2,
            max_m: band0_max,
            narrow_max_m: band0_narrow,
            wide_out_f_max,
            out_f_max: usize::MAX,
        },
        infr_core::tier::MultiRowBand {
            min_m: 9,
            max_m,
            narrow_max_m: band1_narrow,
            wide_out_f_max: m16_wide_out_f_max,
            out_f_max: usize::MAX,
        },
    ]
}

pub(super) const MROW_BANDS: [infr_core::tier::MultiRowBand; 2] = mrow_bands(65536, 65536, 4, 16);
/// Index of the m = 2..=8 band in [`MROW_BANDS`].
pub(super) const MROW_BAND: usize = 0;
/// Index of the m = 9..=16 int8 band in [`MROW_BANDS`].
pub(super) const MROW16_BAND: usize = 1;

/// The m=1 DECODE int8 mmv is DEFAULT-OFF (opt in with `INFR_MMV_DECODE=1`). The word-parallel
/// K-quant `dqblk` (whole-u32 decode, commit 51a35c8) sped up the SCALAR dequant GEMV enough that
/// it now beats the int8 mmv at m=1 across the board — measured `INFR_MMV=0` (scalar) vs mmv,
/// tg128 r=3 on a 7900 XTX: Qwen3-8B 127.3 vs 123.0 (+3.5%), qwen35-4B 142.5 vs 139.4 (+2.2%),
/// 0.6B 667 vs 662 (+0.8%), 8B tg64@d4096 113.7 vs 110.4 (+3.0%). So decode routes to the scalar
/// GEMV; the mmv kernels stay reachable for A/B + future re-tuning. (The m≥3 mrow PREFILL mmv is
/// UNAFFECTED — it still wins: E2B pp4@d4096 loses 5.3% under `INFR_MMV=0`.)
///
/// The two knobs interact here: `INFR_MMV_DECODE` (`mmv_decode`) is off by default, `INFR_MMV`
/// (`mmv`) on, and the site is `mmv_decode && mmv`. The tuning parameter `mmv_decode.enabled` is a
/// third, independent AND at the call sites (default `true`, so both config keys on is exactly what
/// ran before it).
pub(super) fn mmv_decode_enabled(vk: &infr_core::config::VulkanCfg) -> bool {
    vk.mmv_decode && vk.mmv
}

/// Per-dtype int8 PREFILL policy for the m>=3 ORDINARY (non-MTP-verify) batched forward — the
/// chunked batched-prefill path and the small-multi-row shapes (spec-decode-shaped verify batches
/// aside, see [`mrow_int8_dtype_ok`]'s `verify` arm). Ordinary prefill has no partner dispatch it
/// must bit-match (see `infr_core::graph::Graph::mtp_verify`'s doc) — it is one path through the
/// model, so it is free to take whichever kernel measures fastest, independent of the m=1 decode
/// policy ([`mmv_mw_choice`], the tuning parameter `mmv_mw.decode_int8`) entirely. Every dtype
/// here is a MEASURED win on Qwen3-14B (AMD RDNA3/RADV, `pp4@d4096`, r=3-5): Q6_K +67% (137.9 vs
/// 82.8) at the time this table was written — since improved further to ~183-184 vs 72.8 f32
/// (+~150%) by the FMT_Q6K word-parallel `wdec` rewrite (`docs/perf/results.md`; same
/// numerics, bit-identical, just less unpack ALU per element), IQ4_XS +81% (155.1
/// vs 85.6), Q5_K +45% (188 vs 130), Q3_K +29% (211 vs 161) — Q2_K/Q4_K's wins predate this table
/// (footnote 3). Q4_K/Q6_K/IQ4_XS were already unconditional mrow dtypes before this split (this
/// is not a behavior change for them at prefill); Q2_K/Q3_K/Q5_K are newly unconditional here
/// (previously tied to the decode set, which is what kept Q3_K/Q5_K's prefill win unreachable by
/// default).
///
/// The LEGACY 32-BLOCK set (Q8_0, Q4_0, Q5_0, Q4_1, Q5_1, IQ4_NL) joined this list wholesale — six
/// dtypes that had a dp4a *GEMM* (`native_gemm_mmq_*`) but no dp4a *GEMV*, so every non-k-quant
/// integer file fell to the f32 dequant path at decode AND at small-m. All six MEASURED a large
/// ordinary-prefill win on Qwen3-14B (AMD RDNA3/RADV, `pp4@d4096`, r=3, int8 vs the shipping f32
/// dequant mrow — `INFR_MMV=0`, which for these dtypes is exactly the pre-change behavior):
/// **Q4_0 +66.9%** (139.1 → 232.1), **Q5_0 +64.0%** (130.7 → 214.4), **Q5_1 +42.2%** (145.3 →
/// 206.6), **Q4_1 +32.9%** (152.2 → 202.3), **Q8_0 +28.8%** (127.5 → 164.2), **IQ4_NL +20.7%**
/// (132.2 → 159.5). All six now also default to on at decode (`mmv_mw.decode_int8` defaults to
/// `true` for all 12 formats; see `tuning/families/gemv.rs`), while keeping the two policies
/// separate so per-device rows or user overrides can still disable a format at decode without
/// losing its ordinary-prefill win here.
///
/// Q3_K's accuracy was ISOLATED before this default shipped, not assumed: an earlier attempt to
/// flip Q3_K default-on tied decode AND mrow together (the pre-split policy) and broke
/// `gpu_seam_matches_cpu_qwen3_q2k` into a divergent/degenerate generation (unsloth's Q2_K GGUF is
/// MIXED and carries Q3_K tensors, so the flip moved a 0.6B model's layers to int8 where
/// accumulated quant error is worst). This session bisected which side of the split caused it by
/// running the SAME test three ways: (1) PREFILL-int8-only (this set has Q3_K, decode tier
/// untouched — Q3_K stays OFF `mmv_mw.decode_int8`) — **coherent, matches the CPU oracle
/// token-for-token**; (2) DECODE-int8-only (every format on the int8 decode tier, with Q3_K
/// temporarily pulled out of this prefill set) — **reproduces the exact same divergent
/// generation** as (3); (3) both-on (every format on the decode tier, at head, unmodified) — the
/// original historical failure. (1) alone stayed coherent; (2) alone reproduced the failure
/// bit-for-bit identically to (3) — conclusively isolating the cliff to the DECODE tier, not this
/// one. Ordinary prefill's int8 win for Q3_K is therefore safe to ship on by default; Q3_K was
/// later promoted to `true` on `mmv_mw.decode_int8` as well after re-measurement on the unified
/// `native_mmv_mrow` kernel.
pub fn mrow_int8_prefill_dtypes(dt: infr_core::DType) -> bool {
    use infr_core::DType::{
        Iq4Nl, Iq4Xs, Pq1_0, Pq2_0, Ptq1_0, Q1_0, Q2_0, Q2K, Q3K, Q4_0, Q4_1, Q4K, Q5_0, Q5_1, Q5K,
        Q6K, Q8_0, Tq1_0,
    };
    matches!(
        dt,
        Q2K | Q3K
            | Q4K
            | Q5K
            | Q6K
            | Iq4Xs
            | Q8_0
            | Q4_0
            | Q5_0
            | Q4_1
            | Q5_1
            | Iq4Nl
            | Q2_0
            | Pq2_0
            | Q1_0
            | Pq1_0
            | Tq1_0
            | Ptq1_0
    )
}

/// Does `dt` take the int8 dp4a `mrow` kernel for the m>=3 batched forward? `verify` selects which
/// of the two independent policies gates it (see `infr_core::graph::Graph::mtp_verify`'s doc for
/// why they must differ):
///
/// - **MTP-verify batch** (`verify == true`): gated to the EXACT SAME dtype set as the m=1 decode
///   tier (`mmv_mw.decode_int8`, [`mmv_mw_choice`]) on this device — no exceptions, not even
///   for Q4_K/Q6_K/IQ4_XS. Verify's greedy output must bit-match plain decode at the same position
///   (`mtp_spec_matches_target_only_greedy`'s contract); letting a dtype run int8 in verify while
///   decode stays f32-exact (or vice versa) is the exact Q5_K token-divergence bug class. Decode
///   dispatches the same `linear_mmv_mrow` kernel at rows=1, so a dtype on the decode set is
///   bit-identical in both streams by construction, not merely both-int8.
/// - **Ordinary prefill** (`verify == false`): `mmv_mrow.prefill_int8@<format>`, whose default is
///   [`mrow_int8_prefill_dtypes`] — every measured win, independent of the decode policy.
///
/// This closes a real bug: Q6_K and IQ4_XS used to take this kernel UNCONDITIONALLY at m>=3
/// (predating this split), while their m=1 decode was then f32-exact (neither was on the decode
/// set) — so an MTP verify batch on either dtype could flip a greedy token vs plain decode. After
/// this split, verify follows the decode set: IQ4_XS, still off it, verifies on the f32-exact path
/// (matching decode); Q6_K, on the default set since the `wdec` rewrite, verifies on int8 as its
/// decode does. Ordinary prefill keeps the int8 win for both.
pub(super) fn mrow_int8_dtype_ok(
    t: &crate::tuning::Tuning,
    dt: infr_core::DType,
    verify: bool,
) -> bool {
    if verify {
        t.mmv_decode_int8(dt)
    } else {
        t.mmv_prefill_int8(dt)
    }
}

/// Which fp32 K-quant GEMV a `Linear` takes ([`kq_fma_choice`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum KqFma {
    /// One row: `Recorder::linear_kq_fma`.
    Decode,
    /// An MTP verify batch: `Recorder::linear_kq_fma_mrow`, bit-identical to [`KqFma::Decode`]
    /// row for row.
    Verify,
}

/// Whether a `Linear` of `m` rows takes an fp32 K-quant GEMV instead of the int8 path, and which
/// one. `on` is the tuning parameter `gemv.kq_fma`; `breaches` says the weight is past the u32
/// addressing cap (`recorder::bda_weight_breaches`).
///
/// Decode and MTP verify are decided HERE, together, because a verify row must score its position
/// as the decode step would (`Graph::mtp_verify`): every shape whose decode row takes the fp32
/// kernel takes its multi-row twin for a verify batch of up to the multi-row bands' row count,
/// at any output width and whatever the int8 kernels' own gates say. A larger verify batch (a
/// whole-prompt verify) has no decode partner at its rows and keeps the prefill tiers, as does
/// every batch that is not a verify.
pub(super) fn kq_fma_choice(
    on: bool,
    dt: infr_core::DType,
    m: usize,
    in_f: usize,
    w_off: usize,
    mtp_verify: bool,
    breaches: bool,
) -> Option<KqFma> {
    let shape_ok = on
        && crate::kernels::native_gemv_kq_fma_spv(dt, false, 8).is_some()
        && crate::kernels::native_gemv_kq_fma_mrow_spv(dt, 8).is_some()
        && in_f.is_multiple_of(256)
        && w_off.is_multiple_of(256)
        && !breaches;
    if !shape_ok {
        None
    } else if m == 1 {
        Some(KqFma::Decode)
    } else if mtp_verify && m <= MROW_BANDS[MROW16_BAND].max_m {
        Some(KqFma::Verify)
    } else {
        None
    }
}

/// [`kq_fma_choice`] for a `Linear` on `be_`.
pub(super) fn kq_fma_gemv(
    be_: &VulkanBackend,
    graph: &Graph,
    dt: infr_core::DType,
    m: usize,
    in_f: usize,
    out_f: usize,
    w_off: usize,
) -> Option<KqFma> {
    let breaches = crate::recorder::bda_weight_breaches(dt, in_f, out_f, &be_.cfg().kernels.vulkan);
    kq_fma_choice(
        be_.tuning().gemv_kq_fma,
        dt,
        m,
        in_f,
        w_off,
        graph.mtp_verify,
        breaches,
    )
}

/// The activation format the 1-warp K-quant GEMV of a `dt` weight runs on: `gemv.kq_warp_act`,
/// except that `int8` needs what every int8 decode GEMV needs (an accelerated int8 dot,
/// `kernels.vulkan.mmv`, `mmv_mw.decode_int8` for the format, and no routed-expert graph kept on
/// float by `mmv_mw.moe_float`) and is f32 where one is missing.
pub(super) fn kq_warp_act_for(
    caps: &infr_core::backend::Capabilities,
    vk: &infr_core::config::VulkanCfg,
    t: &crate::tuning::Tuning,
    dt: infr_core::DType,
    moe_float: bool,
) -> crate::kernels::KqWarpAct {
    use crate::kernels::KqWarpAct;
    if t.gemv_kq_warp_act == KqWarpAct::ExpInt8
        && caps.i8_dot
        && vk.mmv
        && t.mmv_decode_int8(dt)
        && !moe_float
    {
        KqWarpAct::ExpInt8
    } else {
        KqWarpAct::F32
    }
}

/// Whether a `Linear` of `m` rows takes the 1-warp K-quant GEMV
/// (`native_gemv_kq_warp.comp` / `native_gemv_kq_warp_mrow.comp`) on `act` activations, and which
/// one. Shares the exact decode+MTP-verify symmetry contract with [`kq_fma_choice`], and one `act`
/// serves both so the two streams cannot split between f32 and int8.
#[expect(
    clippy::too_many_arguments,
    reason = "each argument is one input of this routing decision"
)]
pub(super) fn kq_warp_choice(
    on: bool,
    nr: usize,
    act: crate::kernels::KqWarpAct,
    dt: infr_core::DType,
    m: usize,
    in_f: usize,
    w_off: usize,
    mtp_verify: bool,
    breaches: bool,
) -> Option<KqFma> {
    let shape_ok = on
        && crate::kernels::native_gemv_kq_warp_spv(dt, act, false, nr).is_some()
        && crate::kernels::native_gemv_kq_warp_mrow_spv(dt, act, nr).is_some()
        && in_f.is_multiple_of(256)
        && w_off.is_multiple_of(256)
        && !breaches;
    if !shape_ok {
        None
    } else if m == 1 {
        Some(KqFma::Decode)
    } else if mtp_verify && m <= MROW_BANDS[MROW16_BAND].max_m {
        Some(KqFma::Verify)
    } else {
        None
    }
}

/// [`kq_warp_choice`] for a `Linear` on `be_`, with the activation format it runs on.
pub(super) fn kq_warp_gemv(
    be_: &VulkanBackend,
    graph: &Graph,
    dt: infr_core::DType,
    m: usize,
    in_f: usize,
    out_f: usize,
    w_off: usize,
) -> Option<(KqFma, crate::kernels::KqWarpAct)> {
    let t = be_.tuning();
    let vk = &be_.cfg().kernels.vulkan;
    let breaches = crate::recorder::bda_weight_breaches(dt, in_f, out_f, vk);
    let act = kq_warp_act_for(be_.caps(), vk, t, dt, moe_decode_float(be_, graph));
    kq_warp_choice(
        t.gemv_kq_warp,
        t.gemv_kq_warp_rows,
        act,
        dt,
        m,
        in_f,
        w_off,
        graph.mtp_verify,
        breaches,
    )
    .map(|mode| (mode, act))
}

/// Dispatch arm for the 1-warp int8 dp4a `Q2_0`/`PQ2_0`/`Q1_0`/`PQ1_0`/`TQ1_0`/`PTQ1_0` GEMV
/// (`mmv_mw.q2_warp`): decode (`m == 1`) or bit-identical multi-row MTP-verify twin
/// (`mtp_verify && m <= MROW16_BAND.max_m`), carrying the active [`crate::kernels::Q2WarpMode`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Q2Warp {
    Decode(crate::kernels::Q2WarpMode),
    Verify(crate::kernels::Q2WarpMode),
}

/// Whether a `Linear` of `m` rows takes the 1-warp int8 dp4a
/// `Q2_0`/`PQ2_0`/`Q1_0`/`PQ1_0`/`TQ1_0`/`PTQ1_0` GEMV
/// (`native_mmv_q2_warp.comp` / `native_mmv_q2_warp_mrow.comp`), and which arm. One predicate
/// gates both decode and MTP-verify so the two streams stay bit-identical row for row.
#[expect(
    clippy::too_many_arguments,
    reason = "each argument is one input of this routing decision"
)]
pub(super) fn q2_warp_choice(
    caps: &infr_core::backend::Capabilities,
    vk: &infr_core::config::VulkanCfg,
    t: &crate::tuning::Tuning,
    dt: infr_core::DType,
    m: usize,
    in_f: usize,
    out_f: usize,
    w_off: usize,
    mtp_verify: bool,
    moe_float: bool,
    breaches: bool,
) -> Option<Q2Warp> {
    let mode = t.mmv_q2_warp;
    mode.outputs_per_wg()?;
    let align = match dt {
        infr_core::DType::Q2_0 | infr_core::DType::Pq1_0 => 64,
        infr_core::DType::Pq2_0 | infr_core::DType::Q1_0 | infr_core::DType::Ptq1_0 => 128,
        infr_core::DType::Tq1_0 => 256,
        _ => return None,
    };
    let shape_ok = caps.i8_dot
        && vk.mmv
        && t.mmv_decode_int8(dt)
        && !moe_float
        && in_f.is_multiple_of(align)
        && w_off.is_multiple_of(align)
        && in_f.saturating_mul(out_f) >= t.mmv_mw_min_elems
        && !breaches
        && crate::kernels::native_mmv_q2_warp_spv(dt, mode, false).is_some()
        && crate::kernels::native_mmv_q2_warp_mrow_spv(dt, mode).is_some();
    if !shape_ok {
        None
    } else if m == 1 {
        Some(Q2Warp::Decode(mode))
    } else if mtp_verify && m <= MROW_BANDS[MROW16_BAND].max_m {
        Some(Q2Warp::Verify(mode))
    } else {
        None
    }
}

/// [`q2_warp_choice`] for a `Linear` on `be_`.
pub(super) fn q2_warp_gemv(
    be_: &VulkanBackend,
    graph: &Graph,
    dt: infr_core::DType,
    m: usize,
    in_f: usize,
    out_f: usize,
    w_off: usize,
) -> Option<Q2Warp> {
    let vk = &be_.cfg().kernels.vulkan;
    let breaches = crate::recorder::bda_weight_breaches(dt, in_f, out_f, vk);
    q2_warp_choice(
        be_.caps(),
        vk,
        be_.tuning(),
        dt,
        m,
        in_f,
        out_f,
        w_off,
        graph.mtp_verify,
        moe_decode_float(be_, graph),
        breaches,
    )
}

/// The tuning parameter `mmv_mw.moe_float` on a graph with routed experts (an `Op::MoeFfn`): every
/// one-row `Linear` of it, and an MTP verify batch's (which must score as one row does), then skips
/// the int8 decode GEMVs, exactly as `mmv_mw.decode_int8 = false` makes every graph do. Off,
/// the graph is not asked; on, the answer is memoized on the graph
/// (`Graph::has_routed_experts`), so a path that lowers every token does not rescan its ops.
///
/// The graph asked is the one compiled into the plan, which is not always the whole forward: the
/// multi-GPU wrappers compile segments of it (`crate::multi::segment`) and the seam's
/// layer-major prefill builds layer spans. Each sets `Graph::part_of_routed` from the whole, so a
/// part without an `Op::MoeFfn` still answers for the model.
pub(super) fn moe_decode_float(be_: &VulkanBackend, graph: &Graph) -> bool {
    be_.tuning().mmv_mw_moe_float && graph.has_routed_experts()
}

/// The int8 decode GEMV tier: whether a one-row `Linear` of `dt` quantizes its activations to
/// int8 and takes `linear_mmv_mrow` at rows=1, the same kernel and reduction as the m>=3 verify
/// tier (`native_mmv_mrow.comp`), or falls through to the dequantizing float GEMVs. `true` only on
/// a device with an int8 dot, for a format the tuning parameter `mmv_mw.decode_int8` turns on
/// ([`crate::tuning::Tuning::mmv_decode_int8`]), at a shape past the size floor that has a build.
///
/// Why an int8 decode tier: on wave32-native GPUs (NVIDIA/Intel) the scalar-dequant decode GEMV is
/// bound by its f32 dequant ALU and register pressure, not by the reduction, so no reshaping of
/// it reaches the memory bandwidth; dotting the raw int8 blocks does.
///
/// Why per format: the int8 tier pays a per-dispatch activation-quantize pass and saves the
/// weight-unpack ALU. `mmv_mw.decode_int8`'s generic default is on for all 12 `Axis::Dtype`
/// formats (`q4_k`, `q6_k`, `q2_k`, `q3_k`, `q5_k`, `q8_0`, `q4_0`, `q5_0`, `q4_1`, `q5_1`,
/// `iq4_nl`, `q2_0`) after cross-tier measurements on RX 7900 XTX, Raphael iGPU, Intel Xe1, and
/// NVIDIA MX550 showed decode wins across the board (`tuning/families/gemv.rs`). Table rows
/// override the default per device class: `radv-rdna4-q4k-decode-float` turns Q4_K off on RDNA4
/// under RADV, where the float GEMV is the faster one (`tuning/table.toml`). The measurements
/// behind each choice are in the CHANGELOG and `docs/perf/results.md`.
///
/// Why rows=1 of the verify kernel and not `native_mmv_mw.comp`: two int8 kernels that quantize
/// the same activations and dot the same integers still differ when their cross-sub-block
/// summation order differs, enough to flip an occasional greedy argmax between plain decode and
/// an MTP verify batch. "Both streams int8" is necessary but not sufficient; the two must be
/// bit-identical at the same position. A row's math in `native_mmv_mrow.comp` depends only on its
/// own activation slice, never on `rows`, so with `mmv_mrow.m1_decode` off decode and verify are
/// bit-identical by construction (`mmv_row1_bit_identical`); with it on, Q4_K and Q6_K decode runs a
/// build of its own, and equal bits are up to the driver. No decode tier dispatches
/// `native_mmv_mw.comp` on any vendor; only its parity tests do.
///
/// Symmetry (MTP verify only): the same parameter gates every format's entry into the m>=3 int8
/// `mrow` kernel for an MTP-verify batch (`Graph::mtp_verify`, see [`mrow_int8_dtype_ok`]'s
/// `verify` arm), so a format is int8 in both the decode and the verify stream or in neither; one
/// int8 and the other float is the bug class that broke Q5_K token identity. Ordinary prefill is
/// not gated by it at all (it reads `mmv_mrow.prefill_int8`, whose default,
/// [`mrow_int8_prefill_dtypes`], is a superset of this one's default: prefill has no bit-identity
/// partner to protect). The MTP-verify half is dormant while the speculative path is parked
/// (`infr_llama::mtp::mtp_enabled`); the invariant and its unit guard stay green so re-enabling MTP
/// is a policy question.
///
/// `INFR_TUNE=mmv_mw.decode_int8=true` puts every format with an int8 decode arm (all 13) on the
/// tier on any device, for A/B measurement of the decode and MTP-verify tier only (ordinary prefill
/// is unaffected); `mmv_mw.decode_int8=false` takes every one off (prefill is controlled by
/// `mmv_mrow.prefill_int8` and the general `INFR_MMV`/`INFR_MROW` kill switches instead), and
/// `mmv_mw.decode_int8@<format>` one format. Both streams read the one parameter, so the A/B
/// escapes stay symmetric too.
pub(super) fn mmv_mw_choice(
    caps: &infr_core::backend::Capabilities,
    vk: &infr_core::config::VulkanCfg,
    t: &crate::tuning::Tuning,
    dt: infr_core::DType,
    in_f: usize,
    out_f: usize,
    res: bool,
) -> bool {
    if !caps.i8_dot || !t.mmv_decode_int8(dt) {
        return false;
    }
    // Enforce the 32-element K alignment and the optional element-count floor (`mmv_mw.min_elems`,
    // default 0 = no floor unless raised by a device row or override to keep tiny projections on
    // the float GEMV).
    if !in_f.is_multiple_of(32) || in_f.saturating_mul(out_f) < t.mmv_mw_min_elems {
        return false;
    }
    // SPIR-V existence gate: the rows=1 path dispatches exactly the build this lookup names (same
    // knobs, same residual flag), so `true` here can never reach a variant the recorder lacks —
    // the residual twins cover the same layouts as the plain int8 mrow builds.
    crate::recorder::mmv_mrow_variant(vk, dt, 1, in_f, res, crate::recorder::MmvO4::of(t)).is_some()
}
