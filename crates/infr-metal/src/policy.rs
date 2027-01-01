//! The pure selection and refusal logic the executor calls, free of Metal types so it also builds
//! and is tested off macOS: `tests/policy.rs` includes this file by path, which is how a Linux run
//! checks it.

use std::sync::atomic::{AtomicU64, Ordering};

/// The key entries per lane (`KPL`) the DeltaNet kernels are instantiated for, in the order of
/// the executor's per-variant kernel name lists. The 32 lanes of a simdgroup split a key head, so
/// a head runs only on the instantiation whose `KPL * 32` is exactly its width.
pub const DELTANET_KPL: [usize; 4] = [1, 2, 4, 8];

/// Index into [`DELTANET_KPL`] of the DeltaNet kernel instantiation for key-head width `kd`, or
/// `None` when no instantiation fits it and the op must take the host path. A wider instantiation
/// is never a fallback: its lanes would walk `j * 32 + lane` past `kd`, into the next head's
/// state.
pub fn deltanet_kpl_index(kd: usize) -> Option<usize> {
    DELTANET_KPL.iter().position(|&kpl| kpl * 32 == kd)
}

/// The two f16 flash prefill kernel shapes, which read the KV cache in different block sizes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FlashKernel {
    /// `attnflash_f16kv`: one simdgroup per 8-query tile, two 8-row score fragments per step.
    Single,
    /// `attnflash2_f16kv_*` / `attnflash2_c128_*` / `attnflash2_c256_*` / `attnflash2_gqa_*`:
    /// cooperative, 8-row KV fragments.
    Coop,
}

/// KV rows a causal f16 flash prefill kernel reads for `rows` queries starting at position `pos`
/// — exactly, from the kernels' loops. The extra rows past the newest key are skipped in the
/// edge/diagonal P*V pass (`pw == 0`), so they need not hold finite V values; they must still
/// EXIST in the bound buffer, because it is the K fragment loads (the score stage) that read
/// them, and a K row is read before any masking applies.
///
/// - `Single`: each full 8-query tile loads 16-row blocks from a 16-aligned start while the block
///   start is at or before the tile's newest key, so the last full tile (newest key
///   `pos + floor8(rows) - 1`) reads to the 16-row boundary past it. A partial last tile runs a
///   serial per-query loop that stops at its own newest key, `pos + rows - 1`.
/// - `Coop`: 8-row fragments from a block-aligned start, skipped once they begin past the
///   newest key, so reads end at the 8-row boundary past `pos + rows - 1`.
pub fn flash_kv_rows_read(kernel: FlashKernel, pos: usize, rows: usize) -> usize {
    match kernel {
        FlashKernel::Single => {
            let full = rows / 8 * 8;
            let tiles = if full > 0 {
                (pos + full).next_multiple_of(16)
            } else {
                0
            };
            tiles.max(pos + rows)
        }
        FlashKernel::Coop => (pos + rows).next_multiple_of(8),
    }
}

/// Can `kernel` run `rows` queries at `pos` over K/V buffers holding `cap_rows` rows?
pub fn flash_kv_reads_fit(kernel: FlashKernel, pos: usize, rows: usize, cap_rows: usize) -> bool {
    flash_kv_rows_read(kernel, pos, rows) <= cap_rows
}

/// Can a causal cooperative flash kernel with KV block width `kv_block` (`64`, `128`, or `256`)
/// run `rows` queries at `pos` over a buffer holding `buf_rows` rows with logical ring capacity
/// `cap_rows` (`0` when unwrapped)?
///
/// Unwrapped calls (`cap_rows == 0 || cap_rows >= pos + rows`) delegate to
/// [`flash_kv_reads_fit`]. Wrapped calls require a sliding window (`window > 0`), a non-zero
/// `kv_block` dividing `cap_rows` (so every `kv_block`-row chunk starting at `ic % cap_rows`
/// stays contiguous in `[0, cap_rows)` without splitting across the ring wrap), `cap_rows` rows
/// present in the bound buffer, and `cap_rows` wide enough to hold the entire live key span of
/// the call without overwriting a live key.
pub fn flash_coop_ring_fits(
    pos: usize,
    rows: usize,
    window: usize,
    kv_block: usize,
    cap_rows: usize,
    buf_rows: usize,
) -> bool {
    let end = pos + rows;
    if cap_rows == 0 || cap_rows >= end {
        return flash_kv_reads_fit(FlashKernel::Coop, pos, rows, buf_rows);
    }
    if window == 0 || kv_block == 0 || cap_rows > buf_rows || !cap_rows.is_multiple_of(kv_block) {
        return false;
    }
    let lo_call = (pos + 1).saturating_sub(window);
    let live_span = end.saturating_sub(lo_call);
    live_span <= cap_rows
}

/// The EXL3 weight mode [`MetalBackend::capabilities`](crate::MetalBackend) advertises: dense
/// unpadded F16 weights dequantized once at load by `seam/exl3.rs` and run on Metal's native F16
/// linear kernels.
pub const EXL3_WEIGHTS: infr_core::Exl3Weights = infr_core::Exl3Weights::DenseF16Unpadded;

/// The multiple Metal's KV caches (and the f16 dequant scratch) round their row capacity up to:
/// the largest flash block, so a cache holding the context rounded up to it holds every row
/// either flash kernel reads for any prefill that fits the context.
pub const KV_ROW_ALIGN: usize = 16;

/// The attention kernel families the executor chooses between for a cache read as f16 (natively
/// or through the dequant scratch) or f32. The q8, native-q4 and canvas paths are decided before
/// this; the executor maps each family to its kernel name for the head size.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AttnKernel {
    /// GQA-packed, split-KV cooperative flash (hd 64/128/256) with `n_splits` KV partitions.
    Flash2Gqa { n_splits: usize },
    /// Cooperative flash at 256 KV positions per step (deep wide-batch hd 64/128 prefill).
    Flash2C256,
    /// Cooperative flash at 128 KV positions per step (the 4-row, many-head, hd 128 shape).
    Flash2C128,
    /// Cooperative flash, per head-size instantiation (hd 64/128/256).
    Flash2,
    /// Single-simdgroup flash (any hd % 8 == 0 up to 128).
    Flash,
    /// Vector flash for long-context decode (hd 64/128/256).
    Vec,
    /// 32-way split-KV.
    Split32,
    /// 8-way split-KV.
    Split,
    /// One simdgroup per (query, head).
    Plain,
}

/// A pipeline [`select_attention`] asks the device about: does it exist and take the threadgroup
/// width its kernel needs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AttnPipe {
    Flash2Gqa,
    Flash2Reduce,
    Flash2C256,
    Flash2C128,
    Flash2,
    Vec,
    Split32,
    Split,
}

/// The launch shape [`select_attention`] routes on.
#[derive(Clone, Copy, Debug)]
pub struct AttnShape {
    /// The kernels read f16 K/V (an f16 cache or the dequant scratch); f32 otherwise.
    pub(crate) f16: bool,
    pub(crate) rows: usize,
    pub(crate) n_head: usize,
    pub(crate) n_kv: usize,
    pub(crate) kv_len: usize,
    pub(crate) head_dim: usize,
    /// Position of the first query row.
    pub(crate) pos: usize,
    /// Sliding-window size (`0` for full causal attention).
    pub(crate) window: usize,
    /// Logical ring capacity in rows (`0` when unwrapped or unbounded).
    pub(crate) cap_rows: usize,
    /// Rows the bound K and V buffers both hold.
    pub(crate) kv_cap_rows: usize,
}

/// Matches `QT` in `attnflash2_gqa_f16kv_t` (`shaders/attention.metal`).
pub const ATTN_GQA_QT: usize = 8;
/// Matches `C` in `attnflash2_gqa_f16kv_t` (`shaders/attention.metal`).
pub const ATTN_GQA_KV_BLOCK: usize = 32;
/// Matches `ATTN_GQA_MAX_SPLITS` in `attnflash2_gqa_reduce_f32` (`shaders/attention.metal`).
pub const ATTN_GQA_MAX_SPLITS: usize = 32;
/// Minimum active causal depth (`pos + rows`) for [`AttnKernel::Flash2Gqa`]. Below 4,096 keys
/// on M3 Pro, split-KV partial writes and the reduction pass lose to single-dispatch
/// `attnflash2_f16kv` / `attnvec_f16kv`.
pub const ATTN_GQA_MIN_CAUSAL_END: usize = 4096;
/// Higher active causal depth floor for shapes where existing kernels beat split-KV at 4,096 keys
/// on M3 Pro: wide 9..=16-row `hd <= 128` launches (`rows * n_head >= 128`), and narrow 2..=3-row
/// `hd == 256` launches.
pub const ATTN_GQA_DEEP_MIN_CAUSAL_END: usize = 8192;
/// Matches `C` in `attnflash2_c256_f16kv_hd{64,128}` (`shaders/attention.metal`).
pub const ATTN_FLASH2_C256_KV_BLOCK: usize = 256;
/// Minimum query rows for [`AttnKernel::Flash2C256`]. Shorter launches at an unaligned depth
/// spend proportionally more time in the scalar diagonal pass (up to 256 keys vs 64), so
/// `rows < 256` stays on [`AttnKernel::Flash2Gqa`] / [`AttnKernel::Flash2C128`] /
/// [`AttnKernel::Flash2`].
pub const ATTN_FLASH2_C256_MIN_ROWS: usize = 256;
/// Minimum effective KV span (`min(pos + rows / 2, window)` when windowed) for `hd == 64`
/// [`AttnKernel::Flash2C256`].
pub const ATTN_FLASH2_C256_HD64_MIN_KV: usize = 4096;
/// Minimum effective KV span (`min(pos + rows / 2, window)` when windowed) for `hd == 128`
/// [`AttnKernel::Flash2C256`].
pub const ATTN_FLASH2_C256_HD128_MIN_KV: usize = 8192;

/// Choose the KV split count for [`AttnKernel::Flash2Gqa`], targeting enough threadgroups to
/// saturate the GPU while keeping at least `MIN_BLKS_PER_SPLIT` blocks of `ATTN_GQA_KV_BLOCK`
/// positions per split. The targets
/// (144 for `hd <= 128`, 72 for `hd == 256`) were tuned on Apple M3 Pro (18 GPU cores); `hd = 256`
/// uses a lower target so split partial buffers and the reduction pass stay small.
pub fn attn_gqa_splits(s: &AttnShape) -> usize {
    const MIN_BLKS_PER_SPLIT: usize = 4;

    if s.n_kv == 0 || !s.n_head.is_multiple_of(s.n_kv) || s.rows == 0 {
        return 1;
    }
    let target_tgs = if s.head_dim == 256 { 72 } else { 144 };
    let gqa = s.n_head / s.n_kv;
    let ntq = (s.rows * gqa).div_ceil(ATTN_GQA_QT);
    let base_tiles = s.n_kv * ntq;
    if base_tiles >= target_tgs {
        return 1;
    }
    let abs_max = s.pos + s.rows - 1;
    let n_blks = abs_max / ATTN_GQA_KV_BLOCK + 1;
    let max_splits = (n_blks / MIN_BLKS_PER_SPLIT).clamp(1, ATTN_GQA_MAX_SPLITS);
    target_tgs.div_ceil(base_tiles.max(1)).clamp(1, max_splits)
}

/// The attention kernel family for `s`. `usable` answers whether a pipeline can run; it is asked
/// in routing order. The deep wide-batch C=256 pipeline (`hd` 64/128, `rows >= 256`, average
/// active KV span >= 4,096 for `hd=64` or >= 8,192 for `hd=128`, `coop_fits(256)`) is tried first
/// for wide launches before falling back to C=64; the four-row C=128 pipeline runs below 4,096
/// active keys, for sliding-window launches on a plain cache (a wrapped ring needs
/// `rows * n_head >= 256`), or when the GQA pipeline is unavailable, and is asked about only once
/// its shape and ring/read-fit conditions hold; the standard cooperative one is asked about for
/// every head size it is instantiated for whose ring/read-fit conditions hold, whatever the launch.
///
/// Small-batch causal f16 launches (`window == 0`, `rows in 2..=16`, `pos + rows >= 4096`, or
/// `>= 8192` for wide 9..=16-row `hd <= 128` launches with `rows * n_head >= 128` and narrow
/// 2..=3-row `hd == 256` launches) take GQA-packed split-KV cooperative flash when its pipeline
/// fits and the bound buffers hold every row it reads. Wide launches on an f16 cache take flash:
/// cooperative where its head size is
/// instantiated, its ring/read-fit check passes ([`flash_coop_ring_fits`]), and its pipeline fits,
/// else single-simdgroup (which tops out at hd 128) — only when unwrapped and the bound buffers
/// hold every row it reads ([`flash_kv_reads_fit`]). Wrapped sliding-window rings require
/// `rows * n_head >= 256` (including 4-row launches) because narrower wrapped launches under-fill
/// the GPU and pay extra `cast_f32_f16` dispatches instead of reading `f32` `Q` directly in the
/// vector kernel. Otherwise the split-KV family serves short-launch or long-context shapes (vector
/// flash first on f16, then 32-way, then 8-way, each gated on its pipeline) and the plain kernel
/// the rest.
pub fn select_attention<E>(
    s: &AttnShape,
    mut usable: impl FnMut(AttnPipe) -> Result<bool, E>,
) -> Result<AttnKernel, E> {
    let (rows, nh, kv_len, hd) = (s.rows, s.n_head, s.kv_len, s.head_dim);
    let fits = |k| flash_kv_reads_fit(k, s.pos, rows, s.kv_cap_rows);
    let coop_fits = |c| flash_coop_ring_fits(s.pos, rows, s.window, c, s.cap_rows, s.kv_cap_rows);
    let instantiated = matches!(hd, 64 | 128 | 256);
    let causal_end = s.pos + rows;
    let min_causal_end = if (hd <= 128 && rows > 8 && rows * nh >= 128) || (hd == 256 && rows < 4) {
        ATTN_GQA_DEEP_MIN_CAUSAL_END
    } else {
        ATTN_GQA_MIN_CAUSAL_END
    };
    let prefer_gqa = s.f16
        && s.window == 0
        && instantiated
        && s.n_kv > 0
        && nh.is_multiple_of(s.n_kv)
        && (2..=16).contains(&rows)
        && causal_end >= min_causal_end
        && (s.cap_rows == 0 || s.cap_rows >= kv_len.max(causal_end))
        && fits(FlashKernel::Coop);
    if prefer_gqa && usable(AttnPipe::Flash2Gqa)? {
        let mut n_splits = attn_gqa_splits(s);
        if n_splits > 1 && !usable(AttnPipe::Flash2Reduce)? {
            n_splits = 1;
        }
        return Ok(AttnKernel::Flash2Gqa { n_splits });
    }
    let wrapped = s.cap_rows > 0 && s.cap_rows < s.pos + rows;
    // Below 256 rows*heads on a wrapped ring, cooperative flash launches fewer than 32
    // threadgroups and pays extra `cast_f32_f16` dispatches while `attnvec_f16kv_*` reads f32 Q
    // directly.
    let launch_wide = rows * nh >= if wrapped { 256 } else { 128 };
    let avg_prefix = s.pos + rows / 2;
    let effective_kv = if s.window > 0 {
        avg_prefix.min(s.window)
    } else {
        avg_prefix
    };
    let c256_min_kv = match hd {
        64 => ATTN_FLASH2_C256_HD64_MIN_KV,
        128 => ATTN_FLASH2_C256_HD128_MIN_KV,
        _ => usize::MAX,
    };
    let flash2 = if s.f16
        && launch_wide
        && rows >= ATTN_FLASH2_C256_MIN_ROWS
        && effective_kv >= c256_min_kv
        && coop_fits(ATTN_FLASH2_C256_KV_BLOCK)
        && usable(AttnPipe::Flash2C256)?
    {
        Some(AttnKernel::Flash2C256)
    } else if s.f16
        && rows == 4
        && nh >= 16
        && kv_len >= 64
        && hd == 128
        && coop_fits(128)
        && usable(AttnPipe::Flash2C128)?
    {
        Some(AttnKernel::Flash2C128)
    } else if instantiated && coop_fits(64) && usable(AttnPipe::Flash2)? {
        Some(AttnKernel::Flash2)
    } else {
        None
    };
    let launch_four = !wrapped && rows == 4 && rows * nh >= 64 && flash2.is_some();
    let prefer_flash = s.f16
        && (launch_wide || launch_four)
        && kv_len >= 64
        && hd.is_multiple_of(8)
        && (hd <= 128 || flash2.is_some());
    if prefer_flash {
        if let Some(k) = flash2 {
            return Ok(k);
        }
        if fits(FlashKernel::Single) {
            return Ok(AttnKernel::Flash);
        }
    }
    let split = rows * nh < 128 || kv_len >= 128;
    if s.f16 && split && kv_len >= 128 && instantiated && usable(AttnPipe::Vec)? {
        return Ok(AttnKernel::Vec);
    }
    if split && kv_len >= 128 && hd <= 128 && usable(AttnPipe::Split32)? {
        return Ok(AttnKernel::Split32);
    }
    if split && hd <= 512 && usable(AttnPipe::Split)? {
        return Ok(AttnKernel::Split);
    }
    Ok(AttnKernel::Plain)
}

/// Shortest sliding window admitted by the multi-threadgroup `hd = 256` decode split-KV kernels
/// (`attnvec_split_f16kv_hd256` / `attnvec_dyn_split_f16kv_hd256`). Shorter windows stay on the
/// single-threadgroup `attnvec` kernel, whose cache slice is small enough that launching extra
/// split threadgroups plus the reduction pass costs more than it saves.
pub const DECODE_SPLIT_MIN_WINDOW: usize = 2048;

/// Target threadgroup count (`n_head * n_splits`) for the `hd = 256` decode split-KV kernels.
pub const DECODE_SPLIT_TARGET_TGS: usize = 32;

/// Number of KV splits for a decode launch routed to `attnvec_split_f16kv_hd256` /
/// `attnvec_dyn_split_f16kv_hd256`, or `None` when the launch stays on the single-threadgroup
/// vector kernel.
///
/// Only under-subscribed single-row `f16` `head_dim = 256` launches (`1 <= n_head <= 8`) with
/// full causal context (`window == 0`) or a long sliding window (`window >= 2048`) split.
/// Returns `n_splits` in `2..=32` (at least 2 splits so the reduction kernel always pays for an
/// actual split).
pub fn decode_split_splits(
    f16: bool,
    rows: usize,
    n_head: usize,
    head_dim: usize,
    window: usize,
) -> Option<usize> {
    if !f16
        || rows != 1
        || head_dim != 256
        || !(1..=8).contains(&n_head)
        || (window > 0 && window < DECODE_SPLIT_MIN_WINDOW)
    {
        return None;
    }
    Some((DECODE_SPLIT_TARGET_TGS / n_head).clamp(2, 32))
}

/// Minimum `kv_len` for the 4-query-row tiled bidirectional `hd > 256` kernel
/// (`attention_canvas_hd512_q4_f16kv`). Below this length, the f16 K/V cache is already
/// L2-resident (~138 KiB at `kv_len = 135`, `n_kv = 1`, `hd = 512`), so the 8-way split kernel
/// (`attention_canvas_hd512_f16kv`) beats `q4`'s 3 barriers/tile + 2 KV splits.
pub const CANVAS_HD512_Q4_MIN_KV_LEN: usize = 512;

/// Whether a bidirectional attention launch should prefer `attention_canvas_hd512_q4_f16kv`
/// (subject to its 256-thread pipeline cap).
pub fn prefer_canvas_hd512_q4(f16: bool, hd: usize, rows: usize, kv_len: usize) -> bool {
    f16 && hd > 256 && rows >= 4 && kv_len >= CANVAS_HD512_Q4_MIN_KV_LEN
}

/// Minimum `rows * n_head` for the bidirectional cooperative flash kernel
/// (`attnflash2_canvas_f16kv_hd256`): the wide-launch bar the causal flash routing uses, below
/// which the 8-way split kernel keeps more threadgroups in flight.
pub const CANVAS_FLASH2_MIN_QUERY_HEADS: usize = 128;

/// Minimum `kv_len` for the bidirectional cooperative flash kernel: one 64-position KV block,
/// as on the causal flash routing.
pub const CANVAS_FLASH2_MIN_KV_LEN: usize = 64;

/// Whether a bidirectional attention launch should take the cooperative flash kernel
/// `attnflash2_canvas_f16kv_hd256` (subject to its 128-thread pipeline cap): an f16 K/V view at
/// `head_dim = 256` (the only instantiation), a wide launch over at least one KV block, and K/V
/// buffers holding `kv_cap_rows` rows, enough for every row the kernel reads. Its 8-row K
/// fragments end at the 8-row boundary past the last key, `kv_len - 1`: what the causal
/// cooperative kernel reads for `kv_len` queries from position 0.
pub fn prefer_canvas_flash2(
    f16: bool,
    hd: usize,
    rows: usize,
    n_head: usize,
    kv_len: usize,
    kv_cap_rows: usize,
) -> bool {
    f16 && hd == 256
        && rows * n_head >= CANVAS_FLASH2_MIN_QUERY_HEADS
        && kv_len >= CANVAS_FLASH2_MIN_KV_LEN
        && flash_kv_reads_fit(FlashKernel::Coop, 0, kv_len, kv_cap_rows)
}

/// Upper bound on pooled buffer reuse for small `dev_dst` requests: requests smaller than half
/// this size may still reuse any pooled buffer up to this ceiling, while larger buffers (such as
/// 134 MiB logits/softmax buffers) remain reserved for matching large requests.
pub const POOL_SMALL_REQUEST_MAX_BYTES: usize = 4096;

/// Maximum number of forwards an unused `dev_dst` pool entry may remain cached before eviction.
/// Covers interleaved graphs (such as DiffusionGemma alternating the denoise graph with a
/// single-`Op::EbSample` graph, whose outputs are all direct-bound and use no pooled
/// internals) while bounding pool growth on monotonically growing intermediates (such as MLA
/// `TopkMask`) to at most `POOL_IDLE_FORWARDS_MAX + 1` working sets.
pub const POOL_IDLE_FORWARDS_MAX: u64 = 4;

/// Whether a pooled buffer last used on forward `last_used_gen` should be retained after
/// completing forward `current_gen`.
pub fn pool_entry_survives(last_used_gen: u64, current_gen: u64) -> bool {
    current_gen.saturating_sub(last_used_gen) <= POOL_IDLE_FORWARDS_MAX
}

/// Pick the best-fit pooled device buffer for a `dev_dst` request of `need_bytes` bytes: the
/// smallest buffer whose length is at least `need_bytes` and at most
/// `need_bytes.saturating_mul(2).max(POOL_SMALL_REQUEST_MAX_BYTES)` (so a small activation never
/// steals a 134 MiB logits/softmax buffer and forces a second 134 MiB allocation later in the same
/// forward).
pub fn pick_pooled_buf_index(
    lengths: impl IntoIterator<Item = usize>,
    need_bytes: usize,
) -> Option<usize> {
    let max_bytes = need_bytes
        .saturating_mul(2)
        .max(POOL_SMALL_REQUEST_MAX_BYTES);
    lengths
        .into_iter()
        .enumerate()
        .filter(|&(_, len)| len >= need_bytes && len <= max_bytes)
        .min_by_key(|&(_, len)| len)
        .map(|(idx, _)| idx)
}

/// The capacity, in elements, to allocate for a pooled scratch buffer that holds `have` elements
/// (`None`: nothing pooled yet) when an op needs `need`, on a device whose largest buffer holds
/// `max` elements; `None` means the pooled buffer already fits and is reused. Growth at least
/// doubles, so a request that grows by a little per call (the KV dequant prepass grows by one row
/// per decode token) reallocates a logarithmic number of times over a generation rather than on
/// every token; a first request, or a jump past double, gets exactly what it asked for. Doubling
/// never takes a request that fits the device past `max`; one that does not fit is asked for as
/// is, so the allocation error names its size.
pub fn scratch_capacity(have: Option<usize>, need: usize, max: usize) -> Option<usize> {
    match have {
        Some(cap) if cap >= need => None,
        Some(cap) => {
            let grown = need.max(cap.saturating_mul(2));
            Some(if need <= max { grown.min(max) } else { grown })
        }
        None => Some(need),
    }
}

/// Can the executor's STATIC walk run `g` once per token, with only the bound positions buffer
/// advanced, and decode each position correctly? `Ok` names the positions tensor the walk takes
/// the live position from (it must be bound); `Err` says why not.
///
/// The walk patches a decode-shaped graph (one with a single-row `Attention`) from live state:
/// it reads the position off the buffer bound to the first `QkNormRope`/`Rope`'s `positions`
/// (`run_graph`'s `dynpos`) and overrides the baked `pos` of every single-row `WriteKv` and the
/// baked `pos`/`kv_len` of every single-row `Attention` with it. Every other op either reads no
/// position or reads one this override does not reach, and the match below decides each op by
/// name, with no catch-all arm, so a new `Op` cannot be admitted without a decision here.
pub fn static_walk_live_positions(
    g: &infr_core::graph::Graph,
) -> Result<infr_core::tensor::TensorId, &'static str> {
    use infr_core::graph::{AttnMask, Op};
    let positions = g
        .ops
        .iter()
        .find_map(|op| match op {
            Op::QkNormRope { positions, .. } | Op::Rope { positions, .. } => Some(*positions),
            _ => None,
        })
        .ok_or("no rope op names a positions buffer for the walk to read the live position from")?;
    if !g.ops.iter().any(|op| {
        matches!(
            op,
            Op::Attention { rows: 1, .. }
                | Op::Mla { rows: 1, .. }
                | Op::MsaAttention { rows: 1, .. }
        )
    }) {
        return Err("no single-row attention, so the walk does not take the live position");
    }
    for op in &g.ops {
        match op {
            // Rope reads its positions per execute: the walk loads every bound Input afresh, and
            // `ensure_device` uploads that load. QkNormRope's kernel reads the bound buffer
            // itself. `neox`, `backward` and the frequency factors change the rotation, not where
            // its position comes from.
            Op::Rope { .. } | Op::QkNormRope { .. } => {}
            // The walk overrides a single-row write's `pos`; a multi-row write keeps its baked
            // rows.
            Op::WriteKv { rows, .. } => {
                if *rows != 1 {
                    return Err("a multi-row WriteKv keeps its baked position");
                }
            }
            Op::Attention {
                rows,
                mask,
                key_bias,
                comp,
                ..
            } => {
                if *rows != 1 {
                    return Err("a multi-row Attention keeps its baked position and length");
                }
                // A causal or sliding window is measured from the overridden `pos`; canvas and
                // encoder bidirectional windows keep baked positions.
                if matches!(
                    mask,
                    AttnMask::Canvas { .. }
                        | AttnMask::BidirectionalSwa(_)
                        | AttnMask::BidirectionalLeftWindow(_)
                        | AttnMask::BidirectionalAlibi { .. }
                ) {
                    return Err("a non-causal Attention mask is incompatible with decode replay");
                }
                // The score bias is `[rows, kv_len]` at the baked length (`TopkMask` makes it).
                // Sinks are a per-head weight and read no position.
                if key_bias.is_some() {
                    return Err("an Attention key_bias is sized for the baked length");
                }
                // A compressed segment's committed length and bias are the baked step's.
                if comp.is_some() {
                    return Err("an Attention comp segment keeps its baked length");
                }
            }
            Op::Mla { rows, mask, .. } => {
                if *rows != 1 {
                    return Err("a multi-row Mla keeps its baked position and length");
                }
                if !matches!(mask, AttnMask::Causal | AttnMask::SlidingWindow(_)) {
                    return Err("a non-causal Mla mask is incompatible with decode replay");
                }
            }
            Op::TopkMask { rows, .. } => {
                if *rows != 1 {
                    return Err("a multi-row TopkMask keeps its baked length");
                }
            }
            Op::LightningIndexer { rows, .. } => {
                if *rows != 1 {
                    return Err("a multi-row LightningIndexer keeps its baked position and length");
                }
            }
            Op::LightningIndexerCand { rows, .. } => {
                if *rows != 1 {
                    return Err(
                        "a multi-row LightningIndexerCand keeps its baked position and length",
                    );
                }
            }
            Op::MsaIndexer { rows, .. } => {
                if *rows != 1 {
                    return Err("a multi-row MsaIndexer keeps its baked position and length");
                }
            }
            Op::MsaAttention { rows, .. } => {
                if *rows != 1 {
                    return Err("a multi-row MsaAttention keeps its baked position and length");
                }
            }
            Op::CompressPool { .. } => return Err("CompressPool pools a baked number of rows"),
            Op::IndexPool { .. } => {}
            Op::IndexPoolSelect { rows, .. } => {
                if *rows != 1 {
                    return Err("a multi-row IndexPoolSelect keeps its baked length");
                }
            }
            Op::GatherRows { .. } => return Err("GatherRows gathers a baked number of rows"),
            Op::AttnTemp { rows, .. } => {
                if *rows != 1 {
                    return Err("a multi-row AttnTemp scales by its baked position");
                }
            }
            Op::Ssmax { rows, .. } => {
                if *rows != 1 {
                    return Err("a multi-row Ssmax scales by its baked position");
                }
            }
            Op::Penalties { .. } => {}
            // No position: elementwise, norms, projections, sampling, gathers, copies, MoE and
            // the recurrent ops (whose state is the bound buffer, read and written in place).
            Op::ActQuant { .. }
            | Op::RmsNorm { .. }
            | Op::RmsNormAdd { .. }
            | Op::LayerNorm { .. }
            | Op::Linear { .. }
            | Op::Softmax { .. }
            | Op::QkNorm { .. }
            | Op::GatedRmsNorm { .. }
            | Op::HyperConnectMix { .. }
            | Op::HyperConnectPre { .. }
            | Op::HyperConnectPost { .. }
            | Op::HyperConnectPreGated { .. }
            | Op::HyperConnectPostGated { .. }
            | Op::HyperConnectMixIndep { .. }
            | Op::HyperConnectPostIndep { .. }
            | Op::Silu { .. }
            | Op::Gelu { .. }
            | Op::GeluErf { .. }
            | Op::ReluSquared { .. }
            | Op::Xielu { .. }
            | Op::GaussianTopk { .. }
            | Op::MatchMagnitude { .. }
            | Op::AltupPredict { .. }
            | Op::Mamba2 { .. }
            | Op::PleGate { .. }
            | Op::GatedAct { .. }
            | Op::GatedActFused { .. }
            | Op::Add { .. }
            | Op::AddBias { .. }
            | Op::Scale { .. }
            | Op::MulVec { .. }
            | Op::Hadamard { .. }
            | Op::HadamardPerm { .. }
            | Op::Softcap { .. }
            | Op::SoftmaxLinear { .. }
            | Op::Argmax { .. }
            | Op::ArgmaxProb { .. }
            | Op::Sample { .. }
            | Op::EbSample { .. }
            | Op::ExpSparseSoft { .. }
            | Op::EmbedGather { .. }
            | Op::GatherI32 { .. }
            | Op::Copy { .. }
            | Op::CopyStrided { .. }
            | Op::MoeFfn { .. }
            | Op::MoeRoute { .. }
            | Op::Conv1dSilu { .. }
            | Op::ShortConv { .. }
            | Op::HeadGate { .. }
            | Op::DeltaNet { .. }
            | Op::Kda { .. }
            | Op::MoeSharedExpertAdd { .. }
            | Op::AttnRes { .. } => {}
        }
    }
    Ok(positions)
}

/// Can a single-row decode of `g` take `pos`, the position its bound positions buffer names, and
/// the `steps - 1` positions after it? `Err` for a negative one, which the kernels read as a
/// `u32`, and for rows that would end past the shallowest non-ring KV cache `g` reads or writes.
/// Sliding-window caches (`AttnMask::SlidingWindow(w)` with `w > 0`) whose row capacity `cap_rows`
/// is at least `w` wrap modulo `cap_rows` and accept arbitrary non-negative positions (within
/// `u32`); a sliding-window cache shallower than `w` cannot wrap without clobbering live window
/// entries and still bounds the position. A single-row attention's `key_bias` is read up to the
/// live length, so it must hold that many keys.
pub fn check_decode_position(
    g: &infr_core::graph::Graph,
    pos: i32,
    steps: usize,
) -> Result<(), String> {
    use infr_core::graph::{AttnMask, Op};
    use infr_core::tensor::TensorId;
    let first = usize::try_from(pos)
        .map_err(|_| format!("metal backend: decode position {pos} is negative"))?;
    let mut depth = usize::MAX;
    let mut write_rows = 1;
    let mut bias_keys = usize::MAX;
    let mut swa_ring_caches: Vec<TensorId> = Vec::new();
    let mut non_ring_caches: Vec<TensorId> = Vec::new();

    // First pass: classify KV caches read by attention/indexer ops into ring-capable SWA caches
    // (window > 0 and cap_rows >= window) vs caches that must not wrap.
    for op in &g.ops {
        match *op {
            Op::Attention {
                rows,
                k_cache,
                v_cache,
                n_kv,
                head_dim,
                mask,
                key_bias,
                ..
            } => {
                if let (1, Some(bias)) = (rows, key_bias) {
                    bias_keys = bias_keys.min(g.desc(bias).numel());
                }
                let row = (n_kv as usize).saturating_mul(head_dim as usize).max(1);
                let cap_k = g.desc(k_cache).numel() / row;
                let cap_v = g.desc(v_cache).numel() / row;
                let cap = cap_k.min(cap_v);
                if let AttnMask::SlidingWindow(w) = mask
                    && w > 0
                    && cap >= w
                {
                    swa_ring_caches.push(k_cache);
                    swa_ring_caches.push(v_cache);
                } else {
                    non_ring_caches.push(k_cache);
                    non_ring_caches.push(v_cache);
                    depth = depth.min(cap);
                }
            }
            Op::Mla {
                rows,
                k_cache,
                kv_lora_rank,
                qk_rope_dim,
                mask,
                key_bias,
                ..
            } => {
                if let (1, Some(bias)) = (rows, key_bias) {
                    bias_keys = bias_keys.min(g.desc(bias).numel());
                }
                let row = (kv_lora_rank as usize)
                    .saturating_add(qk_rope_dim as usize)
                    .max(1);
                let cap = g.desc(k_cache).numel() / row;
                if let AttnMask::SlidingWindow(w) = mask
                    && w > 0
                    && cap >= w
                {
                    swa_ring_caches.push(k_cache);
                } else {
                    non_ring_caches.push(k_cache);
                    depth = depth.min(cap);
                }
            }
            Op::MsaAttention {
                k_cache,
                v_cache,
                n_kv,
                head_dim,
                ..
            } => {
                let row = (n_kv as usize).saturating_mul(head_dim as usize).max(1);
                non_ring_caches.push(k_cache);
                non_ring_caches.push(v_cache);
                depth = depth.min(g.desc(k_cache).numel() / row);
                depth = depth.min(g.desc(v_cache).numel() / row);
            }
            Op::MsaIndexer {
                k_cache, head_dim, ..
            }
            | Op::LightningIndexer {
                k_cache, head_dim, ..
            }
            | Op::LightningIndexerCand {
                k_cache, head_dim, ..
            } => {
                let row = (head_dim as usize).max(1);
                non_ring_caches.push(k_cache);
                depth = depth.min(g.desc(k_cache).numel() / row);
            }
            Op::TopkMask { rows: 1, dst, .. } | Op::IndexPoolSelect { rows: 1, dst, .. } => {
                bias_keys = bias_keys.min(g.desc(dst).numel());
            }
            Op::Penalties {
                hist,
                prompt_len,
                seed_len,
                ..
            } => {
                let hist_len = g.desc(hist).numel();
                let last_pos = first.checked_add(steps.saturating_sub(1));
                if prompt_len > 0 {
                    match last_pos {
                        Some(lp) if lp + 1 >= prompt_len as usize => {
                            let cursor =
                                (seed_len as usize).checked_add(lp - (prompt_len as usize - 1));
                            if cursor.is_none_or(|c| c > hist_len) {
                                return Err(format!(
                                    "metal backend: a decode of {steps} step(s) from position \
                                     {pos} runs past the {hist_len}-entry penalty history"
                                ));
                            }
                        }
                        None => {
                            return Err(format!(
                                "metal backend: a decode of {steps} step(s) from position {pos} \
                                 overflows the penalty history cursor"
                            ));
                        }
                        _ => {}
                    }
                }
            }
            _ => {}
        }
    }

    // Second pass: check WriteKv ops. A write targeting a ring-capable SWA cache (and not also
    // read as a non-ring cache) wraps modulo `cap_rows`, so it only requires `rows <= cap_rows`.
    for op in &g.ops {
        if let Op::WriteKv {
            cache,
            rows,
            row_stride,
            ..
        } = *op
        {
            let cap = g.desc(cache).numel() / (row_stride as usize).max(1);
            if cap == 0 || (rows as usize) > cap {
                return Err(format!(
                    "metal backend: Op::WriteKv of {rows} row(s) exceeds the {cap}-row KV cache"
                ));
            }
            let is_ring = swa_ring_caches.contains(&cache) && !non_ring_caches.contains(&cache);
            if !is_ring {
                depth = depth.min(cap);
                write_rows = write_rows.max(rows as usize);
            }
        }
    }

    let last = first.checked_add(steps.saturating_sub(1));
    if bias_keys != usize::MAX && last.is_none_or(|last| last >= bias_keys) {
        return Err(format!(
            "metal backend: a decode of {steps} step(s) from position {pos} runs past the \
             {bias_keys}-key score bias"
        ));
    }
    if depth == usize::MAX {
        return match last {
            Some(l) if l < u32::MAX as usize => Ok(()),
            _ => Err(format!(
                "metal backend: a decode of {steps} step(s) from position {pos} overflows \
                 the 32-bit position counter"
            )),
        };
    }
    let end = last.and_then(|last| last.checked_add(write_rows));
    match end {
        Some(end) if end <= depth => Ok(()),
        _ => Err(format!(
            "metal backend: a decode of {steps} step(s) from position {pos} runs past the \
             {depth}-row KV cache"
        )),
    }
}

/// Do the QkNormRope and Rope ops of `g` all take their positions from one tensor? A replay tape
/// needs it: each fused KV write takes its row from its own op's buffer, while the driver checks,
/// and a chain advances, only the first.
pub fn one_positions_tensor(g: &infr_core::graph::Graph) -> bool {
    use infr_core::graph::Op;
    let mut positions = g.ops.iter().filter_map(|op| match op {
        Op::QkNormRope { positions, .. } | Op::Rope { positions, .. } => Some(*positions),
        _ => None,
    });
    let first = positions.next();
    positions.all(|p| Some(p) == first)
}

/// The KV writers and their kernels count and index elements in 32 bits: refuse a write of `rows`
/// rows of `row_stride` elements, ending at row `end_rows`, when the count or an index would wrap.
pub fn check_kv_index(rows: usize, end_rows: usize, row_stride: usize) -> Result<(), String> {
    let count_fits = rows
        .checked_mul(row_stride)
        .is_some_and(|n| u32::try_from(n).is_ok());
    // The last index is one short of the end.
    let index_fits = end_rows
        .checked_mul(row_stride)
        .is_some_and(|end| u32::try_from(end.saturating_sub(1)).is_ok());
    if count_fits && index_fits {
        return Ok(());
    }
    Err(format!(
        "metal Op::WriteKv: {rows} rows up to row {end_rows}, {row_stride} elements wide, \
         exceed the KV writers' 32-bit element index"
    ))
}

/// The `[rows, kv_len]` slots of an `Op::TopkMask`, which its kernels index in 32 bits: refuse a
/// mask with more.
pub fn topk_mask_slots(rows: u32, kv_len: u32) -> Result<usize, String> {
    let slots = u64::from(rows) * u64::from(kv_len);
    u32::try_from(slots).map(|n| n as usize).map_err(|_| {
        format!(
            "metal Op::TopkMask: {rows} rows of {kv_len} keys exceed the mask kernels' uint \
             element index"
        )
    })
}

/// Is `op`'s routing one the MoE kernels and the host path implement? `Err` says what is missing.
pub fn check_moe_routing(op: &infr_core::graph::Op) -> Result<(), String> {
    use infr_core::graph::{Activation, Op};
    match *op {
        Op::MoeFfn {
            fused_gate_up,
            ungated,
            ne,
            n_expert,
            n_used,
            act,
            weight_before,
            exp_probs_b,
            gate_exps_b,
            up_exps_b,
            down_exps_b,
            down_scale,
            n_expert_groups,
            n_expert_groups_used,
            expert_ids,
            swiglu_clamp,
            ..
        } => {
            if ne == 0 || n_expert == 0 || n_used == 0 {
                return Err(format!(
                    "Metal MoeFfn: ne ({ne}), n_expert ({n_expert}), and n_used ({n_used}) \
                     must all be non-zero"
                ));
            }
            if n_used > n_expert {
                return Err(format!(
                    "Metal MoeFfn: n_used ({n_used}) exceeds n_expert ({n_expert})"
                ));
            }
            if ungated && fused_gate_up {
                return Err("Metal MoeFfn: ungated is incompatible with fused_gate_up".into());
            }
            if ungated && matches!(act, Activation::Situ { .. }) {
                return Err("Metal MoeFfn: Activation::Situ requires gated up projections".into());
            }
            if ungated && gate_exps_b.is_some() {
                return Err("Metal MoeFfn: ungated Op::MoeFfn takes no gate_exps_b".into());
            }
            if ungated && swiglu_clamp.is_some() {
                return Err("Metal MoeFfn: swiglu_clamp applies to gated activations only".into());
            }
            if weight_before && swiglu_clamp.is_some() {
                return Err(
                    "Metal MoeFfn: swiglu_clamp is defined for output-side weighting only".into(),
                );
            }
            if weight_before
                && (matches!(act, Activation::SwigluOai | Activation::Situ { .. })
                    || gate_exps_b.is_some()
                    || up_exps_b.is_some()
                    || down_exps_b.is_some())
            {
                return Err(
                    "Metal MoeFfn: weight_before is not defined with Activation::SwigluOai, \
                     Activation::Situ, or expert biases"
                        .into(),
                );
            }
            if down_scale.is_some() && down_exps_b.is_some() {
                return Err(
                    "Metal MoeFfn: down_scale with down_exps_b has no defined order".into(),
                );
            }
            if n_expert_groups > 1
                && n_expert_groups_used > 0
                && !n_expert.is_multiple_of(n_expert_groups)
            {
                return Err(format!(
                    "Metal MoeFfn: n_expert ({n_expert}) is not divisible by \
                     n_expert_groups ({n_expert_groups})"
                ));
            }
            // Hash routing supplies the selection outright, so the selection-only bias has nothing
            // to act on: the same exclusion the CPU reference enforces.
            if expert_ids.is_some() && exp_probs_b.is_some() {
                return Err(
                    "Metal MoeFfn: expert_ids (hash routing) supplies the selection — \
                     exp_probs_b has nothing to select"
                        .into(),
                );
            }
            Ok(())
        }
        Op::MoeRoute {
            ne,
            n_expert,
            n_used,
            n_expert_groups,
            n_expert_groups_used,
            ..
        } => {
            if ne == 0 || n_expert == 0 || n_used == 0 {
                return Err(format!(
                    "Metal MoeRoute: ne ({ne}), n_expert ({n_expert}), and n_used ({n_used}) \
                     must all be non-zero"
                ));
            }
            if n_used > n_expert {
                return Err(format!(
                    "Metal MoeRoute: n_used ({n_used}) exceeds n_expert ({n_expert})"
                ));
            }
            if n_expert_groups > 1
                && n_expert_groups_used > 0
                && !n_expert.is_multiple_of(n_expert_groups)
            {
                return Err(format!(
                    "Metal MoeRoute: n_expert ({n_expert}) is not divisible by \
                     n_expert_groups ({n_expert_groups})"
                ));
            }
            Ok(())
        }
        _ => Ok(()),
    }
}

/// The code `moe_topk` in `shaders/moe.metal` switches on to pick `gating`'s arm.
pub fn moe_gating_code(gating: infr_core::graph::MoeGating) -> u32 {
    use infr_core::graph::MoeGating;
    match gating {
        MoeGating::Softmax => 0,
        MoeGating::Sigmoid => 1,
        MoeGating::SqrtSoftplus => 2,
        MoeGating::SoftmaxWeight => 3,
    }
}

/// The op fields the Vulkan or CPU backend reads and no Metal kernel does. All strided inputs
/// (`QkNorm`, `Rope`, `QkNormRope`, `WriteKv`, `DeltaNet`) and `Softmax { scale_buf }` are now
/// implemented on Metal, so this hook stays as the single place to refuse any future unimplemented
/// field.
pub fn check_implemented_fields(_op: &infr_core::graph::Op) -> Result<(), String> {
    Ok(())
}

/// Refuses ops, activations, or masks that the Metal backend does not implement yet at compile
/// time, before any command buffer runs.
pub fn check_supported_graph(g: &infr_core::graph::Graph) -> Result<(), String> {
    use infr_core::graph::{AttnMask, GatedFields, Op};
    for (i, op) in g.ops.iter().enumerate() {
        // The fused self-conditioning softmax-and-projection has no Metal kernel yet: the runner
        // only builds it where the backend fuses it (`Backend::sc_softmax_linear`), so a Metal
        // graph that holds one was built for another backend.
        if matches!(op, Op::SoftmaxLinear { .. }) {
            return Err(format!(
                "op {i} (SoftmaxLinear) is not implemented on Metal: the runner keeps the separate \
                 Op::Softmax and Op::Linear on a backend that does not fuse them"
            ));
        }
        // `Op::MoeFfn` and `Op::MoeRoute` support `router_b` and per-expert biases on both the
        // device and host paths.
        if !matches!(op, Op::MoeFfn { .. } | Op::MoeRoute { .. })
            && let Some(fields) = GatedFields::of(op)
        {
            for (set, what) in [
                (fields.router_b.is_some(), "router_b"),
                (fields.gate_exps_b.is_some(), "gate_exps_b"),
                (fields.up_exps_b.is_some(), "up_exps_b"),
                (fields.down_exps_b.is_some(), "down_exps_b"),
            ] {
                if set {
                    return Err(format!(
                        "op {i} ({}) uses {what}, which this backend does not implement",
                        op.kind()
                    ));
                }
            }
        }
        if let Op::Mla { mask, .. } = *op
            && matches!(
                mask,
                AttnMask::BidirectionalSwa(_)
                    | AttnMask::BidirectionalLeftWindow(_)
                    | AttnMask::BidirectionalAlibi { .. }
            )
        {
            return Err(format!(
                "op {i} (Mla) uses {mask:?}, which is not supported on Metal"
            ));
        }
    }
    Ok(())
}

/// The code `gated_act` / `gated_act_clamped` in `shaders/rope_ffn.metal` switches on to pick
/// `act`'s arm.
pub fn gated_act_code(act: infr_core::graph::Activation) -> u32 {
    use infr_core::graph::Activation;
    match act {
        Activation::Silu => 0,
        Activation::Gelu => 1,
        Activation::Sigmoid => 2,
        Activation::ReluSquared => 3,
        Activation::GeluErf => 4,
        Activation::SwigluOai => 5,
        Activation::Situ { .. } => 6,
    }
}

/// Extra float parameters `(p0, p1)` passed to `gatedact_f32` / `gatedactfused_f32` for
/// `Activation::SwigluOai` (`(alpha, limit)`) and `Activation::Situ` (`(beta, linear_beta)`).
pub fn gated_act_extra_params(act: infr_core::graph::Activation) -> (f32, f32) {
    use infr_core::graph::{Activation, SWIGLU_OAI_ALPHA, SWIGLU_OAI_LIMIT};
    match act {
        Activation::SwigluOai => (SWIGLU_OAI_ALPHA, SWIGLU_OAI_LIMIT),
        Activation::Situ { beta, linear_beta } => (beta, linear_beta),
        _ => (0.0, 0.0),
    }
}

/// Refuses invalid `Activation::Situ` parameters or a SwiGLU clamp on an activation that defines
/// none, as the CPU backend does. `op` names the op in the message.
pub fn check_gated_clamp(
    op: &str,
    act: infr_core::graph::Activation,
    swiglu_clamp: Option<infr_core::graph::SwigluClamp>,
) -> Result<Option<infr_core::graph::SwigluClamp>, String> {
    use infr_core::graph::Activation;
    if let Activation::Situ { beta, linear_beta } = act
        && !(beta > 0.0 && beta.is_finite() && linear_beta.is_finite())
    {
        return Err(format!(
            "metal Op::{op}: Activation::Situ requires finite beta > 0 and finite \
             linear_beta; got {act:?}"
        ));
    }
    if swiglu_clamp.is_some()
        && matches!(
            act,
            Activation::Sigmoid
                | Activation::ReluSquared
                | Activation::SwigluOai
                | Activation::Situ { .. }
        )
    {
        return Err(format!(
            "metal Op::{op}: swiglu_clamp is defined for the gated SiLU/GELU forms only \
             (llama.cpp clamps in its LLM_FFN_SILU arm); got {act:?}"
        ));
    }
    Ok(swiglu_clamp)
}

/// Encodes `swiglu_clamp` as `(clamp_mode, limit)` for `gated_act_clamped` in
/// `shaders/rope_ffn.metal`: `0` = none, `1` = `PreAct`, `2` = `PostAct`.
pub fn gated_clamp_params(swiglu_clamp: Option<infr_core::graph::SwigluClamp>) -> (u32, f32) {
    use infr_core::graph::SwigluClamp;
    match swiglu_clamp {
        None => (0, 0.0),
        Some(SwigluClamp::PreAct(l)) => (1, l),
        Some(SwigluClamp::PostAct(l)) => (2, l),
    }
}

/// The identity of one `MetalBackend`, which every buffer it allocates carries. A backend answers
/// for its own buffers only, so it refuses any other's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BackendId(u64);

impl BackendId {
    /// An identity no other backend of this process has.
    pub fn fresh() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        Self(NEXT.fetch_add(1, Ordering::Relaxed))
    }

    /// Refuses a buffer that `owner` allocated, when that is not this backend.
    pub fn check_owns(self, owner: Self) -> Result<(), String> {
        if self == owner {
            return Ok(());
        }
        Err("metal backend: the buffer belongs to another MetalBackend".into())
    }
}

/// Choose `(ksplit, kchunk)` for quantized split-K cooperative GEMM (`linear_*_cmm_ks` +
/// `cmm_ks_reduce`) at small and mid row counts (`m <= 64`) where the plain 32x64 tile underfills
/// the GPU.
///
/// Returns `Some((ksplit, kchunk))` with `ksplit >= 2`, `kchunk % 32 == 0`,
/// `ksplit * kchunk >= in_f`, and each split covering at least 4 K-steps (`128` elements) on
/// average (the last split may cover fewer, or none, when `kchunk` rounds up). The target grid
/// cap `ksplit * nto * ntm <= TARGET_TGS` (`160`) bounds the partial plane scratch to at most
/// `160 * 32 * 64 * 4 = 1.25 MiB`; returns `None` otherwise so the caller stays on single-pass
/// `linear_*_cmm`.
pub fn quant_cmm_ksplit(m: usize, in_f: usize, out_f: usize) -> Option<(usize, usize)> {
    const MAX_M: usize = 64;
    const TARGET_TGS: usize = 160;
    const MAX_SPLITS: usize = 8;
    const MIN_K_STEPS: usize = 4;

    if m == 0 || m > MAX_M || out_f == 0 || !in_f.is_multiple_of(32) || !out_f.is_multiple_of(64) {
        return None;
    }
    let nto = out_f / 64;
    let ntm = m.div_ceil(32);
    let base_tgs = nto.checked_mul(ntm)?;
    let ksplit = (TARGET_TGS / base_tgs)
        .min(MAX_SPLITS)
        .min(in_f / 32 / MIN_K_STEPS);
    if ksplit < 2 {
        return None;
    }
    let kchunk = (in_f / 32).div_ceil(ksplit) * 32;
    Some((ksplit, kchunk))
}

#[cfg(test)]
#[path = "policy/policy_tests.rs"]
mod tests;
