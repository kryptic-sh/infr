//! Layer-major prefill: when a session or a prompt runs it, the bytes it holds and how it
//! segments a long prompt.

use super::*;

/// What a forced layer-major prefill (`paging.layer_major = true`) holds on top of the
/// activation reserve: [`layer_major_act_bytes`] when the user forced it, else nothing. Unset
/// means "layer-major iff streaming", and the budgets that add this price a session that does not
/// stream. Every place that prices a session's reserve adds it, so they agree.
pub fn forced_layer_major_bytes(
    cfg: &Config,
    ec: &EngineConfig,
    want_ctx: usize,
    ubatch: usize,
) -> u64 {
    if ec.paging.layer_major == Some(true) {
        layer_major_act_bytes(cfg, want_ctx, ubatch)
    } else {
        0
    }
}

/// What a streamed session's layer-major prefill holds beside the arenas. A streamed session
/// prefills LAYER-MAJOR by default, which holds every chunk's residual stream at once — those
/// bytes come out of the same VRAM the arenas want, and they are allocated later, so the arena has
/// to leave room for them (see [`layer_major_act_bytes`]).
pub fn stream_layer_major_bytes(
    cfg: &Config,
    ec: &EngineConfig,
    want_ctx: usize,
    ubatch: usize,
) -> u64 {
    if ec.paging.layer_major == Some(false) {
        0
    } else {
        layer_major_act_bytes(cfg, want_ctx, ubatch)
    }
}

/// What a session's layer-major prefill holds on top of the activation reserve:
/// [`stream_layer_major_bytes`] when its weights stream (`streamed`), else
/// [`forced_layer_major_bytes`].
pub fn session_layer_major_bytes(
    cfg: &Config,
    ec: &EngineConfig,
    want_ctx: usize,
    ubatch: usize,
    streamed: bool,
) -> u64 {
    if streamed {
        stream_layer_major_bytes(cfg, ec, want_ctx, ubatch)
    } else {
        forced_layer_major_bytes(cfg, ec, want_ctx, ubatch)
    }
}

/// Activation bytes LAYER-MAJOR prefill holds ON TOP of [`dense_act_reserve_with_kv`]: the residual
/// stream for the WHOLE prompt at once — one `[ubatch, n_embd]` f32 buffer per chunk, all live
/// across the layer boundary — where chunk-major keeps only the chunk it is running.
///
/// Priced at the full context because that is the longest prompt the session can be handed, and
/// these buffers are allocated mid-prefill out of whatever the arenas left: an under-reserve
/// surfaces as a VRAM-guard refusal on a long prompt, not as a smaller cache. A short prompt
/// really does allocate less, so on a session that never fills its window this is held back and
/// unused — the price of sizing an arena before the prompts arrive.
///
/// Zero when the session prefills chunk-major ([`layer_major_prefill`]).
pub fn layer_major_act_bytes(cfg: &Config, want_ctx: usize, ubatch: usize) -> u64 {
    let ctx = want_ctx.max(1);
    let ub = ubatch.clamp(1, ctx);
    ctx.div_ceil(ub) as u64 * ub as u64 * cfg.n_embd as u64 * 4
}

/// May this session prefill LAYER-MAJOR — every chunk through layer L before any chunk reaches
/// L+1 — instead of running the whole model per chunk? Whether a given prompt then does is
/// [`layer_major_this_prompt`].
///
/// The two orders compute the same thing; they differ in what they re-read. Chunk-major sweeps the
/// entire weight set once PER CHUNK, which is free when the weights are resident and is the whole
/// prefill cost when they stream: measured on Qwen3-14B Q8_0 at ctx 4096, the 1024-row default read
/// 25.26 GB against a single sweep's 6.32 GB, and prefilled 3.08x slower for it. Layer-major reads
/// one sweep regardless of chunk count, at the cost of holding every chunk's residual stream at
/// once ([`layer_major_act_bytes`]) — a trade that only pays when there is I/O to save, hence the
/// default of "on exactly when the weights stream" (and, per prompt, only when it can save a read).
///
/// `paging.layer_major` overrides in both directions (A/B, and the only way to put a RESIDENT model
/// on this path). Either way it needs a backend that carries a bound `Input` from one execute to
/// the next, which is what threads the residual stream between two layers' dispatches, and an
/// architecture whose layer stack can be entered past layer 0 at all (`spannable`).
pub fn layer_major_prefill(
    ec: &EngineConfig,
    caps: &infr_core::backend::Capabilities,
    streaming: bool,
    spannable: bool,
) -> bool {
    let want = ec.paging.layer_major.unwrap_or(streaming);
    if want && !spannable {
        // gemma4-E2B's layer stack reads `per_layer_inp`, which the graph PROLOGUE builds, so a
        // span starting past layer 0 would read an unbound tensor; a gemma4 model with shared KV
        // layers reads an earlier layer's cache that a span starting past layer 0 lacks. This is
        // the gate, and the matching `assert!` in `layer_span` is an internal invariant.
        // (DeepSeek V4's wider residual is carried by the spans themselves:
        // `DecodeHandles::hc_resid`.)
        tracing::warn!(
            "layer-major prefill cannot split this architecture's layer stack (gemma4-E2B \
             builds per-layer inputs in the graph prologue; shared-KV layers read an earlier \
             layer's cache) — prefilling chunk-major"
        );
        return false;
    }
    if want && !caps.graph_input_inplace {
        // Only reachable through the explicit override on a wrapper backend (TP/EP/pipeline) —
        // the auto rule needs a dense pager, which those do not host. Say so rather than silently
        // running the other order.
        tracing::warn!(
            backend = caps.name,
            "layer-major prefill needs a backend that carries a bound graph Input across \
             executes; this one does not — prefilling chunk-major"
        );
        return false;
    }
    want
}

/// Does THIS prompt prefill layer-major, given whether the session would
/// ([`layer_major_prefill`])?
///
/// The auto rule runs it only where it can save a read: a prompt of more than one chunk, on a
/// cache that cannot hold every block. One chunk is one sweep in either order, and a cache with a
/// slot per block reads each block once per session whatever the order, so layer-major there only
/// adds a span per layer, each paying its own graph build, compile, scratch and blocking submit.
/// `paging.layer_major = true` still forces it (the A/B arm); `false` never arrives as wanted.
///
/// The activation reserve does not follow this per-prompt answer: it is priced for the session
/// ([`layer_major_act_bytes`]) because the arenas are sized before any prompt arrives, so a prompt
/// that runs chunk-major leaves it unused rather than short.
pub fn layer_major_this_prompt(
    ec: &EngineConfig,
    wanted: bool,
    n_chunks: usize,
    holds_every_block: bool,
) -> bool {
    wanted && (ec.paging.layer_major == Some(true) || (n_chunks > 1 && !holds_every_block))
}

/// Whether a prompt whose first prefill chunk is `first_chunk_rows` tall prefills layer-major
/// when `cfg`'s weights stream through the CPU's host arena (`Backend::host_streams`);
/// [`layer_major_this_prompt`] still asks for more than one chunk. `paging.layer_major`
/// overrides it either way.
///
/// **DeepSeek V4 only, deliberately.** It is the family this was built and measured for, and no
/// other family has been checked bit for bit against its chunk-major prefill on the CPU.
///
/// **A sole request only** (`shared` is a request that takes turns with others,
/// `RequestCtx::shares_gpu`, as `infr serve --parallel` makes). Only sole requests were
/// measured; a shared one prefills in shorter chunks (`device.ubatch_parallel`), and the
/// layer-major residency hints (hot-end inserts, the demotion of each finished layer) assume one
/// prefill owns the pool's recency order, where chunk-major's cold-end inserts were chosen to
/// leave other sessions' decode working sets alone.
///
/// **A first chunk of at least [`HOST_LAYER_MAJOR_MIN_ROWS`] only.** The gate reads the FIRST
/// chunk, whose height `dsv4_emit::prefill_chunk_rows` derives from the session's chunk height
/// and the prefill's START position: on a file with a CSA layer it shrinks the chunk as the
/// context grows. So a prompt prefilled from position 0 at the default height qualifies at any
/// length (its later chunks may shrink below the minimum and still run layer-major), while a turn
/// that extends a session from deep in its context may get a first chunk below the minimum and
/// prefill chunk-major (`layer_major_gate_follows_the_first_chunk` pins where). Measured on
/// V4-Flash with a 12 GB arena (`docs/perf/cpu.md` § "DeepSeek V4 prefill on the CPU"): at the
/// default 1024-row chunk a 1443-token prompt prefilled in 206.8 s layer-major, where chunk-major
/// had spent 209.5 s on its first chunk alone; in 32-row chunks a 69-token prompt was SLOWER
/// layer-major (98.96 and 114.89 s against 91.59 s). A small chunk routes to a small part of each
/// bank, so chunk-major re-reads little per chunk, and what it re-reads it had read seconds before,
/// which the OS file cache largely still holds; layer-major's reads are all first reads.
pub fn host_layer_major(cfg: &Config, first_chunk_rows: usize, shared: bool) -> bool {
    cfg.deepseek4 && !shared && first_chunk_rows >= HOST_LAYER_MAJOR_MIN_ROWS
}

/// The shortest first prefill chunk [`host_layer_major`] runs layer-major. The two measured
/// heights are 32 rows (slower) and 1024 (faster); nothing between them was run, and this sits
/// between them so that a sole request keeps the order while V4's long-context shrink
/// (`dsv4_emit::prefill_chunk_rows`) leaves its first chunk at least this tall.
pub const HOST_LAYER_MAJOR_MIN_ROWS: usize = 256;

/// What a layer-major prefill may hold between layers for its whole segment of the prompt: the
/// residual stream (DeepSeek V4's `hc_mult` streams wide) and the chunk's embedded input rows.
/// Taken out of an automatic CPU arena too small for the weights (`layer_major_carry_bytes`);
/// `layer_major_segments_carry_one_gib_at_v4_flash_geometry` pins the rows it gives V4-Flash.
pub const LAYER_MAJOR_CARRY_BYTES: u64 = 1 << 30;

/// The bytes one prompt row costs a layer-major prefill between layers: the f32 residual stream
/// (`hc_mult` streams of `n_embd` on DeepSeek V4, one elsewhere), the embedded input row the first
/// span reads, and its token id and position.
pub fn layer_major_row_bytes(cfg: &Config) -> u64 {
    let streams = if cfg.deepseek4 || cfg.qwen4exp || cfg.is_hy_v4_core() || cfg.glm5_next {
        cfg.hc_mult as u64
    } else {
        1
    };
    (streams + 1) * cfg.n_embd as u64 * 4 + 8
}

/// The most prompt rows one layer-major SEGMENT carries ([`layer_major_segments`]):
/// `paging.layer_major_rows` when set, else, on DeepSeek V4, as many as
/// [`LAYER_MAJOR_CARRY_BYTES`] holds at [`layer_major_row_bytes`]. Every other family carries the
/// whole prompt, as it always has (its residual is priced for the whole context by
/// [`layer_major_act_bytes`]).
pub fn layer_major_segment_rows(ec: &EngineConfig, cfg: &Config) -> usize {
    match ec.paging.layer_major_rows {
        Some(n) => n.max(1),
        None if cfg.deepseek4 => {
            usize::try_from(LAYER_MAJOR_CARRY_BYTES / layer_major_row_bytes(cfg))
                .unwrap_or(usize::MAX)
                .max(1)
        }
        None => usize::MAX,
    }
}

/// Group consecutive prefill `chunks` (`(start, end)` positions) into segments of at most
/// `max_rows` rows, as ranges of chunk indices; a chunk taller than `max_rows` is a segment alone.
/// A layer-major prefill runs each segment through every layer before the next segment starts, so
/// it holds one segment's residual streams at a time and sweeps the weights once per segment.
pub fn layer_major_segments(
    chunks: &[(usize, usize)],
    max_rows: usize,
) -> Vec<std::ops::Range<usize>> {
    let mut out = Vec::new();
    let (mut first, mut rows) = (0, 0usize);
    for (i, &(s, e)) in chunks.iter().enumerate() {
        let r = e - s;
        if i > first && rows + r > max_rows {
            out.push(first..i);
            (first, rows) = (i, 0);
        }
        rows += r;
    }
    if first < chunks.len() {
        out.push(first..chunks.len());
    }
    out
}
