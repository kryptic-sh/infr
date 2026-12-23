//! Placement decisions: the prefill chunk and its pins, layer-major, and the room read.

use super::*;

/// Honest activation/scratch reservation for a DENSE model's placement decision: the transient
/// VRAM a resident session needs BEYOND weights + KV, at the largest shape it will ever run — a
/// full prefill chunk of `rows = min(ubatch, want_ctx)` rows (the runner chunks batched prefill at
/// INFR_UBATCH, default 1024; decode's single row is dwarfed by this).
///
/// Every term but one is per ROW of the prefill chunk (the exception is the decode logits row, a
/// fixed term below), and the whole estimate is now checked against the backend's own high-water
/// mark of live activation bytes at the end of every generation (see `Backend::activation_peak`
/// and the runner's `activation reserve too low` warning), so the numbers below are a fit to
/// measurements rather than an argument:
/// - Internal graph tensors (`alloc_scratch`): fused gate_up out `[rows, 2*n_ff]` f32 + activated
///   intermediate `[rows, n_ff]` f32 + fused qkv staging + ~a dozen `[rows, n_embd]`-class f32/f16
///   temps. Modeled as `12*n_ff + 96*n_embd` per row (the n_embd umbrella also absorbs the
///   lin_a16/mmq activation-quant pools, which are n_embd/n_ff-wide f16/i8).
/// - `nonfa_pv`/`flash_po`: `8*rows*n_head*head_dim*4` per DISTINCT head shape — gemma4 alternates
///   SWA(256)/full(512) head dims, so BOTH pools live at once →
///   `32*n_head*(head_dim + head_dim_swa-if-distinct)` per row.
/// - `nonfa_s` (score tiles, non-flash tier only — any model with SWA layers or head_dim != 128):
///   `n_head*rows*kv_pad*4` (f32 scores, overwritten by the f16 probabilities), kv_pad = kv_len
///   rounded up to 256, i.e. `4*n_head*ctx_pad` per row at the final context. ONE live tile, not
///   two: the pool key includes the byte size, so a deep prefill does allocate a fresh (larger)
///   tile per chunk, but each chunk's `execute` drops its pool before the next one builds — and
///   every layer of a chunk shares one kv_len, so one size is live at a time. A tile past one
///   descriptor binding is not allocated at 4 bytes a score (the adapter takes split-K, or the
///   2-byte tile, which is no larger), so the term stops at [`NONFA_TILE_BIND_CAP`] a chunk.
///   Uniform-hd-128 no-SWA models (llama/qwen3) ride the single-pass flash tier: no score
///   tiles, only the (negligible) flash_pm/pl partials — term skipped.
///
/// Times [`ACT_RESERVE_PAD`]. What is deliberately NOT here any more: a fixed 256 MiB that stood
/// in for the pool's block granularity, retained upload staging and weight-buffer padding.
/// Those are not activations at all — they are exactly what the runner's post-load re-clamp
/// ([`reclamp_ctx_to_live_room`]) prices by ASKING the device, so carrying an estimate of them
/// here as well is double-counting, and the estimate was 3.5x wrong at a 128-row chunk.
///
/// The session's decode logits row ([`logits_row_bytes`]) is added after the pad: a device
/// allocation the session holds for its whole life, priced by its size rather than left to
/// [`ACT_RESERVE_PAD`], which covers the gap between the per-row terms and the measured peaks.
///
/// Always taken at an EXPLICIT chunk height: every caller (the try-resident sweep, the streaming
/// budget, the context-fit math) walks [`ubatch_candidates`] rather than assuming the default
/// 1024-row chunk — assuming it is what let the KV-format decision and the placement decision
/// disagree.
pub(crate) fn dense_act_reserve_at(cfg: &Config, want_ctx: usize, ubatch: usize) -> u64 {
    // Prefill GEMM outputs pad rows to 64 (see the Vulkan adapter's `alloc_scratch`).
    let rows = ubatch.min(want_ctx).max(1).next_multiple_of(64) as u64;
    // Attention pv accumulators: one pool per distinct (n_head, head_dim) shape.
    let hd_shapes = if cfg.swa_window > 0 && cfg.head_dim_swa != cfg.head_dim {
        cfg.head_dim + cfg.head_dim_swa
    } else {
        cfg.head_dim
    };
    let attn_pv = 32 * cfg.n_head * hd_shapes;
    // Non-flash score tiles (see the doc above): skipped for uniform-hd-128 no-SWA models.
    // When ONLY the SWA layers miss the flash tier (hd == 128, e.g. gemma3-12b: full layers are
    // Causal+hd128 = flash), the widest score tile is the SWA ring's `window + chunk` rows, not
    // the full context.
    let attn_s = if cfg.swa_window == 0 && cfg.max_head_dim() == 128 {
        0
    } else {
        let kv_span = if cfg.max_head_dim() == 128 {
            want_ctx.min(cfg.swa_window + ubatch)
        } else {
            want_ctx
        };
        (4 * cfg.n_head * kv_span.next_multiple_of(256)).min((NONFA_TILE_BIND_CAP / rows) as usize)
    };
    // MoE expert scratch (`moe_*` / `moe_pgb_*` in the Vulkan adapter). Its pools are sized by
    // (row, expert) PAIRS, not rows — the batched path buckets every row's `n_used` picks and runs
    // them through the expert FFN together — so the per-row cost carries an `n_used` multiplier.
    // Per pair: the gate+up output `2*n_ff_exp` f32, the activated intermediate `n_ff_exp` f32,
    // the down-projection's f32 result `n_embd`, and the int8 activation-quant pools (one byte per
    // element plus two f16 scales per 32-element block, on both the `n_embd` and `n_ff_exp` sides).
    let moe = cfg.moe.as_ref().map_or(0, |m| {
        let per_pair = 3 * m.n_ff_exp * 4 + cfg.n_embd * 4 + m.n_ff_exp + cfg.n_embd;
        m.n_used * per_pair
    });
    // qwen35's gated-DeltaNet mixer scratch, which the `n_embd` umbrella above does not cover: its
    // buffers are keyed on the SSM dims, not on n_embd, and a hybrid model held 1.53x the umbrella
    // (Qwen3.5-9B, `activation reserve too low` at a 1024-row chunk). Named one for one after the
    // `dn_*` internals the runner's graph declares, all f32 and all `batch`-wide, so the two lists
    // can be read side by side: qkv + conv out (conv channels each), z (d_inner), q + k (key dim
    // each), v + out (value dim each), beta + alpha (one per v-head).
    // Plus its attention out-gate pair (`qg` + `gate_a`), which every arch declares but only this
    // one makes big: qwen35 interleaves q and gate in one projection, so `qg` is DOUBLE the q
    // width and the umbrella's n_embd term no longer covers the three of them.
    let deltanet = if cfg.qwen35 {
        4 * (2 * cfg.q35_conv_channels()
            + cfg.ssm_d_inner
            + 2 * cfg.q35_num_k_heads() * cfg.q35_head_k_dim()
            + 2 * cfg.q35_num_v_heads() * cfg.q35_head_v_dim()
            + 2 * cfg.q35_num_v_heads())
            + 12 * cfg.n_head * cfg.max_head_dim()
    } else {
        0
    };
    // LFM's scratch (the runner's `lfm_scratch`): the B | C | X
    // in-projection (three n_embd), the conv output (n_embd) and the per-head gate logits.
    let shortconv = if cfg.lfm3 {
        4 * (4 * cfg.n_embd + cfg.n_head)
    } else {
        0
    };
    let per_row =
        (12 * cfg.n_ff + 96 * cfg.n_embd + attn_pv + attn_s + moe + deltanet + shortconv) as u64;
    (rows * per_row * ACT_RESERVE_PAD.0 / ACT_RESERVE_PAD.1).saturating_add(logits_row_bytes(cfg))
}

/// The device bytes of one session's decode logits row: the device-local buffer
/// [`logits::HostLogits::session_row`] gives the LM head, none when the session's pins say the
/// row is written to the host buffer directly (`logits.decode_row = direct`). Priced otherwise
/// even where the buffer is mapped device-local memory (the Intel Xe1 iGPU) and the head writes
/// it directly anyway, which only a live buffer can say; so a one-shot scope
/// ([`enter_backend_scope`], default pins, a multi-device wrapper) prices a row it places direct.
pub(crate) fn logits_row_bytes(cfg: &Config) -> u64 {
    if with_placement_pins(|p| p.logits_direct) {
        0
    } else {
        cfg.vocab as u64 * std::mem::size_of::<f32>() as u64
    }
}

/// The decode logits rows of `n_slots` sessions on one backend beyond the first, whose row
/// [`dense_act_reserve_at`] already prices: each slot holds a row of its own, while the activation
/// reserve is taken once per backend.
pub(crate) fn extra_slot_logits_rows(cfg: &Config, n_slots: usize) -> u64 {
    (n_slots.max(1) as u64 - 1).saturating_mul(logits_row_bytes(cfg))
}

/// What a forced layer-major prefill (`paging.layer_major = true`) holds on top of the
/// activation reserve: [`layer_major_act_bytes`] when the user forced it, else nothing. Unset
/// means "layer-major iff streaming", and the budgets that add this price a session that does not
/// stream. Every place that prices a session's reserve adds it, so they agree.
pub(crate) fn forced_layer_major_bytes(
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

/// Activation bytes LAYER-MAJOR prefill holds ON TOP of [`dense_act_reserve_at`]: the residual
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
pub(crate) fn layer_major_act_bytes(cfg: &Config, want_ctx: usize, ubatch: usize) -> u64 {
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
/// one sweep regardless of chunk count, at the cost of holding every chunk's residual stream at once
/// ([`layer_major_act_bytes`]) — a trade that only pays when there is I/O to save, hence the default
/// of "on exactly when the weights stream" (and, per prompt, only when it can save a read).
///
/// `paging.layer_major` overrides in both directions (A/B, and the only way to put a RESIDENT model
/// on this path). Either way it needs a backend that carries a bound `Input` from one execute to the
/// next, which is what threads the residual stream between two layers' dispatches, and an
/// architecture whose layer stack can be entered past layer 0 at all (`spannable`).
pub(crate) fn layer_major_prefill(
    ec: &EngineConfig,
    caps: &infr_core::backend::Capabilities,
    streaming: bool,
    spannable: bool,
) -> bool {
    let want = ec.paging.layer_major.unwrap_or(streaming);
    if want && !spannable {
        // gemma4-E2B: its layer stack reads `per_layer_inp`, which the graph PROLOGUE builds, so a
        // span starting past layer 0 would read an unbound tensor. This is the gate — the matching
        // `assert!` in `build` is an internal invariant, and a streamed E2B model reached it as a
        // PANIC on an ordinary `bench`/`run` until this arm existed. (DeepSeek V4's wider residual
        // is carried by the spans themselves: `DecodeHandles::hc_resid`.)
        tracing::warn!(
            "layer-major prefill cannot split this architecture's layer stack (gemma4-E2B's \
             per-layer inputs are built by the graph prologue) — prefilling chunk-major"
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
pub(crate) fn layer_major_this_prompt(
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
/// prefill chunk-major (`layer_major_gate_follows_the_first_chunk` pins where). Measured on V4-Flash with a 12 GB
/// arena (`docs/perf/cpu.md` § "DeepSeek V4 prefill on the CPU"): at the default 1024-row chunk a
/// 1443-token prompt prefilled in 206.8 s layer-major, where chunk-major had spent 209.5 s on its
/// first chunk alone; in 32-row chunks a 69-token prompt was SLOWER layer-major (98.96 and 114.89
/// s against 91.59 s). A small chunk routes to a small part of each bank, so chunk-major re-reads
/// little per chunk, and what it re-reads it had read seconds before, which the OS file cache
/// largely still holds; layer-major's reads are all first reads.
pub(crate) fn host_layer_major(cfg: &Config, first_chunk_rows: usize, shared: bool) -> bool {
    cfg.deepseek4 && !shared && first_chunk_rows >= HOST_LAYER_MAJOR_MIN_ROWS
}

/// The shortest first prefill chunk [`host_layer_major`] runs layer-major. The two measured
/// heights are 32 rows (slower) and 1024 (faster); nothing between them was run, and this sits
/// between them so that a sole request keeps the order while V4's long-context shrink
/// (`dsv4_emit::prefill_chunk_rows`) leaves its first chunk at least this tall.
pub(crate) const HOST_LAYER_MAJOR_MIN_ROWS: usize = 256;

/// What a layer-major prefill may hold between layers for its whole segment of the prompt: the
/// residual stream (DeepSeek V4's `hc_mult` streams wide) and the chunk's embedded input rows.
/// Taken out of an automatic CPU arena too small for the weights (`layer_major_carry_bytes`);
/// `layer_major_segments_carry_one_gib_at_v4_flash_geometry` pins the rows it gives V4-Flash.
pub(crate) const LAYER_MAJOR_CARRY_BYTES: u64 = 1 << 30;

/// The bytes one prompt row costs a layer-major prefill between layers: the f32 residual stream
/// (`hc_mult` streams of `n_embd` on DeepSeek V4, one elsewhere), the embedded input row the first
/// span reads, and its token id and position.
pub(crate) fn layer_major_row_bytes(cfg: &Config) -> u64 {
    let streams = if cfg.deepseek4 { cfg.hc_mult as u64 } else { 1 };
    (streams + 1) * cfg.n_embd as u64 * 4 + 8
}

/// The most prompt rows one layer-major SEGMENT carries ([`layer_major_segments`]):
/// `paging.layer_major_rows` when set, else, on DeepSeek V4, as many as
/// [`LAYER_MAJOR_CARRY_BYTES`] holds at [`layer_major_row_bytes`]. Every other family carries the
/// whole prompt, as it always has (its residual is priced for the whole context by
/// [`layer_major_act_bytes`]).
pub(crate) fn layer_major_segment_rows(ec: &EngineConfig, cfg: &Config) -> usize {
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
pub(crate) fn layer_major_segments(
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

/// The most one chunk's non-flash score tile allocates: Vulkan's `maxStorageBufferRange` is a
/// `u32`, so no device binds more, and the adapter takes another route (split-K, or the 2-byte
/// tile) where the 4-byte tile would pass it. A device with a smaller range only makes the
/// reserve an over-estimate.
pub(crate) const NONFA_TILE_BIND_CAP: u64 = u32::MAX as u64;

/// Safety pad on [`dense_act_reserve_at`]'s per-row terms, as `(numerator, denominator)`.
///
/// **What it covers.** The terms above name the pools a forward allocates, but WHICH pools it
/// allocates is a tier decision the Vulkan adapter takes per layer, per op, on row count / head
/// dim / mask / KV dtype / coopmat capability — and the per-arch algebra is fit to the graphs that
/// have been measured, not to the ones that have not. This pad is that distance.
///
/// **Sized by measurement, against the backend's own high-water mark** (`Backend::activation_peak`
/// — every row below is reproducible with `RUST_LOG=infr_llama=debug` on the run named, and the
/// runner warns when a peak lands above the reserve). Unpadded model against measured peak, all on
/// a 24 GiB 7900 XTX:
///
/// | model                | chunk | ctx     | modeled MiB | measured MiB | measured / modeled |
/// | -------------------- | ----- | ------- | ----------- | ------------ | ------------------ |
/// | Qwen3.5-4B-MTP Q4_K_M| 1024  |   2 064 |         724 |        1 027 |              1.42x |
/// | Qwen3.5-9B Q4_K_M    | 1024  |   2 064 |         904 |        1 112 |              1.23x |
/// | Llama-3.2-1B Q4_K_M  | 1024  |   2 064 |         406 |          429 |              1.06x |
/// | Qwen3-30B-A3B Q4_K_M | 1024  |     528 |         309 |          291 |              0.94x |
/// | gemma-3-12b Q4_K_M   | 1024  | 131 072 |       3 811 |        4 735 |              1.24x |
/// | gemma-4-31B UD-Q5_K_XL| 128  |  15 440 |         261 |          334 |              1.28x |
///
/// 1.5 is the first rung above the worst of them (the MTP 4B at 1.42x). The hybrid archs are what
/// set it: their DeltaNet mixer and double-width q projection are named terms now, and the residue
/// is still the largest — which is the argument for deriving these bytes from the graph the runner
/// already builds rather than re-deriving them here (backlog B8).
pub(super) const ACT_RESERVE_PAD: (u64, u64) = (3, 2);

/// Batched-prefill micro-batch: rows per prefill chunk (`device.ubatch` / `INFR_UBATCH`, else what
/// placement pinned, else the default for the backend class the current [`PlacementPins`] were
/// made for — [`default_ubatch_rows`], smaller on an INTEGRATED GPU). ONE reader funnel — the
/// prefill loop, the activation reserve, and the SWA ring sizing below all derive from this,
/// because the ring's correctness bound is "window + one whole prefill chunk".
///
/// **`ubatch_specified` IS needed.**
/// `INFR_UBATCH` is a two-consumer knob — the VALUE here, and the PRESENCE the placement
/// sweeps read ([`user_pinned_ubatch`]) — and the two DISAGREE about an unusable value, exactly as
/// the KV dtypes do. The old value site was
/// `.parse().ok().filter(|&v| v > 0).unwrap_or_else(pin/default)` and the old presence site was a
/// bare `is_err()` on the raw variable, so `INFR_UBATCH=0` (and `=abc`) yielded NO height
/// while still disabling the sweep. That is not a corner case: `infr … -u 0` is the DOCUMENTED
/// "stay adaptive" spelling and the CLI publishes it verbatim. Collapsing both readers onto
/// `device.ubatch.is_some()` would silently re-enable the residency sweep for it, so `DeviceCfg`
/// carries the presence flag separately and every input — valid value, `0`, garbage, unset — keeps
/// today's behaviour bit-for-bit (R1).
///
/// Whatever the height, the scope's model cap ([`moe_small_m_chunk_cap`], pinned by
/// [`enter_model_scope`] / [`PlacementPins::for_model`]) bounds it — an explicit `INFR_UBATCH`
/// included, since the cap keeps a chunk inside the range the small-m expert path was measured at
/// rather than tuning throughput.
pub(crate) fn ubatch_rows(ec: &EngineConfig) -> usize {
    use std::sync::atomic::Ordering::Relaxed;
    with_placement_pins(|p| {
        let rows =
            ec.device
                .ubatch
                .filter(|&v| v > 0)
                .unwrap_or_else(|| match p.ubatch.load(Relaxed) {
                    0 => p.default_ubatch, // nothing pinned
                    rows => rows,
                });
        match p.moe_chunk_cap.load(Relaxed) {
            0 => rows, // no cap
            cap => rows.min(cap),
        }
    })
}

/// Whether a run on `be` puts its MoE expert GEMMs on the packed int8 dot: the device has it
/// (`caps.i8_dot`) and the backend's `moe.int8_experts` tuning switch is on (`None` from a backend
/// without a tuning layer, read as the parameter's default, on). The batched and paged expert
/// GEMMs are dp4a only, so this is the one fact [`moe_small_m_chunk_cap`] needs.
pub(crate) fn moe_experts_run_int8(be: &dyn Backend) -> bool {
    be.capabilities().i8_dot && be.moe_experts_int8().unwrap_or(true)
}

/// The prefill chunk cap a model needs on a Vulkan backend whose `moe.int8_experts` fact is
/// `moe_experts_int8` ([`moe_experts_run_int8`]), or `None`: an MoE model runs every `Op::MoeFfn`
/// through the small-m expert path, at any chunk height, when its expert widths fail
/// [`infr_core::tensor::moe_expert_gemm_widths_ok`] or when the backend runs no batched/paged int8
/// expert GEMM (`moe_experts_int8` false: `caps.i8_dot` off, or the `moe.int8_experts` tuning
/// switch turned off), so its chunks are held to
/// [`infr_core::tensor::MOE_SMALL_M_CHUNK_CAP`], the rows that path was measured at. Gate/up are
/// one GEMM of twice `n_ff_exp` when fused ([`Config::dual_moe`], as the runner emits them).
pub(crate) fn moe_small_m_chunk_cap(cfg: &Config, moe_experts_int8: bool) -> Option<usize> {
    let mc = cfg.moe.as_ref()?;
    let gate_up_width = if cfg.dual_moe() {
        2 * mc.n_ff_exp
    } else {
        mc.n_ff_exp
    };
    (!moe_experts_int8 || !infr_core::tensor::moe_expert_gemm_widths_ok(gate_up_width, cfg.n_embd))
        .then_some(infr_core::tensor::MOE_SMALL_M_CHUNK_CAP)
}

/// Pin [`moe_small_m_chunk_cap`] of `cfg` on a backend `be` on the current scope's pins: for a
/// Vulkan run of `cfg` whose scope was made without it. A scope serves one model; the cap only ever
/// lowers. Outside any scope it does nothing: the process-wide [`FALLBACK_PINS`] serve the CPU and
/// Metal, which this cap is not for, and every Vulkan entry point runs in a scope of its own.
pub(crate) fn pin_model_chunk_cap(cfg: &Config, be: &dyn Backend) {
    CURRENT_PINS.with(|c| {
        if let Some(p) = c.borrow().as_ref() {
            pin_moe_chunk_cap(p, cfg, moe_experts_run_int8(be));
        }
    });
}

/// Pin on `pins` the [`moe_small_m_chunk_cap`] of `cfg` on a backend whose `moe.int8_experts` fact
/// is `moe_experts_int8` (a no-op for a model that needs none).
fn pin_moe_chunk_cap(pins: &PlacementPins, cfg: &Config, moe_experts_int8: bool) {
    if let Some(cap) = moe_small_m_chunk_cap(cfg, moe_experts_int8) {
        lower_moe_chunk_cap(pins, cap);
    }
}

/// Cap `pins`' prefill chunk at `cap` rows. The cap only ever lowers: pins that already hold one
/// keep the smaller.
fn lower_moe_chunk_cap(pins: &PlacementPins, cap: usize) {
    use std::sync::atomic::Ordering::Relaxed;
    // The closure always returns `Some`, so the update cannot fail.
    let _ = pins.moe_chunk_cap.try_update(Relaxed, Relaxed, |cur| {
        Some(if cur == 0 { cap } else { cur.min(cap) })
    });
}

/// Did the user PIN a prefill chunk height? The PRESENCE half of `INFR_UBATCH` — the dense
/// placement sweeps skip themselves when it is true, because the user's height is authoritative.
/// True even for a value this reader cannot use (`0`, garbage): see [`ubatch_rows`].
pub(crate) fn user_pinned_ubatch(ec: &EngineConfig) -> bool {
    ec.device.ubatch_specified
}

/// The SHRINK ladder the dense placement sweeps walk when the default prefill chunk's activation
/// reserve is what tips a model out of residency: 512 → 256 → 128 rows. A shorter chunk shrinks
/// both the activation reserve (whole-chunk scratch scales with rows) and the SWA ring rows
/// (`window + chunk`), and resident-at-512 decodes ~10x faster than streaming at the PCIe ceiling
/// — so trading prefill chunk height for residency is strictly the right call.
///
/// 128 is the floor: below it the per-dispatch launch overhead dominates prefill entirely.
pub(crate) const DENSE_UBATCH_LADDER: [usize; 3] = [512, 256, 128];

/// Every prefill chunk height a dense placement decision is allowed to settle on, TALLEST FIRST:
/// the current/default height ([`ubatch_rows`]) followed by the [`DENSE_UBATCH_LADDER`] rungs
/// BELOW it. A user-pinned `INFR_UBATCH` is authoritative — the sweeps skip themselves — so the
/// list is then just that one height.
///
/// **One ladder, two readers.** `vulkan_moe_binder`'s residency / streaming sweeps walk
/// this to pick a height, and `SeamModel::kv_fit_ctx` walks the SAME list to decide how much
/// context fits: a context is accepted when it fits at ANY height placement could settle on.
/// Before this was shared, the fit math priced the DEFAULT 1024-row chunk's reserve while
/// placement went on to pick 512 — the KV format was chosen against an assumption the very next
/// step abandoned (gemma-3-12b: an unnecessary q8 cache at ctx 131072, while f16 at a 512-row
/// chunk fits with room to spare). `dense_ubatch_ladder_is_the_only_one` guards the drift.
///
/// Filtering to heights `< ubatch_rows(ec)` matters on an INTEGRATED GPU, whose default chunk is
/// already below 512 ([`default_ubatch_rows`]): an unfiltered ladder would let a "shrink" sweep
/// RAISE the chunk past the watchdog-safe default and trip `VK_ERROR_DEVICE_LOST`.
pub(crate) fn ubatch_candidates(ec: &EngineConfig) -> Vec<usize> {
    let now = ubatch_rows(ec);
    let mut cands = vec![now];
    if !user_pinned_ubatch(ec) {
        cands.extend(DENSE_UBATCH_LADDER.into_iter().filter(|&c| c < now));
    }
    cands
}

/// The prefill chunk a backend of `caps`'s class takes when neither `device.ubatch` /
/// `INFR_UBATCH` nor the placement sweep pinned one: `caps.default_ubatch` when the backend
/// supplies a tuned default (e.g. Vulkan's `submit.ubatch_rows`), else 1024 rows — EXCEPT on an
/// integrated GPU, where a chunk that big is a single multi-second command buffer and trips the
/// ~10 s GPU watchdog (`ring gfx_0.0.0 timeout` -> `VK_ERROR_DEVICE_LOST`). See
/// [`infr_core::integrated_ubatch_rows`] for the measurements behind the smaller fallback.
///
/// A DISCRETE device, and the CPU and Metal backends (neither reports `integrated` or
/// `default_ubatch`), take the 1024 branch, so no tuned dGPU shape moves.
/// [`PlacementPins::for_caps`] reads it once per session.
pub(super) fn default_ubatch_rows(caps: &infr_core::backend::Capabilities) -> usize {
    if let Some(rows) = caps.default_ubatch.filter(|&r| r > 0) {
        return rows;
    }
    if caps.integrated {
        infr_core::integrated_ubatch_rows(caps.compute_units)
    } else {
        1024
    }
}

/// Enter a placement scope whose default prefill chunk is the one for `be`, the backend this
/// one-shot actually runs on. The multi-device wrappers need it: a world that mixes a discrete
/// card with an integrated GPU must size every chunk for the integrated one (each wrapper reports
/// its ranks' most conservative class). An explicit `device.ubatch` still wins (see
/// [`ubatch_rows`]); a chunk the enclosing scope already pinned carries over, the
/// chunk lowered to the backend's default when that is smaller. The model `cfg`'s chunk cap
/// ([`moe_small_m_chunk_cap`]) applies, as does one the enclosing scope held.
pub(super) fn backend_chunk_scope(be: &dyn Backend, cfg: &Config) -> PlacementScope {
    use std::sync::atomic::Ordering::Relaxed;
    let pins = PlacementPins::for_model(&be.capabilities(), cfg, moe_experts_run_int8(be));
    let rows = pins.default_ubatch;
    with_placement_pins(|cur| {
        let pinned = cur.ubatch.load(Relaxed);
        pins.ubatch
            .store(if pinned == 0 { rows } else { pinned.min(rows) }, Relaxed);
        let cap = cur.moe_chunk_cap.load(Relaxed);
        if cap != 0 {
            lower_moe_chunk_cap(&pins, cap);
        }
    });
    PlacementScope::enter(std::sync::Arc::new(pins))
}

/// Prefill chunk (rows) for a sequence SHARING the GPU with other in-flight sequences
/// (`infr serve --parallel N`, i.e. the runner's `req` carries a `StepGate`).
///
/// A prefill chunk is unpreemptible GPU: the whole chunk holds the baton, so it is exactly how long
/// a newly-admitted request's prefill stalls every in-flight decode. The solo default (1024 rows,
/// [`ubatch_rows`]) is ~100ms+ on a 14B — a visible hitch across 3 other streams. 256 rows bounds
/// that to ~25-30ms (about the cost of ~4 decode steps) at a small prefill-throughput cost, which
/// is the right trade when N clients are streaming. Never applies to a sole request: `infr run`,
/// `bench`, the goldens, and a `-np 1` server all keep the full [`ubatch_rows`] chunk, so prefill
/// throughput there is UNCHANGED. INFR_UBATCH_PARALLEL overrides; it only ever SHRINKS the chunk
/// (the runner takes the `min` with [`ubatch_rows`]).
pub(crate) fn ubatch_rows_parallel(ec: &EngineConfig) -> usize {
    ec.device.ubatch_parallel
}

/// The placement decision the VRAM ladder pins for a session and then keeps STABLE for its whole
/// lifetime (set before the first KV allocation, never changed after — warm calls and rebuilt
/// graphs must agree with the buffers they were sized with): `ubatch`, the pinned prefill chunk
/// (rows) when the dense try-resident sweep found a smaller chunk is what makes a big model fully
/// resident (residency at a 512-row chunk decodes ~10x faster than streaming at the PCIe ceiling —
/// see `vulkan_moe_binder`'s dense tier). Read by [`ubatch_rows`] when INFR_UBATCH is unset, so the
/// prefill loop, the activation reserve, and the SWA ring sizing all agree on the same height. The
/// KV precision is not pinned: it is never lowered on its own, only by `INFR_KV_TYPE_K/V`.
///
/// Beside it, the session's DEFAULT prefill chunk (`default_ubatch`): what
/// [`ubatch_rows`] answers when nothing above pinned one, fixed when the pins are made
/// ([`PlacementPins::for_caps`]) from the class of the backend the session runs on. It used to be
/// a process-global published by the first Vulkan device the process opened, so a second backend
/// of another class (a CPU run beside an iGPU, a test binary that opened the iGPU first) took the
/// first one's chunk.
///
/// These were process-global `OnceLock`s, which LEAKED across models in a multi-model process
/// (`infr multi` hosts N models, each its own `DenseVulkanSession`, and the server runs their
/// generations CONCURRENTLY): a second model's `.set()` was a silent no-op, so it inherited model
/// A's pinned chunk height — which may not fit B's VRAM. They now live PER SESSION
/// (owned by `DenseVulkanSession`, entered via [`PlacementScope`] around each placement + generate),
/// so each model's ladder decision is isolated.
/// The chunk height has ONE exception to "set once, then stable": the runner's post-load
/// re-clamp ([`reclamp_ctx_to_live_room`]) may LOWER it, because the sweep that pinned it decided
/// against an estimate of the weight bytes and the re-clamp knows the real ones. It still runs
/// before the first KV allocation, so everything that reads the height — the prefill loop, the
/// activation reserve, the SWA ring sizing — still sees one value for the session's whole life.
/// `0` = unpinned (see [`repin_ubatch`]).
///
/// No `Default` outside tests: every set of pins names the backend it is for, so a Vulkan entry
/// point cannot silently take the discrete chunk on an integrated GPU.
pub(crate) struct PlacementPins {
    pub(super) ubatch: std::sync::atomic::AtomicUsize,
    /// The model's prefill chunk cap ([`moe_small_m_chunk_cap`]), `0` for none: [`ubatch_rows`]
    /// answers at most this, whoever set the height, so the prefill loop, the activation reserve,
    /// the SWA ring and every fit estimate see the capped chunk. Set when the scope is made for a
    /// model ([`PlacementPins::for_model`], [`enter_model_scope`]) and only ever lowered.
    pub(super) moe_chunk_cap: std::sync::atomic::AtomicUsize,
    /// The prefill chunk when nothing pinned one ([`default_ubatch_rows`] of the backend these
    /// pins were made for). Never changes after construction.
    pub(super) default_ubatch: usize,
    /// Set by `SeamModel::clamp_default_ctx` when the resident default-context fit refused and
    /// `streamed_preload_fit` admitted a streamed dense window instead. Placement then takes the
    /// dense streaming tier rather than letting `dense_resident_fits` (which deliberately omits
    /// the post-KV reserve to keep resident-admitted sessions from flapping on small room
    /// jitter) override the streamed fit back to resident.
    pub(super) dense_stream_fit: std::sync::OnceLock<()>,
    /// Has this session already reported an activation peak above what it reserved (the runner's
    /// `activation reserve too low` warning)? The condition persists for the session's whole life —
    /// the peak is a high-water mark and the reserve is fixed — so without a latch a server would
    /// repeat the same line on every request for as long as it runs.
    pub(super) act_over_reserve_reported: std::sync::atomic::AtomicBool,
    /// Host memory the session's weight-streaming host tier was sized to take (its arenas'
    /// bytes, `0` with none), set by placement each time it runs for a cold init. The tier's
    /// arenas are zero-filled on first touch, so the live host probe does not see them yet when
    /// the post-load re-clamp prices a spilled cache's system-RAM part against what the host has
    /// free ([`refuse_unhostable_kv`]); this is what it counts for them.
    ///
    /// Counted once there, not twice: a session cold-inits only its first slot (later ones are
    /// forks, `SlotPool::pick` and `ParallelSeam::init_slots`), and a cold init that failed and
    /// is retried runs placement again, which replaces the tier (`init_dense_pager`, dropping the
    /// old arenas) and re-pins this to the new one before any weight is read through it — the
    /// weights a streamed session uploads are resident ones, so nothing touches the tier between
    /// placement and the re-clamp. The fork check after a first generation
    /// ([`refuse_unhostable_forks`]) is different: by then the generation has touched part of the
    /// arenas, which the probe sees and this still counts, so it over-counts the tier there — the
    /// conservative side (traced in code 2026-11-25, not run).
    pub(super) host_tier_bytes: std::sync::atomic::AtomicU64,
    /// The system-RAM part of the KV cache placement checked beside that tier against its own
    /// reading of host memory (`0` when placement priced no spill), set with it. The re-clamp
    /// does not check that part again on its later reading
    /// ([`refuse_unpriced_kv`](super::kv_spill::refuse_unpriced_kv)): the tier was sized to leave
    /// exactly it, so a reading lower by a few MB would refuse a load placement already admitted,
    /// after the weights were uploaded.
    pub(super) kv_spill_priced: std::sync::atomic::AtomicU64,
    /// The session's decode logits row is written to its host buffer directly
    /// (`logits.decode_row = direct`), so it holds no device bytes and the fit prices none
    /// ([`logits_row_bytes`]). `false` where the backend is not a known Vulkan one: priced.
    pub(super) logits_direct: bool,
}

impl PlacementPins {
    /// Fresh pins (nothing pinned) for a session on a backend reporting `caps`: its default prefill
    /// chunk is that backend class's ([`default_ubatch_rows`]).
    pub(crate) fn for_caps(caps: &infr_core::backend::Capabilities) -> Self {
        Self {
            ubatch: Default::default(),
            moe_chunk_cap: Default::default(),
            default_ubatch: default_ubatch_rows(caps),
            dense_stream_fit: Default::default(),
            act_over_reserve_reported: Default::default(),
            host_tier_bytes: Default::default(),
            kv_spill_priced: Default::default(),
            logits_direct: false,
        }
    }

    /// These pins for a session on `vk`, whose `logits.decode_row` says whether its decode logits
    /// row takes device bytes ([`logits_row_bytes`]).
    pub(crate) fn with_decode_logits_of(mut self, vk: &infr_vulkan::VulkanBackend) -> Self {
        self.logits_direct = infr_vulkan::decode_logits_direct(vk);
        self
    }

    /// [`for_caps`](Self::for_caps) for a Vulkan session of the model `cfg` on a backend whose
    /// `moe.int8_experts` fact is `moe_experts_int8` ([`moe_experts_run_int8`]): its prefill chunk
    /// is capped as that model needs ([`moe_small_m_chunk_cap`]).
    pub(crate) fn for_model(
        caps: &infr_core::backend::Capabilities,
        cfg: &Config,
        moe_experts_int8: bool,
    ) -> Self {
        let pins = Self::for_caps(caps);
        pin_moe_chunk_cap(&pins, cfg, moe_experts_int8);
        pins
    }

    /// Whether `SeamModel::clamp_default_ctx` admitted this session via `streamed_preload_fit`.
    pub(crate) fn is_dense_stream_fit(&self) -> bool {
        self.dense_stream_fit.get().is_some()
    }
}

/// Tests' pins: those of a backend reporting default capabilities, which is the class the CPU
/// backend reports (discrete, so the 1024-row chunk). A test that runs a GPU backend makes its
/// pins with [`PlacementPins::for_caps`] or [`enter_backend_scope`] instead; the runner's check
/// ([`debug_assert_pins_for`]) fails one that does not on an integrated GPU.
#[cfg(test)]
impl Default for PlacementPins {
    fn default() -> Self {
        Self::for_caps(&infr_core::backend::Capabilities::default())
    }
}

thread_local! {
    /// The session whose placement pins the current thread's `ubatch_rows` reads and
    /// writes resolve against — set by [`PlacementScope`] for the duration of a placement + runner
    /// call. `None` outside any scope (the one-shot `generate_dense_*`, CPU/Metal, tests), which
    /// falls back to [`FALLBACK_PINS`].
    static CURRENT_PINS: std::cell::RefCell<Option<std::sync::Arc<PlacementPins>>> =
        const { std::cell::RefCell::new(None) };
}

/// Process-wide fallback pins for callers with no active [`PlacementScope`] (the CPU and Metal
/// paths, tests). Made for default capabilities, the class the CPU and Metal backends report, so
/// their default chunk is what it always was. A Vulkan backend does not run on these: each Vulkan
/// entry point enters a scope made for its backend ([`enter_backend_scope`], the sessions' own
/// pins), which the placement and runner checks ([`debug_assert_scope_for`],
/// [`debug_assert_pins_for`]) hold it to.
static FALLBACK_PINS: std::sync::OnceLock<std::sync::Arc<PlacementPins>> =
    std::sync::OnceLock::new();

/// Run `f` against the current thread's session pins (or the process fallback when no session scope
/// is active). The single reader/writer funnel for both placement pins.
fn with_placement_pins<R>(f: impl FnOnce(&PlacementPins) -> R) -> R {
    CURRENT_PINS.with(|c| match c.borrow().as_ref() {
        Some(p) => f(p),
        None => f(FALLBACK_PINS.get_or_init(|| {
            std::sync::Arc::new(PlacementPins::for_caps(
                &infr_core::backend::Capabilities::default(),
            ))
        })),
    })
}

/// Whether this thread is inside a [`PlacementScope`].
fn in_placement_scope() -> bool {
    CURRENT_PINS.with(|c| c.borrow().is_some())
}

/// Debug check that the pins the current thread reads its default prefill chunk from were made for
/// a backend of `be`'s class: the scope's, or the fallback's when `be` is of the CPU's class. A
/// Vulkan entry point that forgot its scope runs an integrated GPU at the discrete chunk, which can
/// trip the GPU watchdog; this turns that into a failure in debug builds. Asks `be` for its
/// capabilities only in debug builds, so a release build pays nothing.
pub(crate) fn debug_assert_pins_for(be: &dyn Backend) {
    if cfg!(debug_assertions) {
        let (have, want) = (
            with_placement_pins(|p| p.default_ubatch),
            default_ubatch_rows(&be.capabilities()),
        );
        assert_eq!(
            have,
            want,
            "the placement pins in force were made for another backend class than `{}`'s: enter \
             a scope made for it (`seam::enter_backend_scope`, or a session's own pins)",
            be.name()
        );
    }
}

/// [`debug_assert_pins_for`], and that a [`PlacementScope`] is active at all: the check for the
/// Vulkan-only paths (placement, a session's generation), which never run on the fallback pins.
pub(crate) fn debug_assert_scope_for(be: &dyn Backend) {
    debug_assert!(
        in_placement_scope(),
        "a `{}` placement or session call ran outside any placement scope",
        be.name()
    );
    debug_assert_pins_for(be);
}

/// The placement scope a one-shot entry point on `be` runs in: the caller's when one is active (a
/// session's, or a test that pinned a chunk), checked to be for `be`'s class, else a fresh one
/// made for `be` ([`PlacementPins::for_caps`]), held for the whole call so every runner step and
/// the placement before it read the same pins.
pub(crate) fn enter_backend_scope(be: &dyn Backend) -> Option<PlacementScope> {
    if in_placement_scope() {
        debug_assert_pins_for(be);
        None
    } else {
        Some(PlacementScope::enter(std::sync::Arc::new(
            PlacementPins::for_caps(&be.capabilities()),
        )))
    }
}

/// [`enter_backend_scope`] for a Vulkan run of the model `cfg`: the scope in force (the caller's,
/// or a fresh one for `be`) gets that model's prefill chunk cap ([`moe_small_m_chunk_cap`]) before
/// anything reads a chunk height. A scope serves one model; the cap only ever lowers it.
pub(crate) fn enter_model_scope(be: &dyn Backend, cfg: &Config) -> Option<PlacementScope> {
    let scope = enter_backend_scope(be);
    pin_model_chunk_cap(cfg, be);
    scope
}

/// RAII guard binding `pins` as the current thread's placement scope. Every seam entry that runs a
/// placement decision or a runner step for a session (`DenseVulkanSession::generate*`, the
/// default-ctx clamp) enters one around its work so the free-function readers
/// ([`ubatch_rows`]) resolve against THAT session's pins. Restores the previous
/// scope on drop (scopes may nest — the clamp runs inside session construction).
pub(crate) struct PlacementScope {
    prev: Option<std::sync::Arc<PlacementPins>>,
}

impl PlacementScope {
    pub(crate) fn enter(pins: std::sync::Arc<PlacementPins>) -> Self {
        let prev = CURRENT_PINS.with(|c| c.borrow_mut().replace(pins));
        Self { prev }
    }
}

impl Drop for PlacementScope {
    fn drop(&mut self) {
        CURRENT_PINS.with(|c| *c.borrow_mut() = self.prev.take());
    }
}

/// Pin the placement prefill chunk (rows) for the current session scope, if nothing pinned one
/// yet — the placement sweeps' spelling, which keeps the first decision (a racing second sweep
/// must not move a height an earlier one already priced buffers against). A sweep that must be
/// able to LOWER a height another decision pinned uses [`repin_ubatch_lower`] instead.
pub(super) fn pin_ubatch(rows: usize) {
    with_placement_pins(|p| {
        let _ = p.ubatch.compare_exchange(
            0,
            rows,
            std::sync::atomic::Ordering::Relaxed,
            std::sync::atomic::Ordering::Relaxed,
        );
    });
}

/// LOWER the pinned prefill chunk, overriding whatever the placement sweeps pinned — the runner's
/// post-load re-clamp only. A shorter chunk shrinks both the activation reserve and the SWA ring,
/// so it buys context; the sweeps chose their height against an ESTIMATE of the weight bytes,
/// and by here the real ones are known. Refuses to RAISE a height (that could outgrow buffers a
/// pre-load decision already sized, and on an integrated GPU it is the watchdog bound).
pub(super) fn repin_ubatch_lower(rows: usize) {
    with_placement_pins(|p| {
        let cur = p.ubatch.load(std::sync::atomic::Ordering::Relaxed);
        if cur == 0 || rows < cur {
            p.ubatch.store(rows, std::sync::atomic::Ordering::Relaxed);
        }
    });
}

/// Claim the one-shot "activation reserve too low" report for the current session scope: `true`
/// exactly once, for the first caller that finds the peak above the reserve.
pub(crate) fn claim_act_over_reserve_report() -> bool {
    with_placement_pins(|p| {
        !p.act_over_reserve_reported
            .swap(true, std::sync::atomic::Ordering::Relaxed)
    })
}

/// Record the host memory the current session's weight-streaming host tier takes and the spilled
/// KV cache placement priced beside it (see [`PlacementPins`]'s `host_tier_bytes` and
/// `kv_spill_priced`).
pub(super) fn pin_host_tier(tier_bytes: u64, kv_spill_priced: u64) {
    with_placement_pins(|p| {
        p.host_tier_bytes
            .store(tier_bytes, std::sync::atomic::Ordering::Relaxed);
        p.kv_spill_priced
            .store(kv_spill_priced, std::sync::atomic::Ordering::Relaxed);
    });
}

/// The system-RAM part of the KV cache placement priced beside the host tier for the current
/// session (`0` before any placement, or with no priced spill).
pub(crate) fn kv_spill_priced() -> u64 {
    with_placement_pins(|p| p.kv_spill_priced.load(std::sync::atomic::Ordering::Relaxed))
}

/// The host memory the current session's weight-streaming host tier takes, as placement recorded
/// it (`0` before any placement, or with no tier).
pub(crate) fn host_tier_bytes() -> u64 {
    with_placement_pins(|p| p.host_tier_bytes.load(std::sync::atomic::Ordering::Relaxed))
}

/// Whether `SeamModel::clamp_default_ctx` admitted this session through `streamed_preload_fit`.
pub(crate) fn dense_stream_fit_pinned() -> bool {
    with_placement_pins(PlacementPins::is_dense_stream_fit)
}

/// Pin the current session scope to the dense streaming tier (called when `clamp_default_ctx`
/// fell through from a refused resident fit to `streamed_preload_fit`). Idempotent (`OnceLock`).
pub(crate) fn pin_dense_stream_fit() {
    with_placement_pins(|p| {
        let _ = p.dense_stream_fit.set(());
    });
}

/// How long the first-load MoE placement re-reads the device's free VRAM before deciding to page or
/// refuse, and the interval between those reads. The reading is `heapBudget - heapUsage`, which
/// counts a process that has just exited until its driver releases the memory; a run started within
/// ~150 ms of one can see a stale figure and page every expert layer for its whole life, or be
/// refused outright on a smaller card (`docs/internals/disk-streaming.md` §3.8). The wait is
/// entered only when the first reading would page or refuse, so a healthy load never pays it.
const VRAM_SETTLE_BOUND: std::time::Duration = std::time::Duration::from_millis(1000);

pub(super) const VRAM_SETTLE_STEP: std::time::Duration = std::time::Duration::from_millis(25);

/// The number of reads [`settle_vram_reading`] may make: the first one plus one per
/// [`VRAM_SETTLE_STEP`] inside [`VRAM_SETTLE_BOUND`]. Derived from the two so they cannot drift.
pub(super) fn vram_settle_reads() -> usize {
    (VRAM_SETTLE_BOUND.as_millis() / VRAM_SETTLE_STEP.as_millis()) as usize + 1
}

/// Re-read a short VRAM reading until the placement decision it implies improves, returning the
/// accepted reading and how many reads it took — or the last reading once [`VRAM_SETTLE_BOUND`]
/// (or [`vram_settle_reads`]) runs out. `improved` is the decision itself: the caller checks the
/// budget / rung it is about to decide on, so "improved" means the outcome, not a byte figure.
/// `sleep` is injected so a test can run the whole bound instantly; production passes
/// [`std::thread::sleep`] at [`VRAM_SETTLE_STEP`].
pub(super) fn settle_vram_reading(
    mut read: impl FnMut() -> infr_vulkan::VramInfo,
    mut improved: impl FnMut(&infr_vulkan::VramInfo) -> bool,
    mut sleep: impl FnMut(),
) -> (infr_vulkan::VramInfo, usize) {
    let started = std::time::Instant::now();
    let mut reads = 0usize;
    loop {
        let vram = read();
        reads += 1;
        // `reads` bounds a device whose reads take no time (and the tests' no-op sleeper); the
        // wall clock bounds one whose reads are slow.
        if improved(&vram) || reads >= vram_settle_reads() || started.elapsed() >= VRAM_SETTLE_BOUND
        {
            return (vram, reads);
        }
        sleep();
    }
}

/// Device memory a live session commits AFTER its KV cache is allocated, which therefore has to be
/// held back from [`reclamp_ctx_to_live_room`]'s budget: the compute pipelines, descriptor pools
/// and command buffers the driver builds while recording the first forwards. It is the driver's
/// own memory, so no `Backend` allocation accounts for it and only the live budget query sees it —
/// which is why it is a term here rather than a footprint somewhere.
///
/// Sized by measurement (7900 XTX, RADV): the gap between the driver's reported used bytes and
/// this backend's own tally grows from 187 MiB right after the weight load to 368 MiB at the peak
/// of a deep gemma-4-31B prefill — 181 MiB of pipeline/descriptor memory built during the run,
/// with the idle desktop's 43 MiB present in both figures and cancelling out. Rounded up to 256
/// MiB: the term protects the LAST thing to allocate, and under-reserving it lands as the
/// mid-prefill failure this whole path exists to prevent.
///
/// Deliberately NOT the same money as the allocator's guard headroom
/// (`memory.guard_headroom_mib`, `VramInfo::guard_headroom`). That headroom is the allocator's own
/// cushion below the free figure (alignment, block rounding); spending it on pipelines is what
/// left the guard nothing to cushion with and turned a 2 MiB overshoot into a failed request.
///
/// This is the generic default of `memory.post_kv_reserve_mib`: a live session reads the value its
/// backend's snapshot carries ([`VramInfo::post_kv_reserve`]) through
/// [`Backend::post_kv_reserve`], which a device's table row sizes from what its driver was
/// measured to commit after the cache.
pub(crate) const POST_KV_DEVICE_RESERVE: u64 = 256 * 1024 * 1024;

/// [`Backend::device_alloc_room`] plus [`Backend::device_reclaimable`]: the room an allocation
/// that releases before it gives up (the guard's retry, the `kv.overflow` placement) can take, and
/// the one figure a difference of two room readings is taken over, so a release between them is
/// not read as memory the device freed. `None` where the backend reports no room.
pub(crate) fn room_with_reclaimable(be: &dyn Backend) -> Option<u64> {
    be.device_alloc_room()
        .map(|room| room.saturating_add(be.device_reclaimable().unwrap_or(0)))
}

/// The two readings a `kv.overflow` placement is priced from, [`Backend::device_alloc_room`] and
/// [`Backend::device_reclaimable`], taken after the backend has given back what it holds when the
/// cache can `spill`. A release returns what the device counts, not the estimate, so one taken
/// part-way through the placement would leave the price short of the room the placement decides
/// on; taken first, the placement has nothing left to release.
pub(crate) fn placement_room(be: &dyn Backend, spill: bool) -> (Option<u64>, Option<u64>) {
    if spill {
        be.release_reclaimable();
    }
    (be.device_alloc_room(), be.device_reclaimable())
}

/// [`Backend::post_kv_reserve`], or [`POST_KV_DEVICE_RESERVE`] from a backend that does not report
/// one (every backend without a live room to fit, which never reaches a reserve).
pub(crate) fn backend_post_kv_reserve(be: &dyn Backend) -> u64 {
    be.post_kv_reserve().unwrap_or(POST_KV_DEVICE_RESERVE)
}

/// The part of the weight upload's staging ring (`staging`, from
/// [`infr_vulkan::VulkanBackend::weight_load_cost`]) a fit holds back beside the post-KV reserve
/// (`reserve`, the snapshot's `memory.post_kv_reserve_mib`): what the ring exceeds the reserve by,
/// else nothing. The cold init ends the weight-load scope, which frees the ring, before the
/// re-clamp reads the room and before the KV cache, the activations or anything the reserve covers
/// is allocated, so the ring and those bytes are never held together: a load that leaves room for
/// the reserve beside the weights had room for the ring while it uploaded them. Every budget that
/// holds this back holds the reserve too, directly or inside [`kv_spill_reserve`].
pub(crate) fn staging_past_reserve(staging: u64, reserve: u64) -> u64 {
    staging.saturating_sub(reserve)
}
