//! The batched prefill: the un-cached suffix in chunks, chunk-major or layer-major, up to the last
//! prompt token, which the decode loop feeds.
use super::decode::BuildGraph;
use super::{bind_layer_io, upload_step_i32, PrefillTap};
use crate::seam::routing::RouteBufs;
use crate::seam::{e2b_ipl_rows, TokenEmbd};
use crate::{Config, EngineConfig, PerLayerEmbd};
use anyhow::{anyhow, Result as AResult};
use infr_core::backend::{Backend, Bindings, Buffer, BufferUsage, Capabilities};
use infr_gguf::Gguf;

/// What the batched prefill of one call reads of `drive`'s state, and what it writes:
/// the slot's high-water mark, the prompt's time and the two harness taps.
pub(super) struct PrefillCtx<'a, 'r> {
    pub(super) be: &'a dyn Backend,
    pub(super) c: &'a Config,
    pub(super) ec: &'a EngineConfig,
    pub(super) caps: &'a Capabilities,
    pub(super) g: &'a Gguf,
    pub(super) token_embd: TokenEmbd<'a>,
    pub(super) ple: Option<&'a PerLayerEmbd>,
    pub(super) prompt: &'a [u32],
    pub(super) start: usize,
    pub(super) req: Option<&'a crate::sampling::RequestCtx>,
    pub(super) prefill_logits: Option<&'a mut PrefillTap>,
    pub(super) route: Option<&'a mut crate::seam::routing::RouteTap<'r>>,
    pub(super) moe_batched_ok: bool,
    pub(super) gpu_embed: bool,
    pub(super) gpu_ple: bool,
    pub(super) hash_ids: bool,
    pub(super) e2b: bool,
    pub(super) ne: usize,
    pub(super) embed_scale: f32,
    pub(super) kv_ring: bool,
    pub(super) ring_ubatch: usize,
    pub(super) kbufs: &'a [Box<dyn Buffer>],
    pub(super) vbufs: &'a [Box<dyn Buffer>],
    pub(super) cbufs: &'a [Vec<Box<dyn Buffer>>],
    pub(super) wbufs: &'a [Box<dyn Buffer>],
    pub(super) rf_buf: &'a Option<(Box<dyn Buffer>, usize)>,
    pub(super) yff_buf: &'a Option<(Box<dyn Buffer>, usize)>,
    pub(super) written_end: &'a mut usize,
    pub(super) prompt_t: &'a mut std::time::Duration,
    pub(super) build: &'a BuildGraph<'a>,
}

/// Prefill the un-cached suffix, all but its last token, in chunks, and return the position the
/// per-token loop starts at: `start` itself where this call takes no batched prefill.
pub(super) fn batched_prefill(cx: PrefillCtx<'_, '_>) -> AResult<usize> {
    let PrefillCtx {
        be,
        c,
        ec,
        caps,
        g,
        token_embd,
        ple,
        prompt,
        start,
        req,
        mut prefill_logits,
        mut route,
        moe_batched_ok,
        gpu_embed,
        gpu_ple,
        hash_ids,
        e2b,
        ne,
        embed_scale,
        kv_ring,
        ring_ubatch,
        kbufs,
        vbufs,
        cbufs,
        wbufs,
        rf_buf,
        yff_buf,
        written_end,
        prompt_t,
        build,
    } = cx;
    // ── batched prefill (dense + adapter-covered MoE; non-E2B models only) ────────────────────
    // Process all-but-the-last prompt tokens in a single graph execution: each Op::Linear runs
    // m=(N-1) activations against every weight row in parallel (O(out_f) rayon tasks, N-1 dots
    // each), reading each weight row ONCE and reusing it across all tokens. This fills the KV
    // cache for positions 0..N-2. The last prompt token is left for the normal decode loop so
    // that the "decode" stats (tok/s) remain meaningful and the first generated token is sampled
    // in the canonical way.
    //
    // Guard: E2B/gemma4 requires a per-(token,layer) host-side input vector that is computed in
    // the per-step loop, so it falls through to the original token-by-token loop in `decode.rs`
    // unchanged.
    // Batched MoE prefill needs the adapter's GPU-routed expert path: gate/up AND down each
    // independently in `infr_core::tensor::MOE_MMQ_DTYPES` (split gate/up, what
    // qwen3moe/qwen35moe/llama4 ship, or fused gate_up, diffusion-gemma's/gemma-4-MoE's
    // `ffn_gate_up_exps`) — Q5_0 is what the shipped diffusiongemma-26B-A4B-it-GGUF's down banks
    // use; Q5_1 is what the shipped gemma-4-26B-A4B-it-GGUF's down banks use (29/30 layers);
    // unsloth-dynamic Qwen3.6-MoE (UD) quants mix Q5_K/Q6_K/IQ4_XS into gate/up/down banks across
    // layers; Q2_K/Q3_K is Llama-4-Scout's shipped gate/up (Q2_K) and down (Q3_K); IQ2_S/IQ3_S is
    // the UD-IQ3_S file's expert pair (grid-codebook mmq via shared-LUT staging). The remaining
    // codebook quants (IQ1_*/IQ2_XXS/IQ2_XS/IQ3_XXS/TQ*) have no dp4a-mmq kernel (no shipped MoE
    // GGUF uses them for expert banks — see MOE_MMQ_DTYPES's EXCLUSIONS) and keep the per-token
    // loop.
    // `MOE_MMQ_DTYPES` is the SINGLE SOURCE OF TRUTH this closure and the Vulkan adapter's batched
    // `Op::MoeFfn` gate (its `mmq_ok`) both derive from — a mismatch either silently falls back to
    // per-token prefill or compiles a graph the adapter rejects; `moe_mmq_drift_test` (in
    // infr-vulkan, since only that crate links both dtype sets at test time) guards it. NOTE:
    // accepting Q2_K/Q3_K here also flips paged models (Scout: 37GB Q2_K/Q3_K experts on a 24GB
    // card) onto the batched-chunk `Op::MoeFfn` construction — the Vulkan adapter's paged-buffer
    // interception (`execute_static`, ahead of `lower_op`'s batched/small-m split) routes every
    // paged MoeFfn through `execute_paged_moe`, whose own batched arm runs the same
    // bucket-scatter → dp4a mmq expert-GEMM pipeline against the pager arena
    // (`matmul_mmq_experts_paged`): one residency readback per layer per ubatch chunk instead of
    // one per token, with the mmq GEMM's cross-token expert-bank reuse. (Routing the batched
    // chunk through the paged id-GEMV instead was measured SLOWER than per-token — 14.7 vs
    // 27.6 t/s pp512 — the giant uncoalesced multi-row GEMV loses more to cache-hostile weight
    // re-reads than it saves in readbacks.)
    // `moe_batched_ok` (this `MOE_MMQ_DTYPES` eligibility scan) is a session-stable derivation —
    // computed once in `session_stable` and passed in through `PrefillCtx`.
    // DeepSeek V4 takes its own gate (`dsv4_emit::batched_prefill_ok`).
    let batched_prefill_ok = if c.deepseek4 {
        crate::seam::dsv4_emit::batched_prefill_ok(be.name())
    } else {
        c.moe.is_none() || moe_batched_ok
    };
    let decode_start = if prompt.len() - start > 2 && batched_prefill_ok {
        be.op_phase(infr_core::precision::Phase::Prefill);
        // Batch-prefill the un-cached suffix, all but the last prompt token (positions
        // start..plen-1; rows 0..start are reused from the session cache) — in UBATCH CHUNKS.
        // One giant graph would scale the internal activation/attention scratch with the whole
        // prompt (an 8B p8000 prefill built a multi-second single submission whose tail work
        // tripped the amdgpu ring watchdog → device lost) and bakes a multi-second unpreemptible
        // submit; fixed-size chunks bound both.
        // Shared reader (`crate::seam::ubatch_rows`): the SWA ring sizing must cover exactly
        // this chunk height — see `kv_rows_at`' correctness bound.
        // Prefill vs in-flight decodes (`infr serve --parallel N`): the chunk is the unit of GPU
        // ownership, so a chunk is exactly how long a newly-admitted request's prefill can stall
        // everyone else's decode. The default ubatch (INFR_UBATCH, 1024 rows) is ~100ms+ of
        // unpreemptible GPU on a 14B — enough to visibly hitch 3 other streams. Under a gate we
        // therefore cap the chunk (INFR_UBATCH_PARALLEL, default 256 rows), yield the baton between
        // chunks, and let the round-robin interleave prefill chunks with the other sequences' decode
        // steps. This is llama.cpp's "chunked prefill interleaved with decode" without the shared
        // batch: same starvation bound, no batching win. A sole request (`req` None, or `-np 1`)
        // keeps the full 1024-row chunk — prefill throughput is UNCHANGED there.
        let ubatch: usize = if req.is_some_and(crate::sampling::RequestCtx::shares_gpu) {
            crate::seam::ubatch_rows(ec).min(crate::seam::ubatch_rows_parallel(ec))
        } else {
            crate::seam::ubatch_rows(ec)
        };
        // A sliding-window layer's ring holds `window + ring_ubatch` rows (`kv_rows_at`), so a
        // chunk taller than the height the session was sized with would overwrite rows its own
        // earlier rows still attend. `ubatch_rows` answers for the placement scope current NOW,
        // which need not be the one the slot was made in.
        let ubatch = if kv_ring && (0..c.n_layer).any(|l| c.is_swa_layer(l)) {
            ubatch.min(ring_ubatch)
        } else {
            ubatch
        };
        let pf_end = prompt.len() - 1;
        // ── prefill work list: (layer span, chunk), in EXECUTION order ───────────────────────
        // Chunk-major is one whole-model span per chunk, so every chunk drags the entire weight
        // set past the pager again — free when the weights are resident, and the whole prefill
        // bill when they stream. Layer-major inverts the nesting: every chunk passes through
        // layer L before any chunk reaches L+1, so the model is swept ONCE per prompt at the same
        // chunk-sized dispatches (a taller chunk reaches the same I/O and bakes a submit long
        // enough to trip the GPU watchdog — see the chunk comment above). See
        // `crate::seam::layer_major_prefill` for the gate and the measurement behind it, and
        // `crate::seam::layer_major_this_prompt` for why one chunk, or a cache that holds every
        // block, keeps chunk-major.
        //
        // Correctness is the same causal argument either way: a chunk's attention reads its own
        // layer's KV rows for positions below its own, and chunks run in ASCENDING order inside
        // each layer, so every earlier position is already written when a chunk reaches it. The
        // SWA ring is untouched by the reorder — its bound is per layer and per dispatch
        // ("window + one chunk", see `kv_rows_at`), and each layer's ring still sees exactly the same
        // ascending sequence of writes it saw chunk-major.
        let chunks: Vec<(usize, usize)> = {
            let mut v = Vec::new();
            let mut cs = start;
            while cs < pf_end {
                // DeepSeek V4 shortens its chunks as the context grows, to bound the CSA layers'
                // `rows × blocks` buffers (`dsv4_emit::prefill_chunk_rows`).
                let rows = if c.deepseek4 {
                    crate::seam::dsv4_emit::prefill_chunk_rows(c, cs, ubatch)
                } else {
                    ubatch
                };
                let ce = (cs + rows).min(pf_end);
                v.push((cs, ce));
                cs = ce;
            }
            v
        };
        // The weights stream either through a device pager (`dense_paged`) or, on the CPU, through
        // a host arena that cannot hold them (`host_streams`, asked about this model's own
        // weights). Layer-major over the host arena is DeepSeek V4's alone, for a sole request,
        // at the chunk heights where it was measured to pay (`crate::seam::host_layer_major`).
        let first_rows = chunks.first().map_or(0, |&(s, e)| e - s);
        let shared = req.is_some_and(crate::sampling::RequestCtx::shares_gpu);
        let host_stream = crate::seam::host_layer_major(c, first_rows, shared)
            && be.host_streams(&mut wbufs.iter().map(|b| b.as_ref()));
        let layer_major = crate::seam::layer_major_this_prompt(
            ec,
            crate::seam::layer_major_prefill(ec, caps, be.dense_paged() || host_stream, !e2b),
            chunks.len(),
            // A streaming host arena cannot hold every block by `host_streams`' own definition.
            !host_stream && be.dense_holds_every_block(),
        );
        let spans: Vec<std::ops::Range<usize>> = if layer_major {
            (0..c.n_layer).map(|l| l..l + 1).collect()
        } else {
            std::iter::once(0..c.n_layer).collect()
        };
        // Layer-major holds every chunk's residual stream between layers, so a prompt longer than
        // the rows `crate::seam::layer_major_segment_rows` allows runs as consecutive SEGMENTS of
        // whole chunks, each layer-major in itself: each segment sweeps the weights once.
        // Chunk-major is one segment, whose order is the plain chunk order.
        let segments: Vec<std::ops::Range<usize>> = if layer_major {
            crate::seam::layer_major_segments(&chunks, crate::seam::layer_major_segment_rows(ec, c))
        } else {
            std::iter::once(0..chunks.len()).collect()
        };
        // A chunk's uploaded inputs and its residual stream, materialized on first use and
        // dropped after the chunk's LAST span. Chunk-major (one span) therefore holds exactly one
        // chunk's buffers at a time, as it always did; layer-major holds every chunk's of the
        // segment, which is the activation cost `crate::seam::layer_major_act_bytes` prices.
        struct PfChunk {
            m: usize,
            /// Token ids (gpu_embed) or the host-embedded f32 rows.
            input: Box<dyn Buffer>,
            /// The token ids when `input` holds the f32 rows and the graph still reads ids: a
            /// DeepSeek V4 hash-routed layer selects its experts by token id (`hash_ids`).
            ids: Option<Box<dyn Buffer>>,
            /// The residual stream, when `input` holds ids and cannot serve as one.
            resid: Option<Box<dyn Buffer>>,
            pos: Box<dyn Buffer>,
            /// gemma4-E2B per-layer token rows.
            ipl: Option<Box<dyn Buffer>>,
            /// DeepSeek V4 split into layer spans: the `[m, hc_mult * n_embd]` widened residual
            /// stream the spans hand each other (`DecodeHandles::hc_resid`).
            wide: Option<Box<dyn Buffer>>,
        }
        let mut live: Vec<Option<PfChunk>> = (0..chunks.len()).map(|_| None).collect();
        for seg in &segments {
            for (si, span) in spans.iter().enumerate() {
                for ci in seg.clone() {
                    let (cstart, cend) = chunks[ci];
                    // Shutdown (SIGINT/SIGTERM) or a per-request abort: do not START another chunk.
                    // The chunk that was already in flight is not cut off — the backend drains it and
                    // returns `Error::Aborted` from `be.execute` below, which lands here as the same
                    // bail. Nothing useful was produced (a half-filled KV cache is not a generation),
                    // so this is an error and not a partial success; the CLI turns the latched signal
                    // into the conventional 130/143 exit status regardless of what this call returns.
                    if crate::sampling::abort_requested(req) {
                        if infr_core::shutdown::shutdown_requested() {
                            anyhow::bail!("aborted: shutdown requested");
                        }
                        anyhow::bail!("aborted: request cancelled during prompt prefill");
                    }
                    // One dispatch = one turn on the GPU. Dropped at the end of the iteration, handing
                    // the baton to whichever sequence has been waiting longest.
                    let _gp = req.and_then(|r| r.gate_pass());
                    let pf_m = cend - cstart;
                    if live[ci].is_none() {
                        // GPU embed gather: upload the chunk's token IDS (4*pf_m bytes) — the graph's
                        // Op::EmbedGather dequantizes the rows on-device. Host-embed fallback keeps
                        // the old f32 rows upload (4*n_embd*pf_m bytes).
                        let upload_ids = || -> AResult<Box<dyn Buffer>> {
                            let ids: Vec<i32> =
                                prompt[cstart..cend].iter().map(|&t| t as i32).collect();
                            let b = be
                                .alloc(pf_m * 4, BufferUsage::Staging)
                                .map_err(|e| anyhow!("{e}"))?;
                            be.upload(b.as_ref(), bytemuck::cast_slice(&ids))
                                .map_err(|e| anyhow!("{e}"))?;
                            Ok(b)
                        };
                        let ids = if hash_ids && !gpu_embed {
                            Some(upload_ids()?)
                        } else {
                            None
                        };
                        let input = if gpu_embed {
                            upload_ids()?
                        } else {
                            let mut pf_hidden: Vec<f32> = Vec::with_capacity(pf_m * ne);
                            let token_embd = token_embd.get()?; // host embed gather → materialize
                            for &tok in &prompt[cstart..cend] {
                                let base = tok as usize * ne;
                                pf_hidden.extend(
                                    token_embd[base..base + ne].iter().map(|&x| x * embed_scale),
                                );
                            }
                            let b = be
                                .alloc(pf_m * ne * 4, BufferUsage::Staging)
                                .map_err(|e| anyhow!("{e}"))?;
                            be.upload(b.as_ref(), bytemuck::cast_slice(&pf_hidden))
                                .map_err(|e| anyhow!("{e}"))?;
                            b
                        };
                        // The residual stream. A layer-span build carries `hidden` in a CALLER-owned
                        // buffer rather than graph scratch, so the chunk owns one: on the host-embed
                        // path the uploaded rows already ARE the layer stack's input and `input`
                        // serves, while the gpu_embed path uploads ids there and the in-graph gather
                        // needs somewhere to write. Sized EXACTLY like the `[batch, n_embd]` handle it
                        // binds — the interpreters' write-back is a length-checked `copy_from_slice`
                        // against the declared numel, and the host-embed path has always bound this
                        // shape, so nothing writes past it.
                        let resid = if gpu_embed {
                            Some(
                                be.alloc(pf_m * ne * 4, BufferUsage::Activations)
                                    .map_err(|e| anyhow!("{e}"))?,
                            )
                        } else {
                            None
                        };
                        // Absolute positions [cstart, ..., cend-1].
                        let pf_positions: Vec<i32> = (cstart as i32..cend as i32).collect();
                        let pos = be
                            .alloc(pf_m * 4, BufferUsage::Staging)
                            .map_err(|e| anyhow!("{e}"))?;
                        be.upload(pos.as_ref(), bytemuck::cast_slice(&pf_positions))
                            .map_err(|e| anyhow!("{e}"))?;
                        // gemma4 E2B: the chunk's per-layer TOKEN embedding rows (gather+dequant only
                        // — the model_proj GEMV/RMSNorm/combine run as GPU graph ops in the `build`
                        // prologue).
                        let ipl = if let (Some(ple), false) = (ple, gpu_ple) {
                            let rows = e2b_ipl_rows(g, ple, &prompt[cstart..cend])?;
                            let b = be
                                .alloc(rows.len() * 4, BufferUsage::Staging)
                                .map_err(|e| anyhow!("{e}"))?;
                            be.upload(b.as_ref(), bytemuck::cast_slice(&rows))
                                .map_err(|e| anyhow!("{e}"))?;
                            Some(b)
                        } else {
                            None
                        };
                        // Every span of a split V4 stack reads and advances it; the first fills it.
                        let wide = if c.deepseek4 && layer_major {
                            Some(
                                be.alloc(pf_m * c.hc_mult * ne * 4, BufferUsage::Activations)
                                    .map_err(|e| anyhow!("{e}"))?,
                            )
                        } else {
                            None
                        };
                        live[ci] = Some(PfChunk {
                            m: pf_m,
                            input,
                            ids,
                            resid,
                            pos,
                            ipl,
                            wide,
                        });
                    }
                    let ch = live[ci]
                        .as_ref()
                        .expect("the chunk's buffers were just materialized");
                    let pf_t0 = std::time::Instant::now();
                    // HEADLESS build (`logits_rows == 0`, task #27): nothing ever consumes a prefill
                    // chunk's logits — the decode loop (`decode.rs`) feeds the LAST prompt token
                    // itself and samples from its own fresh logits — so the LM-head tail
                    // (whole-chunk output_norm, last-row Copy, vocab-wide Linear, Softcap) is
                    // skipped per chunk. On a 262k-vocab model that drops a vocab×n_embd GEMV + a
                    // [chunk, n_embd] RmsNorm per chunk.
                    // MTP h-tap gap (docs/models/mtp.md, "Not built"): the chunked BATCHED-PREFILL path
                    // never taps `h`. The MTP catch-up driver needs `h` for EVERY prefill row; wiring
                    // that requires this path to carry `logits_rows == pf_m` on demand. The MTP
                    // loop primes through one batched VERIFY instead, which does tap `h`.
                    // The teacher-forced harness's head (see `prefill_logits`), on the span that
                    // ends the stack: a partial span has no finished residual to run it on.
                    let head_rows = match &prefill_logits {
                        Some(tap) if span.end == c.n_layer => tap.rows.head_rows(cstart, ch.m),
                        _ => 0,
                    };
                    if let Some(tap) = prefill_logits
                        .as_deref_mut()
                        .filter(|_| span.end == c.n_layer)
                    {
                        tap.chunk_starts.push(cstart);
                    }
                    let (mut pf_g, pf_h) = build(
                        ch.m,
                        cstart,
                        head_rows,
                        false,
                        None,
                        false,
                        false,
                        false,
                        false,
                        false, // copy_logits_to_host: prefill tap uses HostLogits::direct
                        // The token-id input + in-graph gather belong to the span that STARTS the
                        // stack; a later span reads the residual stream that one left behind.
                        gpu_embed && span.start == 0,
                        false, // mtp_verify: ordinary chunked prefill, not MTP verify
                        Some(span.clone()),
                    );
                    // Layer-major: the next chunk of this segment reads this span's weights again, and
                    // after the segment's last chunk nothing in this prefill does. A weight cache keeps
                    // them for the one and lets them go first after the other (`WeightReuse`).
                    pf_g.weight_reuse = match (layer_major, ci + 1 == seg.end) {
                        (false, _) => infr_core::graph::WeightReuse::Sweep,
                        (true, false) => infr_core::graph::WeightReuse::Again,
                        (true, true) => infr_core::graph::WeightReuse::Done,
                    };
                    let t_build = pf_t0.elapsed();
                    let pf_plan = be.compile(&pf_g).map_err(|e| anyhow!("{e}"))?;
                    let t_compile = pf_t0.elapsed();
                    let step_bufs = upload_step_i32(be, &pf_h)?;
                    let pf_route = match (route.as_deref(), &c.moe) {
                        (Some(tap), Some(mc)) if !pf_h.route.is_empty() => {
                            let layers = pf_h.route.iter().map(|r| r.layer).collect();
                            let bufs = RouteBufs::alloc(be, layers, ch.m, mc, tap)?;
                            bufs.upload(be, tap, cstart)?;
                            Some(bufs)
                        }
                        _ => None,
                    };
                    let mut pf_b = Bindings::new();
                    if let Some(bufs) = &pf_route {
                        bufs.bind(&mut pf_b, &pf_h.route);
                    }
                    if let Some(ids) = pf_h.tok_ids {
                        pf_b.bind(ids, ch.ids.as_deref().unwrap_or(ch.input.as_ref()));
                    }
                    pf_b.bind(
                        pf_h.hidden,
                        ch.resid.as_deref().unwrap_or(ch.input.as_ref()),
                    );
                    pf_b.bind(pf_h.positions, ch.pos.as_ref());
                    if let (Some(pid), Some(ib)) = (pf_h.pl_tok_in, &ch.ipl) {
                        pf_b.bind(pid, ib.as_ref());
                    }
                    if let Some(hr) = pf_h.hc_resid {
                        let wide = ch
                            .wide
                            .as_deref()
                            .expect("a split V4 stack's chunk owns its wide residual");
                        pf_b.bind(hr, wide);
                    }
                    // gemma4's proportional-RoPE divisors + the K/V caches + the weights
                    // (`bind_layer_io`): without the `rope_freqs` bind the batched graph has a live
                    // unbound Input and panics.
                    bind_layer_io(
                        &mut pf_b,
                        &pf_h,
                        c.n_layer,
                        rf_buf,
                        yff_buf,
                        kbufs,
                        vbufs,
                        cbufs,
                        &step_bufs[..],
                        wbufs,
                    );
                    debug_assert_eq!(
                        pf_h.logits.is_some(),
                        head_rows > 0,
                        "a prefill build has logits exactly when the harness asked for them"
                    );
                    // Written directly: a chunk's head rows times the vocabulary is unpriced and can
                    // be large. Bounded device-side staging is in the backlog.
                    let pf_logits = match pf_h.logits {
                        Some(lg) => Some((
                            lg,
                            crate::seam::logits::HostLogits::direct(be, head_rows * c.vocab * 4)?,
                        )),
                        None => None,
                    };
                    if let Some((lg, out)) = &pf_logits {
                        pf_b.bind(*lg, out.target());
                    }
                    *written_end = (*written_end).max(cstart + ch.m);
                    be.execute(pf_plan.as_ref(), &pf_b)
                        .map_err(|e| anyhow!("{e}"))?;
                    if let (Some(bufs), Some(tap)) = (&pf_route, route.as_deref_mut()) {
                        bufs.download(be, tap, cstart)?;
                    }
                    if let (Some(tap), Some((_, out))) = (prefill_logits.as_deref_mut(), &pf_logits)
                    {
                        let at = tap.logits.len();
                        tap.logits.resize(at + head_rows * c.vocab, 0.0);
                        out.read(be, &mut tap.logits[at..])?;
                        tap.positions
                            .extend(cstart + ch.m - head_rows..cstart + ch.m);
                    }
                    // INFR_PROF_STAGES: split the per-dispatch prefill wall time into host graph
                    // build, plan compile, and execute (record + submit + GPU) — where a small-batch
                    // chunk's fixed cost lives decides whether to attack recording or kernels. `l` is
                    // the layer span, the whole model unless this is a layer-major prefill.
                    if ec.prof.stages {
                        tracing::info!(
                            "[pf prof] m={} l={}..{} build={:.1}ms compile={:.1}ms execute={:.1}ms",
                            ch.m,
                            span.start,
                            span.end,
                            t_build.as_secs_f64() * 1e3,
                            (t_compile - t_build).as_secs_f64() * 1e3,
                            (pf_t0.elapsed() - t_compile).as_secs_f64() * 1e3,
                        );
                    }
                    *prompt_t += pf_t0.elapsed();
                    // Last span for this chunk: its uploads and its residual stream are dead.
                    if si + 1 == spans.len() {
                        live[ci] = None;
                    }
                }
            }
        }

        // KV rows are now filled through position plen-2; the last prompt token is handled by
        // the decode loop in `decode.rs` (writes its KV, produces the logits the first sample
        // uses).
        pf_end
    } else {
        start // fall through to per-token loop for MoE / E2B / short suffixes
    };
    Ok(decode_start)
}
