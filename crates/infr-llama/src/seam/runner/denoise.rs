//! The DiffusionGemma canvas-denoise forward over the session's prefilled prompt KV.
use super::build::{BuildArgs, BuildCx, build_graph};
use super::denoise_sc::{
    ScMode, build_sc_embt_logged, build_sc_sparse_emb_logged, prepare_sc_ping, sc_mode,
};
pub(in crate::seam) use super::denoise_sc::{canvas_in_graph, prepare_denoise};
use super::{SessionBufs, bind_layer_io, upload_step_inputs, validate_token_ids};
use crate::seam::TokenEmbd;
use crate::seam::routing::{RouteBufs, RouteTap};
use crate::seam::sc::{
    DenoiseCache, DenoisePlan, DenoiseReq, EbBufs, EbReduced, ScLogits, ScSparseEmb,
    SelfCondWeights, device_session_start, diffusion_self_cond, ensure_eb_bufs,
};
use crate::{Config, EngineConfig, GenStats};
use anyhow::{Result as AResult, anyhow};
use infr_core::backend::{Backend, Bindings, Buffer, BufferUsage};
use infr_core::precision::Phase;
use infr_core::tensor::DType;
use infr_gguf::Gguf;

/// What one denoise call reads of the call and the slot, and the slot state it writes: the
/// self-conditioning buffers and weights, the cached plan and the high-water mark.
pub(super) struct DenoiseCtx<'a, 'r, 't> {
    pub(super) be: &'a dyn Backend,
    pub(super) c: &'a Config,
    pub(super) ec: &'a EngineConfig,
    pub(super) g: &'a Gguf,
    pub(super) token_embd: TokenEmbd<'a>,
    /// The resident `token_embd` table (its buffer and dtype) when this session uploaded the
    /// table to the device, `None` when it stays host-only: what the device session start
    /// transposes (`device_session_start`).
    pub(super) token_table: Option<(&'a dyn Buffer, DType)>,
    pub(super) req: DenoiseReq<'r>,
    /// The routing tap: its positions are this call's canvas rows, from 0, so the selections of
    /// one tap assemble into a [`Routing`](crate::seam::Routing) that forces the same step of
    /// another run. A tap serves one call.
    pub(super) route: Option<&'a mut RouteTap<'t>>,
    pub(super) denoise_p: usize,
    pub(super) max_ctx: usize,
    pub(super) ne: usize,
    pub(super) bufs: SessionBufs<'a>,
    pub(super) written_end: &'a mut usize,
    pub(super) denoise_cache: &'a mut Option<DenoiseCache>,
    /// Compiled denoise graphs on this slot so far, for tests to observe that a prepared session
    /// builds none inside a timed run.
    #[cfg(test)]
    pub(super) denoise_plan_builds: &'a mut usize,
    pub(super) self_cond_w: &'a mut Option<std::sync::Arc<SelfCondWeights>>,
    pub(super) sc_embt: &'a mut Option<std::sync::Arc<dyn Buffer>>,
    pub(super) sc_sparse_emb: &'a mut Option<std::sync::Arc<ScSparseEmb>>,
    pub(super) sc_ping: &'a mut Option<[Box<dyn Buffer>; 2]>,
    pub(super) sc_ping_write: &'a mut usize,
    pub(super) sc_ping_valid: &'a mut bool,
    pub(super) sc_temp_inv_buf: &'a mut Option<Box<dyn Buffer>>,
    pub(super) eb_bufs: &'a mut Option<EbBufs>,
    pub(super) build: &'a BuildCx<'a>,
}

/// Run one canvas-denoise forward; it generates nothing (the result goes out through the request).
pub(super) fn denoise_forward(mut cx: DenoiseCtx<'_, '_, '_>) -> AResult<(Vec<u32>, GenStats)> {
    if !cx.c.diffusion_gemma {
        return Err(anyhow!(
            "canvas denoise forward: diffusion-gemma models only"
        ));
    }
    // Clear the ping-read validity flag before any validation or execution so a failed step (or
    // a non-SC step that later fails) never leaves stale logits marked valid for a subsequent
    // `ScLogits::Kept` call.
    let was_valid = std::mem::replace(cx.sc_ping_valid, false);
    // Per-step timing, gated on INFR_PROF_STAGES=1 (stderr, one line/step). On Vulkan and Metal
    // the SC math runs in the graph, so `sc` reports only the host prep and `exec` includes it.
    let time_diffusion = cx.ec.prof.stages;
    let canvas = cx.req.canvas_tokens;
    // Canvas ids index the embedding table (`tok * n_embd`) in `canvas_inputs` — range-check
    // once so an out-of-vocab id is a clean error, not an OOB slice panic.
    validate_token_ids(canvas, cx.c.vocab)?;
    let cc = canvas.len();
    let p = cx.denoise_p;
    if p + cc > cx.max_ctx {
        let max_ctx = cx.max_ctx;
        return Err(anyhow!(
            "denoise: prompt {p} + canvas {cc} exceeds the session KV capacity {max_ctx}"
        ));
    }
    if let Some(tap) = &cx.route {
        tap.check_canvas(cx.c, cc)?;
    }
    let _phase = DenoisePhase::enter(cx.be);
    let mode = sc_mode(cx.be, cx.req.sc_logits.is_on());
    let (plan_sc, use_ping, dyn_sc) = (mode.plan_sc(), mode.use_ping(), mode.dyn_sc());
    let sparse_sc = cx.ec.kernels.exp_sparse_sc;
    // A call with host draws reduces on the device inside the denoise graph itself, so the
    // plan shape includes the folded `Op::EbSample`; CPU callers pass `u: None`.
    let reducer = cx.req.u.is_some();
    // One step of the device-resident step loop: the acceptance runs in the backend's kernel
    // right after the forward and nothing but the small state is read back.
    let device = cx.req.device;
    // The DiffusionGemma session start on the device: the in-graph SC path on a backend that
    // holds `token_embd` on the device (`gpu_embed`) and can transpose it there
    // (`Backend::embed_transpose`). The denoise graph then gathers the canvas rows from the
    // resident table and `sc_embT` is built on the device — the host f32 table is never
    // materialized. Every other path gathers from the host table.
    let device_start = device_session_start(
        cx.be,
        cx.c,
        mode.in_graph(),
        sparse_sc,
        cx.build.gpu_embed,
        cx.token_table,
    );
    prepare_sc_ping(&mut cx, mode, cc, was_valid)?;

    let t_sc0 = std::time::Instant::now();
    let CanvasInputs {
        hidden: hidden_host,
    } = canvas_inputs(&mut cx, mode, sparse_sc, device_start)?;
    let sc_secs = t_sc0.elapsed().as_secs_f64();
    let dn_positions: Vec<i32> = (p as i32..(p + cc) as i32).collect();

    // Cache the compiled plans + their staging buffers across denoise() calls, keyed by
    // (cc, p, route) — see `DenoiseCache`'s doc; it holds one plan per in-graph SC shape. A hit
    // skips `build_graph`+`compile`+N `alloc`s entirely; a miss (first call, a block boundary, a
    // resized canvas, or that shape's first SC-on/off step) builds that shape once and every
    // later step of the shape replays it.
    let t_build0 = std::time::Instant::now();
    let route_ask = cx.build.route_ask;
    let same_shape = cx.denoise_cache.as_ref().is_some_and(|c| {
        (c.cc, c.p, c.route) == (cc, p, route_ask) && c.reducer == reducer && c.sparse == sparse_sc
    });
    if !same_shape {
        *cx.denoise_cache = Some(DenoiseCache {
            cc,
            p,
            route: route_ask,
            reducer,
            sparse: sparse_sc,
            plans: [None, None],
        });
    }
    let slot = if plan_sc { 1 } else { 0 };
    let built = match cx
        .denoise_cache
        .as_ref()
        .and_then(|c| c.plans[slot].as_ref())
    {
        Some(_) => None,
        None => Some(build_denoise_plan(
            &cx,
            mode,
            cc,
            reducer,
            sparse_sc,
            device_start,
        )?),
    };
    if let Some(dp) = built {
        cx.denoise_cache
            .as_mut()
            .expect("just ensured present above")
            .plans[slot] = Some(dp);
        #[cfg(test)]
        {
            *cx.denoise_plan_builds += 1;
        }
    }
    let DenoiseCtx {
        be,
        c,
        req,
        route,
        ne,
        bufs,
        written_end,
        denoise_cache,
        sc_embt,
        sc_sparse_emb,
        sc_ping,
        sc_ping_write,
        sc_ping_valid,
        sc_temp_inv_buf,
        eb_bufs,
        token_embd,
        token_table,
        ..
    } = cx;
    let build_secs = t_build0.elapsed().as_secs_f64();

    // Ensure the one-time SC soft-embedding weight (Vulkan & Metal + SC) — built ONCE per
    // session (shared across forked slots — see `SeamKv::sc_embt`) from the already-dequantized
    // `token_embd`, here on first use unless `prepare_denoise` already did. With the experimental
    // sparse SC knob on it builds the row-major gather table (`SeamKv::sc_sparse_emb`) instead.
    // On the device session start the transpose reads the resident quantized table
    // (`Backend::build_sc_embt`) and the host f32 table is never materialized.
    if plan_sc && sparse_sc && sc_sparse_emb.is_none() {
        *sc_sparse_emb = Some(build_sc_sparse_emb_logged(
            be,
            token_embd.get()?,
            ne,
            c.vocab,
        )?);
    }
    if plan_sc && !sparse_sc && sc_embt.is_none() {
        let device = device_start.then_some(token_table).flatten();
        *sc_embt = Some(build_sc_embt_logged(be, device, token_embd, ne, c.vocab)?);
    }

    let dcache = denoise_cache
        .as_ref()
        .and_then(|c| c.plans[slot].as_ref())
        .expect("just ensured present above");

    // Fold the reducer's draws upload and output binds into this step when the plan carries the
    // sampler op. Its buffers are the session's, allocated once for this canvas length.
    let eb = if reducer {
        let handles = dcache
            .dh
            .eb
            .as_ref()
            .expect("plan built with the folded reducer declares it");
        let stats = handles.max.is_some();
        ensure_eb_bufs(be, eb_bufs, cc, stats)?;
        let ebuf = eb_bufs.as_ref().expect("ensured present above");
        let u_host = req.u.expect("reducer only when u is supplied");
        if u_host.len() != cc {
            return Err(anyhow!(
                "denoise: u length {} != {cc} (canvas rows)",
                u_host.len()
            ));
        }
        let mut draws = Vec::with_capacity(cc + 1);
        draws.extend_from_slice(u_host);
        draws.push(req.sample_temp_inv);
        be.upload(ebuf.draws.as_ref(), bytemuck::cast_slice(&draws))
            .map_err(|e| anyhow!("{e}"))?;
        Some(handles)
    } else {
        None
    };

    // A fused self-conditioning softmax (`Op::SoftmaxLinear`, the plan's `sc_max`/`sc_z` inputs)
    // normalises with the `Op::EbSample` row max and Z of the step whose logits the ping read slot
    // holds: that step must have reduced its sampler at this step's self-conditioning temperature
    // (`denoise_block` passes step k-1's `temp_inv` as step k's divisor), and no later step can
    // have overwritten the ping slot without also replacing the statistics
    // (`EbBufs::stats_temp_inv` is cleared by any step that writes no statistics).
    if plan_sc && dcache.dh.sc_max.is_some() {
        if matches!(req.sc_logits, ScLogits::Supplied(_)) {
            return Err(anyhow!(
                "denoise: this session fuses the self-conditioning softmax into its sc_embT \
                 GEMM, which reads the previous step's sampler statistics; supplied logits carry \
                 no statistics, so pass the previous step's own kept logits instead"
            ));
        }
        match eb_bufs.as_ref().and_then(|b| b.stats_temp_inv) {
            Some(t) if t == req.temp_inv => {}
            Some(t) => {
                return Err(anyhow!(
                    "denoise: the self-conditioning softmax needs the previous step's sampler \
                     statistics at temperature {}, but that step wrote them at {t}; call step k \
                     with temp_inv equal to step k-1's sample_temp_inv",
                    req.temp_inv
                ));
            }
            None => {
                return Err(anyhow!(
                    "denoise: the self-conditioning softmax needs the previous step's sampler \
                     statistics at temperature {}, and the step whose logits are kept wrote none \
                     (it did not reduce its sampler, or its logits were seeded)",
                    req.temp_inv
                ));
            }
        }
    }

    let step_bufs = upload_step_inputs(be, &dcache.dh)?;
    let mut db = Bindings::new();
    if let Some(dev) = device {
        // The device step loop: the canvas ids are the session's own, written by the previous
        // step's kernel into the slot this step reads (step 0 uploads the block's initial canvas
        // and the state a block starts from). The loop reads its canvas from the resident table,
        // so it needs the device session start.
        let ebuf = eb_bufs
            .as_ref()
            .expect("a device step runs the reducer whose buffers these are");
        if dev.step == 0 {
            let ids: Vec<i32> = canvas.iter().map(|&t| t as i32).collect();
            be.upload(ebuf.canvas[0].as_ref(), bytemuck::cast_slice(&ids))
                .map_err(|e| anyhow!("{e}"))?;
            // No consecutive stable steps and no previous step to compare with, yet.
            be.upload(
                ebuf.state[1].as_ref(),
                bytemuck::cast_slice(&infr_core::eb_step::StepState::default().words()),
            )
            .map_err(|e| anyhow!("{e}"))?;
        }
        if dev.renoise.len() != cc {
            return Err(anyhow!(
                "denoise: renoise length {} != {cc} (canvas rows)",
                dev.renoise.len()
            ));
        }
        let renoise: Vec<i32> = dev.renoise.iter().map(|&t| t as i32).collect();
        be.upload(ebuf.renoise.as_ref(), bytemuck::cast_slice(&renoise))
            .map_err(|e| anyhow!("{e}"))?;
        db.bind(
            dcache.dh.tok_ids.ok_or_else(|| {
                anyhow!(
                    "denoise: a device canvas step's plan must gather the canvas rows on the \
                         device (the device session start); this plan reads host-gathered rows"
                )
            })?,
            ebuf.canvas[dev.step % 2].as_ref(),
        );
    } else if let Some(hidden_buf) = &dcache.hidden_buf {
        // The host-gather path: `hidden` holds the embedded canvas rows.
        be.upload(hidden_buf.as_ref(), bytemuck::cast_slice(&hidden_host))
            .map_err(|e| anyhow!("{e}"))?;
        db.bind(dcache.dh.hidden, hidden_buf.as_ref());
    } else {
        // The device session start: the graph gathers the canvas rows from the resident
        // `token_embd` table, so only the token ids go up.
        let ids: Vec<i32> = canvas.iter().map(|&t| t as i32).collect();
        let ids_buf = dcache
            .ids_buf
            .as_ref()
            .expect("a device-start plan owns an ids buffer");
        be.upload(ids_buf.as_ref(), bytemuck::cast_slice(&ids))
            .map_err(|e| anyhow!("{e}"))?;
        db.bind(
            dcache
                .dh
                .tok_ids
                .expect("a device-start plan declares tok_ids"),
            ids_buf.as_ref(),
        );
    }
    be.upload(dcache.pos_buf.as_ref(), bytemuck::cast_slice(&dn_positions))
        .map_err(|e| anyhow!("{e}"))?;
    db.bind(dcache.dh.positions, dcache.pos_buf.as_ref());
    bind_layer_io(&mut db, &dcache.dh, 0..c.n_layer, &bufs, &step_bufs[..]);
    let route_bufs = match (route.as_deref(), &c.moe) {
        (Some(tap), Some(mc)) if !dcache.dh.route.is_empty() => {
            let layers = dcache.dh.route.iter().map(|r| r.layer).collect();
            let bufs = RouteBufs::alloc(be, layers, cc, mc, tap)?;
            bufs.upload(be, tap, 0)?;
            Some(bufs)
        }
        _ => None,
    };
    if let Some(route_bufs) = &route_bufs {
        route_bufs.bind(&mut db, &dcache.dh.route);
    }
    if plan_sc {
        // GPU perf (Vulkan & Metal): the SC input is the OTHER ping slot (this call's write
        // target is the opposite one — see `sc_ping`'s doc). Production (`ScLogits::Kept`) reads
        // the already GPU-resident slot with no upload; `ScLogits::Supplied` writes the caller's
        // reference logits there so every side conditions on the same distribution.
        debug_assert!(dyn_sc, "every in-graph SC mode uses ping + dynamic scale");
        let ping = sc_ping.as_ref().expect("allocated above");
        let read_idx = 1 - *sc_ping_write;
        if let ScLogits::Supplied(supplied) = req.sc_logits {
            be.upload(ping[read_idx].as_ref(), bytemuck::cast_slice(supplied))
                .map_err(|e| anyhow!("{e}"))?;
        }
        let temp_inv_buf = sc_temp_inv_buf.as_ref().expect("allocated above");
        be.upload(temp_inv_buf.as_ref(), &req.temp_inv.to_le_bytes())
            .map_err(|e| anyhow!("{e}"))?;
        db.bind(
            dcache
                .dh
                .sc_logits
                .expect("plan_sc plan declares sc_logits"),
            ping[read_idx].as_ref(),
        );
        db.bind(
            dcache.dh.temp_inv.expect("dyn_sc plan declares temp_inv"),
            temp_inv_buf.as_ref(),
        );
        db.bind(
            dcache.dh.sc_embt.expect("plan_sc plan declares sc_embt"),
            if sparse_sc {
                sc_sparse_emb
                    .as_ref()
                    .expect("ensured present above")
                    .buf
                    .as_ref()
            } else {
                sc_embt.as_ref().expect("ensured present above").as_ref()
            },
        );
        if sparse_sc {
            db.bind(
                dcache
                    .dh
                    .sc_dropped
                    .expect("a sparse SC plan declares sc_dropped"),
                dcache
                    .dropped_buf
                    .as_ref()
                    .expect("a sparse SC plan owns its dropped buffer")
                    .as_ref(),
            );
        }
        if let (Some(max_id), Some(z_id)) = (dcache.dh.sc_max, dcache.dh.sc_z) {
            let ebuf = eb_bufs
                .as_ref()
                .expect("a fused SC plan runs with the reducer that owns its statistics");
            db.bind(
                max_id,
                ebuf.max
                    .as_ref()
                    .expect("a fused SC plan's backend writes the sampler statistics")
                    .as_ref(),
            );
            db.bind(
                z_id,
                ebuf.z
                    .as_ref()
                    .expect("a fused SC plan's backend writes the sampler statistics")
                    .as_ref(),
            );
        }
    }
    // With the ping pair (Vulkan & Metal): the slot THIS call writes into — the opposite of the
    // one just bound above as SC input (when `plan_sc`), or simply the current write slot on a
    // non-SC step. A plain CPU run keeps the per-plan `logits_buf`.
    let logits_out_buf: &dyn Buffer = if use_ping {
        sc_ping.as_ref().expect("allocated above")[*sc_ping_write].as_ref()
    } else {
        dcache
            .logits_buf
            .as_ref()
            .expect("non-ping path always allocates logits_buf")
            .as_ref()
    };
    db.bind(
        dcache.dh.logits.expect("denoise build has logits"),
        logits_out_buf,
    );
    if let Some(eb) = eb {
        let ebuf = eb_bufs.as_ref().expect("ensured present above");
        db.bind(eb.draws, ebuf.draws.as_ref());
        // The host path reads argmax from slot 0; a device step writes the slot it owns, so the
        // next step's kernel can still read the previous one's.
        db.bind(
            eb.argmax,
            ebuf.argmax[device.map_or(0, |d| d.step % 2)].as_ref(),
        );
        db.bind(eb.entropy, ebuf.entropy.as_ref());
        db.bind(eb.sampled, ebuf.sampled.as_ref());
        if let (Some(handle), Some(buf)) = (eb.max, ebuf.max.as_ref()) {
            db.bind(handle, buf.as_ref());
        }
        if let (Some(handle), Some(buf)) = (eb.z, ebuf.z.as_ref()) {
            db.bind(handle, buf.as_ref());
        }
    }
    let t_exec0 = std::time::Instant::now();
    *written_end = (*written_end).max(p + cc);
    be.execute(dcache.plan.as_ref(), &db)?;
    if let Some(dev) = device {
        // The step's acceptance, the renoise choice, the canvas update and the stop test, in the
        // backend's kernel: the forward just wrote this step's argmax/entropy/sampled, and the
        // kernel reads them with the previous step's argmax (the other slot) and this step's
        // renoise, and writes the next canvas into the slot this step read its own from.
        let ebuf = eb_bufs
            .as_ref()
            .expect("a device step runs the reducer whose buffers these are");
        let slot = dev.step % 2;
        let prev = 1 - slot;
        be.canvas_step(
            &infr_core::eb_step::CanvasStepBufs {
                entropy: ebuf.entropy.as_ref(),
                argmax: ebuf.argmax[slot].as_ref(),
                sampled: ebuf.sampled.as_ref(),
                renoise: ebuf.renoise.as_ref(),
                prev_argmax: ebuf.argmax[prev].as_ref(),
                state_in: ebuf.state[prev].as_ref(),
                state_out: ebuf.state[slot].as_ref(),
                canvas_out: ebuf.canvas[prev].as_ref(),
                accepted: ebuf.accepted[slot].as_ref(),
            },
            &dev.params,
        )
        .map_err(|e| anyhow!("{e}"))?;
    }
    let exec_secs = t_exec0.elapsed().as_secs_f64();
    // The statistics belong to the logits this step just wrote into the ping slot. A step that
    // wrote no statistics (no reducer, or a backend whose sampler has no `max`/`Z` outputs) leaves
    // the slot's logits newer than any statistics, so forget them: the next fused
    // self-conditioning step then refuses rather than normalising these logits with an earlier
    // step's rows.
    if let Some(ebuf) = eb_bufs.as_mut() {
        let wrote_stats = eb.is_some_and(|h| h.max.is_some());
        ebuf.stats_temp_inv = wrote_stats.then_some(req.sample_temp_inv);
    }
    if let (Some(route_bufs), Some(tap)) = (&route_bufs, route) {
        route_bufs.download(be, tap, 0)?;
    }
    // Experimental sparse self-conditioning: read back the step's dropped probability mass (one
    // f32 per canvas row) and report its error bound — dropped mass × the largest embedding-row
    // norm, which bounds `||soft_sparse - soft_dense||` — every step the knob is on.
    if let Some(dropped_buf) = &dcache.dropped_buf {
        let mut dropped = vec![0f32; cc];
        be.download(dropped_buf.as_ref(), bytemuck::cast_slice_mut(&mut dropped))
            .map_err(|e| anyhow!("{e}"))?;
        let dropped_max = dropped.iter().copied().fold(0f32, f32::max);
        let row_norm_max = sc_sparse_emb
            .as_ref()
            .expect("ensured present above")
            .row_norm_max;
        let bound = dropped_max * row_norm_max;
        tracing::info!(
            "[diffusion denoise] exp_sparse_sc k={} dropped_max={dropped_max:.6} \
             bound={bound:.6}",
            infr_core::sparse_sc::sparse_sc_k(c.vocab)
        );
    }

    let t_dl0 = std::time::Instant::now();
    // The folded `Op::EbSample` already reduced THIS step's freshly written logits in the forward
    // submit; only the small `[cc]` outputs leave the device — see `EbReduced`'s doc. `req.u` is
    // `None` for CPU and for GPU callers that opt out. A device step downloads nothing: its
    // acceptance ran in `Backend::canvas_step` and its state is read from the session's buffers.
    let reduced_now = if device.is_some() {
        None
    } else if let Some(_eb) = eb {
        let ebuf = eb_bufs.as_ref().expect("ensured present above");
        let mut argmax = vec![0u32; cc];
        be.download(
            ebuf.argmax[0].as_ref(),
            bytemuck::cast_slice_mut(&mut argmax),
        )
        .map_err(|e| anyhow!("{e}"))?;
        let mut entropy = vec![0f32; cc];
        be.download(
            ebuf.entropy.as_ref(),
            bytemuck::cast_slice_mut(&mut entropy),
        )
        .map_err(|e| anyhow!("{e}"))?;
        let mut sampled = vec![0u32; cc];
        be.download(
            ebuf.sampled.as_ref(),
            bytemuck::cast_slice_mut(&mut sampled),
        )
        .map_err(|e| anyhow!("{e}"))?;
        Some(EbReduced {
            argmax,
            entropy,
            sampled,
        })
    } else {
        None
    };
    if reduced_now.is_none() && device.is_none() {
        req.out_logits.resize(cc * c.vocab, 0.0);
        be.download(logits_out_buf, bytemuck::cast_slice_mut(req.out_logits))
            .map_err(|e| anyhow!("{e}"))?;
    }
    *req.reduced = reduced_now;
    let dl_secs = t_dl0.elapsed().as_secs_f64();
    // Vulkan & Metal: flip which ping slot is "write" vs "read" for the NEXT call — this call's
    // output (reduced on GPU via `Op::EbSample` or downloaded above) becomes the next call's
    // self-conditioning input, already GPU-resident (see `sc_ping`'s doc).
    if use_ping {
        *sc_ping_write = 1 - *sc_ping_write;
        *sc_ping_valid = true;
    }
    if time_diffusion {
        tracing::info!(
            "[diffusion denoise] sc={sc_secs:.3}s build={build_secs:.3}s exec={exec_secs:.3}s dl={dl_secs:.3}s total={:.3}s",
            sc_secs + build_secs + exec_secs + dl_secs,
        );
    }
    // `cached`/`start` were left untouched by the caller (the canvas isn't part of the
    // prompt/gen token stream) — the prompt-KV rows 0..P stay exactly as the prior prefill call
    // left them, so the NEXT denoise call (same or different canvas) re-overwrites rows P..P+C
    // again, and a later real prefill still resumes from P.
    Ok((
        Vec::new(),
        GenStats {
            n_prompt: 0,
            prompt_secs: sc_secs + build_secs + exec_secs + dl_secs,
            n_gen: 0,
            decode_secs: 0.0,
            n_cached: 0,
            ctx_full: false,
            natural_stop: false,
            grammar_stuck: false,
            n_chained: 0,
            decode_chain_allowed: None,
        },
    ))
}

/// Files the step's dispatches under [`Phase::Denoise`] while it lives, and leaves the backend in
/// [`Phase::Decode`], where the prefill before a denoise left it, however the step ends.
struct DenoisePhase<'a>(&'a dyn Backend);

impl<'a> DenoisePhase<'a> {
    fn enter(be: &'a dyn Backend) -> Self {
        be.op_phase(Phase::Denoise);
        Self(be)
    }
}

impl Drop for DenoisePhase<'_> {
    fn drop(&mut self) {
        self.0.op_phase(Phase::Decode);
    }
}

/// The host side of one step's graph inputs.
struct CanvasInputs {
    /// `[cc, n_embd]` canvas rows, empty on the device session start.
    hidden: Vec<f32>,
}

/// Embed the canvas, and prepare or (on the host path) apply the self-conditioning. With
/// `device_start` the graph gathers the canvas rows from the resident table
/// (`Op::EmbedGather`), so no row is gathered here and the host f32 table stays unmaterialized.
fn canvas_inputs(
    cx: &mut DenoiseCtx<'_, '_, '_>,
    mode: ScMode,
    sparse_sc: bool,
    device_start: bool,
) -> AResult<CanvasInputs> {
    let (gpu_sc, dyn_sc) = (mode.in_graph(), mode.dyn_sc());
    let DenoiseCtx {
        c,
        g,
        token_embd,
        ref req,
        ne,
        ..
    } = *cx;
    let self_cond_w = &mut *cx.self_cond_w;
    let canvas = req.canvas_tokens;
    let cc = canvas.len();
    // 1. Canvas embedding: e = embed(tok)·√n_embd. diffusion-gemma is always gemma-family, so
    // `embed_scale` is always √n_embd — computed locally (the "── drive ──" section of
    // `decode.rs` defines its own copy for the ordinary decode loop, which a denoise call never
    // reaches). On the gpu_sc path this is ALL of `hidden_host` — the SC add + weightless norm
    // run IN-GRAPH instead (see `build_graph`'s SC subgraph); on CPU
    // it's completed below on the host.
    let embed_scale = c.embed_scale();
    let mut hidden_host: Vec<f32> = Vec::with_capacity(cc * ne);
    // The host gather → materialize the table. On the device session start neither happens: the
    // denoise graph gathers the rows from the resident table, so the host f32 table is never
    // built.
    let token_embd = if device_start {
        None
    } else {
        let table = token_embd.get()?;
        for &tok in canvas {
            let base = tok as usize * ne;
            hidden_host.extend(table[base..base + ne].iter().map(|&x| x * embed_scale));
        }
        Some(table)
    };
    if let Some(sc_logits) = req.sc_logits.slice() {
        // On the GPU `dyn_sc` ping path (Vulkan & Metal) with `ScLogits::Kept` the VALUES here are
        // never read (the previous step's raw logits are already GPU-resident in `sc_ping` — see
        // `ScMode::Ping`), so `sc_logits` may be a placeholder slice when the GPU reducer
        // produced the previous step's outcome. Enforce the exact shape whenever the slice is
        // actually read: on the host path, or on the ping path with `ScLogits::Supplied`.
        let needs_shape = !dyn_sc || matches!(req.sc_logits, ScLogits::Supplied(_));
        if needs_shape && sc_logits.len() != cc * c.vocab {
            return Err(anyhow!(
                "denoise: sc_logits length {} != {cc}*{} (canvas rows * vocab)",
                sc_logits.len(),
                c.vocab
            ));
        }
        if !gpu_sc {
            // The host path (CPU only). Dequantize the self-cond MLP weights ONCE per session,
            // not once per call, unless `prepare_denoise` already did.
            let table = token_embd.expect("the host self-conditioning path gathers from the table");
            if self_cond_w.is_none() {
                *self_cond_w = Some(std::sync::Arc::new(SelfCondWeights::load(g, table)?));
            }
            let scw = self_cond_w.as_ref().expect("just populated above");
            let sparse_k = sparse_sc.then(|| infr_core::sparse_sc::sparse_sc_k(c.vocab));
            let (sc_sig, dropped_max) =
                diffusion_self_cond(scw, c, sc_logits, req.temp_inv, cc, sparse_k)?;
            if sparse_sc {
                let bound = dropped_max * scw.row_norm_max;
                tracing::info!(
                    "[diffusion denoise] exp_sparse_sc k={} dropped_max={dropped_max:.6} \
                     bound={bound:.6}",
                    infr_core::sparse_sc::sparse_sc_k(c.vocab)
                );
            }
            for (h, s) in hidden_host.iter_mut().zip(sc_sig.iter()) {
                *h += s;
            }
        }
    }
    if !gpu_sc {
        // Host weightless canvas-embed norm (CPU only — the gpu_sc path applies this IN-GRAPH for
        // both the sc-on and no-sc plans, see `build_graph`).
        for row in hidden_host.chunks_mut(ne) {
            let ms: f32 = row.iter().map(|&x| x * x).sum::<f32>() / ne as f32;
            let inv = 1.0 / (ms + c.rms_eps).sqrt();
            for v in row.iter_mut() {
                *v *= inv;
            }
        }
    }
    Ok(CanvasInputs {
        hidden: hidden_host,
    })
}

/// Build and compile the denoise graph of a `cc`-row canvas at the call's prompt length, and
/// allocate the buffers it keeps. `device_start` builds the graph to gather the canvas rows on
/// the device (`use_ids`: `Op::EmbedGather` from the resident `token_embd` table) instead of
/// uploading the host-gathered rows into `hidden`.
fn build_denoise_plan(
    cx: &DenoiseCtx<'_, '_, '_>,
    mode: ScMode,
    cc: usize,
    reducer: bool,
    sparse_sc: bool,
    device_start: bool,
) -> AResult<DenoisePlan> {
    let (use_ping, dyn_sc) = (mode.use_ping(), mode.dyn_sc());
    let DenoiseCtx {
        be,
        c,
        denoise_p: p,
        ne,
        build,
        ..
    } = *cx;
    // 2/3/4. Per-layer forward: the decoder-scalar / Canvas-mask denoise variant of
    // `build_graph`; 5. logits over ALL C rows (logits_rows = cc). With `reducer`, the
    // entropy-bound sampler op is folded in after the LM head (same submit). A backend that
    // writes the row max/Z outputs declares the optional stats outputs; one that does not
    // leaves them absent.
    let eb_stats = reducer && be.eb_sample_stats();
    // The fused self-conditioning softmax (one `Op::SoftmaxLinear`, normalised by this plan's
    // `Op::EbSample` row max and Z) needs those two outputs, a dense (not sparse) SC subgraph and
    // a backend that fuses the softmax into the `sc_embT` GEMM for this shape.
    let sc_fused =
        mode.plan_sc() && !sparse_sc && eb_stats && be.sc_softmax_linear(cc, c.vocab, ne);
    // `eb_stats` and `sc_fused` are separate on purpose. A backend whose sampler writes the row
    // statistics but does not fuse the self-conditioning softmax into its `sc_embT` GEMM (Metal
    // today: `eb_sample_stats()` true, `sc_softmax_linear` false) declares and writes
    // `dst_max`/`dst_z` — its sampler kernel computes `m` and `Z` as part of its reduction — while
    // the plan keeps the split `Op::Softmax` + `Op::Linear` and nothing reads the buffers yet; they
    // are in place for that backend's fused-softmax port. No plan holds an `Op::SoftmaxLinear`
    // the backend did not answer `sc_softmax_linear` true for.
    let (dg, dh) = build_graph(
        build,
        BuildArgs {
            batch: cc,
            start_pos: p,
            logits_rows: cc,
            denoise: true,
            gpu_sc: mode.graph_sc(),
            dyn_sc_scale: dyn_sc,
            h_rows: 0, // diffusion-gemma denoise never taps hidden states
            h_embed: false,
            gpu_argmax: false, // denoise samples via the EB reducer, not Op::Argmax
            gpu_sample: false, // same
            gpu_penalties: false, // same
            copy_logits_to_host: false, // denoise binds sc_ping or direct Readback directly
            // The device session start gathers the canvas rows from the resident `token_embd`
            // table (`Op::EmbedGather`, scale == √n_embd); every other path uploads the
            // host-gathered rows into `hidden`.
            use_ids: device_start,
            replay_only: false,
            mtp_verify: false, // DG denoise is never an MTP-verify batch
            span: None,        // the whole model in one graph
            layer_taps: Vec::new(),
            shared_kv_tap: Vec::new(),
            eb_sample: reducer,
            eb_stats,
            sparse_sc,
            sc_fused,
        },
    );
    let plan = be.compile(&dg).map_err(|e| anyhow!("{e}"))?;
    // `hidden` holds the host-gathered canvas rows on every path but the device session start,
    // where the graph gathers them from the resident table and only the token ids are uploaded.
    let hidden_buf = if device_start {
        None
    } else {
        Some(
            be.alloc(cc * ne * 4, BufferUsage::Staging)
                .map_err(|e| anyhow!("{e}"))?,
        )
    };
    let ids_buf = if device_start {
        Some(
            be.alloc(cc * 4, BufferUsage::Staging)
                .map_err(|e| anyhow!("{e}"))?,
        )
    } else {
        None
    };
    let pos_buf = be
        .alloc(cc * 4, BufferUsage::Staging)
        .map_err(|e| anyhow!("{e}"))?;
    // With the ping pair (Vulkan & Metal) the output lives in the session-level `sc_ping` instead
    // (see its doc) — no per-plan logits_buf to allocate. A plain CPU run keeps the per-plan buffer.
    let logits_buf = if use_ping {
        None
    } else {
        Some(
            be.alloc(cc * c.vocab * 4, BufferUsage::Readback)
                .map_err(|e| anyhow!("{e}"))?,
        )
    };
    // The sparse SC plan writes one dropped-mass value per canvas row (read back each step to
    // report the error bound); the dense and no-SC plans have no such output.
    let dropped_buf = if mode.plan_sc() && sparse_sc {
        Some(
            be.alloc(cc * 4, BufferUsage::Readback)
                .map_err(|e| anyhow!("{e}"))?,
        )
    } else {
        None
    };
    Ok(DenoisePlan {
        plan,
        dh,
        hidden_buf,
        ids_buf,
        pos_buf,
        logits_buf,
        dropped_buf,
    })
}

/// Whether DiffusionGemma's entropy-bound step loop runs on the device
/// ([`crate::diffusion::DeviceBlock`]): the experimental knob `kernels.exp_device_step_loop`
/// ([`Config`]'s doc, off by default: the loop measured net ~0 on a full-schedule bench and a
/// wasted speculative step on an early-stopping block) AND everything the loop needs without a
/// host round trip —
///
/// - the denoise plan gathers the canvas rows from the resident `token_embd` table (the device
///   session start — the loop's canvas never crosses the bus: the step kernel writes the next one
///   into the buffer the next step's `Op::EmbedGather` reads), so the in-graph SC path, the dense
///   (not sparse) SC and a device-resident table whose dtype the backend can transpose are all
///   required;
/// - the backend's canvas-step kernel takes a `rows`-row canvas
///   ([`Backend::device_canvas_step`]), which is where the f64 entropy bound lives.
///
/// The caller also checks that its session hands the step's draws to the reducer: a session that
/// reduces on the host (the CPU's) has no `Op::EbSample` outputs for the kernel to read.
pub(in crate::seam) fn device_step_loop(
    be: &dyn Backend,
    c: &Config,
    ec: &EngineConfig,
    g: &Gguf,
    rows: usize,
) -> bool {
    let in_graph_sc = super::denoise_sc::sc_mode(be, true).in_graph();
    let sparse_sc = ec.kernels.exp_sparse_sc;
    let gpu_embed = super::setup::gpu_embed_active(c, ec, g, be.capabilities().embed_gather);
    // The resident table's dtype is what `Backend::embed_transpose` is asked about.
    use infr_core::WeightSource as _;
    let table = g
        .tensors()
        .iter()
        .find(|t| t.name == "token_embd.weight")
        .map(|t| t.dtype);
    ec.kernels.exp_device_step_loop
        && be.device_canvas_step(rows)
        && in_graph_sc
        && !sparse_sc
        && gpu_embed
        && table.is_some_and(|dtype| be.embed_transpose(dtype, c.n_embd, c.vocab))
}
