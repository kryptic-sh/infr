//! Speculative VERIFY: one batched forward over the un-cached suffix, the LM head on every row.
use super::build::{BuildArgs, BuildCx, build_graph};
use super::{SessionBufs, bind_layer_io, upload_step_inputs};
use crate::seam::{LayerTaps, SharedKvLayerData, SharedKvTap, TokenEmbd};
use crate::{Config, EngineConfig, GenStats, PerLayerEmbd};
use anyhow::{Result as AResult, anyhow, bail};
use infr_core::backend::{Backend, Bindings, BufferUsage, Capabilities};
use infr_core::tensor::DType;

/// What the speculative-VERIFY forward reads of the call and writes: the rows' outputs, the slot's
/// high-water mark and the token list it now holds.
pub(super) struct VerifyCtx<'a> {
    pub(super) be: &'a dyn Backend,
    pub(super) c: &'a Config,
    pub(super) ec: &'a EngineConfig,
    pub(super) caps: &'a Capabilities,
    pub(super) token_embd: TokenEmbd<'a>,
    pub(super) d2t: Option<&'a [i64]>,
    pub(super) ple: Option<&'a PerLayerEmbd>,
    pub(super) prompt: &'a [u32],
    pub(super) start: usize,
    pub(super) ne: usize,
    pub(super) constraint: Option<&'a mut crate::grammar::Constraint>,
    pub(super) out_logits: &'a mut Vec<f32>,
    pub(super) verify_ids: Option<&'a mut Vec<u32>>,
    pub(super) h_out: Option<&'a mut Vec<f32>>,
    pub(super) layer_taps: Option<LayerTaps<'a>>,
    pub(super) shared_kv_tap: Option<SharedKvTap<'a>>,
    pub(super) bufs: SessionBufs<'a>,
    pub(super) cached: &'a mut Vec<u32>,
    pub(super) written_end: &'a mut usize,
    pub(super) build: &'a BuildCx<'a>,
}

/// Run the speculative-VERIFY forward; it generates nothing.
pub(super) fn verify_forward(cx: VerifyCtx<'_>) -> AResult<(Vec<u32>, GenStats)> {
    let VerifyCtx {
        be,
        c,
        ec,
        caps,
        token_embd,
        d2t,
        ple,
        prompt,
        start,
        ne,
        constraint,
        out_logits,
        verify_ids,
        mut h_out,
        mut layer_taps,
        mut shared_kv_tap,
        bufs,
        cached,
        written_end,
        build,
    } = cx;
    // Gemma E2B's per-layer embeddings have their own prefill and decode paths and no verify
    // branch. MoE layers run here as any other layer (`Op::MoeFfn` at `rows = m` is the same op
    // prefill dispatches) for ONE arch, `qwen35moe`; every other MoE arch keeps the refusal this
    // guard used to give all of them (their verify path is unaudited, and DeepSeek V4's rings
    // cannot rewind under verify's prefix-diff state contract, `docs/models/deepseek-v4.md`).
    // The widened gate reaches EVERY verify caller — `SeamModel::verify_dense_*` /
    // `verify_rows_cpu_with_h`, `SpecChat`'s `target.verify_suffix` (`--draft`, `--spec-ngram`,
    // the specialized drafters) — not only the MTP loop; only the MTP arm has actually been run
    // against a `qwen35moe` target (`docs/models/mtp.md`, "Validation").
    if ple.is_some() {
        return Err(anyhow!(
            "speculative verify: gemma E2B models are not supported"
        ));
    }
    if c.moe.is_some() && !c.qwen35_moe {
        return Err(anyhow!(
            "speculative verify: MoE models other than qwen35moe are not supported"
        ));
    }
    let vf_scale = if c.dflash && build.has_tok_norm {
        1.0
    } else {
        c.embed_scale()
    };
    let out_vocab = c.effective_output_vocab();
    let m = prompt.len() - start;
    // A MoE verify batch is ONE `Op::MoeFfn` at `m` rows. Where this run's placement pins the
    // small-m expert row cap (`moe_small_m_chunk_cap`, Vulkan only: expert widths that fail
    // `moe_expert_gemm_widths_ok`, or a backend serving the model's chunks from no batched expert
    // GEMM — neither the packed int8 arm nor the batched fp32 K-quant one), every prefill chunk is
    // held under `infr_core::tensor::MOE_SMALL_M_CHUNK_MAX_ROWS` for it — the top of the range the
    // small-m path was measured at, past which it hangs the GPU. This
    // forward is not chunked (the MTP prime feeds the whole un-cached prompt as one batch), so a
    // batch past the cap is refused by name rather than scheduled at that height. A run with no
    // cap (a batched expert arm, CPU, Metal) passes. The guard keys on the pinned cap and not on
    // the `MOE_MMQ_DTYPES` dtype scan: a model whose banks all fall outside that set pins no cap
    // and fails loudly in the adapter's batched arm instead — `docs/backlog/mtp-moe-verify-chunking.md`.
    if let Some(cap) = crate::seam::moe_chunk_cap()
        && m > cap
    {
        return Err(anyhow!(
            "speculative verify: this model's Vulkan expert path is capped at {cap} rows per \
             forward (the small-m MoE path, `MOE_SMALL_M_CHUNK_MAX_ROWS`), and this verify \
             batch is {m} rows — chunked MoE verify is not built, so a prompt of at most {} \
             tokens primes under MTP here; use a shorter prompt, or a quant/device that takes \
             the batched MoE expert arm (see docs/models/mtp.md)",
            cap + 1,
        ));
    }
    let mut vf_hidden: Vec<f32> = Vec::with_capacity(m * ne);
    let token_embd = token_embd.get()?; // host embed gather → materialize the table
    for &tok in &prompt[start..] {
        let base = tok as usize * ne;
        vf_hidden.extend(token_embd[base..base + ne].iter().map(|&x| x * vf_scale));
    }
    let vf_positions: Vec<i32> = (start as i32..(start + m) as i32).collect();
    let vf_hidden_buf = be
        .alloc(m * ne * 4, BufferUsage::Staging)
        .map_err(|e| anyhow!("{e}"))?;
    let vf_pos_buf = be
        .alloc(m * 4, BufferUsage::Staging)
        .map_err(|e| anyhow!("{e}"))?;
    // Written directly: `m` is the whole history on a full reprefill, and no reserve prices a
    // device buffer that size. Bounded device-side staging is in the backlog.
    let vf_logits = crate::seam::logits::HostLogits::direct(be, m * out_vocab * 4)?;
    be.upload(vf_hidden_buf.as_ref(), bytemuck::cast_slice(&vf_hidden))
        .map_err(|e| anyhow!("{e}"))?;
    be.upload(vf_pos_buf.as_ref(), bytemuck::cast_slice(&vf_positions))
        .map_err(|e| anyhow!("{e}"))?;
    // MTP h-tap (issue #33): VERIFY already runs the LM head on every one of the `m` rows —
    // exactly the rows the MTP catch-up driver needs `h` for (docs/models/mtp.md's `process()`).
    // `h_tap` piggybacks on the SAME graph/execute, just an extra Output + download.
    let want_h = h_out.is_some();
    // MTP profiling (issue #33, INFR_PROF_STAGES=1): split VERIFY's own wall time into
    // graph-build / plan-compile / execute / download, and report `m` (the rows actually
    // reprocessed) + whether this call is a FULL reprefill (`start == 0` with a nonempty
    // history behind it, i.e. the qwen35 no-rewind fallback fired) vs the cheap incremental
    // suffix-only path. This is the number the MTP perf pass profiles before touching any
    // code — see mtp.rs's `generate_mtp_spec_vulkan_timed` doc on the no-rewind cost.
    let time_verify = ec.prof.stages;
    let full_reprefill = start == 0 && m > 1;
    // GPU-resident verify accept (issue #31): per-row Op::Argmax appended to the
    // batched forward — m u32 ids read back instead of the m×vocab f32 logits. Host-logits
    // fallback: grammar constraints (`mskr` needs full logits), backends without the
    // multi-row kernel (Metal), and the A/B escapes (INFR_GPU_ARGMAX=0 covers all device
    // argmax; INFR_GPU_MTP_ACCEPT=0 narrows to just this path).
    let gpu_verify_ids = verify_ids.is_some()
        && d2t.is_none()
        && constraint.is_none()
        && caps.argmax_rows
        && ec.spec.gpu_argmax
        && ec.spec.gpu_mtp_accept;
    let tap_layers: Vec<usize> = match layer_taps.as_ref() {
        Some(lt) => {
            let mut out = Vec::with_capacity(lt.layers.len());
            for &l in lt.layers {
                let idx = l as usize;
                if idx >= c.n_layer {
                    bail!(
                        "layer_taps: target layer index {l} out of range for target n_layer={}",
                        c.n_layer
                    );
                }
                out.push(idx);
            }
            out
        }
        None => Vec::new(),
    };
    let kv_tap_layers: Vec<usize> = match shared_kv_tap.as_ref() {
        Some(kv) => {
            let mut out = Vec::with_capacity(kv.layers.len());
            for &l in kv.layers {
                if l >= c.n_layer {
                    bail!(
                        "shared_kv_tap: target layer index {l} out of range for target n_layer={}",
                        c.n_layer
                    );
                }
                if !out.contains(&l) {
                    out.push(l);
                }
            }
            out
        }
        None => Vec::new(),
    };
    let t_vbuild0 = std::time::Instant::now();
    let (vg, vh) = build_graph(
        build,
        BuildArgs {
            batch: m,
            start_pos: start,
            logits_rows: m,
            denoise: false,
            gpu_sc: None,
            dyn_sc_scale: false,
            h_rows: if want_h { m } else { 0 },
            h_embed: false,
            gpu_argmax: gpu_verify_ids,
            gpu_sample: false,
            gpu_penalties: false,
            copy_logits_to_host: false, // verify uses HostLogits::direct
            use_ids: false,
            replay_only: false,
            mtp_verify: true, // this IS the speculative-VERIFY batched forward
            span: None,       // the whole model in one graph
            layer_taps: tap_layers.clone(),
            shared_kv_tap: kv_tap_layers,
            eb_sample: false,
            eb_stats: false,
            sparse_sc: false,
            sc_fused: false,
        },
    );
    let vbuild_secs = t_vbuild0.elapsed().as_secs_f64();
    let t_vcompile0 = std::time::Instant::now();
    let vplan = be.compile(&vg).map_err(|e| anyhow!("{e}"))?;
    let vcompile_secs = t_vcompile0.elapsed().as_secs_f64();
    let vf_h_buf = if want_h {
        Some(
            be.alloc(m * ne * 4, BufferUsage::Readback)
                .map_err(|e| anyhow!("{e}"))?,
        )
    } else {
        None
    };
    let step_bufs = upload_step_inputs(be, &vh)?;
    let mut vb = Bindings::new();
    vb.bind(vh.hidden, vf_hidden_buf.as_ref());
    vb.bind(vh.positions, vf_pos_buf.as_ref());
    bind_layer_io(&mut vb, &vh, 0..c.n_layer, &bufs, &step_bufs[..]);
    vb.bind(
        vh.logits.expect("verify build has logits"),
        vf_logits.target(),
    );
    // The m-slot id output (gpu_verify_ids builds only) — 4 bytes/row readback.
    let vf_ids_buf = if gpu_verify_ids {
        Some(
            be.alloc(m * 4, BufferUsage::Readback)
                .map_err(|e| anyhow!("{e}"))?,
        )
    } else {
        None
    };
    if let (Some(tid), Some(ib)) = (vh.tok_id, &vf_ids_buf) {
        vb.bind(tid, ib.as_ref());
    }
    if let (Some(ho), Some(hb)) = (vh.h_out, &vf_h_buf) {
        vb.bind(ho, hb.as_ref());
    }
    let vf_layer_taps_buf = if vh.layer_taps_out.is_some() {
        Some(
            be.alloc(
                (m * tap_layers.len() * ne * 4).max(4),
                BufferUsage::Readback,
            )
            .map_err(|e| anyhow!("{e}"))?,
        )
    } else {
        None
    };
    if let (Some(lt_id), Some(lt_buf)) = (vh.layer_taps_out, &vf_layer_taps_buf) {
        vb.bind(lt_id, lt_buf.as_ref());
    }
    let mut vf_shared_kv_bufs = Vec::with_capacity(vh.shared_kv_out.len());
    for h in &vh.shared_kv_out {
        // CPU and Metal write `Output` tensors out as f32 values regardless of declared dtype
        // (Metal runs `copy_strided_f32` into f32 activation/output buffers), whereas Vulkan writes
        // `DType::F16` outputs packed as f16.
        let k_is_f16_buf = match h.k_dtype {
            DType::F16 => be.name() == "vulkan",
            DType::F32 => false,
            other => bail!("shared_kv_tap: unsupported K dtype {other:?}"),
        };
        let k_bytes = if k_is_f16_buf {
            (m * h.kvrow * 2).max(2)
        } else {
            (m * h.kvrow * 4).max(4)
        };
        let v_bytes = (m * h.kvrow * 4).max(4);
        let kb = be
            .alloc(k_bytes, BufferUsage::Readback)
            .map_err(|e| anyhow!("{e}"))?;
        let vb_buf = be
            .alloc(v_bytes, BufferUsage::Readback)
            .map_err(|e| anyhow!("{e}"))?;
        vf_shared_kv_bufs.push((kb, vb_buf, k_is_f16_buf));
    }
    for (h, (kb, vb_buf, _)) in vh.shared_kv_out.iter().zip(&vf_shared_kv_bufs) {
        vb.bind(h.k, kb.as_ref());
        vb.bind(h.v, vb_buf.as_ref());
    }
    let t0 = std::time::Instant::now();
    *written_end = (*written_end).max(start + m);
    be.execute(vplan.as_ref(), &vb)?;
    let vexec_secs = t0.elapsed().as_secs_f64();
    let t_vdl0 = std::time::Instant::now();
    if let (Some(out_ids), Some(ib)) = (verify_ids, &vf_ids_buf) {
        // GPU accept path: m u32 ids down, the m×vocab logits stay in VRAM (`out_logits`
        // deliberately left EMPTY — the caller keys the fallback off that).
        out_ids.resize(m, 0);
        be.download(ib.as_ref(), bytemuck::cast_slice_mut(out_ids))
            .map_err(|e| anyhow!("{e}"))?;
    } else if let Some(d2t) = d2t {
        let mut raw = vec![0.0f32; m * out_vocab];
        vf_logits.read(be, &mut raw)?;
        *out_logits = super::scatter_d2t_logits(&raw, d2t, c.vocab, m);
    } else if out_vocab < c.vocab {
        let mut raw = vec![0.0f32; m * out_vocab];
        vf_logits.read(be, &mut raw)?;
        out_logits.resize(m * c.vocab, 0.0);
        super::pad_neg_inf_logits(&raw, out_logits, out_vocab, c.vocab, m);
    } else {
        out_logits.resize(m * c.vocab, 0.0);
        vf_logits.read(be, out_logits)?;
    }
    if let (Some(out), Some(hb)) = (h_out.take(), &vf_h_buf) {
        out.resize(m * ne, 0.0);
        be.download(hb.as_ref(), bytemuck::cast_slice_mut(out))
            .map_err(|e| anyhow!("{e}"))?;
    }
    if let (Some(lt), Some(lt_buf)) = (layer_taps.take(), &vf_layer_taps_buf) {
        lt.out.resize(m * tap_layers.len() * ne, 0.0);
        be.download(lt_buf.as_ref(), bytemuck::cast_slice_mut(lt.out))
            .map_err(|e| anyhow!("{e}"))?;
    }
    if let Some(kv_tap) = shared_kv_tap.take() {
        kv_tap.out.clear();
        kv_tap.out.reserve(vh.shared_kv_out.len());
        for (h, (kb, vb_buf, k_is_f16_buf)) in vh.shared_kv_out.iter().zip(&vf_shared_kv_bufs) {
            let n_elems = m * h.kvrow;
            let k = if *k_is_f16_buf {
                let mut raw = vec![0u16; n_elems];
                be.download(kb.as_ref(), bytemuck::cast_slice_mut(&mut raw))
                    .map_err(|e| anyhow!("{e}"))?;
                raw.into_iter()
                    .map(|bits| half::f16::from_bits(bits).to_f32())
                    .collect()
            } else {
                let mut vals = vec![0.0f32; n_elems];
                be.download(kb.as_ref(), bytemuck::cast_slice_mut(&mut vals))
                    .map_err(|e| anyhow!("{e}"))?;
                vals
            };
            let mut v = vec![0.0f32; n_elems];
            be.download(vb_buf.as_ref(), bytemuck::cast_slice_mut(&mut v))
                .map_err(|e| anyhow!("{e}"))?;
            kv_tap.out.push(SharedKvLayerData {
                layer: h.layer,
                k,
                v,
            });
        }
    }
    let vdl_secs = t_vdl0.elapsed().as_secs_f64();
    if time_verify {
        tracing::info!(
            "[mtp verify] m={m} start={start} full_reprefill={full_reprefill} \
             build={:.1}ms compile={:.1}ms exec={:.1}ms dl={:.1}ms total={:.1}ms",
            vbuild_secs * 1e3,
            vcompile_secs * 1e3,
            vexec_secs * 1e3,
            vdl_secs * 1e3,
            (vbuild_secs + vcompile_secs + vexec_secs + vdl_secs) * 1e3,
        );
    }
    // `cached` held `prompt[..start]` (or nothing, for qwen35 — see the clear after the
    // truncate in `slot_start::settle_start`); either way it now holds the whole prompt.
    cached.clear();
    cached.extend_from_slice(prompt);
    Ok((
        Vec::new(),
        GenStats {
            n_prompt: m,
            prompt_secs: t0.elapsed().as_secs_f64(),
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
