//! The one-forward `verify_*` and persistent-session speculative verify/prefill entries, per
//! backend.

use super::*;

/// What intermediate target tensors a speculative drafter wants extracted during target prefill
/// and verify forwards.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TargetTapSpec {
    /// Target layer indices whose post-layer residual `[m, n_embd]` should be concatenated into
    /// `[m, layer_taps.len() * n_embd]` (for `eagle3` and `dflash`).
    pub layer_taps: Vec<u32>,
    /// Whether to capture the target's post-`output_norm` hidden state `[m, n_embd]` (for
    /// `gemma4-assistant`).
    pub want_h: bool,
    /// Target layer indices whose post-RoPE/post-norm K and V rows should be exported (for
    /// `gemma4-assistant`).
    pub shared_kv_layers: Vec<usize>,
}

impl TargetTapSpec {
    /// True when no intermediate target tensors are requested (zero-overhead path).
    pub fn is_empty(&self) -> bool {
        self.layer_taps.is_empty() && !self.want_h && self.shared_kv_layers.is_empty()
    }
}

/// Target intermediate tensors captured during one target prefill or verify forward.
#[derive(Clone, Debug, Default)]
pub struct TargetTaps {
    /// Starting sequence position of the `rows` captured rows.
    pub start_pos: usize,
    /// Number of captured rows `m`.
    pub rows: usize,
    /// Concatenated post-layer residuals `[rows * layer_taps.len() * n_embd]`.
    pub layer_taps: Vec<f32>,
    /// Post-`output_norm` hidden states `[rows * n_embd]`.
    pub h_out: Vec<f32>,
    /// Exported post-RoPE/post-norm K and V rows per requested target layer.
    pub shared_kv: Vec<SharedKvLayerData>,
}

/// Output of a persistent-session speculative VERIFY forward.
///
/// When `want_ids` was requested and the backend supports GPU-resident multi-row argmax
/// (`Capabilities::argmax_rows`), `ids` holds the `m` greedy token ids and `logits` is left empty.
/// Otherwise `logits` holds the `[m * vocab]` raw logits and `ids` is left empty.
pub struct VerifyOutput {
    pub logits: Vec<f32>,
    pub ids: Vec<u32>,
    pub exec_secs: f64,
    pub taps: TargetTaps,
}

/// Persistent-session speculative VERIFY on the CPU seam: one batched forward of `tokens`'
/// un-cached suffix with the LM head on every suffix row. Leaves `state`'s KV + `cached` covering
/// all of `tokens`.
#[expect(
    clippy::too_many_arguments,
    reason = "each argument is a separate input of the run"
)]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn verify_dense_cpu_session(
    res: &mut CpuResident,
    g: &Gguf,
    cfg: &Config,
    ec: &EngineConfig,
    token_embd: TokenEmbd<'_>,
    ple: Option<&PerLayerEmbd>,
    tokens: &[u32],
    state: &mut Option<SeamKv>,
    want_ctx: usize,
    want_ids: bool,
    req: Option<&crate::sampling::RequestCtx>,
) -> AResult<VerifyOutput> {
    verify_dense_cpu_session_with_taps(
        res,
        g,
        cfg,
        ec,
        token_embd,
        ple,
        tokens,
        state,
        want_ctx,
        want_ids,
        &TargetTapSpec::default(),
        req,
    )
}

/// [`verify_dense_cpu_session`] with optional multi-layer residual, post-norm hidden, and
/// shared-KV tap extraction for specialized drafters.
#[expect(
    clippy::too_many_arguments,
    reason = "each argument is a separate input of the run"
)]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn verify_dense_cpu_session_with_taps(
    res: &mut CpuResident,
    g: &Gguf,
    cfg: &Config,
    ec: &EngineConfig,
    token_embd: TokenEmbd<'_>,
    ple: Option<&PerLayerEmbd>,
    tokens: &[u32],
    state: &mut Option<SeamKv>,
    want_ctx: usize,
    want_ids: bool,
    tap_spec: &TargetTapSpec,
    req: Option<&crate::sampling::RequestCtx>,
) -> AResult<VerifyOutput> {
    let mut logits = Vec::new();
    let mut ids = Vec::new();
    let mut h_out = Vec::new();
    let mut layer_taps = Vec::new();
    let mut shared_kv = Vec::new();
    let out = {
        let bind = cpu_bind_with(
            &res.be,
            res.store.clone(),
            cfg.moe.as_ref().map(|m| m.n_expert),
        );
        runner::generate_dense_backend_bound(
            &res.be,
            &bind,
            g,
            cfg,
            ec,
            token_embd,
            ple,
            tokens,
            0,
            |_| {},
            state,
            want_ctx,
            ForwardJob {
                prebound: res.bound.as_ref(),
                verify: Some(&mut logits),
                verify_ids: want_ids.then_some(&mut ids),
                h_out: tap_spec.want_h.then_some(&mut h_out),
                layer_taps: (!tap_spec.layer_taps.is_empty()).then(|| LayerTaps {
                    layers: &tap_spec.layer_taps,
                    out: &mut layer_taps,
                }),
                shared_kv_tap: (!tap_spec.shared_kv_layers.is_empty()).then(|| SharedKvTap {
                    layers: &tap_spec.shared_kv_layers,
                    out: &mut shared_kv,
                }),
                req,
                ..Default::default()
            },
        )
    };
    match (&res.bound, &*state) {
        (None, _) => res.bound = state.as_ref().map(SeamKv::bound),
        (Some(b), Some(kv)) => debug_assert!(
            kv.shares(b),
            "verify bound its own weights beside the resident's"
        ),
        (Some(_), None) => {}
    }
    res.be.release_pool();
    if let Some(store) = &res.store {
        if let Err(e) = store.flush_trace() {
            tracing::warn!("[host pager] {e}");
        }
        if ec.paging.stats {
            report_host_paging(store);
        }
    }
    let (_, stats) = out?;
    let rows = if !ids.is_empty() {
        ids.len()
    } else {
        logits.len().checked_div(cfg.vocab).unwrap_or(0)
    };
    let start_pos = tokens.len().saturating_sub(rows);
    Ok(VerifyOutput {
        logits,
        ids,
        exec_secs: stats.prompt_secs,
        taps: TargetTaps {
            start_pos,
            rows,
            layer_taps,
            h_out,
            shared_kv,
        },
    })
}

/// Persistent-session single-step prefill on the CPU seam: prefills `tokens` and captures the
/// frontier row's raw logits without feeding the sampled token back (`cached == tokens`).
#[expect(
    clippy::too_many_arguments,
    reason = "each argument is a separate input of the run"
)]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn prefill_logits_cpu_session(
    res: &mut CpuResident,
    g: &Gguf,
    cfg: &Config,
    ec: &EngineConfig,
    token_embd: TokenEmbd<'_>,
    ple: Option<&PerLayerEmbd>,
    tokens: &[u32],
    state: &mut Option<SeamKv>,
    want_ctx: usize,
    req: Option<&crate::sampling::RequestCtx>,
) -> AResult<(Vec<f32>, GenStats)> {
    let mut logits = Vec::new();
    let out = {
        let bind = cpu_bind_with(
            &res.be,
            res.store.clone(),
            cfg.moe.as_ref().map(|m| m.n_expert),
        );
        runner::generate_dense_backend_bound(
            &res.be,
            &bind,
            g,
            cfg,
            ec,
            token_embd,
            ple,
            tokens,
            1,
            |_| {},
            state,
            want_ctx,
            ForwardJob {
                prebound: res.bound.as_ref(),
                logits_out: Some(&mut logits),
                req,
                ..Default::default()
            },
        )
    };
    match (&res.bound, &*state) {
        (None, _) => res.bound = state.as_ref().map(SeamKv::bound),
        (Some(b), Some(kv)) => debug_assert!(
            kv.shares(b),
            "prefill bound its own weights beside the resident's"
        ),
        (Some(_), None) => {}
    }
    res.be.release_pool();
    if let Some(store) = &res.store {
        if let Err(e) = store.flush_trace() {
            tracing::warn!("[host pager] {e}");
        }
        if ec.paging.stats {
            report_host_paging(store);
        }
    }
    let (_, stats) = out?;
    Ok((logits, stats))
}

/// Persistent-session speculative VERIFY on the Vulkan seam: one batched forward of `tokens`'
/// un-cached suffix with the LM head on every suffix row. Leaves `state`'s KV + `cached` covering
/// all of `tokens`.
#[cfg(not(target_os = "macos"))]
#[expect(
    clippy::too_many_arguments,
    reason = "each argument is a separate input of the run"
)]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn verify_dense_vulkan_session(
    vk: &infr_vulkan::VulkanBackend,
    g: &Gguf,
    cfg: &Config,
    ec: &EngineConfig,
    token_embd: TokenEmbd<'_>,
    ple: Option<&PerLayerEmbd>,
    tokens: &[u32],
    state: &mut Option<SeamKv>,
    want_ctx: usize,
    want_ids: bool,
    req: Option<&crate::sampling::RequestCtx>,
) -> AResult<VerifyOutput> {
    verify_dense_vulkan_session_with_taps(
        vk,
        g,
        cfg,
        ec,
        token_embd,
        ple,
        tokens,
        state,
        want_ctx,
        want_ids,
        &TargetTapSpec::default(),
        req,
    )
}

/// [`verify_dense_vulkan_session`] with optional multi-layer residual, post-norm hidden, and
/// shared-KV tap extraction for specialized drafters.
#[cfg(not(target_os = "macos"))]
#[expect(
    clippy::too_many_arguments,
    reason = "each argument is a separate input of the run"
)]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn verify_dense_vulkan_session_with_taps(
    vk: &infr_vulkan::VulkanBackend,
    g: &Gguf,
    cfg: &Config,
    ec: &EngineConfig,
    token_embd: TokenEmbd<'_>,
    ple: Option<&PerLayerEmbd>,
    tokens: &[u32],
    state: &mut Option<SeamKv>,
    want_ctx: usize,
    want_ids: bool,
    tap_spec: &TargetTapSpec,
    req: Option<&crate::sampling::RequestCtx>,
) -> AResult<VerifyOutput> {
    debug_assert_scope_for(vk);
    pin_model_chunk_cap(cfg, vk);
    let bind = if state.is_some() {
        warm_binder()
    } else {
        let _gp = req.and_then(|r| r.gate_pass());
        vulkan_moe_binder(vk, g, cfg, ec, true, want_ctx)?
    };
    let mut logits = Vec::new();
    let mut ids = Vec::new();
    let mut h_out = Vec::new();
    let mut layer_taps = Vec::new();
    let mut shared_kv = Vec::new();
    let (_, stats) = generate_dense_backend(
        vk,
        &*bind,
        g,
        cfg,
        ec,
        token_embd,
        ple,
        tokens,
        0,
        |_| {},
        state,
        want_ctx,
        ForwardJob {
            verify: Some(&mut logits),
            verify_ids: want_ids.then_some(&mut ids),
            h_out: tap_spec.want_h.then_some(&mut h_out),
            layer_taps: (!tap_spec.layer_taps.is_empty()).then(|| LayerTaps {
                layers: &tap_spec.layer_taps,
                out: &mut layer_taps,
            }),
            shared_kv_tap: (!tap_spec.shared_kv_layers.is_empty()).then(|| SharedKvTap {
                layers: &tap_spec.shared_kv_layers,
                out: &mut shared_kv,
            }),
            req,
            ..Default::default()
        },
    )?;
    vk.print_moe_pager_stats();
    vk.print_dense_pager_stats();
    let rows = if !ids.is_empty() {
        ids.len()
    } else {
        logits.len().checked_div(cfg.vocab).unwrap_or(0)
    };
    let start_pos = tokens.len().saturating_sub(rows);
    Ok(VerifyOutput {
        logits,
        ids,
        exec_secs: stats.prompt_secs,
        taps: TargetTaps {
            start_pos,
            rows,
            layer_taps,
            h_out,
            shared_kv,
        },
    })
}

/// Persistent-session single-step prefill on the Vulkan seam: prefills `tokens` and captures the
/// frontier row's raw logits without feeding the sampled token back (`cached == tokens`).
#[cfg(not(target_os = "macos"))]
#[expect(
    clippy::too_many_arguments,
    reason = "each argument is a separate input of the run"
)]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn prefill_logits_vulkan_session(
    vk: &infr_vulkan::VulkanBackend,
    g: &Gguf,
    cfg: &Config,
    ec: &EngineConfig,
    token_embd: TokenEmbd<'_>,
    ple: Option<&PerLayerEmbd>,
    tokens: &[u32],
    state: &mut Option<SeamKv>,
    want_ctx: usize,
    req: Option<&crate::sampling::RequestCtx>,
) -> AResult<(Vec<f32>, GenStats)> {
    debug_assert_scope_for(vk);
    pin_model_chunk_cap(cfg, vk);
    let bind = if state.is_some() {
        warm_binder()
    } else {
        let _gp = req.and_then(|r| r.gate_pass());
        vulkan_moe_binder(vk, g, cfg, ec, true, want_ctx)?
    };
    let mut logits = Vec::new();
    let (_, stats) = generate_dense_backend(
        vk,
        &*bind,
        g,
        cfg,
        ec,
        token_embd,
        ple,
        tokens,
        1,
        |_| {},
        state,
        want_ctx,
        ForwardJob {
            logits_out: Some(&mut logits),
            req,
            ..Default::default()
        },
    )?;
    vk.print_moe_pager_stats();
    vk.print_dense_pager_stats();
    Ok((logits, stats))
}

/// Persistent-session speculative VERIFY on the Metal seam: one batched forward of `tokens`'
/// un-cached suffix with the LM head on every suffix row.
#[cfg(target_os = "macos")]
#[expect(
    clippy::too_many_arguments,
    reason = "each argument is a separate input of the run"
)]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn verify_dense_metal_session(
    mtl: &infr_metal::MetalBackend,
    g: &Gguf,
    cfg: &Config,
    ec: &EngineConfig,
    token_embd: TokenEmbd<'_>,
    ple: Option<&PerLayerEmbd>,
    tokens: &[u32],
    state: &mut Option<SeamKv>,
    want_ctx: usize,
    want_ids: bool,
    req: Option<&crate::sampling::RequestCtx>,
) -> AResult<VerifyOutput> {
    verify_dense_metal_session_with_taps(
        mtl,
        g,
        cfg,
        ec,
        token_embd,
        ple,
        tokens,
        state,
        want_ctx,
        want_ids,
        &TargetTapSpec::default(),
        req,
    )
}

/// [`verify_dense_metal_session`] with optional multi-layer residual, post-norm hidden, and
/// shared-KV tap extraction for specialized drafters.
#[cfg(target_os = "macos")]
#[expect(
    clippy::too_many_arguments,
    reason = "each argument is a separate input of the run"
)]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn verify_dense_metal_session_with_taps(
    mtl: &infr_metal::MetalBackend,
    g: &Gguf,
    cfg: &Config,
    ec: &EngineConfig,
    token_embd: TokenEmbd<'_>,
    ple: Option<&PerLayerEmbd>,
    tokens: &[u32],
    state: &mut Option<SeamKv>,
    want_ctx: usize,
    want_ids: bool,
    tap_spec: &TargetTapSpec,
    req: Option<&crate::sampling::RequestCtx>,
) -> AResult<VerifyOutput> {
    let mut logits = Vec::new();
    let mut ids = Vec::new();
    let mut h_out = Vec::new();
    let mut layer_taps = Vec::new();
    let mut shared_kv = Vec::new();
    let (_, stats) = generate_dense_backend(
        mtl,
        &metal_upload_bind(mtl),
        g,
        cfg,
        ec,
        token_embd,
        ple,
        tokens,
        0,
        |_| {},
        state,
        want_ctx,
        ForwardJob {
            verify: Some(&mut logits),
            verify_ids: want_ids.then_some(&mut ids),
            h_out: tap_spec.want_h.then_some(&mut h_out),
            layer_taps: (!tap_spec.layer_taps.is_empty()).then(|| LayerTaps {
                layers: &tap_spec.layer_taps,
                out: &mut layer_taps,
            }),
            shared_kv_tap: (!tap_spec.shared_kv_layers.is_empty()).then(|| SharedKvTap {
                layers: &tap_spec.shared_kv_layers,
                out: &mut shared_kv,
            }),
            req,
            ..Default::default()
        },
    )?;
    let rows = if !ids.is_empty() {
        ids.len()
    } else {
        logits.len().checked_div(cfg.vocab).unwrap_or(0)
    };
    let start_pos = tokens.len().saturating_sub(rows);
    Ok(VerifyOutput {
        logits,
        ids,
        exec_secs: stats.prompt_secs,
        taps: TargetTaps {
            start_pos,
            rows,
            layer_taps,
            h_out,
            shared_kv,
        },
    })
}

/// Persistent-session single-step prefill on the Metal seam: prefills `tokens` and captures the
/// frontier row's raw logits without feeding the sampled token back (`cached == tokens`).
#[cfg(target_os = "macos")]
#[expect(
    clippy::too_many_arguments,
    reason = "each argument is a separate input of the run"
)]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn prefill_logits_metal_session(
    mtl: &infr_metal::MetalBackend,
    g: &Gguf,
    cfg: &Config,
    ec: &EngineConfig,
    token_embd: TokenEmbd<'_>,
    ple: Option<&PerLayerEmbd>,
    tokens: &[u32],
    state: &mut Option<SeamKv>,
    want_ctx: usize,
    req: Option<&crate::sampling::RequestCtx>,
) -> AResult<(Vec<f32>, GenStats)> {
    let mut logits = Vec::new();
    let (_, stats) = generate_dense_backend(
        mtl,
        &metal_upload_bind(mtl),
        g,
        cfg,
        ec,
        token_embd,
        ple,
        tokens,
        1,
        |_| {},
        state,
        want_ctx,
        ForwardJob {
            logits_out: Some(&mut logits),
            req,
            ..Default::default()
        },
    )?;
    Ok((logits, stats))
}

/// Speculative VERIFY on the Metal seam: one batched forward of `tokens`' un-cached suffix with
/// the LM head on every suffix row. Returns the [m, vocab] logits plus the graph-execute
/// seconds, and leaves the session's KV + `cached` covering all of `tokens` — the caller
/// commits the accepted prefix and the next call's prefix diff overwrites whatever was
/// speculatively written past it.
#[cfg(target_os = "macos")]
#[expect(
    clippy::too_many_arguments,
    reason = "each argument is a separate input of the run"
)]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn verify_dense_metal2(
    mtl: &infr_metal::MetalBackend,
    g: &Gguf,
    cfg: &Config,
    ec: &EngineConfig,
    token_embd: TokenEmbd<'_>,
    ple: Option<&PerLayerEmbd>,
    tokens: &[u32],
    state: &mut Option<SeamKv>,
    want_ctx: usize,
) -> AResult<(Vec<f32>, f64)> {
    let out = verify_dense_metal_session(
        mtl, g, cfg, ec, token_embd, ple, tokens, state, want_ctx, false, None,
    )?;
    Ok((out.logits, out.exec_secs))
}

/// DiffusionGemma validation: a causal prefill of `tokens` (a fresh one-shot forward, no
/// session) through the CPU reference backend, returning the LAST token's raw (pre-softmax, post-
/// softcap) logits. Rides the ordinary per-token decode loop (`max_new = 1`, the one generated
/// token discarded) — MoE-compatible, unlike the batched `verify` path.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn verify_dense_cpu(
    g: &Gguf,
    cfg: &Config,
    ec: &std::sync::Arc<EngineConfig>,
    token_embd: TokenEmbd<'_>,
    ple: Option<&PerLayerEmbd>,
    tokens: &[u32],
) -> AResult<Vec<f32>> {
    let cpu_be = CpuBackend::new_with(ec.clone());
    let mut logits = Vec::new();
    let mut state = None;
    generate_dense_backend(
        &cpu_be,
        &cpu_upload_bind(&cpu_be),
        g,
        cfg,
        ec,
        token_embd,
        ple,
        tokens,
        1,
        |_| {},
        &mut state,
        tokens.len() + 2,
        ForwardJob {
            logits_out: Some(&mut logits),
            ..Default::default()
        },
    )?;
    Ok(logits)
}

/// [`verify_dense_cpu`]'s MTP twin (issue #33, docs/models/mtp.md): ALSO captures the LM-head
/// input rows (`h_out` — `DecodeHandles::h_out`'s doc) alongside the logits, for the
/// `lm_head(h_row) == logits_row` consistency check the tests pin.
/// Returns `(logits, h)`, both `[vocab]`/`[n_embd]` for the last prompt token.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn verify_dense_cpu_with_h(
    g: &Gguf,
    cfg: &Config,
    ec: &std::sync::Arc<EngineConfig>,
    token_embd: TokenEmbd<'_>,
    ple: Option<&PerLayerEmbd>,
    tokens: &[u32],
) -> AResult<(Vec<f32>, Vec<f32>)> {
    let cpu_be = CpuBackend::new_with(ec.clone());
    let mut logits = Vec::new();
    let mut h = Vec::new();
    let mut state = None;
    generate_dense_backend(
        &cpu_be,
        &cpu_upload_bind(&cpu_be),
        g,
        cfg,
        ec,
        token_embd,
        ple,
        tokens,
        1,
        |_| {},
        &mut state,
        tokens.len() + 2,
        ForwardJob {
            logits_out: Some(&mut logits),
            h_out: Some(&mut h),
            ..Default::default()
        },
    )?;
    Ok((logits, h))
}

/// [`verify_dense_cpu_with_h`]'s ALL-ROWS twin (MTP, issue #33): rides the speculative-
/// VERIFY batched forward (the `verify` param, not `logits_out`) so `h`/`logits` cover EVERY one of
/// `tokens`, not just the last — the shape `crate::mtp::catch_up` needs to prime the head's KV over
/// a whole prompt in one call (`docs/models/mtp.md`'s `process()` runs after every target ubatch,
/// not just the sampled row). Dense non-MoE models only (mirrors the VERIFY branch's own guard).
/// Returns `(logits [tokens.len()*vocab], h [tokens.len()*n_embd])`.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn verify_rows_cpu_with_h(
    g: &Gguf,
    cfg: &Config,
    ec: &std::sync::Arc<EngineConfig>,
    token_embd: TokenEmbd<'_>,
    ple: Option<&PerLayerEmbd>,
    tokens: &[u32],
) -> AResult<(Vec<f32>, Vec<f32>)> {
    let cpu_be = CpuBackend::new_with(ec.clone());
    let mut logits = Vec::new();
    let mut h = Vec::new();
    let mut state = None;
    generate_dense_backend(
        &cpu_be,
        &cpu_upload_bind(&cpu_be),
        g,
        cfg,
        ec,
        token_embd,
        ple,
        tokens,
        0,
        |_| {},
        &mut state,
        tokens.len() + 2,
        ForwardJob {
            verify: Some(&mut logits),
            h_out: Some(&mut h),
            ..Default::default()
        },
    )?;
    Ok((logits, h))
}

/// [`verify_dense_cpu`]'s Vulkan twin — the same one-shot causal prefill through the production
/// Vulkan seam, for the CPU/Vulkan cross-backend parity check.
#[cfg(not(target_os = "macos"))]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn verify_dense_vulkan(
    vk: &infr_vulkan::VulkanBackend,
    g: &Gguf,
    cfg: &Config,
    ec: &EngineConfig,
    token_embd: TokenEmbd<'_>,
    ple: Option<&PerLayerEmbd>,
    tokens: &[u32],
) -> AResult<Vec<f32>> {
    let _scope = enter_model_scope(vk, cfg);
    let mut logits = Vec::new();
    let mut state = None;
    generate_dense_backend(
        vk,
        &vulkan_upload_bind(vk, g, cfg),
        g,
        cfg,
        ec,
        token_embd,
        ple,
        tokens,
        1,
        |_| {},
        &mut state,
        tokens.len() + 2,
        ForwardJob {
            logits_out: Some(&mut logits),
            ..Default::default()
        },
    )?;
    Ok(logits)
}

/// [`verify_rows_cpu_with_h`]'s Vulkan twin without the `h` rows: one batched forward of every
/// token through the production Vulkan seam, returning `[tokens.len() * vocab]` logits — the
/// all-positions shape a next-token accuracy comparison against the CPU reference needs. Dense
/// non-MoE models only, as the VERIFY branch it rides.
#[cfg(not(target_os = "macos"))]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn verify_rows_vulkan(
    vk: &infr_vulkan::VulkanBackend,
    g: &Gguf,
    cfg: &Config,
    ec: &EngineConfig,
    token_embd: TokenEmbd<'_>,
    ple: Option<&PerLayerEmbd>,
    tokens: &[u32],
) -> AResult<Vec<f32>> {
    let _scope = enter_model_scope(vk, cfg);
    let mut logits = Vec::new();
    let mut state = None;
    generate_dense_backend(
        vk,
        &vulkan_upload_bind(vk, g, cfg),
        g,
        cfg,
        ec,
        token_embd,
        ple,
        tokens,
        0,
        |_| {},
        &mut state,
        tokens.len() + 2,
        ForwardJob {
            verify: Some(&mut logits),
            ..Default::default()
        },
    )?;
    Ok(logits)
}

/// [`verify_rows_cpu_with_h`]'s Metal twin without the `h` rows: one batched forward of every
/// token through the production Metal seam, returning `[tokens.len() * vocab]` logits.
#[cfg(target_os = "macos")]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn verify_rows_metal(
    mtl: &infr_metal::MetalBackend,
    g: &Gguf,
    cfg: &Config,
    ec: &EngineConfig,
    token_embd: TokenEmbd<'_>,
    ple: Option<&PerLayerEmbd>,
    tokens: &[u32],
) -> AResult<Vec<f32>> {
    let mut logits = Vec::new();
    let mut state = None;
    generate_dense_backend(
        mtl,
        &metal_upload_bind(mtl),
        g,
        cfg,
        ec,
        token_embd,
        ple,
        tokens,
        0,
        |_| {},
        &mut state,
        tokens.len() + 2,
        ForwardJob {
            verify: Some(&mut logits),
            ..Default::default()
        },
    )?;
    Ok(logits)
}
