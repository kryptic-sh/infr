//! The head's 1-layer forward as backend-generic [`Graph`]s, single-step and chained.

use super::*;

/// The head graph's tensor handles `MtpHeadSession::forward` binds/reads each call.
pub(super) struct MtpHandles {
    pub(super) e_raw: TensorId,
    pub(super) h_in: TensorId,
    pub(super) positions: TensorId,
    pub(super) k_cache: TensorId,
    pub(super) v_cache: TensorId,
    /// The 16 weight handles, in [`upload_mtp_head_bufs`]'s push order (index-parallel with
    /// `MtpHeadSession::wbufs`).
    pub(super) weights: Vec<TensorId>,
    /// The lm_head GEMM's output, or `None` when built with `want_logits == false` (the catch-up
    /// path — AUDIT #2): a KV-only forward omits the lm_head `Op::Linear` + its `[rows*vocab]`
    /// readback entirely, since catch_up discards the logits. When present it's an `Output`
    /// (host-downloadable) tensor for `fuse_prob == false`, or an `Internal` (device-only scratch,
    /// never bound) tensor for `fuse_prob == true` — the fused variant reads it straight into
    /// `Op::ArgmaxProb` and never sends the row to the host at all (see [`build_mtp_graph`]'s doc).
    pub(super) logits: Option<TensorId>,
    pub(super) h_mtp: TensorId,
    /// `Some((id, prob))` only when built with `fuse_prob == true` — the two 1-element `Output`s
    /// `Op::ArgmaxProb` writes (issue #33 follow-up: 8 bytes instead of the `[vocab]` logits row).
    pub(super) id_prob: Option<(TensorId, TensorId)>,
}

/// Build the MTP head's 1-layer forward graph for `rows` `(token, h_target)` pairs starting at
/// absolute KV position `start_pos` (`docs/models/mtp.md`'s forward pseudocode):
/// ```text
/// e = rmsnorm(embed(t), enorm);  h = rmsnorm(h_target, hnorm)
/// x = eh_proj @ concat([e; h])                    # eh_proj: [2ne, ne] (in=2ne, out=ne)
/// x = qwen35_attention_layer(x, pos)               # own 1-layer KV, causal
/// h_mtp = rmsnorm(x, shared_head_norm)             # fed back on the NEXT draft step
/// logits = lm_head @ h_mtp
/// ```
/// The attention-layer ops (interleaved q+gate split, qk-norm+RoPE, sigmoid out-gate, SwiGLU FFN)
/// are ported op-for-op from `seam/runner/attention.rs`'s qwen35 `c.attn_out_gate` branch
/// (`generate_dense_backend_bound`'s
/// `build` closure: the per-layer attn-input norm,
/// the interleaved qg projection + per-head `CopyStrided` split, k/v projections, `QkNormRope`,
/// `WriteKv`, `Attention`, the post-attention `GatedAct(Sigmoid)` gate, the o-projection, the
/// residual add, the ffn-norm + dense SwiGLU FFN, and the final residual add) — see
/// `qwen35.cpp`'s `graph_mtp` for the reference this ports.
///
/// The `eh_proj` "concat" (`graph_mtp`'s `ggml_concat(e_norm, h_norm, dim=0)`): with infr's
/// `Op::Linear` weight convention (`[out, in]` row-major — a weight's `in`-dim is the CONTIGUOUS
/// per-row axis), `eh_proj`'s GGUF shape `[2ne, ne]` (in=2ne, out=ne) means row `j`'s `2ne`
/// contiguous elements are `[a_j (ne, dot e) | b_j (ne, dot h)]` — i.e. `ggml_concat(dim=0)` is a
/// COLUMN split of each output row, not a row split. Rather than a strided weight VIEW (the same
/// trick `attn_q`'s interleaved q/gate split already uses, just on the weight side instead of an
/// activation), the least-new-code correct form builds the concatenated ACTIVATION on device with
/// two existing `Op::CopyStrided` (e into `concat[0..ne]`, h into `concat[ne..2ne]`, per row) and
/// then ONE ordinary `Op::Linear` over the full `[2ne,ne]` weight — no new `Op` variant, and it's
/// literally the reference's `ggml_concat` + `mm` in the same order. Proved by
/// `mtp_head_forward_finite`'s finite-logits check plus `h_tap_matches_lm_head`-style consistency
/// implicit in the parity test (a layout bug here would show up as garbage/NaN logits or gross
/// CPU/Vulkan disagreement, not a subtle numeric drift).
/// `fuse_prob` (issue #33 follow-up, de35727's deferred DRAFT-side twin): when `true`, appends
/// `Op::ArgmaxProb` reading the lm_head output straight off the device and returns its two 1-element
/// `Output`s as `MtpHandles::id_prob` instead of exposing the full `[rows*vocab]` logits row as an
/// `Output` — the caller downloads 8 bytes instead of the whole row (and skips the host
/// argmax/softmax scan that used to consume it). Requires `rows == 1` (the draft loop's own shape;
/// `Op::ArgmaxProb` is single-row only, see its doc) — callers with `rows > 1` (catch_up, verify
/// priming) must pass `fuse_prob = false`.
///
/// `want_logits` (AUDIT #2): when `false`, the lm_head `Op::Linear` (a `[rows, vocab]` GEMM over the
/// 151936-token vocab) and its `Output` logits tensor are OMITTED — the graph stops at the KV writes
/// and the `h_mtp` norm. The catch-up path (`catch_up` → `forward(want_logits = false)`) only needs
/// the `WriteKv` ops to re-sync the head's KV; it discards the logits every cycle, so computing and
/// downloading a full vocab-wide row was pure waste. The retained ops (through the `WriteKv`s) are
/// byte-identical to the `want_logits == true` build. `fuse_prob == true` forces logits on (the
/// `Op::ArgmaxProb` reads them).
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(super) fn build_mtp_graph(
    cfg: &crate::Config,
    wspecs: &[(DType, usize)],
    max_ctx: usize,
    rows: usize,
    start_pos: usize,
    fuse_prob: bool,
    want_logits: bool,
) -> (Graph, MtpHandles) {
    debug_assert!(
        !fuse_prob || rows == 1,
        "build_mtp_graph: fuse_prob requires rows == 1 (Op::ArgmaxProb is single-row only)"
    );
    // fuse_prob needs the logits row to reduce; it always implies want_logits.
    let want_logits = want_logits || fuse_prob;
    let ne = cfg.n_embd;
    let nh = cfg.n_head;
    let nkv = cfg.n_kv;
    let hd = cfg.head_dim;
    let qrow = nh * hd;
    let kvrow = nkv * hd;
    let nff = cfg.n_ff;
    let eps = cfg.rms_eps;
    let theta = cfg.rope_theta; // qwen35: uniform (no gemma dual-rope) — Config::layer_rope_theta
    let rope_dim = cfg.rope_dim; // collapses to this for a non-SWA model; see Config's doc.
    let scale = 1.0 / (hd as f32).sqrt(); // qwen35 isn't gemma4 (no QK-norm-only scale of 1.0)

    let mut g = Graph::new();
    let f32d = |n: usize| TensorDesc::new(vec![n], DType::F32);
    let f16d = |n: usize| TensorDesc::new(vec![n], DType::F16); // KV dtype: fixed f16 (the head's KV buffers are f16)
    let i32d = |n: usize| TensorDesc::new(vec![n], DType::I32);

    let e_raw = g.input(f32d(rows * ne));
    let h_in = g.input(f32d(rows * ne));
    let positions = g.input(i32d(rows));
    let k_cache = g.input(f16d(max_ctx * kvrow));
    let v_cache = g.input(f16d(max_ctx * kvrow));

    let mut wi = 0usize;
    let mut wpush = |g: &mut Graph| -> TensorId {
        let (dt, n) = wspecs[wi];
        wi += 1;
        g.weight(TensorDesc::new(vec![n], dt))
    };
    // MUST match `upload_mtp_head_bufs`'s push order exactly.
    let w_attn_norm = wpush(&mut g);
    let w_q = wpush(&mut g);
    let w_k = wpush(&mut g);
    let w_v = wpush(&mut g);
    let w_qn = wpush(&mut g);
    let w_kn = wpush(&mut g);
    let w_o = wpush(&mut g);
    let w_ffn_norm = wpush(&mut g);
    let w_gate = wpush(&mut g);
    let w_up = wpush(&mut g);
    let w_down = wpush(&mut g);
    let w_eh_proj = wpush(&mut g);
    let w_enorm = wpush(&mut g);
    let w_hnorm = wpush(&mut g);
    let w_head_norm = wpush(&mut g);
    let w_lm_head = wpush(&mut g);
    let weights = vec![
        w_attn_norm,
        w_q,
        w_k,
        w_v,
        w_qn,
        w_kn,
        w_o,
        w_ffn_norm,
        w_gate,
        w_up,
        w_down,
        w_eh_proj,
        w_enorm,
        w_hnorm,
        w_head_norm,
        w_lm_head,
    ];

    // `logits`: omitted entirely on the KV-only catch-up path (`want_logits == false` — AUDIT #2).
    // Fused variant: `logits` never leaves the device (Internal scratch, read straight into
    // Op::ArgmaxProb below) — see this fn's doc on `fuse_prob`/`want_logits`.
    let logits = if !want_logits {
        None
    } else if fuse_prob {
        Some(g.internal(f32d(rows * cfg.vocab)))
    } else {
        Some(g.output(f32d(rows * cfg.vocab)))
    };
    let h_mtp = g.output(f32d(rows * ne));
    let id_prob = fuse_prob.then(|| (g.output(f32d(1)), g.output(f32d(1))));

    // scratch
    let e_norm = g.internal(f32d(rows * ne));
    let h_norm = g.internal(f32d(rows * ne));
    let concat = g.internal(f32d(rows * 2 * ne));
    let resid = g.internal(f32d(rows * ne)); // eh_proj output; mutated in place across the residuals
    let hn = g.internal(f32d(rows * ne));
    let qg = g.internal(f32d(rows * 2 * qrow));
    let q = g.internal(f32d(rows * qrow));
    let gate_a = g.internal(f32d(rows * qrow));
    let k = g.internal(f32d(rows * kvrow));
    let v = g.internal(f32d(rows * kvrow));
    let q16 = g.internal(f16d(rows * qrow));
    let k16 = g.internal(f16d(rows * kvrow));
    let attn = g.internal(f32d(rows * qrow));
    let sub = g.internal(f32d(rows * ne));
    let gbuf = g.internal(f32d(rows * nff));
    let ubuf = g.internal(f32d(rows * nff));
    let actbuf = g.internal(f32d(rows * nff));
    let hn2 = g.internal(f32d(rows * ne));
    let layer_out = g.internal(f32d(rows * ne));

    // e = rmsnorm(embed(t), enorm); h = rmsnorm(h_target, hnorm) — `graph_mtp`'s `e_norm`/`h_norm`.
    g.push(Op::RmsNorm {
        x: e_raw,
        weight: w_enorm,
        dst: e_norm,
        rows: rows as u32,
        dim: ne as u32,
        eps,
    });
    g.push(Op::RmsNorm {
        x: h_in,
        weight: w_hnorm,
        dst: h_norm,
        rows: rows as u32,
        dim: ne as u32,
        eps,
    });
    // concat = [e_norm | h_norm] per row (this fn's doc on the eh_proj layout) —
    // `graph_mtp`'s `concat`.
    g.push(Op::CopyStrided {
        src: e_norm,
        src_off: 0,
        src_stride: ne as u32,
        dst: concat,
        dst_off: 0,
        dst_stride: (2 * ne) as u32,
        rows: rows as u32,
        n: ne as u32,
    });
    g.push(Op::CopyStrided {
        src: h_norm,
        src_off: 0,
        src_stride: ne as u32,
        dst: concat,
        dst_off: ne as u32,
        dst_stride: (2 * ne) as u32,
        rows: rows as u32,
        n: ne as u32,
    });
    // resid = eh_proj @ concat — `graph_mtp`'s `build_lora_mm(layer.nextn.eh_proj, concat)`
    // (`inpSA` in the reference).
    g.push(Op::Linear {
        x: concat,
        weight: w_eh_proj,
        dst: resid,
        m: rows as u32,
        in_f: (2 * ne) as u32,
        out_f: ne as u32,
        w_off: 0,
    });

    // ── one qwen35 full-attention layer on `resid` (own 1-layer KV) — `seam/runner/attention.rs`'s
    //    `c.attn_out_gate` branch, `graph_mtp`'s attention block ──
    g.push(Op::RmsNorm {
        x: resid,
        weight: w_attn_norm,
        dst: hn,
        rows: rows as u32,
        dim: ne as u32,
        eps,
    });
    // interleaved q+gate projection + per-head split (`seam/runner/attention.rs`'s
    // `c.attn_out_gate` branch, `graph_mtp`'s q+gate split).
    g.push(Op::Linear {
        x: hn,
        weight: w_q,
        dst: qg,
        m: rows as u32,
        in_f: ne as u32,
        out_f: (qrow * 2) as u32,
        w_off: 0,
    });
    for h in 0..nh {
        g.push(Op::CopyStrided {
            src: qg,
            src_off: (h * 2 * hd) as u32,
            src_stride: (nh * 2 * hd) as u32,
            dst: q,
            dst_off: (h * hd) as u32,
            dst_stride: (nh * hd) as u32,
            rows: rows as u32,
            n: hd as u32,
        });
        g.push(Op::CopyStrided {
            src: qg,
            src_off: (h * 2 * hd + hd) as u32,
            src_stride: (nh * 2 * hd) as u32,
            dst: gate_a,
            dst_off: (h * hd) as u32,
            dst_stride: (nh * hd) as u32,
            rows: rows as u32,
            n: hd as u32,
        });
    }
    g.push(Op::Linear {
        x: hn,
        weight: w_k,
        dst: k,
        m: rows as u32,
        in_f: ne as u32,
        out_f: kvrow as u32,
        w_off: 0,
    });
    g.push(Op::Linear {
        x: hn,
        weight: w_v,
        dst: v,
        m: rows as u32,
        in_f: ne as u32,
        out_f: kvrow as u32,
        w_off: 0,
    });
    // K: fused QkNorm+RoPE (own KV write immediately follows, matching the trunk's fused-write
    // adjacency convention — `seam/runner/attention.rs`'s `QkNormRope` emission).
    g.push(Op::QkNormRope {
        x: k,
        weight: w_kn,
        positions,
        dst: k16,
        rows: rows as u32,
        n_head: nkv as u32,
        head_dim: hd as u32,
        rope_dim: rope_dim as u32,
        theta,
        eps,
        freq_factors: None, // gemma4-only; qwen35 never sets this
        x_stride: 0,
    });
    g.push(Op::WriteKv {
        src: k16,
        cache: k_cache,
        rows: rows as u32,
        row_stride: kvrow as u32,
        pos: start_pos as u32,
    });
    g.push(Op::WriteKv {
        src: v,
        cache: v_cache,
        rows: rows as u32,
        row_stride: kvrow as u32,
        pos: start_pos as u32,
    });
    g.push(Op::QkNormRope {
        x: q,
        weight: w_qn,
        positions,
        dst: q16,
        rows: rows as u32,
        n_head: nh as u32,
        head_dim: hd as u32,
        rope_dim: rope_dim as u32,
        theta,
        eps,
        freq_factors: None,
        x_stride: 0,
    });
    g.push(Op::Attention {
        q: q16,
        k_cache,
        v_cache,
        dst: attn,
        rows: rows as u32,
        kv_len: (start_pos + rows) as u32,
        n_head: nh as u32,
        n_kv: nkv as u32,
        head_dim: hd as u32,
        scale,
        mask: AttnMask::Causal,
        pos: start_pos as u32,
        sinks: None,
        key_bias: None,
        comp: None,
    });
    // sigmoid out-gate BEFORE the o-projection — `seam/runner/attention.rs`'s `c.attn_out_gate`
    // branch, `graph_mtp`'s attention block.
    g.push(Op::GatedAct {
        gate: gate_a,
        up: attn,
        dst: attn,
        rows: rows as u32,
        nff: qrow as u32,
        act: Activation::Sigmoid,
        up_off: 0,
        up_stride: 0,
        gate_stride: 0,
        gate_block_width: 0,
        swiglu_clamp: None,
    });
    g.push(Op::Linear {
        x: attn,
        weight: w_o,
        dst: sub,
        m: rows as u32,
        in_f: qrow as u32,
        out_f: ne as u32,
        w_off: 0,
    });
    // attn residual — `graph_mtp`'s attention residual (`cur = add(cur, inpSA)`; `inpSA` IS
    // `resid` here).
    g.push(Op::Add {
        a: resid,
        b: sub,
        dst: resid,
        n: (rows * ne) as u32,
    });
    // ffn — `graph_mtp`'s FFN block (SwiGLU; qwen35 names the pre-FFN norm
    // `post_attention_norm`, not
    // `ffn_norm` — see `Config::qwen35`'s doc / `w_ffn_norm` bound to `post_attention_norm.weight`
    // in `upload_mtp_head_bufs`).
    g.push(Op::RmsNorm {
        x: resid,
        weight: w_ffn_norm,
        dst: hn2,
        rows: rows as u32,
        dim: ne as u32,
        eps,
    });
    g.push(Op::Linear {
        x: hn2,
        weight: w_gate,
        dst: gbuf,
        m: rows as u32,
        in_f: ne as u32,
        out_f: nff as u32,
        w_off: 0,
    });
    g.push(Op::Linear {
        x: hn2,
        weight: w_up,
        dst: ubuf,
        m: rows as u32,
        in_f: ne as u32,
        out_f: nff as u32,
        w_off: 0,
    });
    g.push(Op::GatedAct {
        gate: gbuf,
        up: ubuf,
        dst: actbuf,
        rows: rows as u32,
        nff: nff as u32,
        act: Activation::Silu,
        up_off: 0,
        up_stride: 0,
        gate_stride: 0,
        gate_block_width: 0,
        swiglu_clamp: None,
    });
    g.push(Op::Linear {
        x: actbuf,
        weight: w_down,
        dst: sub,
        m: rows as u32,
        in_f: nff as u32,
        out_f: ne as u32,
        w_off: 0,
    });
    // ffn residual — `graph_mtp`'s FFN residual.
    g.push(Op::Add {
        a: resid,
        b: sub,
        dst: layer_out,
        n: (rows * ne) as u32,
    });

    // h_mtp = rmsnorm(layer_out, shared_head_norm) — `graph_mtp`'s `head_norm_w`
    // (`res->t_h_nextn`, ALSO
    // fed back as the next draft step's `h_target` when self-chaining — see `draft`'s doc).
    g.push(Op::RmsNorm {
        x: layer_out,
        weight: w_head_norm,
        dst: h_mtp,
        rows: rows as u32,
        dim: ne as u32,
        eps,
    });
    // logits = lm_head @ h_mtp — `graph_mtp`'s lm_head. Skipped on the KV-only catch-up path
    // (`logits == None`, AUDIT #2): the vocab-wide GEMM + readback is dead work there.
    if let Some(logits) = logits {
        g.push(Op::Linear {
            x: h_mtp,
            weight: w_lm_head,
            dst: logits,
            m: rows as u32,
            in_f: ne as u32,
            out_f: cfg.vocab as u32,
            w_off: 0,
        });
        // Fused draft-loop accept (issue #33 follow-up, de35727's deferred DRAFT-side twin): argmax
        // + softmax top-1 probability computed on-device, straight off the Internal `logits` this
        // Linear just wrote — 8 bytes cross the bus instead of the whole `[vocab]` row. See
        // `Op::ArgmaxProb`'s doc for the tie-break/numerics contract.
        if let Some((id_out, prob_out)) = id_prob {
            g.push(Op::ArgmaxProb {
                x: logits,
                dst_id: id_out,
                dst_prob: prob_out,
                n: cfg.vocab as u32,
            });
        }
    }

    (
        g,
        MtpHandles {
            e_raw,
            h_in,
            positions,
            k_cache,
            v_cache,
            weights,
            logits,
            h_mtp,
            id_prob,
        },
    )
}

/// [`build_mtp_draft_chain_graph`]'s tensor handles: the inputs bound once per `draft_chain` call
/// (`id0`/`h0`/the `n_steps` `pos_s`/the head's own KV/the 16 weights/the embed table), plus the
/// `n_steps` `Op::ArgmaxProb` id [`Output`](TensorId)s the host reads back after the ONE `execute`.
pub(super) struct MtpChainHandles {
    pub(super) id0: TensorId,
    pub(super) h0: TensorId,
    pub(super) pos_s: Vec<TensorId>,
    pub(super) k_cache: TensorId,
    pub(super) v_cache: TensorId,
    /// The 16 weight handles, same push order as [`MtpHandles::weights`].
    pub(super) weights: Vec<TensorId>,
    /// The head's own/main-model embedding table, uploaded as a device Weight so
    /// [`Op::EmbedGather`] can gather+dequantize each step's drafted token on-device (see
    /// [`build_embed_chain_buf`]).
    pub(super) w_embd: TensorId,
    /// The `n_steps` drafted-id outputs, index-parallel with the draft position
    /// (`ids[s]` was drafted at absolute KV position `start_pos + s`).
    pub(super) ids: Vec<TensorId>,
}

/// Build the MTP head's self-chaining greedy draft loop as ONE unrolled `Graph`: `n_steps` copies
/// of [`build_mtp_graph`]'s `rows == 1, fuse_prob == true` body, back-to-back, with the id/`h_mtp`
/// chain dependency threaded ON DEVICE instead of round-tripping through the host between steps
/// (issue #33 follow-up — see [`MtpHeadSession::draft_chain`]'s doc for the correctness argument
/// and the perf motivation). Step `s`'s drafted id feeds step `s+1`'s [`Op::EmbedGather`] (reading
/// the SAME embedding table the trunk gathers from — `w_embd`); step `s`'s `h_mtp` feeds step
/// `s+1`'s `h_in` directly (an `Internal` tensor, never bound/downloaded). `positions` can't be one
/// shared multi-element input the way `build_mtp_graph`'s batched `rows` case uses it: every step
/// here has `rows == 1`, so `QkNormRope`'s `positions[row]` would read element 0 of a shared buffer
/// every step — `n_steps` separate 1-element `pos_s` inputs sidestep that (the caller uploads
/// `[start_pos + s]` into each once, no per-step re-upload once bound).
///
/// The attention-layer SCRATCH tensors (`e_norm`/`h_norm`/`concat`/`resid`/`hn`/`qg`/`q`/`gate_a`/
/// `k`/`v`/`q16`/`k16`/`attn`/`sub`/`gbuf`/`ubuf`/`actbuf`/`hn2`/`layer_out`) are declared ONCE and
/// REUSED across every step, exactly like [`build_mtp_graph`]'s own `resid` (written by one op,
/// read by a later one, written again) — see that function's doc + `Recorder::sync`'s hazard
/// tracker (`infr-vulkan/src/recorder.rs`): ops execute in `graph.ops` push order and a barrier is
/// auto-inserted only when a real RAW/WAR/WAW hazard exists against work since the last one, so
/// reusing one scratch id across `n_steps` sequential step-bodies is exactly as safe as reusing it
/// across the ops WITHIN one step already is today. Per-step tensors that must NOT be shared
/// (`e_raw_s`/`logits_s`/`h_mtp_s`/`id_s`/its prob scratch) get a fresh id every step instead.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
#[allow(clippy::too_many_arguments)]
pub(super) fn build_mtp_draft_chain_graph(
    cfg: &crate::Config,
    wspecs: &[(DType, usize)],
    embed_dtype: DType,
    max_ctx: usize,
    n_steps: usize,
    start_pos: usize,
) -> (Graph, MtpChainHandles) {
    let ne = cfg.n_embd;
    let nh = cfg.n_head;
    let nkv = cfg.n_kv;
    let hd = cfg.head_dim;
    let qrow = nh * hd;
    let kvrow = nkv * hd;
    let nff = cfg.n_ff;
    let eps = cfg.rms_eps;
    let theta = cfg.rope_theta;
    let rope_dim = cfg.rope_dim;
    let scale = 1.0 / (hd as f32).sqrt();
    let vocab = cfg.vocab;

    let mut g = Graph::new();
    let f32d = |n: usize| TensorDesc::new(vec![n], DType::F32);
    let f16d = |n: usize| TensorDesc::new(vec![n], DType::F16);
    let i32d = |n: usize| TensorDesc::new(vec![n], DType::I32);

    let id0 = g.input(i32d(1));
    let h0 = g.input(f32d(ne));
    let k_cache = g.input(f16d(max_ctx * kvrow));
    let v_cache = g.input(f16d(max_ctx * kvrow));

    let mut wi = 0usize;
    let mut wpush = |g: &mut Graph| -> TensorId {
        let (dt, n) = wspecs[wi];
        wi += 1;
        g.weight(TensorDesc::new(vec![n], dt))
    };
    // MUST match `upload_mtp_head_bufs`'s push order exactly (same 16 weights `build_mtp_graph`
    // uses, unrolled `n_steps` times below against these SAME handles).
    let w_attn_norm = wpush(&mut g);
    let w_q = wpush(&mut g);
    let w_k = wpush(&mut g);
    let w_v = wpush(&mut g);
    let w_qn = wpush(&mut g);
    let w_kn = wpush(&mut g);
    let w_o = wpush(&mut g);
    let w_ffn_norm = wpush(&mut g);
    let w_gate = wpush(&mut g);
    let w_up = wpush(&mut g);
    let w_down = wpush(&mut g);
    let w_eh_proj = wpush(&mut g);
    let w_enorm = wpush(&mut g);
    let w_hnorm = wpush(&mut g);
    let w_head_norm = wpush(&mut g);
    let w_lm_head = wpush(&mut g);
    let weights = vec![
        w_attn_norm,
        w_q,
        w_k,
        w_v,
        w_qn,
        w_kn,
        w_o,
        w_ffn_norm,
        w_gate,
        w_up,
        w_down,
        w_eh_proj,
        w_enorm,
        w_hnorm,
        w_head_norm,
        w_lm_head,
    ];
    let w_embd = g.weight(TensorDesc::new(vec![vocab * ne], embed_dtype));

    let mut pos_s_vec = Vec::with_capacity(n_steps);
    let mut ids_out = Vec::with_capacity(n_steps);
    let mut prev_id = id0;
    let mut prev_h = h0;

    for s in 0..n_steps {
        let pos_s = g.input(i32d(1));
        pos_s_vec.push(pos_s);
        let sp = start_pos + s;

        // ── per-step attention-layer scratch (a fresh id set each step; the recorder serializes
        //    the sequential step bodies via ordinary RAW/WAR hazards) ──
        let e_norm = g.internal(f32d(ne));
        let h_norm = g.internal(f32d(ne));
        let concat = g.internal(f32d(2 * ne));
        let resid = g.internal(f32d(ne));
        let hn = g.internal(f32d(ne));
        let qg = g.internal(f32d(2 * qrow));
        let q = g.internal(f32d(qrow));
        let gate_a = g.internal(f32d(qrow));
        let k = g.internal(f32d(kvrow));
        let v = g.internal(f32d(kvrow));
        let q16 = g.internal(f16d(qrow));
        let k16 = g.internal(f16d(kvrow));
        let attn = g.internal(f32d(qrow));
        let sub = g.internal(f32d(ne));
        let gbuf = g.internal(f32d(nff));
        let ubuf = g.internal(f32d(nff));
        let actbuf = g.internal(f32d(nff));
        let hn2 = g.internal(f32d(ne));
        let layer_out = g.internal(f32d(ne));

        // e_raw_s = table[prev_id, :] * 1.0 — qwen35 isn't gemma, no embed scale (see
        // `build_mtp_graph`'s `forward_draft` twin: the host-embed path uses scale 1.0 too).
        let e_raw_s = g.internal(f32d(ne));
        g.push(Op::EmbedGather {
            ids: prev_id,
            table: w_embd,
            dst: e_raw_s,
            rows: 1,
            ne: ne as u32,
            scale: 1.0,
        });
        let h_in_s = prev_h;

        // e = rmsnorm(embed(t), enorm); h = rmsnorm(h_target, hnorm) — `graph_mtp`'s
        // `e_norm`/`h_norm`.
        g.push(Op::RmsNorm {
            x: e_raw_s,
            weight: w_enorm,
            dst: e_norm,
            rows: 1,
            dim: ne as u32,
            eps,
        });
        g.push(Op::RmsNorm {
            x: h_in_s,
            weight: w_hnorm,
            dst: h_norm,
            rows: 1,
            dim: ne as u32,
            eps,
        });
        // concat = [e_norm | h_norm] — `graph_mtp`'s `concat` (see `build_mtp_graph`'s
        // doc on this layout).
        g.push(Op::CopyStrided {
            src: e_norm,
            src_off: 0,
            src_stride: ne as u32,
            dst: concat,
            dst_off: 0,
            dst_stride: (2 * ne) as u32,
            rows: 1,
            n: ne as u32,
        });
        g.push(Op::CopyStrided {
            src: h_norm,
            src_off: 0,
            src_stride: ne as u32,
            dst: concat,
            dst_off: ne as u32,
            dst_stride: (2 * ne) as u32,
            rows: 1,
            n: ne as u32,
        });
        // resid = eh_proj @ concat — `graph_mtp`'s `eh_proj` matmul.
        g.push(Op::Linear {
            x: concat,
            weight: w_eh_proj,
            dst: resid,
            m: 1,
            in_f: (2 * ne) as u32,
            out_f: ne as u32,
            w_off: 0,
        });

        // ── one qwen35 full-attention layer on `resid` (own 1-layer KV) — `graph_mtp`'s
        // attention block ──
        g.push(Op::RmsNorm {
            x: resid,
            weight: w_attn_norm,
            dst: hn,
            rows: 1,
            dim: ne as u32,
            eps,
        });
        g.push(Op::Linear {
            x: hn,
            weight: w_q,
            dst: qg,
            m: 1,
            in_f: ne as u32,
            out_f: (qrow * 2) as u32,
            w_off: 0,
        });
        for h in 0..nh {
            g.push(Op::CopyStrided {
                src: qg,
                src_off: (h * 2 * hd) as u32,
                src_stride: (nh * 2 * hd) as u32,
                dst: q,
                dst_off: (h * hd) as u32,
                dst_stride: (nh * hd) as u32,
                rows: 1,
                n: hd as u32,
            });
            g.push(Op::CopyStrided {
                src: qg,
                src_off: (h * 2 * hd + hd) as u32,
                src_stride: (nh * 2 * hd) as u32,
                dst: gate_a,
                dst_off: (h * hd) as u32,
                dst_stride: (nh * hd) as u32,
                rows: 1,
                n: hd as u32,
            });
        }
        g.push(Op::Linear {
            x: hn,
            weight: w_k,
            dst: k,
            m: 1,
            in_f: ne as u32,
            out_f: kvrow as u32,
            w_off: 0,
        });
        g.push(Op::Linear {
            x: hn,
            weight: w_v,
            dst: v,
            m: 1,
            in_f: ne as u32,
            out_f: kvrow as u32,
            w_off: 0,
        });
        g.push(Op::QkNormRope {
            x: k,
            weight: w_kn,
            positions: pos_s,
            dst: k16,
            rows: 1,
            n_head: nkv as u32,
            head_dim: hd as u32,
            rope_dim: rope_dim as u32,
            theta,
            eps,
            freq_factors: None,
            x_stride: 0,
        });
        g.push(Op::WriteKv {
            src: k16,
            cache: k_cache,
            rows: 1,
            row_stride: kvrow as u32,
            pos: sp as u32,
        });
        g.push(Op::WriteKv {
            src: v,
            cache: v_cache,
            rows: 1,
            row_stride: kvrow as u32,
            pos: sp as u32,
        });
        g.push(Op::QkNormRope {
            x: q,
            weight: w_qn,
            positions: pos_s,
            dst: q16,
            rows: 1,
            n_head: nh as u32,
            head_dim: hd as u32,
            rope_dim: rope_dim as u32,
            theta,
            eps,
            freq_factors: None,
            x_stride: 0,
        });
        g.push(Op::Attention {
            q: q16,
            k_cache,
            v_cache,
            dst: attn,
            rows: 1,
            kv_len: (sp + 1) as u32,
            n_head: nh as u32,
            n_kv: nkv as u32,
            head_dim: hd as u32,
            scale,
            mask: AttnMask::Causal,
            pos: sp as u32,
            sinks: None,
            key_bias: None,
            comp: None,
        });
        g.push(Op::GatedAct {
            gate: gate_a,
            up: attn,
            dst: attn,
            rows: 1,
            nff: qrow as u32,
            act: Activation::Sigmoid,
            up_off: 0,
            up_stride: 0,
            gate_stride: 0,
            gate_block_width: 0,
            swiglu_clamp: None,
        });
        g.push(Op::Linear {
            x: attn,
            weight: w_o,
            dst: sub,
            m: 1,
            in_f: qrow as u32,
            out_f: ne as u32,
            w_off: 0,
        });
        g.push(Op::Add {
            a: resid,
            b: sub,
            dst: resid,
            n: ne as u32,
        });
        g.push(Op::RmsNorm {
            x: resid,
            weight: w_ffn_norm,
            dst: hn2,
            rows: 1,
            dim: ne as u32,
            eps,
        });
        g.push(Op::Linear {
            x: hn2,
            weight: w_gate,
            dst: gbuf,
            m: 1,
            in_f: ne as u32,
            out_f: nff as u32,
            w_off: 0,
        });
        g.push(Op::Linear {
            x: hn2,
            weight: w_up,
            dst: ubuf,
            m: 1,
            in_f: ne as u32,
            out_f: nff as u32,
            w_off: 0,
        });
        g.push(Op::GatedAct {
            gate: gbuf,
            up: ubuf,
            dst: actbuf,
            rows: 1,
            nff: nff as u32,
            act: Activation::Silu,
            up_off: 0,
            up_stride: 0,
            gate_stride: 0,
            gate_block_width: 0,
            swiglu_clamp: None,
        });
        g.push(Op::Linear {
            x: actbuf,
            weight: w_down,
            dst: sub,
            m: 1,
            in_f: nff as u32,
            out_f: ne as u32,
            w_off: 0,
        });
        g.push(Op::Add {
            a: resid,
            b: sub,
            dst: layer_out,
            n: ne as u32,
        });

        // h_mtp_s = rmsnorm(layer_out, shared_head_norm) — fed to step s+1's h_in AS-IS (internal,
        // never bound/downloaded — see this fn's doc).
        let h_mtp_s = g.internal(f32d(ne));
        g.push(Op::RmsNorm {
            x: layer_out,
            weight: w_head_norm,
            dst: h_mtp_s,
            rows: 1,
            dim: ne as u32,
            eps,
        });
        // logits_s = lm_head @ h_mtp_s — Internal, read straight into Op::ArgmaxProb below (never
        // leaves the device, exactly like `build_mtp_graph(fuse_prob=true)`).
        let logits_s = g.internal(f32d(vocab));
        g.push(Op::Linear {
            x: h_mtp_s,
            weight: w_lm_head,
            dst: logits_s,
            m: 1,
            in_f: ne as u32,
            out_f: vocab as u32,
            w_off: 0,
        });

        // id_s: the drafted token, read back by the host AND fed as step s+1's EmbedGather ids
        // (Op::ArgmaxProb writes a raw u32 index; Op::EmbedGather reads its `ids` input as I32 —
        // same bit pattern, see this fn's doc). prob is discarded (greedy: p_min == 0.0 never
        // early-exits, `draft`'s doc / `DEFAULT_P_MIN`).
        let id_s = g.output(i32d(1));
        let prob_scratch_s = g.internal(f32d(1));
        g.push(Op::ArgmaxProb {
            x: logits_s,
            dst_id: id_s,
            dst_prob: prob_scratch_s,
            n: vocab as u32,
        });

        ids_out.push(id_s);
        prev_id = id_s;
        prev_h = h_mtp_s;
    }

    (
        g,
        MtpChainHandles {
            id0,
            h0,
            pos_s: pos_s_vec,
            k_cache,
            v_cache,
            weights,
            w_embd,
            ids: ids_out,
        },
    )
}
