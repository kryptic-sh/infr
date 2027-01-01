//! The head's 1-layer forward as backend-generic [`Graph`]s, single-step and chained.

use super::weights::head_weight_count;
use super::*;

/// The head graph's tensor handles `MtpHeadSession::forward` binds/reads each call.
pub(super) struct MtpHandles {
    pub(super) e_raw: TensorId,
    pub(super) h_in: TensorId,
    pub(super) positions: TensorId,
    pub(super) k_cache: TensorId,
    pub(super) v_cache: TensorId,
    /// The weight handles, in [`upload_mtp_head_bufs`]'s push order (index-parallel with
    /// `MtpHeadSession::wbufs`).
    pub(super) weights: Vec<TensorId>,
    /// The lm_head GEMM's output, or `None` when built with `want_logits == false` (the catch-up
    /// path): a KV-only forward omits the lm_head `Op::Linear` + its `[rows*vocab]`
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

fn f32d(n: usize) -> TensorDesc {
    TensorDesc::new(vec![n], DType::F32)
}

/// The KV dtype, and the dtype of the roped q/k: fixed f16 (the head's KV buffers are f16).
fn f16d(n: usize) -> TensorDesc {
    TensorDesc::new(vec![n], DType::F16)
}

fn row_2d(rows: usize, cols: usize, dt: DType) -> TensorDesc {
    let shape = if rows > 1 {
        vec![rows, cols]
    } else {
        vec![cols]
    };
    TensorDesc::new(shape, dt)
}

fn f32_2d(rows: usize, cols: usize) -> TensorDesc {
    row_2d(rows, cols, DType::F32)
}

fn f16_2d(rows: usize, cols: usize) -> TensorDesc {
    row_2d(rows, cols, DType::F16)
}

fn i32d(n: usize) -> TensorDesc {
    TensorDesc::new(vec![n], DType::I32)
}

/// The head's weight handles.
struct HeadWeights {
    /// Every handle, in [`upload_mtp_head_bufs`]'s push order.
    all: Vec<TensorId>,
    attn_norm: TensorId,
    q: TensorId,
    k: TensorId,
    v: TensorId,
    q_norm: TensorId,
    k_norm: TensorId,
    o: TensorId,
    ffn_norm: TensorId,
    ffn: FfnHandles,
    eh_proj: TensorId,
    enorm: TensorId,
    hnorm: TensorId,
    head_norm: TensorId,
    lm_head: TensorId,
}

/// The FFN's weight handles: the dense SwiGLU triple, or the routed bank and its optional shared
/// expert.
#[derive(Clone, Copy)]
enum FfnHandles {
    Dense {
        gate: TensorId,
        up: TensorId,
        down: TensorId,
    },
    Moe {
        router: TensorId,
        gate_exps: TensorId,
        up_exps: TensorId,
        down_exps: TensorId,
        shared: Option<SharedExpertHandles>,
    },
}

/// The shared expert's handles: `gate_inp` is `None` on an ungated sum (never a qwen35moe file).
#[derive(Clone, Copy)]
struct SharedExpertHandles {
    gate_inp: Option<TensorId>,
    gate: TensorId,
    up: TensorId,
    down: TensorId,
}

impl HeadWeights {
    /// Declare the weights from `wspecs`; the order MUST match [`upload_mtp_head_bufs`]'s push
    /// order exactly.
    fn declare(g: &mut Graph, cfg: &crate::Config, wspecs: &[(DType, usize)]) -> Self {
        assert_eq!(
            wspecs.len(),
            head_weight_count(cfg),
            "build_mtp_graph: wspecs must hold one entry per head weight"
        );
        let all: Vec<TensorId> = wspecs
            .iter()
            .map(|&(dt, n)| g.weight(TensorDesc::new(vec![n], dt)))
            .collect();
        let mut handles = all.iter().copied();
        let mut next = || {
            handles
                .next()
                .expect("wspecs hold one entry per head weight")
        };
        let attn_norm = next();
        let q = next();
        let k = next();
        let v = next();
        let q_norm = next();
        let k_norm = next();
        let o = next();
        let ffn_norm = next();
        let ffn = match cfg.moe {
            None => FfnHandles::Dense {
                gate: next(),
                up: next(),
                down: next(),
            },
            Some(_) => {
                let router = next();
                let gate_exps = next();
                let up_exps = next();
                let down_exps = next();
                let shared = if cfg.shexp_ff > 0 {
                    let gate_inp = if cfg.shexp_gated { Some(next()) } else { None };
                    let gate = next();
                    let up = next();
                    let down = next();
                    Some(SharedExpertHandles {
                        gate_inp,
                        gate,
                        up,
                        down,
                    })
                } else {
                    None
                };
                FfnHandles::Moe {
                    router,
                    gate_exps,
                    up_exps,
                    down_exps,
                    shared,
                }
            }
        };
        let eh_proj = next();
        let enorm = next();
        let hnorm = next();
        let head_norm = next();
        let lm_head = next();
        Self {
            all,
            attn_norm,
            q,
            k,
            v,
            q_norm,
            k_norm,
            o,
            ffn_norm,
            ffn,
            eh_proj,
            enorm,
            hnorm,
            head_norm,
            lm_head,
        }
    }
}

/// The layer's scratch tensors for one step.
struct Scratch {
    e_norm: TensorId,
    h_norm: TensorId,
    concat: TensorId,
    /// The `eh_proj` output; mutated in place across the residuals.
    resid: TensorId,
    hn: TensorId,
    qg: TensorId,
    k: TensorId,
    v: TensorId,
    q16: TensorId,
    k16: TensorId,
    attn: TensorId,
    sub: TensorId,
    gbuf: TensorId,
    ubuf: TensorId,
    actbuf: TensorId,
    hn2: TensorId,
    layer_out: TensorId,
    /// The routed-expert branch's scratch; `Some` exactly when `cfg.moe` is.
    moe: Option<MoeScratch>,
}

/// What an MoE head's FFN needs beyond [`Scratch`].
struct MoeScratch {
    /// `Op::MoeFfn`'s routed output (`ne` wide), the input of the shared-expert combine.
    routed: TensorId,
    /// The shared expert's own FFN output.
    shexp_out: TensorId,
    /// The shared expert's raw per-token gate logit ([`MtpSharedExpert::gate_inp`]).
    shexp_gate: Option<TensorId>,
}

impl Scratch {
    fn declare(g: &mut Graph, cfg: &crate::Config, rows: usize) -> Self {
        let ne = cfg.n_embd;
        let qrow = cfg.n_head * cfg.head_dim;
        let kvrow = cfg.n_kv * cfg.head_dim;
        // The dense FFN's width, or the shared expert's where it is wider (as the trunk sizes it).
        let nff = cfg.n_ff.max(cfg.shexp_ff);
        let moe = if cfg.moe.is_some() {
            let routed = g.internal(f32_2d(rows, ne));
            let shexp_out = g.internal(f32_2d(rows, ne));
            let shexp_gate = if cfg.shexp_gated {
                Some(g.internal(f32_2d(rows, 1)))
            } else {
                None
            };
            Some(MoeScratch {
                routed,
                shexp_out,
                shexp_gate,
            })
        } else {
            None
        };
        // Fields are evaluated in the order written, which is the order of the tensor ids.
        Self {
            e_norm: g.internal(f32_2d(rows, ne)),
            h_norm: g.internal(f32_2d(rows, ne)),
            concat: g.internal(f32_2d(rows, 2 * ne)),
            resid: g.internal(f32_2d(rows, ne)),
            hn: g.internal(f32_2d(rows, ne)),
            qg: g.internal(f32_2d(rows, 2 * qrow)),
            k: g.internal(f32_2d(rows, kvrow)),
            v: g.internal(f32_2d(rows, kvrow)),
            q16: g.internal(f16_2d(rows, qrow)),
            k16: g.internal(f16_2d(rows, kvrow)),
            attn: g.internal(f32_2d(rows, qrow)),
            sub: g.internal(f32_2d(rows, ne)),
            gbuf: g.internal(f32_2d(rows, nff)),
            ubuf: g.internal(f32_2d(rows, nff)),
            actbuf: g.internal(f32_2d(rows, nff)),
            hn2: g.internal(f32_2d(rows, ne)),
            layer_out: g.internal(f32_2d(rows, ne)),
            moe,
        }
    }
}

/// What one head step reads and writes: `rows` `(embedding, h_target)` rows at KV position `pos`.
struct Step {
    e_raw: TensorId,
    h_in: TensorId,
    /// The rows' RoPE positions.
    positions: TensorId,
    k_cache: TensorId,
    v_cache: TensorId,
    h_mtp: TensorId,
    rows: usize,
    pos: usize,
}

/// One head step's ops up to `h_mtp`: the NextN bridge, the attention layer, the FFN and the
/// head norm.
///
/// The layer follows the trunk's qwen35 `c.attn_out_gate` branch (`seam/runner/attention.rs`),
/// reading `qg` in place via `x_stride`, `gate_stride`, and `gate_block_width`. `qwen35.cpp`'s
/// `graph_mtp` is the reference this ports.
fn emit_step(g: &mut Graph, cfg: &crate::Config, w: &HeadWeights, s: &Scratch, step: &Step) {
    emit_bridge(g, cfg, w, s, step);
    emit_attention(g, cfg, w, s, step);
    match w.ffn {
        FfnHandles::Dense { .. } => emit_ffn(g, cfg, w, s, step.rows),
        FfnHandles::Moe { .. } => emit_ffn_moe(g, cfg, w, s, step.rows),
    }
    // h_mtp = rmsnorm(layer_out, shared_head_norm) — `graph_mtp`'s `head_norm_w`
    // (`res->t_h_nextn`, ALSO
    // fed back as the next draft step's `h_target` when self-chaining — see `draft`'s doc).
    g.push(Op::RmsNorm {
        x: s.layer_out,
        weight: w.head_norm,
        dst: step.h_mtp,
        rows: step.rows as u32,
        dim: cfg.n_embd as u32,
        eps: cfg.rms_eps,
    });
}

/// `resid = eh_proj @ concat(rmsnorm(e_raw), rmsnorm(h_in))`.
fn emit_bridge(g: &mut Graph, cfg: &crate::Config, w: &HeadWeights, s: &Scratch, step: &Step) {
    let ne = cfg.n_embd;
    let eps = cfg.rms_eps;
    let rows = step.rows;
    // e = rmsnorm(embed(t), enorm); h = rmsnorm(h_target, hnorm) — `graph_mtp`'s `e_norm`/`h_norm`.
    g.push(Op::RmsNorm {
        x: step.e_raw,
        weight: w.enorm,
        dst: s.e_norm,
        rows: rows as u32,
        dim: ne as u32,
        eps,
    });
    g.push(Op::RmsNorm {
        x: step.h_in,
        weight: w.hnorm,
        dst: s.h_norm,
        rows: rows as u32,
        dim: ne as u32,
        eps,
    });
    // concat = [e_norm | h_norm] per row (`build_mtp_graph`'s doc on the eh_proj layout) —
    // `graph_mtp`'s `concat`.
    g.push(Op::CopyStrided {
        src: s.e_norm,
        src_off: 0,
        src_stride: ne as u32,
        dst: s.concat,
        dst_off: 0,
        dst_stride: (2 * ne) as u32,
        rows: rows as u32,
        n: ne as u32,
    });
    g.push(Op::CopyStrided {
        src: s.h_norm,
        src_off: 0,
        src_stride: ne as u32,
        dst: s.concat,
        dst_off: ne as u32,
        dst_stride: (2 * ne) as u32,
        rows: rows as u32,
        n: ne as u32,
    });
    // resid = eh_proj @ concat — `graph_mtp`'s `build_lora_mm(layer.nextn.eh_proj, concat)`
    // (`inpSA` in the reference).
    g.push(Op::Linear {
        x: s.concat,
        weight: w.eh_proj,
        dst: s.resid,
        m: rows as u32,
        in_f: (2 * ne) as u32,
        out_f: ne as u32,
        w_off: 0,
    });
}

/// One qwen35 full-attention layer on `resid`, over the head's own 1-layer KV —
/// `seam/runner/attention.rs`'s `c.attn_out_gate` branch, `graph_mtp`'s attention block.
fn emit_attention(g: &mut Graph, cfg: &crate::Config, w: &HeadWeights, s: &Scratch, step: &Step) {
    let ne = cfg.n_embd;
    let nh = cfg.n_head;
    let nkv = cfg.n_kv;
    let hd = cfg.head_dim;
    let qrow = nh * hd;
    let kvrow = nkv * hd;
    let eps = cfg.rms_eps;
    let theta = cfg.rope_theta; // qwen35: uniform (no gemma dual-rope) — Config::layer_rope_theta
    let rope_dim = cfg.rope_dim; // collapses to this for a non-SWA model; see Config's doc.
    let scale = 1.0 / (hd as f32).sqrt(); // qwen35 isn't gemma4 (no QK-norm-only scale of 1.0)
    let rows = step.rows;

    g.push(Op::RmsNorm {
        x: s.resid,
        weight: w.attn_norm,
        dst: s.hn,
        rows: rows as u32,
        dim: ne as u32,
        eps,
    });
    // interleaved q+gate projection (`graph_mtp`'s q+gate split), read in place by `QkNormRope`
    // and `GatedAct` via `x_stride`, `gate_stride`, and `gate_block_width` like the trunk.
    g.push(Op::Linear {
        x: s.hn,
        weight: w.q,
        dst: s.qg,
        m: rows as u32,
        in_f: ne as u32,
        out_f: (qrow * 2) as u32,
        w_off: 0,
    });
    g.push(Op::Linear {
        x: s.hn,
        weight: w.k,
        dst: s.k,
        m: rows as u32,
        in_f: ne as u32,
        out_f: kvrow as u32,
        w_off: 0,
    });
    g.push(Op::Linear {
        x: s.hn,
        weight: w.v,
        dst: s.v,
        m: rows as u32,
        in_f: ne as u32,
        out_f: kvrow as u32,
        w_off: 0,
    });
    // K: fused QkNorm+RoPE (own KV write immediately follows, matching the trunk's fused-write
    // adjacency convention — `seam/runner/attention.rs`'s `QkNormRope` emission).
    g.push(Op::QkNormRope {
        x: s.k,
        weight: w.k_norm,
        positions: step.positions,
        dst: s.k16,
        rows: rows as u32,
        n_head: nkv as u32,
        head_dim: hd as u32,
        rope_dim: rope_dim as u32,
        theta,
        eps,
        freq_factors: None, // gemma4-only; qwen35 never sets this
        x_stride: 0,
        x_off: 0,
        x_head_stride: 0,
    });
    g.push(Op::WriteKv {
        src: s.k16,
        cache: step.k_cache,
        rows: rows as u32,
        row_stride: kvrow as u32,
        pos: step.pos as u32,
        src_off: 0,
        src_stride: 0,
        bias: None,
    });
    g.push(Op::WriteKv {
        src: s.v,
        cache: step.v_cache,
        rows: rows as u32,
        row_stride: kvrow as u32,
        pos: step.pos as u32,
        src_off: 0,
        src_stride: 0,
        bias: None,
    });
    g.push(Op::QkNormRope {
        x: s.qg,
        weight: w.q_norm,
        positions: step.positions,
        dst: s.q16,
        rows: rows as u32,
        n_head: nh as u32,
        head_dim: hd as u32,
        rope_dim: rope_dim as u32,
        theta,
        eps,
        freq_factors: None,
        x_stride: (nh * 2 * hd) as u32,
        x_off: 0,
        x_head_stride: 0,
    });
    g.push(Op::Attention {
        q: s.q16,
        k_cache: step.k_cache,
        v_cache: step.v_cache,
        dst: s.attn,
        rows: rows as u32,
        kv_len: (step.pos + rows) as u32,
        n_head: nh as u32,
        n_kv: nkv as u32,
        head_dim: hd as u32,
        scale,
        mask: AttnMask::Causal,
        pos: step.pos as u32,
        sinks: None,
        key_bias: None,
        comp: None,
    });
    // sigmoid out-gate BEFORE the o-projection — `seam/runner/attention.rs`'s `c.attn_out_gate`
    // branch, `graph_mtp`'s attention block.
    g.push(Op::GatedAct {
        gate: s.qg,
        up: s.attn,
        dst: s.attn,
        rows: rows as u32,
        nff: qrow as u32,
        act: Activation::Sigmoid,
        up_off: 0,
        up_stride: 0,
        gate_stride: (nh * 2 * hd) as u32,
        gate_block_width: (2 * hd) as u32,
        swiglu_clamp: None,
    });
    g.push(Op::Linear {
        x: s.attn,
        weight: w.o,
        dst: s.sub,
        m: rows as u32,
        in_f: qrow as u32,
        out_f: ne as u32,
        w_off: 0,
    });
    // attn residual — `graph_mtp`'s attention residual (`cur = add(cur, inpSA)`; `inpSA` IS
    // `resid` here).
    g.push(Op::Add {
        a: s.resid,
        b: s.sub,
        dst: s.resid,
        n: (rows * ne) as u32,
    });
}

/// The dense SwiGLU FFN and its residual, into `layer_out` — `graph_mtp`'s FFN block.
fn emit_ffn(g: &mut Graph, cfg: &crate::Config, w: &HeadWeights, s: &Scratch, rows: usize) {
    let FfnHandles::Dense { gate, up, down } = w.ffn else {
        unreachable!("emit_ffn is the dense FFN; an MoE head takes emit_ffn_moe")
    };
    let ne = cfg.n_embd;
    let nff = cfg.n_ff;
    let eps = cfg.rms_eps;
    // qwen35 names the pre-FFN norm `post_attention_norm`, not `ffn_norm` — see
    // `Config::qwen35`'s doc / `ffn_norm` bound to `post_attention_norm.weight` in
    // `upload_mtp_head_bufs`.
    g.push(Op::RmsNorm {
        x: s.resid,
        weight: w.ffn_norm,
        dst: s.hn2,
        rows: rows as u32,
        dim: ne as u32,
        eps,
    });
    g.push(Op::Linear {
        x: s.hn2,
        weight: gate,
        dst: s.gbuf,
        m: rows as u32,
        in_f: ne as u32,
        out_f: nff as u32,
        w_off: 0,
    });
    g.push(Op::Linear {
        x: s.hn2,
        weight: up,
        dst: s.ubuf,
        m: rows as u32,
        in_f: ne as u32,
        out_f: nff as u32,
        w_off: 0,
    });
    g.push(Op::GatedAct {
        gate: s.gbuf,
        up: s.ubuf,
        dst: s.actbuf,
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
        x: s.actbuf,
        weight: down,
        dst: s.sub,
        m: rows as u32,
        in_f: nff as u32,
        out_f: ne as u32,
        w_off: 0,
    });
    // ffn residual — `graph_mtp`'s FFN residual.
    g.push(Op::Add {
        a: s.resid,
        b: s.sub,
        dst: s.layer_out,
        n: (rows * ne) as u32,
    });
}

/// The `qwen35moe` FFN — the routed experts (`Op::MoeFfn`) plus, where the file ships one, the
/// sigmoid-gated shared expert (`Op::MoeSharedExpertAdd`) — and its residual, into `layer_out`.
/// The trunk's `emit_moe` (`seam/runner/ffn.rs`) is what this mirrors, op for op: the pre-FFN
/// `post_attention_norm`, one `Op::MoeFfn` over the router + stacked banks, the shared expert's
/// split SwiGLU, the gated sum, then the residual.
fn emit_ffn_moe(g: &mut Graph, cfg: &crate::Config, w: &HeadWeights, s: &Scratch, rows: usize) {
    let FfnHandles::Moe {
        router,
        gate_exps,
        up_exps,
        down_exps,
        shared,
    } = w.ffn
    else {
        unreachable!("emit_ffn_moe is the MoE FFN; a dense head takes emit_ffn")
    };
    let mc = cfg.moe.expect("an MoE head's FFN implies Config::moe");
    let ms = s
        .moe
        .as_ref()
        .expect("an MoE head declares the MoE scratch");
    let ne = cfg.n_embd;
    let eps = cfg.rms_eps;
    let moe_ne = cfg.moe_n_embd();
    g.push(Op::RmsNorm {
        x: s.resid,
        weight: w.ffn_norm,
        dst: s.hn2,
        rows: rows as u32,
        dim: ne as u32,
        eps,
    });
    // With a shared expert the routed branch lands in `routed` rather than writing `sub`
    // directly, as the trunk's `emit_moe` does.
    let routed_dst = if shared.is_some() { ms.routed } else { s.sub };
    g.push(Op::MoeFfn {
        x: s.hn2,
        router_x: s.hn2,
        router,
        gate_exps,
        up_exps,
        down_exps,
        in_scale: None,
        down_scale: None,
        fused_gate_up: false,
        ungated: false,
        router_ne: 0,
        dst: routed_dst,
        ne: moe_ne as u32,
        n_expert: mc.n_expert as u32,
        n_used: mc.n_used as u32,
        n_ff_exp: mc.n_ff_exp as u32,
        scale: mc.scale,
        act: Activation::Silu, // qwen35moe's routed experts are SwiGLU
        gating: mc.gating,
        norm_w: mc.norm_w,
        weight_before: mc.weight_before,
        ep_band: None, // the head is one device; EP lowers the trunk's graph, not this one
        exp_probs_b: None,
        router_b: None,
        gate_exps_b: None,
        up_exps_b: None,
        down_exps_b: None,
        n_expert_groups: mc.n_expert_groups,
        n_expert_groups_used: mc.n_expert_groups_used,
        swiglu_clamp: None,
        expert_ids: None,
    });
    if let Some(sh) = shared {
        let sff = cfg.shexp_ff as u32;
        if let Some(gi) = sh.gate_inp {
            // qwen35moe: the per-token sigmoid gate logit (`Op::Linear` `out_f = 1`).
            g.push(Op::Linear {
                x: s.hn2,
                weight: gi,
                dst: ms
                    .shexp_gate
                    .expect("a gated shared expert declares its gate scratch"),
                m: rows as u32,
                in_f: ne as u32,
                out_f: 1,
                w_off: 0,
            });
        }
        g.push(Op::Linear {
            x: s.hn2,
            weight: sh.gate,
            dst: s.gbuf,
            m: rows as u32,
            in_f: ne as u32,
            out_f: sff,
            w_off: 0,
        });
        g.push(Op::Linear {
            x: s.hn2,
            weight: sh.up,
            dst: s.ubuf,
            m: rows as u32,
            in_f: ne as u32,
            out_f: sff,
            w_off: 0,
        });
        g.push(Op::GatedAct {
            gate: s.gbuf,
            up: s.ubuf,
            dst: s.actbuf,
            rows: rows as u32,
            nff: sff,
            act: Activation::Silu,
            up_off: 0,
            up_stride: 0,
            gate_stride: 0,
            gate_block_width: 0,
            swiglu_clamp: None,
        });
        g.push(Op::Linear {
            x: s.actbuf,
            weight: sh.down,
            dst: ms.shexp_out,
            m: rows as u32,
            in_f: sff,
            out_f: ne as u32,
            w_off: 0,
        });
        // `sub = routed + sigmoid(gate) · shexp` (or the plain sum when the file has no gate).
        g.push(Op::MoeSharedExpertAdd {
            moe: ms.routed,
            shexp: ms.shexp_out,
            gate: ms.shexp_gate,
            dst: s.sub,
            rows: rows as u32,
            n: ne as u32,
        });
    }
    g.push(Op::Add {
        a: s.resid,
        b: s.sub,
        dst: s.layer_out,
        n: (rows * ne) as u32,
    });
}

/// `logits = lm_head @ h_mtp` (`graph_mtp`'s lm_head), then, where `id_prob` is given, the
/// on-device accept over that one row.
fn emit_lm_head(
    g: &mut Graph,
    cfg: &crate::Config,
    w: &HeadWeights,
    rows: usize,
    h_mtp: TensorId,
    logits: TensorId,
    id_prob: Option<(TensorId, TensorId)>,
) {
    g.push(Op::Linear {
        x: h_mtp,
        weight: w.lm_head,
        dst: logits,
        m: rows as u32,
        in_f: cfg.n_embd as u32,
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

/// Build the MTP head's 1-layer forward graph for `rows` `(token, h_target)` pairs starting at
/// absolute KV position `start_pos` (`docs/models/mtp.md`'s forward pseudocode):
/// ```text
/// e = rmsnorm(embed(t), enorm);  h = rmsnorm(h_target, hnorm)
/// x = eh_proj @ concat([e; h])                    # eh_proj: [2ne, ne] (in=2ne, out=ne)
/// x = qwen35_attention_layer(x, pos)               # own 1-layer KV, causal
/// h_mtp = rmsnorm(x, shared_head_norm)             # fed back on the NEXT draft step
/// logits = lm_head @ h_mtp
/// ```
/// The ops are [`emit_step`]'s and [`emit_lm_head`]'s.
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
/// `want_logits`: when `false`, the lm_head `Op::Linear` (a `[rows, vocab]` GEMM over the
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
    let kvrow = cfg.n_kv * cfg.head_dim;

    let mut g = Graph::new();
    let e_raw = g.input(f32d(rows * ne));
    let h_in = g.input(f32d(rows * ne));
    let positions = g.input(i32d(rows));
    let k_cache = g.input(f16d(max_ctx * kvrow));
    let v_cache = g.input(f16d(max_ctx * kvrow));
    let w = HeadWeights::declare(&mut g, cfg, wspecs);

    // `logits`: omitted entirely on the KV-only catch-up path (`want_logits == false`).
    // Fused variant: `logits` never leaves the device (Internal scratch, read straight into
    // Op::ArgmaxProb) — see this fn's doc on `fuse_prob`/`want_logits`.
    let logits = if !want_logits {
        None
    } else if fuse_prob {
        Some(g.internal(f32d(rows * cfg.vocab)))
    } else {
        Some(g.output(f32d(rows * cfg.vocab)))
    };
    let h_mtp = g.output(f32d(rows * ne));
    let id_prob = fuse_prob.then(|| (g.output(f32d(1)), g.output(f32d(1))));

    let s = Scratch::declare(&mut g, cfg, rows);
    let step = Step {
        e_raw,
        h_in,
        positions,
        k_cache,
        v_cache,
        h_mtp,
        rows,
        pos: start_pos,
    };
    emit_step(&mut g, cfg, &w, &s, &step);
    // Skipped on the KV-only catch-up path (`logits == None`): the vocab-wide GEMM + readback is
    // dead work there.
    if let Some(logits) = logits {
        emit_lm_head(&mut g, cfg, &w, rows, h_mtp, logits, id_prob);
    }

    (
        g,
        MtpHandles {
            e_raw,
            h_in,
            positions,
            k_cache,
            v_cache,
            weights: w.all.to_vec(),
            logits,
            h_mtp,
            id_prob,
        },
    )
}

/// [`build_mtp_draft_chain_graph`]'s tensor handles: the inputs bound once per `draft_chain` call
/// (`id0`/`h0`/the `n_steps` `pos_s`/the head's own KV/the weights/the embed table), plus the
/// `n_steps` `Op::ArgmaxProb` id [`Output`](TensorId)s the host reads back after the ONE `execute`.
pub(super) struct MtpChainHandles {
    pub(super) id0: TensorId,
    pub(super) h0: TensorId,
    pub(super) pos_s: Vec<TensorId>,
    pub(super) k_cache: TensorId,
    pub(super) v_cache: TensorId,
    /// The weight handles, same push order as [`MtpHandles::weights`].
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
/// Every step declares its own [`Scratch`], `e_raw_s`, `logits_s`, `h_mtp_s`, `id_s` and prob
/// scratch; the recorder serializes the step bodies by their ordinary RAW/WAR hazards
/// (`Recorder::sync`, `infr-vulkan/src/recorder/hazard.rs`): ops execute in `graph.ops` push order.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(super) fn build_mtp_draft_chain_graph(
    cfg: &crate::Config,
    wspecs: &[(DType, usize)],
    embed_dtype: DType,
    max_ctx: usize,
    n_steps: usize,
    start_pos: usize,
) -> (Graph, MtpChainHandles) {
    let ne = cfg.n_embd;
    let kvrow = cfg.n_kv * cfg.head_dim;
    let vocab = cfg.vocab;

    let mut g = Graph::new();
    let id0 = g.input(i32d(1));
    let h0 = g.input(f32d(ne));
    let k_cache = g.input(f16d(max_ctx * kvrow));
    let v_cache = g.input(f16d(max_ctx * kvrow));
    // The same weights `build_mtp_graph` uses, every step below against these SAME handles.
    let w = HeadWeights::declare(&mut g, cfg, wspecs);
    let w_embd = g.weight(TensorDesc::new(vec![vocab * ne], embed_dtype));

    let mut pos_s_vec = Vec::with_capacity(n_steps);
    let mut ids_out = Vec::with_capacity(n_steps);
    let mut prev_id = id0;
    let mut prev_h = h0;

    for s in 0..n_steps {
        let pos_s = g.input(i32d(1));
        pos_s_vec.push(pos_s);
        let scratch = Scratch::declare(&mut g, cfg, 1);
        // e_raw_s = table[prev_id, :] * 1.0 — qwen35 isn't gemma, no embed scale (see
        // `build_mtp_graph`'s `forward_draft` twin: the host-embed path uses scale 1.0 too).
        let e_raw_s = g.internal(f32d(ne));
        // h_mtp_s is fed to step s+1's h_in AS-IS (internal, never bound/downloaded — see this
        // fn's doc).
        let h_mtp_s = g.internal(f32d(ne));
        g.push(Op::EmbedGather {
            ids: prev_id,
            table: w_embd,
            dst: e_raw_s,
            rows: 1,
            ne: ne as u32,
            scale: 1.0,
        });
        let step = Step {
            e_raw: e_raw_s,
            h_in: prev_h,
            positions: pos_s,
            k_cache,
            v_cache,
            h_mtp: h_mtp_s,
            rows: 1,
            pos: start_pos + s,
        };
        emit_step(&mut g, cfg, &w, &scratch, &step);

        // logits_s stays Internal, read straight into Op::ArgmaxProb (never leaves the device,
        // exactly like `build_mtp_graph(fuse_prob=true)`).
        let logits_s = g.internal(f32d(vocab));
        // id_s: the drafted token, read back by the host AND fed as step s+1's EmbedGather ids
        // (Op::ArgmaxProb writes a raw u32 index; Op::EmbedGather reads its `ids` input as I32 —
        // same bit pattern). prob is discarded (greedy: p_min == 0.0 never
        // early-exits, `draft`'s doc / `DEFAULT_P_MIN`).
        let id_s = g.output(i32d(1));
        let prob_scratch_s = g.internal(f32d(1));
        emit_lm_head(
            &mut g,
            cfg,
            &w,
            1,
            h_mtp_s,
            logits_s,
            Some((id_s, prob_scratch_s)),
        );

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
            weights: w.all.to_vec(),
            w_embd,
            ids: ids_out,
        },
    )
}
