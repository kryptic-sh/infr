//! One graph's scratch tensors, declared once for all its layers.
use super::build::BuildCx;
use crate::seam::exl3::Rotations;
use infr_core::graph::Graph;
use infr_core::tensor::{DType, TensorDesc, TensorId};
use std::collections::HashMap;

/// The scratch of one graph, shared by the layer stack and the head.
pub(super) struct Scratch {
    pub(super) hn: TensorId,
    pub(super) exl3_rot: Option<Rotations>,
    pub(super) q: TensorId,
    pub(super) k: TensorId,
    pub(super) v: TensorId,
    pub(super) q16: TensorId,
    pub(super) k16: TensorId,
    pub(super) attn: TensorId,
    pub(super) mla_q: Option<TensorId>,
    pub(super) mla_k16: Option<TensorId>,
    pub(super) mla_kv_cmpr: Option<TensorId>,
    pub(super) mla_rope: Option<TensorId>,
    pub(super) hcw: usize,
    pub(super) hcr: [TensorId; 2],
    pub(super) hc_normed: TensorId,
    pub(super) hc_mixes: TensorId,
    pub(super) hc_hmixes: TensorId,
    pub(super) hc_pre: TensorId,
    pub(super) hc_post: TensorId,
    pub(super) hc_comb: TensorId,
    pub(super) d4_qa: TensorId,
    pub(super) d4_kv: TensorId,
    pub(super) d4_rq: TensorId,
    pub(super) d4_rkv: TensorId,
    pub(super) d4_xg: TensorId,
    pub(super) d4_og: TensorId,
    pub(super) d4_oa: TensorId,
    pub(super) ix_top_k: usize,
    pub(super) ix_q: Option<TensorId>,
    pub(super) ix_k: Option<TensorId>,
    pub(super) ix_w: Option<TensorId>,
    pub(super) ix_topk: Option<TensorId>,
    pub(super) ix_mask: Option<TensorId>,
    pub(super) qkvbuf: Option<TensorId>,
    pub(super) gbuf: TensorId,
    pub(super) ubuf: TensorId,
    pub(super) gubuf: TensorId,
    pub(super) actbuf: TensorId,
    pub(super) sub: TensorId,
    pub(super) plg: TensorId,
    pub(super) plp: TensorId,
    pub(super) d_out: TensorId,
    pub(super) router_tmp: TensorId,
    pub(super) moe_in: TensorId,
    pub(super) moe_out: TensorId,
    pub(super) shexp_gate: TensorId,
    pub(super) qg: TensorId,
    pub(super) q35_cc: usize,
    pub(super) q35_di: usize,
    pub(super) q35_nk: usize,
    pub(super) q35_kd: usize,
    pub(super) q35_nv: usize,
    pub(super) q35_vd: usize,
    pub(super) q35_keydim: usize,
    pub(super) dn_qkvbuf: TensorId,
    pub(super) dn_zbuf: TensorId,
    pub(super) dn_convout: TensorId,
    pub(super) dn_qbuf: TensorId,
    pub(super) dn_kbuf: TensorId,
    pub(super) dn_vbuf: TensorId,
    pub(super) dn_bbuf: TensorId,
    pub(super) dn_abuf: TensorId,
    pub(super) dn_out: TensorId,
    pub(super) lfm_scratch: Option<(TensorId, TensorId, TensorId)>,
}

/// Declare them, in the order the backends bind by.
pub(super) fn declare_scratch(
    g: &mut Graph,
    cx: &BuildCx<'_>,
    batch: usize,
    start_pos: usize,
    hc_carry: bool,
    exl3_signs: HashMap<TensorId, (TensorId, TensorId)>,
) -> Scratch {
    let BuildCx {
        c,
        ne,
        nh,
        npl,
        nff,
        max_qrow,
        max_kvrow,
        mla_qrow,
        mla_key_len,
        fuse_qkv,
        fuse_gu,
        ..
    } = *cx;
    let f32d = |n: usize| TensorDesc::new(vec![n], DType::F32);
    let f16d = |n: usize| TensorDesc::new(vec![n], DType::F16);
    // scratch (sized to the per-layer max × batch; ops reallocate dst, so these are upper bounds)
    let hn = g.internal(f32d(batch * ne));
    // Native EXL3: the activation before and after each trellis `Linear`, in the rotated
    // basis, as wide as the widest input and output of the projections that use them.
    let exl3_rot = (!exl3_signs.is_empty()).then(|| Rotations {
        signs: exl3_signs,
        x_rot: g.internal(f32d(batch * ne.max(nff).max(max_qrow))),
        y_rot: g.internal(f32d(batch * ne.max(nff).max(max_qrow).max(max_kvrow))),
    });
    let q = g.internal(f32d(batch * max_qrow));
    let k = g.internal(f32d(batch * max_kvrow));
    let v = g.internal(f32d(batch * max_kvrow));
    // QkNorm+RoPE writes f16 (the GPU `qk_norm_rope` is f32-in→f16-out, can't be in place; the GPU
    // attention reads f16 q). q16/k16 hold the f16 normed+roped q/k for the q/k-norm (qwen3/gemma)
    // path; the llama RoPE-only path stays in f32 q/k. Free on the CPU (its store is f32 regardless).
    let q16 = g.internal(f16d(batch * max_qrow));
    let k16 = g.internal(f16d(batch * max_kvrow));
    let attn = g.internal(f32d(batch * max_qrow));
    // DeepSeek2 MLA scratch: mla_q (f32 query with [nope|rope] per head, roped by the kernel),
    // mla_k16 (f32 K row staging; cast to f16 only at WriteKv — raw wkv_a_mqa outputs exceed f16 max before RMSNorm), mla_kv_cmpr (f32 latent for norm), mla_rope (f32 k_pe).
    let mla_q = if mla_qrow > 0 {
        Some(g.internal(f32d(batch * mla_qrow)))
    } else {
        None
    };
    let mla_k16 = if mla_key_len > 0 {
        Some(g.internal(f32d(batch * mla_key_len)))
    } else {
        None
    };
    let mla_kv_cmpr = if c.deepseek2 {
        Some(g.internal(f32d(batch * c.kv_lora_rank)))
    } else {
        None
    };
    let mla_rope = if c.deepseek2 {
        Some(g.internal(f32d(batch * c.qk_rope_dim)))
    } else {
        None
    };
    // DeepSeek V4 scratch (docs/models/deepseek-v4.md § "The ratio-0 layer emit"), all f32 and
    // all `.max(1)`-guarded so a non-V4 model (`hc_mult`/`o_lora_rank`/… all 0) still gets
    // valid, harmlessly-tiny allocations — the same convention as the E2B/qwen35 scratch
    // above.
    //
    //   hcr[0..2]  [batch, hc_mult*n_embd]  the widened residual stream, PING-PONGED: every
    //              output element of `Op::HyperConnectPost` reads every `src` stream of its
    //              `residual`, so it cannot run in place. Each layer wraps exactly TWO
    //              sublayers, so the parity returns to `hcr[0]` at every layer boundary and
    //              the pair is a fixed a→b→a per layer rather than a running index.
    //   hc_normed  [batch, hc_mult*n_embd]  weightless RMSNorm of the stream, the mix input
    //   hc_mixes   [batch, (2+hc)*hc]       the mixing matmul's output (wrapping form)
    //   hc_hmixes  [batch, hc]              ditto for the model head (`gates: None`)
    //   hc_pre / hc_post   [batch, hc]      collapse weights / per-stream output gates
    //   hc_comb    [batch, hc, hc]          Sinkhorn-normalised mixing matrix
    let hcw = c.hc_mult * ne;
    // `hcr[0]` is where the stream stands at every layer boundary, so it is the one a partial
    // span carries (`hc_carry`).
    let hcr = [
        if hc_carry {
            g.input(f32d(batch * hcw))
        } else {
            g.internal(f32d(batch * hcw.max(1)))
        },
        g.internal(f32d(batch * hcw.max(1))),
    ];
    let hc_normed = g.internal(f32d(batch * hcw.max(1)));
    let hc_mixes = g.internal(f32d(batch * ((2 + c.hc_mult) * c.hc_mult).max(1)));
    let hc_hmixes = g.internal(f32d(batch * c.hc_mult.max(1)));
    let hc_pre = g.internal(f32d(batch * c.hc_mult.max(1)));
    let hc_post = g.internal(f32d(batch * c.hc_mult.max(1)));
    let hc_comb = g.internal(f32d(batch * (c.hc_mult * c.hc_mult).max(1)));
    //   d4_qa      [batch, q_lora_rank]     the normed low-rank query intermediate
    //   d4_kv      [batch, head_dim]        the single MQA key/value row
    //   d4_rq      [batch, n_head*rope_dim] the rope TAIL of every q head, packed
    //   d4_rkv     [batch, rope_dim]        the rope tail of the kv row
    //   d4_xg      [batch, hd_g]            one output-projection group's slice of `attn`
    //   d4_og      [batch, o_lora_rank]     that group's low-rank output
    //   d4_oa      [batch, o_group_count*o_lora_rank]  all groups' outputs, concatenated
    let d4_qa = g.internal(f32d(batch * c.q_lora_rank.max(1)));
    let d4_kv = g.internal(f32d(batch * c.head_dim.max(1)));
    let d4_rq = g.internal(f32d(batch * (nh * c.rope_dim).max(1)));
    let d4_rkv = g.internal(f32d(batch * c.rope_dim.max(1)));
    // `o_group_count` is 0 on every non-V4 model (and refused as 0 on a V4 one), so this is
    // the harmless-allocation guard the rest of this block uses, not a real division.
    let d4_hdg = (nh * c.head_dim).checked_div(c.o_group_count).unwrap_or(0);
    let d4_xg = g.internal(f32d(batch * d4_hdg.max(1)));
    let d4_og = g.internal(f32d(batch * c.o_lora_rank.max(1)));
    let d4_oa = g.internal(f32d(batch * (c.o_group_count * c.o_lora_rank).max(1)));
    // deepseek32 lightning-indexer scratch. All f32: the k row is LayerNormed (so it never
    // leaves f16 range) but staying f32 also keeps the `Rope → WriteKv` peephole off it —
    // that fusion only fires on an f16 rope dst, and its fused kernels have no NEOX build.
    //   ix_q    [batch, indexer_n_head * indexer_head_size]  queries, roped in place
    //   ix_k    [batch, indexer_head_size]                   the ONE shared key row (MQA)
    //   ix_w    [batch, indexer_n_head]                      per-head weights (indexer_proj·x)
    //   ix_topk [batch, top_k]                               i32 selected key indices
    //   ix_mask [batch, kv_len]                              additive score mask for Op::Mla
    // `ix_topk`/`ix_mask` are sized by the SELECTION, so they scale with the context, not with
    // the model: `batch * kv_len` f32 is the mask's whole cost (see `Op::TopkMask`).
    let ix_top_k = c.indexer_top_k.min(start_pos + batch);
    let (ix_q, ix_k, ix_w, ix_topk, ix_mask) = if c.deepseek32 {
        (
            Some(g.internal(f32d(batch * c.indexer_n_head * c.indexer_head_size))),
            Some(g.internal(f32d(batch * c.indexer_head_size))),
            Some(g.internal(f32d(batch * c.indexer_n_head))),
            Some(g.internal(TensorDesc::new(vec![batch * ix_top_k], DType::I32))),
            Some(g.internal(f32d(batch * (start_pos + batch)))),
        )
    } else {
        (None, None, None, None, None)
    };
    // Fused-QKV prefill staging: the wide GEMM writes [batch, qrow+2·kvrow] here, then three
    // CopyStrided ops split it into q/k/v. Decode (batch==1) skips it (offset GEMVs).
    let qkvbuf = if fuse_qkv && batch > 1 {
        Some(g.internal(f32d(batch * (max_qrow + 2 * max_kvrow))))
    } else {
        None
    };
    // Separate gate/up scratch, or one combined [batch, 2*nff] gu buffer when fused — declare
    // only the shape in use (Internal buffers are allocated by the backend even if never read).
    let (gbuf, ubuf, gubuf) = if fuse_gu {
        let gu = g.internal(f32d(batch * 2 * nff));
        (gu, gu, gu)
    } else {
        let gb = g.internal(f32d(batch * nff));
        let ub = g.internal(f32d(batch * nff));
        (gb, ub, gb)
    };
    let actbuf = g.internal(f32d(batch * nff));
    let sub = g.internal(f32d(batch * ne));
    // E2B per-layer embed scratch: gate `[npl]` and projected `[ne]`.
    let plg = g.internal(f32d(batch * npl.max(1)));
    let plp = g.internal(f32d(batch * ne));

    // diffusion-gemma dual-FFN scratch (see docs/models/diffusion-gemma.md's FFN wiring): the dense
    // branch's own output (`d_out`, before summing with the MoE branch), the router's own
    // input row (`router_tmp` — a DIFFERENT normalization of `attn_out` than either FFN
    // branch reads), the MoE branch's input (`moe_in`) and raw output (`moe_out`). Harmlessly
    // allocated (but unused) on every other arch, like the E2B/qwen35 scratch above.
    let d_out = g.internal(f32d(batch * ne));
    let router_tmp = g.internal(f32d(batch * ne));
    let moe_in = g.internal(f32d(batch * ne));
    let moe_out = g.internal(f32d(batch * ne));
    // qwen35moe shared-expert gate scratch: one raw (pre-sigmoid) logit per token, the
    // `Op::Linear(out_f=1)` output that `Op::MoeSharedExpertAdd` sigmoids — see its doc.
    // Harmlessly allocated (but unused) on every other arch, like the scratch above.
    let shexp_gate = g.internal(f32d(batch));

    // qwen35 attention out-gate scratch (the interleaved q+gate trap — see docs/models/qwen35.md):
    // `qg` holds the RAW `attn_q` projection (`[batch, nh*2*hd]`, q and gate interleaved per
    // head); `gate_a` holds the split-out gate, packed like `q` (`[batch, nh*hd]`), consumed by
    // the post-attention `GatedAct(Sigmoid)`. Unused (but harmlessly allocated) on every other
    // arch, exactly like the E2B scratch above.
    let qg = g.internal(f32d(batch * max_qrow * 2));
    let _gate_a = g.internal(f32d(batch * max_qrow));

    // qwen35 gated-DeltaNet mixer scratch (see docs/models/qwen35.md), reused across every DeltaNet
    // layer exactly like `hn`/`sub` above (qwen35's SSM dims are uniform across layers, unlike
    // gemma4's per-layer varying attention dims). `.max(1)`-guarded so a non-qwen35 model (every
    // q35_* dim is 0) still gets a valid, harmlessly-tiny allocation.
    let q35_cc = c.q35_conv_channels();
    let q35_di = c.ssm_d_inner;
    let q35_nk = c.q35_num_k_heads();
    let q35_kd = c.q35_head_k_dim();
    let q35_nv = c.q35_num_v_heads();
    let q35_vd = c.q35_head_v_dim();
    let q35_keydim = q35_nk * q35_kd;
    let dn_qkvbuf = g.internal(f32d(batch * q35_cc.max(1)));
    let dn_zbuf = g.internal(f32d(batch * q35_di.max(1)));
    let dn_convout = g.internal(f32d(batch * q35_cc.max(1)));
    let dn_qbuf = g.internal(f32d(batch * q35_keydim.max(1)));
    let dn_kbuf = g.internal(f32d(batch * q35_keydim.max(1)));
    let dn_vbuf = g.internal(f32d(batch * (q35_nv * q35_vd).max(1)));
    let dn_bbuf = g.internal(f32d(batch * q35_nv.max(1)));
    let dn_abuf = g.internal(f32d(batch * q35_nv.max(1)));
    let dn_out = g.internal(f32d(batch * (q35_nv * q35_vd).max(1)));
    // LFM3 scratch, declared only for LFM3: the short convolution's B | C | X in-projection and
    // its output, and the attention layers' per-head gate logits.
    let lfm_scratch = c.lfm3.then(|| {
        (
            g.internal(f32d(batch * 3 * ne)),
            g.internal(f32d(batch * ne)),
            g.internal(f32d(batch * nh)),
        )
    });

    Scratch {
        hn,
        exl3_rot,
        q,
        k,
        v,
        q16,
        k16,
        attn,
        mla_q,
        mla_k16,
        mla_kv_cmpr,
        mla_rope,
        hcw,
        hcr,
        hc_normed,
        hc_mixes,
        hc_hmixes,
        hc_pre,
        hc_post,
        hc_comb,
        d4_qa,
        d4_kv,
        d4_rq,
        d4_rkv,
        d4_xg,
        d4_og,
        d4_oa,
        ix_top_k,
        ix_q,
        ix_k,
        ix_w,
        ix_topk,
        ix_mask,
        qkvbuf,
        gbuf,
        ubuf,
        gubuf,
        actbuf,
        sub,
        plg,
        plp,
        d_out,
        router_tmp,
        moe_in,
        moe_out,
        shexp_gate,
        qg,
        q35_cc,
        q35_di,
        q35_nk,
        q35_kd,
        q35_nv,
        q35_vd,
        q35_keydim,
        dn_qkvbuf,
        dn_zbuf,
        dn_convout,
        dn_qbuf,
        dn_kbuf,
        dn_vbuf,
        dn_bbuf,
        dn_abuf,
        dn_out,
        lfm_scratch,
    }
}
