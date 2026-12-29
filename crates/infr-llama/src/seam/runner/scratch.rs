//! One graph's scratch tensors, declared once for all its layers.
use super::build::BuildCx;
use super::deltanet::DeltaScratch;
use super::dsv4::Dsv4Scratch;
use super::mamba2::{Mamba2Scratch, declare_mamba2_scratch};
use super::mla::IndexerScratch;
use super::{f16_2d, f32_2d, f32d};
use crate::Config;
use crate::seam::exl3::Rotations;
use infr_core::graph::Graph;
use infr_core::tensor::{DType, TensorDesc, TensorId};
use std::collections::HashMap;

/// DeepSeek V4's hyper-connection scratch: the widened residual stream and the mixing
/// buffers.
#[derive(Clone, Copy)]
pub(super) struct HcScratch {
    /// The stream's width, `hc_mult * n_embd`.
    pub(super) hcw: usize,
    pub(super) hcr: [TensorId; 2],
    pub(super) hc_normed: TensorId,
    pub(super) hc_mixes: TensorId,
    pub(super) hc_hmixes: TensorId,
    pub(super) hc_pre: TensorId,
    pub(super) hc_pre_prev: TensorId,
    pub(super) hc_post: TensorId,
    pub(super) hc_comb: TensorId,
    pub(super) hc_lo: TensorId,
    pub(super) hc_gate: TensorId,
    pub(super) hc_inject: TensorId,
}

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
    pub(super) mla_q_pad: Option<TensorId>,
    pub(super) mla_k16: Option<TensorId>,
    pub(super) mla_kv_cmpr: Option<TensorId>,
    pub(super) mla_rope: Option<TensorId>,
    pub(super) res_bank: Option<TensorId>,
    pub(super) res_cur: Option<TensorId>,
    pub(super) hc: HcScratch,
    pub(super) d4: Dsv4Scratch,
    pub(super) ix: IndexerScratch,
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
    pub(super) moe_latent: Option<TensorId>,
    pub(super) shexp_gate: TensorId,
    pub(super) qg: TensorId,
    pub(super) dn: DeltaScratch,
    pub(super) m2: Option<Mamba2Scratch>,
    pub(super) lfm_scratch: Option<(TensorId, TensorId, TensorId)>,
    pub(super) head_gate: Option<TensorId>,
    pub(super) par_attn: Option<TensorId>,
}

/// Declare them; the order fixes their tensor ids.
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
        has_disk_wqkv,
        fuse_gu,
        shexp_wgu,
        ..
    } = *cx;
    // scratch (sized to the per-layer max × batch; ops reallocate dst, so these are upper bounds)
    let hn = g.internal(f32_2d(batch, ne));
    let ffn_w = nff.max(c.shexp_ff);
    // Native EXL3: the activation before and after each trellis `Linear`, in the rotated
    // basis, as wide as the widest input and output of the projections that use them.
    let exl3_rot = (!exl3_signs.is_empty()).then(|| Rotations {
        signs: exl3_signs,
        x_rot: g.internal(f32_2d(batch, ne.max(ffn_w).max(max_qrow))),
        y_rot: g.internal(f32_2d(batch, ne.max(ffn_w).max(max_qrow).max(max_kvrow))),
    });
    let q = g.internal(f32_2d(batch, max_qrow));
    let k = g.internal(f32_2d(batch, max_kvrow));
    let v = g.internal(f32_2d(batch, max_kvrow));
    // The roped q and k are f16: QkNorm+RoPE (the GPU `qk_norm_rope` is f32-in→f16-out, can't be
    // in place) and RoPE alone both write `q16`/`k16`, and the GPU attention reads f16 q. Free on
    // the CPU (its store is f32 regardless).
    let q16 = g.internal(f16_2d(batch, max_qrow));
    let k16 = g.internal(f16_2d(batch, max_kvrow));
    let attn = g.internal(f32_2d(
        batch,
        max_qrow.max(c.max_n_head() * c.max_v_head_dim()),
    ));
    // DeepSeek2 MLA scratch: mla_q (f32 query with [nope|rope] per head, roped by the kernel),
    // mla_k16 (f32 K row staging; cast to f16 only at WriteKv — raw wkv_a_mqa outputs exceed f16 max before RMSNorm), mla_kv_cmpr (f32 latent for norm), mla_rope (f32 k_pe).
    let mla_q = if mla_qrow > 0 {
        Some(g.internal(f32_2d(batch, mla_qrow)))
    } else {
        None
    };
    let mla_q_pad =
        if mla_qrow > 0 && c.qk_rope_dim > 0 && (0..c.n_layer).any(|l| c.is_nope_layer(l)) {
            Some(g.internal(f32_2d(batch, mla_qrow)))
        } else {
            None
        };
    let mla_k16 = if mla_key_len > 0 {
        Some(g.internal(f32_2d(batch, mla_key_len)))
    } else {
        None
    };
    let mla_kv_cmpr = if c.has_mla() {
        Some(g.internal(f32_2d(batch, c.max_kv_lora_rank())))
    } else {
        None
    };
    let mla_rope = if c.has_mla() && c.qk_rope_dim > 0 {
        Some(g.internal(f32_2d(batch, c.qk_rope_dim)))
    } else {
        None
    };
    let (res_bank, res_cur) = if c.attn_res_block_size > 0 || c.zonos3 {
        let max_ckpt = if c.zonos3 {
            (2 * c.n_layer).max(1)
        } else {
            c.n_layer.div_ceil(c.attn_res_block_size).max(1)
        };
        (
            Some(g.internal(f32d(max_ckpt * batch * ne))),
            Some(g.internal(f32_2d(batch, ne))),
        )
    } else {
        (None, None)
    };
    let hc = declare_hc(g, c, batch, ne, hc_carry);
    let d4 = declare_dsv4(g, c, batch, nh);
    let ix = declare_indexer(g, c, batch, start_pos);
    // Fused-QKV prefill staging: the wide GEMM writes [batch, qrow+2·kvrow] here, then three
    // CopyStrided ops split it into q/k/v. Decode (batch==1) skips it (offset GEMVs).
    let qkvbuf = if (fuse_qkv || has_disk_wqkv.iter().any(|&x| x)) && batch > 1 {
        Some(g.internal(f32_2d(batch, max_qrow + 2 * max_kvrow)))
    } else {
        None
    };
    // Separate gate/up scratch, or one combined gu buffer when either dense gate/up or the MoE
    // shared expert's gate+up is fused — declare only the shape in use (Internal buffers are
    // allocated by the backend even if never read). The fused shared expert writes its
    // [batch, 2*shexp_ff] gate|up into `gbuf`, so `gbuf` must be at least that wide even when the
    // dense FFN is split (qwen35moe's `n_ff` equals `shexp_ff`).
    let gu_w = if fuse_gu || c.plamo2 || c.modern_bert || c.jina_bert_v2 {
        2 * ffn_w
    } else if shexp_wgu {
        ffn_w.max(2 * c.shexp_ff)
    } else {
        ffn_w
    };
    let (gbuf, ubuf, gubuf) = if fuse_gu || c.plamo2 || c.modern_bert {
        let gu = g.internal(f32_2d(batch, gu_w.max(1)));
        (gu, gu, gu)
    } else {
        let gb = g.internal(f32_2d(batch, gu_w.max(1)));
        let ub = g.internal(f32_2d(batch, ffn_w.max(1)));
        (gb, ub, gb)
    };
    let actbuf = g.internal(f32_2d(batch, ffn_w.max(1)));
    let sub = g.internal(f32_2d(batch, ne));
    // E2B per-layer embed scratch: gate `[npl]` and projected `[ne]`.
    let plg = g.internal(f32_2d(batch, npl.max(1)));
    let plp = g.internal(f32_2d(batch, ne));

    // diffusion-gemma dual-FFN scratch (see docs/models/diffusion-gemma.md's FFN wiring): the dense
    // branch's own output (`d_out`, before summing with the MoE branch), the router's own
    // input row (`router_tmp` — a DIFFERENT normalization of `attn_out` than either FFN
    // branch reads), the MoE branch's input (`moe_in`) and raw output (`moe_out`). Harmlessly
    // allocated (but unused) on every other arch, like the E2B scratch above and the qwen35
    // scratch below.
    let d_out = g.internal(f32_2d(batch, ne));
    let router_tmp = g.internal(f32_2d(batch, ne));
    let moe_in = g.internal(f32_2d(batch, ne));
    let moe_out = g.internal(f32_2d(batch, ne.max(c.moe_n_embd())));
    let moe_latent = (c.moe_latent_size > 0 || (c.hy_v4_flash && c.expert_latent_length > 0))
        .then(|| g.internal(f32_2d(batch, c.moe_n_embd())));
    // qwen35moe shared-expert gate scratch: one raw (pre-sigmoid) logit per token, the
    // `Op::Linear(out_f=1)` output that `Op::MoeSharedExpertAdd` sigmoids — see its doc.
    // Harmlessly allocated (but unused) on every other arch, like the scratch above.
    let shexp_gate = g.internal(f32_2d(batch, 1));

    // qwen35 attention out-gate scratch (the interleaved q+gate trap — see docs/models/qwen35.md):
    // `qg` holds the RAW `attn_q` projection (`[batch, nh*2*hd]`, q and gate interleaved per
    // head), and the query's `QkNormRope` and the post-attention `GatedAct(Sigmoid)` both read it
    // there, with a stride. Unused (but harmlessly allocated) on every other arch, exactly like
    // the E2B scratch above.
    let qg = g.internal(f32_2d(batch, max_qrow * 2));

    let dn = declare_delta(g, c, batch);
    let m2 = (c.nemotron_h || c.falcon_h1 || c.granite_hybrid || c.plamo2)
        .then(|| declare_mamba2_scratch(g, c, batch));
    // LFM scratch: the short convolution's B | C | X in-projection and its output (`lfm2`,
    // `lfm2moe`, `lfm3`), plus the attention layers' per-head gate logits (`lfm3` only).
    let lfm_scratch = (c.lfm2 || c.lfm3).then(|| {
        (
            g.internal(f32_2d(batch, 3 * ne)),
            g.internal(f32_2d(batch, ne)),
            g.internal(f32_2d(batch, if c.lfm3 { nh } else { 1 })),
        )
    });
    let head_gate = lfm_scratch
        .filter(|_| c.lfm3)
        .map(|(_, _, gate)| gate)
        .or_else(|| (c.step35 || c.zonos3).then(|| g.internal(f32_2d(batch, c.max_n_head()))));
    let par_attn = c.cohere2.then(|| g.internal(f32_2d(batch, ne)));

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
        mla_q_pad,
        mla_k16,
        mla_kv_cmpr,
        mla_rope,
        res_bank,
        res_cur,
        hc,
        d4,
        ix,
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
        moe_latent,
        shexp_gate,
        qg,
        dn,
        m2,
        lfm_scratch,
        head_gate,
        par_attn,
    }
}

/// The hyper-connection scratch, all f32. The internals are `.max(1)`-guarded so a non-V4 model
/// (`hc_mult` 0) still gets valid, harmlessly-tiny allocations — the same convention as the
/// E2B/qwen35 scratch. With `hc_carry`, `hcr[0]`, which carries a partial layer span's stream, is
/// an Input.
fn declare_hc(g: &mut Graph, c: &Config, batch: usize, ne: usize, hc_carry: bool) -> HcScratch {
    // DeepSeek V4 scratch (docs/models/deepseek-v4.md § "The ratio-0 layer emit").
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
            g.internal(f32_2d(batch, hcw.max(1)))
        },
        g.internal(f32_2d(batch, hcw.max(1))),
    ];
    let hc_normed = g.internal(f32_2d(batch, hcw.max(1)));
    let hc_mixes = g.internal(f32_2d(batch, ((2 + c.hc_mult) * c.hc_mult).max(1)));
    let hc_hmixes = g.internal(f32_2d(batch, c.hc_mult.max(1)));
    let hc_pre = g.internal(f32_2d(batch, c.hc_mult.max(1)));
    let hc_pre_prev = g.internal(f32_2d(batch, c.hc_mult.max(1)));
    let hc_post = g.internal(f32_2d(batch, c.hc_mult.max(1)));
    let hc_comb = g.internal(f32_2d(batch, (c.hc_mult * c.hc_mult).max(1)));
    let hc_lo = g.internal(f32_2d(batch, c.hc_low_rank.max(1)));
    let hc_gate = g.internal(f32_2d(batch, hcw.max(1)));
    let hc_inject = g.internal(f32_2d(batch, c.hc_mult.max(1)));
    HcScratch {
        hcw,
        hcr,
        hc_normed,
        hc_mixes,
        hc_hmixes,
        hc_pre,
        hc_pre_prev,
        hc_post,
        hc_comb,
        hc_lo,
        hc_gate,
        hc_inject,
    }
}

/// The DeepSeek V4 attention's scratch, `.max(1)`-guarded like [`declare_hc`]'s.
fn declare_dsv4(g: &mut Graph, c: &Config, batch: usize, nh: usize) -> Dsv4Scratch {
    //   d4_qa      [batch, q_lora_rank]     the normed low-rank query intermediate
    //   d4_kv      [batch, head_dim]        the single MQA key/value row
    //   d4_rq      [batch, n_head*rope_dim] the rope TAIL of every q head, packed
    //   d4_rkv     [batch, rope_dim]        the rope tail of the kv row
    //   d4_xg      [batch, hd_g]            one output-projection group's slice of `attn`
    //   d4_og      [batch, o_lora_rank]     that group's low-rank output
    //   d4_oa      [batch, o_group_count*o_lora_rank]  all groups' outputs, concatenated
    let d4_qa = g.internal(f32_2d(batch, c.q_lora_rank.max(1)));
    let d4_kv = g.internal(f32_2d(batch, c.head_dim.max(1)));
    let d4_rq = g.internal(f32_2d(batch, (nh * c.rope_dim).max(1)));
    let d4_rkv = g.internal(f32_2d(batch, c.rope_dim.max(1)));
    // `o_group_count` is 0 on every non-V4 model (and refused as 0 on a V4 one), so this is
    // the harmless-allocation guard the rest of this block uses, not a real division.
    let d4_hdg = (nh * c.head_dim).checked_div(c.o_group_count).unwrap_or(0);
    let d4_xg = g.internal(f32_2d(batch, d4_hdg.max(1)));
    let d4_og = g.internal(f32_2d(batch, c.o_lora_rank.max(1)));
    let d4_oa = g.internal(f32_2d(batch, (c.o_group_count * c.o_lora_rank).max(1)));
    Dsv4Scratch {
        d4_qa,
        d4_kv,
        d4_rq,
        d4_rkv,
        d4_xg,
        d4_og,
        d4_oa,
    }
}

/// Lightning-indexer scratch, declared for architectures that run an MLA lightning indexer
/// (`deepseek32`, `glm-dsa`).
fn declare_indexer(g: &mut Graph, c: &Config, batch: usize, start_pos: usize) -> IndexerScratch {
    // All f32: the k row is LayerNormed (so it never leaves f16 range) but staying f32 also
    // keeps the `Rope → WriteKv` peephole off it — that fusion only fires on an f16 rope dst,
    // and its fused kernels have no NEOX build.
    //   ix_q    [batch, indexer_n_head * indexer_head_size]  queries, roped in place
    //   ix_k    [batch, indexer_head_size]                   the ONE shared key row (MQA)
    //   ix_w    [batch, indexer_n_head]                      per-head weights (indexer_proj·x)
    //   ix_topk [batch, top_k]                               i32 selected key indices
    //   ix_mask [batch, kv_len]                              additive score mask for Op::Mla
    // `ix_topk`/`ix_mask` are sized by the SELECTION, so they scale with the context, not with
    // the model: `batch * kv_len` f32 is the mask's whole cost (see `Op::TopkMask`).
    let ix_top_k = c.indexer_top_k.min(start_pos + batch);
    if !c.has_indexer() || c.glm5_next {
        return IndexerScratch {
            ix_top_k,
            ix_q: None,
            ix_k: None,
            ix_w: None,
            ix_topk: None,
            ix_mask: None,
        };
    }
    let ix_q = g.internal(f32_2d(batch, c.indexer_n_head * c.indexer_head_size));
    let ix_k = g.internal(f32_2d(batch, c.indexer_head_size));
    let ix_w = g.internal(f32_2d(batch, c.indexer_n_head));
    let ix_topk = g.internal(TensorDesc::new(
        if batch > 1 {
            vec![batch, ix_top_k]
        } else {
            vec![ix_top_k]
        },
        DType::I32,
    ));
    let ix_mask = g.internal(f32_2d(batch, start_pos + batch));
    IndexerScratch {
        ix_top_k,
        ix_q: Some(ix_q),
        ix_k: Some(ix_k),
        ix_w: Some(ix_w),
        ix_topk: Some(ix_topk),
        ix_mask: Some(ix_mask),
    }
}

/// qwen35 gated-DeltaNet / KDA mixer scratch, reused across every recurrent linear-attention
/// layer exactly like `hn`/`sub`. `.max(1)`-guarded so models without either get harmless
/// minimal allocations.
fn declare_delta(g: &mut Graph, c: &Config, batch: usize) -> DeltaScratch {
    let (q35_cc, q35_di, q35_nk, q35_kd, q35_nv, q35_vd, a_width) = if c.is_kda() {
        let di = c.n_head * c.kda_head_dim;
        (
            3 * di,
            di,
            c.n_head,
            c.kda_head_dim,
            c.n_head,
            c.kda_head_dim,
            di,
        )
    } else {
        (
            c.q35_conv_channels(),
            c.ssm_d_inner,
            c.q35_num_k_heads(),
            c.q35_head_k_dim(),
            c.q35_num_v_heads(),
            c.q35_head_v_dim(),
            c.q35_num_v_heads(),
        )
    };
    let q35_keydim = q35_nk * q35_kd;
    let dn_qkvbuf = g.internal(f32_2d(batch, q35_cc.max(1)));
    let dn_zbuf = g.internal(f32_2d(batch, q35_di.max(1)));
    let dn_convout = g.internal(f32_2d(batch, q35_cc.max(1)));
    let dn_qbuf = g.internal(f32_2d(batch, q35_keydim.max(1)));
    let dn_kbuf = g.internal(f32_2d(batch, q35_keydim.max(1)));
    let dn_vbuf = g.internal(f32_2d(batch, (q35_nv * q35_vd).max(1)));
    let dn_bbuf = g.internal(f32_2d(batch, q35_nv.max(1)));
    let dn_abuf = g.internal(f32_2d(batch, a_width.max(1)));
    let dn_rank = g.internal(f32_2d(batch, c.kda_head_dim.max(1)));
    let dn_out = g.internal(f32_2d(batch, (q35_nv * q35_vd).max(1)));
    DeltaScratch {
        dn_qkvbuf,
        dn_zbuf,
        dn_convout,
        dn_qbuf,
        dn_kbuf,
        dn_vbuf,
        dn_bbuf,
        dn_abuf,
        dn_rank,
        dn_out,
        q35_cc,
        q35_di,
        q35_nk,
        q35_kd,
        q35_nv,
        q35_vd,
        q35_keydim,
    }
}
