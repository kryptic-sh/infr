//! The plain attention mixer's emit (`MixerW::Attn`): projections, rope, KV writes, the attention
//! and the output projection.
use super::MixerCtx;
use crate::hadamard::Site;
use crate::seam::weights::{AttnW, LayerW};
use infr_core::graph::{Activation, Graph, Op};
use infr_core::tensor::TensorId;

/// The plain attention mixer's scratch tensors.
#[derive(Clone, Copy)]
pub(super) struct AttnScratch {
    pub(super) qkvbuf: Option<TensorId>,
    pub(super) k: TensorId,
    pub(super) v: TensorId,
    pub(super) qg: TensorId,
    pub(super) k16: TensorId,
    pub(super) v_ones: Option<TensorId>,
    pub(super) q_positions: TensorId,
    pub(super) fuse_qkv: bool,
}

/// One plain attention layer's widths, rope and KV source.
#[derive(Clone, Copy)]
pub(super) struct AttnLayer {
    pub(super) qrow: usize,
    pub(super) kvrow: usize,
    pub(super) hd: usize,
    pub(super) nkv: usize,
    pub(super) own_kv: bool,
    pub(super) kv_src: usize,
    pub(super) nope: bool,
    pub(super) rope_dim: usize,
    pub(super) layer_ff: Option<TensorId>,
    pub(super) l2norm: Option<TensorId>,
    pub(super) scale: f32,
}

/// The graph builder's linear-layer helper, as `emit_attention` takes it.
pub(super) type Lin<'a> =
    dyn Fn(&mut Graph, TensorId, TensorId, TensorId, usize, usize, usize) + 'a;

/// Emit a plain attention layer's mixer (`MixerW::Attn`): the projections, rope, the KV writes,
/// the attention and the output projection into `sub`.
pub(super) fn emit_attention(
    g: &mut Graph,
    cx: &MixerCtx<'_>,
    scratch: &AttnScratch,
    layer: &AttnLayer,
    lw: &LayerW,
    aw: &AttnW,
    lin: &Lin<'_>,
) {
    let MixerCtx {
        c,
        batch,
        start_pos,
        ne,
        nh,
        eps,
        hn,
        sub,
        q,
        q16,
        attn,
        positions,
        k_cache,
        v_cache,
        l,
        mix_x,
        theta,
        mask,
        hadamard,
        hfold,
        lfm_scratch,
        ..
    } = *cx;
    let AttnScratch {
        qkvbuf,
        k,
        v,
        qg,
        k16,
        v_ones,
        q_positions,
        fuse_qkv,
    } = *scratch;
    let AttnLayer {
        qrow,
        kvrow,
        hd,
        nkv,
        own_kv,
        kv_src,
        nope,
        rope_dim,
        layer_ff,
        l2norm,
        scale,
    } = *layer;
    if let Some(qkv) = qkvbuf {
        // Fused QKV (prefill): ONE wide GEMM over the concatenated weight — the separate
        // q/k/v GEMMs are narrow-n and underfill the GPU — then split rows into q/k/v.
        let stride = (qrow + 2 * kvrow) as u32;
        g.push(Op::Linear {
            x: mix_x,
            weight: aw.wq,
            dst: qkv,
            m: batch as u32,
            in_f: ne as u32,
            out_f: stride,
            w_off: 0,
        });
        for (dst, off, n) in [
            (q, 0u32, qrow as u32),
            (k, qrow as u32, kvrow as u32),
            (v, (qrow + kvrow) as u32, kvrow as u32),
        ] {
            g.push(Op::CopyStrided {
                src: qkv,
                src_off: off,
                src_stride: stride,
                dst,
                dst_off: 0,
                dst_stride: n,
                rows: batch as u32,
                n,
            });
        }
    } else if fuse_qkv {
        // Fused QKV (decode): three offset GEMVs into the concatenated weight — the same
        // dispatch count as the split form, no staging copies.
        for (dst, off, n) in [
            (q, 0usize, qrow),
            (k, qrow * ne, kvrow),
            (v, (qrow + kvrow) * ne, kvrow),
        ] {
            g.push(Op::Linear {
                x: mix_x,
                weight: aw.wq,
                dst,
                m: batch as u32,
                in_f: ne as u32,
                out_f: n as u32,
                w_off: off as u32,
            });
        }
    } else if c.attn_out_gate {
        // qwen35 attention layers pack q + a SIGMOID output gate INTERLEAVED per head in
        // `attn_q` (`[h0 q(hd) | h0 gate(hd) | h1 q | h1 gate | …]`, NOT two contiguous
        // blocks — see docs/models/qwen35.md). Project into `qg` (width 2*qrow) then split each
        // head's two halves into the packed `q` / `gate_a` scratch.
        g.push(Op::Linear {
            x: mix_x,
            weight: aw.wq,
            dst: qg,
            m: batch as u32,
            in_f: ne as u32,
            out_f: (qrow * 2) as u32,
            w_off: 0,
        });
        // qwen35 attn_out_gate: QkNormRope reads q from qg with stride,
        // GatedAct(sigmoid) reads gate from qg with stride.
        // No CopyStrided needed — both ops consume qg directly.
    } else {
        lin(g, mix_x, aw.wq, q, batch, ne, qrow);
    }
    // Qwen2 q-bias: `q += qb` after the projection (all three projection paths converge on
    // `q` here), before RoPE. `Wx + b`.
    if let Some(qb) = aw.qb {
        g.push(Op::AddBias {
            x: q,
            bias: qb,
            dst: q,
            rows: batch as u32,
            n: qrow as u32,
        });
    }
    if own_kv {
        if !fuse_qkv {
            lin(
                g,
                mix_x,
                aw.wk
                    .expect("a layer that owns its KV always loads attn_k (has_wk)"),
                k,
                batch,
                ne,
                kvrow,
            );
            // V projection, or (gemma4 full layers) V = the raw K projection, copied BEFORE
            // K is QK-normed + RoPE'd.
            match aw.wv {
                Some(wv) => lin(g, mix_x, wv, v, batch, ne, kvrow),
                None => g.push(Op::Copy {
                    src: k,
                    src_off: 0,
                    dst: v,
                    dst_off: 0,
                    n: (batch * kvrow) as u32,
                }),
            }
        }
        // Qwen2 k/v-bias: `k += kb`, `v += vb` after the projections (here q/k/v are all
        // materialized in every path — fused prefill/decode projected k/v above, the split
        // form just did), BEFORE the K RoPE and the V-norm/WriteKv. Emitted before the K
        // QkNormRope so that op stays adjacent to its WriteKv (see below).
        if let Some(kb) = aw.kb {
            g.push(Op::AddBias {
                x: k,
                bias: kb,
                dst: k,
                rows: batch as u32,
                n: kvrow as u32,
            });
        }
        if let Some(vb) = aw.vb {
            g.push(Op::AddBias {
                x: v,
                bias: vb,
                dst: v,
                rows: batch as u32,
                n: kvrow as u32,
            });
        }
        // gemma4 weightless per-head RMSNorm on V (= x/rms) before caching. Emitted BEFORE
        // the K QkNormRope so that op stays ADJACENT to its WriteKv — the shared fusion
        // (`infr_core::fusion::plan_kv_write`) only fuses an immediately-following
        // pair, and the record-once decode path REQUIRES the K write fused (a
        // standalone f16 WriteKv has no dyn kernel). V only depends on the raw K
        // projection, so the order is free.
        if let Some(ones) = v_ones {
            g.push(Op::QkNorm {
                x: v,
                weight: Some(ones),
                dst: v,
                rows: batch as u32,
                n_head: nkv as u32,
                head_dim: hd as u32,
                eps,
                x_stride: 0,
            });
        }
        // K: fused QkNorm+RoPE (qwen3/gemma) → f16 `k16`, else RoPE alone (llama) in-place f32.
        let k_write = match aw.k_norm {
            Some(kn) => {
                g.push(Op::QkNormRope {
                    x: k,
                    weight: kn,
                    positions,
                    dst: k16,
                    rows: batch as u32,
                    n_head: nkv as u32,
                    head_dim: hd as u32,
                    rope_dim: rope_dim as u32,
                    theta,
                    eps,
                    freq_factors: layer_ff,
                    x_stride: 0,
                });
                k16
            }
            None if nope => {
                // NoPE layer (llama4 global, smollm3): NO rope, NO L2-norm — the
                // reference caches the RAW K projection. `Op::Copy` is a
                // value-preserving cast here (CPU stores every buffer as f32
                // regardless of declared dtype, so this is a no-op there; Vulkan's
                // WriteKv/attention kernels require the f16 scratch, and the adapter's
                // `Op::Copy` lowering casts f32→f16 instead of a raw byte copy when
                // src/dst dtypes differ).
                g.push(Op::Copy {
                    src: k,
                    src_off: 0,
                    dst: k16,
                    dst_off: 0,
                    n: (batch * nkv * hd) as u32,
                });
                k16
            }
            None => {
                // llama (no k-norm): interleaved RoPE straight to the f16 scratch — the
                // same fused shape as the qk-norm path, so the Vulkan peephole redirects
                // the write into the KV cache and the decode replays via rope_f16_dyn.
                g.push(Op::Rope {
                    x: k,
                    positions,
                    dst: k16,
                    rows: batch as u32,
                    n_head: nkv as u32,
                    head_dim: hd as u32,
                    rope_dim: rope_dim as u32,
                    theta,
                    freq_factors: layer_ff,
                    x_stride: 0,
                    // llama-family NORM (interleaved) rope. `Config::permute_qk_neox`
                    // is what makes this reproduce NEOX for a rotate-half GGUF.
                    neox: false,
                    backward: false,
                });
                // llama4 rope layer: weightless per-head L2-norm on the roped K.
                if let Some(ones) = l2norm {
                    g.push(Op::QkNorm {
                        x: k16,
                        weight: Some(ones),
                        dst: k16,
                        rows: batch as u32,
                        n_head: nkv as u32,
                        head_dim: hd as u32,
                        eps,
                        x_stride: 0,
                    });
                }
                k16
            }
        };
        g.push(Op::WriteKv {
            src: k_write,
            cache: k_cache[l],
            rows: batch as u32,
            row_stride: kvrow as u32,
            pos: start_pos as u32,
        });
        g.push(Op::WriteKv {
            src: v,
            cache: v_cache[l],
            rows: batch as u32,
            row_stride: kvrow as u32,
            pos: start_pos as u32,
        });
    }
    // Q: fused QkNorm+RoPE (qwen3/gemma) → f16 `q16`, else RoPE alone (llama) in-place f32.
    let q_attn = match aw.q_norm {
        Some(qn) => {
            // Interleaved q+g buffer: skip CopyStrided, QkNormRope reads from qg with stride.
            let (q_src, q_stride) = if c.attn_out_gate {
                (qg, (nh * 2 * hd) as u32)
            } else {
                (q, 0)
            };
            g.push(Op::QkNormRope {
                x: q_src,
                weight: qn,
                positions: q_positions,
                dst: q16,
                rows: batch as u32,
                n_head: nh as u32,
                head_dim: hd as u32,
                rope_dim: rope_dim as u32,
                theta,
                eps,
                freq_factors: layer_ff,
                x_stride: q_stride,
            });
            q16
        }
        None if nope => {
            // NoPE layer (llama4 global, smollm3): Q is UNROPED — cast the raw f32
            // projection into q16 the same way K does above (`Op::Copy`,
            // value-preserving; see its doc there). llama4's reference multiplies Q by
            // an attention-temperature scale here; it is exactly 1.0 only below
            // `Config::faithful_ctx_limit`, which is why the context is capped there.
            // smollm3's applies none.
            g.push(Op::Copy {
                src: q,
                src_off: 0,
                dst: q16,
                dst_off: 0,
                n: (batch * nh * hd) as u32,
            });
            q16
        }
        None => {
            // llama: Q roped to the f16 scratch (the attention kernels read f16 q).
            g.push(Op::Rope {
                x: q,
                positions: q_positions,
                dst: q16,
                rows: batch as u32,
                n_head: nh as u32,
                head_dim: hd as u32,
                rope_dim: rope_dim as u32,
                theta,
                freq_factors: layer_ff,
                x_stride: 0,
                neox: false,
                backward: false,
            });
            // llama4 rope layer: weightless per-head L2-norm on the roped Q.
            if let Some(ones) = l2norm {
                g.push(Op::QkNorm {
                    x: q16,
                    weight: Some(ones),
                    dst: q16,
                    rows: batch as u32,
                    n_head: nh as u32,
                    head_dim: hd as u32,
                    eps,
                    x_stride: 0,
                });
            }
            q16
        }
    };
    #[cfg(feature = "mutations")]
    let (attn_pos, kv_len) = crate::mutation::attention_span(c, start_pos, batch);
    #[cfg(not(feature = "mutations"))]
    let (attn_pos, kv_len) = (start_pos as u32, (start_pos + batch) as u32);
    g.push(Op::Attention {
        q: q_attn,
        k_cache: k_cache[kv_src],
        v_cache: v_cache[kv_src],
        dst: attn,
        rows: batch as u32,
        kv_len,
        n_head: nh as u32,
        n_kv: nkv as u32,
        head_dim: hd as u32,
        scale,
        mask,
        pos: attn_pos,
        sinks: None,
        key_bias: None,
        comp: None,
    });
    // LFM3: one sigmoid gate per head, projected from the attention input and applied
    // to that head's output before the o-projection.
    if let Some(hg) = aw.head_gate {
        let (_, _, gate) = lfm_scratch.expect("an LFM3 attention layer declares its scratch");
        g.push(Op::Linear {
            x: hn,
            weight: hg,
            dst: gate,
            m: batch as u32,
            in_f: ne as u32,
            out_f: nh as u32,
            w_off: 0,
        });
        g.push(Op::HeadGate {
            x: attn,
            gate,
            dst: attn,
            rows: batch as u32,
            n_head: nh as u32,
            head_dim: hd as u32,
        });
    }
    // qwen35: per-head SIGMOID output gate applied to the attention output BEFORE the
    // o-projection (`gate_a` was split out of the interleaved `attn_q` projection above).
    if c.attn_out_gate {
        g.push(Op::GatedAct {
            gate: qg, // read gate directly from interleaved q+g buffer
            up: attn,
            dst: attn,
            rows: batch as u32,
            nff: qrow as u32,
            act: Activation::Sigmoid,
            up_off: 0,
            up_stride: 0,
            gate_stride: (nh * 2 * hd) as u32, // per-row stride in qg
            gate_block_width: (2 * hd) as u32, // query+gate block per head
            swiglu_clamp: None,
        });
    }
    // bitnet SubLN: RMSNorm the concatenated-heads attention output (`attn`, width
    // `qrow` = n_head*head_dim = n_embd) BEFORE the o-projection — matches llama.cpp's
    // `build_bitnet` (`attn_sub_norm` applied to `cur` right before `build_lora_mm(wo)`).
    if let Some(asn) = lw.attn_sub_norm {
        g.push(Op::RmsNorm {
            x: attn,
            weight: asn,
            dst: attn,
            rows: batch as u32,
            dim: qrow as u32,
            eps,
        });
    }
    let out_x = match &hadamard {
        Some(h) if hfold(Site::MixerOut) => h.forward(g, attn, batch, qrow),
        _ => attn,
    };
    lin(g, out_x, aw.wo, sub, batch, qrow, ne);
}
