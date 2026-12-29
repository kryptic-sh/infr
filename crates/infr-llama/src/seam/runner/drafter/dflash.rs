//! Execution session and graph builder for base `dflash` (CPU, Vulkan, and Metal).

use super::{DrafterCore, check_batch_bounds, scatter_d2t_logits};
use crate::seam::runner::{f16_2d, f32_2d, f32d};
use crate::seam::weights::MixerW;
use crate::{Config, EngineConfig};
use anyhow::{Result as AResult, bail};
use infr_core::graph::{AttnMask, Graph, Op};
use infr_core::tensor::{DType, TensorDesc, TensorId};
use infr_gguf::Gguf;

/// Output from one `dflash` draft-block forward pass over `batch` tokens.
#[derive(Debug, Clone)]
pub struct DflashDraftOutput {
    /// Post-`output_norm` hidden states `[batch * n_embd]`.
    pub hidden: Vec<f32>,
    /// Target-vocabulary logits `[batch * vocab]` (scattered via `d2t` when present), or empty
    /// if the checkpoint omits `output.weight` and inherits the target LM head.
    pub logits: Vec<f32>,
}

/// Stateful execution session for base `arch = "dflash"` on CPU or Vulkan.
pub struct DflashSession {
    core: DrafterCore,
}

/// Backwards-compatible alias for [`DflashSession`].
pub type DflashCpuSession = DflashSession;

impl DflashSession {
    pub(crate) fn open_cpu(
        g: &Gguf,
        cfg: &Config,
        ec: &std::sync::Arc<EngineConfig>,
        token_embd: Option<&[f32]>,
        max_ctx: usize,
    ) -> AResult<Self> {
        if !cfg.dflash {
            bail!("expected dflash config");
        }
        Ok(Self {
            core: DrafterCore::open_cpu(g, cfg, ec, token_embd, max_ctx)?,
        })
    }

    #[cfg(not(target_os = "macos"))]
    pub(crate) fn open_vulkan(
        g: &Gguf,
        cfg: &Config,
        ec: &std::sync::Arc<EngineConfig>,
        token_embd: Option<&[f32]>,
        max_ctx: usize,
    ) -> AResult<Self> {
        if !cfg.dflash {
            bail!("expected dflash config");
        }
        Ok(Self {
            core: DrafterCore::open_vulkan(g, cfg, ec, token_embd, max_ctx)?,
        })
    }

    #[cfg(target_os = "macos")]
    pub(crate) fn open_metal(
        g: &Gguf,
        cfg: &Config,
        ec: &std::sync::Arc<EngineConfig>,
        token_embd: Option<&[f32]>,
        max_ctx: usize,
    ) -> AResult<Self> {
        if !cfg.dflash {
            bail!("expected dflash config");
        }
        Ok(Self {
            core: DrafterCore::open_metal(g, cfg, ec, token_embd, max_ctx)?,
        })
    }

    /// True if this session has a `token_embd.weight` table of its own.
    pub fn has_own_token_embd(&self) -> bool {
        self.core.token_embd.is_some()
    }

    /// True if this session has an `output.weight` LM head of its own.
    pub fn has_own_lm_head(&self) -> bool {
        self.core.stable.has_lm_head
    }

    /// Maximum context length allocated for this drafter session's KV cache.
    pub fn max_ctx(&self) -> usize {
        self.core.max_ctx
    }

    /// Encode concatenated target hidden features (`[batch, target_layers.len() * n_embd]`) via
    /// `fc.weight` followed by `enc.output_norm.weight`.
    pub fn encode_target_features(&self, target_features: &[f32]) -> AResult<Vec<f32>> {
        let enc_in = self.core.c.target_layers.len() * self.core.ne;
        if enc_in == 0 || !target_features.len().is_multiple_of(enc_in) {
            bail!(
                "target_features length {} is not a multiple of target_layers * n_embd ({enc_in})",
                target_features.len()
            );
        }
        let batch = target_features.len() / enc_in;
        if batch == 0 {
            bail!("encode_target_features requires at least 1 token");
        }
        let mut g = Graph::new();
        let inp = g.input(f32d(batch * enc_in));
        let dec = self.core.declare_weights(&mut g, batch);
        let fc = dec.fc.expect("dflash declares fc");
        let norm_w = dec
            .enc_output_norm
            .expect("dflash declares enc.output_norm");
        let projected = g.internal(f32_2d(batch, self.core.ne));
        g.push(Op::Linear {
            x: inp,
            weight: fc,
            dst: projected,
            m: batch as u32,
            in_f: enc_in as u32,
            out_f: self.core.ne as u32,
            w_off: 0,
        });
        let out = g.output(f32d(batch * self.core.ne));
        g.push(Op::RmsNorm {
            x: projected,
            weight: norm_w,
            dst: out,
            rows: batch as u32,
            dim: self.core.ne as u32,
            eps: self.core.eps,
        });
        let mut encoded = vec![0.0f32; batch * self.core.ne];
        self.core.run(
            &mut g,
            &dec,
            None,
            None,
            &[(inp, bytemuck::cast_slice(target_features))],
            &mut [(out, bytemuck::cast_slice_mut(&mut encoded))],
        )?;
        Ok(encoded)
    }

    /// Project fused target features through `fc` + `enc.output_norm` and inject K/V states into
    /// all drafter layers' KV caches starting at `start_pos`. Returns `inp_g` (`[batch, n_embd]`).
    pub fn inject_target_kv(
        &mut self,
        target_features: &[f32],
        start_pos: usize,
    ) -> AResult<Vec<f32>> {
        let enc_in = self.core.c.target_layers.len() * self.core.ne;
        if enc_in == 0 || !target_features.len().is_multiple_of(enc_in) {
            bail!(
                "target_features length {} is not a multiple of target_layers * n_embd ({enc_in})",
                target_features.len()
            );
        }
        let batch = target_features.len() / enc_in;
        check_batch_bounds(batch, start_pos, self.core.max_ctx)?;

        let mut g = Graph::new();
        let inp = g.input(f32d(batch * enc_in));
        let pos_id = g.input(TensorDesc::new(vec![batch], DType::I32));
        let rf_id = self.core.rf_buf.as_ref().map(|(_, n)| g.input(f32d(*n)));
        let (ks, vs) = self.core.declare_kv_inputs(&mut g);
        let dec = self.core.declare_weights(&mut g, batch);

        let fc = dec.fc.expect("dflash declares fc");
        let norm_w = dec
            .enc_output_norm
            .expect("dflash declares enc.output_norm");
        let projected = g.internal(f32_2d(batch, self.core.ne));
        g.push(Op::Linear {
            x: inp,
            weight: fc,
            dst: projected,
            m: batch as u32,
            in_f: enc_in as u32,
            out_f: self.core.ne as u32,
            w_off: 0,
        });
        let inp_g_id = g.output(f32d(batch * self.core.ne));
        g.push(Op::RmsNorm {
            x: projected,
            weight: norm_w,
            dst: inp_g_id,
            rows: batch as u32,
            dim: self.core.ne as u32,
            eps: self.core.eps,
        });

        let nkv = self.core.c.n_kv;
        let hd = self.core.c.head_dim;
        let kvrow = nkv * hd;
        for (l, lw) in dec.lw.iter().enumerate() {
            let MixerW::Attn(ref aw) = lw.mixer else {
                unreachable!("dflash uses plain attention");
            };
            let wk = aw.wk.expect("dflash declares blk.attn_k");
            let kn = aw.k_norm.expect("dflash declares blk.attn_k_norm");
            let k_raw = g.internal(f32_2d(batch, kvrow));
            g.push(Op::Linear {
                x: inp_g_id,
                weight: wk,
                dst: k_raw,
                m: batch as u32,
                in_f: self.core.ne as u32,
                out_f: kvrow as u32,
                w_off: 0,
            });
            let v_src = if let Some(wv) = aw.wv {
                let v_raw = g.internal(f32_2d(batch, kvrow));
                g.push(Op::Linear {
                    x: inp_g_id,
                    weight: wv,
                    dst: v_raw,
                    m: batch as u32,
                    in_f: self.core.ne as u32,
                    out_f: kvrow as u32,
                    w_off: 0,
                });
                v_raw
            } else {
                let v_norm = g.internal(f32_2d(batch, kvrow));
                g.push(Op::QkNorm {
                    x: k_raw,
                    weight: Some(dec.ones.v.expect("dflash shared KV declares v_ones")),
                    dst: v_norm,
                    rows: batch as u32,
                    n_head: nkv as u32,
                    head_dim: hd as u32,
                    eps: self.core.eps,
                    x_stride: 0,
                });
                v_norm
            };
            let k16 = g.internal(f16_2d(batch, kvrow));
            g.push(Op::QkNormRope {
                x: k_raw,
                weight: kn,
                positions: pos_id,
                dst: k16,
                rows: batch as u32,
                n_head: nkv as u32,
                head_dim: hd as u32,
                rope_dim: self.core.c.layer_rope_dim(l) as u32,
                theta: self.core.c.layer_rope_theta(l),
                eps: self.core.eps,
                freq_factors: rf_id,
                x_stride: 0,
                x_off: 0,
                x_head_stride: 0,
            });
            g.push(Op::WriteKv {
                src: k16,
                cache: ks[l],
                rows: batch as u32,
                row_stride: kvrow as u32,
                pos: start_pos as u32,
                src_off: 0,
                src_stride: 0,
                bias: None,
            });
            g.push(Op::WriteKv {
                src: v_src,
                cache: vs[l],
                rows: batch as u32,
                row_stride: kvrow as u32,
                pos: start_pos as u32,
                src_off: 0,
                src_stride: 0,
                bias: None,
            });
        }

        let positions: Vec<i32> = (start_pos as i32..(start_pos + batch) as i32).collect();
        let mut inp_g = vec![0.0f32; batch * self.core.ne];
        self.core.run(
            &mut g,
            &dec,
            Some((&ks, &vs)),
            rf_id,
            &[
                (inp, bytemuck::cast_slice(target_features)),
                (pos_id, bytemuck::cast_slice(&positions)),
            ],
            &mut [(inp_g_id, bytemuck::cast_slice_mut(&mut inp_g))],
        )?;
        Ok(inp_g)
    }

    /// Run a draft block over `tokens` using the checkpoint's own `token_embd.weight`.
    pub fn draft_tokens(&mut self, tokens: &[u32], start_pos: usize) -> AResult<DflashDraftOutput> {
        let embds = self.core.gather_tokens(tokens)?;
        self.draft_embds(&embds, start_pos)
    }

    /// Run a draft block over raw token embeddings `[batch * n_embd]` starting at `start_pos`
    /// (attending over `[0..start_pos + batch)`, including any previously injected target K/V rows).
    /// Applies `token_embd_norm.weight` and `embedding_scale` automatically when configured,
    /// matching `dflash.cpp`'s `get_tok_embd` consumption.
    pub fn draft_embds(&mut self, embds: &[f32], start_pos: usize) -> AResult<DflashDraftOutput> {
        let ne = self.core.ne;
        if !embds.len().is_multiple_of(ne) {
            bail!(
                "dflash embds length {} is not divisible by n_embd ({ne})",
                embds.len()
            );
        }
        let batch = embds.len() / ne;
        check_batch_bounds(batch, start_pos, self.core.max_ctx)?;

        let mut g = Graph::new();
        let inp_id = g.input(f32d(batch * ne));
        let pos_id = g.input(TensorDesc::new(vec![batch], DType::I32));
        let rf_id = self.core.rf_buf.as_ref().map(|(_, n)| g.input(f32d(*n)));
        let (ks, vs) = self.core.declare_kv_inputs(&mut g);
        let dec = self.core.declare_weights(&mut g, batch);

        let mut hidden = g.internal(f32_2d(batch, ne));
        g.push(Op::Copy {
            src: inp_id,
            src_off: 0,
            dst: hidden,
            dst_off: 0,
            n: (batch * ne) as u32,
        });
        if let Some(tn) = dec.tok_norm {
            g.push(Op::RmsNorm {
                x: hidden,
                weight: tn,
                dst: hidden,
                rows: batch as u32,
                dim: ne as u32,
                eps: self.core.eps,
            });
        }
        if self.core.c.embedding_scale != 0.0 {
            g.push(Op::Scale {
                x: hidden,
                dst: hidden,
                s: self.core.c.embedding_scale,
                n: (batch * ne) as u32,
            });
        }

        let nh = self.core.c.n_head;
        let nkv = self.core.c.n_kv;
        let hd = self.core.c.head_dim;
        let qrow = nh * hd;
        let kvrow = nkv * hd;
        let attn_scale = if self.core.c.attention_scale != 0.0 {
            self.core.c.attention_scale
        } else {
            1.0 / (hd as f32).sqrt()
        };

        for (l, lw) in dec.lw.iter().enumerate() {
            let MixerW::Attn(ref aw) = lw.mixer else {
                unreachable!("dflash uses plain attention");
            };
            let an = lw.attn_norm.expect("dflash declares blk.attn_norm");
            let noise_norm = g.internal(f32_2d(batch, ne));
            g.push(Op::RmsNorm {
                x: hidden,
                weight: an,
                dst: noise_norm,
                rows: batch as u32,
                dim: ne as u32,
                eps: self.core.eps,
            });
            let q_raw = g.internal(f32_2d(batch, qrow));
            let k_raw = g.internal(f32_2d(batch, kvrow));
            g.push(Op::Linear {
                x: noise_norm,
                weight: aw.wq,
                dst: q_raw,
                m: batch as u32,
                in_f: ne as u32,
                out_f: qrow as u32,
                w_off: 0,
            });
            g.push(Op::Linear {
                x: noise_norm,
                weight: aw.wk.expect("dflash declares blk.attn_k"),
                dst: k_raw,
                m: batch as u32,
                in_f: ne as u32,
                out_f: kvrow as u32,
                w_off: 0,
            });
            let v_src = if let Some(wv) = aw.wv {
                let v_raw = g.internal(f32_2d(batch, kvrow));
                g.push(Op::Linear {
                    x: noise_norm,
                    weight: wv,
                    dst: v_raw,
                    m: batch as u32,
                    in_f: ne as u32,
                    out_f: kvrow as u32,
                    w_off: 0,
                });
                v_raw
            } else {
                let v_norm = g.internal(f32_2d(batch, kvrow));
                g.push(Op::QkNorm {
                    x: k_raw,
                    weight: Some(dec.ones.v.expect("dflash shared KV declares v_ones")),
                    dst: v_norm,
                    rows: batch as u32,
                    n_head: nkv as u32,
                    head_dim: hd as u32,
                    eps: self.core.eps,
                    x_stride: 0,
                });
                v_norm
            };
            let q16 = g.internal(f16_2d(batch, qrow));
            let k16 = g.internal(f16_2d(batch, kvrow));
            let rope_dim = self.core.c.layer_rope_dim(l) as u32;
            let theta = self.core.c.layer_rope_theta(l);
            g.push(Op::QkNormRope {
                x: q_raw,
                weight: aw.q_norm.expect("dflash declares attn_q_norm"),
                positions: pos_id,
                dst: q16,
                rows: batch as u32,
                n_head: nh as u32,
                head_dim: hd as u32,
                rope_dim,
                theta,
                eps: self.core.eps,
                freq_factors: rf_id,
                x_stride: 0,
                x_off: 0,
                x_head_stride: 0,
            });
            g.push(Op::QkNormRope {
                x: k_raw,
                weight: aw.k_norm.expect("dflash declares attn_k_norm"),
                positions: pos_id,
                dst: k16,
                rows: batch as u32,
                n_head: nkv as u32,
                head_dim: hd as u32,
                rope_dim,
                theta,
                eps: self.core.eps,
                freq_factors: rf_id,
                x_stride: 0,
                x_off: 0,
                x_head_stride: 0,
            });
            g.push(Op::WriteKv {
                src: k16,
                cache: ks[l],
                rows: batch as u32,
                row_stride: kvrow as u32,
                pos: start_pos as u32,
                src_off: 0,
                src_stride: 0,
                bias: None,
            });
            g.push(Op::WriteKv {
                src: v_src,
                cache: vs[l],
                rows: batch as u32,
                row_stride: kvrow as u32,
                pos: start_pos as u32,
                src_off: 0,
                src_stride: 0,
                bias: None,
            });

            let swa = self.core.c.is_swa_layer(l);
            let mask = if self.core.c.non_causal && swa {
                AttnMask::BidirectionalLeftWindow(self.core.c.swa_window)
            } else if self.core.c.non_causal {
                AttnMask::Canvas { lo: 0 }
            } else if swa {
                AttnMask::SlidingWindow(self.core.c.swa_window)
            } else {
                AttnMask::Causal
            };
            let attn = g.internal(f32_2d(batch, qrow));
            g.push(Op::Attention {
                q: q16,
                k_cache: ks[l],
                v_cache: vs[l],
                dst: attn,
                rows: batch as u32,
                kv_len: (start_pos + batch) as u32,
                n_head: nh as u32,
                n_kv: nkv as u32,
                head_dim: hd as u32,
                scale: attn_scale,
                mask,
                pos: start_pos as u32,
                sinks: aw.sinks,
                key_bias: None,
                comp: None,
            });
            let attn_proj = g.internal(f32_2d(batch, ne));
            g.push(Op::Linear {
                x: attn,
                weight: aw.wo,
                dst: attn_proj,
                m: batch as u32,
                in_f: qrow as u32,
                out_f: ne as u32,
                w_off: 0,
            });
            if self.core.c.attn_value_scale != 0.0 {
                g.push(Op::Scale {
                    x: attn_proj,
                    dst: attn_proj,
                    s: self.core.c.attn_value_scale,
                    n: (batch * ne) as u32,
                });
            }
            if let Some(pa) = lw.post_attn {
                g.push(Op::RmsNorm {
                    x: attn_proj,
                    weight: pa,
                    dst: attn_proj,
                    rows: batch as u32,
                    dim: ne as u32,
                    eps: self.core.eps,
                });
            }
            let ffn_inp = g.internal(f32_2d(batch, ne));
            g.push(Op::Add {
                a: attn_proj,
                b: hidden,
                dst: ffn_inp,
                n: (batch * ne) as u32,
            });
            let ffn_normed = g.internal(f32_2d(batch, ne));
            g.push(Op::RmsNorm {
                x: ffn_inp,
                weight: lw.ffn_norm.expect("dflash declares ffn_norm"),
                dst: ffn_normed,
                rows: batch as u32,
                dim: ne as u32,
                eps: self.core.eps,
            });
            let ffn_out = g.internal(f32_2d(batch, ne));
            self.core.emit_dense_ffn(
                &mut g,
                lw,
                ffn_normed,
                ffn_out,
                batch,
                self.core.c.layer_n_ff(l),
            );
            if let Some(pf) = lw.post_ffw {
                g.push(Op::RmsNorm {
                    x: ffn_out,
                    weight: pf,
                    dst: ffn_out,
                    rows: batch as u32,
                    dim: ne as u32,
                    eps: self.core.eps,
                });
            }
            let next_hidden = g.internal(f32_2d(batch, ne));
            g.push(Op::Add {
                a: ffn_out,
                b: ffn_inp,
                dst: next_hidden,
                n: (batch * ne) as u32,
            });
            if let Some(s) = self.core.stable.out_scale[l] {
                g.push(Op::Scale {
                    x: next_hidden,
                    dst: next_hidden,
                    s,
                    n: (batch * ne) as u32,
                });
            }
            hidden = next_hidden;
        }

        let hidden_id = g.output(f32d(batch * ne));
        g.push(Op::RmsNorm {
            x: hidden,
            weight: dec.w_out_norm.expect("dflash declares output_norm"),
            dst: hidden_id,
            rows: batch as u32,
            dim: ne as u32,
            eps: self.core.eps,
        });
        let out_vocab = self.core.c.effective_output_vocab();
        let logits_id = dec.w_lm.map(|w_lm| {
            let lid = g.output(f32d(batch * out_vocab));
            g.push(Op::Linear {
                x: hidden_id,
                weight: w_lm,
                dst: lid,
                m: batch as u32,
                in_f: ne as u32,
                out_f: out_vocab as u32,
                w_off: 0,
            });
            lid
        });

        let positions: Vec<i32> = (start_pos as i32..(start_pos + batch) as i32).collect();
        let mut hidden_out = vec![0.0f32; batch * ne];
        let mut raw_logits = if logits_id.is_some() {
            vec![0.0f32; batch * out_vocab]
        } else {
            Vec::new()
        };
        let mut outputs: Vec<(TensorId, &mut [u8])> =
            vec![(hidden_id, bytemuck::cast_slice_mut(&mut hidden_out))];
        if let Some(lid) = logits_id {
            outputs.push((lid, bytemuck::cast_slice_mut(&mut raw_logits)));
        }
        self.core.run(
            &mut g,
            &dec,
            Some((&ks, &vs)),
            rf_id,
            &[
                (inp_id, bytemuck::cast_slice(embds)),
                (pos_id, bytemuck::cast_slice(&positions)),
            ],
            &mut outputs,
        )?;
        let logits =
            if let (Some(d2t), true) = (self.core.stable.d2t.as_deref(), logits_id.is_some()) {
                scatter_d2t_logits(&raw_logits, d2t, self.core.c.vocab, batch)
            } else {
                raw_logits
            };
        Ok(DflashDraftOutput {
            hidden: hidden_out,
            logits,
        })
    }
}
