//! Execution session and graph builder for `eagle3` (CPU, Vulkan, and Metal).

use super::{DrafterCore, check_batch_bounds, scatter_d2t_logits};
use crate::seam::runner::{f16_2d, f32_2d, f32d};
use crate::seam::weights::MixerW;
use crate::{Config, EngineConfig};
use anyhow::{Result as AResult, bail};
use infr_core::graph::{AttnMask, Graph, Op};
use infr_core::tensor::{DType, TensorDesc, TensorId};
use infr_gguf::Gguf;

/// Output from one `eagle3` decoder forward pass over `batch` tokens.
#[derive(Debug, Clone)]
pub struct Eagle3StepOutput {
    /// Pre-`output_norm` hidden states `[batch * n_embd]`, fed back as `inp_g` on the next
    /// draft step (`res->t_h_nextn` in `eagle3.cpp`).
    pub h_next: Vec<f32>,
    /// Post-`output_norm` hidden states `[batch * n_embd]`.
    pub hidden_normed: Vec<f32>,
    /// Target-vocabulary logits `[batch * vocab]` (scattered via `d2t` when present), or empty
    /// if the checkpoint omits `output.weight` and inherits the target LM head.
    pub logits: Vec<f32>,
}

/// Stateful execution session for `arch = "eagle3"` on CPU or Vulkan.
pub struct Eagle3Session {
    core: DrafterCore,
}

/// Backwards-compatible alias for [`Eagle3Session`].
pub type Eagle3CpuSession = Eagle3Session;

impl Eagle3Session {
    pub(crate) fn open_cpu(
        g: &Gguf,
        cfg: &Config,
        ec: &std::sync::Arc<EngineConfig>,
        token_embd: Option<&[f32]>,
        max_ctx: usize,
    ) -> AResult<Self> {
        if !cfg.eagle3 {
            bail!("expected eagle3 config");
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
        if !cfg.eagle3 {
            bail!("expected eagle3 config");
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
        if !cfg.eagle3 {
            bail!("expected eagle3 config");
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

    /// Record dispatched Metal kernels on the underlying backend.
    #[cfg(target_os = "macos")]
    pub fn observe_dispatches(&self, on: bool) {
        if let Some(mtl) = &self.core.metal {
            mtl.observe_dispatches(on);
        }
    }

    /// Return the Metal kernel names dispatched since observation was enabled.
    #[cfg(target_os = "macos")]
    pub fn dispatched_kernel_names(&self) -> Vec<&'static str> {
        self.core
            .metal
            .as_ref()
            .map_or_else(Vec::new, |mtl| mtl.dispatched_kernel_names())
    }

    /// Encode fused 3-layer target hidden features (`[batch, 3 * target_hidden_size]`) into draft
    /// hidden dimension (`[batch, n_embd]`) via optional `enc.output_norm` + `fc.weight`.
    pub fn encode_target_features(&self, target_features: &[f32]) -> AResult<Vec<f32>> {
        let enc_in = 3 * self.core.c.target_hidden_size;
        if enc_in == 0 || !target_features.len().is_multiple_of(enc_in) {
            bail!(
                "target_features length {} is not a multiple of 3 * target_hidden_size ({enc_in})",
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
        let fc = dec.fc.expect("eagle3 declares fc");
        let fc_in = if self.core.c.norm_before_fc {
            let norm_w = dec
                .enc_output_norm
                .expect("eagle3 norm_before_fc declares enc.output_norm");
            let normed = g.internal(f32_2d(batch, enc_in));
            g.push(Op::RmsNorm {
                x: inp,
                weight: norm_w,
                dst: normed,
                rows: batch as u32,
                dim: enc_in as u32,
                eps: self.core.eps,
            });
            normed
        } else {
            inp
        };
        let out = g.output(f32d(batch * self.core.ne));
        g.push(Op::Linear {
            x: fc_in,
            weight: fc,
            dst: out,
            m: batch as u32,
            in_f: enc_in as u32,
            out_f: self.core.ne as u32,
            w_off: 0,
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

    /// Run one EAGLE-3 decoder step using the checkpoint's own `token_embd.weight`.
    pub fn forward_step(
        &mut self,
        tokens: &[u32],
        inp_g: &[f32],
        start_pos: usize,
    ) -> AResult<Eagle3StepOutput> {
        let token_embds = self.core.gather_tokens(tokens)?;
        self.forward_step_with_embds(&token_embds, inp_g, start_pos)
    }

    /// Run one EAGLE-3 decoder step with externally provided token embeddings (`[batch * n_embd]`)
    /// and fused target/previous hidden states `inp_g` (`[batch * n_embd]`).
    pub fn forward_step_with_embds(
        &mut self,
        token_embds: &[f32],
        inp_g: &[f32],
        start_pos: usize,
    ) -> AResult<Eagle3StepOutput> {
        let ne = self.core.ne;
        if !token_embds.len().is_multiple_of(ne) || token_embds.len() != inp_g.len() {
            bail!(
                "eagle3 token_embds ({}) and inp_g ({}) must have equal length and divide by n_embd ({ne})",
                token_embds.len(),
                inp_g.len()
            );
        }
        let batch = token_embds.len() / ne;
        check_batch_bounds(batch, start_pos, self.core.max_ctx)?;

        let mut g = Graph::new();
        let inp_embd = g.input(f32d(batch * ne));
        let inp_g_id = g.input(f32d(batch * ne));
        let pos_id = g.input(TensorDesc::new(vec![batch], DType::I32));
        let rf_id = self.core.rf_buf.as_ref().map(|(_, n)| g.input(f32d(*n)));
        let (ks, vs) = self.core.declare_kv_inputs(&mut g);
        let dec = self.core.declare_weights(&mut g, batch);

        let lw = &dec.lw[0];
        let MixerW::Attn(ref aw) = lw.mixer else {
            unreachable!("eagle3 layer 0 uses plain attention");
        };
        let an = lw.attn_norm.expect("eagle3 declares blk.0.attn_norm");
        let an2 = lw.attn_norm_2.expect("eagle3 declares blk.0.attn_norm_2");
        let embd_norm = g.internal(f32_2d(batch, ne));
        g.push(Op::RmsNorm {
            x: inp_embd,
            weight: an,
            dst: embd_norm,
            rows: batch as u32,
            dim: ne as u32,
            eps: self.core.eps,
        });
        let g_norm = g.internal(f32_2d(batch, ne));
        g.push(Op::RmsNorm {
            x: inp_g_id,
            weight: an2,
            dst: g_norm,
            rows: batch as u32,
            dim: ne as u32,
            eps: self.core.eps,
        });
        let inp_sa = if self.core.c.norm_before_residual {
            g_norm
        } else {
            inp_g_id
        };
        let concat_w = 2 * ne;
        let concat = g.internal(f32_2d(batch, concat_w));
        g.push(Op::CopyStrided {
            src: embd_norm,
            src_off: 0,
            src_stride: ne as u32,
            dst: concat,
            dst_off: 0,
            dst_stride: concat_w as u32,
            rows: batch as u32,
            n: ne as u32,
        });
        g.push(Op::CopyStrided {
            src: g_norm,
            src_off: 0,
            src_stride: ne as u32,
            dst: concat,
            dst_off: ne as u32,
            dst_stride: concat_w as u32,
            rows: batch as u32,
            n: ne as u32,
        });

        let nh = self.core.c.n_head;
        let nkv = self.core.c.n_kv;
        let hd = self.core.c.head_dim;
        let qrow = nh * hd;
        let kvrow = nkv * hd;
        let q = g.internal(f32_2d(batch, qrow));
        let k = g.internal(f32_2d(batch, kvrow));
        let v = g.internal(f32_2d(batch, kvrow));
        g.push(Op::Linear {
            x: concat,
            weight: aw.wq,
            dst: q,
            m: batch as u32,
            in_f: concat_w as u32,
            out_f: qrow as u32,
            w_off: 0,
        });
        g.push(Op::Linear {
            x: concat,
            weight: aw.wk.expect("eagle3 declares blk.0.attn_k"),
            dst: k,
            m: batch as u32,
            in_f: concat_w as u32,
            out_f: kvrow as u32,
            w_off: 0,
        });
        g.push(Op::Linear {
            x: concat,
            weight: aw.wv.expect("eagle3 declares blk.0.attn_v"),
            dst: v,
            m: batch as u32,
            in_f: concat_w as u32,
            out_f: kvrow as u32,
            w_off: 0,
        });
        let q16 = g.internal(f16_2d(batch, qrow));
        let k16 = g.internal(f16_2d(batch, kvrow));
        let theta = self.core.c.rope_theta;
        let rope_dim = self.core.c.rope_dim as u32;
        g.push(Op::Rope {
            x: q,
            positions: pos_id,
            dst: q16,
            rows: batch as u32,
            n_head: nh as u32,
            head_dim: hd as u32,
            rope_dim,
            theta,
            freq_factors: rf_id,
            x_stride: 0,
            x_off: 0,
            bias: None,
            neox: false,
            backward: false,
        });
        g.push(Op::Rope {
            x: k,
            positions: pos_id,
            dst: k16,
            rows: batch as u32,
            n_head: nkv as u32,
            head_dim: hd as u32,
            rope_dim,
            theta,
            freq_factors: rf_id,
            x_stride: 0,
            x_off: 0,
            bias: None,
            neox: false,
            backward: false,
        });
        g.push(Op::WriteKv {
            src: k16,
            cache: ks[0],
            rows: batch as u32,
            row_stride: kvrow as u32,
            pos: start_pos as u32,
            src_off: 0,
            src_stride: 0,
            bias: None,
        });
        g.push(Op::WriteKv {
            src: v,
            cache: vs[0],
            rows: batch as u32,
            row_stride: kvrow as u32,
            pos: start_pos as u32,
            src_off: 0,
            src_stride: 0,
            bias: None,
        });
        let attn = g.internal(f32_2d(batch, qrow));
        g.push(Op::Attention {
            q: q16,
            k_cache: ks[0],
            v_cache: vs[0],
            dst: attn,
            rows: batch as u32,
            kv_len: (start_pos + batch) as u32,
            n_head: nh as u32,
            n_kv: nkv as u32,
            head_dim: hd as u32,
            scale: 1.0 / (hd as f32).sqrt(),
            mask: AttnMask::Causal,
            pos: start_pos as u32,
            sinks: None,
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
        let ffn_inp = g.internal(f32_2d(batch, ne));
        g.push(Op::Add {
            a: attn_proj,
            b: inp_sa,
            dst: ffn_inp,
            n: (batch * ne) as u32,
        });
        let post_attn_norm = g.internal(f32_2d(batch, ne));
        g.push(Op::RmsNorm {
            x: ffn_inp,
            weight: lw.ffn_norm.expect("eagle3 declares blk.0.ffn_norm"),
            dst: post_attn_norm,
            rows: batch as u32,
            dim: ne as u32,
            eps: self.core.eps,
        });
        let ffn_out = g.internal(f32_2d(batch, ne));
        self.core
            .emit_dense_ffn(&mut g, lw, post_attn_norm, ffn_out, batch, self.core.c.n_ff);
        let h_next_id = g.output(f32d(batch * ne));
        g.push(Op::Add {
            a: ffn_out,
            b: ffn_inp,
            dst: h_next_id,
            n: (batch * ne) as u32,
        });
        let out_norm_w = dec.w_out_norm.expect("eagle3 declares output_norm");
        let hidden_normed_id = g.output(f32d(batch * ne));
        g.push(Op::RmsNorm {
            x: h_next_id,
            weight: out_norm_w,
            dst: hidden_normed_id,
            rows: batch as u32,
            dim: ne as u32,
            eps: self.core.eps,
        });
        let out_vocab = self.core.c.effective_output_vocab();
        let logits_id = dec.w_lm.map(|w_lm| {
            let lid = g.output(f32d(batch * out_vocab));
            g.push(Op::Linear {
                x: hidden_normed_id,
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
        let mut h_next = vec![0.0f32; batch * ne];
        let mut hidden_normed = vec![0.0f32; batch * ne];
        let mut raw_logits = if logits_id.is_some() {
            vec![0.0f32; batch * out_vocab]
        } else {
            Vec::new()
        };
        let mut outputs: Vec<(TensorId, &mut [u8])> = vec![
            (h_next_id, bytemuck::cast_slice_mut(&mut h_next)),
            (
                hidden_normed_id,
                bytemuck::cast_slice_mut(&mut hidden_normed),
            ),
        ];
        if let Some(lid) = logits_id {
            outputs.push((lid, bytemuck::cast_slice_mut(&mut raw_logits)));
        }
        self.core.run(
            &mut g,
            &dec,
            Some((&ks, &vs)),
            rf_id,
            &[
                (inp_embd, bytemuck::cast_slice(token_embds)),
                (inp_g_id, bytemuck::cast_slice(inp_g)),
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
        Ok(Eagle3StepOutput {
            h_next,
            hidden_normed,
            logits,
        })
    }
}
