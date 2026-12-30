//! Execution session and graph builder for `gemma4-assistant` (CPU, Vulkan, and Metal).

use super::{DrafterCore, check_batch_bounds};
use crate::seam::runner::{f16_2d, f32_2d, f32d};
use crate::seam::weights::MixerW;
use crate::{Config, EngineConfig};
use anyhow::{Result as AResult, anyhow, bail};
use infr_core::graph::{AttnMask, Graph, Op};
use infr_core::tensor::{DType, TensorDesc};
use infr_gguf::Gguf;

/// Output from one `gemma4-assistant` decoder forward pass over `batch` tokens.
#[derive(Debug, Clone)]
pub struct Gemma4AssistantStepOutput {
    /// Target-vocabulary logits `[batch * vocab]` via tied `token_embd.weight`.
    pub logits: Vec<f32>,
    /// Projected next hidden state `[batch * n_embd_out]` via `nextn.post_projection.weight`.
    pub h_next: Vec<f32>,
}

/// Stateful execution session for `arch = "gemma4-assistant"` on CPU or Vulkan.
pub struct Gemma4AssistantSession {
    core: DrafterCore,
}

/// Backwards-compatible alias for [`Gemma4AssistantSession`].
pub type Gemma4AssistantCpuSession = Gemma4AssistantSession;

impl Gemma4AssistantSession {
    pub(crate) fn open_cpu(
        g: &Gguf,
        cfg: &Config,
        ec: &std::sync::Arc<EngineConfig>,
        token_embd: Option<&[f32]>,
        max_ctx: usize,
    ) -> AResult<Self> {
        if !cfg.gemma4_assistant {
            bail!("expected gemma4-assistant config");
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
        if !cfg.gemma4_assistant {
            bail!("expected gemma4-assistant config");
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
        if !cfg.gemma4_assistant {
            bail!("expected gemma4-assistant config");
        }
        Ok(Self {
            core: DrafterCore::open_metal(g, cfg, ec, token_embd, max_ctx)?,
        })
    }

    /// Maximum context length allocated for this drafter session's shared KV cache.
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

    /// Seed the shared target KV slot for SWA (`is_swa == true`) or full attention
    /// (`is_swa == false`) with post-RoPE / post-norm target K and V rows (`[rows * n_kv * hd]`)
    /// starting at `start_pos`.
    pub fn seed_shared_kv(
        &mut self,
        is_swa: bool,
        k_data: &[f32],
        v_data: &[f32],
        start_pos: usize,
    ) -> AResult<()> {
        let src_l = (0..self.core.c.n_layer)
            .find(|&l| self.core.c.is_swa_layer(l) == is_swa)
            .ok_or_else(|| anyhow!("no assistant layer with is_swa={is_swa}"))?;
        let kvrow = self.core.c.layer_n_kv(src_l) * self.core.c.layer_head_dim(src_l);
        if !k_data.len().is_multiple_of(kvrow) || k_data.len() != v_data.len() {
            bail!(
                "shared KV slice lengths ({}, {}) must match and divide by row width {kvrow}",
                k_data.len(),
                v_data.len()
            );
        }
        let rows = k_data.len() / kvrow;
        check_batch_bounds(rows, start_pos, self.core.max_ctx)?;

        let mut g = Graph::new();
        let k_in = g.input(f32d(rows * kvrow));
        let v_in = g.input(f32d(rows * kvrow));
        let (ks, vs) = self.core.declare_kv_inputs(&mut g);
        let dec = self.core.declare_weights(&mut g, 1);
        g.push(Op::WriteKv {
            src: k_in,
            cache: ks[src_l],
            rows: rows as u32,
            row_stride: kvrow as u32,
            pos: start_pos as u32,
            src_off: 0,
            src_stride: 0,
            bias: None,
        });
        g.push(Op::WriteKv {
            src: v_in,
            cache: vs[src_l],
            rows: rows as u32,
            row_stride: kvrow as u32,
            pos: start_pos as u32,
            src_off: 0,
            src_stride: 0,
            bias: None,
        });
        self.core.run(
            &mut g,
            &dec,
            Some((&ks, &vs)),
            None,
            &[
                (k_in, bytemuck::cast_slice(k_data)),
                (v_in, bytemuck::cast_slice(v_data)),
            ],
            &mut [],
        )
    }

    /// Run one Gemma 4 Assistant decoder step over unscaled target token embeddings
    /// `target_embds` (`[batch * n_embd_out]`) and previous target/assistant hidden state `inp_h`
    /// (`[batch * n_embd_out]`), attending against `kv_len` rows of seeded target SWA/full KV.
    pub fn forward_step(
        &mut self,
        target_embds: &[f32],
        inp_h: &[f32],
        kv_len: usize,
        start_pos: usize,
    ) -> AResult<Gemma4AssistantStepOutput> {
        let backbone = self.core.c.n_embd_out;
        if !target_embds.len().is_multiple_of(backbone) || target_embds.len() != inp_h.len() {
            bail!(
                "gemma4-assistant target_embds ({}) and inp_h ({}) must match and divide by embedding_length_out ({backbone})",
                target_embds.len(),
                inp_h.len()
            );
        }
        let batch = target_embds.len() / backbone;
        if batch == 0 || kv_len == 0 || kv_len > self.core.max_ctx || start_pos + batch > kv_len {
            bail!(
                "invalid assistant span batch={batch}, start_pos={start_pos}, kv_len={kv_len}, max_ctx={}",
                self.core.max_ctx
            );
        }

        let mut g = Graph::new();
        let x_raw = g.input(f32d(batch * backbone));
        let h_in = g.input(f32d(batch * backbone));
        let pos_id = g.input(TensorDesc::new(vec![batch], DType::I32));
        let rf_id = self.core.rf_buf.as_ref().map(|(_, n)| g.input(f32d(*n)));
        let (ks, vs) = self.core.declare_kv_inputs(&mut g);
        let dec = self.core.declare_weights(&mut g, batch);

        let x_scaled = g.internal(f32_2d(batch, backbone));
        g.push(Op::Scale {
            x: x_raw,
            dst: x_scaled,
            s: (backbone as f32).sqrt(),
            n: (batch * backbone) as u32,
        });
        let concat_w = 2 * backbone;
        let xh = g.internal(f32_2d(batch, concat_w));
        g.push(Op::CopyStrided {
            src: x_scaled,
            src_off: 0,
            src_stride: backbone as u32,
            dst: xh,
            dst_off: 0,
            dst_stride: concat_w as u32,
            rows: batch as u32,
            n: backbone as u32,
        });
        g.push(Op::CopyStrided {
            src: h_in,
            src_off: 0,
            src_stride: backbone as u32,
            dst: xh,
            dst_off: backbone as u32,
            dst_stride: concat_w as u32,
            rows: batch as u32,
            n: backbone as u32,
        });
        let ne = self.core.ne;
        let mut hidden = g.internal(f32_2d(batch, ne));
        g.push(Op::Linear {
            x: xh,
            weight: dec
                .nextn_proj_pre
                .expect("gemma4-assistant declares blk.0.nextn.pre_projection"),
            dst: hidden,
            m: batch as u32,
            in_f: concat_w as u32,
            out_f: ne as u32,
            w_off: 0,
        });

        for (l, lw) in dec.lw.iter().enumerate() {
            let MixerW::Attn(ref aw) = lw.mixer else {
                unreachable!("gemma4-assistant uses Q-only attention");
            };
            let swa = self.core.c.is_swa_layer(l);
            let nh = self.core.c.layer_n_head(l);
            let nkv = self.core.c.layer_n_kv(l);
            let hd = self.core.c.layer_head_dim(l);
            let qrow = nh * hd;
            let src_l = self.core.c.kv_src_layer(l);
            let norm_in = g.internal(f32_2d(batch, ne));
            g.push(Op::RmsNorm {
                x: hidden,
                weight: lw.attn_norm.expect("gemma4-assistant declares attn_norm"),
                dst: norm_in,
                rows: batch as u32,
                dim: ne as u32,
                eps: self.core.eps,
            });
            let q_raw = g.internal(f32_2d(batch, qrow));
            g.push(Op::Linear {
                x: norm_in,
                weight: aw.wq,
                dst: q_raw,
                m: batch as u32,
                in_f: ne as u32,
                out_f: qrow as u32,
                w_off: 0,
            });
            let q16 = g.internal(f16_2d(batch, qrow));
            g.push(Op::QkNormRope {
                x: q_raw,
                weight: aw.q_norm.expect("gemma4-assistant declares attn_q_norm"),
                positions: pos_id,
                dst: q16,
                rows: batch as u32,
                n_head: nh as u32,
                head_dim: hd as u32,
                rope_dim: self.core.c.layer_rope_dim(l) as u32,
                theta: self.core.c.layer_rope_theta(l),
                eps: self.core.eps,
                freq_factors: if swa { None } else { rf_id },
                x_stride: 0,
                x_off: 0,
                x_head_stride: 0,
            });
            let attn = g.internal(f32_2d(batch, qrow));
            g.push(Op::Attention {
                q: q16,
                k_cache: ks[src_l],
                v_cache: vs[src_l],
                dst: attn,
                rows: batch as u32,
                kv_len: kv_len as u32,
                n_head: nh as u32,
                n_kv: nkv as u32,
                head_dim: hd as u32,
                scale: 1.0,
                mask: if swa {
                    AttnMask::SlidingWindow(self.core.c.swa_window)
                } else {
                    AttnMask::Causal
                },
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
            let attn_post = g.internal(f32_2d(batch, ne));
            g.push(Op::RmsNorm {
                x: attn_proj,
                weight: lw
                    .post_attn
                    .expect("gemma4-assistant declares post_attention_norm"),
                dst: attn_post,
                rows: batch as u32,
                dim: ne as u32,
                eps: self.core.eps,
            });
            let attn_res = g.internal(f32_2d(batch, ne));
            g.push(Op::Add {
                a: attn_post,
                b: hidden,
                dst: attn_res,
                n: (batch * ne) as u32,
            });
            let ffn_in = g.internal(f32_2d(batch, ne));
            g.push(Op::RmsNorm {
                x: attn_res,
                weight: lw.ffn_norm.expect("gemma4-assistant declares ffn_norm"),
                dst: ffn_in,
                rows: batch as u32,
                dim: ne as u32,
                eps: self.core.eps,
            });
            let ffn_out = g.internal(f32_2d(batch, ne));
            self.core.emit_dense_ffn(
                &mut g,
                lw,
                ffn_in,
                ffn_out,
                batch,
                self.core.c.layer_n_ff(l),
            );
            let ffn_post = g.internal(f32_2d(batch, ne));
            g.push(Op::RmsNorm {
                x: ffn_out,
                weight: lw
                    .post_ffw
                    .expect("gemma4-assistant declares post_ffw_norm"),
                dst: ffn_post,
                rows: batch as u32,
                dim: ne as u32,
                eps: self.core.eps,
            });
            let next_hidden = g.internal(f32_2d(batch, ne));
            g.push(Op::Add {
                a: ffn_post,
                b: attn_res,
                dst: next_hidden,
                n: (batch * ne) as u32,
            });
            let scale = self.core.stable.out_scale[l]
                .expect("gemma4-assistant declares layer_output_scale");
            g.push(Op::Scale {
                x: next_hidden,
                dst: next_hidden,
                s: scale,
                n: (batch * ne) as u32,
            });
            hidden = next_hidden;
        }

        let normed = g.internal(f32_2d(batch, ne));
        g.push(Op::RmsNorm {
            x: hidden,
            weight: dec
                .w_out_norm
                .expect("gemma4-assistant declares output_norm"),
            dst: normed,
            rows: batch as u32,
            dim: ne as u32,
            eps: self.core.eps,
        });
        let logits_id = g.output(f32d(batch * self.core.c.vocab));
        g.push(Op::Linear {
            x: normed,
            weight: dec.w_lm.expect("gemma4-assistant declares token_embd"),
            dst: logits_id,
            m: batch as u32,
            in_f: ne as u32,
            out_f: self.core.c.vocab as u32,
            w_off: 0,
        });
        let h_next_id = g.output(f32d(batch * backbone));
        g.push(Op::Linear {
            x: normed,
            weight: dec
                .nextn_proj_post
                .expect("gemma4-assistant declares nextn.post_projection"),
            dst: h_next_id,
            m: batch as u32,
            in_f: ne as u32,
            out_f: backbone as u32,
            w_off: 0,
        });

        let positions: Vec<i32> = (start_pos as i32..(start_pos + batch) as i32).collect();
        let mut logits = vec![0.0f32; batch * self.core.c.vocab];
        let mut h_next = vec![0.0f32; batch * backbone];
        self.core.run(
            &mut g,
            &dec,
            Some((&ks, &vs)),
            rf_id,
            &[
                (x_raw, bytemuck::cast_slice(target_embds)),
                (h_in, bytemuck::cast_slice(inp_h)),
                (pos_id, bytemuck::cast_slice(&positions)),
            ],
            &mut [
                (logits_id, bytemuck::cast_slice_mut(&mut logits)),
                (h_next_id, bytemuck::cast_slice_mut(&mut h_next)),
            ],
        )?;
        Ok(Gemma4AssistantStepOutput { logits, h_next })
    }
}
