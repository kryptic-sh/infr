//! Backend-agnostic graph builders and sessions for speculative drafter architectures
//! (`eagle3`, `dflash`, `gemma4-assistant`) on CPU, Vulkan, and Metal.

mod dflash;
mod eagle3;
mod gemma4_assistant;

pub use dflash::{DflashCpuSession, DflashDraftOutput, DflashSession};
pub use eagle3::{Eagle3CpuSession, Eagle3Session, Eagle3StepOutput};
pub use gemma4_assistant::{
    Gemma4AssistantCpuSession, Gemma4AssistantSession, Gemma4AssistantStepOutput,
};

use super::f32_2d;
use super::session_init::session_stable;
use super::weight_order::{DeclareCtx, Declared, LoadCtx, declare_weights, load_weights};
use crate::seam::BindWeight;
use crate::seam::binders::cpu_upload_bind;
#[cfg(not(target_os = "macos"))]
use crate::seam::binders::vulkan_upload_bind;
use crate::seam::kv_size::{kv_init_allocs, kv_row_elems, kv_rows_at, kv_side_elems};
use crate::seam::weights::{FfnW, LayerW, SeamWeights, SessionStable};
use crate::{Config, EngineConfig};
use anyhow::{Result as AResult, anyhow, bail};
use infr_core::backend::{Backend, Bindings, Buffer, BufferUsage};
use infr_core::graph::{Activation, Graph, Op};
use infr_core::tensor::{DType, TensorDesc, TensorId};
use infr_cpu::CpuBackend;
use infr_gguf::Gguf;
use std::sync::Arc;

/// Scatter draft-vocabulary logits `[n_rows * d2t.len()]` into full target-vocabulary logits
/// `[n_rows * n_vocab]` filled with `-inf` using `d2t` (`draft_idx -> target_token_id`).
pub fn scatter_d2t_logits(
    draft_logits: &[f32],
    d2t: &[i64],
    n_vocab: usize,
    n_rows: usize,
) -> Vec<f32> {
    let n_draft = d2t.len();
    let mut out = vec![f32::NEG_INFINITY; n_rows * n_vocab];
    for row in 0..n_rows {
        let src = &draft_logits[row * n_draft..(row + 1) * n_draft];
        let dst = &mut out[row * n_vocab..(row + 1) * n_vocab];
        for (d_idx, &t_idx) in d2t.iter().enumerate() {
            if let Ok(ti) = usize::try_from(t_idx)
                && ti < n_vocab
            {
                dst[ti] = src[d_idx];
            }
        }
    }
    out
}

pub(super) struct DrafterCore {
    pub(super) be: Arc<dyn Backend>,
    #[cfg(target_os = "macos")]
    pub(super) metal: Option<Arc<infr_metal::MetalBackend>>,
    pub(super) c: Config,
    pub(super) stable: Arc<SessionStable>,
    pub(super) weights: SeamWeights,
    pub(super) kbufs: Vec<Box<dyn Buffer>>,
    pub(super) vbufs: Vec<Box<dyn Buffer>>,
    pub(super) rf_buf: Option<(Box<dyn Buffer>, usize)>,
    pub(super) token_embd: Option<Vec<f32>>,
    pub(super) ne: usize,
    pub(super) eps: f32,
    pub(super) act: Activation,
    pub(super) max_ctx: usize,
}

impl DrafterCore {
    pub(super) fn open_cpu(
        g: &Gguf,
        cfg: &Config,
        ec: &Arc<EngineConfig>,
        token_embd: Option<&[f32]>,
        max_ctx: usize,
    ) -> AResult<Self> {
        let be = Arc::new(CpuBackend::new_with(ec.clone()));
        let binder = cpu_upload_bind(be.as_ref());
        Self::open_with(
            be.clone(),
            #[cfg(target_os = "macos")]
            None,
            &*binder,
            g,
            cfg,
            ec,
            token_embd,
            max_ctx,
        )
    }

    #[cfg(not(target_os = "macos"))]
    pub(super) fn open_vulkan(
        g: &Gguf,
        cfg: &Config,
        ec: &Arc<EngineConfig>,
        token_embd: Option<&[f32]>,
        max_ctx: usize,
    ) -> AResult<Self> {
        super::refuse_unimplemented_arch_on(cfg, "vulkan")?;
        let vk = Arc::new(
            infr_vulkan::VulkanBackend::new_with(ec.clone())
                .map_err(|e| anyhow!("vulkan init: {e}"))?,
        );
        let binder = vulkan_upload_bind(vk.as_ref(), g, cfg);
        Self::open_with(vk.clone(), &*binder, g, cfg, ec, token_embd, max_ctx)
    }

    #[cfg(target_os = "macos")]
    pub(super) fn open_metal(
        g: &Gguf,
        cfg: &Config,
        ec: &Arc<EngineConfig>,
        token_embd: Option<&[f32]>,
        max_ctx: usize,
    ) -> AResult<Self> {
        super::refuse_unimplemented_arch_on(cfg, "metal")?;
        let mtl = Arc::new(
            infr_metal::MetalBackend::new_with(ec.clone())
                .map_err(|e| anyhow!("metal init: {e}"))?,
        );
        let binder = crate::seam::binders::metal_upload_bind(mtl.as_ref());
        Self::open_with(
            mtl.clone(),
            Some(mtl.clone()),
            &*binder,
            g,
            cfg,
            ec,
            token_embd,
            max_ctx,
        )
    }

    #[cfg_attr(
        target_os = "macos",
        expect(
            clippy::too_many_arguments,
            reason = "backend handles, GGUF, configs, optional host embeddings, and max_ctx"
        )
    )]
    fn open_with(
        be: Arc<dyn Backend>,
        #[cfg(target_os = "macos")] metal: Option<Arc<infr_metal::MetalBackend>>,
        bind_weight: &BindWeight<'_>,
        g: &Gguf,
        cfg: &Config,
        ec: &Arc<EngineConfig>,
        token_embd: Option<&[f32]>,
        max_ctx: usize,
    ) -> AResult<Self> {
        if max_ctx == 0 {
            bail!("drafter max_ctx must be positive");
        }
        super::refuse_unimplemented_arch_on(cfg, be.name())?;
        let stable = Arc::new(session_stable(be.as_ref(), g, cfg, ec)?);
        super::refuse_rope_past_angle_limit(max_ctx, stable.rope_freqs.iter().flatten().copied())?;
        let loaded = {
            let lcx = LoadCtx {
                be: be.as_ref(),
                bind_weight,
                g,
                c: cfg,
                has_wv: &stable.has_wv,
                has_wk: &stable.has_wk,
                has_q_norm: &stable.has_q_norm,
                has_k_norm: &stable.has_k_norm,
                has_q_norm_b: &stable.has_q_norm_b,
                has_k_norm_b: &stable.has_k_norm_b,
                has_layer0_attn_norm: stable.has_layer0_attn_norm,
                has_attn_norm_2: &stable.has_attn_norm_2,
                has_attn_post_norm: &stable.has_attn_post_norm,
                has_ffn_post_norm: &stable.has_ffn_post_norm,
                has_tok_embd: stable.has_tok_embd,
                has_lm_head: stable.has_lm_head,
                has_tok_norm: stable.has_tok_norm,
                has_ffn_gate: &stable.has_ffn_gate,
                has_fused_ffn_up: &stable.has_fused_ffn_up,
                has_sinks: &stable.has_sinks,
                has_disk_wqkv: &stable.has_disk_wqkv,
                has_attn_gate: &stable.has_attn_gate,
                has_ssm_conv_bias: &stable.has_ssm_conv_bias,
                has_ssm_norm: &stable.has_ssm_norm,
                has_attn_out_bias: &stable.has_attn_out_bias,
                has_ffn_gate_bias: &stable.has_ffn_gate_bias,
                has_ffn_up_bias: &stable.has_ffn_up_bias,
                has_ffn_down_bias: &stable.has_ffn_down_bias,
                has_latent_moe: &stable.has_latent_moe,
                has_routed_norm: &stable.has_routed_norm,
                has_ungated_exps: &stable.has_ungated_exps,
                has_type_embd: stable.has_type_embd,
                fuse_qkv: false,
                fuse_gu: false,
                shexp_wgu: false,
                gpu_embed: false,
                untied_lm: stable.has_lm_head,
                gpu_ple: false,
            };
            load_weights(&lcx)?
        };
        let rf_buf = if let Some(ref rf) = stable.rope_freqs {
            let bytes: &[u8] = bytemuck::cast_slice(rf);
            let buf = be.alloc(bytes.len().max(1), BufferUsage::Staging)?;
            be.upload(buf.as_ref(), bytes)?;
            Some((buf, rf.len()))
        } else {
            None
        };
        let weights = SeamWeights {
            wbufs: loaded.wbufs,
            wspecs: loaded.wspecs,
            rf_buf: None,
            yff_buf: None,
            layer_has_epb: loaded.layer_has_epb,
            layout: loaded.layout,
        };
        let kv_sizes: Vec<(usize, usize)> = kv_init_allocs(
            cfg,
            max_ctx,
            false,
            1,
            be.kv_row_align(),
            DType::F16,
            DType::F16,
        )
        .take(cfg.n_layer)
        .collect();
        let mut kbufs = Vec::with_capacity(cfg.n_layer);
        let mut vbufs = Vec::with_capacity(cfg.n_layer);
        for (kb, vb) in kv_sizes {
            kbufs.push(be.alloc(kb, BufferUsage::KvCache)?);
            vbufs.push(be.alloc(vb, BufferUsage::KvCache)?);
        }
        let embd = if let Some(e) = token_embd {
            Some(e.to_vec())
        } else if stable.has_tok_embd {
            let (v, _) = crate::quant::load_tensor_dequant(g, "token_embd.weight")?;
            Some(v)
        } else {
            None
        };
        let act = cfg
            .ffn_act
            .ok_or_else(|| anyhow!("missing ffn activation"))?;
        Ok(Self {
            be,
            #[cfg(target_os = "macos")]
            metal,
            ne: cfg.n_embd,
            eps: cfg.rms_eps,
            c: cfg.clone(),
            stable,
            weights,
            kbufs,
            vbufs,
            rf_buf,
            token_embd: embd,
            act,
            max_ctx,
        })
    }

    pub(super) fn declare_weights(&self, g: &mut Graph, batch: usize) -> Declared {
        let dcx = DeclareCtx {
            c: &self.c,
            wspecs: &self.weights.wspecs,
            layout: &self.weights.layout,
            layer_has_epb: &self.weights.layer_has_epb,
            has_wv: &self.stable.has_wv,
            has_wk: &self.stable.has_wk,
            has_q_norm: &self.stable.has_q_norm,
            has_k_norm: &self.stable.has_k_norm,
            has_q_norm_b: &self.stable.has_q_norm_b,
            has_k_norm_b: &self.stable.has_k_norm_b,
            has_layer0_attn_norm: self.stable.has_layer0_attn_norm,
            has_attn_norm_2: &self.stable.has_attn_norm_2,
            has_attn_post_norm: &self.stable.has_attn_post_norm,
            has_ffn_post_norm: &self.stable.has_ffn_post_norm,
            has_tok_embd: self.stable.has_tok_embd,
            has_lm_head: self.stable.has_lm_head,
            has_tok_norm: self.stable.has_tok_norm,
            has_ffn_gate: &self.stable.has_ffn_gate,
            has_fused_ffn_up: &self.stable.has_fused_ffn_up,
            has_sinks: &self.stable.has_sinks,
            has_disk_wqkv: &self.stable.has_disk_wqkv,
            has_attn_gate: &self.stable.has_attn_gate,
            has_ssm_conv_bias: &self.stable.has_ssm_conv_bias,
            has_ssm_norm: &self.stable.has_ssm_norm,
            has_attn_out_bias: &self.stable.has_attn_out_bias,
            has_ffn_gate_bias: &self.stable.has_ffn_gate_bias,
            has_ffn_up_bias: &self.stable.has_ffn_up_bias,
            has_ffn_down_bias: &self.stable.has_ffn_down_bias,
            has_latent_moe: &self.stable.has_latent_moe,
            has_routed_norm: &self.stable.has_routed_norm,
            has_ungated_exps: &self.stable.has_ungated_exps,
            has_type_embd: self.stable.has_type_embd,
            fuse_qkv: false,
            fuse_gu: false,
            shexp_wgu: false,
            gpu_embed: false,
            untied_lm: self.stable.has_lm_head,
            gpu_ple: false,
            gpu_sc: None,
            batch,
        };
        declare_weights(g, &dcx, 0..self.c.n_layer)
    }

    pub(super) fn declare_kv_inputs(&self, g: &mut Graph) -> (Vec<TensorId>, Vec<TensorId>) {
        let mut ks = Vec::with_capacity(self.c.n_layer);
        let mut vs = Vec::with_capacity(self.c.n_layer);
        for l in 0..self.c.n_layer {
            let (k_row, v_row) = kv_row_elems(&self.c, l);
            let rows_l = kv_rows_at(&self.c, l, self.max_ctx, false, 1, self.be.kv_row_align());
            ks.push(g.input(TensorDesc::new(
                vec![kv_side_elems(rows_l * k_row)],
                DType::F16,
            )));
            vs.push(g.input(TensorDesc::new(
                vec![kv_side_elems(rows_l * v_row)],
                DType::F16,
            )));
        }
        (ks, vs)
    }

    fn bind_weights<'a>(&'a self, b: &mut Bindings<'a>, dec: &Declared) {
        for (&tid, &idx) in dec.weights.iter().zip(&dec.weight_bufs) {
            b.bind(tid, self.weights.wbufs[idx].as_ref());
        }
    }

    fn bind_kv<'a>(&'a self, b: &mut Bindings<'a>, ks: &[TensorId], vs: &[TensorId]) {
        for l in 0..self.c.n_layer {
            b.bind(ks[l], self.kbufs[l].as_ref());
            b.bind(vs[l], self.vbufs[l].as_ref());
        }
    }

    pub(super) fn gather_tokens(&self, tokens: &[u32]) -> AResult<Vec<f32>> {
        let embd = self
            .token_embd
            .as_deref()
            .ok_or_else(|| anyhow!("checkpoint has no token_embd.weight; pass embeddings"))?;
        let mut out = Vec::with_capacity(tokens.len() * self.ne);
        for &t in tokens {
            let idx = t as usize;
            if idx >= self.c.vocab {
                bail!("token id {t} out of range for vocab {}", self.c.vocab);
            }
            let off = idx * self.ne;
            out.extend_from_slice(&embd[off..off + self.ne]);
        }
        Ok(out)
    }

    pub(super) fn run(
        &self,
        g: &mut Graph,
        dec: &Declared,
        kv_io: Option<(&[TensorId], &[TensorId])>,
        rf: Option<TensorId>,
        inputs: &[(TensorId, &[u8])],
        outputs: &mut [(TensorId, &mut [u8])],
    ) -> AResult<()> {
        super::build::apply_weight_scales(g, &dec.weight_scales);
        let mut in_bufs = Vec::with_capacity(inputs.len());
        for &(id, bytes) in inputs {
            let buf = self.be.alloc(bytes.len().max(1), BufferUsage::Staging)?;
            if !bytes.is_empty() {
                self.be.upload(buf.as_ref(), bytes)?;
            }
            in_bufs.push((id, buf));
        }
        let mut out_bufs = Vec::with_capacity(outputs.len());
        for &(id, ref slice) in outputs.iter() {
            let buf = self.be.alloc(slice.len().max(1), BufferUsage::Readback)?;
            out_bufs.push((id, buf));
        }
        let plan = self.be.compile(g)?;
        let mut b = Bindings::new();
        self.bind_weights(&mut b, dec);
        if let Some((ks, vs)) = kv_io {
            self.bind_kv(&mut b, ks, vs);
        }
        if let (Some(rf_id), Some((rf_buf, _))) = (rf, &self.rf_buf) {
            b.bind(rf_id, rf_buf.as_ref());
        }
        for (id, buf) in &in_bufs {
            b.bind(*id, buf.as_ref());
        }
        for (id, buf) in &out_bufs {
            b.bind(*id, buf.as_ref());
        }
        self.be.execute(plan.as_ref(), &b)?;
        for ((_, dst), (_, buf)) in outputs.iter_mut().zip(&out_bufs) {
            if !dst.is_empty() {
                self.be.download(buf.as_ref(), dst)?;
            }
        }
        Ok(())
    }

    pub(super) fn emit_dense_ffn(
        &self,
        g: &mut Graph,
        lw: &LayerW,
        x: TensorId,
        dst: TensorId,
        batch: usize,
        nff: usize,
    ) {
        let FfnW::Dense {
            wgate, wup, wdown, ..
        } = lw.ffn
        else {
            unreachable!("drafters use dense gated FFN");
        };
        let gate = g.internal(f32_2d(batch, nff));
        let up = g.internal(f32_2d(batch, nff));
        let act_out = g.internal(f32_2d(batch, nff));
        g.push(Op::Linear {
            x,
            weight: wgate,
            dst: gate,
            m: batch as u32,
            in_f: self.ne as u32,
            out_f: nff as u32,
            w_off: 0,
        });
        g.push(Op::Linear {
            x,
            weight: wup,
            dst: up,
            m: batch as u32,
            in_f: self.ne as u32,
            out_f: nff as u32,
            w_off: 0,
        });
        g.push(Op::GatedAct {
            gate,
            up,
            dst: act_out,
            rows: batch as u32,
            nff: nff as u32,
            act: self.act,
            up_off: 0,
            up_stride: 0,
            gate_stride: 0,
            gate_block_width: 0,
            swiglu_clamp: None,
        });
        g.push(Op::Linear {
            x: act_out,
            weight: wdown,
            dst,
            m: batch as u32,
            in_f: nff as u32,
            out_f: self.ne as u32,
            w_off: 0,
        });
    }
}

pub(super) fn check_batch_bounds(batch: usize, start_pos: usize, max_ctx: usize) -> AResult<()> {
    if batch == 0 {
        bail!("drafter batch must be non-empty");
    }
    if start_pos + batch > max_ctx {
        bail!(
            "drafter position range {}..{} exceeds max_ctx {max_ctx}",
            start_pos,
            start_pos + batch
        );
    }
    Ok(())
}
