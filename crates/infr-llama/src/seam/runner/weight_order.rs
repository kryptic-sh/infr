//! A model's weights, as two walks that must stay in one order: [`load_weights`] uploads them and
//! [`declare_weights`] declares a graph's handles over the buffers it made. What uploads a group
//! of weights and what declares it sit next to each other; a weight added, removed or moved in one
//! is added, removed or moved in the other. The declare walk takes the uploads sequentially: a
//! walk whose count differs from the upload's fails loudly, but a reordering with the same count
//! binds weights to the wrong handles, silently.
use crate::Config;
use crate::seam::weights::{
    AltupLaurelW, Dsv41EngramW, FfnW, HcTriple, LayerHcW, LayerW, MixerW, MoeBiasW, MoeSharedW,
    Qwen4HcMixW, Qwen4PleW,
};
use crate::seam::{BindWeight, WBytes};
use anyhow::{Result as AResult, anyhow};
use infr_core::backend::{Backend, Buffer, BufferUsage};
use infr_core::graph::Graph;
use infr_core::tensor::{DType, TensorDesc, TensorId};
use infr_core::{Exl3Weights, WeightSource};
use infr_gguf::Gguf;
use std::collections::HashMap;

mod bytes;
mod mixers;
mod model_wide;
pub(super) use bytes::permute_neox_rows;
pub use bytes::read_scalar_weight_scale;
pub use bytes::{is_norm_weight, widen_to_f32_bytes};
use mixers::{
    declare_attn, declare_delta_net, declare_dsv4, declare_dsv41, declare_hc_triple, declare_kda,
    declare_mamba2, declare_mla, declare_short_conv, upload_attn_norms_and_output,
    upload_attn_projections, upload_delta_net, upload_dsv4, upload_dsv41, upload_kda,
    upload_mamba2, upload_mla, upload_short_conv,
};
use model_wide::{
    HeadDeclared, declare_altup_proj, declare_exl3_signs, declare_gather_tables, declare_hadamard,
    declare_head, declare_ones, declare_per_layer_projection, declare_rope_gain, declare_self_cond,
    upload_altup_proj, upload_exl3_signs, upload_gather_tables, upload_hadamard, upload_head,
    upload_ones, upload_per_layer_projection, upload_rope_gain, upload_self_cond,
};

/// What uploading a model's weights reads: the backend and its binder, the file, the model, and
/// the session's choices that decide which tensors go up and how.
pub(super) struct LoadCtx<'a> {
    pub(super) be: &'a dyn Backend,
    pub(super) bind_weight: &'a BindWeight<'a>,
    pub(super) g: &'a Gguf,
    pub(super) c: &'a Config,
    pub(super) has_wv: &'a [bool],
    pub(super) has_wk: &'a [bool],
    pub(super) has_q_norm: &'a [bool],
    pub(super) has_k_norm: &'a [bool],
    pub(super) has_q_norm_b: &'a [bool],
    pub(super) has_k_norm_b: &'a [bool],
    pub(super) has_layer0_attn_norm: bool,
    pub(super) has_attn_norm_2: &'a [bool],
    pub(super) has_attn_post_norm: &'a [bool],
    pub(super) has_ffn_post_norm: &'a [bool],
    pub(super) has_tok_embd: bool,
    pub(super) has_lm_head: bool,
    pub(super) has_tok_norm: bool,
    pub(super) has_ffn_gate: &'a [bool],
    pub(super) has_fused_ffn_up: &'a [bool],
    pub(super) has_sinks: &'a [bool],
    pub(super) has_disk_wqkv: &'a [bool],
    pub(super) has_attn_gate: &'a [bool],
    pub(super) has_ssm_conv_bias: &'a [bool],
    pub(super) has_ssm_norm: &'a [bool],
    pub(super) has_attn_out_bias: &'a [bool],
    pub(super) has_ffn_gate_bias: &'a [bool],
    pub(super) has_ffn_up_bias: &'a [bool],
    pub(super) has_ffn_down_bias: &'a [bool],
    pub(super) has_latent_moe: &'a [bool],
    pub(super) has_routed_norm: &'a [bool],
    pub(super) has_ungated_exps: &'a [bool],
    pub(super) has_type_embd: bool,
    pub(super) fuse_qkv: bool,
    pub(super) fuse_gu: bool,
    pub(super) shexp_wgu: bool,
    pub(super) gpu_embed: bool,
    pub(super) untied_lm: bool,
    pub(super) gpu_ple: bool,
}

/// What declaring a graph's weight handles reads: what the upload recorded and chose, in the same
/// terms, and the two facts of the graph being built that add to it.
pub(super) struct DeclareCtx<'a> {
    pub(super) c: &'a Config,
    pub(super) wspecs: &'a [(DType, usize)],
    /// Where each layer's weights and the EXL3 signs sit in `wspecs`.
    pub(super) layout: &'a crate::seam::weights::WeightLayout,
    pub(super) layer_has_epb: &'a [bool],
    pub(super) has_wv: &'a [bool],
    pub(super) has_wk: &'a [bool],
    pub(super) has_q_norm: &'a [bool],
    pub(super) has_k_norm: &'a [bool],
    pub(super) has_q_norm_b: &'a [bool],
    pub(super) has_k_norm_b: &'a [bool],
    pub(super) has_layer0_attn_norm: bool,
    pub(super) has_attn_norm_2: &'a [bool],
    pub(super) has_attn_post_norm: &'a [bool],
    pub(super) has_ffn_post_norm: &'a [bool],
    pub(super) has_tok_embd: bool,
    pub(super) has_lm_head: bool,
    pub(super) has_tok_norm: bool,
    pub(super) has_ffn_gate: &'a [bool],
    pub(super) has_fused_ffn_up: &'a [bool],
    pub(super) has_sinks: &'a [bool],
    pub(super) has_disk_wqkv: &'a [bool],
    pub(super) has_attn_gate: &'a [bool],
    pub(super) has_ssm_conv_bias: &'a [bool],
    pub(super) has_ssm_norm: &'a [bool],
    pub(super) has_attn_out_bias: &'a [bool],
    pub(super) has_ffn_gate_bias: &'a [bool],
    pub(super) has_ffn_up_bias: &'a [bool],
    pub(super) has_ffn_down_bias: &'a [bool],
    pub(super) has_latent_moe: &'a [bool],
    pub(super) has_routed_norm: &'a [bool],
    pub(super) has_ungated_exps: &'a [bool],
    pub(super) has_type_embd: bool,
    pub(super) fuse_qkv: bool,
    pub(super) fuse_gu: bool,
    pub(super) shexp_wgu: bool,
    pub(super) gpu_embed: bool,
    pub(super) untied_lm: bool,
    pub(super) gpu_ple: bool,
    pub(super) gpu_sc: Option<bool>,
    pub(super) batch: usize,
}

/// The weight handles of one graph (`declare_weights`).
pub(super) struct Declared {
    /// The handles declared, in declaration order.
    pub(super) weights: Vec<TensorId>,
    /// The `wspecs`/`wbufs` slot each handle in `weights` declares.
    pub(super) weight_bufs: Vec<usize>,
    /// Per-layer handles for the graph's layer span, in layer order.
    pub(super) lw: Vec<LayerW>,
    pub(super) w_out_norm: Option<TensorId>,
    pub(super) w_out_norm_b: Option<TensorId>,
    pub(super) w_lm: Option<TensorId>,
    pub(super) pos_embd: Option<TensorId>,
    pub(super) tok_norm: Option<TensorId>,
    pub(super) tok_norm_b: Option<TensorId>,
    pub(super) tok_embd_proj: Option<TensorId>,
    pub(super) tok_embd_proj_b: Option<TensorId>,
    pub(super) tok_type_b: Option<TensorId>,
    pub(super) fc: Option<TensorId>,
    pub(super) enc_output_norm: Option<TensorId>,
    pub(super) nextn_proj_pre: Option<TensorId>,
    pub(super) nextn_proj_post: Option<TensorId>,
    pub(super) output_res_score: Option<TensorId>,
    pub(super) hc_head: Option<HcTriple>,
    pub(super) q4_hc_head: Option<Qwen4HcMixW>,
    pub(super) w_embd: Option<TensorId>,
    pub(super) w_ple: Option<TensorId>,
    pub(super) self_cond: SelfCond,
    pub(super) mp_w: Option<TensorId>,
    pub(super) pn_w: Option<TensorId>,
    pub(super) altup_proj: Option<TensorId>,
    pub(super) altup_unembd_proj: Option<TensorId>,
    pub(super) ones: Ones,
    pub(super) mla_q_gain: Option<TensorId>,
    pub(super) ix_q_gain: Option<TensorId>,
    pub(super) hadamard: Option<crate::hadamard::HadamardOps>,
    pub(super) exl3_signs: HashMap<TensorId, (TensorId, TensorId)>,
    pub(super) weight_scales: HashMap<TensorId, f32>,
}

/// The handles of diffusion-gemma's self-conditioning MLP, and the soft-embedding weight its
/// in-graph form reads.
pub(super) struct SelfCond {
    pub(super) pre_norm: Option<TensorId>,
    pub(super) gate: Option<TensorId>,
    pub(super) up: Option<TensorId>,
    pub(super) down: Option<TensorId>,
    pub(super) embt: Option<TensorId>,
}

/// The handles of the weightless norms' unit weights.
pub(super) struct Ones {
    /// gemma4's per-head V norm.
    pub(super) v: Option<TensorId>,
    /// Gemma 3n's `[hc_mult]` ones vector for `altup_correct_coef + 1.0`.
    pub(super) altup: Option<TensorId>,
    /// The dual-FFN MoE router's input norm. The prologue also uses it for the canvas
    /// embedding's post-norm on a `gpu_sc` build.
    pub(super) router: Option<TensorId>,
    /// llama4's per-head Q and K norm.
    pub(super) qk: Option<TensorId>,
    /// DeepSeek V4's norm before each hyper-connection mix.
    pub(super) hc: Option<TensorId>,
    /// `hy_v4_flash` Engram's `[head_dim]` ones vector for weightless bucket-row RMSNorm.
    pub(super) engram_lookup: Option<TensorId>,
    /// Zero bias `[n_embd]` for `Op::LayerNorm` without a learned bias (`cohere2` / `cohere2moe`).
    pub(super) ln_zero: Option<TensorId>,
}

/// The handles of a layer's norms between its mixer and its FFN.
struct PreFfnNorms {
    attn_sub_norm: Option<TensorId>,
    post_attn: Option<TensorId>,
    post_attn_b: Option<TensorId>,
    post_attn_2: Option<TensorId>,
    post_attn_2_b: Option<TensorId>,
    ffn_norm: Option<TensorId>,
    ffn_norm_b: Option<TensorId>,
    q4_ffn_hc: Option<Qwen4HcMixW>,
}

/// What [`load_weights`] uploaded.
pub(super) struct Loaded {
    /// The weight buffers, in the order [`declare_weights`] declares them.
    pub(super) wbufs: Vec<Box<dyn Buffer>>,
    /// Each buffer's (dtype, numel).
    pub(super) wspecs: Vec<(DType, usize)>,
    /// Where each layer's weights and the EXL3 signs sit in `wspecs`.
    pub(super) layout: crate::seam::weights::WeightLayout,
    /// Which layers carry a router bias.
    pub(super) layer_has_epb: Vec<bool>,
}

/// The upload walk: what it has put on the device so far.
///
/// Weights go up in their NATIVE GGUF dtype (no host pre-dequant — the backend dequants lazily in
/// `bytes_to_f32`, so a quant weight occupies ~quant size, not 8× f32). `wspecs` records each
/// (dtype, numel) so [`declare_weights`] can declare the handle with the matching dtype.
struct Uploader<'a> {
    cx: &'a LoadCtx<'a>,
    exl3_mode: Exl3Weights,
    wbufs: Vec<Box<dyn Buffer>>,
    wspecs: Vec<(DType, usize)>,
    layer_has_epb: Vec<bool>,
    /// The EXL3 linears kept as packed trellis, in upload order: each gets its two rotation
    /// sign vectors after every other weight (`declare_weights` declares them in the same order).
    native_names: Vec<String>,
    /// The `wspecs` slot of each native EXL3 weight, in `native_names` order.
    exl3_weights: Vec<usize>,
    /// `gemma-embedding`: optional `dense_2.weight` / `dense_3.weight` slots.
    dense_2: Option<usize>,
    dense_3: Option<usize>,
    weight_scales: HashMap<usize, f32>,
    layer_has_in_scale: Vec<bool>,
    layer_has_down_scale: Vec<bool>,
    /// The `wspecs` slot `token_embd.weight` was uploaded to (`WeightLayout::token_embd`).
    token_embd: Option<usize>,
    /// The names bound, in order, which the load is checked against the upload order by.
    #[cfg(all(debug_assertions, vulkan_backend))]
    bound: Vec<String>,
}

impl<'a> Uploader<'a> {
    fn new(cx: &'a LoadCtx<'a>) -> AResult<Self> {
        let exl3_mode =
            crate::seam::exl3::weight_mode(cx.be.name(), cx.be.capabilities().exl3, cx.c, cx.g)?;
        Ok(Self {
            cx,
            exl3_mode,
            wbufs: Vec::new(),
            wspecs: Vec::new(),
            layer_has_epb: vec![false; cx.c.n_layer],
            native_names: Vec::new(),
            exl3_weights: Vec::new(),
            dense_2: None,
            dense_3: None,
            weight_scales: HashMap::new(),
            layer_has_in_scale: vec![false; cx.c.n_layer],
            layer_has_down_scale: vec![false; cx.c.n_layer],
            token_embd: None,
            #[cfg(all(debug_assertions, vulkan_backend))]
            bound: Vec::new(),
        })
    }

    /// Load one weight (zero-copy mmap slice — no alloc, no memcpy) or several as one fused group
    /// (the combined gate+up upload; same dtype, row-major concat of [nff, ne] tensors = a valid
    /// [k*nff, ne] tensor). An unpermuted group of a row format goes up as its components' views;
    /// one the load has to rewrite is one owned buffer. Records the native dtype + element count
    /// so `declare_weights` declares the handle to match.
    fn wload(&mut self, names: &[&str]) -> AResult<()> {
        if names.len() > 1 {
            for name in names {
                if bytes::read_scalar_weight_scale(self.cx.g, self.cx.c, name)?.is_some() {
                    return Err(anyhow!(
                        "{name}: fused projection cannot carry per-tensor `.scale` weights"
                    ));
                }
            }
        }
        let (bytes, dt, numel) = self.read(names)?;
        // bind_weight returns the EFFECTIVE dtype the buffer holds (the GPU binder may convert
        // float weights to f16), so the graph declares the handle to match what the backend will
        // read.
        #[cfg(all(debug_assertions, vulkan_backend))]
        self.bound.push(names[0].to_string());
        let (buf, eff_dt) = (self.cx.bind_weight)(names[0], bytes, dt, numel)?;
        let slot = self.wspecs.len();
        self.wbufs.push(buf);
        self.wspecs.push((eff_dt, numel));
        if names == ["token_embd.weight"] {
            self.token_embd = Some(slot);
        }
        if eff_dt == DType::Exl3 {
            self.exl3_weights.push(slot);
        }
        if let [name] = names {
            self.record_weight_scale(name, slot)?;
        }
        Ok(())
    }

    /// [`Self::wload`] for the one tensor `blk.{l}.{name}`.
    fn wload_layer(&mut self, l: usize, name: &str) -> AResult<()> {
        self.wload(&[&blk(l, name)])
    }

    /// Record any non-1.0 scalar `.scale` for `name` at upload slot `slot`.
    pub(super) fn record_weight_scale(&mut self, name: &str, slot: usize) -> AResult<()> {
        if let Some(s) = bytes::read_scalar_weight_scale(self.cx.g, self.cx.c, name)? {
            self.weight_scales.insert(slot, s);
        }
        Ok(())
    }

    /// Upload owned bytes (already transformed/split at load) under `name` with native dtype `dt`,
    /// recording any non-1.0 scalar `.scale` for `name` on that slot.
    fn upload_owned_scaled(
        &mut self,
        name: &str,
        dt: DType,
        bytes: Vec<u8>,
        numel: usize,
    ) -> AResult<()> {
        let slot = self.wspecs.len();
        self.upload_owned(name, dt, bytes, numel)?;
        self.record_weight_scale(name, slot)
    }

    /// Upload owned bytes (already transformed/split at load) under `name` with native dtype `dt`.
    fn upload_owned(&mut self, name: &str, dt: DType, bytes: Vec<u8>, numel: usize) -> AResult<()> {
        #[cfg(all(debug_assertions, vulkan_backend))]
        self.bound.push(name.to_string());
        let (buf, eff_dt) = (self.cx.bind_weight)(name, WBytes::Owned(bytes), dt, numel)?;
        let slot = self.wspecs.len();
        self.wbufs.push(buf);
        self.wspecs.push((eff_dt, numel));
        if eff_dt == DType::Exl3 {
            self.exl3_weights.push(slot);
        }
        Ok(())
    }

    /// Upload an f32 vector the loader made itself: it has no tensor in the file.
    fn vector(&mut self, values: &[f32]) -> AResult<()> {
        let b = self
            .cx
            .be
            .alloc(values.len() * 4, BufferUsage::Weights)
            .map_err(|e| anyhow!("{e}"))?;
        self.cx
            .be
            .upload(b.as_ref(), bytemuck::cast_slice(values))
            .map_err(|e| anyhow!("{e}"))?;
        self.wbufs.push(b);
        self.wspecs.push((DType::F32, values.len()));
        Ok(())
    }
}

/// The declare walk over one graph: it hands out a handle for each upload it walks, with the dtype
/// and element count the upload recorded (the backend dequants on read).
struct Declarer<'a> {
    g: &'a mut Graph,
    cx: &'a DeclareCtx<'a>,
    /// Every handle declared, in order, for binding.
    weights: Vec<TensorId>,
    /// The `wspecs`/`wbufs` slot of each handle in `weights`.
    weight_bufs: Vec<usize>,
    /// Scalar `.scale` values keyed by declared `TensorId`.
    weight_scales: HashMap<TensorId, f32>,
    /// The entry of `wspecs` the next sequential handle takes.
    next: usize,
}

impl Declarer<'_> {
    /// Declare the handle for upload slot `slot` and record where its buffer lives.
    fn push_slot(&mut self, slot: usize) -> TensorId {
        let uploaded = self.cx.wspecs.len();
        assert!(
            slot < uploaded,
            "declare_weights: the walk takes more than the {uploaded} weights uploaded"
        );
        let (dt, n) = self.cx.wspecs[slot];
        let id = self.g.weight(TensorDesc::new(vec![n], dt));
        self.weights.push(id);
        self.weight_bufs.push(slot);
        if let Some(&s) = self.cx.layout.weight_scales.get(&slot) {
            self.weight_scales.insert(id, s);
        }
        id
    }

    fn wpush(&mut self) -> TensorId {
        let uploaded = self.cx.wspecs.len();
        assert!(
            self.next < uploaded,
            "declare_weights: the walk takes more than the {uploaded} weights uploaded"
        );
        let slot = self.next;
        self.next += 1;
        self.push_slot(slot)
    }
}

/// The name of layer `l`'s tensor `name`.
fn blk(l: usize, name: &str) -> String {
    format!("blk.{l}.{name}")
}

/// Upload every weight the forward reads, in the order [`declare_weights`] declares them.
pub(super) fn load_weights(cx: &LoadCtx<'_>) -> AResult<Loaded> {
    let mut up = Uploader::new(cx)?;
    let mut layer_slots = Vec::with_capacity(cx.c.n_layer);
    for l in 0..cx.c.n_layer {
        let start = up.wspecs.len();
        if !cx.c.kokoro || l == 0 {
            upload_layer(&mut up, l)?;
        }
        layer_slots.push(start..up.wspecs.len());
    }
    upload_head(&mut up)?;
    upload_gather_tables(&mut up)?;
    upload_self_cond(&mut up)?;
    upload_per_layer_projection(&mut up)?;
    upload_altup_proj(&mut up)?;
    upload_ones(&mut up)?;
    upload_rope_gain(&mut up)?;
    upload_hadamard(&mut up)?;
    let exl3_sign_start = up.wspecs.len();
    upload_exl3_signs(&mut up)?;
    #[cfg(all(debug_assertions, vulkan_backend))]
    crate::seam::upload_order::assert_load_follows(cx.c, cx.g.tensors(), &up.bound);
    Ok(Loaded {
        wbufs: up.wbufs,
        wspecs: up.wspecs,
        layout: crate::seam::weights::WeightLayout {
            layers: layer_slots,
            exl3_sign_start,
            exl3_weights: up.exl3_weights,
            dense_2: up.dense_2,
            dense_3: up.dense_3,
            weight_scales: up.weight_scales,
            layer_has_in_scale: up.layer_has_in_scale,
            layer_has_down_scale: up.layer_has_down_scale,
            token_embd: up.token_embd,
        },
        layer_has_epb: up.layer_has_epb,
    })
}

/// Declare the weight handles of one graph over the layers in `layers`, in upload order.
///
/// The model-wide weights are declared on every graph (the head's handles are unread on a headless
/// span, but a span that ends the stack may carry the LM head); each layer reads its slots from the
/// uploaded layout, so a layer-span graph declares only its own layers' handles and buffers.
///
/// # Panics
///
/// When the walk takes more or fewer handles than the uploaded weights hold, or a layer's walk
/// does not cover that layer's uploaded slots.
pub(super) fn declare_weights(
    g: &mut Graph,
    cx: &DeclareCtx<'_>,
    layers: std::ops::Range<usize>,
) -> Declared {
    let mut d = Declarer {
        g,
        cx,
        weights: Vec::new(),
        weight_bufs: Vec::new(),
        weight_scales: HashMap::new(),
        next: 0,
    };
    let mut lw = Vec::with_capacity(layers.len());
    for l in layers.clone() {
        let slots =
            cx.layout.layers.get(l).unwrap_or_else(|| {
                panic!("declare_weights: layer {l} has no uploaded weight slots")
            });
        d.next = slots.start;
        if cx.c.kokoro && l > 0 {
            assert_eq!(
                slots.start, slots.end,
                "declare_weights: kokoro layer {l} must have no weight slots"
            );
            continue;
        }
        let layer = declare_layer(&mut d, l);
        assert_eq!(
            d.next,
            slots.end,
            "declare_weights: layer {l}'s walk took {} slots, uploaded {}",
            d.next - slots.start,
            slots.end - slots.start
        );
        lw.push(layer);
    }
    // The model-wide weights are uploaded after every layer's.
    d.next = cx.layout.layers.last().map_or(0, |slots| slots.end);
    let HeadDeclared {
        w_out_norm,
        w_out_norm_b,
        w_lm,
        pos_embd,
        tok_norm,
        tok_norm_b,
        tok_embd_proj,
        tok_embd_proj_b,
        tok_type_b,
        fc,
        enc_output_norm,
        nextn_proj_pre,
        nextn_proj_post,
        hc_head,
        q4_hc_head,
        output_res_score,
    } = declare_head(&mut d);
    let (w_embd, w_ple) = declare_gather_tables(&mut d, w_lm);
    let self_cond = declare_self_cond(&mut d);
    let (mp_w, pn_w) = declare_per_layer_projection(&mut d);
    let (altup_proj, altup_unembd_proj) = declare_altup_proj(&mut d);
    let ones = declare_ones(&mut d);
    let (mla_q_gain, ix_q_gain) = declare_rope_gain(&mut d);
    let hadamard = declare_hadamard(&mut d);
    let exl3_signs = declare_exl3_signs(&mut d);
    let uploaded = cx.wspecs.len();
    let sign_slots = 2 * cx.layout.exl3_weights.len();
    if layers.start == 0 && layers.end == cx.c.n_layer {
        let declared = d.weights.len();
        assert_eq!(
            declared, uploaded,
            "declare_weights: declared {declared} weight handles, {uploaded} uploaded"
        );
    } else {
        assert_eq!(
            d.next + sign_slots,
            uploaded,
            "declare_weights: the walk covered {} weight slots, {uploaded} uploaded \
             ({sign_slots} EXL3 sign slots)",
            d.next
        );
    }
    Declared {
        weights: d.weights,
        weight_bufs: d.weight_bufs,
        lw,
        w_out_norm,
        w_out_norm_b,
        w_lm,
        pos_embd,
        tok_norm,
        tok_norm_b,
        tok_embd_proj,
        tok_embd_proj_b,
        tok_type_b,
        fc,
        enc_output_norm,
        nextn_proj_pre,
        nextn_proj_post,
        output_res_score,
        hc_head,
        q4_hc_head,
        w_embd,
        w_ple,
        self_cond,
        mp_w,
        pn_w,
        altup_proj,
        altup_unembd_proj,
        ones,
        mla_q_gain,
        ix_q_gain,
        hadamard,
        exl3_signs,
        weight_scales: d.weight_scales,
    }
}

// ── one layer ────────────────────────────────────────────────────────────────────────────────

fn upload_q4_hc(up: &mut Uploader<'_>, l: usize, stem: &str) -> AResult<()> {
    for suffix in ["norm", "down", "up", "inject"] {
        up.wload_layer(l, &format!("{stem}_{suffix}.weight"))?;
    }
    Ok(())
}

fn declare_q4_hc(d: &mut Declarer<'_>, with_inject: bool) -> Qwen4HcMixW {
    Qwen4HcMixW {
        norm: d.wpush(),
        down: d.wpush(),
        up: d.wpush(),
        inject: with_inject.then(|| d.wpush()),
    }
}

fn upload_q4_ple(up: &mut Uploader<'_>, l: usize) -> AResult<()> {
    let c = up.cx.c;
    let Some(ple) = c.qwen4_ple.as_ref().filter(|p| p.layer == l) else {
        return Ok(());
    };
    up.wload_layer(l, "ple_key.weight")?;
    up.wload_layer(l, "ple_value.weight")?;
    up.wload_layer(l, "ple_norm_key.weight")?;
    up.wload_layer(l, "ple_norm_query.weight")?;
    up.wload_layer(l, "ple_norm_conv.weight")?;
    // Expand the dilated conv1d kernel [conv_kernel, hc*ne] -> [eff_k, hc*ne] with zeros at
    // non-dilated taps so `Op::Conv1dSilu` runs the exact dilated causal conv1d.
    let conv_name = blk(l, "ple_conv1d.weight");
    let info = up.info(&conv_name)?;
    let tb = up
        .cx
        .g
        .tensor_bytes_arc(&conv_name)
        .map_err(|e| anyhow!("{e}"))?;
    let orig = crate::dequant_block(info.dtype, &tb).map_err(|e| anyhow!("{e}"))?;
    let hc_dim = c.hc_mult * c.n_embd;
    let k = ple.conv_kernel;
    let dil = ple.ngram_size;
    let eff_k = (k - 1) * dil + 1;
    if orig.len() != hc_dim * k {
        return Err(anyhow!(
            "{conv_name}: expected {} elements ({hc_dim} x {k}), got {}",
            hc_dim * k,
            orig.len()
        ));
    }
    let mut expanded = vec![0.0f32; hc_dim * eff_k];
    for ch in 0..hc_dim {
        for j in 0..k {
            expanded[ch * eff_k + j * dil] = orig[ch * k + j];
        }
    }
    up.vector(&expanded)
}

fn declare_q4_ple(d: &mut Declarer<'_>, l: usize) -> Option<Qwen4PleW> {
    d.cx.c.is_qwen4exp_ple_layer(l).then(|| Qwen4PleW {
        key: d.wpush(),
        value: d.wpush(),
        norm_key: d.wpush(),
        norm_query: d.wpush(),
        norm_conv: d.wpush(),
        conv1d: d.wpush(),
    })
}

fn upload_dsv41_engram(up: &mut Uploader<'_>, l: usize) -> AResult<()> {
    let c = up.cx.c;
    if c.dsv41_engram
        .as_ref()
        .and_then(|e| e.engram_index(l))
        .is_some()
    {
        up.wload_layer(l, "engram_kv.weight")?;
        up.wload_layer(l, "engram_gate.weight")?;
        if c.hy_v4_flash {
            for name in [
                "engram_kv_b.weight",
                "engram_lookup_norm.weight",
                "engram_pre_gamma.weight",
                "engram_hc_scale.weight",
            ] {
                up.wload_layer(l, name)?;
            }
        }
    }
    Ok(())
}

fn declare_dsv41_engram(d: &mut Declarer<'_>, l: usize) -> Option<Dsv41EngramW> {
    let c = d.cx.c;
    c.dsv41_engram
        .as_ref()
        .and_then(|e| e.engram_index(l))
        .map(|_| {
            let kv = d.wpush();
            let gate = d.wpush();
            let (kv_b, lookup_norm, pre_gamma, hc_scale) = if c.hy_v4_flash {
                (
                    Some(d.wpush()),
                    Some(d.wpush()),
                    Some(d.wpush()),
                    Some(d.wpush()),
                )
            } else {
                (None, None, None, None)
            };
            Dsv41EngramW {
                kv,
                kv_b,
                gate,
                lookup_norm,
                pre_gamma,
                hc_scale,
            }
        })
}

fn upload_hc_triples(up: &mut Uploader<'_>, l: usize) -> AResult<()> {
    for name in [
        "hc_attn_fn.weight",
        "hc_attn_base.weight",
        "hc_attn_scale.weight",
        "hc_ffn_fn.weight",
        "hc_ffn_base.weight",
        "hc_ffn_scale.weight",
    ] {
        up.wload_layer(l, name)?;
    }
    Ok(())
}

fn upload_layer(up: &mut Uploader<'_>, l: usize) -> AResult<()> {
    let c = up.cx.c;
    upload_q4_ple(up, l)?;
    upload_dsv41_engram(up, l)?;
    if c.qwen4exp {
        upload_q4_hc(up, l, "hc_attn")?;
    } else if !c.is_bert_encoder() && (l > 0 || !c.modern_bert || up.cx.has_layer0_attn_norm) {
        up.wload_layer(l, "attn_norm.weight")?;
        if c.pockettts {
            up.wload_layer(l, "attn_norm.bias")?;
        }
        if c.eagle3 {
            up.wload_layer(l, "attn_norm_2.weight")?;
        }
    }
    if c.attn_res_block_size > 0 || c.zonos3 {
        up.wload_layer(l, "attn_res_score.weight")?;
        up.wload_layer(l, "ffn_res_score.weight")?;
    }
    if c.is_mla_layer(l) {
        upload_mla(up, l)?;
        if c.is_hy_v4_core() || c.glm5_next {
            upload_hc_triples(up, l)?;
        }
    } else if c.deepseek41 {
        upload_dsv41(up, l)?;
    } else if c.deepseek4 {
        upload_dsv4(up, l)?;
    } else if c.is_kda_layer(l) {
        upload_kda(up, l)?;
        if c.glm5_next {
            upload_hc_triples(up, l)?;
        }
    } else if c.is_delta_layer(l) {
        upload_delta_net(up, l)?;
    } else if c.falcon_h1 {
        upload_attn_projections(up, l)?;
        upload_attn_norms_and_output(up, l)?;
        upload_mamba2(up, l)?;
    } else if c.is_mamba2_layer(l) {
        upload_mamba2(up, l)?;
    } else if c.is_shortconv_layer(l) {
        upload_short_conv(up, l)?;
    } else if !c.is_nemotron_ffn_layer(l) {
        upload_attn_projections(up, l)?;
    }
    if !c.falcon_h1 {
        upload_attn_norms_and_output(up, l)?;
    }
    upload_pre_ffn_norms(up, l)?;
    upload_ffn(up, l)?;
    upload_post_ffn(up, l)?;
    upload_per_layer_input(up, l)?;
    upload_gemma3n_layer(up, l)
}

fn declare_layer(d: &mut Declarer<'_>, l: usize) -> LayerW {
    let c = d.cx.c;
    let q4_ple = declare_q4_ple(d, l);
    let dsv41_engram = declare_dsv41_engram(d, l);
    let (attn_norm, attn_norm_b, attn_norm_2, q4_attn_hc) = if c.qwen4exp {
        (None, None, None, Some(declare_q4_hc(d, true)))
    } else if c.is_bert_encoder() || (l == 0 && c.modern_bert && !d.cx.has_layer0_attn_norm) {
        (None, None, None, None)
    } else {
        (
            Some(d.wpush()),
            c.pockettts.then(|| d.wpush()),
            c.eagle3.then(|| d.wpush()),
            None,
        )
    };
    let (attn_res_score, ffn_res_score) = if c.attn_res_block_size > 0 || c.zonos3 {
        (Some(d.wpush()), Some(d.wpush()))
    } else {
        (None, None)
    };
    let (mixer, hc) = if c.deepseek41 {
        let (mixer, hc) = declare_dsv41(d, l);
        (MixerW::Dsv41(mixer), Some(hc))
    } else if c.deepseek4 {
        let (mixer, hc) = declare_dsv4(d, l);
        (MixerW::Dsv4(mixer), Some(hc))
    } else if c.is_mla_layer(l) {
        let mla = declare_mla(d, l);
        let hc = (c.is_hy_v4_core() || c.glm5_next).then(|| LayerHcW {
            attn: declare_hc_triple(d),
            ffn: declare_hc_triple(d),
        });
        (MixerW::Mla(mla), hc)
    } else if c.is_kda_layer(l) {
        let kda = declare_kda(d, l);
        let hc = c.glm5_next.then(|| LayerHcW {
            attn: declare_hc_triple(d),
            ffn: declare_hc_triple(d),
        });
        (MixerW::Kda(kda), hc)
    } else if c.is_delta_layer(l) {
        (MixerW::DeltaNet(declare_delta_net(d)), None)
    } else if c.falcon_h1 {
        (
            MixerW::AttnMamba2(declare_attn(d, l), declare_mamba2(d, l)),
            None,
        )
    } else if c.is_mamba2_layer(l) {
        (MixerW::Mamba2(declare_mamba2(d, l)), None)
    } else if c.is_shortconv_layer(l) {
        (MixerW::ShortConv(declare_short_conv(d)), None)
    } else if c.is_nemotron_ffn_layer(l) {
        (MixerW::None, None)
    } else {
        (MixerW::Attn(declare_attn(d, l)), None)
    };
    let PreFfnNorms {
        attn_sub_norm,
        post_attn,
        post_attn_b,
        post_attn_2,
        post_attn_2_b,
        ffn_norm,
        ffn_norm_b,
        q4_ffn_hc,
    } = declare_pre_ffn_norms(d, l);
    let q4_hc = q4_attn_hc.zip(q4_ffn_hc);
    let ffn = declare_ffn(d, l);
    let (ffn_sub_norm, post_ffw, post_ffw_b) = declare_post_ffn(d, l);
    let [pl_inp_gate, pl_proj, pl_post_norm] = declare_per_layer_input(d);
    let gemma3n = declare_gemma3n_layer(d);
    LayerW {
        attn_norm,
        attn_norm_b,
        attn_res_score,
        ffn_res_score,
        mixer,
        hc,
        q4_hc,
        q4_ple,
        dsv41_engram,
        attn_sub_norm,
        post_attn,
        post_attn_b,
        post_attn_2,
        post_attn_2_b,
        ffn_norm,
        ffn_norm_b,
        ffn,
        ffn_sub_norm,
        post_ffw,
        post_ffw_b,
        attn_norm_2,
        pl_inp_gate,
        pl_proj,
        pl_post_norm,
        gemma3n,
    }
}

// ── the norms around the FFN, and the FFN ────────────────────────────────────────────────────

/// The norms between the mixer and the FFN.
fn upload_pre_ffn_norms(up: &mut Uploader<'_>, l: usize) -> AResult<()> {
    let c = up.cx.c;
    if c.is_bert_encoder() {
        up.wload_layer(l, "attn_output_norm.weight")?;
        up.wload_layer(l, "attn_output_norm.bias")?;
        if up.cx.has_attn_norm_2[l] {
            up.wload_layer(l, "attn_norm_2.weight")?;
            up.wload_layer(l, "attn_norm_2.bias")?;
        }
        return Ok(());
    }
    if c.nemotron_h || c.cohere2 {
        return Ok(());
    }
    // bitnet SubLN: the attention-output RMSNorm sits BETWEEN the attention op and `wo` in
    // the graph, but load order is arbitrary as long as `declare_pre_ffn_norms` mirrors it —
    // kept right after `attn_output` (its logical neighbor). `[n_embd]`, resident (small f32
    // norm).
    if c.sub_norm && !c.is_qwen35_delta_layer(l) {
        up.wload_layer(l, "attn_sub_norm.weight")?;
    }
    if up.cx.has_attn_post_norm[l] {
        up.wload_layer(
            l,
            if c.plamo2 {
                "post_attention_norm"
            } else {
                "post_attention_norm.weight"
            },
        )?;
    }
    if c.qwen4exp {
        return upload_q4_hc(up, l, "hc_ffn");
    }
    // qwen35 / qwen3next (on BOTH layer kinds), gpt-oss and seed_oss name their post-mixer/pre-FFN
    // norm `post_attention_norm.weight` (not `ffn_norm.weight`) — same role (`lw.ffn_norm`),
    // different tensor name; falcon-h1 writes bare `ffn_norm` with no `.weight` suffix.
    let ffn_norm_name = if c.qwen35 || c.qwen3next || c.gpt_oss || c.seed_oss {
        "post_attention_norm.weight"
    } else if c.falcon_h1 {
        "ffn_norm"
    } else {
        "ffn_norm.weight"
    };
    up.wload_layer(l, ffn_norm_name)?;
    if c.pockettts {
        up.wload_layer(l, "ffn_norm.bias")?;
    }
    Ok(())
}

fn declare_pre_ffn_norms(d: &mut Declarer<'_>, l: usize) -> PreFfnNorms {
    let c = d.cx.c;
    if c.is_bert_encoder() {
        let post_attn = Some(d.wpush());
        let post_attn_b = Some(d.wpush());
        let (post_attn_2, post_attn_2_b) = if d.cx.has_attn_norm_2[l] {
            (Some(d.wpush()), Some(d.wpush()))
        } else {
            (None, None)
        };
        return PreFfnNorms {
            attn_sub_norm: None,
            post_attn,
            post_attn_b,
            post_attn_2,
            post_attn_2_b,
            ffn_norm: None,
            ffn_norm_b: None,
            q4_ffn_hc: None,
        };
    }
    if c.nemotron_h || c.cohere2 {
        return PreFfnNorms {
            attn_sub_norm: None,
            post_attn: None,
            post_attn_b: None,
            post_attn_2: None,
            post_attn_2_b: None,
            ffn_norm: None,
            ffn_norm_b: None,
            q4_ffn_hc: None,
        };
    }
    let attn_sub_norm = (c.sub_norm && !c.is_qwen35_delta_layer(l)).then(|| d.wpush());
    let post_attn = d.cx.has_attn_post_norm[l].then(|| d.wpush());
    let (ffn_norm, ffn_norm_b, q4_ffn_hc) = if c.qwen4exp {
        (None, None, Some(declare_q4_hc(d, true)))
    } else {
        (Some(d.wpush()), c.pockettts.then(|| d.wpush()), None)
    };
    PreFfnNorms {
        attn_sub_norm,
        post_attn,
        post_attn_b: None,
        post_attn_2: None,
        post_attn_2_b: None,
        ffn_norm,
        ffn_norm_b,
        q4_ffn_hc,
    }
}

/// Ungated GELU dense FFN (`nomic-bert-moe` dense layers): `ffn_up`, `ffn_down`, and optional
/// biases.
fn upload_nomic_dense_ffn(up: &mut Uploader<'_>, l: usize) -> AResult<()> {
    up.wload_layer(l, "ffn_up.weight")?;
    up.wload_layer(l, "ffn_down.weight")?;
    if up.cx.has_ffn_up_bias[l] {
        up.wload_layer(l, "ffn_up.bias")?;
    }
    if up.cx.has_ffn_down_bias[l] {
        up.wload_layer(l, "ffn_down.bias")?;
    }
    Ok(())
}

fn declare_nomic_dense_ffn(d: &mut Declarer<'_>, l: usize) -> FfnW {
    let wup = d.wpush();
    let wdown = d.wpush();
    let up_b = d.cx.has_ffn_up_bias[l].then(|| d.wpush());
    let down_b = d.cx.has_ffn_down_bias[l].then(|| d.wpush());
    FfnW::DenseGelu {
        wup,
        wdown,
        up_b,
        down_b,
    }
}

/// Ungated ReLU² dense FFN (`nemotron_h`): `ffn_up`, `ffn_down`, and optional biases.
fn upload_nemotron_dense_ffn(up: &mut Uploader<'_>, l: usize) -> AResult<()> {
    up.wload_layer(l, "ffn_up.weight")?;
    up.wload_layer(l, "ffn_down.weight")?;
    if up.cx.has_ffn_up_bias[l] {
        up.wload_layer(l, "ffn_up.bias")?;
    }
    if up.cx.has_ffn_down_bias[l] {
        up.wload_layer(l, "ffn_down.bias")?;
    }
    Ok(())
}

fn declare_nemotron_dense_ffn(d: &mut Declarer<'_>, l: usize) -> FfnW {
    let wup = d.wpush();
    let wdown = d.wpush();
    let up_b = d.cx.has_ffn_up_bias[l].then(|| d.wpush());
    let down_b = d.cx.has_ffn_down_bias[l].then(|| d.wpush());
    FfnW::DenseReluSquared {
        wup,
        wdown,
        up_b,
        down_b,
    }
}

/// The dense gate/up (one concatenated `[2*nff, ne]` tensor under `fuse_gu`, see the comment at
/// its definition) and down weights, plus optional `ffn_{gate,up,down}.bias` vectors.
fn upload_dense_ffn(up: &mut Uploader<'_>, l: usize) -> AResult<()> {
    if up.cx.c.plamo2 || up.cx.c.apertus || up.cx.c.modern_bert {
        up.wload_layer(l, "ffn_up.weight")?;
        up.wload_layer(l, "ffn_down.weight")?;
        return Ok(());
    }
    if up.cx.c.jina_bert_v2 {
        if up.cx.has_ffn_gate[l] {
            up.wload_layer(l, "ffn_gate.weight")?;
            up.wload_layer(l, "ffn_up.weight")?;
            if up.cx.has_ffn_up_bias[l] {
                up.wload_layer(l, "ffn_up.bias")?;
            }
            up.wload_layer(l, "ffn_down.weight")?;
            if up.cx.has_ffn_down_bias[l] {
                up.wload_layer(l, "ffn_down.bias")?;
            }
        } else if up.cx.has_fused_ffn_up[l] {
            up.wload_layer(l, "ffn_up.weight")?;
            if up.cx.has_ffn_up_bias[l] {
                up.wload_layer(l, "ffn_up.bias")?;
            }
            up.wload_layer(l, "ffn_down.weight")?;
            if up.cx.has_ffn_down_bias[l] {
                up.wload_layer(l, "ffn_down.bias")?;
            }
        } else {
            upload_nomic_dense_ffn(up, l)?;
        }
        return Ok(());
    }
    if up.cx.fuse_gu {
        up.wload(&[&blk(l, "ffn_gate.weight"), &blk(l, "ffn_up.weight")])?;
    } else {
        up.wload_layer(l, "ffn_gate.weight")?;
        up.wload_layer(l, "ffn_up.weight")?;
    }
    if up.cx.has_ffn_gate_bias[l] {
        up.wload_layer(l, "ffn_gate.bias")?;
    }
    if up.cx.has_ffn_up_bias[l] {
        up.wload_layer(l, "ffn_up.bias")?;
    }
    up.wload_layer(l, "ffn_down.weight")?;
    if up.cx.has_ffn_down_bias[l] {
        up.wload_layer(l, "ffn_down.bias")?;
    }
    Ok(())
}

fn declare_dense_ffn(d: &mut Declarer<'_>, l: usize) -> FfnW {
    if d.cx.c.apertus {
        let wup = d.wpush();
        let wdown = d.wpush();
        FfnW::DenseXielu { wup, wdown }
    } else if d.cx.c.jina_bert_v2 {
        if d.cx.has_ffn_gate[l] {
            let wgate = d.wpush();
            let wup = d.wpush();
            let up_b = d.cx.has_ffn_up_bias[l].then(|| d.wpush());
            let wdown = d.wpush();
            let down_b = d.cx.has_ffn_down_bias[l].then(|| d.wpush());
            FfnW::Dense {
                wgate,
                wup,
                wdown,
                gate_b: None,
                up_b,
                down_b,
            }
        } else if d.cx.has_fused_ffn_up[l] {
            let wgu = d.wpush();
            let gu_b = d.cx.has_ffn_up_bias[l].then(|| d.wpush());
            let wdown = d.wpush();
            let down_b = d.cx.has_ffn_down_bias[l].then(|| d.wpush());
            FfnW::DenseFused {
                wgu,
                wdown,
                gu_b,
                down_b,
            }
        } else {
            declare_nomic_dense_ffn(d, l)
        }
    } else if d.cx.fuse_gu || d.cx.c.plamo2 || d.cx.c.modern_bert {
        debug_assert!(!d.cx.has_ffn_gate_bias[l] && !d.cx.has_ffn_up_bias[l]);
        let wgu = d.wpush();
        let wdown = d.wpush();
        let down_b = d.cx.has_ffn_down_bias[l].then(|| d.wpush());
        FfnW::DenseFused {
            wgu,
            wdown,
            gu_b: None,
            down_b,
        }
    } else {
        let wgate = d.wpush();
        let wup = d.wpush();
        let gate_b = d.cx.has_ffn_gate_bias[l].then(|| d.wpush());
        let up_b = d.cx.has_ffn_up_bias[l].then(|| d.wpush());
        let wdown = d.wpush();
        let down_b = d.cx.has_ffn_down_bias[l].then(|| d.wpush());
        FfnW::Dense {
            wgate,
            wup,
            wdown,
            gate_b,
            up_b,
            down_b,
        }
    }
}

/// Dual FFN: dense GeGLU (n_ff=2112) ∥ 128-expert MoE (fused gate_up_exps + a per-expert down
/// scale), summed — see docs/models/diffusion-gemma.md's FFN wiring. Shared by diffusion-gemma
/// and the autoregressive gemma4 MoE (26B-A4B); identical tensors.
fn upload_dual_moe(up: &mut Uploader<'_>, l: usize) -> AResult<()> {
    let c = up.cx.c;
    upload_dense_ffn(up, l)?;
    for name in [
        "post_ffw_norm_1.weight",
        "pre_ffw_norm_2.weight",
        "ffn_gate_inp.weight",
    ] {
        up.wload_layer(l, name)?;
    }
    // Pre-scale the router input scale by `1/sqrt(ne)` at load so the graph's router
    // input is one `Op::RmsNorm` with `router_scale` as its weight.
    let ne = c.n_embd as f32;
    up.wload_scaled_f32_layer(l, "ffn_gate_inp.scale", 1.0 / ne.sqrt())?;
    for name in [
        "ffn_gate_up_exps.weight",
        "ffn_down_exps.weight",
        "ffn_down_exps.scale",
        "post_ffw_norm_2.weight",
    ] {
        up.wload_layer(l, name)?;
    }
    let n_expert = c.moe.as_ref().expect("dual_moe without MoeConfig").n_expert;
    if let Some(in_s) = read_expert_scale(up, l, "ffn_gate_up_exps.scale", n_expert)?
        && in_s.iter().any(|&v| v != 1.0)
    {
        up.upload_owned(
            &blk(l, "ffn_gate_up_exps.scale"),
            DType::F32,
            bytemuck::cast_slice(&in_s).to_vec(),
            n_expert,
        )?;
        up.layer_has_in_scale[l] = true;
    }
    Ok(())
}

fn declare_dual_moe(d: &mut Declarer<'_>, l: usize) -> FfnW {
    let fuse_gu = d.cx.fuse_gu;
    let d_gate = d.wpush();
    // fused: `d_up` is the SAME handle as `d_gate` (one concatenated upload, see
    // `upload_dense_ffn`) — never separately read; mirrors `FfnW::Moe`'s
    // `up_exps: gate_up_exps` pattern for the same reason.
    let d_up = if fuse_gu { d_gate } else { d.wpush() };
    let d_down = d.wpush();
    let d_post_norm = d.wpush();
    let m_pre_norm = d.wpush();
    let router = d.wpush();
    let router_scale = d.wpush();
    let gate_up_exps = d.wpush();
    let down_exps = d.wpush();
    let down_scale = d.wpush();
    let m_post_norm = d.wpush();
    let in_scale = d.cx.layout.layer_has_in_scale[l].then(|| d.wpush());
    FfnW::DiffusionMoe {
        d_gate,
        d_up,
        fused_gu: fuse_gu,
        d_down,
        d_post_norm,
        m_pre_norm,
        router,
        router_scale,
        gate_up_exps,
        down_exps,
        down_scale,
        in_scale,
        m_post_norm,
    }
}

/// Read an optional per-expert `F32` `.scale` tensor (`[1]` broadcast or `[n_expert]`).
fn read_expert_scale(
    up: &Uploader<'_>,
    l: usize,
    role: &str,
    n_expert: usize,
) -> AResult<Option<Vec<f32>>> {
    let name = blk(l, role);
    let Some(t) = up.cx.g.tensors().iter().find(|t| t.name == name) else {
        return Ok(None);
    };
    if t.dtype != DType::F32 {
        return Err(anyhow!(
            "{name}: expert scale tensor must be F32, got {:?}",
            t.dtype
        ));
    }
    let tb = up
        .cx
        .g
        .tensor_bytes_arc(&name)
        .map_err(|e| anyhow!("{e}"))?;
    let vals = crate::dequant_block(DType::F32, &tb).map_err(|e| anyhow!("{e}"))?;
    if vals.iter().any(|v| !v.is_finite()) {
        return Err(anyhow!("{name}: expert scale values must be finite"));
    }
    if vals.len() == 1 {
        Ok(Some(vec![vals[0]; n_expert]))
    } else if vals.len() == n_expert {
        Ok(Some(vals))
    } else {
        Err(anyhow!(
            "{name}: expected 1 or {n_expert} elements, got shape {:?}",
            t.shape
        ))
    }
}

/// Combine optional `ffn_{gate,up,gate_up,down}_exps.scale` tensors into `in_scale` and
/// `down_scale` tables uploaded for `Op::MoeFfn`.
fn upload_moe_scales(
    up: &mut Uploader<'_>,
    l: usize,
    ungated: bool,
    fused_gate_up: bool,
) -> AResult<()> {
    let c = up.cx.c;
    let n_expert = c
        .moe
        .as_ref()
        .expect("moe layer without MoeConfig")
        .n_expert;
    let down_s = read_expert_scale(up, l, "ffn_down_exps.scale", n_expert)?;
    let (in_role, in_s, out_s) = if fused_gate_up {
        (
            "ffn_gate_up_exps.scale",
            read_expert_scale(up, l, "ffn_gate_up_exps.scale", n_expert)?,
            down_s,
        )
    } else if ungated {
        (
            "ffn_up_exps.scale",
            read_expert_scale(up, l, "ffn_up_exps.scale", n_expert)?,
            down_s,
        )
    } else {
        let gate_s = read_expert_scale(up, l, "ffn_gate_exps.scale", n_expert)?;
        let up_s = read_expert_scale(up, l, "ffn_up_exps.scale", n_expert)?;
        if gate_s == up_s {
            ("ffn_gate_exps.scale", gate_s, down_s)
        } else {
            let clamped = c.swiglu_clamp_exp.get(l).copied().unwrap_or(0.0) != 0.0;
            if c.gpt_oss || clamped {
                return Err(anyhow!(
                    "blk.{l}: distinct ffn_gate_exps.scale and ffn_up_exps.scale cannot fold \
                     through clamped or gpt-oss SwiGLU"
                ));
            }
            let mut in_vec = Vec::with_capacity(n_expert);
            let mut out_vec = Vec::with_capacity(n_expert);
            for e in 0..n_expert {
                let g = gate_s.as_ref().map_or(1.0, |v| v[e]);
                let u = up_s.as_ref().map_or(1.0, |v| v[e]);
                let d = down_s.as_ref().map_or(1.0, |v| v[e]);
                let folded = if g == 0.0 { d } else { d * (u / g) };
                if !folded.is_finite() {
                    return Err(anyhow!(
                        "blk.{l}: folded MoE scale d * (u / g) overflows f32 for expert {e} \
                         (g={g}, u={u}, d={d})"
                    ));
                }
                in_vec.push(g);
                out_vec.push(folded);
            }
            ("ffn_gate_exps.scale", Some(in_vec), Some(out_vec))
        }
    };
    let non_unit = |v: Vec<f32>| v.iter().any(|&x| x != 1.0).then_some(v);
    if let Some(in_v) = in_s.and_then(non_unit) {
        up.upload_owned(
            &blk(l, in_role),
            DType::F32,
            bytemuck::cast_slice(&in_v).to_vec(),
            n_expert,
        )?;
        up.layer_has_in_scale[l] = true;
    }
    if let Some(out_v) = out_s.and_then(non_unit) {
        if c.gpt_oss {
            return Err(anyhow!(
                "blk.{l}: non-unit ffn_down_exps.scale is not supported alongside gpt-oss expert biases"
            ));
        }
        up.upload_owned(
            &blk(l, "ffn_down_exps.scale"),
            DType::F32,
            bytemuck::cast_slice(&out_v).to_vec(),
            n_expert,
        )?;
        up.layer_has_down_scale[l] = true;
    }
    Ok(())
}

/// qwen3moe / qwen35moe / llama4 / deepseek / ernie4_5-moe (MoE layer): router + stacked
/// per-expert gate/up/down banks (plus optional `hy_v4_flash` LatentMoE down/up projections).
fn upload_moe(up: &mut Uploader<'_>, l: usize) -> AResult<()> {
    let c = up.cx.c;
    up.wload_layer(l, "ffn_gate_inp.weight")?;
    if c.nemotron_h {
        up.wload_layer(l, "ffn_up_exps.weight")?;
        up.wload_layer(l, "ffn_down_exps.weight")?;
        upload_moe_scales(up, l, true, false)?;
        up.wload_layer(l, "exp_probs_b.bias")?;
        up.layer_has_epb[l] = true;
        if up.cx.has_latent_moe[l] {
            up.wload_layer(l, "ffn_latent_down.weight")?;
            up.wload_layer(l, "ffn_latent_up.weight")?;
        }
        if c.shexp_ff > 0 {
            up.wload_layer(l, "ffn_up_shexp.weight")?;
            up.wload_layer(l, "ffn_down_shexp.weight")?;
        }
        return Ok(());
    }
    if c.hy_v4_flash && c.expert_latent_length > 0 {
        up.wload_layer(l, "ffn_routed_down.weight")?;
        up.wload_layer(l, "ffn_routed_up.weight")?;
    }
    let fused_gate_up = c.is_fused_exps_layer(l);
    let ungated = up.cx.has_ungated_exps[l];
    if fused_gate_up {
        up.wload_layer(l, "ffn_gate_up_exps.weight")?;
    } else {
        if !ungated {
            up.wload_layer(l, "ffn_gate_exps.weight")?;
        }
        up.wload_layer(l, "ffn_up_exps.weight")?;
    }
    up.wload_layer(l, "ffn_down_exps.weight")?;
    upload_moe_scales(up, l, ungated, fused_gate_up)?;
    if c.gpt_oss {
        for name in [
            "ffn_gate_inp.bias",
            "ffn_gate_exps.bias",
            "ffn_up_exps.bias",
            "ffn_down_exps.bias",
        ] {
            up.wload_layer(l, name)?;
        }
    }
    // Optional per layer where the reference loads it so (`Config::optional_router_bias`:
    // deepseek2, ernie4_5-moe, hy_v3 — hy-v3.cpp uses bare `blk.{l}.exp_probs_b`).
    if c.optional_router_bias {
        let bare_name = blk(l, "exp_probs_b");
        let bias_name = blk(l, "exp_probs_b.bias");
        if c.hy_v3 && up.cx.g.tensors().iter().any(|t| t.name == bare_name) {
            up.wload(&[&bare_name])?;
            up.layer_has_epb[l] = true;
        } else if up.cx.g.tensors().iter().any(|t| t.name == bias_name) {
            up.wload(&[&bias_name])?;
            up.layer_has_epb[l] = true;
        }
    }
    // MiniMax M2 & M3 / GLM5-Next / LFM2-MoE / MiniCPM5-MoE / AFMoE / BailingMoe3 / Dots3Note /
    // Zonos3: `exp_probs_b.bias` is created unconditionally per MoE layer.
    if c.minimax_m2
        || c.minimax_m3
        || c.glm5_next
        || c.lfm2
        || c.minicpm5_moe
        || c.afmoe
        || c.bailingmoe3
        || c.dots3note
        || c.zonos3
    {
        up.wload_layer(l, "exp_probs_b.bias")?;
        up.layer_has_epb[l] = true;
    }
    if c.deepseek4 {
        // Hash-routed MoE: the first `hash_layer_count` layers pick their experts from
        // a token-id → expert-id table INSTEAD of scoring the router bias, so the two
        // tensors are mutually exclusive per layer — `deepseek4.cpp` creates exactly
        // one of them. A V4 file is not optional about either (unlike deepseek2's
        // `exp_probs_b`, which the pre-V3 GGUFs simply do not have).
        if c.is_hash_moe_layer(l) {
            up.wload_layer(l, "ffn_gate_tid2eid.weight")?;
        } else {
            up.wload_layer(l, "exp_probs_b.bias")?;
            up.layer_has_epb[l] = true;
        }
    }
    if c.kimi_k3 && up.cx.has_latent_moe[l] {
        up.wload_layer(l, "ffn_routed_down.weight")?;
        if up.cx.has_routed_norm[l] {
            up.wload_layer(l, "ffn_routed_norm.weight")?;
        }
        up.wload_layer(l, "ffn_routed_up.weight")?;
    }
    if c.zonos3 && up.cx.has_latent_moe[l] {
        up.wload_layer(l, "ffn_latent_down.weight")?;
        up.wload_layer(l, "ffn_latent_up.weight")?;
    }
    if c.shexp_ff > 0 {
        // Shared expert (qwen35moe / llama4): a dense SwiGLU FFN alongside the routed
        // bank. qwen35moe gates it by a per-token sigmoid (`ffn_gate_inp_shexp`); llama4
        // has no gate tensor and sums it in plain — see `FfnW::Moe`'s `shexp` field.
        if c.shexp_gated {
            up.wload_layer(l, "ffn_gate_inp_shexp.weight")?;
        }
        if up.cx.shexp_wgu {
            up.wload(&[
                &blk(l, "ffn_gate_shexp.weight"),
                &blk(l, "ffn_up_shexp.weight"),
            ])?;
        } else {
            up.wload_layer(l, "ffn_gate_shexp.weight")?;
            up.wload_layer(l, "ffn_up_shexp.weight")?;
        }
        up.wload_layer(l, "ffn_down_shexp.weight")?;
    }
    Ok(())
}

fn declare_moe(d: &mut Declarer<'_>, l: usize) -> FfnW {
    let cx = d.cx;
    let c = cx.c;
    let router = d.wpush();
    if c.nemotron_h {
        let up_exps = d.wpush();
        let down_exps = d.wpush();
        let in_scale = cx.layout.layer_has_in_scale[l].then(|| d.wpush());
        let down_scale = cx.layout.layer_has_down_scale[l].then(|| d.wpush());
        let exp_probs_b = cx.layer_has_epb[l].then(|| d.wpush());
        let (latent_down, latent_up) = if cx.has_latent_moe[l] {
            (Some(d.wpush()), Some(d.wpush()))
        } else {
            (None, None)
        };
        let shexp = (c.shexp_ff > 0).then(|| MoeSharedW::Ungated {
            wup: d.wpush(),
            wdown: d.wpush(),
        });
        return FfnW::Moe {
            router,
            gate_exps: up_exps,
            up_exps,
            fused_gate_up: false,
            ungated: true,
            down_exps,
            in_scale,
            down_scale,
            latent_down,
            latent_norm: None,
            latent_up,
            exp_probs_b,
            tid2eid: None,
            bias: None,
            shexp,
        };
    }
    let (latent_down, latent_up) = if c.hy_v4_flash && c.expert_latent_length > 0 {
        (Some(d.wpush()), Some(d.wpush()))
    } else {
        (None, None)
    };
    let fused_gate_up = c.is_fused_exps_layer(l);
    let ungated = cx.has_ungated_exps[l];
    // A fused bank is one upload: `up_exps` is the SAME handle as `gate_exps`, never read.
    // An ungated bank (`granitehybrid` without `ffn_gate_exps.weight`) aliases `gate_exps` to
    // `up_exps`, matching `nemotron_h_moe`.
    let (gate_exps, up_exps) = if fused_gate_up || ungated {
        let e = d.wpush();
        (e, e)
    } else {
        (d.wpush(), d.wpush())
    };
    let down_exps = d.wpush();
    let in_scale = cx.layout.layer_has_in_scale[l].then(|| d.wpush());
    let down_scale = cx.layout.layer_has_down_scale[l].then(|| d.wpush());
    // The order `upload_moe` uploads them in: router, gate, up, down, scales.
    let bias = c.gpt_oss.then(|| MoeBiasW {
        router: d.wpush(),
        gate: d.wpush(),
        up: d.wpush(),
        down: d.wpush(),
    });
    let exp_probs_b = cx.layer_has_epb[l].then(|| d.wpush());
    let tid2eid = c.is_hash_moe_layer(l).then(|| d.wpush());
    let (latent_down, latent_norm, latent_up) = if c.kimi_k3 && cx.has_latent_moe[l] {
        (
            Some(d.wpush()),
            cx.has_routed_norm[l].then(|| d.wpush()),
            Some(d.wpush()),
        )
    } else if c.zonos3 && cx.has_latent_moe[l] {
        (Some(d.wpush()), None, Some(d.wpush()))
    } else {
        (latent_down, None, latent_up)
    };
    FfnW::Moe {
        router,
        gate_exps,
        up_exps,
        fused_gate_up,
        ungated,
        down_exps,
        in_scale,
        down_scale,
        latent_down,
        latent_norm,
        latent_up,
        bias,
        // ONE slot, two possible tensors: on deepseek4 `upload_moe` uploads
        // `ffn_gate_tid2eid.weight` on a hash-routed layer and `exp_probs_b.bias` on every
        // other, exclusively — so exactly one handle is pushed here, in that slot.
        exp_probs_b,
        tid2eid,
        // `gate_inp` (qwen35moe only) precedes the gate/up/down. llama4 has no gate tensor
        // (`gate_inp = None`).
        shexp: (c.shexp_ff > 0).then(|| {
            let gate_inp = c.shexp_gated.then(|| d.wpush());
            if cx.shexp_wgu {
                MoeSharedW::Fused {
                    gate_inp,
                    wgu: d.wpush(),
                    wdown: d.wpush(),
                }
            } else {
                MoeSharedW::Split {
                    gate_inp,
                    wgate: d.wpush(),
                    wup: d.wpush(),
                    wdown: d.wpush(),
                }
            }
        }),
    }
}

/// The layer's FFN. The dense layers `Config::is_moe_layer` leaves out (a leading dense block, or
/// off the interleave step) take the dense weights.
fn upload_ffn(up: &mut Uploader<'_>, l: usize) -> AResult<()> {
    let c = up.cx.c;
    if c.nemotron_h {
        if !c.is_nemotron_ffn_layer(l) {
            Ok(())
        } else if c.moe.is_some() {
            upload_moe(up, l)
        } else {
            upload_nemotron_dense_ffn(up, l)
        }
    } else if c.dual_moe() {
        upload_dual_moe(up, l)
    } else if c.moe.is_some() && c.is_moe_layer(l) {
        upload_moe(up, l)
    } else if c.nomic_bert_moe || c.jina_bert_v3 || c.pockettts || c.kokoro {
        upload_nomic_dense_ffn(up, l)
    } else {
        upload_dense_ffn(up, l)
    }
}

fn declare_ffn(d: &mut Declarer<'_>, l: usize) -> FfnW {
    let c = d.cx.c;
    if c.nemotron_h {
        if !c.is_nemotron_ffn_layer(l) {
            FfnW::None
        } else if c.moe.is_some() {
            declare_moe(d, l)
        } else {
            declare_nemotron_dense_ffn(d, l)
        }
    } else if c.dual_moe() {
        declare_dual_moe(d, l)
    } else if c.moe.is_some() && c.is_moe_layer(l) {
        declare_moe(d, l)
    } else if c.nomic_bert_moe || c.jina_bert_v3 || c.pockettts || c.kokoro {
        declare_nomic_dense_ffn(d, l)
    } else {
        declare_dense_ffn(d, l)
    }
}

/// The norms after the FFN weights.
fn upload_post_ffn(up: &mut Uploader<'_>, l: usize) -> AResult<()> {
    let c = up.cx.c;
    if c.is_bert_encoder() {
        up.wload_layer(l, "layer_output_norm.weight")?;
        up.wload_layer(l, "layer_output_norm.bias")?;
        return Ok(());
    }
    // bitnet SubLN: the FFN-intermediate RMSNorm (`[n_ff]`) applied BEFORE `ffn_down` in the
    // graph; loaded here, after the FFN weights. Only bitnet is dense-gated AND `sub_norm`, so
    // this never fires on a MoE/dual-FFN layer.
    if c.sub_norm {
        up.wload_layer(l, "ffn_sub_norm.weight")?;
    }
    if up.cx.has_ffn_post_norm[l] {
        up.wload_layer(
            l,
            if c.plamo2 {
                "post_ffw_norm"
            } else {
                "post_ffw_norm.weight"
            },
        )?;
    }
    Ok(())
}

/// `(ffn_sub_norm, post_ffw, post_ffw_b)`.
fn declare_post_ffn(
    d: &mut Declarer<'_>,
    l: usize,
) -> (Option<TensorId>, Option<TensorId>, Option<TensorId>) {
    let c = d.cx.c;
    if c.is_bert_encoder() {
        return (None, Some(d.wpush()), Some(d.wpush()));
    }
    let ffn_sub_norm = c.sub_norm.then(|| d.wpush());
    let post_ffw = d.cx.has_ffn_post_norm[l].then(|| d.wpush());
    (ffn_sub_norm, post_ffw, None)
}

/// gemma4 E2B's per-layer input-embedding application weights.
fn upload_per_layer_input(up: &mut Uploader<'_>, l: usize) -> AResult<()> {
    if up.cx.c.n_embd_per_layer > 0 {
        up.wload_layer(l, "inp_gate.weight")?;
        up.wload_layer(l, "proj.weight")?;
        up.wload_layer(l, "post_norm.weight")?;
    }
    Ok(())
}

/// `[inp_gate, proj, post_norm]`.
fn declare_per_layer_input(d: &mut Declarer<'_>) -> [Option<TensorId>; 3] {
    if d.cx.c.n_embd_per_layer > 0 {
        [Some(d.wpush()), Some(d.wpush()), Some(d.wpush())]
    } else {
        [None; 3]
    }
}

fn upload_gemma3n_layer(up: &mut Uploader<'_>, l: usize) -> AResult<()> {
    if up.cx.c.gemma3n {
        for name in [
            "altup_correct_coef.weight",
            "altup_correct_scale.weight",
            "altup_predict_coef.weight",
            "altup_router.weight",
            "altup_router_norm.weight",
            "laurel_l.weight",
            "laurel_r.weight",
            "laurel_post_norm.weight",
        ] {
            up.wload_layer(l, name)?;
        }
    }
    Ok(())
}

fn declare_gemma3n_layer(d: &mut Declarer<'_>) -> Option<AltupLaurelW> {
    d.cx.c.gemma3n.then(|| AltupLaurelW {
        correct_coef: d.wpush(),
        correct_scale: d.wpush(),
        predict_coef: d.wpush(),
        router: d.wpush(),
        router_norm: d.wpush(),
        laurel_l: d.wpush(),
        laurel_r: d.wpush(),
        laurel_post_norm: d.wpush(),
    })
}
