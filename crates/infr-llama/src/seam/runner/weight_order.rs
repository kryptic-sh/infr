//! A model's weights, as two walks that must stay in one order: [`load_weights`] uploads them and
//! [`declare_weights`] declares a graph's handles over the buffers it made. What uploads a group
//! of weights and what declares it sit next to each other; a weight added, removed or moved in one
//! is added, removed or moved in the other. The declare walk takes the uploads sequentially: a
//! walk whose count differs from the upload's fails loudly, but a reordering with the same count
//! binds weights to the wrong handles, silently.
use crate::seam::weights::{FfnW, HcTriple, LayerW, MixerW, MoeSharedW};
use crate::seam::BindWeight;
use crate::Config;
use anyhow::{anyhow, Result as AResult};
use infr_core::backend::{Backend, Buffer, BufferUsage};
use infr_core::graph::Graph;
use infr_core::tensor::{DType, TensorDesc, TensorId};
use infr_core::{Exl3Weights, WeightSource};
use infr_gguf::Gguf;
use std::collections::HashMap;

mod bytes;
mod mixers;
#[cfg(test)]
pub(super) use bytes::permute_neox_rows;
pub(crate) use bytes::{is_norm_weight, widen_to_f32_bytes};
use mixers::{
    declare_attn, declare_delta_net, declare_dsv4, declare_hc_triple, declare_mla,
    declare_short_conv, upload_attn_norms_and_output, upload_attn_projections, upload_delta_net,
    upload_dsv4, upload_mla, upload_short_conv,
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
    pub(super) has_k_norm: &'a [bool],
    pub(super) fuse_qkv: bool,
    pub(super) fuse_gu: bool,
    pub(super) gpu_embed: bool,
    pub(super) untied_lm: bool,
    pub(super) gpu_ple: bool,
}

/// What declaring a graph's weight handles reads: what the upload recorded and chose, in the same
/// terms, and the two facts of the graph being built that add to it.
pub(super) struct DeclareCtx<'a> {
    pub(super) c: &'a Config,
    pub(super) wspecs: &'a [(DType, usize)],
    pub(super) layer_has_epb: &'a [bool],
    pub(super) has_wv: &'a [bool],
    pub(super) has_wk: &'a [bool],
    pub(super) has_k_norm: &'a [bool],
    pub(super) fuse_qkv: bool,
    pub(super) fuse_gu: bool,
    pub(super) gpu_embed: bool,
    pub(super) untied_lm: bool,
    pub(super) gpu_ple: bool,
    pub(super) gpu_sc: Option<bool>,
    pub(super) batch: usize,
}

/// The weight handles of one graph (`declare_weights`).
pub(super) struct Declared {
    pub(super) weights: Vec<TensorId>,
    pub(super) lw: Vec<LayerW>,
    pub(super) w_out_norm: TensorId,
    pub(super) w_lm: TensorId,
    pub(super) hc_head: Option<HcTriple>,
    pub(super) w_embd: Option<TensorId>,
    pub(super) w_ple: Option<TensorId>,
    pub(super) self_cond: SelfCond,
    pub(super) mp_w: Option<TensorId>,
    pub(super) pn_w: Option<TensorId>,
    pub(super) ones: Ones,
    pub(super) mla_q_gain: Option<TensorId>,
    pub(super) ix_q_gain: Option<TensorId>,
    pub(super) hadamard: Option<crate::hadamard::HadamardOps>,
    pub(super) exl3_signs: HashMap<TensorId, (TensorId, TensorId)>,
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
    /// The dual-FFN MoE router's input norm. The prologue also uses it for the canvas
    /// embedding's post-norm on a `gpu_sc` build.
    pub(super) router: Option<TensorId>,
    /// llama4's per-head Q and K norm.
    pub(super) qk: Option<TensorId>,
    /// DeepSeek V4's norm before each hyper-connection mix.
    pub(super) hc: Option<TensorId>,
}

/// The handles of a layer's norms between its mixer and its FFN.
struct PreFfnNorms {
    attn_sub_norm: Option<TensorId>,
    post_attn: Option<TensorId>,
    ffn_norm: TensorId,
}

/// What [`load_weights`] uploaded.
pub(super) struct Loaded {
    /// The weight buffers, in the order [`declare_weights`] declares them.
    pub(super) wbufs: Vec<Box<dyn Buffer>>,
    /// Each buffer's (dtype, numel).
    pub(super) wspecs: Vec<(DType, usize)>,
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
        })
    }

    /// Load one weight (zero-copy mmap slice — no alloc, no memcpy) or several as one fused group
    /// (the combined gate+up upload; same dtype, row-major concat of [nff, ne] tensors = a valid
    /// [k*nff, ne] tensor). An unpermuted group of a row format goes up as its components' views;
    /// one the load has to rewrite is one owned buffer. Records the native dtype + element count
    /// so `declare_weights` declares the handle to match.
    fn wload(&mut self, names: &[&str]) -> AResult<()> {
        let (bytes, dt, numel) = self.read(names)?;
        // bind_weight returns the EFFECTIVE dtype the buffer holds (the GPU binder may convert
        // float weights to f16), so the graph declares the handle to match what the backend will
        // read.
        let (buf, eff_dt) = (self.cx.bind_weight)(names[0], bytes, dt, numel)?;
        self.wbufs.push(buf);
        self.wspecs.push((eff_dt, numel));
        Ok(())
    }

    /// [`Self::wload`] for the one tensor `blk.{l}.{name}`.
    fn wload_layer(&mut self, l: usize, name: &str) -> AResult<()> {
        self.wload(&[&blk(l, name)])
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

/// The declare walk over one graph: it hands out a handle for each upload, in upload order, with
/// the dtype and element count the upload recorded (the backend dequants on read).
struct Declarer<'a> {
    g: &'a mut Graph,
    cx: &'a DeclareCtx<'a>,
    /// Every handle declared, in order, for binding.
    weights: Vec<TensorId>,
    /// The entry of `wspecs` the next handle takes.
    next: usize,
}

impl Declarer<'_> {
    fn wpush(&mut self) -> TensorId {
        let uploaded = self.cx.wspecs.len();
        assert!(
            self.next < uploaded,
            "declare_weights: the walk takes more than the {uploaded} weights uploaded"
        );
        let (dt, n) = self.cx.wspecs[self.next];
        self.next += 1;
        let id = self.g.weight(TensorDesc::new(vec![n], dt));
        self.weights.push(id);
        id
    }
}

/// The name of layer `l`'s tensor `name`.
fn blk(l: usize, name: &str) -> String {
    format!("blk.{l}.{name}")
}

/// Upload every weight the forward reads, in the order [`declare_weights`] declares them.
pub(super) fn load_weights(cx: &LoadCtx<'_>) -> AResult<Loaded> {
    let mut up = Uploader::new(cx)?;
    for l in 0..cx.c.n_layer {
        upload_layer(&mut up, l)?;
    }
    upload_head(&mut up)?;
    upload_gather_tables(&mut up)?;
    upload_self_cond(&mut up)?;
    upload_per_layer_projection(&mut up)?;
    upload_ones(&mut up)?;
    upload_rope_gain(&mut up)?;
    upload_hadamard(&mut up)?;
    upload_exl3_signs(&mut up)?;
    Ok(Loaded {
        wbufs: up.wbufs,
        wspecs: up.wspecs,
        layer_has_epb: up.layer_has_epb,
    })
}

/// Declare the weight handles of one graph, in the order [`load_weights`] uploaded them.
///
/// # Panics
///
/// When the walk takes more or fewer handles than `cx.wspecs` holds.
pub(super) fn declare_weights(g: &mut Graph, cx: &DeclareCtx<'_>) -> Declared {
    let mut d = Declarer {
        g,
        cx,
        weights: Vec::new(),
        next: 0,
    };
    let lw = (0..cx.c.n_layer)
        .map(|l| declare_layer(&mut d, l))
        .collect();
    let (w_out_norm, w_lm, hc_head) = declare_head(&mut d);
    let (w_embd, w_ple) = declare_gather_tables(&mut d, w_lm);
    let self_cond = declare_self_cond(&mut d);
    let (mp_w, pn_w) = declare_per_layer_projection(&mut d);
    let ones = declare_ones(&mut d);
    let (mla_q_gain, ix_q_gain) = declare_rope_gain(&mut d);
    let hadamard = declare_hadamard(&mut d);
    let exl3_signs = declare_exl3_signs(&mut d);
    let uploaded = cx.wspecs.len();
    assert!(
        d.next == uploaded,
        "declare_weights: declared {} weight handles, {uploaded} uploaded",
        d.next
    );
    Declared {
        weights: d.weights,
        lw,
        w_out_norm,
        w_lm,
        hc_head,
        w_embd,
        w_ple,
        self_cond,
        mp_w,
        pn_w,
        ones,
        mla_q_gain,
        ix_q_gain,
        hadamard,
        exl3_signs,
    }
}

// ── one layer ────────────────────────────────────────────────────────────────────────────────

fn upload_layer(up: &mut Uploader<'_>, l: usize) -> AResult<()> {
    let c = up.cx.c;
    up.wload_layer(l, "attn_norm.weight")?;
    if c.deepseek2 {
        upload_mla(up, l)?;
    } else if c.deepseek4 {
        upload_dsv4(up, l)?;
    } else if c.is_qwen35_delta_layer(l) {
        upload_delta_net(up, l)?;
    } else if c.is_shortconv_layer(l) {
        upload_short_conv(up, l)?;
    } else {
        upload_attn_projections(up, l)?;
    }
    upload_attn_norms_and_output(up, l)?;
    upload_pre_ffn_norms(up, l)?;
    upload_ffn(up, l)?;
    upload_post_ffn(up, l)?;
    upload_per_layer_input(up, l)
}

fn declare_layer(d: &mut Declarer<'_>, l: usize) -> LayerW {
    let c = d.cx.c;
    let attn_norm = d.wpush();
    let (mixer, hc) = if c.deepseek4 {
        let (mixer, hc) = declare_dsv4(d, l);
        (MixerW::Dsv4(mixer), Some(hc))
    } else if c.deepseek2 {
        (MixerW::Mla(declare_mla(d)), None)
    } else if c.is_qwen35_delta_layer(l) {
        (MixerW::DeltaNet(declare_delta_net(d)), None)
    } else if c.is_shortconv_layer(l) {
        (MixerW::ShortConv(declare_short_conv(d)), None)
    } else {
        (MixerW::Attn(declare_attn(d, l)), None)
    };
    let PreFfnNorms {
        attn_sub_norm,
        post_attn,
        ffn_norm,
    } = declare_pre_ffn_norms(d, l);
    let ffn = declare_ffn(d, l);
    let (ffn_sub_norm, post_ffw) = declare_post_ffn(d);
    let [pl_inp_gate, pl_proj, pl_post_norm] = declare_per_layer_input(d);
    LayerW {
        attn_norm,
        mixer,
        hc,
        attn_sub_norm,
        post_attn,
        ffn_norm,
        ffn,
        ffn_sub_norm,
        post_ffw,
        pl_inp_gate,
        pl_proj,
        pl_post_norm,
    }
}

// ── the norms around the FFN, and the FFN ────────────────────────────────────────────────────

/// The norms between the mixer and the FFN.
fn upload_pre_ffn_norms(up: &mut Uploader<'_>, l: usize) -> AResult<()> {
    let c = up.cx.c;
    // bitnet SubLN: the attention-output RMSNorm sits BETWEEN the attention op and `wo` in
    // the graph, but load order is arbitrary as long as `declare_pre_ffn_norms` mirrors it —
    // kept right after `attn_output` (its logical neighbor). `[n_embd]`, resident (small f32
    // norm).
    if c.sub_norm && !c.is_qwen35_delta_layer(l) {
        up.wload_layer(l, "attn_sub_norm.weight")?;
    }
    if c.sandwich_norm {
        up.wload_layer(l, "post_attention_norm.weight")?;
    }
    // qwen35 names its post-mixer/pre-FFN norm `post_attention_norm.weight` on BOTH layer
    // kinds (not `ffn_norm.weight`) — same role (`lw.ffn_norm`), different tensor name.
    let ffn_norm_name = if c.qwen35 {
        "post_attention_norm.weight"
    } else {
        "ffn_norm.weight"
    };
    up.wload_layer(l, ffn_norm_name)
}

fn declare_pre_ffn_norms(d: &mut Declarer<'_>, l: usize) -> PreFfnNorms {
    let c = d.cx.c;
    let attn_sub_norm = (c.sub_norm && !c.is_qwen35_delta_layer(l)).then(|| d.wpush());
    let post_attn = c.sandwich_norm.then(|| d.wpush());
    let ffn_norm = d.wpush();
    PreFfnNorms {
        attn_sub_norm,
        post_attn,
        ffn_norm,
    }
}

/// The dense gate/up (one concatenated `[2*nff, ne]` tensor under `fuse_gu`, see the comment at
/// its definition) and down weights.
fn upload_dense_ffn(up: &mut Uploader<'_>, l: usize) -> AResult<()> {
    if up.cx.fuse_gu {
        up.wload(&[&blk(l, "ffn_gate.weight"), &blk(l, "ffn_up.weight")])?;
    } else {
        up.wload_layer(l, "ffn_gate.weight")?;
        up.wload_layer(l, "ffn_up.weight")?;
    }
    up.wload_layer(l, "ffn_down.weight")
}

fn declare_dense_ffn(d: &mut Declarer<'_>) -> FfnW {
    if d.cx.fuse_gu {
        FfnW::DenseFused {
            wgu: d.wpush(),
            wdown: d.wpush(),
        }
    } else {
        FfnW::Dense {
            wgate: d.wpush(),
            wup: d.wpush(),
            wdown: d.wpush(),
        }
    }
}

/// Dual FFN: dense GeGLU (n_ff=2112) ∥ 128-expert MoE (fused gate_up_exps + a per-expert down
/// scale), summed — see docs/models/diffusion-gemma.md's FFN wiring. Shared by diffusion-gemma
/// and the autoregressive gemma4 MoE (26B-A4B); identical tensors.
fn upload_dual_moe(up: &mut Uploader<'_>, l: usize) -> AResult<()> {
    upload_dense_ffn(up, l)?;
    for name in [
        "post_ffw_norm_1.weight",
        "pre_ffw_norm_2.weight",
        "ffn_gate_inp.weight",
        "ffn_gate_inp.scale",
        "ffn_gate_up_exps.weight",
        "ffn_down_exps.weight",
        "ffn_down_exps.scale",
        "post_ffw_norm_2.weight",
    ] {
        up.wload_layer(l, name)?;
    }
    Ok(())
}

fn declare_dual_moe(d: &mut Declarer<'_>) -> FfnW {
    let fuse_gu = d.cx.fuse_gu;
    let d_gate = d.wpush();
    // fused: `d_up` is the SAME handle as `d_gate` (one concatenated upload, see
    // `upload_dense_ffn`) — never separately read; mirrors `FfnW::Moe`'s
    // `up_exps: gate_up_exps` pattern for the same reason.
    let d_up = if fuse_gu { d_gate } else { d.wpush() };
    FfnW::DiffusionMoe {
        d_gate,
        d_up,
        fused_gu: fuse_gu,
        d_down: d.wpush(),
        d_post_norm: d.wpush(),
        m_pre_norm: d.wpush(),
        router: d.wpush(),
        router_scale: d.wpush(),
        gate_up_exps: d.wpush(),
        down_exps: d.wpush(),
        down_scale: d.wpush(),
        m_post_norm: d.wpush(),
    }
}

/// qwen3moe / qwen35moe / llama4 / deepseek / ernie4_5-moe (MoE layer): router + stacked
/// per-expert gate/up/down banks.
fn upload_moe(up: &mut Uploader<'_>, l: usize) -> AResult<()> {
    let c = up.cx.c;
    up.wload_layer(l, "ffn_gate_inp.weight")?;
    up.wload_layer(l, "ffn_gate_exps.weight")?;
    up.wload_layer(l, "ffn_up_exps.weight")?;
    up.wload_layer(l, "ffn_down_exps.weight")?;
    // Optional per layer where the reference loads it so (`Config::optional_router_bias`:
    // deepseek2, ernie4_5-moe).
    if c.optional_router_bias {
        let ep_name = blk(l, "exp_probs_b.bias");
        if up.cx.g.tensors().iter().any(|t| t.name == ep_name) {
            up.wload(&[&ep_name])?;
            up.layer_has_epb[l] = true;
        }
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
    if c.shexp_ff > 0 {
        // Shared expert (qwen35moe / llama4): a dense SwiGLU FFN alongside the routed
        // bank. qwen35moe gates it by a per-token sigmoid (`ffn_gate_inp_shexp`); llama4
        // has no gate tensor and sums it in plain — see `FfnW::Moe`'s `shexp` field.
        if c.shexp_gated {
            up.wload_layer(l, "ffn_gate_inp_shexp.weight")?;
        }
        up.wload_layer(l, "ffn_gate_shexp.weight")?;
        up.wload_layer(l, "ffn_up_shexp.weight")?;
        up.wload_layer(l, "ffn_down_shexp.weight")?;
    }
    Ok(())
}

fn declare_moe(d: &mut Declarer<'_>, l: usize) -> FfnW {
    let cx = d.cx;
    let c = cx.c;
    FfnW::Moe {
        router: d.wpush(),
        gate_exps: d.wpush(),
        up_exps: d.wpush(),
        down_exps: d.wpush(),
        // ONE slot, two possible tensors: on deepseek4 `upload_moe` uploads
        // `ffn_gate_tid2eid.weight` on a hash-routed layer and `exp_probs_b.bias` on every
        // other, exclusively — so exactly one handle is pushed here, in that slot.
        exp_probs_b: cx.layer_has_epb[l].then(|| d.wpush()),
        tid2eid: c.is_hash_moe_layer(l).then(|| d.wpush()),
        // `gate_inp` (qwen35moe only) precedes the gate/up/down. llama4 has no gate tensor
        // (`gate_inp = None`).
        shexp: (c.shexp_ff > 0).then(|| {
            let gate_inp = c.shexp_gated.then(|| d.wpush());
            MoeSharedW {
                gate_inp,
                wgate: d.wpush(),
                wup: d.wpush(),
                wdown: d.wpush(),
            }
        }),
    }
}

/// The layer's FFN. The dense layers `Config::is_moe_layer` leaves out (a leading dense block, or
/// off the interleave step) take the dense weights.
fn upload_ffn(up: &mut Uploader<'_>, l: usize) -> AResult<()> {
    let c = up.cx.c;
    if c.dual_moe() {
        upload_dual_moe(up, l)
    } else if c.moe.is_some() && c.is_moe_layer(l) {
        upload_moe(up, l)
    } else {
        upload_dense_ffn(up, l)
    }
}

fn declare_ffn(d: &mut Declarer<'_>, l: usize) -> FfnW {
    let c = d.cx.c;
    if c.dual_moe() {
        declare_dual_moe(d)
    } else if c.moe.is_some() && c.is_moe_layer(l) {
        declare_moe(d, l)
    } else {
        declare_dense_ffn(d)
    }
}

/// The norms after the FFN weights.
fn upload_post_ffn(up: &mut Uploader<'_>, l: usize) -> AResult<()> {
    let c = up.cx.c;
    // bitnet SubLN: the FFN-intermediate RMSNorm (`[n_ff]`) applied BEFORE `ffn_down` in the
    // graph; loaded here, after the FFN weights. Only bitnet is dense-gated AND `sub_norm`, so
    // this never fires on a MoE/dual-FFN layer.
    if c.sub_norm {
        up.wload_layer(l, "ffn_sub_norm.weight")?;
    }
    if c.sandwich_norm {
        up.wload_layer(l, "post_ffw_norm.weight")?;
    }
    Ok(())
}

/// `(ffn_sub_norm, post_ffw)`.
fn declare_post_ffn(d: &mut Declarer<'_>) -> (Option<TensorId>, Option<TensorId>) {
    let c = d.cx.c;
    let ffn_sub_norm = c.sub_norm.then(|| d.wpush());
    let post_ffw = c.sandwich_norm.then(|| d.wpush());
    (ffn_sub_norm, post_ffw)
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

// ── after the layers ─────────────────────────────────────────────────────────────────────────

/// Globals: output_norm, lm_head. lm_head = `output.weight`, or (tied) the quantized
/// `token_embd.weight` mapped from the mmap and dequantized per-row by `Op::Linear` — same f32
/// values as the host `token_embd`, but zero-copy. Then DeepSeek V4's hyper-connection HEAD: the
/// model-level triple that collapses the `hc_mult` parallel residual streams back to one vector
/// before `output_norm`. It is model-level, not per-layer (`output_hc_*`, no `blk.` prefix).
fn upload_head(up: &mut Uploader<'_>) -> AResult<()> {
    up.wload(&["output_norm.weight"])?;
    if up.cx.g.tensors().iter().any(|t| t.name == "output.weight") {
        up.wload(&["output.weight"])?;
    } else {
        up.wload(&["token_embd.weight"])?;
    }
    if up.cx.c.deepseek4 {
        up.wload(&["output_hc_fn.weight"])?;
        up.wload(&["output_hc_base.weight"])?;
        up.wload(&["output_hc_scale.weight"])?;
    }
    Ok(())
}

/// `(output_norm, lm_head, hc head)`.
fn declare_head(d: &mut Declarer<'_>) -> (TensorId, TensorId, Option<HcTriple>) {
    let w_out_norm = d.wpush();
    let w_lm = d.wpush();
    // `output_hc_fn` is `{hc_dim, hc}` rather than `{hc_dim, (2+hc)*hc}`: the head has no
    // sublayer to wrap, so its `mixes` IS the `pre` chunk and
    // `Op::HyperConnectMix { gates: None }` reads it at the same `scale[0]`/`base[0..hc]`
    // indices.
    let hc_head = d.cx.c.deepseek4.then(|| declare_hc_triple(d));
    (w_out_norm, w_lm, hc_head)
}

/// The tables the on-device gathers read: the token embedding and gemma4 E2B's per-layer one.
fn upload_gather_tables(up: &mut Uploader<'_>) -> AResult<()> {
    let cx = up.cx;
    // GPU embed gather: untied models upload the quantized token_embd as one extra weight
    // slot (tied models reuse the lm_head slot — same tensor).
    if cx.gpu_embed && cx.untied_lm {
        up.wload(&["token_embd.weight"])?;
    } else if cx.untied_lm {
        // Host-only embedding path (e.g. CPU backend with an untied `output.weight`):
        // `token_embd.weight` is never uploaded, so validate its shape here rather than waiting
        // for the first host gather.
        let t =
            cx.g.tensors()
                .iter()
                .find(|t| t.name == "token_embd.weight")
                .ok_or_else(|| anyhow!("tensor not found: token_embd.weight"))?;
        crate::seam::wshape::check_weight_shape(cx.c, "token_embd.weight", &t.shape)?;
    }
    // gemma4-E2B on-device per-layer gather: the (large, quantized) per-layer token
    // embedding table.
    if cx.gpu_ple {
        up.wload(&["per_layer_token_embd.weight"])?;
    }
    Ok(())
}

/// `(w_embd, w_ple)`. GPU embed gather table: tied-lm_head models read the `w_lm` slot (same
/// tensor); untied models declare the extra upload here.
///
/// Declarations MIRROR THE UPLOADS (generation-gated `gpu_embed`/`gpu_ple`, NOT the per-build
/// `use_ids`): the handles consume `wspecs` sequentially, so a use_ids=false build (MTP verify,
/// DG denoise) must still declare every uploaded slot or every later weight handle binds one
/// buffer off.
fn declare_gather_tables(
    d: &mut Declarer<'_>,
    w_lm: TensorId,
) -> (Option<TensorId>, Option<TensorId>) {
    let cx = d.cx;
    let w_embd = if cx.gpu_embed && cx.untied_lm {
        Some(d.wpush())
    } else if cx.gpu_embed {
        Some(w_lm) // tied: the lm_head slot IS the token_embd table
    } else {
        None
    };
    let w_ple = cx.gpu_ple.then(|| d.wpush());
    (w_embd, w_ple)
}

/// diffusion-gemma: top-level self-conditioning gated MLP. LOADED (occupies a weight-buffer
/// slot like any other tensor) but not read by the causal prefill, which runs with
/// self-conditioning off (see docs/models/diffusion-gemma.md); the canvas denoise graph is its
/// reader.
fn upload_self_cond(up: &mut Uploader<'_>) -> AResult<()> {
    if up.cx.c.diffusion_gemma {
        up.wload(&["self_cond_pre_norm.weight"])?;
        up.wload(&["self_cond_gate.weight"])?;
        up.wload(&["self_cond_up.weight"])?;
        up.wload(&["self_cond_down.weight"])?;
    }
    Ok(())
}

/// The MLP's handles and the SC soft-embedding weight. The MLP's handles are declared whenever
/// the model has them and read only when `gpu_sc == Some(true)` (every other build, including the
/// CPU denoise path, which computes SC on the host — see `diffusion_self_cond` — leaves them
/// unread). The soft-embedding weight is declared only when `gpu_sc == Some(true)`.
fn declare_self_cond(d: &mut Declarer<'_>) -> SelfCond {
    let c = d.cx.c;
    let mut mlp = || c.diffusion_gemma.then(|| d.wpush());
    let pre_norm = mlp();
    let gate = mlp();
    let up = mlp();
    let down = mlp();
    // The SC soft-embedding weight — `token_embd` dequantized + TRANSPOSED to f16
    // `[n_embd, n_vocab]` (row e holds embedding dim e across every vocab token; the
    // reference's `sc_embT` / `dg_ensure_sc_embT`). NOT a GGUF tensor (`wpush` doesn't cover
    // it) — built once on the host from the already-dequantized `token_embd` and bound
    // separately by the denoise call site (see `SeamKv::sc_embt`).
    let embt = (d.cx.gpu_sc == Some(true)).then(|| {
        d.g.weight(TensorDesc::new(vec![c.vocab * c.n_embd], DType::F16))
    });
    SelfCond {
        pre_norm,
        gate,
        up,
        down,
        embt,
    }
}

/// gemma4 E2B: the per-layer input-embedding projection weights, native-uploaded like any other
/// weight (model_proj stays bf16 — the seam's native bf16 GEMV/GEMM reads it directly; proj_norm
/// is f32). The GPU graph prologue (in `emit_prologue`) runs the GEMV + RMSNorm that used to be a
/// host loop.
fn upload_per_layer_projection(up: &mut Uploader<'_>) -> AResult<()> {
    let c = up.cx.c;
    let npl = c.n_embd_per_layer;
    if npl > 0 {
        up.wload(&["per_layer_model_proj.weight"])?;
        up.wload(&["per_layer_proj_norm.weight"])?;
        // Sanity-check the two uploads landed with the shapes the GPU prologue assumes
        // (model_proj is `[n_layer*npl, n_embd]`, proj_norm is `[npl]`).
        debug_assert_eq!(up.wspecs[up.wspecs.len() - 2].1, c.n_layer * npl * c.n_embd);
        debug_assert_eq!(up.wspecs[up.wspecs.len() - 1].1, npl);
    }
    Ok(())
}

/// `(model_proj, proj_norm)`.
fn declare_per_layer_projection(d: &mut Declarer<'_>) -> (Option<TensorId>, Option<TensorId>) {
    if d.cx.c.n_embd_per_layer > 0 {
        (Some(d.wpush()), Some(d.wpush()))
    } else {
        (None, None)
    }
}

/// The weightless norms' unit weights: `Op::RmsNorm` and `QkNorm` require a weight, so a vector
/// of 1.0 stands for none (`x * s * 1.0 == x * s` in IEEE).
fn upload_ones(up: &mut Uploader<'_>) -> AResult<()> {
    let c = up.cx.c;
    // gemma4 weightless per-head V-norm = `QkNorm` with a unit weight (out = x/rms). One
    // ones-vector of the max head dim serves every layer (a narrower layer reads its leading
    // prefix).
    if c.gemma4 {
        up.vector(&vec![1.0f32; c.max_head_dim()])?;
    }
    // dual-FFN MoE (diffusion-gemma / gemma4 26B-A4B): weightless FULL-WIDTH (ne-wide) RMSNorm
    // for the MoE router's own input (`rmsnorm_noscale(attn_out)`, see the graph-build wiring) —
    // a SEPARATE ones-vector from the V-norm's above (that one's per-HEAD width; this is the
    // whole residual width).
    if c.dual_moe() {
        up.vector(&vec![1.0f32; c.n_embd])?;
    }
    // llama4 `Llama4TextL2Norm`: a WEIGHTLESS per-head RMS/L2-norm on Q and K after rope (rope
    // layers only). One `head_dim`-wide ones-vector serves every rope layer.
    if c.kq_l2norm {
        up.vector(&vec![1.0f32; c.head_dim])?;
    }
    // DeepSeek V4: a weightless RMSNorm over the FLATTENED `hc_mult * n_embd` widened residual
    // row is what feeds every hyper-connection mixing matmul (llama.cpp calls bare
    // `ggml_rms_norm` there). One `hc_mult*n_embd`-wide vector serves all of them.
    if c.deepseek4 {
        up.vector(&vec![1.0f32; c.hc_mult * c.n_embd])?;
    }
    Ok(())
}

fn declare_ones(d: &mut Declarer<'_>) -> Ones {
    let c = d.cx.c;
    let v = c.gemma4.then(|| d.wpush());
    let router = c.dual_moe().then(|| d.wpush());
    let qk = c.kq_l2norm.then(|| d.wpush());
    let hc = c.deepseek4.then(|| d.wpush());
    Ones { v, router, qk, hc }
}

/// DeepSeek MLA whose YaRN magnitude is not 1: the query rotary gain rows (see
/// [`mla_q_rope_gain_rows`]).
fn upload_rope_gain(up: &mut Uploader<'_>) -> AResult<()> {
    let c = up.cx.c;
    if let Some(gain) = mla_q_rope_gain(c) {
        for row in mla_q_rope_gain_rows(c, gain) {
            up.vector(&row)?;
        }
    }
    Ok(())
}

/// `(mla_q_gain, ix_q_gain)`, in [`mla_q_rope_gain_rows`]' order: the MLA head's, then
/// deepseek32's indexer head's.
fn declare_rope_gain(d: &mut Declarer<'_>) -> (Option<TensorId>, Option<TensorId>) {
    let c = d.cx.c;
    if mla_q_rope_gain(c).is_none() {
        return (None, None);
    }
    let mla = d.wpush();
    (Some(mla), c.deepseek32.then(|| d.wpush()))
}

/// Prism `prism.hadamard`: one scaled sign vector per transformed input width
/// (`crate::hadamard`).
fn upload_hadamard(up: &mut Uploader<'_>) -> AResult<()> {
    if let Some(h) = &up.cx.c.hadamard {
        for v in h.widths().iter().map(|&w| h.scaled_signs(w)) {
            up.vector(&v)?;
        }
    }
    Ok(())
}

/// The sign vectors, in upload order, and the scratch activation a forward transform writes (as
/// wide as its widest input).
fn declare_hadamard(d: &mut Declarer<'_>) -> Option<crate::hadamard::HadamardOps> {
    let cx = d.cx;
    cx.c.hadamard.as_ref().map(|h| {
        let signs = h.widths().iter().map(|&w| (w, d.wpush())).collect();
        let widest = h.widths().last().copied().unwrap_or(0);
        crate::hadamard::HadamardOps {
            block: h.block,
            signs,
            latent_embd: h.latent_embd,
            head: h.head,
            out: d
                .g
                .internal(TensorDesc::new(vec![cx.batch * widest], DType::F32)),
        }
    })
}

/// The native EXL3 linears' rotation signs: `suh`, then `svh / 128`, per linear in upload
/// order (`crate::seam::exl3::rotation_signs`).
fn upload_exl3_signs(up: &mut Uploader<'_>) -> AResult<()> {
    for name in std::mem::take(&mut up.native_names) {
        let (suh, svh) = crate::seam::exl3::rotation_signs(&name, up.cx.g)?;
        for v in [suh, svh] {
            up.vector(&v)?;
        }
    }
    Ok(())
}

/// Native EXL3 (`exl3::Rotations`): the two sign vectors of every trellis weight, declared after
/// all else in upload order.
fn declare_exl3_signs(d: &mut Declarer<'_>) -> HashMap<TensorId, (TensorId, TensorId)> {
    let declared = d.weights.clone();
    let wspecs = d.cx.wspecs;
    crate::seam::exl3::pair_signs(&declared, wspecs, || d.wpush())
}

/// The gain a DeepSeek MLA model's query rotary columns take for its YaRN magnitude `m`
/// ([`Config::mla_rope_magnitude`]): `m²`, which stands for the `m` ggml's rope puts on the query's
/// and the key's rotary halves both. `None` when `m` is 1, where nothing is emitted and the graph is
/// the one it always was.
fn mla_q_rope_gain(c: &Config) -> Option<f32> {
    let m = c.mla_rope_magnitude();
    (m != 1.0).then_some(m * m)
}

/// The `Op::MulVec` rows that apply [`mla_q_rope_gain`]: 1 on a head's NOPE columns and `gain` on
/// its rotary ones. First the MLA query head (`[nope | rope]`), then, on deepseek32, the lightning
/// indexer's (`[rope | nope]`), whose query and key the reference ropes with the same magnitude.
/// Uploaded in this order after the other synthetic weights, and declared in it by
/// `declare_weights`.
fn mla_q_rope_gain_rows(c: &Config, gain: f32) -> Vec<Vec<f32>> {
    let row = |lead: usize, lead_gain: f32, tail: usize, tail_gain: f32| {
        let mut v = vec![lead_gain; lead];
        v.resize(lead + tail, tail_gain);
        v
    };
    let mut rows = vec![row(c.head_k_mla, 1.0, c.qk_rope_dim, gain)];
    if c.deepseek32 {
        // A head no wider than the rope is refused by the indexer emit, by name.
        rows.push(row(
            c.qk_rope_dim,
            gain,
            c.indexer_head_size.saturating_sub(c.qk_rope_dim),
            1.0,
        ));
    }
    rows
}
