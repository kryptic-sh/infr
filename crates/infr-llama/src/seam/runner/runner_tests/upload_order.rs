//! The pre-load price's upload units against the allocations `load_weights` really makes: the
//! price replays the arena's placement, which depends on their order.

use std::sync::Mutex;

use super::harness::{open_synthetic, qwen35_gguf};
use super::{Config, EngineConfig, Gguf};
use crate::seam::stream_fit::named_upload_units_with_gather;
use infr_core::backend::{
    Backend, Bindings, Buffer, BufferUsage, Capabilities, DeviceMemory, Plan,
};
use infr_core::{DType, Exl3Weights, WeightSource};
use infr_testkit::gguf::SyntheticModel;

/// One weight allocation: the tensor the loader bound it for (`None` for a vector it made
/// itself) and its bytes.
type Allocation = (Option<String>, u64);

/// The CPU backend, opted into combined weights so the fused uploads happen, recording what the
/// load allocates.
struct Recorder {
    cpu: infr_cpu::CpuBackend,
    binding: Mutex<Option<String>>,
    allocated: Mutex<Vec<Allocation>>,
}

impl Backend for Recorder {
    fn name(&self) -> &str {
        "upload-order"
    }
    fn eb_sample_stats(&self) -> bool {
        self.cpu.eb_sample_stats()
    }
    fn capabilities(&self) -> Capabilities {
        let mut caps = self.cpu.capabilities();
        caps.combined_gu = true;
        caps
    }
    fn memory(&self) -> Option<&dyn DeviceMemory> {
        None
    }
    fn alloc(&self, bytes: usize, usage: BufferUsage) -> infr_core::Result<Box<dyn Buffer>> {
        if matches!(usage, BufferUsage::Weights) {
            let name = self.binding.lock().expect("binding").take();
            self.allocated
                .lock()
                .expect("allocated")
                .push((name, bytes as u64));
        }
        self.cpu.alloc(bytes, usage)
    }
    fn upload(&self, dst: &dyn Buffer, src: &[u8]) -> infr_core::Result<()> {
        self.cpu.upload(dst, src)
    }
    fn download(&self, src: &dyn Buffer, dst: &mut [u8]) -> infr_core::Result<()> {
        self.cpu.download(src, dst)
    }
    fn compile(&self, graph: &infr_core::graph::Graph) -> infr_core::Result<Box<dyn Plan>> {
        self.cpu.compile(graph)
    }
    fn execute(&self, plan: &dyn Plan, bindings: &Bindings) -> infr_core::Result<()> {
        self.cpu.execute(plan, bindings)
    }
    fn sync(&self) -> infr_core::Result<()> {
        self.cpu.sync()
    }
}

/// The weight allocations `load_weights` makes for `g`, in order, as the Vulkan binder sizes
/// them, and the gather decisions it took.
fn load_allocations(g: &Gguf, c: &Config) -> (Vec<Allocation>, bool, bool) {
    let be = Recorder {
        cpu: infr_cpu::CpuBackend::new(),
        binding: Mutex::new(None),
        allocated: Mutex::new(Vec::new()),
    };
    let ec = EngineConfig::default();
    let s = super::super::session_init::session_stable(&be, g, c, &ec).expect("session_stable");
    let gpu_embed = super::super::gpu_embed_active(c, &ec, g, true);
    let gpu_ple = super::super::gpu_ple_active(c, &ec, g, true);
    let bind = |name: &str,
                bytes: crate::seam::WBytes,
                dt: DType,
                _numel: usize|
     -> anyhow::Result<(Box<dyn Buffer>, DType)> {
        let raw = bytes.materialize();
        *be.binding.lock().expect("binding") = Some(name.to_string());
        let buf = be.alloc(raw.len().next_multiple_of(4), BufferUsage::Weights)?;
        Ok((buf, dt))
    };
    let cx = super::super::weight_order::LoadCtx {
        be: &be,
        bind_weight: &bind,
        g,
        c,
        has_wv: &s.has_wv,
        has_wk: &s.has_wk,
        has_q_norm: &s.has_q_norm,
        has_k_norm: &s.has_k_norm,
        has_q_norm_b: &s.has_q_norm_b,
        has_k_norm_b: &s.has_k_norm_b,
        has_layer0_attn_norm: s.has_layer0_attn_norm,
        has_attn_norm_2: &s.has_attn_norm_2,
        has_attn_post_norm: &s.has_attn_post_norm,
        has_ffn_post_norm: &s.has_ffn_post_norm,
        has_tok_embd: s.has_tok_embd,
        has_lm_head: s.has_lm_head,
        has_tok_norm: s.has_tok_norm,
        has_ffn_gate: &s.has_ffn_gate,
        has_fused_ffn_up: &s.has_fused_ffn_up,
        has_sinks: &s.has_sinks,
        has_disk_wqkv: &s.has_disk_wqkv,
        has_attn_gate: &s.has_attn_gate,
        has_ssm_conv_bias: &s.has_ssm_conv_bias,
        has_ssm_norm: &s.has_ssm_norm,
        has_attn_out_bias: &s.has_attn_out_bias,
        has_ffn_gate_bias: &s.has_ffn_gate_bias,
        has_ffn_up_bias: &s.has_ffn_up_bias,
        has_ffn_down_bias: &s.has_ffn_down_bias,
        has_latent_moe: &s.has_latent_moe,
        has_routed_norm: &s.has_routed_norm,
        has_ungated_exps: &s.has_ungated_exps,
        has_type_embd: s.has_type_embd,
        fuse_qkv: s.fuse_qkv,
        fuse_gu: s.fuse_gu,
        shexp_wgu: s.shexp_wgu,
        gpu_embed,
        untied_lm: g.tensors().iter().any(|t| t.name == "output.weight"),
        gpu_ple,
    };
    super::super::weight_order::load_weights(&cx).expect("load_weights");
    (
        be.allocated.into_inner().expect("allocated"),
        gpu_embed,
        gpu_ple,
    )
}

/// Where the price and the load differ in what they hold, not in order. Every entry must occur.
#[derive(Default)]
struct Differs {
    /// Units priced that the load does not allocate: `(tensor, why)`.
    priced_only: &'static [(&'static str, &'static str)],
    /// Vectors the loader makes itself, which the price has no unit for, and where it allocates
    /// them: one run, after the priced unit named here, as `(bytes, why)` each.
    loaded_only: Option<(&'static str, &'static [(u64, &'static str)])>,
    /// Tensors priced in their place whose upload is a vector the loader makes from them, so it
    /// carries no name: `(tensor, why)`.
    as_vectors: &'static [(&'static str, &'static str)],
}

fn assert_priced_as_loaded(what: &str, model: &SyntheticModel, differs: &Differs) {
    let (g, c) = open_synthetic(what, model);
    let ec = EngineConfig::default();
    let (loaded, gpu_embed, gpu_ple) = load_allocations(&g, &c);
    let mut priced: Vec<Allocation> = named_upload_units_with_gather(
        g.tensors(),
        false,
        &c,
        &ec,
        true,
        Exl3Weights::Refused,
        gpu_embed,
        gpu_ple,
        |_, _, _, _| false,
        |_| true,
    )
    .into_iter()
    .map(|(name, bytes)| (Some(name.to_string()), bytes))
    .collect();
    for &(name, why) in differs.as_vectors {
        let unit = priced.iter_mut().find(|(n, _)| n.as_deref() == Some(name));
        unit.unwrap_or_else(|| panic!("{what}: {name} is no longer priced ({why})"))
            .0 = None;
    }
    for &(name, why) in differs.priced_only {
        let at = priced.iter().position(|(n, _)| n.as_deref() == Some(name));
        let at = at.unwrap_or_else(|| panic!("{what}: {name} is no longer priced ({why})"));
        priced.remove(at);
    }
    if let Some((after, vectors)) = differs.loaded_only {
        let at = priced.iter().position(|(n, _)| n.as_deref() == Some(after));
        let at = at.unwrap_or_else(|| panic!("{what}: {after} is no longer priced")) + 1;
        priced.splice(at..at, vectors.iter().map(|&(bytes, _)| (None, bytes)));
    }
    assert_eq!(priced, loaded, "{what}: priced (left) and loaded (right)");
}

/// What the price and the load of a two-layer dual-FFN MoE fixture (gemma4, diffusion-gemma)
/// hold differently: the scalars and tables kept off the device, and the loader's own vectors.
const fn dual_moe_differs(last: &'static str, vectors: &'static [(u64, &'static str)]) -> Differs {
    Differs {
        priced_only: &[
            (
                "blk.0.layer_output_scale.weight",
                "a scalar read into the config",
            ),
            (
                "blk.1.layer_output_scale.weight",
                "a scalar read into the config",
            ),
            ("rope_freqs.weight", "read on the host"),
        ],
        loaded_only: Some((last, vectors)),
        as_vectors: &[
            (
                "blk.0.ffn_gate_inp.scale",
                "uploaded pre-scaled by the router's width",
            ),
            (
                "blk.1.ffn_gate_inp.scale",
                "uploaded pre-scaled by the router's width",
            ),
        ],
    }
}

const V_NORM: &str = "the unit weight of the V norm";
const ROUTER_NORM: &str = "the unit weight of the router's input norm";

#[test]
fn the_price_lists_a_recurrent_and_a_hybrid_model_as_they_load() {
    assert_priced_as_loaded("recurrent", &qwen35_gguf(false), &Differs::default());
    assert_priced_as_loaded("hybrid", &qwen35_gguf(true), &Differs::default());
}

#[test]
fn the_price_lists_a_merged_and_a_moe_hybrid_as_they_load() {
    let merged = super::merged::merged_model("qwen35", DType::Q8_0);
    assert_priced_as_loaded("merged hybrid", &merged, &Differs::default());
    let moe = super::merged::split_model("qwen35moe", DType::F32);
    assert_priced_as_loaded("moe hybrid", &moe, &Differs::default());
}

#[test]
fn the_price_lists_dense_models_as_they_load() {
    let llama = super::weight_scales::dense_llama_model(DType::Q8_0);
    assert_priced_as_loaded("llama", &llama, &Differs::default());
    let qwen3 = super::rope::qwen3_gguf(None, 1.0);
    assert_priced_as_loaded("qwen3", &qwen3, &Differs::default());
    let embed = super::embed::qwen3_embed_model(None, false);
    assert_priced_as_loaded("qwen3 embedding", &embed, &Differs::default());
}

#[test]
fn the_price_lists_moe_models_as_they_load() {
    let qwen3moe = super::weight_scales::qwen3moe_model(DType::Q8_0);
    assert_priced_as_loaded("qwen3moe", &qwen3moe, &Differs::default());
    let gemma4 = super::weight_scales::gemma4_moe_ep_model();
    let differs = dual_moe_differs("token_embd.weight", &[(128, V_NORM), (128, ROUTER_NORM)]);
    assert_priced_as_loaded("gemma4 moe", &gemma4, &differs);
    let diffusion = super::denoise::diffusion_gguf();
    let vectors = &[(128, V_NORM), (256, ROUTER_NORM)];
    let differs = dual_moe_differs("self_cond_down.weight", vectors);
    assert_priced_as_loaded("diffusion-gemma", &diffusion, &differs);
}

#[test]
fn the_price_lists_latent_attention_models_as_they_load() {
    let lite = super::weights::mla_lite_gguf(DType::Q8_0, DType::Q8_0);
    assert_priced_as_loaded("deepseek2 lite", &lite, &Differs::default());
    let v4 = super::bench_depth::v4_gguf();
    let differs = Differs {
        loaded_only: Some((
            "output_hc_scale.weight",
            &[(512, "the unit weight of the hyper-connection norms")],
        )),
        ..Default::default()
    };
    assert_priced_as_loaded("deepseek4", &v4, &differs);
}
