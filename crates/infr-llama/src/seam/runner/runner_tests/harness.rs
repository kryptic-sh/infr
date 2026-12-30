//! The shared fixtures: the synthetic models, their loaders and the run helpers more than one
//! module uses.
use super::{Config, EngineConfig, Gguf, SeamKv};
use crate::seam::TokenEmbd;
#[cfg(not(target_os = "macos"))]
use infr_core::backend::Backend as _;
use infr_testkit::gguf::{Fill, Meta, SyntheticModel, TempGguf, TensorSpec};

// ── what a slot reuses across turns ───────────────────────────────────────────────────────
//
// Tiny synthetic GGUFs with deterministic values, written to a temp file and run through the
// real loader and runner: a qwen35 whose layer 0 is DeltaNet (plus, for the Vulkan chain test,
// a full-attention layer 1), and a one-layer sliding-window gemma3 for the SWA ring.

pub(super) const Q35_NE: usize = 32;

pub(super) const Q35_VOCAB: usize = 16;

const Q35_NFF: usize = 32;

const Q35_D_CONV: usize = 4;

const Q35_D_STATE: usize = 16;

pub(super) const Q35_N_GROUP: usize = 2;

pub(super) const Q35_DT_RANK: usize = 2;

pub(super) const Q35_D_INNER: usize = 16;

/// `n` values in `[base - 0.5, base + 0.5)` from a 64-bit LCG seeded by `seed`.
pub(super) fn q35_values(n: usize, seed: u64, base: f32) -> Vec<f32> {
    let mut rng = rngr::Lcg64::new(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
    (0..n)
        .map(|_| base + ((rng.next_u64() >> 40) as f32 / (1u64 << 24) as f32) - 0.5)
        .collect()
}

/// A synthetic model: `u32_keys` under `general.architecture = arch`, and every tensor f32
/// (f16 when named in `f16`) with deterministic values around its centre. Shapes are ggml
/// order (innermost first).
fn synthetic_gguf(
    arch: &str,
    u32_keys: &[(String, usize)],
    tensors: &[(String, Vec<usize>, f32)],
    f16: &[&str],
) -> SyntheticModel {
    let mut meta = vec![("general.architecture".to_string(), Meta::Str(arch.into()))];
    meta.extend(
        u32_keys
            .iter()
            .map(|(k, v)| (k.clone(), Meta::U32(*v as u32))),
    );
    let tensors = tensors
        .iter()
        .enumerate()
        .map(|(i, (name, shape, base))| {
            let v = q35_values(shape.iter().product(), i as u64 + 1, *base);
            let fill = if f16.contains(&name.as_str()) {
                Fill::ExactF16(v)
            } else {
                Fill::Exact(v)
            };
            TensorSpec::new(name.clone(), shape.clone(), fill)
        })
        .collect();
    SyntheticModel { meta, tensors }
}

/// Write `model` to a temp GGUF, open it and parse its config.
pub(super) fn open_synthetic(tag: &str, model: &SyntheticModel) -> (Gguf, Config) {
    let tmp = TempGguf::write(tag, model);
    let g = Gguf::open(tmp.path()).expect("open synthetic GGUF");
    let cfg = Config::from_gguf(&g).expect("synthetic config");
    (g, cfg)
}

/// Give `model` a byte-level tokenizer of `vocab` tokens, so `SeamModel::load_with` takes it.
pub(super) fn with_tokenizer(model: &mut SyntheticModel, vocab: usize) {
    model.meta.extend([
        ("tokenizer.ggml.model".to_string(), Meta::Str("gpt2".into())),
        (
            "tokenizer.ggml.tokens".to_string(),
            Meta::StrArr((0..vocab).map(|i| format!("t{i}")).collect()),
        ),
        (
            "tokenizer.ggml.merges".to_string(),
            Meta::StrArr(Vec::new()),
        ),
    ]);
}

/// The synthetic qwen35 model: DeltaNet layers only, or with `attn` a second, full-attention
/// layer and an f16 embedding — what Vulkan's record-once (chained) decode needs: an attention
/// op, and an embedding its on-device gather reads.
pub(super) fn qwen35_gguf(attn: bool) -> SyntheticModel {
    qwen35_gguf_heads(attn, Q35_DT_RANK)
}

/// [`qwen35_gguf`] with `dt_rank` DeltaNet value heads (over [`Q35_N_GROUP`] key heads).
pub(super) fn qwen35_gguf_heads(attn: bool, dt_rank: usize) -> SyntheticModel {
    let cc = Q35_D_INNER + 2 * Q35_N_GROUP * Q35_D_STATE;
    let head_v = Q35_D_INNER / dt_rank;
    // `attn` adds layer 1 at `full_attention_interval = 2`: two heads of NE / 2, the query
    // projection carrying the output gate beside the query.
    let hd = Q35_NE / 2;
    let t = |name: &str, shape: Vec<usize>, base: f32| (name.to_string(), shape, base);
    // (name, shape, centre value): norms sit near 1, `ssm_a` is negative (a decay).
    let mut tensors = vec![
        t("token_embd.weight", vec![Q35_NE, Q35_VOCAB], 0.0),
        t("output_norm.weight", vec![Q35_NE], 1.0),
        t("output.weight", vec![Q35_NE, Q35_VOCAB], 0.0),
        t("blk.0.attn_norm.weight", vec![Q35_NE], 1.0),
        t("blk.0.attn_qkv.weight", vec![Q35_NE, cc], 0.0),
        t("blk.0.attn_gate.weight", vec![Q35_NE, Q35_D_INNER], 0.0),
        t("blk.0.ssm_conv1d.weight", vec![Q35_D_CONV, cc], 0.0),
        t("blk.0.ssm_alpha.weight", vec![Q35_NE, dt_rank], 0.0),
        t("blk.0.ssm_beta.weight", vec![Q35_NE, dt_rank], 0.0),
        t("blk.0.ssm_a", vec![dt_rank], -1.0),
        t("blk.0.ssm_dt.bias", vec![dt_rank], 0.0),
        t("blk.0.ssm_norm.weight", vec![head_v], 1.0),
        t("blk.0.ssm_out.weight", vec![Q35_D_INNER, Q35_NE], 0.0),
    ];
    let ffn = |tensors: &mut Vec<(String, Vec<usize>, f32)>, l: usize| {
        for (name, shape, base) in [
            ("post_attention_norm", vec![Q35_NE], 1.0),
            ("ffn_gate", vec![Q35_NE, Q35_NFF], 0.0),
            ("ffn_up", vec![Q35_NE, Q35_NFF], 0.0),
            ("ffn_down", vec![Q35_NFF, Q35_NE], 0.0),
        ] {
            tensors.push((format!("blk.{l}.{name}.weight"), shape, base));
        }
    };
    ffn(&mut tensors, 0);
    if attn {
        for (name, shape, base) in [
            ("attn_norm", vec![Q35_NE], 1.0),
            ("attn_q", vec![Q35_NE, 2 * 2 * hd], 0.0),
            ("attn_k", vec![Q35_NE, 2 * hd], 0.0),
            ("attn_v", vec![Q35_NE, 2 * hd], 0.0),
            ("attn_q_norm", vec![hd], 1.0),
            ("attn_k_norm", vec![hd], 1.0),
            ("attn_output", vec![2 * hd, Q35_NE], 0.0),
        ] {
            tensors.push((format!("blk.1.{name}.weight"), shape, base));
        }
        ffn(&mut tensors, 1);
    }
    let k = |key: &str, v: usize| (format!("qwen35.{key}"), v);
    let mut u32_keys = vec![
        k("block_count", if attn { 2 } else { 1 }),
        k("context_length", 64),
        k("embedding_length", Q35_NE),
        k("feed_forward_length", Q35_NFF),
        k("attention.head_count", 2),
        k("attention.head_count_kv", 2),
        k("ssm.conv_kernel", Q35_D_CONV),
        k("ssm.state_size", Q35_D_STATE),
        k("ssm.inner_size", Q35_D_INNER),
        k("ssm.group_count", Q35_N_GROUP),
        k("ssm.time_step_rank", dt_rank),
        ("tokenizer.ggml.eos_token_id".to_string(), Q35_VOCAB - 1),
    ];
    if attn {
        u32_keys.push(k("full_attention_interval", 2));
    }
    let f16: &[&str] = if attn { &["token_embd.weight"] } else { &[] };
    let mut model = synthetic_gguf("qwen35", &u32_keys, &tensors, f16);
    model.meta.push((
        "qwen35.rope.dimension_sections".to_string(),
        Meta::U32Arr(crate::config::qwen35_text_sections(hd / 2).to_vec()),
    ));
    model
}

/// The synthetic LFM3 model: a short-convolution layer, then a sliding-window attention layer
/// (LFM3 refuses a file without one), with a four-token window and a four-tap kernel.
pub(super) fn lfm3_gguf() -> SyntheticModel {
    const NE: usize = 32;
    const HD: usize = 8;
    let k = |key: &str| format!("lfm3.{key}");
    let u = |key: &str, v: u32| (k(key), Meta::U32(v));
    let meta = vec![
        (
            "general.architecture".to_string(),
            Meta::Str("lfm3".to_string()),
        ),
        u("block_count", 2),
        u("context_length", LFM3_RING_CTX as u32),
        u("embedding_length", NE as u32),
        u("feed_forward_length", 48),
        u("attention.head_count", 4),
        (k("attention.head_count_kv"), Meta::U32Arr(vec![0, 2])),
        u("attention.key_length", HD as u32),
        u("attention.value_length", HD as u32),
        (k("rope.freq_base_swa"), Meta::F32(1.0e4)),
        (k("attention.layer_norm_rms_epsilon"), Meta::F32(1.0e-5)),
        u("attention.sliding_window", 4),
        (
            k("attention.sliding_window_pattern"),
            Meta::BoolArr(vec![false, true]),
        ),
        u("shortconv.l_cache", 4),
        (
            "tokenizer.ggml.eos_token_id".to_string(),
            Meta::U32(Q35_VOCAB as u32 - 1),
        ),
    ];
    let t = |name: &str, shape: Vec<usize>, fill: Fill| TensorSpec::new(name, shape, fill);
    let mut tensors = vec![
        t("token_embd.weight", vec![NE, Q35_VOCAB], Fill::Rand(0.5)),
        t("output_norm.weight", vec![NE], Fill::Gain),
        t("blk.0.shortconv.conv.weight", vec![4, NE], Fill::Rand(0.5)),
        t(
            "blk.0.shortconv.in_proj.weight",
            vec![NE, 3 * NE],
            Fill::Rand(0.4),
        ),
        t(
            "blk.0.shortconv.out_proj.weight",
            vec![NE, NE],
            Fill::Rand(0.3),
        ),
        t("blk.1.attn_q.weight", vec![NE, 4 * HD], Fill::Rand(0.3)),
        t("blk.1.attn_k.weight", vec![NE, 2 * HD], Fill::Rand(0.3)),
        t("blk.1.attn_v.weight", vec![NE, 2 * HD], Fill::Rand(0.3)),
        t("blk.1.attn_q_norm.weight", vec![HD], Fill::Gain),
        t("blk.1.attn_k_norm.weight", vec![HD], Fill::Gain),
        t(
            "blk.1.attn_output.weight",
            vec![4 * HD, NE],
            Fill::Rand(0.3),
        ),
        t("blk.1.attn_gate.weight", vec![NE, 4], Fill::Rand(1.0)),
    ];
    for l in 0..2 {
        let w = |name: &str| format!("blk.{l}.{name}.weight");
        tensors.push(t(&w("attn_norm"), vec![NE], Fill::Gain));
        tensors.push(t(&w("ffn_norm"), vec![NE], Fill::Gain));
        tensors.push(t(&w("ffn_gate"), vec![NE, 48], Fill::Rand(0.3)));
        tensors.push(t(&w("ffn_up"), vec![NE, 48], Fill::Rand(0.3)));
        tensors.push(t(&w("ffn_down"), vec![48, NE], Fill::Rand(0.3)));
    }
    SyntheticModel { meta, tensors }
}

/// One Vulkan generation on the synthetic qwen35 (with its attention layer) through `be`,
/// returning the generated ids and the stats: `req`, when given without a decode feed, is
/// aborted on the first kept token, so a chained decode stops there; one with a feed runs its
/// whole decode.
pub(super) type Q35Run<'a> = dyn Fn(
        &dyn infr_core::backend::Backend,
        &[u32],
        usize,
        &mut Option<SeamKv>,
        Option<&crate::sampling::RequestCtx>,
        Option<&mut Vec<f32>>,
    ) -> (Vec<u32>, crate::GenStats)
    + 'a;

/// [`with_chain_vulkan`] on a device the caller opened, whatever its decode chain.
#[cfg(not(target_os = "macos"))]
pub(super) fn with_vulkan_run(
    vk: &infr_vulkan::VulkanBackend,
    tag: &str,
    model: &SyntheticModel,
    ec: EngineConfig,
    ctx: usize,
    check: impl FnOnce(&Config),
    body: impl FnOnce(&infr_vulkan::VulkanBackend, &Q35Run<'_>),
) {
    let name = infr_core::backend::Backend::capabilities(vk).name;
    eprintln!("vulkan device: {name}");
    let (g, cfg) = open_synthetic(tag, model);
    check(&cfg);
    let embd = std::sync::OnceLock::new();
    let _scope = crate::seam::enter_backend_scope(vk);
    let bind =
        crate::seam::vulkan_moe_binder(vk, &g, &cfg, &ec, true, ctx).expect("vulkan weight binder");
    let run = |be: &dyn infr_core::backend::Backend,
               prompt: &[u32],
               max_new: usize,
               state: &mut Option<SeamKv>,
               req: Option<&crate::sampling::RequestCtx>,
               logits: Option<&mut Vec<f32>>| {
        super::generate_dense_backend(
            be,
            &*bind,
            &g,
            &cfg,
            &ec,
            TokenEmbd::new(&embd, &g, &cfg),
            None,
            prompt,
            max_new,
            |_| {
                if let Some(r) = req.filter(|r| r.decode_feed().is_none()) {
                    r.abort();
                }
            },
            state,
            ctx,
            super::ForwardJob {
                logits_out: logits,
                req,
                ..Default::default()
            },
        )
        .expect("synthetic generation on Vulkan")
    };
    body(vk, &run);
}

pub(super) const Q35_FIRST: [u32; 8] = [3, 1, 4, 1, 5, 9, 2, 6];

/// What a test wrapper around the Vulkan backend changes. Each hook defaults to the device's
/// own answer, so a wrapper overrides only what it tests; [`Hooked`] makes it a backend.
#[cfg(not(target_os = "macos"))]
pub(super) trait VkHooks: Send + Sync {
    fn vk(&self) -> &infr_vulkan::VulkanBackend;
    fn alloc(
        &self,
        bytes: usize,
        usage: infr_core::backend::BufferUsage,
    ) -> infr_core::error::Result<Box<dyn infr_core::backend::Buffer>> {
        self.vk().alloc(bytes, usage)
    }
    fn copy_buffer(
        &self,
        src: &dyn infr_core::backend::Buffer,
        dst: &dyn infr_core::backend::Buffer,
        bytes: usize,
    ) -> infr_core::error::Result<()> {
        self.vk().copy_buffer(src, dst, bytes)
    }
    fn execute_chain(
        &self,
        plan: &dyn infr_core::backend::Plan,
        bindings: &infr_core::backend::Bindings,
        n: usize,
    ) -> infr_core::error::Result<Option<Vec<u32>>> {
        self.vk().execute_chain(plan, bindings, n)
    }
    fn max_decode_chain(&self) -> usize {
        self.vk().max_decode_chain()
    }
}

/// A [`VkHooks`] wrapper as a backend, reached through `Deref` for its own fields. It forwards
/// to the Vulkan backend what the decode loop and its slot ask: allocation, transfers,
/// compile and execute, the replay and chain answers, the paging answers, the KV layout and
/// the activation-arena and attention-score-tile answers, going through a hook where there is
/// one, and it hands out the device's `memory()` whole. Every other method keeps the trait's
/// default, not the device's: the KV overflow report, the weight-progress scope,
/// `copy_kv_prefix`, `op_phase`, `host_streams` and `deltanet_strided`.
#[cfg(not(target_os = "macos"))]
pub(super) struct Hooked<H>(pub(super) H);

#[cfg(not(target_os = "macos"))]
impl<H> std::ops::Deref for Hooked<H> {
    type Target = H;
    fn deref(&self) -> &H {
        &self.0
    }
}

#[cfg(not(target_os = "macos"))]
impl<H: VkHooks> infr_core::backend::Backend for Hooked<H> {
    fn name(&self) -> &str {
        self.0.vk().name()
    }
    fn capabilities(&self) -> infr_core::backend::Capabilities {
        self.0.vk().capabilities()
    }
    fn memory(&self) -> Option<&dyn infr_core::backend::DeviceMemory> {
        self.0.vk().memory()
    }
    fn act_arena(&self) -> bool {
        self.0.vk().act_arena()
    }
    fn attn_score_tile(&self) -> bool {
        self.0.vk().attn_score_tile()
    }
    fn attn_flash_hd256(&self) -> bool {
        self.0.vk().attn_flash_hd256()
    }
    fn kv_row_align(&self) -> infr_core::KvRowAlign {
        self.0.vk().kv_row_align()
    }
    fn kv_alloc_cost(&self) -> infr_core::backend::KvAllocCost {
        self.0.vk().kv_alloc_cost()
    }
    fn alloc(
        &self,
        bytes: usize,
        usage: infr_core::backend::BufferUsage,
    ) -> infr_core::error::Result<Box<dyn infr_core::backend::Buffer>> {
        self.0.alloc(bytes, usage)
    }
    fn alloc_uninit(
        &self,
        bytes: usize,
        usage: infr_core::backend::BufferUsage,
    ) -> infr_core::error::Result<Box<dyn infr_core::backend::Buffer>> {
        self.0.vk().alloc_uninit(bytes, usage)
    }
    fn upload(
        &self,
        dst: &dyn infr_core::backend::Buffer,
        src: &[u8],
    ) -> infr_core::error::Result<()> {
        self.0.vk().upload(dst, src)
    }
    fn download(
        &self,
        src: &dyn infr_core::backend::Buffer,
        dst: &mut [u8],
    ) -> infr_core::error::Result<()> {
        self.0.vk().download(src, dst)
    }
    fn copy_buffer(
        &self,
        src: &dyn infr_core::backend::Buffer,
        dst: &dyn infr_core::backend::Buffer,
        bytes: usize,
    ) -> infr_core::error::Result<()> {
        self.0.copy_buffer(src, dst, bytes)
    }
    fn compile(
        &self,
        graph: &infr_core::graph::Graph,
    ) -> infr_core::error::Result<Box<dyn infr_core::backend::Plan>> {
        self.0.vk().compile(graph)
    }
    fn execute(
        &self,
        plan: &dyn infr_core::backend::Plan,
        bindings: &infr_core::backend::Bindings,
    ) -> infr_core::error::Result<()> {
        self.0.vk().execute(plan, bindings)
    }
    fn execute_chain(
        &self,
        plan: &dyn infr_core::backend::Plan,
        bindings: &infr_core::backend::Bindings,
        n: usize,
    ) -> infr_core::error::Result<Option<Vec<u32>>> {
        self.0.execute_chain(plan, bindings, n)
    }
    fn max_decode_chain(&self) -> usize {
        self.0.max_decode_chain()
    }
    fn decode_replay_ready(
        &self,
        plan: &dyn infr_core::backend::Plan,
        bindings: &infr_core::backend::Bindings,
    ) -> bool {
        self.0.vk().decode_replay_ready(plan, bindings)
    }
    fn sync(&self) -> infr_core::error::Result<()> {
        self.0.vk().sync()
    }
    fn moe_paged(&self) -> bool {
        self.0.vk().moe_paged()
    }
    fn dense_paged(&self) -> bool {
        self.0.vk().dense_paged()
    }
    fn dense_holds_every_block(&self) -> bool {
        self.0.vk().dense_holds_every_block()
    }
}

/// The slot the LFM3 ring tests open: a prefill chunk short enough that the window layer's
/// ring holds fewer rows than the slot, so a long turn wraps it.
pub(super) const LFM3_RING_CTX: usize = 256;

pub(super) fn llama_gguf(arch: &str, rope_freqs: Option<Vec<f32>>) -> SyntheticModel {
    let hd = Q35_NE / 2;
    let t = |name: &str, shape: Vec<usize>, base: f32| (name.to_string(), shape, base);
    let mut tensors = vec![
        t("token_embd.weight", vec![Q35_NE, Q35_VOCAB], 0.0),
        t("output_norm.weight", vec![Q35_NE], 1.0),
        t("output.weight", vec![Q35_NE, Q35_VOCAB], 0.0),
    ];
    for (name, shape, base) in [
        ("attn_norm", vec![Q35_NE], 1.0),
        ("attn_q", vec![Q35_NE, 2 * hd], 0.0),
        ("attn_k", vec![Q35_NE, 2 * hd], 0.0),
        ("attn_v", vec![Q35_NE, 2 * hd], 0.0),
        ("attn_output", vec![2 * hd, Q35_NE], 0.0),
        ("ffn_norm", vec![Q35_NE], 1.0),
        ("ffn_gate", vec![Q35_NE, Q35_NFF], 0.0),
        ("ffn_up", vec![Q35_NE, Q35_NFF], 0.0),
        ("ffn_down", vec![Q35_NFF, Q35_NE], 0.0),
    ] {
        tensors.push((format!("blk.0.{name}.weight"), shape, base));
    }
    let k = |key: &str, v: usize| (format!("{arch}.{key}"), v);
    let mut u32_keys = vec![
        k("block_count", 1),
        k("context_length", 256),
        k("embedding_length", Q35_NE),
        k("feed_forward_length", Q35_NFF),
        k("attention.head_count", 2),
        k("attention.head_count_kv", 2),
        k("rope.dimension_count", hd),
        ("tokenizer.ggml.eos_token_id".to_string(), Q35_VOCAB - 1),
    ];
    if arch == "llama4" {
        u32_keys.extend([
            k("expert_count", 4),
            k("expert_used_count", 1),
            k("expert_feed_forward_length", Q35_NFF),
            k("interleave_moe_layer_step", 2),
        ]);
    }
    let mut model = synthetic_gguf(arch, &u32_keys, &tensors, &[]);
    if let Some(ff) = rope_freqs {
        model.tensors.push(TensorSpec::new(
            "rope_freqs.weight".to_string(),
            vec![ff.len()],
            Fill::Exact(ff),
        ));
    }
    model
}

/// The last prompt token's logits for `prompt` on `be`, from a fresh slot.
pub(super) fn fresh_logits(
    be: &dyn infr_core::backend::Backend,
    bind: &super::BindWeight<'_>,
    g: &Gguf,
    cfg: &Config,
    ec: &EngineConfig,
    prompt: &[u32],
) -> Vec<f32> {
    let embd = std::sync::OnceLock::new();
    let mut logits = Vec::new();
    super::generate_dense_backend(
        be,
        bind,
        g,
        cfg,
        ec,
        TokenEmbd::new(&embd, g, cfg),
        None,
        prompt,
        1,
        |_| {},
        &mut None,
        64,
        super::ForwardJob {
            logits_out: Some(&mut logits),
            ..Default::default()
        },
    )
    .expect("synthetic generation");
    logits
}

pub(super) fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// A one-layer gemma3 whose only layer is sliding-window (`window` 8), every tensor f32.
pub(super) fn gemma3_gguf() -> SyntheticModel {
    let hd = Q35_NE / 2;
    let t = |name: &str, shape: Vec<usize>, base: f32| (name.to_string(), shape, base);
    let mut tensors = vec![
        t("token_embd.weight", vec![Q35_NE, Q35_VOCAB], 0.0),
        t("output_norm.weight", vec![Q35_NE], 0.0),
    ];
    for (name, shape, base) in [
        ("attn_norm", vec![Q35_NE], 0.0),
        ("attn_q", vec![Q35_NE, 2 * hd], 0.0),
        ("attn_k", vec![Q35_NE, 2 * hd], 0.0),
        ("attn_v", vec![Q35_NE, 2 * hd], 0.0),
        ("attn_q_norm", vec![hd], 0.0),
        ("attn_k_norm", vec![hd], 0.0),
        ("attn_output", vec![2 * hd, Q35_NE], 0.0),
        ("post_attention_norm", vec![Q35_NE], 0.0),
        ("ffn_norm", vec![Q35_NE], 0.0),
        ("ffn_gate", vec![Q35_NE, Q35_NFF], 0.0),
        ("ffn_up", vec![Q35_NE, Q35_NFF], 0.0),
        ("ffn_down", vec![Q35_NFF, Q35_NE], 0.0),
        ("post_ffw_norm", vec![Q35_NE], 0.0),
    ] {
        tensors.push((format!("blk.0.{name}.weight"), shape, base));
    }
    let k = |key: &str, v: usize| (format!("gemma3.{key}"), v);
    let u32_keys = [
        k("block_count", 1),
        k("context_length", 256),
        k("embedding_length", Q35_NE),
        k("feed_forward_length", Q35_NFF),
        k("attention.head_count", 2),
        k("attention.head_count_kv", 2),
        k("attention.sliding_window", 8),
    ];
    synthetic_gguf("gemma3", &u32_keys, &tensors, &[])
}
