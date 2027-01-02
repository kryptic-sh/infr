//! The `general.architecture` strings infr supports — the single source of truth, replacing
//! magic strings scattered through dispatch code.
//!
//! These strings live INSIDE the GGUF (written by llama.cpp's `convert_hf_to_gguf.py`) and are
//! load-bearing twice over: the engine dispatches on the exact string, and the string namespaces
//! every model-metadata key (`{arch}.block_count`, `{arch}.embedding_length`, …). They must match
//! llama.cpp's canonical `LLM_ARCH_NAMES` table verbatim — never invent a name; audit new entries
//! against `llama.cpp/src/llama-arch.cpp` and a real converted GGUF.
//!
//! Beware the neighboring GGUF namespaces that reuse the same literals with DIFFERENT meanings:
//! `tokenizer.ggml.model == "llama"` means SentencePiece (a tokenizer family, not the arch), and
//! `tokenizer.ggml.pre == "qwen2"` names a pre-tokenizer regex. Those sites intentionally do NOT
//! use these constants.

use infr_core::graph::Activation;

/// Llama family (Llama 3.x, Mistral dense, TinyLlama, R1-Distill-Llama). NORM (interleaved) rope
/// from the converter's q/k permute; no qk-norm, no attention bias.
pub const LLAMA: &str = "llama";
/// Mistral 3 (`mistral3`: Mistral Small 3.1/3.2, Ministral 3, Devstral Small): the [`LLAMA`]
/// block (RMS pre-norms, NORM rope over the whole head, parallel SiLU FFN, tied or separate
/// output) with a head width that need not be `n_embd / n_head`, YaRN on the generic path with
/// its log multiplier, optional `rope_freqs` divisors, and a query temperature past the original
/// context (`attention.temperature_scale`, `Op::AttnTemp`). llama.cpp: `src/models/mistral3.cpp`.
/// Its MoE and Voxtral-realtime branches are refused, as are the biases only they or no
/// published file carry (`Config::from_gguf`).
pub const MISTRAL3: &str = "mistral3";
/// Llama 4 (Scout 17B-16E etc.): the llama skeleton (NORM/interleaved rope, no attention bias)
/// plus a 16-expert top-1 SIGMOID-gated MoE FFN (weight-before-FFN, no top-k renorm) with a
/// Qwen2-MoE-style DENSE shared expert summed IN (no per-token gate, unlike qwen35moe), and iRoPE:
/// every `no_rope_layer_step`-th layer is NoPE (rope skipped, global attention) while rope layers
/// carry chunked local attention; rope layers also apply a WEIGHTLESS per-head L2-norm to Q/K
/// AFTER rope (`Llama4TextL2Norm`). Chunked-attention masking and the NoPE attention temperature
/// are not implemented; the context is capped where the first of them would change the output —
/// see `Config::faithful_ctx_limit`.
pub const LLAMA4: &str = "llama4";
/// SmolLM3 (Hugging Face's SmolLM3-3B): the [`LLAMA`] block verbatim (RMS pre-norms, separate
/// Q/K/V, NORM/interleaved rope, parallel SiLU FFN, output tied to the embedding when
/// `output.weight` is absent) except that every `Config::no_rope_step`-th layer skips rope (NoPE).
/// Unlike [`LLAMA4`], the reference hardcodes that step rather than reading it from the file, and
/// the NoPE layers change nothing else: no chunked attention, no temperature, no L2-norm, no MoE
/// (`llama_model_smollm3`, `src/models/smollm3.cpp`).
pub const SMOLLM3: &str = "smollm3";
/// ERNIE 4.5 dense (Baidu's ERNIE-4.5-0.3B): the [`LLAMA`] block verbatim (RMS pre-norms,
/// separate Q/K/V, NORM/interleaved rope, parallel SiLU FFN, output tied to the embedding when
/// `output.weight` is absent). The converter writes Q/K without llama's permute and the reference
/// ropes them NORM all the same, so no row permute applies here either; the head width
/// (`attention.key_length`) is not `n_embd / n_head` in the 0.3B file. The reference loads
/// optional `attn_q/k/v.bias` and adds them when present (so does infr: `Config::qkv_bias` follows
/// the tensors; the 0.3B file has none), loads an optional `attn_output.bias` it never applies,
/// and reads `rope.dimension_sections` only for the multimodal rope its text path does not use
/// (`llama_model_ernie4_5`, `src/models/ernie4-5.cpp`). The MoE sibling is [`ERNIE4_5_MOE`].
pub const ERNIE4_5: &str = "ernie4_5";
/// ERNIE 4.5 MoE (Baidu's ERNIE-4.5-21B-A3B): the [`ERNIE4_5`] attention block with a routed FFN
/// on every layer from `leading_dense_block_count` on that also falls on the
/// `interleave_moe_layer_step` (both conditions, `Config::is_moe_layer`); the others keep the
/// dense SiLU FFN. The router is softmax-gated with the selected weights renormalized and no
/// weight scale, an optional per-layer `exp_probs_b` bias added to the softmax PROBABILITIES for
/// selection only, and a shared expert summed in with no gate
/// (`llama_model_ernie4_5_moe`, `src/models/ernie4-5-moe.cpp`).
pub const ERNIE4_5_MOE: &str = "ernie4_5-moe";
/// Qwen2/2.5 (incl. Qwen2.5-Coder, R1-Distill-Qwen). Llama path + q/k/v projection biases; ships
/// HF rotate-half q/k order, so the loader permutes rows (`Config::permute_qk_neox`).
pub const QWEN2: &str = "qwen2";
/// Qwen2-VL / Qwen2.5-VL (`qwen2vl`): [`QWEN2`] text decoder with 3D M-RoPE
/// (`rope.dimension_sections`); on text-only prompts, uniform 1-D positions collapse M-RoPE to
/// NEOX RoPE via `Config::permute_qk_neox`. Runs on CPU, Vulkan, and Metal.
/// `llama.cpp: src/models/qwen2vl.cpp`.
pub const QWEN2VL: &str = "qwen2vl";
/// PaddleOCR-VL (`paddleocr`): ERNIE-4.5-shaped text decoder with optional `attn_output.bias`
/// applied when present and M-RoPE (`rope.dimension_sections`); keeps HF rotate-half q/k order
/// (`Config::permute_qk_neox`), unlike [`ERNIE4_5`]'s NORM RoPE. Runs on CPU, Vulkan, and Metal.
/// `llama.cpp: src/models/paddleocr.cpp` + `src/models/ernie4-5.cpp`.
pub const PADDLEOCR: &str = "paddleocr";
/// DeepSeek-OCR / DeepSeek-OCR-2 / Unlimited-OCR (`deepseek2-ocr`): DeepSeek2 dense-lead +
/// MoE + ungated shared-expert decoder WITHOUT MLA (`create_tensor_qkv` full MHA with
/// `n_head_kv == n_head`, `head_dim = n_embd / n_head`, plain NEOX RoPE at `freq_base = 10000`,
/// default-softmax MoE gating). Runs on CPU, Vulkan, and Metal.
/// `llama.cpp: src/models/deepseek2ocr.cpp` + `deepseek2.cpp`.
pub const DEEPSEEK2_OCR: &str = "deepseek2-ocr";
/// Qwen3 dense. QK-norm, NEOX rope (fused `QkNormRope`), no biases.
pub const QWEN3: &str = "qwen3";
/// Qwen3 MoE (30B-A3B etc.): qwen3 + router/expert FFN banks.
pub const QWEN3_MOE: &str = "qwen3moe";
/// Qwen3-VL dense (`qwen3vl`): Qwen3 text decoder (per-head pre-RoPE QK-norm, full-head NEOX
/// RoPE, SwiGLU FFN, optional `output.weight` tied to `token_embd.weight` when absent) plus
/// required IMROPE `rope.dimension_sections` (collapses to plain NEOX RoPE on text-only prompts
/// when every rotary pair lands in the first three streams) and optional `n_deepstack_layers`
/// (no-op on text-only prompts until vision splicing lands). Runs on CPU, Vulkan, and Metal.
/// `llama.cpp: src/models/qwen3vl.cpp`.
pub const QWEN3VL: &str = "qwen3vl";
/// Qwen3-VL MoE (`qwen3vlmoe`, e.g. 30B-A3B / 235B-A22B): Qwen3-MoE text decoder (per-head
/// pre-RoPE QK-norm, full-head NEOX RoPE, softmax-gated top-k renormalized routed MoE, optional
/// `output.weight` tied to `token_embd.weight` when absent) plus required IMROPE
/// `rope.dimension_sections` and optional `n_deepstack_layers` (no-op on text-only prompts).
/// Runs on CPU, Vulkan, and Metal. `llama.cpp: src/models/qwen3vlmoe.cpp`.
pub const QWEN3VLMOE: &str = "qwen3vlmoe";
/// Qwen3-TTS (`qwen3tts`): Qwen3-VL text decoder (per-head pre-RoPE QK-norm, full-head NEOX
/// RoPE with required IMROPE `rope.dimension_sections`, SwiGLU FFN, optional `n_deepstack_layers`
/// no-op on text-only prompts, optional `output.weight` tied to `token_embd.weight` when absent
/// with vocab >= 3072, or smaller codec `output.weight` `[n_embd, n_vocab_out]` padded with
/// leading `-inf` to `vocab`). Runs on CPU, Vulkan, and Metal. `llama.cpp: src/models/qwen3tts.cpp`
/// + `qwen3vl.cpp`.
pub const QWEN3TTS: &str = "qwen3tts";
/// Gemma 3: SWA + dual-rope, hd=256, GeGLU, sandwich norms, SPM tokenizer.
pub const GEMMA3: &str = "gemma3";
/// Gemma 3n (`gemma3n`): Gemma 3 backbone with AltUp (`n_altup = 4` parallel residual streams),
/// LAUREL low-rank residual (`laurel_rank = 64`), per-layer token embeddings (`n_embd_altup = 256`),
/// activation sparsity (`gaussian_topk` on the first `n_layer_sparsity = 10` layers), weightless
/// per-head RMSNorm on V, attention scale `1.0`, SWA pattern 5 with dual RoPE base, KV-layer sharing
/// past layer `20`, and final logit softcap `30.0`. Runs on CPU, Vulkan, and Metal.
/// `llama.cpp: src/models/gemma3n.cpp`.
pub const GEMMA3N: &str = "gemma3n";
/// Gemma 4 (incl. E2B): per-layer heterogeneous dims, V-norm, freq_factors, softcap,
/// per-layer output scale; E2B adds KV-sharing + per-layer input embeddings. The 26B-A4B variant
/// carries routed-expert tensors on the same string — `Config::gemma4_moe` detects them and swaps
/// in diffusion-gemma's dual FFN (`FfnW::DiffusionMoe`) via `Config::dual_moe`, autoregressive.
pub const GEMMA4: &str = "gemma4";
/// Qwen3.5/3.6 gated-DeltaNet hybrid (DENSE FFN) — runs through `Config::from_gguf`'s `qwen35`
/// fields + `MixerW::DeltaNet`. Distinct from [`QWEN3NEXT`], whose DeltaNet V heads broadcast
/// in contiguous groups (`h / (n_vhead / n_khead)`) rather than `qwen35`'s interleaved tiling
/// (`h % n_khead`). `QWEN35_MOE` below is the routed-expert sibling.
pub const QWEN35: &str = "qwen35";
/// Qwen3.6 MoE (35B-A3B etc. — same gated-DeltaNet hybrid as `QWEN35`, but a routed-expert MoE
/// FFN on EVERY layer, delta or full-attention, plus a Qwen2-MoE-style shared expert gated by a
/// per-token sigmoid). Shares every `qwen35` field (`Config::from_gguf`'s `qwen35` gate,
/// `MixerW::DeltaNet`); only the FFN differs (`FfnW::Moe`'s `shexp` branch — see `seam::weights`).
pub const QWEN35_MOE: &str = "qwen35moe";
/// Qwen3-Next (`qwen3next`, e.g. Qwen3-Next-80B-A3B): hybrid 3:1 gated-DeltaNet linear attention
/// and Q-gated full attention (`attn_q` `[n_embd, 2*n_head*head_dim]`) with partial NEOX RoPE,
/// `post_attention_norm` pre-FFN RMSNorm, softmax-gated MoE + sigmoid-gated shared expert on every
/// trunk layer, optional `output.weight` fallback, and optional inline NextN/MTP blocks skipped
/// in the trunk pass. Differs from [`QWEN35_MOE`] in its grouped DeltaNet key-head broadcast
/// (`h / (n_vhead / n_khead)`), merged `ssm_ba` (and optional legacy `ssm_in`) projections, and
/// partial NEOX RoPE without `rope.dimension_sections`. Runs on CPU, Vulkan, and Metal.
/// `llama.cpp: src/models/qwen3next.cpp`.
pub const QWEN3NEXT: &str = "qwen3next";
/// Qwen4 / Qwen3.8-Flash-Next (`qwen4exp`): hybrid 3:1 gated-DeltaNet linear attention (with
/// sigmoid output gate) and QSA block-sparse full attention (lightning indexer over mean-pooled
/// key blocks, interleaved Q+gate), low-rank hyper-connections replacing layer norms, routed MoE
/// with a sigmoid-gated shared expert on every layer, and optional per-layer n-gram hash
/// embeddings (PLE). `llama.cpp: src/models/qwen4exp.cpp`.
pub const QWEN4EXP: &str = "qwen4exp";
/// DiffusionGemma: block text-diffusion MoE on a Gemma-4 backbone (shares gemma4's heterogeneous
/// per-layer dims, V-norm, freq_factors, softcap, sandwich norms), plus a per-layer DUAL FFN
/// (dense GeGLU ∥ 128-expert MoE, summed) and encoder/decoder per-layer output scalars. See
/// `docs/models/diffusion-gemma.md`.
pub const DIFFUSION_GEMMA: &str = "diffusion-gemma";
/// BitNet b1.58 (1bitLLM): the llama skeleton (NEOX rope like qwen2 — GGUF q/k stay in HF order,
/// so the loader permutes rows via `Config::permute_qk_neox`; no qk-norm, no attention bias, tied
/// lm_head, gated SwiGLU FFN) plus SubLN's two extra RMSNorms (`Config::sub_norm`): `attn_sub_norm`
/// on the concatenated-heads attention output BEFORE the o-projection, and `ffn_sub_norm` on the
/// FFN intermediate BEFORE `ffn_down`. Confirmed against llama.cpp's `build_bitnet`
/// (`src/models/bitnet.cpp`): the FFN activation is SiLU (`LLM_FFN_SILU`/`LLM_FFN_PAR`);
/// Microsoft's [`BITNET_B158`] is the one with squared ReLU. Ships TQ2_0 ternary weights (native
/// on CPU + Vulkan).
pub const BITNET: &str = "bitnet";
/// DeepSeek V1 (DeepSeek-LLM 7B/67B, DeepSeek-MoE-16B): the llama skeleton (NORM/interleaved rope,
/// no qk-norm, no attention bias) plus a routed-expert softmax-gated MoE FFN (no top-k
/// renormalization, no group-limited routing) with an ungated shared expert summed in plain.
/// First `n_layer_dense_lead` layers are dense FFN; the rest are MoE. See docs/models/deepseek.md § Stage 1.
pub const DEEPSEEK: &str = "deepseek";
/// DeepSeek V2/V2-Lite/V3/V3.1: adds MLA attention (absorbed form, K 576 wide, V 512 wide aliased
/// from K, n_kv=1), YaRN rope scaling, group-limited MoE routing, router bias correction
/// (`exp_probs_b`), and multi-function gating (softmax/sigmoid/sqrt-softplus/softmax-on-weights).
/// The `deepseek2` GGUF arch string covers ALL of V2, V2-Lite, V3 (non-0324), and V3.1 —
/// llama.cpp keeps them in one model class (`src/models/deepseek2.cpp`). See docs/models/deepseek.md
/// § Stage 2.
pub const DEEPSEEK2: &str = "deepseek2";
/// Mistral Small 4 (`mistral4`): llama.cpp's `llama_model_mistral4` subclasses
/// `llama_model_deepseek2` and reuses its hparams loader, tensor loader and graph builder
/// unchanged (`src/models/mistral4.cpp`, `src/models/models.h`), so every MLA/KV/MoE and YaRN
/// gate that reads [`crate::Config::deepseek2`] is shared verbatim. `mistral4.*` names its metadata
/// keys, while weights keep the `blk.*` names. One reference rule is keyed on the arch string
/// rather than inherited: `llama_model_deepseek2::get_yarn_attn_factor` takes its
/// `mscale = mscale_all_dim` special case only when `arch == LLM_ARCH_DEEPSEEK2`, so a `mistral4`
/// file with a non-unit `rope.scaling.yarn_log_multiplier` uses the generic ratio (as
/// [`DEEPSEEK32`] does), which `Config::mla_rope_magnitude` and the MLA score scale mirror. Like
/// [`DEEPSEEK2`], `mistral4`'s `rope.scaling.yarn_*` keys are read by `ArchCtx::rope_scaling`.
pub const MISTRAL4: &str = "mistral4";
/// DeepSeek V3.2: [`DEEPSEEK2`]'s absorbed MLA + group-limited MoE verbatim, plus the per-layer
/// "lightning indexer" that scores every (query, key) pair and keeps the top
/// `attention.indexer.top_k` keys for the real attention. Non-MLA is rejected outright and
/// `attention.q_lora_rank` is mandatory (there is no lite variant), so `Config::deepseek2` — the
/// MLA/KV-geometry/MoE-shape gate — is TRUE for this string too and `Config::deepseek32` gates only
/// what is new. llama.cpp keeps it in its own model class (`src/models/deepseek32.cpp`). The
/// indexer's per-layer tensors load and the seam emits the indexer, so this arch generates on
/// the CPU and Vulkan backends. See docs/models/deepseek.md § Stage 3.
pub const DEEPSEEK32: &str = "deepseek32";
/// DeepSeek V4 (V4-Flash / V4-Pro): a genuinely different architecture, NOT an increment on
/// [`DEEPSEEK2`]. There is no MLA here — no `kv_lora_rank`, no `wk_b`/`wv_b` — so `Config::deepseek2`
/// is FALSE for this string and `Config::deepseek4` gates everything. What it keeps from the family
/// is the Q-LoRA projection (`wq_a`/`q_a_norm`/`wq_b`), the routed-expert MoE block with its shared
/// expert, the norms and the generic rope/embedding plumbing. What it adds: single-head MQA KV, a
/// low-rank grouped output projection, attention sinks, hyper-connections (`hc_mult` parallel
/// residual streams with Sinkhorn-normalised mixing) replacing every `x = x + f(x)`, three-tier
/// per-layer attention keyed on `attention.compress_ratios[il] ∈ {0, 4, 128}`, compressor blocks,
/// hash-routed MoE on the first `hash_layer_count` layers, and mandatory `sqrt(softplus)` gating.
/// Every layer is sliding-window (`set_swa_pattern(0)`), and there are no dense-lead layers and no
/// NextN. llama.cpp keeps it in its own model class (`src/models/deepseek4.cpp`).
///
/// The load path is complete — config, every tensor — and every tier generates: the pure
/// sliding-window one on CPU, Vulkan, and Metal, and the compressed ones (ratio 4, CSA with the
/// lightning indexer; ratio 128, HCA) on CPU and Metal. See docs/models/deepseek-v4.md § "Status".
pub const DEEPSEEK4: &str = "deepseek4";
/// DeepSeek V4.1 / V4.1-Flash (`deepseek41`): single-pass mHC (collapsing the final widened
/// residual with the last FFN pre-mix, no `output_hc_*` head), shared KV and lightning-indexer
/// source layers across compressed tiers (`compress_ratios` in `{0, 1, 2}`), optional
/// two-stage candidate-block indexer selection, and optional Engram PLE n-gram hash modules.
/// Runs on CPU, Vulkan, and Metal (`llama.cpp/src/models/deepseek41.cpp`).
pub const DEEPSEEK41: &str = "deepseek41";
/// Microsoft's official BitNet-b1.58 GGUFs (`microsoft/bitnet-b1.58-2B-4T-gguf`) declare
/// `general.architecture = "bitnet-b1.58"` and prefix EVERY metadata key with it
/// (`bitnet-b1.58.block_count`, …). [`BITNET`]'s llama+SubLN skeleton with a gated squared ReLU
/// FFN where that one has SiLU (`ffn_activation`). `Config::from_gguf` keeps `arch` verbatim for
/// key lookups. These files ship i2_s ternary weights (host-dequant → f16 at load).
pub const BITNET_B158: &str = "bitnet-b1.58";
/// LFM2 (Liquid AI): gated short-convolution layers (`in_proj` -> `B ⊙ X` -> a causal depthwise
/// conv with no activation -> `C ⊙` -> `out_proj`, `Op::ShortConv`) interleaved with GQA
/// attention layers that carry pre-RoPE QK-norm (`attn_q_norm`, `attn_k_norm`) and NEOX RoPE,
/// without [`LFM3`]'s `attn_gate`, sandwich norms, or `rope_freqs`. Optional
/// `attention.sliding_window` marks every attention layer sliding-window while keeping the global
/// `rope.freq_base` (`lfm2.cpp::get_rope_params`). Final RMSNorm is `token_embd_norm.weight`
/// (`LLM_TENSOR_OUTPUT_NORM_LFM2`), and `output.weight` falls back to `token_embd.weight`.
/// Runs on CPU, Vulkan, and Metal. `llama.cpp: src/models/lfm2.cpp` and `lfm-base.cpp`;
/// non-causal and decision-head variants are refused.
pub const LFM2: &str = "lfm2";
/// LFM2 MoE (Liquid AI, e.g. LFM2-8B-A1B / LFM2-24B-A2B): the [`LFM2`] short-convolution and
/// full-attention trunk with optional leading dense SiLU blocks (`leading_dense_block_count`),
/// routed-expert MoE FFNs (`ffn_gate_inp`, `ffn_{gate,up,down}_exps`, required `exp_probs_b.bias`,
/// required `expert_gating_func`, normalized top-k weights, no shared expert), and
/// `token_embd_norm.weight`. Runs on CPU, Vulkan, and Metal. `llama.cpp: src/models/lfm2moe.cpp`
/// and `lfm-base.cpp`.
pub const LFM2MOE: &str = "lfm2moe";
/// LFM3 (Liquid AI): gated short-convolution layers (`in_proj` → `B ⊙ X` → a causal depthwise
/// conv with no activation → `C ⊙` → `out_proj`, `Op::ShortConv`) between attention layers that
/// carry QK-norm, NEOX rope and a per-head SIGMOID output gate (`attn_gate`, `Op::HeadGate`).
/// The attention layers mix full and sliding-window attention by a per-layer array, rope at
/// `rope.freq_base_swa` on the window layers and with `rope_freqs` divisors on the full ones;
/// sandwich norms and a SwiGLU FFN on every layer. The short convolution keeps a recurrent state
/// like qwen35's DeltaNet (`Config::is_recurrent_layer`). llama.cpp: `src/models/lfm3.cpp` and
/// `lfm-base.cpp`; the non-causal "d1" variant is refused.
pub const LFM3: &str = "lfm3";
/// OpenAI gpt-oss (llama.cpp `src/models/openai-moe.cpp`): GQA attention with q/k/v and output
/// biases, NEOX rope, a per-head attention sink on every layer, sliding-window and full layers
/// alternating (by default every second layer is full), and a routed MoE on every layer whose
/// router and experts carry biases, gated by a softmax over the selected biased logits, with the
/// clamped SwiGLU of `Activation::SwigluOai`. The norm before the FFN is
/// `post_attention_norm`.
pub const GPT_OSS: &str = "gpt-oss";
/// MiniMax M2 (`minimax-m2`): GQA with full-projection RMSNorm on flat Q and K (`attn_q_norm`
/// `[n_head * head_dim]` and `attn_k_norm` `[n_kv * head_dim]` applied BEFORE reshaping to heads),
/// partial NEOX RoPE (`rope.dimension_count < head_dim`, handled via `Config::permute_qk_neox` on
/// Q/K weights, Q/K biases, and Q/K norm gains + `Op::Rope { neox: false }`), and a routed-only
/// MoE FFN (`ffn_gate_inp`, `ffn_gate/up/down_exps`, required `exp_probs_b.bias`,
/// `expert_gating_func`-selected gating with top-k weight renormalization, unscaled).
/// `llama.cpp: src/models/minimax-m2.cpp`.
pub const MINIMAX_M2: &str = "minimax-m2";
/// MiniMax M3 (`minimax-m3`): GQA with per-head pre-RoPE QK-norm (`attn_q_norm`/`attn_k_norm`
/// `[head_dim]`) and partial NEOX RoPE (`Op::QkNormRope`), optional leading dense blocks
/// (`leading_dense_block_count`), MiniMax Sparse Attention (MSA: `attention.indexer.*` dedicated
/// indexer K cache + block-sparse selection on `is_msa_layer(il)` layers vs dense GQA otherwise),
/// and `swigluoai` FFN activation on both leading dense and routed + ungated shared-expert MoE
/// layers (`exp_probs_b.bias`, `expert_gating_func`, optional `expert_weights_norm`/
/// `expert_weights_scale`, required `output.weight`). Runs on CPU, Vulkan, and Metal.
/// `llama.cpp: src/models/minimax-m3.cpp`.
pub const MINIMAX_M3: &str = "minimax-m3";
/// ByteDance Seed-OSS (`seed_oss`, e.g. Seed-OSS-36B): a dense GQA transformer with NEOX RoPE
/// (`Config::permute_qk_neox` on Q/K weights and optional biases), `attn_norm` pre-norm,
/// `post_attention_norm` RMSNorm applied after the attention residual add as the pre-FFN norm,
/// parallel SiLU SwiGLU FFN, and optional `output.weight` falling back to `token_embd.weight`.
/// No Q/K-norm. `llama.cpp: src/models/seed-oss.cpp`.
pub const SEED_OSS: &str = "seed_oss";
/// Tencent Hunyuan Dense (`hunyuan-dense`: 0.5B/1.8B/4B/7B, Hy-MT1.5/2/3-7B): GQA with full-head
/// NEOX RoPE (`head_dim == rope_dim`, handled via `Config::permute_qk_neox`), **post-RoPE**
/// per-head Q/K RMSNorm (`attn_q_norm` and `attn_k_norm` `[head_dim]` applied AFTER RoPE),
/// SwiGLU dense FFN, optional `output.weight` (tied to `token_embd.weight` when absent), and
/// optional `rope.scaling.alpha` NTK-aware base scaling (`rope_theta * alpha^(dim / (dim - 2))`).
/// `llama.cpp: src/models/hunyuan-dense.cpp` + `hunyuan-vl.cpp`. The MoE sibling is
/// [`HUNYUAN_MOE`].
pub const HUNYUAN_DENSE: &str = "hunyuan-dense";
/// Tencent Hunyuan MoE (`hunyuan-moe`: Hunyuan-A13B): the [`HUNYUAN_DENSE`] attention block
/// (GQA, full-head NEOX RoPE, **post-RoPE** per-head Q/K RMSNorm) with a softmax-gated top-k
/// renormalized MoE FFN (`ffn_gate_inp`, `ffn_{gate,up,down}_exps`) summed in parallel with an
/// ungated always-active SwiGLU shared expert (`ffn_{gate,up,down}_shexp`).
/// `llama.cpp: src/models/hunyuan-moe.cpp`.
pub const HUNYUAN_MOE: &str = "hunyuan-moe";
/// Tencent Hunyuan-VL / HunyuanOCR (`hunyuan_vl`): GQA with full-head NEOX RoPE (or optional
/// non-interleaved M-RoPE `rope.dimension_sections` collapsing to NEOX on text-only prompts),
/// **post-RoPE** per-head Q/K RMSNorm (`attn_q_norm` and `attn_k_norm`), SwiGLU dense FFN,
/// optional `output.weight` tied to `token_embd.weight` when absent, and optional
/// `rope.scaling.alpha` NTK-aware base scaling (`rope_theta * alpha^(dim / (dim - 2))`).
/// Runs on CPU, Vulkan, and Metal. `llama.cpp: src/models/hunyuan-vl.cpp`.
pub const HUNYUAN_VL: &str = "hunyuan_vl";
/// Tencent Hy3 / Hy-MT3 (`hy_v3`, e.g. 30B-A3B): GQA with per-head pre-RoPE Q/K RMSNorm and NEOX
/// RoPE (`Op::QkNormRope`), optional leading dense SiLU FFN blocks, routed MoE with default-sigmoid
/// gating + optional `exp_probs_b` selection bias + fused `ffn_gate_up_exps` (or split
/// `ffn_gate_exps`/`ffn_up_exps`) + always-active ungated shared SiLU FFN summed in parallel,
/// optional `output.weight` falling back to `token_embd.weight`, and inline NextN/MTP blocks
/// skipped in the trunk pass. `llama.cpp: src/models/hy-v3.cpp`.
pub const HY_V3: &str = "hy_v3";
/// Tencent Hy4 (`hy_v4`): independent Hyper-Connections (iHC: `hc_attn_*`/`hc_ffn_*` +
/// `output_hc_*` without Sinkhorn comb), absorbed gated MLA with `attn_sinks` and `attn_gate`
/// elementwise output gate, NORM RoPE, optional DSA lightning indexer (`full` vs `shared` layers
/// reusing previous full layer's top-k with `k_norm` LayerNorm), leading dense SiLU FFN blocks,
/// and routed MoE (optional `swiglu_clamp_exp` pre-SiLU clamp) summed with an ungated shared
/// SwiGLU FFN. `llama.cpp: src/models/hy-v4.cpp`.
pub const HY_V4: &str = "hy_v4";
/// Tencent Hy4-Flash / Hy4.1-Flash (`hy_v4_flash`): iHC, hybrid SWA + pooled-sparse-indexer MLA
/// with `attn_sinks` and `attn_gate`, sandwich norms (`post_attention_norm`, `post_ffw_norm`),
/// leading dense + LatentMoE (`ffn_routed_down`/`ffn_routed_up` + full-width shared expert),
/// optional Engram PLE n-gram hash modules, optional IMROPE `rope.dimension_sections`, and skipped
/// trailing NextN blocks. `llama.cpp: src/models/hy-v4-flash.cpp`.
pub const HY_V4_FLASH: &str = "hy_v4_flash";
/// Xiaomi MiMo-V2 (`mimo2`, e.g. MiMo-V2-Flash / MiMo-V2.5): GQA with per-layer sliding-window
/// pattern (`attention.sliding_window_pattern`) and SWA KV head count / RoPE base, partial NEOX
/// RoPE (`Config::permute_qk_neox`), optional per-layer `attn_sinks.weight`, optional attention
/// output `attention.value_scale`, fused `attn_qkv` or split `attn_q/k/v` projections, dense or
/// sigmoid-routed MoE FFNs (with weight renormalization and optional `exp_probs_b.bias`), and
/// skipped trailing NextN/MTP blocks. `llama.cpp: src/models/mimo2.cpp`.
pub const MIMO2: &str = "mimo2";
pub const STEP35: &str = "step35";
/// Moonshot Kimi-Linear (`kimi-linear`): hybrid Kimi Delta Attention (KDA) recurrent layers
/// interleaved with unroped absorbed MLA layers, leading dense SiLU FFN blocks, and routed MoE +
/// ungated shared expert (`ffn_*_shexp`). `llama.cpp: src/models/kimi-linear.cpp`.
pub const KIMI_LINEAR: &str = "kimi-linear";
/// Moonshot Kimi-K3 (`kimi-k3`): hybrid KDA recurrent layers (plain 1-D `ssm_a`, single full-rank
/// `ssm_g`, optional `kda.gate_lower_bound`) interleaved with NoPE-only MLA layers (optional Q-LoRA
/// and optional sigmoid `attn_gate`), cross-layer residual attention (`attn_res.block_size`),
/// LatentMoE (`expert_latent_length` with optional `ffn_routed_norm`) + optional shared expert, and
/// `situ` FFN activation everywhere. Runs on CPU, Vulkan, and Metal.
/// `llama.cpp: src/models/kimi-k3.cpp`.
pub const KIMI_K3: &str = "kimi-k3";
/// Moonshot Kimi-K3.1 Pro (`kimi-k31`): [`KIMI_K3`] plus unroped DSA lightning indexer on full
/// MLA layers with `attention.indexer.types` full/shared mask reuse. Runs on CPU, Vulkan, and
/// Metal. `llama.cpp: src/models/kimi-k31.cpp`.
pub const KIMI_K31: &str = "kimi-k31";
/// Z.ai GLM-5 / GLM-5.2 (`glm-dsa`): DeepSeek2-style absorbed MLA with mandatory `q_lora_rank`,
/// NORM-paired DeepSeek Sparse Attention (DSA) lightning indexer (`attention.indexer.*`) with
/// per-layer `attention.indexer.types` (`full` layers compute and cache indexer K and top-k masks;
/// `shared` layers reuse the preceding full layer's selected mask), leading dense SiLU blocks,
/// default-sigmoid routed MoE + ungated shared expert (`ffn_*_shexp`), optional `output.weight`
/// fallback, and skipped trailing NextN/MTP blocks. `llama.cpp: src/models/glm-dsa.cpp`.
pub const GLM_DSA: &str = "glm-dsa";
/// Z.ai GLM-5.3-Flash / GLM-5.4 (`glm5-next`): hybrid KDA recurrent layers (`ssm_f_a`/`f_b`,
/// `ssm_g_a`/`g_b`, optional `kda.gate_lower_bound`) interleaved with nope-only absorbed MLA layers
/// carrying a pooled-key DSA indexer (`kpool`), 4-stream Sinkhorn mHC (`hc_attn_*`/`hc_ffn_*` +
/// mean head collapse), leading dense blocks, clamped SwiGLU + sigmoid MoE + ungated shared
/// expert, and skipped trailing NextN blocks. `llama.cpp: src/models/glm5-next.cpp`.
pub const GLM5_NEXT: &str = "glm5-next";
/// Mistral Large 4 (`mistral-large4`): absorbed MLA with direct `attn_q` (no `q_lora_rank`),
/// per-head position-dependent SSMax scaling (`attn_ssmax`, `indexer.ssmax` before ReLU) via
/// `Op::Ssmax`, LayerNorm indexer Q (`attention.layer_norm_epsilon`) with NORM RoPE,
/// per-layer `attention.rope_pattern` (NoPE layers zero-pad the rope tail), cross-layer
/// `attention.kv_source_map`, `attention.indexer.types` (`full` vs `shared`), learned
/// `rope_freqs.weight` combined with YaRN (raw `yarn_log_multiplier`), plain
/// `1/sqrt(key_length_mla)` score scale, required `expert_gating_func` and `output.weight`,
/// `final_logit_softcapping`, and no `exp_probs_b`. `llama.cpp: src/models/mistral-large4.cpp`.
pub const MISTRAL_LARGE4: &str = "mistral-large4";
/// NVIDIA Nemotron-H (`nemotron_h`): hybrid sequential Mamba-2 + NoPE GQA attention + ungated
/// ReLU² dense (or MoE) FFN trunk, with single-sublayer pre-RMSNorm blocks, optional `attn_output`,
/// `ssm_conv1d`, and dense `ffn_up`/`ffn_down` biases, optional `output.weight` tied to embeddings,
/// and inline NextN/MTP blocks skipped in the trunk pass. Runs on CPU, Vulkan, and Metal.
/// `llama.cpp: src/models/nemotron-h.cpp`.
pub const NEMOTRON_H: &str = "nemotron_h";
/// NVIDIA Nemotron-3 / Nemotron-H MoE (`nemotron_h_moe`): the [`NEMOTRON_H`] trunk with sigmoid
/// MoE FFN layers (required `exp_probs_b.bias`, optional `moe_latent_size` with
/// `ffn_latent_down`/`ffn_latent_up`, and ungated ReLU² shared expert) and skipped trailing MTP
/// blocks. Runs on CPU, Vulkan, and Metal. `llama.cpp: src/models/nemotron-h-moe.cpp`.
pub const NEMOTRON_H_MOE: &str = "nemotron_h_moe";
/// TII Falcon-H1 (`falcon-h1`): every trunk block runs parallel Mamba-2 SSM + NEOX-RoPE GQA
/// attention sharing one `attn_norm` input and summed into the residual before `blk.{l}.ffn_norm`
/// (no `.weight` suffix) and parallel SiLU SwiGLU FFN, with optional `ssm_norm.weight`,
/// `ssm_conv1d.bias`, Q/K/V and FFN biases, unused optional `attn_output.bias` /
/// `rope_freqs.weight`, and optional `output.weight` tied to `token_embd.weight` when absent.
/// Runs on CPU, Vulkan, and Metal. `llama.cpp: src/models/falcon-h1.cpp`.
pub const FALCON_H1: &str = "falcon-h1";
/// IBM Granite Hybrid (`granitehybrid`, e.g. Granite 4.0 H Micro / Tiny / Small): sequential
/// Mamba-2 layers (`attention.head_count_kv[il] == 0`) interleaved with NORM-RoPE (or NoPE when
/// `rope.scaling.finetuned = false`) GQA attention layers with optional Q/K/V and `attn_output`
/// biases and optional `rope_freqs.weight`, dense SiLU FFN (optional biases) or softmax-gated
/// top-k-renormalized MoE (optional `ffn_gate_exps.weight` -> ungated SiLU when absent) plus
/// optional plain-summed shared SwiGLU expert, Granite's four scale factors (`embedding_scale`,
/// `residual_scale`, `attention.scale`, `logit_scale`), and optional `output.weight` tied to
/// `token_embd.weight` when absent. Runs on CPU, Vulkan, and Metal.
/// `llama.cpp: src/models/granite-hybrid.cpp`.
pub const GRANITE_HYBRID: &str = "granitehybrid";
/// Preferred Networks PLaMo-2 (`plamo2`): sequential Mamba-2 layers (`attention.head_count_kv[il]
/// == 0`, `ssm.group_count == 0`, `ssm_in` interleaving `(z, x)` per head, `ssm_conv1d` over `x`
/// only, `ssm_x` projecting to RMS-normed `(B, C, dt)` with `dt_dim = max(64, n_embd / 16)`,
/// `ssm_dt` + `ssm_dt.bias`, scalar `ssm_a`/`ssm_d`, `silu(z) * y` gating) interleaved with GQA
/// attention layers (`attn_qkv.weight`, per-head `[head_dim, n_head]` / `[head_dim, n_kv]`
/// pre-RoPE QK RMSNorm, and NEOX RoPE), sandwich norms `post_attention_norm` and `post_ffw_norm`
/// (no `.weight` suffix), fused `ffn_up.weight` (`[n_embd, 2*n_ff]`) SwiGLU FFN without
/// `ffn_gate.weight`, and optional `output.weight` tied to `token_embd.weight` when absent.
/// Runs on CPU, Vulkan, and Metal. `llama.cpp: src/models/plamo2.cpp`.
pub const PLAMO2: &str = "plamo2";
/// Cohere 2 (`cohere2`, e.g. Command A / Aya Expanse): parallel attention + SwiGLU FFN sharing one
/// `attn_norm` (`hidden = ffn(norm(hidden)) + hidden + attn(norm(hidden))`, no `ffn_norm`),
/// mean-centered LayerNorm (`Op::LayerNorm` with zero bias and `attention.layer_norm_epsilon`),
/// sliding-window attention pattern (default period 4, `dense_first = false`: SWA layers use
/// NORM RoPE at global `rope.freq_base`, full layers are NoPE), required `logit_scale`
/// multiplier on output logits, and output tied to `token_embd.weight`. Runs on CPU, Vulkan, and
/// Metal. `llama.cpp: src/models/cohere2.cpp`.
pub const COHERE2: &str = "cohere2";
/// Cohere 2 MoE (`cohere2moe`, e.g. Tiny Aya / Command A Vision): the [`COHERE2`] parallel
/// attention + FFN block with `dense_first = true` SWA pattern (default period 4; leading dense
/// prefix `leading_dense_block_count` keeps RoPE even on non-SWA layers), dual norm selection
/// (`attention.layer_norm_rms_epsilon` when non-zero -> RMSNorm, else `attention.layer_norm_epsilon`
/// -> mean-centered LayerNorm), leading dense SiLU blocks + routed MoE (`expert_gating_func`
/// defaulting to sigmoid, optional `expert_weights_norm` / `expert_weights_scale`, split or fused
/// `ffn_gate_up_exps`, optional ungated shared expert averaged as `0.5 * (moe + shexp)`),
/// optional `output.weight` fallback, and skipped trailing NextN/MTP blocks. Runs on CPU, Vulkan,
/// and Metal. `llama.cpp: src/models/cohere2moe.cpp`.
pub const COHERE2MOE: &str = "cohere2moe";
/// Ant Group / InclusionAI Ling 2.0 & Ring 2.0 (`bailingmoe2`): GQA attention with fused
/// on-disk `attn_qkv.weight` (`{n_embd, n_embd + 2 * n_embd_gqa}`), per-head pre-RoPE Q/K
/// RMSNorm (`attn_q_norm`, `attn_k_norm`), NEOX RoPE, optional leading dense SiLU blocks
/// (`leading_dense_block_count`), routed MoE (`expert_gating_func` required, optional
/// `exp_probs_b.bias`, `expert_weights_norm`, `expert_weights_scale`) summed with an ungated
/// shared SwiGLU expert (`expert_shared_count`, optional `expert_shared_feed_forward_length`),
/// required `output.weight`, and skipped trailing NextN/MTP blocks (`nextn_predict_layers`).
/// Runs on CPU, Vulkan, and Metal. `llama.cpp: src/models/bailingmoe2.cpp`.
pub const BAILINGMOE2: &str = "bailingmoe2";
/// Ant Group / InclusionAI Ling 3.0 (`bailingmoe3`): hybrid KDA recurrent layers
/// (`attention.head_count_kv[il] == 0`, full-rank `ssm_f_a` and `ssm_g_a` without `ssm_f_b`/
/// `ssm_g_b`, positive `exp(A_log)` in `ssm_a`, `kda.safe_gate`, negative `kda.gate_lower_bound`)
/// interleaved with NORM-RoPE absorbed MLA layers (optional `q_lora_rank`, head-wise sigmoid
/// `attn_gate` `[n_embd, n_head]`, `1 / sqrt(key_length_mla)` score scale), optional
/// `rope.dimension_sections` M-RoPE, required `leading_dense_block_count` + routed MoE
/// (`expert_gating_func`, `exp_probs_b.bias`, optional `expert_weights_norm` /
/// `expert_weights_scale`) + ungated shared SwiGLU expert (`expert_shared_count`, optional
/// `expert_shared_feed_forward_length`), optional `output.weight` tied to `token_embd.weight`, and
/// skipped trailing NextN/MTP blocks (`nextn_predict_layers`). Runs on CPU, Vulkan, and Metal.
/// `llama.cpp: src/models/bailingmoe3.cpp`.
pub const BAILINGMOE3: &str = "bailingmoe3";
/// RedNote dots.llm1 (`dots1`): GQA/MHA attention (`create_tensor_qkv`, sizing K/V projections by
/// `n_embd_head_k * n_head`, so `head_count_kv == head_count`), per-head pre-RoPE Q/K RMSNorm
/// (`attn_q_norm`, `attn_k_norm`), full-head NEOX RoPE (`rope_dim == head_dim`), optional
/// leading dense SiLU blocks (`leading_dense_block_count`), routed MoE (optional
/// `exp_probs_b.bias`, `expert_gating_func`, `expert_weights_norm`, `expert_weights_scale`)
/// summed with an ungated shared SwiGLU expert (`expert_shared_count * expert_feed_forward_length`),
/// and required `output.weight`. Runs on CPU, Vulkan, and Metal. `llama.cpp: src/models/dots1.cpp`.
pub const DOTS1: &str = "dots1";
/// RedNote dots3note (`dots3note`): absorbed MLA with per-layer SWA MLA geometry
/// (`attention.kv_lora_rank_swa`, `attention.key_length_mla_swa`,
/// `attention.value_length_mla_swa`, `attention.sliding_window`, `attention.sliding_window_pattern`,
/// `rope.freq_base_swa`) and DSA lightning indexer on full-attention layers
/// (`attention.indexer.*`, `attention.indexer.types`, NEOX RoPE, `f_norm_eps = 1e-6`), RMSNorm
/// `attn_k_norm` on the shared `k_pe` before NORM RoPE, `1 / sqrt(key_length_mla)` score scale,
/// head-wise sigmoid `attn_gate` `[n_embd, n_head]` (`Op::HeadGate`), required
/// `leading_dense_block_count` + routed MoE (`expert_gating_func`, `exp_probs_b.bias`, optional
/// `expert_weights_norm` / `expert_weights_scale`) + ungated shared SwiGLU expert
/// (`expert_shared_count * expert_feed_forward_length`), optional `output.weight` tied to
/// `token_embd.weight`, and skipped trailing NextN/MTP blocks (`nextn_predict_layers`). Runs on
/// CPU, Vulkan, and Metal. `llama.cpp: src/models/dots3note.cpp`.
pub const DOTS3NOTE: &str = "dots3note";
/// OpenBMB MiniCPM5 MoE (`minicpm5_moe`): GQA attention with NEOX RoPE (`Config::permute_qk_neox`,
/// no QK-norm) and an elementwise sigmoid gate (`attn_gate.weight` `[n_embd, n_head * head_dim]`)
/// applied to the attention output before `attn_output.weight`, required `leading_dense_block_count`
/// and routed MoE (`exp_probs_b.bias`, default-sigmoid `expert_gating_func`, required
/// `expert_weights_norm` and `expert_weights_scale`) summed with an ungated shared SwiGLU expert
/// (`expert_shared_count * expert_feed_forward_length`), and optional `output.weight` tied to
/// `token_embd.weight` when absent. Runs on CPU, Vulkan, and Metal.
/// `llama.cpp: src/models/minicpm5-moe.cpp`.
pub const MINICPM5_MOE: &str = "minicpm5_moe";
/// Arcee AFMoE (`afmoe`): `sqrt(n_embd)` embedding scaling, per-head pre-RoPE QK RMSNorm, SWA
/// pattern (`dense_first = false`, default period 4, optional `attention.sliding_window` and
/// `rope.freq_base_swa`) with hardcoded `no_rope_step = 4` NoPE layers (still QK-normed),
/// elementwise sigmoid `attn_gate` (`[n_embd, n_head * head_dim]`) before `attn_output.weight`,
/// sandwich norms (`post_attention_norm`, `post_ffw_norm`), optional `leading_dense_block_count`
/// and routed MoE (`exp_probs_b.bias`, default-sigmoid `expert_gating_func`, optional
/// `expert_weights_norm`/`expert_weights_scale`) summed with an ungated shared SwiGLU expert
/// (`expert_shared_count * expert_feed_forward_length`), and optional `output.weight`. Runs on
/// CPU, Vulkan, and Metal. `llama.cpp: src/models/afmoe.cpp`.
pub const AFMOE: &str = "afmoe";
/// JetBrains Mellum (`mellum`): GQA with per-head pre-RoPE QK RMSNorm (`attn_q_norm` /
/// `attn_k_norm`), full-head NEOX RoPE (`head_dim == rope_dim`, optional `attention.sliding_window`
/// with `dense_first = false` default period 4 and `rope.freq_base_swa` defaulting to
/// `rope.freq_base`), fused or split QKV with optional Q/K/V biases, routed MoE (`expert_count`,
/// `expert_used_count`, `expert_feed_forward_length`, optional `expert_weights_norm` defaulting to
/// `true`, optional `expert_gating_func` defaulting to softmax, no `exp_probs_b.bias`, no shared
/// expert), required `output.weight`, and skipped trailing NextN blocks (`nextn_predict_layers`).
/// Runs on CPU, Vulkan, and Metal. `llama.cpp: src/models/mellum.cpp`.
pub const MELLUM: &str = "mellum";
/// Swiss AI Apertus (`apertus`): GQA with per-head pre-RoPE Q/K RMSNorm (`attn_q_norm` /
/// `attn_k_norm`), full-head NEOX RoPE (`head_dim == rope_dim`, optional `rope_freqs.weight`
/// divisors), fused or split QKV with optional Q/K/V biases and optional `attn_output.bias`,
/// ungated FFN (`ffn_up` -> `Op::Xielu` with per-layer `xielu.alpha_n`/`alpha_p`/`beta`/`eps`
/// -> `ffn_down`), and required `output.weight`. Runs on CPU, Vulkan, and Metal.
/// `llama.cpp: src/models/apertus.cpp`.
pub const APERTUS: &str = "apertus";
/// Nomic BERT (`nomic-bert`): non-causal bidirectional embedding encoder with `token_embd_norm`
/// (and optional row-0 `token_types.weight`), full-head or partial NEOX RoPE, fused or split QKV
/// with optional Q/K/V biases and optional `attn_output.bias`, post-attention and post-FFN
/// LayerNorm (`attn_output_norm`, `layer_output_norm`), SwiGLU FFN (`ffn_gate`, `ffn_up`,
/// `ffn_down`), and no LM head (`output.weight` / `output_norm.weight` absent). Runs on CPU,
/// Vulkan, and Metal. `llama.cpp: src/models/nomic-bert.cpp`.
pub const NOMIC_BERT: &str = "nomic-bert";
/// Nomic BERT MoE (`nomic-bert-moe`): [`NOMIC_BERT`] with interleaved ungated GELU dense FFN
/// (`ffn_up` + optional bias -> `Op::Gelu` -> `ffn_down` + optional bias) and ungated GELU
/// softmax-routed MoE (`il % moe_every_n_layers == 1`, `ffn_up_exps` `[ne, n_ff, n_expert]`,
/// `ffn_down_exps`, `norm_w = false`). Runs on CPU, Vulkan, and Metal.
/// `llama.cpp: src/models/nomic-bert-moe.cpp`.
pub const NOMIC_BERT_MOE: &str = "nomic-bert-moe";
/// Gemma Embedding (`gemma-embedding`, e.g. EmbeddingGemma-300M): Gemma 3 bidirectional encoder
/// (`LLAMA_SWA_TYPE_SYMMETRIC` with `causal_attn = false`, `attention_scale = 1 / sqrt(head_dim)`,
/// pre-RoPE Q/K RMSNorm + NEOX RoPE, dual RoPE base `rope.freq_base_swa`, GeGLU FFN, sandwich
/// norms), optional `dense_2.weight` / `dense_3.weight` post-pooling projection layers, and no
/// LM head. Runs on CPU, Vulkan, and Metal. `llama.cpp: src/models/gemma-embedding.cpp`.
pub const GEMMA_EMBEDDING: &str = "gemma-embedding";
/// Gemma Embedding 2 (`gemma-embedding2`): Gemma 4 bidirectional encoder
/// (`LLAMA_SWA_TYPE_SYMMETRIC` with `causal_attn = false`, `attention_scale = 1.0`, weightless
/// per-head V-norm, heterogeneous SWA head/RoPE dims, sandwich norms, GeGLU FFN, per-layer
/// residual projections without `per_layer_token_embd`, `blk.*.layer_output_scale.weight`), and
/// required `output.weight` projecting `[n_embd, n_embd_out]`. Runs on CPU, Vulkan, and Metal.
/// `llama.cpp: src/models/gemma-embedding2.cpp`.
pub const GEMMA_EMBEDDING2: &str = "gemma-embedding2";
/// Llama Embed (`llama-embed`): Llama-family embedding-only encoder (`llama_model_llama::graph<true>`
/// without `t_logits`), supporting either causal (`attention.causal = true` / omitted) or
/// bidirectional non-causal (`attention.causal = false`) attention, optional fused or split QKV
/// with optional biases, optional `attn_output.bias` / `ffn_*.bias` / `rope_freqs.weight`, and
/// unused optional `output.weight`. Runs on CPU, Vulkan, and Metal.
/// `llama.cpp: src/models/llama-embed.cpp`.
pub const LLAMA_EMBED: &str = "llama-embed";
/// Dream (`dream`, e.g. Dream-7B): bidirectional non-causal Qwen2-backbone text diffusion
/// (`causal_attn = false`, NEOX RoPE, no QK-norm, optional QKV biases, SwiGLU dense FFN,
/// optional `output.weight` falling back to `token_embd.weight`, shifted logits predicting token
/// `i` from position `i - 1`). Runs on CPU, Vulkan, and Metal. `llama.cpp: src/models/dream.cpp`.
pub const DREAM: &str = "dream";
/// LLaDA (`llada`, e.g. LLaDA-8B): bidirectional non-causal Llama-backbone text diffusion
/// (`causal_attn = false`, NORM/interleaved RoPE, no QK-norm, optional QKV biases, SwiGLU dense
/// FFN, optional `output.weight` falling back to `token_embd.weight`, unshifted logits). Runs on
/// CPU, Vulkan, and Metal. `llama.cpp: src/models/llada.cpp`.
pub const LLADA: &str = "llada";
/// LLaDA-MoE (`llada-moe`, e.g. LLaDA-MoE-7B-A1B): bidirectional non-causal MoE text diffusion
/// (`causal_attn = false`, pre-RoPE per-head QK RMSNorm + NEOX RoPE via `Op::QkNormRope`,
/// optional QKV biases, required `output.weight`, and softmax-gated routed-only MoE with
/// `norm_w = false` and optional `expert_weights_scale`). Runs on CPU, Vulkan, and Metal.
/// `llama.cpp: src/models/llada-moe.cpp`.
pub const LLADA_MOE: &str = "llada-moe";
/// ModernBERT (`modern-bert`): bidirectional pre-norm LayerNorm encoder (without bias,
/// `token_embd_norm.weight`, optional layer-0 `attn_norm.weight`, `output_norm.weight`), fused
/// `attn_qkv.weight`, alternating global / symmetric-SWA NEOX RoPE attention (`pattern = 3,
/// dense_first = true`, `rope.freq_base_swa`), fused `[ne, 2*n_ff]` `ffn_up.weight` with
/// `hidden_activation` (default `Op::GeluErf`, or `Gelu` / `Silu`), and no LM head. Runs on CPU,
/// Vulkan, and Metal. `llama.cpp: src/models/modern-bert.cpp`.
pub const MODERN_BERT: &str = "modern-bert";
/// JinaBERT v2 (`jina-bert-v2`): post-norm bidirectional ALiBi (`f_max_alibi_bias = 8.0`, NoPE)
/// embedding encoder with `token_types.weight`, `token_embd_norm`, fused or split QKV with
/// optional biases, optional full-projection `attn_q_norm` / `attn_k_norm`, required
/// `attn_output.bias` and `ffn_down.bias`, optional second post-attention residual norm
/// `attn_norm_2`, and three GELU/GeGLU FFN shapes (`ffn_gate` + `ffn_up`, fused `2*n_ff`
/// `ffn_up`, or ungated `n_ff` `ffn_up`). Runs on CPU, Vulkan, and Metal.
/// `llama.cpp: src/models/jina-bert-v2.cpp` + `src/models/bert.cpp`.
pub const JINA_BERT_V2: &str = "jina-bert-v2";
/// JinaBERT v3 (`jina-bert-v3`): post-norm bidirectional NEOX RoPE embedding encoder with
/// optional row-0 `token_types.weight`, `token_embd_norm`, fused or split QKV with optional
/// biases, optional `attn_output.bias`, post-attention and post-FFN LayerNorms, ungated GELU FFN
/// (`ffn_up` + optional bias -> `Op::Gelu` -> `ffn_down` + optional bias), and no LM head. Runs
/// on CPU, Vulkan, and Metal. `llama.cpp: src/models/jina-bert-v3.cpp` + `src/models/bert.cpp`.
pub const JINA_BERT_V3: &str = "jina-bert-v3";
/// EAGLE-3 (`eagle3`): single-layer speculative drafter fusing 3 target-model hidden-state taps
/// (`fc.weight` + optional `enc.output_norm.weight` when `norm_before_fc`) and concatenating
/// RMS-normed token embeddings (`attn_norm`) with RMS-normed fused/recurrent state (`attn_norm_2`)
/// into `[batch, 2 * n_embd]` Q/K/V attention inputs, with NORM RoPE, causal KV cache, SwiGLU FFN,
/// pre-`output_norm` recurrent state `h_next`, optional `output.weight` / `token_embd.weight`
/// (inheriting from target otherwise), and optional `d2t` draft-to-target vocab scatter. Runs on
/// CPU, Vulkan, and Metal (`DrafterCore` sessions currently open on CPU and Vulkan).
/// `llama.cpp: src/models/eagle3.cpp`.
pub const EAGLE3: &str = "eagle3";
/// DFlash (`dflash`): block-diffusion speculative drafter (`VARIANT_DFLASH` + `BACKBONE_BASE`)
/// with target-layer feature fusion (`fc.weight` + `enc.output_norm.weight`) injected into KV
/// caches, bidirectional non-causal (or optional `LLAMA_SWA_TYPE_STANDARD` sliding-window)
/// noise-block attention with pre-RoPE QK-norm + NEOX RoPE (`Op::QkNormRope`, plus optional
/// `attn_sinks`, `attn_post_norm`, `ffn_post_norm`, `layer_output_scale`, `rope_freqs`,
/// `token_embd_norm`, `embedding_scale`, `attention.scale`, `attention.value_scale`,
/// `hidden_act`, shared KV without `attn_v`), optional `token_embd`/`output` sharing, and optional
/// `d2t` draft-to-target vocab scatter. Sub-variants (`dflash2`, `dspark`, `lilicorr`, `dsv4`,
/// `ml4`, `ctx_mix`) are refused. Runs on CPU, Vulkan, and Metal (`DrafterCore` sessions
/// currently open on CPU and Vulkan). `llama.cpp: src/models/dflash.cpp`.
pub const DFLASH: &str = "dflash";
/// Gemma 4 Assistant (`gemma4-assistant`): multi-token speculative drafter sharing the target's
/// KV cache (SWA + full caches, no own `attn_k`/`attn_v`/`attn_k_norm`), projecting
/// `sqrt(n_embd_backbone) * target_embd || h_prev` via `blk.0.nextn.pre_projection.weight`,
/// running heterogeneous SWA/full Q-only QK-norm + NEOX RoPE attention (with `rope_freqs` on full
/// layers), sandwich norms, GeGLU FFN, `layer_output_scale`, `output_norm`, `token_embd`-tied
/// logits, and `nextn.post_projection` recurrent `h_next`. Runs on CPU, Vulkan, and Metal
/// (`DrafterCore` sessions currently open on CPU and Vulkan).
/// `llama.cpp: src/models/gemma4-assistant.cpp`.
pub const GEMMA4_ASSISTANT: &str = "gemma4-assistant";
/// Moshi (`moshi`, e.g. Hibiki): full-duplex speech backbone with RMSNorm, fused or split QKV
/// with optional biases, NORM/interleaved RoPE, all-layer sliding-window attention
/// (`attention.sliding_window`), SwiGLU FFN, and `output.weight` whose head width `n_vocab_out`
/// (`1..=vocab`) pads trailing input-only vocab entries with `-inf`. Runs on CPU, Vulkan, and
/// Metal (EP refused). `llama.cpp: src/models/moshi.cpp`.
pub const MOSHI: &str = "moshi";
/// PocketTTS (`pockettts`): streaming TTS transformer backbone with mean-centered LayerNorm and
/// learned biases (`attn_norm.bias`, `ffn_norm.bias`, `output_norm.bias`,
/// `attention.layer_norm_epsilon`), fused or split QKV with optional biases, NORM/interleaved RoPE,
/// ungated GELU FFN (`Op::Gelu`), and `token_embd.weight`-tied LM head (no `output.weight`).
/// Runs on CPU, Vulkan, and Metal. `llama.cpp: src/models/pockettts.cpp`.
pub const POCKETTTS: &str = "pockettts";
/// Zonos3 TTS backbone (`zonos3`): hybrid gated-DeltaNet (`ssm_conv1d`, `ssm_a`, `ssm_alpha`,
/// `ssm_beta`, `ssm_dt.bias`, `ssm_norm`, `ssm_out`, weightless `1e-6` L2 QK norm) interleaved with
/// NORM-RoPE GQA full-attention layers (weightless `1e-6` QK RMSNorm + per-head `[head_dim, n_head]`
/// `attn_q_norm.weight` scale + per-head sigmoid `attn_gate.weight` `[n_embd, n_head]`), weightless
/// `emb_norm`, cross-layer residual attention routing (`attn_res_score`, `ffn_res_score`,
/// `output_res_score`), leading dense SiLU blocks (`leading_dense_block_count`) + LatentMoE
/// (`ffn_latent_down`, `ffn_latent_up`, `exp_probs_b.bias`, weightless RMSNorm router input,
/// `SoftmaxWeight` top-k-then-softmax gating), and `output` tied to `token_embd.weight`. Runs on
/// CPU, Vulkan, and Metal. `llama.cpp: src/models/zonos3.cpp`.
pub const ZONOS3: &str = "zonos3";
/// Kokoro (`kokoro`): PL-BERT / ALBERT phoneme encoder backbone for Kokoro TTS with bottleneck
/// token/position embeddings (`position_embd.weight` width `n_embd_tok <= n_embd`,
/// `token_embd_norm.{weight,bias}` at `n_embd_tok`, `token_embd_proj.{weight,bias}` projecting
/// `n_embd_tok -> n_embd`), weight-tied `blk.0.*` layers applied `n_layer` times, NoPE
/// bidirectional MHA (`scale = 1 / sqrt(head_dim)`), post-attention and post-FFN LayerNorms,
/// ungated GELU FFN (`Op::Gelu`), and no `output_norm`. Runs on CPU, Vulkan, and Metal.
/// `llama.cpp: src/models/kokoro.cpp`.
pub const KOKORO: &str = "kokoro";

/// True for either BitNet arch string ([`BITNET`] or [`BITNET_B158`]): what the two share (llama
/// skeleton + SubLN, NEOX rope). Their FFN activations differ (`ffn_activation`).
pub fn is_bitnet(arch: &str) -> bool {
    arch == BITNET || arch == BITNET_B158
}

/// The activation of `arch`'s gated FFN, stated for every architecture in [`ALL`]; `None` for one
/// infr does not run, so that a new architecture has no activation until one is written here.
pub(crate) fn ffn_activation(arch: &str) -> Option<Activation> {
    Some(match arch {
        LLAMA | LLAMA4 | QWEN2 | QWEN3 | QWEN3_MOE | QWEN3VL | QWEN3VLMOE | QWEN3TTS | BITNET
        | DEEPSEEK | DEEPSEEK2 | MISTRAL4 | DEEPSEEK32 | DEEPSEEK4 | DEEPSEEK41 | QWEN35
        | QWEN35_MOE | QWEN3NEXT | QWEN4EXP | SMOLLM3 | ERNIE4_5 | ERNIE4_5_MOE | LFM2
        | LFM2MOE | LFM3 | MISTRAL3 | MINIMAX_M2 | SEED_OSS | HUNYUAN_DENSE | HUNYUAN_MOE
        | HUNYUAN_VL | HY_V3 | HY_V4 | HY_V4_FLASH | MIMO2 | STEP35 | GLM_DSA | GLM5_NEXT
        | MISTRAL_LARGE4 | KIMI_LINEAR | FALCON_H1 | GRANITE_HYBRID | PLAMO2 | COHERE2
        | COHERE2MOE | BAILINGMOE2 | BAILINGMOE3 | DOTS1 | DOTS3NOTE | MINICPM5_MOE | AFMOE
        | MELLUM | APERTUS | NOMIC_BERT | LLAMA_EMBED | DREAM | LLADA | LLADA_MOE | EAGLE3
        | DFLASH | QWEN2VL | PADDLEOCR | DEEPSEEK2_OCR | MOSHI | ZONOS3 => Activation::Silu,
        GEMMA3 | GEMMA3N | GEMMA4 | DIFFUSION_GEMMA | NOMIC_BERT_MOE | GEMMA_EMBEDDING
        | GEMMA_EMBEDDING2 | JINA_BERT_V2 | JINA_BERT_V3 | GEMMA4_ASSISTANT | POCKETTTS
        | KOKORO => Activation::Gelu,
        MODERN_BERT => Activation::GeluErf,
        GPT_OSS | MINIMAX_M3 => Activation::SwigluOai,
        BITNET_B158 | NEMOTRON_H | NEMOTRON_H_MOE => Activation::ReluSquared,
        KIMI_K3 | KIMI_K31 => Activation::Situ {
            beta: 1.0,
            linear_beta: 0.0,
        },
        _ => return None,
    })
}

/// What `Config::from_gguf` — the shared TRANSFORMER-skeleton path — accepts, MINUS `QWEN35`
/// (kept as its own match arm since `qwen35` gates a handful of qwen35-only fields — see
/// `Config::from_gguf`). The split is by code path, not FFN sparsity: this list includes the
/// routed-MoE `qwen3moe` (same attention/KV machinery, an expert FFN swapped in).
pub const TRANSFORMER: &[&str] = &[
    LLAMA,
    MISTRAL3,
    LLAMA4,
    QWEN2,
    QWEN3,
    QWEN3_MOE,
    QWEN3VL,
    QWEN3VLMOE,
    QWEN3TTS,
    GEMMA3,
    GEMMA3N,
    GEMMA4,
    DIFFUSION_GEMMA,
    BITNET,
    BITNET_B158,
    DEEPSEEK,
    DEEPSEEK41,
    MISTRAL4,
    SMOLLM3,
    ERNIE4_5,
    ERNIE4_5_MOE,
    LFM2,
    LFM2MOE,
    LFM3,
    GPT_OSS,
    MINIMAX_M2,
    MINIMAX_M3,
    SEED_OSS,
    HUNYUAN_DENSE,
    HUNYUAN_MOE,
    HUNYUAN_VL,
    HY_V3,
    HY_V4,
    HY_V4_FLASH,
    MIMO2,
    STEP35,
    GLM_DSA,
    GLM5_NEXT,
    MISTRAL_LARGE4,
    NEMOTRON_H,
    NEMOTRON_H_MOE,
    FALCON_H1,
    GRANITE_HYBRID,
    PLAMO2,
    COHERE2,
    COHERE2MOE,
    BAILINGMOE2,
    BAILINGMOE3,
    DOTS1,
    DOTS3NOTE,
    MINICPM5_MOE,
    AFMOE,
    MELLUM,
    APERTUS,
    NOMIC_BERT,
    NOMIC_BERT_MOE,
    GEMMA_EMBEDDING,
    GEMMA_EMBEDDING2,
    LLAMA_EMBED,
    MODERN_BERT,
    JINA_BERT_V2,
    JINA_BERT_V3,
    DREAM,
    LLADA,
    LLADA_MOE,
    KIMI_LINEAR,
    KIMI_K3,
    KIMI_K31,
    EAGLE3,
    DFLASH,
    GEMMA4_ASSISTANT,
    QWEN2VL,
    PADDLEOCR,
    DEEPSEEK2_OCR,
    MOSHI,
    POCKETTTS,
    ZONOS3,
    KOKORO,
];

/// The header of the model at `path`, for a peek that only asks what kind of model it is: `None`
/// where infr does not read the file, which loading it reports. A file that cannot be read or is
/// damaged is an error here, so a peek never answers for it.
pub(crate) fn peek_header(path: &std::path::Path) -> infr_gguf::Result<Option<infr_gguf::Gguf>> {
    use infr_gguf::Error;
    match infr_gguf::Gguf::open(path) {
        Ok(g) => Ok(Some(g)),
        Err(Error::Unsupported { .. }) => Ok(None),
        Err(e) => Err(e),
    }
}

/// Cheap header peek: `true` for an embedding-only encoder ([`crate::Config::is_embedding_only`]).
/// A file whose configuration infr does not read is `false`: loading it reports why.
///
/// # Errors
/// When the file cannot be read or is damaged.
pub fn is_embedding_only(path: &std::path::Path) -> infr_gguf::Result<bool> {
    Ok(peek_header(path)?.is_some_and(|g| {
        crate::Config::from_gguf(&g).is_ok_and(|config| config.is_embedding_only())
    }))
}

/// The `general.sampling.*` keys [`SamplingHeader::declared`] holds. llama.cpp also applies
/// `xtc_*`, `mirostat*` and `sequence`; see [`SamplingHeader::unapplied`].
pub const APPLIED_SAMPLING_KEYS: [&str; 6] = [
    "general.sampling.temp",
    "general.sampling.top_k",
    "general.sampling.top_p",
    "general.sampling.min_p",
    "general.sampling.penalty_repeat",
    "general.sampling.penalty_last_n",
];

/// Sampling defaults declared by a GGUF header (or a `generation_config.json` sidecar).
#[derive(Debug, Default, Clone, Copy, PartialEq)]
pub struct DeclaredSampling {
    pub temp: Option<f32>,
    pub top_k: Option<usize>,
    pub top_p: Option<f32>,
    pub min_p: Option<f32>,
    pub repeat_penalty: Option<f32>,
    pub repeat_last_n: Option<usize>,
}

/// What a GGUF's header says about sampling. Empty for a file infr does not read.
#[derive(Debug, Default)]
pub struct SamplingHeader {
    /// `general.architecture`, which picks the architecture-aware sampling defaults.
    pub arch: Option<String>,
    /// The sampler the file itself declares (`general.sampling.*`), which llama.cpp's converter
    /// seeds from the source checkout's `generation_config.json` (and which llama.cpp applies
    /// under any value the user set). Each field is independent; an absent or mistyped one is
    /// `None`. A negative `top_k` is llama.cpp's "keep all" and maps to infr's `0`; a negative
    /// `penalty_last_n` clamps to `0` (`llama_sampler_init_penalties`).
    pub declared: DeclaredSampling,
    /// Every `general.sampling.*` key the file carries that infr does not apply, sorted. A file
    /// that pairs a hot temperature with an unapplied sampler (`xtc_*`, `mirostat*`, `sequence`)
    /// warns with this list.
    pub unapplied: Vec<String>,
}

/// Read [`SamplingHeader`] from the model at `path`: header only, no model load, so `infr
/// run`/`serve` pick their sampling defaults before paying a `SeamModel::load`.
///
/// # Errors
/// When the file cannot be read or is damaged.
pub fn sampling_header(path: &std::path::Path) -> infr_gguf::Result<SamplingHeader> {
    use infr_core::WeightSource;
    let Some(g) = peek_header(path)? else {
        return Ok(SamplingHeader::default());
    };
    let meta = g.metadata();
    let mut unapplied: Vec<String> = meta
        .kv
        .keys()
        .filter(|k| {
            k.starts_with("general.sampling.") && !APPLIED_SAMPLING_KEYS.contains(&k.as_str())
        })
        .cloned()
        .collect();
    unapplied.sort();
    Ok(SamplingHeader {
        arch: meta.str("general.architecture").map(str::to_string),
        declared: declared_sampling(meta),
        unapplied,
    })
}

fn declared_sampling(meta: &infr_core::loader::Metadata) -> DeclaredSampling {
    use infr_core::loader::MetaValue;
    let [temp, top_k, top_p, min_p, penalty_repeat, penalty_last_n] = APPLIED_SAMPLING_KEYS;
    let float = |key| meta.get(key).and_then(MetaValue::as_f64).map(|x| x as f32);
    let top_k = match meta.get(top_k) {
        Some(MetaValue::I64(k)) if *k < 0 => Some(0),
        v => v
            .and_then(MetaValue::as_u64)
            .and_then(|k| usize::try_from(k).ok()),
    };
    // llama.cpp (`llama_sampler_init_penalties`) clamps negative `penalty_last_n` to 0 (disabled).
    let repeat_last_n = match meta.get(penalty_last_n) {
        Some(MetaValue::I64(k)) if *k < 0 => Some(0),
        v => v
            .and_then(MetaValue::as_u64)
            .and_then(|k| usize::try_from(k).ok()),
    };
    DeclaredSampling {
        temp: float(temp),
        top_k,
        top_p: float(top_p),
        min_p: float(min_p),
        repeat_penalty: float(penalty_repeat),
        repeat_last_n,
    }
}

/// Every architecture infr runs, across both paths.
pub const ALL: &[&str] = &[
    LLAMA,
    MISTRAL3,
    LLAMA4,
    QWEN2,
    QWEN3,
    QWEN3_MOE,
    QWEN3VL,
    QWEN3VLMOE,
    QWEN3TTS,
    GEMMA3,
    GEMMA3N,
    GEMMA4,
    DIFFUSION_GEMMA,
    BITNET,
    BITNET_B158,
    DEEPSEEK,
    DEEPSEEK2,
    MISTRAL4,
    DEEPSEEK32,
    DEEPSEEK4,
    DEEPSEEK41,
    QWEN35,
    QWEN35_MOE,
    QWEN3NEXT,
    QWEN4EXP,
    SMOLLM3,
    ERNIE4_5,
    ERNIE4_5_MOE,
    LFM2,
    LFM2MOE,
    LFM3,
    GPT_OSS,
    MINIMAX_M2,
    MINIMAX_M3,
    SEED_OSS,
    HUNYUAN_DENSE,
    HUNYUAN_MOE,
    HUNYUAN_VL,
    HY_V3,
    HY_V4,
    HY_V4_FLASH,
    MIMO2,
    STEP35,
    GLM_DSA,
    GLM5_NEXT,
    MISTRAL_LARGE4,
    NEMOTRON_H,
    NEMOTRON_H_MOE,
    FALCON_H1,
    GRANITE_HYBRID,
    PLAMO2,
    COHERE2,
    COHERE2MOE,
    BAILINGMOE2,
    BAILINGMOE3,
    DOTS1,
    DOTS3NOTE,
    MINICPM5_MOE,
    AFMOE,
    MELLUM,
    APERTUS,
    NOMIC_BERT,
    NOMIC_BERT_MOE,
    GEMMA_EMBEDDING,
    GEMMA_EMBEDDING2,
    LLAMA_EMBED,
    MODERN_BERT,
    JINA_BERT_V2,
    JINA_BERT_V3,
    DREAM,
    LLADA,
    LLADA_MOE,
    KIMI_LINEAR,
    KIMI_K3,
    KIMI_K31,
    EAGLE3,
    DFLASH,
    GEMMA4_ASSISTANT,
    QWEN2VL,
    PADDLEOCR,
    DEEPSEEK2_OCR,
    MOSHI,
    POCKETTTS,
    ZONOS3,
    KOKORO,
];

#[cfg(test)]
#[path = "arch_tests.rs"]
mod tests;
