//! What a file may carry that llama.cpp applies and infr does not, refused by name.

use super::qwen35::{imrope_unrotated_pair, qwen35_rope_sections};
use super::vlm_ocr::{mrope_unrotated_pair, parse_mrope_sections};
use crate::{meta_f64, meta_u64, meta_value_kind};
use anyhow::{Result, bail};
use infr_core::WeightSource;
use infr_core::loader::MetaValue;
use infr_gguf::Gguf;

/// The archs whose llama.cpp builder loads q/k/v through `create_tensor_qkv` and projects them
/// through `build_qkv` on the attention path infr runs for them: the loader takes
/// `attn_q.bias` / `attn_k.bias` / `attn_v.bias` as optional, and `build_qkv` adds each one the
/// file carries, whatever the arch. Qwen2/2.5 are the files that ship them.
const QKV_BIAS_ARCHS: [&str; 50] = [
    crate::arch::LLAMA,
    crate::arch::MISTRAL3,
    crate::arch::LLAMA4,
    crate::arch::QWEN2,
    crate::arch::QWEN2VL,
    crate::arch::QWEN3,
    crate::arch::QWEN3_MOE,
    crate::arch::QWEN3VL,
    crate::arch::QWEN3VLMOE,
    crate::arch::QWEN3TTS,
    crate::arch::GEMMA3,
    crate::arch::DEEPSEEK,
    crate::arch::DEEPSEEK2_OCR,
    crate::arch::SMOLLM3,
    crate::arch::ERNIE4_5,
    crate::arch::PADDLEOCR,
    crate::arch::ERNIE4_5_MOE,
    crate::arch::LFM2,
    crate::arch::LFM2MOE,
    crate::arch::GPT_OSS,
    crate::arch::MINIMAX_M2,
    crate::arch::MINIMAX_M3,
    crate::arch::SEED_OSS,
    crate::arch::HUNYUAN_DENSE,
    crate::arch::HUNYUAN_MOE,
    crate::arch::HUNYUAN_VL,
    crate::arch::HY_V3,
    crate::arch::MIMO2,
    crate::arch::STEP35,
    crate::arch::NEMOTRON_H,
    crate::arch::NEMOTRON_H_MOE,
    crate::arch::FALCON_H1,
    crate::arch::GRANITE_HYBRID,
    crate::arch::COHERE2,
    crate::arch::COHERE2MOE,
    crate::arch::DOTS1,
    crate::arch::MINICPM5_MOE,
    crate::arch::AFMOE,
    crate::arch::MELLUM,
    crate::arch::APERTUS,
    crate::arch::NOMIC_BERT,
    crate::arch::NOMIC_BERT_MOE,
    crate::arch::GEMMA_EMBEDDING,
    crate::arch::LLAMA_EMBED,
    crate::arch::JINA_BERT_V2,
    crate::arch::JINA_BERT_V3,
    crate::arch::DREAM,
    crate::arch::LLADA,
    crate::arch::LLADA_MOE,
    crate::arch::KOKORO,
];

pub(super) fn attn_output_biases(g: &Gguf, arch: &str, n_layer: usize) -> Result<bool> {
    use crate::arch;
    if arch == arch::GPT_OSS {
        // gpt-oss requires one on every layer (`gpt_oss_tensors` names a missing one).
        return Ok(true);
    }
    if arch != arch::MISTRAL3 {
        return Ok(false);
    }
    let has = |l: usize| {
        g.tensors()
            .iter()
            .any(|t| t.name == format!("blk.{l}.attn_output.bias"))
    };
    let present: Vec<usize> = (0..n_layer).filter(|&l| has(l)).collect();
    if present.is_empty() {
        return Ok(false);
    }
    let missing: Vec<usize> = (0..n_layer).filter(|&l| !has(l)).collect();
    if let Some(l) = missing.first() {
        bail!(
            "blk.{l}.attn_output.bias is missing while blk.{}.attn_output.bias is present: infr \
             adds the attention output bias only when every layer carries one ({} of {} found)",
            present[0],
            present.len(),
            n_layer
        );
    }
    Ok(true)
}

/// Whether this file's attention layers carry q/k/v projection biases that infr must add
/// (`Config::qkv_bias`). For a [`QKV_BIAS_ARCHS`] arch that is decided by the tensors, as the
/// reference decides it: all three on every layer turns the bias path on, none leaves it off, and
/// anything in between — which the reference would apply bias by bias and layer by layer, and
/// infr's single flag cannot — is refused naming the first missing tensor. qwen35/qwen35moe also
/// build through `build_qkv`, but infr's gated-Q attention takes no bias, so a file carrying one
/// is refused. The other archs' builders never load these tensors, so they are left unread as the
/// reference leaves them.
pub(super) fn qkv_projection_biases(
    g: &Gguf,
    arch: &str,
    n_layer: usize,
    attn_mask: Option<&[bool]>,
) -> Result<bool> {
    const BIASES: [&str; 3] = ["attn_q.bias", "attn_k.bias", "attn_v.bias"];
    let names: std::collections::HashSet<&str> =
        g.tensors().iter().map(|t| t.name.as_str()).collect();
    if matches!(
        arch,
        crate::arch::NOMIC_BERT
            | crate::arch::NOMIC_BERT_MOE
            | crate::arch::GEMMA_EMBEDDING
            | crate::arch::LLAMA_EMBED
            | crate::arch::JINA_BERT_V2
            | crate::arch::JINA_BERT_V3
            | crate::arch::DREAM
            | crate::arch::LLADA
            | crate::arch::LLADA_MOE
            | crate::arch::MOSHI
            | crate::arch::POCKETTTS
            | crate::arch::KOKORO
    ) {
        let mut any_qkv_b = Vec::new();
        let mut missing_qkv_b = Vec::new();
        let mut any_split = Vec::new();
        let mut missing_split = Vec::new();
        let check_layers = if arch == crate::arch::KOKORO {
            1
        } else {
            n_layer
        };
        for l in 0..check_layers {
            let qkv_b = format!("blk.{l}.attn_qkv.bias");
            let has_qkv = names.contains(qkv_b.as_str());
            let split_names = BIASES.map(|b| format!("blk.{l}.{b}"));
            let split_present: Vec<_> = split_names
                .iter()
                .filter(|n| names.contains(n.as_str()))
                .cloned()
                .collect();
            if has_qkv && !split_present.is_empty() {
                bail!(
                    "{qkv_b} cannot appear beside split {} on layer {l}",
                    split_present[0]
                );
            }
            if has_qkv {
                any_qkv_b.push(qkv_b);
            } else {
                missing_qkv_b.push(qkv_b);
            }
            for s in split_names {
                if names.contains(s.as_str()) {
                    any_split.push(s);
                } else {
                    missing_split.push(s);
                }
            }
        }
        if !any_qkv_b.is_empty() && !any_split.is_empty() {
            bail!(
                "{} cannot be mixed with {} across layers",
                any_qkv_b[0],
                any_split[0]
            );
        }
        if !any_qkv_b.is_empty() {
            if let Some(first) = missing_qkv_b.first() {
                bail!(
                    "{first} is missing while {} is present: infr adds qkv biases only when every layer carries one ({} of {} found)",
                    any_qkv_b[0],
                    any_qkv_b.len(),
                    n_layer
                );
            }
            return Ok(true);
        }
        if !any_split.is_empty() {
            if let Some(first) = missing_split.first() {
                bail!(
                    "{first} is missing while {} is present: infr adds q/k/v projection biases only when every layer carries all three ({} of {} found)",
                    any_split[0],
                    any_split.len(),
                    any_split.len() + missing_split.len()
                );
            }
            return Ok(true);
        }
        return Ok(false);
    }
    let wanted = (0..n_layer)
        .filter(|&l| attn_mask.is_none_or(|m| m.get(l).copied().unwrap_or(false)))
        .flat_map(|l| BIASES.map(|b| format!("blk.{l}.{b}")));
    let (present, missing): (Vec<String>, Vec<String>) =
        wanted.partition(|n| names.contains(n.as_str()));
    if present.is_empty() {
        return Ok(false);
    }
    if !QKV_BIAS_ARCHS.contains(&arch) {
        if matches!(
            arch,
            crate::arch::QWEN35
                | crate::arch::QWEN35_MOE
                | crate::arch::QWEN3NEXT
                | crate::arch::QWEN4EXP
        ) {
            bail!(
                "{}: this {arch} model carries attention projection biases, which llama.cpp \
                 adds and infr's {arch} attention does not",
                present[0]
            );
        }
        return Ok(false);
    }
    if let Some(first) = missing.first() {
        bail!(
            "{first} is missing while {} is present: infr adds q/k/v projection biases only when \
             every layer carries all three ({} of {} found)",
            present[0],
            present.len(),
            present.len() + missing.len()
        );
    }
    Ok(true)
}

/// What `Config::from_gguf` reads of the rope for this file, for [`refuse_unapplied_rope`].
pub(super) struct RopeReads {
    pub(super) deepseek2: bool,
    pub(super) deepseek4: bool,
    pub(super) gemma4: bool,
    pub(super) step35: bool,
    pub(super) qwen35: bool,
    /// The file declares YaRN on an arch that applies it on the generic path (`Yarn::declared`).
    pub(super) yarn: bool,
    /// The file declares `linear` scaling on an arch that applies it (`gemma3_linear_factor`).
    pub(super) linear: bool,
    /// The attention head width, which the YaRN score gain assumes the rope covers.
    pub(super) head_dim: usize,
    /// infr reads `rope.freq_base_swa` (`Config::swa_rope_theta`).
    pub(super) swa_base: bool,
}

/// Refuse a file whose rope differs from plain RoPE in a way llama.cpp applies and infr does not
/// for this arch (docs/config.md): running it would drift from the reference at
/// every position, silently. What llama.cpp reads, and so what is checked here:
///
/// - **A scaling type and factor** (`load_hparams`): an absent `rope.scaling.type` is `linear`;
///   an absent or zero factor (`rope.scaling.factor`, else the older `rope.scale_linear`) is no
///   scaling, as is a factor of 1 and the type `none`. Anything else scales. infr applies it on
///   deepseek2 / mistral4 / deepseek32 and qwen2 / qwen3 / qwen3moe / gpt-oss / mistral3 for
///   `yarn` (the last five through `Yarn::declared`, whose rope must cover the whole head) and on
///   deepseek4 (whose branch above checks the type itself) and for `linear` on gemma3
///   (`gemma3_linear_factor`: its global layers), and nowhere else: `linear` on any other arch and
///   `yarn` on any other arch are refused.
/// - **`longrope`**, and the LongRoPE factor tensors `rope_factors_long` / `rope_factors_short`
///   (`get_rope_factors` hands them to `ggml_rope_ext`), on any arch. A type llama.cpp does not
///   know is refused too, as llama.cpp asserts on one.
/// - **`rope.scaling.attn_factor`** other than 1, which multiplies every rope's cos and sin
///   (`cparams.yarn_attn_factor`). The deepseek2 path and the generic YaRN path apply it;
///   deepseek4's reference does not read it.
/// - **`rope.dimension_count_swa`** other than the rope dimension: `get_rope_params` ropes the
///   sliding-window layers over it, and infr reads it only for gemma4.
/// - **`rope.freq_base_swa`** other than `rope.freq_base` on an arch whose llama.cpp loader reads
///   it (gemma3, gemma4, lfm3, llama4: the chunked layers' base) where infr does not
///   (`Config::swa_rope_theta` reads it for lfm3 and for gemma's sliding-window files).
/// - **qwen35 / qwen35moe `rope.dimension_sections`** that leave a rotary pair to the fourth
///   stream: llama.cpp ropes them as interleaved M-RoPE with the text positions `(p, p, p, 0)`,
///   so such a pair is never rotated, where infr rotates every pair (see
///   [`imrope_unrotated_pair`]). The key itself is required and holds integers, as llama.cpp
///   reads it ([`qwen35_rope_sections`]).
/// - **A `rope.scaling.type` that is not a string**: llama.cpp's typed `get_key` throws on it.
///
/// `rope_freqs.weight` is applied wherever llama.cpp applies it (`Config::rope_freq_factors`), and
/// `rope.scaling.alpha`, which only other archs' loaders read, cannot change these archs' math.
/// The `yarn_*` keys are not checked here: what each path reads of them is `ArchCtx::rope_scaling`'s
/// (the ramp corners and the extrapolation and attention factors of a `mistral4` file, not those
/// of a `deepseek*` one; a `mistral3` file's are checked by `check_mistral3` too).
pub(super) fn refuse_unapplied_rope(
    g: &Gguf,
    arch: &str,
    reads: RopeReads,
    rope_dim: usize,
    rope_theta: f32,
) -> Result<()> {
    let RopeReads {
        deepseek2,
        deepseek4,
        gemma4,
        step35,
        qwen35,
        yarn,
        linear,
        head_dim,
        swa_base,
    } = reads;
    let mk = |k: &str| format!("{arch}.{k}");
    let type_key = mk("rope.scaling.type");
    if let Some(v) = g.metadata().get(&type_key).filter(|v| v.as_str().is_none()) {
        bail!(
            "{type_key} is {}, not a string: llama.cpp refuses a mistyped key",
            meta_value_kind(v)
        );
    }
    if let Some(t) = g.tensors().iter().find(|t| {
        t.name.starts_with("rope_factors_long") || t.name.starts_with("rope_factors_short")
    }) {
        bail!(
            "{}: this {arch} model carries LongRoPE factors (`rope_factors_long` / \
             `rope_factors_short`), which llama.cpp applies to every rope and infr does not yet \
             (docs/config.md)",
            t.name
        );
    }
    if !deepseek4 {
        let declared = g.metadata().get(&type_key).and_then(MetaValue::as_str);
        let ty = declared.unwrap_or("linear");
        if !matches!(ty, "none" | "linear" | "yarn" | "longrope") {
            bail!(
                "{type_key} = {ty:?} is not a rope scaling type llama.cpp knows (none, linear, \
                 yarn, longrope)"
            );
        }
        if ty == "longrope" {
            bail!(
                "{arch}: the file declares rope scaling \"longrope\", which infr does not apply \
                 (docs/config.md)"
            );
        }
        let factor = match meta_f64(g, &mk("rope.scaling.factor"))? {
            Some(f) => Some(f),
            None => meta_f64(g, &mk("rope.scale_linear"))?,
        }
        .filter(|&f| ty != "none" && f != 0.0 && f != 1.0);
        let applied = (deepseek2 && ty == "yarn") || yarn || linear;
        if let Some(factor) = factor.filter(|_| !applied) {
            bail!(
                "{arch}: the file declares rope scaling {ty:?} with factor {factor}, which infr \
                 does not apply to this arch yet (docs/config.md); on plain RoPE its \
                 output would drift from llama.cpp's, so it is refused"
            );
        }
    }
    let ext_key = mk("rope.scaling.yarn_ext_factor");
    if let Some(v) = meta_f64(g, &ext_key)?.filter(|&v| linear && v > 0.0) {
        bail!(
            "{ext_key} = {v} on a {arch} model with `linear` scaling: llama.cpp then ramps the \
             angles and scales their magnitude as YaRN does, which infr applies only to a \
             `yarn` file (docs/config.md)"
        );
    }
    let yarn_attn_key = mk("rope.scaling.yarn_attn_factor");
    if let Some(v) = meta_f64(g, &yarn_attn_key)?.filter(|&v| linear && v != 1.0) {
        bail!(
            "{yarn_attn_key} = {v} on a {arch} model with `linear` scaling: llama.cpp scales \
             every rope's cos and sin by it even without a ramp, which infr applies only to a \
             `yarn` file (docs/config.md)"
        );
    }
    if yarn && rope_dim != head_dim {
        bail!(
            "{arch}: the file declares YaRN with a rope of {rope_dim} dims over heads of \
             {head_dim}; infr applies YaRN's magnitude through the attention score, which is \
             exact only when the rope covers the whole head (docs/config.md)"
        );
    }
    let attn_key = mk("rope.scaling.attn_factor");
    if let Some(v) =
        meta_f64(g, &attn_key)?.filter(|&v| v != 1.0 && !deepseek2 && !deepseek4 && !yarn)
    {
        bail!(
            "{attn_key} = {v}: llama.cpp scales every rope's cos and sin by it, which infr does \
             not apply to {arch} yet (docs/config.md)"
        );
    }
    let swa_key = mk("rope.dimension_count_swa");
    if let Some(v) = meta_u64(g, &swa_key)?.filter(|&v| {
        !gemma4 && arch != crate::arch::GEMMA4_ASSISTANT && !step35 && v != rope_dim as u64
    }) {
        bail!(
            "{swa_key} = {v} differs from the rope dimension {rope_dim}: llama.cpp ropes the \
             sliding-window layers over it, and infr reads it only for gemma4 and step35 \
             (docs/config.md)"
        );
    }
    let reference_reads_swa_base = matches!(
        arch,
        crate::arch::GEMMA3
            | crate::arch::GEMMA3N
            | crate::arch::GEMMA4
            | crate::arch::GEMMA4_ASSISTANT
            | crate::arch::GEMMA_EMBEDDING
            | crate::arch::GEMMA_EMBEDDING2
            | crate::arch::LFM3
            | crate::arch::LLAMA4
            | crate::arch::MIMO2
            | crate::arch::STEP35
            | crate::arch::AFMOE
            | crate::arch::MELLUM
            | crate::arch::DOTS3NOTE
            | crate::arch::MODERN_BERT
    );
    let base_key = mk("rope.freq_base_swa");
    if let Some(v) = meta_f64(g, &base_key)?
        .filter(|&v| reference_reads_swa_base && !swa_base && v as f32 != rope_theta)
    {
        bail!(
            "{base_key} = {v} differs from {} = {rope_theta}: llama.cpp ropes this {arch} \
             model's sliding-window or chunked layers at that base, and infr does not read it \
             (docs/config.md)",
            mk("rope.freq_base")
        );
    }
    if qwen35 {
        let sections = qwen35_rope_sections(g, arch)?;
        if let Some(pair) = imrope_unrotated_pair(sections, rope_dim / 2) {
            bail!(
                "{} = {sections:?} leaves rotary pair {pair} of {} to the fourth M-RoPE stream, \
                 which llama.cpp never rotates for text and infr does (docs/config.md)",
                mk("rope.dimension_sections"),
                rope_dim / 2
            );
        }
    }
    if arch == crate::arch::QWEN2VL || arch == crate::arch::PADDLEOCR {
        let sections = parse_mrope_sections(g, arch, arch == crate::arch::QWEN2VL)?;
        if let Some(pair) = mrope_unrotated_pair(sections, rope_dim / 2) {
            bail!(
                "{} = {sections:?} leaves rotary pair {pair} of {} to the fourth M-RoPE stream \
                 (or all zero active sections), which llama.cpp never rotates for text and infr \
                 does (docs/config.md)",
                mk("rope.dimension_sections"),
                rope_dim / 2
            );
        }
    }
    if arch == crate::arch::HUNYUAN_VL {
        let sections = parse_mrope_sections(g, arch, false)?;
        if sections[0] > 0
            && sections[1] > 0
            && let Some(pair) = mrope_unrotated_pair(sections, rope_dim / 2)
        {
            bail!(
                "{} = {sections:?} leaves rotary pair {pair} of {} to the fourth M-RoPE stream, \
                 which llama.cpp never rotates for text and infr does (docs/config.md)",
                mk("rope.dimension_sections"),
                rope_dim / 2
            );
        }
    }
    Ok(())
}
