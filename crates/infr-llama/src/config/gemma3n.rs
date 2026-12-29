//! Google Gemma 3n (`gemma3n`) hardcoded hyperparameters and tensor inventory validation
//! matching `llama.cpp/src/models/gemma3n.cpp` and `llama-hparams.h`.

use super::Config;
use super::dimensions::positive_model_dimension;
use crate::{meta_f64, meta_u64};
use anyhow::{Result, bail};
use infr_core::WeightSource;
use infr_gguf::Gguf;

/// Hardcoded `n_altup` in `llama_hparams` (`llama-hparams.h`).
pub(super) const GEMMA3N_N_ALTUP: usize = 4;
/// Hardcoded `laurel_rank` in `llama_hparams` (`llama-hparams.h`).
pub(super) const GEMMA3N_LAUREL_RANK: usize = 64;
/// Hardcoded `n_embd_altup` (`embedding_length_per_layer_input`) in `llama_hparams`.
pub(super) const GEMMA3N_N_EMBD_ALTUP: usize = 256;
/// Hardcoded `n_layer_kv_from_start` in `gemma3n.cpp::load_arch_hparams`.
pub(super) const GEMMA3N_N_LAYER_KV_FROM_START: usize = 20;
/// Hardcoded `f_final_logit_softcapping` in `llama_hparams` (`llama-hparams.h`).
pub(super) const GEMMA3N_FINAL_SOFTCAP: f32 = 30.0;
/// Hardcoded `n_layer_sparsity` in `llama_model_gemma3n::graph` (`models.h`).
pub(super) const GEMMA3N_N_LAYER_SPARSITY: usize = 10;
/// Hardcoded `f_sparsity_std_mul = normal_dist.icdf(0.95)` (`models.h`).
pub(super) const GEMMA3N_SPARSITY_STD_MUL: f32 = 1.644_853_4;

/// Validate `gemma3n` invariants and required/optional tensor inventory against
/// `llama.cpp/src/models/gemma3n.cpp`.
pub(super) fn gemma3n_checks(g: &Gguf, cfg: &Config) -> Result<()> {
    let arch = crate::arch::GEMMA3N;
    let mk = |k: &str| format!("{arch}.{k}");

    let val_key = mk("attention.value_length");
    if let Some(raw) = meta_u64(g, &val_key)? {
        let v = positive_model_dimension(&val_key, raw)?;
        if v != cfg.head_dim {
            bail!(
                "{val_key} = {v} differs from key width {}: {arch} requires equal key and value head sizes",
                cfg.head_dim
            );
        }
    }

    if let Some(fsc) = meta_f64(g, &mk("final_logit_softcapping"))?
        && fsc as f32 != GEMMA3N_FINAL_SOFTCAP
    {
        bail!(
            "{} = {fsc} differs from llama.cpp's hardcoded {GEMMA3N_FINAL_SOFTCAP}",
            mk("final_logit_softcapping")
        );
    }

    if let Some(ple) = meta_u64(g, &mk("embedding_length_per_layer_input"))?
        && ple as usize != GEMMA3N_N_EMBD_ALTUP
    {
        bail!(
            "{} = {ple} differs from llama.cpp's hardcoded {GEMMA3N_N_EMBD_ALTUP}",
            mk("embedding_length_per_layer_input")
        );
    }

    for l in 0..cfg.n_layer.min(cfg.n_layer_sparsity) {
        let nff = cfg.layer_n_ff(l);
        if nff < 2 {
            bail!(
                "{arch}: layer {l} feed_forward_length = {nff} must be >= 2 for gaussian_topk activation sparsity"
            );
        }
    }

    let present: std::collections::HashSet<&str> =
        g.tensors().iter().map(|t| t.name.as_str()).collect();
    let mut required: Vec<String> = vec![
        "token_embd.weight".into(),
        "output_norm.weight".into(),
        "altup_proj.weight".into(),
        "altup_unembd_proj.weight".into(),
        "per_layer_token_embd.weight".into(),
        "per_layer_model_proj.weight".into(),
        "per_layer_proj_norm.weight".into(),
    ];
    let mut optional: Vec<String> = vec!["output.weight".into()];

    for l in 0..cfg.n_layer {
        let p = |n: &str| format!("blk.{l}.{n}");
        for n in [
            "attn_norm.weight",
            "attn_output.weight",
            "attn_q_norm.weight",
            "attn_k_norm.weight",
            "post_attention_norm.weight",
            "ffn_norm.weight",
            "ffn_gate.weight",
            "ffn_up.weight",
            "ffn_down.weight",
            "post_ffw_norm.weight",
            "inp_gate.weight",
            "proj.weight",
            "post_norm.weight",
            "altup_correct_coef.weight",
            "altup_correct_scale.weight",
            "altup_predict_coef.weight",
            "altup_router.weight",
            "altup_router_norm.weight",
            "laurel_l.weight",
            "laurel_r.weight",
            "laurel_post_norm.weight",
        ] {
            required.push(p(n));
        }

        let qkv_name = p("attn_qkv.weight");
        let q_name = p("attn_q.weight");
        let k_name = p("attn_k.weight");
        let v_name = p("attn_v.weight");
        let has_qkv = present.contains(qkv_name.as_str());
        let has_split = present.contains(q_name.as_str())
            || present.contains(k_name.as_str())
            || present.contains(v_name.as_str());
        if has_qkv && has_split {
            bail!(
                "{arch}: {qkv_name} cannot appear beside split {q_name}/{k_name}/{v_name} on layer {l}"
            );
        }
        if has_qkv {
            required.push(qkv_name);
        } else {
            required.push(q_name);
            required.push(k_name);
            required.push(v_name);
        }

        let qkv_bias = p("attn_qkv.bias");
        if present.contains(qkv_bias.as_str()) {
            bail!("{arch}: {qkv_bias} (fused QKV bias) is not supported");
        }
        let _ = &mut optional;
    }

    if let Some(missing) = required.iter().find(|n| !present.contains(n.as_str())) {
        bail!("{arch}: {missing} is missing");
    }

    let known: std::collections::HashSet<&str> = required
        .iter()
        .chain(optional.iter())
        .map(String::as_str)
        .collect();
    let mut extra: Vec<&str> = present
        .iter()
        .copied()
        .filter(|n| !known.contains(n) && !n.ends_with(".scale") && !n.ends_with(".input_scale"))
        .collect();
    extra.sort_unstable();
    if let Some(first) = extra.first() {
        bail!(
            "{arch}: {first} is not a tensor this layer layout uses ({} unexpected)",
            extra.len()
        );
    }

    Ok(())
}
