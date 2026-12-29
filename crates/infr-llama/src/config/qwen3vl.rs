//! Qwen3-VL (`qwen3vl` and `qwen3vlmoe`): metadata invariants and tensor inventory validation
//! matching `llama.cpp/src/models/qwen3vl.cpp` and `src/models/qwen3vlmoe.cpp`.

use super::Config;
use crate::{meta_bool, meta_f64, meta_u64};
use anyhow::{Result, bail};
use infr_core::WeightSource;
use infr_gguf::Gguf;

/// Validate `qwen3vl`, `qwen3vlmoe`, and `qwen3tts` metadata invariants and tensor inventories
/// against `llama.cpp`'s `qwen3vl.cpp`, `qwen3vlmoe.cpp`, and `qwen3tts.cpp`.
pub(super) fn qwen3vl_checks(g: &Gguf, cfg: &Config) -> Result<()> {
    let is_moe = cfg.moe.is_some();
    let arch = if cfg.qwen3tts {
        crate::arch::QWEN3TTS
    } else if is_moe {
        crate::arch::QWEN3VLMOE
    } else {
        crate::arch::QWEN3VL
    };
    let mk = |k: &str| format!("{arch}.{k}");

    let causal = mk("attention.causal");
    if meta_bool(g, &causal)? == Some(false) {
        bail!("{causal} = false (a non-causal {arch} model) is not supported");
    }

    let val_key = mk("attention.value_length");
    match meta_u64(g, &val_key)? {
        Some(v) if v != cfg.head_dim as u64 => bail!(
            "{val_key} = {v} differs from key width {}: {arch} requires equal Q/K/V head dims",
            cfg.head_dim
        ),
        None if cfg.head_dim * cfg.n_head != cfg.n_embd => bail!(
            "{val_key} is absent while attention.key_length ({}) != embedding_length / head_count ({}): \
             {arch} requires equal Q/K/V head dims",
            cfg.head_dim,
            cfg.n_embd / cfg.n_head
        ),
        _ => {}
    }

    if cfg.rope_dim != cfg.head_dim {
        bail!(
            "{}: {} ({}) must equal head_dim ({})",
            arch,
            mk("rope.dimension_count"),
            cfg.rope_dim,
            cfg.head_dim
        );
    }

    if let Some(mc) = cfg.moe {
        let grp_key = mk("expert_group_count");
        if let Some(n) = meta_u64(g, &grp_key)?.filter(|&n| n > 1) {
            bail!("{grp_key} = {n}: group-limited routing is not supported on {arch}");
        }
        let gf_key = mk("expert_gating_func");
        if let Some(gf) = meta_u64(g, &gf_key)?.filter(|&gf| gf != 1) {
            bail!("{gf_key} = {gf}: only softmax gating (1) is supported on {arch}");
        }
        let wn_key = mk("expert_weights_norm");
        if meta_bool(g, &wn_key)? == Some(false) {
            bail!("{wn_key} = false: {arch} always renormalizes selected top-k expert weights");
        }
        let ws_key = mk("expert_weights_scale");
        if let Some(s) = meta_f64(g, &ws_key)?.filter(|&s| s != 0.0 && s != 1.0) {
            bail!("{ws_key} = {s}: non-unit expert_weights_scale is not supported on {arch}");
        }
        if mc.n_ff_exp == 0 {
            bail!(
                "{arch}: {} must be positive",
                mk("expert_feed_forward_length")
            );
        }
    } else {
        let exp_key = mk("expert_count");
        if let Some(n) = meta_u64(g, &exp_key)?.filter(|&n| n != 0) {
            if cfg.qwen3tts {
                bail!("{exp_key} = {n}: {arch} is dense-only");
            }
            bail!(
                "{exp_key} = {n}: {arch} is dense-only (use arch={})",
                crate::arch::QWEN3VLMOE
            );
        }
        if cfg.n_ff == 0 {
            bail!("{arch}: {} must be positive", mk("feed_forward_length"));
        }
    }

    let present: std::collections::HashSet<&str> =
        g.tensors().iter().map(|t| t.name.as_str()).collect();
    if !is_moe && let Some(t) = g.tensors().iter().find(|t| t.name == "output.weight") {
        let rows = t.shape.get(1).copied().unwrap_or(1);
        if t.shape.contains(&0) || rows == 0 || rows > cfg.vocab {
            bail!(
                "{arch}: tensor 'output.weight' has invalid head size {rows} (vocab size {})",
                cfg.vocab
            );
        }
    }
    if cfg.qwen3tts && !present.contains("output.weight") && cfg.vocab < 3072 {
        bail!(
            "{arch}: tensor 'output.weight' is absent and default head size 3072 exceeds vocab size {}",
            cfg.vocab
        );
    }
    let mut required: Vec<String> = vec!["token_embd.weight".into(), "output_norm.weight".into()];
    let optional: Vec<String> = vec!["output.weight".into()];

    for l in 0..cfg.n_layer {
        let p = |n: &str| format!("blk.{l}.{n}");
        for n in [
            "attn_norm.weight",
            "attn_output.weight",
            "attn_q_norm.weight",
            "attn_k_norm.weight",
            "ffn_norm.weight",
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
            required.extend([q_name, k_name, v_name]);
        }

        if cfg.qkv_bias {
            for n in ["attn_q.bias", "attn_k.bias", "attn_v.bias"] {
                required.push(p(n));
            }
        }

        if is_moe {
            for n in [
                "ffn_gate_inp.weight",
                "ffn_gate_exps.weight",
                "ffn_up_exps.weight",
                "ffn_down_exps.weight",
            ] {
                required.push(p(n));
            }
        } else {
            for n in ["ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"] {
                required.push(p(n));
            }
        }
    }

    if let Some(missing) = required.iter().find(|n| !present.contains(n.as_str())) {
        bail!("{arch}: {missing} is missing");
    }

    let known: std::collections::HashSet<&str> = required
        .iter()
        .chain(&optional)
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
            "{arch}: {first} is not a tensor this layer layout uses ({} unexpected) — \
             llama.cpp refuses such a file too",
            extra.len()
        );
    }

    Ok(())
}
