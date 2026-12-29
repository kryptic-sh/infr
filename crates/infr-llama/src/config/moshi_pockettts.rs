//! Modern speech / TTS transformer backbones (`moshi`, `pockettts`):
//! metadata invariant and tensor inventory checks matching
//! `llama.cpp/src/models/{moshi,pockettts}.cpp`.

use super::Config;
use crate::{meta_bool, meta_u64};
use anyhow::{Result, bail};
use infr_core::WeightSource;
use infr_gguf::Gguf;

/// Check tensor inventory for `moshi` and `pockettts` against the exact set
/// `load_arch_tensors` expects in `llama.cpp/src/models/{moshi,pockettts}.cpp`.
fn check_moshi_pockettts_tensors(g: &Gguf, cfg: &Config, arch: &str) -> Result<()> {
    let present: std::collections::HashSet<&str> =
        g.tensors().iter().map(|t| t.name.as_str()).collect();
    let mut required: Vec<String> = vec!["token_embd.weight".into(), "output_norm.weight".into()];
    if cfg.moshi {
        required.push("output.weight".into());
    }
    if cfg.pockettts {
        required.push("output_norm.bias".into());
    }

    for l in 0..cfg.n_layer {
        let p = |n: &str| format!("blk.{l}.{n}");
        for n in ["attn_norm.weight", "attn_output.weight", "ffn_norm.weight"] {
            required.push(p(n));
        }
        if cfg.pockettts {
            required.push(p("attn_norm.bias"));
            required.push(p("ffn_norm.bias"));
        }
        if present.contains(p("attn_qkv.weight").as_str()) {
            required.push(p("attn_qkv.weight"));
        } else {
            for n in ["attn_q.weight", "attn_k.weight", "attn_v.weight"] {
                required.push(p(n));
            }
        }
        if cfg.qkv_bias {
            if present.contains(p("attn_qkv.bias").as_str()) {
                required.push(p("attn_qkv.bias"));
            } else {
                for n in ["attn_q.bias", "attn_k.bias", "attn_v.bias"] {
                    required.push(p(n));
                }
            }
        }
        if cfg.moshi {
            required.push(p("ffn_gate.weight"));
        }
        required.push(p("ffn_up.weight"));
        required.push(p("ffn_down.weight"));
    }

    if let Some(missing) = required.iter().find(|n| !present.contains(n.as_str())) {
        bail!("{arch}: {missing} is missing");
    }
    let known: std::collections::HashSet<&str> = required.iter().map(String::as_str).collect();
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

/// Validate `moshi` and `pockettts` metadata invariants and tensor inventories against
/// `llama.cpp/src/models/{moshi,pockettts}.cpp`.
pub(super) fn moshi_pockettts_checks(g: &Gguf, cfg: &Config) -> Result<()> {
    let arch = if cfg.moshi {
        crate::arch::MOSHI
    } else {
        crate::arch::POCKETTTS
    };
    let mk = |k: &str| format!("{arch}.{k}");

    let causal = mk("attention.causal");
    if meta_bool(g, &causal)? == Some(false) {
        bail!("{causal} = false (a non-causal {arch} model) is not supported");
    }

    let exp_key = mk("expert_count");
    if meta_u64(g, &exp_key)?.is_some_and(|n| n > 0) {
        bail!("{exp_key}: mixture-of-experts {arch} models are not supported");
    }

    if cfg.head_dim * cfg.n_head != cfg.n_embd {
        bail!(
            "{arch}: head_dim ({}) * head_count ({}) != embedding_length ({})",
            cfg.head_dim,
            cfg.n_head,
            cfg.n_embd
        );
    }
    let val_key = mk("attention.value_length");
    if let Some(v) = meta_u64(g, &val_key)?.filter(|&v| v != cfg.head_dim as u64) {
        bail!(
            "{val_key} = {v} differs from key width {}: {arch} requires equal K/V head dims",
            cfg.head_dim
        );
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

    check_moshi_pockettts_tensors(g, cfg, arch)
}
