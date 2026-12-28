//! The ernie4_5-moe reader: its expert width and tensor inventory.

use super::Config;
use super::dimensions::model_number;
use anyhow::{Context, Result, bail};
use infr_core::WeightSource;
use infr_core::loader::MetaValue;
use infr_gguf::Gguf;

/// ernie4_5-moe's and gpt-oss's routed-expert width from `key`
/// (`expert_feed_forward_length`). The reference
/// reads it per layer (`get_key_or_arr` into `n_ff_exp_arr`, one entry per block) but sizes every
/// layer's expert tensors from the FIRST entry alone (`hparams.n_ff_exp()`), ignoring the rest.
/// infr's single `MoeConfig::n_ff_exp` takes a scalar or an array whose entries all agree, and
/// refuses an array whose entries differ: what such a file means is unclear (the reference's
/// reading of it disagrees with its own metadata), so infr does not pick an entry for it.
pub(super) fn ernie4_5_moe_expert_ff(g: &Gguf, key: &str, n_layer: usize) -> Result<usize> {
    let value = g
        .metadata()
        .get(key)
        .with_context(|| format!("{key} missing"))?;
    if let Some(arr) = value.as_arr() {
        if arr.len() != n_layer {
            bail!("{key} has {} entries for {n_layer} layers", arr.len());
        }
        let widths: Vec<u64> = arr.iter().filter_map(MetaValue::as_u64).collect();
        if widths.len() != arr.len() || widths.iter().any(|&w| w != widths[0]) {
            bail!(
                "{key} = {widths:?}: infr runs one expert width for every layer, and the \
                 reference sizes every layer's experts from the first entry"
            );
        }
        return model_number(key, widths[0]);
    }
    let width = value
        .as_u64()
        .with_context(|| format!("{key} is not an integer"))?;
    model_number(key, width)
}

/// Every tensor an ernie4_5-moe file must carry is there, and it carries nothing else, layer kinds
/// taken from [`Config::is_moe_layer`] — the graph's rule (`ernie4-5-moe.cpp` tests the dense lead
/// AND the interleave step). llama.cpp's loader
/// (`llama_model_ernie4_5::load_arch_tensors`) differs for a step above 1: it creates MoE tensors
/// on every layer past the lead whatever the step, so such a file cannot satisfy both its loader
/// and its graph; infr follows the graph. Like llama.cpp, infr refuses a file carrying
/// tensors it does not use. Dense layers (`!cfg.is_moe_layer(l)`) take
/// `ffn_gate`/`ffn_up`/`ffn_down`; MoE layers take the router, the three expert banks, the shared
/// expert's three when `cfg.shexp_ff > 0`, and an optional `exp_probs_b.bias`. The optional
/// tensors are `output.weight` (else tied to the embedding), `attn_output.bias` (loaded and never
/// applied by the reference, nor by infr) and `attn_q/k/v.bias` (all or none, which
/// `qkv_projection_biases` has already enforced). `.scale` / `.input_scale` siblings are left to
/// `refuse_unapplied_weight_scales`. The reference treats `ffn_gate_exps` as optional (an
/// ungated expert FFN); infr has no ungated expert path, so it is required here. The missing
/// tensor, or the unexpected one, is named in the error.
pub(super) fn ernie4_5_moe_tensors(g: &Gguf, cfg: &Config) -> Result<()> {
    let present: std::collections::HashSet<&str> =
        g.tensors().iter().map(|t| t.name.as_str()).collect();
    let mut required: Vec<String> = vec!["token_embd.weight".into(), "output_norm.weight".into()];
    let mut optional: Vec<String> = vec!["output.weight".into()];
    for l in 0..cfg.n_layer {
        let p = |n: &str| format!("blk.{l}.{n}");
        for n in [
            "attn_norm.weight",
            "attn_q.weight",
            "attn_k.weight",
            "attn_v.weight",
            "attn_output.weight",
            "ffn_norm.weight",
        ] {
            required.push(p(n));
        }
        optional.push(p("attn_output.bias"));
        if cfg.qkv_bias {
            for n in ["attn_q.bias", "attn_k.bias", "attn_v.bias"] {
                required.push(p(n));
            }
        }
        if cfg.is_moe_layer(l) {
            for n in [
                "ffn_gate_inp.weight",
                "ffn_gate_exps.weight",
                "ffn_up_exps.weight",
                "ffn_down_exps.weight",
            ] {
                required.push(p(n));
            }
            if cfg.shexp_ff > 0 {
                for n in [
                    "ffn_gate_shexp.weight",
                    "ffn_up_shexp.weight",
                    "ffn_down_shexp.weight",
                ] {
                    required.push(p(n));
                }
            }
            optional.push(p("exp_probs_b.bias"));
        } else {
            for n in ["ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"] {
                required.push(p(n));
            }
        }
    }
    if let Some(missing) = required.iter().find(|n| !present.contains(n.as_str())) {
        bail!("ernie4_5-moe: {missing} is missing");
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
            "ernie4_5-moe: {first} is not a tensor this layer layout uses ({} unexpected) — \
             llama.cpp refuses such a file too",
            extra.len()
        );
    }
    Ok(())
}
