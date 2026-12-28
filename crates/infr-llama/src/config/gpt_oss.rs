//! What gpt-oss requires of a file beyond the common keys.

use super::Config;
use crate::meta_u64;
use anyhow::{Result, bail};
use infr_core::WeightSource;
use infr_gguf::Gguf;

/// The output head and every layer's biases and attention sinks are there: `openai-moe.cpp`
/// creates each as a required tensor, and a run without one (on the tied embedding, say)
/// computes another model. The missing tensor is named.
pub(super) fn gpt_oss_tensors(g: &Gguf, cfg: &Config) -> Result<()> {
    let present: std::collections::HashSet<&str> =
        g.tensors().iter().map(|t| t.name.as_str()).collect();
    if !present.contains("output.weight") {
        bail!("output.weight is missing: gpt-oss does not tie its output head");
    }
    for l in 0..cfg.n_layer {
        for name in [
            "attn_output.bias",
            "attn_sinks.weight",
            "ffn_gate_inp.bias",
            "ffn_gate_exps.bias",
            "ffn_up_exps.bias",
            "ffn_down_exps.bias",
        ] {
            let name = format!("blk.{l}.{name}");
            if !present.contains(name.as_str()) {
                bail!("{name} is missing: gpt-oss requires it on every layer");
            }
        }
    }
    Ok(())
}

/// `openai-moe.cpp`'s loader reads `expert_group_count` as every arch's does and then masks the
/// router by group, which infr's gpt-oss graph does not: a count above 1 is refused.
pub(super) fn check_gpt_oss_expert_groups(g: &Gguf, arch: &str) -> Result<()> {
    let key = format!("{arch}.expert_group_count");
    if let Some(n) = meta_u64(g, &key)?.filter(|&n| n > 1) {
        bail!("{key} = {n}: group-limited routing is not supported on {arch}");
    }
    Ok(())
}

/// YaRN's per-pair divisors are one set for the whole model ([`Config::yarn_rope_divisors`]), so
/// a file whose sliding-window layers rope at another base than its full layers is refused
/// rather than roped at the full layers' base.
pub(super) fn check_gpt_oss_yarn_bases(
    arch: &str,
    yarn: bool,
    rope_theta: f32,
    swa_rope_theta: f32,
) -> Result<()> {
    if yarn && swa_rope_theta != rope_theta {
        bail!(
            "{arch}.rope.freq_base_swa = {swa_rope_theta} differs from {arch}.rope.freq_base = \
             {rope_theta} under YaRN, which infr applies at one base"
        );
    }
    Ok(())
}
