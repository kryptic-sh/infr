//! Seed-OSS (`seed_oss`): head-width, full-RoPE, causal, and dense-only checks matching
//! `llama.cpp/src/models/seed-oss.cpp`.

use super::Config;
use crate::{meta_bool, meta_u64};
use anyhow::{Result, bail};
use infr_gguf::Gguf;

/// Refuse `seed_oss` configurations that `seed-oss.cpp` asserts against or does not support:
/// non-causal attention, `attention.value_length != head_dim`, partial RoPE
/// (`rope_dim != head_dim`), or MoE metadata (`expert_count > 0`).
pub(super) fn seed_oss_checks(g: &Gguf, cfg: &Config) -> Result<()> {
    let arch = crate::arch::SEED_OSS;
    let mk = |k: &str| format!("{arch}.{k}");
    let causal = mk("attention.causal");
    if meta_bool(g, &causal)? == Some(false) {
        bail!("{causal} = false (a non-causal {arch} model) is not supported");
    }
    let value = mk("attention.value_length");
    if let Some(v) = meta_u64(g, &value)?.filter(|&v| v != cfg.head_dim as u64) {
        bail!(
            "{value} = {v} differs from the key width {}: {arch} has one head width",
            cfg.head_dim
        );
    }
    if cfg.rope_dim != cfg.head_dim {
        bail!(
            "{} = {} differs from the head width {}: {arch} ropes the whole head",
            mk("rope.dimension_count"),
            cfg.rope_dim,
            cfg.head_dim
        );
    }
    let experts = mk("expert_count");
    if meta_u64(g, &experts)?.is_some_and(|n| n != 0) {
        bail!("{experts}: mixture-of-experts {arch} models are not supported");
    }
    Ok(())
}
