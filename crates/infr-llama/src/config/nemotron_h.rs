//! NVIDIA Nemotron-H / Nemotron-3 (`nemotron_h`, `nemotron_h_moe`): layer-role classification
//! (Mamba-2 vs attention vs dense/MoE FFN), per-layer head/MoE metadata, and tensor inventory checks
//! matching `llama.cpp/src/models/nemotron-h.cpp` and `nemotron-h-moe.cpp`.

use super::dimensions::{kv_heads_count, model_number, positive_model_dimension};
use super::{Config, NemotronLayerRole};
use crate::{check_per_layer_len, meta_bool, meta_u64, meta_value_kind};
use anyhow::{Context, Result, bail};
use infr_core::WeightSource;
use infr_core::loader::MetaValue;
use infr_gguf::Gguf;

/// Read a non-negative scalar-or-array key (`get_key_or_arr(..., n_layer_all, false)`) into a
/// trunk-length vector, returning `None` if absent.
fn read_optional_u32_key_or_arr(
    g: &Gguf,
    key: &str,
    n_layer_all: usize,
    n_layer: usize,
) -> Result<Option<Vec<usize>>> {
    let Some(val) = g.metadata().get(key) else {
        return Ok(None);
    };
    let to_usize = |entry: &str, v: &MetaValue| -> Result<usize> {
        let raw = match v {
            MetaValue::U64(n) => *n,
            MetaValue::I64(n) if *n >= 0 => *n as u64,
            MetaValue::I64(n) => bail!("{entry} must be non-negative (got {n})"),
            other => bail!("{entry} is {}, expected an integer", meta_value_kind(other)),
        };
        model_number(entry, raw)
    };
    if let Some(arr) = val.as_arr() {
        check_per_layer_len(key, arr.len(), n_layer_all)?;
        let mut out = Vec::with_capacity(n_layer);
        for (il, v) in arr.iter().take(n_layer).enumerate() {
            out.push(to_usize(&format!("{key}[{il}]"), v)?);
        }
        Ok(Some(out))
    } else {
        let n = to_usize(key, val)?;
        Ok(Some(vec![n; n_layer]))
    }
}

/// Classify every `nemotron_h` / `nemotron_h_moe` trunk layer into Mamba-2, Attention, or FFN and
/// extract uniform `(n_head, n_kv)` across attention layers (`nemotron-h.cpp`). Returns
/// `None` head counts if the model has no attention trunk layers.
pub(super) fn nemotron_h_layout(
    g: &Gguf,
    arch: &str,
    n_layer_all: usize,
    n_layer: usize,
    n_ff_layers: &[usize],
) -> Result<(Vec<NemotronLayerRole>, Option<usize>, Option<usize>)> {
    let mk = |k: &str| format!("{arch}.{k}");
    let head_key = mk("attention.head_count");
    let kv_key = mk("attention.head_count_kv");

    let head_arr = read_optional_u32_key_or_arr(g, &head_key, n_layer_all, n_layer)?
        .unwrap_or_else(|| vec![0; n_layer]);
    let kv_arr = read_optional_u32_key_or_arr(g, &kv_key, n_layer_all, n_layer)?
        .unwrap_or_else(|| head_arr.clone());

    let mut roles = Vec::with_capacity(n_layer);
    let mut uniform_attn: Option<(usize, usize)> = None;
    for il in 0..n_layer {
        if n_ff_layers[il] > 0 {
            roles.push(NemotronLayerRole::Ffn);
        } else if kv_arr[il] == 0 {
            roles.push(NemotronLayerRole::Mamba2);
        } else {
            let nh = positive_model_dimension(&format!("{head_key}[{il}]"), head_arr[il] as u64)?;
            let nkv = kv_heads_count(&format!("{kv_key}[{il}]"), kv_arr[il] as u64, &head_key, nh)?;
            match uniform_attn {
                Some((prev_h, prev_kv)) if prev_h != nh || prev_kv != nkv => {
                    bail!(
                        "{arch}: attention layer {il} has head_count={nh}/head_count_kv={nkv}, \
                         differing from earlier attention layers ({prev_h}/{prev_kv}); \
                         heterogeneous attention head counts are not supported"
                    );
                }
                _ => uniform_attn = Some((nh, nkv)),
            }
            roles.push(NemotronLayerRole::Attention);
        }
    }
    Ok((
        roles,
        uniform_attn.map(|(h, _)| h),
        uniform_attn.map(|(_, kv)| kv),
    ))
}

/// Parse `{arch}.expert_used_count` (scalar or `n_layer_all` array) for `nemotron_h*`, checking
/// uniformity across FFN/MoE trunk layers (`n_ff_layers[l] > 0`).
pub(super) fn nemotron_h_expert_used(
    g: &Gguf,
    key: &str,
    n_layer_all: usize,
    n_ff_layers: &[usize],
    n_expert: usize,
) -> Result<usize> {
    let vals = read_optional_u32_key_or_arr(g, key, n_layer_all, n_ff_layers.len())?
        .with_context(|| format!("{key} missing"))?;
    let mut uniform: Option<usize> = None;
    for (il, (&ff, &v)) in n_ff_layers.iter().zip(&vals).enumerate() {
        if ff == 0 {
            continue;
        }
        let used = positive_model_dimension(&format!("{key}[{il}]"), v as u64)?;
        if used > n_expert {
            bail!("{key}[{il}] ({used}) exceeds expert_count ({n_expert})");
        }
        match uniform {
            Some(prev) if prev != used => bail!(
                "{key}[{il}] = {used} differs from earlier MoE layer ({prev}); heterogeneous \
                 top-k counts are not supported"
            ),
            _ => uniform = Some(used),
        }
    }
    if let Some(u) = uniform {
        return Ok(u);
    }
    vals.into_iter()
        .find(|&v| v > 0)
        .filter(|&v| v <= n_expert)
        .with_context(|| format!("{key}: no positive entry for MoE layers"))
}

/// Parse `{arch}.expert_feed_forward_length` (optional scalar or `n_layer_all` array) for
/// `nemotron_h*`, falling back per layer to `n_ff(il) / n_used` when 0 or absent and requiring
/// uniformity across MoE trunk layers (`nemotron-h.cpp`).
pub(super) fn nemotron_h_expert_ff(
    g: &Gguf,
    key: &str,
    n_layer_all: usize,
    n_ff_layers: &[usize],
    n_used: usize,
) -> Result<usize> {
    let vals = read_optional_u32_key_or_arr(g, key, n_layer_all, n_ff_layers.len())?;
    let mut uniform: Option<usize> = None;
    for (il, &ff) in n_ff_layers.iter().enumerate() {
        if ff == 0 {
            continue;
        }
        let raw = vals.as_ref().map_or(0, |v| v[il]);
        let eff = if raw > 0 { raw } else { ff / n_used };
        if eff == 0 {
            bail!("{key}[{il}] missing or zero with feed_forward_length={ff}, n_used={n_used}");
        }
        match uniform {
            Some(prev) if prev != eff => bail!(
                "{key}[{il}] = {eff} differs from earlier MoE layer ({prev}); heterogeneous \
                 expert widths are not supported"
            ),
            _ => uniform = Some(eff),
        }
    }
    Ok(uniform.unwrap_or(0))
}

/// Validate `nemotron_h` and `nemotron_h_moe` invariants, SSM/attention/MoE geometry, and trunk
/// tensor inventory (`nemotron-h.cpp` and `nemotron-h-moe.cpp`), skipping inline NextN/MTP blocks.
pub(super) fn nemotron_h_checks(g: &Gguf, cfg: &Config) -> Result<()> {
    let arch = g
        .metadata()
        .str("general.architecture")
        .unwrap_or(crate::arch::NEMOTRON_H);
    let mk = |k: &str| format!("{arch}.{k}");

    let causal = mk("attention.causal");
    if meta_bool(g, &causal)? == Some(false) {
        bail!("{causal} = false (a non-causal {arch} model) is not supported");
    }
    let has_attn = (0..cfg.n_layer).any(|l| cfg.is_nemotron_attn_layer(l));
    if has_attn {
        let val_key = mk("attention.value_length");
        if let Some(v) = meta_u64(g, &val_key)?
            && v != cfg.head_dim as u64
        {
            bail!(
                "{val_key} = {v} differs from key width {}: {arch} requires equal Q/K/V head dims",
                cfg.head_dim
            );
        }
    }

    if !cfg.ssm_d_inner.is_multiple_of(cfg.ssm_dt_rank) {
        bail!(
            "{} ({}) must be a multiple of {} ({})",
            mk("ssm.inner_size"),
            cfg.ssm_d_inner,
            mk("ssm.time_step_rank"),
            cfg.ssm_dt_rank
        );
    }
    if !cfg.ssm_d_inner.is_multiple_of(cfg.ssm_n_group) {
        bail!(
            "{} ({}) must be a multiple of {} ({})",
            mk("ssm.inner_size"),
            cfg.ssm_d_inner,
            mk("ssm.group_count"),
            cfg.ssm_n_group
        );
    }
    if !cfg.ssm_dt_rank.is_multiple_of(cfg.ssm_n_group) {
        bail!(
            "{} ({}) must be a multiple of {} ({})",
            mk("ssm.time_step_rank"),
            cfg.ssm_dt_rank,
            mk("ssm.group_count"),
            cfg.ssm_n_group
        );
    }

    let grp_key = mk("expert_group_count");
    if let Some(n) = meta_u64(g, &grp_key)?.filter(|&n| n > 1) {
        bail!("{grp_key} = {n}: group-limited routing is not supported on {arch}");
    }

    let has_ffn = (0..cfg.n_layer).any(|l| cfg.is_nemotron_ffn_layer(l));
    if arch == crate::arch::NEMOTRON_H_MOE && has_ffn && cfg.moe.is_none() {
        bail!(
            "{}: {arch} MoE layer requires expert_count",
            mk("expert_count")
        );
    }
    if let Some(mc) = cfg.moe
        && has_ffn
    {
        if mc.n_ff_exp == 0 {
            bail!("{} missing or zero", mk("expert_feed_forward_length"));
        }
        if cfg.shexp_ff == 0 {
            bail!(
                "{} missing or zero",
                mk("expert_shared_feed_forward_length")
            );
        }
    }

    let present: std::collections::HashSet<&str> =
        g.tensors().iter().map(|t| t.name.as_str()).collect();
    let mut required: Vec<String> = vec!["token_embd.weight".into(), "output_norm.weight".into()];
    let mut optional: Vec<String> = vec!["output.weight".into()];

    for l in 0..cfg.n_layer {
        let p = |n: &str| format!("blk.{l}.{n}");
        required.push(p("attn_norm.weight"));
        match cfg.nemotron_layers[l] {
            NemotronLayerRole::Mamba2 => {
                for n in [
                    "ssm_in.weight",
                    "ssm_conv1d.weight",
                    "ssm_dt.bias",
                    "ssm_a",
                    "ssm_d",
                    "ssm_norm.weight",
                    "ssm_out.weight",
                ] {
                    required.push(p(n));
                }
                optional.push(p("ssm_conv1d.bias"));
            }
            NemotronLayerRole::Attention => {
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
                        "{arch}: {qkv_name} cannot appear beside split {q_name}/{k_name}/{v_name} \
                         on layer {l}"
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
                if cfg.qkv_bias {
                    for n in ["attn_q.bias", "attn_k.bias", "attn_v.bias"] {
                        required.push(p(n));
                    }
                }
                required.push(p("attn_output.weight"));
                optional.push(p("attn_output.bias"));
            }
            NemotronLayerRole::Ffn => {
                if cfg.moe.is_some() {
                    for n in [
                        "ffn_gate_inp.weight",
                        "exp_probs_b.bias",
                        "ffn_up_exps.weight",
                        "ffn_down_exps.weight",
                        "ffn_up_shexp.weight",
                        "ffn_down_shexp.weight",
                    ] {
                        required.push(p(n));
                    }
                    let ld = p("ffn_latent_down.weight");
                    let lu = p("ffn_latent_up.weight");
                    let has_ld = present.contains(ld.as_str());
                    let has_lu = present.contains(lu.as_str());
                    if has_ld != has_lu {
                        let missing = if has_ld { &lu } else { &ld };
                        bail!(
                            "{arch}: {missing} is missing alongside its paired latent projection"
                        );
                    }
                    if cfg.moe_latent_size > 0 && cfg.moe_latent_size != cfg.n_embd {
                        required.push(ld);
                        required.push(lu);
                    } else {
                        optional.push(ld);
                        optional.push(lu);
                    }
                } else {
                    for n in ["ffn_up.weight", "ffn_down.weight"] {
                        required.push(p(n));
                    }
                    optional.push(p("ffn_up.bias"));
                    optional.push(p("ffn_down.bias"));
                }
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
    let is_skipped_mtp = |name: &str| -> bool {
        if cfg.n_layer_nextn == 0 {
            return false;
        }
        if name.starts_with("nextn.") {
            return true;
        }
        name.strip_prefix("blk.")
            .and_then(|rest| rest.split_once('.'))
            .and_then(|(idx, _)| idx.parse::<usize>().ok())
            .is_some_and(|l| l >= cfg.n_layer && l < cfg.n_layer + cfg.n_layer_nextn)
    };
    let mut extra: Vec<&str> = present
        .iter()
        .copied()
        .filter(|n| {
            !known.contains(n)
                && !is_skipped_mtp(n)
                && !n.ends_with(".scale")
                && !n.ends_with(".input_scale")
        })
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

impl Config {
    /// Whether layer `il` is a Mamba-2 SSM layer (`falcon-h1`, `granitehybrid` / `plamo2` where
    /// `head_count_kv[il] == 0`, or `nemotron_h` / `nemotron_h_moe` Mamba-2 blocks).
    pub fn is_mamba2_layer(&self, il: usize) -> bool {
        self.falcon_h1
            || (self.nemotron_h && self.nemotron_layers.get(il) == Some(&NemotronLayerRole::Mamba2))
            || ((self.granite_hybrid || self.plamo2)
                && self.mamba2_layers.get(il).copied().unwrap_or(false))
    }

    /// Whether layer `il` is a NoPE GQA attention layer on `nemotron_h` / `nemotron_h_moe`.
    pub fn is_nemotron_attn_layer(&self, il: usize) -> bool {
        self.nemotron_h && self.nemotron_layers.get(il) == Some(&NemotronLayerRole::Attention)
    }

    /// Whether layer `il` is a dense or MoE FFN layer on `nemotron_h` / `nemotron_h_moe`.
    pub fn is_nemotron_ffn_layer(&self, il: usize) -> bool {
        self.nemotron_h && self.nemotron_layers.get(il) == Some(&NemotronLayerRole::Ffn)
    }

    /// Mamba-2 per-head state dimension (`ssm.inner_size / ssm.time_step_rank`).
    pub fn mamba2_head_dim(&self) -> usize {
        if !(self.nemotron_h || self.falcon_h1 || self.granite_hybrid || self.plamo2)
            || self.ssm_dt_rank == 0
        {
            0
        } else {
            self.ssm_d_inner / self.ssm_dt_rank
        }
    }

    /// Mamba-2 input projection width (`2*d_inner` on `plamo2`, `2*d_inner + 2*n_group*d_state +
    /// dt_rank` on `nemotron_h`/`falcon-h1`/`granitehybrid`).
    pub fn mamba2_in_proj_dim(&self) -> usize {
        if self.plamo2 {
            2 * self.ssm_d_inner
        } else if self.nemotron_h || self.falcon_h1 || self.granite_hybrid {
            2 * self.ssm_d_inner + 2 * self.ssm_n_group * self.ssm_d_state + self.ssm_dt_rank
        } else {
            0
        }
    }

    /// PLaMo-2 Mamba-2 intermediate time-step projection width (`max(64, n_embd / 16)` in
    /// `llama.cpp/src/models/plamo2.cpp`). `0` for every other arch.
    pub fn plamo2_dt_dim(&self) -> usize {
        if self.plamo2 {
            (self.n_embd / 16).max(64)
        } else {
            0
        }
    }

    /// Effective expert bank input/output width (`moe_latent_size` or `expert_latent_length` when
    /// > 0, else `n_embd`).
    pub fn moe_n_embd(&self) -> usize {
        if self.moe_latent_size > 0 {
            self.moe_latent_size
        } else if self.hy_v4_flash && self.expert_latent_length > 0 {
            self.expert_latent_length
        } else {
            self.n_embd
        }
    }
}
