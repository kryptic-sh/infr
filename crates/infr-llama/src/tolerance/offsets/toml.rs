//! TOML form of the offset report: its writer and its strict parser.

use super::{
    normalize_zero, DataTypeProfile, ModelInput, OffsetEntry, OffsetPhase, OffsetPrompt,
    OffsetReport, ProfileInput, ReportInputs,
};
use anyhow::{anyhow, bail, ensure, Context, Result};
use std::fmt::Write as _;
use toml::Value;

impl OffsetReport {
    /// Render the report as clean, deterministic, diff-friendly TOML.
    pub fn to_toml(&self) -> String {
        let mut out = String::new();
        out.push_str(
            "# Generated (`INFR_UPDATE_OFFSETS=1 cargo nextest run -p infr-llama \\\n\
             #   --release --test tolerance_offsets --run-ignored all --no-capture \\\n\
             #   -E 'test(=generate_tolerance_offsets)'`).\n\
             # Do not edit by hand: CI checks `[inputs]` against the live prompts and data-type\n\
             # profiles and holds every `[[entry]]` to its depth-invariant per-data-type budget.\n\n",
        );
        let inp = &self.inputs;
        let _ = writeln!(out, "[inputs]");
        let _ = writeln!(out, "schema_version = {}", inp.schema_version);
        let _ = writeln!(out, "first_rows = {}", inp.first_rows);
        let _ = writeln!(out, "n_decode = {}", inp.n_decode);
        let _ = writeln!(out, "deep_depth = {}", inp.deep_depth);
        let _ = writeln!(out, "deep_tail = {}", inp.deep_tail);
        let _ = writeln!(out, "prompts_digest = {}", toml_str(&inp.prompts_digest));
        for p in &inp.profiles {
            out.push('\n');
            let _ = writeln!(out, "[[inputs.profile]]");
            let _ = writeln!(out, "name = {}", toml_str(&p.name));
            let _ = writeln!(out, "fingerprint = {}", toml_str(&p.fingerprint));
            let _ = writeln!(out, "spec = [");
            for line in &p.spec {
                let _ = writeln!(out, "    {},", toml_str(line));
            }
            let _ = writeln!(out, "]");
        }
        for m in &inp.models {
            out.push('\n');
            let _ = writeln!(out, "[[inputs.model]]");
            let _ = writeln!(out, "name = {}", toml_str(&m.name));
            let prompts: Vec<String> = m.prompts.iter().map(|p| toml_str(p.name())).collect();
            let _ = writeln!(out, "prompts = [{}]", prompts.join(", "));
            let _ = writeln!(out, "batched_prefill = {}", m.batched_prefill);
            if let Some(arch) = &m.architecture {
                let _ = writeln!(out, "architecture = {}", toml_str(arch));
            }
            if let Some(mn) = &m.model_name {
                let _ = writeln!(out, "model_name = {}", toml_str(mn));
            }
            let _ = writeln!(out, "quantized = {}", m.quantized);
            let _ = writeln!(out, "tensors = {}", m.tensors);
            let _ = writeln!(out, "tensor_bytes = {}", m.tensor_bytes);
        }
        for e in &self.entries {
            out.push('\n');
            let _ = writeln!(out, "[[entry]]");
            let _ = writeln!(out, "model = {}", toml_str(&e.model));
            let _ = writeln!(out, "prompt = {}", toml_str(e.prompt.name()));
            let _ = writeln!(out, "profile = {}", toml_str(e.profile.name()));
            let _ = writeln!(out, "phase = {}", toml_str(e.phase.name()));
            let _ = writeln!(out, "positions = {}", e.positions);
            let _ = writeln!(out, "kl_max = {}", toml_f64(e.kl_max));
            let _ = writeln!(out, "kl_mean = {}", toml_f64(e.kl_mean));
            let _ = writeln!(out, "top1_agree = {}", e.top1_agree);
            let _ = writeln!(out, "top1_scored = {}", e.top1_scored);
            let _ = writeln!(out, "near_tie_margin = {}", toml_f64(e.near_tie_margin));
            let _ = writeln!(out, "widest_miss = {}", toml_f64(e.widest_miss));
            if let (Some(flips), Some(scored), Some(share)) =
                (e.route_flips, e.route_scored, e.route_near_tie_share)
            {
                let _ = writeln!(out, "route_flips = {flips}");
                let _ = writeln!(out, "route_scored = {scored}");
                let _ = writeln!(out, "route_near_tie_share = {}", toml_f64(share));
            }
        }
        out
    }

    /// Strictly parse a TOML offset report, rejecting missing fields, wrong types, and unknown
    /// keys.
    pub fn from_toml(text: &str) -> Result<Self> {
        let root: Value = text.parse().context("invalid TOML syntax")?;
        let root = as_table(&root, "root")?;
        reject_unknown(root, "root", &["inputs", "entry"])?;
        let inputs = parse_inputs(req(root, "root", "inputs")?)?;

        let entries_arr = match root.get("entry") {
            Some(v) => as_array(v, "entry")?,
            None => &[][..],
        };
        let mut entries = Vec::with_capacity(entries_arr.len());
        for (i, item) in entries_arr.iter().enumerate() {
            entries.push(parse_entry(item, i)?);
        }

        Ok(Self { inputs, entries })
    }
}

/// Parse the `[inputs]` table, profiles before models.
fn parse_inputs(inputs: &Value) -> Result<ReportInputs> {
    let inputs_tbl = as_table(inputs, "inputs")?;
    reject_unknown(
        inputs_tbl,
        "inputs",
        &[
            "schema_version",
            "first_rows",
            "n_decode",
            "deep_depth",
            "deep_tail",
            "prompts_digest",
            "profile",
            "model",
        ],
    )?;
    let schema_version = field(inputs_tbl, "inputs", "schema_version", as_u32)?;
    let first_rows = field(inputs_tbl, "inputs", "first_rows", as_usize)?;
    let n_decode = field(inputs_tbl, "inputs", "n_decode", as_usize)?;
    let deep_depth = field(inputs_tbl, "inputs", "deep_depth", as_usize)?;
    let deep_tail = field(inputs_tbl, "inputs", "deep_tail", as_usize)?;
    let prompts_digest = field(inputs_tbl, "inputs", "prompts_digest", as_str)?.to_string();

    let profiles_arr = field(inputs_tbl, "inputs", "profile", as_array)?;
    let mut profiles = Vec::with_capacity(profiles_arr.len());
    for (i, item) in profiles_arr.iter().enumerate() {
        profiles.push(parse_profile(item, i)?);
    }

    let models_arr = field(inputs_tbl, "inputs", "model", as_array)?;
    let mut models = Vec::with_capacity(models_arr.len());
    for (i, item) in models_arr.iter().enumerate() {
        models.push(parse_model(item, i)?);
    }

    Ok(ReportInputs {
        schema_version,
        first_rows,
        n_decode,
        deep_depth,
        deep_tail,
        prompts_digest,
        profiles,
        models,
    })
}

/// Parse the `i`th `[[inputs.profile]]`.
fn parse_profile(item: &Value, i: usize) -> Result<ProfileInput> {
    let ctx = format!("inputs.profile[{i}]");
    let t = as_table(item, &ctx)?;
    reject_unknown(t, &ctx, &["name", "fingerprint", "spec"])?;
    let name = field(t, &ctx, "name", as_str)?.to_string();
    let fingerprint = field(t, &ctx, "fingerprint", as_str)?.to_string();
    let spec_arr = field(t, &ctx, "spec", as_array)?;
    let mut spec = Vec::with_capacity(spec_arr.len());
    for (j, s) in spec_arr.iter().enumerate() {
        spec.push(as_str(s, &format!("{ctx}.spec[{j}]"))?.to_string());
    }
    Ok(ProfileInput {
        name,
        fingerprint,
        spec,
    })
}

/// Parse the `i`th `[[inputs.model]]`.
fn parse_model(item: &Value, i: usize) -> Result<ModelInput> {
    let ctx = format!("inputs.model[{i}]");
    let t = as_table(item, &ctx)?;
    reject_unknown(
        t,
        &ctx,
        &[
            "name",
            "prompts",
            "batched_prefill",
            "architecture",
            "model_name",
            "quantized",
            "tensors",
            "tensor_bytes",
        ],
    )?;
    let name = field(t, &ctx, "name", as_str)?.to_string();
    let p_arr = field(t, &ctx, "prompts", as_array)?;
    let mut prompts = Vec::with_capacity(p_arr.len());
    for (j, p) in p_arr.iter().enumerate() {
        let ps = as_str(p, &format!("{ctx}.prompts[{j}]"))?;
        prompts.push(
            OffsetPrompt::from_name(ps)
                .ok_or_else(|| anyhow!("{ctx}.prompts[{j}]: unknown prompt `{ps}`"))?,
        );
    }
    let batched_prefill = field(t, &ctx, "batched_prefill", as_bool)?;
    let architecture = opt_field(t, &ctx, "architecture", as_str)?.map(str::to_string);
    let model_name = opt_field(t, &ctx, "model_name", as_str)?.map(str::to_string);
    let quantized = field(t, &ctx, "quantized", as_bool)?;
    let tensors = field(t, &ctx, "tensors", as_usize)?;
    let tensor_bytes = field(t, &ctx, "tensor_bytes", as_u64)?;
    Ok(ModelInput {
        name,
        prompts,
        batched_prefill,
        architecture,
        model_name,
        quantized,
        tensors,
        tensor_bytes,
    })
}

/// Parse the `i`th `[[entry]]`.
fn parse_entry(item: &Value, i: usize) -> Result<OffsetEntry> {
    let ctx = format!("entry[{i}]");
    let t = as_table(item, &ctx)?;
    reject_unknown(
        t,
        &ctx,
        &[
            "model",
            "prompt",
            "profile",
            "phase",
            "positions",
            "kl_max",
            "kl_mean",
            "top1_agree",
            "top1_scored",
            "near_tie_margin",
            "widest_miss",
            "route_flips",
            "route_scored",
            "route_near_tie_share",
        ],
    )?;
    let model = field(t, &ctx, "model", as_str)?.to_string();
    let prompt_s = field(t, &ctx, "prompt", as_str)?;
    let prompt = OffsetPrompt::from_name(prompt_s)
        .ok_or_else(|| anyhow!("{ctx}.prompt: unknown prompt `{prompt_s}`"))?;
    let profile_s = field(t, &ctx, "profile", as_str)?;
    let profile = DataTypeProfile::from_name(profile_s)
        .ok_or_else(|| anyhow!("{ctx}.profile: unknown profile `{profile_s}`"))?;
    let phase_s = field(t, &ctx, "phase", as_str)?;
    let phase = OffsetPhase::from_name(phase_s)
        .ok_or_else(|| anyhow!("{ctx}.phase: unknown phase `{phase_s}`"))?;
    let positions = field(t, &ctx, "positions", as_usize)?;
    let kl_max = field(t, &ctx, "kl_max", as_f64)?;
    let kl_mean = field(t, &ctx, "kl_mean", as_f64)?;
    let top1_agree = field(t, &ctx, "top1_agree", as_usize)?;
    let top1_scored = field(t, &ctx, "top1_scored", as_usize)?;
    let near_tie_margin = field(t, &ctx, "near_tie_margin", as_f64)?;
    let widest_miss = field(t, &ctx, "widest_miss", as_f64)?;
    let route_flips = opt_field(t, &ctx, "route_flips", as_usize)?;
    let route_scored = opt_field(t, &ctx, "route_scored", as_usize)?;
    let route_near_tie_share = opt_field(t, &ctx, "route_near_tie_share", as_f64)?;
    Ok(OffsetEntry {
        model,
        prompt,
        profile,
        phase,
        positions,
        kl_max,
        kl_mean,
        top1_agree,
        top1_scored,
        near_tie_margin,
        widest_miss,
        route_flips,
        route_scored,
        route_near_tie_share,
    })
}

fn toml_str(s: &str) -> String {
    Value::String(s.to_string()).to_string()
}

fn toml_f64(v: f64) -> String {
    let v = normalize_zero(v);
    assert!(v.is_finite(), "cannot serialize non-finite float {v}");
    format!("{v:?}")
}

fn as_table<'a>(v: &'a Value, ctx: &str) -> Result<&'a toml::map::Map<String, Value>> {
    v.as_table()
        .ok_or_else(|| anyhow!("{ctx}: expected TOML table"))
}

fn as_array<'a>(v: &'a Value, ctx: &str) -> Result<&'a [Value]> {
    v.as_array()
        .map(Vec::as_slice)
        .ok_or_else(|| anyhow!("{ctx}: expected TOML array"))
}

fn as_str<'a>(v: &'a Value, ctx: &str) -> Result<&'a str> {
    v.as_str()
        .ok_or_else(|| anyhow!("{ctx}: expected TOML string"))
}

fn as_bool(v: &Value, ctx: &str) -> Result<bool> {
    v.as_bool()
        .ok_or_else(|| anyhow!("{ctx}: expected TOML bool"))
}

fn as_u64(v: &Value, ctx: &str) -> Result<u64> {
    let n = v
        .as_integer()
        .ok_or_else(|| anyhow!("{ctx}: expected TOML integer"))?;
    u64::try_from(n).map_err(|_| anyhow!("{ctx}: negative integer {n}"))
}

fn as_usize(v: &Value, ctx: &str) -> Result<usize> {
    let n = as_u64(v, ctx)?;
    usize::try_from(n).map_err(|_| anyhow!("{ctx}: integer {n} overflows usize"))
}

fn as_u32(v: &Value, ctx: &str) -> Result<u32> {
    let n = as_u64(v, ctx)?;
    u32::try_from(n).map_err(|_| anyhow!("{ctx}: integer {n} overflows u32"))
}

fn as_f64(v: &Value, ctx: &str) -> Result<f64> {
    let f = match v {
        Value::Float(f) => *f,
        Value::Integer(n) => *n as f64,
        _ => bail!("{ctx}: expected TOML float"),
    };
    ensure!(f.is_finite(), "{ctx}: non-finite float {f}");
    Ok(f)
}

fn req<'a>(t: &'a toml::map::Map<String, Value>, ctx: &str, key: &str) -> Result<&'a Value> {
    t.get(key)
        .ok_or_else(|| anyhow!("{ctx}: missing required key `{key}`"))
}

/// The required `key` of `t`, read with `read` under the context `{ctx}.{key}`.
fn field<'a, T>(
    t: &'a toml::map::Map<String, Value>,
    ctx: &str,
    key: &str,
    read: fn(&'a Value, &str) -> Result<T>,
) -> Result<T> {
    read(req(t, ctx, key)?, &format!("{ctx}.{key}"))
}

/// Like [`field`], but an absent `key` is `None`.
fn opt_field<'a, T>(
    t: &'a toml::map::Map<String, Value>,
    ctx: &str,
    key: &str,
    read: fn(&'a Value, &str) -> Result<T>,
) -> Result<Option<T>> {
    t.get(key)
        .map(|v| read(v, &format!("{ctx}.{key}")))
        .transpose()
}

fn reject_unknown(t: &toml::map::Map<String, Value>, ctx: &str, allowed: &[&str]) -> Result<()> {
    for key in t.keys() {
        if !allowed.contains(&key.as_str()) {
            bail!("{ctx}: unknown key `{key}`");
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn toml_float_round_trips_special_finite_values() {
        for v in [0.0, -0.0, 1.0, 1e-12, 3.141592653589793e-5, 0.25, 1.5] {
            let s = toml_f64(v);
            let parsed: Value = format!("x = {s}").parse().unwrap();
            let got = as_f64(parsed.get("x").unwrap(), "x").unwrap();
            assert_eq!(got.to_bits(), normalize_zero(v).to_bits(), "val {v} -> {s}");
        }
    }
}
