//! The qwen35 reader: the gated-DeltaNet layer layout and the sectioned RoPE.

use super::dimensions::{model_number, positive_model_dimension, size_fits};
use super::{ArchCtx, Config};
use crate::{check_per_layer_len, meta_u64};
use anyhow::{Context, Result, bail};
use infr_core::WeightSource;
use infr_core::loader::MetaValue;
use infr_gguf::Gguf;

/// Whether qwen35 block `il` is a gated-DeltaNet (recurrent) layer by the periodic rule both
/// `qwen35.cpp` and infr place layers by: one of the `n_layer` trunk blocks that is not every
/// `full_attn_interval`-th; the trailing NextN blocks are full attention.
pub(super) fn qwen35_recurrent_block(il: usize, n_layer: usize, full_attn_interval: usize) -> bool {
    il < n_layer && full_attn_interval > 0 && !(il + 1).is_multiple_of(full_attn_interval)
}

/// qwen35's `{arch}.attention.recurrent_layers`: which of the `n_layer_all` blocks are
/// gated-DeltaNet (recurrent) rather than full attention.
///
/// `qwen35.cpp`/`qwen35moe.cpp` read this key FIRST (`get_key_or_arr`: a per-block bool array of
/// length `n_layer_all`, or one scalar for every block) and fall back to the periodic
/// `full_attention_interval` rule — block `i` is recurrent iff `i < n_layer` and
/// `(i + 1) % full_attention_interval != 0`, the trailing NextN blocks never — only when it is
/// absent. infr places its layers by that periodic rule alone, so a file carrying the key is
/// accepted only if the key says exactly what the rule would; any other layout is refused by
/// name.
pub(super) fn check_recurrent_layers(
    g: &Gguf,
    arch: &str,
    key: &str,
    n_layer_all: usize,
    n_layer: usize,
    full_attn_interval: usize,
) -> Result<()> {
    let Some(v) = g.metadata().get(key) else {
        return Ok(());
    };
    let flag = |v: &MetaValue| match v {
        MetaValue::Bool(b) => Some(*b),
        v => v.as_u64().map(|x| x != 0),
    };
    let declared: Vec<bool> = match v {
        MetaValue::Arr(a) => {
            check_per_layer_len(key, a.len(), n_layer_all)?;
            a.iter()
                .map(|x| flag(x).with_context(|| format!("{key}: not a bool array")))
                .collect::<Result<_>>()?
        }
        v => vec![flag(v).with_context(|| format!("{key}: not a bool"))?; n_layer_all],
    };
    let periodic = |i: usize| qwen35_recurrent_block(i, n_layer, full_attn_interval);
    if let Some(i) = (0..n_layer_all).find(|&i| declared[i] != periodic(i)) {
        bail!(
            "{key} marks block {i} {} but infr places {arch} layers by \
             full_attention_interval = {full_attn_interval}, which makes it {}; only that \
             periodic layout is supported",
            if declared[i] {
                "recurrent"
            } else {
                "full attention"
            },
            if periodic(i) {
                "recurrent"
            } else {
                "full attention"
            },
        );
    }
    Ok(())
}

/// qwen35 / qwen35moe's `rope.dimension_sections`, read as close to llama.cpp's
/// `get_key_or_arr(…, 4, true)` as the metadata lets it: a missing key, an array whose length is
/// not four and a non-integer entry are refused, as there; a scalar is taken for all four only as
/// a signed integer, since llama.cpp's scalar path reads an INT32 and throws on a UINT32. Integer
/// widths are not told apart beyond that: `MetaValue` folds every unsigned width into `U64` and
/// every signed one into `I64`. llama.cpp holds the sections as `int`, so a section outside
/// `0..=i32::MAX` is refused too, which is what keeps every later use of them in range.
pub(super) fn qwen35_rope_sections(g: &Gguf, arch: &str) -> Result<[u32; 4]> {
    let key = format!("{arch}.rope.dimension_sections");
    rope_sections_from(&key, g.metadata().get(&key))
}

/// [`qwen35_rope_sections`]' rules over the value `key` holds (`None` when it is missing).
pub(super) fn rope_sections_from(key: &str, v: Option<&MetaValue>) -> Result<[u32; 4]> {
    let Some(v) = v else {
        bail!("{key} is missing: llama.cpp requires it");
    };
    let section = |what: String, n: Option<u64>| -> Result<u32> {
        n.and_then(|n| u32::try_from(n).ok())
            .filter(|&n| i32::try_from(n).is_ok())
            .with_context(|| format!("{what} is not an integer in 0..=i32::MAX"))
    };
    if let MetaValue::I64(one) = v {
        let one = section(format!("{key} = {one}"), u64::try_from(*one).ok())?;
        return Ok([one; 4]);
    }
    let arr = v
        .as_arr()
        .with_context(|| format!("{key} is {v:?}, neither an integer nor an array"))?;
    if arr.len() != 4 {
        bail!("{key} has {} entries, not 4", arr.len());
    }
    let mut sections = [0u32; 4];
    for (i, (s, e)) in sections.iter_mut().zip(arr).enumerate() {
        *s = section(format!("{key}[{i}] = {e:?}"), e.as_u64())?;
    }
    Ok(sections)
}

/// Interleaved M-RoPE sections that rotate every one of `pairs` pairs (none to the fourth
/// stream), as the real qwen35 files' `[11, 11, 10, 0]` does at 32: test fixtures give their
/// qwen35 models these.
#[cfg(test)]
pub fn qwen35_text_sections(pairs: usize) -> [u32; 4] {
    let p = pairs as u32;
    [p.div_ceil(3), (p + 1) / 3, p / 3, 0]
}

/// The first of `pairs` rotary pairs that ggml's interleaved M-RoPE (`ggml_mrope_cache_init`,
/// `is_imrope`) gives to the fourth stream for these `sections`, or `None` when every pair takes
/// one of the first three. Pair `j`'s sector is `j % Σsections`; a sector `≡ 1 (mod 3)` below
/// `3·sections[1]` takes the second stream, `≡ 2` below `3·sections[2]` the third, `≡ 0` below
/// `3·sections[0]` the first, and any other the fourth. Text feeds `(p, p, p, 0)`, so the first
/// three rotate alike and the fourth not at all. All-zero sections are `Some(0)`: ggml would
/// divide by zero. The arithmetic is in `u64` over `u32` sections, so neither the sum of four nor
/// three times one can overflow.
pub(super) fn imrope_unrotated_pair(sections: [u32; 4], pairs: usize) -> Option<usize> {
    let sections = sections.map(u64::from);
    let total: u64 = sections.iter().sum();
    if total == 0 {
        return (pairs > 0).then_some(0);
    }
    (0..pairs).find(|&j| {
        let sector = j as u64 % total;
        let lane = match sector % 3 {
            1 => sections[1],
            2 => sections[2],
            _ => sections[0],
        };
        sector >= 3 * lane
    })
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl ArchCtx<'_> {
    /// `qwen35` / `qwen4exp` / `qwen3next`'s `full_attention_interval`; `0` on every other arch.
    pub(super) fn full_attn_interval(&self) -> Result<usize> {
        let Self {
            g,
            qwen35,
            qwen4exp,
            qwen3next,
            ..
        } = *self;
        let mk = |k: &str| self.mk(k);
        // Positive: `qwen35.cpp`, `qwen4exp.cpp` and `qwen3next.cpp` place layers by
        // `(i + 1) % full_attn_interval`, which a zero turns into a division by zero there and
        // into "every layer recurrent" here.
        let full_attn_interval = if qwen35 || qwen4exp || qwen3next {
            let key = mk("full_attention_interval");
            match meta_u64(g, &key)? {
                Some(value) => positive_model_dimension(&key, value)?,
                None => 4,
            }
        } else {
            0
        };
        Ok(full_attn_interval)
    }

    /// `qwen35` / `qwen4exp` / `qwen3next`'s
    /// `(ssm_d_conv, ssm_d_state, ssm_d_inner, ssm_n_group, ssm_dt_rank)`;
    /// zero on every other arch.
    pub(super) fn ssm_dims(&self) -> Result<(usize, usize, usize, usize, usize)> {
        let Self {
            g,
            qwen35,
            qwen4exp,
            qwen3next,
            nemotron_h,
            falcon_h1,
            granite_hybrid,
            plamo2,
            zonos3,
            ..
        } = *self;
        let mk = |k: &str| self.mk(k);
        // qwen35 / qwen4exp / qwen3next / zonos3 (gated-DeltaNet hybrid) and nemotron_h /
        // falcon-h1 / granitehybrid / plamo2 (Mamba-2 hybrid) extras. These metadata keys sit
        // directly under `{arch}.*` (NOT `{arch}.attention.*`).
        let (ssm_d_conv, ssm_d_state, ssm_d_inner, ssm_n_group, ssm_dt_rank) = if qwen35
            || qwen4exp
            || qwen3next
            || zonos3
            || nemotron_h
            || falcon_h1
            || granite_hybrid
            || plamo2
        {
            let req = |k: &str| -> Result<usize> {
                let key = mk(k);
                let value = meta_u64(g, &key)?.with_context(|| format!("{} {k}", self.arch))?;
                if qwen4exp
                    || qwen3next
                    || zonos3
                    || nemotron_h
                    || falcon_h1
                    || granite_hybrid
                    || (plamo2 && k != "ssm.group_count")
                {
                    positive_model_dimension(&key, value)
                } else {
                    model_number(&key, value)
                }
            };
            (
                // Positive: the conv state keeps `ssm_d_conv - 1` past steps.
                positive_model_dimension(
                    &mk("ssm.conv_kernel"),
                    meta_u64(g, &mk("ssm.conv_kernel"))?
                        .with_context(|| format!("{} ssm.conv_kernel", self.arch))?,
                )?,
                req("ssm.state_size")?,
                req("ssm.inner_size")?,
                req("ssm.group_count")?,
                req("ssm.time_step_rank")?,
            )
        } else {
            (0, 0, 0, 0, 0)
        };
        // The conv channels, the recurrent state and the conv history
        // ([`Config::q35_conv_channels`], [`Config::recurrent_state_elems`]) are products of these.
        let channels = infr_gguf::qwen35_conv_channels(ssm_d_inner, ssm_n_group, ssm_d_state);
        if !size_fits(channels) {
            bail!(
                "{} = {ssm_n_group}, {} = {ssm_d_state} and {} = {ssm_d_inner} make conv channels \
                 that do not fit 32 bits",
                mk("ssm.group_count"),
                mk("ssm.state_size"),
                mk("ssm.inner_size"),
            );
        }
        if !size_fits(ssm_d_state.checked_mul(ssm_d_inner)) {
            bail!(
                "{} = {ssm_d_state} and {} = {ssm_d_inner} make a recurrent state that does not \
                 fit 32 bits",
                mk("ssm.state_size"),
                mk("ssm.inner_size"),
            );
        }
        let history = ssm_d_conv.saturating_sub(1);
        if !size_fits(channels.and_then(|channels| history.checked_mul(channels))) {
            bail!(
                "{} = {ssm_d_conv} makes a conv history that does not fit 32 bits",
                mk("ssm.conv_kernel"),
            );
        }
        Ok((
            ssm_d_conv,
            ssm_d_state,
            ssm_d_inner,
            ssm_n_group,
            ssm_dt_rank,
        ))
    }
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl Config {
    /// qwen35: whether layer `il` is one of the FULL-attention layers (vs gated-DeltaNet linear
    /// attention). `false` for every non-qwen35 model. Mirrors the old seam's `Cfg::is_attn_layer`.
    pub fn is_qwen35_attn_layer(&self, il: usize) -> bool {
        self.qwen35
            && self.full_attn_interval > 0
            && (il + 1).is_multiple_of(self.full_attn_interval)
    }

    /// qwen35: whether layer `il` is a gated-DeltaNet linear-attention layer (see
    /// `docs/models/qwen35.md`): a wholly different mixer, no q/k/v/qk_norm/attn_output/bias at
    /// all. `false` for every non-qwen35 model.
    pub(crate) fn is_qwen35_delta_layer(&self, il: usize) -> bool {
        self.qwen35 && !self.is_qwen35_attn_layer(il)
    }

    /// qwen35 gated-DeltaNet derived dims (see `docs/models/qwen35.md`) — ports of the old seam's `Cfg`
    /// helpers of the same name, now living on the shared `Config`.
    pub fn q35_num_k_heads(&self) -> usize {
        self.ssm_n_group
    }

    pub fn q35_num_v_heads(&self) -> usize {
        self.ssm_dt_rank
    }

    pub fn q35_head_k_dim(&self) -> usize {
        self.ssm_d_state
    }

    pub fn q35_head_v_dim(&self) -> usize {
        self.ssm_d_inner / self.ssm_dt_rank.max(1)
    }

    pub fn q35_conv_channels(&self) -> usize {
        infr_gguf::qwen35_conv_channels(self.ssm_d_inner, self.ssm_n_group, self.ssm_d_state)
            .expect("`ArchCtx::ssm_dims` holds the conv channels to 32 bits")
    }
}
