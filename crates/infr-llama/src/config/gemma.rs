//! The gemma family's reader: sliding windows, per-kind heads and diffusion-gemma's keys.

use super::ArchCtx;
use super::dimensions::{
    KvHeadsKey, kv_heads_dimension, loop_count, model_number, positive_model_dimension,
    read_kv_heads_key,
};
use super::rope::{even_rope_dimension, rope_dimension_count};
use crate::{check_per_layer_len, meta_f64, meta_u32, meta_u64, meta_value_kind};
use anyhow::{Context, Result, bail};
use infr_core::WeightSource;
use infr_core::loader::MetaValue;
use infr_gguf::Gguf;

/// gemma4's and diffusion-gemma's `{arch}.attention.head_count_kv` (`key`, see
/// [`read_kv_heads_key`]) over the model's `n_layer` layers, as `(full-attention count,
/// sliding-window count)`.
///
/// The reference builds each layer at its own entry (`n_head_kv(il)`); infr builds every
/// sliding-window layer (`window(il)`) at one count and every full-attention layer at another, so
/// each entry must agree with the first layer of its kind, and a file whose entries do not is
/// refused by name rather than built at counts it does not carry.
pub(super) fn gemma4_kv_heads(
    g: &dyn WeightSource,
    key: &str,
    n_layer: usize,
    window: impl Fn(usize) -> bool,
    head_key: &str,
    n_head: usize,
) -> Result<(usize, usize)> {
    let values = match read_kv_heads_key(g, key, n_layer, head_key, n_head)? {
        KvHeadsKey::Uniform(heads) => return Ok((heads, heads)),
        KvHeadsKey::PerLayer(values) => values,
    };
    let (mut full, mut swa) = (None, None);
    for (layer, value) in values.iter().enumerate() {
        let entry = format!("{key}[{layer}]");
        let heads = kv_heads_dimension(&entry, value, "an integer", head_key, n_head)?;
        let (kind, count) = if window(layer) {
            ("sliding-window", &mut swa)
        } else {
            ("full-attention", &mut full)
        };
        match *count {
            Some(first) if first != heads => bail!(
                "{entry} = {heads}: {kind} layers with {first} and {heads} KV heads are not \
                 supported"
            ),
            _ => *count = Some(heads),
        }
    }
    // A model with layers of one kind only sizes nothing by the other's count; it takes the one
    // count the file has.
    let full = full.or(swa).unwrap_or(n_head);
    Ok((full, swa.unwrap_or(full)))
}

/// gemma's per-layer `attention.sliding_window_pattern` (`key`, `true` on a sliding-window layer),
/// held to the period infr reads from it (`pattern`, one past its first `false`): infr places
/// sliding-window layers by that period alone ([`periodic_swa_layer`]), so an array with one
/// entry per layer that says otherwise anywhere is refused by name, at the first entry that
/// breaks the period, rather than built with other layers windowed than it declares.
fn check_swa_pattern_periodic(
    key: &str,
    arr: &[MetaValue],
    n_layer: usize,
    pattern: usize,
) -> Result<()> {
    check_per_layer_len(key, arr.len(), n_layer)?;
    for (il, v) in arr.iter().enumerate() {
        let MetaValue::Bool(window) = *v else {
            bail!("{key}[{il}] holds {v:?}, not a bool");
        };
        // Any positive window: only the period decides here.
        if window != periodic_swa_layer(il, 1, pattern) {
            bail!(
                "{key}[{il}] = {window} breaks the period of {pattern} layers infr reads from \
                 the array (its first `false` entry); infr places sliding-window layers by that \
                 period only"
            );
        }
    }
    Ok(())
}

/// Whether layer `il` of a model that interleaves sliding-window attention on a fixed period is a
/// sliding-window layer: every layer but each `swa_pattern`-th, when the model has a window.
pub(super) fn periodic_swa_layer(il: usize, swa_window: usize, swa_pattern: usize) -> bool {
    swa_window > 0 && swa_pattern > 1 && !(il + 1).is_multiple_of(swa_pattern)
}

/// The `linear` scaling factor a gemma3 file declares for its global layers, or `1.0` for none
/// (llama.cpp's `load_hparams`: an absent type is `linear`, the factor is `rope.scaling.factor`
/// else `rope.scale_linear`, and an absent or zero one is no scaling). Any other type is left to
/// [`super::refusals::refuse_unapplied_rope`]. Other archs read `1.0`: their `linear` stays
/// refused.
pub(super) fn gemma3_linear_factor(g: &Gguf, arch: &str) -> Result<f32> {
    if arch != crate::arch::GEMMA3 {
        return Ok(1.0);
    }
    let mk = |k: &str| format!("{arch}.{k}");
    let type_key = mk("rope.scaling.type");
    let ty = match g.metadata().get(&type_key) {
        None => "linear",
        Some(v) => {
            let Some(s) = v.as_str() else {
                bail!("{type_key} is {}, not a string", meta_value_kind(v));
            };
            s
        }
    };
    if ty != "linear" {
        return Ok(1.0);
    }
    Ok(match meta_f64(g, &mk("rope.scaling.factor"))? {
        Some(f) => Some(f),
        None => meta_f64(g, &mk("rope.scale_linear"))?,
    }
    .filter(|&f| f != 0.0)
    .map_or(1.0, |f| f as f32))
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl ArchCtx<'_> {
    /// `(head_dim, rope_dim, head_dim_swa, rope_dim_swa)`: gemma4's sliding-window layers have
    /// their own, every other arch repeats the full layers'.
    pub(super) fn swa_head_dims(
        &self,
        head_dim: usize,
        rope_dim: usize,
    ) -> Result<(usize, usize, usize, usize)> {
        let Self {
            g,
            gemma4,
            gemma4_assistant,
            step35,
            ..
        } = *self;
        let mk = |k: &str| self.mk(k);
        let (head_dim, rope_dim, head_dim_swa, rope_dim_swa) = if gemma4 || gemma4_assistant {
            let hd_full = head_dim;
            let swa_key = mk("attention.key_length_swa");
            let hd_swa = match meta_u64(g, &swa_key)? {
                Some(value) => positive_model_dimension(&swa_key, value)?,
                None => hd_full,
            };
            let rd_full = rope_dim;
            let rd_swa_key = mk("rope.dimension_count_swa");
            let rd_swa = rope_dimension_count(
                &rd_swa_key,
                meta_u64(g, &rd_swa_key)?.unwrap_or(hd_swa as u64),
                hd_swa,
            )?;
            (hd_full, rd_full, hd_swa, rd_swa)
        } else if step35 {
            // `step35.cpp::load_arch_hparams`: full_attention layers use half of
            // `rope.dimension_count`, while SWA layers keep `rope.dimension_count_swa`
            // (defaulting to the unhalved `rope.dimension_count`).
            let hd_full = head_dim;
            let swa_key = mk("attention.key_length_swa");
            let hd_swa = match meta_u64(g, &swa_key)? {
                Some(value) => positive_model_dimension(&swa_key, value)?,
                None => hd_full,
            };
            let rd_full = even_rope_dimension(&mk("rope.dimension_count"), (rope_dim / 2) as u64)?;
            let rd_swa_key = mk("rope.dimension_count_swa");
            let rd_swa = rope_dimension_count(
                &rd_swa_key,
                meta_u64(g, &rd_swa_key)?.unwrap_or(rope_dim as u64),
                hd_swa,
            )?;
            (hd_full, rd_full, hd_swa, rd_swa)
        } else {
            (head_dim, rope_dim, head_dim, rope_dim)
        };
        Ok((head_dim, rope_dim, head_dim_swa, rope_dim_swa))
    }

    /// diffusion-gemma's `(canvas_length, mask_token_id)`; zero on every other arch.
    pub(super) fn diffusion_canvas(&self) -> Result<(usize, u32)> {
        let Self {
            g, diffusion_gemma, ..
        } = *self;
        // diffusion-gemma's canvas/mask keys sit at the TOP level (`diffusion.*` /
        // `tokenizer.ggml.*`), not namespaced under `{arch}.*` like everything else above —
        // matches the reference loader (`diffusion-gemma.cpp: load_arch_hparams`) verbatim.
        let canvas_length = if diffusion_gemma {
            let cl = meta_u64(g, "diffusion.canvas_length")?.context("diffusion.canvas_length")?;
            let cl = model_number("diffusion.canvas_length", cl)?;
            if cl == 0 {
                bail!("DiffusionGemma requires a positive diffusion.canvas_length");
            }
            cl
        } else {
            0
        };
        let mask_token_id = if diffusion_gemma {
            meta_u32(g, "tokenizer.ggml.mask_token_id")?.unwrap_or(4)
        } else {
            0
        };
        Ok((canvas_length, mask_token_id))
    }

    /// diffusion-gemma's entropy-bound sampler parameters, in the order of the `Config::eb_*`
    /// fields; zero on every other arch.
    pub(super) fn diffusion_sampler(&self) -> Result<(usize, f32, f32, f32, usize, f32)> {
        let Self {
            g, diffusion_gemma, ..
        } = *self;
        // Entropy-bound sampler params (`diffusion.eb_*`), fallbacks matching
        // `diffusion-cli.cpp`'s `meta_f`/`meta_i` defaults exactly.
        let (
            eb_max_steps,
            eb_t_min,
            eb_t_max,
            eb_entropy_bound,
            eb_stability_threshold,
            eb_confidence_threshold,
        ) = if diffusion_gemma {
            (
                loop_count(
                    "diffusion.eb_max_steps",
                    meta_u64(g, "diffusion.eb_max_steps")?.unwrap_or(48),
                )?,
                meta_f64(g, "diffusion.eb_t_min")?.unwrap_or(0.4) as f32,
                meta_f64(g, "diffusion.eb_t_max")?.unwrap_or(0.8) as f32,
                meta_f64(g, "diffusion.eb_entropy_bound")?.unwrap_or(0.1) as f32,
                meta_u64(g, "diffusion.eb_stability_threshold")?.unwrap_or(1) as usize,
                meta_f64(g, "diffusion.eb_confidence_threshold")?.unwrap_or(0.005) as f32,
            )
        } else {
            (0, 0.0, 0.0, 0.0, 0, 0.0)
        };
        Ok((
            eb_max_steps,
            eb_t_min,
            eb_t_max,
            eb_entropy_bound,
            eb_stability_threshold,
            eb_confidence_threshold,
        ))
    }

    /// The period of the sliding-window layer pattern; `0` where the arch has no period.
    pub(super) fn swa_pattern(&self, swa_window: usize, n_layer: usize) -> Result<usize> {
        let Self {
            g,
            deepseek4,
            lfm2,
            lfm3,
            mimo2,
            gpt_oss,
            step35,
            hy_v4_flash,
            cohere2,
            afmoe,
            dots3note,
            gemma3n,
            modern_bert,
            dflash,
            gemma4_assistant,
            moshi,
            ..
        } = *self;
        let mk = |k: &str| self.mk(k);
        // The period of a file that names none: `openai-moe.cpp` loads 2, gemma3n loads 5, gemma 6.
        let default_pattern = if gpt_oss {
            2
        } else if gemma3n {
            5
        } else {
            6
        };
        // deepseek4 keeps `swa_pattern` at 0: the field means "every p-th layer is FULL", and V4
        // has no full layers (`set_swa_pattern(0)`). `Config::is_swa_layer` special-cases the arch
        // instead — reading `attention.sliding_window_pattern` here would invent a period the file
        // does not declare and make five layers in six look full.
        // LFM3, mimo2, step35, hy_v4_flash, cohere2/cohere2moe, and afmoe name each layer instead
        // (`swa_layers` below), so they have no period either.
        let swa_pattern = if swa_window == 0
            || deepseek4
            || lfm2
            || lfm3
            || mimo2
            || step35
            || hy_v4_flash
            || cohere2
            || afmoe
            || dots3note
            || modern_bert
            || dflash
            || gemma4_assistant
            || moshi
        {
            0
        } else if let Some(arr) = g
            .metadata()
            .get(&mk("attention.sliding_window_pattern"))
            .and_then(MetaValue::as_arr)
        {
            let pattern = arr
                .iter()
                .position(|v| matches!(v, MetaValue::Bool(false)))
                .map_or(default_pattern, |i| i + 1);
            check_swa_pattern_periodic(
                &mk("attention.sliding_window_pattern"),
                arr,
                n_layer,
                pattern,
            )?;
            pattern
        } else {
            let key = mk("attention.sliding_window_pattern");
            let pattern = meta_u64(g, &key)?.unwrap_or(default_pattern as u64) as usize;
            // A period of 0 slides every layer in llama.cpp (`set_swa_pattern(0)`), which
            // `periodic_swa_layer` cannot say.
            if gpt_oss && pattern == 0 {
                bail!("{key} = 0 (every layer sliding-window) is not supported");
            }
            pattern
        };
        Ok(swa_pattern)
    }

    /// gemma4's `(final_softcap, n_embd_per_layer, n_layer_kv_from_start)`; `(0.0, 0, n_layer)` on
    /// every other arch.
    pub(super) fn gemma4_keys(&self, n_layer: usize) -> Result<(f32, usize, usize)> {
        let Self {
            g,
            gemma4,
            gemma_embedding2,
            ..
        } = *self;
        let mk = |k: &str| self.mk(k);
        let final_softcap = if gemma4 && !gemma_embedding2 {
            meta_f64(g, &mk("final_logit_softcapping"))?.unwrap_or(0.0) as f32
        } else {
            0.0
        };
        let n_embd_per_layer = if gemma4 {
            self.opt_number("embedding_length_per_layer_input")?
        } else {
            0
        };
        let n_layer_kv_from_start = if gemma4 && !gemma_embedding2 {
            let key = mk("attention.shared_kv_layers");
            let shared = meta_u64(g, &key)?.unwrap_or(0) as usize;
            let own = n_layer.saturating_sub(shared);
            // `kv_src_layer` points an SWA shared layer at the own-KV layer BEFORE the last one,
            // so any sharing needs at least that many own-KV layers or the index underflows.
            if shared > 0 && own < 2 {
                bail!("{key} = {shared} leaves {own} of {n_layer} layers with their own KV");
            }
            own
        } else {
            n_layer
        };
        Ok((final_softcap, n_embd_per_layer, n_layer_kv_from_start))
    }
}
