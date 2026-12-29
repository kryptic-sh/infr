//! The readers of a model's dimensions and KV head counts, with their refusals.

use super::Config;
use crate::check_per_layer_len;
use anyhow::{Context, Result, bail};
use infr_core::WeightSource;
use infr_core::loader::MetaValue;

/// A count or width from `key`, held to 32 bits: the graph's ops carry their dimensions as `u32`
/// and a wider value would truncate there (a 2^32 head count to 0), and a product of two such
/// values cannot overflow.
pub(super) fn model_number(key: &str, value: u64) -> Result<usize> {
    let Ok(value) = u32::try_from(value) else {
        bail!("{key} = {value} does not fit 32 bits");
    };
    Ok(value as usize)
}

/// A [`model_number`] that is a dimension (a head count, a head dimension, a width): positive.
pub(super) fn positive_model_dimension(key: &str, value: u64) -> Result<usize> {
    let value = model_number(key, value)?;
    if value == 0 {
        bail!("{key} must be positive");
    }
    Ok(value)
}

/// The count up to which [`held_count`] takes a file's word: reserving that much costs little.
const UNHELD_COUNT_MAX: usize = 1024;

/// A count the loader reserves memory by, refused when it is past both [`UNHELD_COUNT_MAX`] and
/// `held`, what the file carries to back it (`what` names that).
pub(super) fn held_count(key: &str, value: usize, held: usize, what: &str) -> Result<usize> {
    if value > held.max(UNHELD_COUNT_MAX) {
        bail!("{key} = {value} is more than the file's {what} ({held}) can back");
    }
    Ok(value)
}

/// The largest dimension any tensor of `g` has: what backs a count that sizes a tensor's side
/// (experts, rotary pairs).
pub(super) fn largest_tensor_dimension(g: &dyn WeightSource) -> usize {
    g.tensors()
        .iter()
        .flat_map(|t| t.shape.iter().copied())
        .max()
        .unwrap_or(0)
}

/// Whether a size fits the 32 bits the graph's ops carry sizes in; `None` is one that did not fit
/// a `usize` either.
pub(super) fn size_fits(size: Option<usize>) -> bool {
    size.is_some_and(|size| u32::try_from(size).is_ok())
}

/// The ceiling on a count the engine loops over at every step, far above what a real file holds.
pub(super) const LOOP_COUNT_MAX: usize = 4096;

/// A [`model_number`] the engine loops over, held to [`LOOP_COUNT_MAX`].
pub(super) fn loop_count(key: &str, value: u64) -> Result<usize> {
    let value = model_number(key, value)?;
    if value > LOOP_COUNT_MAX {
        bail!("{key} = {value} is more than {LOOP_COUNT_MAX}");
    }
    Ok(value)
}

/// Refuse a model whose graph would size a tensor by more than 32 bits. Each entry names the
/// file's values and the product the graph takes of them; the query rows (`heads x head
/// dimension`) are held where the head dimensions are read.
pub(super) fn check_size_products(arch: &str, c: &Config) -> Result<()> {
    let gate = if c.attn_out_gate { 2 } else { 0 };
    let kv_row = c.kv_lora_rank.checked_add(c.qk_rope_dim);
    let shortconv = c.shortconv_l_cache.saturating_sub(1);
    let pair = |a: (&str, usize), b: (&str, usize), size: Option<usize>| {
        if size_fits(size) {
            return Ok(());
        }
        bail!(
            "{arch}: {} = {} and {} = {} make a size that does not fit 32 bits",
            a.0,
            a.1,
            b.0,
            b.1
        )
    };
    let product = |a: (&str, usize), b: (&str, usize)| pair(a, b, a.1.checked_mul(b.1));
    let heads = ("attention.head_count", c.n_head);
    let embd = ("embedding_length", c.n_embd);
    let vocab = ("token_embd.weight rows", c.vocab);
    let hc = ("hyper_connection.count", c.hc_mult);
    // The gated q row is `2 x heads x head dimension`.
    pair(
        heads,
        ("attention.key_length", c.head_dim),
        (gate * c.n_head).checked_mul(c.head_dim),
    )?;
    product(heads, ("attention.value_length_mla", c.v_head_dim))?;
    product(
        ("attention.indexer.head_count", c.indexer_n_head),
        ("attention.indexer.key_length", c.indexer_head_size),
    )?;
    product(
        ("attention.output_group_count", c.o_group_count),
        ("attention.output_lora_rank", c.o_lora_rank),
    )?;
    product(hc, embd)?;
    // The stream-mixing matrices are `(count + 2) x count`.
    pair(hc, hc, c.hc_mult.saturating_add(2).checked_mul(c.hc_mult))?;
    product(vocab, embd)?;
    if c.draft_vocab > 0 {
        product(("d2t[0]", c.draft_vocab), embd)?;
    }
    if c.eagle3 && c.target_hidden_size > 0 {
        let tgt3 = c.target_hidden_size.checked_mul(3);
        pair(
            (
                "eagle3.target_hidden_size * 3",
                c.target_hidden_size.saturating_mul(3),
            ),
            embd,
            tgt3.and_then(|v| v.checked_mul(c.n_embd)),
        )?;
    }
    if c.dflash && !c.target_layers.is_empty() {
        let tgt_inp = c.target_layers.len().checked_mul(c.n_embd);
        pair(
            (
                "dflash.target_layers * n_embd",
                c.target_layers.len().saturating_mul(c.n_embd),
            ),
            embd,
            tgt_inp.and_then(|v| v.checked_mul(c.n_embd)),
        )?;
    }
    product(vocab, ("diffusion.canvas_length", c.canvas_length))?;
    product(
        ("embedding_length_per_layer_input", c.n_embd_per_layer),
        ("block_count", c.n_layer),
    )?;
    if let Some(ple) = &c.qwen4_ple {
        product(
            ("ple.head_count", ple.head_count),
            ("embedding_length_per_layer_input", ple.head_dim),
        )?;
        let ple_hist = ple
            .conv_kernel
            .saturating_sub(1)
            .checked_mul(ple.ngram_size);
        let hc_dim = c.hc_mult.checked_mul(c.n_embd);
        pair(
            (
                "ple.conv_kernel * ple.ngram_size",
                ple_hist.unwrap_or(usize::MAX),
            ),
            (
                "hyper_connection.count * embedding_length",
                hc_dim.unwrap_or(usize::MAX),
            ),
            ple_hist.and_then(|h| h.checked_mul(hc_dim?)),
        )?;
    }
    if let Some(engram) = &c.dsv41_engram {
        let row_w = engram.head_count.checked_mul(engram.head_dim);
        pair(
            ("ple.head_count", engram.head_count),
            ("embedding_length_per_layer_input", engram.head_dim),
            row_w,
        )?;
        pair(
            ("ple.layers.len", engram.layers.len()),
            ("engram_row_width", row_w.unwrap_or(usize::MAX)),
            row_w.and_then(|w| engram.layers.len().checked_mul(w)),
        )?;
        product(("engram_hc_inputs", c.hc_mult.saturating_add(1)), embd)?;
    }
    // The history holds one token less than the cache length.
    pair(
        ("shortconv.l_cache", c.shortconv_l_cache),
        embd,
        shortconv.checked_mul(c.n_embd),
    )?;
    if c.kimi_linear || c.kimi_k3 || c.glm5_next || c.bailingmoe3 {
        let conv_channels = c.n_head.checked_mul(c.kda_head_dim);
        let conv_history = c.ssm_d_conv.saturating_sub(1);
        pair(
            ("ssm.conv_kernel * 3", conv_history.saturating_mul(3)),
            (
                "head_count * kda.head_dim",
                conv_channels.unwrap_or(usize::MAX),
            ),
            conv_channels.and_then(|cc| cc.checked_mul(3)?.checked_mul(conv_history)),
        )?;
        let state_per_head = c.kda_head_dim.checked_mul(c.kda_head_dim);
        pair(
            heads,
            ("kda.head_dim^2", state_per_head.unwrap_or(usize::MAX)),
            state_per_head.and_then(|s| c.n_head.checked_mul(s)),
        )?;
        if c.attn_res_block_size > 0 {
            let max_ckpt = c.n_layer.div_ceil(c.attn_res_block_size);
            product(("attn_res checkpoint count", max_ckpt), embd)?;
        }
        if c.moe_latent_size > 0 {
            product(("expert_latent_length", c.moe_latent_size), embd)?;
            if let Some(mc) = c.moe {
                product(
                    ("expert_latent_length", c.moe_latent_size),
                    ("expert_feed_forward_length", mc.n_ff_exp),
                )?;
            }
        }
    }
    if c.zonos3 {
        let max_ckpt = c.n_layer.saturating_mul(2);
        product(("2 * block_count", max_ckpt), embd)?;
        product(("moe_latent_size", c.moe_latent_size), embd)?;
        if let Some(mc) = c.moe {
            product(
                ("moe_latent_size", c.moe_latent_size),
                ("expert_feed_forward_length", mc.n_ff_exp),
            )?;
        }
    }
    if (c.nemotron_h || c.falcon_h1 || c.granite_hybrid || c.plamo2)
        && !size_fits(Some(c.mamba2_in_proj_dim()))
    {
        bail!(
            "{arch}: Mamba-2 in_proj width ({}) does not fit 32 bits",
            c.mamba2_in_proj_dim()
        );
    }
    if c.nemotron_h || c.falcon_h1 || c.granite_hybrid || c.plamo2 {
        let conv_hist = c.ssm_d_conv.saturating_sub(1);
        pair(
            ("ssm.conv_kernel", c.ssm_d_conv),
            ("ssm.inner_size + 2*group*state", c.q35_conv_channels()),
            conv_hist.checked_mul(c.q35_conv_channels()),
        )?;
        product(
            ("ssm.inner_size", c.ssm_d_inner),
            ("ssm.state_size", c.ssm_d_state),
        )?;
        if c.plamo2 {
            let bcdt_w = c
                .ssm_d_state
                .checked_mul(2)
                .and_then(|s2| s2.checked_add(c.plamo2_dt_dim()));
            if !size_fits(bcdt_w) {
                bail!("{arch}: Mamba-2 ssm_x output width does not fit 32 bits");
            }
        }
    }
    pair(
        ("attention.kv_lora_rank", c.kv_lora_rank),
        ("rope.dimension_count", c.qk_rope_dim),
        kv_row,
    )
}

/// The KV head count `value` read from `entry` (the key, with the layer for a per-layer array),
/// held to the query head count `n_head` that `head_key` names. Every backend's attention maps
/// query head `h` to KV head `h / (n_head / n_kv)`: a count above the query head count divides by
/// zero there, and one that does not divide it reads K and V heads past the cache. So a count that
/// is zero, too wide for [`positive_model_dimension`], or that does not divide the query head
/// count, is refused by name.
pub(super) fn kv_heads_count(
    entry: &str,
    value: u64,
    head_key: &str,
    n_head: usize,
) -> Result<usize> {
    let n_kv = positive_model_dimension(entry, value)?;
    if !n_head.is_multiple_of(n_kv) {
        bail!("{entry} = {n_kv} does not divide {head_key} = {n_head}");
    }
    Ok(n_kv)
}

/// [`kv_heads_count`] for a metadata `value`: a negative integer is refused as not positive, and
/// any other value that is not an unsigned integer as not being `wrong_type`.
pub(super) fn kv_heads_dimension(
    entry: &str,
    value: &MetaValue,
    wrong_type: &str,
    head_key: &str,
    n_head: usize,
) -> Result<usize> {
    let value = match value {
        MetaValue::I64(v) if *v < 0 => bail!("{entry} must be positive"),
        v => v
            .as_u64()
            .with_context(|| format!("{entry} must be {wrong_type}"))?,
    };
    kv_heads_count(entry, value, head_key, n_head)
}

/// What `{arch}.attention.head_count_kv` (`key`) holds, read the way the reference's generic
/// loader reads it (`llama_model::load_hparams`: `get_key_or_arr` over `n_layer` entries,
/// defaulting to the query head count `n_head` that `head_key` names).
pub(super) enum KvHeadsKey<'a> {
    /// Every layer's count: the scalar, or `n_head` when the key is absent.
    Uniform(usize),
    /// One entry per layer, its length checked, each entry still to be read with
    /// [`kv_heads_dimension`] by the caller, which knows which layers it builds.
    PerLayer(&'a [MetaValue]),
}

pub(super) fn read_kv_heads_key<'a>(
    g: &'a dyn WeightSource,
    key: &str,
    n_layer: usize,
    head_key: &str,
    n_head: usize,
) -> Result<KvHeadsKey<'a>> {
    let Some(value) = g.metadata().get(key) else {
        return Ok(KvHeadsKey::Uniform(n_head));
    };
    let MetaValue::Arr(values) = value else {
        let wrong_type = "an integer or per-layer array";
        return kv_heads_dimension(key, value, wrong_type, head_key, n_head)
            .map(KvHeadsKey::Uniform);
    };
    check_per_layer_len(key, values.len(), n_layer)?;
    Ok(KvHeadsKey::PerLayer(values))
}

/// The model's KV head count from `{arch}.attention.head_count_kv` (`key`, see
/// [`read_kv_heads_key`]) over `n_layer_all` blocks.
///
/// infr builds every attention layer with one count, so an array is accepted when the blocks
/// `attention(il)` names agree on one count. The other blocks' entries are not read here: a
/// Qwen3.5 file writes 0 for its recurrent layers. That is wider than the reference accepts (its
/// qwen35 graph shapes K and V by block 0's entry), never narrower.
pub(super) fn kv_head_count(
    g: &dyn WeightSource,
    key: &str,
    n_layer_all: usize,
    attention: impl Fn(usize) -> bool,
    head_key: &str,
    n_head: usize,
) -> Result<usize> {
    let values = match read_kv_heads_key(g, key, n_layer_all, head_key, n_head)? {
        KvHeadsKey::Uniform(heads) => return Ok(heads),
        KvHeadsKey::PerLayer(values) => values,
    };
    let mut count = None;
    for (layer, value) in values.iter().enumerate().filter(|&(il, _)| attention(il)) {
        let entry = format!("{key}[{layer}]");
        let heads = kv_heads_dimension(&entry, value, "an integer", head_key, n_head)?;
        match count {
            Some(first) if first != heads => {
                bail!("{key}: attention layers with {first} and {heads} KV heads are not supported")
            }
            _ => count = Some(heads),
        }
    }
    count.with_context(|| format!("{key}: no attention layer"))
}
