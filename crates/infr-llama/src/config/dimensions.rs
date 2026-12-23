//! The readers of a model's dimensions and KV head counts, with their refusals.

use super::Config;
use crate::check_per_layer_len;
use anyhow::{bail, Context, Result};
use infr_core::loader::MetaValue;
use infr_core::WeightSource;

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

/// Refuse a model whose graph would size a tensor by more than 32 bits: the ops carry their sizes
/// as `u32`. Each entry is a product the graph takes of the model's own widths; the query rows
/// (`heads x head dimension`) are held where the head dimensions are read.
pub(super) fn check_size_products(arch: &str, c: &Config) -> Result<()> {
    let gate_heads = if c.attn_out_gate { 2 * c.n_head } else { 0 };
    let heads = "attention.head_count";
    let embd = "embedding_length";
    let vocab = "vocabulary";
    let hc = "hyper_connection.count";
    #[rustfmt::skip]
    let products = [
        ("gated attention.head_count", gate_heads, "attention.key_length", c.head_dim),
        (heads, c.n_head, "attention.value_length_mla", c.v_head_dim),
        ("attention.indexer.head_count", c.indexer_n_head,
         "attention.indexer.key_length", c.indexer_head_size),
        ("attention.output_group_count", c.o_group_count,
         "attention.output_lora_rank", c.o_lora_rank),
        (hc, c.hc_mult, embd, c.n_embd),
        (hc, c.hc_mult, "hyper_connection.count + 2", c.hc_mult + 2),
        (vocab, c.vocab, embd, c.n_embd),
        (vocab, c.vocab, "diffusion.canvas_length", c.canvas_length),
        ("embedding_length_per_layer_input", c.n_embd_per_layer, "block_count", c.n_layer),
        ("short convolution history", c.shortconv_l_cache.saturating_sub(1), embd, c.n_embd),
        ("attention.kv_lora_rank + rope.dimension_count", c.kv_lora_rank + c.qk_rope_dim,
         "one row", 1),
    ];
    for (a_name, a, b_name, b) in products {
        if !matches!(a.checked_mul(b).map(u32::try_from), Some(Ok(_))) {
            bail!("{arch}: {a_name} = {a} times {b_name} = {b} does not fit 32 bits");
        }
    }
    Ok(())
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
