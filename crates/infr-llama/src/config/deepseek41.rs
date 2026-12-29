//! The `deepseek41` reader: shared KV/indexer source layers, optional candidate-block
//! selection, and Engram PLE n-gram hash embedding modules (`src/models/deepseek41.cpp`).

use super::ArchCtx;
use super::dimensions::{model_number, positive_model_dimension};
use super::qwen4exp::{MAX_PLE_HEADS, MAX_PLE_NGRAM};
use crate::{md_arr, md_u64_arr, meta_u32, meta_u64, meta_value_kind};
use anyhow::{Context, Result, bail};
use infr_core::WeightSource;
use infr_core::loader::MetaValue;

/// DeepSeek V4.1 Engram per-layer n-gram hash embedding configuration, read when
/// `{arch}.ple.layers` is present and non-empty (`None` otherwise).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Dsv41EngramConfig {
    /// Strictly increasing trunk layer indices carrying an Engram module (`ple.layers`).
    pub layers: Vec<usize>,
    /// Maximum n-gram window size (`ple.ngram_size`, `>= 2`).
    pub ngram_size: usize,
    /// Hash heads per n-gram order (`ple.heads_per_ngram`).
    pub heads_per_ngram: usize,
    /// Hash columns per Engram module: `(ngram_size - 1) * heads_per_ngram`.
    pub head_count: usize,
    /// Width of each row in `per_layer_token_embd.weight` (`embedding_length_per_layer_input`).
    pub head_dim: usize,
    /// Token id whose canonical entry in `token_map` pads blocked n-gram shifts (`engram.pad_token_id`).
    pub pad_token_id: u32,
    /// Tokenizer id -> canonical Engram id map (`engram.token_map`, `-1` for dead tokens).
    pub token_map: Vec<i32>,
    /// 64-bit mixing multipliers, `layers.len() * ngram_size` entries (`ple.layer_multipliers`).
    pub layer_multipliers: Vec<u64>,
    /// Starting row offset of each `(module, col)` head (`ple.head_offsets`).
    pub head_offsets: Vec<u32>,
    /// Prime modulus / bucket count of each `(module, col)` head (`ple.head_vocab_sizes`).
    pub head_vocab_sizes: Vec<u32>,
}

impl Dsv41EngramConfig {
    /// Minimum row count required of `per_layer_token_embd.weight` to cover every head's
    /// `[offset, offset + vocab_size)` span across all Engram modules.
    pub fn min_rows(&self) -> usize {
        self.head_offsets
            .iter()
            .zip(&self.head_vocab_sizes)
            .map(|(&off, &vocab)| off as usize + vocab as usize)
            .max()
            .unwrap_or(0)
    }

    /// Module index (`0..layers.len()`) when trunk layer `il` carries an Engram module, else `None`.
    pub fn engram_index(&self, il: usize) -> Option<usize> {
        self.layers.iter().position(|&l| l == il)
    }

    /// Concatenated row width fed to `engram_kv.weight`: `head_count * head_dim`.
    pub fn row_width(&self) -> usize {
        self.head_count * self.head_dim
    }
}

pub(super) fn read_u32_layer_list(arr: &[MetaValue], key: &str) -> Result<Vec<usize>> {
    arr.iter()
        .enumerate()
        .map(|(i, v)| match v {
            MetaValue::U64(n) => model_number(&format!("{key}[{i}]"), *n),
            MetaValue::I64(n) if *n >= 0 => model_number(&format!("{key}[{i}]"), *n as u64),
            MetaValue::I64(n) => bail!("{key}[{i}] is negative ({n}), expected a layer index"),
            other => bail!(
                "{key}[{i}] is {}, not a non-negative integer",
                meta_value_kind(other)
            ),
        })
        .collect()
}

pub(super) fn read_signed_i32_scalar(v: &MetaValue, key: &str) -> Result<i32> {
    match v {
        MetaValue::I64(n) => {
            i32::try_from(*n).map_err(|_| anyhow::anyhow!("{key} = {n} is outside i32 range"))
        }
        MetaValue::U64(n) => {
            i32::try_from(*n).map_err(|_| anyhow::anyhow!("{key} = {n} is outside i32 range"))
        }
        other => bail!("{key} is {}, not an integer", meta_value_kind(other)),
    }
}

/// Resolved per-layer `(kv_source_layers, indexer_source_layers)` mapping.
pub(super) type Dsv41SourceLayers = (Vec<Option<usize>>, Vec<Option<usize>>);

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl ArchCtx<'_> {
    /// `deepseek41` per-layer `(kv_source_layers, indexer_source_layers)` resolution.
    pub(super) fn dsv41_source_layers(
        &self,
        n_layer: usize,
        compress_ratios: &[usize],
    ) -> Result<Dsv41SourceLayers> {
        if !self.deepseek41 {
            return Ok((Vec::new(), Vec::new()));
        }
        let kv_key = self.mk("attention.kv_source_layers");
        let idx_key = self.mk("attention.indexer.source_layers");
        let kv_arr =
            md_u64_arr(self.g.metadata(), &kv_key)?.with_context(|| format!("{kv_key} missing"))?;
        let idx_arr = md_u64_arr(self.g.metadata(), &idx_key)?
            .with_context(|| format!("{idx_key} missing"))?;
        let kv_src = read_u32_layer_list(kv_arr, &kv_key)?;
        let idx_src = read_u32_layer_list(idx_arr, &idx_key)?;
        for (key, list) in [(&kv_key, &kv_src), (&idx_key, &idx_src)] {
            if let Some(&bad) = list.iter().find(|&&il| il >= n_layer) {
                bail!("{key}: layer {bad} is out of range (block_count = {n_layer})");
            }
        }
        let mut out_kv = vec![None; n_layer];
        let mut out_idx = vec![None; n_layer];
        let mut last_kv: Option<usize> = None;
        let mut last_idx: Option<usize> = None;
        for il in 0..n_layer {
            let ratio = compress_ratios[il];
            let is_kv = kv_src.contains(&il);
            let is_idx = idx_src.contains(&il);
            if (is_kv || is_idx) && ratio == 0 {
                bail!("deepseek41 source layer {il} has compress_ratio 0 (must be 1 or 2)");
            }
            if is_kv {
                last_kv = Some(il);
            }
            if is_idx {
                last_idx = Some(il);
            }
            if ratio == 0 {
                continue;
            }
            let (Some(kv_l), Some(idx_l)) = (last_kv, last_idx) else {
                bail!(
                    "deepseek41 compressed layer {il} (ratio {ratio}) has no preceding \
                     kv/indexer source layer"
                );
            };
            if idx_l < kv_l || compress_ratios[kv_l] != ratio || compress_ratios[idx_l] != ratio {
                bail!(
                    "deepseek41 compressed layer {il} (ratio {ratio}) requires kv source {kv_l} \
                     (ratio {}) <= indexer source {idx_l} (ratio {}) with matching ratio {ratio}",
                    compress_ratios[kv_l],
                    compress_ratios[idx_l],
                );
            }
            out_kv[il] = Some(kv_l);
            out_idx[il] = Some(idx_l);
        }
        Ok((out_kv, out_idx))
    }

    /// `deepseek41` optional two-level candidate-block indexer parameters:
    /// `(candidate_source_layer, candidate_top_k_blocks, candidate_block_size)`.
    pub(super) fn dsv41_candidate_selection(
        &self,
        n_layer: usize,
        topk_src: &[Option<usize>],
        compress_ratios: &[usize],
    ) -> Result<(Option<usize>, usize, usize)> {
        if !self.deepseek41 {
            return Ok((None, 0, 0));
        }
        let cand_key = self.mk("attention.indexer.candidate_source_layer");
        let Some(raw) = self.g.metadata().get(&cand_key) else {
            return Ok((None, 0, 0));
        };
        let cs = read_signed_i32_scalar(raw, &cand_key)?;
        if cs == -1 {
            return Ok((None, 0, 0));
        }
        if cs < 0 || (cs as usize) >= n_layer {
            bail!("{cand_key} = {cs} is out of range (expected -1 or 0..{n_layer})");
        }
        let cs = cs as usize;
        let topk_key = self.mk("attention.indexer.candidate_top_k_blocks");
        let bs_key = self.mk("attention.indexer.candidate_block_size");
        let topk_blocks = positive_model_dimension(
            &topk_key,
            meta_u64(self.g, &topk_key)?.with_context(|| format!("{topk_key} missing"))?,
        )?;
        let block_size = positive_model_dimension(
            &bs_key,
            meta_u64(self.g, &bs_key)?.with_context(|| format!("{bs_key} missing"))?,
        )?;
        if topk_src.get(cs).copied().flatten() != Some(cs) {
            bail!(
                "{cand_key} = {cs} must itself be an indexer source layer (listed in \
                 attention.indexer.source_layers)"
            );
        }
        for il in (cs + 1)..n_layer {
            if topk_src[il] == Some(il) && compress_ratios[il] != compress_ratios[cs] {
                bail!(
                    "deepseek41 candidate consumer indexer layer {il} (ratio {}) must match \
                     candidate source layer {cs}'s compress ratio ({})",
                    compress_ratios[il],
                    compress_ratios[cs],
                );
            }
        }
        Ok((Some(cs), topk_blocks, block_size))
    }

    /// `deepseek41` Engram PLE n-gram hash configuration (`None` when `ple.layers` is absent or
    /// empty).
    pub(super) fn dsv41_engram(&self, n_layer: usize) -> Result<Option<Dsv41EngramConfig>> {
        if !self.deepseek41 {
            return Ok(None);
        }
        let layers_key = self.mk("ple.layers");
        let Some(arr) = md_arr(self.g.metadata(), &layers_key)? else {
            return Ok(None);
        };
        if arr.is_empty() {
            return Ok(None);
        }
        let layers = read_u32_layer_list(arr, &layers_key)?;
        for (e, &l) in layers.iter().enumerate() {
            if l >= n_layer || (e > 0 && l <= layers[e - 1]) {
                bail!(
                    "{layers_key}: Engram layer {l} at index {e} is out of range or not strictly \
                     increasing (block_count = {n_layer})"
                );
            }
        }
        let ngram_key = self.mk("ple.ngram_size");
        let ngram_size = self.req_dim("ple.ngram_size")?;
        if !(2..=MAX_PLE_NGRAM).contains(&ngram_size) {
            bail!("{ngram_key} = {ngram_size} is out of range (expected 2..={MAX_PLE_NGRAM})");
        }
        let heads_per_ngram = self.req_dim("ple.heads_per_ngram")?;
        let head_count = (ngram_size - 1)
            .checked_mul(heads_per_ngram)
            .filter(|&h| h > 0)
            .with_context(|| {
                format!("Engram head count ({ngram_size} - 1) * {heads_per_ngram} must be positive")
            })?;
        let head_dim = self.req_dim("embedding_length_per_layer_input")?;

        let mult_key = self.mk("ple.layer_multipliers");
        let off_key = self.mk("ple.head_offsets");
        let vocab_key = self.mk("ple.head_vocab_sizes");
        let mult_arr = md_u64_arr(self.g.metadata(), &mult_key)?
            .with_context(|| format!("{mult_key} missing"))?;
        let off_arr = md_u64_arr(self.g.metadata(), &off_key)?
            .with_context(|| format!("{off_key} missing"))?;
        let vocab_arr = md_u64_arr(self.g.metadata(), &vocab_key)?
            .with_context(|| format!("{vocab_key} missing"))?;

        let n_e = layers.len();
        let total_mults = n_e
            .checked_mul(ngram_size)
            .filter(|&n| n <= MAX_PLE_NGRAM)
            .with_context(|| {
                format!(
                    "{mult_key}: {} modules x {ngram_size} n-grams exceeds MAX_PLE_NGRAM \
                     ({MAX_PLE_NGRAM})",
                    n_e
                )
            })?;
        let total_heads = n_e
            .checked_mul(head_count)
            .filter(|&n| n <= MAX_PLE_HEADS)
            .with_context(|| {
                format!(
                    "{vocab_key}: {} modules x {head_count} heads exceeds MAX_PLE_HEADS \
                     ({MAX_PLE_HEADS})",
                    n_e
                )
            })?;
        if mult_arr.len() != total_mults {
            bail!(
                "{mult_key} has {} entries, expected {total_mults} ({n_e} * {ngram_size})",
                mult_arr.len()
            );
        }
        if off_arr.len() != total_heads {
            bail!(
                "{off_key} has {} entries, expected {total_heads} ({n_e} * {head_count})",
                off_arr.len()
            );
        }
        if vocab_arr.len() != total_heads {
            bail!(
                "{vocab_key} has {} entries, expected {total_heads} ({n_e} * {head_count})",
                vocab_arr.len()
            );
        }

        let layer_multipliers: Vec<u64> = mult_arr
            .iter()
            .map(|v| match v {
                MetaValue::U64(n) => *n,
                MetaValue::I64(n) => *n as u64,
                _ => unreachable!("`md_u64_arr` validated integer entries"),
            })
            .collect();

        let max_i32 = i32::MAX as u64;
        let mut head_offsets = Vec::with_capacity(total_heads);
        let mut head_vocab_sizes = Vec::with_capacity(total_heads);
        for (c, (off_v, voc_v)) in off_arr.iter().zip(vocab_arr.iter()).enumerate() {
            let off = off_v.as_u64().expect("`md_u64_arr` validated u64");
            let voc = voc_v.as_u64().expect("`md_u64_arr` validated u64");
            if voc < 2 || off.saturating_add(voc) > max_i32 {
                bail!(
                    "deepseek41 Engram head {c}: bucket range [{off}, {}] invalid (vocab >= 2 \
                     and sum <= i32::MAX)",
                    off.saturating_add(voc)
                );
            }
            head_offsets.push(off as u32);
            head_vocab_sizes.push(voc as u32);
        }

        let pad_key = self.mk("engram.pad_token_id");
        let pad_token_id =
            meta_u32(self.g, &pad_key)?.with_context(|| format!("{pad_key} missing"))?;
        let map_key = self.mk("engram.token_map");
        let map_arr =
            md_arr(self.g.metadata(), &map_key)?.with_context(|| format!("{map_key} missing"))?;
        let token_map: Vec<i32> = map_arr
            .iter()
            .enumerate()
            .map(|(i, v)| read_signed_i32_scalar(v, &format!("{map_key}[{i}]")))
            .collect::<Result<_>>()?;
        if (pad_token_id as usize) >= token_map.len() {
            bail!(
                "{pad_key} ({pad_token_id}) is out of range for {map_key} ({} entries)",
                token_map.len()
            );
        }

        Ok(Some(Dsv41EngramConfig {
            layers,
            ngram_size,
            heads_per_ngram,
            head_count,
            head_dim,
            pad_token_id,
            token_map,
            layer_multipliers,
            head_offsets,
            head_vocab_sizes,
        }))
    }
}

#[cfg(test)]
mod tests {
    use crate::Config;
    use infr_testkit::gguf::{Fill, Meta, SyntheticModel, TempGguf, TensorSpec};

    fn minimal_dsv41_model() -> SyntheticModel {
        let mk = |k: &str| format!("deepseek41.{k}");
        let meta = vec![
            (
                "general.architecture".to_string(),
                Meta::Str("deepseek41".to_string()),
            ),
            (mk("block_count"), Meta::U32(5)),
            (mk("context_length"), Meta::U32(128)),
            (mk("embedding_length"), Meta::U32(32)),
            (mk("feed_forward_length"), Meta::U32(32)),
            (mk("attention.head_count"), Meta::U32(4)),
            (mk("attention.head_count_kv"), Meta::U32(1)),
            (mk("attention.key_length"), Meta::U32(16)),
            (mk("attention.q_lora_rank"), Meta::U32(16)),
            (mk("attention.sliding_window"), Meta::U32(4)),
            (mk("attention.layer_norm_rms_epsilon"), Meta::F32(1e-5)),
            (mk("attention.layer_norm_epsilon"), Meta::F32(1e-6)),
            (mk("attention.output_group_count"), Meta::U32(2)),
            (mk("attention.output_lora_rank"), Meta::U32(8)),
            (mk("attention.compress_rope_freq_base"), Meta::F32(10_000.0)),
            (
                mk("attention.compress_ratios"),
                Meta::I32Arr(vec![1, 0, 2, 2, 2]),
            ),
            (mk("attention.kv_source_layers"), Meta::U32Arr(vec![0, 2])),
            (
                mk("attention.indexer.source_layers"),
                Meta::U32Arr(vec![0, 2, 4]),
            ),
            (mk("attention.indexer.head_count"), Meta::U32(4)),
            (mk("attention.indexer.key_length"), Meta::U32(16)),
            (mk("attention.indexer.top_k"), Meta::U32(4)),
            (mk("attention.indexer.candidate_source_layer"), Meta::I32(2)),
            (mk("attention.indexer.candidate_top_k_blocks"), Meta::U32(2)),
            (mk("attention.indexer.candidate_block_size"), Meta::U32(2)),
            (mk("rope.dimension_count"), Meta::U32(8)),
            (mk("hyper_connection.count"), Meta::U32(4)),
            (mk("hyper_connection.sinkhorn_iterations"), Meta::U32(5)),
            (mk("hyper_connection.epsilon"), Meta::F32(1e-6)),
            (mk("hash_layer_count"), Meta::U32(0)),
            (mk("expert_count"), Meta::U32(4)),
            (mk("expert_used_count"), Meta::U32(1)),
            (mk("expert_feed_forward_length"), Meta::U32(16)),
            (mk("expert_shared_count"), Meta::U32(1)),
            (mk("expert_weights_scale"), Meta::F32(1.0)),
            (mk("expert_weights_norm"), Meta::Bool(true)),
            (mk("expert_gating_func"), Meta::U32(4)),
            (mk("swiglu_clamp_exp"), Meta::F32(0.0)),
            (mk("ple.layers"), Meta::U32Arr(vec![0, 3])),
            (mk("ple.ngram_size"), Meta::U32(3)),
            (mk("ple.heads_per_ngram"), Meta::U32(1)),
            (mk("embedding_length_per_layer_input"), Meta::U32(8)),
            (
                mk("ple.layer_multipliers"),
                Meta::U64Arr(vec![3, 5, 7, 11, 13, 17]),
            ),
            (mk("ple.head_offsets"), Meta::U64Arr(vec![0, 5, 10, 15])),
            (mk("ple.head_vocab_sizes"), Meta::U64Arr(vec![5, 5, 5, 5])),
            (mk("engram.pad_token_id"), Meta::U32(0)),
            (mk("engram.token_map"), Meta::I32Arr(vec![0, 1, -1, 2])),
        ];
        let tensors = vec![TensorSpec::new(
            "token_embd.weight",
            vec![32, 8],
            Fill::Rand(0.1),
        )];
        SyntheticModel { meta, tensors }
    }

    fn set_meta(m: &mut SyntheticModel, key: &str, val: Meta) {
        if let Some((_, slot)) = m.meta.iter_mut().find(|(k, _)| k == key) {
            *slot = val;
        } else {
            m.meta.push((key.to_string(), val));
        }
    }

    #[test]
    fn deepseek41_parses_source_layers_candidate_selection_and_engram_metadata() {
        let tmp = TempGguf::write("dsv41-cfg-ok", &minimal_dsv41_model());
        let g = infr_gguf::Gguf::open(tmp.path()).expect("open");
        let cfg = Config::from_gguf(&g).expect("valid deepseek41 config parses");
        assert!(cfg.deepseek4);
        assert!(cfg.deepseek41);
        assert_eq!(cfg.compress_ratios, vec![1, 0, 2, 2, 2]);
        assert_eq!(
            cfg.dsv41_kv_src,
            vec![Some(0), None, Some(2), Some(2), Some(2)]
        );
        assert_eq!(
            cfg.dsv41_topk_src,
            vec![Some(0), None, Some(2), Some(2), Some(4)]
        );
        assert_eq!(cfg.dsv41_cand_src, Some(2));
        assert_eq!(cfg.dsv41_cand_topk_blocks, 2);
        assert_eq!(cfg.dsv41_cand_block_size, 2);
        assert_eq!(cfg.norm_eps, 1e-6);
        let moe = cfg.moe.expect("moe");
        assert!(!moe.norm_w, "n_used == 1 disables expert_weights_norm");
        let engram = cfg.dsv41_engram.expect("engram config");
        assert_eq!(engram.layers, vec![0, 3]);
        assert_eq!(engram.head_count, 2);
        assert_eq!(engram.token_map, vec![0, 1, -1, 2]);

        // n_used > 1 enables expert_weights_norm, and candidate_source_layer = -1 disables it.
        let mut m2 = minimal_dsv41_model();
        set_meta(&mut m2, "deepseek41.expert_used_count", Meta::U32(2));
        set_meta(
            &mut m2,
            "deepseek41.attention.indexer.candidate_source_layer",
            Meta::I32(-1),
        );
        let tmp2 = TempGguf::write("dsv41-cfg-no-cand", &m2);
        let g2 = infr_gguf::Gguf::open(tmp2.path()).expect("open");
        let cfg2 = Config::from_gguf(&g2).expect("valid config with cand=-1 parses");
        assert!(cfg2.moe.expect("moe").norm_w);
        assert_eq!(cfg2.dsv41_cand_src, None);
    }

    #[test]
    fn deepseek41_refuses_invalid_ratios_sources_candidate_and_engram_metadata() {
        let mut bad_ratio = minimal_dsv41_model();
        set_meta(
            &mut bad_ratio,
            "deepseek41.attention.compress_ratios",
            Meta::I32Arr(vec![1, 0, 4, 2, 2]),
        );
        let t = TempGguf::write("dsv41-bad-ratio", &bad_ratio);
        let g = infr_gguf::Gguf::open(t.path()).expect("open");
        assert!(Config::from_gguf(&g).is_err());

        let mut bad_src = minimal_dsv41_model();
        set_meta(
            &mut bad_src,
            "deepseek41.attention.kv_source_layers",
            Meta::U32Arr(vec![0, 1]),
        );
        let t = TempGguf::write("dsv41-bad-src", &bad_src);
        let g = infr_gguf::Gguf::open(t.path()).expect("open");
        assert!(Config::from_gguf(&g).is_err());

        let mut bad_cand = minimal_dsv41_model();
        set_meta(
            &mut bad_cand,
            "deepseek41.attention.indexer.candidate_source_layer",
            Meta::I32(3),
        );
        let t = TempGguf::write("dsv41-bad-cand", &bad_cand);
        let g = infr_gguf::Gguf::open(t.path()).expect("open");
        assert!(Config::from_gguf(&g).is_err());

        let mut bad_engram = minimal_dsv41_model();
        set_meta(
            &mut bad_engram,
            "deepseek41.engram.pad_token_id",
            Meta::U32(99),
        );
        let t = TempGguf::write("dsv41-bad-pad", &bad_engram);
        let g = infr_gguf::Gguf::open(t.path()).expect("open");
        assert!(Config::from_gguf(&g).is_err());
    }
}
