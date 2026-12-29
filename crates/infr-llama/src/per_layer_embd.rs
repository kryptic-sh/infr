//! The gemma4 E2B per-layer-embedding table: what a load reads of it from the GGUF.
use crate::Config;
use anyhow::{Result, anyhow};
use infr_core::WeightSource;
use infr_gguf::Gguf;

/// Build the gemma4 E2B per-layer-embedding host-gather metadata from the GGUF. `None` for models
/// without per-layer embeddings. The big `per_layer_token_embd` table stays quantized in the mmap
/// and is gathered + dequanted per token at forward time (mirrors llama.cpp, which classifies input
/// embeddings as CPU-resident: "very little benefit to offloading the input layer"). The
/// `per_layer_model_proj` / `per_layer_proj_norm` weights are NOT loaded here — they're small
/// enough to native-upload to VRAM like any other weight (see `wload`/`wpush` in
/// `seam/runner/weight_order.rs`) and the projection + RMSNorm run as GPU graph ops. Shared by the
/// GPU and CPU loaders.
pub struct PerLayerEmbd {
    pub(crate) npl: usize,                       // per-layer embedding width (256)
    pub(crate) n_layer: usize,                   // number of layers (35)
    pub(crate) tok_embd_dtype: infr_core::DType, // per_layer_token_embd dtype (gathered per token from the gguf)
    pub(crate) tok_embd_row_bytes: usize,        // bytes per token row (npl*n_layer elements)
}

/// Host-gather metadata for `qwen4exp`'s lazy per-layer n-gram hash table
/// (`per_layer_token_embd.weight` + optional F32 `[1]` `per_layer_token_embd.scale`).
#[derive(Clone, Copy, Debug)]
pub struct Qwen4PleMeta {
    pub(crate) dtype: infr_core::DType,
    pub(crate) row_bytes: usize,
    pub(crate) scale: Option<f32>,
}

/// Host-gather metadata for `deepseek41`'s lazy Engram n-gram hash table
/// (`per_layer_token_embd.weight`).
#[derive(Clone, Copy, Debug)]
pub struct Dsv41EngramMeta {
    pub(crate) dtype: infr_core::DType,
    pub(crate) row_bytes: usize,
}

fn validate_ple_table(g: &Gguf, cfg: &Config) -> Result<(infr_core::DType, usize)> {
    let te = g
        .tensors()
        .iter()
        .find(|t| t.name == "per_layer_token_embd.weight")
        .ok_or_else(|| anyhow!("per_layer_token_embd.weight not found"))?;
    crate::seam::wshape::check_weight_shape(cfg, "per_layer_token_embd.weight", &te.shape)?;
    let &[te_width, te_rows] = te.shape.as_slice() else {
        anyhow::bail!(
            "per_layer_token_embd.weight must be 2-D [head_dim, rows], got {:?}",
            te.shape
        );
    };
    if te_rows == 0 {
        anyhow::bail!("per_layer_token_embd.weight has no rows");
    }
    let (qpb, _bpb) = infr_core::decode_spec::block_layout(te.dtype);
    if qpb > 1 && !te_width.is_multiple_of(qpb) {
        anyhow::bail!(
            "per_layer_token_embd.weight width {te_width} is not a multiple of {:?}'s {qpb}-elem \
             block",
            te.dtype
        );
    }
    let row_bytes = te.nbytes / te_rows;
    if row_bytes * te_rows != te.nbytes {
        anyhow::bail!(
            "per_layer_token_embd.weight byte length {} is not a multiple of {te_rows} rows",
            te.nbytes
        );
    }
    Ok((te.dtype, row_bytes))
}

/// Validate `qwen4exp`'s `per_layer_token_embd.weight` and optional `.scale` and return their
/// host-gather metadata (`None` when `cfg.qwen4_ple` is `None`).
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn build_qwen4_ple_meta(g: &Gguf, cfg: &Config) -> Result<Option<Qwen4PleMeta>> {
    let Some(_ple) = cfg.qwen4_ple.as_ref() else {
        return Ok(None);
    };
    let (dtype, row_bytes) = validate_ple_table(g, cfg)?;
    let scale = if let Some(scale_t) = g
        .tensors()
        .iter()
        .find(|t| t.name == "per_layer_token_embd.scale")
    {
        crate::seam::wshape::check_weight_shape(cfg, "per_layer_token_embd.scale", &scale_t.shape)?;
        let (vals, _) = crate::load_tensor_dequant(g, "per_layer_token_embd.scale")?;
        let s = vals
            .first()
            .copied()
            .ok_or_else(|| anyhow!("per_layer_token_embd.scale is empty"))?;
        Some(s)
    } else {
        None
    };
    Ok(Some(Qwen4PleMeta {
        dtype,
        row_bytes,
        scale,
    }))
}

/// Validate `deepseek41`'s `per_layer_token_embd.weight` and return its host-gather metadata
/// (`None` when `cfg.dsv41_engram` is `None`).
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn build_dsv41_engram_meta(g: &Gguf, cfg: &Config) -> Result<Option<Dsv41EngramMeta>> {
    if cfg.dsv41_engram.is_none() {
        return Ok(None);
    }
    let (dtype, row_bytes) = validate_ple_table(g, cfg)?;
    Ok(Some(Dsv41EngramMeta { dtype, row_bytes }))
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn build_per_layer_embd(g: &Gguf, cfg: &Config) -> Result<Option<PerLayerEmbd>> {
    if cfg.qwen4_ple.is_some() {
        let _ = build_qwen4_ple_meta(g, cfg)?;
        return Ok(None);
    }
    if cfg.dsv41_engram.is_some() {
        let _ = build_dsv41_engram_meta(g, cfg)?;
        return Ok(None);
    }
    if !cfg.has_per_layer_tok_embd() {
        return Ok(None);
    }
    let te = g
        .tensors()
        .iter()
        .find(|t| t.name == "per_layer_token_embd.weight")
        .ok_or_else(|| anyhow!("per_layer_token_embd.weight not found"))?;
    // Bytes per token row = total bytes / vocab (te shape is GGUF [npl*n_layer, vocab]).
    let [te_width, te_vocab] = te.shape.as_slice() else {
        anyhow::bail!(
            "per_layer_token_embd.weight must be 2-D [n_embd_per_layer * n_layer, vocab], got \
             rank {} ({:?})",
            te.shape.len(),
            te.shape,
        );
    };
    let (te_width, te_vocab) = (*te_width, *te_vocab);
    // Every id the model accepts is gathered from this table, on the host and on the GPU alike,
    // so a table shorter than `token_embd.weight` would be read past its end. llama.cpp's gemma4
    // loader requires `n_vocab` rows, so such a file is malformed.
    if te_vocab < cfg.vocab {
        anyhow::bail!(
            "per_layer_token_embd.weight has {te_vocab} rows, fewer than the {} of \
             token_embd.weight",
            cfg.vocab
        );
    }
    if te_vocab == 0 {
        anyhow::bail!("per_layer_token_embd.weight has no rows");
    }
    // Each gather reads one row of `npl * n_layer` elements at `tok_embd_row_bytes` stride, so
    // any other width puts every row after the first at the wrong offset.
    let want_width = cfg.n_embd_per_layer * cfg.n_layer;
    if te_width != want_width {
        anyhow::bail!(
            "per_layer_token_embd.weight is {te_width} wide, expected {want_width} \
             (n_embd_per_layer * n_layer)"
        );
    }
    // `nbytes / rows` is the row size: the width check pins ne[0], the loader refuses a quantised
    // tensor whose rows are not whole blocks, and the zero-rows check rules out the divide.
    Ok(Some(PerLayerEmbd {
        npl: cfg.n_embd_per_layer,
        n_layer: cfg.n_layer,
        tok_embd_dtype: te.dtype,
        tok_embd_row_bytes: te.nbytes / te_vocab,
    }))
}

/// A GGUF holding only an f32 `per_layer_token_embd.weight` of `rows` rows, `width` wide, each
/// row filled with its own index, for the tests of the per-layer table's loader and gather.
#[cfg(test)]
pub fn per_layer_table_gguf(width: usize, rows: usize) -> infr_testkit::gguf::TempGguf {
    use infr_testkit::gguf::{Fill, SyntheticModel, TempGguf, TensorSpec};
    let values = (0..rows).flat_map(|r| vec![r as f32; width]).collect();
    TempGguf::write(
        "per-layer-table",
        &SyntheticModel {
            meta: vec![],
            tensors: vec![TensorSpec::new(
                "per_layer_token_embd.weight",
                vec![width, rows],
                Fill::Exact(values),
            )],
        },
    )
}

#[cfg(test)]
mod per_layer_embd_tests {
    use super::*;

    /// A per-layer table one row short of `token_embd.weight` is refused at load, naming both
    /// counts; one as long loads.
    #[test]
    fn a_short_per_layer_table_is_refused() {
        let (npl, n_layer, vocab) = (4, 2, 16);
        let cfg = Config {
            n_embd_per_layer: npl,
            n_layer,
            vocab,
            ..Config::default()
        };
        let full = per_layer_table_gguf(npl * n_layer, vocab);
        let g = Gguf::open(full.path()).expect("open GGUF fixture");
        let ple = build_per_layer_embd(&g, &cfg)
            .expect("a full table loads")
            .expect("gemma4 E2B has a per-layer table");
        assert_eq!(ple.tok_embd_row_bytes, npl * n_layer * 4);

        let short = per_layer_table_gguf(npl * n_layer, vocab - 1);
        let g = Gguf::open(short.path()).expect("open GGUF fixture");
        let Err(e) = build_per_layer_embd(&g, &cfg) else {
            panic!("a short per-layer table loaded");
        };
        let msg = e.to_string();
        assert!(msg.contains("15 rows") && msg.contains("16"), "{msg}");
    }

    /// A per-layer table whose width is not `n_embd_per_layer * n_layer` is refused at load,
    /// naming the tensor, the width it has and the width expected.
    #[test]
    fn a_per_layer_table_of_the_wrong_width_is_refused() {
        let (npl, n_layer, vocab) = (4, 2, 16);
        let cfg = Config {
            n_embd_per_layer: npl,
            n_layer,
            vocab,
            ..Config::default()
        };
        let wide = per_layer_table_gguf(npl * n_layer + 1, vocab);
        let g = Gguf::open(wide.path()).expect("open GGUF fixture");
        let Err(e) = build_per_layer_embd(&g, &cfg) else {
            panic!("a per-layer table of the wrong width loaded");
        };
        let msg = e.to_string();
        assert!(
            msg.contains("per_layer_token_embd.weight is 9 wide, expected 8 "),
            "{msg}"
        );
    }

    /// A per-layer table of zero rows is refused with an error, not a division by zero, when the
    /// vocabulary is zero too (the rows check alone lets that pair through).
    #[test]
    fn a_per_layer_table_of_zero_rows_is_refused() {
        let (npl, n_layer) = (4, 2);
        let cfg = Config {
            n_embd_per_layer: npl,
            n_layer,
            vocab: 0,
            ..Config::default()
        };
        let empty = per_layer_table_gguf(npl * n_layer, 0);
        let g = Gguf::open(empty.path()).expect("open GGUF fixture");
        let Err(e) = build_per_layer_embd(&g, &cfg) else {
            panic!("a per-layer table of zero rows loaded");
        };
        assert!(e.to_string().contains("no rows"), "{e}");
    }

    /// A `per_layer_token_embd.weight` that is not 2-D (0-D, 1-D, or 3-D) is refused with an
    /// explicit rank error instead of panicking on `shape.last().unwrap()` or miscomputing stride.
    #[test]
    fn a_non_2d_per_layer_table_is_refused() {
        use infr_testkit::gguf::{Fill, SyntheticModel, TempGguf, TensorSpec};
        let (npl, n_layer, vocab) = (4, 2, 16);
        let cfg = Config {
            n_embd_per_layer: npl,
            n_layer,
            vocab,
            ..Config::default()
        };
        let width = npl * n_layer;
        for (tag, shape) in [
            ("ple-0d", vec![]),
            ("ple-1d", vec![width]),
            ("ple-3d", vec![width, 2, vocab]),
        ] {
            let numel: usize = shape.iter().product();
            let tmp = TempGguf::write(
                tag,
                &SyntheticModel {
                    meta: vec![],
                    tensors: vec![TensorSpec::new(
                        "per_layer_token_embd.weight",
                        shape.clone(),
                        Fill::Exact(vec![0.0; numel]),
                    )],
                },
            );
            let g = Gguf::open(tmp.path()).expect("open GGUF fixture");
            let Err(e) = build_per_layer_embd(&g, &cfg) else {
                panic!("{tag}: shape {shape:?} must be refused");
            };
            let msg = e.to_string();
            assert!(
                msg.contains("must be 2-D") && msg.contains(&format!("rank {}", shape.len())),
                "{tag}: unexpected error: {msg}"
            );
        }
    }
}
