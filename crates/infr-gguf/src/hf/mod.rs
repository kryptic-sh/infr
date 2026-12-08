//! A Hugging Face model directory read as a [`Gguf`]: `config.json`, `tokenizer.json`,
//! `tokenizer_config.json` and safetensors weights, presented under the GGUF names and metadata
//! keys llama.cpp's converter (`convert_hf_to_gguf.py`) would write for the same checkout.
//!
//! The weights are not converted: each safetensors file is mapped whole like a GGUF shard, and a
//! tensor's bytes are the file's own. What the converter would change is therefore limited to
//! names, shapes (GGUF lists the fastest axis first, the reverse of the file's shape, and a
//! dropped size-1 dimension: [`config::Arch::gguf_shape`]), and small tensors the converter
//! computes, which are built at open and held beside the mapped files (`Gguf::with_built`). An
//! architecture whose converter rewrites tensor data (a q/k permute, a split, a merge of experts)
//! needs that work first, and is refused until it has it.
//!
//! One step is transformers', not the converter's: with `tie_word_embeddings` set, a stored
//! `lm_head.weight` is left out, since transformers ties the head to the embedding and ignores it.
//!
//! Supported: unquantised weights (F32, F16, BF16) for the architectures [`config::ARCHES`] lists,
//! and EXL3 directories, which are read and validated, and run on the CPU backend ([`exl3`]).
//! Pickle weights (`pytorch_model.bin` and the like) are never read: unpickling runs code the
//! file chooses.

mod config;
mod exl3;
mod lfm3;
mod tokenizer;

use crate::{map_file, safetensors, Gguf, ShardParts};
pub use exl3::Exl3Weight;
use infr_core::{
    error::{Error, Result},
    loader::{Metadata, TensorInfo},
};
use layout::{INDEX, MAX_JSON_BYTES, SINGLE};
use serde_json::Value;
use std::{
    collections::{BTreeMap, BTreeSet},
    path::Path,
};

/// The files of a Hugging Face model directory that [`Gguf::open`] reads, for a caller that
/// fetches or checks such a directory (`infr-hub`'s pull) without opening it.
pub mod layout {
    pub use super::check_shard_file_name;
    use infr_core::error::{Error, Result};
    use serde_json::Value;
    use std::collections::{BTreeMap, BTreeSet};

    /// The single-file weights name.
    pub const SINGLE: &str = "model.safetensors";
    /// The shard index of a sharded checkpoint: `{"weight_map": {tensor: file, ...}}`.
    pub const INDEX: &str = "model.safetensors.index.json";
    /// The model configuration (required).
    pub const CONFIG: &str = "config.json";
    /// The tokenizer (required).
    pub const TOKENIZER: &str = "tokenizer.json";
    /// The tokenizer's settings and special tokens, and the oldest home of the chat template.
    pub const TOKENIZER_CONFIG: &str = "tokenizer_config.json";
    /// The chat template as a file of its own, read first.
    pub const CHAT_TEMPLATE_JINJA: &str = "chat_template.jinja";
    /// The chat template in a JSON wrapper, read when there is no `.jinja` file.
    pub const CHAT_TEMPLATE_JSON: &str = "chat_template.json";
    /// Every side file read beside the weights. A [`CHAT_TEMPLATE_JINJA`] also has the named
    /// templates in [`NAMED_TEMPLATES_DIR`] looked for beside it.
    pub const SIDE_FILES: &[&str] = &[
        CONFIG,
        TOKENIZER,
        TOKENIZER_CONFIG,
        CHAT_TEMPLATE_JINJA,
        CHAT_TEMPLATE_JSON,
    ];
    /// The directory of named chat templates beside `chat_template.jinja`.
    pub const NAMED_TEMPLATES_DIR: &str = "additional_chat_templates";
    /// The EXL3 converter's description of each quantized module.
    pub const QUANTIZATION_CONFIG: &str = "quantization_config.json";
    /// Every file beside the weights that decides what the model computes or how its text becomes
    /// tokens: [`SIDE_FILES`], the shard index and the EXL3 description. A key that identifies the
    /// model by its weights must cover these too, and [`NAMED_TEMPLATES_DIR`] beside them.
    pub const IDENTITY_FILES: &[&str] = &[
        CONFIG,
        TOKENIZER,
        TOKENIZER_CONFIG,
        CHAT_TEMPLATE_JINJA,
        CHAT_TEMPLATE_JSON,
        INDEX,
        QUANTIZATION_CONFIG,
    ];
    /// Upper bound on a JSON side file's size. The largest real one is `tokenizer.json`, tens of
    /// megabytes for the biggest vocabularies; this stops a hostile directory from making us read
    /// a multi-gigabyte "config" into memory.
    pub const MAX_JSON_BYTES: u64 = 256 << 20;
    /// Upper bound on a shard index's size, for a reader that parses it without keeping the
    /// tensor names. A real index is about a hundred bytes per tensor, so the biggest checkpoints
    /// (hundreds of billions of parameters, tens of thousands of tensors) come to a few megabytes
    /// up to some tens (estimated from model shapes, not read off the Hub); this leaves a wide
    /// margin over that and is far below [`MAX_JSON_BYTES`], which only `tokenizer.json` needs.
    pub const MAX_INDEX_BYTES: u64 = 64 << 20;

    /// The weight files a parsed shard index names, each with the tensors it assigns that file.
    /// Every name is checked to be a plain `.safetensors` file name in the directory: the index
    /// is downloaded input, and a name with a separator or `..` would reach outside it.
    pub fn index_files(index: &Value) -> Result<BTreeMap<String, BTreeSet<String>>> {
        let map = index
            .get("weight_map")
            .and_then(Value::as_object)
            .ok_or_else(|| Error::Loader(format!("{INDEX}: no weight_map object")))?;
        let mut by_file: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
        for (tensor, file) in map {
            let file = file.as_str().ok_or_else(|| {
                Error::Loader(format!(
                    "{INDEX}: weight_map[{tensor:?}] is not a file name"
                ))
            })?;
            check_shard_file_name(file)?;
            by_file
                .entry(file.to_string())
                .or_default()
                .insert(tensor.clone());
        }
        if by_file.is_empty() {
            return Err(Error::Loader(format!("{INDEX}: weight_map is empty")));
        }
        Ok(by_file)
    }
}

/// File extensions of pickle-format weights, refused by name rather than read.
const PICKLE_EXTENSIONS: [&str; 4] = ["bin", "pt", "pth", "ckpt"];

/// Read and parse one JSON side file of `dir`, `None` when it is absent.
pub(crate) fn read_json(dir: &Path, name: &str) -> Result<Option<Value>> {
    let path = dir.join(name);
    let Ok(meta) = std::fs::metadata(&path) else {
        return Ok(None);
    };
    if meta.len() > MAX_JSON_BYTES {
        return Err(Error::Loader(format!(
            "{}: {} bytes exceeds the {MAX_JSON_BYTES}-byte cap for a JSON side file",
            path.display(),
            meta.len()
        )));
    }
    let bytes = std::fs::read(&path)?;
    serde_json::from_slice(&bytes)
        .map(Some)
        .map_err(|e| Error::Loader(format!("{}: not valid JSON: {e}", path.display())))
}

/// Open the Hugging Face model directory `dir`. See the module docs.
pub(crate) fn open_dir(dir: &Path) -> Result<Gguf> {
    let cfg = read_json(dir, layout::CONFIG)?.ok_or_else(|| {
        Error::Loader(format!(
            "{}: a model directory needs a {}",
            dir.display(),
            layout::CONFIG
        ))
    })?;
    let arch = config::Arch::of(&cfg)?;
    let mut metadata = config::metadata(arch, &cfg)?;

    let files = weight_files(dir)?;
    let exl3_declared = exl3::declared(&cfg)?;
    let mut exl3 = exl3::Collector::new(exl3_declared);
    let tied = arch.tied_output(&cfg)?;
    let mut parts = Vec::with_capacity(files.len());
    for (shard, (file, expect)) in files.into_iter().enumerate() {
        let path = dir.join(&file);
        let (handle, stamp, mmap) = map_file(&path)?;
        let header = safetensors::parse_header(&mmap)
            .map_err(|e| Error::Loader(format!("{}: {e}", path.display())))?;
        if let Some(expect) = expect {
            check_shard_names(&file, &header.tensors, &expect)?;
        }
        let mut tensors = Vec::with_capacity(header.tensors.len());
        for t in header.tensors {
            // An EXL3 linear's tensors are gathered whole, across shards, and added below.
            let Some(t) = exl3.offer(shard, t)? else {
                continue;
            };
            let Some(name) = arch.tensor_name(&t.name)? else {
                continue;
            };
            if tied && name == config::OUTPUT {
                // With `tie_word_embeddings` set, transformers ties the head to the embedding and
                // ignores this stored copy, so infr does the same: with no `output.weight` the
                // model runs the embedding as its head. (llama.cpp's converter has no such step
                // for qwen3 and would write the copy as `output.weight`.)
                continue;
            }
            let shape = arch.gguf_shape(&name, t.shape.iter().rev().copied().collect())?;
            tensors.push(TensorInfo {
                name,
                shape,
                dtype: t.dtype,
                offset: t.begin as u64,
                nbytes: t.end - t.begin,
            });
        }
        parts.push(ShardParts {
            mmap,
            file: handle,
            stamp,
            metadata: Metadata::default(),
            tensors,
            data_region_start: header.data_start,
            path,
        });
    }

    // An EXL3 linear is the stored `lm_head` triple whenever one exists, whatever
    // `tie_word_embeddings` says (the converter writes the flag false, but a file may not); it
    // carries its own `output.weight`, so the tied-head drop above has nothing to drop.
    let quantization_config = if exl3_declared {
        read_json(dir, exl3::QUANTIZATION_CONFIG)?
    } else {
        None
    };
    let exl3_weights = exl3.finish(arch, quantization_config.as_ref(), &mut parts)?;

    // The vocabulary is sized by the embedding's row count, which `config.json`'s `vocab_size`
    // only has to agree with. The file does not bound that count (a zero-width embedding holds no
    // bytes at any height); `tokenizer::MAX_VOCAB` does.
    let embd_rows = parts
        .iter()
        .flat_map(|p| &p.tensors)
        .find(|t| t.name == config::TOKEN_EMBD)
        .and_then(|t| t.shape.last().copied())
        .ok_or_else(|| {
            Error::Loader(format!(
                "{}: no token embedding (model.embed_tokens.weight) in the weights",
                dir.display()
            ))
        })?;
    tokenizer::metadata(dir, arch, &cfg, embd_rows, &mut metadata)?;
    // `assemble` keeps the first shard's metadata, as it does for a GGUF shard set.
    parts[0].metadata = metadata;
    let built = match arch {
        config::Arch::Qwen2 | config::Arch::Qwen3 => Vec::new(),
        config::Arch::Lfm3 => lfm3::built_tensors(&cfg)?,
    };
    Ok(Gguf::assemble(parts, None)?
        .with_built(built)?
        .with_exl3(exl3_weights)
        .with_hf_dir(dir))
}

/// A weight file's name, with the tensor names the shard index assigns it (`None` for a single
/// unsharded file, which has no index to hold it to).
type WeightFile = (String, Option<BTreeSet<String>>);

/// The weight files of `dir`, in load order.
fn weight_files(dir: &Path) -> Result<Vec<WeightFile>> {
    if let Some(index) = read_json(dir, INDEX)? {
        let by_file: BTreeMap<String, BTreeSet<String>> = layout::index_files(&index)?;
        return Ok(by_file.into_iter().map(|(f, t)| (f, Some(t))).collect());
    }
    if dir.join(SINGLE).is_file() {
        return Ok(vec![(SINGLE.to_string(), None)]);
    }
    let pickle: Vec<String> = std::fs::read_dir(dir)?
        .flatten()
        .filter_map(|e| e.file_name().into_string().ok())
        .filter(|n| {
            Path::new(n)
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| PICKLE_EXTENSIONS.iter().any(|p| e.eq_ignore_ascii_case(p)))
        })
        .collect();
    if !pickle.is_empty() {
        return Err(Error::Unsupported(format!(
            "{}: the weights are pickle files ({}), which infr does not read — loading a pickle \
             runs code the file chooses. Use a safetensors or GGUF release of this model",
            dir.display(),
            pickle.join(", ")
        )));
    }
    Err(Error::Loader(format!(
        "{}: no {SINGLE} or {INDEX} in the directory",
        dir.display()
    )))
}

/// A shard named by the index is a plain `.safetensors` file name inside the model directory: the
/// index is downloaded input, and a name with a separator or `..` would reach outside it.
pub fn check_shard_file_name(file: &str) -> Result<()> {
    let plain = !file.is_empty()
        && file != "."
        && file != ".."
        && !file.contains(['/', '\\', ':'])
        && file.ends_with(".safetensors");
    if plain {
        Ok(())
    } else {
        Err(Error::Loader(format!(
            "{INDEX}: shard {file:?} is not a .safetensors file name in the model directory"
        )))
    }
}

/// A shard must hold exactly the tensors the index assigns it: a tensor the index puts elsewhere,
/// or one it promises here that is missing, means the files are not the set the index describes.
fn check_shard_names(
    file: &str,
    tensors: &[safetensors::StTensor],
    expect: &BTreeSet<String>,
) -> Result<()> {
    let have: BTreeSet<&str> = tensors.iter().map(|t| t.name.as_str()).collect();
    if let Some(extra) = have.iter().find(|n| !expect.contains(**n)) {
        return Err(Error::Loader(format!(
            "{file}: holds tensor '{extra}', which {INDEX} does not assign to it"
        )));
    }
    if let Some(missing) = expect.iter().find(|n| !have.contains(n.as_str())) {
        return Err(Error::Loader(format!(
            "{file}: {INDEX} assigns it tensor '{missing}', which it does not hold"
        )));
    }
    Ok(())
}

#[cfg(test)]
mod exl3_tests;
#[cfg(test)]
mod tests;
