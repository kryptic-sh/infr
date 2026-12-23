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

use crate::{map_file, safetensors, Error, Gguf, Result, ShardParts};
pub use exl3::Exl3Weight;
use infr_core::loader::{Metadata, TensorInfo};
use layout::{INDEX, MAX_INDEX_BYTES, MAX_JSON_BYTES, SINGLE};
use serde_json::Value;
use std::{collections::BTreeSet, path::Path};

/// The files of a Hugging Face model directory that [`Gguf::open`] reads, for a caller that
/// fetches or checks such a directory (`infr-hub`'s pull) without opening it.
pub mod layout {
    pub use super::check_shard_file_name;
    use crate::{Error, Result};
    use serde::de::{self, Deserializer, IgnoredAny, MapAccess, Visitor};
    use serde::Deserialize;
    use std::collections::hash_map::Entry;
    use std::collections::{BTreeMap, BTreeSet, HashMap};
    use std::fmt;
    use std::io::{self, BufReader};
    use std::path::Path;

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
        QUANTIZATION_CONFIG,
    ];
    /// The directory of named chat templates beside `chat_template.jinja`.
    pub const NAMED_TEMPLATES_DIR: &str = "additional_chat_templates";
    /// The EXL3 converter's description of each quantized module.
    pub const QUANTIZATION_CONFIG: &str = "quantization_config.json";
    /// Every file beside the weights that decides what the model computes or how its text becomes
    /// tokens: [`SIDE_FILES`] and the shard index. A key that identifies the model by its weights
    /// must cover these too, and [`NAMED_TEMPLATES_DIR`] beside them.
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
    /// Upper bound on a `chat_template.jinja` file's size. Real templates are tens of kilobytes;
    /// this bounds memory before the template is parsed into an AST.
    pub const MAX_CHAT_TEMPLATE_BYTES: u64 = 16 << 20;
    /// Upper bound on a shard index's size, streamed directly without building a
    /// `serde_json::Value` tree. A real index is about a hundred bytes per tensor, so the biggest
    /// checkpoints (hundreds of billions of parameters, tens of thousands of tensors) come to a
    /// few megabytes up to some tens (estimated from model shapes, not read off the Hub); this
    /// leaves a wide margin over that and is far below [`MAX_JSON_BYTES`], which only
    /// `tokenizer.json` needs.
    pub const MAX_INDEX_BYTES: u64 = 64 << 20;

    /// Read the weight files a shard index names from `reader`, each with the tensors assigned to
    /// it, without buffering the whole file or building a `serde_json::Value` tree.
    ///
    /// Reading stops one byte past `max_bytes`, so a growing file or stream cannot exceed the cap
    /// (pass [`MAX_INDEX_BYTES`] for the standard 64 MiB limit). Unknown top-level keys (such as
    /// `"metadata"`) are skipped without allocating a value tree; a missing, empty, or duplicate
    /// `"weight_map"`, a duplicate tensor key in `"weight_map"`, a non-string or unsafe shard file
    /// name (see [`check_shard_file_name`]), and trailing non-whitespace bytes after the root
    /// object are all refused.
    ///
    /// # Errors
    /// [`Error::Io`], under the name [`INDEX`], when `reader` fails, and [`Error::Malformed`] for
    /// every refusal above.
    pub fn read_index_files<R: io::Read>(
        reader: R,
        max_bytes: u64,
    ) -> Result<BTreeMap<String, BTreeSet<String>>> {
        index_files(reader, max_bytes, Path::new(INDEX))
    }

    /// [`read_index_files`] of the index at `path`, which a failed read names.
    pub(super) fn index_files<R: io::Read>(
        reader: R,
        max_bytes: u64,
        path: &Path,
    ) -> Result<BTreeMap<String, BTreeSet<String>>> {
        let mut limited = reader.take(max_bytes.saturating_add(1));
        let parsed = {
            let mut de = serde_json::Deserializer::from_reader(BufReader::new(&mut limited));
            ShardIndex::deserialize(&mut de).and_then(|index| de.end().map(|()| index))
        };
        if limited.limit() == 0 {
            return Err(Error::malformed(format!(
                "{INDEX}: exceeds the {max_bytes}-byte cap for a shard index"
            )));
        }
        match parsed {
            Ok(ShardIndex(by_file)) if by_file.is_empty() => {
                Err(Error::malformed(format!("{INDEX}: weight_map is empty")))
            }
            Ok(ShardIndex(by_file)) => Ok(by_file),
            Err(e) if e.is_io() => Err(Error::io(path)(e.into())),
            Err(e) => {
                // `check_shard_file_name`'s own message already starts with `"{INDEX}: "`.
                let msg = e.to_string();
                let msg = msg.strip_prefix(&format!("{INDEX}: ")).unwrap_or(&msg);
                Err(Error::malformed(format!("{INDEX}: {msg}")))
            }
        }
    }

    /// Top-level shard index object, `{"weight_map": {tensor: file, ...}}`.
    struct ShardIndex(BTreeMap<String, BTreeSet<String>>);

    enum TopKey {
        WeightMap,
        Other,
    }

    impl<'de> Deserialize<'de> for TopKey {
        fn deserialize<D: Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
            struct KeyVisitor;
            impl Visitor<'_> for KeyVisitor {
                type Value = TopKey;
                fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                    f.write_str("a top-level index key")
                }
                fn visit_str<E: de::Error>(self, v: &str) -> std::result::Result<TopKey, E> {
                    Ok(if v == "weight_map" {
                        TopKey::WeightMap
                    } else {
                        TopKey::Other
                    })
                }
            }
            d.deserialize_str(KeyVisitor)
        }
    }

    impl<'de> Deserialize<'de> for ShardIndex {
        fn deserialize<D: Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
            struct Top;
            impl<'de> Visitor<'de> for Top {
                type Value = ShardIndex;
                fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                    f.write_str("an object with a weight_map")
                }
                fn visit_map<A: MapAccess<'de>>(
                    self,
                    mut map: A,
                ) -> std::result::Result<ShardIndex, A::Error> {
                    let mut by_file = None;
                    while let Some(key) = map.next_key::<TopKey>()? {
                        match key {
                            TopKey::WeightMap => {
                                if by_file.is_some() {
                                    return Err(de::Error::custom("duplicate weight_map key"));
                                }
                                by_file = Some(map.next_value::<WeightMap>()?.0);
                            }
                            TopKey::Other => {
                                map.next_value::<IgnoredAny>()?;
                            }
                        }
                    }
                    by_file
                        .map(ShardIndex)
                        .ok_or_else(|| de::Error::custom("no weight_map object"))
                }
            }
            d.deserialize_map(Top)
        }
    }

    /// The `weight_map` object, grouped by shard file name while rejecting duplicate tensor keys
    /// across all shards without cloning tensor names.
    struct WeightMap(BTreeMap<String, BTreeSet<String>>);

    impl<'de> Deserialize<'de> for WeightMap {
        fn deserialize<D: Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
            struct Entries;
            impl<'de> Visitor<'de> for Entries {
                type Value = WeightMap;
                fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                    f.write_str("a weight_map object")
                }
                fn visit_map<A: MapAccess<'de>>(
                    self,
                    mut map: A,
                ) -> std::result::Result<WeightMap, A::Error> {
                    let mut shard_ids: HashMap<String, usize> = HashMap::new();
                    let mut seen: HashMap<String, usize> = HashMap::new();
                    while let Some(tensor) = map.next_key::<String>()? {
                        let file = map.next_value_seed(FileName(&tensor))?;
                        let next_id = shard_ids.len();
                        let shard_id = *shard_ids.entry(file).or_insert(next_id);
                        match seen.entry(tensor) {
                            Entry::Occupied(e) => {
                                return Err(de::Error::custom(format!(
                                    "duplicate tensor {:?} in weight_map",
                                    e.key()
                                )));
                            }
                            Entry::Vacant(e) => {
                                e.insert(shard_id);
                            }
                        }
                    }
                    let mut sets: Vec<BTreeSet<String>> =
                        (0..shard_ids.len()).map(|_| BTreeSet::new()).collect();
                    for (tensor, shard_id) in seen {
                        sets[shard_id].insert(tensor);
                    }
                    let mut by_file = BTreeMap::new();
                    for (file, shard_id) in shard_ids {
                        by_file.insert(file, std::mem::take(&mut sets[shard_id]));
                    }
                    Ok(WeightMap(by_file))
                }
            }
            d.deserialize_map(Entries)
        }
    }

    /// The shard file name a `weight_map` entry holds, as a seed that knows which tensor it is
    /// for. Only a string is accepted: any other value, however large or deeply nested, is refused
    /// where it starts without being read.
    struct FileName<'a>(&'a str);

    impl FileName<'_> {
        fn refuse<E: de::Error>(&self) -> E {
            de::Error::custom(format!("weight_map[{:?}] is not a file name", self.0))
        }
    }

    impl<'de> de::DeserializeSeed<'de> for FileName<'_> {
        type Value = String;
        fn deserialize<D: Deserializer<'de>>(self, d: D) -> std::result::Result<String, D::Error> {
            d.deserialize_any(self)
        }
    }

    impl<'de> Visitor<'de> for FileName<'_> {
        type Value = String;
        fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.write_str("a shard file name")
        }
        fn visit_str<E: de::Error>(self, file: &str) -> std::result::Result<String, E> {
            match check_shard_file_name(file) {
                Ok(()) => Ok(file.to_string()),
                Err(Error::Malformed { what, .. }) => Err(E::custom(what)),
                Err(e) => Err(E::custom(e)),
            }
        }
        fn visit_bool<E: de::Error>(self, _: bool) -> std::result::Result<String, E> {
            Err(self.refuse())
        }
        fn visit_i64<E: de::Error>(self, _: i64) -> std::result::Result<String, E> {
            Err(self.refuse())
        }
        fn visit_u64<E: de::Error>(self, _: u64) -> std::result::Result<String, E> {
            Err(self.refuse())
        }
        fn visit_f64<E: de::Error>(self, _: f64) -> std::result::Result<String, E> {
            Err(self.refuse())
        }
        fn visit_unit<E: de::Error>(self) -> std::result::Result<String, E> {
            Err(self.refuse())
        }
        fn visit_seq<A: de::SeqAccess<'de>>(self, _: A) -> std::result::Result<String, A::Error> {
            Err(self.refuse())
        }
        fn visit_map<A: MapAccess<'de>>(self, _: A) -> std::result::Result<String, A::Error> {
            Err(self.refuse())
        }
    }
}

/// File extensions of pickle-format weights, refused by name rather than read.
const PICKLE_EXTENSIONS: [&str; 4] = ["bin", "pt", "pth", "ckpt"];

/// Read up to `cap` bytes from `reader`, refusing anything longer than `cap` bytes without
/// reading unboundedly.
fn read_bounded(reader: impl std::io::Read, cap: u64, path: &Path, kind: &str) -> Result<Vec<u8>> {
    use std::io::Read;

    let mut limited = reader.take(cap.saturating_add(1));
    let mut buf = Vec::new();
    limited.read_to_end(&mut buf).map_err(Error::io(path))?;
    if buf.len() as u64 > cap || limited.limit() == 0 {
        return Err(Error::malformed(format!("exceeds the {cap}-byte cap for {kind}")).at(path));
    }
    Ok(buf)
}

/// Read up to `cap` bytes from the optional side file `dir/name`, returning `Ok(None)` only when
/// the path truly does not exist.
///
/// A dangling symlink (`File::open` returning `NotFound` while `symlink_metadata` still sees the
/// link), a directory, a permission error, or a file exceeding `cap` bytes (including a file that
/// grows after open or a non-regular stream such as a FIFO) returns an [`Error`] naming the
/// path instead of being silently skipped or read without bound.
pub fn read_optional_bytes(
    dir: &Path,
    name: &str,
    cap: u64,
    kind: &str,
) -> Result<Option<Vec<u8>>> {
    let path = dir.join(name);
    let file = match std::fs::File::open(&path) {
        Ok(file) => file,
        Err(e)
            if e.kind() == std::io::ErrorKind::NotFound
                && std::fs::symlink_metadata(&path)
                    .is_err_and(|m| m.kind() == std::io::ErrorKind::NotFound) =>
        {
            return Ok(None);
        }
        Err(e) => return Err(Error::io(&path)(e)),
    };
    if let Ok(meta) = file.metadata() {
        if meta.is_file() && meta.len() > cap {
            return Err(Error::malformed(format!(
                "{} bytes exceeds the {cap}-byte cap for {kind}",
                meta.len()
            ))
            .at(&path));
        }
    }
    read_bounded(file, cap, &path, kind).map(Some)
}

/// Read and parse one JSON side file of `dir`, `None` when it is absent.
pub fn read_json(dir: &Path, name: &str) -> Result<Option<Value>> {
    let Some(bytes) = read_optional_bytes(dir, name, MAX_JSON_BYTES, "a JSON side file")? else {
        return Ok(None);
    };
    let path = dir.join(name);
    serde_json::from_slice(&bytes)
        .map(Some)
        .map_err(|e| Error::malformed(format!("not valid JSON: {e}")).at(&path))
}

/// Open the Hugging Face model directory `dir`. See the module docs.
pub fn open_dir(dir: &Path) -> Result<Gguf> {
    let cfg = read_json(dir, layout::CONFIG)?.ok_or_else(|| {
        Error::malformed(format!("a model directory needs a {}", layout::CONFIG)).at(dir)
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
        let header = safetensors::parse_header(&mmap).map_err(|e| e.at(&path))?;
        if let Some(expect) = expect {
            check_shard_names(&header.tensors, &expect).map_err(|e| e.at(&path))?;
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
            Error::malformed("no token embedding (model.embed_tokens.weight) in the weights".into())
                .at(dir)
        })?;
    tokenizer::metadata(dir, arch, &cfg, embd_rows, &mut metadata)?;
    // `assemble` keeps the first shard's metadata, as it does for a GGUF shard set.
    parts
        .first_mut()
        .expect("the embedding was found in one of the parts")
        .metadata = metadata;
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
///
/// Only a genuinely absent shard index falls back to `model.safetensors`: any other open error (a
/// permission error, a directory at that path, or a dangling symlink whose `File::open` reports
/// `NotFound` while the link itself exists) is propagated with its real cause.
fn weight_files(dir: &Path) -> Result<Vec<WeightFile>> {
    let index = dir.join(INDEX);
    match std::fs::File::open(&index) {
        Ok(file) => {
            let size = file.metadata().map_err(Error::io(&index))?.len();
            if size > MAX_INDEX_BYTES {
                return Err(Error::malformed(format!(
                    "{size} bytes exceeds the {MAX_INDEX_BYTES}-byte cap for a shard index"
                ))
                .at(&index));
            }
            let by_file = layout::index_files(file, MAX_INDEX_BYTES, &index)?;
            return Ok(by_file.into_iter().map(|(f, t)| (f, Some(t))).collect());
        }
        Err(e)
            if e.kind() == std::io::ErrorKind::NotFound
                && std::fs::symlink_metadata(&index)
                    .is_err_and(|m| m.kind() == std::io::ErrorKind::NotFound) => {}
        Err(e) => return Err(Error::io(&index)(e)),
    }
    if dir.join(SINGLE).is_file() {
        return Ok(vec![(SINGLE.to_string(), None)]);
    }
    let pickle: Vec<String> = std::fs::read_dir(dir)
        .map_err(Error::io(dir))?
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
        return Err(Error::unsupported(format!(
            "the weights are pickle files ({}), which infr does not read — loading a pickle \
             runs code the file chooses. Use a safetensors or GGUF release of this model",
            pickle.join(", ")
        ))
        .at(dir));
    }
    Err(Error::malformed(format!("no {SINGLE} or {INDEX} in the directory")).at(dir))
}

/// A shard named by the index is a plain `.safetensors` file name inside the model directory: the
/// index is downloaded input, and a name with a separator or `..` would reach outside it.
///
/// # Errors
/// [`Error::Malformed`] for any other name.
pub fn check_shard_file_name(file: &str) -> Result<()> {
    let plain = !file.is_empty()
        && file != "."
        && file != ".."
        && !file.contains(['/', '\\', ':'])
        && file.ends_with(".safetensors");
    if plain {
        Ok(())
    } else {
        Err(Error::malformed(format!(
            "{INDEX}: shard {file:?} is not a .safetensors file name in the model directory"
        )))
    }
}

/// A shard must hold exactly the tensors the index assigns it: a tensor the index puts elsewhere,
/// or one it promises here that is missing, means the files are not the set the index describes.
fn check_shard_names(tensors: &[safetensors::StTensor], expect: &BTreeSet<String>) -> Result<()> {
    let have: BTreeSet<&str> = tensors.iter().map(|t| t.name.as_str()).collect();
    if let Some(extra) = have.iter().find(|n| !expect.contains(**n)) {
        return Err(Error::malformed(format!(
            "holds tensor '{extra}', which {INDEX} does not assign to it"
        )));
    }
    if let Some(missing) = expect.iter().find(|n| !have.contains(n.as_str())) {
        return Err(Error::malformed(format!(
            "{INDEX} assigns it tensor '{missing}', which it does not hold"
        )));
    }
    Ok(())
}

#[cfg(test)]
mod exl3_tests;
#[cfg(test)]
#[path = "hf/hf_tests.rs"]
mod tests;
