//! GGUF loader — `WeightSource` impl. Also reads a Hugging Face safetensors directory into the
//! same [`Gguf`] value (the `hf` module).
//!
//! Parses the GGUF binary format (little-endian) by mmap-ping the file and
//! walking a byte cursor through header → metadata KV pairs → tensor directory.
//! Quantised weight blocks are returned as-is; the backend owns dequantisation.
//!
//! References:
//!   `ref/llama.cpp/ggml/include/gguf.h`  (format spec)
//!   `ref/llama.cpp/ggml/include/ggml.h`  (ggml_type enum)
//!   llama.cpp PR #24423's `conversion/diffusion_gemma.py` (tensor names / keys)

pub mod dequant;
mod error;
pub mod exl3;
mod file;
mod hf;
mod layout;
mod mapping;
mod merged;
mod reader;
pub use hf::Exl3Weight;
pub use hf::layout as hf_layout;
mod safetensors;
mod split;
mod tensor_bytes;
pub use tensor_bytes::TensorBytes;
pub mod watch;

pub use error::{Error, Result};
pub use layout::{block_layout, checked_numel, checked_tensor_nbytes, ggml_type_of, nbytes};
pub use merged::qwen35_conv_channels;

use file::map_file;
use split::KEY_SPLIT_COUNT;
// The tests read these beside the items the loader itself uses.
#[cfg(test)]
use file::{DEFAULT_ALIGNMENT, GGUF_MAGIC, MAX_ALIGNMENT};
#[cfg(test)]
use infr_core::{loader::MetaValue, tensor::DType};
#[cfg(test)]
use layout::{GGML_TYPES, ggml_type_to_dtype};
#[cfg(test)]
use reader::{MAX_META_ARRAY_ELEMENTS, Reader};
#[cfg(test)]
use split::{KEY_SPLIT_NO, KEY_SPLIT_TENSORS_COUNT};

use infr_core::{
    WeightSource,
    blockio::{FileStamp, ShardHandle},
    loader::{Metadata, TensorInfo},
};
use memmap2::Mmap;
use std::{
    collections::BTreeMap,
    fs::File,
    path::{Path, PathBuf},
    sync::Arc,
};

// ─── public struct ────────────────────────────────────────────────────────────

/// A parsed, mmap-backed GGUF model — one file, or a whole `gguf-split` shard set.
///
/// Each `Mmap` handle keeps its shard's backing memory alive for the lifetime of this struct;
/// `tensor_bytes` returns slices directly into the mapping of the shard that holds the tensor.
pub struct Gguf {
    /// The files backing this model, in shard order (`split.no` 0, 1, …), each mapped whole. A
    /// single-file model has exactly one, and then every field below reads as it did before shard
    /// sets existed.
    shards: Vec<ShardFile>,
    /// Metadata from the FIRST shard, which is the only one carrying the model's own keys —
    /// llama.cpp's `gguf-split` copies the source KV store into shard 1 and writes only the three
    /// `split.*` keys into the rest.
    metadata: Metadata,
    /// Every shard's tensors, concatenated in shard order, then the [`Self::built`] ones.
    /// `TensorInfo::offset` of a mapped tensor is an offset into the SET's concatenated address
    /// space (see [`Gguf::tensor_file_range`]), so it alone locates the tensor: the shard is the
    /// one whose byte range contains it. A built tensor's offset is `0` and means nothing.
    tensors: Vec<TensorInfo>,
    /// Tensors whose bytes the loader built rather than mapped — what llama.cpp's converter would
    /// have computed into its file for a Hugging Face directory (`hf`). They are in no file, so
    /// they have no file range and no second reader ever reads them.
    built: Vec<BuiltTensor>,
    /// The EXL3 linears of a Hugging Face directory, by the GGUF name of the
    /// [`DType::Exl3`](infr_core::tensor::DType::Exl3) weight. Empty for every other
    /// model. See [`Gguf::exl3_weights`].
    exl3: BTreeMap<String, Exl3Weight>,
    /// The directory a Hugging Face model was read from; `None` for a GGUF. See
    /// [`Gguf::hf_dir`].
    hf_dir: Option<PathBuf>,
}

/// One tensor built at load: its name and its bytes, in the dtype and layout its
/// [`TensorInfo`] states.
pub(crate) struct BuiltTensor {
    pub(crate) name: String,
    pub(crate) bytes: Arc<[u8]>,
}

/// Where a tensor's bytes are: a range of one shard's mapping, or a built buffer.
enum Located<'a> {
    Mapped {
        shard: &'a ShardFile,
        off: usize,
        len: usize,
    },
    Built(&'a Arc<[u8]>),
}

/// One shard's mapping and where its bytes sit in the set's concatenated address space.
struct ShardFile {
    mmap: Arc<Mmap>,
    /// The descriptor `mmap` was made from, held for the model's life so a second reader of the
    /// file (the pager's disk tier, the weight watch) reads THIS file rather than whatever the
    /// path names by then — see [`Gguf::shard_handles`].
    file: File,
    /// `file` as it was just before it was mapped.
    stamp: FileStamp,
    /// The path this shard was opened from, for messages and for the extra handles a Windows
    /// reader opens — see [`Gguf::shard_handles`].
    path: PathBuf,
    /// Offset of this shard's first byte in the concatenated address space: the sum of every
    /// earlier shard's file length. Zero for the first shard, hence for every single-file model.
    file_base: u64,
}

// ─── Gguf::open ───────────────────────────────────────────────────────────────

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl Gguf {
    /// Open and parse a GGUF file.
    ///
    /// The file is memory-mapped; no tensor bytes are copied into RAM.
    ///
    /// Nothing else may write to or truncate the file while its mapping is live. A file-backed
    /// mapping is not immutable memory — another process editing the file mutates the bytes under
    /// the `&[u8]` slices `tensor_bytes` hands out, which is a data race on memory Rust believes
    /// is frozen.
    ///
    /// On Windows each file is opened without write sharing: no program can open it for writing
    /// while the model, a [`TensorBytes`] of it or a [`watch::WeightWatch::for_model`] watch of it
    /// lives, and the open fails while a program already has it open so. It fails over a writable
    /// mapping too, one whose handles are closed included (on NTFS; other filesystems are not
    /// checked). Renaming a new file over it still works.
    ///
    /// UNENFORCED INVARIANT on Unix: nothing holds a writer off, and a truncation also turns the
    /// next touch of a lost page into `SIGBUS`. The `SAFETY` note in `map_file` says what limits
    /// this. [`watch::WeightWatch`] notices a change where its callers check it; it prevents none.
    /// An advisory lock binds only writers that ask for one, and `cp` over the file does not. A
    /// private anonymous copy does close the hole, but it turns evictable page cache into memory
    /// the OS can only swap, so a model that nearly fills RAM stops being runnable.
    /// `docs/internals/disk-streaming.md` has the lock and the copy.
    ///
    /// # Shard sets
    /// A model written by llama.cpp's `gguf-split` is N files, each a complete GGUF carrying part
    /// of the tensor index at offsets relative to its OWN data region, with only the first holding
    /// the model's metadata. Opening any one of them yields the WHOLE model: `split.count` names
    /// the set, [`infr_core::gguf_split::shard_set`] names its files, and each is mapped
    /// separately — every shard keeps the shared file mapping described above, which is the point
    /// (the alternative, one concatenated anonymous buffer, is the copy this doc rejects, at five
    /// times the size).
    ///
    /// Everything the set claims about itself is checked rather than trusted, because a
    /// downloaded model's metadata and filenames are remote input: the filename's `-of-MMMMM`
    /// total must equal `split.count`, every shard's zero-based `split.no` must equal the position
    /// its own filename claims, every shard must agree on `split.count`, and the assembled tensor
    /// index must be exactly `split.tensors.count` entries with no name appearing twice. A missing
    /// shard fails naming the file.
    ///
    /// # Merged weights
    /// The DeltaNet weights a `qwen35`, `qwen35moe`, or `qwen4exp` file holds merged
    /// (`attn_qkv_gate`, `ssm_beta_alpha`) and the hyper-connection down/inject weights a
    /// `qwen4exp` file holds merged (`hc_attn_down_inject`, `hc_ffn_down_inject`) are listed and
    /// read under their split names, as ranges of the merged tensor's bytes. The merged name
    /// itself is in no list.
    ///
    /// # Hugging Face directories
    /// A DIRECTORY is read as a Hugging Face model checkout instead: `config.json`, the tokenizer
    /// files and `model.safetensors` (or a `model.safetensors.index.json` shard set). Its tensors
    /// and metadata are presented under the GGUF names llama.cpp's converter would give them, so
    /// everything downstream reads it as it reads a GGUF. Only unquantised weights (F32, F16, BF16)
    /// of the architectures the `hf` module maps are read; anything else is refused by name.
    ///
    /// # Errors
    /// [`Error::Io`] when a file cannot be read, [`Error::Malformed`] when one breaks its format or
    /// the files disagree, [`Error::Unsupported`] for what infr does not read, and
    /// [`Error::Changed`] when a file moves while it is mapped. Each names the file or directory.
    pub fn open(path: &Path) -> Result<Self> {
        Self::open_unnamed(path).map_err(|e| e.at(path))
    }

    /// [`Self::open`], with the errors that name no file still naming none.
    fn open_unnamed(path: &Path) -> Result<Self> {
        if path.is_dir() {
            return hf::open_dir(path);
        }
        let first = Self::map_and_parse(path)?;
        let model = match first.metadata.u64(KEY_SPLIT_COUNT) {
            // `gguf-split` writes `split.count` only when it actually splits, and a count of one
            // names this file and nothing else — so anything below two is the ordinary single-file
            // path, byte for byte what it was before shard sets existed.
            Some(count) if count > 1 => Self::open_split(first, count),
            _ => Self::assemble(vec![first], None),
        }?;
        model.split_merged()
    }

    /// Add tensors the loader built, each with the [`TensorInfo`] it is read under (its offset is
    /// ignored and stored as `0`). Refused when a name is already taken, mapped or built, or when
    /// the bytes are not exactly what the dtype and shape need: a lookup must never be ambiguous,
    /// and a reader trusts `nbytes`.
    pub(crate) fn with_built(mut self, built: Vec<(TensorInfo, Arc<[u8]>)>) -> Result<Self> {
        for (mut info, bytes) in built {
            if self.tensors.iter().any(|t| t.name == info.name) {
                return Err(Error::malformed(format!(
                    "a built tensor '{}' would shadow one of the same name",
                    info.name
                )));
            }
            let numel = checked_numel(&info.shape).ok_or_else(|| {
                Error::malformed(format!("built tensor '{}' shape overflows", info.name))
            })?;
            let want = checked_tensor_nbytes(info.dtype, numel).ok_or_else(|| {
                Error::malformed(format!(
                    "built tensor '{}' of {:?} {:?} has no byte count",
                    info.name, info.dtype, info.shape
                ))
            })?;
            if bytes.len() != want || info.nbytes != bytes.len() {
                return Err(Error::malformed(format!(
                    "built tensor '{}' holds {} bytes, not the {} its {:?} {:?} takes",
                    info.name,
                    bytes.len(),
                    want,
                    info.dtype,
                    info.shape
                )));
            }
            info.offset = 0;
            self.built.push(BuiltTensor {
                name: info.name.clone(),
                bytes,
            });
            self.tensors.push(info);
        }
        Ok(self)
    }

    /// Attach the EXL3 side table (`hf::open_dir`, which has already validated each entry's
    /// tensors and put them in the tensor list).
    pub(crate) fn with_exl3(mut self, exl3: BTreeMap<String, Exl3Weight>) -> Self {
        self.exl3 = exl3;
        self
    }

    /// Record the directory a Hugging Face model was read from (`hf::open_dir`).
    pub(crate) fn with_hf_dir(mut self, dir: &Path) -> Self {
        self.hf_dir = Some(dir.to_path_buf());
        self
    }

    /// The directory this model was read from, when it is a Hugging Face directory rather than a
    /// GGUF. The weights are in its shards ([`Self::shard_handles`]); the configuration and the
    /// tokenizer it also read are in files beside them, which anything keyed on the model's
    /// identity has to cover too.
    pub fn hf_dir(&self) -> Option<&Path> {
        self.hf_dir.as_deref()
    }

    /// The EXL3 linears of this model, keyed by the name of their
    /// [`DType::Exl3`](infr_core::tensor::DType::Exl3) weight tensor (the trellis bytes).
    /// Empty unless the model is a Hugging Face directory whose
    /// `config.json` declares EXL3. Each entry names the F16 scale vectors it needs, which are
    /// ordinary tensors of the model. [`exl3::dequant_exl3`] dequantizes one whole.
    pub fn exl3_weights(&self) -> &BTreeMap<String, Exl3Weight> {
        &self.exl3
    }

    /// One tensor's byte range in the model's concatenated file address space — the same
    /// `(absolute_offset, len)` the mapping uses, for a reader that opens the files itself instead
    /// of going through these mappings.
    ///
    /// That is the weight pager's disk tier (`infr_core::blockio`): it reads at explicit offsets so
    /// residency is its own decision rather than the page cache's. Bounds-checked identically to
    /// every mapped read, so a descriptor built from this can never name bytes outside the model.
    ///
    /// For a single file the offset IS a file offset. For a shard set the shards are addressed end
    /// to end in `split.no` order, and `infr_core::blockio::FileBlockIo::from_handles` — given the
    /// same files in the same order by [`Self::shard_handles`] — maps an offset back to the shard
    /// that holds it. A tensor never straddles that boundary: each lives wholly inside one shard.
    ///
    /// A tensor the loader built (a Hugging Face directory's converter transform) is in no file
    /// and is refused by name: its bytes come from [`Self::tensor_bytes_arc`] only.
    ///
    /// # Errors
    /// [`Error::NoTensor`] for a name the model has no tensor under, [`Error::Unsupported`] for a
    /// built tensor, [`Error::Malformed`] for a range outside its file.
    pub fn tensor_file_range(&self, name: &str) -> Result<(u64, usize)> {
        match self.resolve(name)? {
            Located::Mapped { shard, off, len } => Ok((shard.file_base + off as u64, len)),
            Located::Built(_) => Err(Error::unsupported(format!(
                "tensor '{name}' was built at load and is in no file"
            ))),
        }
    }

    /// The files this model was mapped from, in shard order: each one's open descriptor, the path
    /// it was opened by, and its [`FileStamp`] as of the mapping, whose length is the one every
    /// offset was computed against. What a second reader of the files — the pager's disk tier
    /// (`infr_core::blockio::FileBlockIo::from_handles`), the weight watch
    /// ([`watch::WeightWatch::for_model`]) — is built from.
    ///
    /// Descriptors, not paths, and that is the point: re-opening a path can land on a DIFFERENT
    /// file if the model was replaced since it was mapped (`infr pull` renames into place), and a
    /// same-size replacement read at these offsets is other weights with no error. The stamp
    /// covers what a descriptor cannot: the same file rewritten in place.
    pub fn shard_handles(&self) -> Vec<ShardHandle<'_>> {
        self.shards
            .iter()
            .map(|s| ShardHandle {
                file: &s.file,
                path: &s.path,
                stamp: s.stamp,
            })
            .collect()
    }

    /// Look up a tensor by name and return its built buffer, or the shard holding it plus its
    /// `(offset, len)` within THAT shard's mapping, bounds-checked against the shard's size with
    /// `checked_add` so a crafted offset/length can't overflow. Shared by
    /// [`Self::tensor_bytes_arc`] and [`WeightSource::tensor_bytes`] so the lookup + overflow-safe
    /// bounds check lives in exactly one place.
    fn resolve(&self, name: &str) -> Result<Located<'_>> {
        if let Some(b) = self.built.iter().find(|b| b.name == name) {
            return Ok(Located::Built(&b.bytes));
        }
        let info = self
            .tensors
            .iter()
            .find(|t| t.name == name)
            .ok_or_else(|| Error::NoTensor {
                path: None,
                name: name.to_owned(),
            })?;
        // `shards` is ordered by `file_base` and each covers its whole file, so the shard holding
        // an offset is the last one starting at or before it. A single-file model has one shard at
        // base 0, so this is always index 0 and the arithmetic below is the identity it used to be.
        let idx = self
            .shards
            .partition_point(|s| s.file_base <= info.offset)
            .saturating_sub(1);
        let shard = &self.shards[idx];
        let bad = |what: String| Error::malformed(what).at(&shard.path);
        let off = usize::try_from(info.offset - shard.file_base)
            .map_err(|_| bad(format!("tensor '{name}' offset overflows usize")))?;
        let end = off
            .checked_add(info.nbytes)
            .ok_or_else(|| bad(format!("tensor '{name}' byte range overflows usize")))?;
        if end > shard.mmap.len() {
            return Err(bad(format!(
                "tensor '{name}' byte range {off}..{end} exceeds the {} bytes of the file",
                shard.mmap.len()
            )));
        }
        Ok(Located::Mapped {
            shard,
            off,
            len: info.nbytes,
        })
    }
}

/// One shard parsed on its own, before the set is assembled: its position in the concatenated
/// address space is not known until every earlier shard has been mapped, so its tensor offsets are
/// still relative to its OWN data region.
struct ShardParts {
    mmap: Mmap,
    file: File,
    stamp: FileStamp,
    metadata: Metadata,
    tensors: Vec<TensorInfo>,
    /// Absolute byte offset into `mmap` where this shard's tensor data begins.
    data_region_start: usize,
    path: PathBuf,
}

// ─── WeightSource impl ────────────────────────────────────────────────────────

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl WeightSource for Gguf {
    fn metadata(&self) -> &Metadata {
        &self.metadata
    }

    fn tensors(&self) -> &[TensorInfo] {
        &self.tensors
    }

    /// Returns a slice into the mmap'd data region of the shard holding the named tensor.
    ///
    /// The slice lifetime is tied to `&self` (i.e. the `Gguf` struct keeps
    /// every shard's `Mmap` alive).
    fn tensor_bytes(&self, name: &str) -> infr_core::Result<&[u8]> {
        Ok(match self.resolve(name)? {
            Located::Mapped { shard, off, len } => &shard.mmap[off..off + len],
            Located::Built(bytes) => bytes,
        })
    }

    fn chat_template(&self) -> Option<&str> {
        self.metadata.str("tokenizer.chat_template")
    }
}

// ─── tests ────────────────────────────────────────────────────────────────────

#[cfg(test)]
#[path = "lib_tests.rs"]
mod tests;
