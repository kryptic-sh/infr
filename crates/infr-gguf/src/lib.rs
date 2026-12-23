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
pub mod exl3;
mod hf;
pub use hf::layout as hf_layout;
pub use hf::Exl3Weight;
mod safetensors;
pub mod watch;

use infr_core::{
    blockio::{FileStamp, ShardHandle},
    error::{Error, Result},
    gguf_split::{parse_shard, shard_set},
    loader::{MetaValue, Metadata, TensorInfo},
    tensor::DType,
    WeightSource,
};
use memmap2::Mmap;
use std::{
    collections::{BTreeMap, HashMap},
    fs::File,
    path::{Path, PathBuf},
    sync::Arc,
};

// ─── constants ────────────────────────────────────────────────────────────────

const GGUF_MAGIC: u32 = 0x46554747; // b"GGUF" little-endian
const DEFAULT_ALIGNMENT: usize = 32; // GGUF_DEFAULT_ALIGNMENT

/// Upper bound on `general.alignment`.
///
/// `general.alignment` is a `UINT32`, so values up to `1 << 31` (2 GiB) satisfy the positive
/// power-of-two check while still making `r.pos.div_ceil(alignment) * alignment` overflow on
/// 32-bit targets or push `data_region_start` gigabytes past the header. 16 MiB leaves ~19
/// binary orders of magnitude of headroom over the spec default (32) and any page/GPU alignment
/// constraint, while keeping `div_ceil(a) * a` safely bounded for any in-file cursor position.
const MAX_ALIGNMENT: usize = 16 << 20;

/// Cap on up-front `with_capacity` reservations driven by header counts (KV pairs, tensor info
/// entries, metadata arrays).
///
/// Decoded Rust entries (`MetaValue`, map buckets, tensor-info tuples) are tens of bytes each,
/// whereas an encoded entry can be as small as one byte, so clamping a reservation only by the
/// file's remaining byte length still lets a crafted count on a real-sized file request tens of
/// GiB before parsing anything and abort on OOM. Real headers hold at most a few thousand entries
/// and grow via `push`/`insert` past this cap.
const RESERVE_CAP: usize = 1024;

/// Per-file element budget across all metadata arrays in one GGUF shard (16 Mi elements).
///
/// Each metadata array element is stored as a [`MetaValue`], so an array of 1-byte `UINT8`
/// entries expands many times on the heap. Decremented at every array header on [`Reader`] so a
/// file cannot bypass the cap by splitting elements across many arrays, while leaving wide
/// headroom over real vocabularies and sign tables (typically under 1 Mi elements total).
const MAX_META_ARRAY_ELEMENTS: u64 = 16 << 20;

/// Maximum number of dimensions a GGUF tensor may declare — ggml's `GGML_MAX_DIMS`.
///
/// `n_dims` is read straight from the file as a `u32`. Without this bound a bogus value just
/// runs the shape loop until `read_u64` hits EOF, so a malformed file reports "unexpected end
/// of file" instead of the actual defect, and a value near `u32::MAX` spends the whole read
/// budget getting there. Naming the real problem at the point it is detectable is the whole
/// win; the reservation is already clamped by `r.remaining()`, so this is about diagnostics.
const MAX_TENSOR_DIMS: usize = 4;

/// Hard ceiling on how deeply metadata ARRAY values (GGUF type 9) may nest.
///
/// `read_meta_value` is recursive: an ARRAY reads an `elem_type` and then parses `count`
/// values of that type, and `elem_type` may itself be ARRAY. Each nesting level costs the
/// attacker only 12 bytes of file (u32 elem_type + u64 count) but one full stack frame of
/// ours, so a ~1 MB crafted GGUF nests ~85 000 deep and blows the stack — a SIGSEGV/abort
/// the caller cannot catch, not a `Result` it can report. Since `Gguf::open` is reachable
/// from "open this model I downloaded", that is a remote DoS on the whole process.
///
/// 64 is far above anything real: GGUF metadata in the wild is at most 2 levels deep
/// (arrays of strings, arrays of arrays for token-type tables), and llama.cpp's own reader
/// uses a comparable bound. Well-formed files never see this guard.
const MAX_META_DEPTH: usize = 64;

/// The `gguf-split` metadata keys (llama.cpp `LLM_KV_SPLIT_*`), written on EVERY shard of a split
/// model. `split.no` is ZERO-based while the filename's `-NNNNN-` field is one-based; the two must
/// agree, which is one of the checks [`Gguf::open`] makes.
const KEY_SPLIT_NO: &str = "split.no";
const KEY_SPLIT_COUNT: &str = "split.count";
const KEY_SPLIT_TENSORS_COUNT: &str = "split.tensors.count";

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
    /// The EXL3 linears of a Hugging Face directory, by the GGUF name of the [`DType::Exl3`]
    /// weight. Empty for every other model. See [`Gguf::exl3_weights`].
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

/// An owning, ref-counted view of a tensor's bytes in the mmap'd file — a zero-copy `[u8]` slice that
/// keeps the whole `Mmap` alive via `Arc`, so it can outlive the borrow of `&Gguf` (e.g. a CPU
/// backend buffer that reads weights straight from the mapping with no `memcpy`). For a tensor the
/// loader built (see [`Gguf::tensor_file_range`]) it holds the built buffer instead.
#[derive(Clone)]
pub struct TensorBytes {
    backing: Backing,
    off: usize,
    len: usize,
}

/// What a [`TensorBytes`] reads from.
#[derive(Clone)]
enum Backing {
    /// A shard's mapping, and that shard's [`ShardFile::file_base`], so
    /// [`TensorBytes::file_range`] can report the range in the concatenated address space rather
    /// than in one shard's file.
    Mapped { mmap: Arc<Mmap>, file_base: u64 },
    /// A tensor built at load.
    Built(Arc<[u8]>),
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl std::ops::Deref for TensorBytes {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        let all: &[u8] = match &self.backing {
            Backing::Mapped { mmap, .. } => mmap,
            Backing::Built(bytes) => bytes,
        };
        &all[self.off..self.off + self.len]
    }
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl AsRef<[u8]> for TensorBytes {
    fn as_ref(&self) -> &[u8] {
        self
    }
}

impl TensorBytes {
    /// This view's `(offset, len)` in the model's concatenated file address space, for a reader
    /// that opens the files instead of using the mapping (the pager's disk tier — see
    /// [`Gguf::tensor_file_range`], which reports the same numbers by tensor name).
    ///
    /// For a single-file model the offset is a plain file offset, because `Gguf::open` maps the
    /// whole file from byte 0 so the mapping and the file agree; `mapping_covers_the_whole_file`
    /// pins that. For a shard set it is that offset PLUS the lengths of the earlier shards, which
    /// is the same space `infr_core::blockio::FileBlockIo::from_handles` reads.
    ///
    /// `None` for a tensor the loader built: it is in no file, and re-reading one would give
    /// something else.
    pub fn file_range(&self) -> Option<(u64, usize)> {
        match &self.backing {
            Backing::Mapped { file_base, .. } => Some((file_base + self.off as u64, self.len)),
            Backing::Built(_) => None,
        }
    }

    /// Drop this view's pages from the process's resident set, leaving the mapping valid: a later
    /// read faults them back in from the OS file cache, or from disk. For a weight whose bytes
    /// were copied somewhere else (a discrete GPU's VRAM) and are not read through the mapping
    /// again, so the host stops holding a second copy. Pages shared with a neighbouring tensor go
    /// too and come back on their next read.
    ///
    /// `Err` with [`std::io::ErrorKind::Unsupported`] on a platform with no release call
    /// ([`infr_plat::mem::release_mapped`] names them); nothing is released then. A built tensor
    /// has no mapped pages, so there is nothing to release and this is `Ok`: its buffer is heap
    /// memory, which releasing would destroy rather than page out.
    pub fn release_resident(&self) -> std::io::Result<()> {
        match &self.backing {
            // SAFETY: a mapped `TensorBytes` is only built by `Gguf::tensor_bytes_arc`, over a
            // shard mapping `map_file` made with `Mmap::map` from a file opened read-only:
            // shared, read-only and file-backed, which is the contract `release_mapped` asks for.
            Backing::Mapped { .. } => unsafe { infr_plat::mem::release_mapped(self) },
            Backing::Built(_) => Ok(()),
        }
    }

    /// Bytes of this view's pages in the process's resident set right now (whole pages, so up to
    /// a page more at each end than the view's length). What
    /// [`Self::release_resident`] is observed through.
    pub fn resident_bytes(&self) -> std::io::Result<u64> {
        infr_plat::mem::resident_bytes(self)
    }
}

// ─── byte-cursor ──────────────────────────────────────────────────────────────

/// Human-readable GGUF metadata value type name for diagnostics.
fn gguf_type_name(vtype: u32) -> &'static str {
    match vtype {
        0 => "UINT8",
        1 => "INT8",
        2 => "UINT16",
        3 => "INT16",
        4 => "UINT32",
        5 => "INT32",
        6 => "FLOAT32",
        7 => "BOOL",
        8 => "STRING",
        9 => "ARRAY",
        10 => "UINT64",
        11 => "INT64",
        12 => "FLOAT64",
        _ => "UNKNOWN",
    }
}

/// Minimum encoded byte size of one GGUF metadata value of type `vtype`, refusing unknown tags.
fn min_encoded_size(vtype: u32) -> Result<u64> {
    match vtype {
        0 | 1 | 7 => Ok(1),   // UINT8, INT8, BOOL
        2 | 3 => Ok(2),       // UINT16, INT16
        4..=6 => Ok(4),       // UINT32, INT32, FLOAT32
        8 | 10..=12 => Ok(8), // STRING (u64 len), UINT64, INT64, FLOAT64
        9 => Ok(12),          // ARRAY (u32 elem_type + u64 count)
        _ => Err(Error::Loader(format!("GGUF: unknown value type {vtype}"))),
    }
}

struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
    remaining_array_elements: u64,
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl<'a> Reader<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self {
            buf,
            pos: 0,
            remaining_array_elements: MAX_META_ARRAY_ELEMENTS,
        }
    }

    /// Bytes left to read from the current cursor. Bounds how many encoded elements can still fit
    /// in the file (not a safe `with_capacity` size on its own, since decoded entries are much
    /// larger than their encoded bytes; see [`RESERVE_CAP`]).
    fn remaining(&self) -> usize {
        self.buf.len() - self.pos
    }

    fn ensure(&self, n: usize) -> Result<()> {
        // `checked_add`: a bogus near-`usize::MAX` length prefix must error, never
        // overflow `pos + n` (debug panic / release wrap → out-of-bounds slice panic).
        let end = self.pos.checked_add(n).ok_or_else(|| {
            Error::Loader(format!(
                "GGUF: length {n} at offset {} overflows usize",
                self.pos
            ))
        })?;
        if end > self.buf.len() {
            Err(Error::Loader(format!(
                "GGUF: unexpected EOF at offset {} (need {n} more bytes, file is {} bytes)",
                self.pos,
                self.buf.len()
            )))
        } else {
            Ok(())
        }
    }

    fn read_u8(&mut self) -> Result<u8> {
        self.ensure(1)?;
        let v = self.buf[self.pos];
        self.pos += 1;
        Ok(v)
    }

    fn read_i8(&mut self) -> Result<i8> {
        Ok(self.read_u8()? as i8)
    }

    fn read_u16(&mut self) -> Result<u16> {
        self.ensure(2)?;
        let v = u16::from_le_bytes(self.buf[self.pos..self.pos + 2].try_into().unwrap());
        self.pos += 2;
        Ok(v)
    }

    fn read_i16(&mut self) -> Result<i16> {
        Ok(self.read_u16()? as i16)
    }

    fn read_u32(&mut self) -> Result<u32> {
        self.ensure(4)?;
        let v = u32::from_le_bytes(self.buf[self.pos..self.pos + 4].try_into().unwrap());
        self.pos += 4;
        Ok(v)
    }

    fn read_i32(&mut self) -> Result<i32> {
        Ok(self.read_u32()? as i32)
    }

    fn read_u64(&mut self) -> Result<u64> {
        self.ensure(8)?;
        let v = u64::from_le_bytes(self.buf[self.pos..self.pos + 8].try_into().unwrap());
        self.pos += 8;
        Ok(v)
    }

    fn read_i64(&mut self) -> Result<i64> {
        Ok(self.read_u64()? as i64)
    }

    fn read_f32(&mut self) -> Result<f32> {
        self.ensure(4)?;
        let v = f32::from_le_bytes(self.buf[self.pos..self.pos + 4].try_into().unwrap());
        self.pos += 4;
        Ok(v)
    }

    fn read_f64(&mut self) -> Result<f64> {
        self.ensure(8)?;
        let v = f64::from_le_bytes(self.buf[self.pos..self.pos + 8].try_into().unwrap());
        self.pos += 8;
        Ok(v)
    }

    fn read_bool(&mut self) -> Result<bool> {
        Ok(self.read_u8()? != 0)
    }

    /// Read a GGUF string: u64 length prefix then UTF-8 bytes (no NUL).
    fn read_gguf_str(&mut self) -> Result<String> {
        let raw_len = self.read_u64()?;
        let len = usize::try_from(raw_len).map_err(|_| {
            Error::Loader(format!(
                "GGUF: string length {raw_len} overflows usize at offset {}",
                self.pos
            ))
        })?;
        self.ensure(len)?;
        let s = std::str::from_utf8(&self.buf[self.pos..self.pos + len])
            .map_err(|e| {
                Error::Loader(format!(
                    "GGUF: invalid UTF-8 string at offset {}: {e}",
                    self.pos
                ))
            })?
            .to_owned();
        self.pos += len;
        Ok(s)
    }

    /// Parse a metadata value given its GGUF type tag.
    ///
    /// Entry point for a top-level KV value; the recursion (nested ARRAYs) runs through
    /// [`Self::read_meta_value_at_depth`], which refuses to nest past [`MAX_META_DEPTH`].
    fn read_meta_value(&mut self, vtype: u32) -> Result<MetaValue> {
        self.read_meta_value_at_depth(vtype, 0)
    }

    /// Recursively parse a metadata value given its GGUF type tag, tracking how many ARRAY
    /// levels deep we already are so a crafted file cannot recurse us off the stack. See
    /// [`MAX_META_DEPTH`] for why the ceiling exists and why 64 is safe for real files.
    fn read_meta_value_at_depth(&mut self, vtype: u32, depth: usize) -> Result<MetaValue> {
        match vtype {
            0 => Ok(MetaValue::U64(self.read_u8()? as u64)), // UINT8
            1 => Ok(MetaValue::I64(self.read_i8()? as i64)), // INT8
            2 => Ok(MetaValue::U64(self.read_u16()? as u64)), // UINT16
            3 => Ok(MetaValue::I64(self.read_i16()? as i64)), // INT16
            4 => Ok(MetaValue::U64(self.read_u32()? as u64)), // UINT32
            5 => Ok(MetaValue::I64(self.read_i32()? as i64)), // INT32
            6 => Ok(MetaValue::F64(self.read_f32()? as f64)), // FLOAT32
            7 => Ok(MetaValue::Bool(self.read_bool()?)),     // BOOL
            8 => Ok(MetaValue::Str(self.read_gguf_str()?)),  // STRING
            9 => {
                // ARRAY: u32 elem_type, u64 count, then count × elem
                // Refuse before descending: an ARRAY-of-ARRAY chain costs 12 bytes per level
                // on disk and one stack frame here, so without this the parse dies by
                // stack overflow (uncatchable) instead of returning an error.
                if depth >= MAX_META_DEPTH {
                    return Err(Error::Loader(format!(
                        "GGUF: metadata array nesting exceeds the maximum depth of {MAX_META_DEPTH} at offset {}",
                        self.pos
                    )));
                }
                let elem_type = self.read_u32()?;
                let count = self.read_u64()?;
                let min_size = min_encoded_size(elem_type)?;
                if count > self.remaining_array_elements {
                    return Err(Error::Loader(format!(
                        "GGUF: metadata array of {count} elements exceeds remaining per-file \
                         element budget of {} (cap {MAX_META_ARRAY_ELEMENTS}) at offset {}",
                        self.remaining_array_elements, self.pos
                    )));
                }
                let remaining = self.remaining() as u64;
                let min_bytes = count.checked_mul(min_size).ok_or_else(|| {
                    Error::Loader(format!(
                        "GGUF: metadata array of {count} {} elements overflows byte size at \
                         offset {}",
                        gguf_type_name(elem_type),
                        self.pos
                    ))
                })?;
                if min_bytes > remaining {
                    return Err(Error::Loader(format!(
                        "GGUF: metadata array of {count} {} elements requires at least \
                         {min_bytes} bytes, exceeding {remaining} remaining bytes at offset {}",
                        gguf_type_name(elem_type),
                        self.pos
                    )));
                }
                self.remaining_array_elements -= count;
                // Fixed reservation cap: decoded `MetaValue` slots are far larger than encoded
                // bytes, so `Vec::push` grows past `RESERVE_CAP` as elements are actually read.
                let mut arr = Vec::with_capacity(count.min(RESERVE_CAP as u64) as usize);
                for _ in 0..count {
                    arr.push(self.read_meta_value_at_depth(elem_type, depth + 1)?);
                }
                Ok(MetaValue::Arr(arr))
            }
            10 => Ok(MetaValue::U64(self.read_u64()?)), // UINT64
            11 => Ok(MetaValue::I64(self.read_i64()?)), // INT64
            12 => Ok(MetaValue::F64(self.read_f64()?)), // FLOAT64
            _ => Err(Error::Loader(format!("GGUF: unknown value type {vtype}"))),
        }
    }
}

// ─── ggml_type → DType + block sizing ────────────────────────────────────────

/// The ggml type id of every dtype a GGUF tensor can have, read in both directions:
/// `ggml_type_to_dtype` by the loader, [`ggml_type_of`] by a writer.
const GGML_TYPES: &[(u32, DType)] = &[
    (0, DType::F32),
    (1, DType::F16),
    (2, DType::Q4_0), // GGML_TYPE_Q4_0: 32 elems, 18 bytes/block
    (3, DType::Q4_1), // GGML_TYPE_Q4_1: 32 elems, 20 bytes/block
    // 4,5 removed from ggml
    (6, DType::Q5_0),    // GGML_TYPE_Q5_0: 32 elems, 22 bytes/block
    (7, DType::Q5_1),    // GGML_TYPE_Q5_1: 32 elems, 24 bytes/block
    (8, DType::Q8_0),    // GGML_TYPE_Q8_0: 32 elems, 34 bytes/block
    (10, DType::Q2K),    // GGML_TYPE_Q2_K: 256 elems, 84 bytes/block
    (11, DType::Q3K),    // GGML_TYPE_Q3_K: 256 elems, 110 bytes/block
    (12, DType::Q4K),    // GGML_TYPE_Q4_K: 256 elems, 144 bytes/block
    (13, DType::Q5K),    // GGML_TYPE_Q5_K: 256 elems, 176 bytes/block
    (14, DType::Q6K),    // GGML_TYPE_Q6_K: 256 elems, 210 bytes/block
    (16, DType::Iq2Xxs), // GGML_TYPE_IQ2_XXS: 256 elems, 66 bytes/block
    (17, DType::Iq2Xs),  // GGML_TYPE_IQ2_XS: 256 elems, 74 bytes/block
    (18, DType::Iq3Xxs), // GGML_TYPE_IQ3_XXS: 256 elems, 98 bytes/block
    (19, DType::Iq1S),   // GGML_TYPE_IQ1_S: 256 elems, 50 bytes/block
    (20, DType::Iq4Nl),  // GGML_TYPE_IQ4_NL: 32 elems, 18 bytes/block
    (21, DType::Iq3S),   // GGML_TYPE_IQ3_S: 256 elems, 110 bytes/block
    (22, DType::Iq2S),   // GGML_TYPE_IQ2_S: 256 elems, 82 bytes/block
    (23, DType::Iq4Xs),  // GGML_TYPE_IQ4_XS: 256 elems, 136 bytes/block
    // GGML_TYPE_I32: a plain 4-byte integer tensor, not a weight. Shipped models carry these as
    // lookup TABLES that a kernel indexes with — DeepSeek V4's `blk.N.ffn_gate_tid2eid.weight`
    // hash-routing table (token id → expert ids) is the first one infr meets.
    (26, DType::I32),
    (29, DType::Iq1M),    // GGML_TYPE_IQ1_M: 256 elems, 56 bytes/block
    (30, DType::Bf16),    // GGML_TYPE_BF16
    (34, DType::Tq1_0),   // GGML_TYPE_TQ1_0: 256 elems, 54 bytes/block
    (35, DType::Tq2_0),   // GGML_TYPE_TQ2_0: 256 elems, 66 bytes/block
    (39, DType::Mxfp4),   // GGML_TYPE_MXFP4: 32 elems, 17 bytes/block
    (40, DType::Nvfp4),   // GGML_TYPE_NVFP4: 64 elems, 36 bytes/block
    (41, DType::Q1_0),    // GGML_TYPE_Q1_0: 128 elems, 18 bytes/block (1-bit signs)
    (42, DType::Q2_0),    // GGML_TYPE_Q2_0: 64 elems, 18 bytes/block (Bonsai ternary)
    (142, DType::Pq2_0),  // Prism ML GGML_TYPE_PQ2_0: 128 elems, 34 bytes/block
    (143, DType::Ptq1_0), // Prism ML GGML_TYPE_PTQ1_0: 128 elems, 28 bytes/block
    (144, DType::Pq1_0),  // Prism ML GGML_TYPE_PQ1_0: 64 elems, 10 bytes/block
    (36, DType::I2S),     // GGML_TYPE_I2_S (microsoft/BitNet): ternary 2bpw + per-tensor f32 scale
];

#[cfg_attr(feature = "profile", infr_prof::instrument)]
fn ggml_type_to_dtype(name: &str, t: u32) -> Result<DType> {
    GGML_TYPES
        .iter()
        .find(|&&(id, _)| id == t)
        .map(|&(_, dtype)| dtype)
        .ok_or_else(|| Error::Unsupported(format!("GGUF: tensor '{name}' uses ggml type {t}")))
}

/// The ggml type id a tensor of `dtype` is stored under, or `None` for a dtype GGUF has no id for.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn ggml_type_of(dtype: DType) -> Option<u32> {
    GGML_TYPES
        .iter()
        .find(|&&(_, d)| d == dtype)
        .map(|&(id, _)| id)
}

/// Returns `(elements_per_block, bytes_per_block)` for the GGUF block layout.
///
/// Thin re-export of [`infr_core::decode_spec::block_layout`], the single source of truth for block
/// geometry (sizes from llama.cpp `ggml/src/ggml.c` `type_traits[]` `.blck_size` / `.type_size`;
/// each arm's defining formula is cross-checked there by `block_bytes_match_the_ggml_formulas`).
/// GGUF dim order: `ne[0]` is the fastest-varying axis (innermost / columns).
/// Public so placement code (dense layer streaming) can align streamed slot strides to whole
/// quant blocks — a slot base that isn't a whole number of blocks breaks the kernels'
/// element-offset weight addressing.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn block_layout(dtype: DType) -> (usize, usize) {
    infr_core::decode_spec::block_layout(dtype)
}

/// Bytes for `numel` elements of `dtype`, ROUNDED UP to a whole number of blocks.
///
/// `numel` is required to be a whole number of blocks — every real caller either owns a whole
/// tensor (validated at load, see [`Gguf::open`]'s `block_elems` check) or deliberately sizes a
/// block-aligned PREFIX. The rounding is what happens if that precondition is ever broken, and the
/// direction matters: plain `(numel / be) * bb` TRUNCATES, so a numel one element short of a block
/// boundary silently reports a SHORT byte count — for `Q4_K` with `numel = 100` it reports ZERO —
/// and every bounds check downstream (`resolve` against the file size, a `&b[..pb]` prefix slice)
/// then passes trivially while dequant/upload code works from a slice that doesn't cover the data
/// it is about to address. Rounding up can only ever produce a range that is too LARGE, which the
/// same bounds checks catch loudly instead. `debug_assert` states the contract so a new caller that
/// breaks it trips in tests rather than inheriting the rounding.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
fn checked_tensor_nbytes(dtype: DType, numel: usize) -> Option<usize> {
    // i2_s stores `numel/4` bytes of 2-bit ternary codes followed by ONE per-tensor f32 scale (see
    // `DType::I2S`). The scale is part of the tensor's data region (in the file the tensor
    // occupies more, see `i2s_stored_nbytes`, but the readable tensor bytes end after the scale).
    // Size the slice to include it so `dequant_codebook` can read the scale from the tail. An empty
    // tensor stores nothing, scale included, so it reads nothing.
    if dtype == DType::I2S {
        if numel == 0 {
            return Some(0);
        }
        debug_assert!(
            numel.is_multiple_of(4),
            "i2_s packs 4 ternary codes per byte; numel {numel} is not a multiple of 4"
        );
        return numel.div_ceil(4).checked_add(4);
    }
    // EXL3 trellis tiles are not a per-row block format and have no byte count per element count
    // (it depends on the bit width): a tensor of it is sized by its safetensors header.
    if dtype == DType::Exl3 {
        return None;
    }
    let (be, bb) = block_layout(dtype);
    debug_assert!(
        numel.is_multiple_of(be),
        "{dtype:?} blocks hold {be} elements; numel {numel} is not a whole number of blocks"
    );
    numel.div_ceil(be).checked_mul(bb)
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
fn tensor_nbytes(dtype: DType, numel: usize) -> usize {
    checked_tensor_nbytes(dtype, numel).unwrap_or_else(|| {
        panic!("{dtype:?} tensor of {numel} elements has no byte count (overflow, or EXL3, which has no per-row block size)")
    })
}

/// Bytes occupied by `numel` elements of `dtype` in its GGUF block layout (`numel` must be a whole
/// number of blocks). Public helper so backends can size a block-aligned prefix (e.g. a quantized
/// KV cache: dequant only the first `kv_len` rows).
///
/// This is the second entry point into `tensor_nbytes` — the first being tensor sizing in
/// [`Gguf::open`], which REJECTS a misaligned `numel` outright. This one cannot: its callers pass a
/// prefix length they computed themselves, so there is no tensor name to name and no `Result` in
/// the signatures of the CPU kernels that call it (`kvquant::quantize_row`, the KV dequant prefix
/// in `infr-cpu`, the seam runner's per-row weight stride). Making it fallible would push a
/// `Result` into those hot loops for a condition their own callers already guarantee — the
/// block-quant KV path is gated on `kv_row_align_ok`, and a weight row is `n_embd` elements wide.
/// The contract is instead enforced by `tensor_nbytes`'s `debug_assert` plus its round-UP
/// behaviour, so a violation is a loud test failure or an out-of-range slice panic, never a
/// silently short buffer.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn nbytes(dtype: DType, numel: usize) -> usize {
    tensor_nbytes(dtype, numel)
}

/// `(elements_per_block, bytes_per_block)` of the legacy Prism ML Q2_0 layout: group-128 blocks,
/// byte-identical to [`DType::Pq2_0`] (ggml type id 142), that older Bonsai `*-Q2_0.gguf` files
/// store under type id 42 — the id of the group-64 [`DType::Q2_0`].
const LEGACY_Q2_0_BLOCK: (usize, usize) = infr_core::decode_spec::block_layout(DType::Pq2_0);

/// Appended to a layout error that the legacy Q2_0 layout explains exactly.
const LEGACY_Q2_0_HINT: &str = "; this matches the legacy Prism ML Q2_0 layout (group-128 \
    blocks, the PQ2_0 layout, stored under ggml type id 42), but type id 42 is the group-64 Q2_0 \
    format: use the model's group-64 `*-Q2_0_g64.gguf` file or its `*-PQ2_0.gguf` file (the \
    same group-128 blocks under type id 142), both of which this build loads";

/// Bytes an i2_s tensor of `numel` elements occupies in the file: its packed codes plus a 32-byte
/// tail, of which infr reads only the leading f32 scale. BitNet's ggml sizes it so
/// (`ggml_nbytes`: `nbytes / 4 + 32` for `GGML_TYPE_I2_S`, in the llama.cpp that microsoft/BitNet
/// pins as `3rdparty/llama.cpp`), and its gguf.cpp places the next tensor by that size. An empty
/// tensor occupies nothing, as `ggml_nbytes` returns 0 for any tensor with an empty dimension.
fn i2s_stored_nbytes(numel: usize) -> Option<usize> {
    if numel == 0 {
        return Some(0);
    }
    (numel / 4).checked_add(32)
}

/// Refuse a file whose tensor offsets do not match the sizes computed from their shapes and
/// types.
///
/// The rule is gguf.cpp's (`gguf_init_from_file_impl`): tensors are stored in header order, each
/// starting where the one listed before it ends, padded up to `alignment`, the first at offset 0.
/// gguf.cpp refuses anything else, so a file it accepts passes here wherever infr sizes each type
/// as ggml does. Without the check a tensor whose type infr sizes differently from the producer
/// (see [`LEGACY_Q2_0_BLOCK`]) loads and decodes its neighbours' bytes without any error. As in
/// the Prism fork's gguf.cpp, a mismatch that the legacy group-128 Q2_0 layout explains exactly
/// is named, with the file to use instead.
///
/// Each tensor must also end inside the file (`file_len` bytes, data region at
/// `data_region_start`), as llama.cpp's model loader requires, so a truncated file fails here. A
/// legacy file whose Q2_0 tensors come last fails this way rather than on an offset, and gets the
/// same hint when the file ends exactly where the legacy layout does.
fn check_tensor_layout(
    tensors: &[TensorInfo],
    alignment: usize,
    data_region_start: usize,
    file_len: usize,
) -> Result<()> {
    let overflow = |name: &str| Error::Loader(format!("GGUF: tensor '{name}' size overflows u64"));
    let pad = |n: u64| n.checked_next_multiple_of(alignment as u64);
    // Where the next tensor starts: as sized here, and as sized if every Q2_0 tensor so far were
    // in the legacy layout.
    let mut expected: u64 = 0;
    let mut legacy_expected: u64 = 0;
    let mut has_q2_0 = false;
    for t in tensors {
        if t.offset != expected {
            let mut msg = format!(
                "GGUF: tensor '{}' has offset {}, expected {expected} (each tensor must start \
                 where the one listed before it ends, padded to the {alignment}-byte alignment)",
                t.name, t.offset
            );
            if has_q2_0 && t.offset == legacy_expected {
                msg.push_str(LEGACY_Q2_0_HINT);
            }
            return Err(Error::Loader(msg));
        }
        let numel: usize = t.shape.iter().product();
        let stored = if t.dtype == DType::I2S {
            i2s_stored_nbytes(numel).ok_or_else(|| overflow(&t.name))?
        } else {
            t.nbytes
        };
        let padded = pad(stored as u64).ok_or_else(|| overflow(&t.name))?;
        // A Q2_0 row that is not whole group-128 blocks keeps its group-64 size, as in the fork:
        // the legacy layout cannot hold such a row. With whole blocks per row, the legacy size is
        // whole blocks of the tensor's elements.
        let (be, bb) = LEGACY_Q2_0_BLOCK;
        let ne0 = t.shape.first().copied().unwrap_or(1);
        has_q2_0 |= t.dtype == DType::Q2_0;
        let legacy_padded = if t.dtype == DType::Q2_0 && ne0.is_multiple_of(be) {
            pad((numel / be * bb) as u64).ok_or_else(|| overflow(&t.name))?
        } else {
            padded
        };

        let end = (data_region_start as u64)
            .checked_add(t.offset)
            .and_then(|s| s.checked_add(stored as u64))
            .ok_or_else(|| overflow(&t.name))?;
        if end > file_len as u64 {
            let mut msg = format!(
                "GGUF: tensor '{}' ends at byte {end}, past the end of the file ({file_len} \
                 bytes); the file is truncated or corrupt",
                t.name
            );
            let legacy_end = (data_region_start as u64)
                .checked_add(legacy_expected)
                .and_then(|s| s.checked_add(legacy_padded));
            if has_q2_0 && legacy_end == Some(file_len as u64) {
                msg.push_str(LEGACY_Q2_0_HINT);
            }
            return Err(Error::Loader(msg));
        }

        expected = expected
            .checked_add(padded)
            .ok_or_else(|| overflow(&t.name))?;
        legacy_expected = legacy_expected
            .checked_add(legacy_padded)
            .ok_or_else(|| overflow(&t.name))?;
    }
    Ok(())
}

/// Open, stamp and map one model file whole, read-only: the step every file a [`Gguf`] is built
/// from goes through, whatever its format (a GGUF, or a shard of a safetensors directory).
///
/// UNENFORCED INVARIANT: the file is not modified while the returned `Mmap` is live — see
/// [`Gguf::open`].
fn map_file(path: &Path) -> Result<(File, FileStamp, Mmap)> {
    let file = File::open(path)?;
    // Stamped BEFORE mapping, so any write that lands after it — including one between here
    // and the map — moves the stamp and is caught by whoever checks it later.
    let stamp = FileStamp::of(&file)?;
    // SAFETY: the file is not modified while this Mmap is live — see `Gguf::open`.
    let mmap = unsafe { Mmap::map(&file) }?;
    // A length that moved between the stamp and the map would leave the stamp describing a
    // file the mapping does not cover, and every later check comparing against the wrong size.
    if mmap.len() as u64 != stamp.len {
        return Err(Error::Loader(format!(
            "{} changed while it was being mapped: {} bytes when opened, {} mapped",
            path.display(),
            stamp.len,
            mmap.len()
        )));
    }

    // Best-effort madvise hints. All are advisory: `advise()` returns an
    // `io::Result`, but a rejected/unsupported hint must never fail the load —
    // weight correctness does not depend on any hint landing, so we swallow errors.
    // NOTE: we deliberately do NOT use `Advice::Sequential`. Decode re-reads the
    // ENTIRE model every token, so `MADV_SEQUENTIAL`'s drop-behind eviction would
    // throw away pages we need on the very next token — wrong for this access
    // pattern. Only `WillNeed`/`HugePage` fit.
    #[cfg(unix)]
    {
        // Populate/readahead the whole mapping into the page cache now, front-loading
        // the weight read at load instead of faulting it in lazily on the first token.
        let _ = mmap.advise(memmap2::Advice::WillNeed);
        // Linux only: request 2 MB transparent huge pages to cut dTLB page-walks over
        // the multi-GB sequential weight stream. On file-backed mmaps this is frequently
        // a no-op (THP-for-filesystem is not always enabled) — hence best-effort.
        #[cfg(target_os = "linux")]
        let _ = mmap.advise(memmap2::Advice::HugePage);
    }
    Ok((file, stamp, mmap))
}

// ─── Gguf::open ───────────────────────────────────────────────────────────────

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl Gguf {
    /// Open and parse a GGUF file.
    ///
    /// The file is memory-mapped; no tensor bytes are copied into RAM.
    ///
    /// UNENFORCED INVARIANT: nothing else may write to or truncate the file while this `Mmap` is
    /// live. A file-backed mapping is not immutable memory — another process editing the file
    /// mutates the bytes under the `&[u8]` slices `tensor_bytes` hands out, which is a data race
    /// on memory Rust believes is frozen, and truncating it turns a resident page into `SIGBUS`.
    /// The `SAFETY` note below is a claim about the environment, not a guarantee this code makes.
    ///
    /// TODO: hold an exclusive advisory lock on the fd for the mapping's whole lifetime — i.e.
    /// keep the `File` in the struct, `flock(LOCK_EX | LOCK_NB)` (Windows: `LockFileEx` with
    /// `LOCKFILE_EXCLUSIVE_LOCK`) at open, and drop it with the mapping — so a concurrent writer
    /// is refused rather than trusted. Two things to settle before doing it: advisory locks bind
    /// only cooperating processes (`flock` does not stop a writer that never asks for the lock,
    /// so this narrows the window rather than closing it), and taking a lock EXCLUSIVE would stop
    /// two `infr` processes from sharing one model, which is a normal thing to want and the
    /// reason a shared lock is probably the right call for readers.
    ///
    /// Copying the file into an anonymous mapping DOES close the hole, and was tried — it is not
    /// affordable. Measured on a 16 GiB Qwen3.6-27B with a warm page cache: warm load 1.87 s →
    /// 10.5 s, and 14 GiB of evictable page cache became 20.2 GiB of anonymous RSS. Weights that
    /// the kernel could previously reclaim under pressure become swap-only, so a model larger
    /// than RAM stops being merely slow and starts being unrunnable.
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
    /// # Hugging Face directories
    /// A DIRECTORY is read as a Hugging Face model checkout instead: `config.json`, the tokenizer
    /// files and `model.safetensors` (or a `model.safetensors.index.json` shard set). Its tensors
    /// and metadata are presented under the GGUF names llama.cpp's converter would give them, so
    /// everything downstream reads it as it reads a GGUF. Only unquantised weights (F32, F16, BF16)
    /// of the architectures the `hf` module maps are read; anything else is refused by name.
    pub fn open(path: &Path) -> Result<Self> {
        if path.is_dir() {
            return hf::open_dir(path);
        }
        let first = Self::map_and_parse(path)?;
        match first.metadata.u64(KEY_SPLIT_COUNT) {
            // `gguf-split` writes `split.count` only when it actually splits, and a count of one
            // names this file and nothing else — so anything below two is the ordinary single-file
            // path, byte for byte what it was before shard sets existed.
            Some(count) if count > 1 => Self::open_split(first, count),
            _ => Self::assemble(vec![first], None),
        }
    }

    /// Follow the opened shard's `split.count` to the rest of the set, then assemble the model.
    ///
    /// `opened` is the shard the CALLER named, which need not be the first: a later shard carries
    /// no model metadata at all (no architecture, no hyperparameters — `gguf-split` copies the KV
    /// store into shard 1 and writes only the three `split.*` keys into the rest), so loading one
    /// on its own could never produce a runnable model. The set is therefore re-rooted at shard 1,
    /// which the filename convention names without needing anything else from the user, and
    /// `infr run <any shard>` loads the whole model. The shard already mapped is placed at its own
    /// index rather than mapped a second time.
    fn open_split(opened: ShardParts, count: u64) -> Result<Self> {
        let (names, dir, opened_idx) = {
            let fname = opened
                .path
                .file_name()
                .and_then(|s| s.to_str())
                .ok_or_else(|| {
                    Error::Loader(format!(
                        "GGUF: {} declares {KEY_SPLIT_COUNT} = {count}, but its filename is not \
                         usable text, so the other shards cannot be named",
                        opened.path.display()
                    ))
                })?;
            // The filename is what BOUNDS the set: `parse_shard` refuses a field wider than
            // `gguf-split` writes, so a hostile `split.count` cannot make us enumerate (or open)
            // more files than a five-digit total allows.
            let Some(shard) = parse_shard(fname) else {
                return Err(Error::Loader(format!(
                    "GGUF: {fname} declares {KEY_SPLIT_COUNT} = {count}, but its name is not a \
                     `<base>-NNNNN-of-MMMMM.gguf` shard name, so the rest of the set cannot be \
                     found — rename the shards to the `gguf-split` convention"
                )));
            };
            if u64::from(shard.total) != count {
                return Err(Error::Loader(format!(
                    "GGUF: {fname} is named as one of {} shards but declares \
                     {KEY_SPLIT_COUNT} = {count} — the file's name and its metadata disagree \
                     about how many shards this model has",
                    shard.total
                )));
            }
            // The index is 1-based, so `0` is not a position at all (and would underflow the
            // conversion below), and a shard numbered past the total is not in the set it names.
            if shard.index < 1 || u64::from(shard.index) > count {
                return Err(Error::Loader(format!(
                    "GGUF: {fname} is numbered {} of {count} — a shard's index runs from 1 to the \
                     total, so this file is not a member of the set its own name describes",
                    shard.index
                )));
            }
            (
                shard_set(fname),
                opened.path.parent().unwrap_or(Path::new(".")).to_path_buf(),
                shard.index as usize - 1,
            )
        };
        // `shard.index` is 1-based and `split.no` is 0-based; this is the check that they agree for
        // the shard we were handed, and it is what makes `opened_idx` trustworthy as a position.
        Self::check_shard_position(&opened, opened_idx, count)?;

        let mut opened = Some(opened);
        let mut parts = Vec::with_capacity(names.len());
        for (i, name) in names.iter().enumerate() {
            let part = match opened.take_if(|_| i == opened_idx) {
                Some(p) => p,
                None => {
                    let path = dir.join(name);
                    let p = Self::map_and_parse(&path).map_err(|e| {
                        Error::Loader(format!(
                            "GGUF: shard {} of {count} ({}): {e}",
                            i + 1,
                            path.display()
                        ))
                    })?;
                    Self::check_shard_position(&p, i, count)?;
                    p
                }
            };
            parts.push(part);
        }

        // Written by `gguf-split` on every shard; read from the FIRST, which is the shard whose
        // metadata this model is loaded with. Its absence leaves nothing to check the assembled
        // index against, which for a format that always carries it means the file is not what it
        // says it is.
        let expect = parts[0]
            .metadata
            .u64(KEY_SPLIT_TENSORS_COUNT)
            .ok_or_else(|| {
                Error::Loader(format!(
                    "GGUF: {} declares {KEY_SPLIT_COUNT} = {count} but carries no \
                     {KEY_SPLIT_TENSORS_COUNT}, so the assembled tensor index cannot be checked \
                     for completeness",
                    parts[0].path.display()
                ))
            })?;
        Self::assemble(parts, Some(expect))
    }

    /// Check one shard's `split.no` / `split.count` against the position its FILENAME claims.
    ///
    /// Both numbers are how the set is stitched together, so a disagreement means these files are
    /// not the set they say they are — a renamed file, a mixed-up download, one shard from a
    /// different quantisation — and every tensor in the offending shard would be read from the
    /// wrong file. `index0` is the ZERO-based position, matching `split.no`.
    fn check_shard_position(parts: &ShardParts, index0: usize, count: u64) -> Result<()> {
        let path = parts.path.display();
        let Some(no) = parts.metadata.u64(KEY_SPLIT_NO) else {
            return Err(Error::Loader(format!(
                "GGUF: {path} is named as shard {} of {count} but carries no {KEY_SPLIT_NO} — it \
                 is not part of a `gguf-split` set",
                index0 + 1
            )));
        };
        if no != index0 as u64 {
            return Err(Error::Loader(format!(
                "GGUF: {path} is named as shard {} of {count} but declares {KEY_SPLIT_NO} = {no} \
                 (shard {}) — its name and its metadata disagree about which shard it is",
                index0 + 1,
                no + 1
            )));
        }
        let Some(declared) = parts.metadata.u64(KEY_SPLIT_COUNT) else {
            return Err(Error::Loader(format!(
                "GGUF: {path} is named as shard {} of {count} but carries no {KEY_SPLIT_COUNT}",
                index0 + 1
            )));
        };
        if declared != count {
            return Err(Error::Loader(format!(
                "GGUF: {path} declares {KEY_SPLIT_COUNT} = {declared} but the rest of the set \
                 declares {count} — these files are not one model"
            )));
        }
        Ok(())
    }

    /// Place mapped shards end to end into one model: shard 1's metadata, every shard's tensors in
    /// order, and each tensor's offset rewritten into the set's concatenated address space.
    ///
    /// `expect_tensors` is `split.tensors.count` for a shard set, `None` for a single file (which
    /// has nothing to compare against — its header's own `tensor_count` already drove the parse).
    fn assemble(parts: Vec<ShardParts>, expect_tensors: Option<u64>) -> Result<Self> {
        let mut shards: Vec<ShardFile> = Vec::with_capacity(parts.len());
        let mut tensors: Vec<TensorInfo> = Vec::new();
        let mut metadata: Option<Metadata> = None;
        let mut file_base: u64 = 0;

        for part in parts {
            let ShardParts {
                mmap,
                file,
                stamp,
                metadata: md,
                tensors: mut ts,
                data_region_start,
                path,
            } = part;
            // Rewrite each tensor's shard-local data-region offset into the SET's concatenated
            // address space ONCE, here. That single number then locates the tensor completely —
            // `resolve` finds the owning shard from it — so there is no second per-tensor table
            // that could drift out of step with the tensor list it describes.
            let this_base = file_base;
            let data_base = this_base
                .checked_add(data_region_start as u64)
                .ok_or_else(|| Error::Loader("GGUF: shard set is larger than u64 bytes".into()))?;
            for t in ts.iter_mut() {
                t.offset = data_base.checked_add(t.offset).ok_or_else(|| {
                    Error::Loader(format!("tensor '{}' offset overflows u64", t.name))
                })?;
            }
            file_base = this_base
                .checked_add(mmap.len() as u64)
                .ok_or_else(|| Error::Loader("GGUF: shard set is larger than u64 bytes".into()))?;
            tensors.append(&mut ts);
            // Only the first shard's metadata is kept: the rest carry nothing but `split.*`.
            metadata.get_or_insert(md);
            shards.push(ShardFile {
                mmap: Arc::new(mmap),
                file,
                stamp,
                path,
                file_base: this_base,
            });
        }

        // Duplicate tensor names are malformed input and must not be silently accepted.
        // `resolve` looks a tensor up with a linear `find`, so with two entries sharing a
        // name the FIRST always wins and the second is unreachable — different offsets,
        // different shapes, possibly a different dtype, and nothing anywhere reports that
        // half the file was ignored. Rejecting at load is the only place the ambiguity is
        // visible; afterwards every consumer just gets a plausible-looking answer. One
        // `HashSet` pass over the (few thousand, at most) names costs nothing measurable.
        // Across a shard set it also catches the same tensor arriving from two shards.
        {
            let mut seen: std::collections::HashSet<&str> =
                std::collections::HashSet::with_capacity(tensors.len());
            for t in &tensors {
                if !seen.insert(t.name.as_str()) {
                    return Err(Error::Loader(format!(
                        "GGUF: duplicate tensor name '{}' — the file declares it more than \
                         once, so which entry a lookup resolves to is ambiguous",
                        t.name
                    )));
                }
            }
        }

        if let Some(expect) = expect_tensors {
            if tensors.len() as u64 != expect {
                return Err(Error::Loader(format!(
                    "GGUF: the {} shards hold {} tensors between them but the model declares \
                     {KEY_SPLIT_TENSORS_COUNT} = {expect} — the set is incomplete or mismatched",
                    shards.len(),
                    tensors.len()
                )));
            }
        }

        Ok(Gguf {
            shards,
            metadata: metadata.expect("a model is assembled from at least one shard"),
            tensors,
            built: Vec::new(),
            exl3: BTreeMap::new(),
            hf_dir: None,
        })
    }

    /// Add tensors the loader built, each with the [`TensorInfo`] it is read under (its offset is
    /// ignored and stored as `0`). Refused when a name is already taken, mapped or built, or when
    /// the bytes are not exactly what the dtype and shape need: a lookup must never be ambiguous,
    /// and a reader trusts `nbytes`.
    pub(crate) fn with_built(mut self, built: Vec<(TensorInfo, Arc<[u8]>)>) -> Result<Self> {
        for (mut info, bytes) in built {
            if self.tensors.iter().any(|t| t.name == info.name) {
                return Err(Error::Loader(format!(
                    "a built tensor '{}' would shadow one of the same name",
                    info.name
                )));
            }
            let numel = info
                .shape
                .iter()
                .try_fold(1usize, |n, &d| n.checked_mul(d))
                .ok_or_else(|| {
                    Error::Loader(format!("built tensor '{}' shape overflows", info.name))
                })?;
            if bytes.len() != nbytes(info.dtype, numel) || info.nbytes != bytes.len() {
                return Err(Error::Loader(format!(
                    "built tensor '{}' holds {} bytes, not the {} its {:?} {:?} takes",
                    info.name,
                    bytes.len(),
                    nbytes(info.dtype, numel),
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

    /// The EXL3 linears of this model, keyed by the name of their [`DType::Exl3`] weight tensor
    /// (the trellis bytes). Empty unless the model is a Hugging Face directory whose
    /// `config.json` declares EXL3. Each entry names the F16 scale vectors it needs, which are
    /// ordinary tensors of the model. [`exl3::dequant_exl3`] dequantizes one whole.
    pub fn exl3_weights(&self) -> &BTreeMap<String, Exl3Weight> {
        &self.exl3
    }

    /// Map and parse ONE GGUF file: its metadata, its own tensor index (offsets still relative to
    /// its own data region), and where that data region starts. The unit [`Self::assemble`] places
    /// into a model, whether the model is one file or a shard set.
    fn map_and_parse(path: &Path) -> Result<ShardParts> {
        let (file, stamp, mmap) = map_file(path)?;

        // All parsing happens in this block so the borrow of `mmap` ends
        // before we move `mmap` into the returned struct.
        let (metadata, tensors, data_region_start) = {
            let buf: &[u8] = &mmap;
            let mut r = Reader::new(buf);

            // ── header ────────────────────────────────────────────────────────
            let magic = r.read_u32()?;
            if magic != GGUF_MAGIC {
                return Err(Error::Loader(format!(
                    "not a GGUF file (magic 0x{magic:08X}, expected 0x{GGUF_MAGIC:08X})"
                )));
            }

            let version = r.read_u32()?;
            if version != 2 && version != 3 {
                return Err(Error::Loader(format!(
                    "unsupported GGUF version {version} (supported: 2, 3)"
                )));
            }

            let tensor_count = r.read_u64()?;
            if tensor_count > i64::MAX as u64 {
                return Err(Error::Loader(format!(
                    "GGUF: negative or oversized tensor_count {tensor_count} (exceeds i64::MAX)"
                )));
            }
            let kv_count = r.read_u64()?;
            if kv_count > i64::MAX as u64 {
                return Err(Error::Loader(format!(
                    "GGUF: negative or oversized kv_count {kv_count} (exceeds i64::MAX)"
                )));
            }

            // ── metadata KV pairs ─────────────────────────────────────────────
            // Cap the up-front reservation so a bogus `kv_count` on a large file cannot force a
            // huge allocation before parsing fails.
            let mut kv: HashMap<String, MetaValue> =
                HashMap::with_capacity(kv_count.min(RESERVE_CAP as u64) as usize);
            for i in 0..kv_count {
                let key = r.read_gguf_str()?;
                if kv.contains_key(&key) {
                    return Err(Error::Loader(format!(
                        "GGUF: duplicate metadata key '{key}' (KV pair {i})"
                    )));
                }
                let vtype = r.read_u32()?;
                if key == "general.alignment" && vtype != 4 {
                    return Err(Error::Loader(format!(
                        "GGUF: key 'general.alignment' must be of type UINT32, got {} \
                         (type {vtype})",
                        gguf_type_name(vtype)
                    )));
                }
                let val = r.read_meta_value(vtype)?;
                kv.insert(key, val);
            }
            let metadata = Metadata { kv };

            // alignment from metadata, defaulting to GGUF_DEFAULT_ALIGNMENT (32).
            // Reject non-positive / non-power-of-two: `general.alignment == 0` would make
            // `pos.div_ceil(alignment)` panic with a div-by-zero, and GGUF requires a
            // power-of-two alignment.
            let alignment = metadata
                .u64("general.alignment")
                .unwrap_or(DEFAULT_ALIGNMENT as u64) as usize;
            if alignment == 0 || !alignment.is_power_of_two() {
                return Err(Error::Loader(format!(
                    "GGUF: invalid general.alignment {alignment} (must be a positive power of two)"
                )));
            }
            // …and bound it from ABOVE too. Even as a `UINT32`, a power of two like `1 << 31`
            // (2 GiB) passes the lower-bound checks while overflowing `div_ceil * alignment` on
            // 32-bit targets or pushing `data_region_start` gigabytes past the header. Real GGUF
            // files use 32; the cap leaves orders of magnitude of headroom over any plausible
            // producer while keeping the rounded offset safely bounded.
            if alignment > MAX_ALIGNMENT {
                return Err(Error::Loader(format!(
                    "GGUF: invalid general.alignment {alignment} (exceeds the {MAX_ALIGNMENT}-byte cap)"
                )));
            }

            // ── tensor info entries ───────────────────────────────────────────
            // Collect raw fields first (name, shape, ggml_type, offset); then
            // convert after parsing so errors are reported before we consume the
            // remaining header bytes.
            let mut raw: Vec<(String, Vec<usize>, u32, u64)> =
                Vec::with_capacity(tensor_count.min(RESERVE_CAP as u64) as usize);
            for _ in 0..tensor_count {
                let name = r.read_gguf_str()?;
                let n_dims = r.read_u32()? as usize;
                if n_dims > MAX_TENSOR_DIMS {
                    return Err(Error::Loader(format!(
                        "GGUF: tensor '{name}' declares {n_dims} dimensions (max {MAX_TENSOR_DIMS})"
                    )));
                }
                let mut shape = Vec::with_capacity(n_dims.min(r.remaining()));
                for dim_idx in 0..n_dims {
                    let d = r.read_u64()?;
                    if d > i64::MAX as u64 {
                        return Err(Error::Loader(format!(
                            "GGUF: tensor '{name}' dim[{dim_idx}] = {d} exceeds i64::MAX"
                        )));
                    }
                    let d = usize::try_from(d).map_err(|_| {
                        Error::Loader(format!(
                            "GGUF: tensor '{name}' dim[{dim_idx}] = {d} overflows usize"
                        ))
                    })?;
                    shape.push(d);
                }
                let ggml_type = r.read_u32()?;
                let offset = r.read_u64()?;
                raw.push((name, shape, ggml_type, offset));
            }

            // ── data region: align cursor position to `alignment` ─────────────
            let data_region_start = r.pos.div_ceil(alignment) * alignment;

            // ── convert raw tensor entries to TensorInfo ─────────────────────
            let mut tensors: Vec<TensorInfo> = Vec::with_capacity(raw.len());
            for (name, shape, ggml_type, offset) in raw {
                let dtype = ggml_type_to_dtype(&name, ggml_type)?;
                // GGUF places every tensor on an `alignment` boundary, and llama.cpp refuses a file
                // that does not. That is all this guarantees: `general.alignment` may be any power
                // of two, 1 and 2 included, so a reader still cannot assume a tensor's bytes are
                // aligned for its element type.
                if !offset.is_multiple_of(alignment as u64) {
                    return Err(Error::Loader(format!(
                        "GGUF: tensor '{name}' offset {offset} is not a multiple of the \
                         {alignment}-byte alignment"
                    )));
                }
                // `checked_mul`: a crafted shape must error, not overflow the product.
                let numel: usize = shape
                    .iter()
                    .try_fold(1usize, |acc, &d| acc.checked_mul(d))
                    .ok_or_else(|| {
                        Error::Loader(format!(
                            "GGUF: tensor '{name}' shape {shape:?} overflows usize"
                        ))
                    })?;
                // A quantised tensor's ROWS must be a whole number of blocks: llama.cpp checks
                // `ne[0] % blck_size == 0` at load, and so do we. A row width that is not a whole
                // number of blocks makes every row after the first start mid-block, even when the
                // total element count divides (2 rows of 192 for a 128-element block), and the
                // dequant route would decode it wrong rather than refuse. The row check implies a
                // whole-block element count, so there is no separate numel check. A file that
                // breaks it (say Q4_K with numel = 100, i.e. 0 whole 256-element blocks) sizes the
                // tensor at FEWER bytes than the data it describes; `resolve`'s file-size bounds
                // check then passes trivially on that short-or-empty range and dequant/upload code
                // proceeds to address elements the slice does not cover. This is the load-time
                // place to catch it: the tensor's name and shape are still in hand, so the error
                // can say WHICH tensor is malformed instead of surfacing later as an unexplained
                // out-of-range panic (or worse, plausible-looking garbage) deep in a backend.
                if dtype == DType::I2S {
                    // i2_s interleaves its 2-bit codes across whole groups (see
                    // `dequant::I2S_GROUP_ELEMS`) and carries a single trailing f32 scale; a tail
                    // group would address codes past the packed bytes.
                    if !numel.is_multiple_of(dequant::I2S_GROUP_ELEMS) {
                        return Err(Error::Loader(format!(
                            "GGUF: tensor '{name}' shape {shape:?} has {numel} elements, not a \
                             multiple of {} (i2_s packs codes in interleaved groups)",
                            dequant::I2S_GROUP_ELEMS
                        )));
                    }
                } else {
                    let (block_elems, _) = block_layout(dtype);
                    // A shapeless tensor is one element, as `check_tensor_layout` reads it.
                    let ne0 = shape.first().copied().unwrap_or(1);
                    if !ne0.is_multiple_of(block_elems) {
                        return Err(Error::Loader(format!(
                            "GGUF: tensor '{name}' ({dtype:?}) shape {shape:?} has rows of {ne0} \
                             elements, not a whole number of blocks ({block_elems} elements per \
                             block)"
                        )));
                    }
                }
                let nbytes = checked_tensor_nbytes(dtype, numel).ok_or_else(|| {
                    Error::Loader(format!(
                        "GGUF: tensor '{name}' shape {shape:?} byte size overflows usize"
                    ))
                })?;
                tensors.push(TensorInfo {
                    name,
                    shape,
                    dtype,
                    offset,
                    nbytes,
                });
            }

            check_tensor_layout(&tensors, alignment, data_region_start, buf.len())?;

            (metadata, tensors, data_region_start)
        }; // ← borrow of `mmap` ends here

        Ok(ShardParts {
            mmap,
            file,
            stamp,
            metadata,
            tensors,
            data_region_start,
            path: path.to_path_buf(),
        })
    }

    /// Zero-copy, ref-counted view of a tensor's raw bytes (keeps the `Mmap` alive via `Arc`). Unlike
    /// [`WeightSource::tensor_bytes`] the result is not borrow-bound to `&self`, so a backend can hold
    /// it as a weight buffer and read straight from the mapping — no `memcpy` into owned RAM.
    pub fn tensor_bytes_arc(&self, name: &str) -> Result<TensorBytes> {
        Ok(match self.resolve(name)? {
            Located::Mapped { shard, off, len } => TensorBytes {
                backing: Backing::Mapped {
                    mmap: Arc::clone(&shard.mmap),
                    file_base: shard.file_base,
                },
                off,
                len,
            },
            Located::Built(bytes) => TensorBytes {
                backing: Backing::Built(Arc::clone(bytes)),
                off: 0,
                len: bytes.len(),
            },
        })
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
    pub fn tensor_file_range(&self, name: &str) -> Result<(u64, usize)> {
        match self.resolve(name)? {
            Located::Mapped { shard, off, len } => Ok((shard.file_base + off as u64, len)),
            Located::Built(_) => Err(Error::Loader(format!(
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
            .ok_or_else(|| Error::Loader(format!("tensor not found: '{name}'")))?;
        // `shards` is ordered by `file_base` and each covers its whole file, so the shard holding
        // an offset is the last one starting at or before it. A single-file model has one shard at
        // base 0, so this is always index 0 and the arithmetic below is the identity it used to be.
        let idx = self
            .shards
            .partition_point(|s| s.file_base <= info.offset)
            .saturating_sub(1);
        let shard = &self.shards[idx];
        let off = usize::try_from(info.offset - shard.file_base)
            .map_err(|_| Error::Loader(format!("tensor '{name}' offset overflows usize")))?;
        let end = off
            .checked_add(info.nbytes)
            .ok_or_else(|| Error::Loader(format!("tensor '{name}' byte range overflows usize")))?;
        if end > shard.mmap.len() {
            return Err(Error::Loader(format!(
                "tensor '{name}' byte range {off}..{end} exceeds the {} bytes of {}",
                shard.mmap.len(),
                shard.path.display()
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
    fn tensor_bytes(&self, name: &str) -> Result<&[u8]> {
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
