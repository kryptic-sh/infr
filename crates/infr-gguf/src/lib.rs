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
//!   `~/Projects/llama.cpp/conversion/diffusion_gemma.py` (tensor names / keys)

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

#[cfg_attr(feature = "profile", infr_prof::instrument)]
fn ggml_type_to_dtype(name: &str, t: u32) -> Result<DType> {
    match t {
        0 => Ok(DType::F32),
        1 => Ok(DType::F16),
        2 => Ok(DType::Q4_0), // GGML_TYPE_Q4_0: 32 elems, 18 bytes/block
        3 => Ok(DType::Q4_1), // GGML_TYPE_Q4_1: 32 elems, 20 bytes/block
        // 4,5 removed from ggml
        6 => Ok(DType::Q5_0),    // GGML_TYPE_Q5_0: 32 elems, 22 bytes/block
        7 => Ok(DType::Q5_1),    // GGML_TYPE_Q5_1: 32 elems, 24 bytes/block
        8 => Ok(DType::Q8_0),    // GGML_TYPE_Q8_0: 32 elems, 34 bytes/block
        10 => Ok(DType::Q2K),    // GGML_TYPE_Q2_K: 256 elems, 84 bytes/block
        11 => Ok(DType::Q3K),    // GGML_TYPE_Q3_K: 256 elems, 110 bytes/block
        12 => Ok(DType::Q4K),    // GGML_TYPE_Q4_K: 256 elems, 144 bytes/block
        13 => Ok(DType::Q5K),    // GGML_TYPE_Q5_K: 256 elems, 176 bytes/block
        14 => Ok(DType::Q6K),    // GGML_TYPE_Q6_K: 256 elems, 210 bytes/block
        16 => Ok(DType::Iq2Xxs), // GGML_TYPE_IQ2_XXS: 256 elems, 66 bytes/block
        17 => Ok(DType::Iq2Xs),  // GGML_TYPE_IQ2_XS: 256 elems, 74 bytes/block
        18 => Ok(DType::Iq3Xxs), // GGML_TYPE_IQ3_XXS: 256 elems, 98 bytes/block
        19 => Ok(DType::Iq1S),   // GGML_TYPE_IQ1_S: 256 elems, 50 bytes/block
        20 => Ok(DType::Iq4Nl),  // GGML_TYPE_IQ4_NL: 32 elems, 18 bytes/block
        21 => Ok(DType::Iq3S),   // GGML_TYPE_IQ3_S: 256 elems, 110 bytes/block
        22 => Ok(DType::Iq2S),   // GGML_TYPE_IQ2_S: 256 elems, 82 bytes/block
        23 => Ok(DType::Iq4Xs),  // GGML_TYPE_IQ4_XS: 256 elems, 136 bytes/block
        // GGML_TYPE_I32: a plain 4-byte integer tensor, not a weight. Shipped models carry these as
        // lookup TABLES that a kernel indexes with — DeepSeek V4's `blk.N.ffn_gate_tid2eid.weight`
        // hash-routing table (token id → expert ids) is the first one infr meets.
        26 => Ok(DType::I32),
        29 => Ok(DType::Iq1M),    // GGML_TYPE_IQ1_M: 256 elems, 56 bytes/block
        30 => Ok(DType::Bf16),    // GGML_TYPE_BF16
        34 => Ok(DType::Tq1_0),   // GGML_TYPE_TQ1_0: 256 elems, 54 bytes/block
        35 => Ok(DType::Tq2_0),   // GGML_TYPE_TQ2_0: 256 elems, 66 bytes/block
        39 => Ok(DType::Mxfp4),   // GGML_TYPE_MXFP4: 32 elems, 17 bytes/block
        40 => Ok(DType::Nvfp4),   // GGML_TYPE_NVFP4: 64 elems, 36 bytes/block
        41 => Ok(DType::Q1_0),    // GGML_TYPE_Q1_0: 128 elems, 18 bytes/block (1-bit signs)
        42 => Ok(DType::Q2_0),    // GGML_TYPE_Q2_0: 64 elems, 18 bytes/block (Bonsai ternary)
        142 => Ok(DType::Pq2_0),  // Prism ML GGML_TYPE_PQ2_0: 128 elems, 34 bytes/block
        143 => Ok(DType::Ptq1_0), // Prism ML GGML_TYPE_PTQ1_0: 128 elems, 28 bytes/block
        144 => Ok(DType::Pq1_0),  // Prism ML GGML_TYPE_PQ1_0: 64 elems, 10 bytes/block
        36 => Ok(DType::I2S), // GGML_TYPE_I2_S (microsoft/BitNet): ternary 2bpw + per-tensor f32 scale
        _ => Err(Error::Unsupported(format!(
            "GGUF: tensor '{name}' uses ggml type {t}"
        ))),
    }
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
/// block-quant KV path is gated on `kv_q8_layout_ok`, and a weight row is `n_embd` elements wide.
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
mod tests {
    use super::*;

    /// EXL3 trellis tiles are not a per-row block format: every row-wise entry point refuses the
    /// dtype by name rather than size or decode it wrongly.
    #[test]
    fn exl3_has_no_row_wise_block_path() {
        assert_eq!(block_layout(DType::Exl3), (0, 0));
        assert_eq!(checked_tensor_nbytes(DType::Exl3, 256), None);
        let e = dequant::dequant_block(DType::Exl3, &[0u8; 64])
            .expect_err("EXL3 has no per-row dequant")
            .to_string();
        assert!(
            e.contains("EXL3 trellis tiles have no per-row dequant"),
            "{e}"
        );
        let Err(e) = dequant::dequant_factored(DType::Exl3, &[0u8; 64]) else {
            panic!("EXL3 has no factored form");
        };
        assert!(e.to_string().contains("Exl3"), "{e}");
    }

    #[test]
    #[should_panic(expected = "EXL3, which has no per-row block size")]
    fn nbytes_of_exl3_is_refused_loudly() {
        let _ = nbytes(DType::Exl3, 256);
    }

    use std::io::Write;

    // ── fixture builder ───────────────────────────────────────────────────────

    fn u32_le(v: u32) -> [u8; 4] {
        v.to_le_bytes()
    }
    fn u64_le(v: u64) -> [u8; 8] {
        v.to_le_bytes()
    }

    fn push_u32(buf: &mut Vec<u8>, v: u32) {
        buf.extend_from_slice(&u32_le(v));
    }
    fn push_u64(buf: &mut Vec<u8>, v: u64) {
        buf.extend_from_slice(&u64_le(v));
    }
    fn push_gguf_str(buf: &mut Vec<u8>, s: &str) {
        push_u64(buf, s.len() as u64);
        buf.extend_from_slice(s.as_bytes());
    }

    /// Build a minimal valid GGUF v3 file in memory: 2 metadata KVs
    /// (`test.block_count` = UINT32 30, `general.architecture` = STRING "diffusion-gemma")
    /// and 1 tensor (`tensor0`, F32, shape [4], 16 bytes of zeros).
    fn build_fixture() -> Vec<u8> {
        let mut b: Vec<u8> = Vec::new();

        // header
        push_u32(&mut b, GGUF_MAGIC); // magic
        push_u32(&mut b, 3); // version
        push_u64(&mut b, 1); // tensor_count
        push_u64(&mut b, 2); // kv_count

        // KV 1: "test.block_count" = UINT32 30
        push_gguf_str(&mut b, "test.block_count");
        push_u32(&mut b, 4); // GGUF_TYPE_UINT32
        push_u32(&mut b, 30);

        // KV 2: "general.architecture" = STRING "diffusion-gemma"
        push_gguf_str(&mut b, "general.architecture");
        push_u32(&mut b, 8); // GGUF_TYPE_STRING
        push_gguf_str(&mut b, "diffusion-gemma");

        // tensor info: "tensor0" F32 [4] offset=0
        push_gguf_str(&mut b, "tensor0");
        push_u32(&mut b, 1); // n_dims
        push_u64(&mut b, 4); // dim[0] = 4 elements
        push_u32(&mut b, 0); // ggml_type = F32
        push_u64(&mut b, 0); // offset = 0

        // pad to 32-byte alignment
        while !b.len().is_multiple_of(32) {
            b.push(0);
        }

        // tensor data: 4 × f32 = 16 bytes
        b.extend_from_slice(&[0u8; 16]);

        b
    }

    // ── helper: write fixture to a named temp file ────────────────────────────

    fn write_temp_gguf(bytes: &[u8]) -> tempfile::NamedTempFile {
        let mut f =
            infr_plat::test_support::retry_denied(tempfile::NamedTempFile::new).expect("tempfile");
        f.write_all(bytes).expect("write fixture");
        f.flush().expect("flush");
        f
    }

    // ── offline fixture test ──────────────────────────────────────────────────

    #[test]
    fn fixture_gguf_round_trip() {
        let bytes = build_fixture();
        let tmp = write_temp_gguf(&bytes);
        let gguf = Gguf::open(tmp.path()).expect("open fixture");

        // metadata
        assert_eq!(
            gguf.metadata().u64("test.block_count"),
            Some(30),
            "test.block_count should be 30"
        );
        assert_eq!(
            gguf.metadata().str("general.architecture"),
            Some("diffusion-gemma"),
            "general.architecture should be 'diffusion-gemma'"
        );

        // tensor directory
        let tensors = gguf.tensors();
        assert_eq!(tensors.len(), 1, "should have 1 tensor");
        let t = &tensors[0];
        assert_eq!(t.name, "tensor0");
        assert_eq!(t.dtype, DType::F32);
        assert_eq!(t.shape, vec![4]);
        assert_eq!(t.nbytes, 16);

        // data region
        let data = gguf.tensor_bytes("tensor0").expect("tensor_bytes");
        assert_eq!(data.len(), 16, "tensor bytes should be 16");

        // chat_template absent → None
        assert!(gguf.chat_template().is_none());
    }

    // ── madvise hints are transparent ─────────────────────────────────────────

    /// The best-effort `madvise` hints applied to the weight mmap in `Gguf::open`
    /// (`WillNeed`, and `HugePage` on Linux) must not change what the mapping reads
    /// back. Open the fixture and assert the tensor bytes are byte-for-byte identical
    /// to the raw tensor-data region of the source buffer — i.e. the hint is a no-op
    /// on observable content. This is the only path that exercises the advise() calls.
    ///
    /// Deliberately NOT asserted here: that the mapping keeps reading the ORIGINAL bytes
    /// after the file is rewritten. It does not, and cannot — see the unenforced invariant
    /// on [`Gguf::open`].
    #[test]
    fn madvise_hints_are_transparent() {
        let bytes = build_fixture();
        let tmp = write_temp_gguf(&bytes);
        let gguf = Gguf::open(tmp.path()).expect("open fixture");

        // tensor0 is F32 [4] at data offset 0 → the last 16 bytes of the buffer.
        let expected = &bytes[bytes.len() - 16..];
        let data = gguf.tensor_bytes("tensor0").expect("tensor_bytes");
        assert_eq!(
            data, expected,
            "mmap read must be byte-for-byte with the source"
        );
    }

    /// The mapping starts at file byte 0, which is what lets a mapped view's offset double as a
    /// FILE offset ([`TensorBytes::file_range`]). `Mmap::map` maps the whole file, so this holds by
    /// construction — but it is the assumption every descriptor the disk tier builds rests on, and
    /// a future partial mapping would break it silently, shifting every streamed weight.
    #[test]
    fn mapping_covers_the_whole_file() {
        let bytes = build_fixture();
        let tmp = write_temp_gguf(&bytes);
        let gguf = Gguf::open(tmp.path()).expect("open fixture");
        let view = gguf.tensor_bytes_arc("tensor0").expect("view");
        let (off, len) = view.file_range().expect("a mapped tensor has a file range");
        assert_eq!(
            (off, len),
            gguf.tensor_file_range("tensor0").expect("range"),
            "a view's file range must agree with the by-name range"
        );
        // And it really is a file offset: the same bytes are there when read through the file.
        assert_eq!(&bytes[off as usize..off as usize + len], &view[..]);
    }

    /// A released view leaves the resident set and still reads the file's bytes. The platform
    /// helper's own tests cover a multi-page range; this one covers the path through a `Gguf`.
    #[test]
    fn a_released_view_reads_back_the_same() {
        let bytes = build_fixture();
        let tmp = write_temp_gguf(&bytes);
        let gguf = Gguf::open(tmp.path()).expect("open fixture");
        let view = gguf.tensor_bytes_arc("tensor0").expect("view");
        let expected = &bytes[bytes.len() - 16..];
        assert_eq!(&view[..], expected);
        match view.release_resident() {
            Ok(()) => {
                assert_eq!(view.resident_bytes().expect("residency"), 0);
                assert_eq!(
                    &view[..],
                    expected,
                    "a released view must read back the file"
                );
            }
            Err(e) if e.kind() == std::io::ErrorKind::Unsupported => {
                eprintln!("skip: mapped-page release is not implemented on this platform");
            }
            Err(e) => panic!("release failed: {e}"),
        }
    }

    /// The pager's disk tier reads a tensor by `(offset, len)` taken from
    /// [`Gguf::tensor_file_range`] through the files [`Gguf::shard_handles`] hands out. Both halves must
    /// land on exactly the bytes the MAPPING serves — an off-by-one against `data_region_start`
    /// here is weights shifted by a few bytes, which decodes to plausible garbage rather than
    /// failing.
    #[test]
    fn the_file_range_reads_what_the_mapping_reads() {
        use std::io::{Read, Seek};
        let bytes = build_fixture();
        let tmp = write_temp_gguf(&bytes);
        let gguf = Gguf::open(tmp.path()).expect("open fixture");

        // A single-file model is one shard, at base 0, of its own full length.
        assert_eq!(shard_list(&gguf), vec![(tmp.path(), bytes.len() as u64)]);

        let mapped = gguf.tensor_bytes("tensor0").expect("tensor_bytes").to_vec();
        let (off, len) = gguf
            .tensor_file_range("tensor0")
            .expect("tensor_file_range");
        assert_eq!(len, mapped.len());

        let mut f = std::fs::File::open(gguf.shard_handles()[0].path).expect("re-open by path");
        let mut from_file = vec![0u8; len];
        f.seek(std::io::SeekFrom::Start(off)).expect("seek");
        f.read_exact(&mut from_file).expect("read");
        assert_eq!(
            from_file, mapped,
            "a file read at the reported range must match the mapping"
        );

        // A name the file does not carry is an error, not a range into nothing.
        assert!(gguf.tensor_file_range("nope").is_err());
    }

    // ── malformed / truncated header hardening ────────────────────────────────

    /// A bogus near-`usize::MAX` string length prefix must surface as `Error::Loader`,
    /// never overflow `pos + n` (debug panic / release wrap → slice panic).
    #[test]
    fn oversized_string_length_errors() {
        let mut b: Vec<u8> = Vec::new();
        push_u32(&mut b, GGUF_MAGIC);
        push_u32(&mut b, 3); // version
        push_u64(&mut b, 0); // tensor_count
        push_u64(&mut b, 1); // kv_count
        push_u64(&mut b, u64::MAX); // key string length = absurd
        let tmp = write_temp_gguf(&b);
        let err = Gguf::open(tmp.path()).map(|_| ());
        assert!(
            matches!(err, Err(Error::Loader(_))),
            "oversized string length should be Error::Loader, got {err:?}"
        );
    }

    /// `general.alignment == 0` must be rejected, not cause a div-by-zero panic in
    /// `pos.div_ceil(alignment)`.
    #[test]
    fn zero_alignment_errors() {
        let mut b: Vec<u8> = Vec::new();
        push_u32(&mut b, GGUF_MAGIC);
        push_u32(&mut b, 3); // version
        push_u64(&mut b, 0); // tensor_count
        push_u64(&mut b, 1); // kv_count
        push_gguf_str(&mut b, "general.alignment");
        push_u32(&mut b, 4); // GGUF_TYPE_UINT32
        push_u32(&mut b, 0); // alignment = 0
        let tmp = write_temp_gguf(&b);
        let err = Gguf::open(tmp.path()).map(|_| ());
        assert!(
            matches!(err, Err(Error::Loader(_))),
            "zero alignment should be Error::Loader, got {err:?}"
        );
    }

    /// A non-power-of-two alignment must be rejected.
    #[test]
    fn non_pow2_alignment_errors() {
        let mut b: Vec<u8> = Vec::new();
        push_u32(&mut b, GGUF_MAGIC);
        push_u32(&mut b, 3);
        push_u64(&mut b, 0);
        push_u64(&mut b, 1);
        push_gguf_str(&mut b, "general.alignment");
        push_u32(&mut b, 4);
        push_u32(&mut b, 33); // not a power of two
        let tmp = write_temp_gguf(&b);
        let err = Gguf::open(tmp.path()).map(|_| ());
        assert!(
            matches!(err, Err(Error::Loader(_))),
            "non-pow2 alignment should be Error::Loader, got {err:?}"
        );
    }

    /// A `UINT32` power-of-two alignment above `MAX_ALIGNMENT` (such as `1 << 31`, 2 GiB) passes
    /// the type and lower-bound checks, and must be rejected with an `Error::Loader` naming the
    /// value and the cap.
    #[test]
    fn oversized_alignment_errors() {
        let mut b: Vec<u8> = Vec::new();
        push_u32(&mut b, GGUF_MAGIC);
        push_u32(&mut b, 3);
        push_u64(&mut b, 0);
        push_u64(&mut b, 1);
        push_gguf_str(&mut b, "general.alignment");
        push_u32(&mut b, 4); // GGUF_TYPE_UINT32
        push_u32(&mut b, 1u32 << 31); // power of two, above MAX_ALIGNMENT
        let tmp = write_temp_gguf(&b);
        let err = Gguf::open(tmp.path()).map(|_| ());
        let Err(Error::Loader(msg)) = err else {
            panic!("oversized alignment should be Error::Loader, got {err:?}");
        };
        assert!(msg.contains(&(1u32 << 31).to_string()), "{msg}");
        assert!(msg.contains(&MAX_ALIGNMENT.to_string()), "{msg}");
    }

    /// Duplicate metadata keys are malformed input (llama.cpp refuses them); `open` must refuse
    /// the repeated key instead of silently letting the last entry win.
    #[test]
    fn a_duplicate_metadata_key_is_refused() {
        let mut b: Vec<u8> = Vec::new();
        push_u32(&mut b, GGUF_MAGIC);
        push_u32(&mut b, 3);
        push_u64(&mut b, 0); // tensor_count
        push_u64(&mut b, 2); // kv_count
        push_gguf_str(&mut b, "general.architecture");
        push_u32(&mut b, 8); // STRING
        push_gguf_str(&mut b, "llama");
        push_gguf_str(&mut b, "general.architecture");
        push_u32(&mut b, 8); // STRING
        push_gguf_str(&mut b, "qwen2");
        let msg = open_error(&b);
        assert!(
            msg.contains("duplicate")
                && msg.contains("general.architecture")
                && msg.contains("KV pair 1"),
            "{msg}"
        );
    }

    /// `general.alignment` must have GGUF type `UINT32`: a float previously fell back silently to
    /// `DEFAULT_ALIGNMENT`, and a `UINT64` was accepted after integer-width folding.
    #[test]
    fn a_non_uint32_alignment_is_refused() {
        // FLOAT32 64.0
        let mut b: Vec<u8> = Vec::new();
        push_u32(&mut b, GGUF_MAGIC);
        push_u32(&mut b, 3);
        push_u64(&mut b, 0);
        push_u64(&mut b, 1);
        push_gguf_str(&mut b, "general.alignment");
        push_u32(&mut b, 6); // FLOAT32
        b.extend_from_slice(&64.0f32.to_le_bytes());
        let msg = open_error(&b);
        assert!(
            msg.contains("general.alignment") && msg.contains("UINT32") && msg.contains("FLOAT32"),
            "{msg}"
        );

        // UINT64 32
        let mut b: Vec<u8> = Vec::new();
        push_u32(&mut b, GGUF_MAGIC);
        push_u32(&mut b, 3);
        push_u64(&mut b, 0);
        push_u64(&mut b, 1);
        push_gguf_str(&mut b, "general.alignment");
        push_u32(&mut b, 10); // UINT64
        push_u64(&mut b, 32);
        let msg = open_error(&b);
        assert!(
            msg.contains("general.alignment") && msg.contains("UINT32") && msg.contains("UINT64"),
            "{msg}"
        );
    }

    /// A metadata array declaring more elements than `MAX_META_ARRAY_ELEMENTS` is refused on the
    /// element budget at the array header rather than reading until EOF.
    #[test]
    fn an_array_over_the_element_cap_is_refused() {
        let mut b: Vec<u8> = Vec::new();
        push_u32(&mut b, GGUF_MAGIC);
        push_u32(&mut b, 3);
        push_u64(&mut b, 0);
        push_u64(&mut b, 1);
        push_gguf_str(&mut b, "big");
        push_u32(&mut b, 9); // ARRAY
        push_u32(&mut b, 0); // UINT8
        push_u64(&mut b, MAX_META_ARRAY_ELEMENTS + 1);
        let msg = open_error(&b);
        assert!(
            msg.contains("budget")
                && msg.contains(&MAX_META_ARRAY_ELEMENTS.to_string())
                && !msg.contains("EOF"),
            "{msg}"
        );
    }

    /// A metadata array whose minimum encoded byte length exceeds the bytes left in the file is
    /// refused at the array header before reading any elements.
    #[test]
    fn an_array_longer_than_the_file_is_refused_before_reading() {
        let mut b: Vec<u8> = Vec::new();
        push_u32(&mut b, GGUF_MAGIC);
        push_u32(&mut b, 3);
        push_u64(&mut b, 0);
        push_u64(&mut b, 1);
        push_gguf_str(&mut b, "short");
        push_u32(&mut b, 9); // ARRAY
        push_u32(&mut b, 4); // UINT32 (4 bytes each)
        push_u64(&mut b, 10); // needs >= 40 bytes
        push_u32(&mut b, 1); // only 12 bytes follow
        push_u32(&mut b, 2);
        push_u32(&mut b, 3);
        let msg = open_error(&b);
        assert!(
            msg.contains("requires at least 40 bytes")
                && msg.contains("12 remaining bytes")
                && !msg.contains("EOF"),
            "{msg}"
        );
    }

    /// The metadata array element budget is shared across every array in the file so splitting
    /// elements across multiple arrays cannot bypass the cap.
    #[test]
    fn the_array_budget_spans_the_whole_file() {
        let mut b: Vec<u8> = Vec::new();
        for _ in 0..2 {
            push_u32(&mut b, 0); // elem_type = UINT8
            push_u64(&mut b, 3); // count = 3
            b.extend_from_slice(&[1, 2, 3]);
        }
        let mut r = Reader::new(&b);
        r.remaining_array_elements = 5;
        let first = r
            .read_meta_value(9)
            .expect("first 3-element array fits in 5");
        assert!(matches!(first, MetaValue::Arr(v) if v.len() == 3));
        assert_eq!(r.remaining_array_elements, 2);
        let err = r.read_meta_value(9);
        let Err(Error::Loader(msg)) = err else {
            panic!("second 3-element array should exceed remaining budget of 2, got {err:?}");
        };
        assert!(msg.contains("budget of 2") && !msg.contains("EOF"), "{msg}");
    }

    /// A dimension above `i64::MAX` is negative in ggml's signed `int64_t` shape and must be
    /// refused even when paired with a zero dimension that zeroes the element product.
    #[test]
    fn a_dim_above_i64_max_with_zero_dim_is_refused() {
        let bad_dim = (i64::MAX as u64) + 5;
        let b = build_with_tensors(&[("z", &[0, bad_dim], GGML_F32, 0)], 0);
        let msg = open_error(&b);
        assert!(msg.contains("'z'") && msg.contains("i64::MAX"), "{msg}");
    }

    /// An unsupported ggml tensor type error names the tensor carrying it alongside the type id.
    #[test]
    fn an_unsupported_ggml_type_error_names_the_tensor() {
        let b = build_with_tensors(&[("blk.0.mystery.weight", &[4], 43, 0)], 16);
        let tmp = write_temp_gguf(&b);
        let err = Gguf::open(tmp.path()).map(|_| ());
        let Err(Error::Unsupported(msg)) = err else {
            panic!("unsupported ggml type should be Error::Unsupported, got {err:?}");
        };
        assert!(
            msg.contains("blk.0.mystery.weight") && msg.contains("43"),
            "{msg}"
        );
    }

    /// `n_dims` is an unbounded `u32` on disk but ggml caps a tensor at `GGML_MAX_DIMS` = 4.
    /// Without the check the shape loop just runs until EOF, so the reported error is
    /// "unexpected end of file" rather than the actual defect.
    #[test]
    fn oversized_n_dims_errors() {
        let mut b: Vec<u8> = Vec::new();
        push_u32(&mut b, GGUF_MAGIC);
        push_u32(&mut b, 3);
        push_u64(&mut b, 1); // tensor_count = 1
        push_u64(&mut b, 0); // kv_count = 0
        push_gguf_str(&mut b, "tensor0");
        push_u32(&mut b, 5); // n_dims = 5 > GGML_MAX_DIMS
        for _ in 0..5 {
            push_u64(&mut b, 2);
        }
        push_u32(&mut b, 0); // F32
        push_u64(&mut b, 0); // offset
        let tmp = write_temp_gguf(&b);
        let err = Gguf::open(tmp.path()).map(|_| ());
        let Err(Error::Loader(msg)) = err else {
            panic!("n_dims > 4 should be Error::Loader, got {err:?}");
        };
        assert!(msg.contains("tensor0") && msg.contains('5'), "{msg}");
    }

    /// The boundary of the rule above: `GGML_MAX_DIMS` = 4 dimensions is LEGAL and must still
    /// load. Pins the cap as `> 4`, not `>= 4`.
    #[test]
    fn four_dims_is_accepted() {
        let mut b: Vec<u8> = Vec::new();
        push_u32(&mut b, GGUF_MAGIC);
        push_u32(&mut b, 3);
        push_u64(&mut b, 1); // tensor_count
        push_u64(&mut b, 0); // kv_count
        push_gguf_str(&mut b, "tensor0");
        push_u32(&mut b, 4); // n_dims = GGML_MAX_DIMS
        for d in [4u64, 1, 1, 1] {
            push_u64(&mut b, d);
        }
        push_u32(&mut b, 0); // F32
        push_u64(&mut b, 0); // offset
        while !b.len().is_multiple_of(32) {
            b.push(0);
        }
        b.extend_from_slice(&[0u8; 16]);
        let tmp = write_temp_gguf(&b);
        let gguf = Gguf::open(tmp.path()).expect("4-dim tensor must load");
        assert_eq!(gguf.tensors()[0].shape, vec![4, 1, 1, 1]);
    }

    /// Two tensors sharing a name make `resolve`'s linear `find` silently serve the first and
    /// leave the second unreachable. That is malformed input being accepted, so `open` rejects
    /// it and names the duplicate.
    #[test]
    fn duplicate_tensor_name_errors() {
        let mut b: Vec<u8> = Vec::new();
        push_u32(&mut b, GGUF_MAGIC);
        push_u32(&mut b, 3);
        push_u64(&mut b, 2); // tensor_count = 2
        push_u64(&mut b, 0); // kv_count = 0
        for offset in [0u64, 32] {
            push_gguf_str(&mut b, "tensor0"); // same name twice
            push_u32(&mut b, 1); // n_dims
            push_u64(&mut b, 4); // dim[0]
            push_u32(&mut b, 0); // F32
            push_u64(&mut b, offset);
        }
        while !b.len().is_multiple_of(32) {
            b.push(0);
        }
        b.extend_from_slice(&[0u8; 64]);
        let tmp = write_temp_gguf(&b);
        let err = Gguf::open(tmp.path()).map(|_| ());
        let Err(Error::Loader(msg)) = err else {
            panic!("duplicate tensor name should be Error::Loader, got {err:?}");
        };
        assert!(msg.contains("tensor0"), "{msg}");
        assert!(msg.contains("duplicate"), "{msg}");
    }

    /// GGUF file with no metadata, the given `(name, shape, ggml_type, offset)` tensor index, and a
    /// zero-filled data region of `data_len` bytes after the 32-byte-aligned header.
    fn build_with_tensors(tensors: &[(&str, &[u64], u32, u64)], data_len: usize) -> Vec<u8> {
        build_with_alignment(None, tensors, data_len)
    }

    /// [`build_with_tensors`], with `general.alignment` set to `alignment` when it is `Some`.
    fn build_with_alignment(
        alignment: Option<u32>,
        tensors: &[(&str, &[u64], u32, u64)],
        data_len: usize,
    ) -> Vec<u8> {
        let mut b: Vec<u8> = Vec::new();
        push_u32(&mut b, GGUF_MAGIC);
        push_u32(&mut b, 3);
        push_u64(&mut b, tensors.len() as u64);
        push_u64(&mut b, u64::from(alignment.is_some())); // kv_count
        if let Some(a) = alignment {
            push_gguf_str(&mut b, "general.alignment");
            push_u32(&mut b, 4); // GGUF_TYPE_UINT32
            push_u32(&mut b, a);
        }
        for &(name, shape, ggml_type, offset) in tensors {
            push_gguf_str(&mut b, name);
            push_u32(&mut b, shape.len() as u32);
            for &d in shape {
                push_u64(&mut b, d);
            }
            push_u32(&mut b, ggml_type);
            push_u64(&mut b, offset);
        }
        let align = alignment.map_or(DEFAULT_ALIGNMENT, |a| a as usize);
        while !b.len().is_multiple_of(align) {
            b.push(0);
        }
        b.resize(b.len() + data_len, 0);
        b
    }

    /// Open `bytes` as a GGUF and return the `Error::Loader` message it must fail with.
    fn open_error(bytes: &[u8]) -> String {
        let tmp = write_temp_gguf(bytes);
        match Gguf::open(tmp.path()).map(|_| ()) {
            Err(Error::Loader(msg)) => msg,
            other => panic!("expected Error::Loader, got {other:?}"),
        }
    }

    const GGML_F32: u32 = 0;
    const GGML_I2_S: u32 = 36;
    const GGML_Q4_K: u32 = 12;
    const GGML_Q2_0: u32 = 42;
    const GGML_PQ2_0: u32 = 142;
    /// Q2_0 row width used below: 2048 elements is 576 bytes as group-64 Q2_0 but 544 bytes in
    /// the legacy group-128 layout, and both are already multiples of the 32-byte alignment, so
    /// the two layouts put the next tensor at different offsets.
    const Q2_0_ROW: u64 = 2048;

    /// A well-formed group-64 Q2_0 file — each tensor at the padded end of the one before — opens.
    #[test]
    fn a_contiguous_q2_0_file_opens() {
        let b = build_with_tensors(
            &[
                ("w", &[Q2_0_ROW], GGML_Q2_0, 0),
                ("n", &[4], GGML_F32, 576),
                ("m", &[4], GGML_F32, 608),
            ],
            608 + 16,
        );
        let tmp = write_temp_gguf(&b);
        let gguf = Gguf::open(tmp.path()).expect("contiguous file opens");
        assert_eq!(gguf.tensor_bytes("w").unwrap().len(), 576);
        assert_eq!(gguf.tensor_bytes("m").unwrap().len(), 16);
    }

    /// The same 2048-wide row as Prism ML's PQ2_0 (type id 142) is 544 bytes of group-128 blocks,
    /// so the next tensor sits there and the file opens as [`DType::Pq2_0`].
    #[test]
    fn a_pq2_0_file_opens_with_group_128_blocks() {
        let b = build_with_tensors(
            &[
                ("w", &[Q2_0_ROW], GGML_PQ2_0, 0),
                ("n", &[4], GGML_F32, 544),
            ],
            544 + 16,
        );
        let tmp = write_temp_gguf(&b);
        let gguf = Gguf::open(tmp.path()).expect("a PQ2_0 file opens");
        assert_eq!(gguf.tensor_bytes("w").unwrap().len(), 544);
        let w = gguf.tensors().iter().find(|t| t.name == "w").unwrap();
        assert_eq!(w.dtype, DType::Pq2_0, "ggml type 142 is Prism ML PQ2_0");
    }

    /// Prism ML's older `*-Q2_0.gguf` files store group-128 blocks (the PQ2_0 layout) under type
    /// id 42, which is group-64 Q2_0. The tensor after the first Q2_0 one sits where the legacy
    /// layout ends, so the file is refused with a hint naming the files to use instead.
    #[test]
    fn a_legacy_group_128_q2_0_file_is_refused_with_a_hint() {
        let b = build_with_tensors(
            &[("w", &[Q2_0_ROW], GGML_Q2_0, 0), ("n", &[4], GGML_F32, 544)],
            544 + 32,
        );
        let tmp = write_temp_gguf(&b);
        let err = Gguf::open(tmp.path()).map(|_| ());
        let Err(Error::Loader(msg)) = err else {
            panic!("legacy group-128 Q2_0 file should be Error::Loader, got {err:?}");
        };
        assert!(msg.contains("'n'"), "{msg}");
        assert!(msg.contains("offset 544, expected 576"), "{msg}");
        assert!(msg.contains("group-128"), "{msg}");
        assert!(msg.contains("PQ2_0"), "{msg}");
        assert!(msg.contains("Q2_0_g64"), "{msg}");
        assert!(!msg.contains("not readable"), "{msg}");
    }

    /// A tensor offset that matches neither layout is refused, without the legacy Q2_0 hint.
    #[test]
    fn a_tensor_at_the_wrong_offset_is_refused() {
        for (first, first_shape, first_len) in [
            (GGML_F32, &[4u64][..], 32u64),
            (GGML_Q2_0, &[Q2_0_ROW][..], 576),
        ] {
            let b = build_with_tensors(
                &[
                    ("a", first_shape, first, 0),
                    ("b", &[4], GGML_F32, first_len + 32),
                ],
                first_len as usize + 64,
            );
            let tmp = write_temp_gguf(&b);
            let err = Gguf::open(tmp.path()).map(|_| ());
            let Err(Error::Loader(msg)) = err else {
                panic!("misplaced tensor should be Error::Loader, got {err:?}");
            };
            let want = format!("offset {}, expected {first_len}", first_len + 32);
            assert!(msg.contains("'b'") && msg.contains(&want), "{msg}");
            assert!(!msg.contains("PQ2_0"), "{msg}");
        }
    }

    /// Tensors stored out of header order are refused, as gguf.cpp refuses them: each offset must
    /// be the padded end of the tensor listed before it.
    #[test]
    fn tensors_out_of_header_order_are_refused() {
        let b = build_with_tensors(&[("a", &[4], GGML_F32, 32), ("b", &[4], GGML_F32, 0)], 64);
        let tmp = write_temp_gguf(&b);
        let err = Gguf::open(tmp.path()).map(|_| ());
        let Err(Error::Loader(msg)) = err else {
            panic!("out-of-order tensors should be Error::Loader, got {err:?}");
        };
        assert!(
            msg.contains("'a'") && msg.contains("offset 32, expected 0"),
            "{msg}"
        );
    }

    /// Offsets are padded to the file's own `general.alignment`, not the GGUF default.
    #[test]
    fn tensors_are_padded_to_the_file_s_alignment() {
        let b = build_with_alignment(
            Some(64),
            &[("a", &[4], GGML_F32, 0), ("b", &[4], GGML_F32, 64)],
            64 + 16,
        );
        let tmp = write_temp_gguf(&b);
        Gguf::open(tmp.path()).expect("tensors 64 bytes apart open at 64-byte alignment");

        // 80 bytes pad to 128 at this alignment: 64 is aligned, but inside the padding.
        let b = build_with_alignment(
            Some(64),
            &[("a", &[20], GGML_F32, 0), ("b", &[4], GGML_F32, 64)],
            128 + 16,
        );
        let msg = open_error(&b);
        assert!(
            msg.contains("'b'") && msg.contains("offset 64, expected 128"),
            "{msg}"
        );
    }

    /// An i2_s tensor occupies `numel/4 + 32` bytes in the file, as BitNet's ggml sizes it, even
    /// though its readable bytes end after the 4-byte scale. At an alignment below 32 that is what
    /// places the next tensor.
    #[test]
    fn an_i2_s_tensor_occupies_its_ggml_size() {
        let numel = dequant::I2S_GROUP_ELEMS as u64;
        let stored = numel / 4 + 32;
        let b = build_with_alignment(
            Some(4),
            &[("q", &[numel], GGML_I2_S, 0), ("n", &[4], GGML_F32, stored)],
            stored as usize + 16,
        );
        let tmp = write_temp_gguf(&b);
        let gguf = Gguf::open(tmp.path()).expect("i2_s at its ggml size opens");
        assert_eq!(
            gguf.tensor_bytes("q").unwrap().len(),
            numel as usize / 4 + 4
        );
    }

    /// An empty i2_s tensor occupies no bytes, as in BitNet's ggml, so the next one starts at its
    /// offset.
    #[test]
    fn an_empty_i2_s_tensor_occupies_nothing() {
        let b = build_with_tensors(&[("q", &[0], GGML_I2_S, 0), ("n", &[4], GGML_F32, 0)], 16);
        let tmp = write_temp_gguf(&b);
        let gguf = Gguf::open(tmp.path()).expect("an empty i2_s tensor takes no space");
        // Nothing to read either: no codes and no scale, so the next tensor's bytes are not its.
        let bytes = gguf.tensor_bytes("q").unwrap();
        assert_eq!(bytes.len(), 0);
        assert!(dequant::dequant_block(DType::I2S, bytes)
            .unwrap()
            .is_empty());
    }

    /// A Q2_0 row that is not whole group-128 blocks has no legacy size, so a mismatch after it
    /// never gets the legacy hint, even at the offset a group-128 sizing of its elements would
    /// give.
    #[test]
    fn a_q2_0_row_off_the_legacy_block_gets_no_hint() {
        // 192 elements a row: 3 group-64 blocks, 1.5 group-128 ones. 32 rows are 1728 bytes as
        // group-64 Q2_0, 1632 as group-128 blocks of the whole tensor.
        let b = build_with_tensors(
            &[("w", &[192, 32], GGML_Q2_0, 0), ("n", &[4], GGML_F32, 1728)],
            1728 + 16,
        );
        let tmp = write_temp_gguf(&b);
        Gguf::open(tmp.path()).expect("a group-64 Q2_0 file with 192-wide rows opens");

        let b = build_with_tensors(
            &[("w", &[192, 32], GGML_Q2_0, 0), ("n", &[4], GGML_F32, 1632)],
            1728 + 16,
        );
        let msg = open_error(&b);
        assert!(msg.contains("offset 1632, expected 1728"), "{msg}");
        assert!(!msg.contains("legacy"), "{msg}");
    }

    /// A legacy file whose Q2_0 tensors come last has no offset to give it away: its last tensor
    /// runs past the end of the file instead, which ends exactly where the legacy layout ends.
    #[test]
    fn a_legacy_q2_0_file_ending_in_q2_0_gets_the_hint() {
        let b = build_with_tensors(
            &[("n", &[4], GGML_F32, 0), ("w", &[Q2_0_ROW], GGML_Q2_0, 32)],
            32 + 544,
        );
        let msg = open_error(&b);
        assert!(
            msg.contains("'w'") && msg.contains("end of the file"),
            "{msg}"
        );
        assert!(
            msg.contains("group-128") && msg.contains("Q2_0_g64"),
            "{msg}"
        );

        // Truncated by a different amount: not explained by the legacy layout, so no hint.
        let b = build_with_tensors(
            &[("n", &[4], GGML_F32, 0), ("w", &[Q2_0_ROW], GGML_Q2_0, 32)],
            32 + 512,
        );
        let msg = open_error(&b);
        assert!(
            msg.contains("end of the file") && !msg.contains("legacy"),
            "{msg}"
        );
    }

    /// A tensor whose bytes run past the end of the file is refused at open, not on first read.
    #[test]
    fn a_tensor_past_the_end_of_the_file_is_refused() {
        let b = build_with_tensors(&[("a", &[4], GGML_F32, 0), ("b", &[8], GGML_F32, 32)], 48);
        let tmp = write_temp_gguf(&b);
        let err = Gguf::open(tmp.path()).map(|_| ());
        let Err(Error::Loader(msg)) = err else {
            panic!("truncated file should be Error::Loader, got {err:?}");
        };
        assert!(
            msg.contains("'b'") && msg.contains("end of the file"),
            "{msg}"
        );
    }

    /// A huge `tensor_count` on a tiny file must error gracefully — refused up front by the
    /// `i64::MAX` signed-count check with no multi-GB `with_capacity` reservation or abort.
    #[test]
    fn huge_tensor_count_errors_gracefully() {
        let mut b: Vec<u8> = Vec::new();
        push_u32(&mut b, GGUF_MAGIC);
        push_u32(&mut b, 3); // version
        push_u64(&mut b, u64::MAX); // tensor_count = absurd
        push_u64(&mut b, 0); // kv_count
        let msg = open_error(&b);
        assert!(
            msg.contains("tensor_count") && msg.contains("i64::MAX"),
            "huge tensor_count should fail on i64::MAX guard, got: {msg}"
        );
    }

    /// A huge `kv_count` on a tiny file must error gracefully — refused up front by the
    /// `i64::MAX` signed-count check.
    #[test]
    fn huge_kv_count_errors_gracefully() {
        let mut b: Vec<u8> = Vec::new();
        push_u32(&mut b, GGUF_MAGIC);
        push_u32(&mut b, 3); // version
        push_u64(&mut b, 0); // tensor_count
        push_u64(&mut b, u64::MAX); // kv_count = absurd
        let msg = open_error(&b);
        assert!(
            msg.contains("kv_count") && msg.contains("i64::MAX"),
            "huge kv_count should fail on i64::MAX guard, got: {msg}"
        );
    }

    /// A metadata ARRAY whose element type is itself ARRAY recurses `read_meta_value`. Each
    /// level costs the file only 12 bytes (u32 elem_type + u64 count), so a small crafted
    /// file nests tens of thousands deep and overflows the stack — a SIGSEGV/abort the
    /// caller cannot catch, and reachable from "open this downloaded model". The depth
    /// ceiling must turn that into a plain `Error::Loader`.
    #[test]
    fn deeply_nested_metadata_array_errors() {
        let mut b: Vec<u8> = Vec::new();
        push_u32(&mut b, GGUF_MAGIC);
        push_u32(&mut b, 3); // version
        push_u64(&mut b, 0); // tensor_count
        push_u64(&mut b, 1); // kv_count
        push_gguf_str(&mut b, "bomb");
        push_u32(&mut b, 9); // value type = ARRAY
                             // Each pair opens one more ARRAY level holding exactly one element, which is itself
                             // an ARRAY: 8192 levels in ~96 KB of file.
        for _ in 0..8192 {
            push_u32(&mut b, 9); // elem_type = ARRAY
            push_u64(&mut b, 1); // count = 1
        }
        // Innermost terminator (never reached — the guard fires long before).
        push_u32(&mut b, 0); // elem_type = UINT8
        push_u64(&mut b, 0); // count = 0

        let tmp = write_temp_gguf(&b);
        let err = Gguf::open(tmp.path()).map(|_| ());
        match err {
            Err(Error::Loader(msg)) => assert!(
                msg.contains("nesting"),
                "should fail on the depth guard, not incidentally on EOF: {msg}"
            ),
            other => panic!("deeply nested array should be Error::Loader, got {other:?}"),
        }
    }

    /// The depth guard must not change well-formed files: real GGUF metadata nests arrays
    /// (e.g. an array of arrays of ints), so a 2-level value still parses to the same
    /// `MetaValue::Arr` tree it did before the ceiling existed.
    #[test]
    fn shallow_nested_metadata_array_still_parses() {
        let mut b: Vec<u8> = Vec::new();
        push_u32(&mut b, GGUF_MAGIC);
        push_u32(&mut b, 3); // version
        push_u64(&mut b, 0); // tensor_count
        push_u64(&mut b, 1); // kv_count
        push_gguf_str(&mut b, "nested");
        push_u32(&mut b, 9); // value type = ARRAY
        push_u32(&mut b, 9); // elem_type = ARRAY
        push_u64(&mut b, 2); // 2 inner arrays
        for _ in 0..2 {
            push_u32(&mut b, 4); // elem_type = UINT32
            push_u64(&mut b, 1); // 1 element
            push_u32(&mut b, 7);
        }
        let tmp = write_temp_gguf(&b);
        let gguf = Gguf::open(tmp.path()).expect("2-level nesting must still parse");
        let Some(MetaValue::Arr(outer)) = gguf.metadata().kv.get("nested") else {
            panic!("expected an array value");
        };
        assert_eq!(outer.len(), 2, "outer array should hold 2 inner arrays");
        assert!(
            matches!(&outer[0], MetaValue::Arr(inner) if inner.len() == 1),
            "inner element should be a 1-element array"
        );
    }

    // ── block-alignment hardening ─────────────────────────────────────────────

    #[test]
    fn tensor_byte_count_overflow_errors() {
        let b = build_typed_fixture(0, 1u64 << 62, 0);
        let tmp = write_temp_gguf(&b);
        let err = Gguf::open(tmp.path()).map(|_| ());
        assert!(
            matches!(err, Err(Error::Loader(_))),
            "overflowing F32 byte count should be Error::Loader, got {err:?}"
        );
    }

    /// A GGUF holding exactly one tensor of `ggml_type` with the given 1-D length, and `data_len`
    /// bytes of zeros in the data region. The round-trip fixture uses F32 (`block_elems == 1`), so
    /// it structurally cannot express a misaligned element count — this builder takes the ggml type
    /// so a quantised one can.
    fn build_typed_fixture(ggml_type: u32, dim0: u64, data_len: usize) -> Vec<u8> {
        build_typed_fixture_at(ggml_type, dim0, 0, data_len)
    }

    /// [`build_typed_fixture`] with the tensor at data offset `offset`.
    fn build_typed_fixture_at(ggml_type: u32, dim0: u64, offset: u64, data_len: usize) -> Vec<u8> {
        let mut b: Vec<u8> = Vec::new();
        push_u32(&mut b, GGUF_MAGIC);
        push_u32(&mut b, 3); // version
        push_u64(&mut b, 1); // tensor_count
        push_u64(&mut b, 0); // kv_count
        push_gguf_str(&mut b, "tensor0");
        push_u32(&mut b, 1); // n_dims
        push_u64(&mut b, dim0);
        push_u32(&mut b, ggml_type);
        push_u64(&mut b, offset);
        while !b.len().is_multiple_of(32) {
            b.push(0);
        }
        b.resize(b.len() + data_len, 0);
        b
    }

    /// A quantised tensor whose element count is not a whole number of blocks must be rejected at
    /// LOAD. `(numel / block_elems) * block_bytes` truncates, so Q4_K with numel = 100 sizes to
    /// ZERO bytes; `resolve`'s file-size bounds check then passes vacuously and the backend
    /// dequants from an empty slice. llama.cpp validates `ne[0] % blck_size == 0` at load for
    /// exactly this reason.
    #[test]
    fn misaligned_quant_numel_errors() {
        // ggml type 12 = Q4_K: 256 elements per 144-byte block. 100 is not a whole block.
        let b = build_typed_fixture(12, 100, 144);
        let tmp = write_temp_gguf(&b);
        let err = Gguf::open(tmp.path()).map(|_| ());
        match err {
            Err(Error::Loader(msg)) => {
                assert!(
                    msg.contains("tensor0") && msg.contains("256"),
                    "error should name the tensor and its block size: {msg}"
                );
            }
            other => panic!("misaligned quant numel should be Error::Loader, got {other:?}"),
        }
    }

    /// llama.cpp checks the ROW width (`ne[0]`), not the element count: 2 rows of 192 PQ2_0
    /// elements total 384, three whole 128-element blocks, but each row ends mid-block, so the
    /// second row starts inside one and would decode wrong. Whole-block rows still open.
    #[test]
    fn a_quant_tensor_with_ragged_rows_is_refused() {
        // 384 elements: 3 blocks of 34 bytes.
        let b = build_with_tensors(&[("w", &[192, 2], GGML_PQ2_0, 0)], 102);
        let msg = open_error(&b);
        assert!(
            msg.contains("'w'") && msg.contains("Pq2_0") && msg.contains("[192, 2]"),
            "error should name the tensor, dtype and shape: {msg}"
        );

        let b = build_with_tensors(&[("w", &[256, 2], GGML_PQ2_0, 0)], 136);
        let tmp = write_temp_gguf(&b);
        Gguf::open(tmp.path()).expect("2 rows of whole PQ2_0 blocks open");

        // Q4_K: 2 rows of 128 total one 256-element block, but each row is half one.
        let b = build_with_tensors(&[("q", &[128, 2], GGML_Q4_K, 0)], 144);
        let msg = open_error(&b);
        assert!(
            msg.contains("'q'") && msg.contains("Q4K") && msg.contains("[128, 2]"),
            "error should name the tensor, dtype and shape: {msg}"
        );

        let b = build_with_tensors(&[("q", &[256, 2], GGML_Q4_K, 0)], 288);
        let tmp = write_temp_gguf(&b);
        Gguf::open(tmp.path()).expect("2 rows of whole Q4_K blocks open");
    }

    /// The alignment guard must not reject legitimate quantised tensors: one whole Q4_K block
    /// (256 elements → 144 bytes) still opens and sizes exactly.
    #[test]
    fn block_aligned_quant_numel_still_opens() {
        let b = build_typed_fixture(12, 256, 144);
        let tmp = write_temp_gguf(&b);
        let gguf = Gguf::open(tmp.path()).expect("one whole Q4_K block must open");
        let t = &gguf.tensors()[0];
        assert_eq!(t.dtype, DType::Q4K);
        assert_eq!(t.nbytes, 144, "one Q4_K block is 144 bytes");
        assert_eq!(gguf.tensor_bytes("tensor0").expect("bytes").len(), 144);
    }

    /// i2_s has no `block_layout` block to divide by — it packs 4 2-bit codes per byte plus ONE
    /// trailing per-tensor f32 scale. `numel = 3` would size to 4 bytes: all scale, no codes.
    #[test]
    fn misaligned_i2s_numel_errors() {
        // ggml type 36 = GGML_TYPE_I2_S.
        let b = build_typed_fixture(36, 3, 64);
        let tmp = write_temp_gguf(&b);
        let err = Gguf::open(tmp.path()).map(|_| ());
        match err {
            Err(Error::Loader(msg)) => assert!(
                msg.contains("tensor0") && msg.contains("i2_s"),
                "error should name the tensor and the i2_s packing: {msg}"
            ),
            other => panic!("misaligned i2_s numel should be Error::Loader, got {other:?}"),
        }
    }

    /// B133: the I2S dequant addresses whole interleaved code groups, so `Gguf::open` rejects a
    /// numel that packs into whole bytes but leaves a partial group — the decoder would index past
    /// the packed codes and panic.
    #[test]
    fn partial_group_i2s_numel_errors() {
        let numel = dequant::I2S_GROUP_ELEMS / 2;
        let b = build_typed_fixture(36, numel as u64, 64);
        let tmp = write_temp_gguf(&b);
        let err = Gguf::open(tmp.path()).map(|_| ());
        match err {
            Err(Error::Loader(msg)) => assert!(
                msg.contains("tensor0") && msg.contains("i2_s"),
                "error should name the tensor and the i2_s packing: {msg}"
            ),
            other => panic!("partial-group i2_s numel should be Error::Loader, got {other:?}"),
        }

        // One whole group still opens and dequantises to its full length.
        let numel = dequant::I2S_GROUP_ELEMS;
        let b = build_typed_fixture(36, numel as u64, 64);
        let tmp = write_temp_gguf(&b);
        let gguf = Gguf::open(tmp.path()).expect("one whole i2_s group must open");
        let bytes = gguf.tensor_bytes("tensor0").expect("bytes");
        assert_eq!(
            dequant::dequant_block(DType::I2S, bytes).unwrap().len(),
            numel
        );
    }

    /// B133: a tensor offset off the file's alignment would hand readers a misaligned slice,
    /// and a typed cast of one panics.
    #[test]
    fn misaligned_tensor_offset_errors() {
        // ggml type 0 = F32; offset 2 is not 4-aligned, let alone 32-aligned.
        let b = build_typed_fixture_at(0, 4, 2, 64);
        let tmp = write_temp_gguf(&b);
        let err = Gguf::open(tmp.path()).map(|_| ());
        match err {
            Err(Error::Loader(msg)) => assert!(
                msg.contains("tensor0") && msg.contains("offset 2"),
                "error should name the tensor and its offset: {msg}"
            ),
            other => panic!("misaligned tensor offset should be Error::Loader, got {other:?}"),
        }
    }

    /// `GGML_TYPE_I32` is a real on-disk tensor type, not a weight format: shipped models use it
    /// for integer LOOKUP TABLES a kernel indexes with. DeepSeek V4's `blk.N.ffn_gate_tid2eid`
    /// hash-routing table is one, so a file carrying it must open and hand its values back as
    /// 4-byte little-endian integers rather than being refused as an unsupported ggml type.
    #[test]
    fn i32_tensor_opens_and_reads_back() {
        // 6 i32s — the real table's row width (`expert_used_count` expert ids per token).
        const IDS: [i32; 6] = [0, 1, -1, 255, i32::MIN, i32::MAX];
        let mut b = build_typed_fixture(26, IDS.len() as u64, size_of_val(&IDS));
        let data = b.len() - size_of_val(&IDS);
        for (i, id) in IDS.iter().enumerate() {
            b[data + i * 4..data + i * 4 + 4].copy_from_slice(&id.to_le_bytes());
        }

        let tmp = write_temp_gguf(&b);
        let gguf = Gguf::open(tmp.path()).expect("an I32 tensor must open");
        let t = &gguf.tensors()[0];
        assert_eq!(t.dtype, DType::I32, "ggml type 26 is GGML_TYPE_I32");
        assert_eq!(t.shape, vec![IDS.len()]);
        assert_eq!(t.nbytes, size_of_val(&IDS), "I32 is 4 bytes per element");

        let bytes = gguf.tensor_bytes("tensor0").expect("bytes");
        let got: Vec<i32> = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| i32::from_le_bytes(c))
            .collect();
        assert_eq!(got, IDS, "the sized range must cover the table's own bytes");
    }

    /// The F32 round-trip fixture (`block_elems == 1`) must be unaffected — every element count is
    /// trivially a whole number of blocks for an unquantised dtype.
    #[test]
    fn unquantised_numel_is_never_rejected() {
        let tmp = write_temp_gguf(&build_fixture());
        Gguf::open(tmp.path()).expect("F32 tensors have no block-alignment constraint");
    }

    // ── multi-shard (`gguf-split`) fixtures ───────────────────────────────────

    /// Build ONE shard of a synthetic `gguf-split` set.
    ///
    /// Mirrors what llama.cpp's `gguf-split` writes: the three `split.*` keys on every shard (with
    /// `split.no`/`split.count` as UINT16 and `split.tensors.count` as INT32, the types it uses),
    /// the model's own metadata on the first shard only, and a tensor directory whose offsets are
    /// relative to THIS shard's data region. Every tensor is 1-D F32 so the fixture can carry
    /// distinguishable values; each is padded to the 32-byte alignment the next offset assumes.
    ///
    /// `split_no` and `split_count` are written verbatim rather than derived, because the
    /// validation tests exist to make a shard LIE about its own position.
    fn build_split_shard(
        split_no: u64,
        split_count: u64,
        tensors_total: u64,
        tensors: &[(&str, &[f32])],
    ) -> Vec<u8> {
        let first = split_no == 0;
        let mut b: Vec<u8> = Vec::new();
        push_u32(&mut b, GGUF_MAGIC);
        push_u32(&mut b, 3); // version
        push_u64(&mut b, tensors.len() as u64);
        push_u64(&mut b, if first { 4 } else { 3 }); // kv_count

        if first {
            // Only shard 1 carries the model's own metadata — the rest hold `split.*` and nothing
            // else, which is why a later shard can never be loaded on its own.
            push_gguf_str(&mut b, "general.architecture");
            push_u32(&mut b, 8); // STRING
            push_gguf_str(&mut b, "shardtest");
        }
        push_gguf_str(&mut b, KEY_SPLIT_NO);
        push_u32(&mut b, 2); // UINT16
        b.extend_from_slice(&(split_no as u16).to_le_bytes());
        push_gguf_str(&mut b, KEY_SPLIT_COUNT);
        push_u32(&mut b, 2); // UINT16
        b.extend_from_slice(&(split_count as u16).to_le_bytes());
        push_gguf_str(&mut b, KEY_SPLIT_TENSORS_COUNT);
        push_u32(&mut b, 5); // INT32
        push_u32(&mut b, tensors_total as u32);

        let mut off = 0u64;
        for (name, vals) in tensors {
            push_gguf_str(&mut b, name);
            push_u32(&mut b, 1); // n_dims
            push_u64(&mut b, vals.len() as u64);
            push_u32(&mut b, 0); // F32
            push_u64(&mut b, off);
            off += (vals.len() * 4).next_multiple_of(32) as u64;
        }

        while !b.len().is_multiple_of(32) {
            b.push(0);
        }
        for (_, vals) in tensors {
            let start = b.len();
            for v in *vals {
                b.extend_from_slice(&v.to_le_bytes());
            }
            while !(b.len() - start).is_multiple_of(32) {
                b.push(0);
            }
        }
        b
    }

    /// Write `shards` into a fresh temp dir under `gguf-split`'s `-NNNNN-of-MMMMM.gguf` naming.
    /// Returns the dir (which must outlive the paths) and the shard paths in order.
    fn write_shard_set(shards: &[Vec<u8>]) -> (tempfile::TempDir, Vec<std::path::PathBuf>) {
        let dir = infr_plat::test_support::retry_denied(tempfile::tempdir).expect("tempdir");
        let total = shards.len();
        let paths = shards
            .iter()
            .enumerate()
            .map(|(i, bytes)| {
                let p = dir
                    .path()
                    .join(format!("m-Q4_K_M-{:05}-of-{total:05}.gguf", i + 1));
                std::fs::write(&p, bytes).expect("write shard");
                p
            })
            .collect();
        (dir, paths)
    }

    /// The ordinary two-shard set: `a`/`b` in shard 1, `c` in shard 2, all with distinct values.
    fn two_shard_fixture() -> (tempfile::TempDir, Vec<std::path::PathBuf>) {
        write_shard_set(&[
            build_split_shard(0, 2, 3, &[("a", &[1.0, 2.0, 3.0, 4.0]), ("b", &[5.0, 6.0])]),
            build_split_shard(1, 2, 3, &[("c", &[7.0, 8.0, 9.0])]),
        ])
    }

    fn f32s(bytes: &[u8]) -> Vec<f32> {
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect()
    }

    /// Each shard's path and the length its offsets were computed against, in shard order.
    fn shard_list(g: &Gguf) -> Vec<(&Path, u64)> {
        g.shard_handles()
            .into_iter()
            .map(|h| (h.path, h.stamp.len))
            .collect()
    }

    fn open_err(path: &Path) -> String {
        match Gguf::open(path).map(|_| ()) {
            Err(Error::Loader(msg)) => msg,
            other => panic!("expected an Error::Loader, got {other:?}"),
        }
    }

    /// Opening shard 1 of a split model yields the WHOLE model: shard 1's metadata, every shard's
    /// tensors, and — the part a presence-only check would miss — a shard-2 tensor reading back its
    /// OWN bytes rather than whatever sits at that offset in shard 1.
    #[test]
    fn a_shard_set_reads_each_tensor_from_its_own_file() {
        let (_dir, paths) = two_shard_fixture();
        let gguf = Gguf::open(&paths[0]).expect("open shard 1");

        assert_eq!(
            gguf.metadata().str("general.architecture"),
            Some("shardtest")
        );
        let names: Vec<&str> = gguf.tensors().iter().map(|t| t.name.as_str()).collect();
        assert_eq!(names, vec!["a", "b", "c"]);

        assert_eq!(
            f32s(gguf.tensor_bytes("a").expect("a")),
            vec![1.0, 2.0, 3.0, 4.0]
        );
        assert_eq!(f32s(gguf.tensor_bytes("b").expect("b")), vec![5.0, 6.0]);
        // `c` lives in shard 2, and shard 1 is long enough that `c`'s offset is inside it too — so
        // a `c` resolved against the wrong mapping comes back readable and the length check passes.
        // Asserting the VALUES is what tells the two files apart.
        assert_eq!(
            f32s(gguf.tensor_bytes("c").expect("c")),
            vec![7.0, 8.0, 9.0]
        );

        // Both shards are mapped, laid end to end at their own file lengths.
        let shard1_len = std::fs::metadata(&paths[0]).unwrap().len();
        assert_eq!(
            shard_list(&gguf),
            vec![
                (paths[0].as_path(), shard1_len),
                (
                    paths[1].as_path(),
                    std::fs::metadata(&paths[1]).unwrap().len()
                ),
            ]
        );
        // `c`'s reported file range is in the CONCATENATED space, i.e. past all of shard 1.
        let (off, len) = gguf.tensor_file_range("c").expect("range");
        assert_eq!(len, 12);
        assert!(
            off >= shard1_len,
            "a shard-2 tensor must be addressed past shard 1 ({off} < {shard1_len})"
        );
    }

    /// The pager's disk tier reads those same concatenated offsets through
    /// `FileBlockIo::from_handles`. This is the seam where a disagreement about the address space
    /// would surface as silently wrong weights, so it is checked end to end: the bytes the block
    /// reader returns for a shard-2 tensor must be the bytes the mapping serves.
    #[test]
    fn the_block_reader_and_the_mapping_agree_across_shards() {
        use infr_core::blockio::{BlockDesc, BlockExtent, BlockIo, FileBlockIo};
        let (_dir, paths) = two_shard_fixture();
        let gguf = Gguf::open(&paths[0]).expect("open shard 1");
        let io = FileBlockIo::from_handles(&gguf.shard_handles()).expect("open shard set");

        for name in ["a", "b", "c"] {
            let mapped = gguf.tensor_bytes(name).expect("mapped").to_vec();
            let (offset, len) = gguf.tensor_file_range(name).expect("range");
            let mut got = vec![0u8; len];
            io.read_block(
                &BlockDesc {
                    id: 0,
                    extents: vec![BlockExtent { offset, len }],
                },
                &mut got,
            )
            .expect("read block");
            assert_eq!(
                got, mapped,
                "block read for '{name}' must match the mapping"
            );
        }
    }

    /// The block reader and the watch are built from the descriptors the model was MAPPED from,
    /// not from its paths. A same-size shard renamed into place after the load leaves the path
    /// naming other bytes — at the offsets the model was loaded against — so a reader that
    /// re-opened it would serve them as weights, and a watch that re-opened it would vouch for
    /// them. Both must keep to the mapped file, which still holds exactly what the mapping serves.
    #[test]
    fn the_reader_and_the_watch_follow_the_mapping_through_a_rename() {
        use infr_core::blockio::{BlockDesc, BlockExtent, BlockIo, FileBlockIo, HANDLES_PER_FILE};
        let (dir, paths) = two_shard_fixture();
        let gguf = Gguf::open(&paths[0]).expect("open shard 1");
        let original = std::fs::read(&paths[1]).expect("read shard 2");

        // Same tensor name, shape and dtype, so the replacement is the same length; other values.
        let other = build_split_shard(1, 2, 3, &[("c", &[70.0, 80.0, 90.0])]);
        assert_eq!(other.len() as u64, shard_list(&gguf)[1].1);
        let next = dir.path().join("next.gguf");
        std::fs::write(&next, &other).expect("write");
        // Windows may refuse to replace a mapped file. That refusal is the property in its own
        // right (the OS protecting what the model reads), so it is asserted rather than failed on,
        // and the reads below must return the loaded bytes either way.
        match std::fs::rename(&next, &paths[1]) {
            Ok(()) => assert_eq!(
                std::fs::read(&paths[1]).expect("read the path"),
                other,
                "the path must name the replacement, or this test proves nothing"
            ),
            Err(e) if cfg!(windows) && is_windows_refusal(&e) => assert_eq!(
                std::fs::read(&paths[1]).expect("read the path"),
                original,
                "a refused rename must leave the original in place"
            ),
            Err(e) => panic!("rename into place: {e}"),
        }

        let io =
            FileBlockIo::from_handles(&gguf.shard_handles()).expect("the mapped set is intact");
        let watch = crate::watch::WeightWatch::for_model(&gguf).expect("watch the mapped set");
        let (offset, len) = gguf.tensor_file_range("c").expect("range");
        let desc = BlockDesc {
            id: 0,
            extents: vec![BlockExtent { offset, len }],
        };
        // Once per handle: the reader hands its handles out in turn, so a wrong one past the
        // first would otherwise never be read.
        for i in 0..HANDLES_PER_FILE {
            let mut got = vec![0u8; len];
            io.read_block(&desc, &mut got)
                .unwrap_or_else(|e| panic!("read {i}: {e}"));
            assert_eq!(
                f32s(&got),
                vec![7.0, 8.0, 9.0],
                "read {i} came from the path, not the mapping"
            );
        }
        watch
            .check()
            .expect("the mapped file is untouched, so the watch must stay clean");
    }

    /// The errors Windows answers a rename over an open or mapped file with: access denied (which
    /// std reports as `PermissionDenied`), a sharing violation, or a user-mapped section.
    fn is_windows_refusal(e: &std::io::Error) -> bool {
        const ERROR_SHARING_VIOLATION: i32 = 32;
        const ERROR_USER_MAPPED_FILE: i32 = 1224;
        e.kind() == std::io::ErrorKind::PermissionDenied
            || matches!(
                e.raw_os_error(),
                Some(ERROR_SHARING_VIOLATION | ERROR_USER_MAPPED_FILE)
            )
    }

    /// A later shard carries no model metadata at all, so opening one alone could only ever fail.
    /// Its filename names the whole set, so the loader re-roots at shard 1 and yields the same
    /// model — `infr run <any shard>` works.
    #[test]
    fn opening_a_later_shard_loads_the_whole_model() {
        let (_dir, paths) = two_shard_fixture();
        let from_first = Gguf::open(&paths[0]).expect("open shard 1");
        let from_second = Gguf::open(&paths[1]).expect("open shard 2");

        assert_eq!(
            from_second.metadata().str("general.architecture"),
            Some("shardtest"),
            "the metadata must come from shard 1 even when shard 2 was named"
        );
        assert_eq!(from_second.tensors().len(), 3);
        for name in ["a", "b", "c"] {
            assert_eq!(
                from_second.tensor_bytes(name).expect("bytes"),
                from_first.tensor_bytes(name).expect("bytes"),
                "'{name}' must read identically whichever shard was opened"
            );
        }
        assert_eq!(shard_list(&from_second), shard_list(&from_first));
    }

    /// A watch built from the model compares against the stamp the MAPPING took, so a shard
    /// rewritten in place between the load and the watch is reported on the first check. A watch
    /// that stamped the file afresh would record the rewritten file as the baseline and vouch for
    /// a mapping that is already serving other bytes.
    #[test]
    fn the_watch_compares_against_the_mapping_s_stamp() {
        let (_dir, paths) = two_shard_fixture();
        let gguf = Gguf::open(&paths[0]).expect("open shard 1");

        let other = build_split_shard(1, 2, 3, &[("c", &[70.0, 80.0, 90.0])]);
        let f = std::fs::OpenOptions::new()
            .write(true)
            .open(&paths[1])
            .unwrap();
        (&f).write_all(&other).unwrap();
        let later = std::time::SystemTime::now() + std::time::Duration::from_secs(60);
        f.set_times(std::fs::FileTimes::new().set_modified(later))
            .unwrap();
        drop(f);

        let watch = crate::watch::WeightWatch::for_model(&gguf).expect("watch the set");
        let err = watch
            .check()
            .expect_err("a shard rewritten since the load must be reported");
        assert!(
            err.to_string()
                .contains("modification time moved, size unchanged"),
            "{err}"
        );
    }

    /// The weight watch covers every shard of a split model, not only the one the user named: a
    /// truncated shard 2 is reported even when the watch was opened by shard 1's path.
    #[test]
    fn the_weight_watch_covers_every_shard() {
        let (_dir, paths) = two_shard_fixture();
        let watch = crate::watch::WeightWatch::open_model(&paths[0]).expect("watch the set");
        watch.check().expect("an untouched set is clean");

        let len = std::fs::metadata(&paths[1]).unwrap().len();
        std::fs::OpenOptions::new()
            .write(true)
            .open(&paths[1])
            .unwrap()
            .set_len(len / 2)
            .unwrap();

        let err = watch
            .check()
            .expect_err("a truncated shard 2 must be reported");
        let msg = err.to_string();
        assert!(
            msg.contains("00002-of-00002"),
            "the error must name shard 2: {msg}"
        );
        assert!(msg.contains(&format!("{len} -> {}", len / 2)), "{msg}");
    }

    /// A shard named by `split.count` that is not on disk must fail naming the file, not silently
    /// load a model missing a third of its weights.
    #[test]
    fn a_missing_shard_errors_by_name() {
        let (_dir, paths) = two_shard_fixture();
        std::fs::remove_file(&paths[1]).expect("remove shard 2");
        let msg = open_err(&paths[0]);
        assert!(
            msg.contains("m-Q4_K_M-00002-of-00002.gguf") && msg.contains("shard 2 of 2"),
            "{msg}"
        );
    }

    /// A shard whose `split.no` disagrees with the position its filename claims means the files
    /// are not the set they say they are — every tensor in it would be read from the wrong file.
    #[test]
    fn a_shard_no_disagreeing_with_its_filename_errors() {
        // Shard 2's file says `split.no = 2` (i.e. the third shard) while being named `-00002-`.
        let (_dir, paths) = write_shard_set(&[
            build_split_shard(0, 2, 3, &[("a", &[1.0]), ("b", &[2.0])]),
            build_split_shard(2, 2, 3, &[("c", &[3.0])]),
        ]);
        let msg = open_err(&paths[0]);
        assert!(
            msg.contains("m-Q4_K_M-00002-of-00002.gguf")
                && msg.contains(KEY_SPLIT_NO)
                && msg.contains("shard 2 of 2"),
            "{msg}"
        );
    }

    /// Two shards disagreeing about how many shards the model has are not one model.
    #[test]
    fn a_split_count_mismatch_between_shards_errors() {
        let (_dir, paths) = write_shard_set(&[
            build_split_shard(0, 2, 3, &[("a", &[1.0]), ("b", &[2.0])]),
            build_split_shard(1, 5, 3, &[("c", &[3.0])]),
        ]);
        let msg = open_err(&paths[0]);
        assert!(
            msg.contains("m-Q4_K_M-00002-of-00002.gguf")
                && msg.contains(KEY_SPLIT_COUNT)
                && msg.contains('5'),
            "{msg}"
        );
    }

    /// The filename's `-of-MMMMM` is what BOUNDS the set — it is the reason a hostile
    /// `split.count` cannot make the loader enumerate millions of files — so it must agree with
    /// the metadata rather than be quietly overridden by it.
    #[test]
    fn a_filename_total_disagreeing_with_split_count_errors() {
        let (_dir, paths) = write_shard_set(&[
            build_split_shard(0, 7, 3, &[("a", &[1.0]), ("b", &[2.0])]),
            build_split_shard(1, 7, 3, &[("c", &[3.0])]),
        ]);
        let msg = open_err(&paths[0]);
        assert!(
            msg.contains("m-Q4_K_M-00001-of-00002.gguf") && msg.contains('7'),
            "{msg}"
        );
    }

    /// `split.count` on a file that is not named as a shard leaves the rest of the set unnameable.
    #[test]
    fn a_split_file_without_a_shard_name_errors() {
        let dir = infr_plat::test_support::retry_denied(tempfile::tempdir).expect("tempdir");
        let p = dir.path().join("renamed.gguf");
        std::fs::write(&p, build_split_shard(0, 2, 3, &[("a", &[1.0])])).expect("write");
        let msg = open_err(&p);
        assert!(
            msg.contains("renamed.gguf") && msg.contains("gguf-split"),
            "{msg}"
        );
    }

    /// The assembled index must be exactly as long as the model says it is: a shard set that
    /// parses cleanly but is short a tensor is the failure this whole path exists to prevent.
    #[test]
    fn a_tensor_total_disagreeing_with_split_tensors_count_errors() {
        let (_dir, paths) = write_shard_set(&[
            build_split_shard(0, 2, 4, &[("a", &[1.0]), ("b", &[2.0])]),
            build_split_shard(1, 2, 4, &[("c", &[3.0])]),
        ]);
        let msg = open_err(&paths[0]);
        assert!(
            msg.contains(KEY_SPLIT_TENSORS_COUNT) && msg.contains('4') && msg.contains('3'),
            "{msg}"
        );
    }

    /// Without `split.tensors.count` there is nothing to check the assembled index against, and
    /// `gguf-split` always writes it — so its absence is the file not being what it claims.
    #[test]
    fn a_split_model_without_a_tensor_total_errors() {
        // Hand-built: the first shard's KV block minus `split.tensors.count`.
        let mut b: Vec<u8> = Vec::new();
        push_u32(&mut b, GGUF_MAGIC);
        push_u32(&mut b, 3);
        push_u64(&mut b, 0); // tensor_count
        push_u64(&mut b, 2); // kv_count
        push_gguf_str(&mut b, KEY_SPLIT_NO);
        push_u32(&mut b, 2);
        b.extend_from_slice(&0u16.to_le_bytes());
        push_gguf_str(&mut b, KEY_SPLIT_COUNT);
        push_u32(&mut b, 2);
        b.extend_from_slice(&2u16.to_le_bytes());
        let (_dir, paths) = write_shard_set(&[b, build_split_shard(1, 2, 0, &[])]);
        let msg = open_err(&paths[0]);
        assert!(msg.contains(KEY_SPLIT_TENSORS_COUNT), "{msg}");
    }

    /// The duplicate-name check must span the SET, not each shard: one name arriving from two
    /// shards is the same ambiguity, and `resolve`'s linear `find` would silently serve the first.
    #[test]
    fn a_tensor_name_repeated_across_shards_errors() {
        let (_dir, paths) = write_shard_set(&[
            build_split_shard(0, 2, 3, &[("a", &[1.0]), ("b", &[2.0])]),
            build_split_shard(1, 2, 3, &[("a", &[3.0])]),
        ]);
        let msg = open_err(&paths[0]);
        assert!(msg.contains("duplicate tensor name 'a'"), "{msg}");
    }

    /// A shard numbered outside the set its own name describes — `-00000-` (there is no shard
    /// zero; the index is 1-based) or one past the total — is not a member of it.
    #[test]
    fn a_shard_index_outside_its_own_set_errors() {
        let dir = infr_plat::test_support::retry_denied(tempfile::tempdir).expect("tempdir");
        for (name, shown) in [
            ("m-00000-of-00002.gguf", "numbered 0 of 2"),
            ("m-00003-of-00002.gguf", "numbered 3 of 2"),
        ] {
            let p = dir.path().join(name);
            std::fs::write(&p, build_split_shard(0, 2, 1, &[("a", &[1.0])])).expect("write");
            let msg = open_err(&p);
            assert!(msg.contains(name) && msg.contains(shown), "{name}: {msg}");
        }
    }

    /// A file with a shard-shaped NAME but no `split.*` metadata is an ordinary single-file model
    /// — the loader follows metadata, never the filename, so nothing goes looking for siblings.
    #[test]
    fn a_shard_shaped_name_without_split_metadata_is_one_file() {
        let dir = infr_plat::test_support::retry_denied(tempfile::tempdir).expect("tempdir");
        let p = dir.path().join("m-00001-of-00003.gguf");
        std::fs::write(&p, build_fixture()).expect("write");
        let gguf = Gguf::open(&p).expect("a plain GGUF must load whatever it is named");
        assert_eq!(gguf.tensors().len(), 1);
        assert_eq!(gguf.shard_handles().len(), 1);
    }

    /// A crafted GGUF string whose u64 length prefix exceeds `usize` or the buffer size must
    /// return a clean loader error rather than truncating via `as usize` or panicking.
    #[test]
    fn a_gguf_string_with_oversized_length_errors_cleanly() {
        for raw_len in [u64::MAX, (1u64 << 32) + 4] {
            let mut b: Vec<u8> = Vec::new();
            push_u32(&mut b, GGUF_MAGIC);
            push_u32(&mut b, 3);
            push_u64(&mut b, 0); // tensor_count
            push_u64(&mut b, 1); // kv_count
            push_u64(&mut b, raw_len);
            b.extend_from_slice(b"abcd");

            let dir = infr_plat::test_support::retry_denied(tempfile::tempdir).expect("tempdir");
            let path = dir.path().join("bad_str_len.gguf");
            std::fs::write(&path, &b).expect("write");
            let msg = open_err(&path);
            assert!(
                msg.contains("overflows usize") || msg.contains("unexpected EOF"),
                "raw_len={raw_len:#x}: {msg}"
            );
        }
    }

    // ── gated real-model test (skipped offline) ───────────────────────────────

    #[test]
    fn real_model_if_path_set() {
        let path = match std::env::var("INFR_TEST_GGUF") {
            Ok(p) => std::path::PathBuf::from(p),
            Err(_) => return, // skip when env var is not set
        };
        let gguf = Gguf::open(&path).expect("open real GGUF");
        assert!(
            !gguf.tensors().is_empty(),
            "real model should have at least one tensor"
        );
        assert!(
            !gguf.metadata().kv.is_empty(),
            "real model should have non-empty metadata"
        );
    }
}
