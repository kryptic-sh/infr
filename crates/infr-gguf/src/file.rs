//! One model file on its own: the mapping, and the parser of one GGUF file.

use crate::{
    Error, Gguf, Result, ShardParts, dequant,
    layout::{
        block_layout, check_tensor_layout, checked_numel, checked_tensor_nbytes, ggml_type_to_dtype,
    },
    mapping::open_weights,
    reader::{RESERVE_MAX_ENTRIES, Reader, gguf_type_name},
};
use infr_core::{
    blockio::FileStamp,
    loader::{MetaValue, Metadata, TensorInfo},
    tensor::DType,
};
use memmap2::Mmap;
use std::{collections::HashMap, fs::File, path::Path};

// ─── constants ────────────────────────────────────────────────────────────────

pub const GGUF_MAGIC: u32 = 0x46554747; // b"GGUF" little-endian
pub const DEFAULT_ALIGNMENT: usize = 32; // GGUF_DEFAULT_ALIGNMENT

/// Upper bound on `general.alignment`.
///
/// `general.alignment` is a `UINT32`, so values up to `1 << 31` (2 GiB) satisfy the positive
/// power-of-two check while still letting the rounding of `data_region_start` up to it overflow on
/// 32-bit targets, or land gigabytes past the header. 16 MiB leaves ~19 binary orders of magnitude
/// of headroom over the spec default (32) and any page/GPU alignment constraint, while keeping
/// that rounding safely bounded for any in-file cursor position.
pub const MAX_ALIGNMENT: usize = 16 << 20;

/// Maximum number of dimensions a GGUF tensor may declare — ggml's `GGML_MAX_DIMS`.
///
/// `n_dims` is read straight from the file as a `u32`. Without this bound a bogus value just
/// runs the shape loop until `read_u64` hits EOF, so a malformed file reports "unexpected end
/// of file" instead of the actual defect, and a value near `u32::MAX` spends the whole read
/// budget getting there. Naming the real problem at the point it is detectable is the whole
/// win; the reservation is already clamped by `r.remaining()`, so this is about diagnostics.
const MAX_TENSOR_DIMS: usize = 4;

/// Open, stamp and map one model file whole, read-only: the step every file a [`Gguf`] is built
/// from goes through, whatever its format (a GGUF, or a shard of a safetensors directory).
///
/// The file must not be modified while the returned `Mmap` is live. On Windows the open
/// ([`open_weights`]) holds writers off; on Unix the invariant is UNENFORCED — see
/// [`Gguf::open`].
pub fn map_file(path: &Path) -> Result<(File, FileStamp, Mmap)> {
    let file = open_weights(path).map_err(Error::io(path))?;
    // Stamped BEFORE mapping, so any write that lands after it — including one between here
    // and the map — moves the stamp and is caught by whoever checks it later.
    let stamp = FileStamp::of(&file).map_err(Error::io(path))?;
    // SAFETY: `Mmap::map` requires that the file is not modified while it is mapped. On Windows
    // `open_weights` shares no writing, so no handle can write or truncate the file while the
    // mapping lives, and a writable mapping made earlier refuses the open even with its handles
    // closed (on NTFS; other filesystems are not checked). On Unix it is NOT guaranteed: no code
    // can hold another process to it. A write there changes bytes under the `&[u8]`s handed out
    // from the mapping, which is undefined behaviour (in practice, wrong output), and a
    // truncation can also fault the process with `SIGBUS` when it touches a lost page. What
    // limits it: `infr pull` renames a finished download into place, which leaves a mapping on
    // the old file, and `watch::WeightWatch` reports a changed length or modification time where
    // its callers check it. That is best-effort detection, not prevention.
    let mmap = unsafe { Mmap::map(&file) }.map_err(Error::io(path))?;
    // A length that moved between the stamp and the map would leave the stamp describing a
    // file the mapping does not cover, and every later check comparing against the wrong size.
    if mmap.len() as u64 != stamp.len {
        return Err(Error::Changed {
            path: path.to_path_buf(),
            what: format!(
                "changed while it was being mapped: {} bytes when opened, {} mapped",
                stamp.len,
                mmap.len()
            ),
        });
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

/// The counts a GGUF header declares.
struct Header {
    tensor_count: u64,
    kv_count: u64,
}

/// One tensor info entry as the file states it.
struct RawTensor {
    name: String,
    shape: Vec<usize>,
    ggml_type: u32,
    /// Relative to the data region.
    offset: u64,
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl Gguf {
    /// Map and parse ONE GGUF file: its metadata, its own tensor index (offsets still relative to
    /// its own data region), and where that data region starts. The unit [`Self::assemble`] places
    /// into a model, whether the model is one file or a shard set.
    pub(super) fn map_and_parse(path: &Path) -> Result<ShardParts> {
        let (file, stamp, mmap) = map_file(path)?;

        // All parsing happens in this block so the borrow of `mmap` ends
        // before we move `mmap` into the returned struct.
        let (metadata, tensors, data_region_start) = {
            let buf: &[u8] = &mmap;
            let mut r = Reader::new(buf);

            let Header {
                tensor_count,
                kv_count,
            } = read_header(&mut r)?;
            let metadata = read_metadata(&mut r, kv_count)?;
            let alignment = alignment_of(&metadata)?;
            let raw = read_tensor_entries(&mut r, tensor_count)?;

            // ── data region: align cursor position to `alignment` ─────────────
            let data_region_start = r.pos.checked_next_multiple_of(alignment).expect(
                "a position inside a mapping, rounded up by at most MAX_ALIGNMENT, fits usize",
            );

            // ── convert raw tensor entries to TensorInfo ─────────────────────
            let mut tensors: Vec<TensorInfo> = Vec::with_capacity(raw.len());
            for entry in raw {
                tensors.push(tensor_info(entry, alignment)?);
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
}

/// Read the header: the magic and the version, checked, then the tensor and KV pair counts.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
fn read_header(r: &mut Reader<'_>) -> Result<Header> {
    let magic = r.read_u32()?;
    if magic != GGUF_MAGIC {
        return Err(Error::malformed(format!(
            "not a GGUF file (magic 0x{magic:08X}, expected 0x{GGUF_MAGIC:08X})"
        )));
    }

    let version = r.read_u32()?;
    if version != 2 && version != 3 {
        // Big-endian GGUF writes the version in the high bytes (e.g. 0x0200_0000 / 0x0300_0000),
        // matching gguf.cpp's `(version & 0xFFFF) == 0` endianness check.
        if version != 0 && (version & 0xFFFF) == 0 {
            return Err(Error::unsupported(format!(
                "big-endian GGUF file (version 0x{version:08X}, endianness mismatch; \
                 only little-endian is supported)"
            )));
        }
        return Err(Error::unsupported(format!(
            "GGUF version {version} (supported: 2, 3)"
        )));
    }

    let tensor_count = r.read_u64()?;
    if tensor_count > i64::MAX as u64 {
        return Err(Error::malformed(format!(
            "GGUF: negative or oversized tensor_count {tensor_count} (exceeds i64::MAX)"
        )));
    }
    let kv_count = r.read_u64()?;
    if kv_count > i64::MAX as u64 {
        return Err(Error::malformed(format!(
            "GGUF: negative or oversized kv_count {kv_count} (exceeds i64::MAX)"
        )));
    }

    Ok(Header {
        tensor_count,
        kv_count,
    })
}

/// Read the `kv_count` metadata KV pairs.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
fn read_metadata(r: &mut Reader<'_>, kv_count: u64) -> Result<Metadata> {
    // Cap the up-front reservation so a bogus `kv_count` on a large file cannot force a
    // huge allocation before parsing fails.
    let mut kv: HashMap<String, MetaValue> =
        HashMap::with_capacity(kv_count.min(RESERVE_MAX_ENTRIES as u64) as usize);
    for i in 0..kv_count {
        let key = r.read_gguf_str()?;
        if kv.contains_key(&key) {
            return Err(Error::malformed(format!(
                "GGUF: duplicate metadata key '{key}' (KV pair {i})"
            )));
        }
        let vtype = r.read_u32()?;
        if key == "general.alignment" && vtype != 4 {
            return Err(Error::malformed(format!(
                "GGUF: key 'general.alignment' must be of type UINT32, got {} \
                 (type {vtype})",
                gguf_type_name(vtype)
            )));
        }
        let val = r.read_meta_value(vtype)?;
        kv.insert(key, val);
    }
    Ok(Metadata { kv })
}

/// The data region's alignment, checked.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
fn alignment_of(metadata: &Metadata) -> Result<usize> {
    // alignment from metadata, defaulting to GGUF_DEFAULT_ALIGNMENT (32).
    // Reject non-positive / non-power-of-two: `general.alignment == 0` has no multiple to round
    // the data region's start up to, and GGUF requires a power-of-two alignment.
    let declared = metadata
        .u64("general.alignment")
        .unwrap_or(DEFAULT_ALIGNMENT as u64);
    let alignment = usize::try_from(declared)
        .expect("`read_metadata` takes general.alignment only as a UINT32");
    if alignment == 0 || !alignment.is_power_of_two() {
        return Err(Error::malformed(format!(
            "GGUF: invalid general.alignment {alignment} (must be a positive power of two)"
        )));
    }
    // …and bound it from ABOVE too. Even as a `UINT32`, a power of two like `1 << 31`
    // (2 GiB) passes the lower-bound checks while overflowing that rounding on
    // 32-bit targets or pushing `data_region_start` gigabytes past the header. Real GGUF
    // files use 32; the cap leaves orders of magnitude of headroom over any plausible
    // producer while keeping the rounded offset safely bounded.
    if alignment > MAX_ALIGNMENT {
        return Err(Error::malformed(format!(
            "GGUF: invalid general.alignment {alignment} (exceeds the {MAX_ALIGNMENT}-byte cap)"
        )));
    }
    Ok(alignment)
}

/// Read one tensor info entry.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
fn read_tensor_entry(r: &mut Reader<'_>) -> Result<RawTensor> {
    let name = r.read_gguf_str()?;
    let n_dims = r.read_u32()? as usize;
    if n_dims > MAX_TENSOR_DIMS {
        return Err(Error::malformed(format!(
            "GGUF: tensor '{name}' declares {n_dims} dimensions (max {MAX_TENSOR_DIMS})"
        )));
    }
    let mut shape = Vec::with_capacity(n_dims.min(r.remaining()));
    for dim_idx in 0..n_dims {
        let d = r.read_u64()?;
        if d > i64::MAX as u64 {
            return Err(Error::malformed(format!(
                "GGUF: tensor '{name}' dim[{dim_idx}] = {d} exceeds i64::MAX"
            )));
        }
        let d = usize::try_from(d).map_err(|_| {
            Error::malformed(format!(
                "GGUF: tensor '{name}' dim[{dim_idx}] = {d} overflows usize"
            ))
        })?;
        shape.push(d);
    }
    let ggml_type = r.read_u32()?;
    let offset = r.read_u64()?;
    Ok(RawTensor {
        name,
        shape,
        ggml_type,
        offset,
    })
}

/// Read the `tensor_count` tensor info entries.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
fn read_tensor_entries(r: &mut Reader<'_>, tensor_count: u64) -> Result<Vec<RawTensor>> {
    // The entries are returned unconverted: the caller converts them once all are read, so a
    // malformed entry list is refused ahead of any one entry's type or size.
    let mut raw = Vec::with_capacity(tensor_count.min(RESERVE_MAX_ENTRIES as u64) as usize);
    for _ in 0..tensor_count {
        raw.push(read_tensor_entry(r)?);
    }
    Ok(raw)
}

/// Drop the trailing 1s of an entry that declares all [`MAX_TENSOR_DIMS`] dimensions, keeping at
/// least one. llama.cpp's gguf.cpp writes every dimension since 1.2.0, and wrote
/// `ggml_n_dims` of them before; the Python converters (gguf-py) write the array's own rank. ggml
/// reads all of these as the same tensor.
///
/// A shorter list is kept as written: a trailing 1 there can be a real dimension, such as the one
/// expert of a bank, which consumers tell apart by rank. A padded one-expert bank `[n, m, 1, 1]`
/// loads as `[n, m]`, which is how gguf.cpp before 1.2.0 stored it.
fn drop_dim_padding(shape: &mut Vec<usize>) {
    if shape.len() == MAX_TENSOR_DIMS {
        while shape.len() > 1 && shape.last() == Some(&1) {
            shape.pop();
        }
    }
}

/// Size one entry's tensor and check where it is placed.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
fn tensor_info(entry: RawTensor, alignment: usize) -> Result<TensorInfo> {
    let RawTensor {
        name,
        mut shape,
        ggml_type,
        offset,
    } = entry;
    drop_dim_padding(&mut shape);
    let dtype = ggml_type_to_dtype(&name, ggml_type)?;
    // GGUF places every tensor on an `alignment` boundary, and llama.cpp refuses a file
    // that does not. That is all this guarantees: `general.alignment` may be any power
    // of two, 1 and 2 included, so a reader still cannot assume a tensor's bytes are
    // aligned for its element type.
    if !offset.is_multiple_of(alignment as u64) {
        return Err(Error::malformed(format!(
            "GGUF: tensor '{name}' offset {offset} is not a multiple of the \
             {alignment}-byte alignment"
        )));
    }
    let numel = checked_numel(&shape).ok_or_else(|| {
        Error::malformed(format!(
            "GGUF: tensor '{name}' shape {shape:?} overflows usize"
        ))
    })?;
    check_whole_blocks(&name, &shape, dtype, numel)?;
    let nbytes = checked_tensor_nbytes(dtype, numel).ok_or_else(|| {
        Error::malformed(format!(
            "GGUF: tensor '{name}' shape {shape:?} byte size overflows usize"
        ))
    })?;
    Ok(TensorInfo {
        name,
        shape,
        dtype,
        offset,
        nbytes,
    })
}

/// Refuse a tensor whose elements do not fill its format's blocks or groups.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
fn check_whole_blocks(name: &str, shape: &[usize], dtype: DType, numel: usize) -> Result<()> {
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
            return Err(Error::malformed(format!(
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
            return Err(Error::malformed(format!(
                "GGUF: tensor '{name}' ({dtype:?}) shape {shape:?} has rows of {ne0} \
                 elements, not a whole number of blocks ({block_elems} elements per \
                 block)"
            )));
        }
    }
    Ok(())
}
