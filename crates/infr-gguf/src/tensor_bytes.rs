//! The owning view of one tensor's bytes, and the lookup that makes it.

use crate::{Gguf, Located, Result};
use memmap2::Mmap;
use std::sync::Arc;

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
    /// A shard's mapping, and that shard's [`ShardFile::file_base`](crate::ShardFile::file_base),
    /// so [`TensorBytes::file_range`] can report the range in the concatenated address space rather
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
        // The range was checked against this backing when the view was made.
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
            // shard mapping `map_file` made with `Mmap::map` from a file opened read-only: a file
            // mapping with no private modification, which is what `release_mapped` asks for.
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

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl Gguf {
    /// Zero-copy, ref-counted view of a tensor's raw bytes (keeps the `Mmap` alive via `Arc`). Unlike
    /// [`WeightSource::tensor_bytes`](infr_core::WeightSource::tensor_bytes) the result is not
    /// borrow-bound to `&self`, so a backend can hold it as a weight buffer and read straight from
    /// the mapping — no `memcpy` into owned RAM.
    ///
    /// # Errors
    /// [`Error::NoTensor`](crate::Error::NoTensor) for a name the model has no tensor under,
    /// [`Error::Malformed`](crate::Error::Malformed) for a range outside its file.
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
}
