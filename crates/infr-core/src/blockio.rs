//! Reading one pageable block's bytes off the model file — the bottom tier of the weight pager
//! (`docs/internals/disk-streaming.md` §3.2, §3.5).
//!
//! What a block IS lives in [`crate::pager`] (an opaque `BlockId` plus residency bookkeeping);
//! what a block's bytes ARE lives here: a [`BlockDesc`] naming one or more byte ranges of the
//! model file, in upload order, and a [`BlockIo`] that fills a caller's slot from them.
//!
//! Positioned reads, never a shared cursor: [`FileBlockIo`] reads at an explicit offset
//! (`pread`/`seek_read`), so any number of reader threads share the open files with no seek race
//! and no lock (on Windows each file is open several times over — see [`HANDLES_PER_FILE`]). This
//! is the deliberate alternative to reaching through the GGUF mmap — the page cache evicts by
//! recency, which is the pathological policy for the cyclic sweep a forward pass
//! performs (measured: `docs/perf/vulkan-uma-memory.md`, "Weights that do not fit
//! memory").
//!
//! A `gguf-split` model is several files rather than one, and they are addressed end to end in
//! shard order ([`FileBlockIo::from_handles`]) so a [`BlockExtent`] stays one number. A single-file
//! model is the one-shard case of that, at base 0, and reads exactly as it did before.
//!
//! That freedom is also what makes a block's read CONCURRENT rather than one syscall: an NVMe
//! reaches its bandwidth only with several requests in flight, so one block is split across
//! `IO_FANOUT` positioned reads (see `read_pieces`). This is what puts the tier's reader on
//! even footing with the mapping it replaces, whose faults the kernel already issues in parallel.
//!
//! The file can also change under a live run, where nothing holds its writers off (Unix; the
//! loader's open keeps them out on Windows). A mapping makes that a `SIGBUS` or silently
//! different bytes; explicit reads make it detectable. So the reader is built from the very
//! descriptors the mapping was made from ([`ShardHandle`]), never by re-opening the path, and every
//! [`BlockIo::read_block`] re-`fstat`s each shard it touched against the [`FileStamp`] taken when
//! that file was mapped. A rename into place is not a change — this descriptor stays on the intact
//! old inode, which is exactly what `infr pull` relies on; an in-place rewrite or a
//! truncation is, and it fails the read by name.

use crate::error::{Error, Result};
use crate::pager::BlockId;
use infr_plat::fileio::{read_exact_at, reopen_for_reads};
use std::fs::File;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, PoisonError};
use std::time::SystemTime;

/// One contiguous byte range of the model file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlockExtent {
    /// Absolute offset in the model's file address space (the tensor-data region's start already
    /// added in). A `gguf-split` model is several files addressed end to end in shard order — see
    /// [`FileBlockIo::from_handles`] — and a single file is the one-shard case of that, at base 0.
    pub offset: u64,
    pub len: usize,
}

/// A block's identity plus where its bytes live, in the order they must be laid down.
///
/// A fused weight group (qkv, gate+up) lists one extent per component tensor, so the concatenation
/// happens directly into the destination slot and is never materialized on the side — the same
/// property `infr_vulkan::pager::DenseSource`'s segment list has for the mmap path.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BlockDesc {
    pub id: BlockId,
    pub extents: Vec<BlockExtent>,
}

impl BlockDesc {
    /// Total bytes this block occupies in a slot — the sum of its extents (saturating on `usize`
    /// overflow). Not stored alongside them: a stored total is a second source of truth that can
    /// disagree with the extents it claims to describe, and every caller that needs it has the
    /// extents in hand.
    pub fn nbytes(&self) -> usize {
        self.extents
            .iter()
            .fold(0usize, |acc, e| acc.saturating_add(e.len))
    }
}

/// Fills a slot with one block's bytes. The tier's only I/O surface, so a test can drive the whole
/// pager off an in-memory implementation (see `infr-testkit`) and inject short reads and errors
/// that a real file will not produce on demand.
pub trait BlockIo: Send + Sync {
    /// Write `desc`'s extents, in order, into the front of `dst`.
    ///
    /// `dst` may be longer than the block (slots are a padded stride); bytes past `desc.nbytes()`
    /// are left alone. Fails if `dst` is SHORTER — a truncated block is silent wrong output, so it
    /// is never a partial success.
    fn read_block(&self, desc: &BlockDesc, dst: &mut [u8]) -> Result<()>;
}

/// A weight file's identity at a point in time: the two fields an accidental overwrite moves.
///
/// Read from an open descriptor ([`Self::of`]), never from a path, so it follows the inode that
/// descriptor reads even after the path names another file. Shared by this reader and
/// `infr_gguf::watch::WeightWatch`, which compare the same stamp — the one the model's mapping took
/// when it opened the file.
///
/// What it cannot see: a same-length in-place write whose mtime is then restored. The only way to
/// see that is hashing the whole file per check.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FileStamp {
    pub len: u64,
    /// `None` where the platform or filesystem reports no modification time; then only the length
    /// is compared, which is still the half that catches truncation.
    pub mtime: Option<SystemTime>,
}

impl FileStamp {
    /// Stamp the open descriptor `file` — one `fstat` (`GetFileInformationByHandle` on Windows).
    ///
    /// # Errors
    /// When the `fstat` fails. The error names no file: the caller has the path.
    pub fn of(file: &File) -> std::io::Result<Self> {
        let md = file.metadata()?;
        Ok(Self {
            len: md.len(),
            mtime: md.modified().ok(),
        })
    }

    /// What moved between `self` and the later stamp `now`, in words, for an error message.
    pub fn describe_change(&self, now: &Self) -> String {
        if now.len != self.len {
            format!("size changed {} -> {} bytes", self.len, now.len)
        } else {
            "modification time moved, size unchanged".to_owned()
        }
    }
}

/// One open file of a model, as the mapping that loaded it holds it — what
/// [`FileBlockIo::from_handles`] reads through instead of re-opening `path`, which may by then name
/// a different file. `infr_gguf::Gguf::shard_handles` hands these out.
#[derive(Clone, Copy, Debug)]
pub struct ShardHandle<'a> {
    /// The descriptor the model was mapped from.
    pub file: &'a File,
    /// The path it was opened by, for error messages only: nothing is opened by it.
    pub path: &'a Path,
    /// The file as it was when the model was mapped. Its length is the one every tensor offset was
    /// computed against.
    pub stamp: FileStamp,
}

/// One file of the model, and where its bytes sit in the address space the extents are written in.
struct ShardIo {
    /// [`HANDLES_PER_FILE`] handles to the same file, handed out in turn by [`Self::file`]. Each
    /// is reopened from the mapping's own descriptor ([`infr_plat::fileio::reopen_for_reads`]),
    /// never from the path, so all of them are the mapped file; on Windows each is a file object
    /// of its own, since one file object's reads run one at a time.
    files: Vec<File>,
    /// Which handle the next read takes.
    next: AtomicUsize,
    /// The file as the mapping found it ([`ShardHandle::stamp`]); every read re-checks it.
    stamp: FileStamp,
    /// Path kept for error messages only — every read and every re-stat goes through `files`.
    path: String,
    /// First offset of the concatenated address space this file serves. Zero for the first shard,
    /// hence for every single-file model.
    base: u64,
}

/// Reads blocks from the open model file (or shard set) with positioned reads.
pub struct FileBlockIo {
    /// The model's files in shard order, each covering `[base, base + stamp.len)` of the address
    /// space [`BlockExtent::offset`] is written in. A single-file model has exactly one.
    shards: Vec<ShardIo>,
}

impl FileBlockIo {
    /// Open a single-file model by path and stamp it now. For a reader beside a model that is
    /// already mapped, [`Self::from_handles`] is the one to use: this cannot know whether `path`
    /// still names the file the mapping holds.
    ///
    /// # Errors
    /// [`Error::Io`] naming `path` when it cannot be opened or stamped, and what
    /// [`Self::from_handles`] returns.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let file = File::open(path).map_err(named(path))?;
        let stamp = FileStamp::of(&file).map_err(named(path))?;
        Self::from_handles(&[ShardHandle {
            file: &file,
            path,
            stamp,
        }])
    }

    /// Read a model through the descriptors it was mapped from, addressing a `gguf-split` set's
    /// files end to end in the given order.
    ///
    /// Each handle's current stamp must still be the one taken at mapping time. Checked, not
    /// assumed: a shard that grew or shrank since shifts every offset in every LATER shard, and one
    /// rewritten in place holds other weights at the same offsets — neither is a read that fails,
    /// both are reads that silently return the wrong bytes. [`BlockIo::read_block`] keeps checking
    /// the same stamp afterwards.
    ///
    /// # Errors
    /// [`Error::Changed`] for a file that no longer has its stamp, [`Error::Io`] when one cannot
    /// be reopened or stamped, and [`Error::Malformed`] when the lengths do not add up in `u64`.
    pub fn from_handles(handles: &[ShardHandle<'_>]) -> Result<Self> {
        let mut out = Vec::with_capacity(handles.len());
        let mut base = 0u64;
        for h in handles {
            let s = Self::open_one(h, base)?;
            base = base.checked_add(s.stamp.len).ok_or_else(|| {
                Error::Malformed("model shard set is larger than u64 bytes".to_string())
            })?;
            out.push(s);
        }
        Ok(Self { shards: out })
    }

    fn open_one(h: &ShardHandle<'_>, base: u64) -> Result<ShardIo> {
        let files = (0..HANDLES_PER_FILE)
            .map(|_| reopen_for_reads(h.file))
            .collect::<std::io::Result<Vec<_>>>()
            .map_err(named(h.path))?;
        let now = FileStamp::of(&files[0]).map_err(named(h.path))?;
        if now != h.stamp {
            return Err(Error::Changed(format!(
                "model file changed after it was loaded, before it was streamed: {} ({}) — \
                 reading it now would return bytes other than the weights the model was loaded \
                 against. Restart against the current file",
                h.path.display(),
                h.stamp.describe_change(&now)
            )));
        }
        Ok(ShardIo {
            files,
            next: AtomicUsize::new(0),
            stamp: h.stamp,
            path: h.path.display().to_string(),
            base,
        })
    }

    /// The model's total length at open — what a caller bounds-checks its extents against. The sum
    /// over a shard set, which is the space those extents are written in.
    pub fn len(&self) -> u64 {
        self.shards.last().map_or(0, |s| s.base + s.stamp.len)
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The shard holding `[offset, offset + len)`, and that range's offset within it.
    ///
    /// A range that runs off the end of its shard is refused rather than continued into the next
    /// one: the shards are separate files laid end to end for addressing only, so bytes never
    /// actually span the join, and a request that claims they do is a corrupt descriptor.
    fn locate(&self, offset: u64, len: usize) -> Result<(&ShardIo, u64)> {
        // Ordered by `base`, each covering its whole file, so the owner is the last shard starting
        // at or before `offset`. One shard at base 0 → always index 0.
        let idx = self
            .shards
            .partition_point(|s| s.base <= offset)
            .saturating_sub(1);
        let shard = self.shards.get(idx).ok_or_else(|| {
            Error::backend(format!("read at {offset}+{len} of a model with no files"))
        })?;
        let local = offset - shard.base;
        // `checked_add`: a descriptor carrying a near-`u64::MAX` length must be refused, never wrap
        // the sum into a range that looks in-bounds.
        if local
            .checked_add(len as u64)
            .is_none_or(|e| e > shard.stamp.len)
        {
            return Err(Error::Malformed(format!(
                "read at {offset}+{len} runs past the end of {} ({} bytes at offset {})",
                shard.path, shard.stamp.len, shard.base
            )));
        }
        Ok((shard, local))
    }
}

impl ShardIo {
    /// The handle the next read goes through: each in turn, so that concurrent reads land on
    /// different handles (see `files`).
    fn file(&self) -> &File {
        &self.files[self.next.fetch_add(1, Ordering::Relaxed) % self.files.len()]
    }

    /// What changed in this file since it was mapped, or `None` while it still stamps the same.
    /// One `fstat`: every handle was reopened from the mapping's descriptor, so all of them are
    /// the same file and one speaks for all.
    fn changed(&self) -> std::io::Result<Option<String>> {
        let now = FileStamp::of(&self.files[0])?;
        Ok((now != self.stamp).then(|| self.stamp.describe_change(&now)))
    }
}

impl BlockIo for FileBlockIo {
    fn read_block(&self, desc: &BlockDesc, dst: &mut [u8]) -> Result<()> {
        let need = desc
            .extents
            .iter()
            .try_fold(0usize, |acc, e| acc.checked_add(e.len))
            .ok_or_else(|| {
                Error::Malformed(format!("block {} extent lengths overflow usize", desc.id))
            })?;
        if dst.len() < need {
            return Err(Error::backend(format!(
                "block {} needs {need} bytes, slot holds {}",
                desc.id,
                dst.len()
            )));
        }
        // Resolve every piece to the file that holds it BEFORE any read runs, so a descriptor
        // naming bytes outside the model fails by name instead of being read from a neighbour.
        let pieces = plan_pieces(&desc.extents)?
            .into_iter()
            .map(|p| {
                let (shard, local) = self.locate(p.offset, p.len)?;
                Ok((
                    shard,
                    BlockExtent {
                        offset: local,
                        len: p.len,
                    },
                ))
            })
            .collect::<Result<Vec<_>>>()?;
        let read = read_pieces(&pieces, &mut dst[..need]).map_err(|(shard, e, err)| {
            std::io::Error::new(
                err.kind(),
                format!(
                    "reading block {} at {}+{} of {}: {err}",
                    desc.id, e.offset, e.len, shard.path
                ),
            )
        });
        // Stamped AFTER the read, so a change that landed before it or while it ran is seen: a
        // file rewritten under this read may have handed back a mix of old and new bytes that
        // reads perfectly well. A failed read is reported alongside, since a truncation shows up
        // first as a short read and the change is what explains it. The cost is one `fstat` per
        // shard touched (pieces come in extent order, so skipping a repeat of the previous shard
        // checks each once in the usual case): noise beside a weight block of a megabyte or
        // more, but not beside a block of a few KiB (`docs/perf/playbook.md`, "The per-read file
        // check", has the measurement).
        let also = || {
            read.as_ref()
                .err()
                .map_or(String::new(), |e| format!("; {e}"))
        };
        let mut prev: Option<&ShardIo> = None;
        for &(shard, _) in &pieces {
            if prev.is_some_and(|p| std::ptr::eq(p, shard)) {
                continue;
            }
            prev = Some(shard);
            let what = shard.changed().map_err(|e| {
                Error::Io(std::io::Error::new(
                    e.kind(),
                    format!(
                        "could not re-check {} after reading block {}: {e}{}",
                        shard.path,
                        desc.id,
                        also()
                    ),
                ))
            })?;
            if let Some(what) = what {
                return Err(Error::Changed(format!(
                    "model file changed while it was being streamed: {} ({what}) — block {} and \
                     every weight read after it would not match the ones already loaded. Restart \
                     against the current file{}",
                    shard.path,
                    desc.id,
                    also()
                )));
            }
        }
        read.map_err(Error::Io)
    }
}

/// An [`Error::Io`] of a failed operation on the file at `path`, which keeps its kind.
fn named(path: &Path) -> impl FnOnce(std::io::Error) -> Error + '_ {
    move |e| {
        Error::Io(std::io::Error::new(
            e.kind(),
            format!("{}: {e}", path.display()),
        ))
    }
}

/// How many positioned reads one block is split across.
///
/// A drive reaches its bandwidth on queue depth, not on request size: measured on this workspace's
/// NVMe over 16-128 MB blocks, one read sustains 1.2-1.5 GB/s and the device tops out at
/// 2.2 GB/s, which two to four concurrent reads already reach — eight and sixteen buy nothing and
/// cost threads. The gap between those two figures is the whole reason this exists; a serial reader
/// loses to the mapping it replaces, whose faults the kernel issues in parallel for free.
///
/// Those figures are from Linux on NVMe, which is also where the end-to-end gain was measured
/// (`docs/perf/vulkan-uma-memory.md`). On Windows the same holds only with a handle per concurrent
/// read: `seek_read` issues `ReadFile` on a handle opened for synchronous I/O, and Windows runs
/// such a handle's requests one at a time. Measured on the Windows box's NVMe with random 2.75 MB
/// reads of a 98 GB file: sixteen threads sharing one handle read at the speed of one (0.65 GB/s),
/// while four threads with a handle each reached 1.05 GB/s and eight or sixteen no more. So on
/// Windows every shard is opened this many times ([`HANDLES_PER_FILE`]). Unverified on macOS.
///
/// Public because a caller that issues several block reads at once — the CPU backend pinning an
/// op's routed experts — sizes its concurrency to it: past this many reads in flight there is no
/// handle left to run them on.
pub const IO_FANOUT: usize = 4;

/// How many times each model file is opened, so that this many positioned reads can run on it at
/// once.
///
/// - **Windows: [`IO_FANOUT`].** `seek_read` is `ReadFile` on a handle opened for synchronous
///   I/O, and Windows runs one such handle's requests one at a time (measured: [`IO_FANOUT`]'s
///   doc), so concurrent reads need a handle each.
/// - **Linux and the other Unixes, macOS included: one.** `pread` carries its own offset and the
///   kernel runs concurrent `pread`s on one descriptor in parallel; on Linux that is what the
///   [`IO_FANOUT`] figures were measured with. On macOS the same is assumed and not measured.
///   More descriptors there would buy nothing.
#[cfg(windows)]
pub const HANDLES_PER_FILE: usize = IO_FANOUT;
// Windows serializes one handle's reads, so one handle there would make every read serial.
#[cfg(windows)]
const _: () = assert!(HANDLES_PER_FILE > 1);
/// How many times each model file is opened — see the Windows definition for why it differs.
#[cfg(not(windows))]
pub const HANDLES_PER_FILE: usize = 1;

/// A piece below this is not worth its own thread — the fanout is for keeping the drive busy, and
/// small blocks (the norm/bias tensors of a fused group) are latency-bound rather than
/// bandwidth-bound, where an extra thread is pure overhead.
const MIN_CHUNK: usize = 4 << 20;

/// Cut `extents` into the file ranges one block's concurrent reads will each cover, in the order
/// their bytes appear in the destination slot.
///
/// Aims for [`IO_FANOUT`] pieces overall, never smaller than [`MIN_CHUNK`]. Extent boundaries can
/// push the count slightly above the fanout on a fused group; that is harmless — the measured
/// bandwidth curve is flat from 2 to 16 concurrent reads — and keeping every piece inside one
/// extent is what lets each be a single contiguous range of both the file and the slot.
///
/// Separate from the reading so the split can be checked on its own: a piece list that silently
/// stayed one element would leave every read serial and every byte still correct.
fn plan_pieces(extents: &[BlockExtent]) -> Result<Vec<BlockExtent>> {
    let total = extents
        .iter()
        .try_fold(0usize, |acc, e| acc.checked_add(e.len))
        .ok_or_else(|| Error::Malformed("block extent lengths overflow usize".to_string()))?;
    for e in extents {
        let len_u64 = u64::try_from(e.len).map_err(|_| {
            Error::Malformed(format!(
                "block extent at {}+{} overflows u64",
                e.offset, e.len
            ))
        })?;
        if e.offset.checked_add(len_u64).is_none() {
            return Err(Error::Malformed(format!(
                "block extent at {}+{} overflows u64",
                e.offset, e.len
            )));
        }
    }
    let target = total.div_ceil(IO_FANOUT).max(MIN_CHUNK);
    let mut out = Vec::new();
    for e in extents {
        let mut at = 0usize;
        while at < e.len {
            let n = target.min(e.len - at);
            let offset = e.offset.checked_add(at as u64).ok_or_else(|| {
                Error::Malformed(format!(
                    "block extent at {}+{} overflows u64",
                    e.offset, e.len
                ))
            })?;
            out.push(BlockExtent { offset, len: n });
            at += n;
        }
    }
    Ok(out)
}

/// Fill `dst` with `pieces`, in order, using up to [`IO_FANOUT`] concurrent positioned reads.
///
/// Each piece is already resolved to the shard that holds it and carries that shard's LOCAL offset
/// (see [`FileBlockIo::locate`]); their total must be exactly `dst.len()`, which the caller has
/// already length-checked. On failure returns the piece that failed and its shard alongside the
/// error — a sub-range of one extent, which names the failing bytes more precisely than the extent
/// enclosing them would.
///
/// Ordering is preserved by construction rather than by sequencing the reads: each piece is handed
/// a disjoint `&mut` sub-slice of `dst` carved at the position that piece belongs at, so the reads
/// may complete in any order and still land where they must. The files are read at explicit
/// offsets, so there is no cursor to race on.
///
/// The pieces wait in one queue that the calling thread drains beside a thread for each other
/// piece, so a thread the system refuses costs concurrency and nothing else. When more than one
/// read fails, the error is that of the piece earliest in `dst`.
fn read_pieces<'a>(
    pieces: &[(&'a ShardIo, BlockExtent)],
    dst: &mut [u8],
) -> std::result::Result<(), (&'a ShardIo, BlockExtent, std::io::Error)> {
    debug_assert_eq!(
        pieces.iter().map(|(_, e)| e.len).sum::<usize>(),
        dst.len(),
        "dst must be exactly the pieces' total"
    );
    let mut rest = dst;
    let mut placed: Vec<(&ShardIo, BlockExtent, &mut [u8])> = Vec::with_capacity(pieces.len());
    for &(shard, e) in pieces {
        let (mine, tail) = rest.split_at_mut(e.len);
        rest = tail;
        placed.push((shard, e, mine));
    }
    debug_assert!(rest.is_empty(), "the pieces must cover dst exactly");

    // The calling thread reads too, so a single-piece block spawns nothing at all and the common
    // case costs no threads.
    let helpers = placed.len().saturating_sub(1);
    let queue = Mutex::new(placed.into_iter().enumerate());
    // Reads pieces until the queue is empty; returns the earliest one that failed.
    let drain = || {
        let mut failed = None;
        loop {
            // Nothing under this lock can panic halfway, so a poisoned queue is still whole.
            let next = queue.lock().unwrap_or_else(PoisonError::into_inner).next();
            let Some((i, (shard, e, buf))) = next else {
                break failed;
            };
            if let Err(err) = read_exact_at(shard.file(), buf, e.offset) {
                failed.get_or_insert((i, (shard, e, err)));
            }
        }
    };
    let first_err = std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(helpers);
        for _ in 0..helpers {
            // `Scope::spawn` panics where the system has no thread to give; this does not.
            let Ok(h) = std::thread::Builder::new().spawn_scoped(s, drain) else {
                break;
            };
            handles.push(h);
        }
        let mut failed = vec![drain()];
        for h in handles {
            // A panicking reader is a bug in this function, not an I/O condition: propagate it
            // rather than reporting a block that was never filled as read, with its own message.
            failed.push(h.join().unwrap_or_else(|p| std::panic::resume_unwind(p)));
        }
        failed.into_iter().flatten().min_by_key(|&(i, _)| i)
    });
    match first_err {
        Some((_, e)) => Err(e),
        None => Ok(()),
    }
}

#[cfg(test)]
#[path = "blockio/blockio_tests.rs"]
mod tests;
