use super::*;
use std::io::Write;

/// A file of `n` bytes whose byte at index `i` is `i as u8` — so any wrong offset, any
/// mis-ordered extent and any short read shows up as a value mismatch rather than as a length
/// that happens to be right. The pattern repeats every 256 bytes, so a test that must
/// distinguish two ranges has to pick offsets that differ modulo 256.
fn ramp_file(n: usize) -> (tempfile::NamedTempFile, Vec<u8>) {
    let bytes: Vec<u8> = (0..n).map(|i| i as u8).collect();
    let mut f =
        infr_plat::test_support::retry_denied(tempfile::NamedTempFile::new).expect("temp file");
    f.write_all(&bytes).expect("write");
    f.flush().expect("flush");
    (f, bytes)
}

#[test]
fn reads_one_extent_at_its_offset() {
    let (f, bytes) = ramp_file(4096);
    let io = FileBlockIo::open(f.path()).expect("open");
    let desc = BlockDesc {
        id: 7,
        extents: vec![BlockExtent {
            offset: 1000,
            len: 256,
        }],
    };
    let mut dst = vec![0u8; 256];
    io.read_block(&desc, &mut dst).expect("read");
    assert_eq!(dst, bytes[1000..1256]);
}

/// A fused group: the extents must land back to back in the order listed, which is what makes
/// the concatenation free. Reversing the two extents here must NOT produce the same bytes.
#[test]
fn concatenates_extents_in_order() {
    let (f, bytes) = ramp_file(4096);
    let io = FileBlockIo::open(f.path()).expect("open");
    // Offsets differ modulo 256, so the two ranges hold different bytes and the reversed
    // order below cannot coincidentally match.
    let fwd = BlockDesc {
        id: 1,
        extents: vec![
            BlockExtent {
                offset: 2048,
                len: 64,
            },
            BlockExtent {
                offset: 100,
                len: 64,
            },
        ],
    };
    let mut dst = vec![0u8; 128];
    io.read_block(&fwd, &mut dst).expect("read");
    assert_eq!(&dst[..64], &bytes[2048..2112]);
    assert_eq!(&dst[64..], &bytes[100..164]);

    let rev = BlockDesc {
        id: 1,
        extents: fwd.extents.iter().rev().copied().collect(),
    };
    let mut other = vec![0u8; 128];
    io.read_block(&rev, &mut other).expect("read");
    assert_ne!(dst, other, "extent order must decide the layout");
}

/// A slot is a PADDED stride, so a longer destination is normal and the tail must be left
/// alone — the pager reuses slots, and clobbering past the block would corrupt nothing today
/// but would hide a sizing bug tomorrow.
#[test]
fn a_longer_slot_keeps_its_tail() {
    let (f, _) = ramp_file(4096);
    let io = FileBlockIo::open(f.path()).expect("open");
    let desc = BlockDesc {
        id: 0,
        extents: vec![BlockExtent { offset: 0, len: 32 }],
    };
    let mut dst = vec![0xAAu8; 64];
    io.read_block(&desc, &mut dst).expect("read");
    assert_eq!(&dst[32..], &[0xAAu8; 32], "padding was overwritten");
}

/// A slot too small is a caller bug that must fail, not truncate: a short block is wrong
/// output with no error attached.
#[test]
fn a_short_slot_is_rejected() {
    let (f, _) = ramp_file(4096);
    let io = FileBlockIo::open(f.path()).expect("open");
    let desc = BlockDesc {
        id: 3,
        extents: vec![BlockExtent {
            offset: 0,
            len: 100,
        }],
    };
    let mut dst = vec![0u8; 99];
    let err = io.read_block(&desc, &mut dst).expect_err("must reject");
    assert!(
        err.to_string().contains("slot holds 99"),
        "unexpected error: {err}"
    );
}

/// An extent naming bytes the file does not have must error rather than silently leaving the
/// slot half-filled. It is refused by `locate` before any read is issued: with a shard set the
/// next file's bytes sit immediately after this one in the address space, so "runs off the end
/// of shard k" has to be a refusal and not something the reader could paper over.
#[test]
fn reading_past_the_end_errors() {
    let (f, _) = ramp_file(512);
    let io = FileBlockIo::open(f.path()).expect("open");
    let desc = BlockDesc {
        id: 4,
        extents: vec![BlockExtent {
            offset: 256,
            len: 512,
        }],
    };
    let mut dst = vec![0u8; 512];
    let err = io.read_block(&desc, &mut dst).expect_err("must reject");
    assert!(matches!(err, Error::Malformed(_)), "got {err:?}");
    assert!(
        err.to_string().contains("runs past the end of"),
        "unexpected: {err}"
    );
}

/// A file opened and stamped as `infr_gguf::Gguf::open` does each file it maps, so a test can
/// hand [`FileBlockIo::from_handles`] what the loader does. Unlike the loader's, this open holds
/// no writer off on Windows, so a test can rewrite the file under it.
struct Mapped {
    file: File,
    path: std::path::PathBuf,
    stamp: FileStamp,
}

impl Mapped {
    fn open(path: &Path) -> Self {
        let file = File::open(path).expect("open");
        let stamp = FileStamp::of(&file).expect("stamp");
        Self {
            file,
            path: path.to_path_buf(),
            stamp,
        }
    }

    fn handle(&self) -> ShardHandle<'_> {
        ShardHandle {
            file: &self.file,
            path: &self.path,
            stamp: self.stamp,
        }
    }
}

/// Overwrite `path`'s bytes in place, at the same length, and move its mtime well clear of the
/// original: a test writes fast enough to land in the same mtime tick on a coarse filesystem,
/// which would make a same-size rewrite invisible for a reason that has nothing to do with the
/// code under test.
fn rewrite_in_place(path: &Path, bytes: &[u8]) {
    let f = File::options().write(true).open(path).expect("reopen");
    (&f).write_all(bytes).expect("rewrite");
    let later = SystemTime::now() + std::time::Duration::from_secs(60);
    f.set_times(std::fs::FileTimes::new().set_modified(later))
        .expect("bump mtime");
}

/// Put a file of `bytes` at `path` by renaming it over whatever is there — the way `infr pull`
/// installs a download. The old inode lives on for anyone holding it open.
///
/// Returns whether the rename happened. Unix always allows it. Windows may refuse to replace a
/// file that is open or mapped, and that refusal is a pass in its own right — the OS is
/// protecting the file the model reads — so it comes back as `false` (after checking the path
/// still holds the original), never as a failure. Any other error fails the test.
fn rename_into_place(path: &Path, bytes: &[u8]) -> bool {
    let before = std::fs::read(path).expect("read the original");
    let next = path.with_extension("next");
    std::fs::write(&next, bytes).expect("write");
    match std::fs::rename(&next, path) {
        Ok(()) => true,
        Err(e) if cfg!(windows) && is_windows_refusal(&e) => {
            assert_eq!(
                std::fs::read(path).expect("read the path"),
                before,
                "a refused rename must leave the original in place"
            );
            false
        }
        Err(e) => panic!("rename into place: {e}"),
    }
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

/// Read `desc` once per handle, so the round-robin hands every handle one read and a wrong
/// one cannot hide behind the first; each read must be `want`.
fn read_on_every_handle(io: &FileBlockIo, desc: &BlockDesc, want: &[u8]) {
    for i in 0..HANDLES_PER_FILE {
        let mut dst = vec![0u8; want.len()];
        io.read_block(desc, &mut dst)
            .unwrap_or_else(|e| panic!("read {i}: {e}"));
        assert_eq!(
            dst, want,
            "read {i} returned other bytes than the loaded file"
        );
    }
}

fn one_extent(id: BlockId, offset: u64, len: usize) -> BlockDesc {
    BlockDesc {
        id,
        extents: vec![BlockExtent { offset, len }],
    }
}

/// The baseline every other file-change test departs from: a file nobody touches reads the
/// same bytes, read after read, with no error.
#[test]
fn an_unchanged_file_reads_the_same_bytes_every_time() {
    let (f, bytes) = ramp_file(4096);
    let io = FileBlockIo::open(f.path()).expect("open");
    let desc = one_extent(1, 1000, 256);
    for _ in 0..3 {
        let mut dst = vec![0u8; 256];
        io.read_block(&desc, &mut dst)
            .expect("an untouched file must read");
        assert_eq!(dst, bytes[1000..1256]);
    }
}

/// An extent that WAS in range when the model was loaded, on a file since truncated below it.
/// `locate` passes (it checks the length stamped at open), the read hits EOF, and the error
/// must say both things: that the file changed, and the short read it caused.
#[test]
fn a_file_truncated_under_the_block_fails_it_by_name() {
    let (f, _) = ramp_file(512);
    let io = FileBlockIo::open(f.path()).expect("open");
    File::create(f.path())
        .expect("truncate")
        .set_len(64)
        .expect("set_len");
    let mut dst = vec![0u8; 128];
    let err = io
        .read_block(&one_extent(4, 256, 128), &mut dst)
        .expect_err("must reject");
    assert!(matches!(err, Error::Changed(_)), "got {err:?}");
    let msg = err.to_string();
    assert!(
        msg.contains("changed while it was being streamed") && msg.contains("512 -> 64"),
        "unexpected: {msg}"
    );
    assert!(
        msg.contains("short read"),
        "the read's own error is lost: {msg}"
    );
}

/// A truncation that leaves this block's bytes in place still fails it: the bytes it would
/// return are the old ones, but the model they belong to is gone, and the next block may not
/// be there at all. Silently serving this read is how a half-replaced model gets used.
#[test]
fn a_truncation_that_spares_the_block_still_fails_it() {
    let (f, _) = ramp_file(4096);
    let io = FileBlockIo::open(f.path()).expect("open");
    File::options()
        .write(true)
        .open(f.path())
        .expect("reopen")
        .set_len(2048)
        .expect("truncate");
    let mut dst = vec![0u8; 64];
    let err = io
        .read_block(&one_extent(5, 100, 64), &mut dst)
        .expect_err("a truncated file must fail the read");
    assert!(
        err.to_string().contains("size changed 4096 -> 2048"),
        "unexpected: {err}"
    );
}

/// The `cp new.gguf live.gguf` of a same-size file: every offset still in range, every byte
/// different. Only the mtime moved, so that half of the stamp is load-bearing on its own.
#[test]
fn a_same_size_rewrite_fails_the_read() {
    let (f, _) = ramp_file(4096);
    let io = FileBlockIo::open(f.path()).expect("open");
    rewrite_in_place(f.path(), &[0xEEu8; 4096]);
    let mut dst = vec![0u8; 64];
    let err = io
        .read_block(&one_extent(6, 100, 64), &mut dst)
        .expect_err("a rewritten file must fail the read");
    assert!(matches!(err, Error::Changed(_)), "got {err:?}");
    // The whole message, as for the construction-time refusal below.
    assert_eq!(
        err.to_string(),
        format!(
            "model file changed while it was being streamed: {} (modification time \
                 moved, size unchanged) — block 6 and every weight read after it would not match \
                 the ones already loaded. Restart against the current file",
            f.path().display()
        )
    );
}

/// The design decision, pinned: a rename into place is not a change. This reader holds the
/// old inode, which still has exactly the bytes the model was loaded from — the same bytes the
/// mapping serves — so it keeps reading them, with no error. Failing here would be a false
/// alarm on the one replacement `infr pull` itself performs.
#[test]
fn a_rename_into_place_keeps_reading_the_loaded_file() {
    let dir = infr_plat::test_support::retry_denied(tempfile::tempdir).expect("tempdir");
    let path = dir.path().join("m.gguf");
    let bytes: Vec<u8> = (0..4096usize).map(|i| i as u8).collect();
    std::fs::write(&path, &bytes).expect("write");
    let io = FileBlockIo::open(&path).expect("open");
    // Either way the reader must keep serving the loaded bytes: replaced, it holds the old
    // inode; refused (Windows), the path still names them.
    rename_into_place(&path, &[0xEEu8; 4096]);
    read_on_every_handle(&io, &one_extent(7, 100, 64), &bytes[100..164]);
}

/// The reader is built from the descriptor the model was mapped from, not from its path. A
/// same-size replacement renamed in between leaves the path naming other bytes; a reader that
/// re-opened it would serve those, at offsets computed against the old file, as weights.
#[test]
fn from_handles_reads_the_mapped_file_not_its_path() {
    let dir = infr_plat::test_support::retry_denied(tempfile::tempdir).expect("tempdir");
    let path = dir.path().join("m.gguf");
    let bytes: Vec<u8> = (0..4096usize).map(|i| i as u8).collect();
    std::fs::write(&path, &bytes).expect("write");
    let mapped = Mapped::open(&path);
    let replaced = rename_into_place(&path, &[0xEEu8; 4096]);
    if replaced {
        assert_eq!(
            std::fs::read(&path).expect("read the path"),
            vec![0xEEu8; 4096],
            "the path must name the replacement, or this test proves nothing"
        );
    }

    let io = FileBlockIo::from_handles(&[mapped.handle()]).expect("the mapped file is intact");
    read_on_every_handle(&io, &one_extent(8, 100, 64), &bytes[100..164]);
}

/// A file rewritten in place between the mapping and the reader: the descriptor is the right
/// one, but its bytes are not the ones the model was loaded against. Refused at construction.
#[test]
fn from_handles_refuses_a_file_changed_since_it_was_mapped() {
    let (f, _) = ramp_file(4096);
    let mapped = Mapped::open(f.path());
    rewrite_in_place(f.path(), &[0xEEu8; 4096]);
    let msg = match FileBlockIo::from_handles(&[mapped.handle()]) {
        Err(e @ Error::Changed(_)) => e.to_string(),
        Err(e) => panic!("a changed file is Error::Changed, got {e:?}"),
        Ok(_) => panic!("a file rewritten since it was mapped must be refused"),
    };
    // The whole message, so a literal that loses a line continuation (and with it gains a run
    // of spaces) fails here rather than reaching a user.
    assert_eq!(
        msg,
        format!(
            "model file changed after it was loaded, before it was streamed: {} \
                 (modification time moved, size unchanged) — reading it now would return bytes \
                 other than the weights the model was loaded against. Restart against the current \
                 file",
            f.path().display()
        )
    );
}

/// Two shards addressed end to end: an extent past the first file's length must be read from
/// the SECOND file, at its own offset. Both files hold the same ramp pattern, so an extent
/// resolved against the wrong file would still return readable bytes of the right length —
/// what tells them apart here is that shard 2's ramp is offset by one.
#[test]
fn from_handles_reads_across_the_shard_join() {
    let (a, a_bytes) = ramp_file(4096);
    let b_bytes: Vec<u8> = (0..4096usize).map(|i| (i + 1) as u8).collect();
    let mut b =
        infr_plat::test_support::retry_denied(tempfile::NamedTempFile::new).expect("temp file");
    b.write_all(&b_bytes).expect("write");
    b.flush().expect("flush");

    let (ma, mb) = (Mapped::open(a.path()), Mapped::open(b.path()));
    let io = FileBlockIo::from_handles(&[ma.handle(), mb.handle()]).expect("open set");
    assert_eq!(
        io.len(),
        8192,
        "the set is addressed as one 8192-byte space"
    );

    // One extent inside shard 1, one inside shard 2, in one block — the fused-group shape.
    let desc = BlockDesc {
        id: 9,
        extents: vec![
            BlockExtent {
                offset: 100,
                len: 64,
            },
            BlockExtent {
                offset: 4096 + 100,
                len: 64,
            },
        ],
    };
    let mut dst = vec![0u8; 128];
    io.read_block(&desc, &mut dst).expect("read");
    assert_eq!(&dst[..64], &a_bytes[100..164]);
    assert_eq!(&dst[64..], &b_bytes[100..164]);
}

/// A read that would run off the end of one shard is refused, never continued into the next —
/// the shards are separate files laid end to end for ADDRESSING, and no tensor spans the join.
#[test]
fn a_read_never_spans_the_shard_join() {
    let (a, _) = ramp_file(4096);
    let (b, _) = ramp_file(4096);
    let (ma, mb) = (Mapped::open(a.path()), Mapped::open(b.path()));
    let io = FileBlockIo::from_handles(&[ma.handle(), mb.handle()]).expect("open set");
    let mut dst = vec![0u8; 128];
    let err = io
        .read_block(&one_extent(3, 4032, 128), &mut dst)
        .expect_err("must reject");
    assert!(matches!(err, Error::Malformed(_)), "got {err:?}");
    assert!(
        err.to_string().contains("runs past the end of"),
        "unexpected: {err}"
    );
}

/// A shard whose length is no longer the one the weights were loaded against shifts every
/// offset in every LATER shard — not a read that fails, a read that returns other weights. It
/// must be refused at open, naming the file and both lengths.
#[test]
fn from_handles_refuses_a_shard_of_the_wrong_length() {
    let (a, _) = ramp_file(4096);
    let (b, _) = ramp_file(4096);
    let (mut ma, mb) = (Mapped::open(a.path()), Mapped::open(b.path()));
    ma.stamp.len = 2048;
    let msg = match FileBlockIo::from_handles(&[ma.handle(), mb.handle()]) {
        Err(e) => e.to_string(),
        Ok(_) => panic!("a resized shard must be refused"),
    };
    assert!(
        msg.contains("size changed 2048 -> 4096") && msg.contains(&ma.path.display().to_string()),
        "unexpected: {msg}"
    );
}

/// The split itself, checked without touching a disk: a block big enough to be worth
/// parallelising must come back as several pieces that tile its extent exactly and in order.
/// Asserting only on the bytes a read produced would pass just as well if the fanout silently
/// collapsed to one piece and every read stayed serial.
#[test]
fn a_big_block_is_cut_into_concurrent_pieces() {
    // Sized against MIN_CHUNK alone. Deriving it from IO_FANOUT and then asserting the count
    // against IO_FANOUT would move both sides of the comparison together, so it would hold for
    // any fanout — including 1, which is the case this exists to rule out.
    let len = 16 * MIN_CHUNK;
    let pieces = plan_pieces(&[BlockExtent { offset: 100, len }]).expect("plan");
    assert!(
        pieces.len() > 1,
        "a {len}-byte block must be split to be read concurrently, got {}",
        pieces.len()
    );
    let mut at = 100u64;
    for p in &pieces {
        assert_eq!(p.offset, at, "pieces must tile the extent in order");
        at += p.len as u64;
    }
    assert_eq!(at, 100 + len as u64, "pieces must cover the whole extent");
    assert!(
        pieces.iter().all(|p| p.len >= MIN_CHUNK),
        "no piece may fall below the minimum: {pieces:?}"
    );
}

/// The other half of the same rule: a block that is only worth one read must not be split, or
/// every small tensor pays thread-spawn overhead to no purpose.
///
/// Sized as a concrete small tensor — 64 KiB, the order of a norm vector — rather than as
/// `MIN_CHUNK - 1`, which sits below the threshold by construction and so would hold no matter
/// how small the minimum became.
#[test]
fn a_small_block_stays_one_read() {
    let pieces = plan_pieces(&[BlockExtent {
        offset: 0,
        len: 64 << 10,
    }])
    .expect("plan");
    assert_eq!(pieces.len(), 1, "small block must not be split: {pieces:?}");
}

/// A piece never straddles an extent boundary — it could not, since the two sides come from
/// different offsets in the file. A fused group of large components splits within each.
#[test]
fn pieces_never_straddle_an_extent_boundary() {
    // Lengths deliberately NOT a whole multiple of the piece size: if they divided evenly, the
    // last piece of each extent would land exactly on the boundary and a splitter that ignored
    // the extent's end would produce the same list as one that respected it.
    let a = BlockExtent {
        offset: 0,
        len: 5 * MIN_CHUNK + 12345,
    };
    let b = BlockExtent {
        offset: 1 << 30,
        len: 5 * MIN_CHUNK + 999,
    };
    let pieces = plan_pieces(&[a, b]).expect("plan");
    for p in &pieces {
        let end = p.offset + p.len as u64;
        let within_a = p.offset >= a.offset && end <= a.offset + a.len as u64;
        let within_b = p.offset >= b.offset && end <= b.offset + b.len as u64;
        assert!(within_a || within_b, "piece {p:?} straddles a boundary");
    }
    assert_eq!(
        pieces.iter().map(|p| p.len).sum::<usize>(),
        a.len + b.len,
        "pieces must cover both extents"
    );
}

/// Concurrent reads of one shard go through different handles. On Windows a single handle runs
/// its reads one at a time, so a reader that kept one would be serial however many threads
/// called it — and still return the right bytes, which is why this checks the handles. Where
/// one descriptor serves concurrent reads (`HANDLES_PER_FILE` is 1) the check is that it is
/// the only one.
#[test]
fn each_shard_hands_out_its_handles_in_turn() {
    let (f, _) = ramp_file(4096);
    let io = FileBlockIo::open(f.path()).expect("open");
    let shard = &io.shards[0];
    assert_eq!(shard.files.len(), HANDLES_PER_FILE);
    let picked: std::collections::HashSet<*const File> = (0..HANDLES_PER_FILE)
        .map(|_| shard.file() as *const File)
        .collect();
    assert_eq!(
        picked.len(),
        HANDLES_PER_FILE,
        "a read reused a handle another read held"
    );
}

/// End to end over a real file, at a size that actually engages the concurrent path: the bytes
/// must be identical to what a serial read would have produced, and the two extents must still
/// land in the order they were listed even though their pieces complete in any order.
#[test]
fn a_concurrently_read_block_matches_its_file() {
    // Two extents, each several pieces, at offsets that differ modulo 256 so a swapped piece
    // shows up as a value mismatch rather than a coincidentally equal ramp.
    let each = 3 * MIN_CHUNK;
    let (f, bytes) = ramp_file(2 * each + 1000);
    let io = FileBlockIo::open(f.path()).expect("open");
    let desc = BlockDesc {
        id: 9,
        extents: vec![
            BlockExtent {
                offset: each as u64 + 1000,
                len: each,
            },
            BlockExtent {
                offset: 0,
                len: each,
            },
        ],
    };
    assert!(
        plan_pieces(&desc.extents).expect("plan").len() > 1,
        "this test must engage the concurrent path"
    );
    let mut dst = vec![0u8; 2 * each];
    io.read_block(&desc, &mut dst).expect("read");
    assert_eq!(&dst[..each], &bytes[each + 1000..2 * each + 1000]);
    assert_eq!(&dst[each..], &bytes[..each]);
}

/// A failure in ANY piece must surface, including one the calling thread did not read itself —
/// a spawned reader whose error was dropped would leave a partly-filled slot reported as read.
///
/// The FIRST extent is the one that runs off the end and the last is in range, because the
/// calling thread keeps the last piece: a failure placed at the end would be caught by the
/// caller's own read and would say nothing about whether a spawned reader's error is joined.
///
/// The file is TRUNCATED after opening so the descriptor stays inside the length `locate`
/// checks (an extent naming bytes past the stamped length never reaches a reader at all) while
/// the read itself still hits EOF — which is the condition a spawned reader has to report.
#[test]
fn a_failing_piece_fails_the_block() {
    let each = 2 * MIN_CHUNK;
    let (f, _) = ramp_file(2 * each);
    let io = FileBlockIo::open(f.path()).expect("open");
    std::fs::File::options()
        .write(true)
        .open(f.path())
        .expect("reopen")
        .set_len(each as u64)
        .expect("truncate");
    let desc = BlockDesc {
        id: 11,
        extents: vec![
            BlockExtent {
                offset: each as u64, // starts exactly at EOF
                len: each,
            },
            BlockExtent {
                offset: 0,
                len: each,
            },
        ],
    };
    let pieces = plan_pieces(&desc.extents).expect("plan");
    let last = pieces.last().expect("pieces");
    assert!(
        last.offset + last.len as u64 <= each as u64,
        "the caller's own piece must be the readable one, else this proves nothing"
    );
    let mut dst = vec![0u8; 2 * each];
    let err = io.read_block(&desc, &mut dst).expect_err("must reject");
    assert!(err.to_string().contains("short read"), "unexpected: {err}");
}

#[test]
fn nbytes_is_the_extent_sum() {
    let desc = BlockDesc {
        id: 0,
        extents: vec![
            BlockExtent { offset: 0, len: 10 },
            BlockExtent {
                offset: 100,
                len: 5,
            },
        ],
    };
    assert_eq!(desc.nbytes(), 15);
}

/// An extent whose `offset + len` overflows `u64` and is large enough to split (`len >
/// MIN_CHUNK`) must return a clean `Error::Malformed` from `read_block` instead of panicking or
/// wrapping its second piece's offset into a small in-bounds value before `locate` runs.
#[test]
fn read_block_rejects_overflowing_extent_offset() {
    let (f, _) = ramp_file(4096);
    let io = FileBlockIo::open(f.path()).expect("open");
    let len = MIN_CHUNK + 1;
    let desc = BlockDesc {
        id: 12,
        extents: vec![BlockExtent {
            offset: u64::MAX - 10,
            len,
        }],
    };
    let mut dst = vec![0u8; len];
    let err = io.read_block(&desc, &mut dst).expect_err("must reject");
    assert!(
        matches!(err, Error::Malformed(_)),
        "expected Error::Malformed, got {err:?}"
    );
    assert!(
        err.to_string().contains("overflows u64"),
        "unexpected: {err}"
    );
}

/// Extent lengths whose sum overflows `usize` are rejected cleanly by `plan_pieces` and
/// `read_block`, while `BlockDesc::nbytes` saturates instead of wrapping or panicking.
#[test]
fn overflowing_extent_length_sum_is_rejected() {
    let (f, _) = ramp_file(64);
    let io = FileBlockIo::open(f.path()).expect("open");
    let desc = BlockDesc {
        id: 13,
        extents: vec![
            BlockExtent {
                offset: 0,
                len: usize::MAX,
            },
            BlockExtent { offset: 0, len: 1 },
        ],
    };
    assert_eq!(desc.nbytes(), usize::MAX);
    let err = plan_pieces(&desc.extents).expect_err("must reject");
    assert!(matches!(err, Error::Malformed(_)), "got {err:?}");
    let mut dst = vec![0u8; 16];
    let err = io.read_block(&desc, &mut dst).expect_err("must reject");
    assert!(matches!(err, Error::Malformed(_)), "got {err:?}");
}

/// A file that cannot be opened is an I/O error that keeps the system's kind and says which file.
#[test]
fn a_file_that_cannot_be_opened_is_named_once() {
    let dir = infr_plat::test_support::retry_denied(tempfile::tempdir).expect("tempdir");
    let path = dir.path().join("absent.gguf");
    let err = FileBlockIo::open(&path).map(drop).expect_err("no file");
    assert!(
        matches!(&err, Error::Io(e) if e.kind() == std::io::ErrorKind::NotFound),
        "got {err:?}"
    );
    let msg = err.to_string();
    assert_eq!(msg.matches(&path.display().to_string()).count(), 1, "{msg}");
}

/// No file holds any byte of a model opened over none: the request is the caller's mistake.
#[test]
fn a_read_from_a_model_with_no_files_is_a_callers_mistake() {
    let io = FileBlockIo::from_handles(&[]).expect("an empty set");
    let mut dst = vec![0u8; 8];
    let err = io
        .read_block(&one_extent(1, 0, 8), &mut dst)
        .expect_err("nothing to read");
    assert!(matches!(err, Error::Backend(_)), "got {err:?}");
    assert!(err.to_string().contains("no files"), "{err}");
}

/// A read the system refuses on an unchanged file: an I/O error of the system's own kind. A
/// descriptor open for writing only is how one is made to fail; Windows reopens with read access,
/// so it cannot be made this way there.
#[cfg(unix)]
#[test]
fn a_failed_read_is_an_io_error_of_the_same_kind() {
    let (f, _) = ramp_file(64);
    let file = File::options().write(true).open(f.path()).expect("open");
    let kind = read_exact_at(&file, &mut [0u8; 8], 0)
        .expect_err("a write-only descriptor cannot be read")
        .kind();
    let stamp = FileStamp::of(&file).expect("stamp");
    let io = FileBlockIo::from_handles(&[ShardHandle {
        file: &file,
        path: f.path(),
        stamp,
    }])
    .expect("an unchanged file");
    let mut dst = vec![0u8; 8];
    let err = io
        .read_block(&one_extent(2, 0, 8), &mut dst)
        .expect_err("the read must fail");
    assert!(
        matches!(&err, Error::Io(e) if e.kind() == kind),
        "got {err:?}, want {kind:?}"
    );
    assert!(err.to_string().contains("reading block 2"), "{err}");
}

/// A thread the system refuses costs concurrency, not the read. The child process asks for a stack
/// no system can give, so every thread it asks for is refused.
#[cfg(target_os = "linux")]
#[test]
fn a_block_read_survives_refused_threads() {
    let out = std::process::Command::new(std::env::current_exe().expect("this test binary"))
        .args(["--exact", "--ignored", "--nocapture", "--test-threads=1"])
        .arg("blockio::tests::reads_a_split_block_with_threads_refused")
        .env("RUST_MIN_STACK", (1u64 << 50).to_string())
        .output()
        .expect("run the child test");
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "{stdout}{stderr}");
    assert!(stdout.contains("threads refused: true"), "{stdout}{stderr}");
}

#[cfg(target_os = "linux")]
#[test]
#[ignore = "the child of a_block_read_survives_refused_threads, which refuses it its threads"]
fn reads_a_split_block_with_threads_refused() {
    let refused = std::thread::Builder::new().spawn(|| ()).is_err();
    println!("threads refused: {refused}");
    let len = 4 * MIN_CHUNK;
    let (f, bytes) = ramp_file(len);
    let io = FileBlockIo::open(f.path()).expect("open");
    let desc = BlockDesc {
        id: 3,
        extents: vec![BlockExtent { offset: 0, len }],
    };
    assert!(plan_pieces(&desc.extents).expect("plan").len() > 1);
    let mut dst = vec![0u8; len];
    io.read_block(&desc, &mut dst).expect("read");
    assert!(dst == bytes, "the block differs from its file");
}

/// How often [`the_earliest_failed_piece_is_the_one_reported`] reads: one thread sometimes takes
/// every piece, and only a read that threads share tells a wrong choice among their failures.
const FAILED_PIECE_ROUNDS: usize = 100;

/// Of several reads that fail, the error is that of the piece earliest in the destination.
#[test]
fn the_earliest_failed_piece_is_the_one_reported() {
    let (f, _) = ramp_file(64);
    let io = FileBlockIo::open(f.path()).expect("open");
    // The first piece is in the file; the others start past its end.
    let pieces =
        [0u64, 100, 200, 300].map(|offset| (&io.shards[0], BlockExtent { offset, len: 16 }));
    let mut dst = vec![0u8; 64];
    for round in 0..FAILED_PIECE_ROUNDS {
        let (_, failed, _) = read_pieces(&pieces, &mut dst).expect_err("short reads");
        assert_eq!(failed.offset, 100, "round {round}");
    }
}
