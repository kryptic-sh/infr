//! Positioned reads and writes: I/O at an explicit offset, without a seek.
//!
//! The point of a positioned operation is that it carries no shared cursor, so any number of
//! threads may read one open file concurrently. Unix spells that `pread`/`pwrite`; Windows spells
//! it `ReadFile`/`WriteFile` with an `OVERLAPPED` offset, which std exposes as
//! `seek_read`/`seek_write`.

use std::fs::File;
use std::io;

/// Read into `buf` at `offset`, returning how many bytes arrived.
///
/// A positioned read may return fewer bytes than asked for even mid-file, so a caller that needs
/// the buffer filled must loop; [`read_exact_at`] is that loop.
pub fn read_at(file: &File, buf: &mut [u8], offset: u64) -> io::Result<usize> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::FileExt;
        file.read_at(buf, offset)
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::FileExt;
        file.seek_read(buf, offset)
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = (file, buf, offset);
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "positioned reads need a unix or windows FileExt",
        ))
    }
}

/// Read exactly `buf.len()` bytes at `offset`, looping over short reads.
///
/// Hitting EOF before the buffer is full is an error, not a short success: a partially-filled
/// buffer that reads as a successful load is the silent-wrong-output case.
pub fn read_exact_at(file: &File, buf: &mut [u8], offset: u64) -> io::Result<()> {
    let mut done = 0usize;
    while done < buf.len() {
        let n = read_at(file, &mut buf[done..], offset + done as u64)?;
        if n == 0 {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                format!(
                    "short read: wanted {} bytes at {offset}, got {done}",
                    buf.len()
                ),
            ));
        }
        done += n;
    }
    Ok(())
}

/// Write all of `buf` at `offset`.
///
/// The loop is not a platform difference dressed up as one: std's unix `write_all_at` already
/// loops internally over short writes and `EINTR`, and Windows has no such wrapper, so both arms
/// perform the same operation.
pub fn write_all_at(file: &File, buf: &[u8], offset: u64) -> io::Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::FileExt;
        file.write_all_at(buf, offset)
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::FileExt;

        let mut buf = buf;
        let mut offset = offset;
        while !buf.is_empty() {
            let n = file.seek_write(buf, offset)?;
            if n == 0 {
                return Err(io::Error::new(
                    io::ErrorKind::WriteZero,
                    "failed to write the full chunk at its offset",
                ));
            }
            buf = &buf[n..];
            offset += n as u64;
        }
        Ok(())
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = (file, buf, offset);
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "positioned writes need a unix or windows FileExt",
        ))
    }
}

/// Open `file` again, for positioned reads, as a handle of its own onto the SAME file — never by
/// path, so it cannot land on a file that has since been renamed into the old one's place.
///
/// **Windows**: `ReOpenFile`, which makes a new file object. A duplicated handle
/// (`File::try_clone`) shares the original's file object, and Windows runs the reads of a
/// synchronous file object one at a time, so readers that want to run concurrently each need one
/// of these. Read access and the share mode `File::open` uses (read, write and delete), so the
/// reopened handle stops nobody the original would not have stopped — a mapping of the file, or
/// another reader. **Unix**: `try_clone` (`dup`), which shares the original's open file
/// description; positioned reads carry their own offset and run concurrently on it, so nothing
/// more is needed. **Other targets**: an `Unsupported` error.
pub fn reopen_for_reads(file: &File) -> io::Result<File> {
    #[cfg(unix)]
    {
        file.try_clone()
    }
    #[cfg(windows)]
    {
        use std::os::windows::io::{AsRawHandle, FromRawHandle};
        use windows::Win32::Foundation::{GENERIC_READ, HANDLE};
        use windows::Win32::Storage::FileSystem::{
            ReOpenFile, FILE_FLAGS_AND_ATTRIBUTES, FILE_SHARE_DELETE, FILE_SHARE_READ,
            FILE_SHARE_WRITE,
        };

        // SAFETY: the handle is open for the borrow of `file`, and the call takes no pointers.
        let reopened = unsafe {
            ReOpenFile(
                HANDLE(file.as_raw_handle()),
                GENERIC_READ.0,
                FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                // No flags: a synchronous handle, as `File::open` makes, which is what `seek_read`
                // expects.
                FILE_FLAGS_AND_ATTRIBUTES(0),
            )
        }
        .map_err(|_| io::Error::last_os_error())?;
        // SAFETY: `ReOpenFile` returned a new, valid handle that nothing else owns; the `File`
        // takes ownership and closes it on drop.
        Ok(unsafe { File::from_raw_handle(reopened.0) })
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = file;
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "reopening a file needs unix or windows",
        ))
    }
}

/// Prepare `file` for writes that arrive in any order, as a download split into ranges makes them.
///
/// **Windows**: marks the file sparse (`FSCTL_SET_SPARSE`). Without it NTFS fills everything below
/// a write past the end of the valid data with zeros before the write returns, so the last chunk
/// of a large file landing first stalls its writer for the time it takes to write the whole file
/// once. **Unix**: nothing to do, a write past the end leaves a hole. **Other targets**: an
/// `Unsupported` error.
///
/// An error leaves the file usable: writes still land where they are told, only slower. A
/// filesystem without sparse files (FAT, exFAT) answers that way.
pub fn allow_out_of_order_writes(file: &File) -> io::Result<()> {
    #[cfg(unix)]
    {
        let _ = file;
        Ok(())
    }
    #[cfg(windows)]
    {
        use std::os::windows::io::AsRawHandle;
        use windows::Win32::Foundation::HANDLE;
        use windows::Win32::System::Ioctl::FSCTL_SET_SPARSE;
        use windows::Win32::System::IO::DeviceIoControl;

        let mut returned = 0u32;
        // SAFETY: the handle is open for the borrow of `file`; the call takes no input or output
        // buffer, and `returned` outlives it.
        unsafe {
            DeviceIoControl(
                HANDLE(file.as_raw_handle()),
                FSCTL_SET_SPARSE,
                None,
                0,
                None,
                0,
                Some(&mut returned),
                None,
            )
        }
        .map_err(|_| io::Error::last_os_error())
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = file;
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "out-of-order writes are only prepared for on unix and windows",
        ))
    }
}

/// The alignment a page-cache-bypassing read needs for its file offset, its length and its
/// buffer address: the logical block size, which is 4096 on the storage this is aimed at (UFS and
/// NVMe; a 512-byte-sector device accepts it too, being a multiple).
pub const DIRECT_IO_ALIGN: usize = 4096;

/// A bounce buffer above this is freed after the read that needed it rather than kept by its
/// thread: the weight blocks this path exists for are a few MiB, and a thread that once read a
/// 100 MiB block must not hold that much for the rest of the process.
const BOUNCE_KEEP: usize = 8 << 20;

/// The block-aligned file range covering an arbitrary read, and where the wanted bytes sit in it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AlignedSpan {
    /// `offset` rounded down to [`DIRECT_IO_ALIGN`].
    pub start: u64,
    /// From `start` to the read's end rounded up to [`DIRECT_IO_ALIGN`]. May reach past the end
    /// of the file: the last block of a file is rarely whole.
    pub len: usize,
    /// How far into the span the wanted bytes begin (`offset - start`).
    pub skip: usize,
}

/// The aligned superset of `[offset, offset + len)`. `None` if rounding its end up overflows.
pub fn aligned_span(offset: u64, len: usize) -> Option<AlignedSpan> {
    let align = DIRECT_IO_ALIGN as u64;
    let start = offset - offset % align;
    let end = offset
        .checked_add(len as u64)?
        .checked_next_multiple_of(align)?;
    Some(AlignedSpan {
        start,
        len: usize::try_from(end - start).ok()?,
        skip: (offset - start) as usize,
    })
}

/// Memory aligned to [`DIRECT_IO_ALIGN`], zeroed when allocated so it can be handed out as a
/// slice.
struct AlignedBuf {
    ptr: std::ptr::NonNull<u8>,
    cap: usize,
}

impl AlignedBuf {
    const fn empty() -> Self {
        Self {
            ptr: std::ptr::NonNull::dangling(),
            cap: 0,
        }
    }

    fn layout(cap: usize) -> std::alloc::Layout {
        std::alloc::Layout::from_size_align(cap, DIRECT_IO_ALIGN)
            .expect("a bounce buffer's size fits a Layout")
    }

    /// The first `len` bytes, growing the allocation if it is smaller. Contents are whatever the
    /// last read left: every caller overwrites what it then reads back.
    fn at_least(&mut self, len: usize) -> &mut [u8] {
        if self.cap < len {
            self.release();
            let layout = Self::layout(len);
            // SAFETY: `len > self.cap`, so the layout is not zero-sized.
            let raw = unsafe { std::alloc::alloc_zeroed(layout) };
            self.ptr = std::ptr::NonNull::new(raw)
                .unwrap_or_else(|| std::alloc::handle_alloc_error(layout));
            self.cap = len;
        }
        // SAFETY: `ptr` is valid for `cap >= len` initialized bytes (zeroed at allocation) and
        // uniquely borrowed through `&mut self`; with `len == 0` it is dangling but aligned.
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), len) }
    }

    fn release(&mut self) {
        if self.cap > 0 {
            // SAFETY: allocated by `at_least` with this same layout, and not freed since.
            unsafe { std::alloc::dealloc(self.ptr.as_ptr(), Self::layout(self.cap)) };
            self.ptr = std::ptr::NonNull::dangling();
            self.cap = 0;
        }
    }
}

impl Drop for AlignedBuf {
    fn drop(&mut self) {
        self.release();
    }
}

thread_local! {
    /// One bounce buffer per reading thread, reused across reads (see [`BOUNCE_KEEP`]).
    static BOUNCE: std::cell::RefCell<AlignedBuf> =
        const { std::cell::RefCell::new(AlignedBuf::empty()) };
}

/// Fill `dst` from `offset` using only reads a page-cache-bypassing descriptor accepts: `pread`
/// is called with a file offset, a length and a buffer address that are all multiples of
/// [`DIRECT_IO_ALIGN`].
///
/// The aligned superset of the range ([`aligned_span`]) is read into this thread's bounce buffer
/// and the wanted bytes copied out; a `dst` that is itself aligned, at an aligned offset and of an
/// aligned length, is read into directly with no copy.
///
/// `pread(buf, at)` is the positioned read — [`read_at`] on a descriptor from [`reopen_direct`],
/// or a test's stand-in. It may return short: the span's last block usually runs past the end of
/// the file, and that is fine as long as the wanted bytes arrived. Running out of file BEFORE
/// they did is `UnexpectedEof`, as in [`read_exact_at`]. `Interrupted` is retried.
pub fn read_exact_at_aligned(
    dst: &mut [u8],
    offset: u64,
    mut pread: impl FnMut(&mut [u8], u64) -> io::Result<usize>,
) -> io::Result<()> {
    if dst.is_empty() {
        return Ok(());
    }
    let want = dst.len();
    let span = aligned_span(offset, want).ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("read of {want} bytes at {offset} overflows the file offset"),
        )
    })?;
    if span.skip == 0 && span.len == want && (dst.as_ptr() as usize) % DIRECT_IO_ALIGN == 0 {
        return fill_aligned(dst, span.start, want, offset, want, &mut pread);
    }
    BOUNCE.with(|bounce| {
        let mut bounce = bounce.borrow_mut();
        let buf = bounce.at_least(span.len);
        let read = fill_aligned(buf, span.start, span.skip + want, offset, want, &mut pread);
        if read.is_ok() {
            dst.copy_from_slice(&buf[span.skip..span.skip + want]);
        }
        if span.len > BOUNCE_KEEP {
            bounce.release();
        }
        read
    })
}

/// Read into the aligned `buf` from the aligned offset `start` until at least `need` bytes have
/// arrived. `offset` and `want` are the caller's unaligned request, for the error message only.
fn fill_aligned(
    buf: &mut [u8],
    start: u64,
    need: usize,
    offset: u64,
    want: usize,
    pread: &mut impl FnMut(&mut [u8], u64) -> io::Result<usize>,
) -> io::Result<()> {
    let short = |done: usize| {
        io::Error::new(
            io::ErrorKind::UnexpectedEof,
            format!(
                "short read: wanted {want} bytes at {offset}, got {}",
                done.saturating_sub((offset - start) as usize)
            ),
        )
    };
    let mut done = 0usize;
    while done < need {
        // A read that stopped off a block boundary stopped at the end of the file: nothing else
        // makes a direct read do that, and continuing from there would be an unaligned request.
        if done % DIRECT_IO_ALIGN != 0 {
            return Err(short(done));
        }
        let rest = &mut buf[done..];
        debug_assert!(
            (start + done as u64) % DIRECT_IO_ALIGN as u64 == 0
                && rest.len() % DIRECT_IO_ALIGN == 0
                && (rest.as_ptr() as usize) % DIRECT_IO_ALIGN == 0,
            "an unaligned request reached a direct read"
        );
        match pread(rest, start + done as u64) {
            Ok(0) => return Err(short(done)),
            Ok(n) => done += n,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

/// Open `file` again for reads that bypass the page cache (`O_DIRECT`), as a descriptor of its
/// own onto the SAME file.
///
/// **Linux and Android**: opens `/proc/self/fd/N`, which resolves to the open file itself and not
/// to the path it was opened by, so — like [`reopen_for_reads`] — it cannot land on a file since
/// renamed into the old one's place; the device and inode are compared afterwards all the same. A
/// new open file description is the point: setting the flag on a `dup` would set it on the
/// original too. Every read through the result must be aligned — see [`read_exact_at_aligned`].
/// **Other targets**: an `Unsupported` error.
///
/// An error is not a broken file: a filesystem may refuse the flag (`EINVAL`), and `/proc` may
/// not be mounted or readable. The caller keeps reading through the descriptor it has.
pub fn reopen_direct(file: &File) -> io::Result<File> {
    #[cfg(any(target_os = "linux", target_os = "android"))]
    {
        use std::os::fd::AsRawFd;
        use std::os::unix::fs::{MetadataExt, OpenOptionsExt};

        let direct = File::options()
            .read(true)
            .custom_flags(libc::O_DIRECT)
            .open(format!("/proc/self/fd/{}", file.as_raw_fd()))?;
        let (was, now) = (file.metadata()?, direct.metadata()?);
        if (was.dev(), was.ino()) != (now.dev(), now.ino()) {
            return Err(io::Error::other(
                "reopening through /proc/self/fd reached a different file",
            ));
        }
        Ok(direct)
    }
    #[cfg(not(any(target_os = "linux", target_os = "android")))]
    {
        let _ = file;
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "O_DIRECT reads are only wired up on Linux and Android",
        ))
    }
}

/// Ask the OS to drop its cached pages of `[offset, offset + len)` of `file` — for a reader that
/// keeps its own copy of what it read and does not want the page cache holding a second one.
///
/// **Linux and Android**: `posix_fadvise(POSIX_FADV_DONTNEED)`. Advisory: only pages wholly
/// inside the range go, and none that is dirty, under writeback or mapped into a page table.
/// **Other targets**: an `Unsupported` error.
pub fn drop_page_cache(file: &File, offset: u64, len: u64) -> io::Result<()> {
    #[cfg(any(target_os = "linux", target_os = "android"))]
    {
        use std::os::fd::AsRawFd;

        let too_far = |_| io::Error::new(io::ErrorKind::InvalidInput, "range exceeds off_t");
        let offset = libc::off_t::try_from(offset).map_err(too_far)?;
        let len = libc::off_t::try_from(len).map_err(too_far)?;
        // SAFETY: the descriptor is open for the borrow of `file`, and the call takes no pointers.
        let rc = unsafe {
            libc::posix_fadvise(file.as_raw_fd(), offset, len, libc::POSIX_FADV_DONTNEED)
        };
        // Unlike most of libc this returns the error number itself rather than setting `errno`.
        if rc == 0 {
            Ok(())
        } else {
            Err(io::Error::from_raw_os_error(rc))
        }
    }
    #[cfg(not(any(target_os = "linux", target_os = "android")))]
    {
        let _ = (file, offset, len);
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "dropping cached pages is only wired up on Linux and Android",
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    /// A stand-in for a direct descriptor over `file`: refuses (panics on) any request a real one
    /// would answer `EINVAL` to, returns short at the end of the file, and hands back at most
    /// `max_per_call` bytes at a time. Records the buffer address of each call.
    fn strict_pread<'a>(
        file: &'a [u8],
        max_per_call: usize,
        seen: &'a mut Vec<usize>,
    ) -> impl FnMut(&mut [u8], u64) -> io::Result<usize> + 'a {
        move |buf, at| {
            assert_eq!(at % DIRECT_IO_ALIGN as u64, 0, "unaligned offset {at}");
            assert_eq!(buf.len() % DIRECT_IO_ALIGN, 0, "unaligned length");
            assert_eq!(
                buf.as_ptr() as usize % DIRECT_IO_ALIGN,
                0,
                "unaligned buffer"
            );
            seen.push(buf.as_ptr() as usize);
            let at = (at as usize).min(file.len());
            let n = buf.len().min(max_per_call).min(file.len() - at);
            buf[..n].copy_from_slice(&file[at..at + n]);
            Ok(n)
        }
    }

    /// Bytes that differ at every offset a wrong `skip` could confuse (period 251, not 256).
    fn patterned(n: usize) -> Vec<u8> {
        (0..n).map(|i| (i % 251) as u8).collect()
    }

    #[test]
    fn the_aligned_span_is_the_smallest_block_range_covering_the_read() {
        let span = |offset, len| {
            let s = aligned_span(offset, len).expect("no overflow");
            (s.start, s.len, s.skip)
        };
        // Unaligned at both ends, inside one block.
        assert_eq!(span(4100, 10), (4096, 4096, 4));
        // Unaligned at both ends, crossing blocks: [8191, 12290) needs blocks 1..=3.
        assert_eq!(span(8191, 4099), (4096, 12288, 4095));
        // Already aligned: the span is the read itself, nothing added.
        assert_eq!(span(8192, 8192), (8192, 8192, 0));
        // Aligned start with a ragged end; ragged start with an aligned end.
        assert_eq!(span(0, 1), (0, 4096, 0));
        assert_eq!(span(4097, 4095), (4096, 4096, 1));
        // Past 4 GiB, where a 32-bit intermediate would wrap.
        assert_eq!(span((5 << 30) + 7, 3_300_000), (5 << 30, 3_301_376, 7));
        assert_eq!(aligned_span(u64::MAX - 10, 100), None);
    }

    #[test]
    fn an_unaligned_read_is_served_from_aligned_requests() {
        let file = patterned(64 * 1024 + 123);
        let mut seen = Vec::new();
        for (offset, len) in [
            (4100usize, 10usize),
            (8191, 4099),
            (1, 40_000),
            (0, 1),
            (12288, 5000),
        ] {
            let mut dst = vec![0u8; len];
            let pread = strict_pread(&file, usize::MAX, &mut seen);
            read_exact_at_aligned(&mut dst, offset as u64, pread)
                .unwrap_or_else(|e| panic!("{offset}+{len}: {e}"));
            assert_eq!(dst, file[offset..offset + len], "{offset}+{len}");
        }
    }

    /// The last block of a file is short, so the aligned span runs past the end and the read
    /// comes back short — which is a success when the wanted bytes are all there.
    #[test]
    fn a_read_ending_in_the_files_last_partial_block_succeeds() {
        let file = patterned(3 * 4096 + 123);
        let mut seen = Vec::new();
        // Up to the very last byte, and a range wholly inside the partial block.
        for (offset, len) in [(4000usize, file.len() - 4000), (3 * 4096 + 100, 23)] {
            let mut dst = vec![0u8; len];
            let pread = strict_pread(&file, usize::MAX, &mut seen);
            read_exact_at_aligned(&mut dst, offset as u64, pread)
                .unwrap_or_else(|e| panic!("{offset}+{len}: {e}"));
            assert_eq!(dst, file[offset..]);
        }
    }

    /// One byte more than the file holds must fail, not return a buffer whose tail was never read.
    #[test]
    fn a_read_past_the_end_is_an_error_on_the_aligned_path_too() {
        let file = patterned(3 * 4096 + 123);
        let mut seen = Vec::new();
        let mut dst = vec![0u8; 200];
        let pread = strict_pread(&file, usize::MAX, &mut seen);
        let err = read_exact_at_aligned(&mut dst, (file.len() - 199) as u64, pread)
            .expect_err("must not succeed past EOF");
        assert_eq!(err.kind(), io::ErrorKind::UnexpectedEof);
        assert!(err.to_string().contains("got 199"), "unexpected: {err}");
        // ...and so must a read that starts beyond the end.
        let pread = strict_pread(&file, usize::MAX, &mut seen);
        let err = read_exact_at_aligned(&mut dst, 4 * 4096, pread)
            .expect_err("must not succeed beyond EOF");
        assert_eq!(err.kind(), io::ErrorKind::UnexpectedEof);
    }

    /// Short reads mid-file (whole blocks, as a direct descriptor gives them) and an interrupted
    /// call are both continued, each continuation still aligned.
    #[test]
    fn short_and_interrupted_reads_are_continued() {
        let file = patterned(10 * 4096);
        let mut seen = Vec::new();
        let mut inner = strict_pread(&file, 4096, &mut seen);
        let mut interrupt = false;
        let mut dst = vec![0u8; 20_000];
        read_exact_at_aligned(&mut dst, 5000, |buf, at| {
            interrupt = !interrupt;
            if interrupt {
                return Err(io::Error::from(io::ErrorKind::Interrupted));
            }
            inner(buf, at)
        })
        .expect("read");
        drop(inner);
        assert_eq!(dst, file[5000..25_000]);
        // [5000, 25000) lies in blocks 1..=6, one block per call.
        assert_eq!(seen.len(), 6, "expected one call per block");
    }

    /// An aligned destination at an aligned offset and length is read into directly: the reader
    /// is handed the caller's own memory, not the bounce buffer.
    #[test]
    fn an_aligned_read_goes_straight_into_the_destination() {
        let file = patterned(8 * 4096);
        let mut backing = vec![0u8; 3 * 4096];
        let pad = backing.as_ptr().align_offset(DIRECT_IO_ALIGN);
        let dst = &mut backing[pad..pad + 2 * 4096];
        let dst_addr = dst.as_ptr() as usize;
        let mut seen = Vec::new();
        read_exact_at_aligned(dst, 4096, strict_pread(&file, usize::MAX, &mut seen)).expect("read");
        assert_eq!(dst, &file[4096..3 * 4096]);
        assert_eq!(seen, vec![dst_addr], "the read must not have been bounced");

        // The same destination at an unaligned offset has to bounce.
        let mut seen = Vec::new();
        read_exact_at_aligned(dst, 4097, strict_pread(&file, usize::MAX, &mut seen)).expect("read");
        assert_eq!(dst, &file[4097..4097 + 2 * 4096]);
        assert!(!seen.contains(&dst_addr), "an unaligned read went direct");
    }

    /// An error from the read itself comes back as it is — the caller decides what an `EINVAL`
    /// means — and leaves the destination untouched.
    #[test]
    fn a_failing_aligned_read_reports_the_readers_error() {
        let mut dst = vec![0xAAu8; 100];
        let err = read_exact_at_aligned(&mut dst, 10, |_, _| {
            Err(io::Error::from(io::ErrorKind::InvalidInput))
        })
        .expect_err("must fail");
        assert_eq!(err.kind(), io::ErrorKind::InvalidInput);
        assert_eq!(dst, vec![0xAAu8; 100]);
    }

    /// A bounce buffer larger than the keep limit is given back once its read is done, and the
    /// next (small) read still works on a fresh one.
    #[test]
    fn a_large_bounce_buffer_is_not_kept() {
        let file = patterned(BOUNCE_KEEP + 3 * 4096);
        let mut seen = Vec::new();
        let mut dst = vec![0u8; BOUNCE_KEEP + 100];
        read_exact_at_aligned(&mut dst, 5, strict_pread(&file, usize::MAX, &mut seen))
            .expect("big read");
        assert_eq!(dst, file[5..BOUNCE_KEEP + 105]);
        assert_eq!(
            BOUNCE.with(|b| b.borrow().cap),
            0,
            "the big buffer was kept"
        );
        let mut small = vec![0u8; 100];
        read_exact_at_aligned(&mut small, 5, strict_pread(&file, usize::MAX, &mut seen))
            .expect("small read");
        assert_eq!(small, file[5..105]);
        assert_eq!(BOUNCE.with(|b| b.borrow().cap), 4096);
    }

    /// Wherever the direct descriptor can be opened at all it must read the same file, through
    /// the aligned path, at an offset and length nobody aligned for it. Where it cannot (a
    /// filesystem refusing the flag, such as tmpfs on older kernels) there is nothing to check:
    /// the caller falls back.
    #[cfg(any(target_os = "linux", target_os = "android"))]
    #[test]
    fn a_direct_descriptor_reads_the_same_bytes() {
        let bytes = patterned(5 * 4096 + 321);
        let (_d, path) = scratch(&bytes);
        let f = File::open(&path).expect("open");
        drop_page_cache(&f, 0, bytes.len() as u64).expect("fadvise");
        let Ok(direct) = reopen_direct(&f) else {
            return;
        };
        let mut dst = vec![0u8; bytes.len() - 4001];
        match read_exact_at_aligned(&mut dst, 4001, |buf, at| read_at(&direct, buf, at)) {
            Ok(()) => assert_eq!(dst, bytes[4001..]),
            Err(e) => assert_eq!(e.kind(), io::ErrorKind::InvalidInput, "unexpected: {e}"),
        }
    }

    #[cfg(not(any(target_os = "linux", target_os = "android")))]
    #[test]
    fn direct_reads_are_unsupported_off_linux() {
        let (_d, path) = scratch(b"0123456789");
        let f = File::open(&path).expect("open");
        assert_eq!(
            reopen_direct(&f).expect_err("no O_DIRECT here").kind(),
            io::ErrorKind::Unsupported
        );
        assert_eq!(
            drop_page_cache(&f, 0, 10)
                .expect_err("no fadvise here")
                .kind(),
            io::ErrorKind::Unsupported
        );
    }

    fn scratch(contents: &[u8]) -> (tempfile::TempDir, std::path::PathBuf) {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("f.bin");
        let mut f = File::create(&path).expect("create");
        f.write_all(contents).expect("write");
        (dir, path)
    }

    #[test]
    fn a_positioned_read_starts_where_it_is_told() {
        let (_d, path) = scratch(b"0123456789");
        let f = File::open(&path).expect("open");
        let mut buf = [0u8; 4];
        read_exact_at(&f, &mut buf, 3).expect("read at 3");
        assert_eq!(&buf, b"3456");
        // ...and does not move a cursor: the same call twice gives the same bytes.
        let mut again = [0u8; 4];
        read_exact_at(&f, &mut again, 3).expect("read at 3 again");
        assert_eq!(buf, again);
    }

    /// Running off the end must be an error. A version that returned `Ok` with a short buffer
    /// would pass the test above unchanged.
    #[test]
    fn reading_past_the_end_is_an_error() {
        let (_d, path) = scratch(b"0123456789");
        let f = File::open(&path).expect("open");
        let mut buf = [0u8; 8];
        let err = read_exact_at(&f, &mut buf, 6).expect_err("must not succeed past EOF");
        assert_eq!(err.kind(), io::ErrorKind::UnexpectedEof);
    }

    /// A reopened handle reads the same file, and stays open on its own: closing the original
    /// must not close it (a handle that shared the original's lifetime would fail here).
    #[test]
    fn a_reopened_file_reads_the_same_bytes_after_the_original_closes() {
        let (_d, path) = scratch(b"0123456789");
        let f = File::open(&path).expect("open");
        let again = reopen_for_reads(&f).expect("reopen");
        drop(f);
        let mut buf = [0u8; 4];
        read_exact_at(&again, &mut buf, 5).expect("read the reopened handle");
        assert_eq!(&buf, b"5678");
    }

    #[test]
    fn a_positioned_write_lands_at_its_offset() {
        let (_d, path) = scratch(b"0123456789");
        let f = File::options().write(true).open(&path).expect("open rw");
        write_all_at(&f, b"abc", 4).expect("write at 4");
        drop(f);
        assert_eq!(std::fs::read(&path).expect("read back"), b"0123abc789");
    }

    /// Writing beyond the current end extends the file rather than failing or wrapping.
    #[test]
    fn a_positioned_write_past_the_end_extends() {
        let (_d, path) = scratch(b"ab");
        let f = File::options().write(true).open(&path).expect("open rw");
        write_all_at(&f, b"z", 4).expect("write at 4");
        drop(f);
        let got = std::fs::read(&path).expect("read back");
        assert_eq!(got.len(), 5, "file must have grown: {got:?}");
        assert_eq!(&got[..2], b"ab");
        assert_eq!(got[4], b'z');
    }

    /// A write far past the end of a prepared file must not allocate the gap below it. Allocated
    /// size is the observable: without the preparation NTFS backs the whole gap with zeros.
    #[test]
    fn a_prepared_file_keeps_a_hole_below_a_late_write() {
        const GAP: u64 = 64 << 20;
        let (_d, path) = scratch(b"");
        let f = File::options().write(true).open(&path).expect("open rw");
        allow_out_of_order_writes(&f).expect("prepare");
        write_all_at(&f, b"tail", GAP).expect("write past the gap");
        f.sync_all().expect("sync");
        assert_eq!(f.metadata().expect("metadata").len(), GAP + 4);
        let on_disk = allocated_bytes(&path);
        assert!(
            on_disk < GAP / 2,
            "the gap was allocated: {on_disk} bytes on disk"
        );
    }

    #[cfg(unix)]
    fn allocated_bytes(path: &std::path::Path) -> u64 {
        use std::os::unix::fs::MetadataExt;
        std::fs::metadata(path).expect("metadata").blocks() * 512
    }

    #[cfg(windows)]
    fn allocated_bytes(path: &std::path::Path) -> u64 {
        use windows::core::HSTRING;
        use windows::Win32::Storage::FileSystem::GetCompressedFileSizeW;

        let mut high = 0u32;
        // SAFETY: the path is a NUL-terminated wide string owned by this frame, and `high`
        // outlives the call.
        let low = unsafe { GetCompressedFileSizeW(&HSTRING::from(path), Some(&mut high)) };
        (u64::from(high) << 32) | u64::from(low)
    }
}
