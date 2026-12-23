//! How a weight file is opened to be mapped.

use std::{fs::File, io, path::Path};

/// What Windows answers an open that the share modes of the two sides rule out, a value its ABI
/// fixes.
#[cfg(any(windows, test))]
pub const ERROR_SHARING_VIOLATION: i32 = 32;

/// Open a weight file to map it.
///
/// On Windows the handle shares reading and deleting and leaves out writing, so no program can open
/// the file for writing while the handle lives, and the open is refused while one already has it
/// open or mapped so. Deleting stays shared for the rename that replaces a model (`infr pull`).
/// `memmap2`'s mapping keeps a duplicate of the handle until it drops, so the refusal lasts as long
/// as any view of the mapping, a [`TensorBytes`](crate::TensorBytes) that outlives its model
/// included.
///
/// Elsewhere this is [`File::open`], which holds nobody off.
pub fn open_weights(path: &Path) -> io::Result<File> {
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        // Both values are fixed by the Windows ABI.
        const FILE_SHARE_READ: u32 = 0x1;
        const FILE_SHARE_DELETE: u32 = 0x4;
        std::fs::OpenOptions::new()
            .read(true)
            .share_mode(FILE_SHARE_READ | FILE_SHARE_DELETE)
            .open(path)
            .map_err(|e| {
                if e.raw_os_error() == Some(ERROR_SHARING_VIOLATION) {
                    io::Error::new(e.kind(), HeldElsewhere(e))
                } else {
                    e
                }
            })
    }
    #[cfg(not(windows))]
    {
        File::open(path)
    }
}

/// What a refused open means: the system's own message does not say what to do about it.
#[cfg(windows)]
#[derive(Debug, thiserror::Error)]
#[error(
    "another program has the file open or mapped for writing, or does not share it for reading"
)]
struct HeldElsewhere(#[source] io::Error);

#[cfg(test)]
#[path = "mapping_tests.rs"]
mod tests;
