//! What reading a model file can fail with.

use infr_core::blockio::FileStamp;
use std::{
    fs::File,
    path::{Path, PathBuf},
};

/// Why a model file could not be opened or read.
///
/// The message names the file once, in front, wherever one is known. The parsers that work on
/// bytes know no path and leave it `None`; whoever opened the file fills it in.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// Reading failed.
    #[error("{}: {source}", path.display())]
    Io {
        path: PathBuf,
        source: std::io::Error,
    },
    /// The file breaks its own format, or the files of one model disagree: get the file again.
    #[error("{}{what}", prefix(.path))]
    Malformed { path: Option<PathBuf>, what: String },
    /// Nothing is damaged, but infr cannot do what was asked: a well-formed file it does not read
    /// (use another file), or a request the tensor cannot answer, as the file range of one built at
    /// load.
    #[error("unsupported: {}{what}", prefix(.path))]
    Unsupported { path: Option<PathBuf>, what: String },
    /// A lookup by a name the model has no tensor under. Whether the tensor had to be there is
    /// the caller's verdict.
    #[error("{}tensor not found: '{name}'", prefix(.path))]
    NoTensor { path: Option<PathBuf>, name: String },
    /// The file changed while it was mapped.
    #[error("{}: {what}", path.display())]
    Changed { path: PathBuf, what: String },
    /// An error of `infr_core`'s block reader, which also stamps the files.
    #[error("{0}")]
    Blocks(#[source] infr_core::Error),
}

/// A [`std::result::Result`] with this crate's [`Error`].
pub type Result<T> = std::result::Result<T, Error>;

/// What precedes a message about the file at `path`.
fn prefix(path: &Option<PathBuf>) -> String {
    path.as_ref()
        .map_or_else(String::new, |p| format!("{}: ", p.display()))
}

impl Error {
    pub(crate) fn malformed(what: String) -> Self {
        Self::Malformed { path: None, what }
    }

    pub(crate) fn unsupported(what: String) -> Self {
        Self::Unsupported { path: None, what }
    }

    /// Makes an [`Error::Io`] of a failed operation on the file at `path`.
    pub(crate) fn io(path: &Path) -> impl FnOnce(std::io::Error) -> Self + '_ {
        move |source| Self::Io {
            path: path.to_path_buf(),
            source,
        }
    }

    /// Names `file` as the file the error is about, unless it already names one.
    pub(crate) fn at(mut self, file: &Path) -> Self {
        match &mut self {
            Self::Malformed { path, .. }
            | Self::Unsupported { path, .. }
            | Self::NoTensor { path, .. } => {
                path.get_or_insert_with(|| file.to_path_buf());
            }
            Self::Io { .. } | Self::Changed { .. } | Self::Blocks(_) => {}
        }
        self
    }

    /// An error from the file at `file`, shard `number` of the `count` a model is split into.
    pub(crate) fn in_shard(self, number: usize, count: u64, file: &Path) -> Self {
        let context = |what: String| format!("GGUF: shard {number} of {count}: {what}");
        let file = file.to_path_buf();
        match self {
            Self::Malformed { what, .. } => Self::Malformed {
                path: Some(file),
                what: context(what),
            },
            Self::Unsupported { what, .. } => Self::Unsupported {
                path: Some(file),
                what: context(what),
            },
            Self::Changed { what, .. } => Self::Changed {
                path: file,
                what: context(what),
            },
            // An I/O error keeps the operating system's own `source`: its path names the shard.
            e @ (Self::Io { .. } | Self::NoTensor { .. } | Self::Blocks(_)) => e.at(&file),
        }
    }
}

/// [`FileStamp::of`] the open `file` at `path`.
pub fn stamp_of(file: &File, path: &Path) -> Result<FileStamp> {
    FileStamp::of(file).map_err(|e| match e {
        infr_core::Error::Io(source) => Error::io(path)(source),
        other => Error::Blocks(other),
    })
}

/// For the code that works in `infr_core`'s errors, the [`WeightSource`](infr_core::WeightSource)
/// seam among it.
impl From<Error> for infr_core::Error {
    fn from(e: Error) -> Self {
        match e {
            Error::Blocks(inner) => inner,
            Error::Io { ref source, .. } => {
                let kind = source.kind();
                Self::Io(std::io::Error::new(kind, e))
            }
            // `infr_core`'s variant adds the "unsupported: " itself.
            Error::Unsupported { path, what } => {
                Self::Unsupported(format!("{}{what}", prefix(&path)))
            }
            Error::Malformed { .. } | Error::NoTensor { .. } | Error::Changed { .. } => {
                Self::Loader(e.to_string())
            }
        }
    }
}

#[cfg(test)]
mod tests;
