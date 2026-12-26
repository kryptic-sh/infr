//! Shared error/result types for the whole engine.

use thiserror::Error;

#[derive(Debug, Error)]
pub enum Error {
    #[error("backend: {0}")]
    Backend(String),
    /// A model file breaks its own format, or the files of one model disagree: a length or a range
    /// that does not hold, bad magic, invalid JSON, a missing or duplicate key.
    #[error("{0}")]
    Malformed(String),
    /// A model file changed while it was in use.
    #[error("{0}")]
    Changed(String),
    /// A lookup by a name the model has no tensor under.
    #[error("{0}")]
    NoTensor(String),
    #[error("model: {0}")]
    Model(String),
    #[error("unsupported: {0}")]
    Unsupported(String),
    /// The process-wide shutdown latch (`crate::shutdown`) was set — a `SIGINT`/`SIGTERM` arrived
    /// and the backend stopped issuing NEW GPU work at the next submit boundary. Work already
    /// submitted was drained before this was returned; the caller should unwind (NOT
    /// `process::exit`) so the device is destroyed properly.
    #[error("aborted: shutdown requested")]
    Aborted,
    /// Shown as the [`std::io::Error`] itself, whose text says what failed, and with its source,
    /// so that a chain reads each once.
    #[error(transparent)]
    Io(#[from] std::io::Error),
    #[error("{0}")]
    Other(String),
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl Error {
    /// Construct a backend error from anything Display: the one constructor every backend uses.
    pub fn backend(msg: impl std::fmt::Display) -> Self {
        Self::Backend(msg.to_string())
    }
}

/// Free-function form of [`Error::backend`], for the terse `be(msg)` shorthand of the backend
/// crates. Import it under the short name instead of
/// defining a wrapper: `use infr_core::error::backend as be;`. Same error variant, same text.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn backend(msg: impl std::fmt::Display) -> Error {
    Error::backend(msg)
}

pub type Result<T> = std::result::Result<T, Error>;

/// A request's own abort latch stopped its generation before there was anything to return: its
/// client hung up, or its deadline passed, during the prompt prefill. No fault. The process-wide
/// shutdown latch is [`Error::Aborted`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error("aborted: request cancelled during prompt prefill")]
pub struct RequestCancelled;

#[cfg(test)]
pub mod tests {
    use super::Error;

    /// `e` and each source under it, joined as a caller that prints the chain joins them.
    pub fn chain(e: &(dyn std::error::Error + 'static)) -> String {
        std::iter::successors(Some(e), |e| e.source())
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join(": ")
    }

    /// A caller that prints the whole chain reads what the system said once.
    #[test]
    fn the_chain_of_an_io_error_says_it_once() {
        let os = std::fs::File::open("").expect_err("no file has an empty name");
        let said = os.to_string();
        let err = Error::from(os);
        assert_eq!(err.to_string(), said);
        assert_eq!(chain(&err), said);
    }
}
