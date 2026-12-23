//! Why a `Config` did not resolve.

use std::path::PathBuf;

/// Anything that can stop a `Config` from resolving.
#[derive(Debug, thiserror::Error)]
pub enum ConfigError {
    /// The config file could not be read. The reason is the source, which the message leaves to
    /// the chain.
    #[error("config file {path} could not be read")]
    Io {
        /// The file we tried to read.
        path: PathBuf,
        /// The underlying I/O error.
        #[source]
        source: std::io::Error,
    },
    /// `--config <PATH>` named a file that does not exist. (An ABSENT default-location file is a
    /// no-op, never an error — only an explicitly-requested one is.)
    #[error("config file {0} does not exist")]
    Missing(PathBuf),
    /// The file is not valid TOML.
    #[error("config file {path}: {message}")]
    Toml {
        /// The file we tried to parse.
        path: PathBuf,
        /// The parser's message.
        message: String,
    },
    /// A KNOWN key was given a value that does not parse into its type, or (after the layers are
    /// merged) one outside its accepted range. Hard error in the file layer and in `--set`; the
    /// env layer reports its own parse failures as [`ConfigError::Env`].
    #[error("config `{path}`: {message}")]
    Value {
        /// The dotted config path.
        path: String,
        /// What was wrong with the value.
        message: String,
    },
    /// `--set` named a path that does not exist. Unlike the file layer (which warns and ignores),
    /// this is a HARD error: it was typed for this run, and ignoring it silently would give a
    /// wrong result with no second chance to notice.
    #[error("unknown config path `{path}`{}", .suggestion.as_ref().map_or_default(|s| format!(" — did you mean `{s}`?")))]
    UnknownPath {
        /// The path the user typed.
        path: String,
        /// The nearest known path, if one is close enough.
        suggestion: Option<String>,
    },
    /// The same `--set` path was given twice. Not a silent last-wins.
    #[error("`--set {path}=` given more than once")]
    DuplicateSet {
        /// The repeated path.
        path: String,
    },
    /// An environment variable held a value the engine rejects: a number, size or MiB count that
    /// does not parse, a bad device list, `INFR_SUBMIT_DISPATCHES`, `INFR_TUNE` and the other keys
    /// `manifest::BadValue::Error` marks; or a value of any variable infr reads that is not UTF-8.
    #[error("{key}: {message}")]
    Env {
        /// The `INFR_*` variable.
        key: &'static str,
        /// Why it was rejected.
        message: String,
    },
}
