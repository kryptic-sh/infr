//! What `--addr` and socket activation say to serve on.

use anyhow::Context as _;

/// The listener `infr serve` and `infr multi` serve on: the `--addr` this process binds, or the
/// listener systemd handed it (see `infr_plat::socket`). The CLI owns socket activation and the
/// Unix socket; `infr_server::serve` keeps binding `addr` and does not read `LISTEN_*`, so an
/// embedder that called it is unchanged.
pub(super) enum Listen {
    Addr(std::net::SocketAddr),
    /// `--addr unix:/path`, not made yet (see [`Listen::open`]).
    #[cfg(unix)]
    Unix(std::path::PathBuf),
    Inherited(infr_plat::socket::ActivatedListener),
}

/// What a [`Listen`] is served as, once opened.
pub(super) enum Bound {
    /// For the server to bind.
    Addr(std::net::SocketAddr),
    /// For the server's `*_activated` entry points.
    Listener(infr_plat::socket::ActivatedListener),
}

/// Keeps what this process made for a [`Bound`]: dropping it removes the Unix socket's file.
#[must_use = "the socket file is removed when this is dropped"]
pub(super) struct SocketGuard {
    #[cfg(unix)]
    _file: Option<infr_plat::socket_file::SocketFile>,
}

impl Listen {
    /// The listener inherited from systemd, if this process was socket-activated; otherwise
    /// `addr`, the `--addr` the user asked for.
    pub(super) fn resolve(addr: &str) -> anyhow::Result<Self> {
        match inherited_listener()? {
            Some(listener) => Ok(Self::Inherited(listener)),
            None => match addr.strip_prefix("unix:") {
                Some(path) => Self::unix(path),
                None => Ok(Self::Addr(addr.parse().context("invalid --addr")?)),
            },
        }
    }

    #[cfg(unix)]
    fn unix(path: &str) -> anyhow::Result<Self> {
        let path = std::path::PathBuf::from(path);
        anyhow::ensure!(
            path.is_absolute(),
            "invalid --addr: `unix:` takes an absolute path, as in unix:/run/infr.sock"
        );
        // Before the models are loaded, not only when the socket is made after them.
        infr_plat::socket_file::check_bindable(&path)
            .with_context(|| format!("--addr unix:{}", path.display()))?;
        Ok(Self::Unix(path))
    }

    #[cfg(not(unix))]
    fn unix(_path: &str) -> anyhow::Result<Self> {
        anyhow::bail!("invalid --addr: a Unix socket needs Linux or macOS; give IP:PORT")
    }

    /// Make the Unix socket where that is what was asked for. Call it last before serving: a
    /// client that connects from here on waits to be answered.
    ///
    /// # Errors
    ///
    /// The socket cannot be made (see `infr_plat::socket_file::bind_owner_only`).
    pub(super) fn open(self) -> anyhow::Result<(Bound, SocketGuard)> {
        let bound = match self {
            Self::Addr(addr) => Bound::Addr(addr),
            Self::Inherited(listener) => Bound::Listener(listener),
            #[cfg(unix)]
            Self::Unix(path) => {
                let (listener, file) = infr_plat::socket_file::bind_owner_only(&path)
                    .with_context(|| format!("--addr unix:{}", path.display()))?;
                let listener = infr_plat::socket::ActivatedListener::Unix(listener);
                return Ok((Bound::Listener(listener), SocketGuard { _file: Some(file) }));
            }
        };
        let guard = SocketGuard {
            #[cfg(unix)]
            _file: None,
        };
        Ok((bound, guard))
    }

    /// The address [`infr_server::check_serve_config`]'s exposure rule reads.
    pub(super) fn check_addr(&self) -> anyhow::Result<std::net::SocketAddr> {
        match self {
            Self::Addr(addr) => Ok(*addr),
            #[cfg(unix)]
            Self::Unix(_) => Ok(infr_server::LOCAL_ONLY),
            Self::Inherited(listener) => infr_server::activated_addr(listener),
        }
    }

    /// How a startup banner names this listener.
    pub(super) fn banner(&self) -> String {
        match self {
            Self::Addr(addr) => format!("http://{addr}"),
            #[cfg(unix)]
            Self::Unix(path) => format!("unix:{}", path.display()),
            Self::Inherited(listener) => activated_where(listener),
        }
    }
}

/// The listener systemd handed this process, if any. `None` when this process was not
/// socket-activated. An error when the inherited socket is unusable, including on a platform
/// that cannot import one.
fn inherited_listener() -> anyhow::Result<Option<infr_plat::socket::ActivatedListener>> {
    infr_plat::socket::activated_listener().context("systemd socket activation")
}

/// A banner phrase for an inherited listener: the TCP address, or the Unix socket path.
fn activated_where(listener: &infr_plat::socket::ActivatedListener) -> String {
    use infr_plat::socket::ActivatedListener;
    match listener {
        ActivatedListener::Tcp(listener) => match listener.local_addr() {
            Ok(addr) => format!("systemd tcp {addr}"),
            Err(_) => "systemd tcp".to_string(),
        },
        #[cfg(unix)]
        ActivatedListener::Unix(listener) => listener
            .local_addr()
            .ok()
            .and_then(|addr| {
                addr.as_pathname()
                    .map(|path| format!("systemd unix {}", path.display()))
            })
            .unwrap_or_else(|| "systemd unix".to_string()),
        _ => "systemd socket".to_string(),
    }
}

#[cfg(test)]
#[path = "listen_tests.rs"]
mod tests;
