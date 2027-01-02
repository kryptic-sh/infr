//! What `--addr` and socket activation say to serve on.

use anyhow::Context as _;

/// The listener `infr serve` and `infr multi` serve on: the `--addr` this process binds, or the
/// listener systemd handed it (see `infr_plat::socket`). The CLI owns socket activation;
/// `infr_server::serve` keeps binding `addr` and does not read `LISTEN_*`, so an embedder that
/// called it is unchanged.
pub(super) enum Listen {
    Addr(std::net::SocketAddr),
    Inherited(infr_plat::socket::ActivatedListener),
}

impl Listen {
    /// The listener inherited from systemd, if this process was socket-activated; otherwise
    /// `addr`, the `--addr` the user asked for.
    pub(super) fn resolve(addr: &str) -> anyhow::Result<Self> {
        match inherited_listener()? {
            Some(listener) => Ok(Self::Inherited(listener)),
            None => Ok(Self::Addr(addr.parse().context("invalid --addr")?)),
        }
    }

    /// The address [`infr_server::check_serve_config`]'s exposure rule reads.
    pub(super) fn check_addr(&self) -> anyhow::Result<std::net::SocketAddr> {
        match self {
            Self::Addr(addr) => Ok(*addr),
            Self::Inherited(listener) => infr_server::activated_addr(listener),
        }
    }

    /// How a startup banner names this listener.
    pub(super) fn banner(&self) -> String {
        match self {
            Self::Addr(addr) => format!("http://{addr}"),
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
