//! Inherited systemd listeners: one TCP port or one filesystem Unix-domain socket.
//!
//! Linux is the only platform that imports `LISTEN_FDS`. Elsewhere, a `LISTEN_PID` that names
//! this process is an error — "not supported" must not arrive as "no listener". An unset or
//! foreign `LISTEN_PID` is "no listener" on every platform, which is how a process that was not
//! socket-activated starts.

#[cfg(unix)]
use std::os::unix::net::UnixListener;
use std::{io, net::TcpListener};

/// The single listening socket systemd passed in.
///
/// Non-exhaustive: a later platform can add a variant without a breaking match in every caller.
/// The Unix variant exists only on Unix.
#[derive(Debug)]
#[non_exhaustive]
pub enum ActivatedListener {
    /// An IPv4 or IPv6 TCP listener.
    Tcp(TcpListener),
    /// A filesystem Unix-domain stream listener. Abstract-namespace sockets are refused before
    /// this variant is constructed: they have no filesystem permissions.
    #[cfg(unix)]
    Unix(UnixListener),
}

/// Duplicate a file descriptor without taking ownership of the original.
pub fn dup2(raw: std::os::unix::io::RawFd, target: std::os::unix::io::RawFd) -> libc::c_int {
    unsafe { libc::dup2(raw, target) }
}

/// Duplicate systemd's sole inherited listener on Linux.
///
/// # Errors
///
/// `LISTEN_PID` names this process but the listener is missing, not exactly one fd, the wrong
/// kind of socket, an abstract Unix socket, or — off Linux — socket activation is unsupported.
pub fn activated_listener() -> io::Result<Option<ActivatedListener>> {
    platform::activated_listener()
}

enum PidClass {
    Absent,
    Foreign,
    ThisProcess,
}

fn invalid(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message)
}

fn optional_var(
    result: Result<String, std::env::VarError>,
    what: &str,
) -> io::Result<Option<String>> {
    match result {
        Ok(value) => Ok(Some(value)),
        Err(std::env::VarError::NotPresent) => Ok(None),
        Err(std::env::VarError::NotUnicode(_)) => Err(invalid(&format!("invalid systemd {what}"))),
    }
}

/// `LISTEN_PID` relative to `current`. A non-numeric pid is an error: systemd wrote it, so a
/// garbage value is a broken activation, not "no listener".
fn classify_pid(pid: Option<&str>, current: u32) -> io::Result<PidClass> {
    let Some(pid) = pid else {
        return Ok(PidClass::Absent);
    };
    let pid = pid
        .parse::<u32>()
        .map_err(|_| invalid("invalid systemd LISTEN_PID"))?;
    Ok(if pid == current {
        PidClass::ThisProcess
    } else {
        PidClass::Foreign
    })
}

#[cfg(not(target_os = "linux"))]
mod platform {
    use super::{ActivatedListener, PidClass, classify_pid, invalid, optional_var};
    use std::io;

    pub(super) fn activated_listener() -> io::Result<Option<ActivatedListener>> {
        // Literal names, so the env-read guard sees them. Off Linux the fds are never imported.
        let pid = optional_var(std::env::var("LISTEN_PID"), "LISTEN_PID")?;
        let _fds = optional_var(std::env::var("LISTEN_FDS"), "LISTEN_FDS")?;
        let _pidfd = optional_var(std::env::var("LISTEN_PIDFDID"), "LISTEN_PIDFDID")?;
        match classify_pid(pid.as_deref(), std::process::id())? {
            PidClass::ThisProcess => Err(invalid(
                "systemd socket activation is only supported on Linux",
            )),
            PidClass::Absent | PidClass::Foreign => Ok(None),
        }
    }
}

#[cfg(target_os = "linux")]
mod platform {
    use super::{ActivatedListener, PidClass, classify_pid, invalid, optional_var};
    use std::{
        io,
        os::{
            fd::{AsRawFd, FromRawFd, OwnedFd, RawFd},
            unix::{
                fs::MetadataExt,
                net::{SocketAddr, UnixListener},
            },
        },
    };

    fn activation_fds(fds: Option<&str>) -> io::Result<bool> {
        let fds = fds
            .ok_or_else(|| invalid("systemd LISTEN_FDS is missing"))?
            .parse::<u32>()
            .map_err(|_| invalid("invalid systemd LISTEN_FDS"))?;
        match fds {
            0 => Ok(false),
            1 => Ok(true),
            _ => Err(invalid("infr requires exactly one systemd listener")),
        }
    }

    fn socket_option(fd: RawFd, option: libc::c_int) -> io::Result<libc::c_int> {
        let mut value: libc::c_int = 0;
        let mut len = std::mem::size_of_val(&value) as libc::socklen_t;
        // SAFETY: `value` and `len` are live writable outputs of the sizes passed to getsockopt.
        let result = unsafe {
            libc::getsockopt(
                fd,
                libc::SOL_SOCKET,
                option,
                (&mut value as *mut libc::c_int).cast(),
                &mut len,
            )
        };
        if result < 0 {
            return Err(io::Error::last_os_error());
        }
        if len as usize != std::mem::size_of_val(&value) {
            return Err(invalid("unexpected systemd socket option size"));
        }
        Ok(value)
    }

    /// A filesystem path. Abstract (`sun_path` starting with NUL) and unnamed sockets report
    /// `None`, and both are refused: nothing on the filesystem can mode-restrict them.
    fn filesystem_path(addr: &SocketAddr) -> io::Result<()> {
        if addr.as_pathname().is_some() {
            Ok(())
        } else {
            Err(invalid(
                "abstract or unnamed systemd unix sockets are refused; they have no filesystem permissions",
            ))
        }
    }

    fn duplicate_listener(fd: RawFd) -> io::Result<ActivatedListener> {
        // SAFETY: `F_DUPFD_CLOEXEC` allocates a new descriptor. It does not take ownership of `fd`.
        let duplicate = unsafe { libc::fcntl(fd, libc::F_DUPFD_CLOEXEC, 3) };
        if duplicate < 0 {
            return Err(io::Error::last_os_error());
        }
        // SAFETY: `duplicate` is a fresh descriptor owned only by this call, and it is not used again.
        let owned = unsafe { OwnedFd::from_raw_fd(duplicate) };
        let fd = owned.as_raw_fd();
        let domain = socket_option(fd, libc::SO_DOMAIN)?;
        let protocol = socket_option(fd, libc::SO_PROTOCOL)?;
        if socket_option(fd, libc::SO_TYPE)? != libc::SOCK_STREAM
            || socket_option(fd, libc::SO_ACCEPTCONN)? == 0
        {
            return Err(invalid("systemd fd 3 is not a listening stream socket"));
        }
        match (domain, protocol) {
            (libc::AF_INET | libc::AF_INET6, libc::IPPROTO_TCP) => {
                let listener = std::net::TcpListener::from(owned);
                listener.set_nonblocking(true)?;
                Ok(ActivatedListener::Tcp(listener))
            }
            (libc::AF_UNIX, 0) => {
                let listener = UnixListener::from(owned);
                listener.set_nonblocking(true)?;
                filesystem_path(&listener.local_addr()?)?;
                Ok(ActivatedListener::Unix(listener))
            }
            _ => Err(invalid(
                "systemd fd 3 is not a listening TCP or Unix stream socket",
            )),
        }
    }

    fn check_pidfd_identity(value: &str) -> io::Result<()> {
        let expected = value
            .parse::<u64>()
            .map_err(|_| invalid("invalid systemd LISTEN_PIDFDID"))?;
        // SAFETY: `pidfd_open` of our own pid allocates a new descriptor. The flags argument is 0.
        let fd = unsafe { libc::syscall(libc::SYS_pidfd_open, std::process::id(), 0) };
        if fd < 0 {
            return Err(io::Error::last_os_error());
        }
        // SAFETY: a non-negative `pidfd_open` result is a fresh descriptor owned only by this call.
        let fd = unsafe { OwnedFd::from_raw_fd(fd as RawFd) };
        if std::fs::File::from(fd).metadata()?.ino() != expected {
            return Err(invalid(
                "systemd LISTEN_PIDFDID does not identify this process",
            ));
        }
        Ok(())
    }

    pub(super) fn activated_listener() -> io::Result<Option<ActivatedListener>> {
        // Literals, not a helper argument: the env-read guard only sees string literals.
        let pid = optional_var(std::env::var("LISTEN_PID"), "LISTEN_PID")?;
        let fds = optional_var(std::env::var("LISTEN_FDS"), "LISTEN_FDS")?;
        let pidfd = optional_var(std::env::var("LISTEN_PIDFDID"), "LISTEN_PIDFDID")?;
        if !matches!(
            classify_pid(pid.as_deref(), std::process::id())?,
            PidClass::ThisProcess
        ) {
            return Ok(None);
        }
        if !activation_fds(fds.as_deref())? {
            return Ok(None);
        }
        if let Some(identity) = pidfd {
            check_pidfd_identity(&identity)?;
        }
        // SAFETY: `F_GETFD` reads descriptor flags. It does not allocate or close fd 3.
        let flags = unsafe { libc::fcntl(3, libc::F_GETFD) };
        if flags < 0 {
            return Err(io::Error::last_os_error());
        }
        // SAFETY: `F_SETFD` replaces the flags of fd 3 with the value we just read, plus cloexec,
        // so the inherited socket is not leaked across a later exec. It does not close the fd.
        if unsafe { libc::fcntl(3, libc::F_SETFD, flags | libc::FD_CLOEXEC) } < 0 {
            return Err(io::Error::last_os_error());
        }
        duplicate_listener(3).map(Some)
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use std::{
            net::{TcpStream, UdpSocket},
            os::unix::net::{UnixDatagram, UnixStream},
        };

        fn expect_tcp(listener: ActivatedListener) -> std::net::TcpListener {
            match listener {
                ActivatedListener::Tcp(listener) => listener,
                other => panic!("expected a TCP listener, got {other:?}"),
            }
        }

        #[test]
        fn one_fd_is_required_once_this_process_is_addressed() {
            assert!(!activation_fds(Some("0")).unwrap());
            assert!(activation_fds(Some("1")).unwrap());
            for fds in [None, Some("bad"), Some("2"), Some("-1")] {
                assert!(activation_fds(fds).is_err(), "{fds:?}");
            }
        }

        #[test]
        fn duplicates_a_tcp_listener_without_closing_the_original() {
            let original = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
            let listener = expect_tcp(duplicate_listener(original.as_raw_fd()).unwrap());
            assert_eq!(
                listener.local_addr().unwrap(),
                original.local_addr().unwrap()
            );
            assert_ne!(listener.as_raw_fd(), original.as_raw_fd());
            // SAFETY: both calls read flags of descriptors this test still owns.
            unsafe {
                assert_ne!(
                    libc::fcntl(listener.as_raw_fd(), libc::F_GETFD) & libc::FD_CLOEXEC,
                    0
                );
                assert_ne!(
                    libc::fcntl(listener.as_raw_fd(), libc::F_GETFL) & libc::O_NONBLOCK,
                    0
                );
            }
            drop(listener);
            assert!(original.local_addr().is_ok());
        }

        #[test]
        fn duplicates_a_filesystem_unix_listener() {
            let dir = tempfile::tempdir().unwrap();
            let original = UnixListener::bind(dir.path().join("socket")).unwrap();
            let ActivatedListener::Unix(listener) =
                duplicate_listener(original.as_raw_fd()).unwrap()
            else {
                panic!("expected a Unix listener");
            };
            assert_eq!(
                listener.local_addr().unwrap().as_pathname(),
                original.local_addr().unwrap().as_pathname()
            );
            assert_ne!(listener.as_raw_fd(), original.as_raw_fd());
            drop(listener);
            assert!(original.local_addr().is_ok());
        }

        #[test]
        fn rejects_an_abstract_unix_listener() {
            // SAFETY: `SOCK_CLOEXEC` so a failed assertion cannot leak the fd. No other flags.
            let fd =
                unsafe { libc::socket(libc::AF_UNIX, libc::SOCK_STREAM | libc::SOCK_CLOEXEC, 0) };
            assert!(fd >= 0, "{}", io::Error::last_os_error());
            // SAFETY: `fd` is a fresh socket owned only by this call.
            let owned = unsafe { OwnedFd::from_raw_fd(fd) };
            let name = format!("infr-abs-{}", std::process::id());
            let mut addr: libc::sockaddr_un = unsafe { std::mem::zeroed() };
            addr.sun_family = libc::AF_UNIX as libc::sa_family_t;
            addr.sun_path[0] = 0;
            for (i, byte) in name.bytes().enumerate() {
                addr.sun_path[i + 1] = byte as libc::c_char;
            }
            let len =
                (std::mem::size_of::<libc::sa_family_t>() + 1 + name.len()) as libc::socklen_t;
            // SAFETY: `addr` is a live `sockaddr_un` and `len` covers the family plus the abstract
            // name, including its leading NUL. `owned` is the socket created above.
            let bound = unsafe {
                libc::bind(
                    owned.as_raw_fd(),
                    (&addr as *const libc::sockaddr_un).cast(),
                    len,
                )
            };
            assert_eq!(bound, 0, "{}", io::Error::last_os_error());
            // SAFETY: `owned` is the bound socket; a backlog of 1 is only so accept would be legal.
            assert_eq!(unsafe { libc::listen(owned.as_raw_fd(), 1) }, 0);
            let err = duplicate_listener(owned.as_raw_fd()).unwrap_err();
            assert!(err.to_string().contains("abstract"), "{err}");
        }

        #[test]
        fn accepts_ipv6_when_the_host_has_it() {
            let Ok(original) = std::net::TcpListener::bind("[::1]:0") else {
                return;
            };
            assert_eq!(
                expect_tcp(duplicate_listener(original.as_raw_fd()).unwrap())
                    .local_addr()
                    .unwrap(),
                original.local_addr().unwrap()
            );
        }

        #[test]
        fn rejects_non_listeners_without_closing_them() {
            let file = tempfile::tempfile().unwrap();
            let udp = UdpSocket::bind("127.0.0.1:0").unwrap();
            let dir = tempfile::tempdir().unwrap();
            let datagram = UnixDatagram::bind(dir.path().join("datagram")).unwrap();
            let (unix_stream, _peer) = UnixStream::pair().unwrap();
            let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
            let stream = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
            for fd in [
                file.as_raw_fd(),
                udp.as_raw_fd(),
                datagram.as_raw_fd(),
                unix_stream.as_raw_fd(),
                stream.as_raw_fd(),
                -1,
            ] {
                assert!(duplicate_listener(fd).is_err());
            }
            assert!(file.metadata().is_ok());
            assert!(udp.local_addr().is_ok());
            assert!(datagram.local_addr().is_ok());
            assert!(unix_stream.peer_addr().is_ok());
            assert!(stream.peer_addr().is_ok());
        }

        #[test]
        fn a_pidfd_id_that_is_not_ours_is_rejected() {
            assert!(check_pidfd_identity("bad").is_err());
            assert!(check_pidfd_identity("0").is_err());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn listen_pid_names_this_process_or_nobody() {
        assert!(matches!(classify_pid(None, 42).unwrap(), PidClass::Absent));
        assert!(matches!(
            classify_pid(Some("7"), 42).unwrap(),
            PidClass::Foreign
        ));
        assert!(matches!(
            classify_pid(Some("42"), 42).unwrap(),
            PidClass::ThisProcess
        ));
        assert!(classify_pid(Some("bad"), 42).is_err());
        assert!(classify_pid(Some("-1"), 42).is_err());
    }
}
