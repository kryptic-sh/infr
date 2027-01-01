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

/// Take systemd's sole inherited listener on Linux: the descriptor on fd 3, taken over — duplicated
/// with `FD_CLOEXEC` and then closed here — so the process keeps one descriptor of its own.
///
/// `Ok(None)` when this process was not socket-activated: `LISTEN_PID` unset or naming another
/// process, `LISTEN_FDS` `0`, or `LISTEN_PIDFDID` naming another process's pidfd. Those are
/// `sd_listen_fds(3)`'s rules: someone else's activation is no listener, not an error.
///
/// # Errors
///
/// `LISTEN_PID` names this process but a variable is malformed, the listener is missing, not
/// exactly one fd, the wrong kind of socket, or an abstract Unix socket; a second call in the same
/// process, whose fd 3 the first one closed; or — off Linux — socket activation is unsupported.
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
        // Literal names, inline so a grep and infr-core's env-name scan find every read. Off
        // Linux the fds are never imported.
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
        sync::atomic::{AtomicBool, Ordering},
    };

    /// The descriptor systemd passes the first listening socket on: `LISTEN_FDS` counts from 3.
    const LISTEN_FD: RawFd = 3;

    /// Whether fd 3 was taken over already. [`activated_listener`] closes it as it takes it, so a
    /// second call would find whatever descriptor the process has put there since.
    static TAKEN: AtomicBool = AtomicBool::new(false);

    /// Record that the inherited descriptor is being taken, or refuse a second import.
    fn take_once() -> io::Result<()> {
        if TAKEN.swap(true, Ordering::SeqCst) {
            return Err(invalid("the systemd listener was already imported"));
        }
        Ok(())
    }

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

    /// The inode of a pidfd for this process: what `LISTEN_PIDFDID` names (systemd 259+).
    /// `Ok(None)` where the kernel has no `pidfd_open(2)` to ask with, which `sd_listen_fds(3)`
    /// skips the check for as well.
    fn own_pidfd_inode() -> io::Result<Option<u64>> {
        // SAFETY: `pidfd_open(2)` of our own pid allocates a new descriptor. The flags argument is 0.
        let raw = unsafe {
            libc::syscall(
                libc::SYS_pidfd_open,
                std::process::id() as libc::pid_t,
                0 as libc::c_uint,
            )
        };
        if raw < 0 {
            let err = io::Error::last_os_error();
            return match err.raw_os_error() {
                Some(libc::ENOSYS) => Ok(None),
                _ => Err(err),
            };
        }
        // SAFETY: a non-negative `pidfd_open` result is a fresh descriptor owned only by this call.
        let fd = unsafe { OwnedFd::from_raw_fd(raw as RawFd) };
        Ok(Some(std::fs::File::from(fd).metadata()?.ino()))
    }

    /// `fd`'s flags plus `FD_CLOEXEC`, so a child's `exec` cannot inherit the socket.
    fn set_cloexec(fd: RawFd) -> io::Result<()> {
        // SAFETY: `F_GETFD` reads descriptor flags. It does not allocate or close `fd`.
        let flags = unsafe { libc::fcntl(fd, libc::F_GETFD) };
        if flags < 0 {
            return Err(io::Error::last_os_error());
        }
        // SAFETY: `F_SETFD` replaces the flags of `fd` with the value just read, plus cloexec. It
        // does not close the fd.
        if unsafe { libc::fcntl(fd, libc::F_SETFD, flags | libc::FD_CLOEXEC) } < 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(())
    }

    /// Take the inherited descriptor over: duplicate it, then close it, so the process holds one
    /// descriptor of its own and fd 3 is free again.
    fn take_listener(fd: RawFd) -> io::Result<ActivatedListener> {
        set_cloexec(fd)?;
        let listener = duplicate_listener(fd)?;
        // SAFETY: the duplicate is a descriptor of its own, so closing the inherited one leaves the
        // socket open through it. `fd` is not used again.
        if unsafe { libc::close(fd) } < 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(listener)
    }

    pub(super) fn activated_listener() -> io::Result<Option<ActivatedListener>> {
        // Literal names, inline so a grep and infr-core's env-name scan find every read.
        let pid = optional_var(std::env::var("LISTEN_PID"), "LISTEN_PID")?;
        let fds = optional_var(std::env::var("LISTEN_FDS"), "LISTEN_FDS")?;
        let pidfd = optional_var(std::env::var("LISTEN_PIDFDID"), "LISTEN_PIDFDID")?;
        // The `LISTEN_*` variables stay in the environment on purpose: this workspace's production
        // code never mutates the environment (`crates/infr-core/tests/no_env_mutation.rs`), so
        // nothing unsets them the way `sd_listen_fds(1, …)` does. A child that inherits them sees a
        // `LISTEN_PID` that is not its own, and imports nothing.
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
            let expected = identity
                .parse::<u64>()
                .map_err(|_| invalid("invalid systemd LISTEN_PIDFDID"))?;
            if own_pidfd_inode()?.is_some_and(|own| own != expected) {
                return Ok(None);
            }
        }
        take_once()?;
        take_listener(LISTEN_FD).map(Some)
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use std::{
            net::{TcpStream, UdpSocket},
            os::{
                fd::IntoRawFd,
                unix::net::{UnixDatagram, UnixStream},
            },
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
            // SAFETY: `sockaddr_un` is a plain C struct, for which all zeroes is a valid value.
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

        /// Taking the inherited descriptor closes it: the process is left with the duplicate alone,
        /// which is the same listening socket, and the descriptor it took is free again.
        #[test]
        fn taking_the_inherited_listener_closes_the_descriptor_it_took() {
            let original = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
            let addr = original.local_addr().unwrap();
            let raw = original.into_raw_fd();
            let listener = expect_tcp(take_listener(raw).unwrap());
            assert_eq!(listener.local_addr().unwrap(), addr);
            assert_ne!(listener.as_raw_fd(), raw);
            // SAFETY: `take_listener` closed `raw`; `F_GETFD` only reads its flags, and reports EBADF
            // for a descriptor the process no longer holds.
            assert_eq!(unsafe { libc::fcntl(raw, libc::F_GETFD) }, -1);
            // The duplicate is the listener: a client reaches it.
            assert!(TcpStream::connect(addr).is_ok(), "{addr} answers");
        }

        /// The inherited descriptor is taken once: after the first import closed fd 3, a second
        /// would read a descriptor the process has put there since.
        #[test]
        fn the_inherited_listener_is_taken_once() {
            take_once().unwrap();
            let err = take_once().unwrap_err();
            assert!(err.to_string().contains("already imported"), "{err}");
        }

        /// Sets `LISTEN_*` for one case and puts the previous values back on drop. The variables are
        /// process-wide, so every env-driven case lives in the one test below.
        struct ListenEnv(Vec<(&'static str, Option<std::ffi::OsString>)>);

        impl ListenEnv {
            fn set(vars: &[(&'static str, Option<&str>)]) -> Self {
                let saved = vars
                    .iter()
                    .map(|(name, value)| {
                        let previous = std::env::var_os(name);
                        // SAFETY: this is the only test in the binary that touches these variables.
                        unsafe {
                            match value {
                                Some(value) => std::env::set_var(name, value),
                                None => std::env::remove_var(name),
                            }
                        }
                        (*name, previous)
                    })
                    .collect();
                Self(saved)
            }
        }

        impl Drop for ListenEnv {
            fn drop(&mut self) {
                for (name, previous) in self.0.drain(..) {
                    // SAFETY: undoes this test's own writes.
                    unsafe {
                        match previous {
                            Some(value) => std::env::set_var(name, value),
                            None => std::env::remove_var(name),
                        }
                    }
                }
            }
        }

        /// Another process's activation is no listener, not an error: a foreign `LISTEN_PID`, and a
        /// valid `LISTEN_PIDFDID` naming another process. `sd_listen_fds(3)` returns zero for both.
        #[test]
        fn another_processes_activation_is_no_listener() {
            let pid = std::process::id();
            let own_pid = pid.to_string();
            let foreign_pid = pid.wrapping_add(1).to_string();
            {
                let _env = ListenEnv::set(&[
                    ("LISTEN_PID", Some(&foreign_pid)),
                    ("LISTEN_FDS", Some("1")),
                    ("LISTEN_PIDFDID", None),
                ]);
                assert!(
                    activated_listener().unwrap().is_none(),
                    "foreign LISTEN_PID"
                );
            }
            // A pidfdid that is not a number is a broken activation, not "no listener".
            {
                let _env = ListenEnv::set(&[
                    ("LISTEN_PID", Some(&own_pid)),
                    ("LISTEN_FDS", Some("1")),
                    ("LISTEN_PIDFDID", Some("bad")),
                ]);
                let err = activated_listener().unwrap_err();
                assert!(err.to_string().contains("LISTEN_PIDFDID"), "{err}");
            }
            let Some(own) = own_pidfd_inode().unwrap() else {
                return;
            };
            let foreign_pidfd = own.wrapping_add(1).to_string();
            let _env = ListenEnv::set(&[
                ("LISTEN_PID", Some(&own_pid)),
                ("LISTEN_FDS", Some("1")),
                ("LISTEN_PIDFDID", Some(&foreign_pidfd)),
            ]);
            assert!(
                activated_listener().unwrap().is_none(),
                "another process's LISTEN_PIDFDID"
            );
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

    /// Off Linux, socket activation is unsupported: a `LISTEN_PID` naming this process says so
    /// instead of reporting "no listener". The variables are process-wide, and this is the one test
    /// in the binary that touches them.
    #[cfg(not(target_os = "linux"))]
    #[test]
    fn a_listen_pid_that_names_this_process_is_an_error() {
        // SAFETY: no other test in this binary reads or writes the `LISTEN_*` variables.
        unsafe {
            std::env::set_var("LISTEN_PID", std::process::id().to_string());
            std::env::set_var("LISTEN_FDS", "1");
            std::env::remove_var("LISTEN_PIDFDID");
        }
        let got = activated_listener();
        // SAFETY: undoes this test's own writes.
        unsafe {
            std::env::remove_var("LISTEN_PID");
            std::env::remove_var("LISTEN_FDS");
        }
        let err = got.expect_err("this platform cannot import a systemd listener");
        assert!(err.to_string().contains("only supported on Linux"), "{err}");
    }
}
