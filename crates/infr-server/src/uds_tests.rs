//! HTTP over a filesystem Unix socket, and the systemd activation launcher.

use std::{path::Path, sync::Arc};

use infr_core::config::Config;
use infr_plat::socket::ActivatedListener;
use tokio::io::{AsyncReadExt, AsyncWriteExt};

use crate::{AppState, serve_activated_state};

fn activated_unix(path: &Path) -> ActivatedListener {
    let listener = std::os::unix::net::UnixListener::bind(path).unwrap();
    listener.set_nonblocking(true).unwrap();
    ActivatedListener::Unix(listener)
}

async fn get(path: &Path, host: &str) -> String {
    let mut stream = tokio::net::UnixStream::connect(path).await.unwrap();
    stream
        .write_all(
            format!("GET /v1/models HTTP/1.1\r\nHost: {host}\r\nConnection: close\r\n\r\n")
                .as_bytes(),
        )
        .await
        .unwrap();
    let mut response = String::new();
    stream.read_to_string(&mut response).await.unwrap();
    response
}

/// A keyless Unix listener serves `Host: localhost` and refuses a rebinding name.
#[tokio::test]
async fn serves_http_over_a_unix_socket() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("infr.sock");
    let server = tokio::spawn(serve_activated_state(
        AppState::headless("m", Arc::new(Config::default())),
        activated_unix(&path),
    ));
    let response = get(&path, "localhost").await;
    assert!(response.starts_with("HTTP/1.1 200"), "{response}");
    let refused = get(&path, "evil.example").await;
    assert!(refused.starts_with("HTTP/1.1 403"), "{refused}");
    assert!(refused.contains("serve.allowed_hosts"), "{refused}");
    server.abort();
}

/// An explicit allow-list still applies on a Unix socket, including the loopback names.
#[tokio::test]
async fn an_allow_list_still_gates_a_unix_socket() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("infr.sock");
    let mut cfg = Config::default();
    cfg.serve.allowed_hosts = Some(vec!["llm.example".into()]);
    let server = tokio::spawn(serve_activated_state(
        AppState::headless("m", Arc::new(cfg)),
        activated_unix(&path),
    ));
    let allowed = get(&path, "llm.example").await;
    assert!(allowed.starts_with("HTTP/1.1 200"), "{allowed}");
    let loopback = get(&path, "localhost").await;
    assert!(loopback.starts_with("HTTP/1.1 200"), "{loopback}");
    let refused = get(&path, "evil.example").await;
    assert!(refused.starts_with("HTTP/1.1 403"), "{refused}");
    server.abort();
}

/// The address `check_serve_config`'s exposure rule reads for an inherited listener: a TCP
/// listener's bound address, and a loopback stand-in for a filesystem Unix socket — which has no
/// TCP address and no peer to ask (`getpeername` names no host). So a keyless non-loopback TCP
/// listener is refused, and a keyless filesystem Unix socket is not.
#[tokio::test]
async fn an_inherited_listeners_address_is_what_the_exposure_rule_reads() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("infr.sock");
    let unix = activated_unix(&path);
    let addr = crate::activated_addr(&unix).unwrap();
    assert!(addr.ip().is_loopback(), "{addr}");
    crate::check_serve_config(&Config::default(), addr).unwrap();

    let tcp = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let bound = tcp.local_addr().unwrap();
    tcp.set_nonblocking(true).unwrap();
    assert_eq!(
        crate::activated_addr(&ActivatedListener::Tcp(tcp)).unwrap(),
        bound
    );

    let exposed = std::net::TcpListener::bind("0.0.0.0:0").unwrap();
    let bound = exposed.local_addr().unwrap();
    exposed.set_nonblocking(true).unwrap();
    let addr = crate::activated_addr(&ActivatedListener::Tcp(exposed)).unwrap();
    assert_eq!(addr, bound);
    let err = crate::check_serve_config(&Config::default(), addr).unwrap_err();
    assert!(err.to_string().contains(&addr.to_string()), "{err}");
}

/// Launched by [`socket_activate`] and [`spawn_inheriting_tcp`] with `--ignored`. A blanket ignored
/// run has no address file and is not an activation, so it does not pretend to have served
/// anything.
#[cfg(target_os = "linux")]
#[ignore = "launched by the socket-activation tests, not by itself"]
#[tokio::test]
async fn socket_activation_child() {
    let mut args = std::env::args().skip_while(|arg| arg != "--");
    if args.next().is_none() {
        return;
    }
    let Some(note) = args.next() else {
        return;
    };
    let listener = infr_plat::socket::activated_listener()
        .expect("import the inherited listener")
        .expect("LISTEN_PID names this process");
    let line = match &listener {
        ActivatedListener::Tcp(listener) => listener.local_addr().unwrap().to_string(),
        ActivatedListener::Unix(listener) => listener
            .local_addr()
            .unwrap()
            .as_pathname()
            .expect("a filesystem socket")
            .display()
            .to_string(),
        _ => panic!("unsupported inherited listener"),
    };
    std::fs::write(&note, &line).unwrap();
    serve_activated_state(
        AppState::headless("m", Arc::new(Config::default())),
        listener,
    )
    .await
    .unwrap();
}

/// A child process killed and reaped when the test drops it, however the test ends.
#[cfg(target_os = "linux")]
struct ChildGuard(std::process::Child);

#[cfg(target_os = "linux")]
impl Drop for ChildGuard {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

/// `systemd-socket-activate`, or `None` when this host has none.
#[cfg(target_os = "linux")]
fn socket_activate_bin() -> Option<std::path::PathBuf> {
    if let Some(path) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&path) {
            let candidate = dir.join("systemd-socket-activate");
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }
    [
        "/usr/bin/systemd-socket-activate",
        "/usr/lib/systemd/systemd-socket-activate",
        "/lib/systemd/systemd-socket-activate",
    ]
    .into_iter()
    .map(std::path::PathBuf::from)
    .find(|candidate| candidate.is_file())
}

#[cfg(target_os = "linux")]
fn socket_activate(
    launcher: &Path,
    listen: &str,
    note: &Path,
) -> std::io::Result<std::process::Child> {
    std::process::Command::new(launcher)
        .arg("--now")
        .arg(format!("--listen={listen}"))
        .arg(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "uds_tests::socket_activation_child",
            "--ignored",
            "--nocapture",
            "--",
        ])
        .arg(note)
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .spawn()
}

/// `--now` starts the child immediately; it writes the bound address before serving.
#[cfg(target_os = "linux")]
async fn wait_for_note(note: &Path, child: &mut ChildGuard) -> String {
    use std::time::{Duration, Instant};

    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        if let Ok(text) = std::fs::read_to_string(note)
            && !text.is_empty()
        {
            return text;
        }
        assert!(
            Instant::now() < deadline,
            "activated child never wrote its address"
        );
        assert!(
            child.0.try_wait().unwrap().is_none(),
            "socket launcher exited early"
        );
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
}

/// Pass `listener` to the activation child as fd 3. Binding port 0 here and handing that fd over
/// avoids the drop-and-rebind race of reserving a port for `systemd-socket-activate`.
#[cfg(target_os = "linux")]
fn spawn_inheriting_tcp(
    listener: &std::net::TcpListener,
    note: &Path,
) -> std::io::Result<std::process::Child> {
    use std::os::unix::io::AsRawFd;
    let mut cmd = std::process::Command::new("sh");
    cmd.arg("-c")
        .arg(
            "export LISTEN_PID=$$; export LISTEN_FDS=1; unset LISTEN_PIDFDID; \
             exec \"$0\" --exact uds_tests::socket_activation_child --ignored --nocapture -- \"$1\"",
        )
        .arg(std::env::current_exe().unwrap())
        .arg(note)
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null());
    infr_plat::test_support::pass_as_listen_fd(&mut cmd, listener.as_raw_fd());
    cmd.spawn()
}

#[cfg(target_os = "linux")]
#[tokio::test]
async fn an_inherited_tcp_listener_serves_without_rebind() {
    use std::time::Duration;

    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let dir = tempfile::tempdir().unwrap();
    let note = dir.path().join("addr");
    let mut child = ChildGuard(spawn_inheriting_tcp(&listener, &note).unwrap());
    drop(listener);
    let written = wait_for_note(&note, &mut child).await;
    assert_eq!(written.trim(), addr.to_string());
    let mut stream = tokio::net::TcpStream::connect(addr).await.unwrap();
    stream
        .write_all(b"GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")
        .await
        .unwrap();
    let mut response = String::new();
    tokio::time::timeout(Duration::from_secs(8), stream.read_to_string(&mut response))
        .await
        .unwrap()
        .unwrap();
    assert!(response.starts_with("HTTP/1.1 200"), "{response}");
}

#[cfg(target_os = "linux")]
#[tokio::test]
async fn systemd_socket_activation_serves_a_unix_socket() {
    use std::time::Duration;

    let Some(launcher) = socket_activate_bin() else {
        infr_testkit::note_skip(&"systemd-socket-activate is not installed");
        return;
    };
    let dir = tempfile::tempdir().unwrap();
    let sock = dir.path().join("infr.sock");
    let note = dir.path().join("addr");
    let mut child = ChildGuard(
        socket_activate(&launcher, &sock.display().to_string(), &note)
            .expect("start systemd-socket-activate"),
    );
    let path = wait_for_note(&note, &mut child).await;
    let mut stream = tokio::net::UnixStream::connect(path.trim()).await.unwrap();
    stream
        .write_all(b"GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")
        .await
        .unwrap();
    let mut response = String::new();
    tokio::time::timeout(Duration::from_secs(8), stream.read_to_string(&mut response))
        .await
        .unwrap()
        .unwrap();
    assert!(response.starts_with("HTTP/1.1 200"), "{response}");
}

/// A socket the server's caller made answers, and its file is gone once the server has stopped
/// at its idle time and the guard is dropped, as `infr serve --addr unix:` holds it.
#[tokio::test]
async fn an_idle_exit_leaves_no_socket_file() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("infr.sock");
    let (listener, file) = infr_plat::socket_file::bind_owner_only(&path).unwrap();
    let mut cfg = Config::default();
    // Long enough for the request below to connect on a loaded machine.
    cfg.serve.idle_exit_secs = 5;
    let server = tokio::spawn(serve_activated_state(
        AppState::headless("m", Arc::new(cfg)),
        ActivatedListener::Unix(listener),
    ));
    let response = get(&path, "localhost").await;
    assert!(response.starts_with("HTTP/1.1 200"), "{response}");
    tokio::time::timeout(std::time::Duration::from_secs(30), server)
        .await
        .expect("the idle exit")
        .unwrap()
        .unwrap();
    drop(file);
    assert!(!path.exists());
}
