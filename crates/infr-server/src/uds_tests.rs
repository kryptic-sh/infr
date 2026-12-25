//! HTTP over a filesystem Unix socket, and the systemd activation launcher.

use std::{
    path::Path,
    sync::Arc,
    time::{Duration, Instant},
};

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

/// Launched by [`socket_activate`] with `--ignored`. A blanket ignored run has no address file
/// and is not an activation, so it does not pretend to have served anything.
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

struct ChildGuard(std::process::Child);

impl Drop for ChildGuard {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

fn socket_activate_bin() -> std::path::PathBuf {
    if let Some(path) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&path) {
            let candidate = dir.join("systemd-socket-activate");
            if candidate.is_file() {
                return candidate;
            }
        }
    }
    for candidate in [
        "/usr/bin/systemd-socket-activate",
        "/usr/lib/systemd/systemd-socket-activate",
        "/lib/systemd/systemd-socket-activate",
    ] {
        let candidate = std::path::PathBuf::from(candidate);
        if candidate.is_file() {
            return candidate;
        }
    }
    panic!("systemd-socket-activate was not found");
}

fn socket_activate(listen: &str, note: &Path) -> std::io::Result<std::process::Child> {
    std::process::Command::new(socket_activate_bin())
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
async fn wait_for_note(note: &Path, child: &mut ChildGuard) -> String {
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
    use std::os::unix::{io::AsRawFd, process::CommandExt};
    let raw = listener.as_raw_fd();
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
    // SAFETY: runs in the forked child, before exec. `raw` is the listening socket inherited
    // across the fork. `dup2` installs it as fd 3, which is the descriptor `LISTEN_FDS` counts
    // from, and clears cloexec so the following exec keeps it.
    unsafe {
        cmd.pre_exec(move || {
            if dup2(raw, 3) < 0 {
                return Err(std::io::Error::last_os_error());
            }
            Ok(())
        });
    }
    cmd.spawn()
}

// `dup2(2)` from the C library, declared here so that this crate's tests need no `libc`
// dependency: it is the one call this launcher makes outside `std`.
#[cfg(target_os = "linux")]
unsafe extern "C" {
    fn dup2(oldfd: i32, newfd: i32) -> i32;
}

#[cfg(target_os = "linux")]
#[tokio::test]
async fn an_inherited_tcp_listener_serves_without_rebind() {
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
    let dir = tempfile::tempdir().unwrap();
    let sock = dir.path().join("infr.sock");
    let note = dir.path().join("addr");
    let mut child = ChildGuard(
        socket_activate(&sock.display().to_string(), &note).expect("start systemd-socket-activate"),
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
