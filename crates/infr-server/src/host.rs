//! DNS-rebinding protection: the `Host` check every route but `/health` passes
//! (`serve.allowed_hosts`).

use std::{
    net::SocketAddr,
    sync::{Mutex, PoisonError},
    time::{Duration, Instant},
};

use axum::{
    extract::{Request, State},
    http::uri::Authority,
    middleware::Next,
    response::Response,
};
use infr_core::config::Config;

use crate::{AppState, FailureKind, configured_api_keys, error::response_for};

/// The loopback names a keyless loopback server answers to, whatever loopback address it is bound
/// to. IPv6 literals keep the brackets a `Host` header spells them with.
const LOOPBACK_HOSTS: [&str; 3] = ["localhost", "127.0.0.1", "[::1]"];

/// The shortest time between two warnings about refused hosts. Anyone who can reach the port can
/// send refused requests as fast as they like, and each would otherwise be a log line.
const HOST_REFUSAL_LOG_INTERVAL: Duration = Duration::from_secs(60);

/// When the last refusal warning went out, and the refusals since it that had none.
#[derive(Default)]
pub struct LogThrottle(Mutex<(Option<Instant>, u64)>);

impl LogThrottle {
    /// Record an event at `now`. `Some` when it is to be logged, with the count of those that were
    /// not since the last one that was.
    fn note(&self, now: Instant) -> Option<u64> {
        // Plain values, valid whatever a panicking holder left half done.
        let mut state = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        let (last, unlogged) = &mut *state;
        if last.is_some_and(|t| now.saturating_duration_since(t) < HOST_REFUSAL_LOG_INTERVAL) {
            *unlogged += 1;
            return None;
        }
        *last = Some(now);
        Some(std::mem::take(unlogged))
    }
}

/// The `Host` check every route but `/health` runs first: DNS-rebinding protection. A layer, like
/// the bearer check, so a refused request is answered on its headers alone.
pub async fn host_gate(State(state): State<AppState>, req: Request, next: Next) -> Response {
    // HTTP/2 carries the host as the URI authority instead of a `Host` header.
    let host = match req.headers().get(axum::http::header::HOST) {
        Some(v) => Some(v.to_str().unwrap_or_default()),
        None => req.uri().authority().map(Authority::as_str),
    };
    if host_allowed(&state.cfg, state.bind, host) {
        return next.run(req).await;
    }
    if let Some(unlogged) = state.host_refusals.note(Instant::now()) {
        tracing::warn!(
            host = ?host,
            unlogged,
            "refused a request for a host not in serve.allowed_hosts"
        );
    }
    let refused = FailureKind::HostRefused(host.unwrap_or_default().into()).into();
    response_for(req.uri().path(), &refused)
}

/// The configured `serve.allowed_hosts`, `None` when unset — or set to nothing, an empty value
/// or a list of only blanks, which every layer reads as "use the default policy".
fn allowed_hosts(cfg: &Config) -> Option<&[String]> {
    cfg.serve
        .allowed_hosts
        .as_deref()
        .filter(|list| list.iter().any(|h| !h.trim().is_empty()))
}

/// Refuse a `serve.allowed_hosts` entry that could never match a `Host` header — a URL, a path, a
/// wildcard pattern other than the bare `*` — at startup, instead of leaving it silently dead
/// while the requests it was meant to admit get `403`s.
pub fn check_allowed_hosts(cfg: &Config) -> anyhow::Result<()> {
    for entry in allowed_hosts(cfg).unwrap_or_default() {
        let entry = entry.trim();
        if entry.is_empty() || entry == "*" {
            continue;
        }
        if entry.contains(',') {
            anyhow::bail!(
                "serve.allowed_hosts entry {entry:?} holds a comma; write each name as an \
                 element of its own, as in [\"a.example\", \"b.example\"]"
            );
        }
        if entry.contains('*') || split_host(entry).is_none() {
            anyhow::bail!(
                "serve.allowed_hosts entry {entry:?} is not a host name or address (with an \
                 optional port); write the bare name a client puts in its Host header, an IPv6 \
                 address in brackets (`[fd00::10]`), or `*` alone to turn the check off"
            );
        }
    }
    Ok(())
}

/// Where this process is listening, for the `Host` check.
#[derive(Clone, Copy, Debug)]
pub enum Bind {
    /// A TCP listener. The address is what `local_addr` reports, so port 0 is the port the kernel
    /// chose, which is the port a client's `Host` names.
    Tcp(SocketAddr),
    /// A filesystem Unix-domain socket. It is a local listener: `curl --unix-socket` sends
    /// `Host: localhost`, and a proxy in front of the socket must not inherit the "bound off
    /// loopback, so no check" exemption a TCP wildcard bind gets.
    #[cfg(unix)]
    Unix,
}

impl Bind {
    /// The address [`check_exposure`] reads for this listener.
    pub fn exposure_addr(self) -> SocketAddr {
        match self {
            Self::Tcp(addr) => addr,
            #[cfg(unix)]
            Self::Unix => LOCAL_ONLY,
        }
    }
}

/// Where a listener with no TCP address sits for [`check_exposure`]: a filesystem Unix socket
/// reaches only local processes, exactly as a loopback bind does.
#[cfg(unix)]
pub const LOCAL_ONLY: SocketAddr = SocketAddr::V4(std::net::SocketAddrV4::new(
    std::net::Ipv4Addr::LOCALHOST,
    0,
));

/// Whether `bind` is a local listener the default `Host` policy guards.
fn local_listener(bind: Option<Bind>) -> bool {
    match bind {
        Some(Bind::Tcp(addr)) => is_loopback(addr),
        #[cfg(unix)]
        Some(Bind::Unix) => true,
        None => false,
    }
}

/// The TCP bind address as a `Host` header names it. A Unix socket has no such name.
fn tcp_bind_host(bind: Option<Bind>) -> Option<String> {
    match bind {
        Some(Bind::Tcp(addr)) => Some(bind_host(addr)),
        _ => None,
    }
}

/// Whether `addr` is a loopback address, an IPv4-mapped IPv6 one (`::ffff:127.0.0.1`) included.
fn is_loopback(addr: SocketAddr) -> bool {
    addr.ip().to_canonical().is_loopback()
}

/// Refuse to serve on a non-loopback `addr` with neither an API key nor a
/// `serve.allowed_hosts`: serving off loopback takes one of the two.
pub fn check_exposure(cfg: &Config, addr: SocketAddr) -> anyhow::Result<()> {
    if is_loopback(addr) || !configured_api_keys(cfg).is_empty() || allowed_hosts(cfg).is_some() {
        return Ok(());
    }
    anyhow::bail!(
        "refusing to serve on {addr}: a non-loopback address needs an API key or a list of the \
         host names it answers to. Set serve.api_keys (INFR_API_KEYS=<a secret>), or \
         serve.allowed_hosts to the names and addresses clients use, an IPv6 one in brackets \
         (INFR_SERVE_ALLOWED_HOSTS='llm.example.com,192.168.1.10,[fd00::10]'). The list checks \
         the name a client sends; only a key limits who may use the server. To accept every \
         name, set serve.allowed_hosts = [\"*\"] in the config file or \
         INFR_SERVE_ALLOWED_HOSTS='*'. Or bind a loopback address (--addr 127.0.0.1:8080)."
    );
}

/// Whether a request naming `host` (`None`: no `Host` header at all) may proceed, for a server
/// bound to `bind`.
///
/// A web page whose hostname its owner re-resolves to `127.0.0.1` becomes same-origin with a
/// loopback server, and a keyless one would answer it — but the page's requests still carry the
/// page's hostname. So a keyless server bound to a loopback address answers only the loopback
/// names and its own bind address. A filesystem Unix socket is the same kind of local listener:
/// the default policy stays the loopback one. A server with an API key is not checked unless
/// `serve.allowed_hosts` is set, which always turns the check on and allows the listed names
/// beside the loopback ones; `*` turns it off. Without a key, a non-loopback address is served
/// only with that list ([`check_exposure`]).
///
/// Ports are not compared: the attacker picks the name a page resolves, never the port it
/// reaches — and a client behind `ssh -L` or a container port mapping names a port the server
/// did not bind. A request with no `Host` at all passes: a browser always sends one (and a
/// rebinding page cannot drop it), so its absence means an HTTP/1.0 tool, not the attack.
fn host_allowed(cfg: &Config, bind: Option<Bind>, host: Option<&str>) -> bool {
    let listed = allowed_hosts(cfg);
    match listed {
        Some(list) if list.iter().any(|h| h.trim() == "*") => return true,
        Some(_) => {}
        None => {
            let exposed = !configured_api_keys(cfg).is_empty() || !local_listener(bind);
            if exposed {
                return true;
            }
        }
    }
    let Some(host) = host else {
        return true;
    };
    let Some((name, _)) = split_host(host) else {
        return false;
    };
    LOOPBACK_HOSTS.contains(&name.as_str())
        || tcp_bind_host(bind).is_some_and(|bound| name == bound)
        || listed.is_some_and(|list| {
            list.iter()
                .filter_map(|h| split_host(h))
                .any(|(allowed, _)| allowed == name)
        })
}

/// `host[:port]` as a lowercased name without a trailing dot, and the port. `None` for anything
/// that is not a plain authority — a scheme, a path, userinfo (which a `Host` never carries).
fn split_host(host: &str) -> Option<(String, Option<u16>)> {
    if host.contains(['@', '/']) {
        return None;
    }
    let a: Authority = host.trim().parse().ok()?;
    let name = a.host().trim_end_matches('.').to_ascii_lowercase();
    (!name.is_empty()).then_some((name, a.port_u16()))
}

/// The bind address's IP as a `Host` header names it.
fn bind_host(bind: SocketAddr) -> String {
    match bind {
        SocketAddr::V4(a) => a.ip().to_string(),
        SocketAddr::V6(a) => format!("[{}]", a.ip()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::build_router;
    use axum::{
        body::Body,
        http::{Request as HttpRequest, StatusCode},
    };
    use http_body_util::BodyExt;
    use std::sync::Arc;
    use tower::ServiceExt;

    fn cfg(api_key: Option<&str>, allowed: Option<&[&str]>) -> Config {
        let mut c = Config::default();
        c.serve.api_keys = api_key.map(|k| vec![k.to_owned()]);
        c.serve.allowed_hosts = allowed.map(|l| l.iter().map(|h| h.to_string()).collect());
        c
    }

    #[test]
    fn refusals_are_logged_once_per_interval_with_the_count_between() {
        let log = LogThrottle::default();
        let start = Instant::now();
        let at = |d: Duration| log.note(start + d);
        let short = HOST_REFUSAL_LOG_INTERVAL / 4;
        assert_eq!(at(Duration::ZERO), Some(0));
        assert_eq!(at(short), None);
        assert_eq!(at(short * 2), None);
        assert_eq!(at(HOST_REFUSAL_LOG_INTERVAL), Some(2));
        assert_eq!(at(HOST_REFUSAL_LOG_INTERVAL + short), None);
        assert_eq!(at(HOST_REFUSAL_LOG_INTERVAL * 3), Some(1));
        assert_eq!(at(HOST_REFUSAL_LOG_INTERVAL * 5), Some(0));
    }

    #[tokio::test]
    async fn repeated_refusals_through_the_router_warn_once() {
        crate::tests::capture_log();
        let config = Arc::new(cfg(None, Some(&["allowed.example"])));
        let router = build_router(AppState::headless("m", config));
        for _ in 0..2 {
            let request = HttpRequest::get("/v1/models")
                .header("host", "throttle-probe.example")
                .body(Body::empty())
                .unwrap();
            let response = router.clone().oneshot(request).await.unwrap();
            assert_eq!(response.status(), StatusCode::FORBIDDEN);
        }
        let warned = crate::tests::logged()
            .iter()
            .filter(|line| line.contains("throttle-probe.example"))
            .count();
        assert_eq!(warned, 1);
    }

    fn addr(s: &str) -> Option<Bind> {
        Some(Bind::Tcp(s.parse().unwrap()))
    }

    /// The default policy guards a keyless loopback server: the loopback names and its own bind
    /// address pass on any port (a forwarded port is not the attack), as does a
    /// request with no `Host` (no browser sends one); every other name — the rebinding page's,
    /// or a non-loopback alias like `host.docker.internal` — is refused.
    #[test]
    fn a_keyless_loopback_server_answers_only_loopback_names() {
        let c = cfg(None, None);
        let bind = addr("127.0.0.1:8080");
        for ok in [
            "localhost",
            "localhost:8080",
            "localhost:2222",
            "LOCALHOST:8080",
            "localhost.:8080",
            "127.0.0.1:9999",
            "[::1]:8080",
            "[::1]",
        ] {
            assert!(host_allowed(&c, bind, Some(ok)), "{ok} must pass");
        }
        assert!(host_allowed(&c, bind, None), "no Host header at all");
        for refused in [
            "evil.example",
            "evil.example:8080",
            "host.docker.internal",
            "localhost.evil.example",
            "app.localhost",
            "a.b.localhost:3000",
            "127.0.0.2:8080",
            "user@localhost:8080",
            "",
        ] {
            assert!(
                !host_allowed(&c, bind, Some(refused)),
                "{refused} must be refused"
            );
        }

        // An IPv4-mapped loopback address is loopback, so it is guarded too.
        let mapped = addr("[::ffff:127.0.0.1]:8080");
        assert!(host_allowed(&c, mapped, Some("localhost:8080")));
        assert!(!host_allowed(&c, mapped, Some("evil.example:8080")));

        // The bind address itself passes, here an IPv6 one, bracketed as a `Host` spells it.
        let v6 = addr("[::1]:9000");
        assert!(host_allowed(&c, v6, Some("[::1]:9000")));
        assert!(!host_allowed(&c, v6, Some("evil.example:9000")));
        assert!(host_allowed(
            &c,
            addr("127.0.0.5:8080"),
            Some("127.0.0.5:1")
        ));
    }

    /// A name under `localhost` passes only when the list holds it.
    #[test]
    fn a_name_under_localhost_passes_when_listed() {
        let c = cfg(None, Some(&["app.localhost"]));
        let bind = addr("127.0.0.1:8080");
        assert!(host_allowed(&c, bind, Some("app.localhost:8080")));
        assert!(!host_allowed(&c, bind, Some("other.localhost:8080")));
    }

    /// Every pairing of a bind address, an API key and an allow list: only a non-loopback address
    /// with neither a key nor a list is refused.
    #[test]
    fn a_non_loopback_address_needs_a_key_or_an_allow_list() {
        let loopback = [
            "127.0.0.1:8080",
            "127.0.0.5:0",
            "[::1]:8080",
            "[::ffff:127.0.0.1]:8080",
        ];
        let exposed = [
            "0.0.0.0:8080",
            "[::]:8080",
            "192.168.1.10:8080",
            "10.0.0.2:80",
            "[fe80::1]:8080",
            "[2001:db8::1]:8080",
            "[::ffff:192.168.1.10]:8080",
        ];
        // An empty key is no key, and a list of blanks is no list.
        let keys = [(None, false), (Some(""), false), (Some("k"), true)];
        let lists: [(Option<&[&str]>, bool); 5] = [
            (None, false),
            (Some(&[]), false),
            (Some(&[" ", ""]), false),
            (Some(&["llm.example.com"]), true),
            (Some(&["*"]), true),
        ];
        for (addresses, is_local) in [(&loopback[..], true), (&exposed[..], false)] {
            for address in addresses {
                for (key, keyed) in keys {
                    for (list, listed) in lists {
                        let got = check_exposure(&cfg(key, list), address.parse().unwrap());
                        assert_eq!(
                            got.is_ok(),
                            is_local || keyed || listed,
                            "{address}, key {key:?}, allowed {list:?}: {got:?}"
                        );
                    }
                }
            }
        }
        let e = check_exposure(&cfg(None, None), "0.0.0.0:8080".parse().unwrap())
            .unwrap_err()
            .to_string();
        for named in [
            "0.0.0.0:8080",
            "INFR_API_KEYS=",
            "INFR_SERVE_ALLOWED_HOSTS='llm.example.com",
            "[fd00::10]",
            "serve.allowed_hosts = [\"*\"]",
            "only a key",
        ] {
            assert!(e.contains(named), "{named}: {e}");
        }
    }

    /// A server with an API key is not checked by default, and neither is a router that does not
    /// know its bind address. A keyless non-loopback one never starts ([`check_exposure`]).
    #[test]
    fn exposed_servers_are_not_checked_by_default() {
        assert!(host_allowed(
            &cfg(Some("k"), None),
            addr("127.0.0.1:8080"),
            Some("evil.example")
        ));
        assert!(host_allowed(
            &cfg(None, None),
            addr("0.0.0.0:8080"),
            Some("evil.example")
        ));
        assert!(host_allowed(&cfg(None, None), None, Some("evil.example")));
        // An empty key is no key: still guarded.
        assert!(!host_allowed(
            &cfg(Some(""), None),
            addr("127.0.0.1:8080"),
            Some("evil.example")
        ));
    }

    /// A keyless Unix listener keeps the loopback policy. `curl --unix-socket` sends
    /// `Host: localhost`; a name that is not loopback still needs `serve.allowed_hosts`.
    #[cfg(unix)]
    #[test]
    fn a_unix_listener_keeps_the_loopback_host_policy() {
        let bind = Some(Bind::Unix);
        let open = cfg(None, None);
        assert!(host_allowed(&open, bind, Some("localhost")));
        assert!(host_allowed(&open, bind, Some("localhost:80")));
        assert!(host_allowed(&open, bind, Some("127.0.0.1")));
        assert!(host_allowed(&open, bind, None));
        assert!(!host_allowed(&open, bind, Some("evil.example")));

        let listed = cfg(None, Some(&["llm.example.com"]));
        assert!(host_allowed(&listed, bind, Some("llm.example.com")));
        assert!(host_allowed(&listed, bind, Some("localhost")));
        assert!(!host_allowed(&listed, bind, Some("evil.example")));
    }

    /// An explicit `serve.allowed_hosts` always applies — key or not, loopback or not — and adds
    /// its names (any port) to the loopback ones; `*` switches the check off. A list with nothing
    /// in it is unset, not "check everywhere".
    #[test]
    fn an_explicit_allow_list_always_applies_and_star_disables_it() {
        let c = cfg(Some("k"), Some(&["llm.example.com", "Proxy.Internal:8443"]));
        for bind in [addr("0.0.0.0:8080"), addr("127.0.0.1:8080"), None] {
            assert!(host_allowed(&c, bind, Some("llm.example.com")));
            assert!(host_allowed(&c, bind, Some("llm.example.com:443")));
            assert!(host_allowed(&c, bind, Some("proxy.internal")));
            assert!(host_allowed(&c, bind, Some("localhost:8080")));
            assert!(!host_allowed(&c, bind, Some("evil.example")), "{bind:?}");
        }
        for blank in [&[][..], &[""][..], &["  ", ""][..]] {
            let unset = cfg(Some("k"), Some(blank));
            assert!(
                host_allowed(&unset, addr("0.0.0.0:8080"), Some("evil.example")),
                "{blank:?} must mean unset"
            );
        }
        let star = cfg(None, Some(&["*"]));
        assert!(host_allowed(
            &star,
            addr("127.0.0.1:8080"),
            Some("evil.example")
        ));
    }

    /// An entry that can never match a `Host` header is a startup error, not a dead entry.
    #[test]
    fn an_unmatchable_allowed_host_is_a_config_error() {
        for ok in [
            &[
                "llm.example.com",
                "10.0.0.2:8000",
                "[::1]",
                "[fd00::10]",
                "*",
            ][..],
            &[""][..],
        ] {
            assert!(check_allowed_hosts(&cfg(None, Some(ok))).is_ok(), "{ok:?}");
        }
        assert!(check_allowed_hosts(&cfg(None, None)).is_ok());
        for bad in [
            "http://x",
            "x/path",
            "*.example.com",
            "user@x",
            "a.example,b.example",
        ] {
            let e = check_allowed_hosts(&cfg(None, Some(&[bad]))).unwrap_err();
            assert!(e.to_string().contains(bad), "{bad}: {e}");
        }
    }

    async fn get(router: axum::Router, uri: &str, host: &str) -> (StatusCode, String) {
        let resp = router
            .oneshot(
                HttpRequest::builder()
                    .uri(uri)
                    .header("host", host)
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        let status = resp.status();
        let bytes = resp.into_body().collect().await.unwrap().to_bytes();
        (status, String::from_utf8(bytes.to_vec()).unwrap())
    }

    /// Through the router: a rebinding page's request is a `403` whose JSON body names the key to
    /// set, a loopback request passes, and `/health` answers whatever the host.
    #[tokio::test]
    async fn a_refused_host_is_a_403_naming_the_key_and_health_stays_open() {
        let mut state = AppState::headless("m", Arc::new(Config::default()));
        state.bind = addr("127.0.0.1:8080");
        let router = build_router(state);

        for uri in ["/v1/models", "/status", "/metrics"] {
            let (status, body) = get(router.clone(), uri, "evil.example:8080").await;
            assert_eq!(status, StatusCode::FORBIDDEN, "{uri}");
            let v: serde_json::Value = serde_json::from_str(&body).unwrap();
            assert_eq!(v["error"]["type"], "invalid_request_error");
            let msg = v["error"]["message"].as_str().unwrap();
            assert!(msg.contains("serve.allowed_hosts"), "{msg}");
            assert!(msg.contains("evil.example:8080"), "{msg}");
        }
        let (status, _) = get(router.clone(), "/v1/models", "localhost:8080").await;
        assert_eq!(status, StatusCode::OK);
        let (status, _) = get(router, "/health", "evil.example:8080").await;
        assert_eq!(status, StatusCode::OK);
    }

    /// The chat route is guarded too, ahead of its body.
    #[tokio::test]
    async fn the_chat_route_is_guarded() {
        let mut state = AppState::headless("m", Arc::new(Config::default()));
        state.bind = addr("127.0.0.1:8080");
        let resp = build_router(state)
            .oneshot(
                HttpRequest::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header("host", "evil.example:8080")
                    .header("content-type", "application/json")
                    .body(Body::from(r#"{"model":"m","messages":[]}"#))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::FORBIDDEN);
    }
}
