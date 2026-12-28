//! Every route against the key, host, body-size and method checks. The list of routes is read
//! from the router itself, so a route added without a row fails here.

use super::*;
use crate::golden_tests::{Reply, Script};
use axum::{body::Body, http::Request};
use std::collections::BTreeSet;

struct Row {
    method: &'static str,
    path: &'static str,
    /// Needs an API key when one is configured.
    keyed: bool,
    /// Answers only the hosts the `Host` check allows.
    host_checked: bool,
    /// The body a request that succeeds sends; `None` for a route that reads none.
    body: Option<&'static str>,
}

const ROWS: &[Row] = &[
    Row {
        method: "GET",
        path: "/health",
        keyed: false,
        host_checked: false,
        body: None,
    },
    Row {
        method: "GET",
        path: "/v1/models",
        keyed: true,
        host_checked: true,
        body: None,
    },
    Row {
        method: "GET",
        path: "/v1/models/{*id}",
        keyed: true,
        host_checked: true,
        body: None,
    },
    Row {
        method: "GET",
        path: "/metrics",
        keyed: true,
        host_checked: true,
        body: None,
    },
    Row {
        method: "GET",
        path: "/status",
        keyed: true,
        host_checked: true,
        body: None,
    },
    Row {
        method: "POST",
        path: "/v1/chat/completions",
        keyed: true,
        host_checked: true,
        body: Some(r#"{"model":"m","messages":[{"role":"user","content":"hi"}]}"#),
    },
    Row {
        method: "POST",
        path: "/v1/chat/completions/input_tokens",
        keyed: true,
        host_checked: true,
        body: Some(r#"{"model":"m","messages":[{"role":"user","content":"hi"}]}"#),
    },
    Row {
        method: "POST",
        path: "/v1/responses",
        keyed: true,
        host_checked: true,
        body: Some(r#"{"model":"m","input":"hi"}"#),
    },
    Row {
        method: "POST",
        path: "/v1/responses/input_tokens",
        keyed: true,
        host_checked: true,
        body: Some(r#"{"model":"m","input":"hi"}"#),
    },
    Row {
        method: "POST",
        path: "/v1/messages",
        keyed: true,
        host_checked: true,
        body: Some(r#"{"model":"m","max_tokens":4,"messages":[{"role":"user","content":"hi"}]}"#),
    },
    Row {
        method: "POST",
        path: "/v1/messages/count_tokens",
        keyed: true,
        host_checked: true,
        body: Some(r#"{"model":"m","messages":[{"role":"user","content":"hi"}]}"#),
    },
    Row {
        method: "POST",
        path: "/v1/completions",
        keyed: true,
        host_checked: true,
        body: Some(r#"{"model":"m","prompt":"hi"}"#),
    },
    Row {
        method: "POST",
        path: "/v1/embeddings",
        keyed: true,
        host_checked: true,
        body: Some(r#"{"model":"m","input":"hi"}"#),
    },
];

/// The paths of the routes that take a `POST`: those that generate.
pub fn post_routes() -> BTreeSet<&'static str> {
    let posts = ROWS.iter().filter(|r| r.method == "POST");
    posts.map(|r| r.path).collect()
}

const HOST: &str = "good.example";

/// The error body `path` answers with, for the layers that answer before its route: `openai` for
/// the OpenAI routes, and for the Messages routes the type and message in Anthropic's envelope.
fn refusal(path: &str, openai: &str, kind: &str, message: &str) -> String {
    if !path.starts_with("/v1/messages") {
        return openai.to_owned();
    }
    format!(r#"{{"type":"error","error":{{"type":"{kind}","message":"{message}"}}}}"#)
}

fn unauthorized(path: &str) -> String {
    let message = "missing or invalid API key: send it in the x-api-key header, or as an \
                   Authorization bearer token";
    refusal(path, UNAUTHORIZED, "authentication_error", message)
}

fn forbidden(path: &str) -> String {
    let message = r#"Host \"evil.example\" is not allowed. Add it to serve.allowed_hosts (INFR_SERVE_ALLOWED_HOSTS), or set that to \"*\" to turn the Host check off."#;
    refusal(path, FORBIDDEN, "permission_error", message)
}

fn too_large(path: &str) -> String {
    let message = "Failed to buffer the request body: length limit exceeded";
    refusal(path, TOO_LARGE, "request_too_large", message)
}

const BODY_MAX: u64 = 1024;

fn router() -> Router {
    let mut cfg = Config::default();
    cfg.serve.api_keys = Some(vec!["s3cret".into()]);
    cfg.serve.allowed_hosts = Some(vec![HOST.into()]);
    cfg.serve.max_body_bytes = BODY_MAX;
    // A token count needs a generator that prepares.
    let script = Script::counting(3);
    build_router(AppState::new(Arc::new(script), "m", 1, Arc::new(cfg)))
}

/// The paths `router` serves, read from its `Debug` text: axum offers no other list.
fn routes_of(router: &Router) -> BTreeSet<String> {
    let text = format!("{router:?}");
    let (_, routes) = text
        .split_once("path_router: ")
        .expect("axum's Debug text names its path router");
    let (_, mut rest) = routes
        .split_once("Node { paths: {")
        .expect("axum's Debug text lists the paths");
    let mut paths = BTreeSet::new();
    loop {
        let (_, quoted) = rest.split_once(": \"").expect("a path");
        let (path, after) = quoted.split_once('"').expect("a closing quote");
        paths.insert(path.to_owned());
        if !after.starts_with(", ") {
            return paths;
        }
        rest = after;
    }
}

#[test]
fn every_route_of_the_router_has_a_row() {
    let rows: BTreeSet<String> = ROWS.iter().map(|r| r.path.to_owned()).collect();
    assert_eq!(routes_of(&router()), rows);
}

/// The reading above sees a route that has no row.
#[test]
fn an_added_route_shows_in_the_list() {
    let added = router().route("/v1/added/{id}", get(|| async {}));
    let paths = routes_of(&added);
    assert!(paths.contains("/v1/added/{id}"), "{paths:?}");
    assert_eq!(paths.len(), ROWS.len() + 1);
}

struct Sent<'a> {
    method: &'a str,
    path: &'a str,
    key: Option<&'a str>,
    api_key: Option<&'a str>,
    host: &'a str,
    body: Option<String>,
}

impl<'a> Sent<'a> {
    /// The request of `row` that succeeds.
    fn right(row: &Row) -> Self {
        Self {
            method: row.method,
            // The hosted model is `m`.
            path: match row.path {
                "/v1/models/{*id}" => "/v1/models/m",
                path => path,
            },
            key: Some("s3cret"),
            api_key: None,
            host: HOST,
            body: row.body.map(str::to_owned),
        }
    }

    async fn reply(self) -> Reply {
        let mut request = Request::builder()
            .method(self.method)
            .uri(self.path)
            .header("host", self.host)
            .header("content-type", "application/json");
        if let Some(key) = self.key {
            request = request.header("authorization", format!("Bearer {key}"));
        }
        if let Some(key) = self.api_key {
            request = request.header("x-api-key", key);
        }
        let body = self.body.map_or_else(Body::empty, Body::from);
        Reply::read(router(), request.body(body).unwrap()).await
    }
}

const UNAUTHORIZED: &str = r#"{"error":{"message":"missing or invalid Authorization bearer token","type":"invalid_request_error","param":null,"code":"invalid_api_key"}}"#;

const FORBIDDEN: &str = r#"{"error":{"message":"Host \"evil.example\" is not allowed. Add it to serve.allowed_hosts (INFR_SERVE_ALLOWED_HOSTS), or set that to \"*\" to turn the Host check off.","type":"invalid_request_error","param":null,"code":null}}"#;

const TOO_LARGE: &str = r#"{"error":{"message":"Failed to buffer the request body: length limit exceeded","type":"invalid_request_error","param":null,"code":null}}"#;

fn oversized() -> String {
    "x".repeat(2 * BODY_MAX as usize)
}

#[tokio::test]
async fn a_keyed_route_refuses_no_key_and_a_wrong_key() {
    for row in ROWS {
        for key in [None, Some("wrong")] {
            let sent = Sent {
                key,
                ..Sent::right(row)
            };
            let reply = sent.reply().await;
            if row.keyed {
                let want = Reply::json(401, &unauthorized(row.path));
                assert_eq!(reply.0, want, "{} {key:?}", row.path);
            } else {
                assert_eq!(reply.status(), 200, "{} {key:?}", row.path);
            }
        }
        let reply = Sent::right(row).reply().await;
        assert_eq!(reply.status(), 200, "{}: {}", row.path, reply.0);
    }
}

/// Either header signs in, whatever the other one holds, under the same rules.
#[tokio::test]
async fn a_keyed_route_takes_the_key_in_either_header() {
    for row in ROWS.iter().filter(|r| r.keyed) {
        for (key, api_key, status) in [
            (None, Some("s3cret"), 200),
            (Some("wrong"), Some("s3cret"), 200),
            (Some("s3cret"), Some("wrong"), 200),
            (None, Some("wrong"), 401),
            (None, Some("s3cre"), 401),
            (None, Some(""), 401),
            (None, Some("Bearer s3cret"), 401),
        ] {
            let sent = Sent {
                key,
                api_key,
                ..Sent::right(row)
            };
            let reply = sent.reply().await;
            assert_eq!(reply.status(), status, "{} {key:?} {api_key:?}", row.path);
        }
    }
}

/// The `Host` check comes first: a wrong host is told nothing about the key or the body.
#[tokio::test]
async fn a_checked_route_refuses_a_wrong_host_before_anything_else() {
    for row in ROWS {
        for (key, body) in [
            (Some("s3cret"), row.body.map(str::to_owned)),
            (None, Some(oversized())),
        ] {
            let sent = Sent {
                key,
                body,
                host: "evil.example",
                ..Sent::right(row)
            };
            let reply = sent.reply().await;
            if row.host_checked {
                let want = Reply::json(403, &forbidden(row.path));
                assert_eq!(reply.0, want, "{}", row.path);
            } else {
                assert_eq!(reply.status(), 200, "{}", row.path);
            }
        }
    }
}

/// The key is checked before the body is read. A route that reads no body ignores it.
#[tokio::test]
async fn an_oversized_body_is_a_413_after_the_key_check() {
    for row in ROWS {
        let big = |key| Sent {
            key,
            body: Some(oversized()),
            ..Sent::right(row)
        };
        let reply = big(Some("s3cret")).reply().await;
        if row.body.is_some() {
            let want = Reply::json(413, &too_large(row.path));
            assert_eq!(reply.0, want, "{}", row.path);
        } else {
            assert_eq!(reply.status(), 200, "{}", row.path);
        }
        let reply = big(None).reply().await;
        let want = if row.keyed { 401 } else { 200 };
        assert_eq!(reply.status(), want, "{}", row.path);
    }
}

/// A wrong method is a bare `405` naming the right ones, with or without a key, and a wrong host
/// is refused first. There is no CORS: a preflight `OPTIONS` is one of these.
#[tokio::test]
async fn a_wrong_method_is_a_bare_405() {
    for row in ROWS {
        // `GET` routes answer `HEAD` too.
        let allowed: &[&str] = match row.method {
            "GET" => &["GET", "HEAD"],
            _ => &["POST"],
        };
        let bare = format!("405\nallow: {}\ncontent-length: 0\n\n", allowed.join(","));
        for method in ["GET", "HEAD", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"] {
            if allowed.contains(&method) {
                continue;
            }
            for key in [None, Some("s3cret")] {
                let sent = Sent {
                    method,
                    key,
                    ..Sent::right(row)
                };
                assert_eq!(sent.reply().await.0, bare, "{method} {} {key:?}", row.path);
            }
            // A `HEAD` reply keeps the length of the body it does not send.
            if method == "HEAD" {
                continue;
            }
            let sent = Sent {
                method,
                host: "evil.example",
                ..Sent::right(row)
            };
            let reply = sent.reply().await;
            if row.host_checked {
                // axum adds `allow` to whatever a wrong method gets, this refusal included.
                let refused = format!(
                    "403\nallow: {}\ncontent-length: LEN\ncontent-type: application/json\n\n{}",
                    allowed.join(","),
                    forbidden(row.path)
                );
                assert_eq!(reply.0, refused, "{method} {}", row.path);
            } else {
                assert_eq!(reply.0, bare, "{method} {}", row.path);
            }
        }
    }
}

#[tokio::test]
async fn an_unknown_route_is_a_bare_404() {
    let unknown = |host, key| Sent {
        method: "GET",
        path: "/v1/nothing",
        key,
        api_key: None,
        host,
        body: None,
    };
    for key in [None, Some("s3cret")] {
        assert_eq!(unknown(HOST, key).reply().await.0, "404\n\n");
    }
    // The router's fallback sets no `content-length`.
    let reply = unknown("evil.example", None).reply().await;
    assert_eq!(
        reply.0,
        format!("403\ncontent-type: application/json\n\n{FORBIDDEN}")
    );
}
