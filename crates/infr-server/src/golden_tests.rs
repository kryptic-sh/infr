//! The exact bytes today's routes answer, so a change to the server shows as a diff here, and
//! what each request hands the generator, counts and logs.
//!
//! A reply is compared as one text: the status, every header (sorted by name), a blank line and
//! the body. Only what differs from run to run is replaced first, by [`normalise`] and
//! [`Reply::read`].

mod accounting;
mod chat;
mod client_fixtures;
mod completions;
mod embeddings;
mod errors;
mod facts;
mod inputs;
mod listing;
mod logs;
mod messages;
mod messages_stream;
mod responses;
mod responses_stream;
mod script;
mod timing;

pub use script::Script;
use script::{
    Seen, Step,
    Step::{Call, CustomCall, Logprob, Say, Think},
};

use super::*;
use crate::tests::{TEST_VOCAB, cpu_status, hi_logprob, router_for};
use axum::{body::Body, http::Request};
use http_body_util::BodyExt;
use std::fmt::Write as _;
use tower::ServiceExt;

const CHAT: &str = "/v1/chat/completions";
const TEXT: &str = "/v1/completions";

/// The `usage` of a [`Script`]'s reply.
const USAGE: &str = r#""usage":{"prompt_tokens":7,"completion_tokens":5,"total_tokens":12,"prompt_tokens_details":{"cached_tokens":2}}"#;

/// The chunk that opens a chat stream.
const ROLE: &str = r#"{"id":"chatcmpl-ID","object":"chat.completion.chunk","created":0,"model":"m","choices":[{"index":0,"delta":{"role":"assistant"},"finish_reason":null}]}"#;

/// A router hosting `script` as the model `m`.
fn serving(script: Script) -> Router {
    router_for(Arc::new(script))
}

/// The body of a request's own fault.
fn invalid(message: &str, param: &str, code: &str) -> String {
    format!(
        r#"{{"error":{{"message":"{message}","type":"invalid_request_error","param":{param},"code":{code}}}}}"#
    )
}

/// The words before the request's id in the body of the server's own failure.
const ID_MARKER: &str = "under request id ";

/// The body of a failure that is not the request's fault.
fn server_error(message: &str) -> String {
    format!(r#"{{"error":{{"message":"{message}","type":"server_error"}}}}"#)
}

/// The body of a `500`, [`normalise`]d.
fn internal_error() -> String {
    server_error(&format!(
        "internal server error; the server log has the detail {ID_MARKER}ID"
    ))
}

/// The most tool calls a scripted reply makes.
const CALLS_MAX: usize = 2;

/// The text after each `marker` in `body`, up to the first byte `keep` refuses.
fn values_after<'a>(body: &'a str, marker: &str, keep: fn(char) -> bool) -> Vec<&'a str> {
    body.match_indices(marker)
        .map(|(at, _)| {
            let rest = &body[at + marker.len()..];
            &rest[..rest.find(|c| !keep(c)).unwrap_or(rest.len())]
        })
        .collect()
}

/// The prefixes of the two routes' reply ids.
const ID_PREFIXES: [&str; 2] = ["chatcmpl-", "cmpl-"];

/// Each reply id in `body` that starts with `prefix`, as its text after the prefix.
fn reply_ids<'a>(body: &'a str, prefix: &str) -> Vec<&'a str> {
    let marker = format!(r#""id":"{prefix}"#);
    values_after(body, &marker, |c| c.is_ascii_digit() || c == '-')
}

/// The milliseconds of a reply id, which is `<millis>-<n>` after its prefix.
fn id_millis(id: &str) -> u128 {
    let (millis, n) = id.split_once('-').expect("an id is <millis>-<n>");
    n.parse::<u64>().expect("an id is <millis>-<n>");
    millis.parse().expect("an id is <millis>-<n>")
}

/// Replace what differs from one run to the next, and nothing else:
///
/// - `"id":"chatcmpl-<millis>-<n>"` and `"id":"cmpl-<millis>-<n>"` become `…-ID"`,
/// - `"created":<digits>` becomes `"created":0`,
/// - `"id":"<tool call id>"` becomes `"id":"CALL<index>"`, only for the id [`tool_call_id`]
///   derives from this reply's own id,
/// - the request id in the server's own failure becomes `ID`.
///
/// Every id and every `created` of one reply must be the same value.
fn normalise(body: &str) -> String {
    let mut out = body.to_owned();
    for prefix in ID_PREFIXES {
        let ids = reply_ids(body, prefix);
        let Some(first) = ids.first() else { continue };
        assert!(
            ids.iter().all(|id| id == first),
            "one reply, one id: {body}"
        );
        id_millis(first);
        out = out.replace(
            &format!(r#""id":"{prefix}{first}""#),
            &format!(r#""id":"{prefix}ID""#),
        );
        for index in 0..CALLS_MAX {
            let id = tool_call_id(&format!("{prefix}{first}"), index);
            out = out.replace(
                &format!(r#""id":"{id}""#),
                &format!(r#""id":"CALL{index}""#),
            );
        }
    }
    for id in values_after(body, ID_MARKER, |c| c.is_ascii_digit()) {
        out = out.replace(
            &format!(r#"{ID_MARKER}{id}""#),
            &format!(r#"{ID_MARKER}ID""#),
        );
    }
    let marker = r#""created":"#;
    let created = if is_model_card(body) {
        Vec::new()
    } else {
        values_after(body, marker, |c| c.is_ascii_digit())
    };
    if let Some(first) = created.first() {
        assert!(
            created.iter().all(|c| c == first),
            "one reply, one time: {body}"
        );
        out = out.replace(&format!("{marker}{first}"), &format!("{marker}0"));
    }
    out
}

/// A model card's `created` is when the server started, not the time of the request, so it is
/// left to the test to set and compare.
fn is_model_card(body: &str) -> bool {
    body.contains(r#""object":"model""#)
}

fn unix_millis() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_millis()
}

/// The longest a whole reply may take, so a request that is never answered fails its test.
const READ_MAX: Duration = script::WAIT_MAX.saturating_mul(2);

/// A reply as the text a golden test compares.
pub struct Reply(pub String);

impl Reply {
    /// Send `request` and read the whole answer. `content-length` varies with the ids' length,
    /// so it is checked against the body and replaced by `LEN`; a `created` and the time in an id
    /// must be the time of this request.
    pub async fn read(router: Router, request: Request<Body>) -> Self {
        let (before, before_ms) = (unix_ts(), unix_millis());
        let answer = async {
            let resp = router.oneshot(request).await.unwrap();
            let (head, body) = resp.into_parts();
            (head, body.collect().await.unwrap().to_bytes())
        };
        let (head, bytes) = tokio::time::timeout(READ_MAX, answer)
            .await
            .expect("no whole reply in time");
        let status = head.status.as_u16();
        let mut headers: Vec<(String, String)> = head
            .headers
            .iter()
            .map(|(k, v)| (k.to_string(), v.to_str().unwrap().to_owned()))
            .collect();
        headers.sort();
        let body = String::from_utf8(bytes.to_vec()).unwrap();
        for t in values_after(&body, r#""created":"#, |c| c.is_ascii_digit()) {
            let t: i64 = t.parse().unwrap();
            assert!(
                is_model_card(&body) || (before..=unix_ts()).contains(&t),
                "created: {t}"
            );
        }
        for id in ID_PREFIXES.iter().flat_map(|p| reply_ids(&body, p)) {
            let t = id_millis(id);
            assert!((before_ms..=unix_millis()).contains(&t), "id time: {t}");
        }
        let mut text = status.to_string();
        for (name, mut value) in headers {
            if name == "content-length" && value != "0" {
                assert_eq!(value, body.len().to_string(), "content-length");
                value = "LEN".into();
            }
            write!(text, "\n{name}: {value}").unwrap();
        }
        text.push_str("\n\n");
        text.push_str(&normalise(&body));
        Self(text)
    }

    pub fn status(&self) -> u16 {
        self.0.split_once('\n').unwrap().0.parse().unwrap()
    }

    /// The text of a reply of `status` with a JSON `body`.
    pub fn json(status: u16, body: &str) -> String {
        format!("{status}\ncontent-length: LEN\ncontent-type: application/json\n\n{body}")
    }

    /// The reply is `status` with a JSON `body`.
    #[track_caller]
    pub fn is_json(&self, status: u16, body: &str) {
        assert_eq!(self.0, Self::json(status, body));
    }

    /// The reply is a stream of exactly these `data:` frames.
    #[track_caller]
    fn is_stream(&self, frames: &[&str]) {
        let body: String = frames.iter().map(|f| format!("data: {f}\n\n")).collect();
        assert_eq!(
            self.0,
            format!("200\ncache-control: no-cache\ncontent-type: text/event-stream\n\n{body}")
        );
    }
}

fn post(path: &str, body: impl Into<Body>) -> Request<Body> {
    Request::builder()
        .method("POST")
        .uri(path)
        .header("content-type", "application/json")
        .body(body.into())
        .unwrap()
}

fn get_request(path: &str) -> Request<Body> {
    Request::builder().uri(path).body(Body::empty()).unwrap()
}

/// A chat request for one user message, with `extra` fields (each led by a comma).
fn chat_body(extra: &str) -> String {
    format!(r#"{{"model":"m","messages":[{{"role":"user","content":"hi"}}]{extra}}}"#)
}

/// A completion request for the prompt `Once`, with `extra` fields (each led by a comma).
fn completion_body(extra: &str) -> String {
    format!(r#"{{"model":"m","prompt":"Once"{extra}}}"#)
}

/// The plain request of the generation route `path`, with `extra` fields.
fn body_for(path: &str, extra: &str) -> String {
    match path {
        CHAT => chat_body(extra),
        _ => completion_body(extra),
    }
}

/// The `stream` field as [`body_for`] takes it.
fn stream_field(stream: bool) -> &'static str {
    if stream { r#","stream":true"# } else { "" }
}

async fn chat_reply(script: Script, extra: &str) -> Reply {
    let request = post(CHAT, chat_body(extra));
    Reply::read(serving(script), request).await
}

async fn completion_reply(script: Script, extra: &str) -> Reply {
    let request = post(TEXT, completion_body(extra));
    Reply::read(serving(script), request).await
}

/// The longest the server may take to give up what a client left, well under the time a
/// [`Script`] waits to be cancelled.
const LEFT_MAX: Duration = Duration::from_secs(5);

/// Wait until `done`, or fail with `what`.
pub async fn until(what: &str, done: impl Fn() -> bool) {
    let waited = async {
        while !done() {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    };
    tokio::time::timeout(LEFT_MAX, waited).await.expect(what);
}

/// The request counters of `/metrics`.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Counted {
    ok: f64,
    error: f64,
    cancelled: f64,
    prompt_tokens: f64,
    cached_tokens: f64,
    generated_tokens: f64,
}

impl Counted {
    /// One reply of a [`Script`].
    const OK: Self = Self {
        ok: 1.0,
        error: 0.0,
        cancelled: 0.0,
        prompt_tokens: 5.0,
        cached_tokens: 2.0,
        generated_tokens: 5.0,
    };

    /// One request that failed, and nothing else.
    const FAILED: Self = Self {
        ok: 0.0,
        error: 1.0,
        cancelled: 0.0,
        prompt_tokens: 0.0,
        cached_tokens: 0.0,
        generated_tokens: 0.0,
    };

    /// One request whose client left, and nothing else.
    const CANCELLED: Self = Self {
        ok: 0.0,
        error: 0.0,
        cancelled: 1.0,
        prompt_tokens: 0.0,
        cached_tokens: 0.0,
        generated_tokens: 0.0,
    };

    async fn read(router: Router) -> Self {
        let reply = Reply::read(router, get_request("/metrics")).await.0;
        let value = |series: &str| {
            let line = reply
                .lines()
                .find(|l| l.split_once(' ').is_some_and(|(name, _)| name == series));
            line.unwrap().rsplit_once(' ').unwrap().1.parse().unwrap()
        };
        Self {
            ok: value(r#"infr_requests_total{result="ok"}"#),
            error: value(r#"infr_requests_total{result="error"}"#),
            cancelled: value(r#"infr_requests_total{result="cancelled"}"#),
            prompt_tokens: value("infr_prompt_tokens_total"),
            cached_tokens: value("infr_prompt_tokens_cached_total"),
            generated_tokens: value("infr_generation_tokens_total"),
        }
    }
}

/// The rule that makes replies comparable replaces the run's own values and leaves every
/// near miss as it was.
#[test]
fn normalising_touches_only_the_ids_and_times_of_the_run() {
    let call = tool_call_id("chatcmpl-12-3", 1);
    let kept = concat!(
        r#"{"id":7,"id":"abc123XYZ","model":"chatcmpl-12-3","#,
        r#""content":"\"created\":55 \"id\":\"chatcmpl-9-9\"","created_at":55,"#,
        r#""uptime_seconds":1.5,"prompt_tokens":12,"#,
    );
    let body =
        format!(r#"{kept}"id":"chatcmpl-12-3","created":1700000000,"c":[{{"id":"{call}"}}]}}"#);
    assert_eq!(
        normalise(&body),
        format!(r#"{kept}"id":"chatcmpl-ID","created":0,"c":[{{"id":"CALL1"}}]}}"#)
    );
    assert_eq!(
        normalise(r#"{"message":"… under request id 41","n":41}"#),
        r#"{"message":"… under request id ID","n":41}"#
    );
    // A tool call id derived from another reply's id is not this reply's, and stays.
    let other = tool_call_id("chatcmpl-12-4", 0);
    let body = format!(r#"{{"id":"cmpl-1-2","x":{{"id":"{other}"}}}}"#);
    assert_eq!(
        normalise(&body),
        format!(r#"{{"id":"cmpl-ID","x":{{"id":"{other}"}}}}"#)
    );
}

#[test]
#[should_panic(expected = "one reply, one id")]
fn normalising_refuses_two_ids_in_one_reply() {
    normalise(r#"{"id":"chatcmpl-1-1"}{"id":"chatcmpl-1-2"}"#);
}

#[test]
#[should_panic(expected = "an id is <millis>-<n>")]
fn normalising_refuses_an_id_of_one_part() {
    normalise(r#"{"id":"chatcmpl-12"}"#);
}
