//! `/v1/messages` streamed: the events and their order, that they join into the unstreamed reply,
//! what arrives while a request waits, and how a stream that fails ends.

use super::{timing::hurried, *};
use axum::body::Body as ReplyBody;
use serde_json::{Map, Value, json};
use std::sync::{Mutex, mpsc};
use tokio::sync::OwnedSemaphorePermit;

const MESSAGES: &str = "/v1/messages";

/// The keep-alive interval of a server whose pings a test waits for.
const PING_SECS: u64 = 1;

fn request(stream: bool, extra: &str) -> Request<Body> {
    post(
        MESSAGES,
        format!(
            r#"{{"model":"m","max_tokens":16,"stream":{stream},"messages":[{{"role":"user","content":"hi"}}]{extra}}}"#
        ),
    )
}

fn server(script: Script, settings: impl FnOnce(&mut Config)) -> AppState {
    let mut cfg = Config::default();
    settings(&mut cfg);
    AppState::new(Arc::new(script), "m", 1, Arc::new(cfg))
}

/// The events of a stream's text, each with its data. Every one is named as its data's `type`.
pub(super) fn events(text: &str) -> Vec<(String, Value)> {
    text.split_terminator("\n\n")
        .map(|frame| {
            let (name, data) = frame.split_once('\n').expect("two lines");
            let name = name.strip_prefix("event: ").expect("an event name");
            let data = data.strip_prefix("data: ").expect("data");
            let data: Value = serde_json::from_str(data).unwrap_or_else(|e| panic!("{e}: {data}"));
            assert_eq!(data["type"], name, "{data}");
            (name.to_owned(), data)
        })
        .collect()
}

/// The events of the streamed reply to a request with `extra` fields, read to the end.
async fn streamed(router: Router, extra: &str) -> Vec<(String, Value)> {
    let reply = Reply::read(router, request(true, extra)).await;
    let (head, body) = reply.0.split_once("\n\n").unwrap();
    assert_eq!(
        head,
        "200\ncache-control: no-cache\ncontent-type: text/event-stream"
    );
    events(body)
}

/// The message a client holds after `events`, which have to be a whole reply: each block opened,
/// filled and closed before the next, at its place in the content, and `message_stop` last.
pub(super) fn joined(events: &[(String, Value)]) -> Value {
    let mut events = events.iter().filter(|(name, _)| name != "ping");
    let (name, start) = events.next().expect("an event");
    assert_eq!(name, "message_start");
    let mut message = start["message"].clone();
    let mut content: Vec<Value> = Vec::new();
    // The open block, and the pieces of its input.
    let mut open: Option<(Value, String)> = None;
    let mut ended = false;
    for (name, data) in events.by_ref() {
        if name.starts_with("content_block") {
            assert!(!ended, "a block after message_delta");
            assert_eq!(data["index"], content.len(), "{data}");
        }
        match name.as_str() {
            "content_block_start" => {
                assert!(open.is_none(), "two blocks open: {data}");
                open = Some((data["content_block"].clone(), String::new()));
            }
            "content_block_delta" => {
                let (block, input) = open.as_mut().expect("no open block");
                let delta = &data["delta"];
                let (kind, field) = match delta["type"].as_str().unwrap() {
                    "text_delta" => ("text", "text"),
                    "thinking_delta" => ("thinking", "thinking"),
                    "signature_delta" => ("thinking", "signature"),
                    "input_json_delta" => ("tool_use", "partial_json"),
                    other => panic!("{other}"),
                };
                assert_eq!(block["type"], kind, "{data}");
                let piece = delta[field].as_str().unwrap();
                match field {
                    "partial_json" => input.push_str(piece),
                    "signature" => block[field] = json!(piece),
                    _ => block[field] = json!(format!("{}{piece}", block[field].as_str().unwrap())),
                }
            }
            "content_block_stop" => {
                let (mut block, input) = open.take().expect("no open block");
                if block["type"] == "tool_use" {
                    block["input"] = serde_json::from_str(&input).expect("whole JSON");
                }
                content.push(block);
            }
            "message_delta" => {
                assert!(open.is_none(), "a block left open");
                ended = true;
                for key in ["stop_reason", "stop_sequence"] {
                    message[key] = data["delta"][key].clone();
                }
                // As the SDKs do, each count sent replaces the one from the start.
                for (key, value) in data["usage"].as_object().unwrap() {
                    message["usage"][key] = value.clone();
                }
            }
            "message_stop" => break,
            other => panic!("{other}: {data}"),
        }
    }
    assert!(ended, "no message_delta");
    assert_eq!(events.next(), None, "events after message_stop");
    message["content"] = content.into();
    message
}

/// `message` with the ids of this run named: the reply's own, and its calls' which come from it.
pub(super) fn without_ids(mut message: Value) -> Value {
    let id = message["id"].as_str().unwrap().to_owned();
    assert!(id.starts_with("msg_"), "{id}");
    message["id"] = json!("ID");
    let blocks = message["content"].as_array_mut().unwrap();
    let calls = blocks.iter_mut().filter(|b| b["type"] == "tool_use");
    for (n, block) in calls.enumerate() {
        assert_eq!(block["id"], tool_call_id(&id, n), "{block}");
        block["id"] = json!(format!("CALL{n}"));
    }
    message
}

/// The unstreamed reply and the joined events of the streamed one, for one scripted reply.
async fn both(script: fn() -> Script, extra: &str) -> (Value, Value) {
    let whole = Reply::read(serving(script()), request(false, extra)).await;
    assert_eq!(whole.status(), 200, "{}", whole.0);
    let (_, whole) = whole.0.split_once("\n\n").unwrap();
    let stream = streamed(serving(script()), extra).await;
    (
        without_ids(serde_json::from_str(whole).unwrap()),
        without_ids(joined(&stream)),
    )
}

#[tokio::test]
async fn the_events_of_a_reply_come_in_anthropics_order() {
    let script = Script {
        steps: &[
            Think("h"),
            Think("m"),
            Say("Hi"),
            Call("weather", r#"{"city":"Pula"}"#),
        ],
        reasoning_tokens: 2,
        ..Script::default()
    };
    let mut got = streamed(serving(script), "").await;
    let id = got[0].1["message"]["id"].take();
    let id = id.as_str().unwrap();
    let block = |kind: &str, index: usize, field: &str, value: Value| {
        let mut data = Map::from_iter([("type".to_owned(), json!(kind))]);
        data.insert("index".into(), index.into());
        if !field.is_empty() {
            data.insert(field.into(), value);
        }
        (kind.to_owned(), Value::Object(data))
    };
    let start = |i, b| block("content_block_start", i, "content_block", b);
    let delta = |i, d| block("content_block_delta", i, "delta", d);
    let stop = |i| block("content_block_stop", i, "", Value::Null);
    let thought = |t: &str| json!({"type": "thinking_delta", "thinking": t});
    let want = [
        (
            "message_start".to_owned(),
            json!({"type": "message_start", "message": {
                "id": null, "type": "message", "role": "assistant", "model": "m",
                "content": [], "stop_reason": null, "stop_sequence": null,
                "usage": {"input_tokens": 0, "cache_creation_input_tokens": 0,
                          "cache_read_input_tokens": 0, "output_tokens": 0},
            }}),
        ),
        start(
            0,
            json!({"type": "thinking", "thinking": "", "signature": ""}),
        ),
        delta(0, thought("h")),
        delta(0, thought("m")),
        delta(0, json!({"type": "signature_delta", "signature": ""})),
        stop(0),
        start(1, json!({"type": "text", "text": ""})),
        delta(1, json!({"type": "text_delta", "text": "Hi"})),
        stop(1),
        start(
            2,
            json!({"type": "tool_use", "id": tool_call_id(id, 0), "name": "weather", "input": {}}),
        ),
        delta(
            2,
            json!({"type": "input_json_delta", "partial_json": r#"{"city":"Pula"}"#}),
        ),
        stop(2),
        (
            "message_delta".to_owned(),
            json!({"type": "message_delta",
                   "delta": {"stop_reason": "tool_use", "stop_sequence": null},
                   "usage": {"input_tokens": 5, "cache_creation_input_tokens": 0,
                             "cache_read_input_tokens": 2, "output_tokens": 5,
                             "output_tokens_details": {"thinking_tokens": 2}}}),
        ),
        ("message_stop".to_owned(), json!({"type": "message_stop"})),
    ];
    assert_eq!(got, want);
}

/// A scripted reply and the request's extra fields.
type Case = (fn() -> Script, &'static str);

#[tokio::test]
async fn a_streamed_reply_joins_into_the_unstreamed_one() {
    let cases: &[Case] = &[
        (Script::default, ""),
        // A prompt counted at the start, whose count the end's replaces.
        (|| Script::counting(7), ""),
        // Reasoning, text and calls, a piece without text among them.
        (
            || Script {
                steps: &[
                    Think("h"),
                    Think("m"),
                    Say("Looking"),
                    Say("."),
                    Call("weather", r#"{"city":"Pula","days":2}"#),
                    Say(""),
                    Call("odd", "[1]"),
                    Say("Done"),
                ],
                reasoning_tokens: 3,
                ..Script::default()
            },
            "",
        ),
        // Each change of kind opens a block of its own.
        (
            || Script::playing(&[Think("a"), Say("b"), Think("c"), Say("d")]),
            "",
        ),
        // A piece without text parts its neighbours as it does in the unstreamed reply.
        (|| Script::playing(&[Say("a"), Think(""), Say("b")]), ""),
        (|| Script::playing(&[Think("a"), Say(""), Think("b")]), ""),
        (|| Script::playing(&[Think(""), Say("")]), ""),
        (
            || Script::playing(&[Call("a", "{}"), Call("b", "not json")]),
            "",
        ),
        (
            || Script {
                end: Ok(Finish::StopSequence(1)),
                ..Script::default()
            },
            r####","stop_sequences":["END","###"]"####,
        ),
        (
            || Script {
                end: Ok(Finish::Length),
                ..Script::default()
            },
            "",
        ),
        (
            || Script {
                end: Ok(Finish::ContextFull),
                ..Script::default()
            },
            "",
        ),
    ];
    for &(script, extra) in cases {
        let (whole, stream) = both(script, extra).await;
        assert_eq!(stream, whole);
    }
}

#[tokio::test]
async fn a_streamed_reply_cut_by_the_deadline_joins_into_the_unstreamed_one() {
    let cut = || Script {
        steps: &[Say("Hel")],
        until_cancelled: true,
        ..Script::default()
    };
    let whole = build_router(hurried(cut()));
    let stream = build_router(hurried(cut()));
    let (whole, stream) =
        tokio::join!(Reply::read(whole, request(false, "")), streamed(stream, ""));
    let (_, whole) = whole.0.split_once("\n\n").unwrap();
    let whole = without_ids(serde_json::from_str(whole).unwrap());
    assert_eq!(whole["stop_reason"], "max_tokens");
    assert_eq!(without_ids(joined(&stream)), whole);
}

/// The text of a reply's body as it arrives, until `done` of it. The wait is bounded as a whole,
/// since keep-alives go on arriving in a stream that never gets there.
async fn read_until(body: &mut ReplyBody, text: &mut String, done: impl Fn(&str) -> bool) {
    let read = async {
        while !done(text) {
            let frame = body.frame().await.expect("the stream ended").unwrap();
            text.push_str(std::str::from_utf8(frame.data_ref().unwrap()).unwrap());
        }
    };
    let read = tokio::time::timeout(LEFT_MAX, read).await;
    assert!(read.is_ok(), "not there yet: {text:?}");
}

/// What is left of a reply's body, after `text`.
async fn read_rest(body: ReplyBody, text: &mut String) {
    let rest = tokio::time::timeout(READ_MAX, body.collect()).await;
    let rest = rest.expect("the stream did not end").unwrap().to_bytes();
    text.push_str(std::str::from_utf8(&rest).unwrap());
}

/// The reply to a streamed request, whose headers have to arrive by themselves.
async fn opened(state: AppState) -> ReplyBody {
    let answer = build_router(state).oneshot(request(true, ""));
    let response = tokio::time::timeout(LEFT_MAX, answer).await;
    let response = response.expect("no headers").unwrap();
    assert_eq!(response.status(), 200);
    response.into_body()
}

async fn take_slot(state: &AppState) -> OwnedSemaphorePermit {
    state.manager.models()[0]
        .slots
        .clone()
        .acquire_owned()
        .await
        .unwrap()
}

fn pinged(cfg: &mut Config) {
    cfg.serve.sse_keepalive_secs = PING_SECS;
}

const PING: &str = "event: ping\ndata: {\"type\":\"ping\"}\n\n";

#[tokio::test]
async fn a_request_waiting_for_a_slot_has_its_stream_and_is_pinged() {
    let script = Script::default();
    let seen = script.seen.clone();
    let state = server(script, pinged);
    let held = take_slot(&state).await;
    let mut body = opened(state.clone()).await;
    let mut text = String::new();
    read_until(&mut body, &mut text, |t| t.contains(PING)).await;
    assert!(text.starts_with("event: message_start\n"), "{text}");
    assert!(seen.lock().unwrap().iter().all(|s| s.call == "prepare"));
    drop(held);
    read_rest(body, &mut text).await;
    assert_eq!(
        joined(&events(&text))["content"],
        json!([{"type": "text", "text": "Hello world"}])
    );
}

#[tokio::test]
async fn a_quiet_generation_is_pinged() {
    // Quiet between two pieces, and before the first, as in a long prefill.
    let cases: [(&[Step], &str); 2] = [(&[Say("a"), Say("b")], "text_delta"), (&[], "start")];
    for (steps, before) in cases {
        let (release, hold) = mpsc::channel();
        let script = Script {
            steps,
            hold: Some(Mutex::new(hold)),
            ..Script::default()
        };
        let mut body = opened(server(script, pinged)).await;
        let mut text = String::new();
        read_until(&mut body, &mut text, |t| {
            t.contains(before) && t.ends_with(PING)
        })
        .await;
        assert!(!text.contains("message_delta"), "{text}");
        release.send(()).unwrap();
        read_rest(body, &mut text).await;
        joined(&events(&text));
    }
}

/// The clock is paused, so it jumps over any interval the server might fall back to.
#[tokio::test(start_paused = true)]
async fn a_server_set_to_send_no_keep_alive_sends_no_ping() {
    let state = server(Script::default(), |cfg| cfg.serve.sse_keepalive_secs = 0);
    let _held = take_slot(&state).await;
    let mut body = opened(state).await;
    let mut text = String::new();
    let read = async {
        while let Some(frame) = body.frame().await {
            text.push_str(std::str::from_utf8(frame.unwrap().data_ref().unwrap()).unwrap());
        }
    };
    let ended = tokio::time::timeout(Duration::from_secs(60 * 60), read).await;
    assert!(ended.is_err(), "the queued stream ended: {text:?}");
    let sent: Vec<String> = events(&text).into_iter().map(|(name, _)| name).collect();
    assert_eq!(sent, ["message_start"]);
}

/// The start of a stream counts the whole prompt, what the cache holds of it included, where
/// preparation counted it. The script reports the same prompt at the end.
#[tokio::test]
async fn message_start_counts_the_prompt_where_preparation_did() {
    for (script, want) in [(Script::counting(7), 7), (Script::default(), 0)] {
        let events = streamed(serving(script), "").await;
        let usage = &events[0].1["message"]["usage"];
        assert_eq!(usage["input_tokens"], want, "{usage}");
        assert_eq!(usage["cache_read_input_tokens"], 0, "{usage}");
        let (_, end) = &events[events.len() - 2];
        let whole = ["input_tokens", "cache_read_input_tokens"]
            .map(|key| end["usage"][key].as_u64().unwrap());
        assert_eq!(whole.iter().sum::<u64>(), 7, "{end}");
    }
}

#[tokio::test]
async fn what_admission_refuses_is_an_http_error_though_a_stream_was_asked_for() {
    let over_long = || Script::counting(5000);
    for (script, extra, status, kind) in [
        (
            Script::default as fn() -> Script,
            r#","temperature":3"#,
            400,
            "invalid_request_error",
        ),
        (over_long, "", 400, "invalid_request_error"),
        (
            || Script {
                unready: Some("template broke"),
                ..Script::default()
            },
            "",
            500,
            "api_error",
        ),
    ] {
        let reply = Reply::read(serving(script()), request(true, extra)).await;
        assert_eq!(reply.status(), status, "{}", reply.0);
        assert!(
            reply.0.contains("content-type: application/json"),
            "{}",
            reply.0
        );
        assert!(reply.0.contains(kind), "{}", reply.0);
    }
}

/// The stream is `message_start`, whatever the reply got to, and one `error` of `kind`, last.
#[track_caller]
fn failed(events: &[(String, Value)], kind: &str, message: &str) {
    let names: Vec<&str> = events.iter().map(|(name, _)| name.as_str()).collect();
    assert_eq!(names.first(), Some(&"message_start"), "{names:?}");
    assert_eq!(names.last(), Some(&"error"), "{names:?}");
    let ends = |n: &&str| ["error", "message_delta", "message_stop"].contains(n);
    assert_eq!(names.iter().filter(|n| ends(n)).count(), 1, "{names:?}");
    let error = &events.last().unwrap().1["error"];
    assert_eq!(error["type"], kind, "{error}");
    let said = error["message"].as_str().unwrap();
    assert!(said.starts_with(message), "{said}");
}

/// Nothing holds the model's slot, and the gauges are empty.
async fn released(state: &AppState) {
    until("slot held", || {
        state.manager.models()[0].slots.available_permits() == 1
    })
    .await;
    until("still active", || {
        state.stats.active.load(Ordering::Relaxed) == 0
    })
    .await;
    assert_eq!(state.stats.queued.load(Ordering::Relaxed), 0);
}

#[tokio::test]
async fn a_fault_after_the_stream_opened_is_one_error_event() {
    let fails = |steps, end| Script {
        steps,
        end: Err(end),
        ..Script::default()
    };
    let internal = "internal server error";
    for (script, kind, message) in [
        // Before the first piece of reply, and in the middle of a block.
        (
            fails(&[], || anyhow::anyhow!("boom")),
            "api_error",
            internal,
        ),
        (
            fails(&[Say("Hel")], || anyhow::anyhow!("boom")),
            "api_error",
            internal,
        ),
        (
            fails(&[Say("Hel")], || panic!("scripted panic")),
            "api_error",
            internal,
        ),
        (
            fails(&[], || {
                ContextLengthExceeded::reply_too_long("messages", 100, 90, 16, true).into()
            }),
            "invalid_request_error",
            "prompt is too long: 90 tokens",
        ),
    ] {
        let state = server(script, |_| {});
        let events = streamed(build_router(state.clone()), "").await;
        failed(&events, kind, message);
        released(&state).await;
    }
}

#[tokio::test]
async fn a_request_refused_a_slot_is_told_in_its_stream() {
    let timed = hurried(Script::default());
    let held = take_slot(&timed).await;
    let events = streamed(build_router(timed.clone()), "").await;
    failed(
        &events,
        "timeout_error",
        "request deadline exceeded while waiting for a slot",
    );
    drop(held);
    released(&timed).await;

    let closed = server(Script::default(), |_| {});
    closed.manager.models()[0].slots.close();
    let events = streamed(build_router(closed), "").await;
    failed(&events, "overloaded_error", "server shutting down");
}

#[tokio::test]
async fn a_client_that_leaves_the_queue_gives_its_place_up_at_once() {
    let script = Script::default();
    let seen = script.seen.clone();
    let state = server(script, |_| {});
    let _held = take_slot(&state).await;
    let mut body = opened(state.clone()).await;
    let mut text = String::new();
    read_until(&mut body, &mut text, |t| t.contains("message_start")).await;
    until("never queued", || {
        state.stats.queued.load(Ordering::Relaxed) == 1
    })
    .await;
    drop(body);
    // The slot is still taken.
    until("still queued", || {
        state.stats.queued.load(Ordering::Relaxed) == 0
    })
    .await;
    let counted = Counted::read(build_router(state.clone())).await;
    assert_eq!(counted, Counted::CANCELLED);
    assert!(seen.lock().unwrap().iter().all(|s| s.call == "prepare"));
    assert_eq!(state.stats.active.load(Ordering::Relaxed), 0);
}
