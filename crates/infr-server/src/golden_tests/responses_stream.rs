//! `/v1/responses` streamed: event order, monotonic `sequence_number`, joining into the
//! unstreamed reply, `encrypted_content` replay, keep-alive `response.in_progress` while queued or
//! quiet, and `response.failed` on runtime errors.

use super::{timing::hurried, *};
use axum::body::Body as ReplyBody;
use serde_json::{Value, json};
use std::sync::{Mutex, mpsc};
use tokio::sync::OwnedSemaphorePermit;

const RESPONSES: &str = "/v1/responses";
const PING_SECS: u64 = 1;

fn request(stream: bool, extra: &str) -> Request<Body> {
    post(
        RESPONSES,
        format!(r#"{{"model":"m","stream":{stream},"input":"hi"{extra}}}"#),
    )
}

fn server(script: Script, settings: impl FnOnce(&mut Config)) -> AppState {
    let mut cfg = Config::default();
    settings(&mut cfg);
    AppState::new(Arc::new(script), "m", 1, Arc::new(cfg))
}

/// Parse SSE frames, asserting `data.type == event` and strictly monotonic `sequence_number`.
pub(super) fn events(text: &str) -> Vec<(String, Value)> {
    let out: Vec<(String, Value)> = text
        .split_terminator("\n\n")
        .map(|frame| {
            let (name, data) = frame.split_once('\n').expect("two lines");
            let name = name.strip_prefix("event: ").expect("an event name");
            let data = data.strip_prefix("data: ").expect("data");
            let data: Value = serde_json::from_str(data).unwrap_or_else(|e| panic!("{e}: {data}"));
            assert_eq!(data["type"], name, "{data}");
            (name.to_owned(), data)
        })
        .collect();
    for (expected, (name, data)) in out.iter().enumerate() {
        assert_eq!(
            data["sequence_number"], expected as u64,
            "non-monotonic sequence_number on {name}: {data}"
        );
    }
    out
}

async fn streamed(router: Router, extra: &str) -> Vec<(String, Value)> {
    let reply = Reply::read(router, request(true, extra)).await;
    let (head, body) = reply.0.split_once("\n\n").unwrap();
    assert_eq!(
        head,
        "200\ncache-control: no-cache\ncontent-type: text/event-stream"
    );
    assert!(!body.contains("[DONE]"), "{body}");
    events(body)
}

/// Reconstruct the final `Response` from streamed events, validating item/part/delta lifecycle.
pub(super) fn joined(events: &[(String, Value)]) -> Value {
    let mut iter = events.iter();
    let (name, created) = iter.next().expect("response.created");
    assert_eq!(name, "response.created");
    let response = &created["response"];
    assert_eq!(response["status"], "in_progress");
    assert_eq!(response["output"], json!([]));
    assert_eq!(response["usage"], Value::Null);

    let (name, prog) = iter.next().expect("response.in_progress");
    assert_eq!(name, "response.in_progress");
    assert_eq!(prog["response"], *response);

    let mut output: Vec<Value> = Vec::new();
    let mut open_item: Option<(usize, Value)> = None;
    let mut terminal: Option<Value> = None;

    for (name, data) in iter {
        if name == "response.in_progress" {
            assert!(terminal.is_none(), "keepalive after terminal event");
            continue;
        }
        assert!(terminal.is_none(), "event after terminal: {name}");
        match name.as_str() {
            "response.output_item.added" => {
                assert!(open_item.is_none(), "two items open: {data}");
                let idx = data["output_index"].as_u64().unwrap() as usize;
                assert_eq!(idx, output.len(), "{data}");
                open_item = Some((idx, data["item"].clone()));
            }
            "response.reasoning_text.delta" => {
                let (idx, item) = open_item.as_mut().expect("no open reasoning item");
                assert_eq!(data["output_index"], *idx as u64);
                assert_eq!(item["type"], "reasoning");
                assert_eq!(data["item_id"], item["id"]);
                let prev = item["__text"].as_str().unwrap_or("");
                item["__text"] = json!(format!("{prev}{}", data["delta"].as_str().unwrap()));
            }
            "response.reasoning_text.done" => {
                let (idx, item) = open_item.as_ref().expect("no open reasoning item");
                assert_eq!(data["output_index"], *idx as u64);
                assert_eq!(item["type"], "reasoning");
                assert_eq!(data["text"], item["__text"]);
            }
            "response.content_part.added" => {
                let (idx, item) = open_item.as_mut().expect("no open message item");
                assert_eq!(data["output_index"], *idx as u64);
                assert_eq!(item["type"], "message");
                assert_eq!(data["content_index"], 0);
                item["content"] = json!([data["part"]]);
            }
            "response.output_text.delta" => {
                let (idx, item) = open_item.as_mut().expect("no open message item");
                assert_eq!(data["output_index"], *idx as u64);
                let prev = item["content"][0]["text"].as_str().unwrap();
                item["content"][0]["text"] =
                    json!(format!("{prev}{}", data["delta"].as_str().unwrap()));
            }
            "response.output_text.done" => {
                let (idx, item) = open_item.as_ref().expect("no open message item");
                assert_eq!(data["output_index"], *idx as u64);
                assert_eq!(data["text"], item["content"][0]["text"]);
            }
            "response.content_part.done" => {
                let (idx, item) = open_item.as_ref().expect("no open message item");
                assert_eq!(data["output_index"], *idx as u64);
                assert_eq!(data["part"], item["content"][0]);
            }
            "response.function_call_arguments.delta" => {
                let (idx, item) = open_item.as_mut().expect("no open function_call");
                assert_eq!(data["output_index"], *idx as u64);
                assert_eq!(item["type"], "function_call");
                let prev = item["arguments"].as_str().unwrap();
                item["arguments"] = json!(format!("{prev}{}", data["delta"].as_str().unwrap()));
            }
            "response.function_call_arguments.done" => {
                let (idx, item) = open_item.as_ref().expect("no open function_call");
                assert_eq!(data["output_index"], *idx as u64);
                assert_eq!(data["arguments"], item["arguments"]);
            }
            "response.custom_tool_call_input.delta" => {
                let (idx, item) = open_item.as_mut().expect("no open custom_tool_call");
                assert_eq!(data["output_index"], *idx as u64);
                assert_eq!(item["type"], "custom_tool_call");
                let prev = item["input"].as_str().unwrap();
                item["input"] = json!(format!("{prev}{}", data["delta"].as_str().unwrap()));
            }
            "response.custom_tool_call_input.done" => {
                let (idx, item) = open_item.as_ref().expect("no open custom_tool_call");
                assert_eq!(data["output_index"], *idx as u64);
                assert_eq!(item["type"], "custom_tool_call");
                assert_eq!(data["input"], item["input"]);
            }
            "response.output_item.done" => {
                let (idx, mut item) = open_item.take().expect("no open item");
                assert_eq!(data["output_index"], idx as u64);
                let done_item = &data["item"];
                assert_eq!(done_item["id"], item["id"]);
                assert_eq!(done_item["type"], item["type"]);
                if item["type"] == "reasoning" {
                    assert!(!done_item["encrypted_content"].as_str().unwrap().is_empty());
                    item.as_object_mut().unwrap().remove("__text");
                } else {
                    assert_eq!(done_item["content"], item["content"]);
                    assert_eq!(done_item["arguments"], item["arguments"]);
                    assert_eq!(done_item["input"], item["input"]);
                }
                output.push(done_item.clone());
            }
            "response.completed" | "response.incomplete" => {
                assert!(open_item.is_none(), "item left open");
                let r = &data["response"];
                assert_eq!(r["output"], json!(output));
                terminal = Some(r.clone());
            }
            other => panic!("unexpected event {other}: {data}"),
        }
    }
    terminal.expect("missing response.completed or response.incomplete")
}

pub(super) fn without_ids(mut resp: Value) -> Value {
    let id = resp["id"].as_str().unwrap().to_owned();
    assert!(id.starts_with("resp_"), "{id}");
    let tail = id.strip_prefix("resp_").unwrap();
    resp["id"] = json!("ID");
    assert!(resp["created_at"].as_i64().unwrap() > 0);
    resp["created_at"] = json!(0);
    let mut call_idx = 0usize;
    for (idx, item) in resp["output"]
        .as_array_mut()
        .unwrap()
        .iter_mut()
        .enumerate()
    {
        let item_id = item["id"].as_str().unwrap().to_owned();
        let expected_prefix = match item["type"].as_str().unwrap() {
            "reasoning" => format!("rs_{tail}_{idx}"),
            "message" => format!("msg_{tail}_{idx}"),
            "function_call" => {
                assert_eq!(item["call_id"], tool_call_id(&id, call_idx));
                item["call_id"] = json!(format!("CALL{call_idx}"));
                call_idx += 1;
                format!("fc_{tail}_{idx}")
            }
            "custom_tool_call" => {
                assert_eq!(item["call_id"], tool_call_id(&id, call_idx));
                item["call_id"] = json!(format!("CALL{call_idx}"));
                call_idx += 1;
                format!("ctc_{tail}_{idx}")
            }
            other => panic!("{other}"),
        };
        assert_eq!(item_id, expected_prefix);
        item["id"] = json!(format!("ITEM{idx}"));
    }
    resp
}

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
async fn the_events_of_a_reply_come_in_responses_order() {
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
    let got = streamed(serving(script), "").await;
    let id = got[0].1["response"]["id"].as_str().unwrap().to_owned();
    let tail = id.strip_prefix("resp_").unwrap();
    let call_id = tool_call_id(&id, 0);
    let skeleton = json!({
        "id": id,
        "object": "response",
        "created_at": got[0].1["response"]["created_at"],
        "status": "in_progress",
        "error": null,
        "incomplete_details": null,
        "model": "m",
        "output": [],
        "parallel_tool_calls": true,
        "store": false,
        "usage": null,
    });
    let names: Vec<&str> = got.iter().map(|(n, _)| n.as_str()).collect();
    assert_eq!(
        names,
        [
            "response.created",
            "response.in_progress",
            "response.output_item.added",
            "response.reasoning_text.delta",
            "response.reasoning_text.delta",
            "response.reasoning_text.done",
            "response.output_item.done",
            "response.output_item.added",
            "response.content_part.added",
            "response.output_text.delta",
            "response.output_text.done",
            "response.content_part.done",
            "response.output_item.done",
            "response.output_item.added",
            "response.function_call_arguments.delta",
            "response.function_call_arguments.done",
            "response.output_item.done",
            "response.completed",
        ]
    );
    assert_eq!(got[0].1["response"], skeleton);
    assert_eq!(got[1].1["response"], skeleton);
    assert_eq!(got[2].1["item"]["id"], format!("rs_{tail}_0"));
    assert!(got[2].1["item"].get("encrypted_content").is_none());
    assert_eq!(got[5].1["text"], "hm");
    assert!(
        !got[6].1["item"]["encrypted_content"]
            .as_str()
            .unwrap()
            .is_empty()
    );
    assert_eq!(got[7].1["item"]["id"], format!("msg_{tail}_1"));
    assert_eq!(got[13].1["item"]["id"], format!("fc_{tail}_2"));
    assert_eq!(got[13].1["item"]["call_id"], call_id);
    assert_eq!(got[17].1["response"]["status"], "completed");
    assert_eq!(
        got[17].1["response"]["usage"],
        json!({
            "input_tokens": 7,
            "input_tokens_details": {"cached_tokens": 2},
            "output_tokens": 5,
            "output_tokens_details": {"reasoning_tokens": 2},
            "total_tokens": 12,
        })
    );
}

#[tokio::test]
async fn a_streamed_reply_joins_into_the_unstreamed_one() {
    type Case = (fn() -> Script, &'static str);
    let cases: &[Case] = &[
        (Script::default, ""),
        (|| Script::counting(7), ""),
        (
            || Script {
                steps: &[
                    Think("h"),
                    Think("m"),
                    Say("Looking"),
                    Say("."),
                    Call("weather", r#"{"city":"Pula","days":2}"#),
                    Call("time", r#"{"city":"Pula"}"#),
                    Say("Done"),
                ],
                reasoning_tokens: 3,
                ..Script::default()
            },
            "",
        ),
        (|| Script::playing(&[Say("a"), Think(""), Say("b")]), ""),
        (|| Script::playing(&[Think("a"), Say(""), Think("b")]), ""),
        (|| Script::playing(&[Think(""), Say("")]), ""),
        (Script::default, r#","parallel_tool_calls":false"#),
        (
            || Script {
                steps: &[Say("Partial")],
                end: Ok(Finish::Length),
                ..Script::default()
            },
            r#","max_output_tokens":5"#,
        ),
        (
            || Script {
                steps: &[Say("Partial")],
                end: Ok(Finish::ContextFull),
                ..Script::default()
            },
            "",
        ),
    ];
    for &(script, extra) in cases {
        let (whole, stream) = both(script, extra).await;
        assert_eq!(stream, whole, "{extra}");
    }
}

#[tokio::test]
async fn parallel_tool_calls_stream_distinct_items_and_call_ids() {
    let script = Script {
        steps: &[
            Call("weather", r#"{"city":"Pula"}"#),
            Call("time", r#"{"city":"Pula"}"#),
        ],
        ..Script::default()
    };
    let events = streamed(serving(script), "").await;
    let completed = joined(&events);
    assert_eq!(completed["status"], "completed");
    let output = completed["output"].as_array().unwrap();
    assert_eq!(output.len(), 2);
    assert_eq!(output[0]["name"], "weather");
    assert_eq!(output[1]["name"], "time");
    assert_ne!(output[0]["id"], output[1]["id"]);
    assert_ne!(output[0]["call_id"], output[1]["call_id"]);
}

#[tokio::test]
async fn reasoning_stream_populates_encrypted_content_for_turn_two_replay() {
    let script = Script {
        steps: &[Think("Step 1"), Say("Answer")],
        reasoning_tokens: 3,
        ..Script::default()
    };
    let events = streamed(serving(script), "").await;
    let done_item = events
        .iter()
        .find(|(name, data)| {
            name == "response.output_item.done" && data["item"]["type"] == "reasoning"
        })
        .expect("reasoning output_item.done");
    let completed = joined(&events);
    assert_eq!(
        done_item.1["item"]["encrypted_content"],
        completed["output"][0]["encrypted_content"]
    );
    let mut next_input = completed["output"].as_array().unwrap().clone();
    next_input.push(json!({"role": "user", "content": "Follow up"}));
    let turn2 = json!({
        "model": "m",
        "input": next_input,
    });
    let replay_script = Script {
        prompt: Some(10),
        ..Script::default()
    };
    let seen = replay_script.seen.clone();
    let reply = Reply::read(serving(replay_script), post(RESPONSES, turn2.to_string())).await;
    assert_eq!(reply.status(), 200);
    let seen = std::mem::take(&mut *seen.lock().unwrap());
    assert!(seen[0].messages.contains("Step 1"), "{}", seen[0].messages);
}

#[tokio::test]
async fn a_streamed_reply_cut_by_the_deadline_ends_incomplete() {
    let cut = || Script {
        steps: &[Say("Hel")],
        until_cancelled: true,
        ..Script::default()
    };
    let (whole, stream) = tokio::join!(
        Reply::read(build_router(hurried(cut())), request(false, "")),
        streamed(build_router(hurried(cut())), ""),
    );
    let (_, whole) = whole.0.split_once("\n\n").unwrap();
    let whole = without_ids(serde_json::from_str(whole).unwrap());
    assert_eq!(whole["status"], "incomplete");
    assert_eq!(
        whole["incomplete_details"],
        json!({"reason": "max_output_tokens"})
    );
    assert_eq!(without_ids(joined(&stream)), whole);
}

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

async fn read_rest(body: ReplyBody, text: &mut String) {
    let rest = tokio::time::timeout(READ_MAX, body.collect()).await;
    let rest = rest.expect("the stream did not end").unwrap().to_bytes();
    text.push_str(std::str::from_utf8(&rest).unwrap());
}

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

#[tokio::test]
async fn a_request_waiting_for_a_slot_opens_early_and_repeats_in_progress() {
    let script = Script::default();
    let seen = script.seen.clone();
    let state = server(script, pinged);
    let held = take_slot(&state).await;
    let mut body = opened(state.clone()).await;
    let mut text = String::new();
    // Created (seq 0), initial in_progress (seq 1), and at least one keepalive in_progress (seq 2).
    read_until(&mut body, &mut text, |t| {
        t.matches("event: response.in_progress\n").count() >= 2
    })
    .await;
    assert!(text.starts_with("event: response.created\n"), "{text}");
    assert!(seen.lock().unwrap().iter().all(|s| s.call == "prepare"));
    drop(held);
    read_rest(body, &mut text).await;
    let evs = events(&text);
    assert_eq!(
        joined(&evs)["output"][0]["content"][0]["text"],
        "Hello world"
    );
}

#[tokio::test]
async fn a_quiet_generation_repeats_in_progress() {
    let (release, hold) = mpsc::channel();
    let script = Script {
        steps: &[Say("a"), Say("b")],
        hold: Some(Mutex::new(hold)),
        ..Script::default()
    };
    let mut body = opened(server(script, pinged)).await;
    let mut text = String::new();
    read_until(&mut body, &mut text, |t| {
        t.contains("response.output_text.delta")
            && t.matches("event: response.in_progress\n").count() >= 2
    })
    .await;
    assert!(!text.contains("response.completed"), "{text}");
    release.send(()).unwrap();
    read_rest(body, &mut text).await;
    let evs = events(&text);
    assert_eq!(joined(&evs)["output"][0]["content"][0]["text"], "ab");
}

#[tokio::test(start_paused = true)]
async fn a_server_set_to_send_no_keep_alive_repeats_nothing() {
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
    assert_eq!(sent, ["response.created", "response.in_progress"]);
}

#[tokio::test]
async fn what_admission_refuses_is_an_http_error_though_stream_is_true() {
    for (script, extra, status, code) in [
        (
            Script::default as fn() -> Script,
            r#","temperature":3"#,
            400,
            Value::Null,
        ),
        (
            || Script::counting(5000),
            "",
            400,
            json!("context_length_exceeded"),
        ),
        (
            || Script {
                unready: Some("template broke"),
                ..Script::default()
            },
            "",
            500,
            Value::Null,
        ),
    ] {
        let reply = Reply::read(serving(script()), request(true, extra)).await;
        assert_eq!(reply.status(), status, "{}", reply.0);
        assert!(
            reply.0.contains("content-type: application/json"),
            "{}",
            reply.0
        );
        let (_, body) = reply.0.split_once("\n\n").unwrap();
        let body: Value = serde_json::from_str(body).unwrap();
        if status == 400 {
            assert_eq!(body["error"]["code"], code);
        } else {
            assert_eq!(body["error"]["type"], "server_error");
        }
    }
}

#[track_caller]
fn failed(events: &[(String, Value)], code: &str, message: &str) {
    let names: Vec<&str> = events.iter().map(|(name, _)| name.as_str()).collect();
    assert_eq!(names.first(), Some(&"response.created"), "{names:?}");
    assert_eq!(names.last(), Some(&"response.failed"), "{names:?}");
    let ends = |n: &&str| {
        [
            "response.failed",
            "response.completed",
            "response.incomplete",
        ]
        .contains(n)
    };
    assert_eq!(names.iter().filter(|n| ends(n)).count(), 1, "{names:?}");
    let resp = &events.last().unwrap().1["response"];
    assert_eq!(resp["status"], "failed");
    assert_eq!(resp["error"]["code"], code, "{resp}");
    let said = resp["error"]["message"].as_str().unwrap();
    assert!(said.starts_with(message), "{said}");
}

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
async fn a_fault_after_the_stream_opened_is_one_response_failed_event() {
    let fails = |steps, end| Script {
        steps,
        end: Err(end),
        ..Script::default()
    };
    let internal = "internal server error";
    for (script, code, message) in [
        (
            fails(&[], || anyhow::anyhow!("boom")),
            "server_error",
            internal,
        ),
        (
            fails(&[Say("Hel")], || anyhow::anyhow!("boom")),
            "server_error",
            internal,
        ),
        (
            fails(&[Say("Hel")], || panic!("scripted panic")),
            "server_error",
            internal,
        ),
        (
            fails(&[], || {
                ContextLengthExceeded::reply_too_long("input", 100, 90, 16, true).into()
            }),
            "context_length_exceeded",
            "This model's maximum context length is 100 tokens.",
        ),
    ] {
        let state = server(script, |_| {});
        let evs = streamed(build_router(state.clone()), "").await;
        failed(&evs, code, message);
        released(&state).await;
    }
}

#[tokio::test]
async fn a_request_refused_a_slot_is_told_in_its_stream() {
    let timed = hurried(Script::default());
    let held = take_slot(&timed).await;
    let evs = streamed(build_router(timed.clone()), "").await;
    failed(
        &evs,
        "server_error",
        "request deadline exceeded while waiting for a slot",
    );
    drop(held);
    released(&timed).await;

    let closed = server(Script::default(), |_| {});
    closed.manager.models()[0].slots.close();
    let evs = streamed(build_router(closed), "").await;
    failed(&evs, "server_error", "server shutting down");
}

#[tokio::test]
async fn custom_tool_calls_stream_input_delta_and_done_and_join_into_unstreamed() {
    const RAW_PATCH: &str = "*** Begin Patch\n*** Add File: hi.txt\n+hi\n*** End Patch";
    let extra = r#","tools":[{"type":"custom","name":"apply_patch","format":{"type":"grammar","syntax":"lark","definition":"start: /[^z]+/"}}],"tool_choice":{"type":"custom","name":"apply_patch"}"#;
    let mk_script = || Script {
        steps: &[CustomCall("apply_patch", RAW_PATCH)],
        ..Script::default()
    };
    let (whole, stream) = both(mk_script, extra).await;
    assert_eq!(stream, whole);
    assert_eq!(whole["output"][0]["type"], "custom_tool_call");
    assert_eq!(whole["output"][0]["name"], "apply_patch");
    assert_eq!(whole["output"][0]["input"], RAW_PATCH);

    let evs = streamed(serving(mk_script()), extra).await;
    let names: Vec<&str> = evs.iter().map(|(n, _)| n.as_str()).collect();
    assert_eq!(
        names,
        [
            "response.created",
            "response.in_progress",
            "response.output_item.added",
            "response.custom_tool_call_input.delta",
            "response.custom_tool_call_input.done",
            "response.output_item.done",
            "response.completed",
        ]
    );
    assert_eq!(evs[2].1["item"]["type"], "custom_tool_call");
    assert_eq!(evs[2].1["item"]["input"], "");
    assert_eq!(evs[3].1["delta"], RAW_PATCH);
    assert_eq!(evs[4].1["input"], RAW_PATCH);
    assert_eq!(evs[5].1["item"]["status"], "completed");
    assert_eq!(evs[5].1["item"]["input"], RAW_PATCH);
}

#[tokio::test]
async fn a_client_that_leaves_the_queue_gives_its_place_up_at_once() {
    let script = Script::default();
    let seen = script.seen.clone();
    let state = server(script, |_| {});
    let _held = take_slot(&state).await;
    let mut body = opened(state.clone()).await;
    let mut text = String::new();
    read_until(&mut body, &mut text, |t| t.contains("response.in_progress")).await;
    until("never queued", || {
        state.stats.queued.load(Ordering::Relaxed) == 1
    })
    .await;
    drop(body);
    until("still queued", || {
        state.stats.queued.load(Ordering::Relaxed) == 0
    })
    .await;
    let counted = Counted::read(build_router(state.clone())).await;
    assert_eq!(counted, Counted::CANCELLED);
    assert!(seen.lock().unwrap().iter().all(|s| s.call == "prepare"));
    assert_eq!(state.stats.active.load(Ordering::Relaxed), 0);
}
