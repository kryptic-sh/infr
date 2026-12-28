//! Every kind of error the generation routes answer, but for the key, host, body-size and route
//! checks, which `routes_tests` covers for every route.

use super::*;
use crate::tests::{capture_log, logged};
use crate::unsupported::ECHOED_KEY_CAPACITY;

async fn answer(path: &str, body: String) -> Reply {
    Reply::read(serving(Script::default()), post(path, body)).await
}

#[tokio::test]
async fn a_field_at_fault_is_named_in_param() {
    for (extra, param, message) in [
        (
            r#","temperature":3"#,
            "temperature",
            "temperature must be between 0 and 2, got 3",
        ),
        (
            r#","n":2"#,
            "n",
            "n: returning 2 choices is not supported by this server",
        ),
        (
            r#","top_logprobs":1"#,
            "top_logprobs",
            "top_logprobs requires logprobs to be set to true",
        ),
        (
            r#","stream_options":{"include_usage":true}"#,
            "stream_options",
            "stream_options is only valid when stream is true",
        ),
        (
            r#","stop":["a","b","c","d","e"]"#,
            "stop",
            "at most 4 stop sequences are supported, got 5",
        ),
        (
            r#","tool_choice":"required""#,
            "tool_choice",
            r#"tool_choice \"required\" requires a non-empty `tools` array; none was supplied"#,
        ),
    ] {
        answer(CHAT, chat_body(extra))
            .await
            .is_json(400, &invalid(message, &format!(r#""{param}""#), "null"));
    }
    for (body, message) in [
        (
            r#"{"model":"m","messages":[]}"#,
            "messages must contain at least one message",
        ),
        (
            r#"{"model":"m","messages":[{"role":"user","content":[{"type":"image_url"}]}]}"#,
            "a `image_url` content part is not supported yet",
        ),
    ] {
        answer(CHAT, body.to_owned())
            .await
            .is_json(400, &invalid(message, r#""messages""#, "null"));
    }
    for (body, param, message) in [
        (
            completion_body(r#","suffix":"x""#),
            "suffix",
            "suffix is not supported; put the model's FIM tokens in the prompt",
        ),
        (
            completion_body(r#","best_of":2"#),
            "best_of",
            "only best_of = 1 is supported",
        ),
        (
            r#"{"model":"m","prompt":[1,2]}"#.to_owned(),
            "prompt",
            "token-array prompts are not supported; send the prompt as text",
        ),
    ] {
        answer(TEXT, body)
            .await
            .is_json(400, &invalid(message, &format!(r#""{param}""#), "null"));
    }
}

#[tokio::test]
async fn a_bias_past_the_vocabulary_is_refused_on_both_routes() {
    let extra = r#","logit_bias":{"1000":1}"#;
    let body = invalid(
        "logit_bias names token 1000, but the model's vocabulary has 1000 tokens",
        r#""logit_bias""#,
        "null",
    );
    for extra in [extra.to_owned(), format!(r#"{extra},"stream":true"#)] {
        chat_reply(Script::default(), &extra)
            .await
            .is_json(400, &body);
        completion_reply(Script::default(), &extra)
            .await
            .is_json(400, &body);
    }
}

#[tokio::test]
async fn an_unknown_response_format_type_is_refused() {
    let body = invalid(
        r#"response_format type must be \"text\", \"json_object\" or \"json_schema\", got \"xml\""#,
        r#""response_format""#,
        "null",
    );
    let extra = r#","response_format":{"type":"xml"}"#;
    for extra in [extra.to_owned(), format!(r#"{extra},"stream":true"#)] {
        chat_reply(Script::default(), &extra)
            .await
            .is_json(400, &body);
    }
}

#[tokio::test]
async fn a_body_that_does_not_parse_is_a_400_naming_no_param() {
    let chat_without_messages = r#"{"model":"m"}"#;
    for (path, body, message) in [
        (
            CHAT,
            "{not json".to_owned(),
            "Failed to parse the request body as JSON: key must be a string at line 1 column 2",
        ),
        (
            CHAT,
            chat_without_messages.to_owned(),
            "Failed to deserialize the JSON body into the target type: missing field `messages` \
             at line 1 column 13",
        ),
    ] {
        answer(path, body)
            .await
            .is_json(400, &invalid(message, "null", "null"));
    }
}

#[tokio::test]
async fn a_null_optional_field_is_answered_as_an_absent_one() {
    for (path, extra) in [
        (CHAT, r#","stream":null"#),
        (CHAT, r#","model":null"#),
        (TEXT, r#","stream":null"#),
        (TEXT, r#","echo":null"#),
    ] {
        let plain = answer(path, body_for(path, "")).await;
        // A second `model` would be a duplicate field.
        let body = body_for(path, extra).replacen(
            r#""model":"m","#,
            "",
            usize::from(extra.contains("model")),
        );
        assert_eq!(plain.status(), 200, "{path} {extra}");
        assert_eq!(answer(path, body).await.0, plain.0, "{path} {extra}");
    }
    for path in [CHAT, TEXT] {
        let extra = r#","stream":true,"stream_options":{"include_usage":null}"#;
        let plain = answer(path, body_for(path, stream_field(true))).await;
        assert_eq!(
            answer(path, body_for(path, extra)).await.0,
            plain.0,
            "{path}"
        );
    }
}

/// An unknown name has always fallen to the default model, and so does no name.
#[tokio::test]
async fn a_request_without_a_model_is_answered_by_the_default() {
    for (path, body) in [
        (CHAT, r#"{"messages":[{"role":"user","content":"hi"}]}"#),
        (TEXT, r#"{"prompt":"Once"}"#),
    ] {
        let reply = answer(path, body.to_owned()).await;
        assert_eq!(reply.status(), 200, "{}", reply.0);
        assert!(reply.0.contains(r#""model":"m""#), "{}", reply.0);
    }
}

#[tokio::test]
async fn a_field_asking_for_what_the_server_cannot_give_is_refused_by_name() {
    for (field, param, detail) in [
        (r#""functions":[{"name":"f"}]"#, "functions", ""),
        (r#""function_call":"auto""#, "function_call", ""),
        (r#""function_call":{"name":"f"}"#, "function_call", ""),
        (
            r#""modalities":["text","audio"]"#,
            "modalities",
            r#" with \"audio\""#,
        ),
        (r#""audio":{"voice":"alloy","format":"wav"}"#, "audio", ""),
        (r#""web_search_options":{}"#, "web_search_options", ""),
        (r#""moderation":{}"#, "moderation", ""),
    ] {
        let message =
            format!("unsupported parameter: {param}{detail} is not supported by this server");
        for stream in ["", r#","stream":true"#] {
            chat_reply(Script::default(), &format!(",{field}{stream}"))
                .await
                .is_json(400, &invalid(&message, &format!(r#""{param}""#), "null"));
        }
    }
}

/// The key is the client's own text, so it comes back on one line and cut.
#[tokio::test]
async fn a_refused_template_kwarg_is_named_on_one_line_and_bounded() {
    let key = "x".repeat(2 * ECHOED_KEY_CAPACITY);
    let field = format!(r#","chat_template_kwargs":{{"a\n{key}":true}}"#);
    let name = format!(
        "chat_template_kwargs.a {}",
        &key[..ECHOED_KEY_CAPACITY - "a ".len()]
    );
    let message = format!("unsupported parameter: {name} is not supported by this server");
    chat_reply(Script::default(), &field)
        .await
        .is_json(400, &invalid(&message, &format!(r#""{name}""#), "null"));
}

#[tokio::test]
async fn a_role_or_call_the_server_does_not_take_is_refused_by_name() {
    for (second, param, message) in [
        (
            r#"{"role":"wizard","content":"hi"}"#,
            "messages[1].role",
            r#"messages[1].role: unknown role \"wizard\"; expected one of system, developer, user, assistant, tool"#,
        ),
        (
            r#"{"role":"function","name":"f","content":"hi"}"#,
            "messages[1].role",
            r#"unsupported parameter: messages[1].role \"function\" is not supported by this server"#,
        ),
        (
            r#"{"role":"assistant","content":null,"function_call":{"name":"f","arguments":"{}"}}"#,
            "messages[1].function_call",
            "unsupported parameter: messages[1].function_call is not supported by this server",
        ),
    ] {
        let body =
            format!(r#"{{"model":"m","messages":[{{"role":"user","content":"hi"}},{second}]}}"#);
        answer(CHAT, body)
            .await
            .is_json(400, &invalid(message, &format!(r#""{param}""#), "null"));
    }
}

#[tokio::test]
async fn a_body_without_a_json_content_type_is_a_415() {
    for path in [CHAT, TEXT] {
        let request = Request::builder()
            .method("POST")
            .uri(path)
            .body(Body::from(chat_body("")))
            .unwrap();
        Reply::read(serving(Script::default()), request)
            .await
            .is_json(
                415,
                &invalid(
                    "Expected request with `Content-Type: application/json`",
                    "null",
                    "null",
                ),
            );
    }
}

/// Refused before the stream starts, so a streamed request gets the same `400`.
#[tokio::test]
async fn an_over_long_prompt_is_a_400_streamed_or_not() {
    let script = || Script {
        prompt: Some(5000),
        ..Script::default()
    };
    let too_long = |input: &str| {
        invalid(
            &format!(
                "This model's maximum context length is 4096 tokens. However, your {input} \
                 resulted in 5000 tokens. Please reduce the length of the {input}."
            ),
            &format!(r#""{input}""#),
            r#""context_length_exceeded""#,
        )
    };
    for extra in ["", r#","stream":true"#] {
        chat_reply(script(), extra)
            .await
            .is_json(400, &too_long("messages"));
        completion_reply(script(), extra)
            .await
            .is_json(400, &too_long("prompt"));
    }
}

#[tokio::test]
async fn a_failed_preparation_is_a_500_streamed_or_not() {
    let script = || Script {
        unready: Some("template broke"),
        ..Script::default()
    };
    for extra in ["", r#","stream":true"#] {
        chat_reply(script(), extra)
            .await
            .is_json(500, &internal_error());
        completion_reply(script(), extra)
            .await
            .is_json(500, &internal_error());
    }
}

/// A stream has sent its `200` by the time generation fails, so the failure is its last frame
/// before `[DONE]`, whether or not any text went out. A fault of the request's own is the same
/// body it would be as a `400`, naming the route's input field for an over-long prompt.
#[tokio::test]
async fn a_failed_generation_is_an_error_status_or_an_error_frame() {
    /// What makes a failure, its status, and its body for a route's input field.
    type Fault = (fn() -> anyhow::Error, u16, fn(&str) -> String);
    let failures: [Fault; 3] = [
        (|| anyhow::anyhow!("boom"), 500, |_| internal_error()),
        (
            || {
                ParamError {
                    param: "response_format",
                    message: "schema refused".into(),
                }
                .into()
            },
            400,
            |_| invalid("schema refused", r#""response_format""#, "null"),
        ),
        (
            || ContextLengthExceeded::prompt_too_long("messages", 8, 9).into(),
            400,
            |input| {
                invalid(
                    "This model's maximum context length is 8 tokens. However, your messages \
                     resulted in 9 tokens. Please reduce the length of the messages.",
                    &format!(r#""{input}""#),
                    r#""context_length_exceeded""#,
                )
            },
        ),
    ];
    const PARTIAL: &[Step] = &[Say("Hel")];
    let delta = r#"{"id":"chatcmpl-ID","object":"chat.completion.chunk","created":0,"model":"m","choices":[{"index":0,"delta":{"content":"Hel"},"finish_reason":null}]}"#;
    let text = r#"{"id":"cmpl-ID","object":"text_completion","created":0,"model":"m","choices":[{"text":"Hel","index":0,"logprobs":null,"finish_reason":null}]}"#;
    let asked = r#","stream":true,"stream_options":{"include_usage":true}"#;
    for (failure, status, body) in failures {
        let failing = |steps| Script {
            steps,
            end: Err(failure),
            ..Script::default()
        };
        let (chat, completion) = (body("messages"), body("prompt"));
        chat_reply(failing(PARTIAL), "")
            .await
            .is_json(status, &chat);
        completion_reply(failing(PARTIAL), "")
            .await
            .is_json(status, &completion);
        chat_reply(failing(&[]), asked)
            .await
            .is_stream(&[ROLE, &chat, "[DONE]"]);
        chat_reply(failing(PARTIAL), asked)
            .await
            .is_stream(&[ROLE, delta, &chat, "[DONE]"]);
        completion_reply(failing(&[]), asked)
            .await
            .is_stream(&[&completion, "[DONE]"]);
        completion_reply(failing(PARTIAL), asked)
            .await
            .is_stream(&[text, &completion, "[DONE]"]);
    }
}

/// What a generator fails with when the server's stop ended its request before the first token,
/// between two chunks of its prompt or inside one, is a `503`, or the error frame of a stream that
/// has opened.
#[tokio::test]
async fn a_request_the_servers_stop_ended_is_a_503_or_an_error_frame() {
    let stopped = || Script {
        steps: &[],
        end: Err(|| anyhow::Error::new(infr_core::Error::Aborted).context("prefilling")),
        ..Script::default()
    };
    let body = server_error("server shutting down");
    chat_reply(stopped(), "").await.is_json(503, &body);
    completion_reply(stopped(), "").await.is_json(503, &body);
    chat_reply(stopped(), r#","stream":true"#)
        .await
        .is_stream(&[ROLE, &body, "[DONE]"]);
    completion_reply(stopped(), r#","stream":true"#)
        .await
        .is_stream(&[&body, "[DONE]"]);

    let overloaded =
        r#"{"type":"error","error":{"type":"overloaded_error","message":"server shutting down"}}"#;
    for (extra, status) in [("", 503), (r#","stream":true"#, 200)] {
        let request = post(
            "/v1/messages",
            format!(
                r#"{{"model":"m","max_tokens":8,"messages":[{{"role":"user","content":"hi"}}]{extra}}}"#
            ),
        );
        let reply = Reply::read(serving(stopped()), request).await;
        assert_eq!(reply.status(), status, "{}", reply.0);
        assert!(reply.0.contains(overloaded), "{}", reply.0);
    }
}

/// A generator that panics ends the stream as a failure, not as a short reply.
#[tokio::test]
async fn a_panic_during_a_stream_is_an_error_frame() {
    let panicking = || Script {
        steps: &[],
        end: Err(|| panic!("scripted panic")),
        ..Script::default()
    };
    let error = internal_error();
    chat_reply(panicking(), r#","stream":true"#)
        .await
        .is_stream(&[ROLE, &error, "[DONE]"]);
    completion_reply(panicking(), r#","stream":true"#)
        .await
        .is_stream(&[&error, "[DONE]"]);
}

#[tokio::test]
async fn a_server_with_no_engine_answers_500() {
    let headless = || build_router(AppState::headless("m", Arc::new(Config::default())));
    let error = internal_error();
    for (path, opening) in [(CHAT, &[ROLE][..]), (TEXT, &[][..])] {
        Reply::read(headless(), post(path, body_for(path, "")))
            .await
            .is_json(500, &error);
        let frames = [opening, &[error.as_str(), "[DONE]"]].concat();
        Reply::read(headless(), post(path, body_for(path, stream_field(true))))
            .await
            .is_stream(&frames);
    }
}

/// A failure's detail, which is for the log: here a path.
const DETAIL: &str = "/srv/models/a-detail-for-the-log.gguf";

/// The reply's status and body as sent, the request's id included.
async fn sent(script: Script, path: &str, stream: bool) -> (u16, String) {
    let request = post(path, body_for(path, stream_field(stream)));
    let reply = serving(script).oneshot(request).await.unwrap();
    let status = reply.status().as_u16();
    let bytes = reply.into_body().collect().await.unwrap().to_bytes();
    (status, String::from_utf8(bytes.to_vec()).unwrap())
}

/// Wherever a request fails for a reason of the server's own, the reply holds the request's id
/// and none of the detail, and the log holds the detail under that id, at `error`.
#[tokio::test]
async fn a_server_failure_logs_its_detail_under_the_id_it_answers() {
    capture_log();
    type Fault = (&'static str, fn() -> Script);
    let faults: [Fault; 4] = [
        ("preparation error", || Script {
            unready: Some(DETAIL),
            ..Script::default()
        }),
        ("preparation panic", || Script {
            panics_preparing: Some(DETAIL),
            ..Script::default()
        }),
        ("generation error", || Script {
            steps: &[],
            end: Err(|| anyhow::anyhow!("cannot read {DETAIL}").context("loading")),
            ..Script::default()
        }),
        ("generation panic", || Script {
            steps: &[],
            end: Err(|| panic!("cannot read {DETAIL}")),
            ..Script::default()
        }),
    ];
    for (fault, script) in faults {
        for path in [CHAT, TEXT] {
            for stream in [false, true] {
                let case = format!("{fault}, {path}, stream={stream}");
                let (status, body) = sent(script(), path, stream).await;
                // A stream has sent its `200` before generation can fail.
                let streamed = stream && fault.starts_with("generation");
                assert_eq!(status, if streamed { 200 } else { 500 }, "{case}: {body}");
                assert!(!body.contains(DETAIL), "{case}: {body}");
                let ids = values_after(&body, ID_MARKER, |c| c.is_ascii_digit());
                let [id] = ids[..] else {
                    panic!("{case}: one id in {body}");
                };
                let under_id = format!(" req={id} ");
                // A stream's panic is logged by a task that may still be running.
                let waited = Instant::now();
                let found = loop {
                    let line = logged()
                        .into_iter()
                        .find(|l| l.contains(&under_id) && l.contains(DETAIL));
                    if let Some(line) = line {
                        break line;
                    }
                    assert!(
                        waited.elapsed() < script::WAIT_MAX,
                        "{case}: no line under{under_id}holds the detail"
                    );
                    tokio::time::sleep(Duration::from_millis(10)).await;
                };
                assert!(found.contains("level=ERROR "), "{case}: {found}");
            }
        }
    }
}

/// Each pair of faults sits on either side of one step, and the earlier step answers.
#[tokio::test]
async fn the_first_check_to_fail_answers() {
    let long = || Script {
        prompt: Some(5000),
        ..Script::default()
    };
    for (path, body, param) in [
        // The sampling fields, then the messages and tools.
        (
            CHAT,
            r#"{"model":"m","messages":[],"temperature":3}"#,
            "temperature",
        ),
        // The messages and tools, then the routed model.
        (
            CHAT,
            r#"{"model":"m","messages":[],"logit_bias":{"1000":1}}"#,
            "messages",
        ),
        // The routed model, then preparation.
        (
            CHAT,
            r#"{"model":"m","messages":[{"role":"user","content":"hi"}],"logit_bias":{"1000":1}}"#,
            "logit_bias",
        ),
        // The fields only completions has, then the prompt.
        (TEXT, r#"{"model":"m","prompt":[1],"suffix":"x"}"#, "suffix"),
        // The prompt, then the sampling fields.
        (
            TEXT,
            r#"{"model":"m","prompt":[1],"temperature":3}"#,
            "prompt",
        ),
        // The sampling fields, then the routed model.
        (
            TEXT,
            r#"{"model":"m","prompt":"Once","temperature":3,"logit_bias":{"1000":1}}"#,
            "temperature",
        ),
        // The routed model, then preparation.
        (
            TEXT,
            r#"{"model":"m","prompt":"Once","logit_bias":{"1000":1}}"#,
            "logit_bias",
        ),
    ] {
        let reply = Reply::read(serving(long()), post(path, body)).await;
        assert_eq!(reply.status(), 400, "{body}");
        let want = format!(r#""param":"{param}","#);
        assert!(reply.0.contains(&want), "{body}: {}", reply.0);
    }
}
