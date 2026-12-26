//! Every kind of error the generation routes answer, but for the key, host, body-size and route
//! checks, which `routes_tests` covers for every route.

use super::*;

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
    let chat_without_model = r#"{"messages":[{"role":"user","content":"hi"}]}"#;
    for (path, body, message) in [
        (
            CHAT,
            "{not json".to_owned(),
            "Failed to parse the request body as JSON: key must be a string at line 1 column 2",
        ),
        (
            CHAT,
            chat_without_model.to_owned(),
            "Failed to deserialize the JSON body into the target type: missing field `model` \
             at line 1 column 45",
        ),
    ] {
        answer(path, body)
            .await
            .is_json(400, &invalid(message, "null", "null"));
    }
}

/// Known gap: OpenAI allows `null` for both, and neither parses.
#[tokio::test]
async fn a_null_stream_or_echo_is_refused_for_now() {
    for (path, body, message) in [
        (
            CHAT,
            chat_body(r#","stream":null"#),
            "Failed to deserialize the JSON body into the target type: stream: invalid type: \
             null, expected a boolean at line 1 column 70",
        ),
        (
            TEXT,
            completion_body(r#","echo":null"#),
            "Failed to deserialize the JSON body into the target type: echo: invalid type: \
             null, expected a boolean at line 1 column 40",
        ),
    ] {
        answer(path, body)
            .await
            .is_json(400, &invalid(message, "null", "null"));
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
            .is_json(500, &server_error("template broke"));
        completion_reply(script(), extra)
            .await
            .is_json(500, &server_error("template broke"));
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
        (|| anyhow::anyhow!("boom"), 500, |_| server_error("boom")),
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
            || {
                ContextLengthExceeded {
                    message: "too long".into(),
                }
                .into()
            },
            400,
            |input| {
                invalid(
                    "too long",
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

/// A generator that panics ends the stream as a failure, not as a short reply.
#[tokio::test]
async fn a_panic_during_a_stream_is_an_error_frame() {
    let panicking = || Script {
        steps: &[],
        end: Err(|| panic!("scripted panic")),
        ..Script::default()
    };
    let error = server_error("internal error: generation ended without a terminal frame");
    chat_reply(panicking(), r#","stream":true"#)
        .await
        .is_stream(&[ROLE, &error, "[DONE]"]);
    completion_reply(panicking(), r#","stream":true"#)
        .await
        .is_stream(&[&error, "[DONE]"]);
}

#[tokio::test]
async fn a_server_with_no_engine_says_so() {
    let headless = || build_router(AppState::headless("m", Arc::new(Config::default())));
    let error = server_error("no engine loaded");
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
