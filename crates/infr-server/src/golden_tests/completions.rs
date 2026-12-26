//! `/v1/completions` replies, streamed and not.

use super::*;

/// The `logprobs` of the token `hi`.
const ENTRY: &str = r#"{"content":[{"id":7,"token":"hi","bytes":[104,105],"logprob":-0.25,"top_logprobs":[{"id":9,"token":"ho","bytes":[104,111],"logprob":-1.5}]}]}"#;

/// One streamed chunk.
fn chunk(text: &str, logprobs: &str, finish: &str) -> String {
    format!(
        r#"{{"id":"cmpl-ID","object":"text_completion","created":0,"model":"m","choices":[{{"text":"{text}","index":0,"logprobs":{logprobs},"finish_reason":{finish}}}]}}"#
    )
}

/// The body of a reply that is not streamed.
fn completion(text: &str, logprobs: &str, finish: &str) -> String {
    format!(
        r#"{{"id":"cmpl-ID","object":"text_completion","created":0,"model":"m","choices":[{{"text":"{text}","index":0,"logprobs":{logprobs},"finish_reason":"{finish}"}}],{USAGE}}}"#
    )
}

#[tokio::test]
async fn a_plain_completion_is_a_chunk_per_piece_and_stop() {
    completion_reply(Script::default(), "")
        .await
        .is_json(200, &completion("Hello world", "null", "stop"));
    completion_reply(Script::default(), r#","stream":true"#)
        .await
        .is_stream(&[
            &chunk("Hello", "null", "null"),
            &chunk(" world", "null", "null"),
            &chunk("", "null", r#""stop""#),
            "[DONE]",
        ]);
}

#[tokio::test]
async fn an_echoed_prompt_leads_the_text() {
    completion_reply(Script::default(), r#","echo":true"#)
        .await
        .is_json(200, &completion("OnceHello world", "null", "stop"));
    completion_reply(Script::default(), r#","echo":true,"stream":true"#)
        .await
        .is_stream(&[
            &chunk("Once", "null", "null"),
            &chunk("Hello", "null", "null"),
            &chunk(" world", "null", "null"),
            &chunk("", "null", r#""stop""#),
            "[DONE]",
        ]);
}

#[tokio::test]
async fn completion_usage_is_a_chunk_of_its_own_when_asked_for() {
    let usage = format!(
        r#"{{"id":"cmpl-ID","object":"text_completion","created":0,"model":"m","choices":[],{USAGE}}}"#
    );
    let asked = r#","stream":true,"stream_options":{"include_usage":true}"#;
    completion_reply(Script::default(), asked)
        .await
        .is_stream(&[
            &chunk("Hello", "null", "null"),
            &chunk(" world", "null", "null"),
            &chunk("", "null", r#""stop""#),
            &usage,
            "[DONE]",
        ]);
}

/// The reply's `logprobs` has the chat route's shape, not the legacy one.
#[tokio::test]
async fn completion_logprobs_sit_beside_their_text() {
    const STEPS: &[Step] = &[Logprob, Say("hi")];
    completion_reply(Script::playing(STEPS), r#","logprobs":1"#)
        .await
        .is_json(200, &completion("hi", ENTRY, "stop"));
    completion_reply(Script::playing(STEPS), r#","logprobs":1,"stream":true"#)
        .await
        .is_stream(&[
            &chunk("hi", ENTRY, "null"),
            &chunk("", "null", r#""stop""#),
            "[DONE]",
        ]);
}

#[tokio::test]
async fn completion_logprobs_with_no_text_ride_the_finish_chunk() {
    const TRAILING: &[Step] = &[Say("hi"), Logprob];
    completion_reply(Script::playing(TRAILING), r#","logprobs":1,"stream":true"#)
        .await
        .is_stream(&[
            &chunk("hi", "null", "null"),
            &chunk("", ENTRY, r#""stop""#),
            "[DONE]",
        ]);
}

#[tokio::test]
async fn a_completion_out_of_budget_ends_as_length() {
    let script = || Script {
        end: Ok(Finish::Length),
        ..Script::default()
    };
    completion_reply(script(), "")
        .await
        .is_json(200, &completion("Hello world", "null", "length"));
    completion_reply(script(), r#","stream":true"#)
        .await
        .is_stream(&[
            &chunk("Hello", "null", "null"),
            &chunk(" world", "null", "null"),
            &chunk("", "null", r#""length""#),
            "[DONE]",
        ]);
}

#[tokio::test]
async fn an_empty_completion_is_empty_text() {
    completion_reply(Script::playing(&[]), "")
        .await
        .is_json(200, &completion("", "null", "stop"));
    completion_reply(Script::playing(&[]), r#","stream":true"#)
        .await
        .is_stream(&[&chunk("", "null", r#""stop""#), "[DONE]"]);
}
