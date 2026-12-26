//! `/v1/chat/completions` replies, streamed and not.

use super::*;

const STOP: &str = r#"{"id":"chatcmpl-ID","object":"chat.completion.chunk","created":0,"model":"m","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}"#;

const TOOL_CALLS: &str = r#"{"id":"chatcmpl-ID","object":"chat.completion.chunk","created":0,"model":"m","choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]}"#;

const HELLO: &str = r#"{"id":"chatcmpl-ID","object":"chat.completion.chunk","created":0,"model":"m","choices":[{"index":0,"delta":{"content":"Hello"},"finish_reason":null}]}"#;

const WORLD: &str = r#"{"id":"chatcmpl-ID","object":"chat.completion.chunk","created":0,"model":"m","choices":[{"index":0,"delta":{"content":" world"},"finish_reason":null}]}"#;

/// The body of a reply that is not streamed.
fn completion(message: &str, finish: &str) -> String {
    format!(
        r#"{{"id":"chatcmpl-ID","object":"chat.completion","created":0,"model":"m","choices":[{{"index":0,"message":{message},"finish_reason":"{finish}"}}],{USAGE}}}"#
    )
}

const PLAIN: &str = r#"{"role":"assistant","content":"Hello world"}"#;

const TOOLS: &str = r#","tools":[{"type":"function","function":{"name":"weather"}},{"type":"function","function":{"name":"clock"}}]"#;

const ONE_CALL: &[Step] = &[Call("weather", r#"{"city":"Paris"}"#)];

const TWO_CALLS: &[Step] = &[
    Say("Looking."),
    Call("weather", r#"{"city":"Paris"}"#),
    Call("clock", "{}"),
];

const REASONING: &[Step] = &[Think("Hmm."), Say("Yes")];

#[tokio::test]
async fn a_plain_reply_is_the_whole_text_ending_in_stop() {
    chat_reply(Script::default(), "")
        .await
        .is_json(200, &completion(PLAIN, "stop"));
}

#[tokio::test]
async fn a_plain_stream_is_a_role_a_chunk_per_delta_and_stop() {
    chat_reply(Script::default(), r#","stream":true"#)
        .await
        .is_stream(&[ROLE, HELLO, WORLD, STOP, "[DONE]"]);
}

/// The chunks before the last carry no `usage` key at all, where OpenAI's own stream has
/// `"usage":null` in them.
#[tokio::test]
async fn usage_is_a_chunk_of_its_own_only_when_asked_for() {
    let usage = format!(
        r#"{{"id":"chatcmpl-ID","object":"chat.completion.chunk","created":0,"model":"m","choices":[],{USAGE}}}"#
    );
    let asked = r#","stream":true,"stream_options":{"include_usage":true}"#;
    chat_reply(Script::default(), asked)
        .await
        .is_stream(&[ROLE, HELLO, WORLD, STOP, &usage, "[DONE]"]);
    let declined = r#","stream":true,"stream_options":{"include_usage":false}"#;
    chat_reply(Script::default(), declined)
        .await
        .is_stream(&[ROLE, HELLO, WORLD, STOP, "[DONE]"]);
}

#[tokio::test]
async fn reasoning_goes_in_its_own_field() {
    chat_reply(Script::playing(REASONING), "").await.is_json(
        200,
        &completion(
            r#"{"role":"assistant","content":"Yes","reasoning_content":"Hmm."}"#,
            "stop",
        ),
    );
    chat_reply(Script::playing(REASONING), r#","stream":true"#)
        .await
        .is_stream(&[
            ROLE,
            r#"{"id":"chatcmpl-ID","object":"chat.completion.chunk","created":0,"model":"m","choices":[{"index":0,"delta":{"reasoning_content":"Hmm."},"finish_reason":null}]}"#,
            r#"{"id":"chatcmpl-ID","object":"chat.completion.chunk","created":0,"model":"m","choices":[{"index":0,"delta":{"content":"Yes"},"finish_reason":null}]}"#,
            STOP,
            "[DONE]",
        ]);
}

const WEATHER_CHUNK: &str = r#"{"id":"chatcmpl-ID","object":"chat.completion.chunk","created":0,"model":"m","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"CALL0","type":"function","function":{"name":"weather","arguments":"{\"city\":\"Paris\"}"}}]},"finish_reason":null}]}"#;

const ONE_CALL_MESSAGE: &str = r#"{"role":"assistant","content":null,"tool_calls":[{"index":0,"id":"CALL0","type":"function","function":{"name":"weather","arguments":"{\"city\":\"Paris\"}"}}]}"#;

/// The generator says `stop`; a call overrides it.
#[tokio::test]
async fn a_tool_call_ends_the_reply_as_tool_calls() {
    chat_reply(Script::playing(ONE_CALL), TOOLS)
        .await
        .is_json(200, &completion(ONE_CALL_MESSAGE, "tool_calls"));
    let streamed = format!(r#"{TOOLS},"stream":true"#);
    chat_reply(Script::playing(ONE_CALL), &streamed)
        .await
        .is_stream(&[ROLE, WEATHER_CHUNK, TOOL_CALLS, "[DONE]"]);
}

#[tokio::test]
async fn two_tool_calls_follow_the_text_in_order() {
    let message = r#"{"role":"assistant","content":"Looking.","tool_calls":[{"index":0,"id":"CALL0","type":"function","function":{"name":"weather","arguments":"{\"city\":\"Paris\"}"}},{"index":1,"id":"CALL1","type":"function","function":{"name":"clock","arguments":"{}"}}]}"#;
    chat_reply(Script::playing(TWO_CALLS), TOOLS)
        .await
        .is_json(200, &completion(message, "tool_calls"));
    let streamed = format!(r#"{TOOLS},"stream":true"#);
    chat_reply(Script::playing(TWO_CALLS), &streamed)
        .await
        .is_stream(&[
            ROLE,
            r#"{"id":"chatcmpl-ID","object":"chat.completion.chunk","created":0,"model":"m","choices":[{"index":0,"delta":{"content":"Looking."},"finish_reason":null}]}"#,
            WEATHER_CHUNK,
            r#"{"id":"chatcmpl-ID","object":"chat.completion.chunk","created":0,"model":"m","choices":[{"index":0,"delta":{"tool_calls":[{"index":1,"id":"CALL1","type":"function","function":{"name":"clock","arguments":"{}"}}]},"finish_reason":null}]}"#,
            TOOL_CALLS,
            "[DONE]",
        ]);
}

#[tokio::test]
async fn a_forced_tool_call_has_the_same_shape() {
    for choice in [
        r#""required""#,
        r#"{"type":"function","function":{"name":"weather"}}"#,
    ] {
        let extra = format!(r#"{TOOLS},"tool_choice":{choice}"#);
        chat_reply(Script::playing(ONE_CALL), &extra)
            .await
            .is_json(200, &completion(ONE_CALL_MESSAGE, "tool_calls"));
    }
}

const ENTRY: &str = r#""logprobs":{"content":[{"id":7,"token":"hi","bytes":[104,105],"logprob":-0.25,"top_logprobs":[{"id":9,"token":"ho","bytes":[104,111],"logprob":-1.5}]}]}"#;

#[tokio::test]
async fn logprobs_sit_beside_the_text_they_belong_to() {
    const STEPS: &[Step] = &[Logprob, Say("hi")];
    let body = format!(
        r#"{{"id":"chatcmpl-ID","object":"chat.completion","created":0,"model":"m","choices":[{{"index":0,"message":{{"role":"assistant","content":"hi"}},{ENTRY},"finish_reason":"stop"}}],{USAGE}}}"#
    );
    chat_reply(Script::playing(STEPS), r#","logprobs":true"#)
        .await
        .is_json(200, &body);
    let chunk = format!(
        r#"{{"id":"chatcmpl-ID","object":"chat.completion.chunk","created":0,"model":"m","choices":[{{"index":0,"delta":{{"content":"hi"}},{ENTRY},"finish_reason":null}}]}}"#
    );
    chat_reply(Script::playing(STEPS), r#","logprobs":true,"stream":true"#)
        .await
        .is_stream(&[ROLE, &chunk, STOP, "[DONE]"]);
}

/// Entries that no text follows ride the finish chunk; entries before a call ride its chunk.
#[tokio::test]
async fn logprobs_with_no_text_of_their_own_are_not_lost() {
    const TRAILING: &[Step] = &[Say("hi"), Logprob];
    let text = r#"{"id":"chatcmpl-ID","object":"chat.completion.chunk","created":0,"model":"m","choices":[{"index":0,"delta":{"content":"hi"},"finish_reason":null}]}"#;
    let finish = format!(
        r#"{{"id":"chatcmpl-ID","object":"chat.completion.chunk","created":0,"model":"m","choices":[{{"index":0,"delta":{{}},{ENTRY},"finish_reason":"stop"}}]}}"#
    );
    chat_reply(
        Script::playing(TRAILING),
        r#","logprobs":true,"stream":true"#,
    )
    .await
    .is_stream(&[ROLE, text, &finish, "[DONE]"]);

    const BEFORE_A_CALL: &[Step] = &[Logprob, Call("weather", r#"{"city":"Paris"}"#)];
    let call = format!(
        r#"{{"id":"chatcmpl-ID","object":"chat.completion.chunk","created":0,"model":"m","choices":[{{"index":0,"delta":{{"tool_calls":[{{"index":0,"id":"CALL0","type":"function","function":{{"name":"weather","arguments":"{{\"city\":\"Paris\"}}"}}}}]}},{ENTRY},"finish_reason":null}}]}}"#
    );
    let extra = format!(r#"{TOOLS},"logprobs":true,"stream":true"#);
    chat_reply(Script::playing(BEFORE_A_CALL), &extra)
        .await
        .is_stream(&[ROLE, &call, TOOL_CALLS, "[DONE]"]);
}

#[tokio::test]
async fn a_reply_out_of_budget_ends_as_length() {
    let script = || Script {
        end: Ok(Finish::Length),
        ..Script::default()
    };
    chat_reply(script(), "")
        .await
        .is_json(200, &completion(PLAIN, "length"));
    chat_reply(script(), r#","stream":true"#)
        .await
        .is_stream(&[
            ROLE,
            HELLO,
            WORLD,
            r#"{"id":"chatcmpl-ID","object":"chat.completion.chunk","created":0,"model":"m","choices":[{"index":0,"delta":{},"finish_reason":"length"}]}"#,
            "[DONE]",
        ]);
}

#[tokio::test]
async fn an_empty_reply_has_null_content() {
    chat_reply(Script::playing(&[]), "").await.is_json(
        200,
        &completion(r#"{"role":"assistant","content":null}"#, "stop"),
    );
    chat_reply(Script::playing(&[]), r#","stream":true"#)
        .await
        .is_stream(&[ROLE, STOP, "[DONE]"]);
}

#[tokio::test]
async fn one_choice_asked_for_by_name_is_the_plain_reply() {
    chat_reply(Script::default(), r#","n":1"#)
        .await
        .is_json(200, &completion(PLAIN, "stop"));
}
