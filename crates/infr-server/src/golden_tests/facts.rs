//! What a generator reports of how its reply ended, as the routes pass it on: the stop
//! sequence, a full context, the reasoning's tokens and the first token's time.

use super::*;

/// The finishing frame or body of each route names a full context, and only a full context.
#[tokio::test]
async fn a_reply_cut_by_the_context_says_so() {
    let plain = [
        (Finish::Length, ""),
        (Finish::ContextFull, r#","context_full":true"#),
    ];
    for (end, field) in plain {
        let script = || Script {
            end: Ok(end),
            ..Script::default()
        };
        let chat = chat_reply(script(), "").await;
        let choice = format!(
            r#""message":{{"role":"assistant","content":"Hello world"}},"finish_reason":"length"{field}}}]"#
        );
        assert!(chat.0.contains(&choice), "{}", chat.0);
        let text = completion_reply(script(), "").await;
        let choice = format!(
            r#""choices":[{{"text":"Hello world","index":0,"logprobs":null,"finish_reason":"length"{field}}}]"#
        );
        assert!(text.0.contains(&choice), "{}", text.0);

        let stream = stream_field(true);
        let chat = chat_reply(script(), stream).await;
        let last = format!(r#""delta":{{}},"finish_reason":"length"{field}}}]}}"#);
        assert!(chat.0.contains(&last), "{}", chat.0);
        // The frames before the last carry no such field.
        assert_eq!(
            chat.0.matches("context_full").count(),
            usize::from(!field.is_empty())
        );
        let text = completion_reply(script(), stream).await;
        assert_eq!(
            text.0.matches(r#""context_full":true"#).count(),
            usize::from(!field.is_empty())
        );
        assert_eq!(
            text.0.matches("context_full").count(),
            usize::from(!field.is_empty())
        );
    }
}

/// A tool call still finishes the reply as one, whatever else ended it.
#[tokio::test]
async fn a_reply_with_a_call_reports_no_full_context() {
    for stream in [false, true] {
        let script = Script {
            steps: &[Call("weather", "{}")],
            end: Ok(Finish::ContextFull),
            ..Script::default()
        };
        let reply = chat_reply(script, stream_field(stream)).await;
        assert!(
            reply.0.contains(r#""finish_reason":"tool_calls""#),
            "{}",
            reply.0
        );
        assert!(!reply.0.contains("context_full"), "{}", reply.0);
    }
}

/// The deadline cuts nothing from a reply the context had already ended.
#[tokio::test]
async fn a_deadline_leaves_a_full_context_reported() {
    let mut cfg = Config::default();
    cfg.serve.request_timeout_secs = 1;
    let cfg = Arc::new(cfg);
    for path in [CHAT, TEXT] {
        for stream in [false, true] {
            let script = Script {
                end: Ok(Finish::ContextFull),
                until_cancelled: true,
                ..Script::default()
            };
            let state = AppState::new(Arc::new(script), "m", 1, cfg.clone());
            let request = post(path, body_for(path, stream_field(stream)));
            let reply = Reply::read(build_router(state), request).await;
            assert!(
                reply.0.contains(r#""context_full":true"#),
                "{path}, stream {stream}: {}",
                reply.0
            );
        }
    }
}

/// A stop sequence that ended the reply is reported as one, though the deadline passed too.
#[tokio::test]
async fn a_deadline_leaves_a_matched_stop_sequence_reported() {
    let mut cfg = Config::default();
    cfg.serve.request_timeout_secs = 1;
    let cfg = Arc::new(cfg);
    for path in [CHAT, TEXT] {
        for stream in [false, true] {
            let script = Script {
                end: Ok(Finish::StopSequence(0)),
                until_cancelled: true,
                ..Script::default()
            };
            let state = AppState::new(Arc::new(script), "m", 1, cfg.clone());
            let extra = format!(r#"{},"stop":["END"]"#, stream_field(stream));
            let request = post(path, body_for(path, &extra));
            let reply = Reply::read(build_router(state), request).await;
            assert!(
                reply.0.contains(r#""finish_reason":"stop""#),
                "{path}, stream {stream}: {}",
                reply.0
            );
        }
    }
}

/// A stop sequence is `stop` on the wire, with nothing added to today's replies.
#[tokio::test]
async fn a_matched_stop_sequence_adds_nothing_to_a_reply() {
    for path in [CHAT, TEXT] {
        for stream in [false, true] {
            let extra = format!(r#"{},"stop":["END"]"#, stream_field(stream));
            let mut replies = Vec::new();
            for end in [Finish::Stop, Finish::StopSequence(0)] {
                let script = Script {
                    end: Ok(end),
                    ..Script::default()
                };
                let request = post(path, body_for(path, &extra));
                replies.push(Reply::read(serving(script), request).await.0);
            }
            assert_eq!(replies[0], replies[1], "{path}, stream {stream}");
        }
    }
}

/// The chat route reports the reasoning's tokens, whole and in the streamed usage chunk, and
/// leaves the field off a reply with none.
#[tokio::test]
async fn usage_counts_the_reasoning_tokens() {
    let detail = r#""prompt_tokens_details":{"cached_tokens":2},"completion_tokens_details":{"reasoning_tokens":3}}"#;
    let asked = r#","stream":true,"stream_options":{"include_usage":true}"#;
    for extra in ["", asked] {
        let script = Script {
            steps: &[Think("hm"), Say("yes")],
            reasoning_tokens: 3,
            ..Script::default()
        };
        let reply = chat_reply(script, extra).await;
        assert!(reply.0.contains(detail), "{}", reply.0);
        let reply = chat_reply(Script::default(), extra).await;
        assert!(reply.0.contains(USAGE), "{}", reply.0);
        assert!(
            !reply.0.contains("completion_tokens_details"),
            "{}",
            reply.0
        );
    }
}

/// How long a signalling generator goes on after its first token.
const REST: Duration = Duration::from_millis(300);

/// The time to first token ends at the generator's signal, on both routes and however the reply
/// arrives: a reply of calls only, or one still held back, hands nothing over until later.
#[tokio::test]
async fn the_time_to_first_token_ends_at_the_signalled_token() {
    let cases: [(&str, &'static [Step], &str); 4] = [
        (CHAT, &[Call("weather", "{}")], ""),
        (
            CHAT,
            &[Call("weather", "{}")],
            r#","tool_choice":"required","tools":[{"type":"function","function":{"name":"weather"}}]"#,
        ),
        (CHAT, &[Say("late")], ""),
        (TEXT, &[Say("late")], ""),
    ];
    for (path, steps, extra) in cases {
        for stream in [false, true] {
            let script = Script {
                steps,
                first_token_then: Some(REST),
                ..Script::default()
            };
            let router = serving(script);
            let extra = format!("{extra}{}", stream_field(stream));
            let request = post(path, body_for(path, &extra));
            assert_eq!(Reply::read(router.clone(), request).await.status(), 200);
            let metrics = Reply::read(router, get_request("/metrics")).await.0;
            let sum = |name: &str| -> f64 {
                let prefix = format!("{name}_sum ");
                let line = metrics.lines().find_map(|l| l.strip_prefix(&prefix));
                line.unwrap().parse().unwrap()
            };
            let apart =
                sum("infr_request_duration_seconds") - sum("infr_time_to_first_token_seconds");
            // The whole rest follows the token; half of it leaves room for the clocks.
            assert!(apart > REST.as_secs_f64() / 2.0, "{path} {extra}: {apart}");
        }
    }
}
