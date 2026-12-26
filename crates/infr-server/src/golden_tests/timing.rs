//! What shows only with time: frames that arrive during generation, deadlines and shutdown.

use super::*;
use std::sync::{Mutex, mpsc};

/// The deadline of a hurried server, whole seconds. It starts before preparation, so it leaves
/// a loaded machine room to get to the step under test.
const DEADLINE_SECS: u64 = 2;

/// A server with a short request deadline.
fn hurried(script: Script) -> AppState {
    let mut cfg = Config::default();
    cfg.serve.request_timeout_secs = DEADLINE_SECS;
    AppState::new(Arc::new(script), "m", 1, Arc::new(cfg))
}

#[tokio::test]
async fn a_frame_arrives_while_the_generation_goes_on() {
    // The frames that are due once the stub has produced its first delta.
    for (path, due) in [(CHAT, 2), (TEXT, 1)] {
        let (release, hold) = mpsc::channel();
        let script = Script {
            hold: Some(Mutex::new(hold)),
            ..Script::default()
        };
        let request = post(path, body_for(path, stream_field(true)));
        let resp = serving(script).oneshot(request).await.unwrap();
        let mut body = resp.into_body();
        let mut text = String::new();
        while text.matches("data: ").count() < due {
            let frame = tokio::time::timeout(Duration::from_secs(5), body.frame())
                .await
                .expect("nothing arrived while the generator was held");
            let data = frame.unwrap().unwrap().into_data().unwrap();
            text.push_str(std::str::from_utf8(&data).unwrap());
        }
        assert!(text.contains("Hello") && !text.contains("world"), "{text}");
        release.send(()).unwrap();
        let rest = tokio::time::timeout(READ_MAX, body.collect())
            .await
            .expect("the released stream did not end");
        let rest = rest.unwrap().to_bytes();
        assert!(rest.ends_with(b"data: [DONE]\n\n"), "{rest:?}");
    }
}

fn unfinished(steps: &'static [Step]) -> Router {
    build_router(hurried(Script {
        steps,
        until_cancelled: true,
        ..Script::default()
    }))
}

#[tokio::test]
async fn a_completion_cut_by_the_deadline_ends_as_length() {
    let router = unfinished(&[Say("Hel")]);
    let reply = Reply::read(router, post(TEXT, completion_body(""))).await;
    reply.is_json(
        200,
        &format!(
            r#"{{"id":"cmpl-ID","object":"text_completion","created":0,"model":"m","choices":[{{"text":"Hel","index":0,"logprobs":null,"finish_reason":"length"}}],{USAGE}}}"#
        ),
    );
}

#[tokio::test]
async fn a_completion_stream_cut_by_the_deadline_ends_as_length() {
    let chunk = |text: &str, finish: &str| {
        format!(
            r#"{{"id":"cmpl-ID","object":"text_completion","created":0,"model":"m","choices":[{{"text":"{text}","index":0,"logprobs":null,"finish_reason":{finish}}}]}}"#
        )
    };
    let request = post(TEXT, completion_body(stream_field(true)));
    let reply = Reply::read(unfinished(&[Say("Hel")]), request).await;
    reply.is_stream(&[&chunk("Hel", "null"), &chunk("", r#""length""#), "[DONE]"]);
}

#[tokio::test]
async fn a_tool_call_wins_over_the_deadline() {
    const STEPS: &[Step] = &[Call("weather", "{}")];
    let extra = r#","tools":[{"type":"function","function":{"name":"weather"}}]"#;
    let streamed = format!(r#"{extra},"stream":true"#);
    let (whole, stream) = tokio::join!(
        Reply::read(unfinished(STEPS), post(CHAT, chat_body(extra))),
        Reply::read(unfinished(STEPS), post(CHAT, chat_body(&streamed))),
    );
    for reply in [whole, stream] {
        assert!(
            reply.0.contains(r#""finish_reason":"tool_calls""#),
            "{}",
            reply.0
        );
        assert!(!reply.0.contains(r#""finish_reason":"length""#));
    }
}

#[tokio::test]
async fn a_request_that_times_out_in_a_queue_answers_504() {
    let cases = [CHAT, TEXT].into_iter().flat_map(|path| {
        [false, true].into_iter().flat_map(move |stream| {
            ["waiting for a slot", "waiting to prepare"].map(move |stage| (path, stream, stage))
        })
    });
    let checks = cases.map(|(path, stream, stage)| async move {
        let state = hurried(Script::default());
        let queue = match stage {
            "waiting for a slot" => state.models[0].slots.clone(),
            _ => state.models[0].prepares.clone(),
        };
        let _held = queue.acquire_owned().await.unwrap();
        let router = build_router(state);
        let request = post(path, body_for(path, stream_field(stream)));
        let case = format!("{path}, stream {stream}, {stage}");
        let body = server_error(&format!("request deadline exceeded while {stage}"));
        let reply = Reply::read(router.clone(), request).await;
        assert_eq!(reply.0, Reply::json(504, &body), "{case}");
        assert_eq!(Counted::read(router).await, Counted::FAILED, "{case}");
    });
    futures_util::future::join_all(checks).await;
}

#[tokio::test]
async fn a_server_shutting_down_answers_503() {
    for path in [CHAT, TEXT] {
        for stream in [false, true] {
            let state = AppState::new(
                Arc::new(Script::default()),
                "m",
                1,
                Arc::new(Config::default()),
            );
            state.models[0].slots.close();
            let request = post(path, body_for(path, stream_field(stream)));
            let reply = Reply::read(build_router(state), request).await;
            let want = Reply::json(503, &server_error("server shutting down"));
            assert_eq!(reply.0, want, "{path}, stream {stream}");
        }
    }
}
