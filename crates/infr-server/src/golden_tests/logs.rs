//! The lines a request leaves in the log.

use super::*;
use crate::tests::{capture_log, logged};

/// Send `body` to `path` of a server hosting `script` as `model`, a name no other test uses, and
/// return the lines of its request: those sharing the `req` of the line that names the model.
async fn lines_of(script: Script, model: &str, path: &str, body: String) -> Vec<String> {
    capture_log();
    let state = AppState::new(Arc::new(script), model, 1, Arc::new(Config::default()));
    Reply::read(build_router(state), post(path, body)).await;
    let needle = format!("model={model:?} ");
    let mut lines = logged();
    let Some(arrival) = lines.iter().find(|l| l.contains(&needle)) else {
        return Vec::new();
    };
    let req = format!(" req={} ", field(arrival, "req"));
    lines.retain(|l| l.contains(&req));
    lines
}

/// The value of `key` in a captured line, for one without spaces.
fn field<'a>(line: &'a str, key: &str) -> &'a str {
    let (_, rest) = line.split_once(&format!(" {key}=")).expect(key);
    rest.split_once(' ').unwrap().0
}

/// `line` holds the fields of `want`, the `varying` keys, and nothing else.
#[track_caller]
fn holds(line: &str, want: &[String], varying: &[&str]) {
    let mut rest = line.to_owned();
    for level in ["level=INFO ", "level=WARN "] {
        rest = rest.replacen(level, "", 1);
    }
    for key in varying {
        let pair = format!("{key}={} ", field(line, key));
        rest = rest.replacen(&pair, "", 1);
    }
    for pair in want {
        let pair = format!("{pair} ");
        assert!(rest.contains(&pair), "{pair:?} in {line:?}");
        rest = rest.replacen(&pair, "", 1);
    }
    assert_eq!(rest, "", "more than expected in {line:?}");
}

fn strings(fields: &[&str]) -> Vec<String> {
    fields.iter().map(|f| (*f).to_owned()).collect()
}

#[tokio::test]
async fn a_request_logs_its_arrival_and_its_end() {
    for (path, stream, finish) in [
        (CHAT, false, "stop"),
        (CHAT, true, "tool_calls"),
        (TEXT, false, "length"),
        (TEXT, true, "stop"),
    ] {
        let model = format!("log-{finish}-{}-{stream}", path.len());
        let script = Script {
            steps: match finish {
                "tool_calls" => &[Call("weather", "{}")],
                _ => &[Say("Hi")],
            },
            end: Ok(match finish {
                "length" => Finish::Length,
                _ => Finish::Stop,
            }),
            prompt: Some(11),
            ..Script::default()
        };
        let (request, messages, chars) = match path {
            CHAT => (
                r#""messages":[{"role":"system","content":"Be"},{"role":"user","content":"hey"}]"#,
                2,
                5,
            ),
            _ => (r#""prompt":"Once""#, 1, 4),
        };
        let body = format!(
            r#"{{"model":"{model}",{request},"max_tokens":9{}}}"#,
            stream_field(stream)
        );
        let lines = lines_of(script, &model, path, body).await;
        let [start, done] = &lines[..] else {
            panic!("two lines: {lines:?}");
        };
        let mut want = strings(&["message=request start", "max_tokens=Some(9)"]);
        want.extend([
            format!("route={path:?}"),
            format!("model={model:?}"),
            format!("messages={messages}"),
            format!("prompt_chars={chars}"),
            "prompt_tokens=11".to_owned(),
            format!("stream={stream}"),
        ]);
        holds(start, &want, &["req"]);
        let mut want = strings(&["message=request done", "prompt_tokens=5", "gen_tokens=5"]);
        want.extend([
            format!("model={model:?}"),
            format!("stream={stream}"),
            format!("finish={finish:?}"),
        ]);
        holds(
            done,
            &want,
            &["req", "prefill_tps", "decode_tps", "total_ms"],
        );
        assert_eq!(field(start, "req"), field(done, "req"));
    }
}

/// A client sends the same fields with every request, so what a model cannot follow is said the
/// first time only, for each model and field, by the count as by a reply.
#[tokio::test]
async fn an_ignored_field_is_logged_once_for_each_model_and_field() {
    capture_log();
    let script = || Script {
        prompt: Some(11),
        ignores_thinking: true,
        ..Script::default()
    };
    let config = Arc::new(Config::default());
    let models = ["log-ignored-a", "log-ignored-b"];
    let state = AppState::multi(
        models
            .map(|model| (model.to_owned(), Arc::new(script()) as _, 1))
            .into(),
        config,
    );
    let router = build_router(state);
    let fields = [
        r#""thinking":{"type":"disabled"}"#,
        r#""output_config":{"effort":"high"}"#,
    ];
    for model in models {
        for field in fields {
            let body = format!(
                r#"{{"model":"{model}","max_tokens":9,{field},"messages":[{{"role":"user","content":"SECRET"}}]}}"#
            );
            for path in ["/v1/messages/count_tokens", "/v1/messages", "/v1/messages"] {
                let reply = Reply::read(router.clone(), post(path, body.clone())).await;
                assert_eq!(reply.status(), 200, "{}", reply.0);
            }
        }
    }
    let lines = logged();
    for model in models {
        let said: Vec<&String> = lines
            .iter()
            .filter(|l| l.contains("left out a request's value"))
            .filter(|l| l.contains(&format!("model={model:?} ")))
            .collect();
        let [first, second] = said[..] else {
            panic!("one line for each field: {said:?}");
        };
        assert!(first.contains(r#"field="thinking" "#), "{first}");
        assert!(
            second.contains(r#"field="output_config.effort" "#),
            "{second}"
        );
        for line in said {
            assert!(line.contains("level=WARN "), "{line}");
            assert!(!line.contains("SECRET") && !line.contains("high"), "{line}");
        }
    }
}

#[tokio::test]
async fn a_generator_that_cannot_count_logs_no_prompt_tokens() {
    let body = r#"{"model":"log-uncounted","prompt":"Once"}"#;
    let lines = lines_of(Script::default(), "log-uncounted", TEXT, body.to_owned()).await;
    let want = strings(&[
        "message=request start",
        r#"route="/v1/completions""#,
        r#"model="log-uncounted""#,
        "messages=1",
        "prompt_chars=4",
        "max_tokens=None",
        "stream=false",
    ]);
    holds(&lines[0], &want, &["req"]);
}

#[tokio::test]
async fn a_refused_parameter_is_logged_once_by_name() {
    for (path, field, param) in [
        (CHAT, r#""messages":[]"#, "messages"),
        (TEXT, r#""prompt":[1]"#, "prompt"),
    ] {
        let model = format!("log-refused-{}", path.len());
        let body = format!(r#"{{"model":"{model}",{field}}}"#);
        let lines = lines_of(Script::default(), &model, path, body).await;
        let [refused] = &lines[..] else {
            panic!("one line: {lines:?}");
        };
        let mut want = strings(&["message=request refused before generation"]);
        want.extend([
            format!("route={path:?}"),
            format!("model={model:?}"),
            format!("param={param:?}"),
        ]);
        holds(refused, &want, &["req"]);
    }
}

/// A body that does not parse can quote the prompt in its error, which the log never holds.
#[tokio::test]
async fn a_refused_body_is_logged_without_its_text() {
    let body = r#"{"model":"m","messages":"a-prompt-no-log-may-hold"}"#;
    lines_of(Script::default(), "log-unparsed", CHAT, body.to_owned()).await;
    let lines = logged();
    assert!(
        lines
            .iter()
            .all(|l| !l.contains("a-prompt-no-log-may-hold")),
        "{lines:?}"
    );
    let want = r#"route="/v1/chat/completions" status=400 "#;
    assert!(lines.iter().any(|l| l.contains(want)), "{lines:?}");
}

#[tokio::test]
async fn an_over_long_prompt_logs_its_arrival_and_a_refusal() {
    let script = Script {
        prompt: Some(5000),
        ..Script::default()
    };
    let body = r#"{"model":"log-too-long","prompt":"Once"}"#;
    let lines = lines_of(script, "log-too-long", TEXT, body.to_owned()).await;
    let [start, refused] = &lines[..] else {
        panic!("two lines: {lines:?}");
    };
    assert!(start.contains("message=request start "), "{start}");
    assert!(
        refused.contains("message=request refused before generation "),
        "{refused}"
    );
    assert!(refused.contains(r#" param="prompt" "#), "{refused}");
    let figures = "maximum context length is 4096 tokens. However, your prompt resulted in \
                   5000 tokens";
    assert!(refused.contains(figures), "{refused}");
}

/// A fault preparation finds can quote the request, as a schema's `$ref` is quoted.
#[tokio::test]
async fn a_fault_found_in_preparation_is_logged_by_name_without_its_text() {
    for path in [CHAT, TEXT] {
        let model = format!("log-unprepared-{}", path.len());
        let script = Script {
            refuses: Some("a-quote-no-log-may-hold"),
            ..Script::default()
        };
        let body = body_for(path, "").replacen(r#""m""#, &format!("{model:?}"), 1);
        let lines = lines_of(script, &model, path, body).await;
        let [_, refused] = &lines[..] else {
            panic!("two lines: {lines:?}");
        };
        let want = strings(&[
            "message=request refused before generation",
            r#"param="response_format""#,
        ]);
        holds(refused, &want, &["req"]);
    }
}

#[tokio::test]
async fn a_zero_token_prompt_logs_its_arrival_and_a_refusal() {
    let script = Script {
        prompt: Some(0),
        ..Script::default()
    };
    let body = r#"{"model":"log-empty","prompt":"Once"}"#;
    let lines = lines_of(script, "log-empty", TEXT, body.to_owned()).await;
    let [start, refused] = &lines[..] else {
        panic!("two lines: {lines:?}");
    };
    assert!(start.contains(" prompt_tokens=0 "), "{start}");
    let want = strings(&[
        "message=request refused before generation",
        r#"param="prompt""#,
    ]);
    holds(refused, &want, &["req"]);
}

/// The lines of the request whose arrival or cancellation names `model`.
fn lines_naming(model: &str) -> Vec<String> {
    let needle = format!("model={model:?} ");
    let mut lines = logged();
    let named = lines.iter().find(|l| l.contains(&needle)).expect("no line");
    let req = format!(" req={} ", field(named, "req"));
    lines.retain(|l| l.contains(&req));
    lines
}

/// The fields of the cancellation line of a request of `path` for `model`.
fn cancellation(path: &str, model: &str) -> Vec<String> {
    let mut want = strings(&["message=request cancelled: the client left"]);
    want.extend([format!("route={path:?}"), format!("model={model:?}")]);
    want
}

/// What the log holds of the error a generation ends in.
#[derive(Clone, Copy, Debug)]
enum Held {
    Nothing,
    Error(&'static str),
    Field(&'static str),
}

/// What a cancelled generation ends in, and what the log holds of it: nothing of the engine's
/// answer to the cancellation itself.
type Cancelled = (fn() -> anyhow::Error, Held);

const CANCELLED: [Cancelled; 3] = [
    (
        || anyhow::anyhow!("device lost"),
        Held::Error("device lost"),
    ),
    // What a backend returns when its prefill is cancelled.
    (|| infr_core::RequestCancelled.into(), Held::Nothing),
    (field_fault, Held::Field("response_format")),
];

/// A fault of a request's field, found while generating.
fn field_fault() -> anyhow::Error {
    ParamError {
        param: "response_format",
        message: "a-message-the-log-leaves-out".into(),
    }
    .into()
}

/// A cancellation takes the place of a completion or a failure, and a failure found once the
/// client had left is still recorded.
#[tokio::test]
async fn a_request_whose_client_left_logs_its_cancellation_and_only_a_real_failure() {
    capture_log();
    let routes = [(CHAT, false), (CHAT, true), (TEXT, false), (TEXT, true)];
    let cases = routes
        .into_iter()
        .flat_map(|(path, stream)| [0, 1, 2].map(|end| (path, stream, end)));
    for (path, stream, end) in cases {
        let (error, held) = CANCELLED[end];
        let model = format!("log-left-{}-{stream}-{end}", path.len());
        let (paused, generating) = std::sync::mpsc::channel();
        let script = Script {
            steps: &[],
            end: Err(error),
            until_cancelled: true,
            paused: Some(paused),
            ..Script::default()
        };
        let config = Arc::new(Config::default());
        let state = AppState::new(Arc::new(script), model.as_str(), 1, config);
        let named = format!("{model:?}");
        let body = body_for(path, stream_field(stream)).replacen(r#""m""#, &named, 1);
        let client = tokio::spawn(build_router(state.clone()).oneshot(post(path, body)));
        until("never generated", || generating.try_recv().is_ok()).await;
        if stream {
            drop(client.await.unwrap().unwrap());
        } else {
            client.abort();
            assert!(client.await.unwrap_err().is_cancelled());
        }
        let slots = &state.manager.models()[0].slots;
        until("never cancelled", || slots.available_permits() == 1).await;

        let case = format!("{path}, stream {stream}, {held:?}");
        let mut lines = lines_naming(&model);
        lines.remove(0);
        let mut want = cancellation(path, &model);
        // The line of a stream holds it; a whole reply's is logged apart, before or after.
        let field = |quoted| match held {
            Held::Nothing => None,
            Held::Error(error) if quoted => Some(format!("error={error:?}")),
            Held::Error(error) => Some(format!("error={error}")),
            Held::Field(param) => Some(format!("param={param:?}")),
        };
        if stream {
            want.extend(field(true));
        } else if let Some(field) = field(false) {
            let at = lines
                .iter()
                .position(|l| l.contains("after its client left"))
                .unwrap_or_else(|| panic!("{case}: {lines:?}"));
            let failed = lines.remove(at);
            let want = [
                "message=request failed after its client left".to_owned(),
                field,
            ];
            holds(&failed, &want, &["req"]);
        }
        let [left] = &lines[..] else {
            panic!("{case}: one more line: {lines:?}");
        };
        holds(left, &want, &["req"]);
    }
}

/// As for a refusal, the line names the field; the client still gets the message.
#[tokio::test]
async fn a_field_fault_found_while_generating_is_logged_by_its_field() {
    for (path, stream) in [(CHAT, false), (CHAT, true), (TEXT, false), (TEXT, true)] {
        let model = format!("log-fault-{}-{stream}", path.len());
        let script = Script {
            end: Err(field_fault),
            ..Script::default()
        };
        let named = format!("{model:?}");
        let body = body_for(path, stream_field(stream)).replacen(r#""m""#, &named, 1);
        capture_log();
        let state = AppState::new(
            Arc::new(script),
            model.as_str(),
            1,
            Arc::new(Config::default()),
        );
        let reply = Reply::read(build_router(state), post(path, body)).await.0;
        assert!(reply.contains("a-message-the-log-leaves-out"), "{reply}");
        let lines = lines_naming(&model);
        let [_, failed] = &lines[..] else {
            panic!("{path}, stream {stream}: two lines: {lines:?}");
        };
        let want = strings(&["message=request failed", r#"param="response_format""#]);
        holds(failed, &want, &["req"]);
    }
}

/// A client that leaves before the arrival line leaves the one line, which says what it left.
#[tokio::test]
async fn a_cancellation_before_the_arrival_line_names_its_route_and_model() {
    capture_log();
    for path in [CHAT, TEXT] {
        let model = format!("log-early-{}", path.len());
        let script = Arc::new(Script::default());
        let config = Arc::new(Config::default());
        let state = AppState::new(script, model.as_str(), 1, config);
        let prepares = state.manager.models()[0].prepares.clone();
        let held = prepares.clone().acquire_owned().await.unwrap();
        // As in the outcome table: a waiting request holds two handles on its queue.
        let handles = Arc::strong_count(&prepares) + 2;
        let named = format!("{model:?}");
        let body = body_for(path, "").replacen(r#""m""#, &named, 1);
        let client = tokio::spawn(build_router(state).oneshot(post(path, body)));
        until("never queued", || Arc::strong_count(&prepares) == handles).await;
        client.abort();
        assert!(client.await.unwrap_err().is_cancelled());
        drop(held);

        let lines = lines_naming(&model);
        let [left] = &lines[..] else {
            panic!("{path}: one line: {lines:?}");
        };
        holds(left, &cancellation(path, &model), &["req"]);
    }
}
