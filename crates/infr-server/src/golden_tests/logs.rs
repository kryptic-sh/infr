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
