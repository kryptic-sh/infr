//! A request's `reasoning_effort` and `chat_template_kwargs`, from the HTTP body to the prompt,
//! the splitter and the refusals a client reads.

use std::sync::{Arc, atomic::AtomicBool};

use infr_chat::{Delta, Effort, Thinking};
use infr_server::{ChatGenerator, GenParams, ThinkingAsk};

use super::prepare::{prepare, prepare_for_server};
use super::reply::run_chat;
use super::tests::{
    ScriptBackend, cached_qwen3_0_6b, http_post, serve_on_cpu, user_hi, weather_tools,
};
use super::thinking::CLIENT_DROP_PHRASES;
use super::*;
use crate::tests::resolve_cfg;

/// Writes the effort it is told, and closes the reasoning block itself when told not to think.
const SWITCHED: &str = "{% for m in messages %}{{ m.content }}{% endfor %}\
    {% if reasoning_effort is defined %}[{{ reasoning_effort }}]{% endif %}\
    {% if enable_thinking is defined and enable_thinking is false %}<think>\n\n</think>\n\n\
    {% else %}<think>\n{% endif %}";

/// Takes `low` and `medium` alone.
const SOME_LEVELS: &str = "{% if reasoning_effort is defined and reasoning_effort not in \
    ['low', 'medium'] %}{{ raise_exception('no') }}{% endif %}\
    {% if enable_thinking is defined and enable_thinking is false %}quiet{% endif %}\
    {{ messages[0].content }}";

/// Ignores both variables.
const NO_SWITCH: &str = "{{ messages[0].content }}";

/// Opens a reasoning block in every prompt and ignores both variables.
const ALWAYS_REASONS: &str = "{{ messages[0].content }}<think>\n";

/// A template that raises `said` on every level.
fn every_level_refused(said: &str) -> String {
    format!(
        "{{% if reasoning_effort is defined %}}{{{{ raise_exception('{said}') }}}}{{% endif %}}\
         {{{{ messages[0].content }}}}"
    )
}

/// A backend over `template`, whose vocabulary has `<think>`.
fn backend(template: &str) -> ScriptBackend {
    ScriptBackend::with_template(template, true, &["a <think>b</think>c"])
}

/// A backend over a model with no reasoning marker anywhere.
pub(super) fn unreasoning_backend() -> ScriptBackend {
    use infr_testkit::gguf::{Meta, SyntheticModel, TempGguf};
    let model = SyntheticModel {
        meta: vec![
            ("tokenizer.ggml.model".into(), Meta::Str("gpt2".into())),
            (
                "tokenizer.ggml.tokens".into(),
                Meta::StrArr(vec!["<eos>".into()]),
            ),
            ("tokenizer.ggml.token_type".into(), Meta::I32Arr(vec![3])),
            ("tokenizer.ggml.merges".into(), Meta::StrArr(Vec::new())),
            ("tokenizer.ggml.eos_token_id".into(), Meta::U32(0)),
            (
                "tokenizer.chat_template".into(),
                Meta::Str(NO_SWITCH.into()),
            ),
        ],
        tensors: Vec::new(),
    };
    ScriptBackend::over(TempGguf::write("unreasoning", &model), true, &["ok"])
}

/// [`ScriptBackend`] behind the server's generator contract.
pub(super) struct Scripted(pub(super) ScriptBackend);

impl ChatGenerator for Scripted {
    fn chat(
        &self,
        messages: &[infr_chat::ChatMessage],
        tools: Option<&serde_json::Value>,
        tool_choice: Option<&infr_chat::ToolChoice>,
        params: &GenParams,
        cancel: &Arc<AtomicBool>,
        on_delta: &mut dyn FnMut(Delta),
    ) -> anyhow::Result<infr_server::ChatOutcome> {
        run_chat(
            &self.0,
            messages,
            tools,
            tool_choice,
            params,
            cancel,
            on_delta,
        )
    }

    fn prepare(
        &self,
        messages: &[infr_chat::ChatMessage],
        tools: Option<&serde_json::Value>,
        tool_choice: Option<&infr_chat::ToolChoice>,
        params: &GenParams,
    ) -> anyhow::Result<Option<infr_server::PreparedRequest>> {
        prepare_for_server(&self.0, messages, tools, tool_choice, params).map(Some)
    }

    fn status(&self) -> infr_server::GeneratorStatus {
        infr_server::GeneratorStatus {
            backend: "cpu",
            device: None,
            ctx_per_slot: None,
            memory: None,
        }
    }

    fn vocab_size(&self) -> usize {
        1
    }
}

/// The answer to a chat request with the fields `extra`, over `be`: the status and the raw body.
async fn post(be: ScriptBackend, extra: &str) -> (u16, String) {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("a free port");
    let port = listener.local_addr().expect("a local addr").port();
    let server = tokio::spawn(infr_server::serve_listener(
        Arc::new(Scripted(be)),
        "m".into(),
        listener,
        1,
        Arc::new(Config::default()),
    ));
    let body = format!(r#"{{"model":"m","messages":[{{"role":"user","content":"hi"}}]{extra}}}"#);
    let answer = http_post(port, "/v1/chat/completions", &body).await;
    server.abort();
    answer
}

/// The `400` to `extra`, streamed or not: its message and its raw body in lower case, after the
/// checks on its shape.
async fn refusal(be: fn() -> ScriptBackend, extra: &str, param: &str) -> (String, String) {
    let mut seen = None;
    for stream in ["", r#","stream":true"#] {
        let (status, raw) = post(be(), &format!("{extra}{stream}")).await;
        assert_eq!(status, 400, "{extra}{stream}: {raw}");
        let v: serde_json::Value = serde_json::from_str(&raw).expect("a JSON body");
        assert_eq!(v["error"]["type"], "invalid_request_error", "{raw}");
        assert_eq!(v["error"]["param"], param, "{raw}");
        let message = v["error"]["message"].as_str().expect("a message");
        seen = Some((message.to_owned(), raw.to_lowercase()));
    }
    seen.expect("two requests")
}

/// [`refusal`] of a bad value: nothing in the body reads as "drop the field".
async fn bad_value(be: fn() -> ScriptBackend, extra: &str, param: &str) -> String {
    let (message, raw) = refusal(be, extra, param).await;
    for phrase in CLIENT_DROP_PHRASES {
        assert!(!raw.contains(phrase), "{extra}: {raw}");
    }
    message
}

#[tokio::test(flavor = "multi_thread")]
async fn a_level_on_a_model_that_does_not_reason_is_an_unsupported_parameter() {
    let extra = r#","reasoning_effort":"high""#;
    let (_, raw) = refusal(unreasoning_backend, extra, "reasoning_effort").await;
    assert!(
        raw.contains("unsupported parameter: reasoning_effort"),
        "{raw}"
    );
    for extra in [
        r#","reasoning_effort":"none""#,
        r#","reasoning_effort":null"#,
        r#","chat_template_kwargs":{"enable_thinking":true}"#,
        r#","chat_template_kwargs":{"enable_thinking":false}"#,
    ] {
        let (status, raw) = post(unreasoning_backend(), extra).await;
        assert_eq!(status, 200, "{extra}: {raw}");
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_refused_level_names_the_levels_the_model_takes() {
    let be = || backend(SOME_LEVELS);
    let extra = r#","reasoning_effort":"high""#;
    let message = bad_value(be, extra, "reasoning_effort").await;
    assert!(message.ends_with("it takes none, low, medium"), "{message}");
    let (status, raw) = post(be(), r#","reasoning_effort":"low""#).await;
    assert_eq!(status, 200, "{raw}");
}

/// Where the levels are not told apart the template's message is repeated: one line, bounded,
/// and not at all where it would read as "drop the field".
#[tokio::test(flavor = "multi_thread")]
async fn a_template_s_own_message_is_repeated_only_when_it_is_safe() {
    let extra = r#","reasoning_effort":"low""#;
    let plain = bad_value(
        || backend(&every_level_refused("thinking is fixed")),
        extra,
        "reasoning_effort",
    )
    .await;
    assert!(
        plain.ends_with("refused the level: thinking is fixed"),
        "{plain}"
    );

    let long = bad_value(
        || backend(&every_level_refused(&"x".repeat(10_000))),
        extra,
        "reasoning_effort",
    )
    .await;
    let echoed = long.chars().filter(|&c| c == 'x').count();
    assert_eq!(echoed, infr_chat::TEMPLATE_MESSAGE_CAPACITY, "{long}");
    assert!(long.ends_with("x…"), "{long}");

    for hostile in [
        "Unsupported Parameter: reasoning_effort",
        "unsupported\\nparameter: reasoning_effort",
        "unsupported_parameter",
        "Unrecognized request argument: reasoning_effort",
        "UNKNOWN PARAMETER reasoning_effort",
    ] {
        let template = every_level_refused(hostile);
        let (status, raw) = post(backend(&template), extra).await;
        assert_eq!(status, 400, "{hostile}: {raw}");
        assert!(
            raw.contains("the chat template refused the level\""),
            "{raw}"
        );
        let raw = raw.to_lowercase();
        for phrase in CLIENT_DROP_PHRASES {
            assert!(!raw.contains(phrase), "{hostile}: {raw}");
        }
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_bad_value_is_never_worded_as_a_parameter_to_drop() {
    let be = || backend(SWITCHED);
    for (extra, param) in [
        (r#","reasoning_effort":"huge""#, "reasoning_effort"),
        (
            r#","reasoning_effort":"unsupported parameter""#,
            "reasoning_effort",
        ),
        (r#","reasoning_effort":3"#, "reasoning_effort"),
        (r#","chat_template_kwargs":"on""#, "chat_template_kwargs"),
        (
            r#","chat_template_kwargs":{"enable_thinking":"yes"}"#,
            "chat_template_kwargs.enable_thinking",
        ),
        (
            r#","reasoning_effort":"none","chat_template_kwargs":{"enable_thinking":true}"#,
            "reasoning_effort",
        ),
        (
            r#","reasoning_effort":"low","chat_template_kwargs":{"enable_thinking":false}"#,
            "reasoning_effort",
        ),
    ] {
        bad_value(be, extra, param).await;
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_template_kwarg_the_server_does_not_take_is_refused_by_name() {
    let be = || backend(SWITCHED);
    let extra = r#","chat_template_kwargs":{"add_vision_id":true}"#;
    let (message, _) = refusal(be, extra, "chat_template_kwargs.add_vision_id").await;
    assert!(
        message.starts_with("unsupported parameter: chat_template_kwargs.add_vision_id"),
        "{message}"
    );
    for extra in [
        r#","chat_template_kwargs":null"#,
        r#","chat_template_kwargs":{}"#,
        r#","chat_template_kwargs":[]"#,
        r#","chat_template_kwargs":{"a":null,"b":false,"c":"","d":[]}"#,
    ] {
        let (status, raw) = post(be(), extra).await;
        assert_eq!(status, 200, "{extra}: {raw}");
    }
}

/// Writes the effort it is told and has no switch, so it shows that it cannot be told not to
/// reason.
const LEVEL_ONLY: &str = "R: {{ reasoning_effort | default('medium') }}\n{{ messages[0].content }}";

/// A client sends `none` by default, so it is refused only where the template itself shows that
/// it cannot be told. A grammar-held reply never reasons, so it takes `none` and any level the
/// template takes.
#[tokio::test(flavor = "multi_thread")]
async fn off_is_refused_where_the_template_shows_it_cannot_be_told() {
    let be = || backend(LEVEL_ONLY);
    let none = r#","reasoning_effort":"none""#;
    let message = bad_value(be, none, "reasoning_effort").await;
    assert!(message.contains("cannot switch reasoning off"), "{message}");
    let off = r#","chat_template_kwargs":{"enable_thinking":false}"#;
    bad_value(be, off, "chat_template_kwargs.enable_thinking").await;

    let ask = |thinking| GenParams {
        thinking: Some(ThinkingAsk {
            thinking,
            field: "reasoning_effort",
        }),
        ..Default::default()
    };
    let high = Thinking::On {
        effort: Some(Effort::High),
    };
    for thinking in [Thinking::Off, high] {
        prepare(
            &be(),
            &user_hi(),
            Some(&weather_tools()),
            Some(&infr_chat::ToolChoice::Required),
            &ask(thinking),
        )
        .unwrap_or_else(|e| panic!("{thinking:?}: {e:#}"));
    }
}

/// The server closes a reasoning block the prompt ends inside, which is a switch.
#[tokio::test(flavor = "multi_thread")]
async fn off_closes_the_block_a_prompt_opens() {
    let (status, raw) = post(backend(ALWAYS_REASONS), r#","reasoning_effort":"none""#).await;
    assert_eq!(status, 200, "{raw}");
    let ask = GenParams {
        thinking: Some(ThinkingAsk {
            thinking: Thinking::Off,
            field: "reasoning_effort",
        }),
        ..Default::default()
    };
    let p = prepare(&backend(ALWAYS_REASONS), &user_hi(), None, None, &ask).expect("prepare");
    assert!(p.prompt.ends_with("</think>\n\n"), "{:?}", p.prompt);
}

/// A marker alone says that the model reasons and nothing of how to stop it: `none` is taken
/// and may have no effect.
#[tokio::test(flavor = "multi_thread")]
async fn off_is_taken_where_only_a_marker_points_to_reasoning() {
    const HISTORY_ONLY: &str = "{% if '<think>' in messages[0].content %}x{% endif %}\
        {{ messages[0].content }}";
    let be = || backend(HISTORY_ONLY);
    assert!(be().renderer.may_reason());
    let (status, raw) = post(be(), r#","reasoning_effort":"none""#).await;
    assert_eq!(status, 200, "{raw}");
}

/// Where every level is refused and the flag switches off, `none` is all there is to name.
#[tokio::test(flavor = "multi_thread")]
async fn a_refusal_names_none_where_it_is_the_only_one_taken() {
    let be = || {
        backend(
            "{% if reasoning_effort is defined %}{{ raise_exception('no') }}{% endif %}\
             {% if enable_thinking is defined and enable_thinking is false %}quiet{% endif %}\
             {{ messages[0].content }}",
        )
    };
    let extra = r#","reasoning_effort":"low""#;
    let message = bad_value(be, extra, "reasoning_effort").await;
    assert!(message.ends_with("it takes only none"), "{message}");
}

const TOOLS: &str = r#","tools":[{"type":"function","function":{"name":"f"}}]"#;

/// The probe renders without tools, so a level a template reads only with them is refused at the
/// render: still as that field, and with a message fit to send.
#[tokio::test(flavor = "multi_thread")]
async fn a_level_refused_only_with_tools_is_refused_as_that_field() {
    let raising = |said: &str| {
        format!(
            "{{% if tools and reasoning_effort is defined %}}{{{{ raise_exception('{said}') }}}}\
             {{% endif %}}{{{{ messages[0].content }}}}"
        )
    };
    let extra = format!(r#"{TOOLS},"reasoning_effort":"high""#);
    for (said, ending) in [
        (
            "no levels with tools",
            "refused the level: no levels with tools",
        ),
        ("unsupported parameter: high", "refused the level"),
    ] {
        for stream in ["", r#","stream":true"#] {
            let template = raising(said);
            let (status, raw) = post(backend(&template), &format!("{extra}{stream}")).await;
            assert_eq!(status, 400, "{raw}");
            let v: serde_json::Value = serde_json::from_str(&raw).expect("a JSON body");
            assert_eq!(v["error"]["param"], "reasoning_effort", "{raw}");
            let message = v["error"]["message"].as_str().expect("a message");
            assert!(message.ends_with(ending), "{raw}");
            let raw = raw.to_lowercase();
            for phrase in CLIENT_DROP_PHRASES {
                assert!(!raw.contains(phrase), "{raw}");
            }
        }
    }
}

/// A template that refuses the messages whatever it is told is still about `messages`, and what
/// it says is held to the same rules.
#[tokio::test(flavor = "multi_thread")]
async fn a_template_s_refusal_of_the_messages_is_fit_to_send() {
    let raising =
        |said: &str| format!("{{% if tools %}}{{{{ raise_exception('{said}') }}}}{{% endif %}}hi");
    for (said, ending) in [
        ("no tools here", "refused the messages: no tools here"),
        ("Unknown Parameter: tools", "refused the messages"),
    ] {
        for effort in ["", r#","reasoning_effort":"high""#] {
            let extra = format!("{TOOLS}{effort}");
            let (status, raw) = post(backend(&raising(said)), &extra).await;
            assert_eq!(status, 400, "{raw}");
            let v: serde_json::Value = serde_json::from_str(&raw).expect("a JSON body");
            assert_eq!(v["error"]["param"], "messages", "{raw}");
            let message = v["error"]["message"].as_str().expect("a message");
            assert!(message.ends_with(ending), "{raw}");
        }
    }
}

/// A model whose vocabulary has `<think>` and whose template shows no sign of reasoning may or
/// may not reason: neither `none` nor a level is refused.
#[tokio::test(flavor = "multi_thread")]
async fn nothing_is_refused_where_it_is_not_known_whether_the_model_reasons() {
    let be = || backend(NO_SWITCH);
    assert!(be().renderer.may_reason(), "by its vocabulary");
    for effort in ["none", "high"] {
        let extra = format!(r#","reasoning_effort":"{effort}""#);
        let (status, raw) = post(be(), &extra).await;
        assert_eq!(status, 200, "{effort}: {raw}");
    }
}

/// Where the renders do not tell how the template is switched off, `none` is taken, the
/// template is told `enable_thinking` false, and a reasoning block that opens the reply all the
/// same is still returned as reasoning.
#[tokio::test(flavor = "multi_thread")]
async fn off_is_taken_where_the_switch_is_not_known() {
    // Writes one letter of the level, which neither shows a switch nor rules one out.
    let template = "{{ messages[0].content }}\
        {% if reasoning_effort is defined %}{{ reasoning_effort[0] }}{% endif %}";
    let be = ScriptBackend::with_template(template, true, &["<think>b</think>c"]);
    assert_eq!(
        be.renderer
            .thinking_support()
            .and_then(|s| s.can_switch_off()),
        None
    );
    let (status, raw) = post(be, r#","reasoning_effort":"none""#).await;
    assert_eq!(status, 200, "{raw}");
    let v: serde_json::Value = serde_json::from_str(&raw).expect("a JSON body");
    let message = &v["choices"][0]["message"];
    assert_eq!(message["reasoning_content"], "b", "{raw}");
    assert_eq!(message["content"], "c", "{raw}");
}

/// What the request asks reaches the prompt and the splitter, whatever `sampling.think` says.
#[test]
fn the_request_decides_the_prompt_and_how_the_reply_is_read() {
    let high = Thinking::On {
        effort: Some(Effort::High),
    };
    // Where the prompt ends inside `<think>`, the whole head of the reply is reasoning. After
    // a plain prompt, a `<think>` in the middle opens reasoning only with reasoning on.
    let prefilled = "a <think>b";
    let on = Thinking::On { effort: None };
    let shut = "hi<think>\n\n</think>\n\n";
    for (template, server_thinks, asked, prompt, reasoning) in [
        (SWITCHED, true, None, "hi<think>\n", prefilled),
        (SWITCHED, false, None, shut, ""),
        (SWITCHED, true, Some(Thinking::Off), shut, ""),
        (SWITCHED, false, Some(high), "hi[high]<think>\n", prefilled),
        (SWITCHED, false, Some(on), "hi<think>\n", prefilled),
        (NO_SWITCH, false, None, "hi", ""),
        (NO_SWITCH, false, Some(high), "hi", "b"),
    ] {
        let mut be = backend(template);
        let think = if server_thinks { "1" } else { "0" };
        let cfg = resolve_cfg(&[("INFR_THINK", think)], PartialConfig::default(), &[]);
        be.renderer =
            infr_llama::chat::OaiRenderer::open(be.gguf.path(), Arc::new(cfg)).expect("renderer");
        let params = GenParams {
            thinking: asked.map(|thinking| ThinkingAsk {
                thinking,
                field: "reasoning_effort",
            }),
            ..Default::default()
        };
        let mut reasoned = String::new();
        run_chat(
            &be,
            &user_hi(),
            None,
            None,
            &params,
            &Default::default(),
            &mut |delta| {
                if let Delta::Reasoning(t) = delta {
                    reasoned.push_str(&t);
                }
            },
        )
        .expect("a reply");
        let seen = be.prompts.lock().unwrap()[0].clone();
        assert_eq!(seen, prompt, "{server_thinks} {asked:?}");
        assert_eq!(reasoned, reasoning, "{server_thinks} {asked:?}");
    }
}

/// The whole route on a real model, Qwen3-0.6B on the CPU, greedy: `none` against a server that
/// reasons gives no reasoning, and `high` against one that does not gives some.
#[tokio::test(flavor = "multi_thread")]
#[ignore = "runs Qwen3-0.6B on the CPU: by hand, and the model must be cached"]
async fn a_request_switches_reasoning_on_a_real_model() {
    let Some(gguf) = cached_qwen3_0_6b() else {
        return;
    };
    let mut prompts = Vec::new();
    for (think, effort) in [("1", "none"), ("0", "high")] {
        let cfg = Arc::new(resolve_cfg(
            &[
                ("INFR_DEV", "cpu"),
                ("INFR_CTX", "512"),
                ("INFR_THINK", think),
            ],
            PartialConfig::default(),
            &[],
        ));
        let (port, server) = serve_on_cpu(&gguf, &cfg).await;
        let body = serde_json::json!({
            "model": "qwen3",
            "messages": [{"role": "user", "content": "What is 17 plus 25?"}],
            "reasoning_effort": effort,
            "temperature": 0,
            "max_tokens": 64,
        })
        .to_string();
        let (status, out) = http_post(port, "/v1/chat/completions", &body).await;
        server.abort();
        assert_eq!(status, 200, "{out}");
        let v: serde_json::Value = serde_json::from_str(&out).expect("a JSON body");
        let message = &v["choices"][0]["message"];
        let reasoned = message["reasoning_content"]
            .as_str()
            .is_some_and(|r| !r.is_empty());
        let counted = v["usage"]["completion_tokens_details"]["reasoning_tokens"]
            .as_u64()
            .is_some_and(|n| n > 0);
        assert_eq!(
            (reasoned, counted),
            (effort != "none", effort != "none"),
            "{out}"
        );
        prompts.push(v["usage"]["prompt_tokens"].as_u64().expect("a count"));
    }
    assert_ne!(prompts[0], prompts[1]);
}
