use super::constrained::ConstrainedReply;
use super::generator::lock_recovered;
use super::prepare::{Plan, prepare, tool_parsing_allowed};
use super::reply::{
    chat_outcome, context_length_exceeded, finish_reason, forced_tool_call, request_sampling,
    unsupported_constraint, unsupported_sampling,
};
use super::*;
use crate::tests::{ScratchDir, resolve_cfg};

#[test]
fn tool_parsing_requires_nonempty_tools() {
    let empty = serde_json::json!([]);
    let tools = serde_json::json!([{"type": "function", "function": {"name": "bash"}}]);

    assert!(!tool_parsing_allowed(None, None));
    assert!(!tool_parsing_allowed(Some(&empty), None));
    assert!(tool_parsing_allowed(Some(&tools), None));
    assert!(!tool_parsing_allowed(
        Some(&tools),
        Some(&infr_chat::ToolChoice::None)
    ));
}

/// A request's `min_p` and `logit_bias` reach the sequence's sampling scope; absent, they stay
/// off.
#[test]
fn request_sampling_carries_min_p_and_logit_bias() {
    let p = infr_server::GenParams {
        min_p: Some(0.1),
        logit_bias: vec![(3, -100.0), (9, 2.0)],
        ..Default::default()
    };
    let s = request_sampling(&p);
    assert_eq!(s.min_p, Some(0.1));
    assert_eq!(s.logit_bias, [(3, -100.0), (9, 2.0)]);
    let s = request_sampling(&infr_server::GenParams::default());
    assert_eq!(s.min_p, None);
    assert!(!s.patches_logits());
}

/// `request_sampling` forwards `repeat_last_n` when set and leaves it `None` (inheriting
/// `SamplingCfg`) when absent; `repeat_last_n = 0` disables `repeat_penalty`.
#[test]
fn request_sampling_forwards_repeat_last_n_and_leaves_absent_none() {
    let def = request_sampling(&infr_server::GenParams::default());
    assert_eq!(def.repeat_last_n, None);

    let custom = request_sampling(&infr_server::GenParams {
        repeat_penalty: Some(1.2),
        repeat_last_n: Some(256),
        ..Default::default()
    });
    assert_eq!(custom.repeat_penalty, Some(1.2));
    assert_eq!(custom.repeat_last_n, Some(256));
    assert!(custom.penalties_active());

    let disabled = request_sampling(&infr_server::GenParams {
        repeat_penalty: Some(1.2),
        repeat_last_n: Some(0),
        ..Default::default()
    });
    assert_eq!(disabled.repeat_last_n, Some(0));
    assert!(!disabled.penalties_active());
}

/// A backend's refusal of a sampling field reaches the server as its `ParamError`, which it
/// answers 400 naming the field; other errors are left alone.
#[test]
fn unsupported_sampling_becomes_a_param_error() {
    let e: anyhow::Error = infr_llama::sampling::UnsupportedSampling {
        param: "logit_bias",
        backend: "diffusion-gemma",
    }
    .into();
    let mapped = unsupported_sampling(&e).expect("mapped");
    let p = mapped
        .downcast_ref::<infr_server::ParamError>()
        .expect("a ParamError");
    assert_eq!(p.param, "logit_bias");
    assert_eq!(
        p.message,
        "logit_bias is not supported by the diffusion-gemma backend"
    );
    assert!(unsupported_sampling(&anyhow::anyhow!("boom")).is_none());
}

/// The forced-call parser accepts only a complete call. Every `None` here is now a failed
/// request rather than a silent fall back to ordinary text, so a body cut short must never
/// read as a call.
#[test]
fn forced_tool_call_needs_a_complete_named_call() {
    assert_eq!(
        forced_tool_call(r#"{"name": "get_weather", "arguments": {"city": "Oslo"}}"#),
        Some(("get_weather".into(), r#"{"city":"Oslo"}"#.into()))
    );
    assert_eq!(
        forced_tool_call("\n{\"name\": \"ls\"}\n</tool_call>"),
        Some(("ls".into(), "{}".into())),
        "a closing tag and absent arguments are both fine"
    );
    for bad in [
        r#"{"name": "get_weather", "argu"#, // cut short by max_tokens
        r#"{"arguments": {}}"#,
        r#"{"name": 7}"#,
        "",
    ] {
        assert_eq!(forced_tool_call(bad), None, "accepted {bad:?}");
    }
}

#[test]
fn model_spec_parses_device_suffix() {
    assert_eq!(
        parse_model_spec("qwen.gguf@Vulkan1").unwrap(),
        ("qwen.gguf", Some(1))
    );
    assert_eq!(
        parse_model_spec("qwen.gguf@vulkan0").unwrap(),
        ("qwen.gguf", Some(0))
    );
    // Bare-digit suffix also accepted.
    assert_eq!(
        parse_model_spec("qwen.gguf@2").unwrap(),
        ("qwen.gguf", Some(2))
    );
    // No suffix.
    assert_eq!(parse_model_spec("qwen.gguf").unwrap(), ("qwen.gguf", None));
    // An `@` that isn't device-shaped (e.g. a revision) is left as part of the ref.
    assert_eq!(
        parse_model_spec("org/repo@main").unwrap(),
        ("org/repo@main", None)
    );
}

fn gen_stats(
    n_prompt: usize,
    n_cached: usize,
    n_gen: usize,
    ctx_full: bool,
) -> infr_llama::GenStats {
    infr_llama::GenStats {
        n_prompt,
        n_cached,
        n_gen,
        ctx_full,
        ..Default::default()
    }
}

/// A reply the engine cut short because the context filled up is `length`, even though
/// it generated fewer tokens than the request's budget. EOS before the budget is still `stop`,
/// and a stop sequence wins over both.
#[test]
fn a_reply_cut_by_the_context_finishes_as_length() {
    use infr_server::Finish;
    let req = infr_llama::sampling::RequestCtx::new(Default::default());
    assert_eq!(
        finish_reason(None, &gen_stats(4000, 0, 95, true), 2048, &req),
        Finish::ContextFull
    );
    assert_eq!(
        finish_reason(None, &gen_stats(10, 0, 95, false), 2048, &req),
        Finish::Stop
    );
    assert_eq!(
        finish_reason(None, &gen_stats(10, 0, 2048, false), 2048, &req),
        Finish::Length
    );
    assert_eq!(
        finish_reason(Some(1), &gen_stats(4000, 0, 95, true), 2048, &req),
        Finish::StopSequence(1)
    );
    // The budget ran out with the context's last row: the limit, not the context.
    assert_eq!(
        finish_reason(None, &gen_stats(10, 0, 95, false), 95, &req),
        Finish::Length
    );
    // EOS as the last allowed token: the model finished, it was not cut off.
    let eos_at_budget = infr_llama::GenStats {
        natural_stop: true,
        ..gen_stats(10, 0, 2048, false)
    };
    assert_eq!(
        finish_reason(None, &eos_at_budget, 2048, &req),
        Finish::Stop
    );
}

/// `prompt_tokens` is the whole prompt — the prefilled suffix plus the cached prefix — and
/// the cached part is reported on its own.
#[test]
fn the_outcome_counts_the_whole_prompt() {
    let req = infr_llama::sampling::RequestCtx::new(Default::default());
    let o = chat_outcome(
        infr_server::Finish::Stop,
        &gen_stats(1, 19_999, 7, false),
        &req,
    );
    assert_eq!(
        (o.prompt_tokens, o.cached_tokens, o.completion_tokens),
        (20_000, 19_999, 7)
    );
}

/// The engine's context overflow reaches the server as its typed error (which it answers
/// `400 context_length_exceeded`), also through added context; any other error is left alone.
#[test]
fn a_context_overflow_becomes_the_servers_typed_error() {
    let message = |input: &str, prompt, gen_tokens, client_set_max_tokens| {
        let overflow = anyhow::Error::new(infr_llama::ContextOverflow {
            prompt,
            r#gen: gen_tokens,
            max_ctx: 4096,
        })
        .context("generating");
        context_length_exceeded(&overflow, input, client_set_max_tokens)
            .expect("an overflow must map")
            .downcast_ref::<infr_server::ContextLengthExceeded>()
            .expect("the server's type")
            .to_string()
    };
    assert_eq!(
        message("messages", 5000, 0, true),
        "This model's maximum context length is 4095 tokens. However, your messages resulted \
         in 5000 tokens. Please reduce the length of the messages."
    );
    assert_eq!(
        message("messages", 3000, 2000, true),
        "This model's maximum context length is 4095 tokens. However, you requested 5000 \
         tokens (3000 in the messages, 2000 in the completion). Please reduce the length of \
         the messages or completion."
    );
    // A reply budget the client did not choose is not advice it can follow.
    assert!(
        message("messages", 3000, 2048, false)
            .ends_with("Please reduce the length of the messages.")
    );
    // A request the size of the whole context is refused, and must not read as fitting.
    assert!(
        message("messages", 4096, 0, true)
            .contains("is 4095 tokens. However, your messages resulted in 4096")
    );
    // A raw completion's overflow names its prompt, in the same sentences.
    assert_eq!(
        message("prompt", 5000, 0, true),
        "This model's maximum context length is 4095 tokens. However, your prompt resulted \
         in 5000 tokens. Please reduce the length of the prompt."
    );
    assert_eq!(
        message("prompt", 3000, 2000, false),
        "This model's maximum context length is 4095 tokens. However, you requested 5000 \
         tokens (3000 in the prompt, 2000 in the completion). Please reduce the length of \
         the prompt."
    );
    assert!(context_length_exceeded(&anyhow::anyhow!("boom"), "messages", true).is_none());
}

/// Panics on its first generation, then generates normally; counts its KV resets.
struct PanicOnceChat {
    calls: usize,
    resets: Arc<std::sync::atomic::AtomicUsize>,
}

impl infr_llama::chat::ChatModel for PanicOnceChat {
    fn render(&self, _messages: &[(&str, &str)]) -> anyhow::Result<String> {
        Ok(String::new())
    }

    fn generate(
        &mut self,
        _prompt: &str,
        _max_new: usize,
        _req: Option<&infr_llama::sampling::RequestCtx>,
        _on_piece: &mut dyn FnMut(&str),
    ) -> anyhow::Result<infr_llama::GenStats> {
        self.calls += 1;
        if self.calls == 1 {
            panic!("boom: generation panicked");
        }
        Ok(infr_llama::GenStats::default())
    }

    fn reset_kv(&mut self) {
        self.resets
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
}

/// One panicking generation must not take every later request down with it. The next
/// lock recovers the model, drops its KV session once, and generation works again.
#[test]
fn a_panicked_generation_does_not_poison_the_served_model() {
    let resets = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let model: std::sync::Mutex<Box<dyn infr_llama::chat::ChatModel + Send>> =
        std::sync::Mutex::new(Box::new(PanicOnceChat {
            calls: 0,
            resets: resets.clone(),
        }));
    // The panic's message is expected in the captured output: no `set_hook` to hide it — it
    // is process-global and would also swallow another test's genuine failure.
    let first = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ = lock_recovered(&model).generate("", 1, None, &mut |_| {});
    }));
    assert!(first.is_err(), "the first generation panics");
    for _ in 0..2 {
        assert!(
            lock_recovered(&model)
                .generate("", 1, None, &mut |_| {})
                .is_ok()
        );
    }
    assert_eq!(
        resets.load(std::sync::atomic::Ordering::Relaxed),
        1,
        "the KV session is dropped once, after the panic, not on every request"
    );
}

// --- response_format: reply routing and request planning --------------------------------

/// Feed `pieces` through a [`ConstrainedReply`]; returns its deltas and whether it fired calls.
fn route_reply(calls_allowed: bool, pieces: &[&str]) -> (Vec<infr_chat::Delta>, bool) {
    let mut out = Vec::new();
    let mut reply = ConstrainedReply::new(
        calls_allowed.then(|| infr_chat::ToolSchemas::from_tools(&weather_tools())),
        infr_chat::OutputFormat::Tagged,
    );
    for p in pieces {
        reply.push(p, &mut |d| out.push(d));
    }
    let fired = reply.finish(&mut |d| out.push(d));
    (out, fired)
}

fn content_of(deltas: &[infr_chat::Delta]) -> String {
    deltas
        .iter()
        .filter_map(|d| match d {
            infr_chat::Delta::Content(t) => Some(t.as_str()),
            _ => None,
        })
        .collect()
}

/// A constrained JSON reply is content, streamed as it is decided — including text a
/// reasoning splitter would misread — while a reply that took the grammar's call branch
/// fires its calls, even with the opener split across pieces. A call block cut short is
/// shown as content, as an unforced reply's would be.
#[test]
fn a_constrained_reply_is_content_or_calls() {
    let (d, fired) = route_reply(false, &["{\"a\": ", "\"<think>\"}"]);
    assert!(!fired);
    assert_eq!(d.len(), 2, "content must stream piece by piece: {d:?}");
    assert_eq!(content_of(&d), "{\"a\": \"<think>\"}");

    let (d, fired) = route_reply(true, &[" ", "{\"name\": \"x\"", "}"]);
    assert!(!fired);
    assert_eq!(content_of(&d), " {\"name\": \"x\"}");

    let (d, fired) = route_reply(
        true,
        &[
            "<tool",
            "_call>\n{\"name\": \"get_weather\", ",
            "\"arguments\": {\"city\": \"Oslo\"}}\n</tool_call>",
        ],
    );
    assert!(fired);
    assert_eq!(content_of(&d), "");
    match d.as_slice() {
        [infr_chat::Delta::ToolCall { name, arguments }] => {
            assert_eq!(name, "get_weather");
            assert_eq!(arguments, "{\"city\":\"Oslo\"}");
        }
        other => panic!("expected one call: {other:?}"),
    }

    let cut = "<tool_call>\n{\"name\": \"get_w";
    let (d, fired) = route_reply(true, &[cut]);
    assert!(!fired);
    assert_eq!(content_of(&d), cut);
}

/// A chat-template GGUF with no weights: a byte-level vocabulary plus Qwen's control and
/// marker tokens, and a template that honours `enable_thinking` as Qwen3's does — enough for
/// an [`infr_llama::chat::OaiRenderer`] and the grammar environment, with no model download.
fn chat_only_gguf() -> infr_testkit::gguf::TempGguf {
    chat_only_gguf_with(
        "{% for m in messages %}{{ '<|im_start|>' + m.role + '\\n' + m.content + \
         '<|im_end|>\\n' }}{% endfor %}{% if add_generation_prompt %}{{ \
         '<|im_start|>assistant\\n' }}{% if enable_thinking is defined and \
         enable_thinking is false %}{{ '<think>\\n\\n</think>\\n\\n' }}{% endif \
         %}{% endif %}",
    )
}

/// [`chat_only_gguf`] with the chat template `template`.
fn chat_only_gguf_with(template: &str) -> infr_testkit::gguf::TempGguf {
    chat_gguf_with_tokens(template, &[])
}

/// [`chat_only_gguf_with`] with `extra` CONTROL tokens in the vocabulary too.
fn chat_gguf_with_tokens(template: &str, extra: &[&str]) -> infr_testkit::gguf::TempGguf {
    use infr_testkit::gguf::{Meta, SyntheticModel, TempGguf};
    // The byte-level alphabet: one token per byte, as GPT-2's BPE spells bytes.
    let mut bytes: Vec<String> = (0u8..=255)
        .map(|b| {
            let c = match b {
                b'!'..=b'~' | 0xA1..=0xAC | 0xAE..=0xFF => char::from(b),
                _ => char::from_u32(256 + u32::from(b)).expect("a char"),
            };
            c.to_string()
        })
        .collect();
    bytes.sort_unstable();
    bytes.dedup();
    let mut types = vec![1i32; bytes.len()];
    let mut tokens = bytes;
    for (t, ty) in [
        ("<|im_start|>", 3),
        ("<|im_end|>", 3),
        ("<think>", 4),
        ("</think>", 4),
        ("<tool_call>", 4),
        ("</tool_call>", 4),
    ] {
        tokens.push(t.to_string());
        types.push(ty);
    }
    for t in extra {
        tokens.push((*t).to_string());
        types.push(3);
    }
    let eos = tokens.iter().position(|t| t == "<|im_end|>").expect("eos") as u32;
    let model = SyntheticModel {
        meta: vec![
            ("tokenizer.ggml.model".into(), Meta::Str("gpt2".into())),
            ("tokenizer.ggml.tokens".into(), Meta::StrArr(tokens)),
            ("tokenizer.ggml.token_type".into(), Meta::I32Arr(types)),
            ("tokenizer.ggml.merges".into(), Meta::StrArr(Vec::new())),
            ("tokenizer.ggml.eos_token_id".into(), Meta::U32(eos)),
            ("tokenizer.chat_template".into(), Meta::Str(template.into())),
        ],
        tensors: Vec::new(),
    };
    TempGguf::write("chat-only", &model)
}

/// A serve backend over [`chat_only_gguf`]'s renderer, with no model: `generate` records the
/// prompt and replies with `reply`'s pieces. `renders` counts every reach for the renderer —
/// the render, the constraint build and the token count all go through it.
pub(super) struct ScriptBackend {
    pub(super) gguf: infr_testkit::gguf::TempGguf,
    pub(super) renderer: infr_llama::chat::OaiRenderer,
    watch: infr_llama::WeightWatch,
    constrains: bool,
    renders: std::sync::atomic::AtomicUsize,
    reply: Vec<&'static str>,
    /// What `generate` reports as `natural_stop`: whether the reply ended on EOS.
    natural_stop: bool,
    /// What `generate` reports as `grammar_stuck`.
    grammar_stuck: bool,
    /// What `generate` reports as `ctx_full`.
    ctx_full: bool,
    /// Whether the reply's tokens are all told before one piece holds their text.
    one_piece: bool,
    /// Whether `generate` feeds its scripted pieces through any `constraint` and stops once
    /// `Constraint::stopped` is reached.
    follow_constraint: bool,
    /// The error `generate` fails with.
    failure: Option<fn() -> anyhow::Error>,
    pub(super) prompts: Arc<std::sync::Mutex<Vec<String>>>,
}

impl ScriptBackend {
    fn new(constrains: bool, reply: &[&'static str]) -> Self {
        Self::over(chat_only_gguf(), constrains, reply)
    }

    /// A backend whose chat template is `template`.
    pub(super) fn with_template(template: &str, constrains: bool, reply: &[&'static str]) -> Self {
        Self::over(chat_only_gguf_with(template), constrains, reply)
    }

    pub(super) fn over(
        gguf: infr_testkit::gguf::TempGguf,
        constrains: bool,
        reply: &[&'static str],
    ) -> Self {
        Self {
            renderer: infr_llama::chat::OaiRenderer::open(gguf.path(), Arc::new(Config::default()))
                .expect("renderer"),
            watch: infr_llama::WeightWatch::open_model(gguf.path()).expect("watch"),
            gguf,
            constrains,
            renders: Default::default(),
            reply: reply.to_vec(),
            natural_stop: true,
            grammar_stuck: false,
            ctx_full: false,
            one_piece: false,
            follow_constraint: false,
            failure: None,
            prompts: Default::default(),
        }
    }

    /// The same backend, reporting its reply as cut off (`natural_stop: false`).
    pub(super) fn cut_off(mut self) -> Self {
        self.natural_stop = false;
        self
    }

    /// The same backend, feeding its scripted pieces through any `constraint` passed to
    /// `generate` and stopping as soon as the grammar finishes.
    fn constrained(mut self) -> Self {
        self.follow_constraint = true;
        self
    }

    /// The same backend, reporting its reply as ended by a full context.
    fn full(mut self) -> Self {
        self.natural_stop = false;
        self.ctx_full = true;
        self
    }

    /// The same backend, reporting its grammar as stuck (`grammar_stuck: true`), which is no
    /// stop.
    fn stuck(mut self) -> Self {
        self.natural_stop = false;
        self.grammar_stuck = true;
        self
    }

    fn renders(&self) -> usize {
        self.renders.load(std::sync::atomic::Ordering::Relaxed)
    }
}

impl GenBackend for ScriptBackend {
    fn renderer(&self) -> &infr_llama::chat::OaiRenderer {
        self.renders
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        &self.renderer
    }
    fn weights(&self) -> &infr_llama::WeightWatch {
        &self.watch
    }
    fn max_new_default(&self) -> usize {
        64
    }
    fn request_ctx(
        &self,
        sampling: infr_llama::sampling::RequestSampling,
    ) -> infr_llama::sampling::RequestCtx {
        infr_llama::sampling::RequestCtx::new(sampling)
    }
    fn can_constrain(&self) -> bool {
        self.constrains
    }
    fn max_prompt_tokens(&self) -> Option<usize> {
        Some(4095)
    }
    fn generate(
        &self,
        prompt: &str,
        _max_new: usize,
        constraint: Option<&mut infr_llama::grammar::Constraint>,
        req: &infr_llama::sampling::RequestCtx,
        on_piece: &mut dyn FnMut(&str),
    ) -> anyhow::Result<infr_llama::GenStats> {
        self.prompts.lock().unwrap().push(prompt.to_string());
        if let Some(failure) = self.failure {
            return Err(failure());
        }
        if self.follow_constraint
            && let Some(c) = constraint
        {
            let mut n_gen = 0;
            for p in &self.reply {
                for id in self.renderer.encode_ids(p)? {
                    if !c.try_accept(id)? {
                        anyhow::bail!("scripted piece {p:?} rejected by constraint");
                    }
                }
                n_gen += 1;
                req.token_generated(p.len());
                on_piece(p);
                if c.stopped() {
                    return Ok(infr_llama::GenStats {
                        n_gen,
                        natural_stop: true,
                        ..Default::default()
                    });
                }
                if req.aborted() {
                    return Ok(infr_llama::GenStats {
                        n_gen,
                        ..Default::default()
                    });
                }
            }
            return Ok(infr_llama::GenStats {
                n_gen,
                natural_stop: self.natural_stop && c.accepting()?,
                ctx_full: self.ctx_full,
                ..Default::default()
            });
        }
        if self.one_piece {
            req.hands_over_blocks();
            for p in &self.reply {
                req.token_generated(p.len());
            }
            on_piece(&self.reply.concat());
        } else {
            for p in &self.reply {
                req.token_generated(p.len());
                on_piece(p);
            }
        }
        Ok(infr_llama::GenStats {
            n_gen: self.reply.len(),
            natural_stop: self.natural_stop,
            grammar_stuck: self.grammar_stuck,
            ctx_full: self.ctx_full,
            ..Default::default()
        })
    }

    fn generate_ids(
        &self,
        prompt_tokens: &[u32],
        max_new: usize,
        constraint: Option<&mut infr_llama::grammar::Constraint>,
        req: &infr_llama::sampling::RequestCtx,
        on_piece: &mut dyn FnMut(&str),
    ) -> anyhow::Result<infr_llama::GenStats> {
        // Use `&self.renderer` directly so mock decodes do not increment `self.renders`.
        let prompt = self.renderer.decode_ids(prompt_tokens)?;
        self.generate(&prompt, max_new, constraint, req, on_piece)
    }
}

pub(super) fn params_with(format: Option<infr_server::ResponseFormat>) -> infr_server::GenParams {
    infr_server::GenParams {
        response_format: format,
        ..Default::default()
    }
}

pub(super) fn user_hi() -> [infr_chat::ChatMessage; 1] {
    [infr_chat::ChatMessage {
        role: "user".into(),
        content: "hi".into(),
        ..Default::default()
    }]
}

pub(super) fn weather_tools() -> serde_json::Value {
    serde_json::json!([{"type": "function", "function": {
        "name": "get_weather",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}
    }}])
}

/// A forced tool call that did not complete is a `200` with `finish_reason: "length"` and no
/// call, not a `500`: the budget ran out (`n_gen == max_new`, EOS not taken) or the request
/// was cancelled after prefill. A reply that ended on EOS mid-call is the grammar's fault and
/// stays an error.
#[test]
fn an_unfinished_forced_tool_call_finishes_as_length() {
    let tools = weather_tools();
    let cut: &[&'static str] = &[
        r#"{"name": "get_weather", "#,
        r#""arguments": "#,
        r#"{"city": "Os"#,
    ];
    let run = |be: &ScriptBackend, cancelled: bool| {
        let mut deltas = 0;
        let params = infr_server::GenParams {
            max_tokens: Some(cut.len() as u32),
            ..Default::default()
        };
        let out = run_chat(
            be,
            &user_hi(),
            Some(&tools),
            Some(&infr_chat::ToolChoice::Required),
            &params,
            &Arc::new(std::sync::atomic::AtomicBool::new(cancelled)),
            &mut |_| deltas += 1,
        );
        (out, deltas)
    };

    let (out, deltas) = run(&ScriptBackend::new(true, cut).cut_off(), false);
    let out = out.expect("a call cut by max_tokens is not an error");
    assert_eq!(out.finish, infr_server::Finish::Length);
    assert_eq!(deltas, 0, "no partial text or call goes out");

    let (out, deltas) = run(&ScriptBackend::new(true, cut), true);
    let out = out.expect("a cancelled call is not an error");
    assert_eq!(out.finish, infr_server::Finish::Length);
    assert_eq!(deltas, 0);

    let (out, deltas) = run(&ScriptBackend::new(true, cut), false);
    let err = out.expect_err("an EOS mid-call is the grammar's fault");
    assert!(err.to_string().contains("parseable"), "{err}");
    assert_eq!(deltas, 0);
}

/// The error of a forced tool call whose generation ends in what `failure` makes.
fn failed_forced_call(failure: fn() -> anyhow::Error) -> anyhow::Error {
    let mut be = ScriptBackend::new(true, &[]);
    be.failure = Some(failure);
    run_chat(
        &be,
        &user_hi(),
        Some(&weather_tools()),
        Some(&infr_chat::ToolChoice::Required),
        &infr_server::GenParams::default(),
        &Default::default(),
        &mut |_| {},
    )
    .expect_err("the generation failed")
}

/// The server tells a cancellation from a failure by its type.
#[test]
fn a_cancelled_forced_tool_call_keeps_the_type_of_its_cancellation() {
    let err = failed_forced_call(|| infr_core::RequestCancelled.into());
    assert!(err.is::<infr_core::RequestCancelled>(), "{err:#}");
}

/// The server answers its own stop `503` by the abort's type.
#[test]
fn a_stopped_forced_tool_call_keeps_the_type_of_its_abort() {
    let err = failed_forced_call(|| infr_core::Error::Aborted.into());
    assert!(infr_core::shutdown::is_shutdown_abort(&*err), "{err:#}");
}

/// A failed forced call's message is its outermost one only; its causes stay on the error, for the
/// server to log, each of them once.
#[test]
fn a_failed_forced_tool_call_keeps_the_cause_out_of_the_answer() {
    let err = failed_forced_call(|| {
        anyhow::anyhow!("the device was lost").context("submitting the step")
    });
    assert_eq!(
        err.to_string(),
        "forced tool call failed: submitting the step"
    );
    assert_eq!(
        format!("{err:#}"),
        "forced tool call failed: submitting the step: the device was lost"
    );

    let err = failed_forced_call(|| anyhow::anyhow!("the device was lost"));
    assert_eq!(
        format!("{err:#}"),
        "forced tool call failed: the device was lost"
    );
}

/// A grammar that got stuck is never a normal stop, and never the client's fault: a schema
/// that accepts nothing is refused when it compiles. Under a forced tool call and under
/// `response_format` alike (with or without tokens out, with or without tools) it is a server
/// error, not a `ParamError`, not `length` and not the "parseable call" error of an EOS
/// mid-call. A reply cut by its budget stays `length`.
#[test]
fn a_stuck_grammar_is_a_server_error_never_a_400_or_a_stop() {
    let tools = weather_tools();
    let forced = |be: &ScriptBackend| {
        run_chat(
            be,
            &user_hi(),
            Some(&tools),
            Some(&infr_chat::ToolChoice::Required),
            &infr_server::GenParams::default(),
            &Arc::new(std::sync::atomic::AtomicBool::new(false)),
            &mut |_| {},
        )
    };
    let err = forced(&ScriptBackend::new(true, &[r#"{"name": "get_"#]).stuck())
        .expect_err("a stuck call grammar is an error");
    assert!(
        err.downcast_ref::<infr_server::ParamError>().is_none(),
        "{err}"
    );
    assert!(err.to_string().contains("allowed no token"), "{err}");

    let json = |be: &ScriptBackend, tools: Option<&serde_json::Value>| {
        let mut content = String::new();
        let out = run_chat(
            be,
            &user_hi(),
            tools,
            None,
            &params_with(Some(infr_server::ResponseFormat::JsonObject)),
            &Arc::new(std::sync::atomic::AtomicBool::new(false)),
            &mut |d| {
                if let infr_chat::Delta::Content(t) = d {
                    content.push_str(&t)
                }
            },
        );
        (out, content)
    };
    let stuck_json = [
        (
            "a stuck json_object request is a 500, not a 400: no tokens",
            ScriptBackend::new(true, &[]),
            None,
        ),
        (
            "json_object, mid-reply",
            ScriptBackend::new(true, &["{\"a\""]),
            None,
        ),
        (
            "with a tool-call branch",
            ScriptBackend::new(true, &[]),
            Some(&tools),
        ),
    ];
    for (what, be, offered) in stuck_json {
        let (out, _) = json(&be.stuck(), offered);
        let err = out.expect_err(what);
        assert!(
            err.downcast_ref::<infr_server::ParamError>().is_none(),
            "{what}: {err}"
        );
        assert!(
            err.to_string().contains("allowed no token"),
            "{what}: {err}"
        );
    }

    // A budget cut is `length`.
    let params = infr_server::GenParams {
        max_tokens: Some(1),
        ..params_with(Some(infr_server::ResponseFormat::JsonObject))
    };
    let out = run_chat(
        &ScriptBackend::new(true, &["{\"a\""]).cut_off(),
        &user_hi(),
        None,
        None,
        &params,
        &Arc::new(std::sync::atomic::AtomicBool::new(false)),
        &mut |_| {},
    )
    .expect("a budget cut is not an error");
    assert_eq!(out.finish, infr_server::Finish::Length);
}

/// A JSON reply with a `name` field is content while `get_weather` is the only tool offered,
/// not a call to a tool named after the field; a call to `get_weather` still fires.
#[test]
fn a_json_answer_with_a_name_field_is_content_not_a_call() {
    let tools = weather_tools();
    let run = |reply: &[&'static str]| {
        let be = ScriptBackend::new(false, reply);
        let (mut content, mut calls) = (String::new(), Vec::new());
        let outcome = run_chat(
            &be,
            &user_hi(),
            Some(&tools),
            None,
            &params_with(None),
            &Arc::new(std::sync::atomic::AtomicBool::new(false)),
            &mut |d| match d {
                infr_chat::Delta::Content(t) => content.push_str(&t),
                infr_chat::Delta::ToolCall { name, .. } => calls.push(name),
                _ => {}
            },
        )
        .expect("generate");
        (content, calls, outcome.finish)
    };
    let (content, calls, finish) = run(&["{\"name\": \"Alice\", ", "\"age\": 30}"]);
    assert_eq!(content, "{\"name\": \"Alice\", \"age\": 30}");
    assert!(calls.is_empty(), "{calls:?}");
    assert_eq!(finish, infr_server::Finish::Stop);

    let (content, calls, _) = run(&["{\"name\": \"get_weather\", ", "\"parameters\": {}}"]);
    assert_eq!(
        (content.as_str(), calls),
        ("", vec!["get_weather".to_string()])
    );
}

/// A `<think>` inside a tool call's arguments (a file being written that mentions the tag)
/// stays in the call: one `ToolCall` with the text intact and no reasoning (the wire layer then
/// answers `tool_calls`).
#[test]
fn a_think_inside_tool_arguments_fires_the_call() {
    let tools = serde_json::json!([{"type": "function", "function": {
        "name": "write_file",
        "parameters": {"type": "object", "properties": {"content": {"type": "string"}}}
    }}]);
    let be = ScriptBackend::new(
        false,
        &[
            "<tool_call>{\"name\":\"write_file\",\"arguments\":{\"content\":\"<th",
            "ink>x</think>\"}}</tool_call>",
        ],
    );
    let (mut reasoning, mut content, mut calls) = (String::new(), String::new(), Vec::new());
    run_chat(
        &be,
        &user_hi(),
        Some(&tools),
        None,
        &params_with(None),
        &Arc::new(std::sync::atomic::AtomicBool::new(false)),
        &mut |d| match d {
            infr_chat::Delta::Reasoning(t) => reasoning.push_str(&t),
            infr_chat::Delta::Content(t) => content.push_str(&t),
            infr_chat::Delta::ToolCall { name, arguments } => calls.push((name, arguments)),
            _ => {}
        },
    )
    .expect("generate");
    assert_eq!((reasoning.as_str(), content.as_str()), ("", ""));
    assert_eq!(
        calls,
        vec![(
            "write_file".to_string(),
            "{\"content\":\"<think>x</think>\"}".to_string()
        )]
    );
}

/// A forced tool call is rendered with thinking off, as `response_format` is: on a template that
/// prefills `<think>` when thinking is on, the prompt must not end inside that open block.
#[test]
fn a_forced_tool_call_is_not_written_inside_an_open_think() {
    let template = "{% for m in messages %}{{ '<|im_start|>' + m.role + '\\n' + m.content + \
                    '<|im_end|>\\n' }}{% endfor %}{% if add_generation_prompt %}{{ \
                    '<|im_start|>assistant\\n' }}{% if enable_thinking is defined and \
                    enable_thinking is false %}{{ '<think>\\n\\n</think>\\n\\n' }}{% \
                    else %}{{ '<think>\\n' }}{% endif %}{% endif %}";
    let be = ScriptBackend::with_template(template, true, &[]);
    let msgs = user_hi();
    let tools = weather_tools();
    // Thinking is on for the free arm: the template prefills the opener.
    let free = prepare(&be, &msgs, Some(&tools), None, &params_with(None)).expect("prepare");
    assert!(free.prompt.ends_with("<think>\n"), "{:?}", free.prompt);
    for forced in [
        infr_chat::ToolChoice::Required,
        infr_chat::ToolChoice::Function("get_weather".into()),
    ] {
        let p =
            prepare(&be, &msgs, Some(&tools), Some(&forced), &params_with(None)).expect("prepare");
        assert!(matches!(p.plan, Plan::ForcedTool(_)), "{forced:?}");
        assert!(p.prompt.ends_with("<tool_call>\n"), "{forced:?}");
        let before_call = p
            .prompt
            .strip_suffix("<tool_call>\n")
            .expect("ends with the opener");
        assert!(
            before_call.ends_with("</think>\n\n"),
            "{forced:?}: {before_call:?}"
        );
    }
}

/// How `tools`, `tool_choice` and `response_format` combine
/// (docs/backlog/serve-json-mode-leftovers.md): a forced call wins and primes the call opener;
/// with tools callable (`auto` or unset) the JSON grammar also admits calls, as OpenAI allows;
/// `none` or no tools leaves JSON only. Every `response_format` plan and every forced call renders
/// with thinking off; free text keeps it. No model: a template-only GGUF.
#[test]
fn response_format_and_tools_combine_as_openai_does() {
    let be = ScriptBackend::new(true, &[]);
    let msgs = user_hi();
    let tools = weather_tools();
    let json = params_with(Some(infr_server::ResponseFormat::JsonObject));
    let plan = |tools: Option<&serde_json::Value>, choice: Option<&infr_chat::ToolChoice>| {
        prepare(&be, &msgs, tools, choice, &json).expect("prepare")
    };
    const NO_THINK: &str = "<think>\n\n</think>\n\n";

    for forced in [
        infr_chat::ToolChoice::Required,
        infr_chat::ToolChoice::Function("get_weather".into()),
    ] {
        let p = plan(Some(&tools), Some(&forced));
        assert!(matches!(p.plan, Plan::ForcedTool(_)), "{forced:?}");
        assert!(
            p.prompt.ends_with(&format!("{NO_THINK}<tool_call>\n")),
            "{forced:?}: {:?}",
            p.prompt
        );
    }
    for choice in [None, Some(infr_chat::ToolChoice::Auto)] {
        let p = plan(Some(&tools), choice.as_ref());
        assert!(
            matches!(p.plan, Plan::Json { calls: Some(_), .. }),
            "{choice:?}"
        );
        assert!(p.prompt.ends_with(NO_THINK), "{choice:?}: {:?}", p.prompt);
    }
    for (t, choice) in [
        (Some(&tools), Some(infr_chat::ToolChoice::None)),
        (None, None),
    ] {
        let p = plan(t, choice.as_ref());
        assert!(
            matches!(p.plan, Plan::Json { calls: None, .. }),
            "{choice:?}"
        );
        assert!(p.prompt.ends_with(NO_THINK));
    }
    let free = prepare(&be, &msgs, Some(&tools), None, &params_with(None)).expect("prepare");
    assert!(matches!(&free.plan, Plan::Free { tools: Some(t), .. } if t.declares("get_weather")));
    assert!(
        !free.prompt.ends_with(NO_THINK),
        "thinking stays on: {:?}",
        free.prompt
    );

    // The count is the planned prompt's, against the backend's limit.
    let prepared = prepare_for_server(&be, &msgs, None, None, &json).expect("prepare");
    let want = be
        .renderer
        .count_tokens(&plan(None, None).prompt)
        .expect("tokenize");
    assert_eq!(prepared.prompt_tokens as usize, want);
    assert_eq!(prepared.context_length, Some(4095));
}

/// A request prepared for the server renders, builds its constraint and counts
/// its tokens once; generating from that preparation reaches for the renderer no more, and
/// generates the very prompt that was counted. Generation through the constrained reply path
/// still yields the reply as content.
#[test]
fn a_prepared_request_is_rendered_once() {
    let be = ScriptBackend::new(true, &["{\"a\"", ": 1}"]);
    let msgs = user_hi();
    let json = params_with(Some(infr_server::ResponseFormat::JsonObject));
    let prepared = prepare_for_server(&be, &msgs, None, None, &json).expect("prepare");
    let after_prepare = be.renders();
    assert!(after_prepare > 0);
    let state: Prepared = prepared.into_state().expect("our own state");
    let counted_prompt = state.prompt.clone();
    let mut content = String::new();
    let outcome = run_prepared(
        &be,
        state,
        &json,
        &Arc::new(std::sync::atomic::AtomicBool::new(false)),
        &mut |d| {
            if let infr_chat::Delta::Content(t) = d {
                content.push_str(&t);
            }
        },
    )
    .expect("generate");
    assert_eq!(be.renders(), after_prepare, "generation rendered again");
    assert_eq!(*be.prompts.lock().unwrap(), vec![counted_prompt]);
    assert_eq!(content, "{\"a\": 1}");
    assert_eq!(outcome.finish, infr_server::Finish::Stop);

    // Unprepared, `run_chat` prepares itself — once.
    let be = ScriptBackend::new(true, &["{}"]);
    run_chat(
        &be,
        &msgs,
        None,
        None,
        &json,
        &Arc::new(std::sync::atomic::AtomicBool::new(false)),
        &mut |_| {},
    )
    .expect("generate");
    let once = be.renders();
    let be2 = ScriptBackend::new(true, &[]);
    prepare(&be2, &msgs, None, None, &json).expect("prepare");
    assert_eq!(once, be2.renders(), "run_chat prepared more than once");
}

/// What cannot be honoured is a `400` naming the field at fault, before anything generates: a
/// schema the grammar engine rejects (the tools' fault when a tool's schema is), a malformed
/// tool, or a constraint on a backend that cannot apply one. A `oneOf` is no longer one of
/// them.
#[test]
fn an_unenforceable_request_is_a_param_error_naming_its_field() {
    let be = ScriptBackend::new(true, &[]);
    let plain = ScriptBackend::new(false, &[]);
    let msgs = user_hi();
    let param_of = |r: anyhow::Result<Prepared>| -> (&'static str, String) {
        let e = r.err().expect("must be refused");
        let p = e
            .downcast_ref::<infr_server::ParamError>()
            .unwrap_or_else(|| panic!("untyped: {e:#}"));
        (p.param, p.message.clone())
    };
    let schema = |v| params_with(Some(infr_server::ResponseFormat::JsonSchema(v)));
    let bad = schema(serde_json::json!({"if": {}}));
    let (param, msg) = param_of(prepare(&be, &msgs, None, None, &bad));
    assert_eq!(param, "response_format");
    assert!(msg.contains("if"), "{msg}");

    let json = params_with(Some(infr_server::ResponseFormat::JsonObject));
    let bad_tool = serde_json::json!([{"type": "function", "function": {
        "name": "f", "parameters": {"if": {}}
    }}]);
    assert_eq!(
        param_of(prepare(&be, &msgs, Some(&bad_tool), None, &json)).0,
        "tools"
    );
    assert_eq!(
        param_of(prepare(
            &be,
            &msgs,
            Some(&bad_tool),
            Some(&infr_chat::ToolChoice::Required),
            &params_with(None)
        ))
        .0,
        "tools"
    );
    let nameless = serde_json::json!([{"type": "function", "function": {}}]);
    assert_eq!(
        param_of(prepare(&be, &msgs, Some(&nameless), None, &json)).0,
        "tools"
    );
    let one_of = serde_json::json!([{"type": "function", "function": {
        "name": "f", "parameters": {"oneOf": [
            {"type": "object", "properties": {"a": {"type": "string"}}},
            {"type": "object", "properties": {"b": {"type": "integer"}}}
        ]}
    }}]);
    assert!(
        prepare(&be, &msgs, Some(&one_of), None, &json).is_ok(),
        "oneOf in a tool"
    );

    assert_eq!(
        param_of(prepare(&plain, &msgs, None, None, &json)).0,
        "response_format"
    );
    let tools = serde_json::json!([{"type": "function", "function": {"name": "f"}}]);
    assert_eq!(
        param_of(prepare(
            &plain,
            &msgs,
            Some(&tools),
            Some(&infr_chat::ToolChoice::Required),
            &params_with(None)
        ))
        .0,
        "tool_choice"
    );
    // A backend that cannot constrain is refused before any grammar is compiled: the bad
    // tool schema is never reached.
    assert_eq!(
        param_of(prepare(
            &plain,
            &msgs,
            Some(&bad_tool),
            Some(&infr_chat::ToolChoice::Required),
            &params_with(None)
        ))
        .0,
        "tool_choice"
    );
    assert_eq!(
        param_of(prepare(&plain, &msgs, None, None, &bad)).0,
        "response_format"
    );
    // Free text needs no constraint, so the same backend serves it.
    assert!(prepare(&plain, &msgs, None, None, &params_with(None)).is_ok());
}

/// A model that keeps `ChatModel`'s default `generate_constrained` fails a
/// constrained request with the typed `ConstraintUnsupported`, which serve answers as a `400`
/// naming the field that asked for the grammar — not a `500`.
#[test]
fn an_unsupported_constraint_from_the_backend_is_a_param_error() {
    for (field, want) in [
        ("response_format", "response_format"),
        ("tool_choice", "tool_choice"),
    ] {
        let e: anyhow::Error = infr_llama::grammar::ConstraintUnsupported.into();
        let mapped = unsupported_constraint(&e, want).expect("typed");
        let p = mapped
            .downcast_ref::<infr_server::ParamError>()
            .expect("a ParamError");
        assert_eq!(p.param, want, "{field}");
    }
    assert!(unsupported_constraint(&anyhow::anyhow!("other"), "tools").is_none());
}

/// A model whose session opens after the generator is built: `limit` is what it reports once
/// open, `0` before.
struct LateSession(Arc<std::sync::atomic::AtomicUsize>);

impl infr_llama::chat::ChatModel for LateSession {
    fn render(&self, _messages: &[(&str, &str)]) -> anyhow::Result<String> {
        Ok(String::new())
    }

    fn generate(
        &mut self,
        _prompt: &str,
        _max_new: usize,
        _req: Option<&infr_llama::sampling::RequestCtx>,
        _on_piece: &mut dyn FnMut(&str),
    ) -> anyhow::Result<infr_llama::GenStats> {
        Ok(Default::default())
    }

    fn max_prompt_tokens(&self) -> Option<usize> {
        match self.0.load(std::sync::atomic::Ordering::Relaxed) {
            0 => None,
            n => Some(n),
        }
    }

    /// One row more than the longest prompt, as a session's.
    fn ctx_len(&self) -> Option<usize> {
        self.max_prompt_tokens().map(|n| n + 1)
    }
}

/// The serialised generator learns a session's size when a request is prepared, not only after
/// a generation: a session opened after construction bounds the very next request, and a
/// generation holding the model is never waited on.
#[test]
fn a_late_session_bounds_the_next_prepared_request() {
    let gguf = chat_only_gguf();
    let limit = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let generator = SeamGenerator {
        model: std::sync::Mutex::new(Box::new(LateSession(limit.clone()))),
        renderer: infr_llama::chat::OaiRenderer::open(gguf.path(), Arc::new(Config::default()))
            .expect("renderer"),
        watch: infr_llama::WeightWatch::open_model(gguf.path()).expect("watch"),
        backend: "cpu",
        facts: Default::default(),
        vocab: 0,
        constrains: false,
        logprobs: false,
        max_prompt: 0.into(),
        embeds: false,
        embd_dim: None,
        generates: true,
    };
    let ctx = || infr_server::ChatGenerator::status(&generator).ctx_per_slot;
    assert_eq!(GenBackend::max_prompt_tokens(&generator), None);
    assert_eq!(ctx(), None);
    limit.store(4095, std::sync::atomic::Ordering::Relaxed);
    assert_eq!(GenBackend::max_prompt_tokens(&generator), Some(4095));
    assert_eq!(ctx(), Some(4096));
    // The model card's `context_length` is this bound.
    assert_eq!(
        infr_server::ChatGenerator::context_length(&generator),
        Some(4095)
    );
    // While a generation holds the model, the last value read stands.
    let held = generator.model.lock().unwrap();
    limit.store(10, std::sync::atomic::Ordering::Relaxed);
    assert_eq!(GenBackend::max_prompt_tokens(&generator), Some(4095));
    drop(held);
    // The request prepared under the lock could not refresh the facts.
    assert_eq!(ctx(), Some(4096));
}

/// A mock [`infr_llama::chat::ChatModel`] exposing static `device_name` and `ctx_len`.
struct StatusChat {
    device: Option<String>,
    ctx: Option<usize>,
}

impl infr_llama::chat::ChatModel for StatusChat {
    fn render(&self, _messages: &[(&str, &str)]) -> anyhow::Result<String> {
        Ok(String::new())
    }

    fn generate(
        &mut self,
        _prompt: &str,
        _max_new: usize,
        _req: Option<&infr_llama::sampling::RequestCtx>,
        _on_piece: &mut dyn FnMut(&str),
    ) -> anyhow::Result<infr_llama::GenStats> {
        Ok(Default::default())
    }

    fn device_name(&self) -> Option<String> {
        self.device.clone()
    }

    fn ctx_len(&self) -> Option<usize> {
        self.ctx
    }
}

/// A model whose session opens at its first generation and is reopened larger by the next.
struct GrowingChat(Option<usize>);

impl infr_llama::chat::ChatModel for GrowingChat {
    fn render(&self, _messages: &[(&str, &str)]) -> anyhow::Result<String> {
        Ok(String::new())
    }

    fn generate(
        &mut self,
        _prompt: &str,
        _max_new: usize,
        _req: Option<&infr_llama::sampling::RequestCtx>,
        _on_piece: &mut dyn FnMut(&str),
    ) -> anyhow::Result<infr_llama::GenStats> {
        self.0 = Some(self.0.map_or(8192, |ctx| ctx * 2));
        Ok(Default::default())
    }

    fn device_name(&self) -> Option<String> {
        self.0.map(|_| "late device".into())
    }

    fn ctx_len(&self) -> Option<usize> {
        self.0
    }
}

#[test]
fn the_status_follows_a_session_that_a_generation_opens_or_regrows() {
    let gguf = chat_only_gguf();
    let generator = SeamGenerator::from_parts(
        Box::new(GrowingChat(None)),
        infr_llama::chat::OaiRenderer::open(gguf.path(), Arc::new(Config::default()))
            .expect("renderer"),
        infr_llama::WeightWatch::open_model(gguf.path()).expect("watch"),
        "vulkan",
        0,
    );
    let status = infr_server::ChatGenerator::status(&generator);
    assert_eq!((status.device, status.ctx_per_slot), (None, None));
    let req = infr_llama::sampling::RequestCtx::new(Default::default());
    for ctx in [8192, 16384] {
        GenBackend::generate(&generator, "a", 1, None, &req, &mut |_| {}).expect("generates");
        let status = infr_server::ChatGenerator::status(&generator);
        assert_eq!(status.device.as_deref(), Some("late device"));
        assert_eq!(status.ctx_per_slot, Some(ctx));
    }
}

#[test]
fn a_vulkan_model_with_no_memory_reader_reports_no_memory_rather_than_the_hosts() {
    let gguf = chat_only_gguf();
    let generator = SeamGenerator::from_parts(
        Box::new(GrowingChat(Some(4096))),
        infr_llama::chat::OaiRenderer::open(gguf.path(), Arc::new(Config::default()))
            .expect("renderer"),
        infr_llama::WeightWatch::open_model(gguf.path()).expect("watch"),
        "vulkan",
        0,
    );
    assert_eq!(infr_server::ChatGenerator::status(&generator).memory, None);
}

/// A model whose backend offers a memory reader.
#[cfg(vulkan_backend)]
struct ReaderChat;

#[cfg(vulkan_backend)]
impl infr_llama::chat::ChatModel for ReaderChat {
    fn render(&self, _messages: &[(&str, &str)]) -> anyhow::Result<String> {
        Ok(String::new())
    }

    fn generate(
        &mut self,
        _prompt: &str,
        _max_new: usize,
        _req: Option<&infr_llama::sampling::RequestCtx>,
        _on_piece: &mut dyn FnMut(&str),
    ) -> anyhow::Result<infr_llama::GenStats> {
        Ok(Default::default())
    }

    fn vram_reader(&self) -> Option<infr_llama::chat::VramReader> {
        Some(Arc::new(|| infr_vulkan::VramInfo {
            total: 8 << 30,
            available: 3 << 30,
            live: true,
            ..Default::default()
        }))
    }
}

#[cfg(vulkan_backend)]
#[test]
fn a_vulkan_models_memory_reader_is_what_the_status_reports() {
    let gguf = chat_only_gguf();
    let generator = SeamGenerator::from_parts(
        Box::new(ReaderChat),
        infr_llama::chat::OaiRenderer::open(gguf.path(), Arc::new(Config::default()))
            .expect("renderer"),
        infr_llama::WeightWatch::open_model(gguf.path()).expect("watch"),
        "vulkan",
        0,
    );
    let memory = status_beside_a_generation(generator).memory;
    let memory = memory.expect("the reader's figures");
    assert_eq!(memory.total_bytes, 8 << 30);
    assert_eq!(memory.available_bytes, 3 << 30);
    assert!(memory.live);
}

/// `generator`'s status, asked while its model's lock is held, as by a generation. Another thread
/// asks, so that a status which waits for the lock fails the test rather than hanging it.
fn status_beside_a_generation(generator: SeamGenerator) -> infr_server::GeneratorStatus {
    let generator = Arc::new(generator);
    let asked = generator.clone();
    let (tx, rx) = std::sync::mpsc::channel();
    let held = generator.model.lock().unwrap();
    std::thread::spawn(move || tx.send(infr_server::ChatGenerator::status(&*asked)));
    let status = rx
        .recv_timeout(std::time::Duration::from_secs(60))
        .expect("status waited for the model's lock");
    drop(held);
    status
}

/// `SeamGenerator::status()` never locks `self.model`, and it reports the captured device,
/// context window, and the memory of the host (CPU) or of the default device's working set
/// (Metal, on macOS).
#[test]
fn seam_generator_status_is_lock_free_and_reports_its_memory() {
    let gguf = chat_only_gguf();
    let cfg = Arc::new(Config::default());

    let cpu_gen = SeamGenerator::from_parts(
        Box::new(StatusChat {
            device: Some("cpu".into()),
            ctx: Some(8192),
        }),
        infr_llama::chat::OaiRenderer::open(gguf.path(), cfg.clone()).expect("renderer"),
        infr_llama::WeightWatch::open_model(gguf.path()).expect("watch"),
        "cpu",
        0,
    );
    let status = status_beside_a_generation(cpu_gen);

    assert_eq!(status.backend, "cpu");
    assert_eq!(status.device.as_deref(), Some("cpu"));
    assert_eq!(status.ctx_per_slot, Some(8192));
    if infr_plat::mem::total().is_some() && infr_plat::mem::available().is_some() {
        let mem = status.memory.expect("CPU backend reports host memory");
        assert!(mem.total_bytes > 0);
        assert_eq!(mem.device_total_bytes, mem.total_bytes);
        assert!(mem.available_bytes <= mem.total_bytes);
        assert_eq!(mem.limit_bytes, None);
        assert!(mem.live);
        assert!(mem.unified);
    }

    let metal_gen = SeamGenerator::from_parts(
        Box::new(StatusChat {
            device: Some("Apple M3 Max".into()),
            ctx: Some(4096),
        }),
        infr_llama::chat::OaiRenderer::open(gguf.path(), cfg).expect("renderer"),
        infr_llama::WeightWatch::open_model(gguf.path()).expect("watch"),
        "metal",
        0,
    );
    let status = status_beside_a_generation(metal_gen);

    assert_eq!(status.backend, "metal");
    assert_eq!(status.device.as_deref(), Some("Apple M3 Max"));
    assert_eq!(status.ctx_per_slot, Some(4096));
    #[cfg(metal_backend)]
    {
        let set = infr_llama::metal_working_set();
        assert_eq!(
            status.memory.map(|m| m.total_bytes),
            set.map(|s| s.budget_bytes)
        );
    }
    #[cfg(not(metal_backend))]
    assert_eq!(status.memory, None);
}

/// A raw prompt that comes to no tokens (empty text, and a vocabulary that adds no BOS) is
/// the request's typed fault naming `prompt`, refused before the engine sees it.
#[test]
fn an_empty_raw_prompt_is_a_param_error_naming_prompt() {
    let be = ScriptBackend::new(false, &["x"]);
    let cancel = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let err = run_completion(&be, "", &params_with(None), &cancel, &mut |_| {}, None)
        .expect_err("an empty prompt must be refused");
    assert_eq!(
        err.downcast_ref::<infr_server::ParamError>(),
        Some(&infr_server::ParamError::empty_prompt())
    );
    assert!(be.prompts.lock().unwrap().is_empty(), "never generated");
    // Any text at all is generated from.
    run_completion(&be, "a", &params_with(None), &cancel, &mut |_| {}, None).expect("generates");
}

// --- logprobs alignment -------------------------------------------------------------------

/// A serve backend whose decode is scripted token by token, as the seam decode loop runs:
/// each token's entry is queued on the request before its text, and the text arrives as the
/// detokenizer releases it — nothing for a special token the stream skips, or for the first
/// half of a character split across two tokens.
struct TokenScript {
    be: ScriptBackend,
    /// `(id, the token's own bytes, the text the stream releases once it is decoded)`.
    tokens: Vec<(u32, &'static [u8], &'static str)>,
    hidden: Vec<u32>,
}

impl TokenScript {
    fn new(tokens: &[(u32, &'static [u8], &'static str)], hidden: &[u32]) -> Self {
        Self {
            be: ScriptBackend::new(false, &[]),
            tokens: tokens.to_vec(),
            hidden: hidden.to_vec(),
        }
    }
}

impl GenBackend for TokenScript {
    fn renderer(&self) -> &infr_llama::chat::OaiRenderer {
        self.be.renderer()
    }
    fn weights(&self) -> &infr_llama::WeightWatch {
        self.be.weights()
    }
    fn token_text(&self, id: u32) -> Option<(String, Vec<u8>)> {
        let (_, bytes, _) = self.tokens.iter().find(|t| t.0 == id)?;
        Some((String::from_utf8_lossy(bytes).into_owned(), bytes.to_vec()))
    }
    fn token_hidden(&self, id: u32) -> bool {
        self.hidden.contains(&id)
    }
    fn max_new_default(&self) -> usize {
        64
    }
    fn request_ctx(
        &self,
        sampling: infr_llama::sampling::RequestSampling,
    ) -> infr_llama::sampling::RequestCtx {
        infr_llama::sampling::RequestCtx::new(sampling)
    }
    fn can_constrain(&self) -> bool {
        false
    }
    fn max_prompt_tokens(&self) -> Option<usize> {
        Some(4095)
    }
    fn generate(
        &self,
        _prompt: &str,
        _max_new: usize,
        _constraint: Option<&mut infr_llama::grammar::Constraint>,
        req: &infr_llama::sampling::RequestCtx,
        on_piece: &mut dyn FnMut(&str),
    ) -> anyhow::Result<infr_llama::GenStats> {
        let mut n_gen = 0;
        for &(id, _, piece) in &self.tokens {
            n_gen += 1;
            req.push_logprob(infr_chat::TokenLogprob::unresolved(
                id,
                -(id as f32) / 100.0,
                Vec::new(),
            ));
            req.token_generated(piece.len());
            if !piece.is_empty() {
                on_piece(piece);
            }
            if req.aborted() {
                return Ok(infr_llama::GenStats {
                    n_gen,
                    ..Default::default()
                });
            }
        }
        Ok(infr_llama::GenStats {
            n_gen,
            natural_stop: true,
            ..Default::default()
        })
    }
}

fn logprob_params(stop: &[&str]) -> infr_server::GenParams {
    infr_server::GenParams {
        logprobs: true,
        stop: stop.iter().map(|s| s.to_string()).collect(),
        ..Default::default()
    }
}

/// One reply as a streaming client receives it: each text chunk with the entries the server
/// puts on it (those emitted since the previous chunk), and the entries left for the finish
/// chunk.
type Chunks = (
    Vec<(String, Vec<infr_chat::TokenLogprob>)>,
    Vec<infr_chat::TokenLogprob>,
);

/// `/v1/completions` on `be`: entries arrive through `on_logprob` ahead of the text they ride.
fn completion_chunks(be: &TokenScript, params: &infr_server::GenParams) -> Chunks {
    let pending = std::cell::RefCell::new(Vec::new());
    let mut chunks = Vec::new();
    run_completion(
        be,
        "a",
        params,
        &Arc::new(std::sync::atomic::AtomicBool::new(false)),
        &mut |text| chunks.push((text.to_owned(), pending.take())),
        Some(&mut |lp| pending.borrow_mut().push(lp)),
    )
    .expect("generate");
    (chunks, pending.take())
}

/// The chat route on `be`: entries arrive as `Delta::Logprob` ahead of the content they ride.
/// Only content chunks are kept; an entry riding anything else fails the test.
fn chat_chunks(be: &TokenScript, params: &infr_server::GenParams) -> Chunks {
    let mut pending = Vec::new();
    let mut chunks = Vec::new();
    run_chat(
        be,
        &user_hi(),
        None,
        None,
        params,
        &Arc::new(std::sync::atomic::AtomicBool::new(false)),
        &mut |d| match d {
            infr_chat::Delta::Logprob(lp) => pending.push(lp),
            infr_chat::Delta::Content(text) => chunks.push((text, std::mem::take(&mut pending))),
            other => assert!(pending.is_empty(), "{pending:?} rode {other:?}"),
        },
    )
    .expect("generate");
    (chunks, pending)
}

fn ids(chunks: &Chunks) -> Vec<u32> {
    chunks
        .0
        .iter()
        .flat_map(|c| &c.1)
        .chain(&chunks.1)
        .map(|lp| lp.token)
        .collect()
}

fn text(chunks: &Chunks) -> String {
    chunks.0.iter().map(|c| c.0.as_str()).collect()
}

/// Every chunk's entries spell exactly its text, byte for byte, and none is left over.
fn assert_aligned(route: &str, chunks: &Chunks) {
    for (text, lps) in &chunks.0 {
        let bytes: Vec<u8> = lps.iter().flat_map(|lp| lp.bytes.clone()).collect();
        assert_eq!(
            bytes,
            text.as_bytes(),
            "{route}: chunk {text:?} has {lps:?}"
        );
    }
    assert!(chunks.1.is_empty(), "{route}: left over {:?}", chunks.1);
}

/// A stop sequence spanning tokens: the reply ends before it, and so do the entries — the
/// stop's own tokens, and the one after it, report nothing. Both routes.
#[test]
fn logprobs_stop_with_the_text_at_a_stop_sequence() {
    let be = TokenScript::new(
        &[
            (1, b"The", "The"),
            (2, b" cat", " cat"),
            (3, b"EN", "EN"),
            (4, b"D", "D"),
            (5, b" x", " x"),
        ],
        &[],
    );
    let params = logprob_params(&["END"]);
    for (route, chunks) in [
        ("completions", completion_chunks(&be, &params)),
        ("chat", chat_chunks(&be, &params)),
    ] {
        assert_eq!(text(&chunks), "The cat", "{route}");
        assert_eq!(ids(&chunks), [1, 2], "{route}");
        assert_aligned(route, &chunks);
    }
}

/// A stop sequence that starts inside a token: the token's head is returned, so its entry is
/// too — the whole sampled token, as every entry is. Both routes.
#[test]
fn a_token_cut_by_a_stop_keeps_its_entry() {
    let be = TokenScript::new(
        &[
            (1, b"The", "The"),
            (2, b" ca", " ca"),
            (3, b"tEND", "tEND"),
            (4, b" x", " x"),
        ],
        &[],
    );
    let params = logprob_params(&["END"]);
    for (route, chunks) in [
        ("completions", completion_chunks(&be, &params)),
        ("chat", chat_chunks(&be, &params)),
    ] {
        assert_eq!(text(&chunks), "The cat", "{route}");
        assert_eq!(ids(&chunks), [1, 2, 3], "{route}");
        // The cut token's entry rides the chunk that ends with what it returned.
        let last = chunks.0.last().expect("a chunk");
        assert!(last.0.ends_with('t'), "{route}: {last:?}");
        assert_eq!(last.1.last().map(|lp| lp.text.as_str()), Some("tEND"));
        assert!(chunks.1.is_empty(), "{route}: left over {:?}", chunks.1);
    }
}

/// A special token the stream skips, in the middle of a reply, and a character split across
/// two tokens: the special token has no text in the reply and reports nothing, and every
/// entry after it still rides the chunk with its own text. Both routes.
#[test]
fn a_hidden_token_mid_reply_neither_stalls_nor_shifts_entries() {
    let be = TokenScript::new(
        &[
            (1, b"Hi", "Hi"),
            (2, b"<|im_start|>", ""),
            (3, b" there", " there"),
            (4, &[0xE4, 0xB8], ""),
            (5, &[0xAD], "\u{4E2D}"),
            (6, b"!", "!"),
        ],
        &[2],
    );
    let params = logprob_params(&[]);
    for (route, chunks) in [
        ("completions", completion_chunks(&be, &params)),
        ("chat", chat_chunks(&be, &params)),
    ] {
        assert_eq!(text(&chunks), "Hi there\u{4E2D}!", "{route}");
        assert_eq!(ids(&chunks), [1, 3, 4, 5, 6], "{route}");
        assert_aligned(route, &chunks);
    }
}

/// The renderer's hidden-token test reads the tokenizer's special flag: a control token is
/// left out of streamed text, a marker the stream keeps is not, and neither is plain text.
#[test]
fn control_tokens_are_hidden_and_markers_are_not() {
    let be = ScriptBackend::new(false, &[]);
    let r = &be.renderer;
    let id = |t: &str| {
        (0..1024)
            .find(|&i| r.decode_ids(&[i]).is_ok_and(|d| d == t))
            .unwrap_or_else(|| panic!("no token {t:?}"))
    };
    assert!(r.token_is_hidden(id("<|im_start|>")));
    assert!(!r.token_is_hidden(id("<think>")));
    assert!(!r.token_is_hidden(id("a")));
}

// --- /v1/completions on a real model ----------------------------------------------------

/// The served model these tests load when it is in the HF cache. Where
/// `INFR_TEST_REQUIRE_MODELS` requires it, a missing file fails the test instead of skipping it:
/// a skip passes, so a wrong cache path would otherwise report green without running anything.
pub(super) fn cached_qwen3_0_6b() -> Option<PathBuf> {
    cached_model("unsloth/Qwen3-0.6B-GGUF", "Qwen3-0.6B-Q4_K_M.gguf")
}

/// [`cached_qwen3_0_6b`] for Gemma 3 1B, whose chat template raises on messages whose roles do
/// not alternate.
fn cached_gemma3_1b() -> Option<PathBuf> {
    cached_model("unsloth/gemma-3-1b-it-GGUF", "gemma-3-1b-it-Q4_K_M.gguf")
}

fn cached_model(repo: &str, file: &str) -> Option<PathBuf> {
    let found = infr_hub::test_support::cached_file(repo, file);
    infr_testkit::required_model(found, &format!("{repo}/{file}"))
}

/// `gguf` served on the CPU backend, one slot, on a free local port: the port and the server's
/// task (abort it when done).
pub(super) async fn serve_on_cpu(
    gguf: &Path,
    cfg: &Arc<Config>,
) -> (u16, tokio::task::JoinHandle<anyhow::Result<()>>) {
    serve_model(gguf, cfg).await
}

/// [`serve_on_cpu`] on the backend `cfg` selects.
pub(super) async fn serve_model(
    gguf: &Path,
    cfg: &Arc<Config>,
) -> (u16, tokio::task::JoinHandle<anyhow::Result<()>>) {
    let served = build_chat_model(gguf, None, false, cfg).expect("load");
    let generator: Arc<dyn infr_server::ChatGenerator> =
        Arc::new(SeamGenerator::new(gguf, None, served, "cpu", cfg.clone()).expect("generator"));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("a free port");
    let port = listener.local_addr().expect("a local addr").port();
    let server = tokio::spawn(infr_server::serve_listener(
        generator,
        "qwen3".into(),
        listener,
        1,
        cfg.clone(),
    ));
    (port, server)
}

/// One HTTP/1.1 request to `port`, read to the end; the status and the body.
pub(super) async fn http_post(port: u16, path: &str, body: &str) -> (u16, String) {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    let mut conn = tokio::net::TcpStream::connect(("127.0.0.1", port))
        .await
        .expect("connect");
    let req = format!(
        "POST {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Type: application/json\r\n\
         Content-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    conn.write_all(req.as_bytes()).await.expect("write");
    let mut raw = String::new();
    conn.read_to_string(&mut raw).await.expect("read");
    let (head, body) = raw.split_once("\r\n\r\n").expect("an HTTP response");
    let status = head
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .expect("a status line");
    (status, body.to_string())
}

/// A chat template's `raise_exception` is the request's fault, not the server's: Gemma 3's
/// template raises on roles that do not alternate, and the server answers `400`
/// `invalid_request_error` naming `messages` with the template's own message, streamed or not.
#[tokio::test(flavor = "multi_thread")]
async fn a_template_raise_answers_400_on_a_real_model() {
    let Some(gguf) = cached_gemma3_1b() else {
        return;
    };
    let cfg = Arc::new(resolve_cfg(
        &[("INFR_DEV", "cpu"), ("INFR_CTX", "512")],
        PartialConfig::default(),
        &[],
    ));
    let (port, server) = serve_on_cpu(&gguf, &cfg).await;
    for stream in [false, true] {
        let body = serde_json::json!({
            "model": "gemma3",
            "messages": [
                {"role": "user", "content": "hi"},
                {"role": "user", "content": "hello again"},
            ],
            "max_tokens": 4,
            "stream": stream,
        })
        .to_string();
        let (status, out) = http_post(port, "/v1/chat/completions", &body).await;
        assert_eq!(status, 400, "stream={stream}: {out}");
        let v: serde_json::Value = serde_json::from_str(&out).expect("a JSON body");
        assert_eq!(v["error"]["type"], "invalid_request_error", "{out}");
        assert_eq!(v["error"]["param"], "messages", "{out}");
        assert!(
            v["error"]["message"]
                .as_str()
                .is_some_and(|m| m.contains("roles must alternate")),
            "{out}"
        );
    }
    server.abort();
}

/// A real model, served, then left alone: the process returns after `idle_exit_secs` and not
/// before. The headless test covers the timer; this one covers a generator that actually ran.
#[tokio::test(flavor = "multi_thread")]
async fn a_real_model_exits_after_it_goes_idle() {
    let Some(gguf) = cached_qwen3_0_6b() else {
        return;
    };
    let cfg = Arc::new(resolve_cfg(
        &[
            ("INFR_DEV", "cpu"),
            ("INFR_CTX", "512"),
            ("INFR_SERVE_IDLE_EXIT_SECS", "3"),
        ],
        PartialConfig::default(),
        &[],
    ));
    let (port, server) = serve_on_cpu(&gguf, &cfg).await;
    let asked = std::time::Instant::now();
    let (status, _) = http_post(
        port,
        "/v1/completions",
        r#"{"prompt":"Hi","max_tokens":1,"temperature":0}"#,
    )
    .await;
    assert_eq!(status, 200);
    let joined = tokio::time::timeout(std::time::Duration::from_secs(15), server)
        .await
        .expect("the server did not exit")
        .expect("join");
    assert!(joined.is_ok(), "{joined:?}");
    assert!(
        asked.elapsed() >= std::time::Duration::from_secs(3),
        "exited before the idle interval"
    );
}

/// `/v1/completions` served by the real serve adapter on the CPU reference backend continues a
/// prompt exactly as the engine does when given the same prompt directly (greedy, so the two
/// must agree token for token), counts the whole prompt and the reply in `usage`, and reports
/// a reply cut by `max_tokens` as `length`.
#[tokio::test(flavor = "multi_thread")]
async fn completions_route_matches_the_engine_on_a_real_model() {
    let Some(gguf) = cached_qwen3_0_6b() else {
        return;
    };
    const MAX_TOKENS: usize = 8;
    let prompt = "The capital of France is";
    let cfg = Arc::new(resolve_cfg(
        &[("INFR_DEV", "cpu"), ("INFR_CTX", "512")],
        PartialConfig::default(),
        &[],
    ));
    let renderer = infr_llama::chat::OaiRenderer::open_with_tokenizer(&gguf, None, cfg.clone())
        .expect("renderer");
    let seen = renderer.with_bos(prompt);

    // The engine directly, on its own instance so no KV state is shared with the server's.
    let mut direct = build_chat_model(&gguf, None, false, &cfg).expect("load");
    let req = infr_llama::sampling::RequestCtx::new(infr_llama::sampling::RequestSampling {
        temp: Some(0.0),
        ..Default::default()
    });
    let mut expected = String::new();
    let stats = direct
        .generate(&seen, MAX_TOKENS, Some(&req), &mut |p| expected.push_str(p))
        .expect("direct generation");
    drop(direct);
    assert!(
        stats.n_gen == MAX_TOKENS && !stats.natural_stop,
        "the prompt must run to the budget for the `length` check: {stats:?}"
    );

    let (port, server) = serve_on_cpu(&gguf, &cfg).await;

    let body = serde_json::json!({
        "prompt": prompt,
        "max_tokens": MAX_TOKENS,
        "temperature": 0,
    })
    .to_string();
    let (status, out) = http_post(port, "/v1/completions", &body).await;
    server.abort();
    assert_eq!(status, 200, "{out}");
    let v: serde_json::Value = serde_json::from_str(&out).expect("a JSON body");
    assert_eq!(v["object"], "text_completion");
    assert_eq!(v["choices"][0]["text"], expected.as_str());
    assert_eq!(v["choices"][0]["finish_reason"], "length");
    let prompt_tokens = renderer.count_tokens(&seen).expect("count");
    assert_eq!(prompt_tokens, stats.n_prompt + stats.n_cached);
    assert_eq!(v["usage"]["prompt_tokens"], prompt_tokens);
    assert_eq!(v["usage"]["completion_tokens"], MAX_TOKENS);
    assert_eq!(v["usage"]["total_tokens"], prompt_tokens + MAX_TOKENS);
}

/// A reply cut off inside a multi-byte character returns its bytes as U+FFFD when it is not
/// streamed, as llama.cpp's server does, and a streamed one drops them: Qwen3-0.6B on CPU, one
/// greedy token forced by `logit_bias` to id 160, `ä` in the byte-level alphabet, the single
/// byte `E4` that never completes.
#[tokio::test(flavor = "multi_thread")]
async fn a_reply_ending_mid_character_is_flushed_only_when_not_streamed_on_a_real_model() {
    let Some(gguf) = cached_qwen3_0_6b() else {
        return;
    };
    let cfg = Arc::new(resolve_cfg(
        &[("INFR_DEV", "cpu"), ("INFR_CTX", "512")],
        PartialConfig::default(),
        &[],
    ));
    let (port, server) = serve_on_cpu(&gguf, &cfg).await;
    let mut texts = Vec::new();
    for stream in [false, true] {
        let body = serde_json::json!({
            "prompt": "The capital of France is",
            "max_tokens": 1,
            "temperature": 0,
            "logit_bias": {"160": 100},
            "stream": stream,
        })
        .to_string();
        let (status, out) = http_post(port, "/v1/completions", &body).await;
        assert_eq!(status, 200, "stream={stream}: {out}");
        let text = if stream {
            // Every chunk's text, in order; a frame without one adds nothing.
            out.lines()
                .filter_map(|l| l.strip_prefix("data: "))
                .filter_map(|d| serde_json::from_str::<serde_json::Value>(d).ok())
                .filter_map(|v| v["choices"][0]["text"].as_str().map(str::to_owned))
                .collect::<String>()
        } else {
            let v: serde_json::Value = serde_json::from_str(&out).expect("a JSON body");
            assert_eq!(v["usage"]["completion_tokens"], 1, "{out}");
            v["choices"][0]["text"].as_str().expect("text").to_owned()
        };
        texts.push(text);
    }
    server.abort();
    assert_eq!(texts, ["\u{FFFD}", ""]);
}

/// A JSON answer with a `name` field is an answer on a real model, with tools offered: Qwen3-0.6B
/// (CPU, greedy, thinking off through config, since the server has no per-request toggle) asked
/// to reply with exactly `{"name": "Alice", "age": 30}` while `get_weather` is the only tool.
/// The reply comes back as content, never as a call to a tool named `Alice`.
#[tokio::test(flavor = "multi_thread")]
async fn a_json_answer_with_a_name_field_is_content_on_a_real_model() {
    let Some(gguf) = cached_qwen3_0_6b() else {
        return;
    };
    let cfg = Arc::new(resolve_cfg(
        &[
            ("INFR_DEV", "cpu"),
            ("INFR_CTX", "512"),
            ("INFR_THINK", "0"),
        ],
        PartialConfig::default(),
        &[],
    ));
    let (port, server) = serve_on_cpu(&gguf, &cfg).await;
    let body = serde_json::json!({
        "model": "qwen3",
        "messages": [{
            "role": "user",
            "content": "Reply with exactly this JSON and nothing else: {\"name\": \"Alice\", \"age\": 30}",
        }],
        "tools": weather_tools(),
        "temperature": 0,
        "max_tokens": 40,
    })
    .to_string();
    let (status, out) = http_post(port, "/v1/chat/completions", &body).await;
    server.abort();
    assert_eq!(status, 200, "{out}");
    let v: serde_json::Value = serde_json::from_str(&out).expect("a JSON body");
    let choice = &v["choices"][0];
    assert!(choice["message"]["tool_calls"].is_null(), "{out}");
    assert_eq!(choice["finish_reason"], "stop", "{out}");
    let content = choice["message"]["content"].as_str().expect("content");
    let answer: serde_json::Value = serde_json::from_str(content.trim())
        .unwrap_or_else(|e| panic!("the reply is not the JSON asked for ({e}): {content:?}"));
    assert_eq!(answer["name"], "Alice", "{content:?}");
}

/// A forced tool call cut by `max_tokens` is a `200` with `finish_reason: "length"` and no
/// `tool_calls` on a real model, streamed or not, not a `500`: Qwen3-0.6B on CPU,
/// `tool_choice: "required"`, four tokens, greedy.
#[tokio::test(flavor = "multi_thread")]
async fn a_forced_tool_call_cut_by_max_tokens_is_length_on_a_real_model() {
    let Some(gguf) = cached_qwen3_0_6b() else {
        return;
    };
    let cfg = Arc::new(resolve_cfg(
        &[("INFR_DEV", "cpu"), ("INFR_CTX", "512")],
        PartialConfig::default(),
        &[],
    ));
    let (port, server) = serve_on_cpu(&gguf, &cfg).await;
    for stream in [false, true] {
        let body = serde_json::json!({
            "model": "qwen3",
            "messages": [{"role": "user", "content": "What is the weather in Oslo?"}],
            "tools": weather_tools(),
            "tool_choice": "required",
            "temperature": 0,
            "max_tokens": 4,
            "stream": stream,
        })
        .to_string();
        let (status, out) = http_post(port, "/v1/chat/completions", &body).await;
        assert_eq!(status, 200, "stream={stream}: {out}");
        if stream {
            assert!(!out.contains("tool_calls"), "{out}");
            assert!(out.contains(r#""finish_reason":"length""#), "{out}");
            assert!(!out.contains("server_error"), "{out}");
        } else {
            let v: serde_json::Value = serde_json::from_str(&out).expect("a JSON body");
            let choice = &v["choices"][0];
            assert_eq!(choice["finish_reason"], "length", "{out}");
            assert!(choice["message"]["tool_calls"].is_null(), "{out}");
        }
    }
    server.abort();
}

/// `logprobs` on `/v1/completions`, served by the real serve adapter on the CPU backend, are the
/// model's: the first reply token's entry equals the log-softmax of the engine's own logits row
/// for that step (within [`LOGPROB_BOUND`]), the alternatives are that row's most likely
/// tokens, and none of it moves with `temperature` — the numbers are taken before it. The
/// entries' bytes spell the returned text, and `logprobs: 0` returns entries with no
/// alternatives.
#[tokio::test(flavor = "multi_thread")]
async fn completions_logprobs_are_the_models_on_a_real_model() {
    /// How far a reported log probability may sit from the reference's: the report is a
    /// binary32 value with a binary64 normalizer, the reference a binary64 log-softmax of
    /// the same row.
    const LOGPROB_BOUND: f64 = 1e-5;
    const MAX_TOKENS: usize = 6;
    const TOP: usize = 5;
    let Some(gguf) = cached_qwen3_0_6b() else {
        return;
    };
    let prompt = "The capital of France is";
    let cfg = Arc::new(resolve_cfg(
        &[("INFR_DEV", "cpu"), ("INFR_CTX", "512")],
        PartialConfig::default(),
        &[],
    ));
    let renderer = infr_llama::chat::OaiRenderer::open_with_tokenizer(&gguf, None, cfg.clone())
        .expect("renderer");

    // The reference: the engine's logits row for the first reply token, on its own instance.
    let direct = build_chat_model(&gguf, None, false, &cfg).expect("load");
    let ids = direct
        .render_model()
        .encode(&renderer.with_bos(prompt))
        .expect("encode");
    let row = direct
        .render_model()
        .prefill_logits_cpu(&ids)
        .expect("logits");
    drop(direct);
    let max = row
        .iter()
        .fold(f64::NEG_INFINITY, |m, &l| m.max(f64::from(l)));
    let lse = max
        + row
            .iter()
            .map(|&l| (f64::from(l) - max).exp())
            .sum::<f64>()
            .ln();
    let reference = |id: u64| f64::from(row[id as usize]) - lse;
    let greedy = (0..row.len())
        .max_by(|&a, &b| row[a].total_cmp(&row[b]))
        .expect("a row") as u64;

    let (port, server) = serve_on_cpu(&gguf, &cfg).await;

    let complete = |body: serde_json::Value| async move {
        let (status, out) = http_post(port, "/v1/completions", &body.to_string()).await;
        assert_eq!(status, 200, "{body}: {out}");
        let v: serde_json::Value = serde_json::from_str(&out).expect("a JSON body");
        let text = v["choices"][0]["text"].as_str().expect("text").to_owned();
        let entries = v["choices"][0]["logprobs"]["content"]
            .as_array()
            .expect("logprobs.content")
            .clone();
        let finish = v["choices"][0]["finish_reason"]
            .as_str()
            .expect("finish_reason")
            .to_owned();
        (text, entries, finish)
    };
    let num = |e: &serde_json::Value| e["logprob"].as_f64().expect("a numeric logprob");
    // The entries cover the returned text byte for byte, one per generated token: all of
    // the budget unless the model ended the reply. Bytes rather than each token's text, since
    // a sampled character may be split across two tokens.
    let covers = |at: &str, text: &str, entries: &[serde_json::Value], finish: &str| {
        match finish {
            "length" => assert_eq!(entries.len(), MAX_TOKENS, "{at}"),
            "stop" => assert!((1..=MAX_TOKENS).contains(&entries.len()), "{at}"),
            other => panic!("{at}: finish_reason {other}"),
        }
        let bytes: Vec<u8> = entries
            .iter()
            .flat_map(|e| e["bytes"].as_array().expect("bytes").clone())
            .map(|b| b.as_u64().expect("a byte") as u8)
            .collect();
        assert_eq!(bytes, text.as_bytes(), "{at}");
    };

    let mut first: Option<serde_json::Value> = None;
    for temperature in [0.0, 0.1, 1.5] {
        let (text, entries, finish) = complete(serde_json::json!({
            "prompt": prompt,
            "max_tokens": MAX_TOKENS,
            "temperature": temperature,
            "seed": 7,
            "logprobs": true,
            "top_logprobs": TOP,
        }))
        .await;
        let at = format!("temperature {temperature}");
        covers(&at, &text, &entries, &finish);
        for e in &entries {
            let top = e["top_logprobs"].as_array().expect("top_logprobs");
            assert_eq!(top.len(), TOP, "{at}");
            for lp in std::iter::once(num(e)).chain(top.iter().map(num)) {
                assert!(lp.is_finite() && lp <= 0.0, "{at}: {e}");
            }
            assert!(
                top.windows(2).all(|w| num(&w[0]) >= num(&w[1])),
                "{at}: not descending: {e}"
            );
            if num(e) > num(&top[TOP - 1]) {
                assert!(
                    top.iter().any(|a| a["id"] == e["id"]),
                    "{at}: the chosen token is in the top {TOP} but not listed: {e}"
                );
            }
        }

        // The first reply token: its alternatives, and its own value when it is the same
        // token, are the reference row's and do not move with temperature.
        let e = &entries[0];
        let id = e["id"].as_u64().expect("an id");
        assert!(
            (num(e) - reference(id)).abs() <= LOGPROB_BOUND,
            "{at}: token {id} reported {} against {}",
            num(e),
            reference(id)
        );
        for a in e["top_logprobs"].as_array().expect("top") {
            let aid = a["id"].as_u64().expect("an id");
            assert!(
                (num(a) - reference(aid)).abs() <= LOGPROB_BOUND,
                "{at}: alternative {aid} reported {} against {}",
                num(a),
                reference(aid)
            );
        }
        assert_eq!(e["top_logprobs"][0]["id"], greedy, "{at}");
        match &first {
            None => {
                assert_eq!(id, greedy, "temperature 0 is greedy");
                first = Some(e.clone());
            }
            Some(f) => {
                assert_eq!(e["top_logprobs"], f["top_logprobs"], "{at}");
                if e["id"] == f["id"] {
                    assert_eq!(e["logprob"], f["logprob"], "{at}");
                }
            }
        }
    }

    // The legacy count `0`: the chosen tokens' entries, with no alternatives.
    let (text, entries, finish) = complete(serde_json::json!({
        "prompt": prompt,
        "max_tokens": MAX_TOKENS,
        "temperature": 0,
        "logprobs": 0,
    }))
    .await;
    server.abort();
    covers("logprobs 0", &text, &entries, &finish);
    let first = first.expect("the greedy run");
    assert_eq!(entries[0]["logprob"], first["logprob"]);
    for e in &entries {
        assert_eq!(e["top_logprobs"], serde_json::json!([]), "{e}");
    }
}

/// `model_id_of` keeps `file_stem()` for GGUF files, decodes `org/repo` for Hub refs and
/// cached HF snapshots, preserves dots in local HF model directories (`.6B`), and
/// canonicalises `.`/`..` paths.
#[test]
fn model_id_of_handles_gguf_hf_snapshots_and_local_dirs() {
    let root = ScratchDir::new("model-id");

    // 1. GGUF file -> file_stem().
    let gguf = root.0.join("Qwen3-0.6B-Q4_K_M.gguf");
    std::fs::write(&gguf, b"").expect("write dummy gguf");
    assert_eq!(
        model_id_of(gguf.to_str().unwrap(), &gguf),
        "Qwen3-0.6B-Q4_K_M"
    );
    assert_eq!(
        model_id_of("Qwen/Qwen3-0.6B:Q4_K_M", &gguf),
        "Qwen3-0.6B-Q4_K_M"
    );

    // 2. Cached HF snapshot dir: via repo ref (with or without hf:/quant/@VulkanN) and via
    //    direct snapshot path.
    let snap = root
        .0
        .join("models--Qwen--Qwen3-0.6B")
        .join("snapshots")
        .join("0123456789abcdef0123456789abcdef01234567");
    std::fs::create_dir_all(&snap).expect("create snapshot dir");
    assert_eq!(model_id_of("Qwen/Qwen3-0.6B", &snap), "Qwen/Qwen3-0.6B");
    assert_eq!(
        model_id_of("hf:Qwen/Qwen3-0.6B:3.0bpw", &snap),
        "Qwen/Qwen3-0.6B"
    );
    let (multi_ref, multi_dev) =
        parse_model_spec("Qwen/Qwen3-0.6B@Vulkan0").expect("parse multi spec");
    assert_eq!(multi_dev, Some(0));
    assert_eq!(model_id_of(multi_ref, &snap), "Qwen/Qwen3-0.6B");
    assert_eq!(
        model_id_of(snap.to_str().unwrap(), &snap),
        "Qwen/Qwen3-0.6B"
    );

    // 2b. Snapshot repo name containing `--` splits only on the first `--` (org/foo--bar).
    let snap_dashes = root
        .0
        .join("models--org--foo--bar")
        .join("snapshots")
        .join("fedcba9876543210fedcba9876543210fedcba98");
    std::fs::create_dir_all(&snap_dashes).expect("create dashed snapshot dir");
    assert_eq!(
        model_id_of(snap_dashes.to_str().unwrap(), &snap_dashes),
        "org/foo--bar"
    );

    // 2c. Snapshot reached through `sub/..` (where lexical `hf_snapshot_repo_id` misses and
    //     canonicalisation recovers the snapshot path).
    let snap_sub = snap.join("sub");
    std::fs::create_dir_all(&snap_sub).expect("create snapshot child dir");
    let snap_dot_dot = snap_sub.join("..");
    assert_eq!(
        model_id_of(snap_dot_dot.to_str().unwrap(), &snap_dot_dot),
        "Qwen/Qwen3-0.6B"
    );

    // 3. Local model directory with a dot in its name -> file_name(), never file_stem().
    let local = root.0.join("Qwen3-0.6B");
    std::fs::create_dir_all(&local).expect("create local model dir");
    assert_eq!(model_id_of(local.to_str().unwrap(), &local), "Qwen3-0.6B");

    // 4. Relative `.` and `..` directory paths resolve to their canonical directory name.
    let child = local.join("sub");
    std::fs::create_dir_all(&child).expect("create child dir");
    let dot_dot = child.join("..");
    assert_eq!(
        model_id_of(dot_dot.to_str().unwrap(), &dot_dot),
        "Qwen3-0.6B"
    );

    let expected_cwd_name = std::fs::canonicalize(".")
        .expect("canonicalize cwd")
        .file_name()
        .and_then(|s| s.to_str())
        .expect("cwd file name")
        .to_string();
    assert_eq!(
        model_id_of(".", std::path::Path::new(".")),
        expected_cwd_name
    );
}

/// `infr serve` and `infr multi` refuse an unprotected non-loopback address before they look for
/// a model: the one named here does not exist.
#[test]
fn an_unprotected_address_is_refused_before_the_model_is_resolved() {
    let cfg = Arc::new(Config::default());
    let specified = PartialConfig::default();
    let model = "/no-such-directory/no-such-model.gguf";
    let served = cmd_serve(&[model.to_owned()], "0.0.0.0:8080", None, &cfg, &specified);
    let hosted = cmd_multi(&[model.to_owned()], "[::]:8080", 1, &cfg, &specified);
    for started in [served, hosted] {
        let e = started.unwrap_err().to_string();
        assert!(e.contains("serve.allowed_hosts"), "{e}");
    }
}

/// The `400` says what the backend cannot do, and none of what was added to the error on the way.
#[test]
fn an_unsupported_constraint_is_answered_without_the_errors_context() {
    let e = anyhow::Error::new(infr_llama::grammar::ConstraintUnsupported)
        .context("context for the log");
    let answered = unsupported_constraint(&e, "response_format").expect("a refusal");
    let text = answered.to_string();
    assert!(text.contains("grammar-constrained generation"), "{text}");
    assert!(!text.contains("context for the log"), "{text}");
}

#[path = "harmony_tests.rs"]
mod harmony;

#[path = "mistral_tests.rs"]
mod mistral;

#[path = "cohere_tests.rs"]
mod cohere;

#[path = "shutdown_tests.rs"]
mod shutdown;

/// One chat turn of `be`, and its deltas' reasoning text.
fn turn(
    be: &ScriptBackend,
    tools: Option<&serde_json::Value>,
    tool_choice: Option<&infr_chat::ToolChoice>,
    params: &infr_server::GenParams,
) -> (infr_server::ChatOutcome, String) {
    let mut reasoning = String::new();
    let outcome = run_chat(
        be,
        &user_hi(),
        tools,
        tool_choice,
        params,
        &Arc::new(std::sync::atomic::AtomicBool::new(false)),
        &mut |d| {
            if let infr_chat::Delta::Reasoning(t) = d {
                reasoning.push_str(&t);
            }
        },
    )
    .expect("generate");
    (outcome, reasoning)
}

/// The outcome names the request's stop sequence that fired, by its place in the request, when
/// it arrives split over several tokens.
#[test]
fn the_outcome_names_the_stop_sequence_that_fired() {
    use infr_server::Finish;
    let params = infr_server::GenParams {
        stop: ["xx", "\u{FDD0}", "ENDING", "END"]
            .map(str::to_owned)
            .to_vec(),
        ..Default::default()
    };
    let be = ScriptBackend::new(false, &["a E", "N", "D more"]);
    assert_eq!(
        turn(&be, None, None, &params).0.finish,
        Finish::StopSequence(3)
    );
    let cancel = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let out = run_completion(&be, "a", &params, &cancel, &mut |_| {}, None).expect("generate");
    assert_eq!(out.finish, Finish::StopSequence(3));
    // And through the constrained route.
    let be = ScriptBackend::new(true, &["a E", "N", "D more"]);
    let params = infr_server::GenParams {
        response_format: Some(infr_server::ResponseFormat::JsonObject),
        ..params
    };
    assert_eq!(
        turn(&be, None, None, &params).0.finish,
        Finish::StopSequence(3)
    );
}

/// Every way of generating reports a full context as such.
#[test]
fn every_plan_reports_a_full_context() {
    use infr_server::Finish;
    let tools = weather_tools();
    let required = infr_chat::ToolChoice::Required;
    let json = params_with(Some(infr_server::ResponseFormat::JsonObject));
    let plain = params_with(None);
    let be = || ScriptBackend::new(true, &["{\"a"]).full();
    for (name, outcome) in [
        ("free", turn(&be(), None, None, &plain).0),
        ("json", turn(&be(), None, None, &json).0),
        (
            "forced",
            turn(&be(), Some(&tools), Some(&required), &plain).0,
        ),
    ] {
        assert_eq!(outcome.finish, Finish::ContextFull, "{name}");
    }
}

/// The reasoning's tokens are counted from the reply, a reasoning block the prompt opened and
/// one the limit cut included.
#[test]
fn the_outcome_counts_the_reasoning_tokens() {
    const OPENS: &str = "<think>";
    let prefilled = format!("{{% for m in messages %}}{{{{ m.content }}}}{{% endfor %}}{OPENS}");
    let cases: [(&str, Option<&str>, &[&'static str], u32); 4] = [
        ("whole", None, &["<think>", "a", " b", "</think>", "c"], 2),
        ("cut off", None, &["<think>", "a", " b"], 2),
        (
            "opened",
            Some(&prefilled),
            &["a", " b", " c", "</think>", "d"],
            3,
        ),
        ("none", None, &["a", "b"], 0),
    ];
    for (name, template, reply, want) in cases {
        let be = match template {
            Some(t) => ScriptBackend::with_template(t, false, reply),
            None => ScriptBackend::new(false, reply),
        };
        let (outcome, reasoning) = turn(&be, None, None, &params_with(None));
        assert_eq!(outcome.reasoning_tokens, want, "{name}: {reasoning:?}");
        // A stop sequence after the reasoning changes none of it.
        let stop = infr_server::GenParams {
            stop: vec!["zzz".into()],
            ..Default::default()
        };
        assert_eq!(
            turn(&be, None, None, &stop).0.reasoning_tokens,
            want,
            "{name}"
        );
    }
}

/// Every plan's outcome says when the first token was generated, and a reply of no tokens none.
#[test]
fn every_plan_signals_its_first_token() {
    let tools = weather_tools();
    let required = infr_chat::ToolChoice::Required;
    let plain = params_with(None);
    let json = params_with(Some(infr_server::ResponseFormat::JsonObject));
    let call: &[&'static str] = &[r#"{"name": "get_weather"}"#];
    let be = || ScriptBackend::new(true, call);
    for (name, outcome) in [
        ("free", turn(&be(), None, None, &plain).0),
        ("json", turn(&be(), None, None, &json).0),
        (
            "forced",
            turn(&be(), Some(&tools), Some(&required), &plain).0,
        ),
    ] {
        assert!(outcome.first_token.is_some(), "{name}");
    }
    let none = ScriptBackend::new(false, &[]);
    assert_eq!(turn(&none, None, None, &plain).0.first_token, None);
}

/// A token that completed no text after the last piece counts too, and several tokens in one
/// piece are each held against their own bytes.
#[test]
fn every_token_of_the_reasoning_is_counted_however_it_arrives() {
    let params = params_with(None);
    // The last token is told and hands over no piece.
    let be = TokenScript::new(
        &[(1, b"<think>", "<think>"), (2, b"a", "a"), (3, b"", "")],
        &[],
    );
    let cancel = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let mut drop_delta = |_| {};
    let outcome = run_chat(
        &be,
        &user_hi(),
        None,
        None,
        &params,
        &cancel,
        &mut drop_delta,
    )
    .expect("generate");
    assert_eq!(outcome.reasoning_tokens, 2, "no piece");

    let mut be = ScriptBackend::new(false, &["<think>", "a", "b", "</think>", "c"]);
    be.one_piece = true;
    let outcome = turn(&be, None, None, &params).0;
    assert_eq!(outcome.reasoning_tokens, 2, "one piece");
    let first = outcome.first_token;
    assert!(
        matches!(first, Some(infr_server::FirstToken::InBlock(_))),
        "{first:?}"
    );

    let be = ScriptBackend::new(false, &["<think>", "a", "ST", "OP"]);
    let stopped = infr_server::GenParams {
        stop: vec!["STOP".into()],
        ..Default::default()
    };
    let outcome = turn(&be, None, None, &stopped).0;
    assert_eq!(outcome.finish, infr_server::Finish::StopSequence(0));
    assert_eq!(outcome.reasoning_tokens, 3, "a stop inside the reasoning");

    // A block is told whole before the stop is looked for in it.
    let mut be = ScriptBackend::new(false, &["<think>", "a", "ST", "OP", "c", "d"]);
    be.one_piece = true;
    let outcome = turn(&be, None, None, &stopped).0;
    assert_eq!(outcome.reasoning_tokens, 3, "a stop inside a block");
}

/// `parallel_tool_calls: false` sends at most one call, whatever the model wrote.
#[test]
fn a_request_without_parallel_calls_gets_one_call() {
    let be = ScriptBackend::new(
        false,
        &[
            "<tool_call>{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Oslo\"}}</tool_call>",
            "<tool_call>{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Rome\"}}</tool_call>",
        ],
    );
    let request: infr_server::ChatRequest = serde_json::from_value(serde_json::json!({
        "messages": [{"role": "user", "content": "hi"}],
        "tools": weather_tools(),
        "parallel_tool_calls": false,
    }))
    .expect("request");
    let params = infr_server::GenParams::from_request(&request).expect("params");
    let mut calls = Vec::new();
    run_chat(
        &be,
        &user_hi(),
        Some(&weather_tools()),
        None,
        &params,
        &Default::default(),
        &mut |delta| {
            if let infr_chat::Delta::ToolCall { arguments, .. } = delta {
                calls.push(arguments);
            }
        },
    )
    .expect("reply");
    assert_eq!(calls, [r#"{"city":"Oslo"}"#]);
}

/// A JSON reply that took the grammar's call branch stops at the first call when
/// `parallel_tool_calls: false`, without generating a second call, and accepts several when it is
/// true — streamed or not.
#[test]
fn a_json_reply_without_parallel_calls_gets_one_call() {
    let be = ScriptBackend::new(
        true,
        &[
            "<tool_call>{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Oslo\"}}</tool_call>",
            "\n<tool_call>{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Rome\"}}</tool_call>",
        ],
    )
    .constrained();
    for (single, want_calls, want_tokens) in [(true, 1, 1), (false, 2, 2)] {
        for stream in [false, true] {
            let params = infr_server::GenParams {
                response_format: Some(infr_server::ResponseFormat::JsonObject),
                single_tool_call: single,
                stream,
                ..Default::default()
            };
            let (mut content, mut calls) = (String::new(), 0);
            let out = run_chat(
                &be,
                &user_hi(),
                Some(&weather_tools()),
                None,
                &params,
                &Default::default(),
                &mut |delta| match delta {
                    infr_chat::Delta::Content(t) => content.push_str(&t),
                    infr_chat::Delta::ToolCall { .. } => calls += 1,
                    _ => {}
                },
            )
            .expect("reply");
            assert_eq!(
                (calls, content.as_str()),
                (want_calls, ""),
                "single {single}, stream {stream}"
            );
            assert_eq!(out.finish, infr_server::Finish::ToolCalls);
            assert_eq!(
                out.completion_tokens, want_tokens,
                "single {single}, stream {stream}"
            );
        }
    }
}

/// With `parallel_tool_calls: false` the generation ends with the first call, streamed or not.
#[test]
fn a_reply_without_parallel_calls_stops_generating_at_its_first_call() {
    let be = TokenScript::new(
        &[
            (
                1,
                b"",
                "<tool_call>{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Oslo\"}}",
            ),
            (2, b"", "</tool_call>"),
            (3, b"", " and"),
            (
                4,
                b"",
                "<tool_call>{\"name\":\"get_weather\",\"arguments\":{}}</tool_call>",
            ),
        ],
        &[],
    );
    for (single, stream, tokens, calls) in [
        (true, false, 2, 1),
        (true, true, 2, 1),
        (false, false, 4, 2),
        (false, true, 4, 2),
    ] {
        let params = infr_server::GenParams {
            single_tool_call: single,
            stream,
            ..Default::default()
        };
        let mut sent = 0;
        let outcome = run_chat(
            &be,
            &user_hi(),
            Some(&weather_tools()),
            None,
            &params,
            &Default::default(),
            &mut |delta| {
                if let infr_chat::Delta::ToolCall { .. } = delta {
                    sent += 1;
                }
            },
        )
        .expect("reply");
        assert_eq!(
            (outcome.completion_tokens, sent),
            (tokens, calls),
            "single {single}, stream {stream}"
        );
        // Neither a stop sequence nor a length limit.
        assert_eq!(outcome.finish, infr_server::Finish::Stop);
    }
}

/// A prepared completion through [`SeamGenerator`] tokenizes its prompt once during
/// preparation and passes those token ids straight to [`infr_llama::chat::ChatModel::generate_ids`],
/// never calling `generate(&str)`.
#[test]
fn a_served_completion_tokenizes_its_prompt_once_and_passes_ids_to_the_model() {
    use infr_server::ChatGenerator;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[derive(Default)]
    struct IdsOnlyChat {
        text_calls: Arc<AtomicUsize>,
        seen_ids: Arc<std::sync::Mutex<Vec<Vec<u32>>>>,
    }

    impl infr_llama::chat::ChatModel for IdsOnlyChat {
        fn render(&self, _: &[(&str, &str)]) -> anyhow::Result<String> {
            Ok(String::new())
        }

        fn generate(
            &mut self,
            _: &str,
            _: usize,
            _: Option<&infr_llama::sampling::RequestCtx>,
            _: &mut dyn FnMut(&str),
        ) -> anyhow::Result<infr_llama::GenStats> {
            self.text_calls.fetch_add(1, Ordering::Relaxed);
            anyhow::bail!("text generate must not be called for a prepared completion")
        }

        fn generate_ids(
            &mut self,
            prompt_tokens: &[u32],
            _: usize,
            req: Option<&infr_llama::sampling::RequestCtx>,
            on_piece: &mut dyn FnMut(&str),
        ) -> Option<anyhow::Result<infr_llama::GenStats>> {
            self.seen_ids.lock().unwrap().push(prompt_tokens.to_vec());
            if let Some(r) = req {
                r.token_generated(2);
            }
            on_piece("ok");
            Some(Ok(infr_llama::GenStats {
                n_prompt: prompt_tokens.len(),
                n_gen: 1,
                natural_stop: true,
                ..Default::default()
            }))
        }

        fn max_prompt_tokens(&self) -> Option<usize> {
            Some(1024)
        }
    }

    let gguf = chat_only_gguf();
    let cfg = Arc::new(Config::default());
    let renderer = infr_llama::chat::OaiRenderer::open(gguf.path(), cfg.clone()).expect("renderer");
    let expected_ids = renderer
        .encode_ids(&renderer.with_bos("hi"))
        .expect("encode");

    let text_calls = Arc::new(AtomicUsize::new(0));
    let seen_ids = Arc::new(std::sync::Mutex::new(Vec::new()));
    let generator = SeamGenerator::from_parts(
        Box::new(IdsOnlyChat {
            text_calls: text_calls.clone(),
            seen_ids: seen_ids.clone(),
        }),
        renderer,
        infr_llama::WeightWatch::open_model(gguf.path()).expect("watch"),
        "cpu",
        1024,
    );

    let prepared = generator
        .prepare_completion("hi")
        .expect("prepare")
        .expect("prepared request");
    assert_eq!(prepared.prompt_tokens, expected_ids.len() as u32);
    let cancel = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let mut text = String::new();
    let outcome = generator
        .complete_prepared(
            prepared,
            "hi",
            &params_with(None),
            &cancel,
            &mut |piece| text.push_str(piece),
            &mut |_| {},
        )
        .expect("complete_prepared");
    assert_eq!(text, "ok");
    assert_eq!(outcome.prompt_tokens, expected_ids.len() as u32);
    assert_eq!(text_calls.load(Ordering::Relaxed), 0);
    assert_eq!(*seen_ids.lock().unwrap(), vec![expected_ids]);
}

/// Forced `custom` tools with `lark` or `regex` grammars run through `Plan::ForcedCustom`
/// with thinking off, no `<tool_call>` JSON primer, and full grammar enforcement; `format: text`
/// runs without requiring a constraint backend; malformed grammars refuse with `tools` even on
/// `"auto"`; mixed `function` + custom-grammar `tool_choice: "required"` refuses with
/// `tool_choice`.
#[test]
fn forced_custom_tools_enforce_grammars_and_refuse_invalid_combinations() {
    use infr_chat::{CustomTool, CustomToolFormat, GrammarSyntax, ToolChoice};

    let patch_lark = "start: \"*** Begin Patch\\n\" /[a-z]+/ \"\\n*** End Patch\"";
    let custom_tools = vec![CustomTool {
        name: "apply_patch".into(),
        format: CustomToolFormat::Grammar {
            syntax: GrammarSyntax::Lark,
            definition: patch_lark.into(),
        },
    }];
    let tools = serde_json::json!([{
        "type": "function",
        "function": {
            "name": "apply_patch",
            "parameters": {
                "type": "object",
                "properties": {"input": {"type": "string"}},
                "required": ["input"],
                "additionalProperties": false,
            }
        }
    }]);

    let patch_text = "*** Begin Patch\nhello\n*** End Patch";
    let be = ScriptBackend::new(true, &[patch_text]).constrained();
    for choice in [
        ToolChoice::Custom("apply_patch".into()),
        ToolChoice::Required,
    ] {
        let params = infr_server::GenParams {
            custom_tools: custom_tools.clone(),
            ..Default::default()
        };
        let p = prepare(&be, &user_hi(), Some(&tools), Some(&choice), &params).expect("prepare");
        assert!(matches!(p.plan, Plan::ForcedCustom { .. }), "{choice:?}");
        assert!(
            !p.prompt.contains("<tool_call>"),
            "forced custom tool must not prime <tool_call>: {:?}",
            p.prompt
        );
        let mut emitted = Vec::new();
        let outcome = run_prepared(
            &be,
            p,
            &params,
            &Arc::new(std::sync::atomic::AtomicBool::new(false)),
            &mut |d| emitted.push(d),
        )
        .expect("run");
        assert_eq!(outcome.finish, infr_server::Finish::ToolCalls);
        assert_eq!(emitted.len(), 1);
        match &emitted[0] {
            infr_chat::Delta::CustomToolCall { name, input } => {
                assert_eq!(name, "apply_patch");
                assert_eq!(input, patch_text);
            }
            other => panic!("expected CustomToolCall, got {other:?}"),
        }
    }

    // Regex grammar enforcement works too; a reply cut short before natural_stop yields Length
    // with no call emitted.
    let regex_params = infr_server::GenParams {
        custom_tools: vec![CustomTool {
            name: "apply_patch".into(),
            format: CustomToolFormat::Grammar {
                syntax: GrammarSyntax::Regex,
                definition: "(red|green|blue)".into(),
            },
        }],
        ..Default::default()
    };
    let rx_be = ScriptBackend::new(true, &["green"]).constrained();
    let mut rx_emitted = Vec::new();
    let rx_out = run_chat(
        &rx_be,
        &user_hi(),
        Some(&tools),
        Some(&ToolChoice::Custom("apply_patch".into())),
        &regex_params,
        &Default::default(),
        &mut |d| rx_emitted.push(d),
    )
    .expect("regex run");
    assert_eq!(rx_out.finish, infr_server::Finish::ToolCalls);
    assert!(matches!(
        &rx_emitted[..],
        [infr_chat::Delta::CustomToolCall { name, input }] if name == "apply_patch" && input == "green"
    ));

    let mut cut_be = ScriptBackend::new(true, &["gr"]);
    cut_be.natural_stop = false;
    let cut_params = infr_server::GenParams {
        max_tokens: Some(1),
        ..regex_params.clone()
    };
    let mut cut_emitted = Vec::new();
    let cut_out = run_chat(
        &cut_be,
        &user_hi(),
        Some(&tools),
        Some(&ToolChoice::Custom("apply_patch".into())),
        &cut_params,
        &Default::default(),
        &mut |d| cut_emitted.push(d),
    )
    .expect("cut run");
    assert_eq!(cut_out.finish, infr_server::Finish::Length);
    assert!(cut_emitted.is_empty());

    // `format: text` works even on a backend without grammar constraints.
    let plain = ScriptBackend::new(false, &["plain patch text"]);
    let text_params = infr_server::GenParams {
        custom_tools: vec![CustomTool {
            name: "apply_patch".into(),
            format: CustomToolFormat::Text,
        }],
        ..Default::default()
    };
    let mut text_emitted = Vec::new();
    let text_out = run_chat(
        &plain,
        &user_hi(),
        Some(&tools),
        Some(&ToolChoice::Custom("apply_patch".into())),
        &text_params,
        &Default::default(),
        &mut |d| text_emitted.push(d),
    )
    .expect("text run");
    assert_eq!(text_out.finish, infr_server::Finish::ToolCalls);
    assert!(matches!(
        &text_emitted[..],
        [infr_chat::Delta::CustomToolCall { name, input }]
            if name == "apply_patch" && input == "plain patch text"
    ));

    // Backend without grammar constraints refuses forced grammar custom tools naming tool_choice.
    let err = prepare(
        &plain,
        &user_hi(),
        Some(&tools),
        Some(&ToolChoice::Custom("apply_patch".into())),
        &regex_params,
    )
    .err()
    .expect("unconstrained backend must refuse grammar");
    assert_eq!(
        err.downcast_ref::<infr_server::ParamError>().unwrap().param,
        "tool_choice"
    );

    // Invalid Lark/regex grammar is refused naming `tools` even when tool_choice is `auto`.
    let bad_params = infr_server::GenParams {
        custom_tools: vec![CustomTool {
            name: "apply_patch".into(),
            format: CustomToolFormat::Grammar {
                syntax: GrammarSyntax::Lark,
                definition: "start: missing_rule".into(),
            },
        }],
        ..Default::default()
    };
    let err = prepare(
        &be,
        &user_hi(),
        Some(&tools),
        Some(&ToolChoice::Auto),
        &bad_params,
    )
    .err()
    .expect("invalid lark grammar must be refused");
    assert_eq!(
        err.downcast_ref::<infr_server::ParamError>().unwrap().param,
        "tools"
    );

    // Mixed `[function, custom(grammar)]`: `auto` passes, `required` refuses naming `tool_choice`.
    let mixed_tools = serde_json::json!([
        tools[0],
        {"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object"}}},
    ]);
    assert!(
        prepare(
            &be,
            &user_hi(),
            Some(&mixed_tools),
            Some(&ToolChoice::Auto),
            &regex_params
        )
        .is_ok()
    );
    let err = prepare(
        &be,
        &user_hi(),
        Some(&mixed_tools),
        Some(&ToolChoice::Required),
        &regex_params,
    )
    .err()
    .expect("mixed required with custom grammar must be refused");
    assert_eq!(
        err.downcast_ref::<infr_server::ParamError>().unwrap().param,
        "tool_choice"
    );
}

/// Multi-turn HTTP round-trip across `/v1/chat/completions`, `/v1/messages`, and `/v1/responses`:
/// Turn 2's rendered prompt (tokenized via `OaiRenderer::encode_ids`) starts with the exact
/// token IDs of Turn 1's rendered prompt plus Turn 1's generated tokens across reasoning and tool
/// calls (no extra newline, no key reordering, no spurious whitespace block).
#[tokio::test(flavor = "multi_thread")]
async fn multi_turn_tool_loop_preserves_token_prefix_across_all_three_apis() {
    let qwen3 = include_str!("../../../../infr-chat/tests/fixtures/qwen3_chat_template.jinja");
    let gen1 = "<think>\nNeed weather.\n</think>\n\n<tool_call>\n{\"name\": \"weather\", \"arguments\": {\"city\": \"Paris\", \"unit\": \"celsius\"}}\n</tool_call>";

    // Helper: run one HTTP POST against a Scripted generator and return
    // `(status, json, captured_prompt, generator)`.
    let run_post = |be: ScriptBackend, path: String, body: String| async move {
        let generator = Arc::new(super::thinking_tests::Scripted(be));
        let prompts = generator.0.prompts.clone();
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("free port");
        let port = listener.local_addr().unwrap().port();
        let server = tokio::spawn(infr_server::serve_listener(
            generator.clone(),
            "m".into(),
            listener,
            1,
            Arc::new(Config::default()),
        ));
        let (status, raw) = http_post(port, &path, &body).await;
        server.abort();
        let json: serde_json::Value = serde_json::from_str(&raw).expect("JSON body");
        let prompt = prompts.lock().unwrap().last().cloned().expect("prompt");
        (status, json, prompt, generator)
    };

    // 1. /v1/chat/completions
    {
        let be1 = ScriptBackend::with_template(qwen3, true, &[gen1]);
        let tools = serde_json::json!([{
            "type": "function",
            "function": {
                "name": "weather",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}, "unit": {"type": "string"}}
                }
            }
        }]);
        let req1 = serde_json::json!({
            "model": "m",
            "tools": tools,
            "messages": [{"role": "user", "content": "Weather?"}],
        });
        let (st1, res1, p1, g1) =
            run_post(be1, "/v1/chat/completions".into(), req1.to_string()).await;
        assert_eq!(st1, 200, "{res1}");
        let msg = &res1["choices"][0]["message"];
        assert!(
            msg["content"].is_null(),
            "spurious whitespace content: {msg}"
        );

        let be2 = ScriptBackend::with_template(qwen3, true, &["Sunny."]);
        let req2 = serde_json::json!({
            "model": "m",
            "tools": tools,
            "messages": [
                {"role": "user", "content": "Weather?"},
                msg,
                {"role": "tool", "tool_call_id": msg["tool_calls"][0]["id"], "content": "20C"},
            ],
        });
        let (st2, res2, p2, g2) =
            run_post(be2, "/v1/chat/completions".into(), req2.to_string()).await;
        assert_eq!(st2, 200, "{res2}");
        let expected_text = format!("{p1}{gen1}");
        assert!(
            p2.starts_with(&expected_text),
            "chat/completions Turn 2 prefix diverged:\nwant prefix: {expected_text:?}\ngot: {p2:?}"
        );
        let t1 = g1.0.renderer.encode_ids(&expected_text).unwrap();
        let t2 = g2.0.renderer.encode_ids(&p2).unwrap();
        assert!(
            t2.starts_with(&t1),
            "token prefix diverged on chat/completions"
        );
    }

    // 2. /v1/messages
    {
        let be1 = ScriptBackend::with_template(qwen3, true, &[gen1]);
        let tools = serde_json::json!([{
            "name": "weather",
            "input_schema": {
                "type": "object",
                "properties": {"city": {"type": "string"}, "unit": {"type": "string"}}
            }
        }]);
        let req1 = serde_json::json!({
            "model": "m",
            "max_tokens": 64,
            "tools": tools,
            "messages": [{"role": "user", "content": "Weather?"}],
        });
        let (st1, res1, p1, g1) = run_post(be1, "/v1/messages".into(), req1.to_string()).await;
        assert_eq!(st1, 200, "{res1}");
        let content = res1["content"].as_array().unwrap();
        assert_eq!(
            content.len(),
            2,
            "expected [thinking, tool_use], got {content:?}"
        );
        let tool_id = content[1]["id"].as_str().unwrap();

        let be2 = ScriptBackend::with_template(qwen3, true, &["Sunny."]);
        let req2 = serde_json::json!({
            "model": "m",
            "max_tokens": 64,
            "tools": tools,
            "messages": [
                {"role": "user", "content": "Weather?"},
                {"role": "assistant", "content": content},
                {"role": "user", "content": [{"type": "tool_result", "tool_use_id": tool_id, "content": "20C"}]},
            ],
        });
        let (st2, res2, p2, g2) = run_post(be2, "/v1/messages".into(), req2.to_string()).await;
        assert_eq!(st2, 200, "{res2}");
        let expected_text = format!("{p1}{gen1}");
        assert!(
            p2.starts_with(&expected_text),
            "/v1/messages Turn 2 prefix diverged:\nwant prefix: {expected_text:?}\ngot: {p2:?}"
        );
        let t1 = g1.0.renderer.encode_ids(&expected_text).unwrap();
        let t2 = g2.0.renderer.encode_ids(&p2).unwrap();
        assert!(t2.starts_with(&t1), "token prefix diverged on /v1/messages");
    }

    // 3. /v1/responses
    {
        let be1 = ScriptBackend::with_template(qwen3, true, &[gen1]);
        let tools = serde_json::json!([{
            "type": "function",
            "name": "weather",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}, "unit": {"type": "string"}}
            }
        }]);
        let req1 = serde_json::json!({
            "model": "m",
            "tools": tools,
            "input": "Weather?",
        });
        let (st1, res1, p1, g1) = run_post(be1, "/v1/responses".into(), req1.to_string()).await;
        assert_eq!(st1, 200, "{res1}");
        let output = res1["output"].as_array().unwrap();
        assert_eq!(
            output.len(),
            2,
            "expected [reasoning, function_call], got {output:?}"
        );
        let call_id = output[1]["call_id"].as_str().unwrap();

        let be2 = ScriptBackend::with_template(qwen3, true, &["Sunny."]);
        let mut input2 = vec![serde_json::json!({"role": "user", "content": "Weather?"})];
        input2.extend(output.iter().cloned());
        input2.push(serde_json::json!({
            "type": "function_call_output",
            "call_id": call_id,
            "output": "20C",
        }));
        let req2 = serde_json::json!({
            "model": "m",
            "tools": tools,
            "input": input2,
        });
        let (st2, res2, p2, g2) = run_post(be2, "/v1/responses".into(), req2.to_string()).await;
        assert_eq!(st2, 200, "{res2}");
        let expected_text = format!("{p1}{gen1}");
        assert!(
            p2.starts_with(&expected_text),
            "/v1/responses Turn 2 prefix diverged:\nwant prefix: {expected_text:?}\ngot: {p2:?}"
        );
        let t1 = g1.0.renderer.encode_ids(&expected_text).unwrap();
        let t2 = g2.0.renderer.encode_ids(&p2).unwrap();
        assert!(
            t2.starts_with(&t1),
            "token prefix diverged on /v1/responses"
        );
    }
}
