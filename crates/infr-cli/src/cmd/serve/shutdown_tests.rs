//! How a reply ends when the server is stopped while it is generated. The shutdown latch is
//! process-wide and never unsets, so each test latches it in a process of its own.

use infr_core::shutdown::request_shutdown;
use infr_llama::sampling::{RequestCtx, RequestSampling, abort_requested};
use infr_server::{ChatOutcome, Finish};

use super::*;

/// Run `body` as the test `name` of this module, in a process of its own.
fn in_a_process_of_its_own(name: &str, body: fn()) {
    infr_testkit::own_process::in_a_process_of_its_own(module_path!(), name, body);
}

/// A [`ScriptBackend`] whose server is stopped, either while it decodes or once it has ended.
struct Stopped {
    be: ScriptBackend,
    /// The stop arrives after the first piece and the decode loop's poll ends the reply there;
    /// otherwise it arrives after the last piece, with no poll left to see it.
    mid_reply: bool,
}

/// `reply`, cut after its first piece by the server's stop.
fn cut(reply: &[&'static str]) -> Stopped {
    Stopped {
        be: ScriptBackend::new(true, reply),
        mid_reply: true,
    }
}

impl GenBackend for Stopped {
    fn renderer(&self) -> &infr_llama::chat::OaiRenderer {
        self.be.renderer()
    }
    fn weights(&self) -> &infr_llama::WeightWatch {
        self.be.weights()
    }
    fn max_new_default(&self) -> usize {
        64
    }
    fn request_ctx(&self, sampling: RequestSampling) -> RequestCtx {
        self.be.request_ctx(sampling)
    }
    fn can_constrain(&self) -> bool {
        true
    }
    fn max_prompt_tokens(&self) -> Option<usize> {
        self.be.max_prompt_tokens()
    }
    fn generate(
        &self,
        _prompt: &str,
        _max_new: usize,
        _constraint: Option<&mut infr_llama::grammar::Constraint>,
        req: &RequestCtx,
        on_piece: &mut dyn FnMut(&str),
    ) -> anyhow::Result<infr_llama::GenStats> {
        let mut n_gen = 0;
        // A stop that a poll sees before the first token.
        if self.mid_reply && self.be.reply.is_empty() {
            request_shutdown(15);
            abort_requested(Some(req));
        }
        for piece in &self.be.reply {
            req.token_generated(piece.len());
            on_piece(piece);
            n_gen += 1;
            if self.mid_reply {
                request_shutdown(15);
                if abort_requested(Some(req)) {
                    break;
                }
            }
        }
        request_shutdown(15);
        Ok(infr_llama::GenStats {
            n_gen,
            natural_stop: !self.mid_reply && self.be.natural_stop,
            ctx_full: self.be.ctx_full,
            ..Default::default()
        })
    }
}

/// One chat request's outcome and deltas.
fn chat(
    be: &Stopped,
    tools: Option<&serde_json::Value>,
    tool_choice: Option<&infr_chat::ToolChoice>,
    params: &infr_server::GenParams,
) -> (ChatOutcome, Vec<infr_chat::Delta>) {
    let mut deltas = Vec::new();
    let cancel = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let outcome = run_chat(
        be,
        &user_hi(),
        tools,
        tool_choice,
        params,
        &cancel,
        &mut |d| deltas.push(d),
    )
    .expect("a cut reply is answered");
    (outcome, deltas)
}

/// One raw completion's outcome and text.
fn completion(be: &Stopped, params: &infr_server::GenParams) -> (ChatOutcome, String) {
    let mut text = String::new();
    let cancel = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let outcome = run_completion(be, "a", params, &cancel, &mut |t| text.push_str(t), None)
        .expect("a cut completion is answered");
    (outcome, text)
}

fn params(stream: bool) -> infr_server::GenParams {
    infr_server::GenParams {
        stream,
        ..Default::default()
    }
}

fn assert_cut_chat(stream: bool) {
    let (outcome, deltas) = chat(&cut(&["one ", "two"]), None, None, &params(stream));
    assert_eq!(content_of(&deltas), "one ");
    assert_eq!(outcome.completion_tokens, 1);
    assert_eq!(outcome.finish, Finish::Length);
}

#[test]
fn a_streamed_chat_reply_cut_by_the_servers_stop_finishes_as_length() {
    in_a_process_of_its_own(
        "a_streamed_chat_reply_cut_by_the_servers_stop_finishes_as_length",
        || assert_cut_chat(true),
    );
}

#[test]
fn a_unary_chat_reply_cut_by_the_servers_stop_finishes_as_length() {
    in_a_process_of_its_own(
        "a_unary_chat_reply_cut_by_the_servers_stop_finishes_as_length",
        || assert_cut_chat(false),
    );
}

#[test]
fn a_completion_cut_by_the_servers_stop_finishes_as_length() {
    in_a_process_of_its_own(
        "a_completion_cut_by_the_servers_stop_finishes_as_length",
        || {
            for stream in [true, false] {
                let (outcome, text) = completion(&cut(&["one ", "two"]), &params(stream));
                assert_eq!(text, "one ");
                assert_eq!(outcome.finish, Finish::Length, "stream {stream}");
            }
        },
    );
}

/// A call the stop left unfinished is no call, whichever way the request allows calls; so is a
/// constrained JSON answer a cut one.
#[test]
fn a_constrained_or_tool_reply_cut_by_the_servers_stop_is_length_with_no_call() {
    in_a_process_of_its_own(
        "a_constrained_or_tool_reply_cut_by_the_servers_stop_is_length_with_no_call",
        || {
            let tools = weather_tools();
            let required = infr_chat::ToolChoice::Required;
            let json = params_with(Some(infr_server::ResponseFormat::JsonObject));
            let call = "<tool_call>\n{\"name\": \"get_weather\", \"argu";
            for (name, reply, tools, choice, params) in [
                (
                    "forced",
                    "{\"name\": \"get_w",
                    Some(&tools),
                    Some(&required),
                    &params(false),
                ),
                ("free", call, Some(&tools), None, &params(false)),
                ("json or call", call, Some(&tools), None, &json),
                ("json", "{\"a", None, None, &json),
            ] {
                let (outcome, deltas) = chat(&cut(&[reply, "}"]), tools, choice, params);
                assert_eq!(outcome.finish, Finish::Length, "{name}");
                assert!(
                    !deltas
                        .iter()
                        .any(|d| matches!(d, infr_chat::Delta::ToolCall { .. })),
                    "{name}: {deltas:?}"
                );
            }
        },
    );
}

/// A reply the stop cut before its first token is no reply: the server answers it `503`. One that
/// had ended with no token, with no poll left to see the stop, is still a reply.
#[test]
fn a_reply_cut_by_the_servers_stop_before_its_first_token_is_an_abort() {
    in_a_process_of_its_own(
        "a_reply_cut_by_the_servers_stop_before_its_first_token_is_an_abort",
        || {
            let tools = weather_tools();
            let required = infr_chat::ToolChoice::Required;
            let json = params_with(Some(infr_server::ResponseFormat::JsonObject));
            let cancel = Arc::new(std::sync::atomic::AtomicBool::new(false));
            let ended = Stopped {
                be: ScriptBackend::new(true, &[]).cut_off(),
                mid_reply: false,
            };
            assert_eq!(
                chat(&ended, None, None, &params(false)).0.finish,
                Finish::Stop
            );

            let be = Stopped {
                be: ScriptBackend::new(true, &[]).cut_off(),
                mid_reply: true,
            };
            for (name, tools, choice, params) in [
                ("free", None, None, &params(false)),
                ("streamed", None, None, &params(true)),
                ("forced", Some(&tools), Some(&required), &params(false)),
                ("json", None, None, &json),
            ] {
                let err = run_chat(&be, &user_hi(), tools, choice, params, &cancel, &mut |d| {
                    panic!("{name}: {d:?}")
                })
                .expect_err("no token came");
                assert!(
                    infr_core::shutdown::is_shutdown_abort(&*err),
                    "{name}: {err:#}"
                );
            }
            let err = run_completion(&be, "a", &params(false), &cancel, &mut |_| {}, None)
                .expect_err("no token came");
            assert!(infr_core::shutdown::is_shutdown_abort(&*err), "{err:#}");
        },
    );
}

/// The stop that arrives once a reply has ended changes nothing, a backend that does not report
/// how it ended included; neither does one that arrives with the request's own stop sequence or
/// a full context.
#[test]
fn a_reply_that_ended_by_itself_keeps_its_finish_reason_when_the_server_stops() {
    in_a_process_of_its_own(
        "a_reply_that_ended_by_itself_keeps_its_finish_reason_when_the_server_stops",
        || {
            let stop_sequence = infr_server::GenParams {
                stop: vec!["END".to_owned()],
                ..Default::default()
            };
            let be = cut(&["END", "more"]);
            assert_eq!(
                chat(&be, None, None, &stop_sequence).0.finish,
                Finish::StopSequence(0)
            );
            assert_eq!(
                completion(&be, &stop_sequence).0.finish,
                Finish::StopSequence(0)
            );

            let full = Stopped {
                be: ScriptBackend::new(false, &["one"]).full(),
                mid_reply: true,
            };
            assert_eq!(
                chat(&full, None, None, &params(false)).0.finish,
                Finish::ContextFull
            );

            for natural_stop in [true, false] {
                let mut be = ScriptBackend::new(false, &["one"]);
                be.natural_stop = natural_stop;
                let be = Stopped {
                    be,
                    mid_reply: false,
                };
                assert_eq!(
                    chat(&be, None, None, &params(false)).0.finish,
                    Finish::Stop,
                    "natural_stop {natural_stop}"
                );
                assert_eq!(
                    completion(&be, &params(false)).0.finish,
                    Finish::Stop,
                    "natural_stop {natural_stop}"
                );
            }
        },
    );
}
