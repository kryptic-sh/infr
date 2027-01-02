use super::*;

/// A weight file of this process's own, removed when dropped.
struct WeightFile(PathBuf);

impl WeightFile {
    fn new(name: &str) -> Self {
        let path = std::env::temp_dir().join(format!("infr-run-{name}-{}", std::process::id()));
        std::fs::write(&path, b"weights").expect("write the weight file");
        Self(path)
    }

    fn change(&self) {
        std::fs::write(&self.0, b"other, longer weights").expect("rewrite the weight file");
    }

    fn watch(&self) -> infr_llama::WeightWatch {
        infr_llama::WeightWatch::open(&self.0).expect("watch the weight file")
    }
}

impl Drop for WeightFile {
    fn drop(&mut self) {
        std::fs::remove_file(&self.0).ok();
    }
}

#[test]
fn a_one_shot_reply_over_unchanged_weights_is_returned() {
    let file = WeightFile::new("unchanged");
    let out = checked_one_shot(&file.watch(), || Ok("reply")).expect("nothing changed");
    assert_eq!(out, "reply");
}

#[test]
fn a_one_shot_reply_whose_weights_changed_during_generation_is_refused() {
    let file = WeightFile::new("during");
    let err = checked_one_shot(&file.watch(), || {
        file.change();
        Ok("reply")
    })
    .expect_err("the file changed while generating");
    assert!(
        err.to_string().contains("weight file changed while mapped"),
        "{err}"
    );
}

#[test]
fn a_one_shot_generation_over_changed_weights_does_not_start() {
    let file = WeightFile::new("before");
    let watch = file.watch();
    file.change();
    let mut ran = false;
    let err = checked_one_shot(&watch, || {
        ran = true;
        Ok(())
    })
    .expect_err("the file changed before generating");
    assert!(
        err.to_string().contains("weight file changed while mapped"),
        "{err}"
    );
    assert!(!ran, "the generation must not start");
}

#[test]
fn a_failed_turn_names_the_cause() {
    let e = anyhow::anyhow!("the device was lost").context("decoding");
    assert_eq!(failed_turn_line(&e), "error: decoding: the device was lost");
}

/// A reply the context ended says so and names the way out; one that ended otherwise is silent.
#[test]
fn a_reply_the_context_cut_is_said_once() {
    let said = |ctx_full| {
        let stats = infr_llama::GenStats {
            n_gen: 7,
            ctx_full,
            ..Default::default()
        };
        crate::test_log::logged(|| super::warn_if_cut(&stats, 100, false))
    };
    let cut = said(true);
    assert_eq!(
        cut.matches("cut the reply after 7 tokens").count(),
        1,
        "{cut}"
    );
    assert!(cut.contains("--ctx"), "{cut}");
    assert_eq!(said(false), "");
}

/// What is said about a reply of `n_gen` tokens under a limit of 1024.
fn said_of(n_gen: usize, natural_stop: bool, ctx_full: bool, aborted: bool) -> String {
    let stats = infr_llama::GenStats {
        n_gen,
        natural_stop,
        ctx_full,
        ..Default::default()
    };
    crate::test_log::logged(|| super::warn_if_cut(&stats, 1024, aborted))
}

/// Autoregressive and diffusion paths alike end such a reply with the whole limit generated and
/// no natural stop.
#[test]
fn a_reply_the_limit_cut_names_the_count_and_the_flag() {
    let cut = said_of(1024, false, false, false);
    assert_eq!(
        cut.matches("cut the reply after 1024 tokens").count(),
        1,
        "{cut}"
    );
    assert!(cut.contains("--max-new"), "{cut}");
    assert!(!cut.contains("--ctx"), "{cut}");
}

#[test]
fn a_reply_that_ended_itself_on_the_limit_is_not_called_cut() {
    assert_eq!(said_of(1024, true, false, false), "");
}

#[test]
fn a_reply_short_of_the_limit_is_not_called_cut() {
    assert_eq!(said_of(1023, false, false, false), "");
}

#[test]
fn an_aborted_reply_is_not_called_cut_by_the_limit() {
    assert_eq!(said_of(1024, false, false, true), "");
}

#[test]
fn a_reply_the_context_cut_does_not_name_the_limit() {
    let cut = said_of(1024, false, true, false);
    assert!(cut.contains("--ctx"), "{cut}");
    assert!(!cut.contains("--max-new"), "{cut}");
}

/// Answers every turn with the stats it holds.
struct StatsChat(infr_llama::GenStats);

impl infr_llama::chat::ChatModel for StatsChat {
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
        Ok(self.0)
    }
}

/// What a whole turn under a limit of 7 tokens logs, for a reply of 7 tokens.
fn logged_by_a_turn(natural_stop: bool) -> String {
    let file = WeightFile::new(if natural_stop { "natural" } else { "limit" });
    let watch = file.watch();
    let model = StatsChat(infr_llama::GenStats {
        n_gen: 7,
        natural_stop,
        ..Default::default()
    });
    let mut chat =
        infr_llama::chat::Chat::new(Box::new(model), false, infr_chat::OutputFormat::Tagged);
    crate::test_log::logged(|| {
        run_chat_turn(&mut chat, "hi", 7, None, &watch, false).expect("the turn succeeds");
    })
}

#[test]
fn a_turn_that_reaches_the_limit_is_said_once() {
    let said = logged_by_a_turn(false);
    assert_eq!(
        said.matches("cut the reply after 7 tokens").count(),
        1,
        "{said}"
    );
    assert_eq!(logged_by_a_turn(true), "");
}

/// Piped output carries the model's text without the control-token marker characters.
#[test]
fn piped_output_holds_no_marker_character() {
    let mut render = ThinkRender {
        split: infr_chat::ChatStream::new(None, true, infr_chat::OutputFormat::Tagged),
        in_think: false,
        tty: false,
        piped: Vec::new(),
    };
    render.feed("\u{FDD3}why\u{FDD4}<think>kept</think>");
    render.feed("\u{FDD0}f\u{FDD1}{}");
    assert_eq!(render.piped, b"why<think>kept</think>f{}");
}

/// The display splits reasoning from the answer by the model's format, markers included.
#[test]
fn marked_reasoning_is_displayed_as_reasoning() {
    let format = infr_chat::OutputFormat::Mistral { call_id: false };
    let mut render = ThinkRender::new(true, format);
    let (mut reasoning, mut content) = (String::new(), String::new());
    let mut on_delta = |d| match d {
        infr_chat::Delta::Reasoning(t) => reasoning.push_str(&t),
        infr_chat::Delta::Content(t) => content.push_str(&t),
        _ => {}
    };
    render.split.push("\u{FDD3}why\u{FDD4}Paris", &mut on_delta);
    render.split.finish(&mut on_delta);
    assert_eq!((reasoning.as_str(), content.as_str()), ("why", "Paris"));
}

/// A piped harmony reply shows its reasoning and answer, and no header.
#[test]
fn piped_output_of_harmony_holds_no_header() {
    let mut render = ThinkRender {
        split: infr_chat::ChatStream::new(None, true, infr_chat::OutputFormat::Harmony),
        in_think: false,
        tty: false,
        piped: Vec::new(),
    };
    render.feed("\u{FDD7}analysis\u{FDD8}why");
    render.feed("\u{FDD6}\u{FDD5}assistant\u{FDD7}final\u{FDD8}Paris");
    render.finish();
    assert_eq!(render.piped, b"why\n\nParis");
}

#[test]
fn run_refuses_an_embedding_only_model_and_names_serve() {
    let tmp = crate::embed_fixture::llama_embed_gguf("run-embed-refused");
    let mut cfg = Config::default();
    cfg.device.dev = Some("cpu".into());
    let err = cmd_run(
        tmp.path().to_str().expect("a UTF-8 temp path"),
        Some("hi"),
        "auto",
        &Arc::new(cfg),
        &PartialConfig::default(),
    )
    .expect_err("an embedding-only model has nothing to run");
    let err = format!("{err:#}");
    assert!(err.contains("/v1/embeddings of `infr serve`"), "{err}");
}
