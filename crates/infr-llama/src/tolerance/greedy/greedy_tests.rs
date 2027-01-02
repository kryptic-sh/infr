use super::*;
use crate::SeamModel;
use crate::seam::model::bench_placement_tests::{tiny_llama_gguf, tiny_llama_model};

/// Run `judge` on the checker of a case that chains and expects `decode_refusal`, with one
/// configuration, one prompt and a per-token path of one token. No prompt is generated from: the
/// generations judged are made up by the test.
fn with_checker(
    decode_refusal: Option<&'static str>,
    judge: impl FnOnce(&mut Checker, &mut ConfigRun, &PromptRun, &TokenPath),
) {
    let gguf = tiny_llama_gguf("greedy-decode-refusal");
    let test = Case {
        model: SeamModel::load_with(gguf.path(), None, Default::default()).expect("load"),
        prompts: Vec::new(),
        batched_prefill: true,
        chains: true,
        decode_refusal,
        chat_prompt: None,
        tail: None,
        deep_emulate: false,
        emulated_prompts: Default::default(),
        denoise: Vec::new(),
        emulated_only: false,
    };
    let reference = Reference::new(&test).expect("the reference of no prompt");
    let mut log = |_: Event<'_>| {};
    // Asked nothing: the generations judged are the test's own.
    let live = Live {
        model: &test.model,
        on: ForcedOn::Vulkan,
        residency: None,
    };
    let mut checker = Checker {
        device: &live,
        key: "key",
        table: "table",
        reference: &reference,
        test: &test,
        chain: 8,
        log: &mut log,
        failures: Vec::new(),
        bound_failures: Vec::new(),
        not_exercised: Vec::new(),
        along: Vec::new(),
    };
    let mut config = ConfigRun {
        name: "gpu",
        gpu: gpu_config("gpu").expect("the gpu configuration"),
        near: 0.25,
        tokens: TokenScore::new(0.25),
        precision: PrecisionReport::default(),
        routed: false,
    };
    let prompt = PromptRun {
        pi: 0,
        label: "prompt 0",
        ids: &[1],
        at: "at".into(),
    };
    let path = TokenPath {
        v: 1,
        decode_rows: &[0.0, 1.0],
        own_full: &[5],
        own: &[5],
        end: None,
    };
    judge(&mut checker, &mut config, &prompt, &path);
}

/// A generation that agrees with the per-token path of [`with_checker`], with `recordings`
/// decode recordings and the backend's refusal `reason`.
fn generation(recordings: u64, reason: Option<&'static str>) -> GreedyTail {
    GreedyTail {
        ids: vec![5],
        chained: 0,
        chain_allowed: None,
        submit_cap: 0,
        chain_declined: 0,
        recordings,
        decode_refusal: reason,
        paged_layers: 0,
        natural_stop: false,
        row: vec![1.0],
        resumed_at_boundary: false,
        precision: Default::default(),
    }
}

/// A teacher-forced run of no position, for a check that reads nothing of it.
fn nothing_stepped() -> ForcedLogits {
    ForcedLogits {
        positions: Vec::new(),
        logits: Vec::new(),
        vocab: 1,
        prefill_rows: 0,
        denoise_rows: 0,
        seq: Vec::new(),
        kernels: Vec::new(),
        i8_dot: false,
        f16_coopmat: false,
        float_coopmat: false,
        quant_coopmat: false,
        coopmat_fresh_acc: false,
        device_arch: None,
        device_driver: None,
        device_integrated: None,
        device_id: None,
        routing: None,
        chunk_starts: Vec::new(),
        precision: None,
        shape: Default::default(),
    }
}

/// The case's expectation, the generation's recordings and the backend's reason; then what the
/// failure holds, where there is one.
type Recordings = (
    Option<&'static str>,
    u64,
    Option<&'static str>,
    Option<&'static str>,
);

#[test]
fn both_recording_checks_follow_the_cases_decode_refusal() {
    let table: [Recordings; 5] = [
        (None, 1, None, None),
        (None, 0, None, Some("made 0 decode recordings, not one")),
        (Some("Mla"), 0, Some("Mla"), None),
        (Some("Mla"), 1, None, Some("to be removed")),
        (
            Some("Mla"),
            0,
            Some("F32Rope"),
            Some("is F32Rope, not the Mla"),
        ),
    ];
    for (expected, recordings, reason, wrong) in table {
        with_checker(expected, |checker, config, prompt, path| {
            let row = format!("{expected:?} {recordings} {reason:?}");
            let t = generation(recordings, reason);
            checker
                .hold_generation(config, prompt, path, "chained", None, &t)
                .expect("no rerun");
            let first = std::mem::take(&mut checker.failures);
            // The chain-off arm, so that the chain rule adds no failure of its own.
            let kept = checker.judge_rerun(config, prompt, path, "chained", Some(1), t);
            let rerun = std::mem::take(&mut checker.failures);
            assert_eq!(kept.is_some(), wrong.is_none(), "{row}");
            for (site, failures) in [
                ("the chained generation made", first),
                ("with end tokens ignored made", rerun),
            ] {
                match wrong {
                    None => assert!(failures.is_empty(), "{row}: {failures:?}"),
                    Some(wrong) => assert!(
                        failures.len() == 1
                            && failures[0].contains(site)
                            && failures[0].contains(wrong),
                        "{row}: {failures:?}"
                    ),
                }
            }
            let noted = checker.not_exercised.join("\n");
            assert_eq!(
                noted.contains("refuses to replay"),
                expected.is_some() && wrong.is_none(),
                "{row}: {noted}"
            );
        });
    }
}

#[test]
fn a_refused_decode_is_expected_to_chain_nothing() {
    for expected in [None, Some("Mla")] {
        with_checker(expected, |checker, config, prompt, path| {
            let recordings = u64::from(expected.is_none());
            let runs = Generations {
                replayed: generation(recordings, expected),
                chained: generation(recordings, expected),
                stepped: nothing_stepped(),
            };
            checker.check_chains("gpu", prompt, &runs, path.own.len());
            let first = std::mem::take(&mut checker.failures);
            let t = generation(recordings, expected);
            checker.judge_rerun(config, prompt, path, "chained", None, t);
            let rerun = std::mem::take(&mut checker.failures);
            for failures in [first, rerun] {
                match expected {
                    Some(_) => assert!(failures.is_empty(), "{failures:?}"),
                    None => assert!(
                        failures.len() == 1 && failures[0].contains("never reached a chained"),
                        "{failures:?}"
                    ),
                }
            }
        });
    }
}

#[test]
fn chat_prompt_uses_the_pinned_clock_regardless_of_wall_time() {
    use infr_testkit::gguf::{Meta, TempGguf};
    let mut m = tiny_llama_model();
    m.meta.push((
        "tokenizer.chat_template".into(),
        Meta::Str("{{ strftime_now('%Y-%m-%d') }}".into()),
    ));
    m.meta
        .push(("tokenizer.ggml.bos_token_id".into(), Meta::U32(0)));
    let gguf = TempGguf::write("greedy-chat-prompt-clock", &m);
    let model = SeamModel::load_with(gguf.path(), None, Default::default()).expect("load");

    let pinned = std::time::UNIX_EPOCH + CHAT_PROMPT_TIME;
    let expected_date = infr_plat::localtime::strftime_local("%Y-%m-%d", pinned).expect("strftime");
    let epoch_date =
        infr_plat::localtime::strftime_local("%Y-%m-%d", std::time::UNIX_EPOCH).expect("strftime");
    assert_ne!(expected_date, epoch_date);

    let got = chat_prompt(&model).expect("chat_prompt");
    assert_eq!(got, model.encode(&expected_date).expect("encode pinned"));
    assert_eq!(
        got,
        model
            .encode(
                &model
                    .render_chat_at(CHAT_MESSAGE, Some(pinned))
                    .expect("render pinned"),
            )
            .expect("encode rendered"),
    );
    assert_ne!(got, model.encode(&epoch_date).expect("encode epoch"));
}
