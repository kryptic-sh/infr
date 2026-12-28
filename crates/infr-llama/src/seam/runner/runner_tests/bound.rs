//! Generations sharing one model: bound weights, the bench and concurrent runs.
use super::EngineConfig;
use super::harness::{Q35_NE, Q35_VOCAB, llama_gguf, q35_values, with_tokenizer};
use crate::seam::bench_depth::BenchDepth;
use infr_testkit::gguf::{Fill, Meta, SyntheticModel, TempGguf, TensorSpec};

/// The vocabulary that makes [`llama_cpu_gguf`]'s `output.weight` exactly
/// `infr_cpu::paged::MIN_PAGED_BYTES` of f32, so a `paging.dram` budget pages it.
pub(super) const PAGED_VOCAB: usize = infr_cpu::paged::MIN_PAGED_BYTES / 4 / Q35_NE;

/// [`llama_gguf`]'s `llama` with a `vocab`-token vocabulary (embedding, output and a byte-level
/// tokenizer, so `SeamModel::load_with` takes it), written to a temp file.
pub(super) fn llama_cpu_gguf(tag: &str, vocab: usize) -> TempGguf {
    let mut m = llama_vocab_model(vocab);
    with_tokenizer(&mut m, vocab);
    TempGguf::write(tag, &m)
}

/// [`llama_gguf`]'s `llama` with a `vocab`-token embedding and output, and no tokenizer.
pub(super) fn llama_vocab_model(vocab: usize) -> SyntheticModel {
    let mut m = llama_gguf("llama", None);
    for (i, t) in m.tensors.iter_mut().enumerate() {
        if t.name == "token_embd.weight" || t.name == "output.weight" {
            *t = TensorSpec::new(
                t.name.clone(),
                vec![Q35_NE, vocab],
                Fill::Exact(q35_values(Q35_NE * vocab, i as u64 + 1, 0.0)),
            );
        }
    }
    for (k, v) in &mut m.meta {
        if k == "tokenizer.ggml.eos_token_id" {
            *v = Meta::U32(vocab as u32 - 1);
        }
    }
    m
}

pub(super) fn load_cpu(tmp: &TempGguf, edit: impl FnOnce(&mut EngineConfig)) -> crate::SeamModel {
    let mut cfg = EngineConfig::default();
    edit(&mut cfg);
    crate::SeamModel::load_with(tmp.path(), None, std::sync::Arc::new(cfg))
        .expect("synthetic llama load")
}

/// The prompts the CPU-resident tests generate from: distinct, so a generation that answered
/// from another's state would show.
fn resident_prompts(vocab: usize) -> Vec<Vec<u32>> {
    (0..4)
        .map(|i| {
            (0..6)
                .map(|j| ((i * 7 + j * 3 + 1) % vocab) as u32)
                .collect()
        })
        .collect()
}

/// What a generation sees of its model's CPU slot at its first token: whether the slot was
/// empty (the resident is out) and how many residents the model had opened.
fn slot_at_first_token(model: &crate::SeamModel, seen: &mut Option<(bool, usize)>) {
    if seen.is_none() {
        *seen = Some(model.with_cpu_resident(|r, n| (r.is_none(), n)));
    }
}

/// Run `a` and `b` on `model` with `b` wholly inside `a`: `a` stops at its first token until
/// `b` has finished. Returns both generations' tokens and what `b` saw of the slot at its
/// first token (see [`slot_at_first_token`]).
fn overlapped(
    model: &crate::SeamModel,
    a: &[u32],
    b: &[u32],
) -> (Vec<u32>, Vec<u32>, (bool, usize)) {
    use std::sync::mpsc::channel;
    use std::time::Duration;
    let (a_in, a_in_rx) = channel();
    let (b_done, b_done_rx) = channel();
    std::thread::scope(|s| {
        let ta = s.spawn(move || {
            let mut first = true;
            model
                .generate_cpu_ids(a, 8, |_| {
                    if std::mem::take(&mut first) {
                        a_in.send(()).unwrap();
                        b_done_rx
                            .recv_timeout(Duration::from_secs(60))
                            .expect("the inner generation never finished");
                    }
                })
                .expect("outer generation")
        });
        let tb = s.spawn(move || {
            a_in_rx
                .recv_timeout(Duration::from_secs(60))
                .expect("the outer generation never reached its first token");
            let mut seen = None;
            let got = model
                .generate_cpu_ids(b, 8, |_| slot_at_first_token(model, &mut seen))
                .expect("inner generation");
            b_done.send(()).unwrap();
            (got, seen.expect("the inner generation produced no token"))
        });
        let (b_got, seen) = tb.join().unwrap();
        (ta.join().unwrap(), b_got, seen)
    })
}

/// `infr bench --ngl 0` times its metric ON TOP of the requested depth: the timed call reuses
/// the `depth` rows the untimed warm left in the KV and prefills only what it measures, for a
/// prefill and for a `--pg` turn alike. Read from the call's own stats, not from the label:
/// before, the depth was never filled, so the timed call reused nothing and prefilled
/// from position 0.
#[test]
fn cpu_bench_times_prefill_and_pg_on_top_of_the_depth() {
    use crate::BenchWorkload;
    let tmp = llama_cpu_gguf("cpu-bench-depth", Q35_VOCAB);
    let model = load_cpu(&tmp, |_| {});
    let w = BenchWorkload::LlamaBench;
    let (depth, n_prompt) = (5, 4);

    let pp = model
        .bench_cpu_reps(&w, n_prompt, 0, depth, None, 2)
        .unwrap();
    assert_eq!(pp.len(), 2);
    for (_, s) in &pp {
        assert_eq!(
            s.n_cached, depth,
            "the timed prefill did not reuse the depth warm"
        );
        // `n_prompt` rows are timed; the extra one is the frontier token the prompt ends on,
        // which a prefill-only call never feeds.
        assert_eq!(
            s.n_prompt,
            n_prompt + 1,
            "the timed prefill held other rows"
        );
        assert_eq!(s.n_gen, 0);
    }

    let (p, g) = (3, 2);
    let pg = model
        .bench_cpu_reps(&w, 0, 0, depth, Some((p, g)), 2)
        .unwrap();
    for (_, s) in &pg {
        assert_eq!(
            s.n_cached, depth,
            "the timed turn did not reuse the depth warm"
        );
        assert_eq!(
            s.n_prompt, p,
            "the timed turn prefilled other rows than its p"
        );
        assert_eq!(s.n_gen, g);
    }

    let tg = model.bench_cpu_reps(&w, 0, 3, depth, None, 1).unwrap();
    assert_eq!(tg[0].1.n_cached, depth);
    assert_eq!(tg[0].1.n_gen, 3);
    // The 1-token suffix is the frontier the decode starts from.
    assert_eq!(tg[0].1.n_prompt, 1);

    // A text workload fills the depth from its own ids the same way.
    let text = BenchWorkload::Text {
        label: "text".into(),
        ids: (0..16).map(|i| (i * 5 % Q35_VOCAB) as u32).collect(),
    };
    let tp = model
        .bench_cpu_reps(&text, n_prompt, 0, depth, None, 1)
        .unwrap();
    assert_eq!(tp[0].1.n_cached, depth);
    assert_eq!(tp[0].1.n_prompt, n_prompt + 1);

    // No depth: nothing to reuse, and the prefill is the whole prompt.
    let flat = model.bench_cpu_reps(&w, n_prompt, 0, 0, None, 1).unwrap();
    assert_eq!(flat[0].1.n_cached, 0);
}

/// Truncating the KV cache back to `depth` between bench reps fills `depth` only once (instead
/// of `reps + 1` times) and produces the exact same cached/prompt counts, generated tokens, and
/// bit-identical final logits on rep 0 and rep 1 as resetting and refilling `depth` on every
/// rep.
#[test]
fn cpu_bench_truncate_to_depth_matches_reset_and_refill() {
    use crate::BenchWorkload;
    let tmp = llama_cpu_gguf("cpu-bench-truncate-depth", Q35_VOCAB);
    let model = load_cpu(&tmp, |_| {});
    assert!(model.config().can_truncate_to_depth());
    let w = BenchWorkload::LlamaBench;
    let (depth, reps) = (5, 2);

    let bits = |v: &[f32]| -> Vec<u32> { v.iter().map(|x| x.to_bits()).collect() };

    // Decode at depth (`tg`): check depth fill count, generated tokens, and bit-identical logits.
    let (tg_trunc, tg_trunc_fills) = model
        .bench_cpu_reps_traced(
            &w,
            0,
            3,
            depth,
            None,
            reps,
            BenchDepth::new(model.config(), depth, None),
        )
        .unwrap();
    let (tg_refill, tg_refill_fills) = model
        .bench_cpu_reps_traced(&w, 0, 3, depth, None, reps, BenchDepth::refill(depth))
        .unwrap();
    assert_eq!(tg_trunc_fills, 1, "truncate-to-depth must fill depth once");
    assert_eq!(
        tg_refill_fills,
        reps + 1,
        "forced refill must fill depth on warmup and every timed rep"
    );
    assert_eq!(tg_trunc.len(), reps);
    for r in 0..reps {
        assert_eq!(tg_trunc[r].1.n_cached, depth);
        assert_eq!(tg_trunc[r].1.n_prompt, tg_refill[r].1.n_prompt);
        assert_eq!(tg_trunc[r].1.n_gen, tg_refill[r].1.n_gen);
        assert_eq!(tg_trunc[r].2, tg_refill[r].2, "tg rep {r} tokens differ");
        assert!(!tg_trunc[r].3.is_empty());
        assert_eq!(
            bits(&tg_trunc[r].3),
            bits(&tg_refill[r].3),
            "tg rep {r} final logits differ from reset+refill"
        );
    }
    assert_eq!(
        bits(&tg_trunc[0].3),
        bits(&tg_trunc[1].3),
        "tg rep 0 and rep 1 final logits differ"
    );

    // Turn at depth (`pg`): same check across prefill + decode.
    let (pg_trunc, pg_trunc_fills) = model
        .bench_cpu_reps_traced(
            &w,
            0,
            0,
            depth,
            Some((3, 2)),
            reps,
            BenchDepth::new(model.config(), depth, Some((3, 2))),
        )
        .unwrap();
    let (pg_refill, pg_refill_fills) = model
        .bench_cpu_reps_traced(
            &w,
            0,
            0,
            depth,
            Some((3, 2)),
            reps,
            BenchDepth::refill(depth),
        )
        .unwrap();
    assert_eq!(pg_trunc_fills, 1);
    assert_eq!(pg_refill_fills, reps + 1);
    for r in 0..reps {
        assert_eq!(pg_trunc[r].1.n_cached, depth);
        assert_eq!(pg_trunc[r].1.n_prompt, pg_refill[r].1.n_prompt);
        assert_eq!(pg_trunc[r].1.n_gen, pg_refill[r].1.n_gen);
        assert_eq!(pg_trunc[r].2, pg_refill[r].2, "pg rep {r} tokens differ");
        assert!(!pg_trunc[r].3.is_empty());
        assert_eq!(
            bits(&pg_trunc[r].3),
            bits(&pg_refill[r].3),
            "pg rep {r} final logits differ from reset+refill"
        );
    }

    // Prefill at depth (`pp`): depth filled once, every rep reuses `depth` rows.
    let (pp_trunc, pp_trunc_fills) = model
        .bench_cpu_reps_traced(
            &w,
            4,
            0,
            depth,
            None,
            reps,
            BenchDepth::new(model.config(), depth, None),
        )
        .unwrap();
    let (pp_refill, pp_refill_fills) = model
        .bench_cpu_reps_traced(&w, 4, 0, depth, None, reps, BenchDepth::refill(depth))
        .unwrap();
    assert_eq!(pp_trunc_fills, 1);
    assert_eq!(pp_refill_fills, reps + 1);
    for r in 0..reps {
        assert_eq!(pp_trunc[r].1.n_cached, depth);
        assert_eq!(pp_trunc[r].1.n_prompt, pp_refill[r].1.n_prompt);
        assert_eq!(pp_trunc[r].1.n_gen, 0);
    }
}

/// A model's CPU generations share one backend and one set of bound weights: the second
/// generation runs on the resident the first left (the slot is empty while it runs, and no
/// new resident was opened), binds nothing, and produces exactly the first one's tokens (which
/// came off a fresh resident, as every generation did before).
#[test]
fn cpu_generations_reuse_the_models_bound_weights() {
    let tmp = llama_cpu_gguf("cpu-resident-reuse", Q35_VOCAB);
    let model = load_cpu(&tmp, |_| {});
    let prompt = &resident_prompts(Q35_VOCAB)[0];
    assert!(model.with_cpu_resident(|r, _| r.is_none()));
    let first = model.generate_cpu_ids(prompt, 8, |_| {}).expect("first");
    let (w1, opened) = model.with_cpu_resident(|r, n| {
        (
            r.and_then(|r| r.weights_ptr()).expect("a bound resident"),
            n,
        )
    });
    let mut seen = None;
    let second = model
        .generate_cpu_ids(prompt, 8, |_| slot_at_first_token(&model, &mut seen))
        .expect("second");
    assert_eq!(
        seen,
        Some((true, opened)),
        "the second generation did not run on the model's resident"
    );
    let w2 = model.with_cpu_resident(|r, _| r.and_then(|r| r.weights_ptr()));
    assert_eq!(w2, Some(w1), "the second generation bound its own weights");
    assert_eq!(second, first);
    assert_eq!(first.len(), 8, "a stop this early leaves little to compare");
}

/// The paged store (`paging.dram`) outlives a generation with the weights: the second
/// generation is served by the store the first filled (its hits rise while the bytes read
/// from the file stay where the first left them), and both match the mapped path token for
/// token.
#[test]
fn cpu_paged_store_outlives_a_generation() {
    let tmp = llama_cpu_gguf("cpu-resident-paged", PAGED_VOCAB);
    let mapped = load_cpu(&tmp, |_| {});
    let paged = load_cpu(&tmp, |c| {
        c.paging.dram = Some(infr_core::SizeSpec::Bytes(8 << 20));
    });
    let prompt = &resident_prompts(PAGED_VOCAB)[0];
    let want = mapped.generate_cpu_ids(prompt, 8, |_| {}).expect("mapped");
    let counts = || {
        paged
            .with_cpu_resident(|r, _| r.and_then(|r| r.paged_counts()))
            .expect("a paged store on the resident")
    };
    let first = paged.generate_cpu_ids(prompt, 8, |_| {}).expect("first");
    let (hits1, read1) = counts();
    assert!(read1 > 0, "nothing was paged in, so nothing here is tested");
    let second = paged.generate_cpu_ids(prompt, 8, |_| {}).expect("second");
    let (hits2, read2) = counts();
    assert!(
        hits2 > hits1,
        "the second generation was not served by the first one's store ({hits1} -> {hits2})"
    );
    assert_eq!(
        read2, read1,
        "the second generation re-read weights the store held"
    );
    assert_eq!(first, want);
    assert_eq!(second, want);
}

/// A generation that starts while another has the model's resident out opens its own and
/// never puts it back, even when it finishes first: the model keeps its own resident (and its
/// paged store), not one sized while that resident was still allocated.
#[test]
fn an_overflow_cpu_resident_never_replaces_the_models_own() {
    let tmp = llama_cpu_gguf("cpu-resident-overflow", PAGED_VOCAB);
    let model = load_cpu(&tmp, |c| {
        c.paging.dram = Some(infr_core::SizeSpec::Bytes(8 << 20));
    });
    let prompts = resident_prompts(PAGED_VOCAB);
    let serial: Vec<Vec<u32>> = prompts[..2]
        .iter()
        .map(|p| model.generate_cpu_ids(p, 8, |_| {}).expect("serial"))
        .collect();
    let (own, opened) =
        model.with_cpu_resident(|r, n| (r.and_then(|r| r.store_ptr()).expect("a paged store"), n));
    let (a, b, seen) = overlapped(&model, &prompts[0], &prompts[1]);
    assert_eq!(
        seen,
        (true, opened + 1),
        "the inner generation did not run beside the outer one on a resident of its own"
    );
    assert_eq!(
        model.with_cpu_resident(|r, _| r.and_then(|r| r.store_ptr())),
        Some(own),
        "the overflow generation's resident replaced the model's own"
    );
    assert_eq!([a, b], [serial[0].clone(), serial[1].clone()]);
}

/// Generations running at the same time on one model each get a resident to themselves (the
/// one the model keeps, or one opened for the call), so their tokens are the serial ones. The
/// overlap is forced: the inner generation runs wholly inside the outer one's first token,
/// and sees the model's resident out and one more resident opened.
#[test]
fn concurrent_cpu_generations_match_serial_ones() {
    let tmp = llama_cpu_gguf("cpu-resident-concurrent", Q35_VOCAB);
    let model = load_cpu(&tmp, |_| {});
    let prompts = resident_prompts(Q35_VOCAB);
    let serial: Vec<Vec<u32>> = prompts
        .iter()
        .map(|p| model.generate_cpu_ids(p, 8, |_| {}).expect("serial"))
        .collect();
    for (i, pair) in prompts.chunks(2).enumerate() {
        let opened = model.with_cpu_resident(|_, n| n);
        let (a, b, seen) = overlapped(&model, &pair[0], &pair[1]);
        assert_eq!(
            seen,
            (true, opened + 1),
            "the inner generation did not open a resident of its own"
        );
        assert_eq!([a, b], [serial[2 * i].clone(), serial[2 * i + 1].clone()]);
    }
    assert!(model.with_cpu_resident(|r, _| r.is_some_and(|r| r.is_bound())));
}

/// The CPU chat names the longest prompt a generation takes, so serve can refuse a longer one
/// before it is queued: that length is accepted and one more overflows.
#[test]
fn the_cpu_chats_prompt_limit_is_the_one_a_generation_enforces() {
    use crate::chat::ChatModel as _;
    let tmp = llama_cpu_gguf("cpu-chat-limit", Q35_VOCAB);
    let ctx = 24;
    let model = load_cpu(&tmp, |ec| {
        ec.device.ctx = Some(infr_core::SizeSpec::Bytes(ctx as u64));
    });
    let chat = crate::chat::CpuDenseChat::new(model);
    assert_eq!(chat.max_prompt_tokens(), Some(ctx - 1));
    let prompt: Vec<u32> = (0..ctx as u32).map(|i| i % 4).collect();
    let model = chat.render_model();
    model
        .generate_cpu_ids(&prompt[..ctx - 1], 4, |_| {})
        .expect("the longest prompt");
    let err = model
        .generate_cpu_ids(&prompt, 4, |_| {})
        .expect_err("one token more");
    assert!(err.is::<crate::ContextOverflow>(), "{err}");
}
