//! The CPU chat's kept slots: what a turn prefills, and that it answers as a full prefill does.
use super::EngineConfig;
use super::bench_depth::v4_gguf;
use super::bound::{PAGED_VOCAB, llama_cpu_gguf, llama_vocab_model, load_cpu};
use super::harness::{
    Q35_NE, Q35_VOCAB, bits, gemma3_gguf, lfm3_gguf, llama_gguf, qwen35_gguf, with_tokenizer,
};
use crate::GenStats;
use crate::chat::{ChatModel, CpuDenseChat};
use crate::sampling::{RequestCtx, RequestSampling};
use crate::seam::dsv4_emit::dsv4_fixture::IndexerDims;
use crate::seam::dsv4_emit::dsv4_fixture::mla_fixture::{Ds2Dims, mla_model};
use crate::seam::model::CpuSession;
use infr_testkit::gguf::{Fill, Meta, SyntheticModel, TempGguf, TensorSpec};

/// The prefill chunk of these tests: short enough that a window layer's ring holds 64 rows,
/// fewer than the slots below grow to.
const UBATCH: usize = 16;

fn edit(ec: &mut EngineConfig) {
    ec.device.ubatch = Some(UBATCH);
    // Every reply runs to its budget, so each test knows how many tokens a slot holds.
    ec.sampling.ignore_eos = true;
}

fn load_with(
    tag: &str,
    mut model: SyntheticModel,
    also: impl FnOnce(&mut EngineConfig),
) -> crate::SeamModel {
    if !model.meta.iter().any(|(k, _)| k == "tokenizer.ggml.model") {
        with_tokenizer(&mut model, Q35_VOCAB);
    }
    load_cpu(&TempGguf::write(tag, &model), |ec| {
        edit(ec);
        also(ec);
    })
}

fn load(tag: &str, model: SyntheticModel) -> crate::SeamModel {
    load_with(tag, model, |_| {})
}

/// `n` ids below the synthetic vocabulary's EOS. Conversations of different `seed`s below 15
/// differ from their first token on.
fn conv(seed: u32, n: usize) -> Vec<u32> {
    (0..n as u32)
        .map(|i| (seed + i * 7 + i / 5) % (Q35_VOCAB as u32 - 1))
        .collect()
}

/// `prompt`, the reply to it and `more` new tokens: the prompt of the turn after.
fn next_prompt(prompt: &[u32], reply: &[u32], more: usize) -> Vec<u32> {
    let mut next = [prompt, reply].concat();
    next.extend((0..more as u32).map(|i| (i * 3 + 2) % (Q35_VOCAB as u32 - 1)));
    next
}

fn turn(
    model: &crate::SeamModel,
    session: &mut CpuSession,
    prompt: &[u32],
    max_new: usize,
    req: Option<&RequestCtx>,
) -> (Vec<u32>, GenStats) {
    model
        .generate_cpu_session_ids(session, prompt, max_new, None, req, |_| {})
        .expect("synthetic turn")
}

/// A turn with the log probabilities of every step's token and its closest rivals.
fn scored_turn(
    model: &crate::SeamModel,
    session: &mut CpuSession,
    prompt: &[u32],
    max_new: usize,
) -> (Vec<u32>, GenStats, Vec<String>) {
    let req = RequestCtx::new(RequestSampling {
        logprobs: Some(4),
        ..Default::default()
    });
    let mut scores = Vec::new();
    let (got, stats) = model
        .generate_cpu_session_ids(session, prompt, max_new, None, Some(&req), |_| {
            // `Debug` prints a float so that it reads back to the same bits.
            scores.extend(req.take_logprobs().iter().map(|lp| format!("{lp:?}")));
        })
        .expect("synthetic turn");
    assert_eq!(scores.len(), got.len());
    (got, stats, scores)
}

/// Run a turn in `session` and the same prompt on a fresh one, which prefills all of it: the
/// tokens, every step's scores and the last logits must be the same bits. Returns the kept turn's
/// counts.
fn like_a_fresh_prefill(
    model: &crate::SeamModel,
    session: &mut CpuSession,
    prompt: &[u32],
    max_new: usize,
) -> (Vec<u32>, GenStats) {
    let (got, stats, scores) = scored_turn(model, session, prompt, max_new);
    let mut fresh = CpuSession::default();
    let (want, full, full_scores) = scored_turn(model, &mut fresh, prompt, max_new);
    assert_eq!((full.n_cached, full.n_prompt), (0, prompt.len()));
    assert_eq!(got, want, "tokens");
    assert_eq!(scores, full_scores, "scores");
    assert_eq!(
        bits(&session.last_logits(model)),
        bits(&fresh.last_logits(model)),
        "logits"
    );
    assert_eq!(stats.n_prompt + stats.n_cached, prompt.len());
    (got, stats)
}

/// Every kind of state a slot holds: a dense KV cache, a sliding-window one, and recurrent
/// states without and with a window layer.
fn state_kinds() -> [(&'static str, SyntheticModel); 4] {
    [
        ("dense", llama_gguf("llama", None)),
        ("window", gemma3_gguf()),
        ("recurrent", qwen35_gguf(true)),
        ("recurrent-window", lfm3_gguf()),
    ]
}

#[test]
fn a_turn_that_extends_the_last_prefills_only_what_is_new() {
    for (name, gguf) in state_kinds() {
        let model = load(&format!("cpu-session-extend-{name}"), gguf);
        let mut session = CpuSession::default();
        // Both turns fit the slot the first one allocates.
        let first = conv(1, 12);
        let (reply, stats) = like_a_fresh_prefill(&model, &mut session, &first, 4);
        assert_eq!((stats.n_cached, stats.n_prompt), (0, 12), "{name}");
        let slot = session.slots()[0].expect("a slot");
        let second = next_prompt(&first, &reply, 4);
        let (_, stats) = like_a_fresh_prefill(&model, &mut session, &second, 4);
        // The slot holds the prompt and every reply token that was fed back.
        assert_eq!(stats.n_cached, 12 + reply.len() - 1, "{name}");
        assert_eq!(session.slots().len(), 1, "{name}");
        assert_eq!(
            session.slots()[0].expect("a slot").0,
            slot.0,
            "{name}: grew"
        );
    }
}

/// A first turn of `first` prompt tokens, then turns that each add only the reply to the one
/// before, so they read what the slot kept. `turns` are each one's reply budget and the context
/// its slot must then have: the budget is what makes the slot grow.
fn grows(name: &str, gguf: SyntheticModel, first: usize, turns: &[(usize, usize)]) {
    grows_on(
        load(&format!("cpu-session-grow-{name}"), gguf),
        name,
        first,
        turns,
    );
}

/// [`grows`] on a model already loaded.
fn grows_on(model: crate::SeamModel, name: &str, first: usize, turns: &[(usize, usize)]) {
    let mut session = CpuSession::default();
    let mut prompt = conv(2, first);
    let mut held = 0;
    for (i, &(max_new, ctx)) in turns.iter().enumerate() {
        let (reply, stats) = like_a_fresh_prefill(&model, &mut session, &prompt, max_new);
        assert_eq!(stats.n_cached, held, "{name} turn {i}: reused rows");
        assert_eq!(
            session.slots()[0].expect("a slot").0,
            ctx,
            "{name} turn {i}: slot context"
        );
        held = prompt.len() + reply.len() - 1;
        prompt.extend(reply);
    }
}

#[test]
fn a_slot_grows_with_its_conversation_and_keeps_what_it_holds() {
    // The window models' ring holds 64 rows. The first growth is from a slot smaller than the
    // ring. The third turn leaves 66 positions written, so the last growth carries a wrapped
    // ring, and the turn after it attends across the ring's end.
    for (name, gguf) in state_kinds() {
        if name != "recurrent" {
            grows(name, gguf, 10, &[(4, 16), (42, 64), (11, 128), (80, 256)]);
        }
    }
    // qwen35's synthetic context is 64.
    grows(
        "recurrent",
        qwen35_gguf(true),
        6,
        &[(4, 16), (15, 32), (20, 64)],
    );
}

#[test]
fn a_compressed_models_slot_grows_past_its_blocks() {
    grows("v4", v4_gguf(), 100, &[(4, 128), (60, 256), (150, 512)]);
}

/// [`llama_gguf`]'s `llama` with heads of 128 elements, so a cache row is whole blocks of every
/// format, a TurboQuant group among them.
fn wide_head_llama() -> SyntheticModel {
    const HEAD: usize = 128;
    let mut model = llama_gguf("llama", None);
    for t in &mut model.tensors {
        let shape = match t.name.as_str() {
            "blk.0.attn_q.weight" | "blk.0.attn_k.weight" | "blk.0.attn_v.weight" => {
                vec![Q35_NE, 2 * HEAD]
            }
            "blk.0.attn_output.weight" => vec![2 * HEAD, Q35_NE],
            _ => continue,
        };
        *t = TensorSpec::new(t.name.clone(), shape, Fill::Rand(0.25));
    }
    for (k, v) in &mut model.meta {
        if k == "llama.rope.dimension_count" {
            *v = Meta::U32(HEAD as u32);
        }
    }
    for key in ["key_length", "value_length"] {
        model
            .meta
            .push((format!("llama.attention.{key}"), Meta::U32(HEAD as u32)));
    }
    model
}

#[test]
fn a_cache_of_any_format_grows_with_its_conversation() {
    use infr_core::DType;
    let dense = [
        DType::Turbo2,
        DType::Turbo3,
        DType::Turbo4,
        DType::Q8_0,
        DType::Q4_0,
        DType::Q4_1,
        DType::Q5_0,
        DType::Q5_1,
        DType::Iq4Nl,
        DType::Bf16,
        DType::F32,
    ]
    .map(|fmt| (fmt, "dense", wide_head_llama()));
    // And one block format under a ring.
    let window = (DType::Q8_0, "window", gemma3_gguf());
    for (fmt, kind, gguf) in dense.into_iter().chain([window]) {
        let name = format!("{kind}-{fmt:?}");
        let model = load_with(&format!("cpu-session-grow-{name}"), gguf, |ec| {
            ec.kv.type_k = Some(fmt);
            ec.kv.type_v = Some(fmt);
        });
        assert_eq!(
            crate::seam::kv_session_fmts(model.config(), model.engine_cfg(), "cpu").unwrap(),
            (fmt, fmt),
            "{name}"
        );
        grows_on(model, &name, 10, &[(4, 16), (42, 64), (11, 128), (80, 256)]);
    }
}

/// MLA layers cache one compressed row per token. V3.2 adds its indexer's cache on the V side,
/// which picks the `top_k` rows attention reads.
#[test]
fn an_mla_slot_grows_with_its_indexer_cache() {
    let dims = Ds2Dims {
        n_layer: 2,
        n_layer_nextn: 0,
        rms_eps: 1e-5,
        n_dense_lead: 1,
        n_embd: 64,
        n_head: 2,
        n_ff: 64,
        vocab: Q35_VOCAB,
        q_lora_rank: 32,
        kv_lora_rank: 32,
        qk_rope_dim: 16,
        key_length_mla: 64,
        value_length_mla: 48,
        n_expert: 4,
        n_used: 2,
        n_ff_exp: 32,
        n_expert_shared: 1,
        n_groups: 1,
        n_groups_used: 1,
        exp_probs_b: None,
    };
    let indexer = IndexerDims {
        n_head: 4,
        head_size: 24,
        top_k: 5,
    };
    let first = 10;
    let turns = [(4, 16), (42, 64), (11, 128), (80, 256)];
    for (name, arch, indexer) in [
        ("mla", crate::arch::DEEPSEEK2, None),
        ("mla-indexer", crate::arch::DEEPSEEK32, Some(&indexer)),
    ] {
        let model = load(
            &format!("cpu-session-grow-{name}"),
            mla_model(arch, &dims, indexer),
        );
        if let Some(indexer) = indexer {
            assert_eq!(model.config().indexer_top_k, indexer.top_k);
            // Fewer than any turn holds, so the indexer's rows decide what is attended.
            assert!(indexer.top_k < first);
        }
        grows_on(model, name, first, &turns);
    }
}

/// A cancelled prefill leaves the slot recording fewer tokens than it has written: a ring that
/// wrapped under it no longer holds the recorded ones' window, also once the slot has grown.
#[test]
fn a_grown_slot_remembers_how_far_it_was_written() {
    let model = load("cpu-session-grow-written", gemma3_gguf());
    let mut session = CpuSession::default();
    let first = conv(2, 40);
    let (reply, _) = turn(&model, &mut session, &first, 4, None);
    let second = next_prompt(&first, &reply, 66);
    assert_eq!(second.len(), 110);
    let req = RequestCtx::new(RequestSampling::default()).abort_at_poll(4);
    model
        .generate_cpu_session_ids(&mut session, &second, 4, None, Some(&req), |_| {})
        .expect_err("the prefill was cancelled");
    assert_eq!(session.slots()[0], Some((128, 43)));
    let third = next_prompt(&first, &reply, 90);
    let (_, stats) = like_a_fresh_prefill(&model, &mut session, &third, 4);
    assert_eq!(session.slots()[0].expect("a slot").0, 256);
    assert_eq!(stats.n_cached, 0);
}

#[test]
fn an_edited_message_falls_back_to_the_shared_prefix() {
    for (name, gguf) in state_kinds() {
        let recurrent = name.starts_with("recurrent");
        let model = load_with(&format!("cpu-session-edit-{name}"), gguf, |ec| {
            ec.kv.slots = 1;
        });
        let mut session = CpuSession::default();
        let first = conv(3, 30);
        turn(&model, &mut session, &first, 4, None);
        let mut edited = first[..11].to_vec();
        edited.extend(conv(9, 15));
        let (_, stats) = like_a_fresh_prefill(&model, &mut session, &edited, 4);
        assert_eq!(stats.n_cached, if recurrent { 0 } else { 11 }, "{name}");
    }
}

#[test]
fn conversations_keep_their_own_slots_and_the_oldest_gives_way() {
    let model = load_with("cpu-session-slots", llama_gguf("llama", None), |ec| {
        ec.kv.slots = 2;
    });
    let mut session = CpuSession::default();
    let (a, b, c) = (conv(1, 20), conv(5, 20), conv(9, 20));
    let (reply_a, _) = turn(&model, &mut session, &a, 4, None);
    let (reply_b, _) = turn(&model, &mut session, &b, 4, None);
    let a2 = next_prompt(&a, &reply_a, 3);
    let b2 = next_prompt(&b, &reply_b, 3);
    assert_eq!(
        like_a_fresh_prefill(&model, &mut session, &a2, 4)
            .1
            .n_cached,
        23
    );
    assert_eq!(
        like_a_fresh_prefill(&model, &mut session, &b2, 4)
            .1
            .n_cached,
        23
    );
    assert_eq!(session.slots().len(), 2);
    // A third takes the slot of the one used longest ago, which is `a`.
    assert_eq!(turn(&model, &mut session, &c, 4, None).1.n_cached, 0);
    assert_eq!(session.slots().len(), 2);
    assert!(turn(&model, &mut session, &b2, 4, None).1.n_cached > 0);
    assert_eq!(turn(&model, &mut session, &a2, 4, None).1.n_cached, 0);
}

/// Another conversation's slot is seeded with the prefix both share, from a source whose context
/// (and so ring) differs, unless that ring has recycled those rows.
#[test]
fn a_shared_prefix_is_copied_only_from_a_ring_that_still_holds_it() {
    for (first_len, shared) in [(40, 18), (70, 0)] {
        let model = load(&format!("cpu-session-seed-{first_len}"), gemma3_gguf());
        let mut session = CpuSession::default();
        let a = conv(4, first_len);
        turn(&model, &mut session, &a, 4, None);
        let mut b = a[..18].to_vec();
        b.extend([0, 0]);
        let (_, stats) = like_a_fresh_prefill(&model, &mut session, &b, 4);
        assert_eq!(stats.n_cached, shared, "first turn of {first_len}");
        assert_eq!(session.slots().len(), 2);
        assert!(session.slots()[1].expect("the new slot").0 < 64);
    }
}

std::thread_local! {
    /// The host memory [`scripted`] answers with, and how many calls before it does that answer
    /// none.
    static HOST: std::cell::Cell<(u64, usize)> = const { std::cell::Cell::new((0, 0)) };
}

fn scripted() -> Option<u64> {
    let (bytes, denials) = HOST.get();
    if denials > 0 {
        HOST.set((bytes, denials - 1));
        return Some(0);
    }
    Some(bytes)
}

/// A session on a host with `bytes` free.
fn on_host(bytes: u64) -> CpuSession {
    HOST.set((bytes, 0));
    CpuSession::on_host(scripted)
}

/// Plenty for any synthetic cache.
const PLENTY: u64 = 1 << 36;

#[test]
fn with_no_free_memory_no_second_slot_opens() {
    let model = load("cpu-session-full", llama_gguf("llama", None));
    let mut session = on_host(0);
    let (a, b) = (conv(1, 20), conv(5, 20));
    let (reply_a, _) = turn(&model, &mut session, &a, 4, None);
    assert_eq!(turn(&model, &mut session, &b, 4, None).1.n_cached, 0);
    assert_eq!(session.slots().len(), 1);
    let a2 = next_prompt(&a, &reply_a, 3);
    assert_eq!(
        like_a_fresh_prefill(&model, &mut session, &a2, 4)
            .1
            .n_cached,
        0
    );
}

#[test]
fn with_no_room_to_grow_a_slot_is_allocated_anew_at_what_it_needs() {
    for (name, gguf) in state_kinds() {
        let model = load(&format!("cpu-session-nogrow-{name}"), gguf);
        let mut session = on_host(0);
        let first = conv(2, 6);
        let (reply, _) = turn(&model, &mut session, &first, 4, None);
        // Nothing is rounded up on a full host.
        assert_eq!(session.slots()[0].expect("a slot").0, 11, "{name}");
        let second = next_prompt(&first, &reply, 20);
        let (_, stats) = like_a_fresh_prefill(&model, &mut session, &second, 4);
        assert_eq!(stats.n_cached, 0, "{name}");
        assert_eq!(session.slots()[0].expect("a slot").0, second.len() + 5);
    }
}

/// A host that holds the rows needed but not their power of two gets exactly the rows needed.
#[test]
fn a_slot_is_rounded_up_only_where_the_host_holds_it() {
    let model = load("cpu-session-tight", llama_gguf("llama", None));
    let need = crate::seam::host_tier::cpu_kv_bytes(model.config(), model.engine_cfg(), 40 + 5);
    // Below twice the headroom floor, the floor is what is left alone.
    let mut session = on_host((1 << 30) + need);
    turn(&model, &mut session, &conv(1, 40), 4, None);
    assert_eq!(session.slots()[0].expect("a slot").0, 45);
}

#[test]
fn another_conversation_is_dropped_to_make_room_for_growth() {
    let model = load("cpu-session-evict", llama_gguf("llama", None));
    let mut session = on_host(PLENTY);
    let (a, b) = (conv(1, 6), conv(5, 6));
    turn(&model, &mut session, &a, 4, None);
    let (reply_b, _) = turn(&model, &mut session, &b, 4, None);
    assert_eq!(session.slots().iter().flatten().count(), 2);
    // Full until one slot has gone.
    HOST.set((PLENTY, 1));
    let b2 = next_prompt(&b, &reply_b, 20);
    let (_, stats) = like_a_fresh_prefill(&model, &mut session, &b2, 4);
    assert_eq!(stats.n_cached, 6 + 4 - 1, "the grown slot kept its rows");
    assert_eq!(session.slots().iter().flatten().count(), 1);
}

/// The bytes of a KV cache of `ctx` tokens of `model`, with its window layers ringed.
fn cache_bytes(model: &crate::SeamModel, ctx: usize) -> u64 {
    let (k, v) =
        crate::seam::kv_session_fmts(model.config(), model.engine_cfg(), "cpu").expect("formats");
    crate::seam::kv_init_bytes(
        model.config(),
        ctx,
        crate::seam::kv_ring_for(model.config(), model.engine_cfg(), k, v),
        UBATCH,
        infr_core::backend::KvRowAlign::NONE,
        k,
        v,
    )
}

/// The free memory of a host that spares `bytes` for caches: below twice the headroom floor, the
/// floor is what is left alone.
fn sparing(bytes: u64) -> u64 {
    (1 << 30) + bytes
}

/// Allocating a cache takes no memory the host reports until its rows are written, so what a
/// slot holds and has not written counts against what the host still has.
#[test]
fn what_a_slot_has_reserved_and_not_written_is_not_free_for_another() {
    let model = load("cpu-session-reserved", llama_gguf("llama", None));
    // Room for one cache of 256 tokens, on a host whose figure never moves. A second slot
    // opens beside a small first one, and beside a large one that was written, not beside a
    // large one that was only allocated.
    for (first_reply, stopped, slots) in [(200, true, 1), (200, false, 2), (4, true, 2)] {
        let mut session = on_host(sparing(cache_bytes(&model, 256)));
        let req = RequestCtx::new(RequestSampling::default());
        model
            .generate_cpu_session_ids(
                &mut session,
                &conv(1, 20),
                first_reply,
                None,
                Some(&req),
                |_| {
                    if stopped {
                        req.abort();
                    }
                },
            )
            .expect("the first turn");
        turn(&model, &mut session, &conv(5, 20), 4, None);
        assert_eq!(
            session.slots().iter().flatten().count(),
            slots,
            "first reply budget {first_reply}, stopped {stopped}"
        );
    }
}

/// A growth frees the cache it replaces, so what that one has not written is not spoken for: it
/// is not a reason to drop another conversation.
#[test]
fn growing_a_slot_does_not_drop_another_for_the_rows_it_frees() {
    let model = load_with(
        "cpu-session-replaced-evict",
        llama_gguf("llama", None),
        |ec| {
            ec.kv.slots = 2;
        },
    );
    let mut session = on_host(sparing(cache_bytes(&model, 256)));
    turn(&model, &mut session, &conv(1, 123), 4, None);
    turn(&model, &mut session, &conv(5, 20), 4, None);
    assert_eq!(session.slots(), [Some((128, 126)), Some((32, 23))]);
    // Shares nothing with either, and takes the slot used longest ago, which is reset.
    turn(&model, &mut session, &conv(9, 140), 4, None);
    assert_eq!(session.slots(), [Some((145, 143)), Some((32, 23))]);
}

#[test]
fn a_growing_slot_is_rounded_up_beside_the_rows_it_frees() {
    let model = load("cpu-session-replaced-round", llama_gguf("llama", None));
    let mut session = on_host(sparing(cache_bytes(&model, 256)));
    let first = conv(2, 57);
    let req = RequestCtx::new(RequestSampling::default());
    let mut reply = Vec::new();
    model
        .generate_cpu_session_ids(&mut session, &first, 64, None, Some(&req), |id| {
            reply.push(id);
            if reply.len() == 4 {
                req.abort();
            }
        })
        .expect("a stopped turn");
    assert_eq!(session.slots(), [Some((128, 60))]);
    let second = next_prompt(&first, &reply, 80);
    assert_eq!(second.len(), 141);
    let (_, stats) = like_a_fresh_prefill(&model, &mut session, &second, 4);
    assert_eq!(stats.n_cached, 60);
    assert_eq!(session.slots()[0].expect("a slot").0, 256);
}

/// A ring holds far fewer rows than its slot's context, and is priced at what it holds.
#[test]
fn a_window_models_cache_is_priced_with_its_ring() {
    let model = load("cpu-session-ring-price", gemma3_gguf());
    let mut session = on_host(sparing(cache_bytes(&model, 256)));
    turn(&model, &mut session, &conv(1, 195), 4, None);
    assert_eq!(session.slots()[0].expect("a slot").0, 256);
}

/// A paged weight arena is allocated before anything is read into it.
#[test]
fn what_a_weight_arena_has_not_read_is_not_free_for_a_cache() {
    // One slot, which the output head fills on the first forward.
    let arena = infr_cpu::paged::MIN_PAGED_BYTES as u64;
    let model = load_cpu(&llama_cpu_gguf("cpu-session-arena", PAGED_VOCAB), |ec| {
        edit(ec);
        ec.paging.dram = Some(infr_core::SizeSpec::Bytes(arena));
    });
    let mut session = on_host(sparing(arena / 2 + cache_bytes(&model, 64)));
    turn(&model, &mut session, &conv(1, 40), 4, None);
    assert_eq!(
        session.slots()[0].expect("a slot").0,
        45,
        "rounded up into the unread arena"
    );
    // Read now, and counted as used by the host: the same figure leaves room.
    turn(&model, &mut session, &conv(5, 40), 4, None);
    assert_eq!(session.slots().iter().flatten().count(), 2);
}

/// A host that cannot say what is free gets one slot, sized as a one-shot would size it.
#[test]
fn without_a_memory_figure_one_slot_grows_to_what_each_request_needs() {
    let model = load("cpu-session-no-probe", llama_gguf("llama", None));
    let mut session = CpuSession::on_host(|| None);
    let first = conv(2, 6);
    let (reply, _) = turn(&model, &mut session, &first, 4, None);
    assert_eq!(session.slots()[0].expect("a slot").0, 11);
    let second = next_prompt(&first, &reply, 20);
    let (_, stats) = like_a_fresh_prefill(&model, &mut session, &second, 4);
    assert_eq!(stats.n_cached, 6 + 4 - 1);
    assert_eq!(session.slots()[0].expect("a slot").0, second.len() + 5);
    turn(&model, &mut session, &conv(9, 6), 4, None);
    assert_eq!(session.slots().len(), 1);
}

#[test]
fn a_key_never_reuses_anothers_prefix_also_after_growth() {
    let model = load("cpu-session-tenants", llama_gguf("llama", None));
    let key = |k| RequestCtx::new(RequestSampling::default()).with_tenant(Some(k));
    let (one, two) = (key(1), key(2));
    let mut session = CpuSession::default();
    let first = conv(1, 20);
    let (reply, _) = turn(&model, &mut session, &first, 4, Some(&one));
    let longer = next_prompt(&first, &reply, 40);
    assert_eq!(
        turn(&model, &mut session, &longer, 4, Some(&one))
            .1
            .n_cached,
        23
    );
    let (got, stats) = turn(&model, &mut session, &longer, 4, Some(&two));
    assert_eq!(stats.n_cached, 0, "another key's slot was reused");
    let want = turn(&model, &mut CpuSession::default(), &longer, 4, None).0;
    assert_eq!(got, want);
    // And with one slot, which the other key must take over.
    let model = load_with("cpu-session-tenant-one", llama_gguf("llama", None), |ec| {
        ec.kv.slots = 1;
    });
    let mut session = CpuSession::default();
    turn(&model, &mut session, &first, 4, Some(&one));
    assert_eq!(
        turn(&model, &mut session, &longer, 4, Some(&two))
            .1
            .n_cached,
        0
    );
}

/// A vocabulary of the byte-level tokenizer's tokens and an EOS, which a grammar can spell text
/// in.
const BYTE_VOCAB: usize = 257;

fn byte_model(tag: &str, also: impl FnOnce(&mut EngineConfig)) -> crate::SeamModel {
    let mut model = llama_vocab_model(BYTE_VOCAB);
    let mut chars: Vec<char> = (0u8..=255).map(tknz::byte_to_char).collect();
    chars.sort_unstable();
    with_tokenizer(&mut model, BYTE_VOCAB);
    for (k, v) in &mut model.meta {
        if k == "tokenizer.ggml.tokens" {
            *v = Meta::StrArr(
                chars
                    .iter()
                    .map(char::to_string)
                    .chain(["<eos>".to_string()])
                    .collect(),
            );
        }
    }
    load_with(tag, model, also)
}

/// A 4-token constrained grammar over `model`'s tokenizer (each position chooses `a` or `b`,
/// so every token is decoded through the model rather than fast-forwarded in one step).
fn abab(model: &crate::SeamModel) -> crate::grammar::Constraint {
    let env =
        crate::grammar::build_tok_env(model.tokenizer(), BYTE_VOCAB, &[BYTE_VOCAB as u32 - 1])
            .expect("tok env");
    crate::grammar::Constraint::new(
        env,
        mskr::Grammar::lark(
            "start: (\"a\" | \"b\") (\"a\" | \"b\") (\"a\" | \"b\") (\"a\" | \"b\")",
        ),
    )
    .expect("constraint")
}

#[test]
fn a_constrained_reply_and_a_plain_one_share_a_slot() {
    let model = byte_model("cpu-session-constraint", |_| {});
    let mut session = CpuSession::default();
    let first = vec![70u32, 71, 72, 73, 74, 75];
    let mut constraint = abab(&model);
    let (reply, _) = model
        .generate_cpu_session_ids(&mut session, &first, 8, Some(&mut constraint), None, |_| {})
        .expect("constrained turn");
    assert!(!reply.is_empty());
    let mut second = [first.as_slice(), &reply].concat();
    second.extend([80, 81, 82]);
    let (plain, stats) = like_a_fresh_prefill(&model, &mut session, &second, 4);
    assert_eq!(stats.n_cached, first.len() + reply.len() - 1);
    // And a constrained turn after the plain one.
    let mut third = [second.as_slice(), &plain].concat();
    third.extend([90, 91]);
    let run = |session: &mut CpuSession| {
        model
            .generate_cpu_session_ids(session, &third, 8, Some(&mut abab(&model)), None, |_| {})
            .expect("constrained turn")
    };
    let (got, stats) = run(&mut session);
    assert_eq!(stats.n_cached, second.len() + plain.len() - 1);
    assert_eq!(got, run(&mut CpuSession::default()).0);
}

#[test]
fn a_prefill_cancelled_halfway_leaves_a_usable_slot() {
    for (name, gguf) in state_kinds() {
        let model = load(&format!("cpu-session-cancel-{name}"), gguf);
        let mut session = CpuSession::default();
        let first = conv(1, 8);
        let (reply, _) = turn(&model, &mut session, &first, 4, None);
        let second = next_prompt(&first, &reply, 44);
        // One chunk runs, the next is not started.
        let req = RequestCtx::new(RequestSampling::default()).abort_at_poll(1);
        let err = model
            .generate_cpu_session_ids(&mut session, &second, 4, None, Some(&req), |_| {})
            .expect_err("the prefill was cancelled");
        assert!(err.is::<infr_core::RequestCancelled>(), "{name}: {err}");
        like_a_fresh_prefill(&model, &mut session, &second, 4);
    }
}

#[test]
fn a_decode_stopped_halfway_leaves_a_usable_slot() {
    for (name, gguf) in state_kinds() {
        let model = load(&format!("cpu-session-stop-{name}"), gguf);
        let mut session = CpuSession::default();
        let first = conv(1, 8);
        let req = RequestCtx::new(RequestSampling::default());
        let mut reply = Vec::new();
        model
            .generate_cpu_session_ids(&mut session, &first, 8, None, Some(&req), |id| {
                reply.push(id);
                if reply.len() == 3 {
                    req.abort();
                }
            })
            .expect("a stopped turn");
        assert_eq!(reply.len(), 3, "{name}");
        let second = next_prompt(&first, &reply, 5);
        let (_, stats) = like_a_fresh_prefill(&model, &mut session, &second, 4);
        assert_eq!(stats.n_cached, 8 + 2, "{name}");
    }
}

#[test]
fn a_panic_halfway_drops_the_slots_with_the_weights_they_ran_on() {
    let model = load("cpu-session-panic", llama_gguf("llama", None));
    let mut session = CpuSession::default();
    let first = conv(1, 8);
    let (reply, _) = turn(&model, &mut session, &first, 4, None);
    let second = next_prompt(&first, &reply, 5);
    let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        model.generate_cpu_session_ids(&mut session, &second, 4, None, None, |_| {
            panic!("the reply's reader failed")
        })
    }));
    assert!(panicked.is_err());
    let (_, stats) = like_a_fresh_prefill(&model, &mut session, &second, 4);
    assert_eq!(stats.n_cached, 0);
}

#[test]
fn a_generation_beside_the_models_own_resident_takes_no_kept_slot() {
    use std::sync::mpsc::channel;
    let model = load("cpu-session-overflow", llama_gguf("llama", None));
    let mut session = CpuSession::default();
    let first = conv(1, 8);
    let (reply, _) = turn(&model, &mut session, &first, 4, None);
    let second = next_prompt(&first, &reply, 5);
    let (held, held_rx) = channel();
    let (done, done_rx) = channel::<()>();
    std::thread::scope(|s| {
        let model = &model;
        let holder = s.spawn(move || {
            let mut first = true;
            model
                .generate_cpu_ids(&conv(3, 4), 2, |_| {
                    if std::mem::take(&mut first) {
                        held.send(()).unwrap();
                        done_rx.recv().ok();
                    }
                })
                .expect("the holding generation");
        });
        held_rx.recv().unwrap();
        let (_, stats) = turn(model, &mut session, &second, 4, None);
        assert_eq!(stats.n_cached, 0, "a kept slot ran on another resident");
        drop(done);
        holder.join().unwrap();
    });
    // The slot made beside it is not run on the model's own resident either.
    let (_, stats) = like_a_fresh_prefill(&model, &mut session, &second, 4);
    assert_eq!(stats.n_cached, 0);
}

#[test]
fn the_context_a_user_is_told_about_does_not_depend_on_the_slot() {
    let model = load("cpu-session-context", qwen35_gguf(false));
    let mut session = CpuSession::default();
    let first = conv(1, 6);
    let (reply, stats) = turn(&model, &mut session, &first, 4, None);
    assert!(!stats.ctx_full);
    // The reply the context cuts, in a slot first allocated far smaller.
    let second = next_prompt(&first, &reply, 4);
    let (got, stats) = turn(&model, &mut session, &second, 1000, None);
    assert_eq!(got.len(), 64 - second.len() - 1);
    assert!(stats.ctx_full);
    // A prompt that fills the context is refused and takes no slot's tokens with it.
    let held = session.slots();
    let err = model
        .generate_cpu_session_ids(&mut session, &conv(2, 64), 4, None, None, |_| {})
        .expect_err("the context is full");
    let overflow = err
        .downcast_ref::<crate::ContextOverflow>()
        .expect("a ContextOverflow");
    assert_eq!((overflow.prompt, overflow.max_ctx), (64, 64));
    assert_eq!(session.slots(), held);
}

#[test]
fn the_cpu_chat_reuses_its_slot_until_it_is_reset() {
    // One slot, so a prompt that does not continue the last reply still lands in it.
    let model = byte_model("cpu-session-chat", |ec| ec.kv.slots = 1);
    let mut constraint = abab(&model);
    let mut chat = CpuDenseChat::new(model);
    let say = |chat: &mut CpuDenseChat, prompt: &str| {
        chat.generate(prompt, 4, None, &mut |_| {})
            .expect("chat turn")
    };
    assert_eq!(say(&mut chat, "hello").n_cached, 0);
    assert_eq!(say(&mut chat, "hello there").n_cached, 5);
    let constrained = chat
        .generate_constrained("hello there, you", 8, &mut constraint, None, &mut |_| {})
        .expect("constrained chat turn");
    assert_eq!(constrained.n_cached, 11);
    chat.reset_kv();
    assert_eq!(say(&mut chat, "hello there, you").n_cached, 0);
}
