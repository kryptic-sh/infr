//! ERNIE 4.5, dense and MoE, resident and paged.

use super::*;

// ─── ERNIE 4.5 dense (the llama block, SentencePiece vocabulary) ─────────────────

/// infr's SentencePiece tokenizer on the ERNIE 4.5 vocabulary gives the ids llama.cpp gives:
/// `llama-tokenize -f <file> --ids --no-bos --no-escape` (special tokens parsed, its default) on
/// each string, with llama.cpp `5676dfbe0`. Covers the space prefix and whitespace runs, CJK,
/// accented Latin, Japanese, Korean, an emoji the vocabulary holds whole (`▁🙂`), byte fallback
/// (the skin-tone modifier after `👍` and the ZWJ family `👨‍👩‍👧` have no piece, so they encode
/// as `<0x..>` byte tokens around the ZWJ piece), and the CONTROL tokens the chat template and the
/// multimodal vocabulary use, which must encode atomically.
#[test]
#[ignore = "needs ERNIE-4.5-0.3B-PT in the HF cache"]
fn ernie4_5_tokenizes_as_llama_cpp() {
    let path = need_model!(ernie4_5_03b(), "ERNIE-4.5-0.3B-PT");
    let mut _tlk = test_serial_lock();
    let model = model_default(&path);
    let cases: &[(&str, &[u32])] = &[
        ("Hello world", &[30802, 3135]),
        (
            "  leading spaces,   inner   runs\tand\ttabs\n\nnewlines\n",
            &[
                269, 8143, 15075, 93938, 269, 10411, 269, 11105, 22, 417, 22, 10066, 23, 23, 1158,
                6219, 23,
            ],
        ),
        (
            "北京是中国的首都，它的历史悠久。",
            &[42854, 93986, 14740, 37102, 93956, 6806, 3731, 57960, 93977],
        ),
        (
            "Ünïcödé café naïve — 日本語のテキスト 한국어 🙂",
            &[
                72245, 95964, 93930, 13299, 94039, 89043, 1013, 95964, 698, 2020, 63795, 97290,
                94867, 68598, 67026, 96553, 80529,
            ],
        ),
        (
            "ok 👍🏽 family 👨\u{200d}👩\u{200d}👧!",
            &[
                3098, 93919, 99877, 253, 172, 156, 202, 3982, 93919, 253, 172, 158, 181, 96395,
                253, 172, 158, 182, 96395, 253, 172, 158, 180, 94018,
            ],
        ),
        (
            "<|begin_of_sentence|>User: hi there\nAssistant: ok<|end_of_sentence|></s>",
            &[
                100273, 8933, 93963, 6956, 883, 23, 92267, 93963, 3098, 100272, 2,
            ],
        ),
        (
            "x<mask:1>y <|LOC_5|> 2024-11-13 3.14159",
            &[
                843, 100274, 398, 93919, 100302, 269, 5, 3, 5, 7, 93942, 4, 4, 93942, 4, 6, 93919,
                6, 93937, 4, 7, 4, 8, 12,
            ],
        ),
    ];
    for (text, want) in cases {
        assert_eq!(
            model.encode(text).expect("encode"),
            *want,
            "infr and llama.cpp tokenize {text:?} differently"
        );
    }
}

// Captured + verified coherent on Windows: "The capital of France is **Paris**." (the model ends
// the turn there) and an ocean paragraph ("The ocean is a vast, dynamic body of water …"). How
// infr's greedy output compares with llama.cpp's is in the retired ERNIE 4.5 plan in git history. The rendered
// prompt opens with the template's `<|begin_of_sentence|>` and no `<s>`, as the reference's
// input does; llama.cpp adds an `<s>` for this file and answers differently
// (docs/backlog/chat-bos-policy.md). Re-blessed 2026-11-18 for the int8 activation split
// (`docs/internals/cpu-activations.md`): the ocean case's second line changed ("a vast, dynamic
// body of water" became "a vast, vast body of saltwater"); identical natively on Windows and under
// WSL.
const ERNIE4_5_GOLDEN: &[(&str, usize, u64)] = &[
    ("The capital of France is", 32, 0xfd644a0cebde4e73),
    (
        "Write a short paragraph about the ocean.",
        32,
        0xc89d65e468805b5b,
    ),
];

/// CPU-only: ERNIE 4.5 0.3B golden-hash lock — the llama graph with `attention.key_length` heads
/// wider than `n_embd / n_head`.
#[test]
#[ignore = "needs ERNIE-4.5-0.3B-PT in the HF cache"]
fn cpu_golden_ernie4_5() {
    let path = need_model!(ernie4_5_03b(), "ERNIE-4.5-0.3B-PT");
    let mut _tlk = test_serial_lock();
    let model = model_default(&path);
    check_golden(&model, ERNIE4_5_GOLDEN);
}

// Captured + verified coherent: a one-paragraph answer that Paris is the capital, and the numbers
// one to twenty spelled out. The same hashes came out on Windows and on Linux (WSL). On both
// prompts infr's CPU greedy ids equal llama.cpp's (CPU, same chat-rendered ids) for 48 tokens;
// see the retired ERNIE 4.5 plan in git history.
const ERNIE4_5_MOE_GOLDEN: &[(&str, usize, u64)] = &[
    (
        "What is the capital of France? Answer in one paragraph.",
        32,
        0x2bdcaa6640a6c155,
    ),
    ("Count from one to twenty in words.", 32, 0x181422562a27a9dd),
];

/// CPU-only: ERNIE 4.5 21B-A3B golden-hash lock — the routed FFN behind one leading dense layer,
/// the softmax router with its `exp_probs_b` selection bias, and the ungated shared expert.
#[test]
#[ignore = "needs ERNIE-4.5-21B-A3B-PT in the HF cache"]
fn cpu_golden_ernie4_5_moe() {
    let path = need_model!(ernie4_5_21b_a3b(), "ERNIE-4.5-21B-A3B-PT");
    let mut _tlk = test_serial_lock();
    let model = model_default(&path);
    check_golden(&model, ERNIE4_5_MOE_GOLDEN);
}

/// ERNIE 4.5 21B-A3B's prompt prefill through the Vulkan seam against the CPU, in the loose MoE
/// form (`gpu_seam_matches_cpu_qwen35moe`'s doc): six of 64 experts per token is a discrete
/// selection a near tie can flip between the two backends, so the bar is mutual top-5 containment
/// and a cosine floor on the last-row logits rather than equality. The cosine floor sits well
/// under what this pair measures and far above what unrelated rows give
/// (`cpu_prefill_matches_llama_debug_dump`'s table).
#[cfg(not(target_os = "macos"))]
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn gpu_seam_matches_cpu_ernie4_5_moe() {
    let path = need_model!(ernie4_5_21b_a3b(), "ERNIE-4.5-21B-A3B-PT");
    need_resident_room!(path, "ERNIE-4.5-21B-A3B-PT");
    let mut _tlk = test_serial_lock();
    let model = model_default(&path);
    let rendered = model
        .render_chat("Write a short paragraph about the ocean.")
        .expect("render chat");
    let tokens = model.encode(&rendered).expect("encode");
    let cpu_last = model.prefill_logits_cpu(&tokens).expect("cpu prefill");
    let gpu_last = model
        .prefill_logits_vulkan(&tokens)
        .expect("vulkan prefill");
    assert_eq!(cpu_last.len(), gpu_last.len(), "logits shape");
    assert!(
        gpu_last.iter().all(|v| v.is_finite()),
        "non-finite logit in the Vulkan prefill output"
    );
    let (cpu_top, gpu_top) = (top_k(&cpu_last, 5), top_k(&gpu_last, 5));
    let max_abs = cpu_last
        .iter()
        .zip(&gpu_last)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    let cos = cosine(&cpu_last, &gpu_last);
    println!("cpu    top-5: {cpu_top:?}");
    println!("vulkan top-5: {gpu_top:?}");
    println!("cpu/vulkan max |logit diff| {max_abs}, whole-vocab cosine {cos}");
    assert!(
        cpu_top.iter().any(|&(id, _)| id == gpu_top[0].0)
            && gpu_top.iter().any(|&(id, _)| id == cpu_top[0].0),
        "CPU/Vulkan top tokens are not in each other's top-5: cpu={:?} vulkan={:?}",
        cpu_top[0],
        gpu_top[0]
    );
    assert!(
        cos > 0.99,
        "CPU/Vulkan last-row logits diverged: cosine={cos}"
    );
}

/// Token identity between the Vulkan seam and the CPU oracle on ERNIE 4.5 21B-A3B, on a prompt
/// picked for its margins. Along the 32-token answer ("1. One\n2. Two\n…"), measured on the two
/// paths this test compares (2026-11-14): on the f32 reference CPU backend the oracle uses, the
/// top-1 logit leads the runner-up by 0.5467 at the first token, 0.9894 at the third and at
/// least 4.88 everywhere else; on Vulkan0's prefill by 0.5191 at the first token. At that first
/// token the two paths' logits for the leading pair differ by 0.032 and 0.059, so the smallest
/// lead is about nine times the larger gap. Thinner leads exist elsewhere — infr's production
/// int8-activation CPU path leads by only 0.2335 there — which is why this compares against the
/// reference backend.
#[cfg(not(target_os = "macos"))]
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn gpu_seam_matches_cpu_ernie4_5_moe_tokens() {
    let path = need_model!(ernie4_5_21b_a3b(), "ERNIE-4.5-21B-A3B-PT");
    need_resident_room!(path, "ERNIE-4.5-21B-A3B-PT");
    let mut _tlk = test_serial_lock();
    seam_vulkan_matches_cpu(&path, "Count from one to twenty in words.", 32);
}

/// The paged MoE expert cache on ERNIE 4.5 21B-A3B: VRAM and DRAM budgets forced below the
/// model, so routed experts stream from the host tier and from the file, must decode the same
/// ids as the all-resident run (`gpu_seam_paged_moe_matches_resident_and_cpu` is the Qwen3-30B
/// twin). The routed experts total 12309626880 bytes over the 27 MoE layers; one layer's banks are
/// 489553920 bytes where its down projection is Q6_K and 424673280 where it is Q4_K. Two budgets,
/// as the pager resolves them (`paging.stats`, Vulkan0): 4 GiB of VRAM holds 1581 of the 5184
/// expert blocks while the 12 GiB DRAM tier holds them all; at 256 MiB / 512 MiB the VRAM arena
/// is floored to 64 slots per pool (one layer's experts per role, above the budget) and the DRAM
/// tier splits into 36 / 75 / 75 / 39 slots across the down-Q6_K / gate / up / down-Q4_K pools,
/// so both down pools hold less than one layer and experts are re-read from the file every layer.
/// Prefill is pinned to one row per chunk on every run so all of them take the same small-m
/// expert kernels and a divergence can only be the pager's.
#[cfg(not(target_os = "macos"))]
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn gpu_seam_paged_ernie4_5_moe_matches_resident() {
    let path = need_model!(ernie4_5_21b_a3b(), "ERNIE-4.5-21B-A3B-PT");
    need_resident_room!(path, "ERNIE-4.5-21B-A3B-PT");
    let mut _tlk = test_serial_lock();
    const GIB: u64 = 1 << 30;
    const MIB: u64 = 1 << 20;
    let budgets = [
        ("4 GiB VRAM / 12 GiB DRAM", 4 * GIB, 12 * GIB),
        ("256 MiB VRAM / 512 MiB DRAM", 256 * MIB, 512 * MIB),
    ];
    let legs: Vec<_> = budgets
        .iter()
        .map(|&(what, cache, _)| (what, cache))
        .collect();
    // Every leg is compared with the all-resident run, which the placement must keep resident.
    need_vram_room!(
        resident_run_need(&path, RESIDENT_CTX),
        "ERNIE-4.5-21B-A3B-PT (its all-resident run)"
    );
    let Some(room) = cache_legs_room(&path, "ERNIE-4.5-21B-A3B-PT", &legs) else {
        return;
    };
    let n = 16usize;
    let pin_ubatch = |c: &mut infr_llama::EngineConfig| {
        c.device.ubatch = Some(1);
        c.device.ubatch_specified = true;
    };
    let model = model_cfg(&path, pin_ubatch);
    let rendered = model
        .render_chat("Count from one to twenty in words.")
        .expect("render chat");
    let prompt_ids = model.encode(&rendered).expect("encode");

    let mut resident_ids = Vec::new();
    model
        .generate_vulkan_ids(&prompt_ids, n, |id| resident_ids.push(id))
        .expect("resident gpu gen");
    eprintln!(
        "resident: {:?}",
        model.decode(&resident_ids).expect("decode")
    );

    for ((what, cache, dram), room) in budgets.into_iter().zip(room) {
        if let Err(why) = room {
            infr_testkit::note_skip(&format_args!("the {what} leg, ERNIE-4.5-21B-A3B-PT {why}"));
            continue;
        }
        // The run before this one (the resident copy, then the first budget) has dropped its
        // backend; on a 16 GB card its memory still counting would refuse this run's arena.
        settle_freed_vram(None);
        let paged = model_cfg(&path, |c| {
            pin_ubatch(c);
            c.paging.cache = Some(infr_core::SizeSpec::Bytes(cache));
            c.paging.dram = Some(infr_core::SizeSpec::Bytes(dram));
            c.paging.stats = true;
        });
        let mut paged_ids = Vec::new();
        paged
            .generate_vulkan_ids(&prompt_ids, n, |id| paged_ids.push(id))
            .expect("paged gpu gen");
        assert_eq!(
            paged_ids, resident_ids,
            "paged MoE ({what}) diverged from the all-resident GPU run"
        );
    }
}

/// One generation on `sess`, and how many router-id readbacks (`SegmentCuts::drain`) its forwards
/// made.
#[cfg(not(target_os = "macos"))]
fn paged_generation(
    model: &infr_llama::SeamModel,
    sess: &mut infr_llama::seam::model::DenseVulkanSession,
    prompt: &str,
    n: usize,
) -> (String, u64) {
    let before = sess.segment_cuts().drain;
    let mut out = String::new();
    model
        .generate_vulkan_session(sess, prompt, n, None, |p| out.push_str(p))
        .expect("paged generation");
    (out, sess.segment_cuts().drain - before)
}

/// The paged MoE cache fills experts no token routed to (`MoePagerSession::request_fills`) when
/// every pool can hold every expert of the model: decode from a short prompt then reaches wholly
/// resident layers, which take the inline path and read no router ids back. With 20 GiB the
/// cache holds every ERNIE-4.5-21B-A3B expert; generations of the same prompt repeat on one
/// session until one makes no readback at all, every expert being resident. The reads behind the
/// fills run on a background thread at the drive's rate, so the bound is on progress, not on the
/// drive: the test fails when several generations in a row fill nothing while readbacks remain
/// (or, as a backstop, after a very generous number of generations). Every generation must decode
/// what the all-resident run decodes, and nothing may be evicted. A filled expert is one this
/// prompt never routes to, so a second prompt follows once the cache is full: whatever it routes
/// to beyond the first prompt's experts it reads from slots only a fill wrote, and it too must
/// decode what the all-resident run decodes.
///
/// At 4 GiB and at 10 GiB of VRAM the pools cannot hold the model, so nothing is filled, and the
/// output is still the resident one.
#[cfg(not(target_os = "macos"))]
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn gpu_seam_paged_moe_fills_until_wholly_resident() {
    let path = need_model!(ernie4_5_21b_a3b(), "ERNIE-4.5-21B-A3B-PT");
    need_resident_room!(path, "ERNIE-4.5-21B-A3B-PT");
    let mut _tlk = test_serial_lock();
    const N: usize = 32;
    // Generations in a row with no new fill before the fills count as stuck, and the backstop.
    const STALL_ROUNDS: usize = 8;
    const MAX_ROUNDS: usize = 1024;
    const GIB: u64 = 1 << 30;
    // The cache that holds every expert, then two that cannot hold the model (see below).
    const AMPLE: u64 = 20 * GIB;
    let tight_budgets = [
        ("4 GiB VRAM / 12 GiB DRAM", 4 * GIB, Some(12 * GIB), 2),
        ("10 GiB VRAM", 10 * GIB, None, 4),
    ];
    // Each leg compares with the resident run alone, so any of them can be skipped on its own.
    const AMPLE_LEG: &str = "20 GiB VRAM (every expert)";
    let legs: Vec<_> = [(AMPLE_LEG, AMPLE)]
        .into_iter()
        .chain(
            tight_budgets
                .iter()
                .map(|&(what, cache, _, _)| (what, cache)),
        )
        .collect();
    // Every leg is compared with the all-resident run, which the placement must keep resident.
    need_vram_room!(
        resident_run_need(&path, RESIDENT_CTX),
        "ERNIE-4.5-21B-A3B-PT (its all-resident run)"
    );
    let Some(room) = cache_legs_room(&path, "ERNIE-4.5-21B-A3B-PT", &legs) else {
        return;
    };
    let prompt = "Count from one to twenty in words.";
    let other = "Name three rivers in Europe and the seas they flow into.";
    // One row per prefill chunk, so every run takes the same small-m expert kernels and a
    // divergence can only be the pager's (as in `gpu_seam_paged_ernie4_5_moe_matches_resident`).
    let pin_ubatch = |c: &mut infr_llama::EngineConfig| {
        c.device.ubatch = Some(1);
        c.device.ubatch_specified = true;
    };

    let (want, want_other) = {
        let model = model_cfg(&path, pin_ubatch);
        let mut sess = model.vulkan_session(512).expect("resident session");
        assert!(sess.moe_pager_totals().is_none(), "the resident run paged");
        (
            paged_generation(&model, &mut sess, prompt, N).0,
            paged_generation(&model, &mut sess, other, N).0,
        )
    };
    eprintln!("resident: {want:?} / {want_other:?}");

    if let Err(why) = &room[0] {
        infr_testkit::note_skip(&format_args!(
            "the {AMPLE_LEG} leg, ERNIE-4.5-21B-A3B-PT {why}"
        ));
    } else {
        // The ample cache holds every expert, so beside a resident copy still counting it does not
        // fit a 16 GB card.
        settle_freed_vram(None);
        let ample = model_cfg(&path, |c| {
            pin_ubatch(c);
            c.paging.cache = Some(infr_core::SizeSpec::Bytes(AMPLE));
        });
        let mut sess = ample.vulkan_session(512).expect("paged session");
        let (mut rounds, mut stalled, mut filled) = (0, 0, 0);
        loop {
            let (out, drains) = paged_generation(&ample, &mut sess, prompt, N);
            rounds += 1;
            let (stats, fills) = sess.moe_pager_totals().expect("the ample run paged");
            if fills > filled {
                (filled, stalled) = (fills, 0);
            } else {
                stalled += 1;
            }
            eprintln!("round {rounds}: {drains} readbacks, {fills} fills, {stats:?}");
            assert_eq!(
                out, want,
                "round {rounds} diverged from the all-resident run"
            );
            assert_eq!(stats.evictions, 0, "a cache that holds the model evicted");
            if drains == 0 {
                assert!(fills > 0, "no readbacks without a single fill");
                break;
            }
            assert!(
                stalled < STALL_ROUNDS && rounds < MAX_ROUNDS,
                "still {drains} readbacks after {rounds} generations of {N} tokens ({fills} fills, \
                 none in the last {stalled})"
            );
        }
        let (out, drains) = paged_generation(&ample, &mut sess, other, N);
        assert_eq!(
            out, want_other,
            "the second prompt diverged once the cache was full"
        );
        assert_eq!(
            drains, 0,
            "the second prompt read router ids back from a full cache"
        );

        drop(sess);
        drop(ample);
    }

    // Two budgets that cannot hold the model: one that evicts every generation (with a DRAM
    // tier), and one that holds this prompt's routed experts, so that its later generations
    // miss nothing and the demand-first gate in `request_fills` would let fills through. Neither
    // may fill: its pools cannot hold every expert, so a fill could take a slot a routed expert
    // later has to evict for.
    for ((what, cache, dram, rounds), room) in tight_budgets.into_iter().zip(&room[1..]) {
        if let Err(why) = room {
            infr_testkit::note_skip(&format_args!("the {what} leg, ERNIE-4.5-21B-A3B-PT {why}"));
            continue;
        }
        settle_freed_vram(None);
        let tight = model_cfg(&path, |c| {
            pin_ubatch(c);
            c.paging.cache = Some(infr_core::SizeSpec::Bytes(cache));
            c.paging.dram = dram.map(infr_core::SizeSpec::Bytes);
        });
        let mut sess = tight.vulkan_session(512).expect("paged session");
        let mut drains = 0;
        for round in 1..=rounds {
            let (out, d) = paged_generation(&tight, &mut sess, prompt, N);
            drains = d;
            assert_eq!(out, want, "{what}, round {round}: diverged");
        }
        let (stats, fills) = sess.moe_pager_totals().expect("the tight run paged");
        eprintln!("{what}: {fills} fills, {drains} readbacks in the last round, {stats:?}");
        assert_eq!(
            fills, 0,
            "{what}: a cache that cannot hold the model filled"
        );
        assert!(drains > 0, "{what}: wholly resident layers without fills");
    }
}

/// ERNIE 4.5 MoE decodes from one record-once recording on Vulkan: the routed FFN is replay-safe
/// (GPU-side top-k feeding id-indexed expert kernels), so the router bias and shared expert must
/// not knock it off that path (see [`gpu_seam_qwen3_decode_replays_from_one_recording`]).
#[cfg(not(target_os = "macos"))]
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn gpu_seam_ernie4_5_moe_decode_replays_from_one_recording() {
    let path = need_model!(ernie4_5_21b_a3b(), "ERNIE-4.5-21B-A3B-PT");
    need_resident_room!(path, "ERNIE-4.5-21B-A3B-PT");
    let mut _tlk = test_serial_lock();
    let (recordings, n_gen) = vulkan_decode_recordings(&path);
    assert!(n_gen > 1, "too few tokens decoded to tell the paths apart");
    assert_eq!(
        recordings, 1,
        "ERNIE-4.5-21B-A3B decoded {n_gen} tokens without the one record-once replay"
    );
}

/// ERNIE 4.5 writes every K through the rope→WriteKv pair the replay fuses, so its decode is one
/// record-once replay, as Qwen3's is (see [`gpu_seam_qwen3_decode_replays_from_one_recording`]).
#[cfg(not(target_os = "macos"))]
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn gpu_seam_ernie4_5_decode_replays_from_one_recording() {
    let path = need_model!(ernie4_5_03b(), "ERNIE-4.5-0.3B-PT");
    let mut _tlk = test_serial_lock();
    let (recordings, n_gen) = vulkan_decode_recordings(&path);
    assert!(n_gen > 1, "too few tokens decoded to tell the paths apart");
    assert_eq!(
        recordings, 1,
        "ERNIE-4.5-0.3B decoded {n_gen} tokens without the one record-once replay"
    );
}
