//! Prefill logits against a llama.cpp dump.

use super::*;

/// Read a `llama-debug --save-logits` dump: `(tokens, last-row logits)`. `bin` is the
/// `llamacpp-<model>.bin` written by that tool (f32, one per vocab entry, for the LAST prompt
/// position); the token ids it prefilled sit beside it in `llamacpp-<model>-tokens.bin` as i32.
/// Taking the ids from llama.cpp — rather than re-tokenizing here — is what makes the comparison
/// below an oracle rather than two engines agreeing about a prompt they read differently.
fn read_llama_debug_dump(bin: &std::path::Path) -> (Vec<u32>, Vec<f32>) {
    let tok_path = PathBuf::from(format!(
        "{}-tokens.bin",
        bin.to_str()
            .expect("dump path is UTF-8")
            .trim_end_matches(".bin")
    ));
    let raw = std::fs::read(bin).expect("read llama.cpp logits dump");
    let raw_tok = std::fs::read(&tok_path).expect("read llama.cpp token dump");
    assert_eq!(raw.len() % 4, 0, "logits dump is not a whole f32 array");
    assert_eq!(raw_tok.len() % 4, 0, "token dump is not a whole i32 array");
    let logits = raw
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect();
    let tokens = raw_tok
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| u32::from_le_bytes(c))
        .collect();
    (tokens, logits)
}

/// **The external oracle.** infr's CPU prefill against llama.cpp's, on the same GGUF, over the
/// token ids llama.cpp itself produced — the only check in this test crate that scores infr against
/// another implementation instead of against its own past output.
///
/// Ignored by default, and self-skips even under `--include-ignored` unless BOTH
/// `INFR_LLAMA_DUMP` (the `llamacpp-<model>.bin` from `llama-debug -m <gguf> -p <prompt>
/// --save-logits`) and `INFR_LLAMA_DUMP_MODEL` (that same `<gguf>`) are set, so it is
/// model-agnostic: it was exercised on Qwen3-0.6B, where the two engines agree to within f32
/// noise, before being pointed at DeepSeek-V3.2.
///
/// Scored on mutual top-5 containment plus a cosine over the SOFTMAX PROBABILITIES — not on token
/// equality (a quantized near-tie flips the argmax), and above all not on the raw logits. The raw
/// cosine is still reported, for continuity with docs/models/deepseek.md, but it is nearly worthless as a
/// check: it is dominated by the per-token bias every row of a given model shares, so it stays
/// high for rows that have nothing to do with each other. Every row below was measured on this
/// box:
///
/// | pair                                            | logits cosine | probability cosine |
/// | ----------------------------------------------- | ------------: | -----------------: |
/// | Qwen3-0.6B, same prompt                         |        0.9985 |             0.9994 |
/// | Qwen3-0.6B, dump vs a DIFFERENT prompt          |        0.8514 |             0.0164 |
/// | V3.2 Q2_K after "…France is"                    |        0.9907 |             0.9890 |
/// | V3.2 Q2_K after "…France is Paris." (dead heat) |        0.9950 |             0.8586 |
///
/// Two things are baked into the floor. 0.851 for two UNRELATED rows is inside the ~0.79–0.91
/// range docs/models/deepseek.md records as deepseek2 agreement, so the raw cosine cannot be the check.
/// And the last row is a real three-way tie the two engines AGREE on — same top-3 set, spread
/// ~0.3 logits — where the argmax still flips, and it drags the probability cosine to 0.859. So
/// the floor sits below that legitimate value while staying far above the 0.016 of an unrelated
/// row; a top-20 overlap was tried as a third metric and dropped, because an unrelated row still
/// shares 10 of 20 (against 17 for a matching one) and it separates nothing.
///
/// `INFR_LLAMA_DUMP_GEN=N` additionally generates N tokens greedily from llama.cpp's own prompt
/// ids and prints them. That is the GREEDY half of the same oracle — the text to hold beside
/// `llama-cli -m <gguf> -p <prompt> -n N --temp 0 -st -no-cnv`, which starts from exactly those
/// ids. It prints rather than asserts because llama.cpp's continuation is not a value this test
/// can hold: it is the other engine's output, and it belongs in docs/models/deepseek.md next to the run
/// that produced it.
#[test]
#[ignore = "needs INFR_LLAMA_DUMP and INFR_LLAMA_DUMP_MODEL (a llama.cpp logits dump and its GGUF)"]
fn cpu_prefill_matches_llama_debug_dump() {
    prefill_matches_llama_debug_dump(false);
}

/// The same external oracle against the VULKAN seam. Same dump, same ids, same floors — the two
/// backends are scored separately because a shared-graph defect shows up on both (which is exactly
/// how the doubled MLA residual of `MixerW::Mla` was found) while a kernel defect shows up on one.
#[cfg(not(target_os = "macos"))]
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn gpu_prefill_matches_llama_debug_dump() {
    prefill_matches_llama_debug_dump(true);
}

/// The oracle on an LFM3 F16 file, held to the logits themselves: max |Δlogit| below
/// [`LFM3_F16_MAX_ABS`]. The probability-cosine and top-5 floors above are loose enough to pass
/// with the head gate dropped (5.780733, 3/5) or the window pattern ignored (5.19669 on a
/// 1092-token prompt, 4/5), which this bound is not. The dump must reach past the 256-token
/// window, or ignoring the window would not show.
///
/// ```text
/// llama-debug -m LFM3-1.7B-F16.gguf -p "<a prompt of more than 256 tokens>" --save-logits
/// INFR_LLAMA_DUMP=data/llamacpp-LFM3-1.7B-F16.bin INFR_LLAMA_DUMP_MODEL=LFM3-1.7B-F16.gguf \n///   cargo test -p infr-llama --release --test cpu_backend -- --ignored cpu_prefill_matches_llama_debug_dump_lfm3
/// ```
#[test]
#[ignore = "needs INFR_LLAMA_DUMP and INFR_LLAMA_DUMP_MODEL for an LFM3 F16 file"]
fn cpu_prefill_matches_llama_debug_dump_lfm3() {
    let Some(score) = prefill_matches_llama_debug_dump(false) else {
        return;
    };
    assert!(
        score.config.lfm3,
        "INFR_LLAMA_DUMP_MODEL is not an LFM3 file"
    );
    assert!(
        score.n_tokens > score.config.swa_window,
        "the dump's {} tokens do not reach past the {}-token window",
        score.n_tokens,
        score.config.swa_window
    );
    assert!(
        score.max_abs < LFM3_F16_MAX_ABS,
        "infr's CPU misses llama.cpp by {} on the LFM3 F16 file",
        score.max_abs
    );
}

/// The bound [`cpu_prefill_matches_llama_debug_dump_lfm3`] holds infr's CPU to on the F16 file:
/// a few times the largest correct gap measured (the retired LFM3 plan in git history), three orders of magnitude
/// under the gaps of a dropped head gate or an ignored window pattern.
const LFM3_F16_MAX_ABS: f32 = 0.02;

/// What [`prefill_matches_llama_debug_dump`] measured, for a caller that holds a model to more.
struct LlamaDumpScore {
    max_abs: f32,
    n_tokens: usize,
    config: infr_llama::Config,
}

fn prefill_matches_llama_debug_dump(vulkan: bool) -> Option<LlamaDumpScore> {
    let (Ok(dump), Ok(model_path)) = (
        std::env::var("INFR_LLAMA_DUMP"),
        std::env::var("INFR_LLAMA_DUMP_MODEL"),
    ) else {
        infr_testkit::note_skip(&"INFR_LLAMA_DUMP / INFR_LLAMA_DUMP_MODEL not set");
        return None;
    };
    let mut _tlk = test_serial_lock();
    let (tokens, llama_logits) = read_llama_debug_dump(std::path::Path::new(&dump));
    assert!(!tokens.is_empty(), "llama.cpp dumped no prompt tokens");
    let model = model_default(std::path::Path::new(&model_path));
    assert_eq!(
        llama_logits.len(),
        model.config().vocab,
        "the dump is for a different model: vocab mismatch"
    );
    let t0 = std::time::Instant::now();
    let ours = if vulkan {
        #[cfg(not(target_os = "macos"))]
        {
            model
                .prefill_logits_vulkan(&tokens)
                .expect("vulkan prefill")
        }
        #[cfg(target_os = "macos")]
        unreachable!("gpu_prefill_matches_llama_debug_dump is disabled on macOS")
    } else {
        model.prefill_logits_cpu(&tokens).expect("cpu prefill")
    };
    eprintln!(
        "llama.cpp oracle: {} tokens, infr {} prefill {:.1}s",
        tokens.len(),
        if vulkan { "vulkan" } else { "cpu" },
        t0.elapsed().as_secs_f64()
    );
    assert!(
        ours.iter().all(|v| v.is_finite()),
        "non-finite logit in infr's prefill output"
    );
    let (ours_top, theirs_top) = (top_k(&ours, 20), top_k(&llama_logits, 20));
    eprintln!("infr      top-5: {:?}", &ours_top[..5]);
    eprintln!("llama.cpp top-5: {:?}", &theirs_top[..5]);
    let softmax = |v: &[f32]| {
        let max = v.iter().copied().fold(f32::MIN, f32::max);
        let e: Vec<f32> = v.iter().map(|&x| (x - max).exp()).collect();
        let sum: f32 = e.iter().sum();
        e.into_iter().map(|x| x / sum).collect::<Vec<f32>>()
    };
    let cos = cosine(&ours, &llama_logits);
    let cos_p = cosine(&softmax(&ours), &softmax(&llama_logits));
    eprintln!("infr/llama.cpp whole-vocab cosine: logits {cos}, probabilities {cos_p}");
    let max_abs = ours
        .iter()
        .zip(&llama_logits)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    let shared_top5 = ours_top[..5]
        .iter()
        .filter(|(id, _)| theirs_top[..5].iter().any(|(t, _)| t == id))
        .count();
    eprintln!("infr/llama.cpp max |logit diff| {max_abs}, shared top-5 ids {shared_top5}/5");
    assert!(
        ours_top[..5].iter().any(|&(id, _)| id == theirs_top[0].0)
            && theirs_top[..5].iter().any(|&(id, _)| id == ours_top[0].0),
        "infr and llama.cpp do not even agree in each other's top-5: infr={:?} llama.cpp={:?}",
        ours_top[0],
        theirs_top[0]
    );
    assert!(
        cos_p > 0.7,
        "infr and llama.cpp next-token distributions diverged: cosine={cos_p} (logits {cos})"
    );
    if let Some(n) = std::env::var("INFR_LLAMA_DUMP_GEN")
        .ok()
        .filter(|_| !vulkan)
        .map(|v| v.parse::<usize>().expect("INFR_LLAMA_DUMP_GEN is a count"))
    {
        let t0 = std::time::Instant::now();
        let ids = model
            .generate_cpu_ids(&tokens, n, |_| {})
            .expect("cpu generate");
        eprintln!(
            "infr greedy continuation of llama.cpp's ids ({:.1}s): {:?}\n  ids {ids:?}",
            t0.elapsed().as_secs_f64(),
            model.decode(&ids).expect("decode"),
        );
    }
    Some(LlamaDumpScore {
        max_abs,
        n_tokens: tokens.len(),
        config: model.config().clone(),
    })
}
