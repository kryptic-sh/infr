//! The `mistral3` files on Vulkan: llama.cpp's logits, the query temperature across its floor in
//! prefill chunks and decode steps, and the route each takes. Every comparison takes the backend
//! under test, so that the CPU tests here run the same checks as the ignored GPU ones.

use infr_cpu::op_tap::{self, TappedOp};
use infr_llama::chat::{ChatModel, CpuDenseChat};
use infr_llama::sampling::{RequestCtx, RequestSampling};
use infr_llama::seam::{ForcedLogits, ForcedOn, PrefillHead};

use super::llama_cpp_oracle::{OracleRun, load_kv};
use super::mistral3::{N_LAYER, ORIG_CTX, key, oracles, plain_model, sized, yarn};
use super::*;

/// The bound on a GPU run of a small f32 dense model, per logit, against the CPU's and
/// llama.cpp's: the one `synthetic_gpt_oss.rs`, `synthetic_lfm3.rs` and `synthetic_gemma4.rs`
/// hold theirs to, on the same kind of graph (f32 weights, an f16 KV cache).
const DENSE_VULKAN_MAX_ABS: f32 = 2e-2;

/// [`quantized_model`]'s widths: whole Q8_0 blocks, and none a multiple of the CPU's 256-element
/// activation superblock, so that the CPU quantizes its activations in blocks of the same width
/// as the GPU does.
const QUANT_NE: usize = 320;
const QUANT_HD: usize = 80;
const QUANT_NFF: usize = 576;
/// The bound on a GPU run of [`quantized_model`], as a fraction of the CPU row's RMS. A GPU that
/// quantizes activations to one int8 code, as the CPU does, lands near the CPU. One that keeps
/// more of them (two codes, or f32) lands about as far from it as the CPU is from its own f32
/// reference, which this bound is above, and a temperature moves the logits far past it.
const QUANT_MAX_REL: f32 = 0.15;
/// [`quantized_model`]'s pre-attention norm gain and temperature scale. The synthetic Q8_0
/// weights are a few times the f32 model's: at a gain of 1 the softmax saturates, and there the
/// int8 rounding of the two backends moves the logits as much as a temperature does. A low gain
/// and a strong temperature keep the second far above the first.
const QUANT_ATTN_GAIN: f32 = 0.03;
const QUANT_TEMP_SCALE: f32 = 4.0;

/// The session context of the rewind check, past every prompt and reply there.
const SESSION_CTX: usize = 256;

/// How far a run may be from its reference.
#[derive(Clone, Copy)]
enum Bound {
    /// Every logit within this.
    Abs(f32),
    /// Every logit within this fraction of the reference row's RMS, for quantized weights, whose
    /// logits are on another scale.
    Rel(f32),
}

/// [`plain_model`] with every matrix a real file quantizes in Q8_0, the embedding (and so the
/// tied output) included.
fn quantized_model() -> SyntheticModel {
    let mut m = yarn(
        sized(QUANT_NE, QUANT_HD, QUANT_NFF),
        &[("yarn_log_multiplier", 1.0)],
    );
    m = with_meta(
        m,
        &key("attention.temperature_scale"),
        Meta::F32(QUANT_TEMP_SCALE),
    );
    m = with_fill(
        m,
        "attn_norm.weight",
        Fill::Exact(vec![QUANT_ATTN_GAIN; QUANT_NE]),
    );
    for name in [
        "token_embd",
        "attn_q",
        "attn_k",
        "attn_v",
        "attn_output",
        "ffn_gate",
        "ffn_up",
        "ffn_down",
    ] {
        m = with_fill(
            m,
            &format!("{name}.weight"),
            Fill::Quant(infr_core::tensor::DType::Q8_0),
        );
    }
    m
}

/// The f32 and the Q8_0 model, each with its bound.
fn models() -> [(&'static str, SyntheticModel, Bound); 2] {
    [
        ("f32", plain_model(), Bound::Abs(DENSE_VULKAN_MAX_ABS)),
        ("q8", quantized_model(), Bound::Rel(QUANT_MAX_REL)),
    ]
}

/// Prompt length, decode steps and prefill chunk height (`None`: the backend's own).
type Case = (usize, usize, Option<usize>);

/// Chunks that straddle the floor: the backend's own chunk, and chunks of 48 rows, whose
/// straddling chunks start at a position other than 0, at the first and the second step of the
/// floor.
const STRADDLING: [Case; 2] = [(150, 1, None), (150, 1, Some(48))];

/// Decode steps from just below a step of the floor to past it, the first step and the second.
const CROSSING: [Case; 2] = [(ORIG_CTX - 3, 8, None), (2 * ORIG_CTX - 3, 8, None)];

/// A forced run on `on`, every row scored: `forced` is the run whose tokens to feed, `None` for
/// the reference, which picks its own greedily.
fn run(
    model: &infr_llama::SeamModel,
    on: ForcedOn,
    (len, steps, ubatch): Case,
    forced: Option<&ForcedLogits>,
) -> ForcedLogits {
    let prompt = oracle_prompt(len);
    model
        .forced_logits(
            on,
            |cfg| {
                if let Some(rows) = ubatch {
                    cfg.device.ubatch = Some(rows);
                    cfg.device.ubatch_specified = true;
                }
            },
            &prompt,
            steps,
            PrefillHead::All,
            None,
            |step, row| match forced {
                Some(f) => f.seq[len + step],
                None => argmax(row) as u32,
            },
        )
        .expect("forced run")
}

/// Every row of `got` within `bound` of `want`'s.
fn assert_rows(what: &str, got: &ForcedLogits, want: &ForcedLogits, bound: Bound) {
    assert_eq!(got.positions, want.positions, "{what}: other positions");
    assert_eq!(got.seq, want.seq, "{what}: other tokens");
    let mut worst = 0f32;
    for ((&pos, g), w) in want
        .positions
        .iter()
        .zip(got.logits.chunks(got.vocab))
        .zip(want.logits.chunks(want.vocab))
    {
        let diff = max_abs_diff(g, w);
        let (diff, limit) = match bound {
            Bound::Abs(limit) => (diff, limit),
            Bound::Rel(limit) => (diff / rms(w), limit),
        };
        assert!(
            diff <= limit,
            "{what}: position {pos} is {diff:e} from the reference, over {limit:e}"
        );
        worst = worst.max(diff);
    }
    println!("{what}: worst row {worst:e}");
}

/// Each `Op::AttnTemp` of one phase, as `(rows, pos)`.
type Temps = Vec<(u32, u32)>;

/// The `Op::AttnTemp`s `run` has to hold, prefill's and decode's, in order: one per layer for each
/// prefill chunk and each decode step that reaches the floor, none for one wholly before it.
fn expected_temps(run: &ForcedLogits) -> (Temps, Temps) {
    let per_layer = |rows: usize, pos: usize| {
        let n = if pos + rows > ORIG_CTX { N_LAYER } else { 0 };
        std::iter::repeat_n((rows as u32, pos as u32), n)
    };
    let frontier = run.positions[..run.prefill_rows]
        .last()
        .map_or(0, |&p| p + 1);
    let ends = run.chunk_starts.iter().skip(1).copied().chain([frontier]);
    let prefill = run
        .chunk_starts
        .iter()
        .zip(ends)
        .flat_map(|(&start, end)| per_layer(end - start, start))
        .collect();
    let decode = run.positions[run.prefill_rows..]
        .iter()
        .flat_map(|&pos| per_layer(1, pos))
        .collect();
    (prefill, decode)
}

/// The route of a Vulkan run: `attn_temp` dispatched once per layer in each prefill chunk and
/// decode step that reaches the floor, and nowhere else. A run on the CPU has no dispatches to
/// read; [`synthetic_mistral3_temperature_runs_only_past_the_floor`] holds its ops.
fn assert_route(what: &str, run: &ForcedLogits) {
    let Some(report) = &run.precision else {
        return;
    };
    let count = |phase: &infr_core::precision::PhaseMath| {
        phase
            .dispatched
            .iter()
            .chain(&phase.unclassified)
            .filter(|(site, _)| site.op == "AttnTemp" || site.kernel == "attn_temp")
            .map(|(site, &n)| {
                assert_eq!(
                    (site.op, site.kernel),
                    ("AttnTemp", "attn_temp"),
                    "{what}: another kernel for the temperature, or another op for its kernel"
                );
                n as usize
            })
            .sum::<usize>()
    };
    let (prefill, decode) = expected_temps(run);
    assert_eq!(
        (count(&report.prefill), count(&report.decode)),
        (prefill.len(), decode.len()),
        "{what}: (prefill, decode) temperature dispatches"
    );
}

/// The first row of each chunk of a run whose chunk height was set, so that a setting the run
/// ignored cannot pass as one chunk of the whole prompt.
fn assert_chunks(what: &str, run: &ForcedLogits, (len, _, ubatch): Case) {
    if let Some(rows) = ubatch {
        let want: Vec<usize> = (0..len - 1).step_by(rows).collect();
        assert_eq!(run.chunk_starts, want, "{what}: other chunks");
    }
}

/// What a Vulkan run dispatched: whether it had the packed int8 dot and which kernels it built,
/// which together say the route a quantized file took on the card.
fn print_kernels(what: &str, run: &ForcedLogits) {
    if run.precision.is_some() {
        println!("{what}: i8_dot {}, kernels {:?}", run.i8_dot, run.kernels);
    }
}

/// Each of `cases` on `on` against `want_on`'s run of each of `models`, with the route.
fn check_against_reference(
    tag: &str,
    on: ForcedOn,
    want_on: ForcedOn,
    cases: &[Case],
    models: impl IntoIterator<Item = (&'static str, SyntheticModel, Bound)>,
) {
    for (name, model, bound) in models {
        let tmp = TempGguf::write(&format!("{tag}-{name}"), &model);
        let loaded = load(&tmp);
        for &case in cases {
            let what = format!("mistral3 {name} {case:?}");
            let want = run(&loaded, want_on, case, None);
            let got = run(&loaded, on, case, Some(&want));
            print_kernels(&what, &got);
            assert_chunks(&what, &got, case);
            assert_route(&what, &got);
            assert_rows(&what, &got, &want, bound);
        }
    }
}

/// Each straddling chunk on `on` against the same backend one row per chunk, so that nothing but
/// the chunking differs between the two.
fn check_chunks_against_single_rows(tag: &str, on: ForcedOn) {
    for (name, model, bound) in models() {
        let tmp = TempGguf::write(&format!("{tag}-{name}"), &model);
        let loaded = load(&tmp);
        for case @ (len, steps, _) in STRADDLING {
            let what = format!("mistral3 {name} {case:?} against one row at a time");
            let chunked = run(&loaded, on, case, None);
            print_kernels(&what, &chunked);
            assert_chunks(&what, &chunked, case);
            assert!(
                chunked
                    .chunk_starts
                    .iter()
                    .zip(chunked.chunk_starts.iter().skip(1).chain([&(len - 1)]))
                    .any(|(&start, &end)| end - start > 1 && start < ORIG_CTX && end > ORIG_CTX),
                "{what}: no chunk straddles the floor: {:?}",
                chunked.chunk_starts
            );
            let rows = run(&loaded, on, (len, steps, Some(1)), Some(&chunked));
            print_kernels(&what, &rows);
            assert_eq!(rows.chunk_starts.len(), len - 1, "{what}: not one row each");
            assert_route(&what, &chunked);
            assert_route(&what, &rows);
            assert_rows(&what, &chunked, &rows, bound);
        }
    }
}

/// `prefill`'s last-row logits of every oracle file against llama.cpp's and the CPU's, at the
/// f16 KV cache the GPU reads.
fn check_oracles(tag: &str, prefill: impl Fn(&infr_llama::SeamModel, &[u32]) -> Vec<f32>) {
    for (name, model, oracle) in oracles() {
        let tmp = TempGguf::write(&format!("{tag}-{name}"), &model);
        let loaded = load_kv(&tmp, "f16");
        for OracleRun {
            tokens,
            logits: want,
        } in oracle.runs()
        {
            let len = tokens.len();
            let got = prefill(&loaded, &tokens);
            let cpu = loaded.prefill_logits_cpu(&tokens).expect("cpu prefill");
            let (to_cpu, to_oracle) = (max_abs_diff(&got, &cpu), max_abs_diff(&got, &want));
            println!(
                "synthetic {name} at {len} tokens: max |logit diff| {to_cpu:e} against the CPU, \
                 {to_oracle:e} against llama.cpp"
            );
            assert!(
                to_cpu <= DENSE_VULKAN_MAX_ABS && to_oracle <= DENSE_VULKAN_MAX_ABS,
                "{name} at {len} tokens misses the CPU by {to_cpu} and llama.cpp by {to_oracle}"
            );
        }
    }
}

/// The tokens of a reply and each one's log probability.
type Reply = (Vec<u32>, Vec<f32>);

/// A request that keeps each token's log probability: a greedy reply of a few tokens from a tiny
/// model can repeat one token whatever the logits under it are.
fn logprob_request() -> RequestCtx {
    RequestCtx::new(RequestSampling {
        logprobs: Some(0),
        ..Default::default()
    })
}

fn reply_of(req: &RequestCtx) -> Reply {
    req.take_logprobs()
        .iter()
        .map(|t| (t.token, t.logprob))
        .unzip()
}

/// A second prompt that leaves the first one's KV before the floor and goes on past it computes
/// what a fresh session does. `open` makes a session; `generate` returns how many tokens of the
/// prompt it reused and the reply.
fn check_rewind<S>(open: impl Fn() -> S, generate: impl Fn(&mut S, &str) -> (usize, Reply)) {
    const SHARED: usize = 50;
    let text = |ids: &[u32]| ids.iter().map(|&id| token_text(id)).collect::<String>();
    let first = oracle_prompt(80);
    let mut second = first[..SHARED].to_vec();
    second.extend_from_slice(&oracle_prompt(110)[80..]);
    assert_ne!(first[SHARED], second[SHARED], "the prompts must part here");

    let mut warm = open();
    generate(&mut warm, &text(&first));
    let (reused, got) = generate(&mut warm, &text(&second));
    assert_eq!(reused, SHARED, "the session did not rewind to the fork");
    let (fresh_reused, want) = generate(&mut open(), &text(&second));
    assert_eq!(fresh_reused, 0, "the reference session was not fresh");
    assert!(!want.0.is_empty(), "the reply holds no token");
    assert_eq!(got.0, want.0, "the rewound session parted from a fresh one");
    let diff = max_abs_diff(&got.1, &want.1);
    println!("mistral3 rewound vs fresh: max log probability difference {diff:e}");
    assert!(
        diff <= DENSE_VULKAN_MAX_ABS,
        "the rewound session's log probabilities are {diff:e} from a fresh one's"
    );
}

/// The configuration of a greedy reply that runs its whole length.
fn greedy_cfg() -> infr_llama::EngineConfig {
    let mut cfg = env_cfg();
    cfg.sampling.temp = 0.0;
    cfg.sampling.ignore_eos = true;
    cfg
}

// ─── on the CPU ──────────────────────────────────────────────────────────────────

/// The CPU emits the temperature exactly for the chunks and decode steps that reach the floor,
/// which is what [`assert_route`] counts a Vulkan run against.
#[test]
fn synthetic_mistral3_temperature_runs_only_past_the_floor() {
    let tmp = TempGguf::write("m3-route", &plain_model());
    let loaded = load(&tmp);
    let cases = [(ORIG_CTX - 3, 2, None)]
        .into_iter()
        .chain(STRADDLING)
        .chain(CROSSING);
    for case in cases {
        op_tap::start();
        let got = run(&loaded, ForcedOn::Cpu, case, None);
        let ran: Vec<(u32, u32)> = op_tap::take()
            .into_iter()
            .filter_map(|o| match o {
                TappedOp::AttnTemp { rows, pos } => Some((rows, pos)),
                _ => None,
            })
            .collect();
        let (mut want, decode) = expected_temps(&got);
        want.extend(decode);
        println!("mistral3 {case:?}: {ran:?}");
        assert_eq!(ran, want, "{case:?}");
        if case.0 + case.1 <= ORIG_CTX {
            assert!(ran.is_empty(), "a temperature below the floor: {ran:?}");
        }
    }
}

/// The CPU's int8 runs of the Q8_0 file across the floor agree with its f32 reference within the
/// GPU's bound, and both files' chunks with one row at a time. The f32 file is not held to the
/// reference here: both CPU modes compute it alike, so that would compare a run with itself.
#[test]
fn synthetic_mistral3_cpu_crosses_the_floor_within_the_gpu_bounds() {
    let cases: Vec<Case> = STRADDLING.into_iter().chain(CROSSING).collect();
    let [_, quantized] = models();
    check_against_reference(
        "m3-cpu",
        ForcedOn::Cpu,
        ForcedOn::CpuReference,
        &cases,
        [quantized],
    );
    check_chunks_against_single_rows("m3-cpu-rows", ForcedOn::Cpu);
}

/// The GPU bounds can see the temperature: with it off, every row from the floor on moves by more
/// than twice each model's bound.
#[test]
fn synthetic_mistral3_temperature_moves_the_logits_past_the_gpu_bounds() {
    for ((name, model, bound), (_, again, _)) in models().into_iter().zip(models()) {
        let off = with_meta(again, &key("attention.temperature_scale"), Meta::F32(0.0));
        for case in [STRADDLING[0], CROSSING[0]] {
            let run_on = |tag: &str, m: &SyntheticModel| {
                let tmp = TempGguf::write(tag, m);
                run(&load(&tmp), ForcedOn::Cpu, case, None)
            };
            let (with, without) = (run_on("m3-on", &model), run_on("m3-off", &off));
            let mut least = None;
            for ((&pos, a), b) in with
                .positions
                .iter()
                .zip(with.logits.chunks(with.vocab))
                .zip(without.logits.chunks(without.vocab))
            {
                if pos < ORIG_CTX {
                    continue;
                }
                let diff = max_abs_diff(a, b);
                let (diff, limit) = match bound {
                    Bound::Abs(limit) => (diff, limit),
                    Bound::Rel(limit) => (diff / rms(a), limit),
                };
                assert!(
                    diff > 2.0 * limit,
                    "{name} position {pos}: the temperature moves {diff:e}, bound {limit:e}"
                );
                least = Some(least.map_or(diff, |l: f32| l.min(diff)));
            }
            let least = least.expect("a row from the floor on");
            println!("mistral3 {name} {case:?}: the temperature moves every row by {least:e}");
        }
    }
}

/// [`gpu_synthetic_mistral3_matches_llama_cpp`]'s check on the CPU, at the same f16 KV cache.
#[test]
fn synthetic_mistral3_cpu_at_f16_kv_matches_llama_cpp_within_the_gpu_bound() {
    check_oracles("m3-oracle-f16", |model, tokens| {
        model.prefill_logits_cpu(tokens).expect("cpu prefill")
    });
}

/// [`gpu_synthetic_mistral3_rewound_session_crosses_the_floor`]'s check on the CPU chat, which
/// keeps its KV between turns.
#[test]
fn synthetic_mistral3_cpu_chat_rewinds_across_the_floor() {
    let tmp = TempGguf::write("m3-rewind", &plain_model());
    check_rewind(
        || CpuDenseChat::new(load_with(&tmp, greedy_cfg())),
        |chat, prompt| {
            let req = logprob_request();
            let stats = chat
                .generate(prompt, 4, Some(&req), &mut |_| {})
                .expect("cpu generate");
            (stats.n_cached, reply_of(&req))
        },
    );
}

// ─── on Vulkan ───────────────────────────────────────────────────────────────────

/// Vulkan against llama.cpp's stored logits at every length of every file, and against the CPU.
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn gpu_synthetic_mistral3_matches_llama_cpp() {
    let _lk = gpu_serial_lock();
    check_oracles("m3-oracle-vk", |model, tokens| {
        model.prefill_logits_vulkan(tokens).expect("vulkan prefill")
    });
}

/// Every row of prefill chunks that straddle the floor, against the CPU, and `attn_temp` run for
/// exactly the chunks that reach it.
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn gpu_synthetic_mistral3_straddling_chunk_matches_the_cpu() {
    let _lk = gpu_serial_lock();
    check_against_reference(
        "m3-straddle-vk",
        ForcedOn::Vulkan,
        ForcedOn::Cpu,
        &STRADDLING,
        models(),
    );
}

#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn gpu_synthetic_mistral3_straddling_chunk_matches_one_row_at_a_time() {
    let _lk = gpu_serial_lock();
    check_chunks_against_single_rows("m3-rows-vk", ForcedOn::Vulkan);
}

/// Decode steps from below the floor to past it against the CPU, and `attn_temp` run for exactly
/// the steps at or past it.
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn gpu_synthetic_mistral3_decode_steps_cross_the_floor_like_the_cpu() {
    let _lk = gpu_serial_lock();
    check_against_reference(
        "m3-decode-vk",
        ForcedOn::Vulkan,
        ForcedOn::Cpu,
        &CROSSING,
        models(),
    );
}

#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn gpu_synthetic_mistral3_rewound_session_crosses_the_floor() {
    let _lk = gpu_serial_lock();
    let tmp = TempGguf::write("m3-rewind-vk", &plain_model());
    check_rewind(
        || {
            let model = load_with(&tmp, greedy_cfg());
            let session = model.vulkan_session(SESSION_CTX).expect("session");
            (model, session)
        },
        |(model, session), prompt| {
            let req = logprob_request();
            let stats = model
                .generate_vulkan_session(session, prompt, 4, Some(&req), |_| {})
                .expect("vulkan generate");
            (stats.n_cached, reply_of(&req))
        },
    );
}

/// A temperature keeps decode off the record-once replay even while every position is below the
/// floor. The same file with the temperature off replays, so the difference is the temperature.
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn gpu_synthetic_mistral3_decode_below_the_floor_does_not_replay() {
    let _lk = gpu_serial_lock();
    let prompt = oracle_prompt(8);
    let tail = |tag: &str, m: &SyntheticModel| {
        let tmp = TempGguf::write(tag, m);
        load(&tmp)
            .greedy_tail_vulkan(|cfg| cfg.sampling.ignore_eos = true, &prompt, 4)
            .expect("greedy")
    };
    let off = with_meta(
        quantized_model(),
        &key("attention.temperature_scale"),
        Meta::F32(0.0),
    );
    let control = tail("m3-replay-off", &off);
    assert!(
        control.recordings > 0,
        "this device does not replay the model without a temperature ({:?}), so this says \
         nothing about one with it",
        control.decode_refusal
    );
    let got = tail("m3-replay-on", &quantized_model());
    // Below the floor no step carries `Op::AttnTemp`, so a per-token plan is decoded-eligible and
    // the backend may record each token's own plan once. What must not happen is one record-once
    // plan replayed across the decode (one recording), or a chain.
    assert_eq!(
        got.chained, 0,
        "a model with a temperature chained its decode"
    );
    assert_ne!(
        got.recordings, 1,
        "a model with a temperature replayed one recording across its decode"
    );
}
