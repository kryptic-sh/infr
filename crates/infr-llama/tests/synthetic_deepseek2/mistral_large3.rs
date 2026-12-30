//! Mistral-Large-3's attention temperature, against llama.cpp.

use super::llama_cpp_oracle::{
    ORACLE_KV, ORACLE_MAX_ABS, Oracle, OracleRun, as_llama_cpp_file, load_kv,
};
use super::*;

// ─── Mistral-Large-3's attention temperature, against llama.cpp ───────────────────
//
// Mistral-Large-3 is a `deepseek2` file with `attention.temperature_scale` and
// `attention.temperature_length`: the reference multiplies every layer's query at position `p` by
// `ln(floor(p / length) + 1) · scale + 1` (`llm_graph_input_attn_temp`), and the runner emits
// that as `Op::AttnTemp` on the MLA query. The oracle is llama.cpp itself, on a synthetic file of
// that shape: `fixtures/synthetic_mistral_large3_llama_cpp.txt` holds the logits it computed at
// several prompt lengths, below and past the temperature length.
//
// ```text
// INFR_LLAMA_DEBUG=<llama.cpp>/build/bin/llama-debug [INFR_LLAMA_FIXTURE_OUT=<dir>] \
//   cargo test -p infr-llama --test synthetic_deepseek2 -- --ignored \
//   synthetic_mistral_large3_regenerate_llama_cpp_fixture
// ```

/// The temperature length of the Mistral-Large-3-shaped file, which its converter writes as the
/// YaRN original context (`MistralMoeModel::set_gguf_parameters`), so both keys carry it. Short,
/// so that a prompt of a few dozen tokens crosses it more than once.
const ML3_TEMP_LENGTH: u32 = 16;

/// `attention.temperature_scale` (the converter's `llama_4_scaling.beta`): the scale `llama4.cpp`
/// hardcodes for the same temperature, since the real file's was not read here.
const ML3_TEMP_SCALE: f32 = 0.1;

/// The prompt lengths scored against llama.cpp: every position below the temperature length (the
/// context the file was capped at before the temperature was applied), the first position at it,
/// and two more steps of the floor past it.
const ML3_PROMPT_LENS: [usize; 3] = [ML3_TEMP_LENGTH as usize, ML3_TEMP_LENGTH as usize + 1, 40];

/// The expert-bank format of [`mistral_large3_quantized_model`]: one the batched MoE prefill has a
/// kernel for.
const ML3_EXPERT_DTYPE: infr_core::tensor::DType = infr_core::tensor::DType::Q8_0;

/// `expert_gating_func` softmax, the scoring Mistral-Large-3's converter declares.
const SOFTMAX_GATING: u32 = 1;

/// A Mistral-Large-3-shaped `deepseek2` file: the canonical MLA model with softmax routing and no
/// router bias, YaRN with the multiplier its converter writes (`mscale_all_dim` 1), the attention
/// temperature, and a vocabulary llama.cpp tokenizes back to chosen ids, with no BOS.
fn mistral_large3_model() -> SyntheticModel {
    let k = |s: &str| format!("deepseek2.{s}");
    let d = ds2_dims(N_GROUPS, N_GROUPS_USED, None);
    let mut m = deepseek2_model(&d);
    m = with_meta(m, &k("expert_gating_func"), Meta::U32(SOFTMAX_GATING));
    m = with_meta(m, &k("rope.scaling.yarn_log_multiplier"), Meta::F32(0.1));
    m = with_meta(
        m,
        &k("rope.scaling.original_context_length"),
        Meta::U32(ML3_TEMP_LENGTH),
    );
    m = as_llama_cpp_file(m, "deepseek2", &d);
    m = with_new_meta(
        m,
        &k("attention.temperature_length"),
        Meta::U32(ML3_TEMP_LENGTH),
    );
    with_new_meta(
        m,
        &k("attention.temperature_scale"),
        Meta::F32(ML3_TEMP_SCALE),
    )
}

/// [`mistral_large3_model`] with the temperature off (scale 0, the reference's "off") and nothing
/// else changed.
fn mistral_large3_without_temperature() -> SyntheticModel {
    with_meta(
        mistral_large3_model(),
        "deepseek2.attention.temperature_scale",
        Meta::F32(0.0),
    )
}

/// [`mistral_large3_model`] with its expert banks in [`ML3_EXPERT_DTYPE`]. The f32 banks of the
/// oracle file have no batched MoE kernel, so every prompt token of it runs as its own one-row
/// graph; these do, so a prompt prefills in multi-row chunks.
fn mistral_large3_quantized_model() -> SyntheticModel {
    let mut m = mistral_large3_model();
    for bank in [
        "ffn_gate_exps.weight",
        "ffn_up_exps.weight",
        "ffn_down_exps.weight",
    ] {
        m = with_fill(m, bank, Fill::Quant(ML3_EXPERT_DTYPE));
    }
    m
}

/// The llama.cpp data of [`mistral_large3_model`].
const ML3_ORACLE: Oracle = Oracle {
    fixture: "tests/fixtures/synthetic_mistral_large3_llama_cpp.txt",
    lens: &ML3_PROMPT_LENS,
    regenerate: ML3_REGENERATE,
};

/// **The external oracle for the attention temperature, in CI.** infr's CPU prefill of the
/// Mistral-Large-3-shaped file against llama.cpp's logits at every stored length: below the
/// temperature length, at it, and two floor steps past it. Past it the temperature moves the
/// logits by orders of magnitude more than the bound, so a temperature at the wrong position or
/// with the wrong offset fails here. The file's f32 expert banks have no batched MoE kernel, so
/// every token here is a one-row graph: a chunk of several rows across the length is checked
/// against this one-row path by
/// [`synthetic_mistral_large3_straddling_chunk_matches_one_row_at_a_time`].
#[test]
fn synthetic_mistral_large3_cpu_matches_llama_cpp() {
    let tmp = TempGguf::write("ml3-oracle-cpu", &mistral_large3_model());
    let model = load_kv(&tmp, ORACLE_KV);
    for OracleRun {
        tokens,
        logits: want,
    } in ML3_ORACLE.runs()
    {
        let got = model.prefill_logits_cpu(&tokens).expect("cpu prefill");
        let err = max_abs_diff(&got, &want);
        println!(
            "synthetic mistral-large-3 cpu at {} tokens: max |logit diff| {err:e} against \
             llama.cpp",
            tokens.len()
        );
        assert!(
            err < ORACLE_MAX_ABS,
            "infr's CPU misses llama.cpp by {err} at {} tokens on the synthetic Mistral-Large-3",
            tokens.len()
        );
    }
}

/// The `Op::AttnTemp` ops a CPU prefill of `prompt` on `tmp`'s model ran, as `(rows, pos)`, with
/// its logits, at the prefill chunk height `ubatch` (`None`: the default).
fn ml3_attn_temps(
    tmp: &TempGguf,
    prompt: &[u32],
    ubatch: Option<usize>,
) -> (Vec<f32>, Vec<(u32, u32)>) {
    use infr_cpu::op_tap::{self, TappedOp};
    let mut cfg = env_cfg();
    if let Some(rows) = ubatch {
        cfg.device.ubatch = Some(rows);
        cfg.device.ubatch_specified = true;
    }
    let model = load_with(tmp, cfg);
    op_tap::start();
    let logits = model.prefill_logits_cpu(prompt);
    let temps = op_tap::take()
        .into_iter()
        .filter_map(|o| match o {
            TappedOp::AttnTemp { rows, pos } => Some((rows, pos)),
            _ => None,
        })
        .collect();
    (logits.expect("cpu prefill"), temps)
}

/// **A chunk that straddles the temperature length matches one row at a time within float
/// rounding.** The runner gives `Op::AttnTemp` a chunk's first position and the kernel steps it per
/// row, so a chunk whose rows sit on both sides of the length must give each row its own factor.
/// Single-row MLA steps (`batch == 1`) fold that scalar factor into `Op::Mla::scale` instead of
/// emitting `Op::AttnTemp`, so the one-row path runs zero `Op::AttnTemp` ops and differs from the
/// multi-row `Op::AttnTemp` path only by float rounding (`(f * q) · k * scale` vs
/// `q · k * (scale * f)`).
#[test]
fn synthetic_mistral_large3_straddling_chunk_matches_one_row_at_a_time() {
    let tmp = TempGguf::write("ml3-straddle", &mistral_large3_quantized_model());
    let prompt = oracle_prompt(*ML3_PROMPT_LENS.last().expect("lengths"));
    let len = ML3_TEMP_LENGTH;
    let (chunked, temps) = ml3_attn_temps(&tmp, &prompt, None);
    println!("mistral-large-3 chunked AttnTemp (rows, pos): {temps:?}");
    assert!(
        temps.iter().all(|&(rows, pos)| pos + rows > len),
        "an AttnTemp ran wholly before the temperature length: {temps:?}"
    );
    assert!(
        temps.iter().any(|&(rows, pos)| rows > 1 && pos < len),
        "no multi-row AttnTemp straddled the temperature length: {temps:?}"
    );
    let (rows, temps) = ml3_attn_temps(&tmp, &prompt, Some(1));
    assert!(
        temps.is_empty(),
        "one-row MLA steps should fold temperature into Op::Mla::scale instead of emitting \
         Op::AttnTemp: {temps:?}"
    );
    let dv = max_abs_diff(&chunked, &rows);
    println!("mistral-large-3 straddling chunk vs one row at a time: max|Δ| = {dv:e}");
    assert!(
        dv < ORACLE_MAX_ABS,
        "a straddling chunk moved the logits by {dv} beyond float rounding ({ORACLE_MAX_ABS})"
    );
}

/// **Single-row MLA decode past the temperature length emits zero `Op::AttnTemp` ops and matches
/// the multi-row straddling-chunk CPU prefill and llama.cpp reference within float rounding.**
#[test]
fn synthetic_mistral_large3_single_row_decode_folds_temperature_and_matches_prefill() {
    use infr_cpu::op_tap::{self, TappedOp};
    use infr_llama::seam::{ForcedOn, PrefillHead};

    let prompt = oracle_prompt(*ML3_PROMPT_LENS.last().expect("lengths"));
    let split = ML3_TEMP_LENGTH as usize - 2;

    // Quantized model: multi-row straddling-chunk prefill vs prefill-below-floor + single-row
    // decode steps crossing and passing `ML3_TEMP_LENGTH`.
    let qtmp = TempGguf::write("ml3-decode-fold-q8", &mistral_large3_quantized_model());
    let qmodel = load(&qtmp);
    let prefill_ref = qmodel.prefill_logits_cpu(&prompt).expect("cpu prefill");

    op_tap::start();
    let decoded = qmodel
        .forced_logits(
            ForcedOn::Cpu,
            |_| {},
            &prompt[..split],
            prompt.len() - split + 1,
            PrefillHead::Off,
            None,
            |step, _| *prompt.get(split + step).unwrap_or(&0),
        )
        .expect("cpu forced decode");
    assert_eq!(decoded.positions.last().copied(), Some(prompt.len() - 1));
    let ops = op_tap::take();
    let attn_temps: Vec<(u32, u32)> = ops
        .iter()
        .filter_map(|o| match *o {
            TappedOp::AttnTemp { rows, pos } => Some((rows, pos)),
            _ => None,
        })
        .collect();
    assert!(
        attn_temps.is_empty(),
        "single-row MLA decode past the temperature length emitted Op::AttnTemp: {attn_temps:?}"
    );
    assert!(
        ops.iter().any(|o| matches!(o, TappedOp::Mla { rows: 1 })),
        "decode path did not execute single-row Op::Mla"
    );
    let last_decode = decoded
        .logits
        .chunks(decoded.vocab)
        .last()
        .expect("final decode logits");
    let dv = max_abs_diff(last_decode, &prefill_ref);
    println!("mistral-large-3 single-row decode vs straddling-chunk prefill: max|Δ| = {dv:e}");
    assert!(
        dv < ORACLE_MAX_ABS,
        "single-row MLA decode diverged from straddling-chunk prefill by {dv}"
    );

    // Oracle model at `ORACLE_KV`: single-row decode past `ML3_TEMP_LENGTH` matches llama.cpp's
    // reference logits within `ORACLE_MAX_ABS`.
    let otmp = TempGguf::write("ml3-decode-fold-oracle", &mistral_large3_model());
    let omodel = load_kv(&otmp, ORACLE_KV);
    let want = ML3_ORACLE
        .runs()
        .into_iter()
        .last()
        .expect("final oracle run");
    assert_eq!(want.tokens, prompt);
    op_tap::start();
    let oracle_decoded = omodel
        .forced_logits(
            ForcedOn::CpuReference,
            |_| {},
            &prompt[..split],
            prompt.len() - split + 1,
            PrefillHead::Off,
            None,
            |step, _| *prompt.get(split + step).unwrap_or(&0),
        )
        .expect("cpu reference forced decode");
    assert_eq!(
        oracle_decoded.positions.last().copied(),
        Some(prompt.len() - 1)
    );
    let oracle_temps: Vec<(u32, u32)> = op_tap::take()
        .into_iter()
        .filter_map(|o| match o {
            TappedOp::AttnTemp { rows, pos } => Some((rows, pos)),
            _ => None,
        })
        .collect();
    assert!(
        oracle_temps.is_empty(),
        "one-row oracle decode emitted Op::AttnTemp: {oracle_temps:?}"
    );
    let oracle_last = oracle_decoded
        .logits
        .chunks(oracle_decoded.vocab)
        .last()
        .expect("final decode logits");
    let err = max_abs_diff(oracle_last, &want.logits);
    println!("mistral-large-3 single-row decode vs llama.cpp oracle: max|Δ| = {err:e}");
    assert!(
        err < ORACLE_MAX_ABS,
        "single-row MLA decode missed llama.cpp by {err}"
    );
}

/// [`synthetic_mistral_large3_straddling_chunk_matches_one_row_at_a_time`] on Vulkan, where
/// `attn_temp.comp` steps the position per row: the quantized model's default prefill, one
/// multi-row chunk across the length (checked on the CPU through the op tap; the tap is CPU-only),
/// against the same model one row per graph, at [`ML3_VULKAN_MAX_ABS`]: the two agree within float
/// rounding (`(f * q) · k * scale` on the chunked `Op::AttnTemp` path vs `q · k * (scale * f)` on
/// the one-row folded `Op::Mla::scale` path). The bound holds because this file's expert width is
/// narrower than the batched expert GEMMs' column tile, which sends the chunked run's MoE to the
/// same small-m path the one-row run takes (and caps its chunk); if those kernels gain partial-tile
/// support, the chunked run moves to int8 activations and this bound will need revisiting. Against
/// the CPU they are int8-activation rounding apart, too far to judge the mapping.
#[cfg(not(target_os = "macos"))]
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn gpu_synthetic_mistral_large3_straddling_chunk_matches_one_row_at_a_time() {
    let _lk = gpu_serial_lock();
    let tmp = TempGguf::write("ml3-straddle-vk", &mistral_large3_quantized_model());
    let prompt = oracle_prompt(*ML3_PROMPT_LENS.last().expect("lengths"));
    let (_, temps) = ml3_attn_temps(&tmp, &prompt, None);
    assert!(
        temps
            .iter()
            .any(|&(rows, pos)| rows > 1 && pos < ML3_TEMP_LENGTH && pos + rows > ML3_TEMP_LENGTH),
        "no chunk straddles the temperature length: {temps:?}"
    );
    let chunked = load(&tmp)
        .prefill_logits_vulkan(&prompt)
        .expect("vulkan prefill");
    let mut cfg = env_cfg();
    cfg.device.ubatch = Some(1);
    cfg.device.ubatch_specified = true;
    let rows = load_with(&tmp, cfg)
        .prefill_logits_vulkan(&prompt)
        .expect("vulkan prefill");
    let dv = max_abs_diff(&chunked, &rows);
    println!("mistral-large-3 vulkan straddling chunk vs one row at a time: max|Δ| = {dv:e}");
    assert!(
        dv < ML3_VULKAN_MAX_ABS,
        "a straddling chunk moved the Vulkan logits by {dv}"
    );
}

/// The bound on Vulkan's logits against the CPU's at the f16 KV cache Vulkan's MLA kernel reads,
/// and against its own at another chunk height: the same arithmetic and the same cache roundings,
/// so only reassociation separates them.
#[cfg(not(target_os = "macos"))]
const ML3_VULKAN_MAX_ABS: f32 = 2e-4;

/// The bound on Vulkan's logits against llama.cpp's: Vulkan's MLA cache is f16 and the oracle's
/// f32, so this is the f16 cache's rounding, recorded in the fixture header by the CPU at f16.
#[cfg(not(target_os = "macos"))]
const ML3_VULKAN_ORACLE_MAX_ABS: f32 = 1e-2;

/// [`synthetic_mistral_large3_cpu_matches_llama_cpp`] on Vulkan, where `Op::AttnTemp` runs
/// `attn_temp.comp` on the prefill chunk and on every decode step. Vulkan's MLA reads an f16 cache
/// only, so it is held tightly to the CPU at that cache, and to llama.cpp at the f16 cache's own
/// distance from it.
#[cfg(not(target_os = "macos"))]
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn gpu_synthetic_mistral_large3_matches_llama_cpp() {
    let _lk = gpu_serial_lock();
    let tmp = TempGguf::write("ml3-oracle-vk", &mistral_large3_model());
    let model = load_kv(&tmp, "f16");
    for OracleRun {
        tokens,
        logits: want,
    } in ML3_ORACLE.runs()
    {
        let len = tokens.len();
        let got = model
            .prefill_logits_vulkan(&tokens)
            .expect("vulkan prefill");
        let cpu = model.prefill_logits_cpu(&tokens).expect("cpu prefill");
        let (to_cpu, to_oracle) = (max_abs_diff(&got, &cpu), max_abs_diff(&got, &want));
        println!(
            "synthetic mistral-large-3 vulkan at {len} tokens: max |logit diff| {to_cpu:e} against \
             the CPU at f16 KV, {to_oracle:e} against llama.cpp"
        );
        assert!(
            to_cpu < ML3_VULKAN_MAX_ABS,
            "Vulkan misses the CPU by {to_cpu} at {len} tokens on the synthetic Mistral-Large-3"
        );
        assert!(
            to_oracle < ML3_VULKAN_ORACLE_MAX_ABS,
            "Vulkan misses llama.cpp by {to_oracle} at {len} tokens on the synthetic \
             Mistral-Large-3"
        );
    }
}

/// **Below its length the temperature changes nothing, to the bit; past it, it changes the
/// output.** Every factor is exactly 1 until a position reaches the temperature length, and the
/// runner emits no `Op::AttnTemp` for a batch wholly before it, so a prompt that ends there must
/// give the same logits as the file with the temperature off: the context the file used to be
/// capped at keeps the numbers it had. Past it the two must differ, or the temperature never ran.
fn temperature_is_inert_before_its_length(
    logits: impl Fn(&str, &SyntheticModel, &[u32]) -> Vec<f32>,
) {
    let below = oracle_prompt(ML3_TEMP_LENGTH as usize);
    let on = logits("ml3-on-below", &mistral_large3_model(), &below);
    let off = logits(
        "ml3-off-below",
        &mistral_large3_without_temperature(),
        &below,
    );
    let dv = max_abs_diff(&on, &off);
    println!("mistral-large-3 temperature on vs off below its length: max|Δ| = {dv:e}");
    assert_eq!(
        dv, 0.0,
        "the temperature moved the logits before its length"
    );

    let past = oracle_prompt(*ML3_PROMPT_LENS.last().expect("lengths"));
    assert_moves(
        "mistral-large-3 temperature on vs off past its length",
        &logits("ml3-on-past", &mistral_large3_model(), &past),
        &logits("ml3-off-past", &mistral_large3_without_temperature(), &past),
        "the attention temperature",
    );
}

#[test]
fn synthetic_mistral_large3_temperature_is_inert_before_its_length() {
    temperature_is_inert_before_its_length(cpu_logits_of);
}

#[cfg(not(target_os = "macos"))]
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn gpu_synthetic_mistral_large3_temperature_is_inert_before_its_length() {
    let _lk = gpu_serial_lock();
    temperature_is_inert_before_its_length(|tag, model, prompt| {
        let tmp = TempGguf::write(tag, model);
        load(&tmp)
            .prefill_logits_vulkan(prompt)
            .expect("vulkan prefill")
    });
}

/// The command that regenerates [`ML3_ORACLE`]'s file.
const ML3_REGENERATE: &str = "INFR_LLAMA_DEBUG=<llama-debug> INFR_LLAMA_FIXTURE_OUT=<dir> cargo \
                              test -p infr-llama --test synthetic_deepseek2 -- --ignored \
                              synthetic_mistral_large3_regenerate_llama_cpp_fixture";

/// **The checked-in llama.cpp data was made from the file [`mistral_large3_model`] writes today.**
#[test]
fn synthetic_mistral_large3_llama_cpp_fixture_matches_its_gguf() {
    ML3_ORACLE.assert_made_from(&mistral_large3_model());
}

/// Recompute [`ML3_ORACLE`]'s file ([`Oracle::regenerate_from`]), with what infr's CPU measured
/// against it.
#[test]
#[ignore = "recomputes the llama.cpp fixture: needs INFR_LLAMA_DEBUG (a llama-debug binary)"]
fn synthetic_mistral_large3_regenerate_llama_cpp_fixture() {
    let model = mistral_large3_model();
    let tmp = TempGguf::write("ml3-oracle-ours", &model);
    let ours = load_kv(&tmp, ORACLE_KV);
    let ours_f16 = load_kv(&tmp, "f16");
    let tmp_off = TempGguf::write("ml3-oracle-off", &mistral_large3_without_temperature());
    let ours_off = load_kv(&tmp_off, ORACLE_KV);
    ML3_ORACLE.regenerate_from(
        "ml3-oracle",
        &model,
        "# llama.cpp logits for the synthetic Mistral-Large-3-shaped deepseek2 model\n\
         # (`mistral_large3_model` in synthetic_deepseek2/mistral_large3.rs) at the last position \
         of each prompt,\n\
         # one per vocabulary id.\n",
        |ids, logits| {
            let cpu = ours.prefill_logits_cpu(ids).expect("cpu prefill");
            let off = ours_off.prefill_logits_cpu(ids).expect("cpu prefill");
            let f16 = ours_f16.prefill_logits_cpu(ids).expect("cpu prefill");
            format!(
                "infr CPU at {} tokens: max |logit diff| {:e}; with the temperature off {:e}; \
                 at an f16 KV cache {:e}",
                ids.len(),
                max_abs_diff(&cpu, logits),
                max_abs_diff(&off, logits),
                max_abs_diff(&f16, logits)
            )
        },
    );
}
