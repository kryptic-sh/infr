//! Mistral-Large-3's attention temperature, against llama.cpp.

use super::*;
use std::fmt::Write as _;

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

/// The llama.cpp logits for [`mistral_large3_model`] at each of [`ML3_PROMPT_LENS`].
const ML3_ORACLE_FIXTURE: &str = "tests/fixtures/synthetic_mistral_large3_llama_cpp.txt";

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
    m = with_meta(
        m,
        "tokenizer.ggml.tokens",
        Meta::StrArr(
            (0..d.vocab as u32)
                .map(|i| token_text(i).to_string())
                .collect(),
        ),
    );
    m = with_new_meta(m, "tokenizer.ggml.add_bos_token", Meta::Bool(false));
    // The absorbed-MLA cache shape every DeepSeek converter writes (`DeepseekV2Model`): one KV
    // head of one `[latent | rope]` key row, with the latent as the value. llama.cpp sizes its
    // cache from them; infr derives all three from the MLA keys.
    m = with_new_meta(m, &k("attention.head_count_kv"), Meta::U32(1));
    m = with_new_meta(m, &k("attention.key_length"), Meta::U32(d.kv_row() as u32));
    m = with_new_meta(
        m,
        &k("attention.value_length"),
        Meta::U32(d.kv_lora_rank as u32),
    );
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

/// The byte length and FNV-1a digest of `model`'s GGUF, as the fixture's `# gguf:` line records.
fn ml3_gguf_identity(model: &SyntheticModel) -> String {
    let bytes = model.to_gguf_bytes();
    format!(
        "{} bytes, fnv1a64 {:#018x}",
        bytes.len(),
        infr_testkit::gguf::fnv1a64(&bytes)
    )
}

/// One llama.cpp run in the fixture: the prompt ids and the last position's logits.
struct Ml3Run {
    tokens: Vec<u32>,
    logits: Vec<f32>,
}

/// The fixture's `# gguf:` identity and its runs: `# tokens:` lists a run's prompt ids, and the
/// value lines after it are its logits.
fn read_ml3_fixture() -> (String, Vec<Ml3Run>) {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(ML3_ORACLE_FIXTURE);
    let text =
        std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    let mut identity = None;
    let mut runs: Vec<Ml3Run> = Vec::new();
    for line in text.lines() {
        if let Some(id) = line.strip_prefix("# gguf: ") {
            identity = Some(id.to_string());
        } else if let Some(ids) = line.strip_prefix("# tokens:") {
            runs.push(Ml3Run {
                tokens: ids
                    .split_whitespace()
                    .map(|t| t.parse().expect("a token id"))
                    .collect(),
                logits: Vec::new(),
            });
        } else if !line.starts_with('#') && !line.trim().is_empty() {
            runs.last_mut()
                .unwrap_or_else(|| panic!("{}: a logit before any `# tokens:`", path.display()))
                .logits
                .push(line.trim().parse().expect("a logit"));
        }
    }
    let identity = identity.unwrap_or_else(|| panic!("{} names no `# gguf:`", path.display()));
    (identity, runs)
}

/// The fixture's runs, checked to be for [`ML3_PROMPT_LENS`]' prompts and the model's vocabulary.
fn ml3_oracle_runs() -> Vec<Ml3Run> {
    let (_, runs) = read_ml3_fixture();
    let lens: Vec<usize> = runs.iter().map(|r| r.tokens.len()).collect();
    assert_eq!(lens, ML3_PROMPT_LENS, "the fixture is for other lengths");
    let vocab = ds2_dims(N_GROUPS, N_GROUPS_USED, None).vocab;
    for Ml3Run { tokens, logits } in &runs {
        assert_eq!(
            *tokens,
            ml3_prompt(tokens.len()),
            "the fixture is for another prompt"
        );
        assert_eq!(logits.len(), vocab, "the fixture is for another vocabulary");
    }
    runs
}

/// The KV cache format the oracle runs at, on both engines, by the name llama.cpp's
/// `--cache-type-k`/`--cache-type-v` and infr's `kv.type_k`/`kv.type_v` share: f32, so that what
/// separates them is summation order and not where each rounds its cache to f16. infr's CPU MLA
/// arm reads it natively; llama.cpp also runs with flash attention off, whose CPU path rounds the
/// query to f16.
const ML3_ORACLE_KV: &str = "f32";

/// [`load`] with both KV sides pinned to the format named `kv`.
fn load_kv(tmp: &TempGguf, kv: &str) -> infr_llama::SeamModel {
    let mut cfg = env_cfg();
    let dt = infr_core::budget::parse_kv_dtype(kv).expect("a KV format name");
    cfg.kv.type_k = Some(dt);
    cfg.kv.type_k_specified = true;
    cfg.kv.type_v = Some(dt);
    cfg.kv.type_v_specified = true;
    load_with(tmp, cfg)
}

/// The bound on infr's CPU logits against llama.cpp's on the Mistral-Large-3-shaped file, both at
/// [`ML3_ORACLE_KV`]. The fixture header records the gaps measured when the data was made, and the
/// gap the temperature itself makes, which this bound separates by orders of magnitude.
const ML3_ORACLE_MAX_ABS: f32 = 1e-4;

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
    let model = load_kv(&tmp, ML3_ORACLE_KV);
    for Ml3Run {
        tokens,
        logits: want,
    } in ml3_oracle_runs()
    {
        let got = model.prefill_logits_cpu(&tokens).expect("cpu prefill");
        let err = max_abs_diff(&got, &want);
        println!(
            "synthetic mistral-large-3 cpu at {} tokens: max |logit diff| {err:e} against \
             llama.cpp",
            tokens.len()
        );
        assert!(
            err < ML3_ORACLE_MAX_ABS,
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

/// **A chunk that straddles the temperature length computes what one row at a time does, to the
/// bit.** The runner gives `Op::AttnTemp` a chunk's first position and the kernel steps it per row,
/// so a chunk whose rows sit on both sides of the length must give each row its own factor. The
/// llama.cpp oracle cannot see that mapping: its f32 expert banks have no batched MoE kernel, so
/// every token there is a one-row graph, and with quantized banks llama.cpp and infr round the
/// expert activations differently, too far apart to judge it. So the quantized model's default
/// prefill (one multi-row chunk across the length, checked through the op tap) is held to the same
/// model prefilled one row per graph (`device.ubatch` 1), the path the oracle does check. The CPU
/// computes every row the same way whatever the chunk, so the two agree exactly unless the rows
/// got the wrong positions.
#[test]
fn synthetic_mistral_large3_straddling_chunk_matches_one_row_at_a_time() {
    let tmp = TempGguf::write("ml3-straddle", &mistral_large3_quantized_model());
    let prompt = ml3_prompt(*ML3_PROMPT_LENS.last().expect("lengths"));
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
        temps.iter().all(|&(rows, _)| rows == 1),
        "the one-row prefill ran a multi-row AttnTemp: {temps:?}"
    );
    let dv = max_abs_diff(&chunked, &rows);
    println!("mistral-large-3 straddling chunk vs one row at a time: max|Δ| = {dv:e}");
    assert_eq!(dv, 0.0, "a straddling chunk moved the logits");
}

/// [`synthetic_mistral_large3_straddling_chunk_matches_one_row_at_a_time`] on Vulkan, where
/// `attn_temp.comp` steps the position per row: the quantized model's default prefill, one
/// multi-row chunk across the length (checked on the CPU through the op tap; the tap is CPU-only),
/// against the same model one row per graph, at
/// [`ML3_VULKAN_MAX_ABS`]: the two agree exactly on the discrete GPU and to reassociation on the
/// integrated one (measured). The bound holds because this file's expert width is narrower than
/// the batched expert GEMMs' column tile, which sends the chunked run's MoE to the same small-m
/// path the one-row run takes (and caps its chunk); if those kernels gain partial-tile support, the
/// chunked run moves to int8 activations and this bound will need revisiting. Against the CPU they
/// are int8-activation rounding apart, too far to judge the mapping.
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn gpu_synthetic_mistral_large3_straddling_chunk_matches_one_row_at_a_time() {
    let _lk = gpu_serial_lock();
    let tmp = TempGguf::write("ml3-straddle-vk", &mistral_large3_quantized_model());
    let prompt = ml3_prompt(*ML3_PROMPT_LENS.last().expect("lengths"));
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
const ML3_VULKAN_MAX_ABS: f32 = 2e-4;

/// The bound on Vulkan's logits against llama.cpp's: Vulkan's MLA cache is f16 and the oracle's
/// f32, so this is the f16 cache's rounding, recorded in the fixture header by the CPU at f16.
const ML3_VULKAN_ORACLE_MAX_ABS: f32 = 1e-2;

/// [`synthetic_mistral_large3_cpu_matches_llama_cpp`] on Vulkan, where `Op::AttnTemp` runs
/// `attn_temp.comp` on the prefill chunk and on every decode step. Vulkan's MLA reads an f16 cache
/// only, so it is held tightly to the CPU at that cache, and to llama.cpp at the f16 cache's own
/// distance from it.
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn gpu_synthetic_mistral_large3_matches_llama_cpp() {
    let _lk = gpu_serial_lock();
    let tmp = TempGguf::write("ml3-oracle-vk", &mistral_large3_model());
    let model = load_kv(&tmp, "f16");
    for Ml3Run {
        tokens,
        logits: want,
    } in ml3_oracle_runs()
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
    let below = ml3_prompt(ML3_TEMP_LENGTH as usize);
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

    let past = ml3_prompt(*ML3_PROMPT_LENS.last().expect("lengths"));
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

/// The command that regenerates [`ML3_ORACLE_FIXTURE`].
const ML3_REGENERATE: &str = "INFR_LLAMA_DEBUG=<llama-debug> INFR_LLAMA_FIXTURE_OUT=<dir> cargo \
                              test -p infr-llama --test synthetic_deepseek2 -- --ignored \
                              synthetic_mistral_large3_regenerate_llama_cpp_fixture";

/// **The checked-in llama.cpp data was made from the file [`mistral_large3_model`] writes today.**
/// A change to the builder or to the testkit's GGUF writer that moves a byte of the file fails
/// here, rather than leaving infr scored against data for another model.
#[test]
fn synthetic_mistral_large3_llama_cpp_fixture_matches_its_gguf() {
    let (identity, _) = read_ml3_fixture();
    assert_eq!(
        identity,
        ml3_gguf_identity(&mistral_large3_model()),
        "{ML3_ORACLE_FIXTURE} was made from another GGUF; regenerate it with `{ML3_REGENERATE}`"
    );
}

/// Recompute [`ML3_ORACLE_FIXTURE`]: write the synthetic GGUF, run `llama-debug --save-logits` on
/// each prompt's text (the binary `INFR_LLAMA_DEBUG` names), check llama.cpp tokenized it to
/// exactly those ids, and record its last-position logits with the build's version line, the
/// command, the file's identity, and what infr's CPU measured against them. The result is compared
/// with the checked-in file, or written into the directory `INFR_LLAMA_FIXTURE_OUT` names, so
/// running every ignored test with llama.cpp configured never rewrites the tree. Without
/// `INFR_LLAMA_DEBUG` it returns at once.
#[test]
#[ignore = "recomputes the llama.cpp fixture: needs INFR_LLAMA_DEBUG (a llama-debug binary)"]
fn synthetic_mistral_large3_regenerate_llama_cpp_fixture() {
    use infr_testkit::llama_cpp::{
        llama_cpp_version, llama_debug_logits, run_headless, write_or_compare_fixture,
    };
    let Ok(exe) = std::env::var("INFR_LLAMA_DEBUG") else {
        eprintln!("skip: INFR_LLAMA_DEBUG not set");
        return;
    };
    let model = mistral_large3_model();
    let tmp = TempGguf::write("ml3-oracle", &model);
    let version = llama_cpp_version(&exe);
    let ours = load_kv(&tmp, ML3_ORACLE_KV);
    let ours_f16 = load_kv(&tmp, "f16");
    let tmp_off = TempGguf::write("ml3-oracle-off", &mistral_large3_without_temperature());
    let ours_off = load_kv(&tmp_off, ML3_ORACLE_KV);
    let kv = ML3_ORACLE_KV;
    // Flash attention off: llama.cpp's CPU flash path rounds the query to f16, which put the two
    // engines 4e-3 apart where the f32 path leaves them 4e-6 apart (measured at generation). No
    // device: a build with a GPU backend would otherwise offload and compute other bits than the
    // CPU-only build the data was made with, and compare mode needs identical data lines.
    let args: [&std::ffi::OsStr; 8] = [
        "--cache-type-k".as_ref(),
        kv.as_ref(),
        "--cache-type-v".as_ref(),
        kv.as_ref(),
        "--flash-attn".as_ref(),
        "off".as_ref(),
        "--device".as_ref(),
        "none".as_ref(),
    ];
    // The build's own device list, recorded so a regeneration on another build can be told apart.
    let devices: String = run_headless(&exe, &["--list-devices".as_ref()])
        .lines()
        .skip_while(|l| !l.starts_with("Available devices"))
        .map(|l| format!("#   {}\n", l.trim()))
        .collect();
    let mut header = format!(
        "# llama.cpp logits for the synthetic Mistral-Large-3-shaped deepseek2 model\n\
         # (`mistral_large3_model` in synthetic_deepseek2/mistral_large3.rs) at the last position of each prompt,\n\
         # one per vocabulary id.\n\
         # llama.cpp {version}, run on the CPU (`--device none`); `llama-debug --list-devices`:\n\
         {devices}\
         # Regenerate: {ML3_REGENERATE}\n\
         # which runs: llama-debug -m <synthetic gguf> -p <prompt as text> --save-logits \
         --logits-output-dir <dir> --cache-type-k {kv} --cache-type-v {kv} \
         --flash-attn off --device none\n\
         # gguf: {}\n",
        ml3_gguf_identity(&model)
    );
    let mut body = String::new();
    for len in ML3_PROMPT_LENS {
        let ids = ml3_prompt(len);
        let prompt: String = ids.iter().map(|&id| token_text(id)).collect();
        let (tokens, logits) = llama_debug_logits(&exe, tmp.path(), &prompt, &args);
        assert_eq!(tokens, ids, "llama.cpp tokenized the prompt differently");
        assert!(
            logits.iter().all(|v| v.is_finite()),
            "non-finite llama.cpp logits"
        );
        let cpu = ours.prefill_logits_cpu(&ids).expect("cpu prefill");
        let off = ours_off.prefill_logits_cpu(&ids).expect("cpu prefill");
        let f16 = ours_f16.prefill_logits_cpu(&ids).expect("cpu prefill");
        let _ = writeln!(
            header,
            "# infr CPU at {len} tokens: max |logit diff| {:e}; with the temperature off {:e}; \
             at an f16 KV cache {:e}",
            max_abs_diff(&cpu, &logits),
            max_abs_diff(&off, &logits),
            max_abs_diff(&f16, &logits)
        );
        let ids: Vec<String> = tokens.iter().map(u32::to_string).collect();
        let _ = writeln!(body, "# tokens: {}", ids.join(" "));
        for v in &logits {
            let _ = writeln!(body, "{v}");
        }
    }
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(ML3_ORACLE_FIXTURE);
    let text = format!("{header}{body}");
    if let Some(written) = write_or_compare_fixture(&path, &text) {
        println!("wrote {}", written.display());
    }
    print!("{header}");
}
