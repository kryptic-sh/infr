//! Synthetic-GGUF harness: a tiny but structurally complete `deepseek2` model, built in memory,
//! written to a temp file, and driven through the REAL loader (`Config::from_gguf`) and the REAL
//! seam — on CPU unconditionally, and on Vulkan behind `#[ignore]`.
//!
//! # Why this exists
//!
//! `docs/models/deepseek.md` § "Why this order": stages 3 (`deepseek32`/V3.2) and 4 (`deepseek4`/V4) have
//! **no model small enough to develop against** — V3.2 is 671B and V4-Flash's smallest quant is
//! 82.5 GB — so "stages 1–2 must leave behind MLA and MoE-routing pieces that are independently
//! tested". Two pieces stage 3 inherits verbatim are reached by no test on a
//! real model: **group-limited routing** (`n_expert_groups > 1`) and the **`exp_probs_b`
//! router bias**. V2-Lite — the only DeepSeek small enough to run here — ships
//! `expert_group_count = 1` and carries no bias tensor, so both branches were exercised only by
//! `seam_op_parity/moe.rs`'s op-level `moe_groups_bias_parity`, never through a model load.
//!
//! This test crate closes that: the routing metadata and the bias tensor come off DISK, through
//! `Config::from_gguf` and the `wload`/`wpush`/emit lockstep in `seam/runner/weight_order.rs` and
//! `seam/runner/ffn.rs`, into a real prefill on both backends.
//!
//! # Adding an architecture
//!
//! The arch-agnostic part lives in `infr_testkit::gguf`: [`Meta`] (the GGUF value types it
//! writes), [`TensorSpec`] + [`Fill`] (name, ggml-order shape, deterministic values),
//! [`SyntheticModel`] (the whole file as data) and its writer, and [`TempGguf`].
//!
//! Stage 3 (`deepseek32`/V3.2) took that offer and found it could reuse more: V3.2 IS deepseek2's
//! absorbed MLA plus a lightning indexer, so rather than a second model function listing the same
//! thirty tensors, [`mla_model`] gained an `arch` parameter (every model key is `{arch}.`-prefixed)
//! and an optional [`IndexerDims`]. `synthetic_deepseek32_is_deepseek2_plus_the_indexer` then
//! ASSERTS the containment the sharing assumes. A future arch that is not a DeepSeek-MLA variant
//! should write its own function instead — the `infr_testkit::gguf` harness is still what it reuses.
//!
//! Stage 4 (`deepseek4`/V4) is that arch, and it took the second offer: [`dsv4_model`] is a sibling
//! of [`mla_model`], not a parameterisation of it. V4 is not MLA — no `kv_lora_rank`, no
//! `wk_b`/`wv_b` — and its per-layer tensor set is decided by `compress_ratios[il]`, so threading it
//! through the shared builder would mean a parameter per difference and an `Option` on most of the
//! shapes. What it DOES reuse is that harness plus the damaged-fixture helpers
//! ([`config_err`], [`without_tensor`], [`without_meta`]) and [`PROMPT`]. It lives in
//! `dsv4_fixture/mod.rs`, because the llama.cpp oracle in `synthetic_deepseek4_llama_cpp.rs`
//! builds the same file.
//!
//! The fill is seeded by the tensor NAME, not by its position in the file, which is what makes the
//! differential tests below valid: adding or removing `exp_probs_b.bias` changes that tensor and
//! nothing else, so two variants differ only in the thing under test.
//!
//! ```text
//! cargo test -p infr-llama --test synthetic_deepseek2
//! cargo test -p infr-llama --test synthetic_deepseek2 -- --include-ignored   # + Vulkan
//! ```

#[path = "../dsv4_fixture/mod.rs"]
mod dsv4_fixture;
use dsv4_fixture::llama_fixture::{max_abs_diff, token_text};
use dsv4_fixture::mla_fixture::{Ds2Dims, mla_model};

use dsv4_fixture::{Dsv4Dims, IndexerDims, dsv4_dims, dsv4_indexer, dsv4_model};
use infr_core::WeightSource;
use infr_testkit::gguf::{Fill, Meta, SyntheticModel, TempGguf, TensorSpec};

// ─── the deepseek2 model description ─────────────────────────────────────────────

/// The synthetic model's dimensions. Small, but every MLA relationship holds and every width the
/// Vulkan kernels constrain is legal: the expert id-GEMV decodes 32-element sub-blocks, so `n_embd`
/// and `n_ff_exp` are ≥ 32 and multiples of 32; `mla.comp` packs the f16 KV row two-per-`uint`, so
/// `kv_row()` is even. `qk_nope`, `kv_lora_rank` and `value_length_mla` are deliberately three
/// DIFFERENT numbers, so `wk_b` `[qk_nope, kv_lora, n_head]` and `wv_b` `[kv_lora, v_head, n_head]`
/// have different shapes — swapping them (the classic MLA porting bug, `docs/models/deepseek.md` § Stage
/// 2) cannot go unnoticed the way it would if the dims coincided as they do on V2-Lite/V3.
fn ds2_dims(n_groups: usize, n_groups_used: usize, exp_probs_b: Option<Vec<f32>>) -> Ds2Dims {
    Ds2Dims {
        n_layer: 3,
        n_layer_nextn: 0,
        rms_eps: 1e-6,
        n_dense_lead: 1,
        n_embd: 64,
        n_head: 2,
        n_ff: 64,
        vocab: 64,
        q_lora_rank: 32,
        kv_lora_rank: 32,
        qk_rope_dim: 16,
        key_length_mla: 64, // ⇒ qk_nope = 48
        value_length_mla: 48,
        n_expert: N_EXPERT,
        n_used: N_USED,
        n_ff_exp: 32,
        n_expert_shared: 1,
        n_groups,
        n_groups_used,
        exp_probs_b,
    }
}

/// [`mla_model`] as `deepseek2` — the arch every `deepseek2` test uses.
fn deepseek2_model(d: &Ds2Dims) -> SyntheticModel {
    mla_model(infr_llama::arch::DEEPSEEK2, d, None)
}

// ─── the routing cases ───────────────────────────────────────────────────────────

const N_EXPERT: usize = 16;
const N_USED: usize = 2;
const N_GROUPS: usize = 4;
const N_GROUPS_USED: usize = 2;

/// The router bias that FORCES group-limited routing to disagree with a flat top-k, for every
/// token, whatever the router logits are.
///
/// Gating is sigmoid, so every unbiased prob `p` is strictly inside `(0, 1)`; the selection score
/// is `p + bias` (bias affects SELECTION only). With four groups of four:
///
/// | group | experts | biased scores                | group score = top-2 sum |
/// | ----: | ------- | ---------------------------- | ----------------------- |
/// |     0 | 0–3     | e0 ∈ (9,10), rest ∈ (0,1)    | (9, 11)                 |
/// |     1 | 4–7     | e4,e5 ∈ (8,9), rest ∈ (0,1)  | (16, 18)                |
/// |     2 | 8–11    | e8,e9 ∈ (7,8), rest ∈ (0,1)  | (14, 16)                |
/// |     3 | 12–15   | all ∈ (0,1)                  | (0, 2)                  |
///
/// The four ranges are disjoint, so the group order is `1 > 2 > 0 > 3` unconditionally. The top
/// `expert_group_used_count = 2` groups are therefore `{1, 2}` — and group 0, which holds the
/// single highest-scoring expert in the whole layer, is MASKED OUT. So:
///
/// * grouped `top-2` = `{4, 5}` (their scores dominate e8/e9 and everything unbiased),
/// * flat `top-2` = `{0, 4 or 5}`.
///
/// **Expert 0 is routed if and only if group routing is off.** That is what makes
/// `synthetic_deepseek2_group_routing_changes_output` a test of the group mask rather than of the
/// weather: it cannot pass with `n_expert_groups = 1`, and it cannot pass if the mask is dropped.
///
/// It also pins the routing SET across backends, so the CPU-vs-Vulkan check measures arithmetic
/// rather than a routing near-tie flipping.
const FORCE_BIAS: [f32; N_EXPERT] = [
    9.0, 0.0, 0.0, 0.0, //
    8.0, 8.0, 0.0, 0.0, //
    7.0, 7.0, 0.0, 0.0, //
    0.0, 0.0, 0.0, 0.0,
];

/// A bias that is the SAME on every expert. It cannot change any selection — a flat top-k order is
/// invariant under a uniform shift, and every group's top-2 sum shifts by exactly `2×` the same
/// constant — so a correct implementation, which reads the returned weights from the UNBIASED
/// probs, must produce byte-identical logits to a model with no bias tensor at all. An
/// implementation that weights from the biased probs cannot: `(p+c)/Σ(p+c) ≠ p/Σp`.
const UNIFORM_BIAS: f32 = 0.25;

/// The prompt every case is prefilled with: raw token ids, no tokenizer round-trip (the synthetic
/// vocab spells nothing).
const PROMPT: &[u32] = &[3, 11, 5, 40, 27, 8, 61, 14];

fn force_bias() -> Vec<f32> {
    FORCE_BIAS.to_vec()
}

/// The canonical model: V3's routing shape (group-limited routing ON, a non-uniform router bias) at
/// toy dimensions.
fn grouped_model() -> SyntheticModel {
    deepseek2_model(&ds2_dims(N_GROUPS, N_GROUPS_USED, Some(force_bias())))
}

/// The canonical model with group routing DISABLED, exactly as a V2-era GGUF declares it
/// (`expert_group_count = 1`). Byte-identical in every other respect, bias included.
fn flat_model() -> SyntheticModel {
    deepseek2_model(&ds2_dims(1, 1, Some(force_bias())))
}

/// The canonical model with a UNIFORM bias — see [`UNIFORM_BIAS`].
fn uniform_bias_model() -> SyntheticModel {
    deepseek2_model(&ds2_dims(
        N_GROUPS,
        N_GROUPS_USED,
        Some(vec![UNIFORM_BIAS; N_EXPERT]),
    ))
}

/// The canonical model with NO `exp_probs_b` tensor at all — what V2-Lite ships.
fn no_bias_model() -> SyntheticModel {
    deepseek2_model(&ds2_dims(N_GROUPS, N_GROUPS_USED, None))
}

// ─── running them ────────────────────────────────────────────────────────────────

/// Serialize the Vulkan tests against each other: each `prefill_logits_vulkan` opens its own
/// device session, and cargo runs a binary's tests in parallel. Mirrors `cpu_backend/main.rs`'s
/// `test_serial_lock`, and poison-tolerant for the same reason.
#[cfg(not(target_os = "macos"))]
fn gpu_serial_lock() -> std::sync::MutexGuard<'static, ()> {
    static GPU_SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());
    GPU_SERIAL.lock().unwrap_or_else(|e| e.into_inner())
}

/// The config paths [`env_cfg`] reads from the environment beyond
/// [`infr_testkit::env_device_config`].
const ENV_CFG_PATHS: &[&str] = &[];

/// Name, once a process, the settings in the environment that [`env_cfg`] does not take: an A/B
/// by one of them would otherwise read as if it made no difference. Names only, since a value can
/// be a secret.
fn note_settings_left_out() {
    static NOTED: std::sync::Once = std::sync::Once::new();
    infr_testkit::note_env_settings_left_out(&NOTED, "synthetic_deepseek2", |path| {
        ENV_CFG_PATHS.contains(&path)
    });
}

/// [`env_cfg`] over an environment layer the caller parsed.
fn env_cfg_in(layer: &infr_core::config::PartialConfig) -> infr_llama::EngineConfig {
    infr_testkit::gpu_env::env_device_config_in(layer)
}

/// The shipped defaults plus the GPU knobs of the environment: which GPU the Vulkan cases run on
/// (`INFR_DEV`; unset keeps the backend's default) and [`infr_testkit::honour_env`]'s.
fn env_cfg() -> infr_llama::EngineConfig {
    note_settings_left_out();
    env_cfg_in(&infr_core::config::ConfigLayer::env().expect("test environment config"))
}

fn load_with(tmp: &TempGguf, cfg: infr_llama::EngineConfig) -> infr_llama::SeamModel {
    infr_llama::SeamModel::load_with(tmp.path(), None, std::sync::Arc::new(cfg))
        .expect("synthetic model load")
}

fn load(tmp: &TempGguf) -> infr_llama::SeamModel {
    load_with(tmp, env_cfg())
}

/// Prefill `prompt` on the CPU reference backend and return the last row's logits.
fn cpu_logits_of(tag: &str, model: &SyntheticModel, prompt: &[u32]) -> Vec<f32> {
    let tmp = TempGguf::write(tag, model);
    load(&tmp).prefill_logits_cpu(prompt).expect("cpu prefill")
}

/// [`cpu_logits_of`] at the shared [`PROMPT`].
fn cpu_logits(tag: &str, model: &SyntheticModel) -> Vec<f32> {
    cpu_logits_of(tag, model, PROMPT)
}

/// [`cpu_logits`]'s Vulkan twin.
#[cfg(not(target_os = "macos"))]
fn vulkan_logits(tag: &str, model: &SyntheticModel) -> Vec<f32> {
    let tmp = TempGguf::write(tag, model);
    load(&tmp)
        .prefill_logits_vulkan(PROMPT)
        .expect("vulkan prefill")
}

fn rms(v: &[f32]) -> f32 {
    (v.iter().map(|x| f64::from(*x) * f64::from(*x)).sum::<f64>() / v.len() as f64).sqrt() as f32
}

#[cfg(not(target_os = "macos"))]
fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let dot: f64 = a
        .iter()
        .zip(b)
        .map(|(x, y)| f64::from(*x) * f64::from(*y))
        .sum();
    let na: f64 = a
        .iter()
        .map(|x| f64::from(*x) * f64::from(*x))
        .sum::<f64>()
        .sqrt();
    let nb: f64 = b
        .iter()
        .map(|x| f64::from(*x) * f64::from(*x))
        .sum::<f64>()
        .sqrt();
    dot / (na * nb)
}

/// Assert the two runs produced materially different logits: a difference that is a real fraction
/// of the signal, not float noise on an identical computation. `mechanism` names what the two runs
/// were built to separate, so the failure says which code path did not execute.
fn assert_moves(what: &str, a: &[f32], b: &[f32], mechanism: &str) {
    let d = max_abs_diff(a, b);
    let scale = rms(a).max(rms(b));
    println!("{what}: max|Δ| = {d:e}  (logit rms {scale:e})");
    assert!(
        d > 0.01 * scale,
        "{what}: the two runs are indistinguishable (max|Δ| = {d:e}, logit rms {scale:e}) — \
         {mechanism} did not execute"
    );
}

/// Assert the two runs routed differently.
fn assert_routing_differs(what: &str, a: &[f32], b: &[f32]) {
    assert_moves(what, a, b, "the routing path under test");
}

/// Every variant's tensors as `(name, values)`, for comparing two variants' weights directly.
fn weights_of(m: &SyntheticModel) -> Vec<(String, Vec<f32>)> {
    m.tensors
        .iter()
        .map(|t| (t.name.clone(), t.values()))
        .collect()
}

/// How many keys the indexer keeps, when the case wants the top-k to actually RESTRICT attention.
/// [`PROMPT`] is 8 tokens, so at the prefill graph 5 of 8 keys survive, and the last prompt row —
/// the one the logits come from — sees 5 of its 8 causally-eligible keys.
const RESTRICT_TOP_K: usize = 5;

/// A `top_k` past every `kv_len` this harness can produce (prompt 8 + the one decode step). The
/// seam clamps to `min(top_k, kv_len)` exactly as `deepseek32.cpp` does, so every key is selected
/// and the mask is all-zero — the case that must reproduce the unrestricted answer.
const UNRESTRICTED_TOP_K: usize = 64;

/// V3.2's indexer at toy dimensions.
///
/// `head_size` is DELIBERATELY neither `qk_rope_dim` nor `2 * qk_rope_dim`, and `n_head` is not the
/// model's `n_head`: the indexer's four shaped tensors then have four distinct shapes, so a loader
/// that reached for the MLA head's dims instead of the indexer's could not still fit. `head_size =
/// 24` against `qk_rope_dim = 16` also puts the `[rope | nope]` split at 16/8 — llama.cpp writes the
/// nope view's offset as `row_size(nope)` where the layout means `row_size(rope)`, and the two
/// coincide only on V3.2's own 64/64 head, so running here at 16/8 exercises a geometry where the
/// two readings genuinely differ.
fn ds32_indexer() -> IndexerDims {
    IndexerDims {
        n_head: 4,
        head_size: 24,
        top_k: RESTRICT_TOP_K,
    }
}

/// The canonical `deepseek32` dims: the grouped/biased deepseek2 model, with a DIFFERENT
/// `rms_eps` from the 1e-6 `deepseek32.cpp` hardcodes for the indexer's LayerNorm, so
/// `Config::rms_eps` and `Config::norm_eps` cannot be confused for one another.
fn ds32_dims() -> Ds2Dims {
    Ds2Dims {
        rms_eps: 1e-5,
        ..ds2_dims(N_GROUPS, N_GROUPS_USED, Some(force_bias()))
    }
}

/// The canonical `deepseek32` model — indexer top-k = [`RESTRICT_TOP_K`], so the indexer really
/// does restrict attention.
fn deepseek32_model() -> SyntheticModel {
    deepseek32_model_top_k(RESTRICT_TOP_K)
}

/// [`deepseek32_model`] with a chosen `attention.indexer.top_k` and NOTHING else changed — the
/// fill is seeded by tensor NAME, so two `top_k` variants share every weight byte for byte and
/// differ only in one metadata u32.
fn deepseek32_model_top_k(top_k: usize) -> SyntheticModel {
    mla_model(
        infr_llama::arch::DEEPSEEK32,
        &ds32_dims(),
        Some(&IndexerDims {
            top_k,
            ..ds32_indexer()
        }),
    )
}

/// The `deepseek2` twin of [`deepseek32_model`]: the SAME dims and the same (name-seeded) weights,
/// minus the five indexer tensors and the three indexer keys.
///
/// This is the "mask disabled" reference the two top-k cases in `deepseek32.rs` compare against,
/// and it is an exact one rather than an approximation: the indexer's ONLY effect on the model is
/// the additive score mask it hands `Op::Mla`, so an all-zero mask must leave the arithmetic
/// bit-identical to a model that has no indexer at all. That holds only where the two arch strings
/// give the same YaRN attention factor, so a comparison of the two runs both at
/// [`at_v32_multiplier`].
fn deepseek32_without_indexer_model() -> SyntheticModel {
    mla_model(infr_llama::arch::DEEPSEEK2, &ds32_dims(), None)
}

/// `m` (of `arch`) at V3.2's own YaRN multiplier (`mscale_all_dim` 1, written as 0.1). There the
/// `deepseek2` and `deepseek32` rules for the YaRN attention factor agree exactly
/// (`llama-context.cpp` special-cases only `deepseek2`, and only for a multiplier other than 1),
/// where the canonical fixture's V2-Lite multiplier gives the two arches different score scales
/// and rope magnitudes.
fn at_v32_multiplier(m: SyntheticModel, arch: &str) -> SyntheticModel {
    with_meta(
        m,
        &format!("{arch}.rope.scaling.yarn_log_multiplier"),
        Meta::F32(0.1),
    )
}

/// `m` minus one tensor. The count check is the point: a typo in `name` would otherwise remove
/// nothing and leave a "differential" test comparing a model with itself.
fn without_tensor(mut m: SyntheticModel, name: &str) -> SyntheticModel {
    let before = m.tensors.len();
    m.tensors.retain(|t| t.name != name);
    assert_eq!(
        m.tensors.len() + 1,
        before,
        "{name} was not in the model — nothing was removed"
    );
    m
}

/// [`without_tensor`]'s metadata twin.
fn without_meta(mut m: SyntheticModel, key: &str) -> SyntheticModel {
    let before = m.meta.len();
    m.meta.retain(|(k, _)| k != key);
    assert_eq!(
        m.meta.len() + 1,
        before,
        "{key} was not in the model — nothing was removed"
    );
    m
}

/// `Config::from_gguf`'s error for `m`, as a full `{:#}` chain. Panics if the file parses.
fn config_err(tag: &str, m: &SyntheticModel) -> String {
    let tmp = TempGguf::write(tag, m);
    let g = infr_gguf::Gguf::open(tmp.path()).expect("open synthetic GGUF");
    let err = infr_llama::Config::from_gguf(&g).expect_err("this fixture must be refused");
    format!("{err:#}")
}

/// The error a CPU prefill of `m` fails with, as a full `{:#}` chain. Panics if the run succeeds —
/// every caller is a DAMAGED fixture that must be refused.
fn prefill_err(tag: &str, m: &SyntheticModel) -> String {
    let tmp = TempGguf::write(tag, m);
    let model = load(&tmp);
    let err = model
        .prefill_logits_cpu(PROMPT)
        .expect_err("this fixture is incomplete and must be refused, not silently run");
    format!("{err:#}")
}

fn argmax(v: &[f32]) -> usize {
    v.iter()
        .enumerate()
        .fold((0usize, f32::NEG_INFINITY), |(bi, bv), (i, &x)| {
            if x > bv { (i, x) } else { (bi, bv) }
        })
        .0
}

/// Replace the fill of every tensor whose name ends with `suffix`. Panics when nothing matched: a
/// perturbation that silently applied to no tensor is a check that cannot fail.
fn with_fill(mut m: SyntheticModel, suffix: &str, fill: Fill) -> SyntheticModel {
    let mut n = 0;
    for t in m.tensors.iter_mut() {
        if t.name.ends_with(suffix) {
            t.fill.clone_from(&fill);
            n += 1;
        }
    }
    assert!(n > 0, "{suffix} matched no tensor — nothing was perturbed");
    m
}

/// [`with_fill`]'s metadata twin: overwrite an existing key's value (panics if absent).
fn with_meta(mut m: SyntheticModel, key: &str, v: Meta) -> SyntheticModel {
    let mut found = false;
    for (k, mv) in m.meta.iter_mut() {
        if k == key {
            mv.clone_from(&v);
            found = true;
        }
    }
    assert!(found, "{key} is not in the model — nothing was overwritten");
    m
}

/// `m` with `key` added (it must not be there yet), kept in the sorted order `mla_model` writes.
fn with_new_meta(mut m: SyntheticModel, key: &str, v: Meta) -> SyntheticModel {
    assert!(
        m.meta.iter().all(|(k, _)| k != key),
        "{key} is already in the model"
    );
    m.meta.push((key.to_string(), v));
    m.meta.sort_by(|a, b| a.0.cmp(&b.0));
    m
}

/// The first `len` ids of the oracle prompt: drawn from the vocabulary minus the double quote and
/// the backslash, which the command line and llama.cpp's prompt escaping would rewrite, and minus
/// the EOS id.
fn oracle_prompt(len: usize) -> Vec<u32> {
    let vocab = ds2_dims(N_GROUPS, N_GROUPS_USED, None).vocab as u32;
    let skip = |id: u32| matches!(token_text(id), '"' | '\\') || id == 2;
    let ids: Vec<u32> = (0..vocab).filter(|&id| !skip(id)).collect();
    (0..len as u64)
        .map(|i| ids[(infr_testkit::gguf::splitmix64(i) % ids.len() as u64) as usize])
        .collect()
}

/// [`env_cfg`] honors only `env_device_config` (no rope or CPU settings), and every other
/// `INFR_*` setting in the manifest is listed as left out.
#[test]
fn synthetic_deepseek2_env_cfg_path_set_matches_left_out_filter() {
    use infr_core::config::manifest::{Grammar, KEYS};
    let env_layer = |vars: &[(&str, &str)]| {
        infr_core::config::env::parse(&|k| {
            vars.iter()
                .find(|(name, _)| *name == k)
                .map(|(_, v)| (*v).to_string())
        })
        .expect("environment layer")
    };
    let moved = |path: &str| match path {
        "device.dev" => "Vulkan7",
        "kernels.vulkan.force_wave64" => "1",
        "kernels.vulkan.subgroup_width" => "32",
        "kernels.vulkan.coopmat" | "kernels.vulkan.f16" | "kernels.vulkan.i8_dot" => "0",
        "kernels.vulkan.tune" => "gemv_sg.rows=4",
        "kernels.vulkan.tuning.rows" => "0",
        "kernels.vulkan.tuning.file" => "env-tune.toml",
        "kernels.vulkan.tuning.disable" => "row-a",
        other => panic!("{other} is taken: give it a value here"),
    };

    let base = env_cfg_in(&env_layer(&[]));
    for key in KEYS {
        let listed = !infr_testkit::env_settings_left_out(
            [std::ffi::OsString::from(key.env)].into_iter(),
            |path| ENV_CFG_PATHS.contains(&path),
        )
        .is_empty();
        let switch = key.grammar == Grammar::Switch;
        let values = match (listed, switch) {
            (false, _) => vec![moved(key.path)],
            (true, true) => vec!["0", "1"],
            (true, false) => vec![key.sample],
        };
        for value in values {
            let layer = env_layer(&[(key.env, value)]);
            let changed = env_cfg_in(&layer) != base;
            assert_eq!(changed, !listed, "{}={value}", key.env);
        }
    }

    let left_out = infr_testkit::env_settings_left_out(
        [
            "INFR_DEV",
            "INFR_ROPE_SCALING",
            "INFR_ROPE_SCALE",
            "INFR_ROPE_YARN_ORIG_CTX",
            "INFR_CPU_OP_HASH",
            "INFR_FUSE_ADD",
        ]
        .into_iter()
        .map(std::ffi::OsString::from),
        |path| ENV_CFG_PATHS.contains(&path),
    );
    assert_eq!(
        left_out,
        [
            "INFR_FUSE_ADD",
            "INFR_CPU_OP_HASH",
            "INFR_ROPE_SCALING",
            "INFR_ROPE_SCALE",
            "INFR_ROPE_YARN_ORIG_CTX",
        ]
    );
}

/// `synthetic_deepseek2`'s config names, once, each setting in the environment it does not take
/// (including `rope.*`), without its value, and none that it does.
#[test]
fn synthetic_deepseek2_names_the_settings_it_leaves_out() {
    const SELF: &str = "synthetic_deepseek2_names_the_settings_it_leaves_out";
    const CHILD: &str = "synthetic-deepseek2-left-out-settings-child";
    if std::env::var("INFR_TEST_OWN_PROCESS_CHILD").as_deref() == Ok(CHILD) {
        let _ = env_cfg();
        let _ = env_cfg();
        return;
    }
    let exe = std::env::current_exe().expect("test binary path");
    let mut cmd = std::process::Command::new(exe);
    cmd.args([SELF, "--exact", "--nocapture"])
        .env("INFR_TEST_OWN_PROCESS_CHILD", CHILD)
        .env("INFR_DEV", "Vulkan0")
        .env("INFR_ROPE_SCALING", "yarn")
        .env("INFR_ROPE_SCALE", "4")
        .env("INFR_ROPE_YARN_ORIG_CTX", "8192")
        .env("INFR_FUSE_ADD", "0")
        .env("INFR_API_KEYS", "a-secret-value")
        .stdin(std::process::Stdio::null());
    let out = infr_testkit::console::no_console_window(&mut cmd)
        .output()
        .expect("spawn child test");
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        out.status.success() && stdout.contains("1 passed"),
        "{stdout}\n{stderr}"
    );
    let lines: Vec<&str> = stderr
        .lines()
        .filter(|l| l.starts_with("synthetic_deepseek2: set but not in"))
        .collect();
    let [line] = lines[..] else {
        panic!("expected the line once:\n{stderr}");
    };
    for named in [
        "INFR_ROPE_SCALING",
        "INFR_ROPE_SCALE",
        "INFR_ROPE_YARN_ORIG_CTX",
        "INFR_FUSE_ADD",
        "INFR_API_KEYS",
    ] {
        assert!(line.contains(named), "{line}");
    }
    for unnamed in ["INFR_DEV", "INFR_TEST_OWN_PROCESS_CHILD", "a-secret-value"] {
        assert!(!line.contains(unnamed), "{line}");
    }
}

mod deepseek2;
mod deepseek32;
mod deepseek4;
mod deepseek4_hc1;
mod llama_cpp_oracle;
mod mistral3;
mod mistral3_vulkan;
mod mistral4;
mod mistral4_llama_cpp;
mod mistral_large3;
mod mla_magnitude;
#[cfg(not(target_os = "macos"))]
mod vulkan;
