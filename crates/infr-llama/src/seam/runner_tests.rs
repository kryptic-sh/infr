use super::{
    resident_after_gen, seed_step_uniform, validate_token_ids, Config, EngineConfig, Gguf, SeamKv,
};
use crate::seam::TokenEmbd;
use infr_core::backend::Backend as _;
use infr_testkit::gguf::{Fill, Meta, SyntheticModel, TempGguf, TensorSpec};

/// **An empty constrained step ends the generation as what it was.** A legal end is a stop;
/// a grammar with nowhere to go is `grammar_stuck` and not a stop; a spent budget is
/// neither, so the server reads it as `length`.
#[test]
fn an_empty_constrained_step_reports_its_own_outcome() {
    use crate::grammar::StepEnd;
    assert_eq!(super::empty_step_outcome(StepEnd::Complete), (true, false));
    assert_eq!(super::empty_step_outcome(StepEnd::Stuck), (false, true));
    assert_eq!(super::empty_step_outcome(StepEnd::NoBudget), (false, false));
}

thread_local! {
    /// Read by `super::replay_mirror_bypassed`. Per thread, so a test that sets it cannot
    /// reach a generation another test runs at the same time.
    pub(super) static REPLAY_MIRROR_BYPASS: std::cell::Cell<bool> =
        const { std::cell::Cell::new(false) };
}

/// A model with an attention temperature never takes the record-once decode: its position-0
/// plan holds no `Op::AttnTemp` for the backends' replay refusals to see.
#[test]
fn a_temperature_keeps_decode_off_the_replay_plan() {
    let plain = Config::default();
    assert!(super::replay_plan_covers_every_step(&plain));
    let temp = Config {
        attn_temp_scale: 0.1,
        attn_temp_floor_scale: 8192,
        ..Config::default()
    };
    assert!(!super::replay_plan_covers_every_step(&temp));
}

/// B125: the runner cannot tell whether the backend replays its plan (sampler reads slot
/// `pos & 63`) or walks it statically (slot 0) — Metal decides that per graph, and may walk
/// a plan built for replay statically. Each step's draw must reach both, or a
/// temperature > 0 decode samples with a stale or zero uniform.
#[test]
fn a_step_uniform_reaches_both_sampler_slots() {
    let mut ring = [0f32; 64];
    for pos in [1usize, 5, 63, 64, 70, 130] {
        let u = 0.25 + pos as f32 / 1000.0;
        seed_step_uniform(&mut ring, pos, u);
        assert_eq!(ring[pos & 63], u, "replayed sampler's slot at pos {pos}");
        assert_eq!(ring[0], u, "static sampler's slot at pos {pos}");
    }
}

// ── resident_after_gen: which tokens' KV rows are recorded as materialized ────────────────
//
// The runner tracks `last_written` = the highest position whose KV row was actually written
// by a kept token. These tests pin the slicing decision for the scenarios the audit flagged.

#[test]
fn resident_max_new_zero_excludes_unfed_frontier() {
    // max_new == 0: every prompt token is fed EXCEPT the frontier (pos = plen-1), whose KV
    // row is never written (the loop breaks before feeding it). cur == prompt; the last
    // written position is plen-2. Must record prompt[..plen-1], NOT the full prompt (the old
    // `*cached = prompt.to_vec()` bug that corrupted the next session-cache-warming turn).
    let prompt = [10u32, 11, 12, 13];
    let plen = prompt.len();
    let cached = resident_after_gen(&prompt, Some(plen - 2));
    assert_eq!(cached, &prompt[..plen - 1]);
}

#[test]
fn resident_single_token_prompt_max_new_zero_is_empty() {
    // A 1-token prompt with max_new == 0: the sole token is the un-fed frontier, nothing is
    // written this call. `last_written` is None → empty (prompt[..0]).
    let prompt = [42u32];
    assert!(resident_after_gen(&prompt, None).is_empty());
}

#[test]
fn resident_normal_gen_excludes_last_sampled() {
    // A normal decode: the last sampled token is pushed to `out` but never fed, so
    // cur == prompt ++ out[..out.len()-1] and last_written == cur.len()-1. Result must equal
    // the old `prompt ++ out[..out.len()-1]` exactly (no behavior change on correct runs).
    let prompt = [1u32, 2, 3];
    let out = [4u32, 5, 6]; // 6 is the final sampled token, never fed back
    let mut cur = prompt.to_vec();
    cur.extend_from_slice(&out[..out.len() - 1]);
    let last = cur.len() - 1;
    let cached = resident_after_gen(&cur, Some(last));
    let mut expect = prompt.to_vec();
    expect.extend_from_slice(&out[..out.len() - 1]);
    assert_eq!(cached, expect);
}

#[test]
fn resident_constrained_break_excludes_unfed_forced() {
    // A grammar-forced span emitted several tokens at the frontier then broke; none were fed
    // (their KV rows don't exist). cur == prompt ++ prev_fed ++ forced, but last_written
    // points at the frontier (the last fed token), so the forced tokens are excluded.
    let prompt = [1u32, 2];
    let prev_fed = [7u32]; // an earlier accepted+fed generated token
    let forced = [20u32, 21, 22]; // pushed to cur+out at the frontier, then break — never fed
    let mut cur = prompt.to_vec();
    cur.extend_from_slice(&prev_fed);
    let last = cur.len() - 1; // frontier = last fed token's position
    cur.extend_from_slice(&forced);
    let cached = resident_after_gen(&cur, Some(last));
    let mut expect = prompt.to_vec();
    expect.extend_from_slice(&prev_fed);
    assert_eq!(cached, expect);
}

#[test]
fn resident_clamps_to_cur_len() {
    // Defensive: an over-large `last_written` never slices past `cur`.
    assert_eq!(resident_after_gen(&[1, 2, 3], Some(99)), vec![1, 2, 3]);
}

// ── validate_token_ids: OOB embedding-table slicing → clean error, not a panic ────────────

#[test]
fn validate_token_ids_accepts_in_range() {
    assert!(validate_token_ids(&[0, 1, 2, 99], 100).is_ok());
    assert!(validate_token_ids(&[], 100).is_ok());
}

#[test]
fn validate_token_ids_rejects_out_of_vocab() {
    let err = validate_token_ids(&[0, 1, 100], 100).unwrap_err();
    assert!(err.to_string().contains("out of range"));
}

#[test]
fn validate_token_ids_rejects_far_out_of_vocab() {
    assert!(validate_token_ids(&[u32::MAX], 100).is_err());
}

// ── what a slot reuses across turns ───────────────────────────────────────────────────────
//
// Tiny synthetic GGUFs with deterministic values, written to a temp file and run through the
// real loader and runner: a qwen35 whose layer 0 is DeltaNet (plus, for the Vulkan chain test,
// a full-attention layer 1), and a one-layer sliding-window gemma3 for the SWA ring.

const Q35_NE: usize = 32;
const Q35_VOCAB: usize = 16;
const Q35_NFF: usize = 32;
const Q35_D_CONV: usize = 4;
const Q35_D_STATE: usize = 16;
const Q35_N_GROUP: usize = 2;
const Q35_DT_RANK: usize = 2;
const Q35_D_INNER: usize = 16;

/// `n` values in `[base - 0.5, base + 0.5)` from a 64-bit LCG seeded by `seed`.
fn q35_values(n: usize, seed: u64, base: f32) -> Vec<f32> {
    let mut rng = rngr::Lcg64::new(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
    (0..n)
        .map(|_| base + ((rng.next_u64() >> 40) as f32 / (1u64 << 24) as f32) - 0.5)
        .collect()
}

/// A synthetic model: `u32_keys` under `general.architecture = arch`, and every tensor f32
/// (f16 when named in `f16`) with deterministic values around its centre. Shapes are ggml
/// order (innermost first).
fn synthetic_gguf(
    arch: &str,
    u32_keys: &[(String, usize)],
    tensors: &[(String, Vec<usize>, f32)],
    f16: &[&str],
) -> SyntheticModel {
    let mut meta = vec![("general.architecture".to_string(), Meta::Str(arch.into()))];
    meta.extend(
        u32_keys
            .iter()
            .map(|(k, v)| (k.clone(), Meta::U32(*v as u32))),
    );
    let tensors = tensors
        .iter()
        .enumerate()
        .map(|(i, (name, shape, base))| {
            let v = q35_values(shape.iter().product(), i as u64 + 1, *base);
            let fill = if f16.contains(&name.as_str()) {
                Fill::ExactF16(v)
            } else {
                Fill::Exact(v)
            };
            TensorSpec::new(name.clone(), shape.clone(), fill)
        })
        .collect();
    SyntheticModel { meta, tensors }
}

/// Write `model` to a temp GGUF, open it and parse its config.
fn open_synthetic(tag: &str, model: &SyntheticModel) -> (Gguf, Config) {
    let tmp = TempGguf::write(tag, model);
    let g = Gguf::open(tmp.path()).expect("open synthetic GGUF");
    let cfg = Config::from_gguf(&g).expect("synthetic config");
    (g, cfg)
}

/// The synthetic qwen35 model: DeltaNet layers only, or with `attn` a second, full-attention
/// layer and an f16 embedding — what Vulkan's record-once (chained) decode needs: an attention
/// op, and an embedding its on-device gather reads.
fn qwen35_gguf(attn: bool) -> SyntheticModel {
    qwen35_gguf_heads(attn, Q35_DT_RANK)
}

/// [`qwen35_gguf`] with `dt_rank` DeltaNet value heads (over [`Q35_N_GROUP`] key heads).
fn qwen35_gguf_heads(attn: bool, dt_rank: usize) -> SyntheticModel {
    let cc = Q35_D_INNER + 2 * Q35_N_GROUP * Q35_D_STATE;
    let head_v = Q35_D_INNER / dt_rank;
    // `attn` adds layer 1 at `full_attention_interval = 2`: two heads of NE / 2, the query
    // projection carrying the output gate beside the query.
    let hd = Q35_NE / 2;
    let t = |name: &str, shape: Vec<usize>, base: f32| (name.to_string(), shape, base);
    // (name, shape, centre value): norms sit near 1, `ssm_a` is negative (a decay).
    let mut tensors = vec![
        t("token_embd.weight", vec![Q35_NE, Q35_VOCAB], 0.0),
        t("output_norm.weight", vec![Q35_NE], 1.0),
        t("output.weight", vec![Q35_NE, Q35_VOCAB], 0.0),
        t("blk.0.attn_norm.weight", vec![Q35_NE], 1.0),
        t("blk.0.attn_qkv.weight", vec![Q35_NE, cc], 0.0),
        t("blk.0.attn_gate.weight", vec![Q35_NE, Q35_D_INNER], 0.0),
        t("blk.0.ssm_conv1d.weight", vec![Q35_D_CONV, cc], 0.0),
        t("blk.0.ssm_alpha.weight", vec![Q35_NE, dt_rank], 0.0),
        t("blk.0.ssm_beta.weight", vec![Q35_NE, dt_rank], 0.0),
        t("blk.0.ssm_a", vec![dt_rank], -1.0),
        t("blk.0.ssm_dt.bias", vec![dt_rank], 0.0),
        t("blk.0.ssm_norm.weight", vec![head_v], 1.0),
        t("blk.0.ssm_out.weight", vec![Q35_D_INNER, Q35_NE], 0.0),
    ];
    let ffn = |tensors: &mut Vec<(String, Vec<usize>, f32)>, l: usize| {
        for (name, shape, base) in [
            ("post_attention_norm", vec![Q35_NE], 1.0),
            ("ffn_gate", vec![Q35_NE, Q35_NFF], 0.0),
            ("ffn_up", vec![Q35_NE, Q35_NFF], 0.0),
            ("ffn_down", vec![Q35_NFF, Q35_NE], 0.0),
        ] {
            tensors.push((format!("blk.{l}.{name}.weight"), shape, base));
        }
    };
    ffn(&mut tensors, 0);
    if attn {
        for (name, shape, base) in [
            ("attn_norm", vec![Q35_NE], 1.0),
            ("attn_q", vec![Q35_NE, 2 * 2 * hd], 0.0),
            ("attn_k", vec![Q35_NE, 2 * hd], 0.0),
            ("attn_v", vec![Q35_NE, 2 * hd], 0.0),
            ("attn_q_norm", vec![hd], 1.0),
            ("attn_k_norm", vec![hd], 1.0),
            ("attn_output", vec![2 * hd, Q35_NE], 0.0),
        ] {
            tensors.push((format!("blk.1.{name}.weight"), shape, base));
        }
        ffn(&mut tensors, 1);
    }
    let k = |key: &str, v: usize| (format!("qwen35.{key}"), v);
    let mut u32_keys = vec![
        k("block_count", if attn { 2 } else { 1 }),
        k("context_length", 64),
        k("embedding_length", Q35_NE),
        k("feed_forward_length", Q35_NFF),
        k("attention.head_count", 2),
        k("attention.head_count_kv", 2),
        k("ssm.conv_kernel", Q35_D_CONV),
        k("ssm.state_size", Q35_D_STATE),
        k("ssm.inner_size", Q35_D_INNER),
        k("ssm.group_count", Q35_N_GROUP),
        k("ssm.time_step_rank", dt_rank),
        ("tokenizer.ggml.eos_token_id".to_string(), Q35_VOCAB - 1),
    ];
    if attn {
        u32_keys.push(k("full_attention_interval", 2));
    }
    let f16: &[&str] = if attn { &["token_embd.weight"] } else { &[] };
    let mut model = synthetic_gguf("qwen35", &u32_keys, &tensors, f16);
    model.meta.push((
        "qwen35.rope.dimension_sections".to_string(),
        Meta::U32Arr(crate::config::qwen35_text_sections(hd / 2).to_vec()),
    ));
    model
}

// ── prism.hadamard (Bonsai 2) ─────────────────────────────────────────────────────────────

/// The weight kinds `hadamard_fold` folds: every one infr's qwen35 graph transforms the input
/// of.
const Q35_FOLDABLE: [&str; 10] = [
    "attn_q",
    "attn_k",
    "attn_v",
    "attn_qkv",
    "attn_gate",
    "attn_output",
    "ssm_out",
    "ffn_gate",
    "ffn_up",
    "ffn_down",
];

/// `qwen35_gguf_heads(true, dt_rank)` with an f32 embedding, and with a tied head (no
/// `output.weight`) when `tied`: the unfolded model a folded one must reproduce.
fn q35_unfolded(dt_rank: usize, tied: bool) -> SyntheticModel {
    let mut m = qwen35_gguf_heads(true, dt_rank);
    if tied {
        m.tensors.retain(|t| t.name != "output.weight");
    }
    for t in &mut m.tensors {
        if let Fill::ExactF16(v) = &t.fill {
            t.fill = Fill::Exact(v.clone());
        }
    }
    m
}

/// How [`hadamard_fold`] folds a model.
#[derive(Clone, Copy, Debug)]
struct Fold {
    /// Explicit signs (`false`: `sign_mode = identity`).
    explicit: bool,
    /// `gdn_v_grouped`: `ssm_out`'s rows regrouped before the fold.
    grouped: bool,
    /// The base model's DeltaNet value heads (over [`Q35_N_GROUP`] key heads).
    dt_rank: usize,
    /// Version 2, the head tied to the latent embedding; else version 1 with `output.weight`
    /// folded like any other weight.
    tied: bool,
    /// The embedding stored latent (`inverse_weight_names`); a version-2 fold always is.
    latent: bool,
}

/// The fold every case starts from: version 2, explicit signs, no regrouping.
const V2: Fold = Fold {
    explicit: true,
    grouped: false,
    dt_rank: Q35_DT_RANK,
    tied: true,
    latent: true,
};

/// `base` folded as Prism's converter folds it: every foldable weight row (and the latent
/// embedding's rows) `w` becomes `H·D·w` (`H` the normalized `block` transform, `D` the sign
/// vector of the row's width, all `+1` in identity mode), `ssm_out`'s rows first moved from
/// tiled to grouped value-head order when grouped, with the metadata that says so.
fn hadamard_fold(base: &SyntheticModel, block: usize, f: Fold) -> SyntheticModel {
    let sign = |width: usize, i: usize| {
        if f.explicit && (i * 5 + width).is_multiple_of(3) {
            -1.0
        } else {
            1.0
        }
    };
    let (hd, nk, rep) = (
        Q35_D_INNER / f.dt_rank,
        Q35_N_GROUP,
        f.dt_rank / Q35_N_GROUP,
    );
    let fold_row = |row: &[f32], perm: bool| {
        let mut r = row.to_vec();
        if perm {
            for k in 0..nk {
                for g in 0..rep {
                    let (to, from) = ((k * rep + g) * hd, (g * nk + k) * hd);
                    r[to..to + hd].copy_from_slice(&row[from..from + hd]);
                }
            }
        }
        for (i, v) in r.iter_mut().enumerate() {
            *v *= sign(row.len(), i);
        }
        crate::hadamard::fwht_blocks(&mut r, block);
        r
    };
    let mut names = Vec::new();
    let mut widths = std::collections::BTreeSet::new();
    let tensors = base
        .tensors
        .iter()
        .map(|t| {
            let kind = t
                .name
                .strip_prefix("blk.")
                .and_then(|r| r.split_once('.'))
                .and_then(|(_, r)| r.strip_suffix(".weight"));
            let embd = t.name == "token_embd.weight";
            let head = t.name == "output.weight";
            if !(embd && f.latent || head || kind.is_some_and(|k| Q35_FOLDABLE.contains(&k))) {
                return t.clone();
            }
            if !embd {
                names.push(t.name.clone());
            }
            widths.insert(t.shape[0]);
            let perm = f.grouped && kind == Some("ssm_out");
            let v: Vec<f32> = t
                .values()
                .chunks(t.shape[0])
                .flat_map(|row| fold_row(row, perm))
                .collect();
            TensorSpec::new(t.name.clone(), t.shape.clone(), Fill::Exact(v))
        })
        .collect();
    let key = |k: &str| format!("prism.hadamard.{k}");
    let mut meta = base.meta.clone();
    meta.extend([
        (key("version"), Meta::U32(if f.tied { 2 } else { 1 })),
        (key("tied_output"), Meta::Bool(f.tied)),
        (key("block_size"), Meta::U32(block as u32)),
        (
            key("transform"),
            Meta::Str("normalized-sylvester-walsh-hadamard".into()),
        ),
        (key("axis"), Meta::Str("input-last-dimension".into())),
        (
            key("sign_mode"),
            Meta::Str(if f.explicit { "explicit" } else { "identity" }.into()),
        ),
        (key("weight_names"), Meta::StrArr(names)),
    ]);
    if f.latent {
        meta.push((
            key("inverse_weight_names"),
            Meta::StrArr(vec!["token_embd.weight".into()]),
        ));
    }
    if f.explicit {
        meta.push((
            key("sign_widths"),
            Meta::I32Arr(widths.iter().map(|&w| w as i32).collect()),
        ));
        meta.push((
            key("sign_values"),
            Meta::I32Arr(
                widths
                    .iter()
                    .flat_map(|&w| (0..w).map(move |i| sign(w, i) as i32))
                    .collect(),
            ),
        ));
    }
    if f.grouped {
        meta.push((key("gdn_v_grouped"), Meta::Bool(true)));
    }
    SyntheticModel { meta, tensors }
}

/// The largest absolute difference between two logit vectors (NaN if either has one).
fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0f32, infr_testkit::nan_max)
}

/// The bound a folded model's CPU logits stay within of the unfolded model's: the fold is
/// exact in real arithmetic, so what is left is f32 rounding of the transform and of the
/// reassociated matmuls.
const HADAMARD_FOLD_TOL: f32 = 1e-4;

/// The block the synthetic folds use: it divides every input width of [`qwen35_gguf_heads`]
/// and leaves more than one block per row.
const HADAMARD_TEST_BLOCK: usize = 8;

/// A grouped fold's value heads over [`Q35_N_GROUP`] key heads, chosen so the tiled order
/// `[hd, nk, rep]` has `rep ≠ nk`. With `rep == nk` the regrouping is a square transpose, its
/// own inverse, and a reversed one would pass.
const HADAMARD_GROUPED_DT_RANK: usize = 8;

/// CPU logits of `model` for a one-token prompt (the decode graph) and an eight-token one (the
/// batched prefill), concatenated.
fn q35_cpu_logits(tag: &str, model: &SyntheticModel) -> (Config, Vec<f32>) {
    let (g, cfg) = open_synthetic(tag, model);
    let be = infr_cpu::CpuBackend::new();
    let bind = crate::seam::cpu_upload_bind(&be);
    let ec = EngineConfig::default();
    let mut logits = fresh_logits(&be, &bind, &g, &cfg, &ec, &[3]);
    logits.extend(fresh_logits(
        &be,
        &bind,
        &g,
        &cfg,
        &ec,
        &[3, 1, 4, 1, 5, 9, 2, 6],
    ));
    (cfg, logits)
}

/// A `prism.hadamard` file gives the logits of the model it was folded from, on both the
/// decode and the prefill graph: version 2 (latent embedding tied to the head) in each sign
/// mode and with the grouped `ssm_out` regrouping, and version 1 (a folded `output.weight`)
/// with the embedding latent and not. The folded weights read without any transform give
/// logits far from them, so the fold is not a no-op. Missing a single site is caught only by
/// the bound; the single-site checks that were run by hand are listed in
/// `docs/models/bonsai.md`, S2a.
#[test]
fn qwen35_hadamard_folded_matches_unfolded_on_cpu() {
    let g = HADAMARD_GROUPED_DT_RANK;
    for f in [
        V2,
        Fold {
            explicit: false,
            ..V2
        },
        Fold {
            grouped: true,
            dt_rank: g,
            ..V2
        },
        Fold { tied: false, ..V2 },
        Fold {
            tied: false,
            latent: false,
            ..V2
        },
    ] {
        let base = q35_unfolded(f.dt_rank, f.tied);
        let (_, want) = q35_cpu_logits("q35-hd-base", &base);
        let folded = hadamard_fold(&base, HADAMARD_TEST_BLOCK, f);
        let (cfg, got) = q35_cpu_logits("q35-hd-folded", &folded);
        let h = cfg
            .hadamard
            .as_ref()
            .expect("the folded file parses as prism.hadamard");
        assert_eq!(h.gdn_perm.is_some(), f.grouped);
        assert!(h.head && h.latent_embd == f.latent);
        let err = max_abs_diff(&got, &want);
        println!("{f:?}: folded vs unfolded max err {err:e}");
        assert!(
            err < HADAMARD_FOLD_TOL,
            "{f:?}: the folded model misses the unfolded one by {err}"
        );
        let mut raw = folded;
        raw.meta.retain(|(k, _)| !k.starts_with("prism.hadamard."));
        let (_, untransformed) = q35_cpu_logits("q35-hd-raw", &raw);
        let gap = max_abs_diff(&untransformed, &want);
        assert!(
            gap > 1e3 * HADAMARD_FOLD_TOL,
            "{f:?}: the folded weights read untransformed are within {gap} of the unfolded \
             model: the fold did not change them"
        );
    }
}

/// The Vulkan half of `qwen35_hadamard_folded_matches_unfolded_on_cpu`: the folded model on the
/// device scores like the CPU reference of the same file.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn qwen35_hadamard_folded_vulkan_matches_cpu() {
    let Some(vk) = infr_testkit::gpu_or_skip_noted(infr_vulkan::VulkanBackend::new()) else {
        return;
    };
    let f = Fold {
        grouped: true,
        dt_rank: HADAMARD_GROUPED_DT_RANK,
        ..V2
    };
    let folded = hadamard_fold(&q35_unfolded(f.dt_rank, true), HADAMARD_TEST_BLOCK, f);
    let (g, cfg) = open_synthetic("q35-hd-vk", &folded);
    let ec = EngineConfig::default();
    let cpu = infr_cpu::CpuBackend::new();
    let _scope = crate::seam::enter_backend_scope(&vk);
    let bind =
        crate::seam::vulkan_moe_binder(&vk, &g, &cfg, &ec, true, 64).expect("vulkan weight binder");
    for prompt in [&[3u32][..], &[3, 1, 4, 1, 5, 9, 2, 6]] {
        let want = fresh_logits(
            &cpu,
            &crate::seam::cpu_upload_bind(&cpu),
            &g,
            &cfg,
            &ec,
            prompt,
        );
        let got = fresh_logits(&vk, &*bind, &g, &cfg, &ec, prompt);
        let err = max_abs_diff(&got, &want);
        println!(
            "prism.hadamard vulkan-vs-cpu ({} tokens) max err {err:e}",
            prompt.len()
        );
        assert!(
            err < 2e-2,
            "the folded model on Vulkan misses the CPU by {err}"
        );
    }
}

/// A metadata array of `m`, by its `prism.hadamard.` key.
fn hd_meta<'a>(m: &'a mut SyntheticModel, k: &str) -> &'a mut Meta {
    let key = format!("prism.hadamard.{k}");
    &mut m
        .meta
        .iter_mut()
        .find(|(n, _)| *n == key)
        .unwrap_or_else(|| panic!("the fold has no {key}"))
        .1
}

/// The fold's `prism.hadamard.weight_names`.
fn hd_names(m: &mut SyntheticModel) -> &mut Vec<String> {
    let Meta::StrArr(v) = hd_meta(m, "weight_names") else {
        panic!("weight_names is a string array");
    };
    v
}

/// Each refusal the reference makes of a malformed or unsupported contract is a refusal here,
/// named, rather than a model run with weights it does not unfold; and so is each one infr
/// adds for what its graph does not wire.
#[test]
fn malformed_prism_hadamard_contracts_are_refused() {
    let good = || hadamard_fold(&q35_unfolded(2, true), HADAMARD_TEST_BLOCK, V2);
    let set = |m: &mut SyntheticModel, k: &str, v: Meta| {
        let key = format!("prism.hadamard.{k}");
        m.meta.retain(|(n, _)| *n != key);
        m.meta.push((key, v));
    };
    type Edit = Box<dyn Fn(&mut SyntheticModel)>;
    let cases: Vec<(&str, Edit)> = vec![
        (
            "unsupported prism.hadamard.version",
            Box::new(move |m| set(m, "version", Meta::U32(3))),
        ),
        (
            "version 2 requires tied_output",
            Box::new(move |m| set(m, "tied_output", Meta::Bool(false))),
        ),
        (
            "tied_output requires version 2",
            Box::new(move |m| m.meta.retain(|(k, _)| k != "prism.hadamard.version")),
        ),
        (
            "invalid prism.hadamard.block_size",
            Box::new(move |m| set(m, "block_size", Meta::U32(12))),
        ),
        (
            "unsupported prism.hadamard.block_size",
            Box::new(move |m| {
                let wide = 2 * infr_core::graph::HADAMARD_MAX_BLOCK;
                set(m, "block_size", Meta::U32(wide));
            }),
        ),
        (
            // Identity signs, so the sign table's own width check does not answer first.
            "does not divide input dimension",
            Box::new(move |m| {
                set(m, "sign_mode", Meta::Str("identity".into()));
                set(m, "block_size", Meta::U32(64));
            }),
        ),
        (
            "unsupported prism.hadamard.transform",
            Box::new(move |m| set(m, "transform", Meta::Str("dct".into()))),
        ),
        (
            "unsupported prism.hadamard.axis",
            Box::new(move |m| set(m, "axis", Meta::Str("output".into()))),
        ),
        (
            "unsupported prism.hadamard.sign_mode",
            Box::new(move |m| set(m, "sign_mode", Meta::Str("random".into()))),
        ),
        (
            "sign values must be +/-1",
            Box::new(move |m| {
                let Meta::I32Arr(v) = hd_meta(m, "sign_values") else {
                    panic!("sign_values is an i32 array");
                };
                v[0] = 0;
            }),
        ),
        (
            // The narrowest width (`ssm_out`'s input, `Q35_D_INNER`) and its signs dropped.
            "no sign vector for width 16",
            Box::new(move |m| {
                let Meta::I32Arr(w) = hd_meta(m, "sign_widths") else {
                    panic!("sign_widths is an i32 array");
                };
                assert_eq!(w.remove(0), Q35_D_INNER as i32);
                let Meta::I32Arr(v) = hd_meta(m, "sign_values") else {
                    panic!("sign_values is an i32 array");
                };
                v.drain(..Q35_D_INNER);
            }),
        ),
        (
            "not on a matmul path",
            Box::new(move |m| hd_names(m).push("blk.0.ssm_alpha.weight".into())),
        ),
        (
            // A layer past the trunk: an MTP block's weight.
            "not on a matmul path",
            Box::new(move |m| hd_names(m).push("blk.2.ffn_up.weight".into())),
        ),
        (
            "duplicate prism.hadamard weight",
            Box::new(move |m| hd_names(m).push("blk.0.ffn_up.weight".into())),
        ),
        (
            "some but not all",
            Box::new(move |m| hd_names(m).retain(|n| n != "blk.0.ffn_up.weight")),
        ),
        (
            "not a verified inverse-after-lookup table",
            Box::new(move |m| {
                set(
                    m,
                    "inverse_weight_names",
                    Meta::StrArr(vec!["output_norm.weight".into()]),
                )
            }),
        ),
        (
            "duplicate prism.hadamard inverse weight",
            Box::new(move |m| {
                set(
                    m,
                    "inverse_weight_names",
                    Meta::StrArr(vec!["token_embd.weight".into(); 2]),
                )
            }),
        ),
        (
            "output.weight to be absent",
            Box::new(move |m| {
                m.tensors.push(TensorSpec::new(
                    "output.weight",
                    vec![Q35_NE, Q35_VOCAB],
                    Fill::Rand(0.1),
                ));
            }),
        ),
        (
            // Version 1, a latent embedding and no `output.weight` to read it untied.
            "a tied Hadamard output requires version 2",
            Box::new(move |m| {
                set(m, "version", Meta::U32(1));
                set(m, "tied_output", Meta::Bool(false));
            }),
        ),
    ];
    open_synthetic("q35-hd-good", &good());
    for (want, edit) in cases {
        let mut m = good();
        edit(&mut m);
        let tmp = TempGguf::write("q35-hd-bad", &m);
        let g = Gguf::open(tmp.path()).expect("open synthetic GGUF");
        let err = match Config::from_gguf(&g) {
            Ok(_) => panic!("a contract with '{want}' was accepted"),
            Err(e) => format!("{e:#}"),
        };
        assert!(err.contains(want), "expected '{want}', got: {err}");
    }
    // Every other arch is refused. A synthetic file of another arch would fail its own config
    // first, so the arch is handed to the parser directly.
    let tmp = TempGguf::write("q35-hd-arch", &good());
    let g = Gguf::open(tmp.path()).expect("open synthetic GGUF");
    let err = crate::hadamard::PrismHadamard::from_gguf(
        &g,
        crate::arch::QWEN3,
        2,
        Q35_NE,
        (Q35_D_INNER, Q35_DT_RANK, Q35_N_GROUP),
    )
    .expect_err("prism.hadamard on qwen3 was accepted");
    assert!(format!("{err:#}").contains("not wired"), "{err:#}");
}

/// The weight-shape table covers EVERY tensor of a well-formed qwen35 model — both the
/// DeltaNet linear-attention layer and the full-attention layer (projections, gated query,
/// head norms, FFN, embeddings) — and refuses each widened by one along its contiguous axis.
#[test]
fn qwen35_weight_shapes_are_checked() {
    use crate::seam::wshape::{check_weight_shape, expected_weight_shape};
    use infr_core::WeightSource;
    let (g, cfg) = open_synthetic("q35-shapes", &qwen35_gguf(true));
    for t in g.tensors() {
        assert!(
            expected_weight_shape(&cfg, &t.name).is_some(),
            "{} has no wshape rule",
            t.name
        );
        check_weight_shape(&cfg, &t.name, &t.shape).expect("a well-formed tensor");
        let mut wide = t.shape.clone();
        wide[0] += 1;
        assert!(
            check_weight_shape(&cfg, &t.name, &wide).is_err(),
            "{} widened to {wide:?} was accepted",
            t.name
        );
    }
}

/// On the host-only embedding path (CPU backend with an untied `output.weight`), a mis-shaped
/// `token_embd.weight` must be refused both at `generate_dense_backend` load and on direct
/// `TokenEmbd::get`, naming the tensor and both shapes.
#[test]
fn host_only_token_embd_shape_is_refused() {
    let mut m = qwen35_gguf(false);
    let t = m
        .tensors
        .iter_mut()
        .find(|t| t.name == "token_embd.weight")
        .expect("token_embd");
    t.shape[0] += 1;
    t.fill = Fill::Exact(vec![0.0; t.shape.iter().product()]);
    let (g, cfg) = open_synthetic("q35-bad-host-embd", &m);

    // Direct host gather through `TokenEmbd::get` refuses before dequantizing.
    let embd = std::sync::OnceLock::new();
    let err = TokenEmbd::new(&embd, &g, &cfg)
        .get()
        .expect_err("mis-shaped token_embd must be refused by TokenEmbd::get")
        .to_string();
    assert!(
        err.contains("weight token_embd.weight has shape") && err.contains("metadata implies"),
        "{err}"
    );

    // Full CPU runner load refuses during cold init even though `output.weight` is untied.
    let be = infr_cpu::CpuBackend::new();
    let mut state = None;
    let err = super::generate_dense_backend(
        &be,
        &crate::seam::cpu_upload_bind(&be),
        &g,
        &cfg,
        &EngineConfig::default(),
        TokenEmbd::new(&embd, &g, &cfg),
        None,
        &[1, 2],
        1,
        |_| {},
        &mut state,
        32,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
    )
    .expect_err("mis-shaped token_embd must be refused on CPU untied load")
    .to_string();
    assert!(
        err.contains("weight token_embd.weight has shape") && err.contains("metadata implies"),
        "{err}"
    );
}

/// The last prompt token's logits for `prompt`, run on `state` (`None` = a fresh slot).
fn q35_logits(
    g: &Gguf,
    cfg: &Config,
    embd: &std::sync::OnceLock<Vec<f32>>,
    prompt: &[u32],
    state: &mut Option<SeamKv>,
) -> Vec<f32> {
    let ec = EngineConfig::default();
    let be = infr_cpu::CpuBackend::new();
    let mut logits = Vec::new();
    super::generate_dense_backend(
        &be,
        &crate::seam::cpu_upload_bind(&be),
        g,
        cfg,
        &ec,
        TokenEmbd::new(embd, g, cfg),
        None,
        prompt,
        1,
        |_| {},
        state,
        32,
        None,
        None,
        None,
        Some(&mut logits),
        None,
        None,
        None,
    )
    .expect("qwen35 synthetic generation");
    logits
}

/// `INFR_DELTA_STRIDED` makes the decode read DeltaNet's q/k/v as slices of the conv output.
/// On a backend that honours `Op::DeltaNet::src_stride` (the CPU reference does) the logits
/// must not move; the emitter used to leave the stride at 0, so a non-Vulkan backend read k
/// and v from q's prefix.
#[test]
fn qwen35_strided_deltanet_matches_packed_on_cpu() {
    let (g, cfg) = open_synthetic("qwen35-strided", &qwen35_gguf(false));
    let be = infr_cpu::CpuBackend::new();
    assert!(infr_core::backend::Backend::deltanet_strided(&be));
    let prompt = [3u32, 1, 4, 1, 5, 9, 2, 6];
    let packed = fresh_logits(
        &be,
        &crate::seam::cpu_upload_bind(&be),
        &g,
        &cfg,
        &EngineConfig::default(),
        &prompt,
    );
    let mut ec = EngineConfig::default();
    ec.kernels.vulkan.delta_strided = true;
    let strided = fresh_logits(
        &be,
        &crate::seam::cpu_upload_bind(&be),
        &g,
        &cfg,
        &ec,
        &prompt,
    );
    assert_eq!(packed.len(), Q35_VOCAB);
    assert_eq!(strided, packed);
}

/// A forced run of the synthetic qwen35 model on `prompt` on the CPU reference, emulated at
/// `shape` when given, with the per-op hash tap on: the run, and how many ops of each of
/// `labels` wrote a tensor.
fn qwen35_forced_tapped(
    g: &Gguf,
    cfg: &Config,
    shape: Option<crate::seam::GraphShape>,
    prompt: &[u32],
    labels: &[&str],
) -> (crate::seam::ForcedLogits, Vec<usize>) {
    use infr_cpu::emulation::{AttnEmu, Emulation, LinearEmu};
    let tap = std::env::temp_dir().join(format!(
        "infr-q35-gated-rmsnorm-{:?}-{}.txt",
        shape.map(|s| s.gated_rmsnorm),
        std::process::id()
    ));
    let _ = std::fs::remove_file(&tap);
    let mut ec = EngineConfig::default();
    ec.debug.cpu_op_hash = Some(tap.clone());
    let embd = std::sync::OnceLock::new();
    let emulated = shape.map(|s| {
        let table = Emulation::uniform(LinearEmu::F32, infr_core::precision::Round::None)
            .with_attention(AttnEmu::F32);
        (std::sync::Arc::new(table), s)
    });
    let out = crate::seam::forced_run_cpu(
        true,
        emulated,
        g,
        cfg,
        &std::sync::Arc::new(ec),
        TokenEmbd::new(&embd, g, cfg),
        None,
        prompt,
        2,
        crate::seam::PrefillHead::All,
        None,
        |_, row| {
            (0..row.len())
                .max_by(|&a, &b| row[a].total_cmp(&row[b]))
                .expect("a logit row") as u32
        },
    )
    .expect("qwen35 synthetic forced run");
    let text = std::fs::read_to_string(&tap).expect("op-hash tap file");
    std::fs::remove_file(&tap).expect("remove the tap file");
    // `b<backend> g<graph> op<op> W t<tensor> n=<elements> <hash> <label>`: each of these
    // ops writes one tensor.
    let counts = labels
        .iter()
        .map(|want| {
            text.lines()
                .filter(|l| l.split(' ').nth(3) == Some("W"))
                .filter(|l| l.split(' ').nth(7) == Some(*want))
                .count()
        })
        .collect();
    (out, counts)
}

/// A qwen35 GPU run fuses the DeltaNet silu-gated RMSNorm into one `Op::GatedRmsNorm`
/// (`Capabilities::gated_rmsnorm`), and its emulated CPU reference must build that graph: the
/// report files its ops under the graph's id, which hashes each op's kind, so a reference that
/// emits the split `QkNorm` + `GatedAct` is refused. The CPU's own reference splits, the
/// GPU's shape fuses, and the two compute the same bits.
#[test]
fn an_emulated_qwen35_run_fuses_the_gated_rmsnorm_where_the_gpu_did() {
    let (g, cfg) = open_synthetic("qwen35-emu-gated-rmsnorm", &qwen35_gguf(false));
    let prompt = [3u32, 1, 4, 1, 5, 9, 2, 6];
    let labels = ["GatedRmsNorm", "QkNorm", "GatedAct"];
    let (r, plain) = qwen35_forced_tapped(&g, &cfg, None, &prompt, &labels);
    assert!(!r.shape.gated_rmsnorm, "the CPU reference fuses nothing");
    assert!(
        plain[0] == 0 && plain[1] > 0 && plain[2] > 0,
        "the CPU reference ran {plain:?} of {labels:?}"
    );
    let bits = |f: &crate::seam::ForcedLogits| -> Vec<u32> {
        f.logits.iter().map(|x| x.to_bits()).collect()
    };
    let (split, split_ops) = qwen35_forced_tapped(&g, &cfg, Some(r.shape), &prompt, &labels);
    assert_eq!(split_ops, plain, "the split shape ran other ops");
    assert_eq!(bits(&split), bits(&r), "the split shape moved the output");
    let fused_shape = crate::seam::GraphShape {
        gated_rmsnorm: true,
        ..r.shape
    };
    let (fused, ops) = qwen35_forced_tapped(&g, &cfg, Some(fused_shape), &prompt, &labels);
    assert!(
        ops[0] > 0 && ops[0] + ops[1] == plain[1] && ops[0] + ops[2] == plain[2],
        "the fused shape ran {ops:?} of {labels:?}, the split one {plain:?}"
    );
    assert_eq!(fused.shape, fused_shape);
    assert_eq!(fused.positions, r.positions);
    assert_eq!(bits(&fused), bits(&r), "fusing moved the output");
}

/// The Vulkan half of `qwen35_strided_deltanet_matches_packed_on_cpu`: the strided decode
/// kernel, now keyed on the op's own `src_stride`, scores like the CPU reference.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn qwen35_strided_deltanet_vulkan_matches_cpu() {
    let Some(vk) = infr_testkit::gpu_or_skip_noted(infr_vulkan::VulkanBackend::new()) else {
        return;
    };
    let (g, cfg) = open_synthetic("qwen35-strided-vk", &qwen35_gguf(true));
    let cpu = infr_cpu::CpuBackend::new();
    let prompt = [3u32, 1, 4, 1, 5, 9, 2, 6];
    let want = fresh_logits(
        &cpu,
        &crate::seam::cpu_upload_bind(&cpu),
        &g,
        &cfg,
        &EngineConfig::default(),
        &prompt,
    );
    let mut ec = EngineConfig::default();
    ec.kernels.vulkan.delta_strided = true;
    let _scope = crate::seam::enter_backend_scope(&vk);
    let bind =
        crate::seam::vulkan_moe_binder(&vk, &g, &cfg, &ec, true, 64).expect("vulkan weight binder");
    let got = fresh_logits(&vk, &*bind, &g, &cfg, &ec, &prompt);
    let err = got
        .iter()
        .zip(&want)
        .map(|(a, b)| (a - b).abs())
        .fold(0f32, infr_testkit::nan_max);
    println!("strided DeltaNet vulkan-vs-cpu max err {err:e}");
    assert!(
        err < 2e-2,
        "strided DeltaNet on Vulkan misses the CPU by {err}"
    );
}

/// After `SeamKv::reset`, the next prompt must run from a zeroed DeltaNet state: its logits
/// equal a fresh slot's, not those of a state still carrying the first prompt.
#[test]
fn qwen35_reset_slot_matches_a_fresh_slot() {
    let (g, cfg) = open_synthetic("qwen35-reset", &qwen35_gguf(false));
    assert!(cfg.qwen35 && !cfg.is_qwen35_attn_layer(0));
    let embd = std::sync::OnceLock::new();

    let (first, second) = ([3u32, 1, 4, 1, 5, 9, 2, 6], [7u32, 2, 8, 1, 8, 2]);
    let fresh = q35_logits(&g, &cfg, &embd, &second, &mut None);

    let mut slot = None;
    q35_logits(&g, &cfg, &embd, &first, &mut slot);
    slot.as_mut().expect("slot initialized").reset();
    let after_reset = q35_logits(&g, &cfg, &embd, &second, &mut slot);

    // NaN-propagating: `f32::max` drops a NaN operand, and the reset check below is `== 0.0`.
    let diff = |a: &[f32], b: &[f32]| {
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0f32, infr_testkit::nan_max)
    };
    assert_eq!(fresh.len(), Q35_VOCAB);
    // What `second` reads off a state that skipped the zeroing: the first call fed all of
    // `first` (its one sampled token is never fed), and this model has no positions, so that
    // is the recurrence of `first ++ second` from zero. It must differ from `fresh`, or the
    // equality below could not catch a reused state.
    let dirty = q35_logits(
        &g,
        &cfg,
        &embd,
        &[&first[..], &second[..]].concat(),
        &mut None,
    );
    assert!(
        diff(&dirty, &fresh) > 1e-2,
        "a carried-over state moves the logits by only {}: the fixture cannot tell states apart",
        diff(&dirty, &fresh)
    );
    assert!(
        diff(&fresh, &after_reset) == 0.0,
        "logits after reset differ from a fresh slot by {}: the DeltaNet state was reused",
        diff(&fresh, &after_reset)
    );
}

/// The synthetic LFM3 model: a short-convolution layer, then a sliding-window attention layer
/// (LFM3 refuses a file without one), with a four-token window and a four-tap kernel.
fn lfm3_gguf() -> SyntheticModel {
    const NE: usize = 32;
    const HD: usize = 8;
    let k = |key: &str| format!("lfm3.{key}");
    let u = |key: &str, v: u32| (k(key), Meta::U32(v));
    let meta = vec![
        (
            "general.architecture".to_string(),
            Meta::Str("lfm3".to_string()),
        ),
        u("block_count", 2),
        u("context_length", LFM3_RING_CTX as u32),
        u("embedding_length", NE as u32),
        u("feed_forward_length", 48),
        u("attention.head_count", 4),
        (k("attention.head_count_kv"), Meta::U32Arr(vec![0, 2])),
        u("attention.key_length", HD as u32),
        u("attention.value_length", HD as u32),
        (k("rope.freq_base_swa"), Meta::F32(1.0e4)),
        (k("attention.layer_norm_rms_epsilon"), Meta::F32(1.0e-5)),
        u("attention.sliding_window", 4),
        (
            k("attention.sliding_window_pattern"),
            Meta::BoolArr(vec![false, true]),
        ),
        u("shortconv.l_cache", 4),
        (
            "tokenizer.ggml.eos_token_id".to_string(),
            Meta::U32(Q35_VOCAB as u32 - 1),
        ),
    ];
    let t = |name: &str, shape: Vec<usize>, fill: Fill| TensorSpec::new(name, shape, fill);
    let mut tensors = vec![
        t("token_embd.weight", vec![NE, Q35_VOCAB], Fill::Rand(0.5)),
        t("output_norm.weight", vec![NE], Fill::Gain),
        t("blk.0.shortconv.conv.weight", vec![4, NE], Fill::Rand(0.5)),
        t(
            "blk.0.shortconv.in_proj.weight",
            vec![NE, 3 * NE],
            Fill::Rand(0.4),
        ),
        t(
            "blk.0.shortconv.out_proj.weight",
            vec![NE, NE],
            Fill::Rand(0.3),
        ),
        t("blk.1.attn_q.weight", vec![NE, 4 * HD], Fill::Rand(0.3)),
        t("blk.1.attn_k.weight", vec![NE, 2 * HD], Fill::Rand(0.3)),
        t("blk.1.attn_v.weight", vec![NE, 2 * HD], Fill::Rand(0.3)),
        t("blk.1.attn_q_norm.weight", vec![HD], Fill::Gain),
        t("blk.1.attn_k_norm.weight", vec![HD], Fill::Gain),
        t(
            "blk.1.attn_output.weight",
            vec![4 * HD, NE],
            Fill::Rand(0.3),
        ),
        t("blk.1.attn_gate.weight", vec![NE, 4], Fill::Rand(1.0)),
    ];
    for l in 0..2 {
        let w = |name: &str| format!("blk.{l}.{name}.weight");
        tensors.push(t(&w("attn_norm"), vec![NE], Fill::Gain));
        tensors.push(t(&w("ffn_norm"), vec![NE], Fill::Gain));
        tensors.push(t(&w("ffn_gate"), vec![NE, 48], Fill::Rand(0.3)));
        tensors.push(t(&w("ffn_up"), vec![NE, 48], Fill::Rand(0.3)));
        tensors.push(t(&w("ffn_down"), vec![48, NE], Fill::Rand(0.3)));
    }
    SyntheticModel { meta, tensors }
}

/// A turn that does not extend the slot's tokens must start the short convolution from a
/// zeroed history: its logits equal a fresh slot's exactly. Its first token differs from the
/// previous turn's, so no prefix is reused and both runs prefill the same chunk from position 0.
#[test]
fn lfm3_divergent_turn_matches_a_fresh_slot() {
    let (g, cfg) = open_synthetic("lfm3-diverge", &lfm3_gguf());
    assert!(cfg.lfm3 && cfg.is_shortconv_layer(0) && cfg.is_swa_layer(1));
    let embd = std::sync::OnceLock::new();
    let (first, second) = ([3u32, 1, 4, 1, 5, 9, 2, 6], [7u32, 2, 8, 1, 8, 2]);
    let fresh = q35_logits(&g, &cfg, &embd, &second, &mut None);
    let mut slot = None;
    q35_logits(&g, &cfg, &embd, &first, &mut slot);
    let after = q35_logits(&g, &cfg, &embd, &second, &mut slot);
    assert_eq!(fresh.len(), Q35_VOCAB);
    assert_eq!(
        after, fresh,
        "a divergent turn reused the short convolution's history"
    );
}

/// A turn that extends the slot's tokens continues from its history and KV rows, prefilling
/// only the new tokens, and lands on a fresh full prefill's logits. Past the four-token window,
/// so the window layer reads reused rows. Not bit-exact: the two runs batch the rows
/// differently.
#[test]
fn lfm3_extending_turn_matches_a_fresh_prefill() {
    let (g, cfg) = open_synthetic("lfm3-extend", &lfm3_gguf());
    let embd = std::sync::OnceLock::new();
    let first = [3u32, 1, 4, 1, 5, 9, 2, 6];
    let second = [&first[..], &[5, 3, 5, 8]].concat();
    let fresh = q35_logits(&g, &cfg, &embd, &second, &mut None);
    let mut slot = None;
    q35_logits(&g, &cfg, &embd, &first, &mut slot);
    let extended = q35_logits(&g, &cfg, &embd, &second, &mut slot);
    let err = fresh
        .iter()
        .zip(&extended)
        .map(|(a, b)| (a - b).abs())
        .fold(0f32, infr_testkit::nan_max);
    assert!(
        err < 1e-4,
        "an extending turn misses a fresh prefill by {err}"
    );
}

/// The norm-weight matcher takes the MTP head's norms and every per-layer and global norm, and
/// refuses tensors that only resemble one.
#[test]
fn the_norm_matcher_takes_exactly_the_listed_norm_tensors() {
    for yes in [
        "blk.3.nextn.enorm.weight",
        "blk.3.nextn.hnorm.weight",
        "blk.3.nextn.shared_head_norm.weight",
        "blk.12.attn_q_norm.weight",
        "blk.0.indexer.k_norm.weight",
        "output_norm.weight",
    ] {
        assert!(super::is_norm_weight(yes), "{yes}");
    }
    for no in [
        "blk.0.nextn.eh_proj.weight",
        "blk.0.ffn_norm.bias",
        "blk.0.attn_norm_x.weight",
        "blk.0.ffn_gate_inp.scale",
        "token_embd.weight",
    ] {
        assert!(!super::is_norm_weight(no), "{no}");
    }
}

/// Every norm weight reaches the backend as f32 whatever the file stores, for f16 and for bf16
/// sources alike: the GPU norm kernels read plain floats. Checked on the dtype each weight is
/// handed to the binder with, and on the logits against the same model with f32 norms (the
/// values are exact in f16 and bf16, so they must not move).
#[test]
fn norm_weights_reach_the_backend_as_f32_from_f16_and_bf16_files() {
    let is_norm = |name: &str| name.ends_with("_norm.weight");
    let with_norms = |bf16: Option<bool>| {
        let mut m = lfm3_gguf();
        for t in &mut m.tensors {
            if let (true, Some(bf16)) = (is_norm(&t.name), bf16) {
                // Multiples of 1/8 near 1 are exact in both half formats.
                let v: Vec<f32> = (0..t.numel()).map(|i| 1.0 + (i % 5) as f32 / 8.0).collect();
                t.fill = if bf16 {
                    Fill::ExactBf16(v)
                } else {
                    Fill::ExactF16(v)
                };
            } else if is_norm(&t.name) {
                let v: Vec<f32> = (0..t.numel()).map(|i| 1.0 + (i % 5) as f32 / 8.0).collect();
                t.fill = Fill::Exact(v);
            }
        }
        m
    };
    let prompt = [3u32, 1, 4, 1, 5, 9];
    let run = |tag: &str, bf16: Option<bool>| {
        let (g, cfg) = open_synthetic(tag, &with_norms(bf16));
        let be = infr_cpu::CpuBackend::new();
        let inner = crate::seam::cpu_upload_bind(&be);
        let seen = std::sync::Mutex::new(Vec::new());
        let bind = |name: &str, tb, dt, n| {
            seen.lock().unwrap().push((name.to_string(), dt));
            inner(name, tb, dt, n)
        };
        let logits = fresh_logits(&be, &bind, &g, &cfg, &EngineConfig::default(), &prompt);
        (logits, seen.into_inner().unwrap())
    };
    let (want, _) = run("norm-f32", None);
    for (tag, bf16) in [("norm-f16", false), ("norm-bf16", true)] {
        let (got, seen) = run(tag, Some(bf16));
        let norms: Vec<_> = seen.iter().filter(|(n, _)| is_norm(n)).collect();
        assert!(!norms.is_empty(), "{tag}: no norm weight was bound");
        for (name, dt) in &norms {
            assert_eq!(
                *dt,
                infr_core::DType::F32,
                "{tag}: {name} was bound as {dt:?}"
            );
        }
        assert_eq!(got, want, "{tag}: widened norms moved the logits");
    }
}

/// A prefill cancelled between two chunks has advanced qwen35's recurrent state past the
/// prefix `cached` keeps, so the next call must not reuse that state: its logits equal a
/// fresh slot's.
#[test]
fn qwen35_aborted_prefill_matches_a_fresh_slot() {
    let (g, cfg) = open_synthetic("qwen35-abort", &qwen35_gguf(false));
    let embd = std::sync::OnceLock::new();
    let mut ec = EngineConfig::default();
    ec.device.ubatch = Some(2);
    let be = infr_cpu::CpuBackend::new();
    let run =
        |prompt: &[u32], state: &mut Option<SeamKv>, req: Option<&crate::sampling::RequestCtx>| {
            let mut logits = Vec::new();
            super::generate_dense_backend(
                &be,
                &crate::seam::cpu_upload_bind(&be),
                &g,
                &cfg,
                &ec,
                TokenEmbd::new(&embd, &g, &cfg),
                None,
                prompt,
                1,
                |_| {},
                state,
                32,
                None,
                None,
                None,
                Some(&mut logits),
                None,
                None,
                req,
            )
            .map(|_| logits)
        };
    let first = Q35_FIRST;
    // Extends `first`, so its prefill starts at `first.len()`; cancelled after one chunk.
    let cut = [&first[..], &[7, 2, 8, 1, 8, 2]].concat();
    let then = [&first[..], &[5, 5, 3]].concat();

    let fresh = run(&then, &mut None, None).expect("fresh slot");
    let mut slot = None;
    run(&first, &mut slot, None).expect("first turn");
    let req = crate::sampling::RequestCtx::new(Default::default()).abort_at_poll(1);
    let err = run(&cut, &mut slot, Some(&req)).expect_err("the prefill was not cancelled");
    assert!(
        err.to_string().contains("cancelled during prompt prefill"),
        "{err}"
    );
    let after = run(&then, &mut slot, None).expect("turn after the cancel");
    assert_eq!(fresh.len(), Q35_VOCAB);
    assert_eq!(
        after, fresh,
        "the next call reused a recurrent state the cancelled prefill had advanced"
    );
}

/// One Vulkan generation on the synthetic qwen35 (with its attention layer) through `be`,
/// returning the generated ids and the stats: `req`, when given without a decode feed, is
/// aborted on the first kept token, so a chained decode stops there; one with a feed runs its
/// whole decode.
type Q35Run<'a> = dyn Fn(
        &dyn infr_core::backend::Backend,
        &[u32],
        usize,
        &mut Option<SeamKv>,
        Option<&crate::sampling::RequestCtx>,
        Option<&mut Vec<f32>>,
    ) -> (Vec<u32>, crate::GenStats)
    + 'a;

/// Build the Vulkan fixture for the qwen35 chain tests and hand `body` the device and a runner
/// ([`with_chain_vulkan`] on the synthetic qwen35 with its attention layer).
fn with_q35_vulkan(body: impl FnOnce(&infr_vulkan::VulkanBackend, &Q35Run<'_>)) {
    with_chain_vulkan(
        "qwen35-chain",
        &qwen35_gguf(true),
        EngineConfig::default(),
        32,
        |cfg| assert!(cfg.is_qwen35_attn_layer(1)),
        body,
    );
}

/// Open `model` on Vulkan with `ec` and a `ctx`-token slot, check its config with `check`, and
/// hand `body` the device and a runner — or skip without a device, or on one whose decode
/// chain is a single step (an integrated GPU caps it so), where no chain runs and the decode
/// loop takes no prefill-boundary snapshot, so the snapshot tests' mechanism cannot be
/// reached. The skip names the reason on the harness's own stderr, so it shows without
/// `--nocapture`.
fn with_chain_vulkan(
    tag: &str,
    model: &SyntheticModel,
    ec: EngineConfig,
    ctx: usize,
    check: impl FnOnce(&Config),
    body: impl FnOnce(&infr_vulkan::VulkanBackend, &Q35Run<'_>),
) {
    use std::io::Write;
    let Some(vk) = infr_testkit::gpu_or_skip_noted(infr_vulkan::VulkanBackend::new()) else {
        return;
    };
    let name = infr_core::backend::Backend::capabilities(&vk).name;
    let chain = infr_core::backend::Backend::max_decode_chain(&vk);
    if chain < 2 {
        let _ = writeln!(
            std::io::stderr().lock(),
            "skip: {name} runs a decode chain of {chain}, so no chain or prefill-boundary \
             snapshot happens and the snapshot tests cannot exercise it"
        );
        return;
    }
    with_vulkan_run(&vk, tag, model, ec, ctx, check, body);
}

/// [`with_chain_vulkan`] on a device the caller opened, whatever its decode chain.
fn with_vulkan_run(
    vk: &infr_vulkan::VulkanBackend,
    tag: &str,
    model: &SyntheticModel,
    ec: EngineConfig,
    ctx: usize,
    check: impl FnOnce(&Config),
    body: impl FnOnce(&infr_vulkan::VulkanBackend, &Q35Run<'_>),
) {
    let name = infr_core::backend::Backend::capabilities(vk).name;
    eprintln!("vulkan device: {name}");
    let (g, cfg) = open_synthetic(tag, model);
    check(&cfg);
    let embd = std::sync::OnceLock::new();
    let _scope = crate::seam::enter_backend_scope(vk);
    let bind =
        crate::seam::vulkan_moe_binder(vk, &g, &cfg, &ec, true, ctx).expect("vulkan weight binder");
    let run = |be: &dyn infr_core::backend::Backend,
               prompt: &[u32],
               max_new: usize,
               state: &mut Option<SeamKv>,
               req: Option<&crate::sampling::RequestCtx>,
               logits: Option<&mut Vec<f32>>| {
        super::generate_dense_backend(
            be,
            &*bind,
            &g,
            &cfg,
            &ec,
            TokenEmbd::new(&embd, &g, &cfg),
            None,
            prompt,
            max_new,
            |_| {
                if let Some(r) = req.filter(|r| r.decode_feed().is_none()) {
                    r.abort();
                }
            },
            state,
            ctx,
            None,
            None,
            None,
            logits,
            None,
            None,
            req,
        )
        .expect("synthetic generation on Vulkan")
    };
    body(vk, &run);
}

/// The logits for `then` on a fresh slot that first prefilled `first` minus its last token
/// (`max_new = 0`): the same split a turn resuming from `first`'s prefill boundary takes —
/// those rows, then the rest of `then` — so the two agree bit for bit.
fn q35_boundary_reference(
    vk: &infr_vulkan::VulkanBackend,
    run: &Q35Run<'_>,
    first: &[u32],
    then: &[u32],
) -> Vec<f32> {
    let mut slot = None;
    run(vk, first, 0, &mut slot, None, None);
    let mut logits = Vec::new();
    run(vk, then, 1, &mut slot, None, Some(&mut logits));
    logits
}

const Q35_FIRST: [u32; 8] = [3, 1, 4, 1, 5, 9, 2, 6];

/// The least gap between a reference's top two logits at which
/// `a_decode_feed_reaches_the_device_vulkan` compares a step's token: a batched prefill and
/// a decode step round differently, and on this model's logits that difference stays far
/// below this.
const FEED_ARGMAX_MARGIN: f32 = 0.05;

/// How many of that test's steps must be clear of a near tie, so it cannot pass by
/// comparing none.
const FEED_MIN_COMPARED: usize = 4;

/// The gap between the largest and the second largest of `logits`.
fn top_two_gap(logits: &[f32]) -> f32 {
    let (mut a, mut b) = (f32::NEG_INFINITY, f32::NEG_INFINITY);
    for &x in logits {
        if x > a {
            (a, b) = (x, a);
        } else if x > b {
            b = x;
        }
    }
    a - b
}

/// The Vulkan half of `a_decode_feed_replaces_the_sampled_tokens`: each fed step's sampled
/// token is the device's greedy answer to the prompt and the feed before it, so the device
/// consumed the fed ids (the slot's record alone is the host's). A chain feeds each step the
/// id the device sampled, so a fed decode must not chain. Run on the replayed decode and on the
/// static one (`kernels.vulkan.no_replay`), which uploads its own fed id each step.
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn a_decode_feed_reaches_the_device_vulkan() {
    for no_replay in [false, true] {
        let mut ec = infr_core::config::Config::load_from_layers(&[
            infr_core::config::ConfigLayer::env().expect("env layer"),
        ]);
        ec.kernels.vulkan.no_replay = no_replay;
        ec.sampling.ignore_eos = true;
        let Some(vk) = infr_testkit::gpu_or_skip_noted(infr_vulkan::VulkanBackend::new_with(
            std::sync::Arc::new(ec.clone()),
        )) else {
            return;
        };
        eprintln!("no_replay = {no_replay}");
        with_vulkan_run(
            &vk,
            "qwen35-feed",
            &qwen35_gguf(true),
            ec,
            32,
            |cfg| assert!(cfg.is_qwen35_attn_layer(1)),
            |vk, run| {
                let first = Q35_FIRST;
                let n = 6;
                let (plain, stats) = run(vk, &first, n, &mut None, None, None);
                assert_eq!(plain.len(), n);
                let chains = infr_core::backend::Backend::max_decode_chain(vk) >= 2;
                if chains && !no_replay {
                    assert!(stats.n_chained > 0, "the plain decode did not chain");
                }
                // Differs from what the model samples at every step.
                let feed: Vec<u32> = plain.iter().map(|&t| (t + 7) % Q35_VOCAB as u32).collect();
                let req = crate::sampling::RequestCtx::new(Default::default())
                    .with_decode_feed(feed.clone());
                let mut slot = None;
                let (out, stats) = run(vk, &first, n, &mut slot, Some(&req), None);
                assert_eq!(out.len(), n);
                assert_eq!(stats.n_chained, 0, "a fed decode chained");
                let kv = slot.as_ref().expect("slot initialized");
                assert_eq!(kv.cached, [&first[..], &feed[..n - 1]].concat());
                // The reference prefills where the fed decode stepped, so the two may round
                // differently: a step is compared only where the reference's top two logits
                // are further apart than that rounding could close.
                let mut compared = 0;
                for i in 0..n {
                    let seen = [&first[..], &feed[..i]].concat();
                    let mut logits = Vec::new();
                    let (fresh, _) = run(vk, &seen, 1, &mut None, None, Some(&mut logits));
                    let gap = top_two_gap(&logits);
                    eprintln!("step {i}: reference top-1/top-2 gap {gap}");
                    if gap <= FEED_ARGMAX_MARGIN {
                        continue;
                    }
                    compared += 1;
                    assert_eq!(
                        out[i], fresh[0],
                        "step {i} did not answer the fed sequence on the device"
                    );
                }
                assert!(
                    compared >= FEED_MIN_COMPARED,
                    "only {compared} of {n} steps were clear of a near tie"
                );
            },
        );
    }
}

/// A chained decode runs every step of its chain on the device, so a stop partway through
/// leaves qwen35's recurrent state past the tokens `cached` records. A next prompt that
/// extends `cached` must not reuse that state, and must not pay for it with a prefill from
/// zero either: it resumes from the snapshot the decode loop took at the first turn's prefill
/// boundary, and its logits equal a slot that ran the same rows without the overrun.
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn qwen35_chain_stopped_early_is_not_reused_vulkan() {
    with_q35_vulkan(|vk, run| {
        let first = Q35_FIRST;
        let second = [&first[..], &[7, 2]].concat();
        let reference = q35_boundary_reference(vk, run, &first, &second);

        // Stop after the first kept token of a chain several steps long.
        let mut slot = None;
        let req = crate::sampling::RequestCtx::new(Default::default());
        run(vk, &first, 6, &mut slot, Some(&req), None);
        let kv = slot.as_ref().expect("slot initialized");
        assert_eq!(kv.cached, first, "only the prompt was fed");
        assert!(
            kv.written_end > kv.cached.len(),
            "the chain did not run past the stop (written to {}), so this test checks nothing",
            kv.written_end
        );

        let mut after = Vec::new();
        let (_, stats) = run(vk, &second, 1, &mut slot, None, Some(&mut after));
        // The first turn's prefill boundary: every prompt token but the last, which the
        // decode loop feeds.
        assert_eq!(
            stats.n_cached,
            first.len() - 1,
            "the next turn did not resume from the prefill-boundary snapshot"
        );
        assert_eq!(reference.len(), Q35_VOCAB);
        assert_eq!(
            after, reference,
            "the next turn reused a recurrent state the chain had advanced past the stop"
        );
    });
}

/// The synthetic qwen35 (with its attention layer, so it chains) loaded as a `SeamModel`, with
/// `eos` as its end token and a vocabulary its tokenizer can be built from.
fn q35_seam_model(eos: u32) -> (TempGguf, crate::SeamModel) {
    let mut m = qwen35_gguf(true);
    const EOS: &str = "tokenizer.ggml.eos_token_id";
    assert!(
        m.meta.iter().any(|(k, _)| k == EOS),
        "the synthetic qwen35 names no end token to replace"
    );
    m.meta.retain(|(k, _)| k != EOS);
    m.meta.extend([
        ("tokenizer.ggml.model".to_string(), Meta::Str("gpt2".into())),
        (
            "tokenizer.ggml.tokens".to_string(),
            Meta::StrArr((0..Q35_VOCAB).map(|i| format!("t{i}")).collect()),
        ),
        (
            "tokenizer.ggml.merges".to_string(),
            Meta::StrArr(Vec::new()),
        ),
        (EOS.to_string(), Meta::U32(eos)),
    ]);
    let tmp = TempGguf::write(&format!("q35-seam-eos{eos}"), &m);
    let model = crate::SeamModel::load_with(
        tmp.path(),
        None,
        std::sync::Arc::new(EngineConfig::default()),
    )
    .expect("synthetic qwen35 load");
    (tmp, model)
}

/// The resume `greedy_tail_vulkan` takes is exactly the chained one: a recurrent model, a
/// generation that chained and ended on an end token, and a step that reused every prompt
/// token but the last. Without a chain the decode never runs past its stop, so the same
/// resume after a per-token generation stays an error, and so does any other reuse.
#[test]
fn only_a_chained_recurrent_stop_resumes_at_the_boundary() {
    use crate::GenStats;
    let (plen, seq) = (8, 12);
    let gen = |n_chained, natural_stop| GenStats {
        n_chained,
        natural_stop,
        ..Default::default()
    };
    let step = |n_cached, n_prompt| GenStats {
        n_cached,
        n_prompt,
        ..Default::default()
    };
    let resume = step(plen - 1, seq - (plen - 1));
    let ok = |recurrent, g: &GenStats, s: &GenStats| {
        crate::seam::resumed_at_boundary(recurrent, g, s, plen, seq)
    };
    assert!(ok(true, &gen(3, true), &resume));
    assert!(!ok(true, &gen(0, true), &resume), "no chain ran");
    assert!(!ok(false, &gen(3, true), &resume), "no recurrent state");
    assert!(!ok(true, &gen(3, false), &resume), "no end token");
    assert!(
        !ok(true, &gen(3, true), &step(seq - 1, 1)),
        "the plain reuse"
    );
    assert!(
        !ok(true, &gen(3, true), &step(plen - 2, seq - (plen - 2))),
        "another reuse"
    );
}

/// A chained greedy generation of a recurrent model that ends on an end token ran its chain
/// past it on the device, so the step after it resumes from the prefill-boundary snapshot.
/// `greedy_tail_vulkan` takes exactly that resume and says so, rather than refuse it as a
/// re-prefill, which failed the tolerance gate's greedy check on every device that chains.
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn a_chained_generation_ended_by_an_end_token_resumes_at_the_boundary_vulkan() {
    use std::io::Write;
    let Some(vk) = infr_testkit::gpu_or_skip_noted(infr_vulkan::VulkanBackend::new()) else {
        return;
    };
    let chain = infr_core::backend::Backend::max_decode_chain(&vk);
    drop(vk);
    if chain < 2 {
        let _ = writeln!(
            std::io::stderr().lock(),
            "skip: a decode chain of {chain} runs no chain past an end token"
        );
        return;
    }
    const N: usize = 12;
    // An end token outside the vocabulary: the generation runs its whole length.
    let (_free_file, free) = q35_seam_model(Q35_VOCAB as u32);
    let full = free
        .greedy_tail_vulkan(|_| {}, &Q35_FIRST, N)
        .expect("the generation without an end token");
    assert!(
        !full.natural_stop && full.chained > 0 && !full.resumed_at_boundary,
        "the run without an end token chained {} tokens and stopped itself: {}",
        full.chained,
        full.natural_stop
    );
    // Make the first token sampled after the first step, and not before it, the end token.
    let k = (1..full.ids.len())
        .find(|&k| !full.ids[..k].contains(&full.ids[k]))
        .expect("a token first sampled after the first step");
    let (_stop_file, stopping) = q35_seam_model(full.ids[k]);
    let t = stopping
        .greedy_tail_vulkan(|_| {}, &Q35_FIRST, N)
        .expect("the step after a generation that ended on an end token");
    assert!(
        t.natural_stop,
        "the generation did not stop on its end token"
    );
    assert_eq!(t.ids, full.ids[..=k], "the generation stopped elsewhere");
    assert!(
        t.resumed_at_boundary,
        "the step after the stop did not resume from the prefill boundary, so this test \
         checks nothing"
    );
}

/// A turn that ended cleanly and is then sent again unchanged cannot reuse its state (that
/// would sample from the state after the whole prompt and the reply), but it can resume from
/// the snapshot at the prefill boundary instead of re-prefilling from zero.
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn qwen35_identical_resend_resumes_from_the_boundary_vulkan() {
    with_q35_vulkan(|vk, run| {
        let first = Q35_FIRST;
        let reference = q35_boundary_reference(vk, run, &first, &first);

        let mut slot = None;
        run(vk, &first, 2, &mut slot, None, None);
        let kv = slot.as_ref().expect("slot initialized");
        assert_eq!(kv.written_end, kv.cached.len(), "the turn ended cleanly");

        let mut again = Vec::new();
        let (_, stats) = run(vk, &first, 1, &mut slot, None, Some(&mut again));
        assert_eq!(
            stats.n_cached,
            first.len() - 1,
            "the resend did not resume from the prefill-boundary snapshot"
        );
        assert_eq!(again, reference);
    });
}

/// What a test wrapper around the Vulkan backend changes. Each hook defaults to the device's
/// own answer, so a wrapper overrides only what it tests; [`Hooked`] makes it a backend.
trait VkHooks: Send + Sync {
    fn vk(&self) -> &infr_vulkan::VulkanBackend;
    fn alloc(
        &self,
        bytes: usize,
        usage: infr_core::backend::BufferUsage,
    ) -> infr_core::error::Result<Box<dyn infr_core::backend::Buffer>> {
        self.vk().alloc(bytes, usage)
    }
    fn copy_buffer(
        &self,
        src: &dyn infr_core::backend::Buffer,
        dst: &dyn infr_core::backend::Buffer,
        bytes: usize,
    ) -> infr_core::error::Result<()> {
        self.vk().copy_buffer(src, dst, bytes)
    }
    fn execute_chain(
        &self,
        plan: &dyn infr_core::backend::Plan,
        bindings: &infr_core::backend::Bindings,
        n: usize,
    ) -> infr_core::error::Result<Option<Vec<u32>>> {
        self.vk().execute_chain(plan, bindings, n)
    }
    fn max_decode_chain(&self) -> usize {
        self.vk().max_decode_chain()
    }
}

/// A [`VkHooks`] wrapper as a backend, reached through `Deref` for its own fields. It forwards
/// to the Vulkan backend what the decode loop and its slot ask: allocation, transfers,
/// compile and execute, the replay and chain answers, the paging answers and the KV layout,
/// going through a hook where there is one. Every other method keeps the trait's default, not
/// the device's: the KV spill and overflow hooks, the live budget, the weight-progress scope,
/// `copy_kv_prefix`, `op_phase`, the paged-MoE layer list and promotion, `host_streams`,
/// `deltanet_strided` and `eb_sample_reduce`.
struct Hooked<H>(H);

impl<H> std::ops::Deref for Hooked<H> {
    type Target = H;
    fn deref(&self) -> &H {
        &self.0
    }
}

impl<H: VkHooks> infr_core::backend::Backend for Hooked<H> {
    fn name(&self) -> &str {
        self.0.vk().name()
    }
    fn capabilities(&self) -> infr_core::backend::Capabilities {
        self.0.vk().capabilities()
    }
    fn kv_row_align(&self) -> infr_core::KvRowAlign {
        self.0.vk().kv_row_align()
    }
    fn kv_alloc_cost(&self) -> infr_core::backend::KvAllocCost {
        self.0.vk().kv_alloc_cost()
    }
    fn alloc(
        &self,
        bytes: usize,
        usage: infr_core::backend::BufferUsage,
    ) -> infr_core::error::Result<Box<dyn infr_core::backend::Buffer>> {
        self.0.alloc(bytes, usage)
    }
    fn alloc_uninit(
        &self,
        bytes: usize,
        usage: infr_core::backend::BufferUsage,
    ) -> infr_core::error::Result<Box<dyn infr_core::backend::Buffer>> {
        self.0.vk().alloc_uninit(bytes, usage)
    }
    fn upload(
        &self,
        dst: &dyn infr_core::backend::Buffer,
        src: &[u8],
    ) -> infr_core::error::Result<()> {
        self.0.vk().upload(dst, src)
    }
    fn download(
        &self,
        src: &dyn infr_core::backend::Buffer,
        dst: &mut [u8],
    ) -> infr_core::error::Result<()> {
        self.0.vk().download(src, dst)
    }
    fn device_alloc_room(&self) -> Option<u64> {
        self.0.vk().device_alloc_room()
    }
    fn device_reclaimable(&self) -> Option<u64> {
        self.0.vk().device_reclaimable()
    }
    fn release_reclaimable(&self) {
        self.0.vk().release_reclaimable()
    }
    fn activation_peak(&self) -> Option<u64> {
        self.0.vk().activation_peak()
    }
    fn copy_buffer(
        &self,
        src: &dyn infr_core::backend::Buffer,
        dst: &dyn infr_core::backend::Buffer,
        bytes: usize,
    ) -> infr_core::error::Result<()> {
        self.0.copy_buffer(src, dst, bytes)
    }
    fn compile(
        &self,
        graph: &infr_core::graph::Graph,
    ) -> infr_core::error::Result<Box<dyn infr_core::backend::Plan>> {
        self.0.vk().compile(graph)
    }
    fn execute(
        &self,
        plan: &dyn infr_core::backend::Plan,
        bindings: &infr_core::backend::Bindings,
    ) -> infr_core::error::Result<()> {
        self.0.vk().execute(plan, bindings)
    }
    fn execute_chain(
        &self,
        plan: &dyn infr_core::backend::Plan,
        bindings: &infr_core::backend::Bindings,
        n: usize,
    ) -> infr_core::error::Result<Option<Vec<u32>>> {
        self.0.execute_chain(plan, bindings, n)
    }
    fn max_decode_chain(&self) -> usize {
        self.0.max_decode_chain()
    }
    fn decode_replay_ready(
        &self,
        plan: &dyn infr_core::backend::Plan,
        bindings: &infr_core::backend::Bindings,
    ) -> bool {
        self.0.vk().decode_replay_ready(plan, bindings)
    }
    fn sync(&self) -> infr_core::error::Result<()> {
        self.0.vk().sync()
    }
    fn moe_paged(&self) -> bool {
        self.0.vk().moe_paged()
    }
    fn dense_paged(&self) -> bool {
        self.0.vk().dense_paged()
    }
    fn dense_holds_every_block(&self) -> bool {
        self.0.vk().dense_holds_every_block()
    }
}

/// Vulkan hooks (run as [`Hooked`], which says what reaches the device) refusing every
/// `KvCache` allocation once `refuse` is set — the VRAM guard turning down the snapshot's
/// second copy of the recurrent state. There is no knob that makes the real guard refuse a
/// chosen allocation.
///
/// It also fails the `fail_copy_at`-th `copy_buffer` (counted in `copies`, 0 = never), for a
/// device copy that dies partway through restoring a snapshot.
struct RefuseKv<'a> {
    vk: &'a infr_vulkan::VulkanBackend,
    refuse: std::sync::atomic::AtomicBool,
    refused: std::sync::atomic::AtomicUsize,
    fail_copy_at: std::sync::atomic::AtomicUsize,
    copies: std::sync::atomic::AtomicUsize,
}

impl VkHooks for RefuseKv<'_> {
    fn vk(&self) -> &infr_vulkan::VulkanBackend {
        self.vk
    }
    fn alloc(
        &self,
        bytes: usize,
        usage: infr_core::backend::BufferUsage,
    ) -> infr_core::error::Result<Box<dyn infr_core::backend::Buffer>> {
        use std::sync::atomic::Ordering::Relaxed;
        if self.refuse.load(Relaxed) && usage == infr_core::backend::BufferUsage::KvCache {
            self.refused.fetch_add(1, Relaxed);
            return Err(infr_core::error::Error::Backend(
                "test: VRAM budget exceeded".into(),
            ));
        }
        self.vk.alloc(bytes, usage)
    }
    fn copy_buffer(
        &self,
        src: &dyn infr_core::backend::Buffer,
        dst: &dyn infr_core::backend::Buffer,
        bytes: usize,
    ) -> infr_core::error::Result<()> {
        use std::sync::atomic::Ordering::Relaxed;
        let n = self.copies.fetch_add(1, Relaxed) + 1;
        if n == self.fail_copy_at.load(Relaxed) {
            return Err(infr_core::error::Error::Backend(
                "test: device copy failed".into(),
            ));
        }
        self.vk.copy_buffer(src, dst, bytes)
    }
}

/// The prefill-boundary snapshot is best effort: when its allocation is refused the turn
/// still succeeds, the refusal is remembered rather than retried every turn, and a turn after
/// a stop mid-chain re-prefills from zero and is still correct.
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn qwen35_refused_snapshot_is_best_effort_vulkan() {
    use std::sync::atomic::Ordering::Relaxed;
    with_q35_vulkan(|vk, run| {
        let first = Q35_FIRST;
        let second = [&first[..], &[7, 2]].concat();
        let mut fresh = Vec::new();
        run(vk, &second, 1, &mut None, None, Some(&mut fresh));

        let be = Hooked(RefuseKv {
            vk,
            refuse: false.into(),
            refused: 0.into(),
            fail_copy_at: 0.into(),
            copies: 0.into(),
        });
        // Allocate the slot's own state and cache first; refuse only what comes after.
        let mut slot = None;
        run(&be, &first, 1, &mut slot, None, None);
        be.refuse.store(true, Relaxed);
        let req = crate::sampling::RequestCtx::new(Default::default());
        run(
            &be,
            &[&first[..], &[5]].concat(),
            6,
            &mut slot,
            Some(&req),
            None,
        );
        assert_eq!(
            be.refused.load(Relaxed),
            1,
            "the snapshot was attempted once"
        );
        assert!(slot.as_ref().expect("slot").delta_snapshot_refused);

        let mut after = Vec::new();
        let (_, stats) = run(&be, &second, 1, &mut slot, None, Some(&mut after));
        assert_eq!(
            stats.n_cached, 0,
            "no snapshot, so the state restarts from zero"
        );
        assert_eq!(after, fresh);

        run(&be, &first, 6, &mut slot, None, None);
        assert_eq!(
            be.refused.load(Relaxed),
            1,
            "a refused snapshot is not retried"
        );
    });
}

/// A resume whose snapshot copy fails partway leaves the live state half restored. The slot
/// must not go on claiming the old `cached`: a next prompt that extends it would take plain
/// reuse and decode on that state. Instead the next turn zeroes, and matches a fresh slot.
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn qwen35_failed_resume_is_not_reused_vulkan() {
    use std::sync::atomic::Ordering::Relaxed;
    with_q35_vulkan(|vk, run| {
        let first = Q35_FIRST;
        let be = Hooked(RefuseKv {
            vk,
            refuse: false.into(),
            refused: 0.into(),
            fail_copy_at: 0.into(),
            copies: 0.into(),
        });
        let mut slot = None;
        run(&be, &first, 2, &mut slot, None, None);
        let kv = slot.as_ref().expect("slot initialized");
        assert_eq!(kv.written_end, kv.cached.len(), "the turn ended cleanly");
        let then = [&kv.cached[..], &[5]].concat();
        let mut fresh = Vec::new();
        run(vk, &then, 1, &mut None, None, Some(&mut fresh));

        // An identical resend resumes from the boundary snapshot; fail its SECOND copy, so
        // the first layer buffer is already restored when the error comes back.
        be.copies.store(0, Relaxed);
        be.fail_copy_at.store(2, Relaxed);
        let failed = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            run(&be, &first, 1, &mut slot, None, None)
        }));
        be.fail_copy_at.store(0, Relaxed);
        let msg = failed
            .expect_err("the resume did not fail")
            .downcast::<String>()
            .map(|m| *m)
            .unwrap_or_default();
        assert!(msg.contains("test: device copy failed"), "{msg}");

        let mut after = Vec::new();
        let (_, stats) = run(&be, &then, 1, &mut slot, None, Some(&mut after));
        assert_eq!(
            stats.n_cached, 0,
            "the state after a failed resume was reused"
        );
        assert_eq!(after, fresh);
    });
}

/// Vulkan hooks (run as [`Hooked`], which says what reaches the device) reporting `max_chain`
/// as the decode chain whatever the device's own, and counting each `execute_chain` call in
/// `chains`. `run_steps` decides what a chain does: 0 declines it (no step runs), and `k` runs
/// the first `k` of the `n` steps asked for on the device and returns their ids, counting in
/// `cut` each call that returned fewer than `n`.
struct ChainProbe<'a> {
    vk: &'a infr_vulkan::VulkanBackend,
    max_chain: usize,
    run_steps: usize,
    chains: std::sync::atomic::AtomicUsize,
    cut: std::sync::atomic::AtomicUsize,
}

impl<'a> ChainProbe<'a> {
    fn new(vk: &'a infr_vulkan::VulkanBackend, max_chain: usize, run_steps: usize) -> Hooked<Self> {
        Hooked(Self {
            vk,
            max_chain,
            run_steps,
            chains: 0.into(),
            cut: 0.into(),
        })
    }
}

impl VkHooks for ChainProbe<'_> {
    fn vk(&self) -> &infr_vulkan::VulkanBackend {
        self.vk
    }
    fn execute_chain(
        &self,
        plan: &dyn infr_core::backend::Plan,
        bindings: &infr_core::backend::Bindings,
        n: usize,
    ) -> infr_core::error::Result<Option<Vec<u32>>> {
        use std::sync::atomic::Ordering::Relaxed;
        self.chains.fetch_add(1, Relaxed);
        if self.run_steps == 0 {
            return Ok(None);
        }
        let ids = self
            .vk
            .execute_chain(plan, bindings, n.min(self.run_steps))?;
        if ids.as_ref().is_some_and(|ids| ids.len() < n) {
            self.cut.fetch_add(1, Relaxed);
        }
        Ok(ids)
    }
    fn max_decode_chain(&self) -> usize {
        self.max_chain
    }
}

/// How many tokens each run of the chain-draw tests decodes.
const CHAIN_DRAW_TOKENS: usize = 32;
/// The seed those runs sample with.
const CHAIN_DRAW_SEED: u64 = 123_456_789;
/// The slot those runs open, with room for [`Q35_FIRST`] and every decoded token.
const CHAIN_DRAW_CTX: usize = 64;

/// [`with_vulkan_run`] on the synthetic llama, sampled on the device: temperature with a
/// `top_k` inside the vocabulary (`gpu_sample`), seeded with `seed`, EOS ignored so each run
/// decodes [`CHAIN_DRAW_TOKENS`]. The embedding table is f16, a dtype the device-side gather
/// reads, which a decode chain needs. A dense model takes no prefill-boundary snapshot, so a
/// run that chains and one that does not do the same work outside the chain. `body` gets the
/// device and a decode of [`Q35_FIRST`] on a fresh slot through the backend it is handed.
fn with_sampled_llama_vulkan(
    vk: &infr_vulkan::VulkanBackend,
    seed: u64,
    body: impl FnOnce(
        &infr_vulkan::VulkanBackend,
        &dyn Fn(&dyn infr_core::backend::Backend) -> (Vec<u32>, crate::GenStats),
    ),
) {
    let mut ec = EngineConfig::default();
    ec.sampling.temp = 0.8;
    ec.sampling.top_k = 8;
    ec.sampling.seed = Some(seed);
    ec.sampling.ignore_eos = true;
    let mut model = llama_gguf("llama", None);
    let embd = model
        .tensors
        .iter_mut()
        .find(|t| t.name == "token_embd.weight")
        .expect("the embedding table");
    embd.fill = Fill::ExactF16(embd.values());
    with_vulkan_run(
        vk,
        "llama-chain-draws",
        &model,
        ec,
        CHAIN_DRAW_CTX,
        |_| {},
        |vk, run| {
            body(vk, &|be| {
                run(be, &Q35_FIRST, CHAIN_DRAW_TOKENS, &mut None, None, None)
            })
        },
    );
}

/// A decode chain the backend declines runs no step, so it spends no sampling draw: with a
/// fixed seed, a run whose every chain is declined samples the same tokens as one that never
/// chains. The wrapper declines without touching the device, so any Vulkan device runs it.
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn a_declined_chain_spends_no_draws() {
    use std::sync::atomic::Ordering::Relaxed;
    let Some(vk) = infr_testkit::gpu_or_skip_noted(infr_vulkan::VulkanBackend::new()) else {
        return;
    };
    let mut reference = Vec::new();
    with_sampled_llama_vulkan(&vk, CHAIN_DRAW_SEED, |vk, decode| {
        let per_token = ChainProbe::new(vk, 1, 0);
        let (want, _) = decode(&per_token);
        assert_eq!(per_token.chains.load(Relaxed), 0, "the reference chained");
        assert_eq!(want.len(), CHAIN_DRAW_TOKENS);

        let declining = ChainProbe::new(vk, 8, 0);
        let (got, stats) = decode(&declining);
        assert!(declining.chains.load(Relaxed) > 0, "no chain was attempted");
        assert_eq!(stats.n_chained, 0);
        assert_eq!(got, want, "a declined chain moved the sampling stream");
        reference = want;
    });
    // The tokens depend on the draws at all, so the comparison above can fail.
    with_sampled_llama_vulkan(&vk, CHAIN_DRAW_SEED + 1, |vk, decode| {
        let per_token = ChainProbe::new(vk, 1, 0);
        let (other, _) = decode(&per_token);
        assert_ne!(other, reference, "another seed sampled the same tokens");
    });
}

/// A decode chain that returns fewer ids than asked spends the draws of the steps it ran and
/// no more: with a fixed seed, a run whose chains each stop after a few steps samples the same
/// tokens as one that never chains. The chain runs on the device, so this needs one whose own
/// decode chain is at least 2 (a discrete GPU); it skips elsewhere.
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn a_chain_cut_short_spends_only_the_draws_it_ran() {
    use std::io::Write;
    use std::sync::atomic::Ordering::Relaxed;
    let Some(vk) = infr_testkit::gpu_or_skip_noted(infr_vulkan::VulkanBackend::new()) else {
        return;
    };
    let chain = infr_core::backend::Backend::max_decode_chain(&vk);
    if chain < 2 {
        let name = infr_core::backend::Backend::capabilities(&vk).name;
        let _ = writeln!(
            std::io::stderr().lock(),
            "skip: {name} runs a decode chain of {chain}, so no chain runs on the device"
        );
        return;
    }
    with_sampled_llama_vulkan(&vk, CHAIN_DRAW_SEED, |vk, decode| {
        let per_token = ChainProbe::new(vk, 1, 0);
        let (want, _) = decode(&per_token);
        assert_eq!(want.len(), CHAIN_DRAW_TOKENS);

        let short = ChainProbe::new(vk, 8, 3);
        let (got, stats) = decode(&short);
        assert!(stats.n_chained > 0, "no chain ran on the device");
        assert!(short.cut.load(Relaxed) > 0, "no chain returned early");
        assert_eq!(got, want, "a chain cut short moved the sampling stream");
    });
}

/// The slot the LFM3 ring tests open: a prefill chunk short enough that the window layer's
/// ring holds fewer rows than the slot, so a long turn wraps it.
const LFM3_RING_CTX: usize = 256;
const LFM3_RING_UBATCH: usize = 16;

/// [`with_chain_vulkan`] on the synthetic LFM3 with [`LFM3_RING_UBATCH`]-row chunks, EOS
/// ignored so a turn decodes all it is asked to; `body` also gets the config and the window
/// layer's ring rows. The embedding table is f16, a dtype the device-side gather reads: a
/// decode chain needs that gather, and the f32 table would leave the decode per token.
fn with_lfm3_ring_vulkan(
    body: impl FnOnce(&infr_vulkan::VulkanBackend, &Q35Run<'_>, &Config, usize),
) {
    let mut ec = EngineConfig::default();
    ec.device.ubatch = Some(LFM3_RING_UBATCH);
    ec.sampling.ignore_eos = true;
    let checked = std::cell::Cell::new(None);
    let mut model = lfm3_gguf();
    let embd = model
        .tensors
        .iter_mut()
        .find(|t| t.name == "token_embd.weight")
        .expect("the embedding table");
    embd.fill = Fill::ExactF16(embd.values());
    with_chain_vulkan(
        "lfm3-ring-chain",
        &model,
        ec,
        LFM3_RING_CTX,
        |cfg| {
            assert!(cfg.is_shortconv_layer(0) && cfg.is_swa_layer(1));
            checked.set(Some(cfg.clone()));
        },
        |vk, run| {
            let cfg = checked.take().expect("the config was checked");
            let rows = crate::seam::kv_rows_at(
                &cfg,
                1,
                LFM3_RING_CTX,
                true,
                LFM3_RING_UBATCH,
                infr_core::backend::Backend::kv_row_align(vk),
            );
            assert!(
                rows < LFM3_RING_CTX,
                "the window ring must be shorter than the slot"
            );
            body(vk, run, &cfg, rows)
        },
    );
}

/// LFM3 resumes from the prefill-boundary snapshot with a window ring that has wrapped: the
/// short convolution's history comes back from the snapshot, the window layer reads ring rows
/// the stopped chain left intact, and the turn lands on a slot that ran the same rows without
/// the overrun.
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn lfm3_chain_stopped_early_resumes_past_the_window_vulkan() {
    with_lfm3_ring_vulkan(|vk, run, _, ring_rows| {
        let first: Vec<u32> = (0..100u32)
            .map(|i| (i * 7 + 3) % Q35_VOCAB as u32)
            .collect();
        let second = [&first[..], &[7, 2]].concat();
        let reference = q35_boundary_reference(vk, run, &first, &second);

        let mut slot = None;
        let req = crate::sampling::RequestCtx::new(Default::default());
        run(vk, &first, 6, &mut slot, Some(&req), None);
        let kv = slot.as_ref().expect("slot initialized");
        assert!(
            kv.kv_ring && kv.written_end > ring_rows,
            "the first turn must wrap the window ring (written to {}, {ring_rows} rows)",
            kv.written_end
        );
        assert!(
            kv.written_end > kv.cached.len(),
            "the chain did not run past the stop, so this test checks nothing"
        );

        let mut after = Vec::new();
        let (_, stats) = run(vk, &second, 1, &mut slot, None, Some(&mut after));
        assert_eq!(
            stats.n_cached,
            first.len() - 1,
            "the next turn did not resume from the prefill-boundary snapshot"
        );
        assert_eq!(reference.len(), Q35_VOCAB);
        assert_eq!(
            after, reference,
            "resuming past the window diverged from a slot without the overrun"
        );
    });
}

/// A snapshot is not resumed from once a later turn has recycled the ring rows its next
/// token's window reads: a long reply wraps the ring past the snapshot point, and a prompt
/// that diverges inside that reply must prefill from zero, matching a fresh slot.
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn lfm3_snapshot_behind_a_recycled_ring_is_not_resumed_vulkan() {
    with_lfm3_ring_vulkan(|vk, run, cfg, ring_rows| {
        let first: Vec<u32> = (0..100u32)
            .map(|i| (i * 7 + 3) % Q35_VOCAB as u32)
            .collect();
        let mut slot = None;
        run(vk, &first, 70, &mut slot, None, None);
        let kv = slot.as_ref().expect("slot initialized");
        assert_eq!(kv.written_end, kv.cached.len(), "the turn ended cleanly");
        assert_eq!(
            crate::seam::weights::delta_snapshot_len(&kv.mtp_delta_ckpt),
            Some(first.len() - 1),
            "no prefill-boundary snapshot was taken, so this test checks nothing"
        );
        // The snapshot sits at `first.len() - 1`; its next token's window reaches back
        // `swa_window` positions, which the reply has overwritten once it ran a ring past them.
        let resume = first.len() - 1;
        assert!(
            kv.written_end - ring_rows > resume - cfg.swa_window,
            "the reply (to {}) did not recycle the snapshot's window rows ({ring_rows} rows)",
            kv.written_end
        );
        let then = [&first[..], &[5]].concat();
        assert_ne!(
            kv.cached.get(first.len()),
            Some(&5),
            "`then` must diverge from the reply"
        );
        let mut fresh = Vec::new();
        run(vk, &then, 1, &mut None, None, Some(&mut fresh));

        let mut after = Vec::new();
        let (_, stats) = run(vk, &then, 1, &mut slot, None, Some(&mut after));
        assert_eq!(
            stats.n_cached, 0,
            "resumed from a snapshot whose window rows the ring had recycled"
        );
        assert_eq!(after, fresh);
    });
}

/// A one-layer `llama` (or `llama4`) model, every tensor f32, with `rope_freqs.weight` set to
/// `rope_freqs` when given. The llama4 variant routes four experts but interleaves them every
/// second layer, so its only layer is a dense ROPE layer (`no_rope_layer_step` 4 makes layer 3
/// the first NoPE one) and needs no expert banks.
/// `crate::seam::weight_upload_units` groups a layer's q/k/v projections, and its gate/up
/// projections, into one unit each exactly where the runner uploads them concatenated, and
/// leaves every tensor its own unit where it does not. The synthetic llama's q/k/v are made
/// q8_0 so the q/k/v concatenation applies at all (it needs a native quantized dtype); neither
/// cached GPU model takes either concatenation.
#[test]
fn weight_upload_units_follow_the_runner_concatenations() {
    use infr_core::WeightSource;
    let mut model = llama_gguf("llama", None);
    for t in &mut model.tensors {
        if ["attn_q", "attn_k", "attn_v"]
            .iter()
            .any(|p| t.name == format!("blk.0.{p}.weight"))
        {
            t.fill = Fill::Quant(infr_core::DType::Q8_0);
        }
    }
    let (g, cfg) = open_synthetic("weight-upload-units", &model);
    let ec = EngineConfig::default();
    let bytes = |name: &str| {
        let t = g
            .tensors()
            .iter()
            .find(|t| t.name == name)
            .unwrap_or_else(|| panic!("{name} is in the model"));
        crate::weights::tensor_resident_bytes(t.dtype, t.shape.iter().product(), t.nbytes)
    };
    let mut every: Vec<u64> = g.tensors().iter().map(|t| bytes(&t.name)).collect();
    every.sort_unstable();
    let sorted = |mut v: Vec<u64>| {
        v.sort_unstable();
        v
    };

    // A backend without combined weights: no concatenation, one unit per tensor.
    assert!(!super::fuse_qkv_decision(false, &g, &cfg, &ec));
    assert_eq!(
        sorted(crate::seam::weight_upload_units(
            &g,
            &cfg,
            &ec,
            false,
            infr_core::Exl3Weights::Refused
        )),
        every
    );

    // With them, both concatenations apply to this model.
    assert!(super::fuse_qkv_decision(true, &g, &cfg, &ec));
    assert!(super::fuse_gu_decision(true, &g, &cfg));
    let qkv: u64 = ["attn_q", "attn_k", "attn_v"]
        .iter()
        .map(|p| bytes(&format!("blk.0.{p}.weight")))
        .sum();
    let gu = bytes("blk.0.ffn_gate.weight") + bytes("blk.0.ffn_up.weight");
    let mut expect: Vec<u64> = g
        .tensors()
        .iter()
        .filter(|t| {
            !["attn_q", "attn_k", "attn_v", "ffn_gate", "ffn_up"]
                .iter()
                .any(|p| t.name == format!("blk.0.{p}.weight"))
        })
        .map(|t| bytes(&t.name))
        .chain([qkv, gu])
        .collect();
    expect.sort_unstable();
    assert_eq!(
        sorted(crate::seam::weight_upload_units(
            &g,
            &cfg,
            &ec,
            true,
            infr_core::Exl3Weights::Refused
        )),
        expect
    );

    // `kernels.qkv_fuse` off keeps q/k/v apart and still joins gate/up.
    let mut no_qkv = EngineConfig::default();
    no_qkv.kernels.qkv_fuse = false;
    let mut expect: Vec<u64> = g
        .tensors()
        .iter()
        .filter(|t| {
            !["ffn_gate", "ffn_up"]
                .iter()
                .any(|p| t.name == format!("blk.0.{p}.weight"))
        })
        .map(|t| bytes(&t.name))
        .chain([gu])
        .collect();
    expect.sort_unstable();
    assert_eq!(
        sorted(crate::seam::weight_upload_units(
            &g,
            &cfg,
            &no_qkv,
            true,
            infr_core::Exl3Weights::Refused
        )),
        expect
    );
}

fn llama_gguf(arch: &str, rope_freqs: Option<Vec<f32>>) -> SyntheticModel {
    let hd = Q35_NE / 2;
    let t = |name: &str, shape: Vec<usize>, base: f32| (name.to_string(), shape, base);
    let mut tensors = vec![
        t("token_embd.weight", vec![Q35_NE, Q35_VOCAB], 0.0),
        t("output_norm.weight", vec![Q35_NE], 1.0),
        t("output.weight", vec![Q35_NE, Q35_VOCAB], 0.0),
    ];
    for (name, shape, base) in [
        ("attn_norm", vec![Q35_NE], 1.0),
        ("attn_q", vec![Q35_NE, 2 * hd], 0.0),
        ("attn_k", vec![Q35_NE, 2 * hd], 0.0),
        ("attn_v", vec![Q35_NE, 2 * hd], 0.0),
        ("attn_output", vec![2 * hd, Q35_NE], 0.0),
        ("ffn_norm", vec![Q35_NE], 1.0),
        ("ffn_gate", vec![Q35_NE, Q35_NFF], 0.0),
        ("ffn_up", vec![Q35_NE, Q35_NFF], 0.0),
        ("ffn_down", vec![Q35_NFF, Q35_NE], 0.0),
    ] {
        tensors.push((format!("blk.0.{name}.weight"), shape, base));
    }
    let k = |key: &str, v: usize| (format!("{arch}.{key}"), v);
    let mut u32_keys = vec![
        k("block_count", 1),
        k("context_length", 256),
        k("embedding_length", Q35_NE),
        k("feed_forward_length", Q35_NFF),
        k("attention.head_count", 2),
        k("attention.head_count_kv", 2),
        k("rope.dimension_count", hd),
        ("tokenizer.ggml.eos_token_id".to_string(), Q35_VOCAB - 1),
    ];
    if arch == "llama4" {
        u32_keys.extend([
            k("expert_count", 4),
            k("expert_used_count", 1),
            k("expert_feed_forward_length", Q35_NFF),
            k("interleave_moe_layer_step", 2),
        ]);
    }
    let mut model = synthetic_gguf(arch, &u32_keys, &tensors, &[]);
    if let Some(ff) = rope_freqs {
        model.tensors.push(TensorSpec::new(
            "rope_freqs.weight".to_string(),
            vec![ff.len()],
            Fill::Exact(ff),
        ));
    }
    model
}

/// qwen2's f16 q/k/v biases run as their f32 values: `wload` widens them before the q/k row
/// permute `permute_qk_neox` applies, which moves f32 rows (an f16 bias once made it index past
/// the buffer). Both the decode and the prefill graph's logits are bit-identical to the same
/// file holding the biases in f32, and differ from the file with zero biases, so the biases
/// reach the logits at all.
#[test]
fn f16_qkv_biases_under_the_qwen2_permute_run_as_their_f32_values() {
    let with_biases = |f16: bool, scale: f32| {
        let mut m = llama_gguf("qwen2", None);
        for (i, name) in ["attn_q", "attn_k", "attn_v"].into_iter().enumerate() {
            let v: Vec<f32> = (0..Q35_NE)
                .map(|j| scale * (((j * 5 + i) % 9) as f32 / 8.0 - 0.5))
                .collect();
            let fill = if f16 {
                Fill::ExactF16(v)
            } else {
                Fill::Exact(v)
            };
            m.tensors.push(TensorSpec::new(
                format!("blk.0.{name}.bias"),
                vec![Q35_NE],
                fill,
            ));
        }
        m
    };
    let (cfg, a) = q35_cpu_logits("qwen2-bias-f16", &with_biases(true, 1.0));
    assert!(
        cfg.permute_qk_neox && cfg.qkv_bias,
        "the qwen2 bias path ran"
    );
    let (_, b) = q35_cpu_logits("qwen2-bias-f32", &with_biases(false, 1.0));
    let (_, zero) = q35_cpu_logits("qwen2-bias-zero", &with_biases(true, 0.0));
    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits(&a), bits(&b), "f16 biases run as their f32 values");
    assert_ne!(bits(&a), bits(&zero), "the biases reach the logits");
}

/// The tokens a CPU generation of the one-layer synthetic llama emits for `prompt` under
/// `sampling` — the serve path's request scope, through the real decode loop and its
/// device-sampling gates (the CPU backend runs `Op::Argmax` and `Op::Sample` as a GPU does).
fn llama_tokens(
    g: &Gguf,
    cfg: &Config,
    prompt: &[u32],
    sampling: crate::sampling::RequestSampling,
) -> Vec<u32> {
    let req = crate::sampling::RequestCtx::new(sampling);
    llama_run(g, cfg, prompt, &req, &mut None, true).expect("synthetic generation")
}

/// [`llama_tokens`] under a whole request, on a caller-held slot, stopping at EOS unless
/// `ignore_eos`.
fn llama_run(
    g: &Gguf,
    cfg: &Config,
    prompt: &[u32],
    req: &crate::sampling::RequestCtx,
    state: &mut Option<SeamKv>,
    ignore_eos: bool,
) -> anyhow::Result<Vec<u32>> {
    let cpu = infr_cpu::CpuBackend::new();
    let embd = std::sync::OnceLock::new();
    let mut ec = EngineConfig::default();
    ec.sampling.ignore_eos = ignore_eos;
    let (out, _) = super::generate_dense_backend(
        &cpu,
        &crate::seam::cpu_upload_bind(&cpu),
        g,
        cfg,
        &ec,
        TokenEmbd::new(&embd, g, cfg),
        None,
        prompt,
        LLAMA_GEN,
        |_| {},
        state,
        64,
        None,
        None,
        None,
        None,
        None,
        None,
        Some(req),
    )?;
    Ok(out)
}

/// Tokens [`llama_tokens`] generates.
const LLAMA_GEN: usize = 8;

/// **A decode feed is what the decode feeds, whatever the model samples** (`infr bench`'s
/// llama-bench workload). The slot records what was fed: the prompt, then the feed, and not
/// one sampled token. Each sampled token is the model's greedy answer to the fed sequence
/// before it, so the feed reached the forward and did not only overwrite a record. A feed
/// shorter than the decode is refused.
#[test]
fn a_decode_feed_replaces_the_sampled_tokens() {
    let (g, cfg) = open_synthetic("decode-feed", &llama_gguf("llama", None));
    let prompt = [3u32, 1, 4, 1, 5];
    let greedy = || crate::sampling::RequestSampling {
        temp: Some(0.0),
        ..Default::default()
    };
    let plain = llama_tokens(&g, &cfg, &prompt, greedy());
    // Differs from what the model samples at every step.
    let feed: Vec<u32> = plain.iter().map(|&t| (t + 7) % Q35_VOCAB as u32).collect();
    let req = crate::sampling::RequestCtx::new(greedy()).with_decode_feed(feed.clone());
    let mut slot = None;
    let out = llama_run(&g, &cfg, &prompt, &req, &mut slot, true).expect("fed generation");
    assert_eq!(out.len(), LLAMA_GEN);
    let kv = slot.as_ref().expect("slot initialized");
    assert_eq!(
        kv.cached,
        [&prompt[..], &feed[..LLAMA_GEN - 1]].concat(),
        "the decode fed something other than its feed"
    );
    for i in 0..LLAMA_GEN {
        let seen = [&prompt[..], &feed[..i]].concat();
        assert_eq!(
            out[i],
            llama_tokens(&g, &cfg, &seen, greedy())[0],
            "step {i} did not answer the fed sequence"
        );
    }
    // A decode of LLAMA_GEN tokens feeds LLAMA_GEN - 1 ids: that many run, one fewer is
    // refused.
    let exact =
        crate::sampling::RequestCtx::new(greedy()).with_decode_feed(feed[..LLAMA_GEN - 1].to_vec());
    let again = llama_run(&g, &cfg, &prompt, &exact, &mut None, true).expect("exact feed");
    assert_eq!(again, out);
    let short =
        crate::sampling::RequestCtx::new(greedy()).with_decode_feed(feed[..LLAMA_GEN - 2].to_vec());
    let err = llama_run(&g, &cfg, &prompt, &short, &mut None, true).unwrap_err();
    assert!(err.to_string().contains("decode feed holds 6 ids"), "{err}");
}

/// **A fed decode runs its whole length when the model samples EOS**: its sampled tokens are
/// never fed, so an EOS among them ends nothing, even with `ignore_eos` off. `logit_bias`
/// makes EOS the greedy token at every step; the same request without a feed stops at once.
#[test]
fn a_fed_decode_does_not_stop_at_eos() {
    let (g, cfg) = open_synthetic("decode-feed-eos", &llama_gguf("llama", None));
    let prompt = [3u32, 1, 4, 1, 5];
    let eos = cfg.eos;
    let eos_always = || crate::sampling::RequestSampling {
        temp: Some(0.0),
        logit_bias: vec![(eos, 100.0)],
        ..Default::default()
    };
    let plain = crate::sampling::RequestCtx::new(eos_always());
    let stopped = llama_run(&g, &cfg, &prompt, &plain, &mut None, false).expect("plain");
    assert_eq!(stopped, [eos], "the unfed decode did not stop at EOS");
    let feed: Vec<u32> = (0..LLAMA_GEN as u32).collect();
    let fed = crate::sampling::RequestCtx::new(eos_always()).with_decode_feed(feed);
    let out = llama_run(&g, &cfg, &prompt, &fed, &mut None, false).expect("fed");
    assert_eq!(
        out, [eos; LLAMA_GEN],
        "the fed decode stopped at a sampled EOS"
    );
}

/// A feed the decode loop cannot honour is refused up front: under a grammar, short of the
/// `max_new - 1` ids it feeds, or out of the vocabulary.
#[test]
fn a_decode_feed_it_cannot_honour_is_refused() {
    let feed = [1u32, 2, 3];
    assert!(super::check_decode_feed(&feed, false, 4, 16).is_ok());
    assert!(super::check_decode_feed(&feed, false, 0, 16).is_ok());
    let err = super::check_decode_feed(&feed, true, 4, 16).unwrap_err();
    assert!(err.to_string().contains("grammar"), "{err}");
    let err = super::check_decode_feed(&feed, false, 5, 16).unwrap_err();
    assert!(err.to_string().contains("fewer than the 4"), "{err}");
    assert!(super::check_decode_feed(&feed, false, 4, 3).is_err());
}

/// **`logit_bias` takes the sequence off device sampling.** Greedy decode would otherwise run
/// `Op::Argmax` and never download the row the bias patches, so the bias would be silently
/// ignored: the banned greedy token would still come out, and a forced token would not. The
/// observable is the token stream itself.
#[test]
fn logit_bias_reaches_a_device_sampled_decode() {
    let (g, cfg) = open_synthetic("logit-bias", &llama_gguf("llama", None));
    let prompt = [3u32, 1, 4, 1, 5];
    let greedy = || crate::sampling::RequestSampling {
        temp: Some(0.0),
        ..Default::default()
    };
    let plain = llama_tokens(&g, &cfg, &prompt, greedy());
    assert_eq!(plain.len(), LLAMA_GEN);
    let first = plain[0];
    let banned = llama_tokens(
        &g,
        &cfg,
        &prompt,
        crate::sampling::RequestSampling {
            logit_bias: vec![(first, -100.0)],
            ..greedy()
        },
    );
    assert!(
        !banned.contains(&first),
        "token {first} was banned and still generated: {banned:?}"
    );
    let target = (first + 1) % Q35_VOCAB as u32;
    let forced = llama_tokens(
        &g,
        &cfg,
        &prompt,
        crate::sampling::RequestSampling {
            logit_bias: vec![(target, 100.0)],
            ..greedy()
        },
    );
    assert_eq!(
        forced, [target; LLAMA_GEN],
        "+100 did not force token {target}"
    );
}

/// **`min_p` takes the sequence off device sampling**, which has no min-p cut. At temperature
/// 1.5 with top-k 8 (inside `Op::Sample`'s bound) the seeded run draws something other than
/// greedy; `min_p` 1 leaves only the top token, so the same request with it must reproduce
/// greedy exactly — it cannot if the device sampler drew the tokens.
#[test]
fn min_p_reaches_a_device_sampled_decode() {
    let (g, cfg) = open_synthetic("min-p", &llama_gguf("llama", None));
    let prompt = [3u32, 1, 4, 1, 5];
    let greedy = llama_tokens(
        &g,
        &cfg,
        &prompt,
        crate::sampling::RequestSampling {
            temp: Some(0.0),
            ..Default::default()
        },
    );
    let sampled = |min_p| {
        llama_tokens(
            &g,
            &cfg,
            &prompt,
            crate::sampling::RequestSampling {
                temp: Some(1.5),
                top_k: Some(8),
                top_p: Some(1.0),
                seed: Some(11),
                min_p,
                ..Default::default()
            },
        )
    };
    assert_ne!(
        sampled(None),
        greedy,
        "this seed samples greedy anyway, so the test checks nothing"
    );
    assert_eq!(
        sampled(Some(1.0)),
        greedy,
        "min_p 1 did not reach the sampler"
    );
}

/// q/k/v projection biases are added on any arch whose reference builds through `build_qkv`,
/// not only on qwen2 (`config::qkv_projection_biases`). On the llama-shaped `ernie4_5` fixture:
/// zero biases must leave the logits exactly where the bias-free file puts them (the path is
/// on and adds nothing), and nonzero ones must move them (the path is on and adds them).
#[test]
fn qkv_biases_are_added_on_a_non_qwen2_arch() {
    let prompt: Vec<u32> = (0..6u32).map(|i| (i * 5 + 3) % Q35_VOCAB as u32).collect();
    let cpu = infr_cpu::CpuBackend::new();
    let width = Q35_NE; // two heads of `Q35_NE / 2`, as `llama_gguf` builds q, k and v
    let with_biases = |value: &dyn Fn(usize) -> f32| {
        let mut m = llama_gguf("ernie4_5", None);
        for proj in ["attn_q", "attn_k", "attn_v"] {
            m.tensors.push(TensorSpec::new(
                format!("blk.0.{proj}.bias"),
                vec![width],
                Fill::Exact((0..width).map(value).collect()),
            ));
        }
        m
    };
    let logits = |tag: &str, m: &SyntheticModel| {
        let (g, cfg) = open_synthetic(tag, m);
        let l = fresh_logits(
            &cpu,
            &crate::seam::cpu_upload_bind(&cpu),
            &g,
            &cfg,
            &EngineConfig::default(),
            &prompt,
        );
        (cfg.qkv_bias, l)
    };
    let max_diff = |a: &[f32], b: &[f32]| {
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0f32, infr_testkit::nan_max)
    };
    let (on, plain) = logits("qkvb-none", &llama_gguf("ernie4_5", None));
    assert!(!on, "a file without biases must not turn the bias path on");
    let (on, zero) = logits("qkvb-zero", &with_biases(&|_| 0.0));
    assert!(
        on,
        "a file carrying all three biases must turn the bias path on"
    );
    assert_eq!(max_diff(&zero, &plain), 0.0, "zero biases moved the logits");
    let (_, biased) = logits("qkvb-set", &with_biases(&|i| ((i % 7) as f32 - 3.0) * 0.25));
    let moved = max_diff(&biased, &plain);
    assert!(
        moved > 1e-3,
        "nonzero biases left the logits in place ({moved})"
    );
}

/// The last prompt token's logits for `prompt` on `be`, from a fresh slot.
fn fresh_logits(
    be: &dyn infr_core::backend::Backend,
    bind: &super::BindWeight<'_>,
    g: &Gguf,
    cfg: &Config,
    ec: &EngineConfig,
    prompt: &[u32],
) -> Vec<f32> {
    let embd = std::sync::OnceLock::new();
    let mut logits = Vec::new();
    super::generate_dense_backend(
        be,
        bind,
        g,
        cfg,
        ec,
        TokenEmbd::new(&embd, g, cfg),
        None,
        prompt,
        1,
        |_| {},
        &mut None,
        64,
        None,
        None,
        None,
        Some(&mut logits),
        None,
        None,
        None,
    )
    .expect("synthetic generation");
    logits
}

/// Llama 3.1's `rope_scaling.factor` — the divisor its converter gives the low-frequency pairs.
const LLAMA31_ROPE_FACTOR: f32 = 8.0;

/// One factor per rope pair of `llama_gguf`'s head: the high-frequency half unscaled, the
/// low-frequency half at [`LLAMA31_ROPE_FACTOR`] — llama3's profile in miniature.
fn llama3_style_rope_freqs() -> Vec<f32> {
    let pairs = Q35_NE / 4;
    (0..pairs)
        .map(|p| {
            if p < pairs / 2 {
                1.0
            } else {
                LLAMA31_ROPE_FACTOR
            }
        })
        .collect()
}

/// llama and llama4 divide their rope angles by `rope_freqs.weight` (llama.cpp's
/// `get_rope_factors` → `ggml_rope_ext`): a file carrying non-trivial factors must not score
/// like one without them, and all-ones factors must be the identity, bit for bit.
#[test]
fn llama_family_applies_rope_freqs() {
    let prompt: Vec<u32> = (0..12u32).map(|i| (i * 5 + 3) % Q35_VOCAB as u32).collect();
    let be = infr_cpu::CpuBackend::new();
    let ec = EngineConfig::default();
    for arch in ["llama", "llama4"] {
        let run = |tag: &str, ff: Option<Vec<f32>>| {
            let (g, cfg) = open_synthetic(&format!("{arch}-{tag}"), &llama_gguf(arch, ff));
            assert!(cfg.rope_freq_factors, "{arch} must apply rope_freqs");
            assert!(!cfg.is_nope_layer(0), "{arch}'s only layer must rope");
            fresh_logits(
                &be,
                &crate::seam::cpu_upload_bind(&be),
                &g,
                &cfg,
                &ec,
                &prompt,
            )
        };
        let none = run("none", None);
        let ones = run("ones", Some(vec![1.0; Q35_NE / 4]));
        let scaled = run("scaled", Some(llama3_style_rope_freqs()));
        assert_eq!(none.len(), Q35_VOCAB);
        assert_eq!(ones, none, "{arch}: all-ones rope_freqs moved the logits");
        let moved = scaled
            .iter()
            .zip(&none)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, infr_testkit::nan_max);
        assert!(
            moved > 1e-3,
            "{arch}: rope_freqs.weight was ignored (logits moved by {moved})"
        );
    }
}

/// The one-layer synthetic qwen3 (`llama_gguf`'s shapes plus the per-head q/k norms), with
/// its q-norm weights multiplied by `q_norm_gain` and, when `yarn` is `Some((orig_ctx,
/// attn_factor))`, declaring YaRN: factor 4 over `orig_ctx`.
fn qwen3_gguf(yarn: Option<(u32, f32)>, q_norm_gain: f32) -> SyntheticModel {
    let mut model = llama_gguf("qwen3", None);
    for (name, gain) in [("attn_q_norm", q_norm_gain), ("attn_k_norm", 1.0)] {
        let v = q35_values(Q35_NE / 2, name.len() as u64, 1.0);
        model.tensors.push(TensorSpec::new(
            format!("blk.0.{name}.weight"),
            vec![Q35_NE / 2],
            Fill::Exact(v.into_iter().map(|x| x * gain).collect()),
        ));
    }
    if let Some((orig_ctx, attn_factor)) = yarn {
        model.meta.extend([
            (
                "qwen3.rope.scaling.type".to_string(),
                Meta::Str("yarn".into()),
            ),
            ("qwen3.rope.scaling.factor".to_string(), Meta::F32(4.0)),
            (
                "qwen3.rope.scaling.original_context_length".to_string(),
                Meta::U32(orig_ctx),
            ),
            (
                "qwen3.rope.scaling.attn_factor".to_string(),
                Meta::F32(attn_factor),
            ),
        ]);
    }
    model
}

/// A qwen3 file declaring YaRN runs both halves of llama.cpp's `rope_yarn`:
///
/// - **The ramp**: with an original context short enough that most pairs sit past it, the
///   logits move from those of the same file whose ramp is inactive (below).
/// - **The magnitude**: with an original context so long that every pair sits below the ramp
///   (every divisor exactly 1), only `mscale = 1 + 0.1·ln 4` is left, on both q and k; rope
///   being linear that is `mscale²` on the score, which scaling the q-norm weights by
///   `mscale²` on the unscaled model reproduces, so the two agree to f32 rounding, and
///   neither agrees with the unscaled model.
#[test]
fn qwen3_yarn_applies_the_ramp_and_the_magnitude() {
    let prompt: Vec<u32> = (0..12u32).map(|i| (i * 5 + 3) % Q35_VOCAB as u32).collect();
    let be = infr_cpu::CpuBackend::new();
    let ec = EngineConfig::default();
    let run = |tag: &str, model: &SyntheticModel| {
        let (g, cfg) = open_synthetic(&format!("qwen3-yarn-{tag}"), model);
        let logits = fresh_logits(
            &be,
            &crate::seam::cpu_upload_bind(&be),
            &g,
            &cfg,
            &ec,
            &prompt,
        );
        (cfg, logits)
    };
    let moved = |a: &[f32], b: &[f32]| {
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0f32, infr_testkit::nan_max)
    };
    let (plain_cfg, plain) = run("plain", &qwen3_gguf(None, 1.0));
    assert!(plain_cfg.yarn_rope_divisors().is_none() && plain_cfg.yarn_score_gain() == 1.0);

    let (ramp_cfg, ramp) = run("ramp", &qwen3_gguf(Some((32, 1.0)), 1.0));
    let divisors = ramp_cfg
        .yarn_rope_divisors()
        .expect("a YaRN file has divisors");
    assert_eq!(divisors.len(), Q35_NE / 4);
    assert!(divisors.contains(&4.0), "{divisors:?}");

    let mscale_sq = (1.0 + 0.1 * 4f64.ln()).powi(2);
    let (mag_cfg, mag) = run("mscale", &qwen3_gguf(Some((1_000_000_000, 1.0)), 1.0));
    assert!(
        mag_cfg
            .yarn_rope_divisors()
            .expect("divisors")
            .iter()
            .all(|&d| d == 1.0),
        "the ramp should be inactive on every pair"
    );
    assert!((mag_cfg.yarn_score_gain() as f64 - mscale_sq).abs() <= 1e-6);
    let (_, folded) = run("folded", &qwen3_gguf(None, mscale_sq as f32));
    let span = plain.iter().fold(0f32, |m, x| m.max(x.abs()));
    assert!(
        moved(&mag, &folded) <= 1e-4 * span,
        "the magnitude is not mscale² on the score: {} apart over logits up to {span}",
        moved(&mag, &folded)
    );
    assert!(
        moved(&mag, &plain) > 1e-3,
        "the YaRN magnitude left the logits where they were"
    );
    // Both runs carry the same magnitude, so what separates them is the ramp alone.
    assert!(
        moved(&ramp, &mag) > 1e-3,
        "the YaRN ramp left the logits where they were"
    );
}

/// [`open_synthetic`] with the run-time rope scaling `rope` asks for.
fn open_synthetic_rope(
    tag: &str,
    model: &SyntheticModel,
    rope: &infr_core::config::RopeCfg,
) -> (Gguf, Config) {
    let tmp = TempGguf::write(tag, model);
    let g = Gguf::open(tmp.path()).expect("open synthetic GGUF");
    let cfg = Config::from_gguf_with_rope(&g, rope).expect("synthetic config");
    (g, cfg)
}

/// The last prompt token's logits on the CPU for a synthetic file under `rope`.
fn cpu_logits_under(
    tag: &str,
    model: &SyntheticModel,
    rope: &infr_core::config::RopeCfg,
    edit: impl FnOnce(&mut Config),
) -> Vec<f32> {
    let prompt: Vec<u32> = (0..12u32).map(|i| (i * 5 + 3) % Q35_VOCAB as u32).collect();
    let be = infr_cpu::CpuBackend::new();
    let (g, mut cfg) = open_synthetic_rope(tag, model, rope);
    edit(&mut cfg);
    let logits = fresh_logits(
        &be,
        &crate::seam::cpu_upload_bind(&be),
        &g,
        &cfg,
        &EngineConfig::default(),
        &prompt,
    );
    logits
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn run_time_yarn(factor: f32, orig_ctx: Option<usize>) -> infr_core::config::RopeCfg {
    infr_core::config::RopeCfg {
        scaling: infr_core::config::RopeScaling::Yarn,
        scale: Some(factor),
        yarn_orig_ctx: orig_ctx,
    }
}

/// Run-time YaRN over a qwen3 file with no scaling runs exactly what the same file declaring
/// that YaRN runs: the same divisors and score gain through the one shared path, so the
/// logits agree bit for bit on the CPU, for an explicit original context and for the default
/// (the trained one). Both differ from the file's own rope.
#[test]
fn run_time_yarn_is_bit_identical_to_the_file_declaring_it() {
    let none = infr_core::config::RopeCfg::default();
    let plain = cpu_logits_under("rt-yarn-plain", &qwen3_gguf(None, 1.0), &none, |_| {});
    // The default case needs the fixture's trained context to be the original context the
    // declaring file names below (`llama_gguf`'s `context_length`).
    let (_, trained) = open_synthetic("rt-yarn-ctx", &qwen3_gguf(None, 1.0));
    assert_eq!(trained.n_ctx_train, 256);
    for (orig_ctx, requested) in [(32u32, Some(32usize)), (256, None)] {
        let declared = cpu_logits_under(
            &format!("rt-yarn-declared-{orig_ctx}"),
            &qwen3_gguf(Some((orig_ctx, 1.0)), 1.0),
            &none,
            |_| {},
        );
        let opted_in = cpu_logits_under(
            &format!("rt-yarn-opt-in-{orig_ctx}"),
            &qwen3_gguf(None, 1.0),
            &run_time_yarn(4.0, requested),
            |_| {},
        );
        assert_eq!(
            bits(&opted_in),
            bits(&declared),
            "original context {orig_ctx}"
        );
        let moved = opted_in
            .iter()
            .zip(&plain)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, infr_testkit::nan_max);
        assert!(
            moved > 1e-3,
            "YaRN left the logits where they were ({moved})"
        );
    }
}

/// smollm3's NoPE layers rope nothing, so run-time YaRN reaches only its rope layers: on a
/// model whose only layer ropes the logits move, and on one whose only layer is NoPE they
/// stay exactly where they were (the divisors are never bound and the score gain is 1 there).
#[test]
fn run_time_yarn_on_smollm3_moves_rope_layers_and_leaves_nope_layers_alone() {
    let none = infr_core::config::RopeCfg::default();
    let yarn = run_time_yarn(4.0, Some(32));
    let model = llama_gguf("smollm3", None);
    let nope = |c: &mut Config| c.no_rope_step = 1;

    let plain = cpu_logits_under("rt-smollm3-rope-plain", &model, &none, |_| {});
    let scaled = cpu_logits_under("rt-smollm3-rope-yarn", &model, &yarn, |_| {});
    let moved = |a: &[f32], b: &[f32]| {
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0f32, infr_testkit::nan_max)
    };
    assert!(moved(&scaled, &plain) > 1e-3, "a rope layer ignored YaRN");

    let plain = cpu_logits_under("rt-smollm3-nope-plain", &model, &none, nope);
    let scaled = cpu_logits_under("rt-smollm3-nope-yarn", &model, &yarn, nope);
    assert_eq!(
        bits(&scaled),
        bits(&plain),
        "YaRN reached a layer that does not rope"
    );
}

/// How far the Vulkan logits may sit from the CPU's, as a fraction of the CPU logits' largest
/// magnitude, for the synthetic llama below.
const REPLAY_PARITY_TOL: f32 = 1e-2;

/// Tokens the synthetic Vulkan run decodes: several, so one recording for the whole decode
/// (replay) and one per decoded token (a plan compiled per token) cannot coincide.
const MIRROR_TEST_DECODE: usize = 6;

/// A Vulkan generation of [`MIRROR_TEST_DECODE`] tokens for `prompt` (EOS ignored), through a
/// fresh backend opened on the environment's device with record-once replay allowed and the
/// runner's replay mirror bypassed (`REPLAY_MIRROR_BYPASS`). Returns the last prompt token's
/// logits, how many record-once recordings the backend made, and how many tokens it decoded.
fn vulkan_logits_past_the_mirror(
    g: &Gguf,
    cfg: &Config,
    prompt: &[u32],
) -> Option<(Vec<f32>, u64, usize)> {
    let mut ec = infr_testkit::env_config();
    ec.kernels.vulkan.no_replay = false;
    ec.sampling.ignore_eos = true;
    let vk = infr_testkit::gpu_or_skip_noted(infr_vulkan::VulkanBackend::new_with(
        std::sync::Arc::new(ec.clone()),
    ))?;
    eprintln!(
        "vulkan device: {}",
        infr_core::backend::Backend::capabilities(&vk).name
    );
    let _scope = crate::seam::enter_backend_scope(&vk);
    let bind =
        crate::seam::vulkan_moe_binder(&vk, g, cfg, &ec, true, 64).expect("vulkan weight binder");
    // Cleared on the way out, panic included, so no later test on this thread inherits it.
    struct Bypass;
    impl Drop for Bypass {
        fn drop(&mut self) {
            REPLAY_MIRROR_BYPASS.with(|b| b.set(false));
        }
    }
    REPLAY_MIRROR_BYPASS.with(|b| b.set(true));
    let bypass = Bypass;
    let embd = std::sync::OnceLock::new();
    let mut logits = Vec::new();
    let (_, stats) = super::generate_dense_backend(
        &vk,
        &*bind,
        g,
        cfg,
        &ec,
        TokenEmbd::new(&embd, g, cfg),
        None,
        prompt,
        MIRROR_TEST_DECODE,
        |_| {},
        &mut None,
        64,
        None,
        None,
        None,
        Some(&mut logits),
        None,
        None,
        None,
    )
    .expect("synthetic generation on Vulkan");
    drop(bypass);
    Some((logits, vk.decode_recordings(), stats.n_gen))
}

/// B157: the runner builds its decode plan once, at position 0, only for a backend that will
/// replay it — and it is the BACKEND that says so, after compiling the plan, not the runner's
/// mirror of the backend's rules. A NoPE layer writes its K through a cast the Vulkan replay
/// has no kernel for; SmolLM3 shipped with a mirror that did not know that, and its decode ran
/// the position-0 plan statically: each token wrote its KV to row 0 and attended one row. Here
/// the mirror is bypassed outright, so only the backend's answer stands between the decode
/// loop and that plan: the NoPE model must record no replay and still match the CPU. The same
/// fixture with rope on its layer is the control: its whole decode must run from ONE
/// recording (a per-token plan would record once per token), and match the CPU too.
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn a_plan_the_backend_will_not_replay_takes_the_per_token_path_vulkan() {
    let prompt: Vec<u32> = (0..12u32).map(|i| (i * 5 + 3) % Q35_VOCAB as u32).collect();
    let cpu = infr_cpu::CpuBackend::new();
    for nope in [false, true] {
        let (g, mut cfg) = open_synthetic(
            &format!("smollm3-nope-{nope}"),
            &llama_gguf("smollm3", None),
        );
        if nope {
            // Every layer NoPE, so the one-layer fixture makes the K write SmolLM3's every
            // fourth layer makes.
            cfg.no_rope_step = 1;
        }
        assert_eq!(cfg.is_nope_layer(0), nope);
        let want = fresh_logits(
            &cpu,
            &crate::seam::cpu_upload_bind(&cpu),
            &g,
            &cfg,
            &EngineConfig::default(),
            &prompt,
        );
        let Some((got, recordings, n_gen)) = vulkan_logits_past_the_mirror(&g, &cfg, &prompt)
        else {
            return;
        };
        assert_eq!(
            n_gen, MIRROR_TEST_DECODE,
            "nope={nope}: decoded {n_gen} tokens"
        );
        let scale = want.iter().fold(0f32, |m, v| m.max(v.abs()));
        let diff = got
            .iter()
            .zip(&want)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, infr_testkit::nan_max);
        eprintln!("nope={nope}: recordings={recordings} max|vk-cpu|={diff} scale={scale}");
        // One recording serves the whole decode when it is replayed; a plan compiled per
        // token would record once per token, and the NoPE graph cannot be recorded at all.
        assert_eq!(
            recordings,
            u64::from(!nope),
            "nope={nope}: {recordings} record-once recording(s) for {n_gen} decoded tokens"
        );
        assert_eq!(got.len(), want.len());
        assert!(
            diff <= REPLAY_PARITY_TOL * scale,
            "nope={nope}: Vulkan logits differ from the CPU's by {diff} (scale {scale})"
        );
    }
}

/// The CPU backend, noting the usage each buffer it hands out was allocated with and whether
/// the host has written it, and every download.
struct HostReadAudit {
    cpu: infr_cpu::CpuBackend,
    /// By buffer address: (usage, written by the host).
    bufs:
        std::sync::Mutex<std::collections::HashMap<usize, (infr_core::backend::BufferUsage, bool)>>,
    /// The usage of every downloaded buffer, and whether the host had written it.
    reads: std::sync::Mutex<Vec<(infr_core::backend::BufferUsage, bool)>>,
}

fn buf_key(b: &dyn infr_core::backend::Buffer) -> usize {
    b as *const dyn infr_core::backend::Buffer as *const () as usize
}

impl HostReadAudit {
    fn new() -> Self {
        Self {
            cpu: infr_cpu::CpuBackend::new(),
            bufs: Default::default(),
            reads: Default::default(),
        }
    }

    fn note(
        &self,
        usage: infr_core::backend::BufferUsage,
        b: infr_core::error::Result<Box<dyn infr_core::backend::Buffer>>,
    ) -> infr_core::error::Result<Box<dyn infr_core::backend::Buffer>> {
        let b = b?;
        self.bufs
            .lock()
            .unwrap()
            .insert(buf_key(b.as_ref()), (usage, false));
        Ok(b)
    }
}

impl infr_core::backend::Backend for HostReadAudit {
    fn name(&self) -> &str {
        self.cpu.name()
    }
    fn capabilities(&self) -> infr_core::backend::Capabilities {
        self.cpu.capabilities()
    }
    fn alloc(
        &self,
        bytes: usize,
        usage: infr_core::backend::BufferUsage,
    ) -> infr_core::error::Result<Box<dyn infr_core::backend::Buffer>> {
        self.note(usage, self.cpu.alloc(bytes, usage))
    }
    fn alloc_uninit(
        &self,
        bytes: usize,
        usage: infr_core::backend::BufferUsage,
    ) -> infr_core::error::Result<Box<dyn infr_core::backend::Buffer>> {
        self.note(usage, self.cpu.alloc_uninit(bytes, usage))
    }
    fn upload(
        &self,
        dst: &dyn infr_core::backend::Buffer,
        src: &[u8],
    ) -> infr_core::error::Result<()> {
        if let Some(e) = self.bufs.lock().unwrap().get_mut(&buf_key(dst)) {
            e.1 = true;
        }
        self.cpu.upload(dst, src)
    }
    fn download(
        &self,
        src: &dyn infr_core::backend::Buffer,
        dst: &mut [u8],
    ) -> infr_core::error::Result<()> {
        if let Some(&e) = self.bufs.lock().unwrap().get(&buf_key(src)) {
            self.reads.lock().unwrap().push(e);
        }
        self.cpu.download(src, dst)
    }
    fn copy_buffer(
        &self,
        src: &dyn infr_core::backend::Buffer,
        dst: &dyn infr_core::backend::Buffer,
        bytes: usize,
    ) -> infr_core::error::Result<()> {
        self.cpu.copy_buffer(src, dst, bytes)
    }
    fn compile(
        &self,
        graph: &infr_core::graph::Graph,
    ) -> infr_core::error::Result<Box<dyn infr_core::backend::Plan>> {
        self.cpu.compile(graph)
    }
    fn execute(
        &self,
        plan: &dyn infr_core::backend::Plan,
        bindings: &infr_core::backend::Bindings,
    ) -> infr_core::error::Result<()> {
        self.cpu.execute(plan, bindings)
    }
    fn sync(&self) -> infr_core::error::Result<()> {
        self.cpu.sync()
    }
}

/// A buffer the GPU writes and only the host reads is allocated `Readback`, not `Staging`:
/// on a discrete card `Staging` is device-local host-visible memory the host reads uncached
/// across PCIe, and on an integrated GPU it takes the small device-local host-visible heap.
/// A `Staging` buffer the host reads is one it also writes (a decode feed). Covers the
/// verify forward's logits and hidden state, the decode's hidden-state tap and the batched
/// prefill's logits.
#[test]
fn buffers_only_the_host_reads_are_readback() {
    use infr_core::backend::BufferUsage;
    let (g, cfg) = open_synthetic("llama-host-read", &llama_gguf("llama", None));
    let prompt: Vec<u32> = (0..12u32).map(|i| (i * 5 + 3) % Q35_VOCAB as u32).collect();
    let ec = EngineConfig::default();
    let check = |what: &str, be: HostReadAudit| {
        let reads = be.reads.into_inner().unwrap();
        assert!(
            reads.iter().any(|&(u, _)| u == BufferUsage::Readback),
            "{what}: read nothing back"
        );
        let staged: Vec<_> = reads
            .iter()
            .filter(|&&(u, written)| u == BufferUsage::Staging && !written)
            .collect();
        assert!(
            staged.is_empty(),
            "{what}: {} host read(s) of a Staging buffer the host never wrote",
            staged.len()
        );
    };

    // The verify forward, with its hidden-state output.
    let be = HostReadAudit::new();
    let embd = std::sync::OnceLock::new();
    let (mut logits, mut h) = (Vec::new(), Vec::new());
    super::generate_dense_backend(
        &be,
        &crate::seam::cpu_upload_bind(&be.cpu),
        &g,
        &cfg,
        &ec,
        TokenEmbd::new(&embd, &g, &cfg),
        None,
        &prompt,
        0,
        |_| {},
        &mut None,
        prompt.len() + 2,
        None,
        Some(&mut logits),
        None,
        None,
        Some(&mut h),
        None,
        None,
    )
    .expect("verify forward");
    assert!(!logits.is_empty() && !h.is_empty());
    check("verify", be);

    // A decode step with the hidden-state tap.
    let be = HostReadAudit::new();
    let embd = std::sync::OnceLock::new();
    let (mut logits, mut h) = (Vec::new(), Vec::new());
    super::generate_dense_backend(
        &be,
        &crate::seam::cpu_upload_bind(&be.cpu),
        &g,
        &cfg,
        &ec,
        TokenEmbd::new(&embd, &g, &cfg),
        None,
        &prompt,
        1,
        |_| {},
        &mut None,
        prompt.len() + 2,
        None,
        None,
        None,
        Some(&mut logits),
        Some(&mut h),
        None,
        None,
    )
    .expect("decode with the h tap");
    assert!(!h.is_empty());
    check("decode h tap", be);

    // The batched prefill's logits.
    let be = HostReadAudit::new();
    let embd = std::sync::OnceLock::new();
    let mut tap = super::PrefillTap::default();
    super::generate_dense_backend_bound(
        None,
        &be,
        &crate::seam::cpu_upload_bind(&be.cpu),
        &g,
        &cfg,
        &ec,
        TokenEmbd::new(&embd, &g, &cfg),
        None,
        &prompt,
        0,
        |_| {},
        &mut None,
        prompt.len() + 2,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        Some(&mut tap),
        None,
    )
    .expect("prefill with logits");
    assert!(!tap.positions.is_empty());
    assert_eq!(tap.logits.len(), tap.positions.len() * cfg.vocab);
    check("prefill logits", be);
}

/// The CPU backend reporting another device class, counting its executes.
struct ClassedCpu {
    cpu: infr_cpu::CpuBackend,
    integrated: bool,
    executes: std::sync::atomic::AtomicUsize,
}

impl infr_core::backend::Backend for ClassedCpu {
    fn name(&self) -> &str {
        self.cpu.name()
    }
    fn capabilities(&self) -> infr_core::backend::Capabilities {
        infr_core::backend::Capabilities {
            integrated: self.integrated,
            compute_units: 2,
            ..self.cpu.capabilities()
        }
    }
    fn alloc(
        &self,
        bytes: usize,
        usage: infr_core::backend::BufferUsage,
    ) -> infr_core::error::Result<Box<dyn infr_core::backend::Buffer>> {
        self.cpu.alloc(bytes, usage)
    }
    fn alloc_uninit(
        &self,
        bytes: usize,
        usage: infr_core::backend::BufferUsage,
    ) -> infr_core::error::Result<Box<dyn infr_core::backend::Buffer>> {
        self.cpu.alloc_uninit(bytes, usage)
    }
    fn upload(
        &self,
        dst: &dyn infr_core::backend::Buffer,
        src: &[u8],
    ) -> infr_core::error::Result<()> {
        self.cpu.upload(dst, src)
    }
    fn download(
        &self,
        src: &dyn infr_core::backend::Buffer,
        dst: &mut [u8],
    ) -> infr_core::error::Result<()> {
        self.cpu.download(src, dst)
    }
    fn copy_buffer(
        &self,
        src: &dyn infr_core::backend::Buffer,
        dst: &dyn infr_core::backend::Buffer,
        bytes: usize,
    ) -> infr_core::error::Result<()> {
        self.cpu.copy_buffer(src, dst, bytes)
    }
    fn compile(
        &self,
        graph: &infr_core::graph::Graph,
    ) -> infr_core::error::Result<Box<dyn infr_core::backend::Plan>> {
        self.cpu.compile(graph)
    }
    fn execute(
        &self,
        plan: &dyn infr_core::backend::Plan,
        bindings: &infr_core::backend::Bindings,
    ) -> infr_core::error::Result<()> {
        self.executes
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        self.cpu.execute(plan, bindings)
    }
    fn sync(&self) -> infr_core::error::Result<()> {
        self.cpu.sync()
    }
}

/// The multi-device one-shot sizes its prefill chunk from the backend it runs on, not from the
/// class of whichever device the process opened first: a backend reporting an integrated
/// device prefills a prompt longer than the integrated chunk in more steps than one reporting
/// a discrete device, on the same model and prompt.
#[test]
fn multi_device_oneshot_chunks_by_the_backends_class() {
    let (g, cfg) = open_synthetic("llama-chunk-class", &llama_gguf("llama", None));
    let rows = infr_core::integrated_ubatch_rows(2);
    let prompt: Vec<u32> = (0..rows as u32 + 8)
        .map(|i| (i * 5 + 3) % Q35_VOCAB as u32)
        .collect();
    let executes = |integrated: bool| {
        let be = ClassedCpu {
            cpu: infr_cpu::CpuBackend::new(),
            integrated,
            executes: 0.into(),
        };
        let embd = std::sync::OnceLock::new();
        crate::seam::run_dense_oneshot(
            &be,
            &crate::seam::cpu_upload_bind(&be.cpu),
            &g,
            &cfg,
            &EngineConfig::default(),
            TokenEmbd::new(&embd, &g, &cfg),
            None,
            &prompt,
            1,
            |_| {},
        )
        .expect("synthetic one-shot");
        be.executes.into_inner()
    };
    let (discrete, igpu) = (executes(false), executes(true));
    assert_eq!(
        igpu,
        discrete + 1,
        "a {}-token prompt takes one more prefill step at the integrated chunk ({rows} rows)",
        prompt.len()
    );
}

/// A one-shot of `prompt` on a [`ClassedCpu`] of the given class through the single-device
/// runner, in the scope `enter_backend_scope` gives it when `scoped`; returns how many
/// executes it took.
fn classed_oneshot_executes(
    g: &Gguf,
    cfg: &Config,
    prompt: &[u32],
    integrated: bool,
    scoped: bool,
) -> usize {
    let be = ClassedCpu {
        cpu: infr_cpu::CpuBackend::new(),
        integrated,
        executes: 0.into(),
    };
    let _scope = scoped.then(|| crate::seam::enter_backend_scope(&be));
    let embd = std::sync::OnceLock::new();
    super::generate_dense_backend(
        &be,
        &crate::seam::cpu_upload_bind(&be.cpu),
        g,
        cfg,
        &EngineConfig::default(),
        TokenEmbd::new(&embd, g, cfg),
        None,
        prompt,
        1,
        |_| {},
        &mut None,
        prompt.len() + 2,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
    )
    .expect("synthetic one-shot");
    be.executes.into_inner()
}

/// Two backends of different classes in one process each prefill at their own default chunk,
/// in either order: each one-shot runs in a scope made for its own backend
/// (`enter_backend_scope`), where the chunk used to come from whichever Vulkan device the
/// process opened first.
#[test]
fn single_device_oneshot_chunks_by_the_backends_class() {
    let (g, cfg) = open_synthetic("llama-chunk-class-1dev", &llama_gguf("llama", None));
    let rows = infr_core::integrated_ubatch_rows(2);
    let prompt: Vec<u32> = (0..rows as u32 + 8)
        .map(|i| (i * 5 + 3) % Q35_VOCAB as u32)
        .collect();
    let run = |integrated| classed_oneshot_executes(&g, &cfg, &prompt, integrated, true);
    let igpu_first = run(true);
    let discrete = run(false);
    let igpu_again = run(true);
    assert_eq!(
        (igpu_first, igpu_again),
        (discrete + 1, discrete + 1),
        "a {}-token prompt takes one more prefill step at the integrated chunk ({rows} rows), \
         whichever class ran first",
        prompt.len()
    );
}

/// The runner's check holds an integrated backend to pins made for its class: run on the
/// process fallback (no scope, the CPU's class) it fails in a debug build instead of
/// prefilling at the discrete chunk, which on a real integrated GPU can trip the watchdog.
#[test]
#[cfg(debug_assertions)]
#[should_panic(expected = "made for another backend class")]
fn an_integrated_backend_outside_its_scope_is_caught() {
    let (g, cfg) = open_synthetic("llama-chunk-unscoped", &llama_gguf("llama", None));
    let prompt: Vec<u32> = (0..12u32).map(|i| (i * 5 + 3) % Q35_VOCAB as u32).collect();
    classed_oneshot_executes(&g, &cfg, &prompt, true, false);
}

/// A context larger than `Config::faithful_ctx_limit` — even one the caller pinned — gets a KV
/// cache of only the faithful length, so no position past it can be computed.
#[test]
fn llama4_context_is_capped_at_the_faithful_limit() {
    let (g, cfg) = open_synthetic("llama4-ctx-cap", &llama_gguf("llama4", None));
    let limit = cfg.faithful_ctx_limit().expect("chunked llama4 is capped");
    let be = infr_cpu::CpuBackend::new();
    let embd = std::sync::OnceLock::new();
    let mut slot = None;
    super::generate_dense_backend(
        &be,
        &crate::seam::cpu_upload_bind(&be),
        &g,
        &cfg,
        &EngineConfig::default(),
        TokenEmbd::new(&embd, &g, &cfg),
        None,
        &[1, 2, 3],
        1,
        |_| {},
        &mut slot,
        limit + 1000,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
    )
    .expect("llama4 synthetic generation");
    assert_eq!(slot.expect("slot initialized").max_ctx, limit);
}

/// A synthetic llama4 whose file claims a context far past the faithful cap, with a byte-level
/// vocabulary so `SeamModel::load_with` can build its tokenizer.
fn llama4_session_model() -> (TempGguf, crate::SeamModel) {
    let mut m = llama_gguf("llama4", None);
    for (k, v) in &mut m.meta {
        if k == "llama4.context_length" {
            *v = Meta::U32(1 << 20);
        }
    }
    m.meta.extend([
        ("tokenizer.ggml.model".to_string(), Meta::Str("gpt2".into())),
        (
            "tokenizer.ggml.tokens".to_string(),
            Meta::StrArr((0..Q35_VOCAB).map(|i| format!("t{i}")).collect()),
        ),
        (
            "tokenizer.ggml.merges".to_string(),
            Meta::StrArr(Vec::new()),
        ),
    ]);
    let tmp = TempGguf::write("llama4-session-ctx", &m);
    let model = crate::SeamModel::load_with(
        tmp.path(),
        None,
        std::sync::Arc::new(EngineConfig::default()),
    )
    .expect("synthetic llama4 load");
    (tmp, model)
}

/// Every way a session's context is asked for resolves through `SeamModel::session_ctx`, so
/// an explicit, a default (the file's trained context) and a huge fraction-of-VRAM request all
/// land on the cap; `n_ctx_train` itself stays the file's value.
#[test]
fn llama4_session_ctx_resolves_to_the_cap() {
    let (_tmp, model) = llama4_session_model();
    let limit = model
        .config()
        .faithful_ctx_limit()
        .expect("chunked llama4 is capped");
    assert_eq!(model.config().n_ctx_train, 1 << 20);
    assert_eq!(model.session_ctx(1_000_000), limit, "explicit");
    assert_eq!(
        model.session_ctx(model.config().n_ctx_train),
        limit,
        "default"
    );
    assert_eq!(
        model.session_ctx(limit - 1),
        limit - 1,
        "below the cap: untouched"
    );
}

/// The vocabulary that makes [`llama_cpu_gguf`]'s `output.weight` exactly
/// `infr_cpu::paged::MIN_PAGED_BYTES` of f32, so a `paging.dram` budget pages it.
const PAGED_VOCAB: usize = infr_cpu::paged::MIN_PAGED_BYTES / 4 / Q35_NE;

/// [`llama_gguf`]'s `llama` with a `vocab`-token vocabulary (embedding, output and a byte-level
/// tokenizer, so `SeamModel::load_with` takes it), written to a temp file.
fn llama_cpu_gguf(tag: &str, vocab: usize) -> TempGguf {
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
    m.meta.extend([
        ("tokenizer.ggml.model".to_string(), Meta::Str("gpt2".into())),
        (
            "tokenizer.ggml.tokens".to_string(),
            Meta::StrArr((0..vocab).map(|i| format!("t{i}")).collect()),
        ),
        (
            "tokenizer.ggml.merges".to_string(),
            Meta::StrArr(Vec::new()),
        ),
    ]);
    TempGguf::write(tag, &m)
}

fn load_cpu(tmp: &TempGguf, edit: impl FnOnce(&mut EngineConfig)) -> crate::SeamModel {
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
        .bench_cpu_reps_traced(&w, 0, 3, depth, None, reps, false)
        .unwrap();
    let (tg_refill, tg_refill_fills) = model
        .bench_cpu_reps_traced(&w, 0, 3, depth, None, reps, true)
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
        .bench_cpu_reps_traced(&w, 0, 0, depth, Some((3, 2)), reps, false)
        .unwrap();
    let (pg_refill, pg_refill_fills) = model
        .bench_cpu_reps_traced(&w, 0, 0, depth, Some((3, 2)), reps, true)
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
        .bench_cpu_reps_traced(&w, 4, 0, depth, None, reps, false)
        .unwrap();
    let (pp_refill, pp_refill_fills) = model
        .bench_cpu_reps_traced(&w, 4, 0, depth, None, reps, true)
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

/// The Vulkan session constructors themselves — explicit (`--ctx`), default and fraction
/// (`INFR_CTX=N%`) — hand back the capped window, and `--ctx 1000000` on this tiny model is
/// neither refused nor pushed to a q8 cache (it is judged at the cap).
#[test]
#[ignore = "requires a Vulkan GPU"]
fn llama4_vulkan_sessions_open_at_the_cap() {
    if infr_testkit::gpu_or_skip_noted(infr_vulkan::VulkanBackend::new()).is_none() {
        return;
    }
    let (_tmp, model) = llama4_session_model();
    let limit = model.config().faithful_ctx_limit().expect("capped");
    let explicit = model
        .vulkan_session(1_000_000)
        .expect("explicit ctx session");
    assert_eq!(explicit.max_ctx, limit, "explicit");
    drop(explicit);
    let default = model.vulkan_session_default().expect("default ctx session");
    assert_eq!(default.max_ctx, limit, "default");
    drop(default);
    let frac = model
        .vulkan_session_frac(0.5)
        .expect("fraction ctx session");
    assert_eq!(frac.max_ctx, limit, "fraction");
}

/// At the cap, a reply that would cross it is trimmed to the room left — the same budget a
/// session's `reply_budget` applies — instead of failing as a context overflow, while a
/// prompt that by itself fills the window still overflows.
#[test]
fn a_reply_at_the_context_cap_is_trimmed() {
    let (g, mut cfg) = open_synthetic("llama-cap-trim", &llama_gguf("llama", None));
    // A small cap stands in for llama4's, so the trim is reachable on a short prompt.
    let cap = 24;
    cfg.ctx_limit = Some(cap);
    let be = infr_cpu::CpuBackend::new();
    let embd = std::sync::OnceLock::new();
    let run = |prompt: &[u32], max_new: usize| {
        let mut n = 0usize;
        super::generate_dense_backend(
            &be,
            &crate::seam::cpu_upload_bind(&be),
            &g,
            &cfg,
            &EngineConfig::default(),
            TokenEmbd::new(&embd, &g, &cfg),
            None,
            prompt,
            max_new,
            |_| n += 1,
            &mut None,
            prompt.len() + max_new + 1,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )
        .map(|_| n)
    };
    let prompt: Vec<u32> = (0..10u32).map(|i| i % 4).collect();
    let max_new = 3 * cap;
    let n = run(&prompt, max_new).expect("a reply past the cap is trimmed, not refused");
    assert!(n > 0, "the trimmed reply still generates");
    assert!(
        prompt.len() + n < cap,
        "{n} tokens after a {}-token prompt overran the {cap}-token window",
        prompt.len()
    );
    let long: Vec<u32> = (0..cap as u32).map(|i| i % 4).collect();
    let err = run(&long, 1).expect_err("a prompt that fills the window must overflow");
    assert!(
        err.downcast_ref::<crate::ContextOverflow>().is_some(),
        "{err}"
    );
}

/// A `rope_freqs.weight` shorter than `rope.dimension_count / 2` would be read past its end
/// by every rope kernel; refuse it, as llama.cpp's loader does.
#[test]
fn llama_rope_freqs_of_the_wrong_length_are_refused() {
    let (g, cfg) = open_synthetic("llama-short-ff", &llama_gguf("llama", Some(vec![1.0; 3])));
    let be = infr_cpu::CpuBackend::new();
    let embd = std::sync::OnceLock::new();
    let err = super::generate_dense_backend(
        &be,
        &crate::seam::cpu_upload_bind(&be),
        &g,
        &cfg,
        &EngineConfig::default(),
        TokenEmbd::new(&embd, &g, &cfg),
        None,
        &[1, 2, 3],
        1,
        |_| {},
        &mut None,
        64,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
    )
    .expect_err("a 3-element rope_freqs on a 16-wide rope must be refused");
    assert_eq!(
        err.to_string(),
        "rope_freqs.weight has 3 elements; rope.dimension_count 16 needs 8"
    );
}

/// The context refusal's edges: a window whose last position's angle reaches
/// `ROPE_ANGLE_MAX` exactly is accepted, one token more is not, with no divisor, with the
/// llama3 kind (all at least 1, so the limit is set by the undivided pair), with one below 1
/// (which lowers it), and with gemma4's never-rotate 1e30. A divisor that is not positive
/// leaves nothing.
#[test]
fn rope_contexts_past_the_angle_limit_are_refused() {
    let max = infr_core::math::ROPE_ANGLE_MAX as usize;
    for (divisors, limit) in [
        (vec![], max + 1),
        (llama3_style_rope_freqs(), max + 1),
        (vec![1.0, 0.5, 4.0], max / 2 + 1),
        (vec![1.0, 1e30], max + 1),
    ] {
        let at = super::refuse_rope_past_angle_limit(limit, divisors.iter().copied());
        assert!(at.is_ok(), "{divisors:?}: {limit} tokens refused: {at:?}");
        let err = super::refuse_rope_past_angle_limit(limit + 1, divisors.iter().copied())
            .expect_err("one token past the limit must be refused");
        assert_eq!(
            err.to_string(),
            format!(
                "context of {} tokens refused: this model's RoPE addresses at most {limit}. \
                 Past that its largest rotation angle (the last position over the smallest \
                 rope divisor) passes {max}, where a binary32 position is no longer exact \
                 and the rotation is not computed faithfully on any backend. Set a smaller \
                 context (--ctx or INFR_CTX) of at most {limit} tokens.",
                limit + 1
            )
        );
    }
    for bad in [0.0f32, -1.0, f32::NAN] {
        assert!(super::refuse_rope_past_angle_limit(1, [1.0, bad]).is_err());
    }
}

/// The refusal sits on the session sizing path every backend takes: a synthetic llama whose
/// `rope_freqs.weight` holds a divisor of 1/2, asked for one token past its halved limit, is
/// refused before its KV cache is allocated.
#[test]
fn a_context_past_the_rope_angle_limit_is_refused_at_session_sizing() {
    let mut ff = vec![1.0f32; Q35_NE / 4];
    ff[1] = 0.5;
    let (g, cfg) = open_synthetic("llama-rope-limit", &llama_gguf("llama", Some(ff)));
    let limit = infr_core::math::ROPE_ANGLE_MAX as usize / 2 + 1;
    let be = infr_cpu::CpuBackend::new();
    let embd = std::sync::OnceLock::new();
    let err = super::generate_dense_backend(
        &be,
        &crate::seam::cpu_upload_bind(&be),
        &g,
        &cfg,
        &EngineConfig::default(),
        TokenEmbd::new(&embd, &g, &cfg),
        None,
        &[1, 2, 3],
        1,
        |_| {},
        &mut None,
        limit + 1,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
    )
    .expect_err("a context past the rope angle limit must be refused");
    assert!(
        err.to_string()
            .starts_with(&format!("context of {} tokens refused", limit + 1)),
        "{err}"
    );
}

/// The Vulkan forms of the llama rope with `rope_freqs.weight` — the f16 q/k write, the fused
/// K-cache write, and the record-once decode's `rope_f16_dyn_ff` — must score like the CPU
/// reference, at prompt lengths that put the last token through prefill and decode alike.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn llama_rope_freqs_vulkan_matches_cpu() {
    let Some(vk) = infr_testkit::gpu_or_skip_noted(infr_vulkan::VulkanBackend::new()) else {
        return;
    };
    println!(
        "vulkan device: {}",
        infr_core::backend::Backend::capabilities(&vk).name
    );
    let cpu = infr_cpu::CpuBackend::new();
    let ec = EngineConfig::default();
    for arch in ["llama", "llama4"] {
        let (g, cfg) = open_synthetic(
            &format!("{arch}-vk-ff"),
            &llama_gguf(arch, Some(llama3_style_rope_freqs())),
        );
        for n in [1usize, 2, 9, 30] {
            let prompt: Vec<u32> = (0..n as u32)
                .map(|i| (i * 5 + 3) % Q35_VOCAB as u32)
                .collect();
            let want = fresh_logits(
                &cpu,
                &crate::seam::cpu_upload_bind(&cpu),
                &g,
                &cfg,
                &ec,
                &prompt,
            );
            let _scope = crate::seam::enter_backend_scope(&vk);
            let bind = crate::seam::vulkan_moe_binder(&vk, &g, &cfg, &ec, true, 64)
                .expect("vulkan weight binder");
            let got = fresh_logits(&vk, &*bind, &g, &cfg, &ec, &prompt);
            let err = got
                .iter()
                .zip(&want)
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, infr_testkit::nan_max);
            println!("{arch} n={n}: vulkan-vs-cpu max err {err:e}");
            assert!(err < 2e-2, "{arch} n={n}: Vulkan misses the CPU by {err}");
        }
    }
}

/// A one-layer gemma3 whose only layer is sliding-window (`window` 8), every tensor f32.
fn gemma3_gguf() -> SyntheticModel {
    let hd = Q35_NE / 2;
    let t = |name: &str, shape: Vec<usize>, base: f32| (name.to_string(), shape, base);
    let mut tensors = vec![
        t("token_embd.weight", vec![Q35_NE, Q35_VOCAB], 0.0),
        t("output_norm.weight", vec![Q35_NE], 0.0),
    ];
    for (name, shape, base) in [
        ("attn_norm", vec![Q35_NE], 0.0),
        ("attn_q", vec![Q35_NE, 2 * hd], 0.0),
        ("attn_k", vec![Q35_NE, 2 * hd], 0.0),
        ("attn_v", vec![Q35_NE, 2 * hd], 0.0),
        ("attn_q_norm", vec![hd], 0.0),
        ("attn_k_norm", vec![hd], 0.0),
        ("attn_output", vec![2 * hd, Q35_NE], 0.0),
        ("post_attention_norm", vec![Q35_NE], 0.0),
        ("ffn_norm", vec![Q35_NE], 0.0),
        ("ffn_gate", vec![Q35_NE, Q35_NFF], 0.0),
        ("ffn_up", vec![Q35_NE, Q35_NFF], 0.0),
        ("ffn_down", vec![Q35_NFF, Q35_NE], 0.0),
        ("post_ffw_norm", vec![Q35_NE], 0.0),
    ] {
        tensors.push((format!("blk.0.{name}.weight"), shape, base));
    }
    let k = |key: &str, v: usize| (format!("gemma3.{key}"), v);
    let u32_keys = [
        k("block_count", 1),
        k("context_length", 256),
        k("embedding_length", Q35_NE),
        k("feed_forward_length", Q35_NFF),
        k("attention.head_count", 2),
        k("attention.head_count_kv", 2),
        k("attention.sliding_window", 8),
    ];
    synthetic_gguf("gemma3", &u32_keys, &tensors, &[])
}

/// The SWA ring keeps a position's row only until a position one ring length later is
/// written. A turn that rewinds and ends shorter than an earlier one leaves that earlier
/// turn's rows in the ring, so a later rewind judged against `cached.len()` would attend
/// rows that now hold other positions: its logits must still equal a fresh slot's.
#[test]
fn ring_rewind_after_a_shorter_turn_matches_a_fresh_slot() {
    let (g, cfg) = open_synthetic("gemma3-ring", &gemma3_gguf());
    assert!(cfg.is_swa_layer(0) && cfg.swa_window == 8);
    let embd = std::sync::OnceLock::new();
    let mut ec = EngineConfig::default();
    // A ring of round64(window + ubatch) = 64 rows on the window layer.
    ec.device.ubatch = Some(8);
    const CTX: usize = 256;
    let be = infr_cpu::CpuBackend::new();
    let logits = |prompt: &[u32], state: &mut Option<SeamKv>| {
        let mut out = Vec::new();
        super::generate_dense_backend(
            &be,
            &crate::seam::cpu_upload_bind(&be),
            &g,
            &cfg,
            &ec,
            TokenEmbd::new(&embd, &g, &cfg),
            None,
            prompt,
            1,
            |_| {},
            state,
            CTX,
            None,
            None,
            None,
            Some(&mut out),
            None,
            None,
            None,
        )
        .expect("gemma3 synthetic generation");
        out
    };
    let ids = |n: usize, salt: u32| -> Vec<u32> {
        (0..n as u32)
            .map(|i| (i * 7 + salt) % Q35_VOCAB as u32)
            .collect()
    };

    // A writes positions 0..100, so rows 0..36 of the ring now hold positions 64..100.
    let a = ids(100, 3);
    // B rewinds to 50 (whose window rows A left intact) and ends at 60, shorter than A.
    let b = [&a[..50], &ids(10, 5)[..]].concat();
    // C is 42 tokens that all match B, so it rewinds to 41 (the last prompt token is always
    // re-fed), and that token's window reaches back to positions 34..36, whose rows A
    // recycled. (One layer, so only that token's own window matters.)
    let c = [&a[..40], &ids(2, 11)[..]].concat();

    let fresh = logits(&c, &mut None);
    let mut slot = None;
    logits(&a, &mut slot);
    assert!(slot.as_ref().expect("slot initialized").kv_ring);
    logits(&b, &mut slot);
    let after = logits(&c, &mut slot);
    assert_eq!(fresh.len(), Q35_VOCAB);
    assert_eq!(
        after, fresh,
        "the rewind read ring rows an earlier, longer turn had recycled"
    );
}

/// A session's placement may pin a shorter prefill chunk, and its SWA rings are sized with
/// that height. The conversation-slot pickers fork and seed BEFORE entering the session's
/// placement scope, so both must take the height from the slot rather than from
/// `ubatch_rows`, which answers with the process fallback out there: the fork must have the
/// source's geometry, a wrapped source must not seed, and the fork must then score like a
/// fresh slot.
#[test]
fn fork_and_seed_outside_the_placement_scope_keep_the_ring_height() {
    let (g, cfg) = open_synthetic("gemma3-ring-pinned", &gemma3_gguf());
    assert!(cfg.is_swa_layer(0) && cfg.swa_window == 8);
    let embd = std::sync::OnceLock::new();
    // No user-pinned chunk: the height comes from the placement pins.
    let ec = EngineConfig::default();
    const PINNED: usize = 16;
    // Long enough that the fallback height's ring is a different size from the pinned one's.
    const CTX: usize = 4096;
    assert_ne!(
        crate::seam::ubatch_rows(&ec),
        PINNED,
        "the fallback height must differ from the pinned one, or this test checks nothing"
    );
    let pins = std::sync::Arc::new(crate::seam::PlacementPins::default());
    {
        let _scope = crate::seam::PlacementScope::enter(pins.clone());
        crate::seam::pin_ubatch(PINNED);
    }
    let be = infr_cpu::CpuBackend::new();
    let logits = |prompt: &[u32], state: &mut Option<SeamKv>| {
        let _scope = crate::seam::PlacementScope::enter(pins.clone());
        let mut out = Vec::new();
        super::generate_dense_backend(
            &be,
            &crate::seam::cpu_upload_bind(&be),
            &g,
            &cfg,
            &ec,
            TokenEmbd::new(&embd, &g, &cfg),
            None,
            prompt,
            1,
            |_| {},
            state,
            CTX,
            None,
            None,
            None,
            Some(&mut out),
            None,
            None,
            None,
        )
        .expect("gemma3 synthetic generation");
        out
    };
    let ids = |n: usize, salt: u32| -> Vec<u32> {
        (0..n as u32)
            .map(|i| (i * 7 + salt) % Q35_VOCAB as u32)
            .collect()
    };

    // More positions than the pinned height's ring holds, so the source wraps.
    let a = ids(100, 3);
    let mut src = None;
    logits(&a, &mut src);
    let src = src.expect("slot initialized");
    let ring_rows = crate::seam::kv_rows_at(
        &cfg,
        0,
        CTX,
        true,
        PINNED,
        infr_core::backend::Backend::kv_row_align(&be),
    );
    assert!(
        src.kv_ring && src.written_end > ring_rows,
        "the source must wrap its ring"
    );

    let mut fork = src
        .fork(&be, &cfg)
        .expect("a fork must match its source's geometry");
    fork.seed_from(&be, &cfg, &src, a.len() - 1)
        .expect("seeding from a wrapped ring is skipped, not an error");
    assert!(
        fork.cached.is_empty(),
        "a ring that wrapped seeded {} positions",
        fork.cached.len()
    );

    let c = [&a[..40], &ids(2, 11)[..]].concat();
    let fresh = logits(&c, &mut None);
    let mut fork = Some(fork);
    assert_eq!(logits(&c, &mut fork), fresh);
}

/// A prefill cancelled between two chunks has written ring rows for positions `cached` never
/// records. A later turn that rewinds into the recycled part of the ring must re-prefill: its
/// logits equal a fresh slot's.
#[test]
fn ring_after_an_aborted_prefill_matches_a_fresh_slot() {
    let (g, cfg) = open_synthetic("gemma3-ring-abort", &gemma3_gguf());
    assert!(cfg.is_swa_layer(0) && cfg.swa_window == 8);
    let embd = std::sync::OnceLock::new();
    let mut ec = EngineConfig::default();
    // A ring of round64(window + ubatch) = 64 rows on the window layer.
    ec.device.ubatch = Some(8);
    const CTX: usize = 256;
    let be = infr_cpu::CpuBackend::new();
    let run =
        |prompt: &[u32], state: &mut Option<SeamKv>, req: Option<&crate::sampling::RequestCtx>| {
            let mut out = Vec::new();
            super::generate_dense_backend(
                &be,
                &crate::seam::cpu_upload_bind(&be),
                &g,
                &cfg,
                &ec,
                TokenEmbd::new(&embd, &g, &cfg),
                None,
                prompt,
                1,
                |_| {},
                state,
                CTX,
                None,
                None,
                None,
                Some(&mut out),
                None,
                None,
                req,
            )
            .map(|_| out)
        };
    let ids = |n: usize, salt: u32| -> Vec<u32> {
        (0..n as u32)
            .map(|i| (i * 7 + salt) % Q35_VOCAB as u32)
            .collect()
    };

    let a = ids(20, 3);
    // Extends A: its prefill runs from 20 in chunks of 8. Cancelled after nine of them, it
    // has written positions up to 92, so rows 0..28 of the ring hold positions 64..92 while
    // `cached` still ends at 20.
    let b = [&a[..], &ids(80, 5)[..]].concat();
    // Also extends A, so it would reuse `cached` from 20 on, attending positions 12..20 —
    // rows the cancelled prefill recycled.
    let c = [&a[..], &ids(5, 11)[..]].concat();

    let fresh = run(&c, &mut None, None).expect("fresh slot");
    let mut slot = None;
    run(&a, &mut slot, None).expect("first turn");
    let req = crate::sampling::RequestCtx::new(Default::default()).abort_at_poll(9);
    let err = run(&b, &mut slot, Some(&req)).expect_err("the prefill was not cancelled");
    assert!(
        err.to_string().contains("cancelled during prompt prefill"),
        "{err}"
    );
    assert_eq!(slot.as_ref().expect("slot").written_end, 92);
    let after = run(&c, &mut slot, None).expect("turn after the cancel");
    assert_eq!(fresh.len(), Q35_VOCAB);
    assert_eq!(
        after, fresh,
        "the turn after a cancelled prefill read ring rows that prefill had recycled"
    );
}

/// Delegates to the CPU backend under the backend name `name`, summing the bytes of every
/// `KvCache` allocation it is asked for.
struct CountKv<'a> {
    cpu: &'a infr_cpu::CpuBackend,
    name: &'a str,
    kv_bytes: std::sync::atomic::AtomicUsize,
}

impl CountKv<'_> {
    fn count(&self, bytes: usize, usage: infr_core::backend::BufferUsage) {
        if usage == infr_core::backend::BufferUsage::KvCache {
            self.kv_bytes
                .fetch_add(bytes, std::sync::atomic::Ordering::Relaxed);
        }
    }
}

impl infr_core::backend::Backend for CountKv<'_> {
    fn name(&self) -> &str {
        self.name
    }
    fn deltanet_strided(&self) -> bool {
        self.cpu.deltanet_strided()
    }
    fn capabilities(&self) -> infr_core::backend::Capabilities {
        self.cpu.capabilities()
    }
    fn kv_row_align(&self) -> infr_core::KvRowAlign {
        self.cpu.kv_row_align()
    }
    fn kv_alloc_cost(&self) -> infr_core::backend::KvAllocCost {
        self.cpu.kv_alloc_cost()
    }
    fn alloc(
        &self,
        bytes: usize,
        usage: infr_core::backend::BufferUsage,
    ) -> infr_core::error::Result<Box<dyn infr_core::backend::Buffer>> {
        self.count(bytes, usage);
        self.cpu.alloc(bytes, usage)
    }
    fn alloc_uninit(
        &self,
        bytes: usize,
        usage: infr_core::backend::BufferUsage,
    ) -> infr_core::error::Result<Box<dyn infr_core::backend::Buffer>> {
        self.count(bytes, usage);
        self.cpu.alloc_uninit(bytes, usage)
    }
    fn upload(
        &self,
        dst: &dyn infr_core::backend::Buffer,
        src: &[u8],
    ) -> infr_core::error::Result<()> {
        self.cpu.upload(dst, src)
    }
    fn download(
        &self,
        src: &dyn infr_core::backend::Buffer,
        dst: &mut [u8],
    ) -> infr_core::error::Result<()> {
        self.cpu.download(src, dst)
    }
    fn compile(
        &self,
        graph: &infr_core::graph::Graph,
    ) -> infr_core::error::Result<Box<dyn infr_core::backend::Plan>> {
        self.cpu.compile(graph)
    }
    fn execute(
        &self,
        plan: &dyn infr_core::backend::Plan,
        bindings: &infr_core::backend::Bindings,
    ) -> infr_core::error::Result<()> {
        self.cpu.execute(plan, bindings)
    }
    fn sync(&self) -> infr_core::error::Result<()> {
        self.cpu.sync()
    }
    fn host_streams(
        &self,
        weights: &mut dyn Iterator<Item = &dyn infr_core::backend::Buffer>,
    ) -> bool {
        self.cpu.host_streams(weights)
    }
}

/// Runs each synthetic model once on the CPU behind a [`CountKv`] and hands `check` the
/// counting backend, the real CPU backend, the slot the run left and the model's config. Covers
/// a model with recurrent and attention layers (qwen35), a short convolution beside a window
/// layer (LFM3), a plain attention model and a sliding-window cache ringed below its context
/// (gemma3).
fn for_each_counted_cpu_run(
    mut check: impl FnMut(&str, &CountKv<'_>, &infr_cpu::CpuBackend, &mut SeamKv, &Config),
) {
    let ringed = {
        let mut ec = EngineConfig::default();
        ec.device.ubatch = Some(8);
        ec
    };
    let cases: [(&str, SyntheticModel, EngineConfig, usize); 4] = [
        ("qwen35", qwen35_gguf(true), EngineConfig::default(), 32),
        ("lfm3", lfm3_gguf(), EngineConfig::default(), 32),
        (
            "llama",
            llama_gguf("llama", None),
            EngineConfig::default(),
            64,
        ),
        ("gemma3", gemma3_gguf(), ringed, 256),
    ];
    for (name, model, ec, ctx) in cases {
        let (g, cfg) = open_synthetic(&format!("kv-count-{name}"), &model);
        let cpu = infr_cpu::CpuBackend::new();
        let be = CountKv {
            cpu: &cpu,
            name: infr_core::backend::Backend::name(&cpu),
            kv_bytes: 0.into(),
        };
        let embd = std::sync::OnceLock::new();
        let mut slot = None;
        super::generate_dense_backend(
            &be,
            &crate::seam::cpu_upload_bind(&cpu),
            &g,
            &cfg,
            &ec,
            TokenEmbd::new(&embd, &g, &cfg),
            None,
            &Q35_FIRST,
            1,
            |_| {},
            &mut slot,
            ctx,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )
        .expect("synthetic generation");
        let kv = slot.as_mut().expect("slot initialized");
        assert_eq!(kv.max_ctx, ctx, "{name}: the slot holds the asked context");
        // Only gemma3's chunk is short enough for its ring to hold fewer rows than the context.
        assert_eq!(
            kv.window_ring_rows(&be, &cfg)
                .is_some_and(|rows| rows < ctx),
            name == "gemma3",
            "{name}: a ring shorter than the context"
        );
        assert_eq!(
            cfg.has_recurrent_state(),
            matches!(name, "qwen35" | "lfm3"),
            "{name}: recurrent layers"
        );
        check(name, &be, &cpu, kv, &cfg);
    }
}

/// The bytes a slot's KV estimate prices, at the slot's own context, ring, chunk and formats,
/// rounded as `cpu` (the real CPU backend, not the wrapper) rounds.
fn slot_estimate(kv: &SeamKv, cfg: &Config, cpu: &infr_cpu::CpuBackend) -> usize {
    crate::seam::kv_bytes_estimate_fmt(
        cfg,
        kv.max_ctx,
        kv.kv_ring,
        kv.ubatch,
        crate::seam::KvAlign::of(cpu),
        kv.k_fmt,
        kv.v_fmt,
    ) as usize
}

/// A CPU run's cold init asks its backend for exactly the KV estimate less the recurrent-state
/// snapshot, which a CPU decode never takes. The CPU backend rounds its cache neither way,
/// which is what lets `cpu_committed_bytes` price it with no backend at hand.
#[test]
fn cpu_kv_alloc_is_the_estimate_without_the_snapshot() {
    assert_eq!(
        crate::seam::KvAlign::of(&infr_cpu::CpuBackend::new()),
        crate::seam::KvAlign::NONE,
        "the CPU backend pads no row and rounds no buffer"
    );
    for_each_counted_cpu_run(|name, be, cpu, kv, cfg| {
        let snapshot: usize = (0..cfg.n_layer)
            .filter_map(|l| cfg.recurrent_state_elems(l))
            .map(|(k, v)| (k + v) * 4)
            .sum();
        assert_eq!(
            be.kv_bytes.load(std::sync::atomic::Ordering::Relaxed) + snapshot,
            slot_estimate(kv, cfg, cpu),
            "{name}: the cold init's KV bytes and the snapshot against the estimate"
        );
    });
}

/// A run allocates the KV pair the placement estimates price for its backend: the runner
/// resolves the pair for its own backend's name, as `kv_fit_fmts` (Vulkan) and the CPU arena's
/// `kv_ladder_fmts` on `cpu` do. A CPU run under the name `vulkan` stands in for a Vulkan
/// session. With no KV format set the pair is f16 on both names (the precision is never
/// lowered on its own); a user-set q8_0 is taken on both. Checked on the formats the slot
/// holds and on the bytes the run asked for.
#[test]
fn runner_allocates_the_kv_pair_the_fit_prices() {
    use infr_core::backend::Backend as _;
    use infr_core::tensor::DType;
    let (g, cfg) = open_synthetic("kv-fmt-runner", &llama_gguf("llama", None));
    let unset = EngineConfig::default();
    let mut user_q8 = EngineConfig::default();
    user_q8.kv.type_k = Some(DType::Q8_0);
    user_q8.kv.type_k_specified = true;
    user_q8.kv.type_v = Some(DType::Q8_0);
    user_q8.kv.type_v_specified = true;
    let ctx = 64;
    let cpu = infr_cpu::CpuBackend::new();
    for (name, user, want) in [
        ("vulkan", false, DType::F16),
        ("vulkan", true, DType::Q8_0),
        ("cpu", false, DType::F16),
        ("cpu", true, DType::Q8_0),
    ] {
        let ec = if user { &user_q8 } else { &unset };
        let _scope = crate::seam::PlacementScope::enter(std::sync::Arc::new(
            crate::seam::PlacementPins::for_caps(&cpu.capabilities()),
        ));
        let priced = if name == "vulkan" {
            crate::seam::kv_fit_fmts(&cfg, ec)
        } else {
            crate::seam::kv_ladder_fmts(&cfg, ec, "cpu")
        };
        assert_eq!(
            priced,
            (want, want),
            "{name} user_q8={user}: the priced pair"
        );
        let be = CountKv {
            cpu: &cpu,
            name,
            kv_bytes: 0.into(),
        };
        let embd = std::sync::OnceLock::new();
        let mut slot = None;
        super::generate_dense_backend(
            &be,
            &crate::seam::cpu_upload_bind(&cpu),
            &g,
            &cfg,
            ec,
            TokenEmbd::new(&embd, &g, &cfg),
            None,
            &Q35_FIRST,
            1,
            |_| {},
            &mut slot,
            ctx,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )
        .expect("synthetic generation");
        let kv = slot.as_ref().expect("slot initialized");
        assert_eq!(
            (kv.k_fmt, kv.v_fmt),
            priced,
            "{name} user_q8={user}: the pair the runner allocated"
        );
        assert_eq!(
            be.kv_bytes.load(std::sync::atomic::Ordering::Relaxed) as u64,
            crate::seam::kv_bytes_estimate_fmt(
                &cfg,
                kv.max_ctx,
                kv.kv_ring,
                kv.ubatch,
                crate::seam::KvAlign::NONE,
                priced.0,
                priced.1,
            ),
            "{name} user_q8={user}: the bytes the runner allocated against the priced pair"
        );
    }
}

/// The buffers a slot adds later are the ones the estimate already counts: its recurrent-state
/// snapshot (taken here by hand, as MTP rollback and the decode loop's prefill boundary do)
/// brings the slot's KV bytes to the estimate, and a fork of the slot, snapshot included,
/// allocates the estimate again.
#[test]
fn kv_snapshot_and_fork_allocate_what_the_estimate_counts() {
    use std::sync::atomic::Ordering::Relaxed;
    for_each_counted_cpu_run(|name, be, cpu, kv, cfg| {
        let estimate = slot_estimate(kv, cfg, cpu);
        let live = be.kv_bytes.load(Relaxed);
        assert!(live > 0, "{name}: the run allocated no KV cache");
        kv.mtp_snapshot_delta(be, cfg).expect("snapshot");
        assert_eq!(
            be.kv_bytes.load(Relaxed) > live,
            cfg.has_recurrent_state(),
            "{name}: the snapshot's own allocation"
        );
        assert_eq!(
            be.kv_bytes.load(Relaxed),
            estimate,
            "{name}: the slot's KV bytes, snapshot included, against the estimate"
        );
        let mut fork = kv.fork(be, cfg).expect("fork");
        fork.mtp_snapshot_delta(be, cfg).expect("fork snapshot");
        assert_eq!(
            be.kv_bytes.load(Relaxed),
            2 * estimate,
            "{name}: a forked slot allocates the estimate again"
        );
    });
}

/// End-to-end CPU seam test for prompt-seeded `repeat_penalty` vs generated-only OpenAI
/// `presence_penalty` / `frequency_penalty`, including when prefix cache hits reuse the
/// earlier part of the prompt.
#[test]
fn runner_seeds_repeat_penalty_from_full_prompt_including_cached_prefix() {
    let (g, cfg) = open_synthetic("repeat-penalty-prompt", &llama_gguf("llama", None));
    let ec = EngineConfig::default();
    let cpu = infr_cpu::CpuBackend::new();
    let bind = crate::seam::cpu_upload_bind(&cpu);
    let embd = std::sync::OnceLock::new();
    let prompt = [1u32, 3, 3, 3];
    // Biases place token 1 (~50) clearly above token 2 (~35) and every other token (~0).
    // With `repeat_penalty = 2.0`: token 1 drops to ~25 < ~35, so greedy flips from 1 to 2.
    let bias = vec![(1, 50.0), (2, 35.0)];
    let run =
        |slot: &mut Option<SeamKv>, sampling: crate::sampling::RequestSampling, max_new: usize| {
            let ctx = crate::sampling::RequestCtx::new(sampling);
            let mut out = Vec::new();
            super::generate_dense_backend(
                &cpu,
                &bind,
                &g,
                &cfg,
                &ec,
                TokenEmbd::new(&embd, &g, &cfg),
                None,
                &prompt,
                max_new,
                |t| out.push(t),
                slot,
                64,
                None,
                None,
                None,
                None,
                None,
                None,
                Some(&ctx),
            )
            .expect("synthetic generation");
            out
        };

    // 1. Cold prefill with `repeat_penalty = 2.0, repeat_last_n = 4`: token 1 is in the
    //    prompt window, so step 0 penalizes it (~25 < ~35) and emits token 2.
    let mut slot = None;
    let repeat_4 = crate::sampling::RequestSampling {
        repeat_penalty: 2.0,
        repeat_last_n: 4,
        logit_bias: bias.clone(),
        ..Default::default()
    };
    assert_eq!(
        run(&mut slot, repeat_4.clone(), 1),
        vec![2],
        "cold prefill must seed repeat_penalty from the prompt"
    );
    // Confirm the slot now holds the prompt in its prefix cache (so the next run reuses
    // `prompt[..3]` and only prefills the trailing token `3`, NOT token `1`).
    assert!(
        slot.as_ref()
            .is_some_and(|kv| kv.cached.starts_with(&prompt)),
        "slot should cache the prompt for the prefix-reuse check"
    );

    // 2. Prefix-cache hit on the same slot: token 1 sits strictly inside the cached prefix
    //    (`0 < start = 3`), yet `repeat_penalty` must still see the full prompt and emit 2.
    assert_eq!(
        run(&mut slot, repeat_4, 1),
        vec![2],
        "prefix-cache hit must still seed repeat_penalty from the full prompt"
    );

    // 3. Window shorter than the distance back to token 1 (`repeat_last_n = 2` covers only
    //    trailing `[3, 3]`): token 1 is outside the window -> emits 1.
    assert_eq!(
        run(
            &mut slot,
            crate::sampling::RequestSampling {
                repeat_penalty: 2.0,
                repeat_last_n: 2,
                logit_bias: bias.clone(),
                ..Default::default()
            },
            1,
        ),
        vec![1],
        "prompt token outside repeat_last_n must not be penalized"
    );

    // 4. `repeat_last_n = 0` disables `repeat_penalty` -> emits 1.
    assert_eq!(
        run(
            &mut slot,
            crate::sampling::RequestSampling {
                repeat_penalty: 2.0,
                repeat_last_n: 0,
                logit_bias: bias.clone(),
                ..Default::default()
            },
            1,
        ),
        vec![1],
        "repeat_last_n = 0 must disable repeat_penalty"
    );

    // 5. OpenAI `presence_penalty` + `frequency_penalty` (with `repeat_penalty = 1.0`):
    //    token 1 in the prompt is NOT penalized on step 0 (~50 > ~35 -> emits 1), then IS
    //    penalized on step 1 (~50 - (12 + 12) = ~26 < ~35 -> emits 2).
    assert_eq!(
        run(
            &mut slot,
            crate::sampling::RequestSampling {
                presence_penalty: 12.0,
                frequency_penalty: 12.0,
                logit_bias: bias,
                ..Default::default()
            },
            2,
        ),
        vec![1, 2],
        "presence/frequency penalties must ignore prompt tokens and penalize generated ones"
    );
}

/// `GatedPlan` must acquire `StepGate` before dropping its inner plan on normal drop, on
/// early `?` inside a per-step `GatePass` scope, and on panic unwind — without ever
/// double-acquiring the non-reentrant ticket lock.
#[test]
fn gated_plan_drops_under_step_gate_on_normal_error_and_unwind() {
    use std::panic::{catch_unwind, AssertUnwindSafe};
    use std::sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    };

    struct CheckGateOnDrop {
        gate: Arc<crate::sampling::StepGate>,
        saw_held: Arc<AtomicBool>,
    }
    impl Drop for CheckGateOnDrop {
        fn drop(&mut self) {
            self.saw_held.store(self.gate.is_held(), Ordering::SeqCst);
        }
    }

    let gate = Arc::new(crate::sampling::StepGate::new());
    let req = crate::sampling::RequestCtx::with_gate(
        crate::sampling::RequestSampling::default(),
        Arc::clone(&gate),
    );

    // 1. None inner: dropping does not touch the gate at all.
    let tickets_before = gate.tickets_issued();
    {
        let _empty: super::GatedPlan<'_, CheckGateOnDrop> = super::GatedPlan::new(Some(&req), None);
    }
    assert_eq!(gate.tickets_issued(), tickets_before);
    assert!(!gate.is_held());

    // 2. Normal drop acquires gate, drops inner while held, then releases gate.
    let saw_held = Arc::new(AtomicBool::new(false));
    {
        let _plan = super::GatedPlan::new(
            Some(&req),
            Some(CheckGateOnDrop {
                gate: Arc::clone(&gate),
                saw_held: Arc::clone(&saw_held),
            }),
        );
        assert!(
            !gate.is_held(),
            "gate must not be held merely by holding GatedPlan"
        );
    }
    assert!(
        saw_held.load(Ordering::SeqCst),
        "normal drop must hold StepGate"
    );
    assert!(!gate.is_held(), "StepGate must be released after drop");

    // 3. Early `?` inside a decode-step scope holding `_gp`: `_gp` drops first, then
    //    `GatedPlan` acquires the gate cleanly (no deadlock!) and drops inner under it.
    let saw_held = Arc::new(AtomicBool::new(false));
    let early_err = || -> anyhow::Result<()> {
        let _plan = super::GatedPlan::new(
            Some(&req),
            Some(CheckGateOnDrop {
                gate: Arc::clone(&gate),
                saw_held: Arc::clone(&saw_held),
            }),
        );
        {
            let _gp = req.gate_pass();
            assert!(gate.is_held());
            Err::<(), _>(anyhow::anyhow!("injected mid-step error"))?;
        }
        Ok(())
    };
    assert!(early_err().is_err());
    assert!(
        saw_held.load(Ordering::SeqCst),
        "early-? teardown must hold StepGate"
    );
    assert!(!gate.is_held());

    // 4. Panic unwind inside a decode-step scope holding `_gp`: `_gp` drops first during
    //    unwind, then `GatedPlan` acquires the gate cleanly (no deadlock!) and drops inner.
    let saw_held = Arc::new(AtomicBool::new(false));
    let unwound = catch_unwind(AssertUnwindSafe(|| {
        let _plan = super::GatedPlan::new(
            Some(&req),
            Some(CheckGateOnDrop {
                gate: Arc::clone(&gate),
                saw_held: Arc::clone(&saw_held),
            }),
        );
        {
            let _gp = req.gate_pass();
            assert!(gate.is_held());
            panic!("injected mid-step panic");
        }
    }));
    assert!(unwound.is_err());
    assert!(
        saw_held.load(Ordering::SeqCst),
        "panic-unwind teardown must hold StepGate"
    );
    assert!(!gate.is_held());
}

/// Cold-init `reclamp_ctx_to_live_room` shrinking `want_ctx` must trim `max_new` to the
/// reclamped window instead of raising a spurious `ContextOverflow` when the prompt fits, while
/// still returning `ContextOverflow` when the prompt itself exceeds the reclamped window.
#[test]
fn cold_init_reclamp_trims_reply_instead_of_spurious_context_overflow() {
    use infr_core::backend::{Backend, Bindings, Buffer, BufferUsage, Capabilities, Plan};
    use infr_core::graph::Graph;
    use infr_core::tensor::DType;
    use infr_testkit::gguf::{Fill, Meta, SyntheticModel, TensorSpec};

    struct RoomCpuBackend {
        inner: infr_cpu::CpuBackend,
        room: u64,
    }
    impl Backend for RoomCpuBackend {
        fn name(&self) -> &str {
            self.inner.name()
        }
        fn capabilities(&self) -> Capabilities {
            self.inner.capabilities()
        }
        fn alloc(&self, bytes: usize, usage: BufferUsage) -> infr_core::Result<Box<dyn Buffer>> {
            self.inner.alloc(bytes, usage)
        }
        fn upload(&self, dst: &dyn Buffer, src: &[u8]) -> infr_core::Result<()> {
            self.inner.upload(dst, src)
        }
        fn download(&self, src: &dyn Buffer, dst: &mut [u8]) -> infr_core::Result<()> {
            self.inner.download(src, dst)
        }
        fn compile(&self, graph: &Graph) -> infr_core::Result<Box<dyn Plan>> {
            self.inner.compile(graph)
        }
        fn execute(&self, plan: &dyn Plan, bindings: &Bindings) -> infr_core::Result<()> {
            self.inner.execute(plan, bindings)
        }
        fn sync(&self) -> infr_core::Result<()> {
            self.inner.sync()
        }
        fn device_alloc_room(&self) -> Option<u64> {
            Some(self.room)
        }
    }

    // Build a synthetic llama model with `context_length = 4096`.
    const NE: usize = 64;
    const NFF: usize = 128;
    const N_HEAD: usize = 2;
    const N_KV: usize = 2;
    const HD: usize = NE / N_HEAD;
    const VOCAB: usize = 32;
    let k = |key: &str| format!("llama.{key}");
    let u = |key: &str, v: usize| (k(key), Meta::U32(v as u32));
    let model = SyntheticModel {
        meta: vec![
            (
                "general.architecture".to_string(),
                Meta::Str("llama".to_string()),
            ),
            u("block_count", 1),
            u("context_length", 4096),
            u("embedding_length", NE),
            u("feed_forward_length", NFF),
            u("attention.head_count", N_HEAD),
            u("attention.head_count_kv", N_KV),
            u("rope.dimension_count", HD),
            (k("rope.freq_base"), Meta::F32(1.0e4)),
            (k("attention.layer_norm_rms_epsilon"), Meta::F32(1.0e-5)),
        ],
        tensors: vec![
            TensorSpec::new("token_embd.weight", vec![NE, VOCAB], Fill::Rand(1.0)),
            TensorSpec::new("output_norm.weight", vec![NE], Fill::Gain),
            TensorSpec::new("output.weight", vec![NE, VOCAB], Fill::Rand(0.5)),
            TensorSpec::new("blk.0.attn_norm.weight", vec![NE], Fill::Gain),
            TensorSpec::new("blk.0.ffn_norm.weight", vec![NE], Fill::Gain),
            TensorSpec::new(
                "blk.0.attn_q.weight",
                vec![NE, N_HEAD * HD],
                Fill::Rand(0.3),
            ),
            TensorSpec::new("blk.0.attn_k.weight", vec![NE, N_KV * HD], Fill::Rand(0.3)),
            TensorSpec::new("blk.0.attn_v.weight", vec![NE, N_KV * HD], Fill::Rand(0.3)),
            TensorSpec::new(
                "blk.0.attn_output.weight",
                vec![N_HEAD * HD, NE],
                Fill::Rand(0.3),
            ),
            TensorSpec::new("blk.0.ffn_gate.weight", vec![NE, NFF], Fill::Rand(0.3)),
            TensorSpec::new("blk.0.ffn_up.weight", vec![NE, NFF], Fill::Rand(0.3)),
            TensorSpec::new("blk.0.ffn_down.weight", vec![NFF, NE], Fill::Rand(0.3)),
        ],
    };
    let (g, cfg) = open_synthetic("cold-init-reclamp-trim", &model);
    let mut ec = EngineConfig::default();
    ec.device.ubatch = Some(64);
    let cpu = infr_cpu::CpuBackend::new();
    let align = crate::seam::KvAlign::of(&cpu);

    // Binary-search a live `room` that makes `kv_fit_ctx_in_budget` land between
    // `MIN_SESSION_CTX` (1024) and `want_ctx` (4096).
    let want_ctx = 4096usize;
    let target_ctx = 1536usize;
    let mut lo = 0u64;
    let mut hi = 512 * 1024 * 1024u64;
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        let fit =
            crate::seam::kv_fit_ctx_in_budget(&cfg, &ec, mid, &[64], align, DType::F16, DType::F16)
                .unwrap_or(0);
        if fit < target_ctx {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    let room = crate::seam::POST_KV_DEVICE_RESERVE + lo;
    let be = RoomCpuBackend { inner: cpu, room };
    let live =
        crate::seam::reclamp_ctx_to_live_room(&be, &cfg, &ec, want_ctx, DType::F16, DType::F16)
            .expect("reclamp succeeds");
    assert!(
        live.ctx >= crate::seam::MIN_SESSION_CTX && live.ctx < want_ctx,
        "expected reclamped ctx in [MIN_SESSION_CTX, want_ctx), got {}",
        live.ctx
    );

    // 1. Prompt fits inside `live.ctx`, while `max_new` exceeds `live.ctx` (the pre-clamp
    //    caller computed `budget` against `want_ctx = 4096`). Cold init must trim `max_new`
    //    to `live.ctx` instead of throwing a spurious `ContextOverflow`.
    let embd = std::sync::OnceLock::new();
    let mut state = None;
    // Use a prompt of length `live.ctx - 3` so the trimmed reply is at most 2 tokens (fast on CPU!).
    let prompt: Vec<u32> = (0..(live.ctx - 3)).map(|i| (i % 16) as u32).collect();
    let pre_clamp_budget = crate::seam::model::reply_budget(500, want_ctx, prompt.len());
    assert!(
        prompt.len() + pre_clamp_budget + 1 > live.ctx,
        "pre-clamp budget must exceed live.ctx to exercise the bug"
    );
    let (ids, _stats) = super::generate_dense_backend(
        &be,
        &crate::seam::cpu_upload_bind(&be.inner),
        &g,
        &cfg,
        &ec,
        TokenEmbd::new(&embd, &g, &cfg),
        None,
        &prompt,
        pre_clamp_budget,
        |_| {},
        &mut state,
        want_ctx,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
    )
    .expect("cold-init reclamp must trim max_new, not raise spurious ContextOverflow");
    let kv = state.as_ref().expect("slot initialized");
    assert_eq!(kv.max_ctx(), live.ctx);
    assert!(
        ids.len() <= crate::seam::model::reply_budget(pre_clamp_budget, live.ctx, prompt.len()),
        "generated {} tokens past trimmed budget",
        ids.len()
    );

    // 2. Prompt that itself exceeds `live.ctx` still returns `ContextOverflow` AND leaves
    //    `state` initialized at `live.ctx` so callers can refresh `session.max_ctx`.
    let mut state2 = None;
    let too_long: Vec<u32> = (0..live.ctx).map(|i| (i % 16) as u32).collect();
    let err = super::generate_dense_backend(
        &be,
        &crate::seam::cpu_upload_bind(&be.inner),
        &g,
        &cfg,
        &ec,
        TokenEmbd::new(&embd, &g, &cfg),
        None,
        &too_long,
        10,
        |_| {},
        &mut state2,
        want_ctx,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
    )
    .expect_err("prompt filling live.ctx must still overflow");
    assert!(
        err.downcast_ref::<crate::ContextOverflow>().is_some(),
        "{err:#}"
    );
    assert_eq!(
        state2.as_ref().expect("cold init stored SeamKv").max_ctx(),
        live.ctx
    );
}

/// Grammar-constrained decode must push logprobs for every emitted token when the request asks
/// for them — both freely sampled constrained tokens (matching log-softmax over the masked
/// distribution) and deterministically forced fast-forward tokens (logprob 0.0).
#[test]
fn grammar_constrained_decode_emits_logprobs() {
    use infr_testkit::gguf::{Fill, Meta, SyntheticModel, TensorSpec};
    use llguidance::api::TopLevelGrammar;

    let tok = crate::grammar::tests_support::byte_tokenizer();
    let vocab = tok.get_vocab_size(true);
    let id = |s: &str| tok.token_to_id(s).expect("single-byte token");
    let (a, b, eos) = (id("a"), id("b"), id("z"));

    const NE: usize = 32;
    const NFF: usize = 64;
    const N_HEAD: usize = 2;
    const N_KV: usize = 2;
    const HD: usize = NE / N_HEAD;
    let k = |key: &str| format!("llama.{key}");
    let u = |key: &str, v: usize| (k(key), Meta::U32(v as u32));
    let model = SyntheticModel {
        meta: vec![
            ("general.architecture".into(), Meta::Str("llama".into())),
            u("block_count", 1),
            u("context_length", 64),
            u("embedding_length", NE),
            u("feed_forward_length", NFF),
            u("attention.head_count", N_HEAD),
            u("attention.head_count_kv", N_KV),
            u("rope.dimension_count", HD),
            (k("rope.freq_base"), Meta::F32(1.0e4)),
            (k("attention.layer_norm_rms_epsilon"), Meta::F32(1.0e-5)),
            ("tokenizer.ggml.eos_token_id".into(), Meta::U32(eos)),
        ],
        tensors: vec![
            TensorSpec::new("token_embd.weight", vec![NE, vocab], Fill::Rand(1.0)),
            TensorSpec::new("output_norm.weight", vec![NE], Fill::Gain),
            TensorSpec::new("output.weight", vec![NE, vocab], Fill::Rand(0.5)),
            TensorSpec::new("blk.0.attn_norm.weight", vec![NE], Fill::Gain),
            TensorSpec::new("blk.0.ffn_norm.weight", vec![NE], Fill::Gain),
            TensorSpec::new(
                "blk.0.attn_q.weight",
                vec![NE, N_HEAD * HD],
                Fill::Rand(0.3),
            ),
            TensorSpec::new("blk.0.attn_k.weight", vec![NE, N_KV * HD], Fill::Rand(0.3)),
            TensorSpec::new("blk.0.attn_v.weight", vec![NE, N_KV * HD], Fill::Rand(0.3)),
            TensorSpec::new(
                "blk.0.attn_output.weight",
                vec![N_HEAD * HD, NE],
                Fill::Rand(0.3),
            ),
            TensorSpec::new("blk.0.ffn_gate.weight", vec![NE, NFF], Fill::Rand(0.3)),
            TensorSpec::new("blk.0.ffn_up.weight", vec![NE, NFF], Fill::Rand(0.3)),
            TensorSpec::new("blk.0.ffn_down.weight", vec![NFF, NE], Fill::Rand(0.3)),
        ],
    };
    let (g, cfg) = open_synthetic("grammar-logprobs", &model);
    let ec = EngineConfig::default();
    let cpu = infr_cpu::CpuBackend::new();
    let embd = std::sync::OnceLock::new();

    // 1. Sampled constrained decode (non-canonical env, choice between "a" and "b").
    let env = crate::grammar::build_tok_env(&tok, vocab, &[eos]).expect("tok env");
    let grammar = TopLevelGrammar::from_lark(
        "start: (\"a\" | \"b\") (\"a\" | \"b\") (\"a\" | \"b\")".to_string(),
    );
    let mut constraint = crate::grammar::Constraint::new(env, grammar).expect("constraint");
    let req = crate::sampling::RequestCtx::new(crate::sampling::RequestSampling {
        temp: Some(0.0),
        logprobs: Some(2),
        ..Default::default()
    });
    let mut state = None;
    let mut streamed_lps = Vec::new();
    let (ids, _stats) = super::generate_dense_backend(
        &cpu,
        &crate::seam::cpu_upload_bind(&cpu),
        &g,
        &cfg,
        &ec,
        TokenEmbd::new(&embd, &g, &cfg),
        None,
        &[a],
        8,
        |_| {
            streamed_lps.extend(req.take_logprobs());
        },
        &mut state,
        64,
        Some(&mut constraint),
        None,
        None,
        None,
        None,
        None,
        Some(&req),
    )
    .expect("constrained decode with logprobs");
    assert_eq!(ids.len(), 3, "grammar emits exactly 3 tokens: {ids:?}");
    assert_eq!(
        streamed_lps.len(),
        ids.len(),
        "every emitted constrained token must queue a logprob before on_token"
    );
    for (&tok_id, lp) in ids.iter().zip(&streamed_lps) {
        assert!(tok_id == a || tok_id == b, "unexpected token {tok_id}");
        assert_eq!(lp.token, tok_id);
        assert!(
            lp.logprob.is_finite() && lp.logprob <= 0.0,
            "invalid logprob {} for token {tok_id}",
            lp.logprob
        );
        assert_eq!(lp.top.len(), 2);
        assert_eq!(
            lp.top[0].token, tok_id,
            "greedy choice must be top-1 in constrained logprobs"
        );
        assert!(
            (lp.top[0].logprob - lp.logprob).abs() < 1e-6,
            "top-1 logprob {} != chosen {}",
            lp.top[0].logprob,
            lp.logprob
        );
        // Only `a` and `b` are allowed, so the two top probabilities must sum to ~1.
        let prob_sum = lp.top[0].logprob.exp() + lp.top[1].logprob.exp();
        assert!(
            (prob_sum - 1.0).abs() < 1e-4,
            "constrained probabilities should normalize over {{a, b}}, got sum {prob_sum}"
        );
    }

    // 2. Forced fast-forward constrained decode (canonical env + fixed literal): each forced
    //    token receives certainty (logprob 0.0) before on_token runs.
    let json = tok.to_string(false).expect("serialize tokenizer");
    let mut bt = toktrie_hf_tokenizers::ByteTokenizer::from_json_bytes(json.as_bytes())
        .expect("byte tokenizer");
    bt.set_eos_tokens(&[eos]);
    let canon_env: llguidance::toktrie::TokEnv = std::sync::Arc::new(
        toktrie_hf_tokenizers::ByteTokenizerEnv::new(bt, Some(vocab)).expect("canonical env"),
    );
    let mut forced_cst = crate::grammar::Constraint::new(
        canon_env,
        TopLevelGrammar::from_lark("start: \"ab\"".to_string()),
    )
    .expect("forced constraint");
    let req2 = crate::sampling::RequestCtx::new(crate::sampling::RequestSampling {
        temp: Some(0.0),
        logprobs: Some(2),
        ..Default::default()
    });
    let mut state2 = None;
    let mut forced_lps = Vec::new();
    let (forced_ids, _stats) = super::generate_dense_backend(
        &cpu,
        &crate::seam::cpu_upload_bind(&cpu),
        &g,
        &cfg,
        &ec,
        TokenEmbd::new(&embd, &g, &cfg),
        None,
        &[a],
        8,
        |_| {
            forced_lps.extend(req2.take_logprobs());
        },
        &mut state2,
        64,
        Some(&mut forced_cst),
        None,
        None,
        None,
        None,
        None,
        Some(&req2),
    )
    .expect("forced constrained decode with logprobs");
    assert_eq!(forced_ids, [a, b]);
    assert_eq!(forced_lps.len(), 2);
    for (&tok_id, lp) in forced_ids.iter().zip(&forced_lps) {
        assert_eq!(lp.token, tok_id);
        assert_eq!(lp.logprob, 0.0);
        assert_eq!(lp.top.len(), 1);
        assert_eq!(lp.top[0].token, tok_id);
        assert_eq!(lp.top[0].logprob, 0.0);
    }
}

#[test]
fn permute_neox_rows_rejects_invalid_rope_dim_and_size() {
    let src = vec![0u8; 2 * 4 * 4]; // 2 heads, hd = 4, row_b = 4
    assert!(super::permute_neox_rows(&src, 2, 4, 4, 4).is_ok());
    let err = super::permute_neox_rows(&src, 2, 4, 6, 4)
        .expect_err("rd > hd must fail")
        .to_string();
    assert!(err.contains("exceeds head_dim"), "{err}");
    let err = super::permute_neox_rows(&src, 2, 4, 3, 4)
        .expect_err("odd rd must fail")
        .to_string();
    assert!(err.contains("must be even"), "{err}");
    let err = super::permute_neox_rows(&src[..12], 2, 4, 4, 4)
        .expect_err("short buffer must fail")
        .to_string();
    assert!(err.contains("source buffer"), "{err}");
}

/// Plan 23 S5i: real MoE graph emission across architectures (`qwen3moe`, `ernie4_5-moe`,
/// `llama4`) emits `Op::MoeFfn` and (under a `RouteTap`) `Op::MoeRoute` for every routed
/// layer's `ffn_gate_inp.weight`, classifies `Op::MoeRoute` as `OpRole::Router` and
/// `Op::MoeFfn` as `OpRole::Linear`, and never emits a bare `Op::Linear` over any router
/// weight tensor.
#[test]
fn moe_graph_emission_classifies_router_ops_across_architectures() {
    use infr_core::backend::{Backend, Bindings, Buffer, BufferUsage, Capabilities, Plan};
    use infr_core::graph::{Graph, Op};
    use infr_core::precision::{classify, OpRole};
    use infr_testkit::gguf::{Fill, Meta, SyntheticModel, TensorSpec};

    struct SpyCpu {
        inner: infr_cpu::CpuBackend,
        graphs: std::sync::Mutex<Vec<Graph>>,
    }
    impl Backend for SpyCpu {
        fn name(&self) -> &str {
            self.inner.name()
        }
        fn capabilities(&self) -> Capabilities {
            self.inner.capabilities()
        }
        fn alloc(&self, bytes: usize, usage: BufferUsage) -> infr_core::Result<Box<dyn Buffer>> {
            self.inner.alloc(bytes, usage)
        }
        fn upload(&self, dst: &dyn Buffer, src: &[u8]) -> infr_core::Result<()> {
            self.inner.upload(dst, src)
        }
        fn download(&self, src: &dyn Buffer, dst: &mut [u8]) -> infr_core::Result<()> {
            self.inner.download(src, dst)
        }
        fn compile(&self, graph: &Graph) -> infr_core::Result<Box<dyn Plan>> {
            self.graphs.lock().unwrap().push(graph.clone());
            self.inner.compile(graph)
        }
        fn execute(&self, plan: &dyn Plan, bindings: &Bindings) -> infr_core::Result<()> {
            self.inner.execute(plan, bindings)
        }
        fn sync(&self) -> infr_core::Result<()> {
            self.inner.sync()
        }
    }

    const NE: usize = 64;
    const NFF: usize = 64;
    const N_HEAD: usize = 2;
    const N_KV: usize = 2;
    const HD: usize = NE / N_HEAD;
    const VOCAB: usize = 32;
    const N_EXP: usize = 4;
    const N_USED: usize = 2;

    for (arch, has_qknorm, has_bias, has_shexp) in [
        ("qwen3moe", true, false, false),
        ("ernie4_5-moe", false, true, true),
        ("llama4", false, false, true),
    ] {
        let k = |key: &str| format!("{arch}.{key}");
        let u = |key: &str, v: usize| (k(key), Meta::U32(v as u32));
        let mut meta = vec![
            (
                "general.architecture".to_string(),
                Meta::Str(arch.to_string()),
            ),
            u("block_count", 1),
            u("context_length", 128),
            u("embedding_length", NE),
            u("feed_forward_length", NFF),
            u("attention.head_count", N_HEAD),
            u("attention.head_count_kv", N_KV),
            u("rope.dimension_count", HD),
            (k("rope.freq_base"), Meta::F32(1.0e4)),
            (k("attention.layer_norm_rms_epsilon"), Meta::F32(1.0e-5)),
            u("expert_count", N_EXP),
            u("expert_used_count", N_USED),
            u("expert_feed_forward_length", NFF),
        ];
        if has_shexp {
            meta.push(u("expert_shared_feed_forward_length", NFF));
        }
        if arch == "ernie4_5-moe" {
            meta.push(u("leading_dense_block_count", 0));
            meta.push(u("interleave_moe_layer_step", 1));
        } else if arch == "llama4" {
            meta.push(u("interleave_moe_layer_step", 1));
        }
        let mut tensors = vec![
            TensorSpec::new("token_embd.weight", vec![NE, VOCAB], Fill::Rand(0.5)),
            TensorSpec::new("output_norm.weight", vec![NE], Fill::Gain),
            TensorSpec::new("output.weight", vec![NE, VOCAB], Fill::Rand(0.5)),
            TensorSpec::new("blk.0.attn_norm.weight", vec![NE], Fill::Gain),
            TensorSpec::new("blk.0.ffn_norm.weight", vec![NE], Fill::Gain),
            TensorSpec::new(
                "blk.0.attn_q.weight",
                vec![NE, N_HEAD * HD],
                Fill::Rand(0.3),
            ),
            TensorSpec::new("blk.0.attn_k.weight", vec![NE, N_KV * HD], Fill::Rand(0.3)),
            TensorSpec::new("blk.0.attn_v.weight", vec![NE, N_KV * HD], Fill::Rand(0.3)),
            TensorSpec::new(
                "blk.0.attn_output.weight",
                vec![N_HEAD * HD, NE],
                Fill::Rand(0.3),
            ),
            TensorSpec::new(
                "blk.0.ffn_gate_inp.weight",
                vec![NE, N_EXP],
                Fill::Rand(0.3),
            ),
            TensorSpec::new(
                "blk.0.ffn_gate_exps.weight",
                vec![NE, NFF, N_EXP],
                Fill::Rand(0.2),
            ),
            TensorSpec::new(
                "blk.0.ffn_up_exps.weight",
                vec![NE, NFF, N_EXP],
                Fill::Rand(0.2),
            ),
            TensorSpec::new(
                "blk.0.ffn_down_exps.weight",
                vec![NFF, NE, N_EXP],
                Fill::Rand(0.2),
            ),
        ];
        if has_qknorm {
            tensors.push(TensorSpec::new(
                "blk.0.attn_q_norm.weight",
                vec![HD],
                Fill::Gain,
            ));
            tensors.push(TensorSpec::new(
                "blk.0.attn_k_norm.weight",
                vec![HD],
                Fill::Gain,
            ));
        }
        if has_bias {
            tensors.push(TensorSpec::new(
                "blk.0.exp_probs_b.bias",
                vec![N_EXP],
                Fill::Rand(0.1),
            ));
        }
        if has_shexp {
            tensors.push(TensorSpec::new(
                "blk.0.ffn_gate_shexp.weight",
                vec![NE, NFF],
                Fill::Rand(0.2),
            ));
            tensors.push(TensorSpec::new(
                "blk.0.ffn_up_shexp.weight",
                vec![NE, NFF],
                Fill::Rand(0.2),
            ));
            tensors.push(TensorSpec::new(
                "blk.0.ffn_down_shexp.weight",
                vec![NFF, NE],
                Fill::Rand(0.2),
            ));
        }

        let model = SyntheticModel { meta, tensors };
        let (g, cfg) = open_synthetic(&format!("moe-router-role-{arch}"), &model);
        let spy = SpyCpu {
            inner: infr_cpu::CpuBackend::new(),
            graphs: std::sync::Mutex::new(Vec::new()),
        };
        let ec = EngineConfig::default();
        let embd = std::sync::OnceLock::new();
        let mut state = None;
        let mut tap = crate::seam::routing::RouteTap {
            forced: None,
            scores: false,
            taken: Vec::new(),
        };
        super::generate_dense_backend_bound(
            None,
            &spy,
            &crate::seam::cpu_upload_bind(&spy.inner),
            &g,
            &cfg,
            &ec,
            TokenEmbd::new(&embd, &g, &cfg),
            None,
            &[1, 2],
            1,
            |_| {},
            &mut state,
            64,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            Some(&mut tap),
        )
        .unwrap_or_else(|e| panic!("{arch}: {e:#}"));

        let graphs = spy.graphs.lock().unwrap();
        assert!(!graphs.is_empty(), "{arch}: no graph compiled");
        let mut saw_route = false;
        let mut saw_ffn = false;
        for graph in graphs.iter() {
            let mut router_weights = Vec::new();
            for op in &graph.ops {
                match op {
                    Op::MoeRoute { router, .. } => {
                        saw_route = true;
                        router_weights.push(*router);
                        assert_eq!(
                            classify(graph, op),
                            Some((OpRole::Router, "MoeRoute", [None, None])),
                            "{arch}: MoeRoute must classify as OpRole::Router"
                        );
                    }
                    Op::MoeFfn { router, .. } => {
                        saw_ffn = true;
                        router_weights.push(*router);
                        assert_eq!(
                            classify(graph, op),
                            Some((OpRole::Linear, "MoeFfn", [None, None])),
                            "{arch}: MoeFfn must classify as OpRole::Linear"
                        );
                    }
                    _ => {}
                }
            }
            for op in &graph.ops {
                if let Op::Linear { weight, .. } = op {
                    assert!(
                        !router_weights.contains(weight),
                        "{arch}: bare Op::Linear must never reference router weight {weight:?}"
                    );
                }
            }
        }
        assert!(saw_route && saw_ffn, "{arch}: expected MoeRoute and MoeFfn");
    }
}
