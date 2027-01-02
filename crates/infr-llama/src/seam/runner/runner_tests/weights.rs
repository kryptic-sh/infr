//! The weights a model uploads and declares: shapes, fused and permuted projections, norms,
//! the Hadamard fold and the router ops.
use super::harness::{
    Q35_D_INNER, Q35_DT_RANK, Q35_N_GROUP, Q35_NE, Q35_VOCAB, fresh_logits, lfm3_gguf, llama_gguf,
    open_synthetic, qwen35_gguf, qwen35_gguf_heads,
};
use super::{Config, EngineConfig, Gguf};
use crate::seam::TokenEmbd;
use infr_testkit::gguf::{Fill, Meta, SyntheticModel, TempGguf, TensorSpec};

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

#[test]
fn a_nan_logit_makes_the_largest_difference_nan() {
    let want = [1.0f32, -2.0, 3.0];
    assert_eq!(max_abs_diff(&want, &want), 0.0);
    for got in infr_testkit::nan_plants(&want) {
        assert!(max_abs_diff(&got, &want).is_nan(), "{got:?}");
        assert!(max_abs_diff(&want, &got).is_nan(), "{got:?}");
    }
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
/// `docs/models/bonsai.md`.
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
#[cfg(vulkan_backend)]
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
    // The CPU reference runs before the Vulkan backend's placement scope, which refuses it.
    let cases = [&[3u32][..], &[3, 1, 4, 1, 5, 9, 2, 6]].map(|prompt| {
        let bind = crate::seam::cpu_upload_bind(&cpu);
        (prompt, fresh_logits(&cpu, &bind, &g, &cfg, &ec, prompt))
    });
    let _scope = crate::seam::enter_backend_scope(&vk);
    let bind =
        crate::seam::vulkan_moe_binder(&vk, &g, &cfg, &ec, true, 64).expect("vulkan weight binder");
    for (prompt, want) in cases {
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
        super::ForwardJob::default(),
    )
    .expect_err("mis-shaped token_embd must be refused on CPU untied load")
    .to_string();
    assert!(
        err.contains("weight token_embd.weight has shape") && err.contains("metadata implies"),
        "{err}"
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
        "blk.0.post_attention_norm",
        "blk.0.post_ffw_norm",
        "blk.0.ssm_dt_norm",
        "blk.0.ssm_b_norm",
        "blk.0.ssm_c_norm",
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

/// A one-layer `llama` (or `llama4`) model, every tensor f32, with `rope_freqs.weight` set to
/// `rope_freqs` when given. The llama4 variant routes four experts but interleaves them every
/// second layer, so its only layer is a dense ROPE layer (`no_rope_layer_step` 4 makes layer 3
/// the first NoPE one) and needs no expert banks.
/// `crate::seam::weight_upload_units` groups a layer's q/k/v projections, and its gate/up
/// projections, into one unit each exactly where the runner uploads them concatenated, and
/// leaves every tensor its own unit where it does not. The synthetic llama's q/k/v are made
/// q8_0 so the q/k/v concatenation applies at all (it needs a native quantized dtype); neither
/// cached GPU model takes either concatenation.
#[cfg(vulkan_backend)]
#[test]
fn weight_upload_units_follow_the_runner_concatenations() {
    use infr_core::WeightSource;
    let mut model = llama_gguf("llama", None);
    for t in &mut model.tensors {
        if t.name == "token_embd.weight"
            || ["attn_q", "attn_k", "attn_v"]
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
        crate::weights::tensor_resident_bytes(t.dtype, t.shape.iter().product(), t.nbytes, false)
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
        super::ForwardJob::default(),
    )
    .expect_err("a 3-element rope_freqs on a 16-wide rope must be refused");
    assert_eq!(
        err.to_string(),
        "rope_freqs.weight has 3 elements; rope.dimension_count 16 needs 8"
    );
}

/// `rope_freqs.weight` holds half the attention head dimension on gemma4 and LFM3, and half
/// `rope.dimension_count` on llama: shorter and longer are refused. Each file here rotates a part
/// narrower than its head, so the two sizes differ.
#[test]
fn a_frequency_table_is_held_to_the_size_its_family_gives_it() {
    let be = infr_cpu::CpuBackend::new();
    let derive = |arch: &str, gemma4: bool, len: usize| {
        let mut model = if arch == "lfm3" {
            let mut m = lfm3_gguf();
            m.meta
                .push(("lfm3.rope.dimension_count".into(), Meta::U32(4)));
            m.tensors.retain(|t| t.name != "rope_freqs.weight");
            m
        } else {
            llama_gguf(arch, None)
        };
        for (key, value) in &mut model.meta {
            if key == "llama.rope.dimension_count" {
                *value = Meta::U32(8);
            }
        }
        model.tensors.push(TensorSpec::new(
            "rope_freqs.weight".to_string(),
            vec![len],
            Fill::Exact(vec![1.0; len]),
        ));
        let (g, mut cfg) = open_synthetic(&format!("ff-{arch}-{gemma4}-{len}"), &model);
        cfg.gemma4 = gemma4;
        crate::seam::runner::session_init::session_stable(&be, &g, &cfg, &EngineConfig::default())
            .map(|stable| stable.rope_freqs.map(|ff| ff.len()))
            .map_err(|e| e.to_string())
    };
    // (file, loaded as gemma4, what sizes the table, that dimension, the length it needs)
    for (arch, gemma4, sized_by, dim, needs) in [
        ("lfm3", false, "attention head dimension", 8, 4),
        ("llama", true, "attention head dimension", 16, 8),
        ("llama", false, "rope.dimension_count", 8, 4),
    ] {
        assert_eq!(derive(arch, gemma4, needs), Ok(Some(needs)));
        for len in [needs - 1, needs + 1] {
            assert_eq!(
                derive(arch, gemma4, len),
                Err(format!(
                    "rope_freqs.weight has {len} elements; {sized_by} {dim} needs {needs}"
                ))
            );
        }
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

/// The CPU backend, reporting `combined_gu` as told and keeping every graph it compiled.
struct CombinedGuSpy {
    inner: infr_cpu::CpuBackend,
    combined_gu: bool,
    graphs: std::sync::Mutex<Vec<infr_core::graph::Graph>>,
}
impl infr_core::backend::Backend for CombinedGuSpy {
    fn name(&self) -> &str {
        self.inner.name()
    }
    fn eb_sample_stats(&self) -> bool {
        self.inner.eb_sample_stats()
    }
    fn capabilities(&self) -> infr_core::backend::Capabilities {
        let mut caps = self.inner.capabilities();
        caps.combined_gu = self.combined_gu;
        caps
    }
    fn memory(&self) -> Option<&dyn infr_core::backend::DeviceMemory> {
        None
    }
    fn alloc(
        &self,
        bytes: usize,
        usage: infr_core::backend::BufferUsage,
    ) -> infr_core::Result<Box<dyn infr_core::backend::Buffer>> {
        self.inner.alloc(bytes, usage)
    }
    fn upload(&self, dst: &dyn infr_core::backend::Buffer, src: &[u8]) -> infr_core::Result<()> {
        self.inner.upload(dst, src)
    }
    fn download(
        &self,
        src: &dyn infr_core::backend::Buffer,
        dst: &mut [u8],
    ) -> infr_core::Result<()> {
        self.inner.download(src, dst)
    }
    fn compile(
        &self,
        graph: &infr_core::graph::Graph,
    ) -> infr_core::Result<Box<dyn infr_core::backend::Plan>> {
        self.graphs.lock().unwrap().push(graph.clone());
        self.inner.compile(graph)
    }
    fn execute(
        &self,
        plan: &dyn infr_core::backend::Plan,
        bindings: &infr_core::backend::Bindings,
    ) -> infr_core::Result<()> {
        self.inner.execute(plan, bindings)
    }
    fn sync(&self) -> infr_core::Result<()> {
        self.inner.sync()
    }
}

/// Shared-expert gate/up on a MoE layer: the fused decision concatenates
/// `ffn_gate_shexp.weight` + `ffn_up_shexp.weight` into one `[2*sff, ne]` upload read by a single
/// wide `Op::Linear` + `Op::GatedActFused`; the split form keeps two narrow uploads/Linears +
/// `Op::GatedAct`. The fused and split graphs produce the same logits, and a gate/up dtype
/// mismatch refuses the fusion.
#[test]
fn shared_expert_gate_up_fuses_into_one_weight_and_linear() {
    use infr_core::graph::Op;
    use infr_core::tensor::DType;

    const SFF: usize = 48;
    let model = || {
        let mut m = llama_gguf("llama4", None);
        for (k, v) in &mut m.meta {
            match k.as_str() {
                "llama4.interleave_moe_layer_step" => *v = Meta::U32(1),
                "llama4.expert_feed_forward_length" | "llama4.feed_forward_length" => {
                    *v = Meta::U32(SFF as u32)
                }
                _ => {}
            }
        }
        m.tensors.retain(|t| {
            !matches!(
                t.name.as_str(),
                "blk.0.ffn_gate.weight" | "blk.0.ffn_up.weight" | "blk.0.ffn_down.weight"
            )
        });
        let t = |name: &str, shape: Vec<usize>, amp: f32| {
            TensorSpec::new(format!("blk.0.{name}"), shape, Fill::Rand(amp))
        };
        m.tensors.extend([
            t("ffn_gate_inp.weight", vec![Q35_NE, 4], 0.3),
            t("ffn_gate_exps.weight", vec![Q35_NE, SFF, 4], 0.2),
            t("ffn_up_exps.weight", vec![Q35_NE, SFF, 4], 0.2),
            t("ffn_down_exps.weight", vec![SFF, Q35_NE, 4], 0.1),
            t("ffn_gate_shexp.weight", vec![Q35_NE, SFF], 0.2),
            t("ffn_up_shexp.weight", vec![Q35_NE, SFF], 0.2),
            t("ffn_down_shexp.weight", vec![SFF, Q35_NE], 0.1),
        ]);
        m
    };

    let mut mismatch = model();
    for t in &mut mismatch.tensors {
        if t.name == "blk.0.ffn_up_shexp.weight" {
            t.fill = Fill::Quant(DType::Q8_0);
        }
    }
    let (gm, cfgm) = open_synthetic("shexp-wgu-mismatch", &mismatch);
    assert!(cfgm.shexp_ff > 0);
    assert!(
        !super::shexp_wgu_decision(true, &gm, &cfgm),
        "gate/up dtype mismatch must refuse the fused upload"
    );

    let mut logits_by_case = Vec::new();
    for combined_gu in [false, true] {
        let (g, cfg) = open_synthetic(&format!("shexp-wgu-{combined_gu}"), &model());
        assert_eq!(cfg.shexp_ff, SFF);
        assert_eq!(cfg.n_ff, SFF);
        assert!(cfg.moe.is_some() && cfg.is_moe_layer(0));
        assert!(!super::fuse_gu_decision(true, &g, &cfg));
        assert_eq!(
            super::shexp_wgu_decision(combined_gu, &g, &cfg),
            combined_gu
        );
        assert!(!super::shexp_wgu_decision(false, &g, &cfg));

        let spy = CombinedGuSpy {
            inner: infr_cpu::CpuBackend::new(),
            combined_gu,
            graphs: std::sync::Mutex::new(Vec::new()),
        };
        let seen = std::sync::Mutex::new(Vec::new());
        let inner_bind = crate::seam::cpu_upload_bind(&spy.inner);
        let bind = |name: &str, tb: crate::seam::WBytes, dt: DType, numel: usize| {
            seen.lock().unwrap().push((name.to_string(), dt, numel));
            inner_bind(name, tb, dt, numel)
        };
        let ec = EngineConfig::default();
        let embd = std::sync::OnceLock::new();
        let mut state = None;
        let mut logits = Vec::new();
        super::generate_dense_backend_bound(
            &spy,
            &bind,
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
            super::ForwardJob {
                logits_out: Some(&mut logits),
                ..Default::default()
            },
        )
        .unwrap_or_else(|e| panic!("combined_gu={combined_gu}: {e:#}"));
        logits_by_case.push(logits);

        let seen = seen.lock().unwrap();
        let call = |n: &str| {
            seen.iter()
                .find(|(name, _, _)| name == n)
                .map(|(_, dt, numel)| (*dt, *numel))
        };
        let gate = call("blk.0.ffn_gate_shexp.weight");
        let up = call("blk.0.ffn_up_shexp.weight");
        let down = call("blk.0.ffn_down_shexp.weight");
        if combined_gu {
            assert_eq!(gate, Some((DType::F32, 2 * SFF * Q35_NE)));
            assert_eq!(up, None, "up is part of the fused wgu upload");
        } else {
            assert_eq!(gate, Some((DType::F32, SFF * Q35_NE)));
            assert_eq!(up, Some((DType::F32, SFF * Q35_NE)));
        }
        assert_eq!(down, Some((DType::F32, SFF * Q35_NE)));

        let graphs = spy.graphs.lock().unwrap();
        assert!(
            !graphs.is_empty(),
            "combined_gu={combined_gu}: no graph built"
        );
        for graph in graphs.iter() {
            let gated_fused = graph
                .ops
                .iter()
                .filter(|op| matches!(op, Op::GatedActFused { nff, .. } if *nff == SFF as u32))
                .count();
            let gated = graph
                .ops
                .iter()
                .filter(|op| matches!(op, Op::GatedAct { nff, .. } if *nff == SFF as u32))
                .count();
            if combined_gu {
                let wide: Vec<_> = graph
                    .ops
                    .iter()
                    .filter_map(|op| match op {
                        Op::Linear {
                            in_f, out_f, dst, ..
                        } if *in_f == Q35_NE as u32 && *out_f == (2 * SFF) as u32 => Some(*dst),
                        _ => None,
                    })
                    .collect();
                assert_eq!(wide.len(), 1, "one wide shared-expert Linear per graph");
                assert_eq!(gated_fused, 1, "one GatedActFused per graph");
                assert_eq!(gated, 0, "no split GatedAct for the fused shared expert");
                assert!(
                    graph.ops.iter().any(|op| matches!(
                        op,
                        Op::GatedActFused { gu, nff, .. }
                            if *gu == wide[0] && *nff == SFF as u32
                    )),
                    "GatedActFused must read the wide Linear's buffer"
                );
            } else {
                let narrow = graph
                    .ops
                    .iter()
                    .filter(|op| {
                        matches!(
                            op,
                            Op::Linear { in_f, out_f, .. }
                                if *in_f == Q35_NE as u32 && *out_f == SFF as u32
                        )
                    })
                    .count();
                assert_eq!(narrow, 2, "split shared expert keeps two narrow Linears");
                assert_eq!(gated_fused, 0);
                assert_eq!(gated, 1);
            }
        }
    }
    assert_eq!(logits_by_case[0].len(), logits_by_case[1].len());
    let diff = max_abs_diff(&logits_by_case[0], &logits_by_case[1]);
    assert!(
        diff < 1e-5,
        "fused shared expert moved the logits by {diff}"
    );
}

/// A gated `jina-bert-v2` layer with one dtype and no bias on its gate and up projections, which
/// is what the fused upload is chosen for, though this model declares the two apart.
fn jina_v2_gated_unbiased() -> SyntheticModel {
    const N_FF: usize = 48;
    let arch = "jina-bert-v2";
    let u = |key: &str, v: usize| (format!("{arch}.{key}"), Meta::U32(v as u32));
    let mut meta = vec![
        ("general.architecture".to_string(), Meta::Str(arch.into())),
        u("block_count", 1),
        u("context_length", 64),
        u("embedding_length", Q35_NE),
        u("attention.head_count", 4),
        u("feed_forward_length", N_FF),
        u("pooling_type", 1),
        (
            format!("{arch}.attention.layer_norm_epsilon"),
            Meta::F32(1e-12),
        ),
        (format!("{arch}.attention.causal"), Meta::Bool(false)),
    ];
    meta.push(("tokenizer.ggml.token_type_count".to_string(), Meta::U32(2)));
    meta.push(("tokenizer.ggml.model".to_string(), Meta::Str("gpt2".into())));
    let t = |name: &str, shape: Vec<usize>| TensorSpec::new(name, shape, Fill::Rand(0.2));
    let blk = |name: &str, shape: Vec<usize>| {
        TensorSpec::new(format!("blk.0.{name}"), shape, Fill::Rand(0.2))
    };
    let tensors = vec![
        t("token_embd.weight", vec![Q35_NE, Q35_VOCAB]),
        t("token_types.weight", vec![Q35_NE, 2]),
        t("token_embd_norm.weight", vec![Q35_NE]),
        t("token_embd_norm.bias", vec![Q35_NE]),
        blk("attn_q.weight", vec![Q35_NE, Q35_NE]),
        blk("attn_k.weight", vec![Q35_NE, Q35_NE]),
        blk("attn_v.weight", vec![Q35_NE, Q35_NE]),
        blk("attn_output.weight", vec![Q35_NE, Q35_NE]),
        blk("attn_output.bias", vec![Q35_NE]),
        blk("attn_output_norm.weight", vec![Q35_NE]),
        blk("attn_output_norm.bias", vec![Q35_NE]),
        blk("ffn_gate.weight", vec![Q35_NE, N_FF]),
        blk("ffn_up.weight", vec![Q35_NE, N_FF]),
        blk("ffn_down.weight", vec![N_FF, Q35_NE]),
        blk("ffn_down.bias", vec![Q35_NE]),
        blk("layer_output_norm.weight", vec![Q35_NE]),
        blk("layer_output_norm.bias", vec![Q35_NE]),
    ];
    SyntheticModel { meta, tensors }
}

/// `jina-bert-v2` has no fused FFN, so a backend that takes combined gate+up weights embeds as
/// one that does not. Sharing the fused scratch between the two projections would overwrite the
/// gate with the up.
#[test]
fn a_gated_jina_v2_embeds_the_same_with_combined_gate_up() {
    let embed = |combined_gu: bool| {
        let (g, cfg) = open_synthetic(
            &format!("jina-v2-gu-{combined_gu}"),
            &jina_v2_gated_unbiased(),
        );
        let spy = CombinedGuSpy {
            inner: infr_cpu::CpuBackend::new(),
            combined_gu,
            graphs: std::sync::Mutex::new(Vec::new()),
        };
        let bind = crate::seam::cpu_upload_bind(&spy.inner);
        let ec = EngineConfig::default();
        let embd = std::sync::OnceLock::new();
        let mut out = Vec::new();
        super::generate_dense_backend_bound(
            &spy,
            &bind,
            &g,
            &cfg,
            &ec,
            TokenEmbd::new(&embd, &g, &cfg),
            None,
            &[1, 2, 3, 4],
            0,
            |_| {},
            &mut None,
            64,
            super::ForwardJob {
                embed: Some(crate::seam::EmbedTap {
                    pooling: cfg.effective_pooling_type(),
                    out: &mut out,
                }),
                ..Default::default()
            },
        )
        .unwrap_or_else(|e| panic!("combined_gu={combined_gu}: {e:#}"));
        assert_eq!(out.len(), Q35_NE);
        out
    };
    let diff = max_abs_diff(&embed(false), &embed(true));
    assert!(diff < 1e-6, "combined_gu moved the embedding by {diff}");
}

/// Real MoE graph emission across architectures (`qwen3moe`, `ernie4_5-moe`,
/// `llama4`) emits `Op::MoeFfn` and (under a `RouteTap`) `Op::MoeRoute` for every routed
/// layer's `ffn_gate_inp.weight`, classifies `Op::MoeRoute` as `OpRole::Router` and
/// `Op::MoeFfn` as `OpRole::Linear`, and never emits a bare `Op::Linear` over any router
/// weight tensor.
#[test]
fn moe_graph_emission_classifies_router_ops_across_architectures() {
    use infr_core::backend::{Backend, Bindings, Buffer, BufferUsage, Capabilities, Plan};
    use infr_core::graph::{Graph, Op};
    use infr_core::precision::{OpRole, classify};
    use infr_testkit::gguf::{Fill, Meta, SyntheticModel, TensorSpec};

    struct SpyCpu {
        inner: infr_cpu::CpuBackend,
        graphs: std::sync::Mutex<Vec<Graph>>,
    }
    impl Backend for SpyCpu {
        fn name(&self) -> &str {
            self.inner.name()
        }
        fn eb_sample_stats(&self) -> bool {
            self.inner.eb_sample_stats()
        }
        fn capabilities(&self) -> Capabilities {
            self.inner.capabilities()
        }
        fn memory(&self) -> Option<&dyn infr_core::backend::DeviceMemory> {
            None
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
            super::ForwardJob {
                route: Some(&mut tap),
                ..Default::default()
            },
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

// ── the upload and declare walks ──────────────────────────────────────────────────────────

/// Declare the weights of a model with no layers, whose walk takes the output norm and the
/// lm_head, over `uploaded` uploads.
fn declare_no_layers(uploaded: usize) {
    let c = Config::default();
    let wspecs = vec![(infr_core::tensor::DType::F32, 1); uploaded];
    let layout = crate::seam::weights::WeightLayout::default();
    let layers = 0..c.n_layer;
    let cx = super::super::weight_order::DeclareCtx {
        c: &c,
        wspecs: &wspecs,
        layout: &layout,
        layer_has_epb: &[],
        has_wv: &[],
        has_wk: &[],
        has_q_norm: &[],
        has_k_norm: &[],
        has_q_norm_b: &[],
        has_k_norm_b: &[],
        has_layer0_attn_norm: true,
        has_attn_norm_2: &[],
        has_attn_post_norm: &[],
        has_ffn_post_norm: &[],
        has_tok_embd: true,
        has_lm_head: true,
        has_tok_norm: false,
        has_ffn_gate: &[],
        has_fused_ffn_up: &[],
        has_sinks: &[],
        has_disk_wqkv: &[],
        has_attn_gate: &[],
        has_ssm_conv_bias: &[],
        has_ssm_norm: &[],
        has_attn_out_bias: &[],
        has_ffn_gate_bias: &[],
        has_ffn_up_bias: &[],
        has_ffn_down_bias: &[],
        has_latent_moe: &[],
        has_routed_norm: &[],
        has_ungated_exps: &[],
        has_type_embd: false,
        fuse_qkv: false,
        fuse_gu: false,
        shexp_wgu: false,
        gpu_embed: false,
        untied_lm: false,
        gpu_ple: false,
        gpu_sc: None,
        batch: 1,
    };
    super::super::weight_order::declare_weights(&mut infr_core::graph::Graph::new(), &cx, layers);
}

#[test]
#[should_panic(expected = "declare_weights: declared 2 weight handles, 3 uploaded")]
fn a_declare_walk_short_of_the_uploaded_weights_is_refused() {
    declare_no_layers(2);
    declare_no_layers(3);
}

#[test]
#[should_panic(expected = "declare_weights: the walk takes more than the 1 weights uploaded")]
fn a_declare_walk_past_the_uploaded_weights_is_refused() {
    declare_no_layers(1);
}

/// Minimal 1-layer `deepseek2` lite model with `attn_k_b.weight` in `kb_dt` and
/// `attn_v_b.weight` in `vb_dt` so the loader's MLA widening gate and `tensor_resident_bytes`
/// can be checked against the exact bytes uploaded to the backend.
pub(super) fn mla_lite_gguf(kb_dt: infr_core::DType, vb_dt: infr_core::DType) -> SyntheticModel {
    let (ne, nh, qk_nope, qk_rope, kv_lora, v_hd, nff, vocab) = (64, 4, 32, 16, 32, 32, 64, 16);
    let q_hd = qk_nope + qk_rope;
    SyntheticModel {
        meta: vec![
            ("general.architecture".into(), Meta::Str("deepseek2".into())),
            ("deepseek2.block_count".into(), Meta::U32(1)),
            ("deepseek2.embedding_length".into(), Meta::U32(ne as u32)),
            (
                "deepseek2.feed_forward_length".into(),
                Meta::U32(nff as u32),
            ),
            (
                "deepseek2.attention.head_count".into(),
                Meta::U32(nh as u32),
            ),
            (
                "deepseek2.attention.head_count_kv".into(),
                Meta::U32(nh as u32),
            ),
            (
                "deepseek2.attention.key_length_mla".into(),
                Meta::U32(q_hd as u32),
            ),
            (
                "deepseek2.attention.value_length_mla".into(),
                Meta::U32(v_hd as u32),
            ),
            (
                "deepseek2.attention.kv_lora_rank".into(),
                Meta::U32(kv_lora as u32),
            ),
            (
                "deepseek2.rope.dimension_count".into(),
                Meta::U32(qk_rope as u32),
            ),
            ("deepseek2.context_length".into(), Meta::U32(64)),
            ("deepseek2.leading_dense_block_count".into(), Meta::U32(1)),
            ("deepseek2.expert_count".into(), Meta::U32(2)),
            ("deepseek2.expert_used_count".into(), Meta::U32(1)),
            (
                "deepseek2.expert_feed_forward_length".into(),
                Meta::U32(nff as u32),
            ),
            (
                "deepseek2.attention.layer_norm_rms_epsilon".into(),
                Meta::F32(1e-5),
            ),
        ],
        tensors: vec![
            TensorSpec::new("token_embd.weight", vec![ne, vocab], Fill::Rand(0.1)),
            TensorSpec::new("output_norm.weight", vec![ne], Fill::Gain),
            TensorSpec::new("output.weight", vec![ne, vocab], Fill::Rand(0.1)),
            TensorSpec::new("blk.0.attn_norm.weight", vec![ne], Fill::Gain),
            TensorSpec::new("blk.0.attn_q.weight", vec![ne, nh * q_hd], Fill::Rand(0.1)),
            TensorSpec::new(
                "blk.0.attn_kv_a_mqa.weight",
                vec![ne, kv_lora + qk_rope],
                Fill::Rand(0.1),
            ),
            TensorSpec::new("blk.0.attn_kv_a_norm.weight", vec![kv_lora], Fill::Gain),
            TensorSpec::new(
                "blk.0.attn_k_b.weight",
                vec![qk_nope, kv_lora, nh],
                Fill::Quant(kb_dt),
            ),
            TensorSpec::new(
                "blk.0.attn_v_b.weight",
                vec![kv_lora, v_hd, nh],
                Fill::Quant(vb_dt),
            ),
            TensorSpec::new(
                "blk.0.attn_output.weight",
                vec![nh * v_hd, ne],
                Fill::Rand(0.1),
            ),
            TensorSpec::new("blk.0.ffn_norm.weight", vec![ne], Fill::Gain),
            TensorSpec::new("blk.0.ffn_gate.weight", vec![ne, nff], Fill::Rand(0.1)),
            TensorSpec::new("blk.0.ffn_up.weight", vec![ne, nff], Fill::Rand(0.1)),
            TensorSpec::new("blk.0.ffn_down.weight", vec![nff, ne], Fill::Rand(0.1)),
        ],
    }
}

/// Loader + pricing parity for MLA `attn_k_b`/`attn_v_b`:
/// - when the backend refuses native `Q8_0` (`single` route), the loader widens both to `F32` and
///   `tensor_resident_bytes` / `weight_footprint_for_backend` price the exact `numel * 4` bytes
///   allocated;
/// - when the backend accepts native `Q8_0` (`three_step` / `flash` route), the loader keeps both
///   in `Q8_0` without widening and prices the exact u32-padded `Q8_0` bytes allocated;
/// - when one of the pair is not `Q8_0` (e.g. `Q8_0` + `Q5_0`), both widen to `F32` even on a
///   native-`Q8_0` backend, and both are priced at `numel * 4`.
#[test]
fn mla_absorbed_weights_upload_and_pricing_match_route() {
    use infr_core::backend::{
        Backend, Bindings, Buffer, BufferUsage, Capabilities, DeviceMemory, Plan,
    };
    use infr_core::{DType, WeightSource};
    use std::cell::RefCell;

    struct RouteBackend {
        cpu: infr_cpu::CpuBackend,
        native_q8: bool,
    }
    impl Backend for RouteBackend {
        fn name(&self) -> &str {
            "route-test"
        }
        fn eb_sample_stats(&self) -> bool {
            self.cpu.eb_sample_stats()
        }
        fn capabilities(&self) -> Capabilities {
            let mut c = self.cpu.capabilities();
            c.combined_gu = false;
            c
        }
        fn mla_native_q8_weights(&self, _: u32, _: u32, _: u32, _: u32) -> bool {
            self.native_q8
        }
        fn memory(&self) -> Option<&dyn DeviceMemory> {
            None
        }
        fn alloc(&self, bytes: usize, usage: BufferUsage) -> infr_core::Result<Box<dyn Buffer>> {
            self.cpu.alloc(bytes, usage)
        }
        fn upload(&self, dst: &dyn Buffer, src: &[u8]) -> infr_core::Result<()> {
            self.cpu.upload(dst, src)
        }
        fn download(&self, src: &dyn Buffer, dst: &mut [u8]) -> infr_core::Result<()> {
            self.cpu.download(src, dst)
        }
        fn compile(&self, graph: &infr_core::graph::Graph) -> infr_core::Result<Box<dyn Plan>> {
            self.cpu.compile(graph)
        }
        fn execute(&self, plan: &dyn Plan, bindings: &Bindings) -> infr_core::Result<()> {
            self.cpu.execute(plan, bindings)
        }
        fn sync(&self) -> infr_core::Result<()> {
            self.cpu.sync()
        }
    }

    let check = |tag: &str, kb_dt: DType, vb_dt: DType, native_q8: bool, expect_native: bool| {
        let model = mla_lite_gguf(kb_dt, vb_dt);
        let (g, cfg) = open_synthetic(tag, &model);
        let be = RouteBackend {
            cpu: infr_cpu::CpuBackend::new(),
            native_q8,
        };
        let uploaded: RefCell<std::collections::HashMap<String, (DType, usize)>> =
            RefCell::new(std::collections::HashMap::new());
        let bind = |name: &str,
                    bytes: crate::seam::WBytes,
                    dt: DType,
                    _numel: usize|
         -> anyhow::Result<(Box<dyn Buffer>, DType)> {
            let raw = bytes.materialize();
            let padded = (raw.len() + 3) & !3;
            uploaded.borrow_mut().insert(name.to_string(), (dt, padded));
            let buf = be.alloc(padded, BufferUsage::Weights)?;
            Ok((buf, dt))
        };
        let cx = super::super::weight_order::LoadCtx {
            be: &be,
            bind_weight: &bind,
            g: &g,
            c: &cfg,
            has_wv: &[false],
            has_wk: &[false],
            has_q_norm: &[false],
            has_k_norm: &[false],
            has_q_norm_b: &[false],
            has_k_norm_b: &[false],
            has_layer0_attn_norm: true,
            has_attn_norm_2: &[false],
            has_attn_post_norm: &[false],
            has_ffn_post_norm: &[false],
            has_tok_embd: true,
            has_lm_head: true,
            has_tok_norm: false,
            has_ffn_gate: &[true],
            has_fused_ffn_up: &[false],
            has_sinks: &[false],
            has_disk_wqkv: &[false],
            has_attn_gate: &[false],
            has_ssm_conv_bias: &[false],
            has_ssm_norm: &[false],
            has_attn_out_bias: &[false],
            has_ffn_gate_bias: &[false],
            has_ffn_up_bias: &[false],
            has_ffn_down_bias: &[false],
            has_latent_moe: &[false],
            has_routed_norm: &[false],
            has_ungated_exps: &[false],
            has_type_embd: false,
            fuse_qkv: false,
            fuse_gu: false,
            shexp_wgu: false,
            gpu_embed: true,
            untied_lm: true,
            gpu_ple: false,
        };
        super::super::weight_order::load_weights(&cx).expect("load_weights");
        let uploaded = uploaded.into_inner();

        for name in ["blk.0.attn_k_b.weight", "blk.0.attn_v_b.weight"] {
            let info = g
                .tensors()
                .iter()
                .find(|t| t.name == name)
                .expect("mla weight in gguf");
            let numel: usize = info.shape.iter().product();
            let (got_dt, got_bytes) = uploaded[name];
            let widened = crate::weights::mla_weight_widened_f32(
                info,
                g.tensors(),
                |nh, kv_lora, qk_nope, v_hd| be.mla_native_q8_weights(nh, kv_lora, qk_nope, v_hd),
            );
            assert_eq!(widened, !expect_native, "{tag} {name}: widened flag");
            assert_eq!(
                got_dt,
                if expect_native {
                    DType::Q8_0
                } else {
                    DType::F32
                },
                "{tag} {name}: uploaded dtype"
            );
            let priced =
                crate::weights::tensor_resident_bytes(info.dtype, numel, info.nbytes, widened);
            assert_eq!(
                priced, got_bytes as u64,
                "{tag} {name}: tensor_resident_bytes must equal allocated bytes"
            );
        }

        let total_uploaded: u64 = uploaded.values().map(|&(_, b)| b as u64).sum();
        let fp = crate::weights::weight_footprint_for_backend(&g, &be);
        assert_eq!(
            fp.total(),
            total_uploaded,
            "{tag}: weight_footprint_for_backend must equal total uploaded bytes"
        );
    };

    check("mla-single-widened", DType::Q8_0, DType::Q8_0, false, false);
    check(
        "mla-three-step-native",
        DType::Q8_0,
        DType::Q8_0,
        true,
        true,
    );
    check("mla-mixed-q8-q5", DType::Q8_0, DType::Q5_0, true, false);
}

/// Only `gemma4` (and `dflash` / `gemma4-assistant`) may omit `blk.{l}.attn_v.weight` on a
/// split-QKV attention layer:
/// - `llama` and `qwen3` missing `blk.0.attn_v.weight` must be refused by name rather than
///   silently running with `V = K`;
/// - a non-`gemma4` model carrying fused `blk.0.attn_qkv.weight` still runs without `attn_v`;
/// - `gemma4` with `V = K` (no `blk.0.attn_v.weight`) still loads and produces finite logits.
#[test]
fn split_qkv_missing_attn_v_is_refused_outside_gemma4() {
    let hd = Q35_NE / 2;
    let be = infr_cpu::CpuBackend::new();
    let bind = crate::seam::cpu_upload_bind(&be);
    let ec = EngineConfig::default();

    let run = |tag: &str, model: &SyntheticModel| {
        let (g, cfg) = open_synthetic(tag, model);
        let embd = std::sync::OnceLock::new();
        let mut logits = Vec::new();
        super::generate_dense_backend(
            &be,
            &bind,
            &g,
            &cfg,
            &ec,
            TokenEmbd::new(&embd, &g, &cfg),
            None,
            &[1, 2, 3],
            1,
            |_| {},
            &mut None,
            64,
            super::ForwardJob {
                logits_out: Some(&mut logits),
                ..Default::default()
            },
        )
        .map(|_| logits)
    };

    let mut llama_no_v = llama_gguf("llama", None);
    llama_no_v
        .tensors
        .retain(|t| t.name != "blk.0.attn_v.weight");
    let err = run("llama-no-attn-v", &llama_no_v)
        .expect_err("llama missing blk.0.attn_v.weight must be refused")
        .to_string();
    assert!(
        err.contains("blk.0.attn_v.weight"),
        "llama refusal must name missing tensor: {err}"
    );

    let mut qwen3_no_v = llama_gguf("qwen3", None);
    qwen3_no_v
        .tensors
        .retain(|t| t.name != "blk.0.attn_v.weight");
    qwen3_no_v.tensors.extend([
        TensorSpec::new("blk.0.attn_q_norm.weight", vec![hd], Fill::Gain),
        TensorSpec::new("blk.0.attn_k_norm.weight", vec![hd], Fill::Gain),
    ]);
    let err = run("qwen3-no-attn-v", &qwen3_no_v)
        .expect_err("qwen3 missing blk.0.attn_v.weight must be refused")
        .to_string();
    assert!(
        err.contains("blk.0.attn_v.weight"),
        "qwen3 refusal must name missing tensor: {err}"
    );

    let mut llama_fused_qkv = llama_gguf("llama", None);
    llama_fused_qkv.tensors.retain(|t| {
        !matches!(
            t.name.as_str(),
            "blk.0.attn_q.weight" | "blk.0.attn_k.weight" | "blk.0.attn_v.weight"
        )
    });
    llama_fused_qkv.tensors.push(TensorSpec::new(
        "blk.0.attn_qkv.weight",
        vec![Q35_NE, 6 * hd],
        Fill::Rand(0.2),
    ));
    let fused_logits =
        run("llama-fused-qkv", &llama_fused_qkv).expect("fused attn_qkv model must run cleanly");
    assert_eq!(fused_logits.len(), Q35_VOCAB);
    assert!(fused_logits.iter().all(|v| v.is_finite()));

    let nff = Q35_NE;
    let gemma4_v_eq_k = SyntheticModel {
        meta: vec![
            ("general.architecture".into(), Meta::Str("gemma4".into())),
            ("gemma4.block_count".into(), Meta::U32(1)),
            ("gemma4.context_length".into(), Meta::U32(256)),
            ("gemma4.embedding_length".into(), Meta::U32(Q35_NE as u32)),
            ("gemma4.feed_forward_length".into(), Meta::U32(nff as u32)),
            ("gemma4.attention.head_count".into(), Meta::U32(2)),
            ("gemma4.attention.head_count_kv".into(), Meta::U32(2)),
            ("gemma4.attention.key_length".into(), Meta::U32(hd as u32)),
            ("gemma4.attention.value_length".into(), Meta::U32(hd as u32)),
            ("gemma4.rope.dimension_count".into(), Meta::U32(hd as u32)),
            (
                "gemma4.attention.layer_norm_rms_epsilon".into(),
                Meta::F32(1e-6),
            ),
            (
                "tokenizer.ggml.eos_token_id".into(),
                Meta::U32(Q35_VOCAB as u32 - 1),
            ),
        ],
        tensors: vec![
            TensorSpec::new(
                "token_embd.weight",
                vec![Q35_NE, Q35_VOCAB],
                Fill::Rand(0.3),
            ),
            TensorSpec::new("output_norm.weight", vec![Q35_NE], Fill::Gain),
            TensorSpec::new("blk.0.attn_norm.weight", vec![Q35_NE], Fill::Gain),
            TensorSpec::new("blk.0.attn_q.weight", vec![Q35_NE, 2 * hd], Fill::Rand(0.2)),
            TensorSpec::new("blk.0.attn_k.weight", vec![Q35_NE, 2 * hd], Fill::Rand(0.2)),
            TensorSpec::new("blk.0.attn_q_norm.weight", vec![hd], Fill::Gain),
            TensorSpec::new("blk.0.attn_k_norm.weight", vec![hd], Fill::Gain),
            TensorSpec::new(
                "blk.0.attn_output.weight",
                vec![2 * hd, Q35_NE],
                Fill::Rand(0.2),
            ),
            TensorSpec::new("blk.0.post_attention_norm.weight", vec![Q35_NE], Fill::Gain),
            TensorSpec::new("blk.0.ffn_norm.weight", vec![Q35_NE], Fill::Gain),
            TensorSpec::new("blk.0.ffn_gate.weight", vec![Q35_NE, nff], Fill::Rand(0.2)),
            TensorSpec::new("blk.0.ffn_up.weight", vec![Q35_NE, nff], Fill::Rand(0.2)),
            TensorSpec::new("blk.0.ffn_down.weight", vec![nff, Q35_NE], Fill::Rand(0.2)),
            TensorSpec::new("blk.0.post_ffw_norm.weight", vec![Q35_NE], Fill::Gain),
            TensorSpec::new(
                "blk.0.layer_output_scale.weight",
                vec![1],
                Fill::Exact(vec![0.5]),
            ),
        ],
    };
    let gemma4_logits =
        run("gemma4-v-eq-k", &gemma4_v_eq_k).expect("gemma4 with V = K must load and run cleanly");
    assert_eq!(gemma4_logits.len(), Q35_VOCAB);
    assert!(gemma4_logits.iter().all(|v| v.is_finite()));
}

/// A qwen35 model storing `blk.0.ssm_conv1d.weight` in `F16` widens it to `F32` at load and
/// produces bit-identical prefill + decode logits to an `F32` reference holding the exact
/// widened values.
#[test]
fn qwen35_widens_f16_ssm_conv1d_weight_to_match_f32_reference() {
    use infr_core::{DType, WeightSource};

    const CONV_NAME: &str = "blk.0.ssm_conv1d.weight";
    let base = qwen35_gguf(true);
    let raw_conv = base
        .tensors
        .iter()
        .find(|t| t.name == CONV_NAME)
        .expect("qwen35 conv1d kernel")
        .values();
    let widened_conv: Vec<f32> = raw_conv
        .iter()
        .map(|&x| half::f16::from_f32(x).to_f32())
        .collect();
    let conv_len = raw_conv.len();

    let with_conv = |fill: Fill| {
        let mut m = qwen35_gguf(true);
        let t = m
            .tensors
            .iter_mut()
            .find(|t| t.name == CONV_NAME)
            .expect("qwen35 conv1d kernel");
        t.fill = fill;
        m
    };

    let prompt = [3u32, 1, 4, 1, 5, 9, 2, 6];
    let n_decode = 4;
    let run = |tag: &str, model: &SyntheticModel| {
        let (g, cfg) = open_synthetic(tag, model);
        let file_dt = g
            .tensors()
            .iter()
            .find(|t| t.name == CONV_NAME)
            .expect("conv tensor in GGUF")
            .dtype;
        let be = infr_cpu::CpuBackend::new();
        let inner = crate::seam::cpu_upload_bind(&be);
        let seen = std::sync::Mutex::new(Vec::new());
        let bind = |name: &str, tb, dt, n| {
            seen.lock().unwrap().push((name.to_string(), dt));
            inner(name, tb, dt, n)
        };
        let ec = EngineConfig::default();
        let embd = std::sync::OnceLock::new();
        let out = crate::seam::forced::forced_run(
            &be,
            &bind,
            &g,
            &cfg,
            &ec,
            TokenEmbd::new(&embd, &g, &cfg),
            None,
            &prompt,
            n_decode,
            crate::seam::PrefillHead::All,
            None,
            false,
            &[],
            None,
            |_, row| {
                (0..row.len())
                    .max_by(|&a, &b| row[a].total_cmp(&row[b]))
                    .expect("a logit row") as u32
            },
        )
        .expect("qwen35 forced run");
        let bound_dts: Vec<DType> = seen
            .into_inner()
            .unwrap()
            .into_iter()
            .filter_map(|(n, dt)| (n == CONV_NAME).then_some(dt))
            .collect();
        (file_dt, bound_dts, out)
    };

    let (f16_file_dt, f16_bound_dts, f16_out) =
        run("q35-conv-f16", &with_conv(Fill::ExactF16(raw_conv)));
    assert_eq!(f16_file_dt, DType::F16);
    assert_eq!(f16_bound_dts, vec![DType::F32]);

    let (f32_file_dt, f32_bound_dts, f32_out) =
        run("q35-conv-f32", &with_conv(Fill::Exact(widened_conv)));
    assert_eq!(f32_file_dt, DType::F32);
    assert_eq!(f32_bound_dts, vec![DType::F32]);

    assert_eq!(f16_out.prefill_rows, prompt.len() - 1);
    assert_eq!(f16_out.positions.len(), prompt.len() - 1 + n_decode);
    assert_eq!(f16_out.seq, f32_out.seq);
    assert_eq!(
        super::harness::bits(&f16_out.logits),
        super::harness::bits(&f32_out.logits),
        "f16 ssm_conv1d.weight must widen to match the f32 reference bit-for-bit across prefill + decode"
    );

    let (_, _, zero_out) = run(
        "q35-conv-zero",
        &with_conv(Fill::Exact(vec![0.0; conv_len])),
    );
    assert_ne!(
        super::harness::bits(&f16_out.logits),
        super::harness::bits(&zero_out.logits),
        "ssm_conv1d.weight must reach the logits"
    );
}
