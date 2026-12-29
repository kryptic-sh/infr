//! The `deepseek2` cases on the CPU.

use super::*;

// ─── tests ───────────────────────────────────────────────────────────────────────

/// The premise every differential test below rests on: two variants differ in exactly the thing
/// under test and in nothing else. If the fill ever became order- or run-dependent — a `HashMap`
/// walk, a clock seed — `grouped vs flat` would still "differ", but for the wrong reason, and
/// nothing else here would notice.
#[test]
fn synthetic_deepseek2_variants_differ_only_in_the_thing_under_test() {
    // Same description twice ⇒ byte-identical files.
    assert_eq!(
        grouped_model().to_gguf_bytes(),
        grouped_model().to_gguf_bytes(),
        "the synthetic GGUF is not reproducible"
    );

    // Grouped vs flat: identical tensors end to end; only the group metadata moves.
    assert_eq!(
        weights_of(&grouped_model()),
        weights_of(&flat_model()),
        "grouped and flat must share every weight — only expert_group_count differs"
    );
    let (gm, fm) = (grouped_model(), flat_model());
    let diff: Vec<_> = gm
        .meta
        .iter()
        .zip(&fm.meta)
        .filter(|(a, b)| a != b)
        .map(|(a, _)| a.0.clone())
        .collect();
    assert_eq!(
        diff,
        vec![
            "deepseek2.expert_group_count".to_string(),
            "deepseek2.expert_group_used_count".to_string()
        ],
        "grouped and flat must differ in the group metadata and nothing else"
    );

    // Uniform-bias vs no-bias: same metadata, and the ONLY tensor difference is the bias itself.
    let (um, nm) = (uniform_bias_model(), no_bias_model());
    assert_eq!(um.meta, nm.meta, "the bias is a TENSOR, not metadata");
    let (uw, nw) = (weights_of(&um), weights_of(&nm));
    let extra: Vec<_> = uw
        .iter()
        .filter(|(n, _)| !nw.iter().any(|(m, _)| m == n))
        .map(|(n, _)| n.clone())
        .collect();
    assert_eq!(
        extra,
        vec![
            "blk.1.exp_probs_b.bias".to_string(),
            "blk.2.exp_probs_b.bias".to_string()
        ],
        "the no-bias variant must be the uniform-bias one minus exactly the bias tensors"
    );
    for (n, v) in &nw {
        let (_, u) = uw.iter().find(|(m, _)| m == n).expect("shared tensor");
        assert_eq!(u, v, "{n} must be identical across the two bias variants");
    }
}

/// The harness itself: the bytes it writes must survive `Gguf::open` and be read back by the REAL
/// loader as the model that was described. Without this, every test below could be asserting about
/// a file whose dims silently drifted from the ones the comments reason over.
#[test]
fn synthetic_deepseek2_round_trips_through_the_real_loader() {
    let d = ds2_dims(N_GROUPS, N_GROUPS_USED, Some(force_bias()));
    let tmp = TempGguf::write("roundtrip", &deepseek2_model(&d));
    let g = infr_gguf::Gguf::open(tmp.path()).expect("open synthetic GGUF");

    // Tensor directory: names, shapes and dtypes are what was written.
    let find = |name: &str| {
        g.tensors()
            .iter()
            .find(|t| t.name == name)
            .unwrap_or_else(|| panic!("{name} missing from the synthetic GGUF"))
    };
    assert_eq!(find("token_embd.weight").shape, vec![d.n_embd, d.vocab]);
    assert_eq!(
        find("blk.1.attn_k_b.weight").shape,
        vec![d.qk_nope(), d.kv_lora_rank, d.n_head],
        "wk_b is [qk_nope, kv_lora, n_head] on disk"
    );
    assert_eq!(
        find("blk.1.attn_v_b.weight").shape,
        vec![d.kv_lora_rank, d.value_length_mla, d.n_head],
        "wv_b is [kv_lora, v_head_dim, n_head] on disk — NOT wk_b's orientation"
    );
    assert_eq!(find("blk.1.exp_probs_b.bias").shape, vec![d.n_expert]);
    assert!(
        !g.tensors()
            .iter()
            .any(|t| t.name == "blk.0.exp_probs_b.bias"),
        "layer 0 is dense-lead: no router, no bias"
    );
    assert!(
        !g.tensors().iter().any(|t| t.name == "blk.0.attn_q.weight"),
        "the synthetic model is NON-lite (wq_a/q_a_norm/wq_b), the branch V2-Lite never takes"
    );
    assert_eq!(find("blk.0.attn_k_b.weight").dtype, infr_core::DType::F32);

    // The bias tensor's VALUES survive the write — the whole forcing argument rests on them.
    let raw = g
        .tensor_bytes_arc("blk.2.exp_probs_b.bias")
        .expect("bias bytes");
    let got: Vec<f32> = raw
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect();
    assert_eq!(got, FORCE_BIAS.to_vec());

    // And the loader derives the config the tests reason about.
    let cfg = infr_llama::Config::from_gguf(&g).expect("Config::from_gguf");
    assert!(cfg.deepseek2);
    assert!(!cfg.is_lite);
    assert_eq!(cfg.n_layer, d.n_layer);
    assert_eq!(cfg.vocab, d.vocab);
    assert_eq!(cfg.head_k_mla, d.qk_nope());
    assert_eq!(cfg.v_head_dim, d.value_length_mla);
    assert_eq!(cfg.kv_lora_rank, d.kv_lora_rank);
    assert_eq!(cfg.qk_rope_dim, d.qk_rope_dim);
    assert_eq!(cfg.head_dim, d.key_length_mla);
    assert_eq!(cfg.n_kv, 1, "MLA caches one key head for every query head");
    assert_eq!(cfg.q_lora_rank, d.q_lora_rank);
    assert_eq!(cfg.n_layer_dense_lead, d.n_dense_lead);
    assert!(!cfg.is_moe_layer(0), "layer 0 is the dense lead");
    assert!(cfg.is_moe_layer(1) && cfg.is_moe_layer(2));
    assert_eq!(cfg.shexp_ff, d.shexp_ff());
    assert!(cfg.rope_scaling_yarn);
    // The convert script writes `0.1 * mscale_all_dim`; the loader divides it back out.
    assert!((cfg.rope_yarn_log_mul - 0.707).abs() < 1e-4);
    let moe = cfg.moe.expect("the synthetic model has experts");
    assert_eq!(moe.n_expert, N_EXPERT);
    assert_eq!(moe.n_used, N_USED);
    assert_eq!(moe.n_expert_groups, N_GROUPS as u32);
    assert_eq!(moe.n_expert_groups_used, N_GROUPS_USED as u32);
    assert_eq!(moe.gating, infr_core::graph::MoeGating::Sigmoid);
    assert!(moe.norm_w);
    assert_eq!(moe.scale, 2.5);
}

/// The whole model runs: MLA (non-lite LoRA query path, YaRN ramp, compressed single-row KV) plus a
/// dense-lead layer and two group-routed MoE layers, end to end on the CPU reference backend.
#[test]
fn synthetic_deepseek2_cpu_prefill_is_finite() {
    let logits = cpu_logits("finite", &grouped_model());
    assert_eq!(logits.len(), 64, "logits are [vocab]");
    assert!(
        logits.iter().all(|v| v.is_finite()),
        "non-finite logit in the synthetic deepseek2 CPU prefill: {logits:?}"
    );
    assert!(rms(&logits) > 1e-3, "logits are degenerate: {logits:?}");
}

/// **Group-limited routing executes and changes the answer.** The same weights, the same bias, the
/// same prompt — only `expert_group_count`/`expert_group_used_count` differ. By [`FORCE_BIAS`]'s
/// construction the grouped run routes `{4, 5}` and the flat run routes `{0, 4|5}` for every token,
/// so the outputs cannot agree unless the group mask never ran.
#[test]
fn synthetic_deepseek2_group_routing_changes_output() {
    let grouped = cpu_logits("grouped", &grouped_model());
    let flat = cpu_logits("flat", &flat_model());
    assert_routing_differs("cpu grouped vs flat", &grouped, &flat);
}

/// **The router bias participates in selection.** Group routing is on in both runs; only the bias
/// tensor differs (present-and-forcing vs absent). With the bias, `{4, 5}` are routed on every
/// token; without it the router's own probs decide.
///
/// This is also the only proof that the LOAD path ran: `upload_moe`'s `exp_probs_b` block is
/// presence-gated (`layer_has_epb`), so a tensor it failed to find would leave `exp_probs_b: None`
/// on the op and make this run identical to the no-bias one — which is exactly the failure this
/// asserts against.
#[test]
fn synthetic_deepseek2_router_bias_changes_output() {
    let biased = cpu_logits("biased", &grouped_model());
    let unbiased = cpu_logits("unbiased", &no_bias_model());
    assert_routing_differs("cpu forcing-bias vs no-bias", &biased, &unbiased);
}

/// **The bias affects SELECTION only; the weights come from the unbiased probs.** A uniform bias
/// cannot move any selection (see [`UNIFORM_BIAS`]), so the logits must match a no-bias model
/// EXACTLY. They do not if the returned weight is read from the biased probs — that is the one
/// perturbation this case exists to catch, and the reason it asserts equality rather than
/// difference.
#[test]
fn synthetic_deepseek2_uniform_router_bias_is_a_no_op() {
    let uniform = cpu_logits("uniform-bias", &uniform_bias_model());
    let none = cpu_logits("no-bias", &no_bias_model());
    let d = max_abs_diff(&uniform, &none);
    println!("cpu uniform-bias vs no-bias: max|Δ| = {d:e}");
    assert_eq!(
        d, 0.0,
        "a uniform router bias changed the output — the returned expert weights are being read \
         from the BIASED probs instead of the unbiased ones"
    );
}

/// One dense MLA layer and nothing else — the shape the residual test below can compute by hand.
/// `n_dense_lead = n_layer = 1` keeps the single layer off the MoE branch, and the MoE metadata
/// stays declared (no layer reads it) so the file is still an ordinary deepseek2.
fn ds2_one_dense_layer_dims() -> Ds2Dims {
    Ds2Dims {
        n_layer: 1,
        n_dense_lead: 1,
        ..ds2_dims(1, 1, None)
    }
}

/// **The attention sublayer enters the residual stream exactly ONCE.**
///
/// A SINGLE-token prefill makes a whole MLA layer closed-form: with one key the softmax is `1`
/// whatever the query is, so the attention output is just `wv_b · kv_cmpr` and every query, rope,
/// mask and score term drops out. The rest of the layer is a norm, a matvec and a SwiGLU. So this
/// test recomputes the forward itself and compares — which is the ONLY way to catch a doubled
/// residual: adding `wo·attn` to the stream twice is exactly a model whose `attn_output.weight` is
/// scaled by 2, so no test that varies weights and compares outputs can tell the two apart. The
/// emit did add it twice for the whole life of `MixerW::Mla`, on both backends, and nothing here
/// or in `cpu_backend/` noticed — it cost V2-Lite 0.33 probability cosine against llama.cpp at a
/// ten-token prompt, and nothing short of an external oracle flagged it.
///
/// The tolerance is set by the KV cache, which is f16: `kv_cmpr` makes the round trip through it
/// before `Op::Mla` reads it back as V. Both bounds below were measured, and the doubled-residual
/// arm is asserted too — a reference that matched BOTH would be measuring nothing.
#[test]
fn synthetic_deepseek2_attention_enters_the_residual_once() {
    let d = ds2_one_dense_layer_dims();
    let model = deepseek2_model(&d);
    let w: std::collections::HashMap<String, Vec<f32>> = weights_of(&model).into_iter().collect();
    let get = |n: &str| {
        w.get(n)
            .unwrap_or_else(|| panic!("{n} is not in the model"))
            .as_slice()
    };

    let (ne, nff, eps) = (d.n_embd, d.n_ff, d.rms_eps);
    let (kl, vh) = (d.kv_lora_rank, d.value_length_mla);
    let tok = 3usize;

    // GGUF stores a matrix `[in, out]` with `in` fastest, so it is out-major rows of `in` elements
    // — the same indexing `ggml_mul_mat(w, x)` reads.
    let mv = |wm: &[f32], x: &[f32], inf: usize, outf: usize| -> Vec<f32> {
        assert_eq!(wm.len(), inf * outf, "matvec shape");
        assert_eq!(x.len(), inf, "matvec input shape");
        (0..outf)
            .map(|o| (0..inf).map(|i| wm[o * inf + i] * x[i]).sum())
            .collect()
    };
    let norm = |x: &[f32], g: &[f32]| -> Vec<f32> {
        let ss: f32 = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
        let s = 1.0 / (ss + eps).sqrt();
        x.iter().zip(g).map(|(v, gain)| v * s * gain).collect()
    };

    let h = get("token_embd.weight")[tok * ne..][..ne].to_vec();
    let x = norm(&h, get("blk.0.attn_norm.weight"));
    let kv = mv(get("blk.0.attn_kv_a_mqa.weight"), &x, ne, d.kv_row());
    let c = norm(&kv[..kl], get("blk.0.attn_kv_a_norm.weight"));
    // One key ⇒ the attention weight is 1 ⇒ each head's output is its slice of `wv_b` times the
    // compressed latent. `wv_b` is `[kv_lora, v_head, n_head]`, so `(head, v)` is row `head*vh + v`.
    let vb = get("blk.0.attn_v_b.weight");
    let attn: Vec<f32> = (0..d.n_head * vh)
        .map(|r| (0..kl).map(|l| vb[r * kl + l] * c[l]).sum())
        .collect();
    let sub = mv(get("blk.0.attn_output.weight"), &attn, d.n_head * vh, ne);

    // Everything downstream of the attention residual, so both arms below go through it.
    let rest = |resid: &[f32]| -> Vec<f32> {
        let y = norm(resid, get("blk.0.ffn_norm.weight"));
        let gate = mv(get("blk.0.ffn_gate.weight"), &y, ne, nff);
        let up = mv(get("blk.0.ffn_up.weight"), &y, ne, nff);
        let act: Vec<f32> = gate
            .iter()
            .zip(&up)
            .map(|(g, u)| (g / (1.0 + (-g).exp())) * u)
            .collect();
        let down = mv(get("blk.0.ffn_down.weight"), &act, nff, ne);
        let out: Vec<f32> = resid.iter().zip(&down).map(|(a, b)| a + b).collect();
        let o = norm(&out, get("output_norm.weight"));
        mv(get("output.weight"), &o, ne, d.vocab)
    };
    let once = rest(&h.iter().zip(&sub).map(|(a, b)| a + b).collect::<Vec<_>>());
    let twice = rest(
        &h.iter()
            .zip(&sub)
            .map(|(a, b)| a + 2.0 * b)
            .collect::<Vec<_>>(),
    );

    let ours = cpu_logits_of("ds2-residual-once", &model, &[tok as u32]);
    let scale = rms(&once);
    let (d_once, d_twice) = (
        max_abs_diff(&ours, &once) / scale,
        max_abs_diff(&ours, &twice) / scale,
    );
    println!("cpu vs one residual add: {d_once:e};  vs two: {d_twice:e}  (logit rms {scale:e})");
    assert!(
        d_once < 0.01,
        "the CPU forward does not match a hand-computed MLA layer with ONE residual add \
         (relative max|Δ| = {d_once:e}); against a DOUBLED attention residual it is {d_twice:e}"
    );
    assert!(
        d_twice > 0.1,
        "the two references are indistinguishable (relative max|Δ| = {d_twice:e}) — this fixture \
         cannot tell a doubled attention residual from a single one, so it guards nothing"
    );
}

/// A weight whose dims disagree with the model's own metadata is refused at load, naming the
/// tensor and both shapes — not uploaded under its file size and indexed out of bounds by the
/// first forward pass. Each tensor below is one the loader derives a shape for (a dense-lead
/// layer, a MoE layer, MLA and the globals); each is widened along its contiguous axis in turn,
/// and the undamaged model must still run so the list cannot pass by refusing everything.
#[test]
fn synthetic_deepseek2_misshaped_weight_is_refused() {
    let names = [
        "output_norm.weight",
        "output.weight",
        "blk.0.attn_norm.weight",
        "blk.0.attn_q_a.weight",
        "blk.0.attn_q_a_norm.weight",
        "blk.0.attn_q_b.weight",
        "blk.0.attn_kv_a_mqa.weight",
        "blk.0.attn_kv_a_norm.weight",
        "blk.0.attn_output.weight",
        "blk.0.ffn_norm.weight",
        "blk.0.ffn_gate.weight",
        "blk.0.ffn_up.weight",
        "blk.0.ffn_down.weight",
        "blk.1.ffn_gate_inp.weight",
        "blk.1.ffn_gate_exps.weight",
        "blk.1.ffn_up_exps.weight",
        "blk.1.ffn_down_exps.weight",
        "blk.1.exp_probs_b.bias",
        "blk.1.ffn_gate_shexp.weight",
        "blk.1.ffn_up_shexp.weight",
        "blk.1.ffn_down_shexp.weight",
    ];
    assert!(
        cpu_logits("ds2-shape-ok", &flat_model())
            .iter()
            .all(|v| v.is_finite()),
        "the undamaged model must load and run"
    );
    for name in names {
        let mut m = flat_model();
        let t = m
            .tensors
            .iter_mut()
            .find(|t| t.name == name)
            .unwrap_or_else(|| panic!("{name} is not in the fixture"));
        let want = t.shape.clone();
        t.shape[0] += 2;
        t.fill = Fill::Rand(0.25);
        let got = t.shape.clone();
        let err = prefill_err(&format!("ds2-shape-{name}"), &m);
        assert!(
            err.contains(name)
                && err.contains(&format!("{got:?}"))
                && err.contains(&format!("{want:?}")),
            "{name} widened to {got:?} must be refused naming it and {want:?}, got: {err}"
        );
    }
}

/// **NextN/MTP blocks on `deepseek2` are split off and skipped**, matching `deepseek2.cpp`'s
/// `i >= n_layer` → `TENSOR_SKIP` arm. Both with no trailing tensors and with `blk.{n_layer}.*` /
/// `nextn.*` tensors present, the trunk loads and produces identical logits to the NextN-free
/// baseline.
#[test]
fn synthetic_deepseek2_nextn_blocks_are_skipped_without_changing_logits() {
    let want = cpu_logits("ds2-nextn-want", &grouped_model());
    let base_d = ds2_dims(N_GROUPS, N_GROUPS_USED, Some(force_bias()));

    for n_nextn in [1usize, 2] {
        let d = Ds2Dims {
            n_layer_nextn: n_nextn,
            ..base_d.clone()
        };
        let mut m = deepseek2_model(&d);
        for l in d.n_layer..(d.n_layer + n_nextn) {
            m.tensors.extend([
                TensorSpec::new(
                    format!("blk.{l}.attn_norm.weight"),
                    vec![d.n_embd],
                    Fill::Gain,
                ),
                TensorSpec::new(
                    format!("blk.{l}.ffn_gate_exps.weight"),
                    vec![d.n_embd, d.n_ff_exp, d.n_expert],
                    Fill::Rand(0.25),
                ),
                TensorSpec::new(
                    format!("blk.{l}.nextn.eh_proj.weight"),
                    vec![2 * d.n_embd, d.n_embd],
                    Fill::Rand(0.25),
                ),
                TensorSpec::new(
                    format!("blk.{l}.nextn.enorm.weight"),
                    vec![d.n_embd],
                    Fill::Gain,
                ),
                TensorSpec::new(
                    format!("blk.{l}.nextn.hnorm.weight"),
                    vec![d.n_embd],
                    Fill::Gain,
                ),
                TensorSpec::new(
                    format!("blk.{l}.nextn.shared_head_norm.weight"),
                    vec![d.n_embd],
                    Fill::Gain,
                ),
            ]);
        }
        m.tensors.push(TensorSpec::new(
            "nextn.embed_tokens.weight",
            vec![d.n_embd, d.vocab],
            Fill::Rand(0.25),
        ));

        let tmp = TempGguf::write(&format!("ds2-nextn-{n_nextn}"), &m);
        let g = infr_gguf::Gguf::open(tmp.path()).expect("open synthetic GGUF");
        let cfg = infr_llama::Config::from_gguf(&g).expect("Config::from_gguf");
        assert_eq!(cfg.n_layer_nextn, n_nextn);
        assert_eq!(cfg.n_layer, d.n_layer, "trunk excludes NextN blocks");

        let got = cpu_logits(&format!("ds2-nextn-run-{n_nextn}"), &m);
        assert_eq!(
            got, want,
            "deepseek2 with nextn_predict_layers={n_nextn} must match NextN-free trunk logits"
        );
    }
}
