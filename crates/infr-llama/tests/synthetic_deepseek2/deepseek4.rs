//! `deepseek4` (V4): the load path, ratio 0 and hash routing.

use super::*;

// ─── deepseek4 (V4) ──────────────────────────────────────────────────────────────
//
// Stage 4's LOAD path. V4-Flash's smallest quant is 82.5 GB, so as with V3.2 there is no model file
// to develop against and this is the only place the arch is exercised at all: `Config::from_gguf`'s
// `deepseek4` block and `upload_dsv4`, driven off a real file through the real loader.
//
// The canonical fixture covers every tier, and every tier generates on the CPU, so "the complete
// fixture generates" and "the fixture minus any one tensor is refused naming it" together say the
// loader consumed all of them.

/// The canonical `deepseek4` fixture.
fn deepseek4_model() -> SyntheticModel {
    dsv4_model(&dsv4_dims())
}

/// What a `deepseek4` fixture's CPU prefill of [`PROMPT`] comes to: its logits, or the error it
/// fails with, from EITHER the model load or the prefill, as a full `{:#}` chain. Both are damage
/// sites for this arch — a missing `token_embd` is refused by `SeamModel::load_with` and a missing
/// `blk.2.attn_kv` by `wload` inside the prefill — and a sweep over "remove any one tensor" has to
/// catch both without pre-judging which.
fn dsv4_run(tag: &str, m: &SyntheticModel) -> Result<Vec<f32>, String> {
    let tmp = TempGguf::write(tag, m);
    let model = infr_llama::SeamModel::load_with(
        tmp.path(),
        None,
        std::sync::Arc::new(infr_llama::EngineConfig::default()),
    )
    .map_err(|e| format!("{e:#}"))?;
    model
        .prefill_logits_cpu(PROMPT)
        .map_err(|e| format!("{e:#}"))
}

/// [`dsv4_run`]'s error, for a fixture that must be refused.
fn dsv4_err(tag: &str, m: &SyntheticModel) -> String {
    match dsv4_run(tag, m) {
        Ok(logits) => panic!("this fixture must be refused, but it produced logits: {logits:?}"),
        Err(e) => e,
    }
}

/// [`dsv4_run`]'s logits, for a fixture that must generate: finite ones.
fn dsv4_generates(tag: &str, m: &SyntheticModel) -> Vec<f32> {
    let logits = dsv4_run(tag, m).unwrap_or_else(|e| panic!("this fixture must generate: {e}"));
    assert!(
        logits.iter().all(|v| v.is_finite()),
        "non-finite logits: {logits:?}"
    );
    logits
}

/// Every gate boolean and every derived value of a `deepseek4` config — including, first, the three
/// that must be FALSE. V4 is not MLA, and `Config::deepseek2` is what gates the MLA mixer, the
/// 576-wide compressed cache row, the f16-only KV rule and group-limited routing; inheriting it
/// (the way `deepseek32` deliberately does) would point every one of those at a model that has none
/// of them.
#[test]
fn synthetic_deepseek4_config_gates() {
    let d = dsv4_dims();
    let ix = dsv4_indexer();
    let tmp = TempGguf::write("ds4-config", &deepseek4_model());
    let g = infr_gguf::Gguf::open(tmp.path()).expect("open synthetic GGUF");
    let cfg = infr_llama::Config::from_gguf(&g).expect("Config::from_gguf");

    assert!(cfg.deepseek4, "deepseek4 gate");
    assert!(!cfg.deepseek2, "V4 is NOT MLA — deepseek2 must stay false");
    assert!(!cfg.deepseek32, "deepseek32 must stay false");
    assert!(!cfg.deepseek, "the V1 gate must stay false");
    assert!(
        !cfg.is_lite,
        "`is_lite` is a deepseek2 tensor-presence test and must not fire here"
    );
    // The MLA fields `deepseek2` would have filled in. All zero: V4 has no `kv_lora_rank`, no
    // `wk_b`/`wv_b`, no MLA head lengths and no YaRN mscale.
    assert_eq!(
        (
            cfg.kv_lora_rank,
            cfg.key_length,
            cfg.head_k_mla,
            cfg.v_head_dim
        ),
        (0, 0, 0, 0),
        "V4 must carry none of deepseek2's MLA geometry"
    );
    assert!(!cfg.rope_scaling_yarn);
    assert_eq!(cfg.rope_yarn_log_mul, 0.0);
    // No `rope.scaling.*` keys at all: the reference's defaults are type "linear" with factor 0,
    // i.e. `freq_scale = 1` — the compressed tiers rope unscaled.
    assert_eq!(
        cfg.dsv4_compressed_rope_divisors(),
        Some(vec![1.0; d.rope_dim / 2]),
        "a V4 file without scaling keys has no YaRN"
    );
    assert_eq!(cfg.n_expert_groups, 0, "V4 does not group-limit routing");
    assert_eq!(cfg.n_layer_dense_lead, 0, "V4 has no dense-lead layers");
    assert_eq!(cfg.n_layer_nextn, 0, "V4 has no NextN blocks");
    assert_eq!(cfg.norm_eps, 0.0, "that epsilon is deepseek32's LayerNorm");
    assert!(!cfg.qk_norm && !cfg.qkv_bias && !cfg.permute_qk_neox);
    assert!(!cfg.sub_norm && !cfg.llama4 && !cfg.qwen35);
    assert!(!cfg.gemma && !cfg.gemma4);
    assert!(!cfg.shexp_gated, "DeepSeek's shared expert is summed plain");

    // Geometry read off the file, not defaulted: `head_dim` is 48 where `n_embd / n_head` is 32.
    assert_eq!(cfg.n_layer, d.n_layer());
    assert_eq!(cfg.vocab, d.vocab);
    assert_eq!(cfg.n_embd, d.n_embd);
    assert_eq!(cfg.n_head, d.n_head);
    assert_eq!(cfg.n_kv, d.n_kv, "MQA: one KV head");
    assert_eq!(cfg.head_dim, d.head_dim);
    assert_ne!(
        cfg.head_dim,
        d.n_embd / d.n_head,
        "the fixture's whole point"
    );
    assert_eq!(cfg.rope_dim, d.rope_dim);
    assert_eq!(cfg.q_lora_rank, d.q_lora_rank);

    // V4's own hyperparameters.
    assert_eq!(cfg.o_group_count, d.o_group_count);
    assert_eq!(cfg.o_lora_rank, d.o_lora_rank);
    assert_eq!(cfg.hc_mult, d.hc_mult);
    assert_eq!(cfg.hc_sinkhorn_iters, d.hc_sinkhorn_iters);
    assert_eq!(cfg.hc_eps, d.hc_eps);
    assert_eq!(cfg.compress_rope_theta, d.compress_rope_theta);
    assert_ne!(
        cfg.compress_rope_theta, cfg.rope_theta,
        "the compressed tiers' rope base is a separate hparam from the plain one"
    );
    assert_eq!(cfg.hash_layer_count, d.hash_layer_count);
    assert_eq!(cfg.compress_ratios, d.compress_ratios);
    assert_eq!(cfg.indexer_n_head, ix.n_head);
    assert_eq!(cfg.indexer_head_size, ix.head_size);
    assert_eq!(cfg.indexer_top_k, ix.top_k);

    // The per-layer switches, through the accessors the loader itself uses.
    for (l, &ratio) in d.compress_ratios.iter().enumerate() {
        assert_eq!(cfg.layer_compress_ratio(l), ratio, "layer {l} ratio");
        assert_eq!(
            cfg.is_hash_moe_layer(l),
            l < d.hash_layer_count,
            "layer {l} routing kind"
        );
        assert!(cfg.is_moe_layer(l), "every V4 layer is routed");
        // `set_swa_pattern(0)`: EVERY layer is sliding-window, which `swa_pattern` cannot express.
        assert!(cfg.is_swa_layer(l), "layer {l} must be sliding-window");
    }
    assert_eq!(cfg.swa_window, d.swa_window);
    assert_eq!(
        cfg.swa_pattern, 0,
        "V4 has no full-attention layers to space"
    );
    assert_eq!(
        cfg.swa_rope_theta, cfg.rope_theta,
        "V4's sliding-window layers rope at the plain base, not gemma's 10000 fallback"
    );

    // The SwiGLU clamps: per-layer, and `_shexp` absent from this fixture, so it mirrors `_exp`.
    assert_eq!(cfg.swiglu_clamp_exp, d.swiglu_clamp_exp);
    assert_eq!(
        cfg.swiglu_clamp_shexp, d.swiglu_clamp_exp,
        "an absent swiglu_clamp_shexp falls back to swiglu_clamp_exp"
    );

    // MoE.
    assert_eq!(cfg.shexp_ff, d.shexp_ff());
    let moe = cfg.moe.expect("deepseek4 is a MoE arch");
    assert_eq!(moe.gating, infr_core::graph::MoeGating::SqrtSoftplus);
    assert_eq!(moe.n_expert, d.n_expert);
    assert_eq!(moe.n_used, d.n_used);
    assert_eq!(moe.n_ff_exp, d.n_ff_exp);
    assert!(moe.norm_w, "expert_weights_norm came off the file");
    assert!(!moe.weight_before);
    assert_eq!(moe.scale, 2.5);
}

/// `swiglu_clamp_shexp`, when the file DOES declare it, is read rather than shadowed by `_exp` —
/// and a scalar is broadcast over the layers (`get_key_or_arr`'s other half).
#[test]
fn synthetic_deepseek4_shared_expert_clamp_is_read_when_present() {
    let d = Dsv4Dims {
        swiglu_clamp_shexp: Some(vec![1.0, 2.0, 3.0, 4.0, 5.0]),
        ..dsv4_dims()
    };
    let tmp = TempGguf::write("ds4-shexp-clamp", &dsv4_model(&d));
    let g = infr_gguf::Gguf::open(tmp.path()).expect("open synthetic GGUF");
    let cfg = infr_llama::Config::from_gguf(&g).expect("Config::from_gguf");
    assert_eq!(cfg.swiglu_clamp_exp, d.swiglu_clamp_exp);
    assert_eq!(cfg.swiglu_clamp_shexp, d.swiglu_clamp_shexp.unwrap());

    // The SCALAR form of the same key: `get_key_or_arr` accepts one value and broadcasts it.
    let mut m = dsv4_model(&dsv4_dims());
    m.meta
        .push(("deepseek4.swiglu_clamp_shexp".to_string(), Meta::F32(2.5)));
    m.meta.sort_by(|a, b| a.0.cmp(&b.0));
    let tmp = TempGguf::write("ds4-shexp-scalar", &m);
    let g = infr_gguf::Gguf::open(tmp.path()).expect("open synthetic GGUF");
    let cfg = infr_llama::Config::from_gguf(&g).expect("Config::from_gguf");
    assert_eq!(cfg.swiglu_clamp_shexp, vec![2.5; dsv4_dims().n_layer()]);
}

/// `get_key_or_arr(.., n_layer_all)` throws "wrong array length" for any `swiglu_clamp_*` array
/// that is not exactly `block_count` entries: a longer one is refused as a shorter one is, and an
/// exact one loads.
#[test]
fn synthetic_deepseek4_clamp_arrays_must_have_block_count_entries() {
    let n_layer = dsv4_dims().n_layer();
    let with_clamp = |key: &str, len: usize| {
        let full = format!("deepseek4.{key}");
        let mut m = deepseek4_model();
        m.meta.retain(|(k, _)| *k != full);
        m.meta.push((full, Meta::F32Arr(vec![7.0; len])));
        m.meta.sort_by(|a, b| a.0.cmp(&b.0));
        m
    };
    for key in ["swiglu_clamp_exp", "swiglu_clamp_shexp"] {
        let tmp = TempGguf::write("ds4-clamp-exact", &with_clamp(key, n_layer));
        let g = infr_gguf::Gguf::open(tmp.path()).expect("open synthetic GGUF");
        infr_llama::Config::from_gguf(&g).expect("an exact-length array loads");
        for (tag, len) in [("long", n_layer + 1), ("short", n_layer - 1)] {
            let err = config_err(&format!("ds4-clamp-{key}-{tag}"), &with_clamp(key, len));
            assert_eq!(
                err,
                format!("deepseek4.{key} has {len} entries; block_count is {n_layer}"),
                "{tag} {key}"
            );
        }
    }
}

/// **The CPU host tier pages a V4 expert bank per expert.** With `paging.dram` set, a generation
/// reads from the file only the experts its routing picks, and its tokens are the mapped run's.
///
/// The banks are widened to exactly `MIN_PAGED_BYTES` of f32 so that they page at all. The
/// pager's trace is what shows the granularity: it must hold an expert pool, and no bank may have
/// had more of its experts pinned than the generation's tokens could route to. A bank paged whole
/// leaves no expert pool; an op that pinned every expert of a bank breaks the bound.
#[test]
fn synthetic_deepseek4_cpu_pages_experts_per_expert() {
    let d = Dsv4Dims {
        n_expert: 64,
        n_ff_exp: 64,
        ..dsv4_dims()
    };
    assert_eq!(
        d.n_embd * d.n_ff_exp * d.n_expert * 4,
        infr_cpu::paged::MIN_PAGED_BYTES,
        "the banks must be exactly pageable"
    );
    let tmp = TempGguf::write("ds4-cpu-paged-experts", &dsv4_model(&d));
    let trace = std::env::temp_dir().join(format!(
        "infr-ds4-cpu-paged-experts-{}.trace",
        std::process::id()
    ));
    let load = |edit: &dyn Fn(&mut infr_llama::EngineConfig)| {
        let mut ec = infr_llama::EngineConfig::default();
        edit(&mut ec);
        infr_llama::SeamModel::load_with(tmp.path(), None, std::sync::Arc::new(ec))
            .expect("load the synthetic V4 file")
    };
    const N_GEN: usize = 4;
    let want = load(&|_| {})
        .generate_cpu_ids(PROMPT, N_GEN, |_| {})
        .expect("mapped generation");
    let got = load(&|ec| {
        ec.paging.dram = Some(infr_core::SizeSpec::Bytes(64 << 20));
        ec.paging.trace = Some(trace.clone());
    })
    .generate_cpu_ids(PROMPT, N_GEN, |_| {})
    .expect("paged generation");
    let text = std::fs::read(&trace).expect("read the pager trace");
    std::fs::remove_file(&trace).expect("remove the pager trace");
    assert_eq!(got, want, "paging the experts changed the generated tokens");

    let parsed = infr_core::pager::trace::parse(&text[..]).expect("parse the pager trace");
    let experts = parsed
        .pools
        .iter()
        .find(|p| p.label.starts_with("cpu expert"))
        .unwrap_or_else(|| panic!("no expert pool in the trace: the banks were paged whole"));
    let mut pinned: std::collections::BTreeMap<u32, std::collections::BTreeSet<u32>> =
        Default::default();
    for call in &experts.calls {
        if let infr_core::pager::trace::Call::ResolveAndPin(id, _) = *call {
            let e = id % d.n_expert as u32;
            pinned.entry(id / d.n_expert as u32).or_default().insert(e);
        }
    }
    let banks = 3 * d.n_layer();
    assert_eq!(pinned.len(), banks, "a bank was never read: {pinned:?}");
    // Every token of the prompt and of the output routes `n_used` experts per layer, and nothing
    // else may be read.
    let bound = (PROMPT.len() + N_GEN) * d.n_used;
    for (bank, es) in &pinned {
        assert!(
            es.len() <= bound,
            "bank {bank} pinned {} experts, more than {bound} tokens x routes could pick",
            es.len()
        );
    }
}

/// **The hash-routing table is `GGML_TYPE_I32` on disk, and the loader carries it as integers.**
///
/// Every other tensor this harness writes is f32, and so was this one until a real V4 file was
/// opened: `ggml-org/DeepSeek-V4-Flash-0731-GGUF` writes `blk.{0,1,2}.ffn_gate_tid2eid.weight` as
/// ggml type 26, which `Gguf::open` refused outright as an unsupported type. The whole fixture is
/// now unopenable if that mapping goes away, so this test is the one that names WHY.
#[test]
fn synthetic_deepseek4_routing_table_is_i32_on_disk() {
    let d = dsv4_dims();
    let tmp = TempGguf::write("ds4-tid2eid", &deepseek4_model());
    let g = infr_gguf::Gguf::open(tmp.path()).expect("open synthetic deepseek4 GGUF");
    let t = g
        .tensors()
        .iter()
        .find(|t| t.name == "blk.0.ffn_gate_tid2eid.weight")
        .expect("the hash layer's routing table");
    assert_eq!(t.dtype, infr_core::DType::I32, "the table is i32, not f32");
    assert_eq!(t.shape, vec![d.n_used, d.vocab]);

    // The table's entries are expert IDS: they must decode as integers a router can index a bank
    // with, not as whatever the bytes happen to be. A fill that ran off the end of `0..n_expert`
    // would read as an out-of-range expert and index past the bank.
    let raw = g
        .tensor_bytes_arc(&t.name)
        .expect("routing table bytes")
        .to_vec();
    let ids: Vec<i32> = raw
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| i32::from_le_bytes(c))
        .collect();
    assert_eq!(ids.len(), d.n_used * d.vocab);
    assert!(
        ids.iter().all(|&e| (0..d.n_expert as i32).contains(&e)),
        "every entry must be a valid expert id in 0..{}",
        d.n_expert
    );
    assert!(
        ids.iter().any(|&e| e != ids[0]),
        "a constant table would route every token identically"
    );
}

/// **The weight loader consumes every tensor the file declares.**
///
/// Not "every tensor of a list written down twice": the sweep is over the FIXTURE's own tensor
/// list, so a tensor the builder emits and `wload` never asks for fails here, and so does the
/// reverse. The complete model generates; with any tensor removed the load must fail naming it.
///
/// The fixture's layers cover every (compress_ratio, routing) pair (see [`dsv4_dims`]), so the
/// per-layer switch is exercised in both directions: a loader that skipped the ratio-4 indexer set
/// or that asked for `exp_probs_b` on a hash layer fails on those layers' tensors specifically.
#[test]
fn synthetic_deepseek4_load_consumes_every_tensor() {
    dsv4_generates("ds4-complete", &deepseek4_model());

    let names: Vec<String> = deepseek4_model()
        .tensors
        .iter()
        .map(|t| t.name.clone())
        .collect();
    assert!(
        names.len() > 100,
        "fixture got smaller: {} tensors",
        names.len()
    );
    for name in &names {
        // `output.weight` is the one tensor whose absence is not damage: `wload` falls back to the
        // (tied) `token_embd.weight` for the LM head, exactly as it does for every tied model. Its
        // removal must therefore still generate — asserting that, rather than skipping it, keeps
        // the sweep exhaustive.
        let tag = format!("ds4-no-{}", name.replace('.', "-"));
        let m = without_tensor(deepseek4_model(), name);
        if name == "output.weight" {
            dsv4_generates(&tag, &m);
            continue;
        }
        let Err(err) = dsv4_run(&tag, &m) else {
            panic!("removing {name} still generated: nothing asked for it")
        };
        assert!(
            err.contains(name.as_str()),
            "removing {name} must fail the load naming it, got: {err}"
        );
    }
}

/// **Every V4 tensor is held to the shape its metadata implies.** The sweep above shows each tensor
/// is asked for; this one shows each is MEASURED: one dim of one tensor grown by one, everything
/// else intact, must be refused at load naming that tensor — not read out of bounds, or silently
/// mis-strided, by the first forward pass. Covers `ffn_gate_tid2eid` and `token_embd` too.
#[test]
fn synthetic_deepseek4_refuses_every_mis_shaped_tensor() {
    let names: Vec<String> = deepseek4_model()
        .tensors
        .iter()
        .map(|t| t.name.clone())
        .collect();
    assert!(
        names.len() > 100,
        "fixture got smaller: {} tensors",
        names.len()
    );
    let mut missed = Vec::new();
    for name in &names {
        let mut m = deepseek4_model();
        let t = m
            .tensors
            .iter_mut()
            .find(|t| &t.name == name)
            .expect("listed above");
        t.shape[0] += 1;
        let err = dsv4_err(&format!("ds4-shape-{}", name.replace('.', "-")), &m);
        if !(err.contains(&format!("weight {name} has shape")) && err.contains("metadata implies"))
        {
            missed.push(format!("{name}: {err}"));
        }
    }
    assert!(
        missed.is_empty(),
        "growing each of these by one row was not refused at load naming it:\n{}",
        missed.join("\n")
    );
}

/// llama.cpp shapes V4's tensors with layer 0's head width, which on an all-sliding-window model is
/// `attention.key_length_swa` when the file declares one. infr's V4 graph indexes by
/// `attention.key_length`, so a file whose tensors follow a DIFFERENT swa width must be refused by
/// name at load, not run at the wrong stride.
#[test]
fn synthetic_deepseek4_refuses_tensors_shaped_by_a_different_swa_head_width() {
    let d = dsv4_ratio0_dims();
    let swa_head = d.head_dim - d.rope_dim;
    // Tensors built at the swa width; metadata claims the full width AND the swa one.
    let mut m = dsv4_model(&Dsv4Dims {
        head_dim: swa_head,
        ..dsv4_ratio0_dims()
    });
    m = with_meta(
        m,
        "deepseek4.attention.key_length",
        Meta::U32(d.head_dim as u32),
    );
    m.meta.push((
        "deepseek4.attention.key_length_swa".to_string(),
        Meta::U32(swa_head as u32),
    ));
    m.meta.sort_by(|a, b| a.0.cmp(&b.0));
    let err = dsv4_err("ds4-swa-head", &m);
    assert!(
        err.contains("has shape") && err.contains("metadata implies"),
        "tensors at a different swa head width must be refused at load, got: {err}"
    );
}

/// A file that stores `attn_output_a` the way llama.cpp creates it — `[rows, o_lora_rank,
/// o_group_count]` — is the same bytes as the 2-D form the shipped GGUF uses, and loads.
#[test]
fn synthetic_deepseek4_accepts_a_three_d_output_projection() {
    let d = dsv4_dims();
    let mut m = deepseek4_model();
    for t in m.tensors.iter_mut() {
        if t.name.ends_with("attn_output_a.weight") {
            t.shape = vec![
                d.n_head * d.head_dim / d.o_group_count,
                d.o_lora_rank,
                d.o_group_count,
            ];
        }
    }
    // The same bytes, so the same logits as the 2-D form.
    assert_eq!(
        dsv4_generates("ds4-wo-a-3d", &m),
        dsv4_generates("ds4-wo-a-2d", &deepseek4_model())
    );
}

/// The three `compress_ratio` tiers really do change which tensors a layer carries — the direction
/// the sweep above cannot show, because it only ever removes what the fixture already declared.
///
/// Flipping one layer's ratio while leaving its tensors alone makes the file inconsistent in a way
/// only a loader that READS the ratio can notice, and the tensor it then names says which tier it
/// switched to.
#[test]
fn synthetic_deepseek4_compress_ratio_picks_the_layer_tensor_set() {
    let base = dsv4_dims();
    // Each case relabels ONE layer by exactly one tier and names the tensor that tier adds:
    // 0 → 128 adds the attention compressor (layer 0 carries none), and 128 → 4 adds the indexer
    // set on top of a compressor layer 2 already has — so each failure names the tier's OWN tensor
    // rather than one it shares with the tier below.
    for (l, ratio, want) in [
        (0usize, 128usize, "blk.0.attn_compressor_kv.weight"),
        (2, 4, "blk.2.indexer.proj.weight"),
    ] {
        let mut ratios = base.compress_ratios.clone();
        ratios[l] = ratio;
        // Keep the TENSORS the original ratio gave that layer by building the file from the
        // unmodified dims and rewriting only the metadata array.
        let mut m = deepseek4_model();
        for (k, v) in m.meta.iter_mut() {
            if k == "deepseek4.attention.compress_ratios" {
                *v = Meta::I32Arr(ratios.iter().map(|r| *r as i32).collect());
            }
        }
        // A ratio-4 compressor is twice as wide as a ratio-128 one, so a 128 → 4 relabel is
        // refused at the compressor's width before the indexer is ever asked for. Give layer 2
        // the ratio-4 compressor shapes, so the indexer set is the ONLY thing the file lacks.
        if ratio == 4 {
            let coff = Dsv4Dims::coff(ratio);
            for t in m.tensors.iter_mut() {
                let Some(role) = t.name.strip_prefix(&format!("blk.{l}.")) else {
                    continue;
                };
                match role {
                    "attn_compressor_kv.weight" | "attn_compressor_gate.weight" => {
                        t.shape = vec![base.n_embd, coff * base.head_dim];
                    }
                    "attn_compressor_ape.weight" => t.shape = vec![coff * base.head_dim, ratio],
                    _ => {}
                }
            }
        }
        let err = dsv4_err(&format!("ds4-relabel-{l}-as-{ratio}"), &m);
        println!("deepseek4 layer {l} relabelled ratio {ratio}: {err}");
        assert!(
            err.contains(want),
            "a layer at ratio {ratio} must demand {want}, got: {err}"
        );
    }
    // Without that rewrite the relabel is caught one tensor earlier, at the compressor's width —
    // the ratio decides tensor SHAPES as well as which tensors a layer has.
    let mut ratios = base.compress_ratios.clone();
    ratios[2] = 4;
    let mut m = deepseek4_model();
    for (k, v) in m.meta.iter_mut() {
        if k == "deepseek4.attention.compress_ratios" {
            *v = Meta::I32Arr(ratios.iter().map(|r| *r as i32).collect());
        }
    }
    let err = dsv4_err("ds4-relabel-2-as-4-narrow", &m);
    assert!(
        err.contains("weight blk.2.attn_compressor_kv.weight has shape")
            && err.contains("metadata implies"),
        "a ratio-128 compressor under a ratio-4 label must be refused at its width, got: {err}"
    );
    // And the converse: relabel a ratio-4 layer as 0 and its indexer set is no longer asked for, so
    // the model generates even though those tensors are still sitting in the file unread.
    let mut ratios = base.compress_ratios.clone();
    ratios[1] = 0;
    let mut m = deepseek4_model();
    for (k, v) in m.meta.iter_mut() {
        if k == "deepseek4.attention.compress_ratios" {
            *v = Meta::I32Arr(ratios.iter().map(|r| *r as i32).collect());
        }
    }
    dsv4_generates("ds4-ratio4-as-0", &m);
}

/// `hash_layer_count` decides `ffn_gate_tid2eid` vs `exp_probs_b`, per layer and exclusively.
/// Widening it by one makes the loader ask a bias-carrying layer for the table it does not have.
#[test]
fn synthetic_deepseek4_hash_layer_count_picks_the_router_table() {
    let d = Dsv4Dims {
        hash_layer_count: dsv4_dims().hash_layer_count + 1,
        ..dsv4_dims()
    };
    // Build the file at the ORIGINAL count so layer 2 still carries `exp_probs_b`, then claim the
    // wider count in metadata.
    let mut m = deepseek4_model();
    for (k, v) in m.meta.iter_mut() {
        if k == "deepseek4.hash_layer_count" {
            *v = Meta::U32(d.hash_layer_count as u32);
        }
    }
    let err = dsv4_err("ds4-hash-wide", &m);
    println!("deepseek4 with hash_layer_count widened by one: {err}");
    assert!(
        err.contains("blk.2.ffn_gate_tid2eid.weight"),
        "a hash-routed layer must demand its tid2eid table, got: {err}"
    );

    // Narrowing it the other way: layer 1 then wants the bias it does not carry.
    let mut m = deepseek4_model();
    for (k, v) in m.meta.iter_mut() {
        if k == "deepseek4.hash_layer_count" {
            *v = Meta::U32(1);
        }
    }
    let err = dsv4_err("ds4-hash-narrow", &m);
    println!("deepseek4 with hash_layer_count narrowed by one: {err}");
    assert!(
        err.contains("blk.1.exp_probs_b.bias"),
        "a non-hash layer must demand its router bias, got: {err}"
    );
}

/// **Only `{0, 4, 128}` are accepted.** `deepseek4.cpp::load_arch_tensors` throws on anything else,
/// and it has to: the ratio decides which tensors the layer HAS, so an unknown value is not a
/// wider variant of a known one to be rounded toward.
#[test]
fn synthetic_deepseek4_rejects_an_unknown_compress_ratio() {
    for bad in [1i32, 8, 64, 127, 129, -4] {
        let mut m = deepseek4_model();
        for (k, v) in m.meta.iter_mut() {
            if k == "deepseek4.attention.compress_ratios" {
                let mut ratios: Vec<i32> = dsv4_dims()
                    .compress_ratios
                    .iter()
                    .map(|r| *r as i32)
                    .collect();
                ratios[2] = bad;
                *v = Meta::I32Arr(ratios);
            }
        }
        let err = config_err(&format!("ds4-ratio-{bad}"), &m);
        println!("deepseek4 with compress_ratios[2] = {bad}: {err}");
        assert!(
            err.contains("deepseek4.attention.compress_ratios[2]")
                && err.contains("is not one of 0, 4, 128"),
            "an unknown compression ratio must be refused naming the layer, got: {err}"
        );
    }
}

/// **`compress_ratios` must cover every layer.** The reference reads the array length first and
/// throws when it is shorter than `block_count`, because `load_arch_tensors` then indexes `[il]`
/// for every layer — a short array would leave the tail of the model reading past the end.
#[test]
fn synthetic_deepseek4_rejects_a_short_compress_ratios() {
    let mut m = deepseek4_model();
    for (k, v) in m.meta.iter_mut() {
        if k == "deepseek4.attention.compress_ratios" {
            *v = Meta::I32Arr(vec![0, 4, 128]); // 3 entries for 5 layers
        }
    }
    let err = config_err("ds4-ratios-short", &m);
    println!("deepseek4 with a short compress_ratios: {err}");
    assert_eq!(
        err,
        "deepseek4.attention.compress_ratios is shorter than block_count: 3 entries for 5 layers"
    );

    // A LONGER array is fine — the extra entries are simply unused, matching the reference's `<`.
    let mut m = deepseek4_model();
    for (k, v) in m.meta.iter_mut() {
        if k == "deepseek4.attention.compress_ratios" {
            *v = Meta::I32Arr(vec![0, 4, 128, 4, 0, 128, 0]);
        }
    }
    let tmp = TempGguf::write("ds4-ratios-long", &m);
    let g = infr_gguf::Gguf::open(tmp.path()).expect("open synthetic GGUF");
    let cfg = infr_llama::Config::from_gguf(&g).expect("a longer compress_ratios is accepted");
    assert_eq!(cfg.compress_ratios, dsv4_dims().compress_ratios);
}

/// **sqrt-softplus gating is mandatory.** Every other `expert_gating_func` names a DIFFERENT
/// routing function, and defaulting or approximating one would re-route silently — which is why
/// `deepseek4.cpp` throws rather than falling back.
#[test]
fn synthetic_deepseek4_requires_sqrt_softplus_gating() {
    for gf in [0u32, 1, 2, 3, 5] {
        let d = Dsv4Dims {
            expert_gating_func: gf,
            ..dsv4_dims()
        };
        let err = config_err(&format!("ds4-gating-{gf}"), &dsv4_model(&d));
        println!("deepseek4 with expert_gating_func = {gf}: {err}");
        assert_eq!(
            err,
            format!(
                "deepseek4 requires sqrt-softplus MoE scoring \
                 (deepseek4.expert_gating_func=4); got {gf}"
            )
        );
    }
}

/// The keys `deepseek4.cpp::load_arch_hparams` reads with a plain `get_key`. Every one of them is
/// either a tensor dimension or a routing input whose absence the shared parses below would paper
/// over with a default that is wrong in a way nothing downstream can detect — `expert_weights_scale`
/// would default to unscaled.
#[test]
fn synthetic_deepseek4_mandatory_keys_are_required() {
    for key in [
        "attention.layer_norm_rms_epsilon",
        "attention.q_lora_rank",
        "attention.sliding_window",
        "attention.output_group_count",
        "attention.output_lora_rank",
        "attention.compress_rope_freq_base",
        "attention.compress_ratios",
        "attention.indexer.head_count",
        "attention.indexer.key_length",
        "attention.indexer.top_k",
        "hyper_connection.count",
        "hyper_connection.sinkhorn_iterations",
        "hyper_connection.epsilon",
        "hash_layer_count",
        "expert_gating_func",
        "expert_feed_forward_length",
        "expert_shared_count",
        "expert_weights_scale",
        "expert_weights_norm",
        "swiglu_clamp_exp",
    ] {
        let full = format!("deepseek4.{key}");
        let err = config_err(
            &format!("ds4-nokey-{}", key.replace('.', "-")),
            &without_meta(deepseek4_model(), &full),
        );
        println!("deepseek4 without {full}: {err}");
        assert!(
            err.contains(&full),
            "a deepseek4 GGUF without {full} must be refused naming it, got: {err}"
        );
    }
}

/// Mistyped DeepSeek V4 metadata keys must be refused naming the key and stating the type mismatch
/// rather than falling back to defaults (e.g. disabling SwiGLU clamping, dropping the shared
/// expert, or treating `expert_weights_norm = 1` as `false`).
#[test]
fn synthetic_deepseek4_mistyped_keys_are_refused() {
    let set_meta = |mut m: SyntheticModel, key: &str, val: Meta| -> SyntheticModel {
        if let Some((_, existing)) = m.meta.iter_mut().find(|(k, _)| k == key) {
            *existing = val;
        } else {
            m.meta.push((key.to_string(), val));
            m.meta.sort_by(|a, b| a.0.cmp(&b.0));
        }
        m
    };
    let n_layer = dsv4_dims().n_layer();
    let cases: Vec<(&str, &str, Meta)> = vec![
        (
            "clamp-exp-str-arr",
            "swiglu_clamp_exp",
            Meta::StrArr(vec!["bad".into(); n_layer]),
        ),
        (
            "clamp-exp-bool-arr",
            "swiglu_clamp_exp",
            Meta::BoolArr(vec![true; n_layer]),
        ),
        ("clamp-exp-str", "swiglu_clamp_exp", Meta::Str("7.0".into())),
        (
            "clamp-shexp-str",
            "swiglu_clamp_shexp",
            Meta::Str("7.0".into()),
        ),
        (
            "clamp-shexp-str-arr",
            "swiglu_clamp_shexp",
            Meta::StrArr(vec!["bad".into(); n_layer]),
        ),
        ("weights-norm-u32", "expert_weights_norm", Meta::U32(1)),
        (
            "rms-eps-str",
            "attention.layer_norm_rms_epsilon",
            Meta::Str("1e-5".into()),
        ),
        (
            "exp-ff-str",
            "expert_feed_forward_length",
            Meta::Str("32".into()),
        ),
        (
            "shared-count-str",
            "expert_shared_count",
            Meta::Str("1".into()),
        ),
        (
            "weights-scale-str",
            "expert_weights_scale",
            Meta::Str("2.5".into()),
        ),
        (
            "hc-count-str",
            "hyper_connection.count",
            Meta::Str("4".into()),
        ),
        (
            "hc-eps-str",
            "hyper_connection.epsilon",
            Meta::Str("1e-5".into()),
        ),
    ];
    for (tag, key, val) in cases {
        let full = format!("deepseek4.{key}");
        let err = config_err(
            &format!("ds4-mistyped-{tag}"),
            &set_meta(deepseek4_model(), &full, val),
        );
        assert!(
            err.contains(&full) && err.contains("not a"),
            "mistyped {full} ({tag}) must be refused naming the key and type mismatch, got: {err}"
        );
    }
}

/// `deepseek4` with `rope.scaling.*` keys — the canonical fixture plus the keys, rather than the
/// keys in the fixture itself, so every other V4 test keeps reading a file without them.
fn dsv4_model_with_scaling(keys: Vec<(&str, Meta)>) -> SyntheticModel {
    let mut m = deepseek4_model();
    for (k, v) in keys {
        m.meta.push((format!("deepseek4.{k}"), v));
    }
    m.meta.sort_by(|a, b| a.0.cmp(&b.0));
    m
}

/// The rope-scaling keys are read for `deepseek4`, by the generic loader's rules: `type`,
/// `factor` and `original_context_length` are used, while the beta corners and
/// `rope.scaling.attn_factor` are not (no V4 loader key reads them, and `deepseek4.cpp` passes
/// its own attention factor). The fixture's rope is 16 dims at compress base 40000, so with an
/// original context of 65536 ggml's truncated corr dims are `[floor 4.37…, ceil 6.99…] = [4, 7]`
/// at the default betas, and the divisors are `1 / (fs + (1 − fs)·ramp)` with `fs = 1/16` and
/// `ramp = 1 − clamp((p − 4)/3, 0, 1)`: 1 up to pair 4, then 16/11, 8/3, 16. A `yarn_beta_fast`
/// of 4 would move the start corner to 5 (floor 5.94…) and make pair 5 unscaled, so pair 5 is
/// what shows the declared beta was ignored.
#[test]
fn synthetic_deepseek4_rope_scaling_keys_are_read() {
    let yarn = || {
        vec![
            ("rope.scaling.type", Meta::Str("yarn".into())),
            ("rope.scaling.factor", Meta::F32(16.0)),
            ("rope.scaling.original_context_length", Meta::U32(65536)),
        ]
    };
    let cfg_of = |tag: &str, m: &SyntheticModel| {
        let tmp = TempGguf::write(tag, m);
        let g = infr_gguf::Gguf::open(tmp.path()).expect("open synthetic GGUF");
        infr_llama::Config::from_gguf(&g).expect("Config::from_gguf")
    };

    let mut keys = yarn();
    keys.push(("rope.scaling.yarn_beta_fast", Meta::F32(4.0)));
    keys.push(("rope.scaling.attn_factor", Meta::F32(3.0)));
    let cfg = cfg_of("ds4-yarn", &dsv4_model_with_scaling(keys));
    assert!(cfg.rope_scaling_yarn);
    assert_eq!(cfg.rope_scaling_factor, 16.0);
    assert_eq!(cfg.rope_scaling_orig_ctx, 65536);
    assert_eq!(
        (cfg.rope_yarn_beta_fast, cfg.rope_yarn_beta_slow),
        (32.0, 1.0)
    );
    assert_eq!(cfg.rope_attn_factor, 1.0);
    let want = [1.0, 1.0, 1.0, 1.0, 1.0, 16.0 / 11.0, 8.0 / 3.0, 16.0];
    let got = cfg.dsv4_compressed_rope_divisors().expect("deepseek4");
    assert_eq!(got.len(), want.len());
    for (p, (g, w)) in got.iter().zip(want).enumerate() {
        assert!((g - w).abs() <= 1e-6 * w, "pair {p}: got {g}, want {w}");
    }

    // "none" forces `freq_scale = 1` whatever the factor; no type at all means "linear", whose
    // factor divides every pair alike; and a type the reference does not know is refused.
    let mut none = yarn();
    none[0].1 = Meta::Str("none".into());
    let cfg = cfg_of("ds4-rope-none", &dsv4_model_with_scaling(none));
    assert_eq!(cfg.dsv4_compressed_rope_divisors(), Some(vec![1.0; 8]));
    let linear = yarn().split_off(1);
    let cfg = cfg_of("ds4-rope-linear", &dsv4_model_with_scaling(linear));
    assert!(!cfg.rope_scaling_yarn);
    assert_eq!(cfg.dsv4_compressed_rope_divisors(), Some(vec![16.0; 8]));
    let mut odd = yarn();
    odd[0].1 = Meta::Str("ntk".into());
    let err = config_err("ds4-rope-ntk", &dsv4_model_with_scaling(odd));
    assert!(
        err.contains("deepseek4.rope.scaling.type"),
        "an unknown rope scaling type must be refused naming the key, got: {err}"
    );
}

/// **Every tier generates on the CPU, and a CSA layer whose indexer cannot rope is refused by
/// name.** The canonical fixture (ratios 0, 4, 128, 4, 0) generates; `synthetic_deepseek4_llama_cpp.rs`
/// scores every tier against llama.cpp. An indexer head narrower than the rope tail every head of
/// a compressed layer rotates would otherwise reach a rope that asserts, so the file is refused at
/// load, naming both keys.
#[test]
fn synthetic_deepseek4_csa_layer_generates_unless_its_indexer_cannot_rope() {
    dsv4_generates("ds4-csa", &deepseek4_model());
    let d = dsv4_dims();
    let err = dsv4_err(
        "ds4-indexer-narrow",
        &dsv4_model(&Dsv4Dims {
            indexer: IndexerDims {
                head_size: d.rope_dim / 2,
                ..dsv4_indexer()
            },
            ..dsv4_dims()
        }),
    );
    println!("deepseek4 narrow indexer: {err}");
    assert_eq!(
        err,
        format!(
            "deepseek4.attention.indexer.key_length = {} is narrower than \
             deepseek4.rope.dimension_count = {}",
            d.rope_dim / 2,
            d.rope_dim
        )
    );
}

/// **A compressed V4 layer is refused on Vulkan, loudly.** The compressed tiers' graphs have been
/// checked against llama.cpp on the CPU only; until a GPU run is checked against them
/// (`docs/plan/deepseek-v4-compressed.md`) a GPU backend must refuse the model by name rather
/// than run it unverified, and say how to select the CPU. The refusal comes before the weight
/// upload, which the GPU binder would otherwise run. Both tiers: an HCA-only file, and the
/// canonical one, whose first compressed layer is a CSA layer.
#[cfg(not(target_os = "macos"))]
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn gpu_synthetic_deepseek4_refuses_a_compressed_layer_on_vulkan() {
    let _lk = gpu_serial_lock();
    let mut hca = dsv4_dims();
    hca.compress_ratios = vec![0, 0, 128, 0, 0];
    hca.hash_layer_count = 0;
    for (tag, d, want) in [
        ("ds4-hca-vk", hca, "layer 2 has compress_ratio 128"),
        ("ds4-csa-vk", dsv4_dims(), "layer 1 has compress_ratio 4"),
    ] {
        let tmp = TempGguf::write(tag, &dsv4_model(&d));
        let err = match load(&tmp).prefill_logits_vulkan(PROMPT) {
            Ok(logits) => panic!("Vulkan ran a compressed V4 layer: {logits:?}"),
            Err(e) => format!("{e:#}"),
        };
        println!("deepseek4 {tag}: {err}");
        assert!(
            err.contains(&format!("{want}: the compressed tiers run on the CPU"))
                && err.contains("this is the vulkan backend")
                && err.contains("`--dev cpu`, `INFR_DEV=cpu`"),
            "the Vulkan refusal must name the layer and the backend, got: {err}"
        );
    }
}

/// **A `ffn_gate_tid2eid` that is not `[n_expert_used, vocab]` is refused.** The gather indexes
/// the table by TOKEN ID with no clamp, exactly as `Op::EmbedGather` indexes `token_embd`, so a
/// short or transposed table would read the wrong row — or past the end of the tensor.
#[test]
fn synthetic_deepseek4_refuses_a_mis_shaped_routing_table() {
    let mut d = dsv4_hash_dims();
    // Ratio 0 everywhere, so the compressed-tier refusal cannot be what fires.
    d.compress_ratios = vec![0; d.n_layer()];
    let mut m = dsv4_model(&d);
    // Halve the row count: still a valid i32 tensor, still `n_used`-wide rows.
    for t in m.tensors.iter_mut() {
        if t.name.ends_with("ffn_gate_tid2eid.weight") {
            t.shape = vec![d.n_used, d.vocab / 2];
            t.fill = Fill::ExpertIds(d.n_expert);
        }
    }
    let err = dsv4_err("ds4-short-tid2eid", &m);
    println!("deepseek4 short routing table: {err}");
    assert!(
        err.contains("weight blk.0.ffn_gate_tid2eid.weight has shape")
            && err.contains(&format!("metadata implies [{}, {}]", d.n_used, d.vocab)),
        "a short routing table must be refused naming the shape it needs, got: {err}"
    );
}

// ─── deepseek4 ratio 0: the tier that GENERATES ──────────────────────────────────
//
// `generate_dense_backend` emits `compress_ratio == 0` layers end to end: hyper-connections
// wrapping both sublayers, MQA attention with a weightless per-head Q norm, a `[nope | rope]` tail
// rope, attention sinks, a de-roped grouped low-rank output projection, and sqrt-softplus MoE with
// the per-layer SwiGLU clamps under EITHER routing — the `exp_probs_b` router bias, or the
// `ffn_gate_tid2eid` hash table gathered by `Op::GatherI32`. Everything below drives that through
// the real loader and the real seam, on CPU unconditionally and on Vulkan behind `#[ignore]`.

/// The all-ratio-0 V4 fixture. Everything is [`dsv4_dims`] verbatim except the two things the emit
/// refuses: every layer's compression ratio is 0, and no layer is hash-routed.
///
/// What it deliberately does NOT simplify, because each would leave a path untested:
/// `o_group_count` stays 2 (a 1 would make the grouped output projection's `w_off` a check that
/// cannot fail), `hc_mult` stays 2 (a 1 makes almost every Sinkhorn detail inert — see
/// `docs/backlog/dsv4-hyperconnect-ops.md`), the per-layer SwiGLU clamps stay all-different,
/// `head_dim` stays 48 where `n_embd / n_head` is 32, and `rope_dim` (16) stays well below
/// `head_dim` so the `[nope | rope]` split is a real split.
fn dsv4_ratio0_dims() -> Dsv4Dims {
    let base = dsv4_dims();
    Dsv4Dims {
        compress_ratios: vec![0; base.n_layer()],
        hash_layer_count: 0,
        ..base
    }
}

fn dsv4_ratio0_model() -> SyntheticModel {
    dsv4_model(&dsv4_ratio0_dims())
}

// ─── deepseek4 hash-routed MoE ────────────────────────────────────────────────────
//
// A hash-routed layer takes its experts from `blk.N.ffn_gate_tid2eid` — an i32
// `[n_expert_used, n_vocab]` table indexed by TOKEN ID — instead of the router's top-k.
// `Op::GatherI32` produces the `[batch, n_expert_used]` selection and `Op::MoeFfn::expert_ids`
// runs it. The router still runs: the routing WEIGHTS are its own sqrt-softplus probs at the
// hash-chosen experts (`seam_op_parity/moe.rs`'s `moe_hash_routing_parity` pins that arithmetic; what
// is pinned HERE is that the whole-model emit reads the right table row for the right token).
//
// Every test below is built so that it CANNOT pass if the emit fell back to `expert_ids: None`:
// each pair of files differs in the routing table and in nothing else, so an emit that never reads
// the table produces two bit-identical runs.

/// The all-ratio-0, ALL-HASH-ROUTED V4 fixture: [`dsv4_ratio0_dims`] with every layer taking its
/// experts from `ffn_gate_tid2eid`. `hash_layer_count == n_layer` means no layer carries an
/// `exp_probs_b` at all, so nothing here can be passing on the bias-routed path by accident.
fn dsv4_hash_dims() -> Dsv4Dims {
    let base = dsv4_ratio0_dims();
    Dsv4Dims {
        hash_layer_count: base.n_layer(),
        ..base
    }
}

/// A `ffn_gate_tid2eid` fill of `d` whose row for token `t` names `pick(t)` — the same
/// `[n_used, vocab]` table every hash layer of the fixture gets.
fn dsv4_tid2eid(d: &Dsv4Dims, pick: impl Fn(usize) -> Vec<i32>) -> Fill {
    let mut v = Vec::with_capacity(d.n_used * d.vocab);
    for t in 0..d.vocab {
        let row = pick(t);
        assert_eq!(row.len(), d.n_used, "a table row is n_expert_used wide");
        assert!(
            row.iter().all(|&e| (0..d.n_expert as i32).contains(&e)),
            "expert id out of range: {row:?}"
        );
        v.extend(row);
    }
    Fill::ExactIds(v)
}

/// The three all-hash V4 files the token-id-indexing check compares, as
/// `(inside, outside, [base, bumped_inside, bumped_outside])`. They differ in `ffn_gate_tid2eid`
/// and in NOTHING else, which is what makes the comparison a check on the gather rather than on
/// the model: an emit that never reads the table returns three identical runs.
///
/// The baseline routes token `t` to experts `{t, t+1} mod n_expert`, so the selection is
/// token-dependent before anything is perturbed; each perturbation rotates ONE token's row by one
/// expert — `inside` is a token the shared [`PROMPT`] contains, `outside` one it never does.
fn dsv4_hash_row_variants(d: &Dsv4Dims) -> (usize, usize, [SyntheticModel; 3]) {
    let inside = PROMPT[PROMPT.len() - 1] as usize;
    let outside = (0..d.vocab)
        .find(|t| !PROMPT.contains(&(*t as u32)))
        .expect("the fixture's vocab is wider than the prompt");
    let row = |t: usize, target: Option<usize>| -> Vec<i32> {
        let bump = i32::from(target == Some(t));
        (0..d.n_used)
            .map(|k| ((t + k) as i32 + bump).rem_euclid(d.n_expert as i32))
            .collect()
    };
    let model = |target: Option<usize>| {
        with_fill(
            dsv4_model(d),
            "ffn_gate_tid2eid.weight",
            dsv4_tid2eid(d, |t| row(t, target)),
        )
    };
    (
        inside,
        outside,
        [model(None), model(Some(inside)), model(Some(outside))],
    )
}

/// **The hash table drives the selection, and it is read BY TOKEN ID.** Two halves, and the second
/// is what makes the first mean something:
///
/// 1. Changing the table row of a token that IS in the prompt moves the logits — the gather ran and
///    its value reached the experts.
/// 2. Changing the table row of a token that is NOT in the prompt is EXACTLY inert — the gather
///    read that token's row and no other. A gather that ignored `ids` (a constant row, row 0, a
///    whole-table reduction) fails this half while passing the first.
///
/// Neither half can pass on a `expert_ids: None` emit: the three files differ only in
/// `ffn_gate_tid2eid`, so an emit that never reads it makes all three runs bit-identical and
/// half (1) goes red.
#[test]
fn synthetic_deepseek4_hash_table_is_read_by_token_id() {
    let d = dsv4_hash_dims();
    let (inside, outside, m) = dsv4_hash_row_variants(&d);
    let plain = cpu_logits("ds4-hash-base", &m[0]);
    let moved = cpu_logits("ds4-hash-inside", &m[1]);
    let inert = cpu_logits("ds4-hash-outside", &m[2]);
    assert!(
        plain.iter().all(|v| v.is_finite()),
        "non-finite logit in the hash-routed V4 prefill: {plain:?}"
    );
    assert_moves(
        &format!("deepseek4 tid2eid row for prompt token {inside}"),
        &plain,
        &moved,
        "the ffn_gate_tid2eid gather (a top-k fallback never reads the table at all)",
    );
    let dv = max_abs_diff(&plain, &inert);
    println!(
        "deepseek4 tid2eid row for non-prompt token {outside}: max|Δ| = {dv:e} (logit rms {:e})",
        rms(&plain)
    );
    assert_eq!(
        dv, 0.0,
        "changing the table row of token {outside}, which the prompt never contains, moved the \
         logits — the gather is not indexing the table by token id"
    );
}

/// **Hash routing picks experts the router's own top-k does not.** Three tables naming three
/// different constant expert pairs, plus a top-k control: the control is the same model with
/// `hash_layer_count = 0` and an all-zero `exp_probs_b`, i.e. plain top-k over the same router.
///
/// Top-k picks ONE pair per token, so at most one of the three hash variants can agree with the
/// control — hence the `>= 2` bound, which is exactly what "the selection does not come from the
/// router" means here and is falsifiable: on a `expert_ids: None` emit all three variants ARE the
/// control and the count is 0.
#[test]
fn synthetic_deepseek4_hash_routing_overrides_the_router_topk() {
    let d = dsv4_hash_dims();
    let pairs: [[i32; 2]; 3] = [[0, 1], [2, 3], [1, 2]];
    assert_eq!(
        d.n_used, 2,
        "the constant pairs below are n_expert_used wide"
    );
    let runs: Vec<Vec<f32>> = pairs
        .iter()
        .enumerate()
        .map(|(i, p)| {
            let fill = dsv4_tid2eid(&d, |_| p.to_vec());
            cpu_logits(
                &format!("ds4-hash-pair{i}"),
                &with_fill(dsv4_model(&d), "ffn_gate_tid2eid.weight", fill),
            )
        })
        .collect();

    // Every pair of variants must differ: the tables are the only difference between the files.
    for (i, a) in runs.iter().enumerate() {
        for (j, b) in runs.iter().enumerate().skip(i + 1) {
            assert_moves(
                &format!("deepseek4 hash pair {:?} vs {:?}", pairs[i], pairs[j]),
                a,
                b,
                "the ffn_gate_tid2eid selection",
            );
        }
    }

    // The top-k control: same dims, bias routing with a ZERO bias, so selection is the router's
    // own ranking with nothing added.
    let mut ctl_dims = d.clone();
    ctl_dims.hash_layer_count = 0;
    let control = cpu_logits(
        "ds4-hash-topk-control",
        &with_fill(
            dsv4_model(&ctl_dims),
            "exp_probs_b.bias",
            Fill::Exact(vec![0.0; d.n_expert]),
        ),
    );
    let differing = runs
        .iter()
        .enumerate()
        .filter(|(i, r)| {
            let dv = max_abs_diff(r, &control);
            println!(
                "deepseek4 hash pair {:?} vs router top-k: max|Δ| = {dv:e}",
                pairs[*i]
            );
            dv > 0.01 * rms(&control).max(rms(r))
        })
        .count();
    assert!(
        differing >= 2,
        "only {differing} of the three constant hash tables routed differently from the router's \
         own top-k — top-k picks one pair per token, so at least two must differ; this is what \
         goes to 0 if the emit ignores the table and re-runs top-k"
    );
    assert!(
        rms(&control) > 1e-3,
        "the top-k control produced degenerate logits, so the comparison proves nothing"
    );
}

/// **A ratio-0 V4 model generates.** The end-to-end claim: the real loader, the real `wload`/`wpush`
/// lockstep and the real emit produce finite, non-degenerate logits on the CPU reference backend.
///
/// The all-equal check matters as much as the finiteness one: a hyper-connection wrap that zeroed
/// the residual, or a SwiGLU clamp applied with a `Some(0.0)` limit, both produce a perfectly
/// finite constant vector.
#[test]
fn synthetic_deepseek4_ratio0_prefill_is_finite() {
    let d = dsv4_ratio0_dims();
    let logits = cpu_logits("ds4-r0", &dsv4_ratio0_model());
    assert_eq!(logits.len(), d.vocab, "one logit per vocab entry");
    assert!(
        logits.iter().all(|v| v.is_finite()),
        "non-finite logit in the ratio-0 V4 prefill: {logits:?}"
    );
    let lo = logits.iter().copied().fold(f32::INFINITY, f32::min);
    let hi = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    println!(
        "deepseek4 ratio-0 logits: min {lo:e} max {hi:e} rms {:e}",
        rms(&logits)
    );
    assert!(
        hi - lo > 1e-3,
        "the ratio-0 V4 logits are constant (min {lo:e}, max {hi:e}) — a collapsed residual and a \
         zero-limit SwiGLU clamp both look exactly like this"
    );
}

/// **The V KV-cache type does not reach deepseek4.** V4 has no V cache (its attention reads the
/// K cache as V), so `INFR_KV_TYPE_V` must change nothing: these runs set it to formats the CPU
/// backend accepts at this head width — `turbo3` (a 128-wide WHT group), `q4_0` (32-blocks) and
/// `f32` — and each must reproduce the default run bit for bit. Head dim 128 so every one of
/// them passes the runner's format gates and is really requested, not quietly downgraded.
///
/// Before the V side followed K, a V format still declared a per-layer placeholder Input in
/// that dtype, which the CPU executor loaded and dequantized each step: `turbo3` panicked in
/// the host dequant.
#[test]
fn synthetic_deepseek4_v_kv_type_is_ignored() {
    let d = Dsv4Dims {
        head_dim: 128,
        ..dsv4_ratio0_dims()
    };
    let tmp = TempGguf::write("ds4-vtype", &dsv4_model(&d));
    let run = |v: Option<infr_core::DType>| {
        let ec = infr_llama::EngineConfig {
            kv: infr_core::config::KvCfg {
                type_v: v,
                type_v_specified: v.is_some(),
                ..Default::default()
            },
            ..Default::default()
        };
        infr_llama::SeamModel::load_with(tmp.path(), None, std::sync::Arc::new(ec))
            .expect("synthetic model load")
            .prefill_logits_cpu(PROMPT)
            .expect("cpu prefill")
    };
    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    let base = run(None);
    assert!(
        rms(&base) > 1e-3,
        "degenerate logits (rms {:e})",
        rms(&base)
    );
    for dt in [
        infr_core::DType::Turbo3,
        infr_core::DType::Q4_0,
        infr_core::DType::F32,
    ] {
        assert_eq!(
            bits(&run(Some(dt))),
            bits(&base),
            "INFR_KV_TYPE_V={dt:?} changed deepseek4's logits"
        );
    }
}

/// **The cross-stream Sinkhorn mixing is load-bearing.** Two files identical in every tensor except
/// the `comb` chunk of the per-layer hyper-connection `base` vectors, which is the ONLY part of the
/// wrap that has anything to mix: with the residual stream collapsed to one, `comb` is a 1x1 matrix
/// whose Sinkhorn normalisation divides it by itself, so the perturbation would be exactly inert
/// and the two runs identical.
///
/// The baseline is a flat all-zero `base` rather than the fixture's random one, so the two variants
/// differ in `hc_mult*hc_mult` numbers and in nothing else — including the `pre` and `post` chunks,
/// which are byte-identical in both.
///
/// The `hc_mult = 1` arm is the CONTROL that makes the assertion falsifiable rather than decorative:
/// the same perturbation, on the same emit, with one residual stream, must be EXACTLY inert. If it
/// moved anything there, the `hc_mult = 2` arm would be measuring something other than stream
/// mixing; if the emit collapsed the streams, the `hc_mult = 2` arm would go inert too.
#[test]
fn synthetic_deepseek4_stream_mixing_is_load_bearing() {
    // `comb`'s chunk starts at `2*hc` and its flat index is `dst + hc*src`. At hc=2, bump ONE
    // off-diagonal entry (dst=1, src=0) — the softmax over `dst` then pushes stream 0's mass onto
    // stream 1. At hc=1 the chunk is the single entry `2*hc + 0`, and Sinkhorn's normalisation of a
    // 1x1 matrix divides it by itself, so no value there can reach the output.
    let pair = |hc_mult: usize| -> (SyntheticModel, SyntheticModel) {
        let d = Dsv4Dims {
            hc_mult,
            ..dsv4_ratio0_dims()
        };
        let base_fill = |bump: bool| {
            let mut v = vec![0.0f32; d.hc_mix_dim()];
            if bump {
                v[2 * hc_mult + usize::from(hc_mult > 1)] = 4.0;
            }
            Fill::Exact(v)
        };
        let variant = |bump: bool| {
            let m = with_fill(dsv4_model(&d), "hc_attn_base.weight", base_fill(bump));
            with_fill(m, "hc_ffn_base.weight", base_fill(bump))
        };
        (variant(false), variant(true))
    };

    let (flat, bumped) = pair(dsv4_ratio0_dims().hc_mult);
    // The premise: the two files differ in the comb chunk and nowhere else.
    let diffs: Vec<String> = weights_of(&flat)
        .into_iter()
        .zip(weights_of(&bumped))
        .filter(|((_, a), (_, b))| a != b)
        .map(|((n, _), _)| n)
        .collect();
    assert_eq!(
        diffs.len(),
        2 * dsv4_ratio0_dims().n_layer(),
        "only the per-layer hc base vectors may differ, got: {diffs:?}"
    );
    let a = cpu_logits("ds4-hc-flat", &flat);
    let b = cpu_logits("ds4-hc-comb", &bumped);
    assert_moves(
        "deepseek4 comb bump",
        &a,
        &b,
        "the cross-stream Sinkhorn mixing (`comb`), which is inert on a single residual stream",
    );

    // The control: one stream, same perturbation, bit-identical output.
    let (flat1, bumped1) = pair(1);
    let a1 = cpu_logits("ds4-hc1-flat", &flat1);
    let b1 = cpu_logits("ds4-hc1-comb", &bumped1);
    let d1 = max_abs_diff(&a1, &b1);
    println!(
        "deepseek4 comb bump at hc_mult=1: max|Δ| = {d1:e} (logit rms {:e})",
        rms(&a1)
    );
    assert_eq!(
        d1, 0.0,
        "at hc_mult=1 the comb chunk has nothing to mix and Sinkhorn normalises it away, so this \
         perturbation must be EXACTLY inert — a non-zero difference means the hc_mult=2 arm above \
         is measuring some other sensitivity to the same bytes"
    );
    assert!(
        rms(&a1) > 1e-3,
        "the hc_mult=1 control produced degenerate logits, so its inertness proves nothing"
    );
}

/// The ratio-0 fixture twice over, differing ONLY in how every `ffn_gate_inp` router is stored:
/// f32, and bf16 — the shipped V4 file's router dtype. Both carry the same bf16-representable
/// values, so any difference between the two runs is the bf16 read, not the rounding.
fn dsv4_router_dtype_pair() -> (SyntheticModel, SyntheticModel) {
    let (mut f32_router, mut bf16_router) = (dsv4_ratio0_model(), dsv4_ratio0_model());
    for (a, b) in f32_router
        .tensors
        .iter_mut()
        .zip(bf16_router.tensors.iter_mut())
    {
        if !a.name.ends_with("ffn_gate_inp.weight") {
            continue;
        }
        let v: Vec<f32> = a
            .values()
            .iter()
            .map(|x| half::bf16::from_f32(*x).to_f32())
            .collect();
        a.fill = Fill::Exact(v.clone());
        b.fill = Fill::ExactBf16(v);
    }
    assert!(
        bf16_router
            .tensors
            .iter()
            .any(|t| matches!(t.fill, Fill::ExactBf16(_))),
        "no router was rewritten — the comparison would be a model against itself"
    );
    (f32_router, bf16_router)
}

/// **A bf16 router reads as the numbers it holds.** Every `ffn_gate_inp` in the shipped V4 file is
/// bf16, and no other V4 test stores one that way. Same values, two encodings: the routing — and
/// so the logits — must agree to accumulation-order noise, where a bf16 tensor misread as anything
/// else routes different experts.
#[test]
fn synthetic_deepseek4_bf16_router_matches_f32() {
    let (f32_router, bf16_router) = dsv4_router_dtype_pair();
    let a = cpu_logits("ds4-router-f32", &f32_router);
    let b = cpu_logits("ds4-router-bf16", &bf16_router);
    let dv = max_abs_diff(&a, &b);
    println!(
        "deepseek4 bf16 vs f32 router: max|Δ| = {dv:e} (logit rms {:e})",
        rms(&a)
    );
    assert!(
        dv <= 1e-4 * rms(&a),
        "a bf16 router holding the f32 router's values moved the logits by {dv:e}"
    );
}

/// [`synthetic_deepseek4_bf16_router_matches_f32`] on Vulkan, against the CPU's f32 router: the GPU
/// binder may re-encode float weights on upload, which is a second place a bf16 router can go wrong.
#[cfg(not(target_os = "macos"))]
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn gpu_synthetic_deepseek4_bf16_router_matches_cpu() {
    let _lk = gpu_serial_lock();
    let (f32_router, bf16_router) = dsv4_router_dtype_pair();
    let cpu = cpu_logits("ds4-router-f32-cpu", &f32_router);
    let gpu = vulkan_logits("ds4-router-bf16-vk", &bf16_router);
    let cos = cosine(&cpu, &gpu);
    println!("synthetic deepseek4 bf16 router cpu-vs-vulkan cosine = {cos}");
    assert_eq!(
        argmax(&cpu),
        argmax(&gpu),
        "CPU and Vulkan top tokens differ"
    );
    assert!(
        cos > 0.9999,
        "CPU/Vulkan logits diverged with a bf16 router: cosine = {cos}"
    );
}

/// **The de-rope is load-bearing, and it is an exact inverse of the forward rope.**
///
/// Two halves, because either alone is passable by an implementation that ropes nothing at all:
///
/// 1. `rope.freq_base` moves the logits — the forward rope really runs.
/// 2. At `sliding_window = 1` every query attends ONLY its own position, so `q·k` is a dot of two
///    vectors rotated by the SAME angle and is position-independent, and the attention output is a
///    position-independent scalar times the (roped) KV row of that position. The de-rope then
///    rotates that row back by the query position, cancelling exactly — so on a prompt of a REPEATED
///    token, where every position's layer input is identical, the last row's logits must not depend
///    on the prompt LENGTH. Drop the de-rope (or the forward q rope) and each position keeps a
///    different rotation, and they do.
///
/// The tolerance in (2) is not float noise: the cancellation is exact in real arithmetic but the
/// cache holds the ROPED row in f16, so what comes back is `R(-t)·round_f16(R(t)·kv)` and the
/// rounding is itself position-dependent. Measured on this fixture: **1.5e-6** with an f32 KV
/// cache, **1.6e-3** with the default f16 one, and **1.0e0** — the whole signal — with the de-rope
/// deleted. The threshold sits between the second and the third.
#[test]
fn synthetic_deepseek4_derope_inverts_the_query_rope() {
    // (1) the forward rope is not a no-op.
    let plain = cpu_logits("ds4-theta-10k", &dsv4_ratio0_model());
    let retuned = cpu_logits(
        "ds4-theta-500",
        &with_meta(
            dsv4_ratio0_model(),
            "deepseek4.rope.freq_base",
            Meta::F32(500.0),
        ),
    );
    assert_moves(
        "deepseek4 rope theta",
        &plain,
        &retuned,
        "the [nope|rope] tail rope",
    );

    // (2) window 1 ⇒ rope and de-rope cancel ⇒ a repeated-token prompt is position-independent.
    let d = Dsv4Dims {
        swa_window: 1,
        ..dsv4_ratio0_dims()
    };
    let m = dsv4_model(&d);
    let short = cpu_logits_of("ds4-w1-short", &m, &[7, 7, 7]);
    let long = cpu_logits_of("ds4-w1-long", &m, &[7, 7, 7, 7, 7, 7, 7, 7, 7]);
    let dv = max_abs_diff(&short, &long);
    let scale = rms(&short).max(rms(&long));
    println!("deepseek4 window-1 position independence: max|Δ| = {dv:e} (logit rms {scale:e})");
    assert!(
        dv < 1e-2 * scale,
        "the last row's logits moved with the prompt LENGTH (max|Δ| = {dv:e}, logit rms {scale:e}) \
         on a repeated-token prompt at sliding_window=1 — the only position dependence left there \
         is the attention output's rope slice, so the backward de-rope is missing or is not the \
         inverse of the forward query rope"
    );
    // ...and the run it is being compared against is a real one, not two copies of a degenerate
    // constant that would satisfy any tolerance.
    assert!(
        scale > 1e-3,
        "window-1 logits are degenerate (rms {scale:e})"
    );
}

/// When `deepseek4.embedding_length_out` is set to `hc_mult * n_embd` (16384 on DeepSeek V4: the
/// hyper-connection streams before `output_hc` collapses them), sequence embeddings are sized
/// to `embedding_length_out` while logits stay sized by `vocab` / `n_embd`.
#[test]
fn synthetic_deepseek4_embedding_length_out_sizes_embeddings_not_logits() {
    let d = dsv4_dims();
    let hc_dim = d.hc_mult * d.n_embd;
    let mut m = deepseek4_model();
    m.meta.push((
        "deepseek4.embedding_length_out".to_string(),
        Meta::U32(hc_dim as u32),
    ));

    let tmp = TempGguf::write("ds4-embd-out", &m);
    let model = infr_llama::SeamModel::load_with(
        tmp.path(),
        None,
        std::sync::Arc::new(infr_llama::EngineConfig::default()),
    )
    .expect("load deepseek4 with embedding_length_out");
    assert_eq!(model.config().n_embd, d.n_embd);
    assert_eq!(model.config().n_embd_out, hc_dim);
    assert_eq!(model.config().embed_out_dim(), hc_dim);
    assert_eq!(model.config().lm_head_vocab(), d.vocab);

    let logits = model.prefill_logits_cpu(PROMPT).expect("prefill logits");
    assert_eq!(logits.len(), d.vocab);
    assert!(logits.iter().all(|v| v.is_finite()));

    let emb = model.embed_ids(PROMPT).expect("deepseek4 embed_ids");
    assert_eq!(emb.len(), hc_dim);
    let norm: f64 = emb.iter().map(|&x| f64::from(x) * f64::from(x)).sum();
    assert!((norm.sqrt() - 1.0).abs() < 1e-5, "not unit norm: {norm}");
    assert!(
        emb[d.n_embd..].iter().any(|&x| x != 0.0),
        "expected uncollapsed hyper-connection stream components past n_embd"
    );
}

/// The grouped output projection's `w_off`: **CPU vs Vulkan on the same file.** `o_group_count = 2`
/// means group 1 reads `wo_a` rows `[o_lora_rank, 2*o_lora_rank)` through `Op::Linear::w_off`, and
/// the fixture's `wo_a` is f32 — the dtype the Vulkan adapter refused a weight offset on until this
/// slice taught its f32 GEMV to take the slice as a shifted device address. A Vulkan run that
/// ignored `w_off` would read group 0's rows twice and land here as a logit mismatch.
#[cfg(not(target_os = "macos"))]
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn gpu_synthetic_deepseek4_ratio0_matches_cpu() {
    let _lk = gpu_serial_lock();
    let model = dsv4_ratio0_model();
    let cpu = cpu_logits("ds4-r0-parity-cpu", &model);
    let gpu = vulkan_logits("ds4-r0-parity-vk", &model);
    assert!(
        gpu.iter().all(|v| v.is_finite()),
        "non-finite logit in the Vulkan ratio-0 V4 prefill: {gpu:?}"
    );
    let cos = cosine(&cpu, &gpu);
    println!("synthetic deepseek4 ratio-0 cpu-vs-vulkan cosine = {cos}");
    let (cpu_top, gpu_top) = (argmax(&cpu), argmax(&gpu));
    println!("cpu argmax = {cpu_top}, vulkan argmax = {gpu_top}");
    assert_eq!(cpu_top, gpu_top, "CPU and Vulkan disagree on the top token");
    // Same reasoning as `gpu_synthetic_deepseek2_matches_cpu`: five f32 layers with a pinned
    // routed set, so the two backends agree far past this. It still fails on any real divergence
    // — a dropped `w_off`, a missing sink, a de-rope that ran forwards.
    assert!(
        cos > 0.9999,
        "CPU/Vulkan logits diverged on the synthetic ratio-0 deepseek4 model: cosine = {cos}"
    );
}

/// **Hash routing on Vulkan: the same numbers as the CPU, and the same token-id indexing.**
/// `gather_i32.comp` is a separate implementation of the gather, so the CPU test above says nothing
/// about it. Three claims on one fixture:
///
/// 1. the logits agree with the CPU reference (cosine + top token) — a gather that read a
///    neighbouring row would run a different expert and land here;
/// 2. perturbing the table row of a prompt token moves the Vulkan logits;
/// 3. perturbing the row of a non-prompt token is EXACTLY inert on Vulkan too.
#[cfg(not(target_os = "macos"))]
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn gpu_synthetic_deepseek4_hash_routing_matches_cpu() {
    let _lk = gpu_serial_lock();
    let d = dsv4_hash_dims();
    let (inside, outside, m) = dsv4_hash_row_variants(&d);
    let cpu = cpu_logits("ds4-hash-parity-cpu", &m[0]);
    let gpu = vulkan_logits("ds4-hash-parity-vk", &m[0]);
    assert!(
        gpu.iter().all(|v| v.is_finite()),
        "non-finite logit in the Vulkan hash-routed V4 prefill: {gpu:?}"
    );
    let cos = cosine(&cpu, &gpu);
    let (cpu_top, gpu_top) = (argmax(&cpu), argmax(&gpu));
    println!("synthetic deepseek4 hash-routed cpu-vs-vulkan cosine = {cos}");
    println!("cpu argmax = {cpu_top}, vulkan argmax = {gpu_top}");
    assert_eq!(
        cpu_top, gpu_top,
        "CPU and Vulkan disagree on the top token of a hash-routed model — the two gathers \
         selected different experts"
    );
    assert!(
        cos > 0.9999,
        "CPU/Vulkan logits diverged on the hash-routed deepseek4 model: cosine = {cos}"
    );

    let moved = vulkan_logits("ds4-hash-inside-vk", &m[1]);
    let inert = vulkan_logits("ds4-hash-outside-vk", &m[2]);
    assert_moves(
        &format!("vulkan deepseek4 tid2eid row for prompt token {inside}"),
        &gpu,
        &moved,
        "the ffn_gate_tid2eid gather",
    );
    let dv = max_abs_diff(&gpu, &inert);
    println!(
        "vulkan deepseek4 tid2eid row for non-prompt token {outside}: max|Δ| = {dv:e} (rms {:e})",
        rms(&gpu)
    );
    assert_eq!(
        dv, 0.0,
        "vulkan: changing the table row of token {outside}, which the prompt never contains, moved \
         the logits — gather_i32.comp is not indexing the table by token id"
    );
}

/// The two mechanism tests above, repeated on Vulkan: `hyper_mix.comp`'s Sinkhorn and `rope_back`
/// are separate implementations of the same rules, so proving them on the CPU proves nothing about
/// the GPU.
#[cfg(not(target_os = "macos"))]
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn gpu_synthetic_deepseek4_mechanisms_execute() {
    let _lk = gpu_serial_lock();
    let d = dsv4_ratio0_dims();
    let (hc, mix_dim) = (d.hc_mult, d.hc_mix_dim());
    let base_fill = |bump: bool| {
        let mut v = vec![0.0f32; mix_dim];
        if bump {
            v[2 * hc + 1] = 4.0;
        }
        Fill::Exact(v)
    };
    let variant = |bump: bool| {
        let m = with_fill(dsv4_ratio0_model(), "hc_attn_base.weight", base_fill(bump));
        with_fill(m, "hc_ffn_base.weight", base_fill(bump))
    };
    let a = vulkan_logits("vk-ds4-hc-flat", &variant(false));
    let b = vulkan_logits("vk-ds4-hc-comb", &variant(true));
    assert_moves(
        "vulkan deepseek4 comb bump",
        &a,
        &b,
        "the cross-stream Sinkhorn mixing (`comb`), which is inert on a single residual stream",
    );

    let dw = Dsv4Dims {
        swa_window: 1,
        ..dsv4_ratio0_dims()
    };
    let m = dsv4_model(&dw);
    let tmp_s = TempGguf::write("vk-ds4-w1-short", &m);
    let tmp_l = TempGguf::write("vk-ds4-w1-long", &m);
    let short = load(&tmp_s)
        .prefill_logits_vulkan(&[7, 7, 7])
        .expect("vulkan prefill");
    let long = load(&tmp_l)
        .prefill_logits_vulkan(&[7, 7, 7, 7, 7, 7, 7, 7, 7])
        .expect("vulkan prefill");
    let dv = max_abs_diff(&short, &long);
    let scale = rms(&short).max(rms(&long));
    println!("vulkan deepseek4 window-1 position independence: max|Δ| = {dv:e} (rms {scale:e})");
    assert!(
        dv < 1e-2 * scale,
        "vulkan: the last row's logits moved with the prompt LENGTH (max|Δ| = {dv:e}, rms \
         {scale:e}) — the backward de-rope is missing or is not the forward rope's inverse"
    );
    assert!(
        scale > 1e-3,
        "window-1 logits are degenerate (rms {scale:e})"
    );
}
