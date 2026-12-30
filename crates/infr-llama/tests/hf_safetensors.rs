//! A Hugging Face safetensors directory loads as the GGUF llama.cpp's converter makes of it.
//!
//! Each [`Pair`] is a publisher's checkout and a BF16 conversion of it, its twin: unsloth's
//! upload where unsloth publishes a BF16 GGUF, else one made here with llama.cpp's converter
//! (see [`Twin::Local`]). Between them they cover a single-file checkout and a sharded one
//! (`model.safetensors.index.json`). Each test compares the directory's load with the GGUF's: the
//! tensors, the metadata and tokenizer, and CPU logits. Where the two legitimately differ the
//! difference is listed by name and checked to be exactly that, so a new one fails.
//!
//! The checkouts and twins are fetched or made by hand, so those tests are ignored by default; a
//! pair that is not on disk is skipped with a `skip:` line, and a test with no pair on disk at all
//! runs nothing:
//!   cargo test -p infr-llama --test hf_safetensors -- --include-ignored --nocapture
//!
//! One test runs everywhere: a synthetic directory declaring rope scaling goes through the same
//! load-time refusal a GGUF declaring it does.

use infr_core::{DType, MetaValue, WeightSource};
use infr_gguf::Gguf;
use infr_llama::SeamModel;
use std::path::PathBuf;

/// The synthetic checkouts, shared with the reference cache's key tests
/// (`src/tolerance/oracle/tests.rs`, through `#[path]`).
#[path = "support/hf_dir.rs"]
mod hf_dir;
#[path = "support/llama_fixture.rs"]
mod llama_fixture;
use hf_dir::{StTensor, synthetic_config, synthetic_dir, synthetic_qwen3_dir};
#[cfg(not(target_os = "macos"))]
use llama_fixture::max_abs_diff;

/// Where a pair's GGUF comes from.
enum Twin {
    /// `(repo, file)` in the HF cache.
    Hub(&'static str, &'static str),
    /// A file in infr's cache directory under `twins/` (`~/.cache/infr/twins`), made from the
    /// checkout by `ref/llama.cpp`'s converter because no reputable publisher uploads a BF16 GGUF
    /// of it. Made with llama.cpp `5676dfbe01e7ebe0387913680eee0ed39bf4a363` in the `ref/.venv`
    /// oracle environment (torch 2.15.0+cpu), from the repo root:
    ///   ref/.venv/Scripts/python -I <launcher> ref/llama.cpp/convert_hf_to_gguf.py <checkout>
    ///     --outtype bf16 --outfile ~/.cache/infr/twins/<file>
    /// where `<launcher>` puts the converter's own directory on `sys.path` (which `-I` leaves
    /// off) and runs it with `runpy.run_path`.
    Local(&'static str),
}

/// A checkout, its twin, and the metadata keys the two legitimately do not share.
struct Pair {
    /// The checkout's repo, and a file its snapshot holds.
    repo: &'static str,
    marker: &'static str,
    twin: Twin,
    /// Keys the GGUF has that the directory leaves out or writes differently, each for a reason
    /// given where the pair's list is defined.
    gguf_only_or_different: &'static [&'static str],
    /// Keys the directory writes and the GGUF does not have.
    dir_only: &'static [&'static str],
    /// The padding token id the directory names (`tokenizer_config.json`'s `pad_token`).
    padding_token_id: u64,
}

const PAIRS: &[Pair] = &[
    Pair {
        repo: "Qwen/Qwen3-0.6B",
        marker: "model.safetensors",
        twin: Twin::Hub("unsloth/Qwen3-0.6B-GGUF", "Qwen3-0.6B-BF16.gguf"),
        gguf_only_or_different: UNSLOTH_QWEN3_ONLY,
        dir_only: UNSLOTH_QWEN3_MISSING,
        padding_token_id: 151643,
    },
    Pair {
        repo: "Qwen/Qwen3-1.7B",
        marker: "model.safetensors.index.json",
        twin: Twin::Hub("unsloth/Qwen3-1.7B-GGUF", "Qwen3-1.7B-BF16.gguf"),
        gguf_only_or_different: UNSLOTH_QWEN3_ONLY,
        dir_only: UNSLOTH_QWEN3_MISSING,
        padding_token_id: 151643,
    },
    // Qwen publishes only an F16 GGUF of Qwen2.5 and unsloth none of this model, so its twin is
    // made locally.
    Pair {
        repo: "Qwen/Qwen2.5-0.5B-Instruct",
        marker: "model.safetensors",
        twin: Twin::Local("Qwen2.5-0.5B-Instruct-BF16.gguf"),
        gguf_only_or_different: CONVERTER_ONLY,
        dir_only: &[],
        padding_token_id: 151643,
    },
    Pair {
        repo: "LiquidAI/LFM3-1.7B",
        marker: "model.safetensors",
        twin: Twin::Hub("LiquidAI/LFM3-1.7B-GGUF", "LFM3-1.7B-BF16.gguf"),
        gguf_only_or_different: LIQUID_LFM3_ONLY,
        dir_only: &[],
        padding_token_id: 124893,
    },
];

/// The `(checkout directory, GGUF, pair)` of every pair on disk.
fn pairs() -> Vec<(PathBuf, PathBuf, &'static Pair)> {
    let cached = infr_hub::test_support::cached_file;
    let mut found = Vec::new();
    for pair in PAIRS {
        let dir = cached(pair.repo, pair.marker).and_then(|p| p.parent().map(PathBuf::from));
        let gguf = match pair.twin {
            Twin::Hub(repo, file) => cached(repo, file),
            Twin::Local(file) => infr_plat::paths::cache_dir()
                .map(|d| d.join("twins").join(file))
                .filter(|p| p.is_file()),
        };
        let both = dir.zip(gguf).map(|(dir, gguf)| (dir, gguf, pair));
        let what = format!("{} or its twin", pair.repo);
        found.extend(infr_testkit::required_model(both, &what));
    }
    found
}

fn load(path: &std::path::Path) -> SeamModel {
    let mut c = infr_llama::EngineConfig::default();
    infr_testkit::honour_env(&mut c);
    SeamModel::load_with(path, None, std::sync::Arc::new(c))
        .unwrap_or_else(|e| panic!("load {}: {e}", path.display()))
}

/// The converter stores every 1-D tensor and every norm weight as F32 ("most of the codebase that
/// takes in 1D tensors or norms only handles F32", `conversion/base.py`): qwen3's norms, qwen2's
/// q/k/v biases. It does the same for a short-convolution weight (`_tensor_requires_f32`):
/// LFM3's `shortconv.conv`. The checkout keeps them BF16. Those are the only tensors whose bytes
/// may differ, and only by that widening.
fn widened_by_converter(name: &str, shape: &[usize]) -> bool {
    shape.len() <= 1 || name.ends_with("_norm.weight") || name.ends_with(".shortconv.conv.weight")
}

#[test]
#[ignore = "needs a checkout and its BF16 twin on disk (see PAIRS)"]
fn every_tensor_matches_the_converted_gguf() {
    for (dir, gguf, _) in pairs() {
        let hf = Gguf::open(&dir).expect("open the safetensors directory");
        let gg = Gguf::open(&gguf).expect("open the GGUF");

        let mut hf_names: Vec<&str> = hf.tensors().iter().map(|t| t.name.as_str()).collect();
        let mut gg_names: Vec<&str> = gg.tensors().iter().map(|t| t.name.as_str()).collect();
        hf_names.sort_unstable();
        gg_names.sort_unstable();
        assert_eq!(hf_names, gg_names, "same tensor names");
        // tie_word_embeddings: the directory load leaves out any `lm_head.weight` the checkout
        // carries (Qwen3's do; transformers ignores it), and neither twin has an
        // `output.weight`, so neither side has a head of its own.
        assert!(!hf_names.contains(&"output.weight"));

        let (mut same, mut widened) = (0, 0);
        for t in hf.tensors() {
            let g = gg.tensors().iter().find(|g| g.name == t.name).unwrap();
            assert_eq!(t.shape, g.shape, "{} shape", t.name);
            let (a, b) = (
                hf.tensor_bytes(&t.name).unwrap(),
                gg.tensor_bytes(&t.name).unwrap(),
            );
            if t.dtype == g.dtype {
                assert!(
                    !widened_by_converter(&t.name, &t.shape) || t.dtype == DType::F32,
                    "{}",
                    t.name
                );
                assert!(a == b, "{} bytes differ", t.name);
                same += 1;
            } else {
                assert!(
                    widened_by_converter(&t.name, &t.shape),
                    "{}: {:?} vs {:?}",
                    t.name,
                    t.dtype,
                    g.dtype
                );
                assert_eq!((t.dtype, g.dtype), (DType::Bf16, DType::F32), "{}", t.name);
                assert_eq!(a.len() * 2, b.len(), "{} element count", t.name);
                let (halves, wides) = (a.as_chunks::<2>().0, b.as_chunks::<4>().0);
                for (i, (h, f)) in halves.iter().zip(wides).enumerate() {
                    let wide = u32::from(u16::from_le_bytes(*h)) << 16;
                    assert_eq!(wide, u32::from_le_bytes(*f), "{}[{i}]", t.name);
                }
                widened += 1;
            }
        }
        eprintln!(
            "{}: {} shard(s), {same} tensors byte-identical, {widened} tensors identical \
             after their BF16 → F32 widening",
            dir.display(),
            hf.shard_handles().len()
        );
        assert!(same > 0 && widened > 0);
    }
}

/// GGUF keys the directory does not reproduce from a current converter's output: provenance the
/// converter writes from its own arguments and the checkout's path, and `general.sampling.*`,
/// which it copies from `generation_config.json` and which infr reads from that file in the
/// directory itself (`infr-cli`'s sampling resolution;
/// `a_model_directory_samples_as_its_converted_gguf_declares` there holds the two to the same
/// sampler).
const CONVERTER_ONLY: &[&str] = &[
    "general.file_type",
    "general.finetune",
    "general.name",
    "general.quantization_version",
    "general.sampling.penalty_repeat",
    "general.sampling.temp",
    "general.sampling.top_k",
    "general.sampling.top_p",
    "general.size_label",
    "general.type",
];

/// LiquidAI's LFM3 BF16 upload: [`CONVERTER_ONLY`]'s kinds of key, plus the provenance the
/// converter copies from the model card's front matter (`README.md`), which the directory load
/// does not read.
const LIQUID_LFM3_ONLY: &[&str] = &[
    "general.base_model.0.name",
    "general.base_model.0.organization",
    "general.base_model.0.repo_url",
    "general.base_model.count",
    "general.basename",
    "general.file_type",
    "general.languages",
    "general.license",
    "general.license.link",
    "general.license.name",
    "general.name",
    "general.quantization_version",
    "general.sampling.penalty_repeat",
    "general.sampling.temp",
    "general.sampling.top_k",
    "general.size_label",
    "general.tags",
    "general.type",
];

/// unsloth's Qwen3 BF16 uploads: their own provenance keys; `padding_token_id`, which unsloth
/// points at `<|vision_pad|>` (151654) where the publisher's `tokenizer_config.json` says
/// `<|endoftext|>`; and `chat_template`, which unsloth replaced with a rewrite of the publisher's
/// (the same turns, without `messages[::-1]` and `str.startswith`), so the rendered prompts are
/// compared instead.
const UNSLOTH_QWEN3_ONLY: &[&str] = &[
    "general.basename",
    "general.file_type",
    "general.name",
    "general.quantization_version",
    "general.quantized_by",
    "general.repo_url",
    "general.size_label",
    "general.type",
    "tokenizer.chat_template",
    "tokenizer.ggml.padding_token_id",
];

/// Keys the directory has and unsloth's Qwen3 GGUFs do not: a current converter writes all four
/// (`SpecialVocab` reads `bos_token_id` from `config.json`, `add_eos_token` from the ByteLevel
/// post-processor, `clean_spaces` and `normalizer.nfc` from the tokenizer files); unsloth's
/// conversion predates them.
const UNSLOTH_QWEN3_MISSING: &[&str] = &[
    "tokenizer.ggml.bos_token_id",
    "tokenizer.ggml.add_eos_token",
    "tokenizer.ggml.clean_spaces",
    "tokenizer.ggml.normalizer.nfc",
];

#[test]
#[ignore = "needs a checkout and its BF16 twin on disk (see PAIRS)"]
fn metadata_and_tokenizer_match_the_converted_gguf() {
    for (dir, gguf, pair) in pairs() {
        let hf = Gguf::open(&dir).expect("open the safetensors directory");
        let gg = Gguf::open(&gguf).expect("open the GGUF");
        let (hm, gm) = (hf.metadata(), gg.metadata());
        for (k, v) in &gm.kv {
            if pair.gguf_only_or_different.contains(&k.as_str()) {
                assert_ne!(hm.get(k), Some(v), "{k} is listed as differing but matches");
                continue;
            }
            assert_eq!(hm.get(k), Some(v), "{k}");
        }
        let mut extra: Vec<&str> = hm
            .kv
            .keys()
            .filter(|k| !gm.kv.contains_key(*k))
            .map(String::as_str)
            .collect();
        extra.sort_unstable();
        let mut expect = pair.dir_only.to_vec();
        expect.sort_unstable();
        assert_eq!(extra, expect, "keys only the directory has");
        assert_eq!(
            hm.get("tokenizer.ggml.padding_token_id"),
            Some(&MetaValue::U64(pair.padding_token_id))
        );

        let (a, b) = (load(&dir), load(&gguf));
        assert_eq!(
            format!("{:?}", a.config()),
            format!("{:?}", b.config()),
            "the model config read from both"
        );
        for prompt in [
            "Hello, world!",
            "  leading spaces, digits 12345 and émojis 🦙",
            "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
            "<tool_call>{\"name\": \"f\"}</tool_call><|endoftext|>",
        ] {
            let ids = a.encode(prompt).unwrap();
            assert_eq!(ids, b.encode(prompt).unwrap(), "{prompt:?}");
            assert_eq!(a.decode(&ids).unwrap(), b.decode(&ids).unwrap());
        }
        for turns in [
            &[("system", "Be brief."), ("user", "What is 2+2?")][..],
            &[
                ("user", "What is 2+2?"),
                ("assistant", "<think>\nAdd them.\n</think>\n\n4"),
                ("user", "And 3+3?"),
            ],
        ] {
            assert_eq!(
                a.render_chat_messages(turns).unwrap(),
                b.render_chat_messages(turns).unwrap(),
                "{turns:?}"
            );
        }
        eprintln!("{}: metadata, tokenizer and template agree", dir.display());
    }
}

#[test]
#[ignore = "needs a checkout and its BF16 twin on disk (see PAIRS)"]
fn cpu_logits_are_bit_identical_to_the_converted_gguf() {
    for (dir, gguf, _) in pairs() {
        let (a, b) = (load(&dir), load(&gguf));
        let prompt = a.render_chat("Name three primary colours.").unwrap();
        let ids = a.encode(&prompt).unwrap();
        let la = a.prefill_logits_cpu(&ids).unwrap();
        let lb = b.prefill_logits_cpu(&ids).unwrap();
        assert_eq!(la.len(), lb.len());
        let differ = la
            .iter()
            .zip(&lb)
            .filter(|(x, y)| x.to_bits() != y.to_bits())
            .count();
        assert_eq!(differ, 0, "{differ} of {} logits differ", la.len());
        let argmax = la
            .iter()
            .enumerate()
            .max_by(|x, y| x.1.total_cmp(y.1))
            .unwrap()
            .0;
        eprintln!(
            "{}: {} prompt tokens, {} logits identical, argmax {argmax} ({:?})",
            dir.display(),
            ids.len(),
            la.len(),
            a.decode(&[argmax as u32]).unwrap()
        );
    }
}

/// A complete one-layer qwen2 checkout: every projection and the embedding BF16, the q/k/v biases
/// `bias_dtype` ("BF16" or "F32"), scaled by `bias_scale` (0 for all-zero biases), and the
/// three norm weights, which are `norm_dtype` ("BF16" or "F16"). Every value is a small multiple
/// of 1/32, exact in each of those dtypes, so they hold the same numbers. The hidden width is `ne`
/// (two heads of `ne / 2`), 8 unless a GPU needs the kernels' 32-wide blocks.
fn synthetic_qwen2_dir(
    tag: &str,
    bias_dtype: &'static str,
    bias_scale: f32,
    norm_dtype: &'static str,
    ne: usize,
) -> PathBuf {
    let mut tensors: Vec<StTensor> = Vec::new();
    let mut add =
        |name: String, shape: Vec<usize>, dtype: &'static str, f: &dyn Fn(usize) -> f32| {
            let n: usize = shape.iter().product();
            let bytes: Vec<u8> = (0..n)
                .flat_map(|i| match dtype {
                    "F32" => f(i).to_le_bytes().to_vec(),
                    "F16" => half::f16::from_f32(f(i)).to_le_bytes().to_vec(),
                    _ => (((f(i).to_bits()) >> 16) as u16).to_le_bytes().to_vec(),
                })
                .collect();
            tensors.push((name, dtype, shape, bytes));
        };
    let l = "model.layers.0";
    for (seed, (name, shape)) in [
        ("model.embed_tokens.weight".to_string(), vec![8, ne]),
        (format!("{l}.self_attn.q_proj.weight"), vec![ne, ne]),
        (format!("{l}.self_attn.k_proj.weight"), vec![ne, ne]),
        (format!("{l}.self_attn.v_proj.weight"), vec![ne, ne]),
        (format!("{l}.self_attn.o_proj.weight"), vec![ne, ne]),
        (format!("{l}.mlp.gate_proj.weight"), vec![2 * ne, ne]),
        (format!("{l}.mlp.up_proj.weight"), vec![2 * ne, ne]),
        (format!("{l}.mlp.down_proj.weight"), vec![ne, 2 * ne]),
    ]
    .into_iter()
    .enumerate()
    {
        let weight = move |i: usize| ((i * 7 + seed * 3) % 13) as f32 / 32.0 - 6.0 / 32.0;
        add(name, shape, "BF16", &weight);
    }
    for name in [
        "model.norm.weight".to_string(),
        format!("{l}.input_layernorm.weight"),
        format!("{l}.post_attention_layernorm.weight"),
    ] {
        add(name, vec![ne], norm_dtype, &|i| 1.0 + (i % 3) as f32 / 4.0);
    }
    for (k, proj) in ["q_proj", "k_proj", "v_proj"].into_iter().enumerate() {
        let bias = move |i: usize| bias_scale * (((i * 5 + k) % 9) as f32 / 8.0 - 0.5);
        add(
            format!("{l}.self_attn.{proj}.bias"),
            vec![ne],
            bias_dtype,
            &bias,
        );
    }
    let mut config = synthetic_config("Qwen2ForCausalLM", serde_json::Value::Null);
    config["hidden_size"] = ne.into();
    config["intermediate_size"] = (2 * ne).into();
    config["head_dim"] = (ne / 2).into();
    synthetic_dir(tag, &config, &tensors)
}

/// A checkout's bf16 q/k/v biases run as the f32 ones llama.cpp's converter would have written:
/// widened to f32 at load, then put through qwen2's q/k row permute, so the logits are
/// bit-identical to the same checkout holding f32 biases, and differ from the checkout with zero
/// biases, so the biases reach the logits at all.
#[test]
fn bf16_biases_in_a_directory_run_as_their_f32_values() {
    let logits = |tag: &str, dtype: &'static str, scale: f32| {
        let dir = synthetic_qwen2_dir(tag, dtype, scale, "BF16", 8);
        let model = load(&dir);
        let out = model.prefill_logits_cpu(&[0, 1, 2, 3, 4]).expect("prefill");
        drop(model);
        std::fs::remove_dir_all(&dir).expect("remove temp dir");
        out
    };
    let (a, b) = (
        logits("bias-bf16", "BF16", 1.0),
        logits("bias-f32", "F32", 1.0),
    );
    let zero = logits("bias-zero", "BF16", 0.0);
    assert_eq!(a.len(), b.len());
    assert!(a.iter().any(|x| *x != 0.0), "the model computes something");
    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits(&a), bits(&b), "bf16 biases run as their f32 values");
    assert_ne!(bits(&a), bits(&zero), "the biases reach the logits");
}

/// A directory declaring YaRN on qwen3 loads with it applied, through the same GGUF keys a file
/// declaring it gets, while a scaling infr does not apply to qwen3 (`linear`) is refused at load
/// with the same error a GGUF declaring it gets, so a checkout cannot run on plain RoPE either.
#[test]
fn a_directory_declaring_yarn_is_applied_and_one_declaring_linear_is_refused() {
    let load = |tag: &str, rope: serde_json::Value| {
        let dir = synthetic_qwen3_dir(tag, rope);
        let mut c = infr_llama::EngineConfig::default();
        infr_testkit::honour_env(&mut c);
        let result = SeamModel::load_with(&dir, None, std::sync::Arc::new(c));
        std::fs::remove_dir_all(&dir).expect("remove temp dir");
        result
    };
    // The same directory without scaling loads, with no YaRN to apply.
    match load("plain", serde_json::Value::Null) {
        Ok(model) => assert!(!model.config().rope_scaling_yarn),
        Err(e) => panic!("the unscaled directory did not load: {e}"),
    }
    let model = match load(
        "yarn",
        serde_json::json!({"rope_type": "yarn", "factor": 4.0,
                           "original_max_position_embeddings": 32}),
    ) {
        Ok(model) => model,
        Err(e) => panic!("a qwen3 directory declaring yarn did not load: {e}"),
    };
    let c = model.config();
    assert!(
        c.rope_scaling_yarn,
        "the directory's YaRN reaches the config"
    );
    assert_eq!((c.rope_scaling_factor, c.rope_scaling_orig_ctx), (4.0, 32));
    assert!(c.yarn_rope_divisors().is_some() && c.yarn_score_gain() > 1.0);

    let why = match load(
        "linear",
        serde_json::json!({"rope_type": "linear", "factor": 4.0}),
    ) {
        Ok(_) => panic!("a qwen3 directory declaring linear scaling loaded"),
        Err(e) => e.to_string(),
    };
    for part in ["qwen3", "\"linear\" with factor 4", "docs/config.md"] {
        assert!(why.contains(part), "{part:?} missing from {why:?}");
    }
}

/// A one-layer qwen3 checkout whose every linear is EXL3 at `bits` (the head at 6), with the
/// declared `nff` and `vocab` and the stored (padded) widths `nff_stored` and `vocab_stored`;
/// and its twin, the same weights dequantized by hand into a checkout of `twin_dtype` (`"F16"`,
/// rounded once from the f32 weight, or `"F32"`, the f32 weight itself). Trellis bytes are
/// pseudo-random, which is a valid trellis. Returns `(exl3_dir, twin_dir)`.
fn exl3_dirs(
    tag: &str,
    twin_dtype: &'static str,
    nff: usize,
    nff_stored: usize,
    vocab: usize,
    vocab_stored: usize,
) -> (PathBuf, PathBuf) {
    const HIDDEN: usize = 128;
    const HEAD_DIM: usize = 64;
    let mut rng = rngr::XorShift64::new(rngr::GOLDEN_GAMMA);
    let mut next = move || rng.next_u64();
    let (mut exl3, mut twin): (Vec<StTensor>, Vec<StTensor>) = (Vec::new(), Vec::new());
    let bf16 = |n: usize, v: f32| -> Vec<u8> {
        (0..n)
            .flat_map(|i| (((v + (i % 3) as f32 / 8.0).to_bits() >> 16) as u16).to_le_bytes())
            .collect()
    };
    let l = "model.layers.0";
    let embed = (
        "model.embed_tokens.weight".to_string(),
        "BF16",
        vec![vocab, HIDDEN],
    );
    let mut both = |name: String, shape: Vec<usize>, v: f32| {
        let t = (name, "BF16", shape.clone(), bf16(shape.iter().product(), v));
        exl3.push(t.clone());
        twin.push(t);
    };
    both(embed.0, embed.2.clone(), 0.25);
    for norm in [
        "model.norm.weight".to_string(),
        format!("{l}.input_layernorm.weight"),
        format!("{l}.post_attention_layernorm.weight"),
    ] {
        both(norm, vec![HIDDEN], 1.0);
    }
    for norm in ["q_norm", "k_norm"] {
        both(format!("{l}.self_attn.{norm}.weight"), vec![HEAD_DIM], 1.0);
    }
    // `(stem, real in, real out, stored in, stored out, bits)`.
    let linears = [
        (
            format!("{l}.self_attn.q_proj"),
            HIDDEN,
            HIDDEN,
            HIDDEN,
            HIDDEN,
            3,
        ),
        (
            format!("{l}.self_attn.k_proj"),
            HIDDEN,
            HIDDEN,
            HIDDEN,
            HIDDEN,
            3,
        ),
        (
            format!("{l}.self_attn.v_proj"),
            HIDDEN,
            HIDDEN,
            HIDDEN,
            HIDDEN,
            3,
        ),
        (
            format!("{l}.self_attn.o_proj"),
            HIDDEN,
            HIDDEN,
            HIDDEN,
            HIDDEN,
            3,
        ),
        (
            format!("{l}.mlp.gate_proj"),
            HIDDEN,
            nff,
            HIDDEN,
            nff_stored,
            3,
        ),
        (
            format!("{l}.mlp.up_proj"),
            HIDDEN,
            nff,
            HIDDEN,
            nff_stored,
            3,
        ),
        (
            format!("{l}.mlp.down_proj"),
            nff,
            HIDDEN,
            nff_stored,
            HIDDEN,
            3,
        ),
        (
            "lm_head".to_string(),
            HIDDEN,
            vocab,
            HIDDEN,
            vocab_stored,
            6,
        ),
    ];
    for (index, (stem, real_in, real_out, stored_in, stored_out, bits)) in
        linears.into_iter().enumerate()
    {
        let trellis: Vec<u8> = (0..stored_in / 16 * (stored_out / 16) * 16 * bits * 2)
            .map(|_| next() as u8)
            .collect();
        // Each linear's sign vectors differ from every other's and carry both signs, so a
        // pairing of the wrong vectors (or a lost sign) changes the logits.
        let scale = |n: usize, seed: usize| -> Vec<u8> {
            (0..n)
                .flat_map(|i| {
                    let magnitude = 0.04 + 0.01 * ((i * 7 + seed) % 5) as f32;
                    let v = if (i * 5 + seed).is_multiple_of(3) {
                        -magnitude
                    } else {
                        magnitude
                    };
                    infr_gguf::dequant::f32_to_f16_sat(v).to_le_bytes()
                })
                .collect()
        };
        let (suh, svh) = (
            scale(stored_in, 1 + 2 * index),
            scale(stored_out, 2 + 2 * index),
        );
        let full = infr_gguf::exl3::dequant_exl3(&trellis, &suh, &svh, stored_in, stored_out, bits)
            .expect("dequant");
        // HF's `[out, in]` weight: the transpose of the dequantized `[in, out]`, padding cut.
        // A declared width past the stored one has no twin (the mis-sized case builds none).
        let fits = real_in <= stored_in && real_out <= stored_out;
        let dense: Vec<u8> = (0..real_out)
            .flat_map(|o| (0..real_in).map(move |i| (i, o)))
            .filter(|_| fits)
            .flat_map(|(i, o)| {
                let v = full[i * stored_out + o];
                match twin_dtype {
                    "F32" => v.to_le_bytes().to_vec(),
                    _ => infr_gguf::dequant::f32_to_f16_sat(v).to_le_bytes().to_vec(),
                }
            })
            .collect();
        exl3.push((
            format!("{stem}.trellis"),
            "I16",
            vec![stored_in / 16, stored_out / 16, 16 * bits],
            trellis,
        ));
        exl3.push((format!("{stem}.suh"), "F16", vec![stored_in], suh));
        exl3.push((format!("{stem}.svh"), "F16", vec![stored_out], svh));
        twin.push((
            format!("{stem}.weight"),
            twin_dtype,
            vec![real_out, real_in],
            dense,
        ));
    }
    let mut config = synthetic_config("Qwen3ForCausalLM", serde_json::Value::Null);
    for (k, v) in [
        ("hidden_size", HIDDEN),
        ("intermediate_size", nff),
        ("head_dim", HEAD_DIM),
        ("vocab_size", vocab),
    ] {
        config[k] = v.into();
    }
    config["tie_word_embeddings"] = false.into();
    let mut exl3_config = config.clone();
    exl3_config["quantization_config"] = serde_json::json!({
        "quant_method": "exl3", "version": "0.0.1", "bits": 3.0, "head_bits": 6,
        "calibration": {"rows": 100, "cols": 2048}, "out_scales": "auto",
    });
    (
        synthetic_dir(&format!("{tag}-exl3"), &exl3_config, &exl3),
        synthetic_dir(&format!("{tag}-twin"), &config, &twin),
    )
}

/// An EXL3 directory runs on the CPU backend, dequantized once at load, and gives the logits of
/// the same weights stored densely as F16, bit for bit: the transpose into the graph's layout,
/// the load-time dequant and the dense weight's dtype are all on the path, so a wrong orientation
/// or a missing hookup changes the bits. With padded widths (a vocabulary of 100 and an
/// intermediate size of 192, both stored as the next multiple of 128) the padding is sliced
/// back off before the graph sees the weight.
#[test]
fn an_exl3_directory_runs_on_the_cpu_as_its_dense_twin() {
    for (tag, nff, nff_stored, vocab, vocab_stored) in [
        ("plain", 128, 128, 128, 128),
        ("padded", 192, 256, 100, 128),
    ] {
        let (exl3, twin) = exl3_dirs(tag, "F16", nff, nff_stored, vocab, vocab_stored);
        let prompt = [0u32, 1, 2, 3, 4];
        let logits =
            |dir: &std::path::Path| load(dir).prefill_logits_cpu(&prompt).expect("prefill");
        let (got, want) = (logits(&exl3), logits(&twin));
        for d in [&exl3, &twin] {
            std::fs::remove_dir_all(d).expect("remove temp dir");
        }
        assert_eq!(want.len(), vocab, "{tag}: the twin's last row");
        assert!(
            want.iter().all(|x| x.is_finite()) && want.iter().any(|x| *x != 0.0),
            "{tag}: the twin computes something"
        );
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(
            bits(&got),
            bits(&want),
            "{tag}: EXL3 logits differ from the dense twin's"
        );
    }
}

/// The CPU reference mode, which the tolerance gate scores against, takes an EXL3 weight as the
/// f32 `W` of `dequant_exl3`, unrounded, and gives the logits of the same weights stored densely
/// as F32, bit for bit: the weight's dtype, its transpose and its padding slice are on the path.
/// The F16 twin's reference logits differ from them, so that the comparison can tell an F16 weight
/// from the F32 one.
#[test]
fn the_cpu_reference_takes_an_exl3_weight_as_f32() {
    use infr_llama::tolerance::gate::forced_reference;
    let prompt = [0u32, 1, 2, 3, 4];
    let reference = |dir: &std::path::Path| {
        forced_reference(&load(dir), &prompt, 2)
            .expect("reference run")
            .logits
    };
    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    for (tag, nff, nff_stored, vocab, vocab_stored) in [
        ("ref-plain", 128, 128, 128, 128),
        ("ref-padded", 192, 256, 100, 128),
    ] {
        let (exl3, twin32) = exl3_dirs(tag, "F32", nff, nff_stored, vocab, vocab_stored);
        let (exl3_again, twin16) = exl3_dirs(
            &format!("{tag}-16"),
            "F16",
            nff,
            nff_stored,
            vocab,
            vocab_stored,
        );
        let (got, want, rounded) = (reference(&exl3), reference(&twin32), reference(&twin16));
        for d in [&exl3, &twin32, &exl3_again, &twin16] {
            std::fs::remove_dir_all(d).expect("remove temp dir");
        }
        assert!(
            want.iter().all(|x| x.is_finite()) && want.iter().any(|x| *x != 0.0),
            "{tag}: the F32 twin computes something"
        );
        assert_eq!(
            bits(&got),
            bits(&want),
            "{tag}: the reference's EXL3 logits differ from the F32 twin's"
        );
        assert_ne!(
            bits(&want),
            bits(&rounded),
            "{tag}: the F16 twin's reference logits equal the F32 twin's, so this cannot tell them apart"
        );
    }
}

/// An EXL3 directory runs on the Vulkan backend's dense route (`exl3.native` off: the F16 weights
/// the host dequantizes at load), and gives the logits of the same weights stored densely as F16 on
/// the same device, bit for bit: the same buffers go through the same kernels, so only the
/// load-time hookup (the dtype, the transpose, the fusing of a group's weights into one upload) can
/// differ. The native route (the default) computes the rotations and the dequantization on the
/// device, so it is not bit-identical to the twin; it is held to the CPU reference's f32 weights by
/// `gpu_seam_tolerance_exl3_qwen3`. A model that refuses a padded width on a GPU says so, naming
/// the weight, on either route.
#[cfg(not(target_os = "macos"))]
#[test]
#[ignore = "needs a Vulkan GPU"]
fn gpu_runs_an_exl3_directory_as_its_dense_twin() {
    use infr_llama::seam::{ForcedOn, PrefillHead};
    use infr_llama::tolerance::gate::{forced_along, forced_reference};
    let prompt = [0u32, 1, 2, 3, 4];
    let gpu = |dir: &std::path::Path, native: bool, along: &infr_llama::seam::ForcedLogits| {
        let mut cfg = infr_testkit::env_device_config();
        cfg.kernels
            .vulkan
            .tune
            .pin("exl3.native", if native { "true" } else { "false" });
        let model = SeamModel::load_with(dir, None, std::sync::Arc::new(cfg)).expect("load");
        forced_along(
            &model,
            ForcedOn::Vulkan,
            |_| {},
            PrefillHead::All,
            along,
            None,
        )
    };
    let (exl3, twin) = exl3_dirs("gpu", "F16", 128, 128, 128, 128);
    let along = forced_reference(&load(&twin), &prompt, 2).expect("reference run");
    let (got, want) = (gpu(&exl3, false, &along), gpu(&twin, false, &along));
    let (padded, padded_twin) = exl3_dirs("gpu-padded", "F16", 192, 256, 100, 128);
    let padded_runs = [true, false].map(|native| gpu(&padded, native, &along));
    for d in [&exl3, &twin, &padded, &padded_twin] {
        std::fs::remove_dir_all(d).expect("remove temp dir");
    }
    let (got, want) = (got.expect("EXL3 on Vulkan"), want.expect("twin on Vulkan"));
    assert!(
        want.logits.iter().all(|x| x.is_finite()) && want.logits.iter().any(|x| *x != 0.0),
        "the twin computes something on the GPU"
    );
    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    assert_eq!(
        bits(&got.logits),
        bits(&want.logits),
        "EXL3 logits on Vulkan differ from the dense twin's"
    );
    for (native, run) in [true, false].into_iter().zip(padded_runs) {
        let why = format!(
            "{:#}",
            run.expect_err("a padded width must be refused on Vulkan")
        );
        assert!(
            why.contains("padded") && why.contains("[256, 128]"),
            "native {native}: {why}"
        );
    }
}

/// The native route (`exl3.native`, the default) runs an EXL3 directory end to end on Vulkan, from
/// the packed trellis through the sign pairing and the rotations, and agrees with the CPU
/// reference (the f32 weights of the EXL3 decode) within the tolerance row of the real EXL3 model.
/// It needs no model download, so a machine without `INFR_EXL3_DUMP_MODEL` still runs the native
/// path end to end.
///
/// No per-logit bound is derived for a whole forward pass of this fixture: it would be a sum, over
/// every layer, of the f16 GEMM's and the rotations' f32 accumulation terms, which nothing here
/// measures. So the row of `exl3-qwen3-0.6b-3.0bpw` is read at run time, as
/// `exl3_last_row_matches_exllamav3` reads the ERNIE F16 row it borrows for its Qwen3 EXL3 model,
/// and every one of its limits applies to this run. The check is a wiring check, not an accuracy
/// claim, and it is sensitive to some wiring faults and not others: a lost scale moves the logits
/// far past the row, a reversed `suh` exceeds only the logit-deviation limit, by a small factor,
/// and swapping `suh` between the first two trellis weights in upload order was not caught (the
/// gate/up and `svh` swaps were not run). Which signs pair with which weight is not held by this
/// test. The handle side (the positions of `weights` and `wspecs` to the sign handles) is held by
/// `signs_are_paired_with_their_trellis_weight_by_upload_order` in `seam::exl3`; the upload side is
/// paired by construction in `read_trellis` (`seam::runner::weight_order::bytes`), the one path
/// that yields a `DType::Exl3` upload, which also records the name the sign uploads follow. That
/// the native kernels ran is asserted, because the dense route also lands inside the row.
///
/// The prefill kernel depends on its row count (one row fewer than the prompt's tokens), so two
/// prompts are run: one whose prefill takes the multi-row trellis GEMV, and one that dequantizes
/// and has more than `GEMV_MROW_M16_ROWS` rows, so that `W_hat`'s product is the fma GEMM. The
/// forced decode steps take the one-row trellis GEMV in both.
#[cfg(not(target_os = "macos"))]
#[test]
#[ignore = "needs a Vulkan GPU"]
fn gpu_native_exl3_directory_agrees_with_the_cpu_reference() {
    use infr_llama::seam::{ForcedOn, PrefillHead};
    use infr_llama::tolerance::gate::{forced_along, forced_reference, try_score};
    use infr_llama::tolerance::{PathClass, lookup};
    let row = lookup("exl3-qwen3-0.6b-3.0bpw", PathClass::Float).expect("the EXL3 Float row");
    let max_mrow = infr_vulkan::EXL3_MROW_MAX;
    let max_gemv = infr_vulkan::GEMV_MROW_M16_ROWS;
    let short: Vec<u32> = (0..5).collect();
    let long: Vec<u32> = (0..max_gemv as u32 + 2).collect();
    assert!((2..=max_mrow).contains(&(short.len() - 1)));
    assert!(long.len() - 1 > max_mrow.max(max_gemv));
    let (exl3, twin) = exl3_dirs("gpu-native", "F16", 128, 128, 128, 128);
    let cpu = load(&exl3);
    let mut cfg = infr_testkit::env_device_config();
    cfg.kernels.vulkan.tune.pin("exl3.native", "true");
    let model = SeamModel::load_with(&exl3, None, std::sync::Arc::new(cfg)).expect("load");
    let runs = [short, long].map(|prompt| {
        let reference = forced_reference(&cpu, &prompt, 2).expect("reference run");
        let run = forced_along(
            &model,
            ForcedOn::Vulkan,
            |_| {},
            PrefillHead::All,
            &reference,
            None,
        );
        (prompt.len() - 1, reference, run)
    });
    for d in [&exl3, &twin] {
        std::fs::remove_dir_all(d).expect("remove temp dir");
    }
    for (rows, reference, run) in runs {
        let run = run.expect("native EXL3 on Vulkan");
        // A chunked prefill would run other row counts than the prompt names.
        assert_eq!(run.chunk_starts, [0], "{rows}-row prefill was chunked");
        // The dense route sits well inside the row too, so say that the native kernels ran.
        let has = |stem: &str| run.kernels.iter().any(|k| k.starts_with(stem));
        let kernels = &run.kernels;
        assert!(
            has("exl3_mmv_w") || has("exl3_mmv_had_w"),
            "{rows} rows: decode built no one-row trellis GEMV: {kernels:?}"
        );
        let (mrow, dequant) = (has("exl3_mmv_mrow"), has("exl3_dequant"));
        assert_eq!(
            (mrow, dequant),
            (rows <= max_mrow, rows > max_mrow),
            "{rows} rows: (multi-row GEMV, dequantizer) built: {kernels:?}"
        );
        // By exact name: the dense head may take another GEMM.
        if rows > max_gemv {
            assert!(
                kernels.contains(&"native_gemm_fma_f16"),
                "{rows} rows: no fma GEMM for the product of W_hat: {kernels:?}"
            );
        }
        let scored = try_score(&reference, &run, row.steady.near_tie, row.first.near_tie)
            .expect("score native against the reference");
        for (phase, score) in scored.phases() {
            let tol = if phase == "first" {
                &row.first
            } else {
                &row.steady
            };
            eprintln!(
                "native EXL3, {rows}-row prefill, {phase}: KL {:.3e} (mean {:.3e}), top-k \
                 cosine {:.9}, logit deviation {:.3e}",
                score.kl.worst.value,
                score.kl.mean(),
                score.topk_cos.worst.value,
                score.logit_dev.worst.value
            );
            let why = tol.violations(score);
            assert!(
                why.is_empty(),
                "native EXL3 on Vulkan, {rows}-row prefill, {phase} rows, outside the EXL3 row: \
                 {why:?}"
            );
            assert!(score.positions > 0, "{phase}: no rows were scored");
        }
    }
}

/// A stored width that is not the declared one padded to 128 is refused at load, naming both.
#[test]
fn an_exl3_weight_stored_at_the_wrong_width_is_refused() {
    let (exl3, twin) = exl3_dirs("badpad", "F16", 384, 256, 128, 128);
    let run = |dir: &std::path::Path| {
        let mut c = infr_llama::EngineConfig::default();
        infr_testkit::honour_env(&mut c);
        SeamModel::load_with(dir, None, std::sync::Arc::new(c))
            .and_then(|m| m.prefill_logits_cpu(&[0, 1]))
    };
    let why = run(&exl3)
        .expect_err("a mis-sized EXL3 weight must not run")
        .to_string();
    for d in [&exl3, &twin] {
        std::fs::remove_dir_all(d).expect("remove temp dir");
    }
    assert!(
        why.contains("is stored as") && why.contains("[128, 384]"),
        "{why}"
    );
}

/// The bound on the GPU's logits against the CPU reference, relative to the largest reference
/// logit. Both sides run f32 activations over the exact bf16 weights (the GPU's Linears shift the
/// bf16 bits into f32 and its norms read f32) and keep K and V in f16, so they differ by the order
/// and precision of the f32 arithmetic. A K or V value near an f16 rounding tie could be stored
/// one step apart on the two sides, but flipping those near a tie on the CPU does not move the
/// logits of this test's prompt, so the bound has no room for a flip. A CPU that narrows its
/// activations to bf16, or a misread norm weight, is outside it.
#[cfg(not(target_os = "macos"))]
const GPU_LOGIT_REL_TOL: f32 = 1e-5;

/// A directory whose norm weights are F16 or BF16 runs on Vulkan as it does on the CPU reference,
/// on the device `INFR_DEV` names. The GPU norm kernels read f32 weights, so the loader widens
/// them; unwidened, the kernel reads each 2-byte weight pair as one float and runs off the
/// buffer's end.
#[cfg(not(target_os = "macos"))]
#[test]
#[ignore = "requires a Vulkan GPU: run with INFR_DEV=Vulkan0 and --run-ignored all"]
fn f16_and_bf16_norms_in_a_directory_run_on_vulkan_as_on_the_cpu() {
    use infr_core::backend::Backend;
    for norm_dtype in ["F16", "BF16"] {
        let dir = synthetic_qwen2_dir(
            &format!("norm-gpu-{norm_dtype}"),
            "F32",
            1.0,
            norm_dtype,
            64,
        );
        let mut cfg = infr_testkit::env_device_config();
        // The CPU side is `CpuBackend::reference()`'s path.
        cfg.kernels.cpu.reference = true;
        let cfg = std::sync::Arc::new(cfg);
        let probe = infr_vulkan::VulkanBackend::new_with(cfg.clone()).expect("vulkan init");
        eprintln!("device: {}", probe.capabilities().name);
        drop(probe);
        let model = SeamModel::load_with(&dir, None, cfg).expect("load");
        let prompt = [0, 1, 2, 3, 4];
        let cpu = model.prefill_logits_cpu(&prompt).expect("cpu prefill");
        let gpu = model
            .prefill_logits_vulkan(&prompt)
            .expect("vulkan prefill");
        drop(model);
        std::fs::remove_dir_all(&dir).expect("remove temp dir");
        let scale = cpu.iter().fold(0f32, |m, x| m.max(x.abs()));
        let dev = max_abs_diff(&cpu, &gpu);
        eprintln!("{norm_dtype}: max |gpu - cpu| {dev:e} of max |logit| {scale:e}");
        assert!(scale > 0.0, "the model computes something");
        assert!(
            dev <= GPU_LOGIT_REL_TOL * scale,
            "{norm_dtype}: Vulkan logits are {dev:e} from the CPU reference's (max |logit| \
             {scale:e}, bound {GPU_LOGIT_REL_TOL} of it)"
        );
    }
}
