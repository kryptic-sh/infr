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
    let Ok(store) = infr_hub::Store::discover() else {
        return Vec::new();
    };
    let mut found = Vec::new();
    for pair in PAIRS {
        let dir = store
            .snapshot_file(pair.repo, pair.marker)
            .and_then(|p| p.parent().map(PathBuf::from));
        let gguf = match pair.twin {
            Twin::Hub(repo, file) => store.snapshot_file(repo, file),
            Twin::Local(file) => infr_plat::paths::cache_dir()
                .map(|d| d.join("twins").join(file))
                .filter(|p| p.is_file()),
        };
        match (dir, gguf) {
            (Some(dir), Some(gguf)) => found.push((dir, gguf, pair)),
            _ => eprintln!("skip: {} or its twin is not on disk", pair.repo),
        }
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

/// The qwen2 split regex a qwen3 `tokenizer.json` carries (llama.cpp's `qwen2` pre-type).
const QWEN2_SPLIT: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// One tensor of a synthetic checkout: HF name, safetensors dtype, HF shape, raw bytes.
type StTensor = (String, &'static str, Vec<usize>, Vec<u8>);

/// A minimal checkout in a fresh directory under the system temp dir: `config`, a five-token
/// byte-level vocabulary, and `tensors` in one `model.safetensors`.
fn synthetic_dir(tag: &str, config: &serde_json::Value, tensors: &[StTensor]) -> PathBuf {
    use serde_json::json;
    let dir = std::env::temp_dir().join(format!("infr-hf-{tag}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("temp dir");
    let write = |name: &str, bytes: &[u8]| std::fs::write(dir.join(name), bytes).expect(name);
    write("config.json", config.to_string().as_bytes());
    let tokenizer = json!({
        "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
            {"type": "Split", "pattern": {"Regex": QWEN2_SPLIT}, "behavior": "Isolated",
             "invert": false},
            {"type": "ByteLevel", "add_prefix_space": false, "use_regex": false}]},
        "post_processor": {"type": "ByteLevel"},
        "decoder": {"type": "ByteLevel"},
        "model": {"type": "BPE", "byte_fallback": false,
                  "vocab": {"a": 0, "b": 1, "ab": 2, "Ġ": 3, "Ġa": 4},
                  "merges": ["a b", "Ġ a"]},
        "added_tokens": [{"id": 5, "content": "<|im_end|>", "special": true}],
    });
    write("tokenizer.json", tokenizer.to_string().as_bytes());
    let mut header = serde_json::Map::new();
    let mut data = Vec::new();
    for (name, dtype, shape, bytes) in tensors {
        header.insert(
            name.clone(),
            json!({"dtype": dtype, "shape": shape,
                   "data_offsets": [data.len(), data.len() + bytes.len()]}),
        );
        data.extend_from_slice(bytes);
    }
    let header = serde_json::Value::Object(header).to_string();
    let mut st = (header.len() as u64).to_le_bytes().to_vec();
    st.extend_from_slice(header.as_bytes());
    st.extend_from_slice(&data);
    write("model.safetensors", &st);
    dir
}

/// The one-layer, 8-wide config the synthetic checkouts share, for the HF class `class`.
fn synthetic_config(class: &str, rope: serde_json::Value) -> serde_json::Value {
    serde_json::json!({
        "architectures": [class], "hidden_act": "silu",
        "hidden_size": 8, "intermediate_size": 16, "num_hidden_layers": 1,
        "num_attention_heads": 2, "num_key_value_heads": 2, "head_dim": 4,
        "max_position_embeddings": 64, "rms_norm_eps": 1e-6, "rope_theta": 10000,
        "rope_scaling": rope, "tie_word_embeddings": true, "vocab_size": 8,
    })
}

/// A minimal qwen3 checkout: a tied 8×8 BF16 embedding as the only weight, with `rope_scaling`
/// set to `rope`.
fn synthetic_qwen3_dir(tag: &str, rope: serde_json::Value) -> PathBuf {
    let embd = (
        "model.embed_tokens.weight".to_string(),
        "BF16",
        vec![8, 8],
        vec![0u8; 128],
    );
    synthetic_dir(tag, &synthetic_config("Qwen3ForCausalLM", rope), &[embd])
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
    for part in ["qwen3", "\"linear\" with factor 4", "B-ROPE-SCALING"] {
        assert!(why.contains(part), "{part:?} missing from {why:?}");
    }
}

/// A one-layer qwen3 checkout whose every linear is EXL3 at `bits` (the head at 6), with the
/// declared `nff` and `vocab` and the stored (padded) widths `nff_stored` and `vocab_stored`;
/// and its twin, the same weights dequantized by hand into an F16 checkout. Trellis bytes are
/// pseudo-random, which is a valid trellis. Returns `(exl3_dir, twin_dir)`.
fn exl3_dirs(
    tag: &str,
    nff: usize,
    nff_stored: usize,
    vocab: usize,
    vocab_stored: usize,
) -> (PathBuf, PathBuf) {
    const HIDDEN: usize = 128;
    const HEAD_DIM: usize = 64;
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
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
    for (stem, real_in, real_out, stored_in, stored_out, bits) in linears {
        let trellis: Vec<u8> = (0..stored_in / 16 * (stored_out / 16) * 16 * bits * 2)
            .map(|_| next() as u8)
            .collect();
        let scale = |n: usize, seed: usize| -> Vec<u8> {
            (0..n)
                .flat_map(|i| {
                    let v = 0.04 + 0.01 * ((i * 7 + seed) % 5) as f32;
                    infr_gguf::dequant::f32_to_f16_sat(v).to_le_bytes()
                })
                .collect()
        };
        let (suh, svh) = (scale(stored_in, 1), scale(stored_out, 2));
        let full = infr_gguf::exl3::dequant_exl3(&trellis, &suh, &svh, stored_in, stored_out, bits)
            .expect("dequant");
        // HF's `[out, in]` weight: the transpose of the dequantized `[in, out]`, padding cut.
        // A declared width past the stored one has no twin (the mis-sized case builds none).
        let fits = real_in <= stored_in && real_out <= stored_out;
        let dense: Vec<u8> = (0..real_out)
            .flat_map(|o| (0..real_in).map(move |i| (i, o)))
            .filter(|_| fits)
            .flat_map(|(i, o)| {
                infr_gguf::dequant::f32_to_f16_sat(full[i * stored_out + o]).to_le_bytes()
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
            "F16",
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
        let (exl3, twin) = exl3_dirs(tag, nff, nff_stored, vocab, vocab_stored);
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

/// A stored width that is not the declared one padded to 128 is refused at load, naming both.
#[test]
fn an_exl3_weight_stored_at_the_wrong_width_is_refused() {
    let (exl3, twin) = exl3_dirs("badpad", 384, 256, 128, 128);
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

/// Max |a - b|, NaN if any difference is NaN: `f32::max` returns its non-NaN operand, so folding
/// it would score an all-NaN output as an exact match.
fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "logit vector lengths");
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, |m, d| {
            if m.is_nan() || d.is_nan() {
                f32::NAN
            } else {
                m.max(d)
            }
        })
}

/// The bound on the GPU's logits against the CPU reference, relative to the largest reference
/// logit. The weights are half-precision floats and the GPU runs f16 activations, so the two
/// agree to rounding; a norm weight misread as twice as many f32s is wrong by far more (NaN, in
/// the failure that motivated this).
const GPU_LOGIT_REL_TOL: f32 = 1e-3;

/// A directory whose norm weights are F16 or BF16 runs on Vulkan as it does on the CPU. The GPU
/// norm kernels read f32 weights, so the loader widens them; unwidened, the kernel reads each
/// 2-byte weight pair as one float and runs off the buffer's end.
#[test]
#[ignore = "requires a Vulkan GPU: run with INFR_DEV=Vulkan0 and --run-ignored all"]
fn f16_and_bf16_norms_in_a_directory_run_on_vulkan_as_on_the_cpu() {
    for norm_dtype in ["F16", "BF16"] {
        let dir = synthetic_qwen2_dir(
            &format!("norm-gpu-{norm_dtype}"),
            "F32",
            1.0,
            norm_dtype,
            64,
        );
        let model = load(&dir);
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
