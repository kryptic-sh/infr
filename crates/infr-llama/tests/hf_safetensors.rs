//! A Hugging Face safetensors directory loads as the GGUF llama.cpp's converter makes of it.
//!
//! Each pair in [`PAIRS`] is a publisher's checkout and unsloth's BF16 conversion of it: one
//! single-file checkout and one sharded (`model.safetensors.index.json`). Each test compares the
//! directory's load with the GGUF's: the tensors, the metadata and tokenizer, and CPU logits.
//! Where the two legitimately differ the difference is listed by name and checked to be exactly
//! that, so a new one fails.
//!
//! The checkouts are fetched by hand into the HF cache, so those tests are ignored by default; a
//! pair that is not cached is skipped with a `skip:` line, and a test with no pair cached at all
//! runs nothing:
//!   cargo test -p infr-llama --test hf_safetensors -- --include-ignored --nocapture
//!
//! One test runs everywhere: a synthetic directory declaring rope scaling goes through the same
//! load-time refusal a GGUF declaring it does.

use infr_core::{DType, MetaValue, WeightSource};
use infr_gguf::Gguf;
use infr_llama::SeamModel;
use std::path::PathBuf;

/// `(checkout repo, a file the checkout's snapshot holds, GGUF repo, GGUF file)`.
const PAIRS: &[(&str, &str, &str, &str)] = &[
    (
        "Qwen/Qwen3-0.6B",
        "model.safetensors",
        "unsloth/Qwen3-0.6B-GGUF",
        "Qwen3-0.6B-BF16.gguf",
    ),
    (
        "Qwen/Qwen3-1.7B",
        "model.safetensors.index.json",
        "unsloth/Qwen3-1.7B-GGUF",
        "Qwen3-1.7B-BF16.gguf",
    ),
];

/// The `(checkout directory, GGUF)` of every cached pair.
fn pairs() -> Vec<(PathBuf, PathBuf)> {
    let Ok(store) = infr_hub::Store::discover() else {
        return Vec::new();
    };
    let mut found = Vec::new();
    for &(repo, marker, gguf_repo, gguf_file) in PAIRS {
        let dir = store
            .snapshot_file(repo, marker)
            .and_then(|p| p.parent().map(PathBuf::from));
        match (dir, store.snapshot_file(gguf_repo, gguf_file)) {
            (Some(dir), Some(gguf)) => found.push((dir, gguf)),
            _ => eprintln!("skip: {repo} or {gguf_repo}/{gguf_file} not in the HF cache"),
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

/// The converter stores every norm weight as F32 ("most of the codebase that takes in 1D tensors
/// or norms only handles F32", `conversion/base.py`); the checkout keeps them BF16. Those are the
/// only tensors whose bytes may differ, and only by that widening.
fn is_norm(name: &str) -> bool {
    name.ends_with("_norm.weight")
}

#[test]
#[ignore = "needs a Qwen3 checkout and its unsloth BF16 GGUF in the HF cache (see PAIRS)"]
fn every_tensor_matches_the_converted_gguf() {
    for (dir, gguf) in pairs() {
        let hf = Gguf::open(&dir).expect("open the safetensors directory");
        let gg = Gguf::open(&gguf).expect("open the GGUF");

        let mut hf_names: Vec<&str> = hf.tensors().iter().map(|t| t.name.as_str()).collect();
        let mut gg_names: Vec<&str> = gg.tensors().iter().map(|t| t.name.as_str()).collect();
        hf_names.sort_unstable();
        gg_names.sort_unstable();
        assert_eq!(hf_names, gg_names, "same tensor names");
        // tie_word_embeddings: the checkout carries an `lm_head.weight` that transformers ignores
        // and the directory load leaves out. unsloth's GGUF has no `output.weight` either (a
        // current llama.cpp converter would write the copy), so neither has a head of its own.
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
                assert!(!is_norm(&t.name) || t.dtype == DType::F32, "{}", t.name);
                assert!(a == b, "{} bytes differ", t.name);
                same += 1;
            } else {
                assert!(
                    is_norm(&t.name),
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
            "{}: {} shard(s), {same} tensors byte-identical, {widened} norms identical after \
             BF16 → F32",
            dir.display(),
            hf.shard_handles().len()
        );
        assert!(same > 0 && widened > 0);
    }
}

/// GGUF keys the directory does not reproduce, each for a stated reason: provenance the converter
/// writes from its own arguments; `padding_token_id`, which unsloth's upload points at
/// `<|vision_pad|>` (151654) where the publisher's `tokenizer_config.json` says `<|endoftext|>`;
/// and `chat_template`, which unsloth replaced with a rewrite of the publisher's (the same turns,
/// without `messages[::-1]` and `str.startswith`), so the rendered prompts are compared instead.
const GGUF_ONLY_OR_DIFFERENT: &[&str] = &[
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

/// Keys the directory has and this GGUF does not: a current converter writes all four
/// (`SpecialVocab` reads `bos_token_id` from `config.json`, `add_eos_token` from the ByteLevel
/// post-processor, `clean_spaces` and `normalizer.nfc` from the tokenizer files); unsloth's
/// conversion predates them.
const DIR_ONLY: &[&str] = &[
    "tokenizer.ggml.bos_token_id",
    "tokenizer.ggml.add_eos_token",
    "tokenizer.ggml.clean_spaces",
    "tokenizer.ggml.normalizer.nfc",
];

#[test]
#[ignore = "needs a Qwen3 checkout and its unsloth BF16 GGUF in the HF cache (see PAIRS)"]
fn metadata_and_tokenizer_match_the_converted_gguf() {
    for (dir, gguf) in pairs() {
        let hf = Gguf::open(&dir).expect("open the safetensors directory");
        let gg = Gguf::open(&gguf).expect("open the GGUF");
        let (hm, gm) = (hf.metadata(), gg.metadata());
        for (k, v) in &gm.kv {
            if GGUF_ONLY_OR_DIFFERENT.contains(&k.as_str()) {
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
        let mut expect = DIR_ONLY.to_vec();
        expect.sort_unstable();
        assert_eq!(extra, expect, "keys only the directory has");
        assert_eq!(
            hm.get("tokenizer.ggml.padding_token_id"),
            Some(&MetaValue::U64(151643))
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
#[ignore = "needs a Qwen3 checkout and its unsloth BF16 GGUF in the HF cache (see PAIRS)"]
fn cpu_logits_are_bit_identical_to_the_converted_gguf() {
    for (dir, gguf) in pairs() {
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

/// A minimal qwen3 checkout in a fresh directory under the system temp dir: one layer's worth of
/// config, a five-token byte-level vocabulary, and a tied 8×8 BF16 embedding as the only weight,
/// with `rope_scaling` set to `rope`.
fn synthetic_qwen3_dir(tag: &str, rope: serde_json::Value) -> PathBuf {
    use serde_json::json;
    let dir = std::env::temp_dir().join(format!("infr-hf-{tag}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("temp dir");
    let write = |name: &str, bytes: &[u8]| std::fs::write(dir.join(name), bytes).expect(name);
    let config = json!({
        "architectures": ["Qwen3ForCausalLM"], "hidden_act": "silu",
        "hidden_size": 8, "intermediate_size": 16, "num_hidden_layers": 1,
        "num_attention_heads": 2, "num_key_value_heads": 2, "head_dim": 4,
        "max_position_embeddings": 64, "rms_norm_eps": 1e-6, "rope_theta": 10000,
        "rope_scaling": rope, "tie_word_embeddings": true, "vocab_size": 8,
    });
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
    let header = json!({"model.embed_tokens.weight":
        {"dtype": "BF16", "shape": [8, 8], "data_offsets": [0, 128]}})
    .to_string();
    let mut st = (header.len() as u64).to_le_bytes().to_vec();
    st.extend_from_slice(header.as_bytes());
    st.extend_from_slice(&[0u8; 128]);
    write("model.safetensors", &st);
    dir
}

/// A directory declaring rope scaling infr does not apply to qwen3 is refused at load with the
/// same error a GGUF declaring it gets, so a checkout cannot run on plain RoPE either.
#[test]
fn a_directory_declaring_yarn_is_refused_like_a_gguf() {
    let load = |tag: &str, rope: serde_json::Value| {
        let dir = synthetic_qwen3_dir(tag, rope);
        let mut c = infr_llama::EngineConfig::default();
        infr_testkit::honour_env(&mut c);
        let result = SeamModel::load_with(&dir, None, std::sync::Arc::new(c));
        std::fs::remove_dir_all(&dir).expect("remove temp dir");
        result
    };
    // The same directory without scaling loads, so the refusal below is the scaling's.
    if let Err(e) = load("plain", serde_json::Value::Null) {
        panic!("the unscaled directory did not load: {e}");
    }
    let why = match load(
        "yarn",
        serde_json::json!({"rope_type": "yarn", "factor": 4.0,
                           "original_max_position_embeddings": 32}),
    ) {
        Ok(_) => panic!("a qwen3 directory declaring yarn loaded"),
        Err(e) => e.to_string(),
    };
    for part in ["qwen3", "\"yarn\" with factor 4", "B-ROPE-SCALING"] {
        assert!(why.contains(part), "{part:?} missing from {why:?}");
    }
}
