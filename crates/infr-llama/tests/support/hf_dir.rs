//! Synthetic Hugging Face checkouts, written to the system temp dir for tests that need a model
//! directory without a download.

use std::path::PathBuf;

/// The qwen2 split regex a qwen3 `tokenizer.json` carries (llama.cpp's `qwen2` pre-type).
const QWEN2_SPLIT: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// One tensor of a synthetic checkout: HF name, safetensors dtype, HF shape, raw bytes.
pub type StTensor = (String, &'static str, Vec<usize>, Vec<u8>);

/// A minimal checkout in a fresh directory under the system temp dir: `config`, a five-token
/// byte-level vocabulary, and `tensors` in one `model.safetensors`.
pub fn synthetic_dir(tag: &str, config: &serde_json::Value, tensors: &[StTensor]) -> PathBuf {
    use serde_json::json;
    let dir = infr_testkit::unique_path(&std::env::temp_dir(), &format!("infr-hf-{tag}"), "");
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
pub fn synthetic_config(class: &str, rope: serde_json::Value) -> serde_json::Value {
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
pub fn synthetic_qwen3_dir(tag: &str, rope: serde_json::Value) -> PathBuf {
    let embd = (
        "model.embed_tokens.weight".to_string(),
        "BF16",
        vec![8, 8],
        vec![0u8; 128],
    );
    synthetic_dir(tag, &synthetic_config("Qwen3ForCausalLM", rope), &[embd])
}
