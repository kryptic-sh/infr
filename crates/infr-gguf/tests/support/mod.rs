//! What more than one of these test programs needs.

/// A qwen3 model directory whose weight file is `header` alone, so the open ends at the header.
pub fn model_dir(header: &str) -> tempfile::TempDir {
    let dir = infr_plat::test_support::retry_denied(tempfile::tempdir).expect("tempdir");
    let config = r#"{"architectures":["Qwen3ForCausalLM"],"hidden_act":"silu","hidden_size":4,
        "intermediate_size":6,"num_hidden_layers":1,"num_attention_heads":2,
        "num_key_value_heads":1,"head_dim":2,"max_position_embeddings":64,"rms_norm_eps":1e-6,
        "rope_theta":1000000,"tie_word_embeddings":true,"bos_token_id":5,"eos_token_id":6,
        "vocab_size":8}"#;
    std::fs::write(dir.path().join("config.json"), config).expect("write config");
    let mut weights = (header.len() as u64).to_le_bytes().to_vec();
    weights.extend_from_slice(header.as_bytes());
    std::fs::write(dir.path().join("model.safetensors"), weights).expect("write weights");
    dir
}
