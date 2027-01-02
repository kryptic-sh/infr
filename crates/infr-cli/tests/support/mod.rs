//! A tiny model and the `infr` binary to run on it, for the end-to-end tests.

use infr_testkit::gguf::{Fill, Meta, SyntheticModel, TempGguf, TensorSpec};
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};

pub struct TempFile(pub PathBuf);

impl Drop for TempFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// Its tokens are the printable ASCII characters from `!` on, `chat_template` its template.
pub fn tiny_llama_gguf(tag: &str, chat_template: Option<&str>) -> TempGguf {
    const NE: usize = 64;
    const NFF: usize = 128;
    const N_HEAD: usize = 2;
    const N_KV: usize = 2;
    const HD: usize = NE / N_HEAD;
    const VOCAB: usize = 32;
    let k = |key: &str| format!("llama.{key}");
    let u = |key: &str, v: usize| (k(key), Meta::U32(v as u32));
    let mut meta = vec![
        (
            "general.architecture".to_string(),
            Meta::Str("llama".to_string()),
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
        (
            "tokenizer.ggml.model".to_string(),
            Meta::Str("gpt2".to_string()),
        ),
        (
            "tokenizer.ggml.tokens".to_string(),
            Meta::StrArr(
                (0..VOCAB)
                    .map(|i| char::from(b'!' + i as u8).to_string())
                    .collect(),
            ),
        ),
        (
            "tokenizer.ggml.merges".to_string(),
            Meta::StrArr(Vec::new()),
        ),
        ("tokenizer.ggml.eos_token_id".to_string(), Meta::U32(0)),
        (
            "tokenizer.ggml.add_bos_token".to_string(),
            Meta::Bool(false),
        ),
    ];
    if let Some(template) = chat_template {
        meta.push((
            "tokenizer.chat_template".to_string(),
            Meta::Str(template.to_string()),
        ));
    }
    let tensors = vec![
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
            Fill::Rand(0.2),
        ),
        TensorSpec::new("blk.0.ffn_gate.weight", vec![NE, NFF], Fill::Rand(0.2)),
        TensorSpec::new("blk.0.ffn_up.weight", vec![NE, NFF], Fill::Rand(0.2)),
        TensorSpec::new("blk.0.ffn_down.weight", vec![NFF, NE], Fill::Rand(0.1)),
    ];
    TempGguf::write(tag, &SyntheticModel { meta, tensors })
}

#[allow(
    dead_code,
    reason = "not every test binary that shares this module runs it"
)]
pub fn run_infr_headless(config: &Path, args: &[&str]) -> Output {
    infr_headless(config, args)
        .output()
        .expect("spawn infr binary")
}

/// `infr` with nothing of this process's `INFR_*` settings and no window.
pub fn infr_headless(config: &Path, args: &[&str]) -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_infr"));
    for (k, _) in std::env::vars_os() {
        if k.to_string_lossy().starts_with("INFR_") {
            cmd.env_remove(k);
        }
    }
    cmd.env("RUST_LOG", "info")
        .arg("--config")
        .arg(config)
        .args(args)
        .stdin(Stdio::null());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        /// `CREATE_NO_WINDOW` from Win32 process-creation flags so the child never flashes a
        /// console window on Windows.
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    cmd
}
