//! End-to-end subprocess check for `B-BENCH-JSON-STDOUT-TEST`: `infr bench --json` must write
//! pure, parseable JSON to `stdout` with no leaked banners, progress lines, or diagnostics
//! (everything else belongs on `stderr`).

use infr_testkit::gguf::{Fill, Meta, SyntheticModel, TempGguf, TensorSpec};
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};

struct TempFile(PathBuf);

impl Drop for TempFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn tiny_llama_gguf(tag: &str) -> TempGguf {
    const NE: usize = 64;
    const NFF: usize = 128;
    const N_HEAD: usize = 2;
    const N_KV: usize = 2;
    const HD: usize = NE / N_HEAD;
    const VOCAB: usize = 32;
    let k = |key: &str| format!("llama.{key}");
    let u = |key: &str, v: usize| (k(key), Meta::U32(v as u32));
    let meta = vec![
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

fn run_infr_headless(config: &Path, args: &[&str]) -> Output {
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
    cmd.output().expect("spawn infr binary")
}

/// `infr bench --json` must emit a single valid JSON array on `stdout` with no banners, progress
/// text, or diagnostic lines mixed in, both under default KV settings and under explicit Q8 KV.
#[test]
fn bench_json_stdout_parses_as_clean_json() {
    let gguf = tiny_llama_gguf("bench-json-stdout");
    let cfg_file = TempFile(std::env::temp_dir().join(format!(
        "infr-bench-json-stdout-{}.toml",
        std::process::id()
    )));
    std::fs::write(&cfg_file.0, "").expect("write empty config");
    let model = gguf.path().to_str().expect("utf8 gguf path");

    for (case, extra) in [
        ("default-kv", &[][..]),
        (
            "explicit-q8-kv",
            &["--set", "kv.type_k=q8_0", "--set", "kv.type_v=q8_0"][..],
        ),
    ] {
        let mut args = vec![
            "bench", model, "--dev", "cpu", "-p", "4", "-n", "2", "-r", "1", "--ctx", "64",
            "--json",
        ];
        args.extend_from_slice(extra);
        let out = run_infr_headless(&cfg_file.0, &args);
        assert!(
            out.status.success(),
            "{case}: infr bench failed ({}):\nstdout:\n{}\nstderr:\n{}",
            out.status,
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr),
        );
        let parsed: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap_or_else(|e| {
            panic!(
                "{case}: stdout is not clean JSON ({e}):\nstdout:\n{}\nstderr:\n{}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr),
            )
        });
        let arr = parsed
            .as_array()
            .unwrap_or_else(|| panic!("{case}: expected top-level JSON array, got {parsed}"));
        assert_eq!(
            arr.len(),
            1,
            "{case}: expected one bench entry, got {parsed}"
        );
        let avg_ts = arr[0]["avg_ts"]
            .as_f64()
            .unwrap_or_else(|| panic!("{case}: missing numeric avg_ts in {parsed}"));
        assert!(
            avg_ts.is_finite() && avg_ts > 0.0,
            "{case}: avg_ts must be finite and positive, got {avg_ts}"
        );
        let reps = arr[0]["reps_ts"]
            .as_array()
            .unwrap_or_else(|| panic!("{case}: missing reps_ts array in {parsed}"));
        assert_eq!(reps.len(), 1, "{case}: expected 1 rep in {parsed}");
        assert_eq!(
            arr[0]["workload"].as_str(),
            Some("llama-bench"),
            "{case}: unexpected workload in {parsed}"
        );
    }
}
