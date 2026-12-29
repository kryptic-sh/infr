//! End-to-end subprocess check: `infr run` of gpt-oss shows its reasoning and answer without
//! harmony's headers.

#![cfg(not(target_os = "macos"))]

#[expect(dead_code, reason = "the tiny model is for the other end-to-end tests")]
mod support;

use support::{TempFile, run_infr_headless};

#[test]
#[ignore = "runs gpt-oss-20b on a 24 GB Vulkan card: by hand, and the model must be cached"]
fn infr_run_prints_a_gpt_oss_reply_without_its_headers() {
    let found =
        infr_hub::test_support::cached_file("ggml-org/gpt-oss-20b-GGUF", "gpt-oss-20b-MXFP4.gguf");
    let Some(gguf) = infr_testkit::required_model(found, "ggml-org/gpt-oss-20b-GGUF") else {
        return;
    };
    let config =
        TempFile(std::env::temp_dir().join(format!("infr-gpt-oss-{}.toml", std::process::id())));
    std::fs::write(&config.0, "").expect("write empty config");
    let model = gguf.to_str().expect("utf8 gguf path");
    let args = [
        "run",
        model,
        "What is 17 * 3? Answer with the number.",
        "--dev",
        "Vulkan0",
        "--ctx",
        "4096",
        "--temp",
        "0",
    ];
    let out = run_infr_headless(&config.0, &args);
    let (stdout, stderr) = (
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr),
    );
    println!("{stdout}");
    assert!(out.status.success(), "{}:\n{stderr}", out.status);
    assert!(stdout.contains("51"), "{stdout}");
    for header in ["<|", "analysis", "assistantfinal"] {
        assert!(!stdout.contains(header), "{header}: {stdout}");
    }
}
