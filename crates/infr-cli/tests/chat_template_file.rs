//! End-to-end subprocess checks for `--chat-template-file` on `infr run`.

mod support;

use support::{TempFile, run_infr_headless, tiny_llama_gguf};

fn temp_file(tag: &str, ext: &str, body: &str) -> TempFile {
    let f = TempFile(
        std::env::temp_dir().join(format!("infr-tpl-file-{tag}-{}.{ext}", std::process::id())),
    );
    std::fs::write(&f.0, body).expect("write temp file");
    f
}

#[test]
fn chat_template_file_overrides_embedded_and_allows_templateless_model() {
    let config = temp_file("cfg", "toml", "");
    let valid_tpl = temp_file("valid", "jinja", "!!");
    let tpl_arg = valid_tpl.0.to_str().expect("utf8 template path");

    // 1. Overrides a GGUF whose embedded template raises an error.
    let broken_embedded = tiny_llama_gguf(
        "tpl-file-override",
        Some("{{ raise_exception('embedded') }}"),
    );
    let model = broken_embedded.path().to_str().expect("utf8 gguf path");
    let out = run_infr_headless(
        &config.0,
        &[
            "run",
            model,
            "hi",
            "--dev",
            "cpu",
            "--ctx",
            "64",
            "--max-new",
            "2",
            "--chat-template-file",
            tpl_arg,
        ],
    );
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "{}:\n{stderr}", out.status);

    // 2. Supplies a template for a GGUF with no `tokenizer.chat_template`.
    let no_embedded = tiny_llama_gguf("tpl-file-none", None);
    let model = no_embedded.path().to_str().expect("utf8 gguf path");
    let out = run_infr_headless(
        &config.0,
        &[
            "run",
            model,
            "hi",
            "--dev",
            "cpu",
            "--ctx",
            "64",
            "--max-new",
            "2",
            "--chat-template-file",
            tpl_arg,
        ],
    );
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "{}:\n{stderr}", out.status);

    // 3. Missing file fails fast naming the path.
    let missing = std::env::temp_dir().join(format!(
        "infr-tpl-file-missing-{}.jinja",
        std::process::id()
    ));
    let missing_arg = missing.to_str().expect("utf8 missing path");
    let out = run_infr_headless(
        &config.0,
        &[
            "run",
            model,
            "hi",
            "--dev",
            "cpu",
            "--chat-template-file",
            missing_arg,
        ],
    );
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(!out.status.success(), "missing file must fail");
    assert!(stderr.contains(missing_arg), "{stderr}");

    // 4. Invalid Jinja syntax fails fast naming the path.
    let bad_tpl = temp_file("syntax", "jinja", "{% if messages %}unclosed");
    let bad_arg = bad_tpl.0.to_str().expect("utf8 bad template path");
    let out = run_infr_headless(
        &config.0,
        &[
            "run",
            model,
            "hi",
            "--dev",
            "cpu",
            "--chat-template-file",
            bad_arg,
        ],
    );
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(!out.status.success(), "broken syntax must fail");
    assert!(stderr.contains(bad_arg), "{stderr}");
}
