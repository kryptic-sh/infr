//! End-to-end subprocess check: a model's chat template that ends the process it renders in gives
//! `infr` an error to report, not its own end.

mod support;

use std::process::Output;

#[cfg(target_os = "linux")]
use support::infr_headless;
use support::{TempFile, run_infr_headless, tiny_llama_gguf};

fn empty_config(tag: &str) -> TempFile {
    let config =
        TempFile(std::env::temp_dir().join(format!("infr-{tag}-{}.toml", std::process::id())));
    std::fs::write(&config.0, "").expect("write empty config");
    config
}

/// `infr run` of one short reply by a model whose chat template is `template`.
fn run(tag: &str, template: &str) -> Output {
    let gguf = tiny_llama_gguf(tag, Some(template));
    let config = empty_config(tag);
    let model = gguf.path().to_str().expect("utf8 gguf path");
    let args = [
        "run",
        model,
        "hi",
        "--dev",
        "cpu",
        "--ctx",
        "64",
        "--max-new",
        "2",
    ];
    run_infr_headless(&config.0, &args)
}

#[test]
fn a_template_that_ends_its_process_is_an_error_infr_reports() {
    let out = run("chat-template-plain", "!!");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "{}:\n{stderr}", out.status);

    // A deeply nested value whose drop overflows the worker's stack.
    let out = run(
        "chat-template-ends",
        "{% set ns = namespace(x=0) %}\
         {% for i in range(1000) %}{% for j in range(1000) %}\
         {% set ns.x = [ns.x] %}{% endfor %}{% endfor %}done",
    );
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(1), "{}:\n{stderr}", out.status);
    assert!(
        stderr.contains("the chat template ended the process it rendered in"),
        "{stderr}"
    );
}

/// Before any request: a system that refuses the worker then shows it in the server's log.
#[cfg(target_os = "linux")]
#[test]
fn infr_serve_starts_the_template_worker_with_itself() {
    use std::io::BufRead;

    /// Ends the server however the test does.
    struct Server(std::process::Child);
    impl Drop for Server {
        fn drop(&mut self) {
            self.0.kill().ok();
            self.0.wait().ok();
        }
    }

    let tag = "chat-template-serve";
    let gguf = tiny_llama_gguf(tag, Some("!!"));
    let config = empty_config(tag);
    let model = gguf.path().to_str().expect("utf8 gguf path");
    let args = [
        "serve",
        model,
        "--addr",
        "127.0.0.1:0",
        "--dev",
        "cpu",
        "--ctx",
        "64",
    ];
    let mut server = Server(
        infr_headless(&config.0, &args)
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::null())
            .spawn()
            .expect("spawn infr binary"),
    );
    let mut banner = String::new();
    std::io::BufReader::new(server.0.stdout.take().expect("its stdout is a pipe"))
        .read_line(&mut banner)
        .expect("read the banner");
    assert!(banner.starts_with("infr serve: "), "{banner:?}");
    let pid = server.0.id();
    let children = std::fs::read_to_string(format!("/proc/{pid}/task/{pid}/children")).unwrap();
    let names: Vec<String> = children
        .split_whitespace()
        .map(|child| std::fs::read_to_string(format!("/proc/{child}/comm")).unwrap())
        .collect();
    assert_eq!(names, ["chat-templates\n"]);
}
