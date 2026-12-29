//! Static Metal Shading Language (MSL) source lints.
//!
//! Runs on all platforms (including Linux) by scanning `shaders/*.metal` directly, mirroring
//! `infr-vulkan/tests/shader_builtin_lint.rs`:
//! 1. No `fast::` math intrinsics (`fast::sin`, `fast::exp`, etc.) in any shader.
//! 2. No raw `tanh(` calls outside `safe_tanh` in `common.metal`, which clamps arguments to
//!    `[-SAFE_TANH_MAX_ARG, SAFE_TANH_MAX_ARG]` so large inputs cannot produce NaN.
//! 3. No `#pragma clang fp` (or `_Pragma("clang fp")`) fast-math overrides in any shader.

use std::path::Path;

/// Comments blanked to spaces (newlines kept) so commented-out text does not trigger lints.
fn strip_comments(src: &str) -> String {
    let mut out = String::with_capacity(src.len());
    let mut it = src.chars().peekable();
    while let Some(c) = it.next() {
        match (c, it.peek()) {
            ('/', Some('/')) => {
                while let Some(&n) = it.peek() {
                    if n == '\n' {
                        break;
                    }
                    it.next();
                }
            }
            ('/', Some('*')) => {
                it.next();
                let mut prev = ' ';
                for n in it.by_ref() {
                    if n == '\n' {
                        out.push('\n');
                    }
                    if prev == '*' && n == '/' {
                        break;
                    }
                    prev = n;
                }
                out.push(' ');
            }
            _ => out.push(c),
        }
    }
    out
}

/// Every `.metal` file under `shaders/` as `(file_name, source_without_comments)`.
fn shader_sources() -> Vec<(String, String)> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("shaders");
    let mut out = Vec::new();
    for entry in std::fs::read_dir(&dir).expect("read shaders/") {
        let path = entry.expect("shaders/ entry").path();
        if path.extension().and_then(|e| e.to_str()) != Some("metal") {
            continue;
        }
        let name = path.file_name().unwrap().to_string_lossy().to_string();
        let src = strip_comments(&std::fs::read_to_string(&path).expect("read shader"));
        out.push((name, src));
    }
    out.sort_by(|a, b| a.0.cmp(&b.0));
    assert!(
        out.len() >= 10,
        "read only {} shaders in {}",
        out.len(),
        dir.display()
    );
    out
}

fn find_fast_intrinsics(src: &str) -> bool {
    let mut from = 0;
    while let Some(i) = src[from..].find("fast::") {
        let at = from + i;
        from = at + 6;
        let before = src[..at].chars().next_back();
        if !before.is_some_and(|c| c.is_ascii_alphanumeric() || c == '_') {
            return true;
        }
    }
    false
}

fn find_raw_tanh_calls(src: &str) -> bool {
    let mut from = 0;
    while let Some(i) = src[from..].find("tanh") {
        let at = from + i;
        from = at + 4;
        let before = src[..at].chars().next_back();
        let after = src[from..].trim_start().chars().next();
        if !before.is_some_and(|c| c.is_ascii_alphanumeric() || c == '_') && after == Some('(') {
            return true;
        }
    }
    false
}

fn find_pragma_clang_fp(src: &str) -> bool {
    let tokens: Vec<&str> = src.split_whitespace().collect();
    if tokens
        .windows(3)
        .any(|win| win == ["#pragma", "clang", "fp"])
        || tokens
            .windows(4)
            .any(|win| win == ["#", "pragma", "clang", "fp"])
    {
        return true;
    }
    // Catch `_Pragma("clang fp ...")` too.
    let compact: String = src.chars().filter(|c| !c.is_whitespace()).collect();
    compact.contains("_Pragma(\"clangfp") || compact.contains("#pragmaclangfp")
}

/// No `.metal` shader may use `fast::` math intrinsics (`fast::sin`, `fast::exp`, etc.):
/// `Pipelines::build` disables fast-math for CPU numeric parity, and `fast::` bypasses it.
#[test]
fn no_shader_uses_fast_math_intrinsics() {
    let mut hits: Vec<String> = shader_sources()
        .into_iter()
        .filter(|(_, src)| find_fast_intrinsics(src))
        .map(|(name, _)| name)
        .collect();
    hits.sort();
    assert!(
        hits.is_empty(),
        "MSL shaders use `fast::` math intrinsics (use standard metal:: math):\n{}",
        hits.join("\n")
    );
}

/// No `.metal` shader calls raw `tanh(` outside `common.metal`'s `safe_tanh`: unclamped `tanh`
/// can overflow `exp(x)/exp(-x)` to `inf / inf = NaN` for large arguments.
#[test]
fn no_shader_calls_tanh_outside_safe_tanh() {
    let mut hits = Vec::new();
    let mut guarded = false;
    for (name, src) in shader_sources() {
        if !find_raw_tanh_calls(&src) {
            continue;
        }
        if name == "common.metal" {
            assert!(
                src.contains("safe_tanh") && src.contains("clamp("),
                "common.metal calls tanh without safe_tanh clamp"
            );
            guarded = true;
        } else {
            hits.push(name);
        }
    }
    assert!(
        guarded,
        "common.metal no longer defines safe_tanh calling tanh: the scan matched nothing"
    );
    hits.sort();
    assert!(
        hits.is_empty(),
        "MSL shaders call raw `tanh(` directly (use `safe_tanh` from common.metal):\n{}",
        hits.join("\n")
    );
}

/// No `.metal` shader may override fast-math locally with `#pragma clang fp` (or `_Pragma`).
#[test]
fn no_shader_uses_pragma_clang_fp() {
    let mut hits: Vec<String> = shader_sources()
        .into_iter()
        .filter(|(_, src)| find_pragma_clang_fp(src))
        .map(|(name, _)| name)
        .collect();
    hits.sort();
    assert!(
        hits.is_empty(),
        "MSL shaders use `#pragma clang fp` fast-math overrides:\n{}",
        hits.join("\n")
    );
}

/// Self-test: the scanners catch real violations and ignore comments/unrelated identifiers.
#[test]
fn msl_lint_scanners_catch_violations_and_ignore_comments() {
    assert!(find_fast_intrinsics("float y = fast::exp(x);"));
    assert!(!find_fast_intrinsics(&strip_comments(
        "// float y = fast::exp(x);\nfloat y = exp(x);"
    )));
    assert!(!find_fast_intrinsics("not_fast::exp(x);"));

    assert!(find_raw_tanh_calls("float y = tanh(x);"));
    assert!(find_raw_tanh_calls("float y = tanh (x);"));
    assert!(!find_raw_tanh_calls("float y = safe_tanh(x);"));
    assert!(!find_raw_tanh_calls("float y = atanh(x);"));
    assert!(!find_raw_tanh_calls(&strip_comments(
        "/* tanh(x) */ float y = safe_tanh(x);"
    )));

    assert!(find_pragma_clang_fp("#pragma clang fp contract(fast)\n"));
    assert!(find_pragma_clang_fp("# pragma clang fp contract(fast)\n"));
    assert!(find_pragma_clang_fp(
        "_Pragma(\"clang fp reassociate(on)\")\n"
    ));
    assert!(!find_pragma_clang_fp("#pragma unroll\n"));
    assert!(!find_pragma_clang_fp("# pragma clang loop unroll(full)\n"));
    assert!(!find_pragma_clang_fp(&strip_comments(
        "// #pragma clang fp contract(fast)\n#pragma unroll\n"
    )));
}
