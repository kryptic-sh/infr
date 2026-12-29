#![cfg(not(target_os = "macos"))]
//! Shader source lints. The old built-in lint (`docs/internals/math.md`), which banned the loose
//! GLSL built-ins outside `math.glsl`, is gone with that library: the shaders use the driver's
//! built-ins now.
//! What remains guards two real rules: no raw `tanh` outside `safe_tanh.glsl` (a driver may return
//! NaN for a large argument, which the clamp there prevents), and no `dotPacked4x8AccSatEXT`. A
//! third keeps the quantizers' float divides on `exact_div`.

use std::path::Path;

/// Comments blanked to spaces, newlines kept, so a commented-out call is not a use.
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

/// The shader sources under `shaders/` as (file name, source with comments blanked).
fn shader_sources() -> Vec<(String, String)> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("shaders");
    let mut out = Vec::new();
    for entry in std::fs::read_dir(&dir).expect("read shaders/") {
        let path = entry.expect("shaders/ entry").path();
        let ext = path.extension().and_then(|e| e.to_str());
        if !matches!(ext, Some("comp" | "glsl")) {
            continue;
        }
        let name = path.file_name().unwrap().to_string_lossy().to_string();
        let src = strip_comments(&std::fs::read_to_string(&path).expect("read shader"));
        out.push((name, src));
    }
    assert!(
        out.len() > 100,
        "read {} shaders in {}",
        out.len(),
        dir.display()
    );
    out
}

/// No shader calls the `tanh` built-in outside `safe_tanh.glsl`: Vulkan only requires `tanh` to be
/// as accurate as `(e^x - e^-x) / (e^x + e^-x)`, which is NaN for a large argument (inf / inf),
/// and the AMD Windows driver returns it (docs/backlog/deep-igpu-float-rerun.md). `safe_tanh`
/// clamps the argument first. A call is `tanh` not preceded by an identifier character (so
/// `safe_tanh(`, `atanh(` are not hits) and followed by `(`.
#[test]
fn no_shader_calls_tanh_outside_safe_tanh() {
    let mut hits = Vec::new();
    let mut guarded = false;
    for (name, src) in shader_sources() {
        let mut from = 0;
        while let Some(i) = src[from..].find("tanh") {
            let at = from + i;
            from = at + 4;
            let before = src[..at].chars().next_back();
            let after = src[from..].trim_start().chars().next();
            if before.is_some_and(|c| c.is_ascii_alphanumeric() || c == '_') || after != Some('(') {
                continue;
            }
            if name == "safe_tanh.glsl" {
                guarded = true;
            } else {
                hits.push(name.clone());
            }
        }
    }
    assert!(
        guarded,
        "safe_tanh.glsl no longer calls tanh: the scan matched nothing"
    );
    hits.sort();
    assert!(
        hits.is_empty(),
        "shaders call tanh directly (use `safe_tanh` from safe_tanh.glsl):\n{}",
        hits.join("\n")
    );
}

/// No shader calls `dotPacked4x8AccSatEXT` (`OpSDotAccSatKHR`): GPUs whose hardware accelerates
/// `integerDotProduct4x8BitPackedSignedAccelerated` without hardware saturating accumulation fall
/// back to software saturation (~2x slower on NVIDIA TU117/MX550). Every dp4a block accumulates at
/// most 32 signed `int8 × int8` products (`|acc| <= 524,288 << i32::MAX`), so
/// `acc += dotPacked4x8EXT(a, b)` is bitwise identical and maps directly to `OpSDotKHR`.
#[test]
fn no_shader_calls_dot_packed_4x8_acc_sat() {
    let mut hits: Vec<String> = shader_sources()
        .into_iter()
        .filter(|(_, src)| src.contains("dotPacked4x8AccSatEXT"))
        .map(|(name, _)| name)
        .collect();
    hits.sort();
    assert!(
        hits.is_empty(),
        "shaders call dotPacked4x8AccSatEXT (use `acc += dotPacked4x8EXT(a, b)` instead):\n{}",
        hits.join("\n")
    );
}

/// The quantizer shaders: the int8 and KV quantizers, whose stored scales and codes the host
/// quantizers define bit for bit (`quant_q8`, `quant_q8_row`, `store_q8`, `quant_kv`,
/// `native_mmv_mrow`'s fused quantizer), and `quant_f8_row` and `quant_turbo`, whose divides use
/// `exact_div` as a policy so a driver's `/` cannot move them. No test holds `quant_f8_row`'s or
/// `quant_turbo`'s output bit for bit to a host reference (their `sqrt` and `x * x` sums are the
/// driver's own), so for those two the lint only keeps the divides exact; it does not claim the
/// output is.
const QUANTIZERS: [&str; 7] = [
    "quant_q8.comp",
    "quant_q8_row.comp",
    "store_q8.comp",
    "quant_kv.comp",
    "quant_f8_row.comp",
    "quant_turbo.comp",
    "native_mmv_mrow.comp",
];

/// The float divisors the [`QUANTIZERS`] may divide by with a bare `/`: `quant_q8.comp`'s f16 grid
/// step `16777216.0` (2^24), a power of two, so the division is exact in binary32.
const POWER_OF_TWO_DIVISORS: [&str; 1] = ["16777216.0"];

fn is_word(c: char) -> bool {
    c.is_ascii_alphanumeric() || c == '_' || c == '.'
}

/// The names `code` declares as integers: a `uint` or `int` followed by a name followed by `=`,
/// `;`, `,`, `[` or `)` (a function's last parameter), so the argument of a cast `int(x)` is not
/// one: a declaration needs whitespace after the type, and `int(` has none. The names are
/// file-wide: a name declared as an integer in one function counts in every other, so a float of
/// the same name elsewhere that shadows it would be missed (a known limit).
fn declared_integers(code: &str) -> Vec<String> {
    let mut names = Vec::new();
    for ty in ["uint", "int"] {
        for (at, _) in code.match_indices(ty) {
            let before = code[..at].chars().next_back();
            let rest = &code[at + ty.len()..];
            if before.is_some_and(is_word) || !rest.starts_with(char::is_whitespace) {
                continue;
            }
            let rest = rest.trim_start();
            let end = rest.find(|c: char| !is_word(c)).unwrap_or(rest.len());
            let after = rest[end..].trim_start().chars().next();
            if end > 0 && matches!(after, Some('=' | ';' | ',' | '[' | ')')) {
                names.push(rest[..end].to_string());
                // The rest of a declarator list: `int ml = 0, mu = 15;`.
                let list_end = rest.find([';', ')']).unwrap_or(rest.len());
                let mut depth = 0;
                let mut seg = end;
                for (i, c) in rest[..list_end].char_indices().skip(end) {
                    match c {
                        '(' | '[' => depth += 1,
                        ')' | ']' => depth -= 1,
                        ',' if depth == 0 => seg = i + 1,
                        _ => continue,
                    }
                    if c == ',' && depth == 0 {
                        // A bare name only. A segment of two words is a declaration of its
                        // own (`out int b`, `float c`): `int b` is found by this scan on its
                        // own, and a qualifier or another type's name is no integer.
                        let next = rest[seg..].trim_start();
                        let n = next.find(|c: char| !is_word(c)).unwrap_or(next.len());
                        let second = next[n..].trim_start().chars().next();
                        if n > 0 && !second.is_some_and(is_word) {
                            names.push(next[..n].to_string());
                        }
                    }
                }
            }
        }
    }
    names
}

/// A token that is an integer: a decimal or hex literal (with `u`), a declared integer name, a
/// built-in `gl_` id (all integers here), or a push-constant field (`pc.`): the rule takes every
/// push-constant field of the [`QUANTIZERS`] to be an integer, which holds today and is not
/// checked.
fn is_integer_token(tok: &str, ints: &[String]) -> bool {
    let digits = tok.trim_end_matches(['u', 'U']);
    (!digits.is_empty() && digits.chars().all(|c| c.is_ascii_digit()))
        || tok.starts_with("0x")
        || tok.starts_with("gl_")
        || tok.starts_with("pc.")
        || ints.iter().any(|n| n == tok)
}

/// Whether the expression `e` (the text of an operand) is an integer: every token is.
fn is_integer_expr(e: &str, ints: &[String]) -> bool {
    let mut any = false;
    for t in e.split(|c: char| !is_word(c)).filter(|t| !t.is_empty()) {
        any = true;
        if !is_integer_token(t, ints) {
            return false;
        }
    }
    any
}

/// The operand ending just before byte `at` (the left of an operator), as its start and text: a
/// parenthesised group (with the name of a call before it), an indexed name, or a word.
fn left_operand(code: &str, at: usize) -> (usize, String) {
    let head = code[..at].trim_end();
    let open_of = |close: char, open: char| {
        let mut depth = 0;
        for (i, c) in head.char_indices().rev() {
            if c == close {
                depth += 1;
            } else if c == open {
                depth -= 1;
                if depth == 0 {
                    return i;
                }
            }
        }
        0
    };
    let start = match head.chars().next_back() {
        Some(')') => {
            let open = open_of(')', '(');
            // A call: the callee's name is part of the operand, and decides it below.
            head[..open]
                .rfind(|c: char| !is_word(c))
                .map_or(0, |i| i + 1)
        }
        Some(']') => {
            let open = open_of(']', '[');
            head[..open]
                .rfind(|c: char| !is_word(c))
                .map_or(0, |i| i + 1)
        }
        _ => head.rfind(|c: char| !is_word(c)).map_or(0, |i| i + 1),
    };
    (start, head[start..].to_string())
}

/// Whether every factor of the product, quotient or remainder chain that ends at the `/` at byte
/// `at` is an integer: `amax * n / 127` is a float division though `n` and `127` are integers.
fn is_integer_numerator(code: &str, at: usize, ints: &[String]) -> bool {
    let mut end = at;
    loop {
        let (start, operand) = left_operand(code, end);
        if !is_integer_left(&operand, ints) {
            return false;
        }
        let head = code[..start].trim_end();
        match head.chars().next_back() {
            Some('*' | '/' | '%') => end = head.len() - 1,
            _ => return true,
        }
    }
}

/// Whether the left operand text from [`left_operand`] is an integer: a call counts only as the
/// `int` or `uint` cast, and an indexed name as its declared name.
fn is_integer_left(e: &str, ints: &[String]) -> bool {
    if let Some(open) = e.find('(') {
        let callee = &e[..open];
        return matches!(callee, "" | "int" | "uint") && is_integer_expr(&e[open..], ints)
            || matches!(callee, "int" | "uint");
    }
    let name = e.split('[').next().unwrap_or(e);
    is_integer_expr(name, ints)
}

/// The divisions in `code` (comments gone, preprocessor lines turned into statements) that are
/// not integer divisions, and not by one of the [`POWER_OF_TWO_DIVISORS`], as the statement
/// around each, with the number of divisions seen. An integer division has an integer numerator
/// AND an integer divisor: `amax / 127` and `x / 32u` are float divisions in GLSL when `x` and
/// `amax` are floats.
fn float_divisions(code: &str, ints: &[String]) -> (Vec<String>, usize) {
    let mut hits = Vec::new();
    let mut seen = 0;
    for (at, _) in code.match_indices('/') {
        seen += 1;
        let mut rest = code[at + 1..].trim_start_matches('=').trim_start();
        let divisor: String = if rest.starts_with('(') {
            let mut depth = 0;
            let mut end = rest.len();
            for (i, c) in rest.char_indices() {
                match c {
                    '(' => depth += 1,
                    ')' => {
                        depth -= 1;
                        if depth == 0 {
                            end = i;
                            break;
                        }
                    }
                    _ => {}
                }
            }
            let inner = rest[1..end].to_string();
            rest = &rest[end..];
            inner
        } else {
            let end = rest.find(|c: char| !is_word(c)).unwrap_or(rest.len());
            let tok = &rest[..end];
            // A call (`max(`) is not an integer divisor.
            if rest[end..].trim_start().starts_with('(') {
                format!("{tok}(")
            } else {
                tok.to_string()
            }
        };
        let integer = !divisor.ends_with('(')
            && is_integer_expr(&divisor, ints)
            && is_integer_numerator(code, at, ints);
        if !integer && !POWER_OF_TWO_DIVISORS.contains(&divisor.as_str()) {
            let from = code[..at].rfind([';', '{', '}']).map_or(0, |i| i + 1);
            let to = code[at..].find(';').map_or(code.len(), |i| at + i);
            hits.push(
                code[from..to]
                    .split_whitespace()
                    .collect::<Vec<_>>()
                    .join(" "),
            );
        }
    }
    (hits, seen)
}

/// The float divisions in the shader source `raw` (comments already blanked), `#define` bodies
/// included, and the number of divisions seen.
fn scan_divisions(raw: &str) -> (Vec<String>, usize) {
    let mut code = String::new();
    for line in raw.lines() {
        match line.trim_start().strip_prefix("#define ") {
            // A macro's body is code: `NAME body` or `NAME(args) body`.
            Some(def) => {
                let body = match def.find(|c: char| c.is_whitespace() || c == '(') {
                    Some(i) if def[i..].starts_with('(') => {
                        def[i..].find(')').map_or("", |close| &def[i + close + 1..])
                    }
                    Some(i) => &def[i..],
                    None => "",
                };
                code.push_str(body);
                code.push_str(";\n");
            }
            None if line.trim_start().starts_with('#') => {}
            None => {
                code.push_str(line);
                code.push('\n');
            }
        }
    }
    let mut ints = declared_integers(&code);
    // Integer macros (`#define NSG (256 / SG)`), in definition order so one may name another.
    for line in raw.lines() {
        if let Some(def) = line.trim_start().strip_prefix("#define ") {
            let mut it = def.splitn(2, char::is_whitespace);
            let (name, body) = (it.next().unwrap(), it.next().unwrap_or("").trim());
            if !name.contains('(') && !body.is_empty() && is_integer_expr(body, &ints) {
                ints.push(name.to_string());
            }
        }
    }
    float_divisions(&code, &ints)
}

/// Every quantizer shader includes `exact_div.glsl`, and divides by nothing but integers (and the
/// [`POWER_OF_TWO_DIVISORS`]) with a bare `/`: Vulkan lets a driver's `/` be 2.5 ULP off, which
/// moves a code at a rounding tie (the Windows gemma3 decode regression), so every other division
/// is `exact_div`. A division is an integer one when its numerator and its divisor both are:
/// literals, declared `uint` and `int` names (file-wide), push-constant fields, `gl_` ids and
/// integer macros, or parenthesised expressions of those. `#define` bodies are scanned too. No
/// list of scale names is kept.
#[test]
fn quantizers_divide_floats_only_with_exact_div() {
    let sources = shader_sources();
    let mut missing = Vec::new();
    let mut hits = Vec::new();
    let mut integer_divisions = 0;
    for name in QUANTIZERS {
        let raw = &sources
            .iter()
            .find(|(n, _)| n == name)
            .unwrap_or_else(|| panic!("{name} is gone: update QUANTIZERS"))
            .1;
        if !raw.contains("#include \"exact_div.glsl\"") {
            missing.push(name);
        }
        let (floats, seen) = scan_divisions(raw);
        integer_divisions += seen - floats.len();
        hits.extend(floats.into_iter().map(|h| format!("{name}: {h}")));
    }
    assert!(
        integer_divisions > 0,
        "the scan saw no integer division: it matched nothing"
    );
    assert!(
        missing.is_empty(),
        "quantizer shaders must include exact_div.glsl:\n{}",
        missing.join("\n")
    );
    assert!(
        hits.is_empty(),
        "a float is divided with a bare `/` (use `exact_div`):\n{}",
        hits.join("\n")
    );
}

/// The scan catches the divisions it is for, and passes the ones it allows.
#[test]
fn the_division_scan_flags_float_divisions_only() {
    let flagged = |src: &str| scan_divisions(src).0.len();
    let decl = "uint n; int m; uint i[4]; float amax; float x;\n";
    let with = |body: &str| format!("{decl}{body}");
    // Float divisions.
    assert_eq!(flagged(&with("float s = amax / 127.0;")), 1);
    assert_eq!(flagged(&with("if (c) d = a / b;")), 1);
    assert_eq!(flagged(&with("d /= scale;")), 1);
    assert_eq!(flagged(&with("d = a / max(b, 1.0);")), 1);
    assert_eq!(flagged(&with("return ceil(x * 4194304.0) / 4194304.0;")), 1);
    // (a) An integer literal divisor does not make a float numerator an integer one.
    assert_eq!(flagged(&with("float s = amax / 127;")), 1);
    assert_eq!(flagged(&with("float s = x / 32u;")), 1);
    assert_eq!(flagged(&with("float s = (amax * 2.0) / 4;")), 1);
    assert_eq!(flagged(&with("float s = float(n) / 4;")), 1);
    // The whole numerator chain must be integer: `amax` here is a float.
    assert_eq!(flagged(&with("float s = amax * n / 127;")), 1);
    assert_eq!(flagged(&with("float s = n * amax / 127;")), 1);
    assert_eq!(
        flagged(&with("uint r = n * 4u / 8u; uint t = n % 3u / 2u;")),
        0
    );
    // Integer divisions, and the power-of-two step.
    assert_eq!(
        flagged(&with("uint r = n / 32u; int q = m / 2; uint e = i[1] / n;")),
        0
    );
    assert_eq!(
        flagged(&with(
            "uint r = (n + 1u) / (n * 2u); uint c = uint(x) / 4u;"
        )),
        0
    );
    assert_eq!(
        flagged(&with("return ceil(x * 16777216.0) / 16777216.0;")),
        0
    );
    // (b) A cast's argument is not a declaration: `foo` is not an integer name.
    let ints = declared_integers("float z = float(int(foo)); uint k = 3u; void f(uint a, int b)");
    assert!(ints.contains(&"k".to_string()) && ints.contains(&"b".to_string()));
    assert!(!ints.contains(&"foo".to_string()), "{ints:?}");
    assert_eq!(
        flagged("float foo; float y = float(int(foo)); float w = y / foo;"),
        1
    );
    // A parameter list: `float c` is no integer, so `x / c` is a float division.
    let ints = declared_integers("void f(uint a, out int b, float c, in uint d)");
    for name in ["a", "b", "d"] {
        assert!(ints.contains(&name.to_string()), "{name}: {ints:?}");
    }
    for name in ["c", "out", "int", "float", "in"] {
        assert!(!ints.contains(&name.to_string()), "{name}: {ints:?}");
    }
    assert_eq!(
        flagged("void f(uint a, out int b, float c) { float y = a / c; }"),
        1
    );
    // (c) A `#define` body is scanned, function-like or not, and an integer macro is an integer.
    assert_eq!(flagged("#define SCALE amax / 127.0\n"), 1);
    assert_eq!(flagged("#define HALF(v) ((v) / 2.0)\n"), 1);
    assert_eq!(flagged("#define SG 32\n#define NSG (256 / SG)\n"), 0);
}

#[expect(
    dead_code,
    reason = "built_stems.rs also defines BUILT_ARGS and BUILT_FAMILIES for precision_table tests"
)]
mod built_stems {
    include!(concat!(env!("INFR_TEST_SPV_DIR"), "/built_stems.rs"));
}

/// Locate `spirv-val` on `PATH` or under `$VULKAN_SDK/{Bin,bin}`, returning `None` if absent.
fn spirv_val_path() -> Option<std::path::PathBuf> {
    let exe = format!("spirv-val{}", std::env::consts::EXE_SUFFIX);
    if let Some(paths) = std::env::var_os("PATH")
        && let Some(found) = std::env::split_paths(&paths)
            .map(|dir| dir.join(&exe))
            .find(|cand| cand.is_file())
    {
        return Some(found);
    }
    let sdk = std::env::var_os("VULKAN_SDK")?;
    let sdk = std::path::PathBuf::from(sdk);
    ["Bin", "bin"]
        .iter()
        .map(|bin| sdk.join(bin).join(&exe))
        .find(|cand| cand.is_file())
}

/// Every `.spv` artifact compiled by `build/main.rs` (`BUILT_STEMS`) passes
/// `spirv-val --target-env vulkan1.3` when `spirv-val` is installed.
#[test]
fn every_compiled_spv_passes_spirv_val() {
    let Some(spirv_val) = spirv_val_path() else {
        infr_testkit::note_skip(&"spirv-val not found on PATH or in VULKAN_SDK");
        return;
    };
    let spv_dir = Path::new(env!("INFR_TEST_SPV_DIR"));
    let stems = built_stems::BUILT_STEMS;
    assert!(!stems.is_empty(), "BUILT_STEMS is empty");

    let jobs = std::thread::available_parallelism()
        .map_or(1, |n| n.get())
        .min(stems.len());
    let next = std::sync::atomic::AtomicUsize::new(0);
    let failures = std::sync::Mutex::new(Vec::<String>::new());

    std::thread::scope(|scope| {
        for _ in 0..jobs {
            scope.spawn(|| {
                loop {
                    let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let Some(&stem) = stems.get(i) else {
                        break;
                    };
                    let spv = spv_dir.join(format!("{stem}.spv"));
                    if !spv.is_file() {
                        failures
                            .lock()
                            .unwrap()
                            .push(format!("{stem}.spv: missing in {}", spv_dir.display()));
                        continue;
                    }
                    let out = std::process::Command::new(&spirv_val)
                        .arg("--target-env")
                        .arg("vulkan1.3")
                        .arg(&spv)
                        .output()
                        .unwrap_or_else(|e| panic!("failed to run {}: {e}", spirv_val.display()));
                    if !out.status.success() {
                        let stderr = String::from_utf8_lossy(&out.stderr).trim().to_string();
                        let stdout = String::from_utf8_lossy(&out.stdout).trim().to_string();
                        let detail = if stderr.is_empty() { stdout } else { stderr };
                        failures
                            .lock()
                            .unwrap()
                            .push(format!("{stem}.spv ({}): {detail}", out.status));
                    }
                }
            });
        }
    });

    let mut failures = failures.into_inner().unwrap();
    failures.sort();
    assert!(
        failures.is_empty(),
        "{} compiled SPIR-V shader(s) failed `spirv-val --target-env vulkan1.3`:\n{}",
        failures.len(),
        failures.join("\n")
    );
}

/// Self-test: `spirv-val --target-env vulkan1.3` actually rejects an intentionally malformed
/// SPIR-V module, so `every_compiled_spv_passes_spirv_val` cannot pass vacuously.
#[test]
fn spirv_val_rejects_malformed_spirv() {
    use std::io::Write as _;
    let Some(spirv_val) = spirv_val_path() else {
        infr_testkit::note_skip(&"spirv-val not found on PATH or in VULKAN_SDK");
        return;
    };
    let mut child = std::process::Command::new(&spirv_val)
        .args(["--target-env", "vulkan1.3", "-"])
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .unwrap_or_else(|e| panic!("failed to spawn {}: {e}", spirv_val.display()));
    child
        .stdin
        .as_mut()
        .expect("stdin piped")
        .write_all(&[0u8; 16])
        .expect("write malformed SPIR-V");
    let out = child.wait_with_output().expect("wait spirv-val");
    assert!(
        !out.status.success(),
        "spirv-val unexpectedly accepted a 16-byte all-zero SPIR-V module"
    );
}
