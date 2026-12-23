//! A scan of the GLSL each built kernel is compiled from, for what it multiplies on (plan 23
//! S5b), test-only.
//!
//! The source is preprocessed by `glslc -E` with the flags the build script compiles that stem with
//! (`BUILT_ARGS`, from `glslc_args` there), so the defines, `#if` arithmetic, macros and
//! `#include`s are resolved by the compiler's own preprocessor. [`scan_text`] then reads the
//! result. The compiler comes from the build script (`INFR_TEST_GLSLC`, the path it resolved).

use crate::precision_table::ComputeUnit;
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};

/// What a preprocessed shader multiplies on.
#[derive(Debug, Default, PartialEq, Eq)]
pub(crate) struct Scan {
    /// The units the scan can tell apart that the shader uses, each once, in a fixed order. A
    /// kernel of plain multiply-adds, or one with no arithmetic of interest, has none: the scan
    /// cannot tell [`ComputeUnit::Fma`] from [`ComputeUnit::Scalar`] or from no unit at all.
    pub units: Vec<ComputeUnit>,
    /// The f16 and bf16 element types of its cooperative matrices (`float16_t`, `bfloat16_t`),
    /// each once, sorted; empty when it uses none.
    pub half_types: Vec<&'static str>,
}

fn is_ident(c: char) -> bool {
    c.is_ascii_alphanumeric() || c == '_'
}

/// The text of the balanced parentheses that open `after` (the text just past a `(`).
fn call_args(after: &str) -> &str {
    let mut depth = 1usize;
    for (i, c) in after.char_indices() {
        match c {
            '(' => depth += 1,
            ')' => {
                depth -= 1;
                if depth == 0 {
                    return &after[..i];
                }
            }
            _ => {}
        }
    }
    after
}

/// The calls of `name(` in `code`, as the text between their parentheses. A name that is the tail
/// of a longer identifier is no call.
fn calls<'a>(code: &'a str, name: &'a str) -> impl Iterator<Item = &'a str> {
    code.match_indices(name).filter_map(move |(at, _)| {
        let before_ok = !code[..at].chars().next_back().is_some_and(is_ident);
        let tail = &code[at + name.len()..];
        (before_ok && tail.starts_with('(')).then(|| call_args(&tail[1..]))
    })
}

/// The identifiers declared with a `bf16vec2`, `bf16vec3` or `bf16vec4` type: a variable, a
/// parameter or a buffer member.
fn bf16_names(code: &str) -> Vec<&str> {
    code.match_indices("bf16vec")
        .filter(|(at, _)| !code[..*at].chars().next_back().is_some_and(is_ident))
        .filter_map(|(at, _)| {
            let rest =
                code[at + "bf16vec".len()..].trim_start_matches(|c: char| c.is_ascii_digit());
            let rest = rest.trim_start();
            let end = rest.find(|c: char| !is_ident(c)).unwrap_or(rest.len());
            (end > 0).then(|| &rest[..end])
        })
        .collect()
}

/// Whether `args` names a name of `names`, as an identifier of its own.
fn mentions(args: &str, names: &[&str]) -> bool {
    args.split(|c: char| !is_ident(c))
        .any(|word| names.contains(&word))
}

/// `code` without the whitespace before a `(` or beside a `<`: `glslc -E` spaces its tokens
/// (`coopmat < float16_t, ...>`, `dot (a, b)`), which the call and template matches below do not
/// expect.
fn tight(code: &str) -> String {
    let mut out = String::with_capacity(code.len());
    let mut chars = code.chars().peekable();
    while let Some(c) = chars.next() {
        if c.is_whitespace() {
            let mut run = String::from(c);
            while let Some(&n) = chars.peek().filter(|n| n.is_whitespace()) {
                run.push(n);
                chars.next();
            }
            let next = chars.peek().copied();
            let prev = out.chars().next_back();
            if matches!(next, Some('(' | '<')) || prev == Some('<') {
                continue;
            }
            out.push_str(&run);
        } else {
            out.push(c);
        }
    }
    out
}

/// Scans preprocessed text. The directive lines (`#extension`, `#line`, `#version`) are not code:
/// naming an extension is not a use of it.
pub(crate) fn scan_text(text: &str) -> Scan {
    let code = tight(
        &text
            .lines()
            .filter(|l| !l.trim_start().starts_with('#'))
            .collect::<Vec<_>>()
            .join("\n"),
    );
    let mut scan = Scan::default();
    let elements: Vec<&str> = code
        .match_indices("coopmat<")
        .map(|(at, s)| {
            let rest = &code[at + s.len()..];
            rest[..rest.find(',').unwrap_or(rest.len())].trim()
        })
        .collect();
    for half in ["bfloat16_t", "float16_t"] {
        if elements.contains(&half) {
            scan.half_types.push(half);
        }
    }
    if calls(&code, "coopMatMulAdd").next().is_some() {
        let any = |types: &[&str]| elements.iter().any(|e| types.contains(e));
        scan.units.push(if any(&["int8_t", "uint8_t"]) {
            ComputeUnit::Int8Coopmat
        } else if any(&["floate4m3_t", "floate5m2_t"]) {
            ComputeUnit::Fp8Coopmat
        } else if !scan.half_types.is_empty() {
            ComputeUnit::Coopmat
        } else {
            panic!("coopMatMulAdd over matrices of {elements:?}, which no unit names")
        });
    }
    if code.contains("coopVecMatMul") {
        scan.units.push(ComputeUnit::CoopVec);
    }
    let declared = bf16_names(&code);
    if calls(&code, "dot").any(|args| args.contains("bf16vec") || mentions(args, &declared)) {
        scan.units.push(ComputeUnit::Bf16Dot);
    }
    if code.contains("dotPacked4x8") {
        scan.units.push(ComputeUnit::Dp4a);
    }
    scan
}

/// `glslc -E` over `args` (the arguments the build script compiles one stem with, less the output
/// path), as text.
pub(crate) fn preprocess(args: &[&str]) -> String {
    let out = Command::new(env!("INFR_TEST_GLSLC"))
        .current_dir(env!("CARGO_MANIFEST_DIR"))
        .args(args)
        .arg("-E")
        .output()
        .unwrap_or_else(|e| panic!("glslc ({}) did not start: {e}", env!("INFR_TEST_GLSLC")));
    assert!(
        out.status.success(),
        "glslc -E {args:?} failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8_lossy(&out.stdout).into_owned()
}

/// The SPIR-V words of a built stem's shader compiled from `source` in place of its own file:
/// `args` are the arguments the build script compiles the stem with, its source path last, and the
/// source is read from stdin with the shader directory on the include path, so its `#include`s
/// resolve as the original's do. For a test that runs an edited copy of a kernel.
pub(crate) fn compile_source(args: &[&str], source: &str) -> Vec<u32> {
    use std::io::Write;
    let (_, flags) = args
        .split_last()
        .expect("a stem's arguments end with its source");
    let mut child = Command::new(env!("INFR_TEST_GLSLC"))
        .current_dir(env!("CARGO_MANIFEST_DIR"))
        .args(flags)
        .arg("-Ishaders")
        .args(["-", "-o", "-"])
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .unwrap_or_else(|e| panic!("glslc ({}) did not start: {e}", env!("INFR_TEST_GLSLC")));
    child
        .stdin
        .take()
        .expect("piped stdin")
        .write_all(source.as_bytes())
        .expect("write the source to glslc");
    let out = child.wait_with_output().expect("glslc ran");
    assert!(
        out.status.success(),
        "glslc {flags:?} on an edited source failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    crate::kernels::spv_words(&out.stdout)
}

/// The scan of one stem's preprocessed source.
pub(crate) fn scan_args(args: &[&str]) -> Scan {
    scan_text(&preprocess(args))
}

/// The scan of every stem of `built`, in its order, over the available threads.
pub(crate) fn scan_all<'a>(built: &[(&'a str, &[&str])]) -> Vec<(&'a str, Scan)> {
    map_all(built, scan_args)
}

/// `work` over the arguments of every stem of `built`, paired with its stem, in `built`'s order,
/// over the available threads.
pub(crate) fn map_all<'a, T: Send>(
    built: &[(&'a str, &[&str])],
    work: impl Fn(&[&str]) -> T + Sync,
) -> Vec<(&'a str, T)> {
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
    let next = AtomicUsize::new(0);
    let mut done: Vec<(usize, &'a str, T)> = std::thread::scope(|scope| {
        let workers: Vec<_> = (0..threads.min(built.len()))
            .map(|_| {
                scope.spawn(|| {
                    let mut mine = Vec::new();
                    loop {
                        let at = next.fetch_add(1, Ordering::Relaxed);
                        let Some((stem, args)) = built.get(at) else {
                            break;
                        };
                        mine.push((at, *stem, work(args)));
                    }
                    mine
                })
            })
            .collect();
        workers
            .into_iter()
            .flat_map(|w| w.join().expect("a scan worker panicked"))
            .collect()
    });
    done.sort_by_key(|(at, _, _)| *at);
    assert_eq!(done.len(), built.len(), "a stem was not scanned");
    for (i, (at, stem, _)) in done.iter().enumerate() {
        assert!(
            *at == i && *stem == built[i].0,
            "scan {i} is paired with stem {stem} (index {at}), not {}",
            built[i].0
        );
    }
    done.into_iter().map(|(_, stem, t)| (stem, t)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn units_follow_the_operand_types() {
        let mm =
            "coopmat<T, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA> a;\nc = coopMatMulAdd(a, b, c);";
        for (ty, unit) in [
            ("float16_t", ComputeUnit::Coopmat),
            ("bfloat16_t", ComputeUnit::Coopmat),
            ("int8_t", ComputeUnit::Int8Coopmat),
            ("floate4m3_t", ComputeUnit::Fp8Coopmat),
        ] {
            assert_eq!(scan_text(&mm.replace('T', ty)).units, [unit], "{ty}");
        }
        assert_eq!(
            scan_text("coopVecMatMulNV(a, b);").units,
            [ComputeUnit::CoopVec]
        );
        assert_eq!(
            scan_text("s += dotPacked4x8EXT(a, b);").units,
            [ComputeUnit::Dp4a]
        );
        let none = "s += dot(a, b); coopmat<float16_t, S, 16, 16, U> a; mydot(x);";
        assert!(scan_text(none).units.is_empty());
    }

    #[test]
    fn the_half_type_of_a_coopmat_is_reported() {
        let f16 = "coopmat<float16_t, S, 16, 16, U> a; coopmat<float, S, 16, 16, A> c;";
        assert_eq!(scan_text(f16).half_types, ["float16_t"]);
        let bf16 = "coopmat<bfloat16_t, S, 16, 16, U> a;";
        assert_eq!(scan_text(bf16).half_types, ["bfloat16_t"]);
    }

    #[test]
    fn a_bf16_dot_is_found_through_a_declared_variable() {
        let direct = "float s = float(dot(w, bf16vec4(x)));";
        assert_eq!(scan_text(direct).units, [ComputeUnit::Bf16Dot]);
        let declared = "bf16vec4 xb = bf16vec4(x);\nfloat s = float(dot(w, xb));";
        assert_eq!(scan_text(declared).units, [ComputeUnit::Bf16Dot]);
        let unrelated = "bf16vec4 xb = bf16vec4(x);\nfloat s = dot(a, b);";
        assert!(scan_text(unrelated).units.is_empty());
    }

    #[test]
    fn glslc_spaced_tokens_are_read() {
        let text = "coopmat < bfloat16_t, S, 16, 16, U > a;\nc = coopMatMulAdd (a, b, c);";
        let scan = scan_text(text);
        assert_eq!(scan.units, [ComputeUnit::Coopmat]);
        assert_eq!(scan.half_types, ["bfloat16_t"]);
    }

    #[test]
    fn directive_lines_are_not_code() {
        let text = "#extension GL_NV_cooperative_vector : require\n#line 3\nx;\n";
        assert_eq!(scan_text(text), Scan::default());
        let coopvec_directive = "#pragma coopVecMatMulNV\nx;";
        assert!(scan_text(coopvec_directive).units.is_empty());
    }
}
