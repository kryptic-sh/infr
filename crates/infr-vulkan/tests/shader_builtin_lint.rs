//! The built-in lint (plan 24): no shader, `shaders/math.glsl` included, calls a GLSL built-in
//! whose result Vulkan leaves loose, except the calls [`ALLOWED`] still lists.
//!
//! Vulkan holds `exp`, `log`, `pow`, `sqrt`, `inversesqrt`, the trigonometric and hyperbolic
//! functions and their inverses, the geometric functions built on a square root (`length`,
//! `distance`, `normalize`) and `fma` only to loose bounds (or none: `fma` may round twice), and
//! lets `round` break a tie either way, and drivers differ inside that freedom, so the same shader
//! gives different bits on different GPUs. math.glsl has replacements built from correctly
//! rounded operations, and calls none of these itself. [`ALLOWED`] lists the calls that have not
//! moved to it yet: per file, function and built-in, how many calls there are, generated once
//! from the tree and shrunk by each slice that moves a call site. The test fails when a file,
//! function and built-in has more calls than its entry allows (a new call goes through math.glsl
//! instead; one in math.glsl has no entry to take) and when it has fewer (a call site that moved
//! takes its count with it, so the list only ever shrinks honestly).
//!
//! Loose but not linted, each recorded in `docs/backlog.md` (B-GPU-MATH-LEFT): division `/`,
//! which Vulkan holds only to 2.5 ulp, is in too many shaders to list call by call today
//! (`math_div` is the exact replacement where a site needs one); `dot` and `mix`, whose
//! multiplies and adds Vulkan lets a driver order and contract as it likes; and the f16
//! conversions (`packHalf2x16`, `unpackHalf2x16`, `float16_t` casts), whose rounding direction is
//! the driver's unless a module declares it (see `spirv::with_rte_f16`).
//!
//! What the scanner does not see, none of which a shader does today: a built-in reached through
//! a macro that names it without a call (`#define E exp`); a call in a macro body counts once per
//! definition, not once per use, and a call written in a macro argument counts where it is
//! written; a `//` comment ending in `\`, which the preprocessor continues onto the next line,
//! ends at its own line here; and both branches of an `#if`/`#else` are scanned, so a function
//! header or brace that differs between branches can put a call under the wrong function.

use std::collections::BTreeMap;
use std::path::Path;

/// The built-ins this lint bans, sorted.
const BANNED: &[&str] = &[
    "acos",
    "acosh",
    "asin",
    "asinh",
    "atan",
    "atanh",
    "cos",
    "cosh",
    "distance",
    "exp",
    "exp2",
    "fma",
    "inversesqrt",
    "length",
    "log",
    "log2",
    "normalize",
    "pow",
    "round",
    "sin",
    "sinh",
    "sqrt",
    "tan",
    "tanh",
];

/// The library of replacements: linted like every shader, and never in [`ALLOWED`].
const LIBRARY: &str = "math.glsl";

/// The calls not yet moved to math.glsl, as (file, function, built-in, number of calls), sorted.
/// The function is the GLSL function the call sits in, `#define NAME` for a macro body, or
/// `<global>` for a global initializer.
const ALLOWED: &[(&str, &str, &str, usize)] = &[
    ("argmax_prob.comp", "main", "exp", 4),
    ("attn.comp", "main", "exp", 2),
    ("attn.comp", "main", "sqrt", 1),
    ("attn_combine.comp", "main", "exp", 1),
    ("attn_decode.comp", "main", "exp", 1),
    ("attn_decode.comp", "main", "sqrt", 1),
    ("attn_flash.comp", "main", "sqrt", 1),
    ("attn_flash_own.comp", "main", "sqrt", 1),
    ("attn_flash_partial.comp", "main", "sqrt", 1),
    ("attn_flash_reg.comp", "main", "sqrt", 1),
    ("attn_flash_sg.comp", "main", "sqrt", 1),
    ("attn_flash_softmax.glsl", "#define FLASH_CORR", "exp", 1),
    ("attn_flash_softmax.glsl", "#define FLASH_P", "exp", 1),
    ("attn_flash_warp.comp", "main", "sqrt", 1),
    ("attn_ktile.comp", "main", "exp", 1),
    ("attn_ktile.comp", "main", "sqrt", 1),
    ("attn_kv.comp", "main", "exp", 6),
    ("attn_kv.comp", "main", "sqrt", 1),
    ("attn_nc_fa.comp", "main", "exp", 2),
    ("attn_nc_fa.comp", "main", "sqrt", 1),
    ("attn_partial.comp", "main", "exp", 1),
    ("attn_partial.comp", "main", "sqrt", 1),
    ("attn_partial_dsplit.comp", "main", "exp", 1),
    ("attn_partial_dsplit.comp", "main", "sqrt", 1),
    ("attn_partial_mrows.comp", "main", "exp", 1),
    ("attn_partial_mrows.comp", "main", "sqrt", 1),
    ("attn_softmax.comp", "main", "exp", 2),
    ("attn_temp.comp", "main", "log", 1),
    ("compress_pool.comp", "main", "exp", 1),
    ("compress_pool.comp", "main", "fma", 1),
    ("conv1d_silu.comp", "#define CONV_OUT", "exp", 1),
    ("conv1d_silu_par.comp", "#define CONV_OUT", "exp", 1),
    ("deltanet.comp", "main", "exp", 3),
    ("deltanet.comp", "main", "log", 1),
    ("deltanet.comp", "main", "sqrt", 2),
    ("deltanet_chunked.comp", "main", "exp", 7),
    ("deltanet_chunked.comp", "main", "log", 1),
    ("deltanet_chunked.comp", "main", "sqrt", 2),
    ("deltanet_gates.comp", "main", "exp", 2),
    ("deltanet_gates.comp", "main", "log", 1),
    ("deltanet_gates_seq.comp", "main", "exp", 3),
    ("deltanet_gates_seq.comp", "main", "log", 1),
    ("deltanet_norm.comp", "main", "sqrt", 2),
    ("deltanet_prep.comp", "main", "sqrt", 2),
    ("deltanet_scan.comp", "main", "exp", 5),
    ("deltanet_strided.comp", "main", "exp", 3),
    ("deltanet_strided.comp", "main", "log", 1),
    ("deltanet_strided.comp", "main", "sqrt", 2),
    ("dg_eb_sample.comp", "main", "exp", 3),
    ("dg_eb_sample.comp", "main", "log", 1),
    ("head_gate.comp", "main", "exp", 1),
    ("hyper_mix.comp", "main", "exp", 3),
    ("hyper_post.comp", "main", "fma", 1),
    ("hyper_pre.comp", "main", "fma", 1),
    ("layernorm.comp", "main", "inversesqrt", 1),
    ("math_bench.comp", "main", "exp2", 1),
    ("math_bench.comp", "main", "fma", 1),
    ("math_bench.comp", "main", "inversesqrt", 1),
    ("math_bench.comp", "main", "round", 1),
    ("math_bench.comp", "main", "sqrt", 1),
    ("mla.comp", "main", "exp", 3),
    ("moe_sample.comp", "main", "exp", 1),
    ("moe_shared_expert_add.comp", "main", "exp", 1),
    ("moe_topk.comp", "score_of", "exp", 3),
    ("moe_topk.comp", "score_of", "log", 1),
    ("moe_topk.comp", "score_of", "sqrt", 1),
    ("moe_topk.comp", "sel_score", "exp", 3),
    ("moe_topk.comp", "sel_score", "log", 1),
    ("moe_topk.comp", "sel_score", "sqrt", 1),
    ("moe_topk.comp", "select_topk", "exp", 1),
    ("moe_topk.comp", "weights_of", "exp", 2),
    ("mul_sigmoid.comp", "main", "exp", 1),
    ("native_gemm_dp4a_kq.comp", "main", "fma", 8),
    ("native_gemm_i8cm_kq.comp", "main", "fma", 4),
    ("native_gemm_kq_fma.comp", "main", "fma", 8),
    ("native_gemv_kq_warp.comp", "dot4b", "fma", 3),
    ("native_gemv_kq_warp.comp", "main", "fma", 15),
    ("native_gemv_kq_warp_mrow.comp", "dot4b", "fma", 3),
    ("native_gemv_kq_warp_mrow.comp", "main", "fma", 15),
    ("qk_norm_rope.comp", "main", "inversesqrt", 1),
    ("qk_norm_rope_interleaved.comp", "main", "inversesqrt", 1),
    ("quant_turbo.comp", "main", "sqrt", 2),
    ("rmsnorm.comp", "main", "exp", 1),
    ("rmsnorm.comp", "main", "inversesqrt", 1),
    ("safe_tanh.glsl", "safe_tanh", "tanh", 1),
    ("sample_topk.comp", "main", "exp", 1),
    ("silu_mul.comp", "main", "exp", 1),
    ("silu_mul_fused.comp", "main", "exp", 1),
    ("softmax.comp", "main", "exp", 2),
];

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

fn is_ident(c: char) -> bool {
    c.is_ascii_alphanumeric() || c == '_'
}

/// The banned calls in one shader's source, counted per (function, built-in): an identifier in
/// [`BANNED`] that is not a method (no `.` before it) and is followed by `(`, on the same line or
/// a later one, with the function it sits in found by brace depth.
fn banned_calls(src: &str) -> BTreeMap<(String, String), usize> {
    let src = strip_comments(src);
    let mut found = BTreeMap::new();
    // The code with its preprocessor directives blanked, newlines kept; only a macro body among
    // the directives can hold a call, and it is counted on its own.
    let mut code = String::with_capacity(src.len());
    let mut lines = src.lines();
    while let Some(line) = lines.next() {
        if !line.trim_start().starts_with('#') {
            code.push_str(line);
            code.push('\n');
            continue;
        }
        let mut text = line.to_string();
        code.push('\n');
        while text.ends_with('\\') {
            text.pop();
            text.push_str(lines.next().unwrap_or(""));
            code.push('\n');
        }
        if let Some(rest) = text.trim_start()[1..].trim_start().strip_prefix("define") {
            let name: String = rest
                .trim_start()
                .chars()
                .take_while(|&c| is_ident(c))
                .collect();
            for ((_, b), n) in banned_calls(&format!("void m() {{ {text} }}")) {
                *found.entry((format!("#define {name}"), b)).or_default() += n;
            }
        }
    }
    let chars: Vec<char> = code.chars().collect();
    let mut depth = 0usize;
    // Text at depth 0 since the last `;` or `}`: the next `{` there opens what it declares.
    let mut header = String::new();
    let mut scope = String::from("<global>");
    // The last character before the current one that is not whitespace.
    let mut prev = ' ';
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        if is_ident(c) {
            let start = i;
            while i < chars.len() && is_ident(chars[i]) {
                i += 1;
            }
            let word: String = chars[start..i].iter().collect();
            let next = chars[i..].iter().find(|c| !c.is_whitespace());
            if next == Some(&'(') && prev != '.' && BANNED.contains(&word.as_str()) {
                let s = if depth == 0 {
                    "<global>"
                } else {
                    scope.as_str()
                };
                *found.entry((s.to_string(), word.clone())).or_default() += 1;
            }
            if depth == 0 {
                header.push_str(&word);
            }
            prev = chars[i - 1];
            continue;
        }
        match c {
            '{' => {
                if depth == 0 {
                    scope = declared_name(&header);
                }
                depth += 1;
            }
            '}' => {
                depth = depth.saturating_sub(1);
                if depth == 0 {
                    header.clear();
                }
            }
            ';' if depth == 0 => header.clear(),
            _ if depth == 0 => header.push(c),
            _ => {}
        }
        if !c.is_whitespace() {
            prev = c;
        }
        i += 1;
    }
    found
}

/// The name a depth-0 `{` opens: the identifier before the header's first `(` other than
/// `layout`'s (a function), else the header's last identifier (a block or struct).
fn declared_name(header: &str) -> String {
    let mut rest = header;
    while let Some(p) = rest.find('(') {
        let before = rest[..p].trim_end();
        let name: String = before
            .chars()
            .rev()
            .take_while(|&c| is_ident(c))
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
            .collect();
        if name != "layout" && !name.is_empty() {
            return name;
        }
        rest = &rest[p + 1..];
    }
    header
        .split(|c: char| !is_ident(c))
        .rfind(|w| !w.is_empty())
        .unwrap_or("<global>")
        .to_string()
}

type Uses = BTreeMap<(String, String, String), usize>;

/// Every banned call in `dir`'s `.comp` and `.glsl` files, counted per (file, function,
/// built-in), and the names of the files read.
fn scan(dir: &Path) -> (Uses, Vec<String>) {
    let mut uses = Uses::new();
    let mut files = Vec::new();
    for entry in std::fs::read_dir(dir).expect("read shaders/") {
        let path = entry.expect("shaders/ entry").path();
        let name = path.file_name().unwrap().to_string_lossy().to_string();
        let ext = path.extension().and_then(|e| e.to_str());
        if !matches!(ext, Some("comp" | "glsl")) {
            continue;
        }
        let src = std::fs::read_to_string(&path).expect("read shader");
        for ((f, b), n) in banned_calls(&src) {
            uses.insert((name.clone(), f, b), n);
        }
        files.push(name);
    }
    (uses, files)
}

/// What the lint reports for the calls found against an allowlist: the (file, function,
/// built-in) with more calls than allowed, and those with fewer, each as the entry it should
/// have (a count of 0 means delete it).
fn verdict(uses: &Uses, allowed: &[(&str, &str, &str, usize)]) -> (Vec<String>, Vec<String>) {
    let listed: Uses = allowed
        .iter()
        .map(|&(a, b, c, n)| ((a.to_string(), b.to_string(), c.to_string()), n))
        .collect();
    let fmt = |(a, b, c): &(String, String, String), n: usize, was: usize| {
        format!("(\"{a}\", \"{b}\", \"{c}\", {n}), // allowed {was}")
    };
    let over = uses
        .iter()
        .filter_map(|(k, &n)| {
            let was = listed.get(k).copied().unwrap_or(0);
            (n > was).then(|| fmt(k, n, was))
        })
        .collect();
    let under = listed
        .iter()
        .filter_map(|(k, &was)| {
            let n = uses.get(k).copied().unwrap_or(0);
            (n < was).then(|| fmt(k, n, was))
        })
        .collect();
    (over, under)
}

#[test]
fn no_shader_calls_a_loose_builtin_outside_math_glsl() {
    assert!(
        ALLOWED
            .windows(2)
            .all(|w| (w[0].0, w[0].1, w[0].2) < (w[1].0, w[1].1, w[1].2)),
        "ALLOWED must be sorted and free of duplicates"
    );
    assert!(
        ALLOWED.iter().all(|e| e.0 != LIBRARY && e.3 > 0),
        "ALLOWED may not list {LIBRARY} or a count of 0"
    );
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("shaders");
    let (uses, files) = scan(&dir);
    assert!(
        files.len() > 100 && files.iter().any(|f| f == LIBRARY),
        "read {} shaders in {} ({LIBRARY} among them or not): the lint ran over the wrong \
         directory",
        files.len(),
        dir.display()
    );
    let (over, under) = verdict(&uses, ALLOWED);
    assert!(
        over.is_empty(),
        "shaders call GLSL built-ins Vulkan leaves loose; use math.glsl's replacement instead \
         (or, for a call being moved in a later slice, raise its entry in ALLOWED):\n{}",
        over.join("\n")
    );
    assert!(
        under.is_empty(),
        "ALLOWED allows calls no shader makes any more; lower these entries (0: delete it):\n{}",
        under.join("\n")
    );
}

/// The scanner on a made-up shader: calls counted by function, macro and global initializer,
/// across a line break too; nothing from comments, longer names (`math_sqrt`, `exp2f_like`), a
/// banned name not called, or the `.length()` method.
#[test]
fn the_lint_counts_calls_by_scope_and_skips_what_is_not_a_call() {
    let src = r#"
#version 460
#define SOFTPLUS(x) log(1.0 + \
    exp(x))
layout(binding = 0) buffer B { float y[]; };
const float K = sqrt(2.0);
// exp(1.0) in a comment
float f(float x) {
    /* tanh(x) in a block comment */
    if (x > 0.0) { return math_sqrt(x) + exp2f_like(x) + float(y.length()); }
    float exp = 1.0;
    return pow (x, exp) + pow(x, 2.0) + length
        (vec2(x));
}
void main() { y[0] = f(inversesqrt(y[1])); }
"#;
    let got: Vec<((String, String), usize)> = banned_calls(src).into_iter().collect();
    let want = [
        ("#define SOFTPLUS", "exp", 1),
        ("#define SOFTPLUS", "log", 1),
        ("<global>", "sqrt", 1),
        ("f", "length", 1),
        ("f", "pow", 2),
        ("main", "inversesqrt", 1),
    ];
    let want: Vec<((String, String), usize)> = want
        .iter()
        .map(|&(a, b, n)| ((a.to_string(), b.to_string()), n))
        .collect();
    assert_eq!(got, want);

    // The verdict: more calls than allowed is over, fewer (none at all included) is under.
    let key = |f: &str| ("a.comp".to_string(), f.to_string(), "exp".to_string());
    let uses: Uses = [(key("main"), 2)].into_iter().collect();
    let (over, under) = verdict(
        &uses,
        &[("a.comp", "f", "exp", 1), ("a.comp", "main", "exp", 1)],
    );
    assert_eq!(over, ["(\"a.comp\", \"main\", \"exp\", 2), // allowed 1"]);
    assert_eq!(under, ["(\"a.comp\", \"f\", \"exp\", 0), // allowed 1"]);
    let (over, under) = verdict(&uses, &[("a.comp", "main", "exp", 3)]);
    assert!(over.is_empty());
    assert_eq!(under, ["(\"a.comp\", \"main\", \"exp\", 2), // allowed 3"]);
    let (over, under) = verdict(&uses, &[("a.comp", "main", "exp", 2)]);
    assert!(over.is_empty() && under.is_empty());
}

/// No shader calls `dotPacked4x8AccSatEXT` (`OpSDotAccSatKHR`): GPUs whose hardware accelerates
/// `integerDotProduct4x8BitPackedSignedAccelerated` without hardware saturating accumulation fall
/// back to software saturation (~2x slower on NVIDIA TU117/MX550). Every dp4a block accumulates at
/// most 32 signed `int8 × int8` products (`|acc| <= 524,288 << i32::MAX`), so
/// `acc += dotPacked4x8EXT(a, b)` is bitwise identical and maps directly to `OpSDotKHR`.
#[test]
fn no_shader_calls_dot_packed_4x8_acc_sat() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("shaders");
    let mut hits = Vec::new();
    let mut files = 0usize;
    for entry in std::fs::read_dir(&dir).expect("read shaders/") {
        let path = entry.expect("shaders/ entry").path();
        let ext = path.extension().and_then(|e| e.to_str());
        if !matches!(ext, Some("comp" | "glsl")) {
            continue;
        }
        files += 1;
        let src = strip_comments(&std::fs::read_to_string(&path).expect("read shader"));
        if src.contains("dotPacked4x8AccSatEXT") {
            hits.push(path.file_name().unwrap().to_string_lossy().to_string());
        }
    }
    assert!(files > 100, "read {files} shaders in {}", dir.display());
    hits.sort();
    assert!(
        hits.is_empty(),
        "shaders call dotPacked4x8AccSatEXT (use `acc += dotPacked4x8EXT(a, b)` instead):\n{}",
        hits.join("\n")
    );
}
