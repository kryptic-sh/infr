//! Tripwire for the silent-missing-kernel class: every kernel name the executor can dispatch
//! must exist in the compiled MSL library.
//!
//! Why this exists: the executor's pipeline cap-checks treat a missing function as "capability
//! absent" and fall back gracefully — correct behavior for genuinely capped devices, but it
//! also means a kernel that silently VANISHES from the library (e.g. a rebase restoring a stale
//! copy of the shader source, as happened once: the native-read KV kernels disappeared and
//! q4_0 decode at depth ran 3x slower with zero errors anywhere) degrades performance invisibly
//! instead of failing. This test turns that class red. It compares, both ways, the kernels the
//! MSL sources declare with the names in the executor (exec.rs and the modules in exec/).
//!
//! Everything but the last test only reads source text, so it runs on every OS. That last one
//! compiles the library on a Mac and checks that the text was read as Metal reads it.

mod exec_source;
use exec_source::{all_src_files, exec_files, exec_src, strip_inline_test_mod};
use std::collections::BTreeSet;
use std::path::Path;

/// Literals shaped like a kernel name that are deliberately not one: `linear_quik_bogus` is the
/// fake base in exec/exec_tests.rs's `qui_linear_kerns` loud-miss assertion.
const NOT_KERNELS: &[&str] = &["linear_quik_bogus"];

/// Executor files that legitimately name no kernel, because they run a host-only path.
///
/// `exec/sparse_sc.rs` is the host reference fallback for the experimental `Op::ExpSparseSoft`
/// (`kernels.exp_sparse_sc`, off by default): the Metal MSL kernel is unported, so the file pulls
/// the inputs to the host and dispatches nothing. Every other executor file must yield a kernel
/// name. Each entry is checked by `every_host_only_exemption_is_a_kernel_free_executor_file`, so
/// one that stops being host-only, or stops being an executor file, goes red.
const HOST_ONLY_EXEC_FILES: &[&str] = &["exec/sparse_sc.rs"];

/// Strip ALL whitespace, so a shader tripwire matches on TOKENS rather than on exact source
/// formatting.
///
/// These `.metal` files are macro bodies with column-aligned `\` line continuations: adding one
/// long line re-pads the backslash column of its neighbours, and a formatter that rewrites
/// `16u * (sgid >> 1)` to `16u*(sgid>>1)` changes not one bit of generated code. A raw
/// `src.contains("...")` tripwire goes red on both — a false failure that teaches the next
/// person to "fix" the test, which is exactly how a tripwire stops being trusted. Comparing
/// de-spaced needles against de-spaced source survives reformatting while still going red if
/// the operative expression actually changes.
fn despace(s: &str) -> String {
    s.chars().filter(|c| !c.is_whitespace()).collect()
}

/// Assert `needle` appears in `src`, ignoring whitespace. Panics with the needle for a readable
/// failure (the de-spaced haystack is a useless thing to print).
#[track_caller]
fn asserts_token_seq(src: &str, needle: &str) {
    assert!(
        despace(src).contains(&despace(needle)),
        "shader tripwire: expected to find `{needle}` (ignoring whitespace).\n\
         If this optimization was removed ON PURPOSE, delete the tripwire in the same commit \
         and say so — do not relax it.",
    );
}

// The four tripwires below guard OPTIMIZATIONS, not correctness. The parity tests pass whether
// or not these are present (a reverted optimization is still numerically right, just slower), so
// nothing else in the suite would notice if one silently vanished — the exact failure mode this
// file's header describes. That is why they assert on shader source at all.

#[test]
fn iq4nl_has_a_native_four_row_decode_body() {
    let src = include_str!("../shaders/linear.metal");
    asserts_token_seq(src, "inline void linear_iq4nl_body");
    asserts_token_seq(src, "kernel void linear_iq4nl_add");
}

#[test]
fn four_row_attention_has_a_wide_kv_chunk() {
    let src = include_str!("../shaders/attention.metal");
    asserts_token_seq(src, "template<uint hd, uint NSG, uint C>");
    asserts_token_seq(src, "constexpr uint NP = C / 64u");
    asserts_token_seq(src, "host_name(\"attnflash2_c128_f16kv_hd128\")");
}

#[test]
fn deep_prefill_attention_has_c256_kv_chunks() {
    let src = include_str!("../shaders/attention.metal");
    asserts_token_seq(src, "host_name(\"attnflash2_c256_f16kv_hd64\")");
    asserts_token_seq(src, "host_name(\"attnflash2_c256_f16kv_hd128\")");
    asserts_token_seq(src, "attnflash2_f16kv_rego_t<64, 4, 256>");
    asserts_token_seq(src, "attnflash2_f16kv_t<128, 4, 256>");
}

#[test]
fn small_batch_depth_attention_uses_gqa_split_flash() {
    let src = include_str!("../shaders/attention.metal");
    asserts_token_seq(src, "host_name(\"attnflash2_gqa_f16kv_hd64\")");
    asserts_token_seq(src, "host_name(\"attnflash2_gqa_f16kv_hd128\")");
    asserts_token_seq(src, "host_name(\"attnflash2_gqa_f16kv_hd256\")");
    asserts_token_seq(src, "kernel void attnflash2_gqa_reduce_f32");
    asserts_token_seq(src, "attnflash2_gqa_f16kv_t<64, 4, 32, 1>");
    asserts_token_seq(src, "attnflash2_gqa_f16kv_t<128, 4, 32, 2>");
    asserts_token_seq(src, "attnflash2_gqa_f16kv_t<256, 4, 32, 2>");
    asserts_token_seq(src, "constant constexpr uint ATTN_GQA_MAX_SPLITS = 32u;");
    asserts_token_seq(src, "threadgroup float tg_w[ATTN_GQA_MAX_SPLITS];");
}

#[test]
fn moe_cmm_masks_inactive_matrix_row_fragments() {
    // Partial expert tiles must skip dead 8-row fragments instead of running the full MMA and
    // discarding half of it (see moe.metal). `row_base` is derived from `sgid` alone, which is
    // what keeps the branch simdgroup-uniform and the `simdgroup_barrier` inside it legal.
    let src = include_str!("../shaders/moe.metal");
    asserts_token_seq(src, "uint row_base = 16u * (sgid >> 1);");
    asserts_token_seq(src, "if (row_base + 8u < nr1) {");
    asserts_token_seq(src, "else if (row_base < nr1) {");
}

#[test]
fn q5k_reconstructs_four_codes_per_word() {
    // SWAR: rebuild four 5-bit codes per word (4-bit code | 5th bit) instead of decoding 16
    // bytes one at a time.
    let src = concat!(
        include_str!("../shaders/linear_decode.metal"),
        include_str!("../shaders/linear.metal")
    );
    asserts_token_seq(src, "uint packed = (q & 0x0F0F0F0Fu)");
    asserts_token_seq(src, "(h & 0x01010101u) << 4u");
    asserts_token_seq(src, "as_type<uchar4>(packed)");
}

#[test]
fn q4k_q5k_use_wide_headers_only_for_cooperative_prefill() {
    let linear = concat!(
        include_str!("../shaders/linear_decode.metal"),
        include_str!("../shaders/linear.metal")
    );
    asserts_token_seq(linear, "inline uint4 load_k4_header");
    asserts_token_seq(linear, "inline uint2 decode_k4_scale_min");
    asserts_token_seq(linear, "template<bool WIDE> inline void decode16_q4k");
    asserts_token_seq(linear, "template<bool WIDE> inline void decode16_q5k");
    asserts_token_seq(linear, "#define DEC16_Q4K(wk) decode16_q4k<false>");
    asserts_token_seq(linear, "#define DEC16_Q5K(wk) decode16_q5k<false>");

    let moe = include_str!("../shaders/moe.metal");
    asserts_token_seq(moe, "CMM_KERNEL(linear_q4k_cmm, DEC16_Q4K_WIDE)");
    asserts_token_seq(moe, "CMM_KERNEL(linear_q5k_cmm, DEC16_Q5K_WIDE)");
    let compact = despace(moe);
    assert_eq!(compact.matches("DEC16_Q4K_WIDE").count(), 1);
    assert_eq!(compact.matches("DEC16_Q5K_WIDE").count(), 1);

    asserts_token_seq(moe, "GEMV_KERNEL(linear_q5k, DEC16_Q5K)");
    asserts_token_seq(moe, "RT_KERNEL(linear_q4k_rt, DEC16_Q4K)");
    asserts_token_seq(moe, "RT_KERNEL(linear_q5k_rt, DEC16_Q5K)");
    asserts_token_seq(moe, "CMMKS_KERNEL(linear_q4k_cmm_ks, DEC16_Q4K)");
    asserts_token_seq(moe, "CMMKS_KERNEL(linear_q5k_cmm_ks, DEC16_Q5K)");
    asserts_token_seq(moe, "HGEMM_KERNEL(linear_q4k_hmm, DEC16_Q4K)");
    asserts_token_seq(moe, "HGEMM_KERNEL(linear_q5k_hmm, DEC16_Q5K)");
    asserts_token_seq(moe, "MOE_CMM_KERNEL(linear_q4k_cmm_id, DEC16_Q4K");
    asserts_token_seq(moe, "MOE_CMM_KERNEL(linear_q4k_cmm_id_w, DEC16_Q4K");

    let gather = include_str!("../shaders/embed_gather.metal");
    asserts_token_seq(gather, "EMBED_GATHER_KERNEL(embed_gather_q4k, DEC16_Q4K)");
}

#[test]
fn q5k_four_row_can_prefer_the_existing_row_tile() {
    let exec = exec_src();
    // The knob is `kernels.metal.q5k_rt` (`INFR_METAL_Q5K_RT`), read once off the backend's
    // config. The tripwire follows the
    // value, not the spelling.
    asserts_token_seq(exec, "let q5k_rt = self.metal().q5k_rt;");
    asserts_token_seq(exec, "prefer_q5k_rt(qw.kern, m, q5k_rt)");
}

#[test]
fn regular_cmm_unrolls_its_fixed_tile_loops() {
    let src = include_str!("../shaders/moe.metal");
    asserts_token_seq(
        src,
        "#define CMM_UNROLL(x) _Pragma(\"clang loop unroll(full)\") for (x)",
    );
    let compact = despace(src);
    let cmm = compact
        .split_once(&despace(
            "#define CMM_KERNEL_TYPED(NAME, DEC, WTYPE, WMAT, XTYPE, XVEC, XMAT, SHWORDS, SBOFF)",
        ))
        .unwrap()
        .1
        .split_once(&despace("#define CMMKS_KERNEL(NAME, DEC)"))
        .unwrap()
        .0;
    assert!(cmm.matches("CMM_UNROLL").count() >= 8);
}

#[test]
fn split_k_cmm_unrolls_its_fixed_tile_loops() {
    let src = include_str!("../shaders/moe.metal");
    let compact = despace(src);
    let cmm_ks = compact
        .split_once(&despace(
            "#define CMMKS_KERNEL_TYPED(NAME, DEC, WTYPE, WMAT, XTYPE, XVEC, XMAT, SHWORDS, SBOFF)",
        ))
        .unwrap()
        .1
        .split_once(&despace("#define CMMKS_KERNEL(NAME, DEC)"))
        .unwrap()
        .0;
    assert!(cmm_ks.matches("CMM_UNROLL").count() >= 8);
}

#[test]
fn f16_linear_reads_the_bound_weight_directly() {
    let shader = include_str!("../shaders/linear.metal");
    asserts_token_seq(shader, "kernel void linear_f16");

    let exec = exec_src();
    asserts_token_seq(exec, "DType::F16 if f16_native => (\"linear_f16\", 2u64)");
}

#[test]
fn f16_aligned_multirow_linear_uses_the_cooperative_tile() {
    let shader = include_str!("../shaders/moe.metal");
    asserts_token_seq(shader, "CMM_F16_KERNEL(linear_f16_cmm, DEC16_F16)");

    let exec = exec_src();
    asserts_token_seq(exec, "f16_native && m >= 8");
    asserts_token_seq(exec, "self.pipelines.get(\"linear_f16_cmm\")");
}

#[test]
fn f16_small_multirow_linear_uses_the_exact_row_tile() {
    let shader = include_str!("../shaders/moe.metal");
    asserts_token_seq(shader, "RT_KERNEL(linear_f16_rt, DEC16_F16)");

    let exec = exec_src();
    asserts_token_seq(exec, "let f16_rt = f16_native && (2..16).contains(&m)");
    asserts_token_seq(exec, "Some(\"linear_f16_rt\")");
}

#[test]
fn f32_linear_reads_the_bound_weight_directly() {
    let exec = exec_src();
    // The gate is `kernels.metal.f32_native` (`INFR_METAL_F32_NATIVE`), read off the backend's
    // config.
    asserts_token_seq(
        exec,
        "let f32_native = wdt == DType::F32 && mcfg.f32_native;",
    );
    asserts_token_seq(exec, "DType::F32 if f32_native => (\"linear_f32\", 4u64)");
}

#[test]
fn f32_aligned_multirow_linear_uses_the_cooperative_tile() {
    let shader = include_str!("../shaders/moe.metal");
    asserts_token_seq(shader, "CMM_F32_KERNEL(linear_f32_cmm, DEC16_F32)");

    let exec = exec_src();
    asserts_token_seq(exec, "f32_native && m >= 8");
    asserts_token_seq(exec, "self.pipelines.get(\"linear_f32_cmm\")");
}

#[test]
fn f32_small_multirow_linear_uses_the_exact_row_tile() {
    let shader = include_str!("../shaders/moe.metal");
    asserts_token_seq(shader, "RT_KERNEL(linear_f32_rt, DEC16_F32)");

    let exec = exec_src();
    asserts_token_seq(exec, "let f32_rt = f32_native && (2..16).contains(&m)");
    asserts_token_seq(exec, "Some(\"linear_f32_rt\")");
}

#[test]
fn bf16_linear_reads_the_bound_weight_directly() {
    let shader = include_str!("../shaders/linear.metal");
    asserts_token_seq(shader, "kernel void linear_bf16");
    asserts_token_seq(shader, "as_type<float>((uint)wo[i] << 16u)");

    let exec = exec_src();
    asserts_token_seq(
        exec,
        "DType::Bf16 if bf16_native => (\"linear_bf16\", 2u64)",
    );
}

#[test]
fn bf16_multirow_linear_uses_the_exact_row_tile() {
    let shader = include_str!("../shaders/moe.metal");
    asserts_token_seq(shader, "RT_KERNEL(linear_bf16_rt, DEC16_BF16)");

    let exec = exec_src();
    asserts_token_seq(exec, "let bf16_rt = bf16_native && m >= 2");
    asserts_token_seq(exec, "Some(\"linear_bf16_rt\")");
}

#[test]
fn bf16_aligned_multirow_linear_uses_the_cooperative_tile() {
    let shader = include_str!("../shaders/moe.metal");
    asserts_token_seq(shader, "CMM_BF16_KERNEL(linear_bf16_cmm, DEC16_BF16)");

    let exec = exec_src();
    asserts_token_seq(exec, "bf16_native && m >= 6");
    asserts_token_seq(exec, "self.pipelines.get(\"linear_bf16_cmm\")");
}

// The two below test the TRIPWIRE ITSELF. A guard nobody has watched fail is not a guard: it can
// rot into a tautology (matching something that is always present) and nothing would say so.

#[test]
#[should_panic(expected = "shader tripwire")]
fn a_tripwire_goes_red_when_its_optimization_is_removed() {
    let gutted =
        include_str!("../shaders/moe.metal").replace("uint row_base = 16u * (sgid >> 1);", "");
    asserts_token_seq(&gutted, "uint row_base = 16u * (sgid >> 1);");
}

#[test]
fn a_tripwire_survives_reformatting_of_its_optimization() {
    let reformatted = include_str!("../shaders/moe.metal").replace(
        "uint row_base = 16u * (sgid >> 1);",
        "uint row_base=16u*(sgid>>1);", // same tokens, no whitespace
    );
    asserts_token_seq(&reformatted, "uint row_base = 16u * (sgid >> 1);");
}

/// What one scan of Rust source text finds: `code` without its `//` and `/* */` comments (string
/// literals kept whole), the content of each string literal, and whether the quotes paired up. A
/// stray `"` leaves `balanced` false; `\"` inside a string is honoured, so the literal list and
/// the pairing result agree on where a literal ends.
struct ScannedSource {
    code: String,
    literals: Vec<String>,
    balanced: bool,
}

fn scan_source(src: &str) -> ScannedSource {
    let mut out = String::with_capacity(src.len());
    let mut literals = Vec::new();
    let mut current = String::new();
    let mut chars = src.chars().peekable();
    let mut in_string = false;
    while let Some(c) = chars.next() {
        match c {
            '\\' if in_string => {
                out.push(c);
                current.push(c);
                if let Some(escaped) = chars.next() {
                    out.push(escaped);
                    current.push(escaped);
                }
            }
            '"' => {
                in_string = !in_string;
                out.push(c);
                if in_string {
                    current.clear();
                } else {
                    literals.push(std::mem::take(&mut current));
                }
            }
            '/' if !in_string && chars.peek() == Some(&'/') => {
                while chars.next_if(|&c| c != '\n').is_some() {}
            }
            '/' if !in_string && chars.peek() == Some(&'*') => {
                chars.next();
                let mut last = ' ';
                for c in chars.by_ref() {
                    if last == '*' && c == '/' {
                        break;
                    }
                    last = c;
                }
                out.push(' ');
            }
            _ => {
                out.push(c);
                if in_string {
                    current.push(c);
                }
            }
        }
    }
    ScannedSource {
        code: out,
        literals,
        balanced: !in_string,
    }
}

/// `src` without its `//` and `/* */` comments, string literals kept whole.
fn strip_comments(src: &str) -> String {
    scan_source(src).code
}

fn is_ident(c: char) -> bool {
    c.is_ascii_alphanumeric() || c == '_'
}

/// The identifier `s` starts with, after any whitespace.
fn leading_ident(s: &str) -> &str {
    let s = s.trim_start();
    &s[..s.find(|c| !is_ident(c)).unwrap_or(s.len())]
}

/// The name of every kernel function the MSL sources declare: written out, as a template's
/// `host_name`, or through a macro whose first parameter is `NAME`.
fn library_kernels() -> BTreeSet<String> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("shaders");
    let src: String = std::fs::read_dir(dir)
        .expect("read shaders/")
        .map(|entry| entry.expect("read an entry of shaders/").path())
        .filter(|path| path.extension().is_some_and(|x| x == "metal"))
        .map(|path| strip_comments(&std::fs::read_to_string(path).expect("read a shader")))
        .collect();

    let mut kernels = BTreeSet::new();
    for (at, attr) in src.match_indices("host_name(\"") {
        kernels.insert(leading_ident(&src[at + attr.len()..]).to_string());
    }
    for (at, decl) in src.match_indices("kernel void ") {
        // A template declares no function of its own; its `host_name` instantiations do.
        let head = &src[..at];
        let head = &head[head.rfind(['}', ';']).map_or(0, |i| i + 1)..];
        if !head.contains("template<") {
            kernels.insert(leading_ident(&src[at + decl.len()..]).to_string());
        }
    }
    for (at, define) in src.match_indices("#define ") {
        let rest = &src[at + define.len()..];
        let name = leading_ident(rest);
        if !rest[name.len()..].starts_with("(NAME") {
            continue;
        }
        for (use_at, call) in src.match_indices(&format!("{name}(")) {
            if !src[..use_at].ends_with(is_ident) {
                kernels.insert(leading_ident(&src[use_at + call.len()..]).to_string());
            }
        }
    }
    // The macros' own parameter, from their definitions.
    kernels.remove("NAME");
    kernels
}

/// Every plain [a-z0-9_] string literal in the Rust source `src`, outside comments.
fn literals(src: &str) -> BTreeSet<String> {
    scan_source(src)
        .literals
        .into_iter()
        .filter(|lit| {
            !lit.is_empty()
                && lit
                    .chars()
                    .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_')
        })
        .collect()
}

/// The names `qui_linear_kerns` builds: every `kset!` base with every suffix the macro appends.
fn derived_names(src: &str) -> BTreeSet<String> {
    let src = strip_comments(src);
    let args = |open: &'static str| {
        src.split(open)
            .skip(1)
            .map(|rest| rest.split('"').next().unwrap_or_default())
    };
    args("kset!(\"")
        .flat_map(|base| args("concat!($b, \"").map(move |suffix| format!("{base}{suffix}")))
        .collect()
}

/// The names in `src` that must be kernels of `library`: what it derives, what it hands straight
/// to `pipelines.get`, and every literal shaped like a kernel name, one that begins with the
/// first `_`-separated word of some kernel or ends with the last word of one. The second catches
/// a misspelt first word in a name that is written elsewhere too. The words come from the
/// library, so a new family needs no entry anywhere.
fn kernel_names(src: &str, library: &BTreeSet<String>) -> BTreeSet<String> {
    let first_words: BTreeSet<&str> = library.iter().filter_map(|k| k.split('_').next()).collect();
    let last_words: BTreeSet<&str> = library
        .iter()
        .filter_map(|k| k.rsplit_once('_').map(|(_, last)| last))
        .collect();
    let shaped = |lit: &str| {
        let first = lit.split('_').next().unwrap_or(lit);
        let last = lit.rsplit_once('_').map(|(_, last)| last);
        // A leading `_` marks a suffix, such as the ones `kset!` appends.
        !first.is_empty()
            && (first_words.contains(first) || last.is_some_and(|w| last_words.contains(w)))
    };
    let code = despace(&strip_comments(src));
    let fetched = code
        .split("pipelines.get(\"")
        .skip(1)
        .map(|rest| rest.split('"').next().unwrap_or_default().to_string());
    literals(src)
        .into_iter()
        .filter(|lit| shaped(lit))
        .chain(fetched)
        .chain(derived_names(src))
        .filter(|name| !NOT_KERNELS.contains(&name.as_str()))
        .collect()
}

#[test]
fn inline_test_modules_are_stripped_for_both_lf_and_crlf() {
    let prod = "pub fn ok() { let _ = \"linear_f16\"; }";
    let lf = format!(
        "{prod}\n\n#[cfg(test)]\nmod tests {{\n    const FAKE: &str = \"linear_quik_q4k\";\n}}\n"
    );
    let crlf = lf.replace('\n', "\r\n");

    let stripped_lf = strip_inline_test_mod(&lf);
    assert!(stripped_lf.contains("linear_f16"));
    assert!(!stripped_lf.contains("linear_quik_q4k"));

    let stripped_crlf = strip_inline_test_mod(&crlf);
    assert_eq!(stripped_crlf, stripped_lf);
    assert!(!stripped_crlf.contains("linear_quik_q4k"));

    let no_tests_crlf = format!("{prod}\r\n");
    assert_eq!(strip_inline_test_mod(&no_tests_crlf), format!("{prod}\n"));

    let line_zero_lf =
        "#[cfg(test)]\nmod tests {\n    const FAKE: &str = \"linear_quik_q4k\";\n}\n";
    let line_zero_crlf = line_zero_lf.replace('\n', "\r\n");
    assert_eq!(strip_inline_test_mod(line_zero_lf), "");
    assert_eq!(strip_inline_test_mod(&line_zero_crlf), "");
}

/// Whether the string literals in `src` pair up, from the same scan the scrape uses: a stray `"`
/// is what the scrape cannot see (it shifts the pairing of every literal after it), so a
/// host-only exemption must have none: an unbalanced file yields no kernel name for the wrong
/// reason.
fn string_literals_balanced(src: &str) -> bool {
    scan_source(src).balanced
}

/// Assert that `entry` in `HOST_ONLY_EXEC_FILES` still earns its exemption against the executor's
/// `files` and `library`: it must be an executor file, still yield no kernel name (or it belongs
/// in the scrape), and still pair its string literals (or the scrape went blind on it).
#[track_caller]
fn asserts_host_only_exemption(
    entry: &str,
    files: &[(String, String)],
    library: &BTreeSet<String>,
) {
    let (_, text) = files
        .iter()
        .find(|(file, _)| file == entry)
        .unwrap_or_else(|| {
            panic!(
                "host-only exemption `{entry}` is not an executor file: \
             drop it from HOST_ONLY_EXEC_FILES"
            )
        });
    let names = kernel_names(text, library);
    assert!(
        names.is_empty(),
        "host-only exemption `{entry}` now yields kernel names {names:?}: \
         drop it from HOST_ONLY_EXEC_FILES so the scrape checks it"
    );
    assert!(
        string_literals_balanced(text),
        "host-only exemption `{entry}` has an unclosed string literal: \
         the scrape cannot see its kernel names, so the exemption hides them"
    );
}

/// A file of the executor that yields no name means the scrape has stopped seeing it: a stray
/// quote shifts the pairing of every literal after it. Host-only files (`HOST_ONLY_EXEC_FILES`)
/// are exempt, and each exemption is itself checked.
#[test]
fn every_executor_file_yields_a_kernel_name() {
    let library = library_kernels();
    for (file, text) in exec_files() {
        if HOST_ONLY_EXEC_FILES.contains(&file.as_str()) {
            continue;
        }
        assert!(
            !kernel_names(text, &library).is_empty(),
            "no kernel name found in {file}"
        );
    }
}

#[test]
fn every_host_only_exemption_is_a_kernel_free_executor_file() {
    let library = library_kernels();
    let files = exec_files();
    for entry in HOST_ONLY_EXEC_FILES {
        asserts_host_only_exemption(entry, files, &library);
    }
}

// The three below test the exemption check itself, in the same spirit as the tripwire self-tests:
// an exemption whose check cannot go red would quietly stop guarding anything.

#[test]
#[should_panic(expected = "now yields kernel names")]
fn a_host_only_exemption_goes_red_when_the_file_gains_a_kernel() {
    let library = BTreeSet::from(["linear_f16".to_string()]);
    let files = vec![(
        "exec/sparse_sc.rs".to_string(),
        "pub fn f() { let _ = \"linear_f16\"; }".to_string(),
    )];
    asserts_host_only_exemption("exec/sparse_sc.rs", &files, &library);
}

#[test]
#[should_panic(expected = "is not an executor file")]
fn a_host_only_exemption_goes_red_when_the_file_is_gone() {
    let library = BTreeSet::new();
    let files = vec![(
        "exec/other.rs".to_string(),
        "pub fn f() { let _ = \"linear_f16\"; }".to_string(),
    )];
    asserts_host_only_exemption("exec/sparse_sc.rs", &files, &library);
}

#[test]
#[should_panic(expected = "has an unclosed string literal")]
fn a_host_only_exemption_goes_red_when_the_scrape_pairing_breaks() {
    let library = BTreeSet::new();
    let files = vec![(
        "exec/sparse_sc.rs".to_string(),
        "const X: &str = \"no closing quote;\n".to_string(),
    )];
    asserts_host_only_exemption("exec/sparse_sc.rs", &files, &library);
}

/// `exec_source` hands out `/`-separated names on every OS, so `HOST_ONLY_EXEC_FILES`
/// (`exec/sparse_sc.rs`) and the self-tests' names mean the same thing on Windows, where
/// `Path::display` would otherwise give `exec\sparse_sc.rs`.
#[test]
fn exec_source_file_names_use_forward_slashes() {
    for (file, _) in exec_files().iter().chain(all_src_files()) {
        assert!(
            !file.contains('\\'),
            "exec_source file name `{file}` is not `/`-separated on this OS"
        );
    }
    assert!(
        exec_files().iter().any(|(file, _)| file == "exec.rs"),
        "exec_files() does not name exec.rs as `exec.rs` (a path relative to src/): {:?}",
        exec_files()
            .iter()
            .map(|(file, _)| file.as_str())
            .collect::<Vec<_>>()
    );
}

#[test]
fn every_name_in_the_executor_is_a_kernel_of_the_library() {
    let library = library_kernels();
    // Scrape every production file recursively under `src/` plus `exec/exec_tests.rs`, which
    // dispatches kernels too. Each file is scraped on its own, so a stray quote in one cannot
    // shift the pairing in the files after it.
    let missing: BTreeSet<String> = all_src_files()
        .iter()
        .map(|(_, text)| text.as_str())
        .chain([include_str!("../src/exec/exec_tests.rs")])
        .flat_map(|text| kernel_names(text, &library))
        .filter(|name| !library.contains(name))
        .collect();
    assert!(
        missing.is_empty(),
        "the crate names kernels that do NOT exist in the MSL library (the runtime would \
         silently treat them as capability-absent and fall back): {missing:?}"
    );
}

/// The other direction, which also catches a name misspelt past recognition: the kernel it
/// should have named is then named nowhere.
#[test]
fn every_kernel_of_the_library_is_named_by_the_executor() {
    let library = library_kernels();
    let named: BTreeSet<String> = all_src_files()
        .iter()
        .flat_map(|(_, text)| literals(text).into_iter().chain(derived_names(text)))
        .collect();
    let unnamed: Vec<&str> = library
        .iter()
        .filter(|k| !named.contains(*k))
        .map(String::as_str)
        .collect();
    assert!(
        unnamed.is_empty(),
        "the MSL library has kernels that the crate never names: {unnamed:?}"
    );
}

#[cfg(target_os = "macos")]
#[test]
#[ignore = "requires a Metal GPU"]
fn the_compiled_library_holds_the_kernels_read_from_the_sources() {
    use objc2_foundation::NSString;
    use objc2_metal::{MTLCreateSystemDefaultDevice, MTLDevice, MTLLibrary};

    let dev = MTLCreateSystemDefaultDevice().expect("no Metal device");
    // EXACTLY the source and options the runtime compiles (`infr_metal::msl_source` and
    // `infr_metal::compile_options` — fast-math disabled and explicit MSL 3.1).
    let opts = infr_metal::compile_options();
    let src = NSString::from_str(&infr_metal::msl_source());
    let lib = dev
        .newLibraryWithSource_options_error(&src, Some(&opts))
        .expect("MSL library compile");
    let have: BTreeSet<String> = lib
        .functionNames()
        .into_iter()
        .map(|s| s.to_string())
        .collect();
    assert_eq!(have, library_kernels());
}
