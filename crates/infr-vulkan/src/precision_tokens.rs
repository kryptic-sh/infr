//! The precision-bearing tokens of each built kernel's source, stored as text and checked against
//! a recomputation, test-only.
//!
//! Each stem's source is preprocessed by `glslc -E` under the flags it is built with (see
//! [`crate::shader_scan`]), so a macro, an `#if` arm or an `#include` that changes a type is seen
//! as the compiler sees it. [`tokens`] reads that text into a multiset: how many times each
//! (kind, name) pair occurs, with no positions and no line numbers. Moving code, renaming a
//! variable, editing a comment or reflowing a line leaves it alone; adding, removing or retyping
//! a narrow declaration, cast, `precise`, `exact_div` call or top-level constant changes a count
//! and fails [`every_stems_precision_tokens_are_the_stored_ones`] with the per-stem difference.
//!
//! The stored form is `precision_tokens/<family>.snap`, one file per shader build family under
//! `build/shaders/` (`attn`, `gemm`, `misc`, `mmv`, `moe`, `norm`, `sample`): a group per distinct
//! token set, the stems that have it (one per line, sorted) followed by its tokens (indented, one
//! per line, `count kind name`). A change to one stem's tokens moves that stem into another group,
//! so a diff of its family file shows the stem leaving one group and the group it joins. Regenerate
//! the snapshots, after reading the failure, with `INFR_TEST_TOKENS_UPDATE=1`.
//!
//! Known gaps:
//! - A `#define` used directly, not through a `const`, is not seen, and nor is a constant declared
//!   inside a function.
//! - A constant with a negative literal is skipped, and so is every declarator after the first of
//!   `const uint A = 1, B = 2;`.
//! - The multiset cannot see two types swapping places (`float16_t a; float b;` against
//!   `float a; float16_t b;`), since only the counts of each type are kept.
//! - The order of `fma`, `mix` and `subgroupAdd` operations, which sets how rounding accumulates,
//!   is not tracked.

use crate::precision_table::{BUILT_ARGS, BUILT_FAMILIES};
use std::collections::BTreeMap;
use std::fmt::Write as _;

/// What a stem's source holds, as `(kind, name) -> occurrences`, rendered `kind name`.
pub type Tokens = BTreeMap<String, usize>;

/// The directory of per-family stored snapshot files, relative to the crate.
const STORED_DIR: &str = "src/precision_tokens";

/// The shader build families, one `<family>.snap` file each under [`STORED_DIR`].
const FAMILIES: &[&str] = &["attn", "gemm", "misc", "mmv", "moe", "norm", "sample"];

/// The variable that rewrites the stored file instead of asserting it, when it is `1`.
const UPDATE: &str = "INFR_TEST_TOKENS_UPDATE";

/// The 16- and 8-bit scalar types, and the stems of the vector types, narrower than f32.
const NARROW_TYPES: &[&str] = &[
    "float16_t",
    "bfloat16_t",
    "int8_t",
    "uint8_t",
    "int16_t",
    "uint16_t",
    "floate4m3_t",
    "floate5m2_t",
];
const NARROW_VECTORS: &[&str] = &["f16vec", "bf16vec", "i8vec", "u8vec", "i16vec", "u16vec"];

/// Built-ins and helpers that round, or make a division exact.
const ROUNDING_CALLS: &[&str] = &["packHalf2x16", "unpackHalf2x16", "exact_div"];

#[derive(Clone, Copy, PartialEq)]
enum Tok<'a> {
    Ident(&'a str),
    Num(&'a str),
    Punct(char),
}

/// `code` as identifiers, numbers and single punctuation characters, whitespace dropped.
fn lex(code: &str) -> Vec<Tok<'_>> {
    let mut out = Vec::new();
    let mut chars = code.char_indices().peekable();
    while let Some((at, c)) = chars.next() {
        if c.is_whitespace() {
            continue;
        }
        if c.is_ascii_alphanumeric() || c == '_' {
            let mut end = at + c.len_utf8();
            while let Some(&(i, n)) = chars.peek() {
                if n.is_ascii_alphanumeric() || n == '_' {
                    end = i + n.len_utf8();
                    chars.next();
                } else {
                    break;
                }
            }
            let word = &code[at..end];
            out.push(if c.is_ascii_digit() {
                Tok::Num(word)
            } else {
                Tok::Ident(word)
            });
        } else {
            out.push(Tok::Punct(c));
        }
    }
    out
}

fn is_narrow(name: &str) -> bool {
    NARROW_TYPES.contains(&name)
        || NARROW_VECTORS.iter().any(|v| {
            name.strip_prefix(v)
                .is_some_and(|n| !n.is_empty() && n.chars().all(|c| c.is_ascii_digit()))
        })
}

/// The tokens of preprocessed text. The directive lines (`#extension`, `#line`) are not code.
///
/// Kinds: `type` (a narrow type named), `ctor` (one called, a cast or constructor), `coopmat`
/// (the element type of a cooperative matrix, any width), `call` (a rounding built-in or
/// `exact_div`), `qual` (`precise`) and `const` (a top-level integer constant and its value).
pub fn tokens(text: &str) -> Tokens {
    let code = text
        .lines()
        .filter(|l| !l.trim_start().starts_with('#'))
        .collect::<Vec<_>>()
        .join("\n");
    let toks = lex(&code);
    let mut out = Tokens::new();
    let mut add = |kind: &str, name: &str| *out.entry(format!("{kind} {name}")).or_default() += 1;
    let mut depth = 0usize;
    let mut i = 0;
    while i < toks.len() {
        match toks[i] {
            Tok::Punct('{') => depth += 1,
            Tok::Punct('}') => depth = depth.saturating_sub(1),
            _ => {}
        }
        if let Tok::Ident(name) = toks[i] {
            let called = toks.get(i + 1) == Some(&Tok::Punct('('));
            if name == "coopmat" && toks.get(i + 1) == Some(&Tok::Punct('<')) {
                if let Some(Tok::Ident(element)) = toks.get(i + 2) {
                    add("coopmat", element);
                    i += 3;
                    continue;
                }
            } else if is_narrow(name) {
                add(if called { "ctor" } else { "type" }, name);
            } else if ROUNDING_CALLS.contains(&name) {
                add("call", name);
            } else if name == "precise" {
                add("qual", name);
            } else if name == "const"
                && matches!(toks.get(i + 1), Some(Tok::Ident("uint" | "int")))
                && toks.get(i + 3) == Some(&Tok::Punct('='))
                && let (Some(Tok::Ident(var)), Some(Tok::Num(value))) =
                    (toks.get(i + 2), toks.get(i + 4))
                && depth == 0
            {
                add("const", &format!("{var}={value}"));
            }
        }
        i += 1;
    }
    out
}

/// Every stem's tokens, in `built`'s order, from `glslc -E` over the available threads.
fn all_tokens<'a>(built: &[(&'a str, &[&str])]) -> Vec<(&'a str, Tokens)> {
    crate::shader_scan::map_all(built, |args| tokens(&crate::shader_scan::preprocess(args)))
}

/// The stored file's text for `stems`: one group per distinct token set, in the order of each
/// group's first stem.
fn render(stems: &[(&str, Tokens)]) -> String {
    let mut sorted: Vec<&(&str, Tokens)> = stems.iter().collect();
    sorted.sort_by_key(|(stem, _)| *stem);
    let mut groups: Vec<(&Tokens, Vec<&str>)> = Vec::new();
    for (stem, set) in sorted {
        match groups.iter_mut().find(|(g, _)| *g == set) {
            Some((_, members)) => members.push(stem),
            None => groups.push((set, vec![stem])),
        }
    }
    let mut out = String::new();
    for (set, members) in groups {
        for stem in members {
            out += stem;
            out += "\n";
        }
        for (token, count) in set {
            let _ = writeln!(out, "  {count} {token}");
        }
        out += "\n";
    }
    out
}

/// The stems of a stored file, with their tokens. A line at column 0 is a stem, an indented one a
/// token of the group, and a blank line ends the group.
fn parse(text: &str) -> BTreeMap<String, Tokens> {
    let mut out = BTreeMap::new();
    for group in text.replace("\r\n", "\n").split("\n\n") {
        let mut members = Vec::new();
        let mut set = Tokens::new();
        for line in group.lines().filter(|l| !l.is_empty()) {
            match line.strip_prefix("  ") {
                Some(token) => {
                    let (count, name) = token
                        .split_once(' ')
                        .unwrap_or_else(|| panic!("a token line without a count: {line:?}"));
                    let count = count
                        .parse()
                        .unwrap_or_else(|_| panic!("a token count that is no number: {line:?}"));
                    set.insert(name.to_string(), count);
                }
                None => members.push(line.to_string()),
            }
        }
        for stem in members {
            assert!(
                out.insert(stem.clone(), set.clone()).is_none(),
                "{stem} is stored twice"
            );
        }
    }
    out
}

/// How `now` differs from `stored` for one stem: a line per token that went, came or changed its
/// count.
fn diff(stored: &Tokens, now: &Tokens) -> Vec<String> {
    let mut out = Vec::new();
    for (token, was) in stored {
        match now.get(token) {
            None => out.push(format!("  - {token} (x{was})")),
            Some(is) if is != was => out.push(format!("  ~ {token}: x{was} -> x{is}")),
            Some(_) => {}
        }
    }
    for (token, is) in now {
        if !stored.contains_key(token) {
            out.push(format!("  + {token} (x{is})"));
        }
    }
    out
}

/// Every stem's difference from the stored file: a stem with changed tokens, a built stem the
/// file lacks and a stored stem no longer built, each as one message.
fn disagreements(stored: &BTreeMap<String, Tokens>, now: &[(&str, Tokens)]) -> Vec<String> {
    let mut out = Vec::new();
    for (stem, set) in now {
        match stored.get(*stem) {
            None => out.push(format!("{stem}: built but not stored")),
            Some(was) => {
                let d = diff(was, set);
                if !d.is_empty() {
                    out.push(format!("{stem}:\n{}", d.join("\n")));
                }
            }
        }
    }
    for stem in stored.keys() {
        if !now.iter().any(|(s, _)| s == stem) {
            out.push(format!("{stem}: stored but no longer built"));
        }
    }
    out
}

fn stored_dir() -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(STORED_DIR)
}

fn family_path(family: &str) -> std::path::PathBuf {
    stored_dir().join(format!("{family}.snap"))
}

/// Map every built stem to its shader build family, asserting completeness and uniqueness.
fn family_map() -> BTreeMap<&'static str, &'static str> {
    assert_eq!(
        BUILT_FAMILIES.len(),
        BUILT_ARGS.len(),
        "BUILT_FAMILIES and BUILT_ARGS have different lengths"
    );
    let mut map = BTreeMap::new();
    for &(stem, family) in BUILT_FAMILIES {
        assert!(
            FAMILIES.contains(&family),
            "{stem} has unknown shader family {family:?}"
        );
        assert!(
            map.insert(stem, family).is_none(),
            "{stem} appears twice in BUILT_FAMILIES"
        );
    }
    for &(stem, _) in BUILT_ARGS {
        assert!(
            map.contains_key(stem),
            "{stem} is in BUILT_ARGS but missing from BUILT_FAMILIES"
        );
    }
    map
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Each stem's precision-bearing tokens are the ones stored in
    /// `precision_tokens/<family>.snap`. A change fails with the tokens each stem gained, lost or
    /// changed the count of; after reading it, `INFR_TEST_TOKENS_UPDATE=1` rewrites the snapshot
    /// files and their diff is the review.
    #[test]
    fn every_stems_precision_tokens_are_the_stored_ones() {
        let started = std::time::Instant::now();
        let now = all_tokens(BUILT_ARGS);
        eprintln!(
            "read the tokens of {} stems with glslc -E in {:.2?}",
            now.len(),
            started.elapsed()
        );
        let with_tokens = now.iter().filter(|(_, t)| !t.is_empty()).count();
        assert!(
            with_tokens >= 100,
            "only {with_tokens} stems have a token: the extractor reads nothing"
        );
        let family_of = family_map();
        if infr_testkit::switch(UPDATE, std::env::var_os(UPDATE)) == Some(true) {
            std::fs::create_dir_all(stored_dir()).expect("create the stored tokens directory");
            for &family in FAMILIES {
                let stems: Vec<(&str, Tokens)> = now
                    .iter()
                    .filter(|(stem, _)| family_of[*stem] == family)
                    .map(|(stem, tokens)| (*stem, tokens.clone()))
                    .collect();
                std::fs::write(family_path(family), render(&stems))
                    .expect("write the stored tokens");
            }
            return;
        }
        let mut stored = BTreeMap::new();
        let mut stored_family: BTreeMap<String, &str> = BTreeMap::new();
        for &family in FAMILIES {
            let path = family_path(family);
            let text = std::fs::read_to_string(&path)
                .unwrap_or_else(|e| panic!("{}: {e} (regenerate with {UPDATE}=1)", path.display()));
            for (stem, set) in parse(&text) {
                if let Some(prev) = stored_family.insert(stem.clone(), family) {
                    panic!("{stem} is stored in both {prev}.snap and {family}.snap");
                }
                stored.insert(stem, set);
            }
        }
        let mut problems = disagreements(&stored, &now);
        for (stem, _) in &now {
            if let Some(&was_fam) = stored_family.get(*stem)
                && was_fam != family_of[*stem]
            {
                problems.push(format!(
                    "{stem}: stored in {was_fam}.snap but built in {}",
                    family_of[*stem]
                ));
            }
        }
        assert!(
            problems.is_empty(),
            "precision tokens changed (review, then regenerate with {UPDATE}=1):\n{}",
            problems.join("\n")
        );
    }

    #[test]
    fn every_built_stem_has_one_family() {
        let map = family_map();
        assert_eq!(map.len(), BUILT_ARGS.len());
    }

    #[test]
    fn the_stored_text_round_trips() {
        let set = |pairs: &[(&str, usize)]| -> Tokens {
            pairs.iter().map(|(k, n)| (k.to_string(), *n)).collect()
        };
        let stems = vec![
            ("b", set(&[("type float16_t", 2)])),
            ("a", set(&[("type float16_t", 2)])),
            ("c", Tokens::new()),
        ];
        let text = render(&stems);
        assert_eq!(text, "a\nb\n  2 type float16_t\n\nc\n\n");
        let back = parse(&text);
        assert_eq!(back.len(), 3);
        assert_eq!(back["b"], stems[0].1);
        assert!(back["c"].is_empty());
    }

    #[test]
    fn the_tokens_are_counted_by_kind() {
        let text = "#extension GL_EXT_shader_16bit_storage : require\n\
            const uint BN = 64u;\nconst uint HD = 128u;\nvoid f() { const uint K = 3u; }\nprecise float s;\n\
            float16_t a = float16_t(x); f16vec4 v; f16vec4 w = f16vec4(0);\n\
            coopmat < float16_t, S, 16, 16, U > m; coopmat<float, S, 16, 16, A> c;\n\
            float q = exact_div(a, b); uint p = packHalf2x16(v2); float16vec x;";
        let got = tokens(text);
        let want: Tokens = [
            ("const BN=64u", 1),
            ("const HD=128u", 1),
            ("qual precise", 1),
            ("type float16_t", 1),
            ("ctor float16_t", 1),
            ("type f16vec4", 2),
            ("ctor f16vec4", 1),
            ("coopmat float16_t", 1),
            ("coopmat float", 1),
            ("call exact_div", 1),
            ("call packHalf2x16", 1),
        ]
        .into_iter()
        .map(|(k, n)| (k.to_string(), n))
        .collect();
        assert_eq!(got, want);
    }

    /// The real shader the fault is planted in, and the accumulator's declaration it edits.
    const PLANTED_STEM: &str = "native_gemv_f16_anyk";
    const PLANTED_FROM: &str = "float acc";
    const PLANTED_TO: &str = "float16_t acc";

    /// An accumulator retyped from `float` to `float16_t` in a copy of a real shader's
    /// preprocessed text (not on disk) shows in the diff against the unedited text's tokens,
    /// naming the type.
    #[test]
    fn a_retyped_accumulator_is_a_token_diff() {
        const STEM: &str = PLANTED_STEM;
        let args = BUILT_ARGS
            .iter()
            .find(|(s, _)| *s == STEM)
            .unwrap_or_else(|| panic!("no built stem {STEM}"))
            .1;
        let text = crate::shader_scan::preprocess(args);
        let was = tokens(&text);
        let planted = text.replacen(PLANTED_FROM, PLANTED_TO, 1);
        assert_ne!(planted, text, "{PLANTED_FROM:?} is not in {STEM}");
        let problems = diff(&was, &tokens(&planted));
        assert!(
            problems.iter().any(|p| p.contains("float16_t")),
            "the retyped accumulator went unseen: {problems:?}"
        );
    }
}
