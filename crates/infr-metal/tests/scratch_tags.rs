//! Scratch pool tags: `MetalBackend::scratch_buf` keys one pooled buffer per tag, so a tag a
//! caller names for itself must not reach the pool from anywhere else. Reads source text only.

mod exec_source;
use exec_source::all_src_files;
use std::collections::BTreeMap;

/// The calls whose last argument is a scratch tag.
const TAG_CALLS: [&str; 2] = ["scratch_buf(", "row_scale_f16("];

/// The file holding the one call that hands on a `tag` its own caller passed: `row_scale_f16`'s
/// `scratch_buf`. Any other such wrapper hides its callers' tags until it is in [`TAG_CALLS`].
const FORWARD_FILE: &str = "exec/linear.rs";

/// `const NAME: u8 = N;` declarations whose name contains `SCRATCH`, as `(name, tag)`.
fn named_tags(src: &str) -> impl Iterator<Item = (&str, u8)> {
    src.lines().filter_map(|line| {
        let (_, decl) = line.split_once("const ")?;
        let (name, value) = decl.split_once(": u8 = ")?;
        let tag = value.strip_suffix(';')?.parse().ok()?;
        name.contains("SCRATCH").then_some((name, tag))
    })
}

/// The last argument of each call to `call` in `src`.
fn tag_arguments<'a>(src: &'a str, call: &str) -> Vec<&'a str> {
    let mut args = Vec::new();
    for (at, _) in src.match_indices(call) {
        if src[..at].ends_with("fn ") {
            continue;
        }
        let rest = &src[at + call.len()..];
        let (mut depth, mut start) = (0usize, 0);
        let mut last = "";
        for (i, c) in rest.char_indices() {
            match c {
                '(' | '[' | '{' => depth += 1,
                ')' | ']' | '}' if depth > 0 => depth -= 1,
                ',' | ')' if depth == 0 => {
                    let arg = rest[start..i].trim();
                    // A trailing comma leaves nothing before the closing parenthesis.
                    if !arg.is_empty() {
                        last = arg;
                    }
                    start = i + 1;
                    if c == ')' {
                        break;
                    }
                }
                _ => {}
            }
        }
        args.push(last);
    }
    args
}

#[test]
fn a_named_scratch_tag_is_used_through_its_name_alone() {
    let mut names = Vec::new();
    let mut by_tag = BTreeMap::new();
    for (path, src) in all_src_files() {
        for (name, tag) in named_tags(src) {
            if let Some(other) = by_tag.insert(tag, name) {
                panic!("{path}: `{name}` and `{other}` are both scratch tag {tag}");
            }
            names.push(name);
        }
    }
    let mut forwards = 0;
    // A renamed call would otherwise leave its tags unread, so each must be found.
    for call in TAG_CALLS {
        let mut calls = 0;
        for (path, src) in all_src_files() {
            for arg in tag_arguments(src, call) {
                calls += 1;
                if let Ok(tag) = arg.parse::<u8>() {
                    if let Some(name) = by_tag.get(&tag) {
                        panic!("{path}: a call passes the literal {tag}, which is `{name}`'s tag");
                    }
                } else if arg == "tag" && path == FORWARD_FILE {
                    forwards += 1;
                } else {
                    assert!(
                        names.contains(&arg),
                        "{path}: scratch tag `{arg}` is neither a literal nor a `*SCRATCH*` \
                         constant; a wrapper that hands a tag on belongs in `TAG_CALLS`"
                    );
                }
            }
        }
        assert!(calls > 0, "no call to `{call}` found: fix `TAG_CALLS`");
    }
    assert_eq!(
        forwards, 1,
        "{FORWARD_FILE} hands on a caller's `tag` {forwards} times, not once"
    );
    assert!(!by_tag.is_empty(), "no `*SCRATCH*` tag constant found");
}
