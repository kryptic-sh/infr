//! The tests of `scan_support/test_only.rs`, the one place the source scanners learn which files
//! are compiled only under `cfg(test)`. Each case builds a small tree on disk and reads back what
//! the helper classifies, so a change to the resolution or the declaration reader goes red here.

#[path = "scan_support/test_only.rs"]
mod test_only;

use std::collections::BTreeSet;
use std::path::PathBuf;

/// A tree of `(relative path, text)` files under a temporary `src/`, and the test-only files
/// among them, as sorted relative paths.
fn test_only_in(tree: &[(&str, &str)]) -> BTreeSet<String> {
    let dir = tempfile::tempdir().expect("tempdir");
    let src = dir.path().join("src");
    let mut files: Vec<PathBuf> = Vec::new();
    for (rel, text) in tree {
        let path = src.join(rel);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, text).unwrap();
        files.push(path);
    }
    test_only::test_only_files(&files)
        .into_iter()
        .map(|p| {
            p.strip_prefix(&src)
                .unwrap()
                .to_string_lossy()
                .replace('\\', "/")
        })
        .collect()
}

fn set(names: &[&str]) -> BTreeSet<String> {
    names.iter().map(|n| n.to_string()).collect()
}

/// A `#[path]` before or after the `cfg`, a `pub mod`, and spacing around the tokens all name the
/// same file; a multi-byte character before the declaration must not shift the path string.
#[test]
fn a_path_attribute_on_a_test_module_names_its_test_only_file() {
    for decl in [
        "#[cfg(test)]\n#[path = \"x/y_tests.rs\"]\nmod tests;",
        "#[path = \"x/y_tests.rs\"]\n#[cfg(test)]\nmod tests;",
        "#[cfg(test)] #[path=\"x/y_tests.rs\"] pub mod tests;",
        "// \u{2014} \u{e9}\u{e9}\n#[cfg(test)]\n#[path = \"x/y_tests.rs\"]\nmod tests;",
        "#[cfg ( test )]\n#[ path = \"x/y_tests.rs\" ]\npub(crate) mod tests;",
    ] {
        assert_eq!(
            test_only_in(&[("lib.rs", decl), ("x/y_tests.rs", "")]),
            set(&["x/y_tests.rs"]),
            "{decl}"
        );
    }
}

#[test]
fn a_module_that_is_not_cfg_test_is_not_test_only() {
    for decl in [
        "#[path = \"x/y.rs\"]\nmod m;",
        "mod m;",
        "#[cfg(any(test, unix))]\nmod m;",
        "#[cfg(not(test))]\nmod m;",
        "#[cfg(unix)]\nmod m;",
        "// #[cfg(test)]\nmod m;",
        "const S: &str = \"#[cfg(test)]\";\nmod m;",
        "#[cfg(all(not(test), unix))]\nmod m;",
        "#[cfg(all(any(test, unix)))]\nmod m;",
    ] {
        assert_eq!(
            test_only_in(&[("lib.rs", decl), ("x/y.rs", ""), ("m.rs", "")]),
            set(&[]),
            "{decl}"
        );
    }
}

#[test]
fn cfg_all_with_test_counts_and_the_attribute_does_not_leak_to_the_next_module() {
    assert_eq!(
        test_only_in(&[
            (
                "lib.rs",
                "#[cfg(all(unix, test))]\nmod a;\n#[cfg(all(test, any(unix, windows)))]\nmod b;\nmod c;"
            ),
            ("a.rs", ""),
            ("b.rs", ""),
            ("c.rs", ""),
        ]),
        set(&["a.rs", "b.rs"])
    );
}

/// By name: `<dir>/<stem>/x.rs` or `x/mod.rs` from a non-mod-rs file, `<dir>/x.rs` or `x/mod.rs`
/// from `lib.rs`, `main.rs` and `mod.rs`.
#[test]
fn a_module_resolves_by_name_the_way_the_reference_says() {
    assert_eq!(
        test_only_in(&[
            ("lib.rs", "#[cfg(test)] mod a;\n#[cfg(test)] mod b;"),
            ("a.rs", ""),
            ("b/mod.rs", ""),
            ("main.rs", "#[cfg(test)] mod c;"),
            ("c.rs", ""),
            ("m/mod.rs", "#[cfg(test)] mod d;"),
            ("m/d.rs", ""),
            ("n.rs", "#[cfg(test)] mod e;\n#[cfg(test)] mod f;"),
            ("n/e.rs", ""),
            ("n/f/mod.rs", ""),
            // Not where `n.rs` looks.
            ("e.rs", ""),
        ]),
        set(&["a.rs", "b/mod.rs", "c.rs", "m/d.rs", "n/e.rs", "n/f/mod.rs"])
    );
}

/// A path is relative to the declaring file's directory for a mod-rs and a non-mod-rs file alike,
/// and `..` is folded so it matches the file the scanner collected.
#[test]
fn a_path_is_relative_to_the_declaring_files_directory_with_dots_folded() {
    assert_eq!(
        test_only_in(&[
            (
                "a/rec.rs",
                "#[cfg(test)]\n#[path = \"../b/./y_tests.rs\"]\nmod tests;"
            ),
            ("b/y_tests.rs", ""),
            (
                "d/mod.rs",
                "#[cfg(test)]\n#[path = \"z_tests.rs\"]\nmod tests;"
            ),
            ("d/z_tests.rs", ""),
            // Not relative to the stem directory.
            ("a/rec/y_tests.rs", ""),
        ]),
        set(&["b/y_tests.rs", "d/z_tests.rs"])
    );
}

/// Everything a test-only file declares is test-only, through `mod.rs` and path-loaded files, and
/// a file a `#[path]` loads declares its modules beside it, as rustc resolves them.
#[test]
fn what_a_test_only_file_declares_is_test_only_too() {
    assert_eq!(
        test_only_in(&[
            (
                "lib.rs",
                "#[cfg(test)]\nmod suite;\n#[cfg(test)]\n#[path = \"alt_tests.rs\"]\nmod alt;"
            ),
            ("suite/mod.rs", "mod sub;"),
            ("suite/sub.rs", "mod deep;"),
            ("suite/sub/deep.rs", ""),
            ("alt_tests.rs", "mod inner;"),
            ("inner.rs", ""),
            // `alt_tests.rs` is path-loaded, so its modules are not under `alt_tests/`.
            ("alt_tests/inner.rs", ""),
            ("prod.rs", ""),
        ]),
        set(&[
            "suite/mod.rs",
            "suite/sub.rs",
            "suite/sub/deep.rs",
            "alt_tests.rs",
            "inner.rs"
        ])
    );
}

/// A declaration inside an inline module resolves under that module's directory, and one under a
/// `cfg(test)` inline module is test-only without its own attribute.
#[test]
fn a_declaration_in_an_inline_module_resolves_under_the_module() {
    assert_eq!(
        test_only_in(&[
            (
                "lib.rs",
                "mod outer {\n    #[cfg(test)]\n    mod t;\n    mod prod;\n}\n#[cfg(test)]\nmod gated {\n    mod g;\n}"
            ),
            ("outer/t.rs", ""),
            ("outer/prod.rs", ""),
            ("gated/g.rs", ""),
            // Where a top-level declaration would look.
            ("t.rs", ""),
        ]),
        set(&["outer/t.rs", "gated/g.rs"])
    );
    // A `#[path]` inside an inline module is relative to the module's directory: under the
    // file's stem for a non-mod-rs file, beside it for a mod-rs file.
    let inline_path = "mod m {\n    #[cfg(test)]\n    #[path = \"p.rs\"]\n    mod inner;\n}";
    assert_eq!(
        test_only_in(&[
            ("foo.rs", inline_path),
            ("foo/m/p.rs", ""),
            // Decoys: the file's own directory, and the stem directory without the module.
            ("p.rs", ""),
            ("foo/p.rs", ""),
        ]),
        set(&["foo/m/p.rs"])
    );
    assert_eq!(
        test_only_in(&[("lib.rs", inline_path), ("m/p.rs", ""), ("p.rs", "")]),
        set(&["m/p.rs"])
    );
}

#[test]
fn a_cfg_test_item_around_a_declaration_does_not_outlive_the_item() {
    assert_eq!(
        test_only_in(&[
            (
                "lib.rs",
                "#[cfg(test)]\nfn helper(a: u8, b: u8) {}\nmod after;\n#[cfg(test)]\nstruct S { x: u8, }\nmod later;"
            ),
            ("after.rs", ""),
            ("later.rs", ""),
        ]),
        set(&[])
    );
    // An item that ends at its `;`, one whose value holds brackets and a `;`, and a block
    // that ends a `cfg(test)` fn.
    for (decl, file) in [
        ("#[cfg(test)] use a::b;\nmod after;", "after.rs"),
        (
            "#[cfg(test)] const X: [u8; 2] = [1, 2];\nmod later;",
            "later.rs",
        ),
        ("#[cfg(test)] fn f() { let _ = 1; }\nmod then;", "then.rs"),
        // The `}` is the only thing that ends a last field with no trailing comma.
        (
            "struct S {\n    a: u8,\n    #[cfg(test)]\n    b: u8\n}\nmod after;",
            "after.rs",
        ),
        (
            "struct S { a: u8, #[cfg(test)] b: u8 }\nmod after;",
            "after.rs",
        ),
    ] {
        assert_eq!(
            test_only_in(&[("lib.rs", decl), (file, "")]),
            set(&[]),
            "{decl}"
        );
    }
}

#[test]
fn an_inner_cfg_test_makes_the_whole_file_test_only() {
    assert_eq!(
        test_only_in(&[
            ("lib.rs", "mod a;\nmod b;"),
            ("a.rs", "#![cfg(test)]\nmod sub;"),
            ("a/sub.rs", ""),
            // Inside an inline module it gates that module, not the file.
            ("b.rs", "mod m {\n    #![cfg(test)]\n}\n"),
        ]),
        set(&["a.rs", "a/sub.rs"])
    );
}
