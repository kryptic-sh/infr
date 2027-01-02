// Embeds the git revision the binary was built from as `INFR_BUILD_SHA`, so `infr compare
// --standard` can record which infr produced a figure. `git rev-parse --short=8 HEAD`, with
// `-dirty` appended when `git status --porcelain` lists changes; `unknown` when git is not
// installed or the source is not a checkout of this repository (a crates.io build). It never
// fails the build.
//
// Cargo reruns a build script only when a path it named changed. The `HEAD` file, the ref it
// points to and `packed-refs` cover commits and checkouts; `crates/` and the workspace manifests
// cover edits that flip `-dirty`, and are what rebuilds `infr-cli` anyway.

use std::path::{Path, PathBuf};
use std::process::Command;

fn git(dir: &Path, args: &[&str]) -> Option<String> {
    let out = Command::new("git")
        .args(args)
        .current_dir(dir)
        .output()
        .ok()?;
    out.status
        .success()
        .then(|| String::from_utf8_lossy(&out.stdout).trim().to_string())
}

/// The checkout's top level, when `dir` is inside a checkout of THIS repository: a tarball
/// unpacked under some other repository must not report that repository's revision.
fn toplevel(dir: &Path) -> Option<PathBuf> {
    let top = PathBuf::from(git(dir, &["rev-parse", "--show-toplevel"])?);
    top.join("crates/infr-cli/build.rs")
        .is_file()
        .then_some(top)
}

fn rerun_if_exists(path: &Path) {
    if path.exists() {
        println!("cargo:rerun-if-changed={}", path.display());
    }
}

fn main() {
    println!("cargo::rustc-check-cfg=cfg(vulkan_backend)");
    println!("cargo::rustc-check-cfg=cfg(metal_backend)");
    let target_os = std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    if std::env::var_os("CARGO_FEATURE_VULKAN").is_some() && target_os != "macos" {
        println!("cargo::rustc-cfg=vulkan_backend");
    }
    if std::env::var_os("CARGO_FEATURE_METAL").is_some() && target_os == "macos" {
        println!("cargo::rustc-cfg=metal_backend");
    }

    println!("cargo:rerun-if-changed=build.rs");
    let manifest_dir = PathBuf::from(std::env::var_os("CARGO_MANIFEST_DIR").unwrap_or_default());
    let mut sha = "unknown".to_string();
    if let Some(top) = toplevel(&manifest_dir)
        && let Some(head) = git(&top, &["rev-parse", "--short=8", "HEAD"])
    {
        let dirty = git(&top, &["--no-optional-locks", "status", "--porcelain"])
            .is_some_and(|s| !s.is_empty());
        sha = if dirty { format!("{head}-dirty") } else { head };
        // A linked worktree keeps HEAD in its own git dir and the refs in the common one.
        if let Some(dir) = git(&top, &["rev-parse", "--absolute-git-dir"]) {
            rerun_if_exists(&Path::new(&dir).join("HEAD"));
        }
        if let Some(common) = git(&top, &["rev-parse", "--git-common-dir"]) {
            let common = top.join(common);
            rerun_if_exists(&common.join("packed-refs"));
            if let Some(branch) = git(&top, &["symbolic-ref", "-q", "HEAD"]) {
                rerun_if_exists(&common.join(branch));
            }
        }
        for p in ["crates", "Cargo.toml", "Cargo.lock"] {
            rerun_if_exists(&top.join(p));
        }
    }
    println!("cargo:rustc-env=INFR_BUILD_SHA={sha}");
}
