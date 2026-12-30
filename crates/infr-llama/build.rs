// This build script writes the code fingerprint of the tolerance gate's reference cache
// (`src/tolerance/oracle.rs`, `docs/testing/gpu-tolerance.md`): a SHA-256 over everything the CPU
// reference's output can depend on that is fixed at build time. A manually bumped constant fails
// silently when someone forgets it, and a git commit needs git at build time, so the content
// itself is hashed. `infr-vulkan` and `infr-metal` are left out on purpose: hashing them would
// turn every shader edit into a cold cache. What the CPU reference decides from them lives in
// `infr-core` instead (the dtype tables `infr_core::tensor::NATIVE_DENSE_DTYPES` and
// `EMBED_GATHER_DTYPES`), and `infr-cpu`'s `embed_gather_host_parity` test holds the two embed
// paths bit-identical. The reads that remain are in
// `docs/backlog/cpu-backend-per-model-leftovers.md`.
//
// The fingerprint covers what computes the reference. The sources that only judge a finished run
// (the known-defects table, the order floor) are listed with their reasons in
// `fingerprint::EXCLUDED` and leave the hash, so editing one does not open a cold generation; a
// source in doubt stays in, because a stale cached reference is the danger the cache is built
// against. Everything else under `src/` of `REFERENCE_CRATES` is hashed, so a new file is covered
// by default.

use sha2::{Digest, Sha256};
use std::path::PathBuf;

#[path = "src/tolerance/oracle/fingerprint.rs"]
mod fingerprint;

/// The workspace crates whose code the CPU reference runs, by directory name.
const REFERENCE_CRATES: &[&str] = &[
    "infr-core",
    "infr-cpu",
    "infr-gguf",
    "infr-llama",
    "infr-chat",
    "infr-plat",
    "infr-prof",
    "infr-prof-rt",
];

/// The environment the compiler's output depends on, beyond the sources and every `CARGO_CFG_*`
/// variable (hashed all, by name): the target, the profile and its settings, and the flags. The
/// `CARGO_CFG_*` set is what tells two builds of one profile apart where the code itself
/// branches: debug assertions, overflow checks, the panic strategy, the target features.
const BUILD_ENV: &[&str] = &[
    "TARGET",
    "HOST",
    "PROFILE",
    "OPT_LEVEL",
    "DEBUG",
    "CARGO_ENCODED_RUSTFLAGS",
];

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

    println!("cargo:rerun-if-env-changed=RUSTFLAGS");
    println!("cargo:rerun-if-env-changed=CARGO_ENCODED_RUSTFLAGS");
    // An empty value is "no fingerprint": a build without its sibling sources (a published crate)
    // has nothing to hash, and the cache refuses to run on it.
    let fingerprint = fingerprint().unwrap_or_default();
    println!("cargo:rustc-env=INFR_REFCACHE_CODE_FINGERPRINT={fingerprint}");
    // For the test that holds this list to the crates infr-llama actually depends on.
    println!(
        "cargo:rustc-env=INFR_REFCACHE_CODE_CRATES={}",
        REFERENCE_CRATES.join(",")
    );
}

/// The fingerprint as lowercase hex, or `None` when a reference crate's sources, the workspace
/// manifest or the lockfile is not there to hash.
fn fingerprint() -> Option<String> {
    let manifest = PathBuf::from(std::env::var_os("CARGO_MANIFEST_DIR")?);
    let crates = manifest.parent()?;
    let root = crates.parent()?;
    let mut h = Sha256::new();
    fingerprint::hash_workspace_sources(&mut h, root, crates, REFERENCE_CRATES, |path| {
        println!("cargo:rerun-if-changed={}", path.display());
    })?;
    let rustc = std::env::var_os("RUSTC").unwrap_or_else(|| "rustc".into());
    let version = std::process::Command::new(rustc).arg("-vV").output().ok()?;
    if !version.status.success() {
        return None;
    }
    fingerprint::write_field(&mut h, "rustc -vV", &version.stdout);
    for var in BUILD_ENV {
        fingerprint::write_field(
            &mut h,
            var,
            std::env::var(var).unwrap_or_default().as_bytes(),
        );
    }
    let mut cfgs: Vec<(String, String)> = std::env::vars()
        .filter(|(k, _)| k.starts_with("CARGO_CFG_"))
        .collect();
    cfgs.sort();
    for (k, v) in &cfgs {
        fingerprint::write_field(&mut h, k, v.as_bytes());
    }
    let mut features: Vec<String> = std::env::vars()
        .filter_map(|(k, _)| k.strip_prefix("CARGO_FEATURE_").map(str::to_string))
        .collect();
    features.sort();
    fingerprint::write_field(&mut h, "features", features.join(",").as_bytes());
    Some(
        h.finalize()
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect::<String>(),
    )
}
