# Packages: formats not built and installs not tried

2026-10-27.

crates.io, the AUR, Homebrew and Scoop publish from `ci.yml` on every stable
tag.

- **`.deb` and `.rpm`** are not built: `crates/infr-cli/Cargo.toml` has no
  metadata for them. hrdr does it with `cargo-deb` and `cargo-generate-rpm`.
  They install the completions and the man pages too.
- **Alpine:** no package. The static musl build is out, since `ash` loads
  `libvulkan` with `dlopen`; a dynamic musl build was not tried.
- **Never tried on a clean machine:** `brew install`, `yay -S infr-bin`,
  `scoop install infr`, `cargo install infr-cli` (which needs `glslc`).
- **Never run:** the Linux binary on an old distro (it targets glibc 2.28), and
  the aarch64 Linux binary at all (it is cross-built).
- **The READMEs of `kryptic-sh/homebrew-tap` and `kryptic-sh/scoop-bucket`** do
  not list infr (read 2026-12-24).
