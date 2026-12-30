# Cargo feature gates and CPU-only builds

`infr` compiles with its platform GPU backend enabled by default (Vulkan on
Linux and Windows, Metal on macOS) alongside the CPU backend. Both GPU backends
are optional default-on Cargo features, so you can build a pure CPU-only `infr`
binary on any supported OS with `--no-default-features` — no Vulkan SDK, no
`glslc`, and no Metal framework required.

## Pure CPU-only build

On Linux, macOS, and Windows:

```bash
cargo build --release -p infr-cli --no-default-features
```

With `--no-default-features`:

- `infr-vulkan`, `infr-metal`, `ash`, and `objc2-metal` are excluded from the
  dependency graph across all targets.
- `glslc` / shaderc is not invoked at build time on Linux or Windows.
- `infr` defaults to the CPU backend (`Backend::Cpu`) whenever `--dev` /
  `INFR_DEV` / `[device] dev` is unset.

You can also combine `--no-default-features` with `--features profile` to build
an instrumented CPU-only binary without pulling in `infr-vulkan`:

```bash
cargo build --release -p infr-cli --no-default-features --features profile
```

## Workspace Cargo features

| Crate         | Feature        | Default | What it enables                                                                                                                                        |
| ------------- | -------------- | ------- | ------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `infr-cli`    | `vulkan`       | yes     | Links `infr-vulkan` (non-macOS targets) and enables `infr-llama/vulkan`.                                                                               |
| `infr-cli`    | `metal`        | yes     | Enables `infr-llama/metal` (macOS targets).                                                                                                            |
| `infr-cli`    | `profile`      | no      | Build-time host instrumentation across `infr-core`, `infr-llama`, and (when `vulkan` is enabled) `infr-vulkan` ([perf/playbook.md](perf/playbook.md)). |
| `infr-llama`  | `vulkan`       | yes     | Optional `dep:infr-vulkan` on non-macOS targets.                                                                                                       |
| `infr-llama`  | `metal`        | yes     | Optional `dep:infr-metal` on macOS targets.                                                                                                            |
| `infr-llama`  | `profile`      | no      | Host instrumentation (`dep:infr-prof`, `infr-core/profile`, `infr-gguf/profile`, `infr-cpu/profile`, `infr-vulkan?/profile`).                          |
| `infr-llama`  | `mutations`    | no      | Planted-bug hooks (`infr_llama::mutation`) for the GPU tolerance gate ([testing/gpu-tolerance/mutations.md](testing/gpu-tolerance/mutations.md)).      |
| `infr-core`   | `profile`      | no      | Host instrumentation (`dep:infr-prof`).                                                                                                                |
| `infr-gguf`   | `profile`      | no      | Host instrumentation (`dep:infr-prof`, `infr-core/profile`).                                                                                           |
| `infr-cpu`    | `profile`      | no      | Host instrumentation (`dep:infr-prof`, `infr-core/profile`, `infr-gguf/profile`).                                                                      |
| `infr-vulkan` | `profile`      | no      | Host instrumentation (`dep:infr-prof`, `infr-core/profile`, `infr-gguf/profile`).                                                                      |
| `infr-vulkan` | `parity`       | no      | Parity-only `_at`/`_streamed` recorder entry points used by `weight_addr_parity` integration tests.                                                    |
| `infr-hub`    | `test-support` | no      | Test helpers enabled from workspace `[dev-dependencies]`.                                                                                              |
| `infr-plat`   | `test-support` | no      | Test helpers enabled from workspace `[dev-dependencies]`.                                                                                              |

## Internal `vulkan_backend` and `metal_backend` cfgs

Both `crates/infr-llama/build.rs` and `crates/infr-cli/build.rs` register and
emit two internal `cfg` predicates:

- `vulkan_backend` — set when `CARGO_FEATURE_VULKAN` is active **and**
  `CARGO_CFG_TARGET_OS != "macos"`.
- `metal_backend` — set when `CARGO_FEATURE_METAL` is active **and**
  `CARGO_CFG_TARGET_OS == "macos"`.

Each build script also emits `cargo::rustc-check-cfg=cfg(vulkan_backend)` and
`cargo::rustc-check-cfg=cfg(metal_backend)` so `rustc` validates every gate
without `unexpected_cfgs` warnings.

This gives three mutually exclusive compile-time backend configurations:

| Target OS       | Features                 | Active internal cfgs | Default runtime backend |
| --------------- | ------------------------ | -------------------- | ----------------------- |
| Linux / Windows | default (`vulkan,metal`) | `vulkan_backend`     | `Backend::Vulkan(None)` |
| macOS           | default (`vulkan,metal`) | `metal_backend`      | `Backend::Metal`        |
| Any OS          | `--no-default-features`  | _(none)_             | `Backend::Cpu`          |

Because `vulkan_backend` and `metal_backend` combine the Cargo feature with the
target OS, passing `--features vulkan` on macOS or `--features metal` on
Linux/Windows is a no-op rather than a compile error, and default builds keep
working identically across all platforms.

When editing `crates/infr-llama` or `crates/infr-cli`:

- Gate GPU-backend code on `#[cfg(vulkan_backend)]` / `#[cfg(metal_backend)]`
  (and their negations `#[cfg(not(vulkan_backend))]` /
  `#[cfg(not(metal_backend))]`), never on `target_os = "macos"`.
- Keep genuinely OS-specific (non-GPU) code gated on `target_os` (or in
  `infr-plat`).

## Command behaviour in a CPU-only build

| Command / flag                         | Behaviour in a CPU-only build                                                                                                              |
| -------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------ |
| `infr run`, `infr serve`, `infr bench` | Defaults to `Backend::Cpu` (no `--dev cpu` or `-ngl 0` required). Supports dense, MoE, diffusion, and speculative decoding on CPU.         |
| `infr launch`, `infr pull`, `infr ls`  | Works normally (`infr launch` serves on CPU).                                                                                              |
| `--dev VulkanN` / `INFR_DEV=VulkanN`   | Refused before loading any model: on Linux/Windows reports that the binary was built without Vulkan support; on macOS reports unavailable. |
| `--dev metal` / `INFR_DEV=metal`       | Refused before loading any model: on macOS reports that the binary was built without Metal support; off macOS reports macOS-only.          |
| `infr devices`                         | Returns the Vulkan-unavailable error (lists Vulkan GPUs only).                                                                             |
| `infr tune`                            | Returns the Vulkan-unavailable error (Vulkan kernel tuning only).                                                                          |
| `infr multi` / `[multi]` splits        | Returns the Vulkan-unavailable error (Vulkan multi-GPU engine only).                                                                       |

## CI coverage

The `metal-check` job in `.github/workflows/ci.yml` runs
`cargo clippy -p infr-llama -p infr-cli --no-default-features --all-targets --locked -- -D warnings`
for Linux (`x86_64-unknown-linux-gnu`), macOS (`aarch64-apple-darwin`), and
Windows (`x86_64-pc-windows-msvc`) so CPU-only compilation stays verified across
all three operating systems.
