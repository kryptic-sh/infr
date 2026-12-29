# Kernel build, static lint, and test-isolation parity across backends

**Status:** planned (2026-12-29).

Brings `infr-vulkan`, `infr-metal`, and `infr-cpu` to uniform compile-time
validation, static shader linting, and parallel-safe test execution.

## Slices

### S1 — Vulkan `spirv-val` validation

- **Scope:** wire `spirv-val` verification into `crates/infr-vulkan` tests (or
  build check when `spirv-val` is present on `PATH` / `$VULKAN_SDK`), and make
  `.github/workflows/ci.yml` fail fast on any invalid SPIR-V module across all
  generated shader variants.
- **Closes with:** every `.spv` emitted by `crates/infr-vulkan/build/` passes
  `spirv-val --target-env vulkan1.3`; CI fails on an intentionally malformed
  SPIR-V test fixture or variant.

### S2 — Metal static MSL lints and strict `CompileOptions`

- **Scope:**
  - Enforce `opts.set_fast_math_enabled(false)` in
    `crates/infr-metal/tests/kernel_names.rs`
    (`the_compiled_library_holds_the_kernels_read_from_the_sources`), matching
    `crates/infr-metal/src/shaders.rs` and `crates/infr-metal/src/pcache.rs`.
  - Set an explicit MSL language version (`MTLLanguageVersion`) and strict
    compiler diagnostics in `crates/infr-metal/src/shaders.rs`
    (`Pipelines::build`) and `tests/kernel_names.rs`.
  - Expand `crates/infr-metal/tests/exec_source/mod.rs` /
    `crates/infr-metal/tests/kernel_names.rs` to scan all
    `crates/infr-metal/src/**/*.rs` rather than only `src/exec.rs` and
    `src/exec/*.rs`.
  - Add a static MSL lint test in `crates/infr-metal/tests/` mirroring
    `crates/infr-vulkan/tests/shader_builtin_lint.rs`: ban `fast::` math
    intrinsics, ban raw unclamped `tanh` outside a clamped helper, and verify
    `half` vs `float` accumulation rules across `.metal` sources.
- **Closes with:** `cargo test -p infr-metal --test kernel_names --locked` and
  the new static MSL lint test pass locally on Linux and on macOS CI;
  `cargo clippy --target aarch64-apple-darwin -p infr-metal --all-targets --locked -- -D warnings`
  passes cleanly.

### S3 — CPU `simd::set_max` thread-safety and test isolation

- **Scope:**
  - Eliminate the process-wide `ACTIVE` `Relaxed` race in
    `infr_core::simd::set_max` (`crates/infr-core/src/simd.rs`) by replacing the
    bare global toggle with scoped/serialized tier overrides (or a reader-writer
    guard + scoped RAII handle for tests), so concurrent tests reading
    `simd::active()` never observe another test's temporary tier cap.
  - Update callers in `crates/infr-core/tests/math.rs`,
    `crates/infr-cpu/tests/op_hashes.rs`, `bf16_activations.rs`,
    `moe_batch_identity.rs`,
    `crates/infr-cpu/src/exec/{moe_tests,linear_tests}.rs`, and
    `crates/infr-llama/tests/cpu_emulation.rs`.
  - Audit `crates/infr-cpu/tests/op_hashes.rs`,
    `crates/infr-core/tests/no_platform_libm.rs`, and `mul_add_exact` usage to
    confirm every `Op` variant and slice helper is covered.
- **Closes with:** `cargo test -p infr-cpu --locked` and
  `cargo test -p infr-llama --test cpu_emulation --locked` pass reliably under
  default parallel test execution (without `--test-threads=1`), and the
  `op_hashes` / `no_platform_libm` audit reports zero uncovered ops.
