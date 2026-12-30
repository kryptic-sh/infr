# Migrate `infr-metal` to `objc2` + `objc2-metal`

**Status:** implemented (2026-12-30), Linux `aarch64-apple-darwin` cross-lint
and workspace checks green; `macos-15` CI verification pending. Matches the
`objc2` + `objc2-metal` minimal-feature pattern used in `kryptic-sh/crcbl`
(`crcbl-mtl`).

## Goal

Replace legacy `metal = "0.33"` and unmaintained `objc = "0.2"` in `infr-metal`
with `objc2 = "0.6.5"`, `objc2-metal = "0.3.2"`, and
`objc2-foundation = "0.3.2"` (`default-features = false`, explicit opt-in
features only).

- Eliminate all raw `unsafe { msg_send![...] }` shims in `lib.rs`,
  `exec/submit.rs`, and `pcache.rs` (`newBufferWithLength:options:`,
  `cb.error()`, `resolveCounterRange:`,
  `newComputePipelineStateWithDescriptor:options:reflection:error:`,
  `NSURL::fileURLWithPath:`, `MTLDevice::architecture`,
  `NSProcessInfo::operatingSystemVersionString`, `NSString`).
- Remove the `[workspace.lints.rust]` `unexpected_cfgs` workaround for
  `objc 0.2`'s `cargo-clippy` expansion in `Cargo.toml` and drop
  `RUSTSEC-2024-0436` (`paste` via `metal`) from `deny.toml` once `paste` leaves
  `Cargo.lock`.
- Keep all public `infr-metal` APIs and `infr-core::Backend` behavior identical
  (zero shader or algorithmic changes).

## Dependencies

In root `Cargo.toml` and `[target.'cfg(target_os = "macos")'.dependencies]` of
`crates/infr-metal/Cargo.toml`:

- `objc2 = "0.6.5"`
- `objc2-foundation = { version = "0.3.2", default-features = false, features = ["std", "NSArray", "NSData", "NSError", "NSObject", "NSProcessInfo", "NSRange", "NSString", "NSURL"] }`
- `objc2-metal = { version = "0.3.2", default-features = false, features = ["std", "MTLAllocation", "MTLBinaryArchive", "MTLBlitCommandEncoder", "MTLBuffer", "MTLCommandBuffer", "MTLCommandEncoder", "MTLCommandQueue", "MTLComputeCommandEncoder", "MTLComputePass", "MTLComputePipeline", "MTLCounters", "MTLDevice", "MTLLibrary", "MTLResource", "MTLTypes"] }`

Trim the feature list to the exact protocols and classes `infr-metal` imports;
no `objc2-quartz-core`, `objc2-core-foundation`, or `block2` is needed because
`infr-metal` is compute-only.

## Scope & Steps

1. **Dependencies & core handles (`Cargo.toml`, `crates/infr-metal/Cargo.toml`,
   `lib.rs`, `shaders.rs`):**
   - Swap `metal` / `objc` for `objc2` / `objc2-metal` / `objc2-foundation`
     (Apple-only).
   - Migrate `MTLDevice`, `MTLCommandQueue`, `MTLBuffer`,
     `MTLComputePipelineState`, `MTLLibrary`, `MTLCounterSet`, and
     `compile_options()` (`MTLLanguageVersion::Version3_1`), replacing raw
     `msg_send![device, newBufferWithLength:options:]` with
     `device.newBufferWithLength_options(...)`.
2. **Pipeline archive (`pcache.rs`):**
   - Replace `metal::BinaryArchive`, `ComputePipelineDescriptor`, `URL`, and all
     raw `msg_send!` blocks with typed `objc2-metal` / `objc2-foundation` calls
     and `objc2::rc::autoreleasepool`.
3. **Execution, replay, counters, and tests (`exec.rs`, `exec/*.rs`,
   `tests/{device_facts,dispatch_overhead}.rs`):**
   - Migrate `MTLCommandBuffer`, `MTLComputeCommandEncoder`,
     `MTLComputePassDescriptor`, `MTLCounterSampleBuffer`, `MTLResource`,
     `MTLSize`, `MTLDispatchType`, and `autoreleasepool`.
   - Replace raw `msg_send![cb, error]` and
     `msg_send![csb, resolveCounterRange:]` with typed `cb.error()` and
     `csb.resolveCounterRange(NSRange { ... })`.
4. **Cleanup & docs (`Cargo.toml`, `deny.toml`, `docs/backends/metal.md`,
   `docs/backlog/bespoke-crate-order.md`):**
   - Remove `metal` and `objc`, drop `[workspace.lints.rust]` `cargo-clippy`
     workaround, and prune `RUSTSEC-2024-0436` from `deny.toml` if `paste` is no
     longer in `Cargo.lock`.
   - Update `docs/backends/metal.md` and `docs/backlog/bespoke-crate-order.md`.

## Verification

- Linux cross-lint:
  `cargo clippy --target aarch64-apple-darwin -p infr-metal --all-targets --locked -- -D warnings`
  and `cargo check --workspace --all-targets --locked`.
- macOS hardware & CI: full `.github/workflows/ci.yml` macOS job and
  `.github/workflows/metal.yml` on `macos-15`.
