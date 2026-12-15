# 32 — A shader language that catches memory bugs

**Status:** S0 not started, ordinary work, behind the accuracy and perf fixes in
the backlog's `B-HANDOFF`; the language question (S1 to S4) deferred by the
owner (2026-12-06). Raised by the owner the same day as a thought, prompted by
the kinds of bugs the kernels have had: find a shader language that catches
out-of-bounds and use-after-free bugs and switch to it, or, if none does, create
our own. Until the question is taken up again, every kernel, new ones included,
is written in GLSL.

## Why

infr's kernels are 176 GLSL compute shaders for Vulkan
(`crates/infr-vulkan/shaders/`) and a separate set of Metal shaders
(`crates/infr-metal/shaders/`). Memory bugs in and around them have shipped and
been fixed by hand, for example:

- `2f2e84ee`: `moe_topk` ran off its routing scratch (out of bounds, shader).
- `63672023`: out-of-bounds MoE ids in the MLA kernels (out of bounds, shader).
- `ed6062ac`: the MLA kernels' fixed array bounds were not enforced (fixed on
  the host).
- `76c613b2`: a cut recorder was freed before its work settled (use after free,
  host).
- `c91315e3`: weight caches keyed on something a freed buffer could hand on
  (stale identity, host).
- 2026-12-06: the precision log could carry a freed `VkBuffer` handle's entry
  onto a new buffer (`B-PRECISION-S2-GAPS`), and the CPU `Op::Copy` could
  overrun a scratch an earlier op shrank (backlog).

GLSL checks none of this: an index is never bounds-checked, two bindings may
alias, workgroup memory may be read before the barrier that orders it, and an
f16 store's rounding is implicit. The host-side half is Rust, but buffer
lifetimes across GPU submissions and handle identity are not in its types today.

## What "catches" has to mean

Most of the out-of-bounds indexes come from data at run time (an expert id, a
top-k slot, a KV ring position), so no compiler can prove them in range. The bar
for a language, bought or our own:

1. **Checked by default.** Every buffer and shared-memory index is
   bounds-checked unless it is proven in range at compile time; an unchecked
   access needs an explicit, greppable escape (as Rust's `unsafe` /
   `get_unchecked`). A failed check reports which dispatch, which binding and
   which index, in debug builds and in the GPU tests; release may compile the
   checks out only where the escape was written.
2. **Aliasing.** Two bindings a kernel writes and reads cannot overlap unless
   the kernel says they may (in-place ops such as the Hadamard rotation).
3. **Workgroup memory.** A read of shared memory not ordered after the write by
   a barrier is a compile error, or at least a checked run-time error.
4. **Precision is part of the type.** f16 / bf16 / int8 stores state their
   rounding, and a kernel's precision is emitted as metadata the host reads,
   replacing the text-scan lints plan 23 S2 needed.
5. **Both backends from one source:** SPIR-V for Vulkan and MSL for Metal.
6. **No loss of speed or features:** cooperative matrix (KHR), integer dot
   product, f16 / bf16 / f8, subgroup operations, buffer device address,
   specialization constants; generated code within the run-to-run spread of
   today's GLSL on every device we measure.
7. **Licence and build:** MIT, BSD or Apache-2.0; builds on Windows, Linux and
   macOS without Python; a new build dependency is the owner's call.

Use after free on the host is not a shader-language property; S0 covers it in
Rust whatever the outcome.

## Slices

- **S0 — the safety net, needed either way.**
  - A periodic GPU sanitizer run: the ignored GPU test suite under the Vulkan
    validation layer's GPU-assisted mode (out-of-bounds buffer access, use of a
    destroyed buffer by in-flight work), as a heavy job under `gatr`, results in
    `docs/backlog.md`.
  - A debug bounds-check build of today's GLSL: a define that routes the
    data-dependent indexes (expert ids, top-k, KV ring, MLA arrays) through
    checks writing dispatch, binding and index to an error buffer the host reads
    back; on in the GPU tests.
  - Host lifetimes in types: a buffer referenced by an in-flight submission
    cannot be freed before its fence signals; generational buffer ids instead of
    raw `VkBuffer` handles as cache and log keys.
  - Verified by planting each past bug class (an out-of-range expert id, a freed
    in-flight buffer, a recycled handle) and seeing it reported.
- **S1 — survey.** Each candidate against the bar above, read from its source
  and docs, never from memory: at least Slang, rust-gpu, CubeCL, WGSL with naga,
  and GLSL with the S0 checks kept. For each: which of points 1–7 it meets, how
  (compile time, run time, not at all), extension coverage, Metal output,
  maturity and licence. Output: a table in this plan and a shortlist.
- **S2 — spike.** Port one kernel family, chosen to exercise the hard parts
  (`attn_partial` or the MoE top-k and expert GEMV: data-dependent indexes,
  workgroup memory, coopmat or int dot), in the one or two shortlisted
  languages. Measured against today's GLSL on the RX 7900 XTX, the iGPU and
  Metal: output bit-identical or within the tolerance rows, speed within the
  run-to-run spread, and the planted bugs of S0 caught by the language itself.
- **S3 — the owner's decision:** switch to the best candidate, or, if none meets
  the bar, design our own. Our own language would be scoped then: what it must
  check (points 1–4), its targets (point 5), and how it reaches the extensions
  (point 6) without trailing every new one.
- **S4 onward — migration,** one kernel family per slice, each bit-identical or
  within the tolerance rows and measured, GLSL and the new source never both
  maintained for the same kernel longer than one slice.

## Decisions

- **Deferred (owner, 2026-12-06):** the language question, S1 to S4. It comes
  back when the owner raises it; S0 goes ahead meanwhile, since it guards the
  GLSL we keep.
- **Decided (owner, 2026-12-06):** new kernels (the Bonsai kernels of
  `docs/models/bonsai.md`, plan 29 and 30's image kernels, everything else) are
  written in GLSL; none waits for the language question.
- **Owed when it comes back:** S3, once S1 and S2 are done.
