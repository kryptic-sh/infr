# What the Sinkhorn hyper-connection ops do NOT cover yet

2026-08-10.

**Tag:** deepseek · vulkan · metal · **Blocked on:** nothing; scoped out of the
op-level slice, which was explicitly "add the ops, emit nothing"

`Op::HyperConnectMix` / `HyperConnectPre` / `HyperConnectPost` are implemented
and parity-tested on CPU + Vulkan (and typechecked on Metal). What is left:

- **The weightless RMSNorm over the flattened `hc*n_embd` row went the
  ones-vector way**, not the `Op::RmsNorm { weight: Option<_> }` way: one
  `hc_mult*n_embd`-wide vector of 1.0 is uploaded per V4 session, matching the
  three ones-vectors gemma4 / dual-MoE / llama4 already upload. Extending
  `Op::RmsNorm` the way `Op::QkNorm` was extended would drop that allocation for
  all four callers and is the tidier end state; it was out of scope here because
  it is a change to every backend.
- **Performance was not considered at all.** Every kernel is the naive shape:
  `hyper_mix` runs ONE THREAD per token with the `hc × hc` matrix in a private
  array (dynamic indexing into a private array is the classic scratch-memory
  spill), and `hyper_pre` / `hyper_post` are one thread per output element with
  a serial `hc`-term loop and no vectorisation. At `hc = 4` the mix op is
  `rows × 24` floats of work, so it is unlikely to matter; `hyper_post` writes
  `rows × hc × n_embd` and is the one to measure first. Nothing here is
  measured.
- **`hc_mult` is capped at `HYPER_CONNECT_MAX_MULT`** by a host check in each
  backend, and the kernels size a private array by their own copy of it.
  `adapter::tests::shader_bounds::hyper_mix_bound_matches_host` fails if
  `hyper_mix.comp`'s `HC_MAX` drifts from the Rust constant; the MSL copy in
  `elementwise_norms.metal` has no such test (Metal is not built on the Linux
  box, so the test would have to live in `infr-metal` and run on the macOS CI
  job).
- **`n_iter` is not exercised above 40, and `eps` only at 1e-6 / 1e-2.** The
  real V4 values come from `{arch}.hyper_connection.sinkhorn_iterations` and
  `.epsilon`, neither of which has been recorded from a real GGUF (the op is
  described in `docs/models/deepseek-v4.md` § "Sinkhorn hyper-connections").
  Blocked on the real model (`ggml-org/DeepSeek-V4-Flash-0731-GGUF`), which is
  not cached here.
- **The four eps sites are not all pinned at production eps.** At `eps = 1e-6`
  the over-dst site moves the answer by ~3e-7, below the 1e-5 tolerance the
  backend comparisons run at; only the synthetic `eps = 1e-2` case pins it for
  an f32 kernel. Same for the asymmetric iteration COUNT (~1e-11 at 1e-6). Both
  are pinned in exact arithmetic by `hyper_connect_details_are_load_bearing`. If
  a real V4 GGUF turns out to use a small eps, a backend that dropped the
  over-dst eps would pass every test here. Same blocker: the real file's eps.
- **Not general yet: `glm5-next` still needs these ops (2026-12-15).**
  `glm5-next`, `deepseek41` and `qwen4exp` read hyper-connections too (from
  their key and tensor names in llama.cpp `5676dfbe0`; none was read in full).
  `qwen4exp` (`401eca1e4`) and `deepseek41` (`8739c4745`) have landed on CPU;
  `glm5-next` remains open. Before porting `glm5-next`, check its
  hyper-connection math against `deepseek4`'s and generalise the ops (and the
  synthetic-model test in the style of `tests/synthetic_deepseek2/deepseek4.rs`)
  rather than adding a second set. Recorded when the MLA + indexer scoping plan
  (the MLA-plus-indexer families, last present at `90540239`) was folded into
  the candidates list in `docs/models/adding-an-architecture.md`.
