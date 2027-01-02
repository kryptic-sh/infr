# llama.cpp over the synthetic V4 file: what it covers and what it does not

2026-11-16.

**Tag:** deepseek · **Blocked on:** nothing (each gap names its own)

`crates/infr-llama/tests/synthetic_deepseek4_llama_cpp.rs` and
`docs/models/deepseek-v4-oracle.md` § "The synthetic llama.cpp oracle" have the
design and the numbers. Open items:

- **Two llama.cpp defects at `5676dfbe0`.** A V4 file with no ratio-4 layer dies
  with an integer division by zero in `llama_kv_cache`'s constructor: the
  DeepSeek branch sets `attn_rot_k` without the `n_embd_head_k_all > 0` check
  the general condition has, so with an indexer cache of no layers and a head
  width of 0 the `while (n_embd_head_k_all % (2*n_rot_k) == 0)` loop doubles
  `n_rot_k` until it wraps to 0, and the next test divides by zero. Filed as
  ggml-org/llama.cpp issue 32424 (2026-11-17), which a bot closed as stale on
  2027-01-01; the fix, llama.cpp pull request 32501, is still open. And
  `build_hc_mixes` asserts `hc_mult == 4`: not reported, which is the user's
  call. Neither affects the shipped file. The oracle works around the first with
  a null ratio-4 tail layer (`OracleCase::null_tail`), which is exact only while
  `attn_output_b` multiplies a finite attention output; the layer can go once a
  llama.cpp with the fix is the pinned reference.
- **Every case is scored in CI** since slice S7 (`ratio0`, `hca`, `mixed`,
  `csa`; max |logit diff| at most 1.6e-4 at any stored length). `csa`'s first
  data (4 indexer heads) missed by 3.4e-3 at 131 tokens; the bisect found exact
  zero-score ties at the top-k boundary, broken differently by llama.cpp's
  `std::partial_sort` and infr's lower-index rule, which no weight noise can
  expose. `csa` now has 16 indexer heads and another prompt (`prompt_salt` 6).
  The robustness check still cannot see an exact tie; the 16 heads make one
  improbable (all 16 dots negative), and for the checked-in data infr's own
  scores showed none, measured once by hand with a temporary dump.
- **Skipping the Hadamard rotation of the LID keys flips 2 of 432 selections**
  on the `csa` run (positions 111 and 122, last layer, margins 1.2e-4 and 1.8e-4
  in infr's scores; a temporary rotation in infr made every selection agree).
  Neither reaches a stored logit. On V4-Flash, f16-scale near-ties will choose
  differently from llama.cpp at a comparable rate. **Decision for the user:**
  port the rotation (a 128 × 128 orthonormal multiply on each LID row and each
  indexer query head, 64 heads × 128² multiply-adds per token per CSA layer on
  V4-Flash) for selection-level agreement, or keep the unrotated keys, which are
  equally correct in exact arithmetic. Not done: S7 kept the plan's choice.
- **Selection agreement is checked in CI only on the stored runs**
  (`synthetic_dsv4_indexer_keeps_what_llama_cpp_keeps`: every row of the `csa`
  131-token and `mixed` 300-token one-token-per-step runs). The near-tie guard
  reads infr's scores, not llama.cpp's, because llama-debug prints only six
  values of a score row; where the engines keep the same blocks the two agree to
  f32 rounding, but a near-tie llama.cpp has and infr does not would pass it.
  `mixed`'s selection is `all` at every row by construction (its `top_k` is at
  least the padded width), so it checks only that infr keeps every block there.
- **Only the CPU backend is scored against llama.cpp.** Vulkan's ratio-0 emit is
  checked against infr's own CPU (`gpu_synthetic_deepseek4_ratio0_matches_cpu`,
  at `hc_mult = 2`), not against the oracle data; a `prefill_logits_vulkan` twin
  of `synthetic_dsv4_ratio0_cpu_matches_llama_cpp` behind the GPU `#[ignore]` is
  a few lines.
- **`hc_mult = 2` and `hc_mult = 1` cannot be oracle-checked**, because
  llama.cpp refuses them. The canonical fixture keeps `hc_mult = 2` for infr's
  own tests, so those paths stay checked only by infr's mechanism tests.
- **What the synthetic oracle cannot reach:** quantized weights (every tensor is
  f32 but the i32 routing table, so the BF16 routers and Q8_0/Q2_K paths of the
  real file are untouched), the `deepseek-v3` tokenizer, and decode past the
  prompt. infr's side of every comparison is now its batched CPU prefill; it
  gives the numbers the one-position runs gave, to the last digit printed, and
  is held bit-identical to them by `seam/dsv4_emit/tests/prefill.rs`.
- **The sums files are 52 to 66 KB each**, mostly the compressors' intermediate
  rows at 7 positions. Trimming to the final roped rows would halve them; kept
  whole because S6/S7 bisect on the intermediates.
- **The indexer's top-k is oracle-checked only up to 131 tokens, on one case
  (`csa`).** Longer prompts with a biting `top_k` always held a near-tie that
  ±1e-3 noise on the indexer weights flips (40 prompt sequences tried at 300
  tokens, 30 at 520; `docs/models/deepseek-v4-oracle.md`, "The synthetic
  llama.cpp oracle"; at 4 indexer heads). Covering long-context selection needs
  a fixture whose indexer scores are decisive by construction (for example keys
  with a few strongly separated levels) rather than random; not attempted. The
  robustness check is by perturbation, not by reading the score gaps, which
  `llama-debug` prints only as the first and last three values of each row.
