# GPU tolerance: mutations

Planted-bug demonstrations (`--features mutations`) showing what the gate
catches and misses. See [`../gpu-tolerance.md`](../gpu-tolerance.md) for the
gate overview, table, and greedy check.

## Mutations

The gate is shown to fail by planting bugs and scoring them, in committed tests
built only with the `mutations` feature of `infr-llama` (a default build has no
trace of them: the hooks are `#[cfg(feature = "mutations")]`, and the default
release rlib carries no `infr_llama::mutation` symbol).

**How a bug is planted.** Each test loads the model twice: the clean copy runs
the CPU reference, the other carries the bug and runs on the backend under test,
in the same process, with nothing global (`crates/infr-llama/tests/planted/`).

- **Graph bugs** live in the loaded model's `Config`
  (`SeamModel::plant(infr_llama::mutation::Planted)`), so every graph that model
  builds carries them and no other model does: (a) the query rope reads a
  positions input of its own holding position + 1 (a per-step input, so the
  graph cannot replay); (b) `Op::Attention`'s `pos` and `kv_len` are one short
  in every graph that does not start at position 0, so each row loses its own
  key (decode and every prefill chunk after the first; the first chunk starts at
  0 and is untouched); (c) the model's `rms_eps` is multiplied by 10 (Qwen3:
  1e-5 for 1e-6); (f) one layer's attention residual add is not emitted; (l)
  every full-attention layer's causal mask is narrowed to a sliding window
  (`Planted::FullAttentionWindow`), which only a prompt longer than the window
  can show, so it is demonstrated against the deep case alone
  ([At depth](yarn-and-depth.md#at-depth)). (a) and (b) depend on the position a
  graph was built at, so their graphs opt out of the replayed decode
  (`Graph::no_decode_replay`) and every decode step runs the static path at its
  own position; the others reach the replayed decode too.
- **Weight bugs** are written into a copy of the model file (the tensor's bytes
  edited at its own offset, everything else as it was), so the backend runs its
  production code on wrong weights: (d) every block of one `ffn_down` times 1.01
  (Q4_K: `d` and `dmin` scaled, so the whole block scales, within an f16
  rounding of 1.01; F16: each value) and (d1) one block of it. On gemma-3 (d)
  scales the post-FFN norm's gain (`post_ffw_norm`) instead: its sandwich norms
  renormalize each sublayer's output before the residual add, so a scale of the
  whole `ffn_down` never reaches the residual stream (planted there, the run on
  the f32-operand path measured 9.4e-4 against the clean run's 7.1e-4), and the
  norm's gain is the weight whose scale does. (d1) stays in `ffn_down`: one
  block's scale is not uniform, so the norm does not remove it; (e) every
  layer's `ffn_gate` and `ffn_up` swapped; (g) a RoPE pairing error: within each
  head of `attn_q` and `attn_k` (and the per-head q/k norm weights) the rows
  reordered so the rope rotates `(2p, 2p+1)` where `(p, p+d/2)` is meant, or the
  reverse on a NORM-rope model, which is exactly a rope kernel pairing the wrong
  elements; (h) a wrong quant nibble map: the two nibbles of every packed byte
  of one Q4_K `ffn_down` swapped; (i) a router that ignores its bias: every
  `exp_probs_b.bias` zeroed (the ERNIE 4.5 MoE router-bias case; see
  [`adding-an-architecture.md`](../../models/adding-an-architecture.md#7-verify-against-the-oracle)).
  On the synthetic MoE, (d) scales one layer's routed down bank
  (`ffn_down_exps`) and (e) swaps every layer's routed gate and up banks.
- **Latent attention's bugs**, on `synthetic-mla`
  (`latent_attention_planted_bugs_fail_the_gate_on_the_cpu`, CPU reference) and
  in layer 23 of GLM-4.7-Flash `Q2_K`, against its Float row
  (`latent_attention_planted_bugs_fail_glm47_flashs_float_row_on_the_cpu`, CPU
  reference, ignored: it needs the model and, per bug, a copy of the file). The
  GLM run scores the model's own prompt alone. The synthetic run scores the
  medium prompt alone, because the CPU's `Op::Mla` costs rows times keys and
  every one of these bugs shows at any length; the short prompt alone has too
  few rows for the top-1 check. `gpu_seam_tolerance_synthetic_mla` keeps all
  three prompts. Weight bugs in one layer's two `Q8_0` banks: (m) the absorb
  matrix (`attn_k_b`) and (n) the project matrix (`attn_v_b`) with each head's
  matrix read transposed (the values quantized again), (o) and (p) the same two
  banks with the first two heads' matrices swapped, and (q) the values read from
  shifted key columns: each row of `attn_v_b` rotated by one block, which reads
  the value at column `c` from the key row's column `c` plus one block, the last
  block wrapping to the first where a kernel would run into the rotary columns.
  Bugs in less of a bank: (r) one head's absorb matrix wrong (the second head
  given the first's), and (s) the key row's latent columns read one column
  higher, each head's `attn_k_b` output rows rotated by one, the last wrapping
  to the first; (t) one head's project matrix wrong, as (r); and, the one small
  one, (u) one head's absorb matrix in one layer times 1.01, through its blocks'
  scales. A value stride other than the key row's cannot be written into the
  file or the graph, so it is not planted here. (b) reaches `Op::Mla` as a score
  mask that hides each row's own key (`Op::TopkMask` over the other keys), since
  the op's `pos` also ropes the query and cannot be moved.
- **Bugs in how a decode recording is driven**, neither in a graph nor in a
  weight, for the greedy check
  ([The greedy check](../gpu-tolerance.md#the-greedy-check)); a forced run
  executes each recording once and cannot carry them. (j) Every execution of a
  recording after its first within a generation is fed the token before the one
  it should be (`Planted::ReplayFeedsStaleToken`: a replayed step's token, and
  the first token of every chained submit after the first). (k) A generation
  that executed its recording more than once leaves the first layer's V row of
  the last position it wrote with every sign flipped
  (`Planted::ReplayRewritesLastRow`): no sampled token changes, only what is
  left in the KV cache.

**What each test asserts.** A clean control runs first, twice: it must pass the
gate, and its two runs must agree bit for bit. Every planted run must then
differ from the clean run in the decode part of every prompt and configuration:
its decode rows, and on a routed-expert model the experts its own routers
selected at those positions (the bug reached decode). Where the gate must catch
the bug, the run must fail it with a failure that names a metric, a non-finite
logit or the routing at a prompt. Where a miss is on record ((c), (d) and (d1)
in Int8 and in gemma-3's Float smoke row, (d1) in every other row, (d) in the
synthetic MoE's), the ratio is printed and nothing more is asserted, so a
tighter table later cannot break the test. One miss is exact, (u) in GLM's Float
row (that class alone): a run that catches it fails too, so that the record is
removed once it is stale. Each bug and run prints a `PLANTED` line with its
verdict and its worst ratio over the steady phases (from position 2 on).

CI runs the CPU demonstration, the test of the exact record and clippy with the
feature in the `linux` job (`.github/workflows/ci.yml`); the GPU ones need a GPU
and run by hand.

```text
# no GPU or model: every bug on the synthetic models (llama, MoE, latent attention), CPU reference
cargo nextest run -p infr-llama --release --features mutations --test gpu_tolerance \
  --no-capture -E 'test(planted_bugs_fail_the_gate_on_the_cpu)'
# latent attention's bugs on GLM-4.7-Flash, CPU reference
cargo nextest run -p infr-llama --release --features mutations --test gpu_tolerance \
  --run-ignored only --no-capture \
  -E 'test(latent_attention_planted_bugs_fail_glm47_flashs_float_row_on_the_cpu)'
# the GPU demonstrations, one GPU process at a time
INFR_DEV=Vulkan0 cargo nextest run -p infr-llama --release --features mutations \
  --test gpu_tolerance --run-ignored all --test-threads 1 --no-capture -E 'test(gpu_planted)'
```

**What the mutation demonstrations (G3) do not cover.** They are committed
(`infr-llama`'s `mutations` feature, `tests/planted/`) and ran on both GPUs of
the Linux machine:

- **Not planted:** a dropped bias (q/k/v bias, Qwen2.5), any bug with the q8 KV
  cache, any routed-expert bug in a real MoE model (the synthetic MoE takes the
  router bias and two in its routed expert banks; its batched and int8 expert
  kernels never run), and any model but Qwen3-0.6B, Llama-3.2-1B Q4_K_M,
  gemma-3-1b, ERNIE-4.5-0.3B F16, GLM-4.7-Flash (latent attention's bugs) and
  the synthetic ones (latent attention's bugs run on the CPU reference alone;
  the shadow demonstrations add ERNIE-4.5-0.3B Q4_K_M, for the verdict only).
  Bugs (a) and (b) opt their graphs out of the replayed decode, so the replayed
  decode never runs with either of them planted, and no latent-attention bug
  reaches it, since no `Op::Mla` decode replays; every other bug reaches it.
- **The (c) and (d) catches on the synthetic llama are thin** (1.19x and 1.43x,
  below): the first to turn into misses if the synthetic model or its row
  changes.

`gpu_planted_shadow_int8_llama32`, `gpu_planted_shadow_int8_ernie_q4` and
`gpu_planted_shadow_int8_qwen3` (`planted/shadow.rs`) are different: they judge
the shadow verdict, not the table rows, of a copy with one layer's `ffn_down`
scaled by 2.0 down to 1.01, with the order floor on and off (the table above, in
"The per-row `kl_max` floor"). `test(gpu_planted)` runs them with the rest, and
they are slow: six emulated orders per prompt on a cold reference cache (the
cache serves the planted copies after the clean one), several minutes each on
the RX 9060 XT.

`gpu_planted_qwen3` runs Qwen3-0.6B Q4_K_M in the Int8 (`gpu`) and Float
(`gpu-float`) classes, every bug but (i); `gpu_planted_gemma3` runs gemma-3-1b
Q4_K_M in each class its rows are scored in (`gpu` Int8, `gpu-float` Float,
`gpu-float-nocoopmat` FloatNoCoopmat), the same bugs, and
`planted_gemma3_bugs_fail_the_fine_row_on_the_cpu` (ignored: it needs the model,
not a GPU) runs them on the CPU reference against the clean model's reference,
which gives each bug's own size on gemma with no GPU's noise in it;
`gpu_planted_llama32` runs Llama-3.2-1B-Instruct Q4_K_M in Int8 and Float, the
same bugs as Qwen3, with (d), (d1) and (h) in `blk.6.ffn_down` (a Q4_K one), (f)
at layer 8, and (g) reordering the rows the other way, its rope being NORM. On
the Intel Raptor Lake-U iGPU (Mesa 26.3.1 ANV, 2026-11-29) its clean runs sit at
0.17 (Int8) and 0.22 (Float) of the rows' KL bound; every bug but (d) in Int8
and (d1) in both classes is caught, (d) in Float at 3.19x the KL bound and 4.24x
the mean. The AMD devices of the Windows box ran it on 2026-11-29, under the AMD
Windows driver (2.0.353, the version recorded for that box above), with a build
of `f8ab22a0` plus the Llama-3.2-1B rows before they were rebased onto
`92150573`. It passes the same way there, every bug but (d) in Int8 and (d1) in
both classes caught, its clean runs at 0.46 (Int8) and 0.16 (Float) of the rows'
KL bound on the Ryzen RDNA2 iGPU, 0.48 and 0.36 on the RX 7900 XTX, and 0.31 and
0.17 on the XTX with `INFR_NO_COOPMAT=1`; (d) in Float is caught at 2.84x, 6.67x
and 3.14x the KL bound and 4.13x, 5.42x and 4.09x the mean.
`gpu_planted_ernie_f16` runs ERNIE-4.5-0.3B F16 (a float-weight model: no
nibbles, so no (h)) in Float; `gpu_planted_router_bias` runs (i), and (d) and
(e) in the routed expert banks, on a synthetic ERNIE-4.5 MoE (eight f32 experts,
two used, a softmax router with a selection bias) against its own row. No bug
has been planted in a real MoE model.

**Measured 2026-11-23**, Linux 7.3.5-arch1-1, Mesa RADV 26.3.1, headless (no
compositor running), on the final test code: `Vulkan0` RX 7900 XTX (RADV
NAVI31), `Vulkan1` the Ryzen 9 9950X3D's integrated GPU (RADV
RAPHAEL_MENDOCINO), native lanes, tuning rows on. Each cell is the worst KL from
position 2 on over the row's steady KL bound, `Vulkan0` / `Vulkan1`; misses also
give the mean-KL ratio.

| Bug                                                | Qwen3-0.6B Int8                                  | Qwen3-0.6B Float                                | ERNIE-4.5-0.3B F16 Float                                       |
| -------------------------------------------------- | ------------------------------------------------ | ----------------------------------------------- | -------------------------------------------------------------- |
| clean control (passes)                             | 0.10 / 0.29                                      | 0.31 / 0.13                                     | 0.19 / 0.17                                                    |
| (a) query rope at position + 1                     | caught: 421 / 424                                | caught: 2.2e5 / 2.2e5                           | caught: 1.4e5 / 1.4e5                                          |
| (b) mask drops the last visible key                | caught in decode: 391 / 389                      | caught in decode: 2.1e5 / 2.1e5                 | caught in decode: 3.6e4 / 3.6e4                                |
| (c) RMSNorm epsilon x10                            | **missed**: 0.34 (mean 0.36) / 0.17 (mean 0.39)  | caught: 3.8 (mean 5.2) / 3.0 (mean 4.3)         | caught: 2.4e3 / 2.4e3                                          |
| (d) every block of `blk.10.ffn_down` x1.01         | **missed**: 0.087 (mean 0.24) / 0.34 (mean 0.42) | caught: 10.5 (mean 5.3) / 9.2 (mean 4.7)        | caught on mean KL (`blk.6`): 0.83 (mean 3.0) / 0.96 (mean 3.0) |
| (d1) one block of it x1.01                         | **missed**: 0.18 (mean 0.23) / 0.32 (mean 0.40)  | **missed**: 0.35 (mean 0.52) / 0.12 (mean 0.19) | **missed**: 0.094 (mean 0.40) / 0.18 (mean 0.28)               |
| (e) gate and up swapped                            | caught: NaN logit at position 0 / 620            | caught: NaN logit at position 0 / 3.3e5         | caught: 2.1e5 / 2.1e5                                          |
| (f) one layer's attention residual dropped (14; 9) | caught: 20.5 / 21.7                              | caught: 1.1e4 / 1.1e4                           | caught: 1.2e4 / 1.2e4                                          |
| (g) rope pairs the wrong elements                  | caught: 200 / 203                                | caught: 1.1e5 / 1.1e5                           | caught: 8.1e4 / 8.1e4                                          |
| (h) Q4_K nibbles swapped in `blk.10.ffn_down`      | caught: 91 / 92                                  | caught: 4.8e4 / 4.8e4                           | not applicable (F16 weights)                                   |

**gemma-3-1b**, measured the same day on the same machine and drivers, headless,
against its rows as re-set that day (`gpu_planted_gemma3`;
[The table](../gpu-tolerance.md#the-table) has the rows). Cells as above,
`Vulkan0` / `Vulkan1`. Its three classes are the shipped kernels (Int8, a smoke
row), the int8-free ones (Float, a smoke row of the cooperative-matrix f16
prefill path; the integrated GPU has no such tier and runs the f32-operand
kernels here too) and the int8-free ones with the tier off (FloatNoCoopmat, the
fine row). The last column is the bug's own size: the planted copy on the CPU
reference against the clean copy's CPU reference
(`planted_gemma3_bugs_fail_the_fine_row_on_the_cpu`), over the fine row's bound.

| Bug                                             | Int8 (smoke)                                      | Float (smoke)                                                             | FloatNoCoopmat (fine)                           | CPU reference, fine row  |
| ----------------------------------------------- | ------------------------------------------------- | ------------------------------------------------------------------------- | ----------------------------------------------- | ------------------------ |
| clean control (passes)                          | 0.044 / 0.60                                      | 0.49 / 0.034                                                              | 0.40 / 0.40                                     | 0                        |
| (a) query rope at position + 1                  | caught: 35 / 35                                   | caught: 870 / 869                                                         | caught: 1.0e4 / 1.0e4                           | caught: 1.0e4            |
| (b) mask drops the last visible key             | caught in decode: 3.6 / 4.6                       | caught in decode: 90 / 105                                                | caught in decode: 1.1e3 / 1.2e3                 | caught: 1.1e3            |
| (c) RMSNorm epsilon x10                         | **missed**: 0.039 (mean 0.13) / caught: 1.4       | caught on mean KL and the logit deviation: 0.90 (mean 1.15) / caught: 1.2 | caught: 14 (mean 21) / 14 (mean 21)             | caught: 13 (mean 21)     |
| (d) every value of `blk.10.post_ffw_norm` x1.01 | **missed**: 0.030 (mean 0.11) / 0.47 (mean 0.53)  | **missed**: 0.53 (mean 0.32) / 0.11 (mean 0.047)                          | caught: 1.26 (mean 0.66) / 1.26 (mean 0.66)     | caught: 1.45 (mean 0.60) |
| (d1) one block of `blk.10.ffn_down` x1.01       | **missed**: 0.024 (mean 0.097) / 0.56 (mean 0.58) | **missed**: 0.50 (mean 0.30) / 0.033 (mean 0.020)                         | **missed**: 0.39 (mean 0.28) / 0.39 (mean 0.28) | **missed**: 0.001        |
| (e) gate and up swapped                         | caught: 83 / 82                                   | caught: 2.1e3 / 2.1e3                                                     | caught: 2.4e4 / 2.4e4                           | caught: 2.4e4            |
| (f) one layer's attention residual dropped (13) | caught: 3.0 / 2.8                                 | caught: 75 / 75                                                           | caught: 878 / 878                               | caught: 883              |
| (g) rope pairs the wrong elements               | caught: 21 / 21                                   | caught: 518 / 518                                                         | caught: 6.0e3 / 6.0e3                           | caught: 6.0e3            |
| (h) Q4_K nibbles swapped in `blk.10.ffn_down`   | caught: 13 / 13                                   | caught: 310 / 309                                                         | caught: 3.6e3 / 3.6e3                           | caught: 3.6e3            |

What gemma adds:

- **The fine row catches what Qwen3's Float row catches**: every bug but (d1),
  on both GPUs, with the same values on both to the digits shown except (b).
- **(d) is the fine row's thinnest catch.** Its steady worst KL is 2.3e-3 on
  both GPUs (2.6e-3 on the CPU reference), 1.26 times the KL bound, where the
  clean run is at 0.40 of it. It also fails the first rows' mean KL, 3.0e-4
  against a bound of 1.2e-4 where the clean run measures 1.6e-6, and the steady
  cosine, 0.99686 against 0.9979.
- **The Float row is a smoke row.** On the RX 7900 XTX it misses (d) and catches
  (c) only on mean KL (1.15 times its bound) and the logit deviation (6.7e-2
  against 4.2e-2), with the worst KL at 0.90; it catches nothing the fine row
  does not. What it alone covers is a gross bug inside a cooperative-matrix
  GEMM, which no planted bug is.
- **(c) moves gemma's int8 distance on the integrated GPU** (worst KL 0.70
  against the clean run's 0.31, over the Int8 bound) and not on the RX 7900 XTX,
  whose Int8 configuration prefills on the f16 GEMMs under RADV. It stays a
  recorded miss: nothing is asserted either way.
- **(e) gives finite logits on both GPUs here**, where on Qwen3 the RX 7900 XTX
  gives NaN.

**Latent attention's bugs** on `synthetic-mla`, measured 2026-12-28 on the CPU
reference against its Float row, medium prompt, each as the worst steady KL and
mean KL over the row's bounds (the clean control is at 0):

| Bug                                      | KL over bound | Mean KL over bound |
| ---------------------------------------- | ------------- | ------------------ |
| (b) mask drops the last visible key      | 7.8e4         | 1.4e5              |
| (m) absorb matrix transposed             | 1.4e6         | 5.8e6              |
| (n) project matrix transposed            | 1.8e6         | 6.4e6              |
| (o) two heads' absorb matrices swapped   | 3.5e5         | 9.4e5              |
| (p) two heads' project matrices swapped  | 3.2e5         | 8.1e5              |
| (q) values read from shifted key columns | 1.7e6         | 6.9e6              |
| (r) one head's absorb matrix wrong       | 1.4e5         | 4.0e5              |
| (s) latent keys read one column off      | 1.1e6         | 5.9e6              |
| (t) one head's project matrix wrong      | 1.3e5         | 3.7e5              |
| (u) one head's absorb matrix x1.01       | 2.5           | 1.3                |

The same bugs in layer 23 of GLM-4.7-Flash `Q2_K`, measured 2026-12-28 on the
CPU reference against its Float row, the model's own prompt (the clean control
is at 0):

| Bug                                      | KL over bound | Mean KL over bound |
| ---------------------------------------- | ------------- | ------------------ |
| (b) mask drops the last visible key      | 6.1e4         | 5.3e4              |
| (m) absorb matrix transposed             | 7.6e2         | 8.6e2              |
| (n) project matrix transposed            | 7.3e3         | 6.0e3              |
| (o) two heads' absorb matrices swapped   | 2.7e2         | 1.9e2              |
| (p) two heads' project matrices swapped  | 3.0e3         | 2.2e3              |
| (q) values read from shifted key columns | 4.3e3         | 2.3e3              |
| (r) one head's absorb matrix wrong       | 2.2e2         | 1.9e2              |
| (s) latent keys read one column off      | 1.1e3         | 1.1e3              |
| (t) one head's project matrix wrong      | 2.2e3         | 1.3e3              |
| (u) one head's absorb matrix x1.01       | **0.067**     | **0.089**          |

GLM's Float row cannot see a 1% error in one head of one layer: (u) moves KL by
1.80e-6 at worst, where the card's legitimate worst in that class is 1.38e-5,
and `latent_attention_planted_bugs_fail_the_gate_on_the_cpu` holds that bug
instead, on `synthetic-mla`, at 2.5 times its bound. The row without coopmat
(`FloatNoCoopmat`: KL 1.8e-6, mean 2.4e-7) is another matter. (u)'s figures,
1.80e-6 and a mean of 2.32e-7, lie on its bounds (1.0003 and 0.97 times), which
is too close to call a catch, although the card's own worst without coopmat on
this prompt is 2.43e-7. That class was not run with the bug planted. Once the
emulated reference decides in place of a fixed row
([tolerance-by-data-type](../../plan/tolerance-by-data-type.md), S9), such a
small error may become visible in the Float row too.

**The synthetic MoE**, against its own row (`synthetic-moe`, set the same day
from forced-routing runs; [The table](../gpu-tolerance.md#the-table) has it),
measured the same day on the same machine and drivers
(`planted_bugs_fail_the_gate_on_the_cpu` and `gpu_planted_router_bias`,
configuration `gpu`). The model takes no batched prefill, so only its decode
rows are scored on logits; its routing is compared at every position. Cells are
the worst steady KL over its bound (mean KL in brackets), CPU reference /
`Vulkan0` / `Vulkan1`:

| Bug                                                       | Synthetic MoE Float                                                                                                             |
| --------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------- |
| clean control (passes)                                    | 0 / 0.22 (0.49) / 0.22 (0.49); on both GPUs one selection of the long prompt's 422 differs, at a 2.14e-4 margin                 |
| (i) router ignores its bias                               | caught on the routing alone: 42 of 86, 70 of 130 and 216 of 422 selections differ, at margins up to 0.37; KL as the clean run's |
| (d) every value of `blk.1.ffn_down_exps` x1.01            | **missed** on the CPU: 0.35 (mean 0.77); over the mean bound on both GPUs: 0.36 (mean 1.36)                                     |
| (e) `ffn_gate_exps` and `ffn_up_exps` swapped, each layer | caught: 1.35e4 / 1.35e4 / 1.35e4                                                                                                |

- **(i) is caught by the routing comparison and by nothing else.** Forced along
  the reference's selections, the model with its bias zeroed computes the clean
  model's function: on the CPU its logits are the clean run's bit for bit (KL
  0), on the GPUs they are the clean GPU run's. What differs is what its routers
  would select, at half the selections and at reference margins a thousand times
  the near tie, on the CPU and on both GPUs. The test's "the bug reached decode"
  check therefore reads a run's own selections along with its logit rows. This
  is the ERNIE 4.5 MoE router-bias case
  ([`adding-an-architecture.md`](../../models/adding-an-architecture.md#7-verify-against-the-oracle))
  as a planted weight bug; a backend whose selection kernel ignored the bias
  would show the same way, since the readback runs that kernel.
- **(d) in the routed experts is a recorded miss.** A 1% scale of one layer's
  whole down bank leaves the shared expert beside it unscaled; on the CPU, where
  the clean distance is 0, it measures 0.35 of the KL bound and 0.77 of the mean
  bound. On the GPUs the device's own distance adds to it and the mean goes over
  (1.36); nothing is asserted either way.
- **(e) also moves the routing**: with layer 0's experts wrong, layer 1's router
  sees another hidden state and selects otherwise at 117 of the long prompt's
  422 selections on the CPU, every one over the near tie, and at 118 on each
  GPU, 117 of them over it (margins up to 1.14). A routing failure beside a
  logit failure is a consequence; a routing failure alone, as in (i), is a
  router.

**Why the routing is forced: a router near tie** (2026-11-23, both GPUs).
Before, the same clean run was only forced along the reference's tokens, and
landed outside the synthetic f32 llama's row it then borrowed: worst KL at most
1.03e-4 on prompts 0 and 1, and on prompt 2 2.87e-3 at position 179, the first
decode row after the 180-token prompt. The outlier does not follow the end of
the prompt (ended at 100, 150, 170, 178 or 179 tokens, position 179 still
measures 2.87e-3, on the replayed and the static decode alike), and scoring the
earlier rows shows where it comes from: position 107 measures 0.371, and
positions 110, 137, 138, 143 and 173 are raised with it. At position 107 the CPU
reference's layer-0 router separates its second and third expert by 2.14e-4 of
selection probability, the smallest margin of the 422 router calls of the
sequence (median 6.3e-2), and flipping that one pick in the CPU reference
reproduces the GPU's profile. The readback now shows it directly
(`INFR_TOL_OWN_ROUTING=1`, which leaves the GPU on its own routers as before):
both GPUs select another expert at position 107, layer 0, at that 2.14e-4
margin, and then at position 107, layer 1, at a margin of 9.8e-2, because layer
1's router now sees a different hidden state. That second difference is what an
unforced comparison cannot tell from a bug. Forced along the reference's routing
the same runs measure a worst KL of 6.3e-5 on prompt 2 and 1.03e-4 over all
three, and the one difference left is the near tie itself.

**The same on a real model, ERNIE-4.5-21B-A3B Q4_K_M** (`measure_gpu_tolerance`,
key `ernie-21b-moe`, the three prompts, native lanes, the same day; a
measurement: the model has no row and no gate test). Unlike the synthetic model
it has quantized expert banks and takes the batched prefill, so its prefill rows
are scored and, in the shipped configurations, the supplied selections go
through the batched expert GEMMs. Each cell is the worst KL from position 2 on /
in the first two positions, then how many of the run's 8802 own selections
differ from the reference's and the widest margin among them (in selection
score; a uniform share among the model's 64 experts is 1.6e-2):

| Device, configurations                                       | Routing forced                              | Routing not forced (`INFR_TOL_OWN_ROUTING`) |
| ------------------------------------------------------------ | ------------------------------------------- | ------------------------------------------- |
| `Vulkan0`, `gpu-float`, `gpu-float-ub32`, `gpu-float-static` | 6.1e-6 / 1.1e-6; 12 to 18 differ (2.7e-5)   | 6.8e-3 / 1.1e-6; 56 to 61 differ (4.6e-3)   |
| `Vulkan0`, `gpu`, `gpu-ub32`                                 | 3.6e-3 / 1.2e-3; 242 to 247 differ (1.7e-3) | 1.4e-2 / 5.3e-3; 417 to 429 differ (6.5e-3) |
| `Vulkan1`, `gpu-float`, `gpu-float-ub32`, `gpu-float-static` | 3.8e-6 / 1.5e-7; 8 to 13 differ (1.1e-5)    | not run                                     |
| `Vulkan1`, `gpu`, `gpu-ub32`                                 | 1.3e-2 / 1.7e-3; 425 to 434 differ (3.2e-2) | not run                                     |

Forcing the routing takes the int8-free runs from 6.8e-3 to 6.1e-6, three orders
of magnitude: unforced, prompt 1's decode row at position 54 measures 6.83e-3
with four of that position's routers selecting otherwise (layers 14, 22, 23 and
24, margins up to 2.6e-4), and forced the same row's phase measures 2.4e-6 with
one selection of the prompt differing, at a margin of 3.8e-6. The int8 runs keep
their own activation quantization, and it reaches the routers through the hidden
state they are given
([MoE routing, int8 against float](findings.md#moe-routing-int8-against-float)
traces it): on the integrated GPU a selection differs at a margin of 3.2e-2,
twice a uniform share, so a routing near tie set from the int8 runs of this
model would hold almost nothing. What its rows should be is open
([`tolerance-gate-blind-spots`](../../backlog/tolerance-gate-blind-spots.md)).
The whole measurement took 64 s on `Vulkan0` and 343 s on `Vulkan1`.

The CPU demonstration (synthetic llama, CPU reference, against the clean model's
CPU reference, where the clean distance is exactly 0) catches every dense bug
but (d1): (a) 2.7e4, (b) 6.3e3, (c) on the logit deviation (KL 1.19x), (d) on
mean KL (1.43x), (e) 2.4e4, (f) 1.7e4, (g) 3.2e4; (d1) 0.003.

What it says, adding to the first measurement (Qwen3 alone, RX 7900 XTX on
Windows, scratch build) and agreeing with it everywhere it overlaps:

- **The Int8 rows catch gross bugs only.** (c), (d) and (d1) leave the int8
  run's distance where the clean run's is, on both GPUs; the Float runs catch
  (c) and (d). The new bugs, (g) and (h), are gross and caught in both classes.
  A bug living only inside an int8 kernel is the Float run's blind spot, covered
  by the op-level bounds (`kquant_linear_*_within_int8_bound` and
  `i8cm_kq_matches_its_decomposition`,
  [What int8 prefill activations cost](../../internals/int8-activations.md#what-int8-prefill-activations-cost)).
- **A sub-percent error in one weight block (d1) is invisible** to every row and
  on every path, the CPU reference's own included (0.003x on the synthetic
  model). Only a weight-level check (the dequant parity tests) covers it.
- **(d) on ERNIE F16 is caught on mean KL only** (worst KL 0.83x and 0.96x): the
  margin on that model is thin.
- **(e) gives NaN logits on the RX 7900 XTX and finite ones on the integrated
  GPU**, both classes (the first measurement also saw NaN): either way the gate
  fails, but the two devices handle the same overflow differently; not looked
  into.

**Committed red-path tests.** `tolerance_gate_goes_red_on_a_scaled_weight_cpu`
(normal test job, every system) runs the gate's evaluation on a synthetic llama
with `blk.1.ffn_down` scaled by 1.02, driven on the CPU reference against the
unmodified model's CPU reference, and asserts it fails naming KL (it trips KL,
mean KL, the deviation and the cosine, KL at 2.9x and mean KL at 4.7x its
bound), with the unmodified model against itself as the passing control.
`gpu_seam_tolerance_goes_red_on_a_scaled_weight` does the same on the Vulkan
seam. With (c) and with (f) planted, `gpu_seam_tolerance_qwen3` itself also
failed on the production decode path (run by hand).
