# GPU logits within tolerance of the CPU reference

The CPU backend gives the same bits on every system, tier, thread count and
prefill chunk height ([`internals/math.md`](../internals/math.md)), so it is the
one reference every GPU is held to. GPU kernels do not reproduce its bits, and
become tunable per device ([plan 10](../plan/10-tunable-kernels.md)), so the
check is a tolerance. This page says how the comparison is made, what it can and
cannot see, and where the tolerances came from. The values themselves live in
one place, `infr_llama::tolerance::table::TABLE`
(`crates/infr-llama/src/tolerance/table/table_rows.rs`, re-exported from
`crates/infr-llama/src/tolerance/table.rs`); this page does not repeat them.

## Topic docs

| Topic                                                                            | What it covers                                                                                                  |
| -------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------- |
| [`gpu-tolerance/precision-and-op-tap.md`](gpu-tolerance/precision-and-op-tap.md) | Precision report, emulated reference, op tap, int8 amplification, kernel inventory, and data-type offset report |
| [`gpu-tolerance/shadow-sweeps.md`](gpu-tolerance/shadow-sweeps.md)               | Device shadow sweeps and bring-up gate runs by machine and driver                                               |
| [`gpu-tolerance/reference-cache.md`](gpu-tolerance/reference-cache.md)           | On-disk CPU reference cache (`INFR_TOL_REFCACHE`) and directory model subjects                                  |
| [`gpu-tolerance/mutations.md`](gpu-tolerance/mutations.md)                       | Planted-bug mutation demonstrations (`--features mutations`)                                                    |
| [`gpu-tolerance/yarn-and-depth.md`](gpu-tolerance/yarn-and-depth.md)             | YaRN rope scaling gate, llama.cpp rope-scaling checks, and 16k/32k depth runs                                   |
| [`gpu-tolerance/findings.md`](gpu-tolerance/findings.md)                         | Device accumulate fits, f32/int8 prefill mixing, MoE routing, placement chunking, and per-kernel case notes     |
| [`../internals/int8-activations.md`](../internals/int8-activations.md)           | GPU int8 activation quantization (`quant_q8`, outlier split, two-code `-DLO`, and f16 subnormal scales)         |

## The comparison

**Teacher forcing.** The CPU reference backend (`kernels.cpu.reference`:
quantized weights decoded to f32 and dotted in f32, no int8 activations) runs a
prompt greedily for `N_DECODE` tokens. The backend under test is then fed the
very same token sequence, so the two never fork at a near tie, and both
backends' full-vocabulary logits are captured at every position
(`SeamModel::forced_logits`, `crates/infr-llama/src/seam/forced.rs`
`forced_run`):

- **Prefill rows**: one ordinary chunked batched prefill of the prompt, at the
  engine's `device.ubatch` (the tests run the default and `SMALL_UBATCH`, so the
  long prompt spans several chunks and the small-`m` GEMM tiers run). The LM
  head is added over every chunk row (`PrefillHead::All`) or each chunk's last
  row (`PrefillHead::LastOfChunk`) through `ForwardJob::prefill_logits`; it is
  `None` (no head, no buffer, no download) on every production call. That head
  is a vocabulary-wide GEMM production never runs, so prefill-row scores include
  its error; that it changes nothing else is a test
  (`gpu_seam_tolerance_prefill_head_leaves_decode_unchanged`: the decode rows,
  which read the KV the prefill wrote, are bit-identical with and without it).
- **Decode rows**: one per-token decode step per position, each a warm call on
  the same session that feeds exactly the one new token (checked: every cached
  token reused, one fed), so it reads KV written by the prefill and by every
  earlier decode step.

**Routed-expert (MoE) models are forced along the reference's routing too.** A
router picks each token's top experts, and at a near tie two backends
legitimately pick different ones; from there they compute different functions,
and every later row that attends to that position inherits the difference (the
synthetic MoE's case in [mutations.md](gpu-tolerance/mutations.md)). So a forced
run takes, at every position it feeds and in every router-selected layer, the
experts the CPU reference selected there, through `Op::MoeFfn`'s `expert_ids`
(the path DeepSeek V4's hash-routed layers take in production: the router still
runs and its probabilities still weight the experts, only the selection is
supplied). The logit rows then compare the two backends' arithmetic under one
routing. The reference run is left to its own routers, and
`ForcedLogits::routing` carries what they selected, with the score every expert
was ranked by.

**What the routers select is compared on its own.** Each forced graph also holds
an `Op::MoeRoute` per such layer, which reads back the selection the backend's
own router makes on the hidden state it has: the same router dispatch and the
same `moe_topk` selection its `Op::MoeFfn` lowering runs, with the selection
bias and group-limited routing, nothing run on the result. That is what the run
would have routed to had it been left alone, given the reference's routing up to
that layer. `tolerance::metrics::RouteScore` compares it with the reference's
selection as a set, at every position fed (prompt positions included, whether or
not their logits are scored) and every layer. Where the two differ, the margin
(`RouteFlip::margin`) is how far the reference's scores (selection probability
plus bias) would have to move for its router to select the run's set: over the
experts in exactly one of the two sets, its highest score among those only it
selected, less its lowest among those only the run selected. For one expert
swapped for another that is the gap between the two; a run that drops the
reference's clear first choice is not excused by a near tie further down the
ranking, and one that selects an expert of a group the reference masked out is
at an infinite margin. Whether two selections differ is read off the ids alone.
A readback that is not a selection (an expert named twice, as a top-k that did
not mask its pick or a buffer nothing wrote would give, or an id past the
experts) is an error of the run, not a result. A difference at a margin over the
row's `route_near_tie` fails the gate, the routing counterpart of the top-1 near
tie, and over a case at least `MIN_TOP1_SCORED` of the reference's selections
must clear that margin or the check is vacuous. Hash-routed layers have no
router selection and are left as they are.

Two checks hold the mechanism itself. On the CPU, in the normal test job
(`forced_run_reads_back_and_takes_a_routing_on_the_cpu`): a run forced along its
own selections is the same run bit for bit, and with one selection replaced
every earlier row keeps its bits, that position's row changes, and the router
there still reports the selection it would have made. On a GPU
(`gpu_seam_tolerance_own_routing_is_the_selection_it_runs`): a run left on its
own routers and the same run forced along the selections it read back give the
same logits bit for bit, on the replayed and the static decode, so the readback
is the selection `Op::MoeFfn` makes; with one selection replaced the bits
change. Nothing of this exists outside a forced run: `Op::MoeRoute` is emitted
only when `generate_dense_backend_bound` is handed a `RouteTap`, which only
`seam::forced_run` does. The CPU's router code is now shared between the two
ops, and neither the op-hash suite's existing `MoeFfn` hashes nor the CPU MoE
goldens (`cpu_golden_ernie4_5_moe`, `cpu_golden_qwen3moe`) moved.

**What the decode side does not exercise.** Where the backend replays, each
forced step builds, records and executes a fresh replay plan once: the
record-once-replay-many mechanism (one recording replayed with advancing
parameters) and the chained decode (`decode_chain`, several steps per submit,
the production greedy path) are never run by a forced run, because forcing needs
every step's logits and the chain does not read them back. They are held to the
per-token path by a comparison of their own, which every gate case runs as well
("The greedy check" below). The static per-token path (`kernels.vulkan.replay`
off, which production takes for some model families and quantized-KV
configurations) is gated: every model runs a `gpu-float-static` configuration. A
decode the replay could serve takes the replay's own lowering when it runs on
the static path, with its position set from the host. Its bits are then the
replayed decode's (`gpu_seam_tolerance_static_decode_is_the_replayed_bits`), so
a paged MoE model, which never replays, decodes what the resident one does
(`gpu_seam_tolerance_paged_experts_are_the_resident_bits`). The static builds
serve the graphs `graph_decode_refusal` refuses
(`crates/infr-vulkan/src/adapter/eligibility.rs`) and all of prefill.

The driver is held to the reference's own row identity in
`forced_run_reproduces_the_cpu_reference_on_every_path` (normal test job, no GPU
or model): another chunk height, and decode rows against prefill rows at the
same positions, bit for bit. Writing the prefill chunks' logits in the wrong
order fails it.

**Metrics per position** (`crates/infr-llama/src/tolerance/metrics.rs`), in f64
from the two f32 rows, on `infr_core::math` (the workspace takes no math from
the platform library):

| Metric         | Definition                                                                                                                                                                                                                 | Why                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         |
| -------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| KL             | KL(reference ‖ test) over the full vocabulary                                                                                                                                                                              | The primary metric: the expected extra log-loss, shift-invariant. Computed as `ln(1 + E_p[expm1(e - c)]) - E_p[e - c]` with `e = t - r`, so two rows a rounding apart score their real distance; a reference token far down the row (its `e - c` too large to exponentiate, or its f32 probability underflowed) enters the normalizer as `e^(t - lse_r - c)`, so promoting one is charged what it costs; only a term itself beyond f32's range scores infinite                              |
| top-k cosine   | cosine of the two rows' probability vectors over the union of both rows' top sets (0.99 of the mass or 64 tokens each), plus one component for the mass outside it                                                         | Secondary, never the sole detector of a class of bug: sees mass moved within or out of the top tokens even when the reference's top set is one token, but only means something when the union holds most of the mass (on a high-entropy row the rest component dominates: two rows flat over different 1000-token sets of 32000 score 0.99993 at KL 30). A whole-vocabulary logit cosine cannot separate a match from a mismatch ([`vocab-cosine-tests`](../backlog/vocab-cosine-tests.md)) |
| logit dev      | the largest difference after centring each row on its mean, over the reference row's range (max − min)                                                                                                                     | Shift-invariant; the mean does not move with the top logits, so one wrong top logit counts once                                                                                                                                                                                                                                                                                                                                                                                             |
| top-1          | the argmax agrees, counted only where the reference's top-2 margin exceeds the row's near-tie threshold                                                                                                                    | A greedy flip that is not a tie. Near ties left out are reported, and each of the prefill and decode phases must score at least `MIN_TOP1_SCORED` positions over a case                                                                                                                                                                                                                                                                                                                     |
| ref top-1 rank | how many tokens the test row ranks above the reference's choice                                                                                                                                                            | Separates "second by a hair" from "lost"                                                                                                                                                                                                                                                                                                                                                                                                                                                    |
| routing        | MoE only, per (position, layer) and not per row: the run's own router selects the reference's set of experts, counted only where the reference's margin between the experts in question exceeds the row's routing near tie | The logit rows are forced along the reference's routing and cannot see a router that selects wrongly; this is what does                                                                                                                                                                                                                                                                                                                                                                     |

Each is aggregated per run (one prompt, one configuration, one phase) as the
worst position, with where it was, and the mean. A NaN or infinite logit is an
immediate failure naming the position.

**The first rows are their own phase.** The first `FIRST_ROWS` positions carry a
model's largest activations, and every quantized path misses them by the most
(Qwen3-0.6B's, gemma-3's and LFM3's worst int8 KL is at position 0 or 1). Scored
together with the rest, that row would set every position's bound. Each table
row therefore has a `first` bound for them and a `steady` bound for every later
position, prefill and decode alike.

Probes (unit tests): the old top-k cosine was exactly 1 when the reference's top
token held 0.99 of the mass, whatever the test row did (SmolLM3's production-CPU
position-0 row: KL 4.88, cosine 1.000000); the new one gives 0.016 on that row
and below 0.5 on the constructed probe. A tail that takes half the mass from a
one-token top set now gives a cosine under 0.9 (was 1). A test row promoting a
reference token from far down the row (`[0, -d, -5, -6]` against
`[0, 5, -5, -6]`) scored KL 0 for `d` from 104 on and infinity for `d` from 80
to 103, against a true 4.9976 (mpmath); it now scores that value to six digits
across the range, and a token at -100 moved to -15 scores its true 3.03e-7
instead of infinity.

**The top-set cosine on high-entropy rows** (the table's top-k cosine row):
`1 - cos` grows with the square of the leaked mass. KL gates the same rows, so
nothing passes on the cosine alone. A Bhattacharyya coefficient (`Σ √(p q)`)
would have the right shape; not changed now, because it means re-deriving the
table.

## The three-way comparison: which CPU mode is the reference

Measured 2026-11-18 on the RX 7900 XTX (`Vulkan0`, native lanes, tuning rows
on), the three `PROMPTS` (12 to 185 tokens) and `N_DECODE` forced decode steps,
by `measure_gpu_tolerance`. Each cell is the worst KL at any position (that
position) / the worst KL from position 2 on / the mean KL from position 2 on.
"GPU int8" is the shipped default; "GPU float" turns every int8-activation
kernel off (`vulkan_float` in `infr_llama::tolerance::gate`).

| Model                 | CPU prod vs ref                | GPU int8 vs ref                | GPU float vs ref               | GPU int8 vs CPU prod     |
| --------------------- | ------------------------------ | ------------------------------ | ------------------------------ | ------------------------ |
| Qwen3-0.6B Q4_K_M     | 7.7e-2 (0) / 6.1e-2 / 8.2e-3   | 3.5e-2 (0) / 1.5e-2 / 1.7e-3   | 3.6e-5 (155) / 3.6e-5 / 2.6e-6 | 6.9e-2 / 6.9e-2 / 9.3e-3 |
| Qwen3-1.7B Q4_K_M     | 1.4e-1 (203) / 1.4e-1 / 7.3e-3 | 3.3e-2 (101) / 3.3e-2 / 1.5e-3 | not run                        | 1.7e-1 / 1.7e-1 / 9.0e-3 |
| gemma-3-1b Q4_K_M     | 1.88 (0) / 1.35 / 3.5e-2       | 0.33 (0) / 2.6e-2 / 2.3e-3     | 3.2e-3 (40) / 3.2e-3 / 4.4e-5  | 1.97 / 1.97 / 3.8e-2     |
| Qwen3.5-0.8B Q4_K_M   | 6.8e-2 (0) / 3.4e-2 / 2.8e-3   | 7.1e-3 (7) / 7.1e-3 / 6.5e-4   | 9.9e-6 (0) / 5.3e-6 / 7.7e-7   | 6.3e-2 / 5.6e-2 / 3.3e-3 |
| LFM3-1.7B Q4_K_M      | 0.10 (0) / 4.5e-2 / 4.1e-3     | 2.9e-2 (0) / 2.4e-2 / 1.3e-3   | 1.5e-4 (0) / 2.8e-5 / 2.1e-6   | 0.12 / 0.12 / 4.8e-3     |
| ERNIE-4.5-0.3B Q4_K_M | 0.84 (0) / 0.22 / 1.2e-2       | 2.4e-2 (50) / 2.4e-2 / 2.2e-3  | 5.9e-5 (0) / 1.8e-5 / 3.3e-6   | 0.70 / 0.17 / 1.4e-2     |
| Llama-3.2-1B Q4_K_M   | 7.2e-2 (8) / 7.2e-2 / 3.1e-3   | 1.3e-2 (14) / 1.3e-2 / 5.4e-4  | not run                        | 0.13 / 0.13 / 3.6e-3     |
| Qwen2.5-0.5B Q4_K_M   | 0.10 (0) / 1.6e-2 / 1.9e-3     | 1.8e-3 (0) / 1.3e-3 / 1.9e-4   | not run                        | 0.12 / 1.8e-2 / 2.1e-3   |
| SmolLM3-3B Q4_K_M     | 4.88 (0) / 2.0e-2 / 2.7e-3     | 8.2e-3 (0) / 7.0e-3 / 6.7e-4   | not run                        | 7.93 / 2.9e-2 / 3.2e-3   |

(The F16 and synthetic f32/f16 models have no quantized `Linear`, so the two CPU
modes are the same bits there and the GPU has no int8 path to take.)

What it says:

- **The CPU reference is the right reference.** From position 2 on, the shipped
  int8 GPU is 2 to 50 times closer to the reference (worst KL) than the
  production CPU is, and its distance to the production CPU is about the
  production CPU's own distance to the reference: the two int8 paths quantize
  different values at different points, and their errors add. Scoring a GPU
  against the production CPU would charge it with the CPU's error.
- **The production CPU's first-token row was wrong on SmolLM3-3B** (KL 1.9 to
  4.9 at position 0 on every prompt, at most 2e-2 after it), and the production
  CPU is far off away from position 0 on gemma-3 (1.35 at position 13) and ERNIE
  (0.22). The int8 GPU is within 8e-3 on SmolLM3's same rows. The first-token
  row was fixed 2026-11-18 (commit `18d5f2bf`, the outlier split in
  `quantize_q8`); `internals/cpu-activations.md` has the per-position breakdown,
  before and after.
- **The GPU's int8 distance is its own quantization, not a bug.** Turning the
  int8 kernels off brings the quantized models to 5e-6 to 4e-5 worst KL from
  position 2 on (gemma-3 3e-3): the same kernels' float arithmetic.
- **Sensitivity is per model**: gemma-3-1b is about a hundred times more
  sensitive than the Qwen models; the table has rows per model.

## Path classes

`tolerance::table::PathClass`, each with its own rows:

- **Float**: f32/f16 weights, or quantized weights with every int8-activation
  kernel off (`vulkan_float`: `i8_dot` gates every packed-int8 dot kernel,
  including the non-coopmat `mmq` tier that wave64 and devices without
  cooperative matrices take; `gemm_i8cm_kq.enabled`, `mmq`, `mrow` and
  `mmv_mw.decode_int8` pinned off for every format name the rest), f16 KV cache.
  That the class is int8-free is a test
  (`gpu_seam_tolerance_float_runs_build_no_int8_kernel`: the Float run builds no
  int8-activation kernel, the shipped run on the same model does; on a device
  whose shipped run is int8-free as well, the two build the same kernels).
- **FloatNoCoopmat**: the Float configuration with the whole cooperative-matrix
  tier off as well (`vulkan_float_nocoopmat`: `kernels.vulkan.coopmat`, what
  `INFR_COOPMAT=0` sets), so the batched prefill's GEMMs take f32 operands on
  every device. Only gemma-3 has a row here, because only gemma-3's Float row is
  dominated by the f16 operands of the cooperative-matrix prefill GEMMs
  (`native_gemm_warp_*`); this class is its fine check of what still runs. With
  the tier off and `gemm.kq_fma` at its default (`false`), the kernels that
  serve those GEMMs are not built either (`splitk_reduce` and `store_f16`, on
  the RX 7900 XTX under RADV), so on a device with the tier they, like the
  GEMMs, are scored only under the Float row; with `gemm.kq_fma` set, its
  split-K path builds plain `splitk_reduce` as well. That the class runs none of
  them is a test (`gpu_seam_tolerance_nocoopmat_runs_build_no_coopmat_gemm`:
  such a run builds no `gemm_warp` kernel, and the Float run on the same model
  does wherever the device has the tier). On a device without the tier, and with
  wave64 forced, the Float configurations build the same kernels as these, and
  are held to the Float row all the same.
- **Int8**: quantized weights through the int8-activation kernels, the shipped
  default. Dominated by the activation quantization. Where `gemv.kq_fma` is on
  (the default where the driver does not report the packed int8 dot as
  accelerated; its choice does not look at cooperative matrices), the Q4_K/Q6_K
  decode Linears take f32 activations instead (the fp32 K-quant GEMVs); where
  `gemm.kq_fma` is set as well on a device without cooperative matrices, so do
  the prefill Linears `native_gemm_kq_fma` covers (the fp32 quantized-weight
  prefill GEMM: Q4_K/Q6_K, and Q4_0/Q5_0/Q8_0/Q4_1/Q5_1/IQ4_NL). The rest stay
  int8: see
  [Mixing f32 and int8 prefill Linears](gpu-tolerance/findings.md#mixing-f32-and-int8-prefill-linears).
  A device with no packed int8 dot (or with `INFR_I8_DOT=0`) takes no int8 arm
  outside the cooperative-matrix tier. Its shipped run is still not the Float
  run kernel for kernel: the Float configuration also sets `mrow = false`, which
  turns off the f32 dequant multi-row GEMV (`native_mrow_*`, 2 to 8 rows) along
  with the int8 one, so a chunk in that row band runs other f32 kernels there.
- **KvQ8**: the Float configuration with a `q8_0` K and V cache, scored against
  the CPU reference running the same cache. The GPU quantizes the f16 RoPE
  output and the CPU its f32 value, so the two caches round to different codes:
  two orders above Float on Qwen3-0.6B.

Lane width and the tuning rows: forced wave64 drops the cooperative-matrix
tiers, so its prefill runs other kernels and its own distances; the tuning rows
change the RX 7900 XTX's native prefill and change nothing measured under wave64
(the wave64 rows-off combination was therefore not re-measured after the
first-row split).

## The greedy check

A forced run never replays one recording at advancing positions and never chains
several decode steps into one submit ("The comparison"). Until 2026-11-23 those
two paths, the production greedy decode, were held by exact hashes of generated
text and exact-token comparisons with the CPU, which a legitimate change of a
decode kernel's arithmetic breaks: `gpu_seam_golden_qwen3` failed for
`attn_split.decode_min_chunk` at 16 and for `gemv.kq_fma`, both inside the
tolerance (`docs/kernel-tuning/gemv.md`, `gemv.kq_fma`, and
`docs/kernel-tuning/attention.md`, `attn_split.decode_min_chunk`), and under
RADV it failed on the integrated GPU as blessed. Every `gate()` case now runs
this instead (`infr_llama::tolerance::greedy`,
`crates/infr-llama/src/tolerance/greedy.rs`), in each of its configurations that
holds a set of decode kernels of its own (`GREEDY_CONFIGS`: the shipped kernels,
the int8-free ones, the q8 KV cache's).

**The prompts** are the case's three plain-text ones and, for a real model, one
more rendered through the model's own chat template (`greedy::chat_prompt`), so
that the template's special tokens go through the device's embedding gather,
which the forced runs' prompts never feed. That prompt is in the greedy check
only: the forced rows are not scored on it, because the table's rows were not
measured with it.

**Three generations of each prompt, on one device and configuration**, each
asked for `GREEDY_STEPS` greedy tokens. That count is one more than a whole
number of chained submits at the shipped `spec.decode_chain`, so on a device
that chains the call ends with a single replayed step after its last chain: the
hand-off from a chain to one replay inside a call. It is a constant of its own;
the forced runs keep `N_DECODE`, which the rows were measured at.

- **chained**: `SeamModel::greedy_tail_vulkan` on the configuration as it is,
  which calls the function `generate_dense_vulkan` is
  (`generate_dense_vulkan_session`: the production placement, prefill and
  decode) and chains `spec.decode_chain` steps per submit, as far as the run's
  own backend allows (`Backend::max_decode_chain`). Where that backend allows no
  chain, as on an integrated GPU, it runs one replay per token, which is then
  the production decode.
- **replayed**: the same with `spec.decode_chain = 1`: one recording, replayed
  once per token with its position advancing.
- **stepped**: the teacher-forced driver left to its own argmax
  (`forced_logits`, no prefill head), which records a fresh plan for every step:
  the path every forced run scores against the table.

After each of the first two, one more per-token step on the same session returns
the logits after the last sampled token (`GreedyTail::row`). That step attends
over every KV row the generation wrote, so it is how the test reads what a chain
left behind, which the chain itself never hands back.

**What is asserted**, per prompt and configuration:

- **Each generation stops where the per-token path does.** The stepped driver
  does not stop itself, so its tokens say where a generation must: at its first
  end token, or at the length asked for. Each generation must have sampled
  exactly that many tokens and report a natural stop
  (`GreedyTail::natural_stop`) exactly when the last of them is an end token.
  One cut short and one that runs past its end token both fail.
- **Each generation ran the path it stands for.** Each made exactly one decode
  recording, unless the case says the backend refuses to replay its model's
  decode (`Case::decode_refusal`; the two latent-attention models, `Mla`: Vulkan
  has no record-once kernel for `Op::Mla`). Such a generation must have made no
  recording, and the backend must name that reason for the last graph it
  compiled (`GreedyTail::decode_refusal`), which the check reports as not
  exercised; another reason, or none, fails, and so does a recording, so that
  the expectation goes when the model replays. Such a model must chain nothing.
  The replayed one reports no token from a chained submit
  (`GenStats::n_chained`) and never reached a chain
  (`GenStats::decode_chain_allowed` unset); the chained one reports exactly the
  count its length and the chain imply, and a full-length one must hold both
  chained tokens and a token that is not, or the hand-off was not exercised. The
  chain is the shorter of `spec.decode_chain` and the bound the generation's own
  backend reported where the runner clamped it (`GreedyTail::chain_allowed`),
  not a fresh backend's: the Vulkan submit splitter tightens its cap as it
  measures forwards, and a backend that splits its decode allows a chain of 1.
  Where the run's backend allowed less than 2, no chained run is compared, and
  the check says so in what it did not exercise, naming the bound and the
  splitter's cap; where it allowed 2 or more and the count is wrong, the check
  fails. Whether a model chains is a property the test states of the case
  (`Case::chains`), as `Case::batched_prefill` is: the synthetic models are
  marked as not chaining (their token embedding is gathered on the host, so
  every step has host work before the next) and must then chain nothing. A case
  none of whose runs is in `GREEDY_CONFIGS` fails, instead of passing with
  nothing compared.
- **The three choose the same tokens, and each tail row is the stepped run's row
  at that position bit for bit.** One device compared with itself: no tolerance,
  no table row, and a tuning change that moves the arithmetic moves all three
  alike. This is the part that replaces what the hashes covered and the forced
  runs do not. A recurrent model's (qwen35's DeltaNet layers) chained generation
  that ended on an end token is the exception. The chain ran its remaining steps
  on the device past that stop, so the session declines the state it left and
  the step after it resumes from the snapshot at the prefill boundary, feeding
  the generation again (`GreedyTail::resumed_at_boundary`, only after a chained
  generation; any other reuse the step reports is still an error). That row
  reads nothing the generation left, so the check runs the same generation again
  with end tokens ignored (`sampling.ignore_eos`): it must make one decode
  recording (or be refused as above), take chained tokens, and sample the
  driver's tokens for its whole length, and its tail row is held to the driver's
  row there bit for bit. On the RX 7900 XTX, Ternary-Bonsai-2-2B's prompt 2
  stops so in every configuration and its prompt 1 with the KV cache in q8_0.
- **The production tokens are the reference's outside near ties.** The CPU
  reference is forced along the tokens the GPU chose, with the configuration's
  KV format, so both see the same context at every step. Wherever the
  reference's top-2 margin is above the row's steady near tie, the GPU's token
  must be the reference's top token (`tolerance::TokenScore`: the table's top-1
  rule, for a path that returns tokens and no logits), and over a configuration
  at least `MIN_TOP1_SCORED` steps must clear the margin. A routed-expert
  model's tokens are not held to the reference: left to its own routers a run
  legitimately parts from it at a router near tie ("Mutations", the synthetic
  MoE), which this rule cannot tell from a wrong token. Its three generations
  are still compared with each other.

**What it does not see:**

- **A chained step's logits.** The chain is seen through its tokens and through
  the one row after it. An error in the head or the argmax of a chained step
  that flips no token is invisible.
- **Fine bugs, through the tokens.** The token rule sees far less than the logit
  rows (the table below); the forced runs are what catch those.
- **A chain, on a device whose submit splitter arms.** Once the backend measures
  a forward that tightens its splitter (on a device that has never split, a
  forward past the splitter's danger threshold; on a slow-class device seeded to
  split prefill only, any tightening at all), that backend allows a chain of 1
  for the rest of its life, so the greedy check compares no chained decode in
  that run. On a device where it always arms during the generation, such as the
  NVIDIA MX550 on the gate's float configurations
  ([`mx550-float-forward`](../backlog/mx550-float-forward.md) in the backlog),
  chaining is never exercised; the verdict names that run among what it did not
  exercise. (Recorded 2026-11-30, when the check began taking the chain bound
  from the run's own backend.) Before, `device_chains` asked a fresh
  `VulkanBackend`, which has measured nothing and so allows an unbounded chain,
  while the run's backend had ratcheted its submit splitter cap
  (`observe_forward`) and allowed a chain of 1; on the NVIDIA MX550 the gate
  then failed with "took 0 of its 33 tokens from chained submits". A chain that
  ran before the cap tightened mid-generation is reported in that line, not
  judged. Also by design: the production generation now runs on every device,
  since only the run can say whether it chains, so on a device that does not
  chain the check makes one generation more per prompt and configuration than
  before.
- **Not exercised:** the chained sampler (`Op::Sample`, temperature above 0), a
  chain length other than the shipped `spec.decode_chain`, a chain or a replay
  on a KV format other than f16 and coupled q8_0, on a session continued from an
  earlier turn, and on any model without a gate case.
- **Windows.** Bit-for-bit agreement of a chain, a replay and a fresh recording
  was measured under RADV only.

**Measured 2026-11-23**, Linux 7.3.5-arch1-1, Mesa RADV 26.3.1, headless, no
environment knob but `INFR_DEV` (the `gpu_seam_tolerance_*` tests, with their
output). On every model, configuration and prompt below the generations stopped
at the same step, chose the same tokens and left bit-identical tail rows: on
`Vulkan0` (RX 7900 XTX) chained, replayed and stepped, every full-length
generation of a real model taking 32 of its 33 tokens from chained submits and
the last from one replay; on `Vulkan1` (the integrated GPU, which does not
chain) replayed and stepped. Each cell is the steps whose reference margin
clears the near tie, all of which chose the reference's token, then the widest
reference margin at which a token differed, in nats (0: the GPU's tokens are the
reference's own). A configuration generates over four prompts, 132 steps unless
a generation ends itself.

| Model, configuration (class)                | `Vulkan0`  | `Vulkan1` |
| ------------------------------------------- | ---------- | --------- |
| Qwen3-0.6B Q4_K_M, `gpu` (Int8)             | 93; 0.148  | 95; 0.106 |
| Qwen3-0.6B Q4_K_M, `gpu-float` (Float)      | 123; 0.009 | 125; 0    |
| Qwen3-0.6B Q4_K_M, `gpu-kv-q8-float` (KvQ8) | 95; 0.146  | 90; 0.030 |
| Qwen3.5-0.8B Q4_K_M, `gpu` (Int8)           | 96; 0      | 98; 0.026 |
| Qwen3.5-0.8B Q4_K_M, `gpu-float` (Float)    | 123; 0     | 123; 0    |
| gemma-3-1b Q4_K_M, `gpu` (Int8)             | 66; 0      | 69; 1.185 |
| gemma-3-1b Q4_K_M, `gpu-float` (Float)      | 105; 0.004 | 105; 0    |
| LFM3-1.7B Q4_K_M, `gpu` (Int8)              | 93; 0      | 93; 0     |
| LFM3-1.7B Q4_K_M, `gpu-float` (Float)       | 119; 0     | 119; 0    |
| LFM3-1.7B F16, `gpu` (Float)                | 116; 0     | 116; 0    |
| ERNIE-4.5-0.3B Q4_K_M, `gpu` (Int8)         | 75; 0.120  | 76; 0.120 |
| ERNIE-4.5-0.3B Q4_K_M, `gpu-float` (Float)  | 95; 0      | 95; 0     |
| ERNIE-4.5-0.3B F16, `gpu` (Float)           | 91; 0      | 91; 0     |

No model's row failed the token rule on the chat prompt. gemma-3's Int8 miss on
the integrated GPU is the near tie the row's margin was set from (prompt 2,
position 179, "The table"). Generations that end themselves, the same on both
GPUs: the chat prompt's on ERNIE (9 tokens on the Q4_K_M file, 8 on the F16 one)
and on gemma-3 (10), all from chained submits on `Vulkan0`; the others run the
full length. The synthetic models end on their end token on their shorter
prompts (57 steps counted on both GPUs for the f32 model, 57 and 50 for the f16
one, whose long prompt ends after 26 tokens on `Vulkan1` and runs the full
length on `Vulkan0`). The check takes 0.3 to 25.2 s of a model's case on
`Vulkan0` and up to 108.3 s on `Vulkan1` (LFM3 Q4_K_M).

**The motivating case, run the same day on `Vulkan0`** with the check as first
written (32-token generations, no chat prompt, no stop rule; not run again after
those were added): with
`INFR_TUNE=gemv.kq_fma=true,attn_split.decode_min_chunk=16`, the two values
`gpu_seam_golden_qwen3` failed for, every model's case passed, forced rows and
greedy check alike (the shipped runs then build the `native_gemv_kq_fma_*`
kernels). One test of the set failed under it,
`gpu_seam_tolerance_float_runs_build_no_int8_kernel`, at its own guard: with the
fp32 decode GEMVs forced, the shipped configuration builds no int8 kernel under
RADV, so the check reported that it could not fail
([`tolerance-gate-blind-spots`](../backlog/tolerance-gate-blind-spots.md)). It
now asserts there that the shipped and Float runs build the same kernels
instead.

**Shown to fail** (`--features mutations`, `tests/planted/greedy.rs`;
2026-11-23, Linux 7.3.5-arch1-1, Mesa RADV 26.3.1, headless, both GPUs;
Qwen3-0.6B Q4_K_M, `gpu` and `gpu-float`):

- **Bugs no forced run can carry.** With (j) or (k) planted ("Mutations") every
  forced run is the clean model's bit for bit, which each test asserts by
  digest, and the gate's rows pass. The greedy check passes on the clean model
  in the same test and must then fail on every prompt (the chat prompt included)
  and configuration, for the replayed generation and for the chained one (one
  replay per token where its backend allows no chain), each failure naming its
  generation:
  - **The token half** (`gpu_planted_replay_feeds_stale_token`, (j)): on the RX
    7900 XTX the chained generation parts from the per-token path at step 8, the
    first token of its second submit, and the replayed one at step 1; on the
    integrated GPU the replayed one at step 1. No failure of it may be the KV
    comparison's.
  - **The KV half** (`gpu_planted_replay_rewrites_last_row`, (k)): every
    generation samples the per-token path's tokens, so the test requires that no
    failure names a token, and the row one step later differs from the per-token
    path's at every token of the vocabulary or all but one. This is the
    comparison that reads what a chain left behind, failing on its own.
  - On 2026-11-30 both passed on the Intel Raptor Lake-U iGPU (Mesa 26.3.1 ANV),
    a device whose backend allows no chain, with the production generation run
    as one replay per token.
- **The stop and the chained count**, by throwaway edits on ERNIE-4.5-0.3B
  (`gpu_seam_tolerance_ernie`, `Vulkan0`; restored after). With the runner
  returning after its first chained submit, the chained generation fails as "8
  tokens and did not stop itself, where the per-token path is still generating
  after 33", and its chained count as 8 where the chain implies 32 of 33. With
  the chained generation told to ignore end tokens, it fails on the chat prompt
  as "33 tokens and did not stop itself, where the per-token path reaches its
  end token after 9".
- **What the token rule sees of a bug in the model**
  (`gpu_planted_greedy_tokens`): the planted copy generates on the GPU and its
  tokens are held to the clean copy's CPU reference. The verdicts are the same
  on both GPUs:

  | Bug                                     | Int8 (`gpu`)           | Float (`gpu-float`)    |
  | --------------------------------------- | ---------------------- | ---------------------- |
  | (c) RMSNorm epsilon x10                 | **missed**             | **missed**             |
  | (d) every block of one `ffn_down` x1.01 | **missed**             | **missed**             |
  | (e) gate and up swapped                 | caught, several tokens | caught, several tokens |
  | (f) one attention residual dropped      | caught, one token      | caught, one token      |
  | (g) rope pairs the wrong elements       | caught, several tokens | caught, several tokens |
  | (h) Q4_K nibbles swapped                | caught, one token      | caught, one token      |

  A cell counts the tokens past the near tie on the first prompt that fails,
  which is all the test prints; (f) in Int8 shows on the chat prompt alone. The
  test requires (e) and (g) in both classes and prints the rest. It also
  requires that no bug of the model makes a generation part from the per-token
  path: such a bug is in all three generations alike, so the bit-for-bit half
  says nothing about the model and everything about how its decode is driven.
  (a) and (b) are left out: their graphs opt out of the replayed decode, and the
  check then stops at the missing recording.

- **The rule itself** has a unit test in the normal job
  (`token_score_counts_other_choices_above_the_near_tie`).

### ERNIE-4.5-0.3B Q4_K_M's ocean prompt at a near tie

Recorded 2026-11-13, with the prefill logits below.

**ERNIE's ocean prompt is a near tie at Q4_K_M.**
`gpu_seam_matches_cpu_ernie4_5` (retired 2026-11-23;
`gpu_seam_tolerance_ernie_f16` holds the GPU's greedy tokens to the reference
only outside near ties) ran the ocean prompt on the F16 file (723955168 bytes)
because on Q4_K_M it failed on both GPUs: after "The ocean is a vast," the
f32-activation CPU oracle (`generate_cpu_reference`) picks " vast", while the
Vulkan decode and llama.cpp's CPU pick " dynamic". Prefill logits at that token
on the two GPUs, measured 2026-11-13 and not re-measured since:

| path                         | " dynamic" (11290) | " vast" (12791) | top-1 by |
| ---------------------------- | -----------------: | --------------: | -------- |
| Vulkan0 prefill (7900 XTX)   |           16.47949 |       16.536148 | 0.057    |
| Vulkan1 prefill (integrated) |          16.530031 |       16.559702 | 0.030    |

The reference backend's own value is not exposed (no reference-mode prefill). On
2026-11-13 infr's production CPU (int8) path also picked " dynamic", by 0.330
(16.520996 against 16.190592); the 2026-11-18 int8 activation split re-bless
changed its greedy decode text from "a vast, dynamic body of water" to "a vast,
vast body of saltwater" (the comment above `ERNIE4_5_GOLDEN` in
`crates/infr-llama/tests/cpu_backend/ernie.rs`); its prefill logits were not
re-measured. The docs on `SeamModel::generate_cpu_reference`,
`seam_vulkan_matches_cpu`, `CpuBackend::reference` and `generate_dense_cpu_mode`
say the int8 activation error can flip a near tie at Q4_K.
`gpu_seam_matches_cpu_ernie4_5_q4_k_m` (retired the same day;
`gpu_seam_tolerance_ernie_q4` covers it) covered the Q4_K_M kernels on a prompt
chosen for its margins instead. Its 9-token answer was clear by at least 1.46 on
every path, which also made it blind to a Vulkan rope base off by 1000x (the
32-token F16 case caught that one); it did catch a halved attention scale.
Neither red path has been shown again on `gpu_seam_tolerance_ernie_q4` or
`gpu_seam_tolerance_ernie_f16`.

### SmolLM3's France case at a near tie in llama.cpp

Recorded 2026-11-13, measured on a Windows box, CPU, on identical prompt ids
(llama.cpp's own 39-token render, which infr's now matches byte for byte): the
ocean case matched llama.cpp for all 32 tokens, and the France case for 7
(`The capital of France is Paris.`), where `llama-completion` continues
`Paris is a city known for …`. The 8th token is a near tie between end-of-turn
(128012) and ` Paris` (12366), and llama.cpp itself picks differently depending
on how it gets there (46 ids):

| llama.cpp path                       | 128012 |  12366 | margin               |
| ------------------------------------ | -----: | -----: | -------------------- |
| `llama-server` prefill (logprobs)    | −0.847 | −0.911 | end-of-turn by 0.064 |
| `llama-server` token-by-token decode | −0.970 | −0.818 | ` Paris` by 0.152    |

A logprob difference is a logit difference, so the margins compare directly.
Third place is ` It` (1102) in both rows, about 1 logit further down. Before the
2026-11-18 re-bless the golden was kept: the flip sits inside llama.cpp's own
prefill-versus-decode spread. infr's France text has started the same way as
llama.cpp's decode since the 2026-11-18 int8 activation split re-bless (the
comment above `SMOLLM3_GOLDEN` in
`crates/infr-llama/tests/cpu_backend/llama.rs`).

## The table

`TABLE` has one row per (model, class) the tests run, each with a `steady` and a
`first` bound; its doc comment carries the provenance and the margins: KL max
and mean times 2, the cosine's distance from 1 times 2, the logit deviation
times 1.5, the rank at twice the worst plus one, the near-tie margin at 1.5
times the widest legitimate top-1 miss (at least 0.25 nats in Float, 1 nat in
Int8 and KvQ8), each from the worst legitimate value over every device and
configuration measured. A routed-expert model's row is set from runs forced
along the reference's routing, and carries a routing near tie
(`Entry::route_near_tie`) at 1.5 times the widest reference margin at which a
legitimate run's own router selected other experts. The worst legitimate KL of a
row (from position 2 on) moves a long way between the paths measured — the RX
7900 XTX native, its wave64 path, its generic tuning (rows off) and the
integrated GPU: within about 4x for most rows, but 9x to 22x for gemma-3's Float
and Int8 rows and LFM3's Float and Int8 rows, and 83x for Qwen3.5's Float row
(whose integrated-GPU figure scores one prefill row per chunk); across the four
setups measured 2026-11-29, Qwen3-1.7B's Int8 row spreads 9.3x (the 7900 XTX
without coopmat against the Intel iGPU) and its Float row about 7x. A row's
bound is its worst path's, so it is loose for the paths far below that. The
margin of 2 on top is headroom for a device or driver not measured here, kept
small because the planted bugs sit only 3 to 4.5 times above the Float tolerance
(6.4x on KL and 9.2x on mean KL above the legitimate worst).

**Both sides of each gap, on Qwen3-0.6B** (from the first measurement, on
Windows; the committed demonstrations above agree with it), from position 2 on,
worst legitimate value / tolerance / smallest planted bug that crossed it:

| Class | KL max                       | mean KL                      | Verdict                                                                        |
| ----- | ---------------------------- | ---------------------------- | ------------------------------------------------------------------------------ |
| Float | 4.2e-5 / 8.5e-5 / 2.7e-4 (c) | 3.6e-6 / 7.3e-6 / 3.3e-5 (c) | A gap of 3x (KL) to 4.5x (mean) above the tolerance; (c) and (d) caught        |
| Int8  | 2.2e-2 / 4.5e-2 / 0.89 (f)   | 2.0e-3 / 4.1e-3 / 0.13 (f)   | Gross bugs only: (c) and (d) do not move the int8 distance off the clean run's |
| KvQ8  | 1.9e-2 / 3.9e-2 / not run    | 1.2e-3 / 2.5e-3 / not run    | No bug was planted with the q8 cache; by its distances it sees what Int8 sees  |

**gemma-3-1b's rows were re-set 2026-11-23** from `measure_gpu_tolerance` on
Linux 7.3.5-arch1-1, Mesa RADV 26.3.1, headless (no compositor running), on both
GPUs. At the prompts' own ends: every gemma configuration below, native lanes
and wave64 forced, tuning rows on and off (no tuning row matched RADV then, and
the two runs print the same values). With the prompt end moved by
`INFR_TOL_SPLIT` (prompt 0 ended after 4, 8 and 20 tokens; prompt 1 after 4, 5,
6, 8, 10, 12, 14, 16, 20, 24, 28, 40 and 50; prompt 2 after 4, 16, 64, 150, 170,
183 and 190): native lanes only, and `gpu`, `gpu-float`, `gpu-float-static`,
`gpu-float-nocoopmat` and `gpu-float-nocoopmat-static` only, so no `-ub32`
configuration. A moved prompt end is not a gate configuration. It counts as
legitimate for the two Float rows, because it is the same sequence on the same
kernels and gemma's distance at one position moves several-fold with it
([`tolerance-gate-blind-spots`](../backlog/tolerance-gate-blind-spots.md)). It
does not count for the Int8 row, whose other limits those runs break (below).

- **FloatNoCoopmat, the fine row** (`gpu-float-nocoopmat`, `-ub32`, `-static`).
  Both GPUs measure the same worst values to the digits given: KL 8.81e-4
  (prompt 1 ended after 12 tokens, position 13; 7.14e-4 at the prompt's own
  end), mean KL 5.7e-5, cosine 0.998998, logit deviation 7.4e-3, no top-1 miss
  and nothing ranked above the reference's choice. The integrated GPU's Float
  configurations and the RX 7900 XTX's with wave64 forced build the same kernels
  and measure the same KL. Every limit is the rule applied to those values, so
  the row is RADV-only: no Windows run of these configurations exists. The one
  older Windows figure that may be of this path, the integrated GPU's Float
  worst of 1.6e-3 as
  [`tolerance-gate-blind-spots`](../backlog/tolerance-gate-blind-spots.md)
  quotes it (no printed run behind it, the code of 2026-11-18, its path
  inferred), set nothing and would sit inside the KL bound. A Windows run
  outside the row is a finding to investigate, not a reason to widen it. The
  first rows measure far less (KL 2.1e-6) and take the steady bound.
- **Float, now a smoke row of the cooperative-matrix f16 prefill path**
  (`gpu-float`, `-ub32`, `-static`), labelled so in the code. On the RX 7900 XTX
  under RADV those configurations measure a worst KL of 1.03e-2 (prompt 1 ended
  after 6 tokens, position 13; 1.02e-2 at the prompt's own end), mean KL 8.1e-4
  (4.9e-4), cosine 0.98952, logit deviation 2.8e-2, at most one token ranked
  above the reference's choice and no top-1 miss at a reference margin over
  0.004 nats: the accuracy cost of those GEMMs' f16 operands
  ([`tolerance-gate-blind-spots`](../backlog/tolerance-gate-blind-spots.md)),
  above the Windows figure for the same path (3.2e-3), which set the row before.
  The row is the rule applied to the RADV values.
- **Int8, a smoke row as before, with a wider steady near tie.** At the prompts'
  own ends the widest top-1 miss from position 2 on is at a 1.185-nat reference
  margin (the integrated GPU, and the RX 7900 XTX with wave64 forced: prompt 2,
  position 179), and the margin is 1.5 times that. The first rows' margin is as
  it was (their widest miss here is at 1.08 nats, inside it). At the new margin
  the top-1 check counts 65 of the 216 prefill positions and 57 of the 96 decode
  positions of a `gpu` run, above `MIN_TOP1_SCORED`. No other limit of the row
  was changed, and two findings stand beside it
  ([`tolerance-gate-blind-spots`](../backlog/tolerance-gate-blind-spots.md)).
  Its margins at the prompts' own ends are thin on the integrated GPU: worst KL
  0.310 (prompt 1, position 13) against the 0.26 the row was set from on
  Windows, mean KL 1.65e-2 and logit deviation 0.115, which are 1.7, 1.63 and
  1.30 times under their bounds where the rule asks for 2, 2 and 1.5. And the
  row does not hold at moved prompt ends: with prompt 1 ended after 10 or 12
  tokens the RX 7900 XTX's int8 decode rows measure a worst KL of 0.62 and 0.70,
  a mean of 9.0e-2, a deviation of 0.165 and 0.192 and a top-1 miss at 1.349
  nats, and the integrated GPU's prefill mean reaches 3.46e-2 and 4.0e-2 with
  prompt 2 ended after 16 and 4 tokens. The older account still holds: the same
  runs on Windows gave 0.26 on the integrated GPU (0.87 in the first rows,
  cosine 0.86) and 2.6e-2 and 0.33 on the RX 7900 XTX natively, 0.11 and 0.57
  with wave64 forced, 1.2e-2 with the generic tuning, ten times apart between
  the two GPUs, unexplained.

**Both sides of each gap, on gemma-3-1b** (RADV, both GPUs, the committed
demonstrations above), worst legitimate value / tolerance / smallest planted bug
that crossed it, from position 2 on unless it says otherwise:

| Row                   | KL max                                                    | mean KL                      | Other limits a fine bug crossed                                                          | Verdict                                                                                                                 |
| --------------------- | --------------------------------------------------------- | ---------------------------- | ---------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------- |
| FloatNoCoopmat (fine) | 8.8e-4 / 1.8e-3 / 2.3e-3 (d)                              | 5.7e-5 / 1.2e-4 / 2.6e-3 (c) | first rows' mean KL 1.6e-6 / 1.2e-4 / 3.0e-4 (d); cosine 0.998998 / 0.9979 / 0.99686 (d) | (d) 1.26x over the KL bound and 2.5x over the first rows' mean; (c) 14x over the KL bound; (d1) missed                  |
| Float (smoke)         | 1.03e-2 / 2.1e-2 / 1.56 (f); (c) at 1.9e-2 does not cross | 8.1e-4 / 1.7e-3 / 1.9e-3 (c) | logit deviation 2.8e-2 / 4.2e-2 / 6.7e-2 (c)                                             | Gross bugs, and (c) thinly (1.15x on mean KL, 1.6x on the deviation); (d) missed. Catches nothing the fine row does not |
| Int8 (smoke)          | 0.31 / 0.52 / 1.46 (f)                                    | 1.7e-2 / 2.7e-2 / 0.30 (f)   | none                                                                                     | Gross bugs only, (f) the smallest at 2.8x; (c) crosses on the integrated GPU alone (0.70), a recorded miss              |

The Float figures are the RX 7900 XTX's, the Int8 ones the integrated GPU's (the
RX 7900 XTX's Int8 configuration prefills on the f16 GEMMs under RADV and
measures 2.3e-2 clean, with (f) at 1.56). The bug figures are from the prompts'
own ends, and so are the Int8 row's legitimate ones; the two Float rows'
legitimate figures include the moved ends.

**The synthetic MoE's row was set 2026-11-23**, the table's first routed-expert
row, from `measure_gpu_tolerance` on Linux 7.3.5-arch1-1, Mesa RADV 26.3.1,
headless, on both GPUs, every run forced along the reference's routing:
configurations `gpu` (replayed decode) and `gpu-float-static`, native lanes,
wave64 forced and tuning rows off at the prompts' own ends, and native lanes (on
`Vulkan0` also wave64 forced) with every prompt ended after 4 tokens
(`INFR_TOL_SPLIT=4`). The model takes no batched prefill, so a moved prompt end
changes no kernel and only scores more of the same decode rows (620 against
192); those count as legitimate. With native lanes both GPUs give the same
values to the digits given.

| Limit            | Worst legitimate value                                    | Tolerance | Smallest planted bug over it                                                      |
| ---------------- | --------------------------------------------------------- | --------- | --------------------------------------------------------------------------------- |
| KL max           | 2.31e-4 (prompt 2 ended after 4 tokens, position 90)      | 4.7e-4    | (e) at 1.35e4 times the bound; (d) does not cross (0.35 on the CPU)               |
| mean KL          | 1.52e-5 (prompt 2, its own end, wave64 forced, `Vulkan0`) | 3.1e-5    | (d) on the GPUs only, 1.36 times the bound, a recorded miss (0.77 on the CPU)     |
| top-k cosine     | 0.999750 (prompt 2 ended after 4 tokens)                  | 0.9995    | not looked at                                                                     |
| logit deviation  | 2.89e-3 (prompt 1)                                        | 4.4e-3    | not looked at                                                                     |
| top-1, rank      | no miss, nothing ranked above the reference's choice      | 0.25, 1   | not looked at                                                                     |
| routing near tie | one selection, at a margin of 2.14e-4 (prompt 2, 107/0)   | 3.3e-4    | (i): 42 of prompt 0's 86 selections, the narrowest of them at a margin of 1.06e-3 |

The cosine bound is the rule applied to the value as the log prints it, to six
places (twice its distance from 1 gives 0.99950), cut to four places as
gemma-3's rows are (0.997996 to 0.9979, 0.97904 to 0.9790).

That the model takes no batched prefill is a property the test states of the
case (`Case::batched_prefill` in `infr_llama::tolerance::gate`), not one read
off the run: a case so marked must produce no prefill row, and only then is the
vacuous count of scored prefill rows dropped; any other case that produces none
fails the gate by name (`Reference::check_prefill`).

Under the earlier comparison (tokens forced, routing not) the same clean runs
measured a worst KL of 2.87e-3 at the prompts' own ends and 0.371 with the
earlier rows scored, so no row could have been set that a wrong expert would not
also pass. The row is from RADV alone: Windows has run none of this. It is a toy
model with f32 experts: it runs the per-token expert kernels (`native_idm_f32`)
and never the batched expert GEMMs or an int8 path, which only a real MoE model
reaches (below, and
[`tolerance-gate-blind-spots`](../backlog/tolerance-gate-blind-spots.md)).

**Llama-3.2-1B-Instruct's and Qwen3-1.7B's rows were set 2026-11-29**, Float,
Int8 and KvQ8 for each (Qwen3-0.6B's set), from `measure_gpu_tolerance` at the
prompts' own ends, native lanes, tuning rows on, reference cache `on`, every
configuration of the three classes. On Windows, AMD proprietary driver 2.0.353,
`main` at `d12f8835`: `Vulkan0` RX 7900 XTX at its defaults and with
`INFR_NO_COOPMAT=1`, and `Vulkan1` the Ryzen 9950X3D's integrated GPU (RDNA2).
On Linux, Mesa ANV 26.3.1, at `5fe54a84`'s kernels (measured at `08465124`, the
same tree but for `docs/backlog.md`): the Intel Raptor Lake-U integrated GPU
(Xe-LP). Each row's comment in `TABLE` says which device and configuration set
each worst value. Two things stand beside them:

- **Qwen3-1.7B's Int8 steady KL bound is set by one run**, the RX 7900 XTX with
  `INFR_NO_COOPMAT=1` (one int8 code per activation on the non-coopmat tier,
  `gemm.mmq_lo` off there): a worst KL of 7.993e-2, where the integrated RDNA2
  GPU measures 6.33e-2, the RX 7900 XTX at its defaults 4.29e-2 and the Intel
  GPU 8.55e-3. The bound, 0.16, is loose for those.
- **Llama-3.2-1B's heads are 64 wide**, so `gpu-kv-turbo3v` runs on an f16 V
  cache by design (`kv_turbo_align_ok` in
  `crates/infr-llama/src/seam/kv_size.rs` wants whole 128-element groups) and
  measures exactly what `gpu` does on every device. That configuration is no
  gated class.

**Ternary-Bonsai-2-2B's rows were set 2026-12-06**, Float, Int8 and KvQ8, for
the `Q2_0` file of Prism's `prism.hadamard` contract on `qwen35`
(`crate::hadamard`), from `measure_gpu_tolerance` at the prompts' own ends,
native lanes, tuning rows on, every configuration of the three classes, on
Windows, AMD proprietary driver 2.0.353, `main` at `9dd0e102` with the transform
as `Op::Hadamard` (S2b of [`models/bonsai.md`](../models/bonsai.md)): `Vulkan0`
RX 7900 XTX at its defaults and with `INFR_NO_COOPMAT=1`, and `Vulkan1` the
integrated GPU (RDNA2). The measurement computes its CPU reference afresh and
does not read the reference cache. Each row's comment in `TABLE` names the
device and configuration behind each worst value. Its Float steady worst KL is
9.2e-6 (the RX 7900 XTX at its defaults, `gpu-float`) and its Int8 one 2.9e-3
(the same device, `gpu`, prompt 1), where the integrated GPU measures 1.2e-3.
The same runs with the transform as the dense `Op::Linear` it replaced measured
an Int8 worst of 1.7e-2 (the RX 7900 XTX with `INFR_NO_COOPMAT=1`) and 1.2e-2
(the integrated GPU), so the butterfly took most of the Int8 distance away on
those two. The gate (`gpu_seam_tolerance_bonsai2`) then passed on the RX 7900
XTX with the reference cache `refresh` and on the integrated GPU with it `on`.

One planted bug was run against the rows, on the RX 7900 XTX: the first entry of
every scaled sign vector negated in the GPU upload only (the runner's
`prism.hadamard` upload, on a backend not named `cpu`), so the CPU reference
stays right. Every configuration failed. The thinnest crossing was Int8's
prompt-0 prefill KL (3.66e-2 against 5.9e-3, 6.2x), with its decode KL at 0.152;
Float's prefill KL was 3.72e-2 against 1.9e-5 and KvQ8's 3.69e-2 against 1.5e-4.

Qwen3-1.7B has no planted-bug test of its own: it is the architecture of
Qwen3-0.6B, which `gpu_planted_qwen3` covers. `gpu_planted_llama32` is the llama
architecture's ("Mutations"), run on the Intel iGPU so far.

**Ternary-Bonsai-2-2B's `PQ2_0` row was set 2026-12-06** (`models/bonsai.md`
S3), Float alone, from `measure_gpu_tolerance` at the prompts' own ends, native
lanes, tuning rows on, on Windows with the AMD proprietary driver: `Vulkan0` the
RX 7900 XTX at its defaults and `Vulkan1` the integrated RDNA2 GPU. The RX 7900
XTX set every Float worst value (KL 7.731e-6, `gpu`, prompt 2, prefill); the
integrated GPU measured at most 2.6e-7. On **2026-12-10** (`7af834405`), after
`PQ2_0` gained the full int8 `dp4a` Vulkan tier
(`mmv_mw.decode_int8@pq2_0 = true`, `native_mmv_pq2_warp`, `native_mmv_mrow`,
`mmq`, `mmq_wide`, `i8cm`), `Int8` and `KvQ8` rows were added from
`measure_gpu_tolerance` with `INFR_TOL_REFCACHE=on` on Linux across `Vulkan0`
(Intel Xe1, Mesa 26.3.1 ANV) and `Vulkan1` (NVIDIA MX550, driver 620.85.02),
leaving the `Float` row untouched. Every measured digit matched
`Ternary-Bonsai-2-2B-Q2_0.gguf` (MX550 `gpu-ub32` decode prompt 2 KL `9.2740e-3`
at pos 183, mean `3.6126e-4`, cos `0.996907`, dev `7.7553e-3`, top1 32/32; Xe1
`gpu-ub32` KL `4.6388e-3`, `gpu` KL `4.2353e-4`; `KvQ8` worst KL `5.8430e-5` on
Xe1, mean `3.7337e-6` and dev `2.0087e-3` on MX550), giving `Int8`
`(1.9e-2, 7.3e-4, 0.9938, 1.2e-2, 1.00, 3)` and `KvQ8`
`(1.2e-4, 7.5e-6, 0.99996, 3.1e-3, 1.00, 1)`. `gpu_seam_tolerance_bonsai2_pq2_0`
now checks all six configurations (`gpu`, `gpu-ub32`, `gpu-float`,
`gpu-float-ub32`, `gpu-float-static`, `gpu-kv-q8-float`) plus the greedy check
and passed on both `Vulkan0` (Xe1) and `Vulkan1` (MX550). No planted bug was run
against this row. The `KvQ8` row's cosine bound was widened on 2026-12-26 to
`0.9999`, the `Q2_0` file's `KvQ8` value (owner's decision): the RX 9060 XT
(RDNA4) under RADV, a device the row had not been measured on, gave cosine
0.999948 at `25e1b4a2e` (`gpu-kv-q8-float`, prompt 2, prefill, position 115),
every other figure inside the row. Since `9bb80f5ae` this cell takes the hd256
flash attention (`attn_flash_own_bm16_hd256`) in place of `attn_kv`; whether
that or another change moved this position was not isolated. Per op the two are
equally accurate on a `q8_0` cache (relative L2 `2.13e-4` each against an f64
host at 180 rows of cache, the same card and commit).

Recorded 2026-12-09, when the `Q2_0` file's `gpu-ub32` prompt 2 decode was found
past its row on the NVIDIA MX550 (`gpu_seam_tolerance_bonsai2`):

**Diagnosis (MX550 & Xe1, 2026-12-09): not a kernel defect and not a top-1 near
tie (`top1 = 32/32`, `rank_max = 0`).** Position 183 of prompt 2 is an isolated
Int8 quantization cliff whose legitimate Int8 spread across summation orders and
chunk boundaries reaches `1.0371e-2` on `cpuprod` itself, above the `5.9000e-3`
/ `3.4000e-4` row; `mmv_q2_warp_and_mrow_parity` also passes on `Vulkan1` at
`80c15354` (worst `|Δ|/L1 = 4.85e-8`, host and m1-bit-exact across all modes).
All figures below are from `measure_gpu_tolerance` on a release build of
`80c15354` with `INFR_TOL_REFCACHE=on` on NVIDIA GeForce MX550 (`Vulkan1`,
driver 620.85.02) and Intel Xe1 (`Vulkan0`, Mesa 26.3.1 ANV):

- **All prompts on MX550 `gpu-ub32`**
  (`INFR_TOL_MODELS=bonsai2-2b INFR_TOL_ONLY=gpu-ub32`):
  - Prompt 0 (12 tokens): first `1.0026e-4`, prefill `9.4221e-5`, decode
    `8.7802e-5` (mean `2.3047e-5`).
  - Prompt 1 (34 tokens): first `1.6769e-4`, prefill `2.8661e-3`, decode
    `1.8974e-4` (mean `8.1021e-5`).
  - Prompt 2 (180 tokens): first `1.1724e-4`, prefill `8.0551e-4` (mean
    `1.1195e-4`), decode `9.2740e-3` at position 183 (mean `3.6126e-4`,
    `cos_min 0.996907`, `dev_max 7.7553e-3`, `top1 32/32`, `rank_max 0`).
    Per-position KL (`INFR_TOL_ROWS=1`) shows position 183 is isolated: pos 182
    `4.014e-6`, pos 183 `9.274e-3`, pos 184 `6.139e-11`.
- **CPU production (`cpuprod-ref`, prompt 2 decode):** `kl_max = 1.0371e-2` at
  the same position 183, `kl_mean = 4.1675e-4`, `cos_min = 0.996510`,
  `dev_max = 7.5432e-3`, `top1 = 32/32` — larger than MX550 `gpu-ub32` itself.
  MX550 `gpu-ub32` agrees closely with `cpuprod` (`gpu-ub32-cpuprod` decode
  `kl_max = 7.7915e-4` at pos 188, `kl_mean = 1.7762e-4`, `cos_min = 0.999553`).
- **Kernel and summation-order bisection (prompt 2 decode, same `80c15354`
  binary):**
  - MX550 `gpu-ub32` default (`native_gemm_mmq_q2_0` +
    `native_mmv_q2_warp_k16_nr1`): `9.2740e-3` at pos 183 (mean `3.6126e-4`; vs
    `cpuprod` `7.7915e-4`).
  - MX550 `gpu-ub32` `mmv_mw.q2_warp=k16_nr2` (same 16-lane reduction order):
    identical `9.2740e-3` at pos 183 (mean `3.6126e-4`).
  - MX550 `gpu-ub32` `mmv_mw.q2_warp=nr2` (same `native_mmv_q2_warp.comp`
    shader, 32-lane `subgroupAdd` instead of 16-lane `subgroupClusteredAdd`):
    `3.3874e-4` at pos 188 (mean `7.6006e-5`; vs `cpuprod` `1.0994e-2` at pos
    183).
  - MX550 `gpu-ub32` `mmv_mw.q2_warp=off` (`native_mmv_mrow_q2_0_m4`):
    `6.1093e-4` at pos 181 (mean `9.9100e-5`; vs `cpuprod` `9.4402e-3` at pos
    183).
  - MX550 `gpu-ub32` `gemm.mmq_lo=true` (two-code prefill): prefill `1.7056e-7`,
    decode `4.5345e-4` at pos 181 (mean `7.3483e-5`; vs `cpuprod` `7.4828e-3` at
    pos 183).
  - MX550 `gpu` (`submit.ubatch_rows = 1024`, unchunked — prompt 2's 179 tokens
    in one pass; `native_gemm_mmq_wide_q2_0_128x64` + `k16_nr1`): `4.1289e-3` at
    pos 183 (mean `1.8987e-4`; unchanged at `4.1289e-3` with
    `gemm.mmq_wide=off`, so chunking rather than the wide tile shifts the draw).
  - Intel Xe1 (`Vulkan0`, Mesa 26.3.1 ANV, `gemm.mmq_lo=true`,
    `mmv_mw.q2_warp=nr2`): `gpu` (`submit.ubatch_rows = 256`, unchunked — one
    pass) `4.2353e-4` at pos 181 (mean `7.1273e-5`, vs `cpuprod` `1.0373e-2` at
    pos 183); `gpu-ub32` `4.6388e-3` at pos 183 (mean `2.1254e-4`, vs `cpuprod`
    `1.3113e-3` at pos 181).

The same cell, later (`Q2_0`, `gpu-ub32` prompt 2 decode). The RX 7900 XTX under
RADV (Mesa 26.3.2) fails it too: KL 8.3623e-3 at position 183 (2026-12-22, run
at `d74f845f`, which is not on `main`: its landed form `02f1d7cce` has another
tree). Against the emulated reference, bound 1.0000e-2, both cards pass:
4.1856e-3 on the MX550 (`9471140f`) and 3.5490e-3 on the RX 7900 XTX (commit and
command not recorded). The owner decided on 2026-12-22 that the row is not
widened, that `nvidia-mx550-mmv-q2-warp` stays, and that the old row stops
binding on a card once that card is switched to the emulated gate
([`mx550-bonsai2-decode-bound`](../backlog/mx550-bonsai2-decode-bound.md)).

**Ternary-Bonsai-2-2B's `PTQ1_0` row was set 2026-12-06** (`models/bonsai.md`
S4), Float alone (no Vulkan int8 tier took `PTQ1_0` then; one has since
`beb3626cb`, and the `Int8` row is below), from the same runs on the same
devices. The checkpoint is ternary at group 128, so the `PTQ1_0` file holds the
`PQ2_0` file's weights: compared on 2026-12-06, every quantized tensor of the
two files decodes (the fork's `to_float`) to the same f32 bits and every f32
tensor is byte-identical. And the float kernels accumulate the decoded values
alike: the RX 7900 XTX gave the `PQ2_0` Float row's worst values to the last
digit (KL 7.731e-6, `gpu`, prompt 2, prefill) and the integrated GPU at most
2.6e-7 again, so the Float row matches `PQ2_0`'s.
`gpu_seam_tolerance_bonsai2_ptq1_0` passes on both GPUs, its greedy check
included (89 of 89 on the RX 7900 XTX after S2b's fix). No planted bug was run
against this row.

**Bonsai-1.7B's `Q1_0` row was set 2026-12-06** (`models/bonsai.md` S5), Float
alone (no Vulkan int8 tier took `Q1_0` then; one has since `80cec1c59`, and the
`Int8` row is below), from the same kind of runs on the same devices. The model
is `qwen3` with YaRN rope scaling in its file, which infr did not apply when the
row was measured: the CPU reference and the GPU runs both left it out, so the
row holds the GPU to infr's CPU and says nothing about the distance to
llama.cpp. infr applies it now, on the CPU reference and the GPU alike, and the
row stands unchanged with it. Re-measured 2026-12-07 (`measure_gpu_tolerance`
with YaRN applied, release build of `7aa9925e`, reference cache refreshed for
the model, RADV Mesa 26.3.1), the first run moved the worst
GPU-against-reference values over the Float configurations up about fourfold on
both GPUs. RX 7900 XTX: KL 1.5855e-5, mean 1.295e-6, cosine 0.999992, logit
deviation 1.0100e-3 (`gpu`, prompt 2, prefill), against the unapplied row's
source figures KL 3.543e-6 and deviation 4.54e-4 and its bounds KL 7.1e-6 and
deviation 6.9e-4, so `gpu_seam_tolerance_bonsai_q1_0` failed there. Raphael
iGPU: KL 1.2164e-6, mean 1.50e-7, logit deviation 2.279e-4 (`gpu`, prompt 2,
decode), from 3.2e-7 unapplied, inside the row. No top-1 miss and no rank above
0 on either device; the first rows measure at most KL 5.18e-7 (XTX). After the
flash prefill took YaRN's score scale (same command, reference cache `on`), the
XTX's worst is KL 4.1278e-6, mean 3.6657e-7, cosine 0.999995, logit deviation
4.1921e-4 (`gpu-ub32`, prompt 2, prefill; `gpu`'s own worst is KL 3.5577e-6,
deviation 3.5029e-4), no top-1 miss, no rank above 0. That removes most of the
XTX's rise, consistent with the non-flash route being its main cause there; a
residual above the unapplied figure (3.543e-6) remains. The iGPU never takes
flash, so this change cannot move it: its fourfold rise is unexplained. Both
gates pass: `gpu_seam_tolerance_bonsai_q1_0` on `Vulkan0` and on `Vulkan1`
(greedy check included), the row unchanged. Prism's qwen3 Bonsai-1.7B (`Q1_0`)
and Ternary-Bonsai-1.7B / 8B (`Q2_0_g64`), YaRN factor 4, load with YaRN
applied; no cached file was refused by the new rope checks.

The row's source figures: the RX 7900 XTX set every worst value (KL 3.543e-6,
`gpu`, prompt 2, prefill); the integrated GPU measured at most 3.2e-7. Before
YaRN applied, `gpu_seam_tolerance_bonsai_q1_0` passed on both GPUs, its greedy
check included (101 of 101 tokens the reference's). No planted bug was run
against this row.

**The `PTQ1_0` and `Q1_0` `Int8` rows were set 2026-12-27.** Until then the
files had a `Float` row alone, so `gpu` and `gpu-ub32`, which run int8 kernels,
were held to it and both gates failed. With an `Int8` row each, the gate makes
the five runs of a quantized model (`gpu`, `gpu-ub32`, `gpu-float`,
`gpu-float-ub32`, `gpu-float-static`). The figures are from
`measure_gpu_tolerance` on the production code of `dbc3dd9a1`, configurations
`gpu` and `gpu-ub32`, on eight card and driver pairs: the RX 7900 XTX and the
Ryzen 9950X3D's integrated GPU (RADV Mesa 26.3.3), the RX 9060 XT and a Raphael
iGPU (RADV Mesa 26.3.1), the RX 9060 XT and a Ryzen 5 7600 iGPU (AMD Windows
26.12.1), the MX550 (NVIDIA 620.85.02) and Intel Xe1 (ANV 26.3.1). Both rows
also have the figures of an Arc A750 (ANV 26.3.3), measured at a contributor's
fork commit based on `2da866610` (pull request #202), all within the worst
values below. Worst values, first rows (measured less, so they take the steady
bound) and then from position 2 on:

| Row      | Rows  | KL max    | mean KL   | top-k cosine | logit deviation | rank | widest miss |
| -------- | ----- | --------- | --------- | ------------ | --------------- | ---- | ----------- |
| `PTQ1_0` | first | 3.5232e-4 | 1.9635e-4 | 0.999696     | 4.3728e-3       | 0    | none        |
| `PTQ1_0` | rest  | 1.1644e-2 | 4.6488e-4 | 0.995990     | 9.8812e-3       | 1    | 0.072       |
| `Q1_0`   | first | 3.7220e-4 | 2.1277e-4 | 0.999817     | 4.5496e-3       | 0    | none        |
| `Q1_0`   | rest  | 2.6233e-3 | 2.3107e-4 | 0.997719     | 1.0146e-2       | 1    | 0.057       |

The comments on the rows in `TABLE` name the card, configuration and position of
each. Every steady bound is the rule's product cut to two figures (more for a
cosine near 1) toward the tight side, so none is looser than the rule. The first
rows take the steady bounds, looser than the rule applied to their own figures,
because the table holds a row's first `kl_max` to at least its steady one
(`well_formed`); the near tie is the 1-nat int8 floor. `PTQ1_0`'s worst steady
KL is at position 183 of prompt 2, the decode step at which the `Q2_0` file of
the same model lands outside its own tighter row on some cards
([`mx550-bonsai2-decode-bound`](../backlog/mx550-bonsai2-decode-bound.md)); this
row does not change that one.

With the rows, `gpu_seam_tolerance_bonsai2_ptq1_0` and
`gpu_seam_tolerance_bonsai_q1_0` pass on the RX 7900 XTX and the Ryzen 9950X3D's
integrated GPU (RADV Mesa 26.3.3, `INFR_TOL_REFCACHE=on`, 2026-12-27), and on
the RX 9060 XT and the Ryzen 5 7600's iGPU under AMD's Windows driver 26.12.1
(`b9a3bdf67`, 2026-12-28). On the RX 9060 XT under RADV the `Q1_0` gate is
expected to stay red: `gpu-float`, prompt 2, prefill measures KL 7.9793e-6 over
the `Float` row's 7.1e-6
([`rdna4-q1-float-row`](../backlog/rdna4-q1-float-row.md)).

Four bugs were planted against the two rows on the Ryzen 9950X3D's integrated
GPU (RADV, Mesa 26.3.3), configuration `gpu`, by a temporary test over the
planted demonstrations' machinery ("Mutations") that is not committed. Cells are
the worst steady KL over its bound, mean KL in brackets:

| Bug                                        | `PTQ1_0`                     | `Q1_0`                                  |
| ------------------------------------------ | ---------------------------- | --------------------------------------- |
| clean control (passes)                     | 0.12 (0.20)                  | 0.21 (0.39)                             |
| (b) mask drops the last visible key        | caught: 11 (35)              | caught: 2.5e3 (1.0e4)                   |
| (c) RMSNorm epsilon x10                    | caught: 2.7e2 (1.2e3)        | caught on the cosine alone: 0.84 (0.53) |
| (e) gate and up swapped                    | caught: 1.1e3 (8.8e3)        | caught: 5.6e3 (3.0e4)                   |
| (f) one layer's attention residual dropped | caught (layer 5): 36 (1.3e2) | caught (layer 14): 40 (58)              |

`Q1_0`'s (c) is the thin one: prompt 2's prefill cosine reads 0.995300 against
the row's 0.9955. No weight-scale bug ((d), (d1)) was planted.

For every row but Qwen3-0.6B's, gemma-3's, the synthetic MoE's,
Ternary-Bonsai-2-2B's (one planted bug, above) and the two `Int8` rows just
described, the gap is unmeasured: the tolerances are set from legitimate runs
only.

Recorded 2026-12-08, when `gpu_seam_tolerance_qwen3` missed its `gpu-float-ub32`
prompt 2 prefill row (KL 8.7249e-5 at position 155 over 8.5e-5) on the RX 7900
XTX under RADV:

**Diagnosis (XTX, 2026-12-08): not a split-K defect, the row sits on a noisy
position.** All figures are `measure_gpu_tolerance`, `gpu-float-ub32`, prompt 2,
prefill `kl_max` on Vulkan0 at `781e2119`:

- The split-K GEMM gets more accurate with more splits, as shorter f32 chains
  should: `matmul_native_splitk` against an f64 host reference (m=32, k=n=1024,
  f16 weights) has relative RMS error 3.2e-6 at 1 split down to 4.1e-7 at 8.
  Partials, reduce and accumulator are all f32 (`native_gemm_warp.comp`,
  `splitk_reduce.comp`); Q4_K/Q6_K at 2, 4 and 8 splits agree with 1 split to
  about 3e-6.
- Every plan that only changes the f32 summation order is an independent draw:
  `split_k.max_splits` 1, 2, 3, 4, 5, 6, 7, 12, 16, 32 give 2.5e-5 to 4.2e-5,
  `split_k.fixed_grid` 9 to 96 give 2.6e-5 to 6.5e-5, and the default 8 gives
  8.7249e-5. The compensated reduce wired for this tile gives 7.08e-5 at 8
  splits (2.28e-5 at 4) while moving the sums by about 1e-7, so it does not
  remove the spread.
- `INFR_FORCE_WAVE64=1` gives 7.24e-6 (mean 9.0e-7 against 3.97e-6) because
  RDNA3 cooperative matrices need a 32-wide subgroup: wave64 drops to the scalar
  f32 `native_q4k`/`native_q6k` GEMMs. The default coopmat tile rounds
  activations and dequantized weights to f16 before the multiply, and that
  rounding is the dominant error in every arm above.

**Bisect (XTX, 2026-12-08): the row passed earlier, and the step is in a
22-commit interval.** Measured on the XTX (Vulkan0, RADV, Mesa 26.3.1, kernel
7.3.7), the same row (`Qwen3-0.6B-Q4_K_M.gguf`, Float, `t(8.5e-5, ...)` in
`crates/infr-llama/src/tolerance/table.rs`; the 8.5e-5 bound entered with the
per-model table at 448eb90a, and the current `t(...)` form is present since
4c4ccb89, where it passes):

- It passes at 4c4ccb89 and 11b8a547 with KL worst 3.093270e-5 at position 56.
- It fails with the identical 8.724865e-5 at 14aa555d, 6c30b77c, e227b993,
  f30c3229, 60130101, b2c4feab, 007021d8, 60f0a777, f9e1a0d3 and cbc06bf3 (mean
  KL 3.966959e-6; against the emulated reference 3.544879e-5 at that position).
- The GPU output and the CPU reference are bit-identical across
  60130101..cbc06bf3, native math (f9e1a0d3) included, and the bound is
  unchanged.
- **The first bad commit is 8e0a650a** "fix(vulkan): compute RoPE angles without
  the built-ins" (bisect finished 2026-12-09). The row passes at 754ec2b1, the
  commit before it, with the good draw (3.093270e-5 at position 56), and fails
  at 8e0a650a with the bad one (8.724865e-5 at 155). The K-quant compensation
  commits (3fe01993, 754ec2b1) are cleared. 8e0a650a makes every RoPE angle
  bit-identical to the CPU's, so it moves the GPU closer to the reference in
  that op; the row's worst position moves because the f16 coopmat tile's operand
  rounding then falls differently, not because the RoPE is worse.
- **The f32 path passes on main** (`INFR_NO_COOPMAT=1`, XTX, at `3059bdf1`): KL
  worst 7.243988e-6 at position 159 (mean 9.05e-7), top-k cos 0.999995, logit
  dev 5.23e-4, against 8.724865e-5 with the coopmat tile. The coopmat cell at
  3def4aec agrees 150 of 150 on top-1 above a 0.25-nat margin (27 near ties left
  out). So the miss is the f16-operand class's spread, as the diagnosis above
  says, now shown on main and tied to one commit. The same mechanism tipped a
  near tie in EXL3 Qwen3's `gpu-ub32` prefill on the RX 9060 XT under AMD
  Windows, until plan 31 S7d-3 moved that prefill off the coopmat warp GEMM.
- **Resolution unchanged:** plan 23's S7 shadow gate (the f16-operand tier
  judged against the emulated reference). The row is not widened, and 8e0a650a
  is not reverted: it fixed a real RoPE error on Mesa ANV.
- Passing on `cbc06bf3`, same row: the RX 9060 XT (RADV) at 4.118115e-5 at
  position 155, and the Ryzen 5 7600 iGPU (RADV) at 7.243988e-6 at position 159.

**No ratchet.** A row may be loosened only by its owner, with the measurement
that needs it (device, driver, configuration, the run's printed values) and the
planted bugs above re-run against the new value, keeping a stated gap; never to
make a failing run pass without that evidence. A device that lands outside a row
is a finding first. The same rule is in `TABLE`'s doc comment.

## Running it

The evaluation is library code, `infr_llama::tolerance::gate` and `greedy`
(`crates/infr-llama/src/tolerance/`): the prompts, the configurations
(`GPU_CONFIGS`), which of them a model runs and against which class's row
(`runs_for`, read off the rows the table has for the model), the scoring, and
`gate::check`, which runs the forced comparison and then the greedy check. Two
things call `gate::check`: the tests below (through `gate::check_cached`, which
reads the CPU reference from a cache,
[reference-cache.md](gpu-tolerance/reference-cache.md)), and the command
`infr tune check` ("The command" further down). The test support code
(`tests/support/forced.rs`) keeps what only tests need: opening a case by key or
from a synthetic or planted file, the measurement, the watchdog and the skips.

The runs under test that `gate::check` and the greedy check score are asked of a
`gate::Device`, as is the KV context a deep case is sized by: `gate::Live` gives
the answers as they are needed, and `gate::check_on` takes another in its place.
Whoever makes the runs checks for room first, and those checks are not asked of
`gate::Device`. `gate::ask_on` asks one everything `check_on` may ask it, and
judges nothing ("In three steps" below).

The gate's tests are `gpu_seam_tolerance_*` in
`crates/infr-llama/tests/gpu_tolerance.rs`, ignored by default like every GPU
test:

```text
INFR_DEV=Vulkan0 cargo nextest run -p infr-llama --release --test gpu_tolerance \
  --run-ignored all --test-threads 1 --no-capture -E 'test(gpu_seam_tolerance)'
```

Every test ends as a pass, a fail or a printed `skip:` line, never a hang:

- it skips without its model (and fails instead where `INFR_TEST_REQUIRE_MODELS`
  requires models, below) or without a Vulkan device, and on an integrated GPU
  when free host memory is under `UNIFIED_RESIDENT_FACTOR` times the model plus
  a margin, the smaller of `UNIFIED_HOST_MARGIN` and the host's total memory
  over `UNIFIED_HOST_FRACTION` (`crates/infr-llama/tests/support/hostroom.rs`),
  and on a discrete GPU whose room, read on a backend opened for the reading, is
  short of a resident run's floor: the model's file bytes, the upload staging,
  `POST_KV_DEVICE_RESERVE` and `RESIDENT_LOAD_ALLOWANCE`
  (`crates/infr-llama/tests/support/placement_room.rs`, `resident_floor`);
- a watchdog (`GATE_TIMEOUT`, 20 minutes: about 4.5 times the slowest test
  measured, LFM3's 266 s on the integrated GPU) fails a case that runs too long,
  saying it is a hang. The bound is per `gate()` call, and some tests call it
  twice, so the worst case for the whole set is several hours, not 20 minutes;
  the watchdog ends the test process, so under plain `cargo test` (one process)
  the tests after it do not run;
- an integrated GPU scores the full prefill head like every other device. With
  every int8 kernel off that head is one vocabulary-wide dispatch of about 25 ms
  per chunk row there (3.26 s at the default 128-row chunk), and one submit of
  more than about 2 s is what Windows resets
  ([`internals/dispatch.md`](../internals/dispatch.md) sections 0c and 0d). The
  backend now cuts such a dispatch into ranges of its grid, each in a submit of
  its own and bit-identical to the whole (`submit.budget_ms`,
  `internals/dispatch.md`), so the head runs as it is. Until 2026-11-22 those
  runs scored the prefill on each chunk's last row only, under a submit cap of
  4: a harness workaround, removed with no table row changed.

Latent attention (`Op::Mla`) has two subjects: `glm47-flash-q2k` (GLM-4.7-Flash
`Q2_K` of `unsloth`, a `deepseek2` file, in `gpu_seam_tolerance_glm47_flash`)
and `synthetic-mla` (`tests/support/latent.rs`,
`gpu_seam_tolerance_synthetic_mla`), a `deepseek2` with GLM's latent widths and
`Q8_0` absorbed matrices, small in layers, embedding, experts and vocabulary,
for cards that cannot hold GLM. Its second layer routes, as GLM's later layers
do, because a `deepseek2` model takes the batched prefill only with a routed
layer whose expert banks have the batched kernels. Their rows are in `TABLE`
(2026-12-28, Mesa RADV; GLM's from the RX 9060 XT alone, since it does not fit
the integrated GPU), with the figures they were set from. `synthetic-mla` has no
Int8 row, so `runs_for` gives it the float runs, which score its prefill at both
chunk heights. Every routed-expert model without an Int8 row takes those runs,
`gpu-ub32` among them: `synthetic-moe`'s gate runs it, and so do
`gpu_seam_tolerance_own_routing_is_the_selection_it_runs` and the paged-experts
tests, which loop over its runs.

A case names the prompts it is emulated on (`gate::Case::emulated_prompts`).
`glm47-flash-q2k` has a fourth prompt of its own after the gate's three
(`forced::extra_prompts_of`) and is emulated on that one alone, since its
emulated CPU references are slow: emulating the gate's three would take an
estimated 4 to 5 hours cold, at about 36 emulated references a prompt (measured
2026-12-28 on a quiet machine: an emulated reference takes 37 to 42 s at 12
tokens, a plain one 56.6 s at 34 tokens and 326 s at 180). Every prompt, the
fourth included, is scored against the f32 rows and generated from by the greedy
check. A prompt left out of the emulation has no shadow verdict: each run logs
it as `shadow: LEFT_OUT`, and the verdict's `not_exercised` says why;
`synthetic-mla` holds the emulated comparison of `Op::Mla` on every prompt.

What decides the emulated prompt: the shadow top-1 check needs `MIN_TOP1_SCORED`
positions past the emulated class's near tie in the prefill and in the decode,
so the prompt has to leave well over that many in each, and to cost little. It
is the opening of the twenty-third psalm, 46 tokens. Counted on 2026-12-28 from
its **f32** CPU reference, the positions whose top-1 margin clears Int8's 1.5
nats:

| Phase   | Counted | Narrowest counted margin | Widest uncounted margin |
| ------- | ------- | ------------------------ | ----------------------- |
| Prefill | 37 / 43 | 1.657                    | 1.483                   |
| Decode  | 29 / 32 | 1.696                    | 0.724                   |

The 24th widest margin is 4.11 nats in the prefill and 3.01 in the decode, so 24
positions of each stay counted unless a margin moves by more than 1.5. The gate
counts on the emulated reference instead, and there the RX 9060 XT's Int8 runs
came to the same 37 and 29 (2026-12-28). Cold, that run computed 37 emulated
references of 106 to 124 s each and took 90 minutes, with other work on the CPU
for a part of it.

Under an opt-in YaRN rope such a case is refused
([Under YaRN](gpu-tolerance/yarn-and-depth.md#under-yarn)). The gate's watchdog
(`forced::watchdog`) excuses CPU reference time as each reference run finishes.

`INFR_TEST_REQUIRE_MODELS` says what a model-backed test does without its model
(`crates/infr-testkit/src/require_models.rs`). Which kind a model is depends on
the test that reads it, so one model can be optional in one test and required in
another. It is _optional_ where the test looks it up through
`test_hub_gguf_optional` (`infr-llama`), or in a per-quant CPU golden row not
marked required, and _required_ in every other test that reads the variable. CI
passes under `1` because it runs only tests whose required models it downloads.

- Unset: the test skips.
- `1`: a missing required model fails its test; a missing optional one skips.
- `all`: a missing optional model fails too.
- Any other value, `0` and the empty string among them, is refused.

What is not a missing model is no skip, and fails whatever the variable says
(`infr_hub::test_support::cached_file`): an invalid repo id or file name, no
cache directory, and, for a file that is not found, a directory of the cache
that cannot be listed or a snapshot or entry that does not resolve.

A skip for an optional model prints
`skip: <test>: optional model <repo>/<file> is missing`. Some tests that did not
run at all print `skip: NOT RUN <test>: <reason>`, so search a log for `skip`,
not for `NOT RUN`. nextest hides a passing test's output, so a run needs
`--success-output immediate` or `--no-capture` for these lines to be seen.

Some tests take their model from a variable that has no default, and skip
without it whatever `INFR_TEST_REQUIRE_MODELS` says: the llama.cpp dump
comparisons (`INFR_LLAMA_DUMP_MODEL`, `cpu_backend/llama_dump.rs`) and
`int8_prefill_accuracy_against_the_cpu_reference` (`INFR_ACC_MODEL`).
`infr-gguf`'s `real_model_if_path_set` (`INFR_TEST_GGUF`), its EXL3 tests, and
the DeepSeek V1 and V2-Lite tests (`INFR_TEST_DEEPSEEK`, `INFR_TEST_DEEPSEEK2`;
[`deepseek-test-files`](../backlog/deepseek-test-files.md)), also take theirs
from a variable without a default, but do fail under `1`.

**One unreproduced failure of
`gpu_seam_tolerance_prefill_head_leaves_decode_unchanged` on `Vulkan1`**, in a
full GPU gate run (2026-11-18, the tree at `ad3b4458`, after about 170 other GPU
tests, failed after 7.8 s; the assertion message was not captured here). The
same binary then passed five times alone and three times after a neighbouring
test (`goes_red`, `lfm3`), and the reworked test (two hook-off runs compared
first, then `All` and `LastOfChunk`, small chunks) passed six times. That gate
overlapped the 2026-11-18 stall experiments on the same GPU (section 0b of
`internals/dispatch.md`: hung and lost-device runs), the likeliest cause, but
not shown. If it recurs, the reworked test's message says whether two hook-off
decodes already differ (nondeterminism) or the head changed them, with the first
differing row and token.

**One run starved the host.** A full-configuration measurement of LFM3-1.7B F16
on `Vulkan1` took available memory from 32.5 GB to 2.4 GB before the memory
guard stopped it; a repeat with one configuration peaked near 11 GB used and
returned it between runs. Another session's WSL VM was also growing at the time,
so the cause is not settled. The skip rule above (`UNIFIED_RESIDENT_FACTOR` and
`UNIFIED_HOST_MARGIN`) prices one resident load, so it does not stop growth that
is the harness's own.

These tests are one part of the **GPU gate**, the ignored GPU tests run on each
device before a slice lands. The filter below was kept in the scripts of whoever
ran it. It is a selection of tests for one run, not the full gate: the full gate
runs the whole ignored `infr-vulkan` suite beside it (`AGENTS.md`, "How work is
run": "the ignored kernel tests on every card and the tolerance gate"), and what
the filter does not select is named under it. The work bound's tests are an
example of what it takes to be selected: `binary(work_split_parity)` is named,
and the two ignored lib tests (`attention_prefill_nc_fa_cut_is_bit_identical`
and `a_failed_one_shot_names_the_forward_segments_before_it`) come in through
`kind(lib)` of `infr-vulkan`, which no `test(gpu_seam)`-style name filter
selects.

```text
INFR_DEV=Vulkan0 cargo nextest run --release --run-ignored all --test-threads 1 \
  --no-fail-fast --success-output immediate -E '(binary(seam_op_parity)
  | (package(infr-vulkan) & (kind(lib) | binary(dense_tier_parity)
    | binary(shared_decode_parity) | binary(pager_gemv_parity)
    | binary(pager_mmq_parity) | binary(first_forward_split)
    | binary(work_split_parity) | binary(dense_float_stream_parity)
    | binary(attn_split_host)
    | binary(kq_fma_gemv) | binary(nc_gemm_parity) | binary(gemm_bench)
    | binary(decode_gemv_bw) | binary(float_gemv_bw)
    | binary(interconnect_probe) | test(linear_f32)))
  | test(gpu_seam) | test(gpu_synthetic) | test(gpu_prefill) | test(lfm3)
  | test(qwen35) | test(gemma) | test(paged) | test(deepseek) | test(dsv4)
  | test(mtp_head_cpu_vulkan_parity)
  | test(max_vram_tests))
  & not test(qwen3_14b)
  & not test(gpu_deep_tolerance)'
```

The last line keeps the deep-context tests out
([At depth](gpu-tolerance/yarn-and-depth.md#at-depth)): `test(gemma)` and
`test(qwen35)` would select them, and each runs a prefill thousands of tokens
deep per configuration.

**Measurements run only when asked.** A test that only times and reports returns
at once without `INFR_MEASURE=1`, and a test that also checks runs its checks
and leaves out its timings. Either way it writes
`not measured: <test> (set INFR_MEASURE=1)`. A measurement of the models a
variable names (`measure_gpu_tolerance`, `measure_metal_tolerance`,
`measure_precision`) writes `not measured: <test> (set INFR_TOL_MODELS)` or
`(set INFR_PRECISION_MODELS)` when it is unset. That line is no `skip:` line: it
says that no number was taken, not that a check was lost. The gate leaves
`INFR_MEASURE` unset. `crates/infr-core/tests/measurements_on_request.rs` lists
every test that is gated so.

What the filter does not select:

- `gpu_deep_tolerance_*`: the depth runs, which run on their own
  ([At depth](gpu-tolerance/yarn-and-depth.md#at-depth)).
- `qwen3_14b`: the Qwen3-14B Q8_0 streamed-against-resident test, for the size
  of its model.
- `bandwidth_probe`, `bw_scan`, `dispatch_budget_probe` and `logits_tail`:
  nothing but a measurement is left in them.
- Ignored tests of these `infr-vulkan` integration binaries, all of a binary's
  or some: `add_bias`, `add_rmsnorm_parity`, `attn_combine_q8_parity`,
  `attn_dsplit_probe`, `attn_ktile_probe`, `bonsai_prefill_int8_parity`,
  `coopmat_fused_add_parity`, `decode_output_dump`, `device_address_blocks`,
  `dg_eb_sample`, `gelu_mul_q8_parity`, `grid_mmq_parity`,
  `hadamard_perm_parity`, `head_gate_q8_parity`, `i8cm_legacy_parity`,
  `i8cm_q2_0_parity`, `int8_route_switches`, `kv_addr_parity`,
  `kv_q8_roundtrip`, `many_backends`, `mmq_scratch_rows`,
  `mmq_wide_bn_determinism`, `mmv_mrow_legacy_formats`,
  `mmv_mrow_symmetric_q2k_q3k`, `mmv_mrow_tall_head`, `mmv_mw_parity`,
  `mmv_q4k_meta`, `mmv_row1_bit_identical`, `moe_batched_ffn_widths`,
  `moe_fill_parity`, `moe_id_gemv_new_formats_parity`, `moe_id_gemv_real_dims`,
  `moe_mmq_fp4_parity`, `moe_mmq_q2_0_parity`, `moe_mmq_q6k_parity`,
  `moe_res_epilogue_parity`, `moe_shared_expert_add_parity`, `moe_tier_parity`,
  `mul_sigmoid_q8_parity`, `paged_early_submit`, `quant_emulation_parity`,
  `replay_error_teardown`, `replay_only_refusal`, `rmsnorm_act_quant_parity`,
  `rmsnorm_q8_parity`, `sample_topk`, `shortconv_q8_parity`,
  `silu_mul_q8_parity`, `small_m_bench`, `streamed_nc_gemm`,
  `strided_bias_parity`, `two_code_linear`, `warp_gemm_parity`,
  `weight_addr_parity`, `weight_before_silu_parity` and `weight_dequant_parity`.
  These run with the full gate's suite. `weight_addr_parity` has tests behind
  the `parity` cargo feature, which only a run with
  `--features infr-vulkan/parity` builds.
- `infr-llama`'s ignored tests whose names match none of the filter: "The other
  ignored GPU tests" below.

The second line of `infr-vulkan` binaries came with the kernels of PRs 105 to
107 (2026-11-22): the float decode GEMVs' streamed parity, decode split-K
attention against a host reference (its builds are scored in `kind(lib)`), the
fp32 K-quant GEMVs with the tuning parameter that selects them, and
`small_m_bench`'s two f32 GEMV parity tests by name. `binary(gemm_bench)`,
`binary(decode_gemv_bw)`, `binary(float_gemv_bw)` and
`binary(interconnect_probe)` hold checks beside their timings: the dynamic
split-K pass against the static one and the GEMM tile builds its benches time,
run on zero inputs, the one-row GEMV columns, the float GEMV parity, and the
cross-device bytes. The logits tail's binary (`logits_tail`) left the filter on
2026-12-09: its two checks moved to the per-kernel harness (the `softcap` and
`argmax` families of `kernel_precision`, which `kind(lib)` selects), and what is
left of it is its timing bench. `binary(nc_gemm_parity)` was added on 2026-11-27
for the prefill GEMM tiles' parity and determinism tests (the pre-plan-23
Kahan-enforcement tests `nc_kq_fma_gemm_is_as_accurate_as_the_gemv` and
`nc_kq_fma_splitk_is_as_accurate_as_the_gemv` were replaced in plan 23 S10 by
`kernel_precision::kq_fma_gemm_matches_its_emulation`, which `kind(lib)`
selects). A test that opens its backend through `infr_testkit::gpu_or_skip`
skips, printing why, when no Vulkan device opens; with `INFR_DEV` set, as in
every gate run, a device that does not open is a failure instead, so a gate run
cannot pass such a test without running it.

`test(max_vram_tests)` selects the clamped-context and explicit-context tests
that run under `INFR_MAX_VRAM` (`infr-llama`'s `seam::model::max_vram_tests`;
`infr-vulkan`'s own limit tests come in through `kind(lib)`).

On the integrated GPU the gate of 2026-11-22 ran the same filter with
`& not (test(moe) | test(ernie))` appended, and the ERNIE tolerance case on its
own. Some of `infr-vulkan`'s timings have lost the device on the integrated GPU;
none runs without `INFR_MEASURE=1`.

**The other ignored GPU tests of `infr-llama`, once per release.** A gate run
that selects tests by name misses some of them, and tests went stale unnoticed
for days that way. Before a release, run `infr-llama`'s ignored tests that are
neither tolerance gates nor `seam_op_parity` on one card; any machine can do it.
Build first, then run each group as its own job, with `<group>` one of the
filters below:

```text
gatr job --size large --what "build infr-llama tests" -- \
  cargo nextest run -p infr-llama --release --locked --no-run

INFR_TEST_REQUIRE_MODELS=1 INFR_DEV=Vulkan0 \
  gatr job --size medium --gpu --what "infr-llama ignored, <name>" -- \
  cargo nextest run -p infr-llama --release --locked --run-ignored only \
  --test-threads 1 --no-fail-fast --success-output immediate -E '<group>'
```

`INFR_TEST_REQUIRE_MODELS=1` makes a missing required model fail its test with
its name, where it would otherwise pass without running.

```text
files_and_parity   binary(hf_safetensors) | binary(quant_kv_parity)
                   | binary(int8_min_sum_parity) | binary(mapped_release)
synthetic          binary(/^synthetic_/)
                   - test(/regenerate|write_oracle|generate_tolerance|bench/)
lib                kind(lib) - test(/tokenizer_tests/)
backend_stream_kv  (binary(cpu_backend) - test(/::cpu_|tokenizes_as/))
                   & test(/^(dense_stream|kv)::/)
backend_mtp        (binary(cpu_backend) - test(/::cpu_|tokenizes_as/))
                   & test(/^mtp::/)
backend_other      (binary(cpu_backend) - test(/::cpu_|tokenizes_as/))
                   - test(/^(dense_stream|kv|mtp)::/)
emulated           binary(gpu_emulated_reference) | binary(gpu_op_tap)
                   | test(=a_context_short_of_the_deep_floor_keeps_its_prefill_tail_on_f32_attention)
```

Tests and time per group on 2026-12-28 at `2f95b4384`, on an Intel Xe1 iGPU
(RPL-U, Mesa ANV 26.3.1) and an NVIDIA GeForce MX550 2 GB (driver 620.85.02).
The times are short of a full run: models were missing, and 18 of
`backend_other`'s tests, 3 of `files_and_parity`'s and 1 of
`backend_stream_kv`'s failed at once for it.

| Group               | Tests | Xe1     | MX550   |
| ------------------- | ----- | ------- | ------- |
| `files_and_parity`  | 9     | 3.8 s   | 9.8 s   |
| `synthetic`         | 33    | 53.5 s  | 42.7 s  |
| `lib`               | 52    | 155.8 s | 275.1 s |
| `backend_stream_kv` | 13    | 245.0 s | 191.4 s |
| `backend_mtp`       | 9     | 126.5 s | 22.9 s  |
| `backend_other`     | 40    | 316.1 s | 186.8 s |
| `emulated`          | 11    | 399.6 s | 395.7 s |

Left out on purpose: the tolerance gates and `seam_op_parity`, the deep gates
(`gpu_deep_tolerance_*`), the measuring tests and binaries, the
`regenerate`/`write_oracle` generators, benches and most CPU-only tests. Some
CPU-only tests still come in: `every_tensor_matches_the_converted_gguf`,
`metadata_and_tokenizer_match_the_converted_gguf` and
`cpu_logits_are_bit_identical_to_the_converted_gguf` in `files_and_parity`;
`mtp_gguf_loads`, `qwen35_trunk_unaffected`, `h_tap_matches_lm_head`,
`mtp_head_forward_finite` and `mtp_head_trunk_acceptance_rate` in `backend_mtp`;
and the sizing report `activation_arena_estimate_report` in `lib`.

Some of that run's failures are expected and are not missing models:

- `the_emulated_min_term_is_the_decoded_sum`, on a card whose decode runs no
  int8 kernel (it takes `gemv.kq_warp` or `gemv.kq_fma`):
  [`int8-tests-other-cards`](../backlog/int8-tests-other-cards.md).
- `gpu_seam_matches_cpu_qwen3_q2k`, on both cards:
  [`qwen3-q2k-near-tie-prompt`](../backlog/qwen3-q2k-near-tie-prompt.md).
- `gpu_seam_matches_cpu_gemma4_e2b` and
  `gpu_seam_streamed_e2b_stays_chunk_major`, on a 2 GB card:
  [`per-layer-table-on-small-cards`](../backlog/per-layer-table-on-small-cards.md).
- `mtp_spec_acceptance_stats` and `mtp_spec_matches_target_only_greedy`, on a 2
  GB card: Qwen3.5-4B-MTP needs more device memory than it has. The second can
  also fail on a larger card while MTP is parked:
  [`mtp-unpark`](../backlog/mtp-unpark.md).

**A pass can be a skip.** In that run these passed while printing that all or
part of the test was skipped, so do not count them as coverage on that class of
card. Search a log for `skip` and `NOT checked`.

On a card without a measured int8 sum order (any but RDNA2, RDNA3 and RDNA4
under RADV), whatever its memory, these skip since that run, in which the six
failed and the last printed nothing:

- The six `gpu_op_tap` tests skip before their run.
- `the_decode_report_of_a_gpu_run_files_the_int8_gemv_orders` checks only that
  no op filed an order.

On an integrated card with unified memory:

- Runs a decode chain of 1:
  `decode::a_chain_cut_short_spends_only_the_draws_it_ran`, and `snapshot::`'s
  `a_chained_generation_ended_by_an_end_token_resumes_at_the_boundary_vulkan`,
  `lfm3_chain_stopped_early_resumes_past_the_window_vulkan`,
  `lfm3_snapshot_behind_a_recycled_ring_is_not_resumed_vulkan`,
  `qwen35_chain_stopped_early_is_not_reused_vulkan`,
  `qwen35_failed_resume_is_not_reused_vulkan`,
  `qwen35_identical_resend_resumes_from_the_boundary_vulkan` and
  `qwen35_refused_snapshot_is_best_effort_vulkan`.
- Nothing spills or is released on unified memory, or the budget cannot show it:
  `gpu_seam_resident_upload_releases_mapped_pages`, `spill::`'s
  `a_streamed_spill_is_priced_before_an_automatic_host_tier`,
  `overflow_clamps_an_auto_sized_ctx`,
  `overflow_spills_a_second_slot_past_the_reserve`,
  `overflow_streams_weights_beside_a_wholly_spilled_cache` and
  `spilled_kv_gives_the_logits_of_a_resident_one`, and `vram_fill_tests::`'s
  `a_fitted_ctx_fills_to_its_length_without_a_guard_refusal` and
  `a_spilled_ctx_fills_to_its_length_with_part_of_the_kv_on_host`.
- No 16x16x16 f16 cooperative-matrix tile:
  `the_emulated_flash_attention_of_a_gpu_run`,
  `the_emulated_three_pass_attention_of_a_gpu_run` and
  `the_emulated_hd256_flash_attention_of_a_gpu_run` (added since that run).
- No int8 cooperative matrix: `kv::gpu_seam_int8_prefill_tracks_cpu`.
- An optional model or dump not present:
  `load_checks::weight_commit_over_floor_by_model`, `streamed_tiers::`'s
  `a_paged_default_context_just_above_the_minimum_generates`,
  `auto_ctx_prefills_full_chunks_on_a_large_model`,
  `default_ctx_pages_a_model_past_the_limit_instead_of_refusing` and
  `default_ctx_streams_a_dense_model_past_the_limit_instead_of_refusing`, and
  `llama_dump::gpu_prefill_matches_llama_debug_dump` (`INFR_LLAMA_DUMP` and
  `INFR_LLAMA_DUMP_MODEL` unset).

On a 2 GB discrete card:

- The model or the context is too large:
  `load_checks::weight_commit_over_floor_by_model`,
  `spill::spilled_kv_gives_the_logits_of_a_resident_one`,
  `dense_stream::gpu_seam_dense_stream_holding_every_block_replays` and
  `bitnet::gpu_seam_matches_cpu_bitnet`.
- No 16x16x16 f16 cooperative-matrix tile:
  `the_emulated_flash_attention_of_a_gpu_run`,
  `the_emulated_three_pass_attention_of_a_gpu_run` and
  `the_emulated_hd256_flash_attention_of_a_gpu_run` (added since that run).
- No int8 cooperative matrix: `kv::gpu_seam_int8_prefill_tracks_cpu`.
- An optional model or dump not present: the `streamed_tiers::` tests and the
  `llama_dump::` test named above, and one leg of
  `load_checks::weight_commit_over_floor_by_model`.

On a card without the tile
`a_context_short_of_the_deep_floor_keeps_its_prefill_tail_on_f32_attention` also
says `NOT checked` of its control run.

In the gate, `gpu_seam_tolerance_exl3_qwen3` passes while none of its prompts is
emulated (`scripts/score-gate-log.py` counts them as "prompts not emulated"):
the emulated CPU run builds the dense graph, not the trellis one the GPU ran
(the `exl3-qwen3-*-graph-mismatch` known defects, one per configuration), so
only the f32 reference's rows hold it.

`INFR_FORCE_WAVE64=1` runs the wave64 path, `INFR_TUNE_ROWS=0` the generic
tuning defaults, `INFR_TUNE=family.param=value` one tuning parameter forced,
`INFR_TUNE_FILE` a tuning file's rows above the built-in table's,
`INFR_TUNE_DISABLE=<row ids>` the table without those rows, and the capability
masks `INFR_COOPMAT=0`, `INFR_F16=0` and `INFR_I8_DOT=0` the tiers of a device
without matrix units, without float16 or without the int8 dot (all of them reach
these tests through `infr_testkit::honour_env`, with the value the CLI resolves
from the same environment; the masks only clear, never set). Cargo runs an
integration test from its package's directory, not the shell's, so give
`INFR_TUNE_FILE` an absolute path. `INFR_DEV` picks the device through the same
environment layer. That is how a device here stands in for one it is not:
`INFR_COOPMAT=0 INFR_TUNE=gemv.kq_fma=true,attn_split.decode_min_chunk=16`
scores every model on the prefill tier, decode kernels and attention chunking an
RX 580 gets by default. `measure_gpu_tolerance` (also ignored) prints the full
comparison for the models named in `INFR_TOL_MODELS` (keys of `MODELS` in
`tests/support/forced.rs`, or a synthetic model's), with `INFR_TOL_ONLY` to pick
configurations and `INFR_TOL_PROMPTS`, `INFR_TOL_SUBMIT`, `INFR_TOL_HEAD`,
`INFR_TOL_UBATCH` and `INFR_TOL_REPLAY=0` as diagnosis knobs; it is what the
table was set from. Two more knobs answer "is this row wrong, or only
sensitive": `INFR_TOL_ROWS=1` prints every scored position's KL (and each top-1
that differs, with the reference's margin) and the kernels the run built, and
`INFR_TOL_SPLIT=<tokens>` keeps the reference's sequence but ends the prompt
after that many tokens, so the same positions are scored with the
prefill-to-decode boundary elsewhere (no shorter than the prompt a forced run
accepts: `seam::forced_run` refuses one too short for a batched prefill). On a
routed-expert model each comparison against the reference also prints a `ROUTE`
line: how many of the run's own selections differ from the reference's, the
widest margin among them, and each one as `position/layer:margin`, which is what
a row's routing near tie is set from. `INFR_TOL_DEPTH=<tokens>` measures the
deep case at that depth instead of the three prompts in `measure_gpu_tolerance`,
and overrides the depth of `gpu_deep_tolerance_*` (`steps::gate_deep`, which
defaults to `DEEP_DEPTH`, 16384), while `INFR_TOL_DEEP_EMULATE=1` opts
`steps::gate_deep` into running the emulated CPU reference and S7/S9 shadow +
order-floor verdict on deep cases
([At depth](gpu-tolerance/yarn-and-depth.md#at-depth)). `INFR_TOL_OWN_ROUTING=1`
leaves the Vulkan runs on their own routers' selections, the comparison as it
was before the routing was forced: a distance that goes away without it was a
routing difference, one that stays is arithmetic. One configuration is for
diagnosis only (`DIAGNOSIS_CONFIGS`): no gate scores it, and
`measure_gpu_tolerance` runs it only when `INFR_TOL_ONLY` names it.
`gpu-no-dp4a-kq` is the shipped configuration without the dp4a K-quant prefill
GEMM. Every diagnosis configuration splits the int8 kernels, so each turns int8
on (`forced::int8_on`: the `kernels.vulkan.i8_dot` mask set in code over any
config layer that turns it off, and `gemm.mmq`, `mmv_mrow.enabled`,
`moe.int8_experts` and `mmv_decode.enabled` pinned on), though the route masks
(`kernels.vulkan.mrow`, `.mmv`) still apply and a device's fp32 decode GEMV
(`gemv.kq_fma`) still decides its decode route: where the environment or a
user's tuning turns them off, they score the int8 kernels a run with that
setting does not take. The three `gpu-float-nocoopmat*` configurations (the
Float ones with the whole cooperative-matrix tier off) were diagnosis too until
2026-11-23; they are gated now, for gemma-3, and a default measurement runs them
for every model.

Beside the knobs above and the `rope.*` settings, no `INFR_*` setting reaches
the config the harness builds. The first time it builds one, it names on stderr
those set in the environment that it left out (`harness: set but not in …`, the
names only).

**A tuning value left in the environment changes a gate verdict.** `INFR_TUNE`,
`INFR_TUNE_FILE`, `INFR_TUNE_DISABLE`, `INFR_TUNE_ROWS=0` and
`INFR_FORCE_WAVE64` reach these tests on purpose, so a stray one is not ignored:
with `INFR_TUNE=split_k.fixed_grid=0` set, gemma-3's Float worst KL on the RX
7900 XTX under RADV went from 1.02e-2 to 4.18e-3, across the row's bound of the
time (below). Check the environment before reading a gate run as the default
path's.

**Results, 2026-11-18** (the ten `gpu_seam_tolerance_*` tests: seven model
cases, the red path, the prefill-head check and the int8-free check). On the RX
7900 XTX all ten passed natively and with wave64 forced, tuning rows on and off,
about 6.5 minutes a run (natively: Qwen3 61 s, Qwen3.5 73 s, gemma-3 77 s, LFM3
(both files) 112 s, ERNIE (both files) 54 s, the rest under 5 s each). On the
integrated GPU, native lanes, all ten passed with the workaround above in 637 s
(Qwen3 80 s, Qwen3.5 82 s, gemma-3 133 s, LFM3 266 s, ERNIE 67 s); wave64 and
rows off were not gate-run there. These GPU results predate the rebase onto the
CPU's FMA-tier commits on `main`.

**Results, 2026-11-22, integrated GPU, native lanes, workaround removed** (the
full head scored on every prefill row of every run, the table untouched): all
ten `gpu_seam_tolerance_*` tests passed, nine in the gate run (Qwen3 89 s,
Qwen3.5 99 s, gemma-3 140 s, LFM3 239 s, the rest under 5 s each) and the ERNIE
case, which the integrated GPU's gate filter leaves out, on its own in 69 s.

**Results, 2026-11-23, Linux 7.3.5-arch1-1, Mesa 26.3.1 (`mesa` and
`vulkan-radeon` 26.3.1-2), RADV, headless (no compositor running)**: the table
on a third driver, every model the tests name cached. On both the RX 7900 XTX
(`Vulkan0`, 283 s: ERNIE both files 38 s, gemma-3 63 s, LFM3 both files 73 s,
Qwen3 50 s, Qwen3.5 57 s, the rest under 2 s each) and the integrated GPU
(`Vulkan1`, 562 s: ERNIE 57 s, gemma-3 116 s, LFM3 219 s, Qwen3 82 s, Qwen3.5 84
s) nine of the ten tests passed and `gpu_seam_tolerance_gemma3` failed, with the
same values in every run, against the table as it then was. Neither failure is a
driver defect, each is an accuracy cost of a prefill GEMM family; gemma's rows
were re-set from these runs the same day ("The table" has the rows, the
paragraph after the two failures the gate's result on them,
[`tolerance-gate-blind-spots`](../backlog/tolerance-gate-blind-spots.md) what is
left open).

- **`Vulkan0`, gemma-3's Float row, prompt 1**: prefill worst KL 1.02e-2 at
  position 13 against the 6.4e-3 the row then allowed, decode 7.87e-3 at
  position 40. Not a driver defect: an accuracy cost of the cooperative-matrix
  f16 prefill GEMM path (`native_gemm_warp_*`). With the cooperative-matrix tier
  off (`gpu-float-nocoopmat`) the two rows measure 7.14e-4 and 4.22e-4, the
  integrated GPU's values, which has no cooperative matrices; decode builds the
  same kernels either way. Most of the distance arrives through the KV of the
  first few positions, not through row 13's own prefill: with the prompt ended
  after 4 tokens (`INFR_TOL_SPLIT=4`), so that only positions 0 to 2 go through
  those GEMMs and position 13 is a decode row, the two rows still measure
  8.73e-3 and 6.55e-3. f16 operand rounding is the inferred mechanism: the CPU
  reference with its batched-prefill operands rounded to f16 (a scratch hook) is
  3.4e-3 and 2.0e-3 from the unmodified reference on those rows, and the GPU is
  1.8e-3 and 1.9e-3 from it. The one kernel build probed
  (`native_gemm_warp_q4k_n128_ag`) agrees with a host model of f16 nearest-even
  weights and exact products to 1.7e-6 relative. Turning split-K off
  (`INFR_TUNE=split_k.fixed_grid=0`) moves the two rows to 4.18e-3 and 1.98e-3,
  inside the bound: one reordering, which shows the value moves with the
  summation and does not show which path is the more accurate. No tuning row
  matched RADV then, so the card's Int8 configurations prefilled on the same f16
  GEMMs (the identical 1.022885e-2).
- **`Vulkan1`, gemma-3's Int8 smoke row, prompt 2**: position 179, the first
  decode row, flips its top-1 at a 1.185-nat margin against the 1-nat near tie
  of the time (KL 0.18, inside the bound). The row is that far off wherever the
  prompt ends (`INFR_TOL_SPLIT`): 0.200 with a flip as a decode row 30 past the
  boundary, 0.170 without one 10 past it, 0.166 without one as a batched-prefill
  row. The distance is in the KV the dp4a K-quant prefill GEMM wrote: without
  that kernel (`gpu-no-dp4a-kq`, still int8 activations in prefill and decode)
  the row measures 2.17e-2 and does not flip.

To reproduce the first:

```text
INFR_DEV=Vulkan0 INFR_TOL_MODELS=gemma3-1b INFR_TOL_PROMPTS=1 INFR_TOL_ROWS=1 \
  INFR_TOL_ONLY=gpu-float,gpu-float-nocoopmat cargo nextest run -p infr-llama --release \
  --test gpu_tolerance --run-ignored all --no-capture -E 'test(measure_gpu_tolerance)'
```

Recorded 2026-11-23, while finding why gemma-3's Float row failed on `Vulkan0`
(the first failure above).

The evidence, all from before the rows were re-set ("the bound" below is the
Float row's of the time, 6.4e-3 worst KL):

- _Which kernels **[ran]**: the cooperative-matrix f16 prefill GEMM path._ With
  `kernels.vulkan.coopmat` off (`gpu-float-nocoopmat`, the whole
  cooperative-matrix tier) position 13 measures 7.14e-4 and position 40 4.22e-4,
  what `Vulkan1`, which has no cooperative matrices, measures. The two runs
  build the same kernels except `native_gemm_warp_q4k_sk_ag`, `_q6k_sk_ag`,
  `_q8_0_sk_ag`, `_q8_0_n128_ag` (or its `_bm16` build), `_q5_0_n128`,
  `splitk_reduce` and `store_f16` on one side and `native_q4k` on the other;
  every decode and attention kernel is in both lists, so decode runs the same
  kernels in both. (Forced wave64 selects the same f32 prefill kernels and is
  not a second sample.) Turning off the attention warp kernels, `nc_fa`, the
  small row tiles, or staging A directly, and prefill chunks of 8, 16 or 32
  rows, change no digit.
- _Where it enters **[ran]**: through the KV of the first few positions, not
  through row 13's own prefill._ `INFR_TOL_SPLIT` ends the prompt early, so
  later positions are decode rows on kernels both configurations share. Position
  13 / position 40 with the cooperative-matrix GEMMs on, by the number of rows
  the batched prefill ran: 3 rows 8.73e-3 / 6.55e-3; 4 rows 7.42e-3 / 6.37e-3; 5
  rows 1.03e-2 / 6.91e-3; 7 rows 5.86e-3 / 4.67e-3; 9 rows 7.09e-3 / 6.13e-3; 11
  rows 6.30e-3 / 5.23e-3; 13 rows 5.87e-3 / 5.12e-3; 15 rows 1.02e-2 / 8.13e-3;
  19, 23 and 27 rows 1.02e-2 / 7.85e-3, 7.45e-3, 7.69e-3; all 32 rows 1.02e-2 /
  7.87e-3. With only positions 0 to 2 through those GEMMs the distance is
  already most of the whole, and from 15 rows on position 40 stays within a
  tenth of its final value. The same splits with the tier off: 4.11e-4 / 2.90e-4
  (3 rows), 6.19e-4, 8.07e-5, 3.27e-4, 4.27e-4, 8.81e-4, 7.36e-4, then 7.14e-4
  from 15 rows on (position 13), so the f32 path's own value at that row moves
  elevenfold with where the prompt ends.
- _Mechanism: f16 operand rounding, inferred, with a simulation that supports it
  **[ran, CPU]**._ The swap above changes kernel, tiling, summation structure
  and operand type together, and no f32-operand build of the cooperative-matrix
  kernel exists to hold the rest fixed (its operand type is a shader define with
  f16 and bf16 values only; whether the device enumerates an f32 cooperative
  matrix was not checked). What was run instead holds the kernel and changes
  only the operands, on the CPU: the reference backend with a scratch hook (not
  committed) that rounds the activations and the decoded weights of every
  batched-prefill `Op::Linear` to f16, to nearest even, and still takes its
  exact f32 dot. Against the unmodified reference that run measures 3.44e-3 at
  position 13 and 2.04e-3 at position 40 (weights alone 5.08e-3 / 4.13e-3,
  activations alone 2.17e-3 / 1.79e-3). The GPU's Float run scored against it
  measures 1.82e-3 and 1.89e-3, where against the unmodified reference it
  measures 1.02e-2 and 7.87e-3. So operand rounding alone produces a distance of
  this order on these rows and accounts for most of the GPU's; it is not shown
  to be all of it.
- _How few rows matter **[ran, the same simulation]**._ Rounding one position's
  rows only: position 0, 2.14e-3 / 1.11e-3; position 1, 2.25e-3 / 1.41e-3;
  position 2, 3.3e-4 / 1.8e-4; positions 3, 5, 8 and 12, at most 3.6e-4 /
  1.6e-4; position 13 itself, 6.6e-4 / 4.9e-4; positions 14, 15, 16 and 20, at
  most 2.9e-5 at position 40. Keeping the first N positions exact and rounding
  the rest: N=1 2.35e-3 / 1.60e-3; N=2 4.48e-3 / 3.06e-3; N=3 1.84e-4 / 2.68e-4;
  N=4 1.27e-3 / 1.26e-3; N=6 3.09e-3 / 2.08e-3; N=8 2.31e-3 / 1.90e-3; N=10
  4.6e-5 / 5.5e-5; N=12 3.4e-4 / 2.8e-4; N=14, 15 and 16 at most 6.5e-5 at
  position 40. Positions 0 and 1 each carry about as much as the whole, the
  effects do not add, and no N under 10 holds the distance down reliably (N=3
  does, N=4 to 8 do not). One prompt of one model; on the GPU only the
  complement was run (the split curve above).
- _What the driver computes, as far as it was probed **[ran]**._ One variant,
  `native_gemm_warp_q4k_n128_ag`, at one shape (64 x 512 x 256) on synthetic
  operands, against host models: weights rounded to f16 to nearest even, exact
  products, summed: relative L2 1.66e-6; weights truncated to f16: 3.6e-4;
  products rounded to f16: 6.6e-5. gemma's failing value comes through the
  `_sk_ag` builds with `splitk_reduce`, `q5_0_n128` and `q8_0_n128_ag`, which
  were not modelled. In the gate on this device
  `recorder::tests::matmul::matmul_native_splitk_f16_matches_cpu` (a split-K
  build within its own 5e-2 absolute bound) and
  `kernels::tests::warp_gemm_matches_cpu` (the generic `native_gemm_warp_ab_f16`
  kernel, not a native-block one) pass; neither bounds rounding.
- _The value moves with the summation **[ran, one reordering]**._
  `INFR_TUNE=split_k.fixed_grid=0` turns split-K off (the `n128_ag` builds run
  in place of `sk_ag` and `splitk_reduce`): position 13 measures 4.18e-3 and
  position 40 1.98e-3, inside the row, and under the shipped int8 decode
  position 62 goes from 2.29e-2 to 0.112 with three top-1 flips. That is one
  sample (the other `split_k` settings tried changed no digit), and it does not
  exclude that the split-K path is the less accurate of the two. Read from the
  shader, the two builds differ in the order of the f32 sums over the same f16
  operands; that a difference of that size moves this row by 2.4 times is an
  inference, supported by the split curve, where position 13 ranges from 5.86e-3
  to 1.03e-2 with split-K unchanged.
- _Why int8 on and off agree._ No row of `tuning/table.toml` matched RADV then,
  so the int8 cooperative-matrix GEMM was off and the Int8 configurations
  prefilled on the same f16 GEMMs as Float: the identical 1.022885e-2.
- _Against Windows._ The same card and kernel family measured a Float worst of
  3.2e-3 there (position 40), against 3.0e-4 with wave64 forced and 1.6e-3 on
  the integrated GPU, and it set the bound. Why that run is lower than this one
  was not established.

**Results after gemma's rows were re-set, 2026-11-23, same machine and drivers,
headless**, no environment knob but `INFR_DEV`. `gpu_seam_tolerance_gemma3`,
which now runs eight configurations (the five of every quantized model and the
three `gpu-float-nocoopmat*`), passes on both GPUs against the rows as they
stand, in 97 s on the RX 7900 XTX and 202 s on the integrated GPU, and so does
the check that the coopmat-free class builds no cooperative-matrix GEMM. The
other nine `gpu_seam_tolerance_*` tests were run on both GPUs with the gemma
rows of an earlier draft of that day (a looser FloatNoCoopmat KL bound and Int8
near tie; no other model's row or configuration differed) and all passed; they
were not run again after gemma's rows were tightened to what is in the table.
With wave64 forced on `Vulkan0`, gemma-3's test and the kernel check passed
under that draft too.

**Results with the routing forced, 2026-11-23, same machine and drivers,
headless**, no environment knob but `INFR_DEV`: the two new tests,
`gpu_seam_tolerance_synthetic_moe` and
`gpu_seam_tolerance_own_routing_is_the_selection_it_runs`, pass on both GPUs in
under a second each, and with them the whole set: all 13 `gpu_seam_tolerance_*`
tests on `Vulkan0` in 319 s on the final code, and on `Vulkan1` in 655 s on the
code before a review round (which changed the routing comparison, the prefill
check of `gate()` and the new row's cosine bound, and moved code; the two new
tests and `gpu_planted_router_bias` were run again on both GPUs after it, and
pass), against a table in which no row but the new one changed. The production
MoE tests of `cpu_backend` were run on `Vulkan0` as the check that nothing
outside a forced run moved, and pass: the exact hash of
`gpu_seam_golden_qwen3moe`, `gpu_seam_matches_cpu_ernie4_5_moe` and its
`_tokens` form, `gpu_seam_ernie4_5_moe_decode_replays_from_one_recording`, and
the two paged comparisons (`gpu_seam_paged_ernie4_5_moe_matches_resident`,
`gpu_seam_paged_moe_matches_resident_and_cpu`). Not run on `Vulkan1`. The four
`gpu_planted_*` tests passed on both GPUs before that review round (610 s and
1029 s), with the dense models' verdicts and ratios as the tables above have
them; the dense three were not run again after it.

**The GPU gate on RADV, 2026-11-23** (the filter above, same machine, headless,
before gemma's rows were re-set; the full filter was not run again after). On
`Vulkan0`: 713 tests, 712 passed, the one failure `gpu_seam_tolerance_gemma3`,
549 s. On `Vulkan1`, with the integrated GPU's exclusion: 652 tests, 650 passed,
830 s; the failures are `gpu_seam_tolerance_gemma3` and `gpu_seam_golden_qwen3`,
whose first prompt hashes to `0xe91c03c96815974c` where `0xfd63781ea3bfa785` is
blessed (the text it printed reads as a normal answer, and
`gpu_seam_tolerance_qwen3` passes there). The hash is of the text, and the same
text is on record for this GPU from another change
([`tolerance-gate-blind-spots`](../backlog/tolerance-gate-blind-spots.md)), so
it is the other branch of a near tie in that prompt: an exact hash of one
device's path, which G4 retires. Which op takes the other branch under RADV was
not found. Tests that need a model not cached here printed `skip:` and count as
passed: DeepSeek V2-Lite, V3.2, LLM-7B and V4-Flash, DiffusionGemma,
Qwen3.6-35B-A3B, Llama-4-Scout, BitNet, the Q8_0 file of Llama-3.2-1B, three
other quantizations of Qwen3-0.6B and a BF16 model; on `Vulkan1` also the tests
that need the f16 cooperative-matrix tier or a decode chain longer than 1.
`mtp_head_cpu_vulkan_parity` (in the filter) passed on both.
`mtp_spec_matches_target_only_greedy`, which no term of the filter selects and
which is ignored as "MTP parked", was run by name: it passed on `Vulkan0` and
failed on `Vulkan1`, where the speculative stream differs from plain greedy from
its first words, the failure its own doc comment describes.

**Results with the greedy check in every case, 2026-11-23, same machine and
drivers, headless**, on the check as it stands (the chat prompt, the stop rule,
`GREEDY_STEPS`). The GPU gate on `Vulkan0` (the filter above; no knob but
`INFR_DEV`, a model that is not cached printing `skip:`): 709 tests, 709 passed,
659 s. The 13 `gpu_seam_tolerance_*` tests alone: 430 s on `Vulkan0` (ERNIE both
files 51 s, gemma-3 115 s, LFM3 both files 110 s, Qwen3 74 s, Qwen3.5 70 s) and
1070 s on `Vulkan1` (94 s, 281 s, 385 s, 157 s, 139 s). The seven
`gpu_planted_*` tests, the three of the greedy check among them: 838 s on
`Vulkan0`, 1602 s on `Vulkan1`, all passing (the misses on record are printed,
not asserted, and were not compared with the tables under "Mutations" again).
The full gate filter was not run again on `Vulkan1` after the check changed; it
ran there with the check as first written (32-token generations, no chat prompt,
no stop rule): 649 tests, 649 passed, 1157 s, with the integrated GPU's
exclusion. `gpu_seam_int8_prefill_tracks_cpu` printed its skip line on `Vulkan0`
(no int8 cooperative-matrix prefill GEMM under RADV).

The red-path tests scale `blk.1.ffn_down.weight` of the synthetic model by 1.02.
On the CPU a 1.01 scale already trips the gate and 1.008 and below pass
(measured in review), so 1.02 is about twice the threshold; the green control is
the reference against itself, at a distance of exactly 0. The int8-free check
reads the kernels a run BUILT, which are built lazily when first recorded: a
superset of what ran, so its negative check is the conservative one; its marker
list is typed by hand
([`tolerance-gate-blind-spots`](../backlog/tolerance-gate-blind-spots.md)).

### In three steps

A case computes its CPU references while its job holds the card. To hold the
card only while it is used, the gate and the measurement can be run in three
steps, each a job of its own, over one saved run named by `INFR_TOL_RUN`
(`a`-`z`, digits, `.`, `_`, `-`):

```text
export INFR_TOL_RUN=qwen3
t='cargo nextest run -p infr-llama --release --test gpu_tolerance
  --run-ignored all --test-threads 1 --no-capture -E test(=gpu_seam_tolerance_qwen3)'

INFR_TOL_STEP=prepare gatr job --size large --what "tolerance prepare" -- $t
INFR_DEV=Vulkan0 INFR_TOL_STEP=run gatr job --size medium --gpu --what "tolerance run" -- $t
INFR_TOL_STEP=score gatr job --size large --what "tolerance score" -- $t
```

- `prepare` opens no device. It stores in the reference cache the CPU references
  that no device run decides: the greedy runs, the KV-format references and a
  deep case's. It needs that cache, so it fails under `CI` or
  `INFR_TOL_REFCACHE=off`. It also builds the test binary, before any card is
  held.
- `run` makes the device's runs and saves every answer: logits, precision
  report, kernels, chosen tokens, device and driver. It reads the references
  `prepare` stored and computes none; a missing one is an error naming it.
- `score` opens no device. It computes the emulated references and order floors
  and makes the verdict with the checks, limits and defect entries of the
  one-step run, and `scripts/score-gate-log.py` reads its log.

**The gate passed only if both `run` and `score` exit 0 under the same filter.**
The other `gpu_seam_tolerance_*` checks, the planted-defect tests and the Metal
tests drive the device and judge as they go: `run` and the one-step run make
them, and their result there is the only one they have. In `prepare` and `score`
they print a `skip:` line and pass, and a test without that guard panics where
it asks the harness (`tests/support/forced.rs`) for a device there.

For the saved cases, the gate's and the measurement's, `prepare` and `run` pass
and fail nothing: nextest reports the test as passed, and its `NOT JUDGED` line,
which shows only with `--no-capture`, says that it was not judged. A case that
`run` skipped for room is reported as skipped by `score`, which decides no skip
of its own.

`score` takes a saved case only from the same test binary, model files, engine
configuration and `INFR_TOL_*` selections as its own, so give all three steps
the same environment and build nothing in between. `INFR_DEV` may be left unset
there; one naming another device than the run's is refused. A case the filter
selects and the run does not hold fails. A step without its model prints `skip:`
as one step does, or fails under `INFR_TEST_REQUIRE_MODELS`; `score` fails
rather than skips where the run holds the case. After each case it judges or
takes as skipped, `score` lists what the run still holds, so that cases a
narrower filter left out are seen.

`run` fails without a Vulkan device. `INFR_TOL_RUN` without `INFR_TOL_STEP` is
refused, as are a step without a run name, and `INFR_TOL_PROMPTS` or
`INFR_TOL_ONLY` that select nothing. The settings of `INFR_TOL_REFCACHE` that
leave no cache, `clear` among them, fail both `prepare` and `run`. A gate case's
`run` step has the watchdog of the one-step gate; `prepare` and `score` drive no
device and have none, and a measurement has none in any step. A case the gate
refuses under an opt-in rope, for the prompts it leaves out of its emulation, is
refused by `run` before the device is used.

Saved runs live in `tolerance-runs/<run>/<case>/` under infr's cache directory,
beside the reference cache. Use a name per card. A `run` step holds its case
from start to end: a second one of the same run and name is refused before it
loads a model, and a `score` started meanwhile says that it waits and does so.
All saved runs together hold at most `MAX_BYTES`
(`crates/infr-llama/tests/support/saved.rs`); a `run` that would pass it fails
and saves nothing of its case. `score` refuses, without reading it, a saved file
of another length than the one saved, and a manifest past `MANIFEST_MAX_BYTES`,
which `run` does not write either. A passing `score` removes the case. One that
failed can be scored again, and one that failed or was never finished is kept
for `FAILED_KEEP` and removed by the next `run` after that. A `run` step first
removes the case of its run and name, saying so where no `score` has judged it,
and only then looks for the model and the card: a step that skips or fails
leaves nothing of that name to score. A case such a step never reached keeps
what it held: one a filter or `INFR_TOL_MODELS` leaves out, a test cancelled
after another's failure, a measurement after one that panicked. Nothing else
removes a case not scored yet but deleting its directory.

**What the split saves is the time the card is held.** `run` computes no
reference, so it takes as long as the device needs, whatever is cached; one step
also computes the references that are missing and scores while it holds the
card. The total does not get shorter. So split a case whose references are not
cached, as after every change to the sources they depend on, and one that scores
for long, as a real vocabulary does. A small model whose references are cached
gains nothing.

Measured 2026-12-28 on `97041a120` with the steps added, under `gatr perf`,
RADV, Mesa 26.3.1, on a Ryzen 5 7600. "Cold" starts with an empty reference
cache and is one run; "cached" is the mean of two, one step before and after the
split ones. Seconds, in bold the time that holds the card:

| Case, device                | References | One step | `prepare` | `run`    | `score` |
| --------------------------- | ---------- | -------- | --------- | -------- | ------- |
| `qwen3`, RX 9060 XT         | cold       | **809**  | 33.7      | **35.8** | 754     |
| `qwen3`, RX 9060 XT         | cached     | **196**  | 4.1       | **34.0** | 170     |
| `synthetic_mla`, RX 9060 XT | cold       | **165**  | 11.8      | **11.6** | 143     |
| `synthetic_mla`, RX 9060 XT | cached     | **12.7** | 0.6       | **11.7** | 1.4     |
| `synthetic_mla`, Raphael    | cold       | **225**  | 11.6      | **72.5** | 142     |
| `synthetic_mla`, Raphael    | cached     | **73.6** | 0.6       | **72.6** | 1.4     |

Saving is a small part of `run`: `qwen3` saves 1.4 GB and waits 0.8 to 0.9 s in
`fsync`. In every pair the verdict passed, and `scripts/score-gate-log.py`
prints the same scores for the one step and for `score`.

The emulated references cannot exist before `run`, since they follow the
precision the device reports, so a first one-step run of a case computes them
while it holds the card.

## The command: `infr tune check`

`infr tune check <model>` runs the gate on one model from the shipped binary,
with no test suite: for a tuning parameter someone is changing, a new driver, or
a device no table row was written for.

```text
infr tune check unsloth/Qwen3-0.6B-GGUF:Q4_K_M --dev Vulkan0
INFR_TUNE=gemv.kq_fma=true infr tune check unsloth/Qwen3-0.6B-GGUF:Q4_K_M
infr tune check model.gguf --set kernels.vulkan.tune.attn_split.decode_min_chunk=16 --json
```

**What it runs** is `gate::check`, the function the `gpu_seam_tolerance_*` tests
call, on the runs `gate::runs_for` reads off the model's rows: for a quantized
model the shipped kernels (held to its Int8 row) and the same with every
int8-activation kernel off (its Float row, the check that can see a small
error), at both prefill chunk heights and on the static decode, plus whatever
other rows the model has; then the greedy check on the configurations it covers.
The prompts, the number of decode steps and the limits are the tests'.

**What is under test** is the device under the configuration the invocation
resolves: the tuning table's rows for the device, the tuning file, `INFR_TUNE`,
`--set` and a config file all apply, in every run, since each gate configuration
is an edit on top of that configuration. The CPU reference is not: it is loaded
under the shipped defaults, so a setting that would change the reference's own
arithmetic (a KV format, or a run-time YaRN under `rope.*`) cannot move it along
with the device. Such a setting then shows as a distance, which is the honest
answer: the rows are of the shipped KV format and the file's own rope. (The
`gpu_seam_tolerance_*` tests differ in the rope alone: they load their reference
under the environment's `INFR_ROPE_*` settings, see "The reference cache".) The
prompts are tokenized with the GGUF's own vocabulary, as in the tests, never a
`tokenizer.json` beside the file.

**A configuration's edit writes over the settings it is about**: the int8 kernel
switches in the `gpu-float*` runs, the prefill chunk height in the `*-ub32`
runs, the KV format in `gpu-kv-q8-float`, the replay switch in the `*-static`
runs. Where that replaces something the invocation set, the run is not of what
was set, and the report says so under that configuration: one line per setting,
with the value set and the value the run ran with (`overridden` in the JSON).
The list is read by walking every config path before and after the edit
(`gate::overridden`), so it follows the edits; a setting given at its default
value is not listed, since nothing distinguishes it from one not given. The
tuning map is compared per key, by the resolver's qualifier rule, and a tuning
setting the edit pins over is reported as `kernels.vulkan.tune.<key>`: a user's
`attn_flash.splits` stays out of the list of a float run, which pins only
`gemm_i8cm_kq.enabled`.

**The model** is required, given as `infr run` takes one. Only a model with rows
can be checked: any other is an error that names the file and the models that do
have rows, exit status 1, and scores nothing. There is no fallback to another
model's row and no mode that prints distances without a verdict
([`tolerance-rows-by-content`](../backlog/tolerance-rows-by-content.md)). The
refusal comes before anything is downloaded wherever the reference itself gives
the file name: a path, a model already in the cache, an explicit `.gguf`
selector. A quant selector (`org/repo:Q4_K_M`) of a repository not in the cache
names no file until the hub is asked, so that one is fetched first and refused
after ([`tolerance-rows-by-content`](../backlog/tolerance-rows-by-content.md)).

**Rows are found by file name and by nothing else.** A renamed file, or another
quantizer's file under the same name, is scored against rows that were measured
on a different file. The report names the row it matched and how (`row`), and
what the file says of itself (`file`: its path, `general.architecture`,
`general.name`, whether its weights are quantized, its tensor count and their
bytes), on stdout, in the JSON and in a log line, so a reader can see a
mismatch. One mismatch is refused, the only one the rows themselves can show: a
model with an Int8 row was measured on a quantized file and one without on a
float file, and a file of the other kind exits 1 unscored (`gate::check_file`).
Nothing ties a row to its file's contents beyond that
([`tolerance-rows-by-content`](../backlog/tolerance-rows-by-content.md)).

**`--against cpu-reference`** is the default and the only value; another is a
usage error. The op-level families that the bit-identity phase (plan 11, last
present at `90540239`) first named for this command are not in it: they are test
binaries of `infr-vulkan`, which a shipped binary does not carry.

**Output.** stdout has the row and the file, then per configuration and phase
each limit with the worst value measured over the prompts, its bound and `ok` or
`FAIL`, and the configuration's precision report over the prompts (`precision`
lines:
[The precision report](gpu-tolerance/precision-and-op-tap.md#the-precision-report));
then the greedy check's token counts and its generations' precision report;
then, when anything failed, the evaluation's own description of each failure
(the position, the prompt); then what the verdict does not cover on this device
and model; then the verdict. The verdict is the evaluation's failure list, the
one the tests assert empty, so a failure with no line of its own (a row that
could not be scored, a chained decode that left other KV behind) still fails the
command and is listed. **What was not exercised** is part of the verdict block,
not a log line: where a greedy configuration's run allowed no chain (an
integrated GPU, or a device whose submit splitter armed during the run) no
chained decode exists to compare, and a PASS there says so right above itself,
naming the bound and the splitter's cap; a model that takes no batched prefill,
a routed-expert model's greedy tokens, and an Int8 run (`gpu`, `gpu-ub32`) that
scored no int8-activation kernel in either phase — the dispatch report it
records, where it records one, names none, either because `caps.i8_dot` is off
(`kernels.vulkan.i8_dot`, or a device without the dot) or because every int8
route is off by tuning — whose Int8 row the float kernels then met, are named
the same way (`not_exercised` in the JSON). The check is per run, not per phase:
a run whose prefill scores int8 and whose decode scores float is not named. The
log goes to stderr; `RUST_LOG=debug` adds every prompt's values.

```text
row:      Qwen3-0.6B-Q4_K_M.gguf (matched by file name only)
file:     ~/.cache/huggingface/hub/models--unsloth--Qwen3-0.6B-GGUF/snapshots/50968a4468ef4233ed78cd7c3de230dd1d61a56b/Qwen3-0.6B-Q4_K_M.gguf
          architecture qwen3, general.name "Qwen3-0.6B", quantized weights, 310 tensors, 390753280 bytes of them
device:   Vulkan0 AMD Radeon RX 7900 XTX (RADV NAVI31) (tune:af2eda63)
against:  cpu-reference

gpu (Int8)
  phase    metric             measured  bound           verdict
  first    kl_max             3.168e-6  <= 0.070000     ok
  ...
gpu-float (Float)
  phase    metric             measured  bound           verdict
  ...
  decode   kl_max             1.602e-5  <= 8.500e-5     ok
  decode   kl_mean            2.788e-6  <= 7.300e-6     ok
  decode   topk_cos_min       0.999986  >= 0.999900     ok
  decode   logit_dev_max      6.985e-4  <= 0.001900     ok
  decode   top1_misses               0  <= 0            ok
  decode   rank_max                  1  <= 1            ok
  decode   top1_scored              90  >= 16           ok
...
greedy decode, gpu-float (Float)
  phase    metric             measured  bound           verdict
  tokens   token_misses              0  <= 0            ok
  tokens   token_scored            123  >= 16           ok

verdict:  PASS
```

`--json` prints one document instead: `against`, `model`, `row` (`model`,
`matched_by`), `file` (`path`, `architecture`, `name`, `quantized`, `tensors`,
`tensor_bytes`), `device`, `tune_hash`, `pass`, `runs` and `greedy` (each an
array of `config`, `class`, `overridden` (`path`, `set`, `ran`), `precision`
(`prefill` and `decode`, each `effective`, `mixed`, `linear`, `f32_weight` (the
kernels of the Linears over F32-stored weights), `router`, `attention`, `kv`,
`linear_kernels` (`kernel`, `math`), `untagged` (`op`, `kernel`, the latter
`null` for a whole op), `conflicts` (`graph`, `index`, `part`) and
`inconsistent` (`op`, `graph`, `index`, `kernel`, `declared`, `read`, `weight`);
`null` where a run had none) and `checks`, and each check `phase`, `metric`,
`measured`, `limit` (`at_most` or `at_least`), `bound` and `pass`), `failures`
and `not_exercised`. The metric names are `kl_max`, `kl_mean`, `topk_cos_min`,
`logit_dev_max`, `top1_misses`, `rank_max`, `top1_scored`, `route_misses`,
`route_scored`, `token_misses` and `token_scored`.

**Exit status:** 0 within tolerance, 3 outside it, 1 when the check could not
run (no row, a file of the wrong kind for its rows, no Vulkan device, a failed
load or run), 2 on a usage error. 101 is a panic: a bug in infr, not a verdict.
The mapping is one function (`exit_status` in `crates/infr-cli/src/main.rs`),
which a test holds to these values.

**Recorded runs, 2026-11-23** (Linux 7.3.5-arch1-1, RADV, headless; the release
binary; Qwen3-0.6B Q4_K_M, whose six configurations and three greedy
configurations make 126 lines). "Closest" is the largest share of its bound any
KL, cosine or logit-deviation line reached (the cosine by its distance from 1).

| Device    | Forced                                                     | Verdict, exit | Lines `ok` / `FAIL` | Closest to a bound                            |
| --------- | ---------------------------------------------------------- | ------------- | ------------------- | --------------------------------------------- |
| `Vulkan0` | nothing                                                    | PASS, 0       | 126 / 0             | 0.49: `gpu-float` prefill mean KL             |
| `Vulkan1` | nothing                                                    | PASS, 0       | 126 / 0             | 0.66: `gpu` (Int8) first-rows logit deviation |
| `Vulkan0` | `--set kernels.vulkan.tune.attn_split.decode_min_chunk=16` | PASS, 0       | 126 / 0             | 0.53: `gpu-float-ub32` decode logit deviation |
| `Vulkan0` | `INFR_TUNE=gemv.kq_fma=true`                               | PASS, 0       | 126 / 0             | 0.57: `gpu-float-ub32` decode logit deviation |
| `Vulkan0` | `--set device.ubatch=64`                                   | PASS, 0       | 126 / 0             | 0.49: `gpu-float` prefill mean KL             |
| `Vulkan0` | `--set kv.type_v=q4_0`                                     | FAIL, 3       | 60 / 66             | over: an int8-free run's worst KL is 0.134    |

The two tuning rows are the case this command was wanted for
(`docs/kernel-tuning/gemv.md`, `gemv.kq_fma`, and
`docs/kernel-tuning/attention.md`, `attn_split.decode_min_chunk`): each
parameter alone moves the values and stays inside the rows; they were taken
before the report gained its row, file, override and not-exercised lines, the
other four after.

The `Vulkan1` pass ends with what it does not cover, above the verdict. This is
the line's current form, an excerpt (a run prints one such line for each greedy
configuration and splitter cap; the recorded runs above printed one line for the
device, before the bound was read from the run); `<cap>` is the splitter's cap
the run reported:

```text
not exercised (the verdict says nothing of these):
  Qwen3-0.6B-Q4_K_M.gguf gpu: the run's backend allowed a chain of 1 (the submit splitter's cap is <cap> after measuring), so its production greedy decode is one replay per token and no chained run is compared
verdict:  PASS
```

With `--set device.ubatch=64` the two runs whose configuration sets the chunk
height say that they did not run at 64, and the others ran at it:

```text
gpu-ub32 (Int8)
  ran with device.ubatch = 32, not the 64 that was set: this configuration sets it
```

The last row is how the command was shown to fail: a 4-bit V cache on the device
against the reference's shipped f16 one puts the int8-free runs' worst KL at
0.134, against a bound of 8.5e-5, and the Int8 smoke rows over too; the greedy
check fails as well, with no line of its own (with that cache each generation of
the `gpu` and `gpu-float` configurations made no decode recording, and the
failure list says so for every prompt). `gpu-kv-q8-float` still passes there,
and says why: `ran with kv.type_v = Q8_0, not the Q4_0 that was set`. A model
with no row exits 1 with the error naming it, whether it is in the cache
(`unsloth/Qwen3-1.7B-GGUF:Q4_K_M`, which had no row then) or named by an
explicit file of a repository that is not (`…:Some-Model-Q4_K_M.gguf`, refused
with nothing fetched); `--against gpu` exits 2, `--dev cpu` exits 1. On
`Vulkan0` a run takes about 75 s (the forced runs 49.4 s, the greedy check 25.1
s), on `Vulkan1` about 160 s (81.4 s and 76.6 s).

**What it does not do.** It has no watchdog and no host-memory check (the tests
have both: a hang is the user's to interrupt, and on an integrated GPU the model
must fit beside the reference in host memory). It checks one device per run. It
runs on Vulkan only. What it leaves otherwise is what the gate leaves
([`tolerance-gate-blind-spots`](../backlog/tolerance-gate-blind-spots.md)).

## The exact and cosine GPU tests: what G4 did with each

Why they were retired, as phase 11 of the plans recorded it on 2026-11-23
(`docs/plan/11-cpu-bit-identical.md`, last present at `90540239`; G4 is that
plan's slice, and "this section" below means the plan's §6, not this page):

**The exact-token GPU goldens** are retired from gating in favour of the
tolerance test, since tunable kernels let each device choose parameters that
change bits and contributors cannot bless hashes for their own devices. The
forced runs do not exercise the replayed and the chained decode, which those
goldens did, so a golden goes only where the model's gate case also runs the
greedy check: the chained and the replayed decode against the per-token path on
the same device, bit for bit, and the greedy tokens against the reference
outside near ties. One command for hardware nobody has seen, a new driver or a
changed tuning parameter: `infr tune check <model>` (`--against cpu-reference`,
the default and the only reference; done 2026-11-23). It runs the gate's own
evaluation, the teacher-forced comparison and the greedy check, on a model that
has rows in the table, under the tuning in effect, and prints every limit with
the measured value and pass or fail
([`testing/gpu-tolerance.md`](../testing/gpu-tolerance.md), "The command"). The
op-level families this section first named for it are not in it: they are test
binaries of `infr-vulkan`, which a shipped binary cannot run
([`tolerance-rows-by-content`](../backlog/tolerance-rows-by-content.md)).

Before G4 (above) the GPU side of `crates/infr-llama/tests/cpu_backend.rs` (now
`cpu_backend/`) was held by exact hashes of generated text, exact tokens against
the CPU reference and whole-vocabulary logit cosines against the CPU. This is
every one of them, the path it exercises, whether the tolerance gate exercises
that path, and what was done (2026-11-23). "Production greedy" is
`generate_dense_vulkan`: the batched prefill where the model has one, then the
decode the model takes (chained on a device that chains, else one replay of a
single recording per token, else the static per-token path). A test is retired
only where the gate runs the same path on the same model file; everything else
is in place, unchanged, with what it would take.

**Retired**, each now covered by the model's `gpu_seam_tolerance_*` test: its
forced runs score the batched prefill's rows and the per-token decode's against
the table, and its greedy check holds the chained and the replayed decode to
that per-token path bit for bit and the greedy tokens to the CPU reference
outside near ties.

| Test                                   | Model file            | Asserted                                  | Path                                                                               | Now covered by                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                |
| -------------------------------------- | --------------------- | ----------------------------------------- | ---------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `gpu_seam_golden_qwen3`                | Qwen3-0.6B Q4_K_M     | hash of the greedy text, two chat prompts | production greedy on the shipped int8 kernels                                      | `gpu_seam_tolerance_qwen3`: `gpu`, `gpu-ub32` (Int8), `gpu-float*` (Float), `gpu-kv-q8-float` (KvQ8); greedy check on `gpu`, `gpu-float` and `gpu-kv-q8-float`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                |
| `gpu_seam_flash_matches_cpu`           | Qwen3-0.6B Q4_K_M     | a common prefix with the CPU reference    | flash-attention batched prefill of a prompt over 64 tokens, then the greedy decode | the same test: its long prompt prefills in one default chunk through `attn_flash_warp` and `attn_flash_combine` (the kernel list of a `gpu` run, `INFR_TOL_ROWS=1`), or `attn_flash_sg` where a row sets `attn_flash.sg_rows` (RDNA4 under RADV, discrete RDNA3 under RADV and AMD Windows), or `attn_flash_own` where a row sets `attn_flash.row_own`, or `attn_flash_warp_bm32` where `attn_flash.force_bm32` applies, and every one of its rows is scored. Its keys stay below `attn_flash.min_kv`, so it runs one split: the split-K flash prefill is not covered at the model level ([`split-k-flash-tolerance`](../backlog/split-k-flash-tolerance.md)) |
| `gpu_seam_matches_cpu_ernie4_5`        | ERNIE-4.5-0.3B F16    | exact tokens against the CPU reference    | production greedy, float weights                                                   | `gpu_seam_tolerance_ernie_f16` (Float), with its greedy check                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 |
| `gpu_seam_matches_cpu_ernie4_5_q4_k_m` | ERNIE-4.5-0.3B Q4_K_M | exact tokens against the CPU reference    | production greedy, int8 kernels                                                    | `gpu_seam_tolerance_ernie_q4` (Int8 and Float), with its greedy check                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         |
| `unified_qwen35_gpu_seam_matches_cpu`  | Qwen3.5-0.8B Q4_K_M   | exact tokens against the CPU reference    | production greedy through the DeltaNet layers and the gated attention              | `gpu_seam_tolerance_qwen35` (Int8 and Float), with its greedy check                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           |
| `gpu_seam_matches_cpu_lfm3`            | LFM3-1.7B F16         | exact tokens against the CPU reference    | production greedy; the short convolution's history through prefill and decode      | `gpu_seam_tolerance_lfm3_f16` (Float), with its greedy check                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  |
| `gpu_seam_matches_cpu_lfm3_q4_k_m`     | LFM3-1.7B Q4_K_M      | exact tokens against the CPU reference    | the same on the quantized kernels                                                  | `gpu_seam_tolerance_lfm3_q4` (Int8 and Float), with its greedy check                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          |

What was lost with them, stated plainly:

- **The exact prompts and lengths.** The golden generated 32 and 48 tokens after
  two chat prompts; the greedy check generates 33 after three plain prompts and
  one chat prompt. No generation is 48 tokens long any more.
- **The text hash end to end.** The golden hashed detokenized text, so it also
  held the tokenizer's decode of the GPU's tokens; the greedy check compares
  token ids. The CPU goldens still hash detokenized text of the same models.
- **Exactness against the CPU on a chosen prompt.** The exact-token tests failed
  on any difference from the reference; the token rule lets a near tie pass,
  which is the point, and catches far less than a hash through tokens alone
  ("The greedy check" has what it misses).
- **Red paths shown on the old tests** (a Vulkan rope base cut 1000×, a halved
  attention scale, LFM3's history rebuild) have not been shown again on the gate
  cases.

What is kept that a first look might count as lost: special tokens through the
device's embedding gather (the chat prompt of the greedy check), a generation
that ends on its end token, and the hand-off from a chained submit to a single
replay (the 9-token ERNIE test drove it; `GREEDY_STEPS` does now). Every row
these replacements rest on was set on Windows (`TABLE`'s provenance), and the
greedy check's bit-for-bit half needs no row; the greedy check itself has run
under RADV only.

In the tables below, "here" is the Linux machine's `Vulkan0` gate of 2026-11-23,
run with every test's output: **ran** means the test printed no `skip:` line and
passed, **skipped** that it printed one (the model file is not in the cache
unless another reason is given) and so counted as passed without running.

**Kept, an exact hash:**

| Test                       | Model file           | Path                                                                                                        | Here                                                                                                                                      | Why it stays                                                                                                                                                                                                                                                  |
| -------------------------- | -------------------- | ----------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `gpu_seam_golden_qwen3moe` | Qwen3-30B-A3B Q4_K_M | production greedy of a real MoE model: batched GPU-routed prefill on the int8 expert GEMMs, then the decode | ran: 3.2 s for its 8 tokens. Both of its early returns print `skip:` and neither did; past them it asserts the hash of the generated text | No real MoE model has a row, and what its Int8 routing check should be is undecided ([`tolerance-gate-blind-spots`](../backlog/tolerance-gate-blind-spots.md)). It is the one text hash left, and a tuning change that moves its tokens still has to bless it |

**Kept, exact tokens against the CPU** (`seam_vulkan_matches_cpu` unless noted).
What retires each is in [plan 60](../plan/60-retire-exact-tests.md); the greedy
check then comes with the case.

| Test                                                             | Model file                   | Path beyond production greedy                                                               | Here         | Note                                                                                                                                                                                                    |
| ---------------------------------------------------------------- | ---------------------------- | ------------------------------------------------------------------------------------------- | ------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `gpu_seam_matches_cpu_gemma3`                                    | gemma-3-1b Q4_K_M            | sliding-window layers, dual rope, sandwich norms                                            | ran          | Its model has rows and `gpu_seam_tolerance_gemma3` runs its path, but those rows are measured, not computed, so it waits for the emulated gate                                                          |
| `gpu_seam_matches_cpu_gemma3_q2k_iq4nl`                          | gemma-3-1b Q2_K              | the IQ4_NL GEMM family and its decode GEMV                                                  | ran          | A common prefix, not equality                                                                                                                                                                           |
| `gpu_seam_matches_cpu_qwen2`                                     | Qwen2.5-0.5B Q4_K_M          | q/k/v biases                                                                                | ran          | Measured on Windows, no row: its float prefill is twenty times further than the other Qwens' ([`tolerance-gate-blind-spots`](../backlog/tolerance-gate-blind-spots.md))                                 |
| `gpu_seam_matches_cpu_qwen3_iq4xs`                               | Qwen3-0.6B IQ4_XS            | the IQ4_XS kernels                                                                          | skipped      |                                                                                                                                                                                                         |
| `gpu_seam_matches_cpu_qwen3_q2k`                                 | Qwen3-0.6B Q2_K              | the Q2_K and Q3_K kernels                                                                   | skipped      |                                                                                                                                                                                                         |
| `gpu_seam_matches_cpu_qwen3_q8_0_i8coopmat`                      | Qwen3-0.6B Q8_0              | the int8 cooperative-matrix Q8_0 prefill GEMM (`gemm.i8_coopmat_q8`)                        | skipped      | An opt-in kernel                                                                                                                                                                                        |
| `gpu_seam_bf16_matches_cpu`                                      | Qwen3-0.6B BF16              | bf16 projections converted to f16                                                           | skipped      | Against the production CPU, not the reference                                                                                                                                                           |
| `gpu_seam_matches_cpu_llama`                                     | Llama-3.2-1B Q8_0            | interleaved rope, its replayed f16 rope                                                     | skipped      | The cache here holds the Q4_K_M file only, which this test does not load; the Q4_K_M file was measured on Windows (the three-way table) and has rows since 2026-11-29 ("The table"), the Q8_0 file none |
| `gpu_seam_matches_cpu_smollm3`                                   | SmolLM3-3B Q4_K_M            | NoPE layers; the static decode, which records nothing                                       | ran          | Measured on Windows, no row                                                                                                                                                                             |
| `gpu_seam_matches_cpu_gemma4`                                    | gemma-4-12b Q4_K_M           | heterogeneous head widths                                                                   | ran          |                                                                                                                                                                                                         |
| `gpu_seam_matches_cpu_gemma4_e2b`                                | gemma-4-E2B Q4_K_M           | per-layer token embeddings (no chain)                                                       | ran          | Its prompt takes no batched prefill, so a forced run would score its decode rows only                                                                                                                   |
| `gpu_seam_matches_cpu_ernie4_5_moe_tokens`                       | ERNIE-4.5-21B-A3B Q4_K_M     | a real MoE model on its own routers                                                         | ran          | Measured forced along the reference's routing, no row ([`tolerance-gate-blind-spots`](../backlog/tolerance-gate-blind-spots.md))                                                                        |
| `gpu_seam_paged_moe_matches_resident_and_cpu`                    | Qwen3-30B-A3B Q4_K_M         | paged expert cache, one-row prefill chunks, against the resident run and the CPU            | ran          | A paged MoE model cannot be forced ([`tolerance-gate-blind-spots`](../backlog/tolerance-gate-blind-spots.md))                                                                                           |
| `gpu_seam_paged_moe_matches_scout_oracle`                        | Llama-4-Scout                | paged expert cache with real eviction, against a recorded prefix                            | skipped      |                                                                                                                                                                                                         |
| `gpu_seam_dense_stream_matches_resident_and_cpu`                 | Qwen3-1.7B Q4_K_M            | streamed dense weights, against the resident run and the CPU                                | ran          | The GPU-against-GPU half needs no row                                                                                                                                                                   |
| `gpu_seam_dense_stream_matches_resident_qwen3_14b`               | Qwen3-14B Q8_0               | the same on the fused q/k/v form                                                            | not run      | The gate filter leaves it out (`not test(qwen3_14b)`), and the file is not cached here                                                                                                                  |
| `system_placement_disables_paging_and_streaming_and_matches_cpu` | Qwen3-1.7B Q4_K_M            | system placement with paging and streaming off, against the production CPU and device-local | not recorded |                                                                                                                                                                                                         |
| `mtp_head_cpu_vulkan_parity`                                     | Qwen3.5-4B (UD-Q4_K_XL, MTP) | the MTP head's draft ids, CPU against Vulkan                                                | ran          | No forced run drives the head                                                                                                                                                                           |

**Kept, a whole-vocabulary logit cosine against the CPU**
([`vocab-cosine-tests`](../backlog/vocab-cosine-tests.md): such a cosine cannot
separate a match from a mismatch; each also asserts something else):

| Test                                           | Model file                  | Path                                                                             | Here    | Why it stays                                                                                                                                                                                                                                    |
| ---------------------------------------------- | --------------------------- | -------------------------------------------------------------------------------- | ------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `gpu_seam_kv_q8_tracks_cpu`                    | Qwen3-0.6B Q4_K_M           | the q8_0 KV cache, coupled and on one side only                                  | ran     | Only the coupled cache has a row (KvQ8, which the gate and the greedy check run); the one-sided ones have none                                                                                                                                  |
| `gpu_seam_kv_formats_track_cpu`                | Qwen3-0.6B Q4_K_M           | every other KV cache format                                                      | ran     | No row below 8 bits, and turbo3's distance is unexplained ([`tolerance-gate-blind-spots`](../backlog/tolerance-gate-blind-spots.md))                                                                                                            |
| `gpu_seam_int8_prefill_tracks_cpu`             | Qwen3-0.6B Q4_K_M           | the int8 cooperative-matrix K-quant prefill GEMM, with a check that it ran       | skipped | Skips because that GEMM does not run under RADV (the `gemm_i8cm_kq` RADV paragraph in `docs/kernel-tuning/gemm.md`), not for a missing file. Qwen3's Int8 row scores the same prefill wherever the kernel runs, which could not be checked here |
| `gpu_seam_matches_cpu_ernie4_5_moe`            | ERNIE-4.5-21B-A3B Q4_K_M    | a real MoE model's prefill, last row                                             | ran     | No real MoE row ([`tolerance-gate-blind-spots`](../backlog/tolerance-gate-blind-spots.md))                                                                                                                                                      |
| `gpu_seam_matches_cpu_qwen35moe`               | Qwen3.6-35B-A3B             | the same on the DeltaNet skeleton                                                | skipped | [`vocab-cosine-tests`](../backlog/vocab-cosine-tests.md)                                                                                                                                                                                        |
| `gpu_seam_matches_cpu_diffusion_gemma`         | DiffusionGemma-26B-A4B      | causal prefill, last row                                                         | skipped |                                                                                                                                                                                                                                                 |
| `gpu_seam_matches_cpu_diffusion_gemma_denoise` | DiffusionGemma-26B-A4B      | a canvas denoise step                                                            | skipped | A forced run does not drive a denoise step                                                                                                                                                                                                      |
| `gpu_seam_matches_cpu_bitnet`                  | bitnet-b1.58-2B-4T (`i2_s`) | prefill at 6, 64 and 512 tokens, last row, with top token and largest difference | skipped | That run predates this form of the test. No row (`docs/models/bitnet.md`)                                                                                                                                                                       |
| `gpu_seam_matches_cpu_deepseek2`               | DeepSeek-V2-Lite            | MLA attention and MoE prefill, last row                                          | skipped |                                                                                                                                                                                                                                                 |
| `gpu_prefill_matches_llama_debug_dump`         | a llama.cpp dump's model    | prefill against llama.cpp's logits                                               | skipped | Skips without `INFR_LLAMA_DUMP`. Not a comparison with the CPU: llama.cpp comparisons stay tolerance-based (`internals/math.md`, "What stays tolerance-based")                                                                                  |

Recorded 2026-11-13, on Qwen3-0.6B, when the Vulkan KV-format tests
(`gpu_seam_kv_q8_tracks_cpu`, `gpu_seam_kv_formats_track_cpu`) were read and
probed: each format's last-row logits must differ from the Vulkan f16 cache's
and reach a per-bit-width cosine floor against the CPU reference running the
same format.

- **An f32 cache is exempt from the "differs from f16" half, by design.**
  Vulkan's attention is f16. The f32 cache is written by `store_kv_f32_from_f16`
  for K (the f16 rope output) and `store_kv_f32` for V
  (`store_kv_dense_kernel`), and read back through the `store_f16` cast into the
  f16 scratch (bf16 goes through `dequant_kv_f16` instead). So the f32 cache
  holds K at f16 precision and V's cast to f16 moves from the write to the read;
  its logits equal the f16 cache's bit for bit on every prefix, observed on both
  GPUs. `store_kv_dense.comp` calls this a storage choice bounded by the f16
  query precision. An f32 KV cache on Vulkan therefore costs twice the f16
  memory and changes no logit — not a bug, but worth knowing before recommending
  it.

- **A uniform scale error of a few percent passes** (all on the integrated GPU).
  Inflating the GPU-stored block scale by 5% left the worst cosine at 0.9690 for
  a q4_0 V cache (floor 0.95) and 0.9952 for coupled q8_0 (floor 0.98). By 25%
  both fail: q4_0 at 0.9421 on the 31-token prefix, q8_0 at 0.9656 on the
  31-token prefix (the first prefix under each floor; the run stops there). The
  floors sit under what correct caches reach — turbo3 0.9722 on the 7900 XTX,
  iq4_nl 0.9749 and turbo2 0.9581 on the integrated GPU — so a smaller error is
  inside one row's noise.

- **`K=turbo2` is far from the CPU on both GPUs.** A throwaway diagnostic
  (2026-11-13) compared `prefill_logits_vulkan` with `prefill_logits_cpu` on
  prefixes of `kv_check_prompt` (40, 70 and 80 tokens): `K=turbo2` with an f16 V
  scored a logit cosine of 0.5 to 0.74 on both GPUs, against 0.94 to 0.99 for
  `V=turbo2` with an f16 K. That is the "K needs more precision than V" rule,
  and `K=turbo2` is not a configuration any test runs; recorded so the number is
  not rediscovered as a GPU bug.

**Not in scope, unchanged:** the GPU-against-GPU comparisons (session reuse and
prefix sharing against a fresh prefill, paged and streamed against resident,
replay against static for DiffusionGemma, the multi-GPU splits against one
device, the MTP draft chain against its per-step form), the tests that count
decode recordings (`*_decode_replays_from_one_recording`), and the synthetic
models' Vulkan-against-CPU tests (`gpu_synthetic_*`, `synthetic_lfm3_vulkan_*`),
which bound a logit difference on a fixture rather than hash, token or cosine.
`mtp_spec_matches_target_only_greedy` is parked and fails on `Vulkan1` as its
doc comment says; it was not touched.

## Not measured

- **Metal** has no rows in the table and no gate. `measure_metal_tolerance`
  measures it on a Mac: the models of `INFR_TOL_MODELS` with an f16 and a `q8_0`
  KV cache, each against the CPU reference with the same cache. It skips the
  `q8_0` line where the run kept an f16 cache, and a deep prompt the host has no
  memory for. For a routed-expert model `Op::MoeRoute` is also missing on Metal,
  which refuses it by name today. What the gate needs is plan 39's S2. One Mac's
  `q8_0` figures are in
  [Metal](../backends/metal.md#quantized-kv-caches-infr_kv_type_k--infr_kv_type_v).

  ```bash
  INFR_TOL_MODELS=qwen3-0.6b cargo nextest run -p infr-llama --release \
    --test gpu_tolerance --run-ignored all --no-capture \
    -E 'test(=metal::measure_metal_tolerance)'
  ```

- **Windows, for everything routed-expert**: the synthetic MoE's row, its gate
  test, the own-routing check and its planted bugs ran under RADV only.
- **Real MoE models** in the gate (two are measured above, none has a row),
  paged MoE models (a forced run of one is refused), quantized KV caches below 8
  bits, and what the greedy check leaves of the chained and the replayed decode
  (the chained sampler, other chain lengths, Windows): see
  [`tolerance-gate-blind-spots`](../backlog/tolerance-gate-blind-spots.md).
