# GPU logits within tolerance of the CPU reference

The CPU backend gives the same bits on every system, tier, thread count and
prefill chunk height ([`internals/math.md`](../internals/math.md)), so it is the
one reference every GPU is held to. GPU kernels do not reproduce its bits, and
become tunable per device ([plan 10](../plan/10-tunable-kernels.md)), so the
check is a tolerance. This page says how the comparison is made, what it can and
cannot see, and where the tolerances came from. The values themselves live in
one place, `infr_llama::tolerance::table::TABLE`
(`crates/infr-llama/src/tolerance/table.rs`); this page does not repeat them.

## The comparison

**Which limits bind.** A run is held to its model's `TABLE` or `DEEP_TABLE` row,
except on a switched card (`tolerance::switch_over`), where the emulated
reference's shadow gate replaces the row ("The emulated reference", "Two gate
modes").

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
synthetic MoE's case under "Mutations"). So a forced run takes, at every
position it feeds and in every router-selected layer, the experts the CPU
reference selected there, through `Op::MoeFfn`'s `expert_ids` (the path DeepSeek
V4's hash-routed layers take in production: the router still runs and its
probabilities still weight the experts, only the selection is supplied). The
logit rows then compare the two backends' arithmetic under one routing. The
reference run is left to its own routers, and `ForcedLogits::routing` carries
what they selected, with the score every expert was ranked by.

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
  int8: see "Mixing f32 and int8 prefill Linears" below. A device with no packed
  int8 dot (or with `INFR_I8_DOT=0`) takes no int8 arm outside the
  cooperative-matrix tier. Its shipped run is still not the Float run kernel for
  kernel: the Float configuration also sets `mrow = false`, which turns off the
  f32 dequant multi-row GEMV (`native_mrow_*`, 2 to 8 rows) along with the int8
  one, so a chunk in that row band runs other f32 kernels there.
- **KvQ8**: the Float configuration with a `q8_0` K and V cache, scored against
  the CPU reference running the same cache. The GPU quantizes the f16 RoPE
  output and the CPU its f32 value, so the two caches round to different codes:
  two orders above Float on Qwen3-0.6B.

Lane width and the tuning rows: forced wave64 drops the cooperative-matrix
tiers, so its prefill runs other kernels and its own distances; the tuning rows
change the RX 7900 XTX's native prefill and change nothing measured under wave64
(the wave64 rows-off combination was therefore not re-measured after the
first-row split).

## The precision report

For every Vulkan run the gate scores, which data type each phase actually
computed in: plan 23's first slice, the ground the data-type bounds stand on.
Plan 23 S7's shadow whole-model gate (`tolerance::shadow`, below) reads the
report to classify each phase (a mixed one, `mixed()`, at the strictest fixed
limits of its types), alongside today's `TABLE` rows (and gates opt-in YaRN
float runs directly).

**Where the tags come from.** The Vulkan backend tags a dispatch where it
chooses the kernel, never from a kernel name afterwards. The adapter opens each
graph op before lowering it, with the op's role (a projection: `Linear` and a
routed-expert FFN's expert GEMMs in `MoeFfn`; a router: `Part::Router` of
`MoeFfn`, or a router lowered on its own in `MoeRoute`; attention: `Attention`,
`Mla`; a KV store: `WriteKv`) and the KV cache formats it touches. Every
recorder dispatch is marked where its kernel is chosen: one of matrix or
attention arithmetic with its precision (`Recorder::math`), one that only rounds
what it writes with that rounding (`Recorder::rounds`, or
`Recorder::rounds_tail` where it writes several buffers: an activation quantize,
an f16 store, a KV store or dequantize), any other as neutral
(`Recorder::neutral`: a split-K reduce, a softmax combine, a router's top-k).
The recorder's dispatch chokepoint files each dispatch under the open op and the
phase the runner last marked (`Backend::op_phase`, which the dense runner calls
before the batched prefill, before the per-token forwards, and around a
DiffusionGemma canvas denoise step, `Phase::Denoise`; it is backend state, so a
forward recorded on another path, an MTP verify say, is filed under the phase
set last). A producer that writes the KV cache itself, absorbing the `WriteKv`
after it (`Rope`/`QkNormRope → WriteKv`, `QkNorm → WriteKv`, or the
`Rope → QkNorm → WriteKv` chain; `infr_core::fusion`'s `kv_write` peephole), is
filed as that `WriteKv`, under its index: the graph still holds the store, and
an emulated reference (below) has to find it. Every other op is not filed at
all: norms, RoPE, activations, residual adds, sampling; the recurrent ops
(DeltaNet, short convolutions); DeepSeek's lightning indexer and compressed
pooling, whose scores only select keys and pool rows; and the hyper-connection
mixes, small weighted sums of the residual streams. Their dispatches are only
counted ("The kernel inventory", below). A dispatch of a Linear or attention op
that carried neither mark is kept as **untagged** with its kernel, also beside
tagged dispatches of the same op, and so is such an op none of whose dispatches
carried a data type: a kernel added without its mark shows instead of reading as
one without arithmetic.

**The summing order.** A dispatch may also declare the order its kernel sums in
(`DispatchTag::order`, `infr_core::emulate::order::ReduceOrder`), filed beside
the precision per op, part and forward (`OpEntry::orders`). Kernels of one part
that sum in different orders are not a conflict. It has two parts:

- **The kernel's**, read from the shader: the lane count and the block term
  (`Int8Order`). `precision_table::Row::orders` states it per stem, the recorder
  states it again (`mmv_mrow_order`), and `check_tag` refuses a declared order
  whose kernel part its row does not state.
- **The driver's**, measured: the `Form` each block term is computed in, since
  no sum in these shaders is `precise` (`Int8Reading`, `precision.rs`). RADV on
  RDNA2, RDNA3 and RDNA4 fuses every multiply-add of the accumulate:
  `fma(s·dA, I, acc)` for a format with no minimum,
  `fma(−m, sA, fma(s·dA, I, acc))` for Q4_K, and
  `fma(dA, fma(s₁, I₁, s₀·I₀), acc)` for Q6_K's two scales. The reading also
  carries the order `quant_q8`'s subgroup add sums a block in (`BlockSum`): the
  plain quantizer's scale is an f32, so its stored `sact` depends on it, and a
  kernel reads `sact` as the factor of a Q4_K block's minimum. It sits in the
  int8 order, not on the quantizer's dispatch, because that dispatch carries no
  precision to file beside, and consecutive Linears of one input share the
  quantized activations it wrote under the first of them.

Only the int8 `native_mmv_mrow` builds over Q2_0, PQ2_0, Q4_0, Q5_0, Q8_0, Q4_K
and Q6_K declare one, and only on a device with a measured reading
(`int8_reading`): RDNA2, RDNA3 and RDNA4 under RADV, at 32- or 64-wide
subgroups, not on the wave64 path. Every other dispatch and device files none.

**What the emulated reference computes in it** (plan 41 S1,
`crates/infr-cpu/src/emulation/int8_arm.rs`). A dense Linear whose kernels all
declared one order is computed as they compute it, by the evaluators the
per-kernel tests hold the GPU to: the quantizer's codes, scales and block sums
(summed in the declared `BlockSum`), the weight's codes, the exact integer dot
of each block, the block term in the declared `Form` with a Q4_K minimum against
the stored sum, over the declared lanes and tree. A Linear with a kernel that
declared no order, kernels that declared two, a routed-expert FFN, its router
and a lone router keep the f32 dot over the decoded activations. So do all the
floor's runs: the gate computes in the declared orders in one run of its own,
the one the GPU is scored against ("The per-row `kl_max` floor", below).

**The orders bit for bit** (plan 41 S1,
`crates/infr-vulkan/src/kernel_precision/int8_order.rs`):

- `int8_mmv_reproduces_its_order_bit_for_bit` runs every `native_mmv_mrow` build
  whose row states an order, on what the real `quant_q8` makes of activations
  that are not its fixed points, and holds each output to the host evaluator in
  the lanes and form the dispatch filed, from the codes, scales and sums read
  back from that run. On each input set by itself, every other enumerated form,
  lane count and tree must differ from the GPU on some output, except, for Q2_0
  and PQ2_0, the form that is the filed computation written another way (below).
  A failure names the candidates that match every output. On a device whose
  subgroup tree is measured but whose form is not, it prints those candidates
  per build as `UNMEASURED` and counts no build as run, so its last line reads
  `RAN 0 of` the builds. The Q4_0 and Q5_0 inputs align some blocks' activations
  and weight codes: with random codes their integer dots are small enough that
  `s·(dA·I)` and `(s·dA)·I` are the same f32 on every output. For Q2_0 and PQ2_0
  the two are one computation on any input, so they are not held apart: `s` and
  `dA` are f16, so `s·dA` is exact (at most 22 significant bits), and a dot is
  under 2^13 in magnitude, so `dA·I` is exact too; each form rounds once, the
  same exact product. Every format without a block minimum also runs an input
  set with an outlier in each activation row (`input_sets`; such a block's
  stored sum can be past f16's range, which Q4_K's minimum term reads), and a
  weight code shifted by one in the weight's bytes, at the smallest nonzero
  product, must change some output.
- `quant_q8_block_sums_are_the_subgroup_adds_tree` holds `sact` to the tree a
  subgroup add combines in, on blocks where element order and a halving tree
  store another f16. The emulated quantizer sums in element order, and in the
  adjacent tree where a declared int8 order says so.
- `quant_q8_lo_block_sums_equal_the_emulation` holds `sact` and `slo` to the
  emulation. The two-code build's scale is an f16, so its sums are exact and no
  order changes them, except for a block whose scale is past f16's range, which
  `f16_read_ceil` leaves unrounded; the inputs have none.

The first two need a measured subgroup tree (`measures_subgroup_tree`). A test
of the two that checked or read nothing skips or fails by what there was to
measure (`on_nothing_checked`). It prints `SKIPPED` with no device, where
nothing consumes the output (no accelerated packed int8 dot for the GEMVs;
neither that nor an int8 cooperative matrix for `quant_q8`), on the wave64 path
and under any driver whose tree is not modelled. It fails under RADV on a
generation `measures_subgroup_tree` lists, and on an AMD generation it does not
list that has the dot. The GEMV builds pin no subgroup width, so a pass holds at
the width the driver picks, which each line prints from a probe of an unpinned
pipeline of the same workgroup size.

**The measured reading: RADV on RDNA2.** Raphael iGPU (Ryzen 9 9950X3D), RADV
Mesa 26.3.2, 2026-12-23, `a4b7e8cd` plus the change that added these tests:

```bash
INFR_DEV=Vulkan1 cargo nextest run -p infr-vulkan --lib --release --locked \
  --run-ignored only --test-threads 1 --no-capture --no-fail-fast \
  -E 'test(kernel_precision::int8_order)'
```

- GEMVs: `RAN 38 of 38 int8 GEMV builds`. Every build printed a 64-wide subgroup
  and no output differing from the filed order; over every build, the other
  candidate closest to the GPU differed on 26 outputs at the fewest.
- `quant_q8`, pinned to 32 lanes, blocks whose `sact` differs, of 64: element
  order 35, adjacent tree 0, halving tree 32.
- `quant_q8_lo`, pinned to 32 lanes: all 64 blocks equal the emulation in `sact`
  and `slo`.

**The measured reading: RADV on RDNA3.** RX 7900 XTX, RADV Mesa 26.3.2,
2026-12-23, the tree of `422446bf`, whose code is that of `6250fd53`, by the
command above with `INFR_DEV=Vulkan0`:

- GEMVs: every output of all 38 builds matched exactly one candidate, at a
  64-wide subgroup, and the forms are RDNA2's: `fma(s·dA, I, acc)` for Q4_0,
  Q5_0 and Q8_0, the minimum taken after with both multiply-adds fused for Q4_K,
  and the outer and second-half multiply-adds fused for Q6_K.
- `quant_q8`, pinned to 32 lanes, blocks whose `sact` differs, of 64: element
  order 35, adjacent tree 0, halving tree 32.
- `quant_q8_lo`, pinned to 32 lanes: all 64 blocks equal the emulation in `sact`
  and `slo`.

As for RDNA2, that other RDNA3 parts, other Mesa versions and the other subgroup
width compute the same is assumed, not measured.

**The measured reading: RADV on RDNA4.** RX 9060 XT, RADV Mesa 26.3.1,
2026-12-23, main at `59082488` with `AmdRdna4` added to `measures_subgroup_tree`
alone, at a 64-wide subgroup:

- GEMVs: every output of all 38 builds matched exactly one candidate, and the
  forms are RDNA2's.
- `quant_q8`, pinned to 32 lanes, blocks whose `sact` differs, of 64: element
  order 35, adjacent tree 0, halving tree 32.
- `quant_q8_lo`: all 64 blocks equal the emulation.

That run was made before the reading was filed. With it filed (`1013c600`, the
same card and day), the GEMV test checked all 38 builds, none differing, the
block-sum test passed, and so did `gpu_emulated_reference`. As for RDNA2, that
other RDNA4 parts, other Mesa versions and the other subgroup width compute the
same is assumed, not measured.

**With the 2-bit formats: RADV on RDNA2, RDNA3 and RDNA4.**
`kernel_precision::int8_order` at `45e1b02c`, 2026-12-23, at a 64-wide subgroup,
3 tests passed on every card: the RX 7900 XTX (Mesa 26.3.2), the Raphael iGPU on
two machines (26.3.2 and 26.3.1) and the RX 9060 XT (26.3.1).

- GEMVs: `RAN 52 of 52 int8 GEMV builds` on each.
- Every `native_mmv_mrow_{q2_0,pq2_0}` build (plain, `_m4`, `_m16`, `_m4_res`,
  `_o4`, `_o4_m4`, `_o4_m4_res`): no output differs from the filed order, on the
  `rounding` input set or on the `outlier` one, on any card. For example,
  `native_mmv_mrow_pq2_0_m16` on `rounding`, identical on the RX 7900 XTX, the
  RX 9060 XT and the Mesa 26.3.1 Raphael: 0 of 6450 outputs differ, 6450 sums
  round, and every other candidate differs on at least 1253.
- The thinnest margin, `native_mmv_mrow_q8_0_m4_res` on `outlier`: 0 of 258
  outputs differ, and every other candidate differs on at least 3 (RX 7900 XTX,
  RX 9060 XT and the Mesa 26.3.1 Raphael; not reported for the other).
- `quant_q8`'s `sact`, on the RX 9060 XT and the Mesa 26.3.1 Raphael, blocks
  that differ, of 64: element order 35, adjacent tree 0. `quant_q8_lo`: all 64
  blocks equal the emulation.
- `int8_min_sum_parity`, with its pin, passes on all of them. On the RX 9060 XT
  each format is compared at m=1, on `native_mmv_mrow_*_m4`; m=64 takes a float
  GEMM there and is not compared.

A test-only probe, since removed, run on main at `59082488` on the RX 9060 XT
and a Raphael iGPU (Mesa 26.3.1), also put the worst 2-bit output 0.046 of the
per-op bound from the exact value, which the test does not measure.

**Measured, not declared: AMD's Windows driver on RDNA2 and RDNA4.** Driver
26.11.2 (`AMD_PROPRIETARY`), 2026-12-23: the RX 9060 XT (`Vulkan0`, `AmdRdna4`;
`vulkaninfo` gives its `driverInfo` as "26.11.2 (LLPC)") and the Ryzen 5 7600's
Raphael iGPU (`Vulkan1`, `AmdRdna2`; "26.11.2 (AMD proprietary shader
compiler)"). `vulkaninfo` gives `driverVersion` 2.0.416 on the RX 9060 XT and
2.0.353 on the iGPU. One card per generation, one driver version each, a 64-wide
subgroup: that other parts, driver versions and the other width compute the same
is assumed, not measured.

The tree was main at `a9c56510` with that driver added to
`measures_subgroup_tree` alone, so the test ran instead of skipping, and
`int8_reading` still `None` for it: no order was declared, the GEMV test scored
its default form, printed the candidates that match and counted no build as run
(`RAN 0 of 52`).
`cargo test -p infr-vulkan --lib -- --ignored --nocapture --test-threads 1 kernel_precision::int8_order`
passed 3 tests on each GPU, with 94 `UNMEASURED` lines over the 52 builds on
each.

The forms, by the test's names:

- "as written" is the shader's own expression: `acc + s·dA·I` for Q2_0, PQ2_0,
  Q4_0, Q5_0 and Q8_0, `acc + (s·dA·I − m·sA)` for Q4_K and
  `acc + dA·(s₀·I₀ + s₁·I₁)` for Q6_K. The test's default is that, except for
  Q4_K, where it takes the minimum term off after the add,
  `(acc + s·dA·I) − m·sA`.
- "fma-contracted" is `fma(s·dA, I, acc)`, and "outer and second half fused" is
  `fma(dA, fma(s₁, I₁, s₀·I₀), acc)`: RADV's forms for their formats.
- "as written, dot fused" is `acc + fma(s·dA, I, −m·sA)`, which is not RADV's
  Q4_K form.

For Q2_0 and PQ2_0 the reassociated `s·(dA·I)` is the same computation as
`(s·dA)·I` (above), so the two are not told apart.

On the Raphael iGPU all 52 builds are "as written", each on every output and
input set, and match no other candidate. The first run prints its default form
as "the source's form", so that is what the 42 builds other than Q4_K's show
there.

On the RX 9060 XT, 29 builds match one candidate on every output and input set,
and 23 match none. `_o4*` builds write four outputs per workgroup, over 16
lanes; the rest write two, over 64.

| Formats                       | Builds                                     | Matches               |
| ----------------------------- | ------------------------------------------ | --------------------- |
| Q2_0, PQ2_0, Q4_0, Q5_0, Q8_0 | `_m16`, `_o4`, `_o4_m4`, `_o4_m4_res` (20) | fma-contracted        |
| Q2_0, PQ2_0, Q4_0, Q5_0, Q8_0 | plain, `_m4`, `_m4_res` (15)               | none                  |
| Q4_K                          | every build but `_m16` (9)                 | as written, dot fused |
| Q4_K                          | `_m16` (1)                                 | none                  |
| Q6_K                          | all (7)                                    | none                  |

The test's candidates are each enumerated form of the term (`int8::candidates`)
at the lanes the kernel files, in the adjacent tree; its default form alone at
16, 32 and 64 lanes, in the adjacent, halving and in-turn trees; and the default
form in one accumulator. A second run of the same tree, with a temporary
printing for the unmatched builds, crossed every enumerated form with those lane
counts, trees and the one accumulator. Its `UNMEASURED` lines were the first
run's. What it showed:

- **The 15 builds over Q2_0, PQ2_0, Q4_0, Q5_0 and Q8_0: a form per output.**
  Every even output column is "as written", every odd one "fma-contracted", both
  at 64 lanes in the adjacent tree, on every input set, with no output left
  over. The even column is the workgroup's first accumulator (`acc0` in
  `native_mmv_mrow.comp`), the odd one its second (`acc1`).
- **`q4k_m16`:** every odd column is "as written, dot fused". The even columns
  are nearest that form too, and miss it on 783 of 3250, by at most 64 ulps; 15
  outputs are matched by no crossed candidate.
- **Q6_K, two-output builds:** every odd column is "outer and second half
  fused". The even columns match no candidate, and which one is nearest changes
  with the build and input set.
- **Q6_K, four-output builds:** no output position of the four matches a
  candidate.

The Q6_K figures, `rounding` then `outlier` input set, over all of a build's
outputs. "Misses" counts the outputs the nearest single candidate does not give
and "ulps" is its largest distance. That candidate is "outer and second half
fused" on every two-output row, and differs between the `_o4*` rows and input
sets. "Matched by none" counts the outputs that none of the 60 crossed
candidates gives; it is a lower bound on the unexplained ones, since a candidate
may equal an output by chance.

| `native_mmv_mrow_q6k` | Outputs | Misses     | Ulps      | Matched by none |
| --------------------- | ------- | ---------- | --------- | --------------- |
| plain                 | 3354    | 1042, 509  | 5120, 256 | 96, 93          |
| `_m16`                | 6450    | 1922, 969  | 1024, 512 | 193, 144        |
| `_m4`                 | 1290    | 389, 183   | 512, 64   | 38, 30          |
| `_m4_res`             | 258     | 72, 42     | 224, 34   | 7, 7            |
| `_o4`                 | 3354    | 1963, 1030 | 2048, 512 | 157, 134        |
| `_o4_m4`              | 1290    | 713, 317   | 256, 96   | 72, 47          |
| `_o4_m4_res`          | 258     | 143, 66    | 96, 96    | 14, 11          |

The Q6_K candidates fuse within `dA·(s₀·I₀ + s₁·I₁)` only: forms that distribute
`dA` over the two halves were not tried.

The quantizers, both pinned to 32 lanes, read the same on the two GPUs:
`quant_q8`'s `sact` differs from element order on 35 of 64 blocks, from the
adjacent tree on 0 and from the halving tree on 32, and `quant_q8_lo` equals the
emulation on all 64.

**Why the int8 family's own cases do not see the contraction.**
`int8_mmv_matches_its_emulation` holds an output to an f64 reference within a
bound, and its RMS to a multiple of a floor's: it compares no bits, and a fused
and an unfused sum differ in the last ones. `measure_reduction_orders`' int8
classes compare bits, but on inputs where every leaf is exact, where a fused and
an unfused multiply-add give one sum. Those cases' floors are the source's form
(`Term::form`), which RADV on RDNA2, RDNA3 and RDNA4 does not compute for these
GEMVs; `every_enumerated_int8_form_stays_within_the_multiple_of_the_floor` holds
the fused forms to the same multiple, and no floor or bound was changed. The
other int8 kernel families' forms have not been measured on inputs that round.

**The data types** (`infr_core::precision::Math`), by the shaders that compute
in them:

| Tag                 | What computes in it                                                                                                                                                                                                                                                                                      |
| ------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `F32`               | f32 arithmetic, activations not rounded on the way in: the dequantizing GEMVs (`native_gemv*`), the fp32 GEMMs (`native_gemm_fma`, `native_gemm_kq_fma`), the scalar attention kernels (`attn_kv`, `attn_partial*`, `attn_decode`, `attn_nc_fa`), `mla`                                                  |
| `F16-operand`       | f16 operands, f32 accumulation: the cooperative-matrix GEMMs (`native_gemm_f16*`, `native_gemm`, `native_gemm_warp`, bf16 weights included, whose operands are f16) and attention tiles (`attn_qk*`, `attn_pv`, `attn_pv_warp`, `attn_flash`, `attn_flash_partial`, `attn_flash_warp`, `attn_flash_reg`) |
| `BF16-operand`      | bf16 operands, f32 accumulation: the opt-in bf16 cooperative-matrix GEMM (`gemm_bf16cm.enabled`) and native bf16 dot-product decode GEMV (`gemv.bf16_dot`)                                                                                                                                               |
| `Int8/b32`          | activations quantized in 32-element blocks: `native_mmv*`, `native_gemm_mmq_*`, `native_gemm_dp4a_kq`, `native_gemm_i8cm_*`                                                                                                                                                                              |
| `Int8/b32-outlier`  | the outlier quantizer's expert GEMMs (`quant_q8.experts_hi`)                                                                                                                                                                                                                                             |
| `Int8/b32-two-code` | the two-code tiles (`gemm.mmq_lo`)                                                                                                                                                                                                                                                                       |
| `Int8/row`          | the per-row-scale int8 cooperative-matrix GEMM (`kernels.vulkan.i8_row_scale`)                                                                                                                                                                                                                           |
| `FP8`               | the opt-in FP8 cooperative-matrix GEMMs (`native_gemm_f8cm_q8_0`, `gemm_f8cm.enabled`)                                                                                                                                                                                                                   |

A weight stored narrower than f32 and widened exactly (a dequantized block, an
f16 weight) is `F32`. Attention's operands are not all f32 even there: every
attention kernel but MLA's reads an f16 Q (the runner stores the RoPE output in
f16) and the KV cache in its storage format; the tag says what the kernel's own
arithmetic rounds, and each kernel's precision (below) declares those inputs.
Every Vulkan activation quantizer works on 32-element blocks or whole rows; the
CPU's 256-element blocks have no GPU kernel.

**The precision of each op** (plan 23 S2). Each kernel of matrix or attention
arithmetic declares its full precision where it is chosen
(`infr_core::precision::Precision`, passed to `Recorder::math`), and the data
type above is derived from it. A Linear declares what its activations were
rounded to (`Act`: f32, f16, bf16, FP8, or int8 with its quantizer: the block of
a scale, 32 elements or a whole row; the variant, plain, outlier or two-code;
the type the scale is stored in; the rounding rule, ties to even; and whether
the GEMV quantizes its own input), what its weights became (`Weight`: native f32
stored and read directly without widening (`Weight::F32`), decoded exactly to
f32 (`Weight::Widened`), staged as f16 or bf16 and whether that is exact, the
int8 codes, FP8; for int8 codes, where the kernel takes the activation sum the
weight's minimum multiplies, `MinSum`: a declaration of the kernel whatever
format it runs on, so that a routed-expert FFN's split gate and up GEMMs of two
formats declare alike. Every int8 kernel over a 32-block quantizer declares the
quantizer's stored block sum, which changes a term only on a format with a
minimum per 32-element block: Q4_K, Q5_K, Q4_1, Q5_1, whose kernels read it.
Q2_K's minimum changes every 16 elements and its kernels sum the codes, the
activations' decoded sum, which the declaration leaves alone; the row quantizer
stores no sum, and its GEMM declares none) and what it accumulates in (`Acc`).
An attention kernel declares the type of its Q (f16, as the RoPE that writes it
stores it, except MLA's f32), how it reads K and V (as stored, or decoded from a
quantized cache and rounded to f16 in registers as the dequantize prepass
would), whether it rounds its scores and probabilities to f16, whether it scales
Q and rounds it to f16 again before the product (`q_scaled`: `attn_qk`,
`attn_qk_warp`, whose stored score is then already scaled), and the keys per
block of its online softmax (`kv_tile`: `FLASH_KV_TILE`, the width every flash
kernel that includes `attn_flash_softmax.glsl` has, held by a shader scan;
`None` for a softmax over a whole row). A dispatch that does no arithmetic but
rounds what it writes declares that rounding instead (`Rounds`, through
`Recorder::rounds` or `Recorder::rounds_tail`): an activation quantize with its
quantizer, an FP8 activation or weight repack, an f32 value stored as f16 (a
cast, RoPE, an f16 norm), a KV store with its source rounding and cache format,
a quantized KV cache expanded into an f16 scratch, and the f16 probabilities
between the softmax and P·V. `neutral` is left for dispatches that round
nothing.

The rounding belongs to what is written. A dispatch that writes one buffer is
marked with `Recorder::rounds`; one that writes several names them with
`Recorder::rounds_tail`: how many of its outputs, in binding order, keep full
precision and how many after them it rounds (a fused producer's f32 result, then
its int8 codes, scales and sums). The log refuses a mark whose counts are not
the dispatch's outputs. An output kept in full precision puts no constraint on
what reads it, so a Linear reading a fused producer's f32 result is consistent,
except an int8 GEMM that needs a quantizer's codes and finds none, which is
reported; a GEMV that quantizes its own input reads that result rightly.

Each tag carries its graph (`precision::graph_id`: the graph's op kinds in order
and whether it is an MTP verify forward, so the chunks of one prefill share it
and a verify forward does not) and the op index in it, and for a routed-expert
FFN the part of the op it lowered (`Part`: the router, the experts' gate and up,
their down; `Recorder::op_part`), so a run reports the precision of every op
(`PhaseMath::ops`, by graph and index). Each tag is also filed with the forward
it ran in: the Vulkan backend numbers each execute of a graph in a phase,
recorded or replayed (`PrecisionLog::begin_forward`,
`PrecisionLog::forwards_ran`), and the report carries the numbered tags and, per
graph, how many forwards ran and which of them replayed a recording, filing
nothing (`PrecisionReport::from_forward_tags`, `PhaseMath::graph_forwards`). An
op whose forwards filed anything differently (a precision, a rounding such as a
dequantizing prepass, a KV format) is kept forward by forward
(`PhaseMath::forwards`, by graph, index and forward): the chunks of one prefill
share a graph id, and a short last chunk can take another kernel for the same
op. An op whose kernels declared more than one precision for one part in one
forward, or that violated the router precision contract (a router op declaring
non-f32 arithmetic, or a dispatch claiming a router-marked row with anything
other than f32 activations and f32 weights), is a **conflict**
(`PhaseMath::conflicts`), refused whole and not kept by forward: plan 23's
emulation cannot reproduce it op by op and refuses it. The emulation reproduces
an op kept forward by forward with each forward's own entry: the emulating CPU
backend numbers the forwards of each graph and phase as the log did, and a
forward the report names as replayed takes the last forward before it that filed
the op; any other forward without an entry is refused. The two counts are held
equal: a CPU forward past the GPU run's count for its graph is an error as it
runs, and an emulated run that ends with another count than the GPU run's for
any graph whose ops the report filed is an error
(`CpuBackend::emulated_forwards_check`, called by `forced_run_cpu`). A report
merged over runs keeps each run's conflicts and adds none across runs, since a
short and a long prompt legitimately take different kernels; its forwards are
merged by number, its counts summed, and both describe no one run.

**Checked against the buffers.** The recorder's dispatch chokepoint passes the
buffers each dispatch binds (handle and offset) to the log, which keeps, per
buffer, the rounding its last writer declared, and forgets it when the buffer is
freed (a later buffer may reuse the handle), the host uploads or fills it, or a
buffer copy overwrites it. Each dispatch of arithmetic is held to what wrote its
inputs (`Precision::accepts`, `Precision::needs`): int8 codes must be read by an
int8 kernel declaring the quantizer that wrote them, a non-fused int8 or FP8
kernel must read some quantizer's output, f16-cast activations must be read by a
kernel declaring f16 activations, f16 probabilities by attention declaring them,
and a dequantized KV scratch by attention that reads it as stored. A Linear
dispatch declaring its weight read as stored in F32 (`Weight::F32`) is also held
to the weight the graph declares for the part of the op it runs in (the Linear's
weight, the router's, the experts' gate and up banks, or their down bank): over
a weight of another type it is inconsistent, naming that type
(`Inconsistent::weight`; "read an F32 weight stored Q4K" in the line). A
disagreement is kept as **inconsistent** (`PhaseMath::inconsistent`,
`; INCONSISTENT …` in the line): a mis-tag, or a kernel that does not read what
its declaration says. Matching by buffer rather than by the last quantizer that
ran keeps interleaved plain and outlier quantizers in one forward apart. An
attention kernel that rounds a quantized KV cache to f16 inside itself (the
`-DDEQUANT` flash builds, `attn_partial`'s mainline formats) reads no buffer
that says so, so a source test holds those instead: every shader that does it is
listed, and the recorder methods that build them must declare K and V
`F16Inline`.

**Metal** records no precision: a Metal run reports `precision: None`, and plan
23's emulated reference treats that as no emulation, keeping today's rows (plan
39, S8).

**The emulated reference** (plan 23 S3b and S3c; the gate reports it, below). A
Vulkan run's report becomes a table of roundings
(`infr_cpu::emulation::Emulation::from_report`), and the CPU reference applies
them op by op (`CpuBackend::reference_emulating`, through
`SeamModel::forced_logits_emulated`): each Linear's activations rounded to f16
or bf16 or through the GPU's int8 quantizer, its weights to the operand its
kernel staged, a min-carrying weight's term against the quantizer's stored block
sum where the kernel reads it (`MinSum::Stored`, on a format with a minimum per
32-element block: the dot over the decoded weight, plus each block's minimum
times the stored sum less the decoded activations' sum), a routed-expert FFN's
router, gate/up and down inputs each as declared, each KV store's source before
the cache's quantizer, and each attention op's Q, K, V, scores and probabilities
as its kernel declared them (below). A dense int8 Linear with a declared summing
order is computed in that order, in the kernel's integer arithmetic ("The
summing order", above). The f32 reference's distance to that run is what the
shadow bounds are a multiple of. The rule does not move with a declared order
(the multiple, the class floors, the floor from the six runs), but the offset is
the distance of the modelled arithmetic from the plain CPU, so its value follows
the reference: where a run declares an order (int8 on RADV RDNA2, RDNA3 and
RDNA4) those bounds can move either way, to no lower than the class floors. A
cell that passes only because its offset grew is reported to the owner, not
counted as fixed, and for that the log of a declared run sets both offsets side
by side: to the run computed in the order and to the f32 `Forward`. The run is
built to the GPU run's graph shape (`ForcedLogits::shape`: `combined_gu`,
whether the run fused qwen35's silu-gated RMSNorm into `Op::GatedRmsNorm`
(`gated_rmsnorm`), whether it built an EXL3 model's linears between their
rotations (`native_exl3`), whether a DiffusionGemma canvas step held its norm
and self-conditioning in the graph (`canvas_in_graph`; the CPU otherwise
computes them on the host, and the step's graph would have other ops), and the
prefill chunk height), since the report's ops are indexed in the GPU's graphs,
and a graph, op or part of an op the report did not file is refused when it
executes. A native EXL3 run is emulated over the dense rotated weight (`W_hat`,
the f16 values the trellis kernels decode) between `Op::Hadamard` rotations in
f32 (`Exl3Weights::RotatedF16`); the CPU has no trellis kernel. A run whose ops
declared two precisions in one forward, a dispatch that is inconsistent or
untagged, and FP8 are refused whole.

**Forced routing: refused, and the refusal stands (2026-12-07).** The CPU
computes a routed-expert FFN's router logits even when the selection is supplied
(`Op::MoeFfn::expert_ids`), since the routing weights come from them, and the
emulated run refuses a part the report did not file. By reading
`infr-vulkan/src/adapter.rs` on 2026-12-07: the resident `MoeFfn` arms dispatch
the router under a forced selection too (`moe_topk` only copies the ids) and
file `Part::Router`, and the paged arm refuses `expert_ids` outright, so no
Vulkan run files a forced `MoeFfn` without its router. A fallback that emulated
an unfiled router as f32 was written and dropped: no backend produces the case,
it would also fire for DeepSeek V4's hash-routed layers, and it would turn a
report gap into a number.

**The CPU proving ground** (plan 23 S4). The same machinery runs on the CPU's
own int8 path, in CI with no GPU: `Emulation::cpu_production_int8()` declares
production's activation quantizers, and
`crates/infr-llama/tests/cpu_emulation.rs` holds production to the reference
emulating them on a synthetic quantized llama. Production is the same bits at
every thread count and SIMD tier. Its distance from the emulated reference is
1.2e-3 or less in logits of 2e3 to 3e3 (Q4_K, Q6_K), against 3 to 2e3 from the
f32 reference: 2.5e3 times closer or more, and within a bound of a measured
per-op figure (3.3e-7) times the 15 Linears of a pass times the largest logit.
Four different quantizers, run in the reference mode as proxies for a production
bug, are 265 to 630 times over the emulated bound; the gate's own logit
deviation scores each inside a stand-in for a table row built by the rule above
(worst clean value times 1.5). The figures, and what the emulation does not
reproduce (the order of each dot's sum; a flipped quantizer code, which the
other formats' whole-model distances show), are in
`docs/internals/cpu-activations.md`, "The emulated reference of production".

**In the gate** (plan 23 S3d and S7). `gate::check_cached` (so the
`gpu_seam_tolerance_*` tests and `infr tune check`) sets `Comparison::emulated`
(on a switched card the emulated runs are made whatever it says), and for each
GPU run it makes the emulated reference of that run's own report
(`Reference::emulated_outcome`), forced along the same tokens, routing and KV
format pair as the f32 reference and built to the run's graph shape. It scores
two pairs: the GPU against the emulated reference
(`EmulatedOutcome::Scored::scored`) and the emulated reference against the f32
reference (`EmulatedOutcome::Scored::offset`, the emulated noise floor on that
prompt), plus MoE routing (`EmulatedOutcome::Scored::routing`) when the model is
routed, using per-phase fixed near-tie margins derived from the run's
`PrecisionReport`. The log gets, per configuration, prompt and phase, one block
headed `distance from the GPU, f32 reference against emulated reference:` with
the KL divergence and the logit deviation, worst and mean, of each side by side,
followed by the S7 shadow verdict block (`shadow: PASS`, `shadow: FAIL`, or
`shadow: NOT_EMULATED`), or by `shadow: LEFT_OUT` for a prompt its case does not
emulate.

`python3 scripts/score-gate-log.py <log>` scores a saved log again by the rule
for phases that mix data types (each metric held to the strictest bound among
the phase's types), which the harness applies too: the script gives a log saved
before it did its verdict under the rule. It applies no known-defect entry and
not the run-level vacuity checks. It reads the log of one uninterrupted run of
the short-prompt gate: an interrupted run stays in the file and keeps it at 2
whatever is rerun after it, and a deep or `INFR_TOL_HEAD=last` log has no
`first` line, so it exits 2. It exits:

- **0** when every shadow verdict in the log passes and nothing shows that
  evidence is missing.
- **1** when a phase or a routing check fails, or a prompt was not emulated.
- **2** when no verdict can be given, which wins over 1: nothing to score, a
  line it cannot parse, a block that is not whole, a run with a precision block
  and no verdict, a test aborted, not run or left without its `test result:`
  line, a nextest run without its `Summary` line, a failed test in which nothing
  fails by this rule (a lost device or another harness fault, but also a failure
  of a table row or a stale known-defect entry alone: read its panic), or a
  phase or routing that is `undecided`. A mixed phase is undecided when its
  worst row is over the strict bound but under its order floor (the log holds no
  other row's floor), and its routing when a flip is over the strict near tie
  (the log does not say in which phase).

A model the harness skipped is listed in the summary and is outside the verdict.
So is a run without a verdict whose test then passed, which was scored against
its table only. The script's test is
`python3 -B -m unittest scripts/score_gate_log_test.py`, which CI does not run.

**The shadow whole-model gate** (plan 23 S7,
`crates/infr-llama/src/tolerance/shadow.rs`). On every emulated GPU run,
`tolerance::shadow::evaluate_prompt` judges the GPU's distance from its emulated
reference strictly by the data type the run actually computed in — derived from
its `PrecisionReport` (`ShadowClass::for_phase`), never from its configuration
name or model name:

- `first` and `prefill` take `report.prefill`'s coarsest `MathClass` and whether
  `report.prefill.kv` touched a quantized KV cache.
- `decode` takes the coarsest `MathClass` across `report.prefill` and
  `report.decode` (and whether either touched a quantized KV cache), because
  decode reads the KV cache written during prefill.
- A phase whose Linears mix data types (`PhaseMath::mixed()`, honoring the
  declared f32-router exemption and the F32-stored-weight exemption) takes the
  strictest **fixed** limits among the types present: the KL floors, the top-1
  margin and the routing share. The computed part of a KL limit, the offset
  times `SHADOW_KL_MULTIPLE` (below), comes from emulating the run's own mix,
  not one type of it: where that exceeds the coarsest type's floor, the limit is
  the one an unmixed phase of that type would have at the same offset. Each
  non-exempt Linear's type, with the phase's KV quantization, gives a class, and
  the phase is judged in the finest of those classes instead of the coarsest one
  it ran. No floor below is smaller for a coarser class, so this never loosens a
  bound. This holds for `decode` by its own Linears; an unmixed `decode` still
  inherits from `prefill` as above. Attention, routers and F32-stored Linears do
  not count as types present. The mix is not a failure: it is printed once per
  prompt and phase with its types and kernels (the owner's decision, 2026-12-22:
  "allow a mix that's accurate enough"). The offset still scales the bound, and
  the order floor applies to a mixed phase exactly when it would unmixed, by the
  class it would be judged in then (a decode's includes the prefill's).
- **That is the rule by the owner's decision (2026-12-27).** A mix takes the
  strictest fixed limits among its types, and the offset is that of the run's
  own mix. int8 always rounds more than the float types, so a limit computed
  from the most precise type's offset would fail correct mixes. The cost: a
  small error in the more precise half can hide behind the int8 half's rounding
  at model level, so the per-kernel cases have to catch it.
- On routed-expert models the routing near-tie share is per phase, split where
  the logit rows' decode starts (`shadow::route_score`). The positions of a
  phase that mixes take the strictest share among that phase's own types. The
  positions of a phase that does not mix take the share of the coarsest class
  over prefill and decode together, quantized KV cache included, whatever the
  other phase does. The routing line names both margins and the position they
  change at when they differ. The `TABLE` row's routing check keeps its one
  margin.

For each phase (`first`, `prefill`, `decode`), the KL bounds are the emulated
noise floor times a single fixed multiple (`SHADOW_KL_MULTIPLE = 2.5`), clamped
below by a device- and model-independent per-class floor (`SHADOW_FLOORS`):

- `kl_max_bound = (offset_kl_max * 2.5).max(floor.kl_max)`
- `kl_mean_bound = (offset_kl_mean * 2.5).max(floor.kl_mean)`

| Class          | Phase   | `kl_max` floor | `kl_mean` floor | Top-1 near tie (nats) | MoE route margin (`× 1/n_experts`) |
| -------------- | ------- | -------------- | --------------- | --------------------- | ---------------------------------- |
| `F32`          | all     | `5.0e-5`       | `1.0e-5`        | `0.25`                | `0.10`                             |
| `F16-operand`  | all     | `1.0e-4`       | `2.0e-5`        | `0.25`                | `0.25`                             |
| `BF16-operand` | all     | `1.0e-3`       | `2.0e-4`        | `1.00`                | `0.50`                             |
| `KV8`          | `first` | `1.0e-3`       | `5.0e-4`        | `1.00`                | `0.50`                             |
| `KV8`          | steady  | `5.0e-3`       | `1.0e-3`        | `1.00`                | `0.50`                             |
| `Int8`         | `first` | `1.0e-2`       | `5.0e-3`        | `1.50`                | `0.50`                             |
| `Int8`         | steady  | `1.0e-2`       | `2.0e-3`        | `1.50`                | `0.50`                             |
| `FP8` (resv.)  | `first` | `1.0e-2`       | `5.0e-3`        | `1.50`                | `0.50`                             |
| `FP8` (resv.)  | steady  | `1.0e-2`       | `2.0e-3`        | `1.50`                | `0.50`                             |

**The per-row `kl_max` floor** (plan 23 S9). A GPU accumulates each Linear's dot
over K in an order of its own, and its compiler may or may not contract each
multiply-add into an FMA (GLSL contracts `a * b + c` unless the variable is
`precise`). Both are freedoms a valid kernel has, on the same rounded operands.
At an ill-conditioned row the last f32 bits of a Linear output decide an f16
rounding downstream, so two valid choices land a row that far apart, and one
emulated order cannot predict where the GPU's will. So the emulated reference is
run once in each order of `infr_cpu::emulation::SumOrder::ALL`, each cached
under its own key and none computing in a declared order
(`Emulation::without_declared_orders`):

- `Forward`, the CPU's default, which the GPU run is scored against unless the
  run declared a summing order: for a quantized dtype or a table that rounds
  anything, the reference arm's `Dots::dot` (eight accumulators over K, each
  product fused into its add); for F32, F16 and BF16 weights under an identity
  table, the production float arm;
- `Reversed`, the same `Dots::dot` over operands reversed along K;
- four unfused orders that round each product to f32 before adding it:
  `Pairwise` (aligned balanced trees, smallest block added first), `LaneTree64`
  (the `native_gemv` shape), `Blocked32` and `Strided8`.

The set therefore spans accumulation orders and product contraction, not
summation order alone. Compensated (Kahan) summation is not in it: no GPU kernel
here uses it. The floor at row `r` is the largest KL between any two of the runs
at `r`, by the gate's own KL metric, phase by phase (each pair scored in one
direction, the earlier order as the reference). A row passes the `kl_max` check
when

- `kl_r <= max(kl_max_bound, floor_r)`.

A GPU row may sit as far from the emulation as the farthest pair of valid
emulated choices at that row, and no further. There is no multiple and no fitted
constant: `SHADOW_KL_MULTIPLE` stays on the bound only. The orders apply to the
emulated Linear dots the emulating CPU backend computes through its reference
arm; attention, the norms, the MoE router Linear (`moe_router_emu`), the
routed-expert Linears and the MLA, DeltaNet and indexer dots keep their own
sums. That is enough to move f16 roundings downstream.

Where the GPU run declared a summing order, the GPU is scored against a seventh
run that computes in it, and the offsets, bounds, top-1 and routing are taken
from that run. The floor is still the spread of the six, so it is what it is
with no order declared and never spans the distance from the kernel's arithmetic
to the f32 dot. A run with no floor-taking phase makes the seventh run and, for
the log's second offset, `Forward`.

On the RX 9060 XT under RADV the floor is a no-op for ERNIE-Q4's Int8 decode:
`kl_max` `8.3e-4` to `1.5e-3`, floor `9e-4` to `1.1e-3`, bound `1.0e-2` to
`2.6e-2`, `lifted=0` (2026-12-13). The RX 7900 XTX is where it lifts a row.

**Where the floor falls short: the int8 GEMV's own lane layouts.** On RADV the
Int8 decode and first-token rows of `ernie-0.3b-q4` and `gemma3-1b` land outside
both the bound and the floor, and three lane layouts the per-kernel harness
proves equivalent move the row alone
([`int8-floor-lane-layouts`](../backlog/int8-floor-lane-layouts.md)). Two fixes
were declined on 2026-12-20: widening the floor with a GPU-side spread
(rerunning the Int8 cell in each valid layout), and keeping these Int8 checks
advisory after S9. The fix taken is full GPU-order emulation
([`emulation-reduction-orders`](../backlog/emulation-reduction-orders.md)).

**What computing the int8 Linears in the GPU's order moved** (plan 41 S1, RDNA2
and RDNA3 under RADV Mesa 26.3.2, 2026-12-23; after is the change that computes
them; `gpu` and `gpu-ub32` are equal on the XTX and Raphael; the XTX is the RX
7900 XTX). Before is main at `60907984`: every XTX cell from the full gate
there, the Raphael cells from its kernel inventory run in the all four-output
layout, its default. The RX 9060 XT (RDNA4, RADV Mesa 26.3.1, 2026-12-23) cells
are its gates at `1013c600`. Its before trees differ from that by more than this
change, so its moves are not attributed to it alone: for gemma3 the float tile
before it landed as `60b4e837a` (with `gemm.kq_fma` on) and `d60f5658` for
ERNIE.

| Cell                                | Device     | Before                  | After                   | Bound, before to after                        |
| ----------------------------------- | ---------- | ----------------------- | ----------------------- | --------------------------------------------- |
| ERNIE prompt 0 decode, kl_max       | XTX        | 1.8416e-2               | 1.2587e-2               | 1.7472e-2 to 3.0332e-2                        |
| ERNIE prompt 0 decode, kl_max       | Raphael    | 1.9320e-2               | 1.8597e-2               | 1.7472e-2 to 1.8631e-2                        |
| ERNIE prompt 0 decode, kl_max       | RX 9060 XT | 3.355e-3                | 2.741e-3                | 2.260e-2 to 2.827e-2                          |
| gemma3 prompt 0 first, kl_max, mean | XTX        | 1.3625e-2 and 7.0127e-3 | 2.2326e-2 and 1.1457e-2 | 1.1065e-2 and 6.3370e-3 to 1.0000e-2 and 5e-3 |
| gemma3 prompt 0 first, kl_max, mean | Raphael    | 1.4158e-2 and 7.3347e-3 | 2.1135e-2 and 1.0836e-2 | 1.2146e-2 and 7.2357e-3 to 1.0000e-2 and 5e-3 |
| gemma3 prompt 0 first, kl_max, mean | RX 9060 XT | 1.3626e-2 and 7.0127e-3 | 2.2326e-2 and 1.1457e-2 | 1.1065e-2 and 6.3370e-3 to 1.0000e-2 and 5e-3 |
| gemma3 prompt 1 decode, kl_mean     | XTX        | 5.6900e-3               | 5.1350e-3               | 7.1117e-3 to 4.9787e-3                        |
| gemma3 prompt 1 decode, kl_mean     | RX 9060 XT | 1.9680e-2               | 2.9046e-3               | 6.0982e-2 to 1.1956e-2                        |

- ERNIE on the XTX is closer: it is under the old bound too.
- ERNIE on the Raphael iGPU is closer, but it **passes only because the offset
  grew**: 1.8597e-2 is over the old bound. It is not fixed.
- gemma3's first row is farther from the GPU on all three cards and still fails,
  and its bounds shrank while the distance grew. The RX 9060 XT's figures after
  are the XTX's to every printed digit. On the XTX, by kl_mean, the computed run
  is barely closer to the GPU than the f32 reference is (1.1457e-2 against
  1.1656e-2); the rest is not an emulated int8 Linear disagreeing with its
  kernel ("The op tap").
- On the RX 9060 XT, ERNIE has no phase over its bound before or after (its
  prompt 0 decode is under the old bound too), and gemma3 prompt 1 decode is
  closer.
- gemma3 prompt 1 decode on the XTX is closer, and now over a bound that shrank.

This shows that computing the Linears this way did not close the gemma3 cell.
The emulated Linear does equal the GPU's along gemma3's run on the XTX ("The op
tap"). The int8 quantizer amplifies the other ops' small differences enough to
make a distance of this size ("Int8 amplification of small differences"); why
the first row moved away is not shown.

**The Raphael baseline** (plan 41 S0c, all of `gpu_seam_tolerance_*` at
`60907984`, RADV Mesa 26.3.2, 2026-12-23, default tuning): 26 of 26 pass.
`bonsai2` passed in a rerun; its first run hit the watchdog under other builds'
load. The shadow gate, which only reports there, has these cells over their
limits, besides phases it marks as mixed data types (ERNIE, LFM3 and Qwen3.5
prefills):

| Cell                                 | Config            | Measured  | Limit     |
| ------------------------------------ | ----------------- | --------- | --------- |
| ERNIE prompt 0 decode, kl_max        | `gpu`, `gpu-ub32` | 1.9320e-2 | 1.7472e-2 |
| gemma3 prompt 0 first, kl_max        | `gpu`, `gpu-ub32` | 1.4158e-2 | 1.2146e-2 |
| gemma3 prompt 0 first, kl_mean       | `gpu`, `gpu-ub32` | 7.3347e-3 | 7.2357e-3 |
| Qwen3-0.6B prompt 2 decode, kl_max   | `gpu-ub32`        | 1.4136e-2 | 1.3984e-2 |
| Qwen3.5-0.8B prompt 1 decode, kl_max | `gpu`             | 1.0597e-2 | 1.0000e-2 |

**The Xe1 float `ub32` miss, localised per op** (recorded 2026-12-12, as the
evidence for reproducing the GPU's reduction orders in the emulated reference;
the former Xe1 ub32 float-prefill miss, fixed by the S9 floor): gemma3-1b
`gpu-float-ub32` and `gpu-float-nocoopmat-ub32` prompt 2 prefill missed at
kl_max `7.7389e-5` at position 115 over the `6.3913e-5` bound (2.5 x the F32
offset `2.5565e-5`); it is not ANV-specific (the MX550 one-chunk run sat at
99.2% of the same bound at the same position). The emulation is chunking-blind,
and the one-chunk attention kernel computes what its inputs say (an f64
recompute from its own tapped f16 Q, K, V matches to `1.27e-6`). Drift builds
through layers 0 to 10 (row 115, GPU vs emulated relative distance `3.05e-6` at
layer 0 to about `1.07e-4` at layer 10), and layer 11's attention amplifies it
at some rows (5 to 6 times its input gap on the Xe1, about 9 times on the
MX550).

**Per-op localization, measured** (Xe1, gemma3-1b `gpu-float`, prompt 2;
relative gaps, GPU vs emulated, with the emulation's own order noise, `Forward`
vs `Reversed`, beside them):

- Layer 0, row 115: attention rmsnorm `7.95e-8` (its input is exact); the q/k/v
  projections about `1.7` to `2.0e-7` against order noise `2.0` to `2.3e-7`;
  `qk_norm_rope`'s Q after the f16 rounding `3.8e-6` against `9.3e-7` (about one
  flipped f16 element of 1024); the ffn steps carry their input gap at 2 to 5
  times the residual's order noise and add nothing of their own.
- Layer 0 attention output: `1.33e-5` against order noise `2.34e-6` (5.7 x). The
  GPU attention kernel is exact on its own inputs: `1.8e-7` against an f64
  recompute.
- Swap attribution (f64 attention on mixed inputs against all-emulated, row
  115): GPU V alone `1.34e-5` (the reversed-order emulation's V: `2.2e-6`), GPU
  K `1.0e-6` (`8.2e-7`), GPU Q `3.8e-7` (`1.7e-7`). V carries it. But V's f32
  values sit at order-noise level: GPU vs emulated `2.0e-7` (row 115) and
  `4.4e-7` (row 91), against forward vs reversed emulation `2.3e-7` and
  `2.7e-7`. The f16-rounded V over rows 0 to pos flips more (`2.08e-5` against
  `9.7e-6`).
- Layer 1: `qk_norm_rope`'s Q `6.2e-5` (order noise `1.09e-5`), attention output
  `5.5e-5` (order noise `2.67e-5`).
- RoPE's sin and cos are the precise Cephes polynomial (`rope_angle.glsl`,
  `rope_sincos`), not native built-ins.

Reading, a guess and not a proof: consistent with f32 accumulation-order noise
quantized by the f16 stores; the six-order floor spans it at row 115. No native
math function measurably adds error at layers 0 and 1. Two emulated orders
`1.375e-6` apart did not span the effect; six (accumulation order and product
contraction) do (`docs/plan/23-tolerance-by-data-type.md`, S9). The probe was
never on `main`; `infr_vulkan::op_tap` ("The op tap") does its job now.

The floor applies to the float classes and to `Int8` on a float KV cache: a
phase whose shadow class is `F32`, `F16-operand` or `BF16-operand`, or is `Int8`
with no quantized KV cache (`ShadowClass::takes_order_floor`, applied per phase
by `ShadowClass::phase_takes_order_floor`; the no-coopmat and other kernel
variants of them included). The quantized-KV and `FP8` classes are held to the
bound alone, and so is an `Int8` phase that touched a quantized (`q8_0`, q4 or
turbo) KV cache: its class stays `Int8`, with its own bounds, but a quantized KV
cache's codes flip on rounding boundaries, the reason the `KV8` class takes none
(owner decision, 2026-12-13). Their verdict line reads `floor=n/a`, and a run
none of whose phases takes the floor computes the `Forward` reference only, so
it costs nothing extra. Decode takes the coarser class of the prefill and decode
math and of a quantized KV cache in either (`ShadowClass::for_phase`), so a
float decode after a q8-KV prefill has the `KV8` class, gets no floor and prints
`floor=n/a`, while one after an Int8 prefill on a float KV cache is `Int8` and
takes it.

**`Int8` takes the floor (owner decision, 2026-12-13; this reverses the earlier
decision that `Int8` takes none).** The first version left `Int8` out because
its emulated reference moves under order flips: the dot is f32 over decoded
values, and a reorder moves quantized activations across code boundaries (on the
Xe1, with a seventh, compensated order in the set, gemma3-1b's Int8 decode floor
reached 8.61 times the bound, and without it prompt 1 position 53 still failed
at `3.6062e-2` against a row limit of `3.2494e-2`). The owner reversed that on
2026-12-13 on this evidence, from the RX 7900 XTX (`Vulkan0`, RADV),
ERNIE-4.5-0.3B Q4_K_M `gpu` decode, prompt 0, position 36: the GPU sits
`2.6301e-2` from the `Forward` emulation against a `1.6860e-2` limit, its
distance to the f32 reference is `1.0125e-2` (the emulated reference's,
`6.7440e-3`), and there is no kernel defect: the emulated reference's own choice
of order moves that row by up to `4.8e-2` (`Forward` against `Blocked32`;
against `Forward`: `Reversed` `5.39e-3`, `Pairwise` `1.13e-2`, `LaneTree64`
`1.29e-2`, `Strided8` `7.07e-3`), and reordering only the GPU's f32 work moves
the GPU by `1e-2`. On the Raphael iGPU the same row sits at `1.00e-2` against
`1.19e-2` under `Forward`, and moves to `5.19e-2` against the `Strided8`
emulation (its floor there is not measured); AMD Windows reads `3.15e-2`. The
Int8 `kl_max` limit therefore includes the emulated reference's own order
spread, as the float classes' does. The orders reorder the f32 dot over the
decoded Int8 activations (the emulated Linears' reference arm); the GPU's
integer dot is exact inside a block and is not reordered.

What the Int8 floor costs in detection is that a defect smaller than the spread
at a row is not seen at that row, and the spread there can be larger than the
bound (the XTX's `4.8e-2` against `1.69e-2`). Measured on the RX 9060 XT (RDNA4,
RADV, `Vulkan0`, 2026-12-13) with a fault planted in a weight the int8 mmq and
mmv kernels read (`planted::shadow`, `--features mutations`): one layer's
`ffn_down` scaled by a factor, the shadow verdict judged from the same scored
runs with the floor on and with it off (the floor is an argument of
`shadow::evaluate_prompt`, so the second needs no switch), and a fault counted
as caught when an `Int8` phase fails `kl_max`:

| Model         | `ffn_down` | Floor on | Floor off | Int8 rows over the bound | Int8 rows over their limit |
| ------------- | ---------- | -------- | --------- | ------------------------ | -------------------------- |
| llama32-1b    | x2.0       | caught   | caught    | 89 of 107                | 89 of 107                  |
| llama32-1b    | x1.5       | caught   | caught    | 78 of 107                | 78 of 107                  |
| llama32-1b    | x1.25      | caught   | caught    | 35 of 107                | 35 of 107                  |
| llama32-1b    | x1.10      | caught   | caught    | 1 of 107                 | 1 of 107                   |
| llama32-1b    | x1.05      | missed   | missed    | 0 of 107                 | 0 of 107                   |
| llama32-1b    | x1.01      | missed   | missed    | 0 of 107                 | 0 of 107                   |
| ernie-0.3b-q4 | x2.0       | caught   | caught    | 80 of 96                 | 80 of 96                   |
| ernie-0.3b-q4 | x1.5       | caught   | caught    | 58 of 96                 | 58 of 96                   |
| ernie-0.3b-q4 | x1.25      | caught   | caught    | 28 of 96                 | 28 of 96                   |
| ernie-0.3b-q4 | x1.10      | caught   | caught    | 2 of 96                  | 2 of 96                    |
| ernie-0.3b-q4 | x1.05      | missed   | missed    | 0 of 96                  | 0 of 96                    |
| ernie-0.3b-q4 | x1.01      | missed   | missed    | 0 of 96                  | 0 of 96                    |
| qwen3-0.6b    | x2.0       | caught   | caught    | 76 of 96                 | 76 of 96                   |
| qwen3-0.6b    | x1.5       | caught   | caught    | 61 of 96                 | 61 of 96                   |
| qwen3-0.6b    | x1.25      | caught   | caught    | 21 of 96                 | 21 of 96                   |
| qwen3-0.6b    | x1.10      | caught   | caught    | 1 of 96                  | 1 of 96                    |
| qwen3-0.6b    | x1.05      | caught   | caught    | 1 of 96                  | 1 of 96                    |
| qwen3-0.6b    | x1.01      | missed   | missed    | 0 of 96                  | 0 of 96                    |

Clean copies: 0 of 107, 0 of 96 and 0 of 96 rows over either, and in each Int8
phase the largest floor over bound is at most `0.15` (llama32-1b), `0.22`
(ernie-0.3b-q4) and `0.21` (qwen3-0.6b).

The smallest fault caught is `ffn_down` x1.10 on llama32-1b and ernie-0.3b-q4,
and x1.05 on qwen3-0.6b, with the floor on and with it off, and no fault was
lost to the floor. On the 9060 XT that agreement is a given, not a finding: the
floor lifted no row (`lifted=0` in every Int8 phase; its largest value over the
bound in any phase is `0.05` to `0.22`), so the verdict with the floor and
without it cannot differ there.

**The masking case, on the RX 7900 XTX and the Raphael iGPU
(`gpu_planted_shadow_int8_ernie_q4`, 2026-12-13, RADV 26.3.1, logs of the first
version of the test).** A fault counts as detected at a row only where that row
(prompt, phase, position) passes in the clean copy under the same setting, and
the test prints, per phase, how many failing rows were discounted as the clean
copy's own failures.

- The Raphael iGPU (`Vulkan1`) passes with the floor on and off agreeing: x2.0,
  x1.5, x1.25 and x1.10 caught, x1.05 and x1.01 missed by both.
- On the RX 7900 XTX (`Vulkan0`) the clean copy already fails the floor-off
  verdict at prompt 0 decode position 36 (`2.6301e-2` against a bound of
  `1.6860e-2`): the overrun the floor exists to absorb. The floor there is
  `4.8013e-2` (`Forward`/`Blocked32`, `max_floor/bound` `2.85`). Position 36 is
  the over-bound row in every arm (clean `2.6301e-2`, x1.10 `2.8090e-2`, x1.05
  `1.9956e-2`, x1.01 `2.6040e-2`), so the floor-off arm "caught" x1.05 and x1.01
  only through that row, which the clean copy fails too. Counting it as a
  detection made the first version of the loss assertion fail. Those are the
  logged figures (the first version of the test, on `6c09eae1`); that the floor
  hid no detection and that the smallest fault caught with the floor on is x1.10
  on the XTX too (as on the 9060 XT and the Raphael iGPU) is derived by applying
  the per-row rule to them. The corrected test was re-run:
  `gpu_planted_shadow_int8_ernie_q4` passed on the RX 7900 XTX (`Vulkan0`) and
  the Raphael iGPU (`Vulkan1`) on the branch tip `3939df77`, RADV 26.3.1,
  `INFR_TOL_REFCACHE=on`.
- A fault under the floor's KL at a row is hidden at that row only, and one is
  still caught at any other row it pushes past its limit. `rows_hidden_by_floor`
  counts the detections the floor removes: the rows that detect the fault with
  the floor off (failing there, passing in the clean copy) and not with it on. A
  fault that worsens a row the clean copy already overruns, but stays under the
  floor, is not seen at that row; that is the floor's documented cost, not
  something the clean-copy rule adds.

Both arms miss the sizes below the Int8 `kl_max` bound (`1.0e-2`;
`ernie-0.3b-q4` prompt 0: `2.56e-2`, from its offset): x1.05 and x1.01 on
llama32-1b and ernie-0.3b-q4, x1.01 on qwen3-0.6b, whose x1.05 fault crosses it
in one row (prompt 1 decode, position 39, `2.0963e-2` against `1.0e-2`, about
2.1 times). The run's F16-operand `first` and prefill phases (bound `1.0e-4`)
are tighter: from x1.05 up every one of them fails, on ernie-0.3b-q4 and
qwen3-0.6b for every prompt, on llama32-1b for prompts 1 and 2 (its prompt 0 is
Int8 in every phase). At x1.01 no `first` phase catches it; only prefills do:
prompt 2 on ernie-0.3b-q4 and qwen3-0.6b (3 rows each), and prompt 1 (1 row) and
prompt 2 (3 rows) on llama32-1b.

The floor depends on the emulated runs alone, never the GPU run, so a GPU defect
cannot raise its own limit; it only raises a row's limit, never lowers the
bound. `kl_mean`, top-1 and routing are not changed, and a mixed phase takes the
floor exactly when it would unmixed. A known defect's `max_measured` is held to
the largest KL among the failing rows.

Recorded 2026-12-13, as each machine re-judged its Int8 `kl_max` known-defect
entries once the Int8 floor landed:

**The two pruned `-rdna3` `kl_max` entries:** the `gpu` entry
(`ernie-0.3b-q4-gpu-decode-kl-max-rdna3`) rests on the XTX planted clean arm,
which runs the `gpu` configuration. The `gpu-ub32` entry
(`ernie-0.3b-q4-gpu-ub32-decode-kl-max-rdna3`) has its own precision report,
reference and floor; its prune is confirmed by the XTX
`gpu_seam_tolerance_ernie` run, both configurations, passing on the landing tree
`d8c11a26` (RADV 26.3.1, `INFR_TOL_REFCACHE=on`).

Each machine re-judged its Int8 `kl_max` entries on its own hardware after this
floor landed: an entry the floor passes goes stale and `forced::settle` fails
the gate, and one it does not pass stays. Nothing was verified for them on the
RDNA4 RADV machine (none is in its scope). They are `kl_max` entries on Int8
cells (`KNOWN_DEFECTS`, `known_defects/defects.rs`); every one has now been
re-judged:

- Intel Xe1, Mesa ANV (`arch IntelXe1`), re-judged on office-infr (Mesa ANV
  26.3.1, `Vulkan0`) with `gpu_seam_tolerance_gemma3` on tree `a2615032` (main
  plus the bit-identical `attn_nc_fa` f16 K/V staging change, later landed on
  `main` as `e3157fa9`), `INFR_TOL_REFCACHE=on`:
  `1 test run: 1 passed (1 slow), 59 skipped`.
  `gemma3-1b-gpu-int8-decode-kl-max-xe1` and
  `gemma3-1b-gpu-ub32-int8-decode-kl-max-xe1` stayed (prompt 1, decode, kl_max
  `3.6062e-2` at pos 53, over its row limit `3.2494e-2`). Both are removed:
  `gpu_seam_tolerance_gemma3` on main `c04bf9276` (2026-12-26, integrated Xe1,
  Mesa 26.3.1, `INFR_TOL_REFCACHE=on`) failed only through `forced::settle`
  naming them stale. On `gpu` and `gpu-ub32` alike, prompt 1, decode, Int8, no
  row is over its limit; the largest is kl_max `5.0563e-2` at pos 62, inside
  that row's floor `9.6837e-2`. kl_mean is `5.9520e-3`, still over its shadow
  bound `3.7666e-3`, so the `kl-mean` and `mixed` entries stayed (the `kl-mean`
  ones until 2026-12-27,
  [below](#entries-that-did-not-fire-on-dbc3dd9a1-2026-12-27)). The run on main
  `70cb7b8e` (2026-12-24, same card and driver) still had kl_max `3.6062e-2` at
  pos 53, over its row limit, and printed identical CPU reference offsets and
  floors, so the GPU's result moved between `70cb7b8e` and `c04bf9276`; the
  commit was not isolated. No run on the pruned tree has confirmed the removal
  yet.
- NVIDIA MX550, proprietary (`arch NvidiaPreTuring`), re-judged on office-infr
  (driver 620.85.02, `Vulkan1`) with `gpu_seam_tolerance_gemma3` on tree
  `a2615032` (landed on `main` as `e3157fa9`), `INFR_TOL_REFCACHE=on`, a
  separate run from the Xe1's. It failed only through `forced::settle` naming
  two stale entries: `gemma3-1b-gpu-int8-first-kl-max-mx550` and
  `gemma3-1b-gpu-ub32-int8-first-kl-max-mx550` (the floor passes those cells),
  which are pruned. `gemma3-1b-gpu-int8-decode-kl-max-mx550` and
  `gemma3-1b-gpu-ub32-int8-decode-kl-max-mx550` stayed (prompt 0, decode, kl_max
  `1.5125e-2` at pos 11, over its row limit `1.2035e-2`) until 2026-12-27
  ([below](#entries-that-did-not-fire-on-dbc3dd9a1-2026-12-27)). The confirming
  run on the pruned tree (main `a991dc33` plus the prune) passed with no `STALE`
  line: `Summary [650.656s] 1 test run: 1 passed (1 slow), 59 skipped`. Every
  MX550 entry is a `gemma3-1b` Int8 entry, so this re-judged all of them.
- AMD Windows RDNA4 (`RDNA4_QUANT`, `AMD_PROPRIETARY`), re-judged on
  windows-9060xt-infr (AMD Windows driver 26.11.2, RX 9060 XT, `Vulkan0`) with
  `gpu_seam_tolerance_ernie` on main `fde40810`, `INFR_TOL_REFCACHE=on`. It
  failed only through `forced::settle` naming two stale entries:
  `ernie-0.3b-q4-gpu-decode-kl-max-rdna4-win` and
  `ernie-0.3b-q4-gpu-ub32-decode-kl-max-rdna4-win` (the floor passes the ERNIE
  position-36 row), which are pruned:
  `1 test run: 0 passed, 1 failed, 59 skipped` (`469.709s`). The ERNIE
  mixed-math and `ub32` conflict entries stay. The confirming run on the pruned
  tree (main `80b9b612` plus the prune, `Vulkan0`, `INFR_TOL_REFCACHE=on`)
  passed with no `STALE` line:
  `Summary [1107.079s] 1 test run: 1 passed (1 slow), 59 skipped`.
- AMD Windows RDNA2 (`RDNA2_QUANT`, `AMD_PROPRIETARY`), re-judged on
  windows-9060xt-infr (driver 26.11.2, Raphael iGPU, `Vulkan1`) with
  `gpu_seam_tolerance_gemma3` and `gpu_seam_tolerance_qwen3_1_7b` on main
  `fde40810`, `INFR_TOL_REFCACHE=on`:
  `2 tests run: 2 passed (2 slow), 58 skipped` (`4311.919s`), with no `STALE`
  line. All three entries stay, since each still matches a real failure:
  `gemma3-1b-gpu-first-kl-max-rdna2-win`,
  `gemma3-1b-gpu-ub32-first-kl-max-rdna2-win`,
  `qwen3-1.7b-gpu-ub32-decode-kl-max-rdna2-win`. All three were later reported
  stale and removed
  ([The stale AMD Windows entries](#the-stale-amd-windows-entries)).

Each phase that takes the floor shows `floor=` at its worst row and
`floor_rows: lifted=L/N saved=S max_floor/bound=R worst_lifted=pos P floor=F set_by=A/B`:
`L` of the `N` scored rows had a floor above the bound, `S` rows passed only
because of it, `R` is the largest floor over bound, and `worst_lifted` names the
lifted row with the largest floor and the pair of orders that set it. A floor
that does the passing is visible in the log.

Real-data check (RX 9060 XT, RDNA4 RADV, LFM3-F16, `gemm.float_coopmat=true`
forced with the coopmat GEMMs confirmed dispatched, on the S9 floor slice): the
floor does not hide the coopmat accumulate bias. Every `first` and prefill row
has `lifted=0 saved=0`; prompt 0 `first` fails `UNEXPECTED` (the shadow verdict,
advisory under `TableWithShadow` on this card) `kl_max` `1.9181e-4` over a row
limit of `1.0e-4` (floor `5.3089e-5`) and `kl_mean` `1.0126e-4` over
`2.3032e-5`, and prefill reports `UNEXPECTED` mixed. Known limit, the bound's
and not the floor's: on prompts 1 and 2 `first` the bias passes `kl_max` because
the emulated offset there is about as large as the GPU's distance (prompt 1:
offset `1.8629e-4` lifts the bound to `4.6573e-4`), so a bias smaller than the
emulation's own offset at a prompt is not seen there; it is seen at prompt 0.

Cost. The orders are part of each emulated run's cache key (`Forward` keeps its
table's fingerprint), but `infr-cpu` and `infr-llama` are in the reference
cache's code fingerprint (`crates/infr-llama/build.rs`, `REFERENCE_CRATES`), so
this change makes every cached reference a new entry, and a cold cache then
costs six emulated runs per prompt where it cost one (for a run with a
float-class or Int8 phase; a run with none computes `Forward` alone), and one
more of each where the GPU run declared a summing order: seven, or two. With
`Int8` in, the whole gate's cold cache pays it too: the `gpu` and `gpu-ub32`
Int8 configurations of every Q4 model now run five more emulated orders each per
prompt (the Q4 gemma3-1b prompt-2 figures below are the order of it). Measured
on one prompt (gemma3-1b, prompt 2): `Forward` 22.5 s, `Reversed` 22.5 s,
`LaneTree64` 28.8 s, `Blocked32` 20.1 s, `Strided8` 29.9 s, five summing to
123.8 s. `Pairwise` is the iterative aligned-block form (no allocation); its
recursive form took 138 s against `Forward`'s 22 s, and the iterative one has
not been timed. A warm cache reads six entries and scores 15 pairs (for such a
run; seven entries where an order is declared). Memory: all six runs' logits are
held while the pairs are scored, one run being rows x vocab x 4 bytes (about 210
MB at ~200 rows of gemma3's 262k vocabulary, so about 1.3 GB for six; computed
from that product, not measured), and one more run's where the GPU run declared
a summing order. Disk: each order is its own refcache entry, so the emulated
references take up to six times the room they did, seven where an order is
declared. The test watchdog (`GATE_TIMEOUT`, `DEEP_GATE_TIMEOUT`) does not count
the time spent computing CPU reference runs, so a cold cache does not trip it.

Alongside `kl_max` and `kl_mean`, the shadow gate checks zero top-1
disagreements above the fixed per-class near-tie margin (with `MIN_TOP1_SCORED`
anti-vacuity across emulated prompts on `prefill` and `decode`), and on
routed-expert models zero routing flips above the uniform share margin
`route_near_tie_share / n_experts` (also held to `MIN_TOP1_SCORED`
anti-vacuity). Structured results live on `RunOutcome::shadow`
(`Option<ShadowRunOutcome>`).

Two gate modes (`gate::GateMode`) and the card control whether shadow failures
affect the test verdict.

**Switched cards** (`tolerance::switch_over::SWITCHED_DEVICES`): an integrated
Intel Xe1 under Mesa ANV, and the NVIDIA MX550 by its device id under the
proprietary driver, both without 16x16x16 f16 cooperative matrices. Every other
card, Arc Alchemist and other pre-Turing NVIDIA cards among them, is unswitched
until swept. The owner's decision (2026-12-22): "On a card that has switched to
the new checks, the old limits should stop counting, only the new style limits
should be adhered to." So on a switched card, in either mode:

- No limit of `TABLE` or `DEEP_TABLE` fails a run: not the KL, logit, cosine,
  rank and top-1 limits of any phase, not the routing near-tie misses, not the
  vacuity counts at the row's margins. All are measured and logged as elsewhere,
  and marked as not binding (the log, `RunOutcome::row_binds`, `Check::binding`,
  `infr tune check`'s text and JSON). `row_binds` and `binding` are also `false`
  under `GateMode::Emulated` on every card: a limit that cannot fail the run is
  never marked as binding.
- The shadow gate holds every run, deep cases included, also for a comparison
  that asked for no emulated run.
- What it cannot score fails unless a known-defect entry accounts for it: a
  refused emulation, a run with no precision report, a run that reached no
  emulated verdict, a vacuous phase. Deep cases check no known defects, so there
  every one of these fails.
- A run the shadow gate would hold only a part of is refused as an error: a case
  that emulates only some of its prompts (`gate::Case::emulated_prompts`,
  GLM-4.7-Flash's), and a run whose precision report has a canvas denoise phase,
  which the shadow gate does not score.
- A run with no prompt emulated and scored fails, even when known-defect entries
  account for every refusal: nothing scored it. The entries' prompts are then
  listed in `not_exercised` beside that one failure, which is not a bound
  failure. A run with a scored prompt lists an excused refusal in
  `not_exercised` only.
- A pass covers the cases that ran. A case skipped for want of room, a device or
  its model leaves its test green and is named on a `NOT SCORED: ` line
  ("Running it").
- The shadow gate has no counterpart of the row's `topk_cos_min`,
  `logit_dev_max` and `rank_max`: on a switched card nothing bounds them.
- Harness faults (a row that cannot be scored, a non-finite logit, a table row
  that does not fit the run, a reference's prefill rows against the case) and
  the whole greedy check, its token rule included, bind as on every card.

On an unswitched card:

- `GateMode::TableWithShadow` (normal runs): holds the run to its row, and
  evaluates and logs every shadow check beside it; shadow failures are only
  logged. Real shadow failures and `NotEmulated` gaps on RX 7900 XTX and Raphael
  iGPU under RADV, and, from before they switched, on the Intel Xe1 (ANV) and
  NVIDIA MX550, are recorded in "Shadow sweeps by device" below.
- `GateMode::Emulated` (selected automatically by `gate::check_cached` when
  `rope.scaling != RopeScaling::File`, i.e., opt-in YaRN): holds the run
  directly to the S7 shadow gate instead of `TABLE` rows. Any unexpected KL,
  top-1, routing, or `MIN_TOP1_SCORED` violation, or any stale known-defect
  entry, fails the verdict; failures matched by an applicable known-defect entry
  are reported as `known, B-…` and do not fail the run. A `NotEmulated` prompt
  whose precision report had inconsistent or untagged dispatches fails
  immediately, as does a Vulkan run where zero prompts were emulated (unless all
  `NotEmulated` prompts matched a known defect, or the run is Metal
  `precision: None` or a deep case); Metal (`precision: None`), deep cases
  (which do not run emulation), and an isolated conflicted prompt when other
  prompts clear `MIN_TOP1_SCORED` are recorded in `not_exercised` rather than
  crashing.

**Known defects and staleness enforcement** (plan 23 S8,
`crates/infr-llama/src/tolerance/known_defects.rs`; the table is `defects.rs`
beside it). `KNOWN_DEFECTS` lists observed shadow failures and `NotEmulated`
gaps keyed by exact `TABLE` model name, exact `GPU_CONFIGS` configuration name,
device/capability scope (`DeviceScope`: `Any`, `CoopmatOnly`, `NoCoopmatOnly`,
or `Targeted` on capability/architecture/driver facts, integrated or discrete,
the PCI device id, and the resolved `gemm.float_coopmat`, `gemm.quant_coopmat`
and `gemm.coopmat_fresh_acc` tuning values from `RunEnv`), and a narrow
`DefectMatch` predicate naming its open item in `docs/backlog/`. An entry that a
tuning row causes, or that was measured on that row's device only, takes the
row's match as its scope, `integrated` and `device_id` included: a wider scope
goes stale, and fails the gate, on every device of the architecture bucket that
does not run the row
(`the_kq_warp_entries_apply_exactly_where_a_row_turns_it_on` holds the
`gemv.kq_warp` entries to the table).

- `DefectMatch::Numeric { phase, metric, max_measured }` matches only when the
  named phase and metric (`"kl_max"`, `"kl_mean"`, `"top1"` widest miss in nats,
  or `"route_flips"`) failed shadow **and** the measured value stays finite and
  `<= max_measured` (worse regressions still fail loudly).
- `DefectMatch::NotEmulated { reason_contains }` matches only when a
  `NotEmulated` refusal contains the exact `reason_contains` substring (never
  broken `inconsistent` or `untagged` precision reports).

Under `GateMode::TableWithShadow`, `forced::settle` fails on harness, bound and
stale known-defect failures on every device. An `UNEXPECTED` shadow line fails
it only on a switched card (above), where the line is among those failures;
elsewhere it is logged, not failed.

Every run's `ShadowRunOutcome::known_defects` (`KnownDefectReport`) partitions
shadow findings into `matched_known` (logged as `known, <backlog> (<id>)`),
`unexpected_failures` (logged as `UNEXPECTED: …`), and `stale_defects` (logged
as `STALE: …`). Any entry applicable to `(model, config, env)` that matched zero
times during the run is reported stale and fails both `GateMode::Emulated` and
`forced::settle` on live GPU runs, so entries are removed as soon as a path
stops failing. Runs with `precision: None` (Metal) and deep cases
(`Case::tail.is_some()`) skip Vulkan known-defect staleness cleanly. CI tests
(`known_defects_table_is_valid_and_references_open_backlog_entries` and its
unit/integration companions) hold every entry to valid `TABLE`/`GPU_CONFIGS`
names, positive numeric ceilings, and an open item in `docs/backlog/`.

Any failure of the emulated run that is not an `EmulatedOutcome::NotEmulated`
refusal still fails the evaluation, `gate::check_cached` and `infr tune check`
(exit status 1, nothing scored): a cache I/O error, a `verify` or canary
mismatch on an emulated entry, a defect in the CPU run, or a run that cannot be
scored. A run the emulation cannot reproduce keeps its row (in
`TableWithShadow`, on an unswitched card; a switched card fails it, above) and
logs `no emulated reference, the f32 reference's rows above stand alone: <why>`
(on a switched card,
`no emulated reference, and the f32 reference's rows above do not bind on this card: <why>`),
held in `RunOutcome::emulated` as `EmulatedOutcome::NotEmulated`: no report
(Metal), a report `Emulation::from_report` refuses (an op declaring two
precisions in one forward, FP8), a deep case, or an op the table refuses when
the CPU reaches it (`EmulationRefused`, which the CPU backend records and the
run returns as that type — a CPU graph other than the GPU's). The emulated run
goes through the reference cache like any other (`Oracle::run_emulated`), its
key holding a digest of the table (`Emulation::fingerprint`, sorted entries as
text, whose graph ids hash through `DefaultHasher`, which std does not keep
stable across Rust releases: a toolchain change only misses the cache cold; an
`order` line per op and part that declared a summing order, marked `computed`
where the emulation computes in it, so a table with none keeps the text it had)
and the graph shape, and nothing the plain reference's keys hold changing, so
another table or shape misses and the plain entries are not touched; it has its
own first-served canary. With the cache on, the first run pays one extra CPU
reference run per configuration and prompt, and the cache gains one entry per
prompt, configuration and table (tables differ by device and driver, so they are
not shared across them). An entry holds every scored position's logits,
positions times vocabulary times four bytes, against the cache's size cap
(`Limits::DEFAULT`, evicting the least recently used past it, and entries unused
for three days): a full gate's entries do not fit (more than twice the cap;
"Measured: the S9 order floor overflows the size cap", below). Without a cache
(`infr tune check`, which does not use one) every configuration and prompt costs
one more CPU run, whose distances `infr tune check` logs at debug level only,
with the other per-prompt values, and does not put in its `--json`.

The GPU's distance from the f32 reference and its distance from the emulated
reference normally differ by a factor of one to three, in either direction (one
run sat at KL 6.8e-6 from the f32 reference and 3.2e-6 from the emulated one,
another at 1.05e-1 and 2.6e-1), and a gap of that size is not a defect signal:
the emulation models the declared precision only, not the order of a sum, nor
the GPU's `exp` and `sin`/`cos`, so what those leave out stays in the distance.

Recorded 2026-12-07, when plan 23 S3d put the emulated reference in the gate:

- **S3d's measurement, taken 2026-12-07.** `gpu_seam_tolerance_qwen3` and
  `gpu_seam_tolerance_gemma3` on `Vulkan0`, the RX 7900 XTX under RADV (Mesa
  26.3.1, Linux), release build of `7aa9925e`, reference cache `on` (the
  emulated runs computed and stored on this run). The worst value over the
  gate's three prompts per configuration and phase, f32 reference against the
  emulated one, each the distance from the GPU (KL; logit deviation):

  | Model, configuration             | Phase   | KL f32  | KL emulated | dev f32 | dev emulated |
  | -------------------------------- | ------- | ------- | ----------- | ------- | ------------ |
  | Qwen3-0.6B `gpu`                 | prefill | 3.11e-5 | 3.07e-5     | 8.47e-4 | 8.56e-4      |
  | Qwen3-0.6B `gpu`                 | decode  | 7.23e-3 | 6.58e-3     | 1.65e-2 | 1.41e-2      |
  | Qwen3-0.6B `gpu-ub32`            | prefill | 8.72e-5 | 3.54e-5     | 1.26e-3 | 1.03e-3      |
  | Qwen3-0.6B `gpu-ub32`            | decode  | 1.02e-2 | 6.70e-3     | 1.41e-2 | 1.74e-2      |
  | Qwen3-0.6B `gpu-float`           | prefill | 3.11e-5 | 3.07e-5     | 8.47e-4 | 8.56e-4      |
  | Qwen3-0.6B `gpu-float`           | decode  | 1.63e-5 | 1.70e-5     | 7.34e-4 | 5.87e-4      |
  | Qwen3-0.6B `gpu-kv-q8-float`     | prefill | 2.24e-2 | 9.44e-3     | 1.94e-2 | 1.62e-2      |
  | Qwen3-0.6B `gpu-kv-q8-float`     | decode  | 1.46e-2 | 5.16e-3     | 1.40e-2 | 1.21e-2      |
  | gemma-3-1b `gpu`                 | prefill | 5.73e-3 | 8.13e-3     | 1.32e-2 | 1.82e-2      |
  | gemma-3-1b `gpu`                 | decode  | 2.84e-2 | 7.95e-3     | 2.68e-2 | 1.50e-2      |
  | gemma-3-1b `gpu-float`           | prefill | 5.73e-3 | 2.58e-4     | 8.15e-3 | 3.92e-3      |
  | gemma-3-1b `gpu-float`           | decode  | 4.94e-3 | 7.95e-4     | 2.14e-2 | 8.18e-3      |
  | gemma-3-1b `gpu-float-nocoopmat` | prefill | 6.37e-4 | 2.70e-4     | 2.61e-3 | 1.46e-3      |
  | gemma-3-1b `gpu-float-nocoopmat` | decode  | 3.62e-4 | 1.32e-4     | 5.93e-3 | 3.77e-3      |

  (`-static` and `-ub32` measure as their base configuration except where
  listed. Two runs were refused, as designed: Qwen3-0.6B `gpu-ub32` and
  `gpu-float-ub32` on prompt 1, whose report has 169 ops that declared two
  precisions in one run, the short last chunk of a 32-row prefill.) Read: on the
  float configurations and the q8_0 KV cache the emulated reference is the
  closer one at the worst position, by up to 22× (gemma-3-1b `gpu-float`
  prefill), so the declared roundings explain most of the f32 distance there. On
  the shipped int8 configurations it is not reliably closer: gemma-3-1b `gpu`
  prefill moves away (5.73e-3 to 8.13e-3) and its decode toward (2.84e-2 to
  7.95e-3); Qwen3-0.6B's int8 decode barely moves. What stays unexplained on the
  int8 paths is still unattributed; plan 23 S5's per-op comparison is the tool
  that would say. The XTX's cooperative-matrix bias
  ([`coopmat-negative-zero-product`](../backlog/coopmat-negative-zero-product.md))
  was not separated from these figures: no run here took a non-coopmat int8 path
  on the same device. Not taken: `Vulkan1`, any other driver, the deep case, and
  `gpu_emulated_reference`'s whole-model rms.

**Attention** (plan 23 S3c2, `infr_cpu::attn_emu`). Q is rounded to f16 where
the declaration says so (every kernel but MLA's). K and V are rounded to f16
when the kernel reads them `F16Inline`, or from an f16 scratch the op itself
wrote (a dequantize prepass, or the cast of an f32 cache:
`Rounds::KvDequantF16`, `Rounds::F16` under the attention op); which side a
scratch holds is not filed, so an op whose K and V are in different formats and
wrote one is refused. A kernel that rounds nothing else takes the reference's
own arithmetic over the rounded Q, K and V, bit for bit. The other two shapes
take rows of their own:

- The three-pass cooperative-matrix attention (`attn_qk`, `attn_softmax`,
  `attn_pv`; `q_scaled`, f32 scores, f16 probabilities): Q scaled and rounded to
  f16 again, the score the dot left in f32 (no rounding after the Q scale), the
  softmax over those scores in f32, and the probabilities
  `exp(s - max) · (1 / sum)` rounded to f16 into P·V. A sliding window is read
  as the reference reads it. `attn_softmax` has no bidirectional (canvas) range
  and the adapter keeps canvas off this tier, so none is claimed.
- The flash kernels (`kv_tile`, f16 probabilities): f32 scores, then per block
  of `kv_tile` keys from key 0 the running max, each probability rounded to f16
  against it into P·V, the row sum over the probabilities before they round, and
  the sum and the output rescaled by `exp(old max - new max)` when the max
  moves; the output is divided by the sum at the end. Causal masks only: a block
  width declared over a window or a bidirectional mask is refused.

Sinks, a compressed segment and a key bias have no kernel that rounds scores or
probabilities, so a table that does refuses them, and so it does K or V rounding
over a compressed segment. MLA declares f32 throughout, which is the only
declaration its op accepts; `attn.comp` declares an f32 Q and needs nothing.
**Not reproduced:** the order of every sum (a dot, the row sum, P·V; the
cooperative matrix, a subgroup reduction and a split-K partition each have their
own), the flash kernels' split-K boundaries (each split restarts its running max
and the combine merges them), the GPU's `exp` and reciprocal (the emulation's
are correctly rounded), and a multiply and add the driver contracts into an fma.

Per op the stored-sum term is what the kernels compute: one Linear of 2048 by
2048 synthetic weights over 64 activation rows (`int8_min_sum_parity`, RX 7900
XTX, AMD Windows driver, 2026-12-07) put the GPU's output an rms of 4.0e-3 to
4.1e-3 from the emulation on Q4_K and Q5_K (outputs up to 6.6e3 and 1.3e4) where
taking the decoded sum put it 3.4e-2 away, and 3.3e-4 against 2.7e-3 on Q4_1 and
Q5_1, on the int8 GEMV (`native_mmv_mrow_*`) and GEMM (`native_gemm_i8cm_*`)
alike (Q5_1's 64-row prefill took an f16 GEMM there and was not compared); Q2_K,
whose kernels sum their codes, is 3.5e-5 to 3.7e-5 rms from the emulation, which
the stored-sum declaration leaves bit for bit as it is. A single row can sit one
f16 step of one block's stored sum away (the GPU sums a block in its own order
before rounding the sum to f16), which is why the comparison is over many rows.
Over a whole model the term does not show: on Qwen3-0.6B Q4_K_M (same device,
shipped configuration, four decode steps, 2026-12-07) the emulated reference's
logit deviation from the GPU, largest and rms, was 0.749 and 0.0838 with it and
0.578 and 0.0801 without on the gate's second prompt, 0.731 and 0.0906 against
0.822 and 0.0913 on the first, 1.17 and 0.0957 against 1.02 and 0.0900 on the
third, where the f32 reference's was 1.27 and 0.0936, 1.29 and 0.110, 1.10 and
0.0893: what the emulation leaves out outweighs it there. Which part was not
established; the likeliest is the order of each sum, whose last bits can flip a
quantizer's codes, and a flipped code moves everything after it.

**Attention over a whole model** (plan 23 S3c2; RX 7900 XTX as `Vulkan0`, RADV
NAVI31, Mesa 26.3.2, Linux, 2026-12-20, a release build of 1f858fd2 with the
`pad_kv_rows` pin; `gpu_emulated_reference`'s
`the_emulated_flash_attention_of_a_gpu_run` and
`the_emulated_three_pass_attention_of_a_gpu_run`; the gate's third prompt (180
tokens), four decode steps, one run each under `gatr job`, not under the perf
lock, the machine's other load not recorded; every CPU run computed fresh, no
reference cache). Method: each GPU run pins `attn_flash.min_kv_deep` to 0, so
its KV cache is padded to the attention tile and the prefill takes the
cooperative-matrix kernel under test (Qwen3-0.6B the flash kernels, gemma-3-1b
the three-pass ones, f32 scores at this tile size); a device without f16
cooperative matrices skips both tests. The logit deviation of three CPU runs of
the GPU's own tokens from the GPU's, largest and rms: the emulated reference,
the same report with every attention declared f32 and read as stored, and the
plain f32 reference:

| Model, configuration | Emulated            | Attention declared f32 | f32 reference       |
| -------------------- | ------------------- | ---------------------- | ------------------- |
| Qwen3-0.6B `gpu`     | 3.560e-1 / 1.183e-2 | 3.149e-1 / 1.000e-2    | 2.816e-1 / 9.391e-3 |
| Qwen3-0.6B float     | 3.734e-2 / 3.355e-3 | 3.459e-2 / 3.223e-3    | 3.738e-2 / 3.853e-3 |
| gemma-3-1b `gpu`     | 3.725e-1 / 1.107e-2 | 3.218e-1 / 1.107e-2    | 2.976e-1 / 1.008e-2 |
| gemma-3-1b float     | 1.367e-1 / 5.551e-3 | 1.367e-1 / 5.560e-3    | 2.279e-1 / 6.017e-3 |

The shipped runs' int8 Linears dominate the whole-model distance, so the float
configuration, whose Linears are f16 operands, is the one to read, and even
there the attention's roundings barely show against the order of every sum: the
emulated rms is 4.1% above the declared-f32 one on Qwen3 (3.355e-3 against
3.223e-3) and 0.2% below it on gemma-3 (5.551e-3 against 5.560e-3). What does
show is a wrong score declaration: with the scores declared rounded to f16 as
well (neither kernel rounds them here) Qwen3's rms goes to 5.115e-3 (+52%) and
gemma-3's to 6.212e-3 (+12%). The rest move the float rms by under 10% either
way, four of them closer: Qwen3's Q left unrounded (3.195e-3, -4.8%), gemma-3's
Q left unrounded (5.516e-3, -0.6%), gemma-3's re-rounding of the scaled Q
undeclared (5.512e-3, -0.7%) and, the most, gemma-3's f16 probabilities left
unrounded (5.081e-3, -8.5%). The test holds that each flip moves the output,
except the scaled Q's where the model's score scale is a power of two (gemma-3's
1/16): an f16 Q scales exactly there unless the product is an f16 subnormal, so
the test holds instead that the flip moves the output with Q undeclared. Per op
is what resolves attention's rounding, which is plan 23 S5's tool.

gemma-3's head dim is 256, so its full-attention layers can take the
head-dim-256 flash build, and the three-pass test pins `attn_flash.hd256` off to
cover the three-pass kernels on every layer.
`the_emulated_hd256_flash_attention_of_a_gpu_run` covers the other route: the
full-attention layers' flash kernel, beside the sliding-window layers'
three-pass ones (the flash kernels mask causally only).

**Per phase** (`PhaseMath`): the data types of the Linears, the kernels of the
Linears over F32-stored weights (`f32_weight`), the data types of the exempt
routers (`router`) and of the attention, the KV formats read and written, the
**effective class** (the coarsest the phase ran, Linears, routers and attention
together: FP8 over Int8 over BF16-operand over F16-operand over F32; the places
of bf16 and FP8 are provisional until a simulation of each says where they
belong) and **`mixed`**: the phase's non-exempt Linears computed in more than
one class (int8 beside float, or f16 operands beside f32; int8 Linears with
different activation quantizers are one class). The flag is not a failure: the
shadow gate judges a mixed phase at the strictest fixed limits of its types
("The shadow whole-model gate", above). A model whose prompt takes no batched
prefill feeds it through per-token forwards, which report as decode. A
routed-expert model's f32 router is exempt from `mixed` (and filed under
`router`, not `linear`) only when all three conditions of the router exemption
hold: its precision-table row marks it the router, its kernel allows only f32
activations with f32 weights (`Weight::F32`), and its `OpRole` is
`OpRole::Router`. A router declared non-f32 (such as int8) is recorded as a
conflict.

**A Linear over an F32-stored weight is exempt from `mixed` too** (the owner's
decision of 2026-12-20, on every device). A dispatch of a Linear or router op
that declares f32 activations over the weight read as stored in F32
(`Weight::F32`, f32 accumulation; `DispatchTag::is_f32_weight_exempt`) and is
not the S5i router is filed under `f32_weight`, not `linear`: the weight's data
type comes from the file, not from a choice of route. Bonsai-2's `ssm_alpha` /
`ssm_beta`, which the publisher stores F32 and which have no int8 form, are the
case. A kernel declares `Weight::F32` only over a weight the graph declares F32
(the precision log files any other as inconsistent; "Checked against the
buffers", above), which is the dtype the file stores it in: the loader widens no
Linear weight to F32 on a GPU backend (it widens norms, biases, convolution
weights and MLA's `attn_k_b` / `attn_v_b`, which no Linear reads, and EXL3's f32
dense mode is the CPU reference's only). The exempt Linear is still emulated and
scored as F32, its op keeps its precision in `ops`, and it counts toward the
effective class, so a phase whose only Linears are F32-stored ones classifies as
F32 (or coarser, from its attention). Not exempt: a quantized weight a kernel
decodes to f32 (`Weight::Widened`, such as Qwen3.5's Q8_0 `ssm_alpha` on a shape
gate or a route), and an F32 weight computed in a narrower type (f16 operands).

**Where it shows.** `ForcedLogits::precision` and `GreedyTail::precision` carry
each run's report, and `RunOutcome::precision` and `GreedyRun::precision` the
union over a configuration's prompts. The gate logs one block per run and prompt
(`… precision:`); `infr tune check` prints `precision  prefill: …` and
`precision  decode: …` under each configuration, and `precision  denoise: …`
when a canvas step ran, with the Linear kernels of each data type under a mixed
phase. Its `--json` has a `precision` object per configuration, with a member
for every phase. `scripts/score-gate-log.py` refuses a `denoise:` line, which it
cannot score. A mixed phase reads, for instance:

```text
decode: Int8 MIXED; linear F32 Int8/b32; attention F32; KV F16
  decode linear kernels: <kernel>=F32 … <kernel>=Int8/b32
```

**Tests.** `gpu_seam_tolerance_precision_float_runs_compute_in_no_int8`
(Qwen3-0.6B): the Float run reports no int8 in either phase, the shipped run
reports int8 exactly where it built an int8-activation kernel, and neither has
an untagged op. `gpu_seam_tolerance_precision_reports_a_mixed_decode`
(gemma-3-1b, `gemv.kq_fma` forced on): the decode Linears are int8 and f32, and
the decode reports mixed. `measure_precision` (`INFR_PRECISION_MODELS`, keys of
the tests' model list) prints the report of every configuration the gate runs.
The aggregation's own tests are unit tests in `infr_core::precision` and
`infr_vulkan`'s `precision` (a dispatch left unmarked beside a tagged one is
reported; a mark still pending at an op boundary is dropped; an int8 GEMM
declared with another quantizer than wrote its input, or reading no quantizer's
output, is inconsistent; parts keep an op's precisions apart; every dispatch in
the recorder's source is marked, and marked as rounding where its kernel stores
narrower than f32, which a test reads off the source since no device reaches
them all; and every shader that writes narrower than f32 is listed with where
its rounding is declared, which a test reads off the shaders). Which outputs a
mark rounds is held by
`a_fused_producers_full_precision_output_is_not_recorded_as_rounded`,
`an_int8_gemm_reading_a_fused_producers_full_precision_output_is_inconsistent`
and `a_one_output_rounding_mark_on_several_outputs_is_refused`, the counts by
`every_recorder_dispatch_is_marked` where the source gives them as literals, and
each producer's own split by the GPU test
`multi_output_producers_round_only_what_they_quantize`. The GPU tests above also
assert that no dispatch was inconsistent.
`gpu_seam_tolerance_precision_nocoopmat_reports_no_f16_operand` (gemma-3-1b):
the FloatNoCoopmat run reports no F16-operand dispatch, and the Float run does
on a device with the cooperative-matrix tier. What the gate's configurations
computed in on the RX 7900 XTX and the Raphael iGPU under the AMD Windows driver
on 2026-12-01 is the table below; the mixed phases of later sweeps are under
"Shadow sweeps by device".

Two mixes seen outside those sweeps:

- **Qwen3-30B-A3B Q4_K_M, RX 7900 XTX (recorded 2026-12-10):** the shipped
  prefill mixes `F16-operand` dense projections with `Int8/b32-outlier` experts;
  with `coopmat=false` it reports `Int8` unmixed, with `router F32`.
- **Qwen3-0.6B Q4_K_M prefill, RX 9060 XT (RADV, Mesa 26.3.1, default tuning,
  2026-12-22, identical at `72848e70` and `d74f845f`, which is not on `main`:
  its landed form is `02f1d7cce`):**
  - `gpu` and `gpu-ub32`, prompt 0 (12 tokens): the F16-operand
    `native_gemm_warp_q6k_n128_ag_bm16_fa` beside the Int8/b32
    `native_mmv_mrow_q4k_m16` and `native_mmv_mrow_q6k_m16`.
  - `gpu-ub32`, prompt 1: F32 `native_q4k_rm2_reg` and `native_q4k_rm2_reg_res`;
    F16-operand `native_gemm_warp_q4k_sk_ag_fa`,
    `native_gemm_warp_q6k_n128_ag_fa` and `native_gemm_warp_q6k_sk_ag_fa`;
    Int8/b32 `native_mmv_mrow_q6k_m4_res` and `native_mmv_mrow_q6k_o4_m4`.
  - `gpu-float-ub32`, prompt 1: F32 `native_q4k_rm2_reg`,
    `native_q4k_rm2_reg_res`, `native_q6k`, `native_q6k_res` and
    `native_q6k_rm2` beside the same three F16-operand GEMMs.

Recorded 2026-12-01, on the Windows box (Vulkan0 RX 7900 XTX and Vulkan1 Raphael
iGPU, both on the AMD Windows driver), the first precision report over the
gate's configurations, short prompts only:

| Model, configuration (class)                       | RX 7900 XTX prefill   | RX 7900 XTX decode | Raphael prefill | Raphael decode |
| -------------------------------------------------- | --------------------- | ------------------ | --------------- | -------------- |
| Qwen3-0.6B `gpu` (Int8)                            | Int8                  | Int8 **mixed**     | Int8            | Int8 **mixed** |
| Qwen3-0.6B `gpu-ub32` (Int8)                       | Int8 **mixed**        | Int8 **mixed**     | Int8 **mixed**  | Int8 **mixed** |
| Qwen3-0.6B `gpu-float` (Float)                     | F16-operand           | F32                | F32             | F32            |
| Qwen3-0.6B `gpu-float-ub32` (Float)                | F16-operand **mixed** | F32                | F32             | F32            |
| Qwen3-0.6B `gpu-float-static` (Float)              | F16-operand           | F32                | F32             | F32            |
| Qwen3-0.6B `gpu-kv-q8-float` (KvQ8)                | F16-operand, KV q8_0  | F32, KV q8_0       | F32, KV q8_0    | F32, KV q8_0   |
| gemma-3-1b `gpu` (Int8)                            | Int8 **mixed**        | Int8 **mixed**     | Int8            | Int8 **mixed** |
| gemma-3-1b `gpu-ub32` (Int8)                       | Int8 **mixed**        | Int8 **mixed**     | Int8            | Int8 **mixed** |
| gemma-3-1b `gpu-float`, `-ub32`, `-static`         | F16-operand           | F32                | F32             | F32            |
| gemma-3-1b `gpu-float-nocoopmat*` (FloatNoCoopmat) | F32                   | F32                | F32             | F32            |

Attention computed in F32 in every phase of every run here (short prompts: no
cooperative-matrix attention tile ran), and the KV format was f16 except in
`gpu-kv-q8-float`. No dispatch went untagged under the per-dispatch check (a
dispatch carrying neither a data type nor a neutral mark): the table is from the
runs re-taken under it, which reproduced the first runs' report line for line.

**The stored shader tokens.** `crates/infr-vulkan/src/precision_tokens/*.snap`
holds each built kernel's precision-bearing tokens (narrow types, casts to them,
`precise`, `exact_div`, top-level integer constants), split by shader build
family, and the test `every_stems_precision_tokens_are_the_stored_ones` fails
with the per-stem diff when a shader's source no longer matches. After reading
the diff, regenerate the snapshots with
`INFR_TEST_TOKENS_UPDATE=1 cargo nextest run -p infr-vulkan -E 'test(every_stems_precision_tokens)'`
and review the diff.

## The op tap

The per-kernel tests hold a kernel to its order on synthetic inputs. The op tap
holds each op of a real run to the emulated reference on the inputs the GPU
itself read there (plan 41 S1).

```bash
INFR_DEV=Vulkan0 cargo nextest run -p infr-llama --release --locked \
  --test gpu_op_tap --run-ignored all --test-threads 1 --no-capture
```

**What it does.** `infr_vulkan::op_tap` is off unless a test starts it on the
thread that executes the graphs; no config, variable or flag reaches it.
Started, the forward's own command buffer copies what each op's kernels read
ahead of them and what they wrote behind them into host buffers, on the static
recording and on the decode replay's (read back after each replay). A replay
tape recorded with the tap in another state is recorded again. The graph gains
no output, so fusion and kernel choice are the untapped run's. A fused run of
ops (`Rope` or `QkNormRope` with its `WriteKv`, `Linear` with its `Add`, the MLA
key write, a folded EXL3 projection) is one unit.

The test then rebuilds each unit as a graph of its own and runs it twice on the
CPU over the captured bytes: emulating, from the entry the gate's emulation
takes for that op in that forward, and on the plain f32 reference. A replayed
tape's cache ops do not hold their position and depth in the graph, so they come
from the replay's `params`; a RoPE reads its position from the `positions`
input, which has to match. No error carries from one unit into the next.

A scratch tensor is as wide as its widest user, so before a unit is rebuilt the
`x` and `dst` of each of its `Linear`s and `Hadamard`s, and the `dst` of each of
its `CopyStrided`s, are cut to the prefix the op uses (no other op's tensors are
cut), and a strided copy counts the elements it writes. A recurrent state (the
convolution's history, DeltaNet's `S`) is read and written by one op: it is
captured on both sides of the op, and its figures are listed apart from the
outputs', since its rows are history slots or value heads and not tokens.

Only the projections, the attention and the KV stores have entries in the run's
report, and a KV store's entry is a rounding, not arithmetic: an op can be
rebuilt on the CPU in the same code for the emulation as for the f32 reference.
So the output marks what it observes, `(emulation = f32 here)` on a unit whose
emulated output is byte-equal to its f32 output on the captured inputs, and "in
part" on a table row of which only some units are. A state and the outputs are
each marked by their own bytes.

One ignored test per cell runs prompt 0 along the CPU reference's tokens, as the
gate does, the prefill and every decode step: gemma3-1b and `ernie-0.3b-q4`,
each in the `gpu` and `gpu-ub32` configurations, and Ternary-Bonsai-2 2B as
`bonsai2-2b` (Q2_0) and `bonsai2-2b-pq2_0` in `gpu`. Where
`VulkanBackend::declares_int8_order` is false they skip before the run: int8 sum
orders are measured under RADV only, so on another driver (AMD's on Windows,
with the RX 9060 XT and the Raphael iGPU, is one) they check nothing. Each
asserts that:

- the tapped run's tokens, logits bit for bit, precision report and built
  kernels are the untapped run's;
- every op of every forward was captured once;
- what a unit read of a tensor an earlier unit of its forward wrote is what that
  unit was captured leaving there;
- a recurrent state is zeros for the run's first forward, is for each later one
  what the forward before it left, and is changed by its op;
- a Ternary-Bonsai-2 cell compared every op family of that model (Hadamard,
  DeltaNet, convolution, Linear, attention, norm, activation, RoPE, embedding)
  in the prefill and in decode;
- every int8 Linear of every forward has a declared order, is among the tapped,
  and is bit-equal to the emulation; the one kind accepted without an order is a
  prefill Linear computed by the int8 GEMM (`native_gemm_mmq_*`), which the test
  prints and does not compare;
- where the GPU stored an output as f16, each op reading it declared that it
  reads f16, which is what rounds it in an emulated run.

It prints every unit of the prefill and of the first decode step, then per phase
the units farthest from the emulation, the worst unit of each op family, and the
worst figures of each op family and of each kind of unit, ranked by the worst
block. For each of the first two rows of the prefill's first forward it prints
the worst figures by kind of unit alone, ranked by that row's worst block, with
no states. The figures, for the emulation and for the f32 reference, are the
elements equal bit for bit, the largest difference, and the RMS difference over
the RMS of the GPU's output: over the whole tensor, over its worst row, and over
its worst block of 32 elements (the int8 quantizer's), by which the units are
ranked.

**What it does not show.**

- Weights and host inputs are read back from the GPU's buffers, so a wrong
  upload is the same on both sides and invisible.
- The copies sit between full barriers, which would also order two dispatches
  that lack a barrier of their own: a tapped run cannot show such a race.
- A CPU output is f32; for an f16 output of the GPU it is rounded to f16 before
  the two are compared.
- An intermediate a fused kernel never writes is not read: the unit's output is.
- Reported as untapped, and failing the test, not silently dropped: a paged
  `MoeFfn`, a streamed weight, the replay's `e2b_gate` pair, and a chained
  decode, whose steps overwrite one recording's copies. Metal has no tap.
- A cache written in place counts only the elements some run changed.
- A strided copy that wrote outside its own elements is not seen in its own
  figures, and nothing past the prefix an op uses of a wider scratch is
  compared.
- It measures each op alone, not how the differences compound through later ops.

**gemma3-1b and `ernie-0.3b-q4` on the RX 7900 XTX** (RADV, Mesa 26.3.2,
2026-12-23, `1013c600` plus the change that added the tap):

- Every int8 Linear with a declared order is bit-equal to the emulation on the
  GPU's inputs, in all four cells: in the prefill 156 (gemma3) and 108 (ERNIE),
  over the decode steps 5024 and 3488. None lacks a declared order.
- Prompt 0 is shorter than a `gpu-ub32` chunk, so each model's `gpu-ub32`
  figures equal its `gpu` ones: these cells do not exercise a chunked prefill.
- Worst 32-element block's relative RMS difference from the emulation, and the
  worst whole tensor's, each as prefill / decode:

  | Unit                                 | gemma3 block    | gemma3 tensor   | ERNIE block     | ERNIE tensor    |
  | ------------------------------------ | --------------- | --------------- | --------------- | --------------- |
  | RoPE (`qk_norm_rope`, `rope_f16`)    | 4.1e-4 / 5.5e-4 | 4.8e-5 / 2.1e-4 | 4.8e-4 / 4.7e-4 | 1.5e-5 / 9.3e-5 |
  | attention                            | 3.9e-6 / 4.7e-6 | 6.5e-7 / 1.5e-6 | 8.7e-6 / 1.0e-5 | 1.2e-6 / 3.4e-6 |
  | `gelu_mul_fused`, `silu_mul_fused`   | 3.9e-6 / 4.0e-6 | 1.9e-7 / 2.2e-7 | 2.8e-7 / 2.3e-7 | 7.1e-8 / 1.7e-7 |
  | `rmsnorm`                            | 9.3e-7 / 1.0e-6 | 5.1e-7 / 9.8e-7 | 1.1e-6 / 1.2e-6 | 4.4e-7 / 1.1e-6 |
  | prefill LM head (`native_gemm_warp`) | 4.8e-6 / -      | 2.4e-6 / -      | 1.1e-5 / -      | 4.1e-6 / -      |

  The RoPE differences are a few f16 elements per unit, at most 7.8e-3 in size.
  For the first four rows the emulation's figures are the f32 reference's; the
  LM head, whose activations are f16, is farther from the f32 reference in its
  worst block: 9.7e-4 (gemma3) and 1.7e-3 (ERNIE).

- For scale, the int8 Linears, bit-equal to the emulation, are up to 5.7e-2
  (gemma3) and 3.0e-1 (ERNIE) from the f32 reference in their worst block.
- In the first two rows of the prefill, the worst block is: gemma3,
  `qk_norm_rope`'s, 2.2e-4 in row 0 and 4.1e-4 in row 1; ERNIE, the LM head's
  5.5e-6 in row 0 and `rope_f16`'s 7.6e-5 in row 1.

**The same cells on the Raphael iGPU** (RADV, Mesa 26.3.2, 2026-12-23,
`0a37b7bd`): every int8 Linear with a declared order is bit-equal to the
emulation, in the prefill 156 of 156 (gemma3) and 108 of 108 (ERNIE), over the
decode steps 5024 of 5024 and 3488 of 3488. The prefill LM head is an int8 GEMM
there (`native_gemm_mmq_*`) with no declared order, which is open.

So the distance between the gate's emulated run and its GPU run on gemma3's
first row ("What computing the int8 Linears in the GPU's order moved") is not an
emulated int8 Linear disagreeing with its kernel. How far the int8 quantizer
amplifies differences of this size is in "Int8 amplification of small
differences".

**gemma3-1b and `ernie-0.3b-q4` on the RX 9060 XT** (RADV, Mesa 26.3.1,
2026-12-23, `45e1b02c` plus the change that added the Ternary-Bonsai-2 cells):

- Every int8 Linear with a declared order is bit-equal to the emulation in all
  four cells: in the prefill 156 (gemma3) and 108 (ERNIE), over the decode steps
  3776 and 608. None lacks a declared order. Decode has fewer int8 Linears than
  on the XTX: this card runs the Q4_K GEMVs of decode in f32
  (`native_q4k_rm2_reg`).
- Each model's `gpu-ub32` output equals its `gpu` output, line for line.
- Worst 32-element block and worst whole tensor, against the emulation, as
  prefill / decode. Of these rows, only the prefill's LM head has emulation
  figures that are not the f32 reference's:

  | Unit                                   | gemma3 block    | gemma3 tensor   | ERNIE block     | ERNIE tensor    |
  | -------------------------------------- | --------------- | --------------- | --------------- | --------------- |
  | RoPE                                   | 4.1e-4 / 4.2e-4 | 4.8e-5 / 8.4e-5 | 4.8e-4 / 3.6e-4 | 1.5e-5 / 1.9e-4 |
  | attention                              | 3.9e-6 / 3.1e-6 | 6.5e-7 / 9.7e-7 | 8.7e-6 / 8.6e-6 | 1.2e-6 / 3.0e-6 |
  | `gelu_mul_fused`, `silu_mul_fused`     | 3.9e-6 / 4.2e-6 | 1.9e-7 / 2.0e-7 | 2.8e-7 / 2.7e-7 | 7.1e-8 / 9.6e-8 |
  | `rmsnorm`                              | 9.3e-7 / 1.4e-6 | 5.1e-7 / 1.3e-6 | 1.1e-6 / 1.1e-6 | 4.4e-7 / 1.1e-6 |
  | prefill LM head (`native_gemm_warp`)   | 1.7e-6 / -      | 9.7e-7 / -      | 1.4e-6 / -      | 4.4e-7 / -      |
  | decode f32 GEMV (`native_q4k_rm2_reg`) | - / 1.7e-6      | - / 8.7e-7      | - / 2.5e-6      | - / 4.2e-7      |

- From the f32 reference, the int8 Linears' worst block is 5.6e-2 / 5.4e-2
  (gemma3) and 3.0e-1 / 2.5e-1 (ERNIE), and the prefill LM head's 9.7e-4 and
  1.7e-3.
- In the first two rows of the prefill, the worst block is: gemma3,
  `qk_norm_rope`'s, 2.2e-4 in row 0 and 4.1e-4 in row 1; ERNIE, the LM head's
  6.7e-7 in row 0 and `rope_f16_bda`'s (the RoPE fused with the KV store) 7.6e-5
  in row 1.

**Ternary-Bonsai-2 2B on the RX 9060 XT** (the same run), `bonsai2-2b` (Q2_0)
and `bonsai2-2b-pq2_0` in `gpu`:

- Every int8 Linear with a declared order is bit-equal to the emulation, in each
  cell: 126 in the prefill and 4064 over the decode steps. None lacks a declared
  order.
- 336 of the prefill's 521 units and 9659 of decode's 15168 are bit-equal to the
  emulation.
- PQ2_0's output equals Q2_0's line for line, the kernels' names aside, so the
  figures below are both formats'.
- The emulation is the f32 reference's for every unit but the int8 Linears and
  the prefill's `native_gemm_q2_0`.
- By op family, against the emulation, as prefill / decode. A recurrent state is
  listed apart:

  | Unit                                   | Worst block     | Worst tensor    |
  | -------------------------------------- | --------------- | --------------- |
  | RoPE (`qk_norm_rope`)                  | 3.4e-4 / 2.9e-4 | 9.0e-6 / 6.1e-5 |
  | DeltaNet, state                        | 5.2e-5 / 5.8e-6 | 2.3e-7 / 1.3e-7 |
  | DeltaNet, output                       | 3.0e-5 / 4.8e-6 | 2.9e-7 / 3.6e-7 |
  | attention                              | 8.8e-6 / 5.3e-6 | 1.2e-6 / 2.1e-6 |
  | prefill LM head (`native_gemm_q2_0`)   | 2.2e-6 / -      | 9.3e-7 / -      |
  | norms, the gated norm included         | 1.0e-6 / 1.5e-6 | 5.0e-7 / 1.5e-6 |
  | F32-weight Linears (`native_gemv_f32`) | 7.2e-7 / 5.4e-7 | 2.9e-7 / 5.4e-7 |
  | convolution, output                    | 3.8e-7 / 4.4e-7 | 7.9e-8 / 1.1e-7 |
  | activations                            | 2.5e-7 / 2.8e-7 | 6.4e-8 / 1.4e-7 |

  No difference in any unit: the int8 Linears, the embedding gather, the
  Hadamard transforms, the strided copies, the residual adds, the KV stores, the
  convolution's state and decode's argmax. The int8 Linears are bit-equal in
  every step, which the test asserts; the others are shown bit for bit for the
  prefill and the first decode step, and as a zero difference for the later
  steps.

- From the f32 reference, the int8 Linears' worst block is 1.7e-2 / 1.5e-2, and
  the prefill LM head's 3.9e-4.
- The worst block against the emulation in each of the prefill's first two rows,
  by unit:

  | Unit                                          | Row 0         | Row 1     |
  | --------------------------------------------- | ------------- | --------- |
  | RoPE                                          | no difference | 1.9e-4    |
  | attention                                     | no difference | 4.4e-6    |
  | int8 Linears                                  | bit-equal     | bit-equal |
  | DeltaNet                                      | 3.0e-5        | 1.1e-5    |
  | LM head (`native_gemm_q2_0`)                  | 1.7e-6        | 2.2e-6    |
  | `rmsnorm`                                     | 9.5e-7        | 8.0e-7    |
  | gated norm (`rmsnorm_gate`)                   | 3.3e-7        | 3.1e-7    |
  | F32-weight Linears (`native_gemv_f32`)        | 3.2e-7        | 7.2e-7    |
  | activations (`silu_mul_fused`, `mul_sigmoid`) | 2.0e-7        | 2.5e-7    |
  | convolution                                   | 1.9e-7        | 2.3e-7    |

So in this run a difference of the logits at row 0 does not come from RoPE or
attention, which show no difference there. Which of the differences above int8
quantization enlarges in the ops after them, and by how much, is not measured.

## Int8 amplification of small differences

The op tap shows the emulated int8 Linears equal to the GPU's on the GPU's own
inputs, and the other ops within about `1e-5`, RoPE within a few f16 elements
("The op tap"). This measures whether differences of that size, carried through
the int8 activation quantizer, can make a distance as large as the GPU's.

```bash
INFR_DEV=Vulkan0 cargo nextest run -p infr-llama --release --locked \
  --test gpu_int8_amplification --run-ignored all --test-threads 1 --no-capture
```

**Method** (`crates/infr-llama/tests/gpu_int8_amplification.rs`, prompt 0, `gpu`
configuration). The GPU run is tapped. The emulated reference then runs as the
gate's scored run does (the same report, the declared orders, the same forced
tokens), and again with seeded noise added to what chosen families of ops wrote:
RoPE, attention, norms, activations and the LM head. `infr_cpu::op_probe` is the
hook, and the families are a list (`support/amplification.rs`, `FAMILIES`), so
another model's op takes an entry.

The noise is the tap's own differences on the same run, taken per op, forward
and row. In each row as many elements move as differed there, each by one of the
measured differences, landing on a seeded element within the same block of the
row's elements ranked by magnitude (`RANK_BLOCK`) and the same exponent binade.
A difference under the type's resolution on its new element moves it one value.
A bit-equal op or row takes none. Each run is asserted to move the tap's share
of elements and its relative RMS, within `SHARE_WITHIN` and `RMS_WITHIN`, and
prints both.

The sets are each family alone; all together; all together on row 0 or row 1 of
the prefill only; all without the norms, then without norms and attention, then
without those and RoPE (what stays if ops are modelled exactly, one family after
another); and the norms alone at a tenth and at ten times their differences. The
first three kinds run in two arms: the int8 Linears as the GPU runs them, and
the same graphs with f32 activations. The others run int8 only. Each figure is
the KL of a perturbed run from the unperturbed run of its own arm. A run with
the differences scaled to zero gives the unperturbed logits bit for bit, and one
seed gives the same bits twice.

**Figures** (RX 7900 XTX, RADV Mesa 26.3.3, 2026-12-24, `a5c79748` plus the
change that added the test), as median (minimum to maximum) over the seeds. The
families' rows are the int8 arm.

`gemma3-1b`, kl_mean:

| Perturbed                              | first                        | prefill                      | decode                    |
| -------------------------------------- | ---------------------------- | ---------------------------- | ------------------------- |
| RoPE                                   | 2.8e-3 (0 to 6.1e-3)         | 3.6e-3 (6.5e-4 to 4.4e-3)    | 1.4e-3 (9.3e-4 to 1.9e-3) |
| attention                              | 0 (0 to 0)                   | 3.0e-4 (8.0e-5 to 1.8e-3)    | 1.1e-3 (8.9e-4 to 1.6e-3) |
| norms (16 seeds)                       | 3.5e-3 (1.3e-3 to 1.5e-2)    | 9.2e-3 (4.2e-3 to 1.5e-2)    | 2.4e-3 (1.7e-3 to 3.4e-3) |
| activations                            | 6.8e-4 (0 to 2.6e-3)         | 1.7e-3 (9.5e-4 to 2.8e-3)    | 1.3e-3 (1.1e-3 to 1.7e-3) |
| LM head                                | 1.5e-11 (6.4e-12 to 3.4e-11) | 1.3e-10 (1.2e-10 to 1.7e-10) | 0 (0 to 0)                |
| all five (32 seeds)                    | 3.6e-3 (1.2e-3 to 2.1e-2)    | 7.5e-3 (2.1e-3 to 1.9e-2)    | 2.3e-3 (1.3e-3 to 3.9e-3) |
| without norms (16 seeds)               | 2.8e-3 (6.4e-12 to 9.2e-3)   | 3.3e-3 (9.9e-4 to 6.7e-3)    | 1.6e-3 (9.2e-4 to 2.0e-3) |
| without norms, attention (16 seeds)    | 2.6e-3 (6.4e-12 to 9.2e-3)   | 3.1e-3 (1.0e-3 to 6.9e-3)    | 1.3e-3 (8.7e-4 to 3.7e-3) |
| without norms, attn, RoPE (16 seeds)   | 1.6e-3 (6.4e-12 to 3.9e-3)   | 2.1e-3 (9.5e-4 to 6.6e-3)    | 1.3e-3 (9.3e-4 to 3.8e-3) |
| norms x0.1 (16 seeds)                  | 3.3e-5 (0 to 5.7e-3)         | 1.6e-3 (2.1e-4 to 6.2e-3)    | 1.7e-3 (9.0e-4 to 4.4e-3) |
| norms x10 (16 seeds)                   | 4.9e-3 (1.7e-3 to 8.9e-3)    | 7.5e-3 (3.8e-3 to 1.8e-2)    | 2.3e-3 (1.4e-3 to 5.5e-3) |
| float arm: largest of any seed and set | 4.2e-7                       | 8.2e-7                       | 4.0e-7                    |
| GPU against the unperturbed run        | 1.1e-2                       | 7.5e-3                       | 2.5e-3                    |

`gemma3-1b`, kl_max:

| Perturbed                              | first                        | prefill                      | decode                    |
| -------------------------------------- | ---------------------------- | ---------------------------- | ------------------------- |
| RoPE                                   | 5.6e-3 (0 to 1.2e-2)         | 1.2e-2 (1.3e-3 to 1.4e-2)    | 4.2e-3 (3.0e-3 to 6.5e-3) |
| attention                              | 0 (0 to 0)                   | 1.5e-3 (2.8e-4 to 8.4e-3)    | 4.4e-3 (2.6e-3 to 5.6e-3) |
| norms (16 seeds)                       | 5.4e-3 (2.3e-3 to 2.8e-2)    | 3.7e-2 (1.1e-2 to 7.3e-2)    | 9.4e-3 (5.1e-3 to 1.7e-2) |
| activations                            | 1.1e-3 (0 to 5.1e-3)         | 5.1e-3 (2.7e-3 to 8.6e-3)    | 5.4e-3 (2.7e-3 to 7.0e-3) |
| LM head                                | 1.9e-11 (8.9e-12 to 4.9e-11) | 3.4e-10 (3.0e-10 to 3.6e-10) | 0 (0 to 0)                |
| all five (32 seeds)                    | 6.0e-3 (2.0e-3 to 4.0e-2)    | 2.4e-2 (4.9e-3 to 1.1e-1)    | 7.6e-3 (3.5e-3 to 1.8e-2) |
| without norms (16 seeds)               | 4.5e-3 (8.9e-12 to 1.8e-2)   | 9.7e-3 (2.5e-3 to 2.1e-2)    | 7.1e-3 (2.6e-3 to 1.2e-2) |
| without norms, attention (16 seeds)    | 4.6e-3 (8.9e-12 to 1.7e-2)   | 1.0e-2 (2.5e-3 to 2.8e-2)    | 4.1e-3 (2.5e-3 to 1.7e-2) |
| without norms, attn, RoPE (16 seeds)   | 2.1e-3 (8.9e-12 to 7.4e-3)   | 6.3e-3 (2.7e-3 to 2.2e-2)    | 5.4e-3 (2.7e-3 to 1.3e-2) |
| norms x0.1 (16 seeds)                  | 6.5e-5 (0 to 9.4e-3)         | 6.9e-3 (8.0e-4 to 2.6e-2)    | 5.6e-3 (2.7e-3 to 1.4e-2) |
| norms x10 (16 seeds)                   | 9.0e-3 (2.8e-3 to 1.7e-2)    | 2.6e-2 (8.2e-3 to 9.5e-2)    | 8.5e-3 (3.7e-3 to 2.9e-2) |
| float arm: largest of any seed and set | 7.8e-7                       | 4.1e-6                       | 2.0e-6                    |
| GPU against the unperturbed run        | 2.2e-2                       | 2.2e-2                       | 8.5e-3                    |

`ernie-0.3b-q4`, kl_mean:

| Perturbed                              | first                        | prefill                      | decode                    |
| -------------------------------------- | ---------------------------- | ---------------------------- | ------------------------- |
| RoPE                                   | 3.8e-4 (0 to 9.3e-4)         | 1.0e-3 (6.0e-4 to 1.4e-3)    | 1.6e-3 (1.5e-3 to 1.8e-3) |
| attention                              | 5.5e-4 (0 to 7.3e-4)         | 1.1e-3 (7.9e-4 to 1.4e-3)    | 1.8e-3 (1.6e-3 to 1.9e-3) |
| norms (16 seeds)                       | 6.5e-4 (2.7e-4 to 7.7e-4)    | 1.1e-3 (7.0e-4 to 1.5e-3)    | 1.8e-3 (1.5e-3 to 2.4e-3) |
| activations                            | 0 (0 to 7.9e-4)              | 6.5e-4 (0 to 8.6e-4)         | 1.2e-3 (9.0e-4 to 1.4e-3) |
| LM head                                | 8.0e-11 (7.7e-11 to 1.0e-10) | 1.7e-10 (1.2e-10 to 2.5e-10) | 0 (0 to 0)                |
| all five (32 seeds)                    | 7.2e-4 (4.1e-4 to 1.6e-3)    | 1.1e-3 (7.5e-4 to 1.5e-3)    | 1.8e-3 (1.5e-3 to 2.8e-3) |
| without norms (16 seeds)               | 7.0e-4 (3.4e-5 to 1.1e-3)    | 1.1e-3 (7.4e-4 to 1.4e-3)    | 1.9e-3 (1.4e-3 to 2.3e-3) |
| without norms, attention (16 seeds)    | 6.9e-5 (8.1e-11 to 1.6e-3)   | 1.0e-3 (7.0e-4 to 1.4e-3)    | 1.6e-3 (1.5e-3 to 2.4e-3) |
| without norms, attn, RoPE (16 seeds)   | 7.9e-11 (7.6e-11 to 7.9e-4)  | 1.7e-4 (1.2e-10 to 9.1e-4)   | 1.2e-3 (7.8e-4 to 1.4e-3) |
| norms x0.1 (16 seeds)                  | 2.5e-4 (0 to 6.5e-4)         | 1.3e-4 (0 to 5.2e-4)         | 1.2e-3 (6.6e-5 to 2.0e-3) |
| norms x10 (16 seeds)                   | 8.6e-4 (6.5e-4 to 2.6e-3)    | 1.3e-3 (9.4e-4 to 1.9e-3)    | 1.8e-3 (1.5e-3 to 2.4e-3) |
| float arm: largest of any seed and set | 8.9e-7                       | 1.3e-6                       | 8.2e-7                    |
| GPU against the unperturbed run        | 6.5e-4                       | 1.1e-3                       | 1.9e-3                    |

`ernie-0.3b-q4`, kl_max:

| Perturbed                              | first                        | prefill                     | decode                    |
| -------------------------------------- | ---------------------------- | --------------------------- | ------------------------- |
| RoPE                                   | 7.7e-4 (0 to 1.9e-3)         | 2.4e-3 (1.2e-3 to 3.8e-3)   | 7.7e-3 (5.3e-3 to 1.0e-2) |
| attention                              | 1.1e-3 (0 to 1.5e-3)         | 2.5e-3 (1.6e-3 to 4.4e-3)   | 7.5e-3 (5.8e-3 to 1.4e-2) |
| norms (16 seeds)                       | 1.3e-3 (5.4e-4 to 1.5e-3)    | 2.3e-3 (1.2e-3 to 3.5e-3)   | 8.5e-3 (5.8e-3 to 1.8e-2) |
| activations                            | 0 (0 to 1.6e-3)              | 1.5e-3 (0 to 2.5e-3)        | 5.4e-3 (4.0e-3 to 8.7e-3) |
| LM head                                | 1.3e-10 (1.3e-10 to 1.8e-10) | 7.8e-10 (2.4e-10 to 1.2e-9) | 0 (0 to 0)                |
| all five (32 seeds)                    | 1.4e-3 (8.3e-4 to 3.2e-3)    | 2.5e-3 (1.1e-3 to 4.3e-3)   | 9.2e-3 (5.1e-3 to 2.6e-2) |
| without norms (16 seeds)               | 1.4e-3 (6.8e-5 to 2.3e-3)    | 2.3e-3 (1.6e-3 to 3.7e-3)   | 8.9e-3 (5.0e-3 to 1.9e-2) |
| without norms, attention (16 seeds)    | 1.4e-4 (1.4e-10 to 3.2e-3)   | 2.3e-3 (1.2e-3 to 3.8e-3)   | 8.2e-3 (5.6e-3 to 1.1e-2) |
| without norms, attn, RoPE (16 seeds)   | 1.3e-10 (1.3e-10 to 1.6e-3)  | 3.5e-4 (2.4e-10 to 2.5e-3)  | 5.7e-3 (4.0e-3 to 8.7e-3) |
| norms x0.1 (16 seeds)                  | 4.9e-4 (0 to 1.3e-3)         | 2.7e-4 (0 to 1.6e-3)        | 6.2e-3 (5.0e-4 to 1.4e-2) |
| norms x10 (16 seeds)                   | 1.7e-3 (1.3e-3 to 5.2e-3)    | 2.5e-3 (1.8e-3 to 4.2e-3)   | 8.5e-3 (6.2e-3 to 1.7e-2) |
| float arm: largest of any seed and set | 1.8e-6                       | 6.1e-6                      | 5.3e-6                    |
| GPU against the unperturbed run        | 1.3e-3                       | 2.0e-3                      | 1.3e-2                    |

- The LM head's noise reaches no later op, and moves nothing to speak of.
- gemma3 embeddings are bit-equal to the emulation; ERNIE's differ in the sign
  of some zeros only. No noise is added to them.

**One row's noise.** All five families were also run with the noise on one row
of the prefill only, row 0 or row 1 (the prompt's position), sized from the
tap's figures for that row, 8 seeds each; a run holds every other row of each
perturbed tensor to its bits. Attention is bit-equal to the emulation on row 0
in both models, and so is ERNIE's RoPE, so those take no noise there. The KL at
positions 0 and 1 alone, as median (minimum to maximum), int8 arm:

| Model     | Noise on | position 0                 | position 1                |
| --------- | -------- | -------------------------- | ------------------------- |
| gemma3-1b | row 0    | 1.2e-3 (8.3e-4 to 2.4e-3)  | 3.4e-3 (2.4e-3 to 1.6e-2) |
| gemma3-1b | row 1    | 0                          | 4.3e-3 (1.9e-3 to 1.3e-2) |
| gemma3-1b | GPU      | 5.9e-4                     | 2.2e-2                    |
| ERNIE     | row 0    | 1.7e-5 (2.6e-11 to 1.7e-5) | 1.5e-3 (4.9e-4 to 1.5e-3) |
| ERNIE     | row 1    | 0                          | 1.4e-3 (5.8e-4 to 1.7e-3) |
| ERNIE     | GPU      | 1.7e-5                     | 1.3e-3                    |

The float arm's figures for the same noise are at most `1.3e-6`. So on gemma3 it
is position 1 that the GPU is far off at, not position 0, and noise on either
row 0 or row 1 alone reaches `1e-2` at position 1 (row 0 feeds row 1 through
attention; noise on row 1 cannot reach position 0).

**Where the emulated run parts from the GPU.** The same test compares the
emulated prefill, on its own inputs, with the GPU's captures of the same ops.
gemma3's embedding is bit-equal, and the first norm differs by a relative RMS of
`3.2e-7`. At the first int8 Linear that flips 7 of 12672 activation codes and no
scale, and the output differs by `3.7e-4`. Per layer, over the int8 Linears
(codes and scales that differ) and the worst unit's relative RMS difference. Q,
K and V read one input, so its codes and scales count three times; "RoPE out"
covers the query's RoPE only, since the key's is fused into the cache write:

| Model, layer | codes differ  | scales differ | Linear in | attention out | RoPE out | norm out |
| ------------ | ------------- | ------------- | --------- | ------------- | -------- | -------- |
| gemma3, 0    | 11233/137984  | 2593/4312     | 5.18e-03  | 1.27e-03      | 5.33e-04 | 4.61e-03 |
| gemma3, 1    | 48030/137984  | 4064/4312     | 1.81e-02  | 1.31e-02      | 8.59e-03 | 1.40e-02 |
| gemma3, 2    | 61424/137984  | 4170/4312     | 2.47e-02  | 1.70e-02      | 1.32e-02 | 2.10e-02 |
| gemma3, 4    | 82506/137984  | 4223/4312     | 3.63e-02  | 2.72e-02      | 1.74e-02 | 2.98e-02 |
| gemma3, 8    | 98914/137984  | 4270/4312     | 7.46e-02  | 5.27e-02      | 3.81e-02 | 8.63e-02 |
| gemma3, 13   | 108425/137984 | 4269/4312     | 8.18e-02  | 8.18e-02      | 6.64e-02 | 9.45e-02 |
| gemma3, 20   | 106922/137984 | 4256/4312     | 6.09e-02  | 6.09e-02      | 4.80e-02 | 7.03e-02 |
| gemma3, 25   | 98638/137984  | 4260/4312     | 6.79e-02  | 6.79e-02      | 4.71e-02 | 7.37e-02 |
| ERNIE, 0     | 5827/101376   | 945/3168      | 3.17e-03  | 3.91e-04      | 1.57e-04 | 1.45e-03 |
| ERNIE, 1     | 35354/101376  | 2370/3168     | 9.76e-03  | 7.89e-03      | 4.68e-03 | 9.76e-03 |
| ERNIE, 2     | 42495/101376  | 2588/3168     | 2.16e-02  | 1.79e-02      | 7.33e-03 | 1.35e-02 |
| ERNIE, 4     | 50111/101376  | 2769/3168     | 2.31e-02  | 2.31e-02      | 9.78e-03 | 1.88e-02 |
| ERNIE, 8     | 53132/101376  | 2764/3168     | 3.58e-02  | 3.58e-02      | 1.68e-02 | 2.26e-02 |
| ERNIE, 13    | 52198/101376  | 2859/3168     | 3.10e-02  | 3.10e-02      | 1.58e-02 | 2.20e-02 |
| ERNIE, 17    | 51629/101376  | 2892/3168     | 3.90e-02  | 3.90e-02      | 1.24e-02 | 1.54e-02 |

The difference is there from layer 0 and grows at the Linears and through the
layers, then holds level.

**What this shows.** With int8 Linears, noise of the size the tap measured moves
the emulated run by a KL of the same order as the GPU's distance, in all five
families together and in several alone (not in every one: attention alone stays
at 0 on gemma3's first rows, and activations alone stay at 0 in the median on
ERNIE's first rows). Removing one family at a time confirms no single family
carries the whole distance: on gemma3, even with norms, attention and RoPE
exact, activations alone still give a median `1.6e-3` on first and `2.1e-3` on
prefill; on ERNIE, removing norms, attention and RoPE drops first to `7.9e-11`
and prefill to `1.7e-4`, while decode stays at `1.2e-3`. Scaling norms by 0.1
drops gemma3's first median to `3.3e-5` (still `5.7e-3` max when a code flips),
while scaling by 10 saturates near the 1x level. With float Linears the same
noise gives, in the median over the seeds of each whole-run set, a KL about
three orders of magnitude smaller or more; the KL goes about as the square of
the logit change, so the logits move by less than that ratio. So the int8
quantizer amplifies these differences, far enough to produce the GPU's distance.

gemma3's first rows are the cell that fails, and there the GPU is farther than
the typical perturbed run: its kl_mean `1.1e-2` is reached by 3 of the 32 seeds
of all five families (median `3.6e-3`, largest `2.1e-2`). Its kl_max `2.2e-2` is
reached by 3 (median `6.0e-3`, largest `4.0e-2`). These are one observation, not
two: the first rows are two, position 1 carries almost all of the distance, so
kl_mean is about half of kl_max. Its prefill and decode figures, and ERNIE's,
lie inside the seeds' range (19 of 32 seeds reach ERNIE's first kl_max and
kl_mean).

**What it does not show.** That the GPU's distance does arise this way: the
noise is random and independent from element to element, the GPU's differences
are not. Nor was any one op shown to start it: the per-layer comparison is of a
whole run, so it cannot separate the norm's first difference from what RoPE,
attention and the activations add later. The float arm is not what the GPU runs.
Only prompt 0, the `gpu` configuration, two models and one card were measured,
and on one row only rows 0 and 1.

## The kernel inventory

Plan 41's slice S0c defines a fully modelled phase by the list of every kernel
the binding cells dispatch: `ernie-0.3b-q4` decode and `gemma3-1b`'s first
phase, each on `gpu` and `gpu-ub32` over prompt 0. The precision log gives it:
beside what each classified op computed in, it counts every dispatch by graph,
op index, op name and kernel (`PhaseMath::dispatched`), and under the same key
the dispatches of the ops it does not classify (`PhaseMath::unclassified`). A
dispatch under no op of a phase is counted apart (`PrecisionReport::unplaced`):
the decode replay's `params_advance`, before the first op, and `id_log`, after
the last, under the open forward's phase, and likewise the `bw_sweep` that
measures the cache size when `attn_split.decode_gqa_heads` is `auto` and no size
is known. So every dispatch the recorder makes while the log is on is listed. An
op is the one the adapter opened: a kernel that does a fused op's work too is
listed under it, and a RoPE that writes the KV cache itself is listed as that
`WriteKv`, among the classified ops. The counts are of dispatches recorded: a
replayed decode records each forward the gate's forced run makes, and a chain
that replays one recording adds none. None of these counts changes a verdict, a
score, a refusal or a cache key.

`list_the_kernels_of_the_binding_cells`
(`crates/infr-llama/tests/gpu_kernel_inventory.rs`) makes the cells' runs
through the gate (`gate::evaluate_with`, so through the reference cache and the
replayed decode; it never sets `INFR_SEAM_REPLAY=0`), once per lane layout of
the int8 GEMV. Each layout pins both `mmv_mrow` parameters, above any setting,
environment variable or tuning file:

| Layout          | `mmv_mrow.o4_all_widths` | `mmv_mrow.o4_max_in_f` |
| --------------- | ------------------------ | ---------------------- |
| mixed           | `false`                  | its generic default    |
| all four-output | `true`                   | its generic default    |
| all two-output  | `false`                  | `0`                    |

The test prints which of them the device runs with nothing pinned (all
four-output on an integrated GPU), and fails when the user's tuning sets either
parameter, since that print would then not be the device's. It fails unless the
three layouts dispatched different `native_mmv_mrow` builds in decode. That is
not asked of the prefill: past 8 rows the GEMV takes its `_m16` build before
either parameter is read.

It also fails where a model or device is missing, where a run's rows could not
be scored or the run was not emulated, and where a report lacks what a replayed
run records, a `params_advance` in decode for every step among it. A watchdog
(`GATE_TIMEOUT`, credited with CPU reference compute) stops a hung layout. Run
it on one device at a time:

```text
INFR_DEV=Vulkan0 gatr job --what "kernel inventory" -- \
  cargo nextest run -p infr-llama --release --test gpu_kernel_inventory \
  --run-ignored all --test-threads 1 --no-capture
```

Per device, layout, run and phase it prints each kernel with its dispatch count
and the ops that dispatched it, `classified` or `unclassified`, the phase's
shadow class, the kernels under no op, and each run's `UNEXPECTED` shadow lines.
The run-level near-tie minimum, which one prompt cannot meet, is printed apart
as no verdict on the cell; the gate's own known-defect lines above the summary
still count it as `UNEXPECTED`. These lines cover the cells and prompt 0 only; a
device's default-tuning baseline is its full gate sweep ("Running it").

**The list** (2026-12-23, RX 7900 XTX at `422446bf` and Raphael at the change
that landed as `a4b7e8cd`, RADV, Mesa 26.3.2). `gpu` and `gpu-ub32` dispatch the
same kernels in every cell, and both cards the same ones except in the prefill's
LM head. The last column is the plan 41 slice that models the kernel; the
binding phases are `ernie-0.3b-q4`'s decode and `gemma3-1b`'s first token, which
its prefill kernels compute.

| Kernels                                                                                                                                      | Cells and phases           | Slice      |
| -------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------- | ---------- |
| `native_mmv_mrow_{q4k,q6k}_m16`                                                                                                              | both, prefill              | S1         |
| `native_mmv_mrow_{q5_0,q8_0}_m16`                                                                                                            | gemma3, prefill            | S1         |
| `native_mmv_mrow_{q4k,q6k}`: `_m4`, `_o4_m4` (`_packed_meta` on q4k)                                                                         | both, decode, by layout    | S1         |
| the same with `_res`                                                                                                                         | ERNIE, decode, by layout   | S1         |
| `native_mmv_mrow_{q5_0,q8_0}`: `_m4`, `_o4_m4`                                                                                               | gemma3, decode, by layout  | S1         |
| `quant_q8`                                                                                                                                   | both, prefill and decode   | S1         |
| `rmsnorm`                                                                                                                                    | both, prefill and decode   | S2b        |
| `qk_norm_rope`, `qk_norm_rope_bda`; `_dyn`, `_dyn_bda` in decode                                                                             | gemma3, prefill and decode | S2b        |
| `attn_kv_bda`; `attn_kv_dyn_bda` in decode                                                                                                   | both, prefill and decode   | S2c        |
| `silu_mul_fused`                                                                                                                             | ERNIE, prefill and decode  | S2d        |
| `gelu_mul_fused`                                                                                                                             | gemma3, prefill and decode | S2d        |
| XTX: `native_gemm_warp_q6k_n128_ag_bm16` (ERNIE), `native_gemm_warp_q8_0_n128_ag_bm16` (gemma3)                                              | prefill's LM head          | S3         |
| Raphael: `native_gemm_mmq_q6k_streamed` (ERNIE), `native_gemm_mmq_q8_0` (gemma3)                                                             | prefill's LM head          | S3         |
| `add`, `rope_f16`, `rope_f16_bda` and their `_dyn` twins                                                                                     | see the note               | order-free |
| `embed_gather_q6k`, `embed_gather_q8_0`, `store_f16_bda`, `store_f16_dyn_bda`, `copy_buffer`, the XTX's `store_f16`, `argmax_part`, `argmax` | both                       | order-free |
| `params_advance`, `id_log`                                                                                                                   | both, decode, under no op  | no float   |

`add` runs in both models' prefill and gemma3's decode (ERNIE's decode fuses it
into the `_res` GEMVs); `rope_f16*` runs in ERNIE only. RoPE's sine and cosine
are `rope_sincos`, not built-ins. The decode's LM head is an int8 GEMV above, so
S1 covers it. No fused-quantizer build and no split attention or combine ran.
Decode took the replay path in every run.

## Shadow sweeps by device

Until 2026-12-22 a mixed phase failed the shadow gate and had known-defect
entries of its own; the records below are as each run reported them.

Recorded 2026-12-11 to 2026-12-13 as each machine ran plan 23 S7's shadow
whole-model gate on its own devices: first the RX 7900 XTX and the Raphael iGPU
under RADV (the ranked list below), then each machine in turn.

Measured with `INFR_TOL_REFCACHE=on` under Mesa RADV `26.3.1-arch1.3` on
`Vulkan0` (AMD Radeon RX 7900 XTX, RADV NAVI31) and `Vulkan1` (AMD Ryzen 9
9950X3D iGPU, RADV RAPHAEL_MENDOCINO) across all 8 cached/synthetic gate models
(`bonsai-1.7b-q1_0`, `exl3-qwen3-0.6b-3.0bpw`, `gemma3-1b`, `qwen3-0.6b`,
`qwen3-1.7b`, `synthetic-f16`, `synthetic-f32`, `synthetic-moe`), using S7's
`SHADOW_KL_MULTIPLE = 2.5` and `SHADOW_FLOORS`
(`crates/infr-llama/src/tolerance/shadow/bounds.rs`). Every clean unmixed float
run (`F32` and `F16-operand`) passed on both GPUs (including `qwen3-0.6b`
`gpu-float-ub32` prompt 2 on `Vulkan0`, which still misses today's `TABLE` row
under [`qwen3-ub32-prefill-rdna3`](../backlog/qwen3-ub32-prefill-rdna3.md) at
`8.7249e-5 > 8.5e-5` but passes S7 cleanly at `kl_max = 3.545e-5` vs
`bound = 1.026e-4`). Unmixed `qwen3-1.7b` `Int8` (`gpu`, `gpu-ub32`) and `KV8`
(`gpu-kv-q8-float`) and `bonsai-1.7b-q1_0` `F32` all passed on `Vulkan1`.

Every observed shadow failure and `NotEmulated` gap, ranked by severity (feeds
plan 23 S8's known-defects list and follow-up kernel/emulation fixes):

1. **P1 (numeric top-1 disagreement) — `gemma3-1b` full-`Int8` prefill on
   `Vulkan1` (Raphael iGPU, `gpu` and `gpu-ub32`, prompt 2, 180 tokens):**
   - Measured: `prefill [Int8]` `top1 = 68/69` over `1.50`-nat near-tie margin
     with **1 disagreement at position 156 (`widest miss = 1.682 nats`)**,
     identical on `gpu` and `gpu-ub32`. KL itself is comfortably within bound
     (`kl_max = 7.6234e-1` vs `offset = 7.5282e-1` / `bound = 1.8821e0`,
     `0.41x`; `kl_mean = 6.8779e-2` vs `offset = 7.4261e-2` /
     `bound = 1.8565e-1`, `0.37x`).
   - Root cause: `gemma-3-1b`'s large activation outliers make plain 32-block
     int8 activation quantization (`native_gemm_mmq_*` / `dp4a`, which runs on
     no-coopmat devices like Raphael) extremely sensitive to summation-order
     code flips across layers. (`Vulkan0` did not hit this because its coopmat
     prefill runs `F16-operand` on prompts 1–2.) Needs either outlier-aware int8
     prefill (`experts_hi`-style) / float prefill policy (plan 22) or a tracked
     S8 known-defect entry until fixed.

2. **P2 (numeric `kl_max` miss) — `qwen3-0.6b` `gpu-kv-q8-float` prompt 0 decode
   (`KV8`) on `Vulkan0` (RX 7900 XTX):**
   - Measured: `decode [KV8]` `kl_max = 6.0174e-3` at position 33 vs shadow
     bound `5.6855e-3` (`offset = 2.2742e-3`, `2.65×` offset, `+5.8%`;
     `kl_mean = 5.3192e-4` vs `bound = 1.0000e-3`, `top1 = 27/27`, unmixed).
     Prompts 1 and 2 on `Vulkan0`, all 3 prompts of `qwen3-1.7b`
     `gpu-kv-q8-float` on `Vulkan0`, and all 3 prompts of both models on
     `Vulkan1` pass (`Vulkan1` `qwen3-0.6b` p0 decode `kl_max = 1.7958e-3` vs
     `offset = 2.0649e-3` / `bound = 5.1622e-3`, `0.35x`).
   - Root cause: on `Vulkan0`, prefill computes in `F16-operand` (RDNA3 WMMA
     coopmat, whose accumulate rounding
     ([`coopmat-negative-zero-product`](../backlog/coopmat-negative-zero-product.md),
     "The RDNA3 cooperative-matrix accumulate") is modelled per kernel, not
     whole-model) before quantizing K/V into `q8_0`; 1-ulp prefill perturbations
     flip `q8_0` KV codes that amplify at decode position 33. Tracked for S8 /
     RDNA3 WMMA whole-model emulation evaluation. The entry was removed on
     2026-12-27, when the cell stopped failing
     ([Entries that did not fire](#entries-that-did-not-fire-on-dbc3dd9a1-2026-12-27)).

3. **P2 (emulation coverage gap, `NotEmulated`) — `exl3-qwen3-0.6b-3.0bpw` on
   BOTH `Vulkan0` and `Vulkan1` (`gpu`, `gpu-ub32`, `gpu-float-static`, all 3
   prompts):**
   - Refusal:
     `the table refuses the run: cpu backend: the emulated GPU run filed no Linear at Prefill op 2 of graph 0b78df01b4bd5d0e: the CPU built another graph than the GPU ran`
     (plus on `Vulkan0` `gpu-ub32` p1, `1 conflicted op` before graph
     execution).
   - Root cause: Vulkan exposes `Capabilities::exl3 = Exl3Weights::Native`
     (emitting `Op::Hadamard` + packed EXL3 trellis ops), whereas
     `CpuBackend::reference_emulating` exposes `Exl3Weights::DenseF32` (dense
     dequantized `Op::Linear`, no `Op::Hadamard`), so their graph op indices
     diverge. Emulating EXL3 runs needs graph-shape parity (or an EXL3 emulation
     mode) before S9 switches EXL3 off `TABLE`.
   - **Fixed (2026-12-22):** `GraphShape::native_exl3` now makes the emulated
     reference build the GPU's rotated graph, and the `exl3-qwen3-*`
     `-graph-mismatch` entries were removed.
   - **Confirmed on the Raphael iGPU (2026-12-22):** on RADV, Mesa 26.3.2, no
     cooperative matrix, `gpu_seam_tolerance_exl3_qwen3` passes in 1057 s. All 9
     emulated verdicts pass (`gpu`, `gpu-ub32`, `gpu-float-static`, prompts 0 to
     2): no `UNEXPECTED`, no `STALE`, no refusal, no mix, every phase `F32`
     class. Worst `kl_max` is 7.7368e-6 in prefill (`gpu-ub32`, prompt 2,
     position 105) and 6.6628e-6 in decode (`gpu`, prompt 2, position 194)
     against a bound of 5.0000e-5; worst `kl_mean` is 9.2676e-7 against
     1.0000e-5. Every scored top-1 matched. Measured on the EXL3 fix
     (`606b48a6`, before it was rebased; that commit is not on `main`), before
     mixed phases were scored; no phase of this run mixes, so that rule changes
     nothing in it. The run used `INFR_TOL_REFCACHE=on` (the default): 18
     references were read from the cache and 43 computed and stored.

4. **P3 (mixed prefill, new finding) — `bonsai-1.7b-q1_0` (`gpu`, `gpu-ub32`,
   `gpu-float-static`, all 3 prompts) on `Vulkan0` (RX 7900 XTX):**
   - Measured:
     `prefill [F16-operand]: mixed Linear data types (F32 F16-operand; kernels: native_q1_0=F32, native_gemm_q1_0=F16-operand)`
     (and `native_q1_0_res=F32` on `gpu-ub32` p1). Numeric KL is tiny
     (`kl_max <= 3.791e-6` vs `bound = 1.000e-4`, `0.04x`). On `Vulkan1` (no
     coopmat), all 3 configs are unmixed `F32` and PASS cleanly (`<= 1.280e-6`,
     `0.03x`).
   - Root cause: on coopmat devices, some `Q1_0` prefill projections dispatch
     `native_gemm_q1_0` (`F16-operand`) while others fall back to `native_q1_0`
     (`F32`). Fed the known-defects list.

5. **P3 (known mixed shipped Int8 phases) — `gemma3-1b`, `qwen3-0.6b`, and
   `qwen3-1.7b` (`gpu` and `gpu-ub32`):**
   - `gemma3-1b` (`Vulkan0` & `Vulkan1`): `decode [Int8]` mixes `F32`
     (`native_q4k_rm2_reg`, `native_q5_0`, `native_q8_0`) + `Int8/b32`
     (`native_mmv_mrow_*`) on all 3 prompts; `Vulkan0` also mixes `prefill` p0
     (`F16-operand` `native_gemm_warp_*` + `Int8/b32`
     `native_mmv_mrow_q5_0_m16`). Numeric KL passes (`<= 0.59x` on `Vulkan0`,
     `<= 0.56x` on `Vulkan1`; note P1 above for `Vulkan1` p2 prefill top-1).
   - `qwen3-0.6b` (`Vulkan0` & `Vulkan1`): `decode [Int8]` mixes `F32`
     (`native_q4k_rm2_reg`, `native_q6k` on small projections under 2 Mi
     elements) + `Int8/b32` (`native_mmv_mrow_*`) on all emulated prompts.
     Numeric KL passes (`<= 0.66x` on `Vulkan0`, `<= 0.55x` on `Vulkan1`).
   - `qwen3-1.7b` (`Vulkan0` only): `prefill [Int8]` p0 mixes `F16-operand`
     (`native_gemm_warp_*`) + `Int8/b32` (`native_mmv_mrow_*_m16`); `decode` is
     unmixed `Int8` and passes (`0.52x`). On `Vulkan1`, all 3 prompts of both
     `gpu` and `gpu-ub32` are completely unmixed `Int8` and PASS!

6. **P4 (known `ub32` tail-chunk conflicts, `NotEmulated`,
   [`emulation-attention-gaps`](../backlog/emulation-attention-gaps.md)):**
   - Prompt 1 (34 tokens: 33 prefilled as a 32-row chunk + 1-row tail chunk, the
     last token going to decode) hits conflicted ops sharing `(graph, op_index)`
     on `Vulkan0` (`qwen3-0.6b` `gpu-ub32` & `gpu-float-ub32` 169 ops;
     `qwen3-1.7b` `gpu-ub32` & `gpu-float-ub32` 169 ops; `synthetic-f16`
     `gpu-ub32` 13 ops; `exl3-qwen3-0.6b-3.0bpw` `gpu-ub32` 1 op) and on
     `Vulkan1` (`qwen3-0.6b` `gpu-ub32` 56 ops). Every `gpu-float-ub32` run on
     `Vulkan1` is conflict-free and passes.

### office-infr: Intel Xe1 ANV and NVIDIA MX550 (2026-12-11)

Run:
`INFR_DEV=VulkanN INFR_TOL_REFCACHE=on cargo nextest run -p infr-llama --release --test gpu_tolerance --run-ignored only --test-threads 1 --no-capture --no-fail-fast -E 'test(gpu_seam_tolerance)'`
on the office laptop (i7-1355U), release at `5ba5a243`. Xe1 (`Vulkan0`, Mesa ANV
26.3.1): 26/26 tests passed, **74 PASS / 8 FAIL / 71 NOT_EMULATED**, 4392 s.
MX550 (`Vulkan1`, 620.85.02): 25/26 passed, **76 PASS / 6 FAIL / 71
NOT_EMULATED**, 3219 s; the one test failure is `gpu_seam_tolerance_bonsai2`
with the figures "The table" records for that model's MX550 diagnosis
(`gpu-ub32` prompt 2 decode KL 9.2740e-3 over 5.9e-3, mean 3.6126e-4 over
3.4e-4), not a new finding.

New on these devices:

- **`gemma3-1b` `Int8` decode mixes F32 and Int8 on both, with a signature
  unlike RADV's** (P3 above): `native_gemv_kq_warp_q4k/q6k` (F32) +
  `native_mmv_mrow_q5_0_o4_m4`/`q8_0_o4_m4` (Int8), on `gpu` and `gpu-ub32`, all
  3 prompts, both devices. The MX550's numeric misses: p0 decode kl_max
  1.5125e-2 over 1.0e-2 (both configs); p1 has the mixed failure only; p2 first
  kl_max 8.7616e-1 over 7.1135e-1, mean 6.2322e-1 over 4.8146e-1, plus one top-1
  disagreement each in first (pos 0, 1.586 nats) and prefill (pos 156, 1.682
  nats). On the Xe1 the same mixing fails all 3 prompts, with the numeric miss
  only on p1 (decode kl_max 6.3592e-2 over 1.7367e-2, mean 9.6546e-3 over
  3.7666e-3). The first write of this section misattributed the p1 decode pair
  to the MX550: its own capture has p1 mixed-only, and the S8 entries follow the
  capture. Those entries landed (`gemma3-1b-gpu-int8-decode-mixed-xe1` with its
  `kl-max`/`kl-mean` twins, the `gpu-ub32` set, and the twelve `mx550` entries
  after them; the two Int8 first `kl_max` `mx550` ones were pruned later, under
  [`kv8-order-floor`](../backlog/kv8-order-floor.md), and the two Xe1 decode
  `kl_max` ones were removed on 2026-12-26), scoped to a non-coopmat integrated
  Xe1 under ANV and to the MX550's device id.
- **`NotEmulated` (71 on each):** the same device-independent family as above —
  qwen35's `GraphShape`/`gated_rmsnorm` mismatch (43), EXL3's dense-vs-native
  graph indices (23), and `ub32` conflicted tails (5) — none matched by an S8
  entry on these devices. S9 cannot switch qwen35/EXL3 off `TABLE` here until
  the graph-shape parity lands
  ([`mx550-bonsai2-decode-bound`](../backlog/mx550-bonsai2-decode-bound.md) for
  qwen35; item 3 above for EXL3). **Fixed (2026-12-19):**
  `GraphShape::gated_rmsnorm` now makes the emulated reference build the GPU's
  fused `Op::GatedRmsNorm` graph, and the qwen35 and Bonsai-2 `-graph-mismatch-`
  entries were removed (confirmation on a GPU pending). **Fixed (2026-12-22):**
  EXL3's too (item 3 above).
- **`qwen35` `Int8` decode mixes F32 and Int8 on both (2026-12-20):**
  `gpu_seam_tolerance_qwen35` on `main` at `c6d83d49`, `INFR_TOL_REFCACHE=on`,
  Xe1 (`Vulkan0`, Mesa ANV 26.3.1) and MX550 (`Vulkan1`, NVIDIA 620.85.02). The
  table passes on both. The shadow reports decode as mixed: F32
  `native_gemv_kq_warp_q4k`/`q4k_res`/`q6k`/`q6k_res` beside Int8/b32
  `native_mmv_mrow_q5k_o4_m4`/`q8_0_o4_m4` and the residual `q5k_o4_m4_res`
  (Xe1) or `q5k_m4_res` (MX550), on `gpu` prompts 0 to 2 and `gpu-ub32` prompts
  0 and 2 (`gpu-ub32` prompt 1 is `NOT_EMULATED`). There is no KL, mean or top-1
  shadow miss on these cells. Held by the four
  `qwen35-0.8b-*-int8-decode-mixed-*` entries. A later run (2026-12-20, both
  devices, `INFR_TOL_REFCACHE=on`) on a tree of `1f858fd2` (per-forward
  emulation) plus the office entries and untiled-int8 commits (local commits
  with no sha), these entries among them, emulates `gpu-ub32` prompt 1, which
  then mixes in decode on both devices as well, and in prefill for `qwen3-0.6b`,
  `qwen3-1.7b`, `qwen35-0.8b` and `ernie-0.3b-q4`. The runner sends the last
  prompt token to decode, so the prompt prefills as a 32-row chunk and a tail
  chunk, one row for the Qwen models (34 tokens) and three for ERNIE (36). The
  tail's Q4_K/Q6_K Linears (Qwen) run F32 `native_gemv_kq_warp_*` and one Q6_K
  Linear on ERNIE runs F32 `native_mrow_q6k`, beside the int8 kernels; held by
  the `*-gpu-ub32-int8-prefill-mixed-*` entries.

At capture time no `STALE:` or matched `known,` lines were logged on either
device: the RADV entries' scopes do not cover them. With the S8 entries above,
both devices log
`known, [`shadow-gate-findings`](../backlog/shadow-gate-findings.md) for every `gemma3-1b`cell above and no`STALE:`.

#### int8 against f32 `kq_warp`, per prompt (2026-12-21)

`gemv.kq_warp_act=int8` (since renamed `exp_int8`) against `f32` (the default),
each scored against the f32 CPU reference on the office-infr machine, on a
pre-rename build whose kernel sources equal those of the commit that added the
`exp_native_gemv_kq_warp_*` kernels, apart from the `exp_` rename and
comment-only edits, `INFR_TOL_REFCACHE=on`. Each card ran
`gpu_seam_tolerance_ernie`, `_gemma3`, `_qwen3` and `_qwen35` once per arm.
Prefill was unchanged except the `gpu-ub32` prompt 1 tail chunk, so the prefill
rows that read 1.00× on all three metrics are left out. Each cell is int8 → f32,
with the int8-over-f32 factor in parentheses. `Vulkan0` is the Xe1 (Mesa ANV),
`Vulkan1` the MX550 (NVIDIA proprietary). The gemma3-1b rows are `gpu` decode,
without a factor.

**Xe1 (`Vulkan0`)**

| Model         | Config   | Prompt | Phase   | KL worst, int8 → f32             | KL mean, int8 → f32              | top-k cos worst, int8 → f32 |
| ------------- | -------- | ------ | ------- | -------------------------------- | -------------------------------- | --------------------------- |
| ernie-0.3b-q4 | gpu      | p0     | decode  | 1.168e-02 → 2.585e-03 (4.52×)    | 1.581e-03 → 4.789e-04 (3.30×)    | 0.995232 → 0.999300         |
| ernie-0.3b-q4 | gpu      | p1     | decode  | 4.131e-03 → 1.533e-05 (269.47×)  | 1.324e-03 → 2.108e-06 (628.18×)  | 0.995633 → 0.999984         |
| ernie-0.3b-q4 | gpu      | p2     | decode  | 7.750e-03 → 4.235e-05 (183.01×)  | 1.793e-03 → 2.660e-06 (673.96×)  | 0.994666 → 0.999991         |
| ernie-0.3b-q4 | gpu-ub32 | p0     | decode  | 1.168e-02 → 2.585e-03 (4.52×)    | 1.581e-03 → 4.789e-04 (3.30×)    | 0.995232 → 0.999300         |
| ernie-0.3b-q4 | gpu-ub32 | p1     | decode  | 7.967e-03 → 2.704e-05 (294.65×)  | 1.637e-03 → 5.529e-06 (296.13×)  | 0.991459 → 0.999988         |
| ernie-0.3b-q4 | gpu-ub32 | p2     | decode  | 5.293e-03 → 1.536e-05 (344.63×)  | 1.215e-03 → 1.575e-06 (771.18×)  | 0.998625 → 0.999996         |
| qwen3-0.6b    | gpu      | p0     | decode  | 6.264e-03 → 5.174e-04 (12.11×)   | 6.855e-04 → 1.819e-04 (3.77×)    | 0.996009 → 0.999701         |
| qwen3-0.6b    | gpu      | p1     | decode  | 2.466e-03 → 4.100e-06 (601.41×)  | 1.020e-03 → 7.829e-07 (1302.91×) | 0.998102 → 0.999997         |
| qwen3-0.6b    | gpu      | p2     | decode  | 6.475e-03 → 6.693e-06 (967.41×)  | 1.049e-03 → 1.299e-06 (807.58×)  | 0.995641 → 0.999994         |
| qwen3-0.6b    | gpu-ub32 | p0     | decode  | 6.264e-03 → 5.174e-04 (12.11×)   | 6.855e-04 → 1.819e-04 (3.77×)    | 0.996009 → 0.999701         |
| qwen3-0.6b    | gpu-ub32 | p1     | decode  | 3.151e-03 → 5.076e-06 (620.82×)  | 9.858e-04 → 5.703e-07 (1728.64×) | 0.997470 → 0.999996         |
| qwen3-0.6b    | gpu-ub32 | p1     | prefill | 8.663e-06 → 3.468e-06 (2.50×)    | 8.060e-07 → 5.269e-07 (1.53×)    | 0.999998 → 0.999998         |
| qwen3-0.6b    | gpu-ub32 | p2     | decode  | 1.223e-02 → 4.312e-06 (2836.28×) | 1.096e-03 → 1.025e-06 (1069.26×) | 0.991097 → 0.999999         |
| qwen35-0.8b   | gpu      | p0     | decode  | 1.136e-03 → 2.664e-04 (4.26×)    | 2.343e-04 → 5.961e-05 (3.93×)    | 0.998574 → 0.999742         |
| qwen35-0.8b   | gpu      | p1     | decode  | 9.536e-03 → 1.345e-03 (7.09×)    | 1.002e-03 → 2.574e-04 (3.89×)    | 0.998724 → 0.999115         |
| qwen35-0.8b   | gpu      | p2     | decode  | 1.556e-03 → 8.279e-04 (1.88×)    | 3.481e-04 → 1.132e-04 (3.08×)    | 0.998727 → 0.999307         |
| qwen35-0.8b   | gpu-ub32 | p0     | decode  | 1.136e-03 → 2.664e-04 (4.26×)    | 2.343e-04 → 5.961e-05 (3.93×)    | 0.998574 → 0.999742         |
| qwen35-0.8b   | gpu-ub32 | p1     | decode  | 4.213e-03 → 1.260e-03 (3.34×)    | 1.070e-03 → 2.134e-04 (5.02×)    | 0.996988 → 0.999680         |
| qwen35-0.8b   | gpu-ub32 | p1     | prefill | 1.130e-04 → 7.678e-05 (1.47×)    | 4.642e-06 → 3.473e-06 (1.34×)    | 0.999998 → 0.999998         |
| qwen35-0.8b   | gpu-ub32 | p2     | decode  | 3.291e-03 → 5.599e-04 (5.88×)    | 4.200e-04 → 1.088e-04 (3.86×)    | 0.996424 → 0.999661         |
| gemma3-1b     | gpu      | p0     | decode  | 6.724e-3 → 7.921e-3              | 3.683e-3 → 3.251e-3              | 0.997347 → 0.996393         |
| gemma3-1b     | gpu      | p1     | decode  | 3.614e-1 → 5.336e-2              | 4.157e-2 → 7.765e-3              | 0.654784 → 0.934205         |
| gemma3-1b     | gpu      | p2     | decode  | 1.492e-3 → 2.243e-3              | 1.951e-4 → 1.959e-4              | 0.999722 → 0.999390         |

**MX550 (`Vulkan1`)**

| Model         | Config   | Prompt | Phase  | KL worst, int8 → f32           | KL mean, int8 → f32           | top-k cos worst, int8 → f32 |
| ------------- | -------- | ------ | ------ | ------------------------------ | ----------------------------- | --------------------------- |
| ernie-0.3b-q4 | gpu      | p0     | decode | 1.076e-02 → 3.670e-03 (2.93×)  | 2.107e-03 → 6.138e-04 (3.43×) | 0.996652 → 0.998896         |
| ernie-0.3b-q4 | gpu      | p1     | decode | 8.646e-03 → 3.231e-03 (2.68×)  | 2.357e-03 → 9.368e-04 (2.52×) | 0.992609 → 0.997884         |
| ernie-0.3b-q4 | gpu      | p2     | decode | 5.451e-03 → 1.581e-03 (3.45×)  | 1.609e-03 → 3.677e-04 (4.38×) | 0.995004 → 0.999422         |
| ernie-0.3b-q4 | gpu-ub32 | p0     | decode | 1.076e-02 → 3.670e-03 (2.93×)  | 2.107e-03 → 6.138e-04 (3.43×) | 0.996652 → 0.998896         |
| ernie-0.3b-q4 | gpu-ub32 | p1     | decode | 3.517e-02 → 3.124e-03 (11.26×) | 3.161e-03 → 9.304e-04 (3.40×) | 0.967197 → 0.997979         |
| ernie-0.3b-q4 | gpu-ub32 | p2     | decode | 6.543e-03 → 2.238e-03 (2.92×)  | 1.677e-03 → 3.847e-04 (4.36×) | 0.995460 → 0.999303         |
| qwen3-0.6b    | gpu      | p0     | decode | 2.017e-03 → 7.489e-04 (2.69×)  | 4.830e-04 → 1.658e-04 (2.91×) | 0.998464 → 0.999490         |
| qwen3-0.6b    | gpu      | p1     | decode | 1.375e-02 → 1.112e-03 (12.36×) | 1.692e-03 → 2.872e-04 (5.89×) | 0.993650 → 0.999402         |
| qwen3-0.6b    | gpu      | p2     | decode | 7.508e-03 → 1.939e-03 (3.87×)  | 1.247e-03 → 5.039e-04 (2.47×) | 0.993166 → 0.998814         |
| qwen3-0.6b    | gpu-ub32 | p0     | decode | 2.017e-03 → 7.489e-04 (2.69×)  | 4.830e-04 → 1.658e-04 (2.91×) | 0.998464 → 0.999490         |
| qwen3-0.6b    | gpu-ub32 | p1     | decode | 2.321e-03 → 1.126e-03 (2.06×)  | 1.120e-03 → 2.905e-04 (3.86×) | 0.998325 → 0.999380         |
| qwen3-0.6b    | gpu-ub32 | p2     | decode | 1.363e-02 → 1.991e-03 (6.84×)  | 1.521e-03 → 5.444e-04 (2.79×) | 0.989989 → 0.997608         |
| qwen35-0.8b   | gpu      | p0     | decode | 1.576e-03 → 2.701e-04 (5.83×)  | 1.933e-04 → 4.836e-05 (4.00×) | 0.998198 → 0.999701         |
| qwen35-0.8b   | gpu      | p1     | decode | 4.738e-03 → 1.941e-03 (2.44×)  | 1.304e-03 → 4.439e-04 (2.94×) | 0.995875 → 0.998692         |
| qwen35-0.8b   | gpu      | p2     | decode | 1.477e-03 → 9.784e-04 (1.51×)  | 3.852e-04 → 2.234e-04 (1.72×) | 0.998828 → 0.999063         |
| qwen35-0.8b   | gpu-ub32 | p0     | decode | 1.576e-03 → 2.701e-04 (5.83×)  | 1.933e-04 → 4.836e-05 (4.00×) | 0.998198 → 0.999701         |
| qwen35-0.8b   | gpu-ub32 | p1     | decode | 3.952e-03 → 1.399e-03 (2.82×)  | 1.088e-03 → 4.064e-04 (2.68×) | 0.997070 → 0.999116         |
| qwen35-0.8b   | gpu-ub32 | p2     | decode | 3.888e-03 → 1.455e-03 (2.67×)  | 5.625e-04 → 2.603e-04 (2.16×) | 0.996769 → 0.998496         |
| gemma3-1b     | gpu      | p0     | decode | 2.973e-2 → 2.312e-2            | 2.275e-3 → 3.423e-3           | 0.985439 → 0.989099         |
| gemma3-1b     | gpu      | p1     | decode | 6.726e-2 → 8.697e-2            | 8.504e-3 → 1.083e-2           | 0.955629 → 0.966636         |
| gemma3-1b     | gpu      | p2     | decode | 3.478e-3 → 7.534e-3            | 6.659e-4 → 6.015e-4           | 0.999172 → 0.995531         |

### office-infr: the switched cards' default-tuning audit

At `9471140f`, default tuning, `INFR_TEST_REQUIRE_MODELS` not set, on the Intel
Xe1 (Mesa ANV) and the NVIDIA MX550 (proprietary driver). The rows still bound
beside the emulated checks there. No check on either card was unexpected, and no
known-defect entry stale.

| `gpu_seam_tolerance_*` | Emulated checks passed, per card | Xe1  | MX550                        |
| ---------------------- | -------------------------------- | ---- | ---------------------------- |
| `bonsai2`              | 18                               | pass | failed its `TABLE` row alone |
| `bonsai2_pq2_0`        | 18                               | pass | pass                         |
| `bonsai2_ptq1_0`       | 9                                | pass | pass                         |
| `synthetic_f16`        | 9                                | pass | pass                         |
| `synthetic_f32`        | 9                                | pass | pass                         |
| `synthetic_moe`        | 6                                | pass | pass                         |

The MX550's `bonsai2` miss is `gpu-ub32` prompt 2 decode: KL 9.2740e-3 at
position 183 over 5.9000e-3, mean 3.6126e-4 over 3.4000e-4. The emulated check
passed there (KL 4.1856e-3 against 1.0000e-2).

Beside the table, at the same commit: `bonsai_q1_0` was scored and passed on
both cards. `exl3_qwen3` passed its rows on both, but its emulated check refused
every prompt (a defect in the emulated graph, fixed since), so that verdict is
owed. `lfm3-q4` was scored on the Xe1; on the MX550 the run was stopped inside
it, with no verdict. `lfm3-f16` was skipped on the Xe1 for memory and not
reached on the MX550. What each card has not scored is in
[`xe1-unscored-cases`](../backlog/xe1-unscored-cases.md) and
[`small-card-test-coverage`](../backlog/small-card-test-coverage.md).

### linux-9060xt: RX 9060 XT RADV (2026-12-12)

Run:
`INFR_DEV=Vulkan0 INFR_TOL_REFCACHE=on cargo nextest run -p infr-llama --release --test gpu_tolerance --run-ignored only --test-threads 1 --no-capture --no-fail-fast -E 'test(gpu_seam_tolerance)'`
on `main` at `c3367895`, `Vulkan0` = AMD Radeon RX 9060 XT (RDNA4, gfx1200,
`AmdRdna4`, f16 coopmat and i8 dot), Mesa RADV 26.3.1-arch1.3 (`MESA_RADV`),
kernel 7.3.7.
`Summary [1885.865s] 26 tests run: 24 passed (6 slow), 2 failed, 31 skipped`;
shadow verdicts **81 PASS / 53 FAIL / 22 NOT_EMULATED**. Skipped (not cached
here): `bonsai2-2b`, `bonsai2-2b-pq2_0`, `bonsai2-2b-ptq1_0`,
`exl3-qwen3-0.6b-3.0bpw`. Of the 75 non-PASS cells, 25 were matched by existing
S8 entries and 50 were not; the S8 entries below account for the 50 new ones (34
entries scoped to RDNA4 RADV), which were then replayed against the real table.
No entry applies to the shipped card now that the mixed-phase ones are gone, and
`no_entry_excuses_a_refusal_or_applies_to_the_shipped_rx_9060_xt` holds that,
with the sweeps' refusals matching none. **Since 2026-12-12** the
`radv-rdna4-float-coopmat-off` tuning row sends RDNA4 RADV's F16 and BF16
prefill to the fma GEMM, so the 9 `lfm3-f16` entries (every config) are removed,
which left 25 entries scoped to RDNA4 RADV (45 with the Bonsai-2 entries below).
The 75 and 50 above are the sweep as it ran, before the row. The row's effect on
those cells is measured in `docs/kernel-tuning.md`, `gemm.float_coopmat`.

**ERNIE, LFM3 and Qwen3.5 were run on the RX 7900 XTX and the Raphael iGPU on
2026-12-13** (below, "linux-xtx"). The entries here stay scoped to RDNA4 RADV,
so those runs log the same families as unmatched on the XTX and the iGPU; the
scope has not been widened. `qwen35-0.8b` is device-independent: its refusal
("the CPU built another graph than the GPU ran") is the same on the XTX, the
iGPU and windows-9060xt's AMD Windows sweeps.

New on this device, ranked (accuracy first):

- **Numeric misses on F16-operand (coopmat) prefill, first position
  ([`kernel-tuning.md`](../kernel-tuning.md), `gemm.float_coopmat`).**
  `lfm3-f16` prompt 0, `gpu`, `gpu-ub32` and `gpu-float-static`: first kl_max
  1.9181e-4 at pos 0 over 1.0000e-4 (emulated offset 1.6801e-5) and first
  kl_mean 1.0126e-4 over 2.3032e-5 (emulated offset 9.2127e-6); `gpu-ub32`
  prompt 2 first kl_mean 3.4098e-5 over 3.1757e-5 (offset 1.2703e-5). `lfm3-q4`
  prompt 0, `gpu-float`, `gpu-float-ub32` and `gpu-float-static`: first kl_mean
  2.8232e-5 over 2.0000e-5 (offset 4.5143e-6; **fixed 2026-12-13** by the
  `radv-rdna4-coopmat-fresh-acc` row, their three known defects removed).
  Against the emulated offset the GPU sits about 11x farther at position 0 on
  `lfm3-f16` prompt 0 (1.9181e-4 against 1.6801e-5, and 1.0126e-4 against
  9.2127e-6), about 6x on `lfm3-q4` prompt 0 (2.8232e-5 against 4.5143e-6) and
  about 2.7x on `lfm3-f16` `gpu-ub32` prompt 2 (3.4098e-5 against 1.2703e-5): an
  unmodelled error in F16-operand prefill to investigate.

  **Coopmat masked.** `INFR_NO_COOPMAT=1`,
  `INFR_DEV=Vulkan0 INFR_TOL_REFCACHE=on cargo nextest run -p infr-llama --release --test gpu_tolerance --run-ignored only --test-threads 1 --no-capture --no-fail-fast -E 'test(=gpu_seam_tolerance_lfm3)'`
  at 45341d0b:

  - Summary: `Summary [ 317.038s] 1 test run: 1 passed (1 slow), 56 skipped`.
  - Every LFM3 float cell's shadow verdict is PASS. lfm3-f16 prompt 0 first
    kl_max is 3.8309e-7 with coopmat masked, against 1.9181e-4 with coopmat on
    (the shadow line, scored against the emulated reference; the like-for-like
    f32 distance is 1.379423e-4 → 3.830911e-7 below). The Int8 configs still
    fail on their mixed phases, and `lfm3-q4 gpu-ub32` (Int8) prompt 1 is
    NOT_EMULATED ("119 conflicted ops").

  **GPU distance to the plain f32 reference.** First phase, lfm3-f16 `gpu`,
  coopmat on → masked (confounded, because the global mask also changes
  attention):

  - p0: kl_max 1.379423e-4 → 3.830911e-7; kl_mean 7.308972e-5 → 2.315413e-7.
  - p1: kl_max 1.909852e-4 → 6.613001e-7.
  - p2: kl_max 5.319119e-5 → 1.627132e-7.
  - lfm3-q4 gpu-float-static p1 first: kl_max 3.273888e-4 → 2.389575e-6.

- **Mixed phases, by model:**
  - `ernie-0.3b-q4`, `qwen3-1.7b` and `lfm3-q4` `Int8` decode (`gpu`,
    `gpu-ub32`) mix F32 and Int8/b32: the `radv-rdna4-q4k-decode-float` tuning
    row (`crates/infr-vulkan/src/tuning/table.toml`,
    `mmv_mw.decode_int8@q4_k = false`) makes Q4_K decode F32
    (`native_q4k_rm2_reg`, `_res`), while Q6_K decode stays Int8
    (`native_mmv_mrow_q6k_m4`, `_m4_res`, `_o4_m4`); ernie and lfm3 also run
    some Q6_K decode as F32 (`native_q6k`). Every prompt on `gpu`; on `gpu-ub32`
    every prompt except prompt 1, which is a conflicted-ops refusal for
    `ernie-0.3b-q4`, `lfm3-q4` and `qwen3-1.7b` (below).
  - `lfm3-q4` prefill mixes F32 (`native_q4k`) with F16-operand coopmat GEMMs
    (`native_gemm_warp_q4k_*`, `native_gemm_warp_q6k_*`): on `Int8` `gpu` and
    `gpu-ub32` prompt 0 also with Int8/b32 `native_mmv_mrow_q4k_m16` and
    `native_mmv_mrow_q6k_m16`; on the three `gpu-float*` configs, every prompt.
  - `lfm3-f16` prefill mixes F32 `native_gemv_f16_anyk` with F16-operand
    `native_gemm_f16` and `native_gemm_warp_f16_sk` on `gpu`, `gpu-ub32` and
    `gpu-float-static`, every prompt.
- **`NotEmulated`:** `qwen35-0.8b` is refused on every config ("the emulated GPU
  run filed no Linear at Prefill op 2 of graph fe8b76e00a54f0fa: the CPU built
  another graph than the GPU ran"), a graph-shape parity gap like EXL3's. Beyond
  that, `gpu-ub32` prompt 1 hits conflicted ops from the short tail chunk on
  `ernie-0.3b-q4` (109 ops), `lfm3-q4` (119 ops) and `qwen35-0.8b` (127 ops,
  also on `gpu-float-ub32`). **Fixed (2026-12-19):** `GraphShape::gated_rmsnorm`
  now makes the emulated reference build the GPU's fused `Op::GatedRmsNorm`
  graph, and the qwen35 and Bonsai-2 `-graph-mismatch-` entries were removed
  (confirmation on a GPU pending).

The two non-shadow test failures of the run:

- **`gpu_seam_tolerance_qwen3_1_7b` misses its `TABLE` row**:
  `gpu-float prompt 2 first: mean KL 7.2124e-6 over 7.0000e-6`, and the same for
  `gpu-float-static`. Its shadow verdicts PASS. The row is not widened (rows
  never are; S9 retires `TABLE`). **Fixed (2026-12-13)** by the
  `radv-rdna4-coopmat-fresh-acc` tuning row: the cell reads 3.583064e-6 (worst
  6.473582e-6) with it, bit-identical misses at `53eac501`, `c3367895`,
  `21048df0` and `fa312854` before it (the row's `evidence` in
  `crates/infr-vulkan/src/tuning/table.toml`).
- **`gpu_seam_tolerance_precision_router_is_not_mixed` failed deterministically
  on this 16 GB card**: Qwen3-30B-A3B Q4_K_M was refused with "VRAM budget
  exceeded: 108.0 MiB requested + 15.58 GiB already in use (live driver
  budget) > 15.67 GiB budget"; a re-run alone gave the same in 1.05 s, so it was
  not the known drop-lag refusal. The test gated on `forced::device_for` (host
  room only) rather than the resident check. Fixed: it and every other
  `gpu_tolerance.rs` test that runs a resident forced Vulkan run now gate on
  `forced::placement` (`crates/infr-llama/tests/support/forced.rs`), so on a
  device without room for a resident run they skip with a printed `skip:` line.
  Re-run on the RX 9060 XT on 2026-12-12, the router test skipped with
  `skip: qwen3-30b-moe needs up to 19.23 GB of device memory; the device can still allocate 16.75 GB, on Vulkan0 (AMD Radeon RX 9060 XT (RADV GFX1200))`;
  the nextest summary was `1 test run: 1 passed, 56 skipped`. The planted-bug
  demonstrations' device gate changed too: on discrete cards they now also check
  the resident floor for 1x the model
  (`forced::resident_device_beside_copy_for`); the host room stays priced at 2x
  for the clean and planted copies open together. The planted demonstrations
  were not run on the GPU.

**Bonsai-2 2B on the RX 9060 XT (RDNA4 RADV), run at `fa312854`.** The three
GGUFs the sweep above skipped (`Q2_0`, `PQ2_0`, `PTQ1_0`) were cached and run
with default tuning and with `gemm.coopmat_fresh_acc=true`; both arms report the
same 45 unexpected shadow cells. All 45 are `NotEmulated`, now known defects
(`bonsai2-2b-<q2_0|pq2_0|ptq1_0>-<config>-graph-mismatch-rdna4` and
`...-tail-conflict-rdna4`, scoped to RDNA4 RADV like the `qwen35-0.8b` ones,
since removed):

- **40 are the graph-shape parity gap**: "the emulated GPU run filed no Linear
  at Prefill op 4 of graph 1be9cadefa67d675: the CPU built another graph than
  the GPU ran", every prompt of every config except that `gpu-ub32` and
  `gpu-float-ub32` prompt 1 report the conflict below instead. Vulkan sets
  `Capabilities::gated_rmsnorm` true unconditionally
  (`crates/infr-vulkan/src/init/capabilities.rs`, except the TP wrapper in
  `tp.rs`) and emits `Op::GatedRmsNorm`; the CPU sets it false
  (`crates/infr-cpu/src/lib.rs`) and emits `Op::QkNorm` + `Op::GatedAct`, so it
  is device-independent. Evidence off this device: the `Q2_0` gate hit the op-4
  refusal on the MX550, and the office-infr sweep above counts the same
  `GraphShape`/`gated_rmsnorm` mismatch on Xe1 and the MX550 without a per-model
  breakdown (nothing is recorded for `PQ2_0` or `PTQ1_0` there). The entries
  stay per device, as the `qwen35-0.8b` ones do. The `qwen35-0.8b`
  graph-mismatch entries' matcher ("filed no Linear at Prefill op") does not pin
  the op; the Bonsai-2 ones pin "op 4", and the `qwen35` ones are a candidate
  for the same tightening. `Q2_0` and `PQ2_0` run `gpu`, `gpu-ub32`,
  `gpu-float`, `gpu-float-ub32`, `gpu-float-static` and `gpu-kv-q8-float`;
  `PTQ1_0` runs `gpu`, `gpu-ub32` and `gpu-float-static`. **Fixed
  (2026-12-19):** `GraphShape::gated_rmsnorm` now makes the emulated reference
  build the GPU's fused `Op::GatedRmsNorm` graph, and the qwen35 and Bonsai-2
  `-graph-mismatch-` entries were removed (confirmation on a GPU pending).
- **5 are the ub32 tail conflict**
  ([`emulation-attention-gaps`](../backlog/emulation-attention-gaps.md)): "127
  conflicted ops in one run" on `gpu-ub32` prompt 1 of all three models and
  `gpu-float-ub32` prompt 1 of `Q2_0` and `PQ2_0`, the tail-conflict class
  above. The cause was not investigated for these models; other devices are
  unverified, since the office-infr sweep's 5 ub32 conflicted tails are not
  broken down by model.

**Per-forward emulation rerun, Qwen3-0.6B (2026-12-22, RX 9060 XT, Mesa RADV
26.3.1, `72848e70`, `INFR_TOL_REFCACHE` `on`, the default).**
`gpu_seam_tolerance_qwen3` exceeds no bound and fails only on two stale entries,
`qwen3-0.6b-gpu-ub32-tail-conflict-rdna4` and
`qwen3-0.6b-gpu-float-ub32-tail-conflict-rdna4`, as does a build of `3df65581`
with test-only additions, from before the closed plan 43 split the Vulkan
adapter into modules (`72848e70` is `main` after that split). Both entries are
removed, and `no_entry_excuses_a_refusal_or_applies_to_the_shipped_rx_9060_xt`
asserts that Qwen3-0.6B's two refusals are unexpected.

**Later gate runs on the RX 9060 XT: the other `ub32` tail-conflict entries.**
On 2026-12-24, release builds of `main` at `70cb7b8e`, runs under Mesa 26.3.1
RADV (Qwen3-1.7B, ERNIE-4.5-0.3B Q4_K_M, LFM3 Q4_K_M, Qwen3.5-0.8B and the
Bonsai-2 quantizations) and under the AMD Windows driver 26.12.1 (ERNIE, LFM3
Q4_K_M, both Qwen3 sizes and Qwen3.5) reported the `ub32` tail-conflict entries
for those models stale, the ones described above and in the sweeps below among
them. They are removed, and the replays of that card's cells require each
refusal to be unexpected. The two Qwen3 `-amd-windows` entries among them named
every AMD card with coopmat on that driver; only the RX 9060 XT was run. Under
RADV, phases still mix data types in many cells: prefill under `gpu` as well as
under the `ub32` and float configurations, and decode too (Qwen3.5 `gpu` and
`gpu-ub32` among them). A mixed phase is no failure (the owner's decision of
2026-12-22): it is judged at the strictest fixed limits of its types ("The
shadow whole-model gate", above), and the mixed-phase entries are removed. LFM3
Q4 `gpu` prompt 0 prefill mixes F16-operand
(`native_gemm_warp_q6k_n128_ag_bm16_fa`) and Int8/b32
(`native_mmv_mrow_q4k_m16_packed_meta`, `native_mmv_mrow_q6k_m16`) on the RX
9060 XT under RADV (`25e1b4a2e`, 2026-12-26): against the emulated reference, KL
max 3.586e-3 and mean 1.790e-3, 7 of 7 top-1 above the margin. It passes: the
limits computed from the offset of the mix's own emulation are 1.224e-2 and
5.793e-3. The F16-operand floors (1.0e-4 and 2.0e-5) are far below the figures,
but a floor is only the least a limit can be. No F32 kernel runs there because
`mmv_mrow.min_elems` defaults to 0, which gives the small Q4_K Linears the int8
multi-row GEMV: at `70cb7b8e`, setting only `mmv_mrow.min_elems=8388608` brings
`native_q4k` back in a 12-token prefill, while the previous `mmv_mrow.min_m` (3)
and `mmv_mw.min_elems` (2097152) do not. Under the AMD Windows driver the stale
ERNIE Q4, Gemma-3, LFM3 Q4 and Qwen3-0.6B entries are removed (below). An exl3
run on RDNA4 RADV is owed
([`precision-s2-gaps`](../backlog/precision-s2-gaps.md)).

**The exl3 entry on the RX 7900 XTX.** On 2026-12-27,
`gpu_seam_tolerance_exl3_qwen3` on the RX 7900 XTX (Mesa RADV 26.3.3,
`dbc3dd9a1`, `INFR_TOL_REFCACHE=on`, `turboderp/Qwen3-0.6B-exl3` branch
`3.0bpw`) stayed inside its rows and reported only
`exl3-qwen3-gpu-ub32-tail-conflict-rdna3-radv` stale, now removed: `gpu-ub32`
prompt 1's prefill keeps 281 ops by forward. The Raphael iGPU (RADV) passed the
same gate with nothing stale. The `exl3` graph-mismatch entries still match, so
the cell was not emulated then, for that reason. The mismatch is fixed since,
and those entries are gone.

**The exl3 entry on the RX 9060 XT under AMD Windows.** On 2026-12-28,
`gpu_seam_tolerance_exl3_qwen3` on the RX 9060 XT (AMD Windows driver 26.12.1,
the build that landed as `11c083cd8`, `INFR_TOL_REFCACHE=on`) stayed inside its
rows and failed only on the stale
`exl3-qwen3-gpu-ub32-tail-conflict-rdna4-amd-windows`, now removed.

#### The stale AMD Windows entries

**The rerun.** Unless a sentence says otherwise, the figures below come from one
rerun of the seam gates of Qwen3-0.6B, Gemma-3, LFM3 Q4 and ERNIE Q4 on both
cards: a release build of `dbc3dd9a1` with the table and test edits that remove
these entries (the `gemma3-1b-gpu-ub32-prefill-top1-rdna2-win` one was removed
afterwards, on the rerun's own report), AMD Windows driver 26.12.1, 2026-12-27,
one card at a time, `INFR_TOL_REFCACHE=on`, `INFR_TEST_REQUIRE_MODELS=all`.

**RX 9060 XT: Qwen3-0.6B, Gemma-3 and LFM3 Q4.** Earlier runs of
`gpu_seam_tolerance_qwen3`, `gpu_seam_tolerance_gemma3` and
`gpu_seam_tolerance_lfm3_q4` on the RX 9060 XT (`Vulkan0`) named the entries
below stale, and they are removed. All three gates passed on the rerun. In every
mixed decode cell the decode's Linears now run `Int8/b32` only. The figures are
the largest among the prompts the entry covered. In the decode rows, kl_max is
held to its row's limit, the larger of the shadow bound and the row's floor, and
kl_mean to its bound. The LFM3 Q4 prefill row is a mixed phase, so both its
figures are shown against the strict limit for mixed phases (described below);
the `gpu-ub32` prompt 0 prefill has the same figures.

| Entry (`…-rdna4-win`)                     | Prompts | Runs as now               | Largest kl_max (limit)                  | Largest kl_mean (bound)   |
| ----------------------------------------- | ------- | ------------------------- | --------------------------------------- | ------------------------- |
| `qwen3-0.6b-gpu-decode-mixed-f32-i8`      | 0, 1, 2 | decode `Int8/b32`         | `5.8499e-3` p2 pos 195 (`4.8351e-2`)    | `9.7911e-4` (`2.5385e-3`) |
| `qwen3-0.6b-gpu-ub32-decode-mixed-f32-i8` | 0, 2    | decode `Int8/b32`         | `1.4709e-2` p2 pos 195 (`2.3463e-2`)    | `1.2092e-3` (`2.1093e-3`) |
| `gemma3-1b-gpu-decode-mixed-f32-i8`       | 0, 1, 2 | decode `Int8/b32`         | `1.2858e-2` p1 pos 62 (`3.0909e-1`)     | `2.2926e-3` (`7.1117e-3`) |
| `gemma3-1b-gpu-ub32-decode-mixed-f32-i8`  | 0, 1, 2 | decode `Int8/b32`         | `1.2858e-2` p1 pos 62 (`3.0909e-1`)     | `2.2926e-3` (`7.1117e-3`) |
| `gemma3-1b-gpu-float-ub32-decode-kl-max`  | 2       | decode `F32`              | `6.9080e-5` p2 pos 179 (`2.1558e-4`)    | `4.1212e-6` (`2.0000e-5`) |
| `lfm3-q4-gpu-prefill-mixed-f32-f16-i8`    | 0       | `F16-operand`, `Int8/b32` | prefill `3.2228e-3` pos 6 (`8.2287e-3`) | `1.3165e-3` (`3.4833e-3`) |
| `lfm3-q4-gpu-decode-mixed-f32-i8`         | 0, 1, 2 | decode `Int8/b32`         | `3.0103e-3` p1 pos 63 (`1.0000e-2`)     | `8.2392e-4` (`2.0000e-3`) |
| `lfm3-q4-gpu-ub32-decode-mixed-f32-i8`    | 0, 2    | decode `Int8/b32`         | `2.5054e-3` p0 pos 24 (`1.0000e-2`)     | `5.3864e-4` (`2.0000e-3`) |

The Gemma-3 `kl_max` cell read `2.4197e-4` at that position when it was entered.
The LFM3 `gpu` prompt 0 prefill is not cleared: it lost its F32 `native_q4k` but
still mixed, so the gate, to which a mix was a failure then, logged it
`UNEXPECTED`. The commit that moved each result was not isolated.

**RX 9060 XT: ERNIE Q4. Raphael iGPU: ERNIE Q4, Qwen3-0.6B and Gemma-3.**
Earlier runs of `gpu_seam_tolerance_ernie_q4` on the RX 9060 XT (`Vulkan0`), and
of it, `gpu_seam_tolerance_qwen3` and `gpu_seam_tolerance_gemma3` on the Raphael
iGPU (`Vulkan1`), named the entries below stale, and they are removed. Those
runs, on 2026-12-27, were built from `main` at `2d58193c3` plus the earlier
removals. The figures are from the rerun and read as in the table above. The
ERNIE Q4 gate on both cards and the Raphael's Qwen3-0.6B gate passed on it.

The Raphael's Gemma-3 gate did not: table rows are over their bounds on prompt 1
of `gpu` and `gpu-ub32` and on prompt 2 of `gpu`, which is open. The rerun also
logs `UNEXPECTED` on prompt 2's prefill of `gpu-float-ub32` and
`gpu-float-nocoopmat-ub32`: `kl_max` `1.2064e-4` at pos 115 over its row limit
`1.0666e-4` (shadow bound `6.3913e-5`). The earlier run had `7.5218e-5` there,
inside the limit. Those two lines are not part of the test failure, and their
cause has not been looked for.

| Entry                                                  | Prompts | Runs as now       | Largest kl_max (limit)               | Largest kl_mean (bound)   |
| ------------------------------------------------------ | ------- | ----------------- | ------------------------------------ | ------------------------- |
| `ernie-0.3b-q4-gpu-decode-mixed-f32-i8-rdna4-win`      | 0, 1, 2 | decode `Int8/b32` | `1.5542e-2` p0 pos 36 (`1.7472e-2`)  | `2.7277e-3` (`3.5868e-3`) |
| `ernie-0.3b-q4-gpu-ub32-decode-mixed-f32-i8-rdna4-win` | 0, 2    | decode `Int8/b32` | `1.5542e-2` p0 pos 36 (`1.7472e-2`)  | `2.7277e-3` (`3.5868e-3`) |
| `ernie-0.3b-q4-gpu-decode-mixed-f32-i8-rdna2-win`      | 0, 1, 2 | decode `Int8/b32` | `1.0851e-2` p1 pos 41 (`1.9870e-2`)  | `2.5071e-3` (`5.7041e-3`) |
| `ernie-0.3b-q4-gpu-ub32-decode-mixed-f32-i8-rdna2-win` | 0, 2    | decode `Int8/b32` | `9.0237e-3` p0 pos 36 (`1.7472e-2`)  | `1.8744e-3` (`3.5868e-3`) |
| `qwen3-0.6b-gpu-decode-mixed-f32-i8-rdna2-win`         | 0, 1, 2 | decode `Int8/b32` | `1.1686e-2` p0 pos 33 (`2.8744e-2`)  | `1.3762e-3` (`4.5286e-3`) |
| `qwen3-0.6b-gpu-ub32-decode-mixed-f32-i8-rdna2-win`    | 0, 2    | decode `Int8/b32` | `1.1686e-2` p0 pos 33 (`2.8744e-2`)  | `1.4833e-3` (`3.4663e-3`) |
| `gemma3-1b-gpu-first-kl-max-rdna2-win`                 | 0       | first `Int8/b32`  | `7.2983e-3` p0 pos 1 (`1.2146e-2`)   | `3.8468e-3` (`7.2357e-3`) |
| `gemma3-1b-gpu-ub32-first-kl-max-rdna2-win`            | 0       | first `Int8/b32`  | `7.2983e-3` p0 pos 1 (`1.2146e-2`)   | `3.8468e-3` (`7.2357e-3`) |
| `gemma3-1b-gpu-decode-mixed-f32-i8-rdna2-win`          | 0, 1, 2 | decode `Int8/b32` | `5.5784e-2` p2 pos 179 (`7.5392e-1`) | `7.0759e-3` (`4.4920e-2`) |
| `gemma3-1b-gpu-ub32-decode-mixed-f32-i8-rdna2-win`     | 0, 1, 2 | decode `Int8/b32` | `2.4265e-1` p2 pos 179 (`7.5392e-1`) | `1.5993e-2` (`4.4920e-2`) |

`gemma3-1b-gpu-prefill-top1-rdna2-win` and its `gpu-ub32` twin excused a top-1
miss, not a KL figure: position 156 of prompt 2's prefill, 1.682 nats against
the 1.50-nat margin. In the earlier run and in the rerun, `gpu` agreed at 69 of
69 positions above the margin, widest miss 0.465 nats. `gpu-ub32` agreed at 68
of 69, widest 1.682, in the earlier run and at 69 of 69, widest 0.571, in the
rerun. The cause was not isolated.

The two `-tail-conflict-rdna2-win` entries excused a refusal, not a figure:
`gpu-ub32` prompt 1 was not emulated, with 1 conflicted op for ERNIE Q4 (36
tokens) and 56 for Qwen3-0.6B (34 tokens). Both cells are emulated now, with 109
and 253 prefill ops kept by forward: the emulation works per forward
(`1f858fd2`, "The precision report"), where kernels that differ between the
prompt's chunks used to refuse the run. The unmixed phases are inside their
limits. ERNIE Q4's first and prefill phases mix data types, so they are in the
next table.

| Model      | Phase   | kl_max (limit)                   | kl_mean (bound)           |
| ---------- | ------- | -------------------------------- | ------------------------- |
| ERNIE Q4   | decode  | `6.1300e-3` pos 41 (`1.9870e-2`) | `2.5315e-3` (`5.7041e-3`) |
| Qwen3-0.6B | first   | `4.4685e-3` pos 0 (`8.5781e-2`)  | `3.9448e-3` (`4.6066e-2`) |
| Qwen3-0.6B | prefill | `3.9574e-3` pos 23 (`2.3191e-2`) | `1.0290e-3` (`3.5363e-3`) |
| Qwen3-0.6B | decode  | `1.7116e-2` pos 39 (`3.4142e-2`) | `1.8858e-3` (`4.5286e-3`) |

The ERNIE Q4 cell still failed on its math then: its prefill mixes F32
`native_mrow_q6k` with Int8/b32 `native_gemm_mmq_*` and `native_mmv_mrow_*`, and
no entry covered that, so it was logged `UNEXPECTED`. The RX 9060 XT's ERNIE Q4
gate logged `UNEXPECTED` prefill mixes on `gpu` and `gpu-ub32` too.

Those runs held these mixed phases to the Int8 class. The gate now holds a mixed
phase to the strictest fixed limit among its types, or 2.5 times the run's own
emulated offset where that is larger ("The shadow whole-model gate", above).
`scripts/score-gate-log.py` computed those strict limits from the logs of the
runs:

| Card, ERNIE Q4 cell                 | Types                      | Phase   | kl_max (strict limit)     | kl_mean (strict limit)    |
| ----------------------------------- | -------------------------- | ------- | ------------------------- | ------------------------- |
| Raphael, `gpu-ub32` p1              | F32, Int8/b32              | first   | `8.0884e-3` (`5.7377e-3`) | `4.0909e-3` (`5.1530e-3`) |
| Raphael, `gpu-ub32` p1              | F32, Int8/b32              | prefill | `9.4985e-3` (`2.8467e-2`) | `2.6291e-3` (`5.8632e-3`) |
| RX 9060 XT, `gpu` and `gpu-ub32` p0 | F16-operand, Int8/b32      | first   | `1.2144e-3` (`5.1423e-3`) | `6.1443e-4` (`4.7098e-3`) |
| RX 9060 XT, `gpu` and `gpu-ub32` p0 | F16-operand, Int8/b32      | prefill | `3.2994e-3` (`5.6110e-3`) | `1.5067e-3` (`2.8608e-3`) |
| RX 9060 XT, `gpu-ub32` p1           | F32, F16-operand, Int8/b32 | first   | `5.2509e-6` (`5.0000e-5`) | `2.8050e-6` (`2.0726e-5`) |
| RX 9060 XT, `gpu-ub32` p1           | F32, F16-operand, Int8/b32 | prefill | `4.6835e-3` (`8.5662e-3`) | `1.7651e-4` (`3.3027e-4`) |

Every figure is inside its strict limit but one: the Raphael's first-position
kl_max is over it and under that row's order floor (`8.3526e-3`), which the
script calls undecided.

**Raphael iGPU: LFM3 Q4.** An earlier run of `gpu_seam_tolerance_lfm3_q4` there,
built as the earlier runs above, named five entries stale. Two of them are the
prefill entries for `gpu` and `gpu-ub32`, named only because prompts 1 and 2
were refused in that run, so they stay. The other three are removed. The rerun's
gate passed, with all three prompts judged.

| Entry                                            | Prompts | Runs as now       | Largest kl_max (limit)               | Largest kl_mean (bound)   |
| ------------------------------------------------ | ------- | ----------------- | ------------------------------------ | ------------------------- |
| `lfm3-q4-gpu-decode-mixed-f32-i8-rdna2-win`      | 0, 1, 2 | decode `Int8/b32` | `4.7582e-3` p1 pos 60 (`1.0000e-2`)  | `1.7505e-3` (`2.8280e-3`) |
| `lfm3-q4-gpu-ub32-decode-mixed-f32-i8-rdna2-win` | 0, 2    | decode `Int8/b32` | `5.3237e-3` p2 pos 181 (`1.5855e-2`) | `7.0136e-4` (`2.0000e-3`) |

The third, `lfm3-q4-gpu-ub32-tail-conflict-rdna2-win`, excused a refusal:
`gpu-ub32` prompt 1 (35 tokens) was not emulated, with 12 conflicted ops. It is
emulated now, with 130 prefill ops kept by forward.

`lfm3-q4-gpu-prefill-mixed-f32-i8-rdna2-win` and its `gpu-ub32` twin stayed
after that run: prompts 1 and 2 of both cells still ran
`Int8 MIXED; linear F32 Int8/b32` in prefill. They are gone with the other
mixed-phase entries.

**Raphael iGPU: Qwen3-1.7B and Qwen3.5 (2026-12-28).**
`gpu_seam_tolerance_qwen3_1_7b` and `gpu_seam_tolerance_qwen35` on `Vulkan1`, a
release build of the change that landed as `11c083cd8` (built before its rebase,
four `infr-vulkan` files apart), AMD Windows driver 26.12.1,
`INFR_TOL_REFCACHE=on`, `INFR_TEST_REQUIRE_MODELS=all`. Each run failed only
through `forced::settle` naming one stale entry, and both entries are removed.
The gates have not been rerun with the entries gone.

- `qwen3-1.7b-gpu-ub32-decode-kl-max-rdna2-win` excused `gpu-ub32` prompt 2
  decode kl_max `1.6712e-2` over its `1.6536e-2` bound. The prompt's shadow now
  passes: against the emulated reference, decode kl_max is `5.7583e-3` at
  pos 199. The commit that moved it was not isolated.
- `qwen35-0.8b-gpu-ub32-tail-conflict-rdna2-win` excused a refusal: `gpu-ub32`
  prompt 1 (34 tokens) was not emulated, with 12 conflicted ops. It is emulated
  and scored now, with 181 prefill ops kept by forward. At that run its shadow
  still failed, on the prefill's mixed data types alone (F32 and `Int8/b32`),
  which is no failure since. Its decode passes (kl_max `2.5124e-3` at pos 52,
  bound `1.2002e-2`).

#### Entries that did not fire on `dbc3dd9a1` (2026-12-27)

The gates on these cards named seven entries stale on `dbc3dd9a1`, and they are
removed. Gemma-3's cells scatter under one-ulp changes of the file
([how far one ulp moves the prompt](#how-far-one-ulp-moves-the-33-token-prompt)),
so this says only that they do not fire on this tree, not that anything was
fixed: the removed Gemma-3 cells may come back. The RDNA2 entry was named by the
Raphael iGPUs of both Linux machines; each other entry rests on the gate of one
card.

- RX 7900 XTX (RADV, Mesa 26.3.3): `qwen3-0.6b-kv-q8-float-decode-kl-rdna3`.
  Prompt 0 `KV8` decode kl_max is 2.6617e-3 against its 5.6855e-3 bound.
- The Ryzen 9950X3D's integrated GPU (RADV, Mesa 26.3.3):
  `gemma3-1b-gpu-ub32-int8-prefill-top1-rdna2`. The widest prefill top-1 miss on
  prompt 2 is 0.465 nats, under the 1.50-nat near tie. Its `gpu` twin still
  fires, at position 156, 1.682 nats.
- Intel Xe1 (ANV, Mesa 26.3.1): `gemma3-1b-gpu-int8-decode-kl-mean-xe1` and its
  `gpu-ub32` twin. Prompt 1 decode kl_mean is 2.4576e-3 and kl_max 1.1737e-2; 72
  of 72 phases pass.
- MX550 (NVIDIA 620.85.02): `gemma3-1b-gpu-int8-decode-kl-max-mx550` and its
  `gpu-ub32` twin (prompt 0 decode kl_max 4.8085e-3 in both), and
  `gemma3-1b-gpu-ub32-int8-prefill-top1-mx550` (the widest miss is 0.465 nats on
  prompt 2). Its `gpu` twin still fires.

### linux-xtx: RX 7900 XTX and Raphael iGPU, ERNIE, LFM3 and Qwen3.5 (2026-12-13)

Run, one test per device in turn:
`INFR_DEV=VulkanN INFR_TOL_REFCACHE=on cargo nextest run -p infr-llama --release --test gpu_tolerance --run-ignored all --test-threads 1 --no-capture --no-fail-fast -E 'test(=gpu_seam_tolerance_<model>)'`
on `main` at `8b9589ae`, Mesa RADV 26.3.1-arch1.3, `Vulkan0` = RX 7900 XTX
(RDNA3, float coopmat on by default), `Vulkan1` = Raphael iGPU. All six tests
passed, because the shadow is report-only. Nextest summary times:

| Test                        | `Vulkan0` (RX 7900 XTX) | `Vulkan1` (Raphael) |
| --------------------------- | ----------------------- | ------------------- |
| `gpu_seam_tolerance_ernie`  | 359.944s                | 383.316s            |
| `gpu_seam_tolerance_lfm3`   | 897.590s                | 995.935s            |
| `gpu_seam_tolerance_qwen35` | 43.540s                 | 135.217s            |

Every summary line reads `1 test run: 1 passed` (every run except the XTX's
Qwen3.5 also `(1 slow)`). Shadow verdicts per run, PASS / FAIL / NOT_EMULATED:
ERNIE 18 / 5 / 1 on both devices, LFM3 0 / 23 / 1 on `Vulkan0` and 18 / 5 / 1 on
`Vulkan1`, Qwen3.5 0 / 0 / 15 on both. No S8 entry covers the XTX or the iGPU
for these models, so the logs print every failure as `UNEXPECTED` (8, 41 and 15
lines on `Vulkan0`; 6, 11 and 15 on `Vulkan1`, in the order ERNIE, LFM3,
Qwen3.5). Nothing was widened or added to `KNOWN_DEFECTS`.

New on these devices, ranked (accuracy first):

- **Diagnosed (2026-12-13): ERNIE-Q4 decode `Int8` `kl_max` over its limit
  (`Vulkan0` only), since cleared.** `ernie-0.3b-q4` `gpu` and `gpu-ub32`,
  prompt 0 (12 tokens), decode `[Int8]`: kl_max 2.6301e-2 at pos 36 over its row
  limit 1.6860e-2 (emulated offset 6.7440e-3), identical on both configs. GPU
  against f32 is 1.0125e-2 and emulated against f32 6.7440e-3, so the emulation
  sits farther from the GPU than f32 does. The top-1 check passes (20/20, widest
  miss 0.662 nats against a near-tie margin of 1.50). Cause: int8 decode is
  chaotic under summation order. The emulated reference's spread across the six
  `SumOrder`s reaches 4.8e-2 (Blocked32 against Forward), against at most 6.6e-6
  for Float. No kernel bug: the `int8_mmv` case passes at 0.0892 of its bound.
  The phase is also mixed (F32 `native_q4k_rm2_reg`, `native_q6k`; Int8/b32
  `native_mmv_mrow_q4k_m4_res`, `native_mmv_mrow_q4k_o4_m4_packed_meta`,
  `native_mmv_mrow_q6k_m4_res`, `native_mmv_mrow_q6k_o4_m4`). The Raphael iGPU
  passes (prompt 0 decode kl_max 1.0047e-2 against a bound of 1.1888e-2); the
  AMD Windows 3.15e-2 was the same effect: the Int8 floor clears it
  ([`kv8-order-floor`](../backlog/kv8-order-floor.md)). `ernie-0.3b-f16` is
  clean on both devices (all 9 cells PASS).
  - Entries: none remain. The two `kl_max` entries
    (`ernie-0.3b-q4-gpu-decode-kl-max-rdna3` and its `gpu-ub32` twin) went stale
    once the Int8 order floor
    ([`kv8-order-floor`](../backlog/kv8-order-floor.md);
    `ShadowClass::takes_order_floor` gains Int8) cleared position 36. The two
    mixed-decode entries (`gpu`, `gpu-ub32`) and the `gpu-ub32` tail-conflict
    entry (prompt 1, 109 conflicted ops) were reported stale by the XTX gate run
    of 2026-12-19, and were pruned with the
    `the_ernie_q4_rdna3_entries_stay_scoped_to_rdna3_radv` test and the
    `RDNA3_RADV` scope they used.
- **Mixed phases, the RX 9060 XT's families, plus one on the iGPU.**
  `ernie-0.3b-q4` `Int8` decode (`gpu`, `gpu-ub32`) and `lfm3-q4` `Int8` decode
  mix F32 and Int8/b32 on both devices, as on the RX 9060 XT (above). `lfm3-q4`
  prefill mixes F32 `native_q4k` with F16-operand coopmat GEMMs on the XTX, as
  there; on the Raphael iGPU, which has no coopmat, it mixes F32 `native_q4k`
  with Int8/b32 `native_gemm_mmq_*_streamed` (and `native_gemm_dp4a_*` once),
  and on prompt 0 also with Int8/b32 `native_mmv_mrow_q4k_m16` and
  `native_mmv_mrow_q6k_m16`. `lfm3-f16` prefill mixes F32 `native_gemv_f16_anyk`
  with F16-operand `native_gemm_f16` and `native_gemm_warp_f16_sk` on the XTX
  only, as on the RX 9060 XT.
- **`NotEmulated`, same as the RX 9060 XT's.** `qwen35-0.8b` is refused on every
  config on both devices (the graph-shape gap, above). `gpu-ub32` prompt 1 hits
  conflicted ops from the short tail chunk: `ernie-0.3b-q4` 109 ops and
  `lfm3-q4` 119 ops on both devices, `qwen35-0.8b` 127 ops on the XTX (also
  `gpu-float-ub32`) and 12 ops on the iGPU (`gpu-ub32` only).
- **`lfm3-f16` first-position KL on the XTX
  ([`kernel-tuning.md`](../kernel-tuning.md), `gemm.float_coopmat`).** The
  excess found on the RX 9060 XT appears on RDNA3 too, so the symptom is not
  RDNA4-only; the cause inside the coopmat GEMMs is unexplained on both when
  this ran (resolved 2026-12-25: intrinsic to `Act::F16` activation narrowing).
  The `lfm3-q4` first-position miss does not reproduce on the XTX. The Raphael
  iGPU has none.

  Prompt 0 first kl_max is 1.7203e-4 at pos 0 over the 1.0000e-4 limit (about
  10.2x the emulated offset, against about 11x on the RX 9060 XT), and first
  kl_mean is 9.1058e-5 over 2.3032e-5; prompt 2 first kl_mean is 4.3115e-5 over
  3.1631e-5 (`gpu`, `gpu-float-static`) and 3.3222e-5 over 3.1757e-5
  (`gpu-ub32`). The prefill excess on prompt 0 is smaller (kl_max 2.3303e-5
  against an offset of 6.7531e-6, inside its bound). Prompt 1 decode is also
  over its limit: kl_max 2.5843e-4 at pos 43 over 2.0920e-4, where the GPU sits
  closer to f32 (5.1191e-5) than to the emulation (2.5843e-4; offset 8.3681e-5).
  The Raphael iGPU (`Vulkan1`, no coopmat) has no overrun: every `lfm3-f16` cell
  is inside its bounds, with GPU-vs-emulated kl_max at most 2.4585e-6
  (`gpu-ub32` prompt 2 decode). `gpu`, `lfm3-f16`, KL max, in order first,
  prefill, decode:

  | Prompt | Phase   | GPU vs f32 | Emulated offset | GPU vs emulated | GPU vs f32 / offset | GPU vs emulated / offset |
  | ------ | ------- | ---------- | --------------- | --------------- | ------------------- | ------------------------ |
  | p0     | first   | 1.2284e-4  | 1.6801e-5       | 1.7203e-4       | 7.3x                | 10.2x                    |
  | p0     | prefill | 1.1512e-5  | 6.7531e-6       | 2.3303e-5       | 1.7x                | 3.5x                     |
  | p0     | decode  | 2.9418e-6  | 1.2037e-6       | 5.6330e-6       | 2.4x                | 4.7x                     |
  | p1     | first   | 1.4898e-4  | 1.8629e-4       | 2.4267e-5       | 0.8x                | 0.1x                     |
  | p1     | prefill | 2.9820e-5  | 9.7053e-6       | 2.1849e-5       | 3.1x                | 2.3x                     |
  | p1     | decode  | 5.1191e-5  | 8.3681e-5       | 2.5843e-4       | 0.6x                | 3.1x                     |
  | p2     | first   | 2.1848e-5  | 2.3180e-5       | 7.9801e-5       | 0.9x                | 3.4x                     |
  | p2     | prefill | 1.5441e-5  | 5.9164e-6       | 2.0092e-5       | 2.6x                | 3.4x                     |
  | p2     | decode  | 1.3679e-5  | 8.7485e-6       | 1.2520e-5       | 1.6x                | 1.4x                     |

  On `lfm3-q4`, the RX 9060 XT's first-position miss does not reproduce on the
  XTX: `gpu-float`, `gpu-float-ub32` and `gpu-float-static` prompt 0 first
  kl_mean is 3.9621e-6 (offset 4.5143e-6, bound 2.0000e-5) and kl_max 6.1438e-6,
  both inside their bounds. Those runs fail only on the mixed prefill.

### windows-9060xt-infr: RX 9060 XT and Ryzen 5 7600 iGPU, AMD Windows (2026-12-12)

Run:
`INFR_DEV=VulkanN INFR_TOL_REFCACHE=on cargo nextest run -p infr-llama --release --test gpu_tolerance --run-ignored only --test-threads 1 --no-capture --no-fail-fast -E 'test(gpu_seam_tolerance)'`,
release at `c3367895`, AMD Windows driver `26.11.2`. The counts are the runs'
per-prompt `shadow:` lines, counted with `grep`. RX 9060 XT (`Vulkan0`, RDNA4,
driverVersion `2.0.416`): 26/26 tests passed, **80 PASS / 54 FAIL / 22
NOT_EMULATED**, 2227.013 s. Ryzen 5 7600 iGPU (`Vulkan1`, Raphael, RDNA2,
driverVersion `2.0.353`): 26/26 passed, **112 PASS / 26 FAIL / 18
NOT_EMULATED**, 3570.422 s. Both logged 0 `STALE:` lines; `Vulkan0` logged 79
`UNEXPECTED:` lines and `Vulkan1` 51, before the entries below. The entries
scoped to `MESA_RADV` and to the office devices did not apply here. The 12
`known,` lines on `Vulkan0` came from older entries scoped to coopmat devices:
`bonsai-1.7b-q1_0-gpu-prefill-mixed`, `bonsai-1.7b-q1_0-gpu-ub32-prefill-mixed`
and `bonsai-1.7b-q1_0-gpu-float-static-prefill-mixed` (3 prompts each), and
`qwen3-0.6b-gpu-float-ub32-tail-conflict`,
`qwen3-1.7b-gpu-float-ub32-tail-conflict` and
`synthetic-f16-gpu-ub32-tail-conflict` (prompt 1 each); `Vulkan1` logged none.

The `RunEnv` strings these devices report, read from the code (the runs do not
print them): `arch` is `AmdRdna4` on the 9060 XT (`device_architecture` in
`crates/infr-vulkan/src/caps/arch.rs` checks `VK_EXT_shader_float8` first) and
`AmdRdna2` on Raphael (no float8, no mixed-signedness dot), `driver` is
`AMD_PROPRIETARY` (`tuning::driver_name`, the `DriverId` enumerant). Live f16
coopmat: yes on `Vulkan0` (`coopmat_trust` believes the proprietary driver on
RDNA3 and newer, and the `F16-operand` prefill kernels run in its sweep); no on
`Vulkan1` (the same function refuses coopmat on RDNA2 under this driver, and its
sweep holds no `F16-operand` kernel). The float configs turn `i8_dot` off, and
the `nocoopmat` ones the coopmat tier, so the entries' scopes follow the
configuration.

New on these devices, ranked:

1. **`gemma3-1b` clean F32 prefill, prompt 2, over its bound on `Vulkan0`
   (P5-shaped: the former Xe1 ub32 float-prefill miss, fixed on the Xe1 by the
   S9 order floor, `66199bc8`, which landed after this sweep).** Only the three
   `nocoopmat` configs miss (`7.3260e-5` on `gpu-float-nocoopmat` and `-static`,
   1.15x; `1.3496e-4` at pos 115 on `gpu-float-nocoopmat-ub32`, 2.11x), while
   the coopmat float configs pass prefill. After the S9 floor only the `ub32`
   one still fails there. The coopmat/`nocoopmat` split points at the F32 GEMM
   path under this driver as what under-emulates. Position 115 is the Xe1's too.
2. Closed; the number stays because other entries cite this list's items by
   number.
3. **`lfm3` first-token kl_mean on `Vulkan0`'s coopmat float runs.** `lfm3-q4`
   `gpu-float`, `gpu-float-ub32`, `gpu-float-static` prompt 0: `3.3415e-5` over
   `2.0000e-5` (1.67x); `lfm3-f16` `gpu`, `gpu-ub32`, `gpu-float-static`:
   `2.6760e-5` over `2.3032e-5` (1.16x). Every one of those runs also mixes F32
   and `F16-operand` in prefill (item 5). The `lfm3-f16` cells ran the float
   coopmat GEMMs (`native_gemm_f16`, `native_gemm_warp_f16_sk`), the path
   `gemm.float_coopmat` ([`kernel-tuning.md`](../kernel-tuning.md)) and
   [`rdna4-coopmat-accumulate`](../backlog/rdna4-coopmat-accumulate.md) trace to
   RDNA4's one-signed WMMA accumulate under RADV; the Windows driver's RDNA4
   shows the same bias (2026-12-13 A/B, `docs/perf/devices/rx9060xt-amdwin.md`).
   Those six entries (`lfm3-f16-*-rdna4-win`, the first-token `kl_mean` and the
   prefill mixing) are scoped `float_coopmat = Some(true)`; the row
   `amd-proprietary-rdna4-float-coopmat-off` now turns the setting off by
   default there, so they apply only to a run with `gemm.float_coopmat=true`
   forced and are not reported stale otherwise. The `lfm3-q4` cells ran K-quant
   coopmat GEMMs, which the setting does not touch, so their entries do not
   carry it.
4. **`gemma3-1b` `Int8` on `Vulkan1`:** prompt 2 prefill top-1 miss at pos 156,
   widest `1.682` nats over the 1.50-nat margin, `gpu` and `gpu-ub32` (the cell
   `gemma3-1b-gpu-int8-prefill-top1-rdna2` records under RADV on the same
   silicon, with the same position and figure); prompt 0 first-token kl_max
   `1.2392e-2` at pos 1 over `1.2146e-2` (1.02x), both configs. Two smaller
   misses: `gemma3-1b` `gpu-float-ub32` prompt 2 decode kl_max `2.4197e-4` at
   pos 179 over `2.1558e-4` (1.12x, `F16-operand`, `Vulkan0`), and `qwen3-1.7b`
   `gpu-ub32` prompt 2 decode kl_max `1.6712e-2` at pos 203 over `1.6536e-2`
   (1.01x, `Vulkan1`).
5. **Mixing, new signatures.** `ernie-0.3b-q4`, `lfm3-q4` and `qwen3-0.6b`
   `Int8` decode mix F32 `native_q4k_rm2_reg`/`native_q6k` with Int8/b32
   `native_mmv_mrow_*` on both devices, as `gemma3-1b` does (`gemma3-1b`'s also
   takes `native_q5_0`/`native_q8_0`); `lfm3` prefill mixes F32 `native_q4k`
   with `F16-operand` `native_gemm_warp_*` on `Vulkan0` (plus Int8/b32
   `native_mmv_mrow_*_m16` on prompt 0 of the quantized configs; `lfm3-f16`
   mixes `native_gemv_f16_anyk` with `native_gemm_f16`), and with Int8/b32
   `native_gemm_mmq_*` and `native_gemm_dp4a_*` on `Vulkan1` (`gpu` prompts 1
   and 2, `gpu-ub32` prompt 2). `gemma3-1b` and `qwen3-1.7b` prefill prompt 0
   mix `F16-operand` with Int8/b32 on `Vulkan0`, as under RADV coopmat.
6. **`ub32` tail-chunk conflicts**
   ([`emulation-attention-gaps`](../backlog/emulation-attention-gaps.md)):
   `Vulkan0` prompt 1, `ernie-0.3b-q4` 109 ops, `lfm3-q4` 119, `qwen3-0.6b` 169,
   `qwen3-1.7b` 169; `Vulkan1`, `ernie-0.3b-q4` 1, `lfm3-q4` 12,
   `qwen3-0.6b` 56.

Entries landed: 67 `known_defects` entries scoped `Targeted` to
`AMD_PROPRIETARY` and the arch, `AmdRdna4` (43) and `AmdRdna2` (24, after the
four `Vulkan1` float prefill entries were removed), each with `coopmat`,
`i8_dot` and `float_coopmat` as the configuration ran: mixing (22 and 10),
numeric under [`shadow-gate-findings`](../backlog/shadow-gate-findings.md) (10
and 5; the two `Vulkan0` `gemma3-1b` `gpu-float-nocoopmat` and `-static` prefill
ones were removed after the live re-run, the S9 floor (`66199bc8`) clearing
those cells), conflicts under
[`emulation-attention-gaps`](../backlog/emulation-attention-gaps.md) (6 and 4)
and the `qwen35-0.8b` graph mismatches (5 and 5). Mixed entries match the exact
math signature the run shows; `kl` ceilings sit 6.2% to 6.7% over the measured
figure (three significant digits), which each note records; the two top-1
entries (`gemma3-1b-gpu-prefill-top1-rdna2-win` and its `gpu-ub32` twin, both
since removed as stale) followed the existing 1.8 ceiling (+7.0% over the
1.682-nat widest miss). `the_amd_windows_cells_are_all_accounted_for` replays
the cells of the two runs (without those that only mixed data types, which are
no failures now) that the older entries did not cover (the 77 and 47
`UNEXPECTED:` cells that remain after the two floor-cleared `Vulkan0` cells and
the four `Vulkan1` `gemma3-1b` `gpu-float*` prompt 2 prefill cells were dropped;
not the 12 `known,` cells above, which the coopmat-scoped entries already
matched) through the table, with each run's environment derived from its
configuration by the shared `run_env_for`: no unexpected cell, no stale entry,
every AMD Windows entry exercised.
`the_amd_windows_entries_stay_scoped_to_their_devices` holds each entry off the
other AMD Windows device, the other `i8_dot` class, a run with
`gemm.float_coopmat` off, RADV (RDNA2, 3, 4), AMDVLK, RDNA3 under Windows, Xe1,
the MX550 and a generic env. The scopes are the `AmdRdna4` and `AmdRdna2`
buckets under this driver, so they hold every RDNA4 and RDNA2 part under it
(other RDNA4 cards, discrete RX 6000, other Raphael iGPUs), not only these two.
Some entries of both buckets have since been removed as stale, with their
replayed cells ([above](#the-stale-amd-windows-entries)).

**Live re-run:** the AMD Windows entries ran live on a tree carrying the port's
entries, including the two since-removed STALE ones, on top of the S9 order
floor (`66199bc8`): `Vulkan0` (RX 9060 XT)
`Summary [8133.857s] 26 tests run: 25 passed (6 slow), 1 failed, 34 skipped`, 89
`shadow: known`, 0 `UNEXPECTED:`, 2 `STALE:`
(`gemma3-1b-gpu-float-nocoopmat-prefill-kl-max-rdna4-win` and
`gemma3-1b-gpu-float-nocoopmat-static-prefill-kl-max-rdna4-win`, cleared by the
S9 floor and removed; the one failure was `gpu_seam_tolerance_gemma3` panicking
on them); `Vulkan1` (Ryzen 5 7600 iGPU)
`Summary [8226.111s] 26 tests run: 26 passed (7 slow), 34 skipped`, 51 `known`,
0 `UNEXPECTED:`, 0 `STALE:`. `Vulkan0`'s `gemma3` confirmation on the tree with
the two entries removed
(`cargo nextest run -p infr-llama --release --test gpu_tolerance --run-ignored only -E 'test(=gpu_seam_tolerance_gemma3)'`,
`INFR_TOL_REFCACHE=on`):
`Summary [1805.586s] 1 test run: 1 passed (1 slow), 59 skipped`, 10
`shadow: known`, 0 `UNEXPECTED:`, 0 `STALE:`.

**`qwen35-0.8b` is matched too**, with 13 more entries: per configuration the
"the CPU built another graph than the GPU ran" refusal (5 per device), plus the
`ub32` prompt 1 conflicts (127 ops on `Vulkan0` `gpu-ub32` and `gpu-float-ub32`,
12 on `Vulkan1` `gpu-ub32`). The office machine left its qwen35 cells unmatched,
but the RX 9060 XT RADV entries (`qwen35-0.8b-*-graph-mismatch-rdna4`) set the
precedent that the table takes them, one per configuration and device. Each
still describes a graph-shape parity gap no device causes. **Fixed
(2026-12-19):** `GraphShape::gated_rmsnorm` now makes the emulated reference
build the GPU's fused `Op::GatedRmsNorm` graph, and the qwen35 and Bonsai-2
`-graph-mismatch-` entries were removed (confirmation on a GPU pending).

**EXL3 (`exl3-qwen3-0.6b-3.0bpw`) was skipped by the sweep**
(`gpu_seam_tolerance_exl3_qwen3` ran 0.011 s there on `Vulkan0`, 0.019 s on
`Vulkan1`) and run alone at `0b914563` on both devices: 1/1 passed (`Vulkan0`
200.054 s, `Vulkan1` 229.661 s), 9 NOT_EMULATED cells each, all 9 logged
`known,` on both devices against the existing `exl3-qwen3-*` entries (graph
mismatch on `gpu`, `gpu-ub32` and `gpu-float-static`; on `Vulkan0` `gpu-ub32`
prompt 1 is the `tail-conflict` entry), 0 `UNEXPECTED:` and 0 `STALE:`. EXL3
needs no new entry.

**Cold-cache runs at `f71a9130` (2026-12-13).** The same command on `main` at
`f71a9130`, with an empty reference-cache generation, on drivers reported by
Windows as `32.0.32029.2010` (RX 9060 XT) and `32.0.21045.29003` (Ryzen 5 7600
iGPU). `Vulkan0`:
`Summary [8255.553s] 26 tests run: 26 passed (7 slow), 34 skipped`, **82 PASS /
52 FAIL / 22 NOT_EMULATED**, 89 `known,` (48 mixed-phase, 32
[`shadow-gate-findings`](../backlog/shadow-gate-findings.md), 9
[`emulation-attention-gaps`](../backlog/emulation-attention-gaps.md)), 0
`UNEXPECTED:`, 0 `STALE:`. `Vulkan1`:
`Summary [8050.843s] 26 tests run: 26 passed (7 slow), 34 skipped`, **112 PASS /
26 FAIL / 18 NOT_EMULATED**, 51 `known,` (24, 23 and 4 in the same order), 0
`UNEXPECTED:`, 0 `STALE:`. Every non-PASS cell on both devices is matched by an
entry, with none left unused. A warm `Vulkan0` rerun at the same tree with a
temporary comment in `known_defects/defects.rs` gave the same verdicts (82 / 52
/ 22, 89 `known,`, 0 `UNEXPECTED:`, 0 `STALE:`,
`Summary [8135.267s] … 26 passed`).

### windows-9060xt-infr: the 2026-11-28/29 bring-up gate runs

Moved here on 2026-12-15 from `perf/devices/rx9060xt-amdwin.md` and
`perf/devices/raphael-amdwin-ddr5-5600-32gb.md` ("2026-11-28/29 — bring-up and
ubench at `d82a7611`"): every run at `main` `d82a7611`, release build, AMD
proprietary 26.11.2.

**RX 9060 XT (`Vulkan0`).**

`INFR_DEV=Vulkan0 cargo nextest run -p infr-llama --release --locked --test gpu_tolerance --run-ignored all --test-threads 1 --no-capture --no-fail-fast -E 'test(gpu_seam_tolerance)'`,
reference cache `on`, every small model in `MODELS` on disk (not `ernie-21b-moe`
or `qwen3-30b-moe`).

- `Summary [ 776.251s] 14 tests run: 14 passed (5 slow), 13 skipped`.
- `gpu_seam_tolerance_moe` skips the whole test without `ernie-21b-moe`.

**Ryzen 5 7600 iGPU (`Vulkan1`).**

`INFR_DEV=Vulkan1 cargo nextest run -p infr-llama --release --locked --test gpu_tolerance --run-ignored all --test-threads 1 --no-capture --no-fail-fast -E 'test(gpu_seam_tolerance)'`,
reference cache `on`, every small model in `MODELS` on disk (not `ernie-21b-moe`
or `qwen3-30b-moe`).

- `Summary [1439.121s] 14 tests run: 13 passed (4 slow), 1 failed, 13 skipped`.
- The failure is `gpu_seam_tolerance_gemma3` (since fixed: on 2026-12-08 the
  test passes on this iGPU on 5d61ac4a and on f9e1a0d3, float greedy 105 of 105
  on both; the commit that fixed it was not identified):
  `95 of 126 are the reference's above a 0.250-nat margin (6 near ties left out; widest miss at a 8.311-nat margin)`.
  It fails identically under `INFR_TOL_REFCACHE=verify`
  (`Summary [ 431.295s] 1 test run: 0 passed, 1 failed`).
- `gpu_seam_tolerance_moe` skips the whole test without `ernie-21b-moe`.

### The Intel Xe1 bring-up gate runs and the RoPE fix on the AMD GPUs (2026-11-27 to 2026-12-17)

**The device.** A laptop's Intel Raptor Lake-P UHD Graphics (`RPL-U`, PCI id
`0xa721`, Xe-LP), Mesa 26.3.1 ANV, Linux 7.2.14. `infr devices` lists it as
`Vulkan0` (integrated, 11.5 GiB device-local), with llvmpipe as `Vulkan1`.
Properties that differ from the AMD parts everything was tuned on: subgroup
range 8 to 32 (no 64), `maxComputeSharedMemorySize` 48 KiB, no cooperative
matrix, 4x8-bit packed integer dot products accelerated, 15 GiB of host memory
in all.

**The model-free GPU gate on `INFR_DEV=Vulkan0`.** This was the gate filter in
"Running it" (below), restricted to the kernel parity binaries, `seam_op_parity`
and `test(gpu_synthetic)`, release build at `2813f6e4`, run serially: 484 run,
475 passed, 9 failed. The failures fall into four groups.

1. **RoPE missed the reference on Intel:** fixed in `8e0a650a` (every rotary
   shader takes its angle from `rope_angle.glsl`; `rope_angle_matches_f64`,
   `rope_matches_host` and `rope_freq_factors_match_ggml_at_long_positions` hold
   it).
2. **Three multi-device tests failed on llvmpipe instead of skipping:** fixed,
   since CPU devices take no `VulkanN` index (`listed_devices`).
3. **Two slow-device tests forced wave64, which Intel cannot pin:** fixed
   (`gpu_seam_first_forward_split_on_a_slow_device` and
   `gpu_seam_work_split_slow_class_forward_under_the_default_budget` now use
   `slow_class_support::slow_by` instead of `INFR_FORCE_WAVE64=1`; verified
   passing on Xe1 `Vulkan0`, 2026-12-17).
4. **The two pool-guard tests see room the filler should have taken.**
   `pool::gpu_tests::a_pooled_buffer_in_an_open_block_is_admitted_below_its_size`
   reports 1160773632 B of room after `fill_to` left half a request, and
   `a_pooled_buffer_that_opens_a_block_is_refused_by_the_guard` reports
   989855744 B. `limited` sets the limit from the live `VK_EXT_memory_budget`
   reading, and after a large allocation `alloc_room` is still about a gigabyte
   above what the test expects. Suspected, not shown: ANV's budget on a
   unified-memory device follows host memory (which other processes and swap
   move) or does not count a buffer before its pages are touched. Not
   investigated further.

**The RoPE fix on the two AMD GPUs (2026-11-27).** `3def4aec` (all four rotary
shaders take their angle from `rope_angle.glsl`), on the Windows box: RX 7900
XTX (`Vulkan0`) and Ryzen integrated GPU (`Vulkan1`), AMD Windows driver
2.0.353, release, serially, reference cache `on`.

- `infr-vulkan` lib ignored tests matching `rope`, `qk_norm`, `mla_`: 12 of 12
  on each GPU. `rope_angle_matches_f64` printed
  `rope_sincos over 3668172 angles: worst 1.079e-7 absolute (|x| >= pi/4), 1.19 ulp (|x| < pi/4)`
  on both. `seam_op_parity` matching `rope`: 2 of 2 on each (the
  `Rope+ff vulkan pos 131070` err/tol line was not captured).
- `gpu_seam_tolerance` gate: 13 of 14 on each GPU. Each failure is one that
  fails identically on `main` before the change: `Vulkan0`
  `gpu_seam_tolerance_moe_decode_float_reaches_moe_models_only`
  ([`ernie-moe-float-bits`](../backlog/ernie-moe-float-bits.md)), `Vulkan1`
  gemma-3's float greedy check, 95 of 126 tokens (since fixed).
- Speed, Qwen3-1.7B Q4_K_M, `3def4aec` against `72e8d84f`, 6 rounds alternating
  the two builds, two copies of each binary rotated, `infr bench -r 3`, total
  CPU load under 15%:

  | Device               | pp512, t/s           | tg128, t/s               |
  | -------------------- | -------------------- | ------------------------ |
  | RX 7900 XTX          | 11545.13 to 11334.35 | 453.43 to 440.48 (-2.9%) |
  | Ryzen integrated GPU | 230.51 to 225.49     | 27.15 to 27.11           |

  pp512 is 1.8% slower on the RX 7900 XTX (copies of one build 0.5% apart) and
  2.2% on the integrated GPU (copies 0.08% apart). tg128 on the integrated GPU
  moved less than its copies differ (0.6%). The RX 7900 XTX decode cost is owned
  by the Intel session's follow-up (the frequency table computed once on the
  host).

Everything else in that filter passed on the iGPU, including every float and
K-quant GEMV/GEMM parity binary, decode split-K attention, the logits tail,
`seam_op_parity` apart from the RoPE test, and the Intel `caps` unit tests.

**The model gate on the iGPU (2026-11-27).** This was the gate filter's model
half,
`test(gpu_seam) | test(gpu_prefill) | test(lfm3) | test(qwen35) | test(gemma) | test(paged) | test(deepseek) | test(dsv4) | test(mtp_head_cpu_vulkan_parity) | test(vram_limit_tests)`
without the `infr-vulkan` binaries and `seam_op_parity` already run above, on
`INFR_DEV=Vulkan0`, release, serially, reference cache `on`: 277 run, 273
passed, 4 failed. The tolerance cases for Qwen3, Qwen3.5, LFM3, ERNIE 0.3B and
the synthetic f16 model passed in every run.

- **The int8 runs miss on two models; the float runs pass.**
  `gpu_seam_tolerance_gemma3` fails `gpu` and `gpu-ub32` only: mean KL 0.062
  over 0.027 on the 33-token prompt; on the 180-token prompt, top-k cosine 0.60
  at position 114 under 0.71 and KL 0.65 at position 155 over 0.52. The greedy
  check passes. `gpu_seam_tolerance_synthetic_f32` fails the same two runs:
  prefill logit deviation 3.96e-3 at position 115 over 3.9e-3. Plan 19 S2b. The
  same symptom on the AMD iGPU is
  [`gemma3-dp4a-int8-left`](../backlog/gemma3-dp4a-int8-left.md).
- **Narrowed down (2026-11-27): the dp4a kernels behind `i8_dot`, not an
  Intel-only cause.** Each probe was `infr tune check --dev Vulkan0` on
  gemma3-1b with `kernels.vulkan.dp4a_kq=false` (now `gemm.dp4a_kq=false`)
  added. Turning off `tune.gemv.kq_fma`, `tune.device.sg_pref=32` (the subgroup
  width), `mmq`, or `mmv_mw` with `mrow` left the 33-token prompt's prefill mean
  KL at 6.1968e-2 each time; decode moved at most from 5.94e-2 to 5.59e-2. With
  `kernels.vulkan.i8_dot=false` every configuration passes (prefill mean KL
  3.27e-5, decode 2.31e-5). `dp4a_kq=false` alone clears most of the long
  prompt's prefill miss. In the non-coopmat tier `i8_dot` alone gates
  `NcGemm::Mmq`, the dense dp4a mmq GEMM fed by the `quant_q8` prepass, plus the
  dp4a decode GEMV (`kernels.vulkan.mmv`) and `mrow`. So the defect is the dp4a
  tier's, shared with the AMD iGPU
  ([`gemma3-dp4a-int8-left`](../backlog/gemma3-dp4a-int8-left.md)), and the
  Windows session owns the fix (plan 19 S2b). Not yet split: the decode GEMV
  from the dense GEMM (`dp4a_kq=false` with `mmv=false`). On this class
  (integrated Xe1 under ANV: Xe-LP and Xe-LPG, measured on Xe-LP only) they
  defaulted off by the table row `intel-xe-lp-anv-integrated-i8-dot`
  (`device.i8_dot` false, by
  [`default-kernel-accuracy-audit`](../backlog/default-kernel-accuracy-audit.md)'s
  rule). That row is now `intel-xe-lp-anv-integrated-mmq-lo`: the dot is back on
  and the prefill GEMMs run two int8 codes per activation (`gemm.mmq_lo`), gated
  here on 2026-11-28
  ([`gemma3-dp4a-int8-left`](../backlog/gemma3-dp4a-int8-left.md)).

### windows-9060xt-infr: the flash prefill score-scale input, accuracy (2026-12-07)

Moved here on 2026-12-15 from `perf/devices/rx9060xt-amdwin.md` ("2026-12-07 —
flash prefill score-scale input"), which keeps the speed A/B of `8915c110`
against `47a42c3b`. Accuracy, on `Vulkan0`, both run on Windows 11 Home
10.0.26200 before the restart, while the 26H2 install was in progress:

- Flash op tests, at `main` `fbbf2f56` (which includes `7fca4085`, the
  `gqa_fold` test fix), under `agent-lock job`, about 10:18:16 to 10:20:21
  +08:00:
  `INFR_DEV=Vulkan0 cargo test -p infr-vulkan --release --locked --lib flash -- --ignored --test-threads=1`
  gave
  `test result: ok. 12 passed; 0 failed; 0 ignored; 0 measured; 535 filtered out; finished in 99.46s`.
  `attention_prefill_flash_takes_any_score_scale` is among the 12.
- `gpu_seam_tolerance_bonsai_q1_0`, at `main` `631b91d3`, reference cache mode
  `on`, about 10:07:45 to 10:17:12 +08:00:
  `Summary [ 264.407s] 1 test run: 1 passed (1 slow), 47 skipped`. The worst KL
  across all prompts and configurations is 3.023139e-6, on prompt 2 (180 tokens)
  prefill, in both `gpu` and `gpu-float-static` (Float). Greedy:
  `116 of 116 are the reference's above a 0.250-nat margin (13 near ties left out; widest miss at a 0.000-nat margin)`.

### windows-9060xt-infr: `gemm.float_coopmat`, accuracy (2026-12-13)

Moved here on 2026-12-15 from `perf/devices/rx9060xt-amdwin.md` ("2026-12-13:
`gemm.float_coopmat`, `true` against `false`"), which keeps that A/B's speed
table and its max-KL table. Accuracy command: `gpu_seam_tolerance_lfm3` and
`gpu_seam_tolerance_ernie` on `Vulkan0` with `INFR_TOL_REFCACHE=on`,
`INFR_TUNE=gemm.float_coopmat=true` then `false`.

Both arms: `2 tests run: 2 passed`, 0 UNEXPECTED, 0 STALE. `gpu-float-static`
was identical to `gpu` in every cell; `gpu-ub32` differed only on prompt 2 (LFM3
first 7.2762e-5 to 1.1104e-7, prefill 1.0417e-5 to 1.6993e-6, decode 4.3096e-6
to 3.1471e-6; ERNIE first 9.2089e-5 to 4.4615e-7, prefill 1.7634e-5 to
1.6154e-5, decode 7.1193e-6 to 8.4694e-6, another cell where OFF is worse). On
`gpu`, OFF is worse only in ERNIE decode prompts 0 to 2 and ERNIE prompt 2
prefill, all at the 1e-6 to 1e-5 level; decode is a one-row GEMV this setting
does not route, so those come from the different prefill KV history. ON's
first-token KL on LFM3 is 56x to 431x OFF's on `gpu` (655x on `gpu-ub32` prompt
2); that excess is the one-signed RDNA4 WMMA accumulate bias of "The RDNA4
cooperative-matrix accumulate" (below), here seen under the AMD Windows driver
too. The Q4_K_M models are unaffected: K-quant dtypes do not take this setting.

## The RDNA3 cooperative-matrix accumulate

Recorded 2026-12-09, when plan 23 S5d measured the RX 7900 XTX's
cooperative-matrix GEMMs and S5d2 fitted their accumulate bit for bit and
modelled it in the per-kernel harness.

Plan 23 S5d's per-kernel harness (`kernel_precision.rs`, `float_gemm_coopmat`),
on `Vulkan0` (RX 7900 XTX, RADV, Mesa 26.3.1), measured the f16-operand
cooperative-matrix GEMMs against a host f32 sum of the same rounded products.
The RMS error, in units of `u·Σ|t|`, over that floor:

| Case                                      | Floor  | RMS     | RMS/floor | Signed mean |
| ----------------------------------------- | ------ | ------- | --------- | ----------- |
| `native_gemm_f16` F16 m=4 k=512           | 2.6812 | 10.8188 | 4.04      | +0.210      |
| `native_gemm_f16` F16 m=64 k=512          | 1.4184 | 5.7315  | 4.04      | −0.022      |
| `native_gemm_f16` F16 m=130 k=512         | 1.4259 | 5.7151  | 4.01      | −0.039      |
| `native_gemm_warp_f16_sk` F16 m=64 k=4096 | 1.4351 | 2.1415  | 1.49      | −0.010      |
| `native_gemm_warp_bf16_n128` m=64 k=512   | 1.3857 | 5.9143  | 4.27      | −0.026      |
| `native_gemm_warp_bf16_n128` m=130 k=512  | 1.3726 | 5.6773  | 4.14      | +0.003      |
| `native_gemm_warp_bf16_n128` m=64 k=4096  | 1.4116 | 16.3961 | 11.61     | −0.186      |

This is the unit behind the XTX's other tolerance misses then: native EXL3's
prefill (fixed by routing it to the fma GEMM, `18d0cdb9`) and the Qwen3 ub32
prefill miss
([`qwen3-ub32-prefill-rdna3`](../backlog/qwen3-ub32-prefill-rdna3.md)). Owner's
decision (2026-12-09): model the accumulate rounding in the emulation, not a
wider bound.

**Fitted and emulated (plan 23 S5d2, 2026-12-09).** The rule is
`coopmat_rdna3_step` in `infr_core::emulate::order` (its doc states it), summed
by `coopmat_rdna3_dot` with the split-K form: K pairs as (2i, 2i+1); each step
aligns the two products and the accumulator at an exponent from the products'
operand-exponent sums (not their values) and the accumulator's, truncates to 26
bits below it, puts a fixed offset on each negative addend, and rounds once to
nearest even; bf16 weights are rounded to f16 first. Measured matches on
`Vulkan0` with a scratch probe that was not kept: 2048/2048 for
`native_gemm_f16` (f16, k = 32, 64, 512), `native_gemm_bf16` (k = 32) and
`native_gemm_warp_bf16_n128` (k = 64, 512, 4096), and 1024/1024 for
`native_gemm_warp_f16_sk` at k = 4096, whose 512-long ranges each run the rule
from zero before the f32 reduce. The harness's own transcription matches bit for
bit too (`measure_reduction_orders`, 8192 of 8192 outputs on each coopmat stem),
and with it as the floor every coopmat case above sits at 1.00 times its floor
with the RMS unchanged. A CPU test pins the hand-worked cases.

## The RX 7900 XTX's negative-times-zero product on the AMD Windows driver

Recorded 2026-12-06, when the XTX's f16-operand prefill GEMMs were probed for
how they round their operands.

Measured on 2026-12-06 on the RX 7900 XTX under the AMD proprietary driver
2.0.353 (Windows), at the device's defaults, in
`crates/infr-vulkan/tests/f16_operand_rounding.rs` on the remote branch
`xtx-win/coopmat-neg-zero-parked`, not on `main`. The branch's own entry of this
name
([`coopmat-negative-zero-product`](../backlog/coopmat-negative-zero-product.md))
is in that branch's backlog, on `origin/xtx-win/s6-pq2_0m-kv-parked`. The setup
and the first and third findings are from `fe3e6284`: a prefill `Op::Linear` on
an identity weight, int8 tiers off, through `native_gemm_f16` (F16),
`native_gemm_warp_*_n128_ag` after `store_f16` (Q8_0, Q4_0) and
`native_gemm_q2_0` (Q2_0), with the tests
`prefill_gemm_f16_operands_round_to_nearest_even` and
`prefill_gemm_without_coopmat_keeps_f32_operands`.

- **Operands round to nearest even over the normal range**, ties to even
  included, not truncated (`fe3e6284`). The exceptions that commit listed, a
  result one f32 ulp below a power of two and f16 subnormal results slightly
  off, were traced to the bias below.
- **A negative activation times a zero weight pulls the f32 result one step
  toward −∞** (`9ca40627`, `probe_wmma` and `probe_subnormals`). All four
  formats fail the same 2106 of 8192 elements, and f16-exact inputs fail exactly
  as rounded ones do, so the f32 to f16 conversion is not the cause. Rows of
  positives and zeros are exact. 32 comes out as 31.999998 and −1 as −1.0000001
  (one f32 ulp for a normal result), and a 2^-24 result comes out 2^-38 low.
- **Control** (`fe3e6284`): with the coopmat tier off, or on the iGPU (no f16
  cooperative matrices), every output is the input, bit for bit.

The RDNA3 fit on RADV above puts a fixed offset on each negative addend, so the
zero-weight case is one instance of it there. Whether this driver follows the
same rule is untested.

## The RDNA4 cooperative-matrix accumulate

Recorded 2026-12-12, when RDNA4's WMMA accumulate was fitted bit for bit on the
RX 9060 XT under RADV and modelled in the per-kernel harness.

The LFM3-F16 first-position diagnosis
([`kernel-tuning.md`](../kernel-tuning.md), `gemm.float_coopmat`) localised the
bias to the coopmat GEMMs; RDNA3's accumulate was fitted the same way ("The
RDNA3 cooperative-matrix accumulate", above). Fitted on the RX 9060 XT (RADV
GFX1200, Mesa 26.3.1); the harness models it as `CoopmatUnit::Rdna4` (selected
for the `AmdRdna4` architecture bucket), `coopmat_rdna4_group` /
`coopmat_rdna4_step` / `coopmat_rdna4_dot`, and `Order::CoopmatRdna4`, which is
the floor of `float_gemm_coopmat` on such a device (the same
`coopmat_split_k_sum` split-K form as RDNA3).

**The rule.** One K = 16 WMMA step takes its four 4-wide K groups in the order K
offsets 0..3, 8..11, 4..7, 12..15 (not K order). A group, given the accumulator:

1. is two pairs, (k, k+1) and (k+2, k+3). A pair's `Ep` is the largest of its
   nonzero products' operand-exponent sums (f16 exponents, a subnormal or zero
   read at −14, as on RDNA3) plus 2; each product is floored toward −∞ to a
   multiple of `2^(Ep−26)` and the pair sum is the exact sum of those;
2. `E` is the largest `Ep` and, when the accumulator is not zero, its own
   exponent; the two pair sums and the accumulator are each floored toward −∞ to
   a multiple of `Q = 2^(E−26)`, and their exact sum is rounded once to f32,
   nearest even;
3. a group with no nonzero product leaves the accumulator unchanged.

Against RDNA3: a plain floor everywhere (RDNA3 put one's-complement offsets on
negatives, which made its error zero-mean; this one is one-signed, down), groups
of 4 as two levels of pairs, and the 0, 8, 4, 12 group order. The accumulator
error being a floor is the bias recorded under `gemm.float_coopmat` in
[`kernel-tuning.md`](../kernel-tuning.md).

**Measured (bit for bit, m = 64, n = 128, 8192 outputs per dump): the rule
matches all 8192 on 32 of the 34 dumps, and 8191 of 8192 on the other two,
`p331_f16` and `p331_bf16` (an unresolved edge, left open in
[`rdna4-coopmat-accumulate`](../backlog/rdna4-coopmat-accumulate.md)).
Experiments:** `native_gemm_f16` f16 with single pairs; products at K distance
2, 4, 8 and 16; 3 and 4 products in one group; one product in each of a step's 4
groups; all-positive; all-negative; accumulator-then-pair; single products;
random full k = 32, 64 and 512. bf16 weights through `native_gemm_bf16` (k ≤ 32)
and `native_gemm_warp_bf16_n128` (k = 64, 512) matched too, except the same
output in `p331_bf16`; the bf16 inputs were also exact f16 values, so whether
bf16 is converted to f16 first is not distinguished by that probe (the harness
converts, as for RDNA3).

**The probe** was a temporary ignored test in infr-vulkan, not kept: it ran
`native_gemm_f16` and the BF16 GEMMs at m = 64, n = 128 on crafted operands of
the form `sig × 2^e` (`sig` 1 to 63, so exact in f16 and bf16, with every
product exact in f32, so only the accumulate can round) and dumped the outputs,
which were fitted offline. The exponents span −10..10 for the sparse-position
and single-product experiments, −4..4 for the K = 16 pairs,
accumulator-then-pair, all-positive and all-negative ones, and −7..6 for the
full k = 32, 64 and 512 ones.

**Harness run on the RX 9060 XT (RADV GFX1200, Mesa 26.3.1, `AmdRdna4`):**

- `float_gemm_coopmat_matches_its_emulation`: 7 of 7 PASS at 1.00x the floor,
  floor order `CoopmatRdna4`: `native_gemm_f16` F16 k = 512 at m = 4, 64 and
  130, `native_gemm_warp_f16_sk` k = 4096 (split-K), and
  `native_gemm_warp_bf16_n128` at k = 512 (m = 64, 130) and k = 4096. Summary:
  `RAN float_gemm_coopmat on AMD Radeon RX 9060 XT (RADV GFX1200) (AmdRdna4, MESA_RADV): 7 cases, worst ratio to the bound 0.0311, worst RMS over its floor 1.000`.
- `measure_reduction_orders`: "matches bit for bit" for every coopmat class
  (`native_gemm_f16` k = 512, `native_gemm_warp_bf16_n128` k = 512 and 4096, and
  the split-K `native_gemm_warp_f16_sk` k = 4096). That settles the split-K form
  the probe did not cover.
- The planted round-to-nearest test: `native_gemm_f16` modelled as a plain f32
  sum differs on 5719 of 8192 outputs, PASS; its host margin test measures the
  same 5719 of 8192 for RDNA4 and 7964 of 8192 for RDNA3, so the test's
  threshold is per unit (`min_coopmat_rne_disagreement_percent`: RDNA3 90, RDNA4
  60).
- nextest: `3 tests run: 3 passed`.

Recorded 2026-12-14, when the coopmat flash prefill on the same card was
measured for the same bias and the fresh-accumulator twins were built.

**Flash attention carries the same bias (2026-12-14).** The coopmat flash
prefill accumulates P.V in the same unit, so its output is biased low too,
one-signed and growing with the keys of a split. Measured by
`attn_flash_few_rows_matches_per_row_route_on_noisy_inputs`
(`crates/infr-vulkan/src/attn_flash_few_rows_tests.rs`) on the RX 9060 XT (RADV
GFX1200, Mesa 26.3.1, `INFR_DEV=Vulkan0`, release build): noisy inputs, one
independent stream per case, 2 to 7 query rows over 8269 and 16449 keys, hd 128,
16/8 and 32/8 heads, three seeds. The pooled z of `flash - per-row`, per build
over its own cases (the sg and fold builds see the same inputs, so they are not
pooled together):

| Build                      | Cases | Pooled z | Max \|z\| | Mean error against f64 |
| -------------------------- | ----- | -------- | --------- | ---------------------- |
| `attn_flash_sg`            | 72    | -27.90   | 7.79      | -2.915e-6 +- 9.9e-8    |
| `attn_flash_own_fold_bm16` | 60    | -28.24   | 10.18     | -3.123e-6 +- 1.0e-7    |

against -9.78e-9 +- 1.0e-9 for the per-row `attn_partial_bda`. The warp build
`attn_flash_warp_bm32` (the default on AMD Windows RDNA4) is dispatched on this
card with `attn_flash.sg_rows=false` and its output is bit-identical to
`attn_flash_sg`'s on all 72 cases, so it reads the same figures. The bias
follows mostly the keys a split covers, not the cache depth: `attn_flash_sg`
reads -2.65e-6 at 8269 keys over 4 splits and -3.11e-6 at 16449 over 8 (the same
keys a split, though the two still differ by about 2 to 3 standard errors), and
the fold -1.28e-6 against -2.76e-6 when its splits go from 8 to 4 at 8269 keys.
These per-depth figures are unweighted means of the per-case means.

Measured: `attn_flash_sg`, `attn_flash_own_fold_bm16` and
`attn_flash_warp_bm32`. Inferred, not run: `attn_flash_own_fold` and
`_fold_bm32` (the same source with another tile, `attn_flash_own.comp`) and the
64-row `attn_flash_warp` (the same accumulate loop as its bm32 build); they
share the P.V accumulate and so the bias.

**The fix exists, off by default.** `attn_flash.fresh_acc` takes the `_fa` twins
of the hd=128 flash builds (each key block's P.V accumulated into a zeroed
accumulator and added to O in f32, as `gemm.coopmat_fresh_acc` does for the
GEMMs): `attn_flash_sg_fa`, `attn_flash_warp{,_bm32}{,_bda}_fa`,
`attn_flash_own{,_bm32,_bm16}_fa` and `attn_flash_own_fold{,_bm32,_bm16}_fa`.
The few-rows test runs plain and `_fa` builds and gates the twins per cache
depth. The same machine and inputs, per depth (36 cases for `attn_flash_sg`, 30
for the fold; z is `flash - per-row`, then the mean error against f64 with its
standard error; `Fold` is the GQA-fold build at the tile each case takes):

| Depth | per-row mean error (z)    | Sg plain                      | Sg `_fa`                     | Fold plain                    | Fold `_fa`                   |
| ----- | ------------------------- | ----------------------------- | ---------------------------- | ----------------------------- | ---------------------------- |
| 8269  | -8.25e-9 +- 1.5e-9 (-5.5) | z -15.08, -2.595e-6 +- 1.7e-7 | z +0.32, +6.9e-8 +- 1.7e-7   | z -10.89, -1.823e-6 +- 1.6e-7 | z +0.04, +1.4e-8 +- 1.6e-7   |
| 16449 | -1.12e-8 +- 1.4e-9 (-7.7) | z -24.38, -3.085e-6 +- 1.2e-7 | z -3.35, -4.251e-7 +- 1.2e-7 | z -29.05, -4.055e-6 +- 1.4e-7 | z -2.95, -3.830e-7 +- 1.4e-7 |
| 32833 | -1.20e-8 +- 1.5e-9 (-8.1) | z -52.55, -5.557e-6 +- 1.0e-7 | z -1.70, -1.531e-7 +- 1.0e-7 | z -64.15, -7.640e-6 +- 1.1e-7 | z -0.85, -1.142e-7 +- 1.1e-7 |

A pool across depths (-2.14 for `attn_flash_sg_fa`) hides that the 16449 cell
carries the residual. `attn_flash_warp_bm32_fa` is bit-identical to
`attn_flash_sg_fa` on every case, as the plain pair is.

**What the twin removes and what stays.** Against the plain build at the same
depth, `_fa` removes 86 to 99% of the bias (sg: 97%, 86%, 97%; fold: 99%, 91%,
99% at the three depths). It does not make the build unbiased. A small real
negative residual stays, which this test cannot resolve precisely. Per depth, as
measured (sg, `_fa`; the fold agrees within its error):

- 8269 keys: +6.9e-8 +- 1.7e-7 (z +0.4). Unresolved from zero; the plain build
  reads -2.6e-6 there.
- 16449 keys: -4.25e-7 +- 1.2e-7 (z -3.5). Resolved: negative, about 14% of the
  plain build's -3.1e-6.
- 32833 keys: -1.53e-7 +- 1.0e-7 (z -1.5). Unresolved (negative, 1.5 standard
  errors), about 3% of the plain build's -5.6e-6.

Across the twelve pinned-split `_fa` cells below, nine are negative. The three
depths are independent draws of inputs; the split counts of a depth are only
partly correlated (the f16 rounding of P is relative to each split's own max),
so they are not one sample, and not four.

**The per-row route has a small one-signed bias of its own.** The baseline
`attn_partial_bda` reads -8.25e-9 +- 1.5e-9 (z -5.5) at 8269 keys, -1.12e-8 +-
1.4e-9 (z -7.7) at 16449 and -1.20e-8 +- 1.5e-9 (z -8.1) at 32833 against f64:
about 1e-8, growing with depth. Its source is unknown (the exp allowance, its
combine, or the reference are candidates); nothing here isolates it. It is the
bias test's baseline, so it belongs beside the `_fa` residual: the twin's
residual is several times larger (up to about 40 times at 16449), so it is not
the per-row bias.

**What the residual fits.** `attn_flash_few_rows_bias_by_split_count` pins the
split count at each depth (sg, 36 cases a cell). The plain build tracks the keys
per split almost exactly, as a rounding relative to a running sum should:
-1.115e-5, -5.39e-6, -2.60e-6, -1.51e-6 at 8269 keys over 1, 2, 4, 8 splits, and
-2.246e-5 to -3.09e-6 over the same counts at 16449. The twin shows no trend
with the keys per split or the split count, and no monotone trend with depth: at
16449 keys it reads -5.7e-7, -4.6e-7, -3.0e-7, -4.3e-7 (z -2.97, -2.71, -2.04,
-3.48; keys per split 16512 down to 2112), all negative and all at -2.0 to -3.5
standard errors; at 8269 keys -1.7e-7, +5.3e-8, +6.9e-8, -2.1e-7, and at 32833
keys -1.6e-7, +3.9e-8, -7.6e-8, -1.5e-7. The 8269 and 16449 cells of sg `_fa`
differ by about 2.4 standard errors, so "constant" overstates it.

That shape is what a per-block one-signed chain predicts, and it is not evidence
against the accumulate: a per-block chain error is relative to the block's tile,
and the output is N/l with l also growing with the blocks, so the relative error
of the output is flat in blocks per split, while the plain build's rounding is
relative to the running sum and grows. The estimate for the within-block P.V
chain, about 1.5e-7 times the output magnitude, is the right order. The residual
therefore fits a per-block one-signed chain. Candidates, which the split data
cannot separate: the within-block P.V chain (the step the twin bounds, so the
leading one), the score accumulate (also a per-block chain, over the head dim,
unchanged), the f16 rounding of P, and exp.

**What the twin tests can see** (`attn_flash_few_rows_tests.rs`). The guard on
the mean of `flash - per-row` (`signed_mean_term`) is a worst case over the
signs of the products: 4.4e-4 to 1.24e-3 in the pinned `_fa` cells and 4.5e-4 to
6.5e-4 in the policy cells, against measured `_fa` values of 5e-8 to 5.6e-7. It
does not resolve the residual, and the plain bias (1.5e-6 to 4.4e-5) passes it
too. A tighter bound would need the signs of the sums, which are data.

- On RDNA4 a broken twin is caught by `bias_gate`: it must read below the plain
  build by more than 4 standard errors of both, in every cell.
- On a device that rounds to nearest `bias_gate` is only printed. A broken twin
  is caught there by the guard, the f64 mean check (about 1.7e-4; a scale break
  of 3e-4 failed it) and the elementwise bounds.
- Not caught: a twin whose residual lies between about 1e-6 and the plain level,
  such as a tile reset only every few blocks.
- `bias_gate`'s margin shrinks with the plain bias, which falls as the split
  count rises. A card with more compute units takes more splits, so a correct
  twin could fail there. The smallest margin among the policy cells on the RX
  9060 XT is 5.3e-7 (the fold at 8269 keys); pinned to 8 splits, `attn_flash_sg`
  has about 1.8e-7. No other RDNA4 card has run it.

**Why a fresh accumulator per step is not an obvious next step.** One K = 16
step is four groups, each flooring every product and the incoming accumulator,
so a fresh tile per block takes 16 accumulator floors plus the floors of every
product. The product floors do not depend on the accumulator. A fresh tile per
step would leave 3 accumulator floors a step and every product floor, and costs
three more f32 adds per fragment per block.

**Under AMD's Windows driver (2026-12-14).** At `9f42c778` the five
fresh-accumulator tests (`attn_flash_few_rows_tests` and the two `fresh_acc`
adapter tests) passed on the RX 9060 XT, AMD Windows 26.11.2, with nearly the
same bias as under RADV: `attn_flash_sg` at 16,449 keys over 8 splits reads
-3.08e-6 plain and -4.25e-7 fresh.

### `attn_flash.fresh_acc` at 16k on Qwen3-1.7B: a loss is not resolved from the split-count spread (2026-12-22)

With the policy split count, `attn_flash.fresh_acc=true` reads further from the
CPU reference than `false` on Qwen3-1.7B at every depth tried around 16k. Two
measurements on the RX 9060 XT (RADV, Mesa 26.3.1) say the option is not shown
to be the cause.

**The kernel, on a real layer's inputs.** Q, K and V of one layer, captured on
the CPU at depth 16384, replayed through `attn_flash_sg` and `attn_flash_sg_fa`
against an f64 reference (64 rows, `kv_len` 16448; mean signed error and its z,
then the mean absolute error):

| Model      | Layer | plain              | `_fa`             | abs, plain | abs, `_fa` |
| ---------- | ----- | ------------------ | ----------------- | ---------- | ---------- |
| Qwen3-0.6B | 2     | -1.79e-8 (z -1.7)  | +5.7e-9 (z +0.6)  | 2.268e-6   | 2.267e-6   |
| Qwen3-0.6B | 14    | -1.70e-7 (z -2.4)  | +3.4e-9 (z +0.1)  | 1.591e-5   | 1.590e-5   |
| Qwen3-0.6B | 26    | -2.33e-6 (z -17.4) | -4.62e-7 (z -3.6) | 2.715e-5   | 2.698e-5   |
| Qwen3-1.7B | 2     | -3.00e-8 (z -2.0)  | +2.0e-9 (z +0.1)  | 2.882e-6   | 2.881e-6   |
| Qwen3-1.7B | 14    | -2.68e-7 (z -1.7)  | +3.9e-8 (z +0.3)  | 3.442e-5   | 3.442e-5   |
| Qwen3-1.7B | 26    | -4.79e-6 (z -12.1) | -3.77e-7 (z -1.0) | 8.413e-5   | 8.386e-5   |

The twin reads nearer zero in every captured layer, and the absolute error is
essentially unchanged (at most 0.6% lower). The plain build's bias is only about
1 to 9% of that absolute error.

**The model's output, against the split-count spread.** A split count changes
the order of the rounding. In the twin, whose residual shows no trend with the
count, the spread over counts is a noise baseline. In the plain build the count
also changes the bias (about fourfold from 8 splits to 2), so its spread may
include some of the effect under test. Qwen3-1.7B `gpu-float`,
`attn_flash.splits` 0 (the policy) and 2 to 8, both arms, one prompt per depth,
128 prefill and 32 decode positions, `INFR_TOL_REFCACHE=on`. Each cell is the
mean over the eight counts and their standard deviation:

| Depth | Phase   | `false`           | `true`            | `true` worse in | policy count alone |
| ----- | ------- | ----------------- | ----------------- | --------------- | ------------------ |
| 15360 | prefill | 2.09e-6 +- 5.0e-7 | 2.59e-6 +- 6.9e-7 | 5 of 8          | 2.03e-6 -> 3.10e-6 |
| 16384 | prefill | 2.84e-6 +- 4.4e-7 | 2.67e-6 +- 2.1e-7 | 3 of 8          | 2.86e-6 -> 3.15e-6 |
| 17408 | prefill | 3.04e-6 +- 1.1e-6 | 3.10e-6 +- 8.7e-7 | 5 of 8          | 1.68e-6 -> 3.35e-6 |
| 15360 | decode  | 2.09e-6 +- 5.5e-7 | 1.74e-6 +- 4.2e-7 | 3 of 8          | 1.38e-6 -> 1.67e-6 |
| 16384 | decode  | 5.04e-6 +- 2.7e-6 | 7.64e-6 +- 3.3e-6 | 6 of 8          | 2.34e-6 -> 5.77e-6 |
| 17408 | decode  | 1.61e-6 +- 6.4e-7 | 1.60e-6 +- 6.6e-7 | 3 of 8          | 1.27e-6 -> 2.37e-6 |

- The option is worse in 13 of the 24 prefill pairs and 12 of the 24 decode
  pairs. The mean change is +1.3e-7 (standard error 2.1e-7) in prefill and
  +7.5e-7 (5.8e-7) in decode.
- Two split counts of the same arm differ by 5.7e-7 (median) in prefill and
  7.9e-7 in decode, up to 3.6e-6 and 1.1e-5. The policy count's differences are
  of that size.
- The plain build's bias doubles as the split count halves
  (`attn_flash_few_rows_bias_by_split_count`, synthetic inputs). Its KL over 8,
  4 and 2 splits reads 2.35e-6, 2.69e-6, 2.82e-6 in prefill and 2.87e-6,
  3.06e-6, 4.84e-6 in decode (mean of the depths). That is the direction the
  bias predicts, but the depths disagree (prefill falls at 15360; decode's rise
  is depth 16384 alone) and the counts between do not follow it (prefill 3.20e-6
  at 7, 2.38e-6 at 3). Whether the bias reaches the output is not resolved.
- The top-1 token agrees with the reference at every position of every run.

**What this does not show.** It does not prove the effect zero. Two standard
errors leave room for +5.6e-7 in prefill, a fifth of the level, and +1.9e-6 in
decode, two thirds of it. Those errors treat the 24 pairs as independent, which
they are not: the eight counts of a depth share one prompt, and clustered by
depth the decode error is 9.3e-7. With the policy count, the shipped setting,
the option is worse in all six cells, each by an amount the split counts also
produce. Decode at 16384 is unresolved: +2.6e-6 (standard error 1.6e-6), half
the plain level, worse in 6 of 8. One position (16461) is the largest term in 15
of its 16 runs, with 45 to 81% of the total there, so more prompts, not more
split counts, would settle it. One card, one model at output level; Qwen3-0.6B
was not put through the same comparison.

On this model and depth, a difference in mean KL from one prompt and one split
count that is no larger than the spread above does not rank two builds.

### The flash emulation cases on the RX 9060 XT under AMD Windows (2026-12-22)

RX 9060 XT (`Vulkan0`), AMD Windows driver 26.11.2, `f7b7ea65` with the change
that made the flash cases expect the 32-row builds where shared memory does not
hold the 64-row tile (32768 B here), release build:

`INFR_DEV=Vulkan0 cargo nextest run --release --locked -p infr-vulkan --lib --run-ignored only --test-threads 1 --no-capture -E 'test(=kernel_precision::attention::a_planted_wrong_kv_tile_exceeds_the_bound) | test(=kernel_precision::attention::attn_flash_matches_its_emulation) | test(=kernel_precision::measure_reduction_orders)'`

- `attn_flash_matches_its_emulation`: all 7 cases PASS on `attn_flash_own_bm32`
  and `attn_flash_warp_bm32`, the worst at 0.3224 of its bound, floored as
  sequential.
- `a_planted_wrong_kv_tile_exceeds_the_bound`: caught on `attn_flash_own_bm32`
  by the RMS, 348.96 against a floor of 62.09.
- `measure_reduction_orders`: against the sequential floor, 3308 of 7168 outputs
  differ for `attn_flash_own_bm32` at 64 keys, and 976 of 1024 for it and for
  `attn_flash_warp_bm32` at 4096 keys.

A host calculation made in review, not kept as a test, applied the RDNA4 rule
above, fitted under RADV (`coopmat_rdna4_group`, `coopmat_rdna4_step`), to
`exact_inputs` in these builds' order: 3308 of 7168 and 976 of 1024 outputs
differ from the sequential floor, the two measured counts. The same groups in
plain K order give 3244 and 952. Its limits: counts were compared, not output
bits; Q is zero in those inputs, so Q·K, the `exp`, the rescale and P's rounding
are not exercised; and `attn_flash_own_bm32` has no direct bitwise test against
the 64-row build.

### `mla_sg`'s running sums on AMD's Windows 26.12.1 (2026-12-24, 2026-12-26)

`mla_sg` keeps two running sums over the keys, the weighted V in `sv` and the
weights in `l`, and adds `MLA_SG_KB` keys up in `acc` and `psum` first. On the
RX 9060 XT under AMD's Windows driver 26.12.1 (`attn_mla`, 1 row over 4096 keys)
`attn_mla_matches_its_emulation` failed: an RMS of 2.0779 u·Σ|t| against a floor
of 0.3887, about what the scalar `mla` reads there (2.0635), which adds key by
key and is that way by design. Six runs gave the same figure, half of them
without the pipeline cache.

The figures in the paragraph above, the table and the two experiments below are
from before the two adds were marked `precise`, and from before `38291e12`
(#158), which rewrote the score and V loops of `mla.comp` and the floor in
`mla_floor`. Their floor and figures can't be compared with those of 2026-12-26,
further down.

| Device, driver                          | `mla_sg`, RMS over u·Σ\|t\| |
| --------------------------------------- | --------------------------- |
| RX 9060 XT, Windows 26.11.2, 2026-12-23 | 0.3782                      |
| RX 9060 XT, Windows 26.12.1, 2026-12-24 | 2.0779                      |
| RX 9060 XT, RADV (Mesa 26.3.1)          | 0.3804                      |
| Raphael iGPU, Windows 26.12.1           | 0.3530                      |

The SPIR-V was byte-identical on both Windows drivers. The driver's machine code
showed it regrouping `l * alpha + psum`, so that the batch went into `l` key by
key. `measure_attention_orders` cannot see that, since with Q zero every weight
is 1 and their sum is exact. Of the 269 kernel listings read, `mla_sg` was the
only one flagged.

Two experiments each fixed it, with `precise` on one of the two sums. Declared
on a variable of `main`, it also reached the score sums, so neither is the
kernel as it is now:

| `precise` on           | RX 9060 XT | Raphael |
| ---------------------- | ---------- | ------- |
| `acc` and the new `sv` | 0.3917     | 0.3898  |
| `psum` and the new `l` | 0.3917     | 0.3886  |

The machine code was read through `VK_AMD_shader_info`, with the pipeline cache
off. The dump code is not on `main`.

**Before and after the fix, on the current source** (2026-12-26, release build,
AMD's Windows driver 26.12.1, the tree of the fix on `33035fedb`; "old" is the
same tree with `33035fedb`'s `mla.comp`). `attn_mla`, `mla_sg`, 1 row over 4,096
keys, RMS over u·Σ|t| against a floor of 0.4381:

| Card       | Old shader                  | Fixed                |
| ---------- | --------------------------- | -------------------- |
| RX 9060 XT | 2.0509 (4.68x floor), fails | 0.4148 (0.95x floor) |
| Raphael    | 0.4007, passes              | 0.3991               |

`mla_sg_adds_sv_and_l_in_one_order`, the worst |sv/l - 1| against a limit of
3.576e-7:

| Card       | Old shader                                 | Fixed               |
| ---------- | ------------------------------------------ | ------------------- |
| RX 9060 XT | 1.287e-5, 8192 of 8192 outputs over, fails | 5.960e-8, none over |
| Raphael    | 1.192e-7, none over                        | 1.192e-7, none over |

Not run: RADV, and any speed measurement.

### What holds the `attn_decode` builds (2026-12-27)

`attn_decode_builds_match_their_emulation`
(`kernel_precision/attention/decode.rs`) holds every `attn_decode` build, and
the `attn_partial` builds decode takes with `attn_decode.enabled` off, to the
CPU reference at the chunk each path cuts. It replaces three tests that compared
them bit for bit (`attn_decode_is_bit_identical_to_attn_partial`,
`attn_decode_gqa_heads_are_bit_identical` and
`attn_decode_short_pipeline_is_bit_identical`): a driver may round two builds of
one sum apart, and `a_planted_wrong_ring_row_exceeds_the_bound` shows that the
bound catches a mistake in the row map. A shape's Q is shrunk for a scale over
`1/√hd`, and `a_dropped_key_leaves_the_bound_in_every_decode_shape`, a host
test, holds that no shape would pass the last attended key dropped. With `RROW`
in `attn_ring.glsl` off by one row in the shader itself, the test fails on the
Raphael in every `_swa` build and in `attn_partial` on the shapes with a ring,
and in no other run.

**On AMD's Windows driver 26.12.1** (2026-12-27), release build of these tests
on `30a5f712`, with `INFR_DEV=Vulkan0` (RX 9060 XT) and `Vulkan1` (Raphael
iGPU):

```text
cargo nextest run --release -p infr-vulkan --locked --run-ignored only \
  --no-capture -E 'test(/kernel_precision::attention::decode::/)'
```

Each card ran 342 runs of 24 kernels, the 22 `attn_decode` builds and the two
`attn_partial` ones, none out of bounds, in 20 s and 15 s. The planted wrong row
left the bound on both call paths, at 13,635 times its floor. Worst RMS error
over its floor:

| Build                                 | RX 9060 XT | Raphael |
| ------------------------------------- | ---------- | ------- |
| All                                   | 1.30       | 1.16    |
| `attn_decode`, one head at hd128      | 1.15       | 1.16    |
| `attn_decode_swa`, one head, windowed | 1.04       | 1.04    |

The highest on the RX 9060 XT is at head dim 256: `attn_decode_hd256` and
`attn_partial` at 4,096 keys, and `attn_decode_hd256_short` at 67. The one-head
hd128 worst on both cards is at 16,416 keys in chunks of 64.

**On other drivers** (2026-12-27), release builds: the Xe1 and the MX550 on
`09d9d771f`; the Mesa 26.3.3 cards on that commit cherry-picked onto
`e0c68edfa`; the Mesa 26.3.1 RADV cards on `e1a9bd342`. Each card ran the same
342 runs of 24 kernels, none skipped and none out of bounds, and the planted
wrong row left the bound on each:

| Card         | Driver            | Highest RMS over its floor                          |
| ------------ | ----------------- | --------------------------------------------------- |
| RX 7900 XTX  | RADV, Mesa 26.3.3 | 1.40                                                |
| Raphael iGPU | RADV, Mesa 26.3.3 | 1.40                                                |
| RX 9060 XT   | RADV, Mesa 26.3.1 | 1.40, `attn_partial_dynac_bda` at 4,096 keys, hd256 |
| Raphael iGPU | RADV, Mesa 26.3.1 | 1.40, `attn_partial_dynac_bda` at 4,096 keys, hd256 |
| Intel Xe1    | Mesa 26.3.1       | 1.45, the `_g2` builds at 71 keys, hd128            |
| NVIDIA MX550 | 620.85.02         | 1.40, the `_g2` builds at 67 keys, hd128            |

Not run: other cards.

Bit identity between the builds is not required, and nothing pins it. On the
Raphael under AMD's Windows driver, the builds compared at one chunk print the
same figures, which does not show that their bits are equal. On the RX 9060 XT
under 26.12.1 the figures differ, the cause not shown:

- the one-head hd128 build without a window from `attn_partial` and from the
  `_g2`/`_g4` builds in every shape;
- `attn_decode_swa` from `attn_partial` in 3 of 7 shapes;
- the hd256 `_short` builds from the full ones in every shape, causal and
  windowed.

Neither AMD's 26.11.2 nor RADV 26.3.1 rounded the one-head build apart from
those on that card. Pinning the order was not tried.

### The fresh-accumulator row on the RX 9060 XT, accuracy runs (2026-12-13)

Moved here on 2026-12-15 from `perf/devices/rx9060xt-radv.md` (the 2026-12-13
A/B of `gemm.coopmat_fresh_acc`, whose speed table stays there).

**Accuracy**, all on this card.

- S7 shadow gate at `fa312854`, 26 tests per arm, default tuning against
  `INFR_TUNE=gemm.coopmat_fresh_acc=true` standing in for the row
  (`INFR_DEV=Vulkan0 INFR_TEST_REQUIRE_MODELS=1 cargo nextest run -p infr-llama --release --locked --test gpu_tolerance --run-ignored only --test-threads 1 --no-capture --no-fail-fast -E 'test(gpu_seam_tolerance)'`).
  In both arms four failures were missing models (`bonsai2`, `bonsai2_pq2_0`,
  `bonsai2_ptq1_0`, `exl3_qwen3`, not in the HF cache then); the fifth was
  `gpu_seam_tolerance_qwen3_1_7b` in the default arm (the row miss below) and
  `gpu_seam_tolerance_lfm3` in the fresh-acc arm, which panicked on the three
  stale known-defect entries after lfm3-q4, so lfm3-f16 never ran there.
- The four models were then pulled and rerun in both arms (the same command
  filtered to those four tests, with `INFR_EXL3_DUMP_MODEL` naming the EXL3
  model directory): the three Bonsai2 tests pass in both, `exl3_qwen3` fails in
  both on `exl3-qwen3-gpu-ub32-tail-conflict`, an entry stale under the default
  tuning too and not this row's, and the shadow verdicts of the two arms are
  identical (45 `UNEXPECTED` in each, the same cells, from the Bonsai2 and ub32
  conflicted-ops cells; the Bonsai2 op-4 refusal, "the emulated GPU run filed no
  Linear at Prefill op 4", is not this card's: the MX550 (NVIDIA) run of
  `gpu_seam_tolerance_bonsai2` hit it too, a `GraphShape` / `gated_rmsnorm`
  mismatch (Vulkan emits `Op::GatedRmsNorm`, the CPU `Op::QkNorm` +
  `Op::GatedAct`); the ub32 conflicted-ops cells are not shown to be
  device-independent here).
- Per-cell comparison, every model except lfm3-f16: no `UNEXPECTED` line in
  either 26-test log, and identical shadow verdicts except the three `lfm3-q4`
  `gpu-float`, `gpu-float-ub32` and `gpu-float-static` prompt 0 first `kl_mean`
  cells, which go clean: shadow `kl_mean` 2.8232e-5 (bound 2.0000e-5, emulated
  offset 4.5143e-6) becomes 3.1913e-6, GPU-vs-f32 mean 3.134541e-5 becomes
  4.538962e-6. Their `KNOWN_DEFECTS` entries
  (`lfm3-q4-gpu-float-first-kl-mean-rdna4`, `-ub32-` and `-static-` forms) were
  removed at that commit. Note, 2026-12-13: they are now `-nofa` entries
  (`lfm3-q4-gpu-float-first-kl-mean-rdna4-nofa`, `-ub32-` and `-static-` forms)
  that apply only with `gemm.coopmat_fresh_acc=false` and `gemm.quant_coopmat`
  on, so a run overriding the row off has them.
- `qwen3-1.7b` `gpu-float` and `gpu-float-static` prompt 2 first, mean KL
  against f32 7.212370e-6 (worst 1.323503e-5) over the 7.0e-6 row becomes
  3.583064e-6 (worst 6.473582e-6). That cell failed bit-identically at
  `53eac501` (where the gate was added), `c3367895`, `21048df0` and `fa312854`,
  so it never passed on RDNA4: the row's bound (`7e893db7`) came from four
  device setups, none RDNA4 (the RX 7900 XTX with and without coopmat, the Ryzen
  iGPU under the AMD Windows driver and the Intel Raptor Lake-U iGPU under Mesa
  ANV), and the worst first mean, 3.452e-6 (RX 7900 XTX), set it. The tolerance
  row is unchanged.
- Run on the row's tree (`ad503675` plus this slice's diff, no `INFR_TUNE`,
  `gpu_seam_tolerance_lfm3` and `gpu_seam_tolerance_qwen3_1_7b`, the same
  environment and `cargo nextest` flags as the gate above):
  `Summary [3556.729s] 2 tests run: 2 passed (2 slow), 58 skipped`, 0
  `UNEXPECTED`, 0 `STALE`. lfm3-f16: 9 of 9 shadow cells PASS (`gpu`,
  `gpu-ub32`, `gpu-float-static`, 3 prompts each). lfm3-q4: prompt 0 first
  GPU-vs-f32 mean KL 4.538962e-6 (worst 7.674065e-6) in `gpu-float`,
  `gpu-float-ub32` and `gpu-float-static`; its 14 remaining shadow FAILs are all
  prefill-mixed or decode-mixed cells matched by existing entries, none of the
  removed first-`kl_mean` class, and its `gpu-ub32` prompt 1 (119 conflicted
  ops) is a separate `NOT_EMULATED` cell matched by the ub32 tail-conflict
  entry. qwen3-1.7b: `gpu-float` and `gpu-float-static` prompt 2 first mean KL
  3.583064e-6 (worst 6.473582e-6), inside its row; 11 shadow cells PASS, 5 FAIL
  (known mixed entries) and 2 `NOT_EMULATED` (known ub32 tail-conflict entries).

The former open finding, LFM3-F16 under float coopmat, is now resolved
(2026-12-25: intrinsic to `Act::F16` activation narrowing; `gemm.float_coopmat`
in [`kernel-tuning.md`](../kernel-tuning.md)).

**Declined (2026-12-22): landing the capture harness** that took these layers.
It adds a feature and an attention capture to `infr-cpu`'s op tap and five
settings, its GPU test asserts only that it ran, and `attn_flash_few_rows_tests`
already gates the twins' bias on synthetic inputs. The branch
`rdna4-linux/fa-capture` keeps it.

## The Xe1 cooperative-matrix accumulate

The matrix unit of an Arc A750 (DG2, `IntelXe1`) under Mesa ANV 26.3.3 does not
add as an f32 sum in K order does. One 8x8x16 multiply-add with an f32
accumulator, `coopmat_xe1_step` in `infr_core::emulate::order`, is, for each
output:

- The 16 products are taken in pairs, K and K + 1. Two sums run beside each
  other: pairs 0, 2, 4 and 6 go into the first, which starts at the accumulator,
  and pairs 1, 3, 5 and 7 into the second, which starts at zero.
- A step adds a running sum and one pair's two products and rounds once, to
  nearest even. Before that, all three are floored toward negative infinity to a
  multiple of `2^(E - 27)`, where `E` is the largest of the running sum's
  exponent and each nonzero product's operand-exponent sum. A product of two or
  more gets no higher `E`.
- The second sum is added to the first in f32.

The floor makes the error one-signed, so it grows with K faster than a
sequential sum's: on f16 operands over four decades the RMS error of 8,192
outputs is 1.03 times that of a sequential sum at K 512 and 2.58 times at 4,096.
A case with a long sum would therefore fail `RMS_MULTIPLE` against a sequential
floor though the unit is as it should be. No case in the tree runs an 8x8x16
tile yet, so no floor uses this order: only the test named at the end does. The
16x16x16 tiles were not measured and stay unmodelled on `IntelXe1`.

The f16 and bf16 GEMMs named below are 8x8x16 builds of `native_gemm_warp_f16`
that are not in the tree yet; the test at the end needs only what is.

**What it was fitted on**: two probes with one term of 2^24 and small ones
beside it, and 4,096 outputs of an f16 and a bf16 GEMM on seeded operands over
four decades, K 16, 32, 64 and 512. At K 64, 5 bits in place of 4 below the last
place of an f32 at `E` match 424 of the 512 f16 outputs and 462 of the 512 bf16
ones, and a floor in the last add too matches 502 and 504.

**What tested it, with the rule fixed before**: 22 sets of 1,024 outputs of the
same two GEMMs, K 500 to 4,096, on another seed, over half a decade and seven,
on sums that cancel, on sums that start large or small, with zeros of either
sign and with f16 subnormals; all 22,528 are equal bit for bit. A sequential f32
sum equals between 2 and 530 of 1,024 in 21 of the sets; the last one, bf16 over
half a decade, does not tell the two apart. In the tree,
`the_xe1_matrix_unit_adds_in_the_modelled_order` holds the rule to the card
through a kernel it was not fitted on, the Q8_0 8x8x16 GEMM (`gemm.cm8`): twelve
sets, 12,288 outputs, all equal, where a sequential f32 sum equals 3,934: 862 of
the first nine sets', and every one of the last three's, whose sums are exact.

**How a subnormal and a zero count toward `E`** shows only where no other term
sets it, which none of the 22 sets was built for. The last three sets of the
test in the tree are: beside a small running sum they put a subnormal or a zero
whose partner is large. The card follows the rule there too. With the subnormal
counted at f16's least normal exponent, as the RDNA3 and RDNA4 models count it,
472 of the 1,024 outputs of the first of them differ; with zeros counted, read
at an exponent of -15, 224 do. The other nine sets cannot see either.

**Not covered**: other Xe1 devices, other drivers, the 16x16x16 tiles, and
infinities, NaN and running sums or bf16 operands under f32's least normal
value, on which the model panics. Attention tiles are unmodelled on this unit
([backlog](../backlog/xe1-coopmat-accumulate.md)).

## The int8 minimum term's form on each driver

Recorded when plan 23 S5e ran its int8 cases on RADV (2026-12-09) and on the
Intel Xe1 and NVIDIA MX550 (2026-12-10).

- What these classes show is the association of a term's adds, not its
  contraction: their inputs make every leaf exact ("The precision report", "The
  orders bit for bit").
- The floor's term forms are RADV's (the minimum taken after the scaled dot,
  `Term::ScaledThenMinusMin`); the other enumerated forms of each term are held
  to `RMS_MULTIPLE` times it (`int8::candidates`, `bfab1ad7`). Measured by
  `measure_reduction_orders`:
  - **Intel Xe1 (`Vulkan0`, Intel(R) Graphics (RPL-U), Mesa ANV):** Q4_K
    `lanes 16, min` (`native_mmv_mrow_q4k_o4_m4_packed_meta`, k=1024, 1536),
    `lanes 64, min` (`native_mmv_mrow_q4k_m4`, k=4096, 6144) and
    `sequential, min` (`native_gemm_mmq_q4k_streamed`, k=512, 4096) match RADV's
    `min after` (`(acc + P) − M`) bit for bit (differing from `as written` on
    48/129, 71/129, 58/129, 54/129, 4570/8192 and 4593/8192 outputs); Q4_K
    `sequential, fma min` (`native_gemm_dp4a_q4k`, k=512, 4096) matches
    `as written` bit for bit.
  - **NVIDIA MX550 (`Vulkan1`, NVIDIA GeForce MX550, proprietary 620.85.02):**
    Q4_K `lanes 16, min`, `lanes 64, min` and `sequential, min` match
    `as written` (`acc + (P − M)`) bit for bit (differing from RADV/Xe1's
    `min after` on 48/129, 71/129, 58/129, 54/129, 4570/8192 and 4593/8192
    outputs); Q4_K `sequential, fma min` (`native_gemm_dp4a_q4k`, k=512, 4096)
    matches `as written` bit for bit.

## Mixing f32 and int8 prefill Linears

Measured 2026-11-26 on the RX 7900 XTX under RADV with the cooperative-matrix
tier masked (`INFR_NO_COOPMAT=1`), a forced stand-in for a device without
cooperative matrices, not a GCN card: `gpu_seam_tolerance_gemma3`, the Int8
(`gpu`) row, prompt 1, prefill. gemma-3-1b Q4_K_M's prefill Linears whose `in_f`
is a multiple of 256 are `attn_output` (Q4_K) and `ffn_down` (Q4_K, Q6_K); its
q/k/v, gate/up and head (Q5_0, Q8_0) stay on the int8 `mmq` tile throughout.

| Those Q4_K/Q6_K Linears on                           | Worst KL (position 13) | Mean KL |
| ---------------------------------------------------- | ---------------------- | ------- |
| the int8 `mmq` tile (`gemm.kq_fma` off, its default) | 0.31                   | 1.7e-2  |
| `native_gemm_kq_fma` (`INFR_TUNE=gemm.kq_fma=true`)  | 0.74                   | 8.0e-2  |
| the f32 dequant GEMV (a throwaway hook)              | 1.12                   | 1.1e-1  |
| `native_gemm_kq_fma` on `attn_output` only           | 1.42                   | 1.3e-1  |

The row's bounds are 0.52 and 2.7e-2. An f32 kernel that was already in the
tree, given the same Linears, lands further out than the new one, and on this
device the float runs with the new kernel on the same Linears pass their rows
(next section): the distance comes from mixing f32 and int8 Linears in one
prefill, not from either kernel. Why the mix is further from the reference than
all-int8 is not established. That is why `gemm.kq_fma` is off by default
wherever int8 arms can run — and since 2026-12-03 the choice enforces it: the
tile is selected only into a prefill that is f32 throughout (the adapter's
`prefill_is_f32_only`), so the mix this table measures can no longer be built.
On this device, when the gate landed, `gemm.kq_fma=true` built no
`native_gemm_kq_fma` kernel for gemma-3 and reproduced the default's numbers to
the digit. The tile has since taken Q5_0 and Q8_0, which hold gemma-3's
1152-wide weights, so with the parameter on its prefill is now f32 throughout
and takes the tile.

Measured 2026-12-22 under RADV (Raphael iGPU), gemma-3-1b Q4_K_M, the harness's
`gpu-float-nocoopmat` configuration, against the CPU f32 reference, KL worst /
mean on prompt 1 (the row is 1.8e-3 / 1.2e-4). The first two rows with the
parameter on were taken with the tile's earlier order, one running f32 sum over
`k` in each split-K slice; the last is the tile as it is now, each 32-element
run summed with FMAs from zero and the run sums added in order, for which only
the worst KL was recorded:

| `gemm.kq_fma`                                      | prefill             | decode              |
| -------------------------------------------------- | ------------------- | ------------------- |
| off                                                | 6.3730e-4 / 3.13e-5 | 3.6194e-4 / 2.30e-5 |
| on, Q4_K and Q6_K tiles, one running sum           | 4.0108e-3 / 1.81e-4 | 2.4338e-3 / 1.37e-4 |
| on, with Q5_0 and Q8_0 in, one running sum         | 3.0716e-3 / 1.48e-4 | 2.2785e-3 / 1.25e-4 |
| on, with Q5_0 and Q8_0 in, sums of 32-element runs | 6.8732e-4 (worst)   | 3.8060e-4 (worst)   |

**With one running sum the configuration missed its rows with the parameter
on**, with or without the new formats; the second row is the previous format
gate, restored for one run. With the 32-element runs the worst KL of prompt 1 is
inside the row's limit in both phases. The full gate run with the parameter on
had not finished when these figures were taken, so they say nothing about the
other prompts, the mean KL or the other models. With one running sum the new
formats also moved prompt 2's `first` phase: mean KL 2.64e-6 off, 2.34e-6 with
the Q4_K and Q6_K tiles, 1.50e-5 with all of them, which put it over the shadow
gate's 1e-5 (report-only) in every configuration; which of Q5_0 and Q8_0 moved
it was not isolated. The emulated reference sums in its own orders (`SumOrder`),
none of which is the tile's: `Blocked32` has the same 32-element blocks but
rounds each product before adding it, where the tile uses `fma()`, and has no
split-K slices. The per-kernel harness does model it (`Order::BlockedFma`).

Recorded 2026-12-03, when the int8 mix was gated out of the prefill:

**The int8 mix is gated out instead (2026-12-03).** `nc_gemm_choice` now chooses
the fp32 K-quant tile only when the whole prefill runs f32:
`prefill_is_f32_only` refuses the graph when any `Op::Linear` of more than one
row takes an int8-activation arm — the int8 multi-row GEMV (`mrow_arm`, the same
predicate the Linear routing now calls) or the dp4a `mmq` tile for a weight the
tile cannot cover (Q5_0/Q8_0, a K-quant whose `in_f` is not a multiple of 256) —
or when any `Op::MoeFfn` past `moe.small_m` can run the batched int8 expert
GEMMs, or any `Op::MoeFfn` at `rows > 1` (up to `moe.small_m`) with a `Q4_K`
expert bank can run the small-batch int8 id-GEMV (`native_mmv_id_multi`; the
paged small-batch arm itself stays f32). The small-batch refusal is conservative
about paging: `prefill_is_f32_only` sees no per-layer pager state, and a layer
promoted to resident runs the resident int8 arm, so a backend with a pager is
refused too. A linear-only part of a routed forward (a multi-GPU segment, a
layer span) carries no expert dtype, so it conservatively refuses any `rows > 1`
part whenever `caps.i8_dot && moe.int8_experts` (its experts may be a `Q4_K`
small-m int8 bank), while decode (`rows == 1`) stays f32-only. Decode rows are
not part of the phase and do not count. The GPU-free tests
`the_fp32_kq_tile_is_chosen_only_into_an_f32_prefill`,
`an_int8_multi_row_gemv_is_an_int8_phase_the_fp32_tile_demotes`,
`a_small_m_q4k_moe_prefill_is_not_f32_only` (plus
`a_routed_expert_prefill_past_the_small_batch_threshold_is_not_f32_only`) assert
the exact choices and were seen to fail on the pre-gate choice;
`a_linear_part_of_a_routed_forward_is_judged_by_its_own_rows` holds the
part-of-a-routed-forward rule.

Measured 2026-12-03 under RADV (Mesa 26.3.1, RX 7900 XTX, `INFR_NO_COOPMAT=1` as
the non-coopmat stand-in), gemma-3-1b Q4_K_M prompt 1, the harness's `gpu`
configuration. With `gemm.kq_fma` forced on and no gate: prefill worst KL 0.7447
at position 13 (bound 0.52), mean 8.00e-2, cosine 0.695 — the size the table
above records before the summation fix, not the 1.19 that "The fp32 K-quant
prefill GEMM in the float runs" records after it (the difference is not
explained here). With the gate: the same run builds no `native_gemm_kq_fma`
kernel and measures the default's values to the digit (kl_max 0.5175, mean
6.3767e-2, cosine 0.684093). **The default itself is outside the Int8 row's mean
and cosine bounds on that forced configuration** (6.3767e-2 against 2.7e-2 and
0.684093 against 0.7106, with the parameter on or off; `infr tune check` fails
it), which is a separate finding — the row's worst-KL bound alone (0.5175 <
0.52) does not show it. Qwen3-0.6B Q4_K_M does take the tile (every `in_f` a
multiple of 256): prefill worst KL 3.0e-6, 2.7e-6 and 1.9e-5 on prompts 0-2, its
kernels the `native_gemm_kq_fma_*` tiles. Qwen3-30B-A3B with the parameter on
builds no tile either (its expert GEMMs are int8), prefill worst KL 7.3e-4 on
prompt 0. **The default stays off:** no device class that takes this tier has a
measured row.

Recorded 2026-11-30 on the NVIDIA MX550:

**On the NVIDIA MX550 too (2026-11-30):** with `gemm.kq_fma` on where int8 arms
run, gemma-3-1b-it Q4_K_M's `gpu` rows fail at prefill KL 1.19 against a 0.52
bound, while its float configurations, where no int8 arm runs, pass
([`mx550-float-forward`](../backlog/mx550-float-forward.md) has the figures).

## The fp32 K-quant prefill GEMM in the float runs

Where no int8 arm runs at all, the tile would replace only the per-row f32
dequant GEMV, so it was measured there too, in the harness's float runs (whose
configuration masks the int8 dot): the whole `gpu_seam_tolerance` gate with
`gemm.kq_fma` off against on, both GPUs under RADV on Linux (Mesa version not
recorded), 2026-11-26 (the AMD Windows driver's figures are further down). Float
and FloatNoCoopmat rows, worst KL and mean KL over each model's prompts and
phases, GEMV against the tile:

| Device, model, class                    | per-row GEMV    | `native_gemm_kq_fma` |
| --------------------------------------- | --------------- | -------------------- |
| RX 7900 XTX, gemma-3-1b, FloatNoCoopmat | 7.1e-4 / 3.5e-5 | 1.7e-3 / 7.9e-5      |
| Ryzen iGPU, gemma-3-1b, Float           | 7.1e-4 / 3.5e-5 | 2.7e-3 / 1.2e-4      |
| Ryzen iGPU, gemma-3-1b, FloatNoCoopmat  | 7.1e-4 / 3.5e-5 | **2.7e-3** / 1.2e-4  |
| Ryzen iGPU, Qwen3-0.6B, Float           | 1.8e-5 / 1.4e-6 | 1.1e-5 / 1.4e-6      |
| Ryzen iGPU, Qwen3.5-0.8B, Float         | 3.8e-7 / 3.9e-8 | 3.6e-7 / 3.6e-8      |
| Ryzen iGPU, ERNIE-0.3B Q4, Float        | 2.2e-5 / 2.0e-6 | 2.3e-5 / 2.1e-6      |
| Ryzen iGPU, LFM3 Q4, Float              | 2.4e-6 / 1.3e-6 | 2.0e-6 / 3.2e-7      |

On the RX 7900 XTX only gemma-3's FloatNoCoopmat runs change (its other float
runs keep the cooperative-matrix tier); the f16 and synthetic models take no
Q4_0/Q4_K/Q6_K Linear and do not change. gemma-3's FloatNoCoopmat row has a
worst-KL bound of 1.8e-3: the tile passes it on the RX 7900 XTX and fails it on
the integrated GPU, where the GEMV passes. On the other models it is about as
close as the GEMV or closer. That was the tile as contributed; the cause and the
fix follow.

These cells are the worst and mean KL over each model's prompts and phases on
the 2026-11-26 tree. The S10 update below is a separate 2026-12-11 run on the
current tree: prompt 1 prefill's `kl_max`, with the `TABLE` figures against the
unemulated CPU reference and the S7 shadow figures against the emulated one. The
two runs are not directly comparable, and the plain tile's XTX cell (`1.7e-3`
here against `2.56e-3` below) is not reconciled here.

### Why: one f32 running sum over the whole `k` range

This subsection and the 2026-12-11 update below are about the tile as it was
before 2026-12-22. Since then every build of `native_gemm_kq_fma.comp` sums each
32-element run with FMAs from zero and adds the run sums in order
(`Order::BlockedFma`), without compensation; the figures here that are labelled
plain tile or `SequentialFma` were taken with the single running sum over `k`.
The later figures for the current order are in "Mixing f32 and int8 prefill
Linears".

**Per Linear, against an f64 host reference.** A probe (a throwaway test, since
deleted) ran gemma-3-1b Q4_K_M's prompt 1 on the CPU reference with the Linear
tap (`infr_cpu::linear_tap`), kept 11 of its 33 activation rows for every
Linear, and fed those rows and that Linear's GGUF weight to three kernels on the
integrated GPU: the tile (direct, both tile widths, and split-K at every slice
count the shape allows), the per-row GEMV (`Recorder::linear_native_at`,
`native_gemv.comp`), and, as the reference, an f64 dot of the host-dequantized
weight (`infr_gguf::dequant::dequant_block`). The tile takes 52 of gemma-3's
Linears: `attn_output` (Q4_K, `k` = 1024) and `ffn_down` (Q4_K and Q6_K, `k`
= 6912) in all 26 layers; every other Linear has `in_f` = 1152, not a multiple
of 256. The same probe ran Qwen3-0.6B Q4_K_M, whose 196 layer Linears all take
it. Error over all of a model's Linears (RMS over each Linear's outputs, then
RMS over Linears; max over everything), and how many Linears have an RMS error
above the GEMV's on the same rows:

| Kernel                               | gemma-3 RMS / max | above GEMV | Qwen3 RMS / max   | above GEMV |
| ------------------------------------ | ----------------- | ---------- | ----------------- | ---------- |
| per-row GEMV                         | 1.10e-7 / 7.97e-6 | -          | 8.02e-7 / 6.98e-4 | -          |
| CPU reference's own f32 dot          | 2.25e-7 / 2.78e-5 | 52 of 52   | 1.64e-6 / 1.05e-3 | 196 of 196 |
| the tile as contributed              | 7.85e-7 / 1.10e-4 | 52 of 52   | 1.00e-5 / 1.36e-2 | 196 of 196 |
| the tile, fixed (direct)             | 9.23e-8 / 7.01e-6 | 0 of 52    | 6.56e-7 / 6.98e-4 | 0 of 196   |
| the tile, fixed, split-K at 2 slices | 1.42e-7 / 7.97e-6 | 0 of 26    | 6.75e-7 / 6.98e-4 | 0 of 196   |
| the tile, fixed, split-K at 4 slices | 1.38e-7 / 8.32e-6 | 0 of 26    | 7.66e-7 / 6.98e-4 | 0 of 196   |
| the tile, fixed, split-K at 8 slices | -                 | -          | 9.93e-8 / 5.11e-6 | 0 of 28    |

So the tile as contributed was further from the exact sum than the GEMV, per
Linear, on every Linear of both models: about seven times on gemma-3 and about
twelve times on Qwen3 (the RMS columns), less accurate per op, not equally
accurate but different. (Its Qwen3 row is the host emulation below, which
matched it bit for bit on gemma-3.) Every figure in this table is one prompt per
model on the integrated GPU under RADV; "0 of N above the GEMV" is a statement
about these Linears and these activations, not a bound. The split-K rows cover
only the Linears whose `k` the slice count divides (gemma-3's `attn_output` at 2
and 4, Qwen3's `attn_output`, `k` = 2048, at 8). The CPU reference's own dot
(eight lanes of FMA, `Dots::dot`) is itself two to three times further out than
the GEMV, so below about 1e-5 the gate's distance does not rank two f32 kernels.

**The hypotheses, one measurement each** (all on the integrated GPU under RADV;
every "bit for bit" below is what that driver did, and GLSL's `fma()` is not
required to be fused, so another driver may differ in the last bit without being
wrong):

- **Summation order and width: the cause.** A host emulation of one f32 FMA
  running sum over `k` in order reproduced the tile's output bit for bit on all
  52 gemma-3 Linears (12672 of 12672 outputs each), and an emulation of the
  GEMV's 32-element partials and tree reproduced the GEMV bit for bit. On those
  emulations: partials of 32 added in order cut the error to 1.72e-7, partials
  of 256 to 2.86e-7, a Kahan sum of the products to 4.9e-8, and partials of 32
  Kahan-added into the running sum to 9.3e-8, below the GEMV's 1.10e-7. That
  last form, with the compensation carried as the next partial's start value
  (9.2e-8, the same), is the fix.
- **FMA contraction and its order: not the cause.** The tile's output matched
  the FMA emulation bit for bit and a separate multiply-then-add emulation on
  under a fifth of the outputs, so RADV contracts it; contraction is what the
  GEMV and the fix do too.
- **Dequantization: not the cause.** Read through one-hot activation rows
  (identity blocks, so every output is one weight times 1.0, exactly), the
  weights the tile and the GEMV decode equal `dequant_block`'s, which the CPU
  reference uses, bit for bit, on every element of all 52 gemma-3 weights. That
  is RADV's evidence, on the tile as contributed (no `precise` anywhere in it);
  no such probe ran under the AMD Windows driver on an unmarked build.
- **Split-K: not the cause, and it narrowed the gap.** As contributed, 2 and 4
  slices measured 6.47e-7 and 4.02e-7 against the direct tile's 1.06e-6 on the
  same 26 Linears (shorter running sums). With the fixed slices, the plain
  in-order sum of the slice planes (`splitk_reduce`) left some Linears above the
  GEMV (gemma-3 at 4 slices: 2 of 26); the compensated build
  (`splitk_reduce_kahan`, later removed in S10) took them to none. The GPU's
  split-K output matched a host emulation of slices plus compensated plane sum
  bit for bit.
- **Activations: not the cause.** Both kernels read the same `xb` row-major
  buffer at stride `in_f` (`nc_prefill_gemm`, `linear_native_routed_at`), and
  the probe fed both the same rows.
- **Other kernels: none.** The kernels the gemma-3 FloatNoCoopmat run builds
  (`INFR_TOL_ROWS=1`, prompt 1, integrated GPU) differ with the parameter on
  only in `native_q4k` (the per-row GEMV) giving way to
  `native_gemm_kq_fma_q4k_t128` and `native_gemm_kq_fma_q6k_t128`, plus the
  reduce.

**Plan 23 S10 update (2026-12-11): `kahanStep` and `splitk_reduce_kahan`
removed.** Once plan 23 gave `native_gemm_kq_fma` its own per-kernel bound
against an f64 reference and its own reduction order
(`kernel_precision::kq_fma_gemm_matches_its_emulation`), the Kahan compensation
(`kahanStep` + second accumulator set `part[8][TNV]` in
`native_gemm_kq_fma.comp`) and `splitk_reduce_kahan`
(`splitk_reduce.comp -DKAHAN`) were removed. From then until 2026-12-22
`native_gemm_kq_fma.comp` accumulated directly into `acc[8][TNV]` with
`fma(...)`, and its split-K path has used plain `splitk_reduce` since (measured
then at RMS `1.000×` its `Order::SequentialFma { splits }` floor on RADV).
`nc_kq_fma_gemm_is_as_accurate_as_the_gemv` and
`nc_kq_fma_splitk_is_as_accurate_as_the_gemv` in `tests/nc_gemm_parity.rs` were
replaced by `kernel_precision::kq_fma_gemm_matches_its_emulation` (across Q4_0,
Q4_K, Q6_K, both tile widths `t64`/`t128`, direct including `k = 6912` and
split-K `2`/`4`/`8` slices, with exact dispatched grid width and `splitk_reduce`
asserted, plus a planted dropped-K-slice fault test; worst ratio `0.0263`, RMS
`1.000×` its `SequentialFma` floor on both `Vulkan0` RX 7900 XTX and `Vulkan1`
Raphael iGPU under RADV), and `splitk_reduce_builds_match_their_host_sums` was
updated to `splitk_reduce_matches_its_host_sum`. Under the S7 whole-model shadow
gate with `INFR_TUNE=gemm.kq_fma=true`, the float configurations that ran pass
on both GPUs (`gemma3-1b` `gpu-float-nocoopmat` prompt 1 prefill `kl_max`
`4.67e-4` vs bound `4.34e-3` on `Vulkan1`, `8.62e-5` vs `4.34e-3` on `Vulkan0`;
`qwen3-0.6b` passes both S7 shadow and today's `TABLE` on `Vulkan1`), while
`gemma3-1b`'s pre-plan-23 `FloatNoCoopmat` `TABLE` row (against the unemulated
CPU reference) reopens on prompt 1 (`4.01e-3` on `Vulkan1`, `2.56e-3` on
`Vulkan0` vs `1.8e-3`) until S9 retires `TABLE`. The history below documents why
the removed workaround existed before plan 23.

**The historical fix (removed in S10)** (`native_gemm_kq_fma.comp`): each
32-element K tile's products went into a partial with explicit FMAs, and the
partial was Kahan-added into the running sum once per tile, its compensation
carried as the next tile's starting partial, so the tile held two accumulator
sets rather than three; `precise` kept the compiler from folding the
compensation away; the last carry was added on the write. Its split-K pass was
`splitk_reduce_kahan`.

`precise` reaches further than the variable it is written on: glslang marks as
`NoContraction` every float operation whose result reaches a precise value, and
to find them it follows the writes to each variable that value reads, across
functions, through locals, globals and the shared arrays alike (`Ws`, which
`storeTile` fills, and the prefetch registers `loadRaw` writes). A function
parameter or return value stops it. The fix's first form declared the
compensation `precise` inline in `main`, and that marked the whole kernel, with
decorated operations in `storeTile` and `loadRaw` as well (seen in an
unoptimized build by the second reviewer), the dequantization (`dl * q - mm` and
the like) included, so the driver could no longer fuse those multiply-adds
either. Counted with `glslc -O` (the build's flags) and `spirv-dis`, Vulkan SDK
1.4.357.0, `NoContraction` decorations in the six builds of
`native_gemm_kq_fma.comp`:

| Build        | `main` (contributed) | first form | `kahanStep` |
| ------------ | -------------------- | ---------- | ----------- |
| Q4_0, BN=64  | 0                    | 84         | 24          |
| Q4_0, BN=128 | 0                    | 141        | 48          |
| Q4_K, BN=64  | 0                    | 89         | 24          |
| Q4_K, BN=128 | 0                    | 146        | 48          |
| Q6_K, BN=64  | 0                    | 123        | 24          |
| Q6_K, BN=128 | 0                    | 180        | 48          |

The historical shipped form moved the compensation into its own function,
`kahanStep`, whose parameter stopped the propagation: what was left was exactly
one `OpFAdd` and two `OpFSub` per accumulator (8 accumulators of `vec4` per
column group, one group at BN=64 and two at BN=128), so the products and the
dequantization were as free to contract as in the contributed tile. The
compensated reduce had 4: per plane, the carry subtracted from the plane's
value, the add into the total, and the two subtractions that recovered the new
carry. Under the AMD Windows driver the two forms gave the same `nc_gemm_parity`
figures to every printed digit on both GPUs (36 cases each), and gemma-3's
tolerance test with `INFR_TUNE=gemm.kq_fma=true INFR_NO_COOPMAT=1` the same KL,
top-k cosine and logit-deviation lines (216 of 216 on each GPU), so the Windows
figures for the fixed tile below stood for the shipped form on gemma-3; the
other models were not re-run on it, and nothing was re-run under RADV. The
bit-for-bit probes described in this section ran on the first form. Structurally
the Kahan form cost a second set of accumulator registers per thread and three
adds per 32 FMAs, plus three adds per plane in the reduce; the first form also
gave up any contraction of the dequantization. Its speed was not measured, in
either form, on any device before S10 removed it; S10's A/B against the second
form (below) put the plain tile 0.4% to 0.9% ahead in gemma-3-1b prefill on the
RX 7900 XTX, and cut the Q6_K and Q4_K tiles' device time 25% and 11% on the
Raphael iGPU (whose end-to-end figures were taken under load and are indicative
only).

**The A/B for removing `kahanStep` and `splitk_reduce_kahan` (plan 23 S10,
2026-12-11).** gemma-3-1b-it Q4_K_M with the tile forced
(`INFR_NO_I8DOT=1 INFR_NO_COOPMAT=1 INFR_TUNE=gemm.kq_fma=true`), `4f26f431`
(Kahan tile and `splitk_reduce_kahan`) against the S10 tree (plain tile and
`splitk_reduce`), RADV with Mesa 26.3.1, under `gatr perf`, the two builds
alternated:

| Device, runs                              | Cell           | Kahan (t/s) | Plain (t/s) | Change |
| ----------------------------------------- | -------------- | ----------- | ----------- | ------ |
| `Vulkan0` RX 7900 XTX, 3 rounds × `-r 3`  | pp512          | 1468.2      | 1479.8      | +0.8%  |
| `Vulkan0` RX 7900 XTX, 3 rounds × `-r 3`  | pp2048         | 1496.1      | 1501.5      | +0.4%  |
| `Vulkan0` RX 7900 XTX, 3 rounds × `-r 3`  | pp512 @ d4096  | 1425.0      | 1434.4      | +0.7%  |
| `Vulkan0` RX 7900 XTX, 3 rounds × `-r 3`  | pp512 @ d16384 | 1338.7      | 1350.3      | +0.9%  |
| `Vulkan1` Raphael iGPU, 3 rounds × `-r 1` | pp512          | 23.53       | 23.73       | +0.9%  |
| `Vulkan1` Raphael iGPU, 2 rounds × `-r 1` | pp512 @ d4096  | 23.2        | 23.4        | +0.9%  |

The 1-minute load sat near 1.9 from desktop applications during the iGPU leg,
above the "below 1" rule, so the iGPU's end-to-end cells are indicative only
(within the spread of 2-3 rounds of `-r 1`); the speed claim rests on the RX
7900 XTX cells and on the iGPU's per-kernel device times below. Per-kernel
device time on the iGPU (`INFR_PROF_OPS=1`, one pp512 run of each build, not a
speed figure): `native_gemm_kq_fma_q6k_t128` 453.0 to 339.8 ms (−25%),
`native_gemm_kq_fma_q4k_t128` 440.1 to 392.4 ms (−11%), the split-K reduce 3.5
ms in both. The tiles are a small share of that iGPU run
([`igpu-float-prefill-slow`](../backlog/igpu-float-prefill-slow.md)), so the
per-kernel gain shows as under 1% of pp512.

One behaviour had changed outside the finite range while Kahan was present: once
a 32-element partial or the running sum reached ±inf, the compensation was inf −
inf, so the Kahan tile and `splitk_reduce_kahan` wrote NaN where the plain sum
writes inf (restored when S10 removed Kahan). That was read from the arithmetic,
not run.

**Historical tests (replaced in S10)**
(`crates/infr-vulkan/tests/nc_gemm_parity.rs`): before plan 23 S10,
`nc_kq_fma_gemm_is_as_accurate_as_the_gemv` and
`nc_kq_fma_splitk_is_as_accurate_as_the_gemv` required the tile's RMS error
against an f64 host reference to be no larger than the GEMV's on the same
weights and activations, for Q4_0, Q4_K and Q6_K, both tile widths, at
gemma-3-shaped and deeper `k` and at 2, 4 and 8 slices. The tile as contributed
failed both (`k` = 6912, Q4_0: 8.67e-6 against the GEMV's 3.48e-7 under RADV).
From 2026-11-27 until S10, each case was also held to the reference itself: the
tile's RMS error could not exceed `KQ_FMA_REL_BOUND_EPS` times `f32::EPSILON`
times the RMS of the f64 outputs, so the tests could not pass because the GEMV
got worse. `recorder::tests::splitk_reduce_builds_match_their_host_sums` held
the plain and compensated reduce builds each to a host emulation of its own sum,
bit for bit. In S10 those two parity tests were replaced by
`kernel_precision::kq_fma_gemm_matches_its_emulation`, and the reduce test
became `recorder::tests::matmul::splitk_reduce_matches_its_host_sum`. None of
these ran in the GPU gate before 2026-11-27: its filter did not select
`binary(nc_gemm_parity)` (it does now: "Running it" below).

**On the Ryzen integrated GPU under the AMD Windows driver, 2026-11-27**
(`INFR_DEV=Vulkan1`, "AMD Radeon(TM) Graphics", Windows 11, AMD proprietary
driver: `driverVersion` 2.0.353, `driverInfo` "25.10.42 (AMD proprietary shader
compiler)" on this GPU and "25.10.36 (LLPC)" on the RX 7900 XTX, read with
`vulkaninfo --summary` the same day; the figures above are RADV's, whose Mesa
version was not recorded for them; the RX 7900 XTX under the same driver gives
these figures too, see the end of this section). Both tests pass, every case,
with the two tile widths giving the same figures. Errors in units of
`f32::EPSILON` times the RMS of the f64 outputs; "tile / GEMV" is the ratio of
the two RMS errors, under 1 where the tile is closer:

| Cases                 | Tile, fixed  | GEMV         | Tile / GEMV  | Thinnest case, tile / GEMV                        |
| --------------------- | ------------ | ------------ | ------------ | ------------------------------------------------- |
| direct, 18            | 0.20 to 0.89 | 0.34 to 1.65 | 0.52 to 0.89 | Q6_K, `k` = 1024: 0.879 / 0.988 = 0.890           |
| split-K (2, 4, 8), 18 | 0.21 to 0.93 | 0.34 to 1.81 | 0.52 to 0.93 | Q6_K, `k` = 1024, 4 slices: 0.923 / 0.988 = 0.934 |

So the Kahan tile sat 11 % under the GEMV at its thinnest direct case and 6.6 %
under it at its thinnest split-K case on this driver. Its worst case against the
reference itself was 0.930 (Q6_K, `k` = 8192, 8 slices), under
`KQ_FMA_REL_BOUND_EPS` (retired in S10). That second bound had been an extra
requirement, not a relaxation of the first: a case failed when it crossed
either, preventing the tile from passing because the GEMV got worse with it (the
GEMV was not the same on the two drivers: Q4_0, `k` = 6912, 4.32e-7 here and
3.48e-7 under RADV).

`KQ_FMA_REL_BOUND_EPS` was 2 when the bound was added and was lowered to 1.2
before S10 retired it, with the fixed tile's worst case (0.930, the same on both
GPUs) 1.29 times under it. At 2 the carry-dropped tile below crossed the bound
on only 2 of its 18 direct cases; at 1.2 it crossed on 14, so on the direct path
the bound on its own caught most of a lost compensation. On the split-K path it
did not: none of the 8 carry-dropped cases above the GEMV was above the bound,
and the 2 cases above the bound were below the GEMV, so there the two
requirements caught different cases.

That historical 1.2 margin was measured on those tests' seeded inputs, one
driver release (2.0.353) and two GPUs whose shader compilers (LLPC on the RX
7900 XTX, AMD's proprietary compiler on the integrated GPU) agreed to the
printed digit; nothing was measured in those units under RADV or on Intel. Each
historical test was seen to fail on this device, with the kernel changed and
then restored. The first and third rows ran at the bound of 2 (with the first
form of the fix), and the bound columns there are its counts; the second row ran
at 1.2 on the shipped Kahan form:

| Kernel change                                         | Direct test                                              | Split-K test                                                             | Reduce's host-sum test             |
| ----------------------------------------------------- | -------------------------------------------------------- | ------------------------------------------------------------------------ | ---------------------------------- |
| the tile as contributed (one running sum)             | fails: 18 of 18 cases above the GEMV, 18 above the bound | fails: 18 of 18 above the GEMV, 10 above the bound                       | not run                            |
| partials of 32, compensation dropped (carry set to 0) | fails: 18 of 18 above the GEMV, 14 above the bound       | fails: 10 of 18: 8 above the GEMV, 2 others above the bound only         | not run                            |
| `splitk_reduce_kahan` with its compensation set to 0  | passes (the direct tile has no reduce)                   | fails: 4 of 18 above the GEMV, none above the bound (its worst is 1.013) | fails: 1523 of 4096 outputs differ |

The tile as contributed measures 3.9 to 12.3 in the same units on the direct
cases (Q4_0, `k` = 6912: 8.67e-6, RADV's figure to the digit) and 1.07 to 4.83
on the split-K ones, so the bound alone fails it on every direct case, and on 10
of the 18 split-K cases at 2 or 16 of them at 1.2 (counted from those printed
figures, not run at 1.2); the rest it fails through the GEMV comparison.

A throwaway probe (deleted, like the RADV one) compared the fixed tile's output,
in its first form (`precise` over the whole kernel), on this driver with a host
emulation of its sum (`f32::mul_add` partials of 32 over `dequant_block`'s
weights, Kahan-added, and the compensated plane sum for split-K), on the tests'
synthetic weights: bit-identical on all 30 cases (three formats, both widths;
`k` = 6912 and 1024 direct, 1024 at 2 and 4 slices, 8192 at 8), every output of
each. With each of the three changes above applied the same probe reported
differing outputs (under the reduce change only on the split-K cases at 4 and 8
slices), so it could have failed. So this driver fuses the tile's `fma()` and,
with contraction forbidden, decodes these weights as the host does. The probe
did not run on the shipped form, nor on the RX 7900 XTX (whose `nc_gemm_parity`
figures match to every printed digit). That is two AMD drivers on one GPU
family; no other vendor's driver was run.

**Model figures, before and after.** The gate with `INFR_NO_COOPMAT=1`, worst KL
/ largest per-phase mean KL of the `gpu-float` run over each model's prompts and
phases (FloatNoCoopmat matches it on gemma-3; the `-ub32` and `-static` runs are
left out), both GPUs under RADV on Linux (Mesa version not recorded),
2026-11-26:

| Device      | Model         | per-row GEMV    | tile as contributed | tile, fixed     |
| ----------- | ------------- | --------------- | ------------------- | --------------- |
| RX 7900 XTX | gemma-3-1b    | 7.1e-4 / 3.5e-5 | 1.7e-3 / 7.9e-5     | 1.5e-4 / 7.4e-6 |
| RX 7900 XTX | Qwen3-0.6B    | 1.3e-5 / 1.2e-6 | 1.0e-5 / 1.2e-6     | 1.4e-5 / 1.3e-6 |
| RX 7900 XTX | Qwen3.5-0.8B  | 3.6e-7 / 3.6e-8 | 4.7e-7 / 3.9e-8     | 3.9e-7 / 3.7e-8 |
| RX 7900 XTX | LFM3 Q4       | 2.4e-6 / 1.3e-6 | 1.3e-6 / 3.6e-7     | 2.6e-6 / 1.5e-6 |
| RX 7900 XTX | ERNIE-0.3B Q4 | 2.2e-5 / 1.8e-6 | 1.5e-5 / 1.9e-6     | 1.5e-5 / 1.8e-6 |
| Ryzen iGPU  | gemma-3-1b    | 7.1e-4 / 3.5e-5 | 2.7e-3 / 1.2e-4     | 3.4e-4 / 1.6e-5 |
| Ryzen iGPU  | Qwen3-0.6B    | 1.1e-5 / 1.1e-6 | 1.1e-5 / 1.4e-6     | 1.7e-5 / 1.9e-6 |
| Ryzen iGPU  | Qwen3.5-0.8B  | 3.8e-7 / 3.9e-8 | 3.6e-7 / 3.6e-8     | 4.1e-7 / 3.3e-8 |
| Ryzen iGPU  | LFM3 Q4       | 2.4e-6 / 1.3e-6 | 2.0e-6 / 3.2e-7     | 2.4e-6 / 1.4e-6 |
| Ryzen iGPU  | ERNIE-0.3B Q4 | 2.2e-5 / 1.9e-6 | 1.6e-5 / 2.1e-6     | 2.1e-5 / 1.9e-6 |

Under RADV, the Kahan form passed gemma-3's FloatNoCoopmat row (1.8e-3) with
margin on both GPUs and sat closer than the GEMV; under the AMD Windows driver
it passed on both but sat closer than the GEMV only on the integrated GPU (next
table). On the other models every figure moves at the 1e-8 to 1e-5 level, in
either direction from phase to phase, far inside their rows; there the
per-Linear table above, not the gate, says which kernel is closer. LFM3 Q4's
worst is one first-token position (prompt 1) that the GEMV puts at the same
2.4e-6. With the parameter on, gemma-3's Int8 row still fails as described in
"Mixing f32 and int8 prefill Linears", and further out than before (0.74 to 1.19
on the RX 7900 XTX, 0.67 to 1.22 on the integrated GPU), so the parameter stays
off by default.

**The same figures under the AMD Windows driver, 2026-11-27** (Windows 11,
reference cache on; `Vulkan0` the RX 7900 XTX, `Vulkan1` the Ryzen integrated
GPU, "AMD Radeon(TM) Graphics"; AMD proprietary driver 2.0.353, the `driverInfo`
of each GPU as given above; the table above is RADV's, on Linux). Every
`gpu_seam_tolerance_*` test, on each device. The GEMV column is the gate with
`gemm.kq_fma` at its default (on the RX 7900 XTX with `INFR_NO_COOPMAT=1`, so
that the float runs take the GEMV rather than the cooperative-matrix GEMM), the
fixed column `INFR_TUNE=gemm.kq_fma=true INFR_NO_COOPMAT=1`. The integrated GPU
has no cooperative-matrix tier under this driver (gemma-3's Float and
FloatNoCoopmat runs give the same figures in every run there, and the whole gate
with the parameter on and `INFR_NO_COOPMAT` unset fails and passes the same
tests with the same failure text), so its default run is the comparison. The
middle column is two runs of gemma-3 alone: on the integrated GPU with the
tile's shader put back to the contributed one, and on the RX 7900 XTX from
`main` at `2813f6e4` (which has the contributed tile) with
`INFR_TUNE=gemm.kq_fma=true INFR_NO_COOPMAT=1`:

| Device      | Model         | per-row GEMV    | tile as contributed | tile, fixed     |
| ----------- | ------------- | --------------- | ------------------- | --------------- |
| RX 7900 XTX | gemma-3-1b    | 3.0e-4 / 1.4e-5 | 1.7e-3 / 7.8e-5     | 4.8e-4 / 2.3e-5 |
| RX 7900 XTX | Qwen3-0.6B    | 9.8e-6 / 8.3e-7 | not run             | 1.9e-5 / 2.0e-6 |
| RX 7900 XTX | Qwen3.5-0.8B  | 4.4e-7 / 4.4e-8 | not run             | 4.6e-7 / 3.8e-8 |
| RX 7900 XTX | LFM3 Q4       | 2.4e-6 / 1.4e-6 | not run             | 2.4e-6 / 1.4e-6 |
| RX 7900 XTX | ERNIE-0.3B Q4 | 1.4e-5 / 1.7e-6 | not run             | 1.2e-5 / 1.9e-6 |
| Ryzen iGPU  | gemma-3-1b    | 1.6e-3 / 7.7e-5 | 2.6e-3 / 1.2e-4     | 7.8e-4 / 3.7e-5 |
| Ryzen iGPU  | Qwen3-0.6B    | 1.2e-5 / 1.1e-6 | not run             | 1.2e-5 / 1.8e-6 |
| Ryzen iGPU  | Qwen3.5-0.8B  | 4.4e-7 / 3.5e-8 | not run             | 4.6e-7 / 3.8e-8 |
| Ryzen iGPU  | LFM3 Q4       | 2.6e-6 / 1.4e-6 | not run             | 2.4e-6 / 1.4e-6 |
| Ryzen iGPU  | ERNIE-0.3B Q4 | 1.9e-5 / 2.2e-6 | not run             | 1.9e-5 / 2.0e-6 |

These do not repeat RADV's picture. On the integrated GPU the order is RADV's at
about twice its values for the GEMV and the fixed tile, while the tile as
contributed is where RADV put it (2.58e-3 here, 2.65e-3 there) and fails the
FloatNoCoopmat row, the fixed tile passes at 7.8e-4 (RADV: 3.4e-4), closer than
the GEMV, and the GEMV itself is at 1.6e-3 (RADV: 7.1e-4), 0.2e-3 inside the
row's 1.8e-3. On the RX 7900 XTX the tile as contributed is where RADV put it
too (1.67e-3 here, 1.74e-3 there), just inside the row, and the fix takes it to
4.8e-4; but the GEMV measures 3.0e-4, so there the fixed tile is further from
the reference than the GEMV on gemma-3, where RADV has it at 1.5e-4 against
7.1e-4. Both are well inside the row. All of gemma-3's figures are at prompt 1,
prefill, position 13. (The contributed run on the RX 7900 XTX failed only its
Int8 rows, worst prefill KL 1.13 at position 13 of prompt 1, the parameter's
known failure; its greedy checks passed.) Per op, on the same card and driver,
the fixed tile is closer than the GEMV on every case of the `nc_gemm_parity`
accuracy tests (next paragraph), so the gate's distance and the per-op error
disagree about the order on that device; which other kernel accounts for it was
not looked into, and "closer than the GEMV" is a statement about RADV and about
this integrated GPU, not about the tile everywhere.

The `nc_gemm_parity` accuracy tests on the RX 7900 XTX under this driver give
the integrated GPU's figures above: the tile's errors are the same to every
printed digit in all 36 cases, and the GEMV's differ in the third digit (Q4_0,
`k` = 6912: 4.31e-7 against 4.32e-7), so the ranges are the same on both and the
thinnest margins nearly so (direct 11 % on each; split-K 6.6 % on the integrated
GPU and 6.7 % on the RX 7900 XTX, whose GEMV gives 0.989 there against 0.988).
The split-K, reduce and `kq_fma` tests of the `infr-vulkan` lib pass on both.

What passed and what did not, under this driver, of the 14 `gpu_seam_tolerance`
tests:

| Run                                            | RX 7900 XTX                                               | Ryzen iGPU                                    |
| ---------------------------------------------- | --------------------------------------------------------- | --------------------------------------------- |
| defaults                                       | 13 pass; the routed-expert one fails                      | 13 pass; gemma-3 fails its float greedy check |
| `INFR_NO_COOPMAT=1`                            | 13 of 13 (routed-expert one not run)                      | not run (no tier to mask)                     |
| `INFR_TUNE=gemm.kq_fma=true`                   | 13 pass; the routed-expert one fails                      | 13 pass; gemma-3 fails                        |
| `INFR_TUNE=gemm.kq_fma=true INFR_NO_COOPMAT=1` | 12 of 13 (routed-expert one not run): gemma-3's Int8 rows | 12 of 13 (routed-expert one not run): gemma-3 |

With the parameter on and no cooperative-matrix tier, gemma-3's Int8 rows fail
on both devices as on RADV (worst prefill KL 1.30 at position 13 of prompt 1 on
each, over 0.52), which is why the default stays off; with the tier present on
the RX 7900 XTX the Int8 runs do not take the tile and the test passes. On the
integrated GPU gemma-3 also fails the greedy check of its `gpu-float` run in
every run, the default one included, and `main` fails that identically without
this change (since fixed: on 2026-12-08 the default float greedy check passes
there, 105 of 105, on 5d61ac4a and on f9e1a0d3; the commit that fixed it was not
identified); with the parameter on the `gpu` run's greedy check fails too (not
re-run since). The routed-expert test
(`gpu_seam_tolerance_moe_decode_float_reaches_moe_models_only`) fails on the RX
7900 XTX at the defaults, on `main` the same way, and with the parameter on the
same way again ([`ernie-moe-float-bits`](../backlog/ernie-moe-float-bits.md));
it passes on the integrated GPU, with the parameter on too. No teacher-forced
float row fails in any run with the fixed tile, on either device.

**Not verified:** the tile as contributed on any model but gemma-3 under the
Windows driver; the routed-expert test with the parameter on and
`INFR_COOPMAT=0`, and with `INFR_COOPMAT=0` alone; a model of 3B or more with
the parameter on (the gate has none that takes the tile); another vendor's
driver; and speed, on any device: no figure exists for the fixed tile, and a
quiet-window A/B is owed before the parameter is recommended for speed.

## What int8 prefill activations cost

Recorded 2026-11-15, when the int8 cooperative-matrix K-quant prefill GEMM was
measured on the RX 7900 XTX against infr's CPU reference, with llama.cpp
alongside:

The int8 coopmat K-quant prefill GEMM (`gemm_i8cm_kq`, in `CHANGELOG.md`)
quantizes activations to int8 per 32-element block, as llama.cpp's Vulkan
backend does on the same card, where the f16 coopmat GEMM rounded them to f16.
Measured on the RX 7900 XTX with `int8_prefill_accuracy`
(`crates/infr-llama/tests/`, ignored, a measurement): 6 windows of 512 tokens of
wikitext-2 `wiki.test.raw`, the second half of each scored (1530 positions),
every backend against infr's CPU reference (`kernels.cpu.reference`, f32
activations), on the exact tokens `llama-perplexity -c 512 --chunks 6` used
(llama.cpp `5676dfbe0`):

| Qwen3-1.7B Q4_K_M | KLD mean | KLD max |  top-1 |     PPL | cos mean |  cos min | max abs Δlogit |
| ----------------- | -------: | ------: | -----: | ------: | -------: | -------: | -------------: |
| infr CPU ref      |        0 |       0 |      1 | 16.3087 |        1 |        1 |              0 |
| infr int8 off     | 0.000003 | 0.00013 | 0.9987 | 16.3126 | 0.999999 | 0.999752 |         0.4452 |
| infr int8 on      | 0.001722 | 0.09546 | 0.9765 | 16.3407 | 0.999644 | 0.955304 |         6.5250 |
| llama.cpp Vulkan  | 0.001792 | 0.26817 | 0.9824 | 16.2741 |          |          |                |
| llama.cpp CPU     | 0.008603 | 0.28568 | 0.9529 | 16.2613 |          |          |                |
| _as dumped:_      |          |         |        |         |          |          |                |
| infr CPU ref      | -0.00024 | 0.00004 |      1 |         |          |          |                |
| infr int8 off     | -0.00024 | 0.00011 | 0.9987 |         |          |          |                |
| infr int8 on      | 0.001479 | 0.09518 | 0.9765 |         |          |          |                |

| SmolLM3-3B Q4_K_M | KLD mean | KLD max |  top-1 |    PPL | cos mean |  cos min | max abs Δlogit |
| ----------------- | -------: | ------: | -----: | -----: | -------: | -------: | -------------: |
| infr CPU ref      |        0 |       0 |      1 | 8.2465 |        1 |        1 |              0 |
| infr int8 off     | 0.000002 | 0.00008 | 0.9987 | 8.2475 | 1.000000 | 0.999988 |         0.1723 |
| infr int8 on      | 0.000730 | 0.01062 | 0.9863 | 8.2575 | 0.999871 | 0.993740 |         1.7175 |
| llama.cpp Vulkan  | 0.000328 | 0.01412 | 0.9863 | 8.2638 |          |          |                |
| llama.cpp CPU     | 0.002466 | 0.04499 | 0.9739 | 8.2610 |          |          |                |
| _as dumped:_      |          |         |        |        |          |          |                |
| infr CPU ref      | -0.00039 | 0.00001 |      1 |        |          |          |                |
| infr int8 off     | -0.00039 | 0.00001 | 0.9987 |        |          |          |                |
| infr int8 on      | 0.000335 | 0.01035 | 0.9863 |        |          |          |                |

llama.cpp's rows come from its `--kl-divergence-base` dumps, which keep each
row's log-probabilities only down to 16 nats below the top, so they carry no
logit cosine, and their PPL is llama.cpp's own `Final estimate` (a perplexity
read back from the clamped dump is biased low); its CPU backend quantizes
activations too (`q8_K`), hence its larger KLD.

**Scored here as the candidate against infr's reference, a dump's clamp biases
KLD low too, so llama.cpp's KLD only compares with the "as dumped" rows.** Every
token below the floor reads back at the floor, above its true log-probability
(the dumped row no longer sums to one), and the reference's mass down there
enters the sum with a negative sign. This is a property of how this test scores
a dump, not of llama.cpp's own `--kl-divergence` run, where the dump is the base
and terms below the floor are dropped. The test now also scores infr's logits
put through the dump's own encoding (`as_dumped`, the encoding
`perplexity.cpp`'s `log_softmax` writes): the reference against its own dump is
the bias alone, -0.00024 on Qwen3-1.7B and -0.00039 on SmolLM3-3B, which has
more tail mass below the floor. On that common footing infr's int8 prefill is
closer to the f32 reference than llama.cpp's Vulkan backend on Qwen3-1.7B (KLD
0.001479 against 0.001792) and level with it on SmolLM3-3B (0.000335 against
0.000328, and llama.cpp's row also carries its f16 KV cache and flash
attention). The "SmolLM3's KLD is twice llama.cpp's" reading of the raw rows
(0.00073 against 0.00033) was this bias, not the kernel. Per a reading of
llama.cpp `5676dfbe0`, not a measurement, the two kernels do the same thing: it
quantizes activations for every Q4_K and Q6_K matmul in both files, lm_head
included (`ggml_vk_mul_mat_q_f16`: `can_quantize_y` with no size or type
exception beyond `GGML_PREC_*` source precision, which these files do not set);
`quantize_q8_1.comp` is infr's `quant_q8` (32-element blocks, d = amax/127
rounded to f16 after quantizing with the f32 d, round to nearest, f16 Σd·q);
`mul_mmq_cm1.comp` scales each block's int32 dot in f32 with the same d·sc /
dmin·m terms and f32 accumulators. Nothing was changed in the kernel. Top-1 is
unaffected by the clamp (the top token is never clamped), and there infr trails
llama.cpp on Qwen3-1.7B, 0.9765 against 0.9824, and ties on SmolLM3-3B; not
looked into, and small next to the KLD ordering.

Against the f16 path, top-1 agreement with the reference falls from 0.9987 to
0.9765 / 0.9863 and perplexity rises by 0.17% / 0.12% (16.3126 to 16.3407,
8.2475 to 8.2575).

**Greedy continuations** (64 tokens after the first 256 tokens of each window,
the same decode GEMV either way; leading tokens shared, re-tokenized from text):
Qwen3-1.7B on/off 64, 12, 24, 10, 33, 33 (off against the CPU reference 20, 22,
56, 64, 45, 52); SmolLM3-3B on/off 8, 29, 64, 64, 13, 46 (off against the
reference 8, 7, 64, 25, 64, 50). Continuations split at near ties within a few
dozen tokens whichever prefill runs, the f16 path included; neither prefill
tracks the reference's greedy text better on these prompts.

**Tests that score it:** `gpu_seam_int8_prefill_tracks_cpu` (Qwen3-0.6B, f16 KV,
default path) holds the shipped prefill's logit cosine against the CPU reference
to 0.995 (measured 0.9984) and fails if the int8 GEMM did not run;
`gpu_seam_kv_formats_track_cpu` pins `gemm_i8cm_kq.enabled = false` so its
floors score the cache format alone (with the int8 GEMM its turbo2 case measured
0.9213 against a 0.93 floor). `seam_op_parity`'s
`kquant_linear_*_within_int8_bound` hold each K-quant Linear to a worst-case
bound of the activation quantization (worst observed 0.087-0.205 of it), and
`i8cm_kq_matches_its_decomposition` holds the kernel to its own decomposition.

## The greedy check

A forced run never replays one recording at advancing positions and never chains
several decode steps into one submit ("The comparison"). Until 2026-11-23 those
two paths, the production greedy decode, were held by exact hashes of generated
text and exact-token comparisons with the CPU, which a legitimate change of a
decode kernel's arithmetic breaks: `gpu_seam_golden_qwen3` failed for
`attn_split.decode_min_chunk` at 16 and for `gemv.kq_fma`, both inside the
tolerance (`docs/kernel-tuning.md`, "`attn_split.decode_min_chunk` and
`gemv.kq_fma`, forced"), and under RADV it failed on the integrated GPU as
blessed. Every `gate()` case now runs this instead
(`infr_llama::tolerance::greedy`, `crates/infr-llama/src/tolerance/greedy.rs`),
in each of its configurations that holds a set of decode kernels of its own
(`GREEDY_CONFIGS`: the shipped kernels, the int8-free ones, the q8 KV cache's).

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

  This rule binds on every card, switched ones included: it is a rule on chosen
  tokens with no counterpart in the shadow gate. Its margin still comes from the
  `TABLE` row, so it needs a home of its own before `TABLE` can be deleted
  ([`shadow-gate-switch-over`](../backlog/shadow-gate-switch-over.md)).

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

## Placement and the prefill chunk

Recorded 2026-11-26, when a streamed, spilled session on the RX 7900 XTX decoded
other tokens than a resident one; it is not a defect:

**What was seen.** SmolLM3-3B Q4_K_M on the RX 7900 XTX (`INFR_DEV=Vulkan0`),
`infr run --temp 0` with two chat turns piped on stdin, resident against
`INFR_VRAM_LIMIT=4g INFR_KV_OVERFLOW=1 --ctx 32768` (weights streamed, 70 to 72
of the 72 KV buffers in system RAM): the replies differ in places. A first
reading said the first turn was identical and the second differed; that was the
one prompt. Four other conversations all diverged within the FIRST reply (at
reply tokens 33 to 95), so nothing is specific to the second turn, the prefix
reuse or the re-prefill at an offset.

**The one factor.** Each variable alone, with every decode row's logits dumped
and compared bit for bit against the resident default (both turns):

| run                                                      | logits vs resident        |
| -------------------------------------------------------- | ------------------------- |
| `--ctx 32768`, resident                                  | bit-identical             |
| KV spilled (`INFR_KV_OVERFLOW_VRAM_MB=64`), weights res. | bit-identical             |
| weights streamed (`INFR_CACHE=1g`), KV resident, 1024    | bit-identical             |
| `INFR_UBATCH=128`, everything resident                   | differs from turn one on  |
| streamed + spilled (the reported placement)              | = `INFR_UBATCH=128`, bits |

The streamed placement settles on a 128-row prefill chunk (`vulkan_moe_binder`'s
sweep down `seam::ubatch_candidates` / `DENSE_UBATCH_LADDER`; the log says
`chunk=128`), where resident keeps 1024. With 1024 a 256-token chat prompt is
one chunk; with 128 it is three, and the later chunks attend to cached rows
through the split-KV attention (`attn_partial_bda` + `attn_combine`,
`attn_flash_warp` + `attn_flash_combine`) instead of `attn_kv_bda`, and run
their GEMMs at another `m`. Reduction order differs, so the KV rows the prompt
writes differ in the last bits, and every later row (turn two included) reads
them. Streaming and the spill themselves change nothing: same chunk, same bits,
which is what `spilled_kv_gives_the_logits_of_a_resident_one` claims, here
confirmed on a 3B model across two chat turns.

**Against the CPU reference** (`SeamModel::forced_logits` with
`ForcedOn::CpuReference`, prefill head on every row, along the conversation's
own tokens up to the flip): both placements are equally close. Per-row KL from
the reference, means over the reply up to the flip, resident / chunk 128:
2.44e-4 / 2.45e-4, 1.49e-4 / 2.10e-4, 3.06e-4 / 2.79e-4; max abs logit
difference about 0.4 on both. Resident and chunk 128 differ from each other by
max abs 0.3 to 0.5 and KL 3e-4 to 1.5e-3 at the flip. Every flip is a near tie
in the reference: top-2 margins 0.065, 0.059 and 0.0023 logits. Which placement
picked the reference's token there varies (chunk 128 on two, resident on one).

**Why it is not a defect.** GPU kernels are not chunk-height invariant by design
(only the CPU backend is, `internals/math.md`), and the chunked prefill is
already held to the reference by the tolerance gate's `SMALL_UBATCH` runs.
Neither placement is further from the reference than the other. If greedy output
that does not depend on the chunk height is ever wanted, that is a feature
(chunk-invariant GPU prefill), not a fix to the streaming or spill paths.

**Not verified:** other models and devices, and prompts of more than a few
hundred tokens (more chunks). Streamed weights with a resident cache at chunk
128 was not run on its own: every memory limit small enough to stream refused a
resident cache on that desktop, so streaming was forced with `INFR_CACHE=1g` at
the default chunk.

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
  1e-5 for 1e-6); (f) one layer's attention residual add is not emitted, which
  changes the graph (`Bug::changes_graph`: the clean model's emulated run cannot
  build it, so the emulated gate must refuse it); (l) every full-attention
  layer's causal mask is narrowed to a sliding window
  (`Planted::FullAttentionWindow`), which only a prompt longer than the window
  can show, so it is demonstrated against the deep case alone ("At depth"). (a)
  and (b) depend on the position a graph was built at, so their graphs opt out
  of the replayed decode (`Graph::no_decode_replay`) and every decode step runs
  the static path at its own position; the others reach the replayed decode too.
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
  `exp_probs_b.bias` zeroed
  ([`moe-port-token-test`](../backlog/moe-port-token-test.md)'s case). On the
  synthetic MoE, (d) scales one layer's routed down bank (`ffn_down_exps`) and
  (e) swaps every layer's routed gate and up banks.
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
  weight, for the greedy check ("The greedy check"); a forced run executes each
  recording once and cannot carry them. (j) Every execution of a recording after
  its first within a generation is fed the token before the one it should be
  (`Planted::ReplayFeedsStaleToken`: a replayed step's token, and the first
  token of every chained submit after the first). (k) A generation that executed
  its recording more than once leaves the first layer's V row of the last
  position it wrote with every sign flipped (`Planted::ReplayRewritesLastRow`):
  no sampled token changes, only what is left in the KV cache.

**What each test asserts.** A clean control runs first, twice: it must pass the
gate, and its two runs must agree bit for bit. Every planted run must then
differ from the clean run in the decode part of every prompt and configuration:
its decode rows, and on a routed-expert model the experts its own routers
selected at those positions (the bug reached decode). Where the gate must catch
the bug, the run must fail it with a failure that names a metric, a non-finite
logit or the routing at a prompt. A refused emulation is none of these
(`catch::catches`): nothing compared the run, so the demonstration fails and
says so. The exception is a bug that changes the graph, (f): dropping the
residual add changes the op list and so the graph's identity
(`precision::graph_id`), which the clean model's emulated run does not build. On
a run whose row does not bind (`RunOutcome::row_binds`, a switched card) the
refusal fails the gate and is the expected outcome, printed `verdict=refused`;
should such a run not be refused, a comparison must catch it like any other
(`catch::Catch::judge`). Where a miss is on record ((c), (d) and (d1) in Int8
and in gemma-3's Float smoke row, (d1) in every other row, (d) in the synthetic
MoE's), the ratio is printed and nothing more is asserted, so a tighter table
later cannot break the test. One miss is exact, (u) in GLM's Float row (that
class alone): a run that catches it fails too, so that the record is removed
once it is stale. Each bug and run prints a `PLANTED` line with its verdict and
its worst ratio over the steady phases (from position 2 on).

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
against its rows as re-set that day (`gpu_planted_gemma3`; "The table" below has
the rows). Cells as above, `Vulkan0` / `Vulkan1`. Its three classes are the
shipped kernels (Int8, a smoke row), the int8-free ones (Float, a smoke row of
the cooperative-matrix f16 prefill path; the integrated GPU has no such tier and
runs the f32-operand kernels here too) and the int8-free ones with the tier off
(FloatNoCoopmat, the fine row). The last column is the bug's own size: the
planted copy on the CPU reference against the clean copy's CPU reference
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
([plan 23](../plan/23-tolerance-by-data-type.md), S9), such a small error may
become visible in the Float row too.

**The synthetic MoE**, against its own row (`synthetic-moe`, set the same day
from forced-routing runs; "The table" has it), measured the same day on the same
machine and drivers (`planted_bugs_fail_the_gate_on_the_cpu` and
`gpu_planted_router_bias`, configuration `gpu`). The model takes no batched
prefill, so only its decode rows are scored on logits; its routing is compared
at every position. Cells are the worst steady KL over its bound (mean KL in
brackets), CPU reference / `Vulkan0` / `Vulkan1`:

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
  is [`moe-port-token-test`](../backlog/moe-port-token-test.md)'s case as a
  planted weight bug; a backend whose selection kernel ignored the bias would
  show the same way, since the readback runs that kernel.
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
state they are given ("MoE routing, int8 against float" below traces it): on the
integrated GPU a selection differs at a margin of 3.2e-2, twice a uniform share,
so a routing near tie set from the int8 runs of this model would hold almost
nothing. What its rows should be is open
([`tolerance-gate-blind-spots`](../backlog/tolerance-gate-blind-spots.md)). The
whole measurement took 64 s on `Vulkan0` and 343 s on `Vulkan1`.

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
  `i8cm_kq_matches_its_decomposition`, "What int8 prefill activations cost").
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

## The table

`TABLE` has one row per (model, class) the tests run, each with a `steady` and a
`first` bound (on a switched card they bind nothing, "Two gate modes"); its doc
comment carries the provenance and the margins: KL max and mean times 2, the
cosine's distance from 1 times 2, the logit deviation times 1.5, the rank at
twice the worst plus one, the near-tie margin at 1.5 times the widest legitimate
top-1 miss (at least 0.25 nats in Float, 1 nat in Int8 and KvQ8), each from the
worst legitimate value over every device and configuration measured. A
routed-expert model's row is set from runs forced along the reference's routing,
and carries a routing near tie (`Entry::route_near_tie`) at 1.5 times the widest
reference margin at which a legitimate run's own router selected other experts.
The worst legitimate KL of a row (from position 2 on) moves a long way between
the paths measured — the RX 7900 XTX native, its wave64 path, its generic tuning
(rows off) and the integrated GPU: within about 4x for most rows, but 9x to 22x
for gemma-3's Float and Int8 rows and LFM3's Float and Int8 rows, and 83x for
Qwen3.5's Float row (whose integrated-GPU figure scores one prefill row per
chunk); across the four setups measured 2026-11-29, Qwen3-1.7B's Int8 row
spreads 9.3x (the 7900 XTX without coopmat against the Intel iGPU) and its Float
row about 7x. A row's bound is its worst path's, so it is loose for the paths
far below that. The margin of 2 on top is headroom for a device or driver not
measured here, kept small because the planted bugs sit only 3 to 4.5 times above
the Float tolerance (6.4x on KL and 9.2x on mean KL above the legitimate worst).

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
reads the CPU reference from a cache, "The reference cache" further down), and
the command `infr tune check` ("The command" further down). The test support
code (`tests/support/forced.rs`) keeps what only tests need: opening a case by
key or from a synthetic or planted file, the measurement, the watchdog and the
skips.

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

A skip is not a failure: a test that skipped a case still passes, so **a pass
covers the scored cases only**, on a switched card as on any other. When a
`gpu_seam_tolerance_*` or `gpu_deep_tolerance_*` test ends, also by a later
case's panic, it prints one line per case it did not score:

```text
NOT SCORED: <case> on <device>: <why>
```

The line names the device where the device is the reason, and leaves it out
otherwise: a model that is not downloaded, no Vulkan device, a run YaRN leaves
out, or a case judged only beside another that was skipped. Look for them before
calling a card's gate green. The pipe hides the run's own exit status, so read
the test summary too:

```text
INFR_DEV=Vulkan0 cargo nextest run -p infr-llama --release --test gpu_tolerance \
  --run-ignored all --test-threads 1 --no-capture -E 'test(gpu_seam_tolerance)' 2>&1 \
  | grep -E 'NOT SCORED: |Summary|FAIL'
```

Keep `--no-capture`: without it nextest hides what a passing test printed. A
watchdog stop or a crashed process prints no such line, and fails the test.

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

Under an opt-in YaRN rope such a case is refused ("Under YaRN"). The gate's
watchdog (`forced::watchdog`) excuses CPU reference time as each reference run
finishes.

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

A skip for an optional model prints
`skip: <test>: optional model <repo>/<file> is missing`. Some tests that did not
run at all print `skip: NOT RUN <test>: <reason>`, so search a log for `skip`,
not for `NOT RUN`. nextest hides a passing test's output, so a run needs
`--success-output immediate` or `--no-capture` for these lines to be seen.

Some tests take their model from a variable that has no default, and skip
without it whatever `INFR_TEST_REQUIRE_MODELS` says: the llama.cpp dump
comparisons (`INFR_LLAMA_DUMP_MODEL`, `cpu_backend/llama_dump.rs`),
`int8_prefill_accuracy_against_the_cpu_reference` (`INFR_ACC_MODEL`) and
`infr-gguf`'s `real_model_if_path_set` (`INFR_TEST_GGUF`), which prints no line.
The EXL3 tests of `infr-gguf`, and the DeepSeek V1 and V2-Lite tests
(`INFR_TEST_DEEPSEEK`, `INFR_TEST_DEEPSEEK2`;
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
device before a slice lands. Its filter was kept in the scripts of whoever ran
it; it is written here so that a new GPU test is either selected by it or added
to it. The work bound's tests are an example: `binary(work_split_parity)` is
named, and the two ignored lib tests
(`attention_prefill_nc_fa_cut_is_bit_identical` and
`a_failed_one_shot_names_the_forward_segments_before_it`) come in through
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
    | binary(kq_fma_gemv) | binary(nc_gemm_parity) | test(linear_f32)))
  | test(gpu_seam) | test(gpu_synthetic) | test(gpu_prefill) | test(lfm3)
  | test(qwen35) | test(gemma) | test(paged) | test(deepseek) | test(dsv4)
  | test(mtp_head_cpu_vulkan_parity)
  | test(max_vram_tests))
  & not test(qwen3_14b) & not binary(gemm_bench)
  & not test(/_bw$/)
  & not test(gpu_deep_tolerance)'
```

The last line keeps the deep-context tests out ("At depth" below): `test(gemma)`
and `test(qwen35)` would select them, and each runs a prefill thousands of
tokens deep per configuration.

The second line of `infr-vulkan` binaries came with the kernels of PRs 105 to
107 (2026-11-22): the float decode GEMVs' streamed parity, decode split-K
attention against a host reference (its builds are scored in `kind(lib)`), the
fp32 K-quant GEMVs with the tuning parameter that selects them, and
`small_m_bench`'s two f32 GEMV parity tests by name. The last line keeps the
micro-benches that share those binaries out. The logits tail's binary
(`logits_tail`) left the filter on 2026-12-09: its two checks moved to the
per-kernel harness (the `softcap` and `argmax` families of `kernel_precision`,
which `kind(lib)` selects), and what is left of it is its timing bench.
`binary(nc_gemm_parity)` was added on 2026-11-27 for the prefill GEMM tiles'
parity and determinism tests (the pre-plan-23 Kahan-enforcement tests
`nc_kq_fma_gemm_is_as_accurate_as_the_gemv` and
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
own. `infr-vulkan`'s bench and probe binaries stay out on purpose: some of them
have lost the device on the integrated GPU.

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

- `the_emulated_min_term_follows_the_gpu_kernels`, on a card whose decode runs
  no int8 kernel (it takes `gemv.kq_warp` or `gemv.kq_fma`):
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
order-floor verdict on deep cases (a switched card runs it without being asked;
"At depth" below). `INFR_TOL_OWN_ROUTING=1` leaves the Vulkan runs on their own
routers' selections, the comparison as it was before the routing was forced: a
distance that goes away without it was a routing difference, one that stays is
arithmetic. One configuration is for diagnosis only (`DIAGNOSIS_CONFIGS`): no
gate scores it, and `measure_gpu_tolerance` runs it only when `INFR_TOL_ONLY`
names it. `gpu-no-dp4a-kq` is the shipped configuration without the dp4a K-quant
prefill GEMM. Every diagnosis configuration splits the int8 kernels, so each
turns int8 on (`forced::int8_on`: the `kernels.vulkan.i8_dot` mask set in code
over any config layer that turns it off, and `gemm.mmq`, `mmv_mrow.enabled`,
`moe.int8_experts` and `mmv_decode.enabled` pinned on), though the route masks
(`kernels.vulkan.mrow`, `.mmv`) still apply and a device's fp32 decode GEMV
(`gemv.kq_fma`) still decides its decode route: where the environment or a
user's tuning turns them off, they score the int8 kernels a run with that
setting does not take. The three `gpu-float-nocoopmat*` configurations (the
Float ones with the whole cooperative-matrix tier off) were diagnosis too until
2026-11-23; they are gated now, for gemma-3, and a default measurement runs them
for every model.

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

## The reference cache

The CPU reference is the same for every GPU, configuration and tuning mode of
one commit, so the gate keeps it on disk and computes it once per build rather
than once per run. The cache is `infr_llama::tolerance::oracle`; the gate reads
it through `gate::check_cached` in one step, whose reference is built by
`Reference::cached`, and through the calls of each step when split ("In three
steps"). Only the `gpu_seam_tolerance_*` cases that call `steps::gate`, the
`gpu_deep_tolerance_*` cases that call `steps::gate_deep`, and
`measure_gpu_tolerance` (`steps::measure`) go through it.

`INFR_TOL_REFCACHE` picks what it does, read by the test support only (the
library takes an opened cache and reads no environment):

| Value     | What a lookup does                                                                                                                                                                                                                                                                                                                                                                       |
| --------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `on`      | The default. Serve a stored entry, compute and store a missing one. The shortest prompt among a case's served greedy runs is recomputed and compared bit for bit (the canary); a case with none served recomputes the first other run served. Emulated entries carry a separate canary of their own: the first served emulated run of a case is recomputed and compared bit for bit too. |
| `verify`  | Always compute; fail on a stored entry that differs bit for bit, naming it, or that is sealed and does not decode, naming it and the reason; store a missing one.                                                                                                                                                                                                                        |
| `refresh` | Always compute and store; never read.                                                                                                                                                                                                                                                                                                                                                    |
| `off`     | No cache: the reference is computed, as before the cache existed.                                                                                                                                                                                                                                                                                                                        |
| `clear`   | Remove everything the cache owns, then run as `off`.                                                                                                                                                                                                                                                                                                                                     |

To check that two machines compute the same references,
`python3 scripts/refcache-payload-hashes.py list --name NAME --out FILE` on each
lists a generation's entries by a hash of their key without the `machine` line
and a hash of their payload, and `compare --greedy A B` asks every one of the
reference's own greedy runs, which no card has a part in, to be in both lists,
and fails on any key with two payloads (`--help` says what the other entries are
worth). Its test is
`python3 -B -m unittest scripts/refcache_payload_hashes_test.py`, which CI does
not run.

The library has one mode more, `Mode::Stored`, which no value here selects: it
serves stored entries only, without the canary, and fails where there is no
usable one.

It is off whenever `CI` is set. It lives under the user cache directory,
`$XDG_CACHE_HOME/infr/tolerance-reference`
(`~/.cache/infr/tolerance-reference`), not under `target/`, so it survives
`cargo clean` and is shared by worktrees whose hashed sources match. To clear
it, run one case with `clear`:

```text
INFR_TOL_REFCACHE=clear INFR_DEV=Vulkan0 cargo test --release -p infr-llama \
  --test gpu_tolerance -- --ignored gpu_seam_tolerance_synthetic_f32
```

**What separates entries.** A code fingerprint `crates/infr-llama/build.rs`
hashes over the sources and manifests of every crate the CPU reference runs
(`infr-core`, `infr-cpu`, `infr-gguf`, `infr-llama`, `infr-chat`, `infr-plat`,
`infr-prof`, `infr-prof-rt`; a test fails when infr-llama gains a workspace
dependency that is in neither this list nor the list of crates the reference
does not run), the workspace manifest and lockfile, the compiler version, the
target, profile, opt level, debug info, flags, `infr-llama`'s own
`CARGO_FEATURE_*` flags (not dependency crates' features, none of which change
the reference math today), and every `CARGO_CFG_*` value (debug assertions,
overflow checks, the panic strategy, target features). It names the generation
directory, whose marker holds it whole: an open whose fingerprint differs from
the marker's is refused. Within a generation, each entry's key is stored in the
entry verbatim and compared on read: a SHA-256 over every shard of the model
file and, for a Hugging Face directory, a line for each file beside the shards
that the loader reads (`config.json`, the tokenizer files, the chat templates,
the shard index and `quantization_config.json`; name, length and SHA-256, or
`absent`); the prompt's length and a SHA-256 of its ids (written out, a deep
prompt's ids would pass the envelope's key limit), the step count, the prefill
head, the tokens forced along (or greedy, likewise as a length and digest), a
digest of any forced routing; every path of the engine configuration as text;
the architecture and OS; and for an emulated reference (plan 23 S3d) a digest of
its table and its graph shape, in place of the plain reference's backend line.
`infr-vulkan` and `infr-metal` are not hashed, so a shader edit keeps the cache
warm; an edit to any hashed crate starts a new generation cold. The fingerprint
covers what computes the reference, so the sources that only judge a finished
run are out of the hash: `EXCLUDED` in
`crates/infr-llama/src/tolerance/oracle/fingerprint.rs` lists them, each with
its reason (today `tolerance/known_defects.rs` with `tolerance/known_defects/`,
`tolerance/order_floor.rs` and `tolerance/switch_over.rs`), and editing one
keeps the generation warm. Every other file under `src/` of those crates is
hashed, a new one included, and a source in doubt stays in. Three tests hold
every entry. Each entry must exist under `infr-llama/src/tolerance/` and be a
`.rs` file or a directory. Every `impl` in an excluded file must be for a type
the excluded files declare. And the guard reads every non-excluded `.rs` file
under `crates/infr-llama/src` (no other crate) and fails when a line outside
line comments and in-file test modules holds an excluded module's name as a
whole identifier, in a path, a grouped or multi-line import, a field or a
variable. Only a `#[cfg(test)]` module (`mod name { .. }` at column 0, or
`mod name;`) is skipped; a `#[cfg(test)]` on one item, and code after a test
module, is read. The files that judge runs (`tolerance.rs`, `shadow.rs`,
`shadow/verdict.rs` and those of `gate/`) pin each such line verbatim, as a
multiset. The guard cannot tell a verdict use from a reference use of an item
already imported, nor see a glob or `pub use` re-export, a child module that
takes an item through its parent's private `use`, a name a macro builds by token
pasting, or another crate's use; it does not recognise block comments, raw
strings or strings spanning lines. For `switch_over.rs`,
`switching_a_card_changes_no_reference_the_evaluation_computes` covers the
verdict-or-reference question, on the synthetic model's `gpu` run. The reference
takes no decision from the GPU backends: the dtype tables it reads
(`NATIVE_DENSE_DTYPES` and `EMBED_GATHER_DTYPES`, which pick the on-device
embedding gather or the host embed) are in `infr-core`, which is hashed, and the
`embed_gather_host_parity` test of `infr-cpu` holds the gather and the host
embed bit-identical for every dtype in the second. The reads of `infr-vulkan`
that remain are in the backlog. A build with no fingerprint (no sibling sources)
refuses to open the cache. The reference case is the model file loaded again
under the shipped defaults (`forced::reference_case`), as `infr tune check`
loads its own, so the key does not split by device or mode. The one setting that
reaches it is the rope: a run with `INFR_ROPE_SCALING`, `INFR_ROPE_SCALE` and
`INFR_ROPE_YARN_ORIG_CTX` loads the model under test and the reference with the
same `rope.*` settings (it is model math, not GPU configuration;
`forced::env_rope`), so a run-time YaRN (`docs/config.md`, `[rope]`) is scored
against a reference with the same YaRN. The `rope.*` paths are among the engine
configuration paths of the key, so a scaled reference is never served to an
unscaled run, nor the reverse; with the variables unset the load is the shipped
defaults, as before (the key's text now names the `rope.*` paths at their
defaults, so the entries stored before this change miss once).

Excluding a source keeps the generation warm. Measured on `Vulkan0` at
`f71a9130` (2026-12-13): a full-gate run after a comment line was added to
`known_defects/defects.rs` opened no new generation (the cache root listed the
same `g-*` directories before and after, and every snapshot named
`g-ef4c84706f415e92ab4594bcfcf2f4e1`, the generation the cold runs in the table
of "Measured: the S9 order floor overflows the size cap (2026-12-13)" below
filled).

**When it cannot open.** A cache directory that is read-only or full, or a
cleanup lock that cannot be made, does not fail the gate: one line,
`refcache: OFF, the cache at ... could not be opened, so every reference is computed: <error>`,
and the gate runs as `off`. A build with no fingerprint does the same when
`INFR_TOL_REFCACHE` is unset, and fails the run when it names `on`, `verify` or
`refresh`.

**What it logs**, on stderr: one line per lookup, `refcache hit`, `stored` (a
miss, computed and written), `miss, not stored (<error>):` (computed, the write
failed) or `verified`, with the entry's file name and the query;
`refcache canary` when a served entry was recomputed and matched;
`refcache: <path> failed its checksum and was deleted` when a stored entry is
damaged; and `refcache: <path> could not be read (<error>), treating as miss`,
`refcache: <path> is malformed, treating as miss` (followed by `: <reason>` when
the entry is sealed and does not decode; `verify` fails on such an entry
instead) or `refcache: <path> had a key mismatch, treating as miss` when a
stored entry cannot be used and falls back to recomputing. Each case also logs
three timing lines with the others,
`time <key>: the CPU reference's weights hashed <s>` (the SHA-256 of the model
file for the key, zero without a cache),
`time <key>: the CPU reference computed <s>` and
`time <key>: the CPU reference read from the cache <s>`, so a report can say
which reference it used and what it cost.

**How old values go.** One directory per code fingerprint, with a marker and a
last-used stamp, each entry one file in `infr_core::kernel_cache`'s envelope
(magic, version, verbatim key, checksum, atomic durable write); a checksum
failure deletes the entry. When a process first opens the cache, and only if it
wins the cleanup lock, it removes another generation unused for three days, an
entry of the current one unused that long, the least recently used entries past
16 GB in all, and files of an older layout. It never deletes a file modified in
the last hour, a symlink, anything outside its directory, or a file it cannot
prove its own by name and header, and removes a directory only once it is empty.

**Why the cache is not committed to the repo (asked by the owner, 2026-12-22).**
An entry holds every scored position's logits as raw f32, exact to the bit. On
mxaddict-pc 309 entries averaged 79 MB, the largest 221 MB; zstd saved 11% of a
67 MB one. An edit to any hashed crate retires them all, and 175 commits in the
14 days before did that. The f32 reference is the same for every card; only the
emulated ones differ by card. What makes the wait shorter instead is storing
only what the checks read
([`reference-cache-cap`](../backlog/reference-cache-cap.md)).

**Measured: the S9 order floor overflows the size cap (2026-12-13).** On
windows-9060xt-infr (RX 9060 XT, AMD Windows), the full `gpu_seam_tolerance`
gate on `Vulkan0` with `INFR_TOL_REFCACHE=on` took `Summary [2171.521s]` before
the order floor (`66199bc8`) and `Summary [8133.857s]` on the same tree rebased
onto that commit, 3.7× as long. The canary was bit-identical both times, so the
cache worked as designed; it was cold, and the floor gives it far more to
compute:

- Stores: the pre-floor `Vulkan0` run stored 89 emulated references
  (`refcache stored … (emulated, …)`); the post-floor run stored 504, plus 36
  with forced routing. `Vulkan1` (Ryzen 5 7600 iGPU) stored 387.
- Eviction: after the two post-floor runs the current generation held 371 files,
  15 GB, against `Limits::DEFAULT.size_cap` of 16 GB, and single cleanup passes
  in those runs removed 198 and 191 files.

The working set is over twice the cap, and LRU at that size gives a warm run
nothing. At `f71a9130`, full gate, `INFR_TOL_REFCACHE=on`, cold `Vulkan0` then
cold `Vulkan1` then warm `Vulkan0` (the entry sizes come from listing the
generation's `e-*.ref` files every 30 s, so an entry stored and evicted between
two listings is missed and the sizes are lower bounds):

| Run            | Summary                                        | `refcache hit` | `refcache stored` | cleanup passes |
| -------------- | ---------------------------------------------- | -------------- | ----------------- | -------------- |
| `Vulkan0` cold | `[8255.553s] 26 tests run: 26 passed (7 slow)` | 198            | 646               | 8              |
| `Vulkan1` cold | `[8050.843s] 26 tests run: 26 passed (7 slow)` | 234            | 527               | 7              |
| `Vulkan0` warm | `[8135.267s] 26 tests run: 26 passed (7 slow)` | 198            | 646               | 7              |

`Vulkan0`'s run touched at least 528 distinct entries, 35.80 GB (mean 67.8 MB,
largest 221.3 MB; the 143 entries of 100 MB or more hold 21.1 GB); `Vulkan1`
added 424 entries `Vulkan0` had not stored, 18.63 GB; both devices together at
least 952 entries, 54.43 GB. The warm run stored exactly the cold run's 646
entries again and hit only what it had itself stored earlier in the run: none of
its 198 hits was on one of the 369 entries on disk when it started, and 113 of
those were evicted and then recomputed. The cleanup (`oracle::cleanup`, rule 3)
removes the least recently used entry first (a hit sets the entry's modification
time, which the order reads), and the gate reads its references in the same
order every run, so with a working set larger than `size_cap` each entry is
evicted shortly before it is next needed: the classic LRU-under-cyclic-scan
miss. The cache still pays for itself inside a run (198 hits), not across runs.

**Never read from the cache:** every test whose subject is the CPU reference or
CPU production — `forced_run_reproduces_the_cpu_reference_on_every_path`, the
self-checks, the red-path tests and the planted demonstrations (whose reference
is `Reference::new`), the `cpu_act_quant` tests, the CPU goldens, the int8
prefill accuracy test — and every test that calls `gate::forced_reference`
directly. `infr tune check` stays uncached; it logs the same three timing lines.

**Recorded when the cache landed (2026-11-26).** From phase 17 of the plans
(`docs/plan/17-reference-cache.md`, last present at `90540239`), which built it:
the measurement that motivated it and one cleanup rule not written out above
(its rules 2 and 3 are the age and size limits). The one measured split: on
ERNIE-21B-A3B the reference took 3.9 to 10.5 s a prompt against 1.1 to 3.2 s for
each GPU configuration. ERNIE-21B's first GPU run took 6.4 s against 1.1 s
after, which is why keeping one backend across runs
(`docs/plan/18-serve-model-manager.md`, T1) is the larger saving.

- Rule 4 of the cleanup (a foreign magic or version) removes a file whose name
  is the cache's and whose magic is of the cache's family (`INFRTR`) in another
  version, or whose envelope version differs; a file of another family under one
  of the cache's names is not provably the cache's and is left alone. Temp files
  a dead writer left count as entries for rules 2 and 3.

**Recorded 2026-11-26 (ff3568e9).** The gate's timings with the cache, from what
slice 1 of the reference cache (phase 17) left. The cache saves less than hoped,
because the reference is about a quarter of the gate. `gpu_seam_tolerance`, 14
of 14 in every run, not in a quiet window: on the RX 7900 XTX 401 s with the
cache off, 284 to 289 s warm; on the integrated GPU 989 s warm against 1087 to
1166 s in earlier uncached runs of other commits (not a same-commit comparison).

**Recorded 2026-11-26 (ff3568e9), amended 2026-12-01 (cdc113bc).** Known limits
of the cache as built, from what slice 1 of the reference cache (phase 17) left:
the canary recomputes one run per case, so a key gap that only affects longer
prompts or the KV-format and forced-along runs is caught by
`INFR_TOL_REFCACHE=verify`, not by `on`. The fingerprint does not cover external
crates' feature unification or a local `[patch]`. A generation was about 2.2 GB
before the 16K deep cases, which add their 100 to 170 MB entries, and a new one
starts with most commits that touch the hashed crates; old ones go after three
days or past the 16 GB cap.

**Recorded 2026-12-07 (0215b2c5).** Besides the two reads left in the backlog, a
grep of the non-test `infr_vulkan::` uses in `crates/infr-llama/src` found
these:

Those in `seam/stream_fit.rs`, `seam/kv_spill.rs`, `seam/kv_size.rs` and
`seam/binders/moe/` were traced by reading their callers, and the CPU reference
does not reach them:

- **`linear::dense_stream_supported`** (in `dense_stream_groups`): its two
  callers are `dense_stream_load_held`, which takes a `&VulkanBackend`, and
  `vulkan_moe_binder`; both read `vk.capabilities()`.
- **`kv_vram_bytes` and `kv_overflow_vram_cap`** (in `kv_spill_split` and
  `kv_spill_cap`): the callers are `spill_split_held` (its caller in
  `seam/model/ctx_fit.rs` has a `VulkanBackend`), `refuse_unhostable_forks`
  (called on `self.vk`), `vulkan_moe_binder`, and `reclamp_ctx_with_host`, which
  returns before the split when the backend has no `Backend::memory`, as
  `CpuBackend` has none.
- **`VRAM_GUARD_MIN_ALLOC`** (in `kv_guarded_bytes`): `refuse_unallocatable_kv`
  is called from the runner's cold init with the CPU backend too, but
  `kv_guarded_bytes` returns `None` before the constant is read when `room` is
  `None`, which it is for `CpuBackend`.

Read from the code, not run.

**Recorded 2026-12-07 (af80e9ab).** A read-only review of the cache. No gap
found lets a stale reference pass the gate on today's models. The
directory-model gap is out of reach (every gate model, synthetic ones included,
is a GGUF file), and the emulated reference is report-only. Checked and sound
(by reading): key lines compared verbatim on read, token lists as length plus
SHA-256, weights hashed as a chunked tree with the length; every engine-config
path plus the whole `EngineConfig`'s `Debug`; the emulation fingerprint; the
fingerprint's length-prefixed inputs, including `target-cpu=native` through
`CARGO_ENCODED_RUSTFLAGS`; the transitive crate list; writes through a temp
file, fsync and rename with length and checksum checks; `verify` recomputing
every lookup and comparing every stored field without swallowing errors; and
`CI` turning the cache off.

## Under YaRN

**Gated against the emulated reference since plan 23 S7** (retiring the pre-S7
report-only mode). With `INFR_ROPE_SCALING=yarn` (and `INFR_ROPE_SCALE`,
`INFR_ROPE_YARN_ORIG_CTX`; `docs/config.md`, `[rope]`) the gate and the deep
gate make the runs of float compute on a float KV cache only
(`gate::runs_under_rope`): the Float class (`gpu-float`, `gpu-float-ub32`,
`gpu-float-static`) and the FloatNoCoopmat class (`gpu-float-nocoopmat*`). Every
other run is skipped, one `skip:` line and one `NOT SCORED: ` line ("Running
it") each: the Int8 runs (`gpu`, `gpu-ub32`, on a quantized model) and the KV-Q8
run (`gpu-kv-q8-float`).

On the regular gate, `gate::check_cached` switches to `GateMode::Emulated`: each
float run is held directly to the plan 23 S7 shadow bound against its emulated
CPU reference (`(offset * 2.5).max(floor)`, fixed near-tie `top1` with
`MIN_TOP1_SCORED` anti-vacuity, MoE `route_flips`, and `PhaseMath::mixed()`),
together with the greedy check and every harness check (run error, non-finite
logit, vacuity, greedy recording or chain failure). Because the emulated
reference models f16/bf16 operand rounding under YaRN's attention gain, its
offset automatically absorbs the gain's natural precision amplification without
weakening the check against real kernel bugs. Runs without a precision report
(Metal, `precision: None`) and deep cases without `INFR_TOL_DEEP_EMULATE=1`
(which skip emulation by default) on an unswitched card record `NotEmulated` in
`not_exercised` while still running the harness checks (and greedy checks on
non-deep runs); on Vulkan regular runs and deep cases with
`INFR_TOL_DEEP_EMULATE=1`, an inconsistent or untagged precision report or a run
with zero emulated prompts fails the verdict. Without the `INFR_ROPE_*`
variables every run uses `GateMode::TableWithShadow` as normal.
`measure_gpu_tolerance` gates nothing and keeps printing every configuration.

A case that leaves prompts out of its emulation (`gate::Case::emulated_prompts`,
as `glm47-flash-q2k`'s does) is refused here, before any reference is computed:
the table rows do not bind, so those prompts would be held to nothing.

Verified gated on `Vulkan0` (AMD Radeon RX 7900 XTX, RADV NAVI31, Mesa
`26.3.1-arch1.3`, `INFR_TOL_REFCACHE=on`) with
`INFR_ROPE_SCALING=yarn INFR_ROPE_SCALE=4 INFR_ROPE_YARN_ORIG_CTX=1024` on
`gpu_seam_tolerance_qwen3`: **PASS** (`gpu`, `gpu-ub32`, `gpu-kv-q8-float`
skipped; `gpu-float` and `gpu-float-static` 3/3 prompts PASS, worst decode
`kl_max = 6.3802e-5` vs `offset = 4.0068e-5` / `bound = 1.0017e-4`,
`kl_mean = 4.2525e-6` vs `bound = 2.0000e-5`, `top1 = 29/29`; `gpu-float-ub32`
2/2 PASS on prompts 0 and 2 with prompt 1's pre-existing 169-op tail-chunk
conflict in `not_exercised`; greedy check passed).

The quantized runs are skipped because YaRN folds an attention gain into the
score, and the gain amplifies the error of the quantized paths past rows
calibrated without it. Measured on qwen3-0.6b (Q4_K_M), YaRN scale 4 with
original context 1024, on the RX 9060 XT (`Vulkan0`, AMD Windows driver
26.11.2): the Int8 decode row reached KL 1.05e-1 against a bound of 4.5e-2, and
the KV-Q8 decode row 4.08e-2 against 3.9e-2, while with the gain forced to 1 the
same runs pass. llama.cpp's q8_0 KV cache lands in the same order of magnitude
as infr's with or without YaRN (`docs/config.md`, `[rope]`), so this is
arithmetic and not a defect.

**Why YaRN float runs are gated against the emulated reference instead of
`TABLE`.** The `TABLE` float rows were calibrated without the gain, and a float
run under YaRN can sit a little above them without a defect. Diagnosis on
qwen3-0.6b Q4_K_M, RX 9060 XT (`Vulkan0`, AMD Windows driver 26.11.2), reference
cache off, from a frozen tree taken before the commit (the exact-commit table is
below):

- `gpu-float`, prompt 2, decode mean KL at scale 4 (original context 1024):
  7.3921e-6, against the row's 7.3e-6. Six reruns were bit-identical, so this is
  not noise. At scale 2 it is 3.2160e-6, and with the file's rope (gain 1)
  1.4946e-6.
- The mean logit deviation grows modestly in both phases: on prompt 2, prefill
  1.19x and decode 1.35x at scale 4 against gain 1.
- Decode's KL at scale 4 is a few spike positions: position 198 at 6.2e-5, then
  197, 192, 184, 180 and 200; those six carry most of the mean over the 32
  steps. Prefill has spikes of the same size, but averaged over 177 rows.
- Against the emulated reference the decode mean KL grows 1.56x from gain 1 to
  scale 4, about gain squared (1.68), and the worst value does not grow at all;
  against the f32 reference it grows 4.95x.
- Decode takes the YaRN-divisor rope builds (`qk_norm_rope_dyn_ff`), the same
  angles as prefill's `qk_norm_rope_ff`.

The reading: no defect. The growth against the f32 reference is the f16
precision the emulation already models, landing on a few sharp positions.

Exact-commit figures, `gpu-float` on prompt 2 (180 tokens), KL mean / worst and
the mean logit deviation, against each reference. Measured on commit `ee0732a1`
(the slice commit before its rebase onto `main`, which touched no math), built
from a `git archive` export, on the RX 9060 XT (`Vulkan0`, AMD Windows driver
26.11.2) with qwen3-0.6b Q4_K_M and `INFR_TOL_REFCACHE=off`, by
`measure_gpu_tolerance` (`INFR_TOL_ONLY=gpu-float`, `INFR_TOL_PROMPTS=2`) and
the `gpu_seam_tolerance_qwen3` "distance from the GPU" lines, and equal to the
frozen tree's figures above bit for bit; YaRN is scale 4 with original context
1024, gain 1 is the file's own rope. The row's bound is 7.3e-6 (Qwen3-0.6B
Float, steady mean).

| Phase   | Rope    | Against the f32 reference                  | Against the emulated reference             |
| ------- | ------- | ------------------------------------------ | ------------------------------------------ |
| prefill | gain 1  | 3.6731e-6 / 3.8720e-5, deviation 4.5591e-4 | 2.6354e-6 / 1.4670e-5, deviation 3.9892e-4 |
| prefill | YaRN s4 | 4.4193e-6 / 3.1511e-5, deviation 5.4122e-4 | 2.8737e-6 / 1.4515e-5, deviation 4.4872e-4 |
| decode  | gain 1  | 1.4946e-6 / 7.9840e-6, deviation 3.7521e-4 | 2.7264e-6 / 2.9218e-5, deviation 3.6430e-4 |
| decode  | YaRN s4 | 7.3921e-6 / 6.2125e-5, deviation 5.0715e-4 | 4.2559e-6 / 2.6206e-5, deviation 4.2950e-4 |

Mean KL, scale 4 over gain 1: decode 4.95x against the f32 reference and 1.56x
against the emulated one (gain squared, (1 + 0.1 ln 4)^4, is about 1.68);
prefill 1.20x and 1.09x.

**Run it on one supported model's gate test.** `env_cfg()` applies the
environment's rope to every model the shared test support loads, so a run with
`INFR_ROPE_*` set over the whole suite would have the synthetic models and the
other families refused at load (YaRN is for qwen2, qwen3, qwen3moe and smollm3).
Name the gate test of a supported model:

```text
INFR_ROPE_SCALING=yarn INFR_ROPE_SCALE=4 INFR_ROPE_YARN_ORIG_CTX=1024 INFR_DEV=Vulkan0 \
  cargo nextest run -p infr-llama --release --test gpu_tolerance --run-ignored all \
  --test-threads 1 --no-capture -E 'test(=gpu_seam_tolerance_qwen3)'
```

## Against llama.cpp: rope scaling a file declares

Both checks are one prompt and one row, scored by `cpu_act_quant`'s
`llama_cpp_last_row_against_the_reference`; neither is a sweep.

- **Bonsai-1.7B YaRN, against the Prism fork (2026-12-07).** The fork at
  `ba8becb` (`ref/llama.cpp-bonsai`, Vulkan build), whose loader reports `yarn`,
  `freq_scale_train` 0.25 and `n_ctx_orig_yarn` 8192, dumped the logits of a
  13-token prompt (`llama-debug --save-logits`, `-ngl 0` and `-ngl 99` on the RX
  7900 XTX under RADV). Scored against infr's CPU at `9d07fade`'s YaRN (release
  build of `7aa9925e`): fork CPU against infr's reference KL 1.891e-4, logit
  deviation 0.0042; infr's production CPU against the fork's CPU KL 3.024e-4,
  deviation 0.0047; fork Vulkan against infr's reference KL 4.582e-4, deviation
  0.0083; infr's production CPU against the fork's Vulkan KL 5.509e-4, deviation
  0.0090; the top-1 token agrees in all six. The fork's own CPU and Vulkan
  differ by up to 0.274 in a logit.
- **gemma-3 4B `linear` factor 8, against llama.cpp (2026-12-07).**
  `unsloth/gemma-3-4b-it-GGUF` `Q4_K_M` (blob sha256 `04a43a22…7a7d19`,
  verified), a 1487-token prompt (the first 6500 bytes of `README.md`, past the
  1024-token sliding window, so global and local layers both matter), at
  `fbbf2f56` (release), on the token ids llama.cpp used (identical in every
  dump). llama.cpp CPU (`ref/llama.cpp`, `llama-debug` build 556 `030ebb5`)
  against infr's reference: KL 1.757e-2, logit deviation 0.0305; llama.cpp
  Vulkan on the RX 7900 XTX (the Prism fork's Vulkan build at `ba8becb`, RADV
  Mesa 26.3.1; `ref/llama.cpp`'s build has no GPU): KL 8.020e-3, deviation
  0.0159; infr's production CPU against its reference: KL 3.240e-3, deviation
  0.0229; infr production against llama.cpp CPU 1.373e-2, against its Vulkan
  1.340e-2. Top-1 agrees in all five. Control: the same CPU dump with
  `--rope-scaling none` sits KL 1.242 (deviation 0.1361) from infr's reference,
  about 70 times farther, so infr applies the file's `linear` factor rather than
  ignoring it. The 1.8e-2 between llama.cpp's CPU and infr's reference at this
  depth is not attributed (its own CPU and Vulkan differ by about as much as
  either does from infr). The table has gemma-3-1b rows only (no rope scaling in
  its file), so no existing row reads a `linear` file.

The `llama-debug` in `ref/llama.cpp/build/bin` was built older than the checkout
(`version: 556 (030ebb5)` while the tree is at `89a6a470`); each fixture's
header names the build.

## A model directory as a subject

A case is usually a GGUF file in the HF cache (`forced::MODELS`). One that is a
Hugging Face directory, such as an EXL3 model, is listed in `forced::DIR_MODELS`
instead: its key, the environment variable naming its directory
(`INFR_EXL3_DUMP_MODEL` for the EXL3 model of plan 31 S7a), the name its table
rows go by and the SHA-256 of its weights file. The name is fixed in the list
because a directory's own name differs from machine to machine; the hash is
checked when the case opens, and a directory holding other weights is refused
rather than scored against rows measured on these. The case skips, or fails
under `INFR_TEST_REQUIRE_MODELS`, when the variable is unset or names no
directory.

Two things differ from a GGUF. The reference case is reloaded from the directory
(`Gguf::hf_dir`), not from a shard's file. And the cache key must cover more
than the shards: `config.json` (rope scaling, norm epsilon, head counts), the
tokenizer and the EXL3 description each change what the same weights compute or
how a prompt is tokenized. Until 2026-12-08 the key hashed the shards alone, so
two directories with the same weights and another `config.json` shared one
cached reference; `a_directory_models_key_covers_its_config_and_tokenizer_files`
edits each file in turn and asks for another key, and
`a_ggufs_key_is_its_shard_lines_alone` holds a GGUF's key to the shard lines it
had.

**The reference of an EXL3 model carries no f16 weight rounding.** The CPU
reference mode takes an EXL3 weight as the f32 `W` of
`infr_gguf::exl3::dequant_exl3`, unrounded (`Capabilities::exl3`,
`Exl3Weights::DenseF32`); production CPU and Vulkan take the F16 weight, so the
rows measure the f16 rounding of the dense weight together with the GPU's own
arithmetic. The native path (plan 31 S7d-3) keeps `W_hat` exact in f16 and
rotates in f32, and is held to the same reference; the model's one Float row
holds both routes (rows are keyed by model and class), set by the worst of the
native path on two devices and the dense fallback, and the gate runs the native
path (the dense fallback does not fit every device, and the gate has no
per-model configuration). The row's comment names each route's worst values and
which prefill GEMM each measuring device ran.
`the_cpu_reference_takes_an_exl3_weight_as_f32` (`tests/hf_safetensors.rs`)
holds the reference to the f32 dense twin bit for bit.

## At depth

The gate's prompts end within a couple of hundred tokens, so nothing above holds
GPU attention to the CPU reference where a coding agent runs it: thousands of
tokens deep. The deep case does. It is opt-in, outside the GPU gate's filter,
because each of its runs is a prefill `DEEP_DEPTH` tokens long:

```text
INFR_DEV=Vulkan0 cargo nextest run -p infr-llama --release --test gpu_tolerance \
  --run-ignored all --test-threads 1 --no-capture -E 'test(gpu_deep_tolerance)'
```

**A change to the attention kernels, the KV formats or paths, or the chunked
prefill runs it** on each device the change reaches, and says so in its pull
request (the template has the box).

**`attn_partial_mrows` reachability.** The standard gate's prompts never reach
the rows-batched split-K tier (`attn_partial_mrows*`): `attn_nc_fa` takes short
prompts first, split-K requires more than one 256-key chunk, and only
`hd <= 128` models enter the tier. Holding an `attn_partial_mrows*` change to
the CPU reference therefore requires the deep case on an `hd <= 128` model (such
as Qwen3-0.6B, at a chunk height and tuning that routes chunks there, or with
`attn_mrows.mode=force` and `attn_nc_fa` declined) alongside its host-reference
kernel tests and per-kernel precision cases
(`kernel_precision::attention::attn_mrows_matches_its_emulation`).

**The prompt.** `crates/infr-llama/tests/fixtures/deep_context.txt`: files of
this repository (its README and `docs/config.md`, two modules of the tolerance
code, plan 11), joined in a fixed order at a fixed commit, both named on its
first line. Real prose and code, as an agent's context is, and no repetition: a
prompt that repeats itself turns attention into copying, whose confident rows
hide errors. It is frozen (`the_deep_text_is_the_frozen_one` pins its SHA-256
and its LF line ends, which `.gitattributes` keeps on a Windows checkout), so
the rows below stay measured on the prompt they are scored on. It is also the
text `infr bench --workload text` feeds (`infr_llama::BENCH_TEXT_BUILTIN`), so
changing it changes those figures too. A model's prompt is the text's first
`gate::deep_prompt_len(DEEP_DEPTH)` tokens, so its batched prefill ends half a
`DEEP_TAIL` past `DEEP_DEPTH`; a text shorter than that in a model's tokens
fails the test by name.

**What is scored.** The last `DEEP_TAIL` prefill rows and the `N_DECODE` decode
rows after them, nothing earlier: every row of a prompt that deep would be
gigabytes of logits. Both runs take the head over those rows only
(`PrefillHead::From`; a chunk that straddles the tail's start runs the head over
its rows from there, `forced_run_scores_exactly_the_tail_it_names`). The tail
reaches back across the chunk boundary at `DEEP_DEPTH`, which every chunk height
that divides it puts there, so the scored rows include a chunk's first rows
appended onto a deep cache, and the decode reads every row of it. A chunk height
that puts no boundary inside the tail (a device's default can be one) is not an
error: the verdict lists that run as not exercising one, naming where its chunks
start (`ForcedLogits::chunk_starts`). Every scored position is far past
`FIRST_ROWS`, so a deep case has the `prefill` and `decode` phases only, each
held to `MIN_TOP1_SCORED` as above. No greedy check runs at depth (the verdict
lists that as not exercised): the chained and replayed decode are compared with
the per-token path bit for bit, which does not depend on the depth.

**On a switched card** (`tolerance::switch_over`) no `DEEP_TABLE` limit fails a
deep run: each run is emulated, without `INFR_TOL_DEEP_EMULATE`, and held to the
shadow gate ("Two gate modes"). Deep cases check no known defects, so every
shadow failure, refusal or vacuous check fails there.

**Runs and rows.** `gate::deep_runs_for` reads a model's runs off its rows in
`DEEP_TABLE` (`crates/infr-llama/src/tolerance/table.rs`), fewer than the
gate's: the shipped kernels (`gpu`), and the int8-free ones at both chunk
heights (`gpu-float`, `gpu-float-ub32`); the int8-free ones with the
cooperative-matrix tier off for gemma-3 (`gpu-float-nocoopmat`); the q8 KV cache
(`gpu-kv-q8-float`) for Qwen3, the format a user sets to fit a long context that
does not fit in f16. The static decode and the int8 kernels at `SMALL_UBATCH`
run the same attention as the replayed decode and the int8 ones at the default
chunk. The rows are set by the rule "The table" gives, from
`measure_gpu_tolerance` at `INFR_TOL_DEPTH=16384` on the devices their comments
name, and nothing in `TABLE` moved for them. A deep row looser than the same
model's short row is an accuracy gap at depth, recorded in the backlog to be
closed.

The rows' sources, all at 16K on the Windows box's two AMD GPUs (`DEEP_TABLE`'s
comments say which run set each value), against the same model's short row:

| Model, class              | Worst KL at 16K (where)                       | Short row's steady KL bound | Deep row's KL bound |
| ------------------------- | --------------------------------------------- | --------------------------- | ------------------- |
| Qwen3-0.6B Float          | 9.66e-5 (RX 7900 XTX, `gpu-float-ub32`)       | 8.5e-5                      | 2.0e-4              |
| Qwen3-0.6B Int8           | 1.96e-2 (RX 7900 XTX without coopmat)         | 4.5e-2                      | 4.0e-2              |
| Qwen3-0.6B KvQ8           | 7.26e-2 (RX 7900 XTX without coopmat, decode) | 3.9e-2                      | 1.5e-1              |
| gemma-3-1b Float (smoke)  | 2.32e-4 (RX 7900 XTX, `gpu-float`)            | 2.1e-2                      | 4.7e-4              |
| gemma-3-1b Int8 (smoke)   | 9.76e-2 (integrated GPU, decode)              | 5.2e-1                      | 2.0e-1              |
| gemma-3-1b FloatNoCoopmat | 2.03e-5 (RX 7900 XTX)                         | 1.8e-3                      | 4.1e-5              |
| Qwen3.5-0.8B Float        | 2.12e-5 (RX 7900 XTX, `gpu-float`)            | 1.8e-5                      | 4.3e-5              |
| Qwen3.5-0.8B Int8         | 5.17e-3 (integrated GPU)                      | 2.0e-2                      | 1.1e-2              |

Four rows come out looser than the short ones' steady bounds: Qwen3-0.6B's Float
and KvQ8 rows and Qwen3.5-0.8B's Float row, whose worst KL at depth is past the
short bound, and Qwen3-0.6B's Int8 cosine bound, which the rule's margin alone
puts below the short row's. Each is an accuracy gap at depth, in
[`deep-tolerance-gaps`](../backlog/deep-tolerance-gaps.md). gemma-3's rows are
far tighter than its short ones: the short rows are set by the first positions
and by prompts ended early, which the deep case does not score.

**What the iGPU showed at depth.** When the rows were set, every int8-free run
of Qwen3-0.6B and gemma-3 on the integrated GPU under the AMD Windows driver was
wrong at 16K (NaN logits, or logits about 1e6 off), while the shipped int8
configuration and Qwen3.5 were clean; those runs set no row. gemma-3's cause was
that driver's `tanh`, which returns NaN for a large argument: a GELU gate of
16.8 at position 74 of the deep text, which the short prompts never reach, put a
NaN into the K/V every later row reads. With `tanh`'s argument clamped
(`safe_tanh.glsl`) gemma-3's deep test passes there (float runs at worst KL
1.8e-5). Qwen3's failure did not reproduce on a later tree and has not been
re-run since on the 9950X3D's iGPU
([`deep-igpu-float-rerun`](../backlog/deep-igpu-float-rerun.md)). The short gate
passed the same configurations: this is the kind of failure the deep case exists
to catch.

**The planted window.** `Planted::FullAttentionWindow` narrows every
full-attention layer's causal mask to a window of `DEEP_DEPTH / 4` keys, as a
length clamp or a window applied to the wrong layers would. Every gate prompt
fits inside the window and computes what it did, so the short prompts cannot see
it; that is the defect class this case exists for.
`gpu_deep_tolerance_planted_window_qwen3` (built with `--features mutations`)
holds it to both: the planted copy passes the short prompts' Float row and fails
the deep one, after the clean copy passes both.

**Measured 2026-12-01** on the RX 7900 XTX (`Vulkan0`, AMD proprietary driver
`driver_version=0x800161`, Windows 11), Qwen3-0.6B, `gpu-float`, a window of
4096 keys: on the gate's three prompts the planted copy's worst KL is 5.85e-5
(prompt 2, position 155), under the short Float row's 8.5e-5, and it passes; at
16K it fails every limit of the deep Float row, worst KL 14.5 in the tail
(position 16362, mean 2.14) and 17.3 in the decode (position 16462, mean 2.58),
with top-1 tokens lost across the tail. The clean copy passed both first.

**Cost.** The CPU reference at 16K takes about 6 minutes for Qwen3-0.6B (and as
long again for its q8-cache reference), 3.4 for gemma-3-1b and 2.9 for
Qwen3.5-0.8B on the Ryzen 9950X3D, once; the reference cache keeps it after
that, about 100 to 170 MB an entry (`DEEP_TAIL` plus `N_DECODE` rows of the
vocabulary). A run on the RX 7900 XTX takes under a minute; an int8-free run of
Qwen3-0.6B on the integrated GPU about 12 minutes, so a deep test there runs for
most of an hour, inside `DEEP_GATE_TIMEOUT`.

**On the Arc A750** (Vulkan0, Mesa ANV 26.3.3): the discrete gemm rows make
`gpu_deep_tolerance_qwen3` pass at 8,192 tokens; the two-code row's arms,
figures and limits are under "Two int8 codes per activation" below.

Recorded 2026-12-01, when the deep case first ran: the exact times and the
conditions they were taken under:

- **Cost.** The CPU reference at 16K took 345 to 349 s for Qwen3-0.6B (another
  6.5 minutes for its q8-cache reference), 204 s for gemma-3-1b and 171 s for
  Qwen3.5-0.8B, on the Ryzen 9950X3D: the first figure under `agent-lock perf`,
  the others timed inside the measurement runs, under `agent-lock job`. The
  reference cache keeps them after the first run. An int8-free run of Qwen3-0.6B
  at 16K takes about 12 minutes on the iGPU.

**Memory.** The CPU reference holds the model and its KV cache at depth in host
memory, and so does a run on an integrated device. Before anything runs,
`forced::deep_placement` prices both (the model at `UNIFIED_RESIDENT_FACTOR` per
file byte and an upper bound on the KV cache: every layer at full attention, f32
rows of the wider head), the logit rows of both runs, and the margin `hostroom`
keeps free for the machine's other sessions, and skips the case, saying why,
when the host does not have it, on a discrete device too
(`the_deep_host_check_refuses_a_host_without_the_room` holds the check to that).
The device gets a check too, also before the reference. For each run,
`SeamModel::forced_ctx_vulkan` loads the model on the device and sizes the run's
session as the run would (`gate::capacity_verdict`). A run whose placement
grants less KV context than the depth asks for skips the case, naming the run
and both figures. On the NVIDIA MX550 the placement holds Qwen3-0.6B to 5120
tokens, so its deep case skips in under a second; without the check it computed
the reference for an hour and then overflowed in the run.

Recorded 2026-12-14, when the Intel laptop's host memory blocked most of the
deep case there:

The `attn_nc_fa.rows` slice ran `gpu_deep_tolerance_*` on both of its devices
with 7.3 to 7.5 GB of host memory available (15 GiB total, desktop and other
sessions up): the MX550 ran and passed gemma-3-1b and Qwen3.5-0.8B, but
Qwen3-0.6B skipped there ("needs 8.9 GB … 7.5 GB available"), and all three
skipped on the Xe1 (9.4, 13.4 and 9.8 GB needed for gemma-3, Qwen3 and Qwen3.5).

**Where the figure comes from** (`deep_host_verdict` in
`crates/infr-llama/tests/support/forced.rs`), for Qwen3-0.6B: the CPU
reference's model at `UNIFIED_RESIDENT_FACTOR` times the GGUF (0.79 GB), its KV
at depth as `kv_upper_bytes` prices it in f32 (16,481 positions × 28 layers × K
and V × 8 heads × 128 × 4 B = 3.78 GB), two sets of logit rows (0.19 GB), and
`unified_host_margin`, a quarter of the host's total (4.1 GB): 8.9 GB. On an
integrated GPU the reference's share is counted twice, since the device run's
model and KV are host memory too: 13.4 GB. The f32 reference KV and the
fixed-share margin are the bulk.

**The reference cache.** A deep case goes through the cache like the gate's own
cases (its entries hold the tail and decode rows only). Its canary is not the
deep prompt, which would recompute minutes of reference every run, but the
prompt's first 64 tokens, of the same model and code, when the cache serves
them; a run that had to store that prefix canaries the deep entry it was served
instead (`a_deep_case_canaries_its_deep_entry_without_a_stored_prefix`).

**Running or measuring at another depth.** `INFR_TOL_DEPTH=<tokens>` (a positive
token count) overrides the deep prompt's depth in both `gpu_deep_tolerance_*`
(`steps::gate_deep`, which defaults to `DEEP_DEPTH` = 16384 when unset) and
`measure_gpu_tolerance` (8192 and 32768 are the ones in use; 4096 is used on
hosts whose memory cannot hold 16K; no rows hold any depth but 16384). In
`steps::gate_deep` the override runs the deep gate (`gate::check_cached`, scored
against `DEEP_TABLE`'s 16K rows, with the reference cache) at that depth —
skipping emulated shadow runs by default on an unswitched card and always
skipping the greedy check as at 16K — printing a note that the rows were
measured at 16384, without changing the default depth or any row. Set
`INFR_TOL_DEEP_EMULATE=1` (a boolean variable: unset keeps the default, and a
word it does not take fails before touching a model or GPU) to opt
`steps::gate_deep` into running each configuration's emulated CPU reference and
shadow and order-floor verdict on the deep tail and decode rows (cached through
`INFR_TOL_REFCACHE` as on short prompts; `KNOWN_DEFECTS` matching and staleness
stay off on deep cases, because its entries are calibrated and staleness-checked
on the short-prompt suite). A switched card makes these runs whatever the
variable says and is held to them instead of the `DEEP_TABLE` rows ("Two gate
modes"). The host-memory check prices what they add: each summation order's
logit rows of the tail and the decode steps, and those of the run in the
declared order, held together until scored. `measure_gpu_tolerance`
(`steps::measure`) goes through the reference cache (`INFR_TOL_REFCACHE`) at
every depth too: both its main CPU reference and each configuration's
`reference_kv` CPU reference (`gpu-kv-*`) are served and stored through
`Reference::cached` / `Reference::along_kv` under the same keys and canary as
`steps::gate` and `steps::gate_deep`, and its `time` lines report per-config and
per-prompt KV reference compute/read time alongside the three reference-summary
lines (weights hashed, computed, and read from the cache). With
`INFR_TOL_UBATCH` set, every configuration runs at that chunk height, its own
included, so `gpu-float-ub32` then measures the same thing as `gpu-float`.

**Gating a route change at depth (decided by the owner, 2026-12-14).** Deep KL
moves with the prefill chunk height (`INFR_TOL_UBATCH`) as well as with the
route, so a pass at the shipped heights alone says little about a tuning row or
route change that alters small-chunk prefill at depth. Such a change is judged
on a spread: `measure_gpu_tolerance` on one build, at each depth the change
reaches, for chunk heights 2 to 7 and the default (`INFR_TOL_UBATCH` unset, the
only point where `gpu-float-ub32` runs at 32), on the default route and on the
changed one, restricted with `INFR_TOL_ONLY` to the runs `deep_runs_for` gates.
Each gated cell (run and phase) and each of its checks against `DEEP_TABLE`'s
row (KL, mean KL, top-k cosine, logit deviation, top-1 misses, rank) is judged
on its own: take the change's worst value of that check over the whole spread.
The change passes the check when that worst is within the row's bound, or, where
it is over, when it is no worse than the default route's worst of the same check
over the same spread. A change may move a check that stays inside its bound; it
may not add an exceedance the default does not have, however small, nor make the
default's worse. The change's report lists every check that moved, with both
arms' worst values, so the trade-offs it makes inside the bounds are visible.
The bounds themselves do not change, and a default route that is already over a
bound at some height is a defect of its own, in the backlog. On a switched card
(`tolerance::switch_over`) the shadow gate's bounds judge the change, not the
row's.

**The AMD Windows mrows row at ub4 (2026-12-14).**
[`amdwin-mrows-row-depth4096`](../backlog/amdwin-mrows-row-depth4096.md) keeps
the findings and the spread still owed. The chunk height was 4 in every run
below (`INFR_TOL_UBATCH=4`), so only the route's effect was measured; the spread
rule above is what the row waits on.

**Setup.**
`cargo nextest run -p infr-llama --release --locked --test gpu_tolerance --run-ignored all --test-threads 1 --no-capture -E 'test(=measure_gpu_tolerance)'`
on origin/main at `3dee7434`; RX 9060 XT, AMD Windows driver 26.11.2 (2.0.416),
AMD_PROPRIETARY, `Vulkan0`. `INFR_TOL_MODELS=qwen3-0.6b`, `INFR_TOL_UBATCH=4`,
`INFR_TOL_DEPTH=16384` or `4096`, `INFR_TOL_REFCACHE=on`. Two arms: default
(`INFR_TUNE` unset) and row
(`INFR_TUNE=attn_mrows.min_rows=3,attn_mrows.min_kv=4096`). Each run was under
`gatr job`, and each printed `1 test run: 1 passed`; the measure test asserts no
bound, so the verdicts below were scored by hand against `DEEP_TABLE`
(`crates/infr-llama/src/tolerance/table.rs`) on the runs `deep_runs_for` gates,
mapping `gpu` to Int8, `gpu-float` and `gpu-float-ub32` to Float, and
`gpu-kv-q8-float` to KvQ8. The three Qwen3-0.6B rows, as
`t(kl_max, kl_mean, topk_cos_min, logit_dev_max, near_tie, rank_max)`:

- Float: `t(2.0e-4, 1.4e-5, 0.9998, 2.5e-3, 0.25, 1)`
- Int8: `t(4.0e-2, 2.4e-3, 0.9514, 2.9e-2, 1.00, 1)`
- KvQ8: `t(1.5e-1, 6.4e-3, 0.8539, 8.2e-2, 1.00, 3)`

The scorer applies `Tolerance::checks` to the TOL line's fields. Top-1 misses
were scored as the gate scores them: a miss counts only when its margin
(`widest_miss`) is above the row's `near_tie`. The KvQ8 misses have
`widest_miss` of at most 0.151 against a `near_tie` of 1.00, so `top1_misses`
stays 0, even though the line's `near=0` uses a lower threshold.

**Measured, d16384** (prompt length 16449; default / row; `gpu-float-ub32`
printed the same as `gpu-float` in both arms, because `INFR_TOL_UBATCH` sets
every configuration's chunk height, its own 32 included, so it is not a separate
row):

| Run (bound class)      | Phase   | kl_max default | kl_max row | Other metric, default / row                | Verdict default / row |
| ---------------------- | ------- | -------------- | ---------- | ------------------------------------------ | --------------------- |
| gpu (Int8)             | prefill | 2.7940e-5      | 3.4951e-5  | none over                                  | ok / ok               |
| gpu (Int8)             | decode  | 3.4580e-3      | 4.6672e-3  | none over                                  | ok / ok               |
| gpu-float (Float)      | prefill | 3.2742e-5      | 1.3019e-4  | none over                                  | ok / ok               |
| gpu-float (Float)      | decode  | 2.6575e-4      | 4.9185e-5  | cos_min 0.999735 / 0.999978 (bound 0.9998) | OVER / ok             |
| gpu-kv-q8-float (KvQ8) | prefill | 4.4134e-2      | 4.9909e-2  | none over                                  | ok / ok               |
| gpu-kv-q8-float (KvQ8) | decode  | 5.4341e-2      | 8.3898e-3  | none over                                  | ok / ok               |

**Measured, d4096** (prompt length 4161; default / row):

| Run (bound class)      | Phase   | kl_max default | kl_max row | Other metric, default / row                  | Verdict default / row |
| ---------------------- | ------- | -------------- | ---------- | -------------------------------------------- | --------------------- |
| gpu (Int8)             | prefill | 2.3614e-5      | 2.3614e-5  | none over                                    | ok / ok               |
| gpu (Int8)             | decode  | 2.4931e-3      | 1.7132e-3  | dev_max 2.3067e-2 / 3.1543e-2 (bound 2.9e-2) | ok / OVER             |
| gpu-float (Float)      | prefill | 2.7610e-5      | 2.7610e-5  | none over                                    | ok / ok               |
| gpu-float (Float)      | decode  | 1.6434e-5      | 9.5880e-6  | none over                                    | ok / ok               |
| gpu-kv-q8-float (KvQ8) | prefill | 1.4311e-2      | 1.4122e-2  | none over                                    | ok / ok               |
| gpu-kv-q8-float (KvQ8) | decode  | 9.5228e-3      | 4.5367e-3  | none over                                    | ok / ok               |

**The AMD Windows mrows row, the spread (2026-12-15, scored 2026-12-24).**
`measure_gpu_tolerance` on `caa5c9be`, RX 9060 XT, AMD Windows 26.11.2,
Qwen3-0.6B, `INFR_TOL_ONLY=gpu,gpu-float,gpu-float-ub32,gpu-kv-q8-float`,
`INFR_TOL_REFCACHE=on`; default against
`attn_mrows.min_rows=3,attn_mrows.min_kv=4096`. d4096: heights 2 to 7 and the
default, both arms. d16384: heights 2, 3, 4 and the default, both arms, and 5 on
the default arm only; 5 with the row and 6 and 7 were not run. Every check of
every gated cell is inside its `DEEP_TABLE` bound in both arms, except these
(`gpu-float-ub32` prints the same as `gpu-float`):

| Depth | Cell               | Check (bound)            | Default, by height             | Row, by height                              |
| ----- | ------------------ | ------------------------ | ------------------------------ | ------------------------------------------- |
| 4096  | `gpu` decode       | logit deviation (2.9e-2) | none over; worst 2.5582e-2 (3) | 3.1543e-2 (4), 3.2461e-2 (5), 3.1166e-2 (6) |
| 16384 | `gpu-float` decode | KL (2.0e-4)              | 2.0716e-4 (2), 2.6575e-4 (4)   | 2.0716e-4 (2)                               |
| 16384 | `gpu-float` decode | top-k cosine (0.9998)    | 0.999795 (2), 0.999735 (4)     | 0.999795 (2)                                |

So the row fails the spread rule at d4096. At d16384 it passes on what was run:
height 2 is the same route in both arms and reads the same. The tier takes a
chunk only when it has `min_rows` rows and `min_kv` keys (`batched_attn_ok`): at
d16384 only `min_rows=3` matters for the chunks past the default `min_kv` of
8192, and at d4096 both halves are needed and reach only the last 65 or so
prompt tokens. One-row decode never takes the tier, so a decode difference comes
through the K/V the prefill wrote. A q8 KV cache is expanded to f16 for a chunk
of several rows and takes the tier too.

**The RDNA4 RADV mrows row, ub3 to ub7 (2026-12-14).**
[`rdna4-mrows-min-rows-row`](../backlog/rdna4-mrows-min-rows-row.md) keeps the
row's status. The row, `radv-rdna4-mrows-min-rows` (`attn_mrows.min_rows = 3`),
was held back and is not in `table.toml`.

**Accuracy at the row's row counts, what was run.** The gate's deep case
(`gate_deep`, `gpu_deep_tolerance`) has no chunk-height knob, so it never takes
the tier at 3 to 11 rows (its runs prefill in 1024 or 32 rows).
`measure_gpu_tolerance` does take one:
`INFR_DEV=Vulkan0 INFR_TOL_MODELS=qwen3-0.6b INFR_TOL_DEPTH=16384 INFR_TOL_UBATCH=<n> INFR_TOL_ONLY=gpu-float INFR_TOL_ROWS=1`,
with and without the row (`INFR_TUNE_DISABLE=radv-rdna4-mrows-min-rows`),
release build, `Vulkan0`, Mesa RADV 26.3.1, `gatr job`, serially, one run per
cell. It is a measurement, not a gate, and it does not read the reference cache:
each run recomputed the 16449-token CPU reference (870.6 s to 879.1 s over the
twelve runs, so a cell is about 16 minutes). Worst KL / mean KL @ worst position
of the `gpu-float` run, against the Float `DEEP_TABLE` row for Qwen3-0.6B (worst
2.0e-4, mean 1.4e-5, cosine 0.9998, logit deviation 2.5e-3):

| ub  | prefill, row             | prefill, off             | decode, row                  | decode, off              |
| --- | ------------------------ | ------------------------ | ---------------------------- | ------------------------ |
| 3   | 6.40e-5 / 4.23e-6 @16347 | 5.53e-5 / 4.58e-6 @16347 | 9.23e-5 / 6.34e-6 @16476     | 1.00e-4 / 5.04e-6 @16476 |
| 4   | 4.98e-5 / 3.90e-6 @16347 | 8.38e-5 / 4.82e-6 @16347 | **2.06e-4** / 1.12e-5 @16461 | 5.50e-5 / 5.54e-6 @16461 |
| 5   | 4.69e-5 / 3.59e-6 @16347 | 4.86e-5 / 3.83e-6 @16347 | 1.38e-4 / 8.57e-6 @16461     | 7.85e-5 / 5.45e-6 @16476 |
| 6   | 4.92e-5 / 4.03e-6 @16347 | 1.19e-4 / 6.04e-6 @16347 | 1.22e-4 / 8.67e-6 @16476     | 9.63e-5 / 8.32e-6 @16461 |
| 7   | 3.93e-5 / 4.35e-6 @16392 | 4.70e-5 / 3.76e-6 @16347 | 5.20e-5 / 4.45e-6 @16459     | 8.36e-5 / 5.19e-6 @16476 |

The ub 4 pair ran first, row then off, with `INFR_TOL_ONLY=gpu,gpu-float`, which
adds the `gpu` (Int8) configuration. The `gpu-float` runs followed: ub 3 (row,
off), ub 5 (off, row), ub 6 (row, off), ub 7 (off, row) and a repeat of ub 4
(row, off), which is the table's ub 4 row. Every cell above was read off the
runs' `TOL` lines on 2026-12-14, and the reference times off their
`time ... reference` lines.

- **One cell is over its row:** ub 4 with the row, decode, worst KL 2.06e-4
  against 2.0e-4. Every other KL cell, and every mean (the highest is 1.12e-5
  against 1.4e-5), is inside.
- **Two other measures are close to the Float row too:** the same ub 4 cell's
  minimum cosine is 0.999807 against 0.9998, and ub 5 with the row, decode, has
  a worst logit deviation of 2.4220e-3 against 2.5e-3 (1.8056e-3 without the
  row).
- **The `gpu` (Int8) configuration at ub 4 is nowhere near its row:** decode
  worst KL 1.0326e-3 with the row and 1.1213e-3 without it, against the Int8
  row's 4.0e-2.
- **The ub 4 pair was run twice** (the first pair and the repeat): all eight KL
  values and the four positions are bit-identical. A given binary and
  configuration is deterministic, so the 2.06e-4 is that route's own result at
  that chunk height, not run-to-run noise.
- **What the data shows, and what it leaves open.** With the row, decode worst
  KL is higher than off at ub 4, 5 and 6 and lower at ub 3 and 7. Decode mean KL
  is higher with the row at ub 3 to 6, by ratios of 1.26, 2.02, 1.57 and 1.04
  (6.34e-6 / 5.04e-6, 1.12e-5 / 5.54e-6, 8.57e-6 / 5.45e-6, 8.67e-6 / 8.32e-6),
  and lower at ub 7 (4.45e-6 / 5.19e-6). Prefill worst KL is lower with the row
  at ub 4 to 7 and higher at ub 3. One run per cell. Whether this is a shift
  from the row or the spread of the chunk height is not settled by these runs.
  The off arm alone moves decode worst KL from 5.50e-5 (ub 4) to 1.00e-4 (ub 3)
  with the chunk height, so the 2.0e-4 bound sits inside the spread of one
  route's results.

**The RDNA4 RADV flash few-rows row (2026-12-14 and 2026-12-15).**
`attn_flash.min_rows=2`, `attn_flash.min_head_rows=16`,
`attn_flash.gqa_fold=true`, held back and not in `table.toml`. RX 9060 XT (Mesa
26.3.1), `measure_gpu_tolerance`, Qwen3-0.6B, `gpu-float`, `INFR_TOL_ROWS=1`.

- **16k, plain accumulate, height 5** (the height that dispatches
  `attn_flash_own_fold_bm16`): prefill KL 2.2407e-4 in both reps of one build,
  4.8550e-5 with the row off, against a bound of 2.0e-4. The default route's
  worst over heights 3 to 7 is 1.19e-4 (the table above), so the row fails the
  spread rule. The first run's tree was not recorded.
- **16k, `attn_flash.fresh_acc` on in both arms, heights 8, 16 and the
  default:** inside every bound. The row runs `attn_flash_own_fold_bm16_fa` at 8
  and `_bm32_fa` at 16, the default `attn_flash_sg_fa`; at the default height
  the two are bit-identical. Heights 2 to 7 were not run this way.
- **32k, `attn_flash.fresh_acc` on, height 8, row arm only:** prefill is over
  the 16k Float row: KL 5.6264e-4 (2.0e-4), mean KL 1.6393e-5 (1.4e-5), cosine
  0.999556 (0.9998), logit deviation 5.4611e-3 (2.5e-3), rank 1, top-1 127
  of 128. Decode is inside (KL 5.83e-5, deviation 1.71e-3). It cannot be judged
  without the default arm. The default route was already over the deviation
  bound at d8192 (up to 4.356e-3).

Per layer, Qwen3-1.7B at d16384 (one `INFR_PROF_OPS` profile, not a throughput
figure): 224 us for `attn_flash_own_fold_bm16` at 4 rows against 880 for
`attn_partial_bda`, and 244 for `attn_flash_sg` at 2 rows against 493.

**The kernel tests, in `crates/infr-vulkan/src/attn_mrows_tests.rs` (ignored,
`INFR_DEV=Vulkan0`).** Figures below are from the final run of both tests, one
`gatr job` on `Vulkan0` (`Summary [73.453s] 2 tests run: 2 passed`; after the
switch to `rngr`'s `SplitMix64` it reproduces every result line of the run
before it byte for byte, only the two `finished in` timings differ), and from
the three red runs of `attn_partial_mrows_matches_per_row_route_on_noisy_inputs`
(scale, mask, dropped chunk).

Both tests run the per-row pass with `attn_split.rows_x` pinned off
(`attn_partial_bda`) and on (`attn_partial_bda_rx`), whatever the device's row
says, each held to the same bound. The route counts and figures below are of the
off setting alone.

- `attn_partial_mrows_small_rows_deep_matches_host_reference`: 3, 4, 8 and 11
  rows over 8192 and 8269 keys, three routes against an f64 reference with
  planted dominant keys (72 printed route-cases); worst error
  3.0131522654741616e-6 on all three routes, under per-case bounds of
  3.529484474792418e-4 to 4.394232071204823e-3. Red, at rows=3, kv=8192,
  16/8/128 over a bound of 2.98958740950012e-3 (the bound before the `exp`
  slack, below), with the reference perturbed: the mask one position long, max
  error 1.1788124492176535e0; the scale 1% off, 1.570868559500731e-1; the head
  mapping `h % nkv`, 3.262865520198078e0; each restored after.
- `attn_partial_mrows_matches_per_row_route_on_noisy_inputs`, the tighter check:
  `attn_partial_mrows_c256_bda` against `attn_partial_bda` on the same noisy
  inputs (rows 3 to 7, 8269 and 16449 keys, three seeds, hd 128 with 16/8 and
  32/8 heads and hd 64 with 8/2, 90 cases), each element's difference held to a
  bound built from the f64 weights (`2 A (gamma_a + gamma_b) + 2 S`: each
  route's summation depth, chunk plus combine plus the `exp` and division slack
  (`EXP_ULPS`, which includes `DIV_ULPS`), over the weighted sum of `|v|`, and
  the first-order effect of the score's own rounding error). Verdict: green. The
  largest `|d|` is 6.822e-3 of its bound, the largest ulp distance on outputs
  above 0.25 is 20, and the largest per-case `|z|` of the signed mean of mrows
  minus per-row is 2.80 (the assertion is 4); pooled over the 90 cases that z is
  +1.44. Both routes share the inputs and `attn_combine.comp`, so a bias they
  share cancels in that difference, and that asserted mean test is the check
  that the rows-batched kernel is no more biased than the per-row route.
- **Observation, not asserted:** each route's signed mean error against the f64
  reference, pooled over the 90 cases by inverse variance: mrows -3.748e-9 +-
  1.1e-9, per-row -5.808e-9 +- 9.9e-10 (both negative, each a few standard
  errors from zero, about 0.03 to 0.05 of an f32 ulp at 1). A small bias against
  f64 is legitimate (Vulkan allows `exp` an error of `3 + 2|x|` ULP), so no
  assertion rests on it. The test prints the per-case values.
- Red cases of that test, failing at rows=3, kv=8269, 16/8/128, seed 1: the
  per-row output times `1 + 2^-10` standing in for mrows, `|d|` 7.121 times its
  bound (z +670.03); the mrows mask one key too long, 4.773 times; one 256-key
  chunk dropped from mrows, 150.8 times; each restored after. The pair test's
  red runs ran with `EXP_ULPS` at 43, so today's bound (46) is slightly looser:
  the rows=3 kv=8269 16/8/128 seed=1 `max |d|/bound` was 2.070e-3 in a green run
  at 43 and is 2.064e-3 in the final run, 0.29% looser, which scales the reds'
  ratios down by that much (the mask 4.773 to 4.759). The first test's red runs
  ran with no `exp` slack, over a bound of 2.98958740950012e-3 against today's
  3.0389418851295017e-3 (rows=3 kv=8192 16/8/128), 1.7% looser. Against today's
  bounds every red still fails by at least 4.7 times its bound (the smallest is
  the pair mask, 4.759). The check does not claim to see an error under about
  `2^-11` relative in one element, or a bias under a few standard errors of the
  rounding noise.
- This test says the kernel's output matches the per-row route within rounding
  and its difference from it is not biased; it does not explain why the
  model-level decode KL at ub 4 with the row is the highest in the sweep. The
  arithmetic differences found in the two shaders (`attn_partial_mrows.comp`,
  `attn_partial.comp`, the same `attn_combine.comp`) are the chunk (a fixed 256
  against the adaptive one, so a different number of combine terms) and the V
  accumulation depth that follows from it; no f16 rounding, scale placement or
  `exp` variant differs. Whether the two `subgroupAdd` forms lower to the same
  reduction order was not checked (no ISA dump).

Recorded 2026-12-01 and 2026-12-02, from deep runs on devices the rows were not
set from:

- **Run on the RADV box (2026-12-02).** `gpu_deep_tolerance_*`,
  `INFR_DEV=Vulkan0`, RX 7900 XTX under Mesa RADV 26.3.1, one test at a time:
  gemma-3-1b and Qwen3-0.6B pass; Qwen3.5-0.8B skips (not in this box's HF
  cache). Qwen3-0.6B at 16,449 prompt tokens, both configurations:
  - Float: worst KL 7.28e-5 (decode), top-k cosine 0.999929, top-1 122 of 122 in
    the prefill and 32 of 32 in the decode above a 0.25-nat margin.
  - KvQ8: worst KL 2.86e-2 prefill and 2.47e-2 decode, cosine 0.9886/0.9764,
    top-1 97 of 97 and 29 of 29 above a 1-nat margin (one miss at a 0.219-nat
    margin). So the loose KvQ8 row holds on RADV as it does on the AMD Windows
    driver.
- **The Raphael iGPU under RADV, partly (2026-12-02).** `INFR_DEV=Vulkan1`, the
  same test, Qwen3-0.6B at 16,449 prompt tokens. The Float configuration passes:
  worst KL 4.52e-5 prefill and 2.16e-5 decode, cosine 0.9999787/0.9999806, logit
  deviation 8.66e-4/1.12e-3, top-1 122 of 122 and 32 of 32.
- **Run on the Intel laptop (2026-12-01).** `gpu_deep_tolerance_*` on `main` at
  `83f34846` or later, one test at a time:
  - **Intel Xe1** (`INFR_DEV=Vulkan0`, Mesa ANV 26.3.1): gemma-3-1b and
    Qwen3.5-0.8B pass.
    - gemma-3's worst KL is 1.56e-5 Float (decode) and 1.08e-3 Int8 (decode).
    - Qwen3.5's worst is 5.1e-7 Float (prefill) and 9.47e-4 Int8 (decode).
    - Qwen3-0.6B skips: "the deep case needs 13.4 GB of host memory … 11.5 GB
      available" on the 15 GiB laptop.
  - **NVIDIA MX550** (`INFR_DEV=Vulkan1`, 620.73.04): gemma-3-1b and
    Qwen3.5-0.8B pass.
    - gemma-3's worst KL is 2.72e-5 Float and 4.59e-2 Int8 (prefill).
    - Qwen3.5's worst is 8.8e-7 Float and 4.12e-3 Int8.
    - Qwen3-0.6B fails without being scored, after its 16K CPU reference had
      taken 3437.8 s: "prompt 16449 + gen 0 exceeds the session KV capacity
      5120". The card's placement clamps that model's context to 5120. It now
      skips in under a second instead (`gate::capacity_verdict`).
  - Neither device showed a "tail without a chunk boundary" line. The only line
    the deep verdict reports as not exercised is its greedy check.
  - The laptop's CPU took 883.9 s for gemma-3's 16K reference and 793.7 s for
    Qwen3.5's.

**Not covered.** The deep rows were measured on two GPUs of one machine, without
forced wave64 or the tuning rows off; Qwen3-1.7B, Llama-3.2-1B, LFM3, ERNIE and
the MoE models have no deep rows; the int8 kernels at `SMALL_UBATCH`, the static
decode and the greedy check do not run at depth.
[`deep-tolerance-gaps`](../backlog/deep-tolerance-gaps.md) keeps the list.

**The past-16k shared-memory overrun.** 5b2206d3's `sc[GQA_G * 512]` was indexed
past its end beyond 16k keys: silent wrong output on RADV, a lost device on
NVIDIA. afafc120 caps the decode chunk at `SC_MAX`.

### Qwen3-0.6B at 32k on RDNA3 against the 16k rows (2026-12-27)

RX 7900 XTX (`Vulkan0`), RADV Mesa 26.3.3, release build of `e1a9bd342`,
`qwen3-0.6b` Q4_K_M, `measure_gpu_tolerance` at `INFR_TOL_DEPTH` 16384 and 32768
with `INFR_TOL_REFCACHE=on`, one run per cell. The bounds are the 16k
`DEEP_TABLE` rows. No emulated score.

**Int8 (`gpu`), d32768.** Prefill KL max and mean (bounds 4.0e-2, 2.4e-3):

| Chunk height and setting            | KL max  | mean KL | Ranked above (bound 1) | Attention kernel           |
| ----------------------------------- | ------- | ------- | ---------------------- | -------------------------- |
| ub 4                                | 2.71e-2 | 2.82e-3 | 2                      | `attn_flash_own_fold_bm16` |
| ub 5                                | 2.20e-2 | 2.67e-3 | 2                      | `attn_flash_own_fold_bm16` |
| ub 6                                | 1.70e-2 | 2.47e-3 | 2                      | `attn_flash_own_fold_bm16` |
| ub 7                                | 2.28e-2 | 2.86e-3 | 1                      | `attn_flash_own_fold_bm16` |
| default                             | 6.76e-5 | 1.15e-5 | 0                      | `attn_flash_sg`            |
| ub 5, `mmv_mrow.prefill_int8=false` | 9.04e-5 | 9.30e-6 | 0                      | `attn_flash_own_fold_bm16` |

- Besides these, decode at ub 5 ranks 3 above, and at ub 6 its logit deviation
  is 2.907e-2 (2.9e-2). Every other check at these heights is inside.
- Float activations in the multi-row Linears (`mmv_mrow.prefill_int8=false`) put
  ub 5 inside every bound, so the excess comes through the int8 multi-row GEMV.
- At ub 5, other attention routes (the few-rows row off, the fold off, forced
  `attn_partial_mrows`) read a prefill mean KL of 2.27e-3 to 2.60e-3: none
  removes the excess, and the few-rows row (2.67e-3) is no longer better than
  the route without it (2.60e-3).
- Guesses, not checked: this is the cost of int8 activations and not a broken
  kernel, and the default chunk height is inside because its large chunks take
  the float warp GEMMs.

**Float (`gpu-float`), the flash fold with and without `attn_flash.fresh_acc`.**
D is the shipped default. A is `fresh_acc` with `radv-rdna3-flash-gqa-fold` and
`radv-rdna3-flash-few-rows` disabled, B is `fresh_acc` with both on. Worst KL
max / mean KL over ub 2 to 8, 16 and the default (bounds 2.0e-4, 1.4e-5):

| Arm | 32k prefill       | 32k decode        | 16k prefill       | 16k decode        |
| --- | ----------------- | ----------------- | ----------------- | ----------------- |
| D   | 4.83e-4 / 1.61e-5 | 1.54e-4 / 2.24e-5 | 1.18e-4 / 5.64e-6 | 1.29e-4 / 6.97e-6 |
| A   | 4.83e-4 / 1.61e-5 | 1.13e-4 / 1.84e-5 | 1.33e-4 / 5.21e-6 | 5.94e-5 / 5.10e-6 |
| B   | 4.83e-4 / 1.68e-5 | 1.53e-4 / 1.74e-5 | 9.95e-5 / 4.90e-6 | 5.78e-5 / 4.64e-6 |

- At 16k every cell of every arm is inside every bound.
- At 32k all three arms are over, with or without the fold or `fresh_acc`. B is
  worse than A only in prefill mean KL.
- The 32k prefill KL max comes from ub 2, where the three arms all run
  `attn_partial_bda` (also cosine 0.999604, logit deviation 4.54e-3).
- The shipped default at ub 8 reads 2.10e-4 KL max.

### Int8 at 16k on the Raphael under AMD's Windows driver

Raphael iGPU, `gpu` (int8), 16,449 prompt tokens. A commit names a build by the
commit it landed as. No emulated score.

**Qwen3.5-0.8B**, `gpu_deep_tolerance_qwen35`, `driver_version=0x800161`. The
bound on the prefill's top-k cosine is 0.991800:

| Prefill, int8      | `70cb7b8e`        | `25e1b4a2e`       |
| ------------------ | ----------------- | ----------------- |
| worst top-k cosine | 0.990054 at 16376 | 0.997796 at 16328 |
| mean KL            | 4.74e-4           | 5.00e-4           |
| verdict            | fail              | pass              |

The pass is not a fix: the mean is slightly worse and only the worst position
moved.

**Qwen3-0.6B**, `gpu_deep_tolerance_qwen3`, driver 26.12.1 (2026-12-28). Decode,
32 rows of one prompt, KL against the same CPU reference; the bounds are 4.0e-2
on the worst and 2.4e-3 on the mean. `INFR_TOL_ROWS=1` on
`measure_gpu_tolerance` prints each row. The last two columns are the
`11c083cd8` build with `rmsnorm.fuse_q8=false`, and with a prefill ubatch of 96
(`INFR_TOL_UBATCH=96`):

| Decode, int8, KL   | `70cb7b8e` | `11c083cd8` | `fuse_q8=false` | ubatch 96 |
| ------------------ | ---------- | ----------- | --------------- | --------- |
| worst              | 1.386e-2   | 4.401e-2    | 2.185e-2        | 3.411e-2  |
| position 16468     | 8.740e-4   | 2.928e-3    | 7.734e-5        | 3.017e-2  |
| mean               | 1.364e-3   | 2.307e-3    | 1.179e-3        | 2.654e-3  |
| mean without 16461 | 9.605e-4   | 9.620e-4    | 5.121e-4        | 1.639e-3  |
| median             | 1.355e-4   | 7.965e-5    | 7.827e-5        | 7.708e-5  |
| verdict            | pass       | fail        | pass            | fail      |

- The worst row is position 16461 in every run. The shipped build fails on it;
  its mean is just under the bound. At ubatch 96 the worst is inside and the
  mean is over, with a second high position, 16468. `fuse_q8=false` passes on
  both.
- The switch takes `rmsnorm_q8` and `rmsnorm_wide_q8` out of the run (checked in
  the kernel list), and all 128 prefill rows print the same KL. The model's
  one-row norms, 1024 wide, take `rmsnorm_wide_q8` with the fusion and the
  narrow `rmsnorm` without, which add the squares in another order, while
  prefill rows take the narrow build either way
  ([`rmsnorm-q8-wide-sum-order`](../backlog/rmsnorm-q8-wide-sum-order.md)).
- Against the shipped build, the KL is lower with the switch in 17 of the 32
  rows, and at ubatch 96 in 15.
- So the verdict is marginal on both figures under this driver. The fused norm's
  sum order accounts for the failure at 16461 on this prompt, and the median
  does not move between the three `11c083cd8` runs. The rest of the rise against
  `70cb7b8e` with the fusion off (1.386e-2 to 2.185e-2) is unexplained. All of
  it rests on one prompt.

The same card under RADV (Mesa 26.3.3) at `1a45735d4` passed: int8 decode worst
1.5851e-2 at 16476, `KvQ8` worst 4.2177e-2 at 16461.

On the AMD Windows driver, `KvQ8`'s worst decode KL fell from `70cb7b8e` to
`11c083cd8` (1.291e-1 to 8.232e-2) while its mean without 16461 rose (9.03e-4 to
1.44e-3). A repeat gave the `70cb7b8e` worst, 1.291e-1, to every printed digit;
the `11c083cd8` figures rest on one run. The float configurations pass.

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
The prompts, the number of decode steps and the limits are the tests'. On a
switched card (`tolerance::switch_over`), and under YaRN, the shadow gate
replaces the rows, as in the tests: each row limit is printed with its measured
value and marked `not binding` (`"binding": false` in `--json`), and the verdict
is the shadow gate's, the greedy check's and the harness's.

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
lines: "The precision report" above); then the greedy check's token counts and
its generations' precision report; then, when anything failed, the evaluation's
own description of each failure (the position, the prompt); then what the
verdict does not cover on this device and model; then the verdict. The verdict
is the evaluation's failure list, the one the tests assert empty, so a failure
with no line of its own (a row that could not be scored, a chained decode that
left other KV behind) still fails the command and is listed. **What was not
exercised** is part of the verdict block, not a log line: where a greedy
configuration's run allowed no chain (an integrated GPU, or a device whose
submit splitter armed during the run) no chained decode exists to compare, and a
PASS there says so right above itself, naming the bound and the splitter's cap;
a model that takes no batched prefill, a routed-expert model's greedy tokens,
and an Int8 run (`gpu`, `gpu-ub32`) that scored no int8-activation kernel in
either phase — the dispatch report it records, where it records one, names none,
either because `caps.i8_dot` is off (`kernels.vulkan.i8_dot`, or a device
without the dot) or because every int8 route is off by tuning — whose Int8 row
the float kernels then met, are named the same way (`not_exercised` in the
JSON). The check is per run, not per phase: a run whose prefill scores int8 and
whose decode scores float is not named. The log goes to stderr; `RUST_LOG=debug`
adds every prompt's values.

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
(`docs/kernel-tuning.md`, "`attn_split.decode_min_chunk` and `gemv.kq_fma`,
forced"): each parameter alone moves the values and stays inside the rows; they
were taken before the report gained its row, file, override and not-exercised
lines, the other four after.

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

| Test                                           | Model file                  | Path                                                                             | Here    | Why it stays                                                                                                                                                                                                                               |
| ---------------------------------------------- | --------------------------- | -------------------------------------------------------------------------------- | ------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `gpu_seam_kv_q8_tracks_cpu`                    | Qwen3-0.6B Q4_K_M           | the q8_0 KV cache, coupled and on one side only                                  | ran     | Only the coupled cache has a row (KvQ8, which the gate and the greedy check run); the one-sided ones have none                                                                                                                             |
| `gpu_seam_kv_formats_track_cpu`                | Qwen3-0.6B Q4_K_M           | every other KV cache format                                                      | ran     | No row below 8 bits, and turbo3's distance is unexplained ([`tolerance-gate-blind-spots`](../backlog/tolerance-gate-blind-spots.md))                                                                                                       |
| `gpu_seam_int8_prefill_tracks_cpu`             | Qwen3-0.6B Q4_K_M           | the int8 cooperative-matrix K-quant prefill GEMM, with a check that it ran       | skipped | Skips because that GEMM does not run under RADV (the `gemm_i8cm_kq` RADV paragraph in `docs/kernel-tuning.md`), not for a missing file. Qwen3's Int8 row scores the same prefill wherever the kernel runs, which could not be checked here |
| `gpu_seam_matches_cpu_ernie4_5_moe`            | ERNIE-4.5-21B-A3B Q4_K_M    | a real MoE model's prefill, last row                                             | ran     | No real MoE row ([`tolerance-gate-blind-spots`](../backlog/tolerance-gate-blind-spots.md))                                                                                                                                                 |
| `gpu_seam_matches_cpu_qwen35moe`               | Qwen3.6-35B-A3B             | the same on the DeltaNet skeleton                                                | skipped | [`vocab-cosine-tests`](../backlog/vocab-cosine-tests.md)                                                                                                                                                                                   |
| `gpu_seam_matches_cpu_diffusion_gemma`         | DiffusionGemma-26B-A4B      | causal prefill, last row                                                         | skipped |                                                                                                                                                                                                                                            |
| `gpu_seam_matches_cpu_diffusion_gemma_denoise` | DiffusionGemma-26B-A4B      | a canvas denoise step                                                            | skipped | A forced run does not drive a denoise step                                                                                                                                                                                                 |
| `gpu_seam_matches_cpu_bitnet`                  | bitnet-b1.58-2B-4T (`i2_s`) | prefill at 6, 64 and 512 tokens, last row, with top token and largest difference | skipped | That run predates this form of the test. No row (`docs/models/bitnet.md`)                                                                                                                                                                  |
| `gpu_seam_matches_cpu_deepseek2`               | DeepSeek-V2-Lite            | MLA attention and MoE prefill, last row                                          | skipped |                                                                                                                                                                                                                                            |
| `gpu_prefill_matches_llama_debug_dump`         | a llama.cpp dump's model    | prefill against llama.cpp's logits                                               | skipped | Skips without `INFR_LLAMA_DUMP`. Not a comparison with the CPU: llama.cpp comparisons stay tolerance-based (`internals/math.md`, "What stays tolerance-based")                                                                             |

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

## MoE routing, int8 against float

Measured 2026-11-25
([`tolerance-gate-blind-spots`](../backlog/tolerance-gate-blind-spots.md),
[`spilled-kv-prefill-chunk`](../backlog/spilled-kv-prefill-chunk.md) item 2 at
`3c15a6ad`): on ERNIE-4.5-21B-A3B the shipped int8 runs select other experts
than the CPU reference at margins up to twice a uniform share, the int8-free
ones at margins a thousand times smaller. The question was whether routing on
float activations, with everything else as shipped, closes that gap.

**The router already runs on float activations; nothing int8 touches it.** Read
in the code:

- **The router's GEMV is never an int8 kernel on Vulkan.** Every site that
  dispatches it (`moe_route` in the Vulkan adapter's `adapter/lower/moe.rs`, the
  batched and the small-m branches of `moe_ffn` in `adapter/lower/moe/`
  (`batched.rs`, `small_m.rs`), and `execute_paged_moe` in
  `adapter/paged_moe.rs`) chooses by the router weight's dtype between
  `Recorder::linear_native` (the SG, RM and plain dequantizing GEMVs, on f32
  activations), `linear_f32` and `linear` (f16 weight). None of them goes
  through `quant_q8` or an int8 tier (`quant_linear`'s), whatever the router's
  dtype.
- **Both models ship the router as F32** (`ffn_gate_inp.weight`: `[2560, 64]` on
  ERNIE, `[2048, 128]` on Qwen3-30B-A3B, read off the files' headers).
  llama.cpp's quantizer leaves that tensor in whatever type it had
  (`llama-quant.cpp`: "do not quantize expert gating tensors"); it does not make
  it F32. The F32 router takes `native_gemv_f32_v4` for a decode row and
  `native_gemv_f32_mrow8_v4` (`native_gemv_f32_mrow4_v4` up to four rows) for a
  prefill chunk, in the shipped and the Float configurations alike: the kernel
  lists `INFR_TOL_ROWS=1` prints have the same router kernels in both
  (`native_gemv_f32_mo` takes the decode row where `gemv.kq_fma` is on). The
  dtype is not why it is float: a quantized router would take `linear_native`,
  float activations too. Kernel lists were read for both models: ERNIE on both
  GPUs, Qwen3-30B-A3B on the integrated GPU (the second round's runs, below).
- **Its input is the float hidden state.** `router_x` is `hn`, the f32 RMSNorm
  output of the residual stream the routed experts read too (the MoE arm of
  `crates/infr-llama/src/seam/runner/ffn.rs`). The experts quantize their own
  copy of it afterwards (`quant_q8_gather`, the batched prefill path); the
  router reads it before that. So "the router on the pre-quantization hidden
  state" is what ships as well.
- **The CPU production path routes in float on these files too.**
  `infr_cpu::moe::router_logits` takes its activation form from
  `expert_acts_kind`: an F32 router is `ActsKind::Raw`, f32 activations. A Q4_K,
  Q5_K, Q6_K or Q8_0 router would route on int8 activations there
  (`ActsKind::Super`; a Q5_0 one, or a Q8_0 one whose width is not a multiple of
  256, on `ActsKind::Blk32`) and on float ones on Vulkan: read in the code, not
  run, since neither file has one.

So the candidate change, the router's GEMV on a float-activation kernel with
everything else int8, is the shipped behaviour, and a switch for it would select
no other kernel on either model; none was built. The int8 error reaches the
routers through the hidden state, from the int8 kernels upstream of them. Which
ones those are differs by device (the kernel lists of the shipped against the
Float runs, ERNIE):

- **RX 7900 XTX**: the dense decode GEMVs (`native_mmv_mrow_q4k_*`,
  `native_mmv_mrow_q6k_*`: the attention projections, the shared expert, ERNIE's
  dense first layer; prefill chunks up to 16 rows take them too) and the routed
  experts' batched prefill GEMM (`native_gemm_mmq_q4k_xp32w`,
  `native_gemm_mmq_q6k_xp32w` on `quant_q8_gather`). Taller dense prefill chunks
  take the f16 cooperative-matrix GEMMs (`native_gemm_warp_*`) in both classes,
  and the routed experts' decode GEMVs (`native_idm_q4k`, `native_idm_q6k_sg2`)
  are float in both.
- **The integrated GPU**: the same, plus the dense prefill GEMM
  (`native_gemm_mmq_q4k_streamed`, `native_gemm_mmq_q5k`,
  `native_gemm_mmq_q6k_streamed`). `nc_gemm_choice` gives it the int8 `mmq` tile
  whenever `i8_dot` is on and `gemm.mmq` is on; with
  `kernels.vulkan.mmq_fallback` off it returns no tile and the dense prefill
  takes the float GEMVs (`linear_native_routed_at`).

**The configurations measured** (`measure_gpu_tolerance`; the last four are
`DIAGNOSIS_CONFIGS` in `crates/infr-llama/tests/support/forced.rs`, scored by no
gate, all at the 32-row prefill chunk so every chunk fits the small-batch MoE
path, and all with the packed int8 dot set on over a table row):

- `gpu`, `gpu-ub32`: shipped, int8 (the router float, as above).
- `gpu-float`, `gpu-float-ub32`: every int8 kernel off (the Float class).
- `gpu-ub32-moe-float`: the routed experts on their float per-row GEMVs at every
  row (`moe.small_m` at the chunk height, `moe.int8_experts` off), every dense
  `Linear` on int8.
- `gpu-ub32-dense-float`: the dense `Linear`s off the int8 kernels their own
  switches name, `i8_dot` on, so the routed experts keep the int8 batched GEMM
  (and the integrated GPU its int8 dense prefill GEMM).
- `gpu-ub32-both-float`: both of those. On the RX 7900 XTX that runs no int8
  kernel and measures what `gpu-float-ub32` does, figure for figure; on the
  integrated GPU it leaves the dense prefill GEMM on int8 alone.
- `gpu-ub32-both-float-nofallback`: `gpu-ub32-both-float` with
  `kernels.vulkan.mmq_fallback` off, so the integrated GPU's dense prefill takes
  the float GEMVs; `i8_dot` stays on. Run on the integrated GPU only (a second
  round the same day): its kernel list is the Float run's, kernel for kernel, on
  both models, and no int8 kernel is built.

That a configuration runs the kernels it names was read off its kernel list
(`INFR_TOL_ROWS=1`: ERNIE, one prompt, each device; the second round, both
models, the integrated GPU), not asserted by a test.

**Measured 2026-11-25**, Linux 7.3.5-arch1-1, Mesa RADV 26.3.1, headless, both
GPUs of the Linux machine (`Vulkan0` RX 7900 XTX, `Vulkan1` the integrated GPU),
native lanes, tuning rows on, no knob but `INFR_DEV` and the harness's own; the
gate's three prompts and `N_DECODE` forced decode steps, every logit row scored
(326 positions on ERNIE, 319 on Qwen3-30B-A3B) and every router of every fed
position compared (8802 selections on ERNIE's 27 routed layers, 15312 on
Qwen3-30B-A3B's 48). A uniform share is 1.6e-2 of selection probability among
ERNIE's 64 experts and 7.8e-3 among Qwen3-30B-A3B's 128.

- **Forced**: tokens and expert selections the reference's
  (`Op::MoeFfn::expert_ids`); "differ" counts the run's own routers
  (`Op::MoeRoute`) selecting another set, with the widest reference margin among
  them, and the KL is the arithmetic alone: worst and mean from position 2 on,
  then the worst of the first two positions.
- **Unforced** (`INFR_TOL_OWN_ROUTING=1`): the run follows its own routers, as a
  user's does, still on the reference's tokens; its KL and top-1 agreement
  (argmax equal to the reference's, over every position, no near-tie exclusion)
  are what that routing costs on top.
- **CPU production** is scored the same way on the same rows (`cpuprod`), forced
  and unforced; it runs on the CPU, so its row is the same in both device
  tables.

Commands (one GPU process at a time; `INFR_DEV=Vulkan1` for the second device,
`INFR_TOL_MODELS=qwen3-30b-moe` for the second model, and
`INFR_TOL_OWN_ROUTING=1` for the unforced half):

```text
INFR_DEV=Vulkan0 INFR_TOL_MODELS=ernie-21b-moe \
  INFR_TOL_ONLY=gpu,gpu-ub32,gpu-float,gpu-float-ub32,gpu-ub32-moe-float,gpu-ub32-dense-float,gpu-ub32-both-float \
  cargo nextest run -p infr-llama --release --test gpu_tolerance --run-ignored all \
  --no-capture -E 'test(measure_gpu_tolerance)'
```

The second round (`Vulkan1`, both models, forced and unforced) ran
`INFR_TOL_ONLY=gpu-ub32,gpu-float-ub32,gpu-ub32-both-float,gpu-ub32-both-float-nofallback`
with `INFR_TOL_ROWS=1`; the three configurations it shares with the first round
measured the same figures in both.

Each cell sums the three prompts (selections) or takes their worst (widest
margin, worst KL); the mean is over every position from 2 on.

ERNIE-4.5-21B-A3B, `Vulkan0` (8802 selections):

| Configuration            | Forced: differ (widest) | Forced KL, worst / mean | First rows | Unforced: differ (widest) | Unforced KL, worst / mean | Unforced top-1 |
| ------------------------ | ----------------------- | ----------------------- | ---------- | ------------------------- | ------------------------- | -------------- |
| CPU production           | 1003 (1.5e-2)           | 3.3e-2 / 2.1e-3         | 1.1e-2     | 1300 (1.6e-1)             | 1.1e-1 / 4.1e-3           | 315/326        |
| `gpu` (int8)             | 242 (1.7e-3)            | 3.6e-3 / 1.4e-4         | 1.2e-3     | 417 (6.5e-3)              | 1.4e-2 / 6.5e-4           | 324/326        |
| `gpu-ub32` (int8)        | 247 (1.7e-3)            | 3.6e-3 / 1.3e-4         | 1.1e-3     | 429 (6.5e-3)              | 1.4e-2 / 6.2e-4           | 322/326        |
| `gpu-float` (Float)      | 12 (1.5e-5)             | 4.6e-6 / 5.1e-7         | 1.1e-6     | 56 (3.2e-3)               | 6.8e-3 / 7.8e-5           | 324/326        |
| `gpu-float-ub32` (Float) | 18 (2.7e-5)             | 6.1e-6 / 5.9e-7         | 1.1e-6     | 61 (4.6e-3)               | 6.8e-3 / 7.5e-5           | 326/326        |
| `gpu-ub32-moe-float`     | 88 (1.7e-3)             | 9.9e-4 / 3.2e-5         | 2.0e-6     | 193 (9.1e-3)              | 6.7e-3 / 1.7e-4           | 326/326        |
| `gpu-ub32-dense-float`   | 192 (7.2e-4)            | 3.6e-3 / 1.0e-4         | 1.1e-3     | 353 (4.6e-3)              | 1.5e-2 / 6.3e-4           | 323/326        |
| `gpu-ub32-both-float`    | 18 (2.7e-5)             | 6.1e-6 / 5.9e-7         | 1.1e-6     | 61 (4.6e-3)               | 6.8e-3 / 7.5e-5           | 326/326        |

ERNIE-4.5-21B-A3B, `Vulkan1` (8802 selections):

| Configuration                    | Forced: differ (widest) | Forced KL, worst / mean | First rows | Unforced: differ (widest) | Unforced KL, worst / mean | Unforced top-1 |
| -------------------------------- | ----------------------- | ----------------------- | ---------- | ------------------------- | ------------------------- | -------------- |
| CPU production                   | 1003 (1.5e-2)           | 3.3e-2 / 2.1e-3         | 1.1e-2     | 1300 (1.6e-1)             | 1.1e-1 / 4.1e-3           | 315/326        |
| `gpu` (int8)                     | 425 (3.2e-2)            | 1.3e-2 / 4.3e-4         | 1.7e-3     | 674 (5.2e-2)              | 3.1e-2 / 1.2e-3           | 322/326        |
| `gpu-ub32` (int8)                | 434 (1.3e-2)            | 1.3e-2 / 4.6e-4         | 1.7e-3     | 680 (2.1e-2)              | 3.1e-2 / 1.3e-3           | 322/326        |
| `gpu-float` (Float)              | 8 (5.7e-6)              | 3.8e-6 / 1.6e-7         | 1.5e-7     | 49 (1.5e-3)               | 2.7e-3 / 3.4e-5           | 324/326        |
| `gpu-float-ub32` (Float)         | 13 (1.1e-5)             | 3.8e-6 / 1.7e-7         | 1.5e-7     | 57 (3.2e-3)               | 2.7e-3 / 3.7e-5           | 324/326        |
| `gpu-ub32-moe-float`             | 375 (3.2e-2)            | 4.3e-3 / 3.7e-4         | 1.6e-3     | 679 (1.4e-1)              | 1.6e-2 / 1.2e-3           | 324/326        |
| `gpu-ub32-dense-float`           | 413 (1.3e-2)            | 1.3e-2 / 4.4e-4         | 1.7e-3     | 699 (2.1e-2)              | 3.1e-2 / 1.4e-3           | 322/326        |
| `gpu-ub32-both-float`            | 353 (3.2e-2)            | 4.3e-3 / 3.5e-4         | 1.6e-3     | 669 (1.4e-1)              | 1.0e-2 / 1.2e-3           | 325/326        |
| `gpu-ub32-both-float-nofallback` | 13 (1.1e-5)             | 3.8e-6 / 1.7e-7         | 1.5e-7     | 57 (3.2e-3)               | 2.7e-3 / 3.7e-5           | 324/326        |

Qwen3-30B-A3B, `Vulkan0` (15312 selections):

| Configuration            | Forced: differ (widest) | Forced KL, worst / mean | First rows | Unforced: differ (widest) | Unforced KL, worst / mean | Unforced top-1 |
| ------------------------ | ----------------------- | ----------------------- | ---------- | ------------------------- | ------------------------- | -------------- |
| CPU production           | 1135 (1.8e-2)           | 5.2e-2 / 2.9e-3         | 1.1e-2     | 1957 (4.7e-2)             | 1.0e-1 / 4.7e-3           | 307/319        |
| `gpu` (int8)             | 339 (6.0e-4)            | 2.2e-3 / 1.8e-4         | 3.8e-2     | 974 (1.7e-2)              | 1.4e-2 / 9.1e-4           | 318/319        |
| `gpu-ub32` (int8)        | 344 (5.8e-3)            | 2.0e-3 / 1.8e-4         | 3.8e-2     | 1135 (4.1e-2)             | 2.1e-2 / 1.1e-3           | 312/319        |
| `gpu-float` (Float)      | 23 (3.4e-4)             | 5.8e-6 / 4.4e-7         | 1.2e-5     | 377 (2.2e-2)              | 8.7e-3 / 2.6e-4           | 319/319        |
| `gpu-float-ub32` (Float) | 20 (3.4e-4)             | 5.8e-6 / 4.5e-7         | 1.2e-5     | 304 (2.2e-2)              | 1.7e-2 / 2.3e-4           | 319/319        |
| `gpu-ub32-moe-float`     | 124 (6.0e-4)            | 1.7e-3 / 8.4e-5         | 1.8e-5     | 549 (2.2e-2)              | 1.7e-2 / 4.5e-4           | 319/319        |
| `gpu-ub32-dense-float`   | 280 (5.8e-3)            | 2.0e-3 / 9.6e-5         | 3.8e-2     | 1132 (4.1e-2)             | 2.1e-2 / 1.1e-3           | 313/319        |
| `gpu-ub32-both-float`    | 20 (3.4e-4)             | 5.8e-6 / 4.5e-7         | 1.2e-5     | 304 (2.2e-2)              | 1.7e-2 / 2.3e-4           | 319/319        |

Qwen3-30B-A3B, `Vulkan1` (15312 selections):

| Configuration                    | Forced: differ (widest) | Forced KL, worst / mean | First rows | Unforced: differ (widest) | Unforced KL, worst / mean | Unforced top-1 |
| -------------------------------- | ----------------------- | ----------------------- | ---------- | ------------------------- | ------------------------- | -------------- |
| CPU production                   | 1135 (1.8e-2)           | 5.2e-2 / 2.9e-3         | 1.1e-2     | 1957 (4.7e-2)             | 1.0e-1 / 4.7e-3           | 307/319        |
| `gpu` (int8)                     | 564 (1.7e-2)            | 3.3e-3 / 4.4e-4         | 3.8e-2     | 1341 (4.1e-2)             | 2.2e-2 / 1.6e-3           | 313/319        |
| `gpu-ub32` (int8)                | 574 (1.7e-2)            | 3.4e-3 / 4.1e-4         | 3.9e-2     | 1447 (2.2e-2)             | 1.6e-2 / 1.6e-3           | 313/319        |
| `gpu-float` (Float)              | 11 (2.4e-5)             | 2.9e-6 / 1.5e-7         | 6.7e-8     | 317 (2.2e-2)              | 5.0e-2 / 3.9e-4           | 319/319        |
| `gpu-float-ub32` (Float)         | 14 (2.4e-5)             | 4.0e-6 / 1.5e-7         | 6.7e-8     | 315 (2.2e-2)              | 5.0e-2 / 4.4e-4           | 319/319        |
| `gpu-ub32-moe-float`             | 434 (1.4e-2)            | 4.7e-3 / 3.5e-4         | 1.2e-3     | 1248 (3.7e-2)             | 1.6e-2 / 1.3e-3           | 315/319        |
| `gpu-ub32-dense-float`           | 534 (5.8e-3)            | 3.4e-3 / 3.3e-4         | 3.9e-2     | 1407 (2.2e-2)             | 1.6e-2 / 1.5e-3           | 315/319        |
| `gpu-ub32-both-float`            | 389 (1.6e-3)            | 4.7e-3 / 2.7e-4         | 1.0e-3     | 1200 (3.4e-2)             | 1.4e-2 / 1.2e-3           | 316/319        |
| `gpu-ub32-both-float-nofallback` | 14 (2.4e-5)             | 4.0e-6 / 1.5e-7         | 6.7e-8     | 315 (2.2e-2)              | 5.0e-2 / 4.4e-4           | 319/319        |

What the numbers say:

- **Routing on float activations is already what ships, so it closes nothing.**
  The gap between the shipped and the Float runs is the hidden state the router
  is given. Forced along the reference's routing, Float runs select differently
  at 8 to 23 selections, at margins up to 2.7e-5 (ERNIE) and 3.4e-4
  (Qwen3-30B-A3B, `Vulkan0`); shipped runs at 242 to 574, at margins up to
  3.2e-2 (ERNIE, `Vulkan1`), twice a uniform share.
- **Which upstream kernels matter depends on the device.** On the RX 7900 XTX
  the routed experts' int8 batched prefill GEMM is the larger share (ERNIE 247
  differing selections to 88 without it, Qwen3-30B-A3B 344 to 124) and the dense
  decode GEMVs the rest (to 192 and 280 without them); without both the run is
  the Float run. On the integrated GPU the dense prefill GEMM (the int8 `mmq`
  tile `nc_gemm_choice` picks while `i8_dot` is on) carries most of it: with the
  other two float, 353 and 389 selections still differ (434 and 574 shipped),
  and with that GEMM off as well (`gpu-ub32-both-float-nofallback`) 13 and 14
  do, the Float run's figures in every column of both tables. The decomposition
  is closed on both devices: those three families are the whole int8 gap. No
  single family is "the router input"; a fix would be per family and per device.
- **Qwen3-30B-A3B's first rows are mostly the routed experts' int8 GEMM.**
  Shipped (`gpu-ub32`), the first two positions measure 3.8e-2 on the RX 7900
  XTX and 3.9e-2 on the integrated GPU (position 0 worst on every prompt, both
  GPUs), three times the CPU production's 1.1e-2; with the routed experts float
  (`gpu-ub32-moe-float`), 1.8e-5 and 1.2e-3. Two candidate causes, neither
  tried: the massive-activation case `docs/internals/cpu-activations.md` fixed
  on the CPU with the outlier split, here in the GPU's `quant_q8` (one scale per
  32 activations, `amax/127`, no split); and `quant_q8.comp` storing each
  block's scale and sum (`dact`, `sact`) as f16.
- **Unforced, a router near tie goes either way even on the Float path**, and
  every later router and row inherits it: Float runs select differently at 49 to
  377 selections and score a worst KL of 2.7e-3 to 5.0e-2 (Qwen3-30B-A3B on
  `Vulkan1`: 5.0e-2 Float against 2.2e-2 shipped). That worst row is prompt 2's
  prefill row at position 163 (`gpu-float`); there the run's routers first part
  from the reference's at layer 16, on a reference margin of 4.1e-6, and nine
  later layers of the same position then select otherwise at margins up to
  2.1e-3, with 194 differing selections at earlier positions of the prompt
  feeding it through the KV. That the row's KL comes from those differences, and
  not from the arithmetic, is inferred (the forced Float runs' worst on that GPU
  is 4.0e-6); no single selection was flipped to show it. Unforced KL measures
  where the near ties fell, not the arithmetic; it is why the gate forces the
  routing. What the user sees is in the top-1 column: shipped 312 to 324 of the
  reference's tokens, Float 319 to 326, CPU production 307 to 315.
- **The CPU production path is further from the reference than the shipped GPU
  on most measures, on both devices**: selections differing, forced (1003 and
  1135 against at most 434 and 574) and unforced (1300 and 1957 against at most
  680 and 1447); worst and mean KL from position 2 on, forced (3.3e-2 and 5.2e-2
  against at most 1.3e-2 and 3.4e-3) and unforced; unforced top-1 (315 and 307
  against at least 322 and 312). Not on every one: the widest forced margin is
  wider on the shipped integrated GPU for ERNIE (3.2e-2 against the CPU's
  1.5e-2) and about level there for Qwen3-30B-A3B (1.7e-2 against 1.8e-2), the
  widest unforced margin is about level for Qwen3-30B-A3B on both GPUs (4.1e-2
  against 4.7e-2), and Qwen3-30B-A3B's first rows are worse on both GPUs
  (above). So the shipped GPU's routing error is not out of line with what the
  CPU already ships; the CPU's own distance is a finding of its own
  ([`tolerance-gate-blind-spots`](../backlog/tolerance-gate-blind-spots.md)).
  Candidate causes, inferred: `quantize_q8` takes one scale per 256 activations
  where `quant_q8.comp` takes one per 32; the outlier split acts only above
  `HI_RATIO`; and the CPU quantizes every K-quant `Linear`, the prefill's
  attention projections included, where the RX 7900 XTX keeps its dense prefill
  on f16 cooperative-matrix GEMMs. **Partly tested** (`cpu_act_quant`'s
  `per_position_against_the_reference`, its own four chat prompts and 8 decoded
  tokens, routing forced, the simulation on dense `Linear`s only, the expert
  banks and the router left float): the CPU reference with its dense activations
  round-tripped through production's rule (`256:2:16:127:1`) measures a mean KL
  from position 2 on of 1.8e-3, 1.9e-3, 4.2e-3 and 8.5e-4 on Qwen3-30B-A3B's
  four prompts (production: 4.0e-3, 2.6e-3, 4.9e-3, 1.9e-3), and through
  32-element blocks (`32:0:0:127`) 3.9e-4, 4.2e-4, 7.6e-4 and 2.7e-4; on ERNIE
  2.8e-3, 2.9e-3, 3.7e-3, 7.8e-4 (production 4.5e-3, 3.7e-3, 3.8e-3, 1.05e-3)
  against 6.3e-4, 4.5e-4, 6.25e-4, 1.4e-4. So the dense `Linear`s' 256-element
  blocks carry much of production's distance and 32-element blocks would cut
  that part three to seven times; the rest is the expert banks, which that
  simulation did not reach (`linear_tap::simulated` was read in `Op::Linear`
  only). Routing selections were not counted in the simulation.

**Cost.** The Float alternative was timed on Qwen3-30B-A3B Q4_K_M, RX 7900 XTX,
2026-11-25, the shipped run and the Float run (the flags below) alternated three
times each, `-r 3`, load average 8 to 13 with a desktop session in use, so not a
quiet window: decode `tg128` 216.8 to 217.4 t/s shipped against 216.9 to 217.2
Float, no difference; prefill `pp512` 3915.8 to 4021.1 t/s shipped against 711.1
to 716.4 Float, about 5.6 times slower, which is the batched expert GEMM not
being taken. Not timed: ERNIE, the integrated GPU, and the routed-experts-float
configuration on its own. Structurally: one router GEMV per routed layer per
token, F32 weights read in full each time, ERNIE 27 of 64 × 2560 (655,360 bytes
each) and Qwen3-30B-A3B 48 of 128 × 2048 (1,048,576 bytes), on
`native_gemv_f32_v4` for a decode row (`native_gemv_f32_mo` under `gemv.kq_fma`)
and `native_gemv_f32_mrow8_v4` for a prefill chunk, in every configuration: no
extra activation pass (the router reads `hn` as it is), and nothing in the
replayed or chained decode or the batched prefill changes for it. The
alternatives that do move routing cost elsewhere: Float turns the dense decode
GEMVs from `native_mmv_mrow_*` to the float `native_*_rm2`/`sg2` builds, and
with `i8_dot` off the routed experts' batched prefill GEMM is not taken at all
(its gate is `i8_dot`), so every prefill chunk goes through the per-row
small-batch path. The A/B for the Float alternative (decode and prefill as
separate runs, `-p 0 -n 128` and `-p 512 -n 0`; one run given both prints the
decode figure only):

```text
INFR_DEV=Vulkan0 infr bench -p 512 -n 128 -r 5 <model.gguf>
INFR_DEV=Vulkan0 infr bench -p 512 -n 128 -r 5 <model.gguf> \
  --set kernels.vulkan.i8_dot=false \
  --set kernels.vulkan.tune.gemm_i8cm_kq.enabled=false \
  --set kernels.vulkan.tune.gemm.mmq=false \
  --set kernels.vulkan.tune.mmv_mw.decode_int8=false \
  --set kernels.vulkan.mrow=false
```

**The routing near tie each option would need** (the table's rule: 1.5 times the
widest margin at which a legitimate run's own router selected otherwise, both
GPUs and both chunk heights, forced runs):

| Model             | Float class              | Int8 class, as shipped   | Int8, routed experts float |
| ----------------- | ------------------------ | ------------------------ | -------------------------- |
| ERNIE-4.5-21B-A3B | 4.0e-5 (1.5 × 2.6703e-5) | 4.9e-2 (1.5 × 3.2436e-2) | 4.9e-2 (1.5 × 3.2436e-2)   |
| Qwen3-30B-A3B     | 5.1e-4 (1.5 × 3.4305e-4) | 2.5e-2 (1.5 × 1.6739e-2) | 2.1e-2 (1.5 × 1.3964e-2)   |

An Int8 near tie of three times a uniform share holds almost nothing, and the
cheapest partial fix leaves it where it is (the integrated GPU sets it). The
Float rows' near ties are of the order the synthetic row has and would hold a
router bug (bug (i) under "Mutations" moved selections at margins up to 0.37).
[`tolerance-gate-blind-spots`](../backlog/tolerance-gate-blind-spots.md) records
the recommendation and what stays open.

## The routed experts' outlier quantizer

Measured 2026-11-25
([`tolerance-gate-blind-spots`](../backlog/tolerance-gate-blind-spots.md),
[`spilled-kv-prefill-chunk`](../backlog/spilled-kv-prefill-chunk.md) item 2 at
`3c15a6ad`, the owner's decision to keep int8 and fix the GPU's activation
quantizer). The question: which change to `quant_q8.comp` (one scale per 32
activations, `amax/127`, the scale and block sum stored as f16, no outlier
handling) removes the routed experts' share of the error, and in particular
Qwen3-30B-A3B's first rows (3.8e-2 shipped, 1.8e-5 with the routed experts on
float).

### Diagnosis

**What the activations entering the expert GEMMs look like.** The CPU reference
(`kernels.cpu.reference`) computes the same activations in f32 the GPU's expert
GEMMs quantize: the gate/up input (the normed hidden state each routed pair
reads, what `quant_q8_gather` quantizes) and the down input (the gated
activation, what `quant_q8` quantizes). Dumped from Qwen3-30B-A3B's reference
run on the gate's three prompts (every position, every routed layer, every
routed pair), cut into 32-element blocks and run through each candidate
quantizer on the host (a scratch instrumentation of the reference's expert
banks, not committed):

| Rows                      | Blocks    | Blocks the outlier rule splits | The rest of such a block, shipped                        |
| ------------------------- | --------- | ------------------------------ | -------------------------------------------------------- |
| gate/up input, position 0 | 9,216     | 135 (1.47%)                    | quantized to 0, every element (relative error 1.000)     |
| gate/up input, position 1 | 9,216     | 0                              |                                                          |
| gate/up input, 2 on       | 961,536   | 11 (0.001%)                    | relative error 0.082                                     |
| down input, position 0    | 27,648    | 138 (0.50%)                    | 71% of the elements quantized to 0 (relative error 0.45) |
| down input, position 1    | 27,648    | 77 (0.28%)                     | 53% to 0 (0.34)                                          |
| down input, 2 on          | 2,884,608 | 2,778 (0.10%)                  | 35% to 0 (0.16)                                          |

"Splits" is the rule the build below applies: the block's largest magnitude more
than 16 times every other one. At position 0 every routed layer but the first
two and the last has exactly one such block in the gate/up input (Qwen3's
massive-activation dimensions, which RMSNorm leaves dominant at that position),
and all 31 other elements of it quantize to 0. Split, the rest of those blocks
is quantized to a relative error of 6.1e-3 (gate/up, position 0) to 7.2e-3
(down, position 0), the ordinary level. f16 storage of the scale is not the
problem: no gate/up block and 2.9% of the position-0 down blocks have a scale
below f16's normal range (134 of 2,884,608 from position 2 on), and an f32 scale
changes the rows' quantization error by at most 1.2%. ERNIE-4.5-21B-A3B (dumped
the same way) has more of them at position 0: 276 of 6,480 gate/up blocks (4.3%)
and 808 of 23,328 down blocks (3.5%) split, the rest of them quantized to a
relative error of 0.43 and 0.45 shipped; from position 2 on 0.025% and 0.11%.

**What each candidate does end to end.** The same scratch instrumentation made
the CPU reference round-trip each routed pair's two activations through a
simulated quantizer, everything else float, routing forced along the plain
reference's, scored against the plain reference as the harness scores a GPU run
(`measure_gpu_tolerance`'s prompts and columns). The shipped scheme reproduces
the RX 7900 XTX's `gpu-ub32-dense-float` (its routed experts int8, its dense
`Linear`s float) to within its run-to-run order: 314 against 280 selections
differing on Qwen3-30B-A3B, first rows 3.4e-2 against 3.8e-2; 226 against 192
and 1.1e-3 against 1.1e-3 on ERNIE.

| Scheme (both activations unless named)                          | Qwen3-30B-A3B: differ (widest) | forced KL worst / mean | first rows | ERNIE-4.5-21B-A3B: differ (widest) | forced KL worst / mean | first rows |
| --------------------------------------------------------------- | ------------------------------ | ---------------------- | ---------- | ---------------------------------- | ---------------------- | ---------- |
| shipped: 32-element blocks, f16 scale                           | 314 (1.2e-3)                   | 3.1e-3 / 1.7e-4        | 3.4e-2     | 226 (7.0e-4)                       | 6.7e-3 / 1.4e-4        | 1.1e-3     |
| (b) f32 scale                                                   | 337 (2.3e-3)                   | 2.4e-3 / 1.4e-4        | 3.2e-2     | 217 (7.6e-4)                       | 7.3e-3 / 1.5e-4        | 1.3e-3     |
| (c) 16-element blocks                                           | 272 (1.2e-3)                   | 7.9e-4 / 7.1e-5        | 9.4e-3     | 193 (7.0e-4)                       | 2.2e-3 / 1.2e-4        | 4.3e-4     |
| (c) 8-element blocks                                            | 188 (5.3e-4)                   | 6.0e-4 / 4.1e-5        | 3.4e-3     | 130 (7.7e-4)                       | 2.3e-3 / 6.3e-5        | 2.7e-4     |
| (a) the largest kept exact past 16x the next, f16 scale (built) | 312 (1.7e-3)                   | 2.1e-3 / 1.0e-4        | 2.5e-4     | 182 (5.8e-4)                       | 1.6e-3 / 9.3e-5        | 2.6e-4     |
| (a) the same past 8x                                            | 317 (5.8e-3)                   | 1.0e-3 / 7.6e-5        | 2.9e-4     | 174 (6.1e-4)                       | 7.4e-4 / 7.3e-5        | 1.6e-4     |
| (a) the same past 4x                                            | 291 (1.9e-3)                   | 1.7e-3 / 7.3e-5        | 2.7e-4     | 163 (6.7e-4)                       | 8.6e-4 / 6.6e-5        | 1.0e-4     |
| (a) the CPU's split (two kept, past 16x the third, own scale)   | 325 (1.2e-3)                   | 1.4e-3 / 9.9e-5        | 2.3e-4     | 181 (7.9e-4)                       | 1.2e-3 / 8.2e-5        | 1.8e-4     |
| (a) at 16x, gate/up input only                                  | 360 (1.7e-2)                   | 2.1e-3 / 1.3e-4        | 7.1e-3     | 232 (6.6e-4)                       | 1.6e-3 / 9.8e-5        | 2.5e-4     |
| (a) at 16x, down input only                                     | 307 (3.7e-4)                   | 1.3e-3 / 1.0e-4        | 1.3e-2     | 221 (9.8e-4)                       | 3.4e-3 / 1.4e-4        | 1.3e-3     |
| gate/up input int8 (shipped), down input float                  | 206 (4.8e-4)                   | 4.2e-4 / 4.0e-5        | 9.9e-3     | 135 (7.0e-4)                       | 4.1e-3 / 9.3e-5        | 1.0e-3     |
| down input int8 (shipped), gate/up input float                  | 282 (5.5e-4)                   | 2.4e-3 / 1.2e-4        | 6.8e-3     | 189 (8.2e-4)                       | 1.1e-3 / 6.5e-5        | 2.7e-4     |

What it says:

- **(b) does nothing.** An f32 scale and sum leave every column where the f16
  one has it (Qwen3-30B-A3B's first rows 3.2e-2 against 3.4e-2).
- **(a) removes the first-row defect, (c) only shrinks it.** Carrying a block's
  outlier exactly takes Qwen3-30B-A3B's first rows from 3.4e-2 to 2.5e-4 (the
  steady state's order) and lowers the forced KL (worst by 32% and 76%, mean by
  41% and 34%, Qwen3-30B-A3B and ERNIE); 16-element blocks leave 9.4e-3 and
  8-element ones 3.4e-3. Both activations need it: either one alone leaves
  7.1e-3 or 1.3e-2.
- **No candidate closes the routing gap.** The routers keep selecting
  differently at 163 to 360 selections, where the Float runs differ at 8 to 23
  (the first measurement): that gap is the int8 rounding of every ordinary
  block, and the most any candidate moves it is 8-element blocks (314 to 188 and
  226 to 130). The ratio is a secondary trade: 8x and 4x take a little more of
  the steady KL than 16x.

So (a) was built, at one outlier per block and the CPU's ratio of 16.

### What was built

The Vulkan tuning parameter **`quant_q8.experts_hi`**, on by default since the
owner's decision of 2026-11-26 ("On by default" below). It was built off and
measured that way; turn it off with
`--set kernels.vulkan.tune.quant_q8.experts_hi=false`,
`INFR_TUNE=quant_q8.experts_hi=false`, or `"quant_q8.experts_hi" = false` under
`[kernels.vulkan.tune]`.

- **`quant_q8.comp -DHI`** (`quant_q8_hi`, and `quant_q8_gather_hi` with
  `-DGATHER`): a block whose largest magnitude is more than `QUANT_Q8_HI_RATIO`
  (16) times every other one quantizes the rest on their own scale, rounded up
  to a value f16 holds exactly; the outlier keeps a code clamped to ±127 and its
  remainder in f32 goes to a fourth output, `hres` (one `vec2` per block: the
  remainder and the lane, written by the outlier's own lane and only for a block
  that splits). Such a block is marked by the sign bit of its f16 scale (a scale
  is never negative, so the bit is free). A block that does not split gets the
  plain build's bits.
- **`native_gemm_mmq_q4k` and `native_gemm_mmq_q6k` `-DACT_HI`** (the four
  resident expert tiles of each, `_xp_hi`, `_xp128_hi`, `_xp32_hi`,
  `_xp32w_hi`): each row reads its block's scale as the absolute value and, only
  where the sign bit marks the block split, loads its remainder and adds
  remainder × the weight at its lane after the block's integer dot and epilogue,
  read from the weight tile already in shared memory (`dl·q4 − mm` for Q4_K,
  `d·sc·(q6 − 32)` for Q6_K). A thread none of whose rows is marked takes a
  single branch per block.
- **The lowering** (`Op::MoeFfn`'s resident batched arm, `batched_ffn` and
  `run_bucketed_experts` in `adapter/lower/moe/batched.rs`): with the parameter
  on, a stage whose expert GEMMs all have an `ACT_HI` build (gate and up for the
  gate/up input, down for the down input) quantizes on the HI build and passes
  `hres` on. Another expert format keeps the shipped quantizer for its stage.
  The paged expert path (`execute_paged_moe`), decode (`rows == 1`) and the
  paged small-batch arm stay on the float GEMVs; resident small-batch Q4_K
  experts with `rows > 1` use the int8 `native_mmv_id_multi` id-GEMV (gated by
  `moe.int8_experts`, fixed `NATIVE_MMV_IDM_NR = 2` for now) on the plain
  quantizer; and every dense `Linear` is unchanged.

**Which models and kernels see it.** Only a routed-expert model's batched
prefill (a chunk taller than `moe.small_m` rows), with Q4_K or Q6_K expert banks
held resident: both files measured here, and any other Q4_K_M MoE file. Dense
models never reach the batched MoE arm, so they run exactly the shipped kernels
with the parameter on or off.

**Off is the path shipped before it.** Every SPIR-V module the tree built before
this change is byte-identical after it (913 modules compared by SHA-256; ten new
ones). `moe_ffn_batched_experts_hi_switch` (adapter tests) runs a batched Q4_K
`MoeFfn` with the parameter unset and set on and asserts the same built kernel
list, the `_hi` kernels and the same output bits, and set off, no `_hi` kernel
(it asserted the reverse while the parameter was off by default). The `gpu` and
`gpu-ub32` rows below reproduce the first measurement's (above) figure for
figure on both devices and both models, forced and unforced.

**Op-level tests** (`kq_gemm_tests.rs`, both GPUs, Khronos validation layer
clean): `quant_q8_hi_follows_its_rule` drives blocks with one massive value, two
in different blocks, a largest value exactly 16 times the next (does not split)
and just over it (splits), an all-zero block, a single non-zero value and two
equal largest values, through the plain, the HI and the gathered HI builds, and
asserts the split mark is set exactly on the blocks the rule splits;
`expert_gemm_hi_matches_its_decomposition` holds every Q4_K and Q6_K `ACT_HI`
tile to the f64 sum of its decomposition (asserted within 1e-5 of the absolute
term sum; the worst measured is 5.1e-7), with the carried lanes covering every
byte position of a packed word, and each row with a massive activation closer to
the f64 dot of the f32 activations than the plain GEMM by at least 10 times
(asserted; the least measured is 42 times). A row without an outlier is held to
the plain GEMM's output within the same 1e-5 of the term sum, not bit for bit:
the two builds may contract the epilogue differently. Every `hres` entry starts
as a stale value no block carries, so a GEMM that read an unmarked block's
remainder fails the decomposition. Red runs (2026-11-25, `Vulkan0`): with the
quantizer never setting the mark, all three tests fail (the rule test on the
mark, the decomposition and the adapter's switch test on the massive rows); with
the GEMMs reading every block's remainder, the decomposition test fails on the
stale value and the adapter test's massive rows come out NaN.

### Accuracy

`measure_gpu_tolerance` as in the first measurement (same machine, Mesa RADV
26.3.1, headless, native lanes, tuning rows on), the configurations
`DIAGNOSIS_CONFIGS` then added: `gpu-experts-hi` and `gpu-ub32-experts-hi` (the
parameter on, at the shipped chunk height and at 32 rows),
`gpu-dense-decode-float` (`kernels.vulkan.mmv_mw = false` then, the tuning
parameter `mmv_mw.decode_int8` pinned off now, which empties the int8 decode
set: a decode row's dense `Linear`s take the dequantizing GEMVs, a prefill chunk
keeps its int8 kernels, (d) below) and the two together. The kernel lists
(`INFR_TOL_ROWS=1`) show each configuration swapping exactly what it names:
`quant_q8_gather`, `native_gemm_mmq_q4k_xp32w` and `native_gemm_mmq_q6k_xp32w`
for their `_hi` builds plus `quant_q8_hi`; and the `native_mmv_mrow_*` decode
GEMVs for `native_q4k_rm2_reg_res`, `native_q6k_rm2` (and on ERNIE
`native_q6k_sg2_res`).

Each cell sums the three prompts (selections) or takes their worst; the CPU
production and Float rows are this run's and repeat the first measurement's.

Rerun 2026-11-25 after the remainder load changed (Speed below), with
`INFR_TOL_ONLY=gpu,gpu-experts-hi,gpu-ub32-experts-hi,gpu-dense-decode-float,gpu-moe-decode-float`,
forced and unforced, both devices, both models: the CPU production, `gpu`, the
two `experts-hi` and `gpu-dense-decode-float` rows reproduce the figures below
exactly, and `gpu-moe-decode-float` (the tuning parameter `mmv_mw.moe_float`,
(d) below) is added; it equals `gpu-dense-decode-float` in every cell.

ERNIE-4.5-21B-A3B, `Vulkan0` (8802 selections):

| Configuration                       | Forced: differ (widest) | Forced KL, worst / mean | First rows | Unforced: differ (widest) | Unforced KL, worst / mean | Unforced top-1 |
| ----------------------------------- | ----------------------- | ----------------------- | ---------- | ------------------------- | ------------------------- | -------------- |
| CPU production                      | 1003 (1.5e-2)           | 3.3e-2 / 2.1e-3         | 1.1e-2     | 1300 (1.6e-1)             | 1.1e-1 / 4.1e-3           | 315/326        |
| `gpu` (shipped)                     | 242 (1.7e-3)            | 3.6e-3 / 1.4e-4         | 1.2e-3     | 417 (6.5e-3)              | 1.4e-2 / 6.5e-4           | 324/326        |
| `gpu-ub32` (shipped)                | 247 (1.7e-3)            | 3.6e-3 / 1.3e-4         | 1.1e-3     | 429 (6.5e-3)              | 1.4e-2 / 6.2e-4           | 322/326        |
| `gpu-float-ub32` (Float)            | 18 (2.7e-5)             | 6.1e-6 / 5.9e-7         | 1.1e-6     | 61 (4.6e-3)               | 6.8e-3 / 7.5e-5           | 326/326        |
| `gpu-experts-hi`                    | 192 (9.3e-4)            | 8.8e-4 / 9.3e-5         | 2.4e-4     | 353 (5.8e-3)              | 1.8e-2 / 4.6e-4           | 325/326        |
| `gpu-ub32-experts-hi`               | 203 (7.5e-4)            | 6.0e-4 / 9.6e-5         | 2.4e-4     | 313 (5.8e-3)              | 8.7e-3 / 3.9e-4           | 326/326        |
| `gpu-dense-decode-float`            | 195 (8.7e-4)            | 3.6e-3 / 1.2e-4         | 1.2e-3     | 385 (9.1e-3)              | 1.5e-2 / 6.4e-4           | 324/326        |
| `gpu-experts-hi-dense-decode-float` | 126 (8.4e-4)            | 8.8e-4 / 6.4e-5         | 2.4e-4     | 281 (9.1e-3)              | 8.7e-3 / 3.1e-4           | 325/326        |
| `gpu-moe-decode-float`              | 195 (8.7e-4)            | 3.6e-3 / 1.2e-4         | 1.2e-3     | 385 (9.1e-3)              | 1.5e-2 / 6.4e-4           | 324/326        |

ERNIE-4.5-21B-A3B, `Vulkan1` (8802 selections):

| Configuration                       | Forced: differ (widest) | Forced KL, worst / mean | First rows | Unforced: differ (widest) | Unforced KL, worst / mean | Unforced top-1 |
| ----------------------------------- | ----------------------- | ----------------------- | ---------- | ------------------------- | ------------------------- | -------------- |
| CPU production                      | 1003 (1.5e-2)           | 3.3e-2 / 2.1e-3         | 1.1e-2     | 1300 (1.6e-1)             | 1.1e-1 / 4.1e-3           | 315/326        |
| `gpu` (shipped)                     | 425 (3.2e-2)            | 1.3e-2 / 4.3e-4         | 1.7e-3     | 674 (5.2e-2)              | 3.1e-2 / 1.2e-3           | 322/326        |
| `gpu-ub32` (shipped)                | 434 (1.3e-2)            | 1.3e-2 / 4.6e-4         | 1.7e-3     | 680 (2.1e-2)              | 3.1e-2 / 1.3e-3           | 322/326        |
| `gpu-float-ub32` (Float)            | 13 (1.1e-5)             | 3.8e-6 / 1.7e-7         | 1.5e-7     | 57 (3.2e-3)               | 2.7e-3 / 3.7e-5           | 324/326        |
| `gpu-experts-hi`                    | 422 (3.2e-2)            | 6.8e-3 / 4.7e-4         | 2.3e-3     | 664 (1.4e-1)              | 1.8e-2 / 1.3e-3           | 323/326        |
| `gpu-ub32-experts-hi`               | 393 (5.2e-2)            | 5.2e-3 / 4.0e-4         | 2.3e-3     | 659 (5.2e-2)              | 1.8e-2 / 1.3e-3           | 321/326        |
| `gpu-dense-decode-float`            | 397 (3.2e-2)            | 1.3e-2 / 4.1e-4         | 1.7e-3     | 689 (5.2e-2)              | 3.1e-2 / 1.2e-3           | 323/326        |
| `gpu-experts-hi-dense-decode-float` | 405 (3.2e-2)            | 6.8e-3 / 4.5e-4         | 2.3e-3     | 668 (1.4e-1)              | 1.8e-2 / 1.3e-3           | 323/326        |
| `gpu-moe-decode-float`              | 397 (3.2e-2)            | 1.3e-2 / 4.1e-4         | 1.7e-3     | 689 (5.2e-2)              | 3.1e-2 / 1.2e-3           | 323/326        |

Qwen3-30B-A3B, `Vulkan0` (15312 selections):

| Configuration                       | Forced: differ (widest) | Forced KL, worst / mean | First rows | Unforced: differ (widest) | Unforced KL, worst / mean | Unforced top-1 |
| ----------------------------------- | ----------------------- | ----------------------- | ---------- | ------------------------- | ------------------------- | -------------- |
| CPU production                      | 1135 (1.8e-2)           | 5.2e-2 / 2.9e-3         | 1.1e-2     | 1957 (4.7e-2)             | 1.0e-1 / 4.7e-3           | 307/319        |
| `gpu` (shipped)                     | 339 (6.0e-4)            | 2.2e-3 / 1.8e-4         | 3.8e-2     | 974 (1.7e-2)              | 1.4e-2 / 9.1e-4           | 318/319        |
| `gpu-ub32` (shipped)                | 344 (5.8e-3)            | 2.0e-3 / 1.8e-4         | 3.8e-2     | 1135 (4.1e-2)             | 2.1e-2 / 1.1e-3           | 312/319        |
| `gpu-float-ub32` (Float)            | 20 (3.4e-4)             | 5.8e-6 / 4.5e-7         | 1.2e-5     | 304 (2.2e-2)              | 1.7e-2 / 2.3e-4           | 319/319        |
| `gpu-experts-hi`                    | 318 (1.7e-3)            | 1.8e-3 / 1.5e-4         | 2.5e-4     | 1101 (2.2e-2)             | 1.3e-2 / 1.1e-3           | 313/319        |
| `gpu-ub32-experts-hi`               | 326 (6.3e-4)            | 1.6e-3 / 1.6e-4         | 2.5e-4     | 1033 (4.1e-2)             | 4.0e-2 / 1.1e-3           | 314/319        |
| `gpu-dense-decode-float`            | 276 (5.3e-4)            | 1.9e-3 / 1.0e-4         | 3.8e-2     | 960 (3.7e-2)              | 1.4e-2 / 8.6e-4           | 319/319        |
| `gpu-experts-hi-dense-decode-float` | 262 (1.7e-3)            | 1.8e-3 / 7.8e-5         | 2.5e-4     | 1075 (2.2e-2)             | 1.3e-2 / 1.0e-3           | 314/319        |
| `gpu-moe-decode-float`              | 276 (5.3e-4)            | 1.9e-3 / 1.0e-4         | 3.8e-2     | 960 (3.7e-2)              | 1.4e-2 / 8.6e-4           | 319/319        |

Qwen3-30B-A3B, `Vulkan1` (15312 selections):

| Configuration                       | Forced: differ (widest) | Forced KL, worst / mean | First rows | Unforced: differ (widest) | Unforced KL, worst / mean | Unforced top-1 |
| ----------------------------------- | ----------------------- | ----------------------- | ---------- | ------------------------- | ------------------------- | -------------- |
| CPU production                      | 1135 (1.8e-2)           | 5.2e-2 / 2.9e-3         | 1.1e-2     | 1957 (4.7e-2)             | 1.0e-1 / 4.7e-3           | 307/319        |
| `gpu` (shipped)                     | 564 (1.7e-2)            | 3.3e-3 / 4.4e-4         | 3.8e-2     | 1341 (4.1e-2)             | 2.2e-2 / 1.6e-3           | 313/319        |
| `gpu-ub32` (shipped)                | 574 (1.7e-2)            | 3.4e-3 / 4.1e-4         | 3.9e-2     | 1447 (2.2e-2)             | 1.6e-2 / 1.6e-3           | 313/319        |
| `gpu-float-ub32` (Float)            | 14 (2.4e-5)             | 4.0e-6 / 1.5e-7         | 6.7e-8     | 315 (2.2e-2)              | 5.0e-2 / 4.4e-4           | 319/319        |
| `gpu-experts-hi`                    | 528 (1.7e-2)            | 2.5e-3 / 3.7e-4         | 1.3e-3     | 1344 (3.7e-2)             | 3.8e-2 / 1.6e-3           | 312/319        |
| `gpu-ub32-experts-hi`               | 505 (1.7e-2)            | 4.1e-3 / 4.0e-4         | 1.3e-3     | 1375 (4.1e-2)             | 2.7e-2 / 1.6e-3           | 311/319        |
| `gpu-dense-decode-float`            | 518 (5.8e-3)            | 3.3e-3 / 3.5e-4         | 3.8e-2     | 1311 (4.1e-2)             | 2.2e-2 / 1.5e-3           | 315/319        |
| `gpu-experts-hi-dense-decode-float` | 467 (6.4e-3)            | 2.5e-3 / 2.9e-4         | 1.3e-3     | 1280 (2.7e-2)             | 3.8e-2 / 1.4e-3           | 312/319        |
| `gpu-moe-decode-float`              | 518 (5.8e-3)            | 3.3e-3 / 3.5e-4         | 3.8e-2     | 1311 (4.1e-2)             | 2.2e-2 / 1.5e-3           | 315/319        |

What the numbers say:

- **The first-row defect is gone where the routed experts carried it.**
  Qwen3-30B-A3B's first two positions go from 3.8e-2 to 2.5e-4 on the RX 7900
  XTX and from 3.8e-2 and 3.9e-2 to 1.3e-3 on the integrated GPU, both now under
  the CPU production's 1.1e-2; what is left on the integrated GPU is its int8
  dense prefill GEMM (with the routed experts float it measured 1.2e-3). ERNIE's
  go from 1.2e-3 to 2.4e-4 on the RX 7900 XTX and from 1.7e-3 to 2.3e-3 on the
  integrated GPU, where the same dense GEMM sets them.
- **The forced KL drops on the RX 7900 XTX, less evenly on the integrated GPU.**
  RX 7900 XTX: ERNIE's worst from 3.6e-3 to 8.8e-4 and 6.0e-4, mean from 1.4e-4
  and 1.3e-4 to 9.3e-5 and 9.6e-5; Qwen3-30B-A3B's worst from 2.2e-3 and 2.0e-3
  to 1.8e-3 and 1.6e-3, mean 1.8e-4 to 1.5e-4 and 1.6e-4. Integrated GPU:
  ERNIE's worst halves (1.3e-2 to 6.8e-3 and 5.2e-3) while its mean moves from
  4.3e-4 to 4.7e-4 at the shipped chunk height; Qwen3-30B-A3B's worst goes from
  3.3e-3 to 2.5e-3 at the shipped chunk height and from 3.4e-3 to 4.1e-3 at 32
  rows.
- **The routing gap stays.** Forced, 1% to 21% fewer selections differ (242 to
  192 and 247 to 203 on ERNIE, 339 to 318 and 344 to 326 on Qwen3-30B-A3B on the
  RX 7900 XTX; 425 to 422, 434 to 393, 564 to 528 and 574 to 505 on the
  integrated GPU), against 13 to 20 for Float. The widest margin moves both
  ways: on the RX 7900 XTX ERNIE's from 1.7e-3 to 9.3e-4 and 7.5e-4,
  Qwen3-30B-A3B's from 6.0e-4 to 1.7e-3 and from 5.8e-3 to 6.3e-4; on the
  integrated GPU it stays at 3.2e-2 and 1.7e-2, except ERNIE at 32 rows, 1.3e-2
  to 5.2e-2. That is the simulation's finding: the routers read the ordinary
  blocks' int8 rounding, which the outlier quantizer does not touch.
- **Unforced, nothing a user sees moves beyond the near ties.** Top-1 agreement
  ranges 311 to 326 with the parameter on against 312 to 324 shipped; the
  largest change is Qwen3-30B-A3B at the shipped chunk height on the RX 7900
  XTX, 318 to 313. Unforced KL measures where near ties fell (the first
  measurement's finding), and its worst moves both ways.

### (d) The dense decode GEMVs on float

`gpu-dense-decode-float` against `gpu` (the decode rows' dense `Linear`s on the
dequantizing GEMVs, everything else shipped):

- **Forced selections differing drop 7% to 19%**: ERNIE 242 to 195 and 425 to
  397, Qwen3-30B-A3B 339 to 276 and 564 to 518 (RX 7900 XTX, integrated GPU);
  the widest margin narrows on Qwen3-30B-A3B's integrated GPU (1.7e-2 to 5.8e-3)
  and nowhere widens.
- **The mean forced KL drops 5% to 44%** (ERNIE 1.4e-4 to 1.2e-4 and 4.3e-4 to
  4.1e-4, Qwen3-30B-A3B 1.8e-4 to 1.0e-4 and 4.4e-4 to 3.5e-4); the worst stays
  within 15% and the first rows do not move (they are prefill rows).
- **Unforced top-1** is level or one or two better (324, 319, 323, 315 against
  324, 318, 322, 313).
- **With the outlier quantizer on as well**
  (`gpu-experts-hi-dense-decode-float`) the two add up on the RX 7900 XTX: 126
  selections differing on ERNIE (242 shipped) at a mean KL of 6.4e-5 (1.4e-4),
  262 on Qwen3-30B-A3B (339) at 7.8e-5 (1.8e-4); on the integrated GPU 405 (425)
  and 467 (564).

Decode speed with the dense GEMVs float is under Speed below (the same on
Qwen3-30B-A3B, 3.3% slower on ERNIE on the RX 7900 XTX, 18% slower on ERNIE on
the integrated GPU). `mmv_mw.decode_int8 = false` (then
`kernels.vulkan.mmv_mw = false`) takes the int8 decode GEMVs off for every
model; its MoE-only form is the tuning parameter **`mmv_mw.moe_float`**, on by
default on every device since 2026-11-26 ("On by default" below; off:
`--set kernels.vulkan.tune.mmv_mw.moe_float=false` or
`INFR_TUNE=mmv_mw.moe_float=false`). With it on, a graph that runs an
`Op::MoeFfn` lowers every one-row `Linear`, and an MTP verify batch's (which
must score as one row does), exactly as `mmv_mw.decode_int8 = false` does (the
adapter's `moe_decode_float`); a graph without routed experts is untouched. A
part of a forward compiled on its own (a multi-GPU segment, a layer-major
prefill's layer span) answers for the whole forward (`Graph::part_of_routed`),
so a part without an `Op::MoeFfn` follows the model. Its harness configuration
was `gpu-moe-decode-float`, whose rows are in the tables above; on both MoE
models and both GPUs they equal `gpu-dense-decode-float`'s figure for figure.
With the parameter on by default those configurations are the shipped `gpu` run,
and `DIAGNOSIS_CONFIGS` holds the off side instead (below).

Tests: `moe_decode_float_switch` (adapter, both GPUs) builds two one-row decode
graphs with two Q4_K `Linear`s at int8-GEMV size, one fused with its residual
`Add`, one graph also running a `MoeFfn`: by default and with the parameter set
on, the MoE graph builds exactly the kernels of `mmv_mw.decode_int8 = false` and
gets its output bits, the dense graph those of the parameter set off; set off,
both take the int8 GEMV at both decode sites.
`gpu_seam_tolerance_moe_decode_float_reaches_moe_models_only` does the same on
the real models (ERNIE-4.5-21B-A3B against Qwen3-0.6B), on whole forced runs'
logits bits: the shipped run against `gpu-dense-decode-float` and
`gpu-moe-decode-int8` (the parameter off). Red runs (2026-11-25, `Vulkan0`):
with the switch never taking effect, both fail on the MoE side; with it taking
effect on every graph, both fail on the dense side.

### Speed

**Where the first build's cost was.** `INFR_PROF_OPS=1` per-op device time of
one Qwen3-30B-A3B pp512 forward (`infr bench -p 512 -n 0 -r 3`, `Vulkan0`, the
mean over the reps' forwards; load not recorded for these runs), the shipped
configuration against the parameter on:

| ms per forward                | shipped | `experts_hi`, `8004eefe` | `experts_hi`, now |
| ----------------------------- | ------- | ------------------------ | ----------------- |
| all dispatches                | 123.9   | 137.4                    | 125.1             |
| expert gate/up GEMMs          | 53.7    | 62.4                     | 53.9              |
| expert down GEMMs             | 28.5    | 31.8                     | 28.7              |
| gate/up quantizer (`_gather`) | 2.7     | 3.8                      | 3.3               |
| down quantizer                | 1.1     | 1.5                      | 1.3               |

(the shipped column is the `8004eefe` run's; the run beside the new build read
123.7 in all and the same per-kernel figures within 0.2 ms.) Nine tenths of the
first build's cost was in the expert GEMMs, which loaded every row's remainder
after every block (four more global loads per thread per block, and a branch per
row) to use it on 0.001% to 0.1% of blocks; the quantizer's extra reductions and
writes were the rest. The RADV shader statistics agree: the tiles these models
run (`_xp32w`) kept the plain builds' register counts (72 VGPRs for Q4_K, 96 for
Q6_K) and added the loads inside the block loop.

**What changed.** A block that splits is now marked by the sign bit of its f16
scale, which the GEMM loads anyway; a row reads `hres` only when its block is
marked, and a thread with no marked row takes one branch per block. The
quantizer writes `hres` from the outlier's own lane, for split blocks only, and
drops the reduction that carried the remainder to lane 0. Output with the
parameter on is bit-identical to `8004eefe`'s: the logits of a 300-token forced
run (prefill rows and eight decode rows) hash the same on both models, at the
shipped chunk height and at 32 rows, on both GPUs; with the parameter off on
both models on the RX 7900 XTX as well. Every SPIR-V module but the ten `_hi`
builds is byte-identical to `8004eefe`'s (923 compared by SHA-256).

Timed on the RX 7900 XTX (`Vulkan0`), Q4_K_M files, `infr bench -r 3`, shipped
and parameter-on runs alternated with 2 s between processes, no run's log
reporting paged experts (load average 1.2 to 2.5 over the prefill runs, 0.5 to
2.0 over the decode runs, the bench's own threads included):

| pp512, t/s    | shipped                        | `quant_q8.experts_hi` on       | change |
| ------------- | ------------------------------ | ------------------------------ | ------ |
| Qwen3-30B-A3B | 4058.2, 4065.5, 4057.3, 4070.0 | 4023.5, 4015.7, 4006.9, 4019.7 | -1.1%  |
| ERNIE-21B-A3B | 4188.6, 4195.2, 4192.1, 4194.4 | 4131.4, 4140.3, 4123.6, 4133.3 | -1.4%  |

These pp512 figures were measured at `54448f08`, before PR #111 rewrote the Q4_K
`mmq` staging, the `_hi` builds included (`4563cbd7`); they predate that rewrite
and a re-measurement is owed.

The first build measured -8.7% and -8.0% the same way (commit `8004eefe`).

| tg128, t/s    | shipped (int8 dense GEMVs) | `mmv_mw.moe_float` on      | change |
| ------------- | -------------------------- | -------------------------- | ------ |
| Qwen3-30B-A3B | 218.3, 218.2, 218.1, 218.2 | 218.5, 218.9, 218.1, 218.9 | +0.2%  |
| ERNIE-21B-A3B | 218.3, 218.3, 218.1, 218.2 | 211.0, 211.1, 210.9, 210.9 | -3.3%  |

On the integrated GPU (`Vulkan1`, the same method, load average 0.0 to 0.2),
ERNIE-21B-A3B only; Qwen3-30B-A3B was not timed there:

| tg128, t/s    | shipped       | `mmv_mw.moe_float` on | change |
| ------------- | ------------- | --------------------- | ------ |
| ERNIE-21B-A3B | 5.2, 5.3, 5.3 | 4.3, 4.3, 4.3         | -18.4% |

Each figure is one process's mean of three reps (spreads 0.0% to 4.3%). The
`mmv_mw.moe_float` figures match `mmv_mw = false`'s from the first timing (+0.4%
and -3.4%), as they must: on these models the two build the same kernels.

Structurally, with `quant_q8.experts_hi` on:

- **No extra dispatch or pass.** The quantizer and the expert GEMMs are the same
  dispatches; the HI quantizer adds two subgroup reductions per block, and a
  block that splits writes 8 more bytes (its `hres` entry).
- **The expert GEMMs read nothing more for a block that does not split**: the
  mark rides in the scale they load. A marked block costs each of its rows'
  threads one 8-byte load and `TN` shared-memory reads and fused multiply-adds.
- **Two pooled scratch buffers** of `npad × k/32 × 8` bytes (gate/up and down;
  at a 512-token chunk on Qwen3-30B-A3B about 2.1 and 0.8 MB).
- Decode does not change: its routed experts take the float per-row GEMVs.

The A/B, decode and prefill as separate runs (with both parameters now on by
default, the second run of each pair sets its parameter `false`):

```text
INFR_DEV=Vulkan0 infr bench -p 512 -n 0 -r 3 <model.gguf>
INFR_DEV=Vulkan0 infr bench -p 512 -n 0 -r 3 <model.gguf> --set kernels.vulkan.tune.quant_q8.experts_hi=false
INFR_DEV=Vulkan0 infr bench -p 0 -n 128 -r 3 <model.gguf>
INFR_DEV=Vulkan0 infr bench -p 0 -n 128 -r 3 <model.gguf> --set kernels.vulkan.tune.mmv_mw.moe_float=false
```

### On by default

The owner's decision of 2026-11-26 (accuracy first): `quant_q8.experts_hi` and
`mmv_mw.moe_float` are on by default on every device, integrated GPUs included,
so the shipped `gpu` and `gpu-ub32` runs of a routed-expert model now take the
outlier quantizer in their batched expert GEMMs and the dequantizing float GEMVs
for every one-row `Linear`. A dense model reaches neither: the switch is read
only by the `Op::MoeFfn` lowering (`quant_q8.experts_hi`) and by
`moe_decode_float`, which asks `Graph::has_routed_experts` (`mmv_mw.moe_float`).
`mmv_mw.moe_float` stays the default under the accuracy-first rule: it halves
the forced mean KL on `Qwen3-30B-A3B` and the worst unforced KL on
`ERNIE-4.5-21B-A3B`, at a measured +5.1% `tg128@d0` on `Qwen3-30B-A3B Q4_K_M`
(3-round ABBAAB, RX 7900 XTX `Vulkan0`, AMD Windows `2.0.353`: `true` against
`false` 163.4 to 171.8 t/s, commit `ac2dc4a6`; `tg64@d16384` 105.5 to 109.9 t/s,
+4.2%; `pp512@d0` 3217.2 to 3213.8 t/s, -0.1%, flat). Measured 2026-11-26 on
Qwen3-0.6B: the shipped run and `gpu-moe-switches-off` build the same kernel
list on every prompt and score the same per-position KL on both GPUs, and
`gpu_seam_tolerance_moe_decode_float_reaches_moe_models_only` holds the dense
model's shipped logits bit for bit to the parameter-off run's.

`DIAGNOSIS_CONFIGS` now holds the off side: `gpu-no-experts-hi` and
`gpu-ub32-no-experts-hi` (`quant_q8.experts_hi` off), `gpu-moe-decode-int8`
(`mmv_mw.moe_float` off) and `gpu-moe-switches-off` (both off: what shipped
before). `gpu-ub32-moe-float` and `gpu-ub32-dense-float` set the parameter they
would otherwise pick up off, so they split the int8 kernels as they did when the
routing study was measured. The configurations the tables above were measured
with map onto today's as follows (each old one had both parameters off unless it
named one): `gpu-experts-hi` is now `gpu-moe-decode-int8`;
`gpu-moe-decode-float` is now `gpu-no-experts-hi`;
`gpu-experts-hi-dense-decode-float` is now `gpu-dense-decode-float`, which on a
MoE model builds what `gpu` builds; the old `gpu` is now `gpu-moe-switches-off`.
Three have no configuration of their own now: the old `gpu-ub32` (both off at
32-row chunks), `gpu-ub32-experts-hi` (the outlier quantizer at 32-row chunks
with float decode off) and the old `gpu-dense-decode-float` (float decode with
the outlier quantizer off). Each is reproduced by adding the setting that
differs as an environment layer, which a configuration that does not set the
parameter itself leaves in force: `gpu-ub32` under
`INFR_TUNE=quant_q8.experts_hi=false,mmv_mw.moe_float=false`, `gpu-ub32` under
`INFR_TUNE=mmv_mw.moe_float=false`, and `gpu-dense-decode-float` under
`INFR_TUNE=quant_q8.experts_hi=false`. Checked once: `gpu-ub32` under
`INFR_TUNE=mmv_mw.moe_float=false` on ERNIE on the RX 7900 XTX reproduces the
`gpu-ub32-experts-hi` row of the table above (203 selections differing, widest
7.5e-4, prefill worst 6.0e-4).

`measure_gpu_tolerance` on both MoE models and both GPUs (Mesa RADV, native
lanes, tuning rows on), with
`INFR_TOL_ONLY=gpu,gpu-ub32,gpu-no-experts-hi,gpu-ub32-no-experts-hi,gpu-moe-decode-int8,gpu-moe-switches-off`,
forced and (`INFR_TOL_OWN_ROUTING=1`) unforced; no run's log reported paged
experts. "First rows" is the worst KL of the two first positions; a worst is the
worst over the three prompts, a mean the largest of the three prompts' means,
per phase (the tables above give one mean over every phase, so their means are
not comparable with these); "differ" sums the three prompts' expert selections
that differ from the reference's. A forced run takes the reference's tokens and
expert selections, so it measures arithmetic alone. An unforced run
(`INFR_TOL_OWN_ROUTING`) still takes the reference's tokens but its own routers'
selections: once a router near a tie picks other experts, that position's output
and, through the KV cache, every later one carry the difference, so its KL and
top-1 say where near ties fell more than how close the arithmetic is.

Qwen3-30B-A3B, `Vulkan0` (15312 selections):

| Configuration                   | Forced: differ (widest) | First rows | Prefill KL, worst / mean | Decode KL, worst / mean | Unforced: differ | Unforced top-1 |
| ------------------------------- | ----------------------- | ---------- | ------------------------ | ----------------------- | ---------------- | -------------- |
| CPU production                  | 1135 (1.8e-02)          | 7.4e-03    | 5.2e-02 / 3.4e-03        | 1.5e-02 / 4.3e-03       | 1957             | 305/317        |
| `gpu` (shipped, both on)        | 262 (1.7e-03)           | 2.5e-04    | 1.8e-03 / 1.4e-04        | 1.0e-04 / 1.5e-05       | 1075             | 314/319        |
| `gpu-ub32` (shipped)            | 252 (1.0e-03)           | 2.5e-04    | 1.6e-03 / 1.4e-04        | 1.0e-04 / 1.5e-05       | 991              | 315/319        |
| `gpu-no-experts-hi`             | 276 (5.3e-04)           | 3.8e-02    | 1.9e-03 / 2.0e-04        | 6.1e-05 / 1.3e-05       | 960              | 319/319        |
| `gpu-ub32-no-experts-hi`        | 287 (5.8e-03)           | 3.8e-02    | 2.0e-03 / 2.0e-04        | 1.4e-04 / 2.2e-05       | 1142             | 313/319        |
| `gpu-moe-decode-int8`           | 318 (1.7e-03)           | 2.5e-04    | 1.8e-03 / 1.4e-04        | 1.3e-03 / 4.0e-04       | 1101             | 313/319        |
| `gpu-moe-switches-off` (before) | 339 (6.0e-04)           | 3.8e-02    | 1.9e-03 / 2.0e-04        | 2.2e-03 / 4.0e-04       | 974              | 318/319        |

Qwen3-30B-A3B, `Vulkan1` (15312 selections):

| Configuration                   | Forced: differ (widest) | First rows | Prefill KL, worst / mean | Decode KL, worst / mean | Unforced: differ | Unforced top-1 |
| ------------------------------- | ----------------------- | ---------- | ------------------------ | ----------------------- | ---------------- | -------------- |
| CPU production                  | 1135 (1.8e-02)          | 7.4e-03    | 5.2e-02 / 3.4e-03        | 1.5e-02 / 4.3e-03       | 1957             | 305/317        |
| `gpu` (shipped, both on)        | 467 (6.4e-03)           | 1.3e-03    | 2.5e-03 / 4.4e-04        | 4.3e-04 / 8.2e-05       | 1280             | 312/319        |
| `gpu-ub32` (shipped)            | 448 (1.9e-03)           | 1.3e-03    | 4.1e-03 / 4.4e-04        | 3.5e-04 / 7.5e-05       | 1319             | 312/319        |
| `gpu-no-experts-hi`             | 518 (5.8e-03)           | 3.8e-02    | 3.3e-03 / 6.4e-04        | 2.9e-04 / 6.7e-05       | 1311             | 315/319        |
| `gpu-ub32-no-experts-hi`        | 538 (5.8e-03)           | 3.9e-02    | 3.4e-03 / 6.4e-04        | 3.1e-04 / 9.9e-05       | 1430             | 314/319        |
| `gpu-moe-decode-int8`           | 528 (1.7e-02)           | 1.3e-03    | 2.5e-03 / 4.4e-04        | 2.4e-03 / 5.4e-04       | 1344             | 312/319        |
| `gpu-moe-switches-off` (before) | 564 (1.7e-02)           | 3.8e-02    | 3.3e-03 / 6.4e-04        | 1.9e-03 / 4.8e-04       | 1341             | 313/319        |

ERNIE-4.5-21B-A3B, `Vulkan0` (8802 selections):

| Configuration                   | Forced: differ (widest) | First rows | Prefill KL, worst / mean | Decode KL, worst / mean | Unforced: differ | Unforced top-1 |
| ------------------------------- | ----------------------- | ---------- | ------------------------ | ----------------------- | ---------------- | -------------- |
| CPU production                  | 1003 (1.5e-02)          | 1.1e-02    | 3.3e-02 / 2.9e-03        | 1.3e-02 / 2.6e-03       | 1300             | 313/324        |
| `gpu` (shipped, both on)        | 126 (8.4e-04)           | 2.4e-04    | 8.8e-04 / 9.0e-05        | 1.1e-04 / 1.7e-05       | 281              | 325/326        |
| `gpu-ub32` (shipped)            | 146 (6.6e-04)           | 2.4e-04    | 6.0e-04 / 9.7e-05        | 1.1e-04 / 1.6e-05       | 253              | 326/326        |
| `gpu-no-experts-hi`             | 195 (8.7e-04)           | 1.2e-03    | 3.6e-03 / 2.4e-04        | 5.8e-04 / 8.7e-05       | 385              | 324/326        |
| `gpu-ub32-no-experts-hi`        | 195 (7.2e-04)           | 1.1e-03    | 3.6e-03 / 2.4e-04        | 5.9e-04 / 8.8e-05       | 391              | 323/326        |
| `gpu-moe-decode-int8`           | 192 (9.3e-04)           | 2.4e-04    | 8.8e-04 / 9.0e-05        | 4.4e-04 / 1.6e-04       | 353              | 325/326        |
| `gpu-moe-switches-off` (before) | 242 (1.7e-03)           | 1.2e-03    | 3.6e-03 / 2.4e-04        | 1.0e-03 / 1.9e-04       | 417              | 324/326        |

ERNIE-4.5-21B-A3B, `Vulkan1` (8802 selections):

| Configuration                   | Forced: differ (widest) | First rows | Prefill KL, worst / mean | Decode KL, worst / mean | Unforced: differ | Unforced top-1 |
| ------------------------------- | ----------------------- | ---------- | ------------------------ | ----------------------- | ---------------- | -------------- |
| CPU production                  | 1003 (1.5e-02)          | 1.1e-02    | 3.3e-02 / 2.9e-03        | 1.3e-02 / 2.6e-03       | 1300             | 313/324        |
| `gpu` (shipped, both on)        | 405 (3.2e-02)           | 2.3e-03    | 6.8e-03 / 6.2e-04        | 1.6e-03 / 2.5e-04       | 668              | 323/326        |
| `gpu-ub32` (shipped)            | 386 (5.2e-02)           | 2.3e-03    | 5.2e-03 / 4.9e-04        | 1.6e-03 / 2.3e-04       | 641              | 321/326        |
| `gpu-no-experts-hi`             | 397 (3.2e-02)           | 1.7e-03    | 1.3e-02 / 9.5e-04        | 1.3e-03 / 2.7e-04       | 689              | 323/326        |
| `gpu-ub32-no-experts-hi`        | 412 (1.3e-02)           | 1.7e-03    | 1.3e-02 / 9.2e-04        | 1.2e-03 / 2.7e-04       | 696              | 322/326        |
| `gpu-moe-decode-int8`           | 422 (3.2e-02)           | 2.3e-03    | 6.8e-03 / 6.2e-04        | 1.6e-03 / 3.2e-04       | 664              | 323/326        |
| `gpu-moe-switches-off` (before) | 425 (3.2e-02)           | 1.7e-03    | 1.3e-02 / 9.5e-04        | 1.7e-03 / 3.3e-04       | 674              | 322/326        |

What the numbers say:

- **`gpu-moe-switches-off` reproduces the shipped rows of the tables above**
  (the forced selections differing, 339, 564, 242 and 425, and the first rows),
  so the before and after here are the same measurement as there.
- **Where the defaults are closer.** Qwen3-30B-A3B's first rows go from 3.8e-2
  to 2.5e-4 and 1.3e-3; the forced decode rows' worst KL goes from 2.2e-3 to
  1.0e-4 (Qwen3-30B-A3B) and 1.0e-3 to 1.1e-4 (ERNIE) on the RX 7900 XTX, and
  from 1.9e-3 to 4.3e-4 and 1.7e-3 to 1.6e-3 on the integrated GPU; forced
  selections differing drop by 23% to 48% on the RX 7900 XTX and 5% to 17% on
  the integrated GPU.
- **Every figure where the defaults measure worse** (`gpu` against
  `gpu-moe-switches-off`, worst and mean as defined above):
  - forced, ERNIE on the integrated GPU: the first two positions, worst 1.7e-3
    to 2.3e-3 and mean 1.3e-3 to 1.4e-3, as the outlier quantizer's own
    measurement found (the int8 dense prefill GEMM sets them there);
  - forced, Qwen3-30B-A3B on the RX 7900 XTX: the widest margin of a differing
    selection 6.0e-4 to 1.7e-3, and top-1 agreement 319 to 318;
  - forced, ERNIE on the RX 7900 XTX: top-1 agreement 323 to 321;
  - unforced, Qwen3-30B-A3B on the RX 7900 XTX: selections differing 974 to
    1075, top-1 318 to 314, decode KL worst 4.75e-3 to 1.06e-2 and mean 1.36e-3
    to 1.41e-3, prefill mean 1.0e-3 to 1.2e-3, widest margin 1.7e-2 to 2.2e-2;
  - unforced, Qwen3-30B-A3B on the integrated GPU: prefill worst 2.25e-2 to
    3.83e-2 and mean 2.4e-3 to 2.6e-3, top-1 313 to 312;
  - unforced, ERNIE on the RX 7900 XTX: prefill mean 9.7e-4 to 1.0e-3, widest
    margin 6.5e-3 to 9.1e-3;
  - unforced, ERNIE on the integrated GPU: the first two positions, worst 4.8e-3
    to 6.4e-3 and mean 3.3e-3 to 3.6e-3, decode mean 1.4e-3 to 1.5e-3, widest
    margin 5.2e-2 to 1.4e-1.

  Every other figure in the tables is level or closer. The unforced ones move
  both ways across models and GPUs (unforced top-1 is better with the defaults
  on ERNIE on both GPUs, 324 to 325 and 322 to 323), as near ties falling
  differently would.

  How much of that is the metric and how much the change was then measured: the
  same parameter settings at the shipped prefill chunk height and at 32-row
  chunks, unforced, differ by up to 182 selections, 6 top-1 matches and half a
  decade of decode worst KL (Qwen3-30B-A3B, RX 7900 XTX), although one
  configuration run twice gives byte-identical lines. Against that spread the
  unforced losses on Qwen3-30B-A3B on the RX 7900 XTX and on ERNIE on the
  integrated GPU are inside it, and reverse at the other chunk height. Outside
  it are Qwen3-30B-A3B's prefill on the integrated GPU and ERNIE's prefill mean
  on the RX 7900 XTX (both from `quant_q8.experts_hi`) and ERNIE's widest margin
  on the RX 7900 XTX (from `mmv_mw.moe_float`); some of those spreads are zero
  only because a prompt shorter than 32 tokens is one chunk at either height.
  The all-float runs, which differ at 49 to 377 selections, show an unforced
  prefill worst KL of 5.0e-2 on Qwen3-30B-A3B on the integrated GPU, above both
  int8 configurations: that figure follows where a near tie fell, not how close
  the arithmetic is.

These are model measurements, not table rows: the real MoE models still have no
row (see "Not measured"), so no bound moved.

### Not covered

The paged expert path (`_xpg` builds) and every expert format but Q4_K and Q6_K
keep the shipped quantizer. Metal has no int8 activation path (its experts read
float activations), so it needs nothing; the CPU already splits outliers
(`quantize_q8`, 256-element blocks, "CPU int8 activations"). Windows has run
none of it.

## gemma-3 on the non-coopmat dp4a tier

Measured 2026-11-27 on the Windows machine
([`tolerance-gate-blind-spots`](../backlog/tolerance-gate-blind-spots.md),
[`gemma3-dp4a-int8-left`](../backlog/gemma3-dp4a-int8-left.md)): why gemma-3-1b
Q4_K_M's int8 runs sit far from the CPU reference on a device without
cooperative matrices that has a packed int8 dot, while its float runs pass. Two
devices ran that tier: the Ryzen integrated GPU (`Vulkan1`, RDNA2, AMD
proprietary driver 2.0.353, `driverInfo` "25.10.42 (AMD proprietary shader
compiler)"), which takes it by default, and the RX 7900 XTX (`Vulkan0`, driver
2.0.353, "25.10.36 (LLPC)") with `INFR_NO_COOPMAT=1`. Intel (Mesa ANV), RADV and
GCN did not run here.

### Which switch carries it

Each row is `infr tune check` on the gemma file with `--set` the switch, the
debug log's per-prompt values of the `gpu` (Int8) configuration, the gate's
33-token chat prompt (prompt 1): mean and worst KL. The switches' config paths
are `kernels.vulkan.<name>`; `kq_fma` is the tuning parameter
`kernels.vulkan.tune.gemv.kq_fma`; `dp4a_kq` was `kernels.vulkan.dp4a_kq` then,
now the tuning parameter `gemm.dp4a_kq`, and `mmv_mw` was
`kernels.vulkan.mmv_mw`, now `mmv_mw.decode_int8` for every format. Reference
cache on.

| Switches                            | integrated, prefill | integrated, decode | 7900 XTX no coopmat, prefill | 7900 XTX no coopmat, decode |
| ----------------------------------- | ------------------- | ------------------ | ---------------------------- | --------------------------- |
| defaults                            | 1.09e-2 / 5.10e-2   | 9.18e-3 / 5.33e-2  | 1.35e-2 / 8.09e-2            | 8.27e-3 / 5.57e-2           |
| `i8_dot=false`                      | 7.71e-5 / 1.62e-3   | 5.76e-5 / 1.04e-3  | 1.45e-5 / 3.01e-4            | 8.37e-6 / 1.35e-4           |
| `dp4a_kq=false`                     | 1.09e-2 / 5.10e-2   | 9.18e-3 / 5.33e-2  | 1.35e-2 / 8.09e-2            | 8.27e-3 / 5.57e-2           |
| `mmv=false`                         | 1.09e-2 / 5.10e-2   | 9.18e-3 / 5.33e-2  | 1.35e-2 / 8.09e-2            | 8.27e-3 / 5.57e-2           |
| `dp4a_kq=false`, `mmv=false`        | 1.09e-2 / 5.10e-2   | 9.18e-3 / 5.33e-2  | 1.35e-2 / 8.09e-2            | 8.27e-3 / 5.57e-2           |
| `mmv_mw=false`                      | 1.09e-2 / 5.10e-2   | 7.20e-3 / 4.16e-2  | 1.35e-2 / 8.09e-2            | 8.62e-3 / 4.62e-2           |
| `mrow=false`                        | 1.09e-2 / 5.10e-2   | 9.18e-3 / 5.33e-2  | 1.35e-2 / 8.09e-2            | 8.27e-3 / 5.57e-2           |
| `mmq=false`                         | 1.09e-2 / 5.10e-2   | 9.18e-3 / 5.33e-2  | not run                      | not run                     |
| `mmv_mw`, `mmv`, `mrow` all `false` | 1.09e-2 / 5.10e-2   | 7.20e-3 / 4.16e-2  | 1.35e-2 / 8.09e-2            | 8.62e-3 / 4.62e-2           |
| `mmq_fallback=false`                | 7.71e-5 / 1.62e-3   | 1.45e-3 / 6.97e-3  | 1.45e-5 / 3.01e-4            | 1.64e-3 / 1.22e-2           |
| `kq_fma=true`                       | 1.09e-2 / 5.10e-2   | 7.64e-3 / 6.33e-2  | 1.35e-2 / 8.09e-2            | 8.36e-3 / 4.60e-2           |

On the 180-token prompt (prompt 2) the same runs give a prefill mean of 9.64e-3
(integrated) and 5.79e-3 (7900 XTX) at the defaults; with `dp4a_kq=false`
5.85e-3 and 1.48e-2: one device better, the other worse.

What it says:

- **The prefill GEMM carries it.** In the non-coopmat tier `nc_gemm_choice`
  picks the int8 `mmq` tile on `caps.i8_dot` and reads neither the removed
  `kernels.vulkan.mmq` key (which named the coopmat tier's `mmq` arm) nor `mmv`;
  only `mmq_fallback=false`, which takes the whole tier away (the prefill then
  runs the float per-row GEMVs), `i8_dot=false`, or `gemm.mmq=false` (which
  removes `NcGemm::Mmq` from that tier; not in this table) moves it. With the
  prefill on float the prefill rows come to the float runs' level on both
  devices.
- **The decode rows inherit it.** They attend to the KV the int8 prefill wrote:
  with every int8 decode GEMV off they barely move (9.18e-3 to 7.20e-3), and
  with only the prefill on float, the int8 decode GEMVs alone leave 1.45e-3 and
  1.64e-3. The short prompt never reaches the dp4a K-quant GEMM.
- **No kernel is wrong.** The kernels' decompositions hold
  (`dp4a_kq_matches_its_decomposition` and the test below, at 1e-7 of the term
  sum, when this was measured; the dp4a GEMM's Q4_K and Q6_K builds are now held
  to their own bound by `kernel_precision`'s `int8_dp4a` cases, plan 23 S5e),
  and the distance is the size the 32-element int8 rounding itself gives: the
  CPU reference with every quantized `Op::Linear` dotting its activation after a
  round trip through `quant_q8`'s scheme (`cpu_act_quant`'s
  `per_position_against_the_reference`,
  `INFR_AQ_SCHEMES=32:0:0:127 INFR_AQ_SIM32=32:0:0:127`, its own four prompts)
  measures a mean KL from position 2 on of 3.1e-2, 6.9e-3, 5.4e-3 and 1.2e-2.

### Why a cooperative-matrix device measures less

gemma-3-1b Q4_K_M keeps most of its projections in 32-element formats: every
layer's `attn_q`, `attn_k`, `ffn_gate` and `ffn_up` are Q5_0, `attn_v` is Q5_0
or Q8_0, and only `attn_output` (Q4_K) and `ffn_down` (Q4_K or Q6_K) are
K-quants (the GGUF's tensor table). The two tiers quantize different Linears.
The kernel lists of the `gpu` run on the 7900 XTX (`measure_gpu_tolerance`,
`INFR_TOL_ROWS=1`, prompt 1):

- with cooperative matrices: `native_gemm_i8cm_q4k_m` and
  `native_gemm_i8cm_q6k_m` (int8 activations from `quant_q8`) for the K-quants,
  and `native_gemm_warp_q5_0_n128`, `native_gemm_warp_q8_0_n128_ag` and
  `native_gemm_warp_q8_0_sk_ag` (f16 activations) for the rest;
- without them: `native_gemm_mmq_q4k_streamed`, `native_gemm_mmq_q6k_streamed`,
  `native_gemm_mmq_q5_0` and `native_gemm_mmq_q8_0`, every one on int8
  activations.

So the non-coopmat tier adds int8 activations on five of a layer's seven
projections. In the simulation that share is the larger one: the K-quants'
inputs alone on int8 give 1.3e-2, 3.4e-3, 2.0e-3 and 1.3e-3; the Q5_0 and Q8_0
inputs alone 2.0e-2, 4.0e-3, 4.1e-3 and 3.6e-3 (the CPU dispatch splits the
weights the same way, `linear_tap::uses_q8_32`). On the device the 33-token
prompt's prefill mean is 1.63e-3 with cooperative matrices (worst 1.16e-2) and
1.35e-2 without them; that is the gap between the two tiers.

### What changes the int8 rounding would buy

The same simulation, both activation paths on the scheme named, mean KL from
position 2 on for the four prompts:

| Scheme (`block:keep:ratio:qmax`)                         | prompt 0 | prompt 1 | prompt 2 | prompt 3 |
| -------------------------------------------------------- | -------- | -------- | -------- | -------- |
| 32-element blocks, int8 (the GPU's)                      | 3.1e-2   | 6.9e-3   | 5.4e-3   | 1.2e-2   |
| the same, largest kept exact past 16x the next           | 1.8e-2   | 8.8e-3   | 6.7e-3   | 2.1e-3   |
| the same, two kept past 16x                              | 3.2e-2   | 5.3e-3   | 4.8e-3   | 3.2e-3   |
| the same, largest kept past 8x                           | 2.5e-2   | 5.3e-3   | 5.9e-3   | 1.9e-3   |
| the same, largest kept past 4x                           | 1.4e-2   | 4.2e-3   | 3.7e-3   | 2.5e-3   |
| 16-element blocks                                        | 2.2e-2   | 5.7e-3   | 4.4e-3   | 2.7e-3   |
| 8-element blocks                                         | 7.3e-3   | 2.6e-3   | 1.7e-3   | 1.5e-3   |
| 32-element blocks, int16                                 | 4e-6     | 1e-6     | 1e-6     | 1e-6     |
| 32-element blocks, scale chosen for least error          | 2.1e-2   | 8.8e-3   | 8.6e-3   | 8.7e-3   |
| two int8 codes, the second on the remainder's own scale  | 2e-6     | 1e-6     | 0        | 1e-6     |
| two int8 codes, the second at a fixed 1/254 of the first | 4e-6     | 1e-6     | 1e-6     | 1e-6     |
| two codes on the Q5_0/Q8_0 inputs, one on the K-quants'  | 1.0e-2   | 4.0e-3   | 3.6e-3   | 7.4e-4   |

("Scale chosen for least error" searches 0.60 to 1.00 times `amax / 127` in
steps of 0.01 per block for the smallest squared error; the two-code rows put a
second int8 code on what the first leaves, the first on `amax / 127` as now. The
last row keeps the K-quants' inputs on one code: what is left is about the
K-quants' share found above.)

An outlier split like the CPU's, which fixed the routed experts' first rows
("The routed experts' outlier quantizer"), does not fix gemma-3: its distance is
the ordinary rounding of every block, amplified by the model (the CPU's
[`gemma3-cpu-int8-noise`](../backlog/gemma3-cpu-int8-noise.md) found the same of
its own 256-element int8 activations). Neither does a better scale. Only more
precision per element closes it: 8-element blocks take it down three to eight
times, a second int8 code on the remainder to the float level, and it is needed
on the inputs of every format.

### How unsteady these figures are

The int8 figures move a lot between computations that are no less accurate than
each other: the same kernel set gives 1.09e-2 on one device and 1.35e-2 on the
other, and `dp4a_kq=false` lowers the 180-token prompt's prefill mean on one
device and raises it on the other (above). The Intel figures ("The Intel Xe1
bring-up gate runs and the RoPE fix on the AMD GPUs (2026-11-27 to 2026-12-17)",
above: prefill mean 6.20e-2, decode 5.94e-2 on the same prompt) are larger than
both AMD devices' by a factor of four to six. On the Intel iGPU that is the same
rounding landing differently: the `dp4a_kq` tile is as accurate there as the
`mmq` tile, the two differ in the model by at most 3.7e-5 of the row RMS, and
that alone moves the 180-token prompt's prefill mean from 6.17e-3 to 5.69e-2
([`gemma3-dp4a-int8-left`](../backlog/gemma3-dp4a-int8-left.md) has the runs).

Recorded 2026-11-29, while investigating gemma-3's one-code prefill on the
Raptor Lake-U iGPU:

- **One code on gemma-3 has no Intel kernel defect behind it; it is that
  fragile** (investigated 2026-11-29 on the Raptor Lake-U iGPU, Mesa ANV, `main`
  at `d0c9ab18`, `INFR_TUNE=gemm.mmq_lo=false`, reference cache on). The gate
  fails it on two prompts:
  - **Prompt 2 (180 tokens):** prefill mean 5.69e-2, worst 0.59 at position 155.
    With `--set kernels.vulkan.dp4a_kq=false` (now
    `INFR_TUNE=gemm.dp4a_kq=false`) it is 6.17e-3, which matches the CPU
    simulation of exact one-code quantization on that prompt (`cpu_act_quant`'s
    `per_position_against_the_reference`, scheme `32:0:0:127`, on the gate's
    prompts: a mean of 6.1e-3 from position 2 on, the decoded positions
    included). Every other check found the tile correct:
    - `dp4a_kq_matches_its_decomposition`, run at `ffn_down`'s shape (K 6912, N
      1152, M 180): worst 4.1e-8 to 5.2e-8 of the term sum.
    - On gemma-3's real `ffn_down` weights (layers 0, 3, 8, 12, 20 and 25), fed
      the CPU run's real prompt-2 activations, at M 180 (and 128 for layers 0, 8
      and 20), it is as accurate against the decomposition as the `mmq` tile:
      7.7e-6 to 2.7e-5 of the row RMS for both. `attn_output` was checked on
      real weights with synthetic activations only.
    - `debug.full_barrier=true` leaves every value bit-identical.
    - In the model, the `mmq` tile overwriting its output restores 6.17e-3 bit
      for bit, so it writes nothing outside its output.
    - In the model, on the same inputs, the two tiles' outputs differ by at most
      3.7e-5 of the row RMS (median 3.6e-6, 156 dispatches), with no non-finite
      scale or sum.

    So a last-bit change in one GEMM moves the prompt's KL ninefold. On AMD (the
    Windows session, the same build) the same switch moves prompt 2 the other
    way: the Ryzen iGPU from 9.06e-3 to 1.62e-2, the 7900 XTX without coopmat
    from 5.3e-3 to 7.5e-3. Changing the chunk height does not test this: each
    tile sums a row in an order that does not depend on the chunk, and prompt 2
    stayed at 5.65e-2 at 96, 160 and 180 rows.

  - **Prompt 1 (33 tokens):** 3.36e-2 with either tile. It never reaches
    `dp4a_kq` (`DP4A_KQ_MIN_ROWS`). The 7900 XTX without coopmat fails the same
    prompt at 5.97e-2, the Ryzen iGPU passes it at 6.0e-3, and both run the same
    kernels. Intel, the XTX and the CPU simulation all peak at position 13
    (0.22, 0.36, 1.37).

  What it means: whether gemma-3 passes on one code depends on last-bit
  rounding, not on a kernel being wrong. No kernel fix makes it pass reliably.
  What would: a better one-code scheme, such as the `-DHI` outlier split applied
  to the dense prefill (not measured), or two codes (`gemm.mmq_lo`, shipped for
  this class). Intel being four to six times AMD's figures is this scatter, not
  a defect.

  llama.cpp (`ref/llama.cpp` at `9fa7a33cb`) runs the same scheme on this iGPU:
  its Vulkan backend reports `int dot: 1 | matrix cores: none` and quantizes
  every quantized matmul's activations to `Q8_1`, one int8 code per element in
  32-element blocks. Its `llama-perplexity --kl-divergence` on gemma-3-1b
  Q4_K_M, against its own float run (`GGML_VK_DISABLE_INTEGER_DOT_PRODUCT=1`),
  16 chunks of 512 tokens of this repo's README and
  `docs/testing/gpu-tolerance.md`: mean KLD 5.15e-3, 99th percentile 4.40e-2,
  maximum 1.27; with `-ub 32`, 4.82e-3 and maximum 0.61; its CPU backend 4.70e-3
  and maximum 0.38. It has no gate, and a maximum of 1.27 is past the gate's
  0.52 per-position bound for this model.

One measurement is not understood. A scratch build that raised every
f16-subnormal block scale to f16's least normal value (below) moved the 33-token
prompt's prefill mean from 1.09e-2 to 2.41e-2 on the integrated GPU and from
1.35e-2 to 7.02e-2 on the 7900 XTX, although a second scratch build, which wrote
a NaN scale for exactly those blocks, left that prompt's prefill rows as they
were and turned position 40 (a decode row) NaN first: by that, no prefill block
of the prompt has such a scale. Compared on a synthetic 64 x 6912 input on the
integrated GPU, the first build's codes, scales and sums were bitwise the same
as the shipped quantizer's, plain and outlier builds. What else that build
changed on gemma-3's activations was not found.

### How far one ulp moves the 33-token prompt

Measured 2026-12-27 on the Ryzen 5 7600's integrated GPU (`Vulkan1`, RADV, Mesa
26.3.1), gemma-3-1b `Q4_K_M`, the `gpu` configuration, prompt 1, to tell a
kernel's effect on this prompt from its scatter, and to weigh `gemm.mmq_lo` for
this card.

**Method.** 24 copies of the file, each with every one of the 1152 f32 of
`blk.0.attn_norm.weight` moved by -1, 0 or +1 ulp at random
(`numpy.random.default_rng(seed).integers(-1, 2, 1152)` added to the bit
patterns, seeds 2 to 25). Each copy is scored against its own f32 CPU reference
(`measure_gpu_tolerance`, `INFR_TOL_REFCACHE=off`), so a KL is the run's own
error, not the perturbation's effect. "Outside" means past the Int8 row: mean KL
over 2.7e-2 or worst KL over 0.52.

**What to choose from.** Two codes can be switched on per weight format and per
card (`gemm.mmq_lo@<format>` in a tuning row), not per model: a row for this
card slows every model that has the format. gemma-3's int8 Linears are Q5_0,
Q8_0, Q6_K and Q4_K; Qwen3's are Q4_K and Q6_K. pp512 in t/s, both runs of each
arm:

| Two codes on     | Outside, of 24 | Outside in prefill, decode | Worst mean KL, prefill, decode | Worst KL, prefill, decode | gemma-3-1b pp512      | Qwen3-1.7B pp512      | Qwen3-8B pp512      |
| ---------------- | -------------- | -------------------------- | ------------------------------ | ------------------------- | --------------------- | --------------------- | ------------------- |
| none (default)   | 10             | 10, 10                     | 1.13e-1, 8.0e-2                | 1.19, 0.48                | 478.45, 478.57        | 227.96, 230.56        | 47.83, 47.76        |
| Q5_0, Q8_0       | 22             | 9, 22                      | 7.6e-2, 2.02e-1                | 0.67, 1.47                | 354.13, 354.04 (−26%) | 230.23, 230.72        | 47.76, 47.78        |
| Q5_0, Q8_0, Q6_K | 16             | 1, 16                      | 5.5e-2, 1.55e-1                | 0.51, 0.71                | 324.09, 323.73 (−32%) | 206.37, 206.27 (−10%) | 42.67, 42.52 (−11%) |
| every format     | 0              | 0, 0                       | 1.4e-4, 2.5e-2                 | 2.9e-3, 0.24              | 299.98, 299.66 (−37%) | 139.74, 139.42 (−39%) | 27.07, 27.07 (−43%) |

- **Only every format at once holds the row**, and it costs over a third of the
  prefill speed on every model here. The two partial arms cost speed and leave
  the row more often than the default does, through their decode.
- **Decode speed does not change with the parameter:** gemma-3-1b tg128 is 28.86
  and 28.92 t/s with one code, 28.88 and 28.88 with two on every format. The
  decode GEMVs (`native_mmv_mrow_*`) keep one code in every arm. tg128
  (`-p 0 -n 128 -r 5`) was not run on the partial arms.
- **Commands:** `infr bench <model> -p 512 -n 0 -r 3` (`-r 1` for Qwen3-8B), the
  arms in the order of the table and then in reverse, under `gatr perf`, started
  at a 1-minute load under 1, at `54af6ceae`.
- **Decision (owner, 2026-12-27): the cards keep one code, and these cells are
  documented as unstable.** gemma-3-1b `Q4_K_M` in the `gpu` configurations can
  leave the Int8 row by chance: prompts 1 and 2 on the Raphael, prompt 1's
  decode on the RX 7900 XTX. The row is not widened, no tuning row is added, and
  the cells get no known-defect entry, so a gate run can be red there. Such a
  red is compared with the scatter below before it is taken for a regression.

**The scatter itself.** The runs were made because the prefill on the unchanged
file went from mean 2.67e-2, worst 0.217 to 7.37e-2, 0.617 at `54af6ceae`, which
makes the norm scale's mean `precise` and so moves outputs in their last bits.

| Run                            | Phase   | Mean KL: min, median, max | Over 2.7e-2 | Worst KL: min, median, max | Over 0.52 |
| ------------------------------ | ------- | ------------------------- | ----------- | -------------------------- | --------- |
| one code, before (`499496c66`) | prefill | 6.2e-3, 1.70e-2, 1.11e-1  | 8 of 24     | 2.3e-2, 0.18, 1.18         | 4         |
| one code, `54af6ceae`          | prefill | 4.8e-3, 1.67e-2, 1.13e-1  | 10 of 24    | 1.6e-2, 0.22, 1.19         | 3         |
| one code, before               | decode  | 4.0e-3, 1.52e-2, 7.5e-2   | 9 of 24     | 1.7e-2, 0.11, 0.56         | 1         |
| one code, `54af6ceae`          | decode  | 4.4e-3, 1.24e-2, 8.0e-2   | 10 of 24    | 2.8e-2, 0.11, 0.48         | 0         |
| emulated one code on the CPU   | prefill | 4.9e-3, 1.29e-2, 8.6e-2   | 7 of 24     | 1.6e-2, 0.21, 0.73         | 3         |
| emulated one code on the CPU   | decode  | 3.1e-3, 1.19e-2, 9.0e-2   | 7 of 24     | 9.8e-3, 0.10, 0.515        | 0         |
| the CPU's own int8 path        | prefill | 1.18e-2, 1.25e-1, 1.43e-1 | 23 of 24    | 4.5e-2, 1.27, 1.55         | 23        |
| the CPU's own int8 path        | decode  | 6.4e-3, 5.6e-2, 7.5e-2    | 23 of 24    | 4.5e-2, 0.33, 0.51         | 0         |

- **It is sensitivity, not an effect of that commit.** Paired by seed, prefill p
  = 0.60 and decode p = 0.81 (Wilcoxon signed rank on the log of the mean KL,
  two-sided; the test and its limits were fixed before the runs). On either
  build 8 to 10 of 24 files that differ by an ulp in one norm leave the row; the
  unchanged file is one draw, and any change to a last bit draws again.
- **Read the counts, not the medians.** The values fall into two groups, near
  1e-2 and near 7e-2, and the row's bound lies between them, so a median can
  jump from one group to the other.
- **With one code, nothing here points at a kernel.** The emulated reference
  computes one code exactly as the format defines it, and scatters over the same
  range. On the same 24 files the card leaves the row on 10 in either phase, the
  emulation on 7 (paired p = 0.51 in both).
- **What this does not show:** pairs this few find a large shift, not a small
  one, and this is one prompt of one model on one driver.
- **A single run of this prompt says nothing about a kernel** unless the change
  is far larger than this spread, as two codes on every format are.
- **What is left with two codes on every format** is the decode GEMVs' own
  rounding: with `mmv_mw.decode_int8=false` as well, the unchanged file's decode
  mean is 2.3e-5. Its worst seed is 8% inside the row.
- **With two codes on Q5_0 and Q8_0 only, the card's prefill is further out than
  its own emulation**, which computes two codes as well (same 24 files, the
  table below): the card's mean KL is the higher one on 21 files, by 3.3 times
  in the geometric mean. That is more than the scatter. The cause is not known:
  a kernel, or something the emulation leaves out. No shipped setting runs this
  mix.
- **That arm's decode is far out in the emulation too** (19 of 24), so most of
  it comes from the mix of codes itself and not from a kernel.

| Q5_0, Q8_0 on two codes | Phase   | Mean KL: min, median, max | Over 2.7e-2 | Worst KL: min, median, max | Over 0.52 | Paired p |
| ----------------------- | ------- | ------------------------- | ----------- | -------------------------- | --------- | -------- |
| the card                | prefill | 3.1e-3, 2.00e-2, 7.6e-2   | 9 of 24     | 2.2e-2, 0.21, 0.67         | 4         | 0.0004   |
| emulated on the CPU     | prefill | 1.5e-3, 4.0e-3, 3.0e-2    | 1 of 24     | 5.4e-3, 0.046, 0.28        | 0         |          |
| the card                | decode  | 6.1e-3, 1.04e-1, 2.02e-1  | 22 of 24    | 3.5e-2, 0.57, 1.47         | 14        | 0.074    |
| emulated on the CPU     | decode  | 2.3e-3, 5.5e-2, 2.05e-1   | 19 of 24    | 1.6e-2, 0.34, 1.05         | 6         |          |

#### The same scatter under AMD's Windows driver, prompt 2 included

Measured 2026-12-27 on the same integrated GPU model under AMD's Windows driver
26.12.1 (Raphael, `Vulkan1`), gemma-3-1b `Q4_K_M`, because the release gate on
the production code of `dbc3dd9a1` left the Int8 row there on prompt 1 and on
prompt 2. The same method, on 17 files: the original and 16 perturbed ones
(Python's `random.Random(seed)`, seeds 2 to 17, so not the files above), each
run on an older build (`70cb7b8ec`) and a newer one (`e1a9bd342`). "Outside"
here is past any bound of the Int8 row, cosine and logit deviation included.
Configuration `gpu`:

| Prompt | Run                     | Phase   | Mean KL: min, median, max | Over 2.7e-2 | Worst KL: min, median, max | Over 0.52 | Outside  |
| ------ | ----------------------- | ------- | ------------------------- | ----------- | -------------------------- | --------- | -------- |
| 1      | `70cb7b8ec`             | prefill | 5.66e-3, 1.57e-2, 1.00e-1 | 7           | 1.40e-2, 1.43e-1, 9.96e-1  | 4         | 7 of 17  |
| 1      | `e1a9bd342`             | prefill | 5.18e-3, 3.71e-2, 8.60e-2 | 9           | 1.59e-2, 2.31e-1, 7.11e-1  | 3         | 9 of 17  |
| 1      | the CPU's own int8 path | prefill | 7.40e-2, 1.20e-1, 1.36e-1 | 17          | 5.46e-1, 1.28, 1.44        | 17        | 17 of 17 |
| 1      | `70cb7b8ec`             | decode  | 4.54e-3, 1.38e-2, 7.43e-2 | 6           | 2.78e-2, 1.17e-1, 4.71e-1  | 0         | 6 of 17  |
| 1      | `e1a9bd342`             | decode  | 4.42e-3, 3.69e-2, 8.24e-2 | 9           | 2.18e-2, 2.45e-1, 5.48e-1  | 3         | 9 of 17  |
| 1      | the CPU's own int8 path | decode  | 4.81e-2, 5.47e-2, 1.23e-1 | 17          | 2.53e-1, 3.74e-1, 1.41     | 2         | 17 of 17 |
| 2      | `70cb7b8ec`             | prefill | 4.89e-3, 1.34e-2, 7.91e-2 | 5           | 4.78e-2, 1.81e-1, 7.42e-1  | 5         | 7 of 17  |
| 2      | `e1a9bd342`             | prefill | 5.60e-3, 1.58e-2, 7.57e-2 | 5           | 1.01e-1, 2.21e-1, 6.81e-1  | 5         | 7 of 17  |
| 2      | the CPU's own int8 path | prefill | 9.94e-3, 1.78e-2, 7.74e-2 | 3           | 1.23e-1, 3.58e-1, 9.31e-1  | 7         | 8 of 17  |
| 2      | `70cb7b8ec`             | decode  | 6.39e-4, 5.45e-3, 2.09e-2 | 0           | 4.56e-3, 1.48e-1, 5.66e-1  | 1         | 4 of 17  |
| 2      | `e1a9bd342`             | decode  | 7.35e-4, 9.08e-3, 1.95e-2 | 0           | 6.08e-3, 2.34e-1, 4.84e-1  | 0         | 4 of 17  |
| 2      | the CPU's own int8 path | decode  | 1.21e-3, 1.67e-3, 2.05e-2 | 0           | 1.09e-2, 2.39e-2, 3.78e-1  | 0         | 1 of 17  |

- **No difference between the builds shows on either prompt.** Paired by file,
  the newer build's mean KL is 1.15 times the older one's in prompt 1's prefill
  (p = 0.72) and 1.26 times in its decode (p = 0.51), 1.02 (p = 0.94) and 0.95
  (p = 0.91) on prompt 2 (geometric means; two-sided test of random swaps within
  the pairs). The unchanged file is inside the row on the older build and
  outside on the newer one, on both prompts: one draw each.
- **Prompt 1 leaves the row on every file on the CPU's own int8 path**, further
  out than the card's typical file. On prompt 2 that path is no worse than the
  card.
- **`gpu-float-ub32`, prompt 2, prefill worst KL (position 115 in the gate run):
  the limit of 1.0666e-4 lies inside the scatter of both builds.** Over it are 3
  of 17 files on the older build (largest 1.54e-4) and 4 of 17 on the newer one
  (largest 1.65e-4), p = 0.76, so the gate's 1.2064e-4 there is no regression to
  bisect.
- **What this does not show:** a small worsening, which 17 pairs would miss.

#### The same scatter on the RX 7900 XTX

Measured 2026-12-27 on the RX 7900 XTX (`Vulkan0`, RADV, Mesa 26.3.3), because
the release gate at `dbc3dd9a1` left the Int8 row there on prompt 1's decode
(`gpu` and `gpu-ub32`, mean KL 2.8604e-2 over 2.7e-2). The method and the 24
files of "How far one ulp moves the 33-token prompt" (seeds 2 to 25),
configuration `gpu`, prompt 1, on an older build (`609079840`) and a newer one
(`dbc3dd9a1`):

| Run                     | Phase   | Mean KL: min, median, max | Over 2.7e-2 | Worst KL: min, median, max | Over 0.52 | Outside  |
| ----------------------- | ------- | ------------------------- | ----------- | -------------------------- | --------- | -------- |
| `609079840`             | prefill | 1.82e-4, 2.85e-4, 4.36e-4 | 0           | 3.50e-3, 5.69e-3, 9.33e-3  | 0         | 0 of 24  |
| `dbc3dd9a1`             | prefill | 1.71e-5, 2.08e-4, 3.63e-4 | 0           | 1.80e-4, 4.18e-3, 7.54e-3  | 0         | 0 of 24  |
| `609079840`             | decode  | 1.49e-3, 5.95e-3, 6.00e-2 | 2           | 9.03e-3, 4.97e-2, 4.27e-1  | 0         | 2 of 24  |
| `dbc3dd9a1`             | decode  | 2.14e-3, 4.69e-3, 2.83e-2 | 1           | 8.59e-3, 3.34e-2, 2.31e-1  | 0         | 1 of 24  |
| the CPU's own int8 path | prefill | 1.18e-2, 1.25e-1, 1.43e-1 | 23          | 4.45e-2, 1.27, 1.55        | 23        | 23 of 24 |
| the CPU's own int8 path | decode  | 6.38e-3, 5.63e-2, 7.49e-2 | 23          | 4.45e-2, 3.30e-1, 5.14e-1  | 0         | 23 of 24 |

- **No worsening shows in the decode.** Paired by file, p = 0.86 (Wilcoxon
  signed rank on the log of the mean KL, two-sided), and it is the higher one on
  10 of 24 files. The unchanged file, not counted in the table, goes from 2.7e-3
  to 2.86e-2; both builds leave the row on other files.
- **The prefill moved, towards the reference:** the newer build is lower on 17
  of 24 files (p = 0.004), and both are far inside the row.
- **By the rule fixed before the runs this is "undecided", not "sensitivity"**,
  which asked for p of 0.05 or more and files on both sides of the row in both
  phases. The prefill meets neither. The decode, the phase that failed the gate,
  meets both.
- **What this does not show:** a small worsening, which 24 pairs would miss, and
  anything about prompt 2.

### f16 subnormal activation scales

`quant_q8` stores each block's scale `amax / 127` as f16, so a block whose
largest magnitude is under about 7.75e-3 gets an f16 subnormal scale. On the
gate's prompts only the 33-token one reaches such blocks, in its decode rows
(first at position 40, by the NaN build above). SPIR-V lets a driver flush f16
subnormals to zero where no denormal mode is declared, and infr declares none
(the one float-controls mode it declares is round-to-nearest, armed by a probe,
`arm_f16_rounding`). A flushed scale drops its block from every int8 dot. Both
AMD devices keep them. A scratch build that flushed them at the store (the int8
kernels unchanged) left the prefill as it was on both devices and took the
33-token prompt's decode mean from 9.18e-3 to 3.96e-2 (worst 0.562) on the
integrated GPU and from 8.27e-3 to 1.72e-2 (worst 0.225) on the 7900 XTX: a
driver that flushes them loses decode accuracy on this model.

Raising such a scale to f16's least normal value (2^-14) removes the hazard but
loses precision on those blocks, and on gemma-3 it moved the figures as the
previous section gives; it was not kept. What keeps the precision on a flushing
driver is the float-controls `DenormPreserve` mode for 16-bit floats on the
kernels that store and read the scales, armed only where a probe shows the
driver flushing (as the rounding mode is), so that every other device keeps its
modules; not built
([`gemma3-dp4a-int8-left`](../backlog/gemma3-dp4a-int8-left.md)).

**`int8_kernels_keep_f16_subnormal_scales`** (`kq_gemm_tests.rs`, ignored, in
the gate filter through `kind(lib)` of `infr-vulkan`) is the check a device runs
for it: on activations made only of blocks with subnormal scales, every stored
scale is f16's rounding of `amax / 127` (within one unit, never zero), and the
dense `mmq` GEMM, the dp4a K-quant GEMM and the `mmv_mw` decode GEMV match the
f64 decomposition from those codes and scales within 1e-5 of the term sum (worst
measured 1.1e-7). It passes on both AMD devices. Red runs: with the quantizer
flushing the scale at its store, it fails on the stored scale (`0x0000` where
f16 rounds to `0x039d`); with only the Q4_K dense `mmq` GEMM flushing it on
read, on that GEMM's decomposition (0.0619 against −0.0022), both on both
devices.

On Intel (RPL-U, Mesa 26.3.1 ANV, run by the Intel session on an earlier build
of this test, before the branch was rebased) the test passes with every int8
kernel run, worst error over the term sum 9.6e-8: ANV keeps f16 subnormal
scales, so they do not explain Intel's larger figures.

### Two int8 codes per activation (`gemm.mmq_lo`)

Built from the simulation above, as the Vulkan tuning parameter
`gemm.mmq_lo@<format>` (off by default for all 18 `MMQ_DTYPES`; unqualified
`INFR_TUNE=gemm.mmq_lo=true` or `--set kernels.vulkan.tune.gemm.mmq_lo=true`
turns it on for every format; the class row `intel-xe-lp-anv-integrated-mmq-lo`
turns it on for integrated Intel Xe1 under Mesa ANV, where one code was measured
outside the bounds for gemma-3, while `intel-xe-lp-anv-integrated-mmq-lo-q2-off`
disables `@q2_0` and `@pq2_0` there). The discrete class row
`intel-xe1-discrete-gemm-mmq-lo` turns it on for the 16 other formats on
discrete Intel Xe1 under Mesa ANV, leaving `@q2_0` and `@pq2_0` off because both
pass their gates on one code there and two codes cost speed.

`quant_q8`'s `-DLO` build rounds a block's scale `amax/127` up to a value f16
holds (`dact`; a subnormal one up to its own grid; past f16's largest finite
value it keeps the plain build's rounding, so 65504 below 65520 and inf from
there), rounds the first code against it, adds a second int8 code per element
for the remainder on a fixed step of `dact / QUANT_Q8_LO_DIV` (never stored, so
no f16 subnormal coarsens it), and writes as `slo`, in f32, what `sact`'s own
f16 rounding and the second code leave of the block's sum, in units of that
step, so a format whose weights carry a min (Q4_K, Q5_K, Q4_1, Q5_1) gets its
min term to f32 rounding too. (The first build stored `slo` as f16; its integer
part reaches several thousand, where f16 steps by up to 4, so the min term was
off by up to about `2·dact/254·|min|` per block.) The non-coopmat tier's
`NcGemm::Mmq` arm (`nc_prefill_gemm`) then runs a `-DACT_LO` build of its GEMM,
which stages the second code beside the first and dots both against each staged
weight tile: the Q4_K, Q5_K, Q6_K, Q4_1, Q5_1, Q5_0, Q8_0, Q4_0 and IQ4_XS `mmq`
tiles, and the dp4a K-quant GEMM (Q4_K, Q5_K, Q6_K) where its shared memory
(`dp4a_kq_lo_shared_bytes`) fits the device. The formats without a `-DACT_LO`
build, all without a block-sum term, run their plain GEMM once per code and add
the second output scaled by `1/QUANT_Q8_LO_DIV`. Cooperative-matrix devices, the
CPU, the decode GEMVs and the routed experts' GEMMs are untouched.

On the Arc A750 (Vulkan0, Mesa ANV 26.3.3), the row costs speed; its reason is
accuracy: the deep Qwen3 test. At 8,192 tokens `gpu_deep_tolerance_qwen3` fails
on Int8 prefill `logit_dev_max` with the previous defaults in both builds:
216.1% of the 2.9000e-02 limit on `33035fed` (release `gpu_tolerance` binary of
`0e2bf516`, a commit on the contributor's fork, not in this repo, based on
`33035fed`), 145.6% on `2da866610` (release `gpu_tolerance` binary of
`16590e76d`, a commit on the contributor's fork, not in this repo, based on
`2da866610`); `54af6cea` lies between them, the likely reason, not isolated;
#191 and #194. With one code
(`INFR_TUNE=gemm.dp4a_kq=false,gemm.mmq_wide=128x64,gemm.mmq_lo=false`) the
figure is 3.2076e-02 = 110.6% on `2da866610` (the `16590e76d` binary); the other
limits pass and all 89 tokens above the 1.000-nat margin agree. The rows pass at
4.2% on `33035fed` (the `0e2bf516` binary; 1.2315e-03) and 6.3% on `2da866610`
(the `16590e76d` binary; 1.8177e-03; closest figure 79.7%, Float prefill
`logit_dev_max` 1.9923e-03 <= 2.5000e-03). This is one model at one depth,
against a limit measured at 16,384 tokens. One code misses it by 10.6% on one
build, and this figure moved by a third between two builds with the previous
defaults, so one code may pass on another. Two codes stayed at 4.2% and 6.3%.
The row costs 29% to 43% of prefill speed at d0 and 4% to 22% at depth.

Gemma-3's 33-token prompt is the scatter above ("How far one ulp moves the
33-token prompt"): `gpu_seam_tolerance_gemma3` with the previous defaults
(`INFR_TUNE=gemm.dp4a_kq=true,gemm.mmq_wide=off,gemm.mmq_lo=false`; #194's
`attn_decode.short_pipeline=hd128` row stays on) failed on `33035fed` (the
`0e2bf516` binary; Int8 prompt 1 prefill KL max 6.9442e-1, mean 7.6321e-2;
decode mean 5.8608e-2) and passes on `2da866610` (the `16590e76d` binary;
prefill KL max 3.0103e-1, mean 1.6048e-2; decode mean 2.2470e-02 = 83.2% of
limit); `54af6cea` lies between them, the likely reason, not isolated. On
`2da866610` (the `16590e76d` binary), all three arms pass: the rows (default
tuning, which selects the row) at 43.0% closest (`FloatNoCoopmat` decode
`logit_dev_max` 5.1606e-03 <= 1.2000e-02); the previous defaults and the
one-code arm
(`INFR_TUNE=gemm.dp4a_kq=false,gemm.mmq_wide=128x64,gemm.mmq_lo=false`) at 83.2%
(`Int8` decode `kl_mean` 2.2470e-02 <= 2.7000e-02). On prompt 1 the prefill mean
is about 1,800 times smaller with two codes (8.9262e-06 against 1.6048e-02; rows
prefill KL max 1.7802e-04, decode mean 5.0483e-03 = 18.7%). The 33-token prompt
reaches neither the dp4a K-quant tile (past `gemm.dp4a_kq_min_rows` = 64 rows)
nor the wide tile (`gemm.mmq_wide_min_m` = 65), so both one-code arms run the
same 64x64 one-code tile: prompt 1 compares one code with two and nothing else.
The deep Qwen3 test is the one that separates all three arms.

Both `gpu_seam_tolerance_bonsai2_pq2_0` and `gpu_seam_tolerance_bonsai2`
(`Q2_0`) pass on the A750 on one code (the `16590e76d` binary): PQ2_0 closest
KvQ8 decode `logit_dev_max` 1.7921e-03 <= 3.1000e-03 = 57.8% of limit; Q2_0
1.7921e-03 <= 2.7000e-03 = 66.4%, and the control with the previous defaults
gives the same 66.4%; the row leaves both formats on one code because both pass
there and two codes cost speed, as on integrated Xe1. `mmq_lo` leaves `Q2_0` on
one code, and the wide tile does take its prefill. Bonsai 2 `Q2_0` passes with
and without the rows, all printed figures equal (the wide one-code tile gives
the same result as the 64x64 one here). On `33035fed` (the `0e2bf516` binary)
`Q2_0` failed its `gpu` prompt 2 Int8 decode row (`kl_max` 1.1091e-02 over
5.9e-3, mean 4.0159e-4 over 3.4e-4, top-k cosine 0.996275 under 0.9964) and on
`2da866610` (the `16590e76d` binary) it passes (`kl_max` 6.3018e-4, mean
9.9916e-5, cosine 0.999356); `54af6cea` lies between them, not isolated
(`backlog/mx550-bonsai2-decode-bound.md` has the same figures).

The later gates on the same `16590e76d` binary pass with the rows:
`gpu_seam_tolerance_qwen35`, closest `Int8` decode `logit_dev_max` 1.6701e-02 <=
2.7000e-02 = 61.9% (`gpu-ub32` prompt 2; four `UNEXPECTED` shadow lines for
mixed prefill); `gpu_seam_tolerance_lfm3_q4`, closest `Int8` prefill
`logit_dev_max` 3.0629e-02 <= 6.5000e-02 = 47.1% (four `UNEXPECTED` shadow lines
for mixed prefill); and `gpu_deep_tolerance_qwen35` at 8,192 tokens, closest
`Int8` decode `logit_dev_max` 1.0027e-02 <= 2.4000e-02 = 41.8%. On this card
those shadow lines are only logged. `gpu_deep_tolerance_gemma3` at 8,192 tokens
fails in all three arms, least with the rows (Int8 prompt 0, 8,257 tokens):

| Arm               | Prefill KL max | Prefill KL mean | Decode KL max | Decode KL mean |
| ----------------- | -------------- | --------------- | ------------- | -------------- |
| the rows          | 1.6779e-05     | 8.3612e-07      | 2.4625e-01    | 8.3483e-03     |
| previous defaults | 4.1428e-02     | 2.1416e-03      | 4.0204e-01    | 1.3941e-02     |
| one code          | 2.9393e-02     | 1.8260e-03      | 6.7084e-01    | 2.3018e-02     |

The decode limits are 2.0000e-01 max and 6.6000e-03 mean; nearly all of the
decode miss is at position 8275, and the one-code arm also misses
`logit_dev_max` there (1.0062e-01 over 9.3000e-02). The deep row's limits were
set at 16,384 tokens; the card has now run it there on a 16,449-token prompt,
where the rows and the previous defaults both pass: the rows measure prefill KL
max 1.2393e-5, decode KL max 2.7003e-3 and mean 1.8935e-4, and the previous
defaults 3.2952e-2, 3.9976e-3 and 3.4540e-4, against limits 2.0e-1 and 6.6e-3.
The 8,192-token failure is one position (8275), not a drift with depth.

`gpu_seam_tolerance_bonsai2_ptq1_0` and `gpu_seam_tolerance_bonsai_q1_0` fail
with and without the rows on a Float-only row (the A750 runs Int8); the
maintainer landed Int8 rows for both in `b000d2eaf`, after this run.

**Op level** (`two_code_gemms_match_the_exact_dot`, `kq_gemm_tests.rs`): on rows
of four kinds (gemma-3-like outliers over five decades; all-positive rows with
large block sums at three magnitudes; positive rows at 1e-3 and 1e-4, whose
scales are f16 subnormals; mixed signs at 5e-3) and weights with a quantized
model's mins (about half the block's range), every format and path the tier runs
is held to its f64 decomposition within 1e-6 of the term sum, the min term taken
on the block sum of the reconstructed codes rather than on the stored sums
(worst measured 2.9e-7), and two codes to the exact f64 dot of the f32
activations at least 100 times closer than one code over the whole output.
`DEC_TOL` (1e-6) and `LO_GAIN` (100) are fixed regression limits at this
fixture's K = 512, not computed bounds. Measured gain, the same on both AMD
devices to a unit: Q4_K 161, Q5_K 145, Q6_K 285, Q5_0 219, Q8_0 235, Q4_0 196
(plain and two-pass), Q4_1 346, Q5_1 263 (the same for each path of a format on
AMD); on the A750 only, Q4_0's fused leg 196 and IQ4_XS's legs 279 each. On the
Arc A750 the Q4_0 fused leg measures 5.0217e-5 against the exact dot to the
two-pass arm's 5.0222e-5 (ratio 1.000, fused not worse), and 8.86e-8 against the
f64 decomposition to 7.58e-8 (ratio 1.168, 16.8% worse, both inside 1e-6); the
IQ4_XS fused leg measures 5.6182e-5 to the two-pass arm's 5.6182e-5 (ratio
1.000) and 1.02e-7 to 1.12e-7 on the decomposition (ratio 0.912, fused better),
both inside 1e-6. Red runs, each a scratch build of the shader: `slo` stored as
f16 fails the Q4_K fused tile's decomposition (1.05e-6 of the term sum over
1e-6). The test also holds the stored sums directly, block by block:
`sact + slo·dact/254` against the f64 sum of the reconstructed codes within 1e-7
of the block's absolute sum (`dact·q` sums exactly in f32, so only `slo`'s own
f32 rounding is left). The f32 build measures 5.9e-10 at worst; `slo` stored as
f16 misses at the first block it reaches, 1.2e-6. On the first build (f16 `slo`,
the decomposition read from the stored sums): the block-sum remainder left out
of `slo` gave a gain of 28 on Q4_K and failed the six min-carrying paths; the
scale rounded to the nearest instead of up (the second code then saturates where
a subnormal scale rounds down) failed all fifteen paths (Q4_K gain 23, Q6_K 38);
a second code left zero failed all fifteen (gain 1); the fused Q4_K tile without
the second code's min term missed its decomposition (7.4195 against 7.4112). For
Q4_0's fused tile four scratch builds fail the decomposition assertion on the
figure at row 0 col 0 (got against 0.029803754): the second code left out
(0.029142743), the second code dotted from `As` in place of `As2` (0.02925747),
`qsum2` not cleared per block (0.030860761), and `1/254` left out (0.19704022).
For IQ4_XS's fused tile, four scratch builds fail the same decomposition
assertion on the figure at row 0 col 0 (got against 1.587922884, term sum
37.224392): the second code left out (1.806822), the second code dotted from
`As` in place of `As2` (1.8139353), `qsum2` not cleared per block (1.3991374),
and `1/254` left out (-53.79355); taking the second code's term on the next
sub-block's scale fails there too (2.1414144). No tolerance gate runs a Q4_0 or
IQ4_XS model; the exact-dot kernel tests carry their accuracy evidence.
`gpu_seam_matches_cpu_qwen3_iq4xs` passes on the A750 and its prompt builds
`native_gemm_mmq_iq4_xs_lo`, so that seam check covers this build. A 256-token
greedy smoke of Q4_0 and IQ4_XS on Qwen3-0.6B at 22 and 3,949 tokens gives the
same text with `INFR_FULL_BARRIER=1` and without; against two passes, three of
the four texts part after 11 to 45 tokens, at near ties, because the last prompt
token and the reply tokens decode on one int8 code. With that last token decoded
in float, the two routes agree within 0.009 nat on the top five tokens, and both
are within 0.014 of an all-float run (one code 0.14 to 0.32).

`two_code_quantizer_matches_the_plain_one_at_f16_range_edges` holds the `-DLO`
quantizer to the plain one where rounding the scale up cannot hold: a block with
`amax/127` = 65510 gets 65504 from both, and blocks holding an inf, one NaN, or
only NaNs get the plain build's scale class (inf, finite, NaN on both AMD
devices: their subgroup max drops a single NaN). Through the Q8_0 GEMM each
output is finite where the one-code output is, and the 65510 block's row comes
much closer to the exact dot than one code (1.7e-6 against 3.7e-4 of the term
sum). Red runs: the old `f16_ceil` gives that block inf where the plain build
gives 65504, and reads the all-NaN block's scale as -0.0; keeping `f16_ceil`'s
guard but not the 65504 clamp leaves the row at 9.2e-5, four times closer than
one code where the test asks ten. A block of 32 elements of 3000, whose sum
(about 96000) is past f16's range, stores `sact` as inf both ways; through the
Q4_1 GEMM (which adds the sum times the weight min) every output then reads what
one code reads. Without leaving `slo`'s remainder out for such a block it reads
NaN where one code reads -inf.

`quant_q8_hi_split_block_at_f16s_largest_scale` holds the outlier quantizer
(`-DHI`) to its rule at the same edge: a split block whose rest has `amax/127` =
65510 stores 65504 and takes the outlier's remainder against it, so the code
times the scale plus the remainder is the outlier again. With `f16_ceil` alone
it stored 65504 but took the remainder against 65510, 4.6e-6 of the outlier off.

`two_code_linear.rs` drives the parameter through the adapter
(`nc_prefill_gemm`): a prefill `Op::Linear` on the non-coopmat tier, the
parameter on against off, for four formats with a `-DACT_LO` build (Q8_0, Q5_K,
Q4_0, IQ4_XS) and two that take the two-pass arm (Q3_K, IQ4_NL). Two codes
measure 309, 205 and 247 times closer to the exact dot than one for Q8_0, Q5_K
and Q3_K on both AMD devices, and 233 (Q4_0), 151 (IQ4_XS) and 249 (IQ4_NL) on
the A750, the same three gains as on the Raphael iGPU under RADV. The test also
checks the route: the two-code quantizer for every format, and `add_scaled` and
no two-code GEMM for Q3_K and IQ4_NL. With the parameter ignored in the adapter
it stops at Q8_0 with "the two-code quantizer did not run".

The tests need a device with a packed int8 dot, and skip where it is off.

**Accuracy end to end**: `measure_gpu_tolerance` (`INFR_TOL_ONLY=gpu`, reference
cache on), the `gpu` configuration with `INFR_TUNE=gemm.mmq_lo=false` (one code,
the first build, based on `main` at `3cadb520`; this round does not change the
one-code path) and `=true` (two codes, the `slo`-in-f32 build, based on `main`
at `53d15f19`), mean KL (worst) against the CPU reference per prompt. Integrated
GPU (AMD Windows driver 2.0.353) and RX 7900 XTX with `INFR_NO_COOPMAT=1`:

| Model, prompt          | Device               | prefill, one code | prefill, two codes | decode, one code  | decode, two codes |
| ---------------------- | -------------------- | ----------------- | ------------------ | ----------------- | ----------------- |
| gemma-3-1b, 12 tokens  | integrated           | 6.34e-3 (1.76e-2) | 9.44e-7 (3.75e-6)  | 4.72e-3 (1.02e-2) | 2.65e-4 (6.44e-4) |
| gemma-3-1b, 33 tokens  | integrated           | 6.00e-3 (2.35e-2) | 2.19e-5 (5.08e-4)  | 6.35e-3 (2.72e-2) | 1.51e-2 (1.30e-1) |
| gemma-3-1b, 180 tokens | integrated           | 9.06e-3 (1.91e-1) | 1.53e-6 (1.72e-5)  | 1.73e-3 (4.07e-2) | 9.09e-5 (8.00e-4) |
| gemma-3-1b, 12 tokens  | 7900 XTX, no coopmat | 7.14e-3 (1.56e-2) | 2.38e-6 (1.05e-5)  | 4.37e-3 (9.19e-3) | 2.91e-4 (1.08e-3) |
| gemma-3-1b, 33 tokens  | 7900 XTX, no coopmat | 5.97e-2 (3.60e-1) | 2.87e-5 (6.33e-4)  | 4.93e-2 (3.02e-1) | 2.22e-3 (1.68e-2) |
| gemma-3-1b, 180 tokens | 7900 XTX, no coopmat | 5.31e-3 (1.15e-1) | 1.64e-6 (1.40e-5)  | 5.73e-4 (3.87e-3) | 9.51e-5 (9.79e-4) |
| Qwen3-1.7B, prompt 0   | integrated           | 6.05e-4 (2.14e-3) | 1.25e-4 (2.66e-4)  | 3.15e-4 (2.47e-3) | 3.06e-4 (3.16e-3) |
| Qwen3-1.7B, prompt 1   | integrated           | 9.15e-4 (5.10e-3) | 3.50e-7 (1.38e-6)  | 1.23e-3 (5.09e-3) | 1.25e-3 (3.81e-3) |
| Qwen3-1.7B, prompt 2   | integrated           | 1.60e-3 (3.19e-2) | 6.43e-7 (7.92e-6)  | 1.60e-3 (1.07e-2) | 1.85e-3 (2.98e-2) |
| Qwen3-1.7B, prompt 0   | 7900 XTX, no coopmat | 1.00e-3 (2.59e-3) | 1.46e-4 (3.80e-4)  | 3.20e-4 (2.63e-3) | 3.81e-4 (6.62e-3) |
| Qwen3-1.7B, prompt 1   | 7900 XTX, no coopmat | 7.08e-4 (2.23e-3) | 2.75e-7 (1.09e-6)  | 1.52e-3 (5.29e-3) | 1.38e-3 (4.82e-3) |
| Qwen3-1.7B, prompt 2   | 7900 XTX, no coopmat | 2.04e-3 (7.99e-2) | 5.97e-7 (2.70e-6)  | 1.01e-3 (5.51e-3) | 1.35e-3 (2.55e-2) |

With two codes the prefill rows drop to the float runs' order or below on both
models and both devices; gemma-3 on the 7900 XTX without coopmat, outside its
Int8 row on one code (33-token prompt, 5.97e-2 over 2.7e-2), sits at 2.87e-5.
The decode rows keep the one-code decode GEMVs, and on gemma-3's 33-token prompt
on the integrated GPU they measure higher with two codes than with one (1.51e-2
against 6.35e-3, still under the row's 2.7e-2 mean bound): the decode attends to
a more exact KV through the same one-code GEMVs, and these figures move by that
much between computations of equal accuracy ("How unsteady these figures are").
Qwen3-1.7B (Q4_K/Q6_K, the dp4a K-quant GEMM) had no tolerance row then; it was
within the Int8 bounds of the other models on one code already in mean KL (its
worst KL, below, is above them). Its Int8 row, set 2026-11-29 ("The table"),
takes its steady KL bound from the same one-code path on the 7900 XTX without
coopmat, which measured the same 7.99e-2 on 2026-11-29.

**The fused builds against the two-pass ones.** The first build ran gemma-3 3 to
7 times worse with its fused tiles than with two plain passes, but that build
had the min-term and subnormal-step defects above, which the two paths did not
share in equal measure. With the fixes, a scratch build that sends the formats
without a block sum (gemma-3's Q5_0, Q8_0 and Q6_K Linears) through two plain
passes and keeps Q4_K fused gives, against the fused build (both with `slo` in
f16; `infr tune check`, 33-token prompt, prefill mean): 6.46e-5 against 1.09e-4
on the integrated GPU and 3.85e-5 against 1.04e-5 on the 7900 XTX without
coopmat; on the 180-token prompt 1.32e-6 against 2.09e-6 and 2.20e-6 against
1.93e-6. The order flips between devices and both sit far below every bound, so
the fused accumulation is no worse than summing apart; nothing to fix.

**Speed** (`infr bench <model> --dev <dev> -r 3 --json`, `-p 512 -n 0` and
`-p 0 -n 128`, six rounds alternating the order of `main` and the two-code arm,
each arm rotating two copies of its binary, then two rounds of `main` with
`--set kernels.vulkan.i8_dot=false`; medians of the rounds' averages, t/s; total
CPU load 4 to 10% throughout). `main` is `0006fdb3` (one code; its one change
past the branch's base then is an Intel class row, which neither device
matches); the two-code arm is the first build, based on `main` at `3cadb520`,
with `--set kernels.vulkan.tune.gemm.mmq_lo=true`. Same AMD driver as above:

| Device               | Model             | Test  | one code | two codes        | int8 off        |
| -------------------- | ----------------- | ----- | -------- | ---------------- | --------------- |
| integrated           | Qwen3-1.7B Q4_K_M | pp512 | 229.59   | 138.07 (−39.9%)  | 10.21 (−95.6%)  |
| integrated           | Qwen3-1.7B Q4_K_M | tg128 | 26.75    | 26.74 (−0.0%)    | 8.35 (−68.8%)   |
| integrated           | gemma-3-1b Q4_K_M | pp512 | 234.80   | 180.09 (−23.3%)  | 15.55 (−93.4%)  |
| integrated           | gemma-3-1b Q4_K_M | tg128 | 20.20    | 20.19 (−0.1%)    | 11.07 (−45.2%)  |
| 7900 XTX, no coopmat | Qwen3-1.7B Q4_K_M | pp512 | 9586.22  | 5329.60 (−44.4%) | 601.29 (−93.7%) |
| 7900 XTX, no coopmat | Qwen3-1.7B Q4_K_M | tg128 | 457.82   | 454.42 (−0.7%)   | 332.19 (−27.4%) |
| 7900 XTX, no coopmat | gemma-3-1b Q4_K_M | pp512 | 11813.67 | 8063.79 (−31.7%) | 825.93 (−93.0%) |
| 7900 XTX, no coopmat | gemma-3-1b Q4_K_M | tg128 | 420.87   | 420.88 (+0.0%)   | 365.78 (−13.1%) |

The cost is the second int8 dot in the prefill GEMMs; decode does not change,
since its GEMVs keep one code. Against turning the int8 dot off, which is what
the Intel class row did before it was swapped for this parameter, two codes keep
most of the prefill speed. That is why the parameter is per device: on where one
code fails the bounds, off where it passes. The same cost under RADV, and what
switching it on for some formats only does, is in "How far one ulp moves the
33-token prompt" above.

That table is the build with `slo` in f16. Storing it in f32 was measured
against it on pp512 (same command, two codes on, six rounds alternating the two
builds, two copies of each rotated; the f16 build based on `main` at `3cadb520`,
the f32 one based on `53d15f19`, whose other changes past that base reach Intel
only). Medians, t/s: Qwen3-1.7B 137.29 to 134.19 (−2.3%) and gemma-3-1b 179.07
to 178.44 (−0.3%) on the integrated GPU; 5334.25 to 5303.63 (−0.6%) and 8041.02
to 8073.75 (+0.4%) on the 7900 XTX without coopmat. The integrated GPU's runs
were not in a quiet window (total CPU load 6 to 42% between rounds, against 5 to
11% for the 7900 XTX's). Re-run under the machine-wide perf lock
(`agent-lock perf`, the same command, six rounds, total CPU load 1.5 to 9.1%),
the f16 build based on `main` at `3cadb520` against the branch tip based on
`2ce44bc1`: Qwen3-1.7B 138.87 to 135.22 t/s (−2.6%; ranges 138.21 to 138.97 and
134.32 to 135.42, not overlapping). The cost is real on that device; the two
builds also differ by `main`'s changes between their bases, which were not
separated out.

## Elementwise per-kernel cases (plan 23 S5g)

[`per-kernel-elementwise-cases`](../backlog/per-kernel-elementwise-cases.md)
holds what plan 23 S5g leaves.

- The plan's planted fault does not show on RADV. `inversesqrt` replaced by
  `1.0 / sqrt` in a copy of `rmsnorm.comp`
  (`a_planted_rsqrt_as_one_over_sqrt_is_measured`) compiles to different SPIR-V
  but gives the same bits on all 38400 outputs of the family's case: the driver
  folds the reciprocal of the root back into its reciprocal-root instruction.
  With the scale `precise` the copy moves 12729 of 38400 outputs and its scale
  reaches 2.047 ulp of the exact root on 8192 rows whose mean square is exact
  (the built kernel 0.789). That is past `inversesqrt`'s 2-ulp allowance; it
  sits inside the family's bound (0.48 of it) only because the bound also allows
  the quotient `tot / dim` its 2.5 ulp, which on these rows is exact. So the
  test is a measurement, not a gate: a driver with a correctly rounded `sqrt`
  and `/` would give the copy no visible error, and a gate there would fail
  correct hardware. The precision faults that are gates are an f16 sum of
  squares in `rmsnorm` and, in the softmax, a scale cut to f16's mantissa and an
  f16 row sum. (Figures the same on the XTX and the Raphael iGPU.)
- The RMS check is judged only where an output's error is the reduction's.
  `the_rms_is_judged_only_where_a_conforming_exp_stays_under_it` evaluates each
  case on the host with an `exp` off by the spec's whole `3 + 2·|x|` ulp, one
  way every call (the worst bias a conforming driver may have), against the
  host's own `exp`: the norms without a gate do not move, `rmsnorm_gate` goes
  from 1.22 to 12.3 and the softmax cases from 13.7, 13.3 and 7.0 to 101, 70.5
  and 49.7 (units of `u·mag`). Ten times the floor and more, where the check
  fails at `RMS_MULTIPLE` (2), so a conforming device could fail them, and both
  are now held by the bound alone. The softmax's reduction keeps an
  `exp`-independent check from its production outputs: each is `e'·inv` with
  `inv = 1/tot'` and `tot'` the GPU's own sum of the same `e'`, so a row's
  outputs added in f64 come to `1 + δ_div − δ_sum` plus at most one u from the
  products, whatever `exp` returned. `row_sum_score` holds the RMS over rows of
  `(Σ row − 1)/u` to `RMS_MULTIPLE` times the host's plus two allowances the
  floor does not carry: the driver divide's 2.5 ulp, and a contraction term,
  `Σ w_i·|d_i|/u` per row, `d_i` the element's unfused argument less its fused
  one (`(x·scale − m0) − fma(x, scale, −m0)`, computed on the host), because
  without `NoContraction` the spec lets a driver contract `x·scale − m0` into an
  fma at one of the kernel's two `exp` sites and not the other, so the two
  exponents need not be the same bits. It also relies on `exp` giving the same
  bits for the same argument at both sites, which every driver does in practice
  but GLSL does not promise for an expression that is not `precise`. The term is
  zero where `x·scale` is exact (scales 1 and 0.5) and 7.68 u at scale 0.7. On
  the XTX and the Raphael iGPU (the same figures) the cases sit at 1.078 to
  1.550 u against limits of 5.053 to 14.128 u, and the f16 row sum fails it at
  5738 times its limit (it passed the worst-case bound's 1.26 times only
  narrowly). `rmsnorm_gate`'s reduction is the same code as `rmsnorm`'s, whose
  RMS is still judged.
- The activations, which only the worst-case bound judges, measure at most 0.50
  of their bound on the XTX.
- Each RMS-judged norm also holds the other enumerated forms (`norm_forms`: in
  order, reversed, pairwise or cross pairs `dot`, or a chain from `ss`; squares
  and output multiply-adds fused or not) to `RMS_MULTIPLE` times the floor
  (`bfab1ad7`), and the measurement names the forms a device matches; on exact
  squares fusing is invisible, so it tells the `dot` orders apart, not
  contraction. The `dot` chains started from `ss` move nothing on the 4096-wide
  case, where each of the 1024 threads takes one `vec4` and `ss` is zero. The
  norms' mean is now `precise`, which `glslc` carries back to the squares and
  the row sum as `NoContraction`: a conforming driver can no longer fuse a
  square into `ss`, or start a `dot` chain from it. Those forms are still
  checked. Fusing inside `dot` and in an output's multiply-add stays open. The
  Intel Xe1 now adds `rmsnorm_wide`'s `dot` in order, as the MX550 does; RADV is
  not measured with the `precise` mean.
- The floors assume 32-lane subgroups, which every reducing kernel here pins
  (`kernel_sg(.., 32)`).

## MoE, EXL3 and recurrent per-kernel cases (plan 23 S5h)

Recorded 2026-12-09 on the RX 7900 XTX and the Raphael iGPU (RADV), and
2026-12-10 on Intel Xe1 and the NVIDIA MX550, when plan 23 S5h ran its cases:

- **The floors are the kernels' order, fused.** `measure_reduction_orders` on
  the RX 7900 XTX, the Raphael iGPU (RADV) and Intel Xe1 (`Vulkan0`, Mesa ANV)
  alike: the accumulates, the Q4_0, Q8_0 and Q6_K expert GEMMs and `shortconv`
  equal the model with each `acc += a·b` fused into an fma, bit for bit; Q4_K's
  (plain and `_hi`) equals it only with the term reassociated as "The int8
  minimum term's form on each driver" records, `fma(−mm, sval, fma(x, q, acc))`
  (`fma-contracted, min after`). On NVIDIA MX550 (`Vulkan1`, proprietary
  620.85.02), Q4_K `moe_mmq` (`native_gemm_mmq_q4k_xp`, `xp32`, `xp128`, `xp32w`
  and their `_hi` builds) matches `fma-contracted` (as-written minimum term) bit
  for bit instead of RADV/Xe1's `fma-contracted, min after`. The floors take the
  RADV models (`ACC_FLOOR`, `MMQ_FLOOR`, `RECURRENT_FUSED`); the as-written
  models differ in a third to two thirds of the outputs. The EXL3 trellis GEMV
  equals its shader's order with the explicit `fma` kept fused (`MMV_FLOOR`),
  the as-written model differing in 70 to 77 percent of the outputs; the
  Hadamard transforms and `exl3_reduce_had` equal their one written order (the
  reduce's reassociated plane sums, checked past two planes, are candidates
  only). `conv1d_silu` and `deltanet` match neither, the host's `exp` not being
  the driver's.

Recorded 2026-12-09, when plan 23 S5h landed:

- **Mirrors beside the floors.** `seam_op_parity/moe.rs`'s `moe_ref`,
  `select_experts` and `softmax_ref`, and the MoE parity tests' Vulkan halves,
  stay: they are the CPU routing semantics and the only check of the small-m
  arm's `native_id_f32`. In `moe_batched_ffn_widths.rs` the batched arm's
  `MAX_REL` stays as the guard against columns left unwritten (the bug the file
  was written for), now documented as that rather than a precision bound; the
  small-m arm's `SMALL_M_MAX_REL` and the dispatch check stay.
- `moe_weight_scale` (no multiply-add, one rounded multiply per output) reaches
  1.000 of its half-ulp bound, which a tie meets exactly; not a fault.

**Recorded 2026-12-09 (`c6aae912`), when plan 23 S5h landed:** the offsets of
the three S5h data-type workarounds, each from the case named.

- **`exl3.prefill_coopmat`:** Against one reference, the f64 product over the
  f32 activations, the coopmat leg is 1.5e-4 to 2.5e-4 off and the fma leg
  4.0e-7 to 1.9e-6 (outliers 100 to 10000, `measure_exl3_prefill_coopmat`).
- **`quant_q8.experts_hi`:** On the outlier tokens' slots, the plain build loses
  0.29 to 0.36 of the output past the outlier's own term (outliers 1500 and
  10000; 0.038 to 0.065 at 100), the outlier build 0.011 to 0.014, so it cuts
  the loss about 25-fold; whole-output offsets hide most of this (6.1e-3 against
  2.3e-4 at 1500), `measure_experts_hi`.
- **`mmv_mw.moe_float`:** Nothing in the int8 GEMV is MoE-specific, and it
  passes its own bound, but on a first-token outlier row (a worst case, not a
  typical decode row) it loses 0.14 to 0.41 of the output past the outlier's own
  term at outliers 1500 and 10000 (0.025 to 0.043 at 100), `measure_moe_float`.

## F16 GEMV per-kernel cases

The F16 builds of `native_gemv_bf16.comp` have their own family, `f16_gemv`
(`src/kernel_precision/f16_gemv.rs`), driving the recorder. Recorded 2026-12-22,
when the builds landed, on the Raphael iGPU (RADV RAPHAEL_MENDOCINO,
`vulkan-radeon` 1:26.3.2-1), with `INFR_DEV=Vulkan1` and
`cargo nextest run -p infr-vulkan --run-ignored all --test-threads 1`:

- `f16_gemv_matches_its_emulation`: 54 cases pass, worst ratio to the bound
  0.0111, worst RMS over its floor 1.115.
- `measure_reduction_orders`, every width alike: the class each case is held to
  equals the kernel bit for bit at k = 512 and 4096, except the multi-row loop
  over an even weight offset at k = 4096. There a step sums two chunks,
  `Order::Dot8Rows` writes it in the source's order, and no class matches (304
  of 1024 outputs differ from `Dot8Rows`, 484 from `Dot8`, 633 from `Dot8Odd`).
- At one chunk per lane (k <= 512) the multi-row loop is held to `Order::Dot8`,
  as `native_mrow_bf16` is: nothing is summed across chunks, and the kernel
  equals `Dot8` bit for bit, `Dot8Rows` differing in 421 of 1024 outputs.

The mismatch at k = 4096 is acceptable because a floor needs only the class of
the order: the same lanes, the same chunks paired the same way. A case's RMS is
judged against `bound::RMS_MULTIPLE` times its floor's, which leaves room for
the order a compiler picks inside a step.

## K-quant GEMV per-kernel cases

The GEMVs over Q4_K and Q6_K weights have their own family, `kq_gemv`
(`src/kernel_precision/kq_gemv.rs`), driving the recorder:
`native_gemv_kq_fma*`, `native_gemv_kq_warp*` and the experimental
`exp_native_gemv_kq_warp*`, with their multi-row twins and residual builds.
There is no Q5_K build. Each output is held to a bound taken on the leaves the
shader adds, so a Q4_K minimum or a Q6_K rebias that cancels in the decoded
weight still counts (the int8 builds' leaves are their exact integer dots over
groups of four codes), and the RMS to the shader's own f32 arithmetic on the
host, which every enumerated order of a subgroup add has to fit. Planted tests
drop a superblock and clear a Q4_K minimum in each kernel family, and
`INFR_DEV=Vulkan0 cargo nextest run -p infr-vulkan --lib --run-ignored all -E 'test(kq_gemv::)' --test-threads 1 --no-capture`
runs them.

Recorded 2026-12-27, when the cases were first run, on an Intel Xe1 (RPL-U, Mesa
ANV 26.3.1) and an NVIDIA MX550 (620.85.02) with that filter: every case passes
on both, the worst output at 0.0135 of its bound and the worst RMS at 1.000 of
its floor, and each planted fault fails. On both, the adjacent tree matches the
device bit for bit on the one-row shape `measure_reduction_orders` takes. The
nearest another order comes to `RMS_MULTIPLE` is lanes in turn on the int8 Q4_K
build, at 1.977 times the floor (one row, `k` 768, on the MX550).

## Data-type offset report (plan 23 S6)

Independent of any GPU or driver, `infr_llama::tolerance::offsets` measures the
inherent accuracy cost — the **offset** — of each canonical data-type class by
running the emulated CPU reference (`infr_cpu::CpuBackend::reference_emulating`)
along the f32 CPU reference's greedy tokens (and expert selections on MoE
models) and scoring it against the f32 CPU reference itself.

**Canonical data-type profiles** (`infr_cpu::emulation::DataTypeProfile`, built
via `Emulation::for_profile`; every profile keeps `Part::Router` and lone
`Op::MoeRoute` routers in f32 per S5i):

| Profile        | Linear emulation                                                      | Attention emulation             | KV cache & source rounding                  |
| -------------- | --------------------------------------------------------------------- | ------------------------------- | ------------------------------------------- |
| `f32`          | f32 activations, f32 weights (`LinearEmu::F32`)                       | `AttnEmu::F32`                  | default f16 KV, `Round::None` (exact `0.0`) |
| `f16-operand`  | f16 activations, f16 dense weights (f32 accumulation)                 | f16 Q and f16 P (`AttnEmu`)     | default f16 KV, `Round::None`               |
| `bf16-operand` | bf16 activations, bf16 dense weights (f32 accumulation)               | f16 Q                           | default f16 KV, `Round::None`               |
| `int8`         | 32-element block plain int8 (`Q8_PLAIN`, f16 scale, `MinSum::Stored`) | f16 Q                           | default f16 KV, `Round::None`               |
| `kv8`          | f32 compute (`LinearEmu::F32`)                                        | f16 Q, f16 K, f16 V (`AttnEmu`) | `q8_0`/`q8_0` KV, `kv_source = Round::F16`  |

FP8 is omitted until `infr_core::emulate` emulates FP8 operands
([`rdna4-matrix-units`](../backlog/rdna4-matrix-units.md)).

**Depth-invariant per-data-type budgets**
(`infr_llama::tolerance::offsets::BUDGETS`): keyed strictly by
`(DataTypeProfile, OffsetPhase)` (`first`, `prefill`, `decode`), never by model,
device, or prompt depth. The exact same budget governs both the three short
prompts (`short`) and the frozen 16K prompt (`deep-16k`, `DEEP_DEPTH = 16384`),
so error that grows past budget at depth fails. Budgeted metrics follow Plan 23:
`kl_max`, `kl_mean`, zero top-1 disagreements above a fixed per-profile near-tie
exemption (in nats), and zero MoE routing flips above a fixed multiple of the
uniform expert share (`1 / n_experts`). Logit deviation, top-k cosine, and rank
are not budgeted.

| Profile        | Phase   | `kl_max` | `kl_mean` | `near_tie` (nats) | MoE `route_near_tie_share` |
| -------------- | ------- | -------- | --------- | ----------------- | -------------------------- |
| `f32`          | all     | `0.0`    | `0.0`     | `0.0`             | `0.0`                      |
| `f16-operand`  | first   | `2.5e-3` | `5.0e-4`  | `0.25`            | `0.25`                     |
| `f16-operand`  | prefill | `1.5e-2` | `5.0e-4`  | `0.25`            | `0.25`                     |
| `f16-operand`  | decode  | `1.5e-2` | `5.0e-4`  | `0.25`            | `0.25`                     |
| `bf16-operand` | first   | `5.0e-2` | `1.5e-2`  | `1.00`            | `0.50`                     |
| `bf16-operand` | prefill | `3.0e-1` | `2.0e-2`  | `1.00`            | `0.50`                     |
| `bf16-operand` | decode  | `3.0e-1` | `2.0e-2`  | `1.00`            | `0.50`                     |
| `int8`         | first   | `1.5`    | `2.5e-1`  | `2.50`            | `0.50`                     |
| `int8`         | prefill | `1.5`    | `1.5e-1`  | `2.50`            | `0.50`                     |
| `int8`         | decode  | `1.0`    | `1.0e-1`  | `2.50`            | `0.50`                     |
| `kv8`          | first   | `1.5e-1` | `5.0e-2`  | `2.50`            | `0.25`                     |
| `kv8`          | prefill | `2.5`    | `1.0e-1`  | `2.50`            | `0.25`                     |
| `kv8`          | decode  | `2.0`    | `1.0e-1`  | `2.50`            | `0.25`                     |

Budgets are anchored with ~2× headroom above the worst measured offsets across
the checked-in models (`Qwen3-0.6B-Q4_K_M.gguf` short + 16K,
`gemma-3-1b-it-Q4_K_M.gguf` short + 16K, `Qwen3-1.7B-Q4_K_M.gguf` short, and
`Bonsai-1.7B-Q1_0.gguf` short). `gemma-3-1b` sets the `f16-operand`
(`kl_max 6.50e-3`), `bf16-operand` (`1.23e-1`), and `int8` (`7.53e-1`,
`widest_miss 2.026` nats) ceilings; `Qwen3-1.7B` sets `kv8` prefill `kl_max`
(`1.14e0`) and `Qwen3-0.6B` sets `kv8` `widest_miss` (`1.627` nats).

**Generated report and CI verification.** The generated report lives at
`crates/infr-llama/src/tolerance/offsets.toml`. Its `[inputs]` section records
`schema_version`, `first_rows`, `n_decode`, `deep_depth`, `deep_tail`,
`prompts_digest` (SHA-256 over `PROMPTS`, `DEEP_TEXT_SHA256`, the scalar
constants, and every budget's near-tie margin), every profile's `fingerprint`
and sorted human-readable `spec` lines, and each included model's `FileIdentity`
(never local paths). Normal CI runs
(`crates/infr-llama/tests/tolerance_offsets.rs`, requiring no GPU and no
downloaded models) verify that:

- `checked_in_offset_report_matches_inputs_and_budgets`: the checked-in file
  matches every live input, covers the complete
  `(model, prompt, profile, phase)` matrix across both `short` and `deep-16k`,
  holds every `f32` row to exact `0.0`, and passes every budget.
- `offset_report_input_mismatch_is_refused`: stale `prompts_digest`, profile
  `fingerprint`/`spec`, schema constants, or missing rows are refused.
- `offset_over_budget_fails`: planted `kl_max`, `kl_mean`, top-1 disagreement,
  non-zero `f32`, near-tie mismatch, and MoE `route_flips` each fail.
- `synthetic_model_generates_deterministic_offset_report_within_budgets`: the
  generator runs end-to-end on synthetic quantized (`Q8_0`) and MoE models,
  producing byte-identical TOML across runs with non-zero finite offsets for
  every non-`f32` profile.

**Regenerating `offsets.toml`.** When prompts, the deep fixture, a profile's
emulation, or the near-tie margins change, regenerate the file with cached
models on disk (using `INFR_TOL_REFCACHE=on` to reuse/cache CPU references):

```bash
INFR_UPDATE_OFFSETS=1 INFR_TOL_REFCACHE=on gatr job -- \
  cargo nextest run -p infr-llama --release --test tolerance_offsets \
  --run-ignored all --no-capture -E 'test(=generate_tolerance_offsets)'
```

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
