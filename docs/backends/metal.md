# infr-metal — Apple GPU backend architecture

State as of 2026-07-05 (the decode-parity campaign + spec decode, multi-slot
serve, native-read KV, MTP, and the replay-tape correctness fix all landed).
`crates/infr-metal` implements the same `Backend` seam as `infr-cpu` and
`infr-vulkan` on Apple's Metal API. It started as a correctness-first reference
(per-op command buffers, dequant-to-f32 everything) and was rebuilt
profiling-first; this doc records the architecture that emerged and the measured
reasoning behind it.

The crate reaches Metal through `objc2`, `objc2-metal` and `objc2-foundation`,
without default features: the root `Cargo.toml` names only the protocols and
classes it imports. It is compute-only, so it needs neither `objc2-quartz-core`
nor `block2`.

## Numbers

Current per-cell figures on the Apple M3 Pro (18 GB unified, Metal 4) are in the
device page,
[`perf/devices/apple-m3-pro-metal.md`](../perf/devices/apple-m3-pro-metal.md):
the 2026-12-30 `infr compare --standard` sweep of six model files against
llama.cpp (`7b923e60a`).

The notes below are from the July 2026 sweep (`e95d74b9`, 2026-07-04; ratios
`infr / llama.cpp`, >1 = infr ahead; recorded then, not re-measured here):

The SHORT TURN shape (a tiny suffix prefill on a warm session — multi-turn serve
TTFT) is healthy too: pp4@d4096 = 0.89× (0.6B) and 1.45× (4B, ahead) — the
m=2..8 multi-row GEMV and small-m attention routing cover it.

Sweep-internal rows run a few percent hot — a back-to-back sweep heats the chip;
only trust a SOLO re-probe for a regression call. **Decode is at parity.** The
prefill band decomposes by ablation (strip the dequant scale math: −2.4% of GEMM
time; strip ALL weight loads + decode: −9%) to a tile floor of ~6.9 TFLOPS —
~53% of the f16 `simdgroup_matrix` peak and about llama.cpp's own effective rate
— so what remains there is MMA/tile scheduling margin, not an addressable
component. Decode was weight-stream + launch-latency bound; the levers that
closed it are recorded below in the order the profiler surfaced them.

From the naive reference implementation: decode ~44×, prefill ~250×+. Model load
is ~10× faster than the repack era and resident weight memory is the raw mmap
only (−3 GB on 4B).

## Execution model: device residency, one command buffer per forward

`exec::Resident` tracks, per graph tensor, whether the current value lives in
the host mirror (`vals`) or a device buffer (`dev`/`loc`). GPU ops encode into
one shared command buffer (lazily opened, Metal automatic hazard tracking orders
intra-batch dependencies) and the batch is committed+waited only at a host-side
op or the final write-back. A decode forward is exactly one commit+wait; the
naive per-op barrier version spent ~90% of wall in ~75k command buffers per run.

Measured floors that shape everything else (probe tests in
`crates/infr-metal/tests/dispatch_overhead.rs`):

- dispatch + hazard barrier inside a batch: ~1.2 µs/kernel → op-count fusion is
  NOT a lever (a fused Add+RmsNorm measured nothing and was removed);
- device compute-read roofline: ~133 GB/s (spec 150);
- quantized GEMV achieved: ~90-105 GB/s (probe `tests/gemv_bw.rs`).

## Weight forms (quantized `Op::Linear`)

Chosen per dtype by `weight_qui`, cached per bound buffer for the backend's
single-generation lifetime:

- **Native GGUF blocks** — every quantization in `NATIVE_QUANT_KERNELS`
  (`exec/resident.rs`): the bound weight buffer is used AS-IS. No host repack,
  no extra residency; kernels decode raw block bytes in-place (`DEC16_*`, one
  16-element sub-block per call). Two hard-won details: the Q6_K sub-block
  selector must be branch-free (a 4-way `if` serializes the simdgroup — measured
  2.3× slower), and Q6_K blocks are 210 B (2-aligned) so only byte/ushort loads
  are legal, while Q4_K's 144 B blocks allow uint loads.
- **Factored form** — an affine quant whose native kernel is switched off
  (`kernels.metal.kquant_native`, for the K-quants it gates), through
  `infr_gguf::dequant::dequant_factored`: bit-packed 4/6/8-bit codes + one i16
  `(sc, m)` pair per 16 elements + one f16 `(d, dmin)` pair per quant block, so
  `weight = (d·sc)·code + (dmin·m)` reproduces the reference dequant bit-for-bit
  (same f32 products; the sign/power-of-two factors folded into `m` are exact
  scalings — Q6_K's `m = −32·sc` is why i16).
- Float weights (f16/bf16/f32) are read natively by default; one whose native
  read is switched off (`kernels.metal.{f16,bf16,f32}_native`) is dequantized to
  a cached f32 device buffer. The row-tiled float kernels take only a row width
  that is a multiple of 16 and the cooperative ones a multiple of 32; other
  widths go to a kernel that accepts them.

## Quantized Linear kernels: one decoder, multiple shapes

Per-format `DEC16_*` macros decode the 16-element block with global index `bi`
into `wk[16]`; the following kernel shapes instantiate each format:

| shape                             | route                                                                                   | precision                                |
| --------------------------------- | --------------------------------------------------------------------------------------- | ---------------------------------------- |
| `linear_*` GEMV                   | m == 1 (decode)                                                                         | exact f32 (bit-for-bit dequant, f32 dot) |
| `linear_*_ks` k-split GEMV        | m == 1, row groups ≤ 4096 AND k deep enough to feed 4 simdgroups twice                  | exact f32, reassociated                  |
| `linear_*_smm_rt1` / `_smm_rt2`   | 4 ≤ m ≤ 16 (rt1: 4–8, rt2: 9–16), in_f % 64 == 0, out_f ≤ 65535 (`kernels.metal.smm`)   | exact f32 (register-tiled 8x8 MMA)       |
| `linear_*_rt` row-tiled           | 1 < m < 16, or out_f % 16 ≠ 0 (when SMM is off or inapplicable, and 4-row exceptions)   | exact f32                                |
| `linear_*_cmm_ks` split-K GEMM    | 17 ≤ m ≤ 64 (or m ≥ 2 if SMM/`_mrv` skip it), out_f % 64 == 0, in_f ≥ 256, underfilled  | f16 operands, f32 accumulate, f32 reduce |
| `linear_*_cmm` cooperative GEMM   | m > 64 (or m ≥ 2 if SMM/`_mrv` skip it & `quant_cmm_ksplit` is `None`), out_f % 64 == 0 | f16 operands, f32 accumulate             |
| `linear_*_hmm` per-simdgroup GEMM | m > 16 (or m ≥ 16 when SMM is off/inapplicable) && out_f % 16 == 0 (fallback)           | f16 operands, f32 accumulate             |

The cooperative GEMM is the mul_mm shape (ported from llama.cpp and adapted to
the DEC16 decoders): a 64-output × 32-token tile per 128-thread threadgroup,
NK=32 (for `m <= 512`, `ntm <= 16`, token tiles vary fastest, measured faster;
above that, weight tiles vary fastest because token-first was slower at
`m = 1024`). The load-bearing piece is the **threadgroup-memory layout**: staged
operands are contiguous 8×8 half tiles (weights written pre-transposed), so
every `simdgroup_load` is stride-8 and conflict-free — tile size, barrier count,
and decode width were each probed separately and none of them was the gap. Two
more mul_mm details each measured real wins later: the device reads + dequant
issue BEFORE the barrier that drains the previous iteration's MMA (latency-hides
behind compute, +5% 4B pp2048), and the DEC16 decoders use the reference
dequantize shapes — in-place high nibble with the /16 folded into the scale
(Q4_K), uint32-lane ql/qh combines (Q6_K), and branch-free FMA decode for
Q5_0/Q5_1/Q4_0/Q4_1 (avoiding `bi & 1u` simdgroup divergence under
`il0 = tid & 1u` and fusing the `-16`/`-8` offset) — bit-identical to
`dequant_block` for all of them (for Q5_0/Q4_0, the previous `d * (q - offset)`
shader differed only in the sign of zero), ~+4% more on Q4_K/Q6_K. Each thread
dequantizes exactly one 16-block per K-step (128 threads = the whole weight
tile) and x is cast f32→f16 inline during staging. Each simdgroup owns a 32×16
quadrant as 8 f32 accumulators; partial token tiles stage through threadgroup
memory with a row-guarded copy-out so every tile takes the MMA path.

Precision policy: **decode is algebraically identical to `dequant_block`, FP
reassociation only** (the mul_mv-shape GEMV reconstructs the exact dequant
values but reorders the f32 dot's summation; parity holds at 1e-4). Prefill GEMM
rounds operands to f16 (~5e-4 relative, well under quantization error — the
llama.cpp trade); its parity tests compare against a reference that rounds
operands identically, keeping the tolerance at 1e-3 instead of testing nothing
with a loosened bound.

For half-cast quantized prefill GEMMs (`linear_*_cmm` / `linear_*_cmm_ks`),
`rmsnorm_srow_f32` and 256-lane `gatedactfused_srow_f32` (falling back to
`gatedactfused_f32` when the pipeline cap is below 256) emit tag-27 `srow`
directly outside tape recording when `next_linear_reads_srow` confirms the next
op is a `Linear` that consumes `dst` on the `cmm` route. `Resident::srow_cache`
reuses `(src, m, k)` across consecutive same-input projections until a write to
`src` or `srow` or `flush` clears it.

## Attention routing

All scalar variants share `AttnParams` and an online-softmax core; routing is by
launch shape because the scalar kernels are latency-bound on their serial
O(kv_len) chain:

- **`attnflash2_gqa_f16kv` (hd 64/128/256) + `attnflash2_gqa_reduce_f32`** —
  GQA-packed, split-KV, register-resident-`O` cooperative flash attention for
  small-batch causal `f16` launches (`window == 0`, `rows in 2..=16`,
  `pos + rows >= 4096`, or `>= 8192` for wide `9..=16`-row `hd <= 128` launches
  with `rows * n_head >= 128` and narrow `2..=3`-row `hd == 256` launches,
  `FlashKernel::Coop` read-fit gate). Packs all `gqa = n_head / n_kv` query
  heads sharing a KV head into an 8-row tile so each KV row is loaded once per
  tile, assigns each KV simdgroup every `KV_SG`-th 32-key block with `O` in
  registers (zero `threadgroup_barrier` inside the KV loop), and splits active
  KV blocks across `n_splits` threadgroups (up to `ATTN_GQA_MAX_SPLITS = 32`,
  targeting 144 threadgroups at `hd <= 128` and 72 at `hd == 256`, tuned on M3
  Pro; `CSPLIT = 1` for `hd 64`, `CSPLIT = 2` for `hd 128/256`). When
  `n_splits == 1`, writes `dst` directly without launching
  `attnflash2_gqa_reduce_f32`; without the reduce pipeline, runs unsplit. When
  the GQA pipeline does not fit, routing falls back to the standard cooperative
  / vector / split chain below. Sliding-window layers (`window > 0`) stay on the
  existing chain because the GQA kernel implements causal masking only (no
  window mask). For `rows == 4`, `nh >= 16`, `hd == 128`, and `kv_len >= 64`,
  `attnflash2_c128_f16kv_hd128` handles launches below 4,096 keys,
  sliding-window launches on a plain cache (a wrapped ring needs
  `rows * n_head >= 256`), or when the GQA pipeline is unavailable; other shapes
  fall through to the cooperative / vector / split chain below. On Apple M3 Pro
  (isolated warm archives, `A-B-B-A`, `r=3`), post-#235 small-batch prefill
  gains against `03b749d07` reach `2.042×` on `Qwen3.5-0.8B-Q4_K_M`
  (`pp8@d32768`: `286.61 -> 585.27 t/s`), `1.777×` on `Qwen3-1.7B-Q4_K_M`
  (`pp4@d32768`: `56.05 -> 99.62 t/s`; `pp4@d16384`: `98.34 -> 153.68 t/s`,
  `1.563×`), `1.598×` on `Llama-3.2-1B-Q8_0` (`pp4@d32768`:
  `134.37 -> 214.68 t/s`), and `1.389×` on `gemma-3-1b-it-Q4_K_M`
  (`pp16@d16384`: `842.44 -> 1169.99 t/s`). Against `90e833b5e`,
  `Qwen3-1.7B-Q4_K_M` gained `1.307×` (`pp8@d8192`: `307.19 -> 401.62 t/s`) and
  `1.211×` (`pp4@d4096`: `228.32 -> 276.57 t/s`), `Llama-3.2-1B-Q8_0` gained
  `1.082×` (`pp16@d8192`: `925.31 -> 1001.57 t/s`), and `gemma-3-1b-it-Q4_K_M`
  gained `1.043×` (`pp16@d4096`: `1242.13 -> 1295.20 t/s`).
  `pp512@d16384/d32768` does not reach these kernels at 512 rows and stayed flat
  (`0.997×–1.003×` before #235).
- **`attnflash2_f16kv` (hd 64/128/256)** — the llama.cpp `kernel_flash_attn_ext`
  structure for wide launches: NSG=4 simdgroups cooperate on ONE (8-query tile,
  head) threadgroup over C=64 KV positions per iteration, each phase split along
  a different axis (QK^T by KV columns with K^T direct from the f16 cache;
  softmax by query rows, all 32 lanes on float2 scores, M/S stats pinned in the
  owning simdgroup's registers; P·V by output columns with O fragments held in
  registers). Analytic causal/window masking, zero-padded partial query tiles.
  The V of a key dead for the whole tile is zeroed, in the KV blocks at the
  mask's edges only (`flash_pv`). A check per 8-key piece in every block took
  35% of `pp512@d16k` (449 -> 696 t/s), 38% of `pp512@d32k` (233 -> 374 t/s),
  49% of `pp4@d4k` (130 -> 256 t/s), and 59% of `pp4@d16k` (39 -> 96 t/s) on
  Qwen3-0.6B Q4_K_M (Apple M3 Pro, macOS 26.7.1, 2026-12-27). Against an earlier
  kernel with neither scratch nor mask that cost nothing measurable there:
  `pp512@d16k` 696.4 against 698.1 t/s, `pp4@d16k` 95.8 against 95.7. Templated
  over compile-time head_dim (hd 64/128/256 instantiations — the fully-unrolled
  loops were worth +38% alone; hd=256 is gemma, whose absence was a 3× prefill
  crater); NSG=8 benched slower. Both `attnflash2_body` and
  `attnflash2_body_rego` run softmax in base-2 log space (`exp2`, scaling
  `scale`, ALiBi slopes, and sinks by log2(e)), store `2^15`-scaled `half`
  probabilities (max `32768 < 65504`, full normal precision down to `2^-29`,
  cutoff `2^-40`; cancelled by `1 / S`) in a disjoint `sp` buffer for
  `half`×`half`->`f32` `simdgroup_matrix` P·V, pair QK^T score fragments so Q
  loads once per pair, and use two threadgroup barriers per KV step (with one
  post-loop barrier in `attnflash2_body` before the row-split O/S epilogue). At
  `hd=64`, `attnflash2_f16kv_hd64` runs `attnflash2_f16kv_rego_t`, keeping both
  its two O fragments and its `q_reg[hd/8]` half Q fragments resident in
  registers across the KV loop (4.1 KiB shared memory). Wider shapes (`hd=128`,
  `hd=256`, `C=128`, and `attnflash2_canvas_f16kv_hd256`) keep O staged in
  threadgroup `so` (9, 15, 12, and 15 KiB shared memory respectively) because
  holding 4–8 O fragments live across QK^T and softmax hits
  register-pressure/occupancy cliffs on M3 Pro. For deep wide-batch launches
  (`rows >= 256`, `launch_wide`, and effective span
  `min(pos + rows / 2, window)` of at least 4,096 at `hd=64` or 8,192 at
  `hd=128`), `attnflash2_c256_f16kv_hd64`
  (`attnflash2_f16kv_rego_t<64, 4, 256>`, 13.1 KiB shared) and
  `attnflash2_c256_f16kv_hd128` (`attnflash2_f16kv_t<128, 4, 256>`, 18 KiB
  shared) widen the KV block to `C=256` to cut barriers and `so`/rescale
  round-trips (`C=256` on `hd=64` stays register-resident; `hd=256` stays at
  `C=64`; requiring `rows >= 256` keeps shorter launches off the wider scalar
  diagonal pass on unaligned contexts). On wrapped sliding-window ring caches
  (wide launches with `rows * n_head >= 256`) whose row capacity is a multiple
  of the kernel's KV block (`C=64`, `C=128` for `attnflash2_c128_f16kv_hd128`,
  or `C=256` for `attnflash2_c256_f16kv_hd{64,128}`) and at least the call's
  live key span (`policy::flash_coop_ring_fits`), each block maps contiguously
  into the ring at `ic % cap_rows` with logical positions retained for bounds,
  masks, the interior check, and `nkeys`.
- **`attnflash_f16kv`** — the single-simdgroup flash kernel, kept for hd % 8 ==
  0 shapes outside the hd 64/128 instantiations: one simdgroup per (8-query
  tile, head), K^T/V 8×8 fragments direct from the f16 cache, scalar masked
  online softmax per 16-position KV block, diagonal-MMA row rescale. An earlier
  all-f32 flash kernel lost to the scalar split (it staged K/V through 8 KB
  threadgroup tiles); zero staging is what makes these win. Tail blocks read
  rows past the causal limit and mask them, so a flash kernel runs only when the
  bound buffers hold every row it reads (`policy::flash_kv_reads_fit`).
- **`attnvec_f16kv` (hd 64/128/256)** — the llama.cpp
  `kernel_flash_attn_ext_vec` structure for long-context decode (kv_len ≥ 128;
  hd 64/128 at NSG=32, hd=256 at NSG=16 — its per-simdgroup O partials are
  NSG·hd·4 B and 32 simdgroups would blow the threadgroup budget): NSG
  simdgroups per (query, head), each owning interleaved 32-position KV blocks
  with a private online softmax — 4 KV rows × 8-lane dots per pass, shuffle-tree
  reduce, ONE simd_max/simd_sum per block (`attnsplit32_*` / `attnsplit_*` run
  that chain once per position and are latency-bound on it) — merged once at the
  end by a log2 tree. Q stays f32 (parity 1e-4); tail rows clamp into the cache
  and mask in the softmax.
- **`attnvec_split_f16kv_hd256` / `attnvec_dyn_split_f16kv_hd256` +
  `attnvec_split_reduce_f32`** — multi-threadgroup split-KV decode for
  under-subscribed single-row `f16` `head_dim = 256` launches
  (`1 <= n_head <= 8`) with full causal context or a long sliding window
  (`window >= 2048`, `policy::decode_split_splits`). Splits the live 32-key KV
  blocks across `n_splits = (32 / n_head).clamp(2, 32)` threadgroups per head
  (`NSG = 8`, 256 threads/TG), keeps `O` in registers inside the KV loop, skips
  masked `pw == 0` V loads, and writes `(-inf, 0)` on empty splits so the
  one-simdgroup reduction kernel never reads uninitialized `partial_o`. Shorter
  sliding windows (`0 < window < 2048`) and wider head counts (`n_head >= 9`)
  stay on `attnvec_f16kv_*`.
- **`attnsplit32_*` / `attnsplit_*`** — narrow launches and long contexts on
  head sizes without a vec instantiation: NSG (32 or 8) simdgroups per (query,
  head), each owning a strided KV slice with a private online softmax, merged in
  threadgroup memory.
- **`attention_*`** — the lean one-simdgroup-per-(query, head) kernel for
  short-context leftovers.
- **`attention_canvas_*` / `attention_canvas32_*`** (Phase D, DiffusionGemma
  denoise, `AttnMask::Canvas` — see `docs/models/diffusion-gemma.md`) — every
  row attends the SAME fixed bidirectional `[lo, kv_len)` regardless of its own
  position, which none of the kernels above can express (they all derive their
  bound from `pos + row_index`). A dedicated `ATTNSPLIT_CANVAS_KERNEL` family
  (not a sentinel on the ordinary split kernels' otherwise-dead fields — that
  risked a real dispatch colliding with a canvas one on the same value) that
  never serves a non-canvas caller: `p.pos` carries the fixed `hi = kv_len - 1`
  and `p.kv_len` carries `lo` directly. `exec/attention.rs` forces every
  `Canvas` mask straight here, bypassing flash/split/vec routing. Its parity
  tests compare it with the CPU reference in CI and on a Mac
  ([Runs on Apple hardware](#runs-on-apple-hardware)).

**Per-pipeline thread-cap gating**: `maxTotalThreadsPerThreadgroup` is
per-PIPELINE (register pressure or a paravirtual device — GitHub's macOS CI —
can push it below a kernel's requirement) and `encode_tg` clamps silently, which
for these kernels means skipped KV slices and garbage merges. Every
wide-threadgroup route checks its own pipeline's cap and degrades to the
next-narrower kernel.

## Quantized KV caches (`INFR_KV_TYPE_K` / `INFR_KV_TYPE_V`)

Per-side selection like llama's `--cache-type-k/-v`. Three read classes on
Metal, in descending preference:

- **Native read — f16, Q8_0, and coupled Q4_0 / IQ4_NL**: the attention kernels
  decode the compact blocks in-kernel with f32 accumulation, and the decode
  replay tape records them (dyn kernel variants read the live position). Q8_0
  (34 B / 32 elems): prefill rides `attnflash2_q8kv` (dequant-staged 24 KB KV
  tiles, K pre-transposed [hd][64]), decode `attnvec_q8kv`; **beats f16 at
  depth** (0.6B tg128@d16384 +26% over the f16 cache) on half the bandwidth.
  Q4_0/IQ4_NL (18 B / 32 elems, quarter footprint): the same vector-flash body
  over a KV accessor struct — decode at d4096 runs in the q8 class (~3× the
  prepass path it replaced), and q4_0 beats f16 at depth. The native route
  requires K and V COUPLED (same dtype); a mixed pair has no native dyn kernel
  and the replay gate rejects it (a K-only check here once taped the f16 kernel
  over a quant V cache — corrupt decode; the gate now requires kdt == vdt).
- **Dequant→f16 prepass — Q4_1, Q5_0, Q5_1, bf16, turbo2/3/4, and any mixed
  pair**: WriteKv quantizes into the compact cache; Attention expands each
  quantized side into a transient f16 scratch and runs the f16 kernels over it
  (the Vulkan model). Correct everywhere, but decode re-expands the WHOLE prefix
  every token (O(n²) over a generation) and forces static per-token decode —
  measured ~3× slower than f16 at d4096. Fine for prefill; footprint-only
  formats.
- **f32**: its own native f32 attention (exact; the CPU oracle's math).

Quality guidance (measured, planted-secret recall probes): coupled ≤4-bit KV on
BOTH sides costs long-context recall that the f32-attending CPU keeps — keep K
at f16/q8 and quantize V (llama guidance) unless footprint forces both.
turbo2/3/4 destroy small models outright (garbage on a 0.6B on every backend —
they need a model with margin to spend). Write quantization is byte-identical
between the CPU reference and every `writekv_*` kernel.

**Metal's `q8_0` cache is no farther from the CPU reference than its own small
arithmetic differences can explain**, to about a factor of 2; a smaller error of
its own is not ruled out. Measured on one Apple M3 Pro (macOS 26.7.1) and not
gated: the tolerance table has no Metal rows
([metal-parity-through-ci](../plan/metal-parity-through-ci.md)). Mean KL in nats
from the reference with the same cache, prefill / 32 decode steps, without the
first two positions:

| Model (Q4_K_M) | Prompt tokens | Metal, f16 cache | Metal, `q8_0` cache | Reference, `q8_0`, nudged | What `q8_0` costs the reference |
| -------------- | ------------- | ---------------- | ------------------- | ------------------------- | ------------------------------- |
| Llama-3.2-1B   | 12            | 1.9e-6 / 1.9e-7  | 8.7e-5 / 6.3e-5     | 2.0e-4 / 1.1e-4           | 2.3e-4 / 2.1e-4                 |
| Llama-3.2-1B   | 34            | 2.5e-6 / 1.2e-6  | 1.8e-4 / 2.0e-4     | 3.0e-4 / 2.7e-4           | 9.2e-4 / 4.0e-4                 |
| Llama-3.2-1B   | 180           | 2.3e-6 / 1.2e-6  | 2.9e-4 / 4.8e-4     | 3.2e-4 / 4.2e-4           | 4.2e-4 / 7.3e-4                 |
| Llama-3.2-1B   | 2,065         | 2.8e-6 / 7.9e-7  | 6.9e-4 / 3.2e-4     | 8.0e-4 / 2.1e-4           | 6.5e-4 / 2.2e-4                 |
| Qwen3-0.6B     | 12            | 2.2e-6 / 6.0e-7  | 7.1e-4 / 4.4e-4     | 4.7e-4 / 4.0e-4           | 5.2e-3 / 4.5e-3                 |
| Qwen3-0.6B     | 34            | 1.8e-6 / 1.2e-6  | 3.2e-4 / 4.7e-4     | 3.1e-4 / 4.5e-4           | 1.0e-2 / 8.7e-3                 |
| Qwen3-0.6B     | 180           | 3.5e-6 / 2.3e-6  | 8.9e-4 / 8.8e-4     | 1.2e-3 / 8.1e-4           | 2.4e-2 / 5.6e-2                 |
| Qwen3-0.6B     | 2,065         | 3.4e-6 / 9.3e-6  | 1.4e-3 / 2.2e-3     | 1.4e-3 / 2.5e-3           | 1.6e-2 / 1.8e-2                 |

- **Nudged** is the reference against itself with every layer's cached K and V
  multiplied by 1 plus a pseudo-random factor in [-a, +a], the mean of runs with
  a and -a. Per mean, a (2.1e-4 to 8.5e-4) moves the f32-cache reference as far
  as Metal's f32 run is from it; a second f32 run landed at 0.54 to 2.15 times
  that, hence the factor of 2. a is only an estimate: Metal's f32 distance also
  holds arithmetic outside the cache, and lacks the half rounding of the `q8_0`
  prefill attention at longer prompts (`attnflash2_q8kv_*`). Too small an a only
  works against the conclusion.
- **What `q8_0` costs** is the `q8_0` reference against the f16 one.

The rule, set before the run, asked the nudged reference for at least half of
Metal's `q8_0` mean KL. All 16 means reach it, with 0.66 to 2.24 of it
(unrounded), so an error of this size is enough to within the factor of 2 (8 of
the 16 are below 1). All lines are inside the short `Float` and `KvQ8` rows but:

- Llama-3.2-1B at 2,065 tokens, the one place where Metal is farther than what
  `q8_0` costs: 1.07 times in prefill, 1.47 in decode; its decode share is 0.66,
  as is that of Qwen3-0.6B's 12-token prefill. Its prefill's lowest cosine is
  0.9901 against the short `KvQ8` row's 0.9915; it has no long one. The nudged
  reference is about that far too, so an error as large as what `q8_0` costs
  could hide there, but not on Qwen3-0.6B, where the distance is about a tenth
  of the cost.
- Qwen3-0.6B at 2,065 tokens, decode, exceeds the short `Float` row with an f16
  cache and is inside the deep rows, set at 16,384 tokens.

A near tie can go either way: on a chat dated 4 July 2026 (Llama-3.2-1B Q8_0)
infr's CPU reference and Metal prefer a word by 0.141 nats with an f16 cache
(llama.cpp's margin was 0.37); with `q8_0` it is 0.029 against Metal's -0.004.

Read off the code, not measured: a is about half precision's rounding (4.9e-4),
which a prompt's `half` matmuls (`moe.metal`) put into the cache; `q8_0`
amplifies it, as a value near a step's edge falls into the next step, 1/127 of
its block's largest value away.

Metal's columns are `measure_metal_tolerance`'s
(`crates/infr-llama/tests/support/metal.rs`, run with
`-E 'test(=metal::measure_metal_tolerance)'`) at `5ceabc13` (pull request 196 on
an older main), with `INFR_TOL_MODELS=qwen3-0.6b,llama32-1b`;
`INFR_TOL_DEPTH=2000` gives the longest prompt (last 128 rows scored), skipped
without about 8.5 GB free on an 18 GB Mac. The other columns, Metal's
longest-prompt figures and the near tie came from a throwaway probe at
`0416a161` on the contributor's fork, not in this repository
([pull request 198](https://github.com/kryptic-sh/infr/pull/198) names the fork,
branch and sha).

## Decode latency: wide small-op kernels + the replay tape

The GPU-counter profiler's first reading found gemma decode spending 20% of its
GPU time in RmsNorm: 105 launches/token, each a single 32-lane simdgroup
serializing dim/32 dependent loads (~20 µs) with nothing else resident at
rows==1. The same disease showed in three more places, each fixed the same way:

- `rmsnorm_wide_f32` / `qknormrope_wide_f32`: 8 simdgroups per row (per head for
  rope), partials folded through threadgroup memory; `rmsnorm_wide_f32` /
  `rmsnorm_vec4_f32` stay active up to 32 rows for `dim >= 1152`, while
  `qknormrope_wide_f32` stays at rows ≤ 4. Fleet decode +8-19%.
- `rope_f32` ran ONE THREAD per (row, head) — serial pairs, trig included, plus
  a whole-head copy (19% of TinyLlama decode). Now one thread per rotation pair.
- The k-split GEMVs above (4 simdgroups per row group) — small/mid GEMVs
  underfill the GPU and serialize the whole k-dim.

The decode replay tape (`Capabilities::decode_replay`) records one token's
dispatches and re-encodes them per token with **no graph walk** — and replays on
a CONCURRENT encoder: each recorded dispatch carries a write mask
(`TapeEntry.wmask`), and barriers are placed exactly at RAW/WAW/WAR hazards, so
independent runs (q/k/v GEMVs, the two KV writes) overlap. Un-annotated
dispatches record writes-everything and replay serialized — never under-fenced.
MoE decode tapes (the device expert path resolves all data dependence on-GPU),
and so does the llama arch (`Op::Rope` reads the bound positions buffer,
replay-safe by construction).

A live position, replayed or taken by the static walk, is a value in a buffer
that nothing on the GPU bounds, so the driver reads it before it submits
anything and refuses one that is negative or, with the steps of a chain after
it, past a KV cache or a score bias (`policy::check_decode_position`). A graph
whose rope ops name different positions tensors is not taped.

**The tape is a per-backend cache matched on a fingerprint of the op sequence
and the bound buffers' allocation uids, and it is invalidated on `compile()`.**
It was once matched on buffer addresses, which collide across independent
compile+execute calls once the allocator reuses a freed buffer's address: the
MTP head, which rebuilt a rows==1 rope+attention graph every draft step,
intermittently replayed a stale zeroed tape, dropping its draft acceptance from
0.82 to 0.26 with no error anywhere. When repeated-compile GPU output is
intermittently zero/garbage, suspect the tape fingerprint FIRST.

## Linear attention (DeltaNet / Qwen3-Next)

`deltanet_f32_k{1,2,4,8}` (plus `_gates_` and `_prepared_`): one SIMDGROUP owns
4 adjacent value columns (`float4`) across all `kd` keys — 32 lanes split the
k-dim with `KPL = kd/32` entries per lane held in REGISTERS across the whole
chunk, indexed `j*32 + lane` so `q`/`k` reads are 128-byte coalesced and shared
across the 4 columns (`deltanet_norm_k{1,2,4,8}` uses the same coalesced
indexing). Four simdgroups (16 columns) share a threadgroup
(`nv * vd.div_ceil(16)` threadgroups, with `if (d >= p.vd) return;` for
`vd % 16 != 0`). No threadgroup memory or barriers are needed. KPL is a
compile-time template parameter because MSL cannot register-promote
runtime-indexed arrays — the runtime-bound version silently spilled the
"register-resident" state to thread-private memory and ran 1.7× SLOWER than its
predecessor; on the earlier one-column shape, fixed-KPL unrolled was 1.6× faster
(qwen35 prefill 0.73× → 0.80×; the residual is the Linear band). State updates
the bound buffer in place; `conv1d_silu_f32` runs one thread per channel with
the ring state in registers.

## Speculative decoding (`--draft` / `--spec-ngram`)

Engine-level draft-verify on the seam runs through the backend-generic
`SpecChat` (`crates/infr-llama/src/chat/spec.rs`; `SpecMetalChat` is retained as
a thin macOS compatibility wrapper over `SpecChat`): standard draft models
(`--draft`, `--spec-k` default 6, adaptive EMA), specialized drafters (`eagle3`,
`dflash`, `gemma4-assistant` via `DrafterCore::open_metal`), and draft-free
prompt-lookup n-gram (`--spec-ngram`) all share one target-verify loop for both
greedy (`temp == 0`) and stochastic (`temp > 0`) decoding. ONE batched target
forward verifies all drafted tokens (`logits_rows` LM head over the candidate
rows; the m=2..8 rows ride the multi-row GEMV); rollback is the session
prefix-diff (plus recurrent `snapshot_delta` / `restore_delta` where needed).
Greedy output is pinned end-to-end by
`metal_spec_decode_matches_target_only_greedy`. Pays for ≥8B-class targets: 8B +
0.6B draft = +12-16% on code-shaped output, prose break-even. The verify-cost
residual (~5-7 ms/row) is NOT simdgroup drift — a lockstep variant
(barrier-pinned token simdgroups) measured a wash, and register-hoisted
(ALU-bound) and split-K cooperative (latency-bound) forms lost too; all three
classes are measured and parked.

Speculative serve is slotted: the target/draft session pair each pick their
best-prefix slot per request (`SlotPool`, below), so a conversation switch on a
multi-user spec serve costs a suffix prefill, not a full re-prefill of both
models — measured 4.2× on conversation return (2.0 s vs 8.4 s at ~1600-token
contexts).

## MTP (multi-token prediction, `INFR_MTP=1`)

MTP self-speculative decode is **enabled** (`mtp_enabled()` returns `true`; see
[`models/mtp.md`](../models/mtp.md)). Note that the July 2026 Metal measurement
below predates DeltaNet state checkpointing (`spec.mtp_ckpt`),
`spec.mtp_reprime`, `RequestCtx` propagation, and `MtpHeadCache`.

A qwen35 GGUF that ships a trained MTP head (`nextn.*` at `blk.{n_layer}`,
`Config::n_layer_nextn`) can draft with the head instead of a separate draft
model: `MtpHeadSession` runs the head's one-layer forward per draft step, the
target trunk verifies (the same `run_verify` all-rows-logits+hidden path spec
decode uses), catch-up re-syncs the head KV. The driver is backend-generic
(`generate_mtp_spec_core` over `&dyn Backend`) with `_vulkan`/`_metal`/`_cpu`
wrappers; the CPU one is the exact-f32 acceptance ORACLE (a backend whose head
numerics drift shows up as a lower alpha against it).

Correctness holds on Metal — MTP output is token-identical to target-only
greedy, and acceptance is 0.82 (the CPU/f32 oracle is 0.96; the residual is
ordinary f16). But MTP is **net-negative on Metal today**, and the profile says
why: it is NOT the head or the lm_head — it is the qwen35 no-rewind reprefill.
DeltaNet's recurrent state can't rewind, so every rejected draft re-prefills the
whole committed context (`start==0` verify, `m` = full length, ~100 ms+ at
depth), and at alpha 0.82 rejects are frequent enough that reprefills dominate
the 74% "verify" share. The fix is DeltaNet state checkpointing (save per
committed position, restore on reject) — a cross-backend engine feature, not a
Metal kernel lever; parked because at the Vulkan alpha (~0.95) reprefills are
~11% of verify, but Metal's lower f16 alpha amplifies them. See "Remaining
levers".

## Multi-turn serve: conversation slots

Both GPU sessions share the backend-agnostic `SlotPool` (`INFR_KV_SLOTS`,
default 4): best-prefix slot pick, fork off the Arc-shared weight upload,
cross-conversation prefix seeding via device-side KV copy (`copy_buffer`), LRU
recycling. Slot switches are replay-safe by construction — the tape fingerprint
covers the bound KV/IO buffers' uids, so a switch re-records (one graph-walk
token) instead of replaying into a stale slot's buffers.

## Shader compilation and the on-disk pipeline cache

Getting from MSL to something the GPU runs is two compilers, and only one of
them is cacheable:

- **front end**, MSL → AIR: `newLibraryWithSource:` over the ~340 KB
  `msl_source()` assembles (the `.metal` files plus the IQ2/IQ3 grids emitted
  from `infr_core::iquant_grids`), compiled with `infr_metal::compile_options()`
  (`setFastMathEnabled(false)` for CPU numeric parity and explicit
  `MTLLanguageVersion::Version3_1`). Runs on **every launch** and there is no
  way around it at runtime — `MTLLibrary` cannot serialize the AIR back out, and
  the only supported way to persist a `.metallib` is `xcrun metal` ahead of
  time, which would make Xcode CLT a runtime dependency. If this turns out to
  dominate startup, the fix is a build-time `.metallib` in the release artifact.
- **back end**, AIR → GPU ISA: one run per `MTLComputePipelineState`, created
  lazily by `Pipelines::get` on a kernel's first use. **This is cached**
  (`src/pcache.rs`): an `MTLBinaryArchive` is seeded at backend init from
  `~/.cache/infr/metal-pipelines-<device>.bin`, passed as
  `MTLComputePipelineDescriptor.binaryArchives` at every creation, extended as
  new kernels appear, and re-serialized (debounced, and on drop). One archive is
  serialized at a time in a process: when several are, `serializeToURL:` can
  fail with "cannot pack" or crash the process. Apple documents no threading
  rule for it
  ([known issue](../known-issues.md#metal-fails-or-crashes-when-two-archives-are-serialized-at-once)).

The archive grows lazily during a run, so the lifecycle is Vulkan's
(`infr-vulkan/src/pcache.rs`); the bytes go through the shared
`infr_core::kernel_cache` seam, which owns the envelope, the payload checksum,
the atomic+durable write and the poisoned-blob tripwire. The payload
additionally carries a manifest of the function names inside the archive —
without it every launch would re-`add` (and so re-compile) every kernel, and the
cache would cost exactly what it saves.

The key is
`FNV(msl_source()) ++ source length ++ device name ++ MTLDevice.architecture.name ++ NSProcessInfo.operatingSystemVersionString ++ fast-math`,
so a kernel edit, a GPU swap or an OS bump discards the blob wholesale.
`registryID` is deliberately NOT in it (not stable across boots — it would
invalidate every reboot).

Every failure degrades: no binary-archive support, a rejected archive, a failed
serialize, a bad blob — all fall back to plain
`newComputePipelineStateWithFunction:` at cold speed. `FailOnBinaryArchiveMiss`
is never used; a miss must recompile, not error.
`--set kernels.metal.pipeline_cache=false` turns it off.

`INFR_PROF_STAGES` prints the breakdown: library-compile ms, PSO count and ms,
archive hits vs misses, blob size. `MetalBackend::pipeline_cache_stats()`
returns the same numbers plus the per-kernel `served` map (name → came from the
archive). So that each completed run leaves a record, the macOS CI job runs
`infr-metal`'s tests (every target but the bandwidth probes) with
`--include-ignored --nocapture` so `tests/pcache.rs`'s cold-vs-warm table —
front end vs back end, side by side — lands in the log permanently. If the
(uncacheable) front end dominates a warm start, the table says so outright: the
next lever is a build-time `.metallib`, not this cache.

One table has been read: CI run 49049926541 (job `test-macos`, whose cargo build
was cold, on "Apple Paravirtual device", 3 kernels). The front end took 6.2 ms
cold and 5.2 ms warm; pipeline creation took 63 ms cold and 10 ms warm. "Cold"
and "warm" here are the pipeline archive's, not the cargo build's. A paravirtual
device and three kernels are not representative of a real launch, so this does
not settle whether the front end dominates a warm start; that needs a Mac
([metal-parity-through-ci](../plan/metal-parity-through-ci.md), "Blocked on a
Mac").

## Profiling

`INFR_PROF_OPS=1` — the same knob as every other backend — gives per-op
CPU-encode wall plus the GPU commit+wait total, printed on drop. Device time per
op is a separate axis, because on Metal it is never free:
`--set prof.metal_device_time=flush` flushes after each op to attribute GPU wall
per op — costs the batching AND, because the replay tape re-executes decode
tokens without walking ops, only ever attributes the RECORDED token (a replay
under `flush` logs a Metal-specific notice once, counts the replayed forwards in
the exit report, and is disabled by `INFR_SEAM_REPLAY=0`; the Metal GPU test is
written and awaits macOS CI). `--set prof.metal_device_time=counters` is the
honest mode: `MTLCounterSampleBuffer` stage-boundary timestamps, one sampled
encoder per DISPATCH inside ONE command buffer — true in-context per-kernel GPU
time, with the tape disabled so every token attributes. A row is named for the
kernel each dispatch ran (`row_scale_f16`, `linear_q4k_cmm`) and its count is
its dispatch count. (Apple silicon samples at stage boundaries only, not
dispatch boundaries; resolved via `objc2-metal`'s `resolveCounterRange`.)

## Tests

`tests/parity/` — the GPU parity tests vs the CPU reference: most ops (the ones
without a test are in
[`metal-new-model-parity`](../backlog/metal-new-model-parity.md) and in
[metal-parity-through-ci](../plan/metal-parity-through-ci.md)), and for
quantized Linear every (format × kernel shape) pair including partial tiles, the
small-m split-K regime at real verify shapes, and deep-coupled quant-KV
attention at kv_len=2048; attention covers
unsplit/split8/split32/flash/flash2/vec, sliding windows at both tile and block
granularity, partial query tiles, the retained hd=72/96 routes, and the hd=256
rows==1 short-kv `attnsplit` + hd=256 partial-rope (`freq_base` 1e7) cases the
MTP head decode exercises (which nothing taped ever reaches).
`tests/kernel_names.rs` — the missing-kernel tripwire: every kernel name across
every non-test source file under `src/` (`exec_source::all_src_files()` plus
`src/exec/exec_tests.rs`) must be a kernel of the MSL library, and every kernel
of the library must be named by the crate (the cap-check fallback otherwise
turns a vanished kernel into silent perf loss — it happened once, 3× decode loss
with zero errors). It reads the sources as text, so it runs on every OS; on
macOS it also compiles the library with `infr_metal::compile_options()`
(fast-math disabled, MSL 3.1) and checks that it holds the kernels read from the
text. `tests/msl_shader_lint.rs` — static Metal Shading Language (MSL) source
lints running on every OS (including Linux) over `shaders/*.metal`: bans
`fast::` math intrinsics (`no_shader_uses_fast_math_intrinsics`), raw `tanh(`
calls outside `safe_tanh` in `common.metal`
(`no_shader_calls_tanh_outside_safe_tanh`), and `#pragma clang fp` /
`_Pragma("clang fp ...")` fast-math overrides
(`no_shader_uses_pragma_clang_fp`), with scanner self-tests.
`tests/dispatch_overhead.rs`, `tests/gemv_bw.rs` (and `tests/deltanet_bw.rs`,
`tests/moe_bw.rs`) — evidence probes (ignored), kept so the floors above stay
reproducible; the default macOS CI job does not run them, and
`.github/workflows/metal.yml`'s `probes` input does. `tests/device_facts.rs`
prints the device's families, memory figures and every cap-checked pipeline's
`maxTotalThreadsPerThreadgroup` against what the executor needs (`kernel_cap:`
lines): the answer to which kernels the CI runner takes.

Route observation: `MetalBackend::observe_dispatches(true)` makes every dispatch
site in the executor record its kernel's name (`Pipelines::get` hands out a
`Pso`, a pipeline with its name, and the encode helpers take only that), and
`dispatched_kernel_names()` / `replayed_kernel_names()` (the second: only what
`encode_tape` re-encoded) read it back. It is off by default, so decode pays one
relaxed load per dispatch. A test asserts the kernel it names with
`assert_kernel_dispatched` / `assert_kernel_replayed`, and asks `kernel_fits`
first: a device whose pipeline cap is under the kernel's thread need gets an
`Err`, which the test reports through `infr_testkit::not_exercised`
(`not exercised on this device` on stderr) before it returns;
`.github/workflows/metal.yml` turns that red on a filtered run.
`tests/device_facts.rs` counts the pipeline-binding sites in the executor and
checks each records its name. `replay_gpu_decode_ops_observe_dynamic_inputs`
(`exec/exec_tests.rs`) asserts the graph is replay-capable, then that the second
`execute` re-encoded `attnvec_dyn_f16kv_hd256` from the tape; head width 256 is
the one the runner's caps admit.

`tests/pcache.rs` — the pipeline cache end to end, and a gate on it actually
being USED, not merely reloadable: cold is `hits == 0`/`misses > 0` + a
non-empty blob, warm is `misses == 0` (every pipeline out of the archive) over
the SAME set of kernel names, and an archive-backed pipeline's output must be
bitwise identical (`f32::to_bits`) to one compiled fresh with the cache off —
the poisoned-blob class no checksum can see. Without those, a cache that
silently missed every launch would still pass. Plus the damaged-blob,
rejected-archive, stale-key and cache-off degradation paths. Timings are
printed, not gated, except one catastrophic-shape bound (warm PSO wall ≤ 4×
cold, floor 25 ms) — a gate that fails on runner noise gets ignored, and the
structural assertions would go with it. It holds exactly ONE test because it
repoints `XDG_CACHE_HOME`; a second test in that binary would race it. The
device-free halves are unit tests: `src/pcache_blob.rs` (payload framing, key
composition, device token — run on any OS by `tests/pcache_blob.rs`, which
includes the module by path, as `tests/policy.rs` does for `src/policy.rs`,
`src/exec/float_shapes.rs` and `src/exec/moe_grouped.rs`) and `src/pcache.rs`
(save debounce, temp-path shapes). One more there needs a GPU: it serializes
archives from several threads at once.

### CI runner device facts

From `tests/device_facts.rs`, dispatch run 49101996049 of `metal.yml` at
`e7af6dd7`, 2026-12-13, on `macos-15`:

| Fact                                    | Value                    |
| --------------------------------------- | ------------------------ |
| device                                  | Apple Paravirtual device |
| `supportsFamily` Apple7, Apple8, Apple9 | false                    |
| `supportsFamily` Mac2                   | true                     |
| `supportsFamily` Metal3                 | false                    |
| `recommendedMaxWorkingSetSize`          | 5010800640 bytes         |
| maximum threadgroup memory length       | 32768 bytes              |
| counter sampling at stage boundary      | false                    |
| `currentAllocatedSize`                  | 0 bytes                  |
| cap-checked kernels                     | 134                      |
| kernels SHORT of their thread need      | 20                       |

SHORT means the kernel's `maxTotalThreadsPerThreadgroup` on this device is below
the threads the executor needs, so the executor takes the fallback and a CI
parity pass on those ops does not exercise that kernel. Every SHORT kernel needs
1024 threads. What runs instead, from the executor:

- the static f16 `attnvec_*`: the next split kernel `select_attention` allows:
  on this runner the 8-wide `attnsplit_*`, since `attnsplit32_*` is SHORT too
  (`attention_*` if neither fits);
- `attnvec_q8kv_*`: `attention_q8kv`;
- the other quantized-KV `attnvec_*`: the dequant scratch, then the f16 path;
- `attnsplit32_*`: the 8-wide `attnsplit_*`;
- `attention_canvas32_*`: `attention_canvas_*`;
- `attnvec_dyn_*`: no kernel fallback; `replay_blocker` refuses the tape and the
  static walk runs.

| Kernels                                              | Cap |
| ---------------------------------------------------- | --- |
| `attention_canvas32_f16kv`, `_f32`                   | 704 |
| `attnsplit32_f16kv`, `_f32`                          | 704 |
| `attnvec_f16kv_hd64`, `attnvec_dyn_f16kv_hd64`       | 832 |
| `attnvec_f16kv_hd128`, `attnvec_dyn_f16kv_hd128`     | 576 |
| `attnvec_q8kv_hd64`, `attnvec_dyn_q8kv_hd64`         | 896 |
| `attnvec_q8kv_hd128`, `attnvec_dyn_q8kv_hd128`       | 512 |
| `attnvec_q4_0kv_hd64`                                | 896 |
| `attnvec_dyn_q4_0kv_hd64`                            | 832 |
| `attnvec_q4_0kv_hd128`, `attnvec_dyn_q4_0kv_hd128`   | 512 |
| `attnvec_iq4nlkv_hd64`, `attnvec_dyn_iq4nlkv_hd64`   | 512 |
| `attnvec_iq4nlkv_hd128`, `attnvec_dyn_iq4nlkv_hd128` | 896 |

The `attnvec` and `attnvec_dyn` kernels at head width 256 are not SHORT (cap
576, need 512), nor are the flash2 kernels, `attnsplit_*` or
`attention_canvas_*`.

### Runs on Apple hardware

What a run on a real Mac adds to CI, whose runner has a paravirtual GPU and does
not give its Metal tests their model files (the Qwen3-0.6B it fetches is read
only by CPU steps):

- **SHORT kernels.** An Apple M3 Pro reports 137 cap-checked kernels, none
  SHORT, so the tests launch all 20 that are SHORT on the runner. The parity
  tests in `attention.rs`, `attention_kv.rs` and `decode_tape.rs` launch 19;
  `attnvec_q8kv_hd64` runs only in the real-model tests. `decode_tape.rs` and
  the two `attention_canvas_split32_*` tests assert that the kernel they name
  ran, and report `not exercised` where the device cannot take it. Two of the
  replay tests go past row 1,024, where a simdgroup takes its second block of
  rows.
- **Real models.** `crates/infr-llama/tests/cpu_backend/metal.rs` runs
  speculative decoding, chained decode, slot sharing, replay and the quantized
  KV caches. Without its two model files these tests return early and count as
  passed.

`infr pull unsloth/Qwen3-0.6B-GGUF` and
`infr pull unsloth/Llama-3.2-1B-Instruct-GGUF:Q8_0` fetch the files; compare the
`sha256` with the blob's name:

| File (`unsloth`)                                                | sha256                                                             |
| --------------------------------------------------------------- | ------------------------------------------------------------------ |
| `Qwen3-0.6B-GGUF`, `Qwen3-0.6B-Q4_K_M.gguf`                     | `ac2d97712095a558e31573f62f466a3f9d93990898b0ec79d7c974c1780d524a` |
| `Llama-3.2-1B-Instruct-GGUF`, `Llama-3.2-1B-Instruct-Q8_0.gguf` | `3f87a880027e7b9ea8e0da9e4009584336f352af444a0e6e5c20721ac4c7ffd1` |

```bash
cargo nextest run --workspace --locked --no-fail-fast
cargo clippy --workspace --all-targets --locked -- -D warnings
cargo test -p infr-metal --locked --lib --test parity \
  --test shared_decode_parity --test kernel_names --test backend \
  --test device_facts --test policy --test scratch_tags --test pcache \
  --test pcache_blob \
  -- --include-ignored --nocapture
INFR_TEST_REQUIRE_MODELS=1 cargo nextest run -p infr-llama --locked \
  --test cpu_backend -j 1 --no-fail-fast -E 'test(/^metal::/)'
```

The latest run (replace it, do not add rows):

| Fact                    | Value                                                 |
| ----------------------- | ----------------------------------------------------- |
| machine, system         | Apple M3 Pro, 18 GB; macOS 26.7.1; Rust 1.101.0       |
| commit, date            | `25e1b4a2`, 2026-12-26                                |
| workspace tests, clippy | 3,786 passed, 0 failed, 1,249 ignored (`-j 6`); clean |
| `infr-metal` suite      | 389 passed, 0 failed, no `not exercised` line         |
| real-model Metal tests  | 6 passed, 0 failed                                    |

Report a failure as an issue, with the command and its output.

## Negative results (measured — don't re-try without new evidence)

- Op fusion / dispatch-count reduction: per-kernel overhead is ~1.2 µs; a fused
  Add+RmsNorm measured nothing at prefill. (The decode Linear→Add residual
  peephole — mirroring the Vulkan adapter — is the exception: +2.5% on 4B
  decode, from removing a dependency stage per sublayer, not dispatch count.)
- Row-tiled GEMV for prefill weight reuse: zero change — the SLC already
  absorbed the re-reads; the scalar pipeline's ~1:1 load:FMA ratio was the limit
  (hence MMA).
- f32 flash attention (three tuning rounds) and a chunked-SIMD scoring variant:
  both lost to the scalar 32-way split.
- Same-shape half-fragment GEMM swap: zero — the f16 win only cashes as bigger
  tiles.
- 64-row private GEMM tiles: register pressure regression. BK=32 in both the
  private and the first cooperative tile: nothing / worse.
- Linear threadgroup-width sweep (32→1024), uint4-wide GEMV loads, select-based
  `get_scale_min_k4`: all flat.
- NSG=2 mid-k GEMV split: wash-to-negative (the reduce tax eats the halved chain
  at gemma's ne=1152 shapes).
- Vectorized DEC16 staging loads in the GEMM path: no change (staging is hidden
  behind the MMAs).
- B-direct cooperative GEMM (activation fragments straight from a pre-cast f16
  buffer, no B staging — the Vulkan A_GLOBAL idea): wash on M3; B staging was
  already free.
- Ungated k-split: −8% on 0.6B (in_f=1024 is four Q4_K superblocks; three of
  four simdgroups idle and the reduce is pure tax) — hence the per-format
  k-depth gates.
- Lockstep multi-row GEMV (threadgroup per row pair, m token simdgroups
  barrier-pinned per block): 80.1 vs mrv's 79.0 ms median on an 8B verify — the
  barrier costs nothing AND buys nothing, so the free-running simdgroups were
  already cache-coincident; the verify residual is not weight-stream drift.
- Runtime-bound local arrays in hot kernels: MSL cannot register-promote a
  runtime-indexed array — the first simdgroup-per-column DeltaNet spilled its
  "register" state to thread-private memory and ran 1.7× slower than the kernel
  it replaced. Compile-time template bounds + unrolled loops, always.

## Remaining levers

Decode is at parity; prefill sits at the measured tile floor. What's left needs
a new evidence class or new hardware:

- Prefill GEMM: ~53% of f16 simdgroup_matrix peak, same class as llama.cpp —
  Xcode's per-line shader profiler (not installed on the dev box) is the next
  instrument if the last ~10-15% ever matters.
- Metal-4 tensor ops: the hardware step change; `has tensor = false` on M3,
  likely M5-only.
- gemma decode at depth (0.92×): +0.58 ms/token of hd=256 vec attention on the
  global layers — 4% of one cell, measured and parked.
- The routing gates (k-split thresholds, `qknormrope` wide rows ≤ 4, `rmsnorm`
  wide rows ≤ 32 at `dim >= 1152`) were tuned on an M3 Pro; a boot-time
  micro-sweep would adapt them across M1-M4.
- Spec-verify flat cost (the ~2× acceptance ceiling): all three kernel classes
  measured and excluded (register-hoisted ALU-bound, split-K cooperative
  latency-bound, lockstep a wash) — needs a genuinely new shape.
- qwen35 prefill residual (0.80×): the Linear band at the GEMM floor — qwen35
  runs more projections per token than dense; same instrument gap as the prefill
  GEMM lever above.
- MTP profitability on Metal (net-negative today, see the MTP section): the
  ceiling is the qwen35 no-rewind reprefill on every rejected draft, NOT any
  Metal kernel — the fix is engine-level DeltaNet state checkpointing
  (cross-backend), amplified on Metal only because f16 alpha (0.82) is below the
  Vulkan reference (~0.95). No Metal-side lever; measured and handed back.
- DiffusionGemma batched MoE runs on the device since S4a: the grouped `cmm_id`
  kernels (`exec/moe_grouped.rs`) take DG's fused `ffn_gate_up_exps` +
  `ffn_down_exps.scale`, and the real 26B file ran them on an M3 Max (`#224`).
  Still unported there: the fused self-conditioning softmax
  (`Op::SoftmaxLinear`) and the LM-head softcap epilogue
  ([diffusion-gemma-beyond-vulkan](../plan/diffusion-gemma-beyond-vulkan.md)
  S4).
- DiffusionGemma's session start runs on the device: `embed_transpose.metal`
  builds `sc_embT` from the resident `token_embd` table, and the canvas rows are
  gathered in the denoise graph. On an M3 Max the weight takes 0.11 s instead of
  1.1 s with the real 26B
  ([`models/diffusion-gemma.md`](../models/diffusion-gemma.md#session-start-on-the-device)).

**Declined: multi-GPU on Metal** (tensor, expert or pipeline parallel; recorded
2026-12-12). Apple Silicon has one GPU per machine, so Vulkan's `tp*.rs`,
`ep.rs` and `p2p.rs` have nothing to serve there.
