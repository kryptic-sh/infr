# What grows with depth on the Vulkan prefill-at-depth path

2026-11-30.

**Kind:** findings from a read-only audit of the path a prefill chunk takes onto
a long KV cache (prompt continuation and `infr bench -d`), for
[`long-context-priority`](long-context-priority.md) items 2 and 3. The audit ran
nothing; items 1 and 3 were measured afterwards, and each item says how sure it
is. Ranked by likely effect on long-context wall time. The deep-context
tolerance check measures what this costs in accuracy:
[`deep-tolerance-gaps`](deep-tolerance-gaps.md) has the distances that grow with
depth (Qwen3 on the q8 cache above all),
[`deep-igpu-float-rerun`](deep-igpu-float-rerun.md) the iGPU's deep-prompt NaN
(the AMD Windows driver's `tanh`, not attention).

1. **A quantized KV cache is dequantized in full on every chunk, in every layer
   (read, certain).** In `adapter/lower/attention/route.rs`, a Q8_0 side takes
   the f16 prepass whenever `rows > 1` (`deq_k`/`deq_v`), and the scratch
   (`kvdeq_k`/`kvdeq_v`, `deq_rows` in `adapter/lower/attention/record.rs`)
   covers the whole cached prefix up to `kv_len`. Other quant formats do the
   same unless the coopmat-only `flash_dequant` path takes them; the non-coopmat
   `nc_fa` kernel reads f16 only, so it always pays. Appending N rows to a cache
   of depth D therefore costs work in D every chunk, so a long prompt's total
   grows as D²/ubatch: exactly the re-quantization of the cached prefix the
   owner ruled out for appends. A q8_0 KV cache, which a user sets to fit a long
   context, pays it. Fix direction: attention kernels that read the quant cache
   directly (as `flash_dequant` does for coopmat), or a persistent f16 shadow of
   the prefix updated only for new rows where memory allows; either is held to
   the tolerance gate at depth. **Measured 2026-11-30, smaller than this item's
   rank implied** (`docs/perf/vulkan-long-context.md`, "The Q8_0 KV dequant
   prepass at depth"). Coopmat in-flash prefill dequant (`attn_flash.dequant`,
   opt-in) now covers planar `Q8_0` and `IQ4_NL` alongside
   `Q4_0`/`Q4_1`/`Q5_0`/`Q5_1` at both `hd=128` and `hd=256`, skipping the f16
   prepass and scratch when enabled; non-coopmat `nc_fa` and default
   (`attn_flash.dequant=false`) still take the prepass. It grows with depth and
   with the number of chunks, so it matters more for long prompts cut into small
   chunks (an iGPU's 128-row ubatch, serve's parallel cap) than here; attention
   (item 3) dominates first.
2. **`attn_nc_fa` has no split over the KV length:** recorded in
   `docs/perf/vulkan-long-context.md`, "The non-coopmat flash prefill has no KV
   split".
3. **The coopmat flash prefill on the RX 9060 XT under the AMD Windows driver is
   held to its 32-row tile (read, certain).** The audit and the RADV decline of
   a 64-row tile are in `docs/perf/vulkan-long-context.md`, "The 64-row coopmat
   flash tile under the AMD Windows driver". The RX 7900 XTX's fix
   (`attn_flash_own_bm32`, `attn_flash_sg`, `attn_flash.gqa_fold`, the
   `amd-proprietary-rdna3-flash-*` rows) is in the same doc, "The flash tier at
   depth (2026-12-03): what pp8/pp16 were missing", and in
   `docs/perf/vulkan-long-context.md`. Open: RDNA4 under the AMD Windows driver
   is unmeasured for the accumulator-O build (`attn_flash.row_own`),
   `attn_flash.sg_rows` and `attn_flash.gqa_fold` (`table.toml` has no
   `amd-proprietary-rdna4-flash-*` row), and the test-only `attn_flash_reg` BR64
   build against bm32 is not measured.
4. **The coopmat `nonfa` tier materializes the whole score matrix per chunk
   (read, certain; cost likely).** For head dims the flash builds do not serve
   (other than 128 and 256) and for windowed layers (gemma),
   `attention_prefill_nonfa` computes `[mpad × kv_pad]` scores including keys
   outside the causal or window range (masked only in softmax), writes and
   rereads them in f32 (the softmax overwrites them with f16 P), and allocates a
   larger tile (`nonfa_s`) each chunk. A window layer on a full-context cache
   therefore pays for the whole depth. Limiting the QK pass to the window is the
   candidate.
5. **The submit splitter caps a reset-prone device's learned rate (read, likely;
   modest).** In `work.rs`, `max_prior_gain` bounds a learned rate to a multiple
   of the prior, so Raphael's `nc_fa` estimate stays far above its measured cost
   and a d32K chunk is cut into more submits than its budget needs; the
   attention FLOP tag also ignores the sliding window, so window layers' piece
   counts grow with depth while their work does not. Inside the timed figures
   already, and not part of any extra depth-fill wall time.
6. **Fixed host work per chunk (read, certain; small).** The runner rebuilds and
   compiles the graph and re-records the forward per chunk, allocates its
   internal buffers fresh with a zero-fill submit and wait, and blocks at the
   end; milliseconds per chunk, visible on a discrete GPU at small ubatch
   (serve's parallel cap) more than on an iGPU. At `max_new == 0` the decode
   replay plan is still built after prefill.

No correctness defect was found on this path: chunk positions, RoPE offsets, the
causal end and window masks at chunk boundaries, and ring-cache clamping were
read and agree. Not read: the `attn_flash_warp*`, `attn_partial*` and combine
kernel internals, the KV store kernels, serve's prefix reuse, the pager paths,
and Metal and CPU.

Item 2 is planned in
[scalar-flash-attention](../plan/scalar-flash-attention.md).
