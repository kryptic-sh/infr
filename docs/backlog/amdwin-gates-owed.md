# AMD Windows gates: open reds on the Raphael

2026-12-26.

**Tag:** vulkan · accuracy · amd

AMD Windows driver 26.12.1. The builds, named by the commit each landed as (all
but the last were built before a rebase): `1713e80d6` for ERNIE Q4, LFM3 Q4 and
the Bonsai-2 `Q2_0` and `PQ2_0` gates, `11c083cd8` for the other seam gates and
the deep ones, and `b9a3bdf67` for the four Bonsai `PTQ1_0` and `Q1_0` runs,
which pass on both cards.

**The RX 9060 XT is done:** the deep gates of Qwen3.5, Qwen3 and Gemma-3 and the
seam gates of Qwen3-1.7B, LFM3 F16 and ERNIE F16 pass there on the `11c083cd8`
build (2026-12-28), and EXL3's was inside its rows, red only for a stale entry
that is now removed.

Every gate has run on the Raphael iGPU but
`gpu_seam_tolerance_precision_router_is_not_mixed`, which stops at once without
Qwen3-30B-A3B. Open:

- `a_context_short_of_the_deep_floor_keeps_its_prefill_tail_on_f32_attention`
  failed on both cards on the `1713e80d6` build: its completeness check refused
  a report whose Linears are all over F32-stored weights. `41fa5a099` fixed the
  check, which now counts those, and extended the test (with the f16 tile it
  also runs padded and must see that kernel); it has not been rerun on either
  card here.

Open on the Raphael:

- Gemma-3's seam gate is red on table rows of prompt 1 (`gpu` and `gpu-ub32`)
  and prompt 2 (`gpu`).
- Qwen3's deep gate is red on int8 decode
  ([`igpu-deep-int8-one-position`](igpu-deep-int8-one-position.md)).
- Bonsai-2 `Q2_0`'s seam gate is red on one cell
  ([`mx550-bonsai2-decode-bound`](mx550-bonsai2-decode-bound.md)).
- The Qwen3-1.7B and Qwen3.5 seam gates have not been rerun since their stale
  entries were removed.
- Gemma-3's gate logs `UNEXPECTED` on prompt 2's prefill of `gpu-float-ub32` and
  `gpu-float-nocoopmat-ub32`, `kl_max` `1.2064e-4` at pos 115 over its row limit
  `1.0666e-4` (shadow bound `6.3913e-5`); cause not looked for. The RX 9060 XT
  has an entry for the second cell,
  `gemma3-1b-gpu-float-nocoopmat-ub32-prefill-kl-max-rdna4-win`. RADV's miss
  there is in [`float-prefill-tile-formats`](float-prefill-tile-formats.md).
- Qwen3.5's gate logs `UNEXPECTED` on `gpu` prompt 1 decode, `kl_max`
  `1.0987e-2` at pos 49 over its row limit `1.0000e-2`; cause not looked for.
- **`mistral3` real-file Windows driver checks** (`93c5b8ad3` landed the
  architecture and synthetic GPU tests on `main`):
  `gpu_prefill_matches_llama_debug_dump` on Ministral 3 3B `Q4_K_M` at 6, 579,
  and 17,697 tokens, `infr serve` with tool calls on GPU, decode speed, and the
  tolerance gate under AMD's Windows driver (RADV checks live on
  `infr-linux-9060xt`).
- Six runner tests (`cpu_backend`: one each of `dense_stream`, `llama4` and
  `multi_gpu`, three of `qwen3moe`) and the router gate above are unchecked,
  failing only for models this PC lacks: Qwen3-14B `Q8_0`, Llama-4-Scout and
  Qwen3-30B-A3B.

The two big models have [an item of their own](amdwin-big-moe-gates.md).
