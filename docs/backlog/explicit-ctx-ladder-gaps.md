# What the explicit `--ctx N` fit ladder still does not cover

2026-08-02.

**Tag:** raised 2026-08-02 · **Blocked on:** nothing; the refusal shipped
(2026-10-28), these are its gaps

**Shipped:** `SeamModel::refuse_explicit_ctx` refuses, before any weight loads,
when `seam::kv_floor_alloc_bytes` (each side at the cheapest of the requested
format, f16 and q8_0, the ring wherever possible, the shortest prefill chunk)
exceeds `alloc_room()`. The runner repeats the check with the exact buffers
against the measured room between the weight upload and the KV allocation. Both
count only buffers of at least `infr_vulkan::VRAM_GUARD_MIN_ALLOC`, and both
skip under `INFR_KV_OVERFLOW` and `INFR_VRAM_GUARD=0`. Observed on the iGPU:
Qwen3-0.6B at `INFR_CTX=1000000` is refused in under a second with the sizes.

**Gaps:**

- **The refusal ignores the weights**, so it covers only "the KV cache alone
  cannot fit". A window whose KV fits but KV + weights does not stops at dense
  placement's streaming-floor error, which now names the context and the KV size
  (observed on the iGPU: Qwen3-0.6B, f16 KV, `INFR_CTX=500000`). Folding the
  weights into the early refusal is provable only for a model that cannot stream
  them.
- **Observed now, on the integrated GPU only, under `INFR_MAX_VRAM`**
  (`seam::model::max_vram_tests`, Qwen3-0.6B with 1880 MiB of room above what is
  in use): `explicit_ctx_short_of_the_room_after_the_weights_is_refused`. Since
  the fit before the load prices the weights as the arena commits them, the
  upload staging and `POST_KV_DEVICE_RESERVE`
  ([`preload-fit-unpriced`](preload-fit-unpriced.md)), the largest f16 window it
  accepts (7 546) runs as asked. The post-load refusal is reached by a window
  the fit rejects and dense placement still takes resident, because
  `vulkan_moe_binder`'s residency prices the weights at their bare footprint and
  holds no reserve: asked 11 104 with `INFR_KV_TYPE_K/V=f16`, the largest window
  that footprint leaves, it is refused after the weights (1.19 GiB of KV against
  1.10 GiB left); a window whose f16 cache cannot sit beside the footprint stops
  at dense placement's streaming-floor error first (the gap above). Not run on
  the RX 7900 XTX.
- The DEFAULT-path refuse rung stays as narrow as it was: only "no usable
  context at all" may refuse, or every ordinary long-context model breaks on a
  24 GiB card.
