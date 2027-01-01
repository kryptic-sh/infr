# MTP on a `qwen35moe` head is slower than plain decode on Metal

2027-01-01.

**Tag:** mtp · metal · performance

Reported by @roehnan on #230 with the real
`ornith-ai/Ornith-1.5-35B-A3B-GGUF:Q4_K_M` on an Apple GPU: `tg128` 63.4 t/s
plain, `--mtp` arm `mtp128` 25.1 t/s (0.39x, `alpha=0.15`, draft 17% / verify
52% / catchup 31%). The MoE MTP head runs and is numerically verified against
target-only greedy on CPU and Vulkan (synthetic fixture), so this is speed, not
correctness: acceptance is low and the verify step takes half the cycle.

Open:

- Is the low alpha the head itself (a MoE head's routing at one draft step), the
  prompt shape `infr bench` uses, or a mismatch with how the head is fed (e.g.
  the shared-expert sigmoid gate logit or router temp)?
- Whether `llama.cpp --spec-type draft-mtp` beats target-only on the same file
  on Metal — asked on #230.
- Verify and catchup cost of an MoE verify batch at `m <= 8` on Metal (the
  batched expert arm), and whether the qwen35 dense-head MTP numbers
  ([`backends/metal.md`](../backends/metal.md)) carry over.
