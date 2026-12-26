# A prefill with latent attention outruns the GPU's time limit

2026-12-27.

**Tag:** vulkan · submit · watchdog · MLA

On an RX 9060 XT (RADV, Mesa 26.3.1, Linux 7.3.7) a GLM-4.7-Flash `Q2_K`
(`unsloth/GLM-4.7-Flash-GGUF`) prefill is reset at the default settings:
`infr bench <gguf> --dev Vulkan0 -p 512 -n 0` fails, as does every depth fill
from 4096 tokens. The kernel log says
`ring comp_1.0.1 timeout, signaled seq=…, emitted seq=…`, then a ring reset,
about 2 s after the submit, with no page fault. infr reports the lost forward
and stops. v0.10.0 does the same, so it is no regression.

It is the time limit alone. With `INFR_SUBMIT_DISPATCHES=16` or `64` the default
ubatch runs (64 t/s). `--ubatch 16` and `32` run too; `128` is reset.

The cause: `mla_sg` is 94% of that forward, 157 ms for each of 47 layers at 512
rows, and says nothing about its cost, so the work bound
([`internals/dispatch.md`](../internals/dispatch.md)) counts it as free. The
dispatch cap does not help either: a discrete card starts without one.

`deepseek2`, `deepseek32` and `mistral4` models run the same shader (`mla.comp`)
and are open to the same reset; none was run. The other kernels without an
estimate are in [`work-bound-gaps`](work-bound-gaps.md).

What it would take: give the kernel an estimate and let the bound cut both the
submit and a single heavy dispatch, whose cost grows with rows times keys; then
the other attention kernels and the batched expert GEMMs. A test that needs no
big model: a synthetic slow forward is cut, with the same output.
