# No MoE model above 256 experts has ever been run

2026-09-03.

**Tag:** Vulkan MoE coverage · **Blocked on:** nothing; a gap, stated so the
`ssel_adj` fix is not mistaken for more than it is

The out-of-bounds `ssel_adj` write is fixed and the ceiling is now enforced
(`MOE_TOPK_MAX_EXPERTS` in `infr-vulkan/src/recorder.rs`, refused loudly; the
shader sizes the array from its own scan headroom, and
`moe_topk_shader_ceiling_matches_host` fails if the two ever drift). What that
does NOT establish is that a >256-expert model routes CORRECTLY: the OOB was
read off the code and never observed, and no such model has been run here or
anywhere in this tree. The two Qwen3.8 MoE models (512 experts — see
[`models/qwen35.md`](../models/qwen35.md) and
[`qwen38-flash-next-verification`](qwen38-flash-next-verification.md)) are the
first that would exercise it, and neither has been pulled.

So the guard is verified and the fix is not. The check to run when one of those
models is available is expert-routing parity against the CPU router, which is
`Vec`-based and was never affected.
