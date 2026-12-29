# Reproduce the GPU's reduction orders in the emulated reference

2026-12-12.

**Tag:** tolerance · accuracy ·
[tolerance-by-data-type](../plan/tolerance-by-data-type.md) · **Blocked on:**
nothing (a later fidelity slice; the S9 per-row floor it follows has landed;
owner, 2026-12-12)

Planned in `docs/plan/gpu-order-emulation.md`.

The emulated reference rounds what each kernel declares but sums in the CPU's
order (`attn_emu.rs`, "Not reproduced"), the int8 GEMVs' dense Linears on RADV
RDNA2, RDNA3 and RDNA4 excepted. Reproducing the GPU's orders would make the
emulation's f16 roundings land with the GPU's.

The evidence, the Xe1 float `ub32` prefill miss localised per op: recorded in
`docs/testing/gpu-tolerance/precision-and-op-tap.md`, "The Xe1 float `ub32`
miss, localised per op".

Not checked: native `inversesqrt` in `qk_norm_rope` on its own; the split `ub32`
attention path (`attn_kv_bda`, `attn_partial_bda`, `attn_combine`) with the f64
recompute; and the XTX with coopmat off.

**Declined (owner, 2026-12-12):** pinning the GPU's order to the CPU's would
mean serializing its reductions, so the GPU's own order stays; and the bound is
not widened or refit from this row (the floor, not a wider bound, is the
answer).

Start with the f32 float GEMV family (`native_gemv`: `native_q4k`, `native_q6k`,
`native_q5_0`, `native_q8_0`, declared `F32_LINEAR`), which gemma3-1b's float
prefill runs. Nothing models it today: it has no precision case and no `Order`
class (`precision_table/table.rs`, a row whose `reason` says so), and the
`Order` models that exist are private, test-only floor models in `infr-vulkan`'s
`kernel_precision`, which the CPU emulation (`infr-cpu`) cannot call. The work
is: model its order (64 lanes, each taking the 32-element sub-blocks strided by
64 into one accumulator, each sub-block's 32 terms summed in order before it is
added, then a fixed 64-lane shared-memory halving tree), measure it bit for bit
on each driver the way `measure_reduction_orders` does, and move the model where
the emulation can use it. The tree is fixed by the source; only the inner loop's
association and fma contraction are the compiler's, so a per-driver variant is
needed only for those.

What would still flip after that, so it cannot reach bit parity: the GPU's `exp`
and reciprocal (the emulation's are correctly rounded), a multiply and add the
driver contracts into an fma, the attention kernels' own orders (subgroup
reductions, split-K boundaries and the combine), the decode K-quant GEMV
`native_gemv_kq_warp_*` (a `subgroupAdd` whose order follows the subgroup size),
the norms' own row sums (`rmsnorm`, the norm inside `qk_norm_rope`), RoPE's sin
and cos, and the activations' transcendental functions. The S9 per-row floor
stays the gate's answer to those.
