# Per-kernel elementwise cases left

2026-12-09.

The rows in `precision_table/table.rs` that name this item have no case, and the
cases have these gaps:

- The fused per-head norm and rope (`qk_norm_rope*`), the record-once and
  device-address f16 rope (`rope_f16_dyn*`, `rope_f16_bda`, `rope_f16_ff_bda`)
  and `head_gate` get their cases in
  [retire-exact-tests](../plan/retire-exact-tests.md) B6 and B2.
- No slice has the scaled adds (`add_scaled`, `add_scaled_id`), `argmax_prob`,
  the samplers and `topk_mask`, `dg_eb_sample`, the quantized `embed_gather_*`
  builds and the `embed_transpose_*` builds, `gather_i32`, `gather_rows`,
  `id_log`, `params_advance` and the `hyper_*` mixes.
- The MLA rope. `mla.comp` rotates `q_pe` with the same `rope_angle.glsl`
  arithmetic as `rope.comp` (`precise float ang`, `exact_div`, `rope_sincos`,
  then `a·c − b·s`). `mla_inputs`, `mla_reference` (at `ROPE_SINCOS_ABS`) and
  `mla_floor` now populate and model nonzero `q_pe` for `mla_sg_ff` and
  `mla_sg_ff_bias`, leaving non-`ff` and scalar MLA builds (which still zero
  `q_pe`) and positions past 131072 open. Reaching positions past 131072 needs
  the `Canvas` mask to keep the key range fixed while the rope reads `pos`, if
  the adapter accepts a canvas MLA op there (not checked). The rope verdict
  below ([`accuracy-workarounds`](accuracy-workarounds.md)) applies to
  `mla.comp`'s copy of the arithmetic for those unrun builds and high positions
  by reading, not by a run.
- Pure elementwise ops are held by the worst-case bound alone, at the spec's
  allowance per step, so a fault inside it passes: `exp` is allowed `3 + 2·|x|`
  ulp, so a SiLU off by a few ulp at a large gate is not seen.
- Follow-up for S5f: the softmax's row-sum check (`row_sum_score`, in
  `docs/testing/gpu-tolerance/findings.md`, "Elementwise per-kernel cases (plan
  23 S5g)") cancels the `exp`; the attention kernels normalise the same way (the
  output is `Σ P'·V / l'` with `l'` the GPU's own sum of its `P'`), so with a V
  column of ones that column's outputs are `Σ P' / l'` and the `exp` cancels
  there too. It cancels only where the kernel sums `l` from the same `P` it
  multiplies V by: where P is rounded to f16 for the PV product and `l` is
  summed from the f32 values (or the other way round), the rounding of P stays
  in the column, so the check would measure that rounding, not the reduction.
  Read each kernel's `l` before adding it.
- S5f's attention cases are exposed to the driver's `exp`: their floors are
  computed with the host's near-exact `exp`, and their outputs pass every score
  through the GPU's. Intel Xe1 (ANV) and NVIDIA MX550 have since passed all
  non-coopmat attention cases within 1.14x floor
  ([`per-kernel-attention-cases`](per-kernel-attention-cases.md)), though
  drivers closer to the spec limit remain worth checking with the same
  measurement (the floor with a spec-biased `exp` against `RMS_MULTIPLE` times
  the floor), making a case bound-only where it moves past it
  ([`per-kernel-attention-cases`](per-kernel-attention-cases.md) notes the
  floor's `exp`).
- The floors' reduction order: the `dot` chains started from `ss` are not
  exercised by the 4096-wide norm case, and a wider row would. The lane and
  subgroup order is not varied. The layernorm's two sums share `rmsnorm`'s shape
  and are not measured on their own.
- Measure the wide norm's `dot` order with the `precise` mean on the RX 9060 XT
  under RADV, and under AMD's Windows driver on the RX 9060 XT, the RX 7900 XTX
  and both machines' Raphael iGPUs (`measure_reduction_orders`,
  `rmsnorm_wide_order`). The floor adds in order (`WIDE_NORM_FORMS`).
- Inputs keep every result normal: a device that flushes subnormals (Vulkan
  allows it) is not exercised, and no ulp allowance covers a flush.
- `ops.rs`'s older host checks (`rmsnorm_matches_host`, `rope_matches_host`,
  `rope_wider_than_a_workgroup_matches_host`, `silu_mul_matches_host`,
  `add_matches_host`, each at a fixed `1e-4` or `1e-6`) and
  `adapter/adapter_tests/host_parity.rs`'s `softmax_graph_matches_host` and
  `softmax_dyn_graph_matches_host` were not replaced: the brief named
  `layernorm_ref`, `softmax_ref` and `logits_tail.rs` only, and some of them
  hold a ragged or wider-than-a-workgroup grid that the S5g cases do not.
  Replacing each means checking that a case covers its grid first.
- `exact_div.glsl` in the quantizers was not judged (S5e's cases feed the
  quantizer its own fixed points,
  [`per-kernel-int8-cases`](per-kernel-int8-cases.md)); `mla.comp`'s scalar tier
  and Metal's fast-math off were not looked at.
- Devices: verified on the RX 7900 XTX and the Raphael iGPU (RADV, Mesa 26.3.1),
  Intel Xe1 (`Vulkan0`, Mesa ANV) and NVIDIA MX550 (`Vulkan1`, proprietary
  620.85.02). Owed: RDNA4.
