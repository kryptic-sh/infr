# Audit existing capability usage and add next-gen NVIDIA/AMD probes & opt-in kernels

2026-12-05.

**Kind:** Vulkan capability detection + opt-in next-gen math kernels (off by
default behind tuning parameters where unmeasured, per `AGENTS.md`).

From the 2026-12-05 `infr-vulkan` capability audit:

The capability probes and the opt-in kernels `gemv.bf16_dot`,
`gemv.subgroup_rotate`, `gemm_f8cm.coopmat2`, `attn_flash.coopmat2`,
`gemv.coopvec` and `moe.coopvec` are on `main`, default off
(`docs/kernel-tuning.md`); what is owed is hardware validation.

**Working rule (owner, 2026-12-06):** one writer at a time on these opt-in
kernels. Build them all here, compile-checked and `spirv-val`-validated with
gating and parity tests, off by default, and test and tune them on the real
hardware later. Also owed: a measurement of `gemv.bf16_dot` and
`gemv.subgroup_rotate` on the RX 7900 XTX, which reports both.

**Next-gen NVIDIA (Ada/Hopper/Blackwell) & AMD (RDNA4+) opt-in kernels, still
owed:**

- **Remaining opt-in kernel ports**:
  - **P1 `VK_NV_cooperative_matrix2` follow-ons**: hardware validation of
    `gemm_f8cm.coopmat2` and of `attn_flash.coopmat2` on NVIDIA Ada/Blackwell.
    `attn_flash.coopmat2` (2026-12-06, `attn_flash_cm2.comp`: workgroup-scope
    S/P/O, in-fragment softmax, clamped tensor-layout Q/K/V loads, the usual
    split partials) is compile-checked and `spirv-val`'d only; run the ignored
    `attention_prefill_flash_coopmat2_matches_cpu` on a `cm2:y` device, then
    measure it against `attn_flash_warp` / `attn_flash_sg` at pp512 and at depth
    16k/32k. Not covered by the build: other head dims, the BDA / staged /
    dequant-in-flash paths, and the GQA fold (which it overrides). Coverage gap:
    the `cm2` routing in `Recorder::attention_prefill_flash` (its precedence
    over the fold, `sg_rows` and `row_own`, and the 64-row tile pick) is
    exercised only by that ignored GPU test, which skips on every device here;
    the unit test covers the gate function `flash_coopmat2_ok`, not the routing.
  - **Naming nit, not fixed:** `native_gemm_f8cm_q8_0.comp`'s `-DUSE_CM2`
    per-element callback `descaleElem` lacks the domain prefix `AGENTS.md` asks
    of GLSL helpers (it would be `gemm_f8cm_descale`); left for a change that
    touches that shader anyway.
  - **P3 `VK_NV_cooperative_vector` follow-ons**: RADV does not expose the
    extension (checked on Mesa 26.1.4 in default and driconf modes, per the
    former whole-system plan doc's "GPU / driver leads"; re-check with
    `vulkaninfo` when Mesa moves, not measured since), so AMD cannot run these
    kernels; hardware validation of `gemv.coopvec` and `moe.coopvec` on NVIDIA
    Ada/Blackwell. `moe.coopvec` (2026-12-06, `native_gemv_id_f16_coopvec.comp`:
    the F16 expert-bank id GEMV for decode and small-batch MoE, swapped in by
    `Recorder::linear_native_id_multi_at`) is compile-checked and `spirv-val`'d
    only; run the ignored `moe_f16_coopvec_gemv_matches_host` on a device with
    the extension, then measure against `native_idm_f16`. Not covered: quantized
    expert banks (coopvec takes f16 / fp8 / int8 matrices, so a Q8_0 or K-quant
    bank would need a repack or an int8 coopvec path), the paged pager arena,
    and the single-slot `linear_native_id`. Known gaps in both coopvec kernels
    (`gemv.coopvec`, `moe.coopvec`), to settle on hardware:
    - **The mapping, not the primitive, is the likely cost.** Each invocation
      points `coopVecMatMulNV` at its own 16-row matrix tile with `RowMajor`
      layout, not one shared matrix in `InferencingOptimal` layout (which needs
      a `vkConvertCooperativeVectorMatrixNV` repack at load). A slow result
      should be read as "this mapping is slow" and measured against a
      shared-matrix, `InferencingOptimal` layout before concluding coopvec does
      not pay.
    - **f16 activation range.** `x` is rounded to f16 on the way in, so an
      activation past 65504 becomes inf; the down projection's input is not
      normalised, so a large-activation model can hit it where the float path
      does not. A scaled input (or an F32-input entry, where a device lists one)
      would close it.
    - **Unprobed on hardware:** `probe_coopvec_combos`
      (`vkGetPhysicalDeviceCooperativeVectorPropertiesNV`) and the
      `caps.coopvec_f16_f32` gate (the F16-input / F32-result entry and
      `vulkanMemoryModel`) have only run their extension-absent path here.
  - **P5 Native FP4 (`E2M1`) coopmat kernels — blocked on the shader toolchain
    (checked 2026-12-06):** an opt-in FP4 coopmat GEMM for MXFP4 / NVFP4 weights
    (whose nibbles are already E2M1 codes) cannot be written in GLSL yet.
    `GL_EXT_float_e2m1` (`GL_EXT_ocp_microscaling_types`) adds `floate2m1_t`,
    but forbids it in buffer and shared memory, has no conversion from wider
    floats (only constants and the `unpackFloat*xfe2m1` intrinsics), and says
    nothing about cooperative matrices; glslang (shaderc v2026.3 in Vulkan SDK
    1.4.357.0, and upstream `ParseHelper.cpp` on 2026-12-06) rejects
    `coopmat<floate2m1_t, ...>` with "coopmat invalid basic type" (the coopmat
    component whitelist stops at `floate4m3_t` / `floate5m2_t`). Only a
    hand-built SPIR-V type through `GL_EXT_spirv_intrinsics` would get past it,
    which was declined as unverifiable without hardware. Resume when glslang
    accepts E2M1 coopmat components. **Re-checked 2026-12-15: still blocked.**
    glslang `main` at `235879694a` (2026-12-12) has the same coopmat whitelist
    in `ParseHelper.cpp`. Its PR #4570 (merged 2026-12-11, "various fixes for
    `GL_EXT_ocp_microscaling_types`") adds error checks for `floate2m1_t`,
    `coopvecNV<floate2m1_t, N>` included, not coopmat support. No open or merged
    pull request or issue in KhronosGroup/glslang or KhronosGroup/GLSL mentions
    E2M1 or FP4 cooperative matrices. The one FP4 matrix change found upstream
    is SPIRV-Headers #648 (merged 2026-11-25), FP4 and FP8 for
    `SPV_INTEL_subgroup_matrix_multiply_accumulate`, an Intel extension that no
    Vulkan GLSL path here uses. Searched with `gh search prs` and
    `gh search issues` for `e2m1`, `floate2m1`, `fp4` and `microscaling`. Design
    notes for then: both operands must be E2M1 (the probe requires it), so
    activations need per-block (block = 32 for MXFP4, 16 for NVFP4) scales and
    every K-block's sub-product needs the outer-product rescale
    `s_act[row] * s_w[col]`, which a plain coopmat cannot apply in-fragment
    without a known accumulator layout (store to shared and read back per block,
    or use `coopMatPerElementNV` where coopmat2 exists). The probe also only
    records `f4_coopmat: bool`, not the tile shape, and FP4 hardware tiles
    likely have K = 32 or 64 (wider than one NVFP4 scale block), so the
    capability needs to carry the shape before a kernel can be gated on it.
