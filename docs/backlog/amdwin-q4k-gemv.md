# The float Q4_K decode GEMV is far below bandwidth under the AMD Windows driver

2026-11-29.

Under that driver the float Q4_K kernels reach 31 to 64% of the card's
bandwidth, on RDNA3 and RDNA4; under RADV they come near it. The figures are in
`docs/perf/vulkan-decode.md`, "The float Q4_K GEMV under the AMD Windows
driver". Model decode there takes the int8 kernels, so this costs speed only
where decode has no int8 path: `device.i8_dot` off, and
[reference-kernels](../plan/reference-kernels.md)'s reference tier. Choosing the
float default per device is [reference-kernels](../plan/reference-kernels.md)'s
S2 and S8.

To try, in order, each measured with `decode_gemv_bw`:

1. **Pin the subgroup width** of these GEMVs on `AMD_PROPRIETARY`, as llama.cpp
   does. `gemv_sg.width` does it for the subgroup GEMV only.
2. **Fewer rows per workgroup** (`gemv.variant` none, one row), as a tuning row.
   llama.cpp's discussion #21043 reports +12.9% for that on AMDVLK.
3. **Cleaner loops** in `dqblk` and `dqsub` (`native_gemv.comp`): unroll, load
   activations as vec4, take both nibbles of a word in one lane. Compare
   compiler statistics first. Bit-identical only if the summation order stays.
4. **llama.cpp's lane mapping** (16 lanes a super-block, subgroup reduce). It
   changes the summation order, so it needs the tolerance gate.

**The bench:** its int8 column accepts any kernel whose name starts with
`native_mmv_mrow_q4k` (`Col::runs`), so it does not show that it ran the `_m4`
build a model runs.
