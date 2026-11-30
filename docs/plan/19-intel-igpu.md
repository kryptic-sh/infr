# Intel integrated GPUs: correct first, then tuned

The first Intel device infr has run on is a laptop's Raptor Lake-P UHD Graphics
(i7-1355U, PCI id `0xa721`, Xe-LP, Mesa ANV). Its first gate run is
`docs/backlog.md` B-INTEL-IGPU. This plan makes that device pass the GPU gate
and then gives it tuning rows in the built-in table
(`crates/infr-vulkan/src/tuning/table.toml`), so an Intel iGPU runs measured
values instead of the generic defaults tuned on AMD.

Accuracy comes first: no row lands for a device that still fails the gate, and
no row lands without `infr tune check` showing the device still within its
tolerance rows with the row's values.

## S1. The model gates run on a small host — done (`a9752d37`)

The unified-memory margin scales with total host memory (`unified_host_margin`),
so the tolerance gate runs small models on a 16 GB laptop instead of skipping
all of them.

## S2. RoPE within tolerance on Intel — done (`8e0a650a`, `3def4aec`)

Every RoPE shader (`rope.comp`, `qk_norm_rope.comp`,
`qk_norm_rope_interleaved.comp`, `mla.comp`) takes the GLSL built-in `sin`,
`cos` and `pow`. The CPU reference rounds `sin_cos` and `powf` correctly
(`infr_core::math`). First measure which built-in carries the error on ANV. Then
replace it in every RoPE shader, from one shared include, with an f32 evaluation
whose error bound is stated and tested:

- range reduction by a split `pi/2` (Cody-Waite), then minimax polynomials;
- or the frequencies computed on the host with `rope_freqs` and uploaded, if
  `pow` is the culprit.

Checks: `rope_matches_host` and `rope_freq_factors_match_ggml_at_long_positions`
pass on the iGPU, and a bit-identity or tolerance comparison against the
previous build on another device shows nothing moved away from the reference. No
other device is available here, so an AMD run is owed and recorded as such.

## S2b. The int8 path on gemma3

On the iGPU, `gpu_seam_tolerance_gemma3` fails its two int8 runs (`gpu`,
`gpu-ub32`): mean KL 0.062 over a 0.027 bound, and top-k cosine 0.60 at position
114 of the 180-token prompt. Every float run passes, and so does the greedy
check. The device reports DP4A as accelerated, so it takes the dp4a kernels. The
same symptom on the AMD iGPU is B207, owned by the Windows session. The split
agreed between the two sessions:

- **The Windows session owns** any change to the dp4a K-quant kernels
  (`native_gemm_dp4a_q4k` / `_q6k` and the rest of that family).
- **This plan narrows the cause down on Intel** without editing those kernels.
  It uses tuning switches and the gate to find which kernel and which stage
  carries the error (GEMM or GEMV, the activation quantizer), and hands over the
  numbers.
- **An Intel-only cause stays here**, for example a 16-wide subgroup in the
  quantizer.

The Windows session's fix: the cause is the int8 rounding of the activations
itself, which gemma-3 amplifies, not one kernel (`docs/gpu-tolerance.md`,
"gemma-3 on the non-coopmat dp4a tier"). The non-coopmat tier's prefill GEMMs
can now run on two int8 codes per activation, the tuning parameter
`gemm.mmq_lo`, off by default on every device. On this class the row sets
`gemm.mmq_lo = true` in place of `device.i8_dot = false`
(`intel-xe-lp-anv-integrated-mmq-lo`). Its gate passed here: `infr tune check`
on gemma-3-1b prefill and decode, Qwen3-0.6B and LFM3-1.7B, and the int8 op
tests, after one fix the gate found (`edd85852`: ANV folded the quantizer's f16
round trip, B-ANV-F16-ROUNDTRIP-FOLD). No MoE model was checked, since none the
engine supports fits this laptop's memory (B-DP4A-GEMMA3-INT8).

## S2c. Win RoPE's speed back — done (`100302da`)

The rotary shaders read the CPU's own `rope_freqs` table from a buffer
(`VulkanBackend::rope_freq_table`), and their output is bit-identical to the
build before. It wins back what S2 cost on every device measured. The gemma-3
decode gain on Intel has no known cause (B-GEMMA-DECODE-ROPE-GAIN).

## S3. The harness failures — the first two done; the pool guard is B-ANV-UMA-BUDGET-GUARD

- The multi-device tests open every enumerated device. They must skip a device
  the backend refuses (llvmpipe here), not panic. Done: CPU devices are no
  longer listed at all (`listed_devices`), which replaced the test-kit filter
  that first left them out of these tests.
- The slow-device tests force wave64 to make a device slow. Where 64 cannot be
  pinned they need another way to slow the device, or a skip that says why.
- The two pool-guard tests see room the filler should have taken under ANV's
  memory budget. Find out what `VK_EXT_memory_budget` reports before and after
  the filler, then fix the guard or the test, whichever is wrong.

## S4. Core count — answered: it stays unknown

Neither the driver nor llama.cpp reports one. ANV on `0xa721` advertises no
core-count property (`VK_INTEL_device_info` carries only an IP version), and
llama.cpp's `ggml_vk_intel_shader_core_count` has no entry for it either. It
uses placeholders instead. A device id does not fix the EU count (the same id
ships in 80 and 96 EU parts), so none is hardcoded. On this device only two
rules run on the fallback: the integrated prefill chunk
(`integrated_ubatch_rows`, 128 rows) and the submit prior
(`submit.prior_gflops`, 16). S5 tunes both directly. The rest are off here by
their own switches. A Linux-only i915/xe topology query is the one way left to
read the count; it is in B-INTEL-IGPU-PERF.

## S5. Tuning rows for the Intel iGPU — done

With the int8 dot off, one value beat the defaults: `gemv_rm.rows = 4` (tg128 up
to 2.2%). With the dot back on (S2b) it no longer did (tg128 within 0.6% of 2
rows on all three models), so that row was dropped again. The prefill chunk is
`integrated_ubatch_rows`, not a table parameter, and 256 or 512 rows did not
speed prefill up while the int8 dot was off. With prefill on the int8 kernels
the chunk height was swept again, flat, and split-K does not reach this class
(below; the `mmv_mw.warps` once named here reached no dispatch and is deleted).
One row is in since, from a per-op profile: `gemm.dp4a_kq = false`
(`intel-xe-lp-anv-integrated-no-dp4a-kq`), which sends the K-quant prefill GEMMs
to the per-dtype `mmq` tiles and raised pp512 3.8x on Qwen3-1.7B and
Llama-3.2-1B and 1.5x on gemma-3-1b. The llama.cpp baseline is in
B-INTEL-IGPU-PERF.

The chunk height, swept again with prefill on the int8 kernels (2026-12-01).
Qwen3-1.7B Q4_K_M, `infr bench --dev Vulkan0 -u U`, U = 128, 256 and 512. Two
rounds were run, in the orders 128 256 512 and 512 256 128, under
`agent-lock perf` on a release build of `f30c3229`, in t/s:

| Test  | Depth | Reps | 128 rows      | 256 rows      | 512 rows      |
| ----- | ----- | ---- | ------------- | ------------- | ------------- |
| pp512 | 0     | 3    | 312.1 / 312.7 | 314.8 / 314.8 | 313.6 / 313.2 |
| tg64  | 0     | 3    | 17.5 / 17.5   | 17.5 / 17.5   | 17.5 / 17.5   |
| pp512 | 8192  | 2    | 114.6 / 114.2 | 113.7 / 114.0 | 114.2 / 113.9 |
| pp512 | 32768 | 1    | 34.2 / 34.3   | 34.3 / 34.3   | 34.2 / 34.2   |

Every cell is within 0.9% of 128 rows. The kernel log showed no i915 hang or
reset at 512 rows; the driver's `rcs0` engine has a `preempt_timeout_ms` of 7500
and a `heartbeat_interval_ms` of 2500. The chunk height does not change the
attention's K/V reads, because each query tile reads the whole prefix whatever
the chunk height. So the 128-row default stays.

Split-K has nothing to tune on this class:

- The `split_k.*` parameters steer only the cooperative-matrix prefill GEMM,
  which this device lacks.
- The fp32 K-quant GEMM's k slices come with `gemm.kq_fma`, which is off here.

## Not in this plan

The NVIDIA MX550 in the same laptop. Its module did not load at the time (kernel
package update pending a reboot). It gets its own run and its own rows when it
is back.
