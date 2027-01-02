# Optimizing for Intel integrated GPUs

2026-11-27.

**Kind:** performance work, in progress. The Intel iGPU correctness slices and
tuning rows (from the closed Intel iGPU work, 2026-12-08) are done, so nothing
blocks it.

The tuning rows are existing parameters set to measured values; the chunk height
and split-K were swept on this class and have nothing to tune (split-K's
`split_k.*` steer only the cooperative-matrix GEMM, which this device lacks; the
integrated prefill chunk stays at 128 rows, every cell within 0.9% of it). The
core count of the iGPU stays unknown (the driver reports none, and one PCI id
ships in 80 and 96 EU parts); only the integrated prefill chunk
(`integrated_ubatch_rows`) and the submit prior (`submit.prior_gflops`) run on
the fallback there, and a Linux i915/xe topology query is the one way left to
read it. The NVIDIA MX550 in the same laptop gets its own run and its own rows.
This item is the work beyond that, the kernels and paths themselves, each a
candidate until measured. The baseline bullet below records what has been
measured and landed; the other bullets are unmeasured. Each one is held to the
rule in AGENTS.md: output unchanged or no further from the CPU reference.

- **The baseline (2026-11-28).** llama.cpp 9fa7a33cb (`ref/llama.cpp`, Vulkan
  backend, `-ngl 99`) against infr 53d15f19, on the Raptor Lake-U iGPU (Vulkan0,
  Mesa ANV), all three models Q4_K_M. Both tools ran with `-r 3`, alternated
  over two rounds in a quiet window at load average 0.08 to 1.19;
  `llama-bench -p 512 -n 0` and `-p 0 -n 128`, and the same flags to
  `infr bench --dev Vulkan0 --json`. "infr i8" is one more round of infr with
  `INFR_TUNE=device.i8_dot=true` (load under 1), the setting the table row
  turned off at the time because gemma-3 fails its tolerance rows with it.

  The table is in `perf/devices/xe1-anv.md`.

  What it says: the int8 dot (the closed Intel iGPU work, S2b) is the largest
  lever. With it, infr's decode is level with llama.cpp on Qwen3 and Llama and
  behind on gemma-3, and prefill is still 2.2x to 3.5x behind. Without it,
  prefill is 33x to 49x behind and decode 1.5x to 2.2x. So after S2b lands, the
  prefill GEMM tier on a device with dp4a and no cooperative matrix is the next
  target; llama.cpp's banner reads `int dot: 1 | matrix cores: none` on this
  device, the same tier. Since then the two-code row
  (`intel-xe-lp-anv-integrated-mmq-lo`) is in: across its two windows, pp512
  79.21 to 81.38 t/s on Qwen3-1.7B, 114.61 to 116.27 on Llama-3.2-1B and 247.13
  to 251.17 on gemma-3-1b, tg128 15.2 to 16.6, 20.1 to 21.7 and 16.5 to 17.4
  (the row's source and its CHANGELOG entry). Those were not taken in the same
  window as llama.cpp, so they place infr roughly, not exactly: prefill about 3x
  to 6.5x behind, decode about level on Qwen3 and Llama and about 1.2x behind on
  gemma-3. Not checked: how close llama.cpp's output is to the CPU reference
  here, so this compares speed only. Then the K-quant prefill GEMMs moved off
  the dp4a tile (`intel-xe-lp-anv-integrated-no-dp4a-kq`, 2026-11-29): the rows
  are in `perf/devices/xe1-anv.md`, still on two codes, tg128 unchanged (the
  row's source). The device page has `pp512@d0` at 0.908x on Qwen3-0.6B and
  0.713x on Qwen3-1.7B (2027-01-02) and 0.816x on gemma-3-1b (2026-12-05);
  Llama-3.2-1B was not re-measured (about 1.7x behind, rough, 2026-11-29). Where
  prefill time goes is unmeasured (the one profile had the dp4a tile on):
  profile with the row on (`--set prof.ops=true --set prof.op_shapes=true` on
  `infr bench`).

- **Subgroup widths.** Xe-LP's subgroup range is 8 to 32 and `device.sg_pref`
  resolves to 16 on it. Kernels that pin 32 run SIMD32 on Intel, which can cost
  occupancy and registers there. See which kernels pin which width on this
  device, and whether SIMD16 builds of the decode GEMVs and reductions are
  faster. The wave64 kernels never run here.
- **48 KiB of shared memory.** The tile and staging sizes were chosen against
  AMD's 64 KiB. A tile that only fits in 64 KiB falls back or runs with lower
  occupancy on Intel. List which builds the 48 KiB limit turns off on this
  device and what they fall back to.
- **The int8 dot path with no matrix units.** The device reports the packed
  4x8-bit dot as accelerated (DP4A) and has no cooperative matrix. So prefill
  takes the non-coopmat GEMM tier and decode the int8 GEMVs (`gemv.kq_fma`
  resolves to false). Whether the int8 or the fp32 K-quant GEMV is faster here
  is not measured.
- **Unified memory with host-pointer import.** The device exposes
  `VK_EXT_external_memory_host` with a 4 KiB `minImportedHostPointerAlignment`.
  On a unified-memory part, importing the GGUF mmap pages could replace the
  upload copy for page-aligned tensors: no second copy of the weights in system
  RAM, and a faster load. The import exists (`Backend::import_weight`,
  `memory.placement = system`) but that setting does nothing on a device with
  one heap, which this is, and ANV loses the device on a read-only mapping
  ([known issue](../known-issues.md#anv-loses-the-device-after-importing-a-read-only-file-mapping)).
  That needs a correctness story for the file changing under the mapping
  ([`weight-watch-gaps`](weight-watch-gaps.md)) and measuring against the copy.
  `docs/backends/igpu.md` covers the AMD iGPU's unified-memory work; the Intel
  heap layout (one 11.48 GiB heap) differs and was not studied.
- **The watchdog rule's numbers.** The integrated-GPU default (128-row prefill
  chunks, a forward split every 128 dispatches) was set on the AMD iGPU's
  timeout. The i915/xe kernel driver has its own preemption and reset timeouts.
  Measure what the Intel part tolerates before raising the chunk height, which
  is where prefill speed on an iGPU comes from.
- **The core count.** `0xa721` reports `cores:?`, and no Vulkan property or
  llama.cpp table gives it (the closed Intel iGPU work, S4). The fallback
  decides two rules here, the 128-row integrated prefill chunk and the 16
  GFLOP/s `submit.prior_gflops`, which S5 tunes directly. The one source left is
  the kernel driver: the i915/xe topology query (a raw ioctl, Linux-only,
  outside `caps.rs`). That would be a new mechanism, the owner's call. The CPU
  model is not a source, because the i5-1335U and the i7-1355U share the id at
  80 and 96 EU.
- **Two defaults never A/B'd on an integrated GPU.** The wide rmsnorm runs 1024
  threads, which lost to 256 on Apple (pull request 68), and `kv.inline_decode`
  is off, measured only on the RX 7900 XTX.
