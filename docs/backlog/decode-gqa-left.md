# What the grouped decode attention leaves

2026-12-01.

**Kind:** follow-ups and coverage gaps of `attn_split.decode_gqa_heads` (the
`-DGQA_G` builds of `attn_decode.comp`; `docs/perf/vulkan-decode.md`, "Decode
attention with GQA groups").

- **Unmeasured devices:** the RX 9060 XT under the AMD Windows driver, RADV on
  the Raphael (`attn_split.decode_gqa_heads` is not timed in
  `docs/perf/devices/raphael-radv-ddr5-5600-32gb.md`, which times
  `attn_nc_fa.gqa_heads` only), other NVIDIA and Intel parts, and Apple. The
  measured devices' figures are in `docs/perf/vulkan-decode.md`, "Decode
  attention with GQA groups"; the `auto` ladder's cells are
  [`llc-decode-ladder-cells`](llc-decode-ladder-cells.md).
- **G=4 against G=2 on more hardware.** G=4 is behind G=2 on the RX 7900 XTX,
  the Raphael iGPU under the AMD Windows driver, Intel Xe1 under ANV and the
  NVIDIA MX550 (Bonsai-4B, the only 4:1 model run there;
  `docs/perf/vulkan-decode.md`, "Decode attention with GQA groups";
  `docs/perf/devices/xe1-anv.md` and `docs/perf/devices/mx550.md`,
  "`attn_split.decode_gqa_heads` A/B"), but ahead on the RX 9060 XT under RADV
  at d32768 (+28.8% against +25.5% over G=1, Qwen3-8B). Kept under keep-kernels:
  a device with more registers per lane or a larger group ratio may differ.
- **Not covered by the grouped builds:** head dims 256 and 512 and
  sliding-window layers (gemma's global layers are hd 256 with GQA), the planar
  Q8 and mainline-quant KV caches, and the bound-SSBO dispatch. Each takes 1.
- **Bit identity on Raphael holds only run serially under the AMD Windows
  driver.** In parallel there the parity tests fail on random shapes, one-head
  legs included, because the parity binary now holds two GPU tests: see
  [`igpu-staged-upload-corrupt`](igpu-staged-upload-corrupt.md), which is not a
  decode-attention defect. The passing runs are in `docs/perf/vulkan-decode.md`,
  "RX 9060 XT under RADV".
- **No hd-128 model without GQA is cached here**, so "a model without GQA is not
  slower" rests on the narrowing (such a layer takes the unchanged one-head
  build) and on G=1 matching the base build within the spread on the XTX.
