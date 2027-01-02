# Long prompts on the RX 9060 XT are slow under AMD's Windows driver

2027-01-02.

**Tag:** vulkan · performance · amd

Qwen3-0.6B `Q4_K_M` `pp16k@d0` on the RX 9060 XT: 6,299 t/s under AMD Windows
26.12.1 (0.755 of llama.cpp), 11,666 under RADV (0.949), from the card's two
pages.

- `attn_flash_warp_bm32` is 77% of the cell's GPU time, and takes 16% longer a
  dispatch since driver 26.12.1
  ([known issue](../known-issues.md#amds-windows-driver-26121-slows-a-coopmat-attention-shader)).
  No commit of ours did: six builds from `633b548e` to `52f1da56e` are within
  about 1% of each other on that driver.
- Most of the gap to RADV was there before. Under RADV this card takes
  `attn_flash_sg` instead (`attn_flash.sg_rows`, row
  `radv-rdna4-flash-sg-rows`), and so does RDNA3 under this driver
  (`amd-proprietary-rdna3-flash-sg-rows`).

**Measured 2027-01-02**, `52f1da56e`, off/on/on/off under `gatr perf`, no rep
pause: `attn_flash.sg_rows=true` gives Qwen3-0.6B and Qwen3-8B `Q4_K_M` 43% and
20% on `pp16k@d0`, 49% and 30% on `pp512@d16k`, 51% and 37% on `pp512@d32k`.
Qwen3-1.7B `Q4_K_M` gains 37% on `pp512@d16k` and 42% on `pp512@d32k`, and short
turns gain too: `pp8@d16k` 27% on the 0.6B and 24% on the 8B. At `pp16k@d0` a
dispatch takes 2.6 ms in `attn_flash_sg` against 4.4 ms in
`attn_flash_warp_bm32`.

**Open:** it becomes the default on branch `windows-9060xt/rdna4-flash-sg-rows`,
once the bit-identity tests pass on this driver. After that, measure infr's deep
prefill cells on the card's page again.
