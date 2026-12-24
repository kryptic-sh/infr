# A `bitnet-b1.58` `i2_s` model does not stream

2026-12-24.

**Tag:** bitnet · streaming · vulkan

`I2S` is widened to `f16` at load, and `dense_stream_groups` leaves a group
resident when `dense_stream_supported(dtype)` is false, as it is for `I2S`. So
`infr run` on a card without room for about 4.8 GB stops with "VRAM budget
exceeded" (seen on a 2 GB MX550), and the Vulkan BitNet test skips there.

- **Options.** A native `i2_s` kernel, which also takes about an eighth of the
  memory, or a pager refill that dequantizes.
