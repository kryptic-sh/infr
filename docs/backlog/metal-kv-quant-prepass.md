# Q4_1, Q5_0 and Q5_1 KV caches take the f16 prepass on Metal

2026-12-12.

**Blocked on** a Mac for the measurement; current standard numbers are in
[`apple-m3-pro-metal.md`](../perf/devices/apple-m3-pro-metal.md).

Metal reads f16, f32, Q8_0 and coupled Q4_0 / IQ4_NL caches in the kernel.
Everything else is expanded to f16 first, about 3x slower than f16 in decode at
d4096 (`docs/backends/metal.md`, "Quantized KV caches").

- **Prefill** is the only gap against Vulkan, whose cooperative-matrix flash
  prefill can decode Q4_0, Q4_1, Q5_0 and Q5_1 itself (`flash_dequant_fmt`), and
  only with `attn_flash.dequant` on, which is off by default. Whether Metal's
  `attnflash2` kernels can do the same, and what it is worth, needs a run at
  d16384 and d32768.
- **Decode** is slow on both backends for the same reason, so it is not a parity
  gap. Vulkan's in-kernel decode (`kv.inline_decode`) ties the prepass at best
  on the RX 7900 XTX (`docs/config.md`), so it is not a known win for Metal
  either; measure before building one.

The turbo formats destroy small models on every backend and are not a target.
