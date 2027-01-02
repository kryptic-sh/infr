# The Apple M3 Pro device page predates flash attention on wrapped SWA rings

2026-12-31.

**Tag:** Metal · performance

`docs/perf/devices/apple-m3-pro-metal.md` is the M3 Pro's perf record and only
that machine edits it. PR #231 turned Metal cooperative flash attention on for
wrapped sliding-window ring caches (`attnflash2_f16kv_*`), which moves the deep
prefill cells on that card (e.g. `gemma-3-1b` `pp512@d4096`–`d32768`: `+9.6%` to
`+13.4%`), but the page has not been refreshed with the new numbers or with the
wrapped-launch floor (`rows * n_head >= 256`), which was set on that one model
only.

Open: refresh the page from the M3 Pro with the post-#231 numbers and note the
floor's shape. The hd 64 and hd 128 wrapped-ring launches are parity-tested
only, so no floor is measured for them.

The page also predates #252 (`uint4` loads in the K-quant decoders): Qwen3-1.7B
`pp512@d16k` is at 544 t/s there, and that PR measured 574.
