# DiffusionGemma on Metal at `67e6360` reported `gen0` where it used to report `gen128`

2027-01-02.

`@roehnan`'s M3 Max bench at `67e6360`
(`infr bench --dev metal unsloth/diffusiongemma-26B-A4B-it-GGUF -p 0 -n 128 -r 1`)
printed `gen0: 0.0 t/s (end-to-end)` in both runs where every earlier run on the
same box and command (`63cba91` and before) printed `gen128: 5.5 t/s`, with the
same 48.0 steps. Device time fell 26,410.7 → 24,511.8 ms and in-step parallel
rose 528.3 → 572.7 t/s in the same run.

The bench ignores end tokens, so the count is cut only by `trim_canvas`'s
repetition rule: `gen0` means the canvas began with a repetition loop. Current
`main` prints `gen128` on the RX 7900 XTX (Vulkan), and his older runs also
printed `gen48` and `gen101`, so the one-token prompt's canvas never settles and
the count moves with rounding.

An audit of the Metal commits between `63cba91` and `67e6360` found no defect:
the old and new Q5_0, Q5_1, Q4_0 and Q8_0 decodes agree over every code and
finite f16 scale, and the tile order and epilogue change no value. The one
change that moves result bits is the order of the additions in
`linear_q8_0_body` (`640ac6a34`), whose error is no larger than before; the
one-token prefill runs it.

**Left:** `@roehnan`'s reply to a real prompt (asked on #224). If the text is
broken, bisect `640ac6a34`, `51cc8f3e8` and `ddf7defa0` on his Mac, first with
that line of `linear_q8_0_body` split into two statements. If it reads fine,
close this item.
