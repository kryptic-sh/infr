# An XTX row for flash prefill at 4 to 7 query rows fails rule (c) on one Int8 cell

2026-12-20.

On the RX 7900 XTX (RADV, Mesa 26.3.1), a row setting `attn_flash.min_rows = 4`
and `attn_flash.min_head_rows = 16` (arm C) sends chunks of 4 to 7 query rows
over a deep cache to the flash prefill builds, instead of the per-row split-K
pass. Under `gatr perf` (ABAB, `-r 3`, start load 0.13), pp4 goes from 511.54 to
716.34 t/s on Qwen3-0.6B at 16k, 313.94 to 484.92 at 32k, 524.87 to 594.01 and
300.97 to 407.62 on 1.7B, and 207.34 to 308.38 and 113.03 to 251.54 on 8B. pp2,
pp8 and pp512 do not move. The row is not written.

**Why it is held.** The rule (c) spread: `measure_gpu_tolerance`, Qwen3-0.6B,
`INFR_TOL_REFCACHE=on`, depths 16384 and 32768, ub2 to ub7 plus the default,
both arms, on bcc8dcdd. One gated cell fails: Int8 (`gpu`) prefill at 32k, ub5,
with `kl_max` 5.2263e-2 and `kl_mean` 2.7402e-3. The default arm's worst over
the spread is 3.1044e-2 and 2.6610e-3, and the bounds are 4.0e-2 and 2.4e-3.
Every other gated check is inside its bound or no worse than the default's
worst. Float prefill at that same cell is more accurate with the row (`kl_max`
8.7057e-5, against 1.9446e-4 for the default), and so is Float at 32k
throughout. KV-q8 prefill at 32k is also better: 0.240 for the row, 0.595 for
the default. Ub2 and ub3 are bit-identical between the arms, so these runs are
deterministic.

**Guess, not verified.** The flash route itself looks correct, and Int8 seems to
amplify a small change in the attention output. No `min_rows` setting keeps 4
rows and leaves out 5.

**Next (owner's call, 2026-12-20):** diagnose the Int8 amplification at ub5 and
32k first; re-propose the row only if a fix holds over the whole spread.
