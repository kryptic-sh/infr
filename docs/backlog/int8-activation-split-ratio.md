# The activation split's ratio: speed against margin

2026-11-18.

**Tag:** cpu · accuracy · perf · **Kind:** open, measurement then the owner's
call

`quant::HI_RATIO` is 16. Whether 8 is affordable now that the exact sparse dot
exists is open: it needs a measurement, then the owner's call, since it changes
output bits. At 8 the split is better (ERNIE-4.5-0.3B's position 1 reaches 0.029
against 0.13 at 16) but measured 14 to 17% slower Qwen3-1.7B pp512 in three
disturbed pairs with the one-block kernel calls; it fires on several times as
many blocks, and what that costs with the exact sparse dot is not measured. The
figures and the other ratios are in `docs/internals/cpu-activations.md`,
"Options measured"; the grid formats' sparse dot is
[`activation-split-grid-formats`](activation-split-grid-formats.md).
