# gemma-3-1b's CPU distance is int8 rounding noise

2026-11-18.

**Decided by the owner (2027-01-02):** score llama.cpp's CPU on the same rows
first. It uses the same 256-element scheme, so this tells whether the distance
is the scheme's or ours. The options below come after that.

Production CPU on gemma-3-1b Q4_K_M has single positions at KL 0.40 to 0.67
against the reference, well past position 0. They are not outlier rows: every
op's own error is ordinary and the model amplifies it
(`docs/internals/cpu-activations.md`, "What it does not fix"). Simulated on the
worst row (0.52):

- **int16 activations:** 0.09 on the 256-element blocks alone, 0.32 on the
  32-element blocks alone, 1e-5 on both.
- **16-element scales:** 0.14, and a rewrite of every kernel's epilogue.
- **Accept it** and score gemma's CPU with a looser tolerance.

Not measured: llama.cpp's CPU on the same rows, and what int16 costs in speed.
