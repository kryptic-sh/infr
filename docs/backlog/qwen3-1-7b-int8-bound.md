# Qwen3-1.7B's Int8 bound is set by one run

2026-11-29.

Waiting on the owner.

The Int8 steady KL bound comes from the RX 7900 XTX with `INFR_NO_COOPMAT=1`
(one int8 code on that tier), so it is loose for every other device.

- **Keep it.**
- **Turn on two int8 codes** (`gemm.mmq_lo`) for the non-coopmat tier and set
  the row again without the one-code run.

Two codes cost prefill speed on that tier: on the RX 7900 XTX without coopmat,
Qwen3-1.7B pp512 9586.22 to 5329.60 t/s (-44.4%, AMD Windows driver 2.0.353,
recorded 2026-11-28, `docs/internals/int8-activations.md`, "Two int8 codes per
activation").
