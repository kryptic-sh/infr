# BitNet paths no real model has run

2026-12-24.

**Tag:** bitnet · testing

- Plain `bitnet` and `TQ2_0` have no real-model test.
- `bitnet-b1.58` was never run as a real model on Metal (no Mac here). Its
  squared ReLU there has only `infr-metal`'s parity tests on synthetic tensors,
  which passed on CI's macOS runner on 2026-12-24.
