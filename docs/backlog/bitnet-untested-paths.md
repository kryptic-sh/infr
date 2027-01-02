# BitNet paths no real model has run

2026-12-24.

**Tag:** bitnet · testing

- Plain `bitnet` and `TQ2_0` have no real-model test.
- `bitnet-b1.58` was never run as a real model on Metal. Its squared ReLU there
  has only `infr-metal`'s parity tests on synthetic tensors, which passed on
  CI's macOS runner on 2026-12-24.

- **Suspected, not checked:** bitnet.cpp may write I2_S in groups of 64 on ARM.
  infr assumes 128 (`I2S_GROUP_ELEMS`) and refuses a count that is not a
  multiple of it, so an ARM file whose count is one would decode wrongly. Check
  bitnet.cpp's source, then refuse or support such a file.
