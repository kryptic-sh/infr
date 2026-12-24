# IQ4_XS decode is unmeasured since it moved to the int8 kernels

2026-11-30.

IQ4_XS decode takes `native_mmv_mrow_iq4xs_*` by default
(`mmv_mw.decode_int8@iq4_xs`). The baselines in `docs/perf/vulkan-decode.md`,
"IQ4_XS decode GEMV baselines", are older and measure the float kernel.

- **The bench has no such column:** `Col::stem` in `decode_gemv_bw.rs` returns
  `None` for int8 IQ4_XS. Add it.
- **Then measure on the RX 9060 XT**, under RADV with a decode profile of an
  IQ4_XS model, and under AMD Windows: did the int8 path close the gap to Q4_K?
  Under RADV int8 lost to float for Q4_K, so it may not have.
- **If it did not:** a two-row (RM2) build, bit-identical to the current float
  kernel. Under AMD Windows it is unlikely to pay, since Q4_K's RM2 loses to its
  single-row kernel there.
