# `attn_flash.fresh_acc` has no speed measurement, so no row turns it on

2026-12-22.

The twins lower the kernel's bias in every captured layer. At model level no
loss is resolved from the spread across split counts, and one is not excluded,
least of all in decode at d16384 (`docs/testing/gpu-tolerance/findings.md`,
"`attn_flash.fresh_acc` at 16k on Qwen3-1.7B").

Left, for an RDNA4 RADV row:

- the twins against the plain builds under `gatr perf`: pp512 at d0, d16384 and
  d32768 on Qwen3 0.6B, 1.7B and 8B, and on one other device class;
- Qwen3-1.7B decode at d16384 over several prompts, both arms: one position of
  the one prompt used carries most of that cell;
- the tolerance gate with the row on, then the three gates, height 5 included,
  in [`rdna4-flash-few-rows-row`](rdna4-flash-few-rows-row.md).
