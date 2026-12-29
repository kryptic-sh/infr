# Research kernels for hardware no maintainer has

2026-11-29.

**Asked for by the owner. Starts after**
[reference-kernels](../plan/reference-kernels.md)'s reference path is complete
(its S12), so each new fast path has a reference to be ranked against.

Survey what each vendor's Vulkan driver exposes, and what llama.cpp and other
engines use there, that infr does not support. **NVIDIA and Intel discrete GPUs
first** (the owner's example). Nothing below was read or measured yet:

- NVIDIA: tensor-core coopmat shapes, int8 dot on Turing and later. The
  `nvidia-rtx2080ti` fixture has no gate run.
- Intel Arc and Xe2: XMX through coopmat. The `intel-arc-a770-anv` fixture has
  no gate run.
- AMD CDNA (MFMA), Apple through MoltenVK, Adreno, Mali.

`VK_NV_cooperative_matrix2`, cooperative vectors and the FP4, FP8 and BF16
kernels are in [`nextgen-vulkan-capabilities`](nextgen-vulkan-capabilities.md).

For each find: the capability check, the kernel or tile, its accuracy class, and
how somebody with the hardware tests it (`infr tune check`, a tolerance row, a
row in `table.toml`). Each lands behind a tuning parameter, off by default until
a row with gate evidence turns it on.
