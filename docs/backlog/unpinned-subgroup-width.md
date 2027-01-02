# The pinned int8 GEMV's order has not been checked on AMD's Windows driver

2026-12-24, updated 2027-01-02.

**Tag:** vulkan · accuracy

A pipeline built without a subgroup width lets the driver compile two builds of
one shader at different widths, as ANV did with `native_mmv_mrow.comp`, and a
floating-point `subgroupAdd` then rounds differently. Every kernel with such a
sum is pinned now; `unpinned_fp_subgroup_add_kernels_are_explicitly_listed`
(`crates/infr-vulkan/src/subgroup.rs`) fails for a new one, and its two listed
entries reach only builds without subgroup sums.

Open: `int8_mmv_reproduces_its_order_bit_for_bit` passed on the RX 7900 XTX, the
RX 9060 XT and a Raphael iGPU under RADV with the pin in. No run on AMD's
Windows driver since the pin is recorded.
