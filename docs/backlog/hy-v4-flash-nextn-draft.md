# `hy_v4_flash` NextN and `DFlash2` draft path decision

2026-12-30.

**Tag:** models · speculative · decision

`hy_v4_flash` GGUFs carry a trailing NextN draft block (`blk.%d.nextn.*`). Trunk
loading already skips those tensors so trunk logits match header-only exports
bit-for-bit, and `load_mtp_head` refuses `hy_v4_flash` draft execution by name
(`hy_v4_flash_nextn_tensors_are_skipped_by_trunk_and_draft_is_refused_by_name`).

Upstream `llama.cpp` also rejects the `hy_v4_flash` MTP block at runtime and
drops `model.dfly_layers.` in its converter, driving speculative drafting
through the separate `dflash` architecture (`DFLASH2` variant in `dflash2.cpp`,
using local convolutions `attn_conv_*`/`ffn_conv_*`, `ctx_mix`/`ctx_norm`, and
candidate selectors `selector_*`). Base `dflash` already runs in `infr`
(`crates/infr-llama/src/seam/runner/drafter/dflash.rs`).

**Decision owed:**

- Whether to implement `hy_v4_flash` NextN draft execution or keep it refused;
  and
- Whether to extend `dflash` for the `DFLASH2` Hy4-Flash drafter variant
  (`dflash.block_size`, `conv_kernel_size`, `conv_group_size`, `selector_rank`,
  `selector_top_k`, `selector_softcap_after_correction`, `has_markov_context`).
