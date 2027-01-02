# An MoE MTP head's expert banks bypass `moe_placement`

2027-01-01.

**Tag:** vulkan · memory · mtp

A `qwen35moe` MTP head uploads its weights through `vulkan_upload_bind`
(`mtp/session.rs`: `MtpHeadCache::new_vulkan`, `MtpHeadSession::new_vulkan`),
never `vulkan_moe_binder`, so the head layer's routed banks (`ffn_gate_exps`,
`ffn_up_exps`, `ffn_down_exps`) and its shared expert are always resident and
invisible to `moe_placement`'s tier decision and budget.

- **What is not priced:** the head layer's routed banks are three banks of
  `n_expert * n_ff_exp * ne` weights — 403 M weights at `n_expert` 128, `ne`
  2048, `n_ff_exp` 512, some 200 MB at a 4-bit quant — charged to neither the
  paged budget nor the residency sweep.
- **What can happen:** on a 35B-A3B file that pages its trunk experts to fit the
  card, the head upload comes out of the room placement left for KV and scratch,
  so the head allocation can fail or tip the session off its pinned chunk
  height. No real `qwen35moe` MTP file has been run here (`docs/models/mtp.md`,
  "Validation"), so this is unmeasured.
- **Options:** charge the head's banks in `moe_placement`'s dense term and page
  them with the trunk — the pager keys expert layers by index and the head layer
  is `blk.{n_layer}`, past `n_layer`, so that needs the pager's layer set
  widened — or refuse a MoE head on a paged placement by name until it does.
