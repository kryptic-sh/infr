# A Metal MoE row-scale call shares scratch tag 28 with the EB sampler

2027-01-01.

**Tag:** metal · pooling

`exec/sample.rs` declares `EB_MAX_SCRATCH` (28) and `EB_Z_SCRATCH` (29) as the
`dg_eb_sample` row-`max` and `Z` scratch tags and its comment says tags 28 and
29 are used by no other caller. `exec/moe.rs` passes tag 28 to `row_scale_f16`
for the fused MoE group path's row-scale output, so a `dg_eb_sample` and that
MoE path can alias one pooled buffer through `MetalBackend::scratch_buf`'s
per-tag keying. Nothing wrong has been observed: a command buffer serializes
same-buffer dispatches, and the two kernels do not run in one command buffer in
practice.

It was found while reviewing the GQA split-KV attention work, which had taken
tag 29 for its own partial buffers and moved to 33/34 — tags 31/32 belong to
`exec/attention_split.rs`. What it would take: give the MoE row-scale scratch
its own named tag beside the others (the free range is above 34) and reword
`exec/sample.rs` so its "no other caller" claim is true again. A test that walks
the tree's `scratch_buf` tags and rejects a duplicate would stop the next one;
that needs a seam for the tag list first, so the simple fix is the named
constant.
