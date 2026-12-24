# Stream every per-layer projection, not only the llama-shaped ones

2026-11-13.

`dense_stream_groups` (`seam/stream_fit.rs`) lists `attn_q/k/v`, `attn_output`,
`ffn_gate`, `ffn_up` and `ffn_down`. Any other per-layer projection stays
resident under every budget, so a model that has them can fail to load where it
should stream. Seen on LFM3-1.7B F16: 92 groups stream; `shortconv.in_proj` and
`out_proj` of its 13 conv layers, about 13% of its parameters, do not. Not
counted yet, but absent from the function: qwen35's DeltaNet projections, gemma4
E2B's per-layer projections, the MLA projections.

To do: add each group to the enumeration and to the upload order the
`fuse_*_decision` functions rely on, and check that each one's kernel takes an
arena address. Test per family: a model that fails to load under a capped
`INFR_CACHE` before and generates the resident tokens after.
