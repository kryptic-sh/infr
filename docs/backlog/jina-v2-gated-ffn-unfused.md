# Jina v2's gated FFN takes no fused gate+up projection

2027-01-02

`fuse_gu_decision_of` excludes `jina-bert-v2` by name, because the Jina branch
in `upload_dense_ffn` and `declare_dense_ffn` declares a gated layer's gate and
up apart. The branch could apply only to a layer without `ffn_gate.weight`:
gated layers would then take the general path, the name exclusion could go, and
Jina v2 would get the fused projection.
`a_gated_jina_v2_embeds_the_same_with_combined_gate_up` holds the result.
