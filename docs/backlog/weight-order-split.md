# Split `runner/weight_order.rs`

2027-01-02

`crates/infr-llama/src/seam/runner/weight_order.rs` is past the size at which
the organisation rules ask for a split. It holds `load_weights` and
`declare_weights`, the two walks over one upload order, with every family's
upload and declare pair beside them. It already has the child modules `bytes`,
`mixers` and `model_wide`.

The seams seen, each an upload and declare pair moved together, one move per
commit:

- the dense FFN forms: `upload_dense_ffn`, `upload_nomic_dense_ffn`,
  `upload_nemotron_dense_ffn`;
- the routed and dual FFN: `upload_moe`, `upload_dual_moe`, `upload_moe_scales`
  with `read_expert_scale`;
- the layer norms around the mixer and the FFN: `upload_pre_ffn_norms`,
  `upload_post_ffn`;
- into `mixers`: `upload_hc_triples`, the hyper-connection triples that
  `upload_layer` loads after the MLA and KDA mixers, beside its declaring side
  `declare_hc_triple`, which is there already. `upload_dsv4` and `upload_dsv41`
  there load the same names inline, which belong with it;
- one family's extras: `upload_q4_hc`, `upload_q4_ple`, `upload_dsv41_engram`,
  `upload_per_layer_input`, `upload_gemma3n_layer`;
- the `Uploader` and `Declarer` types with their methods, if the parent is still
  large after the moves.

The load's order is also the sort key in `seam/upload_order.rs`; a debug build
checks the one against the other, so a move that reorders an upload fails there.
