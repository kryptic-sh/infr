# A one-layer DeepSeek V4 fixture with `hc_mult = 1`

2026-12-08.

With one hyper-connection stream, a host computation written from the definition
could check a whole compressed layer. Today only the compressor's ops are
checked that way (`hca_compressor_rows_match_their_definition_in_any_graphs` and
the CSA twins). llama.cpp asserts `hc_mult == 4`, so no oracle can load such a
file. The one that exists, the control arm of
`synthetic_deepseek4_stream_mixing_is_load_bearing`, has only ratio-0 layers and
is compared with no definition.

To do: a one-layer file per compressed tier, and the from-definition check.
