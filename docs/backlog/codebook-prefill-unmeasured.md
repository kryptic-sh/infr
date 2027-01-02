# Codebook prefill without cooperative matrices is built and not timed

2027-01-02.

**Needs:** the Xe1, the MX550 and the Raphael.

On those devices a `Linear` in `IQ1_S`, `IQ1_M`, `IQ2_XXS`, `IQ2_XS` or
`IQ3_XXS` used to run one GEMV per prompt row. Since `bcb9c51ec` they, `IQ2_S`,
`IQ3_S` and `TQ2_0` have the dp4a tile (`native_gemm_mmq_dense_spv`), on by
default, and int8 multi-row GEMVs (`native_mmv_mrow_*`).
`codebook_prefill_parity.rs` passes on the RX 7900 XTX, which takes the
cooperative-matrix path in normal use.

To do on each of the three:

- run `cargo test -p infr-vulkan --test codebook_prefill_parity -- --ignored`;
- time `pp512` and `pp8` of an `IQ2_XXS` and an `IQ3_XXS` file before and after
  (`gemm.mmq` off takes the fallback) and against llama.cpp, and add the rows to
  the card's page.

The MX550 copies the 16 KB IQ1 grids for every workgroup, which costs more than
the work there ([`iq1-gemv-slow-mx550`](iq1-gemv-slow-mx550.md)); watch for the
same in the tile.
