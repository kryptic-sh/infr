# Four routing tests to rerun on the RX 9060 XT under RADV

2026-12-15.

They failed there because its tuning rows turn the tested path off. The tests
now pin the parameters they depend on (`f854a373`), and pass on the RX 9060 XT
under AMD Windows (`3bdc1019`) and the RX 7900 XTX under RADV (`e154a719`).
`moe_decode_float_switch` also passes on the Xe1 and the MX550.

To close, run on the RX 9060 XT under RADV with
`cargo nextest run -p infr-vulkan --release --locked --lib --run-ignored only --test-threads 1`
and `INFR_DEV` naming that card:

- `moe_decode_float_switch`
- `measure_exl3_prefill_coopmat`
- `float_gemm_coopmat_matches_its_emulation`
- `exl3_prefill_takes_the_fma_gemm_unless_coopmat_is_asked_for`
