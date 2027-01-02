# Int8 phases mix F32 and Int8 where `gemv.kq_warp` is on

2026-12-20.

On Intel Xe1 (Mesa ANV) and the NVIDIA MX550 the `gemv.kq_warp` rows put the
one-row Q4_K and Q6_K Linears on the F32 `native_gemv_kq_warp_*`, so the gate
reports mixed phases: Qwen3.5-0.8B decode, gemma-3-1b decode, and the `gpu-ub32`
prompt 1 prefill tail of Qwen3-0.6B, Qwen3-1.7B and Qwen3.5-0.8B. The
`qwen35-0.8b-*-int8-decode-mixed-*` and the Qwen
`*-gpu-ub32-int8-prefill-mixed-*` entries in
`crates/infr-llama/src/tolerance/known_defects/defects.rs` hold the observed
sets as bookkeeping, not a fix; the `gemma3-1b-*int8-decode-mixed-*` entries are
filed under [`shadow-gate-findings`](shadow-gate-findings.md). Each entry's
scope is its row's match: an integrated Xe1 under ANV, or the MX550's device id.
A device that gains a float one-row GEMV (`gemv.kq_warp` or `gemv.kq_fma`) mixes
as well and needs entries of its own; two int8 variants, such as one code and
two (`gemm.mmq_lo`), count as one class and do not mix. The int8 build of the
GEMV (`gemv.kq_warp_act = exp_int8`) clears the mix but is experimental: it
fails gemma3's accuracy and buys no speed there (`docs/kernel-tuning.md`,
[`experimental-int8-kq-warp`](experimental-int8-kq-warp.md)).

**Open:** on a switched card the mix passes inside the strictest bound among its
types ([tolerance-by-data-type](../plan/tolerance-by-data-type.md) S9), so check
these cells again after the switch of the Xe1 and the MX550. Those that miss it
need another route that keeps `kq_warp`'s speed with int8 Linears, or stay as
known defects.
