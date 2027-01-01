# DiffusionGemma on Metal at `67e6360` reported `gen0` where it used to report `gen128`

2027-01-02.

`@roehnan`'s M3 Max bench at `67e6360`
(`infr bench --dev metal unsloth/diffusiongemma-26B-A4B-it-GGUF -p 0 -n 128 -r 1`)
printed `gen0: 0.0 t/s (end-to-end)` in both runs where every earlier run on the
same box and command (`63cba91` and before) printed `gen128: 5.5 t/s`, with the
same 48.0 steps. Device time fell 26,410.7 → 24,511.8 ms and in-step parallel
rose 528.3 → 572.7 t/s in the same run.

`gen0` is `r.last_ng`, the tokens the decode actually produced, so the
generation may have stopped at once (an empty reply / immediate EOS) — which
would be a regression, not a win. Asked him on #224 (comment 8293689251) whether
the reply was empty or tokens came out; no answer yet.

**If it stopped early, the suspects are the Metal commits since `63cba91`:**
`640ac6a34` (2-byte aligned ushort loads in Q8_0/Q5_0/Q5_1 decode), `51cc8f3e8`
(cmm epilogue trim, small-m tiles token-first), `ddf7defa0` (#250 branch-free
FMA decode for Q5_0/Q5_1/Q4_0/Q4_1) and `293d07329` (GQA-packed split-KV flash
attention). No Mac is on this machine to reproduce; bisecting needs a Mac run or
his reply.
