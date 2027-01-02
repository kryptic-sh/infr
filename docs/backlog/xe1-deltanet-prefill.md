# `deltanet_seq` is 24% to 35% of Xe1 prefill on hybrid models

2027-01-02.

**Tag:** vulkan · perf · Intel

On discrete Intel Xe1 `deltanet_seq` is already the fastest DeltaNet prefill
mode — the one both `prefill_mode` defaults pick — and it is the largest single
hotspot on hybrid models.

Issue #246 (`@netkid4ever`, Arc A770 16 GB, Mesa 26.2.4 ANV, `main` `8990958`,
`-r 3`): `pp2048` spends `303.8 ms` (`35.2%`, `108` dispatches) in
`deltanet_seq` on `Qwen3.5-0.8B-Q4_K_M` (`6433.0 t/s`) and `304.4 ms` (`24.2%`)
on `Ternary-Bonsai-2-2B-Q2_0` (`4406.7 t/s`). At `1d02bff0f`, with the wide
`Q5_K` tile in, it is the largest hotspot of `pp2048` on `Qwen3.5-0.8B-Q4_K_M`
(`303.6 ms`, 2027-01-02). The same sweep turned the other modes negative on Xe1:
`chunked_split` `-39.4%`, `chunked` `-50.1%`, so the default stands.

What it would take: `deltanet_seq` is a token-serial scan with the state in
registers and `deltanet_seq.ncol` fixed at `2` (`deltanet_seq.comp`'s `NCOL`;
`kernel-shapes-needing-builds.md`). Options are a wider `NCOL` build, better
per-workgroup occupancy/vectorization for the Xe1 layout, or an XMX path that
beats the scan on Xe1 at all — each needs an A770 timing cell to land.

Evidence: issue #246 table 1 and section 2.
