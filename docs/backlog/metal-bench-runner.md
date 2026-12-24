# Metal's benches have no segmented runner

2026-12-09.

Needs a Mac.

`infr_vulkan::bench::run` cuts a bench into segments by GPU time, and
`bench_seam` fails a bench that bypasses it. Metal's benches (`gemv_bw`,
`moe_bw`, `deltanet_bw`, `dispatch_overhead`) run one execute per rep on the
host clock. No hang was seen, so this is a missing guarantee.

- A Metal runner over the shared policy in `infr_testkit::bench`, reporting GPU
  time per segment. `segment_cut` has to move from `infr-vulkan` to `infr-core`.
- A guard that fails a raw Metal bench, shown to fail on a planted one.
- The budget has nothing to be checked against until macOS compute timeouts are
  known ([`dispatch-seam-unknowns`](dispatch-seam-unknowns.md)).

Needs no Mac: `bandwidth_probe` and `interconnect_probe` carry their own `gbs`;
call `infr_testkit::bench::gbps`.
