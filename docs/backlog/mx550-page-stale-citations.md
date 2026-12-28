# Citations of figures long gone from the MX550's device page

2026-12-28.

**Kind:** stale doc pointers. These cite `docs/perf/devices/mx550.md` for text
that was already missing from the page before the 2026-12-28 sweep replaced its
tables.

- `crates/infr-vulkan/src/tuning/table.toml`, the `evidence` of the rows
  `nvidia-mx550-nc-fa-head-rows`, `-no-dp4a-kq`, `-attn-depth-short`,
  `-gemv-kq-warp`, `-gemm-mmq-wide`, `-mrow-wide-out-f`, `-mmv-q2-warp`,
  `-decode-gqa-ladder` and `-attn-split-rows-x` (each with that prefix).
- `docs/kernel-tuning.md`: the `mmv_mrow.untiled_int8` sections, the
  `attn_nc_fa` unroll's "on and off are equal", and `attn_split.rows_x`'s cells.
- `docs/internals/dispatch.md`, the MX550's slow mode: the `-r 3`, chunk, tg512
  and per-dispatch figures.
- `docs/perf/vulkan-decode.md`: the `1@0;2@1` cells.
- Backlog items `decode-gqa-left`, `llc-decode-ladder-cells`,
  `decode-attention-replay-anv`, `mx550-streamed-fp32-depth`,
  `mx550-float-forward`, and `xe1-mx550-beat-llama` ("Slice 15 follow-ups").

**What it takes:** for each, find the last commit whose page has the text and
repoint the citation to the page at that sha, or drop the pointer where the
figure is already in place. A `table.toml` edit takes the code gate.
