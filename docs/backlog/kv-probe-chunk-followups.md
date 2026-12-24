# What the KV allocation-cost probe fix leaves open

2026-11-30.

**Kind:** follow-ups of the probe fix (`57665731`, `01061f9a`, `1483347a`,
merged on `main`); three follow-ups remain open. The probe's measurements are in
`docs/perf/vulkan-uma-memory.md`, "The KV allocation-cost probe".

- **The 305.94 GB refusal, confirmed:** at `323833ea` the refusal of
  `gpu_seam_lfm3_session_extends_past_the_window` on the XTX printed
  `overhead: 4133953536` (3.85 GiB per buffer) for that process's probe, against
  the steady 18.25 MiB the CLI measures there: something other than the probe's
  allocation in the process-wide usage during its rounds; another backend's
  allocations or a budget reading the driver refreshes lazily are equally
  likely. Rounds that all saw it would agree, so `dedicated_commit` now also
  refuses an attempt with a round past `KV_COST_PROBE_MAX_OVER` over the
  allocation's size (`probe_attempt_commit`, unit-tested). What landed, and why
  in every round, is not known.
- **A probe size that fails every attempt:** `kv_alloc_cost_from` drops just
  that probe, and a class with no measured probe takes its unmeasured guess. The
  overhead is the least over the probes that remain, so a missing probe can only
  raise it; a step from fewer probes can be finer than the device's, which
  under-prices sizes its class's lost probe would have caught. A lost
  `KV_PROBE_MID` keeps the split at 2 MiB. The retries and
  `KV_COST_PROBE_MAX_OVER` make a failed size likelier than the old median did,
  most of all on a server reload, where a dropped backend's frees can land in
  the rounds. Not measured how often.
- **The test's small-buffer slack is tight on a coarse driver:**
  `kv_buffers_commit_no_more_than_their_price` lets a small buffer be priced one
  `KV_PROBE_EXACT` past its commitment. On a driver whose small step is that
  size, a 16-byte buffer already uses nearly all of it, and the up to
  `KV_COST_PROBE_SPREAD` that taking the largest round adds to `overhead` could
  fail honest pricing. None of the Xe, the MX550 or the XTX has that step.
