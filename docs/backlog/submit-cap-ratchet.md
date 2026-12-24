# The dispatch-cap ratchet is one-way and arms on one sample

2026-08-03.

Waiting on the owner.

**Tag:** vulkan · dispatch · **Kind:** decision (performance trade-off) ·
**Severity:** low

`observe_forward`'s in-code rationale is that the cap ratchets down by design
and arms on a single sample, with a warning. The trade-off: a fast integrated
GPU stays at cap 128 for good, and one noisy forward permanently arms a discrete
card, which also collapses `max_decode_chain` to 1 and loses chained decode, a
performance cliff. Whether to add recovery is the owner's call.

- **Evidence:** inferred from reading `observe_forward` and `next_submit_cap`;
  not measured.
- **Proposed test (not written):** only for a changed design: drive
  `observe_forward` with one slow sample followed by many fast ones and assert
  the cap recovers. It contradicts today's design.
- **Origin:** found by the production dispatch review (2026-12-08, `main` at
  `cbc06bf3`); the bench runner (`docs/internals/dispatch.md`) does not change
  it.

In August one 1633-dispatch depth fill of Qwen3.6-27B at d4096 took about 1.01 s
and armed the splitter for the timed forwards after it, in 3 of 3 processes;
Qwen3-30B-A3B and gemma-3-12b armed it on their longest prefills. The splitter
then judged wall time; since `2908e528` it judges GPU time, so whether it still
arms is not known. Measure first: the same cells, reading `submit_cap` from
`infr bench --json`, and the cost against `INFR_SUBMIT_DISPATCHES=0`, which was
never measured. Options: (a) leave it; (b) leave the untimed depth fill out of
`observe_forward`, which changes the watchdog's protection on an iGPU
(`docs/backends/igpu.md`); (c) raise `SUBMIT_DANGER_NS`; (d) require two
samples, or let the cap recover.

Recommendation (not an answer): keep it, and measure two samples.
