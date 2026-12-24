# The GPU idles between chains of decode steps

2026-11-08.

`RecordedCmd::replay_n` submits a chain and waits for it. The runner then reads
the ids, runs the callbacks and uploads before the next submit. The sampled id
and position are already on the device, so the next chain does not need that.
Estimated 100 to 300 us per chain, 1 to 3% of decode; not measured.

Lead: submit chain k+1 before draining chain k, and accept an overshoot of one
chain at a stop. Not free: sliding-window and qwen35 sessions track what an
overshoot wrote (`written_end`, the state snapshot at the prefill boundary), so
rows past the stop are not simply ignored there. The submit splitter, abort
polling and the shared GPU turn also assume one chain at a time. Measure first
with `INFR_PROF_STAGES=1` on a 0.6B model, `tg128`.
