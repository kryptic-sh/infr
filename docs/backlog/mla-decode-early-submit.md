# GLM's shallow decode is faster with a dispatch cap than at the defaults

2026-12-27.

**Tag:** vulkan · decode · latent attention

GLM-4.7-Flash `Q2_K` on an RX 9060 XT (RADV, Mesa 26.3.1) decodes at 59.3 to
59.4 t/s with a cap of 64 dispatches a submit (now `submit.initial_dispatches`)
and at 54.6 to 57.0 t/s without one (`infr bench -p 0 -n 64 -d 0`, last of 6
reps, two runs each on two builds, alternated, under `gatr perf`). At 4096 keys
the two are about equal (5.03 to 5.04 against 5.01 to 5.02 t/s), but that says
little: a prefill that long arms the cap by itself, so neither run was uncapped.

The replay refuses `Op::Mla`, so every step is recorded anew. A guess, not
checked: with several submits the GPU starts on the first while the host still
records the rest.

Since then a resident forward that is not replayed submits its open segment once
at `submit.early_dispatches` (64); the figures above predate it, and GLM has not
been measured with it.

What it would take: that measurement; if a cap still wins, a stage profile
(`INFR_PROF_STAGES=1`, which turns the early submit off) and caps of 16, 32, 64
and 128, then either a lower early count or a replay for latent attention. Try
another model without a replay too.
