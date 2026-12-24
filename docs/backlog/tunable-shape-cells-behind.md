# The XTX and Raphael cells still behind llama.cpp, the owed reruns, and `attn_flash_reg.force_br64`

2026-12-05.

**Owed (from the 2026-12-06 Windows → Linux handoff):**

1. The biggest-gap-first targets on the XTX and the Raphael iGPU. The cells at
   or below -10% against llama.cpp are in the summary tables of
   `docs/perf/devices/rx7900xtx-radv.md` and
   `docs/perf/devices/raphael-radv-ddr5-6000-64gb.md`, each with both tools' t/s
   and the ratio, so the order, worst first, is derivable from the ratios. The
   2026-12-12 list this item carried is in `docs/backlog.md` at `c9230ca6`.

   A near-threshold target, just outside it: the XTX's Qwen3-8B `Q6_K` context
   load, `pp16k@d0` 0.95 and `pp32k@d0` 0.91 (-9%; run 2 on
   `docs/perf/devices/rx7900xtx-radv.md`).

   The 2026-12-06 list's other targets (Raphael `Qwen3-30B-A3B` `-41%` to
   `-23%`; Raphael `Bonsai-1.7B Q2_0` `pp2@8k`/`pp8@8k`/`tg`, testing `706a435c`
   there) are not in the 2026-12-12 sweep and were not re-measured.

**Still owed from the 2026-12-12 sweep** (the 2026-12-12 raw files and commands
are in `docs/perf/devices/rx7900xtx-radv.md`'s `Runs` list, and in
`docs/perf/devices/raphael-radv-ddr5-6000-64gb.md` at `d05d32ad`):

- The Raphael iGPU runs for `Qwen3-1.7B` (`pp2`–`pp16@d0` and depth),
  `Qwen3-8B`, `Qwen3-30B-A3B`, and the remaining `Qwen3-0.6B` depth cells (the
  2026-12-17 clean-load ABBA sweep at `d05d32ad`,
  `docs/perf/devices/raphael-radv-ddr5-6000-64gb.md` Run 1, covered `Qwen3-0.6B`
  shallow + `pp512@d16k`/`tg128@d16k` and `Qwen3-1.7B` shallow). Run the 0.6B
  deep cells at 16k only, with `-r 1`: a 32k run is reported to have timed out
  on the iGPU (that report is not in the raw files).
- The XTX `Qwen3-0.6B` `pg8192,512@d16k` cell (Run 3 in
  `docs/perf/devices/rx7900xtx-radv.md`), rerun at a 1-minute load below 1: the
  recorded run started at load 9.95.

**Moved out (2026-12-06):** `attn_decode.{dsw, wg}`, `deltanet_seq.ncol` and
`rmsnorm_add.wide` each need a new kernel build, not a shape exposure, and are
in [`kernel-shapes-needing-builds`](kernel-shapes-needing-builds.md).

**Not exposed:**

- **`attn_flash_reg.force_br64`** — not exposed (2026-12-06): the register-O
  flash prefill (`Recorder::attention_prefill_flash_reg`, tile picked by
  `flash_reg_br`) has no production caller; only the recorder's GPU tests run
  it. A tuning parameter there would change nothing a user runs. Expose it in
  the same change that routes a production prefill to `attn_flash_reg`.
