# The XTX and Raphael cells still behind llama.cpp, and the owed reruns

2026-12-05.

**Owed (from the 2026-12-06 Windows → Linux handoff):** the biggest-gap-first
targets on the XTX and the Raphael iGPU. The cells at or below -10% against
llama.cpp are in the summary tables of `docs/perf/devices/rx7900xtx-radv.md` and
`docs/perf/devices/raphael-radv-ddr5-6000-64gb.md`, each with both tools' t/s
and the ratio, so the order, worst first, is derivable from the ratios. The
2026-12-06 list's other targets (Raphael `Qwen3-30B-A3B` `-41%` to `-23%`;
Raphael `Bonsai-1.7B Q2_0` `pp2@8k`/`pp8@8k`/`tg`, testing `706a435c` there)
have not been re-measured.

**Owed reruns:**

- The Raphael iGPU: `Qwen3-8B`, `Qwen3-30B-A3B`, ERNIE-4.5-0.3B's 16k and 32k
  cells, and those of `Qwen3-0.6B` and `Qwen3-1.7B` other than 0.6B's
  `pp512@d16k` / `tg128@d16k` (its page's `Runs` say what was measured). Run the
  0.6B deep cells at 16k only, with `-r 1`: a 32k run is reported to have timed
  out on the iGPU (that report is not in the raw files).
- The XTX `Qwen3-0.6B` `pg8192,512@d16k` cell (Run 3 in
  `docs/perf/devices/rx7900xtx-radv.md`), rerun at a 1-minute load below 1: the
  recorded run started at load 9.95.

- **AMD iGPU (Raphael, RADV) prefill-at-depth checks (2026-11-10):**
  - Profile `pp512` at 16k and 32k (`Qwen3-0.6B` `Q4_K_M` read 61 vs 79 t/s at
    `pp512@d16k` and 64 vs 92 t/s at `pp4@d4k` on RADV without coopmat) and
    re-audit how much room the unified-memory placement (`4771cda`) leaves;
    never let a timeout kill `infr` mid-submit (`docs/backends/igpu.md`).
  - Measure a prefill chunk above 128 rows on 2 CUs (`submit.ubatch_rows`:
    `integrated_ubatch_rows` says GPU time is nearly flat in row count and
    splitting the submit is the watchdog fix, so 128 probably costs throughput).
  - Re-check whether the default context still falls to `MIN_SESSION_CTX` on
    models that have room (seen in the 2026-11-10 survey, not re-checked since).

Shape parameters that need a new kernel build are in
[`kernel-shapes-needing-builds`](kernel-shapes-needing-builds.md).

The Raphael's short turns at 4k are planned in
[scalar-flash-attention](../plan/scalar-flash-attention.md).
