# Discrete Xe1 cards other than the A750 are untimed for the seven discrete rows

2026-12-28.

**Kind:** unverified tuning · **Waits for:** a run on another discrete Xe1 card

`intel-xe1-discrete-no-dp4a-kq`, `intel-xe1-discrete-gemm-mmq-wide` and
`intel-xe1-discrete-gemm-mmq-lo` match every discrete Intel Xe1 card under Mesa
ANV, while the evidence and the `docs/perf/devices/arc-a750-anv.md` table are
from one card only, the Arc A750 (`0x56a1`). Another discrete Xe1 card, such as
an A770, A580 or A380, has not run the accuracy gates or the timing cells.

On the A750 itself, the timing covers `Q4_K_M` files (prefill for Qwen3-0.6B,
Qwen3-1.7B and gemma-3-1b-it, `pp512` alone for Qwen3-8B, and `tg64` for all
four) and Qwen3-0.6B files for `Q4_0`, `IQ4_XS` and `Q8_0`. The 16 formats not
exercised (`Q2_K`, `Q3_K`, `Q5_K`, `Q4_1`, `Q5_1`, `IQ4_NL`, `IQ2_S`, `IQ3_S`,
`MXFP4`, `NVFP4`, `Q2_0`, `PQ2_0`, `Q1_0`, `PQ1_0`, `TQ1_0`, `PTQ1_0`), other
models, and the shapes under `Not run` in `docs/perf/devices/arc-a750-anv.md`
stay untimed there.

On another discrete Xe1 card, with a release `gpu_tolerance` binary and `infr`
binary from the commit:

- Accuracy, at default tuning, which selects the rows:
  `INFR_DEV=Vulkan0 INFR_TOL_REFCACHE=on INFR_TEST_REQUIRE_MODELS=1 cargo nextest run -p infr-llama --release --locked --test gpu_tolerance --run-ignored all --test-threads 1 --no-capture -E 'test(gpu_seam_tolerance)'`
  and deep context, adding `INFR_TOL_DEPTH=8192`:
  `INFR_DEV=Vulkan0 INFR_TOL_REFCACHE=on INFR_TEST_REQUIRE_MODELS=1 INFR_TOL_DEPTH=8192 cargo test --release -p infr-llama --locked --test gpu_tolerance -- --exact gpu_deep_tolerance_qwen3 --nocapture --ignored --test-threads 1`.
  Do not set `INFR_TUNE=gemm.mmq_lo=true`: the unqualified setting also turns on
  `gemm.mmq_lo@q2_0` and `@pq2_0`, which the row keeps off.
- Speed:
  `INFR_DEV=Vulkan0 infr bench unsloth/<model>-GGUF:Q4_K_M --dev Vulkan0 -p P -n 0 -d D -r R --json`
  on Qwen3-0.6B, Qwen3-1.7B and gemma-3-1b-it for `P,D,R` = `512,0,9`,
  `2048,0,6`, `512,16384,4`, `512,32768,3` with
  `INFR_TUNE=gemm.dp4a_kq=true,gemm.mmq_wide=off,gemm.mmq_lo=false` (the
  previous defaults) against default tuning, which selects the rows, and
  `llama-bench -m <model>-Q4_K_M.gguf -dev Vulkan0 -ngl 999 -fa auto -p P -n 0 -d D -r R -o json`
  before and after; decode `-p 0 -n 64 -d D -r R` at `D,R` = `0,6`, `4096,6`,
  `16384,4`, `32768,4` at default tuning, with llama.cpp running `-p 0 -n 64`
  beside. The full arms and order are in `docs/perf/devices/arc-a750-anv.md` at
  `5c85b7d19`.

The decode row `intel-xe1-discrete-one-row-decode` (`mmv_mrow.m1_decode`)
matches the same cards and has the same gap. On another card, besides the gates
above:

- One row and several rows must still give the same bits:
  `INFR_DEV=Vulkan0 cargo test -p infr-vulkan --locked --test mmv_row1_bit_identical -- --ignored --nocapture`.
- Speed: the decode cells above with `INFR_TUNE=mmv_mrow.m1_decode=false`
  against default tuning.

Untimed for that row on the A750 itself: files other than `Q4_K_M`.

The prefill row `intel-xe1-discrete-mrow-untiled-int8` (`mmv_mrow.untiled_int8`)
has a smaller gap: with Qwen3.5-0.8B `Q4_K_M` the Arc A750 ran all of the
following, and the A770 `infr tune check` and `pp512`, `pp2048` and `tg64` at
depth 0, against `main` and not with the parameter alone. Still open on the
A770, and all of it on any other card:

- Accuracy: `gpu_seam_tolerance_qwen35`, and `gpu_deep_tolerance_qwen35` with
  `INFR_TOL_DEPTH=8192`. The log must have no `mixed Linear data types` line.
- Speed: Qwen3.5-0.8B at `P,D` = `33,0`, `512,0`, `2048,0`, `512,16384` and
  `512,32768` with `INFR_TUNE=mmv_mrow.untiled_int8=false` against default
  tuning.

The decode row `intel-xe1-discrete-decode-g4-rowsplit`
(`attn_decode.g4_rowsplit = true`, leaving `attn_split.decode_gqa_heads` at its
default `"2"`) matches the same cards and has the same gap. On another card,
besides the gates above:

- Kernel precision (must report all 36 builds with no `SKIPPED` line):
  `INFR_DEV=Vulkan0 cargo test -p infr-vulkan --lib --locked -- --ignored --nocapture attn_decode_builds_match_their_emulation`.
- Accuracy: `gpu_seam_tolerance_ernie_q4` (gqa=8) at default tuning, plus an
  `INFR_FULL_BARRIER=1` vs default greedy check
  (`--max-new 160 --temp 0 --no-think --seed 1`) at `d0` and `>= 4,096` tokens
  on `Qwen3-8B`.
- Speed: `tg64` at `d0`, `d4096` and `d16384` on `Qwen3-8B-Q4_K_M`,
  `ERNIE-4.5-0.3B-PT-Q4_K_M` and `Ternary-Bonsai-8B-Q2_0_g64`, comparing
  `INFR_TUNE=attn_decode.g4_rowsplit=false` against default tuning
  (`before, after, after, before`), confirming `attn_decode_g4_rowsplit_dynac`
  via `RUST_LOG=infr_vulkan::kernels=debug`.

The decode row `intel-xe1-discrete-decode-combine-fast`
(`attn_split.combine_fast`) matches the same cards. The Arc A770 has timed it
([the figures](../kernel-tuning/attention.md#attn_splitcombine_fast)) and
reported no accuracy gate or kernel-bound test. Still open on the A770, and on
an A580 or A380:

- The combine must stay within its bound:
  `INFR_DEV=Vulkan0 cargo test -p infr-vulkan --lib --release --locked -- --ignored --nocapture --test-threads 1 attn_combine_live_builds_match_their_emulation`.
- Accuracy: the gates above.

On an A580 or A380, its speed too: the decode cells above with
`INFR_TUNE=attn_split.combine_fast=false` against default tuning.
