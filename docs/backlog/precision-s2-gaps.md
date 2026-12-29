# What the precision report's checks leave unchecked

2026-12-06.

**Kind:** coverage gaps, recorded so
[tolerance-by-data-type](../plan/tolerance-by-data-type.md) S5 picks them up.

- **The buffer check sees only the roundings a reader must name**
  (`Precision::accepts`, `Precision::needs`): int8 codes and their quantizer,
  FP8 activations and weights, f16-cast activations, f16 probabilities, a
  dequantized KV scratch. Nothing checks a kernel's declared Q rounding (an
  attention dispatch binds Q, K and V, and the log cannot tell which binding is
  Q), its `Weight` staging, its accumulator, or what it rounds inside itself (S
  and P in a flash kernel). S5's kernel → descriptor table and per-kernel
  near-ulp tests are what can.
- **Buffers match by handle and bound offset.** A reader that binds a writer's
  buffer at another offset would read as having no producer; none did on the
  runs below. An entry is dropped when its buffer is freed, the host uploads or
  fills it, or a buffer copy (`copy_buffer`, `copy_kv_prefix`) writes it; a copy
  drops the entry rather than carrying the source's rounding over, so a reader
  of a copied buffer reads as having no producer. `upload_staged_ring` forgets
  nothing itself: `upload` forgets before calling it, and its only other caller
  is the `uma_probe` test.
- **An f16 rounding inside an attention kernel is checked from source, not at
  run time.** `every_f16_rounding_kv_read_is_declared` (`infr-vulkan`
  `precision` tests) finds the shaders that round a decoded KV cache to f16
  (`mlround(`, or `-DDEQUANT` with an f16 store) and requires every
  `self.math(..)` mark in the recorder methods building them to take K and V
  from `kv_inline` (a call, or a name whose only appearance besides the marks is
  one line binding it to a `kv_inline` call outright,
  `let <name> = om::kv_inline(..`: any other line naming it, a read included,
  refuses it) or `KvRead::F16Inline`; a mark rustfmt splits over lines is
  refused. It is a text scan: it catches an honest mistake in idiomatic code (a
  wrong constant, a wrong `KvRead`, a rebinding), not code written to get past
  it; a method that calls `kv_inline` with `None` for a dequant build, for one,
  passes it. Cross-checking each dispatch's declared KV read against the kernel
  actually bound, at run time, is
  [tolerance-by-data-type](../plan/tolerance-by-data-type.md) S5's job.
- **The per-forward emulation has run on the RX 7900 XTX (Mesa RADV), and on the
  Raphael iGPU and the RX 9060 XT (Mesa RADV and the AMD Windows driver) only.**
  How it works: `docs/testing/gpu-tolerance/precision-and-op-tap.md`, "The
  precision report". Gate runs on the RX 9060 XT have pruned its `ub32`
  tail-conflict entries under Mesa RADV (Qwen3-1.7B, ERNIE, LFM3 Q4_K_M, Qwen3.5
  and Bonsai-2) and under the AMD Windows driver (ERNIE, LFM3 Q4_K_M, Qwen3 and
  Qwen3.5), exl3 apart (2026-12-24, `main` at `70cb7b8e`). On the Raphael iGPU
  under the AMD Windows driver, the `rdna2-win` tail-conflict entries of ERNIE,
  LFM3 Q4 and Qwen3-0.6B are pruned (`dbc3dd9a1`), and Qwen3.5's (2026-12-28).
  RDNA3 RADV's exl3 entry is pruned too (`dbc3dd9a1`, RX 7900 XTX), and the
  RDNA4 AMD Windows one (`11c083cd8`, RX 9060 XT). Owed on RDNA4 RADV: an `exl3`
  run as a check of the emulation, with no RDNA4 RADV tail-conflict entry to
  prune. Owed on every other device class with such entries: a gate run that
  scores the cells its `*-gpu-ub32-tail-conflict*` and
  `*-gpu-float-ub32-tail-conflict*` entries excuse (all `NotEmulated`
  "conflicted op") and prunes the entries it reports stale, unless a count
  mismatch or a conflict within one forward shows up instead.
  `gpu_emulated_reference` (Qwen3-0.6B) checks that the ub32 report has no
  conflict and keeps prefill ops by forward, that its emulated run completes,
  and that flipping a Linear's activations in the last chunk's entry alone moves
  the emulated output. A decode op whose recordings differ (a replay re-recorded
  at another ladder band) is emulated in each replayed forward from the last
  recorded forward before it; no GPU run has exercised that.
  - **Coverage gap:** the Qwen3 tail-conflict entries are kept per device class,
    so these coopmat runs get none: a run with no driver id, a driver other than
    AMDVLK, NVIDIA, NVK, ANV and Intel Windows (RADV, AMD Windows, MoltenVK,
    Turnip, Qualcomm, ARM, Samsung, Venus, Dozen). On RADV and AMD Windows the
    entries were removed as stale; on AMD Windows they named every AMD card with
    coopmat, and only the RX 9060 XT was run, so an RDNA3 card there is neither
    excused nor checked. Where those cells still conflict, the default
    `GateMode::TableWithShadow` logs an advisory `UNEXPECTED` line;
    `GateMode::Emulated` (taken under opt-in YaRN) fails the verdict.
    `the_qwen3_tail_conflict_entries_cover_their_classes` pins the gap.
- **What ran with the checks**, all on the RX 7900 XTX (AMD Windows driver): the
  three precision gate tests (Qwen3-0.6B shipped and Float, gemma-3-1b Float,
  FloatNoCoopmat and `gemv.kq_fma`), `measure_precision` over every
  configuration the gate runs on Qwen3-0.6B and gemma-3-1b (KvQ8 included), and
  the synthetic routed-expert FFN on the batched int8 path (outlier quantizer on
  and off) and the small-m path; no dispatch was inconsistent. After the review
  fixes: the dequant-in-flash prefill with a Q4_0 K and V (`attn_flash.dequant`
  on, a probe over the precision runs on Qwen3-0.6B) built
  `attn_flash_warp_deq_q4_0_bm32` and declared it `F16Inline`, with no dispatch
  inconsistent; `infr tune check --json` with that KV and tuning showed no
  inconsistent dispatch in any configuration. **Not run:** the Raphael iGPU, the
  paged expert path (`execute_paged_moe`, whose parts are set but never
  exercised with the log on), the FP8 and bf16 cooperative-matrix GEMMs, the
  attention paths over the mainline and turbo KV formats, MLA, and a real
  routed-expert model (none is in the gate's model list).
