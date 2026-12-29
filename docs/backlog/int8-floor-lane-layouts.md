# The order floor cannot cover the int8 GEMV's own valid lane layouts

2026-12-19.

**Tag:** tolerance · gate ·
[tolerance-by-data-type](../plan/tolerance-by-data-type.md) S9 · **Blocked on:**
[`emulation-reduction-orders`](emulation-reduction-orders.md); blocks
[`shadow-gate-switch-over`](shadow-gate-switch-over.md) on RDNA2/RDNA3 RADV

Since `8bef1c62` (`mmv_mw.min_elems` 2M to 0, `mmv_mrow.min_elems` 8M to 0,
`mmv_mrow.min_m` 3 to 2), two shadow cells fail on the RX 7900 XTX and the
Raphael iGPU under RADV 26.3.1 (main `55106490`, `INFR_TOL_REFCACHE=on`):

- `ernie-0.3b-q4` `gpu` and `gpu-ub32` prompt 0 decode [Int8]: kl_max 1.8416e-2
  at pos 36 over its row limit 1.7472e-2 (XTX), 1.9320e-2 (Raphael). Gone with
  `INFR_TUNE=mmv_mw.min_elems=2097152` alone.
- `gemma3-1b` `gpu` and `gpu-ub32` prompt 0 first [Int8]: kl_max 1.3625e-2 at
  pos 1 over 1.1065e-2, kl_mean 7.0127e-3 over 6.3370e-3 (XTX; Raphael 1.4158e-2
  and 7.3347e-3). Still there with only `mmv_mw` restored, gone with all three
  restored.

A third cell, not diagnosed and not tried with the old tuning: `qwen3-0.6b`
`gpu-ub32` prompt 2 decode [Int8] on Raphael (Mesa 26.3.1, `d74f845f`,
2026-12-22) has kl_max 1.4136e-2 at pos 195 over its row limit 1.3984e-2. The
emulated offset there is 5.5935e-3. That it is the same noise is an assumption.

The binding `TABLE` rows pass all three, so the defaults stay on (a kernel that
passes its binding row stays on).

**Diagnosis (XTX, main `c6d83d49`): legitimate noise, not a kernel or emulation
defect.** On RDNA3 decode and the m <= 16 rows take `native_mmv_mrow` (rows=1
for decode, the `_m16` builds for 12-row prompts); `native_mmv_mw` is not
dispatched. GPU `quant_q8` is bit-equal to `emulate::quantize`;
`int8_mmv_matches_its_emulation` and `mmv_mrow_legacy_formats` pass, as did
temporary m=12 cases. At ERNIE pos 36 the floor (8.8077e-3) is under the bound,
so the bound alone decides. The GPU sits 7.8e-3 to 2.5e-2 from the six emulated
orders, whose own spread is 8.8e-3. Three lane layouts the per-kernel harness
proves equivalent move the row alone: default 1.8416e-2,
`mmv_mrow.o4_all_widths=true` 1.9320e-2 (the Raphael figure exactly),
`mmv_mrow.o4_max_in_f=0` 1.053e-2 at pos 36 (worst then 1.7921e-2 at pos 41).
Transcribing the GPU's Linear arithmetic into the emulation did not close the
gap (ERNIE decode worst 1.46e-2, gemma3 first 1.48e-2): it comes from the ops
outside the int8 Linears (attention, norms), whose last bits flip int8 codes
downstream. **That conclusion is owed a re-check** now that both forms of the
int8 block term are known: RADV contracts it on RDNA2, RDNA3 and RDNA4
(`docs/testing/gpu-tolerance/precision-and-op-tap.md`, "The precision report"),
the form the transcription used is not recorded, and an uncontracted one did not
reproduce such a GPU.

**With the int8 Linears computed in the GPU's order**
([gpu-order-emulation](../plan/gpu-order-emulation.md) S1; figures in
`docs/testing/gpu-tolerance/precision-and-op-tap.md`, "What computing the int8
Linears in the GPU's order moved"; the figures above are from before it): the
ERNIE cell passes on the XTX, and on Raphael only because its offset grew; the
gemma3 cell fails farther out on all three cards, the RX 9060 XT included (its
int8 Linears are bit-equal along the run on the XTX,
`docs/testing/gpu-tolerance/precision-and-op-tap.md`, "The op tap"). Noise of
the other ops' measured size, amplified by the int8 quantizer, reaches the same
order of distance (the same doc, "Int8 amplification of small differences"); and
`gemma3-1b` prompt 1 decode [Int8] kl_mean on the XTX is now over its bound
(5.1350e-3 against 4.9787e-3).

**The fix (owner's call, 2026-12-20):** full GPU-order emulation, planned in
`docs/plan/gpu-order-emulation.md`
([`emulation-reduction-orders`](emulation-reduction-orders.md)), so the
reference tracks each valid lane layout (mixed, all four-output and all
two-output, as `docs/plan/gpu-order-emulation.md` pins them) and the ops outside
the int8 Linears. Until it lands these cells stay advisory `UNEXPECTED` lines.

**Also from `8bef1c62`, unconfirmed against the old tuning:** prefill on 12-row
prompts mixes the F16-operand LM-head GEMM with the int8 `_m16` builds
(`ernie-0.3b-q4`, `qwen3-0.6b`, `lfm3-q4`, `qwen35-0.8b` prompt 0 on the XTX).
