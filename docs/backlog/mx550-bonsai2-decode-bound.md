# Bonsai-2 Q2_0's `gpu-ub32` decode is past its old row on the MX550 and the RX 7900 XTX under RADV

2026-12-09.

**Tag:** vulkan · accuracy · tolerance · **Blocked on:** plan 23 S7/S9 (emulated
reference for qwen35 / DeltaNet); diagnosed

`gpu_seam_tolerance_bonsai2` (`Ternary-Bonsai-2-2B-Q2_0.gguf`, prism-ml) fails
its old row in one cell, `gpu-ub32` prompt 2 decode, on the MX550 (`Vulkan1`)
and the RX 7900 XTX under RADV (`Vulkan0`), and passes on both against the
emulated reference. The figures, the diagnosis and the owner's decision
(2026-12-22: the row is not widened, `nvidia-mx550-mmv-q2-warp` stays, and the
old row stops binding on a card once it is switched over) are in
`docs/testing/gpu-tolerance.md`, "The table". The `GatedRmsNorm` graph mismatch
that kept the emulated reference from following this model was fixed on
2026-12-19 (same doc).

**Left:** plan 23 S9, the switch of the MX550 and of the RX 7900 XTX. The test
stays red until then.
