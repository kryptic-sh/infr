# Bonsai-2 Q2_0's `gpu-ub32` decode is past its old row on the MX550 and the RX 7900 XTX under RADV

2026-12-09.

**Tag:** vulkan · accuracy · tolerance · **Blocked on:** plan 23 S7/S9 (emulated
reference for qwen35 / DeltaNet); diagnosed

`gpu_seam_tolerance_bonsai2` (`Ternary-Bonsai-2-2B-Q2_0.gguf`, prism-ml) fails
on the MX550 (Vulkan1, NVIDIA 620.85.02) in one configuration, `gpu-ub32` prompt
2 decode: KL 9.2740e-3 at position 183 against 5.9000e-3, and mean KL 3.6126e-4
against 3.4000e-4. Every other configuration and prompt passes there, and the
whole gate passes on the Xe1 (Vulkan0, Mesa ANV), as do the PQ2_0 and PTQ1_0
gates on both devices. It fails with the same figures to every digit on
`17cf6224` and on `3c7658c2` (the faster `hadamard.comp`), so it predates that
change, which is bit-identical. The rows were set from the RX 7900 XTX and the
Raphael iGPU under AMD's Windows driver only (`9dd0e102`, the comment on the
Bonsai-2-2B rows in `tolerance/table.rs`): those two AMD devices ran with
`mmv_mw.q2_warp=off` (the default on AMD), and neither NVIDIA nor `cpuprod` was
in the measured set. Command:
`INFR_DEV=Vulkan1 INFR_TOL_REFCACHE=on INFR_TEST_REQUIRE_MODELS=1 cargo nextest run -p infr-llama --release --test gpu_tolerance --run-ignored only --test-threads 1 -E 'test(=gpu_seam_tolerance_bonsai2)'`.

Recorded in `docs/testing/gpu-tolerance.md`, "The table".

The RX 7900 XTX under RADV (Mesa 26.3.2) fails in the same cell: KL 8.3623e-3 at
position 183 (`d74f845f`, 2026-12-22). Both cards pass it against the emulated
reference, bound 1.0000e-2: 4.1856e-3 on the MX550 (`9471140f`), 3.5490e-3 on
the RX 7900 XTX.

**Resolution (owner, 2026-12-22):** the old row stops binding on a card once it
is switched over (plan 23, S9). The row is not widened and
`nvidia-mx550-mmv-q2-warp` stays. Left: that slice for the MX550, and the switch
of the RX 7900 XTX. The test stays red until then.
