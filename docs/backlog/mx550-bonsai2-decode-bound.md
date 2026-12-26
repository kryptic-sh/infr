# Bonsai-2 Q2_0's `gpu-ub32` decode is past its old row on three cards

2026-12-09.

**Tag:** vulkan · accuracy · tolerance · **Blocked on:** a run on the MX550, and
the switch of the MX550 and the RX 7900 XTX

`gpu_seam_tolerance_bonsai2` (`Ternary-Bonsai-2-2B-Q2_0.gguf`, prism-ml) is past
its `TABLE` row in one cell, `gpu-ub32` prompt 2 decode, on both cards, and
passes the emulated check there on both. The MX550's figures are in
`docs/testing/gpu-tolerance.md`, "office-infr: the candidate cards'
default-tuning audit"; on the RX 7900 XTX (RADV, Mesa 26.3.2, `d74f845f`, which
is not on `main`: its landed form is `02f1d7cce`) KL is 8.3623e-3 at position
183, and 3.5490e-3 against the emulated reference, bound 1.0000e-2. The row was
set under AMD's Windows driver only; it is not widened, and
`nvidia-mx550-mmv-q2-warp` stays (owner, 2026-12-22).

On the Arc A750 (Mesa ANV 26.3.3, `gpu` config, the discrete gemm rows), the
same gate's `gpu` prompt 2 Int8 decode cell (this item's cell is `gpu-ub32`)
failed on `33035fed` (release `gpu_tolerance` binary of `0e2bf516`, a commit on
the contributor's fork, not in this repo, based on `33035fed`): `kl_max`
1.1091e-2 over 5.9e-3, mean 4.0159e-4 over 3.4e-4, top-k cosine 0.996275 under
0.9964; it passes on `2da866610` (release `gpu_tolerance` binary of `16590e76d`,
a commit on the contributor's fork, not in this repo, based on `2da866610`),
with and without the rows, all printed figures equal: `kl_max` 6.3018e-4, mean
9.9916e-5, cosine 0.999356 (closest figure 66.4%, KvQ8 decode). `54af6cea` lies
between them, not isolated on this test. A new run on the MX550 and the RX 7900
XTX may be worth it before the switch.

The `gpu-ub32` prompt 2 decode cell also fails on the Raphael iGPU under AMD's
Windows driver (26.12.1, the build that landed as `1713e80d6`): KL `1.1644e-2`
at pos 183 over `5.9e-3`, mean `4.6488e-4` over `3.4e-4`, top-k cosine 0.995990
under 0.9964, with 22 of 22 top-1 agreeing. Against the emulated reference it
passes (KL `5.8203e-3` of `1.0e-2`).

Left:

- MX550: the row stops binding when the card is switched. Owed is the test green
  on the card then.
- RX 7900 XTX: the test stays red until that card is switched
  ([`shadow-gate-switch-over`](shadow-gate-switch-over.md)).
