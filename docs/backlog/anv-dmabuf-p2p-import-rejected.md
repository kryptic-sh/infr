# Two Arc A770s share memory through system RAM, not directly

2026-12-30, cut down 2027-01-02.

On 2x Arc A770 (Linux 6.18 `xe`, Mesa 26.2.4 ANV) the import of another card's
VRAM as a dma-buf fails: `p2p_import` tries every allowed memory type
(`[0, 1, 2]`, `allowed=0x7`) and ANV answers `ERROR_INVALID_EXTERNAL_HANDLE` to
each (#219, `994ec6e`). Since `752a39786` infr then shares a dma-buf in system
memory, with no copy by the CPU, and #219's reporter confirmed that it works
there (`84be4fb5`, 2026-12-31): tensor parallel on Qwen3-1.7B `pp512` went from
524.7 to 1,547.1 t/s. Only if that fails too does the host copy.

- **Why direct sharing fails is not settled.** The `xe` driver allows it only
  where the two cards can reach each other over PCIe (`pci_p2pdma_distance`),
  which this board may not offer; that was read, not shown. Try again on a newer
  Mesa or kernel, or on a board with both cards behind one switch.
- **The refusal is tried and logged again each time** (read in the code, and
  reported on #219): once per handoff in `pipeline.rs` and once per wire size in
  `tp_allreduce.rs`. `P2pLatch` turns sharing off for a session only when both
  ways fail; it should also remember that direct sharing was refused.
