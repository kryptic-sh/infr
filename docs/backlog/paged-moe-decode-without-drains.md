# Paged MoE decode: no queue drain per layer, and replay

2026-11-14.

When every expert fits, the pager is dropped and decode replays. While a pager
stays, two costs are left (RX 7900 XTX, `docs/internals/disk-streaming.md`):

- **A drain per layer that is not wholly resident**, about 37 µs each, because
  the host must read the router's ids to know they hit. Option: the GPU resolves
  slots from a live device LUT with a miss flag per layer, checked after the
  forward, and the token is run again from the first missed layer. The redo must
  leave the KV cache as a clean run would. The LUT exists only for tests
  (`GpuPager`).
- **Re-recording each token when nothing moved**, 3 to 5% (176.8 and 177.9
  against 186.4 and 184.4 t/s). Needs a residency epoch on `MoePagerSession`
  like `DensePagerSession::placement_epoch`; the group touches must still run
  each token. Check first how often a session stays paged with all layers
  resident now that `retire_pager` exists: this may be worth nothing.
