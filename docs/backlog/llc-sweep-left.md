# What the `device.llc_bytes` sizing leaves

2026-12-02.

**Kind:** measurements owed by other machines, and coverage gaps of the sweep
(`crates/infr-vulkan/src/llc.rs`; its figures are in `docs/kernel-tuning.md`,
`device.llc_bytes`).

- **Sweep runs owed, with the rows bypassed:** the RX 9060 XT under RADV (the
  Linux 9060 XT box) and under the AMD Windows driver (the Windows 9060 XT box),
  the knee against the published 32 MiB. Run `llc::tests::llc_sweep`
  (`INFR_DEV=VulkanN cargo test -p infr-vulkan --release --lib llc::tests::llc_sweep -- --ignored --nocapture`),
  which bypasses every row giving the figure and turns the store off, so it
  always measures. Its rows are the published figure only.
- **No forcing switch.** Measuring again means deleting the kept file
  (`vk-llc-<vendor>-<device>-<name-hash>.bin` in the infr cache directory);
  there is no `INFR_TUNE`-style switch to force a sweep.
- **Sweeps that keep nothing** (refused for memory that is not device-local, cut
  short of the fixed limits by free memory, or no knee; `Sweep::to_keep`) repeat
  in every later process. Not seen on the devices measured so far (XTX, Raphael,
  Xe1 ANV, and MX550 after `FIXED_HEAP_SHARE = 5` all show clear knees and reach
  `full = true`); an unmeasured device that never shows a knee would pay the
  sweep in every such process.
- **`infr tune check` and `infr multi` repeat the file-level warning.** The
  listing warns once for the whole listing, but `infr tune check` opens a
  backend (which warns) and then lists devices (which warns again), so a
  conflicting tuning-file row prints twice; `infr multi` prints it once plus
  once per hosted model. Process-wide once needs `check_file` lifted to the
  listing command and dropped from `enumerate_devices`; not done.
- **The warning-count fix has no test.** Nothing in the suite observes it: the
  workspace has no tracing capture (`tracing_subscriber` is only installed in
  the CLI), so a later change could reintroduce a per-device warning with every
  test still green. Stated as unverified rather than covered.
