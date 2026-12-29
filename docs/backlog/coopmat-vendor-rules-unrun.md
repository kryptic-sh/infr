# The coopmat driver rules and the arch bucket exist now, and NONE of their non-RADV arms can be run here

2026-08-11.

**Tag:** vulkan · detection · **Blocked on:** NVIDIA / Intel / AMD-proprietary
hardware; nothing else

**What is actually verified:** only the RADV/RDNA3 arm, on this box — the banner
now prints `AmdRdna3/MESA_RADV` and every coopmat tier stayed live
(`f16cm:y i8cm:y`), i.e. the filter (`caps::coopmat_trust`, recorded in
`docs/kernel-tuning.md` after `gemm.cm8`) is a no-op here. Everything else is
unit-tested over synthetic `DeviceProbe` values only (`caps::tests`), which
proves the RULE, not the PROBE that feeds it. Since then (re-checked 2026-12-07,
and 2026-12-25) six devices off this rule's RADV arm have filled one, each a
`measured = true` fixture in `crates/infr-vulkan/src/tuning/fixtures.toml`:
`intel-rplu-igpu-anv` (arch `IntelXe1`), `mx550-nvidia` (`NvidiaPreTuring`,
since it lacks `VK_KHR_cooperative_matrix`), the AMD Windows driver's
`rx7900xtx-amdwin`, `rx9060xt-amdwin` and `raphael-igpu-amdwin`, and
`intel-arc-a750-anv` (a real DG2 on Mesa 26.3.3 ANV). The file's other NVIDIA
and Intel fixtures (`nvidia-rtx2080ti`, `intel-arc-a770-anv`) are built, not
measured. Re-check the items below against the measured ones before acting on
them.

**The specific things a machine with one of those parts should check first:**

- That `probe_device_facts` fills `wavefronts_per_simd` / `warps_per_sm` / the
  packed-dot bits on the parts the measured fixtures do not cover: an NVIDIA
  Turing or newer (`warps_per_sm`), and an AMD proprietary RDNA4
  (`rx9060xt-amdwin`'s `AmdRdna4` was recomputed from its dumped facts, not
  dumped). A silently-zero field misfiles the device as `DeviceArch::Other`,
  which on an AMD proprietary driver means coopmat REFUSED (fail-safe) but on
  Intel means the 16x16x16 tier refused too. The dumped `arch` values
  (`infr tune show --json` prints them from the live probe) already resolve for
  `rx7900xtx-amdwin` (`AmdRdna3`), `raphael-igpu-amdwin` (`AmdRdna2`),
  `intel-rplu-igpu-anv` (`IntelXe1`) and `intel-arc-a750-anv` (`IntelXe1`);
  `mx550-nvidia`'s `NvidiaPreTuring` needs no `warps_per_sm`.
- Whether the Intel `Tile8Only` verdict is the right shape for `infr` at all. It
  was chosen so the `_cm8` `native_gemm_warp` builds stay reachable on Alchemist
  (they, the float `_cm8_sg8` builds of `gemm.float_cm8` and `attn_flash_cm8`
  are the only kernels at that shape, and the only reason the opt-ins exist);
  the alternative — refusing Intel pre-Xe2 coopmat outright, as upstream does —
  would make those builds dead code on every Intel part.
- That an `AMD_PROPRIETARY` refusal is survivable: it drops the device to the
  non-coopmat ladder, which is a large prefill regression, not a failure. There
  is no force-on knob to override the deny-list; adding one
  (`INFR_COOPMAT_FORCE` next to `INFR_COOPMAT=0`, in the closed caps/refusals
  plan, not started) is the obvious escape hatch if a real device is misjudged.
