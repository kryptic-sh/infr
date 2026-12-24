# Run the MX550 under NVK, Mesa's NVIDIA driver

2026-11-30.

**Kind:** test run deferred by the owner ("We can visit nvk later", 2026-11-30;
deferred again on 2026-12-01, no rush, including as a test of
[`mx550-slow-mode`](mx550-slow-mode.md)). It also needs the GPU unbound from
`nvidia-open` and bound to `nouveau`, a system change on the laptop. Worth it
mainly for correctness: NVK compiles shaders through Mesa's own compiler, not
NVIDIA's, so the tolerance harness on it is a third driver on the laptop beside
ANV and the NVIDIA driver. It also shows whether the NVIDIA driver's 21-instance
limit (why `SharedVk` exists) is NVIDIA's alone, and whether NVK lags this
process's frees the way RADV and ANV do
([`shared-instance-loose-ends`](shared-instance-loose-ends.md),
[`pooled-block-charge-left`](pooled-block-charge-left.md),
[`anv-uma-budget-guard`](anv-uma-budget-guard.md)). Speed figures from it say
little: a 2 GB laptop card, and a gap would mostly measure NVK. Not checked:
whether NVK exposes `VK_EXT_memory_budget` and the subgroup sizes infr's paths
key on for TU117, and whether it reaches full clocks; `infr devices` and
`vulkaninfo` under it come first.

The laptop can switch without a reboot (checked 2026-11-30: `vulkan-nouveau`
26.3.1 and `linux-firmware-nvidia` installed, `nvidia_drm` with no users,
nouveau only blacklisted against autoload):
`sudo modprobe -r nvidia_drm nvidia_uvm nvidia_modeset nvidia && sudo modprobe nouveau`,
and back with
`sudo modprobe -r nouveau && sudo modprobe nvidia_drm && sudo modprobe nvidia_uvm`
(a reboot also restores the NVIDIA driver). Plan: with the MX550 idle, run
`gpu_tolerance`, `infr tune check` and a short bench beside the NVIDIA driver's
figures, then switch back.
