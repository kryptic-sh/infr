# One thread per physical core is the default on Windows only

2026-09-23.

`infr_plat::cpu::physical_cores` returns `None` elsewhere, so Linux and macOS
start a thread per logical processor. On Windows the CPU backend's spin pool
roughly halved its decode speed with two workers on a core (Ryzen 9 9950X3D,
Qwen3-0.6B). The cause is not specific to Windows, but nobody has measured
another OS.

To close: `infr bench --dev cpu -p 0 -n 64 -r 5` on Linux with `-t` at the
physical and the logical count. If physical wins, give `physical_cores` a Linux
arm: unique `core_id` per `physical_package_id` under `/sys/devices/system/cpu`,
within the process's affinity mask. macOS needs the same measurement and
`sysctl hw.physicalcpu`.
