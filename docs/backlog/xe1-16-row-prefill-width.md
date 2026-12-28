# Turns of 9 to 16 rows are slower on the integrated Xe1 since v0.11.0

2026-12-28.

**Tag:** vulkan · perf · intel

`30fb72b01` pins every build of `native_mmv_mrow.comp` to `device.sg_pref` (16
on Intel). Left to itself ANV picks 8 lanes for the 16-row builds
(`INTEL_DEBUG=cs`). On Xe-LP, Qwen3-0.6B Q4_K_M `pp16@d0` read 382.7 t/s on
v0.10.0 and 296.7 at `5aa099387` (`infr bench -p 16 -n 0 -r 60`, first 20
dropped, two mirrored runs under `gatr perf`, 1-minute load 0.94). v0.11.x has
the pin; its builds were not timed.

t/s at 16 lanes (pinned) / 8 lanes, Q4_K_M:

| Model      | `pp12@d0`     | `pp16@d0`     | `pp16@d4096`  |
| ---------- | ------------- | ------------- | ------------- |
| Qwen3-0.6B | 278.0 / 357.4 | 294.8 / 388.6 | 151.3 / 173.4 |
| Qwen3-1.7B | 129.7 / 153.4 | 141.1 / 167.6 | 97.4 / 109.9  |
| gemma-3-1b | 208.3 / 237.4 | 231.4 / 268.5 | 172.2 / 193.0 |

Measured 2026-12-28, Mesa ANV 26.3.1, `5aa099387` with a throwaway patch taking
the width of the multi-row builds from the environment,
`infr bench -p N -n 0 -d D -r 36` (9 at d4096), first third dropped, two runs
per arm in mirrored order, under `gatr perf`; load not recorded. llama.cpp was
not measured.

**Keeps 16:** decode and MTP verify batches, which must give the same bits. At 8
rows 8 lanes is slower (Qwen3-0.6B `pp8@d0` 214.7 to 202.8), so only the 16-row
builds are to change.

**Fix:** a width of its own for the 16-row builds in ordinary prefill, set to 8
for integrated Xe-LP. Parked on `intel/mrow16-width` (code, tests and docs; not
reviewed, no GPU run). The discrete Arc A750 (Mesa ANV 26.3.3) shows no loss:
`pp16@d0` v0.10.0 to `5aa099387` 1.013x, at load about 12 with reps still
climbing (figures on #199).

A kernel timing on 24 December, before the pin landed, had it make the 16-row
build 20 to 29% slower on this card.
