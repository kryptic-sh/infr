# Vulkan kernel tuning

The tuning parameters of the Vulkan kernels: how they are named, where their
values come from, and how to set them. The rest of the configuration (layers,
file format, `--set`, the other sections) is in [`config.md`](config.md).

Every hardware-shaped number a Vulkan kernel choice depends on — a split count,
a size threshold, rows per workgroup, a pinned subgroup width — is a **tuning
parameter**, named `family.param` (and `family.param@qualifier` where it varies
by quant format, e.g. `mmv_mw.decode_int8@q4_k`).

## Area docs

Every registered parameter lives in one of the focused area docs below:

| Area                                                                             | Families covered                                                                                                                                                               | What it covers                                                                                                                                                                     |
| -------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| [`kernel-tuning/gemv.md`](kernel-tuning/gemv.md)                                 | `gemv.*`, `gemv_kq_fma.*`, `gemv_f32.*`, `gemv_rm.*`, `gemv_sg.*`, `gemv_id_sg.*`, `mmv_mw.*`, `mmv_mrow.*`, `mmv_decode.*`, `rmsnorm.*`, `quant_q8.*`                         | Decode and small-batch multi-row GEMVs, `params.glsl` subgroup conversion, RMSNorm, and int8 activation quantization                                                               |
| [`kernel-tuning/gemm.md`](kernel-tuning/gemm.md)                                 | `gemm.*`, `gemm_warp.*`, `gemm_kq_fma.*`, `gemm_proj.*`, `gemm_i8cm_kq.*`, `gemm_bf16cm.*`, `gemm_f8cm.*`, `split_k.*`                                                         | Cooperative-matrix, non-coopmat MMQ/dp4a, and fp32 K-quant prefill GEMMs and split-K policies                                                                                      |
| [`kernel-tuning/moe.md`](kernel-tuning/moe.md)                                   | `moe.*`, `moe_mmq.*`                                                                                                                                                           | MoE small-batch cutoff, int8 expert GEMMs, cooperative vector, paged decode handoff, and expert tile geometry                                                                      |
| [`kernel-tuning/attention.md`](kernel-tuning/attention.md)                       | `attn_flash.*`, `attn_pv.*`, `attn_nonfa.*`, `attn_canvas.*`, `attn_nc_fa.*`, `attn_split.*`, `attn_decode.*`, `attn_mrows.*`, `mla.*`, `kv.*`, `deltanet.*`, `deltanet_seq.*` | Flash prefill, non-flash coopmat prefill, non-coopmat flash, canvas split-K, decode split-K, rows-batched attention, MLA, inline KV decode, and DeltaNet                           |
| [`kernel-tuning/exl3.md`](kernel-tuning/exl3.md)                                 | `exl3.*`, `exl3_dequant.*`, `exl3_mmv.*`                                                                                                                                       | EXL3 native trellis dequantization, prefill GEMM, Hadamard rotation folding, and decode GEMV                                                                                       |
| [`kernel-tuning/device-memory-submit.md`](kernel-tuning/device-memory-submit.md) | `device.*`, `linear.*`, `queue.*`, `memory.*`, `logits.*`, `submit.*`                                                                                                          | Subgroup preference, last-level cache sweep, linear activation lineup, queue family selection, VRAM budgets/reserves/pools/arenas, decode logits placement, and submit/work bounds |

## Inspecting and checking tuning

`infr tune list` names every parameter, with its range, its default rule and its
value on your device; `infr tune show` prints the device, its memory budget
(including any configured `INFR_MAX_VRAM` / `kernels.vulkan.max_vram` alongside
the device's real total), the key the table matched it by, the matched table
rows, and each value with the level it came from:

```
$ infr tune show --dev Vulkan0
device:  AMD Radeon RX 7900 XTX (AmdRdna3, AMD_PROPRIETARY)
memory:  23.40 GiB available / 24.00 GiB total
match:   vendor=amd arch=AmdRdna3 driver=AMD_PROPRIETARY integrated=false device_id=0x744c cu=96 subgroup=32-64 driver_version=0x800161
hash:    2eafd209
rows:
  amd-proprietary-split-k [class row, maintainer] sets split_k.scale_by_cu
  amd-proprietary-i8cm-kq [class row, maintainer] sets gemm_i8cm_kq.enabled
  amd-proprietary-rx7900xtx-llc [device row, maintainer] sets device.llc_bytes

device.sg_pref               32         default
device.llc_bytes             100663296  device row amd-proprietary-rx7900xtx-llc
...
```

`--json` prints the same as a document (with a `"memory"` object carrying
`total_bytes`, `available_bytes`, `device_total_bytes`, `limit_bytes`, `live`
and `unified`, matching `GET /status`). The `hash` is also in the device banner
(`tune:` followed by the same 8 hex digits — `tune:2eafd209` for this sample),
so a log says whether two runs tuned alike. It covers every value the facts, the
rows and the settings decide, and leaves out a measured figure at its default
(`device.llc_bytes`, see
[`device-memory-submit.md`](kernel-tuning/device-memory-submit.md)), so the same
card, driver and settings hash alike however a measurement came out.

`infr tune check <model>` says whether the device, with the values in effect, is
still within tolerance of the CPU reference on that model: run it after forcing
a parameter (`INFR_TUNE=…` or `--set kernels.vulkan.tune.…` on the same command
line), after a driver update, or on hardware no table row was written for. It
needs a model that has rows in the tolerance table, exits 0 within tolerance and
3 outside it, and takes `--dev` and `--json` like `show`
([`testing/gpu-tolerance.md`](testing/gpu-tolerance.md), "The command"). It is
the first of the three accuracy gates a changed default has to pass, not all of
them ([engineering rules](contributing/engineering-rules.md#what-to-work-on)).

`infr tune check` has no measuring mode: a model with no row is an error.
Printing distances with no verdict (`--measure`) was left out, since without a
row there is no class to pick the runs by and no near-tie margin to score top-1
at, so it would be `measure_gpu_tolerance` rebuilt in the command (every
configuration, margins at 0, the three-way comparison) rather than a flag. Worth
doing when someone without a checkout has to set a row.

`infr tune audit` audits the built-in Vulkan tuning table (`table.toml`) offline
against the built-in device fixtures without opening a GPU. It warns on
redundant row entries that already equal the resolved value without the entry,
and lists non-default `(param, value)` pairs set by two or more rows (marking
cross-tier integrated + discrete spans) whose generic default should be reviewed
for promotion.

### Experimental kernels (`exp_*`)

An experimental kernel may land even if it fails its accuracy checks. Its kernel
names and the tuning value that selects it start with `exp_`; a bool parameter
whose only effect is an experimental kernel is itself named `exp_…`. It is off
by default, no `table.toml` row may select it (the test
`no_builtin_row_selects_an_experimental_kernel` fails on a row that sets a value
or a parameter starting with `exp_`, and
`no_parameter_resolves_to_an_experimental_kernel_on_any_device` fails on a
fixture device whose resolved report shows an `exp_` value, such as a flipped
family default, or an `exp_` parameter that is not at its default or is on), its
parameter docs say it is experimental, what it fails, by how much and on which
devices, and a backlog entry names the planned work.

## Resolution and overrides

Each value is resolved once, when the backend is created, from these levels —
the last one that sets a parameter wins, per parameter:

1. the **generic default**, derived from the device's facts;
2. **class rows** of the built-in table
   (`crates/infr-vulkan/src/tuning/table.toml`) — a vendor plus an architecture,
   driver, integrated flag, subgroup range or compute-unit range;
3. **device rows** of that table (PCI device ids, or a name);
4. your **tuning file**, `kernels.vulkan.tuning.file` / `INFR_TUNE_FILE`: rows
   in the same schema (device rows beat class rows, as in the built-in table),
   so a row can be tried without rebuilding;
5. the **config file**, `[kernels.vulkan.tune]`;
6. the **environment**, `INFR_TUNE="family.param=value,…"`;
7. the **command line**, `--set kernels.vulkan.tune.family.param=value`.

```toml
[kernels.vulkan.tune]
"gemv_sg.rows" = 4
"mmv_mw.decode_int8@q4_k" = false

[kernels.vulkan.tuning]
rows = false              # INFR_TUNE_ROWS=0: generic defaults only, no table rows
disable = ["amd-proprietary-split-k"]   # INFR_TUNE_DISABLE: drop rows by id
```

A value you set that is not a parameter, is out of range, or targets a `fixed`
parameter (one that must equal a literal compiled into a shader) refuses the
device with an error naming where it came from. A range is what the code after
it can hold: the attention prefill split counts stop at
`ATTN_PREFILL_MAX_SPLITS` (`8`) because the default partials scratch holds that
many (`attn_flash.fold_max_splits` is the exception: it sizes the scratch for
the count resolved, and takes 2 to 64), and `gemv.variant` takes only the names
that have a build (`infr tune list` prints them). A built-in row value that
fails validation is dropped with a warning instead, so a bad row cannot brick a
device. Within one level a qualified setting (`@q4_k`) beats an unqualified one.
A tuning-file row whose `driver`, `arch` or `vendor` is not a known name is an
error (a typo would otherwise match nothing); `name` is a free substring and
cannot be checked.

**`rows = false` means generic defaults only, everywhere.** It drops every
built-in row, including the two the AMD proprietary driver's GEMM choices come
from: on that driver it turns off the int8 cooperative-matrix K-quant
(`Q2_K`–`Q6_K`) / `Q2_0` / `PQ2_0` / `IQ4_NL` / `IQ4_XS` / legacy (`Q8_0`,
`Q4_0`, `Q4_1`) prefill GEMM and the compute-unit-scaled split-K window, so
prefill takes the f16 coopmat GEMM — about a third slower pp512 on the RX 7900
XTX (11.9k against 7.5k t/s on Qwen3-1.7B Q4_K_M when that GEMM landed). On an
integrated Intel Xe1 GPU (Xe-LP and Xe-LPG) under ANV it puts the non-coopmat
prefill GEMMs back on one int8 code, which fails gemma-3's tolerance rows there,
and the K-quant ones back on the dp4a tile, which ran pp512 about 3.8x slower
there on Qwen3-1.7B Q4_K_M. `infr tune show` says `rows: off` when it is set. To
drop just one row, use `disable` with its id.

**`tuning.file` paths.** A relative path in a config file is relative to that
config file's folder; from `INFR_TUNE_FILE` or `--set` it is relative to the
working directory.

**What the device can use wins over what was asked.** A `device.sg_pref` of 16
on a device that cannot pin a 16-wide subgroup runs at 32, as it always has;
`infr tune show` reports 32 with the reason, and the banner hash is of 32.
`gemv_sg.width` does not fall back: a width the device cannot pin is refused
([`kernel-tuning/gemv.md`](kernel-tuning/gemv.md)).

### Capability masks vs. tuning parameters

The packed int8 dot is a **config capability mask**, not a tuning parameter:
`kernels.vulkan.i8_dot` (`INFR_I8_DOT`), like `kernels.vulkan.coopmat` and
`kernels.vulkan.f16`. `caps.i8_dot` requires hardware-accelerated 4x8 signed
packed int8 dot (`integerDotProduct4x8BitPackedSignedAccelerated`), so
software-emulated integer dot paths are treated as unavailable (`i8dot:n` in the
banner). Off, the probe leaves the integer dot feature off the device (and the
`VK_KHR_shader_integer_dot_product` extension too, where the driver lists it: on
Vulkan 1.3 or later the feature is core and the extension string is not needed),
so the backend runs what a device without the dot runs; the banner shows
`i8dot:y(off)` there. Turning one int8 route off without simulating a device is
each route's own parameter: `gemm.mmq` ([`gemm.md`](kernel-tuning/gemm.md)),
`mmv_mrow.enabled`, `mmv_decode.enabled`, `mmv_mw.decode_int8@dtype`
([`gemv.md`](kernel-tuning/gemv.md)), and `moe.int8_experts`
([`moe.md`](kernel-tuning/moe.md)).

## Ladder values

A tuning parameter may take a **ladder**: steps chosen by how far a measured
axis has grown. The value is `value@threshold;value@threshold;…`, e.g.
`1@0;2@1;4@4` — the value in force once the axis has reached the threshold times
the parameter's unit. The first threshold is 0 (below every later one),
thresholds ascend, and a threshold is a decimal with up to three places
(`2@1.5`). Steps are separated by `;`, not `,`, because the tuning lists
(`INFR_TUNE`, `--set kernels.vulkan.tune=<list>`) already split their entries on
commas; the single-value form `--set kernels.vulkan.tune.<param>=<value>` takes
its value verbatim. `auto` selects the parameter's built-in ladder; a fixed
number is one value at every size. A ladder is a string value, so it round-trips
through a table row, the tuning file, `INFR_TUNE` and `--set`, and the tuning
hash sees its canonical spelling.

For `attn_split.decode_gqa_heads` ([`attention.md`](kernel-tuning/attention.md))
the axis is the layer's K/V bytes divided by `device.llc_bytes`, so the same
ladder over another card reads:

```sh
INFR_TUNE=attn_split.decode_gqa_heads='1@0;2@0.5;4@2' \
  infr bench --dev Vulkan0 Qwen3-8B-Q6_K.gguf -p 0 -n 64 -d 32768 -r 3
```

which takes 1 while the K/V is under half a cache, 2 from half to two caches,
and 4 past two. A device row can carry its own ladder the same way
(`params = { "attn_split.decode_gqa_heads" = "1@0;2@1;4@4" }`).

The mechanism (`crates/infr-vulkan/src/tuning/ladder.rs`) is generic: a consumer
supplies the measured scalar and the unit its thresholds are counted in, so the
same value form can size a choice by cache ratio, by depth in tokens, or by a
model's size. `attn_split.decode_gqa_heads` is the first adopter;
`attn_nc_fa.gqa_heads`, `attn_split.decode_min_chunk`, prefill flash tiles, and
GEMM split-K picks can follow the same pattern. A parameter that adopts it names
its axis and unit in its `rule` and `doc`.
