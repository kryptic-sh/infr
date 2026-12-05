# Performance results — index

One summary per device, and how to reproduce any of it. The full tables — every
model × quant, with each sweep's own provenance and caveats — live in
[`devices/`](devices/), one file per device, all with the same columns:

| column        | what it is                                                      |
| ------------- | --------------------------------------------------------------- |
| `pp512`       | 512-token prefill throughput, t/s (short prompt)                |
| `tg128`       | 128-token decode throughput, t/s (short prompt)                 |
| `tg64@d4096`  | decode at 4096 tokens of KV depth, t/s                          |
| `pp4@d4096`   | short-turn prefill at 4096 KV depth (the multi-turn shape), t/s |
| `tg64@d16384` | decode at 16384 tokens of KV depth, t/s                         |
| `tg64@d32768` | decode at 32768 tokens of KV depth, t/s                         |
| `pp4@d16384`  | short-turn prefill at 16384 KV depth, t/s                       |
| `pp4@d32768`  | short-turn prefill at 32768 KV depth, t/s                       |

A sweep carries **both ends of the context range** (AGENTS.md, "Performance
claims"): the shallow cells and the 16384 / 32768 ones, because the project
competes on coding-agent workloads where a shallow win that costs deep
throughput is a loss.

Every row carries **infr t/s, oracle t/s and the ratio** side by side: a ratio
alone cannot be compared across sweeps once the oracle build, the driver or the
tree has moved (AGENTS.md, "Performance claims").

## Devices

| device                      | driver             | file                                                         | latest sweep |
| --------------------------- | ------------------ | ------------------------------------------------------------ | ------------ |
| RX 7900 XTX (RDNA3, 24 GB)  | Mesa RADV 26.3.1   | [`devices/rx7900xtx-radv.md`](devices/rx7900xtx-radv.md)     | 2026-12-02   |
| RX 7900 XTX (RDNA3, 24 GB)  | AMD Windows driver | [`devices/rx7900xtx-amdwin.md`](devices/rx7900xtx-amdwin.md) | 2026-12-05   |
| RX 9060 XT (RDNA4, 16 GB)   | Mesa RADV          | [`devices/rx9060xt-radv.md`](devices/rx9060xt-radv.md)       | no sweep     |
| RX 9060 XT (RDNA4, 16 GB)   | AMD Windows driver | [`devices/rx9060xt-amdwin.md`](devices/rx9060xt-amdwin.md)   | no sweep     |
| Ryzen iGPU (Raphael, RDNA2) | Mesa RADV          | [`devices/raphael-radv.md`](devices/raphael-radv.md)         | no sweep     |
| Ryzen iGPU (Raphael, RDNA2) | AMD Windows driver | [`devices/raphael-amdwin.md`](devices/raphael-amdwin.md)     | 2026-12-05   |
| Intel Xe1 (RPL-U iGPU)      | Mesa ANV 26.3.1    | [`devices/xe1-anv.md`](devices/xe1-anv.md)                   | 2026-12-05   |
| NVIDIA MX550 (TU117, 2 GB)  | NVIDIA 620.73.04   | [`devices/mx550.md`](devices/mx550.md)                       | 2026-12-05   |

**Deep cells taken 2026-12-03 for all four models** (16384 and 32768). They
exposed `B-SHORT-TURN-DEPTH` — a 2–16-row turn at 32k depth at 0.27–0.58× of
llama.cpp on the dense models while a 32k context load is 1.07–1.11× ahead —
and, for the MoE, a gap at every depth and shape (0.49–0.85×, `B184`'s gap under
RADV). The split-K half of the short-turn defect was fixed the same day (chunk
ceiling raised to the kernel's stage bound): pp2/pp4/pp8 at 32k went 179/184/186
→ 270/328/317 t/s on Qwen3-0.6B and 164/178/179 → 253/301/290 on 1.7B, with the
iGPU unchanged. Rows ≥ 16 take the rows-batched tier and stay at 0.37–0.59×.

RX 7900 XTX / RADV, headline from its latest sweep (2026-12-02, llama.cpp
`89a6a470`): dense models ahead on prefill (`pp512` +7% to +48%) and short-turn
(`pp4@d4096` +29% to +42%), decode roughly level (`tg128` -8% to +3%), and the
Qwen3-30B-A3B MoE behind on every ar-shaped metric (-11% to -6%).

RX 7900 XTX / AMD Windows driver 2.0.353, headline from its 2026-12-05 sweeps
(`4c3febe3` 4-model depth sweep and `e22018c0` 10-quant `Qwen3-1.7B` sweep,
llama.cpp `5676dfbe0`): **88 wins, 1 tie, 7 losses across all 96 4-model rows**
(zero clamped rows). Dense models ahead on prefill (`pp512` +6% to +30%), decode
(`tg128` +3% to +13%, `tg256@16k`/`@32k` +28% to +86%), context loads
(`load@16k`/`@32k` +33% to +60%) and whole turns (+34% to +76%), with only
`0.6B`/`1.7B pp16@32k` (-15% / -9%) behind at depth; `Qwen3-30B-A3B` MoE wins or
ties every 16k and 32k depth cell (`load@32k` +26%, `tg256@32k` +255%, whole
turns +11% to +137%). In the `e22018c0` 10-quant `Qwen3-1.7B` sweep (`Q8_0`
through `Q2_K` plus `BF16`), **38 wins and 2 near-ties across 40 cells**: +1% to
+228% on 38 cells, with only `IQ4_XS tg128` (-6%) and `IQ4_NL pp512` (-2%)
trailing.

Ryzen 9 9950X3D iGPU (Raphael, RDNA2, 2 CU, 64 GB DDR5-6000 MT/s) / AMD Windows
driver 2.0.353, headline from its 2026-12-05 sweeps (`e22018c0` for `Qwen3-1.7B`
`Q4_K_M` + `Q8_0`, `4c3febe3` for `0.6B`/`8B`/`30B-A3B`, llama.cpp `5676dfbe0`):
dense prefill (`pp512` +2% to +50%) and decode (`tg128` +4% to +27% on
`0.6B`/`1.7B` `Q4_K_M`, `tg256@8k` +18% on `1.7B`, `tg256@16k` +4% on `0.6B`)
are ahead or level. On the `e22018c0` `Qwen3-1.7B` re-sweep, short turns flipped
positive (`pp2@d0` +93%, `pp4@d0` +103%, `pp4@d4096` +38%, `pp4@8k` +21%) and
`Q8_0` runs -1% to +26% across shallow and 4k cells; `1.7B` `pp8`/`pp16` (-27%
to -12%), `0.6B` (not yet re-swept), and `Qwen3-30B-A3B` shallow (-41% to -23%)
remain the main gaps.

Intel Xe1 (RPL-U iGPU) / Mesa ANV 26.3.1, headline from its 2026-12-05 sweeps
(`e723a3e3` for `Qwen3-0.6B`/`1.7B` and `gemma-3-1b-it` `Q4_K_M`, `dcf4d07a` for
`Ternary-Bonsai-1.7B`/`4B`/`8B`/`2.5-27B` `Q2_0_g64`, llama.cpp `d8c5a344f`):
**35 wins, 0 ties, 20 losses across all 55 Qwen3/Gemma3 rows** — every decode
cell beats `llama.cpp` across shallow (`tg128` +4% to +9%, `tg64@d4096` +3% to
+5%) and 8k–16k depth (`tg256@8k`/`@16k` +1% to +4%), every whole turn wins
(`pg2048,256@8k` +3% to +23%, `gemma-3` `@16k` +6%), and context loads win on
Qwen3 (`load@8k` +12% to +38%, `0.6B` `load@16k`/`@32k` +47% / +43%) and
`gemma-3` `load@8k` (+2%); remaining gaps are `pp512` (-33% to -18%), Qwen3
`pp2`/`pp4`/`pp8` at depth (-41% to -24%), and `gemma-3` `pp8` at depth (-46% to
-34%). On Ternary-Bonsai `Q2_0_g64`, `pp512` lags -54% to -44% across all four
models and `1.7B` `pp8@d0` (-68%) / `tg128` (-23%) trail, while `8B` (`tg128`
+10%, `tg64@d4096` +4%) and `2.5-27B` (`tg32` 2.17 vs 1.84 t/s, +18%) already
beat `llama.cpp` on decode.

NVIDIA MX550 (2 GB) / NVIDIA 620.73.04, headline from its 2026-12-05 sweeps
(`e723a3e3` for `Qwen3-0.6B` to 4k and `gemma-3-1b-it` to 16k, `dcf4d07a` for
`Ternary-Bonsai-1.7B` `Q2_0_g64` to 2k, llama.cpp `d8c5a344f`; `Qwen3-1.7B` and
`Bonsai-4B` do not fit resident in 2.24 GiB VRAM): **21 wins, 1 tie, 15 losses
across all 37 Qwen3/Gemma3 rows**, with `B-MX550-GEMMA3-16K-LOST` fixed (zero
device lost). Both `pp512` (+4% / +8%) and all cold short turns (`pp2`–`pp16@d0`
+3% to +54%) beat `llama.cpp`, and `gemma-3-1b-it` wins every decode cell (+5%
to +8% from shallow to 16k), ties/matches whole turns (`0%` / `-1%`), and leads
`load@16k` (+762%); remaining gaps are `load@4k`/`@8k` (-59% / -53% under the
dynamic submit cap), `Qwen3-0.6B` `tg128` (-15%), and deep `pp8`/`pp16` (-54% to
-10%). On `Ternary-Bonsai-1.7B` `Q2_0_g64`, `pp512` trails -13% (907 vs 1,037
t/s), `tg128` -18% (105 vs 127 t/s), and `pp8` -34% cold / -41% at 2k.

Two rules that outlived the snapshots they came from:

- **Never diff two snapshots' ratios.** The oracle build, the driver and the
  tree all move between them, so a ratio change across snapshots is not an infr
  result. Answer "did infr get faster" with an infr-vs-infr A/B on one tree.
- **`pp4@*` before `2241e60` is not comparable.** `bench_vulkan`'s untimed warm
  rep used to be a different shape from the measured one, so rep 1 paid that
  shape's one-time costs inside the window (a cold rep at 1.8–3.5× steady state,
  moving the column by up to +26%). The warm rep is now the measured shape.

## How to reproduce

The oracle is a `llama-bench` built from the checkout the docs reference for
porting (`ref/llama.cpp`, gitignored). Build it **static** so the binary runs
without an `LD_LIBRARY_PATH` shim — the distro's `llama-cpp` package on this box
is broken by a ggml version mismatch and no system binary runs at all:

```sh
cmake -S ref/llama.cpp -B ref/llama.cpp/build-vulkan \
  -DGGML_VULKAN=ON -DLLAMA_CURL=OFF -DLLAMA_BUILD_MTMD=OFF \
  -DBUILD_SHARED_LIBS=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build ref/llama.cpp/build-vulkan --target llama-bench -j "$(nproc)"
```

Then sweep every model at once (the recurring "where are we behind llama.cpp"
shape: pp512, tg128, tg@4096), or run one model through the coding-agent
scenarios (context loads and replies at 8k/16k/32k, short turns, whole turns):

```sh
infr compare --sweep --dev Vulkan0 \
  --llama-bench ref/llama.cpp/build-vulkan/bin/llama-bench <models...>

infr compare --dev Vulkan0 \
  --llama-bench ref/llama.cpp/build-vulkan/bin/llama-bench <model>
```

`infr bench`'s default workload feeds exactly what `llama-bench` feeds, so the
default numbers are directly comparable; `--workload text` is the opt-in
realistic mode and is **not** comparable with `llama-bench`. Take the device
from `infr devices` (`INFR_DEV` for the test suite), run the GPU serially, and
record the device, driver, Mesa/kernel version, oracle commit and `-r` with
every sweep — see [`benchmarking.md`](benchmarking.md) for the harness itself
and [`playbook.md`](playbook.md) for the per-kernel method.
