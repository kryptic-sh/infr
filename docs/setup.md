# Setting up infr on Linux, macOS and Windows

infr builds, tests and runs natively on Linux, macOS (Apple Silicon) and Windows
(x86_64, MSVC toolchain). This page gets a fresh machine from nothing to a green
`cargo test` and a model generating, and lists the places where the platforms
genuinely behave differently. Vulkan is the default backend on Linux and
Windows; on macOS the default backend is native Metal
([backends/metal.md](backends/metal.md)), selected explicitly with
`--dev metal`, `INFR_DEV=metal` or `[device] dev = "metal"`. Every platform has
the CPU reference backend.

What has been verified where:

- **Windows:** Windows 11 with an AMD RX 7900 XTX and the Ryzen iGPU beside it,
  on the AMD proprietary (Adrenalin) Vulkan driver.
- **Linux:** the device pages under [perf/devices/](perf/devices/) record AMD
  (Mesa RADV) and Intel (Mesa ANV) GPUs on Linux.
- **Unverified — older AMD GCN GPUs** (wave64-only, Polaris and Vega class, no
  cooperative matrix): they run the same kernels on 64-lane waves without
  coopmat, but this version has only been checked by forcing that path on RDNA;
  the fork it came from tested an earlier version on an RX 580.
- **macOS:** the `macos-15` CI runner builds the workspace and runs
  `cargo test -p infr-metal`; [backends/metal.md](backends/metal.md) records
  measurements and a test run from an M3 Pro.

CI builds, lints and unit-tests on `ubuntu-26.04`, `macos-15` and `windows-2025`
(one job per OS), and runs one end-to-end CPU generation on Windows
([testing/ci-matrix.md](testing/ci-matrix.md)); CI has no GPU, so the Vulkan
path is verified only on developer machines.

## Quick check with a Windows release

If you only want to check that infr runs on Windows x86_64, use the
[prebuilt Windows ZIP](https://github.com/kryptic-sh/infr/releases) instead of
building from source. Pick the `infr-v<version>-x86_64-pc-windows-msvc.zip`
asset for your release and download the matching
`infr-v<version>-x86_64-pc-windows-msvc.zip.sha256` beside it (the release also
carries a `SHA256SUMS` file covering every archive). From Git Bash in the
download directory, verify the ZIP before extracting it with
`sha256sum -c infr-v<version>-x86_64-pc-windows-msvc.zip.sha256`, then extract
it with `unzip infr-v<version>-x86_64-pc-windows-msvc.zip -d infr`. The prebuilt
binary links the CRT dynamically, so on a machine that has never had the VC++
2015-2022 redistributable it may fail to start until that is installed
(`VCRUNTIME140.dll`). A Vulkan-capable GPU driver is still needed for GPU
inference; Rust, the C++ build tools and the Vulkan SDK are not needed for this
check.

From Git Bash in the extracted `infr` directory:

```bash
./infr.exe --version
./infr.exe devices
./infr.exe run --dev Vulkan0 C:/models/model.gguf 'What is the capital of France?'
```

Use the `VulkanN` index printed for your GPU and the path to a supported local
GGUF file. Check that the startup log names the selected GPU and that the model
returns a reply. `devices` on its own confirms enumeration, not inference. See
[Picking a GPU](#picking-a-gpu) for device selection details.

## Prerequisites

### All platforms

- **Rust, stable, 1.98 or newer.** `rust-toolchain.toml` selects `stable` with
  `clippy` and `rustfmt`; the workspace's `rust-version` is 1.98.
- **`glslc`** (shaderc, **Linux and Windows only**), which
  `crates/infr-vulkan/build/glslc.rs` runs on every compute shader to produce
  SPIR-V at build time. There is no prebuilt fallback on Linux or Windows, so
  `glslc` is a hard build requirement there. macOS builds CPU and Metal only
  (`infr-vulkan` is compiled out for `target_os = "macos"`), so it does not need
  `glslc`, shaderc, or Vulkan. Use a current Vulkan SDK or shaderc 2026 or
  newer: shaderc 2026.1, 2026.3 and 2026.4 are known to build every shader,
  while 2023.8 (Ubuntu 24.04's package) is known not to. The build runs the
  `glslc` on `PATH`, else `$VULKAN_SDK/Bin` (or `bin`); if a shader fails to
  compile it stops with one message naming the shader, the `glslc` and its
  version.
- **A GPU driver**, at runtime only. `ash` loads Vulkan at runtime, so no Vulkan
  library is needed to build (comment in `.github/workflows/ci.yml`).
  `--dev cpu` needs no GPU at all.
- Optional: Node.js for `npx prettier` (the markdown docs and changelog) and
  `cargo-nextest` (`cargo install cargo-nextest --locked`), the runner CI uses.

### Linux

- **`glslc`:** CI installs it with `apt-get install glslc` on `ubuntu-26.04`,
  which carries shaderc 2026.1 (`.github/actions/install-glslc`). Ubuntu 24.04's
  package is shaderc 2023.8, which cannot compile the shaders. On a distribution
  whose package is older than 2026, install the LunarG Vulkan SDK instead
  ([vulkan.lunarg.com/sdk/home](https://vulkan.lunarg.com/sdk/home), the link
  the build script's error message gives) and set `VULKAN_SDK`, or put a newer
  `glslc` earlier on `PATH`.
- **A Vulkan driver:** Mesa RADV (AMD) and Mesa ANV (Intel) are the ones the
  device pages under [perf/devices/](perf/devices/) were measured on; the tuning
  table's Mesa rows name Mesa 26.3.1, and earlier entries were measured on Mesa
  25.3.5. Check the install with `vulkaninfo --summary`.
- **Unverified:** the tree states no minimum Mesa version for a given feature,
  no distribution package names for the Vulkan driver or `vulkaninfo`, and no C
  compiler or linker requirement for Linux. Cooperative-matrix and int8 features
  appear in the startup banner (`f16cm / bf16cm / f8cm / i8cm`) when the driver
  offers them; the kernels fall back otherwise
  ([perf/playbook.md](perf/playbook.md)).

### macOS

- **No `glslc` or Vulkan required:** `infr-vulkan` is compiled out on macOS, so
  macOS builds CPU and Metal only without `glslc`/shaderc or any Vulkan
  libraries. Native Metal is the default backend (`--dev vulkan` /
  `INFR_DEV=vulkan` returns an error on macOS).
- **Metal needs no shader compiler at build time:** `infr-metal` embeds its MSL
  sources with `include_str!` and compiles them at runtime through
  `newLibraryWithSource:` (`crates/infr-metal/src/shaders.rs`).
- **An Apple toolchain** is needed for the C/assembly dependency (`ring`;
  [testing/ci-matrix.md](testing/ci-matrix.md)). That Xcode command line tools
  are the way to get it is not stated in the tree and is unverified.
- **Apple Silicon:** CI covers `aarch64-apple-darwin` only, and it is the one
  macOS release target; `x86_64-apple-darwin` is not built, tested or published
  (`docs/testing/ci-matrix.md`), so an Intel Mac builds from source. The Metal
  backend needs a real Metal device.

### Windows

| Tool                            | Why                                                         | Install                                                      |
| ------------------------------- | ----------------------------------------------------------- | ------------------------------------------------------------ |
| Visual Studio Build Tools (C++) | the MSVC linker and C runtime `rustc` targets               | `winget install Microsoft.VisualStudio.2022.BuildTools`\*    |
| Rust (stable, MSVC host)        | the toolchain                                               | `winget install Rustlang.Rustup` (or `scoop install rustup`) |
| Vulkan SDK                      | `glslc`, which the `infr-vulkan` build runs on every shader | `winget install KhronosGroup.VulkanSDK`                      |
| A GPU driver with Vulkan        | the runtime (`vulkan-1.dll` ships with the driver)          | your vendor's current driver                                 |
| Git                             |                                                             | `winget install Git.Git`                                     |
| Node.js (optional)              | `npx prettier` for the markdown docs and changelog          | `winget install OpenJS.NodeJS.LTS`                           |
| `cargo-nextest` (optional)      | the runner CI uses                                          | `cargo install cargo-nextest --locked`                       |

\* In the installer, select the **Desktop development with C++** workload
(`rustup-init` offers to install it for you if it is missing).

The Vulkan SDK is a build-time requirement only: shaders are compiled to SPIR-V
at build time and there is no prebuilt fallback. At runtime infr needs nothing
beyond the GPU driver. The SDK installer sets `VULKAN_SDK` and adds its `Bin` to
the system `PATH`, but only shells started **after** the install see that; the
build script falls back to `%VULKAN_SDK%\Bin\glslc.exe` when `glslc` is not on
`PATH`, so an old shell still builds.

### Check the install

On Linux and Windows:

```bash
glslc --version          # shaderc: see the known-good and known-bad releases above
vulkaninfo --summary     # lists the GPUs the driver exposes to Vulkan (Linux, Windows)
```

## Build and run

On Linux and macOS:

```bash
git clone https://github.com/kryptic-sh/infr
cd infr
cargo build --release -p infr-cli
./target/release/infr devices
./target/release/infr run unsloth/Qwen3-0.6B-GGUF:Q4_K_M "What is the capital of France?"
```

On Windows:

```powershell
git clone https://github.com/kryptic-sh/infr
cd infr
cargo build --release -p infr-cli
.\target\release\infr.exe devices
.\target\release\infr.exe run unsloth/Qwen3-0.6B-GGUF:Q4_K_M "What is the capital of France?"
```

On Linux and Windows, the first build compiles every Vulkan shader variant —
several hundred `glslc` runs, spread across all cores. Later builds recompile
shaders only when something under `crates/infr-vulkan/shaders/` changes. On
macOS, `infr-vulkan` is compiled out and no shaders are compiled at build time.

To build a pure CPU-only `infr` binary without Vulkan, `glslc`, or Metal on any
OS, pass `--no-default-features`:

```bash
cargo build --release -p infr-cli --no-default-features
```

See [feature-gates.md](feature-gates.md) for all workspace Cargo features and
CPU-only command behaviour.

Models are cached where `huggingface_hub` and llama.cpp put them:
`~/.cache/huggingface/hub` (on Windows `%USERPROFILE%\.cache\huggingface\hub`),
unless `HF_HUB_CACHE`, `HF_HOME` or `XDG_CACHE_HOME` says otherwise. It is not
`%LOCALAPPDATA%` — see the `Store::discover` doc comment for why. The lookup
order is in `infr_hub::Store::discover` (`crates/infr-hub/src/store.rs`).

## Picking a GPU

`infr devices` lists every Vulkan GPU on Linux and Windows with the index
`--dev` takes (on macOS `infr devices` errors because Vulkan is unavailable).
With no `--dev`, infr binds the first **discrete** Vulkan GPU on Linux and
Windows (on a desktop with an APU that is the add-in card, not the integrated
graphics), and native **Metal** on macOS. On macOS `--dev metal` (or
`INFR_DEV=metal`) selects Metal explicitly; the CLI accepts `VulkanN` (Linux and
Windows), `metal` (macOS) and `cpu` (`crates/infr-cli/src/backend.rs`). To use
the iGPU on Linux or Windows (PowerShell shown; on Linux set the variable with
`export INFR_DEV=Vulkan1`):

```powershell
infr devices
#   Vulkan0: AMD Radeon RX 7900 XTX [discrete, 24.0 GiB device-local]  <- default
#   Vulkan1: AMD Radeon(TM) Graphics [integrated, 31.8 GiB device-local]
infr run --dev Vulkan1 unsloth/Qwen3-0.6B-GGUF:Q4_K_M "hello"
$env:INFR_DEV = "Vulkan1"   # or for the whole shell, tests included
```

Read the index from `infr devices` rather than assuming one: adding or removing
a GPU or a driver can move it. A card that several driver packages claim is
listed once. With one AMD package per GPU, each ICD enumerates every AMD GPU,
and infr keeps the first entry per `deviceUUID`; before that, this box listed
each card twice and `--dev Vulkan1` bound the discrete card. The
`vulkan: selected VulkanN=...` log line names the device actually bound. CPU
devices (llvmpipe, lavapipe) are not listed and take no index, as in llama.cpp.
Within one run each index means the device it named in infr's first listing: if
that GPU drops out of the enumeration, the next backend on it fails with "no
longer enumerated" rather than binding whichever device took its place, and the
other indices keep their devices.

`--dev cpu` runs the CPU reference backend and needs no GPU at all.

On an integrated GPU infr detects unified memory and budgets against system RAM,
and splits each forward into several submits to stay under the driver's hang
watchdog — on Windows that is TDR, which resets the GPU after about two seconds
of work in one submit. The startup banner says both.
[backends/igpu.md](backends/igpu.md) has the details.

**AMD proprietary driver (Windows):** it advertises cooperative-matrix support
on every AMD GPU, but only RDNA3 and newer have the hardware, so infr refuses it
on older parts (an RDNA2 iGPU, for instance) and logs a warning saying so. The
non-coopmat kernels run instead; the warning is expected. The same driver
truncates f32→f16 conversions on RDNA2 unless a shader asks otherwise. infr
checks this with a known-answer dispatch when it opens a device and, where the
driver truncates, declares round-to-nearest-even on every kernel that uses f16
(`infr_vulkan::spirv`); the log says so. The same driver reports 32 KB of
compute shared memory where Mesa RADV reports 64 KB on the same hardware.

## Diagnostics and multi-GPU P2P (`infr doctor`)

Run `infr doctor` to inspect host, backend, GPU, and multi-GPU PCIe P2P health
in one command, or `infr doctor --json` for a machine-readable report to attach
to support issues:

```bash
infr doctor
infr doctor --json
```

`infr doctor` reports:

- **Build & Host:** `infr` version, git revision, OS/arch, compiled backends
  (`cpu`, `vulkan`, `metal`), CPU SIMD tier, core counts, and total/available
  host RAM.
- **GPUs:** enumerated Vulkan devices (index, vendor/driver, discrete vs
  integrated, VRAM total/free and whether `VK_EXT_memory_budget` is live,
  subgroup range, `f16`/`i8_dot`/`coopmat`/`bda`/`external_memory_fd`/
  `dma_buf`/`external_semaphore_fd`), Metal device info on macOS, or a clear
  note on CPU-only builds (`--no-default-features`).
- **Multi-GPU P2P Matrix:** when two or more Vulkan GPUs are present, every
  ordered `(src, dst)` pair runs a live 64 KiB `dma-buf` export/import probe
  (`p2p_export_and_import_pair`) and reports one of three tiers:
  - `direct P2P` — direct VRAM-to-VRAM `dma-buf` (`DEVICE_LOCAL`);
  - `shared sysmem dma-buf` — shared host-visible, non-`DEVICE_LOCAL` system
    memory `dma-buf` (both GPUs DMA to/from the same system-RAM pages with no
    CPU copy) when direct VRAM `dma-buf` import is rejected;
  - `host-bounce (<exact error>)` — full CPU staging fallback when both
    `dma-buf` tiers are rejected.
- **Linux PCIe / IOMMU / ReBAR Hints:** read-only inspection of
  `/proc/sys/kernel/osrelease`, `/proc/cmdline` (`iommu=pt`, `intel_iommu=`,
  `amd_iommu=`), and `/sys/class/drm/card*/device/{driver,iommu_group,resource}`
  (kernel driver `xe`/`i915`/`amdgpu`/`nvidia`, IOMMU group count, and whether
  any memory BAR is ≥ 1 GiB as a Resizable BAR indicator).

### Linux PCIe P2P checklist

When `infr doctor` reports `shared sysmem dma-buf` or `host-bounce` on Linux,
check:

1. **Driver support:** Mesa RADV (`amdgpu`) supports cross-device VRAM `dma-buf`
   import on cards that can reach each other over PCIe. Mesa ANV on Linux `xe`
   currently rejects cross-device VRAM `dma-buf` import with
   `ERROR_INVALID_EXTERNAL_HANDLE`
   ([`anv-dmabuf-p2p-import-rejected`](backlog/anv-dmabuf-p2p-import-rejected.md));
   `infr` first attempts the zero-CPU-copy shared system-memory `dma-buf` tier
   and falls back to CPU host-bounce if that is also rejected.
2. **Resizable BAR (ReBAR):** enable Resizable BAR and Above 4G Decoding in BIOS
   so GPU VRAM BARs are ≥ 1 GiB (`rebar=yes` in `infr doctor`).
3. **PCIe topology:** GPUs should share a PCIe switch or report
   `pci_p2pdma_distance >= 0`; direct CPU root-port routing often prevents P2P
   DMA.
4. **IOMMU / ACS:** test `iommu=pt` on the kernel command line and verify PCIe
   ACS is not forcing peer traffic up through the root complex.

### Choosing a multi-GPU mode without direct P2P

When direct VRAM P2P falls back to `shared sysmem dma-buf` (which avoids CPU
copies, though transfers still cross system RAM over PCIe) or `host-bounce`,
pick the multi-GPU layout that minimizes cross-GPU transfers:

- **Models that fit on one GPU:** use `infr multi model@Vulkan0 model@Vulkan1`
  to serve load-balanced independent replicas — zero inter-GPU traffic and
  roughly 2× aggregate throughput for concurrent requests.
- **Models larger than one GPU:** prefer `pipeline` (one handoff per stage
  boundary) or `expert_parallel` (for MoE models) over `tensor_parallel` (which
  performs two all-reduces per layer).

## dGPU + iGPU MoE offload (asymmetric expert parallel)

On a system pairing a discrete GPU (`Vulkan0`) with a unified-memory integrated
GPU (`Vulkan1`), asymmetric expert parallelism keeps hot inference on the dGPU
and runs only overflow MoE experts on the iGPU instead of paging expert weights
over PCIe every layer:

```toml
# infr.toml (or INFR_EXPERT_PARALLEL=Vulkan0,Vulkan1 INFR_MULTI_EP_SPLIT=auto)
[multi]
expert_parallel = [0, 1]
expert_parallel_split = "auto"
```

Or from the command line:

```bash
infr run model.gguf "hello" \
  --set multi.expert_parallel=0,1 \
  --set multi.expert_parallel_split=auto
```

With `expert_parallel_split = "auto"`, a discrete rank 0 and an integrated rank
1 automatically enter **primary-offload mode** when any expert spills to the
iGPU:

- **Rank 0 (dGPU)** holds the KV cache and executes embeddings, attention,
  norms, dense layers, router GEMV/top-k, and the LM head, plus as many routed
  experts as fit in its remaining free VRAM.
- **Rank 1+ (iGPU)** allocates **zero KV cache**, skips all dense/attention/LM
  head work, and executes only its overflow MoE expert band in place against UMA
  system RAM. Ranks exchange only the small `[m, hidden]` activation tensors per
  MoE layer.

When the discrete ranks' headroom covers every expert, `"auto"` splits all
experts across the discrete ranks alone and gives each integrated rank 0
experts, dropping it from the EP world entirely (`infr` logs the `Vulkan<idx>`
it dropped). The expert all-reduce then stays among the discrete ranks, so a
slow cross-driver iGPU joins only when experts overflow onto it.

**Hardware trade-off (`<= 4` CU caveat):** iGPU MoE offload is most effective on
12–40 CU APUs (such as Ryzen AI Strix Point 12–16 CU or Strix Halo 40 CU, or
Radeon 780M/890M) paired with a dGPU. On desktop CPUs with a 2-CU display iGPU
(e.g., Ryzen 9 9950X3D's Raphael iGPU), CPU AVX-512/VNNI paged offload may
outperform the 2-CU iGPU on DDR5; `infr` logs a startup warning whenever a
primary-offload rank reports `1..=4` compute units while still honoring your
explicit configuration.

Before relying on multi-GPU offload, run `infr doctor` to verify the
`Vulkan0 -> Vulkan1` and `Vulkan1 -> Vulkan0` rows in the **Multi-GPU P2P
Matrix** (`direct P2P` is fastest, followed by `shared sysmem dma-buf`;
`host-bounce` stages through the CPU).

## Tests

```bash
cargo clippy --workspace --all-targets -- -D warnings
cargo fmt --all
cargo test --workspace            # or: cargo nextest run --workspace
```

The same commands run on every platform. On macOS the Metal parity suite is
`cargo test -p infr-metal --locked -- --include-ignored --nocapture`; its tests
are `#[ignore]`d and need a real Metal device (the `macos` job in CI).

The model-gated tests find their GGUFs through the same cache lookup as `infr`,
so they run wherever the model is already downloaded and print `skip:` where it
is not. The GPU tests are `#[ignore]`d (CI has no GPU) and run on the default
device; `INFR_DEV` points `infr-vulkan`'s tests and `infr-llama`'s `cpu_backend`
suite at another (PowerShell shown; use `export` elsewhere):

```powershell
$env:INFR_DEV = "Vulkan1"
cargo test --release -p infr-vulkan -p infr-llama -- --include-ignored --test-threads 1
```

`cargo test` builds at `-O0` apart from the compute crates, so the model tests
are much faster with `--release`. `--test-threads 1` keeps the GPU tests from
contending for one device's memory.

Dev and test builds keep line tables for the workspace's crates and no debug
info for dependencies: a backtrace names files and lines in infr's frames but
only the function for code compiled inside a dependency. A debugger shows no
variables. For variables in infr's crates, build with
`CARGO_PROFILE_DEV_DEBUG=full` set. It does not reach dependencies: for those
too, also pass the override for one command:

```bash
CARGO_PROFILE_DEV_DEBUG=full cargo test --config 'profile.dev.package."*".debug="full"'
```

Three ignored `infr-vulkan` library tests open more than one device (`multi.rs`,
`pipeline.rs` and `adapter/adapter_tests/moe_paged_ep.rs` call
`VulkanBackend::new_on` per index), so a run with `--include-ignored` touches
the discrete GPU whatever `INFR_DEV` says.

On an integrated GPU the device's memory is the host's, and a model held
resident there costs more host RAM than its file size: the device copy plus the
mapped file pages the upload read. The `cpu_backend` tests that hold a multi-GB
model resident check this first (`resident_room`), pricing the load as the
weights' size on the device plus the file: where it would leave less than a
margin of host memory available, the smaller of `UNIFIED_HOST_MARGIN` and the
host's total memory over `UNIFIED_HOST_FRACTION` (`tests/support/hostroom.rs`),
they print a `skip:` line naming the device, the load, the margin and the memory
found, and do not run. `gpu_seam_paged_moe_matches_resident_and_cpu` skips only
its resident leg and still holds the paged run to the CPU reference. On a
discrete GPU every one of them runs.

On a small iGPU, do **not** enable the whole ignored suite. Timings run only
under `INFR_MEASURE=1`; with it, `bandwidth_probe` retains large allocations,
and `decode_gemv_bw` runs on an integrated device too (through the segmented
bench runner) but takes minutes there on its cache-busting weight sets.
`interconnect_probe` uses POSIX-only cross-process sharing
([`vulkan-sharing-on-windows`](backlog/vulkan-sharing-on-windows.md)). Name the
binaries to run instead.

On Windows, for memory-constrained local workspace checks, use
`cargo nextest run --workspace --locked --offline --test-threads=1` and
`cargo test --workspace --locked --offline -- --test-threads=1`.
Default-parallel nextest exhausted Windows commit capacity during validation;
serial runs passed the whole workspace without changing assertions or the page
file.

### Windows memory accounting

On a discrete GPU the mapped pages a resident upload read are released from the
working set after each weight's upload (`paging.release_uploaded`), so they sit
on the standby list and count as available; before that they stayed in the
working set, counted as in use, for as long as the model was loaded. A test with
a CPU leg still holds the whole file there, because the CPU backend reads its
weights through the mapping. The process's `Private Bytes` (commit) stays near
the model's size either way without being resident; see
[`mapped-weight-release`](backlog/mapped-weight-release.md).

**The discrete-GPU cause was measured and fixed (2026-11-16).** A resident load
on `Vulkan0` kept every mapped page the upload read in the process working set
for as long as the model was loaded; on Windows those count as in use, not as
standby. Measured with `typeperf` on an `infr serve` process (load, an 800-token
prompt with 600 generated tokens, 8 s idle): working set minus its private part
was 1.01 to 1.04 times the file (LFM3-1.7B F16 3.47 GB: 3351 MiB; SmolLM3-3B
Q4_K_M 1.92 GB: 1886 MiB; Qwen3-1.7B Q4_K_M 1.11 GB: 1100 MiB), the private
working set only 0.22 to 0.26 GB, and it held through prefill, decode and idle.
`paging.release_uploaded` (default on) now releases each resident weight's
mapped pages after its upload (`TensorBytes::release_resident`,
`infr_plat::mem::release_mapped`), and the same runs keep about 50 MiB mapped:
available memory falls 0.33 GB instead of 3.6 GB for the F16 file. Re-run on
`Vulkan0` at `9bc928cb` (2026-11-16): the filter
`(test(gpu_seam) | test(paged)) & (test(moe) | test(ernie))` with
`--run-ignored all --test-threads 1` passed 15 of 15, the Qwen3-30B-A3B and
ERNIE-4.5-21B-A3B tests among them, and available memory sampled every 2 s over
the whole run never fell below 24821 MiB. Only the minimum over the run was
recorded, not a figure per test.

## Where the platforms differ

### Everywhere

- **Built for this CPU, on x86_64 Linux and Windows only.** `.cargo/config.toml`
  sets `target-cpu=native` for `x86_64-unknown-linux-gnu` and
  `x86_64-pc-windows-msvc`, so the CPU backend uses the machine's AVX2/AVX-512,
  and deliberately not for `aarch64-apple-darwin` (the comment there says native
  macOS builds give it up, to keep Linux to Apple cross-lints clean). A binary
  built for those targets will not run on an older CPU; build on the machine
  that runs it.
- **CPU threads.** With no `-t`, infr runs one thread per physical core on
  Windows only: `infr_plat::cpu::physical_cores` returns `None` off Windows
  (`crates/infr-plat/src/cpu.rs`, the `not(windows)` `imp`), and
  `default_thread_count` in `crates/infr-cli/src/main.rs` then leaves rayon's
  default, every logical processor. Whether one per physical core would also win
  on Linux is unmeasured
  ([`physical-core-threads-off-windows`](backlog/physical-core-threads-off-windows.md)).
  `-t N` or `RAYON_NUM_THREADS` overrides it.

### Linux and macOS

- **Ctrl-C** is `SIGINT` on Unix (`crates/infr-cli/src/main.rs`); the Windows
  entry below describes the same behaviour through a console handler.
- **Metal on macOS** is the default GPU backend, with its own shader path
  (above).
- **Unverified:** whether multi-GPU sharing across processes (`p2p.rs`,
  `tp_sem.rs`, POSIX file descriptors) works on other POSIX targets beyond
  Linux.

### Windows

- **Ctrl-C** goes through a console control handler instead of `SIGINT`, with
  the same effect: the first press stops at the next submit boundary, drains the
  GPU and exits 130; a second press exits at once. Closing the console window
  counts as `SIGTERM` (exit 143), and Windows gives the process only a few
  seconds before killing it regardless. An idle `infr run` prompt notices Ctrl-C
  immediately only when input is an interactive console — piped input cannot be
  interrupted mid-read.
- **Symlinks.** The HF cache links each snapshot file to its blob. Creating a
  symlink needs Developer Mode or an elevated shell; without either infr falls
  back to a hard link, which works the same for reading. `infr_plat::link` has
  the details.
- **Multi-GPU sharing across processes** (`p2p.rs`, `tp_sem.rs`) exports POSIX
  file descriptors and is unavailable on Windows — see
  [`vulkan-sharing-on-windows`](backlog/vulkan-sharing-on-windows.md).
- **`target-cpu=native` figures.** The Ryzen 9 9950X3D figures for Qwen3-0.6B on
  `--dev cpu` are in `perf/cpu.md`.
- **Physical-core thread default.** The CPU backend's spin pool loses badly when
  two workers share a core's hyperthreads (about half the decode speed on the
  9950X3D), which is why Windows takes one thread per physical core.
- **CPU golden hashes.** Every `cpu_golden_*` case has one hash for every
  platform: the CPU backend's transcendental functions are `infr_core::math`'s
  (correctly rounded), not the C runtime's, so Windows and Linux compute the
  same bits ([`internals/math.md`](internals/math.md)). Re-bless with
  `INFR_BLESS=1` on both platforms when a golden legitimately moves, and expect
  the same value.

## Troubleshooting

### All platforms

- **`cannot run glslc`** (Linux and Windows) — `glslc` is missing, or neither
  `PATH` nor `VULKAN_SDK` reaches it. Install it as in Prerequisites; on Windows
  open a new shell after installing the SDK.
- **`glslc failed to compile shaders/...`** (Linux and Windows) — the message
  names the shader, the `glslc` that ran and its version, and what `glslc`
  printed. A diagnostic usually means a shaderc too old for the shaders; install
  a current Vulkan SDK, or put a newer `glslc` earlier on `PATH`. If it printed
  nothing, the `glslc` install itself is broken.
- **No Vulkan devices** (Linux and Windows) — `vulkaninfo --summary` shows what
  the driver exposes; if it lists nothing, the driver install is the problem,
  not infr.

### Linux

- **`glslc failed to compile` on Ubuntu 24.04** — its `glslc` package is shaderc
  2023.8, known not to build the shaders. Use a current Vulkan SDK or Ubuntu
  26.04's package
  ([known issue](known-issues.md#ubuntu-2404s-glslc-cannot-compile-the-shaders)).
- Other Linux-specific failures are not recorded in the tree.

### macOS

- **`the Vulkan backend is not available on macOS`** — Vulkan is compiled out on
  macOS; omit `--dev` (Metal is the default) or pass `--dev metal` /
  `--dev cpu`.
- Other macOS-specific failures are not recorded in the tree.

### Windows

- **`LNK1104: cannot open file 'target\release\infr.exe'`** or
  `Access is denied. (os error 5)` during a build — an `infr.exe` from that
  target directory is still running (a `serve` left in another window). Stop it
  and build again.
