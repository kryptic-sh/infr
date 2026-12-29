# Sponsoring infr

infr is a pure-Rust LLM inference engine, Vulkan first with a native Metal
backend, built to run on any mainstream GPU. One person maintains it. What it
does today is in the [README](../README.md).

## Hardware the project lacks

First priority:

- **An Apple silicon Mac** (a Mac mini), for Metal performance work and timings
  on real hardware. Nobody on the project has a Mac now. CI's virtual Metal
  device proves correctness, not speed: see
  [metal-parity-through-ci](plan/metal-parity-through-ci.md) and the Metal items
  of the [backlog](backlog/README.md).
- **An NVIDIA card with enough memory to tune kernels**, for the Vulkan work on
  NVIDIA and the deferred CUDA decision. The only NVIDIA GPU the project has is
  a 2 GB laptop chip ([MX550](perf/devices/mx550.md)). See
  [architecture.md](architecture.md#native-cuda-rocm-and-mlx-backends-not-now).

Stretch hardware, after the Mac mini and the NVIDIA card: three unified-memory
machines, to test big models held fully in memory.

- **A Mac Studio with 128 GB:** Metal at the memory bandwidth of the Max chips,
  which a Mac mini cannot represent. It would replace the Mac mini, not add to
  it.
- **An AMD Strix Halo machine with 128 GB:** the unified-memory AMD path. See
  [integrated GPUs](backends/igpu.md) and
  [Vulkan memory placement](perf/vulkan-uma-memory.md).
- **An NVIDIA DGX Spark with 128 GB:** the unified-memory NVIDIA path, on Arm
  Linux. The 64 GB version some vendors sell is too small for the big models.

## Where the money goes

Sponsorship goes to that hardware first, then to development time.

## How to sponsor

- [GitHub Sponsors](https://github.com/sponsors/mxaddict)
- [Ko-fi](https://ko-fi.com/mxaddict)
