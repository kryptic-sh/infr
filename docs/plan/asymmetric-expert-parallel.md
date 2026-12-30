# Asymmetric expert parallel (dGPU primary + iGPU MoE offload)

**Status:** planned (2026-12-30).

## Goal

On a heterogeneous machine with a discrete GPU (dGPU) and a unified-memory
integrated GPU (iGPU) — or two GPUs with unequal VRAM — run main inference
(attention, KV cache, dense layers, embeddings, LM head, and as many routed
experts as fit in dGPU VRAM) on the primary GPU, and offload **only the overflow
MoE experts** to the secondary GPU's memory (e.g., iGPU UMA system RAM).

Instead of paging overflow expert weights back and forth over PCIe every layer,
both GPUs execute their owned routed experts in place and exchange only the
small `[m, hidden]` MoE activation tensors (over direct `dma-buf` P2P where
supported — verified live on `RX 7900 XTX <-> Raphael iGPU` via `infr doctor` —
or shared system-memory `dma-buf` / host-bounce otherwise).

## What exists today

- `ExpertParallelBackend` (`crates/infr-vulkan/src/ep.rs`) already passes an
  explicit per-rank band `ep_band = Some((first_expert, local_n_expert))` into
  `Op::MoeFfn`, and `moe_ep_band_remap` maps global top-k ids into rank-local
  indices (zeroing out-of-band weights).
- Two current limitations prevent efficient dGPU + iGPU MoE offloading:
  1. **Equal-only bands:** `ep.rs` and
     `crates/infr-llama/src/seam/binders/ep.rs` require `n_expert % world == 0`
     and assign every rank the same band size `E / W`, forcing half the experts
     onto a slower or smaller secondary GPU.
  2. **Replicated attention and KV:** `ep.rs` replicates attention, KV caches,
     norms, and the LM head on every rank. On a dGPU + iGPU pair, that wastes
     iGPU memory on duplicate KV caches and makes the slower iGPU compute every
     attention layer and LM head in lockstep with the dGPU.

## Hardware trade-offs

- **Where this wins:** laptops and APUs pairing an 8–16 GB dGPU with a strong
  iGPU (e.g. Radeon 780M/890M with 12–16 CUs, Intel Arc iGPU) — the iGPU
  saturates DDR5 bandwidth for overflow experts without PCIe weight paging and
  without saturating CPU cores.
- **Where CPU offload can still win:** desktop CPUs with a 2-CU display iGPU
  (e.g. Ryzen 9 9950X3D's 2-CU Raphael iGPU vs 16 Zen 5 AVX-512 cores on DDR5).
  Because of this, iGPU MoE offload must be **opt-in** (or gated behind a
  measured bandwidth/CU check) rather than silently enabled on 2-CU iGPUs.

## Slices

### S1 — Asymmetric expert bands in `ExpertParallelBackend` and `expert_parallel_binder` (implemented)

- **Code:**
  - Replace the uniform `n_expert / world` assumption in
    `crates/infr-vulkan/src/ep.rs` (`ExpertParallelBackend`, `lower_ep_graph`,
    `EpBuffer`) and `crates/infr-llama/src/seam/binders/ep.rs`
    (`expert_parallel_binder`) with an explicit `bands: Vec<(usize, usize)>`
    covering `[0, n_expert)` contiguously (`sum(count) == n_expert`, each
    `count >= 1`). Lift the `n_expert % world == 0` restriction.
  - Add `[multi] expert_parallel_split` (and `INFR_MULTI_EP_SPLIT`):
    - unset / `"equal"`: existing equal split;
    - explicit counts (e.g. `[24, 8]`) or ratios;
    - `"auto"`: fill each rank proportionally to its usable free VRAM after
      reserving headroom for dense weights, KV cache, and activations (filling
      discrete VRAM first before spilling overflow experts to UMA iGPU RAM).
- **Verified by:** unit tests in `ep.rs` and `binders/ep.rs` for asymmetric band
  sharding (`[6, 2]`, `[5, 3]`, non-divisible `E`), plus a 2-rank vs 1-rank
  Vulkan GPU parity test with asymmetric bands (`[6, 2]` matching `[8]` within
  `< 1e-3`).

### S2 — Primary-only dense/attention execution with MoE-only offload ranks (implemented)

- **Code:**
  - Add an asymmetric execution mode on `ExpertParallelBackend` (activated when
    a rank is marked offload-only, e.g. an iGPU overflow rank):
    - Only **rank 0 (primary dGPU)** allocates KV caches and executes
      embeddings, attention, norms, router GEMV/top-k, and the LM head.
    - At each `Op::MoeFfn` boundary, rank 0 transfers `[m, hidden]` and the
      routed `(ids, weights)` (or broadcasts `[m, hidden]` and runs the tiny
      router on both) to the offload rank(s); both ranks run their owned expert
      bands concurrently; the offload rank's partial `[m, hidden]` output is
      reduced onto rank 0 via `dma-buf` P2P (or shared sysmem `dma-buf` /
      host-bounce).
    - Skip all-reduce broadcast back to offload-only ranks after the final MoE
      layer and skip LM head / sampling on offload-only ranks.
    - Do not clamp rank 0's attention `ubatch` to the iGPU's hang-watchdog limit
      when the iGPU only runs MoE overflow bands (size the iGPU's MoE segment
      independently).
- **Verified by:** unit tests for primary-only graph partitioning (no KV or
  attention ops lowered to offload ranks), plus a 2-device Vulkan parity test
  (`Vulkan0` XTX + `Vulkan1` Raphael) matching single-device output within
  tolerance with zero KV allocated on rank 1.

### S3 — Auto-sizing guardrails, docs, and hardware benchmarks

- **Code & Docs:**
  - Emit a clear startup info/warning line when an offload rank has `<= 4` CUs
    (noting CPU AVX-512/VNNI offload may be faster on DDR5) while still honoring
    explicit user config.
  - Document the `[multi]` config keys and dGPU + iGPU workflow in
    `docs/config.md`, `infr.example.toml`, and `docs/setup.md`.
- **Verified by:** live `infr bench` ABBA measurements under `gatr perf` on
  `RX 7900 XTX + Raphael iGPU` (and, when available, a 12+ CU APU + dGPU laptop)
  comparing:
  1. Single-GPU paged MoE (`HostPager` over PCIe),
  2. Symmetric EP `[0, 1]`,
  3. Asymmetric EP + primary-only dGPU (`S1 + S2`) on a 26B–35B+ MoE model.
