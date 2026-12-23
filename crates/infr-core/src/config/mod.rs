//! The typed, immutable, explicitly-passed engine configuration — the replacement for the ~174
//! `INFR_*` environment gates that used to be scattered across the backends.
//!
//! Four layers, later wins: `Default` (today's shipped behaviour, reproduced EXACTLY) < config
//! file (TOML) < environment (`INFR_*`) < CLI flags. Each layer parses into a
//! `PartialConfig` — every leaf `Option`-wrapped — and the layers are folded, so a layer only
//! overrides a field it actually specifies.
//!
//! ```no_run
//! # use infr_core::config::{Config, ConfigOverrides};
//! let cfg = std::sync::Arc::new(Config::load(&ConfigOverrides::default())?);
//! # Ok::<(), infr_core::config::ConfigError>(())
//! ```
//!
//! **The migration is complete.** Every `INFR_*` knob in `manifest::KEYS` carries
//! `migrated: true`: its read site takes the value from a `Config`, not `std::env::var`, and
//! `manifest.rs` is the checked-in authority on what moved — the compiler and the
//! `manifest_matches_the_tree` test enforce it, so a knob cannot silently drift back onto
//! ambient state. The exceptions are `manifest`'s `NOT_MIGRATED` keys, which were never
//! candidates: a build-time input, a dev fixture, and one clap flag's `env =` fallback.
//!
//! Module map:
//! - `partial` — the `cfg_struct!` macro that generates both halves, plus the value grammar.
//! - [`env`] — the ONLY place the process environment is read (through an INJECTED reader).
//! - [`file`] — TOML → `PartialConfig`, plus the 3-step path lookup.
//! - `cli` — `ConfigOverrides` (clap flags + `--set`) → `PartialConfig`.
//! - `manifest` — the checked-in key table: env name → config path → grammar → `migrated`.
//!
//! Invariants: no globals (R4) — `Config::load` returns a VALUE; no policy in the layer parsers
//! (R5) — clamping and defaulting live in `Default` and the typed accessors; the resolved
//! `Config` is BORROWED at every read site, never cloned, and resolved once at construction
//! rather than re-read per call (R6); field names are POSITIVE, and so are their variables.

use std::path::{Path, PathBuf};

use crate::{DType, SizeSpec};

pub mod cli;
pub mod env;
pub mod file;
pub mod manifest;
pub mod partial;
pub mod tune;

#[cfg(test)]
mod tests;

pub use cli::ConfigOverrides;
pub use partial::{ConfigValue, SetPathError};
pub use tune::{TuneEntry, TuneLevel, TuneMap};

use partial::cfg_struct;

// ── sections ─────────────────────────────────────────────────────────────────

cfg_struct! {
    /// Device selection and batch shape (`INFR_DEV`, `INFR_CTX`, `INFR_UBATCH`, threads).
    DeviceCfg / PartialDeviceCfg {
        /// `INFR_DEV`: the raw device spec. TWO parsers consume it and they are NOT shared —
        /// `infr-cli`'s `parse_dev_spec` (→ a `Backend`) and `infr-vulkan`'s
        /// `resolve_infr_dev_index` (→ a physical-device index). The config carries the STRING.
        dev: Option<String> = None,
        /// `INFR_CTX`: context length (the shared size grammar).
        ctx: Option<SizeSpec> = None,
        /// `INFR_UBATCH`: prefill micro-batch rows. `None` = no usable value; the 1024 /
        /// iGPU-adaptive fallback chain stays at its call site (R5).
        ubatch: Option<usize> = None,
        /// Was `INFR_UBATCH` / `--ubatch` supplied AT ALL, usable or not? The PRESENCE half of
        /// this two-consumer knob, and — like [`KvCfg::type_k_specified`] — a SEPARATE flag
        /// rather than `ubatch.is_some()`, because the two consumers disagree about an unusable
        /// value: `INFR_UBATCH=0` (a malformed number is an error in the env layer) yields NO
        /// chunk height (the value site is `.filter(|&v| v > 0)`) yet still counts as "the user
        /// pinned a height", which is what the seam's dense placement sweeps read to skip
        /// themselves (`is_err()` at `seam/binders/moe/`'s three sweep gates). Collapsing the
        /// two onto one `Option` would silently re-enable the sweep for `-u 0`, a shipped CLI spelling (R1).
        ubatch_specified: bool = false,
        /// `INFR_UBATCH_PARALLEL`: prefill chunk for a sequence sharing the GPU (`serve -np N`).
        ubatch_parallel: usize = 256,
        /// `INFR_SUBMIT_DISPATCHES`: submit-splitter cap (`0` = never split). `None` = the
        /// measured `initial_submit_dispatch_cap(integrated, slow)` default.
        submit_dispatches: Option<usize> = None,
        /// `INFR_GPU_WAIT_TIMEOUT_MS`: how long one host wait on GPU work may take before the
        /// backend gives up, reports the submit it was waiting on and refuses further work
        /// (`0` = wait forever, for debugging). `None` = the backend's default; the Vulkan backend
        /// refuses any other value under its minimum at creation.
        gpu_wait_timeout_ms: Option<u64> = None,
        /// Worker threads. Sourced from the CLI's `-t`; still PUBLISHED as `RAYON_NUM_THREADS`
        /// because rayon has no other input. Not an `INFR_*` knob.
        threads: Option<usize> = None,
    }
}

/// The `temperature` values a sampler accepts. Shared with the server's request check so a value
/// refused there is refused in the config, and the reverse.
pub const TEMPERATURE_RANGE: std::ops::RangeInclusive<f32> = 0.0..=2.0;

/// The `top_p` values a sampler accepts; shared with the server like [`TEMPERATURE_RANGE`].
pub const TOP_P_RANGE: std::ops::RangeInclusive<f32> = 0.0..=1.0;

cfg_struct! {
    /// Process-default sampling. A server request's `RequestCtx` still layers OVER this, exactly
    /// as it layered over `Sampler::from_env()` in the past — that precedence is unchanged.
    SamplingCfg / PartialSamplingCfg {
        /// `INFR_TEMP`. `0.0` = greedy: the doc contract that keeps library callers and the
        /// goldens deterministic.
        temp: f32 = 0.0,
        /// `INFR_TOP_K`.
        top_k: usize = 20,
        /// `INFR_TOP_P`.
        top_p: f32 = 0.95,
        /// `INFR_SEED`. Deliberately `Option`: the knob has TWO defaults in the tree (wall-clock
        /// nanos in `seed_rng`, `42` in the CLI/diffusion paths) and BOTH stay at their sites.
        seed: Option<u64> = None,
        /// `INFR_MAX_NEW`.
        max_new: usize = 2048,
        /// `INFR_IGNORE_EOS`.
        ignore_eos: bool = false,
        /// `INFR_THINK`: let the model think, where its template supports it.
        think: bool = true,
    }
}

cfg_struct! {
    /// KV cache format, slots and host-overflow.
    KvCfg / PartialKvCfg {
        /// `INFR_KV_TYPE_K`: requested K-cache dtype. The runner's backend/alignment GATES stay at
        /// the call site (a gated-out request silently falls back to f16) — R5.
        type_k: Option<DType> = None,
        /// Was `INFR_KV_TYPE_K` supplied AT ALL, parseable or not? An
        /// unparseable name still counts as supplied (the SWA ring gate reads it) but falls through
        /// to f16 for the dtype.
        type_k_specified: bool = false,
        /// `INFR_KV_TYPE_V`: requested V-cache dtype.
        type_v: Option<DType> = None,
        /// Was `INFR_KV_TYPE_V` supplied at all (see [`KvCfg::type_k_specified`])?
        type_v_specified: bool = false,
        /// `INFR_KV_SLOTS`: prefix-cache slots.
        slots: usize = 4,
        /// `INFR_KV_RING`: the SWA ring cache.
        ring: bool = true,
        /// `INFR_KV_INLINE`.
        inline_decode: bool = false,
        /// `INFR_KV_OVERFLOW`: spill the part of the KV cache that does not fit VRAM to host RAM.
        /// ON by default. Armed only where `infr_vulkan::kv_spill_armed` allows it (not on
        /// unified memory, not without `VK_EXT_memory_budget`).
        overflow: bool = true,
        /// Did any layer (the TOML file, `INFR_KV_OVERFLOW`, `--set kv.overflow=`) supply
        /// `kv.overflow`? Set by [`Config::load_from_layers`] from the merged layers, not by a
        /// layer of its own, unlike [`KvCfg::type_k_specified`], which only the environment
        /// layer sets. The default is on, so only a user who touched the key is told when this
        /// driver cannot honour it.
        overflow_specified: bool = false,
        /// `INFR_KV_OVERFLOW_VRAM_MIB`, in MiB (the byte conversion is the accessor's).
        overflow_vram_mib: Option<u64> = None,
        /// `INFR_KV_OVERFLOW_RESERVE_MIB`, in MiB: device memory the `overflow` spill leaves free
        /// beyond what the run is priced to need after its cache (`budget::reserve_bytes`).
        /// `None` = no extra.
        overflow_reserve_mib: Option<u64> = None,
    }
}

cfg_struct! {
    /// Weight/expert paging and the VRAM-first spill budgets.
    PagingCfg / PartialPagingCfg {
        /// `INFR_CACHE`: paged expert-cache budget. A percentage is of the allocatable room (free
        /// VRAM less the allocation guard's headroom) when placement runs.
        cache: Option<SizeSpec> = None,
        /// `INFR_PAGER_RING`: upload staging ring. `None` = the budget-fraction policy.
        ring: Option<SizeSpec> = None,
        /// `INFR_PAGER_STATS`.
        stats: bool = false,
        /// `INFR_PAGER_TRACE`: write every pager pool's touch trace to this file (the format is
        /// `infr_core::pager::trace`'s). One file holds every pool of the run; it is replayable to
        /// the exact hit, miss and eviction counts `stats` prints. `None` = no trace, and no cost.
        trace: Option<PathBuf> = None,
        /// `INFR_DRAM_CACHE`: the HOST weight-cache budget — the DRAM tier
        /// (`infr_core::hostpager`), which reads weights from the model file itself instead of
        /// leaving residency to the OS page cache.
        ///
        /// What a value does is decided by `infr_core::hostmem::streaming_arena_plan` (the GPU
        /// tiers, reached only once the weights do not fit VRAM) and `cpu_arena_plan` (the CPU
        /// backend); read those for the arithmetic.
        ///
        /// - `None` (the default) is automatic. The CPU backend keeps the zero-copy mmap path when
        ///   the weights fit host memory. Otherwise an arena is sized from what the host can spare,
        ///   or the mmap path stays when nothing can be measured or too little is free. On a GPU,
        ///   a KV cache spilled to system RAM (`kv.overflow`) is priced first and the arena takes
        ///   what it leaves. On a
        ///   unified-memory GPU the automatic answer is no arena at all: blocks are read from the
        ///   file straight into the GPU-visible arena above, as with `dram_bypass`.
        /// - `Some(0)` keeps the mmap path.
        /// - Any other size is the arena's budget, on unified memory too (a budget too small to
        ///   seat one block keeps the mmap path). A spilled KV cache that does not fit beside it is
        ///   refused at load.
        ///
        /// `dram_bypass` outranks every value here: the GPU tiers then read through with no
        /// arena, and the CPU backend keeps the mmap path.
        dram: Option<SizeSpec> = None,
        /// `INFR_DRAM_BYPASS`: read paged blocks straight from disk into GPU memory, with NO host
        /// cache in between — the shape a unified-memory device takes automatically, because there
        /// its streaming arena is already GPU-accessible RAM and a cache beneath it would be a
        /// second copy the device cannot read in place.
        ///
        /// Exists as a flag so that behaviour can be exercised on a DISCRETE GPU, which is the
        /// only hardware most of this is developed and tested on. Also the honest choice on a
        /// machine whose RAM is better spent elsewhere.
        dram_bypass: bool = false,
        /// `INFR_LAYER_MAJOR`, TRI-state: `None` = decide from the placement (layer-major whenever
        /// the model's weights STREAM, chunk-major when they are resident), `Some(true)` = force it
        /// on, `Some(false)` = force it off.
        ///
        /// Layer-major prefill runs the chunk loop INSIDE the layer loop, so a prompt sweeps the
        /// weight set once instead of once per `device.ubatch` chunk. That is the whole prefill
        /// cost of a streamed model and nothing at all when the weights are resident, where it
        /// would only add activation residency — hence the auto rule. Both overrides exist for A/B:
        /// forcing it ON is how a resident model can be diffed against the chunk-major order.
        layer_major: Option<bool> = None,
        /// The most prompt rows one layer-major prefill SEGMENT carries between layers. Config
        /// only, no `INFR_*` key. A longer prompt runs as consecutive segments of whole chunks,
        /// each layer-major, so the residual streams it holds stay bounded and the weights are
        /// swept once per segment. `None` = automatic: on DeepSeek V4, as many rows as one GiB of
        /// carried activations holds; every other family carries the whole prompt.
        layer_major_rows: Option<usize> = None,
        /// Early-submit cadence for PAGED Vulkan forwards, in dispatches (`0` = off). Config
        /// only, no `INFR_*` key.
        ///
        /// A paged forward is re-recorded every token (its staging decisions change, so it cannot
        /// replay one recording as a resident decode does). Recorded as one command buffer, the
        /// GPU idles until the host has recorded all of it; closing the open segment and
        /// submitting it once it holds this many dispatches lets the GPU run those while the host
        /// records the rest. The count doubles after every cut, and starts over each time the
        /// forward drains the queue (a paged MoE layer reading its router ids back) or rotates its
        /// staging ring, so a forward takes a logarithmic number of cuts between two of those,
        /// and those can come once per layer (the adapter's `EarlySubmit` in `infr-vulkan`). A
        /// throughput mechanism, separate from the submit splitter (`device.submit_dispatches`),
        /// which bounds a submit against the GPU hang watchdog: a segment is closed when EITHER
        /// count is reached, so this never lengthens a submit the splitter would have cut.
        early_submit_dispatches: usize = 8,
        /// Hand a resident weight's mapped pages back to the OS file cache once its bytes are in
        /// a DISCRETE GPU's memory (`infr_gguf::TensorBytes::release_resident`). Config only, no
        /// `INFR_*` key; `false` is the A/B switch.
        ///
        /// Without it, every page the upload read stays in the process's resident set for as long
        /// as the model is loaded. On Windows those pages count as in use, not as standby cache,
        /// so the host keeps about the model's size of memory unavailable beside the copy in VRAM.
        /// The mapping stays valid either way: a later host read of a released weight faults its
        /// pages back in once. Never applied on a unified-memory device, on the CPU backend, or
        /// to paged and streamed weights, which are read through the mapping again; see
        /// `vulkan_moe_binder` in `infr-llama`.
        release_uploaded: bool = true,
    }
}

cfg_struct! {
    /// How the Vulkan backend resolves its per-device tuning parameters (`infr-vulkan`'s `tuning`
    /// module; `infr tune show` prints the result). The values themselves are set under
    /// [`VulkanCfg::tune`].
    TuningCfg / PartialTuningCfg {
        /// `INFR_TUNE_FILE`: a tuning file of rows in the built-in table's schema, applied above
        /// the built-in rows and below every config, environment and command-line setting. A
        /// value in it that fails validation is a hard error, but for a device listing, which
        /// prints `not known: the tuning does not resolve (…)` for the figure instead. Relative
        /// to the config file's folder when set in a config file, to the working directory from
        /// the environment or `--set`.
        file: Option<PathBuf> = None,
        /// `INFR_TUNE_ROWS`: apply the built-in table's device-class and device
        /// rows. `false` resolves every parameter from its generic default (and the user's
        /// settings) alone — on AMD's proprietary driver that includes turning off the int8
        /// coopmat K-quant prefill GEMM and the CU-scaled split-K window, which are rows.
        rows: bool = true,
        /// `INFR_TUNE_DISABLE`: ids of table rows to ignore (built-in or tuning-file rows), so one
        /// suspect row can be switched off without losing the rest.
        disable: Vec<String> = Vec::new(),
    }
}

cfg_struct! {
    /// Vulkan kernel-tier selection. Every switch is named for the thing being ENABLED and is
    /// `true` when the feature is on.
    VulkanCfg / PartialVulkanCfg {
        subs {
            /// How the per-device tuning parameters are resolved.
            tuning: TuningCfg => PartialTuningCfg,
        }
        leaves {
        /// `INFR_TUNE` / `[kernels.vulkan.tune]` / `--set kernels.vulkan.tune.<key>=<value>`: the
        /// user's per-device tuning settings, `family.param[@qualifier] = value` (`infr tune list`
        /// names every parameter). An open map: its keys are checked for shape here and resolved
        /// by the Vulkan backend, where an unknown key or an out-of-range value is a hard error.
        tune: TuneMap = TuneMap::default(),
        /// `INFR_COOPMAT`. ANDed with [`VulkanCfg::f16`] at the probe: with
        /// `f16` off, coopmat is off regardless — preserve that AND.
        coopmat: bool = true,
        /// `INFR_F8_PREPACK`.
        f8_prepack: bool = false,
        /// `INFR_I8_ROW_SCALE`.
        i8_row_scale: bool = false,
        /// `INFR_F16`.
        f16: bool = true,
        /// `INFR_I8_DOT`.
        i8_dot: bool = true,
        /// `INFR_FORCE_WAVE64`: a TESTING knob. Run the wave64 emulation (every pipeline pinned to
        /// subgroup 64, `shaders/wave64.glsl`'s 32-lane virtual subgroups, cooperative matrix off) on a device
        /// that could pin 32, so the path wave64-only GPUs (AMD GCN) take can be exercised on RDNA.
        /// Refuses the device if it cannot pin 64. Never faster: leave it off.
        force_wave64: bool = false,

        /// `INFR_GEMM_WARP`.
        gemm_warp: bool = true,
        /// `INFR_MMQ_FALLBACK`.
        mmq_fallback: bool = true,
        /// `INFR_MMV`.
        mmv: bool = true,
        /// `INFR_MMV_DECODE`. The site is `mmv_decode && mmv`.
        mmv_decode: bool = false,
        /// `INFR_MMV_M4`.
        mmv_m4: bool = true,
        /// `INFR_MMV_O4`.
        mmv_o4: bool = true,
        /// `INFR_MROW`.
        mrow: bool = true,
        /// `INFR_MROW16`.
        mrow16: bool = true,
        /// `INFR_F32_MROW`.
        f32_mrow: bool = true,
        /// `INFR_F32_V4`.
        f32_v4: bool = true,

        /// `INFR_NC_FA`.
        nc_fa: bool = true,
        /// `INFR_ATTN_HD_SPEC`: build the attention partial kernels with head-dim specialization.
        attn_hd_spec: bool = true,

        /// `INFR_DELTA_STRIDED`. Read by `infr-llama`'s runner, which emits the strided
        /// `Op::DeltaNet` only on a backend reporting `Backend::deltanet_strided`.
        delta_strided: bool = false,
        /// `INFR_PUSH_DESC`.
        push_desc: bool = true,
        /// `INFR_PIPELINE_CACHE`.
        pipeline_cache_disk: bool = true,
        /// `INFR_VRAM_GUARD`: refuse an allocation past the device's budget.
        vram_guard: bool = true,
        /// `INFR_MAX_VRAM`: the most device memory each Vulkan device reports, in the shared
        /// size grammar (a percentage is of the device's own figure). Caps the total and free
        /// bytes `VulkanBackend::vram` returns, so the context fit, the placement budgets and the
        /// allocation guard all budget against it; a limit at or above the device's memory does
        /// nothing. Applied per device, to the figure the guard counts (every heap on a
        /// unified-memory part). For testing memory pressure on a device with room to spare.
        max_vram: Option<SizeSpec> = None,
        /// `INFR_ACT_RECYCLE_MIB`: the most device memory, in MiB, the Vulkan backend keeps
        /// allocated for the per-forward `Activations` buffers it hands out again. A forward
        /// allocates and frees the same transient buffers, and the pool destroys a shared
        /// block the moment its last buffer goes, so without this a forward opens and destroys
        /// memory blocks every time. A dropped buffer in a shared block is held, and the next
        /// request of exactly its size takes it back; the oldest are freed first when the cache
        /// is over this figure. All of it is given back when an allocation is refused or fails
        /// (which is then tried once more), when a KV buffer is refused for the allocation count,
        /// when a unified-memory spill decision needs the room, and at teardown. Reads of the
        /// free memory (`VulkanBackend::vram`) count the held bytes as available and drain
        /// nothing. `0` turns the cache off. The default covers the per-forward transient set of
        /// most of the models it was measured on, not every one.
        act_recycle_mib: u64 = 64,
        /// `INFR_MOE_SM_POOL`: take the small-batch MoE path's scratch buffers from a pool.
        moe_sm_pool: bool = true,
        /// `INFR_SEAM_REPLAY`: record a decode once and replay it. Read by the Vulkan adapter and
        /// the llama runner.
        replay: bool = true,
        /// `INFR_GPU_POS`. Also read in `infr-llama`'s runner.
        gpu_pos: bool = true,
        /// `INFR_FUSE_ADD` — reaches the shared fusion pass as
        /// `FusionCfg.linear_add.enabled`, not as a direct read.
        fuse_add: bool = true,

        /// `INFR_BDA_CHUNK_ELEMS`: element cap per BDA addressing unit. `None` =
        /// `BDA_CHUNK_UNIT_MAX`. Values below [`MIN_BDA_CHUNK_SIZE`] (`0` and `1`) are
        /// refused at config load from every source (environment, file, and `--set`).
        /// Once a model's shapes are known at load time, a cap too small to split any
        /// breaching dense weight along `out_f` is refused cleanly before allocation.
        /// A weight that reaches a cap is split into output-row chunks in the dense
        /// GEMV, and the embedding gather folds rows into the 64-bit base.
        bda_chunk_elems: Option<u64> = None,
        /// `INFR_BDA_CHUNK_BYTES`: byte cap per BDA addressing unit.
        bda_chunk_bytes: Option<u64> = None,
        }
    }
}

cfg_struct! {
    /// Metal kernel-tier selection. The kernel switches are on by default.
    ///
    /// Metal cannot be run on the dev box — its slice is compile-checked
    /// (`cargo check -p infr-metal --target x86_64-apple-darwin`) and validated by macOS CI.
    MetalCfg / PartialMetalCfg {
        /// `INFR_METAL_F16_NATIVE`.
        f16_native: bool = true,
        /// `INFR_METAL_F32_NATIVE`.
        f32_native: bool = true,
        /// `INFR_METAL_BF16_NATIVE`.
        bf16_native: bool = true,
        /// `INFR_METAL_F16_CMM`.
        f16_cmm: bool = true,
        /// `INFR_METAL_BF16_CMM`.
        bf16_cmm: bool = true,
        /// `INFR_METAL_F32_CMM`.
        f32_cmm: bool = true,
        /// `INFR_METAL_F16_RT`.
        f16_rt: bool = true,
        /// `INFR_METAL_BF16_RT`.
        bf16_rt: bool = true,
        /// `INFR_METAL_F32_RT`.
        f32_rt: bool = true,
        /// `INFR_METAL_KQUANT_NATIVE`.
        kquant_native: bool = true,
        /// `INFR_METAL_Q5K_RT`.
        q5k_rt: bool = true,
        /// `INFR_METAL_RMSNORM_VEC4`.
        rmsnorm_vec4: bool = true,
        /// `INFR_METAL_CONV1D_PAR`.
        conv1d_par: bool = true,
        /// `INFR_METAL_DN_GATE_PREP`.
        dn_gate_prep: bool = true,
        /// `INFR_METAL_DN_NORM_PREP`.
        dn_norm_prep: bool = true,
        /// `INFR_METAL_LMHEAD_MRV`: lift the mrv `out_f` ceiling, so the LM head takes that GEMV
        /// too.
        lmhead_mrv: bool = false,
        /// `INFR_METAL_DELTANET`: read by `exec/replay.rs` and `exec/recurrent.rs` with one
        /// meaning.
        deltanet: bool = true,
        /// `INFR_METAL_MOE`: as [`MetalCfg::deltanet`].
        moe: bool = true,
        /// Persist the compiled `MTLComputePipelineState`s to disk as an `MTLBinaryArchive`
        /// (`infr_core::kernel_cache`, `~/.cache/infr/metal-pipelines-<device>.bin`) and seed
        /// pipeline creation from it on later launches instead of re-running the driver's
        /// AIR → GPU-ISA back end for every kernel, every launch.
        ///
        /// This caches the BACK end only: `MTLLibrary` exposes no way to serialize the AIR it
        /// compiled from MSL, so the ~340 KB front-end compile in `Pipelines::build` still runs
        /// every launch (see `infr-metal/src/pcache.rs`).
        ///
        /// Has NO env key, like [`CpuCfg::reference`] — settable
        /// with `--set kernels.metal.pipeline_cache=false` or the TOML file. Clear it to force
        /// cold pipeline creation (bisecting a suspected cache bug); the cache is otherwise
        /// self-invalidating on any source / device / OS / compile-option change.
        pipeline_cache: bool = true,
    }
}

cfg_struct! {
    /// CPU backend knobs.
    CpuCfg / PartialCpuCfg {
        /// `INFR_CPU_MAX_SPINS`: spin-pool idle ceiling. Used to be a `OnceLock` memo; it is
        /// now hoisted to a `SpinPool` field at construction, so it costs nothing per call AND a
        /// second pool can hold a different value.
        max_spins: u32 = 32768,
        /// `INFR_CPU_SPINPOOL`: run jobs on the spin pool; off, they go through rayon.
        spinpool: bool = true,
        /// `INFR_CPU_REPACK_MIB`: repack-cache byte budget, in MiB.
        repack_mib: usize = 4096,
        /// `INFR_CPU_PREFILL_ROWS`: weight rows one prefill `Op::Linear` task holds while its
        /// token blocks pass over them (with [`CpuCfg::moe_blocking`], also one `Op::MoeFfn`
        /// expert GEMM task, up to its own rows), rounded down to the route's row group (eight
        /// rows on the grouped kernels) and at least one group. Unset: sized from the caches one
        /// compute thread gets (`infr_plat::cache`) on the packed GEMM, eight on the per-row
        /// kernels. Speed only: every blocking gives the same bits.
        prefill_rows: Option<usize> = None,
        /// `INFR_CPU_PREFILL_TOKENS`: tokens in one block of a prefill `Op::Linear` task (with
        /// [`CpuCfg::moe_blocking`], also of an `Op::MoeFfn` expert GEMM task), the activations
        /// it keeps in cache across its weight rows (at least one). Unset: sized from the caches,
        /// as [`CpuCfg::prefill_rows`].
        prefill_tokens: Option<usize> = None,
        /// `INFR_CPU_PREFILL_SPAN_TOKENS`: tokens one pass over the whole weight takes before the
        /// next pass starts, the activations every compute thread shares in the last-level cache
        /// (at least one). Unset: sized from the caches, as [`CpuCfg::prefill_rows`].
        prefill_span_tokens: Option<usize> = None,
        /// Cache-block the prefill `Op::MoeFfn` expert GEMMs as the prefill `Op::Linear` is
        /// ([`CpuCfg::prefill_rows`] and [`CpuCfg::prefill_tokens`], per bucket of the tokens
        /// routed to one expert; no span level). Speed only: every blocking gives the same bits.
        /// Off: on a Ryzen 9 9950X3D it gained on `infr bench`'s prompt, whose routing sends
        /// nearly every token to one expert, but not on real text (`docs/perf/cpu.md`, "MoE
        /// expert GEMMs"). No env key, like [`CpuCfg::reference`]:
        /// `--set kernels.cpu.moe_blocking=true` or the TOML file.
        moe_blocking: bool = false,
        /// Claim the prefill `Op::MoeFfn` expert GEMM tasks largest bucket first (longest
        /// processing time first) instead of in expert order. Speed only: every output is
        /// written by one task either way. Off: it lost on real text on a Ryzen 9 9950X3D
        /// (`docs/perf/cpu.md`, "MoE expert GEMMs"). No env key, like [`CpuCfg::reference`]:
        /// `--set kernels.cpu.moe_largest_first=true` or the TOML file.
        moe_largest_first: bool = false,
        /// The token tile of the packed AVX-512 VNNI GEMM (Q4_K, Q5_K, Q6_K prefill and MoE
        /// expert GEMMs): how many tokens one pass over a packed 8-row weight group feeds, `4`,
        /// `6` or `8` ([`PackedTile`]; any other value is a config error). Unset: eight
        /// (`docs/perf/cpu.md`, "Packed GEMM token tiles"). Speed only: every width gives the
        /// same bits. No env key, like [`CpuCfg::reference`]: `--set kernels.cpu.packed_tile=4`
        /// or the TOML file.
        packed_tile: Option<PackedTile> = None,
        /// `INFR_CPU_MAX_TIER`: the widest SIMD tier the CPU backend's kernels and
        /// `infr_core::math`'s slice functions may run (`scalar`; `avx2`, `avx512` or
        /// `avx512vnni` on x86-64; `dotprod` on aarch64: a [`crate::simd::SimdTier`] name; any
        /// other value is a config error) instead of the widest the CPU supports. A ceiling, not
        /// a demand: one above what the CPU has runs the CPU's widest, and so does another
        /// architecture's tier. A debug switch: every tier gives the same bits, so this changes
        /// only speed; it exists to run and test the narrow paths on a machine that has wider
        /// ones. PROCESS-WIDE: every CPU backend
        /// applies its value when it is built (unset = no ceiling), so the last backend built
        /// decides the tier for all of them.
        max_tier: Option<crate::simd::SimdTier> = None,
        /// The bit-reference kernel path (`CpuBackend::reference()`). Has NO env key and never
        /// had one — it is the model the rest of the campaign follows: a typed field on the
        /// owning struct, chosen by the caller.
        reference: bool = false,
        /// Keep the spin pool's threads (and the thread running the graph, for the walk) on one
        /// logical processor per allowed core, the OS still placing them among those, so no two
        /// of them share a core's SMT siblings. Only when the pool's threads fit one per allowed
        /// core; with more, the OS keeps every allowed logical processor. Never wider than the
        /// process's or the pool-building thread's affinity, read once when the pool is built. Where the platform has no placement (`infr_plat::cpu::spread_placement`,
        /// Windows only today) the OS places the threads whatever this says. No env key, like
        /// [`CpuCfg::reference`]: `--set kernels.cpu.core_spread=false` or the TOML file.
        core_spread: bool = true,
    }
}

cfg_struct! {
    /// Per-backend kernel tiers, plus the two backend-independent graph-shape gates.
    KernelCfg / PartialKernelCfg {
        subs {
            /// Vulkan (`infr-vulkan`).
            vulkan: VulkanCfg => PartialVulkanCfg,
            /// Metal (`infr-metal`).
            metal: MetalCfg => PartialMetalCfg,
            /// CPU (`infr-cpu`).
            cpu: CpuCfg => PartialCpuCfg,
        }
        leaves {
            /// `INFR_QKV_FUSE`. A GRAPH-shape knob in `infr-llama`, not a Vulkan one.
            qkv_fuse: bool = true,
            /// `INFR_GATED_RMSNORM`, ANDed with `caps.gated_rmsnorm` at the site.
            gated_rmsnorm: bool = true,
        }
    }
}

cfg_struct! {
    /// Speculative decode / MTP.
    SpecCfg / PartialSpecCfg {
        /// `INFR_MTP`.
        mtp: bool = false,
        /// `INFR_MTP_CKPT`.
        mtp_ckpt: bool = true,
        /// `INFR_MTP_REPRIME`. ANDed with [`SpecCfg::mtp_ckpt`] at the site (R5).
        mtp_reprime: bool = true,
        /// `INFR_MTP_DRAFT_CHAIN`.
        mtp_draft_chain: bool = true,
        /// `INFR_SPEC_DRAFT`: draft-model path.
        draft: Option<PathBuf> = None,
        /// `INFR_SPEC_K`: draft-length upper bound.
        k: usize = 6,
        /// `INFR_SPEC_DEBUG`.
        debug: bool = false,
        /// `INFR_DECODE_CHAIN`: decode iterations per submission.
        decode_chain: usize = 8,
        /// `INFR_GPU_DRAFT_PROB`.
        gpu_draft_prob: bool = true,
        /// `INFR_GPU_MTP_ACCEPT`.
        gpu_mtp_accept: bool = true,
        /// `INFR_GPU_ARGMAX`.
        gpu_argmax: bool = true,
        /// `INFR_GPU_SAMPLE`.
        gpu_sample: bool = true,
        /// `INFR_GPU_EMBED`.
        gpu_embed: bool = true,
    }
}

cfg_struct! {
    /// Multi-GPU splits and their host/P2P transport. Per-device configs are OUT OF SCOPE for
    /// this campaign — every backend in a multi-GPU process gets the SAME `Arc<Config>`.
    MultiCfg / PartialMultiCfg {
        /// `INFR_PIPELINE`: layer-split device list, minimum 2 devices.
        pipeline: Option<Vec<usize>> = None,
        /// `INFR_TENSOR_PARALLEL`: minimum 2 devices.
        tensor_parallel: Option<Vec<usize>> = None,
        /// `INFR_EXPERT_PARALLEL`: minimum **1** device — the three minimums differ, preserve them.
        expert_parallel: Option<Vec<usize>> = None,
        /// `INFR_PIPELINE_P2P`: move data GPU to GPU rather than through host RAM.
        pipeline_p2p: bool = true,
        /// `INFR_TP_P2P`.
        tp_p2p: bool = true,
        /// `INFR_EP_P2P`.
        ep_p2p: bool = true,
    }
}

/// The token tile of the CPU backend's packed AVX-512 VNNI GEMM ([`CpuCfg::packed_tile`]): how
/// many tokens one pass over a packed 8-row weight group feeds. A wider tile reads the group
/// fewer times per token and holds more accumulators; every width gives the same bits, since
/// each token's sums are its own.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PackedTile {
    /// Four tokens a pass.
    T4,
    /// Six tokens a pass.
    T6,
    /// Eight tokens a pass.
    T8,
}

impl PackedTile {
    /// Every width, narrowest first.
    pub const ALL: [PackedTile; 3] = [PackedTile::T4, PackedTile::T6, PackedTile::T8];

    /// The tokens one pass feeds.
    pub const fn tokens(self) -> usize {
        match self {
            PackedTile::T4 => 4,
            PackedTile::T6 => 6,
            PackedTile::T8 => 8,
        }
    }
}

impl std::str::FromStr for PackedTile {
    type Err = ();
    fn from_str(s: &str) -> Result<Self, ()> {
        let n: usize = s.trim().parse().map_err(|_| ())?;
        Self::ALL.into_iter().find(|t| t.tokens() == n).ok_or(())
    }
}

impl std::fmt::Display for PackedTile {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.tokens())
    }
}

/// How the Metal backend obtains **device** time per op.
///
/// Metal batches every op into one command buffer, so — unlike vulkan's timestamp queries —
/// per-op device time is never free there. Both non-`Off` modes cost
/// something, which is why this is a separate axis from [`ProfCfg::ops`] rather than implied by
/// it: turning per-op profiling on gets you host ENCODE time for free, and you opt in to paying
/// for device time.
///
/// This replaces `INFR_METAL_PROFILE`, which was three exact string literals masquerading as an
/// integer level (`=1` on, `=2` flush, `=3` counters — so `=20` meant "on, level unrecognized",
/// not "≥ 2"). Named modes cannot be misread that way.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MetalDeviceTime {
    /// No device timing: the profile reports host encode wall only. (Still a finding — a large
    /// encode share IS the per-op command-buffer overhead.)
    #[default]
    Off,
    /// Flush the batch after each op so its GPU wall is isolable. Costs the batching, and the
    /// decode replay tape re-executes tokens without walking ops, so this silently attributes a
    /// sample of one token on the decode path — prefer [`Counters`](Self::Counters).
    Flush,
    /// Stage-boundary timestamp counter samples: one encoder per op inside ONE command buffer, so
    /// the numbers are in-context with no per-op flush distortion. Disables the replay tape for
    /// the run. The honest per-op device mode.
    Counters,
}

impl std::str::FromStr for MetalDeviceTime {
    type Err = ();
    fn from_str(s: &str) -> Result<Self, ()> {
        match s.trim().to_ascii_lowercase().as_str() {
            "off" | "none" | "false" | "0" => Ok(Self::Off),
            "flush" => Ok(Self::Flush),
            "counters" | "counter" => Ok(Self::Counters),
            _ => Err(()),
        }
    }
}

impl std::fmt::Display for MetalDeviceTime {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Off => "off",
            Self::Flush => "flush",
            Self::Counters => "counters",
        })
    }
}

cfg_struct! {
    /// Profiling and timing output. Setting any of these from the config FILE is announced at
    /// startup.
    ///
    /// These names describe what each knob DOES. They used to not: `prof`, `prof2`,
    /// `prof2_shapes`, `prof_dec`, `prof_ops`, `prof_pf` were six names carrying no information
    /// about which of three unrelated features they belonged to, and five separate knobs
    /// (`prof`, `prof_dec`, `prof_pf`, `mtp_time`, `diffusion_time`) each turned on host-side
    /// stage timing for ONE pipeline — so "where does the wall time go" meant discovering four
    /// more switches after you found the first. Every key is now `INFR_PROF_*`, and the three
    /// features are three knobs: [`ops`](Self::ops) (per-op device profile),
    /// [`stages`](Self::stages) (host-side stage timing), [`vram`](Self::vram) (memory).
    ProfCfg / PartialProfCfg {
        /// `INFR_PROF_OPS`: per-op profiling on every backend — vulkan, metal and cpu. THE
        /// switch the backends gate on, through [`crate::prof::enabled`] (which also ANDs the
        /// warmup-suppression flag). See `docs/perf/playbook.md` § Profiling.
        ops: bool = false,
        /// `INFR_PROF_OP_SHAPES`: itemize per-op labels by SHAPE rather than folding a kind into
        /// one row. Vulkan-only refinement (it labels by kernel name, so the shared
        /// `op_label` shape itemizer does not apply); ANDed with [`ops`](Self::ops) at the site.
        op_shapes: bool = false,
        /// `INFR_PROF_STAGES`: host-side stage timing — prompt/decode throughput, the decode
        /// setup-vs-execute split, the per-chunk prefill build/compile/execute split, MTP verify
        /// time, and diffusion per-step phases. Each section prints only when its pipeline
        /// actually ran, so one switch covers every model class.
        stages: bool = false,
        /// `INFR_PROF_VRAM`: log live VRAM in use once the session is initialised, and on Vulkan
        /// a `vram checkpoint` line at backend open, after the weight load and context fit, at
        /// the session init's end, after the first forward and at the end of the run: the
        /// driver's budget and usage, the backend's own tally and their difference, the open pool
        /// blocks and their sub-allocated bytes, and the activation bytes, then the backend's
        /// live memory by Vulkan memory type and allocation kind beside the driver's usage.
        /// Every checkpoint also gives the live `VkDeviceMemory` object count (the backend's own
        /// blocks and allocations, P2P and UMA-probe imports included), and every forward
        /// logs a `vram forward N on <device>: live memory objects BEFORE -> AFTER, opened K, empty
        /// kept X MiB` line: the count read at the start and at the end of the backend's `execute`
        /// call alone, so readback and other allocations between forwards show up as a gap from
        /// one forward's AFTER to the next one's BEFORE, and a forward that opens and frees a
        /// block nets to 0; K is the blocks the pool made in the call, and X the bytes of the
        /// device-local empty blocks it holds after it. The lines suit
        /// single-sequence runs (`run`, `bench`), not `serve` with several slots. The last
        /// checkpoint gives the peaks over the forwards and the checkpoints. Memory hygiene, not
        /// timing.
        vram: bool = false,
        /// `INFR_PROF_DIFFUSION_TRACE`: per-step schedule/entropy trace for diffusion models.
        /// A sampler trace, not a timing measurement — [`stages`](Self::stages) covers the timing.
        diffusion_trace: bool = false,
        /// `INFR_PROF_OUT`: write the exit report as JSON to this path, in addition to stderr.
        /// (The BUILD-time host instrumentation is the `profile` cargo feature, not config.)
        out: Option<PathBuf> = None,
        /// `INFR_PROF_METAL_DEVICE_TIME`: how Metal obtains per-op DEVICE time. See
        /// [`MetalDeviceTime`].
        metal_device_time: MetalDeviceTime = MetalDeviceTime::Off,
        /// `INFR_PROF_METAL_DEBUG`: extra Metal profiler debug output.
        metal_debug: bool = false,
    }
}

impl ProfCfg {
    /// Does Metal need to flush after each op to isolate its GPU wall?
    pub fn metal_flush_per_op(&self) -> bool {
        self.metal_device_time == MetalDeviceTime::Flush
    }

    /// Does Metal need the stage-boundary timestamp counter set?
    pub fn metal_counters(&self) -> bool {
        self.metal_device_time == MetalDeviceTime::Counters
    }
}

cfg_struct! {
    /// Model acquisition from the HuggingFace hub (`infr pull`, and the auto-pull `infr run` and
    /// `infr serve` do when a model is missing).
    HubCfg / PartialHubCfg {
        /// `INFR_PULL_JOBS`: how many CONNECTIONS one model's download may use at the same time.
        ///
        /// A single HTTPS connection to the HF CDN is the ceiling, not the link, so a pull is
        /// worth spreading over several. Measured against `unsloth/DeepSeek-V3.2-GGUF`'s Q2_K
        /// shards (`curl` to `/dev/null`, 25 s per run): one connection sustained 8.8 MB/s, five
        /// sustained 78.7 MB/s — 15.7 MB/s EACH, so the per-connection rate went UP rather than
        /// down. Five were nowhere near the point where they start competing, which is why the
        /// default sits above five.
        ///
        /// The connections are spent on whatever the model gives them to do, and the setting
        /// deliberately does NOT say which:
        ///
        /// * a split model is `-NNNNN-of-MMMMM` shards, fetched one file per connection;
        /// * a model shipped as ONE file — `unsloth/DeepSeek-V3.2-GGUF`'s `UD-TQ1_0` is a single
        ///   161 GB GGUF — is split into byte ranges instead, fetched several at a time and
        ///   reassembled (measured on that object through `infr pull` itself, same 60-second
        ///   window: 11.4 MB/s at `1`, 80.5 MB/s at the default `8`; the whole 161 GB pull ran at
        ///   80.0 MB/s end to end);
        /// * files that start together split the connections left over between them;
        /// * and a connection freed by a finished file goes to the files still going, so the
        ///   last file of a shard set ends up on every connection — as long as it still has that
        ///   many 64 MiB ranges left to fetch; a file nearly done uses no more than its remaining
        ///   ranges. Every file larger than one range is fetched as ranges for that reason, even
        ///   one that starts with no connection to spare (on one connection it is still one
        ///   request).
        ///
        /// ONE number for both because the axes MULTIPLY: a per-file bound and a per-range bound
        /// of 8 each is 64 sockets on a repo whose file count is the publisher's choice
        /// (`DeepSeek-V3.2-REAP` ships 236 shards). Every in-flight transfer holds a socket, and
        /// each file holds a temp file and a progress LINE — a bar block taller than the terminal
        /// is the first of those to stop being free.
        ///
        /// `0` and `1` both mean strictly one connection, one file at a time. A FRESH download is
        /// then one request per file, with no probe — the pre-concurrency behaviour, and the value
        /// to set when a proxy or a metered link wants exactly one connection. A ranged partial
        /// already on disk (left by an interrupted run at a higher setting) is finished as ranges
        /// on that one connection rather than thrown away: one request per run of missing ranges,
        /// plus the probe `HEAD`.
        pull_jobs: usize = 8,
    }
}

cfg_struct! {
    /// Debug/poison/barrier switches. Setting any of these from the config FILE is announced at
    /// startup.
    DebugCfg / PartialDebugCfg {
        /// `INFR_DEBUG_BDA_CHUNK`.
        bda_chunk: bool = false,
        /// `INFR_DEBUG_COOPMAT`.
        coopmat: bool = false,
        /// `INFR_DEBUG_WIDE_DISPATCH`.
        wide_dispatch: bool = false,
        /// `INFR_DEBUG_CHAT`.
        chat: bool = false,
        /// `INFR_MOE_COUNTS_DEBUG`.
        moe_counts: bool = false,
        /// `INFR_MOE_COUNTS_DUMP`.
        moe_counts_dump: bool = false,
        /// `INFR_POISON_UNINIT`.
        poison_uninit: bool = false,
        /// `INFR_BARRIER`: record the compute barriers between dependent dispatches. Off only to
        /// see whether a result depends on them.
        barrier: bool = true,
        /// `INFR_FULL_BARRIER`.
        full_barrier: bool = false,
        /// `INFR_CPU_OP_HASH`: the CPU interpreter appends one line per tensor each op reads and
        /// writes to this file (backend, graph and op ordinals, the op's profiler label, the
        /// tensor's element count and an FNV-1a hash of its bits), so two runs that should agree
        /// can be diffed to the first op that does not. A bisecting aid; unset costs one branch
        /// per op. Backends in one process may share the file; separate processes must not.
        cpu_op_hash: Option<PathBuf> = None,
    }
}

cfg_struct! {
    /// `infr serve` process-level knobs. Per-request sampling is NOT here — it stays on
    /// `RequestCtx`.
    ServeCfg / PartialServeCfg {
        /// `INFR_API_KEYS`: the bearer tokens the HTTP API accepts, one per client (a "tenant"; see
        /// `prefix_cache_per_key`). In the environment and `--set` a comma-separated list, in the
        /// file a list. Unset, empty, or holding only empty entries means NO auth. An empty entry
        /// among others is dropped, not a key that matches an empty token.
        api_keys: Option<Vec<String>> = None,
        /// `INFR_SERVE_PREFIX_CACHE_PER_KEY`: partition the KV prefix cache per API key, so a
        /// request reuses only a prefix cached by a request with the same key. OFF by default, the
        /// cache is shared by every request.
        ///
        /// Shared, a request that reuses a prefix is answered faster and reports it in
        /// `usage.prompt_tokens_details.cached_tokens`, so a client can tell whether another
        /// client's conversation starts with a prefix it guessed. That is no concern for one user
        /// or one trust domain; with mutually distrustful clients, give each a key and turn this
        /// on. The price is cross-client reuse: a system prompt several keys send is prefilled
        /// once per key, and the slots are shared between keys, so one key's cached prefixes
        /// compete with every other's. Requires `api_keys`; the server refuses to start with this
        /// on and no key, since there is nothing to partition by.
        prefix_cache_per_key: bool = false,
        /// `INFR_SERVE_MAX_REPLY_TOKENS`: must be a positive integer, else the default.
        max_reply_tokens: u32 = 131_072,
        /// `INFR_REQUEST_TIMEOUT_SECS`: per-request wall-clock deadline, in seconds. `0` (the
        /// default) means NO deadline.
        ///
        /// OFF by default on purpose. `max_reply_tokens` bounds a request in TOKENS, which is a
        /// budget the client asked for; this bounds it in TIME, which the client did not. A
        /// deadline that fires mid-generation truncates a legitimate long reply — a slow model
        /// answering a hard prompt looks exactly like a stuck one from out here — so shipping a
        /// default would silently cut off answers that work today. It is the operator's explicit
        /// decision, made once they know their model's token rate and what a `--parallel` slot is
        /// worth to them.
        request_timeout_secs: u64 = 0,
        /// `INFR_SERVE_STATS_SECS`: how often `infr serve` logs its throughput line, in seconds.
        /// `0` switches the line off entirely.
        ///
        /// ON by default, unlike `request_timeout_secs`, because it changes nothing a client can
        /// observe — it is a log line, not a policy — and a server with no throughput signal is the
        /// state this knob exists to end. It is ACTIVITY-ONLY: an interval in which nothing
        /// happened emits nothing, so an idle server's log stays clean and the knob is only worth
        /// reaching for when the log itself is expensive.
        stats_interval_secs: u64 = 5,
        /// `INFR_SERVE_ALLOWED_HOSTS`: the host names a request's `Host` may carry, comma-separated
        /// in the environment, a list in a file. `*` turns the check off; an empty list is unset.
        /// An entry that is not a bare host name or address (a URL, a path, a `*.x` pattern) stops
        /// the server at startup.
        ///
        /// Unset, the check guards only a KEYLESS LOOPBACK server, and allows the loopback names
        /// (`localhost`, `*.localhost`, `127.0.0.1`, `[::1]`) and the bind host, on any port, and a
        /// request with no `Host`. That is DNS-rebinding protection: a web page whose hostname
        /// re-resolves to `127.0.0.1` is same-origin with the server and could otherwise drive
        /// it, but its requests carry its own hostname. A server with an API key, or one bound to
        /// a non-loopback address, has chosen its exposure and is not checked. Set, the listed
        /// names are allowed IN ADDITION to the loopback ones, and the check applies whatever the
        /// bind address or key — the reverse-proxy and custom-hostname case. `/health` is never
        /// checked.
        allowed_hosts: Option<Vec<String>> = None,
        /// `INFR_SERVE_SSE_KEEPALIVE_SECS`: how long a streamed reply may go quiet before the
        /// server sends an SSE comment line, in seconds. `0` sends none; an interval past the
        /// server's ceiling (`MAX_SSE_KEEPALIVE` in infr-server) is held to that ceiling.
        ///
        /// A long prefill or a grammar-forced tool call sends nothing until the first token, and a
        /// proxy with an idle timeout cuts a stream that has been silent too long. A comment line
        /// is ignored by every conforming SSE parser, so it keeps the connection alive without
        /// changing what the client reads. The default is axum's own keep-alive interval.
        sse_keepalive_secs: u64 = 15,
        /// `INFR_SERVE_MAX_BODY_BYTES`: the largest request body accepted, in bytes; a larger one
        /// is a `413`. Must be positive, else the default — which is axum's own default body
        /// limit, the limit this server applied before the knob existed.
        max_body_bytes: u64 = 2_097_152,
    }
}

/// Where a model's rope scaling comes from (`rope.scaling`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RopeScaling {
    /// Whatever the model file declares: no run-time scaling is added.
    #[default]
    File,
    /// Run-time YaRN over a file that declares none, from [`RopeCfg::scale`] and
    /// [`RopeCfg::yarn_orig_ctx`] (llama.cpp's `--rope-scaling yarn --rope-scale N
    /// --yarn-orig-ctx M`).
    Yarn,
}

impl std::str::FromStr for RopeScaling {
    type Err = ();
    fn from_str(s: &str) -> Result<Self, ()> {
        match s.trim().to_ascii_lowercase().as_str() {
            "file" => Ok(Self::File),
            "yarn" => Ok(Self::Yarn),
            _ => Err(()),
        }
    }
}

impl std::fmt::Display for RopeScaling {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::File => "file",
            Self::Yarn => "yarn",
        })
    }
}

/// A resolved run-time YaRN request: what [`RopeCfg::yarn_opt_in`] hands the model loader.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct YarnOptIn {
    /// The YaRN factor, above 1.
    pub factor: f32,
    /// The original context the ramp is computed for; `None` is the model's trained context.
    pub orig_ctx: Option<usize>,
}

cfg_struct! {
    /// Run-time rope scaling, for a model whose file declares none. The default leaves every
    /// model exactly as its file declares it.
    RopeCfg / PartialRopeCfg {
        /// `INFR_ROPE_SCALING`: `file` (the default) or `yarn`. A bad value in the environment is
        /// refused, so a typo cannot leave the file's rope in place unnoticed.
        scaling: RopeScaling = RopeScaling::File,
        /// `INFR_ROPE_SCALE`: the YaRN factor. Required, and above 1, with `scaling = yarn`;
        /// refused without it.
        scale: Option<f32> = None,
        /// `INFR_ROPE_YARN_ORIG_CTX`: the context the model was trained for, which YaRN's ramp
        /// is computed against. `None` is the model's trained context length. Refused without
        /// `scaling = yarn`.
        yarn_orig_ctx: Option<usize> = None,
    }
}

impl RopeCfg {
    /// The run-time YaRN this configuration asks for, `None` for `rope.scaling = file`.
    ///
    /// Errors, naming the key, when `scale` or `yarn_orig_ctx` is set without `yarn` (a typo must
    /// not silently do nothing), when `yarn` has no `scale` or one that is not a finite number
    /// above 1, or when `yarn_orig_ctx` is 0.
    pub fn yarn_opt_in(&self) -> Result<Option<YarnOptIn>, String> {
        if self.scaling == RopeScaling::File {
            if self.scale.is_some() {
                return Err("rope.scale is set but rope.scaling is not `yarn`".to_string());
            }
            if self.yarn_orig_ctx.is_some() {
                return Err("rope.yarn_orig_ctx is set but rope.scaling is not `yarn`".to_string());
            }
            return Ok(None);
        }
        let factor = self
            .scale
            .ok_or_else(|| "rope.scaling = yarn needs rope.scale".to_string())?;
        if !(factor.is_finite() && factor > 1.0) {
            return Err(format!(
                "rope.scale = {factor}: YaRN needs a finite factor above 1"
            ));
        }
        if self.yarn_orig_ctx == Some(0) {
            return Err("rope.yarn_orig_ctx = 0: expected a context length".to_string());
        }
        Ok(Some(YarnOptIn {
            factor,
            orig_ctx: self.yarn_orig_ctx,
        }))
    }
}

cfg_struct! {
    /// The whole resolved configuration. Build it once (in `main()`, or by a library caller),
    /// wrap it in an `Arc`, and hand it to the backends and sessions. There is deliberately NO
    /// global (R4) and no interior mutability: a `Config` is a value.
    Config / PartialConfig {
        subs {
            /// Device selection and batch shape.
            device: DeviceCfg => PartialDeviceCfg,
            /// Process-default sampling.
            sampling: SamplingCfg => PartialSamplingCfg,
            /// KV cache.
            kv: KvCfg => PartialKvCfg,
            /// Weight/expert paging.
            paging: PagingCfg => PartialPagingCfg,
            /// Per-backend kernel tiers.
            kernels: KernelCfg => PartialKernelCfg,
            /// Speculative decode / MTP.
            spec: SpecCfg => PartialSpecCfg,
            /// Multi-GPU.
            multi: MultiCfg => PartialMultiCfg,
            /// Profiling.
            prof: ProfCfg => PartialProfCfg,
            /// Server.
            serve: ServeCfg => PartialServeCfg,
            /// Model acquisition from the HuggingFace hub.
            hub: HubCfg => PartialHubCfg,
            /// Run-time rope scaling for a model whose file declares none.
            rope: RopeCfg => PartialRopeCfg,
            /// Debug switches.
            debug: DebugCfg => PartialDebugCfg,
        }
        leaves {}
    }
}

// ── loading ──────────────────────────────────────────────────────────────────

/// Anything that can stop a `Config` from resolving.
#[derive(Debug, thiserror::Error)]
pub enum ConfigError {
    /// The config file could not be read.
    #[error("config file {path}: {source}")]
    Io {
        /// The file we tried to read.
        path: PathBuf,
        /// The underlying I/O error.
        #[source]
        source: std::io::Error,
    },
    /// `--config <PATH>` named a file that does not exist. (An ABSENT default-location file is a
    /// no-op, never an error — only an explicitly-requested one is.)
    #[error("config file {0} does not exist")]
    Missing(PathBuf),
    /// The file is not valid TOML.
    #[error("config file {path}: {message}")]
    Toml {
        /// The file we tried to parse.
        path: PathBuf,
        /// The parser's message.
        message: String,
    },
    /// A KNOWN key was given a value that does not parse into its type, or (after the layers are
    /// merged) one outside its accepted range. Hard error in the file layer and in `--set`; the
    /// env layer reports its own parse failures as [`ConfigError::Env`].
    #[error("config `{path}`: {message}")]
    Value {
        /// The dotted config path.
        path: String,
        /// What was wrong with the value.
        message: String,
    },
    /// `--set` named a path that does not exist. Unlike the file layer (which warns and ignores),
    /// this is a HARD error: it was typed for this run, and ignoring it silently would give a
    /// wrong result with no second chance to notice.
    #[error("unknown config path `{path}`{}", .suggestion.as_ref().map(|s| format!(" — did you mean `{s}`?")).unwrap_or_default())]
    UnknownPath {
        /// The path the user typed.
        path: String,
        /// The nearest known path, if one is close enough.
        suggestion: Option<String>,
    },
    /// The same `--set` path was given twice. Not a silent last-wins.
    #[error("`--set {path}=` given more than once")]
    DuplicateSet {
        /// The repeated path.
        path: String,
    },
    /// An environment variable held a value the engine rejects: a number, size or MiB count that
    /// does not parse, a bad device list, `INFR_SUBMIT_DISPATCHES`, `INFR_TUNE` and the other keys
    /// `manifest::BadValue::Error` marks.
    #[error("{key}: {message}")]
    Env {
        /// The `INFR_*` variable.
        key: &'static str,
        /// Why it was rejected — the wording matches the pre-config error text.
        message: String,
    },
}

impl Config {
    /// Fold `layers` (LOWEST precedence first) over [`Config::default`].
    ///
    /// `load_from_layers(&[])` is exactly `Config::default()` — the property
    /// `default_config_matches_documented_defaults` pins.
    pub fn load_from_layers(layers: &[PartialConfig]) -> Config {
        let mut merged = PartialConfig::default();
        for layer in layers {
            merged.merge(layer.clone());
        }
        let mut cfg = Config::default();
        // Any layer (file, env, CLI) that named the key counts; the field is set here from the
        // merge, not through a layer of its own.
        let overflow_specified = merged.is_path_set("kv.overflow");
        merged.apply(&mut cfg);
        cfg.kv.overflow_specified = overflow_specified;
        cfg
    }

    /// [`Config::load_from_layers`], then refuse a merged value outside its accepted range.
    ///
    /// The fold itself stays infallible so `load_from_layers(&[]) == Config::default()` holds for
    /// callers that build a config by hand; every route that turns user input into a `Config`
    /// ([`Config::load`], [`Config::load_from_env`]) goes through this instead.
    pub fn resolve(layers: &[PartialConfig]) -> Result<Config, ConfigError> {
        let cfg = Config::load_from_layers(layers);
        cfg.sampling.validate()?;
        cfg.kernels.vulkan.validate()?;
        Ok(cfg)
    }

    /// Resolve the four layers: `Default` < file < env < CLI.
    ///
    /// Reads the process environment (through [`ConfigLayer::env`]) and the filesystem; every
    /// other entry point in this module is pure, so the tests never need either.
    pub fn load(overrides: &ConfigOverrides) -> Result<Config, ConfigError> {
        let (file_layer, file_path) = ConfigLayer::file(overrides.config_path.as_deref())?;
        let env_layer = ConfigLayer::env()?;
        let cli_layer = ConfigLayer::cli(overrides)?;
        let cfg = Config::resolve(&[file_layer.clone(), env_layer, cli_layer])?;
        // The file MAY set the diagnostic knobs, but it has to say so — otherwise
        // "why is my server printing timings" is unanswerable from the command line.
        if let Some(path) = &file_path {
            if let Some(line) = announce_file_diagnostics(&file_layer, path) {
                tracing::info!("{line}");
            }
        }
        Ok(cfg)
    }

    /// The `Default` < environment fold, with no file and no CLI layer.
    ///
    /// For `CpuBackend::new` / `CpuBackend::reference`, the env-sourced twins of
    /// `new_with`/`reference_with` that a library caller may legitimately want.
    ///
    /// It is NOT `Config::load`: no file layer (these knobs were env-only before the migration, so
    /// reading a file here would ADD behaviour, and the diagnostics banner would print twice).
    ///
    /// Fallible, like [`Config::load`]: an `INFR_*` value the engine rejects (a malformed number,
    /// size or MiB count, a bad device list, `INFR_TUNE`) is an error the caller propagates.
    /// Falling back to the defaults would silently drop the limit the user tried to set.
    pub fn load_from_env() -> Result<Config, ConfigError> {
        let layer = ConfigLayer::env()?;
        Config::resolve(&[layer])
    }

    /// Every dotted config path, in declaration order. The TOML schema, `--set`'s path set and
    /// the manifest's `path` column are all checked against THIS list.
    pub fn all_paths() -> Vec<String> {
        let mut out = Vec::new();
        Config::collect_paths("", &mut out);
        out
    }
}

impl SamplingCfg {
    /// Refuse a value the sampler would silently misread (`NaN` temperature samples at 1, `NaN`
    /// top-p never cuts). Runs on the merged config, so a value from the file, the environment, a
    /// flag or `--set` is checked by the same code.
    pub fn validate(&self) -> Result<(), ConfigError> {
        let in_range = |path: &str, v: f32, range: &std::ops::RangeInclusive<f32>| {
            if range.contains(&v) {
                Ok(())
            } else {
                Err(ConfigError::Value {
                    path: path.to_string(),
                    message: format!(
                        "must be between {} and {}, got {v}",
                        range.start(),
                        range.end()
                    ),
                })
            }
        };
        in_range("sampling.temp", self.temp, &TEMPERATURE_RANGE)?;
        in_range("sampling.top_p", self.top_p, &TOP_P_RANGE)
    }
}

/// The smallest BDA chunk cap accepted by config validation (`0` and `1` are refused from every
/// source: environment, config file, and `--set`).
pub const MIN_BDA_CHUNK_SIZE: u64 = 2;

impl VulkanCfg {
    /// Refuse a BDA chunk cap below [`MIN_BDA_CHUNK_SIZE`] (`0` or `1`). Runs on the merged config
    /// so the file and `--set` paths enforce the same lower bound as the environment layer.
    pub fn validate(&self) -> Result<(), ConfigError> {
        let check = |path: &str, cap: Option<u64>| {
            if let Some(n) = cap.filter(|&n| n < MIN_BDA_CHUNK_SIZE) {
                return Err(ConfigError::Value {
                    path: path.to_string(),
                    message: format!("expected a cap of at least {MIN_BDA_CHUNK_SIZE}, got {n}"),
                });
            }
            Ok(())
        };
        check("kernels.vulkan.bda_chunk_elems", self.bda_chunk_elems)?;
        check("kernels.vulkan.bda_chunk_bytes", self.bda_chunk_bytes)
    }
}

/// The one line printed when a config FILE moved a `prof.*` / `debug.*` knob off its default.
/// Returns `None` when the file set no diagnostics. Split out from
/// [`Config::load`] so it is testable without capturing stderr.
pub fn announce_file_diagnostics(file_layer: &PartialConfig, path: &Path) -> Option<String> {
    let defaults = Config::default();
    let mut applied = Config::default();
    file_layer.clone().apply(&mut applied);
    let changed: Vec<String> = Config::all_paths()
        .into_iter()
        .filter(|p| p.starts_with("prof.") || p.starts_with("debug."))
        .filter(|p| file_layer.is_path_set(p) && applied.path_value(p) != defaults.path_value(p))
        .map(|p| format!("{p} = {}", applied.path_value(&p).unwrap_or_default()))
        .collect();
    if changed.is_empty() {
        return None;
    }
    Some(format!(
        "[infr] config: {} changed diagnostics: {}",
        path.display(),
        changed.join(", ")
    ))
}

/// Warn, once per process, about each set `INFR_*` variable that nothing reads: a misspelt or
/// removed one would otherwise change nothing without a word.
fn warn_unknown_env() {
    static WARNED: std::sync::Once = std::sync::Once::new();
    WARNED.call_once(|| {
        for name in unknown_env_names(std::env::vars_os().map(|(name, _)| name)) {
            let message = format!("{name} is not a setting infr knows; it is ignored");
            if tracing::dispatcher::has_been_set() {
                tracing::warn!("{message}");
            } else {
                // print-ok: a test or gate run installs no subscriber, and must still say it
                eprintln!("warning: {message}");
            }
        }
    });
}

/// The `INFR_*` names among `set` that are neither a config key's variable nor a test, probe or
/// build variable, sorted.
fn unknown_env_names(set: impl Iterator<Item = std::ffi::OsString>) -> Vec<String> {
    let known = |name: &str| {
        name.contains("_TEST_")
            || manifest::KEYS.iter().any(|key| key.env == name)
            || manifest::NOT_MIGRATED.iter().any(|(env, _)| *env == name)
    };
    let mut unknown: Vec<String> = set
        .filter_map(|name| name.into_string().ok())
        .filter(|name| name.starts_with("INFR_") && !known(name))
        .collect();
    unknown.sort_unstable();
    unknown
}

/// The four layer parsers. Each returns a [`PartialConfig`] — never a resolved `Config` — so the
/// fold, not the parser, decides precedence.
pub struct ConfigLayer;

impl ConfigLayer {
    /// The config-file layer, resolved through the 3-step lookup (`--config <PATH>` →
    /// `./infr.toml` → `$XDG_CONFIG_HOME/infr/config.toml`, else `~/.config/infr/config.toml`).
    /// First existing file wins; there is no merging across files.
    ///
    /// Returns the layer AND the file it came from (`None` = no file found, which is a no-op, not
    /// an error). Unknown keys are warned about on stderr and ignored.
    pub fn file(explicit: Option<&Path>) -> Result<(PartialConfig, Option<PathBuf>), ConfigError> {
        file::load(explicit)
    }

    /// The environment layer, over the REAL process environment.
    ///
    /// This thin wrapper is the only impure entry point; [`env::parse`] takes an injected reader,
    /// so tests drive it with a `HashMap` and never touch the process environment.
    pub fn env() -> Result<PartialConfig, ConfigError> {
        warn_unknown_env();
        env::parse(&|k| std::env::var(k).ok())
    }

    /// The CLI layer: bespoke flags plus `--set <config.path>=<value>`.
    pub fn cli(overrides: &ConfigOverrides) -> Result<PartialConfig, ConfigError> {
        cli::parse(overrides)
    }
}

/// Parse a multi-GPU device spec (`Vulkan0,Vulkan1,…`; a bare index `N` is also accepted) into
/// physical device indices, requiring at least `min` of them.
///
/// **The ONE copy of this grammar.** It used to exist twice — here (behind
/// `ConfigValue for Vec<usize>`) and as `infr_llama::seam::parse_device_spec` — which was
/// precisely the drift class this campaign removed. The seam's copy, and the `parse_device_list`
/// `var_os` wrapper around it, were deleted; the env layer, the TOML file and `--set` all come
/// here.
///
/// `min` is the per-knob minimum device count — `INFR_PIPELINE`/`INFR_TENSOR_PARALLEL` need 2,
/// `INFR_EXPERT_PARALLEL` needs 1, and those three minimums are NOT the same (R1). `0` skips the
/// check entirely, which is what the `--set`/TOML value grammar wants: a count bound is policy and
/// belongs to the consumer (R5), while the env layer applies it because it must reproduce today's
/// loud error.
///
/// Empty and whitespace-only segments are skipped (`" 0 , 1 ,2, "` is three devices), matching the
/// pre-config seam parser byte for byte. The error text names no key: the caller prefixes it with
/// the `INFR_*` variable or the dotted path the spec came from.
pub fn parse_device_spec(spec: &str, min: usize) -> Result<Vec<usize>, String> {
    let devs: Vec<usize> = spec
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|part| {
            part.strip_prefix("Vulkan")
                .unwrap_or(part)
                .parse::<usize>()
                .map_err(|_| format!("'{part}' is not VulkanN or a device index"))
        })
        .collect::<Result<_, _>>()?;
    if devs.len() < min {
        return Err(format!(
            "needs >={min} device(s) for a real split (got '{spec}'); unset it to run single-device"
        ));
    }
    Ok(devs)
}

/// The part of a raw `device.dev` spec (`INFR_DEV`, `--dev`) that names a Vulkan device: the spec
/// trimmed, or `None` when it is unset, empty, or names another backend (`metal` or `cpu`, in any
/// case). What is left is a Vulkan index to `infr-vulkan`'s resolver (`VulkanN` or a bare `N`; an
/// unparseable one is its hard error). That resolver and the test kit's "a Vulkan device was
/// named" check (`infr_testkit::gpu_or_skip`) both decide through this, so they cannot disagree.
pub fn vulkan_dev_spec(spec: Option<&str>) -> Option<&str> {
    let s = spec?.trim();
    let other_backend = s.eq_ignore_ascii_case("metal") || s.eq_ignore_ascii_case("cpu");
    (!s.is_empty() && !other_backend).then_some(s)
}

/// The closest known config path to `typo`, for a did-you-mean suggestion. `None` when nothing is
/// close enough to be worth guessing.
pub(crate) fn suggest_path(typo: &str) -> Option<String> {
    let paths = Config::all_paths();
    let mut best: Option<(usize, String)> = None;
    for p in paths {
        let d = edit_distance(typo, &p);
        if best.as_ref().is_none_or(|(bd, _)| d < *bd) {
            best = Some((d, p));
        }
    }
    // A third of the typed length, floored at 2 — enough for a transposed pair or a dropped
    // segment character, not enough to suggest an unrelated knob.
    let budget = (typo.len() / 3).max(2);
    best.filter(|(d, _)| *d <= budget).map(|(_, p)| p)
}

/// Plain Levenshtein distance over bytes (paths are ASCII).
fn edit_distance(a: &str, b: &str) -> usize {
    let (a, b) = (a.as_bytes(), b.as_bytes());
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    let mut cur = vec![0usize; b.len() + 1];
    for i in 1..=a.len() {
        cur[0] = i;
        for j in 1..=b.len() {
            let sub = prev[j - 1] + usize::from(a[i - 1] != b[j - 1]);
            cur[j] = sub.min(prev[j] + 1).min(cur[j - 1] + 1);
        }
        std::mem::swap(&mut prev, &mut cur);
    }
    prev[b.len()]
}
