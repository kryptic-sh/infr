//! Kernel tiers and tuning of each backend.

use std::path::PathBuf;

use super::partial::cfg_struct;
use super::{ConfigError, TuneMap};
use crate::SizeSpec;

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
        /// `INFR_COOPMAT`. ANDed with [`VulkanCfg::f16`] at the probe: with `f16` off, coopmat
        /// is off regardless.
        coopmat: bool = true,
        /// `INFR_F8_PREPACK`.
        f8_prepack: bool = false,
        /// `INFR_I8_ROW_SCALE`.
        i8_row_scale: bool = false,
        /// `INFR_F16`.
        f16: bool = true,
        /// `INFR_I8_DOT`.
        i8_dot: bool = true,
        /// `INFR_FORCE_WAVE64`: a TESTING knob. Run native 64-lane subgroups (every pipeline pinned
        /// to subgroup 64, cooperative matrix off) on a device that could pin 32, so the path
        /// wave64-only GPUs (AMD GCN) take can be exercised on RDNA.
        /// Refuses the device if it cannot pin 64. Never faster: leave it off.
        force_wave64: bool = false,
        /// `INFR_SUBGROUP_WIDTH`: opt-in subgroup width override (`4`, `8`, `16`, `32`, or `64`).
        /// Required to opt in to untested width-4-only devices (`4`), and forces a supported
        /// narrower width (`4`, `8`, `16`) or native `64` on a device whose range includes it.
        /// Refuses the device if it cannot pin the requested width.
        subgroup_width: Option<u32> = None,

        /// `INFR_MMV`.
        mmv: bool = true,
        /// `INFR_MROW`.
        mrow: bool = true,

        /// `INFR_DELTA_STRIDED`. Read by `infr-llama`'s runner, which emits the strided
        /// `Op::DeltaNet` for decode and prefill, only on a backend reporting
        /// `Backend::deltanet_strided`.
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
        /// `INFR_MOE_SM_POOL`: take the small-batch MoE path's scratch buffers from a pool.
        moe_sm_pool: bool = true,
        /// `INFR_SEAM_REPLAY`: record a decode once and replay it. Read by the Vulkan adapter,
        /// the Metal backend and the llama runner.
        replay: bool = true,
        /// `INFR_GPU_POS`. Also read in `infr-llama`'s runner.
        gpu_pos: bool = true,
        /// `INFR_FUSE_ADD` — reaches the shared fusion pass as
        /// `FusionCfg.linear_add.enabled`, not as a direct read.
        fuse_add: bool = true,
        /// `INFR_FUSE_SOFTCAP` — reaches the shared fusion pass as
        /// `FusionCfg.softcap.enabled`, not as a direct read.
        fuse_softcap: bool = true,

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
    /// Metal kernel-tier selection.
    ///
    /// Metal runs only on Apple hardware: elsewhere `infr-metal` is checked by a cross-target
    /// clippy (`--target aarch64-apple-darwin`), and macOS CI runs it.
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
        /// `INFR_METAL_SMM`: register-tiled `simdgroup_float8x8` quantized `Linear` for 4 to 16
        /// rows with `in_f` divisible by 64.
        smm: bool = true,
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
        /// `INFR_METAL_DELTANET`: the on-device `Conv1dSilu`, `ShortConv` and `DeltaNet` arms. Off,
        /// a graph with those ops also leaves the decode replay.
        deltanet: bool = true,
        /// `INFR_METAL_MOE`: the on-device `MoeFfn` arm. Off, a graph with that op also leaves the
        /// decode replay.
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
        /// `INFR_CPU_MAX_SPINS`: spin-pool idle ceiling. Read once, when a `SpinPool` is built,
        /// so it costs nothing per call and a second pool can hold a different value.
        max_spins: u32 = 32768,
        /// `INFR_CPU_SPINPOOL`: run jobs on the spin pool; off, they go through rayon.
        spinpool: bool = true,
        /// `INFR_CPU_FUSE`: enable strictly bit-identical CPU op fusion (activation quantization
        /// caching and norm/activation/linear/residual fusions). Off, every op runs standalone.
        fuse: bool = true,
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
        /// architecture's tier. A debug switch to run and test the narrow paths on a machine that
        /// has wider ones. It changes speed, and the bits only of F16 and BF16 weights' dots
        /// outside reference mode: those from `avx512` up are 16 lanes wide and sum in another
        /// order than the narrower ones. PROCESS-WIDE: every CPU backend
        /// applies its value when it is built (unset = no ceiling), so the last backend built
        /// decides the tier for all of them.
        max_tier: Option<crate::simd::SimdTier> = None,
        /// The bit-reference kernel path (`CpuBackend::reference()`). Has NO env key: it is
        /// chosen by the caller.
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
    /// Per-backend kernel tiers, plus the backend-independent graph-shape gates.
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
            /// `INFR_EXP_SPARSE_SC`: EXPERIMENTAL. DiffusionGemma's self-conditioning soft-embed
            /// takes only each row's top-`EXP_SPARSE_SC_K` probabilities (`Op::ExpSparseSoft`,
            /// gathering those embedding rows) instead of the dense `[canvas, vocab]` softmax +
            /// `sc_embT` GEMM. Off by default; not what the reference computes (the error is
            /// bounded by the dropped mass times the largest embedding row norm, reported each
            /// step). No tuning-table row selects it.
            exp_sparse_sc: bool = false,
            /// `INFR_EXP_DEVICE_STEP_LOOP`: EXPERIMENTAL. DiffusionGemma's entropy-bound step loop
            /// runs its acceptance, renoise choice, canvas update and stop test in the backend's
            /// canvas-step kernel (`Backend::canvas_step`, Vulkan's `dg_canvas_step.comp` where the
            /// device has `shaderFloat64`) and enqueues step `s + 1` before the host reads step
            /// `s`'s stop flag, discarding the speculative step on a stop. Off by default: measured
            /// net ~0 on a full-schedule bench, and the one wasted speculative step per block costs
            /// more than the host work it removes on a block that stops early (a 7-step block ran 8
            /// steps: decode 65.7 → 59.4 tok/s, −9.6%). No tuning-table row selects it.
            exp_device_step_loop: bool = false,
        }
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
    pub const ALL: [Self; 3] = [Self::T4, Self::T6, Self::T8];

    /// The tokens one pass feeds.
    pub const fn tokens(self) -> usize {
        match self {
            Self::T4 => 4,
            Self::T6 => 6,
            Self::T8 => 8,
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

/// The smallest BDA chunk cap accepted by config validation (`0` and `1` are refused from every
/// source: environment, config file, and `--set`).
pub const MIN_BDA_CHUNK_SIZE: u64 = 2;

/// The valid values for [`VulkanCfg::subgroup_width`].
pub const VALID_SUBGROUP_WIDTHS: [u32; 5] = [4, 8, 16, 32, 64];

impl VulkanCfg {
    /// Refuse a BDA chunk cap below [`MIN_BDA_CHUNK_SIZE`] (`0` or `1`) and an invalid
    /// `subgroup_width`. Runs on the merged config so the file and `--set` paths enforce the same
    /// rules as the environment layer.
    pub fn validate(&self) -> Result<(), ConfigError> {
        if let Some(w) = self.subgroup_width
            && !VALID_SUBGROUP_WIDTHS.contains(&w)
        {
            return Err(ConfigError::Value {
                path: "kernels.vulkan.subgroup_width".to_string(),
                message: format!("expected one of 4, 8, 16, 32, 64, got {w}"),
            });
        }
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
