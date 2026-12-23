//! Profiling output and debug switches.

use std::path::PathBuf;

use super::partial::cfg_struct;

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
