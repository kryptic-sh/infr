//! Per-device tuning parameters for the Vulkan kernels: ONE place that says which hardware-shaped
//! number each kernel family runs with on this device, and why.
//!
//! - `families` declares every parameter: its family, kind, type and range, the qualifier axis
//!   it is keyed on, and its generic default as a function of the device's [`DeviceFacts`].
//! - `table.toml` (compiled in) holds tuned VALUES as rows that match device classes or specific
//!   devices, each with its provenance. A user's tuning file uses the same schema
//!   (`kernels.vulkan.tuning.file`).
//! - `resolve` layers them, per parameter: generic default, class rows, device rows, the user's
//!   tuning file, config, environment, command line — the last level that sets a value wins.
//! - [`report`] prints the result (`infr tune show` / `infr tune list`) and its short hash, which
//!   the device banner carries.
//!
//! The set is resolved ONCE, when the backend is created, into the typed `Tuning` struct the
//! kernels read by field; nothing on a dispatch path looks a parameter up by name.

pub(crate) mod families;
pub(crate) mod ladder;
pub mod report;
pub(crate) mod resolve;
pub(crate) mod table;
mod width;

#[cfg(test)]
mod classes;
#[cfg(test)]
pub(crate) mod tests;

pub use families::parse_bool;
pub use report::{ParamReport, RowReport, TuningReport};
pub use table::{DefaultAuditCandidate, RedundantDefault, TableAudit, audit_builtin_table};

use crate::caps::DeviceArch;
use ash::vk;

/// Each fixture device of the table (`fixtures.toml`), by id, with what the built-in table and the
/// generic defaults resolve on it: for the tests of other crates, so that none repeats how a row
/// matches a device.
///
/// # Errors
///
/// Returns the resolver's message when a fixture cannot be resolved.
#[doc(hidden)]
pub fn builtin_fixture_reports() -> Result<Vec<(&'static str, TuningReport)>, String> {
    let cfg = infr_core::config::Config::default();
    table::builtin_fixtures()
        .iter()
        .map(|(id, facts)| {
            let resolved = resolve::resolve_with_file_quiet(facts, &cfg, None)?;
            Ok((id.as_str(), resolved.report))
        })
        .collect()
}

/// What the tuning table may know about a device: everything its rows can match on and every
/// fact a generic default is derived from. Gathered once, at backend creation, from what the
/// backend already probed — no query of its own.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeviceFacts {
    /// `VkPhysicalDeviceProperties::deviceName`.
    pub name: String,
    /// PCI vendor id.
    pub vendor_id: u32,
    /// PCI device id.
    pub device_id: u32,
    /// The driver id's Vulkan name (`AMD_PROPRIETARY`, `MESA_RADV`, …), `None` when the driver
    /// reports none (pre-1.2).
    pub driver: Option<String>,
    /// `VkPhysicalDeviceProperties::driverVersion`, raw (its encoding is the vendor's).
    pub driver_version: u32,
    /// The architecture bucket's name (`AmdRdna3`, `IntelXe2`, …, `Other` when unidentified).
    pub arch: &'static str,
    /// An integrated GPU.
    pub integrated: bool,
    /// Shader cores (AMD CUs, NVIDIA SMs, Intel Xe-cores); 0 = unknown.
    pub compute_units: u32,
    /// The subgroup range as the kernels see it (`[64, 64]` on the wave64 path).
    pub subgroup_min: u32,
    pub subgroup_max: u32,
    /// The device runs native 64-lane subgroups (wave64-only GCN or forced via `force_wave64`).
    pub wave64: bool,
    /// `maxComputeSharedMemorySize`, bytes.
    pub max_shared_memory: u32,
    /// The 16x16x16 f16 cooperative-matrix kernels are live (`Capabilities::f16_coopmat`, after
    /// any forced mask such as `INFR_COOPMAT=0` and the wave64 path's coopmat-off rule).
    pub matrix_units: bool,
    /// The driver reports packed signed 4x8-bit dot products as accelerated
    /// (`integerDotProduct4x8BitPackedSignedAccelerated`): `false` where the int8 dot the
    /// kernels use is emulated in ALU, as on GCN under RADV.
    pub dot_accelerated: bool,
}

impl DeviceFacts {
    /// A device whose work per dispatch is slow enough that a whole first forward in one submit
    /// can outlast a driver's job timeout (issue 94's RX 580): a wave64-only part, or one with
    /// neither matrix units nor an accelerated int8 dot.
    pub fn slow_class(&self) -> bool {
        self.wave64 || (!self.matrix_units && !self.dot_accelerated)
    }

    /// A device a driver's watchdog is known to reset under long work: an integrated GPU, or one
    /// in the slow class. It gets the tight default of `submit.budget_ms` (`crate::work`).
    pub fn reset_prone(&self) -> bool {
        self.integrated || self.slow_class()
    }

    /// The vendor's short name, as a row's `match.vendor` spells it.
    pub fn vendor(&self) -> &'static str {
        vendor_name(self.vendor_id)
    }
}

/// `amd` / `intel` / `nvidia`, or `other` for any vendor id the table has no name for.
pub(crate) fn vendor_name(vendor_id: u32) -> &'static str {
    match vendor_id {
        crate::caps::VENDOR_AMD => "amd",
        crate::caps::VENDOR_INTEL => "intel",
        crate::caps::VENDOR_NVIDIA => "nvidia",
        _ => "other",
    }
}

/// A driver id's Vulkan enumerant name (`AMD_PROPRIETARY`), as rows and fixtures spell it.
pub(crate) fn driver_name(id: vk::DriverId) -> String {
    format!("{id:?}")
}

/// The architecture bucket's name, as rows and fixtures spell it.
pub(crate) fn arch_name(a: DeviceArch) -> &'static str {
    match a {
        DeviceArch::Other => "Other",
        DeviceArch::AmdGcn => "AmdGcn",
        DeviceArch::AmdRdna1 => "AmdRdna1",
        DeviceArch::AmdRdna2 => "AmdRdna2",
        DeviceArch::AmdRdna3 => "AmdRdna3",
        DeviceArch::AmdRdna4 => "AmdRdna4",
        DeviceArch::IntelXe1 => "IntelXe1",
        DeviceArch::IntelXe2 => "IntelXe2",
        DeviceArch::NvidiaPreTuring => "NvidiaPreTuring",
        DeviceArch::NvidiaTuring => "NvidiaTuring",
        DeviceArch::NvidiaAmpere => "NvidiaAmpere",
        DeviceArch::NvidiaAda => "NvidiaAda",
        DeviceArch::NvidiaBlackwell => "NvidiaBlackwell",
    }
}

/// [`arch_name`]'s inverse.
pub(crate) fn arch_from_name(s: &str) -> Option<DeviceArch> {
    [
        DeviceArch::Other,
        DeviceArch::AmdGcn,
        DeviceArch::AmdRdna1,
        DeviceArch::AmdRdna2,
        DeviceArch::AmdRdna3,
        DeviceArch::AmdRdna4,
        DeviceArch::IntelXe1,
        DeviceArch::IntelXe2,
        DeviceArch::NvidiaPreTuring,
        DeviceArch::NvidiaTuring,
        DeviceArch::NvidiaAmpere,
        DeviceArch::NvidiaAda,
        DeviceArch::NvidiaBlackwell,
    ]
    .into_iter()
    .find(|&a| arch_name(a) == s)
}

/// The quant formats the `mmv_mw.decode_int8` parameter is qualified by, in its storage order,
/// with the qualifier spelling a key uses (`mmv_mw.decode_int8@q4_k`): every format with an int8
/// decode arm.
pub(crate) const MMV_MW_DTYPES: &[(&str, infr_core::DType)] = {
    use infr_core::DType::*;
    &[
        ("q4_k", Q4K),
        ("q6_k", Q6K),
        ("q2_k", Q2K),
        ("q3_k", Q3K),
        ("q5_k", Q5K),
        ("q8_0", Q8_0),
        ("q4_0", Q4_0),
        ("q5_0", Q5_0),
        ("q4_1", Q4_1),
        ("q5_1", Q5_1),
        ("iq4_nl", Iq4Nl),
        ("iq4_xs", Iq4Xs),
        ("q2_0", Q2_0),
        ("pq2_0", Pq2_0),
        ("q1_0", Q1_0),
        ("pq1_0", Pq1_0),
        ("tq1_0", Tq1_0),
        ("ptq1_0", Ptq1_0),
        ("mxfp4", Mxfp4),
        ("nvfp4", Nvfp4),
        ("tq2_0", Tq2_0),
        ("iq2_xxs", Iq2Xxs),
        ("iq2_xs", Iq2Xs),
        ("iq2_s", Iq2S),
        ("iq3_xxs", Iq3Xxs),
        ("iq3_s", Iq3S),
        ("iq1_s", Iq1S),
        ("iq1_m", Iq1M),
    ]
};

/// The quant formats the `gemm.mmq_lo` parameter is qualified by, in its storage order, with the
/// qualifier spelling a key uses (`gemm.mmq_lo@q2_0`): every format in
/// [`infr_core::tensor::MOE_MMQ_DTYPES`] (the non-coopmat dense dp4a MMQ tier).
pub(crate) const MMQ_DTYPES: &[(&str, infr_core::DType)] = {
    use infr_core::DType::*;
    &[
        ("q4_k", Q4K),
        ("q6_k", Q6K),
        ("q2_k", Q2K),
        ("q3_k", Q3K),
        ("q5_k", Q5K),
        ("q8_0", Q8_0),
        ("q4_0", Q4_0),
        ("q5_0", Q5_0),
        ("q4_1", Q4_1),
        ("q5_1", Q5_1),
        ("iq4_nl", Iq4Nl),
        ("iq4_xs", Iq4Xs),
        ("iq2_s", Iq2S),
        ("iq3_s", Iq3S),
        ("mxfp4", Mxfp4),
        ("nvfp4", Nvfp4),
        ("q2_0", Q2_0),
        ("pq2_0", Pq2_0),
        ("q1_0", Q1_0),
        ("pq1_0", Pq1_0),
        ("tq1_0", Tq1_0),
        ("ptq1_0", Ptq1_0),
        ("tq2_0", Tq2_0),
    ]
};

/// The quant formats the `gemm.q2_warp` parameter is qualified by, in its storage order, with
/// the qualifier spelling a key uses (`gemm.q2_warp@q2_0`).
pub(crate) const Q2_DTYPES: &[(&str, infr_core::DType)] = {
    use infr_core::DType::*;
    &[("q2_0", Q2_0), ("pq2_0", Pq2_0)]
};

/// The most split-K partials the coopmat attention prefill can take: the adapter sizes the
/// `attn_pv` (`nonfa_pv`) partials scratch and the unfolded flash (`flash_po`/`pm`/`pl`) scratch
/// for this many, and the `attn_flash.*` / `attn_pv.*` split counts are bounded by it. The
/// GQA-folded flash prefill raises past it and sizes its own scratch for the count it resolved
/// (up to `attn_flash.fold_max_splits`, default [`FLASH_FOLD_MAX_SPLITS`]).
pub(crate) const ATTN_PREFILL_MAX_SPLITS: u32 = 8;

/// `attn_flash.fold_max_splits`' default: the most split-K partials the GQA-folded flash prefill
/// raises to as its folded grid shrinks (the adapter sizes its `flash_po`/`pm`/`pl` scratch for
/// the count resolved, not for this).
pub(crate) const FLASH_FOLD_MAX_SPLITS: u32 = 32;

/// `attn_flash.fold_kv_per_split`' default: the fewest keys a raised GQA-fold split covers. A
/// raised count is there to fill the device with work, and a split under a few 64-key blocks only
/// adds combine work. At the flash floor (8k keys) this still lets a 4-KV-head model's single
/// folded tile reach one workgroup a compute unit on a 96-unit part.
pub(crate) const FLASH_FOLD_MIN_KV_PER_SPLIT: u32 = 256;

/// The split-count policy one attention prefill family runs ([`Tuning::flash`] / [`Tuning::pv`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct AttnSplit {
    /// A fixed split count, or 0 for the policy below.
    pub splits: u32,
    /// No split once the plain grid has at least this many workgroups.
    pub full_wg: u32,
    /// Aim the split grid at about this many workgroups.
    pub target_wg: u32,
    /// The most splits the policy picks (the scratch is sized for this many).
    pub max_splits: u32,
    /// No split below this many keys.
    pub min_kv: u32,
    /// At least this many keys per split.
    pub kv_per_split: u32,
}

impl AttnSplit {
    /// The split count for a plain grid of `base_wg` workgroups over `kv` keys: the fixed count
    /// when one is set, else the policy (one split for a full grid or a short span, otherwise
    /// enough splits to reach about `target_wg` workgroups, between 2 and `max_splits`, with at
    /// least `kv_per_split` keys each).
    pub fn count(&self, base_wg: u32, kv: u32) -> u32 {
        let n = self.policy(base_wg, kv);
        // The partials scratch holds this many; a larger count writes past its end. The ranges of
        // `splits` and `max_splits` already keep every resolved set inside it.
        assert!(
            (1..=ATTN_PREFILL_MAX_SPLITS).contains(&n),
            "attention split count {n} outside 1..={ATTN_PREFILL_MAX_SPLITS}"
        );
        n
    }

    fn policy(&self, base_wg: u32, kv: u32) -> u32 {
        if self.splits > 0 {
            return self.splits;
        }
        if base_wg >= self.full_wg || kv < self.min_kv {
            1
        } else {
            (self.target_wg / base_wg.max(1))
                .clamp(2, self.max_splits)
                .min((kv / self.kv_per_split).max(1))
        }
    }

    /// The split count for the GQA-folded flash prefill, whose plain grid `base_wg` is one
    /// workgroup per (query tile, KV head) — a fraction of the unfolded grid. Raise the policy's
    /// aim until the dispatch covers the device's `compute_units` workgroups (0 = unknown: keep
    /// the aim rather than derive a count from 0), up to `max_splits`
    /// (`attn_flash.fold_max_splits`) and no fewer than `kv_per_split`
    /// (`attn_flash.fold_kv_per_split`) keys a split. When `compute_units` is known, cap at
    /// `max(2, 2 * compute_units / base_wg)` (two full CU waves, monotonic even when
    /// `base_wg > compute_units`) and snap down to a whole CU-wave multiple when one fits,
    /// avoiding partial tail waves and excess combine traffic.
    pub fn fold_count(
        &self,
        base_wg: u32,
        kv: u32,
        compute_units: u32,
        max_splits: u32,
        kv_per_split: u32,
    ) -> u32 {
        if self.splits > 0 {
            return self.splits;
        }
        let base = base_wg.max(1);
        let fill = if compute_units == 0 {
            0
        } else {
            compute_units.div_ceil(base)
        };
        let mut n = (self.target_wg / base)
            .max(fill)
            .clamp(2, max_splits.max(2))
            .min((kv / kv_per_split.max(1)).max(1))
            .max(1);
        if compute_units > 0 {
            let two_waves = compute_units.saturating_mul(2) / base;
            n = n.min(two_waves.max(2));
            let step = compute_units / gcd_u32(base, compute_units);
            if n >= step {
                n = (n / step) * step;
            }
        }
        n
    }
}

fn gcd_u32(mut a: u32, mut b: u32) -> u32 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

/// `queue.family`: which of a device's queue families inference submits on.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum QueueFamily {
    /// A COMPUTE-only family when the device has one that writes timestamps, else the universal
    /// family, without comment.
    #[default]
    Auto,
    /// Ask for a COMPUTE-only family; fall back to the universal one with a warning that says
    /// why when there is none, or none that writes timestamps.
    Compute,
    /// The universal (GRAPHICS and COMPUTE) family, the one a compositor renders on.
    Graphics,
}

impl QueueFamily {
    /// Every value with its spelling, in the order `infr tune list` prints them.
    pub(crate) const ALL: [(&'static str, Self); 3] = [
        ("auto", Self::Auto),
        ("compute", Self::Compute),
        ("graphics", Self::Graphics),
    ];
    /// The spellings alone, for the parameter's declared range.
    pub(crate) const NAMES: &'static [&'static str] = &["auto", "compute", "graphics"];

    pub(crate) fn name(self) -> &'static str {
        Self::ALL
            .iter()
            .find(|(_, v)| *v == self)
            .map(|(n, _)| *n)
            .expect("every value is listed")
    }

    pub(crate) fn from_name(s: &str) -> Option<Self> {
        Self::ALL.iter().find(|(n, _)| *n == s).map(|(_, v)| *v)
    }
}

/// `logits.decode_row`: where the LM head writes a session's decode logits row.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum LogitsDecodeRow {
    /// A device-local buffer, copied to the host once when the host reads the row, unless the
    /// `Readback` buffer itself is mapped device-local memory (the Intel Xe1 iGPU; the Raphael
    /// iGPU's is not, so it copies), which the head then writes directly.
    #[default]
    Auto,
    /// Always the host-visible `Readback` buffer, with no device copy.
    Direct,
}

impl LogitsDecodeRow {
    /// Every value with its spelling, in the order `infr tune list` prints them.
    pub(crate) const ALL: [(&'static str, Self); 2] =
        [("auto", Self::Auto), ("direct", Self::Direct)];
    /// The spellings alone, for the parameter's declared range.
    pub(crate) const NAMES: &'static [&'static str] = &["auto", "direct"];

    pub(crate) fn name(self) -> &'static str {
        Self::ALL
            .iter()
            .find(|(_, v)| *v == self)
            .map(|(n, _)| *n)
            .expect("every value is listed")
    }

    pub(crate) fn from_name(s: &str) -> Option<Self> {
        Self::ALL.iter().find(|(n, _)| *n == s).map(|(_, v)| *v)
    }
}

/// `memory.staging_ring`: which memory the weight-load upload staging ring lives in.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum StagingRing {
    /// System memory where the driver lowers the budget of a small separate host-visible
    /// device-local heap (a BAR window) below its size and the guard charges the ring twice for it
    /// (`staging_heap_lowers_budget_from` and `VulkanBackend::staging_ring_doubled`), the
    /// device-local host-visible heap elsewhere.
    #[default]
    Auto,
    /// The device-local host-visible heap (the BAR); a ring that does not fit it lands in system
    /// memory regardless.
    Bar,
    /// Host-visible system memory outside device-local memory.
    System,
}

impl StagingRing {
    /// Every value with its spelling, in the order `infr tune list` prints them.
    pub(crate) const ALL: [(&'static str, Self); 3] = [
        ("auto", Self::Auto),
        ("bar", Self::Bar),
        ("system", Self::System),
    ];
    /// The spellings alone, for the parameter's declared range.
    pub(crate) const NAMES: &'static [&'static str] = &["auto", "bar", "system"];

    pub(crate) fn name(self) -> &'static str {
        Self::ALL
            .iter()
            .find(|(_, v)| *v == self)
            .map(|(n, _)| *n)
            .expect("every value is listed")
    }

    pub(crate) fn from_name(s: &str) -> Option<Self> {
        Self::ALL.iter().find(|(n, _)| *n == s).map(|(_, v)| *v)
    }
}

/// `memory.upload`: how host weight bytes reach device-local memory.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum MemoryUpload {
    /// Direct mapped writes through a full-VRAM Resizable BAR heap when available, staged
    /// through system RAM otherwise. Never enables direct writes on a small BAR window.
    #[default]
    Auto,
    /// Direct mapped writes through any device-local host-visible heap (including small BAR
    /// windows), falling back per allocation to staged when capacity or budget runs out.
    Direct,
    /// Always stage weight uploads through system RAM (when available) and copy with the GPU.
    Staged,
}

impl MemoryUpload {
    /// Every value with its spelling, in the order `infr tune list` prints them.
    pub const ALL: [(&'static str, Self); 3] = [
        ("auto", Self::Auto),
        ("direct", Self::Direct),
        ("staged", Self::Staged),
    ];
    /// The spellings alone, for the parameter's declared range.
    pub const NAMES: &'static [&'static str] = &["auto", "direct", "staged"];

    /// The tuning-key spelling of this value.
    pub fn name(self) -> &'static str {
        Self::ALL
            .iter()
            .find(|(_, v)| *v == self)
            .map(|(n, _)| *n)
            .expect("every value is listed")
    }

    /// Parse a tuning-key spelling back into a [`MemoryUpload`].
    pub fn from_name(s: &str) -> Option<Self> {
        Self::ALL.iter().find(|(n, _)| *n == s).map(|(_, v)| *v)
    }
}

/// `memory.placement`: which memory weights, KV cache, and activations live in on an integrated
/// GPU.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum MemoryPlacement {
    /// Device-local placement unless a device/driver tuning row selects `system`.
    #[default]
    Auto,
    /// Place weights, KV cache, and activations in device-local memory (with UMA spill fallback
    /// on integrated GPUs).
    DeviceLocal,
    /// On unified-memory (integrated) GPUs with a non-device-local host-visible system heap,
    /// place weights, KV cache, and activations directly in system memory (falling back per
    /// allocation to device-local when the system heap fills) and disable MoE paging, dense
    /// streaming, and the host tier. No-op on discrete GPUs and single-heap integrated GPUs.
    System,
}

impl MemoryPlacement {
    /// Every value with its spelling, in the order `infr tune list` prints them.
    pub const ALL: [(&'static str, Self); 3] = [
        ("auto", Self::Auto),
        ("device_local", Self::DeviceLocal),
        ("system", Self::System),
    ];
    /// The spellings alone, for the parameter's declared range.
    pub const NAMES: &'static [&'static str] = &["auto", "device_local", "system"];

    /// The tuning-key spelling of this value.
    pub fn name(self) -> &'static str {
        Self::ALL
            .iter()
            .find(|(_, v)| *v == self)
            .map(|(n, _)| *n)
            .expect("every value is listed")
    }

    /// Parse a tuning-key spelling back into a [`MemoryPlacement`].
    pub fn from_name(s: &str) -> Option<Self> {
        Self::ALL.iter().find(|(n, _)| *n == s).map(|(_, v)| *v)
    }
}

/// `linear.lineup`: activation lineup for quantized `Op::Linear` and `Op::MoeFfn` lowering.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum LinearLineup {
    /// Device-chosen lineup: all-float when the device lacks a packed int8 dot (`!caps.i8_dot`),
    /// int8-eligible when `caps.i8_dot` is available.
    #[default]
    Auto,
    /// All-float lineup: every quantized `Op::Linear` (prefill, decode, multi-row `m = 2..=16`,
    /// MTP verify) and every `Op::MoeFfn` (resident and paged, small-m and batched) runs on f32
    /// activations; no int8 dp4a or int8 cooperative-matrix path is taken.
    Float,
    /// Int8-eligible lineup: int8 activation paths run according to hardware capabilities
    /// (`caps.i8_dot`) and per-route tuning switches.
    Int8,
}

impl LinearLineup {
    /// Every value with its spelling, in the order `infr tune list` prints them.
    pub const ALL: [(&'static str, Self); 3] = [
        ("auto", Self::Auto),
        ("float", Self::Float),
        ("int8", Self::Int8),
    ];
    /// The spellings alone, for the parameter's declared range.
    pub const NAMES: &'static [&'static str] = &["auto", "float", "int8"];

    /// The tuning-key spelling of this value.
    pub fn name(self) -> &'static str {
        Self::ALL
            .iter()
            .find(|(_, v)| *v == self)
            .map(|(n, _)| *n)
            .expect("every value is listed")
    }

    /// Parse a tuning-key spelling back into a [`LinearLineup`].
    pub fn from_name(s: &str) -> Option<Self> {
        Self::ALL.iter().find(|(n, _)| *n == s).map(|(_, v)| *v)
    }
}

/// `attn_decode.short_pipeline`: the head dims whose split-K pass takes its `-DQK_SHORT` twin,
/// with half the keys in registers. Head dims are switched apart because the two
/// loops differ: at 128 the short one still has two keys in flight, at 256 only one.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum ShortPipeline {
    /// No head dim.
    #[default]
    Off,
    /// Head dim 128 alone.
    Hd128,
    /// Head dim 256 alone.
    Hd256,
    /// Both.
    All,
}

impl ShortPipeline {
    /// Every value with its spelling, in the order `infr tune list` prints them.
    pub(crate) const ALL: [(&'static str, Self); 4] = [
        ("off", Self::Off),
        ("hd128", Self::Hd128),
        ("hd256", Self::Hd256),
        ("all", Self::All),
    ];
    /// The spellings alone, for the parameter's declared range.
    pub(crate) const NAMES: &'static [&'static str] = &["off", "hd128", "hd256", "all"];

    pub(crate) fn name(self) -> &'static str {
        Self::ALL
            .iter()
            .find(|(_, v)| *v == self)
            .map(|(n, _)| *n)
            .expect("every value is listed")
    }

    pub(crate) fn from_name(s: &str) -> Option<Self> {
        Self::ALL.iter().find(|(n, _)| *n == s).map(|(_, v)| *v)
    }

    /// Whether heads of `hd` dims take the short twin, where their kernel has one.
    pub(crate) fn covers(self, hd: usize) -> bool {
        match self {
            Self::Off => false,
            Self::Hd128 => hd == 128,
            Self::Hd256 => hd == 256,
            Self::All => matches!(hd, 128 | 256),
        }
    }
}

/// `attn_mrows.mode`: when static attention takes the rows-batched split-K tier.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum AttnMrowsMode {
    /// Where the `attn_mrows.min_rows` / `attn_mrows.min_kv` heuristic (and the `hd == 128`
    /// `attn_flash.min_head_rows` window) admits the shape.
    #[default]
    Auto,
    /// Never.
    Off,
    /// Wherever the kernel can serve the shape, bypassing the heuristic.
    Force,
}

impl AttnMrowsMode {
    /// Every value with its spelling, in the order `infr tune list` prints them.
    pub(crate) const ALL: [(&'static str, Self); 3] = [
        ("auto", Self::Auto),
        ("off", Self::Off),
        ("force", Self::Force),
    ];
    /// The spellings alone, for the parameter's declared range.
    pub(crate) const NAMES: &'static [&'static str] = &["auto", "off", "force"];

    pub(crate) fn name(self) -> &'static str {
        Self::ALL
            .iter()
            .find(|(_, v)| *v == self)
            .map(|(n, _)| *n)
            .expect("every value is listed")
    }

    pub(crate) fn from_name(s: &str) -> Option<Self> {
        Self::ALL.iter().find(|(n, _)| *n == s).map(|(_, v)| *v)
    }
}

/// `mla.route`: how `Op::Mla` is lowered on Vulkan.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum MlaRoute {
    /// Single-kernel `mla.comp` (scalar or subgroup tier).
    #[default]
    Single,
    /// Three-step lowering: batched multi-head `Q8_0` absorb + query RoPE, absorbed-query
    /// `mla.comp` core (`-DABSORBED`), and batched multi-head `Q8_0` project. Falls back to
    /// [`Self::Single`] when weights are not `Q8_0` or the batched GEMM cannot serve the shape.
    ThreeStep,
    /// Three-step lowering with the 576/512 cooperative-matrix flash core
    /// (`attn_flash_own_bm16_hd576_512` + `attn_flash_combine`) in place of `mla.comp` for
    /// causal, unmasked, non-wrapped 576/512 latent attention; falls back to the absorbed
    /// `mla.comp` core for any other shape or feature, and to [`Self::Single`] when three-step
    /// cannot engage.
    Flash,
}

impl MlaRoute {
    /// Every value with its spelling, in the order `infr tune list` prints them.
    pub(crate) const ALL: [(&'static str, Self); 3] = [
        ("single", Self::Single),
        ("three_step", Self::ThreeStep),
        ("flash", Self::Flash),
    ];
    /// The spellings alone, for the parameter's declared range.
    pub(crate) const NAMES: &'static [&'static str] = &["single", "three_step", "flash"];

    pub(crate) fn name(self) -> &'static str {
        Self::ALL
            .iter()
            .find(|(_, v)| *v == self)
            .map(|(n, _)| *n)
            .expect("every value is listed")
    }

    pub(crate) fn from_name(s: &str) -> Option<Self> {
        Self::ALL.iter().find(|(n, _)| *n == s).map(|(_, v)| *v)
    }
}

/// `deltanet.prefill_mode`: which DeltaNet kernels a batched (`rows >= 2`) forward takes. Each
/// mode falls back down the same chain when its own kernel cannot serve the shape.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum DeltaNetPrefill {
    /// The token-serial scan with the state register-resident (`deltanet_seq`) where `head_k` is
    /// 128 and `head_v` a multiple of its column block, else [`Self::ChunkedSplit`].
    #[default]
    Seq,
    /// The chunked delta rule with its prep pass split out (`deltanet_chunked_split`) on a device
    /// with f16 cooperative matrices, else [`Self::Chunked`].
    ChunkedSplit,
    /// The monolithic chunked delta rule (`deltanet_chunked`).
    Chunked,
    /// The single-token recurrence once per row (`deltanet`), as decode runs it.
    Serial,
}

impl DeltaNetPrefill {
    /// Every value with its spelling, in the order `infr tune list` prints them.
    pub(crate) const ALL: [(&'static str, Self); 4] = [
        ("seq", Self::Seq),
        ("chunked_split", Self::ChunkedSplit),
        ("chunked", Self::Chunked),
        ("serial", Self::Serial),
    ];
    /// The spellings alone, for the parameter's declared range.
    pub(crate) const NAMES: &'static [&'static str] =
        &["seq", "chunked_split", "chunked", "serial"];

    pub(crate) fn name(self) -> &'static str {
        Self::ALL
            .iter()
            .find(|(_, v)| *v == self)
            .map(|(n, _)| *n)
            .expect("every value is listed")
    }

    pub(crate) fn from_name(s: &str) -> Option<Self> {
        Self::ALL.iter().find(|(n, _)| *n == s).map(|(_, v)| *v)
    }
}

/// The resolved parameter set, typed, one field per parameter. Built once per backend by
/// [`resolve::resolve`]; every kernel choice reads its field here.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct Tuning {
    /// `device.sg_pref`: the subgroup width the decode GEMV/reduction family pins.
    pub sg_pref: u32,
    /// `device.llc_bytes` as a setting or row gives it. Its default, 0, stands for the measured
    /// figure, which is settled on first read: read it through `VulkanBackend::llc`, not here.
    pub llc_bytes: u64,
    /// `linear.lineup`: activation lineup for quantized `Op::Linear` and `Op::MoeFfn` lowering
    /// (`auto`, `float`, or `int8`).
    pub linear_lineup: LinearLineup,
    /// `gemv.variant`: the multi-row decode GEMV build (`None` = the plain RM path).
    pub gemv_variant: Option<String>,
    /// `gemv.reg_single_max_in_f`: the widest row the `reg` build runs with one subgroup a
    /// workgroup (0 = none); left alone, what one subgroup covers at `sg_pref`.
    pub gemv_reg_single_max_in_f: usize,
    /// `gemv.kq_fma`: the fp32 decode GEMVs for devices without an accelerated int8 dot
    /// (`native_gemv_kq_fma` and its verify twin, `native_gemv_f32_mo`, one-row
    /// `native_gemv_bf16_anyk`).
    pub gemv_kq_fma: bool,
    /// `gemv.kq_warp`: the 1-warp (32-lane), zero-barrier fp32 K-quant decode GEMV
    /// (`native_gemv_kq_warp` and its bit-identical verify twin `native_gemv_kq_warp_mrow`).
    pub gemv_kq_warp: bool,
    /// `gemv.kq_warp_rows`: output rows per workgroup of `native_gemv_kq_warp` and its verify twin
    /// (2 or 4).
    pub gemv_kq_warp_rows: usize,
    /// `gemv.kq_warp_act`: the activation format of `native_gemv_kq_warp` and its verify twin, f32
    /// or (experimental, `exp_int8`) quant_q8's int8 codes.
    pub gemv_kq_warp_act: crate::kernels::KqWarpAct,
    /// `gemv_kq_fma.rows`: output rows per workgroup of `native_gemv_kq_fma` and its verify twin
    /// (4 or 8), or 0 for the fill heuristic (`Recorder::kq_fma_gemv_rows`).
    pub gemv_kq_fma_rows: usize,
    /// `gemv_kq_fma.min_wg_per_cu`: the fewest 8-row workgroups per compute unit the heuristic
    /// needs before it takes 8 rows.
    pub gemv_kq_fma_min_wg_per_cu: usize,
    /// `gemv_f32.mo_tpo_log2`: log2 of the threads per output of the one-row `native_gemv_f32_mo`
    /// GEMV, or `None` for the row-length heuristic.
    pub gemv_f32_mo_tpo_log2: Option<u32>,
    /// `gemv_f32.mrow`: row-tiled builds (several rows per workgroup) of the f32 GEMV (`rows > 1`).
    pub gemv_f32_mrow: bool,
    /// `gemv_f32.v4`: vec4 K stream of the f32 GEMV (when `in_f % 4 == 0`).
    pub gemv_f32_v4: bool,
    /// `gemv.bf16_dot`: opt-in native bfloat16 dot-product decode/mrow GEMV (`native_bf16_dot*`,
    /// requires `caps.f16 && caps.bf16 && caps.bf16_dot`; takes precedence over
    /// `gemv.subgroup_rotate` when both are enabled).
    pub gemv_bf16_dot: bool,
    /// `gemv.subgroup_rotate`: opt-in `subgroupRotate` butterfly reduction for the BF16 decode/mrow
    /// GEMV (`native_bf16_sgrot*`, requires `caps.subgroup_rotate`; overridden by `gemv.bf16_dot`
    /// when both are enabled).
    pub gemv_subgroup_rotate: bool,
    /// `gemv.coopvec`: opt-in `VK_NV_cooperative_vector` F16 decode (`m = 1`) GEMV
    /// (`native_f16_coopvec{,_res}`, requires `caps.f16 && caps.coopvec_f16_f32`,
    /// `in_f % 32 == 0 && out_f % 16 == 0`, and 64-byte BDA alignment).
    pub gemv_coopvec: bool,
    /// `gemv.f16_rows`: output rows per workgroup of the F16 builds of `native_gemv_bf16.comp`
    /// (1, 2 or 4). Model runs do not select those builds yet.
    pub gemv_f16_rows: u32,
    /// `gemv_rm.*`: the multi-output-row decode GEMV.
    pub gemv_rm_enabled: bool,
    pub gemv_rm_rows: u32,
    pub gemv_rm_min_out: usize,
    pub gemv_rm_max_out: usize,
    /// `gemv_sg.*` / `gemv_id_sg.enabled`: the subgroup decode GEMVs.
    pub gemv_sg_enabled: bool,
    pub gemv_id_sg_enabled: bool,
    pub gemv_sg_rows: u32,
    /// `gemv_sg.width`: the lanes of the dense subgroup GEMV's one subgroup.
    pub gemv_sg_width: u32,
    pub gemv_sg_min_out: usize,
    pub gemv_sg_max_out: usize,
    /// `gemv_id_sg.{rows, min_out, max_out}`: the subgroup expert (id-indexed) decode GEMV's own
    /// rows per workgroup and output band.
    pub gemv_id_sg_rows: u32,
    pub gemv_id_sg_min_out: usize,
    pub gemv_id_sg_max_out: usize,
    /// `mmv_mw.decode_int8@<format>`, in [`MMV_MW_DTYPES`] order: the formats whose one-row
    /// `Linear` (and MTP verify batch) take the int8 decode GEMVs ([`Tuning::mmv_decode_int8`]).
    pub mmv_mw_decode_int8: [bool; MMV_MW_DTYPES.len()],
    /// `mmv_mw.moe_float`: a graph with routed experts keeps every one-row `Linear` off the int8
    /// decode GEMVs, exactly as `mmv_mw.decode_int8 = false` does for every format
    /// (the adapter's `moe_decode_float`).
    pub mmv_mw_moe_float: bool,
    /// `mmv_mw.min_elems`: fewest weight elements (`in_f * out_f`) that take the one-row int8
    /// decode GEMV (the adapter's `mmv_mw_choice`).
    pub mmv_mw_min_elems: usize,
    /// `mmv_mw.fuse_quant`: the int8 decode GEMV quantizes its activations inline instead of a
    /// separate `quant_q8` dispatch, where a fused build exists.
    pub mmv_mw_fuse_quant: bool,
    /// `mmv_mw.q2_warp`: 1-warp (32-lane) int8 dp4a `Q2_0` decode GEMV and its bit-identical
    /// multi-row MTP-verify twin (`native_mmv_q2_warp` / `native_mmv_q2_warp_mrow`): `off`, `nr2`,
    /// `k16_nr1`, or `k16_nr2`.
    pub mmv_q2_warp: crate::kernels::Q2WarpMode,
    /// `mmv_mrow.enabled`: the int8 multi-row GEMV arm; off keeps the f32 dequantising multi-row
    /// GEMV where it exists (the adapter's `mrow_arm`).
    pub mmv_mrow_enabled: bool,
    /// `mmv_mrow.*`: int8 multi-row GEMV entry gates (`MrowArm::Int8`), wide-output ceilings
    /// (`mrow_bands`), and four-outputs build layout.
    pub mmv_mrow_min_elems: usize,
    /// `mmv_mrow.prefill_int8@<format>`, in [`MMV_MW_DTYPES`] order: the formats whose ordinary
    /// (non-verify) batched forward may take the int8 multi-row GEMV
    /// ([`Tuning::mmv_prefill_int8`]).
    pub mmv_mrow_prefill_int8: [bool; MMV_MW_DTYPES.len()],
    pub mmv_mrow_min_m: usize,
    pub mmv_mrow_narrow_max_m: usize,
    pub mmv_mrow_max_m: usize,
    pub mmv_mrow_max_out_f: usize,
    pub mmv_mrow_wide_out_f_max: usize,
    pub mmv_mrow_m16_wide_out_f_max: usize,
    pub mmv_o4_max_in_f: usize,
    pub mmv_o4_all_widths: bool,
    /// `mmv_mrow.m4`: the four-row build (`-DMRV=4`) of the int8 multi-row GEMV, for up to four
    /// rows; off keeps the eight-row build.
    pub mmv_mrow_m4: bool,
    /// `mmv_mrow.m16`: the 16-row build of the multi-row GEMV (int8 and f32), for the `9..=16` row
    /// band.
    pub mmv_mrow_m16: bool,
    /// `mmv_mrow.q4k_packed_meta`: the Q4_K four-outputs builds take their packed-metadata twin.
    pub mmv_q4k_packed_meta: bool,
    /// `mmv_mrow.m1_decode`: a one-row int8 GEMV takes its `-DMRV=1` build.
    pub mmv_m1_decode: bool,
    /// `mmv_mrow.untiled_int8`: a `Linear` past the multi-row bands that the tiled tier cannot
    /// take runs the int8 multi-row GEMV past them (the adapter's `untiled_int8_chunk`).
    pub mmv_mrow_untiled_int8: bool,
    /// `mmv_decode.enabled`: the legacy m=1 int8 decode GEMV (`native_mmv_*.comp`:
    /// `linear_mmv_at`, and `linear_add_mmv`), ANDed with `kernels.vulkan.mmv` at its call sites.
    pub mmv_decode_enabled: bool,
    /// `mmv_decode.min_elems`: fewest weight elements (`in_f * out_f`) that take the legacy m=1
    /// int8 decode GEMV (`native_mmv_*.comp`).
    pub mmv_decode_min_elems: usize,
    /// `attn_flash.*`: the coopmat flash-attention prefill.
    pub flash: AttnSplit,
    pub flash_min_rows: usize,
    pub flash_min_head_rows: usize,
    pub flash_min_kv_deep: usize,
    pub flash_force_bm32: bool,
    /// `attn_flash.row_own`: the coopmat flash prefill keeps O in loop-carried accumulators
    /// (`attn_flash_own`) instead of the `Os` shared slab; bit-identical output.
    pub flash_row_own: bool,
    /// `attn_flash.hd256`: a head-dim-256 prefill takes the flash tier
    /// (`attn_flash_own_bm16_hd256`); off, the flash gate refuses it.
    pub flash_hd256: bool,
    /// `attn_flash.sg_rows`: the hd=128 split-K flash prefill takes `attn_flash_sg`.
    pub flash_sg_rows: bool,
    /// `attn_flash.coopmat2`: the hd=128 split-K flash prefill over a bound f16 cache takes the
    /// `VK_NV_cooperative_matrix2` build `attn_flash_cm2` (requires `caps.coopmat2` and the f16
    /// coopmat tier), taking precedence over `attn_flash.gqa_fold`, `attn_flash.sg_rows` and
    /// `attn_flash.row_own`.
    pub flash_coopmat2: bool,
    /// `attn_flash.gqa_fold`: the coopmat flash prefill folds the query-head group of a KV head
    /// into the tile's rows (`attn_flash_own`'s `GQA_FOLD` arm), so a few tokens fill a BM-row
    /// tile; takes precedence over `attn_flash.sg_rows` and `attn_flash.row_own` on small-m GQA
    /// calls where `flash_fold_plan` activates. Output bits may move, where the folded and
    /// unfolded partials pick different split counts.
    pub flash_gqa_fold: bool,
    /// `attn_flash.fold_max_splits` / `attn_flash.fold_kv_per_split`: the GQA-folded flash
    /// prefill's split-count ceiling and keys-per-split floor ([`AttnSplit::fold_count`]).
    pub flash_fold_max_splits: u32,
    pub flash_fold_kv_per_split: u32,
    /// `attn_flash.warp`: the hd=128 coopmat flash prefill takes the register-tiled warp builds.
    pub flash_warp: bool,
    /// `attn_flash.kv_bda`: the coopmat flash prefill reads the KV cache by device address
    /// (`_bda` builds).
    pub flash_kv_bda: bool,
    /// `attn_flash.cm8`: the prefill attention of head dims 128 and 256 runs on the 8x8x16 f16
    /// cooperative matrices (`crate::kernels::attn_flash_cm8_spv`) where the device has that tile
    /// and its layout was verified (`VulkanBackend::attn_cm8_ready`).
    pub flash_cm8: bool,
    /// `attn_flash.stage`: the coopmat flash prefill stages the f16 KV through shared memory.
    pub flash_stage: bool,
    /// `attn_flash.dequant`: the coopmat flash prefill decodes a low-bit KV cache in-kernel.
    pub flash_dequant: bool,
    /// `attn_flash.fresh_acc`: the hd=128 coopmat flash prefill takes the `_fa` builds, in which
    /// each KV block's P.V sums in a zeroed accumulator added into the running O in f32.
    pub flash_fresh_acc: bool,
    /// `attn_pv.*`: the non-flash coopmat attention's P·V split.
    pub pv: AttnSplit,
    /// `attn_nonfa.qk_warp` / `attn_nonfa.pv_warp`: the non-flash coopmat attention prefill's
    /// 8-warp `attn_qk_warp` / `attn_pv_warp` builds, else the 4-warp ones.
    pub nonfa_qk_warp: bool,
    pub nonfa_pv_warp: bool,
    /// `attn_nc_fa.enabled`: the non-coopmat flash attention tier (`attn_nc_fa`) for static
    /// attention on a device without f16 cooperative matrices (and bidirectional masks).
    pub attn_nc_fa_enabled: bool,
    /// `attn_nc_fa.pv_unroll8`: the non-coopmat flash prefill takes its P·V-unrolled-by-8 builds
    /// (`crate::kernels::attn_nc_fa_spv`), else their `-DPV_FULL_UNROLL` twins.
    pub attn_nc_fa_pv_unroll8: bool,
    /// `attn_nc_fa.gqa_heads`: the heads of one kv group a non-coopmat flash prefill workgroup
    /// takes (1, 2 or 4; narrowed per layer by `crate::kernels::attn_gqa_heads`).
    pub attn_nc_fa_gqa_heads: usize,
    /// `attn_nc_fa.rows`: the query rows of a non-coopmat flash prefill workgroup, 32 or 64 (the
    /// `_r64` GQA builds, `crate::kernels::attn_nc_fa_rows` says where they are taken).
    pub attn_nc_fa_rows: usize,
    /// `attn_nc_fa.canvas_tile`: a Canvas-mask bidirectional non-coopmat flash prefill launch
    /// over hd 257..=512 takes the wider row tile (`_r32`; `crate::kernels::attn_nc_fa_bidir_tiled`
    /// says where).
    pub attn_nc_fa_canvas_tile: bool,
    /// `attn_nc_fa.min_head_rows`: the fewest `rows * nkv` tiles below 64 rows that take the
    /// non-coopmat flash prefill (the adapter's `nc_fa_admits`).
    pub attn_nc_fa_min_head_rows: usize,
    /// `attn_split.decode_min_chunk`: the chunk floor of decode split-K attention
    /// (`crate::attn_chunk`).
    pub attn_decode_min_chunk: usize,
    /// `attn_decode.enabled`: the decode-only split-K pass 1 (`attn_decode.comp`) where a build
    /// serves the shape, else the general `attn_partial` builds.
    pub attn_decode_enabled: bool,
    /// `attn_decode.short_pipeline`: the head dims whose `attn_decode` builds take their
    /// `-DQK_SHORT` twin (`crate::kernels::attn_decode_kernel`).
    pub attn_decode_short_pipeline: ShortPipeline,
    /// `attn_decode.g4_rowsplit`: at `hd == 128` without a sliding window, raises any grouped
    /// `attn_split.decode_gqa_heads` step (`>= 2`) to 4 query heads per workgroup where
    /// `nh / nkv` is a multiple of 4 and takes the 4×SIMD32 two-phase row-split builds
    /// (`attn_decode_g4_rowsplit{,_dynac}`) instead of `attn_decode_g4{,_dynac}`. Resolves to
    /// `false` on devices that cannot pin 32-lane subgroups (`families::in_use`).
    pub attn_decode_g4_rowsplit: bool,
    /// `attn_split.decode_gqa_heads`: the query heads of one kv group a decode split-K workgroup
    /// takes (1, 2 or 4; `auto` is the built-in ladder `1@0;2@1;4@4` over the layer's K/V bytes
    /// against `device.llc_bytes`, narrowed per layer by `crate::kernels::attn_decode_gqa_heads`).
    pub attn_decode_gqa_heads: ladder::Schedule,
    /// `attn_split.rows_x`: small-m (`rows > 1`) static split-K pass 1 uses the row-major grid
    /// `(rows * group, n_chunks, nkv)` (`-DROWS_X` builds of `attn_partial.comp`, bit-identical
    /// to the default grid order) so every reader of one `(kvh, chunk)` K/V slice runs together.
    pub attn_split_rows_x: bool,
    /// `attn_split.hd_spec`: build and dispatch split-K attention partials (`attn_partial*` and
    /// `attn_decode` for `hd != 128`) with head-dim specialization; `false` selects the general
    /// `-DNO_HD_SPEC` loops.
    pub attn_split_hd_spec: bool,
    /// `kv.inline_decode`: Vulkan decode attention reads a coupled mainline low-bit KV cache
    /// (`Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `IQ4_NL`) inline in the shader (and records replay via
    /// `quant_kv_*_dyn` + `attn_partial_dynac_ml_*_bda`) instead of a `dequant_kv_f16` prepass.
    pub kv_inline_decode: bool,
    /// `attn_split.combine_fast`: the replayed split-K decode runs the `-DCOMBINE_FAST` combine, on
    /// scratch buffers laid out by `attn_chunk::replay_stride`. Bit-identical to the plain one on the
    /// Arc A750 under ANV (Mesa 26.3.3).
    pub attn_combine_fast: bool,
    /// `attn_mrows.*`: the rows-batched split-K attention tier (`attn_partial_mrows_c256`).
    pub attn_mrows_mode: AttnMrowsMode,
    pub attn_mrows_min_rows: usize,
    pub attn_mrows_min_kv: usize,
    /// `attn_mrows.gqa_heads`: the heads of one kv group a rows-batched workgroup takes (1, 2 or
    /// 4; narrowed per layer by `crate::kernels::attn_mrows_gqa_heads` to a divisor of the heads
    /// per kv head whose build fits the device's shared memory).
    pub attn_mrows_gqa_heads: usize,
    /// `attn_mrows.subgroup`: the lanes of the subgroup the rows-batched pass-1 workgroup is pinned
    /// to (16 or 32). Already the width in use: a 16 the device cannot pin resolves to 32
    /// (`families::in_use`).
    pub attn_mrows_subgroup: u32,
    /// `attn_canvas.chunks`: the canvas-mask split-K chunk divisor.
    pub canvas_chunks: usize,
    /// `mla.sg_width`: lanes of the subgroup the MLA subgroup tier (`mla.comp -DMLA_SG`) pins via
    /// `params.glsl` (`P_SG`).
    pub mla_sg_width: u32,
    /// `mla.sg_enabled`: the subgroup single-pass MLA tier (`crate::kernels::mla_sg_tier`).
    pub mla_sg_enabled: bool,
    /// `mla.route`: single-kernel `mla.comp` or three-step absorb / core / project lowering.
    pub mla_route: MlaRoute,
    /// `moe.small_m`: the small-batch MoE path's row ceiling.
    pub moe_small_m: usize,
    /// `moe.int8_experts`: the routed experts' batched and paged int8 expert GEMMs past
    /// `moe.small_m` (`adapter`'s resident and paged arms, `moe_prefill_runs_int8`); also reported
    /// to the seam through `Backend::moe_experts_int8` for its prefill chunk cap.
    pub moe_int8_experts: bool,
    /// `moe.coopmat_experts`: opt-in int8 cooperative-matrix `EXPERT_GRID` batched MoE expert
    /// GEMM (`native_gemm_i8cm_*_xp` / `_xp32`, and `native_gemm_i8cm_cm2_*_xp` / `_xp32` when
    /// coopmat2 is active) for `Q4_K` and `Q6_K`.
    pub moe_coopmat_experts: bool,
    /// `moe.coopmat_mxfp4`: opt-in int8 cooperative-matrix `EXPERT_GRID` batched MoE expert
    /// GEMM (`native_gemm_i8cm_mxfp4_xp` / `_xp32`) for `MXFP4`.
    pub moe_coopmat_mxfp4: bool,
    /// `moe.coopmat_q5_0_q8_0`: opt-in int8 cooperative-matrix `EXPERT_GRID` batched MoE expert
    /// GEMM (`native_gemm_i8cm_q5_0_xp` / `_xp32` and `native_gemm_i8cm_q8_0_xp` / `_xp32`) for
    /// `Q5_0` and `Q8_0`.
    pub moe_coopmat_q5_0_q8_0: bool,
    /// `moe.coopvec`: opt-in `VK_NV_cooperative_vector` MoE expert GEMV over an F16 expert bank
    /// (`native_idm_f16_coopvec`, requires `caps.f16 && caps.coopvec_f16_f32`,
    /// `in_f % 32 == 0 && out_f % 16 == 0`, and a 64-byte aligned arena base and per-expert
    /// stride).
    pub moe_coopvec: bool,
    /// `moe.paged_decode_handoff`: opt-in GPU-resident paged-MoE decode handoff. A small-m paged
    /// layer whose unrouted experts are not all resident records a GPU hit-check over its routed
    /// ids against the frozen LUT tape window and gates its id-GEMVs through indirect dispatch;
    /// a full hit skips the synchronous router-id readback, a miss rolls state back and reruns
    /// the synchronous path.
    pub moe_paged_decode_handoff: bool,
    /// `moe_mmq.*`: batched MoE expert MMQ tile selection (`recorder::matmul_mmq_experts*`).
    pub moe_mmq_bm32_max_avg_rows: usize,
    /// `moe_mmq.bm16_max_avg_rows`: max mean rows per active expert selecting the 16-row tile
    /// (`_xp16`) over BM=32/64 where the kernel family has one (0 disables BM=16).
    pub moe_mmq_bm16_max_avg_rows: usize,
    pub moe_mmq_wide_bn_max_k: usize,
    pub moe_mmq_wide_bn_small_tile: bool,
    /// `split_k.*`: the coopmat prefill GEMM's narrow-grid split-K window and caps.
    pub split_k_fixed_grid: usize,
    pub split_k_fill_per_cu: usize,
    pub split_k_scale_by_cu: bool,
    pub split_k_min_k: usize,
    pub split_k_max_splits: usize,
    /// `split_k.min_k_per_split`: smallest per-split depth `k / splits` a coopmat prefill GEMM
    /// whose plain tile grid is above half the split-K window may split to (0 accepts every split).
    pub split_k_min_k_per_split: usize,
    /// `gemm_warp.*`: coopmat warp-tile prefill GEMM enablement and tile selection
    /// (`recorder::matmul_native_*` and the adapter's `native_warp_gemm`).
    pub gemm_warp_enabled: bool,
    pub gemm_warp_bm32_max_m: usize,
    pub gemm_warp_bm16_max_m: usize,
    pub gemm_warp_wide_min_grid: usize,
    pub gemm_warp_wide_tile: bool,
    pub gemm_warp_direct_a: bool,
    /// `gemm_warp.q5_0_ag`: the Q5_0 A_GLOBAL warp-tile family (else the staged narrow tile).
    pub gemm_warp_q5_0_ag: bool,
    /// `gemm_i8cm_kq.*`: the int8 cooperative-matrix K-quant prefill GEMM.
    pub i8cm_kq_enabled: bool,
    pub i8cm_kq_l_fill_per_cu: usize,
    /// `gemm_bf16cm.enabled`: opt-in native bfloat16 cooperative-matrix prefill GEMM
    /// (`native_gemm_warp -DBF16CM`, requires `caps.bf16_coopmat()`).
    pub gemm_bf16cm_enabled: bool,
    /// `gemm_f8cm.enabled`: opt-in experimental FP8 (E4M3) cooperative-matrix Q8_0 prefill GEMM
    /// (`native_gemm_f8cm_q8_0`, requires `caps.f8_coopmat()`).
    pub gemm_f8cm_enabled: bool,
    /// `gemm_f8cm.coopmat2`: opt-in `VK_NV_cooperative_matrix2` in-fragment descale epilogue for
    /// the FP8 cooperative-matrix Q8_0 prefill GEMM (`native_gemm_f8cm_cm2_q8_0{,_n128}`, requires
    /// `caps.f8_coopmat() && caps.coopmat2 && gemm_f8cm.enabled`).
    pub gemm_f8cm_coopmat2: bool,
    /// `gemm.kq_fma`: the fp32 K-quant prefill GEMM for devices without an accelerated int8 dot
    /// (`native_gemm_kq_fma.comp`).
    pub gemm_kq_fma: bool,
    /// `gemm.kq_fma_split_k`: whether that GEMM may split its k range across workgroups
    /// (`splitk_reduce` summing the slices), or always runs one slice.
    pub gemm_kq_fma_split_k: bool,
    /// `gemm_kq_fma.{wide_fill_per_cu, split_k_per_cu}`: that GEMM's wide-tile grid floor and
    /// split-K aim, in workgroups per compute unit (the adapter's `KqFmaFill`).
    pub gemm_kq_fma_wide_fill_per_cu: usize,
    pub gemm_kq_fma_split_k_per_cu: usize,
    /// `gemm_proj.warp_min_m`: fewest rows that take the 8-warp `native_gemm_warp_f16` f16
    /// projection GEMM over `native_gemm_f16`.
    pub gemm_proj_warp_min_m: usize,
    /// `gemm.i8_coopmat_q8`: the int8 cooperative-matrix Q8_0 prefill GEMM
    /// (`native_gemm_i8cm_q8_0`).
    pub gemm_i8_coopmat_q8: bool,
    /// `gemm.float_coopmat`: the cooperative-matrix f16 and bf16 prefill GEMMs for float-weight
    /// Linears; off, they take the non-coopmat fma GEMM.
    pub gemm_float_coopmat: bool,
    /// `gemm.quant_coopmat`: the cooperative-matrix f16 prefill GEMMs for quantized-weight
    /// Linears; off, they take the non-coopmat tier.
    pub gemm_quant_coopmat: bool,
    /// `gemm.coopmat_fresh_acc`: the `_fa` twins of the cooperative-matrix f16 prefill GEMMs
    /// float, K-quant, Q2_0 and PQ2_0 weights take, which accumulate each k-tile from zero and
    /// add the tile into the running accumulators in f32.
    pub gemm_coopmat_fresh_acc: bool,
    /// `gemm.q2_warp@<format>`, in [`Q2_DTYPES`] order: the formats whose prefill takes the
    /// warp-tile cooperative-matrix GEMMs in place of their 64x64 tile ([`Tuning::gemm_q2_warp`]).
    pub gemm_q2_warp: [bool; Q2_DTYPES.len()],
    /// `gemm.cm8`: the 8x8x16 f16 cooperative-matrix tile, and with it the `native_gemm_warp`
    /// `_cm8` prefill GEMM, on a device whose only usable f16 tile it is (Intel Arc / ANV XMX).
    /// The device probe reads it to pick the f16 tile and turns it off where it cannot engage;
    /// the adapter reads it beside `caps.f16_coopmat_8x8()`, a tile `gemm.float_cm8` selects too.
    pub gemm_cm8: bool,
    /// `gemm.float_cm8`: the same 8x8x16 tile for F16 and BF16 weights alone, through the SIMD8
    /// `native_gemm_warp_f16_cm8_sg8` and `native_gemm_warp_bf16_cm8_sg8` prefill GEMMs. Independent of
    /// `gemm.cm8`, whose float builds run at a subgroup of 16: with both on, these come first for
    /// the float Linears they cover. The probe turns it off where the device lacks the tile or
    /// cannot pin a subgroup of 8.
    pub gemm_float_cm8: bool,
    /// `gemm.float_cm8_min_grid`: fewest 64x64 tiles for which a Linear takes those GEMMs.
    pub gemm_float_cm8_min_grid: usize,
    /// `gemm.mmq`: the non-coopmat tier's dense dp4a tile (`NcGemm::Mmq`) and the coopmat tier's
    /// Q4_K `matmul_mmq_q4k` arm; off falls to `gemm.kq_fma`, the fma warptile or the scalar GEMV.
    pub gemm_mmq: bool,
    /// `gemm.mmq_fallback`: the non-coopmat tiled prefill GEMM tier; off turns off all three of
    /// its tiles (dp4a `mmq`, fp32 K-quant `kq_fma`, and fma warptile) and makes `Linear`s stop
    /// counting as int8 for `mmq` in `prefill_is_f32_only`.
    pub gemm_mmq_fallback: bool,
    /// `gemm.dp4a_kq`: the non-coopmat tier's K-quant prefill GEMMs take the register-blocked
    /// packed-int8-dot kernel (`native_gemm_dp4a_kq.comp`) where its shape contract holds,
    /// rather than the per-dtype `native_gemm_mmq_*` tile.
    pub gemm_dp4a_kq: bool,
    /// `gemm.dp4a_kq_min_rows`: rows at or below which `gemm.dp4a_kq` keeps the smaller mmq tile.
    pub gemm_dp4a_kq_min_rows: usize,
    /// `gemm.mmq_lo@<format>`, in [`MMQ_DTYPES`] order: the formats whose non-coopmat tier prefill
    /// GEMMs run on two int8 codes per activation (`quant_q8.comp`'s `-DLO` and the GEMMs'
    /// `-DACT_LO` builds; [`Tuning::gemm_mmq_lo`]).
    pub gemm_mmq_lo: [bool; MMQ_DTYPES.len()],
    /// `gemm.act_scale`: per-row power-of-two activation scaling before f16 casts in the
    /// cooperative-matrix GEMMs (`off` or `row`).
    pub gemm_act_scale: crate::kernels::ActScale,
    /// `gemm.mmq_lo_joint`: the mmq tiles that read two codes per activation sum both as one
    /// integer (`-DACT_LO_JOINT`) where such a build exists.
    pub gemm_mmq_lo_joint: bool,
    /// `gemm.mmq_wide`: tile width of the wide, low-register non-coopmat dp4a prefill MMQ GEMM
    /// (`native_gemm_mmq_wide.comp`): `off`, `128x64`, or `128x128`.
    pub gemm_mmq_wide: crate::kernels::MmqWideTile,
    /// `gemm.mmq_wide_min_m`: fewest rows `m` that take `gemm.mmq_wide` instead of the 64x64 mmq
    /// tile.
    pub gemm_mmq_wide_min_m: usize,
    /// `gemm.fma_wide_min_m`: fewest rows `m` that take the wide float FMA prefill tile
    /// (`NcGemm::FmaWide`, `native_gemm_fma.comp` `-DWIDE`) instead of the 64x64 `NcGemm::Fma`
    /// tile.
    pub gemm_fma_wide_min_m: usize,
    /// `deltanet.prefill_mode`: the DeltaNet kernels a batched forward takes.
    pub deltanet_prefill: DeltaNetPrefill,
    /// `rmsnorm.*`: the 1024-wide decode RMSNorm build and fused Q8 activation quantization.
    pub rmsnorm_wide: bool,
    pub rmsnorm_wide_min_dim: usize,
    pub rmsnorm_fuse_q8: bool,
    pub rmsnorm_fuse_q8_max_dim: usize,
    pub rmsnorm_fuse_q8_max_rows: usize,
    pub rmsnorm_fuse_q8_wide_min_rows: usize,
    /// `quant_q8.experts_hi`: the routed experts' batched GEMMs on the outlier quantizer
    /// (`quant_q8.comp`'s `-DHI` build) where their weight format has a build that reads it.
    pub quant_q8_experts_hi: bool,
    /// `exl3.native`: an EXL3 model runs on its packed trellis (`Exl3Weights::Native`) rather than
    /// on dense F16 weights dequantized at load (`Exl3Weights::DenseF16Unpadded`).
    pub exl3_native: bool,
    /// `exl3.prefill_coopmat`: the f16 GEMM of a native EXL3 linear past `EXL3_MROW_MAX` rows may
    /// take the f16 cooperative-matrix tier (activations rounded to f16) on a device that has it;
    /// off takes the f32-activation fma GEMM.
    pub exl3_prefill_coopmat: bool,
    /// `exl3_dequant.tiles`: 16x16 trellis tiles per workgroup of `exl3_dequant` (the
    /// `exl3_dequant_t{2,4,8}` builds).
    pub exl3_dequant_tiles: usize,
    /// `exl3_mmv.warps`: 16-column output strips (one warp each) per workgroup of the decode GEMV:
    /// the `exl3_mmv_had_w{1,2,4}` builds when `exl3_mmv.fuse_had` folds the rotations in, the
    /// `exl3_mmv_w{1,2,4}` builds otherwise.
    pub exl3_mmv_warps: usize,
    /// `exl3_mmv.split_k`: the most k ranges the decode GEMV cuts the input into, each its own
    /// workgroups (`Recorder::exl3_mmv_splits`); a fused projection's `exl3_reduce_had` sums
    /// their planes, an unfused one's `splitk_reduce` does (none at 1).
    pub exl3_mmv_split_k: usize,
    /// `exl3_mmv.fuse_had`: fold a one-row EXL3 projection's forward and inverse Hadamard
    /// rotations into `exl3_mmv_had_w*` and `exl3_reduce_had` (two dispatches instead of up to
    /// four, bit-identical). Off keeps the separate `hadamard` and `exl3_mmv_w*` dispatches.
    pub exl3_mmv_fuse_had: bool,
    /// `queue.family`: which queue family inference submits on
    /// (`VulkanBackend::pick_queue_family`).
    pub queue_family: QueueFamily,
    /// `memory.wddm_budget_pct`: the percentage of each device-local heap a Windows discrete
    /// device's memory budget is held at (`ceiling_kind` in `vram/ceiling.rs`); 100 is no cap.
    pub wddm_budget_pct: u32,
    /// `memory.guard_headroom_mib`: the headroom, in MiB, below the true heap that the allocation
    /// guard and the KV-first placement share (`VramInfo::guard_headroom`).
    pub guard_headroom_mib: u32,
    /// `memory.post_kv_reserve_mib`: the device memory, in MiB, a live session commits after its
    /// KV cache, held back from the context re-clamp and the placement budgets
    /// (`VramInfo::post_kv_reserve`).
    pub post_kv_reserve_mib: u32,
    /// `memory.weight_overhead_bp`: the share, in parts per ten thousand, a pre-load fit adds to
    /// a weight or pager-arena commitment for first-fit arena tails and the driver's own memory
    /// (`VramInfo::weight_overhead_bp`).
    pub weight_overhead_bp: u32,
    /// `memory.staging_ring`: which memory the weight-load upload staging ring lives in
    /// (`VulkanBackend::weight_ring_placement`).
    pub staging_ring: StagingRing,
    /// `memory.upload`: how host weight bytes reach device-local memory (`MemoryPlan`).
    pub upload: MemoryUpload,
    /// `memory.placement`: where weights, KV cache, and activations live on an integrated GPU
    /// (`MemoryPlan`).
    pub placement: MemoryPlacement,
    /// `memory.block_min_mib`: the first shared block, in MiB, the pool opens in a memory type
    /// that is not host-visible (`pool::BlockSizing`).
    pub block_min_mib: u32,
    /// `memory.block_max_mib`: the largest shared block, in MiB, such a type grows to
    /// (`pool::BlockSizing`).
    pub block_max_mib: u32,
    /// `memory.retain_mib`: the cap, in MiB, on the empty shared blocks a memory type that is
    /// device-local and not host-visible keeps while it has more than one block open, the last
    /// block's included (`pool::BlockPolicy`); a type with one block open keeps it whatever this
    /// is. Forced to 0 without a live memory budget.
    pub retain_mib: u32,
    /// `memory.act_arena`: pack a static forward's used `Internal` activation tensors into one
    /// planned arena buffer instead of one buffer per tensor.
    pub memory_act_arena: bool,
    /// `logits.decode_row`: where the LM head writes a session's decode logits row.
    pub logits_decode_row: LogitsDecodeRow,
    /// `submit.initial_dispatches`: the submit splitter's cap before any forward has been
    /// measured (`0` = never split; an explicit `0` is the kill switch that prevents measurement
    /// from arming the splitter and disables the work bound).
    pub submit_initial_dispatches: usize,
    /// `submit.budget_ms`: the estimated GPU time past which a dispatch is cut into ranges and
    /// a submit is closed at the next op boundary (`0` = no work bound; see `crate::work`).
    pub submit_budget_ms: u32,
    /// `submit.prior_gflops`: the throughput the work estimate assumes for a kernel this process
    /// has not measured yet, in GFLOP/s for the whole device.
    pub submit_prior_gflops: u32,
    /// `submit.ubatch_rows`: default prefill chunk height (rows per forward) when `device.ubatch`
    /// / `INFR_UBATCH` / `--ubatch` is unset; adaptive VRAM placement may still clamp lower.
    pub submit_ubatch_rows: usize,
    /// `submit.early_dispatches`: dispatches after which a resident forward submits its open
    /// segment, once (`0` = off).
    pub submit_early_dispatches: usize,
}

/// `rmsnorm.fuse_q8_wide_min_rows`'s default.
pub(crate) const DEFAULT_RMSNORM_FUSE_Q8_WIDE_MIN_ROWS: usize = 32;

impl Tuning {
    /// Whether a norm of `rows` rows of `dim` elements is within the row ceiling and narrow
    /// enough, or has rows enough, to quantize its output in the same dispatch
    /// (`rmsnorm.fuse_q8_max_rows`, `rmsnorm.fuse_q8_max_dim`, `rmsnorm.fuse_q8_wide_min_rows`).
    pub fn rmsnorm_q8_width_fuses(&self, rows: usize, dim: usize) -> bool {
        rows <= self.rmsnorm_fuse_q8_max_rows
            && (dim <= self.rmsnorm_fuse_q8_max_dim || rows >= self.rmsnorm_fuse_q8_wide_min_rows)
    }

    /// `mmv_mw.decode_int8` for `dt`: whether its one-row `Linear` takes the int8 decode GEMVs,
    /// and an MTP verify batch the int8 multi-row GEMV, so the two streams agree. `false` for a
    /// format the parameter has no qualifier for, which has no int8 decode arm.
    pub fn mmv_decode_int8(&self, dt: infr_core::DType) -> bool {
        MMV_MW_DTYPES
            .iter()
            .position(|&(_, d)| d == dt)
            .is_some_and(|i| self.mmv_mw_decode_int8[i])
    }

    /// `mmv_mrow.prefill_int8` for `dt`: whether an ordinary (non-verify) batched forward of its
    /// `Linear` may take the int8 multi-row GEMV. `false` for a format the parameter has no
    /// qualifier for, which has no int8 multi-row arm.
    pub fn mmv_prefill_int8(&self, dt: infr_core::DType) -> bool {
        MMV_MW_DTYPES
            .iter()
            .position(|&(_, d)| d == dt)
            .is_some_and(|i| self.mmv_mrow_prefill_int8[i])
    }

    /// `gemm.q2_warp` for `dt`; `false` for a format the parameter has no qualifier for.
    pub fn gemm_q2_warp(&self, dt: infr_core::DType) -> bool {
        Q2_DTYPES
            .iter()
            .position(|&(_, d)| d == dt)
            .is_some_and(|i| self.gemm_q2_warp[i])
    }

    /// Whether this tuning resolves to the all-float activation lineup on `caps`: `true` when
    /// `linear.lineup = float`, or when `linear.lineup = auto` and the device has no packed int8
    /// dot (`!caps.i8_dot`).
    pub fn float_lineup(&self, caps: &infr_core::backend::Capabilities) -> bool {
        match self.linear_lineup {
            LinearLineup::Float => true,
            LinearLineup::Int8 => false,
            LinearLineup::Auto => !caps.i8_dot,
        }
    }

    /// Whether packed int8 dot-product (`dp4a`) kernels may run on `caps`: the device has the dot
    /// (`caps.i8_dot`) and the lineup is not `float`. Every int8 Linear, verify, and MoE lowering
    /// gate reads this instead of a bare `caps.i8_dot`.
    pub fn int8_dot_active(&self, caps: &infr_core::backend::Capabilities) -> bool {
        caps.i8_dot && !self.float_lineup(caps)
    }

    /// Whether int8 cooperative-matrix kernels (`i8cm_q8`, `i8cm_kq`, `moe.coopmat_experts`,
    /// `moe.coopmat_mxfp4`, `moe.coopmat_q5_0_q8_0`) are allowed by the lineup: disabled under
    /// `linear.lineup = float`.
    pub fn int8_coopmat_allowed(&self) -> bool {
        self.linear_lineup != LinearLineup::Float
    }

    /// Whether the int8 cooperative-matrix `EXPERT_GRID` batched MoE expert GEMM is enabled for
    /// `dtype`: `moe.coopmat_experts` covers `Q4_K` and `Q6_K`, `moe.coopmat_mxfp4` covers
    /// `MXFP4`, and `moe.coopmat_q5_0_q8_0` covers `Q5_0` and `Q8_0`.
    pub fn moe_coopmat_for(&self, dtype: infr_core::DType) -> bool {
        match dtype {
            infr_core::DType::Q4K | infr_core::DType::Q6K => self.moe_coopmat_experts,
            infr_core::DType::Mxfp4 => self.moe_coopmat_mxfp4,
            infr_core::DType::Q5_0 | infr_core::DType::Q8_0 => self.moe_coopmat_q5_0_q8_0,
            _ => false,
        }
    }

    /// `gemm.mmq_lo` for `dt`: whether the non-coopmat tier's int8 prefill GEMMs run on two int8
    /// codes per activation. `false` for a format the parameter has no qualifier for, which is not
    /// in the dense dp4a MMQ tier.
    pub fn gemm_mmq_lo(&self, dt: infr_core::DType) -> bool {
        MMQ_DTYPES
            .iter()
            .position(|&(_, d)| d == dt)
            .is_some_and(|i| self.gemm_mmq_lo[i])
    }
}
