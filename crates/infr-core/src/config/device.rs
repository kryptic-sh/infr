//! Which devices run the model, and the grammar of the specs that name them.

#[cfg(doc)]
use super::KvCfg;
use super::partial::cfg_struct;
use crate::SizeSpec;

cfg_struct! {
    /// Device selection and batch shape (`INFR_DEV`, `INFR_CTX`, `INFR_UBATCH`, threads).
    DeviceCfg / PartialDeviceCfg {
        /// `INFR_DEV`: the raw device spec. TWO parsers consume it and they are NOT shared —
        /// `infr-cli`'s `parse_dev_spec` (→ a `Backend`) and `infr-vulkan`'s
        /// `resolve_infr_dev_index` (→ a physical-device index). The config carries the STRING.
        dev: Option<String> = None,
        /// `INFR_CTX`: context length (the shared size grammar).
        ctx: Option<SizeSpec> = None,
        /// `INFR_UBATCH`: prefill micro-batch rows. `None` = no usable value; the fallback,
        /// which is smaller on an integrated GPU, is chosen where the value is read.
        ubatch: Option<usize> = None,
        /// Was `INFR_UBATCH` / `--ubatch` supplied AT ALL, usable or not? A SEPARATE flag
        /// rather than `ubatch.is_some()`, like [`KvCfg::type_k_specified`], because the two
        /// consumers disagree about an unusable value: `INFR_UBATCH=0` (a malformed number is
        /// an error in the env layer) yields NO chunk height (the value is taken only above
        /// zero) yet still counts as "the user pinned a height", which the seam's dense
        /// placement sweeps read (`user_pinned_ubatch` in `infr-llama`) to skip themselves.
        /// With one `Option` for both, `-u 0` would silently re-enable the sweeps.
        ubatch_specified: bool = false,
        /// `INFR_UBATCH_PARALLEL`: prefill chunk for a sequence sharing the GPU (`serve -np N`).
        ubatch_parallel: usize = 256,
        /// `INFR_GPU_WAIT_TIMEOUT_MS`: how long one host wait on GPU work may take before the
        /// backend gives up, reports the submit it was waiting on and refuses further work
        /// (`0` = wait forever, for debugging). `None` = the backend's default; the Vulkan backend
        /// refuses any other value under its minimum at creation.
        gpu_wait_timeout_ms: Option<u64> = None,
        /// Worker threads. Sourced from the CLI's `-t` or the config file; configures rayon's
        /// global thread pool directly. Not an `INFR_*` knob.
        threads: Option<usize> = None,
    }
}

/// Wire dtype for multi-GPU tensor-parallel and expert-parallel all-reduce transport
/// (`multi.allreduce_dtype`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum AllReduceDType {
    /// Full-precision f32 wire transport (the default; exact bit-identity, zero cast overhead).
    #[default]
    F32,
    /// IEEE 754 f16 wire transport (half PCIe/host-bounce bandwidth, reduced in f32).
    F16,
    /// bfloat16 wire transport (half PCIe/host-bounce bandwidth, full f32 exponent range, reduced
    /// in f32).
    Bf16,
}

impl AllReduceDType {
    /// Wire element width in bytes (`4` for `F32`, `2` for `F16` and `Bf16`).
    pub const fn bytes_per_elem(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F16 | Self::Bf16 => 2,
        }
    }
}

impl std::str::FromStr for AllReduceDType {
    type Err = ();

    fn from_str(s: &str) -> Result<Self, ()> {
        match s.trim().to_ascii_lowercase().as_str() {
            "f32" => Ok(Self::F32),
            "f16" => Ok(Self::F16),
            "bf16" => Ok(Self::Bf16),
            _ => Err(()),
        }
    }
}

impl std::fmt::Display for AllReduceDType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::F32 => "f32",
            Self::F16 => "f16",
            Self::Bf16 => "bf16",
        })
    }
}

/// How routed experts are distributed across devices under expert parallelism
/// (`multi.expert_parallel_split` / `INFR_MULTI_EP_SPLIT`).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum ExpertParallelSplit {
    /// Equal `E / W` bands across all devices (the default; requires `W | E`).
    #[default]
    Equal,
    /// Fill discrete GPU(s) first after reserving dense/KV headroom and spill remaining overflow
    /// experts to secondary/iGPU ranks (or split proportionally when all GPUs share a class).
    Auto,
    /// Explicit per-rank expert counts, e.g. `[24, 8]` or `"24,8"`. Every count must be `>= 1`;
    /// the rank count and sum are validated against the world size and model's `n_expert` when
    /// opening the backend.
    Counts(Vec<usize>),
}

impl std::str::FromStr for ExpertParallelSplit {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let trimmed = s.trim();
        if trimmed.eq_ignore_ascii_case("equal") {
            return Ok(Self::Equal);
        }
        if trimmed.eq_ignore_ascii_case("auto") {
            return Ok(Self::Auto);
        }
        if trimmed.is_empty() {
            return Err(
                "expected 'equal', 'auto', or comma-separated positive expert counts (e.g. '24,8')"
                    .to_string(),
            );
        }
        let mut counts = Vec::new();
        for part in trimmed.split(',') {
            let p = part.trim();
            let n: usize = p.parse().map_err(|_| {
                format!(
                    "expected 'equal', 'auto', or comma-separated positive expert counts (got {s:?})"
                )
            })?;
            if n == 0 {
                return Err(format!(
                    "expert count must be >= 1 in '{s}' (every EP rank must own at least one \
                     expert)"
                ));
            }
            counts.push(n);
        }
        Ok(Self::Counts(counts))
    }
}

impl std::fmt::Display for ExpertParallelSplit {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Equal => f.write_str("equal"),
            Self::Auto => f.write_str("auto"),
            Self::Counts(counts) => {
                for (i, n) in counts.iter().enumerate() {
                    if i > 0 {
                        f.write_str(",")?;
                    }
                    write!(f, "{n}")?;
                }
                Ok(())
            }
        }
    }
}

cfg_struct! {
    /// Multi-GPU splits and their host/P2P transport. There are no per-device configs: every
    /// backend in a multi-GPU process gets the SAME `Arc<Config>`.
    MultiCfg / PartialMultiCfg {
        /// `INFR_PIPELINE`: layer-split device list, minimum 2 devices.
        pipeline: Option<Vec<usize>> = None,
        /// `INFR_TENSOR_PARALLEL`: minimum 2 devices.
        tensor_parallel: Option<Vec<usize>> = None,
        /// `INFR_EXPERT_PARALLEL`: minimum **1** device, unlike the splits above.
        expert_parallel: Option<Vec<usize>> = None,
        /// `INFR_MULTI_EP_SPLIT`: how routed experts are split across EP ranks (`equal`, `auto`,
        /// or explicit per-rank counts such as `24,8` / `[24, 8]`).
        expert_parallel_split: ExpertParallelSplit = ExpertParallelSplit::Equal,
        /// `INFR_PIPELINE_P2P`: move data GPU to GPU rather than through host RAM.
        pipeline_p2p: bool = true,
        /// `INFR_TP_P2P`.
        tp_p2p: bool = true,
        /// `INFR_EP_P2P`.
        ep_p2p: bool = true,
        /// `INFR_MULTI_ALLREDUCE_DTYPE`: wire dtype for TP/EP all-reduce (`f32`, `f16`, or
        /// `bf16`). `f32` (default) keeps the zero-cast f32 path; `f16`/`bf16` halve PCIe and
        /// host-bounce bus traffic while reducing in f32.
        allreduce_dtype: AllReduceDType = AllReduceDType::F32,
    }
}

/// One device of a list: `VulkanN` or a bare index.
pub(super) fn parse_device(part: &str) -> Result<usize, String> {
    part.strip_prefix("Vulkan")
        .unwrap_or(part)
        .parse::<usize>()
        .map_err(|_| format!("'{part}' is not VulkanN or a device index"))
}

/// Parse a multi-GPU device spec (`Vulkan0,Vulkan1,…`; a bare index `N` is also accepted) into
/// physical device indices, requiring at least `min` of them.
///
/// **The one copy of this grammar**: the env layer, the TOML file and `--set` all come here, or,
/// for a TOML array's elements, to `parse_device`.
///
/// `min` is the fewest devices the caller accepts. It differs per setting, since expert
/// parallelism works on one device and a split needs more. `0` skips the check, which is what
/// the `--set`/TOML value grammar wants: a count bound is policy and belongs to the consumer,
/// while the env layer applies it so that too few devices is a loud error.
///
/// Empty and whitespace-only segments are skipped (`" 0 , 1 ,2, "` is three devices). The error
/// text names no key: the caller prefixes it with the `INFR_*` variable or the dotted path the
/// spec came from.
pub fn parse_device_spec(spec: &str, min: usize) -> Result<Vec<usize>, String> {
    let devs: Vec<usize> = spec
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(parse_device)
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

/// Parse an `INFR_DEV` / `--dev` value into the Vulkan physical-device index it asks for (`None`
/// = use the discrete default, or a non-Vulkan backend was named). Unparseable Vulkan specs
/// return an error naming the invalid value.
pub fn resolve_vulkan_dev_index(spec: Option<&str>) -> std::result::Result<Option<usize>, String> {
    let (Some(spec), Some(s)) = (spec, vulkan_dev_spec(spec)) else {
        return Ok(None);
    };
    let lower = s.to_ascii_lowercase();
    let idx_str = lower.strip_prefix("vulkan").unwrap_or(&lower);
    let idx: usize = idx_str.parse().map_err(|_| {
        format!("INFR_DEV/--dev: expected `VulkanN` (e.g. Vulkan0, Vulkan1), got `{spec}`")
    })?;
    Ok(Some(idx))
}
