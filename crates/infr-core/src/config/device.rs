//! Which devices run the model, and the grammar of the specs that name them.

use super::partial::cfg_struct;
#[cfg(doc)]
use super::KvCfg;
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
