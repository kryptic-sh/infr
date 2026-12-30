//! Which backend a command runs on: the `--dev` / `device.dev` decision.

use crate::*;

/// The backend selected for a forward. Produced by the ONE decision function [`resolve_backend`]
/// (from `--dev` + whatever `device.dev` the other layers carry) and by the ONE reader
/// [`selected_backend`] (from the resolved [`Config`] alone) — so `--dev`,
/// [`DeviceOpts::overrides`](crate::cli::DeviceOpts::overrides) and every command's backend funnel
/// (`run`/`serve`/`bench`) can never disagree on the pick. Nothing publishes `INFR_DEV` back into
/// the environment; the CLI layer of the `Config` is the whole delivery mechanism.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Backend {
    /// A Vulkan GPU. `Some("Vulkan1")` pins a device (carried as `device.dev`); `None` =
    /// the default "first discrete GPU, else device 0".
    Vulkan(Option<String>),
    /// The Apple GPU (`device.dev = "metal"` / `INFR_DEV=metal`).
    Metal,
    /// The CPU reference backend (`device.dev = "cpu"` / `INFR_DEV=cpu`).
    Cpu,
}

/// The INHERITED half of the device decision, so the backend DECISION
/// ([`resolve_backend`]/[`selected_backend`]) is a pure, unit-testable function of its inputs rather
/// than a scatter of ad-hoc `std::env::var` reads with drifting precedence.
///
/// `device.dev` is the SINGLE device-selection knob (`INFR_DEV`, or `[device] dev` in the config
/// file, same grammar as `--dev`); it reaches this struct through the resolved [`Config`]
/// rather than through a direct `std::env::var`. The old `INFR_METAL=1`/`INFR_CPU=1` flags were
/// removed cleanly (no aliases) — use `INFR_DEV=metal`/`cpu`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
struct BackendEnv {
    /// The device spec (`VulkanN`/`metal`/`cpu`), if non-empty.
    dev: Option<String>,
}

impl BackendEnv {
    /// The device spec the resolved config carries. The empty-string filter is this consumer's
    /// policy and stays here (the config layer keeps the raw spec, because
    /// [`infr_core::config::resolve_vulkan_dev_index`] tolerates an empty value and this parser
    /// does not).
    fn from_cfg(cfg: &Config) -> Self {
        Self {
            dev: cfg.device.dev.clone().filter(|s| !s.trim().is_empty()),
        }
    }
}

/// Parse a device spec (from `--dev` OR `INFR_DEV`) — the ONE grammar: a Vulkan GPU
/// (`Vulkan0`/`Vulkan1`/…), `metal`, or `cpu`, case-insensitive. The original casing is preserved
/// for the Vulkan spec (the deep reader re-parses it). Errors carry only the "expected forms" tail;
/// the caller wraps it with which source (`--dev` vs `INFR_DEV`) was bad.
pub fn parse_dev_spec(d: &str) -> anyhow::Result<Backend> {
    let lower = d.trim().to_ascii_lowercase();
    if lower.starts_with("vulkan") {
        Ok(Backend::Vulkan(Some(d.trim().to_string())))
    } else if lower == "metal" {
        Ok(Backend::Metal)
    } else if lower == "cpu" {
        Ok(Backend::Cpu)
    } else {
        anyhow::bail!("expected a Vulkan GPU like `Vulkan0`/`Vulkan1`, `metal`, or `cpu`");
    }
}

/// The SINGLE backend decision, shared by `--dev` resolution and the per-command readers.
///
/// Precedence (mirrors how `--ctx`/`-u`/`-t` relate to their envs): the `--dev` flag > the
/// `INFR_DEV` env (SAME grammar/parser as `--dev`) > the default (Metal on macOS; `Vulkan(None)` =
/// first discrete GPU, else device 0 elsewhere). A garbage `--dev`/`INFR_DEV` errors early. The
/// legacy `INFR_METAL`/`INFR_CPU` flags were removed cleanly — they are no longer read;
/// `INFR_DEV=metal`/`cpu` replaces them.
fn resolve_backend(dev: Option<&str>, env: BackendEnv) -> anyhow::Result<Backend> {
    // 1. an explicit `--dev` flag wins outright.
    if let Some(d) = dev {
        return parse_dev_spec(d).with_context(|| format!("invalid --dev `{d}`"));
    }
    // 2. `INFR_DEV` — the device-selection env, same grammar as `--dev`.
    if let Some(d) = env.dev.as_deref() {
        return parse_dev_spec(d).with_context(|| format!("invalid INFR_DEV `{d}`"));
    }
    // 3. default: Metal when compiled in (macOS default), Vulkan when compiled in (Linux/Windows
    //    default), else CPU (pure CPU-only build).
    #[cfg(metal_backend)]
    {
        Ok(Backend::Metal)
    }
    #[cfg(vulkan_backend)]
    {
        Ok(Backend::Vulkan(None))
    }
    #[cfg(not(any(vulkan_backend, metal_backend)))]
    {
        Ok(Backend::Cpu)
    }
}

/// The backend the resolved [`Config`] selects — the ONE reader precedence for `run`/`serve`/
/// `bench`'s backend funnels. Equivalent to `resolve_backend(None, BackendEnv::from_cfg(cfg))`: an
/// explicit `--dev` already won inside the config fold (the CLI layer beats the env layer), so the
/// `None` arg is right, but a garbage `INFR_DEV`/`[device] dev` DOES surface here.
pub fn selected_backend(cfg: &Config) -> anyhow::Result<Backend> {
    resolve_backend(None, BackendEnv::from_cfg(cfg))
}

/// The refusal of the Metal backend by a build that has none.
pub fn metal_unavailable() -> anyhow::Error {
    #[cfg(target_os = "macos")]
    {
        anyhow::anyhow!(
            "this binary was built without Metal support \
             (CPU-only build; rebuild without --no-default-features or enable --features metal)"
        )
    }
    #[cfg(not(target_os = "macos"))]
    {
        anyhow::anyhow!("the Metal backend is only available on macOS")
    }
}

/// The refusal of the Vulkan backend by a build that has none.
pub fn vulkan_unavailable() -> anyhow::Error {
    #[cfg(target_os = "macos")]
    {
        anyhow::anyhow!("the Vulkan backend is not available on macOS")
    }
    #[cfg(not(target_os = "macos"))]
    {
        anyhow::anyhow!(
            "this binary was built without Vulkan support \
             (CPU-only build; rebuild without --no-default-features or enable --features vulkan)"
        )
    }
}

/// The `device.dev` spelling for a parsed [`Backend`] — the inverse of [`parse_dev_spec`], and the
/// value `--dev` contributes to the CLI config layer. That layer is now the ONLY route to a
/// backend's device pick: it takes `cfg.device.dev` off the `Arc<Config>` it is constructed with, so
/// nothing re-publishes `INFR_DEV` any more.
pub fn dev_spec_of(backend: &Backend) -> String {
    match backend {
        Backend::Vulkan(Some(d)) => d.clone(),
        // Unreachable from `parse_dev_spec` (it always carries the spec) — spelled out so a future
        // parser change cannot silently publish the wrong device.
        Backend::Vulkan(None) => "vulkan".to_string(),

        Backend::Metal => "metal".to_string(),
        Backend::Cpu => "cpu".to_string(),
    }
}

#[cfg(test)]
#[path = "backend_tests.rs"]
mod tests;
