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
//! - `load` — the layers folded into a `Config` (`ConfigLayer`, `Config::load*`).
//! - `error` — `ConfigError`.
//! - `suggest` — the did-you-mean for a mistyped path.
//! - `tune` — the kernel tuning entries each layer parser collects.
//! - One module per group of settings: `device`, `sampling`, `kv`, `paging`, `kernels`, `spec`,
//!   `diagnostics` (profiling and debug), `hub`, `serve`, `rope`.
//!
//! Invariants: no globals (R4) — `Config::load` returns a VALUE; no policy in the layer parsers
//! (R5) — clamping and defaulting live in `Default` and the typed accessors; the resolved
//! `Config` is BORROWED at every read site, never cloned, and resolved once at construction
//! rather than re-read per call (R6); field names are POSITIVE, and so are their variables.

pub mod cli;
mod device;
mod diagnostics;
pub mod env;
mod error;
pub mod file;
mod hub;
mod kernels;
mod kv;
mod load;
pub mod manifest;
mod paging;
pub mod partial;
mod rope;
mod sampling;
mod serve;
mod spec;
mod suggest;
pub mod tune;

#[cfg(test)]
mod tests;

pub use cli::ConfigOverrides;
pub use device::{
    parse_device_spec, vulkan_dev_spec, DeviceCfg, MultiCfg, PartialDeviceCfg, PartialMultiCfg,
};
pub use diagnostics::{DebugCfg, MetalDeviceTime, PartialDebugCfg, PartialProfCfg, ProfCfg};
pub use error::ConfigError;
pub use hub::{HubCfg, PartialHubCfg};
pub use kernels::{
    CpuCfg, KernelCfg, MetalCfg, PackedTile, PartialCpuCfg, PartialKernelCfg, PartialMetalCfg,
    PartialTuningCfg, PartialVulkanCfg, TuningCfg, VulkanCfg, MIN_BDA_CHUNK_SIZE,
};
pub use kv::{KvCfg, PartialKvCfg};
pub use load::{announce_file_diagnostics, ConfigLayer};
pub use paging::{PagingCfg, PartialPagingCfg};
pub use partial::{ConfigValue, SetPathError};
pub use rope::{PartialRopeCfg, RopeCfg, RopeScaling, YarnOptIn};
pub use sampling::{PartialSamplingCfg, SamplingCfg, TEMPERATURE_RANGE, TOP_P_RANGE};
pub use serve::{PartialServeCfg, ServeCfg};
pub use spec::{PartialSpecCfg, SpecCfg};
pub use tune::{TuneEntry, TuneLevel, TuneMap};

#[cfg(test)]
use load::unknown_env_names;
use partial::cfg_struct;
use suggest::suggest_path;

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
