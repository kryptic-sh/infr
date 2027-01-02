//! The typed, immutable, explicitly-passed engine configuration.
//!
//! Layers, later wins: `Default` (the built-in behaviour) < config file (TOML) < environment
//! (`INFR_*`) < CLI flags. Each layer parses into a `PartialConfig` — every leaf
//! `Option`-wrapped — and the layers are folded, so a layer only overrides a field it actually
//! specifies.
//!
//! ```no_run
//! # use infr_core::config::{Config, ConfigOverrides};
//! let cfg = std::sync::Arc::new(Config::load(&ConfigOverrides::default())?);
//! # Ok::<(), infr_core::config::ConfigError>(())
//! ```
//!
//! [`manifest`] lists every `INFR_*` variable that is a setting in
//! `KEYS`, and in `NOT_MIGRATED` the ones that are not: build-time constants, test and probe
//! knobs and fixtures, and a CLI flag's `env =` fallback. Tests fail on an `INFR_*` name in the
//! tree that the manifest does not account for, and on a direct read of one outside the config
//! layer, test fixtures aside.
//!
//! Module map:
//! - `partial` — the `cfg_struct!` macro that generates both halves, plus the value grammar.
//! - [`env`](mod@env) — the `INFR_*` layer, parsed through an INJECTED reader.
//! - [`file`](mod@file) — TOML → `PartialConfig`, plus the path lookup.
//! - `cli` — `ConfigOverrides` (clap flags + `--set`) → `PartialConfig`.
//! - `manifest` — the checked-in key table: env name → config path → grammar.
//! - `load` — the layers folded into a `Config` (`ConfigLayer`, `Config::load*`).
//! - `error` — `ConfigError`.
//! - `suggest` — the did-you-mean for a mistyped path.
//! - `tune` — the kernel tuning entries each layer parser collects.
//! - One module per group of settings: `device`, `sampling`, `kv`, `paging`, `kernels`, `spec`,
//!   `diagnostics` (profiling and debug), `hub`, `serve`, `rope`, `chat`.
//!
//! Invariants: no global `Config` — `Config::load` returns a VALUE; the layer parsers fill in no
//! defaults, so a layer specifies only what it was given; field names are POSITIVE, and so are
//! their variables.

mod chat;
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
mod reader_scan;
#[cfg(test)]
mod tests;

pub use chat::{ChatCfg, PartialChatCfg};
pub use cli::ConfigOverrides;
pub use device::{
    AllReduceDType, DeviceCfg, ExpertParallelSplit, MultiCfg, PartialDeviceCfg, PartialMultiCfg,
    parse_device_spec, resolve_vulkan_dev_index, vulkan_dev_spec,
};
pub use diagnostics::{DebugCfg, MetalDeviceTime, PartialDebugCfg, PartialProfCfg, ProfCfg};
pub use error::ConfigError;
pub use hub::{HubCfg, PartialHubCfg};
pub use kernels::{
    CpuCfg, KernelCfg, MIN_BDA_CHUNK_SIZE, MetalCfg, PackedTile, PartialCpuCfg, PartialKernelCfg,
    PartialMetalCfg, PartialTuningCfg, PartialVulkanCfg, TuningCfg, VALID_SUBGROUP_WIDTHS,
    VulkanCfg,
};
pub use kv::{KvCfg, PartialKvCfg};
pub use load::{ConfigLayer, announce_file_diagnostics};
pub use paging::{PagingCfg, PartialPagingCfg};
pub use partial::{ConfigValue, SetPathError};
pub use rope::{PartialRopeCfg, RopeCfg, RopeScaling, YarnOptIn};
pub use sampling::{
    MAX_REPEAT_LAST_N, MIN_P_RANGE, PENALTY_RANGE, PartialSamplingCfg, SamplingCfg,
    TEMPERATURE_RANGE, TOP_P_RANGE, valid_repeat_penalty,
};
pub use serve::{PartialServeCfg, ServeCfg, ServeModelCfg, ServeModelMap};
pub use spec::{PartialSpecCfg, SpecCfg};
pub use tune::{TuneEntry, TuneLevel, TuneMap};

#[cfg(test)]
use load::unknown_env_names;
use partial::cfg_struct;
use suggest::suggest_path;

cfg_struct! {
    /// The whole resolved configuration. Build it once (in `main()`, or by a library caller),
    /// wrap it in an `Arc`, and hand it to the backends and sessions. There is deliberately NO
    /// global and no interior mutability: a `Config` is a value.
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
            /// Chat prompt rendering.
            chat: ChatCfg => PartialChatCfg,
            /// Debug switches.
            debug: DebugCfg => PartialDebugCfg,
        }
        leaves {}
    }
}
