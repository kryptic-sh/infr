//! The tuning table's tests: the schema, the rows' hygiene, parameter ranges, the resolution order
//! and failure handling, the shader inventory, and the snapshot of every fixture device's resolved
//! set.
//!
//! One child module per concern; the per-family row and parameter tests live in `match_keys/`,
//! with `shared` there for the tests that span families.

use std::path::{Path, PathBuf};

use infr_core::config::{Config, ConfigLayer, ConfigOverrides, PartialConfig};

use super::classes::{SHADER_CLASSES, ShaderClass};
use super::families::{self, Kind, PARAMS, Value};
use super::resolve::{self, Resolved, resolve_with};
use super::table::{self, Row};
use super::{
    ATTN_PREFILL_MAX_SPLITS, AttnMrowsMode, AttnSplit, DeltaNetPrefill, DeviceFacts,
    FLASH_FOLD_MAX_SPLITS, LogitsDecodeRow, MMQ_DTYPES, MMV_MW_DTYPES, QueueFamily, ShortPipeline,
    StagingRing, Tuning, arch_from_name, arch_name,
};

mod audit;
mod builtin_table;
mod defaults;
mod fixtures;
mod inventory;
mod match_keys;
mod params;
mod precedence;
mod ranges;
mod report;
mod resolution;
mod width;

use fixtures::{cli_layer, env_cfg, env_layer, file_layer, resolve_fixture, tuning_dir, value_of};
pub use fixtures::{fixture, fixture_tuning, fixture_tuning_env, fixtures};
use resolution::{DEFAULT_DECODE_INT8, DEFAULT_DECODE_INT8_NO_Q4K, decode_int8_set, rows};
