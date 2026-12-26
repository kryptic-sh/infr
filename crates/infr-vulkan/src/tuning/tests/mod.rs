//! The tuning table's tests (`docs/plan/10-tunable-kernels.md` §3.6): the schema, the rows'
//! hygiene, parameter ranges, the resolution order and failure handling, the shader inventory, and
//! the snapshot of every fixture device's resolved set.
//!
//! One child module per concern; the per-family row and parameter tests live in `match_keys/`,
//! with `shared` there for the tests that span families.

use std::path::{Path, PathBuf};

use infr_core::config::{Config, ConfigLayer, ConfigOverrides, PartialConfig};

use super::classes::{ShaderClass, SHADER_CLASSES};
use super::families::{self, Kind, Value, PARAMS};
use super::resolve::{self, resolve_with, Resolved};
use super::table::{self, Row};
use super::{
    arch_from_name, arch_name, AttnMrowsMode, AttnSplit, DeltaNetPrefill, DeviceFacts,
    LogitsDecodeRow, QueueFamily, StagingRing, Tuning, ATTN_PREFILL_MAX_SPLITS,
    FLASH_FOLD_MAX_SPLITS, I8CM_KQ_DTYPES, MMQ_DTYPES, MMV_MW_DTYPES,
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
pub(crate) use fixtures::{fixture, fixture_tuning, fixture_tuning_env, fixtures};
use resolution::{decode_int8_set, rows, DEFAULT_DECODE_INT8, DEFAULT_DECODE_INT8_NO_Q4K};
