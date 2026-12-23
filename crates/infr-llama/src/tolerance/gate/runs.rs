//! Which runs the gate holds a model to, read off its rows: per table, per depth and per rope,
//! and whether a file or a session is the one a run asks for.

use crate::tolerance::table::{lookup_in, DEEP_TABLE};
use crate::tolerance::{lookup, Entry, PathClass};
use crate::SeamModel;
use anyhow::{anyhow, Result};

/// The entry of `rows` (a case's table, [`Case::rows`]) for `table` and `class`, or the error a
/// caller-supplied pair with no row gets.
///
/// [`Case::rows`]: super::Case::rows
pub(crate) fn entry(
    rows: &'static [Entry],
    table: &str,
    class: PathClass,
) -> Result<&'static Entry> {
    lookup_in(rows, table, class)
        .ok_or_else(|| anyhow!("the tolerance table has no {class:?} row for {table}"))
}

use PathClass::{Float, FloatNoCoopmat, Int8, KvQ8};

/// A quantized model: the production kernels at both prefill chunk heights, and the same with
/// every int8-activation kernel off, once more on the static per-token decode path.
const QUANT_RUNS: &[(&str, PathClass)] = &[
    ("gpu", Int8),
    ("gpu-ub32", Int8),
    ("gpu-float", Float),
    ("gpu-float-ub32", Float),
    ("gpu-float-static", Float),
];

/// The int8-free runs once more with the cooperative-matrix tier off, for a model whose Float row
/// cannot be tight on the f16 operands of the cooperative-matrix prefill GEMMs (gemma-3): the
/// prefill GEMMs then take f32 operands on every device, at both chunk heights and on the static
/// per-token decode path.
const NOCOOPMAT_RUNS: &[(&str, PathClass)] = &[
    ("gpu-float-nocoopmat", FloatNoCoopmat),
    ("gpu-float-nocoopmat-ub32", FloatNoCoopmat),
    ("gpu-float-nocoopmat-static", FloatNoCoopmat),
];

/// A float-weight model: the production kernels at both prefill chunk heights, and the static
/// per-token decode path.
const FLOAT_RUNS: &[(&str, PathClass)] = &[
    ("gpu", Float),
    ("gpu-ub32", Float),
    ("gpu-float-static", Float),
];

/// A routed-expert model with float expert banks: the production kernels on the replayed
/// per-token decode, and on the static one.
const MOE_RUNS: &[(&str, PathClass)] = &[("gpu", Float), ("gpu-float-static", Float)];

/// The runs the gate holds the model named `table` to, each a [`GPU_CONFIGS`] name with the
/// class whose row it is scored against; `None` for a model with no row. Read off the rows the
/// table has for the model, so that every row is scored by some run and no run lacks a row
/// (`every_row_is_scored_by_its_models_runs`):
///
/// - an Int8 row marks a quantized model: its shipped kernels are the int8-activation ones, held
///   to that row, and the same model with them off is held to its Float row;
/// - otherwise the shipped kernels are float ones, held to the Float row, on the two decode
///   paths only when the row is a routed-expert model's (which takes no batched prefill);
/// - a FloatNoCoopmat row adds the runs with the cooperative-matrix tier off, and a KvQ8 row the
///   int8-free run on the q8 KV cache.
///
/// [`GPU_CONFIGS`]: super::GPU_CONFIGS
pub fn runs_for(table: &str) -> Option<Vec<(&'static str, PathClass)>> {
    let float = lookup(table, Float)?;
    let mut runs = if lookup(table, Int8).is_some() {
        QUANT_RUNS.to_vec()
    } else if float.route_near_tie.is_some() {
        MOE_RUNS.to_vec()
    } else {
        FLOAT_RUNS.to_vec()
    };
    if lookup(table, FloatNoCoopmat).is_some() {
        runs.extend_from_slice(NOCOOPMAT_RUNS);
    }
    if lookup(table, KvQ8).is_some() {
        runs.push(("gpu-kv-q8-float", KvQ8));
    }
    Some(runs)
}

/// The classes that still run under an opt-in YaRN: float compute on a float KV cache. YaRN's
/// attention gain amplifies the error of the quantized paths (int8 activations in
/// [`PathClass::Int8`], the q8 KV cache in [`PathClass::KvQ8`]) past rows calibrated without it,
/// so running those would score a calibration mismatch, not a defect. A class added later is left
/// out until someone decides it belongs here. The classes that do run are gated against the
/// emulated CPU reference via plan 23 S7's data-type bounds ([`GateMode::Emulated`]).
///
/// [`GateMode::Emulated`]: super::GateMode::Emulated
const KEPT_UNDER_YARN: [PathClass; 2] = [Float, FloatNoCoopmat];

/// Which of a model's runs the gate makes under a rope.
#[derive(Clone, Debug, PartialEq)]
pub struct RopeRuns<'a> {
    /// The runs to make.
    pub runs: Vec<(&'a str, PathClass)>,
    /// The names of the runs left out, each to be reported as skipped.
    pub skipped: Vec<&'a str>,
}

/// The runs of `runs` the gate makes under `rope`. With the file's own rope every run stays and
/// is held to its rows (with S7 running in shadow beside them). Under an opt-in YaRN only the
/// classes of `KEPT_UNDER_YARN` stay, the rest are named in [`RopeRuns::skipped`], and the ones
/// that stay are gated against the emulated CPU reference ([`GateMode::Emulated`]).
///
/// [`GateMode::Emulated`]: super::GateMode::Emulated
pub fn runs_under_rope<'a>(
    runs: &[(&'a str, PathClass)],
    rope: &infr_core::config::RopeCfg,
) -> RopeRuns<'a> {
    if rope.scaling == infr_core::config::RopeScaling::File {
        return RopeRuns {
            runs: runs.to_vec(),
            skipped: Vec::new(),
        };
    }
    let (kept, left): (Vec<_>, Vec<_>) = runs.iter().partition(|r| KEPT_UNDER_YARN.contains(&r.1));
    RopeRuns {
        runs: kept,
        skipped: left.into_iter().map(|r| r.0).collect(),
    }
}

/// Whether the run named `run` got the KV context it asks for: `granted`, what
/// [`SeamModel::forced_ctx_vulkan`] reads, against `need`, [`crate::seam::forced_want_ctx`].
/// `Err` says which run, what it asks for and what it got. A deep case skips with it before
/// computing a reference rather than run a session that the device's room or the model's own
/// context limit shrank.
pub fn capacity_verdict(run: &str, granted: usize, need: usize) -> Result<(), String> {
    if granted < need {
        Err(format!(
            "the {run} run asks for a KV context of {need} tokens and its session on this device \
             holds {granted}"
        ))
    } else {
        Ok(())
    }
}

/// The runs of a deep case of the model named `table`, read off its [`DEEP_TABLE`] rows as
/// [`runs_for`] reads the short prompts' rows, but fewer: the attention and decode kernels at
/// depth are the same on the static and the replayed decode, and the same at either chunk height
/// of the int8 prefill, and every run at depth costs a long prefill.
///
/// - the Int8 and Float rows every deep model has: the shipped kernels (`gpu`), and the
///   int8-free ones at both chunk heights;
/// - a FloatNoCoopmat row adds the int8-free run with the cooperative-matrix tier off, and a KvQ8
///   row the int8-free run on the q8 KV cache.
///
/// `None` for a model without both an Int8 and a Float deep row: no float-weight model has deep
/// rows yet, and its runs are decided when one does.
pub fn deep_runs_for(table: &str) -> Option<Vec<(&'static str, PathClass)>> {
    let deep = |class| lookup_in(DEEP_TABLE, table, class);
    deep(Float)?;
    deep(Int8)?;
    let mut runs = vec![
        ("gpu", Int8),
        ("gpu-float", Float),
        ("gpu-float-ub32", Float),
    ];
    if deep(FloatNoCoopmat).is_some() {
        runs.push(("gpu-float-nocoopmat", FloatNoCoopmat));
    }
    if deep(KvQ8).is_some() {
        runs.push(("gpu-kv-q8-float", KvQ8));
    }
    Some(runs)
}

/// What a model file says of itself, beside the name its rows were found by.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FileIdentity {
    /// `general.architecture`.
    pub architecture: Option<String>,
    /// `general.name`.
    pub name: Option<String>,
    /// Whether any tensor of the file is in a quantized format.
    pub quantized: bool,
    /// How many tensors the file holds, and their bytes.
    pub tensors: usize,
    pub tensor_bytes: u64,
}

impl FileIdentity {
    /// Read off a loaded model's file.
    pub fn of(model: &SeamModel) -> Self {
        use infr_core::WeightSource;
        let g = model.gguf();
        let text = |key: &str| g.metadata().str(key).map(str::to_string);
        FileIdentity {
            architecture: text("general.architecture"),
            name: text("general.name"),
            quantized: g.tensors().iter().any(|t| t.dtype.is_quant()),
            tensors: g.tensors().len(),
            tensor_bytes: g.tensors().iter().map(|t| t.nbytes as u64).sum(),
        }
    }
}

/// Hold a file to the one thing the rows of `table` say about the file they were measured on:
/// a model with an Int8 row has quantized weights, and one without has float weights. The rows
/// are keyed by file name alone, so this is all that stands between a renamed or re-made file
/// and another file's rows; it refuses the mismatch it can see and nothing else. `Ok` also for
/// a model with no row, which [`runs_for`] refuses.
pub fn check_file(table: &str, file: &FileIdentity) -> Result<(), String> {
    if lookup(table, Float).is_none() {
        return Ok(());
    }
    let expected = lookup(table, Int8).is_some();
    if expected == file.quantized {
        return Ok(());
    }
    let kind = |quantized| {
        if quantized {
            "quantized weights"
        } else {
            "float weights"
        }
    };
    Err(format!(
        "the rows of `{table}` were measured on a file with {}, and this file has {}: it is \
         another file under that name",
        kind(expected),
        kind(file.quantized)
    ))
}
