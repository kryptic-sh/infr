//! How far a `--standard` run got: the entries of the plan not measured, and the file
//! `--json-out` keeps of the run.

use super::{Cell, CellRow, ModelRun, Side, sanitize};
use anyhow::Context;
use serde_json::Value;
use std::io;
use std::path::{Path, PathBuf};

/// A cell or model the run has not come to yet.
const NOT_REACHED: &str = "not run: not reached";
/// A cell or model a stop left out, what [`Failure::reason`](super::Failure) says of it too.
pub(super) const STOPPED: &str = "not run: stopped";
/// The [`Failure::cause`](super::Failure) of a side a stop cut.
pub(super) const STOPPED_CAUSE: &str = "stopped";

impl Side {
    /// Whether the plan's runs of this side are not all there for want of running them.
    fn cut(&self) -> bool {
        match self {
            Self::Ran(_) => false,
            Self::Partial(_, why) => why == STOPPED_CAUSE,
            Self::NotRun(why) => why == NOT_REACHED || why == STOPPED,
        }
    }
}

impl CellRow {
    /// The row of `cell` of `run` without figures, `why` in both. `load` is the load of the
    /// moment the run came to the cell, `None` for one it left unmeasured.
    pub(super) fn without_figures(
        run: &ModelRun,
        cell: &Cell,
        load: Option<f64>,
        why: &str,
    ) -> Self {
        let side = || Side::NotRun(why.to_string());
        Self::new(run, cell, false, load, side(), side())
    }
}

impl ModelRun {
    /// The entry of `model`, as the user gave it, before the run comes to it: every cell of the
    /// plan, none of them reached.
    pub(super) fn planned(model: &str, cells: &[Cell]) -> Self {
        let mut run = Self::failed(
            sanitize(model),
            "-".to_string(),
            None,
            NOT_REACHED.to_string(),
        );
        run.plan(cells);
        run
    }

    /// Give the model every cell of the plan, none of them reached.
    pub(super) fn plan(&mut self, cells: &[Cell]) {
        self.rows = cells
            .iter()
            .map(|cell| CellRow::without_figures(self, cell, None, NOT_REACHED))
            .collect();
    }

    /// Say that a stop came before the model was opened.
    pub(super) fn stop(&mut self, cells: &[Cell]) {
        self.status = Some(STOPPED.to_string());
        self.rows = cells
            .iter()
            .map(|cell| CellRow::without_figures(self, cell, None, STOPPED))
            .collect();
    }

    /// Whether nothing of the model is left unmeasured for want of running it.
    pub(super) fn finished(&self) -> bool {
        let waiting = matches!(&self.status, Some(why) if why == NOT_REACHED || why == STOPPED);
        !waiting && !self.rows.iter().any(|r| r.infr.cut() || r.llama.cut())
    }
}

/// The file of `--json-out`, rewritten as the run goes on.
pub(super) struct JsonOut {
    path: PathBuf,
    /// Why the last write failed.
    failed: Option<io::Error>,
}

impl JsonOut {
    /// Write `object` to `path`, failing where that cannot be done.
    pub(super) fn create(path: &Path, object: &Value) -> anyhow::Result<Self> {
        replace(path, object).with_context(|| format!("writing --json-out {}", path.display()))?;
        Ok(Self {
            path: path.to_path_buf(),
            failed: None,
        })
    }

    /// Replace the file with `object`. A failure is warned of and kept for [`finish`]: the run
    /// goes on measuring, and the next write tries again.
    ///
    /// [`finish`]: Self::finish
    pub(super) fn write(&mut self, object: &Value) {
        self.failed = replace(&self.path, object).err();
        if let Some(e) = &self.failed {
            tracing::warn!("writing --json-out {}: {e}", self.path.display());
        }
    }

    /// Fail where the last write did.
    pub(super) fn finish(self) -> anyhow::Result<()> {
        match self.failed {
            None => Ok(()),
            Some(e) => Err(e)
                .with_context(|| format!("the last write of --json-out {}", self.path.display())),
        }
    }
}

/// Put `object` at `path` in one step, through a file beside it, so that a reader, or a crash,
/// finds the old contents or the new ones.
fn replace(path: &Path, object: &Value) -> io::Result<()> {
    let mut name = path.as_os_str().to_os_string();
    name.push(format!(".{}.tmp", std::process::id()));
    let tmp = PathBuf::from(name);
    let done = std::fs::write(&tmp, format!("{object}\n"))
        .and_then(|()| infr_plat::persist::commit_file(&tmp, path));
    if done.is_err() {
        // Already failing: a file left behind changes nothing about what to report.
        std::fs::remove_file(&tmp).ok();
    }
    done
}
