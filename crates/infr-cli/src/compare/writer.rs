//! Output writer for `infr compare`: Markdown (device-page layout) and JSON, streaming to stdout
//! and optionally committing identical bytes to `--out-dir` without replacing existing files.

use super::record::RunInfo;
use crate::cli::CompareFormat;
use anyhow::Context;
use serde_json::Value;
use std::fs::{File, OpenOptions};
use std::io::{self, BufWriter, Write};
use std::path::{Path, PathBuf};

/// The device-page Markdown table header (`docs/perf/README.md`).
pub const DEVICE_TABLE_HEADER: &str = "| Model | Quant | Shape | infr t/s | llama.cpp t/s | infr/llama | Run |\n\
                                     | --- | --- | --- | ---: | ---: | ---: | --- |";

/// Format one device-page Markdown table row with `Run` key `1`.
pub fn format_device_row(
    model: &str,
    quant: &str,
    shape: &str,
    infr: &str,
    llama: &str,
    ratio_or_note: &str,
) -> String {
    format!("| {model} | {quant} | {shape} | {infr} | {llama} | {ratio_or_note} | 1 |")
}

/// Sanitize a resolved device name (or `--dev` fallback) for `--out-dir` file names: strictly
/// ASCII letters, digits, `-`, and `_`.
pub fn sanitize_device_name(name: &str) -> String {
    let mut out = String::with_capacity(name.len());
    let mut last_dash = false;
    for c in name.chars() {
        if c.is_ascii_alphanumeric() || c == '_' {
            out.push(c);
            last_dash = false;
        } else if c == '-' {
            if !out.is_empty() && !last_dash {
                out.push('-');
                last_dash = true;
            }
        } else if !out.is_empty() && !last_dash {
            out.push('-');
            last_dash = true;
        }
    }
    let trimmed = out.trim_matches('-');
    if trimmed.is_empty() {
        "device".to_string()
    } else {
        trimmed.to_string()
    }
}

/// Sanitize `start_utc` and `sha` tokens for `--out-dir` file names.
fn sanitize_token(s: &str, fallback: &str) -> String {
    let cleaned: String = s
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '-' | '_') {
                c
            } else {
                '-'
            }
        })
        .collect();
    let trimmed = cleaned.trim_matches('-');
    if trimmed.is_empty() {
        fallback.to_string()
    } else {
        trimmed.to_string()
    }
}

/// Guard for `.infr-compare-<utc>-<pid>.partial` inside `--out-dir`. Removes the temporary file
/// on drop unless [`commit_bytes_with`](Self::commit_bytes_with) has started the final rename.
pub(super) struct PartialFile {
    dir: PathBuf,
    path: PathBuf,
    file: Option<File>,
    armed: bool,
}

impl PartialFile {
    pub(super) fn create(dir: &Path, start_utc: &str) -> anyhow::Result<Self> {
        std::fs::create_dir_all(dir)
            .with_context(|| format!("creating --out-dir {}", dir.display()))?;
        let utc_tag = sanitize_token(start_utc, "unknown");
        let name = format!(".infr-compare-{utc_tag}-{}.partial", std::process::id());
        let path = dir.join(name);
        let file = OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .open(&path)
            .with_context(|| format!("creating temporary file {}", path.display()))?;
        Ok(Self {
            dir: dir.to_path_buf(),
            path,
            file: Some(file),
            armed: true,
        })
    }

    #[cfg(test)]
    pub(super) fn path(&self) -> &Path {
        &self.path
    }

    /// Write `bytes` to `.partial`, flush, sync, close the file handle, and commit without
    /// replacing an existing destination (retrying `-2`, `-3`, ... on `AlreadyExists`). If the
    /// exclusive commit fails for any non-collision reason, `.partial` is intentionally kept on
    /// disk and the error is returned.
    pub(super) fn commit_bytes_with(
        mut self,
        stem: &str,
        ext: &str,
        bytes: &[u8],
        mut commit_fn: impl FnMut(&Path, &Path) -> io::Result<()>,
    ) -> anyhow::Result<PathBuf> {
        let mut file = self
            .file
            .take()
            .context("temporary file handle already closed")?;
        {
            let mut writer = BufWriter::new(&mut file);
            writer
                .write_all(bytes)
                .with_context(|| format!("writing {}", self.path.display()))?;
            writer
                .flush()
                .with_context(|| format!("flushing {}", self.path.display()))?;
        }
        file.sync_all()
            .with_context(|| format!("syncing {}", self.path.display()))?;
        // Close before renaming (Windows refuses to rename an open file).
        drop(file);
        // Once writing the finished output succeeded and we enter the rename loop, a filesystem
        // failure must leave `.partial` intact rather than deleting the completed output.
        self.armed = false;

        let mut suffix = 1usize;
        loop {
            let file_name = if suffix == 1 {
                format!("{stem}.{ext}")
            } else {
                format!("{stem}-{suffix}.{ext}")
            };
            let dest = self.dir.join(&file_name);
            match commit_fn(&self.path, &dest) {
                Ok(()) => return Ok(dest),
                Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {
                    suffix += 1;
                }
                Err(e) => {
                    return Err(e).with_context(|| {
                        format!(
                            "committing {} to {} (temporary file kept at {})",
                            self.path.display(),
                            dest.display(),
                            self.path.display()
                        )
                    });
                }
            }
        }
    }
}

impl Drop for PartialFile {
    fn drop(&mut self) {
        drop(self.file.take());
        if self.armed {
            let _ = std::fs::remove_file(&self.path);
        }
    }
}

/// Shared output sink for all `infr compare` modes. Ensures stdout and `--out-dir` receive
/// byte-identical output.
pub struct CompareWriter {
    format: CompareFormat,
    md_buf: Vec<u8>,
    partial: Option<PartialFile>,
    /// Suppressed in unit tests that capture output programmatically without printing to the test
    /// runner's stdout.
    emit_stdout: bool,
}

impl CompareWriter {
    /// Create a writer for `format`, preparing `.partial` in `out_dir` immediately so an
    /// unwritable directory fails before any benchmark runs.
    pub fn new(
        format: CompareFormat,
        out_dir: Option<&Path>,
        start_utc: &str,
    ) -> anyhow::Result<Self> {
        let partial = out_dir
            .map(|dir| PartialFile::create(dir, start_utc))
            .transpose()?;
        Ok(Self {
            format,
            md_buf: Vec::new(),
            partial,
            emit_stdout: true,
        })
    }

    /// Create a writer that buffers output in memory (and optional `out_dir`) without writing to
    /// the process's stdout, for unit tests.
    #[cfg(test)]
    pub(crate) fn buffered(
        format: CompareFormat,
        out_dir: Option<&Path>,
        start_utc: &str,
    ) -> anyhow::Result<Self> {
        let mut w = Self::new(format, out_dir, start_utc)?;
        w.emit_stdout = false;
        Ok(w)
    }

    pub const fn format(&self) -> CompareFormat {
        self.format
    }

    /// Emit one line in Markdown mode (stdout + buffer); in JSON mode this is routed to
    /// `tracing::info!` on stderr so stdout stays pure JSON.
    pub fn md_line(&mut self, line: &str) {
        match self.format {
            CompareFormat::Md => {
                self.md_buf.extend_from_slice(line.as_bytes());
                self.md_buf.push(b'\n');
                if self.emit_stdout {
                    // print-ok: program OUTPUT — an `infr compare` Markdown table/record line.
                    println!("{line}");
                }
            }
            CompareFormat::Json => {
                if !line.trim().is_empty() {
                    tracing::info!("{line}");
                }
            }
        }
    }

    /// Emit multiple Markdown lines in order.
    pub fn md_lines(&mut self, lines: &[String]) {
        for line in lines {
            self.md_line(line);
        }
    }

    /// Finalize the run: emit JSON to stdout if in JSON mode, then commit `--out-dir` if the run
    /// completed without interruption (or remove `.partial` if interrupted). Returns the exact
    /// output bytes (for test verification) and the written file path if any.
    pub fn finish(
        mut self,
        run: &RunInfo,
        json_doc: Option<&Value>,
        interrupted: bool,
    ) -> anyhow::Result<(Vec<u8>, Option<PathBuf>)> {
        let bytes = match self.format {
            CompareFormat::Md => std::mem::take(&mut self.md_buf),
            CompareFormat::Json => {
                let doc = json_doc.context("internal error: missing JSON output document")?;
                let mut text =
                    serde_json::to_string_pretty(doc).context("serializing compare JSON output")?;
                text.push('\n');
                let bytes = text.into_bytes();
                if self.emit_stdout {
                    let mut out = io::stdout().lock();
                    out.write_all(&bytes).context("writing JSON to stdout")?;
                    out.flush().ok();
                }
                bytes
            }
        };

        if interrupted {
            // Dropping `self.partial` removes `.infr-compare-<utc>-<pid>.partial`.
            drop(self.partial.take());
            return Ok((bytes, None));
        }

        let Some(partial) = self.partial.take() else {
            return Ok((bytes, None));
        };
        let ext = match self.format {
            CompareFormat::Md => "md",
            CompareFormat::Json => "json",
        };
        let utc_tag = sanitize_token(&run.start_utc, "unknown");
        let sha_tag = sanitize_token(&run.infr_sha, "unknown");
        let dev_tag = sanitize_device_name(run.device_tag());
        let stem = format!("{utc_tag}-{sha_tag}-{dev_tag}");

        let written = partial.commit_bytes_with(
            &stem,
            ext,
            &bytes,
            infr_plat::persist::commit_file_noreplace,
        )?;
        if self.emit_stdout {
            // `--out-dir` writes the saved archive path on stderr as specified. The archive is
            // written whether or not stderr takes the line.
            let _ = writeln!(std::io::stderr(), "wrote {}", written.display());
        }
        Ok((bytes, Some(written)))
    }
}

#[cfg(test)]
#[path = "writer_tests.rs"]
mod tests;
