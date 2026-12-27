//! llama-bench's restore before each rep at depth: how long it lasts, read off the lines
//! `--progress` prints as they arrive, so that infr's reps can pause as long.

use std::io::{BufRead, BufReader, Read};
use std::process::{Command, Output, Stdio};
use std::time::{Duration, Instant};

/// Run `cmd` to its end, keeping each line of its standard error with when it arrived.
pub fn run_timing_stderr(cmd: &mut Command) -> std::io::Result<(Output, Vec<(Duration, String)>)> {
    let start = Instant::now();
    let mut child = cmd.stdout(Stdio::piped()).stderr(Stdio::piped()).spawn()?;
    let stdout = child.stdout.take();
    // Read beside the other pipe, so that neither fills up and stops the child.
    let stdout = std::thread::spawn(move || {
        let mut all = Vec::new();
        if let Some(mut pipe) = stdout {
            // A read that fails leaves a short output, which the parse reports.
            let _ = pipe.read_to_end(&mut all);
        }
        all
    });
    let mut lines = Vec::new();
    let mut stderr = Vec::new();
    let mut failed = None;
    if let Some(pipe) = child.stderr.take() {
        for line in BufReader::new(pipe).split(b'\n') {
            let line = match line {
                Ok(line) => line,
                Err(e) => {
                    failed = Some(e);
                    break;
                }
            };
            lines.push((start.elapsed(), String::from_utf8_lossy(&line).into_owned()));
            stderr.extend(line);
            stderr.push(b'\n');
        }
    }
    // Waited for even after a failed read, so that no child is left behind.
    let status = child.wait()?;
    if let Some(e) = failed {
        return Err(e);
    }
    // The reader has no way to panic.
    let stdout = stdout.join().unwrap_or_default();
    let out = Output {
        status,
        stdout,
        stderr,
    };
    Ok((out, lines))
}

/// The median time, in milliseconds, that `llama-bench` takes between the end of a rep's timed
/// work and the next rep's start at depth: it clears and restores its cache, and only then prints
/// that rep's `depth run … (cached)` line. `rep_secs` are the reps' timed seconds, in order, and
/// a rep's work starts at the first run line after its depth line. `None` where no rep restored.
pub fn restore_ms(lines: &[(Duration, String)], rep_secs: &[f64]) -> Option<f64> {
    let mut reps = rep_secs.iter();
    let mut started = None;
    let mut gaps = Vec::new();
    for (at, line) in lines {
        if line.contains("warmup") {
            continue;
        }
        if line.contains("depth run") {
            if let Some(from) = started.take()
                && let Some(&secs) = reps.next()
                && line.contains("(cached)")
            {
                let timed = Duration::from_secs_f64(secs);
                gaps.push(at.saturating_sub(from).saturating_sub(timed));
            }
        } else if line.contains("prompt run") || line.contains("generation run") {
            started.get_or_insert(*at);
        }
    }
    gaps.sort();
    gaps.get(gaps.len() / 2).map(|g| g.as_secs_f64() * 1e3)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lines(all: &[(u64, &str)]) -> Vec<(Duration, String)> {
        all.iter()
            .map(|&(ms, l)| (Duration::from_millis(ms), l.to_string()))
            .collect()
    }

    #[test]
    fn the_restore_is_timed_from_a_rep_s_end_to_the_next_depth_line() {
        let p = "llama-bench: benchmark 1/1:";
        // The lines of `llama-bench --progress`: the first depth line comes before the fill,
        // a `(cached)` one after its restore.
        let all = lines(&[
            (0, &format!("{p} warmup prompt run")),
            (10, &format!("{p} depth run 1/4")),
            (900, &format!("{p} prompt run 1/4")),
            // Each rep is followed by 20 ms of restore, whatever its own length.
            (924, &format!("{p} depth run 2/4 (cached)")),
            (924, &format!("{p} prompt run 2/4")),
            (954, &format!("{p} depth run 3/4 (cached)")),
            (954, &format!("{p} prompt run 3/4")),
            (956, &format!("{p} generation run 3/4")),
            (1004, &format!("{p} depth run 4/4 (cached)")),
            (1004, &format!("{p} prompt run 4/4")),
        ]);
        let secs = [0.004, 0.010, 0.030, 0.004];
        assert_eq!(restore_ms(&all, &secs), Some(20.0));
        // The median: neither the shortest restore nor the longest one.
        let unequal = lines(&[
            (900, &format!("{p} prompt run 1/4")),
            (914, &format!("{p} depth run 2/4 (cached)")),
            (914, &format!("{p} prompt run 2/4")),
            (944, &format!("{p} depth run 3/4 (cached)")),
            (944, &format!("{p} prompt run 3/4")),
            (1064, &format!("{p} depth run 4/4 (cached)")),
        ]);
        assert_eq!(restore_ms(&unequal, &secs), Some(20.0));
        // A pg rep's time covers both its runs, so it is timed from the first one.
        let pg = lines(&[
            (900, &format!("{p} prompt run 1/3")),
            (1000, &format!("{p} generation run 1/3")),
            (1120, &format!("{p} depth run 2/3 (cached)")),
            (1120, &format!("{p} prompt run 2/3")),
            (1220, &format!("{p} generation run 2/3")),
            (1340, &format!("{p} depth run 3/3 (cached)")),
        ]);
        assert_eq!(restore_ms(&pg, &[0.2; 3]), Some(20.0));
        assert_eq!(restore_ms(&all[..3], &secs), None, "no rep restored");
        assert_eq!(restore_ms(&[], &secs), None);
        // A depth that is filled again is GPU work, not a restore.
        let refilled = lines(&[
            (0, &format!("{p} depth run 1/2")),
            (900, &format!("{p} prompt run 1/2")),
            (1800, &format!("{p} depth run 2/2")),
            (2700, &format!("{p} prompt run 2/2")),
        ]);
        assert_eq!(restore_ms(&refilled, &secs), None);
    }

    #[cfg(unix)]
    #[test]
    fn a_child_s_lines_keep_their_times_and_its_output() {
        let mut cmd = Command::new("sh");
        cmd.args(["-c", "echo a >&2; sleep 0.3; echo b >&2; echo out"]);
        let (out, lines) = run_timing_stderr(&mut cmd).unwrap();
        assert_eq!(out.stdout, b"out\n");
        assert_eq!(out.stderr, b"a\nb\n");
        assert!(out.status.success());
        assert!(lines[1].0 - lines[0].0 >= Duration::from_millis(150));
    }
}
