//! Opt-in execution profiler (`prof.ops` / `INFR_PROF_OPS`). Aggregates, across the whole run, the
//! per-op wall time and the commit+wait ("dispatch") wall vs actual GPU-active time, then prints a
//! summary on drop. This is the evidence for *where* the reference backend spends its time — the
//! per-op command-buffer barrier, not the arithmetic.

use std::collections::HashMap;
use std::io::Write as _;
use std::time::Duration;

#[derive(Default)]
pub struct Profile {
    /// op name → (call count, total wall time spent in `run_op` for that op)
    per_op: HashMap<&'static str, (u64, Duration)>,
    /// row name → (samples, total GPU time). Only populated when a device-time mode pays for it:
    /// `prof.metal_device_time=flush` adds one sample per op (named for the op) with its flushed
    /// commit+wait wall; `=counters` adds one per dispatch (named for the kernel) with its
    /// stage-boundary timestamp delta. The count is this table's own, not the host-encode one.
    per_op_gpu: HashMap<&'static str, (u64, Duration)>,
    /// total wall time inside `dispatch()` (commit + GPU schedule + wait), summed over all ops
    dispatch_wall: Duration,
    dispatch_count: u64,
    forwards: u64,
}

impl Profile {
    pub fn add_op(&mut self, name: &'static str, d: Duration) {
        let e = self.per_op.entry(name).or_default();
        e.0 += 1;
        e.1 += d;
    }

    pub fn add_op_gpu(&mut self, name: &'static str, d: Duration) {
        let e = self.per_op_gpu.entry(name).or_default();
        e.0 += 1;
        e.1 += d;
    }

    /// The device row `name`: (samples, total GPU time), if any were recorded.
    #[cfg(test)]
    pub(crate) fn device_row(&self, name: &str) -> Option<(u64, Duration)> {
        self.per_op_gpu.get(name).copied()
    }

    pub fn add_dispatch(&mut self, wall: Duration) {
        self.dispatch_wall += wall;
        self.dispatch_count += 1;
    }

    pub fn add_forward(&mut self) {
        self.forwards += 1;
    }

    /// The device-time rows as the shared reporter's table, in its sort order. Fed from
    /// `per_op_gpu`, whose counts are the samples that table recorded — never from `per_op`, whose
    /// rows are host-encode calls and name ops rather than kernels.
    fn device_table(&self) -> infr_core::prof::OpProf {
        let mut p = infr_core::prof::OpProf::new("metal", infr_core::prof::Unit::Device);
        for (name, (calls, d)) in &self.per_op_gpu {
            p.add_n(*name, d.as_secs_f64() * 1e6, *calls);
        }
        p
    }

    /// Print through the shared reporter ([`infr_core::prof::OpProf`]) so this backend's table has
    /// the same columns, the same sort and the same `[prof:<backend>]` tag as vulkan's and
    /// the cpu backend's — and so its DEVICE rows land in the process-wide exit aggregate and the
    /// `INFR_PROF_OUT` JSON, which they never did before.
    ///
    /// Two tables, not one, because Metal measures two different quantities and only one of them is
    /// device time: the always-available per-op number is host ENCODE wall (ops batch into one
    /// command buffer, so nothing else is free), while device time exists only in the modes that
    /// pay for it (`prof.metal_device_time=flush` flushes after each op and names its rows for the
    /// op; `=counters` samples stage-boundary counters and names its rows for the kernel). Summing
    /// them would be meaningless, so they print as separate units and only the device one feeds
    /// the aggregate.
    pub fn print_summary(&self) {
        if self.forwards == 0 {
            return;
        }
        let total: Duration = self.per_op.values().map(|(_, d)| *d).sum();
        let total_s = total.as_secs_f64().max(1e-9);

        // The `prof.stages` profiling REPORT — same category as `infr_core::prof::OpProf`'s table
        // (which the next lines feed): column-aligned output the user asked for, not a
        // diagnostic, and a per-line `tracing` prefix would destroy the columns. Nothing can act
        // on a line stderr does not take, as in `OpProf::flush`.
        let _ = writeln!(
            std::io::stderr(),
            "\n── infr-metal profile ({} forwards) ──",
            self.forwards
        );
        if !self.per_op_gpu.is_empty() {
            self.device_table().flush();
        }
        let mut p = infr_core::prof::OpProf::new("metal", infr_core::prof::Unit::HostEncode);
        for (name, (calls, d)) in &self.per_op {
            p.add_n(*name, d.as_secs_f64() * 1e6, *calls);
        }
        p.flush();

        // The per-op wall above is CPU-side *encode* time (each op appends to the batch). The GPU
        // actually runs at flush (commit + wait), which the batch defers — so report the two
        // separately rather than as fractions of each other.
        let dwall = self.dispatch_wall.as_secs_f64();
        let f = self.forwards as f64;
        let _ = writeln!(
            std::io::stderr(),
            "── CPU encode: {:.1} ms total ({:.2} ms/forward)",
            total_s * 1e3,
            total_s * 1e3 / f
        );
        let _ = writeln!(
            std::io::stderr(),
            "── GPU (commit+wait): {:.1} ms total ({:.2} ms/forward) over {} command buffers ({:.2}/forward)",
            dwall * 1e3,
            dwall * 1e3 / f,
            self.dispatch_count,
            self.dispatch_count as f64 / f
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn device_rows_count_their_own_samples_not_host_encode_calls() {
        let mut p = Profile::default();
        // One host-encode call for an op that dispatched the same kernel three times.
        p.add_op("Linear", Duration::from_micros(5));
        for _ in 0..3 {
            p.add_op_gpu("linear_q4k_cmm", Duration::from_micros(10));
        }
        assert_eq!(
            p.device_row("linear_q4k_cmm"),
            Some((3, Duration::from_micros(30)))
        );
        assert_eq!(p.device_row("Linear"), None);
        // The printed table ranks the device rows, not the host-encode ones: a regression to
        // `per_op` here would report one `Linear` call instead.
        let table = p.device_table();
        let rows = table.ranked();
        assert_eq!(rows.len(), 1, "{rows:?}");
        assert_eq!((rows[0].0, rows[0].1), ("linear_q4k_cmm", 3));
        assert!((rows[0].2 - 30.0).abs() < 1e-6, "{rows:?}");
    }
}
