//! `MoePagerSession`'s counters and trace flush.

use super::*;

impl MoePagerSession {
    /// Aggregate stats across every pool of `role` (the pool split is a capacity detail; the
    /// hit/miss story reads per role).
    pub fn stats(&self, role: Role) -> PagerStats {
        let mut agg = PagerStats::default();
        for p in self.pools.iter().filter(|p| p.role == role) {
            let s = p.pager.stats();
            agg.hits += s.hits;
            agg.misses += s.misses;
            agg.evictions += s.evictions;
        }
        agg
    }

    /// `paging.trace`: hand every pool's buffered trace events, and its host tier's, to the trace
    /// file. Called where the stats are printed, so the trace on disk covers what the printed
    /// counters cover. Every pool is flushed even after one fails; the first failure is returned
    /// the first time only, since a failed trace stays failed and this runs after every generation.
    pub fn flush_trace(&mut self) -> Result<()> {
        let pools = self
            .pools
            .iter_mut()
            .map(|p| (&mut p.pager, p.host.as_ref()));
        flush_traces(pools, &mut self.trace_failure_reported)
    }

    /// `paging.stats` (`INFR_PAGER_STATS=1`): print each pool's hit/miss/eviction counters. Called
    /// after generation finishes (see the CLI's bench/run/serve exit paths) — cheap enough to
    /// always compute, only printed when asked.
    pub fn print_stats_if_enabled(&self) {
        if !self.print_stats {
            return;
        }
        for p in &self.pools {
            let s = p.pager.stats();
            tracing::info!(
                "[moe pager] {}/{:.1}MB: {} fills={} slots={}",
                p.role.name(),
                p.slot_bytes as f64 / 1e6,
                stats_suffix(&s),
                p.pager.fills(),
                p.pager.n_slots(),
            );
            // The tier below, when there is one. Its READS are the line that matters: an arena miss
            // this absorbed never touched the disk, and nothing else here tells those two apart.
            if let Some(h) = &p.host {
                let hs = h.stats();
                tracing::info!(
                    "[moe pager]   host/{}: {} slots={} reads={} {:.2}GB from disk",
                    p.role.name(),
                    stats_suffix(&hs.pager),
                    h.n_slots(),
                    hs.reads,
                    hs.bytes_read as f64 / 1e9,
                );
            }
        }
    }

    /// Per-pool `(role, VRAM residency, host tier)` counters, in pool order — the MoE twin of
    /// [`DensePagerSession::pool_stats`], and for the same reason: a tier transition that never
    /// runs is indistinguishable from one that works without these.
    pub fn pool_stats(
        &self,
    ) -> Vec<(
        Role,
        PagerStats,
        Option<infr_core::hostpager::HostPagerStats>,
    )> {
        self.pools
            .iter()
            .map(|p| (p.role, p.pager.stats(), p.host.as_ref().map(|h| h.stats())))
            .collect()
    }
}
