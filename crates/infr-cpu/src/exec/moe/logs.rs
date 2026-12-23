//! The debug logs of one `Op::MoeFfn`.

/// `debug.moe_counts`: the per-expert row counts of one `Op::MoeFfn`.
pub(super) fn log_expert_counts(
    buckets: &[(usize, usize, usize)],
    rows: usize,
    n_expert: usize,
    n_used: usize,
    n_pairs: usize,
    moe_counts_dump: bool,
) {
    let mut counts = vec![0usize; n_expert];
    for &(e, _, c) in buckets.iter() {
        counts[e] = c;
    }
    let mut sorted = counts.clone();
    sorted.sort_unstable();
    let sum: usize = counts.iter().sum();
    let max = *sorted.last().unwrap_or(&0);
    let min = *sorted.first().unwrap_or(&0);
    let mean = sum as f64 / n_expert as f64;
    let p50 = sorted[n_expert / 2];
    let p90 = sorted[(n_expert * 9) / 10];
    let nz = counts.iter().filter(|&&c| c > 0).count();
    let buckets_hist = [0usize, 4, 8, 16, 24, 32, 48, 64, usize::MAX];
    let mut hist = vec![0usize; buckets_hist.len() - 1];
    for &c in counts.iter() {
        for w in 0..buckets_hist.len() - 1 {
            if c >= buckets_hist[w] && c < buckets_hist[w + 1] {
                hist[w] += 1;
                break;
            }
        }
    }
    let waste = |bm: usize| -> usize {
        counts
            .iter()
            .map(|&c| c.div_ceil(bm).max(1) * bm - c)
            .sum::<usize>()
    };
    let real_tiles = |bm: usize| -> usize { counts.iter().map(|&c| c.div_ceil(bm)).sum::<usize>() };
    // per-expert OPTIMAL tile from {16,32,64} (min waste, tie -> larger BM
    // for fewer real tiles / less fixed per-workgroup overhead):
    let opt_waste: usize = counts
        .iter()
        .map(|&c| {
            [16usize, 32, 64]
                .iter()
                .map(|&bm| c.div_ceil(bm).max(1) * bm - c)
                .min()
                .expect("three tile sizes, so a minimum")
        })
        .sum();
    tracing::info!(
        "MOE_COUNTS rows={rows} n_expert={n_expert} n_used={n_used} \
             n_pairs={n_pairs} nonzero={nz} min={min} max={max} mean={mean:.2} \
             p50={p50} p90={p90} hist(0-3,4-7,8-15,16-23,24-31,32-47,48-63,64+)={hist:?} \
             waste16={} waste32={} waste64={} waste_opt={opt_waste} \
             tiles16={} tiles32={} tiles64={}",
        waste(16),
        waste(32),
        waste(64),
        real_tiles(16),
        real_tiles(32),
        real_tiles(64),
    );
    if moe_counts_dump {
        tracing::info!("MOE_COUNTS_RAW {counts:?}");
    }
}

/// `prof.prof_ops`: the stage times and bucket sizes of one `Op::MoeFfn`.
pub(super) fn log_stage_times(
    buckets: &[(usize, usize, usize)],
    [t_gather, t_gate_up, t_act, t_down]: [std::time::Duration; 4],
) {
    let (mut bmin, mut bmax, mut single) = (usize::MAX, 0usize, 0usize);
    for &(_, _, c) in buckets {
        bmin = bmin.min(c);
        bmax = bmax.max(c);
        single += (c == 1) as usize;
    }
    tracing::info!(
            "[prof-moe] gather {:.2}ms gate_up {:.2}ms act {:.2}ms down {:.2}ms  bucket[min={},max={}] active={} single={}",
            t_gather.as_secs_f64() * 1e3,
            t_gate_up.as_secs_f64() * 1e3,
            t_act.as_secs_f64() * 1e3,
            t_down.as_secs_f64() * 1e3,
            bmin,
            bmax,
            buckets.len(),
            single,
        );
}
