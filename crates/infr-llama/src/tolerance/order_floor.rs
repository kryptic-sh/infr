//! Plan 23 S9: the shadow gate's per-row `kl_max` floor, from the spread of the emulated
//! reference's summation orders and product contractions.
//!
//! A GPU accumulates each Linear's dot over K in an order of its own, and its compiler may or may
//! not contract each multiply-add into an FMA: both are freedoms a valid kernel has, on the same
//! rounded operands. At an ill-conditioned row the last f32 bits of a Linear output decide an
//! f16 rounding downstream, so two valid choices can land a row that far apart. The emulated
//! reference is run once per [`infr_cpu::emulation::SumOrder`] (accumulation orders, fused for
//! the first two and unfused for the rest); the floor at row `r` is the largest KL between any
//! two of those runs at `r`, and a GPU row may sit as far from the (forward-order) emulation as
//! the farthest pair of valid emulated choices at that row, and no further. Each pair is scored
//! in one direction (the earlier order as the reference), not both. There is no fitted constant,
//! and the floor reads only the emulated runs, so a GPU defect cannot raise its own limit.

use super::gate::Scored;
use super::metrics::RunScore;
use super::offsets::OffsetPhase;
use super::oracle::PairKls;
use infr_cpu::emulation::SumOrder;
use std::collections::HashMap;

/// The two emulated orders a floor was measured between (the earlier one the reference).
pub type OrderPair = (SumOrder, SumOrder);

/// One row's floor and the pair of orders that set it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RowFloor {
    pub kl: f64,
    pub pair: OrderPair,
}

/// Each phase's per-position floor: the largest KL between any two emulated orders at the row.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct OrderFloor {
    first: HashMap<usize, RowFloor>,
    prefill: HashMap<usize, RowFloor>,
    decode: HashMap<usize, RowFloor>,
}

impl OrderFloor {
    /// The floor over `pairs`, each one emulated order scored against another (named by its two
    /// orders): per phase and position, the largest KL of any pair. An infinite KL wins that
    /// maximum, and [`judge_kl_max`] ignores a non-finite floor, so the row falls back to the
    /// bound (the safe direction); a NaN KL is never the maximum.
    pub fn from_pairs<'a>(pairs: impl IntoIterator<Item = (OrderPair, &'a Scored)>) -> OrderFloor {
        let mut floor = OrderFloor::default();
        for (pair, s) in pairs {
            floor.add_pair(
                pair,
                [&s.first.kl_rows, &s.prefill.kl_rows, &s.decode.kl_rows],
            );
        }
        floor
    }

    /// [`from_pairs`](Self::from_pairs) over the per-row KLs the reference cache keeps of each
    /// pair ([`PairKls`]): the same floor, bit for bit, as scoring the pairs' runs.
    pub fn from_pair_kls(pairs: &[PairKls]) -> OrderFloor {
        let mut floor = OrderFloor::default();
        for p in pairs {
            floor.add_pair(p.pair, [&p.phases[0], &p.phases[1], &p.phases[2]]);
        }
        floor
    }

    /// Fold one pair's rows (first, prefill and decode, in that order) into the floor.
    fn add_pair(&mut self, pair: OrderPair, phases: [&[(usize, f64)]; 3]) {
        for (phase, rows) in [
            OffsetPhase::First,
            OffsetPhase::Prefill,
            OffsetPhase::Decode,
        ]
        .into_iter()
        .zip(phases)
        {
            let map = self.phase_mut(phase);
            for &(pos, kl) in rows {
                let at = map.entry(pos).or_insert(RowFloor { kl: 0.0, pair });
                if kl > at.kl {
                    *at = RowFloor { kl, pair };
                }
            }
        }
    }

    fn phase_mut(&mut self, phase: OffsetPhase) -> &mut HashMap<usize, RowFloor> {
        match phase {
            OffsetPhase::First => &mut self.first,
            OffsetPhase::Prefill => &mut self.prefill,
            OffsetPhase::Decode => &mut self.decode,
        }
    }

    /// `phase`'s floor by position.
    pub fn phase(&self, phase: OffsetPhase) -> &HashMap<usize, RowFloor> {
        match phase {
            OffsetPhase::First => &self.first,
            OffsetPhase::Prefill => &self.prefill,
            OffsetPhase::Decode => &self.decode,
        }
    }
}

/// What the floor did to one phase's `kl_max` check, for the log.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct FloorUse {
    /// Whether a floor applied to the phase at all: false for a class that takes none, or a run
    /// given none, where the bound alone held (the log prints `n/a`).
    pub active: bool,
    /// Scored rows (`RunScore::kl_rows`); a worst row held apart from them is judged but not
    /// counted.
    pub rows: usize,
    /// Rows whose floor is above the bound, so whose limit it raised.
    pub lifted: usize,
    /// Rows over the bound that passed only because of their raised limit.
    pub saved: usize,
    /// The largest floor / bound over the rows; `0.0` with no floor.
    pub max_ratio: f64,
    /// The floor at the phase's worst row (`0.0` where it has none).
    pub at_worst: f64,
    /// The lifted row with the largest floor, with the pair of orders that set it.
    pub worst_lifted: Option<(usize, RowFloor)>,
}

/// The row a phase's `kl_max` check is decided on, and the check's outcome.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KlMaxRow {
    pub pos: usize,
    pub kl: f64,
    /// That row's limit: the bound, or its floor when that is higher.
    pub limit: f64,
    /// Whether every row is finite and within its own limit.
    pub pass: bool,
    pub floor: FloorUse,
}

/// A row's limit: `bound`, raised to `floor` where that is finite and higher. Never below the
/// bound.
fn row_limit(bound: f64, floor: f64) -> f64 {
    if floor.is_finite() {
        bound.max(floor)
    } else {
        bound
    }
}

/// Whether failing KL `new` is a worse failure than `old`: a non-finite one beats any finite
/// one, and otherwise the larger wins.
fn outranks(new: f64, old: f64) -> bool {
    match (new.is_finite(), old.is_finite()) {
        (false, true) => true,
        (true, false) => false,
        (false, false) => false,
        (true, true) => new > old,
    }
}

/// Judge `run`'s rows against `bound`, each at its own limit from `floor` (`None`: the bound
/// everywhere). `run.kl.worst` is judged too, so a worst row set apart from `kl_rows` still counts.
///
/// The returned row is, when some row fails, the failing row with the largest KL (a non-finite
/// KL first), so a known defect's `max_measured` is held to the worst failure, not to a row that
/// merely failed by a larger ratio; when none fails, the row nearest its limit.
pub fn judge_kl_max(
    run: &RunScore,
    bound: f64,
    floor: Option<&HashMap<usize, RowFloor>>,
) -> KlMaxRow {
    let worst = (run.kl.worst.pos, run.kl.worst.value);
    let mut rows = run.kl_rows.clone();
    if !rows
        .iter()
        .any(|&(p, v)| p == worst.0 && v.to_bits() == worst.1.to_bits())
    {
        rows.push(worst);
    }
    let floor_at = |pos: usize| floor.and_then(|f| f.get(&pos)).copied();
    let mut usage = FloorUse {
        active: floor.is_some(),
        rows: run.kl_rows.len(),
        at_worst: floor_at(worst.0).map_or(0.0, |f| f.kl),
        ..FloorUse::default()
    };
    // The failing row with the largest KL, and the row nearest its limit among the rest.
    let mut failing: Option<(usize, f64, f64)> = None;
    let mut nearest: Option<(usize, f64, f64, f64)> = None;
    for (i, &(pos, kl)) in rows.iter().enumerate() {
        let row_floor = floor_at(pos);
        let f = row_floor.map_or(0.0, |f| f.kl);
        let limit = row_limit(bound, f);
        let counted = i < run.kl_rows.len();
        if counted && f.is_finite() && f > bound {
            usage.lifted += 1;
            if usage.worst_lifted.is_none_or(|(_, w)| f > w.kl) {
                usage.worst_lifted = row_floor.map(|rf| (pos, rf));
            }
        }
        if counted && bound > 0.0 && f.is_finite() {
            usage.max_ratio = usage.max_ratio.max(f / bound);
        }
        let pass = kl.is_finite() && kl <= limit;
        if counted && pass && kl > bound {
            usage.saved += 1;
        }
        if pass {
            let ratio = if limit > 0.0 { kl / limit } else { 0.0 };
            if nearest.is_none_or(|(.., r)| ratio > r) {
                nearest = Some((pos, kl, limit, ratio));
            }
        } else if failing.is_none_or(|(_, worst_kl, _)| outranks(kl, worst_kl)) {
            failing = Some((pos, kl, limit));
        }
    }
    match (failing, nearest) {
        (Some((pos, kl, limit)), _) => KlMaxRow {
            pos,
            kl,
            limit,
            pass: false,
            floor: usage,
        },
        (None, Some((pos, kl, limit, _))) => KlMaxRow {
            pos,
            kl,
            limit,
            pass: true,
            floor: usage,
        },
        (None, None) => unreachable!("the rows hold at least the worst row"),
    }
}
