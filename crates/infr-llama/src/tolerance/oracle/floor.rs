//! What the cache keeps of the emulated reference's other summation orders: each pair's per-row
//! KL, and nothing else.
//!
//! The shadow gate scores a GPU run against the emulated reference's Forward order alone; the other
//! orders are computed only to take, per row, the largest KL between any two of them (the order
//! floor). That is a function of each pair's KL by phase and position, so the cache stores those
//! numbers (exactly, as f64 bits) in place of the other orders' full-vocabulary runs per table
//! and prompt. The reduction to a floor over the pairs happens where the verdict reads them
//! (`OrderFloor::from_pair_kls`), so the code that judges the pairs stays out of what the entry
//! holds; the code that scores them (`try_score_phases`) is hashed.

use super::Reader;
use crate::seam::ForcedLogits;
use crate::tolerance::gate::try_score_phases;
use anyhow::{anyhow, bail, ensure, Result};
use infr_cpu::emulation::SumOrder;

/// The first eight bytes of a floor entry's payload. A run's payload begins with its vocabulary
/// as a `u64`, which this is not, and [`super::decode`] refuses a payload that starts with it, so
/// neither kind of entry can be read as the other.
pub(super) const FLOOR_TAG: [u8; 8] = *b"INFRFLR1";

/// One pair of emulated orders (the earlier the reference) scored row by row: each phase's rows
/// as `(position, KL)`, in scoring order. The phases are the first rows, the rest of the batched
/// prefill and the decode rows, as `Scored` splits them.
#[derive(Clone, Debug)]
pub struct PairKls {
    pub pair: (SumOrder, SumOrder),
    pub phases: [Vec<(usize, f64)>; 3],
}

/// Every pair of `runs` (`runs[i]` was made in `orders[i]`), earlier as the reference, in the
/// order `OrderFloor::from_pairs` has always taken them: `(0,1) (0,2) .. (1,2) ..`. The error is a
/// pair that cannot be scored.
pub(super) fn pair_kls(runs: &[&ForcedLogits], orders: &[SumOrder]) -> Result<Vec<PairKls>> {
    ensure!(runs.len() == orders.len(), "a run for every order");
    let mut out = Vec::with_capacity(runs.len() * runs.len().saturating_sub(1) / 2);
    for (i, a) in runs.iter().enumerate() {
        for (j, b) in runs.iter().enumerate().skip(i + 1) {
            // Only the rows' KL is kept, which does not depend on the near-tie margins.
            let s = try_score_phases(a, b, 0.0, 0.0, 0.0)
                .map_err(|e| anyhow!("the emulated summation orders cannot be scored: {e}"))?;
            out.push(PairKls {
                pair: (orders[i], orders[j]),
                phases: [s.first.kl_rows, s.prefill.kl_rows, s.decode.kl_rows],
            });
        }
    }
    Ok(out)
}

fn order_index(o: SumOrder) -> Result<u8> {
    SumOrder::ALL
        .iter()
        .position(|&a| a == o)
        .map(|i| i as u8)
        .ok_or_else(|| anyhow!("{o:?} is not one of SumOrder::ALL"))
}

/// The payload of a floor entry for `orders`: the tag, the orders, then each pair's three phases
/// as a row count and `(position, KL bits)` rows.
pub(super) fn encode(orders: &[SumOrder], pairs: &[PairKls]) -> Result<Vec<u8>> {
    ensure!(
        pairs.len() == orders.len() * orders.len().saturating_sub(1) / 2,
        "a floor holds every pair of its orders"
    );
    let u = |out: &mut Vec<u8>, v: u64| out.extend_from_slice(&v.to_le_bytes());
    let mut out = FLOOR_TAG.to_vec();
    u(&mut out, orders.len() as u64);
    for &o in orders {
        out.push(order_index(o)?);
    }
    let mut want = orders
        .iter()
        .enumerate()
        .flat_map(|(i, &a)| orders[i + 1..].iter().map(move |&b| (a, b)));
    for p in pairs {
        ensure!(want.next() == Some(p.pair), "the pairs are in order");
        for rows in &p.phases {
            u(&mut out, rows.len() as u64);
            for &(pos, kl) in rows {
                u(&mut out, pos as u64);
                u(&mut out, kl.to_bits());
            }
        }
    }
    Ok(out)
}

/// [`encode`]'s inverse for the entry of `orders`. An error for another kind of payload, other
/// orders than asked for, a short field or anything left over.
pub(super) fn decode(b: &[u8], orders: &[SumOrder]) -> Result<Vec<PairKls>> {
    let mut r = Reader(b);
    ensure!(
        r.take(FLOOR_TAG.len())? == FLOOR_TAG,
        "not a floor entry's payload"
    );
    let n = r.usize()?;
    ensure!(
        n == orders.len(),
        "a floor of {n} orders, {} asked",
        orders.len()
    );
    for &o in orders {
        let stored = r.take(1)?[0];
        ensure!(
            stored == order_index(o)?,
            "a floor of other orders than asked for"
        );
    }
    let mut out = Vec::with_capacity(n * n.saturating_sub(1) / 2);
    for (i, &a) in orders.iter().enumerate() {
        for &b in &orders[i + 1..] {
            let mut phases: [Vec<(usize, f64)>; 3] = Default::default();
            for rows in &mut phases {
                let len = r.usize()?;
                ensure!(
                    len.checked_mul(16).is_some_and(|bytes| bytes <= r.0.len()),
                    "a field runs past the end"
                );
                for _ in 0..len {
                    let pos = r.usize()?;
                    let bits = u64::from_le_bytes(r.take(8)?.try_into().unwrap());
                    rows.push((pos, f64::from_bits(bits)));
                }
            }
            out.push(PairKls {
                pair: (a, b),
                phases,
            });
        }
    }
    if !r.0.is_empty() {
        bail!("{} bytes past the end", r.0.len());
    }
    Ok(out)
}

/// Whether two floors hold the same bits.
pub(super) fn same_bits(orders: &[SumOrder], a: &[PairKls], b: &[PairKls]) -> Result<bool> {
    Ok(encode(orders, a)? == encode(orders, b)?)
}
