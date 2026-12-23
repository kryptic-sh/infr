//! How a host arena budget is split into slots per size class.

/// Split an arena budget across uniform size classes, in slots per class.
///
/// `classes` is `(slot_bytes, n_blocks)` per class. Each gets a share of the budget proportional to
/// its share of the pageable bytes — byte share is access share, because a forward pass reads every
/// block exactly once — floored at one slot and capped at its block count, since slots past that
/// are unusable. Classes are seated largest-total-bytes first, so when the budget runs out it is
/// the classes that matter least that go unseated (`0` slots; the caller keeps those on whatever
/// path it had before). Returns one entry per input class, in the input's order.
///
/// Pure arithmetic, and shared by both consumers of the tier: the CPU backend sizes its pools per
/// weight-size class, and the Vulkan dense session sizes one host pool under each VRAM pool. Two
/// copies of this rule would be two budgets that drift.
pub fn plan_slots(budget_bytes: usize, classes: &[(usize, usize)]) -> Vec<usize> {
    let mut out = vec![0usize; classes.len()];
    let class_bytes = |size: usize, n: usize| (size as u128).saturating_mul(n as u128);
    let total: u128 = classes.iter().fold(0u128, |acc, &(size, n)| {
        acc.saturating_add(class_bytes(size, n))
    });
    if total == 0 || budget_bytes == 0 {
        return out;
    }
    let mut order: Vec<usize> = (0..classes.len()).collect();
    // Largest total bytes first; size then index break ties, so the split is reproducible for a
    // given model and budget rather than depending on how the caller happened to enumerate.
    order.sort_unstable_by_key(|&i| {
        let (size, n) = classes[i];
        (
            std::cmp::Reverse(class_bytes(size, n)),
            std::cmp::Reverse(size),
            i,
        )
    });
    let mut left = budget_bytes;
    for i in order {
        let (slot_bytes, n_blocks) = classes[i];
        if slot_bytes == 0 || n_blocks == 0 {
            continue;
        }
        let bytes = class_bytes(slot_bytes, n_blocks);
        let share_u128 = (budget_bytes as u128).checked_mul(bytes).map_or_else(
            || {
                // `budget_bytes` fits in 64 bits and `total >= bytes >= 2^64` whenever the
                // product overflows `u128`, so scaling both by 2^64 keeps the ratio finite and
                // non-overflowing.
                let denom = (total >> 64).max(1);
                (budget_bytes as u128).saturating_mul(bytes >> 64) / denom
            },
            |prod| prod / total,
        );
        let share = share_u128.min(usize::MAX as u128) as usize;
        let want = (share / slot_bytes).clamp(1, n_blocks);
        let n_slots = want.min(left / slot_bytes);
        if n_slots == 0 {
            continue; // cannot seat even one block of this class
        }
        left -= n_slots * slot_bytes;
        out[i] = n_slots;
    }
    out
}
