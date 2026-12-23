//! Safe-point promotion of paged expert layers.

use super::*;

/// Plan 14 Q's promotion boundary is exact: the room freed since load must cover the layer's
/// banks, the observed activation peak AND the slack, at the byte. Demanding one more layer's
/// banks would fail the exact case; omitting them would fail the one-byte-short case (it would
/// promote there); a strict comparison would fail the exact case too.
#[test]
fn a_promotion_needs_the_exact_room_for_banks_peak_and_slack() {
    let (banks, peak, slack) = (700u64, 200u64, 64u64);
    assert_eq!(
        super::next_promotable(banks + peak + slack, &[banks], peak, slack),
        Some(0),
        "at the exact byte the layer fits"
    );
    assert_eq!(
        super::next_promotable(banks + peak + slack - 1, &[banks], peak, slack),
        None,
        "one byte short declines — a sum without the layer's banks would promote here"
    );
    assert_eq!(
        super::next_promotable(banks + peak + slack, &[banks + 1, banks], peak, slack),
        Some(1),
        "a layer too big for the room is skipped, not blocking a later one"
    );
}

/// Two qualifying room readings a named interval apart, and only the second may promote: a
/// one-off figure (another process freeing and re-taking memory) must not cost the next
/// forward its room. A reading that never qualifies costs one read and no wait.
#[test]
fn a_promotion_waits_for_a_second_qualifying_reading() {
    let banks = [10u64];
    let mut sleeps = 0usize;
    let mut reads = [100u64, 100].into_iter();
    let got = super::confirm_promotion(
        || reads.next().expect("two readings"),
        |room| super::next_promotable(room, &banks, 0, 0),
        || sleeps += 1,
    );
    assert_eq!(got, Some(0), "the confirmed reading promotes the layer");
    assert_eq!(sleeps, 1, "the second reading is one named interval later");

    let mut sleeps = 0usize;
    let mut reads = [100u64, 1].into_iter();
    let got = super::confirm_promotion(
        || reads.next().expect("two readings"),
        |room| super::next_promotable(room, &banks, 0, 0),
        || sleeps += 1,
    );
    assert_eq!(
        got, None,
        "a room that dropped before the second reading promotes nothing"
    );
    assert_eq!(sleeps, 1, "the second reading is still taken");

    let mut sleeps = 0usize;
    let got = super::confirm_promotion(
        || 1u64,
        |room| super::next_promotable(room, &banks, 0, 0),
        || sleeps += 1,
    );
    assert_eq!(got, None);
    assert_eq!(sleeps, 0, "no qualifying reading, no wait");
}

/// A refused allocation backs the policy off instead of asking on every safe point, and asks
/// again once the named retry interval has run out.
#[test]
fn a_refused_promotion_backs_off_instead_of_retrying() {
    let now = std::time::Instant::now();
    let mut promo = super::MoePromotion::new(1, false, true, false, Some(1 << 30)).expect("armed");
    assert!(promo.may_ask(now), "armed with no refusal on record");
    promo.refused(now);
    assert!(
        !promo.may_ask(now + std::time::Duration::from_millis(1)),
        "a refused allocation must not be retried on the next safe point"
    );
    assert!(
        promo.may_ask(now + super::MOE_PROMOTE_RETRY),
        "…but the policy asks again once the backoff has run out"
    );
}

/// The three disarms plus the two shapes that leave nothing to promote: unified memory, no live
/// VRAM budget, an explicit `paging.cache`, no paged layer, and no room figure.
#[test]
fn a_promotion_is_disarmed_on_uma_without_a_live_budget_and_under_an_explicit_cache() {
    let room = Some(1u64 << 30);
    assert!(
        super::MoePromotion::new(4, false, true, false, room).is_some(),
        "paged, discrete, live budget, automatic placement: armed"
    );
    assert!(
        super::MoePromotion::new(4, true, true, false, room).is_none(),
        "unified memory has no separate VRAM to promote into"
    );
    assert!(
        super::MoePromotion::new(4, false, false, false, room).is_none(),
        "no live budget: no delta to measure"
    );
    assert!(
        super::MoePromotion::new(4, false, true, true, room).is_none(),
        "an explicit paging.cache pins paging"
    );
    assert!(
        super::MoePromotion::new(0, false, true, false, room).is_none(),
        "nothing is paged"
    );
    assert!(
        super::MoePromotion::new(4, false, true, false, None).is_none(),
        "the backend reports no allocatable room"
    );
}

/// The planner prices the DELTA above the load baseline, never the raw room: a free that
/// happened before the load finished is not spent again, and the first paged layer is the one
/// selected.
#[test]
fn a_promotion_plans_from_room_freed_since_load() {
    let layer = |layer: usize, bytes: u64| PagedMoeLayer {
        layer,
        buf_ids: vec![layer + 1],
        bytes,
    };
    let now = std::time::Instant::now();

    let mut promo = super::MoePromotion::new(2, false, true, false, Some(1 << 30)).expect("armed");
    let mut reads = [3u64 << 30, 3 << 30].into_iter();
    let mut sleeps = 0usize;
    let picked = super::plan_promotion(
        &mut promo,
        now,
        || reads.next(),
        Some(0),
        vec![layer(3, 300 << 20), layer(7, 300 << 20)],
        || sleeps += 1,
    )
    .expect("2 GB above the baseline holds a layer");
    assert_eq!(picked.layer, 3, "the first paged layer, in layer order");
    assert_eq!(
        picked.buf_ids,
        vec![4],
        "its registered identities, unchanged"
    );
    assert_eq!(sleeps, 1, "the second reading confirmed it");

    let mut promo = super::MoePromotion::new(2, false, true, false, Some(1 << 30)).expect("armed");
    let mut sleeps = 0usize;
    assert!(
        super::plan_promotion(
            &mut promo,
            now,
            || Some(900 << 20),
            Some(0),
            vec![layer(3, 1 << 20)],
            || sleeps += 1,
        )
        .is_none(),
        "room below the load baseline is not room freed since load"
    );
    assert_eq!(sleeps, 0);
}

/// The policy never goes back over a promoted layer: the backend removes it from the live set,
/// so the same room selects the next paged layer, and the load baseline is never re-based
/// (there is no demotion path at all).
#[test]
fn the_promotion_policy_never_goes_back_over_a_promoted_layer() {
    let layer = |layer: usize| PagedMoeLayer {
        layer,
        buf_ids: vec![layer],
        bytes: 1 << 20,
    };
    let now = std::time::Instant::now();
    let mut promo = super::MoePromotion::new(2, false, true, false, Some(0)).expect("armed");
    let mut reads = [128u64 << 20, 128 << 20].into_iter();
    let first = super::plan_promotion(
        &mut promo,
        now,
        || reads.next(),
        Some(0),
        vec![layer(2), layer(5)],
        || {},
    )
    .expect("the first layer fits");
    assert_eq!(first.layer, 2);
    // The backend's live paged set after that promotion: layer 2 is gone.
    let mut reads = [128u64 << 20, 128 << 20].into_iter();
    let second = super::plan_promotion(
        &mut promo,
        now,
        || reads.next(),
        Some(0),
        vec![layer(5)],
        || {},
    )
    .expect("the next layer fits");
    assert_eq!(
        second.layer, 5,
        "the next un-promoted layer, never the promoted one again"
    );
    assert_eq!(promo.baseline, 0, "the load baseline is never re-based");
}
