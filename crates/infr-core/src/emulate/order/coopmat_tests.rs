use super::super::{Order, dot_in_order};
use super::*;

/// RDNA3's WMMA accumulate on hand-worked pairs, each value derived from the rule in
/// [`coopmat_rdna3_step`]'s doc. With `p0 = ±1` (exponent sum 0) and `p1 = ±1.5·2^-24` (sum
/// -24), `E = 2` and `Q = 2^-24`, so `m(p1) = 2^-24`: a positive pair truncates `p1`, and each
/// negative product lands one more `Q` down. Each case also says whether a plain f32 sum of the
/// same products (in order, to nearest even) lands elsewhere, so the cases show which parts of
/// the rule tell the unit from an f32 accumulate.
#[test]
fn the_rdna3_coopmat_accumulate_follows_its_rule_on_hand_worked_pairs() {
    let u = 2f32.powi(-24);
    let check = |x: &[f32], w: &[f32], want: f32, plain_differs: bool| {
        let got = coopmat_rdna3_dot(x, w, 1);
        assert_eq!(
            got.to_bits(),
            want.to_bits(),
            "{x:?} · {w:?}: {got} != {want}"
        );
        let plain = dot_in_order(Order::Sequential, x, w);
        assert_eq!(
            plain.to_bits() != want.to_bits(),
            plain_differs,
            "{x:?} · {w:?}: the plain f32 sum is {plain}, the unit's {want}"
        );
    };
    let p1 = (2f32.powi(-12), 1.5 * 2f32.powi(-12));
    // (+, +): 1 + m(p1) = 1 + 2^-24, a tie that rounds to even, 1. (f32: 1 + 2^-23.)
    check(&[1.0, p1.0], &[1.0, p1.1], 1.0, true);
    // (+, -): 1 - (m(p1) + Q) = 1 - 2^-23, exact.
    check(&[1.0, p1.0], &[1.0, -p1.1], 1.0 - 2.0 * u, false);
    // (-, +): -(1 + Q) + m(p1) = -1, exact. (f32: -(1 - 2^-23).)
    check(&[1.0, p1.0], &[-1.0, p1.1], -1.0, true);
    // (-, -): -(1 + Q) - (m(p1) + Q) = -(1 + 3·2^-24), a tie that rounds to even, -(1 + 2^-22).
    // (f32: -(1 + 1.5·2^-24) rounds to -(1 + 2^-23).)
    check(&[1.0, p1.0], &[-1.0, -p1.1], -(1.0 + 4.0 * u), true);
    // A negative zero product (+0 · -1) enters as -Q: 1 - 2^-24, exact. (f32: 1.)
    check(&[1.0, 0.0], &[1.0, -1.0], 1.0 - u, true);
    // A positive zero product enters as nothing.
    check(&[1.0, 0.0], &[1.0, 1.0], 1.0, false);
    // A negative accumulator. The first pair, -1.5 and +0: -(1.5 + 2^-24), a tie that rounds to
    // even, -1.5. The second, p = 1.5·2^-25 (exponent sum -25) and +0: E = max(-23, exponent of
    // -1.5 = 0) = 0, so Q = 2^-26 and m(p) = 3Q; the accumulator enters as -1.5 + 2Q, so the
    // sum is -1.5 + 5·2^-26, which rounds up to -(1.5 - 2^-23). (f32, or a +Q offset: -1.5.)
    check(
        &[-1.5, 0.0, 2f32.powi(-12), 0.0],
        &[1.0, 1.0, 1.5 * 2f32.powi(-13), 1.0],
        -(1.5 - 2f32.powi(-23)),
        true,
    );
    // A pair of zero products leaves the accumulator as it was, even a negative one.
    check(&[-1.5, 0.0, 0.0, 0.0], &[1.0, 1.0, 1.0, -1.0], -1.5, false);
    // A subnormal f16 operand is read at f16's least normal exponent; a normal one at its own.
    assert_eq!(coopmat_exponent(f16::from_bits(1)), -14);
    assert_eq!(coopmat_exponent(f16::MIN_POSITIVE), -14);
    assert_eq!(coopmat_exponent(f16::from_f32(-1.5)), 0);
}

/// RDNA4's WMMA accumulate on hand-worked steps, each value derived from the rule in
/// [`coopmat_rdna4_group`]'s doc and run through the fitted reference model. Each case says whether
/// a plain f32 sum in K order lands elsewhere.
#[test]
fn the_rdna4_coopmat_accumulate_follows_its_rule_on_hand_worked_steps() {
    // `at` places the products `(x, w)` at those K offsets of one K = 16 step.
    let check = |at: &[(usize, f32, f32)], want: f32, plain_differs: bool| {
        let (mut x, mut w) = ([0.0f32; 16], [0.0f32; 16]);
        for &(k, a, b) in at {
            (x[k], w[k]) = (a, b);
        }
        let got = coopmat_rdna4_dot(&x, &w, 1);
        assert_eq!(got.to_bits(), want.to_bits(), "{at:?}: {got} != {want}");
        let plain = dot_in_order(Order::Sequential, &x, &w);
        assert_eq!(
            plain.to_bits() != want.to_bits(),
            plain_differs,
            "{at:?}: the plain f32 sum is {plain}, the unit's {want}"
        );
    };
    let u = 2f32.powi(-24);
    // A small negative product floors to -Q, not to zero: p0 = 1 (exponent sum 0, so Ep = 2 and
    // Q = 2^-24) and p1 = -2^-26 give 1 - 2^-24, exact. (Truncation: 1; f32: 1.)
    check(
        &[(0, 1.0, 1.0), (1, 2f32.powi(-13), -(2f32.powi(-13)))],
        1.0 - u,
        true,
    );
    // The pairs are summed before the group's cut: p0 = 1 alone in one pair, and 1.5·2^-24
    // twice in the other (Ep = -22, so its sum 3·2^-24 is exact there). The group's Q is 2^-24:
    // the sum floors to 3Q, and 1 + 3Q is a tie that rounds to even, 1 + 2^-22. (Each product
    // floored at Q on its own gives Q + Q: 1 + 2^-23. A plain f32 sum also lands on 1 + 2^-22.)
    let b = (2f32.powi(-12), 1.5 * 2f32.powi(-12));
    check(
        &[(0, 1.0, 1.0), (2, b.0, b.1), (3, b.0, b.1)],
        1.0 + 4.0 * u,
        false,
    );
    // A pair's sum is floored at the group's Q as a whole, so a negative one that is not a
    // multiple moves down: -0.75Q twice (Ep = -23) is -1.5Q, which floors to -2Q, and 1 - 2Q is
    // 1 - 2^-23, exact. (Truncating the pair sum: 1 - 2^-24. A plain f32 sum also lands on 1 -
    // 2^-23.)
    let n = (2f32.powi(-12), -1.5 * 2f32.powi(-13));
    check(
        &[(0, 1.0, 1.0), (2, n.0, n.1), (3, n.0, n.1)],
        1.0 - 2.0 * u,
        false,
    );
    // The groups run in K offsets 0, 8, 4, 12: with products 1, -1, 2^-24 and -1 at K = 0, 4,
    // 8, 12, the 2^-24 lands on the accumulator 1 (a tie, kept as 1) before the first -1
    // cancels it, so the sum is -1. In K order the 2^-24 would survive the cancellation: -1 +
    // 2^-24.
    check(
        &[(0, 1.0, 1.0), (4, -1.0, 1.0), (8, u, 1.0), (12, -1.0, 1.0)],
        -1.0,
        true,
    );
    // The same products with the K = 4 and K = 8 ones exchanged are the K-order sum of those.
    check(
        &[(0, 1.0, 1.0), (8, -1.0, 1.0), (4, u, 1.0), (12, -1.0, 1.0)],
        -1.0 + u,
        true,
    );
    // The accumulator is floored to the group's Q too: group 0 leaves -2^-10, group 8 adds
    // -2^-33 (-2^-10 - 2^-33, exact in f32), and group 4's product of 1 sets Q = 2^-24, so the
    // accumulator floors to -(2^-10 + 2^-24) and the sum is 1 - 2^-10 - 2^-24. (Truncating the
    // accumulator, or a plain f32 sum: 1 - 2^-10.)
    check(
        &[
            (0, -(2f32.powi(-10)), 1.0),
            (8, 2f32.powi(-24), -(2f32.powi(-9))),
            (4, 1.0, 1.0),
        ],
        1.0 - 2f32.powi(-10) - u,
        true,
    );
    // The accumulator takes part in E: group 0 leaves 1, and group 8's pair is -1.5·2^-24 and
    // 2^-40 (Ep = -22). With the accumulator's exponent, 0, Q = 2^-26: the pair sum floors to
    // -6Q, and 1 - 6Q = 1 - 1.5·2^-24 is a tie that rounds to even, 1 - 2^-23. With E = Ep
    // alone, Q = 2^-48 keeps the 2^-40 and the sum, just over that tie, rounds to 1 - 2^-24. (A
    // plain f32 sum also lands on 1 - 2^-23.)
    check(
        &[
            (0, 1.0, 1.0),
            (8, 1.5 * 2f32.powi(-12), -(2f32.powi(-12))),
            (9, 2f32.powi(-20), 2f32.powi(-20)),
        ],
        1.0 - 2.0 * u,
        false,
    );
    // A step with no nonzero product returns the accumulator unchanged. That is the early
    // return only: flooring an f32 accumulator at its own exponent is exact, so this cannot
    // tell "left alone" from "re-aligned"; here the first step leaves -1.5 and the second has
    // no products.
    let mut x = [0.0f32; 32];
    let mut w = [1.0f32; 32];
    (x[0], w[0]) = (-1.5, 1.0);
    assert_eq!(coopmat_rdna4_dot(&x, &w, 1), -1.5);
    // A subnormal f16 operand is read at f16's least normal exponent, as on RDNA3.
    assert_eq!(coopmat_exponent(f16::from_bits(1)), -14);
}

/// RDNA4's fresh-accumulator run on hand-worked steps (K = 32, runs of 16): step 0 leaves the
/// accumulator at 1 (one product, `Ep = 2`, so `Q = 2^-24` and 1 is exact), and step 1's group
/// holds `-1.125Q'` and `-0.75Q'` in two pairs, `Q' = 2^-26` (operand exponents sum to -26 and
/// -27). One run over both steps aligns to the accumulator's exponent, so `Q = Q'` and the pair
/// sums floor to `-2Q'` and `-Q'`: 1 - 3Q' = 1 - 0.75 ulp, which rounds to 1 - 2^-24. A fresh
/// run takes step 1 from zero, where `Ep` is -24, `Q = 2^-50` keeps both products and their sum
/// `-1.875Q'` is exact; added to 1 in f32 it is under half an ulp below 1, so the total is 1. A
/// plain f32 sum also lands on 1; the run over the whole K is the plain unit's.
#[test]
fn the_fresh_accumulator_run_follows_its_rule_on_hand_worked_steps() {
    let (mut x, mut w) = ([0.0f32; 32], [0.0f32; 32]);
    (x[0], w[0]) = (1.0, 1.0);
    (x[16], w[16]) = (-1.125 * 2f32.powi(-13), 2f32.powi(-13));
    (x[18], w[18]) = (-1.5 * 2f32.powi(-14), 2f32.powi(-13));
    let u = 2f32.powi(-24);
    assert_eq!(coopmat_rdna4_dot(&x, &w, 1), 1.0 - u);
    let fresh = |bk| coopmat_fresh_acc_dot(coopmat_rdna4_dot, &x, &w, 1, bk);
    assert_eq!(fresh(16), 1.0);
    assert_eq!(
        fresh(32),
        1.0 - u,
        "one run over the whole K is the unit's plain dot"
    );
    assert_eq!(dot_in_order(Order::Sequential, &x, &w), 1.0);
    let order = |fresh_bk| Order::CoopmatRdna4 {
        splits: 1,
        fresh_bk,
    };
    assert_eq!(dot_in_order(order(Some(16)), &x, &w), 1.0);
    assert_eq!(dot_in_order(order(None), &x, &w), 1.0 - u);
}

/// The Xe1 matrix unit's accumulate on hand-worked steps, each value derived from the rule in
/// [`coopmat_xe1_step`]'s doc. Each case says whether a plain f32 sum in K order lands elsewhere.
#[test]
fn the_xe1_coopmat_accumulate_follows_its_rule_on_hand_worked_steps() {
    // `at` places the products `(x, w)` at those K offsets of two K = 16 steps.
    let check = |acc: f32, at: &[(usize, f32, f32)], want: f32, plain_differs: bool| {
        let (mut x, mut w) = ([0.0f32; 32], [0.0f32; 32]);
        for &(k, a, b) in at {
            (x[k], w[k]) = (a, b);
        }
        let got = coopmat_xe1_step(
            coopmat_xe1_step(acc, &x[..16], &w[..16]),
            &x[16..],
            &w[16..],
        );
        assert_eq!(
            got.to_bits(),
            want.to_bits(),
            "{acc} and {at:?}: {got} != {want}"
        );
        if acc == 0.0 {
            assert_eq!(
                coopmat_xe1_dot(&x, &w, 1).to_bits(),
                want.to_bits(),
                "{at:?}"
            );
        }
        let plain = x.iter().zip(&w).fold(acc, |sum, (x, w)| sum + x * w);
        assert_eq!(
            plain.to_bits() != want.to_bits(),
            plain_differs,
            "{acc} and {at:?}: the plain f32 sum is {plain}, the unit's {want}"
        );
    };
    let p = |e: i32| 2f32.powi(e);
    let large = p(24);
    // In the large term's own sum each 1 is a tie that rounds to even, away.
    check(
        0.0,
        &[(0, p(12), p(12)), (4, 1.0, 1.0), (8, 1.0, 1.0)],
        large,
        false,
    );
    // In the other sum the two meet first: 2, which the last add keeps.
    check(
        0.0,
        &[(0, p(12), p(12)), (2, 1.0, 1.0), (6, 1.0, 1.0)],
        large + 2.0,
        true,
    );
    // The last pair of each sum, K 12 to 15: the one at K 14 joins the 1 at K 2.
    check(
        0.0,
        &[(0, p(12), p(12)), (2, 1.0, 1.0), (14, 1.0, 1.0)],
        large + 2.0,
        true,
    );
    check(
        0.0,
        &[
            (12, 1.0, 1.0),
            (13, 2.0, 1.0),
            (14, 4.0, 1.0),
            (15, 8.0, 1.0),
        ],
        15.0,
        false,
    );
    // A step adds the running sum and both its products before it rounds: 1 + 2^24 + 1.
    check(
        0.0,
        &[(0, 1.0, 1.0), (4, p(12), p(12)), (5, 1.0, 1.0)],
        large + 2.0,
        true,
    );
    // The next step goes on from the accumulator with its even pairs, and from zero with its odd.
    check(
        0.0,
        &[(0, p(12), p(12)), (16, 1.0, 1.0), (20, 1.0, 1.0)],
        large,
        false,
    );
    check(
        0.0,
        &[(0, p(12), p(12)), (18, 1.0, 1.0), (22, 1.0, 1.0)],
        large + 2.0,
        true,
    );
    // At E = 0 the quantum is 2^-27. 2^-24 + 2^-28 floors to 2^-24, a tie that rounds to even, 1.
    // (Kept whole: 1 + 2^-23, which the plain sum gives.)
    check(1.0, &[(0, 17.0 * p(-14), p(-14))], 1.0, true);
    // The floor goes down for negative terms: -(2^-24 - 2^-28) becomes -2^-24 and -2^-30 becomes
    // -2^-27, past the tie. (Cut toward zero, or kept whole: -1.)
    check(
        -1.0,
        &[(0, 15.0 * p(-14), -p(-14)), (1, p(-15), -p(-15))],
        -(1.0 + p(-23)),
        true,
    );
    // 1.5 · 1.5 has the exponent sum 0, though the product is over 2: the quantum is 2^-27, and
    // 2^-23 + 2^-27 stays past the tie. (At 2^-26 it would be one, and round to 2.25.)
    check(
        0.0,
        &[(0, 1.5, 1.5), (1, 17.0 * p(-14), p(-13))],
        2.25 + p(-22),
        false,
    );
    // The two sums join exactly: 1 and 2^-24 + 2^-28 are past the tie. (Floored to 2^-27 first, 1.)
    check(
        0.0,
        &[(0, 1.0, 1.0), (2, 17.0 * p(-14), p(-14))],
        1.0 + p(-23),
        false,
    );
    // The accumulator is floored too, to the quantum of a larger product: 2^-24 + 2^-28 becomes
    // 2^-24, a tie. (Kept whole: 1 + 2^-23.)
    check(17.0 * p(-28), &[(0, 1.0, 1.0)], 1.0, true);
    // An f16 subnormal counts at its own exponent, 2^-24, and a zero product at none, whatever its
    // other factor: the small product beside them keeps its last bit, 2^-47. (The subnormal read at
    // 2^-14 has a quantum of 2^-41, and the zeros at 2^-14 one of 2^-31 and 2^-26.)
    let small = (1.0 + p(-9) + p(-10) + p(-19)) * p(-28);
    let factors = (1, (1.0 + p(-10)) * p(-14), (1.0 + p(-9)) * p(-14));
    check(0.0, &[(0, p(-24), 1.0), factors], p(-24) + small, false);
    check(0.0, &[(0, 0.0, p(10)), factors], small, false);
    check(0.0, &[(0, p(15), 0.0), factors], small, false);
    // A K that is not a multiple of 16 is filled up with zeros: the 17th product is a step's first.
    let (mut x, mut w) = ([0.0f32; 17], [1.0f32; 17]);
    (x[0], w[0], x[2], x[16]) = (p(12), p(12), 1.0, 1.0);
    assert_eq!(coopmat_xe1_dot(&x[..3], &w[..3], 1), large);
    x[6] = 1.0;
    // 2^24 + 2 after the first step; one more is a tie, which goes to 2^24 + 4.
    assert_eq!(coopmat_xe1_dot(&x, &w, 1), large + 4.0);
}

/// The Xe1 model stops on a value the rule was not measured on: as an operand, also where a zero
/// partner takes the product out of the sum (an infinity times zero, a bf16 subnormal beside a
/// zero); as the accumulator with no product to add; as either of the two sums a step ends with;
/// and as the result of two normal sums. The factors are in the last pair of a sum, where no later
/// pair would trip over what they left.
#[test]
fn the_xe1_coopmat_accumulate_refuses_unmeasured_values() {
    let refuses = |acc: f32, x: [f32; 16], w: [f32; 16]| {
        std::panic::catch_unwind(|| coopmat_xe1_step(acc, &x, &w)).is_err_and(|why| {
            why.downcast_ref::<String>()
                .is_some_and(|why| why.contains("not measured"))
        })
    };
    let zeros = [0.0f32; 16];
    let mut accepted = Vec::new();
    for bad in [f32::INFINITY, f32::NAN, f32::MIN_POSITIVE / 2.0] {
        let mut factor = zeros;
        factor[12] = bad;
        for (place, refused) in [
            ("activation", refuses(1.0, factor, zeros)),
            ("weight", refuses(1.0, zeros, factor)),
            ("accumulator", refuses(bad, zeros, zeros)),
        ] {
            if !refused {
                accepted.push((place, bad));
            }
        }
    }
    // bf16 factors at K 12 and 14, the last pair of each sum, that take a sum or the result out of
    // f32's normal range. A sum too small beside a 1 leaves a normal result, so only the check of
    // that sum refuses it; the last two results come of two normal sums.
    let p = |e: i32| 2f32.powi(e);
    let (none, one) = ((0.0, 0.0), (1.0, 1.0));
    let (large, small) = ((p(100), p(100)), (p(-70), p(-70)));
    for (place, first, second) in [
        ("first sum too large", large, none),
        ("first sum too small", small, one),
        ("second sum too large", none, large),
        ("second sum too small", one, small),
        ("result too large", (3.0e38, 1.0), (3.0e38, 1.0)),
        (
            "result too small",
            (1.5 * p(-63), p(-63)),
            (-p(-63), p(-63)),
        ),
    ] {
        let (mut x, mut w) = (zeros, zeros);
        ((x[12], w[12]), (x[14], w[14])) = (first, second);
        if !refuses(0.0, x, w) {
            accepted.push((place, coopmat_xe1_step(0.0, &x, &w)));
        }
    }
    assert!(accepted.is_empty(), "not refused: {accepted:?}");
}
