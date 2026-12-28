//! Whether the sums of an order measurement's inputs round, without which a host model that
//! matches a GPU bit for bit says nothing of the order it adds in. The measurements run only when
//! asked for, so the host tests make the same check on their inputs in every run, with what is
//! here.

use super::*;

/// Every output of `inp`'s `m` rows of `k` over its [`N`] weight rows, in output order: its exact
/// sum, and the host f32 sum in `order`.
pub(super) fn exact_and_host(
    inp: &Inputs,
    m: usize,
    k: usize,
    order: Order,
) -> impl Iterator<Item = (f64, f32)> + '_ {
    (0..m * N).map(move |i| {
        let (r, o) = (i / N, i % N);
        let (x, w) = (&inp.x[r * k..(r + 1) * k], &inp.w[o * k..(o + 1) * k]);
        let exact: f64 = x.iter().zip(w).map(|(&a, &b)| f64::from(a * b)).sum();
        (exact, dot_in_order(order, x, w))
    })
}

/// How many of `sums`, each an exact sum and a host f32 sum of the same terms, the host rounded.
pub(super) fn rounded_of(sums: impl IntoIterator<Item = (f64, f32)>) -> usize {
    sums.into_iter()
        .filter(|&(exact, host)| f64::from(host) != exact)
        .count()
}

/// The activation rows a host check sums of a case with more: every row is drawn alike, so a few
/// say whether the inputs round, at a fraction of the cost of all of them in a debug build.
pub(super) const SAMPLED_ROWS: usize = 2;

/// Fails unless more than half of the `n` sums that `what` compares are among the `rounded` ones.
pub(super) fn assert_most_round(rounded: usize, n: usize, what: &str) {
    assert!(
        rounded * 2 > n,
        "{what}: only {rounded} of {n} sums round, so the inputs say nothing of order"
    );
}

/// The stem the order class of the plain kernel `plain` dispatches for `case`: the twin of a
/// coopmat GEMM where the case, or the environment, turns `gemm.coopmat_fresh_acc` on.
pub(super) fn measured_stem(case: &Case, plain: &'static str) -> &'static str {
    if case.fresh_acc() {
        fresh_acc_twin(plain)
    } else {
        plain
    }
}

/// The fewest and the most split-K counts the split-K tile's order is checked at (the latter is
/// `split_k.max_splits`' default).
const SPLITS: [usize; 2] = [1, 8];

/// The classes of `measure_reduction_orders`' float kernels, by what their host check costs: one
/// test each.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Group {
    OneRow,
    Tile,
    LongTile,
    SplitK,
}

fn group_of(stem: &str, m: usize, k: usize) -> Group {
    if m == 1 {
        Group::OneRow
    } else if stem.starts_with("native_gemm_warp_f16_sk") {
        Group::SplitK
    } else if k == LONG_K {
        Group::LongTile
    } else {
        Group::Tile
    }
}

/// Fails unless the inputs of every float class in `group` make most sums of the first
/// [`SAMPLED_ROWS`] rows round in the order the class is modelled in, on either modelled coopmat
/// unit and at either end of [`SPLITS`].
fn assert_float_inputs_round(group: Group) {
    let mut checked = 0;
    for (class, plain, case, ks) in order_classes() {
        let stem = measured_stem(&case, plain);
        for &k in ks {
            if group_of(stem, case.m, k) != group {
                continue;
            }
            let inp = exact_inputs(case.dtype, case.m, k);
            let rows = case.m.min(SAMPLED_ROWS);
            let mut orders = Vec::new();
            for unit in [CoopmatUnit::Rdna3, CoopmatUnit::Rdna4] {
                for splits in SPLITS {
                    let order = order_of(stem, unit, splits);
                    if !orders.contains(&order) {
                        orders.push(order);
                    }
                }
            }
            for order in orders {
                assert_most_round(
                    rounded_of(exact_and_host(&inp, rows, k, order)),
                    rows * N,
                    &format!("{class} (`{stem}` k={k}, {order:?})"),
                );
                checked += 1;
            }
        }
    }
    assert!(checked > 0, "no class was checked");
}

#[test]
fn the_inputs_of_every_one_row_float_order_make_most_sums_round() {
    assert_float_inputs_round(Group::OneRow);
}

#[test]
fn the_inputs_of_every_tile_float_order_make_most_sums_round() {
    assert_float_inputs_round(Group::Tile);
}

#[test]
fn the_inputs_of_every_long_tile_float_order_make_most_sums_round() {
    assert_float_inputs_round(Group::LongTile);
}

#[test]
fn the_inputs_of_every_split_k_float_order_make_most_sums_round() {
    assert_float_inputs_round(Group::SplitK);
}
