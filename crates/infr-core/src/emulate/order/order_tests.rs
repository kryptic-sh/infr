use super::*;

/// 2^24, above which f32 steps by 2, so a 1 added to it alone is lost.
const BIG: f32 = 16_777_216.0;

/// `len` zero terms with `set` written in.
fn sparse(len: usize, set: &[(usize, f32)]) -> Vec<f32> {
    let mut terms = vec![0.0; len];
    for &(at, v) in set {
        terms[at] = v;
    }
    terms
}

/// Each lane's blocks are every `lanes`-th one, summed block by block, then the lanes pair up
/// neighbours first. The terms are chosen so that any other grouping rounds differently.
#[test]
fn the_lane_block_order_strides_blocks_over_the_lanes() {
    // Four blocks; the big term and the ones it can absorb sit where only the order says
    // which meet first.
    let terms = sparse(
        4 * BLOCK,
        &[(0, BIG), (BLOCK, 1.0), (2 * BLOCK, -BIG), (3 * BLOCK, 1.0)],
    );
    // 2 lanes: lane 0 has blocks 0 and 2 (BIG - BIG = 0), lane 1 blocks 1 and 3 (2).
    assert_eq!(
        sum_in_order(
            Order::LaneBlocks {
                lanes: 2,
                fused: false
            },
            &terms
        ),
        2.0
    );
    // 4 lanes: (BIG + 1) + (-BIG + 1) = BIG + (-BIG + 1) = 1.
    assert_eq!(
        sum_in_order(
            Order::LaneBlocks {
                lanes: 4,
                fused: false
            },
            &terms
        ),
        1.0
    );
    // 1 lane: blocks in order, (BIG + 1 - BIG) + 1 = 1.
    assert_eq!(
        sum_in_order(
            Order::LaneBlocks {
                lanes: 1,
                fused: false
            },
            &terms
        ),
        1.0
    );
    // The lanes pair up, they do not add in turn (which would give 0): (1 + BIG) + (1 - BIG).
    let lanes = sparse(
        4 * BLOCK,
        &[(0, 1.0), (BLOCK, BIG), (2 * BLOCK, 1.0), (3 * BLOCK, -BIG)],
    );
    assert_eq!(
        sum_in_order(
            Order::LaneBlocks {
                lanes: 4,
                fused: false
            },
            &lanes
        ),
        1.0
    );
    // Within a block the products add in element order: 1 is absorbed after BIG, and kept
    // before it.
    let block = sparse(BLOCK, &[(0, 1.0), (1, BIG), (2, -BIG)]);
    assert_eq!(
        sum_in_order(
            Order::LaneBlocks {
                lanes: 8,
                fused: false
            },
            &block
        ),
        0.0
    );
}

/// The fused reading rounds each product into the block's sum once: the part of `a * a` that
/// an f32 product drops survives the add.
#[test]
fn the_fused_lane_block_order_keeps_what_the_product_rounds_away() {
    let a = 1.0f32 + 1.0 / 4096.0;
    let mut x = vec![0.0f32; BLOCK];
    let mut w = vec![0.0f32; BLOCK];
    (x[0], w[0]) = (-(a * a), 1.0);
    (x[1], w[1]) = (a, a);
    let order = |fused| Order::LaneBlocks { lanes: 8, fused };
    assert_eq!(dot_in_order(order(false), &x, &w), 0.0);
    assert_eq!(dot_in_order(order(true), &x, &w), 1.0 / 16_777_216.0);
}

/// Lane 0's four chunks (`DOT8_LANES` chunks of `DOT8_CHUNK` apart) hold `BIG`, 1, 1 and 1. Paired
/// steps add the last two ones to each other first; single steps lose each one in turn.
#[test]
fn the_odd_offset_loop_adds_one_chunk_a_step() {
    let terms = sparse(2048, &[(0, BIG), (512, 1.0), (1024, 1.0), (1536, 1.0)]);
    assert_eq!(sum_in_order(Order::Dot8, &terms), BIG + 2.0);
    assert_eq!(sum_in_order(Order::Dot8Odd, &terms), BIG);
}

/// The second chunk of a step holds two ones in one component: the multi-row loop adds each
/// to `BIG` alone and loses both, where the one-row loop adds them to each other first.
#[test]
fn the_multi_row_step_sums_each_component_across_both_chunks() {
    let terms = sparse(1024, &[(0, BIG), (512, 1.0), (516, 1.0)]);
    assert_eq!(sum_in_order(Order::Dot8, &terms), BIG + 2.0);
    assert_eq!(sum_in_order(Order::Dot8Odd, &terms), BIG + 2.0);
    assert_eq!(sum_in_order(Order::Dot8Rows, &terms), BIG);
}

/// One chunk of `BIG` and three ones: the multi-row step adds `(x + y) + (z + w)`, losing
/// the first 1 and keeping the other pair; the one-row chunk adds in `DOT8_CHUNK_ORDER`,
/// all three ones before `BIG`, a tie that rounds up.
#[test]
fn the_multi_row_step_adds_its_components_in_pairs() {
    let terms = sparse(512, &[(0, BIG), (1, 1.0), (2, 1.0), (3, 1.0)]);
    assert_eq!(sum_in_order(Order::Dot8Rows, &terms), BIG + 2.0);
    assert_eq!(sum_in_order(Order::Dot8, &terms), BIG + 4.0);
}
