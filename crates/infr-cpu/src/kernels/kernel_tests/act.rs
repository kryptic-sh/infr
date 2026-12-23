use super::*;
use infr_core::graph::Activation;

/// `act_slice` with `ReluSquared` gives `max(g, 0)^2`: zero for a negative gate and for either
/// zero, the square of a positive one, small or large.
#[test]
fn relu_squared_squares_the_positive_gates_and_zeroes_the_rest() {
    let mut xs = [
        -1000.0,
        -0.5,
        -1e-30,
        -0.0,
        0.0,
        0.001953125,
        0.5,
        3.0,
        1024.0,
    ];
    act_slice(Activation::ReluSquared, &mut xs);
    assert_eq!(
        xs,
        [
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.000_003_814_697_3,
            0.25,
            9.0,
            1048576.0
        ]
    );
}
