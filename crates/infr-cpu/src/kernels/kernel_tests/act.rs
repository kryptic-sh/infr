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

/// SwigluOai's row against the f64 formula, with the gate past its clamp and the up value past
/// each of its two.
#[test]
fn swiglu_oai_clamps_the_gate_and_the_up_value() {
    let points = [
        -40.0f32, -9.0, -7.5, -3.0, -0.5, 0.0, 0.5, 3.0, 7.5, 9.0, 40.0,
    ];
    let pairs: Vec<(f32, f32)> = points
        .iter()
        .flat_map(|&g| points.iter().map(move |&u| (g, u)))
        .collect();
    let mut out = vec![0f32; pairs.len()];
    gated_act_row(
        Activation::SwigluOai,
        None,
        &mut out,
        |i| pairs[i].0,
        |i| pairs[i].1,
    );
    for (&(g, u), &got) in pairs.iter().zip(&out) {
        let x = (g as f64).min(7.0);
        let want = x / (1.0 + (-1.702 * x).exp()) * ((u as f64).clamp(-7.0, 7.0) + 1.0);
        let tol = want.abs() * 1e-6 + 1e-12;
        assert!(
            (got as f64 - want).abs() <= tol,
            "gate {g}, up {u}: {got}, want {want}"
        );
    }
}

/// A NaN gate stays a NaN: the clamp does not turn it into its limit.
#[test]
fn swiglu_oai_keeps_a_nan_gate() {
    let mut xs = [f32::NAN];
    act_slice(Activation::SwigluOai, &mut xs);
    assert!(xs[0].is_nan());
}

/// Situ's row against the f64 formula, both with `linear_beta > 0.0` (tanh-clamped up) and
/// `linear_beta == 0.0` (linear up).
#[test]
fn situ_matches_tanh_sigmoid_formula() {
    let points = [-10.0f32, -3.5, -0.5, 0.0, 0.5, 3.5, 10.0];
    let pairs: Vec<(f32, f32)> = points
        .iter()
        .flat_map(|&g| points.iter().map(move |&u| (g, u)))
        .collect();
    for linear_beta in [0.0f32, 30.0] {
        let beta = 20.0f32;
        let mut out = vec![0f32; pairs.len()];
        gated_act_row(
            Activation::Situ { beta, linear_beta },
            None,
            &mut out,
            |i| pairs[i].0,
            |i| pairs[i].1,
        );
        for (&(g, u), &got) in pairs.iter().zip(&out) {
            let (gf, uf, bf, lbf) = (g as f64, u as f64, beta as f64, linear_beta as f64);
            let a = bf * (gf / bf).tanh() * (1.0 / (1.0 + (-gf).exp()));
            let up_act = if lbf > 0.0 {
                lbf * (uf / lbf).tanh()
            } else {
                uf
            };
            let want = a * up_act;
            let tol = want.abs() * 1e-6 + 1e-12;
            assert!(
                (got as f64 - want).abs() <= tol,
                "linear_beta={linear_beta} gate={g} up={u}: got {got}, want {want}"
            );
        }
    }
}
