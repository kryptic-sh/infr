//! The executor's pure selection logic (`src/policy.rs`, `src/exec/moe_grouped.rs`), built
//! here on every target: the crate itself compiles only on macOS, and this is how a run off
//! macOS tests what it decides.

#[path = "../src/exec/moe_grouped.rs"]
mod moe_grouped;
#[path = "../src/policy.rs"]
mod policy;

use infr_core::tensor::DType;

/// Three different kernels, so that each of the route's dispatches has its own to fail on.
fn mixed_cmm_id_kernels() -> [&'static str; 3] {
    moe_grouped::cmm_id_kernels(DType::Q4K, DType::Q6K, DType::Q4K)
}

#[test]
fn the_grouped_moe_route_names_each_bank_by_its_dtype_and_role() {
    assert_eq!(
        mixed_cmm_id_kernels(),
        [
            "linear_q4k_cmm_id",
            "linear_q6k_cmm_id",
            "linear_q4k_cmm_id_w"
        ]
    );
    assert_eq!(
        moe_grouped::cmm_id_kernels(DType::Q6K, DType::Q4K, DType::Q6K),
        [
            "linear_q6k_cmm_id",
            "linear_q4k_cmm_id",
            "linear_q6k_cmm_id_w"
        ]
    );
}

#[test]
fn the_grouped_moe_route_needs_every_kernel_it_dispatches() {
    let kernels = mixed_cmm_id_kernels();
    let need = moe_grouped::CMM_ID_THREADS;
    let takes = |limit: &dyn Fn(&str) -> Option<usize>| {
        moe_grouped::takes_grouped(16, 256, 256, 8, kernels, limit)
    };
    assert!(takes(&|_| Some(need)));
    for bad in kernels {
        assert!(
            !takes(&|k| Some(if k == bad { need - 1 } else { need })),
            "{bad} too small"
        );
        assert!(!takes(&|k| (k != bad).then_some(need)), "{bad} missing");
    }
}

#[test]
fn the_grouped_moe_route_asks_for_a_shared_gate_and_up_kernel_once() {
    let kernels = moe_grouped::cmm_id_kernels(DType::Q4K, DType::Q4K, DType::Q4K);
    let mut asked = Vec::new();
    assert!(moe_grouped::takes_grouped(16, 256, 256, 8, kernels, |k| {
        asked.push(k);
        Some(moe_grouped::CMM_ID_THREADS)
    }));
    assert_eq!(asked, ["linear_q4k_cmm_id", "linear_q4k_cmm_id_w"]);
}

#[test]
fn the_grouped_moe_route_builds_no_pipeline_for_shapes_it_does_not_take() {
    for (rows, ne, nffx, n_expert) in [
        (15, 256, 256, 8),
        (16, 224, 256, 8),
        (16, 256, 224, 8),
        (16, 256, 256, 1025),
    ] {
        let takes =
            moe_grouped::takes_grouped(rows, ne, nffx, n_expert, mixed_cmm_id_kernels(), |k| {
                panic!("asked for {k}")
            });
        assert!(!takes, "{rows} {ne} {nffx} {n_expert}");
    }
}
