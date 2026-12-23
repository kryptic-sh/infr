//! Whether the MoE device path takes its expert-grouped GEMM route, and with which kernels. Free of
//! Metal types: `tests/policy.rs` includes this file by path, which is how a Linux run checks it.
//! It is not in `policy.rs` because the kernel-name test scans only `exec.rs` and `exec/*.rs`.

use infr_core::tensor::DType;

/// Threads per threadgroup the `*_cmm_id` kernels are written for. The encoder narrows a
/// threadgroup to its pipeline's limit, and in a narrower one they compute a wrong tile.
pub(super) const CMM_ID_THREADS: usize = 128;

/// The route's `[gate, up, down]` kernels for the three expert banks' dtypes, each Q4_K or Q6_K.
/// The down one (`_w`) also applies the routing weight.
pub(super) fn cmm_id_kernels(gate: DType, up: DType, down: DType) -> [&'static str; 3] {
    let kernel = |dt: DType, weighted: bool| match (dt, weighted) {
        (DType::Q4K, false) => "linear_q4k_cmm_id",
        (DType::Q4K, true) => "linear_q4k_cmm_id_w",
        (DType::Q6K, false) => "linear_q6k_cmm_id",
        _ => "linear_q6k_cmm_id_w",
    };
    [kernel(gate, false), kernel(up, false), kernel(down, true)]
}

/// Whether the route takes these shapes and every one of `kernels`. `limit` gives a pipeline's
/// threads-per-threadgroup limit, or `None` when it cannot be built; it is asked only for shapes
/// the route takes, so that no other op builds these pipelines.
pub(super) fn takes_grouped(
    rows: usize,
    ne: usize,
    nffx: usize,
    n_expert: usize,
    kernels: [&'static str; 3],
    mut limit: impl FnMut(&'static str) -> Option<usize>,
) -> bool {
    rows >= 16
        && ne.is_multiple_of(64)
        && nffx.is_multiple_of(64)
        && n_expert <= 1024
        && kernels.iter().enumerate().all(|(i, &kernel)| {
            kernels[..i].contains(&kernel) || limit(kernel).is_some_and(|l| l >= CMM_ID_THREADS)
        })
}
