//! The padded destination on a GPU recorder.

use super::*;
use std::sync::Arc;

/// Earlier segments may already read the pooled temp, so a failed recording must not drop it.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn a_failed_recording_leaves_the_padded_destination_in_the_pool() {
    let Some(be_) =
        infr_testkit::gpu_or_skip_noted(VulkanBackend::new_with(Arc::new(crate::test_config())))
    else {
        return;
    };
    let (m, out_f) = (64usize, 16usize);
    let bytes = m * out_f * 4;
    // An Output destination is never written direct, so the temp is taken.
    let mut graph = Graph::new();
    let dst = graph.output(infr_core::TensorDesc::new(
        vec![m, out_f],
        infr_core::DType::F32,
    ));
    let y = be_.alloc(bytes, BufferUsage::Activations).expect("alloc y");
    let rec = be_.recorder().expect("recorder");
    let mut pool = ScratchPool::unplanned();

    let failed = with_padded_dst(
        &be_,
        &graph,
        &rec,
        &dst,
        y.as_ref(),
        m,
        out_f,
        &mut pool,
        |_, _| Err(crate::be("planted recording failure")),
    );
    let failed = failed.expect_err("the record closure's error comes back");
    assert!(
        failed.to_string().contains("planted recording failure"),
        "wrong error: {failed}"
    );
    crate::adapter::discard_segment(&be_, rec).expect("discard");

    let kept = pool
        .take_padded(bytes, |_| {
            panic!("a second padded destination was allocated")
        })
        .expect("the pool holds the temp of the failed recording");
    pool.put_padded(bytes, kept);
}
