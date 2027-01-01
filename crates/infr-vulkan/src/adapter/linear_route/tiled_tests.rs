//! The padded destination on a GPU recorder.

use super::*;
use std::sync::Arc;

/// The direct-write choice: a buffer that already holds the GEMM's padded rows is written
/// direct, everything else takes the temp — an `Output` only at a whole pad row count.
#[test]
fn padded_dst_direct_needs_the_padded_rows_in_the_buffer() {
    let f32d = |rows: usize, cols: usize| {
        infr_core::TensorDesc::new(vec![rows, cols], infr_core::DType::F32)
    };
    let (m, out_f) = (256usize, 16usize);
    // A 256-row lm_head logits Output (the canvas) holds exactly mpad == m rows: direct.
    let mut graph = Graph::new();
    let output = graph.output(f32d(m, out_f));
    assert!(padded_dst_direct(&graph, &output, m, out_f));
    // The same Output at a non-multiple of 64 would overflow its buffer: temp + copy.
    let mut graph = Graph::new();
    let short = graph.output(f32d(250, out_f));
    assert!(!padded_dst_direct(&graph, &short, 250, out_f));
    // A longer Output descriptor does not make a partial pad safe: the GEMM writes `mpad` rows,
    // so at m = 250 (mpad 256) they would overwrite the Output's rows 250..255.
    let mut graph = Graph::new();
    let longer = graph.output(f32d(300, out_f));
    assert!(!padded_dst_direct(&graph, &longer, 250, out_f));
    // At a whole pad the longer descriptor is fine: the GEMM writes only rows 0..m.
    let mut graph = Graph::new();
    let whole = graph.output(f32d(300, out_f));
    assert!(padded_dst_direct(&graph, &whole, 256, out_f));
    // An Internal scratch is allocated padded, so any m is direct.
    let mut graph = Graph::new();
    let internal = graph.internal(f32d(250, out_f));
    assert!(padded_dst_direct(&graph, &internal, 250, out_f));
    // An Input keeps the temp even when it holds the rows: a fused `Linear+Add` writes its
    // residual there in place, and the fused tier checks aliasing against this answer.
    let mut graph = Graph::new();
    let input = graph.input(f32d(m, out_f));
    assert!(!padded_dst_direct(&graph, &input, m, out_f));
}

/// The mechanism, not just the predicate: a whole-pad Output reaches the recorder as the bare
/// `y` with no copy dispatch, while a partial-pad Output goes through the padded temp and one
/// `copy`. Goes red if `with_padded_dst` stops consulting `padded_dst_direct`.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn a_whole_pad_output_records_no_copy() {
    let Some(be_) =
        infr_testkit::gpu_or_skip_noted(VulkanBackend::new_with(Arc::new(crate::test_config())))
    else {
        return;
    };
    let out_f = 16usize;
    for (m, temp_rows, copies) in [(256usize, 256usize, 0usize), (250, 256, 1)] {
        let mut graph = Graph::new();
        let dst = graph.output(infr_core::TensorDesc::new(
            vec![m, out_f],
            infr_core::DType::F32,
        ));
        let y_bytes = m * out_f * 4;
        let y = be_
            .alloc(y_bytes, BufferUsage::Activations)
            .expect("alloc y");
        let rec = be_.recorder().expect("recorder");
        let mut pool = ScratchPool::unplanned();
        let mut seen_bytes = 0usize;
        with_padded_dst(
            &be_,
            &graph,
            &rec,
            &dst,
            y.as_ref(),
            m,
            out_f,
            &mut pool,
            |_, out| {
                seen_bytes = out.len_bytes();
                Ok(())
            },
        )
        .expect("record");
        assert_eq!(
            seen_bytes,
            temp_rows * out_f * 4,
            "m = {m}: the recorded destination's size"
        );
        assert_eq!(rec.dispatches(), copies, "m = {m}: copy dispatches");
        rec.discard().expect("discard");
    }
}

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
    // An Input destination is never written direct (a fused `Linear+Add` writes its residual
    // there), so the temp is taken.
    let mut graph = Graph::new();
    let dst = graph.input(infr_core::TensorDesc::new(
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
        |_, _| Err::<(), _>(crate::be("planted recording failure")),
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
