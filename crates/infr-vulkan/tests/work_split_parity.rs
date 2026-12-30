#![cfg(not(target_os = "macos"))]
//! The work bound (`docs/internals/dispatch.md`, `crate::work`) cuts a heavy dispatch of a prefill
//! GEMM or GEMV, or of latent attention at any row count, into ranges of its workgroup grid, each
//! in its own submit, without changing a bit of the output.
//!
//! Each parity case runs a graph once with the bound off (`submit.budget_ms = 0`) and once with a
//! budget so small, and a prior so slow (`submit.prior_gflops = 1`), that the tagged dispatches
//! are cut, on fresh backends, and compares the outputs bit for bit. For the GEMMs and GEMVs the
//! graph is a chain of `Op::Linear`, and the forced kernel masks route it to each kernel family
//! that can be cut: the per-row GEMV on a two-dimensional and on a one-row grid (int8 and matrix
//! kernels off), the int8 GEMMs (matrix kernels off) and the device's default tier. For latent
//! attention it is a chain of `Op::Mla`, over every build a graph reaches. One case runs such a
//! chain under the default settings instead, long enough that one submit would be reset.
//!
//! Observables: `VulkanBackend::work_splits` (dispatches cut), `segment_cuts().work` (submits the
//! cuts opened) and `split_kernels` (which kernels were cut), so a case that cut nothing fails
//! instead of comparing two identical unsplit runs.
//!
//! A case skips, with a printed line, only on a machine with no Vulkan device and no `INFR_DEV`
//! request. Where a device is present or was asked for, a backend that does not open fails the
//! test: every backend here is opened with tuning keys of the work bound, and a key the backend
//! rejects must not turn into a pass that compared nothing. "No device" includes an enumeration
//! that itself fails (no loader, or a broken one): with `INFR_DEV` unset that machine skips too,
//! since nothing here can tell a broken loader from an absent one.
//!
//! Run: `INFR_DEV=Vulkan0 cargo test -p infr-vulkan --release --test work_split_parity --
//! --ignored --nocapture` (also under `INFR_FORCE_WAVE64=1`).
use infr_core::backend::{Backend, Bindings, Buffer, BufferUsage};
use infr_core::config::Config;
use infr_core::{AttnMask, DType, Graph, Op, TensorDesc, TensorId};
use infr_vulkan::VulkanBackend;
use std::sync::Arc;

mod slow_class_support;
use slow_class_support::SlowBy;

/// A backend on the `INFR_DEV` device with the environment's settings, then `extra` over them.
/// `None` only when the machine has no Vulkan device and none was requested (see the module doc);
/// any other failure to open panics with the backend's error.
fn backend(extra: &[(&str, &str)]) -> Option<VulkanBackend> {
    let mut pairs: Vec<(String, String)> = std::env::vars()
        .filter(|(k, _)| k.starts_with("INFR_") && k != "INFR_TUNE")
        .collect();
    for (k, v) in extra {
        if *k == "INFR_TUNE"
            && let Some((_, prev)) = pairs.iter_mut().find(|(n, _)| n == "INFR_TUNE")
        {
            if !prev.is_empty() {
                prev.push(',');
            }
            prev.push_str(v);
            continue;
        }
        pairs.retain(|(n, _)| n != k);
        pairs.push((k.to_string(), v.to_string()));
    }
    let get = |k: &str| pairs.iter().find(|(n, _)| n == k).map(|(_, v)| v.clone());
    let layer = infr_core::config::env::parse(&get).expect("environment config");
    let cfg = Arc::new(Config::load_from_layers(&[layer]));
    let opened = VulkanBackend::new_with(Arc::clone(&cfg));
    if let Err(e) = &opened {
        let present = VulkanBackend::enumerate_devices(&cfg).is_ok_and(|devs| !devs.is_empty());
        assert!(
            !present && get("INFR_DEV").is_none(),
            "the Vulkan backend did not open with {extra:?} (a Vulkan device is present: \
             {present}; INFR_DEV: {:?}): {e}",
            get("INFR_DEV")
        );
    }
    infr_testkit::gpu_env::gpu_or_skip(opened)
}

/// What one run produced: the output, and what the work bound did.
struct Run {
    y: Vec<f32>,
    splits: u64,
    /// The ranges the cut dispatches were recorded as.
    ranges: u64,
    work_cuts: u64,
    /// The dispatch count the forward reported to the submit splitter.
    dispatches: u64,
    kernels: Vec<&'static str>,
    /// The wall time of the forward alone, the uploads and the download left out.
    took: std::time::Duration,
}

/// `x[rows, dim] -> Linear -> Linear -> y[rows, dim]` with `dt` weights, on `be`.
fn run(be: &VulkanBackend, dt: DType, rows: usize, dim: usize) -> Run {
    run_chain(be, dt, rows, &[dim, dim, dim])
}

/// `x[rows, widths[0]]` through one `Op::Linear` per following width, with `dt` weights, on `be`.
fn run_chain(be: &VulkanBackend, dt: DType, rows: usize, widths: &[usize]) -> Run {
    let weight = |n: usize, seed: u32| match dt {
        // Random bit patterns are not finite f16 values: scaled noise instead.
        DType::F16 => infr_testkit::f16_bytes(
            &infr_testkit::gen_f32(n, seed as usize)
                .iter()
                .map(|v| v * 0.05)
                .collect::<Vec<_>>(),
        ),
        _ => infr_testkit::synth_weight(dt, n, seed),
    };
    let dim = *widths.last().expect("a width");
    let x = infr_testkit::gen_f32(rows * widths[0], 5);
    let mut g = Graph::new();
    let xi = g.input(TensorDesc::new(vec![rows, widths[0]], DType::F32));
    let y = g.output(TensorDesc::new(vec![rows, dim], DType::F32));
    let upload = |bytes: &[u8], usage| {
        let b = be.alloc(bytes.len(), usage).unwrap();
        be.upload(b.as_ref(), bytes).unwrap();
        b
    };
    let mut weights = Vec::new();
    let mut src = xi;
    for (l, io) in widths.windows(2).enumerate() {
        let (in_f, out_f) = (io[0], io[1]);
        let wi = g.weight(TensorDesc::new(vec![out_f, in_f], dt));
        let dst = if l + 2 == widths.len() {
            y
        } else {
            g.internal(TensorDesc::new(vec![rows, out_f], DType::F32))
        };
        g.push(Op::Linear {
            x: src,
            weight: wi,
            dst,
            m: rows as u32,
            in_f: in_f as u32,
            out_f: out_f as u32,
            w_off: 0,
        });
        src = dst;
        let bytes = weight(in_f * out_f, 41 + l as u32);
        weights.push((wi, upload(&bytes, BufferUsage::Weights)));
    }
    let xb = upload(bytemuck::cast_slice(&x), BufferUsage::Activations);
    let mut bound = vec![(xi, xb)];
    bound.extend(weights);
    execute(be, &g, &bound, y, rows * dim)
}

/// Run `g` on `be` with `bound`'s buffers, and read back its `len`-float output `y`.
fn execute(
    be: &VulkanBackend,
    g: &Graph,
    bound: &[(TensorId, Box<dyn Buffer>)],
    y: TensorId,
    len: usize,
) -> Run {
    let plan = be.compile(g).expect("compile");
    let yb: Box<dyn Buffer> = be.alloc(len * 4, BufferUsage::Readback).unwrap();
    let mut binds = Bindings::new();
    for (id, b) in bound {
        binds.bind(*id, b.as_ref());
    }
    binds.bind(y, yb.as_ref());
    let (splits0, cuts0) = (be.work_splits(), be.segment_cuts().work);
    let ranges0 = be.work_split_ranges();
    let t = std::time::Instant::now();
    be.execute(plan.as_ref(), &binds).expect("execute");
    let took = t.elapsed();
    let mut out = vec![0f32; len];
    be.download(yb.as_ref(), bytemuck::cast_slice_mut(&mut out))
        .unwrap();
    assert!(out.iter().all(|v| v.is_finite()), "output is not finite");
    Run {
        y: out,
        splits: be.work_splits() - splits0,
        ranges: be.work_split_ranges() - ranges0,
        work_cuts: be.segment_cuts().work - cuts0,
        dispatches: be.last_forward_dispatches(),
        kernels: be.split_kernels(),
        took,
    }
}

const OFF: (&str, &str) = ("INFR_TUNE", "submit.budget_ms=0");
const TINY: (&str, &str) = ("INFR_TUNE", "submit.budget_ms=1,submit.prior_gflops=1");

/// One case: the bound off and the bound tiny, same graph, same masks; bit-identical, and cut.
fn case(label: &str, masks: &[(&str, &str)], dt: DType, rows: usize, dim: usize) {
    let with = |tune| {
        let mut v = masks.to_vec();
        v.push(tune);
        backend(&v)
    };
    let (Some(off), Some(tiny)) = (with(OFF), with(TINY)) else {
        infr_testkit::note_skip(&"no Vulkan device");
        return;
    };
    let want = run(&off, dt, rows, dim);
    let got = run(&tiny, dt, rows, dim);
    assert_cut_run(label, &want, &got);
}

/// `want` ran with the bound off and `got` under the tiny budget: `got` was cut, into submits of
/// its own, and its output is `want`'s bit for bit.
fn assert_cut_run(label: &str, want: &Run, got: &Run) {
    assert_eq!(
        want.splits, 0,
        "{label}: the bound off still cut a dispatch"
    );
    println!(
        "{label}: {} dispatch(es) cut, {} submit(s) opened by cuts, kernels {:?}",
        got.splits, got.work_cuts, got.kernels
    );
    assert!(got.splits > 0, "{label}: the tiny budget cut nothing");
    assert!(
        got.work_cuts > 0,
        "{label}: the ranges were not given submits of their own"
    );
    // Every range is a dispatch, whichever of the recorder's command buffers it went into: the
    // forward reports the uncut forward's dispatches plus the ranges, less the dispatches the
    // ranges replace. These forwards end in the recorder that made the cuts, so a count taken
    // from its open buffer alone comes out short.
    assert!(want.dispatches > 0, "{label}: no dispatch count reported");
    assert_eq!(
        got.dispatches,
        want.dispatches + got.ranges - got.splits,
        "{label}: the forward reported {} dispatches for {} uncut, {} cut into {} ranges",
        got.dispatches,
        want.dispatches,
        got.splits,
        got.ranges
    );
    let mismatch = got
        .y
        .iter()
        .zip(&want.y)
        .position(|(a, b)| a.to_bits() != b.to_bits());
    assert_eq!(
        mismatch, None,
        "{label}: cut output differs at element {mismatch:?}"
    );
}

/// Matrix kernels and int8 kernels off: the per-row GEMV over a grid of more than 65535
/// workgroups, which `dispatch_wide` lays out in two dimensions (cut by rows of the grid).
#[test]
#[ignore = "requires a Vulkan GPU"]
fn gpu_seam_work_split_gemv_two_dimensional_grid() {
    let masks = [("INFR_COOPMAT", "0"), ("INFR_I8_DOT", "0")];
    case("gemv 2-D", &masks, DType::Q4K, 64, 2048);
}

/// The same GEMV on a grid small enough for one dimension (cut along x). Rows past the
/// multi-row GEMV's eight, so the per-row GEMV runs.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn gpu_seam_work_split_gemv_one_row_grid() {
    let masks = [("INFR_COOPMAT", "0"), ("INFR_I8_DOT", "0")];
    case("gemv 1-D", &masks, DType::Q4K, 16, 2048);
}

/// Matrix kernels off: the int8 GEMMs (the dp4a K-quant GEMM for Q4_K, the dense mmq GEMM for
/// Q8_0) where the device has an int8 dot.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn gpu_seam_work_split_int8_gemm() {
    let masks = [("INFR_COOPMAT", "0")];
    case("int8 q4_k", &masks, DType::Q4K, 192, 2048);
    case("int8 q8_0", &masks, DType::Q8_0, 192, 2048);
}

/// The splitter's kill switch (`submit.initial_dispatches = 0`) turns the work bound off too: it
/// neither cuts a dispatch nor opens a submit, however small the budget, and the output is the
/// unsplit one. The early submit is not the splitter's and stays on, but this forward is too
/// short for it, so it is one submit.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn gpu_seam_work_split_kill_switch_keeps_one_submit() {
    let masks = [("INFR_COOPMAT", "0"), ("INFR_I8_DOT", "0")];
    let with = |extra: &[(&str, &str)]| {
        let mut v = masks.to_vec();
        v.extend_from_slice(extra);
        backend(&v)
    };
    let (Some(off), Some(killed)) = (
        with(&[OFF]),
        with(&[TINY, ("INFR_TUNE", "submit.initial_dispatches=0")]),
    ) else {
        infr_testkit::note_skip(&"no Vulkan device");
        return;
    };
    let want = run(&off, DType::Q4K, 64, 2048);
    let got = run(&killed, DType::Q4K, 64, 2048);
    assert_eq!(
        (got.splits, got.work_cuts),
        (0, 0),
        "the kill switch did not keep the forward in one submit"
    );
    assert_eq!(killed.segment_cuts(), Default::default());
    assert!(
        got.y
            .iter()
            .zip(&want.y)
            .all(|(a, b)| a.to_bits() == b.to_bits())
    );
}

/// Issue 94's class, simulated: wave64 only, no matrix kernels, no int8 dot, and on a discrete
/// card the work estimate that class's own tuning gives the RX 580 (`submit.prior_gflops` 288,
/// its 36 compute units), under the DEFAULT budget. A prefill-sized forward over SmolLM3-3B's
/// feed-forward shapes then has its heaviest GEMVs cut into ranges and its submits closed by
/// work, from the first forward, and its output is bit-identical to the same forward in one
/// submit (the kill switch).
///
/// An integrated GPU is slow for real: its own default tuning is used, and the forward is
/// smaller, because the one-submit reference of the large one is exactly what its watchdog
/// resets (four dispatches of about 3 s each on the Ryzen integrated GPU).
///
/// Wave64 is forced only where the device can pin 64; one that cannot is run as it is when that
/// is slow already, and skipped otherwise (`slow_class_support`).
#[test]
#[ignore = "requires a Vulkan GPU"]
fn gpu_seam_work_split_slow_class_forward_under_the_default_budget() {
    const MASKS: [(&str, &str); 2] = [("INFR_COOPMAT", "0"), ("INFR_I8_DOT", "0")];
    let Some(facts) = backend(&MASKS).map(|be| be.tuning_report().device.clone()) else {
        infr_testkit::note_skip(&"no Vulkan device");
        return;
    };
    let Some(by) = slow_class_support::slow_by(&facts) else {
        return;
    };
    let with = |extra: &[(&str, &str)]| {
        let mut v = MASKS.to_vec();
        if by == SlowBy::Wave64 {
            v.push(("INFR_FORCE_WAVE64", "1"));
        }
        v.extend_from_slice(extra);
        backend(&v)
    };
    let (rows, tuning): (usize, &[(&str, &str)]) = if facts.integrated {
        (64, &[])
    } else {
        (1024, &[("INFR_TUNE", "submit.prior_gflops=288")])
    };
    let (Some(whole), Some(bounded)) = (
        with(&[("INFR_TUNE", "submit.initial_dispatches=0")]),
        with(tuning),
    ) else {
        infr_testkit::note_skip(&"no Vulkan device");
        return;
    };
    let widths = [2048, 22016, 2048, 22016, 2048];
    let want = run_chain(&whole, DType::Q4K, rows, &widths);
    assert_eq!((want.splits, want.work_cuts), (0, 0));
    let t = std::time::Instant::now();
    let got = run_chain(&bounded, DType::Q4K, rows, &widths);
    println!(
        "slow by {by:?}, {rows} rows: first forward {:.0} ms, {} dispatch(es) cut, {} submit(s) \
         opened by the work bound, kernels {:?}, measured GFLOP/s {:?}",
        t.elapsed().as_secs_f64() * 1e3,
        got.splits,
        got.work_cuts,
        got.kernels,
        bounded.work_measured_gflops()
    );
    assert!(got.splits > 0, "no heavy dispatch was cut into ranges");
    assert!(
        got.work_cuts > got.splits,
        "the work bound opened no submit beyond one per cut dispatch"
    );
    let mismatch = got
        .y
        .iter()
        .zip(&want.y)
        .position(|(a, b)| a.to_bits() != b.to_bits());
    assert_eq!(mismatch, None, "bounded output differs at {mismatch:?}");
}

/// The device's own prefill tier, unmasked: the matrix GEMMs on the RX 7900 XTX, the int8 GEMMs
/// on the integrated GPU.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn gpu_seam_work_split_default_tier() {
    case("default q4_k", &[], DType::Q4K, 192, 2048);
    case("default q8_0", &[], DType::Q8_0, 192, 2048);
    case("default f16", &[], DType::F16, 192, 2048);
}

/// Multi-row MoE id-indexed GEMV (`linear_native_id_multi`, `rows > 1`): cut into ranges under
/// the tiny budget, each in its own submit, with bit-identical output to the uncut dispatch.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn gpu_seam_work_split_moe_id_multi() {
    let (Some(off), Some(tiny)) = (backend(&[OFF]), backend(&[TINY])) else {
        infr_testkit::note_skip(&"no Vulkan device");
        return;
    };
    let (rows, n_used, n_experts, in_f, out_f) = (4, 2, 4, 512, 512);
    let stride = in_f * out_f;
    let w_bytes = infr_testkit::synth_weight(DType::Q4K, n_experts * stride, 41);
    let x = infr_testkit::gen_f32(rows * in_f, 5);
    let ids: Vec<u32> = (0..rows * n_used)
        .map(|i| ((i * 3 + 1) % n_experts) as u32)
        .collect();
    let run_moe = |be: &VulkanBackend| {
        let upload = |bytes: &[u8], usage| {
            let b = be.alloc(bytes.len(), usage).unwrap();
            be.upload(b.as_ref(), bytes).unwrap();
            b
        };
        let wb = upload(&w_bytes, BufferUsage::Weights);
        let xb = upload(bytemuck::cast_slice(&x), BufferUsage::Activations);
        let idb = upload(bytemuck::cast_slice(&ids), BufferUsage::Activations);
        let yb = be
            .alloc(rows * n_used * out_f * 4, BufferUsage::Readback)
            .unwrap();
        let (splits0, cuts0) = (be.work_splits(), be.segment_cuts().work);
        let rec = be.recorder().expect("recorder");
        rec.linear_native_id_multi(
            DType::Q4K,
            wb.as_ref(),
            idb.as_ref(),
            n_used,
            stride,
            xb.as_ref(),
            false,
            yb.as_ref(),
            in_f,
            out_f,
            rows,
        );
        rec.finish().expect("finish");
        let mut out = vec![0f32; rows * n_used * out_f];
        be.download(yb.as_ref(), bytemuck::cast_slice_mut(&mut out))
            .unwrap();
        assert!(out.iter().all(|v| v.is_finite()), "output is not finite");
        assert!(out.iter().any(|&v| v != 0.0), "output is all zeros");
        (
            out,
            be.work_splits() - splits0,
            be.segment_cuts().work - cuts0,
            be.split_kernels(),
        )
    };
    let (want_y, want_splits, _, _) = run_moe(&off);
    assert_eq!(
        want_splits, 0,
        "moe id_multi: the bound off still cut a dispatch"
    );
    let (got_y, got_splits, got_cuts, got_kernels) = run_moe(&tiny);
    println!(
        "moe id_multi: {got_splits} dispatch(es) cut, {got_cuts} submit(s) opened by cuts, \
         kernels {got_kernels:?}"
    );
    assert!(got_splits > 0, "moe id_multi: the tiny budget cut nothing");
    assert!(
        got_cuts > 0,
        "moe id_multi: the ranges were not given submits of their own"
    );
    let mismatch = got_y
        .iter()
        .zip(&want_y)
        .position(|(a, b)| a.to_bits() != b.to_bits());
    assert_eq!(
        mismatch, None,
        "moe id_multi: cut output differs at element {mismatch:?}"
    );
}

/// Multi-row subgroup MoE id-indexed GEMV (`native_gemv_id_multi_sg.comp`, `rows > 1`, `Q6_K`
/// inside the `gemv_id_sg` band): cut into ranges under the tiny budget via `Split::WideGrid`,
/// each in its own submit, with bit-identical output to the uncut dispatch.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn gpu_seam_work_split_moe_id_multi_sg() {
    let (Some(off), Some(tiny)) = (backend(&[OFF]), backend(&[TINY])) else {
        infr_testkit::note_skip(&"no Vulkan device");
        return;
    };
    let (rows, n_used, n_experts, in_f, out_f) = (4, 2, 4, 256, 2048);
    let stride = in_f * out_f;
    let w_bytes = infr_testkit::synth_weight(DType::Q6K, n_experts * stride, 43);
    let x = infr_testkit::gen_f32(rows * n_used * in_f, 7);
    let ids: Vec<u32> = (0..rows * n_used)
        .map(|i| ((i * 3 + 1) % n_experts) as u32)
        .collect();
    let run_moe = |be: &VulkanBackend| {
        let upload = |bytes: &[u8], usage| {
            let b = be.alloc(bytes.len(), usage).unwrap();
            be.upload(b.as_ref(), bytes).unwrap();
            b
        };
        let wb = upload(&w_bytes, BufferUsage::Weights);
        let xb = upload(bytemuck::cast_slice(&x), BufferUsage::Activations);
        let idb = upload(bytemuck::cast_slice(&ids), BufferUsage::Activations);
        let yb = be
            .alloc(rows * n_used * out_f * 4, BufferUsage::Readback)
            .unwrap();
        let (splits0, cuts0) = (be.work_splits(), be.segment_cuts().work);
        let rec = be.recorder().expect("recorder");
        rec.linear_native_id_multi(
            DType::Q6K,
            wb.as_ref(),
            idb.as_ref(),
            n_used,
            stride,
            xb.as_ref(),
            true,
            yb.as_ref(),
            in_f,
            out_f,
            rows,
        );
        rec.finish().expect("finish");
        let mut out = vec![0f32; rows * n_used * out_f];
        be.download(yb.as_ref(), bytemuck::cast_slice_mut(&mut out))
            .unwrap();
        assert!(out.iter().all(|v| v.is_finite()), "output is not finite");
        assert!(out.iter().any(|&v| v != 0.0), "output is all zeros");
        (
            out,
            be.work_splits() - splits0,
            be.segment_cuts().work - cuts0,
            be.split_kernels(),
        )
    };
    let (want_y, want_splits, _, _) = run_moe(&off);
    assert_eq!(
        want_splits, 0,
        "moe id_multi_sg: the bound off still cut a dispatch"
    );
    let (got_y, got_splits, got_cuts, got_kernels) = run_moe(&tiny);
    println!(
        "moe id_multi_sg: {got_splits} dispatch(es) cut, {got_cuts} submit(s) opened by cuts, \
         kernels {got_kernels:?}"
    );
    assert!(
        got_splits > 0,
        "moe id_multi_sg: the tiny budget cut nothing"
    );
    assert!(
        got_cuts > 0,
        "moe id_multi_sg: the ranges were not given submits of their own"
    );
    assert!(
        got_kernels
            .iter()
            .any(|k| k.starts_with("native_idm_q6k_sg")),
        "moe id_multi_sg: expected subgroup id kernel in split kernels, got {got_kernels:?}"
    );
    let mismatch = got_y
        .iter()
        .zip(&want_y)
        .position(|(a, b)| a.to_bits() != b.to_bits());
    assert_eq!(
        mismatch, None,
        "moe id_multi_sg: cut output differs at element {mismatch:?}"
    );
}

/// The shape of a chain of latent attention layers, and which of the kernel's optional reads it
/// binds.
#[derive(Clone, Copy)]
struct MlaChain {
    layers: usize,
    rows: usize,
    kv_len: usize,
    heads: usize,
    lora: usize,
    nope: usize,
    rope: usize,
    freq_factors: bool,
    key_bias: bool,
}

/// `q[rows, heads * d] -> Mla -> ... -> Mla -> y[rows, heads * d]` over one latent cache, where
/// `d = nope + rope` is both the query's and the value's width per head, on `be`.
fn run_mla(be: &VulkanBackend, c: MlaChain) -> Run {
    let d = c.nope + c.rope;
    let key_len = c.lora + c.rope;
    let width = c.heads * d;
    // Scaled so a layer's output stays near its input: `wk_b` and `wv_b` sum over `nope` and
    // `lora` terms.
    let noise = |n: usize, seed: usize, scale: f32| -> Vec<f32> {
        infr_testkit::gen_f32(n, seed)
            .iter()
            .map(|v| v * scale)
            .collect()
    };
    let upload = |bytes: &[u8], usage| {
        let b = be.alloc(bytes.len(), usage).unwrap();
        be.upload(b.as_ref(), bytes).unwrap();
        b
    };
    let mut g = Graph::new();
    let q = g.input(TensorDesc::new(vec![c.rows, width], DType::F32));
    let k = g.input(TensorDesc::new(vec![c.kv_len, key_len], DType::F16));
    let wk = g.weight(TensorDesc::new(vec![c.heads, c.lora * c.nope], DType::F32));
    let wv = g.weight(TensorDesc::new(vec![c.heads, c.lora * d], DType::F32));
    let y = g.output(TensorDesc::new(vec![c.rows, width], DType::F32));
    let mut bound = vec![
        (
            q,
            upload(
                bytemuck::cast_slice(&noise(c.rows * width, 5, 1.0)),
                BufferUsage::Activations,
            ),
        ),
        (
            k,
            upload(
                &infr_testkit::f16_bytes(&noise(c.kv_len * key_len, 7, 1.0)),
                BufferUsage::Activations,
            ),
        ),
        (
            wk,
            upload(
                bytemuck::cast_slice(&noise(
                    c.heads * c.lora * c.nope,
                    11,
                    (c.nope as f32).sqrt().recip(),
                )),
                BufferUsage::Weights,
            ),
        ),
        (
            wv,
            upload(
                bytemuck::cast_slice(&noise(
                    c.heads * c.lora * d,
                    13,
                    (c.lora as f32).sqrt().recip(),
                )),
                BufferUsage::Weights,
            ),
        ),
    ];
    let mut optional = |g: &mut Graph, shape: Vec<usize>, values: Vec<f32>| {
        let id = g.input(TensorDesc::new(shape, DType::F32));
        let b = upload(bytemuck::cast_slice(&values), BufferUsage::Activations);
        bound.push((id, b));
        id
    };
    let freq_factors = c.freq_factors.then(|| {
        let ff = (0..c.rope / 2).map(|p| 1.0 + p as f32 / 16.0).collect();
        optional(&mut g, vec![c.rope / 2], ff)
    });
    let key_bias = c.key_bias.then(|| {
        let bias = noise(c.rows * c.kv_len, 17, 1.0);
        optional(&mut g, vec![c.rows, c.kv_len], bias)
    });
    let mut src = q;
    for l in 0..c.layers {
        let dst = if l + 1 == c.layers {
            y
        } else {
            g.internal(TensorDesc::new(vec![c.rows, width], DType::F32))
        };
        g.push(Op::Mla {
            q: src,
            k_cache: k,
            wk_b: wk,
            wv_b: wv,
            dst,
            rows: c.rows as u32,
            kv_len: c.kv_len as u32,
            n_head: c.heads as u32,
            q_head_dim: d as u32,
            kv_lora_rank: c.lora as u32,
            qk_nope_dim: c.nope as u32,
            qk_rope_dim: c.rope as u32,
            v_head_dim: d as u32,
            scale: (d as f32).sqrt().recip(),
            mask: AttnMask::Causal,
            pos: c.kv_len.saturating_sub(c.rows) as u32,
            theta: 10_000.0,
            freq_factors,
            key_bias,
            sinks: None,
        });
        src = dst;
    }
    execute(be, &g, &bound, y, c.rows * width)
}

/// Latent attention under the tiny budget, on every build a graph can reach (the subgroup and
/// the scalar kernel, each with and without the YaRN divisors and the score mask): a two-layer
/// prefill, cut between rows; one row as a decode step records it, cut between heads; and one
/// layer of more (row, head) workgroups than one grid side may hold, which must still be cut
/// into a range per row. The subgroup builds are skipped where their width cannot be pinned.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn gpu_seam_work_split_mla_chain() {
    let base = MlaChain {
        layers: 2,
        rows: 8,
        kv_len: 32,
        heads: 20,
        lora: 64,
        nope: 32,
        rope: 32,
        freq_factors: false,
        key_bias: false,
    };
    // Past 65535 workgroups, and small in each so the uncut run is short on any device. One
    // layer: a second would be estimated from what the first one's ranges measured.
    let many = MlaChain {
        layers: 1,
        rows: 64,
        heads: 1100,
        lora: 8,
        nope: 8,
        rope: 8,
        ..base
    };
    // The ranges the cut run must have, where the estimate asks for more than there are rows.
    let shapes = [
        ("prefill", base, None),
        ("one row", MlaChain { rows: 1, ..base }, None),
        ("many groups", many, Some(many.rows as u64)),
    ];
    let Some(sg_width_open) = backend(&[]).map(|be| {
        let caps = be.capabilities();
        // Matches `kernels::mla_sg_tier`'s subgroup-size-control gate.
        caps.subgroup_min > 0 && caps.subgroup_max >= 4
    }) else {
        infr_testkit::note_skip(&"no Vulkan device");
        return;
    };
    for sg in [true, false] {
        if sg && !sg_width_open {
            infr_testkit::note_skip(
                &"the subgroup builds, this device lacks subgroup size control",
            );
            continue;
        }
        let pin = format!("submit.budget_ms=0,mla.sg_enabled={sg}");
        let cut = format!("{},mla.sg_enabled={sg}", TINY.1);
        for (shape, chain, ranges) in shapes {
            for (freq_factors, key_bias) in
                [(false, false), (true, false), (false, true), (true, true)]
            {
                let chain = MlaChain {
                    freq_factors,
                    key_bias,
                    ..chain
                };
                let mut kernel = String::from(if sg { "mla_sg" } else { "mla" });
                if freq_factors {
                    kernel.push_str("_ff");
                }
                if key_bias {
                    kernel.push_str("_bias");
                }
                let label = format!("{kernel} {shape}");
                // A fresh backend for the cut run: one that has timed the kernel would
                // estimate from that, and cut nothing.
                let (Some(off), Some(tiny)) = (
                    backend(&[("INFR_TUNE", &pin)]),
                    backend(&[("INFR_TUNE", &cut)]),
                ) else {
                    infr_testkit::note_skip(&"no Vulkan device");
                    return;
                };
                let want = run_mla(&off, chain);
                let got = run_mla(&tiny, chain);
                assert_cut_run(&label, &want, &got);
                assert!(
                    got.kernels.contains(&kernel.as_str()),
                    "{label}: {kernel} was not among the cut kernels {:?}",
                    got.kernels
                );
                if let Some(ranges) = ranges {
                    assert_eq!(got.ranges, ranges, "{label}: ranges of the cut dispatch");
                }
            }
        }
    }
}

/// The GPU work [`gpu_seam_work_split_mla_default_settings`] aims its forward at, counted from a
/// layer timed alone, which reads higher than a layer in a chain: enough for the chain to pass
/// the watchdog's limit of about 2 s.
const MLA_TARGET: std::time::Duration = std::time::Duration::from_secs(4);

/// A chain of latent attention layers at GLM-4.7-Flash's head dimensions, sized from short
/// probe runs to [`MLA_TARGET`] of GPU work, completes under the default settings in
/// several submits. In one submit the driver resets the queue.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn gpu_seam_work_split_mla_default_settings() {
    let Some(be) = backend(&[]) else {
        infr_testkit::note_skip(&"no Vulkan device");
        return;
    };
    let chain = |layers, rows| MlaChain {
        layers,
        rows,
        kv_len: 512,
        heads: 20,
        lora: 512,
        nope: 192,
        rope: 64,
        freq_factors: false,
        key_bias: false,
    };
    // The second of two runs, so pipeline creation is not in it.
    let time = |c| {
        run_mla(&be, c);
        run_mla(&be, c).took
    };
    // A layer of about 150 ms, from a probe small enough for the slowest part.
    let probe = time(chain(1, 8));
    let rows = (8.0 * 0.15 / probe.as_secs_f64()).clamp(8.0, 512.0) as usize;
    let layer = time(chain(1, rows));
    let layers = (MLA_TARGET.as_secs_f64() / layer.as_secs_f64())
        .ceil()
        .clamp(2.0, 128.0) as usize;
    let got = run_mla(&be, chain(layers, rows));
    println!(
        "{layers} layers of {rows} rows: {:.0} ms ({:.0} ms a layer alone), {} submit(s) opened \
         by the work bound",
        got.took.as_secs_f64() * 1e3,
        layer.as_secs_f64() * 1e3,
        got.work_cuts
    );
    assert!(got.work_cuts > 0, "the work bound opened no submit");
    if got.took < std::time::Duration::from_secs(2) {
        println!("this device was too fast to prove that one submit would have been reset");
    }
}
