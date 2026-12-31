//! Dispatch grids and device limits: the 2-D split of a wide grid, the grids refused past a
//! limit, and the refusals and descriptor behaviour of the recorder's core.

use super::*;
use crate::spec::Shape;

/// `Recorder::vkb` refuses to bind a resident-BDA sub-tensor whose range passes the device's
/// `maxStorageBufferRange` — a VUID violation whose consequence is whatever the driver does
/// with the descriptor — and binds the same tensor once the limit covers it.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn vkb_refuses_a_sub_tensor_past_the_storage_range() {
    let be = be_with(|_| {});
    let w = be.bda_weight_alloc_for_test(4096).unwrap();
    let bind_at = |cap: u64| {
        VKB_RANGE_MAX_BYTES.with(|c| c.set(Some(cap)));
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            Recorder::vkb(w.as_ref()).range
        }));
        VKB_RANGE_MAX_BYTES.with(|c| c.set(None));
        r
    };
    assert_eq!(bind_at(4096).expect("a range within the limit binds"), 4096);
    let err = bind_at(1024).expect_err("a range past the limit must be refused");
    let msg = err.downcast_ref::<String>().map_or_default(String::as_str);
    assert!(msg.contains("maxStorageBufferRange (1024)"), "{msg}");
}

/// A kernel refused at build comes back as one that did not build, with the refusal kept by
/// name, and nothing of it is cached: the next request for it builds, as do other kernels.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn a_refused_kernel_is_not_cached() {
    let be = be_with(|_| {});
    let floor = crate::caps::KernelLimits {
        workgroup_invocations: 128,
        workgroup_size: [128, 128, 64],
        ..be.shared.kernel_limits
    };
    let norm = |name, spv: &[u32]| {
        be.kernel_params(name, spv, 3, 12, Recorder::declared_params_of(&be, spv))
    };
    let wide = || norm("rmsnorm_wide", crate::kernels::rmsnorm_wide_spv());
    crate::TEST_KERNEL_LIMITS.with(|l| l.set(Some(floor)));
    let refused = wide();
    crate::TEST_KERNEL_LIMITS.with(|l| l.set(None));
    let narrow = norm("rmsnorm", crate::kernels::rmsnorm_spv());
    assert!(
        refused.is_unbuilt(),
        "a 1024-wide kernel on a 128-wide device must be refused"
    );
    let why = be.build_error(&refused).to_string();
    assert!(why.contains("rmsnorm_wide"), "{why}");
    assert!(!narrow.is_unbuilt(), "another kernel must still build");
    assert!(
        !wide().is_unbuilt(),
        "the refused build must not stay in the cache"
    );
}

/// A recording for replay that asked for a kernel that did not build is not kept: finishing it
/// returns the build's error.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn a_recording_with_an_unbuilt_kernel_is_not_kept_for_replay() {
    let be = be_with(|_| {});
    let y = be.alloc(64 * 4, BufferUsage::Activations).unwrap();
    crate::TEST_KERNEL_FAIL.with(|k| k.set(Some("scale")));
    let rec = be.recorder_persistent().unwrap();
    rec.scale(y.as_ref(), 2.0, 64);
    crate::TEST_KERNEL_FAIL.with(|k| k.set(None));
    let why = rec
        .finish_record()
        .err()
        .expect("the recording must be refused")
        .to_string();
    assert!(
        why.contains("planted build failure of kernel \"scale\""),
        "{why}"
    );
}

/// An indirect dispatch of a kernel that did not build records nothing and fails the recording.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn an_indirect_dispatch_of_an_unbuilt_kernel_fails_the_recording() {
    let be = be_with(|_| {});
    let y = be.alloc(64 * 4, BufferUsage::Activations).unwrap();
    let args = be.alloc(12, BufferUsage::Activations).unwrap();
    crate::TEST_KERNEL_FAIL.with(|k| k.set(Some("scale")));
    let k = be.kernel("scale", crate::kernels::scale_spv(), 1, 8);
    crate::TEST_KERNEL_FAIL.with(|k| k.set(None));
    let rec = be.recorder().unwrap();
    let bound = [Recorder::vkb(y.as_ref())];
    let args = Recorder::vk_handle(args.as_ref());
    // SAFETY: nothing is recorded for a kernel that did not build.
    unsafe { rec.dispatch_indirect(k, &bound, 1, &[0; 8], args, 0) };
    assert_eq!(rec.dispatches(), 0, "the dispatch was recorded");
    let why = rec.take_failure().expect_err("the recording must fail");
    rec.discard().unwrap();
    assert!(why.to_string().contains("\"scale\""), "{why}");
}

/// Without push descriptors every dispatch allocates a set. A failed allocation fails the
/// recording, for a direct and an indirect dispatch, and the backend records the next one.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn a_failed_descriptor_set_allocation_fails_the_recording() {
    let be = be_with(|v| v.push_desc = false);
    let y = be.alloc(64 * 4, BufferUsage::Activations).unwrap();
    let args = be.alloc(12, BufferUsage::Activations).unwrap();
    let k = be.kernel("scale", crate::kernels::scale_spv(), 1, 8);
    for indirect in [false, true] {
        let rec = be.recorder().unwrap();
        crate::TEST_DESC_SETS_LEFT.with(|n| n.set(Some(0)));
        if indirect {
            let bound = [Recorder::vkb(y.as_ref())];
            let args = Recorder::vk_handle(args.as_ref());
            // SAFETY: the set allocation fails, so no dispatch is recorded.
            unsafe { rec.dispatch_indirect(k, &bound, 1, &[0; 8], args, 0) };
        } else {
            rec.scale(y.as_ref(), 2.0, 64);
        }
        crate::TEST_DESC_SETS_LEFT.with(|n| n.set(None));
        let why = rec.finish().expect_err("the recording failed").to_string();
        assert!(why.contains("descriptor set"), "{why}");
    }
    let rec = be.recorder().unwrap();
    rec.scale(y.as_ref(), 2.0, 64);
    rec.finish().expect("the next recording must run");
}

/// A device whose compute limits sit at Vulkan's floor cannot run `rmsnorm_wide`'s workgroup;
/// the pipeline build refuses it by name, before any Vulkan object exists, rather than handing
/// the driver a module the spec forbids on that device.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn a_workgroup_past_the_device_limit_is_refused_by_name() {
    let be = be_with(|_| {});
    let floor = crate::caps::KernelLimits {
        workgroup_invocations: 128,
        workgroup_size: [128, 128, 64],
        ..be.shared.kernel_limits
    };
    let spv = crate::kernels::rmsnorm_wide_spv();
    let err = crate::compute_kernel::try_make_compute_kernel(
        &be.shared.device,
        be.shared.pipeline_cache,
        "rmsnorm_wide",
        spv,
        3,
        12,
        Shape::Params(Recorder::declared_params_of(&be, spv)),
        be.shared.push_descriptor.is_some(),
        floor,
        false,
        be.shared.wave64,
    )
    .err()
    .expect("a 1024-wide workgroup on a 128-wide device must be refused")
    .to_string();
    assert!(
        err.contains("rmsnorm_wide") && err.contains("maxComputeWorkGroupSize[x]"),
        "{err}"
    );
}

/// A pinned kernel built for a device that cannot require a size has none chained, and one built
/// for this device has one exactly where its driver lists compute in
/// `requiredSubgroupSizeStages`. `rmsnorm`'s width of 256 holds whole subgroups at any width, so
/// building it unpinned is valid on a card with a range of them; it is never dispatched.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn no_size_is_required_of_a_device_that_cannot_require_one() {
    let be = be_with(|_| {});
    let spv = crate::kernels::rmsnorm_spv();
    let params = Recorder::declared_params_of(&be, spv);
    let width = params.sg;
    let required = |limits| {
        let k = crate::compute_kernel::try_make_compute_kernel(
            &be.shared.device,
            be.shared.pipeline_cache,
            "rmsnorm",
            spv,
            3,
            12,
            Shape::Params(params),
            be.shared.push_descriptor.is_some(),
            limits,
            false,
            be.shared.wave64,
        )
        .expect("rmsnorm must build");
        let pin = k.pin.expect("a pinned kernel");
        // SAFETY: built on this device just above, never bound or submitted, and dropped here.
        unsafe { crate::compute_kernel::destroy_compute_kernel(&be.shared.device, &k) };
        pin.required_size()
    };

    let mut control = vk::PhysicalDeviceSubgroupSizeControlProperties::default();
    let mut props = vk::PhysicalDeviceProperties2::default().push_next(&mut control);
    // SAFETY: the backend's physical device, on its instance; the chained struct is a local, and
    // a device the backend opened has subgroup size control.
    unsafe {
        be.shared
            .instance
            .get_physical_device_properties2(be.shared.physical_device, &mut props)
    };
    let can = control
        .required_subgroup_size_stages
        .contains(vk::ShaderStageFlags::COMPUTE);
    assert_eq!(required(be.shared.kernel_limits), can.then_some(width));
    let cannot = crate::caps::KernelLimits {
        unrequired_subgroup_size: Some(width),
        ..be.shared.kernel_limits
    };
    assert_eq!(required(cannot), None);
}

/// Every flat elementwise dispatcher must go through `dispatch_wide`, and its shader must
/// recover the flat index from the 2-D grid: a grid past `maxComputeWorkGroupCount[0]` is
/// otherwise rejected or truncated by a driver that enforces the guaranteed minimum (ANV).
/// With the split point lowered so these small grids split, each op must take the split and
/// write exactly the bytes the unsplit grid writes. Every buffer carries `GUARD` sentinel bytes
/// past its declared size, which must come back unchanged from both runs: a padding workgroup
/// of the split grid that wrote past the logical end of an output sized to it lands there.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn elementwise_ops_split_wide_grids() {
    use infr_core::DType;
    use std::cell::Cell;
    // Lowered split point. `n_split > 0` below proves each case's grid exceeded it.
    const SPLIT_AT: u32 = 3;
    // Not a multiple of the workgroup width or of `SPLIT_AT`, so the split grid has a ragged
    // last workgroup and padding workgroups after it.
    const N: usize = 64 * 10 + 5;
    // Row-shaped cases. `attention` takes ROWS tokens of W heads: one thread per (token, head)
    // pair in `ATTENTION_WG`-wide workgroups, so its grid is N threads like the elementwise
    // kernels'. Both runs here use one grid, so a grid sized short of the pairs leaves the same
    // rows unwritten in both and passes: `rope_recorder_matches_host` and
    // `attention_recorder_matches_host` hold the sizing to a host reference.
    const ROWS: usize = 5;
    const W: usize = 129;
    const _: () = assert!(ROWS * W == N);
    // The 256-wide kernels need more elements for a grid of the same width.
    const N256: usize = 256 * 10 + 5;
    // Block-per-thread KV quantizers: one thread per 32- or 128-element block.
    const NQ4: usize = 32 * N;
    const NT: usize = 128 * N;
    // One workgroup per 32-element block.
    const NQ8: usize = 32 * 11;
    // `quant_q8`: QUANT_Q8_BLOCKS_PER_WG blocks per workgroup, the last workgroup ragged.
    const NQ8B: usize = 32 * (QUANT_Q8_BLOCKS_PER_WG * 4 + 3);
    // Weight-before Q8 SiLU grid cases: `rows * nff` elements with nff a multiple of the Q8
    // kernel's 32-element block, wide enough that the split grid exceeds `SPLIT_AT`.
    const WB_ROWS: usize = 5;
    const WB_W: usize = 64;
    const NQWB: usize = WB_ROWS * WB_W;
    // Workgroup-per-unit kernels (rope, attn_kv, qk_norm_rope, native_gemv_bf16_anyk).
    const HD: usize = 64;
    const UNITS: usize = 5;
    // `native_gemv_f32_mo` outputs.
    const N_MO: usize = 4 * 10 + 3;
    // `hadamard`: a workgroup per chunk of blocks, three blocks per row, so the last chunk
    // is ragged.
    const HAD_BLOCK: usize = 64;
    const HAD_N: usize = 3 * HAD_BLOCK;
    // `deltanet_gates_seq` runs one thread per (row, value head) in 256-wide workgroups.
    const DN_ROWS: usize = 3 * 256 / 4 + 1;
    // Sentinel bytes after every buffer's declared size.
    const GUARD: usize = 1024;
    const SENTINEL: u32 = 0xDEAD_BEEF;

    enum Fill {
        Data,
        Zero,
        // `i` at word `i`: distinct expert ids and offsets for `moe_bucket_scatter`.
        Iota,
    }
    use BufferUsage::{Activations as Act, KvCache as Kv};
    type Op = Box<dyn Fn(&Recorder, &[&dyn Buffer])>;
    type Bufs = Vec<(usize, Fill, BufferUsage)>;
    let f = |n: usize| (n * 4, Fill::Data, Act);
    let mut cases: Vec<(&str, Bufs, Op)> = vec![
        (
            "add",
            vec![f(N256), f(N256), f(N256)],
            Box::new(|r, b| r.add(b[0], b[1], b[2], N256)),
        ),
        (
            "add_scaled",
            vec![f(N), f(N)],
            Box::new(|r, b| r.add_scaled(b[0], b[1], 0.5, N)),
        ),
        ("scale", vec![f(N)], Box::new(|r, b| r.scale(b[0], 1.5, N))),
        (
            "softcap",
            vec![f(N256), f(N256)],
            Box::new(|r, b| r.softcap(b[0], b[1], 2.0, N256)),
        ),
        (
            "add_bias",
            vec![f(N), f(W), f(N)],
            Box::new(|r, b| r.add_bias(b[0], b[1], b[2], ROWS, W)),
        ),
        (
            "mul_vec",
            vec![f(N), f(W), f(N)],
            Box::new(|r, b| r.mul_vec(b[0], b[1], b[2], ROWS, W)),
        ),
        (
            "hadamard",
            vec![f(ROWS * HAD_N), f(HAD_N), f(ROWS * HAD_N)],
            Box::new(|r, b| {
                r.hadamard(b[0], b[1], b[2], ROWS, HAD_N, HAD_BLOCK, true, None)
                    .unwrap()
            }),
        ),
        (
            "attn_temp",
            vec![f(N), f(N)],
            Box::new(|r, b| {
                r.attn_temp(b[0], b[1], None, ROWS, W, 5, 2, 0.1, 1)
                    .unwrap()
            }),
        ),
        (
            "attn_temp_dyn",
            vec![f(N), f(2), f(N)],
            Box::new(|r, b| {
                r.attn_temp(b[0], b[2], Some(b[1]), ROWS, W, 0, 2, 0.1, 1)
                    .unwrap()
            }),
        ),
        (
            "ssmax",
            vec![f(N256), f(4), f(4), f(N256)],
            Box::new(|r, b| {
                r.ssmax(b[0], b[1], b[2], b[3], None, 1, 4, N256 / 4, 5)
                    .unwrap()
            }),
        ),
        (
            "ssmax_dyn",
            vec![f(N256), f(4), f(4), f(2), f(N256)],
            Box::new(|r, b| {
                r.ssmax(b[0], b[1], b[2], b[4], Some(b[3]), 1, 4, N256 / 4, 0)
                    .unwrap()
            }),
        ),
        (
            "moe_shared_expert_add",
            vec![f(N), f(N), f(ROWS), f(N), f(N)],
            Box::new(|r, b| {
                r.moe_shared_expert_add(b[0], b[1], Some(b[2]), Some((b[3], true)), b[4], ROWS, W)
                    .unwrap()
            }),
        ),
        (
            "add_scaled_id",
            vec![f(N), f(4), f(N)],
            Box::new(|r, b| r.add_scaled_id(b[0], b[1], 2, b[2], N)),
        ),
        (
            "silu_mul",
            vec![f(N), f(N), f(N)],
            Box::new(|r, b| r.silu_mul(b[0], b[1], b[2], N, None)),
        ),
        (
            "silu_mul_post_clamp",
            vec![f(N), f(N), f(N)],
            Box::new(|r, b| {
                r.silu_mul(
                    b[0],
                    b[1],
                    b[2],
                    N,
                    Some(infr_core::graph::SwigluClamp::PostAct(1.5)),
                )
            }),
        ),
        (
            "silu_mul_weight_before",
            vec![f(N), f(N), f(ROWS), f(N)],
            Box::new(|r, b| r.silu_mul_weight_before(b[0], b[1], b[2], b[3], N, W, None)),
        ),
        (
            "silu_mul_q8_weight_before",
            vec![
                f(NQWB),
                f(NQWB),
                f(WB_ROWS),
                f(NQWB),
                f(NQWB),
                f(NQWB),
                f(NQWB),
            ],
            Box::new(|r, b| {
                r.silu_mul_q8_weight_before(
                    b[0], b[1], b[2], b[3], b[4], b[5], b[6], NQWB, WB_W, None,
                )
            }),
        ),
        (
            "gelu_mul_off",
            vec![f(N), f(N), f(N)],
            Box::new(|r, b| r.gelu_mul_off(b[0], b[1], 0, 0, N, 0, 0, 0, b[2], N)),
        ),
        (
            "silu_mul_fused",
            vec![f(2 * N), f(N)],
            Box::new(|r, b| r.silu_mul_fused(b[0], b[1], ROWS, W, None)),
        ),
        (
            "silu_mul_fused_weight_before",
            vec![f(2 * N), f(ROWS), f(N)],
            Box::new(|r, b| r.silu_mul_fused_weight_before(b[0], b[1], b[2], ROWS, W, None)),
        ),
        (
            "silu_mul_fused_q8_weight_before",
            vec![f(2 * NQWB), f(WB_ROWS), f(NQWB), f(NQWB), f(NQWB), f(NQWB)],
            Box::new(|r, b| {
                r.silu_mul_fused_q8_weight_before(
                    b[0], b[1], b[2], b[3], b[4], b[5], WB_ROWS, WB_W, None,
                )
            }),
        ),
        (
            "gelu_mul_fused",
            vec![f(2 * N), f(N)],
            Box::new(|r, b| r.gelu_mul_fused(b[0], b[1], ROWS, W, None)),
        ),
        (
            "relu2_mul",
            vec![f(N), f(N), f(N)],
            Box::new(|r, b| r.relu2_mul(b[0], b[1], b[2], N)),
        ),
        (
            "relu2_mul_fused",
            vec![f(2 * N), f(N)],
            Box::new(|r, b| r.relu2_mul_fused(b[0], b[1], ROWS, W)),
        ),
        (
            "mul_sigmoid",
            vec![f(N), f(N), f(N)],
            Box::new(|r, b| r.mul_sigmoid(b[0], b[1], b[2], N, 0, 0, 0)),
        ),
        (
            "copy_strided",
            vec![f(N256), f(N256)],
            Box::new(|r, b| r.copy_strided(b[0], b[1], 5, 513, 0, 513, 0, 513)),
        ),
        (
            "gather_i32",
            vec![f(W), (ROWS * 4, Fill::Zero, Act), f(N)],
            Box::new(|r, b| r.gather_i32(b[0], b[1], b[2], ROWS, W)),
        ),
        (
            "hyper_pre",
            vec![f(N * 2), f(ROWS * 2), f(N)],
            Box::new(|r, b| r.hyper_pre(b[0], b[1], b[2], ROWS as u32, 2, W as u32)),
        ),
        (
            "hyper_post",
            vec![f(N), f(N * 2), f(ROWS * 2), f(ROWS * 4), f(N * 2)],
            Box::new(|r, b| r.hyper_post(b[0], b[1], b[2], b[3], b[4], ROWS as u32, 2, W as u32)),
        ),
        (
            "hyper_mix_indep",
            vec![f(N * 2), f(2), f(4), f(N), f(N)],
            Box::new(|r, b| {
                r.hyper_mix_indep(b[0], b[1], b[2], b[3], b[4], (N / 2) as u32, 2, 1e-6, 2.0)
                    .unwrap()
            }),
        ),
        (
            "hyper_pre_gated",
            vec![f(N256 * 2), f(N256 * 2), f(N256)],
            Box::new(|r, b| {
                r.hyper_pre_gated(b[0], b[1], b[2], 1, 2, N256 as u32)
                    .unwrap()
            }),
        ),
        (
            "hyper_post_indep",
            vec![f(N256), f(N256 * 2), f(2), f(N256 * 2)],
            Box::new(|r, b| {
                r.hyper_post_indep(b[0], b[1], b[2], b[3], 1, 2, N256 as u32, false)
                    .unwrap()
            }),
        ),
        (
            "hyper_post_gated",
            vec![f(N256), f(N256 * 2), f(2), f(N256 * 2)],
            Box::new(|r, b| {
                r.hyper_post_indep(b[0], b[1], b[2], b[3], 1, 2, N256 as u32, true)
                    .unwrap()
            }),
        ),
        (
            "silu",
            vec![f(N256), f(N256)],
            Box::new(|r, b| r.silu(b[0], b[1], N256 as u32)),
        ),
        (
            "ple_gate",
            vec![f(16 * W), f(16 * W), f(8 * W), f(2 * W), f(8), f(16 * W)],
            Box::new(|r, b| {
                r.ple_gate(
                    b[0],
                    b[1],
                    b[2],
                    Some(b[3]),
                    Some(b[4]),
                    b[5],
                    8,
                    2,
                    W as u32,
                    true,
                )
                .unwrap()
            }),
        ),
        (
            "moe_weight_scale",
            vec![f(N), f(ROWS)],
            Box::new(|r, b| r.moe_weight_scale(b[0], b[1], ROWS, W)),
        ),
        (
            "swiglu_oai_mul",
            vec![f(N), f(N), f(W), f(W), (ROWS * 4, Fill::Zero, Act), f(N)],
            Box::new(|r, b| {
                let bias = ActBias {
                    gate: Some(b[2]),
                    up: Some(b[3]),
                    row_expert: Some(b[4]),
                };
                r.swiglu_oai_mul(GateUp::Split(b[0], b[1]), bias, b[5], None, ROWS, W)
                    .unwrap()
            }),
        ),
        (
            "swiglu_oai_mul_fused",
            vec![f(2 * N), f(W), f(W), (ROWS * 4, Fill::Zero, Act), f(N)],
            Box::new(|r, b| {
                let bias = ActBias {
                    gate: Some(b[1]),
                    up: Some(b[2]),
                    row_expert: Some(b[3]),
                };
                r.swiglu_oai_mul(GateUp::Fused(b[0]), bias, b[4], None, ROWS, W)
                    .unwrap()
            }),
        ),
        (
            "swiglu_oai_mul_q8",
            vec![
                f(NQWB),
                f(NQWB),
                f(WB_W),
                f(WB_W),
                (WB_ROWS * 4, Fill::Zero, Act),
                f(NQWB),
                f(NQWB),
                f(NQWB),
                f(NQWB),
            ],
            Box::new(|r, b| {
                let bias = ActBias {
                    gate: Some(b[2]),
                    up: Some(b[3]),
                    row_expert: Some(b[4]),
                };
                let q8 = Q8Out {
                    qa: b[6],
                    dact: b[7],
                    sact: b[8],
                };
                let gate_up = GateUp::Split(b[0], b[1]);
                r.swiglu_oai_mul(gate_up, bias, b[5], Some(q8), WB_ROWS, WB_W)
                    .unwrap()
            }),
        ),
        (
            "swiglu_oai_mul_fused_q8",
            vec![
                f(2 * NQWB),
                f(WB_W),
                f(WB_W),
                (WB_ROWS * 4, Fill::Zero, Act),
                f(NQWB),
                f(NQWB),
                f(NQWB),
                f(NQWB),
            ],
            Box::new(|r, b| {
                let bias = ActBias {
                    gate: Some(b[1]),
                    up: Some(b[2]),
                    row_expert: Some(b[3]),
                };
                let q8 = Q8Out {
                    qa: b[5],
                    dact: b[6],
                    sact: b[7],
                };
                let gate_up = GateUp::Fused(b[0]);
                r.swiglu_oai_mul(gate_up, bias, b[4], Some(q8), WB_ROWS, WB_W)
                    .unwrap()
            }),
        ),
        (
            "moe_scatter_reduce_bias",
            vec![
                f(W),
                f(1),
                (ROWS * 2 * 4, Fill::Zero, Act),
                f(W),
                (ROWS * 2 * 4, Fill::Zero, Act),
                f(N),
            ],
            Box::new(|r, b| {
                let down = DownBias {
                    bias: b[3],
                    ids: b[4],
                };
                r.moe_scatter_reduce_bias(b[0], b[1], b[2], down, None, b[5], ROWS, W, 2)
            }),
        ),
        (
            "moe_scatter_reduce",
            vec![f(W), f(1), (ROWS * 2 * 4, Fill::Zero, Act), f(N)],
            Box::new(|r, b| r.moe_scatter_reduce(b[0], b[1], b[2], b[3], ROWS, W, 2, false)),
        ),
        (
            "moe_bucket_count",
            vec![(N * 4, Fill::Zero, Act), (4, Fill::Zero, Act)],
            Box::new(|r, b| r.moe_bucket_count(b[0], b[1], N)),
        ),
        (
            "quant_q8",
            vec![f(NQ8B), f(NQ8B), f(NQ8B), f(NQ8B)],
            Box::new(|r, b| r.quant_q8(b[0], b[1], b[2], b[3], 1, NQ8B)),
        ),
        (
            "quant_q8_gather",
            vec![f(NQ8B), (4, Fill::Zero, Act), f(NQ8B), f(NQ8B), f(NQ8B)],
            Box::new(|r, b| r.quant_q8_gather(b[0], b[1], b[2], b[3], b[4], 1, NQ8B)),
        ),
        (
            "store_f16_off",
            vec![f(N), f(N)],
            Box::new(|r, b| r.store_f16_off(b[0], b[1], N, 0, 0)),
        ),
        (
            "store_kv_dense",
            vec![f(N), (N * 4, Fill::Data, Kv)],
            Box::new(|r, b| r.store_kv_dense(DType::F32, b[0], b[1], N, 0, false)),
        ),
        (
            "quant_kv",
            vec![f(NQ4), (NQ4, Fill::Data, Kv)],
            Box::new(|r, b| r.quant_kv(DType::Q4_0, b[0], b[1], NQ4, 0, false)),
        ),
        (
            "dequant_kv_f16",
            vec![(NQ4, Fill::Data, Kv), f(NQ4)],
            Box::new(|r, b| r.dequant_kv_f16(DType::Q4_0, b[0], b[1], NQ4)),
        ),
        (
            "dequant_q8_f16",
            vec![(N * 8, Fill::Data, Kv), f(N)],
            Box::new(|r, b| r.dequant_q8_f16(b[0], b[1], N, N * 4)),
        ),
        (
            "quant_turbo",
            vec![f(NT), (NT, Fill::Data, Kv)],
            Box::new(|r, b| r.quant_turbo(DType::Turbo3, b[0], b[1], NT, 0, false)),
        ),
        (
            "dequant_turbo_f16",
            vec![(NT, Fill::Data, Kv), f(NT)],
            Box::new(|r, b| r.dequant_turbo_f16(DType::Turbo3, b[0], b[1], NT)),
        ),
        (
            "store_q8",
            vec![f(NQ8), (NQ8 * 17 / 16, Fill::Data, Kv)],
            Box::new(|r, b| r.store_q8(b[0], b[1], NQ8, 0, NQ8, false, 0)),
        ),
        (
            "store_q8_dyn",
            vec![
                f(NQ8),
                (8, Fill::Zero, Act),
                (NQ8 * 17 / 16, Fill::Data, Kv),
            ],
            Box::new(|r, b| r.store_q8_dyn(b[0], b[1], b[2], NQ8, NQ8, false)),
        ),
        (
            "store_f16_off_at",
            vec![f(N), (N * 2, Fill::Data, Kv)],
            Box::new(|r, b| {
                let a = b[1].device_addr().unwrap();
                r.store_f16_off_at(b[0], b[1], a, N, 0, 0)
            }),
        ),
        (
            "store_f16_dyn_at",
            vec![f(N), (8, Fill::Zero, Act), (N * 2, Fill::Data, Kv)],
            Box::new(|r, b| {
                let a = b[2].device_addr().unwrap();
                r.store_f16_dyn_at(b[0], b[1], b[2], a, N, 1)
            }),
        ),
        (
            "store_f16_f16_dyn_at",
            vec![
                (N * 2, Fill::Data, Act),
                (8, Fill::Zero, Act),
                (N * 2, Fill::Data, Kv),
            ],
            Box::new(|r, b| {
                let a = b[2].device_addr().unwrap();
                r.store_f16_f16_dyn_at(b[0], b[1], b[2], a, N, 1)
            }),
        ),
        (
            "store_f16_dyn",
            vec![f(N), (8, Fill::Zero, Act), (N * 2, Fill::Data, Act)],
            Box::new(|r, b| r.store_f16_dyn(b[0], b[1], b[2], N, 1)),
        ),
        (
            "store_f16_f16_dyn",
            vec![
                (N * 2, Fill::Data, Act),
                (8, Fill::Zero, Act),
                (N * 2, Fill::Data, Act),
            ],
            Box::new(|r, b| r.store_f16_f16_dyn(b[0], b[1], b[2], N, 1)),
        ),
        (
            "conv1d_silu_par+conv1d_shift",
            // The batch form needs rows >= kconv - 1; both passes then span N256 channels.
            vec![
                f(3 * N256),
                (4 * 4 * N256, Fill::Data, Kv),
                f(3 * N256),
                f(3 * N256),
            ],
            Box::new(|r, b| {
                let a = b[1].device_addr().unwrap();
                r.conv1d_silu_batch_at(b[0], a, b[2], b[3], 3, N256, 4)
            }),
        ),
        (
            "deltanet_norm+deltanet_gates_seq",
            {
                // `deltanet_seq` needs kd = 128; the norm (one workgroup per row and key
                // head) and gates passes are the ones under test.
                let (rows, nv, kd, vd) = (DN_ROWS, 4, 128, DN_SEQ_NCOL);
                let rn = rows * nv;
                vec![
                    f(rows * kd),
                    f(rows * kd),
                    f(rn * vd),
                    f(rn),
                    f(rn),
                    f(nv),
                    f(nv),
                    f(nv * kd * vd),
                    f(rn * vd),
                    f(rows * kd),
                    f(rows * kd),
                    f(rn),
                    f(rn),
                ]
            },
            Box::new(|r, b| {
                r.deltanet_seq_split(
                    b[0],
                    b[1],
                    b[2],
                    b[3],
                    b[4],
                    b[5],
                    b[6],
                    b[7],
                    b[8],
                    b[9],
                    b[10],
                    b[11],
                    b[12],
                    DN_ROWS,
                    4,
                    1,
                    128,
                    DN_SEQ_NCOL,
                    1e-6,
                    0,
                    false,
                )
            }),
        ),
        // The split-K combines: 5 rows x 2 heads of `HD` lanes, two partials each. Neither grid
        // divides by `SPLIT_AT`, so the split one has padding workgroups.
        (
            "attn_combine",
            vec![f(10 * 2), f(10 * 2), f(10 * 2 * HD), f(10 * HD)],
            Box::new(|r, b| {
                r.attn_split_combine([b[0], b[1], b[2]], b[3], 5, 2, HD, 2, None, None)
            }),
        ),
        (
            "attn_flash_combine",
            vec![f(2 * 10 * HD), f(2 * 10), f(2 * 10), f(10 * HD)],
            Box::new(|r, b| {
                r.attn_flash_combine([b[0], b[1], b[2]], None, b[3], [5, 2, HD as u32, 2])
            }),
        ),
        (
            "moe_bucket_scatter",
            vec![
                (N * 4, Fill::Iota, Act),
                f(N),
                (N * 4, Fill::Iota, Act),
                (N * 4, Fill::Zero, Act),
                f(N),
                f(N),
                f(N),
            ],
            Box::new(|r, b| {
                r.moe_bucket_scatter(b[0], b[1], b[2], b[3], b[4], b[5], b[6], None, N, 1)
            }),
        ),
        (
            "moe_bucket_scatter_scaled",
            vec![
                (N * 4, Fill::Iota, Act),
                f(N),
                (N * 4, Fill::Iota, Act),
                (N * 4, Fill::Zero, Act),
                f(N),
                f(N),
                f(N),
                f(N),
            ],
            Box::new(|r, b| {
                r.moe_bucket_scatter(b[0], b[1], b[2], b[3], b[4], b[5], b[6], Some(b[7]), N, 1)
            }),
        ),
        (
            "moe_bucket_scatter_ids",
            vec![
                (N * 4, Fill::Iota, Act),
                f(N),
                (N * 4, Fill::Iota, Act),
                (N * 4, Fill::Zero, Act),
                f(N),
                f(N),
                f(N),
                f(N),
            ],
            Box::new(|r, b| {
                r.moe_bucket_scatter_ids(b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7], None, N, 1)
            }),
        ),
        (
            "rope",
            vec![f(UNITS * 16), f(UNITS * 16)],
            Box::new(|r, b| {
                r.rope(
                    b[0],
                    b[1],
                    UNITS,
                    1,
                    16,
                    16,
                    1e4,
                    &*r.be.rope_freq_table(1e4, 16).unwrap(),
                    0,
                    None,
                    false,
                    false,
                )
            }),
        ),
        (
            "rope_f16",
            vec![f(UNITS * 16), f(UNITS * 8)],
            Box::new(|r, b| {
                r.rope_f16(
                    b[0],
                    b[1],
                    UNITS,
                    1,
                    16,
                    16,
                    1e4,
                    &*r.be.rope_freq_table(1e4, 16).unwrap(),
                    0,
                    0,
                    None,
                )
            }),
        ),
        (
            "rope_f16_ff",
            vec![f(UNITS * 16), f(8), f(UNITS * 8)],
            Box::new(|r, b| {
                r.rope_f16(
                    b[0],
                    b[2],
                    UNITS,
                    1,
                    16,
                    16,
                    1e4,
                    &*r.be.rope_freq_table(1e4, 16).unwrap(),
                    0,
                    0,
                    Some(b[1]),
                )
            }),
        ),
        (
            "rope_f16_dyn",
            vec![f(UNITS * 16), (8, Fill::Zero, Act), f(UNITS * 8)],
            Box::new(|r, b| {
                r.rope_f16_dyn(
                    b[0],
                    b[1],
                    b[2],
                    UNITS,
                    1,
                    16,
                    16,
                    1e4,
                    &*r.be.rope_freq_table(1e4, 16).unwrap(),
                    0,
                    None,
                )
            }),
        ),
        (
            "rope_f16_dyn_ff",
            vec![f(UNITS * 16), (8, Fill::Zero, Act), f(8), f(UNITS * 8)],
            Box::new(|r, b| {
                r.rope_f16_dyn(
                    b[0],
                    b[1],
                    b[3],
                    UNITS,
                    1,
                    16,
                    16,
                    1e4,
                    &*r.be.rope_freq_table(1e4, 16).unwrap(),
                    0,
                    Some(b[2]),
                )
            }),
        ),
        (
            "rope_f16_at",
            vec![f(UNITS * 16), (UNITS * 32, Fill::Data, Kv)],
            Box::new(|r, b| {
                let a = b[1].device_addr().unwrap();
                r.rope_f16_at(
                    b[0],
                    b[1],
                    a,
                    UNITS,
                    1,
                    16,
                    16,
                    1e4,
                    &*r.be.rope_freq_table(1e4, 16).unwrap(),
                    0,
                    0,
                    None,
                )
            }),
        ),
        (
            "rope_f16_ff_at",
            vec![f(UNITS * 16), f(8), (UNITS * 32, Fill::Data, Kv)],
            Box::new(|r, b| {
                let a = b[2].device_addr().unwrap();
                r.rope_f16_at(
                    b[0],
                    b[2],
                    a,
                    UNITS,
                    1,
                    16,
                    16,
                    1e4,
                    &*r.be.rope_freq_table(1e4, 16).unwrap(),
                    0,
                    0,
                    Some(b[1]),
                )
            }),
        ),
        (
            "rope_f16_dyn_at",
            vec![
                f(UNITS * 16),
                (8, Fill::Zero, Act),
                (UNITS * 32, Fill::Data, Kv),
            ],
            Box::new(|r, b| {
                let a = b[2].device_addr().unwrap();
                r.rope_f16_dyn_at(
                    b[0],
                    b[1],
                    b[2],
                    a,
                    UNITS,
                    1,
                    16,
                    16,
                    1e4,
                    &*r.be.rope_freq_table(1e4, 16).unwrap(),
                    0,
                    None,
                )
            }),
        ),
        (
            "rope_f16_dyn_ff_at",
            vec![
                f(UNITS * 16),
                (8, Fill::Zero, Act),
                f(8),
                (UNITS * 32, Fill::Data, Kv),
            ],
            Box::new(|r, b| {
                let a = b[3].device_addr().unwrap();
                r.rope_f16_dyn_at(
                    b[0],
                    b[1],
                    b[3],
                    a,
                    UNITS,
                    1,
                    16,
                    16,
                    1e4,
                    &*r.be.rope_freq_table(1e4, 16).unwrap(),
                    0,
                    Some(b[2]),
                )
            }),
        ),
        (
            "attention",
            vec![f(N * 16), f(N * 16), f(N * 16), f(N * 16)],
            Box::new(|r, b| r.attention(b[0], b[1], b[2], b[3], ROWS, W, W, 16)),
        ),
        (
            "qk_norm_rope",
            vec![f(UNITS * HD), f(HD), (UNITS * HD * 2, Fill::Data, Act)],
            Box::new(|r, b| {
                r.qk_norm_rope(
                    b[0],
                    b[1],
                    b[2],
                    UNITS,
                    1,
                    HD,
                    HD,
                    1e4,
                    &*r.be.rope_freq_table(1e4, HD).unwrap(),
                    0,
                    0,
                    1e-6,
                    None,
                    0,
                    0,
                    0,
                )
            }),
        ),
        (
            "qk_norm_rope_interleaved",
            vec![f(2 * UNITS * HD), f(HD), (UNITS * HD * 2, Fill::Data, Act)],
            Box::new(|r, b| {
                r.qk_norm_rope_interleaved(
                    b[0],
                    b[1],
                    b[2],
                    UNITS,
                    1,
                    HD,
                    HD,
                    1e4,
                    &*r.be.rope_freq_table(1e4, HD).unwrap(),
                    0,
                    0,
                    1e-6,
                    2 * HD,
                )
            }),
        ),
        (
            "qk_norm_rope_dyn",
            vec![
                f(UNITS * HD),
                f(HD),
                (8, Fill::Zero, Act),
                (UNITS * HD * 2, Fill::Data, Act),
            ],
            Box::new(|r, b| {
                r.qk_norm_rope_dyn(
                    b[0],
                    b[1],
                    b[2],
                    None,
                    b[3],
                    UNITS,
                    1,
                    HD,
                    HD,
                    1e4,
                    &*r.be.rope_freq_table(1e4, HD).unwrap(),
                    0,
                    1e-6,
                    0,
                    0,
                    0,
                    0,
                )
            }),
        ),
        (
            "qk_norm_rope_at",
            vec![f(UNITS * HD), f(HD), (UNITS * HD * 2, Fill::Data, Kv)],
            Box::new(|r, b| {
                let a = b[2].device_addr().unwrap();
                r.qk_norm_rope_at(
                    b[0],
                    b[1],
                    b[2],
                    a,
                    UNITS,
                    1,
                    HD,
                    HD,
                    1e4,
                    &*r.be.rope_freq_table(1e4, HD).unwrap(),
                    0,
                    0,
                    1e-6,
                    None,
                    0,
                    0,
                    0,
                )
            }),
        ),
        (
            "attn_kv",
            vec![f(UNITS * HD), f(UNITS * HD), f(UNITS * HD), f(UNITS * HD)],
            Box::new(|r, b| {
                r.attn_kv(
                    b[0], b[1], b[2], b[3], UNITS, UNITS, 1, 1, HD, 0, 0, 0.0, false, false, 0,
                )
            }),
        ),
        (
            "attn_kv_at",
            vec![
                f(UNITS * HD),
                (UNITS * HD * 2, Fill::Data, Kv),
                (UNITS * HD * 2, Fill::Data, Kv),
                f(UNITS * HD),
            ],
            Box::new(|r, b| {
                let (ka, va) = (b[1].device_addr().unwrap(), b[2].device_addr().unwrap());
                r.attn_kv_at(
                    b[0], b[1], b[2], ka, va, b[3], UNITS, UNITS, 1, 1, HD, 0, 0, 0.0, false,
                    false, 0,
                )
            }),
        ),
        // Four outputs per workgroup at 64 threads per output: the grid is ragged, and
        // splits with padding workgroups after it.
        (
            "linear_f32_mo_at",
            vec![f(HD), (N_MO * HD * 4, Fill::Data, Kv), f(N_MO)],
            Box::new(|r, b| {
                let a = b[1].device_addr().unwrap();
                r.linear_f32_mo_at(a, b[0], b[2], HD, N_MO, 6)
            }),
        ),
        (
            "linear_bf16_at",
            vec![f(UNITS * HD), (HD * 2, Fill::Data, Kv), f(UNITS)],
            Box::new(|r, b| {
                let a = b[1].device_addr().unwrap();
                r.linear_bf16_at(a, b[0], b[2], UNITS, HD, 1)
            }),
        ),
        // One workgroup per row: the rmsnorm family.
        (
            "rmsnorm",
            vec![f(N), f(W), f(N)],
            Box::new(|r, b| r.rmsnorm(b[0], b[1], b[2], ROWS, W, 1e-6)),
        ),
        (
            "rmsnorm_nw",
            vec![f(N), f(N)],
            Box::new(|r, b| r.rmsnorm_nw(b[0], b[1], ROWS, W, 1e-6)),
        ),
        (
            "rmsnorm_f16",
            vec![(N * 2, Fill::Data, Act), f(W), (N * 2, Fill::Data, Act)],
            Box::new(|r, b| r.rmsnorm_f16(b[0], b[1], b[2], ROWS, W, 1e-6)),
        ),
        (
            "rmsnorm_gate",
            vec![f(N), f(W), f(N), f(N)],
            Box::new(|r, b| r.rmsnorm_gate(b[0], b[1], b[2], b[3], ROWS, W, 1e-6)),
        ),
        (
            "rmsnorm_add",
            vec![f(N), f(W), f(N)],
            Box::new(|r, b| r.rmsnorm_add(b[0], b[1], b[2], ROWS, W, 1e-6, 1.0)),
        ),
        (
            "rmsnorm_act_quant",
            vec![f(N), f(W), f(N)],
            Box::new(|r, b| r.rmsnorm_act_quant(b[0], b[1], b[2], ROWS, W, 1e-6)),
        ),
    ];
    // Pinned to two PV splits so the non-flash prefill attention reaches `attn_pv_reduce`.
    let be = be_with(|v| v.tune.pin("attn_pv.splits", "2"));
    // These two reach their reduce pass only through a GEMM tier the device may lack.
    if be.caps().f16_coopmat() {
        cases.extend::<Vec<(&str, Bufs, Op)>>(vec![
            (
                "splitk_reduce",
                vec![
                    f(64),
                    (128 * 64 / 32 * 34, Fill::Data, Kv),
                    f(2 * 64 * 128),
                    f(64 * 128),
                ],
                Box::new(|r, b| {
                    let a = b[1].device_addr().unwrap();
                    r.matmul_native_splitk(
                        DType::Q8_0,
                        b[0],
                        a,
                        0,
                        b[2],
                        b[3],
                        1,
                        64,
                        128,
                        2,
                        false,
                    )
                }),
            ),
            (
                "attn_pv_reduce",
                {
                    let (mpad, kv_rows) = (64, NONFA_KV_TILE + 64);
                    vec![
                        f(mpad * HD / 2),
                        f(kv_rows * HD / 2),
                        f(kv_rows * HD / 2),
                        f(mpad * HD),
                        f(mpad * NONFA_KV_TILE),
                        f(8 * mpad * HD),
                    ]
                },
                Box::new(|r, b| {
                    r.attention_prefill_nonfa(
                        b[0], b[1], b[2], b[3], b[4], b[5], 64, 64, 1, 1, HD, 0, 0, 0.0, false,
                    )
                }),
            ),
        ]);
    } else {
        infr_testkit::note_skip(
            &"splitk_reduce and attn_pv_reduce need the f16 cooperative matrix tier",
        );
    }
    let run = |bufs: &[(usize, Fill, BufferUsage)], op: &Op, split: Option<u32>| {
        let live: Vec<_> = bufs
            .iter()
            .enumerate()
            .map(|(j, (bytes, fill, usage))| {
                let b = be.alloc(bytes + GUARD, *usage).unwrap();
                let words: Vec<u32> = (0..bytes.div_ceil(4))
                    .map(|i| match fill {
                        Fill::Data => (((i * 37 + j * 11) % 97) as f32 * 0.02 - 0.9).to_bits(),
                        Fill::Zero => 0,
                        Fill::Iota => i as u32,
                    })
                    .collect();
                let mut init = bytemuck::cast_slice::<u32, u8>(&words)[..*bytes].to_vec();
                init.extend(SENTINEL.to_ne_bytes().iter().cycle().take(GUARD));
                be.upload(b.as_ref(), &init).unwrap();
                b
            })
            .collect();
        WIDE_SPLIT_AT.with(|c| c.set(split));
        WIDE_SPLITS.with(|c| c.set(0));
        let rec = be.recorder().unwrap();
        let refs: Vec<&dyn Buffer> = live.iter().map(|b| b.as_ref()).collect();
        op(&rec, &refs);
        rec.finish().unwrap();
        WIDE_SPLIT_AT.with(|c| c.set(None));
        let out: Vec<Vec<u8>> = live
            .iter()
            .zip(bufs)
            .map(|(b, (bytes, ..))| {
                let mut v = vec![0u8; bytes + GUARD];
                be.download(b.as_ref(), &mut v).unwrap();
                v
            })
            .collect();
        (out, WIDE_SPLITS.with(Cell::get))
    };
    let guard_intact = |name: &str, out: &[Vec<u8>], bufs: &Bufs| {
        for (i, (v, (bytes, ..))) in out.iter().zip(bufs).enumerate() {
            let (tail, _) = v[*bytes..].as_chunks::<4>();
            assert!(
                tail.iter().all(|w| *w == SENTINEL.to_ne_bytes()),
                "{name}: buffer {i} was written past its declared size"
            );
        }
    };
    for (name, bufs, op) in &cases {
        let (whole, _) = run(bufs, op, None);
        let (split, n_split) = run(bufs, op, Some(SPLIT_AT));
        assert!(n_split > 0, "{name}: the grid was never split");
        guard_intact(name, &whole, bufs);
        guard_intact(name, &split, bufs);
        assert!(
            whole == split,
            "{name}: the split grid wrote different bytes"
        );
    }
}

/// The batched-MoE expert GEMMs' grid puts the expert id on `.y`, so its x count is refused
/// one tile past the device's limit rather than split, and the limit itself is accepted.
/// Known values: Llama 4 Scout's expert up GEMM (`n` = 8192 on 64x64 tiles, 128 column tiles)
/// passes the spec minimum past 511 row tiles, so a 32,767-row chunk (512 row tiles) is
/// refused there and runs on a device reporting a higher limit (RADV's is `u32::MAX`).
#[test]
fn expert_grid_x_refuses_one_tile_past_the_limit() {
    let spec_min = Recorder::MAX_GROUP_COUNT_X;
    assert_eq!(expert_grid_x(511 * 64, 64, 8192, 64, spec_min), Ok(65_408));
    assert_eq!(
        expert_grid_x(511 * 64 + 1, 64, 8192, 64, spec_min),
        Err(65_536)
    );
    assert_eq!(expert_grid_x(32_767, 64, 8192, 64, spec_min), Err(65_536));
    // 65,535 = 3 * 5 * 17 * 257: 255 row tiles of 257 column tiles is the limit exactly.
    assert_eq!(
        expert_grid_x(255 * 32, 32, 257 * 64, 64, spec_min),
        Ok(spec_min)
    );
    assert_eq!(
        expert_grid_x(255 * 32 + 1, 32, 257 * 64, 64, spec_min),
        Err(65_792)
    );
    // The wide 128-column tile halves the column count.
    assert_eq!(expert_grid_x(1024, 64, 2048, 128, spec_min), Ok(256));

    // A higher limit runs what the spec minimum refuses, and is itself one tile from refusal.
    let higher = 1 << 20;
    assert_eq!(expert_grid_x(32_767, 64, 8192, 64, higher), Ok(65_536));
    assert_eq!(expert_grid_x(8192 * 64, 64, 8192, 64, higher), Ok(higher));
    assert_eq!(
        expert_grid_x(8192 * 64 + 1, 64, 8192, 64, higher),
        Err(higher as usize + 128)
    );
    assert_eq!(expert_grid_x(32_767, 64, 8192, 64, u32::MAX), Ok(65_536));
}

/// The fp32 K-quant GEMM's grid is a plain 1-D dispatch (the k slice rides the top of
/// `gl_WorkGroupID.x`), so past the device's limit it is refused rather than split: a 4096-row
/// prefill of a 131k-wide output lands one group under the guaranteed minimum, and the same
/// shape one row tile wider is refused.
#[test]
fn kq_fma_grid_x_refuses_a_grid_past_the_limit() {
    let spec_min = Recorder::MAX_GROUP_COUNT_X;
    // m=4096 is 32 row tiles of 128 rows; n is the column count in bn-wide tiles.
    assert_eq!(kq_fma_grid_x(4096, 131_008, 64, 1, spec_min), Ok(65_504));
    assert_eq!(kq_fma_grid_x(4096, 131_072, 64, 1, spec_min), Err(65_536));
    assert_eq!(
        kq_fma_grid_x(4096, 131_072, 64, 1, spec_min + 1),
        Ok(65_536)
    );
    assert_eq!(kq_fma_grid_x(4352, 131_072, 64, 1, spec_min), Err(69_632));
    // A 128-column tile halves the column count; each k slice multiplies the grid back.
    assert_eq!(kq_fma_grid_x(4096, 131_072, 128, 1, spec_min), Ok(32_768));
    assert_eq!(kq_fma_grid_x(4096, 131_072, 128, 2, spec_min), Err(65_536));
    assert_eq!(kq_fma_grid_x(4096, 131_072, 128, 4, spec_min), Err(131_072));
    // Shapes a prefill actually runs are orders of magnitude below the limit.
    assert_eq!(kq_fma_grid_x(512, 4096, 64, 1, spec_min), Ok(256));
    assert_eq!(kq_fma_grid_x(2, 256, 128, 4, spec_min), Ok(8));
}

/// `matmul_mmq_experts` refuses its grid against the limit the device reports
/// (`KernelLimits::workgroup_count`, played smaller here through `TEST_KERNEL_LIMITS`): at
/// the grid's own x count the recording finishes, one group below it the finish returns the
/// refusal by name. Every bucket count is zero, so an accepted dispatch's workgroups all exit.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn expert_grid_refusal_follows_the_device_limit() {
    use infr_core::DType;
    let be = be_with(|_| {});
    if !be.caps().i8_dot {
        infr_testkit::note_skip(&"the expert mmq GEMMs need packed int8 dot");
        return;
    }
    // One expert, one used: every row is that expert's, so the 64-row tile is taken. Four
    // row tiles of one column tile.
    const ROWS: usize = 3 * 64 + 1;
    const K: usize = 32;
    const N: usize = 64;
    const GX: u32 = 4;
    let (blk_elems, blk_bytes) = infr_core::decode_spec::block_layout(DType::Q8_0);
    let alloc = |bytes: usize, usage| {
        let b = be.alloc(bytes, usage).unwrap();
        be.upload(b.as_ref(), &vec![0u8; bytes]).unwrap();
        b
    };
    let qa = alloc(ROWS.div_ceil(64) * 64 * K, BufferUsage::Activations);
    let dact = alloc(
        ROWS.div_ceil(64) * 64 * K / 32 * 2,
        BufferUsage::Activations,
    );
    let w = alloc(N * K / blk_elems * blk_bytes, BufferUsage::Weights);
    let counts = alloc(4, BufferUsage::Activations);
    let offsets = alloc(4, BufferUsage::Activations);
    let c = alloc(ROWS * N * 4, BufferUsage::Activations);
    let run = |limit: u32| {
        crate::TEST_KERNEL_LIMITS.with(|l| {
            l.set(Some(crate::caps::KernelLimits {
                workgroup_count: [limit, u32::MAX, u32::MAX],
                ..be.shared.kernel_limits
            }))
        });
        let rec = be.recorder().unwrap();
        rec.matmul_mmq_experts(
            DType::Q8_0,
            "expert_gateup",
            qa.as_ref(),
            dact.as_ref(),
            None,
            w.as_ref(),
            0,
            N * K,
            counts.as_ref(),
            offsets.as_ref(),
            c.as_ref(),
            ROWS,
            K,
            N,
            1,
            1,
        );
        let res = rec.finish();
        crate::TEST_KERNEL_LIMITS.with(|l| l.set(None));
        res
    };
    run(GX).expect("a grid at the device's limit must run");
    let e = run(GX - 1)
        .expect_err("a grid past the device's limit was dispatched")
        .to_string();
    assert!(
        e.contains("batched-MoE expert GEMM")
            && e.contains(&format!("needs {GX} workgroups"))
            && e.contains(&format!("maxComputeWorkGroupCount[0] of {}", GX - 1)),
        "refused for another reason: {e}"
    );
}

/// With push descriptors every binding goes into the command buffer, so a recorder there
/// creates no descriptor pool.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn push_descriptor_recorder_creates_no_pool() {
    let be = be_with(|_| {});
    if be.shared.push_descriptor.is_none() {
        infr_testkit::note_skip(
            &"push_descriptor_recorder_creates_no_pool needs VK_KHR_push_descriptor",
        );
        return;
    }
    let y = be.alloc(64 * 4, BufferUsage::Activations).unwrap();
    let rec = be.recorder().unwrap();
    rec.scale(y.as_ref(), 2.0, 64);
    assert!(
        rec.pools.borrow().is_empty(),
        "push-descriptor recorder created a pool"
    );
    rec.finish().unwrap();
}

/// A dispatch whose grid is past the device's group count (played smaller here) is not recorded,
/// and the finish says why.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn a_dispatch_past_the_group_count_fails_the_recording() {
    let be = be_with(|_| {});
    let (rows, dim) = (9usize, 16usize);
    let f32s = |n: usize| be.alloc(n * 4, BufferUsage::Activations).unwrap();
    let (x, w, b, y) = (f32s(rows * dim), f32s(dim), f32s(dim), f32s(rows * dim));
    let run = |limit: u32| {
        crate::TEST_KERNEL_LIMITS.with(|l| {
            l.set(Some(crate::caps::KernelLimits {
                workgroup_count: [limit, u32::MAX, u32::MAX],
                ..be.shared.kernel_limits
            }))
        });
        let rec = be.recorder().unwrap();
        rec.layernorm(
            x.as_ref(),
            w.as_ref(),
            b.as_ref(),
            y.as_ref(),
            rows,
            dim,
            1e-5,
        );
        let res = rec.finish();
        crate::TEST_KERNEL_LIMITS.with(|l| l.set(None));
        res
    };
    run(rows as u32).expect("a grid at the device's limit must run");
    let e = run(rows as u32 - 1)
        .expect_err("a grid past the device's limit was dispatched")
        .to_string();
    assert!(e.contains("maxComputeWorkGroupCount[0]"), "{e}");
}

/// A dispatch that binds too few or too many buffers, or pushes another length, is not recorded,
/// and the finish says why.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn a_dispatch_that_is_not_the_kernels_fails_the_recording() {
    let be = be_with(|_| {});
    let buf = || be.alloc(64 * 4, BufferUsage::Activations).unwrap();
    let (gu, y) = (buf(), buf());
    let kernel = || {
        be.kernel(
            "silu_mul_fused",
            crate::kernels::silu_mul_fused_spv(),
            2,
            16,
        )
    };
    let push = [0u8; 20];
    let (gu, y) = (Recorder::vkb(gu.as_ref()), Recorder::vkb(y.as_ref()));
    let run = |buffers: &[ash::vk::DescriptorBufferInfo], len: usize, indirect: bool| {
        let rec = be.recorder().unwrap();
        if indirect {
            // SAFETY: each indirect call here is refused before the arguments are read.
            unsafe { rec.dispatch_indirect(kernel(), buffers, 1, &push[..len], gu.buffer, 0) };
        } else {
            rec.dispatch(kernel(), buffers, 1, &push[..len], 1);
        }
        rec.finish()
    };
    run(&[gu, y], 16, false).expect("the kernel's own call must run");
    for indirect in [false, true] {
        for (buffers, len) in [
            (&[gu][..], 16),
            (&[gu, y, y][..], 16),
            (&[gu, y][..], 12),
            (&[gu, y][..], 20),
        ] {
            let e = run(buffers, len, indirect)
                .expect_err("recorded")
                .to_string();
            assert!(e.contains("silu_mul_fused"), "{e}");
        }
    }
}

/// An eager dispatch past the device's group count (played smaller here) is refused by name.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn an_eager_grid_past_the_group_count_is_refused() {
    let be = be_with(|_| {});
    let run = |limit: u32| {
        crate::TEST_KERNEL_LIMITS.with(|l| {
            l.set(Some(crate::caps::KernelLimits {
                workgroup_count: [limit, u32::MAX, u32::MAX],
                ..be.shared.kernel_limits
            }))
        });
        let res = be.rmsnorm(&[1.0; 9 * 16], &[1.0; 16], 9, 16, 1e-5);
        crate::TEST_KERNEL_LIMITS.with(|l| l.set(None));
        res
    };
    run(9).expect("a grid at the device's limit must run");
    let e = run(8).expect_err("dispatched").to_string();
    assert!(e.contains("maxComputeWorkGroupCount[0]"), "{e}");
}

/// A strided DeltaNet op dispatches the `-DSTRIDED` builds (and only those) for each route.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn deltanet_strided_selects_the_strided_kernels() {
    let be = be_with(|_| {});
    let alloc = |n: usize| nan_buffer(&be, n * 4, BufferUsage::Activations);
    let (rows, nv, nk, kd, vd) = (8usize, 4usize, 1usize, 128usize, 64usize);
    let stride = 2 * nk * kd + nv * vd;
    let (q, k, v) = (
        alloc(rows * nk * kd),
        alloc(rows * nk * kd),
        alloc(rows * nv * vd),
    );
    let src = alloc(rows * stride);
    let (blog, alpha) = (alloc(rows * nv), alloc(rows * nv));
    let (acoef, dtbias) = (alloc(nv), alloc(nv));
    let state = alloc(nv * kd * vd);
    let out = alloc(rows * nv * vd);
    let kn = alloc(rows * nk * kd);
    let qn = alloc(rows * nk * kd);
    let (bet, dec) = (alloc(rows * nv), alloc(rows * nv));
    let (dk, dq) = (alloc(nk * 1024), alloc(nk * 1024));
    let (betag, gg) = (alloc(nv * 32), alloc(nv * 32));

    let captured = |strided: bool, grouped: bool, which: u8| {
        let (q, k, v) = if strided {
            (src.as_ref(), src.as_ref(), src.as_ref())
        } else {
            (q.as_ref(), k.as_ref(), v.as_ref())
        };
        let (_, grids) = capture_test_grids(|| {
            let rec = be.recorder().unwrap();
            match which {
                0 => rec.deltanet_seq_split(
                    q,
                    k,
                    v,
                    blog.as_ref(),
                    alpha.as_ref(),
                    acoef.as_ref(),
                    dtbias.as_ref(),
                    state.as_ref(),
                    out.as_ref(),
                    kn.as_ref(),
                    qn.as_ref(),
                    bet.as_ref(),
                    dec.as_ref(),
                    rows,
                    nv,
                    nk,
                    kd,
                    vd,
                    1e-6,
                    if strided { stride } else { 0 },
                    grouped,
                ),
                1 => rec.deltanet_chunked_split(
                    q,
                    k,
                    v,
                    blog.as_ref(),
                    alpha.as_ref(),
                    acoef.as_ref(),
                    dtbias.as_ref(),
                    state.as_ref(),
                    out.as_ref(),
                    kn.as_ref(),
                    qn.as_ref(),
                    dk.as_ref(),
                    dq.as_ref(),
                    betag.as_ref(),
                    gg.as_ref(),
                    rows,
                    nv,
                    nk,
                    kd,
                    vd,
                    1e-6,
                    if strided { stride } else { 0 },
                    grouped,
                ),
                _ => rec.deltanet_chunked(
                    q,
                    k,
                    v,
                    blog.as_ref(),
                    alpha.as_ref(),
                    acoef.as_ref(),
                    dtbias.as_ref(),
                    state.as_ref(),
                    out.as_ref(),
                    rows,
                    nv,
                    nk,
                    kd,
                    vd,
                    1e-6,
                    if strided { stride } else { 0 },
                    grouped,
                ),
            }
            rec.finish().unwrap();
        });
        grids
    };

    let names = |g: &[(&'static str, [u32; 3])]| g.iter().map(|&(k, _)| k).collect::<Vec<_>>();
    let seq = |strided: bool, grouped: bool| {
        let want = match (strided, grouped) {
            (false, false) => vec!["deltanet_norm", "deltanet_gates_seq", "deltanet_seq"],
            (true, false) => vec![
                "deltanet_norm_strided",
                "deltanet_gates_seq",
                "deltanet_seq_strided",
            ],
            (false, true) => vec![
                "deltanet_norm",
                "deltanet_gates_seq",
                "deltanet_seq_grouped",
            ],
            (true, true) => vec![
                "deltanet_norm_strided",
                "deltanet_gates_seq",
                "deltanet_seq_grouped_strided",
            ],
        };
        let g = captured(strided, grouped, 0);
        assert_eq!(
            names(&g),
            want,
            "seq route strided={strided} grouped={grouped}"
        );
        assert_eq!(g.len(), 3);
    };
    let use_cm_prep = be.caps().f16_coopmat()
        && be.max_shared_memory_bytes() >= crate::DELTANET_SPLIT_SHARED_BYTES;
    let split = |strided: bool, grouped: bool| {
        let prep = match (use_cm_prep, strided) {
            (true, false) => "deltanet_prep",
            (true, true) => "deltanet_prep_strided",
            (false, false) => "deltanet_prep_nc",
            (false, true) => "deltanet_prep_nc_strided",
        };
        let scan = match (strided, grouped) {
            (false, false) => "deltanet_scan",
            (true, false) => "deltanet_scan_strided",
            (false, true) => "deltanet_scan_grouped",
            (true, true) => "deltanet_scan_grouped_strided",
        };
        let want = vec![prep, "deltanet_gates", scan];
        let g = captured(strided, grouped, 1);
        assert_eq!(
            names(&g),
            want,
            "chunked-split route strided={strided} grouped={grouped}"
        );
        assert_eq!(g.len(), 3);
    };
    let chunked = |strided: bool, grouped: bool| {
        let want = match (strided, grouped) {
            (false, false) => vec!["deltanet_chunked"],
            (true, false) => vec!["deltanet_chunked_strided"],
            (false, true) => vec!["deltanet_chunked_grouped"],
            (true, true) => vec!["deltanet_chunked_grouped_strided"],
        };
        let g = captured(strided, grouped, 2);
        assert_eq!(
            names(&g),
            want,
            "chunked route strided={strided} grouped={grouped}"
        );
        assert_eq!(g.len(), 1);
    };
    // `deltanet_prep_nc` fits in sub-32 KB LDS (`DELTANET_PREP_NC_SHARED_BYTES`) and needs no
    // cooperative matrices.
    let has_split = be.max_shared_memory_bytes() >= crate::DELTANET_PREP_NC_SHARED_BYTES;
    if !has_split {
        infr_testkit::note_skip(&format_args!(
            "the chunked-split arm needs {} bytes of shared memory",
            crate::DELTANET_PREP_NC_SHARED_BYTES
        ));
    }
    let has_chunked = be.max_shared_memory_bytes() >= crate::DELTANET_CHUNKED_SHARED_BYTES;
    if !has_chunked {
        infr_testkit::note_skip(&format_args!(
            "the chunked arm needs {} bytes of shared memory",
            crate::DELTANET_CHUNKED_SHARED_BYTES
        ));
    }
    for strided in [false, true] {
        for grouped in [false, true] {
            seq(strided, grouped);
            if has_split {
                split(strided, grouped);
            }
            if has_chunked {
                chunked(strided, grouped);
            }
        }
    }
}
