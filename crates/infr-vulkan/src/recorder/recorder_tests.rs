use super::*;
use infr_core::{backend::BufferUsage, Backend};

thread_local! {
    /// Overrides `Recorder::split_point_x` on this test thread.
    pub(super) static WIDE_SPLIT_AT: std::cell::Cell<Option<u32>> =
        const { std::cell::Cell::new(None) };
    /// How many `dispatch_wide` calls on this test thread took the 2-D split.
    pub(super) static WIDE_SPLITS: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
    /// Overrides the `maxStorageBufferRange` `Recorder::vkb` holds a sub-tensor bind to.
    pub(super) static VKB_RANGE_CAP: std::cell::Cell<Option<u64>> =
        const { std::cell::Cell::new(None) };
}

/// The grid `quant_q8`/`quant_q8_gather` are dispatched at is sized by
/// [`QUANT_Q8_BLOCKS_PER_WG`]; the shader indexes its blocks by its own copy of the number.
#[test]
fn quant_q8_blocks_per_wg_matches_shader() {
    let src = include_str!("../../shaders/quant_q8.comp");
    let want = format!("#define QUANT_Q8_BLOCKS_PER_WG {QUANT_Q8_BLOCKS_PER_WG}u");
    assert!(src.contains(&want), "quant_q8.comp lacks `{want}`");
}

#[test]
fn rope_wg_matches_shader() {
    let src = include_str!("../../shaders/rope.comp");
    let want = format!("layout(local_size_x = {ROPE_WG}, local_size_y = 1, local_size_z = 1)");
    assert!(src.contains(&want), "rope.comp lacks `{want}`");
}

#[test]
fn attention_wg_matches_shader() {
    let src = include_str!("../../shaders/attn.comp");
    let want = format!("layout(local_size_x = {ATTENTION_WG}, local_size_y = 1, local_size_z = 1)");
    assert!(src.contains(&want), "attn.comp lacks `{want}`");
}

#[test]
fn splitk_reduce_wg_matches_shader() {
    let src = include_str!("../../shaders/splitk_reduce.comp");
    let want =
        format!("layout(local_size_x = {SPLITK_REDUCE_WG}, local_size_y = 1, local_size_z = 1)");
    assert!(src.contains(&want), "splitk_reduce.comp lacks `{want}`");
}

/// `splitk_reduce.comp` against a host emulation of its in-order f32 plane sum, bit for bit.
/// The planes mix magnitudes so order matters.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn splitk_reduce_matches_its_host_sum() {
    let (splits, n_elems) = (8usize, 4096usize);
    let be = VulkanBackend::new().unwrap();
    let mut rng = rngr::Lcg32::new(0x9e37_79b9);
    let parts: Vec<f32> = (0..splits * n_elems)
        .map(|i| {
            let v = (rng.next_u32() >> 8) as f32 / (1u32 << 24) as f32 - 0.25;
            if i / n_elems == 0 {
                v * 1e4
            } else {
                v
            }
        })
        .collect();
    let want: Vec<f32> = (0..n_elems)
        .map(|i| (0..splits).fold(0f32, |a, s| a + parts[s * n_elems + i]))
        .collect();
    let reversed: Vec<f32> = (0..n_elems)
        .map(|i| {
            (0..splits)
                .rev()
                .fold(0f32, |a, s| a + parts[s * n_elems + i])
        })
        .collect();
    assert!(
        want.iter().zip(&reversed).any(|(a, b)| a != b),
        "the planes do not separate the two orders"
    );
    let pb = be.alloc(parts.len() * 4, BufferUsage::Activations).unwrap();
    be.upload(pb.as_ref(), bytemuck::cast_slice(&parts))
        .unwrap();
    let out = be.alloc(n_elems * 4, BufferUsage::Readback).unwrap();
    let rec = be.recorder().unwrap();
    let k = be.kernel("splitk_reduce", crate::gemm::splitk_reduce_spv(), 2, 12);
    let mut push = [0u8; 12];
    push[0..4].copy_from_slice(&(n_elems as u32).to_ne_bytes());
    push[4..8].copy_from_slice(&(splits as u32).to_ne_bytes());
    push[8..12].copy_from_slice(&(n_elems as u32).to_ne_bytes());
    rec.dispatch_wide(
        k,
        &[Recorder::vkb(pb.as_ref()), Recorder::vkb(out.as_ref())],
        1,
        &push,
        (n_elems as u32).div_ceil(SPLITK_REDUCE_WG as u32),
    );
    rec.finish().unwrap();
    let mut got = vec![0f32; n_elems];
    be.download(out.as_ref(), bytemuck::cast_slice_mut(&mut got))
        .unwrap();
    let differ = got
        .iter()
        .zip(want.iter())
        .filter(|(g, w)| g.to_bits() != w.to_bits())
        .count();
    assert_eq!(
        differ, 0,
        "splitk_reduce: {differ} of {n_elems} differ from its host sum"
    );
}

#[test]
fn moe_ep_band_remap_wg_matches_shader() {
    let src = include_str!("../../shaders/moe_ep_band_remap.comp");
    let want = format!(
        "layout(local_size_x = {MOE_EP_BAND_REMAP_WG}, local_size_y = 1, local_size_z = 1)"
    );
    assert!(src.contains(&want), "moe_ep_band_remap.comp lacks `{want}`");
}

#[test]
fn quant_q8_lo_div_matches_shader() {
    let src = include_str!("../../shaders/quant_lo.glsl");
    let want = format!("#define QUANT_Q8_LO_DIV {QUANT_Q8_LO_DIV:.1}");
    assert!(src.contains(&want), "quant_lo.glsl lacks `{want}`");
}

#[test]
fn quant_q8_hi_ratio_matches_shader() {
    let src = include_str!("../../shaders/quant_q8.comp");
    let want = format!("#define QUANT_Q8_HI_RATIO {QUANT_Q8_HI_RATIO:.1}");
    assert!(src.contains(&want), "quant_q8.comp lacks `{want}`");
}

/// A backend built on an EXPLICIT Vulkan kernel-tier configuration.
///
/// This is what replaced `EnvGuard::with([("INFR_NO_FLASH_WARP", "1"), …])` in every test
/// below: the tier knobs are a VALUE handed to `VulkanBackend::new_with`, so nothing is
/// process-global, nothing has to be restored, and two backends with different tiers can be
/// live at once (R7). The cost is one device per configuration — these tests already built one
/// per case. The device is still the one `INFR_DEV` names (see `crate::test_config`).
fn be_with(f: impl FnOnce(&mut infr_core::config::VulkanCfg)) -> VulkanBackend {
    let mut cfg = crate::test_config();
    f(&mut cfg.kernels.vulkan);
    VulkanBackend::new_with(std::sync::Arc::new(cfg)).unwrap()
}

/// `be_with` must bind the device `INFR_DEV` names, as `VulkanBackend::new` does. Only
/// observable with `INFR_DEV` naming a device other than the discrete default.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn be_with_honours_infr_dev() {
    let want = VulkanBackend::new().unwrap().capabilities().name;
    assert_eq!(be_with(|_| {}).capabilities().name, want);
}

/// `kernels.vulkan.force_wave64` puts a device that can pin 32 on the wave64 path a GCN part
/// takes: no cooperative-matrix tier, the subgroup range a wave64-only part reports, and a
/// subgroup reduction (rmsnorm: `subgroupAdd`, `subgroupElect`, `gl_SubgroupID`,
/// `gl_NumSubgroups`) still matching the host. Skips on a device that cannot pin 64.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn force_wave64_takes_the_wave64_path() {
    let c = VulkanBackend::new().unwrap().capabilities();
    if !(c.subgroup_min <= 64 && 64 <= c.subgroup_max) {
        eprintln!(
            "skipped: subgroup range [{}, {}]",
            c.subgroup_min, c.subgroup_max
        );
        return;
    }
    let be = be_with(|v| v.force_wave64 = true);
    assert!(be.shared.wave64);
    let c = be.capabilities();
    assert_eq!((c.subgroup_min, c.subgroup_max), (64, 64));
    assert_eq!(
        (c.coopmat_f16, c.coopmat_f8, c.coopmat_i8, c.coopmat_bf16),
        (None, None, None, None),
        "a coopmat fragment spans the whole 64-lane subgroup"
    );
    assert!(
        !c.f4_coopmat,
        "a coopmat fragment spans the whole 64-lane subgroup"
    );
    // 3 rows of 1000: every 256-lane workgroup reduces across all of its subgroups.
    let (rows, dim, eps) = (3usize, 1000usize, 1e-5f32);
    let x: Vec<f32> = (0..rows * dim)
        .map(|i| ((i * 37 % 101) as f32) * 0.02 - 1.0)
        .collect();
    let w: Vec<f32> = (0..dim).map(|i| 1.0 + (i % 7) as f32 * 0.05).collect();
    let got = be.rmsnorm(&x, &w, rows, dim, eps).unwrap();
    for r in 0..rows {
        let row = &x[r * dim..(r + 1) * dim];
        let ms = row.iter().map(|v| v * v).sum::<f32>() / dim as f32;
        let scale = 1.0 / (ms + eps).sqrt();
        for i in 0..dim {
            let want = row[i] * scale * w[i];
            let g = got[r * dim + i];
            assert!((g - want).abs() < 1e-4, "row {r} col {i}: {g} vs {want}");
        }
    }
}

/// `Recorder::vkb` refuses to bind a resident-BDA sub-tensor whose range passes the device's
/// `maxStorageBufferRange` — a VUID violation whose consequence is whatever the driver does
/// with the descriptor — and binds the same tensor once the limit covers it.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn vkb_refuses_a_sub_tensor_past_the_storage_range() {
    let be = be_with(|_| {});
    let w = be.bda_weight_alloc_for_test(4096).unwrap();
    let bind_at = |cap: u64| {
        VKB_RANGE_CAP.with(|c| c.set(Some(cap)));
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            Recorder::vkb(w.as_ref()).range
        }));
        VKB_RANGE_CAP.with(|c| c.set(None));
        r
    };
    assert_eq!(bind_at(4096).expect("a range within the limit binds"), 4096);
    let err = bind_at(1024).expect_err("a range past the limit must be refused");
    let msg = err
        .downcast_ref::<String>()
        .map(String::as_str)
        .unwrap_or_default();
    assert!(msg.contains("maxStorageBufferRange (1024)"), "{msg}");
}

/// A device whose compute limits hold the 256-thread `rmsnorm` but not the 1024-wide `rmsnorm_wide`
/// (its workgroup size, or the subgroups it takes at the pinned width) decodes a wide hidden norm
/// (`rows == 1`, `dim >= 2048`) on the narrow kernel — the selection asks the same predicate the
/// pipeline build enforces — and gets the right answer, where choosing the wide kernel regardless
/// would be refused at build.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn rmsnorm_falls_back_to_the_narrow_kernel_on_a_small_device() {
    let be = be_with(|_| {});
    let device = be.shared.kernel_limits;
    let narrow_x = crate::caps::KernelLimits {
        workgroup_invocations: 256,
        workgroup_size: [256, 256, 64],
        ..device
    };
    // 16 subgroups hold the narrow kernel at either width, and the wide one only at 64 lanes.
    let few_subgroups = crate::caps::KernelLimits {
        workgroup_subgroups: 16,
        ..device
    };
    let shape = crate::spec::Shape::Pinned(32);
    let wave64 = be.shared.wave64;
    let wide_spv = crate::gemm::rmsnorm_wide_spv();
    assert!(!narrow_x.admits(wide_spv, shape, wave64));
    assert_eq!(few_subgroups.admits(wide_spv, shape, wave64), wave64);
    let (dim, eps) = (4096usize, 1e-6f32);
    let x: Vec<f32> = (0..dim).map(|i| ((i % 23) as f32 - 11.0) * 0.07).collect();
    let w: Vec<f32> = (0..dim).map(|i| 1.0 + (i % 7) as f32 * 0.01).collect();
    let (bx, bw) = (upf32(&be, &x), upf32(&be, &w));
    let by = be.alloc(dim * 4, BufferUsage::Readback).unwrap();
    // The subgroup-count limits first: the narrow build they dispatch stays in the cache, and a
    // cache hit is not checked again.
    for small in [few_subgroups, narrow_x] {
        assert!(small.admits(crate::gemm::rmsnorm_spv(), shape, wave64));
        crate::TEST_KERNEL_LIMITS.with(|l| l.set(Some(small)));
        let rec = be.recorder().unwrap();
        rec.rmsnorm(bx.as_ref(), bw.as_ref(), by.as_ref(), 1, dim, eps);
        rec.finish().unwrap();
        crate::TEST_KERNEL_LIMITS.with(|l| l.set(None));
        let mut got = vec![0f32; dim];
        be.download(by.as_ref(), bytemuck::cast_slice_mut(&mut got))
            .unwrap();
        let ms = x.iter().map(|v| f64::from(*v) * f64::from(*v)).sum::<f64>() / dim as f64;
        let inv = 1.0 / (ms + f64::from(eps)).sqrt();
        let err = got
            .iter()
            .zip(x.iter().zip(&w))
            .map(|(g, (xv, wv))| (f64::from(*g) - f64::from(*xv) * inv * f64::from(*wv)).abs())
            .fold(0f64, infr_testkit::nan_max64);
        assert!(err < 1e-5, "narrow rmsnorm at dim {dim}: max_err={err:e}");
    }
}

/// A kernel refused at build panics (the infallible `kernel` surface, B98) WITHOUT poisoning
/// the kernel cache: the next kernel request still builds. A panic under the cache lock would
/// have turned every later request in the process into a `PoisonError` panic.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn a_refused_kernel_does_not_poison_the_kernel_cache() {
    let be = be_with(|_| {});
    let floor = crate::caps::KernelLimits {
        workgroup_invocations: 128,
        workgroup_size: [128, 128, 64],
        ..be.shared.kernel_limits
    };
    crate::TEST_KERNEL_LIMITS.with(|l| l.set(Some(floor)));
    let refused = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        be.kernel_sg("rmsnorm_wide", crate::gemm::rmsnorm_wide_spv(), 3, 12, 32)
    }));
    crate::TEST_KERNEL_LIMITS.with(|l| l.set(None));
    assert!(
        refused.is_err(),
        "a 1024-wide kernel on a 128-wide device must be refused"
    );
    let built = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        be.kernel_sg("rmsnorm", crate::gemm::rmsnorm_spv(), 3, 12, 32)
    }));
    assert!(
        built.is_ok(),
        "the kernel cache was left poisoned by the refused build"
    );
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
    let err = crate::ops::try_make_compute_kernel(
        &be.shared.device,
        be.shared.pipeline_cache,
        "rmsnorm_wide",
        crate::gemm::rmsnorm_wide_spv(),
        3,
        12,
        Some(32),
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

/// The prefill MMQ / int8-coopmat GEMMs floor K to whole 32-element blocks in the shader, so
/// an off-grid K must be refused at the entry point rather than silently dropping its tail
/// (or, below one block, producing zeros). Each entry is called with an off-grid `k` and must
/// panic with `assert_native_k`'s message before anything is dispatched.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn mmq_gemm_entries_reject_off_grid_k() {
    use infr_core::DType;
    let be = be_with(|_| {});
    let buf = || be.alloc(1 << 16, BufferUsage::KvCache).unwrap();
    let (qa, dact, sact, w, c, aux) = (buf(), buf(), buf(), buf(), buf(), buf());
    let (qa, dact, sact, w, c, aux) = (
        qa.as_ref(),
        dact.as_ref(),
        sact.as_ref(),
        w.as_ref(),
        c.as_ref(),
        aux.as_ref(),
    );
    let addr = w.device_addr().unwrap();
    let (m, k, n) = (1, 16usize, 64);
    assert!(
        !k.is_multiple_of(32),
        "k must be off the 32-element block grid"
    );
    let rec = be.recorder().unwrap();
    type Call<'a> = Box<dyn Fn() + 'a>;
    let entries: Vec<(&str, Call)> = vec![
        (
            "matmul_mmq_q4k",
            Box::new(|| rec.matmul_mmq_q4k(qa, dact, sact, w, 0, c, m, k, n)),
        ),
        (
            "matmul_mmq_q6k",
            Box::new(|| rec.matmul_mmq_q6k(qa, dact, w, 0, c, m, k, n)),
        ),
        (
            "matmul_mmq_at",
            Box::new(|| rec.matmul_mmq_at(DType::Q8_0, qa, dact, sact, addr, 0, c, m, k, n)),
        ),
        (
            "matmul_i8cm_q8_0",
            Box::new(|| rec.matmul_i8cm_q8_0(qa, dact, w, 0, c, m, k, n)),
        ),
        (
            "matmul_i8cm_q8_0_at",
            Box::new(|| rec.matmul_i8cm_q8_0_at(qa, dact, addr, 0, c, m, k, n)),
        ),
        (
            "matmul_i8cm_q8_0_rowscale",
            Box::new(|| rec.matmul_i8cm_q8_0_rowscale(qa, dact, w, 0, c, m, k, n)),
        ),
        (
            "matmul_mmq_experts",
            Box::new(|| {
                rec.matmul_mmq_experts(
                    DType::Q8_0,
                    "test",
                    qa,
                    dact,
                    None,
                    w,
                    0,
                    k * n,
                    aux,
                    aux,
                    c,
                    m,
                    k,
                    n,
                    1,
                    1,
                )
            }),
        ),
        (
            "matmul_mmq_experts_paged",
            Box::new(|| {
                rec.matmul_mmq_experts_paged(
                    DType::Q8_0,
                    "test",
                    qa,
                    dact,
                    None,
                    addr,
                    1 << 12,
                    aux,
                    0,
                    aux,
                    aux,
                    c,
                    m,
                    k,
                    n,
                    1,
                    1,
                )
            }),
        ),
    ];
    for (name, call) in &entries {
        let err = std::panic::catch_unwind(std::panic::AssertUnwindSafe(call))
            .expect_err(&format!("{name}: K = {k} was dispatched"));
        let msg = err
            .downcast_ref::<String>()
            .map(String::as_str)
            .unwrap_or_default();
        assert!(
            msg.contains("native-block K must be a nonzero multiple of 32"),
            "{name}: panicked for another reason: {msg}"
        );
    }
    drop(entries);
    rec.finish().unwrap();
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
    // Row-shaped cases. The rope family and `attention` take ROWS tokens of W heads: one
    // thread per (token, head) pair in `ROPE_WG`- / `ATTENTION_WG`-wide workgroups, so their
    // grid is N threads like the elementwise kernels'. Both runs here use one grid, so a grid
    // sized short of the pairs leaves the same rows unwritten in both and passes:
    // `rope_recorder_matches_host` and `attention_recorder_matches_host` hold the sizing to a
    // host reference.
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
    // Workgroup-per-unit kernels (attn_kv, qk_norm_rope, linear_bf16).
    const HD: usize = 64;
    const UNITS: usize = 5;
    // `linear_f32_mo` outputs.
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
            vec![f(N), f(N), f(N)],
            Box::new(|r, b| r.add(b[0], b[1], b[2], N)),
        ),
        (
            "add_scaled",
            vec![f(N), f(N)],
            Box::new(|r, b| r.add_scaled(b[0], b[1], 0.5, N)),
        ),
        ("scale", vec![f(N)], Box::new(|r, b| r.scale(b[0], 1.5, N))),
        (
            "softcap",
            vec![f(N), f(N)],
            Box::new(|r, b| r.softcap(b[0], b[1], 2.0, N)),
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
                r.hadamard(b[0], b[1], b[2], ROWS, HAD_N, HAD_BLOCK, true)
                    .unwrap()
            }),
        ),
        (
            "attn_temp",
            vec![f(N), f(N)],
            Box::new(|r, b| r.attn_temp(b[0], b[1], ROWS, W, 5, 2, 0.1, 1).unwrap()),
        ),
        (
            "moe_shared_expert_add",
            vec![f(N), f(N), f(ROWS), f(N)],
            Box::new(|r, b| r.moe_shared_expert_add(b[0], b[1], b[2], b[3], ROWS, W)),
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
            "gelu_mul_fused",
            vec![f(2 * N), f(N)],
            Box::new(|r, b| r.gelu_mul_fused(b[0], b[1], ROWS, W, None)),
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
            "moe_weight_scale",
            vec![f(N), f(ROWS)],
            Box::new(|r, b| r.moe_weight_scale(b[0], b[1], ROWS, W)),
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
            "store_f16_dyn",
            vec![f(N), (8, Fill::Zero, Act), (N * 2, Fill::Data, Act)],
            Box::new(|r, b| r.store_f16_dyn(b[0], b[1], b[2], N, 1)),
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
                )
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
            "rope",
            vec![f(N * 16), f(N * 16)],
            Box::new(|r, b| {
                r.rope(
                    b[0],
                    b[1],
                    ROWS,
                    W,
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
            vec![f(N * 16), f(N * 8)],
            Box::new(|r, b| {
                r.rope_f16(
                    b[0],
                    b[1],
                    ROWS,
                    W,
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
            vec![f(N * 16), f(8), f(N * 8)],
            Box::new(|r, b| {
                r.rope_f16(
                    b[0],
                    b[2],
                    ROWS,
                    W,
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
            vec![f(N * 16), (8, Fill::Zero, Act), f(N * 8)],
            Box::new(|r, b| {
                r.rope_f16_dyn(
                    b[0],
                    b[1],
                    b[2],
                    ROWS,
                    W,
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
            vec![f(N * 16), (8, Fill::Zero, Act), f(8), f(N * 8)],
            Box::new(|r, b| {
                r.rope_f16_dyn(
                    b[0],
                    b[1],
                    b[3],
                    ROWS,
                    W,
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
            vec![f(N * 16), (N * 32, Fill::Data, Kv)],
            Box::new(|r, b| {
                let a = b[1].device_addr().unwrap();
                r.rope_f16_at(
                    b[0],
                    b[1],
                    a,
                    ROWS,
                    W,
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
            vec![f(N * 16), f(8), (N * 32, Fill::Data, Kv)],
            Box::new(|r, b| {
                let a = b[2].device_addr().unwrap();
                r.rope_f16_at(
                    b[0],
                    b[2],
                    a,
                    ROWS,
                    W,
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
            vec![f(N * 16), (8, Fill::Zero, Act), (N * 32, Fill::Data, Kv)],
            Box::new(|r, b| {
                let a = b[2].device_addr().unwrap();
                r.rope_f16_dyn_at(
                    b[0],
                    b[1],
                    b[2],
                    a,
                    ROWS,
                    W,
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
                f(N * 16),
                (8, Fill::Zero, Act),
                f(8),
                (N * 32, Fill::Data, Kv),
            ],
            Box::new(|r, b| {
                let a = b[3].device_addr().unwrap();
                r.rope_f16_dyn_at(
                    b[0],
                    b[1],
                    b[3],
                    a,
                    ROWS,
                    W,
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
            Box::new(|r, b| r.rmsnorm_add(b[0], b[1], b[2], ROWS, W, 1e-6)),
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
        eprintln!("skip: splitk_reduce and attn_pv_reduce need the f16 cooperative matrix tier");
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

/// Record `op` on `be` with `dispatch_wide`'s split point at `split` (`None` = the real one)
/// and return how many dispatches took the 2-D split and every grid recorded.
fn record_counting_grids(
    be: &VulkanBackend,
    split: Option<u32>,
    op: impl FnOnce(&Recorder),
) -> (u32, crate::recorder::TestGrids) {
    use std::cell::Cell;
    WIDE_SPLIT_AT.with(|c| c.set(split));
    WIDE_SPLITS.with(|c| c.set(0));
    let ((), grids) = crate::recorder::capture_test_grids(|| {
        let rec = be.recorder().unwrap();
        op(&rec);
        rec.finish().unwrap();
    });
    WIDE_SPLIT_AT.with(|c| c.set(None));
    (WIDE_SPLITS.with(Cell::get), grids)
}

/// The grid `dispatch_wide` records for `groups` workgroups at split point `split`.
fn wide_grid(groups: u32, split: Option<u32>) -> [u32; 3] {
    match split {
        Some(s) if groups > s => [s, groups.div_ceil(s), 1],
        _ => [groups, 1, 1],
    }
}

/// A buffer of `bytes` bytes of `usage` holding `0x7FC0` in every 16-bit word: an f16 NaN, and
/// two of them an f32 NaN, so an element no dispatch wrote fails any bound.
fn nan_buffer(be: &VulkanBackend, bytes: usize, usage: BufferUsage) -> Box<dyn Buffer> {
    const NAN16: [u8; 2] = 0x7FC0u16.to_ne_bytes();
    let b = be.alloc(bytes, usage).unwrap();
    let fill: Vec<u8> = NAN16.iter().copied().cycle().take(bytes).collect();
    be.upload(b.as_ref(), &fill).unwrap();
    b
}

fn download_f32(be: &VulkanBackend, b: &dyn Buffer, n: usize) -> Vec<f32> {
    let mut v = vec![0u8; n * 4];
    be.download(b, &mut v).unwrap();
    v.as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_ne_bytes(*c))
        .collect()
}

fn download_f16(be: &VulkanBackend, b: &dyn Buffer, n: usize) -> Vec<f32> {
    let mut v = vec![0u8; n * 2];
    be.download(b, &mut v).unwrap();
    v.as_chunks::<2>()
        .0
        .iter()
        .map(|c| half::f16::from_ne_bytes(*c).to_f32())
        .collect()
}

/// Every recorder rope dispatch site against `ops::tests::host_rope`, through `dispatch_wide`
/// at two shapes: one whose last workgroup is ragged, and, with the split point lowered, one
/// whose grid takes the 2-D split and ends in a padding workgroup. Each output starts NaN, so a
/// (token, head) pair the grid leaves out fails the bound; the grid each site recorded is
/// pinned to one thread per pair in `ROPE_WG`-wide workgroups, so a grid too large fails too.
/// `elementwise_ops_split_wide_grids` cannot catch a short grid: both of its runs use one.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn rope_recorder_matches_host() {
    use crate::ops::tests::host_rope;
    const HD: usize = 16;
    // Short of HD, so the pass-through tail is covered too.
    const RD: usize = 12;
    const THETA: f32 = 1e4;
    // The device's pow/sin/cos against the host's, at positions under 32, on inputs in
    // [-1, 1]: the eager `rope_matches_host`'s bound.
    const TOL_F32: f32 = 1e-4;
    // The f16 builds also round outputs under 2 in magnitude to half precision, half an ulp
    // of which is 2^-11 (4.9e-4) in [1, 2).
    const TOL_F16: f32 = 1e-3;
    const POS: usize = 2;
    // The record-once builds read their position from `params`.
    const P_POS: u32 = 3;
    #[derive(Clone, Copy)]
    enum Out {
        F32,
        F16,
        F16At,
    }
    type RopeOp<'a> = Box<dyn Fn(&Recorder, &dyn Buffer, usize, usize) + 'a>;

    let be = be_with(|_| {});
    let ff: Vec<f32> = (0..RD / 2).map(|i| 1.0 + 0.5 * i as f32).collect();
    let ffb = upf32(&be, &ff);
    let params = be.alloc(8, BufferUsage::Activations).unwrap();
    be.upload(params.as_ref(), bytemuck::cast_slice(&[P_POS, 0]))
        .unwrap();
    let (ffb, params) = (ffb.as_ref(), params.as_ref());
    let rf = be.rope_freq_table(THETA, RD).unwrap();
    let rf = rf.as_ref();
    // (tokens, heads, split point): 143 pairs in three workgroups, the last ragged; then 645
    // pairs in 11 workgroups, split at three into a 3 x 4 grid with one padding workgroup.
    for (t, nh, split) in [(13usize, 11usize, None), (5, 129, Some(3u32))] {
        let n = t * nh * HD;
        let x: Vec<f32> = (0..n)
            .map(|i| ((i * 37) % 101) as f32 * 0.02 - 1.0)
            .collect();
        let xb = upf32(&be, &x);
        let xb = xb.as_ref();
        let rope = |neox, back, ff: bool| -> RopeOp {
            Box::new(move |r, y, t, nh| {
                let ff = ff.then_some(ffb);
                r.rope(xb, y, t, nh, HD, RD, THETA, rf, POS, ff, neox, back)
            })
        };
        let cases: Vec<(&str, Out, u32, bool, bool, bool, RopeOp)> = vec![
            (
                "rope",
                Out::F32,
                POS as u32,
                false,
                false,
                false,
                rope(false, false, false),
            ),
            (
                "rope_neox",
                Out::F32,
                POS as u32,
                false,
                true,
                false,
                rope(true, false, false),
            ),
            (
                "rope_back",
                Out::F32,
                POS as u32,
                false,
                false,
                true,
                rope(false, true, false),
            ),
            (
                "rope_ff",
                Out::F32,
                POS as u32,
                true,
                false,
                false,
                rope(false, false, true),
            ),
            (
                "rope_ff_neox",
                Out::F32,
                POS as u32,
                true,
                true,
                false,
                rope(true, false, true),
            ),
            (
                "rope_ff_back",
                Out::F32,
                POS as u32,
                true,
                false,
                true,
                rope(false, true, true),
            ),
            (
                "rope_f16",
                Out::F16,
                POS as u32,
                false,
                false,
                false,
                Box::new(|r, y, t, nh| r.rope_f16(xb, y, t, nh, HD, RD, THETA, rf, POS, 0, None)),
            ),
            (
                "rope_f16_ff",
                Out::F16,
                POS as u32,
                true,
                false,
                false,
                Box::new(|r, y, t, nh| {
                    r.rope_f16(xb, y, t, nh, HD, RD, THETA, rf, POS, 0, Some(ffb))
                }),
            ),
            (
                "rope_f16_dyn",
                Out::F16,
                P_POS,
                false,
                false,
                false,
                Box::new(|r, y, t, nh| {
                    r.rope_f16_dyn(xb, params, y, t, nh, HD, RD, THETA, rf, 0, None)
                }),
            ),
            (
                "rope_f16_dyn_ff",
                Out::F16,
                P_POS,
                true,
                false,
                false,
                Box::new(|r, y, t, nh| {
                    r.rope_f16_dyn(xb, params, y, t, nh, HD, RD, THETA, rf, 0, Some(ffb))
                }),
            ),
            (
                "rope_f16_bda",
                Out::F16At,
                POS as u32,
                false,
                false,
                false,
                Box::new(|r, y, t, nh| {
                    let a = y.device_addr().unwrap();
                    r.rope_f16_at(xb, y, a, t, nh, HD, RD, THETA, rf, POS, 0, None)
                }),
            ),
            (
                "rope_f16_ff_bda",
                Out::F16At,
                POS as u32,
                true,
                false,
                false,
                Box::new(|r, y, t, nh| {
                    let a = y.device_addr().unwrap();
                    r.rope_f16_at(xb, y, a, t, nh, HD, RD, THETA, rf, POS, 0, Some(ffb))
                }),
            ),
            (
                "rope_f16_dyn_bda",
                Out::F16At,
                P_POS,
                false,
                false,
                false,
                Box::new(|r, y, t, nh| {
                    let a = y.device_addr().unwrap();
                    r.rope_f16_dyn_at(xb, params, y, a, t, nh, HD, RD, THETA, rf, 0, None)
                }),
            ),
            (
                "rope_f16_dyn_ff_bda",
                Out::F16At,
                P_POS,
                true,
                false,
                false,
                Box::new(|r, y, t, nh| {
                    let a = y.device_addr().unwrap();
                    r.rope_f16_dyn_at(xb, params, y, a, t, nh, HD, RD, THETA, rf, 0, Some(ffb))
                }),
            ),
        ];
        for (name, out, pos0, with_ff, neox, back, op) in &cases {
            let (y, tol) = match out {
                Out::F32 => (nan_buffer(&be, n * 4, BufferUsage::Activations), TOL_F32),
                Out::F16 => (nan_buffer(&be, n * 2, BufferUsage::Activations), TOL_F16),
                Out::F16At => (nan_buffer(&be, n * 2, BufferUsage::KvCache), TOL_F16),
            };
            let (n_split, grids) = record_counting_grids(&be, split, |r| op(r, y.as_ref(), t, nh));
            assert_eq!(n_split > 0, split.is_some(), "{name} {t}x{nh}: split taken");
            let got = match out {
                Out::F32 => download_f32(&be, y.as_ref(), n),
                Out::F16 | Out::F16At => download_f16(&be, y.as_ref(), n),
            };
            let ff = with_ff.then_some(&ff[..]);
            let want = host_rope(&x, t, nh, HD, RD, THETA, *pos0 as usize, ff, *neox, *back);
            let worst = got
                .iter()
                .zip(&want)
                .fold(0f32, |a, (g, w)| a.max((g - w).abs()));
            eprintln!("{name} {t}x{nh}: worst |gpu - host| {worst:.3e}");
            for (i, (g, w)) in got.iter().zip(&want).enumerate() {
                assert!(
                    (g - w).abs() <= tol,
                    "{name} {t}x{nh}: element {i} (token {}, head {}): {g} vs {w}",
                    i / (nh * HD),
                    i / HD % nh,
                );
            }
            let groups = (t * nh).div_ceil(ROPE_WG) as u32;
            assert_eq!(
                grids,
                [(*name, wide_grid(groups, split))],
                "{name} {t}x{nh}"
            );
        }
    }
}

/// `Recorder::attention` against the per-kernel harness's reference for `attn.comp`
/// (`kernel_precision::attention::check_online_attention`) at a ragged last workgroup and,
/// with the split point lowered, through `dispatch_wide`'s 2-D split with a padding workgroup.
/// The output starts NaN, so a (token, head) pair the grid leaves out fails the bound; the
/// recorded grid is pinned to one thread per pair in `ATTENTION_WG`-wide workgroups, so a grid
/// too large fails too.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn attention_recorder_matches_host() {
    use crate::kernel_precision::attention::check_online_attention;
    const HD: usize = 16;
    const NKV: usize = 4;
    let be = be_with(|_| {});
    // (tokens, heads, split point): 156 pairs in three workgroups, the last ragged; then 660
    // pairs in 11 workgroups, split at three into a 3 x 4 grid with one padding workgroup.
    for (t, nh, split) in [(13usize, 12usize, None), (5, 132, Some(3u32))] {
        let q: Vec<f32> = (0..t * nh * HD).map(|i| (i as f32 * 0.013).sin()).collect();
        let k: Vec<f32> = (0..t * NKV * HD)
            .map(|i| (i as f32 * 0.017).cos())
            .collect();
        let v: Vec<f32> = (0..t * NKV * HD)
            .map(|i| ((i * 37) % 101) as f32 * 0.02 - 1.0)
            .collect();
        let (qb, kb, vb) = (upf32(&be, &q), upf32(&be, &k), upf32(&be, &v));
        let o = nan_buffer(&be, t * nh * HD * 4, BufferUsage::Activations);
        let (n_split, grids) = record_counting_grids(&be, split, |r| {
            r.attention(
                qb.as_ref(),
                kb.as_ref(),
                vb.as_ref(),
                o.as_ref(),
                t,
                nh,
                NKV,
                HD,
            )
        });
        assert_eq!(n_split > 0, split.is_some(), "{t}x{nh}: split taken");
        let got = download_f32(&be, o.as_ref(), t * nh * HD);
        check_online_attention(&q, &k, &v, (t, nh, NKV, HD), &got)
            .unwrap_or_else(|why| panic!("{t}x{nh}: {why}"));
        let groups = (t * nh).div_ceil(ATTENTION_WG) as u32;
        assert_eq!(grids, [("attention", wide_grid(groups, split))], "{t}x{nh}");
    }
}

/// `Recorder::moe_ep_band_remap` against the host remap it implements, over a packed
/// assignment count whose last workgroup is ragged. Every id starts nonzero and outside
/// `[0, hi - lo)`, and every weight nonzero, so an assignment the grid leaves out keeps a value
/// the remap never produces; the recorded grid is pinned to one thread per assignment in
/// `MOE_EP_BAND_REMAP_WG`-wide workgroups, so a grid too large fails too.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn moe_ep_band_remap_matches_host() {
    // 13 rows of top-8: 104 assignments in two workgroups, the last ragged.
    const N: usize = 13 * 8;
    const N_EXPERT: u32 = 32;
    let (lo, hi) = (8u32, 16u32);
    let be = be_with(|_| {});
    // Ids 1..N_EXPERT: in band for some assignments, below and above it for others.
    let ids: Vec<u32> = (0..N as u32)
        .map(|i| 1 + (i * 7) % (N_EXPERT - 1))
        .collect();
    let wts: Vec<f32> = (0..N).map(|i| 0.1 + i as f32 * 0.01).collect();
    let in_band = |id: u32| (lo..hi).contains(&id);
    assert!(ids.iter().any(|&id| in_band(id)) && ids.iter().any(|&id| !in_band(id)));
    let want_ids: Vec<u32> = ids
        .iter()
        .map(|&id| if in_band(id) { id - lo } else { 0 })
        .collect();
    let want_wts: Vec<f32> = ids
        .iter()
        .zip(&wts)
        .map(|(&id, &w)| if in_band(id) { w } else { 0.0 })
        .collect();
    // The remap's own guard: no starting value equals what the remap writes there.
    assert!(ids.iter().zip(&want_ids).all(|(a, b)| a != b));
    let idb = be.alloc(N * 4, BufferUsage::Activations).unwrap();
    be.upload(idb.as_ref(), bytemuck::cast_slice(&ids)).unwrap();
    let wb = upf32(&be, &wts);
    let (_, grids) = record_counting_grids(&be, None, |r| {
        r.moe_ep_band_remap(idb.as_ref(), wb.as_ref(), N, lo, hi)
    });
    let bits = |v: &[f32]| v.iter().map(|w| w.to_bits()).collect::<Vec<_>>();
    // Ids are read back through the f32 helper's bytes: the remap writes them exactly.
    let got_ids = bits(&download_f32(&be, idb.as_ref(), N));
    let got_wts = download_f32(&be, wb.as_ref(), N);
    assert_eq!(got_ids, want_ids);
    // Exact: the remap copies a weight or writes 0.0.
    assert_eq!(bits(&got_wts), bits(&want_wts));
    let groups = N.div_ceil(MOE_EP_BAND_REMAP_WG) as u32;
    assert_eq!(grids, [("moe_ep_band_remap", [groups, 1, 1])]);
}

/// The dense tiled GEMMs without matrix units (`matmul_mmq_at` for every
/// `MOE_MMQ_DTYPES` build, `matmul_fma_at`, the resident `matmul_mmq_q4k` / `matmul_mmq_q6k`)
/// record through `dispatch_wide`, and their shaders rebuild the flat tile index from the 2-D
/// grid. With the split point lowered, each must take the split and write exactly the bytes
/// the unsplit grid writes, with `GUARD` sentinel bytes past every buffer left unchanged by
/// both runs. One shape's tile count is a multiple of the split width; the other's is not, so
/// its split grid ends in padding workgroups, which must exit without writing.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn nc_gemm_split_grid_matches_unsplit() {
    use infr_core::DType;
    use std::cell::Cell;
    // Lowered split point; the GEMM tile is 64x64.
    const SPLIT_AT: u32 = 3;
    const K: usize = 256;
    const N: usize = 2 * 64;
    // 3 and 4 row tiles of 2 column tiles: 6 tiles (two whole rows of the split grid) and 8
    // (a third row holding one padding workgroup). Neither is a whole number of row tiles.
    const MS: [usize; 2] = [2 * 64 + 5, 3 * 64 + 5];
    const _: () = assert!((MS[0].div_ceil(64) * (N / 64)).is_multiple_of(SPLIT_AT as usize));
    const _: () = assert!(!(MS[1].div_ceil(64) * (N / 64)).is_multiple_of(SPLIT_AT as usize));
    const GUARD: usize = 1024;
    const SENTINEL: u32 = 0xDEAD_BEEF;

    let be = be_with(|_| {});
    // Every byte below 0x61, so each f16 / bf16 / fp8 / E8M0 scale and float weight built from
    // them is finite, and an output is a number a misplaced tile would change.
    let fill = |bytes: usize, salt: usize| -> Vec<u8> {
        (0..bytes)
            .map(|i| ((i * 37 + salt * 11) % 97) as u8)
            .collect()
    };
    let alloc = |data: &[u8], usage: BufferUsage| {
        let b = be.alloc(data.len() + GUARD, usage).unwrap();
        let mut init = data.to_vec();
        init.extend(SENTINEL.to_ne_bytes().iter().cycle().take(GUARD));
        be.upload(b.as_ref(), &init).unwrap();
        b
    };
    type Gemm<'a> = Box<dyn Fn(&Recorder, &[&dyn Buffer], usize) + 'a>;
    type Sizes = Box<dyn Fn(usize) -> Vec<usize>>;
    // (name, the device can run it, bytes of each buffer at m rows — the output last, call)
    let mut cases: Vec<(String, bool, Sizes, Gemm)> = Vec::new();
    let i8 = be.caps().i8_dot;
    // qa (int8 rows), dact, sact (f16 per 32-block), weight, c: the activation rows and the
    // output padded to whole 64-row tiles, as the mmq callers allocate them.
    let mmq_bufs = |dt: DType| -> Sizes {
        let (be_, bb) = infr_core::decode_spec::block_layout(dt);
        Box::new(move |m: usize| {
            let mpad = m.div_ceil(64) * 64;
            vec![
                mpad * K,
                mpad * K / 32 * 2,
                mpad * K / 32 * 2,
                N * K / be_ * bb,
                mpad * N * 4,
            ]
        })
    };
    for &dt in infr_core::tensor::MOE_MMQ_DTYPES {
        cases.push((
            format!("matmul_mmq_at {dt:?}"),
            i8,
            mmq_bufs(dt),
            Box::new(move |r: &Recorder, b: &[&dyn Buffer], m: usize| {
                let w = b[3].device_addr().unwrap();
                r.matmul_mmq_at(dt, b[0], b[1], b[2], w, 0, b[4], m, K, N)
            }),
        ));
    }
    cases.push((
        "matmul_mmq_q4k".into(),
        i8,
        mmq_bufs(DType::Q4K),
        Box::new(|r: &Recorder, b: &[&dyn Buffer], m: usize| {
            r.matmul_mmq_q4k(b[0], b[1], b[2], b[3], 0, b[4], m, K, N)
        }),
    ));
    cases.push((
        "matmul_mmq_q6k".into(),
        i8,
        mmq_bufs(DType::Q6K),
        Box::new(|r: &Recorder, b: &[&dyn Buffer], m: usize| {
            r.matmul_mmq_q6k(b[0], b[1], b[3], 0, b[4], m, K, N)
        }),
    ));
    for dt in [DType::F16, DType::Bf16, DType::F32] {
        cases.push((
            format!("matmul_fma_at {dt:?}"),
            true,
            // a (f32 rows; the kernel stages rows >= m as zeros), weight, c.
            Box::new(move |m: usize| {
                vec![
                    m * K * 4,
                    N * K * dt.dense_bytes(1).unwrap(),
                    m.div_ceil(64) * 64 * N * 4,
                ]
            }),
            Box::new(move |r: &Recorder, b: &[&dyn Buffer], m: usize| {
                let w = b[1].device_addr().unwrap();
                r.matmul_fma_at(dt, b[0], w, 0, b[2], m, K, N)
            }),
        ));
    }
    let run = |sizes: &[usize], gemm: &Gemm, m: usize, split: Option<u32>| {
        let live: Vec<_> = sizes
            .iter()
            .enumerate()
            .map(|(j, &bytes)| {
                let usage = if j + 1 == sizes.len() {
                    BufferUsage::Activations
                } else {
                    BufferUsage::Weights
                };
                alloc(&fill(bytes, j), usage)
            })
            .collect();
        WIDE_SPLIT_AT.with(|c| c.set(split));
        WIDE_SPLITS.with(|c| c.set(0));
        let rec = be.recorder().unwrap();
        let refs: Vec<&dyn Buffer> = live.iter().map(|b| b.as_ref()).collect();
        gemm(&rec, &refs, m);
        rec.finish().unwrap();
        WIDE_SPLIT_AT.with(|c| c.set(None));
        let out: Vec<Vec<u8>> = live
            .iter()
            .zip(sizes)
            .map(|(b, bytes)| {
                let mut v = vec![0u8; bytes + GUARD];
                be.download(b.as_ref(), &mut v).unwrap();
                v
            })
            .collect();
        (out, WIDE_SPLITS.with(Cell::get))
    };
    let mut ran = 0;
    for (name, offered, sizes, gemm) in &cases {
        if !offered {
            eprintln!("skip: {name} needs packed int8 dot");
            continue;
        }
        for m in MS {
            let sizes = sizes(m);
            let (whole, n_whole) = run(&sizes, gemm, m, None);
            let (split, n_split) = run(&sizes, gemm, m, Some(SPLIT_AT));
            assert_eq!(n_whole, 0, "{name} m={m}: the grid split below the limit");
            assert!(n_split > 0, "{name} m={m}: the grid was never split");
            for (i, (w, s)) in whole.iter().zip(&split).enumerate() {
                for (run_name, v) in [("whole", w), ("split", s)] {
                    let (tail, _) = v[sizes[i]..].as_chunks::<4>();
                    assert!(
                        tail.iter().all(|t| *t == SENTINEL.to_ne_bytes()),
                        "{name} m={m}: the {run_name} grid wrote past buffer {i}"
                    );
                }
            }
            // The output is the last buffer of every case: `c` at index 4 for the mmq GEMMs
            // (after qa, dact, sact, weight) and at index 2 for `matmul_fma_at` (after a,
            // weight). Only its first `sizes[c]` bytes are the GEMM's; the guard follows.
            let c = sizes.len() - 1;
            assert!(
                whole[c][..sizes[c]] != fill(sizes[c], c)[..],
                "{name} m={m}: the GEMM left its output as it was"
            );
            assert!(
                whole[c] == split[c],
                "{name} m={m}: the split grid wrote different bytes"
            );
            ran += 1;
        }
    }
    assert!(ran > 0, "no GEMM ran");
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
/// (`KernelLimits::workgroup_count_x`, played smaller here through `TEST_KERNEL_LIMITS`): at
/// the grid's own x count the recording finishes, one group below it the finish returns the
/// refusal by name. Every bucket count is zero, so an accepted dispatch's workgroups all exit.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn expert_grid_refusal_follows_the_device_limit() {
    use infr_core::DType;
    let be = be_with(|_| {});
    if !be.caps().i8_dot {
        eprintln!("skip: the expert mmq GEMMs need packed int8 dot");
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
                workgroup_count_x: limit,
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

/// #4 drift guard: the ONE unified [`moe_mmq_desc`] table must produce, for every dtype in
/// `MOE_MMQ_DTYPES`, the SAME `(kernel_name, nbind)` the two old hand-synced match tables did —
/// resident (`_xp`/`_xp32` + Q4_K/Q6_K wide `_xp128`/`_xp32w`) and paged (`_xpg`/`_xpg32`,
/// `nb = resident_nb + 1`). Golden is an independent stem+nb copy so a name/nb edit in
/// `moe_mmq_desc` is caught here rather than at a mid-inference `unreachable!`.
#[test]
fn moe_mmq_table_matches_frozen_names() {
    use infr_core::DType as D;
    // (dtype, kernel stem, resident binding count) — the frozen snapshot of both old tables.
    let golden: &[(D, &str, usize)] = &[
        (D::Q4_0, "q4_0", 6),
        (D::Q4_1, "q4_1", 7),
        (D::Q5_0, "q5_0", 6),
        (D::Q5_1, "q5_1", 7),
        (D::Q8_0, "q8_0", 6),
        (D::Q2K, "q2_k", 6),
        (D::Q3K, "q3_k", 6),
        (D::Q4K, "q4k", 7),
        (D::Q5K, "q5k", 7),
        (D::Q6K, "q6k", 6),
        (D::Iq4Nl, "iq4_nl", 6),
        (D::Iq4Xs, "iq4_xs", 6),
        (D::Iq2S, "iq2_s", 6),
        (D::Iq3S, "iq3_s", 6),
        (D::Mxfp4, "mxfp4", 6),
        (D::Nvfp4, "nvfp4", 6),
        (D::Q2_0, "q2_0", 6),
        (D::Pq2_0, "pq2_0", 6),
    ];
    // Golden and MOE_MMQ_DTYPES must cover exactly the same set.
    assert_eq!(golden.len(), infr_core::tensor::MOE_MMQ_DTYPES.len());
    for dt in infr_core::tensor::MOE_MMQ_DTYPES {
        assert!(
            golden.iter().any(|(g, _, _)| g == dt),
            "MOE_MMQ_DTYPES member {dt:?} missing from golden"
        );
    }
    let wide = [D::Q4K, D::Q6K];
    for &(dt, stem, nb) in golden {
        let d = moe_mmq_desc(dt).unwrap_or_else(|| panic!("moe_mmq_desc None for {dt:?}"));
        assert_eq!(d.resident_nb, nb, "{dt:?} resident_nb");
        assert_eq!(
            d.xp.0,
            format!("native_gemm_mmq_{stem}_xp").as_str(),
            "{dt:?} xp"
        );
        assert_eq!(
            d.xp32.0,
            format!("native_gemm_mmq_{stem}_xp32").as_str(),
            "{dt:?} xp32"
        );
        // paged variants + the +1 LUT binding are applied by the caller; names must match.
        assert_eq!(
            d.xpg.0,
            format!("native_gemm_mmq_{stem}_xpg").as_str(),
            "{dt:?} xpg"
        );
        assert_eq!(
            d.xpg32.0,
            format!("native_gemm_mmq_{stem}_xpg32").as_str(),
            "{dt:?} xpg32"
        );
        if wide.contains(&dt) {
            let (w128, w32w) = d.xp_wide.expect("Q4_K/Q6_K carry xp_wide");
            assert_eq!(
                w128.0,
                format!("native_gemm_mmq_{stem}_xp128").as_str(),
                "{dt:?} xp128"
            );
            assert_eq!(
                w32w.0,
                format!("native_gemm_mmq_{stem}_xp32w").as_str(),
                "{dt:?} xp32w"
            );
            let hi = d.xp_hi.as_ref().expect("Q4_K/Q6_K carry xp_hi");
            for (got, tile) in [
                (hi.xp, "xp"),
                (hi.xp32, "xp32"),
                (hi.xp128, "xp128"),
                (hi.xp32w, "xp32w"),
            ] {
                assert_eq!(
                    got.0,
                    format!("native_gemm_mmq_{stem}_{tile}_hi").as_str(),
                    "{dt:?} {tile}_hi"
                );
            }
        } else {
            assert!(d.xp_wide.is_none(), "{dt:?} must not carry xp_wide");
            assert!(d.xp_hi.is_none(), "{dt:?} must not carry xp_hi");
        }
    }
    // A dtype outside the mmq set maps to None (drives the callers' `unreachable!`).
    assert!(moe_mmq_desc(D::F32).is_none());
}

fn rmsnorm_cpu(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let n = x.len();
    let ss: f32 = x.iter().map(|v| v * v).sum::<f32>() / n as f32;
    let scale = 1.0 / (ss + eps).sqrt();
    (0..n).map(|i| x[i] * scale * w[i]).collect()
}
fn dot(w: &[f32], row: usize, ne: usize, x: &[f32]) -> f32 {
    (0..ne).map(|k| w[row * ne + k] * x[k]).sum()
}
// ggml NORM-interleaved rope of a head-dim vector in place over the first rope_dim entries.
fn rope_head(v: &mut [f32], hd: usize, rope_dim: usize, theta: f32, pos: usize) {
    for i in 0..rope_dim / 2 {
        let freq = theta.powf(-2.0 * i as f32 / rope_dim as f32);
        let ang = pos as f32 * freq;
        let (s, co) = (ang.sin(), ang.cos());
        let a = v[2 * i];
        let b = v[2 * i + 1];
        v[2 * i] = a * co - b * s;
        v[2 * i + 1] = a * s + b * co;
    }
    let _ = hd;
}

// round f32 → f16 → f32 (matches what the f16 q/k/v buffers store)
fn r16(v: &[f32]) -> Vec<f32> {
    v.iter().map(|&x| half::f16::from_f32(x).to_f32()).collect()
}
// upload f32 values as an f16 buffer
fn upf16(be: &VulkanBackend, v: &[f32]) -> Box<dyn Buffer> {
    let bits: Vec<u16> = v
        .iter()
        .map(|&x| half::f16::from_f32(x).to_bits())
        .collect();
    let b = be.alloc(bits.len() * 2, BufferUsage::Staging).unwrap();
    be.upload(b.as_ref(), bytemuck::cast_slice(&bits)).unwrap();
    b
}

// Reference attention. `window`>0 = sliding-window lower bound (gemma SWA); `scale_in`>0 overrides
// the default 1/√hd (gemma4 = 1.0). Matches attn_kv.comp and attn_softmax.comp semantics.
#[allow(clippy::too_many_arguments)]
fn attn_kv_cpu(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    q_len: usize,
    nh: usize,
    nkv: usize,
    hd: usize,
    pos_offset: usize,
    window: usize,
    scale_in: f32,
) -> Vec<f32> {
    let scale = if scale_in > 0.0 {
        scale_in
    } else {
        1.0 / (hd as f32).sqrt()
    };
    let mut o = vec![0f32; q_len * nh * hd];
    for ti in 0..q_len {
        let abs = pos_offset + ti;
        let lo = if window > 0 && abs + 1 > window {
            abs + 1 - window
        } else {
            0
        };
        for h in 0..nh {
            let kvh = h / (nh / nkv);
            let qb = (ti * nh + h) * hd;
            let mut sc = vec![0f32; abs + 1 - lo]; // valid keys [lo, abs]
            let mut mx = f32::NEG_INFINITY;
            for (jj, scj) in sc.iter_mut().enumerate() {
                let kb = ((lo + jj) * nkv + kvh) * hd;
                let d: f32 = (0..hd).map(|x| q[qb + x] * k[kb + x]).sum();
                *scj = d * scale;
                mx = mx.max(*scj);
            }
            let mut l = 0f32;
            for s in &sc {
                l += (s - mx).exp();
            }
            let ob = (ti * nh + h) * hd;
            for (jj, s) in sc.iter().enumerate() {
                let p = (s - mx).exp() / l;
                let vb = ((lo + jj) * nkv + kvh) * hd;
                for x in 0..hd {
                    o[ob + x] += p * v[vb + x];
                }
            }
        }
    }
    o
}

fn run_attn_kv(q_len: usize, kv_len: usize, nh: usize, nkv: usize, hd: usize) {
    let be = VulkanBackend::new().unwrap();
    let pos_offset = kv_len - q_len; // new tokens are the last q_len of the cache
    let gen = |n: usize, salt: usize| -> Vec<f32> {
        (0..n)
            .map(|i| (((i * 13 + salt) % 29) as f32 - 14.0) * 0.05)
            .collect()
    };
    // q/k/v are f16 on the GPU; round the reference inputs to f16 too so the test isolates the
    // attention math (not f16 rounding).
    let q = r16(&gen(q_len * nh * hd, 1));
    let k = r16(&gen(kv_len * nkv * hd, 2));
    let v = r16(&gen(kv_len * nkv * hd, 3));
    let bq = upf16(&be, &q);
    let bk = upf16(&be, &k);
    let bv = upf16(&be, &v);
    let bo = be
        .alloc(q_len * nh * hd * 4, BufferUsage::Readback)
        .unwrap();
    let rec = be.recorder().unwrap();
    rec.attn_kv(
        bq.as_ref(),
        bk.as_ref(),
        bv.as_ref(),
        bo.as_ref(),
        q_len,
        kv_len,
        nh,
        nkv,
        hd,
        pos_offset,
        0,     // full causal (no sliding window)
        0.0,   // default 1/√hd scale
        false, // k f16
        false, // v f16
        0,     // cap (unused for f16)
    );
    rec.finish().unwrap();
    let mut bytes = vec![0u8; q_len * nh * hd * 4];
    be.download(bo.as_ref(), &mut bytes).unwrap();
    let got: &[f32] = bytemuck::cast_slice(&bytes);
    let want = attn_kv_cpu(&q, &k, &v, q_len, nh, nkv, hd, pos_offset, 0, 0.0);
    let err = got
        .iter()
        .zip(&want)
        .map(|(a, b)| (a - b).abs())
        .fold(0f32, infr_testkit::nan_max);
    println!("attn_kv q_len={q_len} kv_len={kv_len} max_err={err:e}");
    assert!(err < 5e-3, "attn_kv mismatch: {err}");
}

fn run_attn_kv_split(kv_len: usize, nh: usize, nkv: usize, hd: usize, scale: f32, win: usize) {
    let be = VulkanBackend::new().unwrap();
    let _ = be.llc();
    let chunk = 512usize;
    let n_chunks = kv_len.div_ceil(chunk);
    let pos_offset = kv_len - 1; // decode: one new token at the end
    let gen = |n: usize, salt: usize| -> Vec<f32> {
        (0..n)
            .map(|i| (((i * 13 + salt) % 29) as f32 - 14.0) * 0.05)
            .collect()
    };
    let q = r16(&gen(nh * hd, 1));
    let k = r16(&gen(kv_len * nkv * hd, 2));
    let v = r16(&gen(kv_len * nkv * hd, 3));
    let bq = upf16(&be, &q);
    let bk = upf16(&be, &k);
    let bv = upf16(&be, &v);
    let bo = be.alloc(nh * hd * 4, BufferUsage::Readback).unwrap();
    let pm = be
        .alloc(nh * n_chunks * 4, BufferUsage::Activations)
        .unwrap();
    let pl = be
        .alloc(nh * n_chunks * 4, BufferUsage::Activations)
        .unwrap();
    let pacc = be
        .alloc(nh * n_chunks * hd * 4, BufferUsage::Activations)
        .unwrap();
    let rec = be.recorder().unwrap();
    rec.attn_kv_split(
        bq.as_ref(),
        bk.as_ref(),
        bv.as_ref(),
        bo.as_ref(),
        pm.as_ref(),
        pl.as_ref(),
        pacc.as_ref(),
        1,          // rows (decode shape)
        kv_len - 1, // pos of the single query row
        kv_len,
        nh,
        nkv,
        hd,
        chunk,
        n_chunks,
        scale,
        win,
        None,  // canvas_lo: causal decode, not DiffusionGemma canvas
        false, // k f16
        false, // v f16
        0,     // cap (unused for f16)
        false, // batched: decode shape stays on the per-row grid
    );
    rec.finish().unwrap();
    let mut bytes = vec![0u8; nh * hd * 4];
    be.download(bo.as_ref(), &mut bytes).unwrap();
    let got: &[f32] = bytemuck::cast_slice(&bytes);
    let want = attn_kv_cpu(&q, &k, &v, 1, nh, nkv, hd, pos_offset, win, scale);
    let err = got
        .iter()
        .zip(&want)
        .map(|(a, b)| (a - b).abs())
        .fold(0f32, infr_testkit::nan_max);
    println!("attn_kv_split kv_len={kv_len} n_chunks={n_chunks} win={win} max_err={err:e}");
    assert!(err < 5e-3, "split mismatch: {err}");
}

#[allow(clippy::too_many_arguments)]
fn run_attn_kv_split_dynac(
    kv_len: usize,
    cap: usize,
    nh: usize,
    nkv: usize,
    hd: usize,
    scale: f32,
    win: usize,
) {
    let be = VulkanBackend::new().unwrap();
    // Settle the cache figure before recording (the ladder reads it; the sweep must not run
    // with the recording open).
    let _ = be.llc();
    let chunk = cap.div_ceil(1024).max(64);
    let n_chunks = cap.div_ceil(chunk);
    let pos_offset = kv_len - 1;
    let gen = |n: usize, salt: usize| -> Vec<f32> {
        (0..n)
            .map(|i| (((i * 13 + salt) % 29) as f32 - 14.0) * 0.05)
            .collect()
    };
    let q = r16(&gen(nh * hd, 1));
    let k = r16(&gen(kv_len * nkv * hd, 2));
    let v = r16(&gen(kv_len * nkv * hd, 3));
    let bq = upf16(&be, &q);
    let bk = upf16(&be, &k);
    let bv = upf16(&be, &v);
    let bo = be.alloc(nh * hd * 4, BufferUsage::Readback).unwrap();
    let pm = be
        .alloc(nh * n_chunks * 4, BufferUsage::Activations)
        .unwrap();
    let pl = be
        .alloc(nh * n_chunks * 4, BufferUsage::Activations)
        .unwrap();
    let pacc = be
        .alloc(nh * n_chunks * hd * 4, BufferUsage::Activations)
        .unwrap();
    let params = be.alloc(8, BufferUsage::Activations).unwrap();
    be.upload(
        params.as_ref(),
        bytemuck::cast_slice(&[pos_offset as u32, kv_len as u32]),
    )
    .unwrap();
    let args = be.alloc(16, BufferUsage::Activations).unwrap();
    let rec = be.recorder().unwrap();
    let gqa = rec.attn_split_replay_gqa_heads(kv_len, nh, nkv, hd, chunk, win, false, false);
    rec.attn_live_prologue(params.as_ref(), args.as_ref(), nh / gqa, chunk, win);
    rec.attn_kv_split_dynac(
        bq.as_ref(),
        bk.as_ref(),
        bv.as_ref(),
        bo.as_ref(),
        pm.as_ref(),
        pl.as_ref(),
        pacc.as_ref(),
        params.as_ref(),
        args.as_ref(),
        kv_len,
        nh,
        nkv,
        hd,
        chunk,
        n_chunks,
        scale,
        win,
        false, // f16 KV cache
        0,     // cap (unused for f16)
    );
    rec.finish().unwrap();
    let mut bytes = vec![0u8; nh * hd * 4];
    be.download(bo.as_ref(), &mut bytes).unwrap();
    let got: &[f32] = bytemuck::cast_slice(&bytes);
    let want = attn_kv_cpu(&q, &k, &v, 1, nh, nkv, hd, pos_offset, win, scale);
    let err = got
        .iter()
        .zip(&want)
        .map(|(a, b)| (a - b).abs())
        .fold(0f32, infr_testkit::nan_max);
    println!(
        "attn_kv_split_dynac kv={kv_len} cap={cap} n_chunks={n_chunks} win={win} max_err={err:e}"
    );
    assert!(err < 5e-3, "dynac split mismatch: {err}");
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn attn_kv_split_dynac_matches_cpu() {
    run_attn_kv_split_dynac(20, 68, 16, 8, 128, 0.0, 0); // shallow: 1 live chunk, tiny cap
    run_attn_kv_split_dynac(600, 8065, 9, 3, 64, 0.0, 0); // wide bake, few live
    run_attn_kv_split_dynac(8000, 8065, 16, 8, 128, 0.0, 0); // deep: 32 live chunks
    run_attn_kv_split_dynac(130, 40960, 4, 2, 128, 0.0, 0); // huge cap (chunk floor rises)
                                                            // gemma-family replay shapes: SWA windows (span-chunked grid) + explicit scale.
    run_attn_kv_split_dynac(2050, 8065, 16, 8, 256, 0.0, 512); // gemma3 SWA deep (window << kv)
    run_attn_kv_split_dynac(300, 8065, 16, 8, 256, 0.0, 512); // SWA shallow (kv < window)
    run_attn_kv_split_dynac(700, 8065, 16, 8, 256, 0.0, 640); // window not chunk-aligned
    run_attn_kv_split_dynac(4000, 8065, 8, 2, 512, 1.0, 1024); // gemma4 hd=512, scale=1.0, SWA
    run_attn_kv_split_dynac(900, 8065, 8, 4, 256, 1.0, 0); // gemma4 full-attn (scale only)
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn attn_kv_split_matches_cpu() {
    run_attn_kv_split(600, 9, 3, 64, 0.0, 0); // 2 chunks
    run_attn_kv_split(2050, 9, 3, 64, 0.0, 0); // 5 chunks, partial last
    run_attn_kv_split(8000, 4, 2, 32, 0.0, 0); // 16 chunks
    run_attn_kv_split(830, 16, 2, 256, 0.0, 0); // qwen35 full-attn decode (hd=256 general path)
    run_attn_kv_split(2050, 16, 8, 256, 0.0, 0); // gemma SWA-shape decode (hd=256, GQA 16:8)
    run_attn_kv_split(2050, 16, 8, 256, 0.0, 512); // SWA window (chunks below lo → empty)
    run_attn_kv_split(4000, 8, 2, 512, 1.0, 1024); // gemma4 hd=512, scale=1.0, SWA
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn attn_kv_decode_matches_cpu() {
    // decode: 1 new token over a cache; 2500 exercises multi-tile flash (>TILE=1024)
    run_attn_kv(1, 200, 9, 3, 64);
    run_attn_kv(1, 13, 4, 2, 32);
    run_attn_kv(1, 1, 4, 2, 32);
    run_attn_kv(1, 2500, 9, 3, 64);
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn attn_kv_prefill_matches_cpu() {
    run_attn_kv(17, 17, 9, 3, 64);
    run_attn_kv(40, 1500, 9, 3, 64); // multi-tile prefill (kv_len > TILE)
                                     // gemma4: SWA layers (hd=256, GQA 16:8) and full layers (hd=512, GQA 16:1).
    run_attn_kv(17, 17, 16, 8, 256);
    run_attn_kv(17, 17, 16, 1, 512);
    run_attn_kv(1, 200, 16, 1, 512); // gemma4 full-layer decode
}

// upload f32 values as an f32 buffer (qk_norm_rope reads x / nw / freq_factors as f32).
fn upf32(be: &VulkanBackend, v: &[f32]) -> Box<dyn Buffer> {
    let b = be.alloc(v.len() * 4, BufferUsage::Staging).unwrap();
    be.upload(b.as_ref(), bytemuck::cast_slice(v)).unwrap();
    b
}

/// CPU reference for fused per-head QK-norm (RMSNorm over hd) + NEOX RoPE (optional freq_factors).
#[allow(clippy::too_many_arguments)]
fn qk_norm_rope_cpu(
    x: &[f32],
    nw: &[f32],
    rows: usize,
    nheads: usize,
    hd: usize,
    rope_dim: usize,
    theta: f32,
    rope_pos: usize,
    out_base: usize,
    eps: f32,
    ff: Option<&[f32]>,
) -> Vec<f32> {
    let mut y = vec![0f32; (out_base + rows) * nheads * hd];
    let hf = rope_dim / 2;
    for r in 0..rows {
        for h in 0..nheads {
            let ib = (r * nheads + h) * hd;
            let ss: f32 = (0..hd).map(|i| x[ib + i] * x[ib + i]).sum::<f32>() / hd as f32;
            let scale = 1.0 / (ss + eps).sqrt();
            let ob = ((out_base + r) * nheads + h) * hd;
            for p in 0..hf {
                let (i0, i1) = (p, p + hf);
                let a = x[ib + i0] * scale * nw[i0];
                let b = x[ib + i1] * scale * nw[i1];
                let freq = theta.powf(-2.0 * p as f32 / rope_dim as f32);
                let mut ang = (rope_pos + r) as f32 * freq;
                if let Some(ff) = ff {
                    ang /= ff[p];
                }
                let (s, c) = (ang.sin(), ang.cos());
                y[ob + i0] = a * c - b * s;
                y[ob + i1] = a * s + b * c;
            }
        }
    }
    y
}

#[allow(clippy::too_many_arguments)]
fn run_qk_norm_rope(
    rows: usize,
    nheads: usize,
    hd: usize,
    rope_dim: usize,
    theta: f32,
    rope_pos: usize,
    out_base: usize,
    with_ff: bool,
) {
    let be = VulkanBackend::new().unwrap();
    let gen = |n: usize, salt: usize| -> Vec<f32> {
        (0..n)
            .map(|i| (((i * 13 + salt) % 29) as f32 - 14.0) * 0.05)
            .collect()
    };
    let x = gen(rows * nheads * hd, 1);
    let nw: Vec<f32> = gen(hd, 2).iter().map(|v| v + 1.05).collect(); // ~gemma norm weights near 1
                                                                      // proportional-rope freq_factors: first quarter rotate (1.0), rest unrotated (1e30) — like gemma4
    let ff: Vec<f32> = (0..rope_dim / 2)
        .map(|p| if p < rope_dim / 4 { 1.0 } else { 1e30 })
        .collect();
    let bx = upf32(&be, &x);
    let bnw = upf32(&be, &nw);
    let bff = upf32(&be, &ff);
    let y_len = (out_base + rows) * nheads * hd;
    let by = be.alloc(y_len * 2, BufferUsage::Readback).unwrap(); // f16 out
    let rec = be.recorder().unwrap();
    rec.qk_norm_rope(
        bx.as_ref(),
        bnw.as_ref(),
        by.as_ref(),
        rows,
        nheads,
        hd,
        rope_dim,
        theta,
        &*be.rope_freq_table(theta, rope_dim).unwrap(),
        rope_pos,
        out_base,
        1e-6,
        if with_ff { Some(bff.as_ref()) } else { None },
    );
    rec.finish().unwrap();
    let mut bytes = vec![0u8; y_len * 2];
    be.download(by.as_ref(), &mut bytes).unwrap();
    let got: Vec<f32> = bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&c| half::f16::from_bits(u16::from_le_bytes(c)).to_f32())
        .collect();
    let want = qk_norm_rope_cpu(
        &x,
        &nw,
        rows,
        nheads,
        hd,
        rope_dim,
        theta,
        rope_pos,
        out_base,
        1e-6,
        if with_ff { Some(&ff) } else { None },
    );
    // compare only the rows the kernel actually wrote (out_base..out_base+rows)
    let mut err = 0f32;
    for r in 0..rows {
        for h in 0..nheads {
            for i in 0..hd {
                let idx = ((out_base + r) * nheads + h) * hd + i;
                err = infr_testkit::nan_max(err, (got[idx] - want[idx]).abs());
            }
        }
    }
    println!(
        "qk_norm_rope rows={rows} nheads={nheads} hd={hd} rope_dim={rope_dim} ff={with_ff} max_err={err:e}"
    );
    assert!(err < 1e-2, "qk_norm_rope mismatch: {err}");
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn qk_norm_rope_matches_cpu() {
    run_qk_norm_rope(8, 4, 128, 128, 1e6, 0, 0, false); // qwen3 hd=128
    run_qk_norm_rope(8, 4, 256, 256, 1e4, 0, 0, false); // gemma3 hd=256
    run_qk_norm_rope(17, 16, 256, 256, 1e4, 5, 0, false); // gemma4 SWA Q (out_base=0)
    run_qk_norm_rope(17, 8, 256, 256, 1e4, 5, 5, false); // gemma4 SWA K (out_base=pos)
    run_qk_norm_rope(17, 16, 512, 512, 1e6, 5, 0, false); // gemma4 full Q
    run_qk_norm_rope(17, 1, 512, 512, 1e6, 5, 5, false); // gemma4 full K
    run_qk_norm_rope(17, 16, 512, 512, 1e6, 5, 0, true); // gemma4 full Q + freq_factors
    run_qk_norm_rope(17, 1, 512, 512, 1e6, 5, 5, true); // gemma4 full K + freq_factors
}

/// The dispatched kernel names of one `attention_prefill_nonfa`: the f16-score builds
/// (`*_s16`) when `f16_scores` and the f32-score ones otherwise, never both.
fn assert_nonfa_score_kernels(
    be: &VulkanBackend,
    grids: &crate::recorder::TestGrids,
    f16_scores: bool,
    label: &str,
) {
    let (suffix, other) = if f16_scores {
        ("_s16", "")
    } else {
        ("", "_s16")
    };
    let qk = if nonfa_qk_warp(be.tuning()) {
        "attn_qk_warp"
    } else {
        "attn_qk"
    };
    let ran = |name: &str| grids.iter().any(|(k, _)| *k == name);
    for base in [qk, "attn_softmax"] {
        assert!(
            ran(&format!("{base}{suffix}")),
            "{label}: {base}{suffix} did not run"
        );
        assert!(
            !ran(&format!("{base}{other}")),
            "{label}: {base}{other} ran"
        );
    }
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn attention_prefill_nonfa_matches_cpu() {
    let be = be_with(|_| {});
    if !crate::test_has_f16_coopmat(&be, "attention_prefill_nonfa_matches_cpu") {
        return;
    }
    let split = be_with(|v| v.tune.pin("attn_pv.splits", "4"));
    // Both score layouts: the f32 tile, and the f16 one the deep-chunk fallback takes, whose
    // bound is the same.
    for f16 in [false, true] {
        // hd=128 (qwen3), full causal, default scale — the pre-existing regression cases.
        run_attn_prefill_nonfa(&be, 64, 64, 2, 1, 128, 0, 0.0, f16);
        run_attn_prefill_nonfa(&be, 128, 200, 4, 2, 128, 0, 0.0, f16);
        run_attn_prefill_nonfa(&be, 70, 70, 2, 2, 128, 0, 0.0, f16);
        run_attn_prefill_nonfa(&be, 192, 500, 2, 1, 128, 0, 0.0, f16);
        run_attn_prefill_nonfa(&be, 80, 300, 9, 3, 64, 0, 0.0, f16);
        // gemma: hd=256 (SWA, GQA 16:8) and hd=512 (full, GQA 16:1), with the sliding-window
        // mask and the scale override (gemma4 = 1.0). These are the paths the new routing
        // exercises.
        // gemma4 SWA, gemma4 full, gemma3 SWA, then SWA with non-64-aligned q.
        run_attn_prefill_nonfa(&be, 128, 300, 16, 8, 256, 100, 1.0, f16);
        run_attn_prefill_nonfa(&be, 128, 300, 16, 1, 512, 0, 1.0, f16);
        run_attn_prefill_nonfa(&be, 128, 300, 16, 8, 256, 100, 0.0, f16);
        run_attn_prefill_nonfa(&be, 70, 400, 16, 8, 256, 64, 1.0, f16);
        // Force the split-K PV path (n_splits>1) and verify the partial-sum reduce is correct,
        // incl. with a window (split reduce must respect the softmax mask) and hd=512.
        run_attn_prefill_nonfa(&split, 70, 300, 4, 2, 128, 0, 0.0, f16);
        run_attn_prefill_nonfa(&split, 128, 500, 2, 1, 128, 0, 0.0, f16);
        // SWA, long kv, then hd=512, long kv.
        run_attn_prefill_nonfa(&split, 128, 3000, 16, 8, 256, 200, 1.0, f16);
        run_attn_prefill_nonfa(&split, 128, 3000, 16, 1, 512, 0, 1.0, f16);
    }
}

/// A split override of zero falls back to the adaptive policy, like an out-of-range one,
/// instead of reaching the `ksplit` division.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn attention_zero_split_override_falls_back() {
    let zero = be_with(|v| {
        v.tune.pin("attn_pv.splits", "0");
        v.tune.pin("attn_flash.splits", "0");
    });
    if !crate::test_has_f16_coopmat(&zero, "attention_zero_split_override_falls_back") {
        return;
    }
    run_attn_prefill_nonfa(&zero, 70, 300, 4, 2, 128, 0, 0.0, false);
    run_attn_prefill_flash(&zero, 128, 500, 2, 1, 128);
    run_attn_flash_reg(&zero, 200, 600, 2, 1, 128);
}

/// With push descriptors every binding goes into the command buffer, so a recorder there
/// creates no descriptor pool.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn push_descriptor_recorder_creates_no_pool() {
    let be = be_with(|_| {});
    if be.shared.push_descriptor.is_none() {
        eprintln!("skip: push_descriptor_recorder_creates_no_pool needs VK_KHR_push_descriptor");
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

#[allow(clippy::too_many_arguments)]
fn run_attn_prefill_nonfa(
    be: &VulkanBackend,
    q_len: usize,
    kv_len: usize,
    nh: usize,
    nkv: usize,
    hd: usize,
    window: usize,
    scale: f32,
    f16_scores: bool,
) {
    let pos_offset = kv_len - q_len;
    let mpad = q_len.div_ceil(64) * 64;
    let kv_pad = kv_len.div_ceil(256) * 256; // recorder pads kv to 256 (8-warp attn_qk BN)
    let score_size = if f16_scores { 2 } else { 4 };
    let gen = |n: usize, salt: usize| -> Vec<f32> {
        (0..n)
            .map(|i| (((i * 13 + salt) % 29) as f32 - 14.0) * 0.05)
            .collect()
    };
    let q = r16(&gen(q_len * nh * hd, 1));
    let k = r16(&gen(kv_len * nkv * hd, 2));
    let v = r16(&gen(kv_len * nkv * hd, 3));
    let mut qp = q.clone();
    qp.resize(mpad * nh * hd, 0.0);
    // K/V must cover the padded kv (the kernel reads padded rows; softmax masks them).
    let mut kp = k.clone();
    kp.resize((kv_pad + 64) * nkv * hd, 0.0);
    let mut vp = v.clone();
    vp.resize((kv_pad + 64) * nkv * hd, 0.0);
    let bq = upf16(be, &qp);
    let bk = upf16(be, &kp);
    let bv = upf16(be, &vp);
    let bo = be.alloc(mpad * nh * hd * 4, BufferUsage::Readback).unwrap();
    let bs = be
        .alloc(nh * mpad * kv_pad * score_size, BufferUsage::Activations)
        .unwrap();
    let bpv = be
        .alloc(8 * mpad * nh * hd * 4, BufferUsage::Activations)
        .unwrap();
    let rec = be.recorder().unwrap();
    let ((), grids) = crate::recorder::capture_test_grids(|| {
        rec.attention_prefill_nonfa(
            bq.as_ref(),
            bk.as_ref(),
            bv.as_ref(),
            bo.as_ref(),
            bs.as_ref(),
            bpv.as_ref(),
            q_len,
            kv_len,
            nh,
            nkv,
            hd,
            pos_offset,
            window,
            scale,
            f16_scores,
        )
    });
    assert_nonfa_score_kernels(be, &grids, f16_scores, "attn_prefill_nonfa");
    rec.finish().unwrap();
    let mut bytes = vec![0u8; mpad * nh * hd * 4];
    be.download(bo.as_ref(), &mut bytes).unwrap();
    let want = attn_kv_cpu(&q, &k, &v, q_len, nh, nkv, hd, pos_offset, window, scale);
    let got: &[f32] = bytemuck::cast_slice(&bytes);
    let err = got[..q_len * nh * hd]
        .iter()
        .zip(&want)
        .map(|(a, b)| (a - b).abs())
        .fold(0f32, infr_testkit::nan_max);
    println!(
        "attn_prefill_nonfa q_len={q_len} kv_len={kv_len} f16_scores={f16_scores} \
         max_err={err:e}"
    );
    assert!(err < 5e-3, "attn_prefill_nonfa mismatch: {err}");
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn attention_prefill_flash_matches_cpu() {
    let be = be_with(|v| v.tune.pin("attn_flash.sg_rows", "false"));
    if !crate::test_has_f16_coopmat(&be, "attention_prefill_flash_matches_cpu") {
        return;
    }
    for &(q, kv, nh, nkv, hd) in &[
        (64usize, 64usize, 2usize, 1usize, 128usize),
        (128, 200, 4, 2, 128),
        (70, 70, 2, 2, 128),
        (192, 500, 2, 1, 128),
        (80, 300, 9, 3, 64),
        (448, 2000, 16, 8, 128), // qwen3-shaped, multi-block kv
    ] {
        run_attn_prefill_flash(&be, q, kv, nh, nkv, hd);
    }
    // force the split-K flash path (partial+combine) and verify the merge is correct
    let split = be_with(|v| {
        v.tune.pin("attn_flash.splits", "4");
        v.tune.pin("attn_flash.sg_rows", "false");
    });
    run_attn_prefill_flash(&split, 64, 2000, 16, 8, 128);
    run_attn_prefill_flash(&split, 128, 500, 2, 1, 128);
    // Force the bm=32 tile (otherwise selected on sub-64 KB-shared devices like NVIDIA /
    // MoltenVK, for partial tiles, and where a tuning row sets `attn_flash.force_bm32`) so the
    // small shaders get numeric-parity coverage on any GPU: the fused kernel
    // (hd=64), the warp split-K partial+combine (hd=128), and the non-warp partial
    // (`flash_warp = false`). Without this, a 64 KB device that no such row matches exercises
    // only the bm=64 build.
    let bm32 = be_with(|v| {
        v.tune.pin("attn_flash.force_bm32", "true");
        v.tune.pin("attn_flash.sg_rows", "false");
    });
    run_attn_prefill_flash(&bm32, 80, 300, 9, 3, 64); // fused attn_flash_bm32
    run_attn_prefill_flash(&bm32, 128, 200, 4, 2, 128); // warp partial+combine (bm32)
    run_attn_prefill_flash(&bm32, 448, 2000, 16, 8, 128); // warp, multi-block kv
    let bm32_nowarp = be_with(|v| {
        v.tune.pin("attn_flash.force_bm32", "true");
        v.tune.pin("attn_flash.warp", "false");
    });
    run_attn_prefill_flash(&bm32_nowarp, 128, 500, 2, 1, 128); // non-warp attn_flash_partial_bm32

    // `attn_flash.sg_rows`: attn_flash_sg at one split and at several (the cases above pin it
    // off, so a row that turns it on leaves them on the warp/own builds).
    let sg = be_with(|v| v.tune.pin("attn_flash.sg_rows", "true"));
    run_attn_prefill_flash(&sg, 70, 70, 2, 2, 128);
    run_attn_prefill_flash(&sg, 448, 2000, 16, 8, 128);
    let sg_split = be_with(|v| {
        v.tune.pin("attn_flash.sg_rows", "true");
        v.tune.pin("attn_flash.splits", "4");
    });
    run_attn_prefill_flash(&sg_split, 64, 2000, 16, 8, 128);
    run_attn_prefill_flash(&sg_split, 128, 500, 2, 1, 128);
    assert_eq!(flash_builds(&sg), ["attn_flash_sg"]);
    assert_eq!(flash_builds(&sg_split), ["attn_flash_sg"]);
}

/// `attn_flash.coopmat2`: the `VK_NV_cooperative_matrix2` flash partial against the CPU
/// reference (`run_attn_prefill_flash`'s bound, max abs error < 5e-3 on f16 Q/K/V), at one split
/// and at several, over GQA, a partial query tile, multi-block kv and kv past the last full
/// block. Skips without `caps.coopmat2` (no device on the dev box has it): the test an NVIDIA
/// Ada / Blackwell run validates the build with.
#[test]
#[ignore = "requires a Vulkan GPU with VK_NV_cooperative_matrix2"]
fn attention_prefill_flash_coopmat2_matches_cpu() {
    let be = be_with(|v| v.tune.pin("attn_flash.coopmat2", "true"));
    if !crate::test_has_f16_coopmat(&be, "attention_prefill_flash_coopmat2_matches_cpu") {
        return;
    }
    if !be.caps().coopmat2 {
        eprintln!(
            "skip: attention_prefill_flash_coopmat2_matches_cpu needs VK_NV_cooperative_matrix2"
        );
        return;
    }
    // Plain, over GQA, a partial query tile, multi-block kv, kv past the last full block and
    // a small-m deep-kv shape; planted (the two high keys that exercise the correction paths,
    // and with two KV heads or more the +inf key, see `run_attn_prefill_flash_with`) where
    // the prefix before the query rows is long enough for the planted keys to land in an
    // earlier block than the last (kv - q >= 128, as in
    // `attention_prefill_flash_rescale_skip_matches_cpu`).
    for &(q, kv, nh, nkv, hd) in &[
        (64usize, 64usize, 2usize, 1usize, 128usize),
        (128, 200, 4, 2, 128),
        (70, 70, 2, 2, 128),
        (192, 500, 2, 1, 128),
        (448, 2000, 16, 8, 128),
        (16, 2048, 8, 2, 128),
    ] {
        run_attn_prefill_flash(&be, q, kv, nh, nkv, hd);
        if kv - q >= 128 {
            run_attn_prefill_flash_with(&be, q, kv, nh, nkv, hd, true);
        }
    }
    let split = be_with(|v| {
        v.tune.pin("attn_flash.coopmat2", "true");
        v.tune.pin("attn_flash.splits", "4");
    });
    run_attn_prefill_flash(&split, 64, 2000, 16, 8, 128);
    run_attn_prefill_flash(&split, 128, 500, 2, 1, 128);
    run_attn_prefill_flash_with(&split, 64, 2000, 16, 8, 128, true);
    // Precedence: with the GQA fold, `sg_rows` and `row_own` all on, a small-m GQA deep shape
    // the fold would take (8 rows x a group of 4 = 32 folded rows, past `min_kv_deep`) still
    // takes the coopmat2 build.
    let all = be_with(|v| {
        v.tune.pin("attn_flash.coopmat2", "true");
        v.tune.pin("attn_flash.gqa_fold", "true");
        v.tune.pin("attn_flash.sg_rows", "true");
        v.tune.pin("attn_flash.row_own", "true");
    });
    let (rows, kv, nh, nkv) = (8usize, 8192usize, 32usize, 8usize);
    // The same tuning without coopmat2 folds this call, so the case shows coopmat2 overriding
    // the fold rather than a shape the fold would have passed on anyway.
    let mut no_cm2 = all.tuning().clone();
    no_cm2.flash_coopmat2 = false;
    assert!(
        flash_fold_plan(
            &no_cm2,
            all.max_shared_memory_bytes(),
            all.caps().compute_units,
            rows,
            nh,
            nkv,
            kv,
        )
        .is_some(),
        "the precedence shape is not one the GQA fold takes"
    );
    run_attn_prefill_flash(&all, rows, kv, nh, nkv, 128);
    assert_eq!(flash_builds(&be), ["attn_flash_cm2"]);
    assert_eq!(flash_builds(&split), ["attn_flash_cm2"]);
    assert_eq!(flash_builds(&all), ["attn_flash_cm2"]);
}

/// One `moe_f16_coopvec_gemv_matches_host` case and the launch shape it is there to take.
#[derive(Clone, Copy)]
struct CoopvecMoeCase {
    in_f: usize,
    out_f: usize,
    n_used: usize,
    rows: usize,
    x_per_slot: bool,
    /// `WIDE_SPLIT_AT` for the run (`None`: the real `MAX_GROUP_COUNT_X`).
    split_at: Option<u32>,
    /// The `(x, y)` workgroup grid the dispatch takes.
    grid: (u32, u32),
}

/// The fused gate/up shape (`out_f = 2 * n_ff`, shared input) and the down shape (per-slot
/// input), at one workgroup, several in one row, a 2-D split that divides exactly, and one
/// with a padding workgroup.
const COOPVEC_MOE_CASES: &[CoopvecMoeCase] = &[
    // 1 token x 4 slots x 64 tiles = 256 invocations: 4 workgroups in one row.
    CoopvecMoeCase {
        in_f: 128,
        out_f: 1024,
        n_used: 4,
        rows: 1,
        x_per_slot: false,
        split_at: None,
        grid: (4, 1),
    },
    // 3 x 2 x 32 = 192: 3 workgroups.
    CoopvecMoeCase {
        in_f: 128,
        out_f: 512,
        n_used: 2,
        rows: 3,
        x_per_slot: false,
        split_at: None,
        grid: (3, 1),
    },
    // 3 x 4 x 32 = 384: 6 workgroups, split 2 x 3 exactly.
    CoopvecMoeCase {
        in_f: 128,
        out_f: 512,
        n_used: 4,
        rows: 3,
        x_per_slot: false,
        split_at: Some(2),
        grid: (2, 3),
    },
    // 1 x 2 x 8 = 16: one partly filled workgroup.
    CoopvecMoeCase {
        in_f: 256,
        out_f: 128,
        n_used: 2,
        rows: 1,
        x_per_slot: true,
        split_at: None,
        grid: (1, 1),
    },
    // 5 x 4 x 8 = 160: 3 workgroups, split 2 x 2 with one padding workgroup.
    CoopvecMoeCase {
        in_f: 256,
        out_f: 128,
        n_used: 4,
        rows: 5,
        x_per_slot: true,
        split_at: Some(2),
        grid: (2, 2),
    },
];

/// The launch shapes `moe_f16_coopvec_gemv_matches_host` relies on, held on the host with the
/// recorder's own arithmetic (`idm_f16_coopvec_groups`, `Recorder::wide_grid`), so a case
/// that stops taking its shape fails here rather than only on a coopvec GPU.
#[test]
fn coopvec_moe_cases_take_their_grids() {
    let (mut single, mut row, mut exact_split, mut padded_split) = (false, false, false, false);
    for c in COOPVEC_MOE_CASES {
        let groups = crate::gemm::idm_f16_coopvec_groups(c.rows, c.n_used, c.out_f);
        let max_x = c.split_at.unwrap_or(Recorder::MAX_GROUP_COUNT_X);
        let grid = Recorder::wide_grid(groups, max_x);
        assert_eq!(
            grid, c.grid,
            "in_f={} out_f={} n_used={} rows={}: {groups} workgroups",
            c.in_f, c.out_f, c.n_used, c.rows
        );
        assert_eq!(
            c.split_at.is_some(),
            grid.1 > 1,
            "a lowered split point is only set where it splits"
        );
        single |= groups == 1;
        row |= groups > 1 && grid.1 == 1;
        exact_split |= grid.1 > 1 && grid.0 * grid.1 == groups;
        padded_split |= grid.1 > 1 && grid.0 * grid.1 > groups;
    }
    assert!(single && row && exact_split && padded_split);
}

/// `moe.coopvec`: the `VK_NV_cooperative_vector` MoE expert GEMV over an F16 bank against an
/// f64 host reference on the unrounded f32 activations (what the float `native_idm_f16` path
/// and the CPU compute). It is meant to catch an addressing error (wrong expert, 16-row tile,
/// K step or activation row: each an O(1) error per output), not to grade rounding. The bound
/// is the kernel's own rounding: `x` converted to f16 (a relative error of at most 2^-10 per
/// term, since an undecorated `OpFConvert` need not round to nearest) plus an f32
/// accumulation over `in_f` terms (`in_f * 2^-23` relative), both of the row's `sum |x * w|`.
///
/// Covers shared input (the fused gate/up shape, `out_f = 2 * n_ff`) and per-slot input (the
/// down shape), one token and several, and the launch shapes [`COOPVEC_MOE_CASES`] lists: a
/// single workgroup, several in one row, and the 2-D grid split (`WIDE_SPLIT_AT` lowered)
/// both dividing exactly and with a padding workgroup. `coopvec_moe_cases_take_their_grids`
/// holds those launch shapes on the host. Skips without `caps.coopvec_f16_f32` (no device on
/// the dev box has it): the test an NVIDIA run validates the build with.
#[test]
#[ignore = "requires a Vulkan GPU with VK_NV_cooperative_vector"]
fn moe_f16_coopvec_gemv_matches_host() {
    let be = be_with(|v| v.tune.pin("moe.coopvec", "true"));
    if !(be.caps().f16 && be.caps().coopvec_f16_f32) {
        eprintln!(
            "skip: moe_f16_coopvec_gemv_matches_host needs VK_NV_cooperative_vector with an \
             F16-input / F32-result entry"
        );
        return;
    }
    let n_expert = 8usize;
    for case in COOPVEC_MOE_CASES {
        let CoopvecMoeCase {
            in_f,
            out_f,
            n_used,
            rows,
            x_per_slot,
            split_at: split,
            grid,
        } = *case;
        let stride = in_f * out_f;
        let w = r16(&(0..n_expert * stride)
            .map(|i| (((i * 7 + 3) % 31) as f32 - 15.0) * 0.01)
            .collect::<Vec<_>>());
        let wbits: Vec<u16> = w
            .iter()
            .map(|&v| half::f16::from_f32(v).to_bits())
            .collect();
        let wbuf = be.alloc(wbits.len() * 2, BufferUsage::Weights).unwrap();
        be.upload(wbuf.as_ref(), bytemuck::cast_slice(&wbits))
            .unwrap();
        let n_x = if x_per_slot { rows * n_used } else { rows };
        let x: Vec<f32> = (0..n_x * in_f)
            .map(|i| (((i * 13 + 5) % 23) as f32 - 11.0) * 0.0317)
            .collect();
        let ids: Vec<u32> = (0..rows * n_used)
            .map(|i| ((i * 3 + 1) % n_expert) as u32)
            .collect();
        let xb = upf32(&be, &x);
        let idb = be.alloc(ids.len() * 4, BufferUsage::Staging).unwrap();
        be.upload(idb.as_ref(), bytemuck::cast_slice(&ids)).unwrap();
        let y = be
            .alloc(rows * n_used * out_f * 4, BufferUsage::Readback)
            .unwrap();
        WIDE_SPLIT_AT.with(|c| c.set(split));
        WIDE_SPLITS.with(|c| c.set(0));
        let rec = be.recorder().unwrap();
        rec.linear_native_id_multi(
            infr_core::DType::F16,
            wbuf.as_ref(),
            idb.as_ref(),
            n_used,
            stride,
            xb.as_ref(),
            x_per_slot,
            y.as_ref(),
            in_f,
            out_f,
            rows,
        );
        rec.finish().unwrap();
        WIDE_SPLIT_AT.with(|c| c.set(None));
        let splits = WIDE_SPLITS.with(std::cell::Cell::get);
        assert_eq!(splits > 0, grid.1 > 1, "2-D split taken: {splits}");
        let mut bytes = vec![0u8; rows * n_used * out_f * 4];
        be.download(y.as_ref(), &mut bytes).unwrap();
        let got: &[f32] = bytemuck::cast_slice(&bytes);
        let rel = 2f64.powi(-10) + in_f as f64 * 2f64.powi(-23);
        for sg in 0..rows * n_used {
            let xo = if x_per_slot { sg } else { sg / n_used } * in_f;
            let wo = ids[sg] as usize * stride;
            for o in 0..out_f {
                let (mut want, mut mag) = (0f64, 0f64);
                for k in 0..in_f {
                    let p = x[xo + k] as f64 * w[wo + o * in_f + k] as f64;
                    want += p;
                    mag += p.abs();
                }
                let err = (got[sg * out_f + o] as f64 - want).abs();
                assert!(
                    err <= rel * mag,
                    "in_f={in_f} out_f={out_f} rows={rows} x_per_slot={x_per_slot} \
                     slot {sg} out {o}: got {} want {want} (err {err:e}, bound {:e})",
                    got[sg * out_f + o],
                    rel * mag
                );
            }
        }
    }
    assert!(
        be.shared
            .kernels
            .lock()
            .unwrap()
            .contains_key("native_idm_f16_coopvec"),
        "the F16 bank did not take the coopvec build (is the weight arena 64-byte aligned?)"
    );
}

fn run_attn_prefill_flash(
    be: &VulkanBackend,
    q_len: usize,
    kv_len: usize,
    nh: usize,
    nkv: usize,
    hd: usize,
) {
    run_attn_prefill_flash_with(be, q_len, kv_len, nh, nkv, hd, false);
}

/// The flash prefill kernels skip their O rescale for a key block in which every row's
/// correction is exactly 1.0 (no row's max moved), and take it otherwise. Planted (`run_attn_prefill_flash_with`): two keys scoring far above every
/// other key, the second a little higher, so the block holding it rescales by a correction
/// between 0.5 and 1.0 and the later blocks of every row that sees it skip; and, with two
/// KV heads or more, a `+inf` key in KV head 0 early in the prefix, so
/// that head's rows take a NaN correction in every later block: that runs the NaN path, but
/// those rows are NaN whether it skips or rescales, so only their confinement to KV head 0's
/// query heads is checked. Every row whose reference
/// is finite is held to the CPU reference, over the builds and splits of
/// `attention_prefill_flash_matches_cpu`, `attn_flash_sg` among them.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn attention_prefill_flash_rescale_skip_matches_cpu() {
    const NAME: &str = "attention_prefill_flash_rescale_skip_matches_cpu";
    let be = be_with(|v| v.tune.pin("attn_flash.sg_rows", "false"));
    if !crate::test_has_f16_coopmat(&be, NAME) {
        return;
    }
    let shapes: &[(usize, usize, usize, usize, usize)] = &[
        (128, 200, 4, 2, 128),
        (70, 700, 2, 2, 128),
        (192, 500, 2, 1, 128),
        (80, 300, 9, 3, 64),
        (448, 2000, 16, 8, 128),
    ];
    for &(q, kv, nh, nkv, hd) in shapes {
        run_attn_prefill_flash_with(&be, q, kv, nh, nkv, hd, true);
    }
    let split = be_with(|v| {
        v.tune.pin("attn_flash.splits", "4");
        v.tune.pin("attn_flash.sg_rows", "false");
    });
    run_attn_prefill_flash_with(&split, 64, 2000, 16, 8, 128, true);
    run_attn_prefill_flash_with(&split, 128, 500, 2, 1, 128, true);
    let bm32 = be_with(|v| {
        v.tune.pin("attn_flash.force_bm32", "true");
        v.tune.pin("attn_flash.sg_rows", "false");
    });
    run_attn_prefill_flash_with(&bm32, 80, 300, 9, 3, 64, true);
    run_attn_prefill_flash_with(&bm32, 448, 2000, 16, 8, 128, true);
    let bm32_nowarp = be_with(|v| {
        v.tune.pin("attn_flash.force_bm32", "true");
        v.tune.pin("attn_flash.warp", "false");
    });
    run_attn_prefill_flash_with(&bm32_nowarp, 128, 500, 2, 1, 128, true);
    let nowarp_split = be_with(|v| {
        v.tune.pin("attn_flash.splits", "3");
        v.tune.pin("attn_flash.warp", "false");
    });
    run_attn_prefill_flash_with(&nowarp_split, 70, 700, 2, 2, 128, true);
    let sg = be_with(|v| v.tune.pin("attn_flash.sg_rows", "true"));
    for &(q, kv, nh, nkv, hd) in shapes.iter().filter(|s| s.4 == 128) {
        run_attn_prefill_flash_with(&sg, q, kv, nh, nkv, hd, true);
    }
    let sg_split = be_with(|v| {
        v.tune.pin("attn_flash.sg_rows", "true");
        v.tune.pin("attn_flash.splits", "4");
    });
    run_attn_prefill_flash_with(&sg_split, 64, 2000, 16, 8, 128, true);
    run_attn_prefill_flash_with(&sg_split, 128, 500, 2, 1, 128, true);
    assert_eq!(flash_builds(&sg), ["attn_flash_sg"]);
    assert_eq!(flash_builds(&sg_split), ["attn_flash_sg"]);
}

/// [`run_attn_prefill_flash`], with the rescale plants of
/// `attention_prefill_flash_rescale_skip_matches_cpu` when `plant` is set.
#[allow(clippy::too_many_arguments)]
fn run_attn_prefill_flash_with(
    be: &VulkanBackend,
    q_len: usize,
    kv_len: usize,
    nh: usize,
    nkv: usize,
    hd: usize,
    plant: bool,
) {
    let pos_offset = kv_len - q_len;
    let mpad = q_len.div_ceil(64) * 64;
    let gen = |n: usize, salt: usize| -> Vec<f32> {
        (0..n)
            .map(|i| (((i * 13 + salt) % 29) as f32 - 14.0) * 0.05)
            .collect()
    };
    let mut q = r16(&gen(q_len * nh * hd, 1));
    let mut k = r16(&gen(kv_len * nkv * hd, 2));
    let v = r16(&gen(kv_len * nkv * hd, 3));
    // The planted keys score through dimension 0 alone, where every query is 1.0.
    // Two keys far above the rest, `mid` then `big` a few tenths higher, early enough that
    // every row sees both and blocks follow `big` in every row's range.
    let (mid, big) = (pos_offset / 4, pos_offset * 3 / 4);
    let (k_mid, k_big) = (68.0f32, 72.0f32);
    let inf = (nkv >= 2 && pos_offset >= 128).then_some(pos_offset / 2);
    if plant {
        for x in q.chunks_mut(hd) {
            x[0] = 1.0;
        }
        for (j, x) in [(mid, k_mid), (big, k_big)] {
            for kvh in 0..nkv {
                let b = (j * nkv + kvh) * hd;
                k[b..b + hd].fill(0.0);
                k[b] = x;
            }
        }
        if let Some(j) = inf {
            let b = j * nkv * hd;
            k[b..b + hd].fill(0.0);
            k[b] = f32::INFINITY;
        }
    }
    let mut qp = q.clone();
    qp.resize(mpad * nh * hd, 0.0);
    let mut kp = k.clone();
    kp.resize((kv_len + 64) * nkv * hd, 0.0);
    let mut vp = v.clone();
    vp.resize((kv_len + 64) * nkv * hd, 0.0);
    let bq = upf16(be, &qp);
    let bk = upf16(be, &kp);
    let bv = upf16(be, &vp);
    let bo = be.alloc(mpad * nh * hd * 4, BufferUsage::Readback).unwrap();
    let po = be
        .alloc(8 * mpad * nh * hd * 4, BufferUsage::Activations)
        .unwrap();
    let pmb = be
        .alloc(8 * mpad * nh * 4, BufferUsage::Activations)
        .unwrap();
    let plb = be
        .alloc(8 * mpad * nh * 4, BufferUsage::Activations)
        .unwrap();
    let rec = be.recorder().unwrap();
    rec.attention_prefill_flash(
        bq.as_ref(),
        bk.as_ref(),
        bv.as_ref(),
        bo.as_ref(),
        po.as_ref(),
        pmb.as_ref(),
        plb.as_ref(),
        q_len,
        kv_len,
        nh,
        nkv,
        hd,
        pos_offset,
        FlashStage::Off,
        None,
        0.0,
    );
    rec.finish().unwrap();
    let mut bytes = vec![0u8; mpad * nh * hd * 4];
    be.download(bo.as_ref(), &mut bytes).unwrap();
    let got: &[f32] = bytemuck::cast_slice(&bytes);
    let want = attn_kv_cpu(&q, &k, &v, q_len, nh, nkv, hd, pos_offset, 0, 0.0);
    if plant {
        let label = format!("attn_prefill_flash planted q_len={q_len} kv_len={kv_len}");
        // `mid` and `big` outscore every other finite key by a wide margin. So where they
        // fall in different blocks, `big`'s block takes a correction of exp(mid - big),
        // between 0.5 and 1.0 and weighing on `mid`'s large share of O, which a skip there
        // would leave unscaled; and no later block moves the max of a row that sees `big`,
        // so its correction there is exactly exp(0) = 1.0 and the block skips.
        let scale = 1.0 / (hd as f32).sqrt();
        let mut other = f32::NEG_INFINITY;
        for (qi, x) in q.chunks(hd).enumerate() {
            let kvh = (qi % nh) / (nh / nkv);
            for j in (0..kv_len).filter(|&j| j != mid && j != big && Some(j) != inf) {
                let b = (j * nkv + kvh) * hd;
                let d: f32 = x.iter().zip(&k[b..b + hd]).map(|(a, c)| a * c).sum();
                other = other.max(d * scale);
            }
        }
        let corr = ((k_mid - k_big) * scale).exp();
        assert!(
            k_mid * scale - other > 1.0 && (0.5..1.0).contains(&corr),
            "{label}: the planted keys score {} and {} against {other}",
            k_mid * scale,
            k_big * scale
        );
        let (compared, poisoned) =
            finite_rows_match(&label, &got[..q_len * nh * hd], &want, hd, nh, 5e-3, |_| {
                false
            });
        assert!(compared > 0, "{label}: no row was compared");
        assert!(
            big / 64 < (pos_offset + q_len - 1) / 64,
            "{label}: no key block follows the big key's, so none would skip"
        );
        // The +inf key makes every row of KV head 0's query heads NaN, on the host too.
        assert_eq!(
            poisoned,
            if inf.is_some() { q_len * (nh / nkv) } else { 0 },
            "{label}: the +inf key poisoned an unexpected number of rows"
        );
        println!(
            "{label}: compared {compared} slices, {poisoned} poisoned (keys {mid} and \
             {big}, +inf key {inf:?})"
        );
        return;
    }
    let err = got[..q_len * nh * hd]
        .iter()
        .zip(&want)
        .map(|(a, b)| (a - b).abs())
        .fold(0f32, infr_testkit::nan_max);
    println!("attn_prefill_flash q_len={q_len} kv_len={kv_len} max_err={err:e}");
    assert!(err < 5e-3, "attn_prefill_flash mismatch: {err}");
}

/// Plan 27 S5: the GQA-folded flash prefill (`attn_flash.gqa_fold`), at the deep short-suffix
/// shapes the tier could not reach before. A tile row is a (token, query head) pair, so a
/// 2/4/8/16-row suffix fills a 16/32/64-row tile. Each shape is held to the CPU reference,
/// and the dispatch is checked to be the folded build at the plan's tile, grid and split
/// count. The folded output is also compared with the unfolded accumulator-O build's on the
/// same input, reporting the worst |Δ| and the KL between the two per-head output
/// distributions. That comparison is not a proof the fold ran: where the two split policies
/// happen to agree on a count, the two builds compute every row identically, and the test
/// asserts the outputs are then bit-identical.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn attention_prefill_flash_gqa_fold_matches_cpu() {
    const NAME: &str = "attention_prefill_flash_gqa_fold_matches_cpu";
    // Leave `attn_flash.sg_rows` at the device default (true on RX 7900 XTX AMD Windows and
    // RX 9060 XT RADV): `gqa_fold` must take precedence over `sg_rows` on small-m GQA calls.
    let be = be_with(|v| {
        v.tune.pin("attn_flash.gqa_fold", "true");
    });
    if !crate::test_has_f16_coopmat(&be, NAME) {
        return;
    }
    // The unfolded arm runs the same kernel without the fold. The row mapping alone moves no
    // bits, so the two outputs differ only where their split boundaries do.
    let plain_be = be_with(|v| {
        v.tune.pin("attn_flash.gqa_fold", "false");
        v.tune.pin("attn_flash.row_own", "true");
        v.tune.pin("attn_flash.sg_rows", "false");
    });
    let gen = |n: usize, salt: usize| -> Vec<f32> {
        (0..n)
            .map(|i| (((i * 13 + salt) % 29) as f32 - 14.0) * 0.05)
            .collect()
    };
    let hd = 128usize;
    // (rows, keys, nh, nkv, non-finite K/V past kv_len): deep suffixes whose folded rows fill
    // a tile, including multi-tile partial-last-tile shapes (`tile > 0` with `qr0 + qtok >
    // q_len`). The last leaves NaN/∞ in the rows past kv_len, which the masked V read must not
    // take in.
    let cases: &[(usize, usize, usize, usize, bool)] = &[
        (2, 8704, 32, 8, false),
        (4, 8704, 32, 8, false),
        (6, 8704, 32, 8, false),
        (8, 8704, 32, 4, false),
        (10, 8704, 32, 4, false),
        (8, 9000, 32, 4, false),
        (16, 8704, 16, 8, false),
        (8, 8704, 32, 4, true),
    ];
    for &(q_len, kv_len, nh, nkv, stale) in cases {
        let pos_offset = kv_len - q_len;
        let mpad = q_len.div_ceil(64) * 64;
        let q = r16(&gen(q_len * nh * hd, 1));
        let k = r16(&gen(kv_len * nkv * hd, 2));
        let v = r16(&gen(kv_len * nkv * hd, 3));
        let want = attn_kv_cpu(&q, &k, &v, q_len, nh, nkv, hd, pos_offset, 0, 0.0);
        let padrows = kv_len + 128;
        let mut qp = q.clone();
        qp.resize(mpad * nh * hd, 0.0);
        let mut kp = k.clone();
        kp.resize(padrows * nkv * hd, 0.0);
        let mut vp = v.clone();
        vp.resize(padrows * nkv * hd, 0.0);
        if stale {
            for j in kv_len..padrows {
                let x = if j % 2 == 0 { f32::NAN } else { f32::INFINITY };
                let b = j * nkv * hd;
                kp[b..b + nkv * hd].fill(x);
                vp[b..b + nkv * hd].fill(x);
            }
        }
        let run = |be: &VulkanBackend, splits: usize| -> Vec<f32> {
            let bq = upf16(be, &qp);
            let bk = upf16(be, &kp);
            let bv = upf16(be, &vp);
            let bytes = run_flash_bytes_with_splits(
                be,
                bq.as_ref(),
                bk.as_ref(),
                bv.as_ref(),
                q_len,
                kv_len,
                nh,
                nkv,
                hd,
                pos_offset,
                FlashStage::Off,
                None,
                splits,
            );
            bytemuck::cast_slice(&bytes).to_vec()
        };
        let (fold_bm, fold_splits) = flash_fold_plan(
            be.tuning(),
            be.max_shared_memory_bytes(),
            be.caps().compute_units,
            q_len,
            nh,
            nkv,
            kv_len,
        )
        .unwrap_or_else(|| {
            panic!("{NAME}: q={q_len} kv={kv_len} nh={nh} nkv={nkv} takes no fold plan")
        });
        let label = format!("{NAME} q={q_len} kv={kv_len} nh={nh} nkv={nkv} bm={fold_bm}");
        // The fold must actually have run: the partial dispatched is the folded build at
        // the plan's tile, over one workgroup a (query tile, KV head) and the plan's splits.
        // The outputs alone cannot show it: where the unfolded build happens to resolve the
        // same split boundaries, the two compute every row in the same order.
        let (got, grids) = crate::recorder::capture_test_grids(|| run(&be, fold_splits as usize));
        let (fold_name, _) = crate::gemm::attn_flash_own_fold_spv(fold_bm);
        let fold_wg = (q_len as u32).div_ceil(fold_bm / (nh / nkv) as u32) * nkv as u32;
        let partials: Vec<_> = grids
            .iter()
            .filter(|(k, _)| *k != "attn_flash_combine")
            .collect();
        assert_eq!(
            partials,
            [&(fold_name, [fold_wg, fold_splits, 1])],
            "{label}: the folded partial did not run"
        );
        let folded = &got[..q_len * nh * hd];
        let (compared, _) = finite_rows_match(&label, folded, &want, hd, nh, 5e-3, |_| false);
        assert_eq!(compared, q_len * nh, "{label}: a reference row was skipped");
        // The scratch is sized for the unfolded ceiling; the split count is what the plain
        // policy resolves, read off the dispatched grid.
        let (plain, plain_grids) = crate::recorder::capture_test_grids(|| {
            run(&plain_be, crate::tuning::ATTN_PREFILL_MAX_SPLITS as usize)
        });
        let plain_parts: Vec<_> = plain_grids
            .iter()
            .filter(|(k, _)| *k != "attn_flash_combine")
            .collect();
        let [&(plain_name, [_, plain_splits, _])] = plain_parts[..] else {
            panic!("{label}: the unfolded arm ran {plain_parts:?}");
        };
        assert!(
            plain_name.starts_with("attn_flash_own") && !plain_name.contains("fold"),
            "{label}: the unfolded arm ran {plain_name}"
        );
        let plain = &plain[..q_len * nh * hd];
        let max_delta = folded
            .iter()
            .zip(plain)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, infr_testkit::nan_max);
        if plain_splits == fold_splits {
            assert_eq!(
                max_delta, 0.0,
                "{label}: both arms ran {fold_splits} splits, so the outputs must match bit \
                 for bit"
            );
        }
        // KL between the per-(row, head) softmaxes of the two output vectors, as a second
        // view of how far the fold's bits moved (the kernel's own accuracy check above is
        // against the CPU).
        let mut max_kl = 0.0f64;
        for (a, b) in folded.chunks(hd).zip(plain.chunks(hd)) {
            let (pa, pb) = (softmax64(a), softmax64(b));
            let kl: f64 = pa.iter().zip(&pb).map(|(p, q)| p * (p / q).ln()).sum();
            max_kl = max_kl.max(kl);
        }
        println!(
            "{label}: splits={fold_splits} unfolded splits={plain_splits} max_err={:e} \
             max|Δ| unfolded={max_delta:e} max KL={max_kl:e}",
            folded
                .iter()
                .zip(&want)
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max)
        );
    }
}

/// The flash prefill takes any score scale: a YaRN file's `gain/√hd` and gemma4's 1.0 as well
/// as the default, on the routes the shared flash kernels serve here (the fused kernel, the
/// split-K partial and warp builds, the 32-row tile, the accumulator-O and subgroup-row
/// builds, the GQA fold, the staged build and the device-address reads). Each run is held to
/// the CPU reference at its own scale, the default (`0.0`, the kernels' own `1/√hd`)
/// included, and the reference must move with the scale by far more than the tolerance, so a
/// scale the kernel ignored (or a default substituted for it) fails. No comparison against a
/// host-computed `1/√hd` is made, bit for bit or otherwise: Vulkan does not guarantee a
/// correctly rounded `sqrt` or divide, so the identity guarantee is the `0.0` route itself,
/// not an equality that would fail on a driver that rounds differently.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn attention_prefill_flash_takes_any_score_scale() {
    const NAME: &str = "attention_prefill_flash_takes_any_score_scale";
    const TOL: f32 = 5e-3;
    let hd = 128usize;
    let default_scale = 1.0 / (hd as f32).sqrt();
    // Bonsai's YaRN gain on the 1/√hd scale (`Config::yarn_score_gain`), and gemma4's 1.0.
    let scales = [1.44 * default_scale, 1.0];
    type Pins = &'static [(&'static str, &'static str)];
    let routes: &[(&str, Pins)] = &[
        ("default", &[]),
        ("row_own", &[("attn_flash.row_own", "true")]),
        ("sg_rows", &[("attn_flash.sg_rows", "true")]),
        ("force_bm32", &[("attn_flash.force_bm32", "true")]),
        ("partial", &[("attn_flash.warp", "false")]),
        (
            "fused",
            &[("attn_flash.warp", "false"), ("attn_flash.splits", "1")],
        ),
        ("kv_bda", &[("attn_flash.kv_bda", "true")]),
    ];
    let gen = |n: usize, salt: u64| -> Vec<f32> {
        (0..n as u64)
            .map(|i| {
                let h = (i ^ salt.wrapping_mul(0x9E37_79B9_7F4A_7C15))
                    .wrapping_mul(0xBF58_476D_1CE4_E5B9);
                ((h >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 2.0
            })
            .collect()
    };
    // (query rows, keys, nh, nkv, GQA fold): a prefill chunk at depth, and a short deep suffix
    // the fold takes.
    let shapes: &[(usize, usize, usize, usize, bool)] =
        &[(192, 2000, 16, 8, false), (16, 8704, 16, 8, true)];
    let mut ran = 0;
    for &(name, pins) in routes {
        for &(q_len, kv_len, nh, nkv, fold) in shapes {
            let be = be_with(|v| {
                for (k, val) in pins {
                    v.tune.pin(k, val);
                }
                v.tune
                    .pin("attn_flash.gqa_fold", if fold { "true" } else { "false" });
            });
            if !crate::test_has_f16_coopmat(&be, NAME) {
                return;
            }
            let splits = if fold {
                flash_fold_plan(
                    be.tuning(),
                    be.max_shared_memory_bytes(),
                    be.caps().compute_units,
                    q_len,
                    nh,
                    nkv,
                    kv_len,
                )
                .map_or(8, |(_, n)| n as usize)
            } else {
                8
            };
            let pos_offset = kv_len - q_len;
            let mpad = q_len.div_ceil(64) * 64;
            let padrows = kv_len + 128;
            let q = r16(&gen(q_len * nh * hd, 1));
            let k = r16(&gen(kv_len * nkv * hd, 2));
            let v = r16(&gen(kv_len * nkv * hd, 3));
            let mut qp = q.clone();
            qp.resize(mpad * nh * hd, 0.0);
            let mut kp = k.clone();
            kp.resize(padrows * nkv * hd, 0.0);
            let mut vp = v.clone();
            vp.resize(padrows * nkv * hd, 0.0);
            let (bq, bk, bv) = (upf16(&be, &qp), upf16_kv(&be, &kp), upf16_kv(&be, &vp));
            let addr = bk.device_addr().zip(bv.device_addr());
            let stages: &[(FlashStage, Option<(u64, u64)>)] = &[
                (FlashStage::Off, None),
                (FlashStage::Off, addr),
                (FlashStage::Stage, None),
            ];
            for &(stage, kv_addr) in stages {
                let run = |scale: f32| -> Vec<f32> {
                    let (bytes, _) = run_flash_parts_scaled(
                        &be,
                        bq.as_ref(),
                        bk.as_ref(),
                        bv.as_ref(),
                        (q_len, kv_len, nh, nkv, hd, pos_offset),
                        stage,
                        kv_addr,
                        false,
                        splits,
                        scale,
                    );
                    bytemuck::cast_slice::<u8, f32>(&bytes)[..q_len * nh * hd].to_vec()
                };
                let label = format!(
                    "{NAME} route={name} q={q_len} kv={kv_len} stage={stage:?} bda={}",
                    kv_addr.is_some()
                );
                let want_default = attn_kv_cpu(&q, &k, &v, q_len, nh, nkv, hd, pos_offset, 0, 0.0);
                let (compared, _) = finite_rows_match(
                    &format!("{label} default scale"),
                    &run(0.0),
                    &want_default,
                    hd,
                    nh,
                    TOL,
                    |_| false,
                );
                assert_eq!(compared, q_len * nh, "{label}: a reference row was skipped");
                for &scale in &scales {
                    let want = attn_kv_cpu(&q, &k, &v, q_len, nh, nkv, hd, pos_offset, 0, scale);
                    let moved = want
                        .iter()
                        .zip(&want_default)
                        .map(|(a, b)| (a - b).abs())
                        .fold(0f32, f32::max);
                    assert!(
                        moved > 8.0 * TOL,
                        "{label} scale={scale}: the reference barely moves with the scale \
                         ({moved:e}), so the check could not tell it from the default"
                    );
                    let got = run(scale);
                    let (compared, _) = finite_rows_match(
                        &format!("{label} scale={scale}"),
                        &got,
                        &want,
                        hd,
                        nh,
                        TOL,
                        |_| false,
                    );
                    assert_eq!(compared, q_len * nh, "{label}: a reference row was skipped");
                    ran += 1;
                }
            }
        }
    }
    assert!(ran > 0, "{NAME}: no case ran");
    println!("{NAME}: {ran} scaled runs held to the CPU reference");
}

/// A row's per-head softmax in f64, for the fold's KL against the unfolded build.
fn softmax64(x: &[f32]) -> Vec<f64> {
    let max = x.iter().fold(f64::NEG_INFINITY, |m, &v| m.max(v as f64));
    let e: Vec<f64> = x.iter().map(|&v| ((v as f64) - max).exp()).collect();
    let sum: f64 = e.iter().sum();
    e.iter().map(|v| v / sum).collect()
}

/// Run one `attention_prefill_flash` and return the raw f32 output bytes (for BITWISE compares).
#[allow(clippy::too_many_arguments)]
fn run_flash_bytes(
    be: &VulkanBackend,
    bq: &dyn Buffer,
    bk: &dyn Buffer,
    bv: &dyn Buffer,
    q_len: usize,
    kv_len: usize,
    nh: usize,
    nkv: usize,
    hd: usize,
    pos_offset: usize,
    stage: FlashStage,
    kv_addr: Option<(u64, u64)>,
) -> Vec<u8> {
    run_flash_bytes_with_splits(
        be, bq, bk, bv, q_len, kv_len, nh, nkv, hd, pos_offset, stage, kv_addr, 8,
    )
}

/// [`run_flash_bytes`] with the partials scratch sized for `splits` (the GQA fold raises the
/// count past the unfolded ceiling of 8).
#[allow(clippy::too_many_arguments)]
fn run_flash_bytes_with_splits(
    be: &VulkanBackend,
    bq: &dyn Buffer,
    bk: &dyn Buffer,
    bv: &dyn Buffer,
    q_len: usize,
    kv_len: usize,
    nh: usize,
    nkv: usize,
    hd: usize,
    pos_offset: usize,
    stage: FlashStage,
    kv_addr: Option<(u64, u64)>,
    splits: usize,
) -> Vec<u8> {
    let dims = (q_len, kv_len, nh, nkv, hd, pos_offset);
    run_flash_parts_with_splits(be, bq, bk, bv, dims, stage, kv_addr, false, splits).0
}

/// The split-K partials of one flash prefill, as the combine reads them: `po`
/// `[split, mpad, nh, hd]`, `pm` and `pl` `[split, mpad, nh]`, for every scratch split.
type FlashPartials = (Vec<f32>, Vec<f32>, Vec<f32>);

/// [`run_flash_bytes`], and with `keep` the partials too. `dims` is
/// `(q_len, kv_len, nh, nkv, hd, pos_offset)`.
#[allow(clippy::too_many_arguments)]
fn run_flash_parts(
    be: &VulkanBackend,
    bq: &dyn Buffer,
    bk: &dyn Buffer,
    bv: &dyn Buffer,
    dims: (usize, usize, usize, usize, usize, usize),
    stage: FlashStage,
    kv_addr: Option<(u64, u64)>,
    keep: bool,
) -> (Vec<u8>, Option<FlashPartials>) {
    run_flash_parts_with_splits(be, bq, bk, bv, dims, stage, kv_addr, keep, 8)
}

#[allow(clippy::too_many_arguments)]
fn run_flash_parts_with_splits(
    be: &VulkanBackend,
    bq: &dyn Buffer,
    bk: &dyn Buffer,
    bv: &dyn Buffer,
    dims: (usize, usize, usize, usize, usize, usize),
    stage: FlashStage,
    kv_addr: Option<(u64, u64)>,
    keep: bool,
    splits: usize,
) -> (Vec<u8>, Option<FlashPartials>) {
    run_flash_parts_scaled(be, bq, bk, bv, dims, stage, kv_addr, keep, splits, 0.0)
}

/// [`run_flash_parts_with_splits`] at the score scale `scale` (`0.0` = the kernel's `1/√hd`).
#[allow(clippy::too_many_arguments)]
fn run_flash_parts_scaled(
    be: &VulkanBackend,
    bq: &dyn Buffer,
    bk: &dyn Buffer,
    bv: &dyn Buffer,
    dims: (usize, usize, usize, usize, usize, usize),
    stage: FlashStage,
    kv_addr: Option<(u64, u64)>,
    keep: bool,
    splits: usize,
    scale: f32,
) -> (Vec<u8>, Option<FlashPartials>) {
    let (q_len, kv_len, nh, nkv, hd, pos_offset) = dims;
    let mpad = q_len.div_ceil(64) * 64;
    let bo = be.alloc(mpad * nh * hd * 4, BufferUsage::Readback).unwrap();
    let usage = if keep {
        BufferUsage::Readback
    } else {
        BufferUsage::Activations
    };
    let po = be.alloc(splits * mpad * nh * hd * 4, usage).unwrap();
    let pmb = be.alloc(splits * mpad * nh * 4, usage).unwrap();
    let plb = be.alloc(splits * mpad * nh * 4, usage).unwrap();
    let rec = be.recorder().unwrap();
    rec.attention_prefill_flash(
        bq,
        bk,
        bv,
        bo.as_ref(),
        po.as_ref(),
        pmb.as_ref(),
        plb.as_ref(),
        q_len,
        kv_len,
        nh,
        nkv,
        hd,
        pos_offset,
        stage,
        kv_addr,
        scale,
    );
    rec.finish().unwrap();
    let mut bytes = vec![0u8; mpad * nh * hd * 4];
    be.download(bo.as_ref(), &mut bytes).unwrap();
    let parts = keep.then(|| {
        let get = |b: &dyn Buffer, n: usize| -> Vec<f32> {
            let mut raw = vec![0u8; n * 4];
            be.download(b, &mut raw).unwrap();
            bytemuck::cast_slice(&raw).to_vec()
        };
        (
            get(po.as_ref(), splits * mpad * nh * hd),
            get(pmb.as_ref(), splits * mpad * nh),
            get(plb.as_ref(), splits * mpad * nh),
        )
    });
    (bytes, parts)
}

/// The 32-row warp flash tile (`attn_flash_warp_bm32`, and its `_bda` twin) is bit-identical
/// to the 64-row one (`attn_flash_warp`, `attn_flash_warp_bda`) on the same device and input,
/// at the split-K shapes Qwen3-1.7B's prefill takes at depth: 512 query rows, 16 heads over 8
/// KV heads, hd 128, a non-zero `pos_offset`, and enough keys that the default split policy
/// takes 2, 4 and 8 splits. The tile only changes how many query rows a workgroup holds; the
/// kv blocks and fragment order are the same, so any differing byte is a tile bug. This is the
/// accuracy check behind the tuning rows that force the small tile (`attn_flash.force_bm32`).
///
/// The same comparison holds `attn_flash_own` (`attn_flash.row_own`) to `attn_flash_warp`: it
/// only moves O from the shared slab into the loop-carried accumulators, with the same
/// rescale arithmetic, so any differing byte is an accumulator or rescale bug. A shallow, a
/// deep (≥ 8k keys) and a masked-V shape (non-finite K/V left in the padded rows past
/// `kv_len`) are all covered. Without a device address the `_bda` leg keeps the shared-O
/// build, since the accumulator-O kernel has no BDA twin.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn attn_flash_warp_bm32_matches_bm64_bitwise() {
    attn_flash_warp_tiles_bitwise("attn_flash_warp_bm32_matches_bm64_bitwise", false);
}

/// [`attn_flash_warp_bm32_matches_bm64_bitwise`] with `attn_flash.fresh_acc` on: the `_fa`
/// twins of the warp tiles, the accumulator-O build and their BDA builds.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn attn_flash_warp_bm32_fa_matches_bm64_fa_bitwise() {
    attn_flash_warp_tiles_bitwise("attn_flash_warp_bm32_fa_matches_bm64_fa_bitwise", true);
}

fn attn_flash_warp_tiles_bitwise(name: &str, fresh_acc: bool) {
    let fresh = if fresh_acc { "true" } else { "false" };
    // Pinned, not left at the defaults: a row may force the small tile or the accumulator-O
    // build on this device.
    let big = be_with(|v| {
        v.tune.pin("attn_flash.force_bm32", "false");
        v.tune.pin("attn_flash.row_own", "false");
        v.tune.pin("attn_flash.sg_rows", "false");
        v.tune.pin("attn_flash.gqa_fold", "false");
        v.tune.pin("attn_flash.fresh_acc", fresh);
    });
    if !crate::test_has_f16_coopmat(&big, name) {
        return;
    }
    let need = 64 * crate::FLASH_SHARED_PER_ROW;
    if big.max_shared_memory_bytes() < need {
        eprintln!(
            "skip: {name} needs {need} B of shared memory for the 64-row tile, the device has {}",
            big.max_shared_memory_bytes()
        );
        return;
    }
    let own = be_with(|v| {
        v.tune.pin("attn_flash.force_bm32", "false");
        v.tune.pin("attn_flash.row_own", "true");
        v.tune.pin("attn_flash.sg_rows", "false");
        v.tune.pin("attn_flash.gqa_fold", "false");
        v.tune.pin("attn_flash.fresh_acc", fresh);
    });
    let small = be_with(|v| {
        v.tune.pin("attn_flash.force_bm32", "true");
        v.tune.pin("attn_flash.row_own", "false");
        v.tune.pin("attn_flash.sg_rows", "false");
        v.tune.pin("attn_flash.gqa_fold", "false");
        v.tune.pin("attn_flash.fresh_acc", fresh);
    });
    assert!(!big.tuning().flash_force_bm32 && !big.tuning().flash_row_own);
    assert!(!own.tuning().flash_force_bm32 && own.tuning().flash_row_own);
    assert!(small.tuning().flash_force_bm32 && !small.tuning().flash_row_own);
    // A hashed fill, so no two heads or rows share a pattern a tile mix-up could hide behind.
    let gen = |n: usize, salt: u64| -> Vec<f32> {
        (0..n as u64)
            .map(|i| {
                let h = (i ^ salt.wrapping_mul(0x9E37_79B9_7F4A_7C15))
                    .wrapping_mul(0xBF58_476D_1CE4_E5B9);
                ((h >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 2.0
            })
            .collect()
    };
    let (nh, nkv, hd) = (16usize, 8usize, 128usize);
    let mut bda_ran = false;
    // (query rows, keys, non-finite K/V in the padded rows past kv_len)
    let cases: &[(usize, usize, bool)] = &[
        (512, 4608, false),
        (512, 8704, false),
        (500, 8692, false),
        (512, 33280, false),
        (128, 8704, true),
    ];
    for &(q_len, kv_len, stale_kv) in cases {
        let pos_offset = kv_len - q_len;
        let mpad = q_len.div_ceil(64) * 64;
        let base_wg = ((mpad / 64) * nh) as u32;
        let splits = big.tuning().flash.count(base_wg, kv_len as u32);
        assert_eq!(splits, small.tuning().flash.count(base_wg, kv_len as u32));
        assert_eq!(splits, own.tuning().flash.count(base_wg, kv_len as u32));
        assert!(
            splits > 1,
            "q={q_len} kv={kv_len} takes {splits} split(s): the case must exercise split-K"
        );
        let padrows = kv_len + 128;
        let q = r16(&gen(q_len * nh * hd, 1));
        let k = r16(&gen(kv_len * nkv * hd, 2));
        let v = r16(&gen(kv_len * nkv * hd, 3));
        // Buffers belong to the backend that allocated them: each gets its own copy of the
        // same bytes, K/V in KvCache buffers so the BDA builds can read them by address.
        let run = |be: &VulkanBackend| -> (Vec<u8>, Option<Vec<u8>>) {
            let mut qp = q.clone();
            qp.resize(mpad * nh * hd, 0.0);
            let mut kp = k.clone();
            kp.resize(padrows * nkv * hd, 0.0);
            let mut vp = v.clone();
            vp.resize(padrows * nkv * hd, 0.0);
            if stale_kv {
                // The over-read and the masked V tiles must never let these poison a row.
                for (buf, salt) in [(&mut kp, 0usize), (&mut vp, 1usize)] {
                    for j in kv_len..padrows {
                        let x = if (j + salt) % 2 == 0 {
                            f32::NAN
                        } else {
                            f32::INFINITY
                        };
                        let b = j * nkv * hd;
                        buf[b..b + nkv * hd].fill(x);
                    }
                }
            }
            let (bq, bk, bv) = (upf16(be, &qp), upf16_kv(be, &kp), upf16_kv(be, &vp));
            let flash = |addr| {
                run_flash_bytes(
                    be,
                    bq.as_ref(),
                    bk.as_ref(),
                    bv.as_ref(),
                    q_len,
                    kv_len,
                    nh,
                    nkv,
                    hd,
                    pos_offset,
                    FlashStage::Off,
                    addr,
                )
            };
            let bound = flash(None);
            let addr = bk.device_addr().zip(bv.device_addr());
            (bound, addr.map(|a| flash(Some(a))))
        };
        let (b64, d64) = run(&big);
        let (bown, down) = run(&own);
        let (b32, d32) = run(&small);
        let out: &[f32] = bytemuck::cast_slice(&b64);
        assert!(
            out[..q_len * nh * hd]
                .iter()
                .any(|x| x.is_finite() && *x != 0.0),
            "the 64-row output is degenerate (all zero or NaN) at q={q_len} kv={kv_len}"
        );
        assert!(
            b64 == bown,
            "attn_flash_own differs from attn_flash_warp at q={q_len} kv={kv_len} \
             ({splits} splits, stale_kv={stale_kv})"
        );
        assert!(
            b64 == b32,
            "attn_flash_warp_bm32 differs from attn_flash_warp at q={q_len} kv={kv_len} \
             ({splits} splits)"
        );
        match (d64, d32) {
            (Some(d64), Some(d32)) => {
                assert!(
                    d64 == d32,
                    "attn_flash_warp_bm32_bda differs from attn_flash_warp_bda at q={q_len} \
                     kv={kv_len} ({splits} splits)"
                );
                assert!(d64 == b64, "the BDA build differs from the bound one");
                if let Some(down) = down {
                    // With `row_own` on, the device-address leg falls back to the shared-O
                    // `_bda` build (the accumulator-O kernel has no BDA twin), so this is the
                    // same kernel on two backends: a difference is cross-backend drift.
                    assert_eq!(down, d64, "the BDA leg differs across backends");
                }
                bda_ran = true;
            }
            _ => eprintln!("skip: {name} BDA leg, the KV buffers have no device address"),
        }
        println!(
            "{name}: q={q_len} kv={kv_len} splits={splits} stale_kv={stale_kv} \
             warp/own/bm32 bound and BDA identical"
        );
    }
    // The selector must have sent each backend to the build it names, or the compares above
    // compared a kernel with itself.
    let flash_kernels = |be: &VulkanBackend| -> Vec<&'static str> {
        be.built_kernel_names()
            .into_iter()
            .filter(|n| n.starts_with("attn_flash"))
            .collect()
    };
    let want = |names: &[&'static str]| -> Vec<&'static str> {
        let mut v = vec!["attn_flash_combine"];
        v.extend_from_slice(if bda_ran { names } else { &names[..1] });
        // `built_kernel_names` is sorted, and a twin's suffix reorders its pair.
        v.sort_unstable();
        v
    };
    let routed = |names: [&'static str; 2]| names.map(|n| flash_kernel_name(big.tuning(), n));
    assert_eq!(
        flash_kernels(&big),
        want(&routed(["attn_flash_warp", "attn_flash_warp_bda"]))
    );
    assert_eq!(
        flash_kernels(&own),
        want(&routed(["attn_flash_own", "attn_flash_warp_bda"]))
    );
    assert_eq!(
        flash_kernels(&small),
        want(&routed([
            "attn_flash_warp_bm32",
            "attn_flash_warp_bm32_bda"
        ]))
    );
}

/// `attn_flash_sg` (`attn_flash.sg_rows`), whose subgroups each own 16 query rows with O in
/// registers, is bit-identical to the warp flash tiles (`attn_flash_warp`,
/// `attn_flash_warp_bm32`) and `attn_flash_own` (`attn_flash.row_own`) on the same device and
/// input: the same key blocks, split ranges, accumulation orders and softmax include, so any
/// differing byte is a bug in the new build. Covers the split-K shapes Qwen3-1.7B takes at
/// depth, one split, key counts off the 64-key grid, query rows off the 64-row grid, and few
/// rows over many splits, where a split starts past the causal end of some rows. Such a row's
/// partial for that split keeps the max -1e30, and its sum and O are whatever the blocks its
/// subgroup ran left (a subgroup skips a split past all of its rows, where the warp tile may
/// run blocks of it), so they can differ between the builds: the combine must weigh them by
/// exactly 0, which it does when they are finite and the row has a split with a real max. So
/// every partial the combine reads is held finite, those dead ones are counted where a case is
/// built to make them, and every row has a split with a real max.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn attn_flash_sg_matches_warp_bitwise() {
    attn_flash_sg_vs_warp_bitwise("attn_flash_sg_matches_warp_bitwise", false);
}

/// [`attn_flash_sg_matches_warp_bitwise`] with `attn_flash.fresh_acc` on everywhere: the
/// `_fa` twins of `attn_flash_sg`, `attn_flash_warp`, `attn_flash_warp_bm32` and
/// `attn_flash_own` sum a block's P.V in the same order, so they are bit-identical to each
/// other as the plain builds are.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn attn_flash_sg_fa_matches_warp_fa_bitwise() {
    attn_flash_sg_vs_warp_bitwise("attn_flash_sg_fa_matches_warp_fa_bitwise", true);
}

fn attn_flash_sg_vs_warp_bitwise(name: &str, fresh_acc: bool) {
    let fresh = if fresh_acc { "true" } else { "false" };
    let sg = be_with(|v| {
        v.tune.pin("attn_flash.sg_rows", "true");
        v.tune.pin("attn_flash.fresh_acc", fresh);
    });
    if !crate::test_has_f16_coopmat(&sg, name) {
        return;
    }
    let gen = |n: usize, salt: u64| -> Vec<f32> {
        (0..n as u64)
            .map(|i| {
                let h = (i ^ salt.wrapping_mul(0x9E37_79B9_7F4A_7C15))
                    .wrapping_mul(0xBF58_476D_1CE4_E5B9);
                ((h >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 2.0
            })
            .collect()
    };
    // (force_bm32, row_own, label)
    let refs: &[(&str, &str, &str)] = &[
        ("true", "false", "warp_bm32"),
        ("false", "false", "warp"),
        ("false", "true", "row_own"),
    ];
    let (nh, nkv, hd) = (16usize, 8usize, 128usize);
    // (q_len, kv_len, pinned splits, a split starts past some rows' causal end)
    for &(q_len, kv_len, splits, dead) in &[
        (512usize, 4608usize, None, false),
        (512, 33280, None, false),
        (500, 8692, None, false),
        (70, 70, Some("1"), false),
        (128, 1000, Some("3"), false),
        (192, 777, Some("1"), false),
        (100, 200, Some("8"), true),
        (40, 300, Some("8"), true),
        (150, 400, Some("5"), true),
    ] {
        let pos_offset = kv_len - q_len;
        let mpad = q_len.div_ceil(64) * 64;
        let padrows = kv_len + 128;
        let q = r16(&gen(q_len * nh * hd, 1));
        let k = r16(&gen(kv_len * nkv * hd, 2));
        let v = r16(&gen(kv_len * nkv * hd, 3));
        let run = |be: &VulkanBackend, keep: bool| {
            let mut qp = q.clone();
            qp.resize(mpad * nh * hd, 0.0);
            let mut kp = k.clone();
            kp.resize(padrows * nkv * hd, 0.0);
            let mut vp = v.clone();
            vp.resize(padrows * nkv * hd, 0.0);
            let (bq, bk, bv) = (upf16(be, &qp), upf16(be, &kp), upf16(be, &vp));
            let dims = (q_len, kv_len, nh, nkv, hd, pos_offset);
            run_flash_parts(
                be,
                bq.as_ref(),
                bk.as_ref(),
                bv.as_ref(),
                dims,
                FlashStage::Off,
                None,
                keep,
            )
        };
        let with = |extra: &[(&str, &str)], sg_rows: bool| {
            be_with(|t| {
                t.tune
                    .pin("attn_flash.sg_rows", if sg_rows { "true" } else { "false" });
                t.tune.pin("attn_flash.fresh_acc", fresh);
                if let Some(n) = splits {
                    t.tune.pin("attn_flash.splits", n);
                }
                for &(key, val) in extra {
                    t.tune.pin(key, val);
                }
            })
        };
        // Pin `row_own = true` alongside `sg_rows = true` to confirm `sg_rows` takes
        // precedence over `row_own`.
        let sg_be = with(&[("attn_flash.row_own", "true")], true);
        let (got, parts) = run(&sg_be, true);
        assert!(
            sg_be.built_kernel_names().contains(&if fresh_acc {
                "attn_flash_sg_fa"
            } else {
                "attn_flash_sg"
            }),
            "{name}: the pin did not route to the sg build"
        );
        let out: &[f32] = bytemuck::cast_slice(&got);
        assert!(
            out[..q_len * nh * hd]
                .iter()
                .any(|x| x.is_finite() && *x != 0.0),
            "{name}: degenerate output at q={q_len} kv={kv_len}"
        );
        let n_splits = sg_be
            .tuning()
            .flash
            .count(((mpad / 64) * nh) as u32, kv_len as u32) as usize;
        let (po, pm, pl) = parts.unwrap();
        let mut deads = 0;
        for row in 0..mpad {
            for h in 0..nh {
                let mut real = false;
                for s in 0..n_splits {
                    let i = (s * mpad + row) * nh + h;
                    let o = &po[i * hd..(i + 1) * hd];
                    assert!(
                        pm[i].is_finite() && pm[i] >= -1e30 && pl[i].is_finite() && pl[i] >= 0.0,
                        "{name}: q={q_len} kv={kv_len} split {s} row {row} head {h}: \
                         max {} sum {}",
                        pm[i],
                        pl[i]
                    );
                    assert!(
                        o.iter().all(|x| x.is_finite()),
                        "{name}: q={q_len} kv={kv_len} split {s} row {row} head {h}: \
                         non-finite partial O"
                    );
                    if pm[i] == -1e30 {
                        deads += 1;
                    } else {
                        real = true;
                    }
                }
                assert!(
                    real,
                    "{name}: q={q_len} kv={kv_len} row {row} head {h} has no split with a \
                     real max, so the combine would weigh a dead partial"
                );
            }
        }
        assert_eq!(
            deads > 0,
            dead,
            "{name}: q={q_len} kv={kv_len} ({n_splits} splits): {deads} dead partials"
        );
        for &(bm32, row_own, label) in refs {
            let be = with(
                &[
                    ("attn_flash.force_bm32", bm32),
                    ("attn_flash.row_own", row_own),
                ],
                false,
            );
            let want = run(&be, false).0;
            let n = q_len * nh * hd * 4;
            let diff = got[..n]
                .chunks(4)
                .zip(want[..n].chunks(4))
                .filter(|(a, b)| a != b)
                .count();
            assert!(
                diff == 0,
                "{name}: attn_flash_sg differs from {label} at \
                 q={q_len} kv={kv_len} in {diff} of {} values",
                n / 4
            );
        }
        println!(
            "{name}: q={q_len} kv={kv_len} ({n_splits} splits, {deads} dead partials) \
             identical to warp, warp_bm32 and row_own"
        );
    }
}

/// Levers 2 & 5 (kv-decode-perf-levers): the shmem-staged `attn_flash_partial` builds compute
/// BIT-IDENTICALLY to the direct (non-staged) `attn_flash_partial` — they differ ONLY in where
/// the K/V f16 the coopmat consumes comes from (a direct descriptor coopMatLoad vs a shmem slab
/// filled by an f16 copy (STAGE) or `native_decode` `dqblk` decode (DEQUANT)); the QK/PV
/// coopMatMulAdd sequence is the SAME order (kf ascends 0,16,32,48… in both), so anything short
/// of bitwise equality is a staging/decoding bug, not a tolerance question. Reference is the
/// DIRECT split-K partial (`attn_flash.warp = false` + forced splits pin Off onto
/// attn_flash_partial, the same kernel the staged builds fork from — NOT the production
/// warp/fused default, whose different accumulation order would make a bitwise compare
/// meaningless).
///
/// Lever 5: staged f16 == direct f16. Lever 2: dequant-in-flash on the quant cache == direct on
/// the dequant_kv_f16 PREPASS output (proving the in-stage `dqblk` decode reproduces the prepass
/// f16 exactly, so the prepass can be skipped). GQA (nkv<nh) + multi-BN-block kv + non-zero
/// pos_offset exercise the head/kv-block addressing (the bound coopmat path has no per-tensor
/// arena base offset — vkb binds the whole cache — so BDA-style base offset-invariance N/A here).
#[test]
#[ignore = "requires a Vulkan GPU"]
fn attn_flash_stage_dequant_parity() {
    use infr_core::DType;
    // Pin Off onto the DIRECT attn_flash_partial (same kernel the staged builds fork from): no
    // register warp, forced split-K partial+combine (n_splits==1 else takes the fused
    // attn_flash). Staged/Dequant force the partial path themselves but read the same splits. A
    // per-backend `Config` value, not an `EnvGuard`: this test and
    // `attn_flash_warp_dequant_parity` both drive `attn_flash.splits`, and while they were
    // env-global one would clear the knob the other was still running under (both failed
    // together, both passed individually). Two backends, two values, no lock, no restore (R7).
    let be = be_with(|v| {
        v.tune.pin("attn_flash.warp", "false");
        v.tune.pin("attn_flash.splits", "2");
    });
    if !crate::test_has_f16_coopmat(&be, "attn_flash_stage_dequant_parity") {
        return;
    }
    let gen = |n: usize, salt: usize| -> Vec<f32> {
        (0..n)
            .map(|i| (((i * 13 + salt) % 29) as f32 - 14.0) * 0.05)
            .collect()
    };
    // finite quant block bytes (every f16 scale field's high byte < 0x40 → finite; codes/qh any)
    let synth = |n: usize, seed: usize| -> Vec<u8> {
        (0..n)
            .map(|i| ((i.wrapping_mul(2654435761) ^ seed.wrapping_mul(40503)) >> 7) as u8 % 0x40)
            .collect::<Vec<u8>>()
    };
    for &(q_len, kv_len, nh, nkv) in &[
        (128usize, 512usize, 8usize, 2usize),
        (64, 256, 4, 4),
        (128, 320, 16, 8),
    ] {
        let hd = 128usize;
        let pos_offset = kv_len - q_len;
        let mpad = q_len.div_ceil(64) * 64;
        let padrows = kv_len + 64; // Off reads tile-pad rows past kv_len (masked; must be finite)
        let bq = {
            let mut v = r16(&gen(q_len * nh * hd, 1));
            v.resize(mpad * nh * hd, 0.0);
            upf16(&be, &v)
        };
        let bk = {
            let mut v = r16(&gen(kv_len * nkv * hd, 2));
            v.resize(padrows * nkv * hd, 0.0);
            upf16(&be, &v)
        };
        let bv = {
            let mut v = r16(&gen(kv_len * nkv * hd, 3));
            v.resize(padrows * nkv * hd, 0.0);
            upf16(&be, &v)
        };
        let direct = run_flash_bytes(
            &be,
            bq.as_ref(),
            bk.as_ref(),
            bv.as_ref(),
            q_len,
            kv_len,
            nh,
            nkv,
            hd,
            pos_offset,
            FlashStage::Off,
            None,
        );
        // sanity: not vacuously all-zero / NaN (a bitwise compare would pass vacuously otherwise)
        let df: &[f32] = bytemuck::cast_slice(&direct);
        assert!(
            df[..q_len * nh * hd]
                .iter()
                .any(|x| x.is_finite() && *x != 0.0),
            "reference flash output degenerate (all zero/NaN)"
        );
        // ---- Lever 5: STAGE (f16) == direct ----
        let staged = run_flash_bytes(
            &be,
            bq.as_ref(),
            bk.as_ref(),
            bv.as_ref(),
            q_len,
            kv_len,
            nh,
            nkv,
            hd,
            pos_offset,
            FlashStage::Stage,
            None,
        );
        assert_eq!(
            direct, staged,
            "`attn_flash.stage` not bit-identical to direct attn_flash_partial \
             (q={q_len} kv={kv_len} nh={nh} nkv={nkv})"
        );
        // ---- Lever 2: DEQUANT (quant cache) == direct on the dequant_kv_f16 prepass output ----
        let ne = kv_len * nkv * hd;
        for &(dt, blk) in &[
            (DType::Q4_0, 18usize),
            (DType::Q4_1, 20),
            (DType::Q5_0, 22),
            (DType::Q5_1, 24),
        ] {
            let nblk = ne / 32;
            let kq = synth(nblk * blk, 100 + blk);
            let vq = synth(nblk * blk, 200 + blk);
            let bkq = be.alloc(kq.len(), BufferUsage::KvCache).unwrap();
            let bvq = be.alloc(vq.len(), BufferUsage::KvCache).unwrap();
            be.upload(bkq.as_ref(), &kq).unwrap();
            be.upload(bvq.as_ref(), &vq).unwrap();
            // reference: prepass-dequant the quant cache → padded f16 scratch (pad rows stay 0 →
            // finite), then the DIRECT partial reads the scratch.
            let ksc = be
                .alloc(padrows * nkv * hd * 2, BufferUsage::Activations)
                .unwrap();
            let vsc = be
                .alloc(padrows * nkv * hd * 2, BufferUsage::Activations)
                .unwrap();
            {
                let rec = be.recorder().unwrap();
                rec.dequant_kv_f16(dt, bkq.as_ref(), ksc.as_ref(), ne);
                rec.dequant_kv_f16(dt, bvq.as_ref(), vsc.as_ref(), ne);
                rec.finish().unwrap();
            }
            let deq_ref = run_flash_bytes(
                &be,
                bq.as_ref(),
                ksc.as_ref(),
                vsc.as_ref(),
                q_len,
                kv_len,
                nh,
                nkv,
                hd,
                pos_offset,
                FlashStage::Off,
                None,
            );
            let deq_test = run_flash_bytes(
                &be,
                bq.as_ref(),
                bkq.as_ref(),
                bvq.as_ref(),
                q_len,
                kv_len,
                nh,
                nkv,
                hd,
                pos_offset,
                FlashStage::Dequant(dt),
                None,
            );
            assert_eq!(
                deq_ref, deq_test,
                "`attn_flash.dequant` {dt:?} not bit-identical to direct+prepass \
                 (q={q_len} kv={kv_len} nh={nh} nkv={nkv})"
            );
            println!("flash dequant parity OK {dt:?} q={q_len} kv={kv_len} nh={nh} nkv={nkv}");
        }
    }
}

/// Lever 2 on the WARP kernel (kv-decode-perf-levers): the register-tiled
/// `attn_flash_warp_deq_*` dequant-in-flash build computes BIT-IDENTICALLY to warp+prepass.
/// Unlike the partial-parity test above (which pins `attn_flash.warp = false` to compare on
/// `attn_flash_partial`), this leaves warp ON: both the reference (warp on the dequant_kv_f16
/// f16 scratch, `Off`) and the test (warp on the quant cache, `Dequant(dt)`) dispatch
/// `attn_flash_warp[_deq]` — proving the in-stage `dqblk` decode reproduces the prepass f16
/// exactly AND the staged QK/PV accumulation order (dcol×kf2 in QK, kf in PV) matches the
/// direct warp path bit-for-bit, so the warp default can skip the prepass while keeping the
/// fast kernel. Forced splits exercise the split-K partial+combine reduce.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn attn_flash_warp_dequant_parity() {
    use infr_core::DType;
    // Leave warp ON (`flash_warp` default `true`). Force split-K so the warp partial+combine
    // reduce is covered in addition to the n_splits==1 warp path. Its own backend, so the knob
    // cannot collide with `attn_flash_stage_dequant_parity` running in parallel.
    let be = be_with(|v| v.tune.pin("attn_flash.splits", "2"));
    if !crate::test_has_f16_coopmat(&be, "attn_flash_warp_dequant_parity") {
        return;
    }
    let gen = |n: usize, salt: usize| -> Vec<f32> {
        (0..n)
            .map(|i| (((i * 13 + salt) % 29) as f32 - 14.0) * 0.05)
            .collect()
    };
    // finite quant block bytes (every f16 scale field's high byte < 0x40 → finite; codes/qh any)
    let synth = |n: usize, seed: usize| -> Vec<u8> {
        (0..n)
            .map(|i| ((i.wrapping_mul(2654435761) ^ seed.wrapping_mul(40503)) >> 7) as u8 % 0x40)
            .collect::<Vec<u8>>()
    };
    for &(q_len, kv_len, nh, nkv) in &[
        (128usize, 512usize, 8usize, 2usize),
        (64, 256, 4, 4),
        (128, 320, 16, 8),
    ] {
        let hd = 128usize;
        let pos_offset = kv_len - q_len;
        let mpad = q_len.div_ceil(64) * 64;
        let padrows = kv_len + 64; // warp reads tile-pad rows past kv_len (masked; must be finite)
        let bq = {
            let mut v = r16(&gen(q_len * nh * hd, 1));
            v.resize(mpad * nh * hd, 0.0);
            upf16(&be, &v)
        };
        let ne = kv_len * nkv * hd;
        for &(dt, blk) in &[
            (DType::Q4_0, 18usize),
            (DType::Q4_1, 20),
            (DType::Q5_0, 22),
            (DType::Q5_1, 24),
        ] {
            let nblk = ne / 32;
            let kq = synth(nblk * blk, 100 + blk);
            let vq = synth(nblk * blk, 200 + blk);
            let bkq = be.alloc(kq.len(), BufferUsage::KvCache).unwrap();
            let bvq = be.alloc(vq.len(), BufferUsage::KvCache).unwrap();
            be.upload(bkq.as_ref(), &kq).unwrap();
            be.upload(bvq.as_ref(), &vq).unwrap();
            // reference: prepass-dequant the quant cache → padded f16 scratch (pad rows 0 →
            // finite), then warp (Off) reads the scratch.
            let ksc = be
                .alloc(padrows * nkv * hd * 2, BufferUsage::Activations)
                .unwrap();
            let vsc = be
                .alloc(padrows * nkv * hd * 2, BufferUsage::Activations)
                .unwrap();
            {
                let rec = be.recorder().unwrap();
                rec.dequant_kv_f16(dt, bkq.as_ref(), ksc.as_ref(), ne);
                rec.dequant_kv_f16(dt, bvq.as_ref(), vsc.as_ref(), ne);
                rec.finish().unwrap();
            }
            let warp_ref = run_flash_bytes(
                &be,
                bq.as_ref(),
                ksc.as_ref(),
                vsc.as_ref(),
                q_len,
                kv_len,
                nh,
                nkv,
                hd,
                pos_offset,
                FlashStage::Off,
                None,
            );
            // sanity: not vacuously all-zero / NaN
            let rf: &[f32] = bytemuck::cast_slice(&warp_ref);
            assert!(
                rf[..q_len * nh * hd]
                    .iter()
                    .any(|x| x.is_finite() && *x != 0.0),
                "reference warp flash output degenerate (all zero/NaN)"
            );
            let warp_deq = run_flash_bytes(
                &be,
                bq.as_ref(),
                bkq.as_ref(),
                bvq.as_ref(),
                q_len,
                kv_len,
                nh,
                nkv,
                hd,
                pos_offset,
                FlashStage::Dequant(dt),
                None,
            );
            assert_eq!(
                warp_ref, warp_deq,
                "warp `attn_flash.dequant` {dt:?} not bit-identical to warp+prepass \
                 (q={q_len} kv={kv_len} nh={nh} nkv={nkv})"
            );
            println!("warp flash dequant parity OK {dt:?} q={q_len} kv={kv_len} nh={nh} nkv={nkv}");
        }
    }
}

/// Upload f16 K/V into a `KvCache` buffer (device-addressed → `device_addr()` is `Some`), so the
/// coopmat flash-prefill `-DKV_COOPMAT_BDA` builds can read it by 64-bit pointer.
fn upf16_kv(be: &VulkanBackend, v: &[f32]) -> Box<dyn Buffer> {
    let bits: Vec<u16> = v
        .iter()
        .map(|&x| half::f16::from_f32(x).to_bits())
        .collect();
    let b = be.alloc(bits.len() * 2, BufferUsage::KvCache).unwrap();
    be.upload(b.as_ref(), bytemuck::cast_slice(&bits)).unwrap();
    b
}

/// Run one `attention_prefill_flash_reg` and return the raw f32 output bytes (BITWISE compares).
#[allow(clippy::too_many_arguments)]
fn run_flash_reg_bytes(
    be: &VulkanBackend,
    bq: &dyn Buffer,
    bk: &dyn Buffer,
    bv: &dyn Buffer,
    q_len: usize,
    kv_len: usize,
    nh: usize,
    nkv: usize,
    hd: usize,
    pos_offset: usize,
    kv_addr: Option<(u64, u64)>,
) -> Vec<u8> {
    run_flash_reg_bytes_br(
        be, bq, bk, bv, q_len, kv_len, nh, nkv, hd, pos_offset, kv_addr, None,
    )
}

/// [`run_flash_reg_bytes`] with the row tile forced to `br` when given.
#[allow(clippy::too_many_arguments)]
fn run_flash_reg_bytes_br(
    be: &VulkanBackend,
    bq: &dyn Buffer,
    bk: &dyn Buffer,
    bv: &dyn Buffer,
    q_len: usize,
    kv_len: usize,
    nh: usize,
    nkv: usize,
    hd: usize,
    pos_offset: usize,
    kv_addr: Option<(u64, u64)>,
    br: Option<u32>,
) -> Vec<u8> {
    let mpad = q_len.div_ceil(128) * 128;
    let bo = be.alloc(mpad * nh * hd * 4, BufferUsage::Readback).unwrap();
    let po = be
        .alloc(8 * mpad * nh * hd * 4, BufferUsage::Activations)
        .unwrap();
    let pmb = be
        .alloc(8 * mpad * nh * 4, BufferUsage::Activations)
        .unwrap();
    let plb = be
        .alloc(8 * mpad * nh * 4, BufferUsage::Activations)
        .unwrap();
    let rec = be.recorder().unwrap();
    // Unforced, the recorder picks the tile itself, as a model's run does.
    match br {
        None => rec.attention_prefill_flash_reg(
            bq,
            bk,
            bv,
            bo.as_ref(),
            po.as_ref(),
            pmb.as_ref(),
            plb.as_ref(),
            q_len,
            kv_len,
            nh,
            nkv,
            hd,
            pos_offset,
            kv_addr,
        ),
        Some(br) => rec.attention_prefill_flash_reg_br(
            bq,
            bk,
            bv,
            bo.as_ref(),
            po.as_ref(),
            pmb.as_ref(),
            plb.as_ref(),
            q_len,
            kv_len,
            nh,
            nkv,
            hd,
            pos_offset,
            kv_addr,
            br,
        ),
    }
    rec.finish().unwrap();
    let mut bytes = vec![0u8; mpad * nh * hd * 4];
    be.download(bo.as_ref(), &mut bytes).unwrap();
    bytes
}

/// #74 slice 4 resurrection: the coopmat flash-prefill `-DKV_COOPMAT_BDA` builds (K/V read by 64-bit
/// device address via kv_addr.glsl `KvMat(k_addr)/(v_addr)`) compute BIT-IDENTICALLY to the bound
/// descriptor default — the ONLY change is the KV source (a bound-SSBO coopMatLoad vs a
/// buffer_reference coopMatLoad off the same bytes), the QK/PV coopMatMulAdd order is untouched, so
/// anything short of bytewise equality is an addressing bug. This is the correctness bar for the
/// opt-in flag (on RADV/RDNA3 the BDA arm merely regresses perf; it must never change results).
/// Covers the hd==128 coopmat-prefill kernels gpu_seam hits: the register-O warp default
/// (`attn_flash_warp`), the split-K partial reduce, the non-warp `attn_flash_partial`, the bm=32
/// tile, and the (test-only) register-O `attn_flash_reg`. GQA (nkv<nh), multi-BN-block kv, and a
/// non-zero pos_offset exercise the head/kv addressing the BDA offset must reproduce exactly.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn attn_flash_coopmat_bda_parity() {
    let gen = |n: usize, salt: usize| -> Vec<f32> {
        (0..n)
            .map(|i| (((i * 13 + salt) % 29) as f32 - 14.0) * 0.05)
            .collect()
    };
    // The four `attention_prefill_flash` build selections, each as its own backend + tier
    // config, `attn_flash.sg_rows` pinned off so the bound build is the BDA one's twin. These
    // used to be four `EnvGuard` cases over ONE backend; the tiers are now
    // resolved at construction, so a case IS a backend (R7 — no env, no serialization).
    #[allow(clippy::type_complexity)]
    let cases: Vec<(VulkanBackend, &str)> = vec![
        (
            be_with(|v| v.tune.pin("attn_flash.sg_rows", "false")),
            "warp (n_splits default)",
        ),
        (
            be_with(|v| {
                v.tune.pin("attn_flash.splits", "2");
                v.tune.pin("attn_flash.sg_rows", "false");
            }),
            "warp split-K partial+combine",
        ),
        (
            be_with(|v| {
                v.tune.pin("attn_flash.warp", "false");
                v.tune.pin("attn_flash.splits", "2");
            }),
            "non-warp attn_flash_partial",
        ),
        (
            be_with(|v| {
                v.tune.pin("attn_flash.force_bm32", "true");
                v.tune.pin("attn_flash.splits", "2");
                v.tune.pin("attn_flash.sg_rows", "false");
            }),
            "bm=32 tile",
        ),
    ];
    if !crate::test_has_f16_coopmat(&cases[0].0, "attn_flash_coopmat_bda_parity") {
        return;
    }
    for &(q_len, kv_len, nh, nkv) in &[
        (128usize, 512usize, 8usize, 2usize),
        (64, 256, 4, 4),
        (128, 320, 16, 8),
        (192, 500, 2, 1),
    ] {
        let hd = 128usize;
        let pos_offset = kv_len - q_len;
        // `padrows`: pad rows read past kv_len (masked; must be finite/zero).
        let padrows = kv_len + 128;
        // Buffers belong to the backend that allocated them, so each case makes its own set
        // from the SAME synthetic bytes.
        #[allow(clippy::type_complexity)]
        let mk = |be: &VulkanBackend| -> (
            Box<dyn Buffer>,
            Box<dyn Buffer>,
            Box<dyn Buffer>,
            Option<(u64, u64)>,
        ) {
            let bq = {
                let mut v = r16(&gen(q_len * nh * hd, 1));
                v.resize(q_len.div_ceil(128) * 128 * nh * hd, 0.0);
                upf16(be, &v)
            };
            // K/V in KvCache buffers so both bound and BDA reads hit the same bytes.
            let bk = {
                let mut v = r16(&gen(kv_len * nkv * hd, 2));
                v.resize(padrows * nkv * hd, 0.0);
                upf16_kv(be, &v)
            };
            let bv = {
                let mut v = r16(&gen(kv_len * nkv * hd, 3));
                v.resize(padrows * nkv * hd, 0.0);
                upf16_kv(be, &v)
            };
            let ka = bk
                .device_addr()
                .expect("KvCache K must have a device address");
            let va = bv
                .device_addr()
                .expect("KvCache V must have a device address");
            (bq, bk, bv, Some((ka, va)))
        };

        for (be, label) in &cases {
            let (bq, bk, bv, addr) = mk(be);
            let bound = run_flash_bytes(
                be,
                bq.as_ref(),
                bk.as_ref(),
                bv.as_ref(),
                q_len,
                kv_len,
                nh,
                nkv,
                hd,
                pos_offset,
                FlashStage::Off,
                None,
            );
            let bda = run_flash_bytes(
                be,
                bq.as_ref(),
                bk.as_ref(),
                bv.as_ref(),
                q_len,
                kv_len,
                nh,
                nkv,
                hd,
                pos_offset,
                FlashStage::Off,
                addr,
            );
            let bf: &[f32] = bytemuck::cast_slice(&bound);
            assert!(
                bf[..q_len * nh * hd]
                    .iter()
                    .any(|x| x.is_finite() && *x != 0.0),
                "reference flash output degenerate (all zero/NaN) [{label}]"
            );
            assert_eq!(
                bound, bda,
                "`attn_flash.kv_bda` not bit-identical to bound flash [{label}] \
                 (q={q_len} kv={kv_len} nh={nh} nkv={nkv})"
            );
            println!(
                "flash coopmat BDA parity OK [{label}] q={q_len} kv={kv_len} nh={nh} nkv={nkv}"
            );
        }

        // The (test-only) register-O `attn_flash_reg` kernel, bound vs BDA, on the DEFAULT tier.
        let be = &cases[0].0;
        let (bq, bk, bv, addr) = mk(be);
        let reg_bound = run_flash_reg_bytes(
            be,
            bq.as_ref(),
            bk.as_ref(),
            bv.as_ref(),
            q_len,
            kv_len,
            nh,
            nkv,
            hd,
            pos_offset,
            None,
        );
        let reg_bda = run_flash_reg_bytes(
            be,
            bq.as_ref(),
            bk.as_ref(),
            bv.as_ref(),
            q_len,
            kv_len,
            nh,
            nkv,
            hd,
            pos_offset,
            addr,
        );
        assert_eq!(
            reg_bound, reg_bda,
            "`attn_flash.kv_bda` not bit-identical to bound attn_flash_reg \
             (q={q_len} kv={kv_len} nh={nh} nkv={nkv})"
        );
        println!("flash_reg coopmat BDA parity OK q={q_len} kv={kv_len} nh={nh} nkv={nkv}");
    }
}

/// The non-FA coopmat prefill (`attn_qk` → `attn_softmax` → `attn_pv{,_warp}`) gives a
/// non-finite V at a masked key no weight wherever the key is masked for all 64 rows of an
/// `attn_pv` workgroup's tile: at or past `kv_len` (the P·V reads up to `kv_len` rounded to
/// 256, and a rewind leaves stale rows there), past the causal end of every row of the tile,
/// or below the window base of every row. Planted: `+inf` and NaN rows of V inside `kv_len`
/// (past some rows' causal end, below some rows' window base) and non-finite K and V rows
/// past it. Every row whose reference is finite and whose whole 64-row tile has the planted
/// keys masked must match the host reference; a key masked for some rows of a tile and live
/// for others still multiplies its V by P = 0 (docs/backlog.md B-MASKED-V-NAN). Runs
/// `attn_pv` and `attn_pv_warp`, unsplit and split-K, and checks which kernel ran.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn attention_prefill_nonfa_masked_nonfinite_v() {
    const NAME: &str = "attention_prefill_nonfa_masked_nonfinite_v";
    let be = |splits: &str, warp: bool| {
        be_with(|v| {
            v.tune.pin("attn_pv.splits", splits);
            v.tune
                .pin("attn_nonfa.pv_warp", if warp { "true" } else { "false" });
        })
    };
    if !crate::test_has_f16_coopmat(&be("1", true), NAME) {
        return;
    }
    // (kernel that must run, backend, head dim)
    let cases: Vec<(&str, VulkanBackend, usize)> = vec![
        ("attn_pv", be("1", false), 128),
        ("attn_pv", be("3", false), 64),
        ("attn_pv_warp", be("1", true), 256),
        ("attn_pv_warp", be("3", true), 128),
    ];
    for (kernel, be, hd) in &cases {
        let hd = *hd;
        // Both score layouts: the f32 tile, and the f16 one the deep-chunk fallback takes.
        for f16_scores in [false, true] {
            let score_size = if f16_scores { 2 } else { 4 };
            // (q_len, kv_len, nh, nkv, window)
            for &(q_len, kv_len, nh, nkv, window) in &[
                (100usize, 300usize, 4usize, 2usize, 0usize),
                (192, 500, 2, 1, 0),
                (130, 700, 4, 2, 100),
            ] {
                let pos = kv_len - q_len;
                let rw = nkv * hd;
                let mpad = q_len.div_ceil(64) * 64;
                let kv_pad = kv_len.div_ceil(256) * 256;
                let rows = kv_pad + 64;
                let lo = |r: usize| {
                    if window > 0 {
                        (pos + r + 1).saturating_sub(window)
                    } else {
                        0
                    }
                };
                let masked = |r: usize, p: usize| p > pos + r || p < lo(r);
                let (q, k, v) = nc_fa_inputs((q_len, kv_len, nh, nkv, hd, 0, 0.0, None));
                let mut qp = q.clone();
                qp.resize(mpad * nh * hd, 0.0);
                let bq = upf16(be, &qp);
                // Inside kv_len: past the causal end of the first tile's rows, or (windowed)
                // below the window base of the second tile's rows. One kind at a time, so the
                // rows one poisons do not hide the rows the other is masked for.
                let mut kinds = vec![(pos + 70, f32::INFINITY)];
                if window > 0 {
                    kinds.push((pos + 64 - window - 5, f32::NAN));
                }
                for (planted, inside, stale) in kinds
                    .iter()
                    .flat_map(|&kind| [(Some(kind), false), (Some(kind), true)])
                    .chain([(None, true)])
                    .map(|(kind, stale)| (kind, kind.is_some(), stale))
                {
                    let mut kc = k.clone();
                    let mut vc = v.clone();
                    if let Some((p, x)) = planted {
                        plant_row(&mut vc, rw, p, x);
                    }
                    let want = attn_kv_cpu(&q, &kc, &vc, q_len, nh, nkv, hd, pos, window, 0.0);
                    kc.resize(rows * rw, 0.0);
                    vc.resize(rows * rw, 0.0);
                    if stale {
                        for j in kv_len..rows {
                            let x = if j % 2 == 0 { f32::NAN } else { f32::INFINITY };
                            plant_row(&mut kc, rw, j, x);
                            plant_row(&mut vc, rw, j, x);
                        }
                    }
                    let bk = upf16(be, &kc);
                    let bv = upf16(be, &vc);
                    let bo = be.alloc(mpad * nh * hd * 4, BufferUsage::Readback).unwrap();
                    let bs = be
                        .alloc(nh * mpad * kv_pad * score_size, BufferUsage::Activations)
                        .unwrap();
                    let bpv = be
                        .alloc(8 * mpad * nh * hd * 4, BufferUsage::Activations)
                        .unwrap();
                    let rec = be.recorder().unwrap();
                    let ((), grids) = crate::recorder::capture_test_grids(|| {
                        rec.attention_prefill_nonfa(
                            bq.as_ref(),
                            bk.as_ref(),
                            bv.as_ref(),
                            bo.as_ref(),
                            bs.as_ref(),
                            bpv.as_ref(),
                            q_len,
                            kv_len,
                            nh,
                            nkv,
                            hd,
                            pos,
                            window,
                            0.0,
                            f16_scores,
                        )
                    });
                    assert_nonfa_score_kernels(be, &grids, f16_scores, kernel);
                    rec.finish().unwrap();
                    let mut bytes = vec![0u8; mpad * nh * hd * 4];
                    be.download(bo.as_ref(), &mut bytes).unwrap();
                    let got: &[f32] = bytemuck::cast_slice(&bytes);
                    let label = format!(
                        "{kernel} q={q_len} kv={kv_len} nh={nh}/{nkv} hd={hd} win={window} \
                     inside={inside} stale={stale} f16_scores={f16_scores}"
                    );
                    // A planted key must be masked for every row of the row's 64-row tile.
                    let skip = |row: usize| {
                        let t0 = row / 64 * 64;
                        planted.is_some_and(|(p, _)| (t0..t0 + 64).any(|r| !masked(r, p)))
                    };
                    let (compared, poisoned) = finite_rows_match(
                        &label,
                        &got[..q_len * nh * hd],
                        &want,
                        hd,
                        nh,
                        5e-3,
                        skip,
                    );
                    println!("{label}: {compared} slices match, {poisoned} poisoned");
                    assert!(compared > 0, "{label}: no row compared");
                    assert_eq!(poisoned > 0, inside, "{label}: planting");
                }
            }
        }
        let built = be.shared.kernels.lock().unwrap().contains_key(kernel);
        assert!(built, "{kernel} never ran");
    }
}

/// The coopmat flash prefill gives a non-finite V at a masked key no weight wherever the
/// key is masked for every row a subgroup's P·V tile holds: past `kv_len` (a rewind leaves
/// stale rows there, and the direct-read arms load whole 16-key tiles), and past the
/// causal end of all 16 rows of a subgroup. Planted: `+inf` and NaN rows of V inside
/// `kv_len`, and non-finite K and V rows past it, alone and together. Every row whose
/// reference is finite and whose 16-row group (the whole tile for the `-DSTAGE` builds,
/// whose staged block every subgroup shares) ends before the first planted position must
/// match the host reference. A key inside that group's own causal span still multiplies
/// its V by P = 0 (docs/backlog.md B-MASKED-V-NAN). Every build is forced through the
/// knobs: each tile of the direct-read kernels and their `-DKV_COOPMAT_BDA` twins, the
/// staged f16 and dequant builds, the register-O kernel, and `attn_flash_sg`, with
/// `attn_flash.sg_rows` also on for builds it has no twin of (hd 64, BDA, staged, dequant,
/// the non-warp partial), which must keep their own kernel; the `attn_flash.fresh_acc` twins
/// of the direct-read builds run the same planted inputs. Each case asserts the build
/// routing really made, which on a device short of shared memory is the small tile
/// ([`flash_routed_build`]); a build the device cannot hold is listed, not run.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn attention_prefill_flash_masked_nonfinite_v() {
    const NAME: &str = "attention_prefill_flash_masked_nonfinite_v";
    #[derive(Clone, Copy)]
    enum Path {
        Flash(FlashStage, bool),
        Reg(bool, Option<u32>),
    }
    use infr_core::DType;
    // Every knob the build pick reads is pinned: a tuning row may force the small tile or the
    // accumulator-O build (`radv-rdna3-flash-row-own`) or `attn_flash_sg`, so all are named.
    let pinned = |splits: &str, bm32: bool, warp: bool, sg_rows: bool, fresh_acc: bool| {
        let on = |b: bool| if b { "true" } else { "false" };
        be_with(|v| {
            v.tune.pin("attn_flash.splits", splits);
            v.tune.pin("attn_flash.force_bm32", on(bm32));
            v.tune.pin("attn_flash.row_own", "false");
            v.tune.pin("attn_flash.sg_rows", on(sg_rows));
            v.tune.pin("attn_flash.gqa_fold", "false");
            v.tune.pin("attn_flash.warp", on(warp));
            v.tune.pin("attn_flash.fresh_acc", on(fresh_acc));
        })
    };
    let be = |splits: &str, bm32: bool, warp: bool| pinned(splits, bm32, warp, false, false);
    // The same, with `attn_flash.sg_rows` on: its build where it has one, else the build
    // the other knobs pick.
    let be_sg = |splits: &str, bm32: bool, warp: bool| pinned(splits, bm32, warp, true, false);
    // The same two with `attn_flash.fresh_acc` on: the `_fa` twin where a build has one.
    let be_fa = |splits: &str, bm32: bool, warp: bool| pinned(splits, bm32, warp, false, true);
    let be_sg_fa = |splits: &str, bm32: bool, warp: bool| pinned(splits, bm32, warp, true, true);
    if !crate::test_has_f16_coopmat(&be("1", false, true), NAME) {
        return;
    }
    let (off, stage) = (FlashStage::Off, FlashStage::Stage);
    let deq = |dt| Path::Flash(FlashStage::Dequant(dt), false);
    let reg = |bda, br| Path::Reg(bda, br);
    let flash = |stage, bda| Path::Flash(stage, bda);
    // (the build the case covers on a device with 64 KB of shared memory, backend, head
    // dim, path). Every tile, BDA, staged, dequant and register-O build is forced through
    // the knobs rather than left to the device's tuning.
    #[allow(clippy::type_complexity)]
    let cases: Vec<(&str, VulkanBackend, usize, Path)> = vec![
        ("attn_flash", be("1", false, true), 64, flash(off, false)),
        (
            "attn_flash_bm32",
            be("1", true, true),
            64,
            flash(off, false),
        ),
        (
            "attn_flash_warp",
            be("2", false, true),
            128,
            flash(off, false),
        ),
        (
            "attn_flash_warp_bda",
            be("2", false, true),
            128,
            flash(off, true),
        ),
        (
            "attn_flash_warp_bm32",
            be("2", true, true),
            128,
            flash(off, false),
        ),
        (
            "attn_flash_warp_bm32_bda",
            be("2", true, true),
            128,
            flash(off, true),
        ),
        (
            "attn_flash_partial",
            be("3", false, false),
            128,
            flash(off, false),
        ),
        (
            "attn_flash_partial_bda",
            be("3", false, false),
            128,
            flash(off, true),
        ),
        (
            "attn_flash_partial_bm32",
            be("2", true, false),
            64,
            flash(off, false),
        ),
        (
            "attn_flash_partial_bm32_bda",
            be("2", true, false),
            128,
            flash(off, true),
        ),
        (
            "attn_flash_partial_stage",
            be("2", false, true),
            128,
            flash(stage, false),
        ),
        (
            "attn_flash_partial_stage_bm32",
            be("2", true, true),
            128,
            flash(stage, false),
        ),
        (
            "attn_flash_warp_deq_q4_0",
            be("2", false, true),
            128,
            deq(DType::Q4_0),
        ),
        (
            "attn_flash_warp_deq_q5_1_bm32",
            be("2", true, true),
            128,
            deq(DType::Q5_1),
        ),
        (
            "attn_flash_partial_deq_q4_1",
            be("2", false, false),
            128,
            deq(DType::Q4_1),
        ),
        (
            "attn_flash_partial_deq_q5_0_bm32",
            be("2", true, false),
            128,
            deq(DType::Q5_0),
        ),
        (
            "attn_flash_warp_fa",
            be_fa("2", false, true),
            128,
            flash(off, false),
        ),
        (
            "attn_flash_warp_bda_fa",
            be_fa("2", false, true),
            128,
            flash(off, true),
        ),
        (
            "attn_flash_warp_bm32_fa",
            be_fa("2", true, true),
            128,
            flash(off, false),
        ),
        (
            "attn_flash_warp_bm32_bda_fa",
            be_fa("2", true, true),
            128,
            flash(off, true),
        ),
        (
            "attn_flash_sg_fa",
            be_sg_fa("2", false, true),
            128,
            flash(off, false),
        ),
        // `attn_flash.fresh_acc` on where a build has no twin: the staged build keeps its own.
        (
            "attn_flash_partial_stage",
            be_fa("2", false, true),
            128,
            flash(stage, false),
        ),
        (
            "attn_flash_sg",
            be_sg("2", false, true),
            128,
            flash(off, false),
        ),
        (
            "attn_flash_sg",
            be_sg("1", true, true),
            128,
            flash(off, false),
        ),
        // `attn_flash.sg_rows` on where attn_flash_sg has no build: the other knobs' pick.
        ("attn_flash", be_sg("1", false, true), 64, flash(off, false)),
        (
            "attn_flash_warp_bda",
            be_sg("2", false, true),
            128,
            flash(off, true),
        ),
        (
            "attn_flash_partial",
            be_sg("3", false, false),
            128,
            flash(off, false),
        ),
        (
            "attn_flash_partial_stage",
            be_sg("2", false, true),
            128,
            flash(stage, false),
        ),
        (
            "attn_flash_warp_deq_q4_0",
            be_sg("2", false, true),
            128,
            deq(DType::Q4_0),
        ),
        (
            "attn_flash_reg",
            be("2", false, true),
            128,
            reg(false, None),
        ),
        (
            "attn_flash_reg_bda",
            be("2", false, true),
            128,
            reg(true, None),
        ),
        (
            "attn_flash_reg_br64",
            be("2", false, true),
            128,
            reg(false, Some(64)),
        ),
        (
            "attn_flash_reg_br64_bda",
            be("2", false, true),
            128,
            reg(true, Some(64)),
        ),
    ];
    let mut covered = Vec::new();
    let mut not_buildable = Vec::new();
    for (intended, be, hd, path) in &cases {
        let (be, hd) = (be, *hd);
        let shared = be.max_shared_memory_bytes();
        // Every shape below has at least 64 rows, so one tile pick serves them all.
        let kernel = flash_routed_build(intended, shared, 64, be.tuning().flash_force_bm32);
        // On a 64 KB device every case runs the build it names.
        if shared >= 64 * 1024 {
            assert_eq!(
                kernel, *intended,
                "{intended}: the case's knobs route elsewhere"
            );
        }
        // A build whose shared memory the device lacks cannot be created on it (the
        // `-DSTAGE` 32-row tile on a 32 KB device: docs/backlog.md B-FLASH-STAGE-32K).
        if flash_build_shared_bytes(&kernel) > shared {
            not_buildable.push(kernel);
            continue;
        }
        // Rows a masked key must span to be zeroed: a subgroup's 16, or the whole tile for
        // the `-DSTAGE` builds, whose staged block every subgroup shares.
        let group = if kernel.contains("_stage") || kernel.contains("_deq_") {
            if kernel.contains("_bm32") {
                32
            } else {
                64
            }
        } else {
            16
        };
        for &(q_len, kv_len, nh, nkv) in &[
            (100usize, 300usize, 4usize, 2usize),
            (192, 500, 2, 1),
            (64, 200, 4, 4),
        ] {
            let pos = kv_len - q_len;
            let rw = nkv * hd;
            let (q, k, v) = nc_fa_inputs((q_len, kv_len, nh, nkv, hd, 0, 0.0, None));
            let mut qp = q.clone();
            qp.resize(q_len.div_ceil(128) * 128 * nh * hd, 0.0);
            let bq = upf16(be, &qp);
            let rows = kv_len + 128;
            for (inside, stale) in [(true, false), (false, true), (true, true)] {
                let mut kc = k.clone();
                let mut vc = v.clone();
                let first = pos + q_len * 3 / 4;
                if inside {
                    plant_row(&mut vc, rw, first, f32::INFINITY);
                    plant_row(&mut vc, rw, pos + q_len - 1, f32::NAN);
                }
                let want = attn_kv_cpu(&q, &kc, &vc, q_len, nh, nkv, hd, pos, 0, 0.0);
                kc.resize(rows * rw, 0.0);
                vc.resize(rows * rw, 0.0);
                if stale {
                    for j in kv_len..rows {
                        let x = if j % 2 == 0 { f32::NAN } else { f32::INFINITY };
                        plant_row(&mut kc, rw, j, x);
                        plant_row(&mut vc, rw, j, x);
                    }
                }
                let (bk, bv, want) = match *path {
                    // A quantized cache: plant a non-finite scale in every block of a row,
                    // and take the reference from the prepass dequant of the same blocks.
                    Path::Flash(FlashStage::Dequant(dt), _) => {
                        let mut kq = quant_rows(dt, rows * rw, 1);
                        let mut vq = quant_rows(dt, rows * rw, 2);
                        if inside {
                            plant_quant_row(&mut vq, dt, rw, first);
                            plant_quant_row(&mut vq, dt, rw, pos + q_len - 1);
                        }
                        if stale {
                            for j in kv_len..rows {
                                plant_quant_row(&mut kq, dt, rw, j);
                                plant_quant_row(&mut vq, dt, rw, j);
                            }
                        }
                        let up = |b: &[u8]| {
                            let buf = be.alloc(b.len(), BufferUsage::KvCache).unwrap();
                            be.upload(buf.as_ref(), b).unwrap();
                            buf
                        };
                        let (bk, bv) = (up(&kq), up(&vq));
                        let kf = dequant_to_host(be, dt, bk.as_ref(), kv_len * rw);
                        let vf = dequant_to_host(be, dt, bv.as_ref(), kv_len * rw);
                        let want = attn_kv_cpu(&q, &kf, &vf, q_len, nh, nkv, hd, pos, 0, 0.0);
                        (bk, bv, want)
                    }
                    _ => (upf16_kv(be, &kc), upf16_kv(be, &vc), want),
                };
                let addr = Some((bk.device_addr().unwrap(), bv.device_addr().unwrap()));
                let bytes = match *path {
                    Path::Flash(stage, bda) => run_flash_bytes(
                        be,
                        bq.as_ref(),
                        bk.as_ref(),
                        bv.as_ref(),
                        q_len,
                        kv_len,
                        nh,
                        nkv,
                        hd,
                        pos,
                        stage,
                        addr.filter(|_| bda),
                    ),
                    Path::Reg(bda, br) => run_flash_reg_bytes_br(
                        be,
                        bq.as_ref(),
                        bk.as_ref(),
                        bv.as_ref(),
                        q_len,
                        kv_len,
                        nh,
                        nkv,
                        hd,
                        pos,
                        addr.filter(|_| bda),
                        br,
                    ),
                };
                let got: &[f32] = bytemuck::cast_slice(&bytes);
                let label = format!(
                    "{kernel} q={q_len} kv={kv_len} nh={nh}/{nkv} hd={hd} inside={inside} \
                     stale={stale}"
                );
                let skip = |row: usize| inside && (row | (group - 1)) + pos >= first;
                let (compared, poisoned) =
                    finite_rows_match(&label, &got[..q_len * nh * hd], &want, hd, nh, 5e-3, skip);
                println!("{label}: {compared} slices match, {poisoned} poisoned");
                assert_eq!(
                    compared > 0,
                    (0..q_len).any(|r| !skip(r)),
                    "{label}: rows compared"
                );
                assert_eq!(poisoned > 0, inside, "{label}: planting");
            }
        }
        // The build routing picked: the only flash prefill kernel this case's backend made.
        let built = flash_builds(be);
        assert_eq!(
            built,
            std::slice::from_ref(&kernel),
            "{intended}: routing built {built:?}, expected {kernel}"
        );
        covered.push(kernel);
    }
    println!("covered: {covered:?}");
    println!("not buildable on this device: {not_buildable:?}");
    // Only a device short of shared memory may leave a case out, so an over-estimate of a
    // build's size cannot hide cases where every build fits.
    let shared = cases[0].1.max_shared_memory_bytes();
    assert!(
        not_buildable.is_empty() || shared < 64 * 1024,
        "{not_buildable:?} left out on a {shared} B device"
    );
    assert!(!covered.is_empty());
}

/// The flash prefill kernels (not the combine) `be` has built, sorted.
fn flash_builds(be: &VulkanBackend) -> Vec<String> {
    let mut v: Vec<String> = be
        .shared
        .kernels
        .lock()
        .unwrap()
        .keys()
        .filter(|n| n.starts_with("attn_flash") && **n != "attn_flash_combine")
        .map(|n| n.to_string())
        .collect();
    v.sort();
    v
}

/// The shared memory the flash prefill build `name` needs, by the recorder's tile sizes
/// ([`flash_tile_shared_bytes`], [`flash_own_tile_shared_bytes`],
/// [`flash_fold_tile_shared_bytes`], [`flash_reg_tile_shared_bytes`]).
fn flash_build_shared_bytes(name: &str) -> u32 {
    // A fresh-accumulator twin has its plain build's shared memory.
    let name = name.strip_suffix("_fa").unwrap_or(name);
    if name.starts_with("attn_flash_reg") {
        flash_reg_tile_shared_bytes(if name.contains("_br64") { 64 } else { 128 })
    } else if name == "attn_flash_sg" {
        FLASH_SG_SHARED_BYTES
    } else if name.starts_with("attn_flash_own") {
        let bm = if name.contains("_bm16") {
            16
        } else if name.contains("_bm32") {
            32
        } else {
            64
        };
        if name.contains("_fold") {
            flash_fold_tile_shared_bytes(bm)
        } else {
            flash_own_tile_shared_bytes(bm)
        }
    } else {
        let bm = if name.contains("_bm32") { 32 } else { 64 };
        flash_tile_shared_bytes(bm, name.contains("_stage") || name.contains("_deq_"))
    }
}

/// `attn_flash.fresh_acc` routes each hd=128 coopmat build of the bound and BDA f16 paths to
/// its `_fa` twin and every other flash build to itself, and off routes every build to
/// itself.
#[test]
fn flash_kernel_routes_the_direct_builds_to_their_twins() {
    let with = |on: bool| crate::tuning::Tuning {
        flash_fresh_acc: on,
        ..Default::default()
    };
    let (off, on) = (with(false), with(true));
    let spv: &[u32] = &[];
    let routed = |t: &crate::tuning::Tuning, n: &'static str| flash_kernel(t, (n, spv)).0;
    let twinned = [
        "attn_flash_sg",
        "attn_flash_own",
        "attn_flash_own_bm32",
        "attn_flash_own_bm16",
        "attn_flash_own_fold",
        "attn_flash_own_fold_bm32",
        "attn_flash_own_fold_bm16",
        "attn_flash_warp",
        "attn_flash_warp_bm32",
        "attn_flash_warp_bda",
        "attn_flash_warp_bm32_bda",
    ];
    for name in twinned {
        assert_eq!(routed(&off, name), name);
        let twin = routed(&on, name);
        assert_eq!(twin, format!("{name}_fa"));
        assert!(
            crate::precision_table::BUILT_STEMS.contains(&twin),
            "`{twin}` is not built"
        );
        // The spv returned is the twin's, not the plain build's.
        let words = crate::gemm::attn_flash_fresh_acc_spv(name)
            .expect("a twin")
            .1;
        assert!(!words.is_empty());
        assert_eq!(flash_kernel(&on, (name, spv)).1.as_ptr(), words.as_ptr());
    }
    for name in [
        "attn_flash",
        "attn_flash_bm32",
        "attn_flash_partial",
        "attn_flash_partial_bm32",
        "attn_flash_partial_bda",
        "attn_flash_partial_stage",
        "attn_flash_partial_stage_bm32",
        "attn_flash_partial_deq_q4_0",
        "attn_flash_warp_deq_q4_0",
        "attn_flash_warp_deq_q5_1_bm32",
        "attn_flash_cm2",
    ] {
        assert_eq!(routed(&off, name), name);
        assert_eq!(routed(&on, name), name);
    }
}

/// The GQA fold's tile-fill gate ([`flash_fold_plan`]) and split-count raise
/// ([`crate::tuning::AttnSplit::fold_count`]): the folded rows (`rows * g`) pick the
/// 16/32/64-row build they fill, the split count rises to cover the device from the shrunken
/// grid (including on 32 KB AMD Windows where `attn_flash.sg_rows` is on), and the shapes the
/// fold cannot fill (or fill too sparsely) decline so the adapter keeps the unfolded row gate.
#[test]
fn flash_fold_plan_fills_the_tile_and_the_device() {
    let mut t = crate::tuning::tests::fixture_tuning("rx7900xtx-radv");
    t.flash_gqa_fold = true;
    let (shared, cu) = (64 * 1024, 96u32);
    let plan = |t: &crate::tuning::Tuning, rows, nh, nkv, kv| {
        flash_fold_plan(t, shared, cu, rows, nh, nkv, kv)
    };
    // Qwen3-8B's group is 4 (8 rows × 4 = 32 folded rows → the 32-row build; 2 and 4 rows take
    // the 16-row build); Qwen3-30B-A3B's is 8 (8 rows fill the 64-row build); Qwen3-1.7B's 2
    // (16 rows fill 32, 8 rows fill 16).
    assert_eq!(plan(&t, 8, 32, 8, 32_000).map(|p| p.0), Some(32));
    assert_eq!(plan(&t, 4, 32, 8, 32_000).map(|p| p.0), Some(16));
    assert_eq!(plan(&t, 2, 32, 8, 32_000).map(|p| p.0), Some(16));
    assert_eq!(plan(&t, 8, 32, 4, 32_000).map(|p| p.0), Some(64));
    assert_eq!(plan(&t, 16, 16, 8, 32_000).map(|p| p.0), Some(32));
    assert_eq!(plan(&t, 8, 16, 8, 32_000).map(|p| p.0), Some(16));
    // 1 tile × 4 KV heads is 4 workgroups; CU alignment snaps 32 splits to 24 (96 WGs = 1 × 96
    // CUs) to avoid a 33%-full tail wave.
    let (_, splits) = plan(&t, 8, 32, 4, 32_000).expect("the MoE's 8-row suffix fills a tile");
    assert_eq!(splits, 24);
    assert!(4 * splits >= cu, "the folded grid must cover the device");
    // Qwen3-8B pp2/pp4 at 16k/32k: 1 tile × 8 KV heads = 8 workgroups → CU-aligned to 24
    // splits (192 workgroups = exact 2 × 96 CUs).
    for (rows, kv) in [(2, 16_384), (4, 16_384), (2, 32_768), (4, 32_768)] {
        let (bm, s) = plan(&t, rows, 32, 8, kv).expect("8B pp2/pp4 fills bm16");
        assert_eq!(bm, 16);
        assert_eq!(s, 24);
        assert!(8 * s >= cu);
    }
    // On RX 7900 XTX AMD Windows (32 KB shared, `attn_flash.sg_rows = true` and
    // `attn_flash.gqa_fold = true` by default), the 64-row fold tile (37632 B) does not fit
    // so MoE pp8 drops to bm32 (18816 B, 2 tiles × 4 KV = 8 wg) and aligns splits to 24
    // (192 wg = exact 2 × 96 CUs); unfolded pp64+ returns None so it stays on `attn_flash_sg`.
    let win = crate::tuning::tests::fixture_tuning("rx7900xtx-amdwin");
    assert!(win.flash_sg_rows, "rx7900xtx-amdwin defaults sg_rows on");
    assert!(win.flash_gqa_fold, "rx7900xtx-amdwin defaults gqa_fold on");
    assert_eq!(
        flash_fold_plan(&win, 32 * 1024, cu, 8, 32, 4, 32_768),
        Some((32, 24))
    );
    assert_eq!(
        flash_fold_plan(&win, 32 * 1024, cu, 2, 32, 8, 32_768),
        Some((16, 24))
    );
    assert_eq!(
        flash_fold_plan(&win, 32 * 1024, cu, 64, 32, 8, 32_768),
        None
    );
    // `force_bm32` holds 64-row fold tiles to 32 even at 64 KB.
    t.flash_force_bm32 = true;
    assert_eq!(plan(&t, 8, 32, 4, 32_000).map(|p| p.0), Some(32));
    t.flash_force_bm32 = false;
    // A tiny shared-memory limit (< 16 * 588 = 9408 B) declines cleanly.
    assert_eq!(flash_fold_plan(&t, 8 * 1024, cu, 2, 32, 8, 32_000), None);
    // Declines: the switch off, 64+ rows (a full unfolded tile), a span under the flash
    // floor, an MHA group (nothing to fold), one row, a group that does not divide the tile,
    // and a grid even the split ceiling leaves under the device (one KV head at 8k keys).
    let mut off = t.clone();
    off.flash_gqa_fold = false;
    assert_eq!(flash_fold_plan(&off, shared, cu, 8, 32, 4, 32_000), None);
    assert_eq!(plan(&t, 64, 32, 8, 32_000), None);
    assert_eq!(plan(&t, 8, 32, 8, 8_191), None);
    assert_eq!(plan(&t, 8, 32, 32, 32_000), None);
    assert_eq!(plan(&t, 1, 32, 8, 32_000), None);
    assert_eq!(plan(&t, 3, 12, 4, 32_000), None);
    assert_eq!(plan(&t, 2, 16, 1, 8_192), None);
    // `attn_flash.min_kv_deep` shifts the deep-kv floor of `flash_fold_plan`.
    t.flash_min_kv_deep = 4_096;
    assert_eq!(plan(&t, 8, 32, 8, 4_095), None);
    assert_eq!(plan(&t, 8, 32, 8, 4_096).map(|p| p.0), Some(32));
    t.flash_min_kv_deep = 16_384;
    assert_eq!(plan(&t, 8, 32, 8, 8_192), None);
    assert_eq!(plan(&t, 8, 32, 8, 16_384).map(|p| p.0), Some(32));
    // `attn_flash.fold_max_splits` caps the raised split count: 8B pp2 at 32k keys takes 24
    // splits at the default ceiling, 12 (the CU-wave step) under a ceiling of 16, and the
    // MoE's 4-workgroup grid no longer covers the device, so it declines.
    let tuned = |tune: &str| {
        let mut t =
            crate::tuning::tests::fixture_tuning_env("rx7900xtx-radv", &[("INFR_TUNE", tune)]);
        t.flash_gqa_fold = true;
        t
    };
    assert_eq!(plan(&t, 2, 32, 8, 32_768), Some((16, 24)));
    let cap16 = tuned("attn_flash.fold_max_splits=16");
    assert_eq!(plan(&cap16, 2, 32, 8, 32_768), Some((16, 12)));
    assert_eq!(plan(&cap16, 8, 32, 4, 32_000), None);
    // `attn_flash.fold_kv_per_split` floors the keys a split covers: on 32 CUs, 8B pp2 at 32k
    // keys takes 8 splits at the default 256, 4 at 8192.
    assert_eq!(
        flash_fold_plan(&t, shared, 32, 2, 32, 8, 32_768),
        Some((16, 8))
    );
    let kv8k = tuned("attn_flash.fold_kv_per_split=8192");
    assert_eq!(
        flash_fold_plan(&kv8k, shared, 32, 2, 32, 8, 32_768),
        Some((16, 4))
    );
}

/// `attn_flash.warp`, `attn_nonfa.qk_warp` and `attn_nonfa.pv_warp` pick the warp builds by
/// default, and turning the tuning parameter off takes the 4-warp / non-warp build.
#[test]
fn attention_warp_builds_follow_tuning() {
    use crate::tuning::tests::{fixture_tuning, fixture_tuning_env};
    let def = fixture_tuning("unknown");
    assert!(flash_warp_on(&def));
    assert!(nonfa_qk_warp(&def));
    assert!(nonfa_pv_warp(&def, 128));
    assert!(nonfa_pv_warp(&def, 256));
    assert!(!nonfa_pv_warp(&def, 64), "hd 64 has no attn_pv_warp tile");

    let off = fixture_tuning_env(
        "unknown",
        &[(
            "INFR_TUNE",
            "attn_flash.warp=false,attn_nonfa.qk_warp=false,attn_nonfa.pv_warp=false",
        )],
    );
    assert!(!flash_warp_on(&off));
    assert!(!nonfa_qk_warp(&off));
    assert!(!nonfa_pv_warp(&off, 128));
}

/// `gemm.coopmat_fresh_acc` picks the `_fa` twin of the f16 projection GEMM `matmul_proj_at`
/// dispatches and leaves the tile pick alone: off (the default) is `gemm_proj` and
/// `gemm_proj_warp`, on is their twins, at each shape, and every name is a built kernel.
#[test]
fn fresh_acc_picks_the_twin_of_the_projection_gemm() {
    use crate::tuning::tests::{fixture_tuning, fixture_tuning_env};
    let off = fixture_tuning("unknown");
    let on = fixture_tuning_env("unknown", &[("INFR_TUNE", "gemm.coopmat_fresh_acc=true")]);
    // Under `gemm_proj.warp_min_m`, at it, and a width that is not whole 256 tiles.
    for (m, n, plain) in [
        (64, 4096, "gemm_proj"),
        (768, 4096, "gemm_proj_warp"),
        (768, 4160, "gemm_proj"),
    ] {
        assert_eq!(gemm_proj_kernel(&off, m, n), plain, "m={m} n={n} off");
        let twin = format!("{plain}_fa");
        assert_eq!(gemm_proj_kernel(&on, m, n), twin, "m={m} n={n} on");
        assert!(
            crate::precision_table::BUILT_STEMS.contains(&twin.as_str()),
            "`{twin}` is not built"
        );
    }
}

/// The GEMV and projection-GEMM shape picks read their tuning parameters: at the defaults they
/// pick what the hardcoded thresholds did, and an override moves the pick.
#[test]
fn gemv_and_proj_shape_picks_follow_tuning() {
    use crate::tuning::tests::{fixture_tuning, fixture_tuning_env};
    use infr_core::DType::Q6K;
    let def = fixture_tuning("unknown");
    let tuned = |tune: &str| fixture_tuning_env("unknown", &[("INFR_TUNE", tune)]);

    // `gemm_proj.warp_min_m`: 768 rows by default, and the output must be whole 256 tiles.
    assert!(gemm_proj_warp(&def, 768, 4096));
    assert!(!gemm_proj_warp(&def, 767, 4096));
    assert!(!gemm_proj_warp(&def, 768, 4160));
    let proj = tuned("gemm_proj.warp_min_m=256");
    assert!(gemm_proj_warp(&proj, 256, 4096));
    assert!(!gemm_proj_warp(&proj, 255, 4096));

    // `gemv_kq_fma.rows` / `min_wg_per_cu`: at in_f = 768 a 4-row workgroup runs 3 k-items
    // over 8 slots and an 8-row one 6, so 8 rows fill the pass better wherever the grid
    // leaves enough workgroups per CU.
    assert_eq!(kq_fma_gemv_rows(&def, 16, 768, 4096), 8);
    // 512 outputs → 64 eight-row workgroups, under 4 per CU on 32 CUs.
    assert_eq!(kq_fma_gemv_rows(&def, 32, 768, 512), 4);
    let wg2 = tuned("gemv_kq_fma.min_wg_per_cu=2");
    assert_eq!(kq_fma_gemv_rows(&wg2, 32, 768, 512), 8);
    assert_eq!(
        kq_fma_gemv_rows(&tuned("gemv_kq_fma.rows=4"), 16, 768, 4096),
        4
    );
    assert_eq!(
        kq_fma_gemv_rows(&tuned("gemv_kq_fma.rows=8"), 32, 768, 512),
        8
    );

    // `gemv_f32.mo_tpo_log2`: 6 for rows of 512+ floats, 5 below, unless pinned.
    assert_eq!(f32_mo_tpo_log2(&def, 512), 6);
    assert_eq!(f32_mo_tpo_log2(&def, 508), 5);
    assert_eq!(f32_mo_tpo_log2(&tuned("gemv_f32.mo_tpo_log2=7"), 512), 7);
    assert_eq!(f32_mo_tpo_log2(&tuned("gemv_f32.mo_tpo_log2=4"), 508), 4);

    // `gemv_id_sg.{min_out, max_out, rows}` govern the expert route on their own: the dense
    // band's parameters no longer move it.
    assert_eq!(native_id_sg_choice(Q6K, 4096, 2048, &def), Some(2));
    assert_eq!(native_id_sg_choice(Q6K, 4096, 1024, &def), None);
    assert_eq!(native_id_sg_choice(Q6K, 4096, 16384, &def), None);
    let id = tuned("gemv_id_sg.min_out=512,gemv_id_sg.max_out=16384,gemv_id_sg.rows=4");
    assert_eq!(native_id_sg_choice(Q6K, 4096, 1024, &id), Some(4));
    assert_eq!(native_id_sg_choice(Q6K, 4096, 16384, &id), Some(4));
    let dense = tuned("gemv_sg.min_out=512,gemv_sg.rows=4");
    assert_eq!(native_id_sg_choice(Q6K, 4096, 1024, &dense), None);
    assert_eq!(native_id_sg_choice(Q6K, 4096, 2048, &dense), Some(2));
}

/// The recorder's flash tile picks ([`flash_bm`], [`flash_reg_br`]) and sizes on a 32 KB
/// device (the AMD Windows driver's limit) and a 64 KB one, and [`flash_routed_build`]'s
/// names for them: the small tiles at 32 KB, the 16-row tile for small `attn_flash_own`
/// prefills, and the staged 32-row tile unbuildable at 32 KB.
#[test]
fn flash_tile_picks_follow_the_shared_limit() {
    let (k32, k64) = (32 * 1024, 64 * 1024);
    assert_eq!(flash_bm(k64, 64, false, false), 64);
    assert_eq!(flash_bm(k64, 63, false, false), 32);
    assert_eq!(flash_bm(k64, 512, true, false), 32);
    assert_eq!(flash_bm(k32, 512, false, false), 32);
    // `row_own` (`attn_flash_own`) has a 16-row build for small prefills (n <= 16); the
    // warp/partial builds only exist at 32 and 64.
    assert_eq!(flash_bm(k64, 16, false, true), 16);
    assert_eq!(flash_bm(k64, 8, false, true), 16);
    assert_eq!(flash_bm(k32, 16, false, true), 16);
    assert_eq!(flash_bm(k64, 17, false, true), 32);
    assert_eq!(flash_bm(k64, 16, false, false), 32);
    // The accumulator-O tile's 37632 B fits a 40 KB device where the shared-O one's 62208 B
    // does not, so the smaller figure is the one the pick must read.
    assert_eq!(flash_bm(40 * 1024, 64, false, false), 32);
    assert_eq!(flash_bm(40 * 1024, 64, false, true), 64);
    assert_eq!(flash_reg_br(k64), 128);
    assert_eq!(flash_reg_br(k32), 64);
    let small = |n| flash_routed_build(n, k32, 64, false);
    assert_eq!(small("attn_flash"), "attn_flash_bm32");
    assert_eq!(small("attn_flash_warp_bda"), "attn_flash_warp_bm32_bda");
    assert_eq!(small("attn_flash_own"), "attn_flash_own_bm32");
    assert_eq!(
        flash_routed_build("attn_flash_own", k64, 16, false),
        "attn_flash_own_bm16"
    );
    assert_eq!(
        small("attn_flash_partial_stage"),
        "attn_flash_partial_stage_bm32"
    );
    assert_eq!(
        small("attn_flash_warp_deq_q4_0"),
        "attn_flash_warp_deq_q4_0_bm32"
    );
    assert_eq!(small("attn_flash_reg"), "attn_flash_reg_br64");
    assert_eq!(small("attn_flash_reg_bda"), "attn_flash_reg_br64_bda");
    assert_eq!(small("attn_flash_reg_br64"), "attn_flash_reg_br64");
    for n in [
        "attn_flash",
        "attn_flash_warp_bda",
        "attn_flash_reg",
        "attn_flash_own",
    ] {
        assert_eq!(flash_routed_build(n, k64, 64, false), n);
    }
    assert_eq!(
        flash_routed_build("attn_flash_partial_bm32_bda", k64, 64, true),
        "attn_flash_partial_bm32_bda"
    );
    assert!(flash_build_shared_bytes("attn_flash_partial_stage_bm32") > k32);
    assert!(flash_build_shared_bytes("attn_flash_warp_bm32_bda") <= k32);
    assert!(flash_build_shared_bytes("attn_flash_reg_br64") <= k32);
    assert_eq!(flash_build_shared_bytes("attn_flash_own"), 64 * 588);
    assert_eq!(flash_build_shared_bytes("attn_flash_own_bm32"), 32 * 588);
    assert_eq!(flash_build_shared_bytes("attn_flash_own_bm16"), 16 * 588);
    assert_eq!(flash_build_shared_bytes("attn_flash_own_fold"), 64 * 588);
    assert_eq!(
        flash_build_shared_bytes("attn_flash_own_fold_bm32"),
        32 * 588
    );
    assert_eq!(
        flash_build_shared_bytes("attn_flash_own_fold_bm16"),
        16 * 588
    );
    for n in [
        "attn_flash_warp",
        "attn_flash_partial_stage",
        "attn_flash_reg",
    ] {
        assert!(flash_build_shared_bytes(n) <= k64, "{n}");
    }
}

/// `n` elements of a GGUF block cache of `dt` (Q4_0, Q4_1, Q5_0 or Q5_1) with finite, small
/// values: a scale of 0.03, a minimum of -0.1 where the format has one, pseudo-random codes.
fn quant_rows(dt: infr_core::DType, n: usize, salt: usize) -> Vec<u8> {
    use infr_core::DType;
    let (blk, has_m, has_qh) = match dt {
        DType::Q4_0 => (18, false, false),
        DType::Q4_1 => (20, true, false),
        DType::Q5_0 => (22, false, true),
        DType::Q5_1 => (24, true, true),
        _ => unreachable!("quant_rows: {dt:?}"),
    };
    let mut out = Vec::with_capacity(n / 32 * blk);
    for b in 0..n / 32 {
        out.extend_from_slice(&half::f16::from_f32(0.03).to_bits().to_le_bytes());
        if has_m {
            out.extend_from_slice(&half::f16::from_f32(-0.1).to_bits().to_le_bytes());
        }
        // qh (Q5 formats) and the packed codes.
        for i in 0..if has_qh { 20 } else { 16 } {
            out.push((((b * 31 + i * 7 + salt * 13) * 2654435761usize) >> 9) as u8);
        }
    }
    out
}

/// Sets the scale of every block of cache row `j` (`rw` elements a row) to `+inf`, so the
/// row dequantizes to infinities and NaNs.
fn plant_quant_row(cache: &mut [u8], dt: infr_core::DType, rw: usize, j: usize) {
    let blk = match dt {
        infr_core::DType::Q4_0 => 18,
        infr_core::DType::Q4_1 => 20,
        infr_core::DType::Q5_0 => 22,
        _ => 24,
    };
    for b in j * rw / 32..(j + 1) * rw / 32 {
        cache[b * blk..b * blk + 2].copy_from_slice(&half::f16::INFINITY.to_bits().to_le_bytes());
    }
}

/// The first `n` elements of the block cache `src`, through the prepass dequant, on the host.
fn dequant_to_host(
    be: &VulkanBackend,
    dt: infr_core::DType,
    src: &dyn Buffer,
    n: usize,
) -> Vec<f32> {
    let dst = be.alloc(n * 2, BufferUsage::Readback).unwrap();
    let rec = be.recorder().unwrap();
    rec.dequant_kv_f16(dt, src, dst.as_ref(), n);
    rec.finish().unwrap();
    let mut bytes = vec![0u8; n * 2];
    be.download(dst.as_ref(), &mut bytes).unwrap();
    bytemuck::cast_slice::<u8, u16>(&bytes)
        .iter()
        .map(|&b| half::f16::from_bits(b).to_f32())
        .collect()
}

/// One `attn_nc_fa` test shape: `(q_len, kv_len, nh, nkv, hd, window, scale, ring rows)`.
type NcFaShape = (usize, usize, usize, usize, usize, usize, f32, Option<usize>);

/// The shapes the `attn_nc_fa` tests run: causal / windowed / ring-wrapped / GQA configs on
/// every HD_MAX build.
const NC_FA_SHAPES: &[NcFaShape] = &[
    // causal, GQA, rows not a tile multiple (pad-row guards), hd128 build
    (100, 160, 4, 2, 128, 0, 0.0, None),
    // multi-block kv, qwen3-shaped
    (448, 2000, 16, 8, 128, 0, 0.0, None),
    // sliding window on a full-context cache + non-default scale (gemma4 pushes 1.0)
    (100, 300, 4, 2, 128, 64, 1.0, None),
    // hd=64 (BK tail guards: hd < the build's HD_MAX)
    (80, 300, 9, 3, 64, 0, 0.0, None),
    // Head dims off the 64-dim V chunk, hd128 build: 96 leaves the second V chunk half
    // full; 80 leaves a partial QK chunk as well, here windowed.
    (100, 300, 4, 2, 96, 0, 0.0, None),
    (100, 300, 4, 1, 80, 64, 0.0, None),
    // hd256 build at 192: the build's last V chunk lies wholly past the head and is skipped.
    (96, 288, 8, 4, 192, 0, 0.0, None),
    // hd256 build, windowed (gemma4 SWA shape)
    (96, 400, 8, 4, 256, 128, 1.0, None),
    // hd512 build (BM=16 tile)
    (70, 200, 2, 1, 512, 0, 0.0, None),
    // RING cache wrapped past capacity (kv_len > ring rows): window 64, ring 192 —
    // union span (kvend - first tile's window base) = 163 <= 192, the runner's invariant
    (100, 260, 4, 2, 128, 64, 0.0, Some(192)),
    // ring + hd256 + gemma scale
    (96, 288, 8, 4, 256, 96, 1.0, Some(192)),
    // gemma-4-12b mid-prefill ubatch chunk, EXACT runner shapes (INFR_UBATCH=256): SWA layer
    // (hd 256, window 1024, ring = round64(window+ubatch) = 1280, wrapped: kv_len 1536)…
    (256, 1536, 16, 8, 256, 1024, 1.0, Some(1280)),
    // …and the paired global layer (hd 512, BM=16 build, full-context cache, deep pos)
    (256, 1536, 16, 1, 512, 0, 1.0, None),
    // GQA-shared tiles (`attn_nc_fa.gqa_heads`). Four heads per kv head, rows a multiple of
    // neither 8 nor 16 and kv_len of no 64-key block
    (100, 300, 8, 2, 128, 0, 0.0, None),
    // four heads per kv head, windowed: the window base of a 16- or 8-row tile differs from
    // the one-head 32-row tile's, so the block start must come from the latter
    (130, 700, 8, 2, 128, 50, 0.0, None),
    // four heads per kv head on a wrapped ring
    (100, 260, 8, 2, 128, 64, 0.0, Some(192)),
    // hd256 build, four heads per kv head, windowed on a wrapped ring: window + rows = 224
    // <= 256 ring rows, so no row's window reaches a recycled row (the runner's invariant)
    (96, 400, 8, 2, 256, 128, 1.0, Some(256)),
    // hd512 build (BM=16: 4- and 8-row tiles), four heads per kv head, windowed
    (37, 211, 4, 1, 512, 48, 1.0, None),
    // six heads per kv head (gqa_heads 4 narrows to 2), a short partial tile
    (21, 333, 12, 2, 64, 0, 0.0, None),
    // MHA: every gqa_heads value narrows to 1
    (50, 130, 4, 4, 128, 0, 0.0, None),
];

/// A backend opened from the test environment with `attn_nc_fa.pv_unroll8` forced to
/// `pv_unroll8` and `attn_nc_fa.gqa_heads` to `gqa_heads`, at `attn_nc_fa.rows` 32.
fn nc_fa_backend(pv_unroll8: bool, gqa_heads: usize) -> VulkanBackend {
    nc_fa_backend_rows(pv_unroll8, gqa_heads, 32)
}

/// [`nc_fa_backend`] with `attn_nc_fa.rows` forced to `rows`.
fn nc_fa_backend_rows(pv_unroll8: bool, gqa_heads: usize, rows: usize) -> VulkanBackend {
    let gqa = gqa_heads.to_string();
    let rows_s = rows.to_string();
    let cfg = infr_testkit::gpu_env::env_config_with_tune(&[
        (
            "attn_nc_fa.pv_unroll8",
            if pv_unroll8 { "true" } else { "false" },
        ),
        ("attn_nc_fa.gqa_heads", gqa.as_str()),
        ("attn_nc_fa.rows", rows_s.as_str()),
    ]);
    let be = VulkanBackend::new_with(std::sync::Arc::new(cfg)).unwrap();
    assert_eq!(be.tuning().attn_nc_fa_pv_unroll8, pv_unroll8);
    assert_eq!(be.tuning().attn_nc_fa_gqa_heads, gqa_heads);
    assert_eq!(be.tuning().attn_nc_fa_rows, rows);
    be
}

/// Whether `be`'s device holds the 64-row `attn_nc_fa` builds' shared memory; says so when not,
/// for the tests that need those builds to skip.
fn nc_fa_rows64_fits(be: &VulkanBackend) -> bool {
    let fits = be.max_shared_memory_bytes() >= crate::gemm::NC_FA_ROWS64_SHARED_BYTES;
    if !fits {
        println!(
            "SKIPPED: the device has {} B of shared memory, the 64-row attn_nc_fa builds need {} B",
            be.max_shared_memory_bytes(),
            crate::gemm::NC_FA_ROWS64_SHARED_BYTES
        );
    }
    fits
}

/// The `attn_nc_fa` builds `be` has created, sorted.
fn nc_fa_built(be: &VulkanBackend) -> Vec<&'static str> {
    let mut v: Vec<&str> = be
        .shared
        .kernels
        .lock()
        .unwrap()
        .keys()
        .copied()
        .filter(|n| n.starts_with("attn_nc_fa"))
        .collect();
    v.sort_unstable();
    v
}

/// The kernels that take a hyperbolic tangent (`safe_tanh.glsl`) stay finite and match the
/// host at gate and logit values far past tanh's saturation: the fused GeGLU
/// (`gelu_mul_fused`), the strided GeGLU (`gelu_mul_off`, `silu_mul.comp -DGELU`) and the
/// logit softcap. A driver whose `tanh` overflows for a large argument fails it without the
/// clamp. The E2B gate (`e2b_gate.comp`) is not driven: it reads its weight through a
/// resident arena this test does not build, and it calls the same helper on the same GELU
/// expression.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn safe_tanh_saturates_like_tanh() {
    let be = VulkanBackend::new_with(std::sync::Arc::new(crate::test_config())).unwrap();
    let g = [
        0.0f32, 1.0, -1.0, 5.0, 9.0, 12.0, 16.8, -16.8, 30.0, -30.0, 100.0, -100.0,
    ];
    let n = g.len();
    let gelu = |x: f32| 0.5 * x * (1.0 + (0.797_884_6f32 * (x + 0.044715 * x * x * x)).tanh());
    let read = |y: &dyn Buffer| -> Vec<f32> {
        let mut bytes = vec![0u8; n * 4];
        be.download(y, &mut bytes).unwrap();
        bytemuck::cast_slice(&bytes).to_vec()
    };
    let check = |name: &str, got: &[f32], want: &[f32]| {
        for ((x, a), b) in g.iter().zip(got).zip(want) {
            assert!(a.is_finite(), "{name} at {x}: non-finite {a}");
            let err = (a - b).abs() / b.abs().max(1.0);
            assert!(err < 1e-5, "{name} at {x}: GPU {a}, host {b}");
        }
    };
    let want_gelu: Vec<f32> = g.iter().map(|&x| gelu(x)).collect();

    // Fused GeGLU over gate||up, up = 1.
    let mut gu = g.to_vec();
    gu.extend(std::iter::repeat_n(1.0f32, n));
    let gu = upf32(&be, &gu);
    let y = be.alloc(n * 4, BufferUsage::Readback).unwrap();
    let rec = be.recorder().unwrap();
    rec.gelu_mul_fused(gu.as_ref(), y.as_ref(), 1, n, None);
    rec.finish().unwrap();
    check("gelu_mul_fused", &read(y.as_ref()), &want_gelu);

    // Strided GeGLU over separate gate and up buffers, read flat.
    let gate = upf32(&be, &g);
    let up = upf32(&be, &vec![1.0f32; n]);
    let y = be.alloc(n * 4, BufferUsage::Readback).unwrap();
    let rec = be.recorder().unwrap();
    rec.gelu_mul_off(gate.as_ref(), up.as_ref(), 0, 0, n, 0, 0, 0, y.as_ref(), n);
    rec.finish().unwrap();
    check("gelu_mul_off", &read(y.as_ref()), &want_gelu);

    // Softcap: cap = 1 puts the tanh argument at the values themselves.
    let x = upf32(&be, &g);
    let y = be.alloc(n * 4, BufferUsage::Readback).unwrap();
    let rec = be.recorder().unwrap();
    rec.softcap(x.as_ref(), y.as_ref(), 1.0, n);
    rec.finish().unwrap();
    let want_cap: Vec<f32> = g.iter().map(|x| x.tanh()).collect();
    check("softcap", &read(y.as_ref()), &want_cap);
}

/// Non-coopmat fma flash prefill (`attn_nc_fa`): host-reference parity over
/// [`NC_FA_SHAPES`], in both P·V loop shapes (`attn_nc_fa.pv_unroll8` on and off) and at
/// every `attn_nc_fa.gqa_heads`, PLUS same-dispatch-3x bitwise determinism (the mmq
/// barrier-race lesson — goldens can't catch intra-dispatch races). Runs on any GPU: the
/// kernel uses no coopmat and no subgroup ops.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn attention_prefill_nc_fa_matches_cpu() {
    // Every configuration sees the same inputs, so each shape's host reference is computed
    // once and checked against all of them.
    let backends: Vec<VulkanBackend> = [true, false]
        .into_iter()
        .flat_map(|pv_unroll8| [1, 2, 4].map(|gqa_heads| nc_fa_backend(pv_unroll8, gqa_heads)))
        .collect();
    for &shape in NC_FA_SHAPES {
        let (q_len, kv_len, nh, nkv, hd, window, scale, _) = shape;
        let (q, k, v) = nc_fa_inputs(shape);
        let want = attn_kv_cpu(
            &q,
            &k,
            &v,
            q_len,
            nh,
            nkv,
            hd,
            kv_len - q_len,
            window,
            scale,
        );
        for be in &backends {
            run_attn_nc_fa(be, shape, (&q, &k, &v), &want);
        }
    }
}

/// GQA-shared tiles (`attn_nc_fa.gqa_heads` 2 and 4, the `_g2`/`_g4` builds) agree with the
/// one-head tiles bit for bit on one device and one input, over every shape in
/// [`NC_FA_SHAPES`] (partial tiles, kv lengths off the 64-key block, windows, wrapped rings,
/// every head-dim build, two to sixteen heads per kv head and MHA), in both P·V loop shapes.
/// Each row's sums run in the same order in both, and the shared tile walks the one-head
/// tile's key blocks, so no tolerance is owed. It also checks which builds ran: a shape whose
/// heads per kv head the count does not divide narrows it (`gemm::attn_gqa_heads`).
#[test]
#[ignore = "requires a Vulkan GPU"]
fn attention_prefill_nc_fa_gqa_is_bit_identical() {
    for pv_unroll8 in [true, false] {
        let one = nc_fa_backend(pv_unroll8, 1);
        for gqa_heads in [2, 4] {
            let shared = nc_fa_backend(pv_unroll8, gqa_heads);
            for &shape in NC_FA_SHAPES {
                let (q, k, v) = nc_fa_inputs(shape);
                let want = nc_fa_dispatch(&one, shape, &q, &k, &v, 1).remove(0);
                let got = nc_fa_dispatch(&shared, shape, &q, &k, &v, 1).remove(0);
                let mismatch = got
                    .iter()
                    .zip(&want)
                    .position(|(a, b)| a.to_bits() != b.to_bits());
                let ndiff = got
                    .iter()
                    .zip(&want)
                    .filter(|(a, b)| a.to_bits() != b.to_bits())
                    .count();
                assert_eq!(
                    mismatch,
                    None,
                    "attn_nc_fa {shape:?} pv_unroll8={pv_unroll8}: gqa_heads={gqa_heads} \
                     differs from 1 at element {mismatch:?} ({ndiff} of {} differ)",
                    got.len()
                );
            }
            // Every head-dim ceiling ran in its GQA build, some shape fell back to the one-head
            // build, and with 4 some shape narrowed to 2.
            let built = nc_fa_built(&shared);
            let suffix = format!("_g{gqa_heads}");
            let pv = if pv_unroll8 { "" } else { "_pvfull" };
            for ceil in [128, 256, 512] {
                let name = format!("attn_nc_fa_hd{ceil}{pv}{suffix}");
                assert!(
                    built.contains(&name.as_str()),
                    "gqa_heads={gqa_heads}: {name} never ran: {built:?}"
                );
            }
            assert!(
                built.iter().any(|n| !n.contains("_g")),
                "gqa_heads={gqa_heads}: no shape fell back to the one-head build: {built:?}"
            );
            if gqa_heads == 4 {
                assert!(
                    built.iter().any(|n| n.ends_with("_g2")),
                    "gqa_heads=4: no shape narrowed to 2: {built:?}"
                );
            }
        }
        assert!(nc_fa_built(&one).iter().all(|n| !n.contains("_g")));
    }
}

/// Shapes the 64-row tile adds to [`NC_FA_SHAPES`]: a windowed layer whose tiles sit deep in
/// the context, where the block start moves from tile to tile (two heads per kv head, rows a
/// multiple of neither 32 nor 64, kv_len off the 64-key block), an hd256 prompt off every
/// boundary, and a wrapped ring with four heads per kv head and a window below the tile.
const NC_FA_ROWS64_SHAPES: &[NcFaShape] = &[
    (300, 900, 8, 4, 128, 100, 0.0, None),
    (97, 777, 4, 2, 256, 0, 0.0, None),
    (200, 1000, 8, 2, 128, 33, 1.0, Some(320)),
];

/// The 64-row tile (`attn_nc_fa.rows = 64`, the `_r64` builds) agrees with the 32-row tile bit
/// for bit on one device and one input, over every shape in [`NC_FA_SHAPES`] and
/// [`NC_FA_ROWS64_SHAPES`] (partial tiles, kv lengths crossing the 64-key block, windows deep
/// in the context, wrapped rings, every head dim, g1 narrowing and MHA) at `gqa_heads` 2 and
/// 4, in both P·V loop shapes. Each row's QK, softmax and PV sums run in the same order and its
/// blocks start where the one-head tile's do, so no tolerance is owed. It also checks the
/// 64-row builds ran for the shapes that take them, and no 32-row backend ran one.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn attention_prefill_nc_fa_rows64_is_bit_identical() {
    if !nc_fa_rows64_fits(&VulkanBackend::new().unwrap()) {
        return;
    }
    for pv_unroll8 in [true, false] {
        for gqa_heads in [2, 4] {
            let rows32 = nc_fa_backend_rows(pv_unroll8, gqa_heads, 32);
            let rows64 = nc_fa_backend_rows(pv_unroll8, gqa_heads, 64);
            for &shape in NC_FA_SHAPES.iter().chain(NC_FA_ROWS64_SHAPES) {
                let (q, k, v) = nc_fa_inputs(shape);
                let want = nc_fa_dispatch(&rows32, shape, &q, &k, &v, 1).remove(0);
                let got = nc_fa_dispatch(&rows64, shape, &q, &k, &v, 1).remove(0);
                let mismatch = got
                    .iter()
                    .zip(&want)
                    .position(|(a, b)| a.to_bits() != b.to_bits());
                let ndiff = got
                    .iter()
                    .zip(&want)
                    .filter(|(a, b)| a.to_bits() != b.to_bits())
                    .count();
                assert_eq!(
                    mismatch,
                    None,
                    "attn_nc_fa {shape:?} pv_unroll8={pv_unroll8} gqa_heads={gqa_heads}: \
                     rows=64 differs from 32 at element {mismatch:?} ({ndiff} of {} differ)",
                    got.len()
                );
            }
            let built = nc_fa_built(&rows64);
            let pv = if pv_unroll8 { "" } else { "_pvfull" };
            for ceil in [128, 256] {
                let name = format!("attn_nc_fa_hd{ceil}{pv}_g{gqa_heads}_r64");
                assert!(
                    built.contains(&name.as_str()),
                    "gqa_heads={gqa_heads}: {name} never ran: {built:?}"
                );
            }
            assert!(
                built.iter().any(|n| !n.ends_with("_r64")),
                "gqa_heads={gqa_heads}: no shape fell back to a 32-row build: {built:?}"
            );
            assert!(
                built
                    .iter()
                    .filter(|n| n.contains("hd512"))
                    .all(|n| !n.ends_with("_r64")),
                "{built:?}"
            );
            assert!(
                nc_fa_built(&rows32).iter().all(|n| !n.ends_with("_r64")),
                "a rows=32 backend ran a 64-row build"
            );
        }
    }
}

/// Which build and grid `attention_prefill_nc_fa` dispatches: the 32-row GQA build by default
/// (`attn_nc_fa.rows` 32), the `_r64` twin with the parameter at 64 — one workgroup per 32
/// rows of each of two heads instead of per 16 — and the 32-row build at 64 where no 64-row
/// tile exists (one head a workgroup, hd=512). Read from the dispatches the recorder issued,
/// not from the outputs.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn attention_prefill_nc_fa_rows_selects_the_build_and_grid() {
    if !nc_fa_rows64_fits(&VulkanBackend::new().unwrap()) {
        return;
    }
    let default = VulkanBackend::new().unwrap();
    assert_eq!(
        default.tuning().attn_nc_fa_rows,
        32,
        "attn_nc_fa.rows is not 32 by default here; unset INFR_TUNE"
    );
    assert_eq!(
        default.tuning().attn_nc_fa_gqa_heads,
        2,
        "attn_nc_fa.gqa_heads is not 2 by default here; unset INFR_TUNE"
    );
    assert!(default.tuning().attn_nc_fa_pv_unroll8);
    let dispatched = |be: &VulkanBackend, shape: NcFaShape| {
        let (q, k, v) = nc_fa_inputs(shape);
        let (_, grids) =
            crate::recorder::capture_test_grids(|| nc_fa_dispatch(be, shape, &q, &k, &v, 1));
        grids
    };
    // (q_len, kv_len, nh, nkv, hd, window, scale, ring): 4 heads per kv head, so both 2 and 4
    // heads a workgroup are taken
    let shape = (100, 300, 8, 2, 128, 0, 0.0, None);
    let rows64 = nc_fa_backend_rows(true, 2, 64);
    for (be, kernel, groups) in [
        // ceil(100 / 16 rows a head) * (8 / 2 heads) workgroups, and ceil(100 / 32) * 4
        (&default, "attn_nc_fa_hd128_g2", 28),
        (&rows64, "attn_nc_fa_hd128_g2_r64", 16),
    ] {
        assert_eq!(
            dispatched(be, shape),
            [(kernel, [groups, 1, 1])],
            "rows={}",
            be.tuning().attn_nc_fa_rows
        );
    }
    // Four heads a workgroup: 8 rows a head at 32, 16 at 64.
    assert_eq!(
        dispatched(&nc_fa_backend_rows(true, 4, 32), shape),
        [("attn_nc_fa_hd128_g4", [13 * 2, 1, 1])]
    );
    assert_eq!(
        dispatched(&nc_fa_backend_rows(true, 4, 64), shape),
        [("attn_nc_fa_hd128_g4_r64", [7 * 2, 1, 1])]
    );
    // hd 256 and the unrolled-whole P·V loop take their own twins.
    assert_eq!(
        dispatched(
            &nc_fa_backend_rows(false, 2, 64),
            (96, 288, 8, 4, 192, 0, 0.0, None)
        ),
        [("attn_nc_fa_hd256_pvfull_g2_r64", [3 * 4, 1, 1])]
    );
    // No 64-row tile: one head a workgroup (MHA narrows gqa_heads to 1) and hd=512.
    assert_eq!(
        dispatched(
            &nc_fa_backend_rows(true, 2, 64),
            (50, 130, 4, 4, 128, 0, 0.0, None)
        ),
        [("attn_nc_fa_hd128", [2 * 4, 1, 1])]
    );
    assert_eq!(
        dispatched(
            &nc_fa_backend_rows(true, 2, 64),
            (70, 200, 2, 1, 512, 0, 0.0, None)
        ),
        [("attn_nc_fa_hd512_g2", [9, 1, 1])]
    );
}

/// The two P·V loop shapes of `attn_nc_fa` sum the same products in the same order, so on one
/// device and one input they agree bit for bit, over every shape in [`NC_FA_SHAPES`] and at
/// every `attn_nc_fa.gqa_heads`: one dispatch per build, no host reference
/// (`attention_prefill_nc_fa_matches_cpu` holds both builds to it). Both sides pin
/// `attn_nc_fa.gqa_heads` and `attn_nc_fa.pv_unroll8`, so a change of either default leaves
/// the comparison as it is; it also asserts the tuning default is `pv_unroll8 = true`.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn attention_prefill_nc_fa_pv_unroll_is_bit_identical() {
    assert!(
        VulkanBackend::new().unwrap().tuning().attn_nc_fa_pv_unroll8,
        "attn_nc_fa.pv_unroll8 is off by default here; unset INFR_TUNE"
    );
    for gqa_heads in [1, 2, 4] {
        let unroll8 = nc_fa_backend(true, gqa_heads);
        let full = nc_fa_backend(false, gqa_heads);
        for &shape in NC_FA_SHAPES {
            let (q, k, v) = nc_fa_inputs(shape);
            let want = nc_fa_dispatch(&unroll8, shape, &q, &k, &v, 1).remove(0);
            let got = nc_fa_dispatch(&full, shape, &q, &k, &v, 1).remove(0);
            let mismatch = got
                .iter()
                .zip(&want)
                .position(|(a, b)| a.to_bits() != b.to_bits());
            assert_eq!(
                mismatch, None,
                "attn_nc_fa gqa_heads={gqa_heads} {shape:?}: the PV_FULL_UNROLL build \
                 differs at element {mismatch:?}"
            );
        }
        // Which builds each backend created: every head-dim ceiling ran at this GQA width,
        // each in its own loop shape and in no other.
        let g = if gqa_heads > 1 {
            format!("_g{gqa_heads}")
        } else {
            String::new()
        };
        for (be, pv) in [(&unroll8, ""), (&full, "_pvfull")] {
            let built = nc_fa_built(be);
            for ceil in [128, 256, 512] {
                let name = format!("attn_nc_fa_hd{ceil}{pv}{g}");
                assert!(
                    built.contains(&name.as_str()),
                    "gqa_heads={gqa_heads}: {name} never ran: {built:?}"
                );
            }
            assert!(
                built
                    .iter()
                    .all(|n| n.contains("_pvfull") == !pv.is_empty()),
                "gqa_heads={gqa_heads}: a build of the other loop shape ran: {built:?}"
            );
        }
    }
}

/// Sets every element of cache position `p` (all kv heads, all dims; `rw` = nkv·hd) to `x`.
fn plant_row(cache: &mut [f32], rw: usize, p: usize, x: f32) {
    cache[p * rw..(p + 1) * rw].fill(x);
}

/// Checks `got` against the host reference `want` per (row, head) slice of `hd`: a slice
/// whose reference is finite must be finite on the GPU and within `tol`; a slice for which
/// `skip(row)` holds is not compared. Returns how many slices were compared and how many
/// reference slices are non-finite (the planted values reach those rows legitimately).
fn finite_rows_match(
    label: &str,
    got: &[f32],
    want: &[f32],
    hd: usize,
    nh: usize,
    tol: f32,
    skip: impl Fn(usize) -> bool,
) -> (usize, usize) {
    let (mut compared, mut poisoned) = (0, 0);
    for (s, (g, w)) in got.chunks(hd).zip(want.chunks(hd)).enumerate() {
        if !w.iter().all(|x| x.is_finite()) {
            poisoned += 1;
            continue;
        }
        if skip(s / nh) {
            continue;
        }
        compared += 1;
        let err = g
            .iter()
            .zip(w)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, infr_testkit::nan_max);
        assert!(
            err < tol,
            "{label}: row {} head {}: max_err {err:e} (non-finite: {})",
            s / nh,
            s % nh,
            g.iter().any(|x| !x.is_finite())
        );
    }
    (compared, poisoned)
}

/// A key the causal, window or `kv_len` mask removes contributes exactly nothing to
/// `attn_nc_fa`'s output, so a non-finite V there leaves the row finite, as it leaves the
/// host reference (which never reads it). Planted: `+inf` and NaN rows of V inside `kv_len`
/// past some rows' causal end, NaN below a windowed row's base, and non-finite K and V rows
/// past `kv_len` (what a rewind leaves). Every row whose reference is finite must match it.
/// Runs every head-dim build in both P·V loop shapes, at every `attn_nc_fa.gqa_heads` and at
/// both `attn_nc_fa.rows` where a 64-row build exists, and checks those builds ran. The
/// one-head cases come last, so the others report first.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn attention_prefill_nc_fa_masked_nonfinite_v() {
    const SHAPES: &[NcFaShape] = &[
        (100, 300, 4, 2, 128, 0, 0.0, None),
        (100, 300, 4, 2, 128, 64, 1.0, None),
        (130, 700, 8, 2, 128, 50, 0.0, None),
        (96, 400, 8, 2, 256, 128, 1.0, None),
        (37, 211, 4, 1, 512, 48, 1.0, None),
        (100, 260, 8, 2, 128, 64, 0.0, Some(192)),
    ];
    let rows64 = nc_fa_rows64_fits(&VulkanBackend::new().unwrap());
    for pv_unroll8 in [true, false] {
        for (gqa_heads, rows) in [(2, 32), (2, 64), (4, 32), (4, 64), (1, 32)] {
            if rows == 64 && !rows64 {
                continue;
            }
            let be = nc_fa_backend_rows(pv_unroll8, gqa_heads, rows);
            for &shape in SHAPES {
                let (q_len, kv_len, nh, nkv, hd, window, scale, ring_rows) = shape;
                let pos = kv_len - q_len;
                let rw = nkv * hd;
                let (q, k, v0) = nc_fa_inputs(shape);
                for (windowed, stale) in
                    [(false, false), (false, true), (true, false), (true, true)]
                {
                    if windowed && window == 0 {
                        continue;
                    }
                    let mut v = v0.clone();
                    if windowed {
                        // Nine positions below the last row's window base: masked for the
                        // last nine rows, inside the first block their tiles walk, and live
                        // (poisoning them) for the rows from it to nine before the end.
                        plant_row(&mut v, rw, pos + q_len - window - 9, f32::NAN);
                    } else {
                        // Masked for the rows before each, live for the rows from it on.
                        plant_row(&mut v, rw, pos + q_len / 2, f32::INFINITY);
                        plant_row(&mut v, rw, pos + q_len / 4, f32::NAN);
                    }
                    let want = attn_kv_cpu(&q, &k, &v, q_len, nh, nkv, hd, pos, window, scale);
                    // A full-context cache gets 64 rows past kv_len, zero when fresh and
                    // non-finite after a rewind; a ring has no rows past it.
                    let rcap = ring_rows.unwrap_or(kv_len + 64);
                    if stale && ring_rows.is_some() {
                        continue;
                    }
                    let mut kr = vec![0f32; rcap * rw];
                    let mut vr = vec![0f32; rcap * rw];
                    for j in 0..kv_len {
                        let r = j % rcap;
                        kr[r * rw..(r + 1) * rw].copy_from_slice(&k[j * rw..(j + 1) * rw]);
                        vr[r * rw..(r + 1) * rw].copy_from_slice(&v[j * rw..(j + 1) * rw]);
                    }
                    if stale {
                        for j in kv_len..rcap {
                            let x = if j % 2 == 0 {
                                f32::NAN
                            } else {
                                f32::NEG_INFINITY
                            };
                            plant_row(&mut kr, rw, j, x);
                            plant_row(&mut vr, rw, j, x);
                        }
                    }
                    let got =
                        nc_fa_dispatch_cache(&be, shape, &q, &kr, &vr, rcap * rw, 1).remove(0);
                    let label = format!(
                        "attn_nc_fa pv_unroll8={pv_unroll8} gqa_heads={gqa_heads} rows={rows} \
                         {shape:?} windowed={windowed} stale={stale}"
                    );
                    let (compared, poisoned) =
                        finite_rows_match(&label, &got, &want, hd, nh, 5e-3, |_| false);
                    println!("{label}: {compared} slices match, {poisoned} poisoned");
                    assert!(compared > 0 && poisoned > 0, "{label}: nothing planted");
                }
            }
            let built = nc_fa_built(&be);
            let pv = if pv_unroll8 { "" } else { "_pvfull" };
            let g = if gqa_heads > 1 {
                format!("_g{gqa_heads}")
            } else {
                String::new()
            };
            for ceil in [128, 256, 512] {
                let r64 = if rows == 64 && ceil <= 256 {
                    "_r64"
                } else {
                    ""
                };
                let name = format!("attn_nc_fa_hd{ceil}{pv}{g}{r64}");
                assert!(
                    built.contains(&name.as_str()),
                    "{name} never ran: {built:?}"
                );
            }
            if rows == 64 {
                // Every GQA build up to hd 256 is a 64-row one, whatever width the layer
                // narrowed to.
                let narrow: Vec<_> = built
                    .iter()
                    .filter(|n| {
                        (n.starts_with("attn_nc_fa_hd128") || n.starts_with("attn_nc_fa_hd256"))
                            && !n.ends_with("_r64")
                    })
                    .collect();
                assert!(
                    narrow.is_empty(),
                    "32-row builds ran at rows=64: {narrow:?} of {built:?}"
                );
            }
        }
    }
}

/// The rows-batched split-K pass (`attn_partial_mrows_c256`, `attn_mrows.mode`)
/// sums one V stream into four rows' accumulators, so a key one row masks (past its causal
/// end, or below its window base) is still read for it with p = 0. A non-finite V there must
/// leave that row finite, as it leaves the host reference. Planted: `+inf` and NaN rows of V
/// inside the groups' spans; every row whose reference is finite must match it. Checks the
/// batched kernel ran.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn attn_kv_split_mrows_masked_nonfinite_v() {
    mrows_masked_nonfinite_v(1, 4, 32);
}

/// [`attn_kv_split_mrows_masked_nonfinite_v`] on the 16-lane builds (`attn_mrows.subgroup` 16),
/// whose masked-key re-sum is its own code: one-, two- and four-head builds. Skipped, and
/// said so, where the device cannot pin 16 (it then runs the 32-lane builds).
#[test]
#[ignore = "requires a Vulkan GPU"]
fn attn_kv_split_mrows_sg16_masked_nonfinite_v() {
    mrows_masked_nonfinite_v(1, 4, 16);
    mrows_masked_nonfinite_v(2, 4, 16);
    mrows_masked_nonfinite_v(4, 8, 16);
}

/// [`attn_kv_split_mrows_masked_nonfinite_v`] on the `-DGQA_G` builds (`attn_mrows.gqa_heads`
/// 2 over four heads and 4 over eight, two kv heads each): each head's masked-key re-sum
/// must read its own row's causal end and window base, and the shared build must have run.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn attn_kv_split_mrows_gqa_masked_nonfinite_v() {
    mrows_masked_nonfinite_v(2, 4, 32);
    mrows_masked_nonfinite_v(4, 8, 32);
}

/// The body of the three tests above: the batched pass on a backend with
/// `attn_mrows.gqa_heads` = `gqa_heads` over `nh` heads and two kv heads, against the host
/// reference, and the build that name selects must have run.
fn mrows_masked_nonfinite_v(gqa_heads: usize, nh: usize, subgroup: u32) {
    let gqa = gqa_heads.to_string();
    let sg = subgroup.to_string();
    let be = be_with(|cfg| {
        cfg.tune.pin("attn_mrows.gqa_heads", &gqa);
        cfg.tune.pin("attn_mrows.subgroup", &sg);
    });
    assert_eq!(be.tuning().attn_mrows_gqa_heads, gqa_heads);
    if be.tuning().attn_mrows_subgroup != subgroup {
        println!("skipped: this device cannot pin subgroup {subgroup}");
        return;
    }
    // A device whose shared memory cannot hold the build runs the narrower one: say so.
    let max_shared = be.max_shared_memory_bytes();
    let taken = crate::gemm::attn_mrows_gqa_heads(gqa_heads, nh, 2, max_shared, subgroup);
    if crate::gemm::attn_mrows_shared_bytes(gqa_heads, subgroup) > max_shared {
        assert!(taken < gqa_heads, "narrowing ignored {max_shared} bytes");
        println!("skipped: gqa_heads {gqa_heads} needs more than {max_shared} shared bytes");
        return;
    }
    assert_eq!(taken, gqa_heads);
    let (rows, kv_len, nkv, hd, chunk) = (8usize, 600usize, 2usize, 128usize, 256);
    let n_chunks = kv_len.div_ceil(chunk);
    let pos = kv_len - rows;
    let rw = nkv * hd;
    for window in [0usize, 64] {
        // Causal: masked for rows 0-1 of group 0 and row 4 of group 1, live for the rest.
        // Windowed: one below row 5's window base, live for row 4 only.
        let mut plants = vec![(pos + 2, f32::NAN), (pos + 5, f32::INFINITY)];
        if window > 0 {
            plants.push((pos + 5 - window, f32::NAN));
        }
        for &(p, x) in &plants {
            let (q, k, mut v) = nc_fa_inputs((rows, kv_len, nh, nkv, hd, 0, 0.0, None));
            plant_row(&mut v, rw, p, x);
            let want = attn_kv_cpu(&q, &k, &v, rows, nh, nkv, hd, pos, window, 0.0);
            let bq = upf16(&be, &q);
            let bk = upf16(&be, &k);
            let bv = upf16(&be, &v);
            let o = be.alloc(rows * nh * hd * 4, BufferUsage::Readback).unwrap();
            let pm = be
                .alloc(rows * nh * n_chunks * 4, BufferUsage::Activations)
                .unwrap();
            let pl = be
                .alloc(rows * nh * n_chunks * 4, BufferUsage::Activations)
                .unwrap();
            let pacc = be
                .alloc(rows * nh * n_chunks * hd * 4, BufferUsage::Activations)
                .unwrap();
            let rec = be.recorder().unwrap();
            rec.attn_kv_split(
                bq.as_ref(),
                bk.as_ref(),
                bv.as_ref(),
                o.as_ref(),
                pm.as_ref(),
                pl.as_ref(),
                pacc.as_ref(),
                rows,
                pos,
                kv_len,
                nh,
                nkv,
                hd,
                chunk,
                n_chunks,
                0.0,
                window,
                None,
                false,
                false,
                0,
                true,
            );
            rec.finish().unwrap();
            let mut bytes = vec![0u8; rows * nh * hd * 4];
            be.download(o.as_ref(), &mut bytes).unwrap();
            let got: &[f32] = bytemuck::cast_slice(&bytes);
            let label = format!(
                "attn_partial_mrows_c256 sg={subgroup} gqa_heads={gqa_heads} nh={nh} window={window} \
                 planted={p}"
            );
            let (compared, poisoned) =
                finite_rows_match(&label, got, &want, hd, nh, 5e-3, |_| false);
            println!("{label}: {compared} slices match, {poisoned} poisoned");
            assert!(compared > 0 && poisoned > 0, "{label}: nothing planted");
        }
    }
    let name = format!(
        "attn_partial_mrows_c256{}{}",
        if gqa_heads == 1 {
            String::new()
        } else {
            format!("_g{gqa_heads}")
        },
        if subgroup == 16 { "_sg16" } else { "" }
    );
    let built = be
        .shared
        .kernels
        .lock()
        .unwrap()
        .contains_key(name.as_str());
    assert!(built, "{name} never ran");
}

/// Plan 27 S6 (`attn_split.rows_x`): the `-DROWS_X` row-major pass-1 grid
/// `(rows * group, n_chunks, nkv)` must be bit-identical (`to_bits()`) to the default grid on
/// both bound and BDA paths across shallow, deep, GQA (`group = 2, 4, 8`), causal, windowed,
/// and masked-nonfinite-V shapes, while leaving `rows == 1` decode untouched.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn attn_partial_rows_x_matches_bitwise() {
    let be_off = be_with(|cfg| {
        cfg.tune.pin("attn_split.rows_x", "false");
    });
    let be_on = be_with(|cfg| {
        cfg.tune.pin("attn_split.rows_x", "true");
    });
    assert!(!be_off.tuning().attn_split_rows_x);
    assert!(be_on.tuning().attn_split_rows_x);

    let run_one = |be: &VulkanBackend,
                   q: &[f32],
                   k: &[f32],
                   v: &[f32],
                   rows: usize,
                   pos: usize,
                   kv_len: usize,
                   nh: usize,
                   nkv: usize,
                   hd: usize,
                   chunk: usize,
                   n_chunks: usize,
                   window: usize,
                   bda: bool|
     -> Vec<f32> {
        let bq = upf16(be, q);
        let bk = if bda { upf16_kv(be, k) } else { upf16(be, k) };
        let bv = if bda { upf16_kv(be, v) } else { upf16(be, v) };
        let o = be.alloc(rows * nh * hd * 4, BufferUsage::Readback).unwrap();
        let pm = be
            .alloc(rows * nh * n_chunks * 4, BufferUsage::Activations)
            .unwrap();
        let pl = be
            .alloc(rows * nh * n_chunks * 4, BufferUsage::Activations)
            .unwrap();
        let pacc = be
            .alloc(rows * nh * n_chunks * hd * 4, BufferUsage::Activations)
            .unwrap();
        let rec = be.recorder().unwrap();
        if bda {
            let ka = bk.device_addr().expect("KvCache has BDA");
            let va = bv.device_addr().expect("KvCache has BDA");
            rec.attn_kv_split_at(
                bq.as_ref(),
                bk.as_ref(),
                bv.as_ref(),
                ka,
                va,
                o.as_ref(),
                pm.as_ref(),
                pl.as_ref(),
                pacc.as_ref(),
                rows,
                pos,
                kv_len,
                nh,
                nkv,
                hd,
                chunk,
                n_chunks,
                0.0,
                window,
                None,
                false,
                false,
                0,
                false,
                None,
            );
        } else {
            rec.attn_kv_split(
                bq.as_ref(),
                bk.as_ref(),
                bv.as_ref(),
                o.as_ref(),
                pm.as_ref(),
                pl.as_ref(),
                pacc.as_ref(),
                rows,
                pos,
                kv_len,
                nh,
                nkv,
                hd,
                chunk,
                n_chunks,
                0.0,
                window,
                None,
                false,
                false,
                0,
                false,
            );
        }
        rec.finish().unwrap();
        let mut bytes = vec![0u8; rows * nh * hd * 4];
        be.download(o.as_ref(), &mut bytes).unwrap();
        bytemuck::cast_slice(&bytes).to_vec()
    };

    // (rows, kv_len, nh, nkv, hd, window, masked_v_plant)
    type Case = (
        usize,
        usize,
        usize,
        usize,
        usize,
        usize,
        Option<(usize, f32)>,
    );
    let cases: &[Case] = &[
        // Shallow causal across GQA group = 2, 4, 8
        (2, 128, 8, 4, 128, 0, None),
        (4, 256, 16, 4, 128, 0, None),
        (3, 192, 16, 2, 128, 0, None),
        // Deep causal (multi-chunk)
        (4, 4096, 16, 4, 128, 0, None),
        (2, 4096, 16, 2, 128, 0, None),
        // Windowed (SWA)
        (4, 600, 16, 4, 128, 64, None),
        // Masked non-finite V (causal and windowed)
        (4, 512, 8, 4, 128, 0, Some((510, f32::NAN))),
        (4, 512, 16, 2, 128, 64, Some((512 - 4 - 64, f32::INFINITY))),
        // Decode (rows == 1): must stay untouched and bit-identical
        (1, 512, 16, 4, 128, 0, None),
    ];

    for &(rows, kv_len, nh, nkv, hd, window, plant) in cases {
        let pos = kv_len - rows;
        let swa_base = if window > 0 && pos + 1 > window {
            pos + 1 - window
        } else {
            0
        };
        let span = kv_len - swa_base;
        let chunk = crate::attn_chunk::static_chunk(span, crate::adapter::ATTN_SPLIT.min_chunk);
        let n_chunks = span.div_ceil(chunk);
        let (q, k, mut v) = nc_fa_inputs((rows, kv_len, nh, nkv, hd, 0, 0.0, None));
        if let Some((p, x)) = plant {
            plant_row(&mut v, nkv * hd, p, x);
        }
        for bda in [false, true] {
            let off = run_one(
                &be_off, &q, &k, &v, rows, pos, kv_len, nh, nkv, hd, chunk, n_chunks, window, bda,
            );
            let on = run_one(
                &be_on, &q, &k, &v, rows, pos, kv_len, nh, nkv, hd, chunk, n_chunks, window, bda,
            );
            assert_eq!(off.len(), on.len());
            for (i, (&a, &b)) in off.iter().zip(on.iter()).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "rows_x mismatch at rows={rows} kv_len={kv_len} nh={nh} nkv={nkv} \
                     window={window} bda={bda} plant={plant:?} elem={i}: off={a} ({:#x}) vs \
                     on={b} ({:#x})",
                    a.to_bits(),
                    b.to_bits(),
                );
            }
        }
    }

    // Verify the `_rx` kernels actually dispatched on `be_on` and never on `be_off`.
    let on_kernels = be_on.shared.kernels.lock().unwrap();
    assert!(
        on_kernels.contains_key("attn_partial_rx"),
        "attn_partial_rx never ran on rows_x=true"
    );
    assert!(
        on_kernels.contains_key("attn_partial_bda_rx"),
        "attn_partial_bda_rx never ran on rows_x=true"
    );
    let off_kernels = be_off.shared.kernels.lock().unwrap();
    assert!(
        !off_kernels.contains_key("attn_partial_rx")
            && !off_kernels.contains_key("attn_partial_bda_rx"),
        "rows_x kernel ran with attn_split.rows_x=false"
    );
}

/// The logical (position-ordered) Q, K and V of one [`NcFaShape`], rounded to f16.
fn nc_fa_inputs((q_len, kv_len, nh, nkv, hd, ..): NcFaShape) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let gen = |n: usize, salt: usize| -> Vec<f32> {
        (0..n)
            .map(|i| (((i * 13 + salt) % 29) as f32 - 14.0) * 0.05)
            .collect()
    };
    (
        r16(&gen(q_len * nh * hd, 1)),
        r16(&gen(kv_len * nkv * hd, 2)),
        r16(&gen(kv_len * nkv * hd, 3)),
    )
}

/// Uploads `q`, `k`, `v` (from [`nc_fa_inputs`]) for one [`NcFaShape`], records `runs`
/// `attention_prefill_nc_fa` dispatches on `be` into separate outputs, and returns each output.
fn nc_fa_dispatch(
    be: &VulkanBackend,
    shape: NcFaShape,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    runs: usize,
) -> Vec<Vec<f32>> {
    let (_, kv_len, _, nkv, hd, _, _, ring_rows) = shape;
    // Build the cache buffers in RING layout: position j lives at row j % rcap, ascending j
    // so later positions overwrite recycled rows (exactly what the runner's ring writes do).
    // rcap = kv_len for the full-context configs (the modulo is an identity there).
    let rcap = ring_rows.unwrap_or(kv_len);
    let rw = nkv * hd;
    let mut kr = vec![0f32; rcap * rw];
    let mut vr = vec![0f32; rcap * rw];
    for j in 0..kv_len {
        let r = j % rcap;
        kr[r * rw..(r + 1) * rw].copy_from_slice(&k[j * rw..(j + 1) * rw]);
        vr[r * rw..(r + 1) * rw].copy_from_slice(&v[j * rw..(j + 1) * rw]);
    }
    nc_fa_dispatch_cache(be, shape, q, &kr, &vr, rcap * rw, runs)
}

/// [`nc_fa_dispatch`] over caches already in their cache layout: `kr`/`vr` hold whole cache
/// rows (position `j` at row `j % (cap / (nkv·hd))`), and may run past `kv_len`.
fn nc_fa_dispatch_cache(
    be: &VulkanBackend,
    (q_len, kv_len, nh, nkv, hd, window, scale, _): NcFaShape,
    q: &[f32],
    kr: &[f32],
    vr: &[f32],
    cap: usize,
    runs: usize,
) -> Vec<Vec<f32>> {
    let pos_offset = kv_len - q_len;
    let bq = upf16(be, q);
    let bk = upf16(be, kr);
    let bv = upf16(be, vr);
    // dst is NOT tile-padded — the kernel guards pad-row writes (no Internal requirement)
    let outs: Vec<_> = (0..runs)
        .map(|_| {
            be.alloc(q_len * nh * hd * 4, BufferUsage::Readback)
                .unwrap()
        })
        .collect();
    let rec = be.recorder().unwrap();
    for o in &outs {
        rec.attention_prefill_nc_fa(
            bq.as_ref(),
            bk.as_ref(),
            bv.as_ref(),
            o.as_ref(),
            q_len,
            kv_len,
            nh,
            nkv,
            hd,
            pos_offset,
            window,
            scale,
            cap,
        );
    }
    rec.finish().unwrap();
    outs.iter()
        .map(|o| {
            let mut bytes = vec![0u8; q_len * nh * hd * 4];
            be.download(o.as_ref(), &mut bytes).unwrap();
            bytemuck::cast_slice(&bytes).to_vec()
        })
        .collect()
}

/// Runs one [`NcFaShape`] on `be` three times over `inputs` (its [`nc_fa_inputs`]) and checks
/// the three outputs agree bit for bit and the first is within the bound of `want`, the host
/// reference over the logical (position-ordered) K/V: the ring layout must be invisible.
fn run_attn_nc_fa(
    be: &VulkanBackend,
    shape: NcFaShape,
    (q, k, v): (&[f32], &[f32], &[f32]),
    want: &[f32],
) {
    let (q_len, kv_len, nh, nkv, hd, window, _, ring_rows) = shape;
    let pv_unroll8 = be.tuning().attn_nc_fa_pv_unroll8;
    let gqa_heads = be.tuning().attn_nc_fa_gqa_heads;
    let tag = format!(
        "attn_nc_fa pv_unroll8={pv_unroll8} gqa_heads={gqa_heads} q={q_len} kv={kv_len} \
         nh={nh}/{nkv} hd={hd} win={window} ring={ring_rows:?}"
    );
    let outs = nc_fa_dispatch(be, shape, q, k, v, 3);
    let got = &outs[0];
    assert!(
        got.iter().all(|x| x.is_finite()),
        "{tag}: non-finite output"
    );
    for (run, other) in outs.iter().enumerate().skip(1) {
        let ndiff = got.iter().zip(other).filter(|(a, b)| a != b).count();
        assert_eq!(
            ndiff, 0,
            "{tag}: nondeterministic — dispatch 0 vs {run}: {ndiff} differ"
        );
    }
    let err = got
        .iter()
        .zip(want)
        .map(|(a, b)| (a - b).abs())
        .fold(0f32, infr_testkit::nan_max);
    println!("{tag} max_err={err:e}");
    assert!(err < 5e-3, "{tag}: mismatch: {err}");
}

/// The work bound cuts the non-coopmat flash prefill (`attn_nc_fa`, one workgroup per query
/// tile and head group) into ranges of its grid, each in a submit of its own, bit-identical to
/// the whole dispatch: one backend with the bound off, one with a budget and prior so small
/// that the dispatch is cut, with one head per workgroup and with GQA-shared tiles. Runs on
/// any GPU, natively and under `INFR_FORCE_WAVE64`.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn attention_prefill_nc_fa_cut_is_bit_identical() {
    let (q_len, kv_len, nh, nkv, hd) = (448, 2000, 16, 8, 128);
    let tuned = |tune: &str| {
        let mut cfg = crate::test_config();
        cfg.kernels.vulkan.force_wave64 |= infr_testkit::gpu_env::force_wave64();
        cfg.kernels.vulkan.tune = infr_core::config::tune::TuneMap {
            entries: infr_core::config::tune::parse_list(tune).expect("tune list"),
        };
        VulkanBackend::new_with(std::sync::Arc::new(cfg)).unwrap()
    };
    let gen = |n: usize, salt: usize| -> Vec<f32> {
        (0..n)
            .map(|i| (((i * 13 + salt) % 29) as f32 - 14.0) * 0.05)
            .collect()
    };
    let (q, k, v) = (
        r16(&gen(q_len * nh * hd, 1)),
        r16(&gen(kv_len * nkv * hd, 2)),
        r16(&gen(kv_len * nkv * hd, 3)),
    );
    let run = |be: &VulkanBackend| -> Vec<f32> {
        let (bq, bk, bv) = (upf16(be, &q), upf16(be, &k), upf16(be, &v));
        let out = be
            .alloc(q_len * nh * hd * 4, BufferUsage::Readback)
            .unwrap();
        let rec = be.recorder().unwrap();
        rec.attention_prefill_nc_fa(
            bq.as_ref(),
            bk.as_ref(),
            bv.as_ref(),
            out.as_ref(),
            q_len,
            kv_len,
            nh,
            nkv,
            hd,
            kv_len - q_len,
            0,
            0.0,
            kv_len * nkv * hd,
        );
        rec.finish().unwrap();
        let mut bytes = vec![0u8; q_len * nh * hd * 4];
        be.download(out.as_ref(), &mut bytes).unwrap();
        bytemuck::cast_slice(&bytes).to_vec()
    };
    // Both tilings: one head per workgroup, and GQA-shared tiles (4 narrows to the `_g2`
    // build here, two heads per kv head).
    for gqa in ["1", "4"] {
        let whole = tuned(&format!("submit.budget_ms=0,attn_nc_fa.gqa_heads={gqa}"));
        let want = run(&whole);
        assert_eq!(whole.work_splits(), 0);
        let cut = tuned(&format!(
            "submit.budget_ms=1,submit.prior_gflops=1,attn_nc_fa.gqa_heads={gqa}"
        ));
        let got = run(&cut);
        println!(
            "attn_nc_fa gqa_heads={gqa} cut: {} dispatch(es) cut, {} submit(s) opened",
            cut.work_splits(),
            cut.segment_cuts().work
        );
        assert_eq!(cut.split_kernels().len(), 1, "{:?}", cut.split_kernels());
        assert!(cut.segment_cuts().work > 0, "the ranges shared one submit");
        let mismatch = got
            .iter()
            .zip(&want)
            .position(|(a, b)| a.to_bits() != b.to_bits());
        assert_eq!(
            mismatch, None,
            "cut attn_nc_fa gqa_heads={gqa} differs at element {mismatch:?}"
        );
    }
}

/// One `attn_nc_fa` microbenchmark cell: `(label, rows, kv_len, nh, nkv, hd, window, ring
/// rows)`; the query rows sit at the end of the context (`pos = kv_len - rows`).
type NcFaBenchCell = (
    &'static str,
    usize,
    usize,
    usize,
    usize,
    usize,
    usize,
    Option<usize>,
);

/// The `attn_nc_fa` microbenchmark's cells: each model shape at a shallow, an 8K-deep and a
/// 32K-deep context, 512 query rows (one prefill ubatch). The windowed shape reads a ring
/// cache sized as the runner sizes it (window plus ubatch, rounded up to 64 rows).
const NC_FA_BENCH_CELLS: &[NcFaBenchCell] = &[
    ("qwen3-1.7b nh16/8 hd128", 512, 512, 16, 8, 128, 0, None),
    ("qwen3-1.7b nh16/8 hd128", 512, 8192, 16, 8, 128, 0, None),
    ("qwen3-1.7b nh16/8 hd128", 512, 32768, 16, 8, 128, 0, None),
    ("qwen3-8b nh32/8 hd128", 512, 512, 32, 8, 128, 0, None),
    ("qwen3-8b nh32/8 hd128", 512, 8192, 32, 8, 128, 0, None),
    ("qwen3-8b nh32/8 hd128", 512, 32768, 32, 8, 128, 0, None),
    ("gemma-swa nh16/8 hd256", 512, 512, 16, 8, 256, 1024, None),
    (
        "gemma-swa nh16/8 hd256",
        512,
        8192,
        16,
        8,
        256,
        1024,
        Some(1536),
    ),
    (
        "gemma-swa nh16/8 hd256",
        512,
        32768,
        16,
        8,
        256,
        1024,
        Some(1536),
    ),
];

/// An ESTIMATED fp32 FMA peak of `be`'s device in GFLOP/s, or `None` when it cannot be
/// derived: compute units × 64 lanes × 2 FLOPs × the highest shader clock the kernel driver
/// lists. Single-issue: it does not count RDNA3/RDNA4 dual issue. Vulkan reports no clock, so
/// this reads Linux amdgpu's `pp_dpm_sclk` of the one DRM card whose PCI vendor and device
/// ids match the Vulkan device's (two matching cards, another OS or another driver: `None`).
fn nc_fa_bench_peak_estimate(be: &VulkanBackend) -> Option<f64> {
    let cu = be.caps().compute_units;
    if cu == 0 {
        return None;
    }
    // SAFETY: the backend owns a live instance and physical device for its whole lifetime.
    let props = unsafe {
        be.shared
            .instance
            .get_physical_device_properties(be.shared.physical_device)
    };
    let hex = |p: &std::path::Path| -> Option<u32> {
        let s = std::fs::read_to_string(p).ok()?;
        u32::from_str_radix(s.trim().trim_start_matches("0x"), 16).ok()
    };
    let mut clocks = Vec::new();
    for card in std::fs::read_dir("/sys/class/drm").ok()?.flatten() {
        let name = card.file_name().to_string_lossy().into_owned();
        if !name.starts_with("card") || name.contains('-') {
            continue;
        }
        let dev = card.path().join("device");
        if hex(&dev.join("vendor")) != Some(props.vendor_id)
            || hex(&dev.join("device")) != Some(props.device_id)
        {
            continue;
        }
        let sclk = std::fs::read_to_string(dev.join("pp_dpm_sclk")).ok()?;
        let mhz = sclk
            .lines()
            .filter_map(|l| {
                let v = l.split(':').nth(1)?.trim();
                v.split("Mhz").next()?.trim().parse::<f64>().ok()
            })
            .fold(0f64, f64::max);
        clocks.push(mhz);
    }
    match clocks[..] {
        [mhz] if mhz > 0.0 => Some(f64::from(cu) * 64.0 * 2.0 * mhz / 1e3),
        _ => None,
    }
}

/// Times `attention_prefill_nc_fa` on [`NC_FA_BENCH_CELLS`] and prints, per cell, the median
/// wall time of one dispatch in its own submit (after a warm-up dispatch) and two rates: one
/// over the recorder's `work_next` count, `4 · rows · kv_len · hd · nh`, which counts the keys
/// the causal and window masks leave dead as well, and one over the live keys alone, given as
/// a fraction of an ESTIMATED device peak ([`nc_fa_bench_peak_estimate`]). The wall time
/// covers creating the recorder, recording, submitting and waiting on the fence as well as
/// the kernel, a fixed cost that weighs most on the shallow cells. The work bound is off
/// (`submit.budget_ms = 0`) so each dispatch runs whole; other tuning comes from the
/// environment (`INFR_TUNE`), which is how two builds are compared. A measurement, not a
/// check: it asserts nothing.
#[test]
#[ignore = "requires a Vulkan GPU; a microbenchmark"]
fn attention_prefill_nc_fa_bench() {
    let cfg = infr_testkit::gpu_env::env_config_with_tune(&[("submit.budget_ms", "0")]);
    let be = VulkanBackend::new_with(std::sync::Arc::new(cfg)).unwrap();
    let peak = nc_fa_bench_peak_estimate(&be);
    println!(
        "attn_nc_fa bench on {} ({} CU), pv_unroll8={} gqa_heads={}; peak ESTIMATE {}",
        be.caps().name,
        be.caps().compute_units,
        be.tuning().attn_nc_fa_pv_unroll8,
        be.tuning().attn_nc_fa_gqa_heads,
        match peak {
            Some(p) => format!("{p:.0} GFLOP/s (CU x 64 lanes x 2 x max sclk, single-issue)"),
            None => "unknown".to_string(),
        }
    );
    println!(
        "ms: wall time of record + submit + fence wait for one dispatch (host overhead \
         included); first rate: 4*rows*kv_len*hd*nh FLOPs (counts masked-dead keys); live \
         keys: 4*hd*nh per attended key; median of the timed runs"
    );
    for &(label, rows, kv_len, nh, nkv, hd, window, ring_rows) in NC_FA_BENCH_CELLS {
        let rcap = ring_rows.unwrap_or(kv_len);
        let gen = |n: usize, salt: usize| -> Vec<f32> {
            (0..n)
                .map(|i| (((i * 13 + salt) % 29) as f32 - 14.0) * 0.05)
                .collect()
        };
        let up = |v: &[f32], usage| {
            let bits: Vec<u16> = v
                .iter()
                .map(|&x| half::f16::from_f32(x).to_bits())
                .collect();
            let b = be.alloc(bits.len() * 2, usage).unwrap();
            be.upload(b.as_ref(), bytemuck::cast_slice(&bits)).unwrap();
            b
        };
        let bq = up(&gen(rows * nh * hd, 1), BufferUsage::Activations);
        let bk = up(&gen(rcap * nkv * hd, 2), BufferUsage::KvCache);
        let bv = up(&gen(rcap * nkv * hd, 3), BufferUsage::KvCache);
        let out = be
            .alloc(rows * nh * hd * 4, BufferUsage::Activations)
            .unwrap();
        let once = || {
            let rec = be.recorder().unwrap();
            let t0 = std::time::Instant::now();
            rec.attention_prefill_nc_fa(
                bq.as_ref(),
                bk.as_ref(),
                bv.as_ref(),
                out.as_ref(),
                rows,
                kv_len,
                nh,
                nkv,
                hd,
                kv_len - rows,
                window,
                0.0,
                rcap * nkv * hd,
            );
            rec.finish().unwrap();
            t0.elapsed().as_secs_f64() * 1e3
        };
        once();
        let runs = if kv_len >= 32768 { 3 } else { 5 };
        let mut ms: Vec<f64> = (0..runs).map(|_| once()).collect();
        ms.sort_by(f64::total_cmp);
        let med = ms[runs / 2];
        let gflop = 4.0 * (rows * kv_len * hd * nh) as f64 / 1e9;
        let rate = gflop / (med / 1e3);
        // The keys each row attends to (causal end, window base), for a rate a windowed cell
        // can be compared by.
        let live: usize = (kv_len - rows..kv_len)
            .map(|p| {
                if window > 0 {
                    (p + 1).min(window)
                } else {
                    p + 1
                }
            })
            .sum();
        let live_rate = 4.0 * (live * hd * nh) as f64 / 1e9 / (med / 1e3);
        println!(
            "{label:<24} rows {rows:>4} kv {kv_len:>5} pos {:>5}: {med:>9.2} ms  \
             {rate:>7.1} GFLOP/s  live keys {live_rate:>6.1} GFLOP/s {}  (runs {ms:.2?})",
            kv_len - rows,
            match peak {
                Some(p) => format!("{:>5.1}% of est. peak", 100.0 * live_rate / p),
                None => "peak unknown".to_string(),
            },
        );
    }
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn attention_prefill_flash_reg_matches_cpu() {
    let be = be_with(|_| {});
    if !crate::test_has_f16_coopmat(&be, "attention_prefill_flash_reg_matches_cpu") {
        return;
    }
    for &(q, kv, nh, nkv) in &[
        (128usize, 128usize, 4usize, 2usize),
        (128, 300, 2, 1),
        (200, 600, 8, 4),
        (448, 2000, 16, 8), // qwen3-shaped
        (100, 100, 2, 2),   // q<128 → padded tile
    ] {
        run_attn_flash_reg(&be, q, kv, nh, nkv, 128);
    }
    let split = be_with(|v| v.tune.pin("attn_flash.splits", "4"));
    run_attn_flash_reg(&split, 128, 2000, 16, 8, 128);
    run_attn_flash_reg(&split, 200, 600, 2, 1, 128);
}

fn run_attn_flash_reg(
    be: &VulkanBackend,
    q_len: usize,
    kv_len: usize,
    nh: usize,
    nkv: usize,
    hd: usize,
) {
    let pos_offset = kv_len - q_len;
    let mpad = q_len.div_ceil(128) * 128;
    let gen = |n: usize, salt: usize| -> Vec<f32> {
        (0..n)
            .map(|i| (((i * 13 + salt) % 29) as f32 - 14.0) * 0.05)
            .collect()
    };
    let q = r16(&gen(q_len * nh * hd, 1));
    let k = r16(&gen(kv_len * nkv * hd, 2));
    let v = r16(&gen(kv_len * nkv * hd, 3));
    let mut qp = q.clone();
    qp.resize(mpad * nh * hd, 0.0);
    let mut kp = k.clone();
    kp.resize((kv_len + 128) * nkv * hd, 0.0);
    let mut vp = v.clone();
    vp.resize((kv_len + 128) * nkv * hd, 0.0);
    let bq = upf16(be, &qp);
    let bk = upf16(be, &kp);
    let bv = upf16(be, &vp);
    let bo = be.alloc(mpad * nh * hd * 4, BufferUsage::Readback).unwrap();
    let po = be
        .alloc(8 * mpad * nh * hd * 4, BufferUsage::Activations)
        .unwrap();
    let pmb = be
        .alloc(8 * mpad * nh * 4, BufferUsage::Activations)
        .unwrap();
    let plb = be
        .alloc(8 * mpad * nh * 4, BufferUsage::Activations)
        .unwrap();
    let rec = be.recorder().unwrap();
    rec.attention_prefill_flash_reg(
        bq.as_ref(),
        bk.as_ref(),
        bv.as_ref(),
        bo.as_ref(),
        po.as_ref(),
        pmb.as_ref(),
        plb.as_ref(),
        q_len,
        kv_len,
        nh,
        nkv,
        hd,
        pos_offset,
        None,
    );
    rec.finish().unwrap();
    let mut bytes = vec![0u8; mpad * nh * hd * 4];
    be.download(bo.as_ref(), &mut bytes).unwrap();
    let got: &[f32] = bytemuck::cast_slice(&bytes);
    let want = attn_kv_cpu(&q, &k, &v, q_len, nh, nkv, hd, pos_offset, 0, 0.0);
    let err = got[..q_len * nh * hd]
        .iter()
        .zip(&want)
        .map(|(a, b)| (a - b).abs())
        .fold(0f32, infr_testkit::nan_max);
    println!("attn_flash_reg q_len={q_len} kv_len={kv_len} nh={nh} max_err={err:e}");
    assert!(err < 5e-3, "attn_flash_reg mismatch: {err}");
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn native_gemm_mmq_q6k_matches_cpu() {
    // Q6_K dp4a GEMM vs a CPU reference: build a synthetic Q6_K weight (q6 ∈ 0..63, i8 sub-scale
    // per 16, f16 super-scale per 256), pack it into the 210-byte block layout, and check the
    // int8-dot GEMM matches the dequantized matmul. k must be a multiple of 256 (a Q6_K superblock)
    // so each column's k packs into whole blocks — exactly the real (down-proj) layout.
    let be = VulkanBackend::new().unwrap();
    let (m, k, n) = (70usize, 256usize, 128usize); // m not %64 → padding; k = 1 superblock; n%64
    let nblk = k / 32;
    let mpad = m.div_ceil(64) * 64;
    let nsb = k / 256; // superblocks per column
    let a: Vec<f32> = (0..m * k)
        .map(|i| ((i % 23) as f32 - 11.0) * 0.04)
        .collect();
    // q6 quants, per-16 i8 scales, per-256 f16 super-scale (weight g = col*k + kk).
    // NOT 64-periodic: the original `i*13 % 64` satisfied q6[p+64]==q6[p], which made the
    // shader's og=1/og=2 ql-source transposition (fixed 2026-07, see the .comp) invisible —
    // the `(i/64)*31` term breaks the period so a nibble-map regression fails loudly here.
    let q6: Vec<u32> = (0..n * k)
        .map(|i| ((i * 13 + (i / 64) * 31) % 64) as u32)
        .collect();
    let sc: Vec<i8> = (0..n * k / 16)
        .map(|b| ((b % 11) as i32 - 5) as i8)
        .collect();
    let d: Vec<half::f16> = (0..n * nsb)
        .map(|b| half::f16::from_f32(0.008 + (b % 5) as f32 * 0.001))
        .collect();
    // pack into 210-byte Q6_K blocks: [ql[128]][qh[64]][i8 scales[16]][f16 d]
    let mut blk = vec![0u8; n * nsb * 210];
    let sc_index = |g: usize| -> usize {
        // global i8-scale index for weight g, mirroring the shader's sc_idx within the superblock
        let p = g % 256;
        let (hf, ph) = (p / 128, p % 128);
        let (og, l) = (ph / 32, ph % 32);
        (g / 256) * 16 + hf * 8 + l / 16 + 2 * og
    };
    for (col, _) in (0..n).map(|c| (c, ())) {
        for sbk in 0..nsb {
            let base = (col * nsb + sbk) * 210;
            for p in 0..256usize {
                let g = col * k + sbk * 256 + p;
                let q = q6[g];
                let (hf, ph) = (p / 128, p % 128);
                let (og, l) = (ph / 32, ph % 32);
                let lo = hf * 64;
                let qh_byte = base + 128 + hf * 32 + l;
                match og {
                    0 => blk[base + lo + l] |= (q & 0xF) as u8,
                    1 => blk[base + lo + l + 32] |= (q & 0xF) as u8,
                    2 => blk[base + lo + l] |= ((q & 0xF) << 4) as u8,
                    _ => blk[base + lo + l + 32] |= ((q & 0xF) << 4) as u8,
                }
                blk[qh_byte] |= (((q >> 4) & 3) << (2 * og)) as u8;
            }
            // i8 scales at +192, f16 d at +208
            for s in 0..16 {
                blk[base + 192 + s] = sc[(col * nsb + sbk) * 16 + s] as u8;
            }
            let db = d[col * nsb + sbk].to_bits().to_le_bytes();
            blk[base + 208] = db[0];
            blk[base + 209] = db[1];
        }
    }
    let dq =
        |g: usize| -> f32 { d[g / 256].to_f32() * sc[sc_index(g)] as f32 * (q6[g] as f32 - 32.0) };

    let upf = |v: &[f32]| {
        let b = be.alloc(v.len() * 4, BufferUsage::Staging).unwrap();
        be.upload(b.as_ref(), bytemuck::cast_slice(v)).unwrap();
        b
    };
    let ba = upf(&a);
    let bw = be.upload_weight_bytes(&blk).unwrap();
    let bc = be.alloc(mpad * n * 4, BufferUsage::Readback).unwrap();
    let qa = be.alloc(mpad * k, BufferUsage::Activations).unwrap();
    let dact = be.alloc(mpad * nblk * 2, BufferUsage::Activations).unwrap();
    let sact = be.alloc(mpad * nblk * 2, BufferUsage::Activations).unwrap();

    let rec = be.recorder().unwrap();
    rec.quant_q8(ba.as_ref(), qa.as_ref(), dact.as_ref(), sact.as_ref(), m, k);
    rec.matmul_mmq_q6k(
        qa.as_ref(),
        dact.as_ref(),
        bw.as_ref(),
        0,
        bc.as_ref(),
        m,
        k,
        n,
    );
    rec.finish().unwrap();
    let mut bytes = vec![0u8; mpad * n * 4];
    be.download(bc.as_ref(), &mut bytes).unwrap();
    let got: &[f32] = bytemuck::cast_slice(&bytes);
    let mut e = 0f32;
    for r in 0..m {
        for col in 0..n {
            let want: f32 = (0..k).map(|x| a[r * k + x] * dq(col * k + x)).sum();
            e = infr_testkit::nan_max(e, (got[r * n + col] - want).abs());
        }
    }
    println!("native_gemm_mmq_q6k max_err={e:e}");
    assert!(e < 2e-2, "native_gemm_mmq_q6k mismatch: {e}"); // int8 activation quant tolerance
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn matmul_proj_matches_cpu() {
    let be = VulkanBackend::new().unwrap();
    if !crate::test_has_f16_coopmat(&be, "matmul_proj_matches_cpu") {
        return;
    }
    let (m, k, n) = (800usize, 64usize, 256usize); // m≥768 & not %64 → warp path + padding; n%256
    let mpad = m.div_ceil(64) * 64;
    let a: Vec<f32> = (0..m * k).map(|i| ((i % 17) as f32 - 8.0) * 0.05).collect();
    // weight W[N,K] (row-major [out,in]), f16-rounded
    let w: Vec<f32> = (0..n * k)
        .map(|i| half::f16::from_f32(((i * 13 % 23) as f32 - 11.0) * 0.02).to_f32())
        .collect();
    let upf = |v: &[f32]| {
        let b = be.alloc(v.len() * 4, BufferUsage::Staging).unwrap();
        be.upload(b.as_ref(), bytemuck::cast_slice(v)).unwrap();
        b
    };
    let ba = upf(&a);
    let bc = be.alloc(mpad * n * 4, BufferUsage::Readback).unwrap();
    let cpu = |label: &str, c: &[f32]| {
        let mut e = 0f32;
        for r in 0..m {
            for col in 0..n {
                let want: f32 = (0..k).map(|x| a[r * k + x] * w[col * k + x]).sum();
                e = infr_testkit::nan_max(e, (c[r * n + col] - want).abs());
            }
        }
        println!("matmul_proj {label} max_err={e:e}");
        assert!(e < 5e-3, "matmul_proj {label} mismatch: {e}");
    };

    // --- f16 weights ---
    let wf16: Vec<u16> = w
        .iter()
        .map(|&x| half::f16::from_f32(x).to_bits())
        .collect();
    let bw = be.upload_weight_bytes(bytemuck::cast_slice(&wf16)).unwrap();
    let rec = be.recorder().unwrap();
    rec.matmul_proj(ba.as_ref(), bw.as_ref(), bc.as_ref(), m, k, n);
    rec.finish().unwrap();
    let mut bytes = vec![0u8; mpad * n * 4];
    be.download(bc.as_ref(), &mut bytes).unwrap();
    cpu("f16", bytemuck::cast_slice(&bytes));
}

/// The F16-weight SPLIT-K warptile (DG slice-7: the SC soft-embedding GEMM's route — deep k,
/// narrow n, m below the wide-warp gate) vs a host reference on the SAME f16-rounded weights.
/// m=70 (not %64) exercises the padded-row store; splits=4 exercises the partial planes +
/// fixed-order reduce; k=2048 gives each split multiple BK=64 stages.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn matmul_native_splitk_f16_matches_cpu() {
    let be = VulkanBackend::new().unwrap();
    if !crate::test_has_f16_coopmat(&be, "matmul_native_splitk_f16_matches_cpu") {
        return;
    }
    let (m, k, n, splits) = (70usize, 2048usize, 256usize, 4usize);
    let mpad = m.div_ceil(64) * 64;
    let a: Vec<f32> = (0..m * k).map(|i| ((i % 17) as f32 - 8.0) * 0.05).collect();
    let w: Vec<f32> = (0..n * k)
        .map(|i| half::f16::from_f32(((i * 13 % 23) as f32 - 11.0) * 0.02).to_f32())
        .collect();
    let wf16: Vec<u16> = w
        .iter()
        .map(|&x| half::f16::from_f32(x).to_bits())
        .collect();
    let ba = be.alloc(a.len() * 4, BufferUsage::Staging).unwrap();
    be.upload(ba.as_ref(), bytemuck::cast_slice(&a)).unwrap();
    let bw = be.upload_weight_bytes(bytemuck::cast_slice(&wf16)).unwrap();
    let pk = be
        .alloc(splits * mpad * n * 4, BufferUsage::Activations)
        .unwrap();
    let bc = be.alloc(mpad * n * 4, BufferUsage::Readback).unwrap();
    let rec = be.recorder().unwrap();
    rec.matmul_native_splitk(
        infr_core::DType::F16,
        ba.as_ref(),
        bw.device_addr().unwrap(),
        0,
        pk.as_ref(),
        bc.as_ref(),
        m,
        k,
        n,
        splits,
        false,
    );
    rec.finish().unwrap();
    let mut bytes = vec![0u8; mpad * n * 4];
    be.download(bc.as_ref(), &mut bytes).unwrap();
    let got: &[f32] = bytemuck::cast_slice(&bytes);
    let mut e = 0f32;
    for r in 0..m {
        for col in 0..n {
            let want: f32 = (0..k).map(|x| a[r * k + x] * w[col * k + x]).sum();
            e = infr_testkit::nan_max(e, (got[r * n + col] - want).abs());
        }
    }
    println!("matmul_native_splitk f16 max_err={e:e}");
    assert!(e < 5e-2, "matmul_native_splitk f16 mismatch: {e}"); // f16 A rounding at k=2048
}

/// The IQ4_NL warp-GEMM family vs a CPU dequant reference — wide (BN=256), n128, n128_ag,
/// sk, and sk_ag tiles. Synthetic IQ4_NL blocks ([f16 d][u8 qs[16]] = 18 bytes / 32 elems,
/// value = d·kvalues[nibble]); m=70 (not %64) exercises padded rows, k=1024 gives split-K
/// multiple BK stages, n=16384 fills the wide-tile grid gate (ceil(70/64)·(16384/256) = 128).
/// The host reference rounds A to f16 first — every warp tile does (stage or A_GLOBAL cast).
#[test]
#[ignore = "requires a Vulkan GPU"]
fn native_gemm_warp_iq4nl_matches_cpu() {
    const KV: [i32; 16] = [
        -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
    ];
    let be = VulkanBackend::new().unwrap();
    let (m, k, n_max) = (70usize, 1024usize, 16384usize);
    if !crate::test_has_f16_coopmat(&be, "native_gemm_warp_iq4nl_matches_cpu") {
        return;
    }
    let mpad = m.div_ceil(64) * 64;
    let a: Vec<f32> = (0..m * k)
        .map(|i| half::f16::from_f32(((i % 23) as f32 - 11.0) * 0.04).to_f32())
        .collect();
    // weight element g = col*k + kk; blocks packed col-major contiguous
    let q: Vec<u32> = (0..n_max * k).map(|i| (i * 7 % 16) as u32).collect();
    let nblk = n_max * k / 32;
    let d: Vec<half::f16> = (0..nblk)
        .map(|b| half::f16::from_f32(0.01 + (b % 7) as f32 * 0.002))
        .collect();
    let mut blk = vec![0u8; nblk * 18];
    for b in 0..nblk {
        let db = d[b].to_bits().to_le_bytes();
        blk[b * 18] = db[0];
        blk[b * 18 + 1] = db[1];
        for j in 0..16 {
            blk[b * 18 + 2 + j] = (q[b * 32 + j] | (q[b * 32 + 16 + j] << 4)) as u8;
        }
    }
    let dq = |g: usize| -> f32 { d[g / 32].to_f32() * KV[q[g] as usize] as f32 };

    let ba = be.alloc(a.len() * 4, BufferUsage::Staging).unwrap();
    be.upload(ba.as_ref(), bytemuck::cast_slice(&a)).unwrap();
    let bw = be.upload_weight_bytes(&blk).unwrap();
    let a16 = be.alloc(mpad * k * 2, BufferUsage::Activations).unwrap();
    {
        let rec = be.recorder().unwrap();
        rec.store_f16(ba.as_ref(), a16.as_ref(), m * k, 0);
        rec.finish().unwrap();
    }
    let check = |bc: &dyn Buffer, n: usize, label: &str| {
        let mut bytes = vec![0u8; mpad * n * 4];
        be.download(bc, &mut bytes).unwrap();
        let got: &[f32] = bytemuck::cast_slice(&bytes);
        let mut e = 0f32;
        for r in 0..m {
            for col in 0..n {
                let want: f32 = (0..k).map(|x| a[r * k + x] * dq(col * k + x)).sum();
                e = infr_testkit::nan_max(e, (got[r * n + col] - want).abs());
            }
        }
        println!("native_gemm_warp_iq4nl {label} max_err={e:e}");
        assert!(e < 5e-2, "native_gemm_warp_iq4nl {label} mismatch: {e}");
    };

    // wide BN=256 tile (grid gate: ceil(70/64)·(16384/256) = 128 ≥ 128)
    let bc = be.alloc(mpad * n_max * 4, BufferUsage::Readback).unwrap();
    {
        let rec = be.recorder().unwrap();
        rec.matmul_native(
            infr_core::DType::Iq4Nl,
            ba.as_ref(),
            bw.as_ref(),
            bc.as_ref(),
            m,
            k,
            n_max,
        );
        rec.finish().unwrap();
    }
    check(bc.as_ref(), n_max, "wide");
    // n128 tile (n=128: below the wide gate, n%128==0)
    let n = 128usize;
    let bc = be.alloc(mpad * n * 4, BufferUsage::Readback).unwrap();
    {
        let rec = be.recorder().unwrap();
        rec.matmul_native(
            infr_core::DType::Iq4Nl,
            ba.as_ref(),
            bw.as_ref(),
            bc.as_ref(),
            m,
            k,
            n,
        );
        rec.finish().unwrap();
    }
    check(bc.as_ref(), n, "n128");
    // n128_ag (A pre-cast to f16)
    let bc = be.alloc(mpad * n * 4, BufferUsage::Readback).unwrap();
    {
        let rec = be.recorder().unwrap();
        rec.matmul_native_f16a(
            infr_core::DType::Iq4Nl,
            a16.as_ref(),
            bw.device_addr().unwrap(),
            0,
            bc.as_ref(),
            m,
            k,
            n,
        );
        rec.finish().unwrap();
    }
    check(bc.as_ref(), n, "n128_ag");
    // sk (split-K, f32 A) and sk_ag (split-K, f16 A)
    let splits = 4usize;
    let pk = be
        .alloc(splits * mpad * n * 4, BufferUsage::Activations)
        .unwrap();
    for (a_is_f16, label) in [(false, "sk"), (true, "sk_ag")] {
        let bc = be.alloc(mpad * n * 4, BufferUsage::Readback).unwrap();
        let ab: &dyn Buffer = if a_is_f16 { a16.as_ref() } else { ba.as_ref() };
        let rec = be.recorder().unwrap();
        rec.matmul_native_splitk(
            infr_core::DType::Iq4Nl,
            ab,
            bw.device_addr().unwrap(),
            0,
            pk.as_ref(),
            bc.as_ref(),
            m,
            k,
            n,
            splits,
            a_is_f16,
        );
        rec.finish().unwrap();
        check(bc.as_ref(), n, label);
    }
}

// ── chunked dense GEMV parity (issue #77) ────────────────────────────────────────────────────
// Proves the DISPATCH-level output-row chunking (`dispatch_gemv_chunked`) is BITWISE-identical
// to the single unchunked dispatch of the SAME kernel — the whole guarantee that lets a
// `>= 2^32`-element lm_head/embed run without widening any in-kernel index. Forces chunking on a
// small synthetic weight via the thread-local cap override (`with_bda_chunk_caps`), so it needs
// no `>4 GiB` tensor. Runs under the validation layer with zero VUIDs (same as the sibling
// weight_addr_parity suite). Covers m=1 (decode, the always-run path) and m>1 (the per-input-row
// decompose), a remainder tail (non-divisible row count), and the non-zero arena offset.
fn synth_w_bytes(n: usize, seed: usize) -> Vec<u8> {
    (0..n)
        .map(|i| {
            let h = (i.wrapping_mul(2654435761) ^ seed.wrapping_mul(40503)) >> 7;
            (h % 0x40) as u8
        })
        .collect()
}

/// One chunked-vs-unchunked leg: dispatch `linear_native_at` unchunked (production caps) and
/// chunked (a forced elem cap of ~`chunk_rows` rows) against the SAME arena weight, return both
/// output-bit vectors. `arena_prefix` parks the weight behind a garbage prefix at a non-zero
/// arena offset (exercises the folded chunk base + the address split together).
fn chunked_gemv_bits(
    be: &VulkanBackend,
    dtype: infr_core::DType,
    rows: usize,
    in_f: usize,
    out_f: usize,
    chunk_rows: usize,
    arena_prefix: usize,
) -> (Vec<u32>, Vec<u32>) {
    use infr_core::backend::BufferUsage;
    let (be_blk, bb) = infr_gguf::block_layout(dtype);
    let w_bytes = (in_f * out_f) / be_blk * bb;
    let w = synth_w_bytes(w_bytes, in_f * 31 + out_f * 7 + rows);
    let x: Vec<f32> = (0..rows * in_f)
        .map(|i| ((i % 17) as f32 - 8.0) * 0.05)
        .collect();
    let x_buf = be.alloc(rows * in_f * 4, BufferUsage::Activations).unwrap();
    be.upload(x_buf.as_ref(), bytemuck::cast_slice(&x)).unwrap();
    // Weight parked at a block-aligned, 256-aligned non-zero offset in a shared arena.
    let prefix = arena_prefix.div_ceil(bb.max(256)) * bb.max(256);
    let prefix = prefix.div_ceil(256) * 256;
    let mut backing = synth_w_bytes(prefix, 0xBAD);
    backing.extend_from_slice(&w);
    let (arena, addr0) = be.alloc_arena_bda(backing.len()).unwrap();
    be.upload(arena.as_ref(), &backing).unwrap();
    let addr = addr0 + prefix as u64;

    let run = |chunked: bool| -> Vec<u32> {
        let y = be
            .alloc(rows * out_f * 4, BufferUsage::Activations)
            .unwrap();
        let rec = be.recorder().unwrap();
        let go = || {
            rec.linear_native_at(
                dtype,
                addr,
                0,
                x_buf.as_ref(),
                y.as_ref(),
                rows,
                in_f,
                out_f,
            )
        };
        if chunked {
            // Force ~chunk_rows rows/chunk (byte cap left wide so the element cap drives it).
            with_bda_chunk_caps((chunk_rows * in_f + 1) as u64, u64::MAX, go);
        } else {
            go();
        }
        rec.finish().unwrap();
        let mut out = vec![0u8; rows * out_f * 4];
        be.download(y.as_ref(), &mut out).unwrap();
        bytemuck::cast_slice::<u8, u32>(&out).to_vec()
    };
    (run(false), run(true))
}

fn assert_chunk_parity(
    be: &VulkanBackend,
    dtype: infr_core::DType,
    rows: usize,
    in_f: usize,
    out_f: usize,
    chunk_rows: usize,
    off: usize,
) {
    // Sanity: this shape MUST actually split under the forced cap (else the test proves nothing).
    let chunks = bda_out_f_chunks(
        dtype,
        in_f,
        out_f,
        0,
        (chunk_rows * in_f + 1) as u64,
        u64::MAX,
    )
    .unwrap();
    assert!(
        chunks.len() >= 2,
        "{dtype:?} r{rows} {in_f}x{out_f}: forced cap did not split (got {} chunk)",
        chunks.len()
    );
    let (unchunked, chunked) = chunked_gemv_bits(be, dtype, rows, in_f, out_f, chunk_rows, off);
    assert!(
        unchunked.iter().any(|&b| b != 0),
        "{dtype:?} r{rows} {in_f}x{out_f}: unchunked output is all zeros — kernel not exercised"
    );
    assert_eq!(
        unchunked,
        chunked,
        "{dtype:?} r{rows} {in_f}x{out_f} chunk_rows={chunk_rows} off={off}: chunked dispatch \
         ({} chunks) is NOT bitwise-identical to the unchunked dispatch",
        chunks.len()
    );
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn chunked_dense_gemv_matches_unchunked() {
    let be = VulkanBackend::new().unwrap();
    for dtype in [
        infr_core::DType::Q4K,
        infr_core::DType::Q6K,
        infr_core::DType::Q8_0,
    ] {
        // m=1 decode, even split (256 rows → 4×64) at arena offset 0.
        assert_chunk_parity(&be, dtype, 1, 512, 256, 64, 0);
        // m=1 decode, REMAINDER tail (200 rows → 64,64,64,8), non-zero arena offset.
        assert_chunk_parity(&be, dtype, 1, 512, 200, 64, 4096);
        // m>1 (per-input-row decompose), out_f 64-aligned, non-zero offset.
        assert_chunk_parity(&be, dtype, 3, 512, 256, 64, 8192);
    }
}

/// The F16 builds take their grid from `gemv.f16_rows`, in the chunked dispatch too: each chunk
/// launches its own rows over the four a workgroup owns, rounded up, and a tail that is not a
/// whole number of workgroups is still written.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn chunked_f16_gemv_matches_unchunked() {
    let be = be_with(|cfg| cfg.tune.pin("gemv.f16_rows", "4"));
    let dtype = infr_core::DType::F16;
    let ((), grids) = crate::recorder::capture_test_grids(|| {
        // Chunks are whole numbers of `BDA_CHUNK_ROW_ALIGN` rows: 64, 64, 64 and a tail of 11.
        assert_chunk_parity(&be, dtype, 1, 512, 203, 64, 4096);
        assert_chunk_parity(&be, dtype, 3, 512, 256, 64, 8192);
    });
    let grid = |groups: u32| ("native_f16_rm4", [groups, 1, 1]);
    // Each leg dispatches unchunked, then chunked.
    let mut want = vec![
        grid(51),
        grid(16),
        grid(16),
        grid(16),
        grid(3),
        grid(3 * 64),
    ];
    want.extend([grid(16); 3 * 4]);
    assert_eq!(grids, want);
}

/// B44: `moe_topk`'s softmax weight branch must shift by the max unbiased logit over the WHOLE
/// selection, not over the first pick.
///
/// A router bias breaks the "first pick carries the largest logit" assumption — selection is by
/// `prob + bias`, weights come from the unbiased logits — so the first pick can be an expert
/// whose logit is far BELOW another selected one. Shifting by the first pick's logit then makes
/// `exp(logit - shift)` overflow to `+inf`, and under `norm_w` the renormalization divides
/// `inf/inf` = NaN. The gap here (0 vs 100) is synthetic: this is the hazard the shift protects
/// against, made large enough to actually cross f32's `exp` range (~88.7), so the test fails
/// with a NaN weight on a kernel that shifts by the wrong max.
///
/// Under renormalization the shift otherwise cancels algebraically, so a moderate gap could not
/// tell the two maxima apart at all.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn moe_topk_softmax_bias_shifts_by_selection_max() {
    let be = be_with(|_| {});
    let (n_tokens, n_expert, n_used) = (1usize, 8usize, 2usize);
    // Expert 0 wins selection on bias alone; expert 1 carries the far larger logit.
    let mut logits = vec![-50.0f32; n_expert];
    logits[0] = 0.0;
    logits[1] = 100.0;
    let mut bias = vec![0.0f32; n_expert];
    bias[0] = 200.0;
    let blog = upf32(&be, &logits);
    let bbias = upf32(&be, &bias);
    let bids = be
        .alloc(n_tokens * n_used * 4, BufferUsage::Readback)
        .unwrap();
    let bwts = be
        .alloc(n_tokens * n_used * 4, BufferUsage::Readback)
        .unwrap();
    let rec = be.recorder().unwrap();
    rec.moe_topk(
        blog.as_ref(),
        bids.as_ref(),
        bwts.as_ref(),
        bbias.as_ref(),
        n_tokens,
        n_expert,
        n_used,
        1.0,            // scale
        0,              // gating: softmax
        true,           // norm_w — the branch that used to read the first-pick max
        true,           // has_bias
        0,              // n_expert_groups
        0,              // n_expert_groups_used
        bbias.as_ref(), // hash_ids: unused dummy (hash == false)
        false,          // hash
    )
    .unwrap();
    rec.finish().unwrap();
    let mut idb = vec![0u8; n_tokens * n_used * 4];
    be.download(bids.as_ref(), &mut idb).unwrap();
    let ids: &[u32] = bytemuck::cast_slice(&idb);
    let mut wb = vec![0u8; n_tokens * n_used * 4];
    be.download(bwts.as_ref(), &mut wb).unwrap();
    let wts: &[f32] = bytemuck::cast_slice(&wb);
    // Selection is by `prob + bias`: expert 0's ~0 + 200 beats expert 1's ~1, then the rest.
    assert_eq!(ids, &[0u32, 1], "selection order changed: {ids:?}");
    // Weights come from the UNBIASED logits, renormalized over the selection: expert 1's 100
    // dominates expert 0's 0, so the pair is ~[0, 1].
    assert!(
        wts.iter().all(|w| w.is_finite()),
        "softmax overflowed — weights {wts:?} (shift taken from the first pick, not the \
         selection max)"
    );
    assert!(
        wts[0] < 1e-30,
        "expected ~0 for the low-logit pick: {wts:?}"
    );
    assert!(
        (wts[1] - 1.0).abs() < 1e-6,
        "expected ~1 for the high-logit pick: {wts:?}"
    );
}

/// `moe_topk`'s workgroup arg-max must pick (highest score, then LOWEST expert id) in slot
/// order — the order the host router and the CPU interpreter use — whichever lane, chunk and
/// subgroup the candidates live in. 160 experts put each lane on two chunks (`t`, `t+128`),
/// and the tied maxima sit in different subgroups at every subgroup size the device may pick
/// (ids 3, 70, 130 tie; 40 and 100 tie one step lower), so a reduction that drops the id
/// tie-break, or keeps only one subgroup's candidate, picks a different id or order. A second
/// row runs the biased-softmax selection (ERNIE 4.5's `sel_by_prob` path) on well-separated
/// scores, with the weights checked against the renormalized softmax.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn moe_topk_selects_by_score_then_lowest_id() {
    let be = be_with(|_| {});
    let (n_expert, n_used) = (160usize, 6usize);
    let run = |logits: &[f32], bias: &[f32], has_bias: bool| -> (Vec<u32>, Vec<f32>) {
        let blog = upf32(&be, logits);
        let bbias = upf32(&be, bias);
        let bids = be.alloc(n_used * 4, BufferUsage::Readback).unwrap();
        let bwts = be.alloc(n_used * 4, BufferUsage::Readback).unwrap();
        let rec = be.recorder().unwrap();
        rec.moe_topk(
            blog.as_ref(),
            bids.as_ref(),
            bwts.as_ref(),
            bbias.as_ref(),
            1,
            n_expert,
            n_used,
            1.0,
            0, // softmax
            true,
            has_bias,
            0,
            0,
            bbias.as_ref(),
            false,
        )
        .unwrap();
        rec.finish().unwrap();
        let mut idb = vec![0u8; n_used * 4];
        be.download(bids.as_ref(), &mut idb).unwrap();
        let mut wb = vec![0u8; n_used * 4];
        be.download(bwts.as_ref(), &mut wb).unwrap();
        (
            bytemuck::cast_slice::<u8, u32>(&idb).to_vec(),
            bytemuck::cast_slice::<u8, f32>(&wb).to_vec(),
        )
    };

    // Ties on raw logits (no bias: softmax selection ranks the logits themselves).
    let mut logits: Vec<f32> = (0..n_expert).map(|e| (e as f32 * 0.37).sin()).collect();
    for e in [3usize, 70, 130] {
        logits[e] = 5.0;
    }
    for e in [100usize, 40] {
        logits[e] = 4.0;
    }
    logits[159] = 3.0;
    let (ids, wts) = run(&logits, &vec![0.0; n_expert], false);
    assert_eq!(ids, [3, 70, 130, 40, 100, 159], "tie order: {ids:?}");
    let ex: Vec<f32> = ids
        .iter()
        .map(|&e| (logits[e as usize] - 5.0).exp())
        .collect();
    let sum: f32 = ex.iter().sum();
    for (w, e) in wts.iter().zip(&ex) {
        assert!((w - e / sum).abs() < 1e-6, "weights {wts:?}");
    }

    // Biased softmax (ERNIE 4.5): the bias reorders the selection, the weights stay unbiased.
    let logits: Vec<f32> = (0..n_expert).map(|e| (e as f32 * 0.21).cos()).collect();
    let mut bias = vec![0.0f32; n_expert];
    for (rank, e) in [150usize, 7, 128, 64, 1, 99].into_iter().enumerate() {
        bias[e] = 10.0 - rank as f32;
    }
    let (ids, wts) = run(&logits, &bias, true);
    assert_eq!(ids, [150, 7, 128, 64, 1, 99], "biased order: {ids:?}");
    let mx = ids
        .iter()
        .map(|&e| logits[e as usize])
        .fold(f32::MIN, f32::max);
    let ex: Vec<f32> = ids
        .iter()
        .map(|&e| (logits[e as usize] - mx).exp())
        .collect();
    let sum: f32 = ex.iter().sum();
    for (w, e) in wts.iter().zip(&ex) {
        assert!((w - e / sum).abs() < 1e-6, "biased weights {wts:?}");
    }
}

/// First run of digits after `marker` — `128` from `layout(local_size_x = 128,`, `8` from
/// `#define MAX_CHUNKS 8u`. (`adapter_tests.rs`'s `glsl_define_u32` cannot read the latter: GLSL's
/// `u` suffix is not part of a `u32`.)
fn glsl_u32_after(src: &str, marker: &str) -> usize {
    let rest = src
        .split_once(marker)
        .unwrap_or_else(|| panic!("`{marker}` not found in the shader source"))
        .1;
    let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
    digits
        .parse()
        .unwrap_or_else(|e| panic!("no u32 after `{marker}`: {e}"))
}

/// The embed gather folds a table into its 64-bit base once either u32 addressing unit runs
/// out. A 16-bit table's BYTE offsets wrap at half its element cap (two bytes per element), so
/// the element count alone would keep a wrapping table on the u32 path.
#[test]
fn embed_gather_folds_on_either_addressing_cap() {
    let caps = (BDA_CHUNK_UNIT_MAX, BDA_CHUNK_UNIT_MAX);
    let ne = 4096usize;
    let f16_rows = (BDA_CHUNK_UNIT_MAX / (ne as u64 * 2)) as usize;
    assert!(
        embed_gather_folds(f16_rows, ne, ne * 2, caps),
        "f16 at the byte cap"
    );
    assert!(
        !embed_gather_folds(f16_rows - 1, ne, ne * 2, caps),
        "f16 under both caps"
    );
    // Q8_0 (34 bytes per 32 elements) reaches the byte cap first too.
    let q8_stride = ne / 32 * 34;
    let q8_rows = BDA_CHUNK_UNIT_MAX.div_ceil(q8_stride as u64) as usize;
    assert!((q8_rows as u64) * (ne as u64) < BDA_CHUNK_UNIT_MAX);
    assert!(embed_gather_folds(q8_rows, ne, q8_stride, caps), "Q8_0");
    // A 4-bit table reaches the element cap long before the byte cap.
    let q4_stride = ne / 32 * 18;
    assert!(embed_gather_folds(
        (BDA_CHUNK_UNIT_MAX / ne as u64) as usize,
        ne,
        q4_stride,
        caps
    ));
    assert!(!embed_gather_folds(1000, ne, q4_stride, caps));
}

/// The 64-bit row fold an f16 table takes at the BYTE cap gathers the same rows as the u32
/// element path. The byte cap is lowered under the table's size (elements left at the real
/// cap), so the small table takes the fold `embed_gather_folds` now routes byte-capped tables
/// to.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn embed_gather_f16_byte_cap_fold_matches_the_element_path() {
    use infr_core::backend::BufferUsage;
    let be = be_with(|_| {});
    let (n_rows, ne) = (16usize, 256usize);
    let table: Vec<half::f16> = (0..n_rows * ne)
        .map(|i| half::f16::from_f32((i as f32 * 0.37).sin()))
        .collect();
    let w = be.alloc(n_rows * ne * 2, BufferUsage::Weights).unwrap();
    let bytes: Vec<u8> = table.iter().flat_map(|v| v.to_le_bytes()).collect();
    be.upload(w.as_ref(), &bytes).unwrap();
    let ids: [i32; 4] = [3, 0, 7, 12];
    let id_buf = be.alloc(ids.len() * 4, BufferUsage::Activations).unwrap();
    be.upload(id_buf.as_ref(), bytemuck::cast_slice(&ids))
        .unwrap();
    let byte_cap = (n_rows * ne * 2 / 2) as u64;
    assert!(embed_gather_folds(
        n_rows,
        ne,
        ne * 2,
        (BDA_CHUNK_UNIT_MAX, byte_cap)
    ));
    let run = |fold: bool| -> Vec<f32> {
        let y = be
            .alloc(ids.len() * ne * 4, BufferUsage::Activations)
            .unwrap();
        let rec = be.recorder().unwrap();
        let go = || {
            rec.embed_gather(
                infr_core::DType::F16,
                w.as_ref(),
                id_buf.as_ref(),
                y.as_ref(),
                ids.len(),
                ne,
                1.0,
            )
            .unwrap()
        };
        if fold {
            with_bda_chunk_caps(BDA_CHUNK_UNIT_MAX, byte_cap, go);
        } else {
            go();
        }
        rec.finish().unwrap();
        let mut out = vec![0f32; ids.len() * ne];
        be.download(y.as_ref(), bytemuck::cast_slice_mut(&mut out))
            .unwrap();
        out
    };
    let want: Vec<f32> = ids
        .iter()
        .flat_map(|&r| table[r as usize * ne..(r as usize + 1) * ne].iter())
        .map(|v| v.to_f32())
        .collect();
    assert_eq!(run(false), want, "element-offset path");
    assert_eq!(run(true), want, "64-bit row fold");
}

/// Lowered addressing caps (`INFR_BDA_CHUNK_BYTES`) can push any table onto the 64-bit row
/// fold; one whose row stride is not word-aligned (Q4_0 at ne=32: 18 bytes) is refused with an
/// error the caller can return, never a panic.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn embed_gather_refuses_a_forced_fold_on_an_unaligned_row() {
    use infr_core::backend::BufferUsage;
    let be = be_with(|_| {});
    let (n_rows, ne) = (16usize, 32usize);
    let (be_blk, bb) = infr_gguf::block_layout(infr_core::DType::Q4_0);
    let stride = ne / be_blk * bb;
    assert!(!stride.is_multiple_of(4));
    let w = be.alloc(n_rows * stride, BufferUsage::Weights).unwrap();
    be.upload(w.as_ref(), &vec![0u8; n_rows * stride]).unwrap();
    let ids = be.alloc(4, BufferUsage::Activations).unwrap();
    be.upload(ids.as_ref(), &0i32.to_le_bytes()).unwrap();
    let y = be.alloc(ne * 4, BufferUsage::Activations).unwrap();
    let rec = be.recorder().unwrap();
    let err = with_bda_chunk_caps(BDA_CHUNK_UNIT_MAX, 64, || {
        rec.embed_gather(
            infr_core::DType::Q4_0,
            w.as_ref(),
            ids.as_ref(),
            y.as_ref(),
            1,
            ne,
            1.0,
        )
    })
    .expect_err("a forced fold on an unaligned row must be refused");
    assert!(
        err.to_string().contains("non-word-aligned row stride"),
        "{err}"
    );
}

/// `MOE_TOPK_MAX_EXPERTS` is the host's copy of `moe_topk.comp`'s `ssel_adj` capacity, and
/// nothing in the toolchain ties the two together. Drift in the dangerous direction is exactly
/// B67: the shared array was sized 256 while the selection scan indexed every expert up to the
/// chunked headroom, so a 512-expert model wrote and read past it — undefined behaviour, not a
/// refusal. Read both numbers back out of the shader text, and check the array is still
/// declared THROUGH them rather than with a bare literal this test could not see.
#[test]
fn moe_topk_shader_ceiling_matches_host() {
    let src = include_str!("../../shaders/moe_topk.comp");
    let lanes = glsl_u32_after(src, "layout(local_size_x = ");
    let chunks = glsl_u32_after(src, "#define MAX_CHUNKS ");
    assert_eq!(
        lanes * chunks,
        MOE_TOPK_MAX_EXPERTS,
        "moe_topk.comp's ssel_adj capacity drifted from the host guard"
    );
    assert!(
        src.contains("shared float ssel_adj[gl_WorkGroupSize.x * MAX_CHUNKS];"),
        "moe_topk.comp's ssel_adj is no longer sized by the scan's own headroom"
    );
}

/// The host picks `hadamard.comp`'s build by `HADAMARD_NARROW_BLOCK` and
/// `HADAMARD_MAX_BLOCK`, and a shared array narrower than the block it is handed would leave
/// output unwritten: `build.rs` must compile the two builds with exactly those arrays, the
/// wide one taking a block per workgroup (the host dispatches a workgroup per block for it).
/// It checks only `build.rs`'s defines against the host constants, not the shader's thread
/// count or `gemm.rs`'s `include_bytes!` names.
#[test]
fn hadamard_builds_hold_the_host_chunks() {
    let build = include_str!("../../build.rs");
    for (name, chunk, one_block) in [
        ("hadamard_s128", HADAMARD_NARROW_BLOCK, ""),
        (
            "hadamard",
            infr_core::graph::HADAMARD_MAX_BLOCK as usize,
            ", \"-DHAD_ONE_BLOCK\"",
        ),
    ] {
        let entry = format!("(\"hadamard\", \"{name}\", &[\"-DHAD_S={chunk}\"{one_block}])");
        assert!(
            build.contains(&entry),
            "build.rs no longer builds {name} with a {chunk}-element shared array{one_block}"
        );
    }
}

/// `MOE_TOPK_MAX_GROUPS` is the host's copy of the shader's per-group array size; read it back
/// out of the shader text, and check both arrays are still declared through it.
#[test]
fn moe_topk_group_bound_matches_host() {
    let src = include_str!("../../shaders/moe_topk.comp");
    assert_eq!(
        glsl_u32_after(src, "#define MOE_TOPK_MAX_GROUPS "),
        MOE_TOPK_MAX_GROUPS as usize,
        "moe_topk.comp's MOE_TOPK_MAX_GROUPS drifted from the host guard"
    );
    for decl in [
        "float gscore[MOE_TOPK_MAX_GROUPS];",
        "bool chosen[MOE_TOPK_MAX_GROUPS];",
    ] {
        assert!(
            src.contains(decl),
            "moe_topk.comp no longer declares `{decl}`"
        );
    }
}

/// Group-limited routing past the shader's group arrays, or with a group count that leaves
/// experts outside every group, is refused at record time; a count that fits and divides is
/// not.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn moe_topk_refuses_groups_it_cannot_route() {
    let be = be_with(|_| {});
    let dummy = be.alloc(4, BufferUsage::Activations).unwrap();
    let rec = be.recorder().unwrap();
    let call = |n_expert: usize, groups: u32| {
        rec.moe_topk(
            dummy.as_ref(),
            dummy.as_ref(),
            dummy.as_ref(),
            dummy.as_ref(),
            1,
            n_expert,
            1,
            1.0,
            0,
            false,
            false,
            groups,
            1,
            dummy.as_ref(),
            false,
        )
    };
    let over = MOE_TOPK_MAX_GROUPS + 1;
    let err = call(over as usize * 2, over).unwrap_err().to_string();
    assert!(err.contains("MOE_TOPK_MAX_GROUPS"), "{err}");
    let err = call(12, 5).unwrap_err().to_string();
    assert!(err.contains("not divisible by n_expert_groups"), "{err}");
    if let Err(e) = call(MOE_TOPK_MAX_GROUPS as usize * 4, MOE_TOPK_MAX_GROUPS) {
        assert!(
            !e.to_string().contains("n_expert_groups"),
            "the ceiling itself must not be refused: {e}"
        );
    }
}

/// The host guard refuses above the ceiling rather than dispatching a shader that would run
/// off `ssel_adj`, and does NOT refuse AT it — an off-by-one there would reject a model the
/// kernel fits.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn moe_topk_refuses_above_the_expert_ceiling() {
    let be = be_with(|_| {});
    let dummy = be.alloc(4, BufferUsage::Activations).unwrap();
    let rec = be.recorder().unwrap();
    let call = |n_expert: usize| {
        rec.moe_topk(
            dummy.as_ref(),
            dummy.as_ref(),
            dummy.as_ref(),
            dummy.as_ref(),
            1,
            n_expert,
            1,
            1.0,
            0,
            false,
            false,
            0,
            0,
            dummy.as_ref(),
            false,
        )
    };
    let err = call(MOE_TOPK_MAX_EXPERTS + 1).unwrap_err().to_string();
    assert!(
        err.contains("MOE_TOPK_MAX_EXPERTS"),
        "expected the ceiling refusal, got {err}"
    );
    // At the ceiling the dispatch may still fail on these dummy buffers, but never with the
    // refusal above.
    if let Err(e) = call(MOE_TOPK_MAX_EXPERTS) {
        assert!(
            !e.to_string().contains("MOE_TOPK_MAX_EXPERTS"),
            "the ceiling itself must not be refused: {e}"
        );
    }
}

/// `attn_temp` refuses an element count past its shader's `uint` index by name, before it
/// records anything, rather than truncating the count.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn attn_temp_refuses_an_element_count_past_u32() {
    let be = be_with(|_| {});
    let dummy = be.alloc(4, BufferUsage::Activations).unwrap();
    let rec = be.recorder().unwrap();
    let rows = (u32::MAX as usize).div_ceil(64) + 1;
    let err = rec
        .attn_temp(dummy.as_ref(), dummy.as_ref(), rows, 64, 0, 8, 0.1, 0)
        .unwrap_err()
        .to_string();
    assert!(
        err.contains("exceed attn_temp.comp's u32 element index"),
        "expected the element-count refusal, got {err}"
    );
    rec.finish().unwrap();
}

/// MLA (DeepSeek V2/V3 absorbed form) on the REAL Vulkan path, vs a CPU reference — the
/// smallest possible dispatch of `recorder.mla` (no model, no seam), on the DeepSeek-sized
/// shape `mla_parity` in infr-llama/tests/seam_op_parity.rs uses. This is the regression test
/// for the "logical device has been lost" hang the kernel caused on RDNA3 (see the .comp's
/// header).
///
/// Run against BOTH tiers. They are separate SPIR-V with separate reductions and separate
/// softmax structure (`mla.comp`'s `-DMLA_SG`), and the shipped default only ever dispatches
/// one of them — so a scalar-only regression would otherwise sit unexecuted behind a knob
/// nothing exercises, which is the same thing as not having a fallback.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn mla_matches_cpu_reference() {
    for sg in [true, false] {
        mla_matches_cpu_reference_at(sg);
    }
}

fn mla_matches_cpu_reference_at(sg: bool) {
    let be = be_with(|c| {
        c.tune
            .pin("mla.sg_enabled", if sg { "true" } else { "false" })
    });
    // Seam-family shape (rows=1 decode, ring cap=12) but with TWO attended keys (pos=1, causal)
    // so the absorbed-query scores actually shape the softmax — at kv_len=1 softmax is trivial
    // and the output is independent of q, which hid the wk_b transposition bug for months.
    // Exercises the ring-buffer path with cap > kv_len and the full shared-memory arrays.
    let (rows, nh, kv_lora, qk_nope, qk_rope, vhd) =
        (1usize, 16usize, 512usize, 128usize, 64usize, 128usize);
    let cap_rows = 12usize; // ring capacity — bigger than kv_len
    let kv_len = 2usize; // attended keys dispatched (pos=1 causal → keys 0..=1)
    let key_len = kv_lora + qk_rope; // 576
    let q_head_dim = qk_nope + qk_rope; // 192
    let scale = 1.0 / ((qk_nope + qk_rope) as f32).sqrt();
    let theta = 10000.0_f32;
    // Synthetic identity-ish wk_b/wv_b: wk_b[h] maps nope dims onto distinct latent slots,
    // wv_b[h] is a shifted identity — the CPU reference reproduces the same math.
    let mut wk: Vec<f32> = vec![0f32; nh * kv_lora * qk_nope];
    let s = kv_lora * qk_nope;
    for h in 0..nh {
        for a in 0..qk_nope {
            let slot = (h + 3 * a) % kv_lora;
            wk[h * s + slot * qk_nope + a] = 1.0;
        }
    }
    let mut wv: Vec<f32> = vec![0f32; nh * kv_lora * vhd];
    for h in 0..nh {
        let off = h * kv_lora * vhd;
        for a in 0..kv_lora.min(vhd) {
            wv[off + a * vhd + a] = 1.0;
        }
    }
    // Small, signed inputs, so the two keys' scores land within a few units of each other and
    // the softmax actually weighs them. With inputs in the thousands the scores sit orders of
    // magnitude apart, the softmax is a hard argmax, and the output is the winner's V whatever
    // the scores are — a kernel that mis-scaled every score then passed at an error of 0.
    let qi: Vec<f32> = (0..rows * nh * q_head_dim)
        .map(|i| ((i % 17) as f32 - 8.0) / 2.0)
        .collect();
    // Random-but-deterministic K rows (xorshift, multiples of 1/1024 below 1 in magnitude, so
    // the f16 cache cast is exact): a fixed column pattern makes every key row a constant
    // shift of the others, which once made the output invariant to a transposed wk_b. Random
    // rows make the scores, and hence the output, genuinely depend on the absorbed query.
    let mut rng = rngr::XorShift32::new(0x1234_5678);
    let mut ki = Vec::with_capacity(cap_rows * key_len);
    for _ in 0..cap_rows * key_len {
        ki.push(((rng.next_u32() % 1999) as f32 - 999.0) / 1024.0);
    }
    let bq = upf32(&be, &qi);
    let bwk = upf32(&be, &wk);
    let bwv = upf32(&be, &wv);
    // k_cache: allocate a REAL cache buffer and write it via rec.copy (the same f16 WriteKv
    // path the seam uses) INSIDE the same recorder as the mla — reproducing the real graph's
    // store→read hazard sequence.
    let s = kv_lora * qk_nope;
    let bk = be
        .alloc(cap_rows * key_len * 2, BufferUsage::KvCache)
        .unwrap();
    let ksrc = upf16(&be, &ki);
    let bo = be
        .alloc(rows * nh * vhd * 4, BufferUsage::Readback)
        .unwrap();
    let rec = be.recorder().unwrap();
    rec.copy(ksrc.as_ref(), 0, bk.as_ref(), 0, cap_rows * key_len * 2);
    rec.mla(
        bq.as_ref(),
        bk.as_ref(),
        bwk.as_ref(),
        bwv.as_ref(),
        bo.as_ref(),
        rows as u32,
        kv_len as u32, // two DIFFERENT keys so the absorbed-query scores matter (kv_len=1 makes
        // softmax trivial and would hide a transposed wk_b)
        nh as u32,
        q_head_dim as u32,
        kv_lora as u32,
        qk_nope as u32,
        qk_rope as u32,
        vhd as u32,
        scale,
        1, // pos — causal: attends keys 0..=1
        0, // mask_type: causal
        0, // window
        theta,
        &*be.rope_freq_table(theta, qk_rope).unwrap(),
        cap_rows as u32, // cache_cap_rows — ring capacity > kv_len
        0,               // canvas_lo — unused by the causal mask
        None,            // freq_factors — no YaRN divisors in the reference test
        None,            // key_bias — deepseek2 attends every causally-eligible key
    );
    rec.finish().unwrap();
    let mut bytes = vec![0u8; rows * nh * vhd * 4];
    be.download(bo.as_ref(), &mut bytes).unwrap();
    let got: &[f32] = bytemuck::cast_slice(&bytes);
    // CPU reference: absorb → rope → SDPA → wv_b (see seam_op_parity.rs mla_parity).
    let mut want = vec![0f32; rows * nh * vhd];
    for t in 0..rows {
        let abs_pos = 1u32; // pos = 1
        for h in 0..nh {
            let q_off = (t * nh + h) * q_head_dim;
            let mut q_full = vec![0f32; key_len];
            for j in 0..kv_lora {
                let mut acc = 0.0f32;
                for i in 0..qk_nope {
                    acc += wk[h * s + i + j * qk_nope] * qi[q_off + i];
                }
                q_full[j] = acc;
            }
            for p in 0..qk_rope / 2 {
                let ang = abs_pos as f32 * theta.powf(-2.0 * p as f32 / qk_rope as f32);
                let (i0, i1) = (2 * p, 2 * p + 1);
                let (a, b) = (qi[q_off + qk_nope + i0], qi[q_off + qk_nope + i1]);
                q_full[kv_lora + i0] = a * ang.cos() - b * ang.sin();
                q_full[kv_lora + i1] = a * ang.sin() + b * ang.cos();
            }
            let mut vacc = vec![0f32; kv_lora];
            let mut sumw = 0.0f32;
            // Two-pass with the true lmax (max over attended keys) for exact parity.
            let lo = 0usize;
            let hi = (abs_pos as usize + 1).min(kv_len);
            let mut lmax = f32::NEG_INFINITY;
            let mut scores = Vec::new();
            for j in lo..hi {
                let mut d = 0.0f32;
                for di in 0..key_len {
                    d += q_full[di] * ki[j * key_len + di];
                }
                d *= scale;
                lmax = lmax.max(d);
                scores.push(d);
            }
            for (jj, &d) in scores.iter().enumerate() {
                let p = (d - lmax).exp();
                sumw += p;
                for di in 0..kv_lora {
                    vacc[di] += p * ki[(lo + jj) * key_len + di];
                }
            }
            let inv = 1.0 / sumw.max(1e-20);
            for d in 0..vhd {
                let mut acc = 0.0f32;
                for i in 0..kv_lora {
                    acc += vacc[i] * inv * wv[h * kv_lora * vhd + i + d * kv_lora];
                }
                want[t * nh * vhd + h * vhd + d] = acc;
            }
        }
    }
    let err = got
        .iter()
        .zip(&want)
        .map(|(a, b)| (a - b).abs())
        .fold(0f32, infr_testkit::nan_max);
    let tier = if sg { "mla_sg" } else { "mla" };
    println!("mla vulkan {tier} max_err={err:e}");
    assert!(err < 1e-4, "MLA vulkan {tier} diverges: max_err={err:e}");
}

/// One `mla_ring_and_mask_matches_cpu_reference` case.
struct MlaCase {
    name: &'static str,
    rows: usize,
    pos: u32,
    kv_len: usize,
    /// Ring row capacity. `cap < kv_len` is a genuinely WRAPPED cache, so `mla.comp`'s
    /// `(lo + jj) % cap` has to fold rather than being the identity it is at `cap >= kv_len`.
    cap: usize,
    /// 0 = causal, 1 = sliding window, 2 = canvas (see `mla.comp`'s `pc.mask_type`).
    mask_type: u32,
    window: u32,
    /// `AttnMask::Canvas { lo }`'s lower bound — read on `mask_type == 2` only.
    canvas_lo: u32,
}

/// `mla.comp` over the axes `mla_matches_cpu_reference` never moves: a WRAPPED ring cache
/// (`cache_cap_rows < kv_len`), `mask_type` 1 (sliding window) and 2 (canvas), and a `pos`
/// past the first — the gap recorded as `docs/backlog.md` B46's second bullet.
///
/// The cache is filled by an explicit ring WRITER (absolute position `j` → row `j % cap`,
/// ascending), and the reference below reads keys by ABSOLUTE POSITION, never computing a row
/// index. Kernel and reference therefore agree only if the kernel's `(lo + jj) % cap` resolves
/// to the row the writer used — which is what makes the wrapped cases informative rather than
/// a restatement of the shader's own expression.
///
/// Dims are tiny (and mirror `infr-llama`'s `mla_mask_ring_parity` case for case) so a failure
/// is hand-checkable; `mla_matches_cpu_reference` above keeps the DeepSeek-sized dispatch that
/// guards the shared-memory/lane layout.
///
/// Run against BOTH tiers, for the reason `mla_matches_cpu_reference` gives.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn mla_ring_and_mask_matches_cpu_reference() {
    for sg in [true, false] {
        mla_ring_and_mask_matches_cpu_reference_at(sg);
    }
}

fn mla_ring_and_mask_matches_cpu_reference_at(sg: bool) {
    let be = be_with(|c| {
        c.tune
            .pin("mla.sg_enabled", if sg { "true" } else { "false" })
    });
    // key_len = kv_lora + qk_rope must be EVEN: `kread` addresses the f16 cache as u32-packed
    // PAIRS, so an odd row width would put a row's last element in a half-word past the end of
    // the allocation.
    let (nh, kv_lora, qk_nope, qk_rope, vhd) = (2usize, 4usize, 2usize, 2usize, 2usize);
    let key_len = kv_lora + qk_rope; // 6
    let q_head_dim = qk_nope + qk_rope; // 4
    let scale = 1.0 / (q_head_dim as f32).sqrt();
    let theta = 10000.0f32;
    // One-hot wk_b/wv_b in the READ convention the shader uses (`i` / `a` the FAST dim).
    let mut wk: Vec<f32> = vec![0f32; nh * kv_lora * qk_nope];
    let mut wv: Vec<f32> = vec![0f32; nh * kv_lora * vhd];
    for h in 0..nh {
        for i in 0..qk_nope {
            wk[h * kv_lora * qk_nope + i + ((h + i) % kv_lora) * qk_nope] = 1.0;
        }
        for o in 0..vhd {
            wv[h * kv_lora * vhd + (h + o) % kv_lora + o * kv_lora] = 1.0;
        }
    }
    // One distinct key per absolute position. Values are 1/16ths, so the f16 cache round-trip
    // is EXACT and the tolerance is measuring the kernel, not the cast. They are also all
    // O(1), which keeps the softmax SOFT — under the near-one-hot softmax that large values
    // give, the output is just the winning key's V and adding or dropping a LOSING key (what
    // an off-by-one in `lo`/`hi` does) would leave the output unchanged.
    let key_at = |j: usize| -> Vec<f32> {
        (0..key_len)
            .map(|d| ((j * 7 + d * 3) % 13) as f32 / 16.0 + 0.125)
            .collect()
    };
    let q_at = |i: usize| ((i * 5 + 3) % 11) as f32 / 8.0 - 0.5;
    // Which ABSOLUTE positions a query at `abs` may attend to — stated from what each mask
    // MEANS, not from the shader's expression for it.
    let attends = |c: &MlaCase, abs: usize| {
        match c.mask_type {
            // Every earlier position plus its own.
            0 => 0..(abs + 1).min(c.kv_len),
            // The `window` most recent positions, its own included.
            1 => (abs + 1).saturating_sub(c.window as usize)..(abs + 1).min(c.kv_len),
            // One fixed span for EVERY row — `abs` is not consulted at all.
            _ => c.canvas_lo as usize..c.kv_len,
        }
    };

    let cases = [
        MlaCase {
            name: "causal pos=0, no wrap",
            rows: 2,
            pos: 0,
            kv_len: 2,
            cap: 2,
            mask_type: 0,
            window: 0,
            canvas_lo: 0,
        },
        MlaCase {
            name: "causal pos=3, no wrap",
            rows: 2,
            pos: 3,
            kv_len: 5,
            cap: 8,
            mask_type: 0,
            window: 0,
            canvas_lo: 0,
        },
        MlaCase {
            name: "sliding window w=3, pos=3, no wrap",
            rows: 2,
            pos: 3,
            kv_len: 5,
            cap: 8,
            mask_type: 1,
            window: 3,
            canvas_lo: 0,
        },
        // cap=5 over 14 positions is two full laps plus four rows, and the abs=12 row attends
        // 9..13 → rows 4,0,1,2: `lo` and `hi-1` land on OPPOSITE sides of the wrap boundary,
        // which a single lap starting at row 0 would not have caught.
        MlaCase {
            name: "sliding window w=4, wrapped ring (lo/hi straddle)",
            rows: 2,
            pos: 12,
            kv_len: 14,
            cap: 5,
            mask_type: 1,
            window: 4,
            canvas_lo: 0,
        },
        MlaCase {
            name: "sliding window w=cap=5, wrapped ring",
            rows: 1,
            pos: 13,
            kv_len: 14,
            cap: 5,
            mask_type: 1,
            window: 5,
            canvas_lo: 0,
        },
        MlaCase {
            name: "canvas lo=0, pos=3",
            rows: 2,
            pos: 3,
            kv_len: 5,
            cap: 8,
            mask_type: 2,
            window: 0,
            canvas_lo: 0,
        },
        // Canvas ignores `abs` entirely: both rows attend 2..5 even though their causal bounds
        // differ, and `pos` still moves the internal q_pe rope. `lo = 0` cannot see the
        // `pc.canvas_lo` field at all — the hardcoded `lo = 0u` this replaces passed that case.
        MlaCase {
            name: "canvas lo=2, pos=3",
            rows: 2,
            pos: 3,
            kv_len: 5,
            cap: 8,
            mask_type: 2,
            window: 0,
            canvas_lo: 2,
        },
        // A bounded canvas span over a WRAPPED ring: 9..14 is five positions in a cap=5 ring,
        // rows 4,0,1,2,3 — `lo` and `hi-1` on opposite sides of the wrap boundary. This is the
        // only span shape well defined over a wrap (B46: a causal query would attend rows the
        // ring has already overwritten).
        MlaCase {
            name: "canvas lo=9, wrapped ring (straddles)",
            rows: 1,
            pos: 13,
            kv_len: 14,
            cap: 5,
            mask_type: 2,
            window: 0,
            canvas_lo: 9,
        },
    ];

    for c in cases {
        // Ring writer: absolute position j lands in row j % cap, ascending.
        let keys: Vec<Vec<f32>> = (0..c.kv_len).map(key_at).collect();
        let mut cache = vec![0f32; c.cap * key_len];
        for (j, k) in keys.iter().enumerate() {
            cache[(j % c.cap) * key_len..][..key_len].copy_from_slice(k);
        }
        // A ring holds only the last `cap` positions. If an attended position's row was reused
        // by a LATER one, the cache no longer holds the key the reference expects and the case
        // is asking a question with no answer — catch that here, not as a mystery max_err.
        for ti in 0..c.rows {
            let abs = c.pos as usize + ti;
            for j in attends(&c, abs) {
                let last = (0..c.kv_len)
                    .rfind(|p| p % c.cap == j % c.cap)
                    .expect("attended position is inside 0..kv_len");
                assert_eq!(
                    last, j,
                    "{}: attended position {j} was overwritten by {last} in the ring — the \
                     case attends a wider span than cap={} holds",
                    c.name, c.cap
                );
            }
        }
        let qi: Vec<f32> = (0..c.rows * nh * q_head_dim).map(q_at).collect();

        let bq = upf32(&be, &qi);
        let bwk = upf32(&be, &wk);
        let bwv = upf32(&be, &wv);
        let ksrc = upf16(&be, &cache);
        let bk = be.alloc(c.cap * key_len * 2, BufferUsage::KvCache).unwrap();
        let bo = be
            .alloc(c.rows * nh * vhd * 4, BufferUsage::Readback)
            .unwrap();
        let rec = be.recorder().unwrap();
        // Write the cache through `rec.copy` inside the SAME recorder as the mla, reproducing
        // the real graph's store→read hazard sequence (as `mla_matches_cpu_reference` does).
        rec.copy(ksrc.as_ref(), 0, bk.as_ref(), 0, c.cap * key_len * 2);
        rec.mla(
            bq.as_ref(),
            bk.as_ref(),
            bwk.as_ref(),
            bwv.as_ref(),
            bo.as_ref(),
            c.rows as u32,
            c.kv_len as u32,
            nh as u32,
            q_head_dim as u32,
            kv_lora as u32,
            qk_nope as u32,
            qk_rope as u32,
            vhd as u32,
            scale,
            c.pos,
            c.mask_type,
            c.window,
            theta,
            &*be.rope_freq_table(theta, qk_rope).unwrap(),
            c.cap as u32,
            c.canvas_lo,
            None,
            None,
        );
        rec.finish().unwrap();
        let mut bytes = vec![0u8; c.rows * nh * vhd * 4];
        be.download(bo.as_ref(), &mut bytes).unwrap();
        let got: &[f32] = bytemuck::cast_slice(&bytes);

        // CPU reference: absorb → rope → SDPA over the attended ABSOLUTE positions → wv_b.
        let mut want = vec![0f32; c.rows * nh * vhd];
        for ti in 0..c.rows {
            let abs = c.pos as usize + ti;
            for h in 0..nh {
                let q_off = (ti * nh + h) * q_head_dim;
                let mut q_full = vec![0f32; key_len];
                for (j, qf) in q_full.iter_mut().enumerate().take(kv_lora) {
                    let mut acc = 0.0f32;
                    for i in 0..qk_nope {
                        acc += wk[h * kv_lora * qk_nope + i + j * qk_nope] * qi[q_off + i];
                    }
                    *qf = acc;
                }
                for p in 0..qk_rope / 2 {
                    let ang = abs as f32 * theta.powf(-2.0 * p as f32 / qk_rope as f32);
                    let (i0, i1) = (2 * p, 2 * p + 1);
                    let (a, b) = (qi[q_off + qk_nope + i0], qi[q_off + qk_nope + i1]);
                    q_full[kv_lora + i0] = a * ang.cos() - b * ang.sin();
                    q_full[kv_lora + i1] = a * ang.sin() + b * ang.cos();
                }
                let span = attends(&c, abs);
                let sc: Vec<f32> = span
                    .clone()
                    .map(|j| keys[j].iter().zip(&q_full).map(|(k, q)| k * q).sum::<f32>() * scale)
                    .collect();
                let lmax = sc.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let mut vacc = vec![0f32; kv_lora];
                let mut sumw = 0.0f32;
                for (j, &d) in span.zip(&sc) {
                    let p = (d - lmax).exp();
                    sumw += p;
                    for (di, v) in vacc.iter_mut().enumerate() {
                        *v += p * keys[j][di];
                    }
                }
                let inv = 1.0 / sumw.max(1e-20);
                for d in 0..vhd {
                    let mut acc = 0.0f32;
                    for i in 0..kv_lora {
                        acc += vacc[i] * inv * wv[h * kv_lora * vhd + i + d * kv_lora];
                    }
                    want[(ti * nh + h) * vhd + d] = acc;
                }
            }
        }
        let err = got
            .iter()
            .zip(&want)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, infr_testkit::nan_max);
        let tier = if sg { "mla_sg" } else { "mla" };
        println!(
            "mla vulkan {tier} {}: max_err={err:e}\n  got ={got:?}\n  want={want:?}",
            c.name
        );
        assert!(
            err < 1e-4,
            "MLA vulkan {tier} {} diverges: max_err={err:e}",
            c.name
        );
    }
}

#[test]
fn gemm_warp_tile_choice_respects_tuning() {
    use crate::tuning::tests::{fixture_tuning, fixture_tuning_env};
    let def = fixture_tuning("unknown");

    // Defaults reproduce prior hardcoded thresholds (bm32 <= 24, bm16 <= 16, wide_tile = false).
    assert_eq!(gemm_warp_tile_choice(&def, 16, 4096), (false, true, true));
    assert_eq!(gemm_warp_tile_choice(&def, 24, 4096), (false, true, false));
    assert_eq!(gemm_warp_tile_choice(&def, 25, 4096), (false, false, false));
    assert_eq!(
        gemm_warp_tile_choice(&def, 512, 4096),
        (false, false, false)
    );
    assert!(gemm_warp_use_wide_off(&def, 512, 4096)); // wide_grid = 8 * 16 = 128
    assert!(!gemm_warp_use_wide_off(&def, 512, 2048)); // wide_grid = 8 * 8 = 64

    // Tuning overrides for bm32_max_m / bm16_max_m (0 disables each tier).
    let no_bm16 = fixture_tuning_env("unknown", &[("INFR_TUNE", "gemm_warp.bm16_max_m=0")]);
    assert_eq!(
        gemm_warp_tile_choice(&no_bm16, 8, 4096),
        (false, true, false)
    );
    let no_bm32 = fixture_tuning_env("unknown", &[("INFR_TUNE", "gemm_warp.bm32_max_m=0")]);
    assert_eq!(
        gemm_warp_tile_choice(&no_bm32, 8, 4096),
        (false, false, false)
    );

    // Tuning overrides for wide_tile and wide_min_grid.
    let wide_on = fixture_tuning_env(
        "unknown",
        &[(
            "INFR_TUNE",
            "gemm_warp.wide_tile=true,gemm_warp.wide_min_grid=64",
        )],
    );
    assert_eq!(
        gemm_warp_tile_choice(&wide_on, 512, 2048),
        (true, false, false)
    );
    assert!(gemm_warp_use_wide_off(&wide_on, 512, 2048));
    assert!(!gemm_warp_use_wide_off(&wide_on, 256, 2048)); // wide_grid = 4 * 8 = 32
    let wide = fixture_tuning_env("unknown", &[("INFR_TUNE", "gemm_warp.wide_tile=true")]);
    assert_eq!(
        gemm_warp_tile_choice(&wide, 512, 4096),
        (true, false, false)
    );
}

#[test]
fn moe_mmq_tile_choice_respects_tuning_overrides() {
    use crate::tuning::tests::{fixture_tuning, fixture_tuning_env};
    use infr_core::DType::{Q4K, Q8_0};
    let def = fixture_tuning("unknown");

    // Defaults: avg_rows <= 24 selects BM=32; small_tile takes wide_bn unconditionally on
    // Q4_K/Q6_K; BM=64 takes wide_bn iff k <= 1024.
    assert_eq!(
        moe_mmq_tile_choice(&def, Q4K, 24, 2048, 256, 8, 8),
        (true, true)
    );
    assert_eq!(
        moe_mmq_tile_choice(&def, Q4K, 25, 2048, 256, 8, 8),
        (false, false)
    );
    assert_eq!(
        moe_mmq_tile_choice(&def, Q4K, 25, 1024, 256, 8, 8),
        (false, true)
    );
    assert_eq!(
        moe_mmq_tile_choice(&def, Q8_0, 24, 1024, 256, 8, 8),
        (true, false)
    );

    // Disabling wide_bn_small_tile keeps BM=32 on BN=64 even at shallow k.
    let no_small_wide = fixture_tuning_env(
        "unknown",
        &[("INFR_TUNE", "moe_mmq.wide_bn_small_tile=false")],
    );
    assert_eq!(
        moe_mmq_tile_choice(&no_small_wide, Q4K, 24, 512, 256, 8, 8),
        (true, false)
    );
    assert_eq!(
        moe_mmq_tile_choice(&no_small_wide, Q4K, 25, 512, 256, 8, 8),
        (false, true)
    );

    // Raising wide_bn_max_k and disabling bm32 (0 disables even when avg_rows == 0).
    let tuned = fixture_tuning_env(
        "unknown",
        &[(
            "INFR_TUNE",
            "moe_mmq.bm32_max_avg_rows=0,moe_mmq.wide_bn_max_k=2048",
        )],
    );
    assert_eq!(
        moe_mmq_tile_choice(&tuned, Q4K, 1, 2048, 256, 64, 2),
        (false, true)
    );
    assert_eq!(
        moe_mmq_tile_choice(&tuned, Q4K, 1, 2049, 256, 64, 2),
        (false, false)
    );
}
