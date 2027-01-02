//! Which prefill attention takes the 8x8x16 cooperative-matrix kernel (`attn_flash.cm8`).

use super::*;

/// Tuning parameters and the values they are pinned to.
type Pins<'a> = &'a [(&'a str, &'a str)];

/// One prefill `Op::Attention` of `hd`-wide heads under `mask`, 100 rows behind 300 keys, with an
/// attention sink a head or none; its output.
fn run_prefill(be_: &VulkanBackend, hd: usize, mask: AttnMask, sinks: bool) -> Vec<f32> {
    let (rows, kv, nh, nkv) = (100usize, 300usize, 8usize, 2usize);
    let half = |n: usize| -> Vec<u8> {
        (0..n)
            .flat_map(|i| half::f16::from_f32(((i % 29) as f32 - 14.0) * 0.05).to_le_bytes())
            .collect()
    };
    let mut g = Graph::new();
    let q = g.input(TensorDesc::new(vec![rows, nh * hd], DType::F16));
    let k_cache = g.input(TensorDesc::new(vec![kv, nkv * hd], DType::F16));
    let v_cache = g.input(TensorDesc::new(vec![kv, nkv * hd], DType::F16));
    let sink = sinks.then(|| g.input(TensorDesc::new(vec![nh], DType::F32)));
    let dst = g.output(TensorDesc::new(vec![rows, nh * hd], DType::F32));
    g.push(Op::Attention {
        q,
        k_cache,
        v_cache,
        dst,
        rows: rows as u32,
        kv_len: kv as u32,
        n_head: nh as u32,
        n_kv: nkv as u32,
        head_dim: hd as u32,
        scale: 1.0 / (hd as f32).sqrt(),
        mask,
        pos: (kv - rows) as u32,
        sinks: sink,
        key_bias: None,
        comp: None,
    });
    let mut bound = vec![
        (q, half(rows * nh * hd)),
        (k_cache, half(kv * nkv * hd)),
        (v_cache, half(kv * nkv * hd)),
    ];
    if let Some(sink) = sink {
        bound.push((sink, bytemuck::cast_slice(&vec![0.5f32; nh]).to_vec()));
    }
    let out = infr_testkit::run_graph(be_, &g, &bound, dst, rows * nh * hd);
    assert!(out.iter().all(|x| x.is_finite()), "hd {hd}");
    out
}

/// The attention kernels an op of `hd`-wide heads under `mask`, with sinks or without, builds on a
/// backend with `tune` pinned and cooperative matrices on or masked off, and whether the device has
/// the 8x8x16 tile for it; `None` without a GPU.
fn attention_kernels(
    tune: Pins<'_>,
    coopmat: bool,
    hd: usize,
    mask: AttnMask,
    sinks: bool,
) -> Option<(Vec<&'static str>, bool)> {
    let mut cfg = crate::test_config();
    cfg.kernels.vulkan.coopmat = coopmat;
    for &(k, v) in tune {
        cfg.kernels.vulkan.tune.pin(k, v);
    }
    let be_ = infr_testkit::gpu_or_skip_noted(VulkanBackend::new_with(std::sync::Arc::new(cfg)))?;
    run_prefill(&be_, hd, mask, sinks);
    // Device init turns the parameter off where the tile or its pin is missing.
    let tile = be_.tuning().flash_cm8;
    assert!(
        !tile || be_.attn_cm8_ready(),
        "the device has the 8x8x16 tile and its layout probe refused it"
    );
    Some((be_.built_kernel_names(), tile))
}

/// `attn_flash.cm8` hands head dims 128 and 256 to `attn_flash_cm8`, and nothing else moves: with
/// it off, with cooperative matrices masked, at another head dim, with attention sinks (it has no
/// term for them) or under a bidirectional mask (it would read it as causal), `attn_nc_fa` runs.
/// `gemm.float_cm8` changes neither.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn attn_flash_cm8_dispatches_only_where_it_is_asked_and_verified() {
    const NAME: &str = "attn_flash_cm8_dispatches_only_where_it_is_asked_and_verified";
    let on = [("attn_flash.cm8", "true")];
    let Some((_, tile)) = attention_kernels(&on, true, 128, AttnMask::Causal, false) else {
        return;
    };
    if !tile {
        infr_testkit::not_exercised(NAME, "no usable 8x8x16 f16 cooperative matrix");
        return;
    }
    let (causal, both) = (AttnMask::Causal, AttnMask::BidirectionalSwa(64));
    // Pinned, since the table turns the parameter on for some devices.
    let off = [("attn_flash.cm8", "false")];
    // `gemm.float_cm8` selects the same tile, for GEMMs alone.
    let (float_on, float_only) = (
        [on[0], ("gemm.float_cm8", "true")],
        [off[0], ("gemm.float_cm8", "true")],
    );
    let cases: [(Pins, bool, usize, AttnMask, bool, bool); 14] = [
        (&on, true, 128, causal, false, true),
        (&on, true, 256, causal, false, true),
        (&on, true, 128, causal, true, false),
        (&on, true, 256, causal, true, false),
        (&on, true, 128, both, false, false),
        (&on, true, 256, both, false, false),
        (&on, true, 64, causal, false, false),
        (&on, false, 128, causal, false, false),
        (&off, true, 128, causal, false, false),
        (&off, true, 256, causal, false, false),
        (&float_on, true, 128, causal, false, true),
        (&float_on, true, 256, causal, false, true),
        (&float_only, true, 128, causal, false, false),
        (&float_only, true, 256, causal, false, false),
    ];
    for (tune, coopmat, hd, mask, sinks, matrix) in cases {
        let (built, _) =
            attention_kernels(tune, coopmat, hd, mask, sinks).expect("the same device");
        let ran = |stem: &str| built.iter().any(|k| k.starts_with(stem));
        let what = format!("{tune:?} coopmat {coopmat} hd {hd} {mask:?} sinks {sinks}: {built:?}");
        assert_eq!(ran("attn_flash_cm8"), matrix, "{what}");
        assert_eq!(ran("attn_nc_fa"), !matrix, "{what}");
        assert_eq!(ran("attn_nc_fa_bidir"), mask == both, "{what}");
    }
}

/// A driver that lays the probe out right and still refuses one of the kernel's own pipelines keeps
/// that head dim on `attn_nc_fa`: the forward runs, the other head dim is not affected, and the
/// refused build is tried once, not once an op.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn a_refused_cm8_pipeline_leaves_the_prefill_on_attn_nc_fa() {
    const NAME: &str = "a_refused_cm8_pipeline_leaves_the_prefill_on_attn_nc_fa";
    let mut cfg = crate::test_config();
    cfg.kernels.vulkan.tune.pin("attn_flash.cm8", "true");
    let made = VulkanBackend::new_with(std::sync::Arc::new(cfg));
    let Some(be_) = infr_testkit::gpu_or_skip_noted(made) else {
        return;
    };
    if !be_.tuning().flash_cm8 {
        infr_testkit::not_exercised(NAME, "no usable 8x8x16 f16 cooperative matrix");
        return;
    }
    let (nh, nkv) = (8usize, 2usize);
    let gqa = crate::kernels::attn_gqa_heads(be_.tuning().attn_nc_fa_gqa_heads, nh, nkv);
    let (refused, ..) = crate::kernels::attn_flash_cm8_spv(128, gqa).expect("a build");
    crate::TEST_KERNEL_FAILED_BUILDS.with(|n| n.set(0));
    crate::TEST_KERNEL_FAIL.with(|k| k.set(Some(refused)));
    let takes = [128, 128, 256].map(|hd| be_.attn_cm8_takes(nh, nkv, hd));
    let outs = [128, 128, 256].map(|hd| run_prefill(&be_, hd, AttnMask::Causal, false));
    crate::TEST_KERNEL_FAIL.with(|k| k.set(None));
    let builds = crate::TEST_KERNEL_FAILED_BUILDS.with(std::cell::Cell::get);
    assert_eq!(takes, [false, false, true]);
    assert_eq!(builds, 1, "a refused build is tried once");
    assert!(outs.iter().flatten().all(|x| x.is_finite()));
    let built = be_.built_kernel_names();
    let ran = |stem: &str| built.iter().any(|k| k.starts_with(stem));
    assert!(
        ran("attn_nc_fa_hd128") && !ran("attn_flash_cm8_hd128"),
        "{built:?}"
    );
    assert!(
        ran("attn_flash_cm8_hd256") && !ran("attn_nc_fa_hd256"),
        "{built:?}"
    );
}
