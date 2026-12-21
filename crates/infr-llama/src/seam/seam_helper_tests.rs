use super::{
    cpu_repack_reserve, Config, DType, EngineConfig, Gguf, KvRowAlign, PagedMoeLayer,
    PlacementPins, PlacementScope,
};
use infr_core::backend::Backend;

// NB: `parse_device_spec`'s own cases moved to `infr_core::config::tests` with the function
// (this crate's duplicate of that grammar was deleted).

/// `device.ubatch` is TWO readers, and an unusable value must split them (see the
/// `ubatch_specified` decision recorded on [`super::ubatch_rows`]): `-u 0` / a typo yields no
/// chunk height yet still counts as "the user pinned one", which is what disables the dense
/// placement sweeps. Collapsing them onto `Option::is_some` would silently re-enable the sweep.
#[test]
fn ubatch_value_and_presence_are_separate_readers() {
    // Own scope: the fallback pins are process-global, and this test asserts the UNPINNED
    // default. (That this is even possible per-scope is the point of `PlacementPins`.)
    let _scope = PlacementScope::enter(std::sync::Arc::new(PlacementPins::default()));
    let unset = EngineConfig::default();
    assert!(!super::user_pinned_ubatch(&unset));
    assert_eq!(
        super::ubatch_rows(&unset),
        1024,
        "no pin, no iGPU: the 1024 default"
    );

    let pinned = EngineConfig {
        device: infr_core::config::DeviceCfg {
            ubatch: Some(512),
            ubatch_specified: true,
            ..Default::default()
        },
        ..Default::default()
    };
    assert!(super::user_pinned_ubatch(&pinned));
    assert_eq!(super::ubatch_rows(&pinned), 512);

    // `-u 0` / `INFR_UBATCH=abc`: specified, but no usable height.
    let adaptive = EngineConfig {
        device: infr_core::config::DeviceCfg {
            ubatch: Some(0),
            ubatch_specified: true,
            ..Default::default()
        },
        ..Default::default()
    };
    assert!(
        super::user_pinned_ubatch(&adaptive),
        "an unusable value is still a pin — the sweep must stay off"
    );
    assert_eq!(
        super::ubatch_rows(&adaptive),
        1024,
        "…and the height falls back"
    );
}

/// An MoE model whose expert widths the batched expert GEMMs cannot cover runs its prefill on
/// the small-m expert path, so its chunk is capped at
/// [`infr_core::tensor::MOE_SMALL_M_CHUNK_CAP`]: the default, a placement pin and an explicit
/// `INFR_UBATCH` alike, and through every candidate height the fit sweeps price. An aligned
/// model, fused or split, keeps the default on a backend with the packed int8 dot, and is
/// capped on one without it, which takes the small-m path for every chunk.
#[test]
fn a_width_failing_moe_model_gets_the_capped_chunk() {
    use infr_core::tensor::{MOE_EXPERT_GEMM_TILE_N, MOE_SMALL_M_CHUNK_CAP};
    let moe = |n_ff_exp| crate::MoeConfig {
        n_expert: 16,
        n_used: 2,
        n_ff_exp,
        scale: 1.0,
        gating: infr_core::graph::MoeGating::Softmax,
        norm_w: true,
        weight_before: false,
        n_expert_groups: 0,
        n_expert_groups_used: 0,
    };
    let tile = MOE_EXPERT_GEMM_TILE_N;
    let model = |n_embd, n_ff_exp, fused| Config {
        n_layer: 1,
        n_embd,
        moe: Some(moe(n_ff_exp)),
        gemma4_moe: fused,
        ..Default::default()
    };
    let aligned = [
        model(tile, tile, false),
        model(2 * tile, 3 * tile, false),
        // Fused gate|up is one GEMM of twice `n_ff_exp`: half a tile each fills it.
        model(tile, tile / 2, true),
    ];
    let failing = [
        model(tile, tile / 2, false),
        model(tile, 3 * tile / 2, false),
        model(3 * tile / 2, tile, false),
        model(3 * tile / 2, tile / 2, true),
    ];
    let dense = Config {
        n_layer: 1,
        n_embd: tile / 2,
        ..Default::default()
    };
    let unset = EngineConfig::default();
    let explicit = EngineConfig {
        device: infr_core::config::DeviceCfg {
            ubatch: Some(512),
            ubatch_specified: true,
            ..Default::default()
        },
        ..Default::default()
    };
    // A backend with the packed int8 dot, so only the widths decide; the class is the default's.
    let dot = infr_core::backend::Capabilities {
        i8_dot: true,
        ..Default::default()
    };
    let default_rows = {
        let _scope = PlacementScope::enter(std::sync::Arc::new(PlacementPins::default()));
        super::ubatch_rows(&unset)
    };
    assert!(
        default_rows > MOE_SMALL_M_CHUNK_CAP,
        "the default chunk is already under the cap, so this checks nothing"
    );
    for cfg in aligned.iter().chain([&dense]) {
        assert_eq!(
            super::moe_small_m_chunk_cap(cfg, true),
            None,
            "{:?}",
            cfg.moe
        );
        let pins = PlacementPins::for_model(&dot, cfg, true);
        let _scope = PlacementScope::enter(std::sync::Arc::new(pins));
        assert_eq!(super::ubatch_rows(&unset), default_rows, "{:?}", cfg.moe);
        assert_eq!(super::ubatch_rows(&explicit), 512, "{:?}", cfg.moe);
    }
    for cfg in &failing {
        assert_eq!(
            super::moe_small_m_chunk_cap(cfg, true),
            Some(MOE_SMALL_M_CHUNK_CAP),
            "{:?}",
            cfg.moe
        );
        let pins = PlacementPins::for_model(&dot, cfg, true);
        let _scope = PlacementScope::enter(std::sync::Arc::new(pins));
        assert_eq!(super::ubatch_rows(&unset), MOE_SMALL_M_CHUNK_CAP);
        assert_eq!(super::ubatch_rows(&explicit), MOE_SMALL_M_CHUNK_CAP);
        super::pin_ubatch(256);
        assert_eq!(super::ubatch_rows(&unset), MOE_SMALL_M_CHUNK_CAP);
        assert!(
            super::ubatch_candidates(&unset)
                .iter()
                .all(|&c| c <= MOE_SMALL_M_CHUNK_CAP),
            "a fit sweep would price a chunk past the cap"
        );
    }
    // Without the packed int8 dot the batched expert GEMMs are out whatever the widths, so an
    // aligned MoE model is capped too; a dense model is not.
    let no_dot = infr_core::backend::Capabilities::default();
    assert!(!no_dot.i8_dot);
    for cfg in &aligned {
        assert_eq!(
            super::moe_small_m_chunk_cap(cfg, false),
            Some(MOE_SMALL_M_CHUNK_CAP),
            "{:?}",
            cfg.moe
        );
        let pins = PlacementPins::for_model(&no_dot, cfg, false);
        let _scope = PlacementScope::enter(std::sync::Arc::new(pins));
        assert_eq!(super::ubatch_rows(&unset), MOE_SMALL_M_CHUNK_CAP);
        assert_eq!(super::ubatch_rows(&explicit), MOE_SMALL_M_CHUNK_CAP);
    }
    assert_eq!(super::moe_small_m_chunk_cap(&dense, false), None);
    // The scope a one-shot Vulkan entry point enters for a model carries the cap too, over a
    // scope the caller made without it.
    let _outer = PlacementScope::enter(std::sync::Arc::new(PlacementPins::default()));
    let cpu = infr_cpu::CpuBackend::new();
    let inner = super::enter_model_scope(&cpu, &failing[0]);
    assert!(inner.is_none(), "an active scope is reused");
    assert_eq!(super::ubatch_rows(&unset), MOE_SMALL_M_CHUNK_CAP);
    // A backend with no tuning layer reports no `moe.int8_experts` switch, and the CPU has no
    // dot either, so its fact is off.
    assert_eq!(cpu.moe_experts_int8(), None);
    assert!(!super::moe_experts_run_int8(&cpu));
    // A backend with no tuning layer reads as the parameter's default, on; its own switch can
    // turn the fact off, and the dot still gates it.
    let no_tuning = RoomOnly::vulkan(1 << 30).with_i8_dot(true);
    assert_eq!(no_tuning.moe_experts_int8(), None);
    assert!(super::moe_experts_run_int8(&no_tuning));
    assert!(!super::moe_experts_run_int8(
        &RoomOnly::vulkan(1 << 30)
            .with_i8_dot(true)
            .with_moe_experts(Some(false))
    ));
    assert!(!super::moe_experts_run_int8(
        &RoomOnly::vulkan(1 << 30)
            .with_i8_dot(false)
            .with_moe_experts(Some(true))
    ));
}

/// `default_ubatch_rows` honors a backend-supplied `Capabilities::default_ubatch` on both
/// integrated and discrete devices, falls back identically when it is `None`, and still lets
/// an explicit `device.ubatch` override take precedence.
#[test]
fn default_ubatch_rows_honors_backend_override_and_fallback() {
    use infr_core::backend::Capabilities;
    let discrete_none = Capabilities::default();
    assert_eq!(super::default_ubatch_rows(&discrete_none), 1024);

    let igpu_none = Capabilities {
        integrated: true,
        compute_units: 2,
        ..Default::default()
    };
    assert_eq!(
        super::default_ubatch_rows(&igpu_none),
        infr_core::integrated_ubatch_rows(2)
    );

    let igpu_unknown_cu_none = Capabilities {
        integrated: true,
        compute_units: 0,
        ..Default::default()
    };
    assert_eq!(
        super::default_ubatch_rows(&igpu_unknown_cu_none),
        infr_core::integrated_ubatch_rows(0)
    );

    let igpu_tuned = Capabilities {
        integrated: true,
        compute_units: 0,
        default_ubatch: Some(256),
        ..Default::default()
    };
    assert_eq!(super::default_ubatch_rows(&igpu_tuned), 256);

    let discrete_tuned = Capabilities {
        integrated: false,
        compute_units: 96,
        default_ubatch: Some(512),
        ..Default::default()
    };
    assert_eq!(super::default_ubatch_rows(&discrete_tuned), 512);

    // `Some(0)` falls back identically to `None` rather than producing a 0-row chunk.
    let discrete_zero = Capabilities {
        default_ubatch: Some(0),
        ..Default::default()
    };
    assert_eq!(super::default_ubatch_rows(&discrete_zero), 1024);
    let igpu_zero = Capabilities {
        integrated: true,
        compute_units: 2,
        default_ubatch: Some(0),
        ..Default::default()
    };
    assert_eq!(super::default_ubatch_rows(&igpu_zero), 128);

    // PlacementPins picks up the backend override and filters the shrink ladder below it,
    // while explicit `device.ubatch` still wins.
    let _scope = PlacementScope::enter(std::sync::Arc::new(PlacementPins::for_caps(&igpu_tuned)));
    let unset = EngineConfig::default();
    assert_eq!(super::ubatch_rows(&unset), 256);
    assert_eq!(super::ubatch_candidates(&unset), vec![256, 128]);
    let mut pinned = EngineConfig::default();
    pinned.device.ubatch = Some(64);
    pinned.device.ubatch_specified = true;
    assert_eq!(super::ubatch_rows(&pinned), 64);
    assert_eq!(super::ubatch_candidates(&pinned), vec![64]);
}

/// Two backends of different classes in one process each get their own default prefill chunk:
/// the class comes from the pins made for each backend, not from whichever device the process
/// opened first. Interleaved, nested and on two threads at once, as a test
/// binary runs an integrated-GPU test beside a CPU one.
#[test]
fn each_backend_class_gets_its_own_default_chunk() {
    use infr_core::backend::{Backend, Capabilities};
    let integrated = Capabilities {
        integrated: true,
        compute_units: 2,
        ..Default::default()
    };
    let igpu = infr_core::integrated_ubatch_rows(integrated.compute_units);
    let cpu = infr_cpu::CpuBackend::new();
    // What a CPU run took when no Vulkan backend had published a device class.
    assert_eq!(super::default_ubatch_rows(&cpu.capabilities()), 1024);
    assert_ne!(
        igpu, 1024,
        "the two classes share a chunk, so this checks nothing"
    );
    let unset = EngineConfig::default();
    let chunk_for = |caps: &Capabilities| {
        let _scope = PlacementScope::enter(std::sync::Arc::new(PlacementPins::for_caps(caps)));
        super::ubatch_rows(&unset)
    };
    assert_eq!(chunk_for(&integrated), igpu);
    {
        let _cpu = super::enter_backend_scope(&cpu).expect("no scope was active");
        assert_eq!(
            super::ubatch_rows(&unset),
            1024,
            "the CPU took the integrated GPU's chunk"
        );
        assert_eq!(
            chunk_for(&integrated),
            igpu,
            "nested inside the CPU's scope"
        );
        assert_eq!(super::ubatch_rows(&unset), 1024, "after the nested scope");
    }
    let (ig, dc) = std::thread::scope(|s| {
        let ig = s.spawn(|| chunk_for(&integrated));
        let dc = s.spawn(|| chunk_for(&Capabilities::default()));
        (
            ig.join().expect("igpu thread"),
            dc.join().expect("cpu thread"),
        )
    });
    assert_eq!((ig, dc), (igpu, 1024), "on two threads at once");
}

/// The `*_specified` rule: an UNRECOGNIZED KV format name was still supplied while yielding no
/// dtype, so it is not ring-capable, where nothing supplied is.
#[test]
fn kv_specified_beats_a_parsed_dtype() {
    let swa = Config {
        n_layer: 2,
        n_kv: 1,
        head_dim: 128,
        swa_window: 128,
        ..Default::default()
    };
    let unset = EngineConfig::default();
    assert!(
        super::kv_ring_wanted(&swa, &unset),
        "nothing supplied ⇒ ring-capable"
    );

    // `INFR_KV_TYPE_K=nonsense`: specified, no dtype.
    let nonsense = EngineConfig {
        kv: infr_core::config::KvCfg {
            type_k: None,
            type_k_specified: true,
            ..Default::default()
        },
        ..Default::default()
    };
    assert!(
        !super::kv_ring_wanted(&swa, &nonsense),
        "an unparseable name still counts as an explicit choice"
    );
}

/// An `EngineConfig` with these KV sides named (`None` leaves a side unset).
fn kv_ec(k: Option<DType>, v: Option<DType>) -> EngineConfig {
    EngineConfig {
        kv: infr_core::config::KvCfg {
            type_k: k,
            type_k_specified: k.is_some(),
            type_v: v,
            type_v_specified: v.is_some(),
            ..Default::default()
        },
        ..Default::default()
    }
}

/// A one-format-per-layer dense model whose rows are `n_kv * head_dim` wide.
fn kv_geometry(n_kv: usize, head_dim: usize) -> Config {
    Config {
        n_layer: 2,
        n_embd: 256,
        n_head: 4,
        n_kv,
        head_dim,
        ..Default::default()
    }
}

/// Dense placement's residency check prices the KV pair the runner allocates: an explicit
/// side as the user set it, only an unset side falling to f16. A pinned `f32` pair
/// priced as f16 is placed against half the cache the runner then allocates; a pinned `q8_0`
/// pair priced as f16 is refused a tier it fits.
#[test]
fn dense_placement_prices_explicit_kv_formats() {
    let _scope = PlacementScope::enter(std::sync::Arc::new(PlacementPins::default()));
    let cfg = qwen3_14b();
    let vram = xtx(XTX_FREE);
    let (ctx, ub, align) = (32768usize, 256usize, super::KvAlign::NONE);
    let need =
        |k: DType, v: DType| super::dense_resident_need(&cfg, 0, ctx, false, ub, align, k, v);
    let fits = |ec: &EngineConfig, weights: u64| {
        super::dense_resident_fits(&cfg, ec, weights, &vram, ctx, ub, align)
    };

    // Weights that leave exactly an f16 cache's room.
    let f16_room = xtx_room() - need(DType::F16, DType::F16);
    assert!(fits(&EngineConfig::default(), f16_room), "unset: f16 fits");
    assert!(
        !fits(&kv_ec(Some(DType::F32), Some(DType::F32)), f16_room),
        "an f32 pair needs twice the f16 cache"
    );

    // Weights that leave exactly a q8_0 cache's room.
    let q8_room = xtx_room() - need(DType::Q8_0, DType::Q8_0);
    assert!(
        !fits(&EngineConfig::default(), q8_room),
        "unset: f16 does not fit"
    );
    assert!(
        fits(&kv_ec(Some(DType::Q8_0), Some(DType::Q8_0)), q8_room),
        "a q8_0 pair fits the room its own cache needs"
    );
    assert!(
        !fits(&kv_ec(Some(DType::Q8_0), None), q8_room),
        "V left unset stays f16, so the pair needs more than two q8_0 sides"
    );
}

/// A format the runner gates out is priced as the format the runner falls back to. Row
/// widths: 2 x 64 = 128 is whole 32-blocks but its 64-wide heads are not whole 128-element WHT
/// groups; 1 x 40 is neither; 2 x 128 is both.
#[test]
fn kv_fit_fmts_prices_a_gated_out_format_as_its_fallback() {
    let (no_turbo, no_blocks, aligned) =
        (kv_geometry(2, 64), kv_geometry(1, 40), kv_geometry(2, 128));
    let both = |dt| kv_ec(Some(dt), Some(dt));
    let fmts = |cfg: &Config, ec: &EngineConfig| super::kv_fit_fmts(cfg, ec);
    let f16 = (DType::F16, DType::F16);

    for turbo in [DType::Turbo2, DType::Turbo3, DType::Turbo4] {
        assert_eq!(
            fmts(&no_turbo, &both(turbo)),
            f16,
            "{turbo:?} on 64-wide heads"
        );
        assert_eq!(
            fmts(&aligned, &both(turbo)),
            (turbo, turbo),
            "{turbo:?} aligned"
        );
    }
    for blk in [DType::Q8_0, DType::Q4_0, DType::Q5_1, DType::Iq4Nl] {
        assert_eq!(fmts(&no_blocks, &both(blk)), f16, "{blk:?} on 40-wide rows");
        assert_eq!(fmts(&aligned, &both(blk)), (blk, blk), "{blk:?} aligned");
    }
    assert_eq!(
        super::kv_fit_fmts(&no_blocks, &EngineConfig::default()),
        f16,
        "and so is an unset config"
    );

    // In bytes, through the MoE budget: the gated-out turbo request reserves the f16 cache.
    let price = |ec: &EngineConfig| {
        super::moe_kv_estimate(&no_turbo, ec, 1000, false, 512, super::KvAlign::NONE)
    };
    assert_eq!(
        price(&both(DType::Turbo3)),
        price(&EngineConfig::default()),
        "turbo3 on 64-wide heads allocates, and so prices, f16"
    );
}

/// The placement estimate's formats are the runner's (`kv_session_fmts` on Vulkan, which the
/// runner calls) for every session the runner opens, across formats, alignments and
/// the MLA and V-follows-K architectures. Both sides call
/// the one resolver today, so this holds by construction; it is here to fail the day an
/// estimate stops going through it. That the runner calls it with its backend's name is
/// checked on a real run by the runner's `runner_allocates_the_kv_pair_the_fit_prices`.
#[test]
fn kv_fit_fmts_match_the_runner_resolution() {
    let mut dsv4 = kv_geometry(1, 128);
    dsv4.deepseek4 = true;
    let models = [
        kv_geometry(2, 128),
        kv_geometry(2, 64),
        kv_geometry(1, 40),
        deepseek_v2_lite_kv(),
        dsv4,
    ];
    let unparsed = EngineConfig {
        kv: infr_core::config::KvCfg {
            type_k_specified: true,
            ..Default::default()
        },
        ..Default::default()
    };
    let named = [
        None,
        Some(DType::F16),
        Some(DType::F32),
        Some(DType::Bf16),
        Some(DType::Q8_0),
        Some(DType::Q4_0),
        Some(DType::Turbo3),
    ];
    let mut ecs = vec![unparsed];
    for k in named {
        for v in named {
            ecs.push(kv_ec(k, v));
        }
    }
    let mut opened = 0;
    for cfg in &models {
        for ec in &ecs {
            if let Ok(runner) = super::kv_session_fmts(cfg, ec, "vulkan") {
                opened += 1;
                assert_eq!(
                    super::kv_fit_fmts(cfg, ec),
                    runner,
                    "{:?}/{:?} on {}x{}",
                    ec.kv.type_k,
                    ec.kv.type_v,
                    cfg.n_kv,
                    cfg.head_dim
                );
            }
        }
    }
    assert!(
        opened > ecs.len(),
        "the matrix opened sessions on several models"
    );
}

/// Metal's q8_0 and f32 attention reads both sides as one dtype, so a mixed pair with either
/// on one side falls to f16 on both; a matched pair, a mixed pair of prepass formats and the
/// same mixed pair on Vulkan or the CPU keep what was asked for.
#[test]
fn kv_ladder_couples_metal_mixed_native_pairs_to_f16() {
    let cfg = kv_geometry(2, 128);
    let ladder = |be: &str, k, v| super::kv_ladder_fmts(&cfg, &kv_ec(Some(k), Some(v)), be);
    let f16 = (DType::F16, DType::F16);
    for (k, v) in [
        (DType::Q8_0, DType::F16),
        (DType::F16, DType::Q8_0),
        (DType::F32, DType::F16),
        (DType::F16, DType::F32),
        (DType::Q8_0, DType::F32),
        (DType::Q8_0, DType::Q4_0),
        (DType::Turbo3, DType::F32),
    ] {
        assert_eq!(ladder("metal", k, v), f16, "metal {k:?}/{v:?}");
        for be in ["vulkan", "cpu"] {
            assert_eq!(ladder(be, k, v), (k, v), "{be} {k:?}/{v:?}");
        }
    }
    for (k, v) in [
        (DType::Q8_0, DType::Q8_0),
        (DType::F32, DType::F32),
        (DType::Q4_0, DType::F16),
        (DType::Turbo3, DType::Q5_1),
        (DType::Bf16, DType::F16),
    ] {
        assert_eq!(ladder("metal", k, v), (k, v), "metal {k:?}/{v:?}");
    }
}

/// The KV precision is never lowered on its own: an unset pair is f16 on every backend (the
/// old Vulkan-only auto-q8 default is gone), while a named q8_0 pair is q8_0 on every backend
/// that reads it.
#[test]
fn kv_ladder_never_picks_q8_for_an_unset_pair() {
    let cfg = kv_geometry(2, 128);
    let unset = EngineConfig::default();
    let q8 = kv_ec(Some(DType::Q8_0), Some(DType::Q8_0));
    for be in ["vulkan", "cpu", "metal"] {
        assert_eq!(
            super::kv_ladder_fmts(&cfg, &unset, be),
            (DType::F16, DType::F16),
            "{be}: unset"
        );
        assert_eq!(
            super::kv_ladder_fmts(&cfg, &q8, be),
            (DType::Q8_0, DType::Q8_0),
            "{be}: named q8_0"
        );
    }
}

/// The CPU arena budget holds back the cache the CPU runner allocates, an explicit f32 pair at
/// twice the f16 default and a gated-out format at its fallback.
#[test]
fn cpu_arena_prices_the_kv_formats_the_cpu_runner_allocates() {
    let cfg = kv_geometry(2, 128);
    let ctx = 1000;
    let bytes = |ec: &EngineConfig| super::cpu_kv_bytes(&cfg, ec, ctx);
    let f16 = bytes(&EngineConfig::default());
    let fmt_bytes =
        |k, v| super::kv_bytes_estimate_fmt(&cfg, ctx, false, 1, super::KvAlign::NONE, k, v);
    assert_eq!(f16, fmt_bytes(DType::F16, DType::F16));
    assert_eq!(bytes(&kv_ec(Some(DType::F32), Some(DType::F32))), 2 * f16);
    assert_eq!(
        bytes(&kv_ec(Some(DType::Q8_0), None)),
        fmt_bytes(DType::Q8_0, DType::F16)
    );
    let no_turbo = kv_geometry(2, 64);
    assert_eq!(
        super::cpu_kv_bytes(&no_turbo, &kv_ec(Some(DType::Turbo3), None), ctx),
        super::cpu_kv_bytes(&no_turbo, &EngineConfig::default(), ctx),
        "turbo3 on 64-wide heads allocates f16 on the CPU too"
    );
}

// ── MLA (deepseek2) KV geometry + dtype gate — docs/backlog.md B41/B42 ───────────────────

/// The KV-geometry fields of DeepSeek-V2-Lite-Chat, as `cpu_deepseek2_config` prints them off
/// the real GGUF (`n_layer=27 n_head=16 n_embd=2048 kv_lora_rank=512 qk_rope_dim=64
/// head_k_mla=128 v_head_dim=128`, and `n_kv == 1` which that test asserts). `head_dim` is
/// MLA's `key_length_mla` = `head_k_mla + qk_rope_dim`. Every other field stays at its default:
/// nothing below reads them.
///
/// `n_kv * head_dim` is 192 here and the real cached row is 576, which is exactly why the
/// open-coded product looked plausible at five call sites while being a third of the truth.
fn deepseek_v2_lite_kv() -> Config {
    Config {
        deepseek2: true,
        n_layer: 27,
        n_head: 16,
        n_kv: 1,
        head_dim: 192,
        n_embd: 2048,
        kv_lora_rank: 512,
        qk_rope_dim: 64,
        head_k_mla: 128,
        v_head_dim: 128,
        ..Default::default()
    }
}

/// The B41 defect in one assertion: an MLA layer's cached row is `kv_lora_rank + qk_rope_dim`
/// with NO V side, not `n_kv * head_dim` on both sides.
#[test]
fn kv_row_elems_mla_is_the_compressed_row_with_no_v_side() {
    let cfg = deepseek_v2_lite_kv();
    let (k, v) = super::kv_row_elems(&cfg, 0);
    assert_eq!(k, cfg.kv_lora_rank + cfg.qk_rope_dim, "MLA K row");
    assert_eq!(k, 576);
    assert_eq!(v, 0, "MLA has no V cache — V is a prefix view of the K row");
    assert_ne!(
        k,
        cfg.layer_n_kv(0) * cfg.layer_head_dim(0),
        "the open-coded product (1 x 192) is what three of the five sites used"
    );
    // Every non-MLA arch keeps the plain per-side product on both sides.
    let dense = qwen3_14b();
    assert_eq!(
        super::kv_row_elems(&dense, 0),
        (
            dense.layer_n_kv(0) * dense.layer_head_dim(0),
            dense.layer_n_kv(0) * dense.layer_head_dim(0)
        )
    );
    // The side an arch does not cache still gets a bindable placeholder, not a zero-size
    // allocation — and a real side is never rewritten.
    assert_eq!(super::kv_side_elems(v), super::KV_PLACEHOLDER_ELEMS);
    assert_eq!(super::kv_side_elems(k), k);
}

/// The VRAM estimate must price the row the runner ALLOCATES. Before B41 it priced
/// `2 x (n_kv x head_dim)` = 384 elements/token/layer against a reality of 576 K-only —
/// under-reserving by exactly 1.5x, with the context clamp and the resident-fit sweep computing
/// off that.
#[test]
fn the_cpu_repack_cache_is_priced_only_where_it_can_fill() {
    let t = |name: &str, dtype| infr_core::loader::TensorInfo {
        name: name.to_string(),
        shape: vec![1],
        dtype,
        offset: 0,
        nbytes: 1,
    };
    let ec = EngineConfig::default();
    let budget = (ec.kernels.cpu.repack_mb as u64) << 20;
    let fused = [t("blk.0.ffn_gate_up_exps.weight", DType::Q4K)];
    assert_eq!(cpu_repack_reserve(&ec, &fused, true), budget);
    assert_eq!(cpu_repack_reserve(&ec, &fused, false), 0, "no VNNI path");
    let split = [
        t("blk.0.ffn_gate_exps.weight", DType::Q4K),
        t("blk.0.ffn_up_exps.weight", DType::Q4K),
    ];
    assert_eq!(cpu_repack_reserve(&ec, &split, true), 0, "split banks");
    let q6 = [t("blk.0.ffn_gate_up_exps.weight", DType::Q6K)];
    assert_eq!(cpu_repack_reserve(&ec, &q6, true), 0, "not Q4_K");
    let mut small = EngineConfig::default();
    small.kernels.cpu.repack_mb = 7;
    assert_eq!(cpu_repack_reserve(&small, &fused, true), 7 << 20);
}

#[test]
fn kv_bytes_estimate_prices_the_mla_row_it_allocates() {
    let cfg = deepseek_v2_lite_kv();
    let ec = EngineConfig::default();
    let (ctx, ubatch) = (4096usize, super::ubatch_rows(&ec));
    let est = super::kv_bytes_estimate_fmt(
        &cfg,
        ctx,
        false,
        ubatch,
        super::KvAlign::NONE,
        DType::F16,
        DType::F16,
    );
    // Per layer: the context's rows of the compressed K row in f16, and the V placeholder.
    let k_side = ctx * (cfg.kv_lora_rank + cfg.qk_rope_dim) * 2;
    let want = (cfg.n_layer * (k_side + super::kv_side_bytes(DType::F16, 0))) as u64;
    assert_eq!(est, want);
    // The pre-fix pricing, spelled out: K+V at the head-dim product.
    let old = ctx * 2 * (cfg.n_kv * cfg.head_dim) * 2;
    assert_eq!(k_side, old * 3 / 2, "the estimate was 1.5x short");
}

/// deepseek4 stores its K=V row once (`build_attn_mha(q, k_all, k_all, …)`), so the footprint
/// is the K side alone and the V side is the bindable placeholder. Pinned at the V4-Flash
/// geometry (`deepseek-ai/DeepSeek-V4-Flash` `config.json`: 43 layers, head dim 512, MQA,
/// window 128) from hand-computed byte counts; a V side priced like K doubles every figure.
#[test]
fn kv_footprint_of_deepseek4_is_the_k_side_alone() {
    let cfg = Config {
        n_layer: 43,
        n_embd: 4096,
        n_head: 64,
        n_kv: 1,
        head_dim: 512,
        swa_window: 128,
        deepseek4: true,
        ..Default::default()
    };
    assert_eq!(super::kv_row_elems(&cfg, 0), (512, 0));
    // Full context 4096: 4096 rows x 512 elements x 2 bytes (f16) of K and the 8-byte V
    // placeholder, x 43 layers.
    let full = super::kv_bytes_estimate_fmt(
        &cfg,
        4096,
        false,
        512,
        super::KvAlign::NONE,
        DType::F16,
        DType::F16,
    );
    assert_eq!(full, 180_355_416);
    // Ring: min(4096, (128 + 512) rounded up to 64) = 640 rows per layer.
    let ring = super::kv_bytes_estimate_fmt(
        &cfg,
        4096,
        true,
        512,
        super::KvAlign::NONE,
        DType::F16,
        DType::F16,
    );
    assert_eq!(ring, 28_180_824);
    // The allocation: 4096 x 512 x 2 bytes of K, and the placeholder V (4 f16 elements).
    let alloc = super::kv_layer_alloc_bytes(
        &cfg,
        0,
        4096,
        false,
        512,
        KvRowAlign::always(1),
        DType::F16,
        DType::F16,
    );
    assert_eq!(alloc, (4_194_304, 8));
}

/// The V4-Flash footprint with its compressed tiers, from hand-computed byte counts at the
/// real file's geometry (`compress_ratios` `[0, 0, 4, 128, 4, 128, …, 4]` over 43 layers: 21
/// CSA, 20 HCA, 2 ratio-0; head dim 512, indexer key width 128, window 128) at a 4096-token
/// f16 context with full-context raw caches. A compressed buffer left out of the estimate,
/// sized at another row count or ring height, or priced in another dtype changes the total.
#[test]
fn kv_footprint_of_deepseek4_flash_counts_its_compressed_tiers() {
    let ratios: Vec<usize> = (0..43)
        .map(|l| match l {
            0 | 1 => 0,
            l if l % 2 == 0 => 4,
            _ => 128,
        })
        .collect();
    let cfg = Config {
        n_layer: 43,
        n_embd: 4096,
        n_head: 64,
        n_kv: 1,
        head_dim: 512,
        swa_window: 128,
        indexer_head_size: 128,
        compress_ratios: ratios,
        deepseek4: true,
        ..Default::default()
    };
    // An HCA layer: 4096/128 = 32 rows x 512 x 2 bytes of cache, and a ring of 128 rows x 512
    // f32, kv and score.
    let hca: Vec<usize> = super::dsv4_comp_bufs(&cfg, 3, 4096, DType::F16)
        .iter()
        .map(super::Dsv4CompBuf::bytes)
        .collect();
    assert_eq!(hca, [32_768, 262_144, 262_144]);
    // A CSA layer: 4096/4 = 1024 rows x 512 x 2 bytes, a ring of 8 rows x 1024 f32 (kv,
    // score); then the indexer's 1024 rows x 128 x 2 bytes and its ring of 8 rows x 256 f32.
    let csa: Vec<usize> = super::dsv4_comp_bufs(&cfg, 2, 4096, DType::F16)
        .iter()
        .map(super::Dsv4CompBuf::bytes)
        .collect();
    assert_eq!(csa, [1_048_576, 32_768, 32_768, 262_144, 8_192, 8_192]);
    assert!(super::dsv4_comp_bufs(&cfg, 1, 4096, DType::F16).is_empty());
    // The raw caches as before (`kv_footprint_of_deepseek4_is_the_k_side_alone`: 180_355_416),
    // plus 20 HCA layers x 557_056 = 11_141_120 and 21 CSA layers x 1_392_640 = 29_245_440.
    let full = super::kv_bytes_estimate_fmt(
        &cfg,
        4096,
        false,
        512,
        super::KvAlign::NONE,
        DType::F16,
        DType::F16,
    );
    assert_eq!(full, 220_741_976);
    // The pre-load floor lists each compressed buffer as an allocation of its own beside the
    // layer's K/V pair: 43 pairs, 20 x 3 HCA buffers and 21 x 6 CSA ones.
    let floor = super::kv_floor_alloc_bytes(
        &cfg,
        &EngineConfig::default(),
        4096,
        1,
        KvRowAlign::always(1),
        DType::F16,
        DType::F16,
    );
    assert_eq!(floor.len(), 43 + 20 * 3 + 21 * 6);
}

/// TurboQuant's 128-element groups must tile every V4 cache row, the compressed ones too: a
/// V4-Flash geometry passes, and the same geometry with a 64-wide indexer (an LID row of half a
/// group) does not, though its raw head would.
#[test]
fn kv_turbo_layout_holds_deepseek4_compressed_rows() {
    let cfg = |indexer_head_size| Config {
        n_layer: 3,
        head_dim: 512,
        indexer_head_size,
        compress_ratios: vec![0, 4, 128],
        deepseek4: true,
        ..Default::default()
    };
    assert!(super::kv_turbo_align_ok(&cfg(128)));
    assert!(!super::kv_turbo_align_ok(&cfg(64)));
    let ratio0 = Config {
        compress_ratios: vec![0, 0, 0],
        ..cfg(64)
    };
    assert!(super::kv_turbo_align_ok(&ratio0));
}

/// deepseek4 has no V cache, so a V format setting must not gate anything for it: not the SWA
/// ring (`kv_ring_wanted`, `placement_ring`), not anything else. The same settings on a
/// model with a real V cache keep gating, which is what shows the predicate is doing the work.
#[test]
fn v_kv_type_gates_nothing_for_deepseek4() {
    let dsv4 = Config {
        n_layer: 2,
        n_kv: 1,
        head_dim: 128,
        swa_window: 128,
        deepseek4: true,
        ..Default::default()
    };
    let swa = Config {
        deepseek4: false,
        ..dsv4.clone()
    };
    let v_only = |dt| EngineConfig {
        kv: infr_core::config::KvCfg {
            type_v: Some(dt),
            type_v_specified: true,
            ..Default::default()
        },
        ..Default::default()
    };
    for dt in [DType::Turbo3, DType::Q4_0, DType::F32] {
        let ec = v_only(dt);
        assert!(super::kv_ring_wanted(&dsv4, &ec), "{dt:?}: ring gated");
        assert!(
            super::placement_ring(&dsv4, &ec, DType::F16, dt),
            "{dt:?}: placement ring gated"
        );
        assert_eq!(super::kv_v_fmt(&dsv4, DType::F16, dt), DType::F16);
        // The control: a V cache that exists is gated by its format.
        assert!(!super::kv_ring_wanted(&swa, &ec), "{dt:?}: control ring");
        assert!(!super::placement_ring(&swa, &ec, DType::F16, dt));
        assert_eq!(super::kv_v_fmt(&swa, DType::F16, dt), dt);
    }
}

/// A recurrent layer's state does not grow with the context, so the estimate prices it at the
/// fixed size the runner allocates (`Config::recurrent_state_elems`), while an attention layer
/// beside it still scales with the rows. The state is priced twice: the live copy and the one
/// snapshot a slot can hold beside it (`SeamKv::mtp_delta_ckpt`, shared by MTP rollback and the
/// prefill-boundary snapshot), whose allocation would otherwise reach past a context fitted
/// to fill VRAM.
#[test]
fn kv_bytes_estimate_prices_recurrent_state_at_its_fixed_size() {
    let cfg = Config {
        n_layer: 2,
        n_embd: 64,
        n_head: 4,
        n_kv: 2,
        head_dim: 16,
        lfm3: true,
        shortconv_layers: vec![true, false],
        shortconv_l_cache: 4,
        ..Default::default()
    };
    let est = |ctx| {
        super::kv_bytes_estimate_fmt(
            &cfg,
            ctx,
            false,
            512,
            super::KvAlign::NONE,
            DType::F16,
            DType::F16,
        )
    };
    let state = ((cfg.shortconv_l_cache - 1) * cfg.n_embd + 1) * 4;
    for ctx in [1024usize, 4096] {
        let attn = ctx * 2 * (cfg.n_kv * cfg.head_dim) * 2;
        assert_eq!(est(ctx), (2 * state + attn) as u64, "ctx {ctx}");
    }
}

/// qwen35's MTP rollback snapshots the DeltaNet state of every recurrent layer (conv history
/// and `S`) and fails the request when that allocation is refused, so the estimate must hold
/// room for the copy: two of each recurrent layer's state, one attention layer's rows.
#[test]
fn kv_bytes_estimate_prices_the_qwen35_snapshot_copy() {
    let cfg = qwen35_small();
    let recurrent: Vec<usize> = (0..cfg.n_layer)
        .filter(|&l| cfg.is_recurrent_layer(l))
        .collect();
    assert_eq!(
        recurrent,
        [0, 1, 2],
        "three DeltaNet layers, then attention"
    );
    let (k, v) = cfg.recurrent_state_elems(0).expect("a DeltaNet layer");
    let ctx = 2048usize;
    let attn = ctx * 2 * (cfg.n_kv * cfg.head_dim) * 2;
    let want = recurrent.len() * 2 * (k + v) * 4 + attn;
    let est = super::kv_bytes_estimate_fmt(
        &cfg,
        ctx,
        false,
        512,
        super::KvAlign::NONE,
        DType::F16,
        DType::F16,
    );
    assert_eq!(est, want as u64);
}

/// An MLA model's rows are block-aligned (576 is 18 whole 32-blocks), so the layout gate
/// answers yes for it: the CPU backend, whose `Op::Mla` dequantizes every KV dtype, honors an
/// explicit q8 request; the GPU's f16-only MLA kernels are held to f16 by `mla_kv_fmt`.
#[test]
fn mla_rows_are_block_aligned() {
    assert!(
        super::kv_row_align_ok(&deepseek_v2_lite_kv()),
        "576 % 32 == 0"
    );
    assert!(super::kv_row_align_ok(&qwen3_14b()));
}

/// B42: the GPU MLA kernels read the cache as f16 unconditionally, so a deepseek2 session on a
/// GPU backend is f16 on both sides — a NAMED non-f16 format is refused rather than silently
/// downgraded, and the CPU backend (dtype-correct `Op::Mla`) is untouched.
#[test]
fn mla_kv_fmt_forces_f16_on_gpu_and_refuses_a_named_format() {
    let mla = deepseek_v2_lite_kv();
    let unset = EngineConfig::default();

    // Nothing named: whatever the ladder resolved is forced to f16.
    for be in ["vulkan", "metal"] {
        assert_eq!(
            super::mla_kv_fmt(&mla, be, &unset, DType::Q8_0, DType::Q8_0).expect("forced"),
            (DType::F16, DType::F16)
        );
    }
    // Named non-f16, on either side or both, is refused.
    for ec in [
        kv_ec(Some(DType::Q8_0), None),
        kv_ec(None, Some(DType::Turbo3)),
        kv_ec(Some(DType::Q8_0), Some(DType::Q8_0)),
    ] {
        let err = super::mla_kv_fmt(&mla, "vulkan", &ec, DType::F16, DType::F16)
            .expect_err("must refuse");
        assert!(
            err.to_string().contains("f16-only"),
            "unhelpful refusal: {err}"
        );
    }
    // f16 asked for explicitly is not a refusal.
    assert_eq!(
        super::mla_kv_fmt(
            &mla,
            "vulkan",
            &kv_ec(Some(DType::F16), Some(DType::F16)),
            DType::F16,
            DType::F16
        )
        .expect("f16 is what MLA runs"),
        (DType::F16, DType::F16)
    );
    // CPU keeps its dtype freedom (its MLA arm dequantizes), and a non-MLA model is untouched
    // on every backend.
    assert_eq!(
        super::mla_kv_fmt(
            &mla,
            "cpu",
            &kv_ec(Some(DType::Q8_0), Some(DType::Q8_0)),
            DType::Q8_0,
            DType::Q8_0
        )
        .expect("cpu passthrough"),
        (DType::Q8_0, DType::Q8_0)
    );
    assert_eq!(
        super::mla_kv_fmt(&qwen3_14b(), "vulkan", &unset, DType::Q8_0, DType::Q8_0)
            .expect("non-MLA passthrough"),
        (DType::Q8_0, DType::Q8_0)
    );
}

// ── context-fit math (`kv_fit_ctx_for`) ──────────────────────────────────────────────────
//
// GPU-free: the function takes the weight footprint and the device's byte figures as plain
// arguments, so every case below is exact arithmetic. Model geometry and weight footprints are
// read off the real GGUFs (`Config::from_gguf` + `weights::weight_footprint`); the byte figures
// are this box's 7900 XTX (`/sys/class/drm/card1/device/mem_info_vram_total` = 25 753 026 560,
// live free ~23.94 GiB on an idle desktop).

/// RX 7900 XTX, 24 GB.
const XTX_TOTAL: u64 = 25_753_026_560;
/// Live FREE bytes on an idle XTX (~23.94 GiB) — the raw `VramInfo::available` figure, which is
/// NOT the budget: see [`xtx_room`].
const XTX_FREE: u64 = 25_701_257_216;

/// A softmax MoE shape for the placement tests: `n_expert` experts of `n_ff_exp` width, `n_used`
/// per token.
pub(super) fn test_moe(n_expert: usize, n_used: usize, n_ff_exp: usize) -> crate::MoeConfig {
    crate::MoeConfig {
        n_expert,
        n_used,
        n_ff_exp,
        scale: 1.0,
        gating: infr_core::graph::MoeGating::Softmax,
        norm_w: true,
        weight_before: false,
        n_expert_groups: 0,
        n_expert_groups_used: 0,
    }
}

/// That box's VRAM snapshot at an arbitrary free figure, as the backend would report it.
fn xtx(available: u64) -> infr_vulkan::VramInfo {
    infr_vulkan::VramInfo {
        total: XTX_TOTAL,
        available,
        live: true,
        uma: false,
        limited_from: None,
        ..Default::default()
    }
}

/// What [`VramInfo::alloc_room`] yields for [`xtx`] at [`XTX_FREE`]: live free minus the guard
/// headroom the snapshot carries. Anything a fit or placement decision plans past this the VRAM
/// guard will refuse, so this — not the raw free figure — is the budget.
fn xtx_room() -> u64 {
    xtx(XTX_FREE).alloc_room()
}

/// gemma-3-12b-it-Q4_K_M — the reported case. Geometry from the GGUF metadata.
fn gemma3_12b() -> Config {
    Config {
        n_layer: 48,
        n_head: 16,
        n_kv: 8,
        n_kv_swa: 8,
        head_dim: 256,
        head_dim_swa: 256,
        n_embd: 3840,
        n_ff: 15360,
        swa_window: 1024,
        swa_pattern: 6,
        n_ctx_train: 131072,
        ..Default::default()
    }
}
/// `weights::weight_footprint` of that GGUF.
const GEMMA3_12B_WEIGHTS: u64 = 7_292_694_912;

/// A plain dense model with NO sliding window and head_dim 128 — the flash tier, so
/// `dense_act_reserve_at`'s score-tile term is zero and the KV grows strictly linearly.
/// Qwen3-14B's geometry.
fn qwen3_14b() -> Config {
    Config {
        n_layer: 40,
        n_head: 40,
        n_kv: 8,
        head_dim: 128,
        n_embd: 5120,
        n_ff: 17408,
        n_ctx_train: 40960,
        ..Default::default()
    }
}

/// The context fit prices the decode logits row a session holds on the device: a budget that
/// holds exactly `n` tokens of a vocabulary-free model holds fewer once the model has a
/// vocabulary, and holds `n` again when raised by the row's bytes.
#[test]
fn the_fit_prices_the_decode_logits_row() {
    let _scope = PlacementScope::enter(std::sync::Arc::new(PlacementPins::default()));
    let ec = EngineConfig::default();
    let bare = qwen3_14b();
    let cfg = Config {
        vocab: 151_936,
        ..qwen3_14b()
    };
    let (k, v, ub, n) = (DType::F16, DType::F16, 512usize, 4096usize);
    let align = super::KvAlign::NONE;
    let fit = |c: &Config, budget: u64| {
        super::kv_fit_ctx_in_budget(c, &ec, budget, &[ub], align, k, v).expect("attention")
    };
    let ring = super::placement_ring(&bare, &ec, k, v);
    let budget = super::kv_bytes_estimate_fmt(&bare, n, ring, ub, align, k, v)
        + super::dense_act_reserve_at(&bare, n, ub)
        + super::forced_layer_major_bytes(&bare, &ec, n, ub);
    assert_eq!(fit(&bare, budget), n);
    assert!(fit(&cfg, budget) < n, "the logits row was not priced");
    assert_eq!(fit(&cfg, budget + super::logits_row_bytes(&cfg)), n);
}

/// A session whose decode row is written to the host buffer directly
/// (`logits.decode_row = direct`) holds no device bytes for it: the reserve, the extra slots
/// and the fork check price none, and the fit holds as many tokens as a vocabulary-free model.
#[test]
fn a_direct_decode_row_is_not_priced() {
    let pins = PlacementPins {
        logits_direct: true,
        ..Default::default()
    };
    let _scope = PlacementScope::enter(std::sync::Arc::new(pins));
    let ec = EngineConfig::default();
    let bare = qwen3_14b();
    let cfg = Config {
        vocab: 151_936,
        ..qwen3_14b()
    };
    let (k, v, ub, n) = (DType::F16, DType::F16, 512usize, 4096usize);
    assert_eq!(super::logits_row_bytes(&cfg), 0);
    assert_eq!(super::extra_slot_logits_rows(&cfg, 3), 0);
    assert_eq!(
        super::dense_act_reserve_at(&cfg, n, ub),
        super::dense_act_reserve_at(&bare, n, ub),
        "the reserve priced a device row"
    );
    let ring = super::placement_ring(&bare, &ec, k, v);
    let budget = super::kv_bytes_estimate_fmt(&bare, n, ring, ub, super::KvAlign::NONE, k, v)
        + super::dense_act_reserve_at(&bare, n, ub)
        + super::forced_layer_major_bytes(&bare, &ec, n, ub);
    let fit = super::kv_fit_ctx_in_budget(&cfg, &ec, budget, &[ub], super::KvAlign::NONE, k, v)
        .expect("attention");
    assert_eq!(fit, n, "the fit charged a device row");
}

/// Every slot of a parallel engine holds a decode logits row of its own, while the activation
/// reserve, taken once per backend, holds one: a spilled split of two slots keeps in device
/// memory what a vocabulary-free model's keeps with both rows taken off the room.
#[test]
fn each_slot_prices_its_own_logits_row() {
    let _scope = PlacementScope::enter(std::sync::Arc::new(PlacementPins::default()));
    let mut ec = EngineConfig::default();
    ec.kv.overflow = true;
    let bare = qwen3_14b();
    let cfg = Config {
        vocab: 151_936,
        ..qwen3_14b()
    };
    let row = super::logits_row_bytes(&cfg);
    assert_eq!(super::extra_slot_logits_rows(&cfg, 1), 0);
    assert_eq!(super::extra_slot_logits_rows(&cfg, 3), 2 * row);
    let split = |c: &Config, room: u64| {
        super::spill_split_held(
            c,
            &ec,
            8192,
            2,
            super::KvAlign::NONE,
            DType::F16,
            DType::F16,
            room,
            0,
            0,
            false,
            super::POST_KV_DEVICE_RESERVE,
        )
    };
    // The split moves a whole buffer at a time, so take a room where two rows decide one.
    let room = (0..4096)
        .map(|i| (1u64 << 30) + i * row)
        .find(|&r| split(&bare, r) != split(&bare, r - 2 * row))
        .expect("a room where the two rows move a buffer");
    let unpriced = split(&bare, room);
    assert!(unpriced.host > 0, "the case must spill: {unpriced:?}");
    assert_eq!(split(&cfg, room), split(&bare, room - 2 * row));
    assert_ne!(
        split(&cfg, room),
        unpriced,
        "the logits rows were not priced"
    );
}

/// Re-derive the accept predicate from the shared primitives and assert `fit` is EXACTLY its
/// boundary: it fits, and one more token does not. Returns nothing — it panics with detail.
fn assert_exact_boundary(
    cfg: &Config,
    ec: &EngineConfig,
    weights: u64,
    room: u64,
    k: DType,
    v: DType,
    fit: usize,
) {
    let ring = super::kv_ring_wanted(cfg, ec)
        && matches!(k, DType::F16 | DType::Q8_0)
        && matches!(v, DType::F16 | DType::Q8_0);
    let need = |ctx: usize, ub: usize| {
        weights
            + super::kv_bytes_estimate_fmt(cfg, ctx, ring, ub, super::KvAlign::NONE, k, v)
            + super::dense_act_reserve_at(cfg, ctx, ub)
    };
    let cands = super::ubatch_candidates(ec);
    let best = |ctx: usize| cands.iter().map(|&ub| need(ctx, ub)).min().expect("ladder");
    assert!(
        best(fit) <= room,
        "fit {fit} must FIT: cheapest need {} > room {room}",
        best(fit)
    );
    assert!(
        best(fit + 1) > room,
        "fit {fit} must be the LARGEST: {} tokens also fits (need {} <= room {room})",
        fit + 1,
        best(fit + 1)
    );
}

/// The linear (no-ring) branch, both element sizes: the returned context is the exact largest
/// that fits, not an approximation of it. A `0.95` haircut or a `saturating_sub(64)` on the
/// RESULT — what this replaced — fails the second half of the boundary check.
#[test]
fn kv_fit_linear_is_the_exact_largest_context() {
    let _scope = PlacementScope::enter(std::sync::Arc::new(PlacementPins::default()));
    let cfg = qwen3_14b();
    let ec = EngineConfig::default();
    let weights = 9 * (1u64 << 30);
    for (k, v) in [(DType::F16, DType::F16), (DType::Q8_0, DType::Q8_0)] {
        let fit = super::kv_fit_ctx_for(
            &cfg,
            &ec,
            weights,
            &xtx(XTX_FREE),
            super::KvAlign::NONE,
            k,
            v,
        )
        .expect("has KV");
        assert_exact_boundary(&cfg, &ec, weights, xtx_room(), k, v, fit);
    }
    // q8 is ~half the bytes per token, so it must buy materially more context than f16.
    let f16 = super::kv_fit_ctx_for(
        &cfg,
        &ec,
        weights,
        &xtx(XTX_FREE),
        super::KvAlign::NONE,
        DType::F16,
        DType::F16,
    )
    .expect("has KV");
    let q8 = super::kv_fit_ctx_for(
        &cfg,
        &ec,
        weights,
        &xtx(XTX_FREE),
        super::KvAlign::NONE,
        DType::Q8_0,
        DType::Q8_0,
    )
    .expect("has KV");
    assert!(q8 > f16, "q8 {q8} must beat f16 {f16}");
    assert!(q8 < 2 * f16, "q8 {q8} is ~2x f16 {f16}, not more");
}

/// The SWA-ring branch, both element sizes. A window layer's KV stops growing with context
/// once the ring caps its rows, so the fit is enormously larger than the same model priced
/// without the ring — and it is still the EXACT boundary.
#[test]
fn kv_fit_swa_ring_is_exact_and_much_larger_than_linear() {
    let _scope = PlacementScope::enter(std::sync::Arc::new(PlacementPins::default()));
    let cfg = gemma3_12b();
    let no_ring = EngineConfig {
        kv: infr_core::config::KvCfg {
            ring: false,
            ..Default::default()
        },
        ..Default::default()
    };
    let ring = EngineConfig::default();
    assert!(super::kv_ring_wanted(&cfg, &ring) && !super::kv_ring_wanted(&cfg, &no_ring));
    for (k, v) in [(DType::F16, DType::F16), (DType::Q8_0, DType::Q8_0)] {
        let a = super::kv_fit_ctx_for(
            &cfg,
            &ring,
            GEMMA3_12B_WEIGHTS,
            &xtx(XTX_FREE),
            super::KvAlign::NONE,
            k,
            v,
        )
        .expect("has KV");
        let b = super::kv_fit_ctx_for(
            &cfg,
            &no_ring,
            GEMMA3_12B_WEIGHTS,
            &xtx(XTX_FREE),
            super::KvAlign::NONE,
            k,
            v,
        )
        .expect("has KV");
        assert_exact_boundary(&cfg, &ring, GEMMA3_12B_WEIGHTS, xtx_room(), k, v, a);
        assert_exact_boundary(&cfg, &no_ring, GEMMA3_12B_WEIGHTS, xtx_room(), k, v, b);
        assert!(
            a > b * 4,
            "40 of 48 layers ring: {a} should dwarf the full-cache fit {b}"
        );
    }
}

/// **Regression, the reported case.** gemma-3-12b at its trained 131072 window on a 24 GiB
/// XTX fits at f16 — it never needed the q8 cache the clamp used to pin. What used to make it
/// miss is priced here explicitly: the DEFAULT 1024-row prefill chunk's activation reserve
/// does not fit, a SHORTER rung of the same ladder the dense placement sweep walks does, and
/// the sweep would have shrunk to it anyway. Pricing only the default chunk decided the KV
/// format against an assumption the very next step abandoned.
///
/// Deliberately does not name the winning rung. Which one it is moves with the reserve's own
/// coefficients and that is not what this is guarding — the invariant is "the default chunk
/// misses, a lower rung on the SHARED ladder saves it, and f16 therefore reaches the trained
/// window".
///
/// (Whole-run confirmation is `infr bench -d 120000` on the real model, which peaks at
/// 17.5 GiB of 24.0 GiB — GPU + 8 GiB of weights, so not something a unit test can host.)
#[test]
fn kv_fit_walks_the_placement_chunk_ladder_gemma3_12b() {
    let _scope = PlacementScope::enter(std::sync::Arc::new(PlacementPins::default()));
    let cfg = gemma3_12b();
    let ec = EngineConfig::default();
    let want = cfg.n_ctx_train;
    let need = |ub: usize| {
        GEMMA3_12B_WEIGHTS
            + super::kv_bytes_estimate_fmt(
                &cfg,
                want,
                true,
                ub,
                super::KvAlign::NONE,
                DType::F16,
                DType::F16,
            )
            + super::dense_act_reserve_at(&cfg, want, ub)
    };
    let cands = super::ubatch_candidates(&ec);
    assert_eq!(cands[0], 1024, "the default chunk leads the ladder");
    // With the measured reserve this model now fits at the DEFAULT chunk — it no longer needs
    // a shorter rung to reach its trained window, which is a strictly better outcome than the
    // one this test was written for (and matches the device: `infr bench -p 131056` runs at
    // ubatch 1024, 780 t/s, peaking 4735 MiB of activations against a 7146 MiB reserve).
    // What still has to hold is that SOME rung of the shared ladder serves it.
    assert!(
        cands.iter().any(|&ub| need(ub) <= xtx_room()),
        "a rung of the shared ladder must serve the trained window: {:?}",
        cands.iter().map(|&ub| (ub, need(ub))).collect::<Vec<_>>()
    );

    let fit = super::kv_fit_ctx_for(
        &cfg,
        &ec,
        GEMMA3_12B_WEIGHTS,
        &xtx(XTX_FREE),
        super::KvAlign::NONE,
        DType::F16,
        DType::F16,
    )
    .expect("has KV");
    assert!(
        fit >= want,
        "f16 must reach the trained window ({want}); got {fit} — the clamp would cut the window"
    );
}

/// The reserve is the model documented on `dense_act_reserve_at`, term by term, at
/// gemma-4-31B's shape and a 128-row chunk — so changing a coefficient, or dropping the pad,
/// fails HERE rather than as a `VRAM budget exceeded` on someone's deep prefill.
///
/// The two numbers this pins that a reader is most likely to "simplify": the score tile is ONE
/// live pool (`4 * n_head * ctx_pad`), not two, and the only fixed byte term is the decode
/// logits row — the non-activation slop a 256 MiB constant used to stand in for is measured by
/// `reclamp_ctx_to_live_room` instead of estimated twice.
#[test]
fn act_reserve_is_the_measured_model() {
    let cfg = Config {
        n_head: 32,
        head_dim: 512,
        head_dim_swa: 256,
        swa_window: 1024,
        swa_pattern: 6,
        n_embd: 5376,
        n_ff: 21504,
        vocab: 262_144,
        ..Default::default()
    };
    let (ctx, ubatch) = (16384usize, 128usize);
    let rows: u64 = 128; // already a multiple of 64
    let attn_pv: u64 = 32 * 32 * 768; // n_head x (head_dim + head_dim_swa), both shapes live
    let attn_s: u64 = 4 * 32 * 16384; // ONE non-flash score tile: hd 512 misses the flash tier
    let per_row = 12 * 21504 + 96 * 5376 + attn_pv + attn_s;
    let unpadded = rows * per_row;
    let row = 262_144 * 4; // the decode logits row, an f32 per vocabulary entry
    let got = super::dense_act_reserve_at(&cfg, ctx, ubatch);
    assert_eq!(
        got,
        unpadded * super::ACT_RESERVE_PAD.0 / super::ACT_RESERVE_PAD.1 + row,
        "reserve must be the per-row model times the pad, plus the logits row"
    );
    assert_eq!(got, 703_332_352);
    // No other fixed term: halving the rows must halve the reserve above the logits row, which
    // a constant would floor.
    let half = super::dense_act_reserve_at(&cfg, ctx, 64);
    assert_eq!(
        (half - row) * 2,
        got - row,
        "the reserve above the logits row is purely per-row"
    );
}

/// The score term stops at what one chunk's tile can allocate: 1024 rows of a 16-head model at
/// a 131,072-token context would be 8.6 GB at 4 bytes a score, past the largest binding
/// (`NONFA_TILE_BIND_CAP`), so the reserve prices the binding and not the tile.
#[test]
fn act_reserve_caps_the_score_tile_at_one_binding() {
    let cfg = Config {
        n_head: 16,
        head_dim: 256,
        n_embd: 4096,
        n_ff: 12288,
        vocab: 32_000,
        ..Default::default()
    };
    let (ctx, ubatch) = (131_072usize, 1024usize);
    let rows: u64 = 1024;
    let attn_pv: u64 = 32 * 16 * 256;
    let per_row = 12 * 12288 + 96 * 4096 + attn_pv;
    let row = 32_000 * 4;
    let pad = |x: u64| x * super::ACT_RESERVE_PAD.0 / super::ACT_RESERVE_PAD.1;
    let uncapped = 4 * 16 * ctx as u64;
    assert!(rows * uncapped > super::NONFA_TILE_BIND_CAP);
    let got = super::dense_act_reserve_at(&cfg, ctx, ubatch);
    assert_eq!(
        got,
        pad(rows * (per_row + super::NONFA_TILE_BIND_CAP / rows)) + row
    );
    // Below the cap the tile is priced whole, as the measured-model test pins.
    let shallow = super::dense_act_reserve_at(&cfg, 32_768, ubatch);
    assert_eq!(shallow, pad(rows * (per_row + 4 * 16 * 32_768)) + row);
}

/// The ladder is ONE list. Both readers — `vulkan_moe_binder`'s residency /
/// streaming sweeps and `kv_fit_ctx_for` — call [`super::ubatch_candidates`], so a rung added
/// or removed cannot reach one and miss the other. This pins its shape, including the two
/// rules that are easy to lose in a refactor: the current height leads, and a user-pinned
/// `INFR_UBATCH` collapses the list to that one height.
#[test]
fn dense_ubatch_ladder_is_the_only_one() {
    let _scope = PlacementScope::enter(std::sync::Arc::new(PlacementPins::default()));
    assert_eq!(super::DENSE_UBATCH_LADDER, [512, 256, 128]);
    let unset = EngineConfig::default();
    assert_eq!(super::ubatch_rows(&unset), 1024);
    assert_eq!(super::ubatch_candidates(&unset), vec![1024, 512, 256, 128]);

    // Rungs at or above the current height are filtered out — a SHRINK ladder must never
    // raise an integrated GPU past its watchdog-safe default.
    let pinned = |rows: usize| EngineConfig {
        device: infr_core::config::DeviceCfg {
            ubatch: Some(rows),
            ubatch_specified: true,
            ..Default::default()
        },
        ..Default::default()
    };
    assert_eq!(super::ubatch_candidates(&pinned(256)), vec![256]);
    assert_eq!(super::ubatch_candidates(&pinned(2048)), vec![2048]);
}

/// **Drift guard.** Every VRAM budget in `seam/mod.rs` — the residency predicate, the
/// streaming budget, the MoE expert budget — must be taken against the ALLOCATOR's ceiling
/// (`VramInfo::alloc_room` = free minus the guard headroom the snapshot carries), never the raw
/// free figure. The placement sweeps used to compare against `vram.available`, so they could
/// declare a model resident, or hand a pager an arena, past anything `check_vram_budget` will
/// ever allocate — which surfaces as a failed activation alloc mid-prefill.
///
/// Each assertion below is placed ONE BYTE either side of the ceiling, so restoring any
/// `vram.available` comparison flips it: the raw figure accepts every "must not" case here.
#[test]
fn budgets_agree_with_the_allocator_ceiling() {
    let _scope = PlacementScope::enter(std::sync::Arc::new(PlacementPins::default()));
    let vram = xtx(XTX_FREE);
    assert_eq!(vram.alloc_room(), xtx_room());
    assert_eq!(
        vram.available - vram.alloc_room(),
        vram.guard_headroom,
        "the ceiling is the free figure minus the guard headroom"
    );

    let cfg = gemma3_12b();
    let ec = EngineConfig::default();
    let (ctx, ub) = (32768usize, 256usize);
    let f16 = (DType::F16, DType::F16);
    // Weights that make a resident session land EXACTLY on the ceiling (KV + reserve priced
    // from the shared primitives, weights = whatever is left of the ceiling).
    let kv_and_act =
        super::dense_resident_need(&cfg, 0, ctx, true, ub, super::KvAlign::NONE, f16.0, f16.1);
    let exact = xtx_room() - kv_and_act;
    let fits = |w: u64| {
        super::dense_placement_fits(
            &cfg,
            &ec,
            w,
            &vram,
            ctx,
            ub,
            super::KvAlign::NONE,
            f16.0,
            f16.1,
        )
    };
    assert!(
        fits(exact),
        "a session that exactly fills the ceiling is resident"
    );
    assert!(
        !fits(exact + 1),
        "one byte PAST the guard's ceiling must not be placed resident"
    );
    assert!(
        exact + 1 + kv_and_act <= vram.available,
        "…and that byte is one the raw free figure would have accepted, which is the bug"
    );

    // Streaming budget: exhausted at the ceiling, and it never offers the guard's headroom.
    // A streamed session also prefills layer-major, whose whole-prompt residual stream is
    // allocated AFTER the arenas out of the same VRAM — so the budget holds that back, beside
    // the upload staging and the post-load re-clamp's reserve.
    let lm = super::layer_major_act_bytes(&cfg, ctx, ub);
    assert!(
        lm > 0,
        "the layer-major term must be a real subtraction here"
    );
    let staging = 16 << 20;
    let reserve = super::POST_KV_DEVICE_RESERVE;
    let budget = |w: u64| {
        super::dense_stream_budget_at(
            &cfg,
            &ec,
            w,
            staging,
            &vram,
            ctx,
            ub,
            super::KvAlign::NONE,
            f16.0,
            f16.1,
        )
    };
    assert_eq!(
        budget(exact),
        0,
        "nothing left to stream into at the ceiling"
    );
    assert_eq!(
        budget(exact - (1 << 30)),
        super::net_of_preload_weight_overhead(
            (1 << 30) - lm - staging - reserve,
            infr_vulkan::GENERIC_WEIGHT_OVERHEAD_BP
        ),
        "and it is exactly the room below the ceiling less the residual stream, the upload \
         staging and the re-clamp's reserve, net of the pre-load weight/driver overhead, not \
         the free figure"
    );
    // Forcing chunk-major back on gives those bytes to the arena, which is the knob's point.
    let chunk_major = EngineConfig {
        paging: infr_core::config::PagingCfg {
            layer_major: Some(false),
            ..ec.paging.clone()
        },
        ..ec.clone()
    };
    assert_eq!(
        super::dense_stream_budget_at(
            &cfg,
            &chunk_major,
            exact - (1 << 30),
            staging,
            &vram,
            ctx,
            ub,
            super::KvAlign::NONE,
            f16.0,
            f16.1
        ),
        super::net_of_preload_weight_overhead(
            (1 << 30) - staging - reserve,
            infr_vulkan::GENERIC_WEIGHT_OVERHEAD_BP
        ),
        "paging.layer_major = false takes the residual-stream reserve back off the budget"
    );

    // MoE expert placement: same ceiling, minus the resident weights, the staging ring, the
    // post-load re-clamp's reserve and the activation reserve it is handed, net of the
    // pre-load weight/driver overhead.
    let act = 1 << 30;
    let held = super::POST_KV_DEVICE_RESERVE;
    assert_eq!(
        super::moe_expert_budget(&vram, 0, 0, 0, act),
        Some(super::net_of_preload_weight_overhead(
            xtx_room() - held - act,
            infr_vulkan::GENERIC_WEIGHT_OVERHEAD_BP
        ))
    );
    assert_eq!(
        super::moe_expert_budget(&vram, 0, 1 << 20, 0, act),
        Some(super::net_of_preload_weight_overhead(
            xtx_room() - held - (1 << 20) - act,
            infr_vulkan::GENERIC_WEIGHT_OVERHEAD_BP
        )),
        "the upload staging is held back beside the weights"
    );
    assert_eq!(
        super::moe_expert_budget(&vram, xtx_room() - held, 0, 0, act),
        Some(0)
    );
    assert_eq!(
        super::moe_expert_budget(&vram, xtx_room() - held + 1, 0, 0, act),
        None,
        "a resident half past the ceiling (staging and reserve included) is a hard error, \
         not a 256 MiB overdraft"
    );
    assert!(
        xtx_room() < vram.available,
        "…again a case the raw free figure would have waved through"
    );
}

/// An MoE model's expert budget holds back the model's own activation reserve. A model of a
/// few MB keeps its experts resident in the room a 2 GiB card has left, where a fixed 2 GiB
/// held back nothing for them; a large model's reserve (Llama 4 Scout's shape) still covers
/// more than its pager placement is known to need; and ERNIE-4.5-21B-A3B at a 32K context
/// holds back less than the fixed 2 GiB did. The shapes are the models' published configs, as
/// infr reads them (`feed_forward_length` into `n_ff`).
#[test]
fn an_moe_model_holds_back_its_own_activation_reserve() {
    const GIB: u64 = 1 << 30;
    const FIXED: u64 = 2 * GIB;
    // The NVIDIA MX550's free figure at a session's first load, and heap 0's size (the budget
    // reads only the free figure).
    let mx550 = infr_vulkan::VramInfo {
        total: 2_147_483_648,
        available: 1_819_869_184,
        live: true,
        uma: false,
        limited_from: None,
        ..Default::default()
    };
    let tiny = Config {
        n_layer: 2,
        n_head: 4,
        head_dim: 16,
        n_embd: 64,
        n_ff: 128,
        moe: Some(test_moe(64, 2, 128)),
        ..Default::default()
    };
    let (dense, kv, experts) = (2_511_936u64, 262_144u64, 6_291_456u64);
    let act = super::dense_act_reserve_at(&tiny, 214, 1024);
    let budget = super::moe_expert_budget(&mx550, dense, 0, kv, act).expect("resident half fits");
    assert!(
        budget >= experts,
        "budget {budget} < the experts' {experts}"
    );
    assert_eq!(
        super::moe_expert_budget(&mx550, dense, 0, kv, FIXED),
        Some(0)
    );

    // Llama 4 Scout 17B-16E: hidden 5120, FFN 16384, expert FFN 8192, 40 heads of 128, one
    // expert used. Its pager placement is known to need more than 512 MiB.
    let scout = Config {
        n_head: 40,
        head_dim: 128,
        n_embd: 5120,
        n_ff: 16384,
        moe: Some(test_moe(16, 1, 8192)),
        ..Default::default()
    };
    let scout_act = super::dense_act_reserve_at(&scout, 32768, 1024);
    assert!(scout_act >= GIB, "Scout's reserve {scout_act}");

    // ERNIE-4.5-21B-A3B: hidden 2560, FFN 12288, expert FFN 1536, 20 heads of 128, 6 used.
    let ernie = Config {
        n_head: 20,
        head_dim: 128,
        n_embd: 2560,
        n_ff: 12288,
        moe: Some(test_moe(64, 6, 1536)),
        ..Default::default()
    };
    let ernie_act = super::dense_act_reserve_at(&ernie, 32768, 1024);
    assert!(ernie_act < FIXED, "ERNIE-21B's reserve {ernie_act}");
}

/// The start-up VRAM wait stops at the FIRST reading whose placement decision improves, and
/// returns THAT reading — not the stale first one and not the last read. Three reads, two
/// sleeps: the bound is up to a second away and must not be waited out.
#[test]
fn a_settling_vram_read_stops_at_the_first_improving_reading() {
    let stale = xtx(XTX_FREE - (16 << 30));
    let clearer = xtx(XTX_FREE - (8 << 30));
    let clear = xtx(XTX_FREE);
    // A fourth entry no run may reach: reading past the improvement fails the script.
    let script = [stale, clearer, clear, xtx(0)];
    let (mut i, mut sleeps) = (0usize, 0usize);
    let (got, reads) = super::settle_vram_reading(
        || {
            let v = script[i];
            i += 1;
            v
        },
        |v| v.available >= XTX_FREE - (1 << 30),
        || sleeps += 1,
    );
    assert_eq!(reads, 3, "stops at the first improvement, not at the bound");
    assert_eq!(sleeps, 2, "one sleep between each pair of reads");
    assert_eq!(
        got.available, clear.available,
        "the improved reading is the one the decision uses"
    );
}

/// With nothing improving, the wait ends at exactly the bound's read count and hands back the
/// LAST reading: the run then pages (or refuses) on what the device actually has, exactly as it
/// would without the wait.
#[test]
fn a_settling_vram_read_gives_up_at_the_bound_with_the_last_reading() {
    let mut reads_made = 0usize;
    let mut sleeps = 0usize;
    let (got, reads) = super::settle_vram_reading(
        || {
            reads_made += 1;
            xtx(XTX_FREE - (reads_made as u64) * (1 << 20))
        },
        |_| false,
        || sleeps += 1,
    );
    let bound = super::vram_settle_reads();
    assert_eq!(reads, bound);
    assert_eq!(reads_made, bound, "every read the bound allows was made");
    assert_eq!(sleeps, bound - 1, "…and one sleep between each pair");
    assert_eq!(
        got.available,
        XTX_FREE - (bound as u64) * (1 << 20),
        "the last reading is what the decision uses"
    );
}

/// The bench's `experts paged N/M` counts EXPERT layers, read off the file: a dense lead is not
/// one, a layer whose `_exps` tensor is not a weight bank is not one, and a dense model has
/// none. `cfg.n_layer` would count the dense lead too.
#[test]
fn the_expert_layer_count_skips_dense_layers() {
    use infr_testkit::gguf::{Fill, SyntheticModel, TempGguf, TensorSpec};
    let tensor = |name: &str| TensorSpec::new(name, vec![2, 2], Fill::Rand(0.1));
    let g = TempGguf::write(
        "moe-expert-layers",
        &SyntheticModel {
            meta: vec![],
            tensors: vec![
                // Layer 0 is the dense lead: no `_exps` bank.
                tensor("blk.0.ffn_gate.weight"),
                // Split banks and a fused one on layer 2 both count once per layer.
                tensor("blk.1.ffn_gate_exps.weight"),
                tensor("blk.1.ffn_up_exps.weight"),
                tensor("blk.1.ffn_down_exps.weight"),
                tensor("blk.2.ffn_gate_up_exps.weight"),
                tensor("blk.3.ffn_down_exps.weight"),
                // Carries `_exps` but is not an expert weight bank.
                tensor("blk.3.ffn_gate_inp_exps.weight"),
            ],
        },
    );
    let g = Gguf::open(g.path()).expect("open the fixture");
    let cfg = Config {
        n_layer: 4,
        n_layer_dense_lead: 1,
        moe: Some(test_moe(4, 1, 8)),
        ..Default::default()
    };
    assert_eq!(super::moe_expert_layers(&g, &cfg), 3);
    assert_eq!(
        super::moe_expert_layers(
            &g,
            &Config {
                moe: None,
                ..cfg.clone()
            }
        ),
        0,
        "a dense model has no expert layers"
    );
}

/// A reading that already decides the placement costs exactly one read and no sleep — the
/// reason arming the wait only on a short reading is acceptable.
#[test]
fn a_healthy_vram_reading_costs_one_read_and_no_sleep() {
    let mut reads = 0usize;
    let mut sleeps = 0usize;
    let (got, n) = super::settle_vram_reading(
        || {
            reads += 1;
            xtx(XTX_FREE)
        },
        |_| true,
        || sleeps += 1,
    );
    assert_eq!(n, 1, "a healthy first reading is the whole wait");
    assert_eq!(reads, 1);
    assert_eq!(sleeps, 0);
    assert_eq!(got.available, XTX_FREE);
}

/// Plan 14 Q's promotion boundary is exact: the room freed since load must cover the layer's
/// banks, the observed activation peak AND the slack, at the byte. Demanding one more layer's
/// banks would fail the exact case; omitting them would fail the one-byte-short case (it would
/// promote there); a strict comparison would fail the exact case too.
#[test]
fn a_promotion_needs_the_exact_room_for_banks_peak_and_slack() {
    let (banks, peak, slack) = (700u64, 200u64, 64u64);
    assert_eq!(
        super::next_promotable(banks + peak + slack, &[banks], peak, slack),
        Some(0),
        "at the exact byte the layer fits"
    );
    assert_eq!(
        super::next_promotable(banks + peak + slack - 1, &[banks], peak, slack),
        None,
        "one byte short declines — a sum without the layer's banks would promote here"
    );
    assert_eq!(
        super::next_promotable(banks + peak + slack, &[banks + 1, banks], peak, slack),
        Some(1),
        "a layer too big for the room is skipped, not blocking a later one"
    );
}

/// Two qualifying room readings a named interval apart, and only the second may promote: a
/// one-off figure (another process freeing and re-taking memory) must not cost the next
/// forward its room. A reading that never qualifies costs one read and no wait.
#[test]
fn a_promotion_waits_for_a_second_qualifying_reading() {
    let banks = [10u64];
    let mut sleeps = 0usize;
    let mut reads = [100u64, 100].into_iter();
    let got = super::confirm_promotion(
        || reads.next().expect("two readings"),
        |room| super::next_promotable(room, &banks, 0, 0),
        || sleeps += 1,
    );
    assert_eq!(got, Some(0), "the confirmed reading promotes the layer");
    assert_eq!(sleeps, 1, "the second reading is one named interval later");

    let mut sleeps = 0usize;
    let mut reads = [100u64, 1].into_iter();
    let got = super::confirm_promotion(
        || reads.next().expect("two readings"),
        |room| super::next_promotable(room, &banks, 0, 0),
        || sleeps += 1,
    );
    assert_eq!(
        got, None,
        "a room that dropped before the second reading promotes nothing"
    );
    assert_eq!(sleeps, 1, "the second reading is still taken");

    let mut sleeps = 0usize;
    let got = super::confirm_promotion(
        || 1u64,
        |room| super::next_promotable(room, &banks, 0, 0),
        || sleeps += 1,
    );
    assert_eq!(got, None);
    assert_eq!(sleeps, 0, "no qualifying reading, no wait");
}

/// A refused allocation backs the policy off instead of asking on every safe point, and asks
/// again once the named retry interval has run out.
#[test]
fn a_refused_promotion_backs_off_instead_of_retrying() {
    let now = std::time::Instant::now();
    let mut promo = super::MoePromotion::new(1, false, true, false, Some(1 << 30)).expect("armed");
    assert!(promo.may_ask(now), "armed with no refusal on record");
    promo.refused(now);
    assert!(
        !promo.may_ask(now + std::time::Duration::from_millis(1)),
        "a refused allocation must not be retried on the next safe point"
    );
    assert!(
        promo.may_ask(now + super::MOE_PROMOTE_RETRY),
        "…but the policy asks again once the backoff has run out"
    );
}

/// The three disarms plus the two shapes that leave nothing to promote: unified memory, no live
/// VRAM budget, an explicit `paging.cache`, no paged layer, and no room figure.
#[test]
fn a_promotion_is_disarmed_on_uma_without_a_live_budget_and_under_an_explicit_cache() {
    let room = Some(1u64 << 30);
    assert!(
        super::MoePromotion::new(4, false, true, false, room).is_some(),
        "paged, discrete, live budget, automatic placement: armed"
    );
    assert!(
        super::MoePromotion::new(4, true, true, false, room).is_none(),
        "unified memory has no separate VRAM to promote into"
    );
    assert!(
        super::MoePromotion::new(4, false, false, false, room).is_none(),
        "no live budget: no delta to measure"
    );
    assert!(
        super::MoePromotion::new(4, false, true, true, room).is_none(),
        "an explicit paging.cache pins paging"
    );
    assert!(
        super::MoePromotion::new(0, false, true, false, room).is_none(),
        "nothing is paged"
    );
    assert!(
        super::MoePromotion::new(4, false, true, false, None).is_none(),
        "the backend reports no allocatable room"
    );
}

/// The planner prices the DELTA above the load baseline, never the raw room: a free that
/// happened before the load finished is not spent again, and the first paged layer is the one
/// selected.
#[test]
fn a_promotion_plans_from_room_freed_since_load() {
    let layer = |layer: usize, bytes: u64| PagedMoeLayer {
        layer,
        buf_ids: vec![layer + 1],
        bytes,
    };
    let now = std::time::Instant::now();

    let mut promo = super::MoePromotion::new(2, false, true, false, Some(1 << 30)).expect("armed");
    let mut reads = [3u64 << 30, 3 << 30].into_iter();
    let mut sleeps = 0usize;
    let picked = super::plan_promotion(
        &mut promo,
        now,
        || reads.next(),
        Some(0),
        vec![layer(3, 300 << 20), layer(7, 300 << 20)],
        || sleeps += 1,
    )
    .expect("2 GB above the baseline holds a layer");
    assert_eq!(picked.layer, 3, "the first paged layer, in layer order");
    assert_eq!(
        picked.buf_ids,
        vec![4],
        "its registered identities, unchanged"
    );
    assert_eq!(sleeps, 1, "the second reading confirmed it");

    let mut promo = super::MoePromotion::new(2, false, true, false, Some(1 << 30)).expect("armed");
    let mut sleeps = 0usize;
    assert!(
        super::plan_promotion(
            &mut promo,
            now,
            || Some(900 << 20),
            Some(0),
            vec![layer(3, 1 << 20)],
            || sleeps += 1,
        )
        .is_none(),
        "room below the load baseline is not room freed since load"
    );
    assert_eq!(sleeps, 0);
}

/// The policy never goes back over a promoted layer: the backend removes it from the live set,
/// so the same room selects the next paged layer, and the load baseline is never re-based
/// (there is no demotion path at all).
#[test]
fn the_promotion_policy_never_goes_back_over_a_promoted_layer() {
    let layer = |layer: usize| PagedMoeLayer {
        layer,
        buf_ids: vec![layer],
        bytes: 1 << 20,
    };
    let now = std::time::Instant::now();
    let mut promo = super::MoePromotion::new(2, false, true, false, Some(0)).expect("armed");
    let mut reads = [128u64 << 20, 128 << 20].into_iter();
    let first = super::plan_promotion(
        &mut promo,
        now,
        || reads.next(),
        Some(0),
        vec![layer(2), layer(5)],
        || {},
    )
    .expect("the first layer fits");
    assert_eq!(first.layer, 2);
    // The backend's live paged set after that promotion: layer 2 is gone.
    let mut reads = [128u64 << 20, 128 << 20].into_iter();
    let second = super::plan_promotion(
        &mut promo,
        now,
        || reads.next(),
        Some(0),
        vec![layer(5)],
        || {},
    )
    .expect("the next layer fits");
    assert_eq!(
        second.layer, 5,
        "the next un-promoted layer, never the promoted one again"
    );
    assert_eq!(promo.baseline, 0, "the load baseline is never re-based");
}

/// An MoE model whose activation reserve grows with the context (head dim 256: score tiles)
/// keeps its experts resident at a shorter prefill chunk where the tallest chunk would page
/// them, the walk the dense placement makes; and with no room at any chunk there is no rung.
#[test]
fn an_moe_model_takes_a_shorter_chunk_to_keep_its_experts_resident() {
    let _scope = PlacementScope::enter(std::sync::Arc::new(PlacementPins::default()));
    let cfg = Config {
        n_layer: 30,
        n_head: 16,
        n_kv: 8,
        head_dim: 256,
        n_embd: 2816,
        n_ff: 2112,
        moe: Some(test_moe(128, 8, 704)),
        ..Default::default()
    };
    let ec = EngineConfig::default();
    let ctx = 131072;
    let align = super::KvAlign::NONE;
    let rungs = super::ubatch_candidates(&ec);
    let (tall, short) = (rungs[0], *rungs.last().unwrap());
    let (dense, experts) = (2 * (1u64 << 30), 12 * (1u64 << 30));
    let need = |ub| {
        let (kv, act) = super::moe_kv_and_act_at(&cfg, &ec, ctx, ub, align);
        dense
            + kv
            + act
            + super::with_preload_weight_overhead(experts, infr_vulkan::GENERIC_WEIGHT_OVERHEAD_BP)
    };
    assert!(
        need(short) < need(tall),
        "the reserve shrinks with the chunk"
    );
    // A card whose room the shortest chunk fits and the tallest does not, wholly free. The
    // slack covers the allocator guard's headroom and the post-load reserve, both of which
    // the budget holds back (and neither of which `need` counts).
    let card = |free: u64| infr_vulkan::VramInfo {
        total: free,
        available: free,
        live: true,
        uma: false,
        limited_from: None,
        ..Default::default()
    };
    let reserves = card(0);
    let slack = reserves.guard_headroom + reserves.post_kv_reserve;
    let vram = card(need(short) + slack);
    assert!(super::moe_expert_budget(&vram, dense, 0, 0, 0).is_some());
    let rung = super::moe_resident_rung(&cfg, &ec, dense, 0, experts, &vram, ctx, align)
        .expect("a chunk that keeps the experts resident");
    assert!(rung < tall, "rung {rung}");
    let (kv, act) = super::moe_kv_and_act_at(&cfg, &ec, ctx, rung, align);
    assert!(super::moe_expert_budget(&vram, dense, 0, kv, act).unwrap() >= experts);
    // One byte short of the shortest chunk's need: no rung.
    let short_of = card(need(short) + slack - 1);
    assert_eq!(
        super::moe_resident_rung(&cfg, &ec, dense, 0, experts, &short_of, ctx, align),
        None
    );
}

/// A forced layer-major prefill holds the whole prompt's residual stream beside the reserve, so
/// the context fit prices it: the same budget admits a shorter context with it forced than
/// with the order left to placement, and exactly the context whose cache, reserve and stream
/// fit.
#[test]
fn a_forced_layer_major_prefill_admits_a_shorter_context() {
    let _scope = PlacementScope::enter(std::sync::Arc::new(PlacementPins::default()));
    let cfg = gemma3_12b();
    let free = EngineConfig::default();
    let mut forced = EngineConfig::default();
    forced.paging.layer_major = Some(true);
    let (budget, ub) = (8u64 << 30, 512usize);
    let (k, v) = (DType::F16, DType::F16);
    let align = super::KvAlign::NONE;
    let fit = |ec: &EngineConfig| {
        super::kv_fit_ctx_in_budget(&cfg, ec, budget, &[ub], align, k, v).expect("attention")
    };
    let (unforced, layer_major) = (fit(&free), fit(&forced));
    assert!(layer_major < unforced, "{layer_major} !< {unforced}");
    let ring = super::placement_ring(&cfg, &forced, k, v);
    let need = |ctx| {
        super::kv_bytes_estimate_fmt(&cfg, ctx, ring, ub, align, k, v)
            + super::dense_act_reserve_at(&cfg, ctx, ub)
            + super::layer_major_act_bytes(&cfg, ctx, ub)
    };
    assert!(need(layer_major) <= budget && need(layer_major + 1) > budget);
}

/// The context the pre-load fit admits for an MoE model is one at which its placement keeps
/// the experts resident: both price the activation reserve on the same chunk ladder. The model
/// is one whose reserve, not its cache, bounds the context: a small cache per token (few
/// layers, one KV head) and many query heads at head dim 256, whose score tiles grow with the
/// context; on cards of several sizes.
#[test]
fn an_moe_context_the_fit_admits_keeps_its_experts_resident() {
    let _scope = PlacementScope::enter(std::sync::Arc::new(PlacementPins::default()));
    let cfg = Config {
        n_layer: 4,
        n_head: 128,
        n_kv: 1,
        head_dim: 256,
        n_embd: 2816,
        n_ff: 2112,
        moe: Some(test_moe(128, 8, 704)),
        ..Default::default()
    };
    let ec = EngineConfig::default();
    let align = super::KvAlign::NONE;
    let (dense, experts) = (2 * (1u64 << 30), 12 * (1u64 << 30));
    let weights = dense
        + super::with_preload_weight_overhead(experts, infr_vulkan::GENERIC_WEIGHT_OVERHEAD_BP)
        + super::POST_KV_DEVICE_RESERVE;
    for gib in [16u64, 20, 24, 32] {
        let free = gib << 30;
        let vram = infr_vulkan::VramInfo {
            total: free,
            available: free,
            live: true,
            uma: false,
            limited_from: None,
            ..Default::default()
        };
        let fit = super::kv_fit_ctx_for(&cfg, &ec, weights, &vram, align, DType::F16, DType::F16)
            .expect("an attention model");
        assert!(fit > 0, "{gib} GiB: nothing fits");
        assert!(
            super::moe_resident_rung(&cfg, &ec, dense, 0, experts, &vram, fit, align).is_some(),
            "{gib} GiB: the fit admits {fit} tokens, at which the placement pages the experts"
        );
    }
}

/// Placement's pager grant and the paged default-context fit hold back the same bytes, so a
/// window the fit admits is one the post-load re-clamp keeps: the grant is exactly the pager's
/// arenas and upload ring, and the room left after the load is the fit's own KV + activation
/// budget plus the reserve the re-clamp takes. Before the alignment the grant was everything
/// left after the resident weights, so it also spent the fit's upload staging and the
/// re-clamp's reserve, and the re-clamp's budget came up short by both.
#[test]
fn the_pager_grant_leaves_the_fitted_context_its_room() {
    let _scope = PlacementScope::enter(std::sync::Arc::new(PlacementPins::default()));
    let cfg = Config {
        n_layer: 4,
        n_head: 8,
        n_kv: 4,
        head_dim: 128,
        n_embd: 512,
        n_ff: 1024,
        moe: Some(test_moe(8, 2, 512)),
        ..Default::default()
    };
    let ec = EngineConfig::default();
    let align = super::KvAlign::NONE;
    let vram = infr_vulkan::VramInfo {
        total: 8 << 30,
        available: 8 << 30,
        live: true,
        uma: false,
        limited_from: None,
        ..Default::default()
    };
    // The bytes a paged MoE placement commits beside its arenas, as `paged_load_held` prices
    // them; the resident arena floor is stated rather than estimated, so the room below is
    // what a load committing exactly these bytes leaves.
    let resident = 1 << 30;
    let staging = 128 << 20;
    let floor = 256 << 20;
    // A pool slot well inside half the ring, as the model this prices has; the ring is
    // `max(ring_bytes, 2 * max_slot)`, and this keeps it at its configured fraction.
    let max_slot = 32 << 20;
    let ring = super::pager_ring_over(floor, ec.paging.ring, max_slot);
    assert!(ring > 0, "the pager's ring is a real holdback");
    let held = resident
        + super::with_preload_weight_overhead(
            floor + ring,
            infr_vulkan::GENERIC_WEIGHT_OVERHEAD_BP,
        )
        + staging
        + super::POST_KV_DEVICE_RESERVE;
    let fit = super::kv_fit_ctx_for(&cfg, &ec, held, &vram, align, DType::F16, DType::F16)
        .expect("an attention model");
    assert!(fit >= super::MIN_SESSION_CTX, "a fit of {fit} tokens");
    // The grant placement computes at the window the clamp opened.
    let ub = super::ubatch_rows(&ec);
    let (kv, act) = super::moe_kv_and_act_at(&cfg, &ec, fit, ub, align);
    let grant = super::moe_expert_budget(&vram, resident, staging, kv, act)
        .expect("the resident half fits");
    // The pager spends it: its upload ring first, then arenas down to their floor. A grant
    // smaller than the ring plus the floor leaves the pager at that floor — the fit priced a
    // shorter chunk than the placement's default one, and the re-clamp walks the ladder again.
    let ring_grant = super::pager_ring_bytes(grant, ec.paging.ring, max_slot);
    let pager_total = grant.max(floor + ring_grant);
    // What the re-clamp measures with those resident, less its own reserve.
    let room = vram.alloc_room() - resident - staging - pager_total;
    let budget = room - super::POST_KV_DEVICE_RESERVE;
    let served = super::kv_fit_ctx_in_budget(
        &cfg,
        &ec,
        budget,
        &super::ubatch_candidates(&ec),
        align,
        DType::F16,
        DType::F16,
    )
    .expect("an attention model");
    assert!(
        served >= fit,
        "the fit admitted {fit} tokens, the re-clamp keeps {served}: the pager spent the room \
         the fit reserved for the cache"
    );
}

/// A default-context fit for a model whose experts PAGE prices the session's chunk — the one
/// the paged placement prices ([`super::moe_kv_and_act_at`] at [`super::ubatch_rows`]) — and
/// not the shortest rung a window can happen to fit at. On a shape whose activation reserve
/// differs by more than the pager's floor and ring between the shortest rung and the session's
/// chunk, a fit that walked the ladder admitted a window the grant cannot host.
#[test]
fn the_paged_fit_and_the_pager_grant_price_one_chunk() {
    let _scope = PlacementScope::enter(std::sync::Arc::new(PlacementPins::default()));
    let cfg = Config {
        n_layer: 4,
        n_head: 32,
        n_kv: 4,
        head_dim: 192,
        n_embd: 2048,
        n_ff: 4096,
        moe: Some(test_moe(8, 2, 512)),
        ..Default::default()
    };
    let ec = EngineConfig::default();
    let align = super::KvAlign::NONE;
    let vram = infr_vulkan::VramInfo {
        total: 8 << 30,
        available: 8 << 30,
        live: true,
        uma: false,
        limited_from: None,
        ..Default::default()
    };
    let ub = super::ubatch_rows(&ec);
    let short = *super::ubatch_candidates(&ec).last().expect("a ladder");
    assert_eq!(super::paged_fit_candidates(&ec), vec![ub], "one chunk");
    assert!(short < ub, "the ladder must be able to disagree");
    // The floor and ring a pager holds back, stated rather than estimated, as in the
    // `the_pager_grant_leaves_the_fitted_context_its_room` test beside.
    let floor = 256 << 20;
    let max_slot = 32 << 20;
    let staging = 128 << 20;
    let driver = super::POST_KV_DEVICE_RESERVE;
    let ring = super::pager_ring_over(floor, ec.paging.ring, max_slot);
    // A room that holds the minimum window at the session's chunk and not one token more.
    let (kv, act) = super::moe_kv_and_act_at(&cfg, &ec, super::MIN_SESSION_CTX, ub, align);
    let held = vram.alloc_room() - (kv + act);
    let pager_cost =
        super::with_preload_weight_overhead(floor + ring, infr_vulkan::GENERIC_WEIGHT_OVERHEAD_BP);
    assert!(
        held > pager_cost + staging + driver,
        "the test's resident half must be a real footprint"
    );
    let resident = held - pager_cost - staging - driver;
    // The fit placement serves: the minimum window, and its grant leaves exactly the floor
    // and ring the fit held back for the pager.
    let fit = super::paged_fit_ctx(&cfg, &ec, held, &vram, align, DType::F16, DType::F16)
        .expect("an attention model");
    assert_eq!(
        fit,
        super::MIN_SESSION_CTX,
        "the fit at the session's chunk"
    );
    let grant = super::moe_expert_budget(&vram, resident, staging, kv, act)
        .expect("the resident half fits");
    assert_eq!(
        grant,
        floor + ring,
        "the fit and the grant must price one chunk"
    );
    // What the ladder acceptance used to admit: a far larger window, whose grant at the
    // session's chunk is below the floor — the pager would take more than the fit left.
    let budget = vram.alloc_room().saturating_sub(held);
    let ladder = super::kv_fit_ctx_in_budget(
        &cfg,
        &ec,
        budget,
        &super::ubatch_candidates(&ec),
        align,
        DType::F16,
        DType::F16,
    )
    .expect("an attention model");
    assert!(
        ladder > fit,
        "the shape must make the ladder admit more than the session's chunk does \
         ({ladder} vs {fit})"
    );
    let (kv_l, act_l) = super::moe_kv_and_act_at(&cfg, &ec, ladder, ub, align);
    let grant_l = super::moe_expert_budget(&vram, resident, staging, kv_l, act_l)
        .expect("the ladder window's cache still fits beside the resident half");
    // What the ladder window costs beyond the minimum's: its extra cache and activation. More
    // than the floors the fit left, so the grant at the session's chunk is overdrawn whole.
    let extra = kv_l.saturating_sub(kv) + act_l.saturating_sub(act);
    assert!(
        extra > floor + ring,
        "the ladder fit of {ladder} tokens costs {extra} bytes more than the minimum at the \
         {ub}-row chunk, not more than the {floor}-byte floor + {ring}-byte ring"
    );
    assert_eq!(
        grant_l, 0,
        "the ladder fit of {ladder} tokens grants {grant_l} at the {ub}-row chunk: the \
         {floor}-byte floor + {ring}-byte ring are not covered"
    );
    // The rungs disagree by more than the floors allow: the activation reserve alone, between
    // the shortest rung and the session's chunk, exceeds them at the admitted window.
    let act_short = super::moe_kv_and_act_at(&cfg, &ec, ladder, short, align).1;
    let act_chunk = super::moe_kv_and_act_at(&cfg, &ec, ladder, ub, align).1;
    assert!(
        act_chunk - act_short > floor + ring,
        "the rungs disagree by {} bytes, not more than the {} the floors allow",
        act_chunk - act_short,
        floor + ring
    );
}

/// A room sized so the LADDER fit ([`super::kv_fit_ctx_for`], which accepts a window at any
/// rung of [`super::ubatch_candidates`]) admits a target window holds fewer tokens when the
/// PAGED fit prices it, wherever the session's chunk is above the ladder's shortest rung: the
/// paged fit prices only that chunk. That is a discrete-class chunk (1024 rows), where a room
/// bisected with the ladder fit overstates what the engine's pre-load fit
/// (`SeamModel::paged_preload_fit`) admits. At an integrated-class chunk (already the
/// shortest rung) the ladder is that one chunk and the two fits agree.
#[test]
fn the_paged_fit_and_a_ladder_fit_disagree_only_above_the_shortest_rung() {
    let cfg = Config {
        n_layer: 4,
        n_head: 32,
        n_kv: 4,
        head_dim: 192,
        n_embd: 2048,
        n_ff: 4096,
        moe: Some(test_moe(8, 2, 512)),
        ..Default::default()
    };
    let ec = EngineConfig::default();
    let align = super::KvAlign::NONE;
    let held = 1u64 << 30;
    let target = 2 * super::MIN_SESSION_CTX;
    // The room at which the ladder fit first admits the target, and the paged fit there, under
    // pins for a backend reporting `caps`.
    let rooms = |caps: infr_core::backend::Capabilities| {
        let _scope = PlacementScope::enter(std::sync::Arc::new(PlacementPins::for_caps(&caps)));
        let vram_with = |room: u64| infr_vulkan::VramInfo {
            total: room,
            available: room,
            live: false,
            uma: false,
            limited_from: None,
            ..Default::default()
        };
        let ladder = |room: u64| {
            super::kv_fit_ctx_for(
                &cfg,
                &ec,
                held,
                &vram_with(room),
                align,
                DType::F16,
                DType::F16,
            )
            .expect("an attention model")
        };
        let paged = |room: u64| {
            super::paged_fit_ctx(
                &cfg,
                &ec,
                held,
                &vram_with(room),
                align,
                DType::F16,
                DType::F16,
            )
            .expect("an attention model")
        };
        // The fit is monotone in the room, so bisect it.
        let (mut lo, mut hi) = (held, 64u64 << 30);
        assert!(
            ladder(lo) < target && ladder(hi) >= target,
            "the ladder fit never reaches {target} tokens: {} .. {}",
            ladder(lo),
            ladder(hi)
        );
        while hi - lo > (1 << 20) {
            let mid = lo + (hi - lo) / 2;
            if ladder(mid) >= target {
                hi = mid;
            } else {
                lo = mid;
            }
        }
        (super::ubatch_rows(&ec), ladder(hi), paged(hi))
    };

    let (rows, ladder, paged) = rooms(infr_core::backend::Capabilities::default());
    assert_eq!(rows, 1024, "a discrete GPU's chunk");
    assert!(
        paged < target && ladder >= target,
        "at {rows} rows the ladder fit admits {ladder} tokens and the paged fit {paged}, \
         which must be fewer than {target}"
    );

    let igpu = infr_core::backend::Capabilities {
        integrated: true,
        compute_units: 2,
        ..Default::default()
    };
    let (rows, ladder, paged) = rooms(igpu);
    assert_eq!(
        rows,
        *super::DENSE_UBATCH_LADDER.last().expect("a ladder"),
        "an integrated GPU's chunk is the shortest rung"
    );
    assert_eq!(ladder, paged, "at {rows} rows the two fits price one chunk");
}

/// The streamed fit's rung is the chunk its grant prices. With a room that holds a window at
/// the shortest rung but not at the session's chunk, the fit must report that rung
/// ([`super::dense_stream_fit_rung`], pinned by `streamed_preload_fit`) — pricing the chunk
/// without the pin leaves the arenas below their floor.
#[test]
fn the_streamed_fit_pins_the_chunk_its_grant_prices() {
    let _scope = PlacementScope::enter(std::sync::Arc::new(PlacementPins::default()));
    let cfg = Config {
        n_layer: 4,
        n_head: 32,
        n_kv: 4,
        head_dim: 128,
        n_embd: 2048,
        n_ff: 1024,
        ..Default::default()
    };
    let ec = EngineConfig::default();
    let align = super::KvAlign::NONE;
    let vram = infr_vulkan::VramInfo {
        total: 5 << 30,
        available: 5 << 30,
        live: true,
        uma: false,
        limited_from: None,
        ..Default::default()
    };
    let ub = super::ubatch_rows(&ec);
    let short = *super::ubatch_candidates(&ec).last().expect("a ladder");
    assert!(short < ub, "the ladder must be able to disagree");
    // One streamable pool: its floor is two of its slots and its ring is the pager's 256 MiB.
    let pools = vec![(DType::F16, 4 << 20, 8)];
    let floor = super::dense_stream_floor(&pools);
    let max_slot = super::dense_stream_max_slot(&pools);
    let ring = super::pager_ring_over(floor, ec.paging.ring, max_slot);
    let staging = 128 << 20;
    let driver = super::POST_KV_DEVICE_RESERVE;
    // A window's terms at a rung: KV cache + activation reserve + layer-major residual stream.
    let ctx = 4096usize;
    let terms_at = |ubatch: usize| {
        super::kv_bytes_estimate_fmt(
            &cfg,
            ctx,
            super::placement_ring(&cfg, &ec, DType::F16, DType::F16),
            ubatch,
            align,
            DType::F16,
            DType::F16,
        ) + super::dense_act_reserve_at(&cfg, ctx, ubatch)
            + super::stream_layer_major_bytes(&cfg, &ec, ctx, ubatch)
    };
    let (req_short, req_chunk) = (terms_at(short), terms_at(ub));
    assert!(
        req_chunk - req_short > floor + ring,
        "the rungs must disagree by more than the {floor}-byte floor + {ring}-byte ring \
         ({req_chunk} vs {req_short})"
    );
    // The room the fit leaves is exactly what the shortest rung needs, no more.
    let held = vram.alloc_room() - req_short;
    let stream_cost =
        super::with_preload_weight_overhead(floor + ring, infr_vulkan::GENERIC_WEIGHT_OVERHEAD_BP);
    assert!(
        held > stream_cost + staging + driver,
        "the test's resident half must be a real footprint"
    );
    let resident = held - stream_cost - staging - driver;
    let fit = super::dense_stream_fit_ctx(&cfg, &ec, held, &vram, align, DType::F16, DType::F16)
        .expect("an attention model");
    assert_eq!(
        fit, ctx,
        "the window fits at the shortest rung, and only there"
    );
    let rung =
        super::dense_stream_fit_rung(&cfg, &ec, held, fit, &vram, align, DType::F16, DType::F16)
            .expect("the fit holds at a rung");
    assert_eq!(rung, short, "the fit's own rung");
    // Pricing that rung leaves exactly the floor and the ring the fit held back.
    let grant = super::dense_stream_budget_at(
        &cfg,
        &ec,
        resident,
        staging,
        &vram,
        fit,
        rung,
        align,
        DType::F16,
        DType::F16,
    );
    assert_eq!(grant, floor + ring, "the grant at the fit's rung");
    let ring_grant = super::pager_ring_bytes(grant, ec.paging.ring, max_slot);
    assert_eq!(grant - ring_grant, floor, "the arenas keep their floor");
    // Pricing the session's chunk instead — what placement would price without the pin —
    // overdraws the grant whole: the fit's floors less the chunk's extra activation, which
    // saturates to nothing.
    let chunk_grant = super::dense_stream_budget_at(
        &cfg,
        &ec,
        resident,
        staging,
        &vram,
        fit,
        ub,
        align,
        DType::F16,
        DType::F16,
    );
    assert_eq!(
        chunk_grant, 0,
        "pricing the {ub}-row chunk grants {chunk_grant}, not nothing against the \
         {floor}-byte floor + {ring}-byte ring"
    );
}

/// [`super::pin_streamed_fit_rung`] pins the rung of the window the session SERVES, not of the
/// raw fit: when the fit holds more than `want`, [`super::post_load_ctx`] serves `want`, whose
/// room admits a TALLER rung. Pinning the raw fit's shorter rung (often the 128-row floor)
/// would pin away the streaming sweep's own choice and cost prefill throughput. The pin is the
/// assertion's own state, so deleting it or passing the raw `fit` fails this test.
#[test]
fn the_streamed_fit_pins_the_served_windows_rung() {
    let _scope = PlacementScope::enter(std::sync::Arc::new(PlacementPins::default()));
    let cfg = Config {
        n_layer: 4,
        n_head: 32,
        n_kv: 4,
        head_dim: 128,
        n_embd: 2048,
        n_ff: 1024,
        ..Default::default()
    };
    let ec = EngineConfig::default();
    let align = super::KvAlign::NONE;
    let vram = infr_vulkan::VramInfo {
        total: 5 << 30,
        available: 5 << 30,
        live: true,
        uma: false,
        limited_from: None,
        ..Default::default()
    };
    let ub = super::ubatch_rows(&ec);
    assert_eq!(ub, 1024, "the default chunk");
    let terms_at = |ctx: usize, ubatch: usize| {
        super::kv_bytes_estimate_fmt(
            &cfg,
            ctx,
            super::placement_ring(&cfg, &ec, DType::F16, DType::F16),
            ubatch,
            align,
            DType::F16,
            DType::F16,
        ) + super::dense_act_reserve_at(&cfg, ctx, ubatch)
            + super::stream_layer_major_bytes(&cfg, &ec, ctx, ubatch)
    };
    // A room that holds `want` at 512 rows and not at the session's chunk, and a fit above
    // `want` that only holds at a shorter rung still.
    let (want, fit) = (2048usize, 4096usize);
    assert!(fit > want, "the shape must make the fit exceed the window");
    let held = vram.alloc_room() - terms_at(want, 512);
    let want_rung =
        super::dense_stream_fit_rung(&cfg, &ec, held, want, &vram, align, DType::F16, DType::F16)
            .expect("the served window holds at a rung");
    assert_eq!(want_rung, 512, "the rung the served window admits");
    let fit_rung =
        super::dense_stream_fit_rung(&cfg, &ec, held, fit, &vram, align, DType::F16, DType::F16)
            .expect("the fit holds at a shorter rung");
    assert!(
        fit_rung < want_rung,
        "the shape must make the rungs disagree ({fit_rung} vs {want_rung})"
    );
    assert_ne!(
        want_rung, ub,
        "the pinned rung must differ from the default, or a deleted pin would pass"
    );
    assert_eq!(
        super::pin_streamed_fit_rung(
            &cfg,
            &ec,
            held,
            fit,
            want,
            &vram,
            align,
            DType::F16,
            DType::F16,
        ),
        Some(want_rung),
        "the served window's rung, not the raw fit's {fit_rung}"
    );
    assert_eq!(
        super::ubatch_rows(&ec),
        want_rung,
        "the served window's rung is the one pinned"
    );
}

/// The split the pre-load spill check runs prices the footprint the refusal retake took, and
/// the reserve the way the re-clamp prices it: a load whose layers stream holds the
/// layer-major residual stream back, so the same device room seats less of the cache in VRAM.
/// A window whose streamed footprint leaves it wholly in VRAM is admitted; the resident
/// footprint (what the check used to price for every model) spills the whole cache to the host
/// and is refused, and so is a streamed footprint that leaves too little.
///
/// This drives `spill_split_held` and `refuse_unhostable_kv` directly, so it guards the split's
/// `held`/`streamed` arithmetic and NOT the wiring in `SeamModel::preload_spill_split`, which
/// needs a `SeamModel` and a backend to reach.
#[test]
fn a_spills_split_prices_the_retake_footprint() {
    let _scope = PlacementScope::enter(std::sync::Arc::new(PlacementPins::default()));
    let cfg = Config {
        n_layer: 4,
        n_head: 8,
        n_kv: 4,
        head_dim: 128,
        n_embd: 512,
        n_ff: 1024,
        ..Default::default()
    };
    let mut ec = EngineConfig::default();
    ec.kv.overflow = true;
    let align = super::KvAlign::NONE;
    let ctx = 4096usize;
    let ub = super::spill_ubatch(&ec);
    let cache = super::kv_bytes_estimate_fmt(
        &cfg,
        ctx,
        super::placement_ring(&cfg, &ec, DType::F16, DType::F16),
        ub,
        align,
        DType::F16,
        DType::F16,
    );
    assert_eq!(cache, 32 << 20, "4 layers x 2 sides x 4096 rows x 512 x 2B");
    let reserve_streamed =
        super::kv_spill_reserve(&cfg, &ec, ctx, ub, true, super::POST_KV_DEVICE_RESERVE);
    let reserve_resident =
        super::kv_spill_reserve(&cfg, &ec, ctx, ub, false, super::POST_KV_DEVICE_RESERVE);
    assert_eq!(
        reserve_streamed - reserve_resident,
        super::stream_layer_major_bytes(&cfg, &ec, ctx, ub),
        "the streamed reserve holds the layer-major prefill back, as the re-clamp does"
    );
    let room = 512 << 20;
    let host_free = Some(64 << 20);
    let split = |weights: u64, streamed: bool| {
        super::spill_split_held(
            &cfg,
            &ec,
            ctx,
            1,
            align,
            DType::F16,
            DType::F16,
            room,
            weights,
            0,
            streamed,
            super::POST_KV_DEVICE_RESERVE,
        )
    };
    let admit = |s: super::KvSplit| {
        super::refuse_unhostable_kv(ctx, s, host_free, 0, DType::F16, DType::F16)
    };
    // The streamed footprint leaves room for the whole cache in VRAM: admitted.
    let streamed = split(128 << 20, true);
    assert_eq!(
        streamed.vram, cache,
        "the streamed footprint seats the whole cache"
    );
    assert_eq!(streamed.host, 0, "nothing spills to the host");
    admit(streamed).expect("the streamed footprint's spill fits the host");
    // The resident footprint, which the check used to price regardless: the room is gone and
    // the whole cache spills — more than the 64 MiB host can spare.
    let resident = split(room - (16 << 20), false);
    assert_eq!(resident.vram, 0, "the resident footprint leaves no room");
    assert_eq!(resident.host, cache, "the whole cache spills");
    admit(resident).expect_err("a host with no spare bytes cannot seat the spill");
    // A streamed footprint too heavy for its own reserve: 12 MiB of the cache stay in VRAM
    // (the placement keeps one buffer's room free past the reserve, so three of the eight fit
    // where four filled the room exactly) and the other 20 MiB spill, which the host still
    // cannot spare.
    let tight = split(room - reserve_streamed - (16 << 20), true);
    assert_eq!(tight.vram, 12 << 20, "three of the eight cache buffers fit");
    assert_eq!(tight.host, cache - (12 << 20), "the rest spills");
    admit(tight).expect_err("the tighter streamed footprint still cannot spill");
    // The same split is admitted once the host has room for it: the spill, not the footprint,
    // is what the check refuses on.
    super::refuse_unhostable_kv(ctx, tight, Some(2 << 30), 0, DType::F16, DType::F16)
        .expect("2 GiB of host seats a 20 MiB spill");
}

/// Placement's streaming budget and the streamed default-context fit hold back the same bytes,
/// so a window the fit admits is one the post-load re-clamp keeps: at the fitted context the
/// grant, less the ring the pager allocates, still holds the pools' slot floor. Before the
/// alignment the budget priced the resident half at its raw footprint, omitted the upload
/// staging and the re-clamp's reserve, and took only `ring_bytes` of the ring — so it spent
/// bytes the fit had kept, and a pool slot wider than half the configured ring made the pager
/// allocate more ring than the budget had subtracted.
#[test]
fn the_streaming_budget_leaves_the_fitted_context_its_room() {
    let _scope = PlacementScope::enter(std::sync::Arc::new(PlacementPins::default()));
    let cfg = Config {
        n_layer: 4,
        n_head: 8,
        n_kv: 4,
        head_dim: 128,
        n_embd: 512,
        n_ff: 1024,
        ..Default::default()
    };
    let ec = EngineConfig::default();
    let align = super::KvAlign::NONE;
    let vram = infr_vulkan::VramInfo {
        total: 8 << 30,
        available: 8 << 30,
        live: true,
        uma: false,
        limited_from: None,
        ..Default::default()
    };
    // The resident half and the stream arenas, as `dense_stream_resident_held` and
    // `dense_stream_load_held` price them; stated rather than estimated, so the room the fit
    // leaves is what a load committing exactly these bytes leaves.
    let resident = 1 << 30;
    let staging = 128 << 20;
    // One narrow and one wide pool. The wide slot exceeds half of what `ring_bytes` prices at
    // the arena floor, so the ring the pager allocates is two slots, not the configured
    // fraction.
    let pools = vec![(DType::Q4K, 32 << 20, 8), (DType::F16, 400 << 20, 2)];
    let floor = super::dense_stream_floor(&pools);
    let max_slot = super::dense_stream_max_slot(&pools);
    let ring = super::pager_ring_over(floor, ec.paging.ring, max_slot);
    assert_eq!(ring, 2 * max_slot, "the wide slot sets the ring");
    let configured = infr_core::pager::ring_bytes(floor, ec.paging.ring) as u64;
    assert!(
        ring > configured,
        "the widening is not exercised: {ring} vs a configured {configured}"
    );
    let held = resident
        + super::with_preload_weight_overhead(
            floor + ring,
            infr_vulkan::GENERIC_WEIGHT_OVERHEAD_BP,
        )
        + staging
        + super::POST_KV_DEVICE_RESERVE;
    let fit = super::dense_stream_fit_ctx(&cfg, &ec, held, &vram, align, DType::F16, DType::F16)
        .expect("an attention model");
    assert!(fit >= super::MIN_SESSION_CTX, "a fit of {fit} tokens");
    // The rung the fit priced, as `streamed_preload_fit` pins it.
    let rung =
        super::dense_stream_fit_rung(&cfg, &ec, held, fit, &vram, align, DType::F16, DType::F16)
            .expect("the fit holds at a rung");
    // The grant placement computes at the window the clamp opened.
    let grant = super::dense_stream_budget_at(
        &cfg,
        &ec,
        resident,
        staging,
        &vram,
        fit,
        rung,
        align,
        DType::F16,
        DType::F16,
    );
    // The pager spends it: its upload ring first, then the arenas down to their floor. A
    // grant below the ring plus the floor leaves the pager at that floor, as the MoE pager
    // does, and the re-clamp walks the ladder again.
    let ring_grant = super::pager_ring_bytes(grant, ec.paging.ring, max_slot);
    assert_eq!(
        ring_grant,
        2 * max_slot,
        "the pager allocates two wide slots at this grant, not the configured fraction"
    );
    assert!(
        grant.saturating_sub(ring_grant) >= floor,
        "the fit admitted {fit} tokens, but its {grant}-byte grant less a {ring_grant}-byte \
         ring leaves less than the {floor}-byte floor"
    );
    // A budget priced the old way — the configured ring, unwidened — differs at this grant.
    let unwidened = infr_core::pager::ring_bytes(grant, ec.paging.ring) as u64;
    assert!(
        unwidened < ring_grant,
        "a stale budget would not differ here: {unwidened} vs {ring_grant}"
    );
    let streamed_total = grant.max(floor + ring_grant);
    // What the re-clamp measures with those resident, less its own reserve.
    let budget =
        vram.alloc_room() - resident - staging - streamed_total - super::POST_KV_DEVICE_RESERVE;
    let served = super::kv_fit_ctx_in_budget(
        &cfg,
        &ec,
        budget,
        &super::ubatch_candidates(&ec),
        align,
        DType::F16,
        DType::F16,
    )
    .expect("an attention model");
    assert!(
        served >= fit,
        "the fit admitted {fit} tokens, the re-clamp keeps {served}: the streaming budget \
         spent the room the fit reserved for the cache"
    );
}

/// `with_preload_weight_overhead` and `net_of_preload_weight_overhead` are exact inverses at
/// the byte: every allocation `x` round-trips through `net(with(x)) == x`, one byte less never
/// admits `x`, and `with(net(b)) <= b` never exceeds the raw budget.
#[test]
fn preload_weight_overhead_and_net_budget_are_exact_inverses() {
    let mut samples: Vec<u64> = (0..=64).collect();
    samples.extend([
        1 << 20,
        (1 << 20) + 1,
        (1 << 20) + 13,
        128 << 20,
        1 << 30,
        16_350 * (1 << 20),
        17_340 * (1 << 20),
    ]);
    // The generic 2%, a sub-percent share, the share nothing is added at, and the whole.
    for bp in [infr_vulkan::GENERIC_WEIGHT_OVERHEAD_BP, 8, 80, 0, 10_000] {
        for &x in &samples {
            let gross = super::with_preload_weight_overhead(x, bp);
            assert_eq!(
                super::net_of_preload_weight_overhead(gross, bp),
                x,
                "round-trip failed for x={x} bp={bp} (gross={gross})"
            );
            if x > 0 {
                assert!(
                    super::net_of_preload_weight_overhead(gross - 1, bp) < x,
                    "one byte short of gross={gross} still admitted x={x} at bp={bp}"
                );
            }
            assert!(
                super::with_preload_weight_overhead(
                    super::net_of_preload_weight_overhead(x, bp),
                    bp
                ) <= x,
                "net budget {x} overdrew itself when overhead was added back at bp={bp}"
            );
        }
    }
    // 2% of a byte count is `ceil(bytes / 50)`, as before the share was a setting.
    for x in [0u64, 1, 25, 26, 51, 1 << 30] {
        assert_eq!(
            super::preload_weight_overhead(x, infr_vulkan::GENERIC_WEIGHT_OVERHEAD_BP),
            x.div_ceil(50)
        );
    }
    // A share below one percent is exact: 8 parts per ten thousand of 396,061,696 bytes.
    assert_eq!(super::preload_weight_overhead(396_061_696, 8), 316_850);
    assert_eq!(super::preload_weight_overhead(396_061_696, 0), 0);
}

/// The weight-upload staging ring is freed before the post-load re-clamp reads the room, so a
/// pre-load fit that already holds [`POST_KV_DEVICE_RESERVE`] holds back only the part of the
/// ring that exceeds that reserve (`staging_past_reserve`).
#[test]
fn staging_past_reserve_charges_only_the_excess_above_the_post_kv_reserve() {
    let reserve = super::POST_KV_DEVICE_RESERVE;
    assert_eq!(super::staging_past_reserve(0, reserve), 0);
    assert_eq!(super::staging_past_reserve(128 << 20, reserve), 0);
    assert_eq!(super::staging_past_reserve(reserve - 1, reserve), 0);
    assert_eq!(super::staging_past_reserve(reserve, reserve), 0);
    assert_eq!(super::staging_past_reserve(reserve + 1, reserve), 1);
    assert_eq!(
        super::staging_past_reserve(reserve + (64 << 20), reserve),
        64 << 20
    );
}

/// A near-ceiling MoE model like Qwen3-30B-A3B Q4_K_M (17.3 GiB weights) at 32k context on a
/// 24 GiB card (RX 7900 XTX under Windows WDDM) must page experts rather than over-committing
/// all 48 layers resident and letting `reclamp_ctx_to_live_room` clamp context below 32k; and
/// the pager grant itself must hold back the pre-load overhead so the post-load live room
/// still serves all 32,784 tokens even after real arena tails and driver memory overhead. At
/// shallow/medium contexts (4k, 16k) on the same card the experts still stay 100% resident.
#[test]
fn near_ceiling_moe_at_32k_pages_experts_instead_of_overcommitting_resident() {
    let _scope = PlacementScope::enter(std::sync::Arc::new(PlacementPins::default()));
    // Qwen3-30B-A3B geometry (48 layers, 32 Q heads, 4 KV heads, head_dim 128, 128E / top-8).
    let cfg = Config {
        n_layer: 48,
        n_head: 32,
        n_kv: 4,
        head_dim: 128,
        n_embd: 2048,
        n_ff: 6144,
        moe: Some(test_moe(128, 8, 768)),
        ..Default::default()
    };
    let ec = EngineConfig::default();
    let align = super::KvAlign::NONE;
    const MIB: u64 = 1 << 20;
    const GIB: u64 = 1 << 30;
    // Qwen3-30B-A3B Q4_K_M footprint: ~0.93 GiB always-resident (~0.99 GiB arena floor),
    // 16.35 GiB stacked expert banks, 128 MiB staging ring.
    let resident_floor = 1014 * MIB;
    let resident_held = super::with_preload_weight_overhead(
        resident_floor,
        infr_vulkan::GENERIC_WEIGHT_OVERHEAD_BP,
    );
    let experts = 16_742 * MIB; // ~16.35 GiB
    let staging = 128 * MIB;
    // 24 GiB RX 7900 XTX under Windows WDDM with desktop running: ~21.05 GiB allocatable room
    // (21.30 GiB free minus 256 MiB guard headroom). Without the pre-load overhead allowance,
    // 21.05 - 0.99 - 0.125 - 0.25 - 3.001 - 0.10 = 16.58 GiB >= 16.35 GiB, so placement
    // wrongly loaded all 48 layers resident and reclamp_ctx_to_live_room clamped 32784 -> 28928.
    let vram = infr_vulkan::VramInfo {
        total: 24 * GIB,
        available: 21 * GIB + 308 * MIB,
        live: true,
        uma: false,
        limited_from: None,
        ..Default::default()
    };
    let want_ctx = 32784usize;
    // 1. At 32k context, placement must NOT keep all experts resident (must page instead).
    assert_eq!(
        super::moe_resident_rung(
            &cfg,
            &ec,
            resident_held,
            staging,
            experts,
            &vram,
            want_ctx,
            align
        ),
        None,
        "at 32k context near the 24 GiB ceiling, experts must page rather than over-commit \
         resident and get clamped after the weight load"
    );
    // 2. The pager grant leaves enough real VRAM for the driver/arena overhead (~300 MiB) so
    //    reclamp_ctx_to_live_room still serves all 32,784 tokens without clamping.
    let ub = super::ubatch_rows(&ec);
    let (kv, act) = super::moe_kv_and_act_at(&cfg, &ec, want_ctx, ub, align);
    let pager_grant = super::moe_expert_budget(&vram, resident_held, staging, kv, act)
        .expect("resident half + 32k KV fit");
    assert!(
        pager_grant < experts,
        "pager grant {pager_grant} must be below full experts {experts}"
    );
    // Simulate real post-load VRAM: resident_floor + pager_grant + staging + 300 MiB of real
    // arena-tail and driver-usage overhead (>2x the measured 0.14 GiB usage overhead on
    // Qwen3-30B-A3B).
    let real_driver_and_tails = 300 * MIB;
    let live_room = vram
        .alloc_room()
        .saturating_sub(resident_floor + pager_grant + staging + real_driver_and_tails);
    let live_budget = live_room.saturating_sub(super::POST_KV_DEVICE_RESERVE);
    let served = super::kv_fit_ctx_in_budget(
        &cfg,
        &ec,
        live_budget,
        &super::ubatch_candidates(&ec),
        align,
        DType::F16,
        DType::F16,
    )
    .expect("attention model");
    assert!(
        served >= want_ctx,
        "after paging with grant {pager_grant} and {real_driver_and_tails} bytes of real \
         driver/arena overhead, live room only fits {served} < {want_ctx} tokens"
    );
    // 3. At 4k and 16k context on the exact same card, all 48 layers still stay 100% resident.
    for ctx in [4096usize, 16384] {
        assert!(
            super::moe_resident_rung(
                &cfg,
                &ec,
                resident_held,
                staging,
                experts,
                &vram,
                ctx,
                align
            )
            .is_some(),
            "at {ctx} tokens on 24 GiB, Qwen3-30B-A3B must remain 100% resident"
        );
    }
}

/// A mixed-dtype role splits an MoE's expert banks into pools of different slot sizes and
/// block counts; when the grant is close to the floors, reserving each pool's floor first keeps
/// the arenas inside it. The old split gave every pool a proportional share and lifted the
/// below-floor pools afterwards, so the arenas took the grant plus every lifted pool's
/// shortfall — hundreds of MiB on a model whose bumped layers leave most pools below their
/// floor.
#[test]
fn moe_pool_floors_do_not_overdraw_the_grant() {
    const MIB: u64 = 1 << 20;
    let n_expert = 8usize;
    // One narrow layer of Gate and five wider layers of Down: the narrow Gate pool's
    // proportional share falls below its own floor, while the wider Down pool's stays above
    // it — so the old clamp lifted Gate and overran the grant.
    let pools = vec![
        (infr_vulkan::pager::Role::Gate, 18 * MIB as usize, n_expert),
        (
            infr_vulkan::pager::Role::Down,
            20 * MIB as usize,
            5 * n_expert,
        ),
    ];
    let floor: u64 = pools
        .iter()
        .map(|&(_, sb, _)| n_expert as u64 * sb as u64)
        .sum();
    for budget in [floor, floor + 100 * MIB] {
        let slots = super::moe_pool_slots(&pools, n_expert, budget);
        let committed: u64 = pools
            .iter()
            .zip(&slots)
            .map(|(&(_, sb, _), &n)| sb as u64 * n as u64)
            .sum();
        assert!(
            committed <= budget,
            "{committed} bytes committed from a {budget}-byte grant: {slots:?} slots"
        );
        assert!(
            slots
                .iter()
                .zip(&pools)
                .all(|(&n, &(_, _, nb))| n >= n_expert.min(nb).max(1) && n <= nb),
            "a pool outside its floor..=blocks: {slots:?}"
        );
    }
    assert_eq!(
        super::moe_pool_slots(&pools, n_expert, floor),
        vec![n_expert, n_expert],
        "a grant at the floor total leaves every pool at its floor"
    );
    // The excess above the floors still gets spent, on the pool with room for it.
    let slots = super::moe_pool_slots(&pools, n_expert, floor + 100 * MIB);
    assert!(
        slots[1] > n_expert,
        "the wider pool did not grow from the excess: {slots:?}"
    );
}

/// A dense pool's slot floor is two slots where it has the blocks for them (so the next block's
/// upload overlaps the previous block's dispatch) and one otherwise; the floor total is that per
/// pool, in bytes, and never more than the pools' own bytes. The exact value separates it from
/// a one-slot-per-pool floor (which would serialize the pool) and from a whole-pool arena.
#[test]
fn dense_pool_floor_is_two_slots_per_pool() {
    const MIB: usize = 1 << 20;
    // A seven-block pool, a single-block one (`2.min(1)` is why the one-slot case exists), and
    // a two-block one whose stride makes its two slots the largest term.
    let pools = vec![
        (DType::Q4K, 3 * MIB, 7),
        (DType::F16, 5 * MIB, 1),
        (DType::Q8_0, 9 * MIB, 2),
    ];
    assert_eq!(
        super::dense_stream_floor(&pools),
        (2 * 3 * MIB + 5 * MIB + 2 * 9 * MIB) as u64
    );
    let total: u64 = pools.iter().map(|&(_, s, nb)| (s * nb) as u64).sum();
    assert!(
        super::dense_stream_floor(&pools) <= total,
        "the floor is a lower bound on the pool bytes"
    );
    assert_eq!(
        super::dense_stream_floor(&[]),
        0,
        "a model with no streamable group has no arena to floor"
    );
    // One slot per pool, and every block resident, are both different from the value above.
    assert_ne!(
        super::dense_stream_floor(&pools),
        (3 * MIB + 5 * MIB + 9 * MIB) as u64
    );
    assert_ne!(
        super::dense_stream_floor(&pools),
        (7 * 3 * MIB + 5 * MIB + 2 * 9 * MIB) as u64
    );
}

/// `dense_stream_max_slot` is the LARGEST pool stride — the value `DensePagerSession::new`
/// floors each of its ring's two halves at — not the first, the last, or a sum; 0 with no pools.
#[test]
fn dense_max_slot_is_the_largest_pool_stride() {
    const MIB: usize = 1 << 20;
    let pools = vec![
        (DType::F16, 3 * MIB, 4),
        (DType::Q8_0, 7 * MIB, 2),
        (DType::Q4K, 5 * MIB, 7),
    ];
    assert_eq!(super::dense_stream_max_slot(&pools), (7 * MIB) as u64);
    assert_eq!(super::dense_stream_max_slot(&[]), 0);
    // The first and the last pool's strides are both different from the max.
    assert_ne!(super::dense_stream_max_slot(&pools), (3 * MIB) as u64);
    assert_ne!(super::dense_stream_max_slot(&pools), (5 * MIB) as u64);
    // A pool wider than every other one alone sets it.
    assert_eq!(
        super::dense_stream_max_slot(&[(DType::F32, 4, 1), (DType::F16, 64, 1)]),
        64
    );
}

/// Pools key on `(dtype, stride)`: equal strides of one dtype share a pool in first-seen order
/// and take block ids in layer order, while another stride opens its own pool.
#[test]
fn dense_pools_share_a_pool_per_dtype_and_stride() {
    let group = |dtype: DType, raw: usize| super::DenseStreamGroup {
        comps: vec!["blk.0.ffn_down.weight".to_string()],
        dtype,
        raw,
    };
    let groups = vec![
        group(DType::F16, 4096),
        group(DType::F16, 8192),
        group(DType::F16, 4096),
    ];
    let stride = infr_vulkan::linear::dense_stream_slot_stride;
    let pools = super::dense_stream_pools(&groups);
    assert_eq!(
        pools,
        vec![
            (DType::F16, stride(DType::F16, 4096), 2),
            (DType::F16, stride(DType::F16, 8192), 1),
        ],
        "equal strides share a pool, first-seen order keeps the ids stable"
    );
    assert_eq!(
        super::dense_stream_plan(&groups, &pools),
        vec![(0, 0), (1, 0), (0, 1)],
        "block ids run in layer order within each pool"
    );
}

/// The paged fit holds back the ring the pager allocates, whose fixed point is over
/// `ring_bytes(arena + ring)`, not `ring_bytes` of the arena floor alone. The two differ: at a
/// 4 GiB floor the fixed point is over half a GiB of ring, well above the 512 MiB the floor by
/// itself prices.
#[test]
fn the_pager_ring_holdback_is_the_allocated_ring() {
    let ec = EngineConfig::default();
    let floor = 4 << 30;
    // The smallest slot `moe_pool_blocks` can produce, so the ring is its configured fraction.
    let max_slot = 4;
    let r = super::pager_ring_over(floor, ec.paging.ring, max_slot);
    assert!(
        r > infr_core::pager::ring_bytes(floor, ec.paging.ring) as u64,
        "the holdback {r} did not grow with the grant"
    );
    assert_eq!(
        r,
        super::pager_ring_bytes(floor + r, ec.paging.ring, max_slot),
        "the holdback is not the ring's fixed point"
    );
    // A pool slot wider than half the configured ring widens it to two slots.
    let fitted = infr_core::pager::ring_bytes(256 << 20, ec.paging.ring) as u64;
    let wide = super::pager_ring_bytes(256 << 20, ec.paging.ring, 200 << 20);
    assert_eq!(wide, 2 * (fitted / 2).max(200 << 20));
    assert!(
        wide > fitted,
        "the slot did not widen the ring: {wide} vs {fitted}"
    );
}

/// The holdback [`super::pager_ring_vram_over`] returns for `arena`, and the two properties it
/// must have at its price (`doubled`): the grant leaves the arena exactly `arena` once the
/// ring's charge is out of it, and one byte less does not.
fn assert_ring_holdback_minimal(
    arena: u64,
    ring: Option<infr_core::SizeSpec>,
    max_slot: u64,
    cap: u64,
    doubled: bool,
    label: &str,
) -> u64 {
    let over = super::pager_ring_vram_over(arena, ring, max_slot, cap, doubled);
    let grant = arena.saturating_add(over);
    let left = grant.saturating_sub(super::pager_ring_vram_bytes(
        grant, ring, max_slot, cap, doubled,
    ));
    assert!(
        left >= arena,
        "{label}: grant {grant} (arena {arena} + over {over}) leaves {left} < {arena}"
    );
    if over > 0 {
        let prev = grant - 1;
        let prev_left = prev.saturating_sub(super::pager_ring_vram_bytes(
            prev, ring, max_slot, cap, doubled,
        ));
        assert!(
            prev_left < arena,
            "{label}: over {over} is not minimal; grant-1 ({prev}) still leaves \
             {prev_left} >= {arena}"
        );
    }
    over
}

/// `pager_ring_vram_bytes` and `pager_ring_vram_over` price the ring against VRAM only when
/// it fits `staging_vram_cap`, and find the exact minimal holdback across the BAR crossover
/// without oscillating.
#[test]
fn pager_ring_vram_holdback_respects_bar_cap_and_minimality() {
    const MIB: u64 = 1 << 20;
    const GIB: u64 = 1 << 30;
    // A device whose guard charges the ring its own bytes, once.
    let assert_minimal =
        |arena: u64, ring: Option<infr_core::SizeSpec>, max_slot: u64, cap: u64, label: &str| {
            assert_ring_holdback_minimal(arena, ring, max_slot, cap, false, label)
        };

    // UMA (`u64::MAX`): matches `pager_ring_bytes` and `pager_ring_over`.
    let uma_floor = 4 * GIB;
    assert_eq!(
        super::pager_ring_vram_bytes(uma_floor, None, 4, u64::MAX, false),
        super::pager_ring_bytes(uma_floor, None, 4)
    );
    assert_eq!(
        assert_minimal(uma_floor, None, 4, u64::MAX, "uma"),
        super::pager_ring_over(uma_floor, None, 4)
    );

    // MX550 (246 MiB BAR): default 256 MiB ring spills to host RAM -> 0 VRAM cost/holdback.
    let mx550_cap = 246 * MIB;
    assert_eq!(
        super::pager_ring_vram_bytes(512 * MIB, None, 4, mx550_cap, false),
        0
    );
    assert_eq!(
        assert_minimal(512 * MIB, None, 4, mx550_cap, "mx550 auto"),
        0
    );

    // Explicit ring overrides on MX550's 246 MiB BAR: 128 MiB fits BAR, 256 MiB spills.
    let ring_128 = Some(infr_core::SizeSpec::Bytes(128 * MIB));
    let ring_256 = Some(infr_core::SizeSpec::Bytes(256 * MIB));
    assert_eq!(
        super::pager_ring_vram_bytes(512 * MIB, ring_128, 4, mx550_cap, false),
        128 * MIB
    );
    assert_eq!(
        assert_minimal(512 * MIB, ring_128, 4, mx550_cap, "mx550 128 MiB override"),
        128 * MIB
    );
    assert_eq!(
        super::pager_ring_vram_bytes(512 * MIB, ring_256, 4, mx550_cap, false),
        0
    );
    assert_eq!(
        assert_minimal(512 * MIB, ring_256, 4, mx550_cap, "mx550 256 MiB override"),
        0
    );

    // Wide `max_slot > cap` (e.g. 200 MiB slot -> 400 MiB ring on a 246 MiB BAR): spills.
    assert_eq!(
        super::pager_ring_vram_bytes(512 * MIB, ring_128, 200 * MIB, mx550_cap, false),
        0
    );
    assert_eq!(
        assert_minimal(512 * MIB, ring_128, 200 * MIB, mx550_cap, "wide slot > cap"),
        0
    );

    // Mid-range BAR (`512 MiB` even and `512 MiB + 1` odd): exercise `r0 <= cap < full`.
    // At `arena = 4000 MiB`: `r0 = 500 MiB <= 512 MiB < full (~571.4 MiB)`.
    let mid_arena = 4000 * MIB;
    for (cap, label) in [
        (512 * MIB, "mid-BAR even 512 MiB"),
        (512 * MIB + 1, "mid-BAR odd 512 MiB + 1"),
    ] {
        let r0 = super::pager_ring_bytes(mid_arena, None, 4);
        let full = super::pager_ring_over(mid_arena, None, 4);
        assert!(r0 <= cap && cap < full, "{label}: {r0} <= {cap} < {full}");
        let over = assert_minimal(mid_arena, None, 4, cap, label);
        assert!(
            over > 0 && over < full,
            "{label}: {over} strictly between 0 and {full}"
        );
        assert_eq!(
            super::pager_ring_vram_bytes(mid_arena + over, None, 4, cap, false),
            0,
            "{label}: at arena + over the ring must have crossed into host RAM"
        );
    }

    // Below the crossover on the same 512 MiB BAR (`full <= cap`): stays in VRAM at `full`.
    let small_arena = 2 * GIB;
    let small_full = super::pager_ring_over(small_arena, None, 4);
    assert!(small_full <= 512 * MIB);
    assert_eq!(
        assert_minimal(small_arena, None, 4, 512 * MIB, "mid-BAR below crossover"),
        small_full
    );
}

/// A device whose driver lowers the staging heap's budget by what is placed in it charges
/// twice for every counted ring byte ([`infr_vulkan::VulkanBackend::staging_ring_doubled`]),
/// so a paged or dense-streaming fit holds back twice the ring the pager allocates. The
/// holdback is that charge at its own fixed point, not twice the single price: the ring grows
/// with the grant, so doubling moves the grant the charge settles at.
#[test]
fn a_doubled_staging_ring_is_held_at_twice_its_bytes() {
    const MIB: u64 = 1 << 20;
    const GIB: u64 = 1 << 30;
    let mx550_cap = 246 * MIB;
    // An explicit ring is the same bytes at any grant, so the charge is its price outright.
    let ring_128 = Some(infr_core::SizeSpec::Bytes(128 * MIB));
    assert_eq!(
        super::pager_ring_vram_bytes(512 * MIB, ring_128, 4, mx550_cap, false),
        128 * MIB
    );
    assert_eq!(
        super::pager_ring_vram_bytes(512 * MIB, ring_128, 4, mx550_cap, true),
        256 * MIB,
        "a counted ring on a heap the driver charges twice costs twice"
    );
    assert_eq!(
        assert_ring_holdback_minimal(512 * MIB, ring_128, 4, mx550_cap, false, "single charge"),
        128 * MIB
    );
    assert_eq!(
        assert_ring_holdback_minimal(512 * MIB, ring_128, 4, mx550_cap, true, "doubled charge"),
        256 * MIB,
        "the paged fit holds back the doubled ring, and one byte less does not cover it"
    );

    // A ring that spills to host RAM is uncounted, so there is nothing on the heap to charge.
    let ring_256 = Some(infr_core::SizeSpec::Bytes(256 * MIB));
    assert_eq!(
        super::pager_ring_vram_bytes(512 * MIB, ring_256, 4, mx550_cap, true),
        0
    );
    assert_eq!(
        assert_ring_holdback_minimal(512 * MIB, ring_256, 4, mx550_cap, true, "spilled ring"),
        0
    );

    // An unset ring is its grant's eighth (above a 2 GiB grant): `over = charge(ring(arena +
    // over))` has the fixed point `arena / 7` at one charge and `arena / 3` at two, so the
    // doubled holdback is above twice the single one rather than equal to it.
    let arena = 2 * GIB;
    let cap = 8 * GIB;
    let single =
        assert_ring_holdback_minimal(arena, None, 4, cap, false, "unset ring, single charge");
    let doubled =
        assert_ring_holdback_minimal(arena, None, 4, cap, true, "unset ring, doubled charge");
    assert!(
        single.abs_diff(arena / 7) < MIB,
        "the single charge settles at {single}, not the {}-byte fixed point",
        arena / 7
    );
    assert!(
        doubled.abs_diff(arena / 3) < MIB,
        "the doubled charge settles at {doubled}, not the {}-byte fixed point",
        arena / 3
    );
    assert!(
        doubled > 2 * single,
        "the doubled holdback {doubled} is not above twice the single one ({single})"
    );

    // Just below the crossover (`full <= cap < doubled`) the doubled charge walks past the
    // unpriced fixed point before the ring crosses, so the holdback is the crossing and not
    // that fixed point: at one ring's bytes a doubled charge is not covered.
    let cap = 512 * MIB;
    let arena = 6 * cap + cap / 2;
    let full = super::pager_ring_over(arena, None, 4);
    assert!(
        full <= cap && super::pager_ring_bytes(arena, None, 4) <= cap,
        "the test's arena must start inside the BAR: {full} against {cap}"
    );
    let doubled =
        assert_ring_holdback_minimal(arena, None, 4, cap, true, "crossing past the fixed point");
    assert!(
        doubled > full,
        "the doubled holdback {doubled} is not past the {full}-byte unpriced ring"
    );
    assert_eq!(
        super::pager_ring_vram_bytes(arena + doubled, None, 4, cap, true),
        0,
        "at the holdback the ring must have crossed into host RAM"
    );
}

/// `dense_stream_pool_slots` reserves every pool's floor before splitting excess, so
/// heterogeneous pools never overshoot `budget` when `budget >= dense_stream_floor(pools)`.
#[test]
fn dense_stream_pool_slots_reserves_floors_before_sharing_excess() {
    const MIB: usize = 1 << 20;
    // Small-stride/many-block pool beside a large-stride/few-block pool: a naive proportional
    // split followed by clamping up to the floor gives the small pool >10 slots and overshoots
    // a tight budget.
    let pools = vec![(DType::Q4K, MIB, 20), (DType::Q6K, 10 * MIB, 2)];
    let floor = super::dense_stream_floor(&pools);
    assert_eq!(floor, (22 * MIB) as u64);

    for budget in [floor, floor + 3 * MIB as u64, (40 * MIB) as u64] {
        let slots = super::dense_stream_pool_slots(&pools, budget);
        let alloc: u64 = pools
            .iter()
            .zip(&slots)
            .map(|(&(_, stride, nb), &n)| {
                assert!(n >= super::dense_stream_floor_slots(nb) && n <= nb);
                (stride * n) as u64
            })
            .sum();
        assert!(
            alloc <= budget,
            "budget {budget}: floor-first split allocated {alloc} > {budget} ({slots:?})"
        );
    }
}

/// Segments are runs of whole consecutive chunks of at most `max_rows` rows, a chunk taller
/// than that alone, every chunk in exactly one, in order.
#[test]
fn layer_major_segments_take_whole_chunks_up_to_the_cap() {
    let chunks = [(0, 37), (37, 74), (74, 111), (111, 148), (148, 150)];
    assert_eq!(super::layer_major_segments(&chunks, usize::MAX), vec![0..5]);
    assert_eq!(
        super::layer_major_segments(&chunks, 80),
        vec![0..2, 2..5],
        "two 37-row chunks fit 80 rows, a third does not; 37 + 37 + 2 do"
    );
    assert_eq!(
        super::layer_major_segments(&chunks, 74),
        vec![0..2, 2..4, 4..5],
        "a segment may fill the cap exactly"
    );
    assert_eq!(
        super::layer_major_segments(&chunks, 10),
        vec![0..1, 1..2, 2..3, 3..4, 4..5],
        "a chunk taller than the cap is a segment alone"
    );
    assert!(super::layer_major_segments(&[], 10).is_empty());
}

/// The automatic segment holds what [`super::LAYER_MAJOR_CARRY_BYTES`] carries: at DeepSeek
/// V4-Flash's geometry (`n_embd` 4096, four hyper-connection streams) a row costs the four
/// streams and the embedded input row in f32 plus its id and position, 81 928 bytes, so a
/// GiB holds 13 105 rows. Every other family carries the whole prompt unless
/// `paging.layer_major_rows` says otherwise, and that setting wins on V4 too.
#[test]
fn layer_major_segments_carry_one_gib_at_v4_flash_geometry() {
    let v4 = Config {
        deepseek4: true,
        hc_mult: 4,
        n_embd: 4096,
        ..Config::default()
    };
    assert_eq!(super::layer_major_row_bytes(&v4), 5 * 4096 * 4 + 8);
    let ec = EngineConfig::default();
    assert_eq!(super::layer_major_segment_rows(&ec, &v4), 13_105);
    let dense = Config {
        n_embd: 4096,
        ..Config::default()
    };
    assert_eq!(super::layer_major_segment_rows(&ec, &dense), usize::MAX);
    let mut capped = EngineConfig::default();
    capped.paging.layer_major_rows = Some(512);
    assert_eq!(super::layer_major_segment_rows(&capped, &v4), 512);
    assert_eq!(super::layer_major_segment_rows(&capped, &dense), 512);
    let min = super::HOST_LAYER_MAJOR_MIN_ROWS;
    assert!(super::host_layer_major(&v4, min, false));
    assert!(super::host_layer_major(&v4, 1024, false));
    assert!(!super::host_layer_major(&v4, min - 1, false));
    assert!(!super::host_layer_major(&v4, 32, false));
    assert!(!super::host_layer_major(&dense, 1024, false));
    // A request sharing the backend (`infr serve --parallel`) keeps chunk-major at any height,
    // its own parallel chunk height included.
    let parallel = super::ubatch_rows_parallel(&ec);
    assert!(!super::host_layer_major(&v4, parallel, true));
    assert!(!super::host_layer_major(&v4, 1024, true));
}

/// The per-prompt half of the layer-major gate: auto runs it only where it can save a read
/// (several chunks over a cache that cannot hold every block), and `true` forces it anyway.
#[test]
fn layer_major_runs_only_where_it_saves_a_read() {
    let with = |lm: Option<bool>| EngineConfig {
        paging: infr_core::config::PagingCfg {
            layer_major: lm,
            ..Default::default()
        },
        ..Default::default()
    };
    let auto = with(None);
    // (wanted, chunks, holds every block) -> layer-major
    let cases = [
        ((true, 1, false), false),
        ((true, 1, true), false),
        ((true, 3, true), false),
        ((true, 3, false), true),
        ((false, 3, false), false),
    ];
    for ((wanted, n, holds), want) in cases {
        assert_eq!(
            super::layer_major_this_prompt(&auto, wanted, n, holds),
            want,
            "auto: wanted={wanted} chunks={n} holds_every_block={holds}"
        );
    }
    let forced = with(Some(true));
    for (n, holds) in [(1, true), (1, false), (3, true)] {
        assert!(
            super::layer_major_this_prompt(&forced, true, n, holds),
            "paging.layer_major = true forces it (chunks={n}, holds={holds})"
        );
    }
    // `false` reaches here as not wanted (`layer_major_prefill` refuses it first).
    assert!(!super::layer_major_this_prompt(
        &with(Some(false)),
        false,
        3,
        false
    ));
}

/// **Drift guard, the rung half.** The shared `ubatch_candidates` ladder exists so
/// the context-fit math and the placement sweep settle on the SAME prefill chunk. They only do
/// while both budget against the same ceiling: with the sweep on `vram.available` and the fit
/// math on `alloc_room()`, gemma-3-12b @131072 was validated at one rung and placed at a taller
/// one (the reported case). Re-derives the expected rung from the primitives — weights + KV +
/// reserve against `xtx_room()` — rather than from the function under test.
#[test]
fn fit_math_and_placement_pick_the_same_rung() {
    let _scope = PlacementScope::enter(std::sync::Arc::new(PlacementPins::default()));
    let cfg = gemma3_12b();
    let ec = EngineConfig::default();
    let vram = xtx(XTX_FREE);
    let (k, v) = (DType::F16, DType::F16);
    let cands = super::ubatch_candidates(&ec);
    let need = |ctx: usize, ub: usize| {
        GEMMA3_12B_WEIGHTS
            + super::kv_bytes_estimate_fmt(&cfg, ctx, true, ub, super::KvAlign::NONE, k, v)
            + super::dense_act_reserve_at(&cfg, ctx, ub)
    };
    let expect_rung = |ctx: usize| {
        cands
            .iter()
            .copied()
            .find(|&ub| need(ctx, ub) <= xtx_room())
    };

    // A shape where the ladder is genuinely WALKED — otherwise "they agree" would be satisfied
    // by both picking the default rung and the guard would prove nothing. Derived, not
    // hardcoded: the heaviest weights that still fit at the 512-row rung, which by construction
    // cannot fit at 1024. (The reported gemma-3-12b @131072 case no longer needs a shorter rung
    // at all — the measured reserve is small enough that the default chunk holds it — so the
    // agreement is checked here and the trained-window outcome in
    // `kv_fit_walks_the_placement_chunk_ladder_gemma3_12b`.)
    let want = cfg.n_ctx_train;
    let heavy = xtx_room()
        - super::kv_bytes_estimate_fmt(&cfg, want, true, 512, super::KvAlign::NONE, k, v)
        - super::dense_act_reserve_at(&cfg, want, 512);
    let need_heavy = |ub: usize| {
        heavy
            + super::kv_bytes_estimate_fmt(&cfg, want, true, ub, super::KvAlign::NONE, k, v)
            + super::dense_act_reserve_at(&cfg, want, ub)
    };
    assert!(need_heavy(1024) > xtx_room(), "the default chunk must miss");
    assert!(
        need_heavy(512) <= xtx_room(),
        "…and the 512-row rung must save it"
    );
    assert_eq!(
        super::dense_resident_rung(&cfg, &ec, heavy, &vram, want, super::KvAlign::NONE, k, v),
        Some(512),
        "placement must settle on the rung the fit math priced"
    );

    // And at the exact boundary the fit math hands out: placement takes it resident, and one
    // token past it neither of them accepts.
    let fit = super::kv_fit_ctx_for(
        &cfg,
        &ec,
        GEMMA3_12B_WEIGHTS,
        &vram,
        super::KvAlign::NONE,
        k,
        v,
    )
    .expect("has KV");
    assert_eq!(
        super::dense_resident_rung(
            &cfg,
            &ec,
            GEMMA3_12B_WEIGHTS,
            &vram,
            fit,
            super::KvAlign::NONE,
            k,
            v
        ),
        expect_rung(fit),
    );
    assert!(
        super::dense_resident_rung(
            &cfg,
            &ec,
            GEMMA3_12B_WEIGHTS,
            &vram,
            fit,
            super::KvAlign::NONE,
            k,
            v
        )
        .is_some(),
        "the advertised context must be one placement can hold resident"
    );
    assert_eq!(
        super::dense_resident_rung(
            &cfg,
            &ec,
            GEMMA3_12B_WEIGHTS,
            &vram,
            fit + 1,
            super::KvAlign::NONE,
            k,
            v
        ),
        None,
        "one token past the advertised context must miss at EVERY rung — a placement that \
         still says yes here is budgeting against a wider ceiling than the fit math"
    );
}

/// The refuse rung's input: when the weights leave no usable room, the fit reports the honest
/// small number (possibly `0`) rather than a floored 1024 that reads as "a session fits".
/// `clamp_default_ctx` turns that into an error naming the numbers; that half needs a live
/// backend, so it is only exercised by the GPU tests.
#[test]
fn kv_fit_reports_below_the_floor_instead_of_pretending() {
    let _scope = PlacementScope::enter(std::sync::Arc::new(PlacementPins::default()));
    let cfg = gemma3_12b();
    let ec = EngineConfig::default();
    // Weights fill the card: room left is under the 256 MiB fixed activation reserve alone.
    let fit = super::kv_fit_ctx_for(
        &cfg,
        &ec,
        xtx_room() - 64 * 1024 * 1024,
        &xtx(XTX_FREE),
        super::KvAlign::NONE,
        DType::F16,
        DType::F16,
    )
    .expect("has KV");
    assert!(
        fit < super::MIN_SESSION_CTX,
        "must report the real (unusable) fit, got {fit}"
    );
}

/// A pure recurrent-state arch has no per-token KV to size — `None`, not `0`, so callers keep
/// the trained window instead of clamping to nothing.
#[test]
fn kv_fit_is_none_without_a_per_token_cache() {
    let _scope = PlacementScope::enter(std::sync::Arc::new(PlacementPins::default()));
    let cfg = Config {
        n_layer: 24,
        n_ctx_train: 32768,
        ..Default::default() // n_kv == head_dim == 0
    };
    assert!(super::kv_fit_ctx_for(
        &cfg,
        &EngineConfig::default(),
        1 << 30,
        &xtx(XTX_FREE),
        super::KvAlign::NONE,
        DType::F16,
        DType::F16,
    )
    .is_none());
}

/// A host with memory to spare for any cache these tests spill, handed to the re-clamp in
/// place of the machine's own reading: what is under test is the device-side rule, and a
/// runner short of memory would otherwise be refused by [`super::refuse_unhostable_kv`].
const ROOMY_HOST: Option<u64> = Some(1 << 40);

/// A `Backend` that reports nothing but a name and a live allocation budget — enough to drive
/// [`super::reclamp_ctx_to_live_room`], which touches no other method. `room: None` stands in
/// for the CPU/Metal backends, which have no budget to report.
struct RoomOnly {
    room: Option<u64>,
    /// What it reports for `Backend::post_kv_reserve`; `None` falls back to the seam's
    /// generic default, as a backend without a live device does.
    post_kv_reserve: Option<u64>,
    name: &'static str,
    /// Whether it reports its weights streamed (`Backend::dense_paged`).
    streamed: bool,
    /// Whether it reports the KV spill armed (`Backend::kv_spill_armed`).
    armed: bool,
    /// Whether it reports the packed int8 dot (`Capabilities::i8_dot`).
    caps_i8_dot: bool,
    /// What it reports for `Backend::moe_experts_int8`; `None` = no tuning layer.
    moe_experts: Option<bool>,
    /// What it holds back that a release returns (`Backend::device_reclaimable`).
    held: Option<Held>,
}

/// What a [`RoomOnly`] holds that nothing uses: an `estimate` it reports, and the `returned`
/// bytes of room its release gives, which a driver can make more than the estimate.
struct Held {
    estimate: u64,
    returned: u64,
    released: std::sync::atomic::AtomicBool,
}

impl RoomOnly {
    /// A backend no KV-format pin applies to.
    fn new(room: Option<u64>) -> Self {
        Self {
            room,
            post_kv_reserve: None,
            name: "room-only",
            streamed: false,
            armed: false,
            caps_i8_dot: false,
            moe_experts: None,
            held: None,
        }
    }

    /// A backend named as Vulkan.
    fn vulkan(room: u64) -> Self {
        Self {
            room: Some(room),
            post_kv_reserve: None,
            name: "vulkan",
            streamed: false,
            armed: false,
            caps_i8_dot: false,
            moe_experts: None,
            held: None,
        }
    }

    /// This backend reporting the packed int8 dot.
    fn with_i8_dot(self, i8_dot: bool) -> Self {
        Self {
            caps_i8_dot: i8_dot,
            ..self
        }
    }

    /// This backend reporting `moe.int8_experts` (`None` = no tuning layer).
    fn with_moe_experts(self, experts: Option<bool>) -> Self {
        Self {
            moe_experts: experts,
            ..self
        }
    }

    /// This backend with the spill armed or not.
    fn armed(self, armed: bool) -> Self {
        Self { armed, ..self }
    }

    /// This backend reporting `reserve` as the device memory it commits after the KV cache
    /// (`Backend::post_kv_reserve`, `memory.post_kv_reserve_mib`).
    fn reserved(self, reserve: u64) -> Self {
        Self {
            post_kv_reserve: Some(reserve),
            ..self
        }
    }

    /// This backend holding `estimate` bytes it reports as reclaimable, whose release returns
    /// `returned` bytes of room.
    fn holding(self, estimate: u64, returned: u64) -> Self {
        Self {
            held: Some(Held {
                estimate,
                returned,
                released: std::sync::atomic::AtomicBool::new(false),
            }),
            ..self
        }
    }

    /// [`RoomOnly::vulkan`] reporting its weights streamed.
    fn streaming(room: u64) -> Self {
        Self {
            streamed: true,
            ..Self::vulkan(room)
        }
    }
}

impl infr_core::backend::Backend for RoomOnly {
    fn name(&self) -> &str {
        self.name
    }
    fn capabilities(&self) -> infr_core::backend::Capabilities {
        infr_core::backend::Capabilities {
            i8_dot: self.caps_i8_dot,
            ..Default::default()
        }
    }
    fn alloc(
        &self,
        _bytes: usize,
        _usage: infr_core::backend::BufferUsage,
    ) -> infr_core::Result<Box<dyn infr_core::backend::Buffer>> {
        unreachable!("the re-clamp allocates nothing")
    }
    fn upload(&self, _dst: &dyn infr_core::backend::Buffer, _src: &[u8]) -> infr_core::Result<()> {
        unreachable!("the re-clamp uploads nothing")
    }
    fn download(
        &self,
        _src: &dyn infr_core::backend::Buffer,
        _dst: &mut [u8],
    ) -> infr_core::Result<()> {
        unreachable!("the re-clamp downloads nothing")
    }
    fn compile(
        &self,
        _graph: &infr_core::graph::Graph,
    ) -> infr_core::Result<Box<dyn infr_core::backend::Plan>> {
        unreachable!("the re-clamp compiles nothing")
    }
    fn execute(
        &self,
        _plan: &dyn infr_core::backend::Plan,
        _bindings: &infr_core::backend::Bindings,
    ) -> infr_core::Result<()> {
        unreachable!("the re-clamp executes nothing")
    }
    fn sync(&self) -> infr_core::Result<()> {
        Ok(())
    }
    fn device_alloc_room(&self) -> Option<u64> {
        let returned = self.held.as_ref().map_or(0, |h| {
            if h.released.load(std::sync::atomic::Ordering::SeqCst) {
                h.returned
            } else {
                0
            }
        });
        self.room.map(|room| room + returned)
    }
    fn device_reclaimable(&self) -> Option<u64> {
        let held = self.held.as_ref()?;
        let released = held.released.load(std::sync::atomic::Ordering::SeqCst);
        Some(if released { 0 } else { held.estimate })
    }
    fn release_reclaimable(&self) {
        if let Some(held) = &self.held {
            held.released
                .store(true, std::sync::atomic::Ordering::SeqCst);
        }
    }
    fn post_kv_reserve(&self) -> Option<u64> {
        self.post_kv_reserve
    }
    fn moe_experts_int8(&self) -> Option<bool> {
        self.moe_experts
    }
    fn dense_paged(&self) -> bool {
        self.streamed
    }
    fn kv_spill_armed(&self) -> bool {
        self.armed
    }
}

/// The room a spill is priced from is read after the backend has given back what it holds
/// where the cache can spill, and not before: the release returns more than the estimate, so a
/// reading taken ahead of it prices fewer buffers in device memory than the placement keeps.
/// Where nothing can spill, nothing is released and the estimate is carried as it was.
#[test]
fn the_placement_room_is_read_after_the_release_where_the_cache_can_spill() {
    let (room, estimate, returned) = (400 << 20, 4 << 20, 12 << 20);
    let be = RoomOnly::vulkan(room).holding(estimate, returned);
    let (read_room, read_reclaimable) = super::placement_room(&be, false);
    assert_eq!(
        (read_room, read_reclaimable),
        (Some(room), Some(estimate)),
        "a cache that cannot spill releases nothing"
    );

    let (read_room, read_reclaimable) = super::placement_room(&be, true);
    assert_eq!(
        (read_room, read_reclaimable),
        (Some(room + returned), Some(0)),
        "the release comes before the readings, and what it returned is room"
    );
}

/// The post-load re-clamp only ever SHRINKS, and only a context the session chose. Each arm is
/// a decision someone could quietly invert: a backend that cannot report a budget must leave
/// the window alone (CPU/Metal), a roomy device must not touch it, a tight one must cut it to
/// something that fits its OWN measured budget, and a user-pinned `--ctx` is documented as
/// verbatim — the alloc-time guard is its backstop, not this.
#[test]
fn reclamp_only_shrinks_and_never_a_pinned_ctx() {
    let _scope = PlacementScope::enter(std::sync::Arc::new(PlacementPins::default()));
    let cfg = gemma3_12b();
    let ec = EngineConfig::default();
    let (k, v) = (DType::F16, DType::F16);
    let want = 32768;
    let call = |be: &dyn infr_core::backend::Backend, ec: &EngineConfig| {
        let live = super::reclamp_ctx_to_live_room(be, &cfg, ec, want, k, v).expect("reclamp");
        assert_eq!(
            (live.k_fmt, live.v_fmt),
            (k, v),
            "a backend with a room is refused alike"
        );
        assert!(!live.spilled, "nothing spills without kv.overflow");
        live.ctx
    };

    // No budget to report: the caller's window survives untouched.
    assert_eq!(call(&RoomOnly::new(None), &ec), want);

    // Roomy: the fit is past `want`, so the window is kept rather than raised.
    let roomy = super::kv_bytes_estimate_fmt(&cfg, want, true, 1024, super::KvAlign::NONE, k, v)
        + super::dense_act_reserve_at(&cfg, want, 1024)
        + super::POST_KV_DEVICE_RESERVE
        + (1 << 30);
    assert_eq!(call(&RoomOnly::new(Some(roomy)), &ec), want);

    // Tight: cut, and cut to a window that really fits the budget it was given.
    let tight = roomy / 3;
    let got = call(&RoomOnly::new(Some(tight)), &ec);
    assert!(got < want, "a tight device must shrink the window: {got}");
    let ub = super::ubatch_rows(&ec);
    let need = super::kv_bytes_estimate_fmt(&cfg, got, true, ub, super::KvAlign::NONE, k, v)
        + super::dense_act_reserve_at(&cfg, got, ub);
    assert!(
        need <= tight - super::POST_KV_DEVICE_RESERVE,
        "the clamped window must fit the measured budget: {need} > {tight}"
    );

    // Pinned by the user: honored verbatim, however tight the device is.
    let pinned = EngineConfig {
        device: infr_core::config::DeviceCfg {
            ctx: Some(infr_core::SizeSpec::Bytes(want as u64)),
            ..Default::default()
        },
        ..Default::default()
    };
    assert_eq!(call(&RoomOnly::new(Some(tight)), &pinned), want);

    // Not one token fits: refused with the measured room, not handed on as a context of 0
    // for the request to overflow later ("exceeds the session KV capacity 0").
    let err = super::reclamp_ctx_to_live_room(
        &RoomOnly::new(Some(super::POST_KV_DEVICE_RESERVE)),
        &cfg,
        &ec,
        want,
        k,
        v,
    )
    .expect_err("a room holding only the driver reserve must refuse");
    let msg = err.to_string();
    assert!(
        msg.contains("does not fit") && msg.contains("0.25 GiB allocatable"),
        "{msg}"
    );
}

/// The post-KV reserve the backend's snapshot carries is the one the post-load fit holds back
/// (`memory.post_kv_reserve_mib`, `Backend::post_kv_reserve`), not the generic default and not
/// nothing: the window is served against `room - reserve` exactly. The bytes the run then
/// allocates leave no more than that reserve free, so the allocator guard — which refuses once
/// the driver's own later memory takes the free figure that far down — is spending it, and one
/// byte past it is the overcommit the reserve exists to prevent. A reserve that undercuts the
/// driver's real later use is a window this leaves nothing for.
#[test]
fn the_fit_holds_back_the_devices_post_kv_reserve() {
    let cfg = gemma3_12b();
    let ec = EngineConfig::default();
    let (k, v) = (DType::F16, DType::F16);
    let want = cfg.n_ctx_train;
    let align = super::KvAlign::NONE;
    let room = 1 << 30;
    // Neither zero nor the generic default: serving with either instead of the device's own
    // reserve moves the window (a larger reserve cuts it, zero raises it).
    let reserve = 96 << 20;
    assert_ne!(reserve, super::POST_KV_DEVICE_RESERVE);
    let serve = |reserve: u64| {
        let _scope = PlacementScope::enter(std::sync::Arc::new(PlacementPins::default()));
        let be = RoomOnly::vulkan(room).reserved(reserve);
        let live =
            super::reclamp_ctx_with_host(&be, &cfg, &ec, want, k, v, ROOMY_HOST).expect("reclamp");
        (live.ctx, super::ubatch_rows(&ec))
    };
    let (with, ub) = serve(reserve);
    let (without, _) = serve(0);
    assert!(
        with >= super::MIN_SESSION_CTX,
        "a room this size must serve a usable window, got {with}"
    );
    assert!(
        with < without,
        "the reserve must hold context back: {with} with {reserve} bytes, {without} without"
    );
    // The exact fit against the budget the reserve leaves.
    let fit_at = |budget: u64| {
        super::kv_fit_ctx_in_budget(
            &cfg,
            &ec,
            budget,
            &super::ubatch_candidates(&ec),
            align,
            k,
            v,
        )
        .expect("an attention model")
    };
    assert_eq!(with, fit_at(room - reserve));
    assert_eq!(without, fit_at(room));
    // What the served session's own allocations take leaves no more than the reserve free.
    let need = super::kv_bytes_estimate_fmt(&cfg, with, true, ub, align, k, v)
        + super::dense_act_reserve_at(&cfg, with, ub)
        + super::forced_layer_major_bytes(&cfg, &ec, with, ub);
    assert!(
        need <= room - reserve,
        "the fit priced past the reserve: {need} > {}",
        room - reserve
    );
    assert!(
        need.saturating_add(reserve) <= room,
        "a driver growing by exactly the reserve must still fit: {need} + {reserve} > {room}"
    );
    assert!(
        need.saturating_add(reserve).saturating_add(1) > room,
        "the reserve is exactly what the fit leaves, so one byte more is an overcommit: \
         {need} + {reserve} + 1 <= {room}"
    );
}

/// `post_load_ctx` as it stood before B62's spill reached the explicit window (HEAD 21c005f6),
/// transcribed without the q8_0 rung the automatic-q8 removal took out, for the equivalence
/// check below.
fn post_load_ctx_before_b62(
    want: usize,
    explicit: bool,
    overflow: bool,
    fit: usize,
) -> super::CtxRung {
    use super::CtxRung::{Refuse, Serve, Spill};
    if fit >= want || explicit {
        return Serve(want);
    }
    let floor = want.min(super::MIN_SESSION_CTX);
    if fit >= floor {
        return Serve(fit);
    }
    if overflow {
        return Spill(floor);
    }
    Refuse
}

/// The re-clamp's rule is the one it was wherever the spill is not armed, over every window
/// and fit at and around each boundary (zero, the minimum, the window), both window
/// kinds; with the spill armed only an explicit window that does not fit changes, from
/// "served as asked" to "spilled as asked", the same window either way.
#[test]
fn post_load_ctx_changes_only_the_armed_explicit_spill() {
    use super::CtxRung::{Serve, Spill};
    let min = super::MIN_SESSION_CTX;
    let wants = [1, min / 2, min - 1, min, min + 1, 4 * min, 40 * min];
    let mut points: Vec<usize> = vec![0, 1, 2];
    for &w in &wants {
        points.extend([w.saturating_sub(1), w, w + 1]);
    }
    points.sort_unstable();
    points.dedup();
    let mut checked = 0usize;
    for &want in &wants {
        for &fit in &points {
            for explicit in [false, true] {
                for overflow in [false, true] {
                    let now = super::post_load_ctx(want, explicit, overflow, fit);
                    let was = post_load_ctx_before_b62(want, explicit, overflow, fit);
                    let case =
                        format!("want {want}, fit {fit}, explicit {explicit}, overflow {overflow}");
                    if overflow && explicit && fit < want {
                        assert_eq!((was, now), (Serve(want), Spill(want)), "{case}");
                    } else {
                        assert_eq!(now, was, "{case}");
                    }
                    checked += 1;
                }
            }
        }
    }
    assert!(checked > 400, "only {checked} cases checked");
}

/// A spilled session runs at the shortest chunk the ladder allows when `INFR_UBATCH` is not
/// pinned, and its reserve is priced there: where nothing fits at any height, a room holding
/// the reserve at that chunk opens spilled and pins the chunk, and a byte less is refused.
/// With the chunk pinned, the pinned height is the one priced.
#[test]
fn a_spilled_session_takes_the_shortest_chunk() {
    let cfg = gemma3_12b();
    let (k, v) = (DType::F16, DType::F16);
    let want = 8192;
    for pinned in [None, Some(512)] {
        let _scope = PlacementScope::enter(std::sync::Arc::new(PlacementPins::default()));
        let mut ec = EngineConfig::default();
        ec.kv.overflow = true;
        ec.device.ctx = Some(infr_core::SizeSpec::Bytes(want as u64));
        ec.device.ubatch = pinned;
        ec.device.ubatch_specified = pinned.is_some();
        let chunk = pinned.unwrap_or_else(|| {
            super::ubatch_candidates(&ec)
                .into_iter()
                .min()
                .expect("a ladder")
        });
        assert!(
            pinned.is_some() || chunk < super::ubatch_rows(&ec),
            "a ladder to walk"
        );
        let reserve =
            super::kv_spill_reserve(&cfg, &ec, want, chunk, false, super::POST_KV_DEVICE_RESERVE);
        let reclamp = |room: u64| {
            let be = RoomOnly::vulkan(room).armed(true);
            super::reclamp_ctx_with_host(&be, &cfg, &ec, want, k, v, ROOMY_HOST)
        };
        reclamp(reserve - 1).expect_err("a byte under the reserve at its chunk is refused");
        let live = reclamp(reserve).expect("the reserve at the spilled chunk opens");
        assert!(live.spilled, "pinned {pinned:?}: {live:?}");
        assert_eq!(super::ubatch_rows(&ec), chunk, "pinned {pinned:?}");
    }
}

/// After the load, a spilled session whose measured room is under the spill reserve it holds
/// is refused, naming the sizes, before a KV buffer is allocated; at the reserve it opens
/// spilled. Driven through the re-clamp with a backend that reports a chosen room
/// (`RoomOnly`), the test seam for "the weights landed just short": a real device cannot be
/// steered to a room within a byte of the reserve. Both kinds of window: an explicit one,
/// kept spilled, and an auto-sized one, spilled at the minimum.
#[test]
fn a_spilled_session_short_of_its_reserve_is_refused_after_the_load() {
    let _scope = PlacementScope::enter(std::sync::Arc::new(PlacementPins::default()));
    let cfg = gemma3_12b();
    let (k, v) = (DType::F16, DType::F16);
    let ub = 512;
    let want = 8192;
    for explicit in [true, false] {
        let mut ec = EngineConfig::default();
        ec.kv.overflow = true;
        ec.device.ubatch = Some(ub);
        ec.device.ubatch_specified = true;
        if explicit {
            ec.device.ctx = Some(infr_core::SizeSpec::Bytes(want as u64));
        }
        let ctx = if explicit {
            want
        } else {
            super::MIN_SESSION_CTX
        };
        let reserve =
            super::kv_spill_reserve(&cfg, &ec, ctx, ub, false, super::POST_KV_DEVICE_RESERVE);
        let reclamp = |room: u64| {
            let be = RoomOnly::vulkan(room).armed(true);
            super::reclamp_ctx_with_host(&be, &cfg, &ec, want, k, v, ROOMY_HOST)
        };
        let live = reclamp(reserve).expect("a room at the reserve opens spilled");
        assert_eq!(
            live,
            super::LiveCtx {
                ctx,
                k_fmt: k,
                v_fmt: v,
                spilled: true
            },
            "explicit {explicit}"
        );
        let err = reclamp(reserve - 1).expect_err("one byte under the reserve is refused");
        let msg = err.to_string();
        assert!(
            msg.contains(&format!("context {ctx} cannot be served")) && msg.contains("GiB"),
            "explicit {explicit}: the refusal names the window and the sizes: {msg}"
        );
    }
}

/// The least host room (bytes) for which `admits` says yes, found by bisection: `admits` must
/// be monotone in it, and say yes at 4 TiB.
fn least_host_room(admits: impl Fn(u64) -> bool) -> u64 {
    let (mut short, mut enough) = (0u64, 1u64 << 42);
    assert!(admits(enough), "some host room admits the session");
    while enough - short > 1 {
        let mid = short + (enough - short) / 2;
        if admits(mid) {
            enough = mid;
        } else {
            short = mid;
        }
    }
    enough
}

/// The re-clamp prices the spilled cache from the room after the backend gave back what it
/// holds, not from the estimate of it: a release that returns more than `reclaimable` said
/// leaves the host a smaller part to take. Driven with a backend whose release returns 12 MiB
/// against a 4 MiB estimate, at a room where those 8 MiB move a whole buffer between device
/// memory and system RAM: the host room that is just enough for the spilled part priced from
/// what the release returns admits the session, and is short for the one priced from the
/// estimate.
#[test]
fn the_reclamp_prices_its_spill_from_the_room_after_the_release() {
    const MIB: u64 = 1 << 20;
    let _scope = PlacementScope::enter(std::sync::Arc::new(PlacementPins::default()));
    let cfg = gemma3_12b();
    let (k, v) = (DType::F16, DType::F16);
    let (ub, want) = (512, 8192);
    let mut ec = EngineConfig::default();
    ec.kv.overflow = true;
    ec.device.ubatch = Some(ub);
    ec.device.ubatch_specified = true;
    ec.device.ctx = Some(infr_core::SizeSpec::Bytes(want as u64));
    let reserve =
        super::kv_spill_reserve(&cfg, &ec, want, ub, false, super::POST_KV_DEVICE_RESERVE);
    let admits = |be: &RoomOnly, host_free: u64| {
        super::reclamp_ctx_with_host(be, &cfg, &ec, want, k, v, Some(host_free)).is_ok()
    };
    let host_needed = |be: &RoomOnly| least_host_room(|host_free| admits(be, host_free));
    let (estimate, returned) = (4 * MIB, 12 * MIB);
    let mut moved = false;
    for step in 0..512 {
        let room = reserve + step * MIB;
        let from_estimate = host_needed(&RoomOnly::vulkan(room + estimate).armed(true));
        let from_release = host_needed(&RoomOnly::vulkan(room + returned).armed(true));
        if from_release >= from_estimate {
            continue;
        }
        moved = true;
        let holding = |room: u64| {
            RoomOnly::vulkan(room)
                .armed(true)
                .holding(estimate, returned)
        };
        assert!(
            admits(&holding(room), from_release),
            "room {room}: the host room that fits the spill priced after the release admits it"
        );
        assert!(
            !admits(&holding(room), from_release - 1),
            "room {room}: a byte less is short, so the price is the release's and not looser"
        );
        break;
    }
    assert!(
        moved,
        "a room where the release moves a buffer to the device"
    );
}

/// The forks' host check prices the forks' spill from the room after the backend gave back
/// what it holds, as the re-clamp does: with a release that returns 12 MiB against a 4 MiB
/// estimate, at a room where those 8 MiB move a whole buffer, the least host room that admits
/// the forks is the one priced after the release, and a byte less is refused.
#[test]
fn the_forks_check_prices_their_spill_from_the_room_after_the_release() {
    const MIB: u64 = 1 << 20;
    let _scope = PlacementScope::enter(std::sync::Arc::new(PlacementPins::default()));
    let cfg = gemma3_12b();
    let (k, v) = (DType::F16, DType::F16);
    let (ub, ctx) = (512, 8192);
    let mut ec = EngineConfig::default();
    ec.kv.overflow = true;
    let source = super::ForkSource {
        ctx,
        ubatch: ub,
        ring: true,
        k_fmt: k,
        v_fmt: v,
    };
    let reserve = super::kv_spill_reserve(&cfg, &ec, ctx, ub, false, super::POST_KV_DEVICE_RESERVE);
    let admits = |be: &RoomOnly, host_free: u64| {
        super::refuse_unhostable_forks_with_host(be, &cfg, &ec, source, 1, || Some(host_free))
            .is_ok()
    };
    let host_needed = |be: &RoomOnly| least_host_room(|host_free| admits(be, host_free));
    let (estimate, returned) = (4 * MIB, 12 * MIB);
    let base = reserve + super::logits_row_bytes(&cfg);
    let mut moved = false;
    for step in 0..1024 {
        let room = base + step * MIB;
        let from_estimate = host_needed(&RoomOnly::vulkan(room + estimate).armed(true));
        let from_release = host_needed(&RoomOnly::vulkan(room + returned).armed(true));
        if from_release >= from_estimate {
            continue;
        }
        moved = true;
        let holding = RoomOnly::vulkan(room)
            .armed(true)
            .holding(estimate, returned);
        assert!(
            admits(&holding, from_release),
            "room {room}: the host room that fits the forks priced after the release admits it"
        );
        let holding = RoomOnly::vulkan(room)
            .armed(true)
            .holding(estimate, returned);
        assert!(
            !admits(&holding, from_release - 1),
            "room {room}: a byte less is short, so the price is the release's and not looser"
        );
        break;
    }
    assert!(
        moved,
        "a room where the release moves a buffer to the device"
    );
}

/// Arming the spill changes no window the re-clamp serves: for an auto-sized session, every
/// room where the re-clamp without `kv.overflow` serves a window (in the session's formats or
/// in q8_0) gives the same window and formats with it, on a resident and on a streamed session,
/// over every `paging.layer_major` setting, with and without `kv.overflow_reserve_mb`; where
/// it refuses, the armed one spills the minimum or refuses. Rooms from below the minimum's
/// need to past the window's.
#[test]
fn arming_the_spill_serves_the_windows_it_served() {
    let cfg = gemma3_12b();
    let (k, v) = (DType::F16, DType::F16);
    let ub = 512;
    let want = 16384;
    let mut checked = 0usize;
    for streamed in [false, true] {
        for layer_major in [None, Some(true), Some(false)] {
            for margin in [None, Some(64)] {
                let config = |overflow: bool| {
                    let mut ec = EngineConfig::default();
                    ec.kv.overflow = overflow;
                    ec.kv.overflow_reserve_mb = margin;
                    ec.device.ubatch = Some(ub);
                    ec.device.ubatch_specified = true;
                    ec.paging.layer_major = layer_major;
                    ec
                };
                let (off, on) = (config(false), config(true));
                let ring = super::placement_ring(&cfg, &off, k, v);
                let need = |ctx: usize| {
                    super::kv_bytes_estimate_fmt(&cfg, ctx, ring, ub, super::KvAlign::NONE, k, v)
                        + super::dense_act_reserve_at(&cfg, ctx, ub)
                        + super::POST_KV_DEVICE_RESERVE
                };
                let (lo, hi) = (need(super::MIN_SESSION_CTX / 2), need(want) + (1 << 30));
                for i in 0..=48u64 {
                    let room = lo + (hi - lo) * i / 48;
                    let be = |armed: bool| {
                        let be = if streamed {
                            RoomOnly::streaming(room)
                        } else {
                            RoomOnly::vulkan(room)
                        };
                        be.armed(armed)
                    };
                    let case = format!(
                        "streamed {streamed}, layer_major {layer_major:?}, margin {margin:?}, \
                         room {room}"
                    );
                    // Each in its own placement scope, so the pins one makes are its own.
                    let reclamp = |armed: bool, ec: &EngineConfig| {
                        let _scope = PlacementScope::enter(Default::default());
                        super::reclamp_ctx_with_host(&be(armed), &cfg, ec, want, k, v, ROOMY_HOST)
                    };
                    let (was, now) = (reclamp(false, &off), reclamp(true, &on));
                    match was {
                        Ok(was) => assert_eq!(now.ok(), Some(was), "{case}"),
                        Err(_) => assert!(
                            now.as_ref()
                                .map_or(true, |l| l.spilled && l.ctx == super::MIN_SESSION_CTX),
                            "{case}: refused without the flag, {now:?} with it"
                        ),
                    }
                    checked += 1;
                }
            }
        }
    }
    assert!(checked > 500, "only {checked} rooms checked");
}

/// The spill is armed exactly when the flag is on, the device is not unified memory and its
/// driver reports a live budget: one of the eight cases.
#[test]
fn kv_spill_is_armed_only_with_a_live_budget_off_unified_memory() {
    for overflow in [false, true] {
        for unified in [false, true] {
            for live in [false, true] {
                assert_eq!(
                    infr_vulkan::kv_spill_armed(overflow, unified, live),
                    (overflow, unified, live) == (true, false, true),
                    "overflow {overflow}, unified {unified}, live budget {live}"
                );
            }
        }
    }
}

/// The KV refuse rung reads the spill flag it is handed where it read `kv.overflow` before:
/// with the flag off nothing changes, over buffers past, at and under the room, with and
/// without the guard, on either kind of device; with it on, only a unified-memory device (where
/// nothing spills) now refuses, and exactly what the rung refuses without the flag.
#[test]
fn kv_refuse_rung_reads_the_armed_spill() {
    let (k, v) = (DType::F16, DType::F16);
    let mib = 1usize << 20;
    let sizes = vec![(64 * mib, 64 * mib); 4];
    let need = 512 * (mib as u64);
    // `refuse_unallocatable_kv` as it stood at HEAD 21c005f6: whether it refused.
    let before = |room: Option<u64>, ec: &EngineConfig| {
        room.is_some_and(|r| !ec.kv.overflow && !ec.kernels.vulkan.no_vram_guard && need > r)
    };
    for room in [None, Some(0), Some(need - 1), Some(need), Some(need + 1)] {
        for overflow in [false, true] {
            for no_guard in [false, true] {
                for unified in [false, true] {
                    let mut ec = EngineConfig::default();
                    ec.kv.overflow = overflow;
                    ec.kernels.vulkan.no_vram_guard = no_guard;
                    let spill = infr_vulkan::kv_spill_armed(overflow, unified, true);
                    let refused = super::refuse_unallocatable_kv(
                        &ec,
                        spill,
                        &sizes,
                        room,
                        32768,
                        k,
                        v,
                        "here",
                        || None,
                    )
                    .is_err();
                    let case = format!(
                        "room {room:?}, overflow {overflow}, no guard {no_guard}, \
                         unified {unified}"
                    );
                    if overflow && unified {
                        let mut off = ec.clone();
                        off.kv.overflow = false;
                        assert_eq!(refused, before(room, &off), "{case}");
                    } else {
                        assert_eq!(refused, before(room, &ec), "{case}");
                    }
                }
            }
        }
    }
}

/// The backend's placement rule, buffer by buffer: a buffer stays in device memory exactly when
/// it, the reserve and one more buffer of its own size fit what is left (the placement's
/// granularity, [`infr_vulkan::kv_stays_in_vram`]), so at the boundary it stays and one byte
/// past it does not; one that does not fit goes to system RAM and a smaller one after it can
/// still stay; a reserve past the room keeps nothing. Exhaustive over small rooms, reserves and
/// buffer lists, against the rule written out longhand.
#[test]
fn kv_vram_bytes_keeps_the_reserve_free() {
    let none = infr_core::budget::SpillTally::default();
    let stays = |used, budget, reserve, c| {
        infr_vulkan::kv_stays_in_vram(used, budget, reserve, c, &none, None, c)
    };
    let vram = |list: &[u64], room, reserve| {
        infr_vulkan::kv_vram_bytes(list.iter().map(|&b| (b, b)), room, reserve, None)
    };
    assert!(stays(10, 100, 30, 30));
    assert!(!stays(10, 100, 30, 31));
    assert!(!stays(0, 100, u64::MAX, 1));
    assert!(!stays(u64::MAX, 100, 0, 1));
    assert_eq!(vram(&[60, 50, 10], 100, 30), 10);
    assert_eq!(vram(&[10, 20], 5, 10), 0);
    let sizes = [0u64, 1, 2, 3, 5];
    let mut lists: Vec<Vec<u64>> = vec![vec![]];
    for _ in 0..4 {
        let longer: Vec<Vec<u64>> = lists
            .iter()
            .filter(|l| l.len() == lists.last().map_or(0, |l| l.len()))
            .flat_map(|l| {
                sizes.iter().map(move |&b| {
                    let mut l = l.clone();
                    l.push(b);
                    l
                })
            })
            .collect();
        lists.extend(longer);
    }
    let mut checked = 0usize;
    for list in &lists {
        for room in 0..=12u64 {
            for reserve in 0..=6u64 {
                let mut left = room;
                let mut kept = 0;
                let mut last = 0;
                for &b in list {
                    if 2 * b + reserve <= left {
                        left -= b;
                        kept += b;
                        last = b;
                    }
                }
                let got = vram(list, room, reserve);
                assert_eq!(got, kept, "{list:?}, room {room}, reserve {reserve}");
                // Each buffer kept leaves the reserve and its own size free; a later, smaller
                // one kept after it leaves its own size instead.
                assert!(
                    got == 0 || room - got >= reserve + last,
                    "{list:?}, room {room}, reserve {reserve}: {got} kept"
                );
                checked += 1;
            }
        }
    }
    assert!(checked > 50_000, "only {checked} cases checked");
}

/// A spilled cache's split: device memory and system RAM add up to the cache as the device
/// commits it, a room with the reserve, the whole cache and one more buffer spare spills
/// nothing, a room at or below the reserve keeps nothing in device memory, every room in
/// between keeps the reserve and one buffer free, and n slots split as n caches one after
/// another.
#[test]
fn kv_spill_split_divides_the_cache_it_prices() {
    let cfg = gemma3_12b();
    let (k, v) = (DType::F16, DType::F16);
    let align = super::KvAlign {
        rows: KvRowAlign::always(1),
        commit: infr_core::backend::KvAllocCost::new(4096, 2 << 20, 1 << 20, 4096),
    };
    let ctx = 8192;
    let ub = 512;
    let total = |slots: u64| slots * super::kv_bytes_estimate_fmt(&cfg, ctx, true, ub, align, k, v);
    // The largest buffer's commitment: the room a placement keeps past the reserve for its
    // own granularity (`kv_stays_in_vram`).
    let largest = super::kv_slot_allocs(&cfg, ctx, true, ub, KvRowAlign::always(1), k, v)
        .map(|(a, b)| {
            align
                .commit
                .committed(a as u64)
                .max(align.commit.committed(b as u64))
        })
        .max()
        .unwrap_or(0);
    assert!(largest > 0);
    let reserve = 300 << 20;
    let split = |slots: usize, room: u64| {
        super::kv_spill_split(&cfg, ctx, true, ub, align, k, v, slots, room, reserve, None)
    };
    for slots in [1usize, 2, 3] {
        let whole = total(slots as u64);
        let all = split(slots, whole + reserve + largest);
        assert_eq!(
            all,
            super::KvSplit {
                vram: whole,
                host: 0
            },
            "{slots} slots"
        );
        assert!(
            split(slots, whole + reserve).host > 0,
            "{slots} slots: without the one buffer of placement granularity the last buffer \
             must spill"
        );
        assert!(split(slots, whole + reserve - 1).host > 0, "{slots} slots");
        for room in [0, 1, reserve - 1, reserve] {
            assert_eq!(
                split(slots, room),
                super::KvSplit {
                    vram: 0,
                    host: whole
                },
                "{slots} slots, room {room}"
            );
        }
        for i in 0..=64u64 {
            let room = reserve + whole * i / 64;
            let s = split(slots, room);
            assert_eq!(s.vram + s.host, whole, "{slots} slots, room {room}");
            assert!(
                room - s.vram >= reserve,
                "{slots} slots, room {room}: {s:?}"
            );
        }
    }
    // Two slots in twice the room of one keep at least what one keeps, and at most twice it.
    let one = split(1, reserve + total(1) / 2);
    let two = split(2, reserve + total(1));
    assert!(
        two.vram >= one.vram && two.vram <= 2 * one.vram + total(1),
        "{one:?} {two:?}"
    );
}

/// The diagnostic cap (`kv.overflow_vram_mb`) is part of the split as it is of the allocation:
/// on a device with room for the whole cache, the split keeps in device memory exactly the
/// buffers whose requested bytes, added in allocation order, stay within the cap (one that
/// would pass it goes to system RAM and a smaller one after it can still fit), priced at what
/// they commit; a cap of zero keeps nothing, none keeps everything. Every cap from zero past
/// the whole cache in steps, against the rule written out longhand.
#[test]
fn kv_spill_split_keeps_to_the_cap() {
    let cfg = gemma3_12b();
    let (k, v) = (DType::F16, DType::F16);
    let align = super::KvAlign {
        rows: KvRowAlign::always(1),
        commit: infr_core::backend::KvAllocCost::new(4096, 2 << 20, 1 << 20, 4096),
    };
    let (ctx, ub, reserve) = (8192, 512, 300u64 << 20);
    let buffers: Vec<u64> = super::kv_slot_allocs(&cfg, ctx, true, ub, KvRowAlign::always(1), k, v)
        .flat_map(|(a, b)| [a as u64, b as u64])
        .collect();
    let raw: u64 = buffers.iter().sum();
    let whole: u64 = buffers.iter().map(|&b| align.commit.committed(b)).sum();
    // One buffer of room past the reserve: the placement's granularity (`kv_stays_in_vram`).
    let largest = buffers
        .iter()
        .map(|&b| align.commit.committed(b))
        .max()
        .unwrap_or(0);
    let room = whole + reserve + largest;
    let split =
        |cap| super::kv_spill_split(&cfg, ctx, true, ub, align, k, v, 1, room, reserve, cap);
    assert_eq!(split(None).vram, whole);
    assert_eq!(split(Some(0)).vram, 0);
    for i in 0..=40u64 {
        let cap = raw * i / 32;
        let (mut placed, mut kept) = (0u64, 0u64);
        for &b in &buffers {
            if placed + b <= cap {
                placed += b;
                kept += align.commit.committed(b);
            }
        }
        let got = split(Some(cap));
        assert_eq!(got.vram, kept, "cap {cap}");
        assert_eq!(got.vram + got.host, whole, "cap {cap}");
    }
}

/// The spill reserve's terms at known values, on gemma-3-12b at 8192 tokens and a 512-row
/// chunk: the layer-major stream is 16 chunks of 512 rows of 3840 f32s (125 829 120 bytes)
/// where placement prices one — streamed unless `paging.layer_major` is off, resident only when
/// it is forced on — the generic driver's reserve, the margin `kv.overflow_reserve_mb` in
/// bytes, and the total their sum with the activation reserve: dropping any term from the
/// total, or pricing one where placement does not, fails.
#[test]
fn kv_spill_reserve_is_its_terms() {
    const LAYER_MAJOR: u64 = 125_829_120;
    let driver = super::POST_KV_DEVICE_RESERVE;
    let cfg = gemma3_12b();
    let (ctx, ub) = (8192, 512);
    let act = super::dense_act_reserve_at(&cfg, ctx, ub);
    assert!(act > 0);
    for (layer_major, margin, streamed, want_lm, want_margin) in [
        (None, None, false, 0, 0),
        (None, None, true, LAYER_MAJOR, 0),
        (Some(true), Some(64), false, LAYER_MAJOR, 67_108_864),
        (Some(true), Some(64), true, LAYER_MAJOR, 67_108_864),
        (Some(false), Some(0), false, 0, 0),
        (Some(false), Some(1), true, 0, 1_048_576),
    ] {
        let mut ec = EngineConfig::default();
        ec.paging.layer_major = layer_major;
        ec.kv.overflow_reserve_mb = margin;
        let case = format!("layer_major {layer_major:?}, margin {margin:?}, streamed {streamed}");
        let terms = super::kv_spill_reserve_terms(&cfg, &ec, ctx, ub, streamed, driver);
        assert_eq!(
            (terms.layer_major, terms.driver, terms.margin),
            (want_lm, driver, want_margin),
            "{case}"
        );
        assert_eq!(
            super::kv_spill_reserve(&cfg, &ec, ctx, ub, streamed, driver),
            act + want_lm + driver + want_margin,
            "{case}"
        );
    }
}

/// A spilled cache's system-RAM part is refused exactly when it exceeds what the host can spare
/// a run once `committed` (the weights' host tier) is off, by the headroom rule the repo's host
/// arenas follow (`infr_core::hostmem::spare_bytes`), and never by an arena's
/// worth-building floor: a small spilled part fits a small spare. Never when the host cannot
/// say. Expected values are written out for hosts with 4 and 64 GiB free, where the headroom is
/// half of what is free; then every boundary of the rule, from free memory at and around the
/// headroom's minimum, with and without a host tier; the refusal names the sizes.
#[test]
fn unhostable_kv_is_refused_past_what_a_run_may_take() {
    const GIB: u64 = 1 << 30;
    const MIB: u64 = 1 << 20;
    let (k, v) = (DType::F16, DType::F16);
    let split = |host: u64| super::KvSplit {
        vram: 7 * MIB,
        host,
    };
    let refused = |host: u64, free: u64, committed: u64| {
        super::refuse_unhostable_kv(4096, split(host), Some(free), committed, k, v).is_err()
    };
    // 4 GiB free leaves 2 GiB; with a 1800 MiB tier, 248 MiB: an 86 MB spill fits it.
    assert!(!refused(86_000_000, 4 * GIB, 1800 * MIB));
    assert!(!refused(248 * MIB, 4 * GIB, 1800 * MIB));
    assert!(refused(248 * MIB + 1, 4 * GIB, 1800 * MIB));
    // 64 GiB free leaves 32 GiB.
    assert!(!refused(32 * GIB, 64 * GIB, 0));
    assert!(refused(32 * GIB + 1, 64 * GIB, 0));
    let mut checked = 0usize;
    for free in [
        0,
        1,
        GIB,
        2 * GIB - 1,
        2 * GIB,
        2 * GIB + 1,
        3 * GIB,
        64 * GIB,
    ] {
        for committed in [0, MIB, GIB, 3 * GIB] {
            let spare = infr_core::hostmem::spare_bytes(free, committed);
            for host in [0, 1, spare.saturating_sub(1), spare, spare + 1, 4 * GIB] {
                assert!(
                    super::refuse_unhostable_kv(4096, split(host), None, committed, k, v).is_ok()
                );
                let got =
                    super::refuse_unhostable_kv(4096, split(host), Some(free), committed, k, v);
                assert_eq!(
                    got.is_err(),
                    host > spare,
                    "host part {host}, free {free}, committed {committed}, spare {spare}"
                );
                if let Err(e) = got {
                    let msg = e.to_string();
                    assert!(
                        msg.contains("context 4096") && msg.contains("GiB"),
                        "the refusal names the window and the sizes: {msg}"
                    );
                }
                checked += 1;
            }
        }
    }
    assert!(checked > 150, "only {checked} cases checked");
}

/// Plan 15 R0, the order system RAM is priced in for a streamed session whose cache spills
/// whole, through the function the dense placement prices it with ([`super::price_host_tier`]):
/// the spill first, then the weights' host tier from what it leaves, then the spill checked
/// beside the arena that tier is built with, all against one reading. 8 GiB available leaves 4
/// to spare; 6 GiB of weights page in 64 MiB blocks. An automatic tier beside a 3 GiB spill
/// takes the 1 GiB left and both load, where a tier sized first would take all 4. A spill past
/// the spare is refused, naming its size and the tier's. An explicit tier keeps exactly its
/// size, and a spill that does not fit beside it is refused naming both.
#[test]
fn a_spilled_cache_is_priced_before_the_weights_host_tier() {
    use infr_core::hostmem::ArenaPlan;
    const GIB: u64 = 1 << 30;
    const MIB: u64 = 1 << 20;
    let available = Some(8 * GIB);
    let classes = [(64 * MIB as usize, 96usize)];
    let auto = EngineConfig::default();
    let fixed = |b: u64| {
        let mut ec = EngineConfig::default();
        ec.paging.dram = Some(infr_core::SizeSpec::Bytes(b));
        ec
    };
    let price = |ec: &EngineConfig, host: u64| {
        let spill = super::StreamedSpill {
            ctx: 4096,
            split: super::KvSplit { vram: 0, host },
            k_fmt: DType::F16,
            v_fmt: DType::F16,
        };
        super::price_host_tier(ec, available, false, &classes, Some(spill))
    };
    let priced = price(&auto, 3 * GIB).expect("a 3 GiB spill beside an automatic tier");
    assert_eq!(
        (priced.plan, priced.arena, priced.kv_spill_host),
        (ArenaPlan::Take(GIB), GIB, 3 * GIB)
    );
    assert_eq!(priced.slots, vec![16]);
    // The spill uses all of the spare: the tier steps aside, and the spill still loads.
    let priced = price(&auto, 4 * GIB).expect("a spill of the whole spare");
    assert_eq!(priced.arena, 0, "{:?}", priced.plan);
    let msg = price(&auto, 4 * GIB + 1)
        .expect_err("a spill past the spare")
        .to_string();
    assert!(
        msg.contains("4.00 GiB of its") && msg.contains("0.00 GiB the weights' host tier"),
        "{msg}"
    );
    // An explicit tier keeps its size beside a spill that fits with it, and one that does not.
    let priced = price(&fixed(GIB), 3 * GIB).expect("a 3 GiB spill beside a 1 GiB tier");
    assert_eq!((priced.plan, priced.arena), (ArenaPlan::Take(GIB), GIB));
    let msg = price(&fixed(2 * GIB), 3 * GIB)
        .expect_err("a spill beside a 2 GiB tier")
        .to_string();
    assert!(
        msg.contains("3.00 GiB of its")
            && msg.contains("2.00 GiB the weights' host tier")
            && msg.contains("INFR_DRAM_CACHE"),
        "{msg}"
    );
    // No spill: the tier takes the half rule's whole spare.
    let priced = super::price_host_tier(&auto, available, false, &classes, None)
        .expect("no spill to refuse");
    assert_eq!(
        (priced.plan, priced.arena),
        (ArenaPlan::Take(4 * GIB), 4 * GIB)
    );
}

/// The post-load check credits the spill placement priced against its own reading
/// ([`super::refuse_unpriced_kv`]): placement read 8 GiB and sized an automatic tier of 1 GiB
/// beside a 3 GiB spill, leaving exactly the spill. A later reading 64 MiB lower refuses that
/// spill when it is checked whole, and loads it when the priced part is credited, as it does a
/// smaller one; growth past the priced part is checked on the later reading, with the tier and
/// the priced part held: none fits beside that lower reading, and on a reading of 10 GiB, which
/// leaves 1 GiB, a spill 1 GiB past the priced one loads and a byte more is refused, naming the
/// part beyond the priced one.
#[test]
fn the_post_load_check_credits_the_spill_placement_priced() {
    const GIB: u64 = 1 << 30;
    const MIB: u64 = 1 << 20;
    let (k, v) = (DType::F16, DType::F16);
    let (tier, priced) = (GIB, 3 * GIB);
    let lower = Some(8 * GIB - 64 * MIB);
    let split = |host| super::KvSplit { vram: 0, host };
    let check =
        |host, free, credit| super::refuse_unpriced_kv(4096, split(host), free, tier, credit, k, v);
    assert!(
        super::refuse_unhostable_kv(4096, split(priced), lower, tier, k, v).is_err(),
        "the later reading alone must refuse, or this tests nothing"
    );
    assert!(check(priced, lower, priced).is_ok());
    assert!(check(priced - GIB, lower, priced).is_ok());
    assert!(check(priced + 1, lower, priced).is_err());
    assert!(check(priced, lower, 0).is_err());
    let higher = Some(10 * GIB);
    assert!(check(priced + GIB, higher, priced).is_ok());
    let msg = check(priced + GIB + 1, higher, priced)
        .expect_err("a spill past what the later reading leaves")
        .to_string();
    assert!(
        msg.contains("4.00 GiB of its")
            && msg.contains("3.00 GiB of it was priced")
            && msg.contains("1.00 GiB beyond that"),
        "{msg}"
    );
    // No probe refuses nothing.
    assert!(check(priced + GIB, None, 0).is_ok());
}

/// The post-load rule, case by case: a window is never cut below the minimum —
/// `MIN_SESSION_CTX`, or the window itself when it asked for less — and below it the spill
/// keeps the minimum, else the refusal; a q8_0 cache is never a rung (a window the session's
/// own formats cannot hold is spilled or refused, not quantized). An explicit window is kept
/// as asked whatever fits: served without the spill armed, spilled with it when it does not
/// fit.
#[test]
fn post_load_ctx_never_serves_below_the_minimum() {
    use super::CtxRung::{Refuse, Serve, Spill};
    let min = super::MIN_SESSION_CTX;
    let post = super::post_load_ctx;
    // Fits, or set explicitly: as asked.
    assert_eq!(post(8192, false, false, 8192), Serve(8192));
    assert_eq!(post(8192, true, false, 0), Serve(8192));
    // Cut, down to the minimum and no further.
    assert_eq!(post(8192, false, false, 5000), Serve(5000));
    assert_eq!(post(8192, false, false, min), Serve(min));
    assert_eq!(post(8192, false, false, min - 1), Refuse);
    assert_eq!(post(8192, false, false, 64), Refuse);
    // A window below the minimum is its own minimum.
    assert_eq!(post(500, false, false, 500), Serve(500));
    assert_eq!(post(500, false, false, 499), Refuse);
    // The spill keeps the minimum, before the refusal.
    assert_eq!(post(8192, false, true, 64), Spill(min));
    assert_eq!(post(500, false, true, 64), Spill(500));
    // A fit above the minimum is still clamped, never spilled: the clamp comes first.
    assert_eq!(post(8192, false, true, 5000), Serve(5000));
    // An explicit window that does not fit is spilled as asked; one that fits is served.
    assert_eq!(post(8192, true, true, 64), Spill(8192));
    assert_eq!(post(8192, true, true, 8192), Serve(8192));
}

/// The pre-load ladder's order (B62): the clamp, then the spill, then the refusal, for a window
/// the session chose and one the user set, with `kv.overflow` off and on, in every room shape:
/// the window fits, fits only cut, fits only below the minimum, and fits nowhere. A q8_0 cache
/// is no rung: where f16 does not fit the answer is a clamp, a spill or a refusal, never a
/// lower precision.
#[test]
fn post_load_ctx_clamps_before_it_spills() {
    use super::CtxRung::{Refuse, Serve, Spill};
    let min = super::MIN_SESSION_CTX;
    let want = 8 * min;
    let pre = |explicit, overflow, fit| super::post_load_ctx(want, explicit, overflow, fit);
    // (room, f16 fit, [auto off, auto overflow, explicit off, explicit overflow]).
    let rooms = [
        ("fits", want, [Serve(want); 4]),
        (
            "fits only cut",
            5 * min,
            [Serve(5 * min), Serve(5 * min), Serve(want), Spill(want)],
        ),
        (
            "below the minimum",
            min / 2,
            [Refuse, Spill(min), Serve(want), Spill(want)],
        ),
        (
            "nothing fits",
            0,
            [Refuse, Spill(min), Serve(want), Spill(want)],
        ),
    ];
    for (room, fit, expect) in rooms {
        let got = [
            pre(false, false, fit),
            pre(false, true, fit),
            pre(true, false, fit),
            pre(true, true, fit),
        ];
        assert_eq!(
            got, expect,
            "{room}: [auto, auto + overflow, explicit, explicit + overflow]"
        );
    }
}

/// The order the default context takes its footprints in: the resident rung stands when it is
/// a window served or a spill that passes the room and host checks, even where a streamed
/// footprint would serve a window; only a refusal, or a resident spill that fails a check,
/// retakes the fit with the weights paged or streamed, and there a window served is taken as
/// it is and a spill is taken when it passes at the lighter footprint's own room.
#[test]
fn a_resident_spill_that_passes_beats_a_streamed_serve() {
    use super::CtxRung::{Refuse, Serve, Spill};
    let min = super::MIN_SESSION_CTX;
    let want = 8 * min;
    let resident_spill = super::post_load_ctx(want, false, true, 0);
    let resident_refuse = super::post_load_ctx(want, false, false, 0);
    assert_eq!((resident_spill, resident_refuse), (Spill(min), Refuse));
    let streamed_serve = super::post_load_ctx(want, false, true, 5 * min);
    assert_eq!(streamed_serve, Serve(5 * min));
    // A window the resident weights serve, or a resident spill that passes: no retake, so the
    // streamed serve is never reached.
    assert!(!super::retake_needed(Serve(want), false));
    assert!(!super::retake_needed(Serve(3 * min), false));
    assert!(!super::retake_needed(resident_spill, false));
    // A resident spill that fails the room or host check, or a refusal: retaken, and the
    // streamed serve is taken.
    assert!(super::retake_needed(resident_spill, true));
    assert!(super::retake_needed(resident_refuse, false));
    assert!(super::adopt_retake(streamed_serve, false));
    // Both spill: the retake's spill is taken only when it passes at its own footprint.
    assert!(super::adopt_retake(resident_spill, false));
    assert!(!super::adopt_retake(resident_spill, true));
    // A retake that refuses is never taken. The retake is fitted with the resident rung's own
    // spill flag, so a resident refusal (spill off) is never retaken into a spill: that pair
    // cannot occur and is not asserted.
    assert!(!super::adopt_retake(Refuse, false));
}

/// An `INFR_CACHE` percentage is of the allocatable room (plan 13 S3), not of the free figure the
/// guard keeps its headroom inside, nor of the device's total: on the reference box `100%` is
/// exactly the bytes the allocator can still hand out. An absolute size is taken as given.
#[test]
fn paging_cache_percentage_is_of_the_allocatable_room() {
    use infr_core::SizeSpec::{Bytes, Percent};
    let vram = xtx(XTX_FREE);
    assert!(vram.alloc_room() < vram.available && vram.available < vram.total);
    assert_eq!(super::paging_cache_budget(Percent(1.0), &vram), xtx_room());
    assert_eq!(
        super::paging_cache_budget(Percent(0.5), &vram),
        (xtx_room() as f64 * 0.5) as u64
    );
    assert_eq!(super::paging_cache_budget(Bytes(19 << 30), &vram), 19 << 30);
}

/// The re-clamp never lowers the KV precision: on a room where an f16 cache leaves less than
/// the minimum and a q8_0 one would not, a Vulkan session whose user set no format is refused
/// (it is not switched to q8_0 and nothing is pinned), with the way out named: a smaller
/// window, an explicit q8_0 cache, the CPU backend and the spill switch. A user who set q8_0
/// gets the window that holds.
#[test]
fn reclamp_never_switches_to_q8_on_its_own() {
    let cfg = gemma3_12b();
    let (f16, q8) = ((DType::F16, DType::F16), (DType::Q8_0, DType::Q8_0));
    let min = super::MIN_SESSION_CTX;
    let ec = EngineConfig::default();
    let cands = super::ubatch_candidates(&ec);
    let need = |(k, v): (DType, DType), ctx: usize| {
        cands
            .iter()
            .map(|&ub| {
                super::kv_bytes_estimate_fmt(&cfg, ctx, true, ub, super::KvAlign::NONE, k, v)
                    + super::dense_act_reserve_at(&cfg, ctx, ub)
            })
            .min()
            .expect("the ladder is not empty")
    };
    // Exactly the minimum in q8_0, which f16 cannot hold.
    let room = super::POST_KV_DEVICE_RESERVE + need(q8, min);
    assert!(
        need(f16, min) > need(q8, min),
        "f16 must miss where q8_0 holds"
    );
    let want = 32768;

    let _scope = PlacementScope::enter(std::sync::Arc::new(PlacementPins::default()));
    let msg =
        super::reclamp_ctx_to_live_room(&RoomOnly::vulkan(room), &cfg, &ec, want, f16.0, f16.1)
            .expect_err("f16 leaves less than the minimum and nothing lowers it")
            .to_string();
    for way_out in [
        "--ctx N / INFR_CTX=N",
        "INFR_KV_TYPE_K=q8_0",
        "INFR_DEV=cpu",
        "INFR_KV_OVERFLOW",
    ] {
        assert!(msg.contains(way_out), "{way_out} missing from: {msg}");
    }
    let msg =
        super::reclamp_ctx_to_live_room(&RoomOnly::new(Some(room)), &cfg, &ec, want, f16.0, f16.1)
            .expect_err("a backend with a room is refused alike")
            .to_string();
    assert!(msg.contains("INFR_KV_TYPE_K=q8_0"), "{msg}");

    // The user's own q8_0 cache is priced as such and holds the minimum.
    let mut user_q8 = EngineConfig::default();
    user_q8.kv.type_k = Some(DType::Q8_0);
    user_q8.kv.type_k_specified = true;
    user_q8.kv.type_v = Some(DType::Q8_0);
    user_q8.kv.type_v_specified = true;
    let live =
        super::reclamp_ctx_to_live_room(&RoomOnly::vulkan(room), &cfg, &user_q8, want, q8.0, q8.1)
            .expect("the user's q8_0 cache holds the minimum");
    assert_eq!((live.k_fmt, live.v_fmt), q8);
    assert!((min..want).contains(&live.ctx), "{}", live.ctx);
}

/// The arena floor's rounding goes the safe way: never above what the arena's first-fit
/// placement commits for the same units in any order (a fit priced with it never counts memory
/// the arena will not commit for them), never below the units' own rounded bytes, and equal to
/// the placement where the shared blocks pack whole — with the arena's blocks at their usual
/// floor and on a device whose `maxMemoryAllocationSize` caps them below it.
///
/// `first_fit` is a hand copy of `VulkanBackend::bda_weight_alloc`'s placement, cap included,
/// so a change there is not seen here; the GPU test `arena_commits_its_floor_for_a_model`
/// compares the floor with the real arena's blocks.
/// The pre-load fit prices a native EXL3 model as the runner uploads it: each linear unfused,
/// as its trellis and its two sign vectors, one scratch of the largest `W_hat` beside them, the
/// head dense. The dense modes keep the fused gate/up unit and price the dense weight.
#[test]
fn upload_units_price_native_exl3_as_it_is_uploaded() {
    let t = |name: &str, dtype, shape: &[usize], nbytes| infr_core::TensorInfo {
        name: name.into(),
        shape: shape.to_vec(),
        dtype,
        offset: 0,
        nbytes,
    };
    let tensors = vec![
        t(
            "blk.0.ffn_gate.weight",
            infr_core::DType::Exl3,
            &[256, 512],
            3 * 16384,
        ),
        t(
            "blk.0.ffn_up.weight",
            infr_core::DType::Exl3,
            &[256, 512],
            3 * 16384,
        ),
        t(
            "output.weight",
            infr_core::DType::Exl3,
            &[256, 1000],
            3 * 32000,
        ),
    ];
    let mut native = super::upload_units_of_tensors(
        &tensors,
        false,
        false,
        infr_core::Exl3Weights::Native,
        |_| true,
    );
    native.sort_unstable();
    let (trellis, sign_in, sign_out) = (3 * 16384, 256 * 4, 512 * 4);
    let mut want = vec![
        trellis,
        sign_in,
        sign_out,
        trellis,
        sign_in,
        sign_out,       // gate, up
        256 * 1000 * 2, // the head, dense F16
        256 * 512 * 2,  // one scratch
    ];
    want.sort_unstable();
    assert_eq!(native, want);
    // Dense, with gate and up fused into one unit and the trellises priced as dense weights.
    let mut dense = super::upload_units_of_tensors(
        &tensors,
        false,
        true,
        infr_core::Exl3Weights::DenseF16,
        |_| true,
    );
    dense.sort_unstable();
    assert_eq!(dense, vec![256 * 1000 * 2, 2 * 256 * 512 * 2]);
    // Only the kept tensors count, the scratch included.
    let only_head = super::upload_units_of_tensors(
        &tensors,
        false,
        false,
        infr_core::Exl3Weights::Native,
        |n| n == "output.weight",
    );
    assert_eq!(only_head, vec![256 * 1000 * 2]);
}

#[test]
fn weight_arena_floor_is_a_lower_bound_on_first_fit() {
    let mib = 1u64 << 20;
    // The arena's block floor (`BDA_BLOCK_MIN`), and the device caps tried: none that binds,
    // and one below the floor.
    let block_floor = 64 * mib;
    for max_alloc in [4096 * mib, 48 * mib] {
        let cost = infr_vulkan::WeightLoadCost {
            align: 256,
            block_min: block_floor.min(max_alloc),
            staging: 0,
        };
        let round = |u: u64| u.max(1).next_multiple_of(cost.align);
        // First-fit over every open block; when none has room, a new block of
        // `max(unit, block floor)` bytes capped at `max_alloc` (a unit past the cap is an
        // error there, and none is generated here).
        let first_fit = |units: &[u64]| -> u64 {
            let mut blocks: Vec<(u64, u64)> = Vec::new(); // (size, cursor)
            for &u in units {
                let want = round(u);
                let size = want.max(block_floor).min(max_alloc);
                assert!(want <= size, "a unit past the device's cap");
                match blocks
                    .iter_mut()
                    .find(|(size, cursor)| *cursor + want <= *size)
                {
                    Some((_, cursor)) => *cursor += want,
                    None => blocks.push((size, want)),
                }
            }
            blocks.iter().map(|&(size, _)| size).sum()
        };
        let packed = [16 * mib, 16 * mib, 100 * mib, 16 * mib, 16 * mib];
        if max_alloc >= 100 * mib {
            // Packs whole: four 16 MiB units share one block, a 100 MiB unit has its own.
            assert_eq!(super::weight_arena_floor(&packed, cost), first_fit(&packed));
            assert_eq!(super::weight_arena_floor(&packed, cost), 164 * mib);
            // A unit of exactly one block is whole, one alignment step less is shared, and a
            // unit is rounded up before it is classed.
            assert_eq!(super::weight_arena_floor(&[64 * mib], cost), 64 * mib);
            assert_eq!(
                super::weight_arena_floor(&[64 * mib - 256, 1], cost),
                64 * mib
            );
            assert_eq!(
                super::weight_arena_floor(&[64 * mib - 1, 1], cost),
                128 * mib
            );
            assert_eq!(super::weight_arena_floor(&[3], cost), 64 * mib);
        } else {
            // Capped: three 16 MiB units fill one 48 MiB block, the fourth opens another.
            let capped = [16 * mib; 4];
            assert_eq!(super::weight_arena_floor(&capped, cost), first_fit(&capped));
            assert_eq!(super::weight_arena_floor(&capped, cost), 96 * mib);
            assert_eq!(super::weight_arena_floor(&[3], cost), 48 * mib);
        }
        let big = (max_alloc - block_floor.min(max_alloc)).min(200 * mib) + 1;
        for seed in 0..64u64 {
            let units: Vec<u64> = (0..40)
                .map(|i| {
                    let r = infr_testkit::gguf::splitmix64(seed * 1000 + i);
                    match r % 4 {
                        0 => cost.block_min + r % big,
                        _ => 1 + r % (cost.block_min * 5 / 8),
                    }
                })
                .collect();
            let floor = super::weight_arena_floor(&units, cost);
            assert!(
                floor <= first_fit(&units),
                "cap {max_alloc}, seed {seed}: floor {floor} above first-fit {}",
                first_fit(&units)
            );
            let rounded: u64 = units.iter().map(|&u| round(u)).sum();
            assert!(
                floor >= rounded,
                "cap {max_alloc}, seed {seed}: floor {floor} below the units' {rounded}"
            );
        }
    }
}

/// The KV refuse rung fires only when the buffers the guard checks provably cannot land: past
/// the room it refuses with the numbers, at the room it lets the session through, and it stays
/// out of the way wherever the guard is not the last word.
#[test]
fn kv_refuse_rung_fires_only_when_the_guard_must_refuse() {
    let (k, v) = (DType::F16, DType::F16);
    let mib = 1usize << 20;
    let sizes = vec![(64 * mib, 64 * mib); 4]; // 512 MiB in guarded buffers
    let need = 512 * mib as u64;
    let call = |sizes: &[(usize, usize)], room: Option<u64>, ec: &EngineConfig| {
        let spill = infr_vulkan::kv_spill_armed(ec.kv.overflow, false, true);
        super::refuse_unallocatable_kv(ec, spill, sizes, room, 32768, k, v, "here", || Some(1024))
    };
    // The spill is on by default and refuses nothing; the refusal is what is left once the
    // user turned it off (or the device cannot spill, below).
    let default = EngineConfig::default();
    call(&sizes, Some(1), &default).expect("the default spills, so it refuses nothing");
    let mut ec = EngineConfig::default();
    ec.kv.overflow = false;

    let err = call(&sizes, Some(need - 1), &ec).expect_err("one byte short must refuse");
    let msg = err.to_string();
    assert!(msg.contains("cannot be served on this device"), "{msg}");
    // Every way out the refusal can still name: a smaller window, an explicit q8_0 cache, the
    // CPU backend and the spill switch.
    for way_out in [
        "--ctx N / INFR_CTX=N",
        "INFR_KV_TYPE_K=q8_0",
        "INFR_DEV=cpu",
        "INFR_KV_OVERFLOW",
    ] {
        assert!(msg.contains(way_out), "{way_out} missing from: {msg}");
    }
    call(&sizes, Some(need), &ec).expect("an exact fit must be allowed");
    call(&sizes, None, &ec).expect("no budget to report: nothing to prove");

    // Sub-MiB buffers are never checked by the guard, so they cannot prove a refusal however
    // many there are.
    let tiny = vec![(mib - 1, mib - 1); 1024];
    call(&tiny, Some(1), &ec).expect("unguarded buffers must not count");

    // KV overflow spills what does not fit; a disabled guard refuses nothing.
    let mut overflow = EngineConfig::default();
    overflow.kv.overflow = true;
    call(&sizes, Some(1), &overflow).expect("INFR_KV_OVERFLOW must not refuse");
    // ...except on a unified-memory device, where the spill takes from the same budget.
    let unified = infr_vulkan::kv_spill_armed(overflow.kv.overflow, true, true);
    assert!(!unified, "a unified-memory device cannot spill");
    super::refuse_unallocatable_kv(&overflow, unified, &sizes, Some(1), 32768, k, v, "", || {
        None
    })
    .expect_err("a unified-memory spill must refuse what the guard would");
    // Overflow off, or the spill would let the sizes through and the assertion could not fail.
    let mut unguarded = EngineConfig::default();
    unguarded.kv.overflow = false;
    unguarded.kernels.vulkan.no_vram_guard = true;
    call(&sizes, Some(1), &unguarded).expect("INFR_NO_VRAM_GUARD must not refuse");
}

/// A backend's KV row alignment pads every layer's capacity up to it — the global layers and
/// the SWA rings alike — and an alignment of 1 (CPU, Vulkan) leaves every size as it was.
#[test]
fn kv_row_align_pads_capacity_and_one_changes_nothing() {
    let cfg = gemma3_12b();
    for want in [1usize, 17, 100, 4097] {
        for ring in [false, true] {
            for l in 0..cfg.n_layer {
                let plain = super::kv_rows_at(&cfg, l, want, ring, 512, KvRowAlign::always(1));
                let padded = super::kv_rows_at(&cfg, l, want, ring, 512, KvRowAlign::always(16));
                assert_eq!(padded, plain.next_multiple_of(16), "layer {l}, ctx {want}");
                assert_eq!(
                    super::kv_layer_alloc_bytes(
                        &cfg,
                        l,
                        want,
                        ring,
                        512,
                        KvRowAlign::always(1),
                        DType::F16,
                        DType::F16
                    ),
                    (
                        super::kv_side_bytes(DType::F16, plain * super::kv_row_elems(&cfg, l).0),
                        super::kv_side_bytes(DType::F16, plain * super::kv_row_elems(&cfg, l).1),
                    ),
                    "align 1 must allocate exactly the unpadded rows"
                );
            }
        }
    }
    // A one-shot context of prompt + reply + 1 that ends inside a block gets the block's rows.
    assert_eq!(
        super::kv_rows_at(&cfg, 0, 101, false, 512, KvRowAlign::always(16)),
        112
    );
}

/// A context-gated alignment pads a layer only from its context floor: the sliding-window
/// ring of a session below the floor keeps its own length (the LFM3 ring case, where padding
/// rounded the ring up to the context), the same layer in a session at the floor is padded,
/// and a full-context layer follows the same gate.
#[test]
fn kv_rows_at_pads_a_ring_only_from_the_alignment_context_floor() {
    const FLOOR: usize = 8192;
    const TILE: usize = 256;
    const UBATCH: usize = 16;
    let cfg = gemma3_12b();
    let align = KvRowAlign::from_ctx(TILE, FLOOR);
    let ring_layer = (0..cfg.n_layer)
        .find(|&l| cfg.is_swa_layer(l))
        .expect("a window layer");
    let global_layer = (0..cfg.n_layer)
        .find(|&l| !cfg.is_swa_layer(l))
        .expect("a global layer");
    let own = (cfg.swa_window + UBATCH).next_multiple_of(64);
    assert_ne!(own % TILE, 0, "the ring must not already be a whole tile");
    let below = FLOOR - 1;
    assert_eq!(
        super::kv_rows_at(&cfg, ring_layer, below, true, UBATCH, align),
        own
    );
    assert_eq!(
        super::kv_rows_at(&cfg, ring_layer, FLOOR, true, UBATCH, align),
        own.next_multiple_of(TILE)
    );
    assert_eq!(
        super::kv_rows_at(&cfg, global_layer, below, true, UBATCH, align),
        below
    );
    assert_eq!(
        super::kv_rows_at(&cfg, global_layer, FLOOR + 1, true, UBATCH, align),
        (FLOOR + 1).next_multiple_of(TILE)
    );
    assert_eq!(
        super::window_ring_rows(&cfg, below, UBATCH, align),
        Some(own)
    );
}

/// A qwen35 model in miniature: DeltaNet layers with a full-attention layer after them.
fn qwen35_small() -> Config {
    Config {
        n_layer: 4,
        n_embd: 64,
        n_head: 4,
        n_kv: 2,
        head_dim: 16,
        qwen35: true,
        full_attn_interval: 4,
        ssm_d_conv: 4,
        ssm_d_inner: 64,
        ssm_d_state: 16,
        ssm_n_group: 2,
        ssm_dt_rank: 4,
        ..Default::default()
    }
}

/// Every KV geometry family the sizing tests cover, by name: recurrent state beside attention
/// (qwen35; LFM3's short convolutions around a sliding-window layer), sliding-window rings
/// (gemma3), MLA with and without the lightning indexer's cache, DeepSeek V4's shared K/V row
/// and compressed tiers, and plain attention.
fn kv_families() -> Vec<(&'static str, Config)> {
    let lfm3 = Config {
        n_layer: 3,
        n_embd: 64,
        n_head: 4,
        n_kv: 2,
        head_dim: 16,
        lfm3: true,
        shortconv_layers: vec![true, false, true],
        shortconv_l_cache: 4,
        swa_window: 4,
        ..Default::default()
    };
    let deepseek32 = Config {
        deepseek32: true,
        indexer_head_size: 128,
        ..deepseek_v2_lite_kv()
    };
    let deepseek4 = Config {
        n_layer: 5,
        n_embd: 4096,
        n_head: 64,
        n_kv: 1,
        head_dim: 512,
        swa_window: 128,
        indexer_head_size: 128,
        compress_ratios: vec![0, 0, 4, 128, 4],
        deepseek4: true,
        ..Default::default()
    };
    vec![
        ("qwen35", qwen35_small()),
        ("lfm3", lfm3),
        ("gemma3 ring", gemma3_12b()),
        ("mla", deepseek_v2_lite_kv()),
        ("mla + indexer", deepseek32),
        ("deepseek4", deepseek4),
        ("plain", qwen3_14b()),
    ]
}

/// Bytes the runner's cold init allocates for one slot, summed from the allocation sites' own
/// sizers: each layer's two buffers and a V4 layer's compressed buffers.
fn cold_init_bytes(
    cfg: &Config,
    ctx: usize,
    ring: bool,
    ubatch: usize,
    row_align: KvRowAlign,
    k_fmt: DType,
    v_fmt: DType,
) -> usize {
    (0..cfg.n_layer)
        .map(|l| {
            let (k, v) =
                super::kv_layer_alloc_bytes(cfg, l, ctx, ring, ubatch, row_align, k_fmt, v_fmt);
            let comp: usize = super::dsv4_comp_bufs(cfg, l, ctx, k_fmt)
                .iter()
                .map(super::Dsv4CompBuf::bytes)
                .sum();
            k + v + comp
        })
        .sum()
}

/// Bytes of a slot's recurrent-state snapshot, from the config alone: a second f32 copy of
/// every recurrent layer's two state buffers.
fn snapshot_bytes(cfg: &Config) -> usize {
    (0..cfg.n_layer)
        .filter_map(|l| cfg.recurrent_state_elems(l))
        .map(|(k, v)| (k + v) * 4)
        .sum()
}

/// The estimate is the sum of what a slot allocates, for any geometry: each layer's two cache
/// buffers as the runner and `SeamKv::fork` size them (`kv_layer_alloc_bytes`), a V4
/// compressed layer's buffers as `alloc_dsv4_comp_bufs` sizes them, and a second copy of each
/// recurrent layer's state for its snapshot, every buffer rounded up to the allocator's byte
/// alignment. Seeded draws over [`kv_families`], contexts, chunk heights, row and byte
/// alignments and per-side formats. An estimate that pads a row, drops the snapshot or rounds
/// a sum instead of each buffer differs from the sum.
#[test]
fn kv_estimate_is_the_sum_of_the_slot_allocations() {
    let formats = [
        DType::F16,
        DType::Q8_0,
        DType::F32,
        DType::Q4_0,
        DType::Turbo3,
    ];
    // No rounding; a word; the integrated GPU's 4 KiB pages; 2 MiB pages from 2 MiB with 4
    // KiB below and a cost per allocation.
    let costs = [
        super::KvAllocCost::IDENTITY,
        super::KvAllocCost::new(16, 16, u64::MAX, 0),
        super::KvAllocCost::new(4096, 4096, 2 << 20, 0),
        super::KvAllocCost::new(4096, 2 << 20, 2 << 20, 512),
    ];
    let mut rng = infr_core::pager::shapes::XorShift64::new(0x5eed_4b56);
    let (mut recurrent, mut ringed, mut compressed, mut mixed, mut rounded) = (0, 0, 0, 0, 0);
    for (name, cfg) in &kv_families() {
        for _ in 0..200 {
            let ctx = match rng.below(4) {
                0 => rng.below(3),
                1 => 1 + rng.below(200),
                _ => 1 + rng.below(1 << 18),
            };
            let ring = rng.below(2) == 1;
            let ubatch = [8, 128, 512, 1024][rng.below(4)];
            let align = super::KvAlign {
                rows: KvRowAlign::always([1, 16, 64][rng.below(3)]),
                commit: costs[rng.below(costs.len())],
            };
            let k_fmt = formats[rng.below(formats.len())];
            let v_fmt = formats[rng.below(formats.len())];
            let committed = |b: usize| align.commit.committed(b as u64) as usize;
            let mut want = 0usize;
            let mut pairs = Vec::new();
            for l in 0..cfg.n_layer {
                let (k, v) = super::kv_layer_alloc_bytes(
                    cfg, l, ctx, ring, ubatch, align.rows, k_fmt, v_fmt,
                );
                pairs.push((k, v));
                want += committed(k) + committed(v);
                rounded += usize::from(committed(k) != k || committed(v) != v);
                if cfg.is_recurrent_layer(l) {
                    want += committed(k) + committed(v);
                    recurrent += 1;
                }
                let comp = super::dsv4_comp_bufs(cfg, l, ctx, k_fmt);
                compressed += comp.len();
                want += comp.iter().map(|b| committed(b.bytes())).sum::<usize>();
                ringed += usize::from(
                    super::kv_rows_at(cfg, l, ctx, ring, ubatch, align.rows)
                        < align.rows.capacity(ctx, ctx),
                );
            }
            mixed += usize::from(k_fmt != v_fmt);
            // The runner's cold init allocates its K/V pairs from the head of this list.
            let init: Vec<(usize, usize)> =
                super::kv_init_allocs(cfg, ctx, ring, ubatch, align.rows, k_fmt, v_fmt).collect();
            assert_eq!(
                &init[..cfg.n_layer],
                &pairs[..],
                "{name}: the pairs lead the list"
            );
            assert_eq!(
                super::kv_bytes_estimate_fmt(cfg, ctx, ring, ubatch, align, k_fmt, v_fmt),
                want as u64,
                "{name}: ctx {ctx}, ring {ring}, chunk {ubatch}, {align:?}, {k_fmt:?}/{v_fmt:?}"
            );
        }
    }
    assert!(
        recurrent > 0 && ringed > 0 && compressed > 0 && mixed > 0 && rounded > 0,
        "the draws missed a family: {recurrent} recurrent layers, {ringed} ringed, \
         {compressed} compressed buffers, {mixed} mixed-format draws, {rounded} rounded layers"
    );
}

/// Each side is sized in its own format, by hand. `INFR_KV_TYPE_K=q8_0` with V at f16 on a
/// plain layer of 2 KV heads x 64: at 1000 rows, K is 128 000 elements in 34-byte blocks of
/// 32 and V is 128 000 f16. At a row alignment of 16 the rows are 1008; on an MLA model with
/// the indexer cache the two sides also differ in width (576 and 128 elements), so a swap of
/// the formats changes the estimate too. A byte alignment rounds each buffer, not their sum.
#[test]
fn kv_sizes_price_each_side_in_its_own_format() {
    let plain = Config {
        n_layer: 1,
        n_embd: 256,
        n_head: 4,
        n_kv: 2,
        head_dim: 64,
        ..Default::default()
    };
    let (k8, v16) = (DType::Q8_0, DType::F16);
    assert_eq!(
        super::kv_layer_alloc_bytes(&plain, 0, 1000, false, 512, KvRowAlign::always(1), k8, v16),
        (136_000, 256_000)
    );
    assert_eq!(
        super::kv_bytes_estimate_fmt(&plain, 1000, false, 512, super::KvAlign::NONE, k8, v16),
        392_000
    );
    let page = super::KvAlign {
        rows: KvRowAlign::always(1),
        commit: super::KvAllocCost::new(4096, 4096, u64::MAX, 0),
    };
    assert_eq!(
        super::kv_bytes_estimate_fmt(&plain, 1000, false, 512, page, k8, v16),
        139_264 + 258_048
    );
    // Classes and a cost per allocation: K (136 000 B) is below a 200 000-byte boundary and
    // rounds to 4 KiB, V (256 000 B) is above it and rounds to 64 KiB (262 144), and each
    // buffer adds 100 bytes.
    let classes = super::KvAlign {
        rows: KvRowAlign::always(1),
        commit: super::KvAllocCost::new(4096, 65_536, 200_000, 100),
    };
    assert_eq!(
        super::kv_bytes_estimate_fmt(&plain, 1000, false, 512, classes, k8, v16),
        139_264 + 100 + 262_144 + 100
    );
    assert_eq!(
        super::kv_layer_alloc_bytes(&plain, 0, 1000, false, 512, KvRowAlign::always(16), k8, v16),
        (137_088, 258_048)
    );
    let mla = Config {
        deepseek32: true,
        indexer_head_size: 128,
        ..deepseek_v2_lite_kv()
    };
    let rows16 = super::KvAlign {
        rows: KvRowAlign::always(16),
        commit: super::KvAllocCost::IDENTITY,
    };
    // Per layer: 1008 x 576 q8_0 = 616 896 bytes of K, 1008 x 128 f16 = 258 048 of V.
    assert_eq!(
        super::kv_bytes_estimate_fmt(&mla, 1000, false, 512, rows16, k8, v16),
        27 * (616_896 + 258_048)
    );
}

/// The MoE expert-placement budget holds back the KV cache the runner will allocate, so it
/// prices the (K, V) pair the runner resolved — not one format for both sides. Pricing a
/// single format is wrong in both directions: an explicit `INFR_KV_TYPE_K/_V=f32` pair
/// allocates 4 B/elem but reserved 2, so the expert arena is sized against a cache twice the
/// real one and the over-commit lands on the alloc-time VRAM guard; an explicit q8_0 pair
/// allocates ~1.06 B/elem but reserved 2, paging experts for room the cache never took.
///
/// One plain layer of 2 KV heads x 64 is 128 elements a side, and at 1000 rows with no
/// rounding: f16 256 000 B a side, f32 512 000, q8_0 4000 blocks x 34 = 136 000.
///
/// An unset pair is the f16 pair a Vulkan session allocates; a named one is priced as named.
#[test]
fn moe_budget_prices_the_kv_pair_the_runner_allocates() {
    let _scope = PlacementScope::enter(std::sync::Arc::new(PlacementPins::default()));
    let cfg = Config {
        n_layer: 1,
        n_embd: 256,
        n_head: 4,
        n_kv: 2,
        head_dim: 64,
        ..Default::default()
    };
    let (ctx, ub) = (1000usize, 512usize);
    let pair = |k: Option<DType>, v: Option<DType>| EngineConfig {
        kv: infr_core::config::KvCfg {
            type_k: k,
            type_k_specified: k.is_some(),
            type_v: v,
            type_v_specified: v.is_some(),
            ..Default::default()
        },
        ..Default::default()
    };
    // The MoE binder's own budget term, which the expert placement subtracts.
    let estimate =
        |ec: &EngineConfig| super::moe_kv_estimate(&cfg, ec, ctx, false, ub, super::KvAlign::NONE);
    assert_eq!(estimate(&pair(None, None)), 512_000, "f16, both sides");
    assert_eq!(
        estimate(&pair(Some(DType::F32), Some(DType::F32))),
        1_024_000,
        "f32 prices 4 B/elem on both sides"
    );
    assert_eq!(
        estimate(&pair(Some(DType::Q8_0), Some(DType::Q8_0))),
        272_000,
        "q8_0 prices 34 B per 32 elems, ~half of f16"
    );
    assert_eq!(
        estimate(&pair(Some(DType::Q8_0), None)),
        392_000,
        "an explicit K alone leaves V at f16"
    );
}

/// The refuse rung's floor is what the runner's cold init allocates and the fit's estimate
/// adds the recurrent-state snapshot to it. At the floor's own choices (the cheapest format,
/// the ring wherever one is possible, the shortest chunk), for every family: the floor is the
/// init's bytes exactly, and the estimate is those plus the snapshot, which only the recurrent
/// families have.
#[test]
fn kv_floor_is_the_cold_init_and_the_estimate_adds_the_snapshot() {
    let ec = EngineConfig::default();
    let want = 2048;
    let ub = super::ubatch_candidates(&ec)
        .into_iter()
        .min()
        .expect("a chunk height");
    for (name, cfg) in &kv_families() {
        let ring = super::kv_ring_wanted(cfg, &ec);
        // Asked for f16, the floor prices q8_0, the cheaper format the runner can fall to.
        let floor: usize = super::kv_floor_alloc_bytes(
            cfg,
            &ec,
            want,
            1,
            KvRowAlign::always(1),
            DType::F16,
            DType::F16,
        )
        .iter()
        .map(|&(k, v)| k + v)
        .sum();
        let init = cold_init_bytes(
            cfg,
            want,
            ring,
            ub,
            KvRowAlign::always(1),
            DType::Q8_0,
            DType::Q8_0,
        );
        assert_eq!(floor, init, "{name}: the floor is the cold init");
        let snapshot = snapshot_bytes(cfg);
        assert_eq!(
            snapshot > 0,
            matches!(*name, "qwen35" | "lfm3"),
            "{name}: a snapshot"
        );
        let estimate = super::kv_bytes_estimate_fmt(
            cfg,
            want,
            ring,
            ub,
            super::KvAlign::NONE,
            DType::Q8_0,
            DType::Q8_0,
        );
        assert_eq!(
            estimate,
            (init + snapshot) as u64,
            "{name}: the estimate adds the snapshot"
        );
    }
}

/// The pre-load floor must never price more than any cache the runner's cold init can still
/// allocate — that is what lets the refuse rung read it before a weight is loaded without ever
/// refusing a run that would have worked. Every family, both formats the runner falls back to,
/// every chunk height placement may settle on, ring on and off, and three row alignments.
#[test]
fn kv_floor_never_exceeds_a_cache_the_runner_could_allocate() {
    let ec = EngineConfig::default();
    let want = 32768;
    let total = |sizes: Vec<(usize, usize)>| -> usize { sizes.iter().map(|&(k, v)| k + v).sum() };
    for (name, cfg) in &kv_families() {
        for row_align in [
            KvRowAlign::always(1),
            KvRowAlign::always(16),
            KvRowAlign::from_ctx(256, 8192),
        ] {
            let floor = |n: usize, dt: DType| {
                total(super::kv_floor_alloc_bytes(
                    cfg, &ec, want, n, row_align, dt, dt,
                ))
            };
            let f16 = floor(1, DType::F16);
            for ub in super::ubatch_candidates(&ec) {
                for ring in [false, true] {
                    for dt in [DType::F16, DType::Q8_0] {
                        let exact = cold_init_bytes(cfg, want, ring, ub, row_align, dt, dt);
                        assert!(
                            f16 <= exact,
                            "{name}: floor {f16} > the {dt:?} cache at chunk {ub}, ring \
                             {ring}, row align {row_align:?} ({exact})"
                        );
                    }
                }
            }
            assert_eq!(
                floor(2, DType::F16),
                2 * f16,
                "{name}: each slot owns a cache"
            );
        }
    }
    let gemma3 = gemma3_12b();
    let floor = |dt: DType| {
        total(super::kv_floor_alloc_bytes(
            &gemma3,
            &ec,
            want,
            1,
            KvRowAlign::always(1),
            dt,
            dt,
        ))
    };
    assert!(
        floor(DType::Turbo2) < floor(DType::F16),
        "a requested format cheaper than q8_0 is the floor"
    );
}

#[test]
fn placement_pins_are_per_scope_not_process_global() {
    // The multi-model fix: two independent sessions' pins are isolated. Session A pins a chunk;
    // inside A's scope the readers see it, and OUTSIDE any scope (or in a fresh
    // session B's scope) they are unset — the old process-global `OnceLock` leaked A's decision
    // into B (a silent no-op `.set()`).
    let a = std::sync::Arc::new(PlacementPins::default());
    let b = std::sync::Arc::new(PlacementPins::default());
    {
        let _sa = PlacementScope::enter(a.clone());
        super::pin_ubatch(512);
        assert_eq!(a.ubatch.load(std::sync::atomic::Ordering::Relaxed), 512);
    }
    {
        let _sb = PlacementScope::enter(b.clone());
        assert_eq!(
            b.ubatch.load(std::sync::atomic::Ordering::Relaxed),
            0,
            "B must NOT inherit A's chunk"
        );
    }
}

/// [`super::repin_ubatch_lower`] lowers a chunk another decision pinned and cannot raise one:
/// a taller repin is ignored, so the re-clamp can only buy context with a shorter chunk.
#[test]
fn repin_ubatch_lower_lowers_and_never_raises() {
    let _scope = PlacementScope::enter(std::sync::Arc::new(PlacementPins::default()));
    let ec = EngineConfig::default();
    assert_eq!(super::ubatch_rows(&ec), 1024, "nothing pinned");
    super::pin_ubatch(512);
    assert_eq!(super::ubatch_rows(&ec), 512, "the sweep's pin");
    super::repin_ubatch_lower(256);
    assert_eq!(super::ubatch_rows(&ec), 256, "a lower repin wins");
    super::repin_ubatch_lower(1024);
    assert_eq!(
        super::ubatch_rows(&ec),
        256,
        "a taller repin must not raise the chunk"
    );
}
