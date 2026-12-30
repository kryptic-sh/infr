//! KV cache formats and sizes, and the context fit.

use super::*;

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

/// Dense placement's residency check prices the KV pair the runner allocates: an explicit
/// side as the user set it, only an unset side falling to f16. A pinned `f32` pair
/// priced as f16 is placed against half the cache the runner then allocates; a pinned `q8_0`
/// pair priced as f16 is refused a tier it fits.
#[cfg(not(target_os = "macos"))]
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

/// The KV precision is never lowered on its own: an unset pair is f16 on every backend, while a
/// named q8_0 pair is q8_0 on every backend that reads it.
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

/// Multi-GPU Vulkan wrappers (`vulkan-pipeline`, `vulkan-tensor-parallel`,
/// `vulkan-expert-parallel`) honor named KV formats identically to single-device `"vulkan"`,
/// while an unknown backend still falls back to f16 and `"cpu"` keeps honoring them.
#[test]
fn kv_ladder_honors_named_formats_on_multi_gpu_vulkan_backends() {
    let cfg = kv_geometry(2, 128);
    let unset = EngineConfig::default();
    let cases = [
        (DType::Q8_0, DType::Q8_0),
        (DType::Q4_0, DType::Q4_0),
        (DType::Iq4Nl, DType::Iq4Nl),
        (DType::Turbo3, DType::Turbo3),
        (DType::Bf16, DType::Bf16),
        (DType::F32, DType::F32),
        (DType::Q8_0, DType::F16),
        (DType::F16, DType::Q8_0),
        (DType::Q8_0, DType::Q4_0),
    ];

    for be in [
        "vulkan",
        "vulkan-pipeline",
        "vulkan-tensor-parallel",
        "vulkan-expert-parallel",
        "cpu",
    ] {
        assert_eq!(
            super::kv_ladder_fmts(&cfg, &unset, be),
            (DType::F16, DType::F16),
            "{be}: unset"
        );
        for (k, v) in cases {
            let ec = kv_ec(Some(k), Some(v));
            assert_eq!(
                super::kv_ladder_fmts(&cfg, &ec, be),
                (k, v),
                "{be}: named {k:?}/{v:?}"
            );
            assert_eq!(
                super::kv_session_fmts(&cfg, &ec, be).expect("non-MLA session"),
                (k, v),
                "{be}: session {k:?}/{v:?}"
            );
        }
    }

    // An unknown backend still falls back to f16 for every named format.
    for (k, v) in cases {
        let ec = kv_ec(Some(k), Some(v));
        assert_eq!(
            super::kv_ladder_fmts(&cfg, &ec, "unknown"),
            (DType::F16, DType::F16),
            "unknown: named {k:?}/{v:?} must fall back to f16"
        );
    }

    // Multi-GPU Vulkan wrappers still enforce the GPU MLA f16-only rule in `kv_session_fmts`.
    let mla = deepseek_v2_lite_kv();
    let q8 = kv_ec(Some(DType::Q8_0), Some(DType::Q8_0));
    for be in [
        "vulkan-pipeline",
        "vulkan-tensor-parallel",
        "vulkan-expert-parallel",
    ] {
        assert_eq!(
            super::kv_session_fmts(&mla, &unset, be).expect("unset MLA forced to f16"),
            (DType::F16, DType::F16),
            "{be}: MLA unset"
        );
        assert!(
            super::kv_session_fmts(&mla, &q8, be).is_err(),
            "{be}: MLA must refuse named non-f16"
        );
    }
}

// ── MLA (deepseek2) KV geometry + dtype gate ──────────────────────────────────────────────

/// The KV-geometry fields of DeepSeek-V2-Lite-Chat, as `cpu_deepseek2_config` prints them off
/// the real GGUF (`n_layer=27 n_head=16 n_embd=2048 kv_lora_rank=512 qk_rope_dim=64
/// head_k_mla=128 v_head_dim=128`, and `n_kv == 1` which that test asserts). `head_dim` is
/// MLA's `key_length_mla` = `head_k_mla + qk_rope_dim`. Every other field stays at its default:
/// nothing below reads them.
///
/// `n_kv * head_dim` is 192 here and the real cached row is 576, which is why an open-coded product
/// looks plausible while being a third of the truth.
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

/// An MLA layer's cached row is `kv_lora_rank + qk_rope_dim`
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
        "the open-coded product (1 x 192) is not an MLA row"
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
    // The open-coded pricing, spelled out: K+V at the head-dim product.
    let old = ctx * 2 * (cfg.n_kv * cfg.head_dim) * 2;
    assert_eq!(k_side, old * 3 / 2, "the head-dim product is 1.5x short");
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

/// The GPU MLA kernels read the cache as f16 unconditionally, so a deepseek2 session on a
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

/// Re-derive the accept predicate from the shared primitives and assert `fit` is EXACTLY its
/// boundary: it fits, and one more token does not. Returns nothing — it panics with detail.
#[cfg(not(target_os = "macos"))]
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
            + super::dense_act_reserve_with_kv(cfg, ctx, ub, ring, k, v)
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
#[cfg(not(target_os = "macos"))]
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
#[cfg(not(target_os = "macos"))]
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

/// gemma-3-12b at its trained 131072 window on a 24 GiB XTX reaches that window at f16: some rung
/// of the prefill-chunk ladder the dense placement sweep walks holds the weights, the KV cache and
/// the activation reserve, and the fit reports at least the window. Pricing the fit at a chunk the
/// sweep would shrink from clamps a context the session can hold.
///
/// Deliberately does not name the rung: which one it is moves with the reserve's own coefficients,
/// and it may be the default chunk itself.
///
/// (Whole-run confirmation is `infr bench -d 120000` on the real model, which peaks at
/// 17.5 GiB of 24.0 GiB — GPU + 8 GiB of weights, so not something a unit test can host.)
#[cfg(not(target_os = "macos"))]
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
    // Some rung of the shared ladder serves the trained window.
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

/// The refuse rung's input: when the weights leave no usable room, the fit reports the honest
/// small number (possibly `0`) rather than a floored 1024 that reads as "a session fits".
/// `clamp_default_ctx` turns that into an error naming the numbers; that half needs a live
/// backend, so it is only exercised by the GPU tests.
#[cfg(not(target_os = "macos"))]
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
#[cfg(not(target_os = "macos"))]
#[test]
fn kv_fit_is_none_without_a_per_token_cache() {
    let _scope = PlacementScope::enter(std::sync::Arc::new(PlacementPins::default()));
    let cfg = Config {
        n_layer: 24,
        n_ctx_train: 32768,
        ..Default::default() // n_kv == head_dim == 0
    };
    assert!(
        super::kv_fit_ctx_for(
            &cfg,
            &EngineConfig::default(),
            1 << 30,
            &xtx(XTX_FREE),
            super::KvAlign::NONE,
            DType::F16,
            DType::F16,
        )
        .is_none()
    );
}

/// The KV refuse rung fires only when the buffers the guard checks provably cannot land: past
/// the room it refuses with the numbers, at the room it lets the session through, and it stays
/// out of the way wherever the guard is not the last word.
#[cfg(not(target_os = "macos"))]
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
    unguarded.kernels.vulkan.vram_guard = false;
    call(&sizes, Some(1), &unguarded).expect("INFR_VRAM_GUARD=0 must not refuse");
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
    let qwen4exp = Config {
        n_layer: 4,
        n_embd: 64,
        n_head: 4,
        n_kv: 2,
        head_dim: 16,
        qwen4exp: true,
        full_attn_interval: 4,
        ssm_d_conv: 4,
        ssm_d_inner: 64,
        ssm_d_state: 16,
        ssm_n_group: 2,
        ssm_dt_rank: 4,
        indexer_n_head: 4,
        indexer_head_size: 16,
        indexer_top_k: 16,
        indexer_kpool: 4,
        compress_ratios: vec![0, 0, 0, 4],
        ..Default::default()
    };
    let kimi_linear = Config {
        n_layer: 4,
        n_embd: 64,
        n_head: 4,
        n_kv: 4,
        head_dim: 24,
        kv_lora_rank: 16,
        qk_rope_dim: 8,
        kimi_linear: true,
        kda_head_dim: 16,
        kda_layers: vec![true, true, true, false],
        ssm_d_conv: 4,
        ..Default::default()
    };
    let kimi_k31 = Config {
        n_layer: 4,
        n_embd: 64,
        n_head: 4,
        n_kv: 4,
        head_dim: 24,
        kv_lora_rank: 16,
        qk_rope_dim: 8,
        kimi_k3: true,
        kimi_k31: true,
        kda_head_dim: 16,
        kda_layers: vec![true, false, true, false],
        ssm_d_conv: 4,
        indexer_n_head: 2,
        indexer_head_size: 16,
        indexer_top_k: 4,
        indexer_types: vec![false, true, false, false],
        ..Default::default()
    };
    vec![
        ("qwen35", qwen35_small()),
        ("qwen4exp qsa", qwen4exp),
        ("lfm3", lfm3),
        ("kimi-linear", kimi_linear),
        ("kimi-k31", kimi_k31),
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
            matches!(
                *name,
                "qwen35" | "qwen4exp qsa" | "lfm3" | "kimi-linear" | "kimi-k31"
            ),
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

/// With `act_arena` active, the context fit admits a larger 32k window under a tight budget and
/// matches the exact byte boundary of [`super::dense_act_reserve_at`].
#[test]
fn act_arena_admits_larger_32k_context_and_matches_exact_boundary() {
    let ec = EngineConfig::default();
    let (k, v, ub, target) = (DType::F16, DType::F16, 1024usize, 32_768usize);
    let align = super::KvAlign::NONE;
    for cfg in [gemma3_12b(), qwen3_14b()] {
        let ring = super::placement_ring(&cfg, &ec, k, v);
        let kv = super::kv_bytes_estimate_fmt(&cfg, target, ring, ub, align, k, v);
        let lm = super::forced_layer_major_bytes(&cfg, &ec, target, ub);
        let arena_budget = kv + super::dense_act_reserve_for(&cfg, target, ub, true) + lm;

        let _arena_scope = PlacementScope::enter(std::sync::Arc::new(
            PlacementPins::default().with_act_arena(true),
        ));
        assert_eq!(
            super::kv_fit_ctx_in_budget(&cfg, &ec, arena_budget, &[ub], align, k, v),
            Some(target)
        );
        assert!(
            super::kv_fit_ctx_in_budget(&cfg, &ec, arena_budget - 1, &[ub], align, k, v)
                .is_some_and(|n| n < target),
            "one byte short of the arena boundary must drop below {target}"
        );
        drop(_arena_scope);

        let _sep_scope = PlacementScope::enter(std::sync::Arc::new(PlacementPins::default()));
        let sep_fit = super::kv_fit_ctx_in_budget(&cfg, &ec, arena_budget, &[ub], align, k, v);
        assert!(
            sep_fit.is_some_and(|n| n < target),
            "the separate-buffer reserve cannot fit {target} inside the arena's exact budget"
        );
    }
}

#[test]
fn hy_v4_kv_row_elems_sizes_mla_plus_full_only_indexer_cache() {
    let mut cfg = Config {
        hy_v4: true,
        n_layer: 3,
        kv_lora_rank: 12,
        qk_rope_dim: 6,
        indexer_head_size: 10,
        indexer_top_k: 4,
        indexer_types: vec![true, false, true],
        ..Default::default()
    };
    assert_eq!(super::kv_row_elems(&cfg, 0), (18, 10));
    assert_eq!(super::kv_row_elems(&cfg, 1), (18, 0));
    assert_eq!(super::kv_row_elems(&cfg, 2), (18, 10));
    cfg.indexer_top_k = 0;
    assert_eq!(super::kv_row_elems(&cfg, 0), (18, 0));
}

#[test]
fn deepseek41_comp_bufs_allocate_only_on_kv_source_layers() {
    let cfg = Config {
        deepseek4: true,
        deepseek41: true,
        n_layer: 5,
        head_dim: 64,
        indexer_head_size: 32,
        compress_ratios: vec![1, 0, 2, 2, 2],
        dsv41_kv_src: vec![Some(0), None, Some(2), Some(2), Some(2)],
        dsv41_topk_src: vec![Some(0), None, Some(2), Some(2), Some(4)],
        ..Default::default()
    };
    let r1: Vec<(usize, bool)> = super::dsv4_comp_bufs(&cfg, 0, 64, DType::F16)
        .iter()
        .map(|b| (b.bytes(), b.ring))
        .collect();
    // Ratio-1 source: comp_cache (64x64x2) + ik_cache (64x32x2), no ring.
    assert_eq!(r1, [(8192, false), (4096, false)]);
    assert!(super::dsv4_comp_bufs(&cfg, 1, 64, DType::F16).is_empty());
    let r2: Vec<(usize, bool)> = super::dsv4_comp_bufs(&cfg, 2, 64, DType::F16)
        .iter()
        .map(|b| (b.bytes(), b.ring))
        .collect();
    // Ratio-2 source: comp_cache (32x64x2) + ik_cache (32x32x2) + two f32 rings (2x64x4).
    assert_eq!(r2, [(4096, false), (2048, false), (512, true), (512, true)]);
    // Shared KV consumers allocate nothing.
    assert!(super::dsv4_comp_bufs(&cfg, 3, 64, DType::F16).is_empty());
    assert!(super::dsv4_comp_bufs(&cfg, 4, 64, DType::F16).is_empty());
}

#[test]
fn kimi_linear_kv_row_elems_and_recurrent_state_split_kda_from_mla() {
    let cfg = Config {
        kimi_linear: true,
        n_layer: 4,
        n_head: 4,
        kda_head_dim: 16,
        kda_layers: vec![true, true, true, false],
        ssm_d_conv: 4,
        kv_lora_rank: 32,
        qk_rope_dim: 16,
        ..Default::default()
    };
    for l in 0..3 {
        assert_eq!(super::kv_row_elems(&cfg, l), (0, 0));
        assert_eq!(
            cfg.recurrent_state_elems(l),
            Some((3 * 3 * 64, 4 * 16 * 16))
        );
    }
    assert_eq!(super::kv_row_elems(&cfg, 3), (48, 0));
    assert_eq!(cfg.recurrent_state_elems(3), None);

    let ec = EngineConfig::default();
    let (k, v) = super::mla_kv_fmt(&cfg, "vulkan", &ec, DType::Q8_0, DType::Q8_0)
        .expect("default ladder on GPU forces f16 for kimi-linear MLA");
    assert_eq!((k, v), (DType::F16, DType::F16));
}

#[test]
fn bailingmoe3_kv_row_elems_and_recurrent_state_split_kda_from_mla() {
    let cfg = Config {
        bailingmoe3: true,
        n_layer: 4,
        n_head: 4,
        kda_head_dim: 16,
        kda_layers: vec![true, true, false, true],
        ssm_d_conv: 4,
        kv_lora_rank: 32,
        qk_rope_dim: 16,
        ..Default::default()
    };
    for l in [0, 1, 3] {
        assert_eq!(super::kv_row_elems(&cfg, l), (0, 0));
        assert_eq!(
            cfg.recurrent_state_elems(l),
            Some((3 * 3 * 64, 4 * 16 * 16))
        );
    }
    assert_eq!(super::kv_row_elems(&cfg, 2), (48, 0));
    assert_eq!(cfg.recurrent_state_elems(2), None);
}

#[test]
fn dots3note_kv_row_elems_and_rows_at_split_swa_and_dsa() {
    let cfg = Config {
        dots3note: true,
        n_layer: 4,
        n_head: 2,
        n_head_swa: 4,
        kv_lora_rank: 32,
        kv_lora_rank_swa: 24,
        qk_rope_dim: 16,
        swa_window: 128,
        swa_layers: vec![true, false, true, false],
        indexer_head_size: 64,
        indexer_top_k: 8,
        indexer_types: vec![false, true, false, true],
        ..Default::default()
    };
    assert_eq!(super::kv_row_elems(&cfg, 0), (40, 0));
    assert_eq!(super::kv_row_elems(&cfg, 1), (48, 64));
    assert_eq!(
        super::kv_rows_at(&cfg, 0, 1024, true, 64, KvRowAlign::NONE),
        192
    );
    assert_eq!(
        super::kv_rows_at(&cfg, 1, 1024, true, 64, KvRowAlign::NONE),
        1024
    );
}

#[test]
fn glm5_next_kv_row_elems_and_kpool_comp_bufs_split_kda_full_and_shared_mla() {
    let cfg = Config {
        glm5_next: true,
        n_layer: 4,
        n_head: 4,
        kda_head_dim: 16,
        kda_layers: vec![true, false, true, false],
        ssm_d_conv: 4,
        kv_lora_rank: 32,
        qk_rope_dim: 0,
        indexer_head_size: 16,
        indexer_kpool: 4,
        indexer_top_k: 8,
        indexer_types: vec![false, true, false, false],
        ..Default::default()
    };
    assert_eq!(super::kv_row_elems(&cfg, 0), (0, 0));
    assert_eq!(
        cfg.recurrent_state_elems(0),
        Some((3 * 3 * 64, 4 * 16 * 16))
    );
    assert_eq!(super::kv_row_elems(&cfg, 1), (32, 0));
    assert_eq!(super::kv_row_elems(&cfg, 3), (32, 0));
    assert!(super::dsv4_comp_bufs(&cfg, 0, 16, DType::F16).is_empty());
    assert!(super::dsv4_comp_bufs(&cfg, 3, 16, DType::F16).is_empty());

    let full_bufs: Vec<(usize, DType, bool)> = super::dsv4_comp_bufs(&cfg, 1, 16, DType::F16)
        .iter()
        .map(|b| (b.elems, b.dtype, b.ring))
        .collect();
    assert_eq!(
        full_bufs,
        [
            (4 * 16, DType::F16, false),
            (4 * 16, DType::F32, true),
            (4 * 16, DType::F32, true),
        ]
    );
}

#[test]
fn kimi_k3_and_k31_kv_row_elems_separate_kda_full_dsa_and_shared_dsa() {
    let k3 = Config {
        kimi_k3: true,
        n_layer: 4,
        n_head: 4,
        kda_head_dim: 16,
        kda_layers: vec![true, false, true, false],
        ssm_d_conv: 4,
        kv_lora_rank: 16,
        qk_rope_dim: 8,
        ..Default::default()
    };
    for l in [0, 2] {
        assert_eq!(super::kv_row_elems(&k3, l), (0, 0));
        assert_eq!(k3.recurrent_state_elems(l), Some((3 * 3 * 64, 4 * 16 * 16)));
    }
    assert_eq!(super::kv_row_elems(&k3, 1), (24, 0));
    assert_eq!(k3.recurrent_state_elems(1), None);
    assert_eq!(super::kv_row_elems(&k3, 3), (24, 0));
    assert_eq!(k3.recurrent_state_elems(3), None);

    let k31 = Config {
        kimi_k31: true,
        indexer_top_k: 3,
        indexer_n_head: 2,
        indexer_head_size: 24,
        indexer_types: vec![false, true, false, false],
        ..k3
    };
    // KDA layers hold recurrent state and no per-token KV rows.
    for l in [0, 2] {
        assert_eq!(super::kv_row_elems(&k31, l), (0, 0));
        assert_eq!(
            k31.recurrent_state_elems(l),
            Some((3 * 3 * 64, 4 * 16 * 16))
        );
    }
    // Full indexer MLA layer caches both MLA K row and indexer K row on V side.
    assert_eq!(super::kv_row_elems(&k31, 1), (24, 24));
    assert_eq!(k31.recurrent_state_elems(1), None);
    // Shared indexer MLA layer caches MLA K row and reuses layer 1's selection mask.
    assert_eq!(super::kv_row_elems(&k31, 3), (24, 0));
    assert_eq!(k31.recurrent_state_elems(3), None);
}

#[test]
fn falcon_h1_keeps_kv_cache_plus_two_mamba2_ring_bufs() {
    let cfg = Config {
        falcon_h1: true,
        n_layer: 2,
        n_head: 4,
        n_kv: 2,
        head_dim: 8,
        ssm_d_conv: 4,
        ssm_d_state: 8,
        ssm_d_inner: 32,
        ssm_n_group: 2,
        ssm_dt_rank: 4,
        ..Default::default()
    };
    assert!(!cfg.is_recurrent_layer(0) && cfg.is_mamba2_layer(0));
    assert_eq!(super::kv_row_elems(&cfg, 0), (16, 16));
    assert_eq!(cfg.recurrent_state_elems(0), None);
    let bufs: Vec<(usize, DType, bool)> = super::dsv4_comp_bufs(&cfg, 0, 16, DType::F16)
        .iter()
        .map(|b| (b.elems, b.dtype, b.ring))
        .collect();
    assert_eq!(
        bufs,
        [(3 * 64, DType::F32, true), (32 * 8, DType::F32, true)]
    );
}

#[test]
fn granite_hybrid_separates_mamba2_recurrent_and_gqa_kv_layers() {
    let cfg = Config {
        granite_hybrid: true,
        mamba2_layers: vec![true, false],
        n_layer: 2,
        n_head: 4,
        n_kv: 2,
        head_dim: 8,
        ssm_d_conv: 4,
        ssm_d_state: 8,
        ssm_d_inner: 32,
        ssm_n_group: 2,
        ssm_dt_rank: 4,
        ..Default::default()
    };
    assert!(cfg.is_mamba2_layer(0) && cfg.is_recurrent_layer(0));
    assert_eq!(super::kv_row_elems(&cfg, 0), (0, 0));
    assert_eq!(cfg.recurrent_state_elems(0), Some((3 * 64, 32 * 8)));
    assert!(!cfg.is_mamba2_layer(1) && !cfg.is_recurrent_layer(1));
    assert_eq!(super::kv_row_elems(&cfg, 1), (16, 16));
    assert_eq!(cfg.recurrent_state_elems(1), None);
    assert!(super::dsv4_comp_bufs(&cfg, 0, 16, DType::F16).is_empty());
}

#[test]
fn plamo2_separates_mamba2_recurrent_and_gqa_kv_layers() {
    let cfg = Config {
        plamo2: true,
        mamba2_layers: vec![true, false],
        n_layer: 2,
        n_head: 4,
        n_kv: 2,
        head_dim: 8,
        ssm_d_conv: 4,
        ssm_d_state: 8,
        ssm_d_inner: 32,
        ssm_n_group: 0,
        ssm_dt_rank: 4,
        ..Default::default()
    };
    assert!(cfg.is_mamba2_layer(0) && cfg.is_recurrent_layer(0));
    assert_eq!(super::kv_row_elems(&cfg, 0), (0, 0));
    assert_eq!(cfg.recurrent_state_elems(0), Some((3 * 32, 32 * 8)));
    assert!(!cfg.is_mamba2_layer(1) && !cfg.is_recurrent_layer(1));
    assert_eq!(super::kv_row_elems(&cfg, 1), (16, 16));
    assert_eq!(cfg.recurrent_state_elems(1), None);
    assert!(super::dsv4_comp_bufs(&cfg, 0, 16, DType::F16).is_empty());
}
