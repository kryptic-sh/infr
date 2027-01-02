//! The prefill chunk, its pins, the activation reserve, layer-major and the room read.

use super::*;

// `parse_device_spec`'s own cases are in `infr_core::config::tests`, with the function.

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
/// [`infr_core::tensor::MOE_SMALL_M_CHUNK_MAX_ROWS`]: the default, a placement pin and an explicit
/// `INFR_UBATCH` alike, and through every candidate height the fit sweeps price. An aligned
/// model, fused or split, keeps the default when a batched expert GEMM covers it, and is capped
/// when only the small-m path serves its chunks ([`MoeExpertArm::SmallM`]); the arm a device
/// actually serves is [`super::moe_expert_arm`]'s call and is tested in the `moe_banks` module.
#[test]
fn a_width_failing_moe_model_gets_the_capped_chunk() {
    use infr_core::graph::Activation;
    use infr_core::tensor::{MOE_EXPERT_GEMM_TILE_N, MOE_SMALL_M_CHUNK_MAX_ROWS};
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
        ffn_act: Some(Activation::Silu),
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
        default_rows > MOE_SMALL_M_CHUNK_MAX_ROWS,
        "the default chunk is already under the cap, so this checks nothing"
    );
    for cfg in aligned.iter().chain([&dense]) {
        assert_eq!(
            super::moe_small_m_chunk_cap(cfg, MoeExpertArm::Batched),
            None,
            "{:?}",
            cfg.moe
        );
        let pins = PlacementPins::for_model(&dot, cfg, MoeExpertArm::Batched);
        let _scope = PlacementScope::enter(std::sync::Arc::new(pins));
        assert_eq!(super::ubatch_rows(&unset), default_rows, "{:?}", cfg.moe);
        assert_eq!(super::ubatch_rows(&explicit), 512, "{:?}", cfg.moe);
    }
    for cfg in &failing {
        assert_eq!(
            super::moe_small_m_chunk_cap(cfg, MoeExpertArm::Batched),
            Some(MOE_SMALL_M_CHUNK_MAX_ROWS),
            "{:?}",
            cfg.moe
        );
        let pins = PlacementPins::for_model(&dot, cfg, MoeExpertArm::Batched);
        let _scope = PlacementScope::enter(std::sync::Arc::new(pins));
        assert_eq!(super::ubatch_rows(&unset), MOE_SMALL_M_CHUNK_MAX_ROWS);
        assert_eq!(super::ubatch_rows(&explicit), MOE_SMALL_M_CHUNK_MAX_ROWS);
        super::pin_ubatch(256);
        assert_eq!(super::ubatch_rows(&unset), MOE_SMALL_M_CHUNK_MAX_ROWS);
        assert!(
            super::ubatch_candidates(&unset)
                .iter()
                .all(|&c| c <= MOE_SMALL_M_CHUNK_MAX_ROWS),
            "a fit sweep would price a chunk past the cap"
        );
    }
    // With no batched arm covering the model (the small-m path serves every chunk), an aligned
    // MoE model is capped too; a dense model is not.
    for cfg in &aligned {
        assert_eq!(
            super::moe_small_m_chunk_cap(cfg, MoeExpertArm::SmallM),
            Some(MOE_SMALL_M_CHUNK_MAX_ROWS),
            "{:?}",
            cfg.moe
        );
        let pins = PlacementPins::for_model(&dot, cfg, MoeExpertArm::SmallM);
        let _scope = PlacementScope::enter(std::sync::Arc::new(pins));
        assert_eq!(super::ubatch_rows(&unset), MOE_SMALL_M_CHUNK_MAX_ROWS);
        assert_eq!(super::ubatch_rows(&explicit), MOE_SMALL_M_CHUNK_MAX_ROWS);
    }
    assert_eq!(
        super::moe_small_m_chunk_cap(&dense, MoeExpertArm::SmallM),
        None
    );
    // The scope a one-shot entry point enters for a model carries the cap too, over a scope the
    // caller made without it: the CPU has neither the int8 dot nor a batched fp32 K-quant arm.
    let (_tmp, g) = moe_bank_gguf("cap-entry-scope", 1);
    let _outer = PlacementScope::enter(std::sync::Arc::new(PlacementPins::default()));
    let cpu = infr_cpu::CpuBackend::new();
    let inner = super::enter_model_scope(&cpu, &failing[0], &g);
    assert!(inner.is_none(), "an active scope is reused");
    assert_eq!(super::ubatch_rows(&unset), MOE_SMALL_M_CHUNK_MAX_ROWS);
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

/// The reserve is the model documented on `dense_act_reserve_at`, term by term, at
/// gemma-4-31B's shape and a 128-row chunk — so changing a coefficient, or dropping the pad,
/// fails HERE rather than as a `VRAM budget exceeded` on someone's deep prefill.
///
/// The two numbers this pins that a reader is most likely to "simplify": the score tile is ONE
/// live pool (`4 * n_head * ctx_pad`), not two, and the only fixed byte term is the decode
/// logits row — the non-activation slop is measured by `reclamp_ctx_to_live_room`, not estimated
/// here.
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
    let padded_dst = rows * 5376 * 4; // the padded GEMM destination, outside the pad
    let got = super::dense_act_reserve_at(&cfg, ctx, ubatch);
    assert_eq!(
        got,
        unpadded * super::ACT_RESERVE_PAD.0 / super::ACT_RESERVE_PAD.1 + padded_dst + row,
        "reserve must be the per-row model times the pad, plus the padded destination and the \
         logits row"
    );
    assert_eq!(got, 706_084_864);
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
/// (`NONFA_TILE_BIND_MAX_BYTES`), so the reserve prices the binding and not the tile.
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
    // The decode logits row and the padded GEMM destination, both outside the pad.
    let unpadded_terms = 32_000 * 4 + rows * 4096 * 4;
    let pad = |x: u64| x * super::ACT_RESERVE_PAD.0 / super::ACT_RESERVE_PAD.1;
    let uncapped = 4 * 16 * ctx as u64;
    assert!(rows * uncapped > super::NONFA_TILE_BIND_MAX_BYTES);
    let got = super::dense_act_reserve_at(&cfg, ctx, ubatch);
    assert_eq!(
        got,
        pad(rows * (per_row + super::NONFA_TILE_BIND_MAX_BYTES / rows)) + unpadded_terms
    );
    // Below the cap the tile is priced whole, as the measured-model test pins.
    let shallow = super::dense_act_reserve_at(&cfg, 32_768, ubatch);
    assert_eq!(
        shallow,
        pad(rows * (per_row + 4 * 16 * 32_768)) + unpadded_terms
    );
}

/// qwen35 adds to the reserve its DeltaNet scratch and the attention's `qg`, an f32 q and an f32
/// gate per head; with no SSM dims only `qg` is left.
#[test]
fn act_reserve_prices_qg_for_qwen35() {
    let bare = Config {
        n_head: 16,
        head_dim: 256,
        n_embd: 2048,
        n_ff: 12288,
        vocab: 32_000,
        ..Default::default()
    };
    let qwen35 = Config {
        qwen35: true,
        ..bare.clone()
    };
    let (ctx, ubatch) = (4096usize, 1024usize);
    let rows: u64 = 1024;
    let qg = rows * 2 * 16 * 256 * 4;
    assert_eq!(
        super::dense_act_reserve_at(&qwen35, ctx, ubatch)
            - super::dense_act_reserve_at(&bare, ctx, ubatch),
        qg * super::ACT_RESERVE_PAD.0 / super::ACT_RESERVE_PAD.1
    );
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

/// The start-up VRAM wait stops at the FIRST reading whose placement decision improves, and
/// returns THAT reading — not the stale first one and not the last read. Three reads, two
/// sleeps: the bound is up to a second away and must not be waited out.
#[cfg(vulkan_backend)]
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
#[cfg(vulkan_backend)]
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

/// A reading that already decides the placement costs exactly one read and no sleep — the
/// reason arming the wait only on a short reading is acceptable.
#[cfg(vulkan_backend)]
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
        (room, estimate),
        "a cache that cannot spill releases nothing"
    );

    let (read_room, read_reclaimable) = super::placement_room(&be, true);
    assert_eq!(
        (read_room, read_reclaimable),
        (room + returned, 0),
        "the release comes before the readings, and what it returned is room"
    );
}

#[test]
fn placement_pins_are_per_scope_not_process_global() {
    // Two independent sessions' pins are isolated. Session A pins a chunk; inside A's scope the
    // readers see it, and OUTSIDE any scope (or in a fresh session B's scope) they are unset, so
    // A's decision never reaches B.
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

/// CPU backends report `act_arena() == false` and read the separate-buffer baseline, while a
/// scope carrying `act_arena = true` (including via [`super::enter_backend_scope`]) lowers
/// [`super::dense_act_reserve_at`] to the planned-arena estimate and restores on drop.
#[test]
fn act_arena_reserve_is_scoped_and_off_on_cpu() {
    let cpu = infr_cpu::CpuBackend::new();
    assert!(!cpu.act_arena());
    let cfg = gemma3_12b();
    let (ctx, ub) = (32_768usize, 1024usize);
    let separate = super::dense_act_reserve_for(&cfg, ctx, ub, false);
    let arena = super::dense_act_reserve_for(&cfg, ctx, ub, true);
    assert!(arena < separate);
    {
        let _cpu = super::enter_backend_scope(&cpu).expect("no scope was active");
        assert_eq!(super::dense_act_reserve_at(&cfg, ctx, ub), separate);
    }
    let _outer = PlacementScope::enter(std::sync::Arc::new(
        PlacementPins::default().with_act_arena(true),
    ));
    assert_eq!(super::dense_act_reserve_at(&cfg, ctx, ub), arena);

    // An independent scope from a backend reporting `act_arena() == true` propagates it.
    let vk_arena = RoomOnly::vulkan(1 << 30).with_act_arena(true);
    {
        let _inner = PlacementScope::enter(std::sync::Arc::new(
            PlacementPins::for_caps(&vk_arena.capabilities()).with_act_arena(vk_arena.act_arena()),
        ));
        super::debug_assert_pins_for(&vk_arena);
        assert_eq!(super::dense_act_reserve_at(&cfg, ctx, ub), arena);
    }
}

/// Under `act_arena = true`, the non-flash score tile is added without the 1.5x or 1.15x pad:
/// doubling the context on a head-dim-256 model grows the reserve by the exact tile delta,
/// still capped at [`super::NONFA_TILE_BIND_MAX_BYTES`].
#[test]
fn act_arena_reserve_scales_without_padding_32k_score_tile() {
    let cfg = gemma3_12b();
    let ub = 1024usize;
    let at_16k = super::dense_act_reserve_for(&cfg, 16_384, ub, true);
    let at_32k = super::dense_act_reserve_for(&cfg, 32_768, ub, true);
    let expected_tile_delta = 1024u64 * 4 * cfg.n_head as u64 * (32_768 - 16_384);
    assert_eq!(
        at_32k - at_16k,
        expected_tile_delta,
        "arena reserve must not multiply the score tile by any safety pad"
    );
    let sep_delta = super::dense_act_reserve_for(&cfg, 32_768, ub, false)
        - super::dense_act_reserve_for(&cfg, 16_384, ub, false);
    assert_eq!(
        sep_delta,
        expected_tile_delta * super::ACT_RESERVE_PAD.0 / super::ACT_RESERVE_PAD.1
    );
    assert!(at_32k < super::dense_act_reserve_for(&cfg, 32_768, ub, false));

    // At 65,536 and 131,072 tokens (`1024 * 4 * 16 * 65_536 > u32::MAX`) the binding cap applies.
    let at_128k = super::dense_act_reserve_for(&cfg, 131_072, ub, true);
    let at_64k = super::dense_act_reserve_for(&cfg, 65_536, ub, true);
    assert_eq!(at_128k, at_64k);
    assert_eq!(
        at_128k - at_32k,
        super::NONFA_TILE_BIND_MAX_BYTES - (1024u64 * 4 * cfg.n_head as u64 * 32_768)
    );
}

/// The reserve of `cfg` at `ctx` and `ubatch` in a scope that prices the score tile or not, with
/// the activation arena on or off.
fn reserve_pricing_tile(
    cfg: &Config,
    ctx: usize,
    ubatch: usize,
    score_tile: bool,
    act_arena: bool,
) -> u64 {
    let _scope = PlacementScope::enter(std::sync::Arc::new(
        PlacementPins::default().with_score_tile(score_tile),
    ));
    super::dense_act_reserve_for(cfg, ctx, ubatch, act_arena)
}

/// A backend with no use for the score tile is charged a short turn's split-K partials in its
/// place: 63 rows, one chunk per 512 keys and at least 64 of them.
#[test]
fn a_device_without_the_score_tile_is_not_charged_for_it() {
    let cfg = gemma3_12b();
    let (ctx, ubatch) = (32_768usize, 1024usize);
    let tile = 1024u64 * 4 * 16 * 32_768;
    let split = 63u64 * 16 * 64 * (256 + 2) * 4;
    assert_eq!(
        reserve_pricing_tile(&cfg, ctx, ubatch, true, true)
            - reserve_pricing_tile(&cfg, ctx, ubatch, false, true),
        tile - split
    );
    assert_eq!(
        reserve_pricing_tile(&cfg, ctx, ubatch, true, false)
            - reserve_pricing_tile(&cfg, ctx, ubatch, false, false),
        tile * super::ACT_RESERVE_PAD.0 / super::ACT_RESERVE_PAD.1 - split
    );
}

/// A head-128 no-window model is charged the part of a short turn's split-K partials beyond its
/// `nonfa_pv` room whenever the bound exceeds `nonfa_pv`; at 512 rows and up at 4096 keys the
/// price does not change, and at 40960 keys the 128-row price stays no larger than the 256-row one.
#[test]
fn a_head128_model_without_a_window_prices_short_turn_split_shortfall() {
    let cfg = qwen3_14b();
    let ctx = 4096usize;
    let split = 63u64 * 40 * 33 * (128 + 2) * 4;
    for arena in [false, true] {
        for rows in [128u64, 256] {
            let pv_extra = rows * 40 * (32 * 128 + 64);
            let shortfall = split - pv_extra;
            assert_eq!(
                reserve_pricing_tile(&cfg, ctx, rows as usize, false, arena)
                    - reserve_pricing_tile(&cfg, ctx, rows as usize, true, arena),
                shortfall,
                "arena {arena}: short turn at {rows} rows"
            );
        }
        assert_eq!(
            reserve_pricing_tile(&cfg, ctx, 512, false, arena),
            reserve_pricing_tile(&cfg, ctx, 512, true, arena),
            "arena {arena}: 512-row rung must be unchanged at 4096 keys"
        );
        assert!(
            reserve_pricing_tile(&cfg, 40_960, 128, false, arena)
                <= reserve_pricing_tile(&cfg, 40_960, 256, false, arena),
            "arena {arena}: the 128-row price must not exceed the 256-row price at 40960 keys"
        );
    }
}

/// A head-128 no-window shape with one KV head (8 and 16 Q heads, 32768 keys, 23-row turn below
/// `attn_nc_fa.min_head_rows = 24`) covers the 12.25 MB / 24.49 MB rows-batched split-K partials
/// (`23 * n_head * 128 * 130 * 4` bytes) across turn and placement chunk heights.
#[test]
fn a_head128_no_window_one_kv_head_covers_rows_batched_partials() {
    let ctx = 32_768usize;
    let turn = 23usize;
    let batched_chunks = 128u64; // 32768 / 256
    for (n_head, expected_partials) in [(8usize, 12_247_040u64), (16usize, 24_494_080u64)] {
        assert_eq!(
            expected_partials,
            turn as u64 * n_head as u64 * batched_chunks * (128 + 2) * 4
        );
        let cfg = Config {
            n_layer: 1,
            n_head,
            n_kv: 1,
            head_dim: 128,
            vocab: 151_936,
            ..Default::default()
        };
        assert_eq!(
            super::head128_split_bound(&cfg, ctx, turn),
            expected_partials
        );
        assert_eq!(
            super::head128_split_bound(&cfg, ctx, 128),
            expected_partials
        );
        for arena in [false, true] {
            for ub in [turn, 128, 256, 512, 1024] {
                let reserve = reserve_pricing_tile(&cfg, ctx, ub, false, arena);
                assert!(
                    reserve >= expected_partials,
                    "n_head={n_head} arena={arena} ub={ub}: reserve {reserve} < partials {expected_partials}"
                );
            }
        }
    }
}

/// A head-128 no-window shape with two KV heads (16 Q heads, 131072 keys, 11-row turn below
/// `attn_nc_fa.min_head_rows = 24`) covers the 46.86 MB rows-batched split-K partials
/// (`11 * 16 * 512 * 130 * 4` bytes) and never falls as `ubatch` grows.
#[test]
fn a_head128_no_window_two_kv_heads_covers_rows_batched_partials_at_depth() {
    let ctx = 131_072usize;
    let turn = 11usize;
    let batched_chunks = 512u64; // 131072 / 256
    let expected_partials = turn as u64 * 16 * batched_chunks * (128 + 2) * 4;
    assert_eq!(expected_partials, 46_858_240);
    let cfg = Config {
        n_layer: 1,
        n_head: 16,
        n_kv: 2,
        head_dim: 128,
        vocab: 151_936,
        ..Default::default()
    };
    assert_eq!(
        super::head128_split_bound(&cfg, ctx, turn),
        expected_partials
    );
    assert_eq!(
        super::head128_split_bound(&cfg, ctx, 128),
        expected_partials
    );
    for arena in [false, true] {
        let mut prev = 0u64;
        for ub in [turn, 128, 256, 512, 1024] {
            let reserve = reserve_pricing_tile(&cfg, ctx, ub, false, arena);
            assert!(
                reserve >= expected_partials,
                "arena={arena} ub={ub}: reserve {reserve} < partials {expected_partials}"
            );
            assert!(
                reserve >= prev,
                "arena={arena} ub={ub}: reserve {reserve} fell below previous {prev}"
            );
            prev = reserve;
        }
    }
}

/// A head-128 no-window model with a quantized KV cache prices `kvdeq_k`/`kvdeq_v` (33.55 MB for
/// 16 heads, 2 KV heads at 32768 keys) independently of whether `Backend::attn_score_tile` is on.
#[test]
fn a_head128_no_window_prices_kvdeq_independently_of_score_tile() {
    let cfg = Config {
        n_layer: 2,
        n_head: 16,
        n_kv: 2,
        head_dim: 128,
        vocab: 151_936,
        ..Default::default()
    };
    let ctx = 32_768usize;
    let expected_kvdeq = (ctx * cfg.n_kv * cfg.head_dim * 2 * 2) as u64;
    assert_eq!(expected_kvdeq, 33_554_432);
    for score_tile in [false, true] {
        let _scope = PlacementScope::enter(std::sync::Arc::new(
            PlacementPins::default().with_score_tile(score_tile),
        ));
        for arena in [false, true] {
            for ub in [128usize, 1024] {
                let f16_res = super::dense_act_reserve_for_kv(
                    &cfg,
                    ctx,
                    ub,
                    arena,
                    false,
                    DType::F16,
                    DType::F16,
                );
                for dt in [DType::Q8_0, DType::Q4_0, DType::Bf16, DType::Turbo3] {
                    let quant_res =
                        super::dense_act_reserve_for_kv(&cfg, ctx, ub, arena, false, dt, dt);
                    assert_eq!(
                        quant_res - f16_res,
                        expected_kvdeq,
                        "score_tile={score_tile} arena={arena} ub={ub} dt={dt:?}: kvdeq delta mismatch"
                    );
                }
            }
        }
    }
}

/// A head-128 model with a sliding window is charged the part of the adaptive grid's 63-row,
/// 33-chunk bound beyond its `nonfa_pv` room below the 256-row rung, floored by the chunked
/// short-turn partials clamped to the tile-shaped size; the 256-row rung is unchanged.
#[test]
fn a_head128_model_with_a_window_prices_the_33_chunk_bound_below_256_rows() {
    let cfg = Config {
        n_head: 16,
        n_kv: 4,
        head_dim: 128,
        head_dim_swa: 128,
        swa_window: 256,
        swa_pattern: 6,
        ..qwen3_14b()
    };
    let ctx = 4096usize;
    let rows = 128u64;
    let natural = 63u64 * 16 * 33 * (128 + 2) * 4;
    let pv_extra = rows * 16 * (32 * 128 + 64);
    let split = natural - pv_extra;
    let tile_rows = rows * 4 * 16 * 512;
    let padded_tile = tile_rows * super::ACT_RESERVE_PAD.0 / super::ACT_RESERVE_PAD.1;
    assert!(
        split > tile_rows,
        "the natural shortfall is above the tile-shaped clamp"
    );
    assert_eq!(
        reserve_pricing_tile(&cfg, ctx, 128, false, true)
            - reserve_pricing_tile(&cfg, ctx, 128, true, true),
        split - tile_rows,
        "arena: the shortfall replaces the clamped tile term"
    );
    assert_eq!(
        reserve_pricing_tile(&cfg, ctx, 128, false, false)
            - reserve_pricing_tile(&cfg, ctx, 128, true, false),
        split - padded_tile,
        "separate: the shortfall replaces the padded tile term"
    );
    assert_eq!(
        reserve_pricing_tile(&cfg, ctx, 256, false, true),
        reserve_pricing_tile(&cfg, ctx, 256, true, true),
        "arena: 256-row rung unchanged"
    );
    assert!(
        reserve_pricing_tile(&cfg, 40_960, 128, false, true)
            <= reserve_pricing_tile(&cfg, 40_960, 256, false, true),
        "the 128-row price stays no larger than the 256-row price at 40960 keys"
    );
}

/// Outside the head-128 rung below 256 rows, a wide-head model's stand-in never exceeds the tile:
/// a 512-wide head keeps the split term above the tile at 64 tokens, so removing the clamp fails.
#[test]
fn a_wide_head_without_the_score_tile_is_never_charged_more() {
    let cfg = Config {
        n_head: 16,
        head_dim: 512,
        head_dim_swa: 512,
        swa_window: 0,
        swa_pattern: 0,
        ..gemma3_12b()
    };
    for ctx in [1usize, 64, 256, 4096] {
        for arena in [false, true] {
            assert!(
                reserve_pricing_tile(&cfg, ctx, 1024, false, arena)
                    <= reserve_pricing_tile(&cfg, ctx, 1024, true, arena),
                "ctx {ctx}, arena {arena}"
            );
        }
    }
}

/// A head 128 wide or less prices the rows-batched grid's 256-key chunks (and the full context,
/// not an SWA ring's window + chunk), so a raised flash row floor cannot outgrow the split term.
#[test]
fn a_head_of_128_or_less_prices_the_rows_batched_256_key_chunks() {
    let cfg = Config {
        n_layer: 32,
        n_head: 32,
        n_kv: 8,
        head_dim: 128,
        head_dim_swa: 128,
        swa_window: 1024,
        swa_pattern: 6,
        ..gemma3_12b()
    };
    let (ctx, ubatch) = (32_768usize, 1024usize);
    let tile = 1024u64 * 4 * 32 * (1024 + 1024);
    let split = 63u64 * 32 * 128 * (128 + 2) * 4;
    assert_eq!(
        reserve_pricing_tile(&cfg, ctx, ubatch, true, true)
            - reserve_pricing_tile(&cfg, ctx, ubatch, false, true),
        tile - split
    );
    assert_eq!(
        reserve_pricing_tile(&cfg, ctx, ubatch, true, false)
            - reserve_pricing_tile(&cfg, ctx, ubatch, false, false),
        tile * super::ACT_RESERVE_PAD.0 / super::ACT_RESERVE_PAD.1 - split
    );
}

/// A scope made for a backend that can use the tile is charged exactly as default pins are, which
/// the CPU backend's are too; one made for a backend that cannot is charged less.
#[test]
fn a_scope_prices_the_score_tile_as_its_backend_says() {
    let cfg = gemma3_12b();
    let (ctx, ubatch) = (32_768usize, 1024usize);
    let unscoped = super::dense_act_reserve_at(&cfg, ctx, ubatch);
    assert_eq!(
        unscoped,
        reserve_pricing_tile(&cfg, ctx, ubatch, true, false)
    );
    for be in [
        Box::new(infr_cpu::CpuBackend::new()) as Box<dyn infr_core::backend::Backend>,
        Box::new(RoomOnly::vulkan(1 << 30)),
    ] {
        let _scope = super::enter_backend_scope(be.as_ref()).expect("no scope was active");
        assert_eq!(super::dense_act_reserve_at(&cfg, ctx, ubatch), unscoped);
    }
    let without = RoomOnly::vulkan(1 << 30).without_score_tile();
    let _scope = super::enter_backend_scope(&without).expect("no scope was active");
    super::debug_assert_pins_for(&without);
    assert!(super::dense_act_reserve_at(&cfg, ctx, ubatch) < unscoped);
}

/// The lightning indexer's score buffer grows with the depth on every device, so a model that has
/// one keeps the tile's price.
#[test]
fn a_model_with_a_lightning_indexer_keeps_the_score_tile_price() {
    let cfg = Config {
        indexer_top_k: 2048,
        ..gemma3_12b()
    };
    for arena in [false, true] {
        assert_eq!(
            reserve_pricing_tile(&cfg, 32_768, 1024, false, arena),
            reserve_pricing_tile(&cfg, 32_768, 1024, true, arena)
        );
    }
}

/// A canvas pass always takes split-K over its canvas rows on every device, so a model with one
/// keeps the tile's price.
#[test]
fn a_model_with_a_canvas_pass_keeps_the_score_tile_price() {
    let cfg = Config {
        n_layer: 30,
        n_head: 16,
        n_kv: 2,
        head_dim: 512,
        head_dim_swa: 256,
        swa_window: 1024,
        swa_pattern: 6,
        canvas_length: 256,
        ..gemma3_12b()
    };
    for arena in [false, true] {
        assert_eq!(
            reserve_pricing_tile(&cfg, 65_536, 256, false, arena),
            reserve_pricing_tile(&cfg, 65_536, 256, true, arena)
        );
    }
}

/// On a Qwen3.5-0.8B-like shape at its 262144 default context, a 7 GiB budget for KV and
/// activations holds the 1024-row chunk without the score tile and only the 256-row one with it.
#[test]
fn a_hybrid_model_keeps_the_full_chunk_without_the_score_tile() {
    let cfg = Config {
        n_layer: 24,
        n_embd: 1024,
        n_ff: 3584,
        n_head: 8,
        n_kv: 2,
        head_dim: 256,
        head_dim_swa: 256,
        qwen35: true,
        full_attn_interval: 4,
        ssm_d_conv: 4,
        ssm_d_inner: 2048,
        ssm_d_state: 128,
        ssm_n_group: 8,
        ssm_dt_rank: 64,
        n_ctx_train: 262_144,
        ..Default::default()
    };
    let ec = EngineConfig::default();
    let ctx = 262_144;
    let chunk = |score_tile: bool| {
        let _scope = PlacementScope::enter(std::sync::Arc::new(
            PlacementPins::default()
                .with_act_arena(true)
                .with_score_tile(score_tile),
        ));
        super::ubatch_candidates(&ec).into_iter().find(|&ub| {
            let ring = super::placement_ring(&cfg, &ec, DType::F16, DType::F16);
            let kv = super::kv_bytes_estimate_fmt(
                &cfg,
                ctx,
                ring,
                ub,
                super::KvAlign::NONE,
                DType::F16,
                DType::F16,
            );
            kv + super::dense_act_reserve_at(&cfg, ctx, ub) <= 7 << 30
        })
    };
    assert_eq!(chunk(false), Some(1024));
    assert_eq!(chunk(true), Some(256));
}

/// Vulkan prefill's `kvdeq_k`/`kvdeq_v` f16 scratch adds zero bytes for an f16/f16 cache, the
/// exact K-side bytes (`n_kv * head_dim * want_ctx * 2`) when K alone is non-f16, and both sides'
/// bytes when both K and V are non-f16 (64 MiB per side = 128 MiB for Qwen3-14B at 32k tokens),
/// without inflating either term by `ACT_RESERVE_PAD` or `ACT_ARENA_RESERVE_PAD`.
#[test]
fn act_reserve_prices_kvdeq_for_non_f16_kv() {
    let cfg = qwen3_14b();
    let (ctx, ubatch) = (32_768usize, 1024usize);
    let side_bytes = (cfg.n_kv * cfg.head_dim * ctx * 2) as u64;
    assert_eq!(side_bytes, 64 << 20);

    for arena in [false, true] {
        let base = super::dense_act_reserve_for(&cfg, ctx, ubatch, arena);
        assert_eq!(
            super::dense_act_reserve_for_kv(
                &cfg,
                ctx,
                ubatch,
                arena,
                false,
                DType::F16,
                DType::F16
            ),
            base,
            "arena={arena}: f16/f16 must add 0 kvdeq bytes"
        );
        for dt in [DType::Q8_0, DType::Q4_0, DType::Bf16, DType::Turbo3] {
            assert_eq!(
                super::dense_act_reserve_for_kv(&cfg, ctx, ubatch, arena, false, dt, DType::F16)
                    - base,
                side_bytes,
                "arena={arena}, {dt:?}/f16 must add exact kvdeq_k bytes"
            );
            assert_eq!(
                super::dense_act_reserve_for_kv(&cfg, ctx, ubatch, arena, false, DType::F16, dt)
                    - base,
                side_bytes,
                "arena={arena}, f16/{dt:?} must add exact kvdeq_v bytes"
            );
            assert_eq!(
                super::dense_act_reserve_for_kv(&cfg, ctx, ubatch, arena, false, dt, dt) - base,
                2 * side_bytes,
                "arena={arena}, {dt:?}/{dt:?} must add both kvdeq_k and kvdeq_v bytes"
            );
        }
    }

    // Scoped under `act_arena = true`, `dense_act_reserve_with_kv` prices the same term, and
    // `kv_fit_ctx_in_budget` sees the difference: a budget sized to the f16 reserve + q8_0 KV
    // admits 32768 tokens only without `kvdeq` and clamps below 32768 once `kvdeq` is priced.
    let ec = EngineConfig::default();
    let align = super::KvAlign::NONE;
    let q8_kv =
        super::kv_bytes_estimate_fmt(&cfg, ctx, false, ubatch, align, DType::Q8_0, DType::Q8_0);
    let _arena_scope = PlacementScope::enter(std::sync::Arc::new(
        PlacementPins::default().with_act_arena(true),
    ));
    let f16_act = super::dense_act_reserve_for(&cfg, ctx, ubatch, true);
    let q8_act =
        super::dense_act_reserve_with_kv(&cfg, ctx, ubatch, false, DType::Q8_0, DType::Q8_0);
    assert_eq!(q8_act - f16_act, 2 * side_bytes);
    let budget_without_kvdeq = q8_kv + f16_act;
    assert!(
        super::kv_fit_ctx_in_budget(
            &cfg,
            &ec,
            budget_without_kvdeq,
            &[ubatch],
            align,
            DType::Q8_0,
            DType::Q8_0,
        )
        .is_some_and(|fit| fit < ctx),
        "a budget omitting kvdeq must not fit {ctx} tokens for Q8_0 KV"
    );
    assert_eq!(
        super::kv_fit_ctx_in_budget(
            &cfg,
            &ec,
            q8_kv + q8_act,
            &[ubatch],
            align,
            DType::Q8_0,
            DType::Q8_0,
        ),
        Some(ctx)
    );
}

/// Sliding-window ring sizing, DeepSeek4's shared K/V cache, and MLA's f16-only guard in
/// `kvdeq` scratch pricing.
#[test]
fn act_reserve_prices_swa_ring_and_shared_kv_for_kvdeq() {
    let (ctx, ubatch) = (32_768usize, 1024usize);

    // Mixed SWA + full-context model (gemma3-12b) with Q8_0 ring vs non-ring Q4_0:
    // - Arena reuses op-local `kvdeq` across layers, so peak is the full-context layer.
    // - Separate `ScratchPool` retains distinct SWA and full sizes simultaneously during a chunk.
    let gemma = gemma3_12b();
    let full_side = (gemma.n_kv * gemma.head_dim * ctx * 2) as u64;
    let ring_rows = (gemma.swa_window + ubatch).next_multiple_of(64);
    let swa_side = (gemma.n_kv * gemma.head_dim * ring_rows * 2) as u64;
    assert_eq!(
        super::dense_act_reserve_for_kv(&gemma, ctx, ubatch, true, true, DType::Q8_0, DType::Q8_0)
            - super::dense_act_reserve_for(&gemma, ctx, ubatch, true),
        2 * full_side
    );
    assert_eq!(
        super::dense_act_reserve_for_kv(&gemma, ctx, ubatch, false, true, DType::Q8_0, DType::Q8_0)
            - super::dense_act_reserve_for(&gemma, ctx, ubatch, false),
        2 * (swa_side + full_side)
    );
    // Low-bit formats do not ring even if `ring = true` is passed, so all layers match `full_side`.
    assert_eq!(
        super::dense_act_reserve_for_kv(&gemma, ctx, ubatch, false, true, DType::Q4_0, DType::Q4_0)
            - super::dense_act_reserve_for(&gemma, ctx, ubatch, false),
        2 * full_side
    );

    // Purely sliding-window model (`swa_layers` all true) with Q8_0 ring only holds `swa_side`.
    let swa_only = Config {
        swa_layers: vec![true; gemma.n_layer],
        ..gemma.clone()
    };
    assert_eq!(
        super::dense_act_reserve_for_kv(
            &swa_only,
            ctx,
            ubatch,
            true,
            true,
            DType::Q8_0,
            DType::Q8_0
        ) - super::dense_act_reserve_for(&swa_only, ctx, ubatch, true),
        2 * swa_side
    );

    // DeepSeek4 aliases `v_cache = k_cache`, so `kvdeq_v` is not allocated even when K is non-f16.
    let dsv4 = Config {
        n_layer: 4,
        n_head: 16,
        n_kv: 1,
        head_dim: 128,
        deepseek4: true,
        ..Default::default()
    };
    let dsv4_k_only = (dsv4.head_dim * ctx * 2) as u64;
    assert_eq!(
        super::dense_act_reserve_for_kv(&dsv4, ctx, ubatch, true, false, DType::Q8_0, DType::Q8_0)
            - super::dense_act_reserve_for(&dsv4, ctx, ubatch, true),
        dsv4_k_only
    );

    // DeepSeek2 MLA is f16-only on GPU and never allocates `kvdeq`.
    let mla = Config {
        n_layer: 4,
        deepseek2: true,
        kv_lora_rank: 512,
        qk_rope_dim: 64,
        ..Default::default()
    };
    assert_eq!(
        super::dense_act_reserve_for_kv(&mla, ctx, ubatch, true, false, DType::Q8_0, DType::Q8_0),
        super::dense_act_reserve_for(&mla, ctx, ubatch, true)
    );
}

/// Causal non-SWA `head_dim == 256` models skip the `nonfa_s` score tile when the backend runs
/// `attn_flash.hd256`, and under `act_arena = true` MoE routing and DeltaNet split-scan scratch
/// are priced once inside their layer phase instead of stacked across layers; SWA, indexer,
/// canvas, and non-causal shapes keep the score tile even when `flash_hd256` is active.
#[test]
fn hd256_flash_no_window_skips_score_tile_and_act_arena_keeps_one_layer_of_op_scratch() {
    const MIB: u64 = 1 << 20;
    let qwen36 = Config {
        n_layer: 40,
        n_head: 16,
        n_kv: 2,
        n_kv_swa: 2,
        head_dim: 256,
        head_dim_swa: 256,
        n_embd: 2048,
        n_ff: 6144,
        vocab: 248_320,
        qwen35: true,
        full_attn_interval: 4,
        ssm_d_conv: 4,
        ssm_d_inner: 4096,
        ssm_d_state: 128,
        ssm_n_group: 16,
        ssm_dt_rank: 32,
        moe: Some(test_moe(256, 8, 512)),
        ..Default::default()
    };
    let reserve_with = |cfg: &Config, ctx: usize, ub: usize, flash_hd256: bool| {
        let _scope = PlacementScope::enter(std::sync::Arc::new(
            PlacementPins::default()
                .with_act_arena(true)
                .with_flash_hd256(flash_hd256),
        ));
        super::dense_act_reserve_for(cfg, ctx, ub, true)
    };

    let without_flash = reserve_with(&qwen36, 33_536, 1024, false);
    let with_flash = reserve_with(&qwen36, 33_536, 1024, true);
    assert!(
        without_flash > 2000 * MIB,
        "without flash_hd256 the 32k score tile dominates: {without_flash}"
    );
    assert!(
        with_flash < 260 * MIB,
        "with flash_hd256 and 1-layer arena op scratch, Qwen3.6 reserve must stay under 260 MiB: \
         got {with_flash}"
    );
    // At 1024 rows `attn_pv_extra` (135.3 MB) exceeds `split_shortfall` through 270k context, so
    // the reserve does not grow with depth across 4k..33k.
    assert_eq!(
        reserve_with(&qwen36, 33_536, 1024, true),
        reserve_with(&qwen36, 4096, 1024, true)
    );
    // Below 64 rows at deep context, `fold_bound` covers 32 splits x 64 padded rows of
    // `(flash_po, flash_pm, flash_pl)` (`head_dim + 2` floats per head), surpassing both
    // `hd256_split_bound` and `attn_pv_extra`.
    let fold_with_pm_pl = 32u64 * 64 * qwen36.n_head as u64 * (qwen36.head_dim as u64 + 2) * 4;
    let pv_64 = 64u64 * (32 * qwen36.n_head as u64 * qwen36.head_dim as u64 + 64 * 16);
    assert_eq!(
        reserve_with(&qwen36, 8192, 32, true) - reserve_with(&qwen36, 64, 32, true),
        fold_with_pm_pl - pv_64
    );
    // At 128 rows and 33k context, `hd256_split_bound`'s sub-deep floor (63 rows x 33 chunks)
    // beats `fold_bound`, adding its exact shortfall above `attn_pv_extra`.
    let split_128 = 63u64 * 33 * qwen36.n_head as u64 * (qwen36.head_dim as u64 + 2) * 4;
    let pv_128 = 128u64 * (32 * qwen36.n_head as u64 * qwen36.head_dim as u64 + 64 * 16);
    assert_eq!(
        reserve_with(&qwen36, 33_536, 128, true) - reserve_with(&qwen36, 128, 128, true),
        split_128 - pv_128
    );
    // Past 262,144 keys (`ATTN_MROWS_CHUNK * ATTN_MAX_CHUNKS`), `hd256_split_bound` uses
    // `attn_flash.min_head_rows = 64` (up to 31 rows when `n_kv = 2`) with no batched cap,
    // beating both `head128_split_bound` and 1024-row `attn_pv_extra`.
    let deep_split_512k = 31u64 * 512 * qwen36.n_head as u64 * (qwen36.head_dim as u64 + 2) * 4;
    let pv_1024 = 1024u64 * (32 * qwen36.n_head as u64 * qwen36.head_dim as u64 + 64 * 16);
    assert_eq!(
        reserve_with(&qwen36, 524_288, 1024, true) - with_flash,
        deep_split_512k - pv_1024
    );

    // SWA, indexer, canvas, and non-causal models still price the score tile under `flash_hd256`.
    let swa = gemma3_12b();
    assert_eq!(
        reserve_with(&swa, 32_768, 1024, true),
        reserve_with(&swa, 32_768, 1024, false)
    );
    for blocked in [
        Config {
            indexer_top_k: 2048,
            ..qwen36.clone()
        },
        Config {
            canvas_length: 256,
            ..qwen36.clone()
        },
        Config {
            non_causal: true,
            ..qwen36.clone()
        },
    ] {
        assert_eq!(
            reserve_with(&blocked, 33_536, 1024, true),
            reserve_with(&blocked, 33_536, 1024, false)
        );
    }
}
