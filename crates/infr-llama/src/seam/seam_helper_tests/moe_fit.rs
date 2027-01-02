//! The MoE expert budget, pager pools and upload ring.

use super::*;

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
    assert_eq!(super::moe_expert_budget(&mx550, dense, 0, kv, FIXED), None);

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

/// A layer with a bank the load rewrites keeps all its banks resident: the pager binds none of
/// them, holds no slot for them, and their bytes are the ones a paged placement holds beside it.
#[test]
fn a_layer_with_a_rewritten_bank_stays_resident_as_a_whole() {
    use infr_testkit::gguf::{Fill, SyntheticModel, TempGguf, TensorSpec};
    let bank = |name: &str, dt| TensorSpec::new(name, vec![256, 4], Fill::Quant(dt));
    let g = TempGguf::write(
        "moe-unpaged-layer",
        &SyntheticModel {
            meta: vec![],
            tensors: vec![
                bank("blk.0.ffn_gate_exps.weight", DType::Q8_0),
                bank("blk.0.ffn_up_exps.weight", DType::Q8_0),
                bank("blk.0.ffn_down_exps.weight", DType::Q8_0),
                bank("blk.1.ffn_gate_exps.weight", DType::I2S),
                bank("blk.1.ffn_up_exps.weight", DType::Q8_0),
                bank("blk.1.ffn_down_exps.weight", DType::Q8_0),
                bank("blk.2.ffn_gate_up_exps.weight", DType::Q8_0),
                bank("blk.2.ffn_down_exps.weight", DType::I2S),
                // Past the model's layers: in no set, and counted by none.
                bank("blk.3.ffn_gate_exps.weight", DType::I2S),
            ],
        },
    );
    let g = Gguf::open(g.path()).expect("open the fixture");
    let cfg = Config {
        n_layer: 3,
        moe: Some(test_moe(4, 1, 8)),
        ..Default::default()
    };
    let unpaged = super::unpaged_expert_layers(&g, &cfg);
    assert_eq!(unpaged.iter().copied().collect::<Vec<_>>(), [1, 2]);
    for t in g.tensors() {
        let paged = t.name.starts_with("blk.0.");
        assert_eq!(
            super::moe_bank_pages(&t.name, &cfg, &unpaged),
            paged,
            "{}",
            t.name
        );
    }
    // Four experts for each of layer 0's three banks, and nothing for the other layers.
    let blocks: usize = super::moe_pool_blocks(&g, &cfg, 3)
        .iter()
        .map(|&(_, _, n)| n)
        .sum();
    assert_eq!(blocks, 12);
    // Q8_0 takes 34 bytes for 32 values; a rewritten bank loads as F16.
    let (q8, f16) = (1024 / 32 * 34, 1024 * 2);
    assert_eq!(
        super::unpaged_expert_bytes(&g, &cfg, infr_core::Exl3Weights::Refused),
        3 * q8 + 2 * f16
    );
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
    // Accepting on the whole ladder would admit a far larger window, whose grant at the session's
    // chunk is below the floor — the pager would take more than the fit left.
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
    let grant_l = super::moe_expert_budget(&vram, resident, staging, kv_l, act_l);
    // What the ladder window costs beyond the minimum's: its extra cache and activation. More
    // than the floors the fit left, so the grant at the session's chunk is overdrawn whole (and
    // past the ceiling altogether once the activation reserve exceeds what the pager held).
    let extra = kv_l.saturating_sub(kv) + act_l.saturating_sub(act);
    assert!(
        extra > floor + ring,
        "the ladder fit of {ladder} tokens costs {extra} bytes more than the minimum at the \
         {ub}-row chunk, not more than the {floor}-byte floor + {ring}-byte ring"
    );
    assert_eq!(
        grant_l, None,
        "the ladder fit of {ladder} tokens overflows at the {ub}-row chunk: the {floor}-byte \
         floor + {ring}-byte ring + activation reserve are not covered"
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
/// the arenas inside it. A split that gave every pool a proportional share and lifted the
/// below-floor pools afterwards would give the arenas the grant plus every lifted pool's shortfall
/// — hundreds of MiB on a model whose bumped layers leave most pools below their floor.
#[test]
fn moe_pool_floors_do_not_overdraw_the_grant() {
    const MIB: u64 = 1 << 20;
    let n_expert = 8usize;
    // One narrow layer of Gate and five wider layers of Down: the narrow Gate pool's
    // proportional share falls below its own floor, while the wider Down pool's stays above
    // it — so lifting Gate afterwards would overrun the grant.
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

/// An `INFR_CACHE` percentage is of the allocatable room, not of the free figure the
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

/// With `act_arena` active, the lower activation reserve frees the saved VRAM directly into
/// [`super::moe_expert_budget`] at 32k context.
#[test]
fn act_arena_grows_moe_expert_budget_at_32k() {
    const GIB: u64 = 1 << 30;
    let cfg = Config {
        n_layer: 48,
        n_head: 32,
        n_kv: 4,
        head_dim: 128,
        n_embd: 2048,
        n_ff: 6144,
        vocab: 151_936,
        moe: Some(test_moe(128, 8, 768)),
        ..Default::default()
    };
    let ec = EngineConfig::default();
    let vram = xtx(XTX_FREE);
    let (dense, kv) = (3 * GIB, 3 * GIB);
    let (ctx, ub) = (32_768usize, 1024usize);

    let act_sep = super::dense_act_reserve_for(&cfg, ctx, ub, false);
    let act_arena = super::dense_act_reserve_for(&cfg, ctx, ub, true);
    let budget_sep = super::moe_expert_budget(&vram, dense, 0, kv, act_sep).expect("fits");
    let budget_arena = super::moe_expert_budget(&vram, dense, 0, kv, act_arena).expect("fits");
    let gain = budget_arena - budget_sep;
    assert_eq!(
        budget_arena,
        super::net_of_preload_weight_overhead(
            vram.alloc_room() - (dense + vram.post_kv_reserve + kv + act_arena),
            vram.weight_overhead_bp,
        )
    );
    assert!(
        gain > 500 * (1 << 20),
        "expected >500 MiB expert budget gain at 32k, got {gain}",
    );

    let _scope = PlacementScope::enter(std::sync::Arc::new(
        PlacementPins::default().with_act_arena(true),
    ));
    let (_, scoped_act) = super::moe_kv_and_act_at(&cfg, &ec, ctx, ub, super::KvAlign::NONE);
    assert_eq!(scoped_act, act_arena);
}

/// Host-gathered `per_layer_token_embd.weight` (and `.scale`) are never uploaded to VRAM on
/// `qwen4exp` (`qwen4_ple`) or `deepseek41` / `hy_v4_flash` (`dsv41_engram`), so
/// `weight_upload_units_of` and `moe_resident_load_held_for` must exclude them: a large PLE
/// table must not cause `moe_expert_budget` or `paged_fit_ctx` to refuse a card where the
/// dense weights and paged expert floor fit.
#[test]
fn qwen4_ple_table_is_excluded_from_moe_resident_vram_fit() {
    use infr_testkit::gguf::{Fill, SyntheticModel, TempGguf, TensorSpec};
    const MIB: u64 = 1 << 20;

    let base_tensors = vec![
        TensorSpec::new("token_embd.weight", vec![64, 64], Fill::Rand(0.1)),
        TensorSpec::new("output.weight", vec![64, 64], Fill::Rand(0.1)),
        TensorSpec::new(
            "blk.0.ffn_gate_exps.weight",
            vec![64, 64, 16],
            Fill::Rand(0.1),
        ),
        TensorSpec::new(
            "blk.0.ffn_up_exps.weight",
            vec![64, 64, 16],
            Fill::Rand(0.1),
        ),
        TensorSpec::new(
            "blk.0.ffn_down_exps.weight",
            vec![64, 64, 16],
            Fill::Rand(0.1),
        ),
    ];
    let mut with_ple_tensors = base_tensors.clone();
    // 64 MiB host-only PLE table + scalar scale, larger than the 48 MiB card budget below.
    with_ple_tensors.push(TensorSpec::new(
        "per_layer_token_embd.weight",
        vec![64, 262_144],
        Fill::Rand(0.1),
    ));
    with_ple_tensors.push(TensorSpec::new(
        "per_layer_token_embd.scale",
        vec![1],
        Fill::Exact(vec![1.5]),
    ));

    let g_base = TempGguf::write(
        "moe-q4-no-ple",
        &SyntheticModel {
            meta: vec![],
            tensors: base_tensors,
        },
    );
    let g_ple = TempGguf::write(
        "moe-q4-with-ple",
        &SyntheticModel {
            meta: vec![],
            tensors: with_ple_tensors,
        },
    );
    let g_base = Gguf::open(g_base.path()).expect("open base gguf");
    let g_ple = Gguf::open(g_ple.path()).expect("open ple gguf");

    let cfg = Config {
        n_layer: 1,
        n_head: 4,
        n_kv: 2,
        head_dim: 16,
        n_embd: 64,
        n_ff: 64,
        vocab: 64,
        moe: Some(test_moe(16, 2, 64)),
        qwen4_ple: Some(crate::config::Qwen4PleConfig {
            layer: 0,
            ngram_size: 2,
            heads_per_ngram: 1,
            head_count: 1,
            head_dim: 64,
            conv_kernel: 2,
            eos_token_id: 2,
            image_token_id: 2,
            layer_multipliers: vec![1, 2],
            head_offsets: vec![0],
            head_vocab_sizes: vec![262_144],
        }),
        ..Default::default()
    };
    let ec = EngineConfig::default();
    let unpaged = super::unpaged_expert_layers(&g_ple, &cfg);
    assert!(unpaged.is_empty());

    let units_base = super::weight_upload_units_of(
        &g_base,
        &cfg,
        &ec,
        true,
        infr_core::Exl3Weights::Refused,
        |name| !super::moe_bank_pages(name, &cfg, &unpaged),
    );
    let units_ple = super::weight_upload_units_of(
        &g_ple,
        &cfg,
        &ec,
        true,
        infr_core::Exl3Weights::Refused,
        |name| !super::moe_bank_pages(name, &cfg, &unpaged),
    );
    assert_eq!(units_ple, units_base);
    // `token_embd.weight` is F32 on an untied model (`output.weight` present), so it is also
    // host-gathered and only `output.weight` is uploaded.
    assert_eq!(units_ple.iter().sum::<u64>(), 64 * 64 * 4);

    // Same exclusion for `dsv41_engram`'s host-gathered `per_layer_token_embd.weight`.
    let mut engram_cfg = Config {
        qwen4_ple: None,
        dsv41_engram: Some(crate::config::Dsv41EngramConfig {
            layers: vec![0],
            ngram_size: 2,
            heads_per_ngram: 1,
            head_count: 1,
            head_dim: 64,
            pad_token_id: 0,
            token_map: vec![0; 64],
            layer_multipliers: vec![1, 2],
            head_offsets: vec![0],
            head_vocab_sizes: vec![262_144],
        }),
        ..cfg.clone()
    };
    let units_engram = super::weight_upload_units_of(
        &g_ple,
        &engram_cfg,
        &ec,
        true,
        infr_core::Exl3Weights::Refused,
        |name| !super::moe_bank_pages(name, &engram_cfg, &unpaged),
    );
    assert!(
        !units_engram.contains(&(64 * 262_144 * 4)),
        "dsv41_engram must exclude per_layer_token_embd.weight: {units_engram:?}"
    );
    engram_cfg.dsv41_engram = None;

    let cost = infr_vulkan::WeightLoadCost {
        align: 256,
        block_min: MIB,
        staging: 0,
    };
    let bp = infr_vulkan::GENERIC_WEIGHT_OVERHEAD_BP;
    let held_base = super::moe_resident_load_held_for(
        &g_base,
        &cfg,
        &ec,
        true,
        infr_core::Exl3Weights::Refused,
        true,
        |_, _, _, _| false,
        cost,
        bp,
        0,
    );
    let held_ple = super::moe_resident_load_held_for(
        &g_ple,
        &cfg,
        &ec,
        true,
        infr_core::Exl3Weights::Refused,
        true,
        |_, _, _, _| false,
        cost,
        bp,
        0,
    );
    assert_eq!(held_ple, held_base);

    // 48 MiB card budget: smaller than the 64 MiB host PLE table, while fitting resident dense
    // weights + pager floor (768 KiB) + KV + activations at >= MIN_SESSION_CTX.
    let vram = infr_vulkan::VramInfo {
        total: 48 * MIB,
        available: 48 * MIB,
        live: true,
        uma: false,
        guard_headroom: 0,
        post_kv_reserve: 0,
        ..Default::default()
    };
    let (resident, staging) = held_ple;
    let (kv, act) =
        super::moe_kv_and_act_at(&cfg, &ec, super::MIN_SESSION_CTX, 64, super::KvAlign::NONE);
    let budget = super::moe_expert_budget(&vram, resident, staging, kv, act)
        .expect("small VRAM budget must accept qwen4exp when PLE stays on host");
    let floor = super::moe_page_floor(&g_ple, &cfg).expect("pageable expert banks");
    assert!(
        budget >= floor,
        "expert budget {budget} < pager floor {floor}"
    );
    assert_eq!(
        super::moe_expert_budget(&vram, resident + 64 * MIB, staging, kv, act),
        None,
        "charging the 64 MiB PLE table to resident VRAM would falsely refuse the card"
    );

    let paged_held = resident + super::with_preload_weight_overhead(floor, bp) + staging;
    let fit = super::paged_fit_ctx(
        &cfg,
        &ec,
        paged_held,
        &vram,
        super::KvAlign::NONE,
        DType::F16,
        DType::F16,
    )
    .expect("attention model");
    assert!(
        fit >= super::MIN_SESSION_CTX,
        "paged fit {fit} < MIN_SESSION_CTX"
    );
}

/// When resident weights, upload staging, post-KV reserve and KV cache fit in `alloc_room`
/// on their own, but adding the activation reserve pushes the total past `alloc_room`,
/// `moe_expert_budget` must return `None` (the hard-error refusal) instead of `Some(0)`.
#[test]
fn moe_expert_budget_refuses_when_activation_reserve_exceeds_room() {
    const MIB: u64 = 1 << 20;
    const GIB: u64 = 1 << 30;
    let vram = infr_vulkan::VramInfo {
        total: 8 * GIB,
        available: 8 * GIB,
        live: true,
        uma: false,
        limited_from: None,
        ..Default::default()
    };
    let room = vram.alloc_room();
    let resident = 4 * GIB;
    let staging = 128 * MIB;
    let kv = 2 * GIB;
    let base = resident + staging + vram.post_kv_reserve + kv;
    assert!(
        base < room,
        "base without activation reserve must fit in alloc_room"
    );

    let exact_act = room - base;
    assert_eq!(
        super::moe_expert_budget(&vram, resident, staging, kv, exact_act),
        Some(0),
        "exact fit including activation reserve leaves a 0-byte expert budget"
    );
    assert_eq!(
        super::moe_expert_budget(&vram, resident, staging, kv, exact_act + 1),
        None,
        "exceeding alloc_room only via the activation reserve must return None, not Some(0)"
    );
}

/// Qwen3.6-35B-A3B UD-Q4_K_M on a 24 GiB RX 7900 XTX (`hd == 256`, DeltaNet hybrid, 40 MoE
/// layers) at 32k context stays 100% resident at the full 1024-row chunk once `flash_hd256` and
/// 1-layer arena op scratch are priced accurately, and still keeps all 40 layers resident when
/// desktop VRAM usage trims ~1 GiB from the driver budget.
#[test]
fn qwen36_35b_at_32k_on_24gb_stays_resident_at_full_ubatch() {
    const MIB: u64 = 1 << 20;
    let cfg = Config {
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
    let ec = EngineConfig::default();
    let align = super::KvAlign::NONE;
    // Measured UD-Q4_K_M footprint on RX 7900 XTX (`device_used = 21111.2 MiB` resident,
    // `2449.2 MiB` non-expert resident weights + `18662.0 MiB` pageable expert banks).
    let resident_floor = 2450 * MIB;
    let resident_held = super::with_preload_weight_overhead(
        resident_floor,
        infr_vulkan::GENERIC_WEIGHT_OVERHEAD_BP,
    );
    let experts = 18_662 * MIB;
    let want_ctx = 33_536usize;

    let clean_xtx = infr_vulkan::VramInfo {
        total: 24_560 * MIB,
        available: 24_042 * MIB,
        live: true,
        uma: false,
        ..Default::default()
    };
    let desktop_xtx = infr_vulkan::VramInfo {
        available: 23_042 * MIB,
        ..clean_xtx
    };

    // Without `flash_hd256`, the 2+ GiB score tile forces step-down below 1024 at clean budget
    // and full 40/40 paging when ~1 GiB of desktop VRAM is in use.
    {
        let _scope = PlacementScope::enter(std::sync::Arc::new(
            PlacementPins::default().with_act_arena(true),
        ));
        assert!(
            super::moe_resident_rung(
                &cfg,
                &ec,
                resident_held,
                0,
                experts,
                &clean_xtx,
                want_ctx,
                align,
            )
            .is_some_and(|ub| ub < 1024)
        );
        assert_eq!(
            super::moe_resident_rung(
                &cfg,
                &ec,
                resident_held,
                0,
                experts,
                &desktop_xtx,
                want_ctx,
                align,
            ),
            None
        );
    }

    // With `flash_hd256` and 1-layer arena op scratch, clean 24 GiB stays resident at ubatch 1024
    // and desktop ~1 GiB usage still stays 40/40 resident.
    let _scope = PlacementScope::enter(std::sync::Arc::new(
        PlacementPins::default()
            .with_act_arena(true)
            .with_flash_hd256(true),
    ));
    assert_eq!(
        super::moe_resident_rung(
            &cfg,
            &ec,
            resident_held,
            0,
            experts,
            &clean_xtx,
            want_ctx,
            align,
        ),
        Some(1024)
    );
    assert!(
        super::moe_resident_rung(
            &cfg,
            &ec,
            resident_held,
            0,
            experts,
            &desktop_xtx,
            want_ctx,
            align,
        )
        .is_some()
    );
}
