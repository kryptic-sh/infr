//! The MoE expert banks: their budget, pager pools and upload ring.

use super::*;

/// The layer index of a `blk.{l}.…_exps…` tensor name.
pub(super) fn exps_layer(name: &str) -> Option<usize> {
    if !name.contains("_exps") {
        return None;
    }
    name.strip_prefix("blk.")
        .and_then(|r| r.split('.').next())
        .and_then(|l| l.parse::<usize>().ok())
}

/// The model's layers whose expert banks all stay resident: one of them is rewritten on the host
/// at load ([`crate::weights::rewritten_at_load`]), so it has no mapped bytes to page, and a
/// layer's banks are paged all together or not at all.
pub(super) fn unpaged_expert_layers(g: &Gguf, cfg: &Config) -> std::collections::BTreeSet<usize> {
    g.tensors()
        .iter()
        .filter(|t| crate::weights::rewritten_at_load(t.dtype) && moe_role_of(&t.name).is_some())
        .filter_map(|t| exps_layer(&t.name).filter(|&l| l < cfg.n_layer))
        .collect()
}

/// The layer and pool of `name` when a pager over the first `n_layers` layers serves it, `None`
/// where it stays resident: not an expert weight bank ([`moe_role_of`]), past those layers, or in
/// one of the `unpaged` ones ([`unpaged_expert_layers`]).
pub(super) fn paged_bank(
    name: &str,
    n_layers: usize,
    unpaged: &std::collections::BTreeSet<usize>,
) -> Option<(usize, infr_vulkan::pager::Role)> {
    let layer = exps_layer(name).filter(|l| *l < n_layers && !unpaged.contains(l))?;
    Some((layer, moe_role_of(name)?))
}

/// The bytes the expert banks of the `unpaged` layers take on the device, which a paged placement
/// holds resident beside the pager.
pub(super) fn unpaged_expert_bytes(g: &Gguf, cfg: &Config, mode: infr_core::Exl3Weights) -> u64 {
    let unpaged = unpaged_expert_layers(g, cfg);
    g.tensors()
        .iter()
        .filter(|t| moe_role_of(&t.name).is_some())
        .filter(|t| exps_layer(&t.name).is_some_and(|l| unpaged.contains(&l)))
        .flat_map(|t| crate::weights::upload_units(t, mode))
        .sum()
}

/// Bytes left for the MoE expert banks after the bytes a paged placement holds back beside them:
/// the resident weights at the arena floor plus pre-load overhead ([`moe_resident_load_held`],
/// not their raw footprint), the upload staging past the reserve ([`staging_past_reserve`]), the
/// reserve the post-load re-clamp holds for the driver's own later allocations
/// (`vram.post_kv_reserve`), this model's KV cache (`kv`) and
/// its activation reserve (`act`, [`dense_act_reserve_with_kv`] at the session's context and chunk,
/// the same reserve the dense placement charges, its expert scratch included), against the
/// allocator's ceiling like every other budget here, with [`net_of_preload_weight_overhead`]
/// netted out so the expert banks or pager arenas do not over-commit past the arena-tail and
/// driver-memory overhead. The pager's upload ring is not charged here: a paged placement takes
/// it out of this budget before splitting the arenas (at the price the guard charges for it,
/// [`staging_ring_vram_charge`]), and the fit holds it ([`paged_load_held`]), so a grant spent
/// whole leaves exactly what the fit held back. `None` when those bytes and the cache do not fit,
/// which is not a paging decision but a hard error (dense layer streaming does not cover an MoE
/// model's dense part).
pub fn moe_expert_budget(
    vram: &infr_vulkan::VramInfo,
    resident: u64,
    staging: u64,
    kv: u64,
    act: u64,
) -> Option<u64> {
    let room = vram.alloc_room();
    let base = resident
        .saturating_add(staging)
        .saturating_add(vram.post_kv_reserve)
        .saturating_add(kv);
    (base <= room).then(|| {
        net_of_preload_weight_overhead(
            room.saturating_sub(base.saturating_add(act)),
            vram.weight_overhead_bp,
        )
    })
}

/// An MoE session's KV cache and activation reserve at a prefill chunk of `ubatch` rows, the two
/// things [`moe_expert_budget`] charges beside the resident weights: the cache at the ring rows
/// that chunk gives ([`moe_kv_estimate`]), and [`dense_act_reserve_with_kv`] plus, when the user forced
/// layer-major prefill, its whole-prompt residual stream, as
/// [`dense_placement_fits`](super::stream_fit::dense_placement_fits) prices them.
pub fn moe_kv_and_act_at(
    cfg: &Config,
    ec: &EngineConfig,
    want_ctx: usize,
    ubatch: usize,
    align: KvAlign,
) -> (u64, u64) {
    let (k_fmt, v_fmt) = kv_fit_fmts(cfg, ec);
    let ring = placement_ring(cfg, ec, k_fmt, v_fmt);
    let kv = moe_kv_estimate(cfg, ec, want_ctx, kv_ring_wanted(cfg, ec), ubatch, align);
    (
        kv,
        dense_act_reserve_with_kv(cfg, want_ctx, ubatch, ring, k_fmt, v_fmt)
            .saturating_add(forced_layer_major_bytes(cfg, ec, want_ctx, ubatch)),
    )
}

/// The tallest [`ubatch_candidates`] rung at which an MoE session's `experts` bytes fit beside the
/// resident weights and staging ([`moe_expert_budget`] at [`moe_kv_and_act_at`] that rung), or
/// `None` when none does and its experts page. The MoE twin of [`dense_resident_rung`]: a model
/// whose activation reserve grows with the context (score tiles, at a head dim other than 128 or
/// with SWA) can keep its experts resident at a shorter chunk where the default chunk would page
/// them.
#[expect(
    clippy::too_many_arguments,
    reason = "each argument is an independent term of the memory budget"
)]
pub fn moe_resident_rung(
    cfg: &Config,
    ec: &EngineConfig,
    resident: u64,
    staging: u64,
    experts: u64,
    vram: &infr_vulkan::VramInfo,
    want_ctx: usize,
    align: KvAlign,
) -> Option<usize> {
    ubatch_candidates(ec).into_iter().find(|&ub| {
        let (kv, act) = moe_kv_and_act_at(cfg, ec, want_ctx, ub, align);
        moe_expert_budget(vram, resident, staging, kv, act).is_some_and(|b| b >= experts)
    })
}

/// The pager budget an explicit `paging.cache` (`INFR_CACHE`) sets: an absolute size as given, and
/// a percentage of the allocator's ceiling
/// ([`VramInfo::alloc_room`](infr_vulkan::VramInfo::alloc_room)), the room every other budget here
/// is held to, so `100%` is a budget the guard can admit.
pub fn paging_cache_budget(spec: infr_core::SizeSpec, vram: &infr_vulkan::VramInfo) -> u64 {
    spec.resolve(vram.alloc_room())
}

/// The pager pool a stacked expert-bank tensor belongs to (`None` for every other tensor, and for
/// an `_exps` tensor that is not a weight bank, such as a per-expert `.scale` vector). A FUSED
/// gate_up bank pages under [`Role::Gate`] with a double-width slot, so the model has no
/// [`Role::Up`] source at all.
///
/// [`Role::Gate`]: infr_vulkan::pager::Role::Gate
/// [`Role::Up`]: infr_vulkan::pager::Role::Up
pub(super) fn moe_role_of(name: &str) -> Option<infr_vulkan::pager::Role> {
    use infr_vulkan::pager::Role;
    if name.ends_with("ffn_gate_exps.weight") || name.ends_with("ffn_gate_up_exps.weight") {
        Some(Role::Gate)
    } else if name.ends_with("ffn_up_exps.weight") {
        Some(Role::Up)
    } else if name.ends_with("ffn_down_exps.weight") {
        Some(Role::Down)
    } else {
        None
    }
}

/// The expert pools a pager over the first `n_layers` expert layers holds, keyed as placement keys
/// them: `(role, per-expert slot bytes, blocks in the pool)` per distinct `(role, slot bytes)`
/// pair. Empty for a model with no pageable `_exps` weight bank.
pub(super) fn moe_pool_blocks(
    g: &Gguf,
    cfg: &Config,
    n_layers: usize,
) -> Vec<(infr_vulkan::pager::Role, usize, usize)> {
    let Some(moe) = cfg.moe.as_ref() else {
        return Vec::new();
    };
    let n_expert = moe.n_expert.max(1);
    let mut pools: Vec<(infr_vulkan::pager::Role, usize, usize)> = Vec::new();
    let unpaged = unpaged_expert_layers(g, cfg);
    for t in g.tensors() {
        let Some((_, role)) = paged_bank(&t.name, n_layers, &unpaged) else {
            continue;
        };
        let sb = (t.nbytes / n_expert).max(4);
        match pools.iter_mut().find(|(r, s, _)| *r == role && *s == sb) {
            Some((_, _, n)) => *n += n_expert,
            None => pools.push((role, sb, n_expert)),
        }
    }
    pools
}

/// Whether the binder pages `name` instead of uploading it resident ([`paged_bank`]). Placement
/// pages every layer of the model (`n_paged = cfg.n_layer`) but the `unpaged` ones, so the fits
/// that price what a load keeps must count every other bank there.
pub fn moe_bank_pages(
    name: &str,
    cfg: &Config,
    unpaged: &std::collections::BTreeSet<usize>,
) -> bool {
    paged_bank(name, cfg.n_layer, unpaged).is_some()
}

/// How many layers the model runs through expert weight banks ([`moe_role_of`]) — the `M` of the
/// bench's `experts paged N/M`. Read from the GGUF instead of `cfg.n_layer`, which counts DENSE
/// layers too on an interleaved model (a dense lead, a `moe_interleave_step`): the pager places
/// every expert layer together but the [`unpaged_expert_layers`], which a paged run leaves out
/// of `N`. `0` for a dense model.
pub fn moe_expert_layers(g: &Gguf, cfg: &Config) -> usize {
    if cfg.moe.is_none() {
        return 0;
    }
    let mut seen = vec![false; cfg.n_layer];
    for t in g.tensors() {
        if let Some(l) = exps_layer(&t.name).filter(|&l| l < cfg.n_layer)
            && moe_role_of(&t.name).is_some()
        {
            seen[l] = true;
        }
    }
    seen.iter().filter(|&&is_expert| is_expert).count()
}

/// The least device memory a MoE pager's expert arenas commit: one full bank of every pool
/// ([`moe_pool_blocks`]) at its `n_expert.min(blocks)` floor, i.e. the bytes of one full bank of
/// every pool (a mixed-dtype role splits into one pool per slot size, and each holds a full bank)
/// — or `None` when no expert bank can page. A paged placement allocates its arenas before the KV
/// cache, so a fit for a model whose experts page holds this back beside the resident weights.
pub fn moe_page_floor(g: &Gguf, cfg: &Config) -> Option<u64> {
    let n_expert = cfg.moe.as_ref()?.n_expert.max(1) as u64;
    let pools = moe_pool_blocks(g, cfg, cfg.n_layer);
    (!pools.is_empty()).then(|| {
        pools
            .iter()
            .map(|&(_, slot_bytes, _)| n_expert * slot_bytes as u64)
            .sum()
    })
}

/// The per-expert bytes of the largest slot among the pools a pager over every expert layer holds
/// ([`moe_pool_blocks`]): what `MoePagerSession::new` floors each of its ring's two halves at, so
/// the ring [`pager_ring_vram_over`] prices must be `max(ring_bytes, 2 * max_slot)`.
pub fn moe_max_slot(g: &Gguf, cfg: &Config) -> u64 {
    moe_pool_blocks(g, cfg, cfg.n_layer)
        .iter()
        .map(|&(_, sb, _)| sb as u64)
        .max()
        .unwrap_or(0)
}

/// The slot count each MoE expert pool's arena gets from `budget`, the bytes left after the pager's
/// upload ring: every pool's floor (one whole bank, [`moe_page_floor`]'s per-pool term) is reserved
/// first, and only the bytes left above the floors are split proportionally to each pool's
/// remaining capacity. Reserving the floors first is what keeps the arenas inside the budget — a
/// below-floor pool lifted to its floor cannot overdraw the pools the proportional split left
/// alone, as it could when every pool took its share first and the floors were clamped on after (a
/// mixed-dtype role gives pools of different slot sizes and block counts, so most of them fall
/// below their floors at a grant near the floor total). A budget below the floors leaves every pool
/// at its floor, the pager's minimum (batched prefill needs a whole bank resident), and the
/// alloc-time VRAM guard is the backstop.
pub(super) fn moe_pool_slots(
    pools: &[(infr_vulkan::pager::Role, usize, usize)],
    n_expert: usize,
    budget: u64,
) -> Vec<usize> {
    let floors: Vec<usize> = pools
        .iter()
        .map(|&(_, _, nb)| n_expert.min(nb).max(1))
        .collect();
    let floor_bytes: u64 = pools
        .iter()
        .zip(&floors)
        .map(|(&(_, sb, _), &floor)| sb as u64 * floor as u64)
        .sum();
    let headroom: u64 = pools
        .iter()
        .zip(&floors)
        .map(|(&(_, sb, nb), &floor)| sb as u64 * nb.saturating_sub(floor) as u64)
        .sum();
    let excess = budget.saturating_sub(floor_bytes);
    pools
        .iter()
        .zip(&floors)
        .map(|(&(_, sb, nb), &floor)| {
            if headroom == 0 {
                return floor;
            }
            let extra_bytes = (excess as u128 * sb as u128 * nb.saturating_sub(floor) as u128
                / headroom as u128) as u64;
            (floor + (extra_bytes / sb as u64) as usize).min(nb)
        })
        .collect()
}

/// The resident weights a paged MoE load keeps and its upload staging: every tensor the binder
/// does not page ([`moe_bank_pages`]) as the arena commits them at the least
/// ([`weight_arena_floor`]) plus the pre-load arena-tail and driver-memory allowance
/// ([`with_preload_weight_overhead`]), and the part of the staging ring the uploads copy through
/// ([`infr_vulkan::VulkanBackend::weight_load_cost`]) that the post-load reserve does not cover
/// ([`staging_past_reserve`]). Shared by the paged fit ([`paged_load_held`]) and placement's pager
/// budget ([`moe_expert_budget`]), so the two hold back one set of bytes.
pub(super) fn moe_resident_load_held(
    vk: &infr_vulkan::VulkanBackend,
    g: &Gguf,
    cfg: &Config,
    ec: &EngineConfig,
) -> (u64, u64) {
    let caps = vk.capabilities();
    moe_resident_load_held_for(
        g,
        cfg,
        ec,
        caps.combined_gu,
        caps.exl3,
        caps.embed_gather,
        |nh, kv_lora, qk_nope, v_hd| vk.mla_native_q8_weights(nh, kv_lora, qk_nope, v_hd),
        vk.weight_load_cost(),
        vk.weight_overhead_bp(),
        vk.vram().post_kv_reserve,
    )
}

/// Pure arithmetic twin of [`moe_resident_load_held`], taking the backend capabilities and memory
/// pricing explicitly so unit tests can exercise resident-VRAM accounting without a GPU.
#[expect(
    clippy::too_many_arguments,
    reason = "mirrors the backend capability and memory-pricing inputs of moe_resident_load_held"
)]
pub(super) fn moe_resident_load_held_for(
    g: &Gguf,
    cfg: &Config,
    ec: &EngineConfig,
    combined_gu: bool,
    exl3: infr_core::Exl3Weights,
    embed_gather: bool,
    accepts_native_q8: impl Fn(u32, u32, u32, u32) -> bool,
    cost: infr_vulkan::WeightLoadCost,
    weight_overhead_bp: u32,
    post_kv_reserve: u64,
) -> (u64, u64) {
    let unpaged = unpaged_expert_layers(g, cfg);
    let units = weight_upload_units_for(
        g,
        cfg,
        ec,
        combined_gu,
        exl3,
        embed_gather,
        accepts_native_q8,
        |name| !moe_bank_pages(name, cfg, &unpaged),
    );
    (
        with_preload_weight_overhead(weight_arena_floor(&units, cost), weight_overhead_bp),
        staging_past_reserve(cost.staging, post_kv_reserve),
    )
}

/// The upload ring a MoE pager allocates when its grant is `budget` bytes and its largest pool
/// slot is `max_slot`: [`infr_core::pager::ring_bytes`] of the grant, but never less than two
/// slots — `MoePagerSession::new` sizes each fence-rotated half to hold one, so a pool whose slot
/// exceeds half the configured ring widens it.
pub fn pager_ring_bytes(budget: u64, ring: Option<infr_core::SizeSpec>, max_slot: u64) -> u64 {
    let total = infr_core::pager::ring_bytes(budget, ring) as u64;
    2 * (total / 2).max(max_slot)
}

/// The upload ring a MoE pager allocates beside its expert arenas when its grant leaves `arena`
/// bytes for the arenas: [`pager_ring_bytes`] of the grant itself (`arena + ring`), because
/// placement takes the ring out of the grant before splitting the arena shares. The fixed point of
/// `ring = pager_ring_bytes(arena + ring)`.
///
/// A fit's holdback is the ring's *charge* at its own fixed point ([`pager_ring_vram_over`]),
/// which is these bytes on a device the guard charges staging once and above them where it charges
/// twice; the tests that price a fit by hand state the ring the pager allocates with this.
#[cfg(test)]
pub fn pager_ring_over(arena: u64, ring: Option<infr_core::SizeSpec>, max_slot: u64) -> u64 {
    let mut held = 0u64;
    loop {
        let next = pager_ring_bytes(arena.saturating_add(held), ring, max_slot);
        if next == held {
            return held;
        }
        held = next;
    }
}

/// Counted, priced VRAM bytes an upload `ring` of `ring_bytes` charges against the room the guard
/// reports: `0` when the ring exceeds `staging_vram_cap` and the pool falls back to
/// uncounted host RAM, else [`infr_vulkan::staging_ring_charge_from`] of its bytes at
/// `staging_ring_doubled` — [`infr_vulkan::VulkanBackend::staging_ring_doubled`], the one place the
/// heap test is decided.
pub(super) fn staging_ring_vram_charge(
    ring_bytes: u64,
    staging_vram_cap: u64,
    staging_ring_doubled: bool,
) -> u64 {
    infr_vulkan::staging_ring_charge_from(staging_vram_cap, ring_bytes, staging_ring_doubled)
}

/// Counted VRAM bytes a pager's upload ring at `budget` charges: [`pager_ring_bytes`] when the ring
/// fits the device's `DEVICE_LOCAL | HOST_VISIBLE` BAR (or any heap on UMA, where
/// `staging_vram_cap == u64::MAX`), priced by [`staging_ring_vram_charge`]; and `0` when it
/// exceeds `staging_vram_cap` and the pool falls back to uncounted host RAM.
pub fn pager_ring_vram_bytes(
    budget: u64,
    ring: Option<infr_core::SizeSpec>,
    max_slot: u64,
    staging_vram_cap: u64,
    staging_ring_doubled: bool,
) -> u64 {
    staging_ring_vram_charge(
        pager_ring_bytes(budget, ring, max_slot),
        staging_vram_cap,
        staging_ring_doubled,
    )
}

/// Smallest extra VRAM holdback `over` above `arena` such that a pager grant `grant = arena +
/// over` leaves at least `arena` bytes for its arenas once its upload ring's charge
/// ([`pager_ring_vram_bytes`], twice the ring's bytes where the device charges staging twice) is
/// subtracted.
///
/// A naive fixed-point loop over `pager_ring_vram_bytes` oscillates when the charge at `grant =
/// arena` exceeds the holdback it would take, and the ring still spills to host RAM at the
/// charge's own fixed point (so the next step prices nothing and returns to zero). Solving the
/// regimes directly avoids oscillation:
/// - `pager_ring_bytes(arena) > staging_vram_cap`: the ring already spills to host RAM at
///   `grant = arena`, so `0` extra VRAM is needed.
/// - the charge reaches a fixed point `over = charge(pager_ring_bytes(arena + over))` before the
///   ring crosses `staging_vram_cap`: that fixed point, which is the least `over` the charge
///   covers, since the ring grows no faster than one byte per `8` of grant (and not at all with an
///   explicit `ring`), so every smaller `over` falls short.
/// - the ring crosses `staging_vram_cap` first (possible only with an unset `ring`, where
///   `grant / 8` crosses `staging_vram_cap`): [`pager_ring_bytes`] rounds to an even byte count
///   (`2 * (total / 2)`), so the least ring strictly above `staging_vram_cap` is
///   `2 * (staging_vram_cap / 2 + 1)`, reached at `8` times that ring. Returning that crossing
///   minus `arena` is the exact minimal extra VRAM at which the ring moves to host RAM and its
///   charge is `0`: every smaller `over` still has the ring counted, and there its charge exceeds
///   `over` (which is why the loop walked past it). The crossing is NOT clamped by the ring's
///   unpriced fixed point (`pager_ring_over`, test-only): a doubled charge can take the loop past
///   that point before the ring crosses, and at a holdback of one unpriced ring a doubled charge
///   is not covered.
pub fn pager_ring_vram_over(
    arena: u64,
    ring: Option<infr_core::SizeSpec>,
    max_slot: u64,
    staging_vram_cap: u64,
    staging_ring_doubled: bool,
) -> u64 {
    if pager_ring_bytes(arena, ring, max_slot) > staging_vram_cap {
        return 0;
    }
    let mut held = 0u64;
    loop {
        let bytes = pager_ring_bytes(arena.saturating_add(held), ring, max_slot);
        if bytes > staging_vram_cap {
            break;
        }
        let next = staging_ring_vram_charge(bytes, staging_vram_cap, staging_ring_doubled);
        if next == held {
            return held;
        }
        held = next;
    }
    let target_ring = (staging_vram_cap / 2).saturating_add(1).saturating_mul(2);
    target_ring.saturating_mul(8).saturating_sub(arena)
}

/// [`resident_load_held`] for a model whose expert banks page instead of staying resident: the
/// weights that DO stay in device memory (every tensor the binder does not page, at the arena
/// floor plus pre-load overhead, plus the pager's arena floor [`moe_page_floor`] and counted VRAM
/// upload ring [`pager_ring_vram_over`] at the price the guard charges for it, with pre-load
/// overhead) and the upload staging past the reserve ([`staging_past_reserve`]). `None` when no
/// expert bank can page. The fit that uses this prices the experts as streamed through their host
/// tier, which is what placement does when the banks do not fit — so a default context too large
/// for the whole footprint is still servable, where pricing every expert resident refused it.
pub fn paged_load_held(
    vk: &infr_vulkan::VulkanBackend,
    g: &Gguf,
    cfg: &Config,
    ec: &EngineConfig,
) -> Option<(u64, u64)> {
    let floor = moe_page_floor(g, cfg)?;
    let (resident, staging) = moe_resident_load_held(vk, g, cfg, ec);
    let max_slot = moe_max_slot(g, cfg);
    let pager_min = floor.saturating_add(pager_ring_vram_over(
        floor,
        ec.paging.ring,
        max_slot,
        vk.staging_vram_cap(),
        vk.staging_ring_doubled(),
    ));
    Some((
        resident.saturating_add(with_preload_weight_overhead(
            pager_min,
            vk.weight_overhead_bp(),
        )),
        staging,
    ))
}

/// Whether `name` is a stacked expert-bank weight (`ffn_{gate,up,down}_exps` or fused
/// `ffn_gate_up_exps`) — the ONLY tensors Expert Parallelism shards; everything else is replicated.
pub(super) fn is_expert_bank(name: &str) -> bool {
    name.ends_with("ffn_gate_exps.weight")
        || name.ends_with("ffn_up_exps.weight")
        || name.ends_with("ffn_down_exps.weight")
        || name.ends_with("ffn_gate_up_exps.weight")
}
