//! The device-memory hooks, against the backend's own figures.

use super::*;
use crate::pager::{ExpertBytes, ExpertSource, MoePagerLayout, MoePoolSpec, Role};

/// Every device-memory hook answers with the figure the backend itself holds. Some answers equal
/// a stub's on some devices: the live budget and the armed spill are `false` on a driver with no
/// budget, and the spill on unified memory.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn the_device_memory_hooks_answer_with_the_backends_own_figures() {
    // A reserve no device defaults to, so a constant answer is told from the snapshot's.
    let mut cfg = infr_testkit::env_device_config();
    cfg.kernels
        .vulkan
        .tune
        .pin("memory.post_kv_reserve_mib", "32");
    let Some(be) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new_with(Arc::new(cfg))) else {
        return;
    };
    // A dropped activation buffer leaves its block empty; the release gives it back.
    drop(
        be.alloc(1 << 20, BufferUsage::Activations)
            .expect("activations"),
    );
    let mem = be.memory().expect("the Vulkan backend has device memory");
    let held = be.shared.reclaimable();
    assert_eq!(mem.reclaimable(), held);
    assert_eq!(
        mem.activation_peak(),
        be.shared.act_peak.load(Ordering::Relaxed)
    );
    assert!(mem.activation_peak() > 0);
    assert_eq!(mem.live_budget(), be.shared.has_mem_budget);
    assert_eq!(mem.kv_spill_armed(), be.spill_armed());
    assert_eq!(mem.post_kv_reserve(), 32 << 20);
    // A live budget moves under other processes, so take a reading that stood still.
    let room_matches = (0..100).any(|_| {
        let before = be.alloc_room();
        let hook = mem.alloc_room();
        before == be.alloc_room() && hook == before
    });
    assert!(
        room_matches,
        "the room hook never answered the backend's room"
    );

    mem.set_kv_spill_reserve(12345);
    assert_eq!(be.shared.kv_spill_reserve.load(Ordering::Relaxed), 12345);

    mem.release_reclaimable();
    assert_eq!(
        be.shared.reclaimable(),
        0,
        "the release leaves no empty block counted as reclaimable"
    );
}

/// A probe answers with the backend's own figures less the pool's empty blocks, under a
/// `max_vram` limit too, and goes on answering once the backend is gone.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn the_vram_probe_answers_with_the_backends_figures_and_outlives_it() {
    let mut cfg = infr_testkit::env_device_config();
    // High enough that the desktop's own use leaves room, and still a limit that caps.
    cfg.kernels.vulkan.max_vram = Some(SizeSpec::Percent(0.95));
    let Some(be) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new_with(Arc::new(cfg))) else {
        return;
    };
    // A dropped activation buffer leaves its block empty, which only the backend counts.
    drop(
        be.alloc(1 << 20, BufferUsage::Activations)
            .expect("activations"),
    );
    let probe = be.vram_probe();
    // A live budget moves under other processes, so take a reading that stood still.
    let matches = (0..100).any(|_| {
        let before = be.vram();
        let read = probe.read();
        let after = be.vram();
        before.available == after.available
            && read.held == 0
            && before.available == read.available.saturating_add(before.held).min(before.total)
    });
    assert!(
        matches,
        "the probe never answered the backend's free memory"
    );
    let (snap, read) = (be.vram(), probe.read());
    assert!(snap.limited_from.is_some(), "the limit did not cap");
    assert_eq!(
        (
            read.total,
            read.limited_from,
            read.configured_limit,
            read.uma,
            read.live
        ),
        (
            snap.total,
            snap.limited_from,
            snap.configured_limit,
            snap.uma,
            snap.live
        )
    );
    drop(be);
    assert_eq!(probe.read().total, snap.total);
}

/// The paged-MoE hooks: the list is the pager's live one, and a promotion through the hook drops
/// its layer from it.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn the_paged_moe_hooks_list_and_promote_the_pagers_layers() {
    const N_EXPERT: usize = 4;
    const STRIDE: usize = 4096;
    let Some(be) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
        return;
    };
    let mem = be.memory().expect("the Vulkan backend has device memory");
    assert!(mem.moe_paged_layers().is_empty());
    be.init_moe_pager(MoePagerLayout {
        n_blocks: 2 * N_EXPERT,
        pools: vec![MoePoolSpec {
            role: Role::Gate,
            slot_bytes: STRIDE,
            n_slots: 2,
            host: None,
        }],
        ring_bytes: 1 << 20,
    })
    .expect("init_moe_pager");
    let mut placeholders = Vec::new();
    let mut ids = Vec::new();
    for layer in 0..2 {
        let placeholder = be
            .alloc_uninit(4, BufferUsage::Weights)
            .expect("placeholder");
        let id = crate::pager::buffer_identity(placeholder.as_ref());
        be.register_paged_expert(
            Role::Gate,
            id,
            ExpertSource {
                bytes: ExpertBytes::Mmap(Arc::new(vec![0u8; N_EXPERT * STRIDE])),
                stride_bytes: STRIDE,
                layer_base: (layer * N_EXPERT) as u32,
            },
            N_EXPERT,
        )
        .expect("register");
        be.note_paged_layer(layer, id, (N_EXPERT * STRIDE) as u64);
        placeholders.push(placeholder);
        ids.push(id);
    }
    let listed = || {
        mem.moe_paged_layers()
            .into_iter()
            .map(|l| (l.layer, l.buf_ids, l.bytes))
            .collect::<Vec<_>>()
    };
    let bytes = (N_EXPERT * STRIDE) as u64;
    assert_eq!(
        listed(),
        [(0, vec![ids[0]], bytes), (1, vec![ids[1]], bytes)]
    );
    mem.promote_paged_moe_layer(0, &ids[..1]).expect("promote");
    assert_eq!(listed(), [(1, vec![ids[1]], bytes)]);
    // The list alone would also drop a layer the pager still serves: promoting the last one has
    // to leave nothing paged.
    mem.promote_paged_moe_layer(1, &ids[1..]).expect("promote");
    assert!(listed().is_empty());
    assert!(!be.moe_paged(), "the pager still holds a promoted layer");
}
