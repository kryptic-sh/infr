use super::*;
use infr_core::Backend;

/// Vulkan pads its KV caches to the largest attention tile only for a context that reaches
/// the deep flash floor, whatever that floor is tuned to: a context one short of it keeps the
/// rows the session asked for (a prefill chunk ending within a tile of the context's end stays
/// on the split-K partial, and a short sliding-window ring stays shorter than the context),
/// and one at the floor gets a whole number of attention tiles, enough for the flash tier's
/// padded read of the rows it holds.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn kv_rows_pad_to_the_attention_tile_only_at_the_deep_flash_floor() {
    let be = VulkanBackend::new().expect("vulkan init");
    let align = be.kv_row_align();
    let floor = be.tuning().flash_min_kv_deep;
    assert!(floor > 0, "a zero floor pads every context");
    // Below the floor the rows are the session's own, whatever the tuned floor is.
    let shallow = floor - 1;
    assert_eq!(align.capacity(shallow, shallow), shallow);
    // A floor no cache can reach (the parameter's maximum) leaves no deep context to check,
    // and its rows would overflow the arithmetic below.
    let tile = crate::recorder::NONFA_KV_TILE;
    let Some(rows) = floor
        .checked_add(24)
        .filter(|r| *r <= usize::MAX - 2 * tile)
    else {
        return;
    };
    let padded = align.capacity(floor, rows);
    assert_eq!(padded, rows.next_multiple_of(tile));
    assert!(padded >= rows.next_multiple_of(crate::recorder::FLASH_KV_TILE));
}

#[test]
fn vram_forward_line_gives_the_count_before_and_after_the_forward() {
    let live = std::cell::Cell::new(MemoryCounts {
        objects: 7,
        opens: 40,
    });
    let (ran, counts) = vram_count_around(
        || live.get(),
        || {
            live.set(MemoryCounts {
                objects: 10,
                opens: 45,
            });
            "done"
        },
    );
    assert_eq!(ran, "done");
    assert_eq!((counts.0.objects, counts.1.objects), (7, 10));
    assert_eq!(
        vram_forward_line(2, "Test GPU", counts, 12 << 20),
        "vram forward 2 on Test GPU: live memory objects 7 -> 10, opened 5, empty kept \
         12.0 MiB"
    );
}

/// Collects the message of every `tracing` event, for the test below.
struct EventLines(Arc<Mutex<Vec<String>>>);

impl tracing::Subscriber for EventLines {
    fn enabled(&self, metadata: &tracing::Metadata<'_>) -> bool {
        metadata.is_event()
    }
    fn new_span(&self, _: &tracing::span::Attributes<'_>) -> tracing::span::Id {
        tracing::span::Id::from_u64(1)
    }
    fn record(&self, _: &tracing::span::Id, _: &tracing::span::Record<'_>) {}
    fn record_follows_from(&self, _: &tracing::span::Id, _: &tracing::span::Id) {}
    fn event(&self, event: &tracing::Event<'_>) {
        struct Message(String);
        impl tracing::field::Visit for Message {
            fn record_debug(&mut self, f: &tracing::field::Field, v: &dyn std::fmt::Debug) {
                if f.name() == "message" {
                    self.0 = format!("{v:?}");
                }
            }
        }
        let mut m = Message(String::new());
        event.record(&mut m);
        self.0.lock().unwrap().push(m.0);
    }
    fn enter(&self, _: &tracing::span::Id) {}
    fn exit(&self, _: &tracing::span::Id) {}
}

/// With `prof.vram` on, every `Backend::execute` logs one `vram forward N` line, numbered from
/// 1, whose counts equal the live object counts read just before and just after that execute;
/// with it off, none. The Add-only graph allocates nothing in an execute, so every forward
/// reads `k -> k`: this checks the numbering and that the logged numbers are the reads around
/// each execute, not which of the two reads is BEFORE. No cheap shape makes the count move
/// reliably: a dedicated block (a tensor of `DEDICATED_MIN` or more) is freed when the execute
/// ends, since only a buffer in a shared block is held for reuse (`VkBuffer::drop`), and a
/// smaller one may or may not open a shared block, which the blocks already open decide.
/// Run with
/// `cargo nextest run -p infr-vulkan --locked --run-ignored all -E 'test(=tests::vram_forward_lines_follow_each_execute)'`.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn vram_forward_lines_follow_each_execute() {
    use infr_core::graph::{Graph, Op};
    use infr_core::{DType, TensorDesc};
    const N: usize = 64;
    let mut g = Graph::new();
    let desc = || TensorDesc::new(vec![N], DType::F32);
    let (a, b, dst) = (g.input(desc()), g.input(desc()), g.output(desc()));
    g.push(Op::Add {
        a,
        b,
        dst,
        n: N as u32,
    });
    let ones = infr_testkit::f32_bytes(&[1.0; N]);
    // The logged lines, and the live object counts read around each execute.
    let forwards = |vram: bool| {
        let mut cfg = test_config();
        cfg.prof.vram = vram;
        let be = infr_testkit::gpu_or_skip_noted(VulkanBackend::new_with(Arc::new(cfg)))?;
        let plan = be.compile(&g).expect("compile");
        let bufs: Vec<_> = (0..3)
            .map(|_| {
                let buf = be.alloc(N * 4, BufferUsage::Activations).expect("alloc");
                be.upload(buf.as_ref(), &ones).expect("upload");
                buf
            })
            .collect();
        let mut binds = Bindings::new();
        binds
            .bind(a, bufs[0].as_ref())
            .bind(b, bufs[1].as_ref())
            .bind(dst, bufs[2].as_ref());
        let lines = Arc::new(Mutex::new(Vec::new()));
        let mut read = Vec::new();
        tracing::subscriber::with_default(EventLines(lines.clone()), || {
            for _ in 0..3 {
                let before = be.shared.memory_counts();
                be.execute(plan.as_ref(), &binds).expect("execute");
                read.push((before, be.shared.memory_counts()));
            }
        });
        let lines = lines.lock().unwrap().clone();
        let lines: Vec<String> = lines
            .into_iter()
            .filter(|l| l.starts_with("vram forward "))
            .collect();
        Some((lines, read))
    };
    let Some((on, read)) = forwards(true) else {
        return; // no GPU: self-skip
    };
    assert_eq!(on.len(), 3, "{on:?}");
    for (i, line) in on.iter().enumerate() {
        let (before, after) = read[i];
        let counts = format!(
            ": live memory objects {} -> {}, opened {}, empty kept ",
            before.objects,
            after.objects,
            after.opens - before.opens
        );
        assert!(
            line.starts_with(&format!("vram forward {} on ", i + 1)) && line.contains(&counts),
            "{line} against the counts read around that execute: {counts}"
        );
    }
    assert!(forwards(false).unwrap().0.is_empty());
}

/// Each `prof.vram` maximum keeps its own high point and where it was reached, and a reading
/// without a driver usage raises `device_used` alone.
#[test]
fn vram_peaks_keep_each_maximum_where_it_was_reached() {
    const MIB: u64 = 1 << 20;
    let mut p = VramPeaks::default();
    p.note(Some(500 * MIB), 300 * MIB, VramAt::Checkpoint("open"));
    p.note(Some(900 * MIB), 800 * MIB, VramAt::Forward(1));
    p.note(Some(700 * MIB), 200 * MIB, VramAt::Forward(2));
    p.note(None, 850 * MIB, VramAt::Forward(3));
    let at = |v: Option<(u64, VramAt)>| v.map(|(b, at)| (b / MIB, at.to_string()));
    assert_eq!(at(p.usage), Some((900, "forward 1".to_string())));
    assert_eq!(at(p.device_used), Some((850, "forward 3".to_string())));
    let (untallied, seen) = p.untallied.unwrap();
    assert_eq!(
        (untallied, seen.to_string()),
        ((500 * MIB) as i64, "forward 2".to_string())
    );
}

/// The `prof.vram` breakdown prints one line per memory type holding memory, in type order,
/// its shared blocks whole with what they hold by location and every allocation with memory
/// of its own beside them; sums the types on the counted heaps against the driver's usage;
/// and holds the tally, the backend's mapped blocks among its own, against the bytes of every
/// block the heap itself holds.
#[test]
fn vram_breakdown_groups_by_memory_type_and_kind() {
    use pool::MemKind::{Mapped, MappedSpill, Own, Sub};
    use vk::MemoryPropertyFlags as F;
    use Location::{CpuToGpu, GpuOnly, GpuToCpu};
    const MIB: u64 = 1 << 20;
    let host = F::HOST_VISIBLE | F::HOST_COHERENT;
    // NVIDIA's discrete layout, plus a device-local type with nothing in it.
    let types = [
        (F::DEVICE_LOCAL, 0),
        (host, 1),
        (host | F::HOST_CACHED, 1),
        (F::DEVICE_LOCAL | host, 0),
        (F::DEVICE_LOCAL, 0),
    ];
    let counted = [true, false];
    // The heap's own count: the shared blocks (448 MiB) and every allocation with a block of
    // its own, the backend's mapped ones included (448 MiB).
    let breakdown = |reserved: u64| pool::Breakdown {
        live: vec![
            (0, Own(GpuOnly), 400 * MIB),
            (0, Sub(GpuOnly), 10 * MIB),
            (1, MappedSpill, 32 * MIB),
            (2, Sub(GpuToCpu), MIB),
            (3, Mapped, 16 * MIB),
            (3, Sub(CpuToGpu), 64 * MIB),
            (3, Sub(GpuOnly), 2 * MIB),
        ],
        blocks: vec![256 * MIB, 0, 64 * MIB, 128 * MIB, 0],
        reserved,
    };
    let lines = vram_breakdown_lines(&breakdown(896 * MIB), &types, &counted, Some(1000 * MIB));
    assert_eq!(
        lines,
        [
            "memory type 0 (DEVICE_LOCAL; heap 0): 656.0 MiB = shared blocks 256.0 MiB \
             holding GpuOnly 10.0 MiB + GpuOnly own blocks 400.0 MiB",
            "memory type 1 (HOST_VISIBLE|HOST_COHERENT; heap 1, not counted): 32.0 MiB = \
             shared blocks 0.0 MiB holding nothing + mapped spill (uncharged) 32.0 MiB",
            "memory type 2 (HOST_VISIBLE|HOST_COHERENT|HOST_CACHED; heap 1, not counted): \
             64.0 MiB = shared blocks 64.0 MiB holding GpuToCpu 1.0 MiB",
            "memory type 3 (DEVICE_LOCAL|HOST_VISIBLE|HOST_COHERENT; heap 0): 144.0 MiB = \
             shared blocks 128.0 MiB holding GpuOnly 2.0 MiB, CpuToGpu 64.0 MiB + mapped by \
             the backend 16.0 MiB",
            "by memory type on the counted heaps 800.0 MiB; driver usage 1000.0 MiB; usage - \
             by type 200.0 MiB (the driver's own memory and anything allocated outside the \
             backend's allocators); the heap's blocks by type and tally 896.0 MiB \
             (agree with the heap's own count)",
        ]
    );

    let off = vram_breakdown_lines(&breakdown(900 * MIB), &types, &counted, None);
    assert_eq!(
        off.last().unwrap(),
        "by memory type on the counted heaps 800.0 MiB; driver usage unknown (no \
         VK_EXT_memory_budget); the heap's blocks by type and tally 896.0 MiB \
         (DISAGREE: the heap holds 900.0 MiB with the heap's own count)"
    );
}

/// With `prof.vram` on, the breakdown's tally moves by exactly a buffer's committed bytes, in
/// the kind and memory type the buffer took, for one buffer of each kind the backend makes:
/// pooled sub-allocations at every location, an own block, and a mapped allocation of its own,
/// charged and spilled. Each comes back to where it was when the buffer drops, and the tally
/// agrees with the heap's own count throughout.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn vram_breakdown_tally_follows_each_kind_of_allocation() {
    use pool::MemKind::{Mapped, MappedSpill, Own, Sub};
    let mut cfg = test_config();
    cfg.prof.vram = true;
    let be = VulkanBackend::new_with(Arc::new(cfg)).expect("VulkanBackend");
    let tally = || {
        let b = be.shared.pool.breakdown().expect("the breakdown is on");
        let blocks: u64 = b.blocks.iter().sum();
        let own: u64 = b
            .live
            .iter()
            .filter(|(_, kind, _)| kind.own_block())
            .map(|(_, _, bytes)| bytes)
            .sum();
        assert_eq!(
            blocks + own,
            b.reserved,
            "the tally against the heap's own count"
        );
        b.live
    };
    let bytes = |live: &[pool::Live], ty, kind| {
        live.iter()
            .filter(|&&(t, k, _)| (t, k) == (ty, kind))
            .map(|(_, _, bytes)| bytes)
            .sum::<u64>()
    };
    let mp = unsafe {
        be.shared
            .instance
            .get_physical_device_memory_properties(be.shared.physical_device)
    };
    // The memory type a pooled buffer took.
    let type_of = |buf: &VkBuffer| match &buf.backing {
        Backing::Pooled(a, _) => a.memory_type() as usize,
        _ => unreachable!("only pooled buffers are looked up"),
    };
    let check = |what: &str, make: &dyn Fn() -> (VkBuffer, usize, pool::MemKind)| {
        let before = tally();
        let (buf, ty, kind) = make();
        let during = tally();
        assert_eq!(
            bytes(&during, ty, kind) - bytes(&before, ty, kind),
            buf.mem_size,
            "{what}: the tally of {kind:?} in memory type {ty} moves by the buffer's bytes"
        );
        drop(buf);
        assert_eq!(
            bytes(&tally(), ty, kind),
            bytes(&before, ty, kind),
            "{what}: and comes back when it drops"
        );
    };
    for (usage, loc) in [
        (BufferUsage::Activations, Location::GpuOnly),
        (BufferUsage::Staging, Location::CpuToGpu),
        (BufferUsage::Readback, Location::GpuToCpu),
    ] {
        check(&format!("a pooled {usage:?} buffer"), &|| {
            let buf = be.make_alloc(1 << 20, usage).expect("pooled buffer");
            let ty = type_of(&buf);
            (buf, ty, Sub(loc))
        });
    }
    check("an own block", &|| {
        let buf = be
            .make_alloc(DEDICATED_MIN as usize, BufferUsage::Activations)
            .expect("own block");
        let ty = type_of(&buf);
        (buf, ty, Own(Location::GpuOnly))
    });
    for (usage, kind) in [
        (MappedUse::Device, Mapped),
        (MappedUse::Spill, MappedSpill),
        (MappedUse::HostStaging, pool::MemKind::MappedStaging),
    ] {
        check(&format!("a mapped buffer, {usage:?}"), &|| {
            let size = 1 << 20;
            let ci = vk::BufferCreateInfo::default()
                .size(size as u64)
                .usage(BUFFER_USAGE)
                .sharing_mode(vk::SharingMode::EXCLUSIVE);
            let device = &be.shared.device;
            let buffer = unsafe { device.create_buffer(&ci, None) }.expect("create_buffer");
            let req = unsafe { device.get_buffer_memory_requirements(buffer) };
            let ty = (0..mp.memory_type_count)
                .find(|&t| {
                    req.memory_type_bits & (1 << t) != 0
                        && host_mappable(mp.memory_types[t as usize].property_flags)
                })
                .expect("a host-mappable memory type");
            let buf = be
                .alloc_vram_mapped(buffer, size, &req, ty, usage, false, false)
                .expect("mapped buffer");
            (buf, ty as usize, kind)
        });
    }
}

/// One queue family with the given flags and 64 valid timestamp bits.
fn queue_family(flags: vk::QueueFlags) -> vk::QueueFamilyProperties {
    vk::QueueFamilyProperties {
        queue_flags: flags,
        timestamp_valid_bits: 64,
        ..Default::default()
    }
}

/// The device's families in the order amdgpu enumerates them: the universal family first, the
/// compute-only one second.
fn amd_families() -> [vk::QueueFamilyProperties; 2] {
    [
        queue_family(vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE),
        queue_family(vk::QueueFlags::COMPUTE),
    ]
}

/// `auto` and `compute` take the compute-only family; `graphics` never does, wherever the
/// driver lists it.
#[test]
fn the_setting_chooses_between_the_two_families() {
    use tuning::QueueFamily::{Auto, Compute, Graphics};
    let amd = amd_families();
    let swapped = [amd[1], amd[0]];
    for setting in [Auto, Compute] {
        assert_eq!(
            VulkanBackend::pick_queue_family(&amd, setting),
            Some((1, QueueOutcome::ComputeOnly)),
            "{setting:?}"
        );
        assert_eq!(
            VulkanBackend::pick_queue_family(&swapped, setting),
            Some((0, QueueOutcome::ComputeOnly)),
            "{setting:?}"
        );
    }
    assert_eq!(
        VulkanBackend::pick_queue_family(&amd, Graphics),
        Some((0, QueueOutcome::GraphicsAsked))
    );
    assert_eq!(
        VulkanBackend::pick_queue_family(&swapped, Graphics),
        Some((1, QueueOutcome::GraphicsAsked))
    );
}

/// A device with only the universal family takes it under every setting; only `compute`,
/// which asked for the other by name, warns.
#[test]
fn a_device_without_a_compute_only_family_falls_back() {
    use tuning::QueueFamily::{Auto, Compute, Graphics};
    let families = [queue_family(
        vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE,
    )];
    for setting in [Auto, Compute] {
        assert_eq!(
            VulkanBackend::pick_queue_family(&families, setting),
            Some((0, QueueOutcome::NoComputeFamily)),
            "{setting:?}"
        );
    }
    assert!(!QueueOutcome::NoComputeFamily.warns(Auto));
    assert!(QueueOutcome::NoComputeFamily.warns(Compute));
    assert_eq!(
        VulkanBackend::pick_queue_family(&families, Graphics),
        Some((0, QueueOutcome::GraphicsAsked))
    );
}

/// The segment timing, the work bound, the dropped-work check and the per-op profile read
/// timestamps from the submit queue, so a COMPUTE-only family that writes none is passed over
/// while the device has a universal family, and the fallback warns under `auto` and `compute`
/// alike; a second one that does write them is taken. (With no universal family it is the
/// last resort: `an_untimed_compute_only_family_is_the_last_resort`.)
#[test]
fn a_compute_only_family_without_timestamps_is_refused() {
    use tuning::QueueFamily::{Auto, Compute, Graphics};
    let mut families = amd_families();
    families[1].timestamp_valid_bits = 0;
    let mut three = [families[0], families[1], amd_families()[1]];
    for setting in [Auto, Compute] {
        assert_eq!(
            VulkanBackend::pick_queue_family(&families, setting),
            Some((0, QueueOutcome::NoTimestamps)),
            "{setting:?}"
        );
        assert!(QueueOutcome::NoTimestamps.warns(setting), "{setting:?}");
        assert_eq!(
            VulkanBackend::pick_queue_family(&three, setting),
            Some((2, QueueOutcome::ComputeOnly)),
            "{setting:?}"
        );
    }
    // `graphics`, and only compute-only families can compute: the timed one.
    three[0].queue_flags = vk::QueueFlags::GRAPHICS;
    assert_eq!(
        VulkanBackend::pick_queue_family(&three, Graphics),
        Some((2, QueueOutcome::NoUniversalFamily))
    );
    for quiet in [
        QueueOutcome::ComputeOnly,
        QueueOutcome::GraphicsAsked,
        QueueOutcome::NoUniversalFamily,
    ] {
        for setting in [Auto, Compute, Graphics] {
            assert!(!quiet.warns(setting), "{quiet:?} under {setting:?}");
        }
    }
}

/// Every outcome, each reached from the one before it. The match has no wildcard, so a new
/// variant does not compile until it is given a place in the chain.
fn every_queue_outcome() -> Vec<QueueOutcome> {
    use QueueOutcome::*;
    let next = |o: &QueueOutcome| match o {
        ComputeOnly => Some(GraphicsAsked),
        GraphicsAsked => Some(NoUniversalFamily),
        NoUniversalFamily => Some(NoComputeFamily),
        NoComputeFamily => Some(NoTimestamps),
        NoTimestamps => Some(OnlyUntimed),
        OnlyUntimed => None,
    };
    std::iter::successors(Some(ComputeOnly), next).collect()
}

/// The reason printed beside the picked family describes that family and that device: over
/// every ordered choice of up to three families out of every kind, and every setting, the
/// outcome's family kind is the picked family's, its words start with that kind, and what
/// the outcome says about the device (which kinds of family it has, which write timestamps)
/// holds for the family list. Every outcome is reached.
#[test]
fn the_reason_describes_the_family_that_was_picked() {
    use tuning::QueueFamily::Graphics;
    let can_compute =
        |p: &vk::QueueFamilyProperties| p.queue_flags.contains(vk::QueueFlags::COMPUTE);
    let is_universal = |p: &vk::QueueFamilyProperties| {
        can_compute(p) && p.queue_flags.contains(vk::QueueFlags::GRAPHICS)
    };
    let is_compute_only = |p: &vk::QueueFamilyProperties| can_compute(p) && !is_universal(p);
    let is_timed = |p: &vk::QueueFamilyProperties| p.timestamp_valid_bits > 0;
    let kinds: Vec<vk::QueueFamilyProperties> = [
        vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE,
        vk::QueueFlags::COMPUTE,
        vk::QueueFlags::GRAPHICS,
        vk::QueueFlags::TRANSFER,
    ]
    .into_iter()
    .flat_map(|flags| {
        let timed = queue_family(flags);
        let untimed = vk::QueueFamilyProperties {
            timestamp_valid_bits: 0,
            ..timed
        };
        [timed, untimed]
    })
    .collect();
    let mut devices: Vec<Vec<vk::QueueFamilyProperties>> = Vec::new();
    for a in &kinds {
        devices.push(vec![*a]);
        for b in &kinds {
            devices.push(vec![*a, *b]);
            for c in &kinds {
                devices.push(vec![*a, *b, *c]);
            }
        }
    }
    let mut reached = Vec::new();
    for families in &devices {
        let has_universal = families.iter().any(is_universal);
        let has_compute_only = families.iter().any(is_compute_only);
        let has_timed_compute_only = families.iter().any(|p| is_compute_only(p) && is_timed(p));
        for (_, setting) in tuning::QueueFamily::ALL {
            let Some((i, outcome)) = VulkanBackend::pick_queue_family(families, setting) else {
                assert!(
                    !families.iter().any(can_compute),
                    "{setting:?} on {families:?}"
                );
                continue;
            };
            let picked = &families[i as usize];
            let what = format!("{setting:?} on {families:?}: family {i}, {outcome:?}");
            assert!(can_compute(picked), "{what}");
            assert_eq!(outcome.takes_universal(), is_universal(picked), "{what}");
            let reason = outcome.reason();
            let kind = if is_universal(picked) {
                "the universal family"
            } else {
                "a compute-only family"
            };
            assert!(reason.starts_with(kind), "{what}: {reason}");
            // What each outcome says about the setting and the device, held to both.
            let graphics = setting == Graphics;
            let holds = match outcome {
                QueueOutcome::ComputeOnly => !graphics && is_timed(picked),
                QueueOutcome::GraphicsAsked => graphics,
                QueueOutcome::NoUniversalFamily => graphics && !has_universal,
                QueueOutcome::NoComputeFamily => !graphics && !has_compute_only,
                QueueOutcome::NoTimestamps => {
                    !graphics && has_compute_only && !has_timed_compute_only
                }
                QueueOutcome::OnlyUntimed => {
                    !graphics
                        && !is_timed(picked)
                        && !families.iter().any(|p| can_compute(p) && is_timed(p))
                }
            };
            assert!(holds, "{what}: {reason}");
            if !reached.contains(&outcome) {
                reached.push(outcome);
            }
        }
    }
    for outcome in every_queue_outcome() {
        assert!(reached.contains(&outcome), "{outcome:?} was never reached");
    }
}

/// A device whose only families that can compute are COMPUTE-only without timestamps takes
/// one as the last resort: `auto` and `compute` warn, `graphics` does not.
#[test]
fn an_untimed_compute_only_family_is_the_last_resort() {
    use tuning::QueueFamily::{Auto, Compute, Graphics};
    let mut families = [
        queue_family(vk::QueueFlags::GRAPHICS),
        queue_family(vk::QueueFlags::COMPUTE),
    ];
    families[1].timestamp_valid_bits = 0;
    for setting in [Auto, Compute] {
        assert_eq!(
            VulkanBackend::pick_queue_family(&families, setting),
            Some((1, QueueOutcome::OnlyUntimed)),
            "{setting:?}"
        );
        assert!(QueueOutcome::OnlyUntimed.warns(setting), "{setting:?}");
    }
    assert_eq!(
        VulkanBackend::pick_queue_family(&families, Graphics),
        Some((1, QueueOutcome::NoUniversalFamily))
    );
    assert!(!QueueOutcome::NoUniversalFamily.warns(Graphics));
}

#[test]
fn a_family_that_cannot_compute_is_never_picked() {
    let families = [
        queue_family(vk::QueueFlags::GRAPHICS),
        queue_family(vk::QueueFlags::TRANSFER),
    ];
    for (_, setting) in tuning::QueueFamily::ALL {
        assert_eq!(VulkanBackend::pick_queue_family(&families, setting), None);
    }
}

/// A `Buffer` impl that is NOT a `VkBuffer` — stands in for what the multi-backend paths can
/// actually hand a Vulkan op (another backend's buffer, or a `TpBuffer`/`EpBuffer` wrapper).
struct ForeignBuffer {
    size: usize,
}
impl Buffer for ForeignBuffer {
    fn len_bytes(&self) -> usize {
        self.size
    }
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

/// `as_vk_buf` must REJECT a buffer this backend did not allocate. Before the checked downcast
/// it reinterpreted any `&dyn Buffer`'s data pointer as a `VkBuffer` — a foreign struct's
/// leading bytes became a `vk::Buffer` handle and offsets, which then went to the driver. Since
/// `infr multi` hosts several backends in one process (and the MTP draft path can mix them),
/// this is a reachable mis-route, and it must be an `Error::Backend` rather than memory
/// corruption. Needs no GPU: the downcast is pure type identity.
#[test]
fn as_vk_buf_rejects_a_foreign_buffer() {
    let foreign = ForeignBuffer { size: 4096 };
    let err = as_vk_buf(&foreign).map(|_| ());
    match err {
        Err(e) => {
            let msg = e.to_string();
            assert!(
                msg.contains("not allocated by this VulkanBackend") && msg.contains("4096"),
                "error should say the buffer is foreign and report what it could see: {msg}"
            );
        }
        Ok(()) => panic!("a non-VkBuffer must not downcast to &VkBuffer"),
    }
}

/// One entry per physical GPU: a repeated UUID is the same card seen through a second ICD
/// (two AMD driver packages listed each GPU twice on the Windows dev box), so only its first
/// entry keeps an index. An entry with no UUID is never treated as a duplicate.
#[test]
fn distinct_devices_drops_repeated_uuids() {
    let (a, b) = (Some([1u8; vk::UUID_SIZE]), Some([2u8; vk::UUID_SIZE]));
    // The dev box: dGPU, dGPU, iGPU, iGPU.
    assert_eq!(distinct_devices(&[a, a, b, b]), vec![0, 2]);
    // Order is kept, and the first of each UUID wins wherever its twin sits.
    assert_eq!(distinct_devices(&[b, a, b]), vec![0, 1]);
    assert_eq!(distinct_devices(&[None, None, a]), vec![0, 1, 2]);
    assert_eq!(distinct_devices(&[]), Vec::<usize>::new());
}

/// Finding #2: the device-local zero-init fill must cover the WHOLE logical extent, not the old
/// `size / 4 * 4` truncation that left the trailing 1-3 bytes of a non-multiple-of-4 buffer
/// holding recycled VRAM. `fill_span` rounds UP to the 4-byte multiple `vkCmdFillBuffer` needs,
/// and the buffer is CREATED at that same span so the fill stays in-bounds.
#[test]
fn fill_span_covers_the_whole_buffer() {
    // 4-aligned sizes are unchanged (identity) — every current tensor, so the fill is
    // byte-for-byte what it was.
    for aligned in [0usize, 4, 8, 64, 4096] {
        assert_eq!(
            fill_span(aligned),
            aligned as u64,
            "4-aligned size is identity"
        );
    }
    // Non-multiple-of-4 sizes round UP and FULLY cover the logical extent (never truncate).
    for size in [1usize, 2, 3, 5, 6, 7, 13, 4095] {
        let span = fill_span(size);
        assert!(
            span >= size as u64,
            "fill must reach the last byte of size {size}"
        );
        assert!(
            span - size as u64 <= 3,
            "rounds up by at most 3 bytes (size {size})"
        );
        assert_eq!(
            span % 4,
            0,
            "vkCmdFillBuffer size must be a 4-byte multiple"
        );
        // The key regression guard: the OLD truncation would drop the tail.
        assert!(
            span > (size / 4 * 4) as u64,
            "must not truncate the tail of size {size}"
        );
    }
}

/// A device missing a feature the kernels need without fallback is refused with the feature
/// named, and a device with both is accepted.
#[test]
fn required_features_are_named_when_missing() {
    assert!(check_required_features(true, true).is_ok());
    for (int8, full_sg, name) in [
        (false, true, "shaderInt8"),
        (true, false, "computeFullSubgroups"),
    ] {
        let msg = check_required_features(int8, full_sg)
            .expect_err("a missing required feature must refuse the device")
            .to_string();
        assert!(msg.contains(name), "error does not name {name}: {msg}");
    }
}

/// A buffer the recorder binds whole must fit `maxStorageBufferRange`, so creation refuses a
/// bigger one with an error rather than leaving the bind to exceed the limit. Weights live in
/// the arena and are bound by sub-range, and a staging buffer may be a copy-only ring larger
/// than any binding, so neither is held to it. The limit is lowered on this test's thread
/// only, since no device here reports one a buffer can exceed.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn buffers_bound_whole_are_refused_past_the_storage_range() {
    let Some(be_) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
        return; // no GPU — self-skip
    };
    const LIMIT: usize = 1 << 20;
    TEST_BIND_LIMIT.with(|l| l.set(Some(LIMIT as u64)));
    assert!(be_.alloc(LIMIT, BufferUsage::Activations).is_ok());
    for usage in [BufferUsage::Activations, BufferUsage::KvCache] {
        let err = match be_.alloc(LIMIT + 4, usage) {
            Ok(_) => panic!("{usage:?}: a buffer past maxStorageBufferRange must be refused"),
            Err(e) => e.to_string(),
        };
        assert!(err.contains("maxStorageBufferRange"), "{usage:?}: {err}");
    }
    for usage in [
        BufferUsage::Weights,
        BufferUsage::Staging,
        BufferUsage::Readback,
    ] {
        assert!(be_.alloc(2 * LIMIT, usage).is_ok(), "{usage:?}");
    }
    TEST_BIND_LIMIT.with(|l| l.set(None));
}

/// The host reads and writes mappings without flushing or invalidating them, so only memory
/// both host-visible and host-coherent counts as mappable.
#[test]
fn host_mappable_memory_is_host_visible_and_coherent() {
    use vk::MemoryPropertyFlags as F;
    let cases = [
        (F::HOST_VISIBLE | F::HOST_COHERENT, true),
        (F::HOST_VISIBLE | F::HOST_COHERENT | F::HOST_CACHED, true),
        (F::DEVICE_LOCAL | F::HOST_VISIBLE | F::HOST_COHERENT, true),
        (F::HOST_VISIBLE, false),
        (F::HOST_VISIBLE | F::HOST_CACHED, false),
        (F::DEVICE_LOCAL | F::HOST_VISIBLE, false),
        (F::HOST_COHERENT, false),
        (F::DEVICE_LOCAL, false),
    ];
    for (flags, want) in cases {
        assert_eq!(host_mappable(flags), want, "{flags:?}");
        assert_eq!(
            check_host_mappable("probe", flags).is_ok(),
            want,
            "{flags:?}"
        );
    }
    let err = check_host_mappable("staging", F::HOST_VISIBLE | F::HOST_CACHED)
        .expect_err("a non-coherent type must be refused")
        .to_string();
    assert!(
        err.contains("staging") && err.contains("HOST_CACHED"),
        "the refusal names the allocation and the memory's flags: {err}"
    );
}

/// The overflow and KV-overflow placements map their memory, so their type search passes over
/// a host-visible type that is not coherent, even when it comes first.
#[test]
fn overflow_type_skips_non_coherent_host_memory() {
    use vk::MemoryPropertyFlags as F;
    let mut mp = vk::PhysicalDeviceMemoryProperties {
        memory_type_count: 3,
        memory_heap_count: 2,
        ..Default::default()
    };
    mp.memory_heaps[0].flags = vk::MemoryHeapFlags::DEVICE_LOCAL;
    mp.memory_heaps[0].size = 1 << 30;
    mp.memory_heaps[1].size = 1 << 30;
    mp.memory_types[0] = vk::MemoryType {
        property_flags: F::DEVICE_LOCAL,
        heap_index: 0,
    };
    mp.memory_types[1] = vk::MemoryType {
        property_flags: F::HOST_VISIBLE | F::HOST_CACHED,
        heap_index: 1,
    };
    mp.memory_types[2] = vk::MemoryType {
        property_flags: F::HOST_VISIBLE | F::HOST_COHERENT,
        heap_index: 1,
    };
    assert_eq!(probe_uma_overflow_type(&mp), Some(2));
    mp.memory_type_count = 2;
    assert_eq!(probe_uma_overflow_type(&mp), None);
}

/// Every command buffer whose writes the host reads ends through `end_for_host`, so a host
/// read after its wait sees what the GPU wrote. No test can watch the missing dependency fail
/// on the AMD drivers here, so this holds the rule in the source: a raw `end_command_buffer`
/// call, in any spelling (`device.end_command_buffer(..)`,
/// `ash::Device::end_command_buffer(..)`, `(device.fp_v1_0().end_command_buffer)(..)`, a call
/// split after the method name), is allowed only in the functions listed, where the host reads
/// nothing back.
#[test]
fn submitted_command_buffers_end_with_the_host_read_dependency() {
    // Split so this file's own copy of it is not counted.
    const METHOD: &str = concat!("end_command", "_buffer");
    // Whether a source line calls the method: `.end_command_buffer(` or a path call
    // (`ash::Device::end_command_buffer(`) with any whitespace before the parenthesis, the raw
    // function pointer (`(device.fp_v1_0().end_command_buffer)(..)`), or the name ending a
    // line that continues with it.
    fn calls(line: &str) -> bool {
        let code = line.split("//").next().unwrap_or("");
        code.match_indices(METHOD).any(|(i, _)| {
            (code[..i].ends_with('.') || code[..i].ends_with("::"))
                && code[i + METHOD.len()..]
                    .trim_start()
                    .chars()
                    .next()
                    .is_none_or(|c| c == '(' || c == ')')
        })
    }
    let m = METHOD;
    assert!(calls(&format!(
        "        unsafe {{ ash::Device::{m}(device, cmd) }}"
    )));
    assert!(calls(&format!(
        "    unsafe {{ (device.fp_v1_0().{m})(cmd) }};"
    )));
    assert!(calls(&format!("            .{m} (cmd)")));
    assert!(calls(&format!("            .{m}")));
    assert!(!calls(&format!("        // device.{m}(cmd)")));
    assert!(!calls(&format!(
        "        be(format!(\"staging ring {m}: {{e}}\"))"
    )));
    // (file under `src/`, enclosing function, why a raw end is right there)
    let allowed: &[(&str, &str, &str)] = &[
        ("staging.rs", "end_for_host", "the helper itself"),
        (
            "staging.rs",
            "upload_staged_ring",
            "host-to-device weight copies; the host reads nothing back",
        ),
        (
            "recorder/submit.rs",
            "discard",
            "a recording abandoned unsubmitted",
        ),
        (
            "tp_sem.rs",
            "tp_record_copies",
            "device-to-device copies between peers, never read by the host",
        ),
    ];
    fn sources(dir: &std::path::Path, out: &mut Vec<std::path::PathBuf>) {
        for e in std::fs::read_dir(dir).expect("read src") {
            let p = e.expect("dir entry").path();
            if p.is_dir() {
                sources(&p, out);
            } else if p.extension().is_some_and(|x| x == "rs") {
                out.push(p);
            }
        }
    }
    // The name of the nearest `fn` declared on or above `lines[at]`.
    fn enclosing_fn(lines: &[&str], at: usize) -> String {
        lines[..=at]
            .iter()
            .rev()
            .find_map(|l| {
                let rest = l.split("fn ").nth(1)?;
                let code = l.split("//").next().unwrap_or("");
                code.contains("fn ").then(|| {
                    rest.chars()
                        .take_while(|c| c.is_alphanumeric() || *c == '_')
                        .collect::<String>()
                })
            })
            .unwrap_or_default()
    }
    let src = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut files = Vec::new();
    sources(&src, &mut files);
    assert!(files.len() > 10, "found the crate's sources under {src:?}");
    let mut found = Vec::new();
    for f in &files {
        let text = std::fs::read_to_string(f).expect("read source");
        let lines: Vec<&str> = text.lines().collect();
        let rel = f
            .strip_prefix(&src)
            .unwrap()
            .to_string_lossy()
            .replace('\\', "/");
        for (i, l) in lines.iter().enumerate() {
            if calls(l) {
                found.push((rel.clone(), enclosing_fn(&lines, i)));
            }
        }
    }
    for (file, func) in &found {
        assert!(
            allowed.iter().any(|(f, n, _)| f == file && n == func),
            "{file}: `{func}` ends a command buffer without end_for_host; end one whose \
             writes the host reads with end_for_host, or list the site here with its reason"
        );
    }
    for (file, func, _) in allowed {
        assert_eq!(
            found.iter().filter(|(f, n)| f == file && n == func).count(),
            1,
            "{file}: `{func}` should hold exactly one raw end"
        );
    }
}

/// A recorder opened inside a weight-load scope waits for the staging ring's copies still in
/// flight, so nothing it records can run before a weight it reads has landed.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn a_recorder_in_a_load_scope_waits_for_staged_uploads() {
    let Some(be_) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
        return; // no GPU — self-skip
    };
    let bytes: Vec<u8> = (0..RING_SLOT_BYTES + 4096)
        .map(|i| (i % 251) as u8)
        .collect();
    let dst = be_.alloc(bytes.len(), BufferUsage::Activations).unwrap();
    assert!(
        as_vk_buf(dst.as_ref()).unwrap().mapped_ptr().is_none(),
        "an Activations buffer is filled by a copy, not through a mapping"
    );
    let scope = be_.weight_progress_scope(None);
    be_.upload(dst.as_ref(), &bytes).unwrap();
    assert!(
        be_.shared.staging_ring_busy(),
        "the upload went through the staging ring and was not waited for"
    );
    let rec = be_.recorder().unwrap();
    assert!(
        !be_.shared.staging_ring_busy(),
        "opening a recorder waits for the ring's copies"
    );
    rec.discard().unwrap();
    drop(scope);
    let mut back = vec![0u8; bytes.len()];
    be_.download(dst.as_ref(), &mut back).unwrap();
    assert!(back == bytes, "the staged upload landed");
}

/// `tp_record_copies` builds `vkCmdCopyBuffer` regions from caller byte counts; one that runs
/// past either buffer must be refused before anything is recorded or submitted.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn tp_copies_reject_out_of_bounds_extents() {
    let Some(be_) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
        return; // no GPU — self-skip
    };
    let small = be_.alloc(256, BufferUsage::Activations).unwrap();
    let big = be_.alloc(1024, BufferUsage::Activations).unwrap();
    // Source too short first, so a missing check only over-reads on the red run.
    let err = be_
        .p2p_gather_copy(small.as_ref(), big.as_ref(), 512)
        .expect_err("a copy reading past its source must be refused");
    assert!(
        err.to_string()
            .contains("512 bytes out of a 256-byte buffer"),
        "{err}"
    );
    let err = be_
        .p2p_gather_copy(big.as_ref(), small.as_ref(), 512)
        .expect_err("a copy writing past its destination must be refused");
    assert!(
        err.to_string().contains("512 bytes into a 256-byte buffer"),
        "{err}"
    );
}

/// The transfer bounds guard shared by `upload`/`download`/`copy_buffer` (no GPU needed — this
/// is why the check is a free function over two `usize`s instead of inline in each method).
///
/// `download` used to have NO guard at all: it `copy_nonoverlapping`'d `dst.len()` bytes out of
/// the source's mapping, so an oversize host slice read past the end of the buffer. `copy_buffer`
/// checked neither side. The boundary that matters is `bytes == size` — a full-buffer transfer is
/// legal and every real caller sits exactly there.
#[test]
fn check_extent_rejects_only_out_of_bounds_transfers() {
    // In-bounds, including the exact-fit and empty edges: never an error.
    for bytes in [0usize, 1, 31, 32] {
        assert!(
            check_extent("download", "out of", bytes, 32).is_ok(),
            "{bytes} bytes out of a 32-byte buffer is in bounds"
        );
    }
    // One past the end, and the pathological ask.
    assert!(check_extent("download", "out of", 33, 32).is_err());
    assert!(check_extent("copy_buffer", "into", usize::MAX, 32).is_err());
    // A zero-length buffer accepts only a zero-length transfer.
    assert!(check_extent("upload", "into", 0, 0).is_ok());
    assert!(check_extent("upload", "into", 1, 0).is_err());
    // The message keeps `upload`'s long-standing wording (it is the template the other two
    // callers were written to match), so a failure reads the same whichever path raised it.
    let msg = check_extent("upload", "into", 64, 32)
        .unwrap_err()
        .to_string();
    assert!(
        msg.contains("upload: 64 bytes into a 32-byte buffer"),
        "unexpected message: {msg}"
    );
}

/// `INFR_DEV` index resolution (no GPU needed). Now the SINGLE device-selection env, it can hold
/// `metal`/`cpu` — the Vulkan reader must TOLERATE those (fall back to the discrete default,
/// `None`) rather than hard-erroring — while still hard-erroring on an out-of-range/garbage
/// Vulkan index (typo protection preserved).
#[test]
fn infr_dev_index_tolerates_non_vulkan_specs() {
    // Unset / empty → discrete default.
    assert_eq!(resolve_infr_dev_index(None).unwrap(), None);
    assert_eq!(resolve_infr_dev_index(Some("")).unwrap(), None);
    assert_eq!(resolve_infr_dev_index(Some("  ")).unwrap(), None);
    // metal / cpu (case-insensitive) → tolerated, discrete default (NOT an error).
    assert_eq!(resolve_infr_dev_index(Some("metal")).unwrap(), None);
    assert_eq!(resolve_infr_dev_index(Some("cpu")).unwrap(), None);
    assert_eq!(resolve_infr_dev_index(Some("Metal")).unwrap(), None);
    assert_eq!(resolve_infr_dev_index(Some("CPU")).unwrap(), None);
    // Valid Vulkan indices (VulkanN / bare N), case-insensitive.
    assert_eq!(resolve_infr_dev_index(Some("Vulkan0")).unwrap(), Some(0));
    assert_eq!(resolve_infr_dev_index(Some("vulkan1")).unwrap(), Some(1));
    assert_eq!(resolve_infr_dev_index(Some("1")).unwrap(), Some(1));
    // Unparseable Vulkan spec → HARD ERROR.
    assert!(resolve_infr_dev_index(Some("VulkanX")).is_err());
    // Out-of-range → HARD ERROR (typo protection), against the listing it is matched with.
    let ids = [gpu(DISCRETE, 1, "A"), gpu(DISCRETE, 2, "B")];
    let err = resolve_device(Some(99), &ids, &ids, "INFR_DEV/--dev `Vulkan99`")
        .unwrap_err()
        .to_string();
    assert!(
        err.contains("no such Vulkan device") && err.contains("Vulkan1=B"),
        "{err}"
    );
}

/// A `Config` built as a VALUE reaches `pick_device`: `device.dev` is threaded in
/// as a parameter, so the two consumers of the one raw string (`infr-cli`'s `parse_dev_spec`
/// and this crate's index resolver) each keep their own parse and neither reads the
/// environment. No GPU needed — this pins the plumbing, `dev_from_config_selects_the_device`
/// below pins the effect.
#[test]
fn config_device_dev_feeds_the_index_resolver() {
    let spec = |v: Option<&str>| {
        let mut cfg = Config::default();
        cfg.device.dev = v.map(str::to_string);
        resolve_infr_dev_index(cfg.device.dev.as_deref())
    };
    assert_eq!(spec(None).unwrap(), None, "unset ⇒ the discrete default");
    assert_eq!(spec(Some("Vulkan1")).unwrap(), Some(1));
    assert_eq!(
        spec(Some("metal")).unwrap(),
        None,
        "tolerated, not an error"
    );
    assert!(spec(Some("VulkanX")).is_err(), "typo protection preserved");
}

/// Backends built one after another get the one value `init_once` created first: the shared
/// instance is created once per process, not once per backend.
#[test]
fn init_once_creates_once_for_sequential_callers() {
    let (cell, creating) = (OnceLock::new(), Mutex::new(()));
    let calls = AtomicUsize::new(0);
    let first: *const usize =
        init_once(
            &cell,
            &creating,
            || Ok(calls.fetch_add(1, Ordering::SeqCst)),
        )
        .unwrap();
    for _ in 0..30 {
        let again = init_once(
            &cell,
            &creating,
            || Ok(calls.fetch_add(1, Ordering::SeqCst)),
        );
        assert!(std::ptr::eq(again.unwrap(), first));
    }
    assert_eq!(calls.load(Ordering::SeqCst), 1);
}

/// Backends built at once on several threads still create it once, and all get that one.
#[test]
fn init_once_creates_once_for_concurrent_callers() {
    const THREADS: usize = 8;
    let (cell, creating) = (OnceLock::new(), Mutex::new(()));
    let calls = AtomicUsize::new(0);
    let start = std::sync::Barrier::new(THREADS);
    let got: Vec<usize> = std::thread::scope(|s| {
        let handles: Vec<_> = (0..THREADS)
            .map(|_| {
                s.spawn(|| {
                    start.wait();
                    let v = init_once(&cell, &creating, || {
                        // Long enough for every thread to reach the cell while it is empty.
                        std::thread::sleep(std::time::Duration::from_millis(50));
                        Ok(calls.fetch_add(1, Ordering::SeqCst))
                    })
                    .unwrap();
                    v as *const usize as usize
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    assert!(got.iter().all(|&p| p == got[0]), "{got:?}");
}

/// A failed creation (no loader, no driver) is not kept: the next caller creates again.
#[test]
fn init_once_does_not_keep_a_failure() {
    let (cell, creating) = (OnceLock::new(), Mutex::new(()));
    let failed: Result<&u32> = init_once(&cell, &creating, || Err(be("no driver")));
    assert!(failed.is_err());
    assert!(cell.get().is_none());
    assert_eq!(*init_once(&cell, &creating, || Ok(7)).unwrap(), 7);
    assert_eq!(*init_once(&cell, &creating, || Ok(8)).unwrap(), 7);
}

/// The crate creates one `VkInstance` and never destroys it or an instance-level child object
/// (see `SharedVk`): a second creation would bring back an instance per backend, and a
/// destruction would free the instance under every live backend, or need the lock it is
/// shared without. A text scan of the crate's `src/`: a destroy function's name anywhere (a
/// call, a path such as `Instance::name` passed as a value, or the raw function-table field)
/// fails it, and so does the creation function's name anywhere but the one call and the line
/// holding its error text. It cannot see a name built by a macro, nor anything outside
/// `src/`. The names are assembled at run time, so this test does not match itself.
///
/// GPU-free tests cover `init_once` and this scan, not that `shared_vk` reaches the instance
/// through `init_once`; only the ignored GPU test `many_backends_keep_their_device` covers that
/// wiring.
#[test]
fn the_shared_instance_is_never_destroyed() {
    fn rust_files(dir: &std::path::Path, out: &mut Vec<std::path::PathBuf>) {
        for entry in std::fs::read_dir(dir).expect("read src dir") {
            let path = entry.expect("dir entry").path();
            if path.is_dir() {
                rust_files(&path, out);
            } else if path.extension().is_some_and(|e| e == "rs") {
                out.push(path);
            }
        }
    }
    let src = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut files = Vec::new();
    rust_files(&src, &mut files);
    assert!(
        files.iter().any(|f| f.ends_with("lib.rs")),
        "scanned no lib.rs under {}",
        src.display()
    );
    let lines_where = |is_hit: &dyn Fn(&str) -> bool| -> Vec<String> {
        let mut hits = Vec::new();
        for f in &files {
            let text = std::fs::read_to_string(f).expect("read source");
            for (n, line) in text.lines().enumerate() {
                if is_hit(line) {
                    hits.push(format!("{}:{}", f.display(), n + 1));
                }
            }
        }
        hits
    };
    let name = |verb: &str, what: &str| format!("{verb}_{what}");
    let create = name("create", "instance");
    let (call, error_text) = (format!("{create}("), format!("\"{create}: "));
    let created = lines_where(&|l| l.contains(&call));
    assert_eq!(
        created.len(),
        1,
        "one instance creation, in `create_shared_vk`: {created:?}"
    );
    // Any other mention: the function table's field (`fp_v1_0().name`), a path used as a value.
    let stray =
        lines_where(&|l| l.contains(&create) && !l.contains(&call) && !l.contains(&error_text));
    assert!(stray.is_empty(), "{create}: {stray:?}");
    for what in [
        "instance",
        "debug_utils_messenger",
        "debug_report_callback",
        "surface",
    ] {
        let destroy = name("destroy", what);
        let hits = lines_where(&|l| l.contains(&destroy));
        assert!(hits.is_empty(), "{destroy}: {hits:?}");
    }
}

const DISCRETE: vk::PhysicalDeviceType = vk::PhysicalDeviceType::DISCRETE_GPU;
const INTEGRATED: vk::PhysicalDeviceType = vk::PhysicalDeviceType::INTEGRATED_GPU;
const CPU: vk::PhysicalDeviceType = vk::PhysicalDeviceType::CPU;

/// A listed device of class `kind` whose UUID is `tag` repeated.
fn gpu(kind: vk::PhysicalDeviceType, tag: u8, name: &str) -> DeviceId {
    DeviceId {
        kind,
        uuid: Some([tag; vk::UUID_SIZE]),
        name: name.into(),
    }
}

/// A CPU device (llvmpipe) takes no `VulkanN` index, wherever the loader puts it, and the
/// UUID dedupe still applies to what is left. The laptop this was found on enumerates
/// Intel iGPU, llvmpipe, MX550; llama.cpp lists only the two GPUs.
#[test]
fn listed_devices_leave_out_cpu_devices() {
    let (igpu, cpu, dgpu) = (
        gpu(INTEGRATED, 1, "Intel"),
        gpu(CPU, 2, "llvmpipe"),
        gpu(DISCRETE, 3, "MX550"),
    );
    let raw = [igpu.clone(), cpu.clone(), dgpu.clone()];
    assert_eq!(listed_devices(&raw), vec![0, 2]);
    assert_eq!(
        listed_devices(std::slice::from_ref(&cpu)),
        Vec::<usize>::new()
    );
    // The dedupe runs over the GPUs: a repeated GPU UUID is still dropped.
    assert_eq!(listed_devices(&[cpu, dgpu.clone(), igpu, dgpu]), vec![1, 2]);
}

/// A snapshot device that has since dropped out of the enumeration is an error naming it —
/// never the device that slid into its position (on the laptop, llvmpipe took `Vulkan1` when
/// the MX550 vanished). Covers an index request and the discrete default.
#[test]
fn a_snapshot_device_that_vanished_is_an_error() {
    let snap = [gpu(INTEGRATED, 1, "Intel"), gpu(DISCRETE, 3, "MX550")];
    let later = [gpu(INTEGRATED, 1, "Intel"), gpu(INTEGRATED, 4, "Other")];
    for req in [Some(1), None] {
        assert_eq!(resolve_device(req, &snap, &snap, "r").unwrap(), (1, 1));
        let err = resolve_device(req, &snap, &later, "r")
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("MX550")
                && err.contains(&"03".repeat(vk::UUID_SIZE))
                && err.contains("no longer enumerated"),
            "{err}"
        );
    }
}

/// Two indices never alias one GPU. With `[A, B, C]` first seen, `B` bound as `Vulkan1`, and
/// then `A` dropping out, `Vulkan0` must fail rather than take position 0, which is `B` now:
/// the multi-device paths (`infr multi`, the pipeline and expert-parallel backends) would
/// otherwise put two "devices" on one GPU.
#[test]
fn an_index_never_aliases_another_snapshot_device() {
    let (a, b, c) = (
        gpu(DISCRETE, 1, "A"),
        gpu(DISCRETE, 2, "B"),
        gpu(DISCRETE, 3, "C"),
    );
    let snap = [a, b.clone(), c.clone()];
    let later = [b, c];
    assert_eq!(resolve_device(Some(1), &snap, &later, "r").unwrap(), (1, 0));
    let err = resolve_device(Some(0), &snap, &later, "r")
        .unwrap_err()
        .to_string();
    assert!(
        err.contains("no longer enumerated") && err.contains(" A "),
        "{err}"
    );
    assert_eq!(resolve_device(Some(2), &snap, &later, "r").unwrap(), (2, 1));
    // Past the snapshot is no such device, even where today's listing is longer.
    let err = resolve_device(Some(3), &snap, &snap, "r")
        .unwrap_err()
        .to_string();
    assert!(err.contains("no such Vulkan device"), "{err}");
}

/// The normal case: a snapshot device is found by UUID wherever it now sits.
#[test]
fn a_snapshot_device_is_found_after_a_reorder() {
    let (a, b) = (gpu(INTEGRATED, 1, "Intel"), gpu(DISCRETE, 3, "MX550"));
    let snap = [a.clone(), b.clone()];
    let reordered = [b, a];
    assert_eq!(
        resolve_device(Some(0), &snap, &reordered, "r").unwrap(),
        (0, 1)
    );
    assert_eq!(
        resolve_device(Some(1), &snap, &reordered, "r").unwrap(),
        (1, 0)
    );
    assert_eq!(
        resolve_device(None, &snap, &reordered, "r").unwrap(),
        (1, 0)
    );
}

/// A device without a UUID keeps its position only while the same kind of device (no UUID,
/// same class and name) is still there. Snapshot `[X, A]` with today's `[A]` must not make
/// `Vulkan0` a second name for `A`, and another UUID-less device in its place is not it either.
#[test]
fn a_device_without_a_uuid_never_aliases_another() {
    let anon = |name: &str| DeviceId {
        uuid: None,
        ..gpu(DISCRETE, 0, name)
    };
    let a = gpu(DISCRETE, 1, "A");
    let snap = [anon("X"), a.clone()];
    assert_eq!(resolve_device(Some(0), &snap, &snap, "r").unwrap(), (0, 0));
    let later = [a.clone()];
    let err = resolve_device(Some(0), &snap, &later, "r")
        .unwrap_err()
        .to_string();
    assert!(
        err.contains("X (no UUID, position 0) is no longer enumerated"),
        "{err}"
    );
    assert_eq!(resolve_device(Some(1), &snap, &later, "r").unwrap(), (1, 0));
    assert!(resolve_device(Some(0), &snap, &[anon("Y"), a], "r").is_err());
}

/// A process whose GPUs have all gone gets the error naming the device it had, not the
/// generic "no devices" one, which the bench harness turns into a skip; only a process that
/// never listed a GPU gets that.
#[test]
fn an_empty_listing_after_the_snapshot_names_the_gone_device() {
    let cell = OnceLock::new();
    let none: [DeviceId; 0] = [];
    let msg = |r: Result<(usize, usize)>| r.unwrap_err().to_string();
    let never = msg(VulkanBackend::pick_device(&cell, &none, None, None));
    assert!(never.ends_with("no Vulkan physical devices"), "{never}");
    let gpu0 = gpu(DISCRETE, 3, "MX550");
    VulkanBackend::pick_device(&cell, std::slice::from_ref(&gpu0), None, None).unwrap();
    for (explicit, spec) in [(None, None), (None, Some("Vulkan0")), (Some(0), None)] {
        let gone = msg(VulkanBackend::pick_device(&cell, &none, explicit, spec));
        assert!(
            gone.contains("the selected Vulkan device MX550")
                && gone.contains("no longer enumerated"),
            "{gone}"
        );
    }
}

/// What a listing reports once a snapshot exists: snapshot indices, stable after a dropout.
/// The gone device is left out and its index is not reused, so each index shown is one
/// `--dev` and `new_on` bind to the same device.
#[test]
fn listing_indices_stay_stable_after_a_dropout() {
    let (a, b, c) = (
        gpu(DISCRETE, 1, "A"),
        gpu(DISCRETE, 2, "B"),
        gpu(DISCRETE, 3, "C"),
    );
    let snap = [a.clone(), b.clone(), c.clone()];
    assert_eq!(
        snapshot_positions(&snap, &snap),
        vec![(0, 0), (1, 1), (2, 2)]
    );
    assert_eq!(
        snapshot_positions(&snap, &[b.clone(), c.clone()]),
        vec![(1, 0), (2, 1)]
    );
    // A device the snapshot never saw takes no index.
    let d = gpu(DISCRETE, 4, "D");
    assert_eq!(snapshot_positions(&snap, &[d, c, b]), vec![(1, 2), (2, 1)]);
}

/// The first non-empty listing is the snapshot, and a later listing does not replace it; an
/// empty one is not taken.
#[test]
fn the_first_non_empty_listing_is_the_snapshot() {
    let cell = OnceLock::new();
    let (a, b) = (gpu(DISCRETE, 1, "A"), gpu(DISCRETE, 2, "B"));
    assert!(device_snapshot(&cell, &[]).is_empty());
    assert!(cell.get().is_none(), "an empty listing must not be taken");
    assert_eq!(
        device_snapshot(&cell, &[a.clone(), b.clone()]),
        [a.clone(), b.clone()]
    );
    assert_eq!(device_snapshot(&cell, std::slice::from_ref(&b)), [a, b]);
}

/// `pick_device` maps each request onto the snapshot index it asks for, and names it in the
/// errors: `INFR_DEV=VulkanN` is `N`, `new_on(N)` is `N` whatever `INFR_DEV` says, anything
/// else (unset, `metal`, `cpu`) the discrete default.
#[test]
fn pick_device_maps_each_request_to_its_index() {
    let cell = OnceLock::new();
    let (a, b) = (gpu(INTEGRATED, 1, "A"), gpu(DISCRETE, 2, "B"));
    let ids = [a.clone(), b];
    let pick = |explicit, spec| VulkanBackend::pick_device(&cell, &ids, explicit, spec);
    assert_eq!(pick(None, Some("Vulkan0")).unwrap(), (0, 0));
    assert_eq!(pick(None, Some("vulkan1")).unwrap(), (1, 1));
    assert_eq!(
        pick(Some(0), Some("Vulkan1")).unwrap(),
        (0, 0),
        "new_on wins"
    );
    assert_eq!(pick(None, None).unwrap(), (1, 1), "the discrete default");
    assert_eq!(pick(None, Some("metal")).unwrap(), (1, 1));
    let err = |explicit, spec| pick(explicit, spec).unwrap_err().to_string();
    assert!(err(None, Some("Vulkan5")).contains("INFR_DEV/--dev `Vulkan5`: no such"));
    assert!(err(Some(5), None).contains("VulkanBackend::new_on(5): no such"));
    assert!(err(None, Some("VulkanX")).contains("expected `VulkanN`"));
    // The default's label shows once its device is gone.
    let gone = VulkanBackend::pick_device(&cell, std::slice::from_ref(&a), None, None);
    let msg = gone.unwrap_err().to_string();
    assert!(
        msg.contains("the default Vulkan device: the selected"),
        "{msg}"
    );
}

/// `kernels.vulkan.pipeline_cache_disk = false` (`INFR_NO_PIPELINE_CACHE`) must suppress DISK
/// persistence — the whole knob — while the default keeps it. Driven through the field, not the
/// environment (R7); no GPU needed since the constructor only reads properties + `$HOME`.
#[test]
fn pipeline_cache_disk_flag_gates_persistence() {
    let props = vk::PhysicalDeviceProperties::default();
    assert!(
        crate::pcache::PcachePersist::new(&props, false).is_none(),
        "cleared `pipeline_cache_disk` must disable on-disk persistence"
    );
    // The default is ON; it can still be `None` when the platform has no cache directory to
    // put a blob in, which is not this knob's doing — assert only the knob's direction. Ask
    // the resolver the code itself uses rather than re-deriving it from the environment: a
    // second copy of that rule is how this test started asserting `$HOME`, which Windows does
    // not set, against a `cache_dir()` that resolves there perfectly well.
    let has_cache_dir = infr_core::kernel_cache::cache_dir().is_some();
    assert_eq!(
        crate::pcache::PcachePersist::new(&props, true).is_some(),
        has_cache_dir,
        "with the flag set, persistence is on iff a cache dir exists"
    );
}

/// On real hardware: the capability MASKERS are configuration, `Capabilities` stays a
/// probe result. Clearing `kernels.vulkan.f16` must drop `caps.f16` AND `caps.f16_coopmat()`
/// (f16 is a coopmat prerequisite — the AND `INFR_NO_F16` has always implied); clearing
/// `coopmat` alone must drop the coopmat tiers while LEAVING `caps.f16` up; clearing `i8_dot`
/// must drop `caps.i8_dot` alone. Each backend is built from a VALUE — no env, no `EnvGuard`,
/// no ordering hazard (R7).
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn config_masks_the_capability_probe() {
    let build = |f: &dyn Fn(&mut Config)| {
        let mut cfg = test_config();
        f(&mut cfg);
        VulkanBackend::new_with(Arc::new(cfg)).expect("VulkanBackend::new_with")
    };
    let base = build(&|_| {});
    let (f16, cm, i8dot) = {
        let c = base.caps();
        (c.f16, c.f16_coopmat(), c.i8_dot)
    };
    drop(base);
    println!("baseline caps: f16={f16} f16cm={cm} i8dot={i8dot}");

    let no_f16 = build(&|c| c.kernels.vulkan.f16 = false);
    assert!(!no_f16.caps().f16, "`f16 = false` must clear caps.f16");
    assert!(
        !no_f16.caps().f16_coopmat(),
        "f16 is a coopmat prerequisite: clearing it must drop coopmat too"
    );
    drop(no_f16);

    let no_cm = build(&|c| c.kernels.vulkan.coopmat = false);
    assert!(
        !no_cm.caps().f16_coopmat(),
        "`coopmat = false` must drop the f16 coopmat tier"
    );
    assert_eq!(
        no_cm.caps().f16,
        f16,
        "`coopmat = false` must NOT touch plain f16"
    );
    drop(no_cm);

    // The baseline's own report says the device has the dot; without it the mask below cannot
    // be seen to clear anything.
    assert!(
        i8dot,
        "the device reports no packed int8 dot, so the mask below cannot be seen to clear it"
    );
    let no_i8 = build(&|c| c.kernels.vulkan.i8_dot = false);
    assert!(
        !no_i8.caps().i8_dot,
        "`i8_dot = false` must clear caps.i8_dot"
    );
    assert_eq!(no_i8.caps().f16, f16, "i8_dot must not perturb f16");
}

/// The `device.sg_pref` tuning parameter reaches `caps.sg_pref`, and a value the kernel set has
/// no builds for is still refused LOUDLY — the policy moved to the consumer (R5) but did not
/// vanish. `16` is only pinnable where the device's subgroup range admits it; on RADV wave32
/// the documented fallback to 32 applies, so assert the reachable outcome rather than the
/// request.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn tuned_sg_pref_drives_caps_sg_pref() {
    let build = |sg: Option<u32>| {
        let mut cfg = test_config();
        if let Some(sg) = sg {
            cfg.kernels
                .vulkan
                .tune
                .pin("device.sg_pref", &sg.to_string());
        }
        VulkanBackend::new_with(Arc::new(cfg))
    };
    let be32 = build(Some(32)).expect("sg_pref 32 is always pinnable");
    assert_eq!(be32.caps().sg_pref, 32);
    let (min, max) = (be32.caps().subgroup_min, be32.caps().subgroup_max);
    drop(be32);

    let be16 = build(Some(16)).expect("sg_pref 16 request");
    let want16 = min <= 16 && 16 <= max;
    assert_eq!(
        be16.caps().sg_pref,
        if want16 { 16 } else { 32 },
        "a 16 request is honored iff the range [{min}, {max}] can pin it, else it falls back"
    );
    drop(be16);

    let msg = match build(Some(17)) {
        Ok(_) => panic!("sg_pref 17 must be refused: no subgroup-17 kernel builds exist"),
        Err(e) => e.to_string(),
    };
    assert!(
        msg.contains("must be 16 or 32") && msg.contains("device.sg_pref"),
        "the loud rejection kept its wording: {msg}"
    );
}

/// `kernels.vulkan.push_desc = false` (`INFR_NO_PUSH_DESC`) forces the pooled-classic
/// descriptor path even where `VK_KHR_push_descriptor` exists — the loader must be absent, so
/// the extension is genuinely not enabled on the logical device (a faithful simulation, not a
/// flag flip). Skips itself on a device that has no push descriptors to drop.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn config_push_desc_forces_the_pooled_fallback() {
    let build = |on: bool| {
        let mut cfg = test_config();
        cfg.kernels.vulkan.push_desc = on;
        VulkanBackend::new_with(Arc::new(cfg)).expect("VulkanBackend::new_with")
    };
    let dflt = build(true);
    let available = dflt.shared.push_descriptor.is_some();
    drop(dflt);
    if !available {
        eprintln!("skip: this device does not expose VK_KHR_push_descriptor");
        return;
    }
    assert!(
        build(false).shared.push_descriptor.is_none(),
        "`push_desc = false` must drop the push-descriptor loader"
    );
}

/// `kernels.vulkan.no_vram_guard` (`INFR_NO_VRAM_GUARD`) — a SANCTIONED negative field.
/// Set, it turns the alloc-time budget check into a no-op; clear, an ask several times the
/// device's capacity is refused. Drives `check_vram_budget` directly, so it asserts the guard
/// itself and allocates nothing.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn config_no_vram_guard_disables_the_budget_check() {
    let build = |off: bool| {
        let mut cfg = test_config();
        cfg.kernels.vulkan.no_vram_guard = off;
        VulkanBackend::new_with(Arc::new(cfg)).expect("VulkanBackend::new_with")
    };
    let guarded = build(false);
    let huge = guarded.vram().total.saturating_mul(4);
    assert!(
        guarded.check_vram_budget(huge).is_err(),
        "the guard must refuse {huge} bytes on a device with {} total",
        guarded.vram().total
    );
    // The sub-MiB skip is unconditional and unchanged.
    assert!(guarded.check_vram_budget(1024).is_ok());
    drop(guarded);

    let unguarded = build(true);
    assert!(
        unguarded.check_vram_budget(huge).is_ok(),
        "`no_vram_guard = true` must make the check a no-op"
    );
}

/// `kernels.vulkan.vram_limit` as a snapshot sees it: below the device's figure it becomes the
/// total, the bytes in use stay what they were, and the free figure shrinks by what the limit
/// took (to nothing when the limit is below what is in use); a percentage is of the device's
/// figure; at or above that figure, `total`, `available` and `limited_from` are unchanged while
/// `configured_limit` records the resolved limit; unset leaves `configured_limit` as `None`.
/// Pure, so no GPU.
#[test]
fn vram_limit_caps_a_snapshot_and_never_raises_it() {
    const GIB: u64 = 1 << 30;
    let snap = VramInfo {
        total: 24 * GIB,
        available: 20 * GIB,
        live: true,
        uma: false,
        ..VramInfo::default()
    };
    let capped = |limit: SizeSpec| snap.capped(Some(limit));

    let six = capped(SizeSpec::Bytes(6 * GIB));
    assert_eq!(
        (
            six.total,
            six.available,
            six.limited_from,
            six.configured_limit
        ),
        (6 * GIB, 2 * GIB, Some(24 * GIB), Some(6 * GIB)),
        "the 4 GiB in use stay in use under the limit"
    );
    assert_eq!(six.device_total(), 24 * GIB);
    assert_eq!(
        six.alloc_room(),
        2 * GIB - VramInfo::default().guard_headroom
    );
    assert_eq!((six.live, six.uma), (snap.live, snap.uma));

    let half = capped(SizeSpec::Percent(0.5));
    assert_eq!(
        (
            half.total,
            half.available,
            half.limited_from,
            half.configured_limit,
            half.device_total()
        ),
        (12 * GIB, 8 * GIB, Some(24 * GIB), Some(12 * GIB), 24 * GIB)
    );

    let under_use = capped(SizeSpec::Bytes(3 * GIB));
    assert_eq!(
        (
            under_use.total,
            under_use.available,
            under_use.limited_from,
            under_use.configured_limit,
            under_use.device_total()
        ),
        (3 * GIB, 0, Some(24 * GIB), Some(3 * GIB), 24 * GIB)
    );

    let unset = snap.capped(None);
    assert_eq!(
        (
            unset.total,
            unset.available,
            unset.limited_from,
            unset.configured_limit,
            unset.device_total()
        ),
        (snap.total, snap.available, None, None, snap.total),
        "None must leave the snapshot unlimited"
    );

    for (spec, expected_configured) in [
        (SizeSpec::Bytes(24 * GIB), 24 * GIB),
        (SizeSpec::Bytes(64 * GIB), 64 * GIB),
        (SizeSpec::Percent(1.5), 36 * GIB),
    ] {
        let same = snap.capped(Some(spec));
        assert_eq!(
            (
                same.total,
                same.available,
                same.limited_from,
                same.configured_limit,
                same.device_total()
            ),
            (
                snap.total,
                snap.available,
                None,
                Some(expected_configured),
                snap.total
            ),
            "{spec:?} must not cap total/available but must record configured_limit"
        );
    }
}

/// All 8 `(overflow, unified_memory, live_budget)` combinations for [`kv_spill_armed`] and
/// [`kv_overflow_no_budget_warning`]: spill arms only when overflow is on for a discrete device
/// with a live budget, and the no-budget load warning fires only when overflow is on for a
/// discrete device without a live budget.
#[test]
fn kv_overflow_spill_and_no_budget_warning_cover_all_combinations() {
    let cases = [
        // (overflow, unified, live, expect_armed, expect_warn)
        (false, false, false, false, false),
        (false, false, true, false, false),
        (false, true, false, false, false),
        (false, true, true, false, false),
        (true, false, false, false, true),
        (true, false, true, true, false),
        (true, true, false, false, false),
        (true, true, true, false, false),
    ];
    for (overflow, unified, live, expect_armed, expect_warn) in cases {
        assert_eq!(
            kv_spill_armed(overflow, unified, live),
            expect_armed,
            "kv_spill_armed({overflow}, {unified}, {live})"
        );
        let warn = kv_overflow_no_budget_warning(overflow, true, unified, live);
        assert_eq!(
            warn.is_some(),
            expect_warn,
            "kv_overflow_no_budget_warning({overflow}, true, {unified}, {live})"
        );
        // The default is on, so a key the user never set warns nobody.
        assert!(
            kv_overflow_no_budget_warning(overflow, false, unified, live).is_none(),
            "an unset kv.overflow must not warn ({overflow}, {unified}, {live})"
        );
        if let Some(msg) = warn {
            assert!(msg.contains("kv.overflow"), "{msg}");
            assert!(msg.contains("VK_EXT_memory_budget"), "{msg}");
            assert!(!msg.contains('\n'), "warning must be a single line: {msg}");
        }
    }
}

/// A zero-byte limit is refused before any device work; every other spelling is accepted.
#[test]
fn a_zero_vram_limit_is_refused() {
    let err = check_vram_limit(Some(SizeSpec::Bytes(0))).expect_err("a 0-byte limit");
    assert!(err.to_string().contains("vram_limit is 0 bytes"), "{err}");
    for ok in [None, Some(SizeSpec::Bytes(1)), Some(SizeSpec::Percent(0.5))] {
        assert!(check_vram_limit(ok).is_ok(), "{ok:?}");
    }
}

/// `memory.staging_ring = auto` puts the weight-load ring in system memory only where the
/// driver lowers the small BAR heap's budget and the device has a type for it; `bar` and
/// `system` pin it whatever the device says.
#[test]
fn the_staging_ring_setting_resolves_to_a_placement() {
    use tuning::StagingRing::{Auto, Bar, System};
    use RingPlacement::{Bar as InBar, System as InSystem};
    // (setting, lowers_budget, has_system_type, placement)
    for (setting, doubled, has_type, want) in [
        (Auto, true, true, InSystem),
        (Auto, false, true, InBar),
        // No system type: auto keeps the ring that loads today.
        (Auto, true, false, InBar),
        (Auto, false, false, InBar),
        (Bar, true, true, InBar),
        (Bar, false, false, InBar),
        (System, false, true, InSystem),
        // Asked for: the load fails naming the setting, rather than a quiet BAR ring.
        (System, false, false, InSystem),
    ] {
        assert_eq!(
            resolve_ring_placement(setting, doubled, has_type),
            want,
            "{setting:?} doubled={doubled} has_type={has_type}"
        );
    }
}

/// The weight-load ring prices 0 in system memory, at either price, and what its geometry
/// takes of the BAR otherwise.
#[test]
fn a_system_ring_prices_nothing_and_a_bar_ring_its_geometry() {
    const MIB: u64 = 1 << 20;
    let cap = 246 * MIB;
    let bar = weight_ring_counted_bytes(RingPlacement::Bar, cap, false);
    assert_eq!(
        bar,
        staging_ring_vram_bytes_from(cap, RING_SLOTS as u64, RING_SLOT_BYTES as u64)
    );
    assert_eq!(bar, 4 * 32 * MIB);
    assert_eq!(
        weight_ring_counted_bytes(RingPlacement::System, cap, false),
        0
    );
    assert_eq!(
        weight_ring_counted_bytes(RingPlacement::System, u64::MAX, false),
        0
    );
    for doubled in [false, true] {
        assert_eq!(
            staging_ring_price_from(
                weight_ring_counted_bytes(RingPlacement::System, cap, false),
                doubled
            ),
            0
        );
    }
    // On unified memory the guard counts every heap, so a pinned system ring costs its whole
    // size there, as a BAR ring does.
    assert_eq!(
        weight_ring_counted_bytes(RingPlacement::System, u64::MAX, true),
        bar
    );
    assert_eq!(
        weight_ring_counted_bytes(RingPlacement::Bar, u64::MAX, true),
        bar
    );
    assert_eq!(staging_ring_price_from(bar, true), 2 * bar);
    assert_eq!(staging_ring_price_from(bar, false), bar);
}

/// The system ring type skips device-local types and heaps and prefers the uncached one.
#[test]
fn the_system_ring_type_is_host_memory_preferring_uncached() {
    use vk::MemoryPropertyFlags as F;
    let host = F::HOST_VISIBLE | F::HOST_COHERENT;
    let mut mp = vk::PhysicalDeviceMemoryProperties {
        memory_heap_count: 2,
        ..Default::default()
    };
    mp.memory_heaps[0].flags = vk::MemoryHeapFlags::DEVICE_LOCAL;
    let types = [
        (F::DEVICE_LOCAL | host, 0),
        (host | F::HOST_CACHED, 1),
        (host, 1),
    ];
    mp.memory_type_count = types.len() as u32;
    for (i, (flags, heap)) in types.iter().enumerate() {
        mp.memory_types[i].property_flags = *flags;
        mp.memory_types[i].heap_index = *heap;
    }
    assert_eq!(system_ring_type(&mp, !0), Some(2));
    assert_eq!(system_ring_type(&mp, 0b011), Some(1));
    assert_eq!(system_ring_type(&mp, 0b001), None);

    // The AMD-only coherent and uncached types need `deviceCoherentMemory`, which the backend
    // does not enable, and a type that is not DEVICE_LOCAL but sits in a device-local heap is
    // not system memory: none of them is taken, in either preference pass.
    let mut mp = vk::PhysicalDeviceMemoryProperties {
        memory_heap_count: 2,
        ..Default::default()
    };
    mp.memory_heaps[0].flags = vk::MemoryHeapFlags::DEVICE_LOCAL;
    let types = [
        (host, 0),
        (host | F::DEVICE_COHERENT_AMD, 1),
        (host | F::DEVICE_UNCACHED_AMD, 1),
        (host | F::HOST_CACHED | F::DEVICE_COHERENT_AMD, 1),
    ];
    mp.memory_type_count = types.len() as u32;
    for (i, (flags, heap)) in types.iter().enumerate() {
        mp.memory_types[i].property_flags = *flags;
        mp.memory_types[i].heap_index = *heap;
    }
    assert_eq!(system_ring_type(&mp, !0), None);
    mp.memory_types[3].property_flags = host | F::HOST_CACHED;
    assert_eq!(system_ring_type(&mp, !0), Some(3));
}

/// `memory.staging_ring = auto` keys on what the driver does to a small separate staging
/// heap's budget, read raw, and not on the ceilings the guard holds its readings at. The
/// MX550-like layout (a 246 MiB BAR heap beside the card's 2 GiB, its budget below its size)
/// resolves to system memory; the WDDM-ceiling-only case (a budget that is the heap's whole
/// size, which the 85% cap alone puts below it) and a ReBAR staging type in the card's own
/// heap resolve to the BAR.
#[test]
fn auto_moves_the_ring_only_where_the_driver_lowers_the_small_bar_budget() {
    use tuning::StagingRing::Auto;
    const MIB: u64 = 1 << 20;
    use vk::MemoryPropertyFlags as F;
    let bar = F::DEVICE_LOCAL | F::HOST_VISIBLE | F::HOST_COHERENT;
    let host = F::HOST_VISIBLE | F::HOST_COHERENT;
    // Heaps: 0 the card's, 1 system, 2 the BAR window; the staging type is in `staging_heap`.
    let layout = |staging_heap: u32| {
        let mut mp = vk::PhysicalDeviceMemoryProperties {
            memory_type_count: 2,
            memory_heap_count: 3,
            ..Default::default()
        };
        mp.memory_heaps[0].flags = vk::MemoryHeapFlags::DEVICE_LOCAL;
        mp.memory_heaps[0].size = 2048 * MIB;
        mp.memory_heaps[1].size = 16 << 30;
        mp.memory_heaps[2].flags = vk::MemoryHeapFlags::DEVICE_LOCAL;
        mp.memory_heaps[2].size = 246 * MIB;
        mp.memory_types[0] = vk::MemoryType {
            property_flags: bar,
            heap_index: staging_heap,
        };
        mp.memory_types[1] = vk::MemoryType {
            property_flags: host,
            heap_index: 1,
        };
        mp
    };
    let resolved =
        |mp: &vk::PhysicalDeviceMemoryProperties, reading: &[(u64, u64)], ceiling: Option<u64>| {
            let price_doubles = staging_heap_budget_below_size_from(mp, reading, |_| ceiling);
            resolve_ring_placement(
                Auto,
                price_doubles && staging_heap_lowers_budget_from(mp, reading),
                true,
            )
        };
    // Readings by heap: the card's, system, the BAR window's `(budget, usage)`.
    let idle = |bar_budget: u64| [(2000 * MIB, 0), (8 << 30, 0), (bar_budget, 0)];

    let mx550 = layout(2);
    assert_eq!(
        resolved(&mx550, &idle(246 * MIB - 12 * MIB), None),
        RingPlacement::System,
        "the MX550's driver lowers the BAR heap's budget"
    );
    // The WDDM cap binds every device-local heap below its size: the price doubles (the
    // existing rule), the driver's own budget is the whole heap, and the ring stays put.
    let wddm = 246 * MIB * 85 / 100;
    assert!(staging_heap_budget_below_size_from(
        &mx550,
        &idle(246 * MIB),
        |_| Some(wddm)
    ));
    assert_eq!(
        resolved(&mx550, &idle(246 * MIB), Some(wddm)),
        RingPlacement::Bar,
        "a ceiling alone does not move the ring"
    );
    // ReBAR: the staging type is in the card's own main VRAM heap, whose budget desktop usage
    // always puts below its size (under a ceiling or not): never a separate small BAR window,
    // so neither double-charged nor moved to system RAM.
    let rebar = layout(0);
    assert!(!staging_heap_budget_below_size_from(
        &rebar,
        &idle(246 * MIB),
        |_| Some(wddm)
    ));
    assert_eq!(
        resolved(&rebar, &idle(246 * MIB), Some(wddm)),
        RingPlacement::Bar
    );
    let mut low = idle(246 * MIB);
    low[0].0 = 1900 * MIB;
    assert!(!staging_heap_budget_below_size_from(&rebar, &low, |_| None));
    assert_eq!(resolved(&rebar, &low, None), RingPlacement::Bar);
    // No reading (no VK_EXT_memory_budget): nothing says the driver lowers it.
    assert_eq!(resolved(&mx550, &[], None), RingPlacement::Bar);
}

/// A device below Vulkan 1.1 is refused for its version, not for a feature it may have; from
/// 1.1 up the message names the feature.
#[test]
fn a_device_below_vulkan_1_1_is_refused_for_the_device_address_path() {
    let old = device_address_refusal("old gpu", vk::API_VERSION_1_0);
    assert!(old.contains("requires Vulkan 1.1 or later"), "{old}");
    assert!(old.contains("1.0.0") && old.contains("old gpu"), "{old}");
    let no_feature = device_address_refusal("new gpu", vk::API_VERSION_1_3);
    assert!(
        no_feature.contains("does not support bufferDeviceAddress"),
        "{no_feature}"
    );
    assert!(!no_feature.contains("requires Vulkan 1.1"), "{no_feature}");
    let boundary = device_address_refusal("gpu", vk::API_VERSION_1_1);
    assert!(
        boundary.contains("does not support bufferDeviceAddress"),
        "{boundary}"
    );
}
/// `staging_vram_cap_from` and `staging_vram_bytes_from` across UMA, ReBAR discrete,
/// non-ReBAR discrete (246 MiB BAR), and discrete devices without a host-visible device-local
/// memory type.
#[test]
fn staging_vram_cap_and_bytes_match_device_heaps() {
    const MIB: u64 = 1 << 20;
    const GIB: u64 = 1 << 30;
    let dev = vk::MemoryPropertyFlags::DEVICE_LOCAL;
    let host = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
    let bar = dev | host;

    // UMA counts every heap, so any staging allocation is charged against VRAM.
    let uma_cap = staging_vram_cap_from(true, &[(host, 16 * GIB)]);
    assert_eq!(uma_cap, u64::MAX);
    assert_eq!(staging_vram_bytes_from(uma_cap, 256 * MIB), 256 * MIB);
    assert_eq!(staging_vram_bytes_from(uma_cap, 2 * GIB), 2 * GIB);

    // ReBAR discrete card (e.g. 24 GiB BAR): large rings fit the BAR and count against VRAM.
    let rebar_types = [(dev, 24 * GIB), (host, 32 * GIB), (bar, 24 * GIB)];
    let rebar_cap = staging_vram_cap_from(false, &rebar_types);
    assert_eq!(rebar_cap, 24 * GIB);
    assert_eq!(staging_vram_bytes_from(rebar_cap, 256 * MIB), 256 * MIB);
    assert_eq!(staging_vram_bytes_from(rebar_cap, 2 * GIB), 2 * GIB);

    // Non-ReBAR discrete card (MX550: 246 MiB BAR): 128 MiB fits, 256 MiB spills to host RAM.
    let non_rebar_types = [
        (dev, 2 * GIB),
        (host, 16 * GIB),
        (bar, 246 * MIB),
        // A second BAR type later in the table must not override the first match.
        (bar | vk::MemoryPropertyFlags::HOST_CACHED, 16 * GIB),
    ];
    let bar_cap = staging_vram_cap_from(false, &non_rebar_types);
    assert_eq!(bar_cap, 246 * MIB);
    assert_eq!(staging_vram_bytes_from(bar_cap, 128 * MIB), 128 * MIB);
    assert_eq!(staging_vram_bytes_from(bar_cap, 246 * MIB), 246 * MIB);
    assert_eq!(staging_vram_bytes_from(bar_cap, 246 * MIB + 1), 0);
    assert_eq!(staging_vram_bytes_from(bar_cap, 256 * MIB), 0);

    // Discrete card with no DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT type: cap is 0.
    let no_bar_types = [
        (dev, 8 * GIB),
        (host, 32 * GIB),
        // DEVICE_LOCAL | HOST_VISIBLE without HOST_COHERENT does not match CpuToGpu.
        (dev | vk::MemoryPropertyFlags::HOST_VISIBLE, 256 * MIB),
    ];
    let no_bar_cap = staging_vram_cap_from(false, &no_bar_types);
    assert_eq!(no_bar_cap, 0);
    assert_eq!(staging_vram_bytes_from(no_bar_cap, 128 * MIB), 0);
    assert_eq!(staging_vram_bytes_from(no_bar_cap, 0), 0);

    // Per-slot weight-upload staging ring (`RING_SLOTS` × `RING_SLOT_BYTES` = 4 × 32 MiB):
    // sub-128 MiB BARs hold as many whole 32 MiB slots as fit.
    let (slots, slot) = (RING_SLOTS as u64, RING_SLOT_BYTES as u64);
    assert_eq!(
        staging_ring_vram_bytes_from(uma_cap, slots, slot),
        slots * slot
    );
    assert_eq!(
        staging_ring_vram_bytes_from(bar_cap, slots, slot),
        slots * slot
    );
    assert_eq!(
        staging_ring_vram_bytes_from(64 * MIB, slots, slot),
        64 * MIB
    );
    assert_eq!(
        staging_ring_vram_bytes_from(95 * MIB, slots, slot),
        64 * MIB
    );
    assert_eq!(staging_ring_vram_bytes_from(16 * MIB, slots, slot), 0);
    assert_eq!(staging_ring_vram_bytes_from(no_bar_cap, slots, slot), 0);

    // A BAR smaller than the ring's slot (the MX550's 246 MiB BAR against a 256 MiB pager
    // ring, here a 16 MiB heap against 32 MiB slots): the pool refuses the slot for the BAR
    // and places it in host RAM, so none of it is counted; a slot that fits is counted whole.
    assert_eq!(staging_vram_bytes_from(16 * MIB, 32 * MIB), 0);
    assert_eq!(staging_vram_bytes_from(48 * MIB, 32 * MIB), 32 * MIB);
    assert_eq!(staging_vram_bytes_from(32 * MIB, 32 * MIB), 32 * MIB);
}

/// On real hardware: `kernels.vulkan.vram_limit` reaches the figures every budget reads and the
/// guard that enforces them. A limit leaving the guard 1 GiB above what is in use refuses an
/// allocation of that size, with an error naming the device's own figure, where the same
/// device without the limit lets it through; a limit above the device's memory changes
/// nothing. Drives `check_vram_budget` and an `alloc` the guard refuses, so it commits nothing.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn config_vram_limit_caps_the_budget_and_the_guard() {
    const GIB: u64 = 1 << 30;
    let build = |limit: Option<SizeSpec>| {
        let mut cfg = test_config();
        cfg.kernels.vulkan.vram_limit = limit;
        VulkanBackend::new_with(Arc::new(cfg)).expect("VulkanBackend::new_with")
    };
    let free = build(None);
    let real = free.vram();
    assert_eq!(real.limited_from, None);
    // The limit applies to the driver's own reading. On a Windows discrete card `vram()` also counts
    // the space above the `memory.wddm_budget_pct` ceiling as used.
    let driver = free.driver_vram();
    let used = driver.total - driver.available;
    assert!(
        free.check_vram_budget(GIB).is_ok(),
        "the device must have 1 GiB to spare for this test: {real:?}"
    );
    drop(free);

    let limit = used + GIB;
    let limited = build(Some(SizeSpec::Bytes(limit)));
    let v = limited.vram();
    assert_eq!((v.total, v.limited_from), (limit, Some(real.total)));
    assert!(
        limited.alloc_room() < GIB,
        "the fit's ceiling under the limit: {}",
        limited.alloc_room()
    );
    let refused = limited
        .check_vram_budget(GIB)
        .expect_err("the guard must refuse what the limit forbids");
    assert!(
        refused.to_string().contains("limited from"),
        "the refusal must say the budget is limited: {refused}"
    );
    assert!(limited
        .alloc(GIB as usize, BufferUsage::Activations)
        .is_err());
    drop(limited);

    let above = build(Some(SizeSpec::Bytes(real.total.saturating_mul(2))));
    let v = above.vram();
    assert_eq!((v.total, v.limited_from), (real.total, None));
    assert!(above.check_vram_budget(GIB).is_ok());
}

/// `device.submit_dispatches` (`INFR_SUBMIT_DISPATCHES`) overrides the measured initial submit
/// cap, `0` meaning "never split"; unset keeps `initial_submit_dispatch_cap(integrated, slow)`.
/// A configured 0 is also a kill switch: a forward that would arm the splitter does not.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn config_submit_dispatches_zero_is_never_armed() {
    let mut cfg = test_config();
    cfg.device.submit_dispatches = Some(0);
    let be = VulkanBackend::new_with(Arc::new(cfg)).expect("VulkanBackend::new_with");
    be.observe_forward(3 * infr_core::SUBMIT_DANGER_NS, 750);
    assert_eq!(
        be.submit_dispatch_cap(),
        0,
        "INFR_SUBMIT_DISPATCHES=0 re-armed"
    );
}

/// A segment is cut by the splitter whenever its cap is reached, whatever the paged early
/// cadence says; the cadence only cuts below the cap, and either count at `0` is off.
#[test]
fn the_watchdog_cut_takes_precedence_over_early_submit() {
    assert_eq!(segment_cut(64, 64, 0, 0, 16), Some(SegmentCut::Watchdog));
    assert_eq!(segment_cut(64, 64, 0, 0, 64), Some(SegmentCut::Watchdog));
    assert_eq!(segment_cut(20, 64, 0, 0, 16), Some(SegmentCut::Early));
    assert_eq!(segment_cut(15, 64, 0, 0, 16), None);
    assert_eq!(segment_cut(20, 0, 0, 0, 16), Some(SegmentCut::Early));
    assert_eq!(segment_cut(20, 16, 0, 0, 0), Some(SegmentCut::Watchdog));
    assert_eq!(segment_cut(1_000_000, 0, 0, 0, 0), None);
}

/// The work cut: a segment of FEW dispatches whose estimated work reaches the budget is cut,
/// which the dispatch count alone (the rule before it) never did; the count cap still comes
/// first, the early cadence after, and a budget of `0` is off.
#[test]
fn the_work_cut_closes_a_heavy_segment_of_few_dispatches() {
    const MS: u64 = 1_000_000;
    assert_eq!(
        segment_cut(3, 128, 250 * MS, 250 * MS, 0),
        Some(SegmentCut::Work)
    );
    assert_eq!(segment_cut(3, 128, 249 * MS, 250 * MS, 0), None);
    assert_eq!(
        segment_cut(128, 128, 900 * MS, 250 * MS, 0),
        Some(SegmentCut::Watchdog)
    );
    assert_eq!(
        segment_cut(20, 0, 300 * MS, 250 * MS, 16),
        Some(SegmentCut::Work)
    );
    assert_eq!(segment_cut(20, 0, 300 * MS, 0, 16), Some(SegmentCut::Early));
    assert_eq!(segment_cut(3, 0, u64::MAX, 0, 0), None);
}

/// The arming rule over GPU-busy time: a never-split device arms only past the danger
/// threshold, a splitting device only tightens, and the kill switch wins over both.
#[test]
fn only_the_derived_slow_class_seed_spares_decode() {
    // The slow-class seed: prefill only.
    assert!(prefill_only_seed(None, true, false, true, 64));
    // A cap set by tuning (row, file, user) or `device.submit_dispatches` applies everywhere.
    assert!(!prefill_only_seed(None, false, false, true, 16));
    assert!(!prefill_only_seed(Some(64), true, false, true, 64));
    // Integrated devices, fast devices and a cap of 0 (no split) never take the exemption.
    assert!(!prefill_only_seed(None, true, true, true, 128));
    assert!(!prefill_only_seed(None, true, false, false, 64));
    assert!(!prefill_only_seed(None, true, false, true, 0));
}

#[test]
fn next_submit_cap_arms_only_on_long_gpu_forwards() {
    let danger = infr_core::SUBMIT_DANGER_NS;
    // A healthy discrete forward stays unsplit.
    assert_eq!(next_submit_cap(0, 40_000_000, 750, false), 0);
    // A forward that kept the GPU busy past the threshold arms, at the measured cap.
    let armed = next_submit_cap(0, 3 * danger, 750, false);
    assert_eq!(
        armed,
        infr_core::submit_cap_from_measurement(3 * danger, 750)
    );
    assert!(armed > 0 && armed < 750, "armed cap {armed}");
    // An armed device never loosens on a fast sample, and tightens on a slower one.
    assert_eq!(next_submit_cap(armed, 1_000_000, 750, false), armed);
    assert!(next_submit_cap(armed, 30 * danger, 750, false) < armed);
    // The kill switch.
    assert_eq!(next_submit_cap(0, 3 * danger, 750, true), 0);
}

/// The splitter judges a forward by its GPU time: host time inside the forward — what a paged
/// model's cold page-in is — must not arm it. One "forward" of two segments with a host sleep
/// past the danger threshold between them, judged through the same `ForwardClock` that
/// `execute_static` uses; the cap must be exactly what it was (0 on a discrete GPU, the seeded
/// integrated cap otherwise). Judged by wall time instead, this arms (discrete) or tightens to
/// the 16-dispatch floor (integrated).
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn host_time_in_a_forward_does_not_arm_the_splitter() {
    let be = VulkanBackend::new_with(Arc::new(test_config())).expect("VulkanBackend::new_with");
    let before = be.submit_dispatch_cap();
    let buf = be.alloc(1 << 20, BufferUsage::Activations).unwrap();
    let clock = be.forward_clock();
    let rec = be.recorder().unwrap();
    rec.zero(buf.as_ref(), 1 << 18);
    let seg = rec.finish_nowait().unwrap();
    std::thread::sleep(std::time::Duration::from_nanos(
        infr_core::SUBMIT_DANGER_NS + 200_000_000,
    ));
    seg.wait().unwrap();
    let rec = be.recorder().unwrap();
    rec.seed_barrier();
    rec.zero(buf.as_ref(), 1 << 18);
    rec.finish().unwrap();
    let busy = clock.busy_ns(&be);
    assert!(
        busy < infr_core::SUBMIT_DANGER_NS / 10,
        "judged {busy} ns for two tiny segments"
    );
    clock.observe(&be, 2);
    assert_eq!(
        be.submit_dispatch_cap(),
        before,
        "host time in the forward moved the submit cap"
    );
}

/// The segment clock measures GPU work: a forward of real dispatches reports a non-zero GPU
/// time no larger than its wall time (on a device whose queue writes timestamps — every device
/// this runs on; an untimed device would fall back to wall time, which this also bounds).
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn forward_clock_measures_gpu_time() {
    let be = VulkanBackend::new_with(Arc::new(test_config())).expect("VulkanBackend::new_with");
    let buf = be.alloc(64 << 20, BufferUsage::Activations).unwrap();
    let wall = std::time::Instant::now();
    let clock = be.forward_clock();
    let rec = be.recorder().unwrap();
    for _ in 0..8 {
        rec.zero(buf.as_ref(), 16 << 20);
    }
    rec.finish().unwrap();
    let busy = clock.busy_ns(&be);
    let wall_ns = wall.elapsed().as_nanos() as u64;
    assert!(busy > 0, "no GPU time measured");
    assert!(
        busy <= wall_ns,
        "GPU time {busy} ns exceeds wall {wall_ns} ns"
    );
}

/// `finish_timed` and `wait_timed` hand back the closing segment's GPU time on a queue that
/// writes timestamps (every device this runs on). The `None` arm (a queue family with no
/// timestamp bits) cannot be forced: `segment_ts_period` is fixed at device creation.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn finish_timed_returns_the_segments_gpu_time() {
    let be = VulkanBackend::new_with(Arc::new(test_config())).expect("VulkanBackend::new_with");
    assert!(
        be.shared.segment_ts_period.is_some(),
        "this device's queue writes no timestamps"
    );
    let buf = be.alloc(64 << 20, BufferUsage::Activations).unwrap();
    let wall = std::time::Instant::now();
    let rec = be.recorder().unwrap();
    for _ in 0..8 {
        rec.zero(buf.as_ref(), 16 << 20);
    }
    let ns = rec.finish_timed().unwrap();
    let wall_ns = wall.elapsed().as_nanos() as u64;
    assert!(
        ns.is_some_and(|t| t > 0 && t <= wall_ns),
        "finish_timed gave {ns:?} against {wall_ns} ns of wall time"
    );

    let wall = std::time::Instant::now();
    let rec = be.recorder().unwrap();
    rec.seed_barrier();
    for _ in 0..8 {
        rec.zero(buf.as_ref(), 16 << 20);
    }
    let ns = rec.finish_nowait().unwrap().wait_timed().unwrap();
    let wall_ns = wall.elapsed().as_nanos() as u64;
    assert!(
        ns.is_some_and(|t| t > 0 && t <= wall_ns),
        "wait_timed gave {ns:?} against {wall_ns} ns of wall time"
    );
}

#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn config_submit_dispatches_overrides_the_splitter_cap() {
    let build = |n: Option<usize>| {
        let mut cfg = test_config();
        cfg.device.submit_dispatches = n;
        VulkanBackend::new_with(Arc::new(cfg)).expect("VulkanBackend::new_with")
    };
    let dflt = build(None);
    let integrated = dflt.caps().integrated;
    assert_eq!(
        dflt.submit_dispatch_cap(),
        infr_core::initial_submit_dispatch_cap(integrated, dflt.shared.slow_device)
    );
    drop(dflt);
    assert_eq!(build(Some(7)).submit_dispatch_cap(), 7);
    assert_eq!(build(Some(0)).submit_dispatch_cap(), 0, "0 = no split");
}

/// Resident-BDA weight arena: sub-allocate three odd-sized weight buffers directly from
/// `bda_weight_alloc`, and verify:
///   * every sub-tensor reports `Some(device_addr)`,
///   * addresses are 256-byte aligned and strictly increasing within the (single, since the
///     three sizes together are far under `BDA_BLOCK_MIN`) block,
///   * distinct byte patterns uploaded to each round-trip intact — proving the `sub_offset`
///     plumbing on both `upload` (staged one-shot path, no weight-load scope open) and
///     `download`,
///   * a plain `Activations` alloc through the ordinary `Backend::alloc` path still reports
///     `device_addr() == None` — only `Weights` allocs route through `bda_weight_alloc`.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn resident_bda_weight_arena_roundtrip() {
    let Some(be) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
        return;
    };
    let sizes = [1000usize, 4096, 300_000];
    let mut addrs = Vec::new();
    let mut bufs = Vec::new();
    for (bi, &sz) in sizes.iter().enumerate() {
        let data: Vec<u8> = (0..sz)
            .map(|i| (i as u8).wrapping_add(bi as u8 * 53))
            .collect();
        let buf = be.bda_weight_alloc(sz).expect("bda_weight_alloc");
        let addr = buf
            .device_addr()
            .expect("resident-BDA sub-tensor must report Some(device_addr)");
        assert_eq!(
            addr % 256,
            0,
            "sub-tensor {bi} device_addr {addr:#x} is not 256-byte aligned"
        );
        if let Some(&prev) = addrs.last() {
            assert!(
                addr > prev,
                "sub-tensor {bi} device_addr {addr:#x} did not increase past the previous \
                 tensor's {prev:#x}"
            );
        }
        addrs.push(addr);

        be.upload(&buf, &data).expect("upload");
        let mut back = vec![0u8; sz];
        be.download(&buf, &mut back).expect("download");
        assert_eq!(
            back, data,
            "sub-tensor {bi} (size {sz}) round-trip mismatch"
        );
        bufs.push(buf);
    }
    // All three coexist in distinct byte ranges of the same block — re-check the first after
    // the later uploads landed, proving they didn't overlap/clobber it.
    let mut back0 = vec![0u8; sizes[0]];
    be.download(&bufs[0], &mut back0).expect("re-download");
    assert_eq!(
        back0[1], 1u8,
        "first sub-tensor corrupted by later resident-BDA allocs"
    );

    // A plain Activations alloc is unaffected by any of this — never routed through
    // `bda_weight_alloc`, so it must report no device address.
    let act = be
        .alloc(64, BufferUsage::Activations)
        .expect("Activations alloc");
    assert!(
        act.device_addr().is_none(),
        "an ordinary Activations buffer must not report a device_addr"
    );
}

/// The rounding an estimate needs to cover a measured commitment, on the figures RADV gave on
/// the integrated GPU here (each dedicated allocation rounded up to a 4 KiB page) and on a
/// driver that would round a large allocation to a 2 MiB page.
#[test]
fn rounding_covers_what_was_committed() {
    const PAGE: u64 = 4096;
    const LARGE_PAGE: u64 = 2 << 20;
    // Already covered by the alignment: no page rounding measured.
    assert_eq!(rounding_that_covers(PAGE, 16, PAGE), 16);
    // A 4-byte buffer committing a page needs the page.
    assert_eq!(rounding_that_covers(4, 16, PAGE), PAGE);
    // One word past 2 MiB committing a page more: a page.
    assert_eq!(
        rounding_that_covers(LARGE_PAGE + 4, 16, LARGE_PAGE + PAGE),
        PAGE
    );
    // The same buffer committing two large pages: a large page.
    assert_eq!(
        rounding_that_covers(LARGE_PAGE + 4, 16, 2 * LARGE_PAGE),
        LARGE_PAGE
    );
    // A floor that is not a power of two is raised to one.
    assert_eq!(rounding_that_covers(4, 12, 4), 16);
}

/// How a fake driver's `heapBudget` answers ([`FakeHeap`]).
#[derive(Clone, Copy, PartialEq)]
enum BudgetShape {
    /// What the other processes leave of the heap: an allocation of this process's lowers
    /// the free figure the moment it is made, as RADV and the discrete drivers do.
    Honest,
    /// Mesa ANV on a unified-memory iGPU, as measured on the RPL-U: the budget is the usage
    /// plus nine tenths of the host's available memory, which an allocation lowers only once
    /// its pages are written.
    Anv,
}

/// One heap of a fake driver answering `VK_EXT_memory_budget`.
struct FakeHeap {
    shape: BudgetShape,
    size: u64,
    /// What everything outside this process holds.
    others: std::cell::Cell<u64>,
    /// What this process has allocated.
    usage: std::cell::Cell<u64>,
    /// What of `usage` has had its pages written.
    written: std::cell::Cell<u64>,
    /// Whether an allocation succeeds.
    allocates: bool,
}

impl FakeHeap {
    fn new(shape: BudgetShape, size: u64, others: u64) -> Self {
        FakeHeap {
            shape,
            size,
            others: others.into(),
            usage: 0.into(),
            written: 0.into(),
            allocates: true,
        }
    }

    fn reading(&self) -> Vec<(u64, u64)> {
        let usage = self.usage.get();
        let budget = match self.shape {
            BudgetShape::Honest => self.size - self.others.get(),
            BudgetShape::Anv => {
                usage + (self.size - self.others.get() - self.written.get()) / 10 * 9
            }
        };
        vec![(budget, usage)]
    }

    fn alloc(&self, bytes: u64) {
        self.usage.set(self.usage.get() + bytes);
    }

    fn free(&self, bytes: u64) {
        self.usage.set(self.usage.get() - bytes);
        self.written.set(self.written.get().min(self.usage.get()));
    }

    /// [`budget_ceiling`] probed on this heap.
    fn ceiling(&self) -> Option<Vec<u64>> {
        budget_ceiling(
            0,
            || self.reading(),
            || {
                self.allocates.then(|| self.alloc(BUDGET_PROBE_BYTES))?;
                Some(BUDGET_PROBE_BYTES)
            },
            |bytes| self.free(bytes),
        )
    }

    /// The heap's free figure as `vram_info` reads it under `ceiling`.
    fn room(&self, ceiling: &Option<Vec<u64>>) -> u64 {
        let (budget, usage) = self.reading()[0];
        heap_free(budget, usage, self.size, ceiling.as_ref().map(|c| c[0]))
    }

    /// The free figure as it was read before any ceiling existed: budget less usage, at most
    /// the heap.
    fn unheld_room(&self) -> u64 {
        let (budget, usage) = self.reading()[0];
        budget.saturating_sub(usage).min(self.size)
    }
}

/// A driver whose free figure drops with this process's allocations gets no ceiling, so every
/// reading is what it was before the ceiling existed: after allocations, after their pages
/// are written, after other processes take memory and after they free it (where the room
/// grows again).
#[test]
fn an_honest_budget_reading_is_used_as_it_is() {
    const GIB: u64 = 1 << 30;
    let heap = FakeHeap::new(BudgetShape::Honest, 24 * GIB, 2 * GIB);
    let ceiling = heap.ceiling();
    assert_eq!(ceiling, None, "an honest reading gets no ceiling");
    let same = |when: &str| {
        assert_eq!(heap.room(&ceiling), heap.unheld_room(), "{when}");
    };
    same("at open");
    assert_eq!(heap.room(&ceiling), 22 * GIB);
    heap.alloc(5 * GIB);
    same("after an allocation");
    assert_eq!(heap.room(&ceiling), 17 * GIB);
    heap.written.set(5 * GIB);
    same("once it is written");
    heap.others.set(6 * GIB);
    same("after another process took memory");
    heap.others.set(GIB);
    same("after other processes freed memory");
    assert_eq!(heap.room(&ceiling), 18 * GIB, "the room grows back");
    heap.free(5 * GIB);
    same("after the free");
}

/// A driver shaped like ANV gets the budget read at open as its ceiling, and the free figure
/// drops by what the process allocates from the moment it allocates — where the reading alone
/// does not move until the pages are written. Once they are and the host takes more, the live
/// figure, now the lower, is what counts; a free gives the room back as soon as the usage
/// drops; and memory the host frees later never raises the room above the budget at open.
#[test]
fn a_budget_that_grows_with_the_usage_is_held_at_open() {
    const GIB: u64 = 1 << 30;
    let heap = FakeHeap::new(BudgetShape::Anv, 16 * GIB, 6 * GIB);
    let ceiling = heap.ceiling();
    assert_eq!(
        ceiling,
        Some(vec![9 * GIB]),
        "nine tenths of the 10 GiB available"
    );
    let open = heap.room(&ceiling);
    assert_eq!(open, 9 * GIB);
    heap.alloc(2 * GIB);
    assert_eq!(
        heap.unheld_room(),
        open,
        "the reading alone does not see an unwritten allocation"
    );
    assert_eq!(heap.room(&ceiling), open - 2 * GIB, "held, it does");
    heap.alloc(8 * GIB);
    assert_eq!(heap.room(&ceiling), 0, "no room past the budget at open");
    assert_eq!(
        heap.unheld_room(),
        open,
        "where the reading alone has it all"
    );
    heap.free(8 * GIB);
    heap.written.set(2 * GIB);
    heap.others.set(9 * GIB);
    let live = heap.unheld_room();
    assert!(
        live < open - 2 * GIB,
        "the written pages and the host's own use lower the live figure"
    );
    assert_eq!(heap.room(&ceiling), live, "the lower of the two counts");
    heap.others.set(6 * GIB);
    heap.free(2 * GIB);
    assert_eq!(heap.room(&ceiling), open, "a free gives the room back");
    heap.others.set(2 * GIB);
    assert_eq!(
        heap.room(&ceiling),
        open,
        "memory the host frees later does not raise the room past the budget at open"
    );
    assert!(heap.unheld_room() > open);
}

/// A device that refuses the probe's allocation cannot say whether its reading counts
/// allocations. ANV does not back unwritten pages, so a refusal points at an honest driver on
/// a full device: the reading is used as it is, with no ceiling.
#[test]
fn a_refused_probe_sets_no_ceiling() {
    const GIB: u64 = 1 << 30;
    for shape in [BudgetShape::Honest, BudgetShape::Anv] {
        let mut heap = FakeHeap::new(shape, 24 * GIB, 2 * GIB);
        heap.allocates = false;
        assert_eq!(heap.ceiling(), None);
        assert_eq!(heap.usage.get(), 0, "nothing left allocated");
    }
}

/// With less free than the probe can show a drop against ([`BUDGET_PROBE_MIN_FREE`]), the free
/// figure stops at zero, so an honest driver would show a drop under the threshold: the probe
/// does not measure, allocates nothing, and sets no ceiling.
#[test]
fn too_little_free_to_probe_sets_no_ceiling() {
    const MIB: u64 = 1 << 20;
    let heap = FakeHeap::new(BudgetShape::Honest, 8192 * MIB, 8192 * MIB - 20 * MIB);
    assert!(heap.room(&None) < BUDGET_PROBE_THRESHOLD);
    assert_eq!(heap.ceiling(), None);
    assert_eq!(heap.usage.get(), 0, "nothing left allocated");
}

/// [`budget_ceiling`] on an ANV-shaped heap whose free figure is `free` and never moves with
/// an allocation, with how many allocations the probe made.
fn anv_ceiling_at(free: u64) -> (Option<Vec<u64>>, u64) {
    let usage = std::cell::Cell::new(0u64);
    let allocations = std::cell::Cell::new(0u64);
    let ceiling = budget_ceiling(
        0,
        || vec![(usage.get() + free, usage.get())],
        || {
            allocations.set(allocations.get() + 1);
            usage.set(usage.get() + BUDGET_PROBE_BYTES);
            Some(())
        },
        |()| usage.set(usage.get() - BUDGET_PROBE_BYTES),
    );
    (ceiling, allocations.get())
}

/// The skip's boundary, on a driver whose free figure never drops (so only the skip can say
/// `None`): one byte under [`BUDGET_PROBE_MIN_FREE`] the probe allocates nothing and sets no
/// ceiling; at exactly it the probe runs and sets the ceiling.
#[test]
fn the_probe_skip_starts_below_its_minimum_free() {
    assert_eq!(anv_ceiling_at(BUDGET_PROBE_MIN_FREE - 1), (None, 0));
    assert_eq!(
        anv_ceiling_at(BUDGET_PROBE_MIN_FREE),
        (
            Some(vec![BUDGET_PROBE_MIN_FREE]),
            BUDGET_PROBE_ROUNDS as u64
        )
    );
}

/// Only the heap the probe allocates into is measured. A discrete card with its device-local
/// heap nearly full beside a free host heap: the sum of the two has room for the probe, but
/// the probe's heap does not, so an honest driver's drop would stop at the little left there.
/// No measurement, no ceiling.
#[test]
fn a_full_probe_heap_beside_a_free_one_sets_no_ceiling() {
    const MIB: u64 = 1 << 20;
    const GIB: u64 = 1 << 30;
    let vram_usage = std::cell::Cell::new(0u64);
    // Honest: the device-local heap's budget is fixed at 10 MiB above what the process held.
    let read = || vec![(10 * MIB, vram_usage.get()), (16 * GIB, 0)];
    let ceiling = budget_ceiling(
        0,
        read,
        || {
            vram_usage.set(vram_usage.get() + BUDGET_PROBE_BYTES);
            Some(())
        },
        |()| vram_usage.set(vram_usage.get() - BUDGET_PROBE_BYTES),
    );
    assert_eq!(ceiling, None);
    assert_eq!(vram_usage.get(), 0);
}

/// The probe leaves nothing allocated, and a drop of exactly [`BUDGET_PROBE_THRESHOLD`] still
/// counts as tracking.
#[test]
fn the_budget_probe_frees_what_it_takes() {
    const GIB: u64 = 1 << 30;
    let heap = FakeHeap::new(BudgetShape::Anv, 16 * GIB, 6 * GIB);
    heap.ceiling();
    assert_eq!(heap.usage.get(), 0);
    let half = std::cell::Cell::new(0u64);
    let ceiling = budget_ceiling(
        0,
        || vec![(10 * GIB, half.get())],
        || {
            half.set(BUDGET_PROBE_THRESHOLD);
            Some(())
        },
        |()| half.set(0),
    );
    assert_eq!(ceiling, None);
}

/// The budget probe runs on Mesa ANV with unified memory only: not on another driver, not
/// without unified memory, and not where the driver id was never reported.
#[test]
fn the_budget_probe_runs_on_anv_with_unified_memory_only() {
    let probe = |driver_id, driver_id_reported| crate::caps::DeviceProbe {
        driver_id,
        driver_id_reported,
        ..Default::default()
    };
    let anv = probe(vk::DriverId::INTEL_OPEN_SOURCE_MESA, true);
    assert!(budget_probe_applies(&anv, true));
    assert!(!budget_probe_applies(&anv, false));
    assert!(!budget_probe_applies(
        &probe(vk::DriverId::INTEL_OPEN_SOURCE_MESA, false),
        true
    ));
    for other in [
        vk::DriverId::AMD_PROPRIETARY,
        vk::DriverId::MESA_RADV,
        vk::DriverId::INTEL_PROPRIETARY_WINDOWS,
        vk::DriverId::NVIDIA_PROPRIETARY,
    ] {
        assert!(!budget_probe_applies(&probe(other, true), true));
    }
}

/// Which ceiling a device gets follows `memory.wddm_budget_pct`: the WDDM cap on a Windows
/// discrete device with a memory budget (every driver), none at 100, none off Windows, on
/// unified memory or without a budget; the ANV probe still comes first. At 90 a 24 GiB heap
/// is capped at 90% and a host heap is left alone.
#[test]
fn the_wddm_ceiling_follows_memory_wddm_budget_pct() {
    let probe = |driver_id| crate::caps::DeviceProbe {
        driver_id,
        driver_id_reported: true,
        ..Default::default()
    };
    let amd = probe(vk::DriverId::AMD_PROPRIETARY);
    let anv = probe(vk::DriverId::INTEL_OPEN_SOURCE_MESA);
    for driver in [
        vk::DriverId::AMD_PROPRIETARY,
        vk::DriverId::NVIDIA_PROPRIETARY,
        vk::DriverId::INTEL_PROPRIETARY_WINDOWS,
    ] {
        assert_eq!(
            ceiling_kind(true, &probe(driver), false, true, 85),
            CeilingKind::Wddm(85),
            "{driver:?}"
        );
    }
    assert_eq!(
        ceiling_kind(true, &amd, false, true, 90),
        CeilingKind::Wddm(90)
    );
    assert_eq!(
        ceiling_kind(true, &amd, false, true, 100),
        CeilingKind::None
    );
    assert_eq!(
        ceiling_kind(false, &amd, false, true, 85),
        CeilingKind::None
    );
    assert_eq!(ceiling_kind(true, &amd, true, true, 85), CeilingKind::None);
    assert_eq!(
        ceiling_kind(true, &amd, false, false, 85),
        CeilingKind::None
    );
    assert_eq!(
        ceiling_kind(false, &anv, true, true, 85),
        CeilingKind::AnvProbe
    );
    assert_eq!(
        ceiling_kind(true, &anv, true, true, 100),
        CeilingKind::AnvProbe
    );

    let vram_24g: u64 = 24 << 30;
    let host_64g: u64 = 64 << 30;
    assert_eq!(
        wddm_discrete_heap_ceilings(&[(host_64g, false), (vram_24g, true)], 90),
        vec![u64::MAX, (vram_24g as u128 * 90 / 100) as u64]
    );
    // A size that `size * pct` does not divide by 100 truncates: 1_000_000_007 * 90 / 100 is
    // 900_000_006.3.
    assert_eq!(
        wddm_discrete_heap_ceilings(&[(1_000_000_007, true)], 90),
        vec![900_000_006]
    );
}

/// `wait_for_reclaim` returns immediately with zero sleeps when availability rises right away,
/// polls until at least 15/16 of the freed bytes appear when kernel BO reclaim is delayed (not
/// exiting early at 3/4, which leaves 1 of 4 ring slots unreclaimed), is a no-op for zero freed
/// bytes, and stops at `RECLAIM_POLL_MAX_STEPS` without hanging if the memory never returns.
#[test]
fn wait_for_reclaim_handles_immediate_delayed_zero_and_timeout() {
    let before: u64 = 1000 << 20;
    let ring: u64 = 128 << 20;
    let three_quarters: u64 = ring * 3 / 4; // 96 MiB (3 of 4 slots)
    let target: u64 = ring * 15 / 16; // 120 MiB

    // 1. Immediate reclaim: 0 sleeps, 1 read.
    let (mut reads, mut sleeps) = (0usize, 0usize);
    wait_for_reclaim(
        before,
        ring,
        || {
            reads += 1;
            before + ring
        },
        |_| sleeps += 1,
    );
    assert_eq!((reads, sleeps), (1, 0), "immediate reclaim must not sleep");

    // 2. Delayed reclaim: does not exit early at 3/4 (96 MiB), stops as soon as delta >= 15/16.
    let sequence = [
        before,                  // +0 ms: dip still hides freed bytes
        before + three_quarters, // +2 ms: 3 of 4 slots (96 MiB) -> must keep polling
        before + target - 1,     // +4 ms: still 1 byte short of 15/16
        before + target,         // +6 ms: hits 15/16 threshold (120 MiB) -> stop
        before + ring,           // must not be read
    ];
    let (mut idx, mut slept) = (0usize, Vec::new());
    wait_for_reclaim(
        before,
        ring,
        || {
            let v = sequence[idx];
            idx += 1;
            v
        },
        |d| slept.push(d),
    );
    assert_eq!(idx, 4, "must stop on the first reading >= 15/16");
    assert_eq!(slept, vec![RECLAIM_POLL_INTERVAL; 3]);

    // 3. Zero counted bytes: no reads, no sleeps.
    let (mut reads, mut sleeps) = (0usize, 0usize);
    wait_for_reclaim(
        before,
        0,
        || {
            reads += 1;
            before
        },
        |_| sleeps += 1,
    );
    assert_eq!((reads, sleeps), (0, 0), "zero bytes is a no-op");

    // 4. Timeout cap: stops at RECLAIM_POLL_MAX_STEPS sleeps without hanging.
    let (mut reads, mut sleeps) = (0usize, 0usize);
    wait_for_reclaim(
        before,
        ring,
        || {
            reads += 1;
            before
        },
        |_| sleeps += 1,
    );
    assert_eq!(sleeps, RECLAIM_POLL_MAX_STEPS);
    assert_eq!(reads, RECLAIM_POLL_MAX_STEPS + 1);
}

/// Windows WDDM discrete heap ceilings cap device-local heaps at the given percentage (85, the
/// default, here) of their physical size, leave host heaps uncapped at `u64::MAX`, and
/// compose with `heap_free` so both a lower live budget and the 85% ceiling are honored.
#[test]
fn wddm_discrete_heap_ceilings_cap_device_local_heaps_at_the_given_percent() {
    let vram_24g: u64 = 24 << 30;
    let host_64g: u64 = 64 << 30;
    let ceilings = wddm_discrete_heap_ceilings(&[(host_64g, false), (vram_24g, true)], 85);
    let expected_cap = (vram_24g as u128 * 17 / 20) as u64;
    assert_eq!(ceilings, vec![u64::MAX, expected_cap]);

    // Idle WDDM reading (~97% budget, 0.5 GiB usage) is held at the 85% ceiling.
    let idle_budget = (vram_24g as u128 * 97 / 100) as u64;
    let idle_usage = 512 << 20;
    assert_eq!(
        heap_free(idle_budget, idle_usage, vram_24g, Some(ceilings[1])),
        expected_cap - idle_usage,
        "idle 97% WDDM budget must be capped at 85%"
    );

    // A live budget that has already contracted below 85% (e.g. another app holding VRAM) is
    // still honored verbatim.
    let low_budget = (vram_24g as u128 * 75 / 100) as u64;
    let usage = 16 << 30;
    assert_eq!(
        heap_free(low_budget, usage, vram_24g, Some(ceilings[1])),
        low_budget - usage,
        "a live budget below the 85% ceiling must win over the ceiling"
    );

    // Host heap ceiling is `u64::MAX`, so its live budget is passed through untouched.
    let host_budget = 40 << 30;
    let host_usage = 8 << 30;
    assert_eq!(
        heap_free(host_budget, host_usage, host_64g, Some(ceilings[0])),
        host_budget - host_usage,
        "host heaps stay uncapped"
    );

    // Composing `WddmPhysical` with `INFR_VRAM_LIMIT` (`VramInfo::capped`):
    // - A small limit (4 GiB on a 24 GiB card with 0.5 GiB used and 24 GiB idle budget) sees
    //   real driver usage (~3.5 GiB available), NOT 0 from subtracting the 15% WDDM headroom.
    // - A large limit (22 GiB) is still clamped to the 85% WDDM physical ceiling (~19.9 GiB).
    let wddm = BudgetCeiling::WddmPhysical(ceilings);
    let heaps_idle = [
        HeapSnapshot {
            size: host_64g,
            device_local: false,
            reading: Some((host_budget, host_usage)),
        },
        HeapSnapshot {
            size: vram_24g,
            device_local: true,
            reading: Some((vram_24g, idle_usage)),
        },
    ];
    let small = vram_info_from(
        &heaps_idle,
        true,
        false,
        true,
        Some(&wddm),
        Some(SizeSpec::Bytes(4 << 30)),
    );
    assert_eq!(
        small.available,
        (4 << 30) - idle_usage,
        "a 4 GiB vram_limit on a 24 GiB WDDM card must leave ~3.5 GiB, not 0"
    );
    let large = vram_info_from(
        &heaps_idle,
        true,
        false,
        true,
        Some(&wddm),
        Some(SizeSpec::Bytes(22 << 30)),
    );
    assert_eq!(
        large.available,
        expected_cap - idle_usage,
        "a 22 GiB vram_limit on a 24 GiB WDDM card must still be capped at the 85% WDDM ceiling"
    );
}

/// The hard allocation guard and the VRAM-first KV placement decide against ONE budget. Every
/// shape of reading the backend can take — a live driver figure, no live budget (its own
/// tally), ANV's budget that grows with unwritten allocations, WDDM's idle `heapBudget` below
/// the heap — with a non-default `memory.guard_headroom_mib`, yields a guard budget whose
/// room is exactly the snapshot's [`VramInfo::alloc_room`], and [`kv_stays_in_vram`] admits a
/// buffer one byte on either side of the boundary its own granularity leaves. Breaking either
/// side's use of the headroom (or letting one subtract a constant of its own) flips a case
/// here.
#[test]
fn the_guard_and_the_kv_placement_read_one_budget() {
    const GIB: u64 = 1 << 30;
    const HEADROOM: u64 = 40 << 20;
    let snap = |total: u64, available: u64, live: bool| VramInfo {
        total,
        available,
        live,
        uma: false,
        guard_headroom: HEADROOM,
        ..VramInfo::default()
    };
    let cases = [
        // A live driver budget (the RX 7900 XTX under RADV): `available` is the free figure.
        ("live", snap(24 * GIB, 20 * GIB, true)),
        // No VK_EXT_memory_budget: `available` is the whole heap and the guard counts this
        // backend's own tally as used.
        ("no-live", snap(2 * GIB, 2 * GIB, false)),
        // Mesa ANV on unified memory: the reported budget grows with unwritten allocations,
        // so its free figure is above the physical one and is still what the ceiling is cut
        // from.
        ("anv", snap(21 * GIB, 17 * GIB, true)),
        // A Windows discrete card: `heapBudget` starts near 97% of the heap.
        (
            "wddm",
            snap(24 * GIB, ((24 * GIB) as u128 * 97 / 100) as u64, true),
        ),
    ];
    let placed = SpillTally::default();
    for (name, v) in cases {
        // This backend's own tally, where it has no live budget; below the ceiling so the
        // room stays positive.
        let tracked = GIB;
        let (_, used, budget) = VulkanBackend::budget_snapshot_of(v, tracked);
        assert_eq!(
            v.alloc_room(),
            v.available - HEADROOM,
            "{name}: the ceiling the fit and the placement size against"
        );
        // The room the guard leaves for a new allocation. A live `used` is measured from the
        // same free figure `alloc_room` cuts the headroom from, so it cancels; without a live
        // budget `used` is this backend's tally, which comes off the ceiling.
        let room = budget - used;
        let expect = if v.live {
            v.alloc_room()
        } else {
            v.alloc_room() - tracked
        };
        assert_eq!(room, expect, "{name}: the guard's room is the ceiling's");
        assert_eq!(
            used,
            if v.live {
                v.total - v.available
            } else {
                tracked
            }
        );
        // `kv_stays_in_vram` is the same `pool::fits_budget` over the same figures: a buffer
        // that leaves the reserve and its own size free is placed, one byte larger is not, and
        // every buffer it places is one the guard admits.
        assert!(
            kv_stays_in_vram(used, budget, 0, room / 2, &placed, None, 0),
            "{name}: a buffer leaving room for another of its size must be placed"
        );
        assert!(
            !kv_stays_in_vram(used, budget, 0, room / 2 + 1, &placed, None, 0),
            "{name}: one byte past that must not be placed"
        );
        for want in [0, room / 4, room / 2] {
            assert!(
                pool::admits(pool::Commit::Own(want), || (used, budget)),
                "{name}: the guard must admit every buffer the placement takes"
            );
        }
        assert!(!pool::admits(pool::Commit::Own(room + 1), || (
            used, budget
        )));
    }
}

/// A snapshot's held activation buffers are room `available` reports and the guard does not
/// have: [`VramInfo::alloc_room`] leaves them out, so a plan that sizes against it is one
/// `pool::admits` takes. Pricing the plan against the free figure, as the seam did while it
/// counted held activations as room, prices one the guard refuses — the MX550 failure this
/// pins.
#[test]
fn held_activations_are_not_room_a_plan_may_count() {
    const GIB: u64 = 1 << 30;
    const HEADROOM: u64 = 40 << 20;
    const HELD: u64 = 64 << 20;
    let driver_free = GIB;
    // The free figure `vram()` reports: the driver's free bytes plus what the recycler holds.
    let v = VramInfo {
        total: 2 * GIB,
        available: driver_free + HELD,
        live: true,
        held: HELD,
        guard_headroom: HEADROOM,
        ..VramInfo::default()
    };
    // The guard's own figures: the live used excludes nothing (held buffers are allocated),
    // and its budget is the driver's free figure less the headroom.
    let used = v.total - driver_free;
    let budget = used + (driver_free - HEADROOM);
    assert_eq!(
        v.alloc_room(),
        driver_free - HEADROOM,
        "the ceiling is the driver's free figure minus the headroom, without the held bytes"
    );
    assert_eq!(
        v.alloc_room(),
        v.available - HELD - HEADROOM,
        "…which is the free figure less the held activations and the headroom"
    );
    assert!(
        pool::admits(pool::Commit::Own(v.alloc_room()), || (used, budget)),
        "a plan filling the ceiling is one the guard admits"
    );
    assert!(
        !pool::admits(pool::Commit::Own(v.alloc_room() + 1), || (used, budget)),
        "one byte past it is refused"
    );
    let counting_held = v.available - HEADROOM;
    assert!(
        counting_held > v.alloc_room(),
        "a plan counting the held activations as room prices past the ceiling: \
         {counting_held} vs {}",
        v.alloc_room()
    );
    assert!(
        !pool::admits(pool::Commit::Own(counting_held), || (used, budget)),
        "…and the guard refuses it, which is the failure this pins"
    );
}

/// The upload ring is priced at what the guard charges for it: its own bytes where the driver
/// reports the staging heap's budget as the whole heap, twice them where it reports the budget
/// below the heap's size and lowers it by what is allocated there (measured on the MX550,
/// driver 620.85.02).
#[test]
fn the_upload_ring_is_priced_at_what_the_guard_charges_for_it() {
    let counted =
        staging_ring_vram_bytes_from(256 << 20, RING_SLOTS as u64, RING_SLOT_BYTES as u64);
    assert_eq!(counted, 4 * 32 * (1 << 20));
    assert_eq!(
        staging_ring_price_from(counted, false),
        counted,
        "a budget at the heap's size charges the ring its bytes"
    );
    assert_eq!(
        staging_ring_price_from(counted, true),
        2 * counted,
        "a budget below the heap's size, lowered by what is allocated, charges twice"
    );
    assert_eq!(
        staging_ring_price_from(0, true),
        0,
        "no counted ring costs nothing"
    );
    assert_eq!(
        staging_ring_price_from(u64::MAX, true),
        u64::MAX,
        "saturates, never wraps"
    );
}

/// The price follows the budget the guard reads — `min(heapBudget, ceiling)` — and not the
/// driver's raw `heapBudget`: a heap whose reported budget is its whole size still prices a
/// ring at twice its bytes where the ceiling binds below the size (the Windows WDDM cap), and
/// at its bytes once where nothing is clamped. Each arm is a synthetic (memory properties,
/// reading) pair.
#[test]
fn the_staging_ring_price_follows_the_budget_the_guard_reads() {
    const MIB: u64 = 1 << 20;
    use vk::MemoryPropertyFlags as F;
    let bar = F::DEVICE_LOCAL | F::HOST_VISIBLE | F::HOST_COHERENT;
    let heap = 246 * MIB;
    let mut mp = vk::PhysicalDeviceMemoryProperties {
        memory_type_count: 2,
        memory_heap_count: 3,
        ..Default::default()
    };
    // Heap 0: separate small BAR window; heap 1: system RAM; heap 2: main device VRAM.
    mp.memory_heaps[0].flags = vk::MemoryHeapFlags::DEVICE_LOCAL;
    mp.memory_heaps[0].size = heap;
    mp.memory_heaps[1].size = 16 << 30;
    mp.memory_heaps[2].flags = vk::MemoryHeapFlags::DEVICE_LOCAL;
    mp.memory_heaps[2].size = 2048 * MIB;
    mp.memory_types[0] = vk::MemoryType {
        property_flags: bar,
        heap_index: 0,
    };
    mp.memory_types[1] = vk::MemoryType {
        property_flags: F::HOST_VISIBLE | F::HOST_COHERENT,
        heap_index: 1,
    };
    let counted = 128 * MIB;
    let price = |reading: &[(u64, u64)], ceiling: Option<u64>| {
        staging_ring_price_from(
            counted,
            staging_heap_budget_below_size_from(&mp, reading, |_| ceiling),
        )
    };
    // The budget is the whole heap and the guard holds no ceiling: the ring costs its bytes.
    assert_eq!(price(&[(heap, 0)], None), counted);
    // The budget is below the heap's size: the driver lowers it by what is allocated there.
    assert_eq!(price(&[(heap - 64 * MIB, 0)], None), 2 * counted);
    // The ceiling binds below the heap's size (the WDDM cap): the budget the guard reads is
    // the ceiling, so the ring is priced at twice its bytes — the conservative direction.
    let wddm = heap * 85 / 100;
    assert_eq!(heap_budget(heap, Some(wddm)), wddm);
    assert_eq!(
        heap_free(heap, 0, heap, Some(wddm)),
        wddm,
        "the ceiling, not the heap, is the guard's budget here"
    );
    assert_eq!(price(&[(heap, 0)], Some(wddm)), 2 * counted);
    // A reading with no figure for the heap (a device without VK_EXT_memory_budget) says
    // nothing about the budget, and a budget above the heap's size is not below it.
    assert_eq!(price(&[], None), counted);
    assert_eq!(price(&[(heap + MIB, 0)], None), counted);
    // ReBAR: when the staging type lives in the main VRAM heap (`size >= largest_local`),
    // desktop VRAM usage puts `heapBudget < heap.size` without double-charging the ring.
    mp.memory_types[0].heap_index = 2;
    assert!(
        !staging_heap_budget_below_size_from(
            &mp,
            &[(heap, 0), (16 << 30, 0), (1900 * MIB, 0)],
            |_| None
        ),
        "ReBAR main VRAM heap is not double-charged when heapBudget < heap.size"
    );
    // No DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT type: no counted staging heap at all.
    mp.memory_types[0].heap_index = 0;
    mp.memory_types[0].property_flags = F::DEVICE_LOCAL;
    assert!(
        !staging_heap_budget_below_size_from(&mp, &[(MIB, 0)], |_| None),
        "a device with no counted staging heap has no budget to read"
    );
}

/// An attempt's rounds are taken at their largest when they agree, and not at all when they
/// disagree or any lies past what one allocation can commit: rounds that all saw the same
/// gigabytes of another backend's memory land agree, and must still be refused.
#[test]
fn a_probe_attempt_takes_agreeing_plausible_rounds_at_their_largest() {
    let size = KV_PROBE_EXACT;
    assert_eq!(
        probe_attempt_commit(&[size, size + 4096, size], size),
        Some(size + 4096)
    );
    assert_eq!(
        probe_attempt_commit(&[size, size + KV_COST_PROBE_SPREAD + 1, size], size),
        None,
        "rounds further apart than the spread"
    );
    let past = size + KV_COST_PROBE_MAX_OVER + 1;
    assert_eq!(
        probe_attempt_commit(&[past, past, past], size),
        None,
        "agreeing rounds past what an allocation can commit"
    );
    assert_eq!(
        probe_attempt_commit(&[size, size + KV_COST_PROBE_SPREAD], size),
        Some(size + KV_COST_PROBE_SPREAD),
        "rounds exactly the spread apart"
    );
    let edge = size + KV_COST_PROBE_MAX_OVER;
    assert_eq!(probe_attempt_commit(&[edge, edge, edge], size), Some(edge));
    assert_eq!(probe_attempt_commit(&[], size), None, "no rounds");
}

/// The most a KV buffer of `size` bytes may be priced past what it commits by `cost`: a small
/// one (below `cost`'s split) one [`KV_PROBE_EXACT`], a large one one [`KV_LARGE_FROM`] (the
/// most a large-page step rounds it up by) and a [`KV_PRICE_SLACK_PART`]th of its size, for
/// steps coarser than a large page. A price past that is a probe that measured something
/// other than the buffer.
fn kv_price_slack(size: u64, cost: &KvAllocCost) -> u64 {
    if size < cost.large_from() {
        KV_PROBE_EXACT
    } else {
        KV_LARGE_FROM + size / KV_PRICE_SLACK_PART
    }
}

/// The share of its size [`kv_price_slack`] lets a large buffer be priced past what it
/// commits beyond one large page.
const KV_PRICE_SLACK_PART: u64 = 16;

/// The cost the probes support, on hand-made drivers, each a commitment for every size and
/// each probe at memory-requirements alignment 16. Every size of a sweep through both
/// classes and across both splits, not only the probes, is priced at no less than its driver
/// commits, and at no more than the GPU test's slack past it; and:
/// - the figures RADV gave on the integrated GPU (every allocation rounded up to 4 KiB) price
///   both classes at 4 KiB with no overhead;
/// - a driver mapping large allocations with 2 MiB pages charges that step to the large class
///   only, so a placeholder still costs a page, not 2 MiB;
/// - a driver whose pages grow past `KV_PROBE_MID` splits the classes just past it, so a
///   placeholder still costs the smaller page, and that growth is not read as a cost per
///   allocation; one whose pages grow below it prices its small class at the page there;
/// - a fixed cost per allocation is added to every buffer, an exact page multiple included,
///   also where it is larger than a page;
/// - nothing measured takes the guesses.
#[test]
fn kv_alloc_cost_prices_every_probe_by_its_class() {
    const KIB: u64 = 1 << 10;
    const MIB: u64 = 1 << 20;
    let pages = |small: u64, large: u64, from: u64, overhead: u64| {
        move |size: u64| size.next_multiple_of(if size < from { small } else { large }) + overhead
    };
    // A hand-made driver: its name, what it commits for every size, and the cost pinned for it.
    type Driver = (&'static str, Box<dyn Fn(u64) -> u64>, Option<KvAllocCost>);
    let cases: [Driver; 9] = [
        (
            "4 KiB pages",
            Box::new(pages(4 * KIB, 4 * KIB, 0, 0)),
            Some(KvAllocCost::new(4 * KIB, 4 * KIB, 2 * MIB, 0)),
        ),
        (
            "2 MiB pages from 2 MiB",
            Box::new(pages(4 * KIB, 2 * MIB, 2 * MIB, 0)),
            Some(KvAllocCost::new(4 * KIB, 2 * MIB, 2 * MIB, 0)),
        ),
        (
            "64 KiB pages past 64 KiB",
            Box::new(pages(4 * KIB, 64 * KIB, 64 * KIB + 1, 0)),
            Some(KvAllocCost::new(4 * KIB, 64 * KIB, KV_PROBE_MID + 1, 0)),
        ),
        (
            "64 KiB pages from 32 KiB",
            Box::new(pages(4 * KIB, 64 * KIB, 32 * KIB, 0)),
            Some(KvAllocCost::new(64 * KIB, 64 * KIB, 2 * MIB, 0)),
        ),
        (
            "32 KiB pages from 16 KiB",
            Box::new(pages(4 * KIB, 32 * KIB, 16 * KIB, 0)),
            None,
        ),
        (
            "4 KiB pages below 64 KiB, 256 KiB from it (the AMD Windows driver)",
            Box::new(pages(4 * KIB, 256 * KIB, 64 * KIB, 0)),
            Some(KvAllocCost::new(16, 256 * KIB, KV_PROBE_MID + 1, 4092)),
        ),
        (
            "64 KiB pages, 2 MiB from 2 MiB (the NVIDIA MX550)",
            Box::new(pages(64 * KIB, 2 * MIB, 2 * MIB, 0)),
            Some(KvAllocCost::new(64 * KIB, 2 * MIB, 2 * MIB, 0)),
        ),
        (
            "512 B per allocation",
            Box::new(pages(4 * KIB, 4 * KIB, 0, 512)),
            Some(KvAllocCost::new(4 * KIB, 4 * KIB, 2 * MIB, 512)),
        ),
        (
            "8 KiB per allocation, past the page",
            Box::new(pages(4 * KIB, 4 * KIB, 0, 8 * KIB)),
            Some(KvAllocCost::new(4 * KIB, 4 * KIB, 2 * MIB, 8 * KIB)),
        ),
    ];
    let sweep = [
        4,
        16,
        100,
        4096,
        4100,
        20_000,
        30_000,
        33_000,
        40_000,
        KV_PROBE_EXACT / 2,
        KV_PROBE_MID,
        KV_PROBE_EXACT - 4,
        KV_PROBE_EXACT,
        KV_PROBE_EXACT + 4,
        73_728,
        100_000,
        MIB,
        MIB + 4,
        2 * MIB - 4,
        2 * MIB,
        2 * MIB + 4,
        3 * MIB,
        5 * MIB + 12,
        48 * MIB + 8,
    ];
    let probes = |commit: &dyn Fn(u64) -> u64| -> Vec<KvProbe> {
        KV_COST_PROBES
            .iter()
            .map(|&size| KvProbe {
                size,
                alignment: 16,
                committed: Some(commit(size)),
            })
            .collect()
    };
    for (name, commit, want) in &cases {
        let (cost, measured) = kv_alloc_cost_from(&probes(commit.as_ref()));
        assert!(measured, "{name}");
        if let Some(want) = want {
            assert_eq!(cost, *want, "{name}");
        }
        for size in sweep {
            let (priced, c) = (cost.committed(size), commit(size));
            let slack = kv_price_slack(size, &cost);
            assert!(
                priced >= c,
                "{name}: {size} B priced {priced} under the {c} committed, by {cost:?}"
            );
            assert!(
                priced <= c + slack,
                "{name}: {size} B priced {priced}, more than {slack} B past the {c} committed, \
                 by {cost:?}"
            );
        }
    }
    assert_eq!(
        KvAllocCost::new(4 * KIB, 4 * KIB, 2 * MIB, 512).committed(64 * KIB),
        64 * KIB + 512
    );
    let unmeasured: Vec<KvProbe> = KV_COST_PROBES
        .iter()
        .map(|&size| KvProbe {
            size,
            alignment: 16,
            committed: None,
        })
        .collect();
    assert_eq!(
        kv_alloc_cost_from(&unmeasured),
        (
            KvAllocCost::new(
                KV_SMALL_STEP_UNMEASURED,
                KV_LARGE_STEP_UNMEASURED,
                KV_LARGE_FROM,
                0
            ),
            false
        )
    );
}

/// A KV allocation is refused by name, with the count and the limit, at the device's
/// `maxMemoryAllocationCount` (4096 is the minimum Vulkan guarantees), and admitted below it.
#[test]
fn kv_allocation_past_the_allocation_count_is_refused() {
    const LIMIT: u64 = 4096;
    assert!(admit_memory_allocation(LIMIT - 1, LIMIT).is_ok());
    for live in [LIMIT, LIMIT + 1] {
        let msg = admit_memory_allocation(live, LIMIT)
            .expect_err("an allocation past the limit must be refused")
            .to_string();
        assert!(
            msg.contains(&format!("allocation {} of the {LIMIT}", live + 1))
                && msg.contains("maxMemoryAllocationCount"),
            "{msg}"
        );
    }
}

/// Every KV buffer has its own allocation, and what the device commits for it is never above
/// what `Backend::kv_alloc_cost` prices it at — at sizes the probes do not use, in both
/// classes: a short word, an exact page multiple, an exact multiple the size of a small
/// recurrent state, a size off any page boundary, an exact 3 MiB, one off a boundary above
/// 2 MiB, and one past the largest probe. Measured off the process heap usage
/// (`VK_EXT_memory_budget`), so skipped, saying so, on a device where the cost could not be
/// measured; where it was, a buffer must move the usage. Before KV buffers were dedicated, the
/// first small one opened a shared block of the pool's, far past its price, and several
/// shared one allocation.
///
/// Nor is a buffer priced further past what it commits than [`kv_price_slack`] allows: a price
/// past that is a probe that measured something other than the buffer, and it refuses
/// contexts that fit.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn kv_buffers_commit_no_more_than_their_price() {
    let Some(be) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
        return;
    };
    let (cost, measured) = be.shared.kv_alloc_cost();
    if !measured {
        eprintln!(
            "skip: this device reports no usable heap usage, so the KV commitment is \
             unmeasured (priced by the guess {cost:?})"
        );
        return;
    }
    const N: u64 = 8;
    const ROUNDS: usize = 5;
    let usage = || process_heap_usage(&be.shared).expect("measured, so the usage is read");
    // Memory the driver sets up on a first allocation is not this test's subject.
    drop(
        be.make_alloc(16, BufferUsage::KvCache)
            .expect("KvCache alloc"),
    );
    for size in [
        16usize,
        4096,
        73_728,
        100_000,
        3 << 20,
        (5 << 20) + 12,
        (48 << 20) + 8,
    ] {
        // The heap usage is the whole process's: under nextest (the gate's runner) that is
        // this test alone, but a test thread allocating or freeing beside it under
        // `cargo test` lands in the figure, so the median of a few rounds is taken.
        let mut rounds = Vec::with_capacity(ROUNDS);
        let mut allocs = 0;
        for _ in 0..ROUNDS {
            let (before, allocs_before) = (usage(), be.device_memory_allocations());
            let bufs: Vec<VkBuffer> = (0..N)
                .map(|_| {
                    be.make_alloc(size, BufferUsage::KvCache)
                        .expect("KvCache alloc")
                })
                .collect();
            rounds.push(usage().saturating_sub(before));
            allocs = be.device_memory_allocations() - allocs_before;
            drop(bufs);
        }
        rounds.sort_unstable();
        let committed = rounds[ROUNDS / 2];
        let priced = N * cost.committed(size as u64);
        eprintln!(
            "{N} KV buffers of {size} B: {allocs} allocations, committed {committed} B \
             ({} B per buffer past its size), priced {priced} B by {cost:?}",
            (committed / N).saturating_sub(size as u64)
        );
        assert_eq!(
            allocs, N,
            "{size} B: every KV buffer must be its own allocation"
        );
        assert!(
            committed >= N * size as u64,
            "{size} B: {N} KV buffers moved the heap usage by only {committed} B"
        );
        assert!(
            committed <= priced,
            "{size} B: {N} KV buffers committed {committed} B, past the {priced} B priced"
        );
        let slack = N * kv_price_slack(size as u64, &cost);
        assert!(
            priced <= committed + slack,
            "{size} B: {N} KV buffers committed {committed} B and are priced {priced} B by \
             {cost:?}, more than {slack} B past it"
        );
    }
}

/// Slice 0 of the KV-cache u64/BDA migration (issue #74): pure allocator-seam enablement — a
/// `BufferUsage::KvCache` allocation (the exact usage class `infr-llama`'s `kbufs[l]`/
/// `vbufs[l]`, their `fork()`/MTP-checkpoint/MTP-draft twins all route through as of this
/// slice) must report `Some(device_addr)`. `kbufs` itself is `pub(super)` inside
/// `infr_llama::seam` (invisible to any integration test), so this exercises the mechanism
/// those call sites share rather than a live model session — exactly the "allocator seam
/// only, zero behavioral change" scope of this slice (no kernel reads this address yet).
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn kv_cache_buffer_reports_device_addr() {
    let Some(be) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
        return;
    };
    // Two independent buffers, mirroring a K/V pair for one layer. UNLIKE the resident-weight
    // BDA arena, KV buffers are deliberately NOT consolidated into one shared block (see
    // `make_alloc`'s `KvCache` arm) — each is its own object with its own dedicated
    // allocation, so their addresses must be distinct, non-null VkDeviceAddress values.
    let kbuf = be.alloc(4096, BufferUsage::KvCache).expect("KvCache alloc");
    let vbuf = be.alloc(4096, BufferUsage::KvCache).expect("KvCache alloc");
    let kaddr = kbuf
        .device_addr()
        .expect("kbuf must report Some(device_addr)");
    let vaddr = vbuf
        .device_addr()
        .expect("vbuf must report Some(device_addr)");
    assert_ne!(
        kaddr, 0,
        "device_addr must be a real (non-null) VkDeviceAddress"
    );
    assert_ne!(
        vaddr, 0,
        "device_addr must be a real (non-null) VkDeviceAddress"
    );
    assert_ne!(
        kaddr, vaddr,
        "K and V buffers must be independent objects, not shared/aliased"
    );

    // The buffer is still an ordinary bound-descriptor-usable SSBO — upload/download work
    // exactly as before (zero behavioral change to the actual KV read/write path; this slice
    // only adds the address, no kernel forks on it yet).
    let data: Vec<u8> = (0..4096u32).map(|i| i as u8).collect();
    be.upload(kbuf.as_ref(), &data).expect("upload");
    let mut back = vec![0u8; 4096];
    be.download(kbuf.as_ref(), &mut back).expect("download");
    assert_eq!(
        back, data,
        "KvCache buffer upload/download round-trip mismatch"
    );

    // A plain Activations alloc must still report no address — smallest blast radius: only
    // KvCache buffers gain one, not every scratch/partial/logits allocation in the engine.
    let act = be
        .alloc(64, BufferUsage::Activations)
        .expect("Activations alloc");
    assert!(
        act.device_addr().is_none(),
        "an ordinary Activations buffer must not report a device_addr"
    );
}

/// Dropping the backend must actually drop `VulkanShared` (device, allocator, weight arena —
/// i.e. free the VRAM) even after a paged-MoE session was installed. The session's arena/LUT/
/// ring buffers each hold an `Arc<VulkanShared>` clone, so parking the session ON
/// `VulkanShared` formed an Arc cycle that leaked the whole device (~23 GiB after the Scout
/// paged test) until process exit — every later model load in the same process then hit the
/// VRAM budget guard with "N GiB already in use" (the cpu_backend gpu_ suite flake).
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn backend_drop_frees_device_after_moe_pager() {
    let Some(be) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
        return;
    };
    be.init_moe_pager(crate::pager::MoePagerLayout {
        n_blocks: 4,
        pools: vec![crate::pager::MoePoolSpec {
            role: crate::pager::Role::Gate,
            slot_bytes: 4096,
            n_slots: 2,
            host: None,
        }],
        ring_bytes: 1 << 20,
    })
    .expect("init_moe_pager");
    let weak = Arc::downgrade(&be.shared);
    drop(be);
    assert!(
        weak.upgrade().is_none(),
        "VulkanShared leaked after dropping the backend (Arc cycle via the paged-MoE session)"
    );
}

/// GPU f32 matmul correctness: compares `VulkanBackend::matmul_f32` against a CPU
/// reference; asserts max relative error < 1e-3.
///
/// Run with: `cargo test -p infr-vulkan -- --ignored --nocapture`
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn test_matmul_f32() {
    let backend = VulkanBackend::new().expect("VulkanBackend::new failed");
    let caps = backend.capabilities();
    println!("device: {}", caps.name);

    let (m, k, n) = (32usize, 32usize, 32usize);
    let a: Vec<f32> = (0..m * k).map(|i| (i as f32) * 0.01).collect();
    // Different from `a`, so a kernel that read A in place of B cannot match the reference.
    let b: Vec<f32> = (0..k * n).map(|i| 1.0 - (i % 37) as f32 * 0.03).collect();

    // CPU reference
    let mut c_ref = vec![0.0f32; m * n];
    for i in 0..m {
        for j in 0..n {
            let mut sum = 0.0f32;
            for kk in 0..k {
                sum += a[i * k + kk] * b[kk * n + j];
            }
            c_ref[i * n + j] = sum;
        }
    }

    let c_gpu = backend
        .matmul_f32(&a, &b, m, k, n)
        .expect("matmul_f32 failed");

    let max_abs = c_gpu
        .iter()
        .zip(c_ref.iter())
        .map(|(g, r)| (*g - r).abs())
        .fold(0.0f32, infr_testkit::nan_max);
    let max_ref = c_ref
        .iter()
        .map(|r| r.abs())
        .fold(0.0f32, infr_testkit::nan_max);
    let rel_err = if max_ref > 1e-6 {
        max_abs / max_ref
    } else {
        max_abs
    };

    println!("matmul {m}×{k}×{n}: max_rel_err = {rel_err:.2e}");
    assert!(rel_err < 1e-3, "matmul rel error too large: {rel_err:.2e}");
    println!("matmul GPU test PASS");
}

/// End-to-end roundtrip: init → alloc (device-local) → upload → download → assert.
///
/// Marked `#[ignore]` so CI without a GPU passes; run manually with:
/// ```text
/// cargo test -p infr-vulkan -- --ignored --nocapture
/// ```
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn roundtrip_upload_download() {
    let backend = VulkanBackend::new().expect("VulkanBackend::new failed");

    let caps = backend.capabilities();
    println!("=== Capabilities ===\n{caps:#?}\n");

    const N: usize = 1024;
    // Pattern: bytes 0x00..0xFF repeating.
    let pattern: Vec<u8> = (0..N).map(|i| (i % 256) as u8).collect();

    // Alloc a device-local buffer (exercises the staging copy path).
    let buf = backend
        .alloc(N, BufferUsage::Weights)
        .expect("alloc Weights buffer");

    backend
        .upload(buf.as_ref(), &pattern)
        .expect("upload host→device");

    let mut got = vec![0u8; N];
    backend
        .download(buf.as_ref(), &mut got)
        .expect("download device→host");

    assert_eq!(pattern, got, "roundtrip data mismatch at 1024 bytes");

    backend.sync().expect("sync");

    println!("roundtrip OK — {N} bytes match");
}
