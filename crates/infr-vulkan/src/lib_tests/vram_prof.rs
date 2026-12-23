//! The `prof.vram` checkpoints.

use super::*;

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

/// With `prof.vram` on, every `Backend::execute` of a forward logs one `vram forward N` line,
/// numbered from 1, whose counts equal the live object counts read just before and just after
/// that execute; the sampler's one-op `Op::EbSample` graph is not a forward, and logs no line
/// and takes no number. With it off, none. The Add-only graph allocates nothing in an execute,
/// so every forward reads `k -> k`: this checks the numbering and that the logged numbers are
/// the reads around each execute, not which of the two reads is BEFORE. No cheap shape makes
/// the count move reliably: a dedicated block (a tensor of `DEDICATED_MIN` or more) is freed
/// when the execute ends, since only a buffer in a shared block is held for reuse
/// (`VkBuffer::drop`), and a smaller one may or may not open a shared block, which the blocks
/// already open decide.
/// Run with
/// `cargo nextest run -p infr-vulkan --locked --run-ignored all --success-output immediate -E 'test(=tests::vram_prof::vram_forward_lines_follow_each_execute)'`.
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
    // The sampler's graph: one row of `V` logits, its uniform and the temperature divisor.
    const V: usize = 4;
    let mut s = Graph::new();
    let f32d = |len| TensorDesc::new(vec![len], DType::F32);
    let x = s.input(TensorDesc::new(vec![1, V], DType::F32));
    let draws = s.input(f32d(2));
    let [argmax, entropy, sampled] = [(); 3].map(|()| s.output(f32d(1)));
    s.push(Op::EbSample {
        x,
        draws,
        dst_argmax: argmax,
        dst_entropy: entropy,
        dst_sampled: sampled,
        rows: 1,
        n: V as u32,
    });
    // The logged lines, and the live object counts read around each forward.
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
        let sample_plan = be.compile(&s).expect("compile the sampler");
        let sample_bufs: Vec<_> = [V, 2, 1, 1, 1]
            .into_iter()
            .map(|len| {
                let buf = be.alloc(len * 4, BufferUsage::Activations).expect("alloc");
                be.upload(buf.as_ref(), &ones[..len * 4]).expect("upload");
                buf
            })
            .collect();
        let mut sample_binds = Bindings::new();
        for (id, buf) in [x, draws, argmax, entropy, sampled]
            .into_iter()
            .zip(&sample_bufs)
        {
            sample_binds.bind(id, buf.as_ref());
        }
        let lines = Arc::new(Mutex::new(Vec::new()));
        let mut read = Vec::new();
        tracing::subscriber::with_default(EventLines(lines.clone()), || {
            for _ in 0..3 {
                be.execute(sample_plan.as_ref(), &sample_binds)
                    .expect("execute the sampler");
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
    // SAFETY: a query on the test's live device's physical device.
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
            // SAFETY: a test's own buffer on its live device, made from a local create info, never
            // bound or submitted.
            let buffer = unsafe { device.create_buffer(&ci, None) }.expect("create_buffer");
            // SAFETY: a test's own buffer on its live device, made from a local create info, never
            // bound or submitted.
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
