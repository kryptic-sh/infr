//! Which commands a recording orders with a barrier: the byte ranges held on the CPU, and the
//! barriers a recording over activation-arena sub-views gets.

use std::sync::Arc;

use ash::vk::Handle;

use super::hazard::{Pending, Span};
use super::*;

const WHOLE: u64 = vk::WHOLE_SIZE;

fn span(buffer: u64, offset: u64, range: u64) -> Span {
    Span::bound(&vk::DescriptorBufferInfo {
        buffer: vk::Buffer::from_raw(buffer),
        offset,
        range,
    })
}

/// Record a command reading `reads` and writing `writes` outside any batch.
fn admit(p: &mut Pending, reads: &[Span], writes: &[Span]) -> bool {
    p.admit(reads, writes, false, false, false)
}

/// Whether a command that accesses `later` needs a barrier after one that accessed `first`, by
/// hazard: read after write, write after read and write after write.
fn hazards(first: Span, later: Span) -> [bool; 3] {
    let run = |first_writes: bool, later_writes: bool| {
        let mut p = Pending::default();
        let (r, w): (&[Span], &[Span]) = if first_writes {
            (&[], &[first])
        } else {
            (&[first], &[])
        };
        assert!(!admit(&mut p, r, w), "nothing was pending");
        let (r, w): (&[Span], &[Span]) = if later_writes {
            (&[], &[later])
        } else {
            (&[later], &[])
        };
        admit(&mut p, r, w)
    };
    [run(true, false), run(false, true), run(true, true)]
}

#[test]
fn overlapping_ranges_of_one_buffer_get_a_barrier() {
    let first = span(1, 256, 256);
    for later in [
        first,
        // Partly over either end, inside, around, and one byte in.
        span(1, 0, 260),
        span(1, 508, 64),
        span(1, 300, 4),
        span(1, 0, 4096),
        span(1, 511, 1),
        // A whole-buffer binding, and one from an offset to the end.
        span(1, 0, WHOLE),
        span(1, 300, WHOLE),
        Span::whole(vk::Buffer::from_raw(1)),
    ] {
        assert_eq!(
            hazards(first, later),
            [true; 3],
            "{later:?} after {first:?}"
        );
        assert_eq!(
            hazards(later, first),
            [true; 3],
            "{first:?} after {later:?}"
        );
    }
}

#[test]
fn disjoint_ranges_and_other_buffers_get_no_barrier() {
    let first = span(1, 256, 256);
    for later in [
        // Touching on either side, further off, and the same range of another buffer.
        span(1, 0, 256),
        span(1, 512, 256),
        span(1, 512, WHOLE),
        span(1, 4096, 4),
        span(2, 256, 256),
        span(2, 0, WHOLE),
        Span::NULL,
    ] {
        assert_eq!(
            hazards(first, later),
            [false; 3],
            "{later:?} after {first:?}"
        );
        assert_eq!(
            hazards(later, first),
            [false; 3],
            "{first:?} after {later:?}"
        );
    }
}

#[test]
fn two_reads_of_one_range_get_no_barrier() {
    let mut p = Pending::default();
    assert!(!admit(&mut p, &[span(1, 0, 64)], &[span(1, 64, 64)]));
    assert!(!admit(&mut p, &[span(1, 0, 64)], &[span(1, 128, 64)]));
}

#[test]
fn a_barrier_forgets_what_it_covered_and_keeps_its_own_command() {
    let (a, b, c) = (span(1, 0, 64), span(1, 64, 64), span(1, 128, 64));
    let mut p = Pending::default();
    assert!(!admit(&mut p, &[], &[a]));
    assert!(!admit(&mut p, &[], &[b]));
    // Reads `a`: the barrier covers `b`'s write too.
    assert!(admit(&mut p, &[a], &[c]));
    assert!(!admit(&mut p, &[b], &[]));
    // The command behind the barrier is still pending.
    assert!(admit(&mut p, &[c], &[]));
}

/// The members of a disjoint batch are not held against each other, however their bound ranges
/// meet, and what they touched is still pending after it.
#[test]
fn a_batch_accumulates_without_barriers_between_its_members() {
    let (x, y) = (span(1, 0, 64), span(2, 0, WHOLE));
    let (mine, theirs) = (span(3, 0, 64), span(3, 64, 64));
    let mut p = Pending::default();
    assert!(!admit(&mut p, &[x], &[y]));
    // Writes the whole of `y`, as the batch's first member does.
    assert!(!p.admit(&[x], &[y, mine], false, true, false));
    assert!(!p.admit(&[x], &[y, theirs], false, true, false));
    for written in [y, mine, theirs] {
        let mut after = Pending::default();
        assert!(!admit(&mut after, &[], &[y]));
        assert!(!after.admit(&[], &[mine], false, true, false));
        assert!(!after.admit(&[], &[theirs], false, true, false));
        assert!(admit(&mut after, &[written], &[]), "{written:?}");
    }
    assert!(admit(&mut p, &[theirs], &[]));
}

/// What was pending before the batch's first dispatch still orders a member that overlaps it and
/// that the first dispatch did not: two sub-views of an arena share bytes across lifetimes.
#[test]
fn a_batch_member_still_waits_for_work_older_than_the_batch() {
    let (old_write, old_read) = (span(1, 0, 64), span(1, 64, 64));
    for (reads, writes) in [
        ([old_write], [span(1, 256, 4)]),
        ([span(1, 256, 4)], [old_write]),
        ([span(1, 256, 4)], [old_read]),
    ] {
        let mut p = Pending::default();
        assert!(!admit(&mut p, &[old_read], &[old_write]));
        assert!(!admit(&mut p, &[span(1, 128, 64)], &[span(1, 192, 64)]));
        assert!(
            p.admit(&reads, &writes, false, true, false),
            "{reads:?} {writes:?}"
        );
        // The barrier covered the whole batch so far.
        assert!(!p.admit(&reads, &writes, false, true, false));
    }
}

#[test]
fn a_forced_barrier_is_not_forced_on_a_batch_member() {
    let mut p = Pending::default();
    assert!(p.admit(&[span(1, 0, 4)], &[], false, false, true));
    assert!(!p.admit(&[span(1, 0, 4)], &[], false, true, true));
}

/// A barrier for a shader forgets a write without covering the transfer stage, so the next
/// transfer barriers though nothing it touches is pending; one barrier serves until the next.
#[test]
fn a_transfer_waits_for_what_a_shader_barrier_forgot() {
    let (a, b, c) = (span(1, 0, 64), span(1, 64, 64), span(1, 128, 64));
    let transfer = |p: &mut Pending, r: Span, w: Span| p.admit(&[r], &[w], true, false, false);
    let mut p = Pending::default();
    assert!(!transfer(&mut p, a, b));
    let mut p = Pending::default();
    assert!(!admit(&mut p, &[], &[a]));
    assert!(!admit(&mut p, &[], &[b]));
    assert!(admit(&mut p, &[b], &[]));
    assert!(transfer(&mut p, a, c), "`a` was written before the barrier");
    assert!(!transfer(&mut p, a, span(1, 192, 64)));
}

/// The `synchronization2` setting the device requires: on for a Vulkan 1.3 device, where the
/// feature is mandatory. A probe that missed it would otherwise let every comparison below pass
/// while the recorder silently used the old barrier.
fn device_sync2(be: &VulkanBackend) -> bool {
    // SAFETY: `be` owns the instance and physical device for its whole lifetime.
    let props = unsafe {
        be.shared
            .instance
            .get_physical_device_properties(be.shared.physical_device)
    };
    if props.api_version >= vk::API_VERSION_1_3 {
        assert!(
            be.shared.sync2,
            "synchronization2 must be enabled on a Vulkan {}.{} device",
            vk::api_version_major(props.api_version),
            vk::api_version_minor(props.api_version)
        );
    }
    be.shared.sync2
}

/// Two sub-views of one allocation share its handle: independent dispatches on them record no
/// barrier, a dependent one records one.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn arena_sub_views_get_barriers_only_where_they_depend() {
    let be = VulkanBackend::new().unwrap();
    let arena = Arc::new(
        be.make_alloc(4 * 256, BufferUsage::Activations)
            .expect("arena"),
    );
    let view = |i: usize| crate::VkBuffer::act_sub(Arc::clone(&arena), i * 256, 256);
    let (a, b, c) = (view(0), view(1), view(2));
    let rec = be.recorder().unwrap();
    rec.zero(&a, 64);
    rec.zero(&b, 64);
    rec.zero(&c, 64);
    assert_eq!(*rec.barriers.borrow(), 0, "disjoint fills");
    rec.scale(&a, 2.0, 64);
    assert_eq!(*rec.barriers.borrow(), 1, "a scale of a filled view");
    rec.scale(&b, 2.0, 64);
    rec.scale(&c, 2.0, 64);
    assert_eq!(*rec.barriers.borrow(), 1, "views the barrier covered");
    rec.scale(&b, 2.0, 64);
    assert_eq!(*rec.barriers.borrow(), 2, "a view scaled twice");
    // A copy into another view of the same allocation that nothing has touched since: it still
    // waits, because the barriers above covered no transfer.
    rec.copy(&a, 0, &c, 0, 256);
    assert_eq!(*rec.barriers.borrow(), 3, "a copy after shader barriers");
    rec.finish().unwrap();
}

/// The ranges each command hands the tracker, seen as the barriers it records: none of these
/// depends on what the GPU computes, only on which command is held against which.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn each_command_is_held_against_the_ranges_it_touches() {
    let be = VulkanBackend::new().unwrap();
    let alloc = |bytes| be.alloc(bytes, BufferUsage::Activations).unwrap();
    let (a, b, c, args) = (alloc(256), alloc(256), alloc(256), alloc(12));
    let barriers = |record: &dyn Fn(&Recorder)| {
        let rec = be.recorder().unwrap();
        record(&rec);
        let n = *rec.barriers.borrow();
        rec.finish().unwrap();
        n
    };

    let read = barriers(&|rec| {
        rec.zero(a.as_ref(), 64);
        rec.copy(a.as_ref(), 0, b.as_ref(), 0, 64);
    });
    assert_eq!(read, 1, "a copy reads what the fill wrote");

    let words = barriers(&|rec| {
        rec.zero(a.as_ref(), 16);
        rec.copy(a.as_ref(), 32, b.as_ref(), 0, 32);
    });
    assert_eq!(words, 1, "a fill of `n` words writes `4 * n` bytes");

    let offset = barriers(&|rec| {
        rec.zero(c.as_ref(), 16);
        rec.copy(a.as_ref(), 0, c.as_ref(), 128, 64);
    });
    assert_eq!(offset, 0, "a copy writes at its destination offset");

    let mut full_cfg = crate::test_config();
    full_cfg.debug.full_barrier = true;
    let full_be = VulkanBackend::new_with(std::sync::Arc::new(full_cfg)).unwrap();
    let (full_a, full_b) = (
        full_be.alloc(256, BufferUsage::Activations).unwrap(),
        full_be.alloc(256, BufferUsage::Activations).unwrap(),
    );
    let rec = full_be.recorder().unwrap();
    rec.scale(full_a.as_ref(), 2.0, 64);
    let before = *rec.barriers.borrow();
    rec.suppress_sync(true);
    rec.scale(full_b.as_ref(), 2.0, 64);
    rec.suppress_sync(false);
    let batch = *rec.barriers.borrow() - before;
    rec.finish().unwrap();
    assert_eq!(batch, 0, "a batch member is not held against its batch");

    let k = be.kernel("scale", crate::kernels::scale_spv(), 1, 8);
    let indirect = barriers(&|rec| {
        rec.fill_word(args.as_ref(), 3, 1);
        let bound = [Recorder::vkb(b.as_ref())];
        let args = Recorder::vk_handle(args.as_ref());
        // SAFETY: `args` holds the three words filled above, one workgroup on each axis, and
        // `scale`'s push of zeros makes it write no element.
        unsafe { rec.dispatch_indirect(k, &bound, 1, &[0; 8], args, 0) };
        assert_eq!(
            rec.indirect_barriers.get(),
            1,
            "the indirect read is covered by the barrier"
        );
    });
    assert_eq!(indirect, 1, "an indirect dispatch reads its arguments");
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn a_copy_as_the_source_records_src_transfer() {
    let be = VulkanBackend::new().unwrap();
    let a = be.alloc(256, BufferUsage::Activations).unwrap();
    let b = be.alloc(256, BufferUsage::Activations).unwrap();
    let rec = be.recorder().unwrap();
    rec.copy(a.as_ref(), 0, b.as_ref(), 0, 64);
    rec.scale(b.as_ref(), 2.0, 16);
    let (scope, sync2) = rec.last_hazard.get().expect("a hazard barrier");
    assert!(scope.src_transfer, "{scope:?}");
    assert!(!scope.dst_transfer, "{scope:?}");
    assert!(!scope.indirect, "{scope:?}");
    assert_eq!(sync2, device_sync2(&be));
    rec.finish().unwrap();
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn a_copy_as_the_consumer_records_dst_transfer() {
    let be = VulkanBackend::new().unwrap();
    let a = be.alloc(256, BufferUsage::Activations).unwrap();
    let b = be.alloc(256, BufferUsage::Activations).unwrap();
    let rec = be.recorder().unwrap();
    rec.scale(a.as_ref(), 2.0, 64);
    rec.copy(a.as_ref(), 0, b.as_ref(), 0, 64);
    let (scope, sync2) = rec.last_hazard.get().expect("a hazard barrier");
    assert!(!scope.src_transfer, "{scope:?}");
    assert!(scope.dst_transfer, "{scope:?}");
    assert!(!scope.indirect, "{scope:?}");
    assert_eq!(sync2, device_sync2(&be));
    rec.finish().unwrap();
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn an_indirect_pass_records_indirect() {
    let be = VulkanBackend::new().unwrap();
    let a = be.alloc(256, BufferUsage::Activations).unwrap();
    let args = be.alloc(12, BufferUsage::Activations).unwrap();
    let k = be.kernel("scale", crate::kernels::scale_spv(), 1, 8);
    let rec = be.recorder().unwrap();
    rec.fill_word(args.as_ref(), 3, 1);
    let bound = [Recorder::vkb(a.as_ref())];
    let raw = Recorder::vk_handle(args.as_ref());
    // SAFETY: `args` holds the three words filled above, one workgroup on each axis, and `scale`'s
    // push of zeros makes it write no element.
    unsafe { rec.dispatch_indirect(k, &bound, 1, &[0; 8], raw, 0) };
    let (scope, sync2) = rec.last_hazard.get().expect("a hazard barrier");
    assert!(scope.src_transfer, "{scope:?}");
    assert!(!scope.dst_transfer, "{scope:?}");
    assert!(scope.indirect, "{scope:?}");
    assert_eq!(sync2, device_sync2(&be));
    rec.finish().unwrap();
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn both_barrier_forms_are_recorded() {
    let be = VulkanBackend::new().unwrap();
    let a = be.alloc(256, BufferUsage::Activations).unwrap();
    let rec = be.recorder().unwrap();
    rec.scale(a.as_ref(), 2.0, 16);
    rec.scale(a.as_ref(), 2.0, 16);
    let (_, sync2) = rec.last_hazard.get().expect("a hazard barrier");
    assert_eq!(sync2, device_sync2(&be));
    rec.finish().unwrap();
    let b = be.alloc(256, BufferUsage::Activations).unwrap();
    let no_sync2 = NoSync2::set();
    let rec = be.recorder().unwrap();
    rec.scale(b.as_ref(), 2.0, 16);
    rec.scale(b.as_ref(), 2.0, 16);
    let (_, sync2) = rec.last_hazard.get().expect("a hazard barrier");
    assert!(!sync2, "without synchronization2 the old form is used");
    rec.finish().unwrap();
    drop(no_sync2);
}
