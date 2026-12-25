use super::*;
use crate::VulkanBackend;
use infr_core::backend::{Backend, BufferUsage};

/// Bytes of one fill, and fills in one command buffer: long enough to still be running when the
/// host gets back from the submit.
const FILL_BYTES: usize = 256 << 20;
const FILLS: usize = 32;

fn backend() -> VulkanBackend {
    VulkanBackend::new_with(Arc::new(crate::test_config())).expect("backend")
}

fn empty() -> String {
    "an empty buffer".to_string()
}

/// A lease with an ended, empty recording begun with `flags`.
fn ended(be: &VulkanBackend, flags: vk::CommandBufferUsageFlags) -> CmdLease {
    let mut lease = CmdLease::acquire(&be.shared).expect("lease");
    lease.begin(flags).expect("begin");
    lease.end().expect("end");
    lease
}

/// In a debug build the second take panics. It runs on its own thread, so that a queue that
/// blocked instead would fail this test rather than hang it.
#[test]
#[cfg(debug_assertions)]
fn a_thread_that_holds_the_queue_cannot_take_it_again() {
    let (send, receive) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let queue = Queue::new(vk::Queue::null());
        let held = queue.hold();
        let again = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            drop(queue.hold());
        }));
        drop(held);
        drop(queue.hold());
        send.send(again.is_err())
    });
    assert_eq!(
        receive.recv_timeout(std::time::Duration::from_secs(10)),
        Ok(true)
    );
}

#[test]
fn a_hold_refuses_its_own_queue_and_no_other() {
    let (a, b) = (Queue::new(vk::Queue::null()), Queue::new(vk::Queue::null()));
    let held_a = a.hold();
    assert!(a.refuse_if_held().is_err());
    assert!(b.refuse_if_held().is_ok());
    let held_b = b.hold();
    assert!(b.refuse_if_held().is_err());
    drop(held_b);
    assert!(b.refuse_if_held().is_ok());
    assert!(a.refuse_if_held().is_err(), "the other hold still stands");
    drop(held_a);
    assert!(a.refuse_if_held().is_ok());
}

#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn a_dropped_lease_is_handed_out_again() {
    let be = backend();
    let shared = &be.shared;
    drop(CmdLease::acquire(shared).expect("lease"));
    let made = shared.cmd_pools.created();
    for _ in 0..100 {
        let mut lease = CmdLease::acquire(shared).expect("lease");
        lease
            .begin(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)
            .expect("begin");
        lease.end().expect("end");
        // SAFETY: nothing but the closing barrier is recorded.
        unsafe { lease.submit_and_wait(1, &empty) }.expect("submit");
    }
    assert_eq!(shared.cmd_pools.created(), made);
}

#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn pools_beyond_the_idle_bound_are_destroyed() {
    let be = backend();
    let shared = &be.shared;
    let leases: Vec<_> = (0..MAX_IDLE_POOLS + 3)
        .map(|_| CmdLease::acquire(shared).expect("lease"))
        .collect();
    drop(leases);
    assert_eq!(shared.cmd_pools.live(), MAX_IDLE_POOLS);
    assert_eq!(shared.cmd_pools.idle(), MAX_IDLE_POOLS);
}

#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn a_one_time_buffer_is_submitted_once_and_only_by_the_copy() {
    let be = backend();
    let mut lease = CmdLease::acquire(&be.shared).expect("lease");
    lease
        .begin(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)
        .expect("begin");
    lease.end().expect("end");
    let what = || "an empty buffer".to_string();
    // SAFETY (each submit below): nothing but the closing barrier is recorded.
    unsafe { lease.submit_and_wait(1, &what) }.expect("the first submit");
    assert!(unsafe { lease.submit_and_wait(1, &what) }.is_err());
    // Recorded again, so that the copies alone are what is refused.
    lease
        .begin(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)
        .expect("begin again");
    lease.end().expect("end");
    assert!(unsafe { lease.submit_and_wait(2, &what) }.is_err());

    lease
        .begin(vk::CommandBufferUsageFlags::SIMULTANEOUS_USE)
        .expect("begin");
    lease.end().expect("end");
    unsafe { lease.submit_and_wait(2, &what) }.expect("two copies");
    unsafe { lease.submit_and_wait(1, &what) }.expect("again");
}

#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn a_pending_buffer_is_not_begun_again() {
    let be = backend();
    let mut lease = CmdLease::acquire(&be.shared).expect("lease");
    lease
        .begin(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)
        .expect("begin");
    lease.end().expect("end");
    // SAFETY: nothing but the closing barrier is recorded.
    unsafe { lease.submit(Semaphores::default(), &empty) }.expect("submit");
    assert!(
        lease
            .begin(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)
            .is_err()
    );
    lease.wait(&empty).expect("wait");
    lease
        .begin(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)
        .expect("begin once waited");
}

/// The drop of a pending lease returns only once its work has run: the event the work sets last
/// is set by then.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn dropping_a_pending_lease_waits_for_its_work() {
    let be = backend();
    let device = &be.shared.device;
    let buf = be.alloc(FILL_BYTES, BufferUsage::Activations).unwrap();
    let vk_buf = crate::as_vk_buf(buf.as_ref()).unwrap();
    // SAFETY: the create info is a temporary.
    let event = unsafe { device.create_event(&vk::EventCreateInfo::default(), None) }.unwrap();
    // Submitted and waited once first, so that its fence has been signalled before.
    let mut lease = ended(&be, vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
    // SAFETY: nothing but the closing barrier is recorded.
    unsafe { lease.submit_and_wait(1, &empty) }.expect("the first submit");
    let cmd = lease
        .begin(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)
        .expect("begin");
    let serial = vk::MemoryBarrier::default()
        .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
        .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE);
    for _ in 0..FILLS {
        // SAFETY: `cmd` is `lease`'s, recording, and the buffer outlives the drop below.
        unsafe {
            device.cmd_fill_buffer(cmd, vk_buf.buffer, 0, FILL_BYTES as u64, 0);
            device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[serial],
                &[],
                &[],
            );
        }
    }
    // SAFETY: as above; the event outlives the drop below.
    unsafe { device.cmd_set_event(cmd, event, vk::PipelineStageFlags::TRANSFER) };
    lease.end().expect("end");
    // SAFETY: the buffer and the event live until the drop has waited.
    unsafe { lease.submit(Semaphores::default(), &empty) }.expect("submit");
    drop(lease);
    // SAFETY: the event is live.
    assert_eq!(unsafe { device.get_event_status(event) }, Ok(true));
    assert_eq!(be.shared.cmd_pools.idle(), be.shared.cmd_pools.live());
    // SAFETY: the drop waited for the work that sets it.
    unsafe { device.destroy_event(event, None) };
}

/// A fence's signal covers what was submitted before it: one wait ends the pending state an
/// unfenced submit and the fenced one after it leave.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn one_wait_covers_an_unfenced_submit_and_the_fenced_one_after_it() {
    let be = backend();
    let mut lease = ended(&be, vk::CommandBufferUsageFlags::SIMULTANEOUS_USE);
    // SAFETY (each submit below): nothing but the closing barrier is recorded.
    unsafe { lease.submit_unfenced(&empty) }.expect("unfenced");
    unsafe { lease.submit(Semaphores::default(), &empty) }.expect("fenced");
    assert!(
        !lease.buf.unfenced.get(),
        "the wait would be for an idle queue, not the fence"
    );
    lease.wait(&empty).expect("wait");
    lease
        .begin(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)
        .expect("begin");
}

/// A submit with no fence after a fenced one leaves the fence in flight: it is not reset for
/// another submit until a wait has covered it.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn a_fence_in_flight_is_not_reset_after_an_unfenced_submit() {
    let be = backend();
    let lease = ended(&be, vk::CommandBufferUsageFlags::SIMULTANEOUS_USE);
    // SAFETY (each submit below): nothing but the closing barrier is recorded.
    unsafe { lease.submit(Semaphores::default(), &empty) }.expect("fenced");
    unsafe { lease.submit_unfenced(&empty) }.expect("unfenced");
    assert!(unsafe { lease.submit(Semaphores::default(), &empty) }.is_err());
    lease.wait(&empty).expect("wait");
    unsafe { lease.submit(Semaphores::default(), &empty) }.expect("once waited");
}

#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn a_lease_dropped_while_a_panic_unwinds_goes_back() {
    let be = backend();
    let unwound = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let lease = ended(&be, vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        // SAFETY: nothing but the closing barrier is recorded.
        unsafe { lease.submit(Semaphores::default(), &empty) }.expect("submit");
        panic!("a caller that fails");
    }));
    assert!(unwound.is_err());
    assert_eq!(be.shared.cmd_pools.idle(), be.shared.cmd_pools.live());
}

#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn a_pending_lease_dropped_under_a_queue_hold_is_leaked() {
    let be = backend();
    let lease = ended(&be, vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
    // SAFETY: nothing but the closing barrier is recorded.
    unsafe { lease.submit(Semaphores::default(), &empty) }.expect("submit");
    let held = be.shared.submit_queue.hold();
    drop(lease);
    drop(held);
    assert_eq!(be.shared.cmd_pools.idle() + 1, be.shared.cmd_pools.live());
}

#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn an_idle_wait_refuses_a_lease_of_another_backend() {
    let (be, other) = (backend(), backend());
    let lease = ended(&be, vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
    assert!(wait_idle(&other.shared, &[&lease], &empty).is_err());
    wait_idle(&be.shared, &[&lease], &empty).expect("its own backend");
}

/// A weight load that ends by `?` or by a panic frees its staging ring, so nothing keeps the
/// backend's shared state once the backend is dropped.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn a_load_that_fails_or_panics_leaves_no_staging_ring() {
    const BYTES: usize = 1 << 20;
    for panics in [false, true] {
        let be = backend();
        let shared = Arc::downgrade(&be.shared);
        let load = || -> Result<()> {
            let _scope = be.weight_progress(Some(BYTES as u64));
            let dst = be.alloc_uninit(BYTES, BufferUsage::Activations)?;
            be.upload(dst.as_ref(), &vec![1u8; BYTES])?;
            assert!(crate::staging_ring_bytes(dst.as_ref()) > Some(0));
            assert!(!panics, "a load that panics");
            Err(be_err("a load that fails"))
        };
        let ended = std::panic::catch_unwind(std::panic::AssertUnwindSafe(load));
        assert_eq!(ended.is_err(), panics);
        assert!(be.shared.staging_ring.lock().map_or(true, |r| r.is_none()));
        drop(be);
        assert!(shared.upgrade().is_none(), "the shared state is kept alive");
    }
}

fn be_err(message: &str) -> infr_core::error::Error {
    infr_core::error::backend(message.to_string())
}
