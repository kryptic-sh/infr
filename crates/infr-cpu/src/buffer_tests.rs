use super::*;

/// The property every derived-data cache in this backend now keys on: a buffer's `uid` is never
/// handed out twice, INCLUDING to a buffer that reuses a freed one's address. Freeing an
/// allocation and immediately re-allocating the same size is the shape a serve model reload
/// takes, and an allocator frequently returns the very same address for it — which is exactly
/// how an address-keyed `weight_cache`/`repack_cache` entry could be returned for a different
/// weight. The address may repeat here (that is not asserted, it is allocator-dependent); the
/// uid may not.
#[test]
fn buffer_uids_are_never_reused() {
    let be = CpuBackend::new();
    let first = be.alloc(4096, BufferUsage::Weights).expect("alloc");
    let first_uid = cpu_buf(first.as_ref()).uid;
    drop(first);
    let second = be.alloc(4096, BufferUsage::Weights).expect("alloc");
    assert_ne!(
        cpu_buf(second.as_ref()).uid,
        first_uid,
        "a uid was reused after the first buffer was freed"
    );
    // Two live buffers never collide either.
    let third = be.alloc(4096, BufferUsage::Weights).expect("alloc");
    assert_ne!(cpu_buf(third.as_ref()).uid, cpu_buf(second.as_ref()).uid);
}
