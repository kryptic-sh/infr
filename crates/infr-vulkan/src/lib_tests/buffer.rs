//! Buffers, transfers and their bounds.

use super::*;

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
    const BIND_MAX_BYTES: usize = 1 << 20;
    TEST_BIND_MAX_BYTES.with(|l| l.set(Some(BIND_MAX_BYTES as u64)));
    assert!(be_.alloc(BIND_MAX_BYTES, BufferUsage::Activations).is_ok());
    for usage in [BufferUsage::Activations, BufferUsage::KvCache] {
        let err = match be_.alloc(BIND_MAX_BYTES + 4, usage) {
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
        assert!(be_.alloc(2 * BIND_MAX_BYTES, usage).is_ok(), "{usage:?}");
    }
    TEST_BIND_MAX_BYTES.with(|l| l.set(None));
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

/// `matmul_f32` over a shape with a zero dimension gives `m × n` zeros and builds nothing: the
/// played limits, which refuse every workgroup, would fail any call that went on to the kernel.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn matmul_f32_answers_an_empty_shape_without_a_dispatch() {
    let be = VulkanBackend::new().expect("VulkanBackend::new failed");
    crate::TEST_KERNEL_LIMITS.with(|l| {
        l.set(Some(crate::caps::KernelLimits {
            workgroup_size: [0; 3],
            workgroup_invocations: 0,
            ..be.shared.kernel_limits
        }))
    });
    let no_rows = be.matmul_f32(&[], &[1.0; 4], 0, 2, 2);
    let no_columns = be.matmul_f32(&[1.0; 4], &[], 2, 2, 0);
    let no_terms = be.matmul_f32(&[], &[], 2, 0, 2);
    let built = be.matmul_f32(&[1.0; 4], &[1.0; 4], 2, 2, 2);
    crate::TEST_KERNEL_LIMITS.with(|l| l.set(None));
    assert!(no_rows.expect("m = 0").is_empty());
    assert!(no_columns.expect("n = 0").is_empty());
    assert_eq!(no_terms.expect("k = 0"), [0.0f32; 4]);
    assert!(built.is_err(), "the played limits refused nothing");
}

/// GPU f32 matmul correctness: compares `VulkanBackend::matmul_f32` against a CPU
/// reference; asserts max relative error < 1e-3.
///
/// Run with: `cargo test -p infr-vulkan -- --ignored --nocapture`
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn matmul_f32_matches_the_host_product() {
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

/// Vulkan refuses a zero-sized buffer, so an empty one is made a word long; every other size is
/// its fill span.
#[test]
fn an_empty_buffer_is_still_made_with_a_size() {
    assert_eq!(create_size(0), 4);
    assert_eq!(create_size(1), 4);
    assert_eq!(create_size(4096), 4096);
}

/// The handles other threads are given stay `Send` and `Sync` by their fields alone.
#[test]
fn the_shared_handles_are_send_and_sync() {
    fn send_and_sync<T: Send + Sync>() {}
    send_and_sync::<crate::p2p::P2pExport>();
    send_and_sync::<crate::tp_allreduce::AllReduce>();
    send_and_sync::<crate::tp_sem::TpExportSemaphore>();
    send_and_sync::<crate::tp_sem::TpImportSemaphore>();
}

/// A driver's memory type and heap counts are outside data: one past its array names no more
/// than the array holds.
#[test]
fn an_overlong_memory_count_is_held_to_its_array() {
    let mp = vk::PhysicalDeviceMemoryProperties {
        memory_type_count: u32::MAX,
        memory_heap_count: 100,
        ..Default::default()
    };
    assert_eq!(reported_types(&mp).len(), vk::MAX_MEMORY_TYPES);
    assert_eq!(reported_heaps(&mp).len(), vk::MAX_MEMORY_HEAPS);
}

/// A transfer takes only its own backend's buffers: another backend's is an error, on either side
/// of a copy, and nothing is recorded with its handle.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn a_transfer_refuses_another_backends_buffer() {
    let Some(be) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
        return;
    };
    let Some(other) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
        return;
    };
    let mine = be.alloc(16, BufferUsage::Activations).unwrap();
    let theirs = other.alloc(16, BufferUsage::Activations).unwrap();
    let mut bytes = [0u8; 16];
    for err in [
        be.upload(theirs.as_ref(), &bytes),
        be.download(theirs.as_ref(), &mut bytes),
        be.copy_buffer(theirs.as_ref(), mine.as_ref(), 16),
        be.copy_buffer(mine.as_ref(), theirs.as_ref(), 16),
        be.p2p_publish_copy(theirs.as_ref(), mine.as_ref(), 16),
    ] {
        let err = err.unwrap_err().to_string();
        assert!(err.contains("another backend"), "{err}");
    }
}

/// A request for no bytes is served, by `alloc` and by a P2P export, rather than passed to the
/// driver as a zero-sized `VkBuffer`, which is invalid.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn a_zero_sized_buffer_is_allocated_and_exported() {
    let Some(be) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
        return;
    };
    for usage in [BufferUsage::Activations, BufferUsage::Staging] {
        assert_eq!(be.alloc(0, usage).unwrap().len_bytes(), 0);
    }
    let handle = P2pHandleType::OpaqueFd;
    if !be.p2p_supported(handle) {
        infr_testkit::note_skip(&"no VK_KHR_external_memory_fd on this device");
        return;
    }
    let export = be.p2p_export(0, handle).expect("a zero-sized export");
    assert_eq!(export.buffer().len_bytes(), 0);
}

/// Page-aligned heap buffer for testing `Backend::import_weight` without relying on a driver's
/// read-only file-mapping policy.
struct AlignedTestBuf {
    ptr: std::ptr::NonNull<u8>,
    layout: std::alloc::Layout,
}

impl AlignedTestBuf {
    fn from_pattern(len: usize, align: usize) -> Self {
        let layout = std::alloc::Layout::from_size_align(len, align).expect("valid layout");
        // SAFETY: `len` is non-zero in all test callers.
        let raw = unsafe { std::alloc::alloc_zeroed(layout) };
        let ptr =
            std::ptr::NonNull::new(raw).unwrap_or_else(|| std::alloc::handle_alloc_error(layout));
        // SAFETY: `ptr` owns `len` initialized bytes.
        let slice = unsafe { std::slice::from_raw_parts_mut(ptr.as_ptr(), len) };
        for (i, b) in slice.iter_mut().enumerate() {
            *b = (i.wrapping_mul(37).wrapping_add(13)) as u8;
        }
        Self { ptr, layout }
    }
}

impl AsRef<[u8]> for AlignedTestBuf {
    fn as_ref(&self) -> &[u8] {
        // SAFETY: owned for the lifetime of `self`.
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.layout.size()) }
    }
}

impl Drop for AlignedTestBuf {
    fn drop(&mut self) {
        // SAFETY: allocated with `self.layout` in `from_pattern`.
        unsafe { std::alloc::dealloc(self.ptr.as_ptr(), self.layout) };
    }
}

// SAFETY: `ptr` owns a heap allocation not aliased by any other handle.
unsafe impl Send for AlignedTestBuf {}
// SAFETY: only shared immutable access is exposed via `AsRef<[u8]>`.
unsafe impl Sync for AlignedTestBuf {}

/// `Backend::import_weight` returns `Ok(None)` unconditionally under `memory.placement=device_local`
/// and for unaligned slices; under `memory.placement=system` it imports a page-aligned host mapping
/// when the driver permits it (with `device_addr()`, no writable `mapped_ptr()`, round-trip data
/// integrity, and balanced allocation/heap counts on drop) or falls back cleanly with `Ok(None)`.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn host_import_weight_under_system_placement_imports_or_falls_back_cleanly() {
    use std::io::Write as _;

    // 1. `device_local` placement must unconditionally return `Ok(None)`.
    let mut dl_cfg = infr_testkit::env_device_config();
    dl_cfg
        .kernels
        .vulkan
        .tune
        .pin("memory.placement", "device_local");
    let Some(be_dl) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new_with(Arc::new(dl_cfg)))
    else {
        return;
    };
    assert!(!be_dl.system_placement());
    let aligned_dl: Arc<dyn AsRef<[u8]> + Send + Sync> =
        Arc::new(AlignedTestBuf::from_pattern(4096, 4096));
    assert!(
        be_dl
            .import_weight(aligned_dl)
            .expect("import_weight under device_local")
            .is_none(),
        "device_local placement must never import host weights"
    );
    drop(be_dl);

    // 2. `system` placement: test read-only file mapping, unaligned slice, and aligned host bytes.
    let mut sys_cfg = infr_testkit::env_device_config();
    sys_cfg
        .kernels
        .vulkan
        .tune
        .pin("memory.placement", "system");
    let Some(be_sys) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new_with(Arc::new(sys_cfg)))
    else {
        return;
    };

    // Temp file mapped read-only (mirrors GGUF `TensorBytes`).
    let path =
        std::env::temp_dir().join(format!("infr-host-import-test-{}.bin", std::process::id()));
    let file_pattern: Vec<u8> = (0..8192usize)
        .map(|i| (i.wrapping_mul(29).wrapping_add(7)) as u8)
        .collect();
    {
        let mut f = std::fs::File::create(&path).expect("create temp weight file");
        f.write_all(&file_pattern).expect("write temp weight file");
    }
    let file = std::fs::File::open(&path).expect("open temp weight file");
    // SAFETY: the temp file is private to this test process and never modified while mapped.
    let mmap = unsafe { memmap2::MmapOptions::new().len(8192).map(&file) }.expect("mmap");
    let mmap_arc: Arc<dyn AsRef<[u8]> + Send + Sync> = Arc::new(mmap);

    let allocs_before = be_sys.device_memory_allocations();
    let ro_res = be_sys
        .import_weight(Arc::clone(&mmap_arc))
        .expect("import_weight on read-only mmap");
    if !be_sys.system_placement() {
        assert!(
            ro_res.is_none(),
            "non-system device must return Ok(None) from import_weight"
        );
    } else if let Some(buf) = ro_res {
        assert_eq!(buf.len_bytes(), 8192);
        assert!(buf.device_addr().is_some(), "imported weight has BDA");
        let vkb = as_vk_buf(buf.as_ref()).expect("VkBuffer");
        assert!(
            vkb.mapped_ptr().is_none(),
            "imported weight must not expose a writable pointer"
        );
        assert_eq!(be_sys.device_memory_allocations(), allocs_before + 1);
        let mut got = vec![0u8; 8192];
        be_sys
            .download(buf.as_ref(), &mut got)
            .expect("download from imported mmap");
        assert_eq!(got, file_pattern);
        drop(buf);
        assert_eq!(be_sys.device_memory_allocations(), allocs_before);
    } else {
        assert_eq!(
            be_sys.device_memory_allocations(),
            allocs_before,
            "fallback must not leak raw_memory_allocations"
        );
    }
    drop(mmap_arc);
    drop(file);
    let _ = std::fs::remove_file(&path);

    // Unaligned length (4097 bytes) must always fall back cleanly.
    let unaligned: Arc<dyn AsRef<[u8]> + Send + Sync> = Arc::new(vec![0xABu8; 4097]);
    assert!(
        be_sys
            .import_weight(unaligned)
            .expect("unaligned import_weight")
            .is_none(),
        "unaligned length must return Ok(None)"
    );

    // 4096-aligned anonymous buffer exercises the live `Backing::Imported` path on RADV iGPUs.
    if be_sys.system_placement() {
        let aligned = Arc::new(AlignedTestBuf::from_pattern(4096, 4096));
        let expected = aligned.as_ref().as_ref().to_vec();
        let before = be_sys.device_memory_allocations();
        let imported = be_sys
            .import_weight(aligned.clone())
            .expect("import_weight on aligned host buffer");
        if let Some(buf) = imported {
            assert_eq!(buf.len_bytes(), 4096);
            assert!(buf.device_addr().is_some());
            assert!(
                as_vk_buf(buf.as_ref())
                    .expect("VkBuffer")
                    .mapped_ptr()
                    .is_none()
            );
            assert_eq!(be_sys.device_memory_allocations(), before + 1);
            assert_eq!(Arc::strong_count(&aligned), 2);
            let mut got = vec![0u8; 4096];
            be_sys
                .download(buf.as_ref(), &mut got)
                .expect("download from imported host buffer");
            assert_eq!(got, expected);
            drop(buf);
            assert_eq!(be_sys.device_memory_allocations(), before);
            assert_eq!(Arc::strong_count(&aligned), 1);
        }
    }
}

/// Dropping a `Backing::Imported` buffer after the backend is poisoned must leak the host mapping
/// handle (`ManuallyDrop`) rather than unmapping pages that in-flight GPU work may still read.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn poisoned_backend_leaks_imported_host_mapping() {
    let mut cfg = infr_testkit::env_device_config();
    cfg.kernels.vulkan.pipeline_cache_disk = false;
    cfg.kernels.vulkan.tune.pin("memory.placement", "system");
    let Some(be) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new_with(Arc::new(cfg))) else {
        return;
    };
    if !be.system_placement() {
        infr_testkit::note_skip(&"device does not resolve memory.placement=system");
        return;
    }
    let aligned = Arc::new(AlignedTestBuf::from_pattern(4096, 4096));
    let Some(buf) = be.import_weight(aligned.clone()).expect("import_weight") else {
        infr_testkit::note_skip(&"driver refused host-pointer import");
        return;
    };
    assert_eq!(Arc::strong_count(&aligned), 2);
    let _poisoned = be.shared.work_dropped("a planted loss");
    drop(buf);
    assert_eq!(
        Arc::strong_count(&aligned),
        2,
        "poisoned backend must leak the imported host mapping handle"
    );
}
