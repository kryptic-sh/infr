#![cfg(not(target_os = "macos"))]
//! Every memory block the pool makes carries `VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT`: a buffer
//! created with `SHADER_DEVICE_ADDRESS` must be bound to memory allocated with it
//! (`VUID-vkBindBufferMemory-bufferDeviceAddress-03339`), and only the Khronos validation layer
//! says when it is not, since drivers such as RADV do not need the flag. This test binds
//! device-address buffers (the paged-MoE arena and a resident-weight block) and fails on any
//! validation error the layer logs, so the flag the pool passes to `heapr_vulkan::VkBackend::new`
//! cannot be flipped unnoticed.
//!
//! It checks only where the layer is installed: without it the test prints a SKIP line naming the
//! layer and returns, which is no verification. It reaches the pool through the backend's public
//! device-address allocators, both dedicated blocks; the flag is one setting of the backend that
//! shared, personal and dedicated blocks alike take (see `pool::Pool::new`), and the unit test
//! `pool::gpu_tests::every_kind_of_block_gives_a_device_address` binds one of every kind.
//!
//! Run: cargo test -p infr-vulkan --test device_address_blocks -- --ignored --nocapture
mod gpuav_support;

use infr_vulkan::VulkanBackend;

#[test]
#[ignore = "requires a Vulkan GPU"]
fn every_pool_block_is_allocated_with_the_device_address_flag() {
    let log = gpuav_support::enable("device-address-blocks");
    let Some(be) = infr_testkit::gpu_or_skip(VulkanBackend::new()) else {
        infr_testkit::note_skip(&"no Vulkan device");
        return;
    };
    let (arena, addr) = be.alloc_arena_bda(1 << 20).expect("a device-address arena");
    assert_ne!(addr, 0, "the arena has an address");
    let weights = be
        .bda_weight_alloc_for_test(1 << 20)
        .expect("a resident-weight block");
    assert!(
        weights.device_addr().is_some_and(|a| a != 0),
        "the weight block has an address"
    );
    drop((arena, weights));
    drop(be);
    if !gpuav_support::assert_clean(
        &log,
        "every_pool_block_is_allocated_with_the_device_address_flag",
        "that every block carries the device-address flag",
    ) {
        infr_testkit::note_skip(
            &"VK_LAYER_KHRONOS_validation is not installed, so nothing checked the \
             device-address flag on the pool's blocks",
        );
    }
}
