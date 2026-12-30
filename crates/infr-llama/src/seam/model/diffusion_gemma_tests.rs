use super::*;

/// The CPU binding drops the entropy-bound sampler's inputs: forwarding `u` would add an upload
/// and the reducer's readback buffers to every denoise step for nothing.
#[test]
fn the_cpu_binding_drops_the_sampler_inputs() {
    let u = [0.25f32, 0.5];
    let (sample_temp_inv, forwarded) = CpuBinding.reducer(0.7, Some(&u));
    assert_eq!(sample_temp_inv, 0.0);
    assert!(forwarded.is_none());
}

/// The Vulkan binding forwards them, so the test above cannot pass by every binding dropping.
#[cfg(vulkan_backend)]
#[test]
fn the_vulkan_binding_forwards_the_sampler_inputs() {
    let binding = VulkanBinding {
        pins: std::sync::Arc::new(crate::seam::PlacementPins::default()),
    };
    let u = [0.25f32, 0.5];
    let (sample_temp_inv, forwarded) =
        Binding::<infr_vulkan::VulkanBackend>::reducer(&binding, 0.7, Some(&u));
    assert_eq!(sample_temp_inv, 0.7);
    assert_eq!(forwarded, Some(&u[..]));
}

/// The Metal binding forwards the entropy-bound sampler's inputs so `Op::EbSample` reduces canvas
/// logits on the GPU instead of downloading `[canvas, vocab]` to the host.
#[cfg(metal_backend)]
#[test]
fn the_metal_binding_forwards_the_sampler_inputs() {
    let u = [0.25f32, 0.5];
    let (sample_temp_inv, forwarded) =
        Binding::<infr_metal::MetalBackend>::reducer(&MetalBinding, 0.7, Some(&u));
    assert_eq!(sample_temp_inv, 0.7);
    assert_eq!(forwarded, Some(&u[..]));
}
