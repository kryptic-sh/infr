use super::*;
use std::time::Duration;
use std::time::Instant;

#[test]
fn a_rep_s_timed_work_starts_once_the_pause_has_passed() {
    let pause = Duration::from_millis(100);
    let before = Instant::now();
    let started = after_pause(pause, Instant::now);
    assert!(started - before >= pause);
}

/// `pp512` at depth 32 ends at row 544, off the key-tile grid: `infr bench` must open a context
/// that holds the whole tile the flash kernels read there. A `--ctx` of the cell's own size is
/// the control: it stops the padding, and the same cell takes no flash kernel.
#[test]
#[ignore = "requires a Vulkan GPU: INFR_DEV names the device; Qwen3-0.6B in the HF cache"]
fn a_bench_prefill_that_ends_off_the_tile_grid_takes_the_flash_kernel() {
    let Some(path) = crate::test_qwen3_06b() else {
        eprintln!("skip: Qwen3-0.6B is not in the HF cache");
        return;
    };
    const PROMPT: usize = 512;
    const DEPTH: usize = 32;
    for (ctx, pads) in [(None, true), (Some(DEPTH + PROMPT + 16), false)] {
        let mut cfg = infr_testkit::env_device_config();
        cfg.device.ctx = ctx.map(|c| infr_core::SizeSpec::Bytes(c as u64));
        let model = SeamModel::load_with(&path, None, std::sync::Arc::new(cfg)).expect("load");
        let Some(vk) = infr_testkit::gpu_or_skip(infr_vulkan::VulkanBackend::new_with(
            model.engine_config().clone(),
        )) else {
            return;
        };
        let caps = infr_core::backend::Backend::capabilities(&vk);
        if !caps.f16_coopmat() {
            eprintln!(
                "skip: {} has no f16 cooperative matrix, so no flash kernel",
                caps.name
            );
            return;
        }
        model
            .bench_vulkan_on(
                &vk,
                &BenchWorkload::LlamaBench,
                PROMPT,
                0,
                DEPTH,
                None,
                1,
                Duration::ZERO,
            )
            .expect("bench");
        let built = vk.built_kernel_names();
        eprintln!("{} ctx {ctx:?}: {built:?}", caps.name);
        assert_eq!(
            built.iter().any(|k| k.starts_with("attn_flash")),
            pads,
            "ctx {ctx:?}: {built:?}"
        );
    }
}
