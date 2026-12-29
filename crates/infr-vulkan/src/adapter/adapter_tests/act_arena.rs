//! GPU parity and planted-overlap tests for the planned activation arena (`memory.act_arena`).

use super::*;
use std::sync::Arc;

// A file a `#[path]` loads looks for its modules beside itself, so each names its own.
#[path = "act_arena/fusion_aliasing.rs"]
mod fusion_aliasing;
#[path = "act_arena/moe.rs"]
mod moe;
#[path = "act_arena/parity.rs"]
mod parity;
#[path = "act_arena/pool.rs"]
mod pool;
#[path = "act_arena/q8_memo.rs"]
mod q8_memo;

fn patterned(n: usize, salt: usize) -> Vec<f32> {
    (0..n)
        .map(|i| (((i * 17 + salt * 31) % 29) as f32 - 14.0) * 0.05)
        .collect()
}

fn backend_with_arena(enabled: bool) -> VulkanBackend {
    let mut cfg = crate::test_config();
    cfg.kernels
        .vulkan
        .tune
        .pin("memory.act_arena", if enabled { "true" } else { "false" });
    VulkanBackend::new_with(Arc::new(cfg)).expect("VulkanBackend")
}

fn upload_f32(be_: &VulkanBackend, data: &[f32], usage: BufferUsage) -> Box<dyn Buffer> {
    let bytes: &[u8] = bytemuck::cast_slice(data);
    let buf = be_.alloc(bytes.len(), usage).expect("alloc");
    be_.upload(buf.as_ref(), bytes).expect("upload");
    buf
}

fn upload_i32(be_: &VulkanBackend, data: &[i32], usage: BufferUsage) -> Box<dyn Buffer> {
    let bytes: &[u8] = bytemuck::cast_slice(data);
    let buf = be_.alloc(bytes.len(), usage).expect("alloc");
    be_.upload(buf.as_ref(), bytes).expect("upload");
    buf
}

fn download_f32(be_: &VulkanBackend, buf: &dyn Buffer, n: usize) -> Vec<f32> {
    let mut raw = vec![0u8; n * 4];
    be_.download(buf, &mut raw).expect("download");
    bytemuck::cast_slice(&raw).to_vec()
}

struct ResetArenaHooks;

impl Drop for ResetArenaHooks {
    fn drop(&mut self) {
        TEST_ACT_ARENA_JUNK_FILL.with(|c| c.set(false));
        TEST_ACT_ARENA_PLANT_OVERLAP.with(|c| c.set(None));
        TEST_ACT_ARENA_PLANT_SCRATCH_OVERLAP.with(|c| c.set(None));
        TEST_ACT_ARENA_LAST_SCRATCH_STATS.with(|c| c.set(None));
        crate::buffer::TEST_BIND_MAX_BYTES.with(|c| c.set(None));
    }
}

struct DummyBuf(usize);

impl Buffer for DummyBuf {
    fn len_bytes(&self) -> usize {
        self.0
    }
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

pub(super) fn cpu_q8_env<'a>(
    caps: &'a infr_core::backend::Capabilities,
    vk: &'a infr_core::config::VulkanCfg,
    tuning: &'a crate::tuning::Tuning,
) -> arena_scratch::ArenaScratchEnv<'a> {
    arena_scratch::ArenaScratchEnv {
        caps,
        vk,
        kv_inline_decode: false,
        tuning,
        max_shared: 65536,
        max_x: 65535,
        i8_coopmat_ready: false,
        i8cm_kq_ready: false,
        rmsnorm_q8_ok: true,
        rmsnorm_wide_q8_ok: true,
        rmsnorm_gate_q8_ok: true,
        add_rmsnorm_q8_ok: true,
        add_rmsnorm_wide_q8_ok: true,
        hadamard_q8_ok: true,
        hadamard_narrow_q8_ok: true,
        hadamard_s512_q8_ok: true,
        hadamard_s1024_q8_ok: true,
        deltanet_q8_ok: true,
        deltanet_q8_512_ok: true,
    }
}

fn backend_for_q4k_arena(enabled: bool) -> VulkanBackend {
    let mut cfg = crate::test_config();
    cfg.kernels.vulkan.replay = false;
    cfg.kernels
        .vulkan
        .tune
        .pin("memory.act_arena", if enabled { "true" } else { "false" });
    cfg.kernels
        .vulkan
        .tune
        .pin("mmv_mw.decode_int8@q4_k", "true");
    cfg.kernels.vulkan.tune.pin("mmv_mw.min_elems", "0");
    cfg.kernels.vulkan.tune.pin("mmv_mw.fuse_quant", "false");
    cfg.kernels.vulkan.tune.pin("gemv.kq_warp", "false");
    cfg.kernels.vulkan.tune.pin("gemv.kq_fma", "false");
    cfg.kernels.vulkan.tune.pin("rmsnorm.fuse_q8", "true");
    VulkanBackend::new_with(Arc::new(cfg)).expect("VulkanBackend")
}

fn patterned_pos(n: usize, salt: usize) -> Vec<f32> {
    (0..n)
        .map(|i| (((i * 17 + salt * 31) % 29) as f32 + 1.0) * 0.05)
        .collect()
}

fn upload_bytes(be_: &VulkanBackend, bytes: &[u8], usage: BufferUsage) -> Box<dyn Buffer> {
    let buf = be_.alloc(bytes.len(), usage).expect("alloc");
    be_.upload(buf.as_ref(), bytes).expect("upload");
    buf
}

fn download_u32(be_: &VulkanBackend, buf: &dyn Buffer, n: usize) -> Vec<u32> {
    let mut raw = vec![0u8; n * 4];
    be_.download(buf, &mut raw).expect("download");
    bytemuck::cast_slice(&raw).to_vec()
}
