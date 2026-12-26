//! Naive f32 matrix multiplication via a GLSL compute shader compiled to SPIR-V at build time.
//!
//! Shader strategy: GLSL source → SPIR-V at build time (glslc, see build/), its words cached in a
//! `OnceLock`. No runtime `glslangValidator`/`shaderc` dependency.
//!
//! Kernel: C[M,N] = A[M,K] × B[K,N].  One invocation per output element; workgroup 16×16×1.
//! Push constants carry M, N, K as `u32` (12 bytes total).

use std::sync::OnceLock;

use ash::vk;

use infr_core::{Backend, backend::BufferUsage, error::Result};

use super::{VulkanBackend, as_vk_buf, be};

// ── SPIR-V words (decoded once) ────────────────────────────────────────────────

static MATMUL_SPV: OnceLock<Vec<u32>> = OnceLock::new();

#[cfg_attr(feature = "profile", infr_prof::instrument)]
fn matmul_spv() -> &'static [u32] {
    const BYTES: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/native_gemm_ab_f32.spv"));
    // Reuse the shared byte→word decode instead of re-inlining it.
    MATMUL_SPV.get_or_init(|| crate::kernels::spv_words(BYTES))
}

// ── workgroup tile size ───────────────────────────────────────────────────────

const WG: u32 = 16;

/// Checked shape arithmetic for [`VulkanBackend::matmul_f32`]. Returns
/// `(mk, kn, mn4, m32, n32, k32)` — the A/B element counts, the C byte length, and the u32 push /
/// grid dims — or an `Err` for any `usize` product overflow or `usize→u32` truncation, so a large-
/// but-plausible shape fails loudly instead of wrapping into an undersized alloc or a truncated
/// dispatch grid. Pure (no device), so it is unit-testable without a GPU.
fn checked_matmul_shape(
    m: usize,
    k: usize,
    n: usize,
) -> Result<(usize, usize, usize, u32, u32, u32)> {
    let mk = m
        .checked_mul(k)
        .ok_or_else(|| be("matmul_f32: m*k overflows usize".to_string()))?;
    let kn = k
        .checked_mul(n)
        .ok_or_else(|| be("matmul_f32: k*n overflows usize".to_string()))?;
    let mn = m
        .checked_mul(n)
        .ok_or_else(|| be("matmul_f32: m*n overflows usize".to_string()))?;
    let mn4 = mn
        .checked_mul(4)
        .ok_or_else(|| be("matmul_f32: m*n*4 overflows usize".to_string()))?;
    // m,n,k travel as u32 push constants and m,n also form the workgroup grid — a value past
    // u32::MAX would truncate the grid / push a wrong dim.
    let m32 = u32::try_from(m).map_err(|_| be("matmul_f32: m exceeds u32".to_string()))?;
    let n32 = u32::try_from(n).map_err(|_| be("matmul_f32: n exceeds u32".to_string()))?;
    let k32 = u32::try_from(k).map_err(|_| be("matmul_f32: k exceeds u32".to_string()))?;
    Ok((mk, kn, mn4, m32, n32, k32))
}

/// RAII for [`VulkanBackend::matmul_f32`]'s transient Vulkan objects.
///
/// The function creates a shader module, two layouts, a pipeline and a descriptor pool as raw
/// handles, and used to destroy them only in its success tail. Every `?` between them leaked
/// whatever had already been created, as did the "driver returned VK_SUCCESS with a null pipeline"
/// bail-out, which abandoned the shader module and both layouts.
///
/// The leak was narrow — this helper is `#[doc(hidden)]`, its callers are `examples/smoke.rs` and
/// the crate's tests, and nothing on a production path reaches it. It is
/// fixed with a guard rather than by adding cleanup to each early return because the step-5 line in
/// the function's own doc ("Destroys all transient Vulkan objects") is a factual claim, and a claim
/// that holds only on the happy path is the kind the next reader trusts without checking.
///
/// Fields are filled in as each object is created; a handle still null was never created and is not
/// destroyed. Destruction order is the reverse of creation, and the pool frees its descriptor sets
/// implicitly.
struct Transients<'a> {
    shared: &'a crate::VulkanShared,
    device: &'a ash::Device,
    shader_module: vk::ShaderModule,
    ds_layout: vk::DescriptorSetLayout,
    pipeline_layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    desc_pool: vk::DescriptorPool,
}

impl<'a> Transients<'a> {
    fn new(shared: &'a crate::VulkanShared) -> Self {
        Self {
            shared,
            device: &shared.device,
            shader_module: vk::ShaderModule::null(),
            ds_layout: vk::DescriptorSetLayout::null(),
            pipeline_layout: vk::PipelineLayout::null(),
            pipeline: vk::Pipeline::null(),
            desc_pool: vk::DescriptorPool::null(),
        }
    }
}

impl Drop for Transients<'_> {
    fn drop(&mut self) {
        // A failed wait poisons the backend and leaves the handles to the GPU that may still be
        // running them (`gpu_wait`).
        if self.shared.poisoned() {
            return;
        }
        // SAFETY: every handle was created on `self.device` and, by the time this runs, the queue
        // has been idled by the caller's fence wait (success) or nothing was ever submitted with
        // them (early return). A null handle is one that was never created.
        unsafe {
            if self.desc_pool != vk::DescriptorPool::null() {
                self.device.destroy_descriptor_pool(self.desc_pool, None);
            }
            if self.pipeline != vk::Pipeline::null() {
                self.device.destroy_pipeline(self.pipeline, None);
            }
            if self.pipeline_layout != vk::PipelineLayout::null() {
                self.device
                    .destroy_pipeline_layout(self.pipeline_layout, None);
            }
            if self.ds_layout != vk::DescriptorSetLayout::null() {
                self.device
                    .destroy_descriptor_set_layout(self.ds_layout, None);
            }
            if self.shader_module != vk::ShaderModule::null() {
                self.device.destroy_shader_module(self.shader_module, None);
            }
        }
    }
}

// ── VulkanBackend::matmul_f32 ─────────────────────────────────────────────────

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl VulkanBackend {
    /// GPU f32 matmul: C[m×n] = A[m×k] × B[k×n].
    ///
    /// ONE-SHOT bench/test helper (its callers are `examples/smoke.rs` and the crate's tests): it
    /// rebuilds every Vulkan object per call and is NOT on any production path — hence
    /// `#[doc(hidden)]`. A shape with a zero dimension makes none: the product is `m × n` zeros.
    ///
    /// Decodes the built SPIR-V once (cached), then:
    /// 1. Creates a compute pipeline for this call.
    /// 2. Uploads A and B to device-local storage buffers (via staging).
    /// 3. Writes a descriptor set over them and dispatches `ceil(m/16) × ceil(n/16) × 1`
    ///    workgroups.
    /// 4. Downloads C to host.
    /// 5. Destroys all transient Vulkan objects (pool, pipeline, layouts, shader module) — on
    ///    EVERY path, success or error, via [`Transients`].
    ///
    /// # Panics
    ///
    /// If `a` is not `m×k` long or `b` not `k×n`.
    #[doc(hidden)]
    pub fn matmul_f32(
        &self,
        a: &[f32],
        b: &[f32],
        m: usize,
        k: usize,
        n: usize,
    ) -> Result<Vec<f32>> {
        // Checked shape arithmetic: a large-but-plausible shape must Err, not wrap
        // silently into an undersized alloc / truncated grid. `mn4` is the C byte length.
        let (mk, kn, mn4, m32, n32, k32) = checked_matmul_shape(m, k, n)?;
        assert_eq!(a.len(), mk, "A must have m×k = {mk} elements");
        assert_eq!(b.len(), kn, "B must have k×n = {kn} elements");
        // Vulkan has no empty buffer, so a shape with no elements to read or write ends here.
        if m == 0 || n == 0 || k == 0 {
            return Ok(vec![0.0; m * n]);
        }

        let spv = matmul_spv();
        // Built outside the kernel cache, so it takes the cache's workgroup check here. It is
        // built unpinned on every path, the wave64 one included.
        let (shape, wave64) = (crate::spec::Shape::Driver, false);
        crate::caps::check_kernel_workgroup(
            "native_gemm_ab_f32",
            spv,
            shape,
            wave64,
            &self.kernel_limits(),
        )
        .map_err(be)?;

        // Every transient handle is registered in `tr` as it is created, here or in
        // `matmul_pipeline`, so all of them are destroyed however this function leaves — including
        // the dozen `?` early returns and the null-pipeline bail-out, which used to abandon
        // whatever had been built so far.
        let mut tr = Transients::new(&self.shared);

        let (ds_layout, pipeline_layout, pipeline) = self.matmul_pipeline(&mut tr, spv)?;

        // ── upload A and B to device-local buffers ─────────────────────────────
        let a_bytes: &[u8] = bytemuck::cast_slice(a);
        let b_bytes: &[u8] = bytemuck::cast_slice(b);

        // Ordinary buffers, not `Weights`: those are arena sub-tensors that share one VkBuffer at
        // an offset, and the descriptors below bind each handle whole from byte 0. Creation also
        // holds an ordinary buffer to the range a whole binding may span.
        let buf_a = self.alloc(a_bytes.len(), BufferUsage::Activations)?;
        let buf_b = self.alloc(b_bytes.len(), BufferUsage::Activations)?;
        let buf_c = self.alloc(mn4, BufferUsage::Activations)?;

        self.upload(buf_a.as_ref(), a_bytes)?;
        self.upload(buf_b.as_ref(), b_bytes)?;

        // Raw Vulkan buffer handles (needed for descriptor writes and barrier).
        let vk_a = as_vk_buf(buf_a.as_ref())?.buffer;
        let vk_b = as_vk_buf(buf_b.as_ref())?.buffer;
        let vk_c = as_vk_buf(buf_c.as_ref())?.buffer;

        // SAFETY: `matmul_pipeline` made the layout on this device with those bindings, and the
        // three buffers live until this function returns, after the dispatch has been waited for.
        let desc_set =
            unsafe { self.matmul_descriptor_set(&mut tr, ds_layout, [vk_a, vk_b, vk_c]) }?;

        // ── push constant bytes (M, N, K as little-endian u32) ────────────────
        // to_le_bytes matches the GPU-side little-endian u32 contract.
        let push_bytes: [u8; 12] = {
            let mut b = [0u8; 12];
            b[0..4].copy_from_slice(&m32.to_le_bytes());
            b[4..8].copy_from_slice(&n32.to_le_bytes());
            b[8..12].copy_from_slice(&k32.to_le_bytes());
            b
        };

        // ── record + dispatch ──────────────────────────────────────────────────
        let groups_x = m32.div_ceil(WG);
        let groups_y = n32.div_ceil(WG);
        self.kernel_limits()
            .check_grid("native_gemm_ab_f32", [groups_x, groups_y, 1])
            .map_err(be)?;

        // Clone Arc so the closure owns shared state independently.
        let shared = std::sync::Arc::clone(&self.shared);
        // SAFETY: `cmd` is the buffer `one_shot` is recording; the pipeline, layout, set and
        // buffers outlive its submission, which `one_shot` waits for. The push constants fill the
        // layout's 12-byte range.
        self.one_shot(move |cmd| unsafe {
            // Pipeline barrier: ensure transfer writes to A and B are visible to
            // the compute shader.  (queue_wait_idle in one_shot already serialises
            // the submissions, but we add a correct barrier to be explicit.)
            let buf_barriers = [
                vk::BufferMemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                    .dst_access_mask(vk::AccessFlags::SHADER_READ)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .buffer(vk_a)
                    .offset(0)
                    .size(vk::WHOLE_SIZE),
                vk::BufferMemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                    .dst_access_mask(vk::AccessFlags::SHADER_READ)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .buffer(vk_b)
                    .offset(0)
                    .size(vk::WHOLE_SIZE),
            ];
            shared.device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &[],
                &buf_barriers,
                &[],
            );

            shared
                .device
                .cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipeline);
            shared.device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                pipeline_layout,
                0,
                &[desc_set],
                &[],
            );
            shared.device.cmd_push_constants(
                cmd,
                pipeline_layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                &push_bytes,
            );
            shared.device.cmd_dispatch(cmd, groups_x, groups_y, 1);
        })?;

        // ── download C ─────────────────────────────────────────────────────────
        let mut c_bytes = vec![0u8; mn4];
        self.download(buf_c.as_ref(), &mut c_bytes)?;
        let c: Vec<f32> = bytemuck::cast_slice(&c_bytes).to_vec();

        // ── free transient Vulkan objects ──────────────────────────────────────
        // buf_a / buf_b / buf_c drop here (VkBuffer + pool allocation freed); `tr` drops on
        // the way out and destroys the pool, pipeline, layouts and shader module — on this path and
        // on every early return above it.
        drop((buf_a, buf_b, buf_c));

        Ok(c)
    }

    /// The descriptor set of one [`Self::matmul_f32`] call, its three storage bindings written
    /// with `buffers` (A, B and C) and its pool registered in `tr`.
    ///
    /// # Safety
    ///
    /// `ds_layout` is a live layout of this device with a storage buffer at each of bindings 0 to
    /// 2, `tr` is this device's, and each of `buffers` is a live buffer of this device that
    /// outlives every use of the returned set.
    unsafe fn matmul_descriptor_set(
        &self,
        tr: &mut Transients<'_>,
        ds_layout: vk::DescriptorSetLayout,
        buffers: [vk::Buffer; 3],
    ) -> Result<vk::DescriptorSet> {
        let device = &self.shared.device;
        let [a, b, c] = buffers;

        let pool_sizes = [vk::DescriptorPoolSize {
            ty: vk::DescriptorType::STORAGE_BUFFER,
            descriptor_count: 3,
        }];
        // SAFETY: a live device and a create info that borrows only `pool_sizes`; `tr` destroys the
        // pool.
        let desc_pool = unsafe {
            device.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(1)
                    .pool_sizes(&pool_sizes),
                None,
            )
        }
        .map_err(|e| be(format!("create_descriptor_pool: {e}")))?;
        tr.desc_pool = desc_pool;
        // SAFETY: `desc_pool` was created above with room for one set of `ds_layout`'s three
        // storage buffers.
        let desc_set = unsafe {
            device
                .allocate_descriptor_sets(
                    &vk::DescriptorSetAllocateInfo::default()
                        .descriptor_pool(desc_pool)
                        .set_layouts(std::slice::from_ref(&ds_layout)),
                )
                .map_err(|e| be(format!("allocate_descriptor_sets: {e}")))?[0]
        };

        // ── update descriptor set ──────────────────────────────────────────────
        let buf_infos = [
            vk::DescriptorBufferInfo {
                buffer: a,
                offset: 0,
                range: vk::WHOLE_SIZE,
            },
            vk::DescriptorBufferInfo {
                buffer: b,
                offset: 0,
                range: vk::WHOLE_SIZE,
            },
            vk::DescriptorBufferInfo {
                buffer: c,
                offset: 0,
                range: vk::WHOLE_SIZE,
            },
        ];
        let writes = [
            vk::WriteDescriptorSet::default()
                .dst_set(desc_set)
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&buf_infos[0..1]),
            vk::WriteDescriptorSet::default()
                .dst_set(desc_set)
                .dst_binding(1)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&buf_infos[1..2]),
            vk::WriteDescriptorSet::default()
                .dst_set(desc_set)
                .dst_binding(2)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&buf_infos[2..3]),
        ];
        // SAFETY: `desc_set` is in no command buffer yet, and each buffer it names lives until the
        // caller's dispatch has been waited for.
        unsafe { device.update_descriptor_sets(&writes, &[]) };
        Ok(desc_set)
    }

    /// The shader module, layouts and pipeline of one [`Self::matmul_f32`] call, each registered
    /// in `tr` as it is created.
    fn matmul_pipeline(
        &self,
        tr: &mut Transients<'_>,
        spv: &[u32],
    ) -> Result<(vk::DescriptorSetLayout, vk::PipelineLayout, vk::Pipeline)> {
        let device = &self.shared.device;

        // ── shader module ──────────────────────────────────────────────────────
        // SAFETY: a live device; `spv` is a module the build script compiled.
        let shader_module = unsafe {
            device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(spv), None)
        }
        .map_err(|e| be(format!("create_shader_module: {e}")))?;
        tr.shader_module = shader_module;

        // ── descriptor set layout (3 storage buffers: A, B, C) ────────────────
        let ds_bindings = [
            vk::DescriptorSetLayoutBinding::default()
                .binding(0)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
            vk::DescriptorSetLayoutBinding::default()
                .binding(1)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
            vk::DescriptorSetLayoutBinding::default()
                .binding(2)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
        ];
        // SAFETY: a live device and a create info that borrows only `ds_bindings`.
        let ds_layout = unsafe {
            device.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&ds_bindings),
                None,
            )
        }
        .map_err(|e| be(format!("create_descriptor_set_layout: {e}")))?;
        tr.ds_layout = ds_layout;

        // ── pipeline layout (push constants: M, N, K as u32 = 12 bytes) ───────
        let push_range = vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .offset(0)
            .size(12);
        // SAFETY: a live device, the layout created above and a push range within the size every
        // Vulkan device guarantees.
        let pipeline_layout = unsafe {
            device.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(std::slice::from_ref(&ds_layout))
                    .push_constant_ranges(std::slice::from_ref(&push_range)),
                None,
            )
        }
        .map_err(|e| be(format!("create_pipeline_layout: {e}")))?;
        tr.pipeline_layout = pipeline_layout;

        // ── compute pipeline ───────────────────────────────────────────────────
        let entry_name = c"main";
        let stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(shader_module)
            .name(entry_name);
        // SAFETY: the module, the layout and the cache belong to this device and are alive, and the
        // workgroup was checked against the device's limits in `matmul_f32`.
        let pipeline = unsafe {
            device
                .create_compute_pipelines(
                    self.shared.pipeline_cache, // disk-persisted device cache (see pcache.rs)
                    &[vk::ComputePipelineCreateInfo::default()
                        .stage(stage)
                        .layout(pipeline_layout)],
                    None,
                )
                .map_err(|(_, e)| be(format!("create_compute_pipelines: {e}")))?[0]
        };
        tr.pipeline = pipeline;
        // A driver can return VK_SUCCESS with a VK_NULL_HANDLE pipeline (some ICDs use this to
        // signal a per-pipeline compile failure inside an otherwise-successful batch call). Using
        // that handle in a later vkCmdBindPipeline/vkCmdDispatch is how the segfault manifested —
        // check here and fail with a clear error instead of dereferencing garbage downstream.
        // Known issue: docs/known-issues.md, "ANV returns `VK_SUCCESS` with a null pipeline".
        if pipeline == vk::Pipeline::null() {
            return Err(be(
                "create_compute_pipelines: driver returned VK_SUCCESS with a null pipeline handle \
                 (matmul_f32)",
            ));
        }

        Ok((ds_layout, pipeline_layout, pipeline))
    }
}

#[cfg(test)]
mod tests {
    use super::checked_matmul_shape;

    /// Valid shapes resolve; overflowing products and u32-truncating dims Err instead of
    /// wrapping silently. Pure arithmetic — no GPU.
    #[test]
    fn checked_matmul_shape_guards_overflow() {
        // Ordinary shape resolves with the expected derived values.
        let (mk, kn, mn4, m32, n32, k32) = checked_matmul_shape(64, 128, 32).unwrap();
        assert_eq!((mk, kn, mn4), (64 * 128, 128 * 32, 64 * 32 * 4));
        assert_eq!((m32, n32, k32), (64, 32, 128));

        // m*k overflows usize.
        assert!(checked_matmul_shape(usize::MAX, 2, 1).is_err());
        // k*n overflows usize.
        assert!(checked_matmul_shape(1, usize::MAX, 2).is_err());
        // m*n*4 overflows even though m*n fits: pick m*n just above usize::MAX/4.
        let big = (usize::MAX / 4) + 1;
        assert!(checked_matmul_shape(big, 1, 1).is_err());

        // usize→u32 truncation of a dim that fits every product (on 64-bit targets).
        if (u32::MAX as usize) < usize::MAX {
            let over_u32 = (u32::MAX as usize) + 1;
            assert!(checked_matmul_shape(over_u32, 1, 1).is_err());
            assert!(checked_matmul_shape(1, 1, over_u32).is_err());
        }
    }
}
