//! One compute kernel's Vulkan objects: the type, building them and destroying them.

use crate::recorder::MAX_DISPATCH_BINDINGS;
use ash::vk;

use infr_core::error::Result;

#[cfg(doc)]
use crate::VulkanBackend;
use crate::be;
use crate::spec::{Constants, KernelParams, Shape};
use crate::subgroup::StagePin;

/// Cached, reusable compute objects for one kernel. All fields are Vulkan handles (Copy).
#[derive(Clone, Copy)]
pub struct ComputeKernel {
    /// The cache key passed to [`VulkanBackend::kernel`] — the INFR_PROF_OPS auto-label: every
    /// recorder dispatch stamps its timestamp with this name (no manual stamp calls).
    pub name: &'static str,
    pub shader: vk::ShaderModule,
    pub ds_layout: vk::DescriptorSetLayout,
    pub pipeline_layout: vk::PipelineLayout,
    pub pipeline: vk::Pipeline,
    pub n_buf: usize,
    pub push_size: u32,
    /// Hash of the SPIR-V this kernel was built from. The cache is keyed on `name` alone, so this
    /// lets [`VulkanBackend::kernel`]/[`VulkanBackend::kernel_sg`] debug-assert on a cache hit that
    /// the request's shader/layout matches the built one — a name reused with a different
    /// `spv`/`n_buf`/`push_size` would otherwise silently return a mismatched pipeline.
    pub spv_hash: u64,
    /// The subgroup pin the pipeline was created with, so a `DISPATCH_BASE` twin
    /// ([`VulkanBackend::dispatch_base_pipeline`]) is created the same way.
    pub pin: Option<StagePin>,
    /// With `name`, the kernel cache's key.
    pub params: Option<KernelParams>,
    /// What the pipeline was specialized with besides the pin: the twin takes it too.
    pub constants: Constants,
    /// The shader declares `gl_NumWorkGroups` (`spirv::reads_num_workgroups`): its grid may then
    /// be cut into ranges only under a convention the op states (`work::Split::WideGrid`).
    pub reads_num_workgroups: bool,
}

impl ComputeKernel {
    /// The stand-in [`VulkanBackend::kernel`] returns for a build that failed: every handle null.
    /// Nothing may bind it. The recorder records nothing for it and fails the recording with
    /// [`VulkanBackend::build_error`], and [`VulkanBackend::eager_bind`] returns that error. It
    /// is never cached, so the next request for the kernel builds again.
    pub(crate) fn unbuilt(name: &'static str, n_buf: usize, push_size: u32, shape: Shape) -> Self {
        Self {
            name,
            shader: vk::ShaderModule::null(),
            ds_layout: vk::DescriptorSetLayout::null(),
            pipeline_layout: vk::PipelineLayout::null(),
            pipeline: vk::Pipeline::null(),
            n_buf,
            push_size,
            spv_hash: 0,
            pin: None,
            params: shape.params(),
            constants: Constants::default(),
            reads_num_workgroups: false,
        }
    }

    /// Whether this is [`Self::unbuilt`]: a build that succeeds never has a null pipeline
    /// ([`try_make_compute_kernel`] refuses one).
    #[inline]
    pub(crate) fn is_unbuilt(&self) -> bool {
        self.pipeline == vk::Pipeline::null()
    }

    /// Whether a dispatch binding `buffers` buffers and pushing `push` bytes is this kernel's: a
    /// binding left unwritten or a push constant left unset is read by the shader as whatever
    /// happens to be there.
    pub(crate) fn check_call(
        &self,
        buffers: usize,
        push: usize,
    ) -> std::result::Result<(), String> {
        if self.n_buf > MAX_DISPATCH_BINDINGS {
            return Err(format!(
                "kernel {:?} declares {} buffers, and a dispatch binds at most \
                 {MAX_DISPATCH_BINDINGS}",
                self.name, self.n_buf
            ));
        }
        if buffers != self.n_buf {
            return Err(format!(
                "kernel {:?} takes {} buffers, not {buffers}",
                self.name, self.n_buf
            ));
        }
        if push != self.push_size as usize {
            return Err(format!(
                "kernel {:?} takes {} bytes of push constants, not {push}",
                self.name, self.push_size
            ));
        }
        Ok(())
    }
}

/// Cheap non-cryptographic hash of a kernel's SPIR-V words — only used to catch a `name` reused
/// with a different shader on a cache hit (see [`ComputeKernel::spv_hash`]). Computed once per
/// build; the request side is only hashed inside the `debug_assert!`, so release builds skip it.
pub fn hash_spv(spv: &[u32]) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    spv.hash(&mut h);
    h.finish()
}

/// Build one kernel's Vulkan objects, returning an error instead of aborting the process.
///
/// The kernel cache (`VulkanBackend::kernel_inner`) keeps an error for the recording that asked
/// for the kernel to return. Capability PROBES call this directly: a probe dispatched to find out
/// whether a device can honour a tier must be able to answer "no" (a driver that returns a null
/// pipeline for an unsupported coopmat config is exactly the case being probed for).
#[cfg_attr(feature = "profile", infr_prof::instrument)]
#[expect(
    clippy::too_many_arguments,
    reason = "each argument is a separate input of the pipeline's creation"
)]
pub fn try_make_compute_kernel(
    device: &ash::Device,
    pcache: vk::PipelineCache,
    name: &'static str,
    spv: &[u32],
    n_buf: usize,
    push_size: u32,
    shape: impl Into<Shape>,
    push_descriptor: bool,
    limits: crate::caps::KernelLimits,
    rte_f16: bool,
    wave64: bool,
) -> Result<ComputeKernel> {
    // The device's real `maxPushConstantsSize` — Vulkan only GUARANTEES 128 bytes, and every push
    // block here was sized against that floor by inspection. Checked before the layout is built so
    // an oversize block names itself instead of surfacing as a driver-side VUID.
    crate::caps::check_push_constant_size(name, push_size, limits.push_constants).map_err(be)?;
    // Same for the workgroup size the module runs, as specialized.
    let shape = shape.into();
    let constants = shape.constants(wave64, spv);
    crate::spec::check_constants_supplied(spv, &constants)
        .map_err(|e| be(format!("kernel {name:?}: {e}")))?;
    let pin = crate::caps::check_kernel_workgroup(name, spv, shape, wave64, &limits).map_err(be)?;
    // `spv` itself stays the kernel's identity (`spv_hash` below): the patch is a function of the
    // module and the device, so the same `spv` always builds the same pipeline here.
    let rte_patched = rte_f16.then(|| crate::spirv::with_rte_f16(spv)).flatten();
    let code = rte_patched.as_deref().unwrap_or(spv);
    // SAFETY: `device` is the caller's live device; `code` is SPIR-V the build compiled (one of
    // `crate::kernels`', or a test probe's `.spv` from the same `OUT_DIR`), patched only by
    // `spirv::with_rte_f16`, and outlives the call.
    let shader = unsafe {
        device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(code), None)
    }
    .map_err(|e| {
        be(format!(
            "create_shader_module failed for kernel {name:?}: {e} — recoverable driver/alloc \
             failure (e.g. OUT_OF_DEVICE_MEMORY) during kernel compile"
        ))
    })?;

    let bindings: Vec<vk::DescriptorSetLayoutBinding> = (0..n_buf)
        .map(|i| {
            vk::DescriptorSetLayoutBinding::default()
                .binding(i as u32)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE)
        })
        .collect();
    // PUSH_DESCRIPTOR_KHR: a set of this layout is bound via `cmd_push_descriptor_set`
    // (recorder/binding.rs, ops.rs `EagerBind::bind`), never `vkAllocateDescriptorSets` — the two
    // are mutually exclusive per the Vulkan spec, so `push_descriptor` must match how the caller
    // binds the kernel; one built without it is bound through an allocated set.
    let mut ds_ci = vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings);
    if push_descriptor {
        ds_ci = ds_ci.flags(vk::DescriptorSetLayoutCreateFlags::PUSH_DESCRIPTOR_KHR);
    }
    // SAFETY: `device` is the backend's, alive as long as the `&ash::Device` borrow, and the create
    // info is made of locals that outlive the call.
    let ds_layout = match unsafe { device.create_descriptor_set_layout(&ds_ci, None) } {
        Ok(l) => l,
        Err(e) => {
            // SAFETY: `shader` was created on `device` above and nothing uses it yet.
            unsafe { device.destroy_shader_module(shader, None) };
            return Err(be(format!(
                "create_descriptor_set_layout failed for kernel {name:?}: {e} — recoverable \
                 driver/alloc failure (e.g. OUT_OF_DEVICE_MEMORY) during kernel compile"
            )));
        }
    };

    let mut plinfo =
        vk::PipelineLayoutCreateInfo::default().set_layouts(std::slice::from_ref(&ds_layout));
    let push_range = vk::PushConstantRange::default()
        .stage_flags(vk::ShaderStageFlags::COMPUTE)
        .offset(0)
        .size(push_size);
    if push_size > 0 {
        plinfo = plinfo.push_constant_ranges(std::slice::from_ref(&push_range));
    }
    // SAFETY: `device` is the backend's, alive as long as the `&ash::Device` borrow, and the create
    // info is made of locals that outlive the call.
    let pipeline_layout = match unsafe { device.create_pipeline_layout(&plinfo, None) } {
        Ok(l) => l,
        Err(e) => {
            // SAFETY: both were created on `device` above and nothing uses them yet.
            unsafe {
                device.destroy_descriptor_set_layout(ds_layout, None);
                device.destroy_shader_module(shader, None);
            }
            return Err(be(format!(
                "create_pipeline_layout failed for kernel {name:?}: {e} — recoverable driver/alloc \
                 failure (e.g. OUT_OF_DEVICE_MEMORY) during kernel compile"
            )));
        }
    };

    // Everything built so far, for the error paths below (nothing else may return early past here
    // without releasing them).
    // SAFETY: the three were created on `device` above; the closure runs only on the error paths
    // below, before a `ComputeKernel` hands them to anyone.
    let undo = |device: &ash::Device| unsafe {
        device.destroy_pipeline_layout(pipeline_layout, None);
        device.destroy_descriptor_set_layout(ds_layout, None);
        device.destroy_shader_module(shader, None);
    };
    let pipeline = match create_pipeline(
        device,
        pcache,
        shader,
        pipeline_layout,
        pin,
        &constants,
        vk::PipelineCreateFlags::empty(),
    ) {
        Ok(p) => p,
        Err(e) => {
            undo(device);
            return Err(pipeline_error(name, e));
        }
    };
    // A driver can return VK_SUCCESS with a VK_NULL_HANDLE pipeline (observed as the root cause of
    // a segfault on Intel/Mesa ANV: a coopmat pipeline whose tile size the device doesn't support).
    // Binding/dispatching that handle later is the actual crash — fail loudly HERE instead, with
    // the offending kernel named, rather than deref garbage downstream.
    // Known issue: docs/known-issues.md, "ANV returns `VK_SUCCESS` with a null pipeline".
    if pipeline == vk::Pipeline::null() {
        undo(device);
        return Err(be(format!(
            "create_compute_pipelines returned VK_SUCCESS with a null pipeline handle for kernel \
             {name:?} — likely an unsupported coopmat/subgroup config that slipped past capability \
             detection"
        )));
    }

    Ok(ComputeKernel {
        name,
        shader,
        ds_layout,
        pipeline_layout,
        pipeline,
        n_buf,
        push_size,
        spv_hash: hash_spv(spv),
        pin,
        params: shape.params(),
        constants,
        reads_num_workgroups: crate::spirv::reads_num_workgroups(spv),
    })
}

/// Why `vkCreateComputePipelines` failed for kernel `name`. Running out of memory says nothing
/// about the kernel; anything else most likely means the device cannot run it.
fn pipeline_error(name: &str, e: vk::Result) -> infr_core::error::Error {
    let what = match e {
        vk::Result::ERROR_OUT_OF_HOST_MEMORY | vk::Result::ERROR_OUT_OF_DEVICE_MEMORY => {
            "out of memory while compiling it"
        }
        _ => {
            "a device whose coopmat/subgroup config doesn't match this kernel should have been \
             filtered out by capability detection before reaching here"
        }
    };
    be(format!(
        "create_compute_pipelines failed for kernel {name:?}: {e} — {what}"
    ))
}

/// Create one compute pipeline of `shader` under `layout`: specialized with `constants`
/// (`(constant_id, value)`, [`Shape::constants`]), the subgroup `pin`, and `flags`. Shared by a
/// kernel's own pipeline and its `DISPATCH_BASE` twin, so the two can only differ by `flags`.
pub fn create_pipeline(
    device: &ash::Device,
    pcache: vk::PipelineCache,
    shader: vk::ShaderModule,
    layout: vk::PipelineLayout,
    pin: Option<StagePin>,
    constants: &[(u32, u32)],
    flags: vk::PipelineCreateFlags,
) -> std::result::Result<vk::Pipeline, vk::Result> {
    let entry = c"main";
    let mut req_sz =
        vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default().required_subgroup_size(0);
    let mut stage = vk::PipelineShaderStageCreateInfo::default()
        .stage(vk::ShaderStageFlags::COMPUTE)
        .module(shader)
        .name(entry);
    // Every constant is one 32-bit word, a `bool` as a `VkBool32`.
    let entries: Vec<vk::SpecializationMapEntry> = constants
        .iter()
        .enumerate()
        .map(|(i, &(id, _))| {
            vk::SpecializationMapEntry::default()
                .constant_id(id)
                .offset((i * std::mem::size_of::<u32>()) as u32)
                .size(std::mem::size_of::<u32>())
        })
        .collect();
    let data: Vec<u8> = constants
        .iter()
        .flat_map(|&(_, v)| v.to_ne_bytes())
        .collect();
    let spec = vk::SpecializationInfo::default()
        .map_entries(&entries)
        .data(&data);
    if !constants.is_empty() {
        stage = stage.specialization_info(&spec);
    }
    if let Some(pin) = pin {
        stage = pin_stage(stage, pin, &mut req_sz);
    }
    // SAFETY: `shader` and `layout` are live objects of `device`: the callers pass the ones
    // `try_make_compute_kernel` has just made or those of a cached kernel, which only
    // `VulkanShared::drop` destroys. `pcache` is null or that device's cache, which Vulkan
    // synchronises itself. Every pointer in the create info is to a local above.
    unsafe {
        device.create_compute_pipelines(
            pcache, // disk-persisted device cache (see pcache.rs); null = caching off
            &[vk::ComputePipelineCreateInfo::default()
                .flags(flags)
                .stage(stage)
                .layout(layout)],
            None,
        )
    }
    .map(|p| p[0])
    .map_err(|(_, e)| e)
}

/// `stage` with `pin` on it: the full-subgroups flag, and `required` filled in and chained where
/// the pin has a size to require.
fn pin_stage<'a>(
    mut stage: vk::PipelineShaderStageCreateInfo<'a>,
    pin: StagePin,
    required: &'a mut vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo<'_>,
) -> vk::PipelineShaderStageCreateInfo<'a> {
    if pin.full() {
        stage = stage.flags(vk::PipelineShaderStageCreateFlags::REQUIRE_FULL_SUBGROUPS);
    }
    if let Some(size) = pin.required_size() {
        required.required_subgroup_size = size;
        stage = stage.push_next(required);
    }
    stage
}

/// Destroy `k`'s Vulkan objects.
///
/// # Safety
/// - `k` was built on `device`, and no submission still pending uses it.
/// - `k` and its copies are not used, or destroyed again, after this.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub unsafe fn destroy_compute_kernel(device: &ash::Device, k: &ComputeKernel) {
    // SAFETY: the caller's.
    unsafe {
        device.destroy_pipeline(k.pipeline, None);
        device.destroy_pipeline_layout(k.pipeline_layout, None);
        device.destroy_descriptor_set_layout(k.ds_layout, None);
        device.destroy_shader_module(k.shader, None);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_stage_chains_a_size_only_for_a_pin_that_requires_one() {
        use crate::subgroup::SubgroupPin;

        for full in [false, true] {
            let flags = if full {
                vk::PipelineShaderStageCreateFlags::REQUIRE_FULL_SUBGROUPS
            } else {
                vk::PipelineShaderStageCreateFlags::empty()
            };
            // `None`: compute can require a size. `Some(64)`: the device's only width.
            for unrequired in [None, Some(64)] {
                let pin = SubgroupPin { size: 64, full }
                    .for_stage(unrequired)
                    .unwrap();
                let mut required = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default();
                let at = std::ptr::from_ref(&required).cast::<std::ffi::c_void>();
                let stage = pin_stage(Default::default(), pin, &mut required);
                assert_eq!(stage.flags, flags);
                if unrequired.is_some() {
                    assert!(stage.p_next.is_null());
                } else {
                    assert_eq!(stage.p_next, at);
                    assert_eq!(required.required_subgroup_size, 64);
                }
            }
        }
    }

    #[test]
    fn a_call_that_is_not_the_kernels_is_refused() {
        let k = ComputeKernel::unbuilt("k", 2, 16, Shape::Driver);
        assert!(k.check_call(2, 16).is_ok());
        for (buffers, push) in [(1, 16), (3, 16), (2, 12), (2, 20), (2, 0)] {
            assert!(k.check_call(buffers, push).is_err(), "{buffers} {push}");
        }
        let wide = MAX_DISPATCH_BINDINGS + 1;
        let k = ComputeKernel::unbuilt("wide", wide, 0, Shape::Driver);
        assert!(k.check_call(wide, 0).is_err());
    }
}
