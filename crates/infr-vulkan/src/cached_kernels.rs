//! The backend's map of built kernels, and the `DISPATCH_BASE` twins of their pipelines.

use ash::vk;

use infr_core::error::Result;

use crate::compute_kernel::{ComputeKernel, create_pipeline, hash_spv, try_make_compute_kernel};
use crate::spec::{KernelParams, Shape};
use crate::{VulkanBackend, be};

/// The outcome of creating kernel `name`'s `DISPATCH_BASE` twin as an error the forward can
/// return: a Vulkan failure, or a null handle reported as success, is refused alike.
fn twin_pipeline(
    name: &str,
    built: std::result::Result<vk::Pipeline, vk::Result>,
) -> Result<vk::Pipeline> {
    match built {
        Ok(p) if p != vk::Pipeline::null() => Ok(p),
        other => Err(be(format!(
            "creating the DISPATCH_BASE twin of kernel {name:?} failed ({other:?}) although its own pipeline was created from the same module"
        ))),
    }
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl VulkanBackend {
    /// Fetch-or-build a named kernel from precompiled SPIR-V (build-compiled GLSL → `.spv`).
    pub(crate) fn kernel(
        &self,
        name: &'static str,
        spv: &[u32],
        n_buf: usize,
        push_size: u32,
    ) -> ComputeKernel {
        self.kernel_inner(name, spv, n_buf, push_size, Shape::Driver)
    }

    /// Like `kernel`, but pins the pipeline's subgroup size (coopmat needs wave32 on RDNA3).
    /// A size of `0` means "no subgroup requirement" (treated like [`Self::kernel`]) — a caller
    /// that passes 0 by mistake would otherwise build an invalid `RequiredSubgroupSizeCreateInfo`.
    pub(crate) fn kernel_sg(
        &self,
        name: &'static str,
        spv: &[u32],
        n_buf: usize,
        push_size: u32,
        sg_size: u32,
    ) -> ComputeKernel {
        self.kernel_inner(
            name,
            spv,
            n_buf,
            push_size,
            (sg_size > 0).then_some(sg_size).into(),
        )
    }

    /// Like `kernel`, for a `params.glsl` kernel specialized to `params`. Each value of `params`
    /// is its own pipeline in the cache.
    pub(crate) fn kernel_params(
        &self,
        name: &'static str,
        spv: &[u32],
        n_buf: usize,
        push_size: u32,
        params: KernelParams,
    ) -> ComputeKernel {
        self.kernel_inner(name, spv, n_buf, push_size, Shape::Params(params))
    }

    /// Shared fetch-or-build for [`Self::kernel`], [`Self::kernel_sg`] and
    /// [`Self::kernel_params`]. The build runs UNDER the cache lock so exactly one thread compiles
    /// a given `name` on concurrent first use — the old lock→get→unlock→compile→lock→insert had
    /// two racing threads both build the full shader and pipeline and the second `insert`
    /// overwrite (and leak for process life) the first's Vulkan objects.
    ///
    /// A build that fails (out of device memory, a driver error, a refused workgroup) returns
    /// [`ComputeKernel::unbuilt`] and keeps the error for [`Self::build_error`], so the call
    /// sites stay infallible and the recording that uses the kernel returns the error. Nothing
    /// is cached: a later request builds again.
    fn kernel_inner(
        &self,
        name: &'static str,
        spv: &[u32],
        n_buf: usize,
        push_size: u32,
        shape: Shape,
    ) -> ComputeKernel {
        let mut map = self.shared.kernels.lock().expect("kernel cache poisoned");
        let cached = map.get(name).and_then(|m| m.get(&shape.params())).copied();
        let built = cached.is_none();
        let k = match cached {
            Some(k) => k,
            None => match self.build_kernel(name, spv, n_buf, push_size, shape) {
                Ok(k) => *map
                    .entry(name)
                    .or_default()
                    .entry(shape.params())
                    .or_insert(k),
                Err(e) => {
                    drop(map);
                    let why = match e {
                        infr_core::error::Error::Backend(why) => why,
                        other => other.to_string(),
                    };
                    self.shared
                        .build_errors
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .insert((name, shape.params()), why);
                    return ComputeKernel::unbuilt(name, n_buf, push_size, shape);
                }
            },
        };
        drop(map);
        self.shared
            .used_kernels
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(name);
        if built {
            // One line per pipeline this backend creates, with what it was created with, so two
            // builds' kernel sets can be compared (`RUST_LOG=infr_vulkan::kernels=debug`).
            tracing::debug!(
                target: "infr_vulkan::kernels",
                "kernel built: {name} sg={} n_buf={n_buf} push={push_size} params={:?}",
                k.pin.map_or_else(|| "-".to_string(), |p| p.width().to_string()),
                shape.params(),
            );
            self.shared.persist_pipeline_cache(); // new pipeline -> debounced disk save
        } else {
            // Cache HIT: the cache is keyed on `name` alone, so a name reused with a different
            // shader/layout would silently hand back a mismatched pipeline (VUID/UB). Fail loudly
            // in debug instead. The spv hash is only computed on this hit path in debug builds.
            debug_assert_eq!(
                k.n_buf, n_buf,
                "kernel {name:?} cached with n_buf={} but re-requested with n_buf={n_buf}",
                k.n_buf
            );
            debug_assert_eq!(
                k.push_size, push_size,
                "kernel {name:?} cached with push_size={} but re-requested with push_size={push_size}",
                k.push_size
            );
            debug_assert_eq!(
                k.spv_hash,
                hash_spv(spv),
                "kernel {name:?} cached from a different SPIR-V than this request — a name reused \
                 across two distinct shaders returns a mismatched pipeline"
            );
        }
        k
    }

    /// [`try_make_compute_kernel`] on this backend's device and settings.
    fn build_kernel(
        &self,
        name: &'static str,
        spv: &[u32],
        n_buf: usize,
        push_size: u32,
        shape: Shape,
    ) -> Result<ComputeKernel> {
        #[cfg(test)]
        if crate::TEST_KERNEL_FAIL.with(std::cell::Cell::get) == Some(name) {
            crate::TEST_KERNEL_FAILED_BUILDS.with(|n| n.set(n.get() + 1));
            if crate::TEST_STOP_AT_KERNEL_FAIL.with(std::cell::Cell::get) {
                infr_core::shutdown::request_shutdown(15);
            }
            let params = shape.params();
            return Err(be(format!(
                "planted build failure of kernel {name:?} {params:?}"
            )));
        }
        try_make_compute_kernel(
            &self.shared.device,
            self.shared.pipeline_cache,
            name,
            spv,
            n_buf,
            push_size,
            shape,
            self.shared.push_descriptor.is_some(),
            self.kernel_limits(),
            self.shared
                .rte_f16
                .load(std::sync::atomic::Ordering::Relaxed),
            self.shared.wave64,
        )
    }

    /// Why the build of the kernel `k` stands in for failed ([`ComputeKernel::unbuilt`]).
    pub(crate) fn build_error(&self, k: &ComputeKernel) -> infr_core::error::Error {
        let errors = self
            .shared
            .build_errors
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let why = errors
            .get(&(k.name, k.params))
            .map_or("no error was kept", String::as_str);
        be(why)
    }

    /// The twin of `k`'s pipeline created with `VK_PIPELINE_CREATE_DISPATCH_BASE_BIT`, which
    /// `vkCmdDispatchBase` with a non-zero base requires: the same shader module, layout,
    /// specialization and subgroup pin, so it runs the same code. Built on first use and cached by
    /// kernel name and parameters; only a dispatch the work bound cuts into ranges ever asks for
    /// one, so a device that never cuts creates none and its kernels' own pipelines are untouched.
    pub(crate) fn dispatch_base_pipeline(&self, k: &ComputeKernel) -> Result<vk::Pipeline> {
        let key = (k.name, k.params);
        let mut map = self
            .shared
            .base_pipelines
            .lock()
            .expect("base pipeline cache poisoned");
        if let Some(&p) = map.get(&key) {
            return Ok(p);
        }
        let build = || {
            #[cfg(test)]
            if crate::TEST_TWIN_BUILD_FAIL.with(std::cell::Cell::get) {
                return Err(vk::Result::ERROR_OUT_OF_HOST_MEMORY);
            }
            create_pipeline(
                &self.shared.device,
                self.shared.pipeline_cache,
                k.shader,
                k.pipeline_layout,
                k.pin,
                &k.constants,
                vk::PipelineCreateFlags::DISPATCH_BASE,
            )
        };
        let p = twin_pipeline(k.name, build())?;
        map.insert(key, p);
        drop(map);
        self.shared.persist_pipeline_cache();
        Ok(p)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ash::vk::Handle;

    #[test]
    fn a_failed_dispatch_base_twin_is_an_error_not_a_panic() {
        let err = twin_pipeline("rope", Err(vk::Result::ERROR_OUT_OF_HOST_MEMORY))
            .expect_err("a Vulkan failure must be returned");
        assert!(
            err.to_string()
                .contains("DISPATCH_BASE twin of kernel \"rope\"")
        );
        // A null handle reported as success is refused too.
        assert!(twin_pipeline("rope", Ok(vk::Pipeline::null())).is_err());
        let live = vk::Pipeline::from_raw(1);
        assert_eq!(twin_pipeline("rope", Ok(live)).unwrap(), live);
    }
}
