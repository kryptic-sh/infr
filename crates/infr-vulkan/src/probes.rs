//! What is measured of a device as a backend is built: the kernel self-tests, the unified-memory
//! overflow type and the memory counts it reports.

use super::*;

mod facts;
mod kv_cost;

pub use facts::*;
pub use kv_cost::*;

/// The memory types `mp` reports. The count is the driver's, so it is held to the array's length.
pub fn reported_types(mp: &vk::PhysicalDeviceMemoryProperties) -> &[vk::MemoryType] {
    let n = (mp.memory_type_count as usize).min(vk::MAX_MEMORY_TYPES);
    &mp.memory_types[..n]
}

/// The memory heaps `mp` reports, held to the array's length as [`reported_types`] holds them.
pub fn reported_heaps(mp: &vk::PhysicalDeviceMemoryProperties) -> &[vk::MemoryHeap] {
    let n = (mp.memory_heap_count as usize).min(vk::MAX_MEMORY_HEAPS);
    &mp.memory_heaps[..n]
}

/// The UMA OVERFLOW memory type: a host-visible type on a NON-device-local heap. `None` on a
/// discrete GPU (never probed) and on any UMA part that doesn't expose one.
///
/// This is the other half of the unified-memory fix, and without it widening the budget is not
/// merely useless but actively harmful. `vram_info` budgets a UMA part against ALL heaps, but
/// The pool, asked for `Location::GpuOnly` (`heapr_vulkan::memory_type_for`), resolves it to the FIRST
/// DEVICE_LOCAL memory type and never falls back — so every allocation lands on the device-local
/// heap no matter how full it is. RADV does not enforce the heap size (a 41 GiB run of 1 GiB
/// allocations succeeded on a "21.47 GiB" heap), so nothing errors; the kernel simply can no longer
/// validate the buffer list and the next SUBMIT dies with "Not enough memory for command
/// submission" — a device-lost, i.e. exactly the silent-degradation failure the guard exists to
/// prevent, just moved later.
/// MEASURED on RAPHAEL_MENDOCINO with gemma-4-31B: weights + KV + activations cross the
/// device-local heap's 21.47 GiB and the guard sits there reporting 10.70 GiB "available" (which
/// is precisely heap 0's size — capacity nothing could reach) while the submit fails.
///
/// So the overflow must be PLACED, not just counted. On an APU heap 0 is the same DDR as the
/// synthetic device-local heap — the weights are read out of GTT either way (`mem_info_gtt_used`
/// accounts for them on both paths, under RADV) — so the spill moves no bytes out of DDR. That is
/// placement evidence, not a read-bandwidth measurement: under the AMD Windows driver the
/// host-visible types read at a fraction of the device-local one, so a spilled weight decodes
/// slower there (`docs/perf/vulkan-uma-memory.md`); RADV's read bandwidth per heap is not measured.
/// It is only on a DISCRETE card that the non-device-local heap means "across PCIe", which is why
/// this is probed for UMA parts alone.
#[cfg(test)]
pub fn probe_uma_overflow_type(mp: &vk::PhysicalDeviceMemoryProperties) -> Option<u32> {
    (0..reported_types(mp).len() as u32).find(|&i| {
        let t = mp.memory_types[i as usize];
        let heap = mp.memory_heaps[t.heap_index as usize];
        host_mappable(t.property_flags)
            && !t
                .property_flags
                .contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
            && !heap.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL)
    })
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl VulkanBackend {
    /// Declare round-to-nearest-even on f16 kernels only where the driver does not already do it.
    ///
    /// SPIR-V leaves f32→f16 conversion rounding to the implementation, and AMD's proprietary
    /// driver truncates on RDNA2 while rounding to nearest on RDNA3 (and Mesa RADV rounds to
    /// nearest on both). Declaring the mode everywhere it is supported was tried and is NOT
    /// neutral: on the RDNA3 card, whose conversions were already correct, it still moved a GPU
    /// golden — the declaration changes more than conversions. So the patch is armed only after a
    /// known-answer dispatch shows this device rounding some other way, and every device that
    /// already rounds correctly keeps the exact modules it had.
    ///
    /// The probe itself runs an UNPATCHED `store_f16` (the KV-cache store) built outside the kernel
    /// cache, so nothing it builds survives into the forward. A probe that cannot run leaves the
    /// driver's default in place and says so.
    pub(crate) fn arm_f16_rounding(&self, supported: bool) {
        if !supported {
            return; // the declaration would be invalid on this device; nothing to decide
        }
        match self.f16_conversion_rounds_to_nearest() {
            Ok(true) => {}
            Ok(false) => {
                self.shared.rte_f16.store(true, Ordering::Relaxed);
                tracing::info!(
                    "[infr] this driver truncates f32->f16 conversions by default — declaring \
                     round-to-nearest-even on every f16 kernel"
                );
            }
            Err(e) => tracing::warn!(
                "[infr] f16 rounding probe could not run ({e}) — f16 kernels keep this driver's \
                 default rounding, which may truncate"
            ),
        }
    }

    /// Convert two f32 values that sit 3/4 of an f16 ulp above ±1.0 through an unpatched
    /// `store_f16`, and report whether both came back rounded to nearest (up, away from 1.0) rather
    /// than truncated.
    fn f16_conversion_rounds_to_nearest(&self) -> Result<bool> {
        const THREE_QUARTER_ULP: f32 = 0.75 / 1024.0; // f16 has 10 fraction bits
        let input = [1.0 + THREE_QUARTER_ULP, -(1.0 + THREE_QUARTER_ULP)];
        let k = crate::ops::try_make_compute_kernel(
            &self.shared.device,
            self.shared.pipeline_cache,
            "store_f16_rounding_probe",
            crate::kernels::store_f16_spv(),
            2,
            16,
            None,
            self.shared.push_descriptor.is_some(),
            self.kernel_limits(),
            false,
            self.shared.wave64,
        )?;
        let run = || -> Result<bool> {
            let src = self.alloc(std::mem::size_of_val(&input), BufferUsage::Staging)?;
            let dst = self.alloc(input.len() * 2, BufferUsage::Readback)?;
            self.upload(src.as_ref(), bytemuck::cast_slice(&input))?;
            let vk_bufs = [
                as_vk_buf(src.as_ref())?.buffer,
                as_vk_buf(dst.as_ref())?.buffer,
            ];
            let binding = self.eager_bind(&k, &vk_bufs)?;
            // store_f16's push block: n, dst offset, src offset, ring cap (unused here).
            let push: [u32; 4] = [input.len() as u32, 0, 0, 0];
            let shared = &self.shared;
            // SAFETY: `cmd` is recording (`one_shot`, which waits for it); the pipeline, its layout
            // and the bound set are `k`'s on this device, and the buffers bound outlive the wait.
            // The push block is the size the kernel was built with.
            self.one_shot(|cmd| unsafe {
                shared
                    .device
                    .cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, k.pipeline);
                binding.bind(cmd, k.pipeline_layout);
                shared.device.cmd_push_constants(
                    cmd,
                    k.pipeline_layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    bytemuck::cast_slice(&push),
                );
                shared.device.cmd_dispatch(cmd, 1, 1, 1);
            })?;
            let mut got = [0u8; 4];
            self.download(dst.as_ref(), &mut got)?;
            let want: Vec<u8> = input
                .iter()
                .flat_map(|&v| half::f16::from_f32(v).to_bits().to_ne_bytes())
                .collect();
            Ok(got[..] == want[..])
        };
        let res = run();
        // A probe whose wait failed may still be running this pipeline (see `gpu_wait`).
        if !self.shared.poisoned() {
            // SAFETY: built above on this device and never cached; its only submissions were
            // waited for (a wait that failed poisons the backend), and `k` ends here.
            unsafe { crate::ops::destroy_compute_kernel(&self.shared.device, &k) };
        }
        res
    }

    /// The int8 coopmat accumulator layout the init-time probe recognised on this device, which
    /// picks the build of every int8 coopmat GEMM: `None` when the probe refused or never ran, and
    /// then nothing may dispatch one through the adapter (see
    /// [`Self::verify_i8_coopmat_layout`]).
    pub(crate) fn i8cm_layout(&self) -> Option<crate::caps::I8cmLayout> {
        self.shared.i8cm_layout.get().copied().flatten()
    }

    /// Whether the device reported the INT8-in / INT32-result `VK_NV_cooperative_vector` combo.
    pub(crate) fn coopvec_i8_i32(&self) -> bool {
        self.shared.coopvec_i8_i32
    }

    /// The layout whose int8 coopmat GEMM build the recorder dispatches: the probed one, else the
    /// RDNA3 build. The fallback only reaches a direct recorder caller that skips the adapter's
    /// gate, which is the resident-vs-streamed parity test: it compares two spellings of one
    /// build, which holds whatever the device's layout. Every production dispatch goes through
    /// [`Self::i8_coopmat_ready`] or [`Self::i8cm_kq_ready`], which need a probed layout.
    pub(crate) fn i8cm_build_layout(&self) -> crate::caps::I8cmLayout {
        self.i8cm_layout()
            .unwrap_or(crate::caps::I8cmLayout::Rdna3Interleaved)
    }

    /// The int8 cooperative-matrix GEMM tier is usable on this device: the hardware enumerates the
    /// SINT8 16x16x16 config, the caller opted in (`gemm.i8_coopmat_q8`), AND this driver was
    /// MEASURED to lay its accumulator fragment out in a layout the kernel has a build for (see
    /// [`Self::verify_i8_coopmat_layout`]). The adapter's dispatch gate reads exactly this.
    pub(crate) fn i8_coopmat_ready(&self) -> bool {
        self.tuning().int8_coopmat_allowed()
            && self.tuning().gemm_i8_coopmat_q8
            && self.i8cm_layout().is_some()
    }

    /// The int8 cooperative-matrix K-quant prefill GEMM (`native_gemm_i8cm_kq.comp`) may be
    /// dispatched: the accumulator-layout probe recognised the layout (the kernel descales
    /// in-fragment exactly like the Q8_0 one), and the `gemm_i8cm_kq.enabled` tuning parameter is
    /// on. Its generic default is off; the built-in table's `amd-proprietary-i8cm-kq` row turns it
    /// on under the AMD proprietary driver (`DriverId::AMD_PROPRIETARY`, which Linux AMDGPU-PRO
    /// reports as well as the Windows driver; only the Windows driver was measured, CHANGELOG),
    /// and `INFR_TUNE=gemm_i8cm_kq.enabled=false` turns it off. RADV stays on the f16 coopmat
    /// GEMM: this one lost prefill there (docs/kernel-tuning.md, `gemm_i8cm_kq.enabled`), int8
    /// coopmat hung an older Mesa (commit ad82a77), and the earlier Q8_0 int8 coopmat kernel lost
    /// to f16 on RDNA4 RADV (docs/perf/playbook.md). An RDNA4 card stays off under the AMD
    /// proprietary driver too (the `amd-proprietary-rdna4-i8cm-kq-off` row): the speedup was
    /// measured on RDNA3, and on RDNA4 under that driver only `Q2_0` has been measured, where this
    /// kernel is further from the CPU reference (same doc).
    pub(crate) fn i8cm_kq_ready(&self) -> bool {
        self.i8cm_kq_wanted() && self.i8cm_layout().is_some()
    }

    /// Whether the opt-in int8 cooperative-matrix batched-MoE expert GEMM
    /// (`native_gemm_i8cm_*_xp` / `_xp32`, gated on `moe.coopmat_experts` for `Q4_K`/`Q6_K`,
    /// `moe.coopmat_mxfp4` for `MXFP4` and `moe.coopmat_q5_0_q8_0` for `Q5_0`/`Q8_0`) may be
    /// dispatched for `dtype`.
    pub(crate) fn moe_i8cm_ready(&self, dtype: infr_core::DType) -> bool {
        self.tuning().int8_coopmat_allowed()
            && self.tuning().moe_coopmat_for(dtype)
            && self.i8cm_layout().is_some()
    }

    /// Whether this run could dispatch the K-quant int8 coopmat GEMM, before the layout probe.
    fn i8cm_kq_wanted(&self) -> bool {
        self.tuning().int8_coopmat_allowed() && self.tuning().i8cm_kq_enabled
    }

    /// Known-answer check of this driver's int8 coopmat accumulator fragment layout, run once at
    /// init when an int8 coopmat GEMM could be dispatched — and the ONLY thing standing between a
    /// driver that lays that fragment out differently and silently wrong GEMM results.
    ///
    /// `native_gemm_i8cm_q8_0.comp` and `native_gemm_i8cm_kq.comp` apply their per-block descale
    /// IN-FRAGMENT, reading `csub[i]` as one matrix element. `KHR_cooperative_matrix` fixes that
    /// mapping per IMPLEMENTATION, not across implementations, so each kernel has one build per
    /// layout it was written for ([`crate::caps::I8cmLayout`]). The tier is only armed once this
    /// device has multiplied two known matrices and its readback named one of those layouts, which
    /// then picks the build; any other layout leaves the tier OFF with a loud error, the one
    /// behaviour that cannot produce plausible wrong numbers on hardware nobody can test.
    ///
    /// Does nothing (and costs nothing) unless a tier is both enumerated and wanted (the Q8_0
    /// opt-in, or [`Self::i8cm_kq_wanted`]), so a run that could not use one pays no init
    /// dispatch.
    pub(crate) fn verify_i8_coopmat_layout(&self) {
        let wanted = self.tuning().int8_coopmat_allowed()
            && (self.tuning().gemm_i8_coopmat_q8
                || self.i8cm_kq_wanted()
                || self.tuning().moe_coopmat_experts
                || self.tuning().moe_coopmat_mxfp4
                || self.tuning().moe_coopmat_q5_0_q8_0);
        if !(self.shared.caps.i8_coopmat() && wanted) {
            return; // no int8 coopmat tier reachable this run — nothing to arm, nothing to check
        }
        match self.run_i8_coopmat_layout_probe() {
            Ok(out) => match crate::caps::check_i8_coopmat_layout(&out) {
                Ok(layout) => {
                    let _ = self.shared.i8cm_layout.set(Some(layout));
                    tracing::info!(
                        "[infr] int8 coopmat: accumulator fragment layout verified on this driver \
                         as {} — int8 coopmat GEMM tiers armed",
                        layout.name()
                    );
                }
                Err(why) => {
                    let _ = self.shared.i8cm_layout.set(None);
                    tracing::error!(
                        "[infr] int8 coopmat REFUSED: {why}. The int8 coopmat GEMMs would \
                         return plausible wrong numbers on this driver, so they stay off and the \
                         dp4a/coopmat-f16 tiers run instead."
                    );
                }
            },
            Err(e) => {
                let _ = self.shared.i8cm_layout.set(None);
                tracing::error!(
                    "[infr] int8 coopmat REFUSED: the accumulator layout probe could not run \
                     on this device ({e}) — the int8 coopmat GEMMs stay off."
                );
            }
        }
    }

    /// The 8x8x16 flash prefill may be dispatched: `attn_flash.cm8` engaged (the device has the
    /// tile and pins a subgroup of 8) and its accumulator layout was verified.
    pub(crate) fn attn_cm8_ready(&self) -> bool {
        self.tuning().flash_cm8
            && self.shared.caps.f16_coopmat_8x8()
            && self.shared.cm8_layout_ok.get() == Some(&true)
    }

    /// Check once at init that this driver lays an 8x8 f32 accumulator out as `attn_flash_cm8`
    /// reads it ([`crate::caps::check_cm8_layout`]). Does nothing unless `attn_flash.cm8` engaged;
    /// a refusal leaves prefill on `attn_nc_fa`, with an error that says why.
    pub(crate) fn verify_cm8_layout(&self) {
        if !(self.tuning().flash_cm8 && self.shared.caps.f16_coopmat_8x8()) {
            return;
        }
        let (a, b) = crate::caps::cm8_probe_inputs();
        let verdict = self
            .run_layout_probe(
                "coopmat_f32_layout_8x8",
                crate::kernels::coopmat_f32_layout_8x8_spv(),
                crate::caps::CM8_SUBGROUP,
                bytemuck::cast_slice(&a),
                bytemuck::cast_slice(&b),
                crate::caps::CM8_PROBE_WORDS,
            )
            .map_err(|e| format!("the probe could not run ({e})"))
            .and_then(|out| crate::caps::check_cm8_layout(&out));
        if let Err(why) = &verdict {
            tracing::error!(
                "[infr] attn_flash.cm8 REFUSED: {why}. The kernel would return plausible wrong \
                 numbers on this driver, so prefill attention stays on attn_nc_fa."
            );
        }
        let _ = self.shared.cm8_layout_ok.set(verdict.is_ok());
    }

    /// Dispatch `coopmat_i8_layout.comp` once and return its readback (see
    /// [`crate::caps::check_i8_coopmat_layout`] for what the words mean), at the subgroup of 32
    /// the kernel it probes for is pinned to: its lane->element arithmetic only holds there.
    fn run_i8_coopmat_layout_probe(&self) -> Result<Vec<i32>> {
        let (a, b) = crate::caps::frag_probe_inputs();
        self.run_layout_probe(
            "coopmat_i8_layout",
            crate::kernels::coopmat_i8_layout_spv(),
            32,
            bytemuck::cast_slice(&a),
            bytemuck::cast_slice(&b),
            crate::caps::FRAG_PROBE_WORDS,
        )
    }

    /// Dispatch the accumulator-layout probe `spv` once at a pinned `subgroup` over the operands
    /// `a` and `b`, and return the `words` it wrote. Built through the FALLIBLE kernel path and
    /// torn down immediately: a driver that refuses the pipeline for this coopmat config is
    /// answering the probe's question, not crashing the process.
    fn run_layout_probe(
        &self,
        name: &'static str,
        spv: &[u32],
        subgroup: u32,
        a: &[u8],
        b: &[u8],
        words: usize,
    ) -> Result<Vec<i32>> {
        let k = crate::ops::try_make_compute_kernel(
            &self.shared.device,
            self.shared.pipeline_cache,
            name,
            spv,
            3,
            0,
            // Pinned as the kernel it probes for is.
            Some(subgroup),
            self.shared.push_descriptor.is_some(),
            self.kernel_limits(),
            self.shared.rte_f16.load(Ordering::Relaxed),
            self.shared.wave64,
        )?;
        let run = || -> Result<Vec<i32>> {
            let abuf = self.alloc(a.len(), BufferUsage::Staging)?;
            let bbuf = self.alloc(b.len(), BufferUsage::Staging)?;
            self.upload(abuf.as_ref(), a)?;
            self.upload(bbuf.as_ref(), b)?;
            // Zero-initialised (the `alloc` calloc contract) — which is what makes an element the
            // device never writes detectable as a mismatch rather than as stale VRAM.
            let out = self.alloc(words * 4, BufferUsage::Readback)?;
            let vk_bufs = [
                as_vk_buf(abuf.as_ref())?.buffer,
                as_vk_buf(bbuf.as_ref())?.buffer,
                as_vk_buf(out.as_ref())?.buffer,
            ];
            let binding = self.eager_bind(&k, &vk_bufs)?;
            let shared = &self.shared;
            // SAFETY: `cmd` is recording (`one_shot`, which waits for it); the pipeline, its layout
            // and the bound set are `k`'s on this device, and the buffers bound outlive the wait.
            self.one_shot(|cmd| unsafe {
                shared
                    .device
                    .cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, k.pipeline);
                binding.bind(cmd, k.pipeline_layout);
                shared.device.cmd_dispatch(cmd, 1, 1, 1);
            })?;
            let mut bytes = vec![0u8; words * 4];
            self.download(out.as_ref(), &mut bytes)?;
            Ok(bytemuck::cast_slice(&bytes).to_vec())
        };
        let res = run();
        // A probe whose wait failed may still be running this pipeline (see `gpu_wait`).
        if !self.shared.poisoned() {
            // SAFETY: built above on this device and never cached; its only submissions were
            // waited for (a wait that failed poisons the backend), and `k` ends here.
            unsafe { crate::ops::destroy_compute_kernel(&self.shared.device, &k) };
        }
        res
    }
}
