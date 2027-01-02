//! Cross-device tensor-parallel P2P copy submission, bounded per-rank host fences, and
//! `VK_KHR_external_semaphore_fd` timeline semaphore primitives.
//!
//! [`crate::tp_allreduce::AllReduce`] (`AllReduceMode::P2pHostFence`) uses the bounded per-rank
//! `TpFence` primitives (`VulkanBackend::tp_create_fence`, `VulkanBackend::tp_wait_fence_slice`,
//! `VulkanBackend::tp_reset_fence`, `VulkanBackend::tp_submit_publish_fenced`) so every rank's
//! publish fence is waited on the host in slices before gathers are submitted, preventing pending
//! cross-device waits on a lost rank, then runs each rank's gather copies + ascending peer-order
//! f32 Add reduction in a single command buffer and single bounded fence wait via
//! `VulkanBackend::tp_gather_and_reduce`.
//!
//! Also hosts the `VK_KHR_external_semaphore_fd` timeline semaphore export/import primitives
//! mirroring [`crate::p2p`]:
//! * [`VulkanBackend::tp_export_timeline`] creates a timeline `VkSemaphore` with an `OPAQUE_FD`
//!   export handle and exports the fd (`vkGetSemaphoreFdKHR`).
//! * [`VulkanBackend::tp_import_timeline`] creates a timeline semaphore on the consumer and imports
//!   the (dup'd) fd (`vkImportSemaphoreFdKHR`, permanent) so it shares the producer's payload — a
//!   value signalled on the producer's semaphore is observed by the consumer's.
//! * [`VulkanBackend::tp_submit_copy_signal`] / [`VulkanBackend::tp_submit_copies_wait`] submit
//!   without a host wait using those timeline semaphores.

#[cfg(target_os = "windows")]
type RawFd = std::os::raw::c_int;
#[cfg(not(target_os = "windows"))]
use std::os::fd::RawFd;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use ash::vk;

use crate::tp_allreduce::wire_alloc_bytes;
use crate::{VulkanBackend, VulkanShared, as_own_vk_buf, be, check_extent};
use infr_core::backend::Buffer;
use infr_core::config::AllReduceDType;
use infr_core::error::{Error, Result};

/// A reusable host-visible fence owned by one rank's backend for bounded tensor-parallel
/// publish/gather waits. Leaked on drop when the backend is poisoned or the fence is still in
/// flight so a hung rank never has a pending fence destroyed under it.
pub(crate) struct TpFence {
    shared: Arc<VulkanShared>,
    fence: vk::Fence,
    in_flight: AtomicBool,
}

impl Drop for TpFence {
    fn drop(&mut self) {
        // A submit that never completed may still signal it (see `gpu_wait`).
        if !self.shared.poisoned() && !self.in_flight.load(Ordering::Acquire) {
            // SAFETY: not poisoned and not in flight, so no pending submit signals this fence.
            unsafe { self.shared.device.destroy_fence(self.fence, None) };
        }
    }
}

/// A timeline semaphore exported as an fd on the PRODUCER device. The producer signals a monotonic
/// value on it (per all-reduce); importers on other devices wait that value. Owns the semaphore + fd,
/// destroyed/closed on drop.
pub struct TpExportSemaphore {
    shared: Arc<VulkanShared>,
    sem: vk::Semaphore,
    /// The exported fd (OPAQUE_FD). Owned here; `dup`ed per import; closed on drop.
    fd: RawFd,
}

impl Drop for TpExportSemaphore {
    fn drop(&mut self) {
        // A submit that never completed may still wait on or signal it (see `gpu_wait`).
        if !self.shared.poisoned() {
            // SAFETY: not poisoned. That no pending submit uses the semaphore rests on the caller
            // waiting the queue idle before dropping it; nothing checks that.
            unsafe { self.shared.device.destroy_semaphore(self.sem, None) };
        }
        if self.fd >= 0 {
            // SAFETY: `fd` is this export's own descriptor, closed once, here.
            unsafe { libc::close(self.fd) };
        }
    }
}

/// A timeline semaphore on the CONSUMER device that shares a [`TpExportSemaphore`]'s payload (imported
/// from its fd). Waiting a value on it blocks until the producer signals that value.
pub struct TpImportSemaphore {
    shared: Arc<VulkanShared>,
    sem: vk::Semaphore,
}

impl Drop for TpImportSemaphore {
    fn drop(&mut self) {
        // A submit that never completed may still wait on or signal it (see `gpu_wait`).
        if !self.shared.poisoned() {
            // SAFETY: not poisoned. That no pending submit uses the semaphore rests on the caller
            // waiting the queue idle before dropping it; nothing checks that.
            unsafe { self.shared.device.destroy_semaphore(self.sem, None) };
        }
    }
}

impl VulkanBackend {
    /// Create a timeline semaphore on THIS device with an `OPAQUE_FD` export handle and export it as
    /// an fd, for [`tp_import_timeline`](Self::tp_import_timeline) on a peer.
    pub fn tp_export_timeline(&self) -> Result<TpExportSemaphore> {
        let ext = self
            .shared
            .external_semaphore_fd
            .as_ref()
            .ok_or_else(|| be("tp: this device has no VK_KHR_external_semaphore_fd"))?;
        let device = &self.shared.device;
        let ht = vk::ExternalSemaphoreHandleTypeFlags::OPAQUE_FD;

        let mut type_ci = vk::SemaphoreTypeCreateInfo::default()
            .semaphore_type(vk::SemaphoreType::TIMELINE)
            .initial_value(0);
        let mut export_ci = vk::ExportSemaphoreCreateInfo::default().handle_types(ht);
        let ci = vk::SemaphoreCreateInfo::default()
            .push_next(&mut type_ci)
            .push_next(&mut export_ci);
        // SAFETY: the create info and what it chains are locals, and `external_semaphore_fd` is
        // `Some` only with the timeline feature enabled.
        let sem = unsafe { device.create_semaphore(&ci, None) }
            .map_err(|e| be(format!("tp_export_timeline create_semaphore: {e}")))?;

        let get = vk::SemaphoreGetFdInfoKHR::default()
            .semaphore(sem)
            .handle_type(ht);
        // SAFETY: `sem` was just created exportable as `ht`, and the loader is this device's.
        let fd = match unsafe { ext.get_semaphore_fd(&get) } {
            Ok(fd) => fd,
            Err(e) => {
                // SAFETY: `sem` was just created and nothing uses it.
                unsafe { device.destroy_semaphore(sem, None) };
                return Err(be(format!("tp_export_timeline vkGetSemaphoreFdKHR: {e}")));
            }
        };
        Ok(TpExportSemaphore {
            shared: Arc::clone(&self.shared),
            sem,
            fd,
        })
    }

    /// Import `export`'s timeline payload on THIS device (a peer of the exporter): create a timeline
    /// semaphore and permanently import the (dup'd) fd, so a value the exporter signals is observed
    /// here. The `export` must outlive the returned import (it owns the fd).
    ///
    /// Returns the exact `VkResult` on rejection — a driver that refuses a cross-device OPAQUE_FD
    /// semaphore import is a valid hardware finding the caller reports and falls back to host-fence.
    pub fn tp_import_timeline(&self, export: &TpExportSemaphore) -> Result<TpImportSemaphore> {
        let ext = self
            .shared
            .external_semaphore_fd
            .as_ref()
            .ok_or_else(|| be("tp: this device has no VK_KHR_external_semaphore_fd"))?;
        let device = &self.shared.device;
        let ht = vk::ExternalSemaphoreHandleTypeFlags::OPAQUE_FD;

        let mut type_ci = vk::SemaphoreTypeCreateInfo::default()
            .semaphore_type(vk::SemaphoreType::TIMELINE)
            .initial_value(0);
        let ci = vk::SemaphoreCreateInfo::default().push_next(&mut type_ci);
        // SAFETY: the create info and `type_ci` are locals, and the timeline feature is enabled.
        let sem = unsafe { device.create_semaphore(&ci, None) }
            .map_err(|e| be(format!("tp_import_timeline create_semaphore: {e}")))?;

        // dup: a successful import CONSUMES the fd it is given, so hand Vulkan a copy and let the
        // export keep (and eventually close) the original.
        // SAFETY: `dup` only reads the descriptor table; a bad descriptor makes it return -1.
        let dup_fd: RawFd = unsafe { libc::dup(export.fd) };
        if dup_fd < 0 {
            // SAFETY: `sem` was just created and nothing uses it.
            unsafe { device.destroy_semaphore(sem, None) };
            return Err(be(format!(
                "tp_import_timeline dup(fd={}): {}",
                export.fd,
                std::io::Error::last_os_error()
            )));
        }
        let import = vk::ImportSemaphoreFdInfoKHR::default()
            .semaphore(sem)
            .handle_type(ht)
            .flags(vk::SemaphoreImportFlags::empty()) // permanent import (shared payload)
            .fd(dup_fd);
        // SAFETY: `sem` was just created on this device and `dup_fd` is a duplicate of a timeline
        // semaphore's export. The spec asks for an opaque descriptor's importer to be the same
        // physical device and driver as its exporter, which nothing here checks.
        match unsafe { ext.import_semaphore_fd(&import) } {
            Ok(()) => {}
            Err(e) => {
                // SAFETY: the failed import took neither the descriptor nor a use of the semaphore.
                unsafe {
                    libc::close(dup_fd);
                    device.destroy_semaphore(sem, None);
                };
                return Err(be(format!(
                    "tp_import_timeline vkImportSemaphoreFdKHR (cross-device OPAQUE_FD): {e}"
                )));
            }
        }
        Ok(TpImportSemaphore {
            shared: Arc::clone(&self.shared),
            sem,
        })
    }

    /// Record `src → dst` (`bytes`) into a one-time command buffer and submit it SIGNALLING `sem` to
    /// `value` (timeline), with NO `queue_wait_idle` — the copy runs async and the signal fires on its
    /// completion. Returns the command buffer, which the caller MUST keep alive until it frees it
    /// (after a later [`tp_queue_wait_idle`](Self::tp_queue_wait_idle)).
    pub fn tp_submit_copy_signal(
        &self,
        src: &dyn Buffer,
        dst: &dyn Buffer,
        bytes: usize,
        sem: &TpExportSemaphore,
        value: u64,
    ) -> Result<vk::CommandBuffer> {
        // Publish: copy into the exported buffer, then RELEASE its queue-family ownership to
        // QUEUE_FAMILY_EXTERNAL so the peer device may acquire + read it (the EXCLUSIVE external
        // buffer needs the ownership transfer — see `p2p.rs`).
        let cmd = self.tp_record_copies(&[(src, dst, bytes)], &[], &[dst])?;
        let cmds = [cmd];
        let sems = [sem.sem];
        let vals = [value];
        let mut tl = vk::TimelineSemaphoreSubmitInfo::default().signal_semaphore_values(&vals);
        let submit = vk::SubmitInfo::default()
            .command_buffers(&cmds)
            .signal_semaphores(&sems)
            .push_next(&mut tl);
        self.tp_submit_fenced(cmd, submit, None, "tp_submit_copy_signal")
    }

    /// Record all `copies` into one command buffer and submit it WAITING on each `(sem, value)` (at
    /// the TRANSFER stage) before the copies run, with NO `queue_wait_idle` — the waits are enforced
    /// GPU-side, so the host does not block on the producers. Returns the command buffer (free it
    /// after a later [`tp_queue_wait_idle`](Self::tp_queue_wait_idle)).
    pub fn tp_submit_copies_wait(
        &self,
        copies: &[(&dyn Buffer, &dyn Buffer, usize)],
        waits: &[(&TpImportSemaphore, u64)],
    ) -> Result<vk::CommandBuffer> {
        // Gather: ACQUIRE each imported (peer-exported) buffer from QUEUE_FAMILY_EXTERNAL before the
        // copies read it (the src side of every copy is a cross-device imported buffer).
        let acquire: Vec<&dyn Buffer> = copies.iter().map(|(s, _, _)| *s).collect();
        let cmd = self.tp_record_copies(copies, &acquire, &[])?;
        let cmds = [cmd];
        let wait_sems: Vec<vk::Semaphore> = waits.iter().map(|(s, _)| s.sem).collect();
        let wait_vals: Vec<u64> = waits.iter().map(|(_, v)| *v).collect();
        let wait_stages: Vec<vk::PipelineStageFlags> = waits
            .iter()
            .map(|_| vk::PipelineStageFlags::TRANSFER)
            .collect();
        let mut tl = vk::TimelineSemaphoreSubmitInfo::default().wait_semaphore_values(&wait_vals);
        let submit = vk::SubmitInfo::default()
            .command_buffers(&cmds)
            .wait_semaphores(&wait_sems)
            .wait_dst_stage_mask(&wait_stages)
            .push_next(&mut tl);
        self.tp_submit_fenced(cmd, submit, None, "tp_submit_copies_wait")
    }

    /// Create an unsignalled reusable fence for bounded tensor-parallel publish/gather waits.
    pub(crate) fn tp_create_fence(&self) -> Result<TpFence> {
        self.shared.live()?;
        // SAFETY: `device` is live and `FenceCreateInfo::default()` is unsignalled.
        let fence = unsafe {
            self.shared
                .device
                .create_fence(&vk::FenceCreateInfo::default(), None)
        }
        .map_err(|e| be(format!("tp_create_fence: {e}")))?;
        Ok(TpFence {
            shared: Arc::clone(&self.shared),
            fence,
            in_flight: AtomicBool::new(false),
        })
    }

    /// Wait up to `slice` for `fence`: `Ok(true)` if signalled, `Ok(false)` on `TIMEOUT`, or the
    /// raw `vk::Result` (such as `ERROR_DEVICE_LOST`).
    pub(crate) fn tp_wait_fence_slice(
        &self,
        fence: &TpFence,
        slice: Duration,
    ) -> std::result::Result<bool, vk::Result> {
        let ns = slice.as_nanos().min(u64::MAX as u128) as u64;
        // SAFETY: `fence.fence` is owned by `self.shared.device`.
        match unsafe { self.shared.device.wait_for_fences(&[fence.fence], true, ns) } {
            Ok(()) => {
                fence.in_flight.store(false, Ordering::Release);
                Ok(true)
            }
            Err(vk::Result::TIMEOUT) => Ok(false),
            Err(e) => Err(e),
        }
    }

    /// Reset a fence that just signalled so the next all-reduce can reuse it. A reset failure
    /// poisons this backend so the fence is never reused in a signalled state.
    pub(crate) fn tp_reset_fence(&self, fence: &TpFence, what: &str) -> Result<()> {
        // SAFETY: callers only reset a fence after `tp_wait_fence_slice` returned `Ok(true)`.
        if let Err(e) = unsafe { self.shared.device.reset_fences(&[fence.fence]) } {
            return Err(self.shared.poison_with(
                format!("resetting {what} fence failed: {e}"),
                None,
                e == vk::Result::ERROR_DEVICE_LOST,
            ));
        }
        Ok(())
    }

    /// Poison this backend after a failed or timed-out tensor-parallel fence wait.
    pub(crate) fn tp_poison_wait(
        &self,
        result: vk::Result,
        waited: Duration,
        bound_ns: Option<u64>,
        fence: &TpFence,
        what: &str,
    ) -> Error {
        self.shared
            .poison_wait(result, Some(waited), bound_ns, Some(fence.fence), what)
    }

    /// Record and submit a P2P publish copy (`src → dst`, releasing `dst` to
    /// `QUEUE_FAMILY_EXTERNAL`) signalling `fence`, with no host wait here.
    pub(crate) fn tp_submit_publish_fenced(
        &self,
        src: &dyn Buffer,
        dst: &dyn Buffer,
        bytes: usize,
        fence: &TpFence,
    ) -> Result<vk::CommandBuffer> {
        let cmd = self.tp_record_copies(&[(src, dst, bytes)], &[], &[dst])?;
        let cmds = [cmd];
        let submit = vk::SubmitInfo::default().command_buffers(&cmds);
        self.tp_submit_fenced(cmd, submit, Some(fence), "tp_submit_publish_fenced")
    }

    /// Record and execute a half-precision P2P publish: cast f32 `own` into packed f16/bf16
    /// `export`, release `export` to `QUEUE_FAMILY_EXTERNAL` (`COMPUTE_SHADER / SHADER_WRITE ->
    /// BOTTOM_OF_PIPE`), and wait on the recorder's bounded fence.
    pub(crate) fn tp_publish_cast(
        &self,
        own: &dyn Buffer,
        export: &dyn Buffer,
        elems: usize,
        wire_dtype: AllReduceDType,
    ) -> Result<()> {
        self.shared.live()?;
        if wire_dtype == AllReduceDType::F32 {
            return Err(be("tp_publish_cast: called with F32 wire dtype"));
        }
        let own_bytes = elems
            .checked_mul(4)
            .ok_or_else(|| be("tp_publish_cast: element count overflow"))?;
        let dst_bytes = wire_alloc_bytes(elems, wire_dtype)?;
        check_extent(
            "tp_publish_cast",
            "out of",
            own_bytes,
            as_own_vk_buf(&self.shared, own)?.size,
        )?;
        check_extent(
            "tp_publish_cast",
            "into",
            dst_bytes,
            as_own_vk_buf(&self.shared, export)?.size,
        )?;
        let rec = self.recorder()?;
        match wire_dtype {
            AllReduceDType::F32 => unreachable!("F32 rejected above"),
            AllReduceDType::F16 => rec.cast_f32_to_f16(own, export, elems),
            AllReduceDType::Bf16 => rec.cast_f32_to_bf16(own, export, elems),
        }
        rec.release_external_buffers(
            &[export],
            vk::PipelineStageFlags::COMPUTE_SHADER,
            vk::AccessFlags::SHADER_WRITE,
        )?;
        rec.finish()
    }

    /// Record and execute a half-precision cast (`own` f32 -> `dst` packed f16/bf16) for
    /// host-bounce staging before downloading the halved wire payload.
    pub(crate) fn tp_cast_to_wire(
        &self,
        own: &dyn Buffer,
        dst: &dyn Buffer,
        elems: usize,
        wire_dtype: AllReduceDType,
    ) -> Result<()> {
        self.shared.live()?;
        if wire_dtype == AllReduceDType::F32 {
            return Err(be("tp_cast_to_wire: called with F32 wire dtype"));
        }
        let own_bytes = elems
            .checked_mul(4)
            .ok_or_else(|| be("tp_cast_to_wire: element count overflow"))?;
        let dst_bytes = wire_alloc_bytes(elems, wire_dtype)?;
        check_extent(
            "tp_cast_to_wire",
            "out of",
            own_bytes,
            as_own_vk_buf(&self.shared, own)?.size,
        )?;
        check_extent(
            "tp_cast_to_wire",
            "into",
            dst_bytes,
            as_own_vk_buf(&self.shared, dst)?.size,
        )?;
        let rec = self.recorder()?;
        match wire_dtype {
            AllReduceDType::F32 => unreachable!("F32 rejected above"),
            AllReduceDType::F16 => rec.cast_f32_to_f16(own, dst, elems),
            AllReduceDType::Bf16 => rec.cast_f32_to_bf16(own, dst, elems),
        }
        rec.finish()
    }

    /// Record and execute P2P gather copies + ascending peer-order f32 Add reduction in a single
    /// command buffer and a single bounded fence wait:
    /// 1. Acquire every imported `src` buffer from `QUEUE_FAMILY_EXTERNAL` (`TOP_OF_PIPE ->
    ///    TRANSFER`, `TRANSFER_READ`).
    /// 2. Copy each `(src, dst, bytes)` into this rank's local scratch `dst`.
    /// 3. Barrier `TRANSFER_WRITE -> COMPUTE_SHADER / SHADER_READ` (emitted by `Recorder`'s hazard
    ///    tracker on the first `add`) and run `own += cast_to_f32(dst)` for each peer in `copies`
    ///    order (`add` for `F32`, `add_f16` for `F16`, `add_bf16` for `Bf16`).
    /// 4. Submit once and wait on the recorder's bounded fence (`Recorder::finish`).
    pub(crate) fn tp_gather_and_reduce(
        &self,
        copies: &[(&dyn Buffer, &dyn Buffer, usize)],
        own: &dyn Buffer,
        elems: usize,
        wire_dtype: AllReduceDType,
    ) -> Result<()> {
        self.shared.live()?;
        if copies.is_empty() {
            return Ok(());
        }
        let own_bytes = elems
            .checked_mul(4)
            .ok_or_else(|| be("tp_gather_and_reduce: element count overflow"))?;
        let scratch_bytes = wire_alloc_bytes(elems, wire_dtype)?;
        check_extent(
            "tp_gather_and_reduce",
            "in",
            own_bytes,
            as_own_vk_buf(&self.shared, own)?.size,
        )?;
        for &(src, dst, bytes) in copies {
            check_extent(
                "tp_gather_and_reduce",
                "out of",
                bytes,
                as_own_vk_buf(&self.shared, src)?.size,
            )?;
            let dst_size = as_own_vk_buf(&self.shared, dst)?.size;
            check_extent("tp_gather_and_reduce", "into", bytes, dst_size)?;
            check_extent("tp_gather_and_reduce", "from", scratch_bytes, dst_size)?;
        }
        let rec = self.recorder()?;
        let acquire: Vec<&dyn Buffer> = copies.iter().map(|(s, _, _)| *s).collect();
        rec.acquire_external_buffers(&acquire)?;
        for &(src, dst, bytes) in copies {
            rec.copy(src, 0, dst, 0, bytes);
        }
        for &(_, dst, _) in copies {
            match wire_dtype {
                AllReduceDType::F32 => rec.add(own, dst, own, elems),
                AllReduceDType::F16 => rec.add_f16(own, dst, own, elems),
                AllReduceDType::Bf16 => rec.add_bf16(own, dst, own, elems),
            }
        }
        rec.finish()
    }

    /// Record and execute the ascending peer-order f32 Add reduction (`own += cast_to_f32(scratch)`
    /// for each peer in `scratches`) in a single command buffer and a single bounded fence wait.
    pub(crate) fn tp_reduce_scratches(
        &self,
        scratches: &[&dyn Buffer],
        own: &dyn Buffer,
        elems: usize,
        wire_dtype: AllReduceDType,
    ) -> Result<()> {
        self.shared.live()?;
        if scratches.is_empty() {
            return Ok(());
        }
        let own_bytes = elems
            .checked_mul(4)
            .ok_or_else(|| be("tp_reduce_scratches: element count overflow"))?;
        let scratch_bytes = wire_alloc_bytes(elems, wire_dtype)?;
        check_extent(
            "tp_reduce_scratches",
            "in",
            own_bytes,
            as_own_vk_buf(&self.shared, own)?.size,
        )?;
        for &sc in scratches {
            check_extent(
                "tp_reduce_scratches",
                "from",
                scratch_bytes,
                as_own_vk_buf(&self.shared, sc)?.size,
            )?;
        }
        let rec = self.recorder()?;
        for &sc in scratches {
            match wire_dtype {
                AllReduceDType::F32 => rec.add(own, sc, own, elems),
                AllReduceDType::F16 => rec.add_f16(own, sc, own, elems),
                AllReduceDType::Bf16 => rec.add_bf16(own, sc, own, elems),
            }
        }
        rec.finish()
    }

    /// Shared submit path for `tp_submit_*`: serializes `self.shared.queue` via `submit_queue`,
    /// tracks `fence.in_flight`, and on submit error poisons on `DEVICE_LOST` before freeing `cmd`.
    fn tp_submit_fenced(
        &self,
        cmd: vk::CommandBuffer,
        submit: vk::SubmitInfo<'_>,
        fence: Option<&TpFence>,
        what: &str,
    ) -> Result<vk::CommandBuffer> {
        let vk_fence = fence.map_or(vk::Fence::null(), |f| {
            f.in_flight.store(true, Ordering::Release);
            f.fence
        });
        let res = {
            let _held = self.shared.submit_queue.hold();
            // SAFETY: `cmd` was recorded and ended above, `submit` and its chained structs are
            // live for this call, `vk_fence` is either null or an unsignalled fence of this
            // device, and `_held` keeps other `submit_queue` submits out.
            unsafe {
                self.shared
                    .device
                    .queue_submit(self.shared.queue, &[submit], vk_fence)
            }
        };
        if let Err(e) = res {
            if let Some(f) = fence {
                f.in_flight.store(false, Ordering::Release);
            }
            // Poison BEFORE freeing so `tp_free_cmds` leaks `cmd` on `ERROR_DEVICE_LOST` and frees
            // it on an ordinary submit error.
            let err = self.shared.submit_failed(e, what);
            // SAFETY: `cmd` is this backend's and the failed submit queued nothing; a lost device
            // has poisoned the backend.
            unsafe { self.tp_free_cmds(&[cmd]) };
            return Err(err);
        }
        Ok(cmd)
    }

    /// Host-fence PUBLISH copy (`src → export`) + a release of `export` to QUEUE_FAMILY_EXTERNAL,
    /// submitted and DRAINED (`queue_wait_idle`) here, freeing the command buffer on every path. The
    /// host-fence / pipeline transports use this (no external semaphore); the release still satisfies
    /// the EXCLUSIVE external buffer's ownership-transfer requirement.
    pub fn p2p_publish_copy(
        &self,
        src: &dyn Buffer,
        export: &dyn Buffer,
        bytes: usize,
    ) -> Result<()> {
        let cmd = self.tp_record_copies(&[(src, export, bytes)], &[], &[export])?;
        self.tp_submit_wait_free(cmd, "p2p_publish_copy")
    }

    /// Host-fence GATHER copy: ACQUIRE `imported` from QUEUE_FAMILY_EXTERNAL then copy
    /// `imported → dst`, submitted + drained here, freeing the command buffer on every path.
    pub fn p2p_gather_copy(
        &self,
        imported: &dyn Buffer,
        dst: &dyn Buffer,
        bytes: usize,
    ) -> Result<()> {
        let cmd = self.tp_record_copies(&[(imported, dst, bytes)], &[imported], &[])?;
        self.tp_submit_wait_free(cmd, "p2p_gather_copy")
    }

    /// Submit `cmd` with no semaphores, wait the queue idle, and free `cmd` — used by the host-fence
    /// barriered copies. Frees the command buffer on the submit-error path too (no leak).
    fn tp_submit_wait_free(&self, cmd: vk::CommandBuffer, what: &str) -> Result<()> {
        let cmds = [cmd];
        let submit = vk::SubmitInfo::default().command_buffers(&cmds);
        // SAFETY: `cmd` was recorded and ended by `tp_record_copies`; the queue's external
        // synchronisation is the caller's: this submit does not take `submit_queue`'s lock.
        let r = unsafe {
            self.shared
                .device
                .queue_submit(self.shared.queue, &[submit], vk::Fence::null())
        };
        if let Err(e) = r {
            let err = self.shared.submit_failed(e, what);
            // SAFETY: `cmd` is this backend's and the failed submit queued nothing; a lost
            // device has poisoned the backend.
            unsafe { self.tp_free_cmds(&[cmd]) };
            return Err(err);
        }
        // A failed wait leaves `cmd` to the GPU that may still be running it: leaked, not freed.
        self.tp_queue_wait_idle()?;
        // SAFETY: `cmd` is this backend's, freed only here, and the queue was just waited idle.
        unsafe { self.tp_free_cmds(&[cmd]) };
        Ok(())
    }

    /// Allocate + record a one-time command buffer that copies each `(src, dst, bytes)`, optionally
    /// wrapped in cross-device queue-family ownership transfers: each buffer in `acquire_external` is
    /// ACQUIRED from `QUEUE_FAMILY_EXTERNAL` before the copies (an imported peer buffer being read),
    /// and each in `release_external` is RELEASED to `QUEUE_FAMILY_EXTERNAL` after them (an exported
    /// buffer just written, handed to a peer). Not submitted here — the caller submits it with the
    /// semaphores/fence it wants. Frees the command buffer on any record error (no leak).
    fn tp_record_copies(
        &self,
        copies: &[(&dyn Buffer, &dyn Buffer, usize)],
        acquire_external: &[&dyn Buffer],
        release_external: &[&dyn Buffer],
    ) -> Result<vk::CommandBuffer> {
        // Every submit here records through this first: a poisoned backend records and submits
        // nothing (see `gpu_wait`).
        self.shared.live()?;
        // Same guard as `Backend::copy_buffer`, before anything is allocated or recorded: a region
        // past either end is a VUID violation, not an error the driver reports.
        for &(src, dst, bytes) in copies {
            check_extent(
                "tp_record_copies",
                "out of",
                bytes,
                as_own_vk_buf(&self.shared, src)?.size,
            )?;
            check_extent(
                "tp_record_copies",
                "into",
                bytes,
                as_own_vk_buf(&self.shared, dst)?.size,
            )?;
        }
        let device = &self.shared.device;
        let qf = self.shared.queue_family_index;
        let pool = *self.shared.cmd_pool.lock().expect("cmd_pool lock poisoned");
        // SAFETY: `pool` is this device's command pool; its external synchronisation is the
        // caller's (`VulkanShared::cmd_pool`).
        let cmd = unsafe {
            device.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1),
            )
        }
        .map_err(|e| be(format!("tp_record_copies allocate: {e}")))?[0];
        // Any record error past this point must free `cmd` before returning (else it leaks the pool).
        let record = || -> Result<()> {
            // SAFETY: `cmd` was just allocated; the barriers and regions are locals naming
            // `VkBuffer`s, each region checked against both sizes above. That the buffers are of
            // this device (its own or imported on it) is the caller's.
            unsafe {
                device
                    .begin_command_buffer(
                        cmd,
                        &vk::CommandBufferBeginInfo::default()
                            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                    )
                    .map_err(|e| be(format!("tp_record_copies begin: {e}")))?;
                // ── acquire imported peer buffers from EXTERNAL (before the reads) ────────────────
                let acquire_handles: Vec<vk::Buffer> = acquire_external
                    .iter()
                    .map(|b| Ok(as_own_vk_buf(&self.shared, *b)?.buffer))
                    .collect::<Result<Vec<_>>>()?;
                if !acquire_handles.is_empty() {
                    let barriers: Vec<vk::BufferMemoryBarrier> = acquire_handles
                        .iter()
                        .map(|&buffer| {
                            vk::BufferMemoryBarrier::default()
                                .src_access_mask(vk::AccessFlags::empty())
                                .dst_access_mask(vk::AccessFlags::TRANSFER_READ)
                                .src_queue_family_index(vk::QUEUE_FAMILY_EXTERNAL)
                                .dst_queue_family_index(qf)
                                .buffer(buffer)
                                .offset(0)
                                .size(vk::WHOLE_SIZE)
                        })
                        .collect();
                    device.cmd_pipeline_barrier(
                        cmd,
                        vk::PipelineStageFlags::TOP_OF_PIPE,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::DependencyFlags::empty(),
                        &[],
                        &barriers,
                        &[],
                    );
                }
                // ── ensure prior compute writes are visible to transfer reads of local sources ───
                let copy_srcs: Vec<(vk::Buffer, usize)> = copies
                    .iter()
                    .map(|&(src, _, bytes)| Ok((as_own_vk_buf(&self.shared, src)?.buffer, bytes)))
                    .collect::<Result<Vec<_>>>()?;
                if copies_need_compute_to_transfer_barrier(&copy_srcs, &acquire_handles) {
                    let mb = vk::MemoryBarrier::default()
                        .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                        .dst_access_mask(vk::AccessFlags::TRANSFER_READ);
                    device.cmd_pipeline_barrier(
                        cmd,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::DependencyFlags::empty(),
                        &[mb],
                        &[],
                        &[],
                    );
                }
                for &(src, dst, bytes) in copies {
                    // Vulkan rejects a 0-byte `vkCmdCopyBuffer` region
                    // (`VUID-VkBufferCopy-size-01988`).
                    if bytes == 0 {
                        continue;
                    }
                    let (s, d) = (
                        as_own_vk_buf(&self.shared, src)?,
                        as_own_vk_buf(&self.shared, dst)?,
                    );
                    let region = vk::BufferCopy {
                        src_offset: s.sub_offset as u64,
                        dst_offset: d.sub_offset as u64,
                        size: bytes as u64,
                    };
                    device.cmd_copy_buffer(cmd, s.buffer, d.buffer, &[region]);
                }
                // ── release exported buffers to EXTERNAL (after the writes) ───────────────────────
                if !release_external.is_empty() {
                    let barriers: Vec<vk::BufferMemoryBarrier> = release_external
                        .iter()
                        .map(|b| {
                            Ok(vk::BufferMemoryBarrier::default()
                                .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                                .dst_access_mask(vk::AccessFlags::empty())
                                .src_queue_family_index(qf)
                                .dst_queue_family_index(vk::QUEUE_FAMILY_EXTERNAL)
                                .buffer(as_own_vk_buf(&self.shared, *b)?.buffer)
                                .offset(0)
                                .size(vk::WHOLE_SIZE))
                        })
                        .collect::<Result<Vec<_>>>()?;
                    device.cmd_pipeline_barrier(
                        cmd,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                        vk::DependencyFlags::empty(),
                        &[],
                        &barriers,
                        &[],
                    );
                }
                device
                    .end_command_buffer(cmd)
                    .map_err(|e| be(format!("tp_record_copies end: {e}")))?;
            }
            Ok(())
        };
        if let Err(e) = record() {
            // SAFETY: `cmd` was allocated above and never submitted.
            unsafe { self.tp_free_cmds(&[cmd]) };
            return Err(e);
        }
        Ok(cmd)
    }

    /// Block until THIS device's queue is idle (a full memory barrier) — the single residual host
    /// wait per all-reduce, after which the summed partials in scratch are safe for the reduce
    /// dispatch to read. All the cross-device ordering already happened GPU-side on the semaphores.
    pub fn tp_queue_wait_idle(&self) -> Result<()> {
        self.shared
            .wait_queue_idle(&|| "tensor-parallel copies and their all-reduce".to_string())
    }

    /// Free command buffers returned by the semaphore-submit primitives (call only after their work
    /// has completed — i.e. after [`tp_queue_wait_idle`](Self::tp_queue_wait_idle)). A backend
    /// whose failed wait poisoned it leaks them instead: the GPU may still be running them.
    ///
    /// # Safety
    ///
    /// Each of `cmds` was allocated by this backend and not freed yet, and unless the backend is
    /// poisoned none of them is still pending execution.
    pub unsafe fn tp_free_cmds(&self, cmds: &[vk::CommandBuffer]) {
        if cmds.is_empty() || self.shared.poisoned() {
            return;
        }
        let pool = *self
            .shared
            .cmd_pool
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        // SAFETY: not poisoned, and the rest is this function's contract.
        unsafe { self.shared.device.free_command_buffers(pool, cmds) };
    }
}

/// Whether `tp_record_copies` must emit a `COMPUTE_SHADER (SHADER_WRITE) -> TRANSFER
/// (TRANSFER_READ)` memory barrier before its copies: true whenever at least one non-zero copy
/// reads a local buffer that was not just acquired from `QUEUE_FAMILY_EXTERNAL` (e.g. a P2P
/// publish reading a partial written by the preceding compute submit).
fn copies_need_compute_to_transfer_barrier(
    copy_srcs: &[(vk::Buffer, usize)],
    acquire_handles: &[vk::Buffer],
) -> bool {
    copy_srcs
        .iter()
        .any(|&(src, bytes)| bytes > 0 && !acquire_handles.contains(&src))
}

#[cfg(test)]
mod tests {
    use super::*;
    use ash::vk::Handle;

    #[test]
    fn compute_to_transfer_barrier_required_only_for_non_acquired_nonzero_copies() {
        let local = vk::Buffer::from_raw(1);
        let imp1 = vk::Buffer::from_raw(2);
        let imp2 = vk::Buffer::from_raw(3);

        // Publish: local source, no external acquire -> needs SHADER_WRITE -> TRANSFER_READ.
        assert!(copies_need_compute_to_transfer_barrier(
            &[(local, 1024)],
            &[]
        ));
        // Zero-byte copy is skipped by Vulkan -> no barrier needed.
        assert!(!copies_need_compute_to_transfer_barrier(&[(local, 0)], &[]));
        // Pure gather: every source is acquired from QUEUE_FAMILY_EXTERNAL -> no compute barrier.
        assert!(!copies_need_compute_to_transfer_barrier(
            &[(imp1, 1024), (imp2, 1024)],
            &[imp1, imp2],
        ));
        // Mixed batch with a local source -> needs compute barrier.
        assert!(copies_need_compute_to_transfer_barrier(
            &[(imp1, 1024), (local, 1024)],
            &[imp1],
        ));
        // Empty copy list -> no barrier needed.
        assert!(!copies_need_compute_to_transfer_barrier(&[], &[]));
    }
}
