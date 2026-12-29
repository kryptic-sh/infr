//! Where the LM head writes the logits the host reads.
//!
//! The host reads logits from a `Readback` buffer. Where the allocator placed that buffer in
//! mapped device-local memory, the LM head writes it directly; of the devices measured that is the
//! Intel Xe1 iGPU only (the Raphael iGPU's `Readback` is not mapped device-local, so `auto` copies
//! there, at no measured cost), since the allocator puts `Readback` in host-cached memory wherever
//! such a type exists, which on a discrete card is system memory whether or not it has a resizable
//! BAR. On a discrete card the LM head's many small writes cross the bus and cost far more than
//! the head itself, so a session's decode row ([`HostLogits::session_row`]) gives the head a
//! device-local buffer instead and the row crosses in one bulk copy, only on a step whose logits
//! the host reads.
//! On host-sampled decode steps, the runner appends an in-graph `Op::Copy` from
//! [`HostLogits::target`] into [`HostLogits::host_copy_target`] so the transfer runs inside the
//! forward command buffer (no second submit or fence wait), and reads the result with
//! [`HostLogits::read_copied`]. Every other reader goes through [`HostLogits::read`], which
//! performs the copy itself so a reader cannot skip the copy and read an earlier step's logits.

use anyhow::{Result, anyhow};
use infr_core::backend::{Backend, Buffer, BufferUsage};

/// A logits output the host may read: the buffer the LM head writes ([`Self::target`]) and the
/// host-visible buffer [`Self::read`] reads it through.
pub struct HostLogits {
    /// The host-visible copy, the only buffer the host reads.
    host: Box<dyn Buffer>,
    /// The device-local buffer the LM head writes when `host` is not device-local memory.
    dev: Option<Box<dyn Buffer>>,
    /// Shared by a session's decode row and its forks' ([`Self::fork_row`]), so each can tell how
    /// many of them are alive on the backend ([`Self::live_rows`]).
    family: std::sync::Arc<()>,
}

impl HostLogits {
    /// A session's decode row of `bytes` on `be`: written directly when the `Readback` buffer it
    /// allocates is mapped device-local memory (`infr_vulkan::mapped_device_local`) or the
    /// device's `logits.decode_row` tuning is `direct`, otherwise through a device-local buffer.
    /// A buffer that is not a plain Vulkan one is written directly: a CPU or Metal buffer has no
    /// such distinction, and a multi-device wrapper's (tensor, expert or pipeline parallel) is not
    /// inspected, which also keeps the pipeline backend working, since its `copy_buffer` does not
    /// copy across its devices.
    ///
    /// The device buffer is left uninitialised: the LM head writes every element before any
    /// [`Self::read`].
    pub(crate) fn session_row(be: &dyn Backend, bytes: usize) -> Result<Self> {
        let host = be
            .alloc(bytes, BufferUsage::Readback)
            .map_err(|e| anyhow!("{e}"))?;
        let dev = if write_direct(host.as_ref()) {
            None
        } else {
            Some(
                be.alloc_uninit(bytes, BufferUsage::Activations)
                    .map_err(|e| anyhow!("{e}"))?,
            )
        };
        Ok(Self {
            host,
            dev,
            family: Default::default(),
        })
    }

    /// The decode row of a slot forked off this row's session: [`Self::session_row`], counted
    /// with this row's family.
    pub(crate) fn fork_row(&self, be: &dyn Backend, bytes: usize) -> Result<Self> {
        Ok(Self {
            family: std::sync::Arc::clone(&self.family),
            ..Self::session_row(be, bytes)?
        })
    }

    /// The decode rows alive in this row's family: its session's and every fork's.
    pub(crate) fn live_rows(&self) -> usize {
        std::sync::Arc::strong_count(&self.family)
    }

    /// A logits output of `bytes` on `be` that the LM head always writes directly.
    pub(crate) fn direct(be: &dyn Backend, bytes: usize) -> Result<Self> {
        let host = be
            .alloc(bytes, BufferUsage::Readback)
            .map_err(|e| anyhow!("{e}"))?;
        Ok(Self {
            host,
            dev: None,
            family: Default::default(),
        })
    }

    /// The buffer to bind as the LM head's output.
    pub(crate) fn target(&self) -> &dyn Buffer {
        self.dev.as_deref().unwrap_or_else(|| self.host.as_ref())
    }

    /// The host-visible copy destination when the LM head writes a device-local buffer, or `None`
    /// when it writes the host buffer directly.
    ///
    /// A forward that appends an in-graph `Op::Copy` from [`Self::target`] into this buffer
    /// completes the device-to-host transfer inside the same command buffer, allowing the caller to
    /// download the row with [`Self::read_copied`] without a second submit and fence wait.
    pub(crate) fn host_copy_target(&self) -> Option<&dyn Buffer> {
        self.dev.is_some().then_some(self.host.as_ref())
    }

    /// Download the logits already copied into [`Self::host_copy_target`] by an in-graph `Op::Copy`
    /// in the just-completed forward, into `dst` (its first `dst.len()` values).
    ///
    /// Only call this when the preceding forward actually executed that in-graph copy; callers
    /// whose forward did not record the copy must use [`Self::read`].
    pub(crate) fn read_copied(&self, be: &dyn Backend, dst: &mut [f32]) -> Result<()> {
        debug_assert!(
            self.dev.is_some(),
            "read_copied requires a staged HostLogits whose forward executed the in-graph Op::Copy"
        );
        #[cfg(test)]
        if self.dev.is_some() {
            test_hooks::IN_GRAPH_COPIES.with(|c| c.set(c.get() + 1));
        }
        be.download(self.host.as_ref(), bytemuck::cast_slice_mut(dst))
            .map_err(|e| anyhow!("{e}"))
    }

    /// The logits the last execute wrote into [`Self::target`], into `dst` (its first
    /// `dst.len()` values).
    pub(crate) fn read(&self, be: &dyn Backend, dst: &mut [f32]) -> Result<()> {
        let bytes = std::mem::size_of_val(dst);
        if let Some(dev) = &self.dev {
            be.copy_buffer(dev.as_ref(), self.host.as_ref(), bytes)
                .map_err(|e| anyhow!("{e}"))?;
            #[cfg(test)]
            test_hooks::COPIES.with(|c| c.set(c.get() + 1));
        }
        be.download(self.host.as_ref(), bytemuck::cast_slice_mut(dst))
            .map_err(|e| anyhow!("{e}"))
    }
}

/// Whether the LM head writes the host buffer `host` directly: the device's `logits.decode_row`
/// says so, or `host` is mapped device-local memory.
fn write_direct(host: &dyn Buffer) -> bool {
    #[cfg(test)]
    if let Some(direct) = test_hooks::FORCE_DIRECT.with(std::cell::Cell::get) {
        return direct;
    }
    #[cfg(not(target_os = "macos"))]
    {
        infr_vulkan::decode_logits_direct_for(host).unwrap_or(false)
            || infr_vulkan::mapped_device_local(host).unwrap_or(true)
    }
    #[cfg(target_os = "macos")]
    {
        let _ = host;
        true
    }
}

/// The tests' handles on the choice: a forced placement, and counts of the standalone
/// (`be.copy_buffer`) and in-graph (`Op::Copy`) copies made on this thread, so a test can show
/// which path ran. Per thread: a generation runs on its caller's.
#[cfg(test)]
pub mod test_hooks {
    use std::cell::Cell;

    thread_local! {
        /// `Some(direct)` overrides [`super::write_direct`] for session rows allocated on this
        /// thread.
        pub(crate) static FORCE_DIRECT: Cell<Option<bool>> = const { Cell::new(None) };
        /// Standalone device-to-host copies (`be.copy_buffer`) [`super::HostLogits::read`] made on
        /// this thread.
        pub(crate) static COPIES: Cell<u64> = const { Cell::new(0) };
        /// In-graph device-to-host copies (`Op::Copy`) downloaded via
        /// [`super::HostLogits::read_copied`] on this thread.
        pub(crate) static IN_GRAPH_COPIES: Cell<u64> = const { Cell::new(0) };
    }
}

#[cfg(test)]
#[path = "logits_tests.rs"]
mod logits_tests;
