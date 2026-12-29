//! Muteable `tracing_subscriber` writer gate for interactive child harnesses (`infr launch`).

use std::io::{self, Write};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, LazyLock};
use tracing_subscriber::fmt::MakeWriter;

/// Process-wide active-mute count toggled by [`mute`] while an interactive harness owns the
/// terminal. Using a reference count keeps overlapping guards safe regardless of drop order.
static LOG_MUTE_DEPTH: LazyLock<Arc<AtomicUsize>> = LazyLock::new(|| Arc::new(AtomicUsize::new(0)));

/// RAII guard that increments a mute depth counter on creation and decrements it on drop.
pub struct MuteGuard {
    depth: Arc<AtomicUsize>,
}

impl MuteGuard {
    /// Increment `depth` until this guard is dropped.
    pub fn on(depth: Arc<AtomicUsize>) -> Self {
        depth.fetch_add(1, Ordering::AcqRel);
        Self { depth }
    }
}

impl Drop for MuteGuard {
    fn drop(&mut self) {
        self.depth.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Silence all `tracing` output routed through [`stderr_make_writer`] until the returned guard is
/// dropped.
pub fn mute() -> MuteGuard {
    MuteGuard::on(Arc::clone(&LOG_MUTE_DEPTH))
}

/// A `MakeWriter` targeting `std::io::stderr` that discards all bytes while [`mute`] is active.
pub fn stderr_make_writer() -> SwitchableMakeWriter<fn() -> io::Stderr> {
    SwitchableMakeWriter::new(Arc::clone(&LOG_MUTE_DEPTH), io::stderr)
}

/// Wraps any [`MakeWriter`] with a shared atomic mute counter so callers can silence logs while a
/// child TUI owns the terminal and resume afterward without rebuilding the subscriber.
#[derive(Clone)]
pub struct SwitchableMakeWriter<M> {
    depth: Arc<AtomicUsize>,
    inner: M,
}

impl<M> SwitchableMakeWriter<M> {
    pub fn new(depth: Arc<AtomicUsize>, inner: M) -> Self {
        Self { depth, inner }
    }

    fn is_muted(&self) -> bool {
        self.depth.load(Ordering::Acquire) > 0
    }
}

/// Writer produced by [`SwitchableMakeWriter`].
pub enum SwitchableWriter<W> {
    Active { depth: Arc<AtomicUsize>, inner: W },
    Muted,
}

impl<W: Write> Write for SwitchableWriter<W> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        match self {
            Self::Active { depth, inner } if depth.load(Ordering::Acquire) == 0 => inner.write(buf),
            Self::Active { .. } | Self::Muted => Ok(buf.len()),
        }
    }

    fn flush(&mut self) -> io::Result<()> {
        match self {
            Self::Active { depth, inner } if depth.load(Ordering::Acquire) == 0 => inner.flush(),
            Self::Active { .. } | Self::Muted => Ok(()),
        }
    }
}

impl<'a, M> MakeWriter<'a> for SwitchableMakeWriter<M>
where
    M: MakeWriter<'a>,
{
    type Writer = SwitchableWriter<M::Writer>;

    fn make_writer(&'a self) -> Self::Writer {
        if self.is_muted() {
            SwitchableWriter::Muted
        } else {
            SwitchableWriter::Active {
                depth: Arc::clone(&self.depth),
                inner: self.inner.make_writer(),
            }
        }
    }

    fn make_writer_for(&'a self, meta: &tracing::Metadata<'_>) -> Self::Writer {
        if self.is_muted() {
            SwitchableWriter::Muted
        } else {
            SwitchableWriter::Active {
                depth: Arc::clone(&self.depth),
                inner: self.inner.make_writer_for(meta),
            }
        }
    }
}
