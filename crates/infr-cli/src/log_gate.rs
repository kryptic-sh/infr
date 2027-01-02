//! Muteable `tracing_subscriber` writer gate for interactive child harnesses (`infr launch`).
//!
//! The gate is the progress screen's ([`infr_core::progress::hand_over_terminal`]), so one guard
//! keeps both the logs and the progress bars off the child's terminal.

use infr_core::progress::Screen;
use std::io::{self, Write};
use tracing_subscriber::fmt::MakeWriter;

/// A `MakeWriter` targeting `std::io::stderr` that discards all bytes while the terminal is
/// handed over.
pub fn stderr_make_writer() -> SwitchableMakeWriter<fn() -> io::Stderr> {
    SwitchableMakeWriter::new(infr_core::progress::screen().clone(), io::stderr)
}

/// Wraps any [`MakeWriter`] with a [`Screen`]'s gate so logs are silent while a child TUI owns the
/// terminal and resume afterward without rebuilding the subscriber.
#[derive(Clone)]
pub struct SwitchableMakeWriter<M> {
    screen: Screen,
    inner: M,
}

impl<M> SwitchableMakeWriter<M> {
    pub fn new(screen: Screen, inner: M) -> Self {
        Self { screen, inner }
    }

    fn is_muted(&self) -> bool {
        self.screen.is_handed_over()
    }
}

/// Writer produced by [`SwitchableMakeWriter`].
pub enum SwitchableWriter<W> {
    Active { screen: Screen, inner: W },
    Muted,
}

impl<W: Write> Write for SwitchableWriter<W> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        match self {
            Self::Active { screen, inner } if !screen.is_handed_over() => inner.write(buf),
            Self::Active { .. } | Self::Muted => Ok(buf.len()),
        }
    }

    fn flush(&mut self) -> io::Result<()> {
        match self {
            Self::Active { screen, inner } if !screen.is_handed_over() => inner.flush(),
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
                screen: self.screen.clone(),
                inner: self.inner.make_writer(),
            }
        }
    }

    fn make_writer_for(&'a self, meta: &tracing::Metadata<'_>) -> Self::Writer {
        if self.is_muted() {
            SwitchableWriter::Muted
        } else {
            SwitchableWriter::Active {
                screen: self.screen.clone(),
                inner: self.inner.make_writer_for(meta),
            }
        }
    }
}
