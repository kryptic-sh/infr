//! Route observation: which kernels a run actually dispatched.
//!
//! A kernel test that only compares outputs cannot tell the kernel it names from the fallback the
//! executor takes when a pipeline allows fewer threads than the kernel needs
//! (`max_total_threads_per_threadgroup`), so a green run may never have run the kernel. This log
//! closes that: every dispatch site in the executor records the kernel's name through
//! [`MetalBackend::note_dispatch`], and the tests read it back.
//!
//! The log is OFF until [`MetalBackend::observe_dispatches`] turns it on, so decode pays one
//! relaxed atomic load per dispatch and no lock. Names come from [`Pso`], which only
//! `Pipelines::get` makes, so a dispatch site cannot encode a pipeline without having its name.

use crate::shaders::Pso;
use crate::MetalBackend;
use std::collections::BTreeSet;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;

/// How a dispatch reached the encoder.
#[derive(Clone, Copy)]
pub(crate) enum DispatchVia {
    /// Encoded on the spot: a graph walk, a standalone dispatch or the chain's position advance.
    Encode,
    /// Re-encoded from the decode replay tape (`encode_tape`).
    Replay,
}

/// The kernel names dispatched since [`MetalBackend::observe_dispatches`] last turned it on.
#[derive(Default)]
pub(crate) struct DispatchLog {
    on: AtomicBool,
    all: Mutex<BTreeSet<&'static str>>,
    replayed: Mutex<BTreeSet<&'static str>>,
}

impl MetalBackend {
    /// Record the kernel `pso` is about to be dispatched as, when observing.
    pub(crate) fn note_dispatch(&self, pso: &Pso, via: DispatchVia) {
        let log = &self.dispatch_log;
        if !log.on.load(Ordering::Relaxed) {
            return;
        }
        log.all.lock().unwrap().insert(pso.name());
        if matches!(via, DispatchVia::Replay) {
            log.replayed.lock().unwrap().insert(pso.name());
        }
    }

    /// Start (`true`) or stop (`false`) recording which kernels are dispatched, and forget what an
    /// earlier run recorded. Off by default; for tests that assert a kernel ran.
    pub fn observe_dispatches(&self, on: bool) {
        let log = &self.dispatch_log;
        log.all.lock().unwrap().clear();
        log.replayed.lock().unwrap().clear();
        log.on.store(on, Ordering::Relaxed);
    }

    /// The names of the kernels dispatched since [`observe_dispatches`](Self::observe_dispatches)
    /// turned recording on, sorted and without repeats. Kernel names (the MSL function), not
    /// pipeline labels. Empty while recording is off.
    pub fn dispatched_kernel_names(&self) -> Vec<&'static str> {
        self.dispatch_log
            .all
            .lock()
            .unwrap()
            .iter()
            .copied()
            .collect()
    }

    /// As [`dispatched_kernel_names`](Self::dispatched_kernel_names), but only the kernels
    /// re-encoded from the decode replay tape: a run that replayed lists them, a run that walked
    /// the graph again does not.
    pub fn replayed_kernel_names(&self) -> Vec<&'static str> {
        self.dispatch_log
            .replayed
            .lock()
            .unwrap()
            .iter()
            .copied()
            .collect()
    }

    /// Can this device take `kernel`: does its pipeline allow `need_threads` threads per
    /// threadgroup? When it does not, the executor takes a fallback and a test of the kernel would
    /// run that instead, so this returns the reason as `Err`. The caller reports it through
    /// `infr_testkit::not_exercised` and returns early; CI's guard turns that line red on a
    /// filtered run, so the run does not count as a pass. Prints nothing itself.
    ///
    /// Panics when the backend has no kernel of that name.
    pub fn kernel_fits(&self, kernel: &'static str, need_threads: usize) -> Result<(), String> {
        let cap = self
            .pipelines
            .get(kernel)
            .unwrap_or_else(|e| panic!("no pipeline for {kernel}: {e}"))
            .max_total_threads_per_threadgroup() as usize;
        if cap >= need_threads {
            return Ok(());
        }
        Err(format!(
            "{kernel} needs {need_threads} threads per threadgroup, the pipeline allows {cap}"
        ))
    }

    /// Assert `kernel` was dispatched since recording started.
    pub fn assert_kernel_dispatched(&self, kernel: &str) {
        let names = self.dispatched_kernel_names();
        assert!(
            names.contains(&kernel),
            "{kernel} was not dispatched (recording on: {}); dispatched: {names:?}",
            self.dispatch_log.on.load(Ordering::Relaxed)
        );
    }

    /// Assert `kernel` was re-encoded from the replay tape since recording started.
    pub fn assert_kernel_replayed(&self, kernel: &str) {
        let names = self.replayed_kernel_names();
        assert!(
            names.contains(&kernel),
            "{kernel} was not replayed from the tape (recording on: {}); replayed: {names:?}",
            self.dispatch_log.on.load(Ordering::Relaxed)
        );
    }
}
