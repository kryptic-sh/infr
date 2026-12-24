//! A test hook on the values an emulated reference computes: it sees each op's tensors before
//! the op runs, and may change what the op wrote before any later op reads it. Off unless a test
//! starts it on the thread that executes the graphs, as [`crate::op_tap`] is; no config,
//! environment or command-line switch reaches it, and it fires only on an emulating backend
//! ([`crate::CpuBackend::reference_emulating`]). Off, the interpreter pays one thread-local read
//! per emulated graph.
//!
//! The values are the interpreter's f32 tensors, indexed by tensor id; a tensor it does not hold
//! as one (a weight, a KV cache written in place) is empty there.

use infr_core::graph::Graph;
use infr_core::precision::Phase;
use std::cell::RefCell;
use std::rc::Rc;

/// An op of one forward, numbered as the emulation's table numbers it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Site {
    pub phase: Phase,
    /// The graph's id.
    pub graph: u64,
    /// The forward's number among its graph's in its phase.
    pub forward: u32,
    /// The op's index in the graph.
    pub op: usize,
}

/// What a test does at each op.
pub trait Probe {
    /// Ahead of the op at `site`: `values` as the op will read them.
    fn before(&mut self, site: Site, graph: &Graph, values: &[Vec<f32>]);
    /// Behind the op at `site`, ahead of every later op: `values` as the op left them.
    fn after(&mut self, site: Site, graph: &Graph, values: &mut [Vec<f32>]);
}

/// A probe the test keeps a handle on, to read what it collected.
pub type Shared = Rc<RefCell<dyn Probe>>;

thread_local! {
    static PROBE: RefCell<Option<Shared>> = const { RefCell::new(None) };
}

/// Call `probe` on the graphs this thread's emulating backends execute, until [`stop`].
pub fn start(probe: Shared) {
    PROBE.with(|p| *p.borrow_mut() = Some(probe));
}

/// Stop calling the probe.
pub fn stop() {
    PROBE.with(|p| *p.borrow_mut() = None);
}

pub(crate) fn active() -> Option<Shared> {
    PROBE.with(|p| p.borrow().clone())
}
