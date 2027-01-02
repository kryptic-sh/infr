//! A CPU backend that a server stop reaches inside a chosen forward, for the tests of what each
//! generation loop keeps when that happens.
use infr_core::backend::{
    Backend, Bindings, Buffer, BufferUsage, Capabilities, DeviceMemory, Plan,
};
use infr_core::graph::Graph;
use std::sync::atomic::{AtomicUsize, Ordering};

/// What an [`Interrupted`] backend's forward does once the server is stopped.
#[derive(Clone, Copy)]
pub enum Then {
    /// Runs to its end, as on a backend that does not poll inside a forward.
    Finishes,
    /// Stops recording, as Vulkan's op loop does.
    Aborts,
    /// Fails for a reason of its own.
    Fails,
}

/// The CPU backend with a server stop that arrives inside its execute number `at`, counted from
/// one.
pub struct Interrupted {
    pub cpu: infr_cpu::CpuBackend,
    then: Then,
    at: AtomicUsize,
    pub executes: AtomicUsize,
}

impl Interrupted {
    pub fn new(then: Then, at: usize) -> Self {
        Self {
            cpu: infr_cpu::CpuBackend::new(),
            then,
            at: AtomicUsize::new(at),
            executes: AtomicUsize::new(0),
        }
    }

    /// Stop the server inside the `n`th execute from here, counted from one.
    pub fn arm_nth(&self, n: usize) {
        let done = self.executes.load(Ordering::Relaxed);
        self.at.store(done + n, Ordering::Relaxed);
    }

    /// Stop the server inside the next execute.
    pub fn arm(&self) {
        self.arm_nth(1);
    }
}

impl Backend for Interrupted {
    fn name(&self) -> &str {
        self.cpu.name()
    }

    fn eb_sample_stats(&self) -> bool {
        self.cpu.eb_sample_stats()
    }
    fn capabilities(&self) -> Capabilities {
        self.cpu.capabilities()
    }
    fn mla_native_q8_weights(
        &self,
        n_head: u32,
        kv_lora_rank: u32,
        qk_nope_dim: u32,
        v_head_dim: u32,
    ) -> bool {
        self.cpu
            .mla_native_q8_weights(n_head, kv_lora_rank, qk_nope_dim, v_head_dim)
    }
    fn memory(&self) -> Option<&dyn DeviceMemory> {
        None
    }
    fn alloc(&self, bytes: usize, usage: BufferUsage) -> infr_core::Result<Box<dyn Buffer>> {
        self.cpu.alloc(bytes, usage)
    }
    fn upload(&self, dst: &dyn Buffer, src: &[u8]) -> infr_core::Result<()> {
        self.cpu.upload(dst, src)
    }
    fn download(&self, src: &dyn Buffer, dst: &mut [u8]) -> infr_core::Result<()> {
        self.cpu.download(src, dst)
    }
    fn compile(&self, graph: &Graph) -> infr_core::Result<Box<dyn Plan>> {
        self.cpu.compile(graph)
    }
    fn execute(&self, plan: &dyn Plan, bindings: &Bindings) -> infr_core::Result<()> {
        let n = self.executes.fetch_add(1, Ordering::Relaxed) + 1;
        if n < self.at.load(Ordering::Relaxed) {
            return self.cpu.execute(plan, bindings);
        }
        infr_core::shutdown::request_shutdown(15);
        match self.then {
            Then::Finishes => self.cpu.execute(plan, bindings),
            Then::Aborts => Err(infr_core::Error::Aborted),
            Then::Fails => Err(infr_core::Error::Backend("the device was lost".into())),
        }
    }
    fn sync(&self) -> infr_core::Result<()> {
        self.cpu.sync()
    }
}
