use super::*;
use crate::sampling::{RequestCtx, RequestSampling, StepGate};
use infr_core::backend::{Bindings, BufferUsage, Capabilities, DeviceMemory, Plan};
use infr_core::graph::Graph;
use std::sync::{Arc, Mutex};

/// The CPU backend, noting for each upload whether the step gate was held.
struct GateSpy {
    cpu: infr_cpu::CpuBackend,
    gate: Arc<StepGate>,
    uploads: Mutex<Vec<bool>>,
}

impl Backend for GateSpy {
    fn name(&self) -> &str {
        self.cpu.name()
    }
    fn eb_sample_stats(&self) -> bool {
        self.cpu.eb_sample_stats()
    }
    fn capabilities(&self) -> Capabilities {
        self.cpu.capabilities()
    }
    fn memory(&self) -> Option<&dyn DeviceMemory> {
        None
    }
    fn alloc(&self, bytes: usize, usage: BufferUsage) -> infr_core::Result<Box<dyn Buffer>> {
        self.cpu.alloc(bytes, usage)
    }
    fn upload(&self, dst: &dyn Buffer, src: &[u8]) -> infr_core::Result<()> {
        self.uploads.lock().unwrap().push(self.gate.is_held());
        self.cpu.upload(dst, src)
    }
    fn download(&self, src: &dyn Buffer, dst: &mut [u8]) -> infr_core::Result<()> {
        self.cpu.download(src, dst)
    }
    fn compile(&self, graph: &Graph) -> infr_core::Result<Box<dyn Plan>> {
        self.cpu.compile(graph)
    }
    fn execute(&self, plan: &dyn Plan, bindings: &Bindings) -> infr_core::Result<()> {
        self.cpu.execute(plan, bindings)
    }
    fn sync(&self) -> infr_core::Result<()> {
        self.cpu.sync()
    }
}

#[test]
fn a_slot_reset_zeroes_its_state_under_the_step_gate() {
    let gate = Arc::new(StepGate::new());
    let be = GateSpy {
        cpu: infr_cpu::CpuBackend::new(),
        gate: Arc::clone(&gate),
        uploads: Mutex::default(),
    };
    let req = RequestCtx::with_gate(RequestSampling::default(), Arc::clone(&gate));
    let c = Config {
        n_layer: 1,
        n_embd: 8,
        shortconv_layers: vec![true],
        shortconv_l_cache: 2,
        ..Default::default()
    };
    let (k_elems, v_elems) = c.recurrent_state_elems(0).expect("a recurrent layer");
    let state = |elems: usize| {
        vec![
            be.alloc(elems * 4, BufferUsage::KvCache)
                .expect("state buffer"),
        ]
    };
    let (kbufs, vbufs) = (state(k_elems), state(v_elems));
    let (mut cached, mut written_end, mut ckpt) = (Vec::new(), 0, None);

    let start = settle_start(SlotStartCtx {
        be: &be,
        c: &c,
        req: Some(&req),
        prompt: &[1, 2, 3],
        denoise_req: &None,
        max_ctx: 16,
        kv_ring: false,
        ring_ubatch: 1,
        k_fmt: DType::F32,
        kbufs: &kbufs,
        vbufs: &vbufs,
        cbufs: &[Vec::new()],
        q4_ple_state: &None,
        cached: &mut cached,
        written_end: &mut written_end,
        mtp_delta_ckpt: &mut ckpt,
    })
    .expect("settle the start");

    assert_eq!(start, 0);
    // One upload for the layer's K state and one for its V state.
    assert_eq!(*be.uploads.lock().unwrap(), [true, true]);
    assert!(!gate.is_held(), "the gate is released");
}
