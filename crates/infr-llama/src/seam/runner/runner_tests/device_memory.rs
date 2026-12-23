//! The device-memory hooks a backend with a room answers, as their callers in the seam read them.
//! None of these needs a GPU: the backend is the CPU one with the hooks scripted on top.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use super::harness::{llama_gguf, open_synthetic};
use super::{generate_dense_backend, EngineConfig, ForwardJob, SeamKv};
use crate::seam::{MoePromotion, PlacementPins, PlacementScope, TokenEmbd};
use infr_core::backend::{
    Backend, Bindings, Buffer, BufferUsage, Capabilities, DeviceMemory, PagedMoeLayer, Plan,
};
use infr_core::graph::Graph;

/// Far more room than the synthetic model's KV cache takes, so it is served whole.
const ROOM: u64 = 1 << 40;

/// A post-KV reserve no default holds, so a reading of it is told from the seam's own.
const POST_KV: u64 = 123 << 20;

/// The CPU backend reporting a room, with what each device-memory hook answers set by the test and
/// what the seam tells it recorded.
struct DeviceCpu {
    cpu: infr_cpu::CpuBackend,
    room: AtomicU64,
    peak: Option<u64>,
    armed: bool,
    live: bool,
    paged: Mutex<Vec<PagedMoeLayer>>,
    reserves: Mutex<Vec<u64>>,
    promoted: Mutex<Vec<(usize, Vec<usize>)>>,
}

impl DeviceCpu {
    fn new() -> Self {
        Self {
            cpu: infr_cpu::CpuBackend::new(),
            room: AtomicU64::new(ROOM),
            peak: None,
            armed: false,
            live: false,
            paged: Mutex::new(Vec::new()),
            reserves: Mutex::new(Vec::new()),
            promoted: Mutex::new(Vec::new()),
        }
    }
}

impl Backend for DeviceCpu {
    fn name(&self) -> &str {
        self.cpu.name()
    }
    /// Discrete, whatever the CPU reports: a unified-memory device never promotes.
    fn capabilities(&self) -> Capabilities {
        Capabilities {
            unified_memory: false,
            ..self.cpu.capabilities()
        }
    }
    fn memory(&self) -> Option<&dyn infr_core::backend::DeviceMemory> {
        Some(self)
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
        self.cpu.execute(plan, bindings)
    }
    fn sync(&self) -> infr_core::Result<()> {
        self.cpu.sync()
    }
    fn device_alloc_room(&self) -> Option<u64> {
        Some(self.room.load(Ordering::SeqCst))
    }
    fn post_kv_reserve(&self) -> Option<u64> {
        Some(POST_KV)
    }
    fn activation_peak(&self) -> Option<u64> {
        self.peak
    }
    fn kv_spill_armed(&self) -> bool {
        self.armed
    }
    fn set_kv_spill_reserve(&self, bytes: u64) {
        self.reserves.lock().unwrap().push(bytes);
    }
    fn live_budget(&self) -> bool {
        self.live
    }
    fn moe_paged_layers(&self) -> Vec<PagedMoeLayer> {
        self.paged.lock().unwrap().clone()
    }
    fn promote_paged_moe_layer(&self, layer: usize, buf_ids: &[usize]) -> infr_core::Result<()> {
        self.promoted
            .lock()
            .unwrap()
            .push((layer, buf_ids.to_vec()));
        self.paged.lock().unwrap().retain(|l| l.layer != layer);
        Ok(())
    }
}

impl DeviceMemory for DeviceCpu {
    fn alloc_room(&self) -> u64 {
        self.room.load(Ordering::SeqCst)
    }
    fn reclaimable(&self) -> u64 {
        0
    }
    fn release_reclaimable(&self) {}
    fn live_budget(&self) -> bool {
        self.live
    }
    fn post_kv_reserve(&self) -> u64 {
        POST_KV
    }
    fn activation_peak(&self) -> u64 {
        self.peak.unwrap_or(0)
    }
    fn kv_spill_armed(&self) -> bool {
        self.armed
    }
    fn set_kv_spill_reserve(&self, bytes: u64) {
        self.reserves.lock().unwrap().push(bytes);
    }
    fn moe_paged_layers(&self) -> Vec<PagedMoeLayer> {
        self.paged.lock().unwrap().clone()
    }
    fn promote_paged_moe_layer(&self, layer: usize, buf_ids: &[usize]) -> infr_core::Result<()> {
        Backend::promote_paged_moe_layer(self, layer, buf_ids)
    }
}

/// One cold init and a short reply on `be`, inside a placement scope of its own: the scope's
/// one-shot report and pins start fresh. Calls `after` in that scope with the slot it left.
fn cold_generate<R>(
    be: &DeviceCpu,
    after: impl FnOnce(&super::Config, &EngineConfig, &SeamKv) -> R,
) -> R {
    let (g, cfg) = open_synthetic("device-memory-hooks", &llama_gguf("llama", None));
    let ec = EngineConfig::default();
    let _scope = PlacementScope::enter(Arc::new(PlacementPins::for_caps(&be.capabilities())));
    let embd = std::sync::OnceLock::new();
    let mut state = None;
    generate_dense_backend(
        be,
        &crate::seam::cpu_upload_bind(&be.cpu),
        &g,
        &cfg,
        &ec,
        TokenEmbd::new(&embd, &g, &cfg),
        None,
        &[1, 2, 3],
        2,
        |_| {},
        &mut state,
        64,
        ForwardJob::default(),
    )
    .expect("generate");
    after(&cfg, &ec, state.as_ref().expect("slot initialized"))
}

/// An armed spill holds nothing back from a cache the ladder serves whole, and the reserve from
/// everything allocated after it.
#[test]
fn a_cold_init_holds_the_spill_reserve_back_only_after_a_cache_served_whole() {
    let be = DeviceCpu {
        armed: true,
        ..DeviceCpu::new()
    };
    let reserve = cold_generate(&be, |cfg, ec, kv| {
        crate::seam::kv_spill_reserve(
            cfg,
            ec,
            kv.max_ctx(),
            crate::seam::ubatch_rows(ec),
            false,
            POST_KV,
        )
    });
    assert_eq!(*be.reserves.lock().unwrap(), [0, reserve]);
}

/// A peak above the activation reserve is reported: the generation claims the scope's one report,
/// and a backend that tracks no peak leaves it unclaimed.
#[test]
fn a_peak_past_the_reserve_claims_the_report_at_the_end_of_a_generation() {
    for (peak, unclaimed) in [(Some(u64::MAX), false), (None, true)] {
        let be = DeviceCpu {
            peak,
            ..DeviceCpu::new()
        };
        let got = cold_generate(&be, |_, _, _| crate::seam::claim_act_over_reserve_report());
        assert_eq!(got, unclaimed, "peak {peak:?}");
    }
}

/// The policy arms on a live budget only, and at a safe point promotes the paged layer that the
/// room freed since the load holds beside the backend's activation peak.
#[test]
fn a_safe_point_promotes_a_paged_layer_into_the_room_freed_since_the_load() {
    let layer = PagedMoeLayer {
        layer: 3,
        buf_ids: vec![7, 8],
        bytes: 1 << 20,
    };
    let paged = |live, peak| DeviceCpu {
        live,
        peak: Some(peak),
        paged: Mutex::new(vec![layer.clone()]),
        ..DeviceCpu::new()
    };
    let ec = EngineConfig::default();
    assert!(
        MoePromotion::load(&paged(false, 0), &ec).is_none(),
        "armed without a live budget"
    );

    for (peak, want) in [(1 << 20, vec![(3, vec![7, 8])]), (1 << 40, Vec::new())] {
        let be = paged(true, peak);
        let mut promotion = MoePromotion::load(&be, &ec);
        assert!(
            promotion.is_some(),
            "a live budget and a paged layer arm it"
        );
        be.room.fetch_add(1 << 30, Ordering::SeqCst);
        crate::seam::promote_moe_expert_layer(&be, &mut promotion, None);
        assert_eq!(*be.promoted.lock().unwrap(), want, "peak {peak}");
    }
}
