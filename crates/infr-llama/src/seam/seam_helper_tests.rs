//! Tests of the seam's budgets and placement, one module per production module, with the
//! fixtures they share.

use super::*;
use infr_core::backend::Backend;

// A file a `#[path]` loads looks for its modules beside itself, so each names its own.
#[path = "seam_helper_tests/host_tier.rs"]
mod host_tier;
#[path = "seam_helper_tests/kv_size.rs"]
mod kv_size;
#[cfg(vulkan_backend)]
#[path = "seam_helper_tests/kv_spill.rs"]
mod kv_spill;
#[path = "seam_helper_tests/moe_banks.rs"]
mod moe_banks;
#[cfg(vulkan_backend)]
#[path = "seam_helper_tests/moe_fit.rs"]
mod moe_fit;
#[path = "seam_helper_tests/moe_promote.rs"]
mod moe_promote;
#[path = "seam_helper_tests/placement.rs"]
mod placement;
#[cfg(vulkan_backend)]
#[path = "seam_helper_tests/stream_fit.rs"]
mod stream_fit;
#[cfg(vulkan_backend)]
#[path = "seam_helper_tests/weight_price.rs"]
mod weight_price;

/// A synthetic GGUF carrying only the split `Q4_K` expert banks of `n_layer` routed layers
/// (`blk.{l}.ffn_{gate,up,down}_exps.weight`) — the tensors the seam's bank scan reads, and no
/// metadata, so it is not a loadable model.
fn moe_bank_gguf(tag: &str, n_layer: usize) -> (infr_testkit::gguf::TempGguf, infr_gguf::Gguf) {
    use infr_testkit::gguf::{Fill, SyntheticModel, TempGguf, TensorSpec};
    let tensors = (0..n_layer)
        .flat_map(|l| {
            ["ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"].map(move |role| {
                TensorSpec::new(
                    format!("blk.{l}.{role}.weight"),
                    vec![256, 256],
                    Fill::Quant(DType::Q4K),
                )
            })
        })
        .collect();
    let tmp = TempGguf::write(
        tag,
        &SyntheticModel {
            meta: Vec::new(),
            tensors,
        },
    );
    let g = infr_gguf::Gguf::open(tmp.path()).expect("open the synthetic expert banks");
    (tmp, g)
}

/// An `EngineConfig` with these KV sides named (`None` leaves a side unset).
fn kv_ec(k: Option<DType>, v: Option<DType>) -> EngineConfig {
    EngineConfig {
        kv: infr_core::config::KvCfg {
            type_k: k,
            type_k_specified: k.is_some(),
            type_v: v,
            type_v_specified: v.is_some(),
            ..Default::default()
        },
        ..Default::default()
    }
}

/// A one-format-per-layer dense model whose rows are `n_kv * head_dim` wide.
fn kv_geometry(n_kv: usize, head_dim: usize) -> Config {
    Config {
        n_layer: 2,
        n_embd: 256,
        n_head: 4,
        n_kv,
        head_dim,
        ..Default::default()
    }
}

// ── context-fit math (`kv_fit_ctx_for`) ──────────────────────────────────────────────────
//
// GPU-free: the function takes the weight footprint and the device's byte figures as plain
// arguments, so every case below is exact arithmetic. Model geometry and weight footprints are
// read off the real GGUFs (`Config::from_gguf` + `weights::weight_footprint`); the byte figures
// are this box's 7900 XTX (`/sys/class/drm/card1/device/mem_info_vram_total` = 25 753 026 560,
// live free ~23.94 GiB on an idle desktop).

/// RX 7900 XTX, 24 GB.
#[cfg(vulkan_backend)]
const XTX_TOTAL: u64 = 25_753_026_560;

/// Live FREE bytes on an idle XTX (~23.94 GiB) — the raw `VramInfo::available` figure, which is
/// NOT the budget: see [`xtx_room`].
#[cfg(vulkan_backend)]
const XTX_FREE: u64 = 25_701_257_216;

/// A softmax MoE shape for the placement tests: `n_expert` experts of `n_ff_exp` width, `n_used`
/// per token.
pub(super) fn test_moe(n_expert: usize, n_used: usize, n_ff_exp: usize) -> crate::MoeConfig {
    crate::MoeConfig {
        n_expert,
        n_used,
        n_ff_exp,
        scale: 1.0,
        gating: infr_core::graph::MoeGating::Softmax,
        norm_w: true,
        weight_before: false,
        n_expert_groups: 0,
        n_expert_groups_used: 0,
    }
}

/// That box's VRAM snapshot at an arbitrary free figure, as the backend would report it.
#[cfg(vulkan_backend)]
fn xtx(available: u64) -> infr_vulkan::VramInfo {
    infr_vulkan::VramInfo {
        total: XTX_TOTAL,
        available,
        live: true,
        uma: false,
        limited_from: None,
        ..Default::default()
    }
}

/// What `VramInfo::alloc_room` yields for [`xtx`] at [`XTX_FREE`]: live free minus the guard
/// headroom the snapshot carries. Anything a fit or placement decision plans past this the VRAM
/// guard will refuse, so this — not the raw free figure — is the budget.
#[cfg(vulkan_backend)]
fn xtx_room() -> u64 {
    xtx(XTX_FREE).alloc_room()
}

/// gemma-3-12b-it-Q4_K_M — the reported case. Geometry from the GGUF metadata.
fn gemma3_12b() -> Config {
    Config {
        n_layer: 48,
        n_head: 16,
        n_kv: 8,
        n_kv_swa: 8,
        head_dim: 256,
        head_dim_swa: 256,
        n_embd: 3840,
        n_ff: 15360,
        swa_window: 1024,
        swa_pattern: 6,
        n_ctx_train: 131072,
        ..Default::default()
    }
}

/// `weights::weight_footprint` of that GGUF.
#[cfg(vulkan_backend)]
const GEMMA3_12B_WEIGHTS: u64 = 7_292_694_912;

/// A plain dense model with NO sliding window and head_dim 128 — the flash tier, so
/// `dense_act_reserve_at`'s score-tile term is zero and the KV grows strictly linearly.
/// Qwen3-14B's geometry.
fn qwen3_14b() -> Config {
    Config {
        n_layer: 40,
        n_head: 40,
        n_kv: 8,
        head_dim: 128,
        n_embd: 5120,
        n_ff: 17408,
        n_ctx_train: 40960,
        ..Default::default()
    }
}

/// A `Backend` that reports nothing but a name and a live allocation budget — enough to drive
/// [`super::reclamp_ctx_to_live_room`], which touches no other method. `room: None` stands in
/// for the CPU/Metal backends, which have no budget to report.
struct RoomOnly {
    room: Option<u64>,
    /// What it reports for `DeviceMemory::post_kv_reserve`; `None` answers the seam's generic
    /// default.
    post_kv_reserve: Option<u64>,
    name: &'static str,
    /// Whether it reports its weights streamed (`Backend::dense_paged`).
    streamed: bool,
    /// Whether it reports the KV spill armed (`DeviceMemory::kv_spill_armed`).
    armed: bool,
    /// Whether it reports the packed int8 dot (`Capabilities::i8_dot`).
    caps_i8_dot: bool,
    /// What it reports for `Backend::moe_experts_int8`; `None` = no tuning layer.
    moe_experts: Option<bool>,
    /// What it reports for `Backend::moe_experts_kq_fma`; `None` = no tuning layer.
    kq_fma: Option<bool>,
    /// Every `MoeExpertGemm` the seam has asked it about, in order.
    kq_fma_asked: std::sync::Mutex<Vec<infr_core::backend::MoeExpertGemm>>,
    /// Whether it reports the planned activation arena (`Backend::act_arena`).
    act_arena: bool,
    /// Whether it reports `Backend::attn_score_tile`.
    score_tile: bool,
    /// What it holds back that a release returns (`DeviceMemory::reclaimable`).
    held: Option<Held>,
}

/// What a [`RoomOnly`] holds that nothing uses: an `estimate` it reports, and the `returned`
/// bytes of room its release gives, which a driver can make more than the estimate.
struct Held {
    estimate: u64,
    returned: u64,
    released: std::sync::atomic::AtomicBool,
}

impl RoomOnly {
    /// A backend no KV-format pin applies to.
    #[cfg(vulkan_backend)]
    fn new(room: Option<u64>) -> Self {
        Self {
            room,
            post_kv_reserve: None,
            name: "room-only",
            streamed: false,
            armed: false,
            caps_i8_dot: false,
            moe_experts: None,
            kq_fma: None,
            kq_fma_asked: std::sync::Mutex::new(Vec::new()),
            act_arena: false,
            score_tile: true,
            held: None,
        }
    }

    /// A backend named as Vulkan.
    fn vulkan(room: u64) -> Self {
        Self {
            room: Some(room),
            post_kv_reserve: None,
            name: "vulkan",
            streamed: false,
            armed: false,
            caps_i8_dot: false,
            moe_experts: None,
            kq_fma: None,
            kq_fma_asked: std::sync::Mutex::new(Vec::new()),
            act_arena: false,
            score_tile: true,
            held: None,
        }
    }

    /// This backend reporting the packed int8 dot.
    fn with_i8_dot(self, i8_dot: bool) -> Self {
        Self {
            caps_i8_dot: i8_dot,
            ..self
        }
    }

    /// This backend reporting `moe.int8_experts` (`None` = no tuning layer).
    fn with_moe_experts(self, experts: Option<bool>) -> Self {
        Self {
            moe_experts: experts,
            ..self
        }
    }

    /// This backend reporting its batched fp32 K-quant expert GEMM arm (`None` = no tuning layer).
    fn with_kq_fma(self, kq_fma: Option<bool>) -> Self {
        Self { kq_fma, ..self }
    }

    /// This backend reporting `Backend::act_arena`.
    fn with_act_arena(self, act_arena: bool) -> Self {
        Self { act_arena, ..self }
    }

    /// This backend reporting no use for the non-flash score tile.
    fn without_score_tile(self) -> Self {
        Self {
            score_tile: false,
            ..self
        }
    }

    /// This backend with the spill armed or not.
    #[cfg(vulkan_backend)]
    fn armed(self, armed: bool) -> Self {
        Self { armed, ..self }
    }

    /// This backend reporting `reserve` as the device memory it commits after the KV cache
    /// (`DeviceMemory::post_kv_reserve`, `memory.post_kv_reserve_mib`).
    #[cfg(vulkan_backend)]
    fn reserved(self, reserve: u64) -> Self {
        Self {
            post_kv_reserve: Some(reserve),
            ..self
        }
    }

    /// This backend holding `estimate` bytes it reports as reclaimable, whose release returns
    /// `returned` bytes of room.
    fn holding(self, estimate: u64, returned: u64) -> Self {
        Self {
            held: Some(Held {
                estimate,
                returned,
                released: std::sync::atomic::AtomicBool::new(false),
            }),
            ..self
        }
    }

    /// [`RoomOnly::vulkan`] reporting its weights streamed.
    #[cfg(vulkan_backend)]
    fn streaming(room: u64) -> Self {
        Self {
            streamed: true,
            ..Self::vulkan(room)
        }
    }
}

impl infr_core::backend::Backend for RoomOnly {
    fn name(&self) -> &str {
        self.name
    }
    fn capabilities(&self) -> infr_core::backend::Capabilities {
        infr_core::backend::Capabilities {
            i8_dot: self.caps_i8_dot,
            ..Default::default()
        }
    }
    fn memory(&self) -> Option<&dyn infr_core::backend::DeviceMemory> {
        self.room.is_some().then_some(self as _)
    }
    fn alloc(
        &self,
        _bytes: usize,
        _usage: infr_core::backend::BufferUsage,
    ) -> infr_core::Result<Box<dyn infr_core::backend::Buffer>> {
        unreachable!("the re-clamp allocates nothing")
    }
    fn upload(&self, _dst: &dyn infr_core::backend::Buffer, _src: &[u8]) -> infr_core::Result<()> {
        unreachable!("the re-clamp uploads nothing")
    }
    fn download(
        &self,
        _src: &dyn infr_core::backend::Buffer,
        _dst: &mut [u8],
    ) -> infr_core::Result<()> {
        unreachable!("the re-clamp downloads nothing")
    }
    fn compile(
        &self,
        _graph: &infr_core::graph::Graph,
    ) -> infr_core::Result<Box<dyn infr_core::backend::Plan>> {
        unreachable!("the re-clamp compiles nothing")
    }
    fn execute(
        &self,
        _plan: &dyn infr_core::backend::Plan,
        _bindings: &infr_core::backend::Bindings,
    ) -> infr_core::Result<()> {
        unreachable!("the re-clamp executes nothing")
    }
    fn sync(&self) -> infr_core::Result<()> {
        Ok(())
    }
    fn moe_experts_int8(&self) -> Option<bool> {
        self.moe_experts
    }
    fn moe_experts_kq_fma(&self, gemm: &infr_core::backend::MoeExpertGemm) -> Option<bool> {
        self.kq_fma_asked
            .lock()
            .expect("the recorder is never poisoned")
            .push(*gemm);
        self.kq_fma
    }
    fn act_arena(&self) -> bool {
        self.act_arena
    }
    fn attn_score_tile(&self) -> bool {
        self.score_tile
    }
    fn dense_paged(&self) -> bool {
        self.streamed
    }
}

/// The device memory of a [`RoomOnly`] that has a room. `reclaimable` is `0` for one that holds
/// nothing, and the reserve the seam's generic default unless the test states one.
impl infr_core::backend::DeviceMemory for RoomOnly {
    fn alloc_room(&self) -> u64 {
        let returned = self.held.as_ref().map_or(0, |h| {
            if h.released.load(std::sync::atomic::Ordering::SeqCst) {
                h.returned
            } else {
                0
            }
        });
        self.room.expect("reached only with a room") + returned
    }
    fn reclaimable(&self) -> u64 {
        self.held.as_ref().map_or(0, |held| {
            if held.released.load(std::sync::atomic::Ordering::SeqCst) {
                0
            } else {
                held.estimate
            }
        })
    }
    fn release_reclaimable(&self) {
        if let Some(held) = &self.held {
            held.released
                .store(true, std::sync::atomic::Ordering::SeqCst);
        }
    }
    fn live_budget(&self) -> bool {
        false
    }
    fn post_kv_reserve(&self) -> u64 {
        self.post_kv_reserve
            .unwrap_or(super::POST_KV_DEVICE_RESERVE)
    }
    fn activation_peak(&self) -> u64 {
        0
    }
    fn kv_spill_armed(&self) -> bool {
        self.armed
    }
    fn set_kv_spill_reserve(&self, _bytes: u64) {}
    fn moe_paged_layers(&self) -> Vec<PagedMoeLayer> {
        Vec::new()
    }
    fn promote_paged_moe_layer(&self, _layer: usize, _buf_ids: &[usize]) -> infr_core::Result<()> {
        Ok(())
    }
}
