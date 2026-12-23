//! CPU reference backend — a correctness-first interpreter of the backend-agnostic
//! [`infr_core`] compute [`Graph`]. Projection matmuls and attention use rayon for multi-core
//! parallelism; QK/PV inner loops use an 8-accumulator dot for AVX autovectorization.
//! Weights are read **zero-copy from the GGUF mmap** (no `memcpy`, no owned RAM): the bulk
//! projection weights (`Op::Linear`) are dequantized one row at a time straight from the mapping
//! inside the dot, so 12B / MoE models cost only their on-disk size in page cache. Only the tiny
//! norm weights are dequant-cached; the model writes (KV / conv / recurrent state, per-step IO) use
//! small owned buffers. It exists to (a) run every model without a GPU and (b) serve as the oracle
//! the GPU backends are validated against.
#![allow(clippy::needless_range_loop)]

mod attn_emu;
mod attn_kv;
mod indexer;
#[doc(hidden)]
pub mod indexer_tap;
pub mod kvquant;
pub mod linear_tap;
mod op_hash;
pub mod op_tap;
pub mod paged;
#[cfg(test)]
mod paged_moe_tests;
mod pool;
mod prefill;
pub mod turbo;

mod dequant_row;
pub mod emulation;
mod exec;
mod kernels;
mod moe;
mod quant;
mod recycle;
mod repack;
mod simd;

use emulation::LinearEmu;
use infr_core::backend::{Backend, Bindings, Buffer, BufferUsage, Capabilities, GraphPlan, Plan};
use infr_core::config::Config;
use infr_core::error::Result;
use infr_core::exec::Provision;
use infr_core::graph::{Activation, AttnMask, Graph, Op};
use infr_core::math;
use infr_core::precision::Part;
use infr_core::tensor::{DType, TensorId};
use infr_gguf::dequant::dequant_block;
use infr_gguf::TensorBytes;
use std::any::Any;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use kernels::{
    gated_act_row, vec_dot_hi, vec_dot_iq1m_batch, vec_dot_iq1s_batch, vec_dot_iq2s_batch,
    vec_dot_iq2xs_batch, vec_dot_iq2xxs_batch, vec_dot_iq3s_batch, vec_dot_iq3xxs_batch,
    vec_dot_iq4nl_32_batch, vec_dot_iq4xs_batch, vec_dot_mxfp4_32_batch, vec_dot_nvfp4_batch,
    vec_dot_ptq1_0_batch, vec_dot_q1_0_batch, vec_dot_q2_0_batch, vec_dot_q2k_batch,
    vec_dot_q3k_batch, vec_dot_q4_0_32_batch, vec_dot_q4_1_32_batch, vec_dot_q4k_batch,
    vec_dot_q4k_batch2, vec_dot_q4k_batch8, vec_dot_q5_0_32_batch, vec_dot_q5_1_32_batch,
    vec_dot_q5k_batch, vec_dot_q6k_batch, vec_dot_q8_0_32_batch, vec_dot_q8_0_batch,
    vec_dot_q8_any, vec_dot_tq1_0_batch, vec_dot_tq2_0_batch, Dots, HiBatch,
};
use moe::{expert_acts_kind, expert_gemm_range, ActsKind, ExpertActs};
use quant::{quantize_q8, quantize_q8_32, Q8x32, Q8};
#[cfg(target_arch = "x86_64")]
use repack::q4k_pack;
use repack::{Q4kPack, RepackCacheState};

/// Dequantized-weight cache: `(buffer address, byte-len, dtype) -> Arc<f32>`. See `weight_cache`.
type WeightCache = HashMap<(u64, DType), Arc<Vec<f32>>>;

/// RoPE frequency tables ([`math::rope_freqs`]) keyed by `(theta.to_bits(), rope_dim)`, the only
/// inputs a table depends on (a per-pair divisor is applied per angle, not baked in).
type RopeFreqCache = HashMap<(u32, usize), Arc<[f32]>>;

// ─── Q8_0 integer dot kernels ─────────────────────────────────────────────────
//
// Q8_0 weight layout: 34 bytes / 32 elements.  Bytes 0..2 = f16 scale `d`; bytes 2..34 = i8 qs.
// Activation comes in as a `Q8` super-block (256 elems), so one super-block covers 8 Q8_0 weight
// blocks.  Since both weight and activation are i8, we use the llama.cpp sign trick:
// `maddubs(abs(qw), sign(qw)·qx)` = `Σ qw[i]·qx[i]` without overflow into i16.

// ─── Q5_K integer dot kernels ─────────────────────────────────────────────────
//
// Q5_K block layout (176 bytes / 256 elems):
//   [f16 d][f16 dmin][scales[12]][qh[32]][ql[128]]
// q5 = (ql_nibble) | (((qh[l] >> bit) & 1) << 4)  ∈ 0..31  (UNSIGNED → maddubs works directly)
// Dot formula: d·sc·Σ(q5·qx) − dmin·m·Σqx  — identical structure to Q4_K.
// `q8.bsums` provides Σqx per 32-elem sub-block (precomputed in quantize_q8).

// ─── Batched dot kernels (prefill: m > 1) ────────────────────────────────────
//
// Each `vec_dot_qXk_batch(row, q8s, in_f, out)` is equivalent to calling
// `vec_dot_qXk(row, &q8s[r], in_f)` for every r, but decodes the weight row
// ONCE and loops over the m token activations with the pre-decoded data.
//
// Bit-identity guarantee: the per-token f32 result equals the single-token
// kernel exactly (integer dots have no rounding, same accumulation grouping).

// ── Q4_K batch ────────────────────────────────────────────────────────────────

// ── Q4_K 2-row tiled batch ────────────────────────────────────────────────────
//
// Process TWO output rows simultaneously so the Q8 activation data (loaded from
// L3 cache) is reused for both dots instead of loaded twice. This halves the L3
// bandwidth for Q8 reads which is the dominant bottleneck during large-batch prefill.
//
// `out_a` and `out_b` receive the dots for row `row_a` and `row_b` respectively.
// Bit-identical: each `out_x[r]` equals `vec_dot_q4k(row_x, &q8s[r], in_f)`.

// ── Q4_K 8-row tiled batch ────────────────────────────────────────────────────
//
// Process EIGHT output rows simultaneously: the Q8 activation zmm is loaded ONCE
// per (block, nibble-pair) and reused across all 8 row dots. This is 4× less
// activation traffic than the 2-row path and 8× less than the single-row path.
//
// `outs[i][r]` == `vec_dot_q4k(rows[i], &q8s[r], in_f)` — bit-identical to the
// single-token kernel (same per-block accumulation order; tiling only changes which
// rows are computed together, not the per-(row,token) arithmetic).

// ── Q6_K batch ────────────────────────────────────────────────────────────────

// ── Q8_0 batch ────────────────────────────────────────────────────────────────

// ── Q5_K batch ────────────────────────────────────────────────────────────────

// ─── Native 32-block int8 dot kernels (Q8_0 / Q5_0 at their OWN block size) ──────────────────────
//
// The K-quant/Q8_0 batch kernels above all group activations into 256-element super-blocks (`Q8`),
// which requires `in_f % 256 == 0` — true for most projections but NOT MoE's `down` projection,
// whose `in_f = n_ff_exp` can be any multiple of 32 (e.g. DiffusionGemma's 704 = 22×32). Q8_0/Q5_0's
// own native block is 32 elements, so this activation quantizes at THAT granularity instead —
// scalar only (no SIMD; this path is memory/allocation-bound, not compute-bound, so a plain scalar
// loop over int8 bytes already beats dequantizing the whole row to f32 first).

/// Hands out a process-unique [`CpuBuffer::uid`]. Monotonic and never reused, which is the whole
/// point: an address IS reused (a freed buffer's allocation, or a fresh mmap landing where the
/// previous model's was), so a cache keyed on one can hand back another weight's data.
fn next_buffer_uid() -> u64 {
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
}

/// A host buffer. Weights are **mapped** — a zero-copy [`TensorBytes`] view straight into the GGUF
/// mmap (read-only, no `memcpy`, no owned RAM). Everything the model writes (KV / conv / recurrent
/// state, per-step IO) is **owned** — a plain byte vec behind a `Mutex` (so `&dyn Buffer` stays
/// `Send + Sync` and writes are safe). `&dyn Buffer` reads go through `CpuBuffer::read`.
pub struct CpuBuffer {
    /// This buffer's identity for the backend's derived-data caches (`weight_cache`, the repack
    /// caches). It is a `uid` and not an address because those caches outlive a model: a reused
    /// `CpuBackend` (serve model reload) frees every buffer and maps a new file, and a stale entry
    /// keyed by an address the allocator or the kernel handed out again would be returned for a
    /// DIFFERENT weight — plausible numbers, no error. A uid is never handed out twice.
    uid: u64,
    store: CpuStore,
}

enum CpuStore {
    /// Locked through [`lock_bytes`], never `lock().unwrap()`.
    Owned(Mutex<Vec<u8>>),
    Mapped(TensorBytes),
    /// Read from the model file into the host arena on demand (`paging.dram`). The bytes are only
    /// valid while pinned, which is why every op pins what it reads before running — see
    /// [`CpuBackend::pin_op_weights`].
    Paged {
        store: Arc<paged::PagedWeights>,
        id: paged::PagedId,
        nbytes: usize,
    },
    /// An expert bank paged per expert: only `Op::MoeFfn` reads it, and only the experts its
    /// routing picked, which it pins itself once routing has run — see [`CpuBackend::moe_banks`].
    PagedExperts {
        store: Arc<paged::PagedWeights>,
        bank: paged::PagedExperts,
        nbytes: usize,
    },
}

/// A uniform read view over any storage (a `MutexGuard` for owned, the slice for mapped, a pin for
/// paged); all deref to `[u8]`.
enum CpuRead<'a> {
    Owned(std::sync::MutexGuard<'a, Vec<u8>>),
    Mapped(&'a TensorBytes),
    /// Holds the block resident for as long as the view lives.
    Pinned(infr_core::hostpager::Pin<'a>),
}

/// One expert bank as `Op::MoeFfn` reads it: expert `e`'s bytes through [`Bank::expert`].
enum Bank<'a> {
    /// Held as one view — mapped, owned, or paged whole — of `n_expert` slices `stride` bytes
    /// apart.
    Whole { bytes: CpuRead<'a>, stride: usize },
    /// Paged per expert: the op's routed experts, each pinned, and `None` for every other.
    Experts(Vec<Option<infr_core::hostpager::Pin<'a>>>),
}

impl Bank<'_> {
    fn expert(&self, e: usize) -> &[u8] {
        match self {
            Bank::Whole { bytes, stride } => &bytes[e * stride..(e + 1) * stride],
            Bank::Experts(pins) => pins[e].as_deref().unwrap_or_else(|| {
                panic!("cpu Op::MoeFfn read expert {e}, which its routing did not pin")
            }),
        }
    }
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl std::ops::Deref for CpuRead<'_> {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        match self {
            CpuRead::Owned(g) => g,
            CpuRead::Mapped(t) => t,
            CpuRead::Pinned(p) => p,
        }
    }
}

/// An owned buffer's bytes, poisoned or not.
///
/// A panic in an op poisons every owned buffer the op held (its outputs, a whole expert bank, a KV
/// cache), and `unwrap` would then fail every later graph that binds one. No in-tree caller reuses
/// a backend after a panic (each drops it and its buffers), but a library caller that catches the
/// panic and keeps the backend would be stuck with it, so the poison is cleared here.
///
/// Only the locks are usable again: after a panic the buffers' CONTENTS are unspecified (a KV row
/// an earlier `WriteKv` of the failed graph wrote is not marked as such). A caller that catches the
/// panic must discard or rewind its session state, as every in-tree caller does by dropping it.
fn lock_bytes(m: &Mutex<Vec<u8>>) -> std::sync::MutexGuard<'_, Vec<u8>> {
    m.lock().unwrap_or_else(|poisoned| {
        m.clear_poison();
        poisoned.into_inner()
    })
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl CpuBuffer {
    /// A writable buffer over `bytes` (KV, recurrent state, per-step IO).
    fn owned_buf(bytes: Vec<u8>) -> Self {
        Self {
            uid: next_buffer_uid(),
            store: CpuStore::Owned(Mutex::new(bytes)),
        }
    }
    /// A read-only zero-copy view of a GGUF mmap region (weights).
    fn mapped_buf(bytes: TensorBytes) -> Self {
        Self {
            uid: next_buffer_uid(),
            store: CpuStore::Mapped(bytes),
        }
    }
    /// Read view of the bytes (zero-copy for mapped weights; mutex guard for owned buffers; a pin
    /// for paged ones).
    ///
    /// # Panics
    /// If a PAGED weight is not resident. This path cannot read from disk — it has no way to
    /// report an I/O failure — so residency is established first, by the op's pin pre-step
    /// ([`CpuBackend::pin_op_weights`]), which runs before any op body and does return errors. A
    /// panic here means an op read a weight its `Op::io()` did not list.
    fn read(&self) -> CpuRead<'_> {
        match &self.store {
            CpuStore::Owned(m) => CpuRead::Owned(lock_bytes(m)),
            CpuStore::Mapped(t) => CpuRead::Mapped(t),
            CpuStore::Paged { store, id, .. } => CpuRead::Pinned(store.try_pin(*id).expect(
                "cpu backend: a paged weight was read without being pinned first — the op's \
                 Op::io() reads must name every weight its body reads",
            )),
            CpuStore::PagedExperts { .. } => panic!(
                "cpu backend: an expert bank paged per expert was read whole — only \
                 Op::MoeFfn reads one, through its routed experts' pins"
            ),
        }
    }
    /// Mutable owned storage; panics for mapped (read-only) weights.
    fn owned(&self) -> std::sync::MutexGuard<'_, Vec<u8>> {
        match &self.store {
            CpuStore::Owned(m) => lock_bytes(m),
            CpuStore::Mapped(_) | CpuStore::Paged { .. } | CpuStore::PagedExperts { .. } => {
                panic!("cpu backend: write to a read-only weight buffer")
            }
        }
    }
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl Buffer for CpuBuffer {
    fn len_bytes(&self) -> usize {
        match &self.store {
            CpuStore::Owned(m) => lock_bytes(m).len(),
            CpuStore::Mapped(t) => t.len(),
            CpuStore::Paged { nbytes, .. } | CpuStore::PagedExperts { nbytes, .. } => *nbytes,
        }
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
}

pub struct CpuBackend {
    /// Dequantized-weight cache keyed by the bound buffer's `(uid, dtype)` (weights are bound the
    /// same every step, so dequant once and reuse). Only the small norm weights (`RmsNorm` /
    /// `QkNorm`) land here — the large `Op::Linear` weights are streamed row-by-row instead (see
    /// that arm), so this never holds the whole model in f32. The uid is what makes a reused
    /// `CpuBackend` (serve model reload) safe: a freed weight's ADDRESS can be handed out again for
    /// a different weight, and an address key would then return the previous model's f32 (see
    /// [`CpuBuffer::uid`]).
    weight_cache: Mutex<WeightCache>,
    /// RoPE frequency tables, built once per distinct `(theta, rope_dim)` for the backend's life:
    /// each entry costs one correctly rounded `powf` per pair, which a one-row decode op would
    /// otherwise pay on every call. A model has a table per distinct base (gemma-3: the local
    /// and the global one), so this stays a handful of entries.
    rope_freq_cache: Mutex<RopeFreqCache>,
    /// (layer, expert)-granular repack cache for the interleaved-x8 Q4_K GEMM ([`Q4kPack`]):
    /// keyed by the expert weight slice's [`repack::PackKey`] (same identity argument as
    /// `weight_cache`, extended to a slice WITHIN a buffer). ggml pays
    /// its `block_q4_Kx8` repack once at LOAD; this pays it once per (expert, session) instead
    /// of once per CALL. Byte-budgeted (`kernels.cpu.repack_mb`, default 4096 MiB): over budget,
    /// packs are built transient and not inserted. The `usize` is the current cached-bytes total.
    #[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
    repack_cache: Mutex<RepackCacheState>,
    /// Persistent spin-pool for the op interpreter's parallel loops (see `pool.rs`, threadpool
    /// restructure phase 2). Built on first use so backends constructed for tests/tiny work
    /// never spawn threads; `execute` builds it up front only for a graph with an `Op::Linear`,
    /// to place the dispatching thread for the walk.
    pool: std::sync::OnceLock<pool::SpinPool>,
    /// The prefill `Op::Linear` cache blocking ([`prefill::Tiling`]) for `pool`'s threads, worked
    /// out with the pool and dropped with it.
    tiling: std::sync::OnceLock<prefill::Tiling>,
    /// The engine configuration this backend reads its knobs from — one value, held for the
    /// backend's whole life, borrowed (never cloned) at every read site. The knobs it reads are
    /// the `kernels.cpu` ones ([`infr_core::config::CpuCfg`]), `prof.prof_ops` and
    /// `debug.moe_counts{,_dump}` and `debug.cpu_op_hash`.
    ///
    /// Every construction site inside this repo goes through [`CpuBackend::new_with`] (the seam
    /// threads its `Arc<Config>` into them). [`CpuBackend::new`] survives as the ENV-SOURCED twin
    /// for a library caller that has no config of its own: ONE
    /// [`infr_core::config::Config::load_from_env`] per backend, in place of the scattered
    /// per-read `std::env::var` calls it replaced. It is not a bridge to be deleted — it is the
    /// documented no-argument constructor.
    cfg: Arc<Config>,
    /// Query rows one `Op::Attention` task runs for one head: [`ATTN_QUERY_BLOCK`]. A field so a
    /// test can set 1, the one-pair-per-task decomposition the blocking replaced.
    attn_query_block: usize,
    /// Whether `Op::Attention` reads an f16 or f32 KV cache in place when it can. A field so a
    /// test can switch it off and get the prefix materialized to f32, the path it replaced.
    attn_kv_in_place: bool,
    /// This backend's identity for the per-op hash tap (`debug.cpu_op_hash`, [`op_hash`]): its
    /// backend ordinal and the number of the next graph it records.
    op_hash: op_hash::TapCounter,
    /// The emulated reference's roundings ([`Self::reference_emulating`]); `None` for every other
    /// backend.
    emulation: Option<Arc<emulation::Emulation>>,
    /// What [`Backend::capabilities`] reports as `combined_gu`: pinned by
    /// [`Self::reference_emulating`] to the emulated GPU's, so the runner fuses gate and up the
    /// way that GPU's graphs did.
    combined_gu: bool,
    /// What [`Backend::capabilities`] reports as `gated_rmsnorm`: pinned by
    /// [`Self::reference_emulating`] to whether the emulated GPU run fused the silu-gated
    /// RMSNorm, so the runner emits `Op::GatedRmsNorm` where that run did.
    gated_rmsnorm: bool,
    /// The last refusal an emulated run made ([`Self::emulation_refusal`]).
    emulation_refusal: Mutex<Option<String>>,
    /// The phase [`Backend::op_phase`] last set, which the emulation's table is keyed by:
    /// `false` prefill, `true` decode.
    decode_phase: std::sync::atomic::AtomicBool,
    /// The forwards an emulated reference has executed of each graph ([`precision::graph_id`])
    /// in each phase, which number its forwards as the GPU's precision log numbered the run's:
    /// the table can hold an op forward by forward.
    ///
    /// [`precision::graph_id`]: infr_core::precision::graph_id
    emulated_forwards: Mutex<HashMap<(infr_core::precision::Phase, u64), u32>>,
    /// A test's deliberate fault: `Op::MoeFfn` reads a bank held whole at twice its expert
    /// stride, so its upper experts slice past the bank's end inside the pool's tasks.
    #[cfg(test)]
    double_whole_bank_stride: std::sync::atomic::AtomicBool,
    /// A test's route pin: prefill `Op::Linear` skips the packed GEMM, so a host that has it can
    /// still run the per-row and 8-row Q4_K / Q5_K / Q6_K routes.
    #[cfg(test)]
    per_row_only: std::sync::atomic::AtomicBool,
    /// How many prefill `Op::Linear`s ran on the decode-once kernels ([`Self::linear_rows`]), so
    /// a test can tell which route a weight took.
    #[cfg(test)]
    decoded_linears: std::sync::atomic::AtomicUsize,
    /// How many sides (K or V) of `Op::Attention` were read in place rather than materialized to
    /// f32, so a test can tell which path a cache took.
    #[cfg(test)]
    kv_sides_in_place: std::sync::atomic::AtomicUsize,
    /// How many prefill `Op::MoeFfn` expert GEMM tasks ran cache blocked
    /// ([`Self::moe_blocked_tasks`]).
    moe_blocked_tasks: std::sync::atomic::AtomicUsize,
    /// The same tasks by the route each ran blocked on, so a test can tell which routes ran.
    #[cfg(test)]
    moe_blocked_routes: Mutex<HashMap<moe::ExpertRoute, usize>>,
}

/// `default()` is `new()` — the env-sourced bridge, NOT `Config::default()`. Keeping them the same
/// value is what makes this behaviour-preserving: `CpuBackend` used to derive `Default`
/// and `new()` was `default()`, and every knob was read from the environment further down.
impl Default for CpuBackend {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl CpuBackend {
    /// A backend on the shipped configuration, with the environment folded in (see the `cfg`
    /// field). Prefer [`Self::new_with`] when you have a `Config`; nothing in this repo calls this.
    ///
    /// # Panics
    ///
    /// When an `INFR_*` variable holds a value the engine rejects (a malformed number, say):
    /// the message names the variable. It never falls back to the defaults, which would drop the
    /// setting unannounced. A caller that must handle the error builds the config with
    /// [`Config::load_from_env`] and calls [`Self::new_with`].
    pub fn new() -> Self {
        Self::new_with(Arc::new(Self::config_from_env()))
    }

    /// A backend that reads its knobs from `cfg`. This is the constructor the campaign is heading
    /// for: no environment, and two backends with different configurations can coexist in one
    /// test, with ONE exception: `kernels.cpu.max_tier` is a process-wide debug switch. Every
    /// construction applies it ([`infr_core::simd::set_max`]; unset = no ceiling, the widest
    /// tier the CPU has; a ceiling above the CPU's widest runs the widest, and so does another
    /// architecture's tier, with a warning), so the backend built last decides the SIMD tier of
    /// every kernel and math slice for every backend in the process. Only speed is at stake:
    /// every tier gives the same bits.
    pub fn new_with(cfg: Arc<Config>) -> Self {
        if let Some(t) = cfg.kernels.cpu.max_tier.filter(|t| !t.native()) {
            tracing::warn!(
                "kernels.cpu.max_tier = {:?} is not a tier of this CPU's architecture: no ceiling",
                t.name()
            );
        }
        infr_core::simd::set_max(cfg.kernels.cpu.max_tier);
        Self {
            weight_cache: Mutex::default(),
            rope_freq_cache: Mutex::default(),
            repack_cache: Mutex::default(),
            pool: std::sync::OnceLock::new(),
            tiling: std::sync::OnceLock::new(),
            cfg,
            attn_query_block: ATTN_QUERY_BLOCK,
            attn_kv_in_place: true,
            op_hash: op_hash::TapCounter::default(),
            emulation: None,
            combined_gu: false,
            gated_rmsnorm: false,
            emulation_refusal: Mutex::default(),
            decode_phase: std::sync::atomic::AtomicBool::new(false),
            emulated_forwards: Mutex::default(),
            #[cfg(test)]
            double_whole_bank_stride: std::sync::atomic::AtomicBool::new(false),
            #[cfg(test)]
            per_row_only: std::sync::atomic::AtomicBool::new(false),
            #[cfg(test)]
            decoded_linears: std::sync::atomic::AtomicUsize::new(0),
            #[cfg(test)]
            kv_sides_in_place: std::sync::atomic::AtomicUsize::new(0),
            moe_blocked_tasks: std::sync::atomic::AtomicUsize::new(0),
            #[cfg(test)]
            moe_blocked_routes: Mutex::default(),
        }
    }

    /// A backend in REFERENCE mode: every quantized `Op::Linear` (dense and MoE-expert) decodes
    /// its weight to f32 and takes a plain f32 dot, so the only error left is the weight's own
    /// quantization. The production path instead quantizes the ACTIVATIONS to int8 (the
    /// llama.cpp `vec_dot_*_q8_K` regime) — same arithmetic ggml uses, and ~2-3 orders of
    /// magnitude cheaper, but it carries ~4e-3 relative error on every dtype. That error flips
    /// greedy tokens at Q2_K, and at Q4_K it can still flip a near tie, which is why a GPU-vs-CPU
    /// token comparison must use THIS mode as its oracle rather than the production kernels (see
    /// `gpu_seam_matches_cpu_qwen3_q2k`): the GPU's f32 dequant GEMV is ~1e-7 against the host
    /// decode, so the int8 CPU leg was the drifting one.
    ///
    /// Reference mode is for oracles and triage only — it is far slower and it is NOT what the
    /// CPU goldens pin (`cpu_golden_qwen3` = the production int8 path).
    ///
    /// The mode is the `kernels.cpu.reference` config field and this is the shorthand for
    /// setting it — `new()`'s configuration with that one field flipped, so an oracle run still
    /// honours the same `kernels.cpu.*` knobs the production backend does. It has no env key and
    /// never had one: the caller chooses the mode, which is the shape the rest of the campaign
    /// converges on.
    ///
    /// # Panics
    ///
    /// As [`Self::new`], when an `INFR_*` variable holds a value the engine rejects.
    pub fn reference() -> Self {
        Self::reference_with(Arc::new(Self::config_from_env()))
    }

    /// [`Config::load_from_env`], or a panic naming the rejected variable.
    fn config_from_env() -> Config {
        Config::load_from_env().unwrap_or_else(|e| panic!("invalid INFR_* environment: {e}"))
    }

    /// [`Self::reference`] on a CALLER-supplied configuration — the same `kernels.cpu.reference`
    /// flip, applied to the config the caller already holds instead of one built from the
    /// environment. The seam uses this (it owns an `Arc<Config>` and must not re-read the
    /// environment); `reference()` stays as the shorthand for callers that have none.
    pub fn reference_with(cfg: Arc<Config>) -> Self {
        let mut cfg = (*cfg).clone();
        cfg.kernels.cpu.reference = true;
        Self::new_with(Arc::new(cfg))
    }

    /// [`Self::reference_with`] computing what a GPU run declared it computed: each op's
    /// activations, weights and KV store sources rounded as `emulation` says
    /// ([`emulation::Emulation`]). `combined_gu` is the emulated GPU's
    /// [`Capabilities::combined_gu`] and `gated_rmsnorm` whether that run fused the silu-gated
    /// RMSNorm ([`Capabilities::gated_rmsnorm`]), which this backend reports so the runner builds
    /// the graphs that GPU ran. A graph op the table has no entry for makes `execute` fail.
    pub fn reference_emulating(
        cfg: Arc<Config>,
        emulation: Arc<emulation::Emulation>,
        combined_gu: bool,
        gated_rmsnorm: bool,
    ) -> Self {
        Self {
            emulation: Some(emulation),
            combined_gu,
            gated_rmsnorm,
            ..Self::reference_with(cfg)
        }
    }

    /// An error unless this emulated reference executed, of every graph the emulated GPU run
    /// counted, as many forwards as that run did: what a caller checks once the emulated run is
    /// over, since each forward's own check sees only that it did not run too many. `Ok` for any
    /// other backend.
    pub fn emulated_forwards_check(&self) -> std::result::Result<(), String> {
        match &self.emulation {
            Some(e) => e.check_forwards_run(
                &self
                    .emulated_forwards
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner),
            ),
            None => Ok(()),
        }
    }

    /// The error of an emulated run that its table cannot reproduce (an op or part the report
    /// did not file, a rounding no arm emulates), recorded so that a caller can tell it from any
    /// other failure of the run: the runner turns every backend error into text.
    fn refuse(&self, msg: String) -> infr_core::error::Error {
        *self
            .emulation_refusal
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(msg.clone());
        infr_core::error::Error::Backend(msg)
    }

    /// The reason this backend last refused an emulated run, taking it: `None` when it made no
    /// refusal, so that a failed run was something else.
    pub fn emulation_refusal(&self) -> Option<String> {
        self.emulation_refusal
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take()
    }

    /// Drop the spin pool and its threads; the next [`Backend::execute`] that needs one builds a
    /// new one. For a caller that keeps this backend between generations for its caches but not
    /// its threads: measured on 2026-11-15, a pool kept across ERNIE-4.5-21B-A3B requests
    /// prefilled about 10% slower than one built per request (docs/backlog.md, B179). An idle
    /// backend then holds no threads either.
    pub fn release_pool(&mut self) {
        self.pool = std::sync::OnceLock::new();
        self.tiling = std::sync::OnceLock::new();
    }

    /// How many prefill `Op::MoeFfn` expert GEMM tasks this backend has run cache blocked
    /// (`kernels.cpu.moe_blocking`) over its whole life, cumulative across graphs, so a caller
    /// can confirm the blocking reached its buckets.
    pub fn moe_blocked_tasks(&self) -> usize {
        self.moe_blocked_tasks
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    /// The number of threads a job on this backend's pool runs on (the caller and the workers),
    /// once an [`Backend::execute`] has built it: the rayon pool size of the thread that built
    /// it. `None` before. Lets a test confirm the thread count it asked for is the one it got.
    pub fn pool_threads(&self) -> Option<usize> {
        self.pool.get().map(pool::SpinPool::threads)
    }

    fn pool(&self) -> &pool::SpinPool {
        self.pool
            .get_or_init(|| pool::SpinPool::new(&self.cfg.kernels.cpu))
    }

    /// The prefill `Op::Linear` blocking for this backend's pool: the caches one of its threads
    /// gets ([`infr_plat::cache::Caches::per_thread`]) and the `kernels.cpu.prefill_*` sizes.
    fn tiling(&self) -> &prefill::Tiling {
        self.tiling.get_or_init(|| {
            let caches = infr_plat::cache::Caches::detect();
            let threads = self.pool().threads();
            let share = caches.per_thread(threads, infr_plat::cpu::allowed_logical());
            static LOGGED: std::sync::Once = std::sync::Once::new();
            LOGGED.call_once(|| {
                tracing::debug!(
                    "cpu prefill tiling: {:?} caches, {} logical, {threads} threads: {share:?}",
                    caches.source,
                    caches.logical
                );
            });
            prefill::Tiling::new(share, threads, &self.cfg.kernels.cpu)
        })
    }

    /// The packed GEMM's token tile: `kernels.cpu.packed_tile`, else
    /// [`repack::DEFAULT_PACKED_TILE`].
    fn packed_tile(&self) -> repack::PackedTile {
        self.cfg
            .kernels
            .cpu
            .packed_tile
            .unwrap_or(repack::DEFAULT_PACKED_TILE)
    }

    /// Add each activation row's sparse part ([`Q8::hi`], [`vec_dot_hi`]) into a prefill
    /// `Op::Linear`'s o-major output `out` (`out[o * m + r]`) over the weight rows `wbytes`
    /// (`bpr` bytes each). Each value becomes `dense + vec_dot_hi(..)`, the one-row route's
    /// expression ([`HiBatch`] computes the same bits for many weight rows at once); rows with
    /// no sparse part are not touched, and when no row has one nothing runs. (The packed GEMM's
    /// row-major output takes its parts in [`Self::linear_packed`].)
    fn add_hi(
        &self,
        dt: DType,
        wbytes: &[u8],
        bpr: usize,
        in_f: usize,
        q8s: &[Q8],
        out: &mut [f32],
    ) {
        let Some(hb) = HiBatch::new(dt, in_f, q8s) else {
            return;
        };
        // Each task owns a run of whole weight rows' columns.
        let m = q8s.len();
        self.pool()
            .for_chunks_mut(out, HI_ROWS * m, 1, &|c, block| {
                hb.add_o_major(wbytes, bpr, c * HI_ROWS, block.len() / m, block, m);
            });
    }

    /// Record one `Op::Linear` for the test tap (`linear_tap`): the `rows` of its activation
    /// `xs` (`m × in_f`), its output `out` (`m × out_f`), and each row recomputed exactly from the
    /// weight rows `wbytes` (`bpr` bytes each, stored as `dt`).
    #[allow(clippy::too_many_arguments)]
    fn tap_linear(
        &self,
        op_idx: usize,
        dt: DType,
        wbytes: &[u8],
        bpr: usize,
        xs: &[f32],
        out: &[f32],
        m: usize,
        in_f: usize,
        out_f: usize,
        rows: &[usize],
    ) {
        // Each row three ways: as it is, and after a round trip through each production
        // activation quantizer.
        let sim = |block| linear_tap::ActSim {
            block,
            keep: 0,
            ratio: 0,
            qmax: 127,
            split: false,
            sub: 0,
            emax: 0,
        };
        let variants: Vec<[Vec<f32>; 3]> = rows
            .iter()
            .map(|&r| {
                let x = &xs[r * in_f..r * in_f + in_f];
                [
                    x.to_vec(),
                    quant::dequantize_q8(&quantize_q8(x)),
                    sim(32).round_trip(x),
                ]
            })
            .collect();
        let exact: Vec<Vec<[f64; 3]>> = self.pool().collect(out_f, &|o| {
            let w = bytes_to_f32(&wbytes[o * bpr..o * bpr + bpr], dt);
            let dot = |x: &[f32]| w.iter().zip(x).map(|(&a, &b)| a as f64 * b as f64).sum();
            variants
                .iter()
                .map(|v| [dot(&v[0]), dot(&v[1]), dot(&v[2])])
                .collect()
        });
        let rows = rows
            .iter()
            .enumerate()
            .map(|(k, &r)| linear_tap::TappedRow {
                row: r,
                x: xs[r * in_f..r * in_f + in_f].to_vec(),
                out: out[r * out_f..r * out_f + out_f].to_vec(),
                exact: exact.iter().map(|e| e[k][0]).collect(),
                exact_q256: exact.iter().map(|e| e[k][1]).collect(),
                exact_q32: exact.iter().map(|e| e[k][2]).collect(),
            })
            .collect();
        linear_tap::record(linear_tap::TappedLinear {
            op_idx,
            dtype: dt,
            m,
            in_f,
            out_f,
            rows,
        });
    }

    /// The repack cache's byte budget (`kernels.cpu.repack_mb`, MiB → bytes), read by
    /// [`Self::q4k_pack_for`].
    #[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
    pub(crate) fn repack_budget_bytes(&self) -> usize {
        self.cfg.kernels.cpu.repack_mb * 1024 * 1024
    }

    /// Fetch-or-build the [`Q4kPack`] for one weight bank slice (see `repack_cache`'s doc).
    /// `key` identifies the slice by its buffer's uid + byte range — see [`repack::PackKey`].
    /// SAFETY-adjacent note: callers only reach this from the VNNI ilv path, which implies AVX2
    /// for the pack expansion.
    #[cfg(target_arch = "x86_64")]
    pub(crate) fn q4k_pack_for(
        &self,
        key: repack::PackKey,
        w: &[u8],
        in_f: usize,
        out_f: usize,
    ) -> Arc<Q4kPack> {
        if let Some(p) = self.repack_cache.lock().unwrap().0.get(&key) {
            return p.clone();
        }
        let pack = Arc::new(unsafe { q4k_pack(w, in_f, out_f) });
        let bytes = pack.bytes();
        // Re-check under the lock: another thread may have inserted `key` between our miss and here.
        let mut guard = self.repack_cache.lock().unwrap();
        repack::cache_insert_if_absent(&mut guard, key, pack, bytes, self.repack_budget_bytes())
    }

    /// Prefill `Op::Linear` on the packed VNNI GEMM (see [`linear_packed_ok`]): `out` is the
    /// row-major `[m, out_f]` result, written in full. Each task packs its 8-row groups into its
    /// thread's scratch groups and runs the GEMM over the tokens in [`prefill`]'s blocking: the
    /// pack costs one pass over the groups' weights, which the tokens of a span share, and
    /// nothing is held past the call. The
    /// `out_f % 8` tail rows take the per-row batch kernels. Every kernel here is bit-identical
    /// to the single-token one, so the result does not depend on the route. Rows with a sparse
    /// activation part ([`Q8::hi`]) get it added as every route adds it (`dense +
    /// vec_dot_hi(..)`, through [`HiBatch`]).
    #[cfg(target_arch = "x86_64")]
    fn linear_packed<const CAP: bool>(
        &self,
        dt: DType,
        wbytes: &[u8],
        in_f: usize,
        out_f: usize,
        q8s: &[Q8],
        out: &mut [f32],
    ) {
        let m = q8s.len();
        assert_eq!(out.len(), m * out_f);
        let (nb, bpr, groups) = (in_f / 256, wbytes.len() / out_f, out_f / 8);
        let gout = repack::GemmOut::row_major(out, out_f);
        let tile = self.packed_tile();
        let b = self.tiling().blocks_for(
            "packed GEMM",
            dt,
            prefill::Shape {
                units: groups,
                unit_rows: 8,
                unit_bytes: repack::packed_group_bytes(dt, nb),
                token_bytes: q8s[0].bytes(),
                tile: tile.tokens(),
                kernel: prefill::Kernel::Packed,
                m,
            },
        );
        let rows = |g: usize| -> [&[u8]; 8] {
            std::array::from_fn(|i| &wbytes[(8 * g + i) * bpr..(8 * g + i + 1) * bpr])
        };
        for span in b.spans(m) {
            let (q8span, sout) = (&q8s[span.clone()], gout.tokens_from(span.start));
            // The sparse activation parts ([`HiBatch`]): each GEMM task adds them to its own
            // groups' results while it holds those weight rows, so they read no weight memory
            // again.
            let hb = HiBatch::new(dt, in_f, q8span);
            self.pool().run(b.tasks(groups), &|task| {
                let gs = b.task_units(task, groups);
                // SAFETY: `linear_packed_ok` checked AVX-512BW + VNNI; each task writes only its
                // own groups' rows `8 * gs.start..8 * gs.end` of `out`, which outlives the `run`.
                unsafe {
                    repack::pack_and_gemm_groups(
                        dt,
                        &rows,
                        gs.clone(),
                        nb,
                        q8span,
                        b.token_blocks(0..span.len()),
                        sout,
                        tile,
                    )
                };
                if let Some(hb) = &hb {
                    // One allocation per task (`chunk_len` i32s: 16 per distinct element and
                    // block); the thread-local scratch (`moe::with_block_scratch`) holds f32s, so
                    // is not reused.
                    let mut tab = vec![0i32; hb.chunk_len()];
                    for g in gs {
                        hb.for_group(wbytes, bpr, 8 * g, 8, &mut tab, |r, acc| {
                            // SAFETY: as the GEMM's stores: this task's group, rows `8g..8g + 8`.
                            unsafe { sout.add8(8 * g, r, acc) }
                        });
                    }
                }
            });
        }
        let tail = out_f - 8 * groups;
        if tail > 0 {
            let mut cols = vec![0f32; tail * m];
            self.pool().for_chunks_mut(&mut cols, m, 1, &|i, col| {
                let o = 8 * groups + i;
                let row = &wbytes[o * bpr..(o + 1) * bpr];
                match dt {
                    DType::Q4K => vec_dot_q4k_batch::<CAP>(row, q8s, in_f, col),
                    DType::Q5K => vec_dot_q5k_batch::<CAP>(row, q8s, in_f, col),
                    _ => vec_dot_q6k_batch::<CAP>(row, q8s, in_f, col),
                }
            });
            if let Some(hb) = &HiBatch::new(dt, in_f, q8s) {
                hb.add_o_major(wbytes, bpr, 8 * groups, tail, &mut cols, m);
            }
            for (i, col) in cols.chunks(m).enumerate() {
                for (r, &v) in col.iter().enumerate() {
                    out[r * out_f + 8 * groups + i] = v;
                }
            }
        }
    }

    /// Prefill per-row `Op::Linear` on the decode-once kernels ([`kernels::rows`]) where `dt` has
    /// one at this tier and it pays: Q4_K and Q6_K (and Q8_0 where [`q8_0_decodes_once`] says so,
    /// below AVX-512) on `q8s` (the 256-element activation, empty when the route took
    /// the 32-element one), Q5_0 on `q8s32`. Writes every value of the o-major `out_t` in
    /// [`prefill::for_decoded_rows_mut`]'s blocking and returns true; returns false, writing
    /// nothing, where there is no such kernel, and the caller runs the batch kernels.
    #[cfg(target_arch = "x86_64")]
    fn linear_rows<'w, const CAP: bool>(
        &self,
        dt: DType,
        in_f: usize,
        q8s: &[Q8],
        q8s32: &[Q8x32],
        row: &(dyn Fn(usize) -> &'w [u8] + Sync),
        out_t: &mut [f32],
    ) -> bool {
        use kernels::rows::{Q4kRows, Q5_0Rows, Q6kRows, Q8_0Rows, RowDots};
        fn go<'w, K: RowDots>(
            be: &CpuBackend,
            dt: DType,
            k: Option<K>,
            row: &(dyn Fn(usize) -> &'w [u8] + Sync),
            acts: &[K::Act],
            out_t: &mut [f32],
        ) -> bool {
            let Some(k) = k else { return false };
            prefill::for_decoded_rows_mut(be.pool(), be.tiling(), dt, &k, row, acts, out_t);
            #[cfg(test)]
            be.decoded_linears
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            true
        }
        match dt {
            DType::Q8_0 if !q8s.is_empty() && q8_0_decodes_once::<CAP>() => {
                go(self, dt, Q8_0Rows::<CAP>::new(in_f), row, q8s, out_t)
            }
            DType::Q4K if !q8s.is_empty() => {
                go(self, dt, Q4kRows::<CAP>::new(in_f), row, q8s, out_t)
            }
            DType::Q6K if !q8s.is_empty() => {
                go(self, dt, Q6kRows::<CAP>::new(in_f), row, q8s, out_t)
            }
            DType::Q5_0 if !q8s32.is_empty() => {
                go(self, dt, Q5_0Rows::<CAP>::new(in_f), row, q8s32, out_t)
            }
            _ => false,
        }
    }

    /// Off x86-64 there are no decode-once kernels: every per-row route runs the batch kernels.
    #[cfg(not(target_arch = "x86_64"))]
    fn linear_rows<'w, const CAP: bool>(
        &self,
        _dt: DType,
        _in_f: usize,
        _q8s: &[Q8],
        _q8s32: &[Q8x32],
        _row: &(dyn Fn(usize) -> &'w [u8] + Sync),
        _out_t: &mut [f32],
    ) -> bool {
        false
    }

    /// Note a staged `Op::MoeFfn` GEMM task's [`moe::expert_gemm_range`] result: the route it
    /// ran cache blocked on, or [`moe::ExpertRoute::Fixed`] where it did not.
    #[inline]
    fn note_expert_task(&self, route: moe::ExpertRoute) {
        if route == moe::ExpertRoute::Fixed {
            return;
        }
        self.moe_blocked_tasks
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        #[cfg(test)]
        {
            *self
                .moe_blocked_routes
                .lock()
                .unwrap()
                .entry(route)
                .or_default() += 1;
        }
    }

    /// Wrap a zero-copy GGUF mmap view as a read-only weight buffer (no allocation, no `memcpy`).
    pub fn map_weight(&self, bytes: TensorBytes) -> Box<dyn Buffer> {
        Box::new(CpuBuffer::mapped_buf(bytes))
    }

    /// Wrap a registered paged weight (see [`paged::PagedWeights`]) as a read-only weight buffer.
    /// Nothing is read here: the bytes arrive on the first pin.
    pub fn paged_weight(
        &self,
        store: Arc<paged::PagedWeights>,
        id: paged::PagedId,
        nbytes: usize,
    ) -> Box<dyn Buffer> {
        Box::new(CpuBuffer {
            uid: next_buffer_uid(),
            store: CpuStore::Paged { store, id, nbytes },
        })
    }

    /// Wrap an expert bank registered per expert (see [`paged::PagedWeights::register_experts`])
    /// as a read-only weight buffer. Nothing is read here: `Op::MoeFfn` pins the experts it routes
    /// to.
    pub fn paged_experts_weight(
        &self,
        store: Arc<paged::PagedWeights>,
        bank: paged::PagedExperts,
        nbytes: usize,
    ) -> Box<dyn Buffer> {
        Box::new(CpuBuffer {
            uid: next_buffer_uid(),
            store: CpuStore::PagedExperts {
                store,
                bank,
                nbytes,
            },
        })
    }

    /// Pin every paged weight `op` READS, returning guards that keep them resident until dropped.
    ///
    /// Driven by [`Op::io`], the same exhaustive enumeration the multi-device pipeline executor
    /// uses — so a new `Op` variant cannot forget to declare its reads here without also failing
    /// that. A weight an op reads without listing panics at `CpuBuffer::read` rather than silently
    /// reading an evicted slot.
    ///
    /// An expert bank paged per expert is skipped for `Op::MoeFfn`, which pins its routed experts
    /// itself ([`Self::moe_banks`]) — which ones is not known until its router has run. Any other op
    /// naming one is refused: nothing else reads a bank, and reading all of it would defeat the
    /// point of paging it by expert.
    fn pin_op_weights<'b>(
        &self,
        op: &Op,
        g: &Graph,
        bindings: &'b Bindings<'b>,
    ) -> Result<Vec<infr_core::hostpager::Pin<'b>>> {
        let mut pins = Vec::new();
        let t0 = std::time::Instant::now();
        let mut waited_on: Option<&paged::PagedWeights> = None;
        for id in op.io().0 {
            let Some(buf) = bindings.get(id) else {
                continue;
            };
            // Not every bound operand is a `CpuBuffer` in every test harness; a non-CPU buffer
            // cannot be paged, so it is simply not ours to pin.
            let Some(cb) = buf.as_any().downcast_ref::<CpuBuffer>() else {
                continue;
            };
            match &cb.store {
                CpuStore::Paged { store, id, .. } => {
                    pins.push(store.pin_as(*id, paged::whole_insert(g.weight_reuse))?);
                    waited_on = Some(store);
                }
                CpuStore::PagedExperts { .. } if matches!(op, Op::MoeFfn { .. }) => {}
                CpuStore::PagedExperts { .. } => {
                    return Err(infr_core::error::Error::backend(format!(
                        "cpu backend: {} reads an expert bank paged per expert, which only \
                         Op::MoeFfn can read",
                        infr_core::prof::op_label(op, g)
                    )))
                }
                CpuStore::Owned(_) | CpuStore::Mapped(_) => {}
            }
        }
        if let Some(store) = waited_on {
            store.note_wait(t0.elapsed());
        }
        Ok(pins)
    }

    /// The expert banks of one `Op::MoeFfn`, ready to read for the experts in `routed`.
    ///
    /// A bank paged per expert gets exactly those experts pinned, and nothing else read; any other
    /// bank is read whole, as before. The pins of every bank go out in one wave on
    /// [`infr_core::blockio::IO_FANOUT`] threads of their own, so a decode step's misses — a few
    /// experts in each of three banks — are read concurrently rather than one after another. Not
    /// on the compute pool: a run held to one compute thread (`-t 1`) would otherwise read one
    /// expert at a time. More lanes than that would only queue on the file's handles.
    ///
    /// Which end of the recency order they go to is [`paged::expert_insert`]'s call: the most
    /// recent for a decode step, the cold end for a chunk that sweeps most of every bank.
    fn moe_banks<'b>(
        &self,
        bufs: &[&'b CpuBuffer],
        n_expert: usize,
        routed: &[usize],
        reuse: infr_core::graph::WeightReuse,
    ) -> Result<Vec<Bank<'b>>> {
        let mut jobs: Vec<(usize, usize)> = Vec::new();
        let mut store: Option<&'b paged::PagedWeights> = None;
        for (i, b) in bufs.iter().enumerate() {
            if let CpuStore::PagedExperts { store: s, bank, .. } = &b.store {
                if bank.n_expert() != n_expert {
                    return Err(infr_core::error::Error::backend(format!(
                        "cpu Op::MoeFfn: a bank registered with {} experts is routed over {n_expert}",
                        bank.n_expert()
                    )));
                }
                jobs.extend(routed.iter().map(|&e| (i, e)));
                store = Some(s);
            }
        }
        let mut pinned: Vec<Vec<Option<infr_core::hostpager::Pin<'b>>>> = bufs
            .iter()
            .map(|b| match b.store {
                CpuStore::PagedExperts { .. } => (0..n_expert).map(|_| None).collect(),
                _ => Vec::new(),
            })
            .collect();
        if let Some(store) = store {
            let t0 = std::time::Instant::now();
            let insert = paged::expert_insert(routed.len(), n_expert, reuse);
            let lanes = infr_core::blockio::IO_FANOUT.min(jobs.len());
            let jobs = &jobs;
            let pin_lane = &|lane: usize| {
                jobs.iter()
                    .skip(lane)
                    .step_by(lanes)
                    .map(|&(i, e)| {
                        let CpuStore::PagedExperts { store, bank, .. } = &bufs[i].store else {
                            unreachable!("only per-expert banks were queued");
                        };
                        (i, e, store.pin_expert(*bank, e, insert))
                    })
                    .collect::<Vec<_>>()
            };
            // The calling thread takes lane 0, so a single-lane wave spawns nothing.
            let got = std::thread::scope(|s| {
                let others: Vec<_> = (1..lanes)
                    .map(|lane| s.spawn(move || pin_lane(lane)))
                    .collect();
                let mut got = pin_lane(0);
                for h in others {
                    // The lane's own panic, not a generic one: it names what failed.
                    got.extend(h.join().unwrap_or_else(|p| std::panic::resume_unwind(p)));
                }
                got
            });
            store.note_wait(t0.elapsed());
            for (i, e, pin) in got {
                pinned[i][e] = Some(pin?);
            }
        }
        Ok(bufs
            .iter()
            .zip(pinned)
            .map(|(b, pins)| match b.store {
                CpuStore::PagedExperts { .. } => Bank::Experts(pins),
                _ => {
                    let bytes = b.read();
                    let stride = bytes.len() / n_expert;
                    #[cfg(test)]
                    let stride = if self
                        .double_whole_bank_stride
                        .load(std::sync::atomic::Ordering::Relaxed)
                    {
                        2 * stride
                    } else {
                        stride
                    };
                    Bank::Whole { bytes, stride }
                }
            })
            .collect())
    }

    /// Fetch-or-build a dequantized weight from `weight_cache` under its `(buffer uid, dtype)` key
    /// (see `weight_cache`'s doc). `bytes` is dequantized per `key.1` on a miss.
    pub(crate) fn cached_weight(&self, key: (u64, DType), bytes: &[u8]) -> Arc<Vec<f32>> {
        if let Some(w) = self.weight_cache.lock().unwrap().get(&key) {
            return w.clone();
        }
        let w = Arc::new(bytes_to_f32(bytes, key.1));
        self.weight_cache.lock().unwrap().insert(key, w.clone());
        w
    }

    /// [`math::rope_freqs`]`(theta, rope_dim)` from `rope_freq_cache`, built on the first use.
    fn rope_freqs(&self, theta: f32, rope_dim: usize) -> Arc<[f32]> {
        self.rope_freq_cache
            .lock()
            .unwrap()
            .entry((theta.to_bits(), rope_dim))
            .or_insert_with(|| math::rope_freqs(theta, rope_dim).into())
            .clone()
    }
}

/// Reinterpret raw buffer bytes as `f32` values per `dtype` (dequantizing quant/f16/bf16, widening
/// integer position tensors). The universal "read a tensor's value on the host".
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn bytes_to_f32(bytes: &[u8], dtype: DType) -> Vec<f32> {
    // Decoded per element, never cast: a weight slice of the GGUF mapping is only as aligned as the
    // file's `general.alignment`, which may be below 4.
    match dtype {
        DType::I32 => bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| i32::from_le_bytes(c) as f32)
            .collect(),
        DType::U32 => bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| u32::from_le_bytes(c) as f32)
            .collect(),
        // F32 / F16 / Bf16 / all quant + codebook types go through the shared host dequant.
        other => dequant_block(other, bytes).expect("cpu backend: host dequant"),
    }
}

/// Weight rows one task of [`CpuBackend::add_hi`] takes on an o-major output.
const HI_ROWS: usize = 64;

/// Fewest weight rows a single-token `Op::Linear` task claims: a row's dot is well under a
/// microsecond, so fewer would make the shared task cursor the bottleneck.
const DECODE_ROWS_MIN: usize = 16;
/// Most weight rows a single-token `Op::Linear` task claims. Measured on Qwen3-1.7B Q4_K_M
/// decode at 16 threads (9950X3D): a fixed 16 rows per task lost to a fixed 128, a fixed 256 or
/// 512 lost to 128 again (too few tasks to balance), and per-shape sizing capped here matched
/// or beat the fixed 128 on both Qwen3 and LFM3 (CHANGELOG).
const DECODE_ROWS_MAX: usize = 128;

/// Query rows one `Op::Attention` task runs for one head; see the dispatch there.
const ATTN_QUERY_BLOCK: usize = 16;

/// A prefill batch kernel on the native-32-block activation ([`Q8x32`]): `kernel(row, q8s, in_f,
/// out)` writes `out[r]` for each `q8s[r]`.
type Blk32Batch = fn(&[u8], &[Q8x32], usize, &mut [f32]);

/// The [`Q8x32`]-activation batch kernel an `Op::Linear` of `dt` over `in_f` inputs takes, at one
/// row and at several, or `None` when it takes the 256-superblock [`Q8`] or a float route: the
/// native-32-block formats (64-block for Q2_0, PQ1_0 and NVFP4, 128-block for PQ2_0, PTQ1_0 and
/// Q1_0, whose blocks span several activation blocks) on an `in_f` of whole blocks, and Q8_0 when
/// `q8_0_blk32` says its `in_f` is not a multiple of 256.
fn blk32_batch<const CAP: bool>(dt: DType, in_f: usize, q8_0_blk32: bool) -> Option<Blk32Batch> {
    let (blk32, blk64, blk128) = (
        in_f.is_multiple_of(32),
        in_f.is_multiple_of(64),
        in_f.is_multiple_of(128),
    );
    Some(match dt {
        DType::Q8_0 if q8_0_blk32 => vec_dot_q8_0_32_batch::<CAP>,
        DType::Q5_0 if blk32 => vec_dot_q5_0_32_batch::<CAP>,
        DType::Q5_1 if blk32 => vec_dot_q5_1_32_batch::<CAP>,
        DType::Q4_0 if blk32 => vec_dot_q4_0_32_batch::<CAP>,
        DType::Q4_1 if blk32 => vec_dot_q4_1_32_batch::<CAP>,
        DType::Iq4Nl if blk32 => vec_dot_iq4nl_32_batch::<CAP>,
        DType::Mxfp4 if blk32 => vec_dot_mxfp4_32_batch::<CAP>,
        DType::Q2_0 if blk64 => vec_dot_q2_0_batch::<CAP, 64>,
        DType::Pq2_0 if blk128 => vec_dot_q2_0_batch::<CAP, 128>,
        DType::Ptq1_0 if blk128 => vec_dot_ptq1_0_batch,
        DType::Q1_0 if blk128 => vec_dot_q1_0_batch::<128>,
        DType::Pq1_0 if blk64 => vec_dot_q1_0_batch::<64>,
        DType::Nvfp4 if blk64 => vec_dot_nvfp4_batch::<CAP>,
        _ => return None,
    })
}

/// Whether Q8_0 prefill takes the decode-once route ([`CpuBackend::linear_rows`]) at this tier:
/// below AVX-512 only. On Llama-3.2-1B at AVX2 it trades a small loss on short prompts for a
/// larger gain on long ones, which the owner accepted, since deep prefill is where speed matters
/// more. At AVX-512 it lost at both prompt sizes on a Ryzen 5 7600, so it keeps the batch
/// kernel's fixed schedule there. The figures are in `docs/perf/cpu.md`.
#[cfg(target_arch = "x86_64")]
pub(crate) fn q8_0_decodes_once<const CAP: bool>() -> bool {
    !simd::avx512::<CAP>()
}

/// Whether a prefill `Op::Linear` of `m` tokens over this weight runs on
/// [`CpuBackend::linear_packed`]: Q4_K, Q5_K or Q6_K with at least one full 8-row group, at
/// least [`repack::packed_min_tokens`] tokens, at the AVX-512 VNNI tier.
#[cfg(target_arch = "x86_64")]
fn linear_packed_ok<const CAP: bool>(dt: DType, in_f: usize, out_f: usize, m: usize) -> bool {
    matches!(dt, DType::Q4K | DType::Q5K | DType::Q6K)
        && out_f >= 8
        && in_f.is_multiple_of(256)
        && m >= repack::packed_min_tokens(dt)
        && simd::vnni::<CAP>()
}

/// The packed GEMM is x86_64-only, so off it no Linear takes that route.
#[cfg(not(target_arch = "x86_64"))]
const fn linear_packed_ok<const CAP: bool>(
    _dt: DType,
    _in_f: usize,
    _out_f: usize,
    _m: usize,
) -> bool {
    false
}

/// An F32 weight row as `f32`s: borrowed in place when it is 4-aligned (the hot path — every
/// real GGUF's alignment is a multiple of 4), copied through [`bytes_to_f32`] when the file's
/// `general.alignment` left it misaligned, where a cast would panic.
pub(crate) fn f32_row(row: &[u8]) -> std::borrow::Cow<'_, [f32]> {
    match bytemuck::try_cast_slice(row) {
        Ok(w) => std::borrow::Cow::Borrowed(w),
        Err(_) => std::borrow::Cow::Owned(bytes_to_f32(row, DType::F32)),
    }
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
/// Whether this CPU takes the fused Q4_K expert path whose packs fill the repack cache
/// (`kernels.cpu.repack_mb`): the VNNI GEMM, which needs the AVX-512 VNNI tier (under the
/// `kernels.cpu.max_tier` ceiling the backends built so far set). A model with a fused Q4_K
/// gate_up bank can then hold up to that budget in packs on top of its weights, which the seam
/// prices when it sizes a host weight arena.
pub fn q4k_expert_repack_available() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        simd::vnni::<true>()
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

fn cpu_buf(b: &dyn Buffer) -> &CpuBuffer {
    b.as_any()
        .downcast_ref::<CpuBuffer>()
        .expect("cpu backend: buffer is not a CpuBuffer (mixed backends?)")
}

/// Check whether a graph binds one OWNED buffer to `held` and to any of `others`, for an op that
/// keeps `held` locked while it locks those. The second lock would deadlock on the first, with no
/// message: an owned buffer is a `std` mutex, which is not reentrant. Mapped and paged buffers
/// take no lock, so they are not compared.
fn check_relock(
    op: &str,
    held: (&str, &dyn Buffer),
    others: &[(&str, Option<&dyn Buffer>)],
) -> std::result::Result<(), String> {
    let owned_uid = |b: &dyn Buffer| {
        let b = cpu_buf(b);
        matches!(b.store, CpuStore::Owned(_)).then_some(b.uid)
    };
    let Some(uid) = owned_uid(held.1) else {
        return Ok(());
    };
    for (name, other) in others {
        if other.is_some_and(|o| owned_uid(o) == Some(uid)) {
            return Err(format!(
                "cpu {op}: {} and {name} are bound to the same owned buffer, which the op would \
                 lock twice at once (a deadlock); bind each to its own buffer",
                held.0
            ));
        }
    }
    Ok(())
}

/// Panic-returning wrapper around [`check_relock`] for ops whose existing contract refuses
/// relocking via panic.
///
/// # Panics
/// Naming the op and both operands, when two of them are the same owned buffer.
fn refuse_relock(op: &str, held: (&str, &dyn Buffer), others: &[(&str, Option<&dyn Buffer>)]) {
    if let Err(msg) = check_relock(op, held, others) {
        panic!("{msg}");
    }
}

/// Dequantize the first `need` elements of a one-row-per-token KV cache at its declared `dtype`.
///
/// The DeepSeek ops (`Op::Mla`, `Op::LightningIndexer`) read their cache straight out of the bound
/// buffer rather than through the interpreter's f32 store, and both want only the `kv_len` rows in
/// use — never the whole `max_ctx`-row allocation, which at DeepSeek's 576-wide latent is most of
/// the cost of a decode step. Every dtype `WriteKv` can produce is covered; anything else is read
/// as plain f32.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn dequant_cache_prefix(b: &[u8], dtype: DType, need: usize) -> Vec<f32> {
    match dtype {
        DType::F16 => bytemuck::cast_slice::<u8, u16>(b)[..need]
            .iter()
            .map(|&x| half::f16::from_bits(x).to_f32())
            .collect(),
        DType::Q8_0 => crate::dequant_prefix_q8_0(b, need),
        dt @ (DType::Turbo2 | DType::Turbo3 | DType::Turbo4) => {
            crate::turbo::dequant_prefix_orig(dt, b, need)
        }
        DType::Bf16 | DType::Q4_0 | DType::Q4_1 | DType::Q5_0 | DType::Q5_1 | DType::Iq4Nl => {
            let pb = infr_gguf::nbytes(dtype, need);
            infr_gguf::dequant::dequant_block(dtype, &b[..pb]).expect("cpu backend: KV dequant")
        }
        _ => bytemuck::cast_slice::<u8, f32>(b)[..need].to_vec(),
    }
}

/// Dequantize the first `need` elements of a Q8_0-block buffer (34 B / 32 elems, y = d*q).
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn dequant_prefix_q8_0(bytes: &[u8], need: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(need);
    for b in 0..need.div_ceil(32) {
        let off = b * 34;
        let d = half::f16::from_le_bytes([bytes[off], bytes[off + 1]]).to_f32();
        for i in 0..32 {
            if out.len() == need {
                break;
            }
            out.push(d * (bytes[off + 2 + i] as i8) as f32);
        }
    }
    out
}

/// Refuse a stream count the fixed-size per-token scratch every backend uses cannot hold. See
/// `infr_core::graph::HYPER_CONNECT_MAX_MULT`; `what` names the op for the panic message.
fn hyper_check_hc(hc: usize, what: &str) {
    let max = infr_core::graph::HYPER_CONNECT_MAX_MULT as usize;
    assert!(
        hc >= 1 && hc <= max,
        "{what}: hc_mult {hc} outside the supported 1..={max} (every shipped DeepSeek V4 config \
         uses 4; the GPU kernels hold a token's whole hc*hc mixing matrix in a fixed-size array)"
    );
}

/// One token's Sinkhorn normalisation for `Op::HyperConnectMix`: in place over the `hc*hc` logit
/// matrix `m`, laid out `dst + hc*src` so `dst` is the fast axis (ggml's `[dst_hc, src_hc]`).
///
/// Transcribed from `deepseek4.cpp`'s `build_hc_sinkhorn`: softmax over `dst`, `+ eps` on every
/// element, then ONE normalisation over `src` followed by `n_iter - 1` (over-`dst`, over-`src`)
/// rounds. The asymmetry is the reference's (its loop starts at `i = 1`), and the `+ eps` on each
/// sum before it divides is the second and third of the three eps sites — see
/// `Op::HyperConnectMix`'s doc. Both reductions run their axis ASCENDING, `ggml_sum_rows`' order.
///
/// Named for the axis each normalisation REDUCES over, which is the opposite of what llama.cpp's
/// `norm_cols`/`norm_rows` lambdas are called there.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn hyper_sinkhorn(m: &mut [f32], hc: usize, eps: f32, n_iter: u32) {
    // Softmax over dst — a contiguous run of `hc` per src column — then the post-softmax eps.
    for src in 0..hc {
        let col = &mut m[src * hc..][..hc];
        let mx = col.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut sum = 0f32;
        math::exp_sub_slice(col, mx);
        for v in col.iter() {
            sum += *v;
        }
        for v in col.iter_mut() {
            *v = *v / sum + eps;
        }
    }
    // Divide each dst row by its sum over src.
    let norm_src = |m: &mut [f32]| {
        for dst in 0..hc {
            let mut s = 0f32;
            for src in 0..hc {
                s += m[dst + hc * src];
            }
            let d = s + eps;
            for src in 0..hc {
                m[dst + hc * src] /= d;
            }
        }
    };
    // Divide each src column by its sum over dst.
    let norm_dst = |m: &mut [f32]| {
        for src in 0..hc {
            let col = &mut m[src * hc..][..hc];
            let d = col.iter().sum::<f32>() + eps;
            for v in col.iter_mut() {
                *v /= d;
            }
        }
    };
    norm_src(m);
    for _ in 1..n_iter {
        norm_dst(m);
        norm_src(m);
    }
}

/// Device-side stochastic sampling reference (see `Op::Sample`): the bounded top-k core the host
/// `sample_logits` calls too ([`infr_core::sampling`]), with the uniform draw `uu` factored out.
/// `top_k == 0` is the "disable top-k" sentinel → NO truncation (`k == len`); any `top_k >= 1`
/// truncates to `min(top_k, len)`. Returns the sampled token index.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn sample_token(logits: &[f32], uu: f32, top_k: usize, temp: f32, top_p: f32) -> u32 {
    // top_k == 0 disables truncation; otherwise cap at the vocab length, so the core never gets
    // `k == 0`.
    let k = if top_k == 0 {
        logits.len()
    } else {
        top_k.min(logits.len())
    };
    let (idx, probs) = infr_core::sampling::top_k_support(logits, k, temp, top_p);
    idx[infr_core::sampling::draw(&probs, uu).0] as u32
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl Backend for CpuBackend {
    fn name(&self) -> &str {
        "cpu"
    }

    /// The `Op::DeltaNet` arm slices q/k/v out of the shared row when `src_stride > 0`.
    fn deltanet_strided(&self) -> bool {
        true
    }

    fn capabilities(&self) -> Capabilities {
        Capabilities {
            name: "cpu-reference".into(),
            // The scalar interpreter has no GPU-kernel tier choice; these per-type feature flags
            // don't gate any CPU op handler (they select Vulkan/Metal shaders). f16/i8 math is
            // available in the interpreter; the matrix/dot-primitive shapes are N-A → None/off.
            f16: true,
            coopmat_f16: None,
            f8: false,
            coopmat_f8: None,
            f4_coopmat: false,
            i8: true,
            i8_dot: false,
            coopmat_i8: None,
            bf16: false,
            bf16_dot: false,
            coopmat_bf16: None,
            coopmat2: false,
            coopvec: false,
            coopvec_f16_f32: false,
            subgroup_min: 0,
            subgroup_max: 0,
            sg_pref: 0, // no subgroup pinning on the scalar interpreter
            subgroup_rotate: false,
            // Device-class fields: there is no GPU here, so no watchdog and nothing to bound.
            // (`integrated` means "an iGPU whose submits must stay under a TDR" — NOT "shares
            // system memory", which is what `unified_memory` below already says.)
            integrated: false,
            compute_units: 0,
            default_ubatch: None,
            max_shared_memory_bytes: u32::MAX, // scalar interpreter: no shared-memory tiling
            unified_memory: true,
            // The interpreter reads the baked `pos`/`kv_len` from the graph ops, so the decode graph
            // must be rebuilt per token — no record-once replay.
            decode_replay: false,
            combined_gu: self.combined_gu,
            embed_gather: true,
            gpu_sample: true,
            argmax_rows: true,
            argmax_prob: true,
            // The interpreter implements `Op::GatedRmsNorm` (below), but leaves the capability
            // false so the runner keeps emitting the split `QkNorm`→`GatedAct` pair here — no GPU
            // barrier to save on a scalar interpreter, and it keeps the CPU oracle's op sequence
            // matching the pre-fusion baseline. An emulated reference reports the GPU run's
            // choice instead, so it builds the graphs whose ops that run's report files.
            gated_rmsnorm: self.gated_rmsnorm,
            // The interpreter's WriteKv/Attention honor ring KV caches (row = pos % cap_rows), so
            // the runner may window-size SWA layers' caches here.
            kv_swa_ring: true,
            // `execute`'s write-back loop copies every mutated f32 `Input` back into its bound
            // buffer (`infr_core::exec::writes_back`), so a value the ops advanced survives.
            graph_input_inplace: true,
            // The reference mode the tolerance gate scores against takes the full weight
            // unrounded; an emulated reference computes what a GPU run declared, and that run
            // holds the F16 weight, so it takes the F16 one.
            exl3: if self.cfg.kernels.cpu.reference && self.emulation.is_none() {
                infr_core::Exl3Weights::DenseF32
            } else {
                infr_core::Exl3Weights::DenseF16
            },
        }
    }

    fn alloc(&self, bytes: usize, _usage: BufferUsage) -> Result<Box<dyn Buffer>> {
        Ok(Box::new(CpuBuffer::owned_buf(vec![0u8; bytes.max(4)])))
    }

    fn alloc_uninit(&self, bytes: usize, _usage: BufferUsage) -> Result<Box<dyn Buffer>> {
        // Debug: poison with 0xFF (= NaN as f32) so a read-before-write surfaces loudly in the CPU
        // tests/oracle instead of silently working. Release: the Vec is zeroed anyway (no CPU perf
        // win to skip it), so stay safe.
        let fill = if cfg!(debug_assertions) { 0xFFu8 } else { 0u8 };
        Ok(Box::new(CpuBuffer::owned_buf(vec![fill; bytes.max(4)])))
    }

    fn upload(&self, dst: &dyn Buffer, src: &[u8]) -> Result<()> {
        let mut d = cpu_buf(dst).owned();
        d[..src.len()].copy_from_slice(src);
        Ok(())
    }

    fn download(&self, src: &dyn Buffer, dst: &mut [u8]) -> Result<()> {
        let s = cpu_buf(src).read();
        dst.copy_from_slice(&s[..dst.len()]);
        Ok(())
    }

    fn compile(&self, graph: &Graph) -> Result<Box<dyn Plan>> {
        Ok(GraphPlan::boxed(graph))
    }

    /// Runs the graph through `CpuBackend::execute_with`'s uncapped compilation unless a
    /// `kernels.cpu.max_tier` ceiling is in force (`crate::simd`): the one place the ceiling is
    /// consulted for a whole graph.
    fn execute(&self, plan: &dyn Plan, bindings: &Bindings) -> Result<()> {
        if simd::capped() {
            self.execute_with::<true>(plan, bindings)
        } else {
            self.execute_with::<false>(plan, bindings)
        }
    }

    fn sync(&self) -> Result<()> {
        Ok(())
    }

    /// Kept for the emulated reference, whose table is keyed by phase.
    fn op_phase(&self, phase: infr_core::precision::Phase) {
        self.decode_phase.store(
            phase == infr_core::precision::Phase::Decode,
            std::sync::atomic::Ordering::Relaxed,
        );
    }

    /// The arena the first paged buffer among `weights` reads from: a model's paged weights all
    /// share one ([`paged::PagedWeights::streams`] says whether it streams).
    fn host_streams(&self, weights: &mut dyn Iterator<Item = &dyn Buffer>) -> bool {
        for b in weights {
            let Some(cb) = b.as_any().downcast_ref::<CpuBuffer>() else {
                continue;
            };
            match &cb.store {
                CpuStore::Paged { store, .. } | CpuStore::PagedExperts { store, .. } => {
                    return store.streams();
                }
                CpuStore::Owned(_) | CpuStore::Mapped(_) => {}
            }
        }
        false
    }
}

/// [`infr_core::graph::WeightReuse::Done`]: make every paged weight some op of `g` read the next
/// victim of its pool — a whole weight, and every expert of a bank paged per expert but those
/// `keep` names for that bank ([`paged::done_keep`]) — so the reads that follow evict what this
/// graph was the last to need before anything still live.
fn demote_paged_reads(g: &Graph, bindings: &Bindings, keep: &HashMap<u64, Vec<usize>>) {
    let mut seen = std::collections::HashSet::new();
    for op in &g.ops {
        for id in op.io().0 {
            let Some(cb) = bindings
                .get(id)
                .and_then(|b| b.as_any().downcast_ref::<CpuBuffer>())
            else {
                continue;
            };
            if !seen.insert(cb.uid) {
                continue;
            }
            match &cb.store {
                CpuStore::Paged { store, id, .. } => store.demote(*id),
                CpuStore::PagedExperts { store, bank, .. } => {
                    store.demote_experts(*bank, keep.get(&cb.uid).map_or(&[][..], |k| &k[..]))
                }
                CpuStore::Owned(_) | CpuStore::Mapped(_) => {}
            }
        }
    }
}

/// qwen35's `Op::Conv1dSilu`: [`causal_conv`] over the `[rows, channels]` input `xs`, then SiLU.
/// Returns the output and leaves `st` holding the trailing `kk-1` rows of `xs`.
#[allow(clippy::too_many_arguments)]
fn conv1d_silu(
    pool: &pool::SpinPool,
    xs: &[f32],
    ws: &[f32],
    st: &mut [f32],
    out: &mut [f32],
    rr: usize,
    cc: usize,
    kk: usize,
) {
    causal_conv(
        pool,
        &PlainRows { xs, cc },
        ws,
        st,
        out,
        rr,
        cc,
        kk,
        &|_, orow| math::silu_slice(orow),
    );
}

/// LFM's gated short convolution (`Op::ShortConv`): for each row `t` of `bcx = [B | C | X]`
/// (`[rows, 3·channels]`), `out[t] = C[t] ⊙ conv(B ⊙ X)[t]`, the conv being [`causal_conv`] with
/// no activation. `st` holds the trailing `kk-1` rows of `B ⊙ X` and is advanced in place.
///
/// `B ⊙ X` is formed as each tap reads it rather than stored: a multiply per tap is cheaper than
/// a separate pass writing a `[rows, channels]` intermediate, and the products are the same f32
/// values either way, so the result is bit-identical to building `B ⊙ X` first.
#[allow(clippy::too_many_arguments)]
fn short_conv(
    pool: &pool::SpinPool,
    bcx: &[f32],
    ws: &[f32],
    st: &mut [f32],
    out: &mut [f32],
    rr: usize,
    cc: usize,
    kk: usize,
) {
    causal_conv(
        pool,
        &GatedRows { bcx, cc },
        ws,
        st,
        out,
        rr,
        cc,
        kk,
        &|t, orow| {
            let c = &bcx[t * 3 * cc + cc..t * 3 * cc + 2 * cc];
            for (o, &cv) in orow.iter_mut().zip(c) {
                *o *= cv;
            }
        },
    );
}

/// The input sequence of a [`causal_conv`], read a row at a time.
trait ConvRows: Sync {
    /// `acc[ch] += row_r[ch] * w[ch]` for every channel.
    fn madd(&self, r: usize, w: &[f32], acc: &mut [f32]);
    /// `dst[ch] = row_r[ch]` for every channel.
    fn copy_row(&self, r: usize, dst: &mut [f32]);
}

/// A `[rows, channels]` input read as is.
struct PlainRows<'a> {
    xs: &'a [f32],
    cc: usize,
}

impl ConvRows for PlainRows<'_> {
    fn madd(&self, r: usize, w: &[f32], acc: &mut [f32]) {
        let x = &self.xs[r * self.cc..(r + 1) * self.cc];
        for ((a, &xv), &wv) in acc.iter_mut().zip(x).zip(w) {
            *a += xv * wv;
        }
    }

    fn copy_row(&self, r: usize, dst: &mut [f32]) {
        dst.copy_from_slice(&self.xs[r * self.cc..(r + 1) * self.cc]);
    }
}

/// `B ⊙ X` of `[B | C | X]` rows, multiplied as it is read.
struct GatedRows<'a> {
    bcx: &'a [f32],
    cc: usize,
}

impl GatedRows<'_> {
    fn bx(&self, r: usize) -> (&[f32], &[f32]) {
        let row = &self.bcx[r * 3 * self.cc..(r + 1) * 3 * self.cc];
        (&row[..self.cc], &row[2 * self.cc..])
    }
}

impl ConvRows for GatedRows<'_> {
    fn madd(&self, r: usize, w: &[f32], acc: &mut [f32]) {
        let (b, x) = self.bx(r);
        for (((a, &bv), &xv), &wv) in acc.iter_mut().zip(b).zip(x).zip(w) {
            *a += (bv * xv) * wv;
        }
    }

    fn copy_row(&self, r: usize, dst: &mut [f32]) {
        let (b, x) = self.bx(r);
        for ((d, &bv), &xv) in dst.iter_mut().zip(b).zip(x) {
            *d = bv * xv;
        }
    }
}

/// Depthwise causal conv with a fixed per-channel kernel `ws` (`[channels, kk]`) over the virtual
/// sequence `[st ‖ input]`, where `st` is the rolling history of the last `kk-1` input rows carried
/// across token batches: `out[t][ch] = Σ_{j<kk} virt[t+j][ch] · ws[ch·kk + j]`, then `post(t, row)`.
/// Leaves `st` holding the trailing `kk-1` rows of the virtual sequence.
///
/// Every output row reads only the virtual sequence, so rows are independent and run across the
/// pool. Each channel sums its taps from zero in ascending `j`, the order of a serial loop that
/// shifts the history per token, so the two are bit-identical (the tests hold this against such a
/// loop). The taps run as whole rows against a transposed kernel so the channel loop vectorizes.
#[allow(clippy::too_many_arguments)]
fn causal_conv<R: ConvRows>(
    pool: &pool::SpinPool,
    input: &R,
    ws: &[f32],
    st: &mut [f32],
    out: &mut [f32],
    rr: usize,
    cc: usize,
    kk: usize,
    post: &(dyn Fn(usize, &mut [f32]) + Sync),
) {
    let km1 = kk - 1;
    // `wt[j*cc + ch] = ws[ch*kk + j]`: tap `j` of every channel as one contiguous row.
    let mut wt = vec![0f32; kk * cc];
    for ch in 0..cc {
        for j in 0..kk {
            wt[j * cc + ch] = ws[ch * kk + j];
        }
    }
    {
        let hist: &[f32] = st;
        // Chunk `out` by row (chunk == cc, so the chunk index is the row); grain of 4 matches the
        // sibling row-parallel ops.
        pool.for_chunks_mut(out, cc, 4, &|t, orow| {
            orow.fill(0.0);
            for (j, wj) in wt.chunks_exact(cc).enumerate() {
                let i = t + j;
                if i < km1 {
                    let h = &hist[i * cc..(i + 1) * cc];
                    for ((o, &hv), &w) in orow.iter_mut().zip(h).zip(wj) {
                        *o += hv * w;
                    }
                } else {
                    input.madd(i - km1, wj, orow);
                }
            }
            post(t, orow);
        });
    }
    // New history = the trailing `km1` virtual rows. Ascending `j` reads old rows at `j + rr > j`,
    // which are not yet overwritten, so the shift runs in place.
    for j in 0..km1 {
        let i = rr + j;
        if i < km1 {
            st.copy_within(i * cc..(i + 1) * cc, j * cc);
        } else {
            input.copy_row(i - km1, &mut st[j * cc..(j + 1) * cc]);
        }
    }
}

/// Parallel DeltaNet scan: ONE pool task per value head. The outer token scan is inherently
/// sequential (state S carries across tokens), but heads are fully independent — head `h` touches
/// only its own state slice `st[h*kd*vd..]`, writes only its own output columns, and otherwise
/// READS shared inputs (`kh_idx = h % nk` is a read index) — so the whole per-head t-scan runs as
/// one task. Returns `out` [rows, nv*vd]; mutates `st` [nv, kd, vd] in place. Bit-identical to the
/// old serial nest: per head the float ops (l2 norm, normalize, beta, softplus/decay, S*=decay,
/// kv=kᵀS, delta, S+=k⊗delta, out=qᵀS) run in the SAME order — heads never interacted, so
/// cross-head order never mattered, and `pool.for_chunks_mut` is pure scheduling.
///
/// Each task scans its head's state slice where it lies. (It used to scan a copy and a serial
/// gather copied every head back: two copies of the whole state per call, which dominated a
/// one-row decode call.)
#[allow(clippy::too_many_arguments)]
fn deltanet_scan(
    pool: &pool::SpinPool,
    qf: &[f32], // [rows, nk*kd]
    kf: &[f32], // [rows, nk*kd]
    vf: &[f32], // [rows, nv*vd]
    bf: &[f32], // [rows, nv]
    af: &[f32], // [rows, nv]
    acoef: &[f32],
    dtb: &[f32],
    st: &mut [f32], // [nv, kd, vd]
    rr: usize,
    nv: usize,
    nk: usize,
    kd: usize,
    vd: usize,
    eps: f32,
) -> Vec<f32> {
    let qscale = 1.0 / (kd as f32).sqrt();
    let l2 = |slice: &[f32]| -> f32 { (slice.iter().map(|x| x * x).sum::<f32>() + eps).sqrt() };
    // Per-head outputs, [nv, rows, vd]: each head's rows contiguous, so a task owns one run.
    let mut out_h = vec![0f32; nv * rr * vd];
    // One work item per value head: its state slice [kd, vd] and its output run [rows, vd],
    // disjoint from every other head's, so the pool hands each task exactly one.
    let mut work: Vec<(&mut [f32], &mut [f32])> = st[..nv * kd * vd]
        .chunks_mut(kd * vd)
        .zip(out_h.chunks_mut(rr * vd))
        .collect();
    pool.for_chunks_mut(&mut work, 1, 1, &|h, item| {
        let (sh, oh_all) = &mut item[0];
        // GQA: q/k heads TILED to nv value heads → v-head h uses q/k head h % nk.
        let kh_idx = h % nk;
        // Sequential scan over the rows, carrying this head's state S across tokens.
        for t in 0..rr {
            let (qb, vb, bb) = (t * nk * kd, t * nv * vd, t * nv);
            let mut qh = qf[qb + kh_idx * kd..qb + kh_idx * kd + kd].to_vec();
            let mut kh = kf[qb + kh_idx * kd..qb + kh_idx * kd + kd].to_vec();
            let vh = &vf[vb + h * vd..vb + h * vd + vd];
            let qn = l2(&qh);
            let kn = l2(&kh);
            for x in qh.iter_mut() {
                *x = *x / qn * qscale;
            }
            for x in kh.iter_mut() {
                *x /= kn;
            }
            let beta = math::sigmoid(bf[bb + h]);
            // softplus(a + dt_bias), then g = a_coef * softplus (≤ 0); decay = exp(g).
            let sp = math::softplus(af[bb + h] + dtb[h]);
            let decay = math::exp(acoef[h] * sp);
            for x in sh.iter_mut() {
                *x *= decay;
            }
            // kv = kᵀS  [vd]
            let mut kv = vec![0f32; vd];
            for kk in 0..kd {
                let kkv = kh[kk];
                let row = &sh[kk * vd..kk * vd + vd];
                for d in 0..vd {
                    kv[d] += kkv * row[d];
                }
            }
            // delta = (v - kv)*beta ; S += k ⊗ delta
            let delta: Vec<f32> = (0..vd).map(|d| (vh[d] - kv[d]) * beta).collect();
            for kk in 0..kd {
                let kkv = kh[kk];
                let row = &mut sh[kk * vd..kk * vd + vd];
                for d in 0..vd {
                    row[d] += kkv * delta[d];
                }
            }
            // out = qᵀS  [vd]
            let oh = &mut oh_all[t * vd..t * vd + vd];
            for kk in 0..kd {
                let qv = qh[kk];
                let row = &sh[kk * vd..kk * vd + vd];
                for d in 0..vd {
                    oh[d] += qv * row[d];
                }
            }
        }
    });
    drop(work);
    if rr == 1 {
        // [nv, 1, vd] is already [1, nv*vd].
        return out_h;
    }
    // Scatter each head's rows into the [rows, nv*vd] layout.
    let mut out = vec![0f32; rr * nv * vd];
    for h in 0..nv {
        for t in 0..rr {
            let dst = t * nv * vd + h * vd;
            let src = (h * rr + t) * vd;
            out[dst..dst + vd].copy_from_slice(&out_h[src..src + vd]);
        }
    }
    out
}

/// Fixtures shared by the crate's unit tests.
#[cfg(test)]
#[path = "test_util.rs"]
pub(crate) mod test_util;

#[cfg(test)]
#[path = "lib_tests.rs"]
mod tests;
