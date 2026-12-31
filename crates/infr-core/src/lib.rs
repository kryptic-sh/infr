//! `infr-core` — shared types and the pluggable seams: [`backend::Backend`] (GPU) and
//! [`loader::WeightSource`] (format), plus the [`graph::Graph`]/[`tensor`] vocabulary the model
//! layer builds against.
//!
//! Nothing here is GPU- or model-specific. See docs/architecture.md.

pub mod backend;
pub mod blockio;
pub mod budget;
/// The layered `INFR_*` replacement: a typed, explicitly-passed [`config::Config`].
pub mod config;
pub mod decode_spec;
/// DiffusionGemma's entropy-bound canvas step: the acceptance, the canvas update and the stop.
pub mod eb_step;
pub mod emulate;
pub mod error;
pub mod exec;
pub mod fusion;
/// llama.cpp's `gguf-split` filename convention — shared by the hub (is the set complete?) and the
/// GGUF loader (which files make up this model?).
pub mod gguf_split;
pub mod graph;
pub mod hostmem;
pub mod hostpager;
pub mod iquant_grids;
/// The shared on-disk cache for compiled kernel artifacts (Vulkan pipeline blobs) —
/// envelope, durability, and the poisoned-blob tripwire, once.
pub mod kernel_cache;
pub mod loader;
pub mod math;
pub mod pager;
/// Which data type each GPU dispatch computed in, per phase of a run (the precision report).
pub mod precision;
/// The per-op profiling seam every backend reports through — one collector, one label grammar,
/// one report, one on/off predicate (`prof.per_op()` ANDed with the warmup-suppression flag).
pub mod prof;
pub mod progress;
/// The bounded top-k sampling core the samplers share.
pub mod sampling;
pub mod shutdown;
pub mod simd;
/// The experimental sparse self-conditioning arithmetic (`kernels.exp_sparse_sc`).
pub mod sparse_sc;
pub mod tensor;
pub mod tier;

mod size;
pub use backend::{
    Backend, BenchReport, BenchSegments, Bindings, Buffer, BufferUsage, COOPMAT_TILE_8,
    COOPMAT_TILE_16, Capabilities, DeviceMemory, Exl3Weights, GraphPlan, InFlight, KvAllocCost,
    KvRowAlign, MAX_INFLIGHT, Plan, SUBMIT_BUDGET_NS, SUBMIT_DANGER_NS, SegmentCut, SegmentLimits,
    initial_submit_dispatch_cap, integrated_ubatch_rows, run_segmented, segment_cut,
    submit_cap_from_measurement,
};
pub use error::{Error, RequestCancelled, Result};
pub use graph::{Activation, AttnMask, Graph, Op, TensorDecl, TensorKind};
pub use loader::{MetaValue, Metadata, TensorInfo, WeightSource};
pub use pager::{BlockId, NOT_RESIDENT, Pager, PagerStats, Resolution};
pub use size::{SizeSpec, parse_size};
pub use tensor::{DType, Shape, TensorDesc, TensorId};
