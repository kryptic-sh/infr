//! What a device can do: the features and limits the graph compiler picks kernels by.

#[cfg(doc)]
use super::Backend;

/// The 16x16x16 (M,N,K) cooperative-matrix tile: the shape the coopmat shaders are built for,
/// except the `_cm8` builds ([`COOPMAT_TILE_8`]) and `attn_flash_cm2`, which takes the flexible
/// `VK_NV_cooperative_matrix2` shapes.
pub const COOPMAT_TILE_16: (u32, u32, u32) = (16, 16, 16);
/// The 8x8x16 (M,N,K) tile Intel Arc (Mesa ANV, XMX) enumerates for f16 and bf16, built for by the
/// `_cm8` variants of `native_gemm_warp`, the `_cm8_sg8` ones of `native_gemm_warp_f16` and
/// `attn_flash_cm8` only (behind the Vulkan tuning parameters `gemm.cm8`, `gemm.float_cm8` and
/// `attn_flash.cm8`, only the last on by default, on discrete Intel Xe1; see the Vulkan backend's
/// shape selection).
pub const COOPMAT_TILE_8: (u32, u32, u32) = (8, 8, 16);

/// How a backend takes an EXL3 weight: the dense weight the runner dequantizes it to at load, the
/// packed trellis it runs natively, or no way at all.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Exl3Weights {
    /// The backend has no way to run an EXL3 weight, and the load is refused before an upload.
    #[default]
    Refused,
    /// A dense F16 weight, the precision ExLlamaV3's own reconstructed weight has.
    DenseF16,
    /// [`Self::DenseF16`] for a weight stored at its real width only: a GPU backend, whose native
    /// path will not pad, refuses a model whose widths ExLlamaV3 padded to 128.
    DenseF16Unpadded,
    /// A dense F32 weight: the full `W` unrounded, which a reference mode scores against.
    DenseF32,
    /// The packed trellis stays packed (`DType::Exl3` on the device), and each linear is the graph
    /// `Hadamard` (forward, `suh`), `Linear` on the trellis in the rotated basis, `Hadamard`
    /// (inverse, `svh` over the Hadamard block width), the backend running the middle op by a
    /// trellis GEMV for one row or a short batch and by a dequantized `W_hat` for the f16 GEMM
    /// otherwise. Like [`Self::DenseF16Unpadded`] it takes no padded width. The LM head stays
    /// dense F16.
    Native,
}

impl Exl3Weights {
    /// The bytes of one dense weight element, or `None` when the backend refuses EXL3. A
    /// [`Self::Native`] backend keeps its LM head dense, in F16.
    pub fn element_bytes(self) -> Option<usize> {
        match self {
            Self::Refused => None,
            Self::DenseF16 | Self::DenseF16Unpadded | Self::Native => Some(2),
            Self::DenseF32 => Some(4),
        }
    }
}

/// Device capabilities the graph compiler queries to pick fast vs fallback kernels.
#[derive(Clone, Debug, Default)]
pub struct Capabilities {
    pub name: String,
    // ── per-type compute capabilities ───────────────────────────────────────────────────────────
    // Naming: `f16`/`f8`/`i8` are the infr spelling for the numeric types (== fp16/fp8/int8). Two
    // ORTHOGONAL axes (a device can have one without the other — e.g. coopmat with only f16
    // components, or f16 ALU without coopmat):
    //   • `<type>`          — the device supports this type for scalar/vector storage & math
    //                         (f16 = shaderFloat16, f8 = the float8 storage/convert ext,
    //                         i8 = shaderInt8). Drives the scalar / non-coopmat fallback kernels.
    //   • a PRIMITIVE       — the type is usable by a matrix/dot primitive: `coopmat_<type>` = the
    //                         tile at which it is accepted as a cooperative-matrix component
    //                         (enumerated from the device's coopmat config list; the accessor is
    //                         `<type>_coopmat`; the exception is `f4_coopmat`, a plain bool field
    //                         under the accessor's name); `i8_dot` = packed dp4a integer dot.
    // The coopmat GEMMs mostly dequantize the weight to f16 IN-SHADER before the multiply and key
    // off `f16_coopmat`; the bf16, fp8 and int8 ones are tiers behind tuning parameters of their
    // own and key off their own tile. (No `f32` capability flag: f32 ALU is universal — every
    // device has it — so a flag would gate nothing. f32 weights that DO ship in some GGUFs, e.g.
    // qwen3moe's router, run on the f32 kernels, which need no feature. And no target GPU
    // enumerates an f32-operand coopmat config.)
    /// f16 (== fp16) scalar/vector ALU (`shaderFloat16`) — the non-coopmat f16 warp/GEMV fallback.
    pub f16: bool,
    /// The (M,N,K) tile the cooperative-matrix unit accepts for f16 components (f16×f16→f16/f32),
    /// picked from the device's enumerated config list by preference order: [`COOPMAT_TILE_16`]
    /// first (the shape the coopmat shaders are built for), then [`COOPMAT_TILE_8`] (Intel Arc XMX
    /// — only honored when the Vulkan tuning parameter `gemm.cm8`, `gemm.float_cm8` or
    /// `attn_flash.cm8` is on, since only their `_cm8` builds exist at that shape). `None` = no
    /// usable f16 coopmat (route to the non-coopmat tiers), and then every other `coopmat_*` tile
    /// is `None` too: the device feature is enabled only with a usable f16 tile. Call sites that
    /// need the 16x16x16 tile use the [`f16_coopmat`](Self::f16_coopmat) accessor.
    pub coopmat_f16: Option<(u32, u32, u32)>,
    /// f8 (== fp8, E4M3/E5M2) storage/convert support (`VK_EXT_shader_float8`-class). infr has no
    /// scalar f8 math path today; this exists for symmetry / future use. False on RDNA3.
    pub f8: bool,
    /// The (M,N,K) tile the cooperative-matrix unit accepts for f8 (E4M3) A/B components —
    /// the fp8 coopmat GEMM tier (`native_gemm_f8cm_q8_0.comp` declares `floate4m3_t` operands).
    /// Detected by enumerating the device's coopmat configs; not implied by `coopmat_f16` (a unit
    /// can do f16 components but not f8). Only [`COOPMAT_TILE_16`] is ever selected (no f8 8x8x16
    /// kernels exist). `None` on all pre-RDNA4/pre-Ada HW.
    pub coopmat_f8: Option<(u32, u32, u32)>,
    /// Native FP4 (`E2M1`) cooperative-matrix hardware capability: `VK_KHR_cooperative_matrix`,
    /// `VK_EXT_shader_ocp_microscaling_types` (`shaderFloat4`), and a trusted cooperative-matrix
    /// config accepting `VK_COMPONENT_TYPE_FLOAT4_E2M1_EXT` for both A and B operands. False on
    /// pre-Blackwell / pre-CDNA4 hardware (and on CPU/Metal).
    pub f4_coopmat: bool,
    /// i8 (== int8) storage & math in shaders (`shaderInt8`) — the scalar integer path.
    pub i8: bool,
    /// Hardware-accelerated packed i8 dot-product (`VK_KHR_shader_integer_dot_product` /
    /// `dotPacked4x8EXT`, core in Vulkan 1.3, with `integerDotProduct4x8BitPackedSignedAccelerated`
    /// set on Vulkan) — the dp4a accumulate of the int8 GEMV and GEMM kernels. Software-emulated
    /// driver paths leave this `false` so kernels route to native float instead. A SEPARATE
    /// primitive from coopmat (hence not `coopmat_i8`). Independent of `f16`/`coopmat_f16`.
    pub i8_dot: bool,
    /// The (M,N,K) tile the cooperative-matrix unit accepts for SINT8×SINT8→SINT32 components
    /// (enumerated from the device's coopmat config list, same discipline as `coopmat_f16`; only
    /// [`COOPMAT_TILE_16`] is ever selected — the shape every int8 coopmat shader is hardcoded to).
    /// DETECTION ONLY: enumerating the config arms no kernel, since a driver that advertises int8
    /// coopmat may still hang the GPU on it (the standalone `coopmat_int8_test` harness checks a
    /// device). The int8 coopmat GEMMs are `native_gemm_i8cm_q8_0`, behind the Vulkan tuning
    /// parameter `gemm.i8_coopmat_q8`, and `native_gemm_i8cm_kq`, behind `gemm_i8cm_kq.enabled`.
    /// The Vulkan backend adds a gate the other tiers have no equivalent of: the kernels read their
    /// accumulator elements at a (row,col) mapping the cooperative-matrix spec fixes per
    /// IMPLEMENTATION, so that mapping is read back from a known-answer product on the actual
    /// device, and neither is armed unless it is one a kernel build exists for
    /// (`VulkanBackend::verify_i8_coopmat_layout`).
    pub coopmat_i8: Option<(u32, u32, u32)>,
    /// bf16 (bfloat16) scalar storage/convert support (`VK_KHR_shader_bfloat16`-class). Distinct
    /// from `f16` (IEEE half): same 16 bits but 8 exponent / 7 mantissa. False on RDNA3.
    pub bf16: bool,
    /// Hardware-accelerated bfloat16 dot-product (`VK_KHR_shader_bfloat16`'s
    /// `shaderBFloat16DotProduct` feature). Distinct from scalar `bf16` and `coopmat_bf16`.
    /// False on pre-RDNA4/pre-Ada hardware.
    pub bf16_dot: bool,
    /// The (M,N,K) tile the cooperative-matrix unit accepts for bf16 components
    /// (bf16×bf16→bf16/f32). Enumerated from the device's coopmat config list (raw
    /// `VK_COMPONENT_TYPE_BFLOAT16_KHR`, confirmed on RDNA4/Navi44). Not implied by `coopmat_f16`.
    /// [`COOPMAT_TILE_16`], or [`COOPMAT_TILE_8`] on an Intel Arc whose bf16 tile it is, under the
    /// Vulkan tuning parameter `gemm.float_cm8` only. `None` on all pre-RDNA4 AMD HW.
    pub coopmat_bf16: Option<(u32, u32, u32)>,
    /// `VK_NV_cooperative_matrix2` passed the full feature + flexible-dimensions gate (all seven
    /// coopmat2 feature bits, `bufferDeviceAddress`, workgroup-scope fp16×fp16→fp16/fp32 flexible
    /// tiles at 128 and 256 invocations, `maxDimension >= 512`, and usable
    /// `VK_KHR_cooperative_matrix`). False on devices without qualifying coopmat2 support (or when
    /// coopmat is masked off).
    pub coopmat2: bool,
    /// `VK_NV_cooperative_vector` (`cooperativeVector` feature bit) — hardware cooperative-vector
    /// matrix-vector multiply (`coopVecMatMulNV`) for small-batch / decode GEMV. False on devices
    /// that do not advertise the extension or leave `cooperativeVector` false.
    pub coopvec: bool,
    /// `coopvec` plus what infr's cooperative-vector GEMVs need on top of the feature bit: a
    /// `vkGetPhysicalDeviceCooperativeVectorPropertiesNV` entry taking FLOAT16 input (interpreted
    /// as FLOAT16) against a FLOAT16 matrix into a FLOAT32 result
    /// (VUID-RuntimeSpirv-OpCooperativeVectorMatrixMulNV-10089 / -10095: the only float
    /// combination the extension guarantees has a FLOAT16 result), and the `vulkanMemoryModel`
    /// feature their SPIR-V declares. The coopvec kernels gate on this, not on `coopvec`.
    pub coopvec_f16_f32: bool,
    /// Supported subgroup-size range (`VkPhysicalDeviceSubgroupSizeControlProperties`). The Vulkan
    /// backend refuses a device that can use neither 32 nor 64: one it can pin, or its only
    /// width. Where it can use only 64, it runs native wave64, with coopmat off; otherwise
    /// it runs at 32, and another width for the kernels that take one (see `sg_pref`,
    /// `gemv_sg.width` and `mmv_mrow.m16_width`). `(0, 0)` = a backend that pins none (CPU,
    /// Metal). A wave64-only device
    /// (AMD GCN) reports `(64, 64)`, and so does any device run with the
    /// `kernels.vulkan.force_wave64` testing knob.
    pub subgroup_min: u32,
    pub subgroup_max: u32,
    /// PREFERRED pinned subgroup size for the bandwidth-critical decode GEMV/reduction kernel
    /// family (the `_sg16` SPIR-V twins: `native_gemv_id_multi_sg` / `native_mmv_mw` /
    /// `mul_mat_vec_q` / `quant_q8_row`; `native_gemv_sg`, specialized rather than built per
    /// width, takes `gemv_sg.width`, and ordinary batches' int8 multi-row builds past eight rows
    /// take `mmv_mrow.m16_width`; both follow this). Capability-driven: devices where
    /// `subgroup_min <= 16` (SIMD8/SIMD16 EUs — Intel Arc, future small-subgroup GPUs) default to
    /// 16, everything else (RADV wave32, NVIDIA warp32) defaults to 32. Every OTHER pinned-32
    /// kernel (rmsnorm/softmax/coopmat GEMM/attention…) is unaffected by this field.
    /// `INFR_TUNE=device.sg_pref=16|32` overrides for A/B; a request the device can't pin falls
    /// back to 32.
    /// 0 on backends without subgroup pinning (CPU/Metal — the field gates Vulkan shader picks).
    pub sg_pref: u32,
    /// `VK_KHR_shader_subgroup_rotate` (core in Vulkan 1.4, `shaderSubgroupRotate` feature bit) —
    /// hardware subgroup rotate instructions (`subgroupRotate`) for warp reductions and shuffles.
    pub subgroup_rotate: bool,
    /// `VkPhysicalDeviceProperties.deviceType == INTEGRATED_GPU` — an iGPU/APU sharing the CPU's
    /// memory controller and carrying far less compute than the discrete cards (a Ryzen 9950X3D's
    /// RDNA2 iGPU is ~2 CU against a 7900 XTX's 96).
    ///
    /// The load-bearing consequence is the GPU WATCHDOG, not throughput: a driver resets work that
    /// runs too long ([`SUBMIT_BUDGET_NS`](super::SUBMIT_BUDGET_NS)). So these devices start with a
    /// cap on the dispatches of one submit
    /// ([`initial_submit_dispatch_cap`](super::initial_submit_dispatch_cap)) and take their default
    /// prefill chunk by compute units ([`integrated_ubatch_rows`](super::integrated_ubatch_rows)),
    /// which bounds what one dispatch costs. Discrete devices leave it false.
    pub integrated: bool,
    /// Shader/compute-unit count where one can be had (NVIDIA's SM count, AMD's shader-core
    /// properties, a table of Intel device ids), else 0 = UNKNOWN. ADVISORY only — it scales
    /// performance choices such as the `integrated` chunk default. Never gate correctness on it: it
    /// can be 0 on real hardware.
    pub compute_units: u32,
    /// Backend-chosen default prefill chunk height (positive rows per forward), e.g. Vulkan's
    /// `submit.ubatch_rows` tuning parameter. When `Some(rows)`, the seam's `default_ubatch_rows`
    /// uses `rows` instead of deriving a default from `integrated`/`compute_units` (`None` keeps
    /// that fallback, as CPU and Metal do). Explicit `device.ubatch` / `INFR_UBATCH` / `--ubatch`
    /// and adaptive VRAM placement clamps still apply on top.
    pub default_ubatch: Option<usize>,
    /// `maxComputeSharedMemorySize` — the per-workgroup shared-memory budget. Vulkan only guarantees
    /// 16 KB; RADV gives 64 KB, NVIDIA 48 KB, MoltenVK/mobile often 32 KB. The Vulkan
    /// flash-attention prefill picks its tile height by this.
    pub max_shared_memory_bytes: u32,
    pub unified_memory: bool,
    /// The backend records a single-token decode graph ONCE and replays it per token, reading the
    /// position from a buffer on the device (Vulkan, Metal) instead of the graph's baked `pos`.
    /// When set, the runner may compile the decode graph once (pos=0) and reuse it across the whole
    /// decode loop, if [`Backend::decode_replay_ready`] confirms the compiled plan decodes every
    /// position that way. Backends that read the baked `pos`/`kv_len` (CPU interpreter) leave this
    /// false.
    pub decode_replay: bool,
    /// The backend prefers the dense FFN's gate+up weights CONCATENATED into one `[2*nff, ne]`
    /// tensor (one GEMV/GEMM + `Op::GatedActFused` instead of two Linears + `Op::GatedAct`).
    /// Costs an owned copy of both weights at load, so zero-copy mmap backends (the CPU, outside an
    /// emulated reference) leave this false and keep the separate-tensor form.
    pub combined_gu: bool,
    /// The backend executes [`crate::Op::EmbedGather`] (dequantize embedding-table rows selected
    /// by a device-side id buffer). When set, the runner uploads TOKEN IDS (4 bytes each) instead
    /// of host-dequantized f32 embedding rows — decode feeds 4B/token, prefill 4B/token instead
    /// of `4*n_embd`. Backends without a table-row dequant kernel leave this false and keep the
    /// host embed path.
    pub embed_gather: bool,
    /// The backend executes [`crate::Op::Sample`] (device-side temperature + top-k + top-p + min-p
    /// sampling; only the 4-byte token id reads back). False = the runner downloads the logits
    /// and samples on the host.
    pub gpu_sample: bool,
    /// The backend executes [`crate::Op::Sample`] with `top_k == 0` (full-vocabulary `top_p` /
    /// `min_p`, writing the `u32::MAX` sentinel when the kept support overflows the kernel's
    /// candidate capacity so the runner falls back to host sampling). False = `top_k == 0` stays
    /// on the host path.
    pub gpu_sample_full_vocab: bool,
    /// The backend executes [`crate::Op::Penalties`] (device-side repetition, presence, and
    /// frequency penalties over a device token history buffer, sparse-clearing its scratch state).
    /// False = penalized requests keep the host sampling path.
    pub gpu_penalties: bool,
    /// The backend executes [`crate::Op::Argmax`] with `rows > 1` (per-row greedy argmax over
    /// `[rows, n]` logits — the MTP speculative-verify accept reads back m 4-byte ids instead of
    /// the m×vocab logits). Every backend handles `rows == 1` (the decode loop); backends whose
    /// kernel is single-row-only (Metal) leave this false and the runner keeps the host-logits
    /// accept path there.
    pub argmax_rows: bool,
    /// The backend executes [`crate::Op::ArgmaxProb`] (fused single-row argmax + softmax top-1
    /// probability — the MTP draft-loop accept: only 8 bytes read back instead of the `[vocab]`
    /// logits + host argmax/softmax scan). Backends without the kernel leave this false and the MTP
    /// driver keeps the host-logits `top1_softmax` path.
    pub argmax_prob: bool,
    /// The backend executes [`crate::Op::GatedRmsNorm`] (fused per-head RMSNorm + SiLU gate
    /// multiply — qwen35's DeltaNet z-gate, one dispatch instead of `QkNorm`→`GatedAct`'s two).
    /// False = the runner keeps emitting the split pair (identical math, one extra
    /// read-after-write barrier on backends that have one).
    pub gated_rmsnorm: bool,
    /// The backend treats every KV cache buffer as a RING over its allocated row count: `WriteKv`
    /// lands row `pos % cap_rows` and `Attention` reads key/value position `j` at row
    /// `j % cap_rows`, where `cap_rows = declared cache elements / row width`. A full-context
    /// cache (`cap_rows >= every kv_len`) makes the modulo an identity, so setting this only
    /// matters when the runner allocates a sliding-window layer's cache at window size instead of
    /// full context (see the seam's SWA ring sizing). Backends whose kernels index rows directly
    /// by position (Metal) leave this false and get full-context allocations for every layer.
    pub kv_swa_ring: bool,
    /// What the ops write into a bound f32 [`crate::graph::TensorKind::Input`] is visible to the NEXT `execute`
    /// that binds the same buffer — either because the backend dispatches straight against the
    /// caller's buffer (Vulkan: only `Internal` handles get backend scratch) or because the
    /// executor copies every mutated f32 Input back at the end of the call
    /// ([`crate::exec::writes_back`] — the CPU reference and Metal). FALSE is for a backend that
    /// rewrites or redistributes the graph and hands the results between its own buffers (the
    /// multi-GPU TP/EP/pipeline wrappers), where the caller's copy is only ever an entry value.
    ///
    /// Only a caller that threads state ACROSS executes needs this — within one call every backend
    /// behaves the same, which is why `hidden` can be a bound Input on the host-embed path. The
    /// seam's layer-major prefill is the consumer: it carries the residual stream from one layer's
    /// dispatch to the next through exactly such a buffer, and keeps the chunk-major order on a
    /// backend that answers false.
    pub graph_input_inplace: bool,
    /// How this backend takes an EXL3 weight; [`Exl3Weights::Refused`] (the default) until a
    /// backend says otherwise.
    pub exl3: Exl3Weights,
}

impl Capabilities {
    /// The device's f16 tile is [`COOPMAT_TILE_16`]. The f16 coopmat kernel tiers built for that
    /// tile gate on this, and so does the `VK_NV_cooperative_matrix2` flash partial, which picks
    /// its own shapes; the `_cm8` builds gate on [`Self::f16_coopmat_8x8`] instead.
    pub fn f16_coopmat(&self) -> bool {
        self.coopmat_f16 == Some(COOPMAT_TILE_16)
    }
    /// The 8x8x16 f16 tile was selected (Intel Arc XMX, under `gemm.cm8`, `gemm.float_cm8` or
    /// `attn_flash.cm8`) — gates ONLY the `_cm8` builds, and not which of them: a caller reads its
    /// own parameter too. Every other coopmat family has no kernel at this shape.
    pub fn f16_coopmat_8x8(&self) -> bool {
        self.coopmat_f16 == Some(COOPMAT_TILE_8)
    }
    /// 16x16x16 f8 coopmat GEMM tier available (see `coopmat_f8`).
    pub fn f8_coopmat(&self) -> bool {
        self.coopmat_f8 == Some(COOPMAT_TILE_16)
    }
    /// Native FP4 (`E2M1`) cooperative-matrix hardware capability (see `f4_coopmat`).
    pub fn f4_coopmat(&self) -> bool {
        self.f4_coopmat
    }
    /// 16x16x16 i8 coopmat available — DETECTION ONLY: each int8 coopmat kernel has a gate of its
    /// own (see `coopmat_i8`).
    pub fn i8_coopmat(&self) -> bool {
        self.coopmat_i8 == Some(COOPMAT_TILE_16)
    }
    /// 16x16x16 bf16 coopmat GEMM tier available (see `coopmat_bf16`).
    pub fn bf16_coopmat(&self) -> bool {
        self.coopmat_bf16 == Some(COOPMAT_TILE_16)
    }
    /// 8x8x16 bf16 coopmat GEMM tier available (DG2/Alchemist XMX under `gemm.float_cm8`): gates
    /// `native_gemm_warp_bf16_cm8_sg8` and its `_wr` build only.
    pub fn bf16_coopmat_8x8(&self) -> bool {
        self.coopmat_bf16 == Some(COOPMAT_TILE_8)
    }
}
