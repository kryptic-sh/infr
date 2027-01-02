//! The prefill GEMM parameters.

use super::types::{Axis, Kind, Param, Ty, U32, USIZE, Value, uint};

pub(super) const PARAMS: &[Param] = &[
    Param {
        family: "gemm",
        name: "mmq",
        kind: Kind::Variant,
        ty: Ty::Bool,
        axis: Axis::None,
        doc: "the non-coopmat tier's dense dp4a prefill GEMM (the native_gemm_mmq_* tile), and the \
              coopmat tier's Q4_K matmul_mmq_q4k arm; off, a Linear the non-coopmat tier would \
              give that tile takes gemm.kq_fma where its plan covers the shape, else the fma \
              warptile or the scalar GEMV",
        rule: "true (gemm.mmq_fallback turns the whole non-coopmat tier off)",
        default: |_, _| Value::Bool(true),
        get: |t, _| Value::Bool(t.gemm_mmq),
        set: |t, _, v| t.gemm_mmq = v.flag(),
    },
    Param {
        family: "gemm",
        name: "mmq_fallback",
        kind: Kind::Variant,
        ty: Ty::Bool,
        axis: Axis::None,
        doc: "the non-coopmat tiled prefill GEMM tier: off turns off all three of its tiles \
              (the dp4a mmq, the fp32 K-quant kq_fma, and the fma warptile), and, in the check \
              that decides whether a prefill is f32-only, a Linear no longer counts as int8 for \
              want of the mmq tile (unlike gemm.mmq, which only removes the coopmat Q4_K \
              matmul_mmq_q4k arm and the non-coopmat mmq tile)",
        rule: "true",
        default: |_, _| Value::Bool(true),
        get: |t, _| Value::Bool(t.gemm_mmq_fallback),
        set: |t, _, v| t.gemm_mmq_fallback = v.flag(),
    },
    Param {
        family: "split_k",
        name: "fixed_grid",
        kind: Kind::Host,
        ty: uint(0, USIZE),
        axis: Axis::None,
        doc: "coopmat prefill GEMM: split K when the plain tile grid is under this many \
              workgroups (the window's floor)",
        rule: "128",
        default: |_, _| Value::Uint(128),
        get: |t, _| Value::Uint(t.split_k_fixed_grid as u64),
        set: |t, _, v| t.split_k_fixed_grid = v.usize(),
    },
    Param {
        family: "split_k",
        name: "fill_per_cu",
        kind: Kind::Host,
        ty: uint(0, U32),
        axis: Axis::None,
        doc: "workgroups per compute unit the window widens to when scale_by_cu is on",
        rule: "4",
        default: |_, _| Value::Uint(4),
        get: |t, _| Value::Uint(t.split_k_fill_per_cu as u64),
        set: |t, _, v| t.split_k_fill_per_cu = v.usize(),
    },
    Param {
        family: "split_k",
        name: "scale_by_cu",
        kind: Kind::Host,
        ty: Ty::Bool,
        axis: Axis::None,
        doc: "widen the split-K window with the compute-unit count",
        rule: "false (the measured driver's row turns it on)",
        default: |_, _| Value::Bool(false),
        get: |t, _| Value::Bool(t.split_k_scale_by_cu),
        set: |t, _, v| t.split_k_scale_by_cu = v.flag(),
    },
    Param {
        family: "split_k",
        name: "min_k",
        kind: Kind::Host,
        ty: uint(128, 65536),
        axis: Axis::None,
        doc: "smallest input width k eligible for coopmat prefill GEMM split-K",
        rule: "1024",
        default: |_, _| Value::Uint(1024),
        get: |t, _| Value::Uint(t.split_k_min_k as u64),
        set: |t, _, v| t.split_k_min_k = v.usize(),
    },
    Param {
        family: "split_k",
        name: "max_splits",
        kind: Kind::Host,
        ty: uint(1, 32),
        axis: Axis::None,
        doc: "maximum K splits for the coopmat prefill GEMM (1 disables split-K)",
        rule: "8",
        default: |_, _| Value::Uint(8),
        get: |t, _| Value::Uint(t.split_k_max_splits as u64),
        set: |t, _, v| t.split_k_max_splits = v.usize(),
    },
    Param {
        family: "split_k",
        name: "min_k_per_split",
        kind: Kind::Host,
        ty: uint(0, 65536),
        axis: Axis::None,
        doc: "smallest per-split depth k / splits a coopmat prefill GEMM whose plain tile grid is \
              above half the split-K window may split to (0 accepts every split)",
        rule: "0",
        default: |_, _| Value::Uint(0),
        get: |t, _| Value::Uint(t.split_k_min_k_per_split as u64),
        set: |t, _, v| t.split_k_min_k_per_split = v.usize(),
    },
    Param {
        family: "gemm_warp",
        name: "enabled",
        kind: Kind::Variant,
        ty: Ty::Bool,
        axis: Axis::None,
        doc: "coopmat warp-tile prefill GEMM builds (native_gemm_warp_*, A_GLOBAL, direct-A, \
              split-K, and f16 projection warptile); off falls back to the 64x64 cooperative-matrix \
              tiles (or matmul_mmq_q4k for Q4_K)",
        rule: "true",
        default: |_, _| Value::Bool(true),
        get: |t, _| Value::Bool(t.gemm_warp_enabled),
        set: |t, _, v| t.gemm_warp_enabled = v.flag(),
    },
    Param {
        family: "gemm_warp",
        name: "bm32_max_m",
        kind: Kind::Host,
        ty: uint(0, 256),
        axis: Axis::None,
        doc: "max token rows m selecting the BM=32 coopmat warp-GEMM tile over BM=64 (0 disables \
              BM=32)",
        rule: "24",
        default: |_, _| Value::Uint(24),
        get: |t, _| Value::Uint(t.gemm_warp_bm32_max_m as u64),
        set: |t, _, v| t.gemm_warp_bm32_max_m = v.usize(),
    },
    Param {
        family: "gemm_warp",
        name: "bm16_max_m",
        kind: Kind::Host,
        ty: uint(0, 256),
        axis: Axis::None,
        doc: "max token rows m selecting the BM=16 coopmat warp-GEMM tile over BM=32 within the \
              BM=32 band (0 disables BM=16)",
        rule: "16",
        default: |_, _| Value::Uint(16),
        get: |t, _| Value::Uint(t.gemm_warp_bm16_max_m as u64),
        set: |t, _, v| t.gemm_warp_bm16_max_m = v.usize(),
    },
    Param {
        family: "gemm_warp",
        name: "wide_min_grid",
        kind: Kind::Host,
        ty: uint(0, 65536),
        axis: Axis::None,
        doc: "minimum BN=256 tile grid count before taking the wide BN=256 warp-GEMM tile \
              instead of narrow BN=128",
        rule: "128",
        default: |_, _| Value::Uint(128),
        get: |t, _| Value::Uint(t.gemm_warp_wide_min_grid as u64),
        set: |t, _, v| t.gemm_warp_wide_min_grid = v.usize(),
    },
    Param {
        family: "gemm_warp",
        name: "wide_tile",
        kind: Kind::Variant,
        ty: Ty::Bool,
        axis: Axis::None,
        doc: "enable the wide BN=256 A_GLOBAL coopmat warp-GEMM tile when its grid reaches \
              gemm_warp.wide_min_grid",
        rule: "false (BN=128 beats BN=256 on RDNA3)",
        default: |_, _| Value::Bool(false),
        get: |t, _| Value::Bool(t.gemm_warp_wide_tile),
        set: |t, _, v| t.gemm_warp_wide_tile = v.flag(),
    },
    Param {
        family: "gemm_warp",
        name: "direct_a",
        kind: Kind::Variant,
        ty: Ty::Bool,
        axis: Axis::None,
        doc: "fuse the store_f16 pass into the coopmat warp-GEMM by reading f32 activations \
              directly and casting to f16 in shared memory",
        rule: "false",
        default: |_, _| Value::Bool(false),
        get: |t, _| Value::Bool(t.gemm_warp_direct_a),
        set: |t, _, v| t.gemm_warp_direct_a = v.flag(),
    },
    Param {
        family: "gemm_warp",
        name: "q5_0_ag",
        kind: Kind::Variant,
        ty: Ty::Bool,
        axis: Axis::None,
        doc: "the Q5_0 A_GLOBAL warp-tile builds (native_gemm_warp_q5_0_ag, _n128_ag, _sk_ag) \
              for Q5_0-weight prefill Linears; off keeps the staged narrow tile \
              (native_gemm_warp_q5_0 / _n128, f32 A staged in shared memory)",
        rule: "false (the table row radv-rdna3-dense-q5-0-ag turns it on for the measured class)",
        default: |_, _| Value::Bool(false),
        get: |t, _| Value::Bool(t.gemm_warp_q5_0_ag),
        set: |t, _, v| t.gemm_warp_q5_0_ag = v.flag(),
    },
    Param {
        family: "gemm",
        name: "kq_fma",
        kind: Kind::Variant,
        ty: Ty::Bool,
        axis: Axis::None,
        doc: "the fp32 quantized-weight prefill GEMM and batched/paged fp32 MoE expert GEMM for \
              devices without an accelerated int8 dot: Q4_K/Q5_K/Q6_K/Q3_K/Q2_K/IQ4_XS and \
              Q4_0/Q5_0/Q8_0/Q4_1/Q5_1/IQ4_NL/Q2_0/PQ2_0 weights dequantized in-shader \
              (native_gemm_kq_fma), where the dp4a mmq tile emulates the int8 dot in ALU. \
              Where it is chosen for a prefill the int8 multi-row GEMV gives up its int8 arm for \
              every Linear of that graph, whatever the format (rows 2 to 16 take the f32 \
              dequantizing multi-row GEMV, larger batches the tile); a graph where any Linear \
              stays on an int8 arm after that, or that is an MTP verify batch, keeps int8 routes \
              whole unless linear.lineup = float",
        rule: "true where the driver does not report an accelerated packed int8 dot \
               (!dot_accelerated), else false (follows linear.lineup when set explicitly)",
        default: |f, _| Value::Bool(!f.dot_accelerated),
        get: |t, _| Value::Bool(t.gemm_kq_fma),
        set: |t, _, v| t.gemm_kq_fma = v.flag(),
    },
    Param {
        family: "gemm",
        name: "kq_fma_split_k",
        kind: Kind::Host,
        ty: Ty::Bool,
        axis: Axis::None,
        doc: "whether the fp32 quantized-weight prefill GEMM (gemm.kq_fma) may split its k range across \
              workgroups to fill the compute units, the slices summed by splitk_reduce; \
              off, every shape runs one slice",
        rule: "true on every device: the split fills a device whose tiles alone leave compute \
               units idle. One slice measured faster on the NVIDIA MX550 (docs/kernel-tuning.md), \
               which gets no row since gemm.kq_fma itself has none there",
        default: |_, _| Value::Bool(true),
        get: |t, _| Value::Bool(t.gemm_kq_fma_split_k),
        set: |t, _, v| t.gemm_kq_fma_split_k = v.flag(),
    },
    Param {
        family: "gemm",
        name: "dp4a_kq",
        kind: Kind::Variant,
        ty: Ty::Bool,
        axis: Axis::None,
        doc: "the non-coopmat tier's K-quant prefill GEMMs (Q4_K/Q5_K/Q6_K, past \
              gemm.dp4a_kq_min_rows) on the register-blocked packed-int8-dot kernel \
              (native_gemm_dp4a_kq), where its shape contract holds; off, they take the per-dtype \
              native_gemm_mmq_* tile, on one code or two (gemm.mmq_lo) alike",
        rule: "true: it ran those GEMMs faster than the mmq tile on the integrated RDNA2 GPU it \
               was measured on; table rows turn it off where it is not (integrated Intel Xe1 \
               under Mesa ANV via intel-xe-lp-anv-integrated-no-dp4a-kq, discrete Intel Xe1 \
               under Mesa ANV via intel-xe1-discrete-no-dp4a-kq, and the NVIDIA MX550 via \
               nvidia-mx550-no-dp4a-kq)",
        default: |_, _| Value::Bool(true),
        get: |t, _| Value::Bool(t.gemm_dp4a_kq),
        set: |t, _, v| t.gemm_dp4a_kq = v.flag(),
    },
    Param {
        family: "gemm",
        name: "dp4a_kq_min_rows",
        kind: Kind::Host,
        ty: uint(1, 4096),
        axis: Axis::None,
        doc: "rows at or below which gemm.dp4a_kq keeps the smaller native_gemm_mmq_* tile \
              (m > gemm.dp4a_kq_min_rows takes native_gemm_dp4a_kq)",
        rule: "64 (one half dp4a token tile)",
        default: |_, _| Value::Uint(64),
        get: |t, _| Value::Uint(t.gemm_dp4a_kq_min_rows as u64),
        set: |t, _, v| t.gemm_dp4a_kq_min_rows = v.usize(),
    },
    Param {
        family: "gemm_kq_fma",
        name: "wide_fill_per_cu",
        kind: Kind::Host,
        ty: uint(0, 64),
        axis: Axis::None,
        doc: "workgroups per compute unit the wide (BN=128) fp32 K-quant prefill tile's grid \
              must reach before it is taken over the narrow one; it is taken only where its \
              shared memory fits and out_f is a multiple of 128 (0: whenever those hold)",
        rule: "1",
        default: |_, _| Value::Uint(1),
        get: |t, _| Value::Uint(t.gemm_kq_fma_wide_fill_per_cu as u64),
        set: |t, _, v| t.gemm_kq_fma_wide_fill_per_cu = v.usize(),
    },
    Param {
        family: "gemm_kq_fma",
        name: "split_k_per_cu",
        kind: Kind::Host,
        ty: uint(0, 64),
        axis: Axis::None,
        doc: "workgroups per compute unit the fp32 K-quant prefill GEMM's split-K aims its grid \
              at (k slices are a power of two, capped by the kernel, each a whole number of the \
              weight format's blocks, 256 elements for the K-quants and IQ4_XS, 128 for PQ2_0, \
              64 for Q2_0 and 32 for the rest; one slice \
              when the grid already reaches it, and always at 0)",
        rule: "8",
        default: |_, _| Value::Uint(8),
        get: |t, _| Value::Uint(t.gemm_kq_fma_split_k_per_cu as u64),
        set: |t, _, v| t.gemm_kq_fma_split_k_per_cu = v.usize(),
    },
    Param {
        family: "gemm_proj",
        name: "warp_min_m",
        kind: Kind::Host,
        ty: uint(1, USIZE),
        axis: Axis::None,
        doc: "fewest rows that take the 8-warp BN=256 f16 projection GEMM (native_gemm_warp_f16) \
              over the 64x64 native_gemm_f16, where out_f % 256 == 0",
        rule: "768",
        default: |_, _| Value::Uint(768),
        get: |t, _| Value::Uint(t.gemm_proj_warp_min_m as u64),
        set: |t, _, v| t.gemm_proj_warp_min_m = v.usize(),
    },
    Param {
        family: "gemm",
        name: "i8_coopmat_q8",
        kind: Kind::Variant,
        ty: Ty::Bool,
        axis: Axis::None,
        doc: "the int8 cooperative-matrix Q8_0 prefill GEMM (native_gemm_i8cm_q8_0) where \
              caps.i8_coopmat holds and the accumulator-layout probe recognised the driver's \
              layout",
        rule: "false",
        default: |_, _| Value::Bool(false),
        get: |t, _| Value::Bool(t.gemm_i8_coopmat_q8),
        set: |t, _, v| t.gemm_i8_coopmat_q8 = v.flag(),
    },
    Param {
        family: "gemm",
        name: "float_coopmat",
        kind: Kind::Variant,
        ty: Ty::Bool,
        axis: Axis::None,
        doc: "the cooperative-matrix f16 and bf16 prefill GEMMs (native_gemm_f16, \
              native_gemm_warp_f16, native_gemm_warp_f16_sk, native_gemm_warp_bf16*) for \
              float-weight Linears; off, F16, BF16 and F32 Linears past their small-m GEMV bands \
              take the non-coopmat fma GEMM (native_gemm_fma_{f16,bf16,f32} / \
              native_gemm_fma_wide_*). Attention, K-quant and int8 coopmat GEMMs are unaffected",
        rule: "true (table rows turn it off on RDNA3 under RADV and on RDNA4 under RADV and \
               AMD Windows)",
        default: |_, _| Value::Bool(true),
        get: |t, _| Value::Bool(t.gemm_float_coopmat),
        set: |t, _, v| t.gemm_float_coopmat = v.flag(),
    },
    Param {
        family: "gemm",
        name: "quant_coopmat",
        kind: Kind::Variant,
        ty: Ty::Bool,
        axis: Axis::None,
        doc: "the cooperative-matrix f16 prefill GEMMs (native_gemm_warp*, and the int8 and fp8 \
              coopmat tiers beside them, among them gemm_i8cm_kq, on by default on AMD Windows \
              outside RDNA4) for quantized-weight Linears (K-quants, Q8_0 and \
              the other native block formats); off, those Linears take the non-coopmat tier a \
              device without f16 coopmat takes (the dp4a mmq GEMM, the fp32 K-quant tile under \
              gemm.kq_fma, else the scalar GEMV). Attention and float-weight Linears are \
              unaffected",
        rule: "true",
        default: |_, _| Value::Bool(true),
        get: |t, _| Value::Bool(t.gemm_quant_coopmat),
        set: |t, _, v| t.gemm_quant_coopmat = v.flag(),
    },
    Param {
        family: "gemm",
        name: "coopmat_fresh_acc",
        kind: Kind::Variant,
        ty: Ty::Bool,
        axis: Axis::None,
        doc: "the fresh-accumulator twins (`_fa`) of the cooperative-matrix f16 prefill GEMMs \
              float, K-quant, Q2_0 and PQ2_0 weights take (native_gemm_f16, \
              native_gemm_warp_f16, native_gemm_warp_f16_sk, native_gemm_warp_bf16*, the Q2_K to \
              Q6_K native_gemm_warp_* tiles and, under gemm.q2_warp, the Q2_0 and PQ2_0 ones): \
              each BK k-tile accumulates into zeroed accumulators that are then added into the \
              running ones in f32, so the matrix unit's accumulate runs \
              over BK elements of K at a time and not over the whole K range. It bounds the \
              one-signed bias RDNA4's WMMA accumulate grows with that run length, at the cost of a \
              second accumulator set and one f32 add per fragment per tile. Other formats keep \
              the plain accumulate",
        rule: "false",
        default: |_, _| Value::Bool(false),
        get: |t, _| Value::Bool(t.gemm_coopmat_fresh_acc),
        set: |t, _, v| t.gemm_coopmat_fresh_acc = v.flag(),
    },
    Param {
        family: "gemm",
        name: "q2_warp",
        kind: Kind::Variant,
        ty: Ty::Bool,
        axis: Axis::Q2Dtype,
        doc: "per weight format (@q2_0, @pq2_0), the warp-tile cooperative-matrix prefill GEMMs \
              (native_gemm_warp_q2_0_* / native_gemm_warp_pq2_0_*: A_GLOBAL, narrow and split-K); \
              off keeps the 64x64 native_gemm_q2_0 / native_gemm_pq2_0 tile. It does nothing for \
              the shapes the int8 coopmat tier takes where that is on (gemm_i8cm_kq.enabled), \
              and by default prefill chunks of 2 to 16 rows take the int8 multi-row GEMV \
              (mmv_mrow.max_m), so the GEMM starts at 17 rows",
        rule: "false",
        default: |_, _| Value::Bool(false),
        get: |t, q| Value::Bool(t.gemm_q2_warp[q.expect("qualified")]),
        set: |t, q, v| t.gemm_q2_warp[q.expect("qualified")] = v.flag(),
    },
    Param {
        family: "gemm",
        name: "cm8",
        kind: Kind::Variant,
        ty: Ty::Bool,
        axis: Axis::None,
        doc: "the 8x8x16 f16 cooperative-matrix tile and its native_gemm_warp _cm8 prefill GEMM \
              on a device whose only trusted f16 tile it is and that can pin a subgroup of 16 \
              (Intel Arc / ANV XMX); no effect where 16x16x16 is available. Every other \
              coopmat kernel stays on its non-coopmat fallback there",
        rule: "false everywhere: cooperative matrix on Intel pre-Xe2 is a documented regression \
               (llama.cpp); a table row turns it on for a class where the _cm8 tier is measured \
               to beat the non-coopmat GEMMs",
        default: |_, _| Value::Bool(false),
        get: |t, _| Value::Bool(t.gemm_cm8),
        set: |t, _, v| t.gemm_cm8 = v.flag(),
    },
    Param {
        family: "gemm",
        name: "float_cm8",
        kind: Kind::Variant,
        ty: Ty::Bool,
        axis: Axis::None,
        doc: "the 8x8x16 f16 and bf16 cooperative-matrix prefill GEMMs for F16 and BF16 weights \
              (native_gemm_warp_f16_cm8_sg8 and native_gemm_warp_bf16_cm8_sg8, and their _wr \
              builds) on a device whose only trusted f16 tile it is and that can pin a subgroup of 8 \
              (Intel DG2/Alchemist XMX under Mesa ANV); no effect where 16x16x16 is available, or \
              with gemm.float_coopmat off. Quantized weights never follow it",
        rule: "false everywhere: cooperative matrix on Intel pre-Xe2 is a documented regression \
               (llama.cpp); a table row turns it on for a class where it is measured to beat the \
               fma GEMMs",
        default: |_, _| Value::Bool(false),
        get: |t, _| Value::Bool(t.gemm_float_cm8),
        set: |t, _, v| t.gemm_float_cm8 = v.flag(),
    },
    Param {
        family: "gemm",
        name: "float_cm8_min_grid",
        kind: Kind::Host,
        ty: uint(0, 65536),
        axis: Axis::None,
        doc: "fewest 64x64 tiles (rows / 64 times out_f / 64, each rounded up) for which a Linear \
              takes gemm.float_cm8; a smaller grid keeps the fma GEMM",
        rule: "64",
        default: |_, _| Value::Uint(64),
        get: |t, _| Value::Uint(t.gemm_float_cm8_min_grid as u64),
        set: |t, _, v| t.gemm_float_cm8_min_grid = v.usize(),
    },
    Param {
        family: "gemm",
        name: "mmq_lo",
        kind: Kind::Variant,
        ty: Ty::Bool,
        axis: Axis::MmqDtype,
        doc: "per weight format (MMQ_DTYPES), whether the non-coopmat tier's int8 prefill GEMMs \
              (mmq tiles, dp4a K-quant GEMM) run on two int8 codes per activation: a second code \
              for what the first leaves (quant_q8.comp's -DLO), about 16-bit activation precision \
              for the cost of a second int8 dot; @q8_0 also covers the Q8_0 Linears that \
              mmv_mrow.untiled_int8 sends to the int8 multi-row GEMV",
        rule: "false everywhere: one code is faster; a table row turns it on for a class that \
               needs it, where one code was measured outside gemma-3's Int8 row \
               (intel-xe-lp-anv-integrated-mmq-lo turns it on for integrated Intel Xe1 under Mesa \
               ANV, and intel-xe-lp-anv-integrated-mmq-lo-q2-off disables @q2_0 and @pq2_0 there \
               where single-code passes tolerance and is +42% to +51% faster on pp512; \
               intel-xe1-discrete-gemm-mmq-lo turns it on for the 16 formats other than @q2_0 \
               and @pq2_0 on discrete Intel Xe1 under Mesa ANV: the row costs speed; its reason \
               is accuracy: the deep Qwen3 test, with @q2_0 and @pq2_0 off for speed because \
               both pass their gates on one code there; see docs/internals/int8-activations.md)",
        default: |_, _| Value::Bool(false),
        get: |t, q| Value::Bool(t.gemm_mmq_lo[q.expect("qualified")]),
        set: |t, q, v| t.gemm_mmq_lo[q.expect("qualified")] = v.flag(),
    },
    Param {
        family: "gemm",
        name: "act_scale",
        kind: Kind::Variant,
        ty: Ty::Choice(crate::kernels::ActScale::NAMES),
        axis: Axis::None,
        doc: "per-row power-of-two activation scaling before f16 casts in the cooperative-matrix \
              prefill GEMMs (pre-cast store_f16_row and staged row_scale_f16 paths: srow epilogue \
              / splitk_reduce_srow); prevents overflow on activations past 65504 while leaving \
              quiet rows (amax <= 65504) bit-identical",
        rule: "off",
        default: |_, _| Value::Text(crate::kernels::ActScale::Off.name().to_string()),
        get: |t, _| Value::Text(t.gemm_act_scale.name().to_string()),
        set: |t, _, v| {
            t.gemm_act_scale =
                crate::kernels::ActScale::from_name(v.text()).expect("validated as an ActScale");
        },
    },
    Param {
        family: "gemm",
        name: "mmq_lo_joint",
        kind: Kind::Variant,
        ty: Ty::Bool,
        axis: Axis::None,
        doc: "where gemm.mmq_lo runs a dense mmq tile on two int8 codes per activation, sum both \
              codes as one integer (code1 * 254 + code2) and convert and scale it once, instead of \
              adding a scaled term per code: the 64x64 tile in Q4_K, Q6_K, Q5_0, Q5_1, Q8_0, \
              Q4_1 and Q5_K, gemm.mmq_wide's 128x64 tile in Q4_K, Q5_K, Q6_K, Q5_0, Q5_1 and \
              Q8_0; formats without a joint build keep the split form",
        rule: "false: rounds differently from the two-term form, and is measured on the Intel Arc \
               A750 alone (docs/kernel-tuning.md)",
        default: |_, _| Value::Bool(false),
        get: |t, _| Value::Bool(t.gemm_mmq_lo_joint),
        set: |t, _, v| t.gemm_mmq_lo_joint = v.flag(),
    },
    Param {
        family: "gemm",
        name: "mmq_wide",
        kind: Kind::Variant,
        ty: Ty::Choice(crate::kernels::MmqWideTile::NAMES),
        axis: Axis::None,
        doc: "wide, low-register, barrier-amortized non-coopmat dp4a prefill MMQ GEMM tile \
              (native_gemm_mmq_wide: Q4_K, Q5_K, Q6_K, Q5_0, Q5_1, Q8_0, Q4_0, Q4_1, IQ4_NL, \
              IQ4_XS, MXFP4, Q2_0, PQ2_0, Q1_0, PQ1_0, TQ1_0, PTQ1_0, IQ2_S, IQ3_S, plain and \
              two-code); off keeps the 64x64 mmq tile",
        rule: "off (rows set 128x64 on integrated Intel Xe1 under Mesa ANV via \
               intel-xe-lp-anv-integrated-gemm-mmq-wide, on discrete Intel Xe1 under Mesa ANV \
               via intel-xe1-discrete-gemm-mmq-wide, on integrated AMD RDNA2 under \
               AMD_PROPRIETARY via amd-proprietary-rdna2-integrated-mmq-wide, and on the NVIDIA \
               MX550 via nvidia-mx550-gemm-mmq-wide)",
        default: |_, _| Value::Text(crate::kernels::MmqWideTile::Off.name().to_string()),
        get: |t, _| Value::Text(t.gemm_mmq_wide.name().to_string()),
        set: |t, _, v| {
            t.gemm_mmq_wide = crate::kernels::MmqWideTile::from_name(v.text())
                .expect("validated as an MmqWideTile");
        },
    },
    Param {
        family: "gemm",
        name: "mmq_wide_min_m",
        kind: Kind::Host,
        ty: uint(1, USIZE),
        axis: Axis::None,
        doc: "fewest rows m that take the wide mmq tile (gemm.mmq_wide); smaller batches stay on \
              the 64x64 mmq tile",
        rule: "65 (past one full 64-row mmq tile)",
        default: |_, _| Value::Uint(65),
        get: |t, _| Value::Uint(t.gemm_mmq_wide_min_m as u64),
        set: |t, _, v| t.gemm_mmq_wide_min_m = v.usize(),
    },
    Param {
        family: "gemm",
        name: "fma_wide_min_m",
        kind: Kind::Host,
        ty: uint(2, USIZE),
        axis: Axis::None,
        doc: "fewest rows m that take the wide float FMA prefill tile (native_gemm_fma_wide_*) \
              over the 64x64 native_gemm_fma_* tile on the non-coopmat float prefill tier",
        rule: "65 (past one full 64-row fma tile; radv-rdna3-fma-wide-min-m lowers it to 9 on \
               discrete RDNA3 under Mesa RADV where NW4 loads and split-K beat the 64x64 tile \
               across m=17..64 on F16 and m=9..64 on F32, while small-CU iGPUs like Raphael keep \
               65 because BM=64 does half the FLOPs at m<=64)",
        default: |_, _| Value::Uint(65),
        get: |t, _| Value::Uint(t.gemm_fma_wide_min_m as u64),
        set: |t, _, v| t.gemm_fma_wide_min_m = v.usize(),
    },
    Param {
        family: "gemm_i8cm_kq",
        name: "enabled",
        kind: Kind::Variant,
        ty: Ty::Bool,
        axis: Axis::None,
        doc: "int8 cooperative-matrix K-quant (Q2_K-Q6_K) / Q2_0 / PQ2_0 / IQ4_NL / IQ4_XS / \
              Q8_0 / Q4_0 / Q4_1 prefill GEMM (still needs int8 coopmat and the init-time layout \
              check)",
        rule: "false (the measured driver's row turns it on)",
        default: |_, _| Value::Bool(false),
        get: |t, _| Value::Bool(t.i8cm_kq_enabled),
        set: |t, _, v| t.i8cm_kq_enabled = v.flag(),
    },
    Param {
        family: "gemm_i8cm_kq",
        name: "l_fill_per_cu",
        kind: Kind::Variant,
        ty: uint(0, U32),
        axis: Axis::None,
        doc: "the large tile once its grid has this many workgroups per compute unit",
        rule: "2",
        default: |_, _| Value::Uint(2),
        get: |t, _| Value::Uint(t.i8cm_kq_l_fill_per_cu as u64),
        set: |t, _, v| t.i8cm_kq_l_fill_per_cu = v.usize(),
    },
    Param {
        family: "gemm_bf16cm",
        name: "enabled",
        kind: Kind::Variant,
        ty: Ty::Bool,
        axis: Axis::None,
        doc: "opt-in native bfloat16 cooperative-matrix prefill GEMM (native_gemm_warp -DBF16CM; \
              requires caps.bf16_coopmat)",
        rule: "false",
        default: |_, _| Value::Bool(false),
        get: |t, _| Value::Bool(t.gemm_bf16cm_enabled),
        set: |t, _, v| t.gemm_bf16cm_enabled = v.flag(),
    },
    Param {
        family: "gemm_f8cm",
        name: "enabled",
        kind: Kind::Variant,
        ty: Ty::Bool,
        axis: Axis::None,
        doc: "opt-in experimental FP8 (E4M3) cooperative-matrix Q8_0 prefill GEMM \
              (native_gemm_f8cm_q8_0; requires caps.f8_coopmat)",
        rule: "false",
        default: |_, _| Value::Bool(false),
        get: |t, _| Value::Bool(t.gemm_f8cm_enabled),
        set: |t, _, v| t.gemm_f8cm_enabled = v.flag(),
    },
    Param {
        family: "gemm_f8cm",
        name: "coopmat2",
        kind: Kind::Variant,
        ty: Ty::Bool,
        axis: Axis::None,
        doc: "opt-in VK_NV_cooperative_matrix2 in-fragment descale epilogue for the FP8 \
              cooperative-matrix Q8_0 prefill GEMM (native_gemm_f8cm_cm2_q8_0{,_n128}; requires \
              caps.f8_coopmat && caps.coopmat2 && gemm_f8cm.enabled)",
        rule: "false",
        default: |_, _| Value::Bool(false),
        get: |t, _| Value::Bool(t.gemm_f8cm_coopmat2),
        set: |t, _, v| t.gemm_f8cm_coopmat2 = v.flag(),
    },
];
