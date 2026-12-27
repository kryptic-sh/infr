//! The EXL3 trellis kernels' parameters.

use super::types::{Axis, Kind, Param, Ty, Value, uint};

pub(super) const PARAMS: &[Param] = &[
    Param {
        family: "exl3",
        name: "native",
        kind: Kind::Host,
        ty: Ty::Bool,
        axis: Axis::None,
        doc: "an EXL3 model on its packed trellis (a trellis GEMV for decode, the trellis dequantized \
              into a scratch for the f16 GEMM at prefill, rotations as graph ops) instead of the \
              dense F16 weights dequantized at load; off keeps the 16 / bits times larger dense \
              weights, which a small card cannot hold",
        rule: "true on every device: it is what lets a 2 GiB card load a 3 bpw 0.6B model, and it \
               holds the tolerance rows measured for it (accuracy first)",
        default: |_, _| Value::Bool(true),
        get: |t, _| Value::Bool(t.exl3_native),
        set: |t, _, v| t.exl3_native = v.flag(),
    },
    Param {
        family: "exl3",
        name: "prefill_coopmat",
        kind: Kind::Host,
        ty: Ty::Bool,
        axis: Axis::None,
        doc: "the f16 GEMM of a native EXL3 linear past EXL3_MROW_MAX rows on the f16 \
              cooperative-matrix tier, where the device has one: faster, but it rounds the \
              activations to f16 after the rotation, which spreads a first token's massive \
              activation over every lane; off takes the fma GEMM on f32 activations (the \
              rotated weight is f16 either way)",
        rule: "false on every device: the coopmat GEMM puts a Qwen3 EXL3 first position past the \
               tolerance row on an RX 7900 XTX, and the fma GEMM holds it (accuracy first)",
        default: |_, _| Value::Bool(false),
        get: |t, _| Value::Bool(t.exl3_prefill_coopmat),
        set: |t, _, v| t.exl3_prefill_coopmat = v.flag(),
    },
    Param {
        family: "exl3_dequant",
        name: "tiles",
        kind: Kind::Variant,
        ty: Ty::Set(&[2, 4, 8]),
        axis: Axis::None,
        doc: "16x16 trellis tiles per workgroup of the EXL3 dequantizer (exl3_dequant, one \
              32-lane fragment per tile: 2, 4 or 8 tiles are 64, 128 or 256 invocations)",
        rule: "4: no device has measured it yet, and the middle build is the safe one",
        default: |_, _| Value::Uint(4),
        get: |t, _| Value::Uint(t.exl3_dequant_tiles as u64),
        set: |t, _, v| t.exl3_dequant_tiles = v.usize(),
    },
    Param {
        family: "exl3_mmv",
        name: "warps",
        kind: Kind::Variant,
        ty: Ty::Set(&[1, 2, 4]),
        axis: Axis::None,
        doc: "16-column output strips per workgroup of the EXL3 decode GEMV (one 32-lane warp \
              per strip: 1, 2 or 4 warps are 16, 32 or 64 columns): the exl3_mmv_had_w* build \
              when exl3_mmv.fuse_had folds the rotations in, the exl3_mmv_w* build otherwise",
        rule: "2: no device has measured it yet, and the middle build is the safe one",
        default: |_, _| Value::Uint(2),
        get: |t, _| Value::Uint(t.exl3_mmv_warps as u64),
        set: |t, _, v| t.exl3_mmv_warps = v.usize(),
    },
    Param {
        family: "exl3_mmv",
        name: "split_k",
        kind: Kind::Host,
        ty: uint(1, 16),
        axis: Axis::None,
        doc: "the most k ranges the EXL3 decode GEMV cuts the input into (each range its own \
              workgroups); the count is clamped to the 16-row tiles of the input. A fused \
              projection's exl3_reduce_had sums the partial planes (one plane is the inverse \
              rotation alone); when exl3_mmv.fuse_had is off or the rotations cannot fold in, \
              splitk_reduce sums them and 1 writes the output directly with no reduce pass",
        rule: "4: a decode GEMV is one row, so a narrow output alone leaves compute units idle; \
               not measured on any device yet",
        default: |_, _| Value::Uint(4),
        get: |t, _| Value::Uint(t.exl3_mmv_split_k as u64),
        set: |t, _, v| t.exl3_mmv_split_k = v.usize(),
    },
    Param {
        family: "exl3_mmv",
        name: "fuse_had",
        kind: Kind::Variant,
        ty: Ty::Bool,
        axis: Axis::None,
        doc: "fold a one-row EXL3 projection's forward and inverse Hadamard rotations into \
              exl3_mmv_had_w* and exl3_reduce_had (two dispatches instead of up to four, \
              bit-identical); off runs hadamard, exl3_mmv_w*, splitk_reduce (while split_k > 1) \
              and hadamard separately",
        rule: "false by default: loses 4 to 12% decode on measured integrated and entry-discrete \
               GPUs (Intel Xe1 ANV 0.931-0.941x, NVIDIA MX550 0.958x, AMD Raphael iGPU RADV \
               0.879-0.888x); enabled per measured discrete row where it wins (RX 7900 XTX RADV \
               1.046-1.061x)",
        default: |_, _| Value::Bool(false),
        get: |t, _| Value::Bool(t.exl3_mmv_fuse_had),
        set: |t, _, v| t.exl3_mmv_fuse_had = v.flag(),
    },
];
