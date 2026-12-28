//! The attention parameters, MLA's included.

use super::types::{Axis, Kind, Param, Ty, U32, USIZE, Value, fixed_set, uint};
use crate::tuning::ladder::Schedule;
use crate::tuning::{
    ATTN_PREFILL_MAX_SPLITS, AttnMrowsMode, FLASH_FOLD_MAX_SPLITS, FLASH_FOLD_MIN_KV_PER_SPLIT,
    MlaRoute, ShortPipeline,
};

pub(super) const PARAMS: &[Param] = &[
    Param {
        family: "attn_flash",
        name: "min_rows",
        kind: Kind::Host,
        ty: uint(0, USIZE),
        axis: Axis::None,
        doc: "fewest query rows that take flash attention (and the non-coopmat flash tier) at \
              attn_flash.min_kv_deep+ keys; 64+ rows always do",
        rule: "8 (a row lowers it to 4 for discrete AMD RDNA3 under RADV via \
               radv-rdna3-flash-few-rows)",
        default: |_, _| Value::Uint(8),
        get: |t, _| Value::Uint(t.flash_min_rows as u64),
        set: |t, _, v| t.flash_min_rows = v.usize(),
    },
    Param {
        family: "attn_flash",
        name: "min_head_rows",
        kind: Kind::Host,
        ty: uint(0, USIZE),
        axis: Axis::None,
        doc: "fewest query rows * KV heads tiles that take coopmat flash attention below 64 \
              rows (also the ceiling below which attn_mrows widens to 8 rows at hd=128)",
        rule: "64 (measured on RX 7900 XTX at 32k depth: 8 rows x 8 KV heads wins, 8 x 4 loses; \
               a row lowers it to 16 for discrete AMD RDNA3 under RADV via \
               radv-rdna3-flash-few-rows)",
        default: |_, _| Value::Uint(64),
        get: |t, _| Value::Uint(t.flash_min_head_rows as u64),
        set: |t, _, v| t.flash_min_head_rows = v.usize(),
    },
    Param {
        family: "attn_flash",
        name: "min_kv_deep",
        kind: Kind::Host,
        ty: uint(0, USIZE),
        axis: Axis::None,
        doc: "fewest cached keys for the deep-kv small-m flash tier (coopmat flash, GQA fold, \
              and non-coopmat flash); 64+ query rows take flash at any depth",
        rule: "8192 (rows lower it to 1024 for integrated Intel Xe1 under Mesa ANV and integrated \
               AMD RDNA2 under AMD_PROPRIETARY)",
        default: |_, _| Value::Uint(8192),
        get: |t, _| Value::Uint(t.flash_min_kv_deep as u64),
        set: |t, _, v| t.flash_min_kv_deep = v.usize(),
    },
    Param {
        family: "attn_flash",
        name: "force_bm32",
        kind: Kind::Variant,
        ty: Ty::Bool,
        axis: Axis::None,
        doc: "always take the 32-row flash tile (else 64 rows when shared memory allows and the \
              tile is full)",
        rule: "false (a row turns it on for AMD RDNA4 under RADV)",
        default: |_, _| Value::Bool(false),
        get: |t, _| Value::Bool(t.flash_force_bm32),
        set: |t, _, v| t.flash_force_bm32 = v.flag(),
    },
    Param {
        family: "attn_flash",
        name: "row_own",
        kind: Kind::Variant,
        ty: Ty::Bool,
        axis: Axis::None,
        doc: "the flash prefill keeps O in loop-carried cooperative-matrix accumulators instead \
              of a shared slab, through a per-subgroup rescale scratch (the output is \
              bit-identical)",
        rule: "false (a row turns it on where it was measured faster)",
        default: |_, _| Value::Bool(false),
        get: |t, _| Value::Bool(t.flash_row_own),
        set: |t, _, v| t.flash_row_own = v.flag(),
    },
    Param {
        family: "attn_flash",
        name: "hd256",
        kind: Kind::Variant,
        ty: Ty::Bool,
        axis: Axis::None,
        doc: "the head-dim-256 prefill takes attn_flash_own_bm16_hd256; off, the flash gate \
              refuses it and it takes the tier it would take without that build",
        rule: "true",
        default: |_, _| Value::Bool(true),
        get: |t, _| Value::Bool(t.flash_hd256),
        set: |t, _, v| t.flash_hd256 = v.flag(),
    },
    Param {
        family: "attn_flash",
        name: "sg_rows",
        kind: Kind::Variant,
        ty: Ty::Bool,
        axis: Axis::None,
        doc: "the hd=128 flash prefill over a bound f16 cache takes attn_flash_sg, in which each \
              subgroup owns 16 query rows with O in registers and no workgroup barrier (the \
              output is bit-identical); other head dims, BDA, staged and dequant builds keep theirs",
        rule: "false (rows turn it on for AMD RDNA4 under RADV and discrete RDNA3 under AMD_PROPRIETARY)",
        default: |_, _| Value::Bool(false),
        get: |t, _| Value::Bool(t.flash_sg_rows),
        set: |t, _, v| t.flash_sg_rows = v.flag(),
    },
    Param {
        family: "attn_flash",
        name: "coopmat2",
        kind: Kind::Variant,
        ty: Ty::Bool,
        axis: Axis::None,
        doc: "opt-in: the hd=128 flash prefill over a bound f16 cache takes attn_flash_cm2, \
              which keeps S/P/O as VK_NV_cooperative_matrix2 workgroup-scope matrices and does \
              the online softmax in-fragment (requires caps.coopmat2, the f16 coopmat tier and \
              attn_flash.warp; takes precedence over attn_flash.gqa_fold, sg_rows and \
              row_own; always the 64-row tile, whatever attn_flash.force_bm32 or the shared-memory \
              tile pick say; output bits move against the warp builds); unvalidated on hardware",
        rule: "false",
        default: |_, _| Value::Bool(false),
        get: |t, _| Value::Bool(t.flash_coopmat2),
        set: |t, _, v| t.flash_coopmat2 = v.flag(),
    },
    Param {
        family: "attn_flash",
        name: "gqa_fold",
        kind: Kind::Variant,
        ty: Ty::Bool,
        axis: Axis::None,
        doc: "the flash prefill folds the query-head group of a KV head into the tile's rows, so a \
              few tokens fill a 16/32/64-row tile, and raises the split count to refill the \
              shrunken grid (output bits may move, when the folded and unfolded partials \
              pick different split counts)",
        rule: "false (row turns it on for discrete RDNA3 under AMD_PROPRIETARY)",
        default: |_, _| Value::Bool(false),
        get: |t, _| Value::Bool(t.flash_gqa_fold),
        set: |t, _, v| t.flash_gqa_fold = v.flag(),
    },
    Param {
        family: "attn_flash",
        name: "splits",
        kind: Kind::Host,
        ty: uint(0, ATTN_PREFILL_MAX_SPLITS as u64),
        axis: Axis::None,
        doc: "flash-attention prefill split-K count, at most 8 (the partials scratch); 0 = the \
              policy below",
        rule: "0 (policy)",
        default: |_, _| Value::Uint(0),
        get: |t, _| Value::Uint(u64::from(t.flash.splits)),
        set: |t, _, v| t.flash.splits = v.u32(),
    },
    Param {
        family: "attn_flash",
        name: "full_wg",
        kind: Kind::Host,
        ty: uint(0, U32),
        axis: Axis::None,
        doc: "policy: no split once the plain grid has this many workgroups",
        rule: "1024",
        default: |_, _| Value::Uint(1024),
        get: |t, _| Value::Uint(u64::from(t.flash.full_wg)),
        set: |t, _, v| t.flash.full_wg = v.u32(),
    },
    Param {
        family: "attn_flash",
        name: "target_wg",
        kind: Kind::Host,
        ty: uint(0, U32),
        axis: Axis::None,
        doc: "policy: split to about this many workgroups",
        rule: "2048",
        default: |_, _| Value::Uint(2048),
        get: |t, _| Value::Uint(u64::from(t.flash.target_wg)),
        set: |t, _, v| t.flash.target_wg = v.u32(),
    },
    Param {
        family: "attn_flash",
        name: "max_splits",
        kind: Kind::Host,
        ty: uint(2, ATTN_PREFILL_MAX_SPLITS as u64),
        axis: Axis::None,
        doc: "policy: most splits (the partials scratch is sized for 8)",
        rule: "8",
        default: |_, _| Value::Uint(8),
        get: |t, _| Value::Uint(u64::from(t.flash.max_splits)),
        set: |t, _, v| t.flash.max_splits = v.u32(),
    },
    Param {
        family: "attn_flash",
        name: "min_kv",
        kind: Kind::Host,
        ty: uint(0, U32),
        axis: Axis::None,
        doc: "policy: no split below this many keys",
        rule: "4096",
        default: |_, _| Value::Uint(4096),
        get: |t, _| Value::Uint(u64::from(t.flash.min_kv)),
        set: |t, _, v| t.flash.min_kv = v.u32(),
    },
    Param {
        family: "attn_flash",
        name: "kv_per_split",
        kind: Kind::Host,
        ty: uint(1, U32),
        axis: Axis::None,
        doc: "policy: at least this many keys per split",
        rule: "2048",
        default: |_, _| Value::Uint(2048),
        get: |t, _| Value::Uint(u64::from(t.flash.kv_per_split)),
        set: |t, _, v| t.flash.kv_per_split = v.u32(),
    },
    Param {
        family: "attn_flash",
        name: "fold_max_splits",
        kind: Kind::Host,
        ty: uint(2, 64),
        axis: Axis::None,
        doc: "most split-K partials the GQA-folded flash prefill (attn_flash.gqa_fold) raises to \
              as its folded grid shrinks (the partials scratch is sized for the count resolved)",
        rule: "32",
        default: |_, _| Value::Uint(u64::from(FLASH_FOLD_MAX_SPLITS)),
        get: |t, _| Value::Uint(u64::from(t.flash_fold_max_splits)),
        set: |t, _, v| t.flash_fold_max_splits = v.u32(),
    },
    Param {
        family: "attn_flash",
        name: "fold_kv_per_split",
        kind: Kind::Host,
        ty: uint(1, U32),
        axis: Axis::None,
        doc: "fewest keys a raised GQA-folded flash prefill split covers",
        rule: "256 (at the 8k-key flash floor a 4-KV-head model's single folded tile still \
               reaches one workgroup a compute unit on a 96-unit part)",
        default: |_, _| Value::Uint(u64::from(FLASH_FOLD_MIN_KV_PER_SPLIT)),
        get: |t, _| Value::Uint(u64::from(t.flash_fold_kv_per_split)),
        set: |t, _, v| t.flash_fold_kv_per_split = v.u32(),
    },
    Param {
        family: "attn_flash",
        name: "warp",
        kind: Kind::Variant,
        ty: Ty::Bool,
        axis: Axis::None,
        doc: "the hd=128 coopmat flash prefill over an f16 KV (bound or by device address) or \
              dequant-in-flash takes the register-tiled warp builds (attn_flash_warp*, and the \
              attn_flash_own / attn_flash_sg / GQA-fold builds that need them), else attn_flash \
              / attn_flash_partial",
        rule: "true",
        default: |_, _| Value::Bool(true),
        get: |t, _| Value::Bool(t.flash_warp),
        set: |t, _, v| t.flash_warp = v.flag(),
    },
    Param {
        family: "attn_flash",
        name: "kv_bda",
        kind: Kind::Variant,
        ty: Ty::Bool,
        axis: Axis::None,
        doc: "the coopmat flash prefill over an f16 KV cache reads K/V by 64-bit device address \
              (the _bda builds) instead of bound buffers",
        rule: "false (measured slower on RDNA3 under RADV)",
        default: |_, _| Value::Bool(false),
        get: |t, _| Value::Bool(t.flash_kv_bda),
        set: |t, _, v| t.flash_kv_bda = v.flag(),
    },
    Param {
        family: "attn_flash",
        name: "cm8",
        kind: Kind::Variant,
        ty: Ty::Bool,
        axis: Axis::None,
        doc: "the flash prefill of head dims 128 and 256 runs on 8x8x16 f16 cooperative matrices \
              (attn_flash_cm8, Intel DG2's XMX at a pinned subgroup of 8) where attn_nc_fa would \
              take it, windowed and ring layers included. Needs that tile, a pinnable subgroup of \
              8, a verified accumulator layout and the attn_nc_fa tier (attn_nc_fa.enabled=false \
              leaves it unreached); off or refused, attn_nc_fa runs. attn_nc_fa.gqa_heads sets its \
              heads a workgroup",
        rule: "false on every device (rows can turn it on where it is measured faster)",
        default: |_, _| Value::Bool(false),
        get: |t, _| Value::Bool(t.flash_cm8),
        set: |t, _, v| t.flash_cm8 = v.flag(),
    },
    Param {
        family: "attn_flash",
        name: "stage",
        kind: Kind::Variant,
        ty: Ty::Bool,
        axis: Axis::None,
        doc: "the coopmat flash prefill stages the f16 KV through shared memory \
              (attn_flash_partial's staged builds, split-K partial + combine always; \
              attn_flash.dequant wins)",
        rule: "false",
        default: |_, _| Value::Bool(false),
        get: |t, _| Value::Bool(t.flash_stage),
        set: |t, _, v| t.flash_stage = v.flag(),
    },
    Param {
        family: "attn_flash",
        name: "dequant",
        kind: Kind::Variant,
        ty: Ty::Bool,
        axis: Axis::None,
        doc: "the coopmat flash prefill over a Q4_0/Q4_1/Q5_0/Q5_1 KV cache (K and V alike) \
              decodes the blocks in-kernel instead of a dequant_kv_f16 prepass",
        rule: "false",
        default: |_, _| Value::Bool(false),
        get: |t, _| Value::Bool(t.flash_dequant),
        set: |t, _, v| t.flash_dequant = v.flag(),
    },
    Param {
        family: "attn_flash",
        name: "fresh_acc",
        kind: Kind::Variant,
        ty: Ty::Bool,
        axis: Axis::None,
        doc: "the hd=128 coopmat flash prefill over a bound or BDA f16 cache takes the \
              fresh-accumulator twins (`_fa`) of attn_flash_sg, attn_flash_warp, attn_flash_own \
              and the GQA-fold builds: each KV block's P.V sums in a zeroed accumulator tile \
              that is then added into the running O in f32, so the matrix unit's accumulate \
              restarts each block, not once per split. It removes 86 to 99% of the one-signed bias \
              RDNA4's WMMA accumulate grows with the keys a split covers, though each block's \
              rounding still adds across blocks, at the cost of one f32 add per O fragment per \
              block. The staged and dequant-in-flash builds, attn_flash_cm2, the non-warp \
              attn_flash_partial (attn_flash.warp = false) and the other head dims keep the \
              plain accumulate",
        rule: "false",
        default: |_, _| Value::Bool(false),
        get: |t, _| Value::Bool(t.flash_fresh_acc),
        set: |t, _, v| t.flash_fresh_acc = v.flag(),
    },
    Param {
        family: "attn_pv",
        name: "splits",
        kind: Kind::Host,
        ty: uint(0, ATTN_PREFILL_MAX_SPLITS as u64),
        axis: Axis::None,
        doc: "non-flash coopmat attention P·V split-K count, at most 8 (the partials scratch); \
              0 = the policy below",
        rule: "0 (policy)",
        default: |_, _| Value::Uint(0),
        get: |t, _| Value::Uint(u64::from(t.pv.splits)),
        set: |t, _, v| t.pv.splits = v.u32(),
    },
    Param {
        family: "attn_pv",
        name: "full_wg",
        kind: Kind::Host,
        ty: uint(0, U32),
        axis: Axis::None,
        doc: "policy: no split once the plain grid has this many workgroups",
        rule: "1024",
        default: |_, _| Value::Uint(1024),
        get: |t, _| Value::Uint(u64::from(t.pv.full_wg)),
        set: |t, _, v| t.pv.full_wg = v.u32(),
    },
    Param {
        family: "attn_pv",
        name: "target_wg",
        kind: Kind::Host,
        ty: uint(0, U32),
        axis: Axis::None,
        doc: "policy: split to about this many workgroups",
        rule: "2048",
        default: |_, _| Value::Uint(2048),
        get: |t, _| Value::Uint(u64::from(t.pv.target_wg)),
        set: |t, _, v| t.pv.target_wg = v.u32(),
    },
    Param {
        family: "attn_pv",
        name: "max_splits",
        kind: Kind::Host,
        ty: uint(2, ATTN_PREFILL_MAX_SPLITS as u64),
        axis: Axis::None,
        doc: "policy: most splits (the partials scratch is sized for 8)",
        rule: "8",
        default: |_, _| Value::Uint(8),
        get: |t, _| Value::Uint(u64::from(t.pv.max_splits)),
        set: |t, _, v| t.pv.max_splits = v.u32(),
    },
    Param {
        family: "attn_pv",
        name: "min_kv",
        kind: Kind::Host,
        ty: uint(0, U32),
        axis: Axis::None,
        doc: "policy: no split below this many (padded) keys",
        rule: "4096",
        default: |_, _| Value::Uint(4096),
        get: |t, _| Value::Uint(u64::from(t.pv.min_kv)),
        set: |t, _, v| t.pv.min_kv = v.u32(),
    },
    Param {
        family: "attn_pv",
        name: "kv_per_split",
        kind: Kind::Host,
        ty: uint(1, U32),
        axis: Axis::None,
        doc: "policy: at least this many keys per split",
        rule: "2048",
        default: |_, _| Value::Uint(2048),
        get: |t, _| Value::Uint(u64::from(t.pv.kv_per_split)),
        set: |t, _, v| t.pv.kv_per_split = v.u32(),
    },
    Param {
        family: "attn_nonfa",
        name: "qk_warp",
        kind: Kind::Variant,
        ty: Ty::Bool,
        axis: Axis::None,
        doc: "the non-flash coopmat attention prefill's Q·Kᵀ stage takes the 8-warp BN=256 \
              attn_qk_warp, else the 4-warp attn_qk",
        rule: "true",
        default: |_, _| Value::Bool(true),
        get: |t, _| Value::Bool(t.nonfa_qk_warp),
        set: |t, _, v| t.nonfa_qk_warp = v.flag(),
    },
    Param {
        family: "attn_nonfa",
        name: "pv_warp",
        kind: Kind::Variant,
        ty: Ty::Bool,
        axis: Axis::None,
        doc: "the non-flash coopmat attention prefill's P·V stage takes the 8-warp BN=128 \
              attn_pv_warp where hd % 128 == 0, else the 4-warp attn_pv",
        rule: "true",
        default: |_, _| Value::Bool(true),
        get: |t, _| Value::Bool(t.nonfa_pv_warp),
        set: |t, _, v| t.nonfa_pv_warp = v.flag(),
    },
    Param {
        family: "attn_canvas",
        name: "chunks",
        kind: Kind::Host,
        ty: uint(1, USIZE),
        axis: Axis::None,
        doc: "the canvas-mask (DiffusionGemma) split-K cuts its span into about this many chunks",
        rule: "3",
        default: |_, _| Value::Uint(3),
        get: |t, _| Value::Uint(t.canvas_chunks as u64),
        set: |t, _, v| t.canvas_chunks = v.usize(),
    },
    Param {
        family: "attn_nc_fa",
        name: "enabled",
        kind: Kind::Variant,
        ty: Ty::Bool,
        axis: Axis::None,
        doc: "the non-coopmat flash attention tier (attn_nc_fa) for static attention on a device \
              without f16 cooperative matrices (and bidirectional masks); off falls through to \
              split-K or the scalar kernel",
        rule: "true",
        default: |_, _| Value::Bool(true),
        get: |t, _| Value::Bool(t.attn_nc_fa_enabled),
        set: |t, _, v| t.attn_nc_fa_enabled = v.flag(),
    },
    Param {
        family: "attn_nc_fa",
        name: "pv_unroll8",
        kind: Kind::Variant,
        ty: Ty::Bool,
        axis: Axis::None,
        doc: "the non-coopmat flash prefill attention (attn_nc_fa) unrolls its P·V loop \
              PV_UNROLL keys at a time, else its -DPV_FULL_UNROLL build leaves the loop whole \
              for the driver to unroll (the same sums in the same order either way)",
        rule: "true on every device (rows can turn it off where the full unroll is faster)",
        default: |_, _| Value::Bool(true),
        get: |t, _| Value::Bool(t.attn_nc_fa_pv_unroll8),
        set: |t, _, v| t.attn_nc_fa_pv_unroll8 = v.flag(),
    },
    Param {
        family: "attn_nc_fa",
        name: "gqa_heads",
        kind: Kind::Variant,
        ty: Ty::Set(&[1, 2, 4]),
        axis: Axis::None,
        doc: "heads of one kv group a non-coopmat flash prefill (attn_nc_fa) workgroup takes, \
              so each staged K/V block serves that many heads' query rows (the _g2/_g4 builds, \
              bit-identical to 1); a layer whose heads per kv head it does not divide takes \
              the largest of 2 and 1 that does",
        rule: "2 (bit-identical cross-tier win across all measured non-coopmat hardware classes: \
               integrated Intel Xe1 under Mesa ANV, integrated AMD RDNA2 under AMD_PROPRIETARY, \
               and NVIDIA MX550)",
        default: |_, _| Value::Uint(2),
        get: |t, _| Value::Uint(t.attn_nc_fa_gqa_heads as u64),
        set: |t, _, v| t.attn_nc_fa_gqa_heads = v.usize(),
    },
    Param {
        family: "attn_nc_fa",
        name: "rows",
        kind: Kind::Variant,
        ty: Ty::Set(&[32, 64]),
        axis: Axis::None,
        doc: "query rows of a non-coopmat flash prefill (attn_nc_fa) workgroup: 32, or 64 so each \
              staged K/V block serves twice the rows (the _r64 builds, bit-identical to 32 for \
              finite inputs). 64 takes only a GQA tile (attn_nc_fa.gqa_heads 2 or 4 after \
              narrowing) of head dim 256 or less, and only where the device's shared memory \
              holds its tile; every other layer takes 32",
        rule: "32 on every device (rows can turn 64 on where it is measured faster)",
        default: |_, _| Value::Uint(32),
        get: |t, _| Value::Uint(t.attn_nc_fa_rows as u64),
        set: |t, _, v| t.attn_nc_fa_rows = v.usize(),
    },
    Param {
        family: "attn_nc_fa",
        name: "canvas_tile",
        kind: Kind::Variant,
        ty: Ty::Bool,
        axis: Axis::None,
        doc: "a Canvas-mask bidirectional non-coopmat flash prefill (attn_nc_fa) launch over head \
              dim 257..=512 takes the wider row tile (the _r32 build, 32 rows instead of 16), so \
              one staged K/V stream serves twice the canvas rows: requires a whole tiled tile's \
              rows and a device whose shared memory holds the tile, and the output is \
              bit-identical to the base tile; every other bidirectional mask keeps the base tile",
        rule: "false (a row turns it on where it is measured faster)",
        default: |_, _| Value::Bool(false),
        get: |t, _| Value::Bool(t.attn_nc_fa_canvas_tile),
        set: |t, _, v| t.attn_nc_fa_canvas_tile = v.flag(),
    },
    Param {
        family: "attn_nc_fa",
        name: "min_head_rows",
        kind: Kind::Host,
        ty: uint(0, USIZE),
        axis: Axis::None,
        doc: "fewest query rows * KV heads tiles that take the non-coopmat flash prefill \
              (attn_nc_fa) below 64 rows at attn_flash.min_kv_deep+ keys; fewer stay on the \
              split-K tier, which spreads a short prompt's keys over many more workgroups (the \
              coopmat tiers' floor is attn_flash.min_head_rows); the unit is rows * KV heads, so a model \
              with more KV heads crosses it at fewer rows",
        rule: "24 (a row lowers it to 16 for integrated Intel Xe1 under Mesa ANV and raises it to 28 \
               for NVIDIA MX550)",
        default: |_, _| Value::Uint(24),
        get: |t, _| Value::Uint(t.attn_nc_fa_min_head_rows as u64),
        set: |t, _, v| t.attn_nc_fa_min_head_rows = v.usize(),
    },
    Param {
        family: "attn_split",
        name: "target_chunks",
        kind: Kind::Fixed,
        ty: uint(32, 32),
        axis: Axis::None,
        doc: "decode split-K attention: chunks per head (attn_live.comp computes the same policy)",
        rule: "32 (fixed: attn_live.comp)",
        default: |_, _| Value::Uint(crate::adapter::ATTN_SPLIT.target_chunks as u64),
        get: |_, _| Value::Uint(crate::adapter::ATTN_SPLIT.target_chunks as u64),
        set: fixed_set,
    },
    Param {
        family: "attn_split",
        name: "min_chunk",
        kind: Kind::Fixed,
        ty: uint(64, 64),
        axis: Axis::None,
        doc: "split-K attention of a batched forward's rows: fewest keys per chunk (decode rows \
              take attn_split.decode_min_chunk)",
        rule: "64 (fixed: the host policy the small-batch prefill tiers were measured with)",
        default: |_, _| Value::Uint(crate::adapter::ATTN_SPLIT.min_chunk as u64),
        get: |_, _| Value::Uint(crate::adapter::ATTN_SPLIT.min_chunk as u64),
        set: fixed_set,
    },
    Param {
        family: "attn_split",
        name: "decode_min_chunk",
        kind: Kind::Host,
        // Decode's own ceiling: the split-K chunk the decode path prices, not the prefill
        // policy's (which the kernel's stage bound sets).
        ty: uint(1, crate::attn_chunk::ATTN_DECODE_MAX_CHUNK as u64),
        axis: Axis::None,
        doc: "decode split-K attention: fewest keys per chunk, for a decode row and for the MTP \
              verify rows that must match it; it sets the chunk of every span under 32 times \
              its value",
        rule: "16 on a discrete device in the slow class (no matrix units and no accelerated \
               int8 dot, or wave64-only), where it was measured; else 64",
        default: |f, _| {
            Value::Uint(if !f.integrated && f.slow_class() {
                crate::attn_chunk::SLOW_CLASS_DECODE_MIN_CHUNK
            } else {
                crate::attn_chunk::DECODE_MIN_CHUNK
            } as u64)
        },
        get: |t, _| Value::Uint(t.attn_decode_min_chunk as u64),
        set: |t, _, v| t.attn_decode_min_chunk = v.usize(),
    },
    Param {
        family: "attn_split",
        name: "decode_gqa_heads",
        kind: Kind::Variant,
        ty: Ty::Schedule(&[1, 2, 4, 8]),
        axis: Axis::None,
        doc: "query heads of one kv group a decode split-K workgroup (attn_decode) takes, so \
              each K/V row it loads serves that many heads (_g2/_g4 at hd 128 and _g2/_g4/_g8 at \
              hd 64, with 1's arithmetic per head; no window only); with attn_decode.g4_rowsplit \
              on, a step of 2 or more runs as 4 at hd 128 on 4:1+ layers \
              (attn_decode_g4_rowsplit), so forcing 2 heads there needs \
              attn_decode.g4_rowsplit=false; auto: a ladder over the layer's K/V bytes against \
              device.llc_bytes (1@0;2@1;4@4 at hd 128, 2@0;4@4 at hd 64) unless a row or setting \
              supplies another; a layer whose heads per kv head a step does not divide takes the \
              largest built count that does",
        rule: "2 (cross-tier win across discrete AMD RDNA3, integrated AMD RDNA2, integrated \
               Intel Xe1 and NVIDIA MX550; `auto` selects the cache-aware ladder 1@0;2@1;4@4 \
               against device.llc_bytes; rows set ladders on RX 7900 XTX RADV, RX 9060 XT RADV, \
               Intel Xe1 ANV and NVIDIA MX550)",
        default: |_, _| Value::Text("2".to_string()),
        get: |t, _| Value::Text(t.attn_decode_gqa_heads.to_string()),
        set: |t, _, v| {
            t.attn_decode_gqa_heads = Schedule::parse(v.text()).expect("validated as a schedule")
        },
    },
    Param {
        family: "attn_split",
        name: "rows_x",
        kind: Kind::Variant,
        ty: Ty::Bool,
        axis: Axis::None,
        doc: "small-m (rows > 1) static split-K pass 1 uses the row-major grid (rows * group, \
              n_chunks, nkv) (-DROWS_X builds of attn_partial.comp, bit-identical to the default \
              grid) so every reader of one (kvh, chunk) K/V slice runs together for L2 reuse; \
              rows == 1 decode is untouched",
        rule: "false (rows turn it on for integrated AMD RDNA2 under Mesa RADV via \
               radv-rdna2-integrated-attn-split-rows-x and for the NVIDIA MX550 via \
               nvidia-mx550-attn-split-rows-x)",
        default: |_, _| Value::Bool(false),
        get: |t, _| Value::Bool(t.attn_split_rows_x),
        set: |t, _, v| t.attn_split_rows_x = v.flag(),
    },
    Param {
        family: "attn_split",
        name: "hd_spec",
        kind: Kind::Variant,
        ty: Ty::Bool,
        axis: Axis::None,
        doc: "dispatch split-K attention partials (attn_partial* and attn_decode for hd != 128) \
              with head-dim specialization; false selects the general-loop -DNO_HD_SPEC builds \
              (A/B diagnostic; hd=128 attn_decode is unaffected)",
        rule: "true",
        default: |_, _| Value::Bool(true),
        get: |t, _| Value::Bool(t.attn_split_hd_spec),
        set: |t, _, v| t.attn_split_hd_spec = v.flag(),
    },
    Param {
        family: "attn_split",
        name: "combine_fast",
        kind: Kind::Variant,
        ty: Ty::Bool,
        axis: Axis::None,
        doc: "the replayed split-K decode combines its partials with attn_combine_live_fast[_q8]: \
              one subgroupMax and one barrier in place of two loops over shared memory, a third of \
              that memory, a workgroup for every 32 dims of a head, and scratch buffers packed to \
              the most chunks a token can count. Bit-identical on the Arc A750 under ANV (Mesa \
              26.3.3); another driver may fuse a multiply-add in one build and not the other",
        rule: "false (its speed was measured on one card only; a row turns it on for discrete Xe1 \
               under Mesa ANV, that card's class)",
        default: |_, _| Value::Bool(false),
        get: |t, _| Value::Bool(t.attn_combine_fast),
        set: |t, _, v| t.attn_combine_fast = v.flag(),
    },
    Param {
        family: "attn_split",
        name: "max_chunk",
        kind: Kind::Fixed,
        ty: uint(64, crate::adapter::ATTN_PARTIAL_MAX_CHUNK as u64),
        axis: Axis::None,
        doc: "split-K attention: most keys per chunk (the partial kernel stages one chunk's \
              scores, so the ceiling is its own stage bound)",
        rule: "1024 (fixed: attn_partial.comp; decode split-K stays capped at 512 in attn_decode.comp/attn_live.comp)",
        default: |_, _| Value::Uint(crate::adapter::ATTN_SPLIT.max_chunk as u64),
        get: |_, _| Value::Uint(crate::adapter::ATTN_SPLIT.max_chunk as u64),
        set: fixed_set,
    },
    Param {
        family: "attn_decode",
        name: "enabled",
        kind: Kind::Variant,
        ty: Ty::Bool,
        axis: Axis::None,
        doc: "the decode split-K pass 1 takes the decode-only attn_decode builds where one serves \
              the shape (with the arithmetic of the general attn_partial builds it replaces), else \
              attn_partial",
        rule: "true",
        default: |_, _| Value::Bool(true),
        get: |t, _| Value::Bool(t.attn_decode_enabled),
        set: |t, _, v| t.attn_decode_enabled = v.flag(),
    },
    Param {
        family: "attn_decode",
        name: "short_pipeline",
        kind: Kind::Variant,
        ty: Ty::Choice(ShortPipeline::NAMES),
        axis: Axis::None,
        doc: "the head dims whose decode split-K pass 1 holds half the keys at a time in its Q·K \
              loop (the attn_decode _short builds, with the default ones' arithmetic), for a \
              device whose threads spill registers in the full loop. hd128: with 2 query heads a \
              workgroup (attn_split.decode_gqa_heads). hd256: every head-dim-256 build. all: \
              both. Every other shape keeps its default build",
        rule: "off on every device (rows can turn it on where it is measured faster)",
        default: |_, _| Value::Text(ShortPipeline::Off.name().to_string()),
        get: |t, _| Value::Text(t.attn_decode_short_pipeline.name().to_string()),
        set: |t, _, v| {
            t.attn_decode_short_pipeline =
                ShortPipeline::from_name(v.text()).expect("validated as a short_pipeline value");
        },
    },
    Param {
        family: "attn_decode",
        name: "g4_rowsplit",
        kind: Kind::Variant,
        ty: Ty::Bool,
        axis: Axis::None,
        doc: "at head dim 128 without a sliding window, raise any grouped \
              attn_split.decode_gqa_heads step (>= 2) to 4 query heads a workgroup where nh / nkv \
              is a multiple of 4 and take the 4xSIMD32 two-phase row-split builds \
              (attn_decode_g4_rowsplit{,_dynac}, 128 threads, 1 query head per pinned 32-lane \
              subgroup) instead of attn_decode_g4{,_dynac}; leaves head dim 64, 1-head steps, \
              2:1 layers, and windowed layers unchanged. A device that cannot pin 32-lane \
              subgroups, or runs the wave64 path, resolves it to false",
        rule: "false on every device (rows can turn it on where it is measured faster)",
        default: |_, _| Value::Bool(false),
        get: |t, _| Value::Bool(t.attn_decode_g4_rowsplit),
        set: |t, _, v| t.attn_decode_g4_rowsplit = v.flag(),
    },
    Param {
        family: "attn_decode",
        name: "dsw",
        kind: Kind::Fixed,
        ty: Ty::Set(&[32]),
        axis: Axis::None,
        doc: "lanes that share one key's dot product in the decode split-K pass 1 \
              (attn_decode.comp): the whole pinned subgroup, reduced by a plain subgroupAdd",
        rule: "32 (fixed: attn_decode.comp)",
        default: |_, _| Value::Uint(u64::from(crate::kernels::ATTN_DECODE_DSW)),
        get: |_, _| Value::Uint(u64::from(crate::kernels::ATTN_DECODE_DSW)),
        set: fixed_set,
    },
    Param {
        family: "attn_decode",
        name: "wg",
        kind: Kind::Fixed,
        ty: Ty::Set(&[64]),
        axis: Axis::None,
        doc: "threads per workgroup of the standard decode split-K pass 1 builds \
              (attn_decode.comp's default local_size_x = 64; the attn_decode.g4_rowsplit \
              builds use 128)",
        rule: "64 (fixed: attn_decode.comp standard builds; g4_rowsplit uses 128)",
        default: |_, _| Value::Uint(u64::from(crate::kernels::ATTN_DECODE_WG)),
        get: |_, _| Value::Uint(u64::from(crate::kernels::ATTN_DECODE_WG)),
        set: fixed_set,
    },
    Param {
        family: "attn_mrows",
        name: "mode",
        kind: Kind::Variant,
        ty: Ty::Choice(AttnMrowsMode::NAMES),
        axis: Axis::None,
        doc: "rows-batched split-K attention tier (attn_partial_mrows_c256) for small-m deep-kv \
              prefills. auto: where attn_mrows.min_rows / min_kv admit the shape. off: never. \
              force: wherever the kernel serves the shape, bypassing that heuristic",
        rule: "auto",
        default: |_, _| Value::Text(AttnMrowsMode::Auto.name().to_string()),
        get: |t, _| Value::Text(t.attn_mrows_mode.name().to_string()),
        set: |t, _, v| {
            t.attn_mrows_mode =
                AttnMrowsMode::from_name(v.text()).expect("validated as an attn_mrows mode");
        },
    },
    Param {
        family: "attn_mrows",
        name: "min_rows",
        kind: Kind::Host,
        ty: uint(2, 64),
        axis: Axis::None,
        doc: "fewest query rows that take the rows-batched split-K tier at attn_mrows.min_kv+ \
              keys (hd=128 shapes below attn_flash.min_head_rows also enter from 8 rows)",
        rule: "12 (rows lower it to 4 for integrated AMD RDNA2 under AMD_PROPRIETARY, and to 2 \
               for Intel Xe1 under Mesa ANV — integrated and discrete — and the NVIDIA MX550)",
        default: |_, _| Value::Uint(12),
        get: |t, _| Value::Uint(t.attn_mrows_min_rows as u64),
        set: |t, _, v| t.attn_mrows_min_rows = v.usize(),
    },
    Param {
        family: "attn_mrows",
        name: "min_kv",
        kind: Kind::Host,
        ty: uint(0, USIZE),
        axis: Axis::None,
        doc: "fewest cached keys that take the rows-batched split-K attention tier",
        rule: "8192 (rows lower it to 2048 for Intel Xe1 under Mesa ANV — integrated and discrete \
               — and integrated AMD RDNA2 under AMD_PROPRIETARY, and to 1024 for the NVIDIA MX550)",
        default: |_, _| Value::Uint(8192),
        get: |t, _| Value::Uint(t.attn_mrows_min_kv as u64),
        set: |t, _, v| t.attn_mrows_min_kv = v.usize(),
    },
    Param {
        family: "attn_mrows",
        name: "gqa_heads",
        kind: Kind::Variant,
        ty: Ty::Set(&[1, 2, 4]),
        axis: Axis::None,
        doc: "heads of one kv group a rows-batched split-K attention (attn_mrows) workgroup \
              takes, so each K/V element it loads serves that many heads (the _g2/_g4 builds, \
              bit-identical to 1); a layer whose heads per kv head it does not divide, or a \
              device whose shared memory does not hold the build, takes the largest of 2 and 1 \
              that does",
        rule: "1 on every device (a row turns 4 on for discrete AMD RDNA3 under RADV via \
               radv-rdna3-mrows-gqa4)",
        default: |_, _| Value::Uint(1),
        get: |t, _| Value::Uint(t.attn_mrows_gqa_heads as u64),
        set: |t, _, v| t.attn_mrows_gqa_heads = v.usize(),
    },
    Param {
        family: "attn_mrows",
        name: "subgroup",
        kind: Kind::Variant,
        ty: Ty::Set(&[4, 8, 16, 32, 64]),
        axis: Axis::None,
        doc: "lanes of the subgroup a rows-batched split-K attention (attn_mrows) workgroup is \
              pinned to: 64 on wave64-only (GCN) devices, 32 on RDNA/NVIDIA/Intel (with rows \
              selecting 16 where measured faster), and subgroup_max on narrower-only devices. \
              Different widths add the keys' dots in different orders, so they are not \
              bit-identical. A width the device cannot pin falls back to the device's default",
        rule: "64 on wave64-only (GCN) devices, subgroup_max on narrower-only devices, else 32 \
               (rows can turn 16 on where it is measured faster)",
        default: |f, _| crate::tuning::width::native_width_default(f),
        get: |t, _| Value::Uint(u64::from(t.attn_mrows_subgroup)),
        set: |t, _, v| t.attn_mrows_subgroup = v.u32(),
    },
    Param {
        family: "mla",
        name: "sg_width",
        kind: Kind::Pin,
        ty: Ty::Set(&[4, 8, 16, 32, 64]),
        axis: Axis::None,
        doc: "lanes of the subgroup the MLA subgroup tier (mla.comp -DMLA_SG) pins via \
              params.glsl (P_SG); 64 on wave64-only (GCN) devices, subgroup_max on \
              narrower-only devices, else 32. Widths reduce in different subgroup orders, so \
              their outputs are not bit-identical",
        rule: "64 on wave64-only (GCN) devices, subgroup_max on narrower-only devices, else 32",
        default: |f, _| crate::tuning::width::native_width_default(f),
        get: |t, _| Value::Uint(u64::from(t.mla_sg_width)),
        set: |t, _, v| t.mla_sg_width = v.u32(),
    },
    Param {
        family: "mla",
        name: "sg_enabled",
        kind: Kind::Variant,
        ty: Ty::Bool,
        axis: Axis::None,
        doc: "MLA attention takes the subgroup single-pass tier (mla.comp's -DMLA_SG builds) \
              where the device can pin mla.sg_width, else the scalar two-pass builds; not \
              bit-identical (online softmax)",
        rule: "true",
        default: |_, _| Value::Bool(true),
        get: |t, _| Value::Bool(t.mla_sg_enabled),
        set: |t, _, v| t.mla_sg_enabled = v.flag(),
    },
    Param {
        family: "mla",
        name: "route",
        kind: Kind::Variant,
        ty: Ty::Choice(MlaRoute::NAMES),
        axis: Axis::None,
        doc: "MLA lowering route: single dispatches mla.comp directly; three_step lowers Op::Mla \
              as batched multi-head Q8_0 absorb (coopmat or non-coopmat FMA) + query RoPE, \
              absorbed-query mla.comp core, and batched multi-head Q8_0 project; flash replaces \
              the absorbed core with the 576/512 cooperative-matrix flash kernel (head-folded for \
              low-row decode, row-tiled for prefill) or the 576/512 non-coopmat attn_nc_fa core \
              (falls back to the absorbed core or single when unsupported)",
        rule: "single",
        default: |_, _| Value::Text(MlaRoute::Single.name().to_string()),
        get: |t, _| Value::Text(t.mla_route.name().to_string()),
        set: |t, _, v| {
            t.mla_route = MlaRoute::from_name(v.text()).expect("validated as an mla route");
        },
    },
    Param {
        family: "kv",
        name: "inline_decode",
        kind: Kind::Variant,
        ty: Ty::Bool,
        axis: Axis::None,
        doc: "Vulkan decode attention reads a coupled Q4_0/Q4_1/Q5_0/Q5_1/IQ4_NL KV cache and \
              dequantizes it inline in the shader (and records quantized KV decode replay via \
              quant_kv_*_dyn + attn_partial_dynac_ml_*_bda) instead of a dequant_kv_f16 prepass; \
              only applies on single-row decode with head_dim % 4 == 0, head_dim <= 512, span > 1 \
              chunk, and no wrapped ring cache",
        rule: "false (opt-in: ties or slightly loses against dequant_kv_f16 on measured GPUs)",
        default: |_, _| Value::Bool(false),
        get: |t, _| Value::Bool(t.kv_inline_decode),
        set: |t, _, v| t.kv_inline_decode = v.flag(),
    },
];
