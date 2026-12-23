//! The adapter's `Op::Linear` routes: the non-coopmat tier a device takes ([`NcTier`]), the
//! quantized and float linear lowerings built on it, and the int8 activation helpers they share.

use super::*;

/// Pool tags of the `quant_q8` outputs `(codes, block scales, block sums)` the decode tier
/// (`m == 1`) and the multi-row verify tier each own: the two tiers keep separate pool and memo
/// tags.
pub(super) const Q8_TAGS_DECODE: (&str, &str, &str) = ("mmv_qa", "mmv_dact", "mmv_sact");
const Q8_TAGS_VERIFY: (&str, &str, &str) = ("mmvr_qa", "mmvr_dact", "mmvr_sact");

/// The pooled `quant_q8` outputs of one activation matrix, as pool keys (only the `exp_int8`
/// `kq_warp` arms use [`quant_q8_pooled`] so far; `B-QUANT-Q8-POOLED-REUSE`).
pub(super) struct Q8Act {
    pub(super) qa: (&'static str, usize),
    pub(super) dact: (&'static str, usize),
    sact: (&'static str, usize),
}

/// Get-or-alloc the three `quant_q8` outputs for `m` rows of `in_f` and, unless `reuse` says the
/// same `x` was already quantized into them, record the quantize.
#[allow(clippy::too_many_arguments)]
pub(super) fn quant_q8_pooled(
    rec: &Recorder<'_>,
    pool: &mut ScratchPool,
    be_: &VulkanBackend,
    xb: &dyn Buffer,
    m: usize,
    in_f: usize,
    tags: (&'static str, &'static str, &'static str),
    reuse: bool,
) -> Result<Q8Act> {
    let nblk = in_f / 32;
    let act = Q8Act {
        qa: pooled(pool, be_, tags.0, m * in_f)?,
        dact: pooled(pool, be_, tags.1, m * nblk * 2)?,
        sact: pooled(pool, be_, tags.2, m * nblk * 2)?,
    };
    if !reuse {
        rec.quant_q8(
            xb,
            pool[&act.qa].as_ref(),
            pool[&act.dact].as_ref(),
            pool[&act.sact].as_ref(),
            m,
            in_f,
        );
    }
    Ok(act)
}

/// The coopmat-warp prefill GEMM tile selection of `quant_linear`'s coopmat tier: the A_GLOBAL
/// f16-A cast, the narrow-n split-K (`split_k_plan`), or the direct tile — reading the weight from
/// `w_addr` (the resident weight's BDA, or the streamed pool-arena base). Callers pass the padded
/// `out` (see `with_padded_dst`).
#[allow(clippy::too_many_arguments)]
fn native_warp_gemm(
    be_: &VulkanBackend,
    dt: infr_core::DType,
    w_addr: u64,
    w_off: usize,
    xb: &dyn Buffer,
    out: &dyn Buffer,
    m: usize,
    in_f: usize,
    out_f: usize,
    rec: &Recorder<'_>,
    pool: &mut ScratchPool,
) -> Result<()> {
    // A_GLOBAL: convert A to f16 ONCE (a cheap cast-copy — the warp kernels rounded A to f16 in
    // their staging loop anyway, so numerics are identical) and let the warptiles coopMatLoad it
    // straight from global. Dropping the As stage shrinks LDS to Bs-only → higher occupancy.
    // `gemm_warp.direct_a`: skip the store_f16 pass — the _direct kernel variants read f32
    // activations directly and cast to f16 in As staging (saves one dispatch + barrier per GEMM
    // at the cost of reintroducing As shared memory).
    // The narrow (BN=128) tiles behind the direct, A_GLOBAL and split-K routes stage k 64 at a
    // time with no tail guard, so an `in_f` that is only a multiple of 32 must take
    // `matmul_native_off`, which falls back to a BK=32 tile.
    let k64 = in_f.is_multiple_of(64);
    let direct_a = be_.tuning().gemm_warp_direct_a;
    let use_direct = direct_a
        && out_f.is_multiple_of(128)
        && k64
        && crate::gemm::native_gemm_warp_n128_direct_kernel_name(dt).is_some();
    // Q2_0 and PQ2_0 take these tiles only under `gemm.q2_warp`, and have no tile but these:
    // without `use_ag` they end in `matmul_native_off`'s 64x64 tile.
    let use_ag = !use_direct
        && crate::gemm::native_gemm_warp_on(be_.tuning(), dt)
        && out_f.is_multiple_of(128)
        && k64
        && crate::gemm::native_gemm_warp_ag_kernel_name(dt).is_some()
        && be_.cfg().kernels.vulkan.gemm_warp;
    let a16 = if use_ag {
        let mpad = m.div_ceil(64) * 64;
        let key = pooled(pool, be_, "lin_a16", mpad * in_f * 2)?;
        rec.store_f16(xb, pool[&key].as_ref(), m * in_f, 0);
        Some(key)
    } else {
        None
    };
    let splits = be_.split_k_splits(m, in_f, out_f);
    // The split-K tile the recorder takes for this A: the f16 one, else the f32 one.
    let split_tile = match a16 {
        Some(_) => crate::gemm::native_gemm_warp_sk_ag_kernel_name(dt),
        None => crate::gemm::native_gemm_warp_sk_kernel_name(dt),
    };
    if splits > 1 && k64 && split_tile.is_some() {
        let mpad = m.div_ceil(64) * 64;
        let pk = pooled(pool, be_, "splitk_part", splits * mpad * out_f * 4)?;
        let a: &dyn Buffer = match &a16 {
            Some(k16) => pool[k16].as_ref(),
            None => xb,
        };
        rec.matmul_native_splitk(
            dt,
            a,
            w_addr,
            w_off,
            pool[&pk].as_ref(),
            out,
            m,
            in_f,
            out_f,
            splits,
            a16.is_some(),
        );
    } else if use_direct {
        rec.matmul_native_f32a(dt, xb, w_addr, w_off, out, m, in_f, out_f);
    } else if let Some(k16) = &a16 {
        rec.matmul_native_f16a(dt, pool[k16].as_ref(), w_addr, w_off, out, m, in_f, out_f);
    } else {
        rec.matmul_native_off(dt, xb, w_addr, w_off, out, m, in_f, out_f);
    }
    Ok(())
}

/// The padded-dst dance shared by every tiled prefill GEMM tier (the coopmat tier and the
/// non-coopmat `nc_mmq`/`nc_fma` tier, resident and streamed): a GEMM may write up to `ceil(m/64)*64` rows
/// (some tiles store their pad rows, the dp4a K-quant GEMM does not), so an Internal (row-padded)
/// `dst` is written direct, while a non-Internal `dst` (e.g. the lm_head
/// `logits` Output) gets a padded temp the `record` closure fills, then a copy of the `m` real
/// rows back into `y`. Extracted so the three tiers stay byte-identical.
fn with_padded_dst<F>(
    be_: &VulkanBackend,
    graph: &Graph,
    rec: &Recorder<'_>,
    dst: &TensorId,
    y: &dyn Buffer,
    m: usize,
    out_f: usize,
    transient: &mut Vec<Box<dyn Buffer>>,
    record: F,
) -> Result<()>
where
    F: FnOnce(&dyn Buffer) -> Result<()>,
{
    let dst_internal = matches!(graph.tensors[dst.0 as usize].kind, TensorKind::Internal);
    let eb = graph.desc(*dst).dtype.dense_bytes(1).unwrap_or(4);
    // alloc_uninit: the copy reads only the m real rows, and the GEMM writes every one of them.
    let tmp = if dst_internal {
        None
    } else {
        let mpad = m.div_ceil(64) * 64;
        Some(be_.alloc_uninit((mpad * out_f * eb).max(4), BufferUsage::Activations)?)
    };
    let out: &dyn Buffer = match &tmp {
        Some(t) => t.as_ref(),
        None => y,
    };
    record(out)?;
    if let Some(t) = tmp {
        rec.copy(t.as_ref(), 0, y, 0, m * out_f * eb);
        transient.push(t);
    }
    Ok(())
}

/// The arms of the non-coopmat tiled prefill GEMM tier (see the NON-COOPMAT comment in
/// `quant_linear`): dp4a mmq for integer-coded weights, the fma warptile for float, and the fp32
/// K-quant tile for the K-quants on a device whose int8 dot is emulated.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum NcGemm {
    Mmq,
    Fma,
    /// The fp32 K-quant tile (`native_gemm_kq_fma.comp`): Q4_0/Q4_K/Q6_K weights dequantized
    /// in-shader, for parts without fast int8 dot (GCN) where the dp4a mmq emulation is slow. It
    /// carries the plan [`kq_fma_plan`] checked against the device: tile width and k slices.
    KqFma {
        bn: usize,
        splits: usize,
    },
}

/// The device facts a non-coopmat prefill choice reads: the capability bits, the kernel switches,
/// the resolved tuning, and the widest grid a dispatch may name. Borrowed from a backend in
/// production, and built from plain values in tests so the choice runs without a device.
#[derive(Clone, Copy)]
pub(super) struct NcTier<'a> {
    pub(super) caps: &'a infr_core::backend::Capabilities,
    pub(super) vk: &'a infr_core::config::VulkanCfg,
    pub(super) tuning: &'a crate::tuning::Tuning,
    /// `maxComputeWorkGroupCount[0]`, the fp32 K-quant tile's grid cap.
    pub(super) max_x: u32,
    /// Whether [`mrow_arm`] gives up the int8 multi-row GEMV ([`NcTier::demoting_int8_mrow`]).
    pub(super) demote_int8_mrow: bool,
}

impl<'a> NcTier<'a> {
    pub(super) fn of(be_: &'a VulkanBackend) -> Self {
        Self {
            caps: be_.caps(),
            vk: &be_.cfg().kernels.vulkan,
            tuning: be_.tuning(),
            max_x: be_.kernel_limits().workgroup_count_x,
            demote_int8_mrow: false,
        }
    }

    /// This tier with [`mrow_arm`] never choosing the int8 multi-row GEMV: its rows take the f32
    /// dequantising one where their band has it and the tiled GEMMs where it does not.
    pub(super) fn demoting_int8_mrow(self) -> Self {
        Self {
            demote_int8_mrow: true,
            ..self
        }
    }

    /// `of(be_)`, seeing `caps` instead of the device's own where a route changed them
    /// (`gemm_route_caps`).
    fn with_caps(
        be_: &'a VulkanBackend,
        caps: &'a Option<infr_core::backend::Capabilities>,
    ) -> Self {
        match caps {
            Some(caps) => Self {
                caps,
                ..Self::of(be_)
            },
            None => Self::of(be_),
        }
    }
}

/// The capabilities a `dt` Linear's route choice sees, or `None` where the device's own apply: the
/// device without f16 coopmat, when the caller turned the coopmat tier off (`coopmat`), when
/// `gemm.float_coopmat` is off and the weight is F16 or BF16, or when `gemm.quant_coopmat` is off
/// and the weight is any other native format. A device seen that way sends the Linear to the
/// non-coopmat tier (`nc_gemm_choice`): the fma GEMM for a float weight, the dp4a mmq GEMM (or the
/// fp32 K-quant tile) for a quantized one. F32 weights have no coopmat GEMM to switch and only
/// follow `coopmat`.
pub(super) fn gemm_route_caps(
    caps: &infr_core::backend::Capabilities,
    dt: infr_core::DType,
    float_coopmat: bool,
    quant_coopmat: bool,
    coopmat: bool,
) -> Option<infr_core::backend::Capabilities> {
    use infr_core::DType::{Bf16, F16, F32};
    let switched_off = match dt {
        F16 | Bf16 => !float_coopmat,
        F32 => false,
        _ => !quant_coopmat,
    };
    (!coopmat || switched_off).then(|| infr_core::backend::Capabilities {
        coopmat_f16: None,
        ..caps.clone()
    })
}

/// Whether the fp32 K-quant prefill tile can serve a `Linear` of `dt` at
/// `[m, in_f] x [out_f, in_f]ᵀ` on `t`'s device: a dtype it dequantizes, whole 256-element k blocks
/// from an aligned weight base, a weight the tiled kernels can address, and a plan whose tile and
/// grid the device can build and dispatch.
fn kq_fma_covers(
    t: NcTier<'_>,
    dt: infr_core::DType,
    m: usize,
    in_f: usize,
    out_f: usize,
    w_off: usize,
) -> bool {
    crate::gemm::native_gemm_kq_fma_supported(dt)
        && in_f.is_multiple_of(256)
        && w_off.is_multiple_of(256)
        && !crate::recorder::bda_weight_breaches(dt, in_f, out_f, t.vk)
        && kq_fma_plan_for(t, m, in_f, out_f).is_some()
}

/// [`kq_fma_plan`] against `t`'s device.
fn kq_fma_plan_for(t: NcTier<'_>, m: usize, in_f: usize, out_f: usize) -> Option<(usize, usize)> {
    kq_fma_plan(
        m,
        in_f,
        out_f,
        t.caps.compute_units.max(1) as usize,
        t.caps.max_shared_memory_bytes,
        t.max_x,
        KqFmaFill::of(t.tuning),
    )
}

/// How full the fp32 K-quant prefill GEMM's grid must be, in workgroups per compute unit:
/// `gemm_kq_fma.wide_fill_per_cu` before the wide tile is taken, `gemm_kq_fma.split_k_per_cu` as
/// the split-K aim ([`kq_fma_plan`]).
#[derive(Clone, Copy, Debug)]
pub(super) struct KqFmaFill {
    wide_per_cu: usize,
    split_per_cu: usize,
}

impl KqFmaFill {
    pub(super) fn of(t: &crate::tuning::Tuning) -> Self {
        Self {
            wide_per_cu: t.gemm_kq_fma_wide_fill_per_cu,
            split_per_cu: t.gemm_kq_fma_split_k_per_cu,
        }
    }
}

/// The DeltaNet kernels an `Op::DeltaNet` of `rows` rows takes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum DeltaNetRoute {
    /// `deltanet_seq` with its norm and gates passes (`Recorder::deltanet_seq_split`).
    Seq,
    /// `deltanet_chunked_split`: the chunked delta rule with its coopmat prep pass split out.
    ChunkedSplit,
    /// The monolithic `deltanet_chunked`.
    Chunked,
    /// The single-token recurrence (`deltanet`, or `deltanet_strided` for a strided source).
    Serial,
}

/// [`DeltaNetRoute`] for `rows` rows at `head_k`/`head_v` under `deltanet.prefill_mode`: one row
/// always takes the recurrence, and each mode falls down the list (seq, chunked split, chunked)
/// past a kernel that cannot serve the shape — `deltanet_seq` needs `head_k == 128` and `head_v`
/// a multiple of its column block, the split prep pass f16 cooperative matrices.
pub(super) fn deltanet_route(
    mode: crate::tuning::DeltaNetPrefill,
    rows: usize,
    head_k: usize,
    head_v: usize,
    f16_coopmat: bool,
) -> DeltaNetRoute {
    use crate::tuning::DeltaNetPrefill as Mode;
    if rows < 2 || mode == Mode::Serial {
        DeltaNetRoute::Serial
    } else if mode == Mode::Seq
        && head_k == 128
        && head_v.is_multiple_of(crate::recorder::DN_SEQ_NCOL)
    {
        DeltaNetRoute::Seq
    } else if mode != Mode::Chunked && f16_coopmat {
        DeltaNetRoute::ChunkedSplit
    } else {
        DeltaNetRoute::Chunked
    }
}

/// Whether a routed-expert FFN of `rows` rows can run its expert GEMMs on int8 activations: past
/// the small-batch threshold (`moe.small_m`), on a device with the packed int8 dot and with
/// `moe.int8_experts` on, the resident and paged batched arms dot int8-quantized activations
/// against the raw weight blocks. At or below the threshold the small-batch path runs the
/// dequantising f32 GEMVs. Conservative: the batched arms' own shape and activation gates only
/// narrow where this says yes, so a graph they would decline keeps the fp32 tile off too — the
/// safe side.
pub(super) fn moe_prefill_runs_int8(t: NcTier<'_>, rows: usize) -> bool {
    rows > t.tuning.moe_small_m && t.caps.i8_dot && t.tuning.moe_int8_experts
}

/// The multi-row GEMV arm a `Linear` takes, or `None` when the tiled GEMMs take it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum MrowArm {
    /// `linear_mmv_mrow_at`: activations quantized to int8, the dp4a dot over the raw weight blocks.
    Int8,
    /// `linear_native_mrow_at`: the f32 dequantising GEMV.
    F32,
}

/// [`MrowArm`] for a `Linear` on `t`'s device at `[m, in_f] x [out_f, in_f]ᵀ` with a `dt` weight:
/// the row bands ([`mrow_bands`], governed by `mmv_mrow.narrow_max_m`, `mmv_mrow.max_m`,
/// `mmv_mrow.wide_out_f_max`, and `mmv_mrow.m16_wide_out_f_max`) and the int8 kernel's own gates —
/// the packed int8 dot, `mmv_mrow.min_m`, `mmv_mrow.min_elems`, `mmv_mrow.max_out_f`, the builds
/// and switches, and which dtype set `Graph::mtp_verify` picks. `None` takes the tiled tier.
pub(super) fn mrow_arm(
    t: NcTier<'_>,
    graph: &Graph,
    dt: infr_core::DType,
    m: usize,
    in_f: usize,
    out_f: usize,
) -> Option<MrowArm> {
    mrow_arm_from(t, graph, dt, m, in_f, out_f, t.tuning.mmv_mrow_min_m)
}

/// [`mrow_arm`] with the int8 kernel's row floor given as `min_m` instead of `mmv_mrow.min_m`.
fn mrow_arm_from(
    t: NcTier<'_>,
    graph: &Graph,
    dt: infr_core::DType,
    m: usize,
    in_f: usize,
    out_f: usize,
    min_m: usize,
) -> Option<MrowArm> {
    let mmv_gate = t.caps.i8_dot
        && t.tuning.mmv_mrow_enabled
        && m >= min_m
        && in_f * out_f >= t.tuning.mmv_mrow_min_elems
        && out_f < t.tuning.mmv_mrow_max_out_f
        && crate::gemm::native_mmv_mrow_kernel_name(dt).is_some()
        && mrow_int8_dtype_ok(t.tuning, dt, graph.mtp_verify)
        && !(graph.mtp_verify && t.tuning.mmv_mw_moe_float && graph.has_routed_experts())
        && t.vk.mmv
        && !t.demote_int8_mrow;
    let mrow_tier = infr_core::tier::linear_tier(
        m,
        out_f,
        &mrow_bands(
            t.tuning.mmv_mrow_wide_out_f_max,
            t.tuning.mmv_mrow_m16_wide_out_f_max,
            t.tuning.mmv_mrow_narrow_max_m,
            t.tuning.mmv_mrow_max_m,
        ),
    );
    let in_band = |b: usize| mrow_tier == infr_core::tier::LinearTier::MultiRow { band: b };
    let mrow16 = in_band(MROW16_BAND)
        && mmv_gate
        && crate::gemm::native_mmv_mrow_m16_kernel_name(dt).is_some()
        && t.vk.mrow16;
    if (in_band(MROW_BAND) || mrow16)
        && in_f.is_multiple_of(32)
        && crate::gemm::native_mrow_kernel_name(dt).is_some()
        && t.vk.mrow
        && !crate::recorder::bda_weight_breaches(dt, in_f, out_f, t.vk)
    {
        if mmv_gate {
            Some(MrowArm::Int8)
        } else {
            Some(MrowArm::F32)
        }
    } else {
        None
    }
}

/// The row count of each int8 multi-row GEMV dispatch that serves a `dt` `Linear` of `m` rows the
/// tiled tier cannot take and the multi-row bands stop short of (`m` past the band maximum), or
/// `None` to leave it on the per-row f32 dequant GEMV. Only `out_f % 64 != 0` can take it:
/// [`mrow_arm_from`] already requires `in_f % 32 == 0`. Taken only where `mmv_mrow.untiled_int8`
/// is on and [`mrow_arm`] gives a full chunk the int8 arm. Such a `Linear` then no longer mixes an
/// int8 prefill phase without a cooperative matrix tier, and [`prefill_is_f32_only`] reads this same
/// rule so the fp32 K-quant tile's demotion takes it together with the in-band int8 arm; another
/// `Linear` of the phase can still run an f32 kernel. A coopmat phase stays f16-operand mixed
/// whatever this returns, which is why the parameter is on only for the device classes measured.
///
/// The rows go in chunks of the returned count, the last one the remainder. The remainder takes
/// the int8 arm whatever `mmv_mrow.min_m` says: that floor is for the rows a band is worth
/// choosing for, and a tail of a longer batch is not that choice. A one-row tail is judged as the
/// two-row band, whose builds serve one row too (the bands start at two rows). Each chunk's
/// activation, scale and output offsets must be a multiple of [`STORAGE_OFFSET_ALIGN`], so a
/// shape whose chunks would land elsewhere stays on the per-row GEMV.
pub(super) fn untiled_int8_chunk(
    t: NcTier<'_>,
    graph: &Graph,
    dt: infr_core::DType,
    m: usize,
    in_f: usize,
    out_f: usize,
) -> Option<usize> {
    let chunk = t.tuning.mmv_mrow_max_m.min(MROW_BANDS[MROW16_BAND].max_m);
    let tiled_shape = out_f.is_multiple_of(64) && in_f.is_multiple_of(32);
    let aligned = [chunk * in_f, chunk * (in_f / 32) * 2, chunk * out_f * 4]
        .iter()
        .all(|bytes| bytes.is_multiple_of(STORAGE_OFFSET_ALIGN));
    let int8_at = |rows: usize, min_m: usize| {
        mrow_arm_from(t, graph, dt, rows, in_f, out_f, min_m) == Some(MrowArm::Int8)
    };
    (t.tuning.mmv_mrow_untiled_int8
        && m > chunk
        && !tiled_shape
        && aligned
        && int8_at(chunk, t.tuning.mmv_mrow_min_m)
        && (m.is_multiple_of(chunk) || int8_at((m % chunk).max(2), 1)))
    .then_some(chunk)
}

/// Whether every prefill computation in `graph` runs on a float arm with the fp32 K-quant tile
/// available: no `Linear` of more than one row takes an int8-activation kernel ([`MrowArm::Int8`],
/// or the dp4a `mmq` tile for a weight [`kq_fma_covers`] cannot serve), and no routed-expert FFN of
/// more than one row runs its batched int8 expert GEMMs ([`moe_prefill_runs_int8`]).
///
/// The fp32 K-quant tile is chosen only there. Mixing f32 prefill Linears with int8-activation ones
/// in one phase measured further from the CPU reference than all-int8 (gemma-3-1b: prefill KL
/// 0.7447 against the Int8 row's 0.52 bound — `docs/testing/gpu-tolerance.md`, "Mixing f32 and int8 prefill
/// Linears", which says the cause is not established beyond that model); plan 23 calls such a
/// phase a defect, never a looser class. Decode rows (`m == 1`) are not part of the phase and do
/// not count.
///
/// A PART of a routed forward (a multi-GPU segment, a layer span) can hold the Linears and not the
/// `MoeFfn`; it is judged by [`Graph::has_routed_experts`] and its own token rows, so the model's
/// int8 experts still refuse the tile there.
pub(super) fn prefill_is_f32_only(t: NcTier<'_>, graph: &Graph) -> bool {
    let flat = graph.ops.iter().all(|op| match op {
        Op::Linear {
            weight,
            m,
            in_f,
            out_f,
            w_off,
            ..
        } => {
            let (m, in_f, out_f, w_off) = (
                *m as usize,
                *in_f as usize,
                *out_f as usize,
                *w_off as usize,
            );
            if m <= 1 {
                return true;
            }
            let dt = graph.desc(*weight).dtype;
            // `quant_linear` dispatches the int8 `native_mmv_q2_warp_mrow` verify twin ahead of
            // `mrow_arm`, including shapes where `mrow_arm` returns `F32` (e.g. `m = 2 < min_m`) or
            // `None` (e.g. `m = 9..=16` past `m16_wide_out_f_max`).
            let moe_float = t.tuning.mmv_mw_moe_float && graph.has_routed_experts();
            let breaches = crate::recorder::bda_weight_breaches(dt, in_f, out_f, t.vk);
            if q2_warp_choice(
                t.caps,
                t.vk,
                t.tuning,
                dt,
                m,
                in_f,
                out_f,
                w_off,
                graph.mtp_verify,
                moe_float,
                breaches,
            )
            .is_some()
            {
                return false;
            }
            // The same holds for the int8 `exp_native_gemv_kq_warp_mrow_i8_*` verify twin
            // (`gemv.kq_warp_act = exp_int8`), also dispatched ahead of `mrow_arm`. Its f32 build
            // is an f32 Linear, which the fall-through below judges like any other f32 Linear (it
            // can only decline the tile, never admit it wrongly).
            let kq_act = kq_warp_act_for(t.caps, t.vk, t.tuning, dt, moe_float);
            if kq_act == crate::gemm::KqWarpAct::ExpInt8
                && kq_warp_choice(
                    t.tuning.gemv_kq_warp,
                    t.tuning.gemv_kq_warp_rows,
                    kq_act,
                    dt,
                    m,
                    in_f,
                    w_off,
                    graph.mtp_verify,
                    breaches,
                )
                .is_some()
            {
                return false;
            }
            match mrow_arm(t, graph, dt, m, in_f, out_f) {
                // The routing sends this row to the int8 multi-row GEMV: the phase is not f32.
                Some(MrowArm::Int8) => return false,
                // …and to the f32 dequant multi-row GEMV when it goes the other way, which the
                // mmq test below would otherwise re-judge (a weight the tile cannot cover, or one
                // under the int8 floor, is f32 here and must not refuse the tile).
                Some(MrowArm::F32) => return true,
                None => {}
            }
            // …and one past the bands the tiled tier cannot take runs the int8 multi-row GEMV in
            // chunks (`untiled_int8_chunk`).
            if untiled_int8_chunk(t, graph, dt, m, in_f, out_f).is_some() {
                return false;
            }
            let gemm_ok = out_f.is_multiple_of(64) && in_f.is_multiple_of(32);
            !(gemm_ok
                && t.vk.mmq_fallback
                && !t.caps.f16_coopmat()
                && t.caps.i8_dot
                && t.tuning.gemm_mmq
                && infr_core::tensor::moe_mmq_ok(dt)
                && !kq_fma_covers(t, dt, m, in_f, out_f, w_off))
        }
        // `x` is a flat `[batch * ne]` activation (the seam's `hn`), so the token rows are its
        // numel over `ne` — the same division the lowering makes below. `shape.first()` would read
        // `batch * ne` and call every real routed prefill an int8 one.
        Op::MoeFfn { x, ne, .. } => {
            let rows = graph.desc(*x).numel() / (*ne as usize).max(1);
            !moe_prefill_runs_int8(t, rows)
        }
        _ => true,
    });
    if !flat {
        return false;
    }
    // A PART of a routed forward can hold the Linears and not the `MoeFfn` (a multi-GPU segment, a
    // layer span), yet the model's experts still run the batched int8 GEMM beside it. Such a graph
    // carries `part_of_routed`, so judge it by its own token rows — every op of a part shares the
    // batch — and refuse the tile there too.
    if graph.has_routed_experts() && !graph.ops.iter().any(|op| matches!(op, Op::MoeFfn { .. })) {
        let rows = graph.ops.iter().find_map(|op| match op {
            Op::Linear { m, .. } if *m > 1 => Some(*m as usize),
            _ => None,
        });
        if rows.is_some_and(|rows| moe_prefill_runs_int8(t, rows)) {
            return false;
        }
    }
    true
}

/// Whether `gemm.kq_fma` makes `graph`'s whole prefill run f32 on `t`'s device: the parameter is
/// on, the non-coopmat tier owns the Linears, and the graph is f32 once [`mrow_arm`] gives up the
/// int8 multi-row GEMV ([`NcTier::demoting_int8_mrow`]). The decision is the graph's, never one
/// Linear's: any Linear still on an int8 arm after the demotion keeps every Linear on today's
/// routes. That is a weight the tile cannot cover that goes to the `mmq` tile (outside the
/// multi-row bands, or one with no f32 multi-row build) or int8 routed experts
/// ([`moe_prefill_runs_int8`]).
///
/// An MTP verify graph is never demoted: its int8 multi-row GEMV is the arm the m = 1 decode runs
/// on the same weights ([`mrow_int8_dtype_ok`]), and verify must stay bit-identical to it, so it
/// keeps today's routes whole. `quant_linear` takes the demotion through [`mrow_tier_of`] and
/// `nc_gemm_choice` reads this same rule.
pub(super) fn kq_f32_prefill(t: NcTier<'_>, graph: &Graph) -> bool {
    t.tuning.gemm_kq_fma
        && !t.caps.f16_coopmat()
        && t.vk.mmq_fallback
        && prefill_is_f32_only(
            if graph.mtp_verify {
                t
            } else {
                t.demoting_int8_mrow()
            },
            graph,
        )
}

/// `t`, or `t` with [`mrow_arm`] giving up its int8 arm where [`kq_f32_prefill`] makes the whole
/// prefill f32: the tier `quant_linear` asks for a `Linear`'s multi-row arm, which keeps
/// `nc_gemm_choice`'s f32-only test true to what runs. Decode (`m == 1`) and verify graphs keep
/// `t`; decode takes no multi-row arm, so it never scans the graph.
pub(super) fn mrow_tier_of<'a>(t: NcTier<'a>, graph: &Graph, m: usize) -> NcTier<'a> {
    if m > 1 && !graph.mtp_verify && kq_f32_prefill(t, graph) {
        t.demoting_int8_mrow()
    } else {
        t
    }
}

/// Which non-coopmat tiled GEMM serves a `dt` Linear of `m` rows whose shape passed `gemm_ok`, or
/// `None` when the device has f16 coopmat (the coopmat tier owns it), `INFR_NO_MMQ_FALLBACK`
/// disabled the tier, or no build covers `dt`. Shared by `quant_linear` and `float_linear`. With
/// `gemm.mmq` off the tier keeps `NcGemm::KqFma` and `NcGemm::Fma` but never offers
/// `NcGemm::Mmq`, so a quantised weight falls to the fp32 K-quant tile where it covers the shape
/// and to the scalar GEMV where it does not.
#[allow(clippy::too_many_arguments)]
pub(super) fn nc_gemm_choice(
    t: NcTier<'_>,
    graph: &Graph,
    dt: infr_core::DType,
    gemm_ok: bool,
    m: usize,
    in_f: usize,
    out_f: usize,
    w_off: usize,
) -> Option<NcGemm> {
    if !gemm_ok || t.caps.f16_coopmat() || !t.vk.mmq_fallback {
        return None;
    }
    // A K-quant tile needs whole superblocks along k and an aligned weight base, and a plan this
    // device can build and dispatch; anything else falls through to the arms below. A weight past
    // the BDA addressing cap is declined too: the tiled GEMMs cannot read it, and the caller's
    // kernel choice for it must be the one it makes with the parameter off. The whole prefill must
    // be f32 first: an int8-activation Linear beside an f32 one is a mixed phase, and the tile is
    // not chosen into one (see `prefill_is_f32_only`). The int8 multi-row GEMV does not count
    // against it, because `kq_f32_prefill` has `quant_linear` take it off every Linear of such a
    // graph.
    let kq_fma = if kq_fma_covers(t, dt, m, in_f, out_f, w_off) && kq_f32_prefill(t, graph) {
        kq_fma_plan_for(t, m, in_f, out_f)
    } else {
        None
    };
    if let Some((bn, splits)) = kq_fma {
        // One slice always fits where the plan's did: the grid only narrows.
        let splits = if t.tuning.gemm_kq_fma_split_k {
            splits
        } else {
            1
        };
        Some(NcGemm::KqFma { bn, splits })
    } else if t.caps.i8_dot && t.tuning.gemm_mmq && infr_core::tensor::moe_mmq_ok(dt) {
        Some(NcGemm::Mmq)
    } else if crate::gemm::native_gemm_fma_kernel_name(dt).is_some() {
        Some(NcGemm::Fma)
    } else {
        None
    }
}

/// A quantised `Op::Linear` weight: where its bytes start, and the buffer holding them when it
/// is resident.
#[derive(Clone, Copy)]
pub(super) struct QuantWeight<'a> {
    /// The weight's first byte as a 64-bit device address: a resident weight's BDA, or the arena
    /// slot a dense-streaming pool staged it into.
    pub(super) addr: u64,
    /// The resident weight's buffer, for the few tiers whose kernel binds the weight as a
    /// descriptor rather than reading it by address; `None` for a streamed slot, which those
    /// tiers skip.
    pub(super) buffer: Option<&'a dyn Buffer>,
}

/// `Op::Linear` on a native quantised weight (`native_dense_supported`, plus any dtype the
/// non-coopmat fma tier reads), resident or streamed: the one routing both take, so a streamed
/// weight runs the kernel its resident twin would for the same shape, device and switches, and
/// only the weight's address differs. Not reached for F16/F32 (`float_linear`) or a fused
/// Linear+Add.
///
/// Where a streamed weight (`w.buffer` is `None`) cannot follow the resident route:
///  • the tiers whose kernel binds the weight buffer — every one of them opt-in: the `_cm8`
///    warptile, the fp8, bf16 and int8 Q8_0 coopmat GEMMs (the last has an arena-addressed build,
///    compiled for its parity test only) — are skipped, and the Linear takes the next tier down
///    (the non-coopmat tier where `_cm8` would run);
///  • the narrow Q4_K dp4a GEMM reads the slot through the arena-addressed build of the same
///    shader (`matmul_mmq_at`);
///  • a tiled GEMM it cannot take (a weight past the u32 addressing cap) keeps the per-row GEMV,
///    where the resident Linear fails loudly.
///
/// The quantised-activation memo (see `LowerCtx::mmv_memo`) holds `quant_q8(x)` only, keyed by
/// the activation tensor and shape, so it is independent of the weight and of where it lives.
/// Staging a streamed weight between two Linears that share `x` records a copy into the arena
/// and nothing that writes the pooled quant scratch, and a segment cut or ring rotation in
/// between keeps that scratch (the pool lives for the whole forward) and orders the new
/// segment after the old with a seeded barrier.
#[allow(clippy::too_many_arguments)]
pub(super) fn quant_linear(
    be_: &VulkanBackend,
    graph: &Graph,
    dt: infr_core::DType,
    w: QuantWeight<'_>,
    w_off: usize,
    x: &TensorId,
    xb: &dyn Buffer,
    y: &dyn Buffer,
    dst: &TensorId,
    m: usize,
    in_f: usize,
    out_f: usize,
    rec: &Recorder<'_>,
    pool: &mut ScratchPool,
    transient: &mut Vec<Box<dyn Buffer>>,
    memo_prev: Option<(TensorId, usize, usize, &'static str)>,
    mmv_memo: &mut Option<(TensorId, usize, usize, &'static str)>,
) -> Result<()> {
    // Prefill (m>1): a TILED GEMM writes ceil(m/64)*64 rows DIRECTLY into `y` (Internal
    // buffers are row-padded to 64 up front, so no temp/copy). Needs n%64==0, k%32==0.
    //  • Q4_K → mmq (dp4a int8): quantize activations once, integer matmul on the raw
    //    blocks (no per-GEMM weight dequant) — the u4 prefill default.
    //  • other native quants → coopmat `matmul_native` (in-shader dequant).
    //  • f16 (float weights are uploaded as f16) → f16 coopmat `matmul_proj`.
    // Decode (m=1) and non-tileable shapes fall through to the GEMV.
    // Small multi-row batches (m = 2..8: spec-decode verify rows, a short chat-turn
    // suffix prefill) take the multi-row GEMV first — the single-M-tile coopmat GEMM
    // launches only n/64 workgroups (underfills the GPU: measured 51-182 GB/s effective
    // weight stream vs the GEMV class's 292-651 on a 7900 XTX), and the plain GEMV
    // re-streams the weight per row. 7900 XTX, 8B Q4_K shapes: m=2 is 5.6-8.3x the GEMM
    // route, m=4 1.4-4.1x, m=8 1.7-2.6x — EXCEPT very wide n at m>=5 (gate+up n=24576:
    // 384 tiles fill the GPU and the mrow's per-thread m*32-FMA inner loop turns
    // ALU-bound on some shapes), so m=5..8 gates on `out_f <= mmv_mrow.wide_out_f_max`
    // (default 65536). Writes exactly m rows (no padded-dst dance). Formats without an mrow
    // build fall through to the GEMM; INFR_NO_MROW forces the old route (A/B).
    // The multi-row GEMV tier's decision (the row bands, and the int8 kernel's own gates — see
    // `mrow_arm`) is shared with `prefill_is_f32_only`, so the f32-only prefill gate reads the
    // same bands this routing takes.
    // The fp32 K-quant GEMVs (`gemv.kq_fma`): the decode row and the MTP verify batch are
    // dispatched HERE, from one predicate and ahead of every int8 route, so the two cannot land
    // on different numerics. The verify twin is bit-identical to the decode kernel row for row;
    // an int8 decode tier taken first for the same weight (as `mmv_mw_choice` below would, for
    // every weight of 2M elements up on a device with an int8 dot) would leave verify fp32 and
    // decode int8-quantized. The int8 bands' own gates (an accelerated dot, a weight size
    // floor, an output width cutoff) likewise say nothing about what decode took.
    if let Some(wb) = w.buffer {
        if let Some((mode, act)) = kq_warp_gemv(be_, graph, dt, m, in_f, out_f, w_off) {
            let decode = mode == KqFma::Decode;
            match act {
                crate::gemm::KqWarpAct::F32 if decode => {
                    rec.linear_kq_warp(dt, wb, w_off, xb, None, y, in_f, out_f);
                }
                crate::gemm::KqWarpAct::F32 => {
                    rec.linear_kq_warp_mrow(dt, wb, w_off, xb, y, m, in_f, out_f);
                }
                crate::gemm::KqWarpAct::ExpInt8 => {
                    let (tags, memo_tag) = if decode {
                        (Q8_TAGS_DECODE, "mmv")
                    } else {
                        (Q8_TAGS_VERIFY, "mmvr")
                    };
                    // Same x already quantized by the Linear before it? Reuse it (`mmv_memo`).
                    let q8 = quant_q8_pooled(
                        rec,
                        pool,
                        be_,
                        xb,
                        m,
                        in_f,
                        tags,
                        memo_prev == Some((*x, m, in_f, memo_tag)),
                    )?;
                    *mmv_memo = Some((*x, m, in_f, memo_tag));
                    if decode {
                        rec.linear_exp_kq_warp_i8(
                            dt,
                            wb,
                            w_off,
                            pool[&q8.qa].as_ref(),
                            pool[&q8.dact].as_ref(),
                            None,
                            y,
                            in_f,
                            out_f,
                        );
                    } else {
                        rec.linear_exp_kq_warp_mrow_i8(
                            dt,
                            wb,
                            w_off,
                            pool[&q8.qa].as_ref(),
                            pool[&q8.dact].as_ref(),
                            y,
                            m,
                            in_f,
                            out_f,
                        );
                    }
                }
            }
            return Ok(());
        }
        match kq_fma_gemv(be_, graph, dt, m, in_f, out_f, w_off) {
            Some(KqFma::Decode) => {
                rec.linear_kq_fma(dt, wb, w_off, xb, None, y, in_f, out_f);
                return Ok(());
            }
            Some(KqFma::Verify) => {
                rec.linear_kq_fma_mrow(dt, wb, w_off, xb, y, m, in_f, out_f);
                return Ok(());
            }
            None => {}
        }
    }
    match q2_warp_gemv(be_, graph, dt, m, in_f, out_f, w_off) {
        Some(Q2Warp::Decode(mode)) => {
            let nblk = in_f / 32;
            let qa = pooled(pool, be_, "mmv_qa", in_f)?;
            let dact = pooled(pool, be_, "mmv_dact", nblk * 2)?;
            let sact = pooled(pool, be_, "mmv_sact", nblk * 2)?;
            if memo_prev != Some((*x, 1, in_f, "mmv")) {
                rec.quant_q8(
                    xb,
                    pool[&qa].as_ref(),
                    pool[&dact].as_ref(),
                    pool[&sact].as_ref(),
                    1,
                    in_f,
                );
            }
            *mmv_memo = Some((*x, 1, in_f, "mmv"));
            rec.linear_mmv_q2_warp_mode_at(
                dt,
                w.addr,
                w_off,
                pool[&qa].as_ref(),
                pool[&dact].as_ref(),
                None,
                y,
                in_f,
                out_f,
                mode,
            );
            return Ok(());
        }
        Some(Q2Warp::Verify(mode)) => {
            let nblk = in_f / 32;
            let qa = pooled(pool, be_, "mmvr_qa", m * in_f)?;
            let dact = pooled(pool, be_, "mmvr_dact", m * nblk * 2)?;
            let sact = pooled(pool, be_, "mmvr_sact", m * nblk * 2)?;
            if memo_prev != Some((*x, m, in_f, "mmvr")) {
                rec.quant_q8(
                    xb,
                    pool[&qa].as_ref(),
                    pool[&dact].as_ref(),
                    pool[&sact].as_ref(),
                    m,
                    in_f,
                );
            }
            *mmv_memo = Some((*x, m, in_f, "mmvr"));
            rec.linear_mmv_q2_warp_mrow_mode_at(
                dt,
                w.addr,
                w_off,
                pool[&qa].as_ref(),
                pool[&dact].as_ref(),
                y,
                m,
                in_f,
                out_f,
                mode,
            );
            return Ok(());
        }
        None => {}
    }
    // The multi-row GEMVs index the weight in u32 and are not chunked, so a weight past the
    // addressing cap leaves this tier for the chunked per-row GEMV (`mrow_arm` declines it).
    // `gemm.float_coopmat` off sees a bf16 weight's device as one without f16 coopmat, and
    // `gemm.quant_coopmat` off does the same for every other native format, so the non-coopmat
    // tier takes them (`nc_gemm_choice`).
    let route_caps = gemm_route_caps(
        be_.caps(),
        dt,
        be_.tuning().gemm_float_coopmat,
        be_.tuning().gemm_quant_coopmat,
        true,
    );
    let nc_tier = NcTier::with_caps(be_, &route_caps);
    let mrow_tier = mrow_tier_of(nc_tier, graph, m);
    if let Some(arm) = mrow_arm(mrow_tier, graph, dt, m, in_f, out_f) {
        // Int8 dp4a multi-row GEMV: quantize the m activation rows once (`quant_q8`), then
        // integer-dot the raw weight blocks against ALL rows — the dequant mrow's
        // per-sub-block scalar byte-extract dequant is the m-batch GEMV cost on ALU-bound
        // shapes (E2B pp4@d4096: GEMV class 21.0 → 17.0us/op, pp4 366 → 383 t/s). Dtype
        // eligibility is `mrow_int8_dtype_ok(tuning, dt, graph.mtp_verify)`: an MTP-verify
        // batch (`Graph::mtp_verify`) is gated to the SAME dtype set as the m=1 decode
        // tier (`mmv_mw.decode_int8`) — int8 in both streams or in neither, never
        // split (that split IS the Q5_K token-divergence bug; `mmv_mrow_symmetric_q2k_q3k`
        // proves the two kernels agree once both are on). Ordinary prefill instead reads
        // `mmv_mrow.prefill_int8` (default `mrow_int8_prefill_dtypes`: every measured win),
        // independent of the decode set.
        // Gates (tunable via `mmv_mrow.min_m`, `mmv_mrow.min_elems`, `mmv_mrow.max_out_f`,
        // `mmv_mrow.wide_out_f_max`, `mmv_mrow.m16_wide_out_f_max`):
        //  • m >= mmv_mrow.min_m (default 2): admits every multi-row shape including m=2.
        //  • weight >= mmv_mrow.min_elems (default 0): no element-count floor by default.
        //  • out_f < mmv_mrow.max_out_f (default 65536): keeps vocab-sized lm_head projections
        //    off the int8 multi-row GEMV by default.
        //  • out_f <= mmv_mrow.wide_out_f_max (default 65536) for m = 5..=8, and
        //    out_f <= mmv_mrow.m16_wide_out_f_max (default 65536) for m = 9..=16: controls whether
        //    wide projections (such as fused gate+up) stay on multi-row GEMV or move to tiled GEMM.
        // Same INFR_NO_MMV escape as the m=1 mmv (A/B).
        if arm == MrowArm::Int8 {
            let nblk = in_f / 32;
            let qa = pooled(pool, be_, "mmvr_qa", m * in_f)?;
            let dact = pooled(pool, be_, "mmvr_dact", m * nblk * 2)?;
            let sact = pooled(pool, be_, "mmvr_sact", m * nblk * 2)?;
            // Same x already quantized by the immediately-preceding Linear(s)? Reuse it
            // (see `mmv_memo`'s doc — the take()/restore protocol guarantees nothing
            // rewrote x or the pooled qa in between).
            if memo_prev != Some((*x, m, in_f, "mmvr")) {
                rec.quant_q8(
                    xb,
                    pool[&qa].as_ref(),
                    pool[&dact].as_ref(),
                    pool[&sact].as_ref(),
                    m,
                    in_f,
                );
            }
            *mmv_memo = Some((*x, m, in_f, "mmvr"));
            rec.linear_mmv_mrow_at(
                dt,
                w.addr,
                w_off,
                pool[&qa].as_ref(),
                pool[&dact].as_ref(),
                pool[&sact].as_ref(),
                None,
                y,
                m,
                in_f,
                out_f,
            );
            return Ok(());
        }
        rec.linear_native_mrow_at(dt, w.addr, w_off, xb, y, m, in_f, out_f);
        return Ok(());
    }
    // Past the bands, on a shape the tiled tier cannot take: the same int8 kernel and activation
    // prepass over the rows in chunks (`untiled_int8_chunk`), not the per-row f32 GEMV, so a phase
    // without a cooperative matrix tier does not mix data types.
    if let Some(chunk) = untiled_int8_chunk(mrow_tier, graph, dt, m, in_f, out_f) {
        let nblk = in_f / 32;
        let qa = pooled(pool, be_, "mmvr_qa", m * in_f)?;
        let dact = pooled(pool, be_, "mmvr_dact", m * nblk * 2)?;
        let sact = pooled(pool, be_, "mmvr_sact", m * nblk * 2)?;
        if memo_prev != Some((*x, m, in_f, "mmvr")) {
            rec.quant_q8(
                xb,
                pool[&qa].as_ref(),
                pool[&dact].as_ref(),
                pool[&sact].as_ref(),
                m,
                in_f,
            );
        }
        *mmv_memo = Some((*x, m, in_f, "mmvr"));
        rec.linear_mmv_mrow_chunked_at(
            dt,
            w.addr,
            w_off,
            pool[&qa].as_ref(),
            pool[&dact].as_ref(),
            pool[&sact].as_ref(),
            y,
            m,
            chunk,
            in_f,
            out_f,
        );
        return Ok(());
    }
    let gemm_ok = m > 1 && out_f.is_multiple_of(64) && in_f.is_multiple_of(32);
    // The whole GEMM tier below (matmul_native*/matmul_proj, the coopmat tiled prefill
    // GEMM) dispatches ONLY coopmat SPIR-V — RADV still executes it on hardware without
    // the feature (silent, no fault), so gating is required, not optional (issue: coopmat
    // dispatch on a device that lacks VK_KHR_cooperative_matrix segfaults on some
    // drivers). `!caps.f16_coopmat` routes to the NON-COOPMAT GEMM tier below (`nc_mmq`/
    // `nc_fma` — real tiled GEMMs with no coopmat SPIR-V), and only past that to the
    // scalar `else` arms (`linear_native`/`linear`/`linear_f32` — the SAME scalar
    // dequant-in-shader kernels the m==1 decode GEMV already uses, generalized to
    // `rows=m`; they dispatch `rows*out_f` (or row-tiled) workgroups with no upper bound
    // on `rows`, so they are a drop-in, just without any weight-reuse-across-rows win).
    // Bit-identical to before when caps are all true.
    // ── 8x8x16 coopmat prefill GEMM tier (Intel Arc/ANV XMX; `caps.f16_coopmat_8x8()` is
    // true only when the device enumerates the 8x8x16 f16 shape AND `gemm.cm8` is on —
    // NEVER on RADV, which enumerates 16x16x16 and keeps the full tier below untouched).
    // Only `native_gemm_warp`'s `_cm8` builds exist at this shape: one fixed
    // NARROW_N+BM32 tile (BN=128, BK=64 → n%128, k%64) over the hot k-quants + Q8_0.
    // Anything it can't cover (dtype without a `_cm8` build, non-dividing shape) keeps
    // falling to the nc_mmq/nc_fma tier — the Arc default this knob A/Bs against.
    // Its kernel binds the weight as a descriptor, so a streamed slot (no buffer) never takes it.
    let cm8_ok = gemm_ok
        && w.buffer.is_some()
        && be_.caps().f16_coopmat_8x8()
        && out_f.is_multiple_of(128)
        && in_f.is_multiple_of(64)
        && crate::gemm::native_gemm_warp_cm8_build_spv(dt).is_some();
    let is_gemm = cm8_ok
        || (gemm_ok
            && route_caps.is_none()
            && be_.caps().f16_coopmat()
            && native_dense_supported(dt));
    // ── NON-COOPMAT prefill GEMM tier (never taken when `caps.f16_coopmat`, except for a bf16
    // weight with `gemm.float_coopmat` off, or a quantized one with `gemm.quant_coopmat` off —
    // zero effect on coopmat-capable defaults). The Intel Arc A770 (Mesa ANV) enumerates f16
    // coopmat only at M=8,N=8,K=16 — `caps.f16_coopmat()` is false there (see init.rs) — but HAS
    // packed int8 dot, and prefill GEMMs previously fell all the way to the per-row scalar GEMVs
    // (the field-measured 10-30x prefill gap; decode was already at parity).
    // This tier remains the Arc DEFAULT; the opt-in `cm8_ok` XMX tier above takes only
    // the Linears it covers, and only under `gemm.cm8`.
    // Three arms (`nc_gemm_choice`), same padded-dst convention as `is_gemm`:
    //  • `NcGemm::KqFma`: the tuning parameter `gemm.kq_fma` (off unless set; see its rule)
    //    and a Q4_0/Q4_K/Q6_K weight whose plan fits the device (`kq_fma_plan`) → the fp32
    //    K-quant tile (`matmul_kq_fma_at`, native_gemm_kq_fma.comp — f32 activations, no int8
    //    prepass).
    //    A shape it declines takes the arms below.
    //  • `NcGemm::Mmq` (`nc_mmq`): weight dtype in `infr_core::tensor::MOE_MMQ_DTYPES` +
    //    `caps.i8_dot` → the DENSE dp4a mmq GEMM family (`matmul_mmq_at` — the same shader
    //    code the batched MoE expert path already gates on `i8_dot` alone, base-grid
    //    build), fed by the same `quant_q8` activation prepass the coopmat tier's Q4_K-mmq
    //    arm uses.
    //  • `NcGemm::Fma` (`nc_fma`): f16/bf16/f32 weights (no integer codes to dp4a) → the
    //    shared-memory fma warptile (`matmul_fma_at`, native_gemm_fma.comp — no subgroup
    //    ops, no f16 exts; bf16 reads stay native, no f32 upconvert).
    // All read the weight by 64-bit address, so a streamed weight takes the same tier.
    // Exercisable on coopmat hardware via INFR_NO_COOPMAT=1 (init.rs's force-disable test
    // knob — drops the device feature itself, a faithful simulation). INFR_NO_MMQ_FALLBACK=1
    // disables the WHOLE tier (every arm) for A/B against the scalar floor.
    let nc = nc_gemm_choice(nc_tier, graph, dt, gemm_ok, m, in_f, out_f, w_off);
    // A `>= 2^32`-element weight (a big-vocab lm_head/embed) can only take the CHUNKED GEMV
    // (decode m=1, or the per-input-row GEMV) — the tiled coopmat/nc GEMMs below decode a
    // 64-row weight tile that can't be split into single input rows, so a breach on this
    // path (a multi-row lm_head: MTP speculative verify or all-position logits) must fail
    // loudly, never wrap. Issue #77: covered classes chunk; everything else stays loud.
    let vk = &be_.cfg().kernels.vulkan;
    let tiled = is_gemm || nc.is_some();
    if tiled
        && crate::recorder::bda_weight_breaches(dt, in_f, out_f, vk)
        && (w.buffer.is_none() || m <= MROW_BANDS[MROW16_BAND].max_m)
    {
        // The chunked per-row GEMV instead of failing: it chunks a breaching weight and has no
        // grid cap. A streamed weight takes it at any row count — the route a streamed prefill
        // ran on before it took the tiled GEMMs — and a resident one in the multi-row band,
        // whose own kernels declined the breaching weight above. A resident tiled GEMM past
        // that band stays loud.
        rec.linear_native_routed_at(dt, w.addr, w_off, xb, y, m, in_f, out_f);
        return Ok(());
    }
    if tiled && crate::recorder::bda_weight_breaches(dt, in_f, out_f, vk) {
        return Err(be(format!(
            "vulkan adapter: output-projection tiled GEMM (m={m}, in_f={in_f}, \
             out_f={out_f}, {dt:?}) reads a >= 2^32-element weight — chunked dispatch \
             covers only m=1 decode and the per-row GEMV (issue #77). This is a multi-row \
             lm_head (speculative verify / all-position logits) on a big-vocab model."
        )));
    }
    if is_gemm {
        // GEMM writes ceil(m/64)*64 rows; `with_padded_dst` writes an Internal (row-padded)
        // `dst` direct and a non-Internal dst (the lm_head `logits` Output) via a padded
        // temp + copy of the m real rows. Same dance as the nc tier.
        with_padded_dst(be_, graph, rec, dst, y, m, out_f, transient, |out| {
            // Q4_K: the 8-warp warptile coopmat GEMM (native_gemm_warp, in-shader dequant)
            // beats mmq dp4a at prefill shapes (161 vs 417µs on [512,1024]×[1024,6144] — the
            // wide tile amortizes staging; RADV can't use int8 WMMA). mmq stays for shapes NO
            // warp tile can cover — n%128≠0 (the NARROW_N tile covers n%128; gemma3-1b's
            // ne=1152 projections sat on scalar mmq at ~10 TF under the old n%256 gate).
            // `gemm.mmq` off also skips mmq for A/B.
            let warp_ok = out_f.is_multiple_of(128)
                && crate::gemm::native_gemm_warp_kernel_name(dt).is_some()
                && be_.cfg().kernels.vulkan.gemm_warp;
            // int8 cooperative-matrix (WMMA) prefill GEMM — MEASUREMENT path, Q8_0 only
            // (crates/infr-vulkan/shaders/native_gemm_i8cm_q8_0.comp). `caps.i8_coopmat` is
            // hardware detection only (see its doc); this dispatch ALSO requires
            // `gemm.i8_coopmat_q8` (default off) because int8 coopmat hung the GPU on an older Mesa
            // despite enumerating fine there too (commit ad82a77) — the toggle keeps that
            // regression class opt-in until a Mesa-version-gated default is warranted. Default
            // behavior (unset) is completely unaffected: this is a new, additive branch ahead of
            // the existing Q4_K-mmq / warp-coopmat / off-tier arms below, which are untouched.
            // fp8 (E4M3) cooperative-matrix (WMMA) prefill GEMM — Q8_0 only
            // (crates/infr-vulkan/shaders/native_gemm_f8cm_q8_0.comp). `caps.f8_coopmat` is
            // hardware enumeration only (RDNA4/Navi44 confirmed, see init.rs `coopmat_f8`);
            // this dispatch ALSO requires `gemm_f8cm.enabled = true` (default off) because — unlike
            // `i8cm_ok` below — this kernel hasn't been run/measured on real fp8-coopmat
            // hardware at all yet (this dev box has none), so the opt-in stays until an RDNA4
            // pass validates correctness. Checked AHEAD of `i8cm_ok`: both are Q8_0-only
            // measurement tiers, so when a caller opts into fp8 it takes priority. Default
            // behavior (unset) is completely unaffected — new, additive branch ahead of the
            // i8cm / Q4_K-mmq / warp-coopmat / off-tier arms below, which are untouched.
            //
            // Shape gate mirrors `warp_ok`'s f16 warptile pick: WIDE (BN=256, BK=32) needs
            // out_f%256==0 && in_f%32==0; NARROW_N (BN=128, BK=64) needs out_f%128==0 &&
            // in_f%64==0 for shapes the wide tile can't cover (n%128 not n%256 — see
            // native_gemm_f8cm_q8_0.comp's -DNARROW_N). Neither divides (e.g. out_f%128!=0, or
            // out_f%128==0 with in_f%64!=0 so narrow's BK=64 can't stage either) -> f8cm_ok is
            // false and the shape falls through to i8cm/mmq/native below, unaffected.
            let f8_wide = out_f.is_multiple_of(256) && in_f.is_multiple_of(32);
            let f8_narrow = !f8_wide && out_f.is_multiple_of(128) && in_f.is_multiple_of(64);
            let f8cm_ok = matches!(dt, infr_core::DType::Q8_0)
                && be_.caps().f8_coopmat()
                && (f8_wide || f8_narrow)
                && be_.tuning().gemm_f8cm_enabled;
            // `i8_coopmat_ready` is `caps.i8_coopmat()` AND the `gemm.i8_coopmat_q8` opt-in AND the
            // accumulator-layout known-answer probe at init having recognised this driver's layout
            // (see `VulkanBackend::verify_i8_coopmat_layout`): the kernel's in-fragment descale
            // reads accumulator elements at a mapping that is fixed per implementation, so
            // enumeration alone does not make it safe to dispatch, and the recognised layout picks
            // the build the recorder dispatches.
            let i8cm_ok = matches!(dt, infr_core::DType::Q8_0) && be_.i8_coopmat_ready();
            // NATIVE bf16 cooperative-matrix (WMMA) prefill GEMM — the `-DBF16CM` build of the
            // SAME production kernel (crates/infr-vulkan/shaders/native_gemm_warp.comp) that
            // `native_gemm_warp_bf16` (the f16-operand path below) already uses; only the
            // coopmat A/B operand type differs, so it should match that kernel's speed while
            // keeping bf16's full exponent range. `caps.bf16_coopmat` is hardware enumeration
            // only (RDNA4/Navi44 confirmed, see init.rs `coopmat_bf16`); this dispatch ALSO
            // requires `gemm_bf16cm.enabled = true` (default off) because this variant hasn't been
            // run/measured on real bf16-coopmat hardware at all yet (this dev box has none), so
            // the opt-in stays until an RDNA4 pass validates correctness. Default behavior
            // (unset) is completely unaffected: Bf16 keeps routing through the existing
            // `native_dense_supported` arm below (`native_gemm_warp_bf16`, the f16-operand
            // path), byte-identical to before this branch existed. Shape gate mirrors
            // `f8_wide`/`f8_narrow`: WIDE (BN=256, BK=32) needs out_f%256==0 && in_f%32==0;
            // NARROW_N (BN=128, BK=64) needs out_f%128==0 && in_f%64==0.
            let bf16cm_wide = out_f.is_multiple_of(256) && in_f.is_multiple_of(32);
            let bf16cm_narrow =
                !bf16cm_wide && out_f.is_multiple_of(128) && in_f.is_multiple_of(64);
            let bf16cm_ok = matches!(dt, infr_core::DType::Bf16)
                && be_.caps().bf16_coopmat()
                && (bf16cm_wide || bf16cm_narrow)
                && be_.tuning().gemm_bf16cm_enabled;
            let i8cm_kq_tile = if be_.i8cm_kq_ready() {
                i8cm_kq_choice(
                    dt,
                    m,
                    in_f,
                    out_f,
                    w_off,
                    be_.caps().compute_units,
                    be_.tuning().i8cm_kq_l_fill_per_cu,
                )
            } else {
                None
            };
            // The tiers below that bind the weight buffer run only on a resident weight.
            let bound = |ok: bool| w.buffer.filter(|_| ok);
            if let Some(wb) = bound(cm8_ok) {
                // 8x8x16 `_cm8` warptile (see the `cm8_ok` doc above). First in the chain:
                // when it's true, `caps.f16_coopmat()` is false (the shapes are mutually
                // exclusive), so every 16x16x16 branch below would mis-dispatch — none of
                // their SPIR-V exists at the device's fragment shape.
                rec.matmul_native_cm8(dt, xb, wb, w_off, out, m, in_f, out_f);
            } else if let Some(wb) = bound(f8cm_ok) {
                // E4M3's range is tiny (max normal 448) — unscaled f32 activations overflow to
                // inf/NaN on cast, which is what produced garbage output on the first RDNA4
                // run. `quant_f8_row` pre-scales activations into E4M3's range (one amax/scale
                // per row) before the coopmat GEMM, which descales the output by that same
                // per-row scale in its epilogue. Q8_0 weights are unscaled (see
                // native_gemm_f8cm_q8_0.comp doc — their post-dequant magnitude is expected to
                // already fit E4M3).
                let qa = pooled(pool, be_, "f8cm_qa", m * in_f)?;
                let srow = pooled(pool, be_, "f8cm_srow", m * 4)?;
                rec.quant_f8_row(xb, pool[&qa].as_ref(), pool[&srow].as_ref(), m, in_f);
                // INFR_F8_PREPACK=1 (requires gemm_f8cm.enabled=true too, since it only takes
                // effect inside this arm): bakes the Q8_0 block scale into an E4M3 weight
                // buffer ONCE via `repack_q8_to_f8`, then the GEMM's Bs staging reads that
                // buffer DIRECTLY — no in-shader dqblk. Isolates whether removing the
                // dequant-ALU bottleneck (the SAME cost f16 pays; fp8-dqblk measured 0.73x
                // f16 on RDNA4) lets fp8's 2x WMMA rate win. The E4M3 buffer is pooled
                // per-shape scratch (like every other tier here) and re-repacked on EVERY
                // forward call — a real deployment would cache the repack at load time, not
                // redo it per Linear; this is a per-op profiling isolation path, not the
                // proposed production shape. Unset (default): unchanged dqblk path below,
                // byte-identical to before this branch existed.
                if be_.cfg().kernels.vulkan.f8_prepack {
                    let f8_w8 = pooled(pool, be_, "f8_w8", out_f * in_f)?;
                    rec.repack_q8_to_f8(wb, w_off, pool[&f8_w8].as_ref(), out_f, in_f);
                    rec.matmul_f8cm_q8_0_prepacked(
                        pool[&qa].as_ref(),
                        pool[&srow].as_ref(),
                        pool[&f8_w8].as_ref(),
                        out,
                        m,
                        in_f,
                        out_f,
                    );
                } else {
                    let use_cm2 = crate::gemm::f8cm_coopmat2_ok(be_.caps(), be_.tuning());
                    rec.matmul_f8cm_q8_0(
                        pool[&qa].as_ref(),
                        pool[&srow].as_ref(),
                        wb,
                        w_off,
                        out,
                        m,
                        in_f,
                        out_f,
                        use_cm2,
                    );
                }
            } else if let Some(wb) = bound(i8cm_ok) {
                // "Idea 2" measurement (INFR_I8_ROW_SCALE=1, requires the int8 coopmat opt-in too):
                // whole-row (block-invariant) activation scale instead of quant_q8's
                // per-32-block scale — see native_gemm_i8cm_q8_0.comp #ifdef ROW_SCALE /
                // quant_q8_row.comp. Separate pool tag (different buffer size/layout) and a
                // separate kernel pair, so this can be measured and reverted independently of
                // the i8cm baseline path above.
                if be_.cfg().kernels.vulkan.i8_row_scale {
                    let qa = pooled(pool, be_, "i8cm_qa_row", m * in_f)?;
                    let dact_row = pooled(pool, be_, "i8cm_dact_row", m * 2)?;
                    rec.quant_q8_row(xb, pool[&qa].as_ref(), pool[&dact_row].as_ref(), m, in_f);
                    rec.matmul_i8cm_q8_0_rowscale(
                        pool[&qa].as_ref(),
                        pool[&dact_row].as_ref(),
                        wb,
                        w_off,
                        out,
                        m,
                        in_f,
                        out_f,
                    );
                } else {
                    let nblk = in_f / 32;
                    let qa = pooled(pool, be_, "mmq_qa", m * in_f)?;
                    let dact = pooled(pool, be_, "mmq_dact", m * nblk * 2)?;
                    let sact = pooled(pool, be_, "mmq_sact", m * nblk * 2)?;
                    rec.quant_q8(
                        xb,
                        pool[&qa].as_ref(),
                        pool[&dact].as_ref(),
                        pool[&sact].as_ref(),
                        m,
                        in_f,
                    );
                    rec.matmul_i8cm_q8_0(
                        pool[&qa].as_ref(),
                        pool[&dact].as_ref(),
                        wb,
                        w_off,
                        out,
                        m,
                        in_f,
                        out_f,
                    );
                }
            } else if let Some(wb) = bound(bf16cm_ok) {
                rec.matmul_bf16cm(xb, wb, w_off, out, m, in_f, out_f);
            } else if let Some(tile) = i8cm_kq_tile {
                // int8 cooperative-matrix K-quant GEMM (see `i8cm_kq_choice`): quantize
                // the activations to int8 per 32-block once, then integer WMMA on the
                // raw weight blocks.
                let nblk = in_f / 32;
                let qa = pooled(pool, be_, "mmq_qa", m * in_f)?;
                let dact = pooled(pool, be_, "mmq_dact", m * nblk * 2)?;
                let sact = pooled(pool, be_, "mmq_sact", m * nblk * 2)?;
                if memo_prev != Some((*x, m, in_f, "mmq")) {
                    be_.note_i8cm_kq(crate::I8cmKqEvent::QuantPass);
                    rec.quant_q8(
                        xb,
                        pool[&qa].as_ref(),
                        pool[&dact].as_ref(),
                        pool[&sact].as_ref(),
                        m,
                        in_f,
                    );
                }
                *mmv_memo = Some((*x, m, in_f, "mmq"));
                rec.matmul_i8cm_kq(
                    dt,
                    tile,
                    pool[&qa].as_ref(),
                    pool[&dact].as_ref(),
                    pool[&sact].as_ref(),
                    w.addr,
                    w_off,
                    out,
                    m,
                    in_f,
                    out_f,
                );
            } else if matches!(dt, infr_core::DType::Q4K)
                && !warp_ok
                && be_.caps().i8_dot
                && be_.tuning().gemm_mmq
            {
                // mmq (dp4a int8): quantize activations once, integer matmul on raw blocks.
                // Scratch is pooled — every same-shape Linear in the graph reuses one set.
                // Sized to whole 64-row tiles: the mmq shaders stage every row of the last
                // tile, and only the `m` real rows are quantized.
                let nblk = in_f / 32;
                let mpad = m.div_ceil(64) * 64;
                let qa = pooled(pool, be_, "mmq_qa", mpad * in_f)?;
                let dact = pooled(pool, be_, "mmq_dact", mpad * nblk * 2)?;
                let sact = pooled(pool, be_, "mmq_sact", mpad * nblk * 2)?;
                rec.quant_q8(
                    xb,
                    pool[&qa].as_ref(),
                    pool[&dact].as_ref(),
                    pool[&sact].as_ref(),
                    m,
                    in_f,
                );
                // A streamed slot reads through the arena-addressed build of the same shader.
                match w.buffer {
                    Some(wb) => rec.matmul_mmq_q4k(
                        pool[&qa].as_ref(),
                        pool[&dact].as_ref(),
                        pool[&sact].as_ref(),
                        wb,
                        w_off,
                        out,
                        m,
                        in_f,
                        out_f,
                    ),
                    None => rec.matmul_mmq_at(
                        dt,
                        pool[&qa].as_ref(),
                        pool[&dact].as_ref(),
                        pool[&sact].as_ref(),
                        w.addr,
                        w_off,
                        out,
                        m,
                        in_f,
                        out_f,
                    ),
                }
            } else {
                // A_GLOBAL f16-A cast / narrow-n split-K / direct tile (`native_warp_gemm`),
                // reading the weight by address. Occupancy note: dropping the As stage shrinks
                // LDS to Bs-only → ~1.5x on the 8B prefill shapes (o proj 29→44 TF). Pool pad
                // rows may hold stale garbage; GEMM rows are independent, and dst pad rows are
                // never read.
                native_warp_gemm(be_, dt, w.addr, w_off, xb, out, m, in_f, out_f, rec, pool)?;
            }
            Ok(())
        })?;
    } else if let Some(kind) = nc {
        // Non-coopmat prefill GEMM tier (see the NON-COOPMAT doc above), reading the weight by
        // address.
        nc_prefill_gemm(
            be_, graph, kind, dt, w.addr, w_off, x, xb, y, dst, m, in_f, out_f, rec, pool,
            transient, memo_prev, mmv_memo,
        )?;
    } else if native_dense_supported(dt) {
        // Decode (m=1) on int-dot-capable K-quants → mmv (see the fused-add branch above).
        // The int8 decode GEMV goes first where `mmv_mw_choice` offers it; otherwise the
        // scalar GEMV (default) or the old mmv (INFR_MMV_DECODE=1).
        // A `>= 2^32`-element lm_head is chunk-covered on the native dequant GEMV
        // (`linear_native`, the `else` below) but NOT on this multi-warp int8 dp4a mmv
        // route — route a breaching weight to the chunked path rather than wrap its u32
        // index (issue #77). Which weights breach depends on the chunk caps
        // (`bda_chunk_caps`): at the default caps only lm_head/embed do, a lowered cap
        // can make any dense weight breach.
        let mw = m == 1
            && !crate::recorder::bda_weight_breaches(dt, in_f, out_f, &be_.cfg().kernels.vulkan)
            && !moe_decode_float(be_, graph)
            && mmv_mw_choice(
                be_.caps(),
                &be_.cfg().kernels.vulkan,
                be_.tuning(),
                dt,
                in_f,
                out_f,
                false,
            );
        if mw {
            // FUSE_QUANT opt-in (`mmv_mw.fuse_quant`): inline activation quantization, skip
            // the separate quant_q8 dispatch. Only some dtypes have that build.
            if be_.tuning().mmv_mw_fuse_quant
                && crate::recorder::mmv_mrow_fuseq_variant(
                    &be_.cfg().kernels.vulkan,
                    dt,
                    in_f,
                    false,
                    crate::recorder::MmvO4::of(be_.tuning()),
                )
                .is_some()
            {
                rec.linear_mmv_mrow_fuseq_at(dt, w.addr, w_off, xb, None, y, 1, in_f, out_f);
                return Ok(());
            }
            let nblk = in_f / 32;
            let qa = pooled(pool, be_, "mmv_qa", in_f)?;
            let dact = pooled(pool, be_, "mmv_dact", nblk * 2)?;
            let sact = pooled(pool, be_, "mmv_sact", nblk * 2)?;
            if memo_prev != Some((*x, 1, in_f, "mmv")) {
                rec.quant_q8(
                    xb,
                    pool[&qa].as_ref(),
                    pool[&dact].as_ref(),
                    pool[&sact].as_ref(),
                    1,
                    in_f,
                );
            }
            *mmv_memo = Some((*x, 1, in_f, "mmv"));
            // Same kernel/reduction as the m>=3 verify tier, dispatched at rows=1 — see the
            // fused-add branch above and `mmv_mw_choice`'s doc.
            rec.linear_mmv_mrow_at(
                dt,
                w.addr,
                w_off,
                pool[&qa].as_ref(),
                pool[&dact].as_ref(),
                pool[&sact].as_ref(),
                None,
                y,
                1,
                in_f,
                out_f,
            );
        } else if m == 1
            && mmv_decode_enabled(&be_.cfg().kernels.vulkan)
            && be_.tuning().mmv_decode_enabled
            && be_.caps().i8_dot
            && in_f.is_multiple_of(32)
            && in_f * out_f >= MMV_MIN_ELEMS
            && crate::gemm::native_mmv_kernel_name(dt, false).is_some()
            // A `>= 2^32`-element lm_head is chunk-covered on the native dequant GEMV
            // (`linear_native`, below) but NOT on this int8 dp4a mmv tier — route a
            // breaching weight to the chunked path rather than wrap its u32 index (issue
            // #77). Which weights breach depends on the chunk caps (`bda_chunk_caps`): at the
            // default caps only lm_head/embed do, a lowered cap can make any dense weight breach.
            && !crate::recorder::bda_weight_breaches(dt, in_f, out_f, &be_.cfg().kernels.vulkan)
        {
            let nblk = in_f / 32;
            let qa = pooled(pool, be_, "mmv_qa", in_f)?;
            let dact = pooled(pool, be_, "mmv_dact", nblk * 2)?;
            let sact = pooled(pool, be_, "mmv_sact", nblk * 2)?;
            rec.quant_q8(
                xb,
                pool[&qa].as_ref(),
                pool[&dact].as_ref(),
                pool[&sact].as_ref(),
                1,
                in_f,
            );
            rec.linear_mmv_at(
                dt,
                w.addr,
                w_off,
                pool[&qa].as_ref(),
                pool[&dact].as_ref(),
                pool[&sact].as_ref(),
                y,
                in_f,
                out_f,
            );
        } else {
            rec.linear_native_routed_at(dt, w.addr, w_off, xb, y, m, in_f, out_f);
        }
    } else {
        // F16/F32 returned through `float_linear` above; nothing else has a Linear kernel.
        return Err(be(format!(
            "vulkan adapter: no Linear kernel reads a {dt:?} weight"
        )));
    }
    Ok(())
}

/// Record one tiled non-coopmat prefill GEMM (`kind`: dp4a mmq, fma warptile or fp32 K-quant
/// tile) reading the weight at the 64-bit address
/// `w_addr` (a resident weight's BDA, or a streamed slot's arena base) plus element offset `w_off`.
/// Same padded-dst dance as every tiled tier (`with_padded_dst`): the GEMM writes ceil(m/64)*64
/// rows. The caller has already checked the grid and `bda_weight_breaches` (refusing the op on the
/// resident path, keeping the GEMV on the streamed one). The dp4a arm quantizes `x` into the
/// pooled `mmq_*` scratch unless `memo_prev` says that scratch already holds it (the
/// `mmv_memo` protocol of `lower_op`), and records that it does.
#[allow(clippy::too_many_arguments)]
fn nc_prefill_gemm(
    be_: &VulkanBackend,
    graph: &Graph,
    kind: NcGemm,
    dt: infr_core::DType,
    w_addr: u64,
    w_off: usize,
    x: &TensorId,
    xb: &dyn Buffer,
    y: &dyn Buffer,
    dst: &TensorId,
    m: usize,
    in_f: usize,
    out_f: usize,
    rec: &Recorder<'_>,
    pool: &mut ScratchPool,
    transient: &mut Vec<Box<dyn Buffer>>,
    memo_prev: Option<(TensorId, usize, usize, &'static str)>,
    mmv_memo: &mut Option<(TensorId, usize, usize, &'static str)>,
) -> Result<()> {
    with_padded_dst(be_, graph, rec, dst, y, m, out_f, transient, |out| {
        match kind {
            NcGemm::Mmq => {
                // Same pooled scratch tags/sizes as the coopmat tier's Q4_K-mmq arm — one shape's
                // scratch serves both, and only one of them runs per Linear.
                let nblk = in_f / 32;
                let mpad = m.div_ceil(64) * 64;
                let qa = pooled(pool, be_, "mmq_qa", mpad * in_f)?;
                let dact = pooled(pool, be_, "mmq_dact", mpad * nblk * 2)?;
                let sact = pooled(pool, be_, "mmq_sact", mpad * nblk * 2)?;
                // Two-code activations (tuning parameter `gemm.mmq_lo`, quant_q8.comp's `-DLO`):
                // the second code and its sum in scratch of their own. A dtype with a `-DACT_LO`
                // build that fits this device reads both codes in one dispatch; the others run
                // their plain GEMM once per code, the second pass on the first code's scale, and
                // add its output scaled down to the second code's step.
                // A format whose GEMM reads the block sum needs a fused build (the plain GEMM
                // cannot take the second code's sum on its scale): every such format has one.
                let kq = dp4a_kq_ok(be_.tuning(), dt, m, in_f, out_f, w_off);
                let kq_lo = kq
                    && crate::gemm::native_gemm_dp4a_kq_lo_spv(dt).is_some()
                    && crate::gemm::dp4a_kq_lo_shared_bytes(dt)
                        <= be_.caps().max_shared_memory_bytes as usize;
                let mmq_lo = crate::gemm::native_gemm_mmq_lo_spv(dt).is_some();
                let lo = be_.tuning().gemm_mmq_lo(dt)
                    && (kq_lo || mmq_lo || !infr_core::tensor::moe_mmq_needs_sact(dt));
                // The dp4a GEMM's two-code build where it fits, else the wide or 64x64 mmq tile.
                let kq = if lo && !kq_lo && mmq_lo { false } else { kq };
                let wide = !kq
                    && mmq_wide_ok(
                        be_.tuning(),
                        be_.caps().max_shared_memory_bytes as usize,
                        dt,
                        lo,
                        m,
                        in_f,
                        out_f,
                        w_off,
                    );
                let fused = lo
                    && if kq {
                        kq_lo
                    } else if wide {
                        true
                    } else {
                        mmq_lo
                    };
                let lo_bufs = if lo {
                    Some((
                        pooled(pool, be_, "mmq_qlo", mpad * in_f)?,
                        pooled(pool, be_, "mmq_slo", mpad * nblk * 4)?,
                    ))
                } else {
                    None
                };
                // Only the two-pass arm needs a second output, so only it pools one.
                let lo_out = if lo && !fused {
                    Some(pooled(pool, be_, "mmq_lo_out", mpad * out_f * 4)?)
                } else {
                    None
                };
                // Its own memo tag: these buffers are sized to whole 64-row tiles, so they are
                // the int8 coopmat arm's (`"mmq"`) only when m happens to be a multiple of 64.
                // The two-code quantizer rounds its first code differently, so it has a tag too.
                let tag = if lo { "mmq_nc_lo" } else { "mmq_nc" };
                if memo_prev != Some((*x, m, in_f, tag)) {
                    match &lo_bufs {
                        Some((qlo, slo)) => rec.quant_q8_lo(
                            xb,
                            pool[&qa].as_ref(),
                            pool[&dact].as_ref(),
                            pool[&sact].as_ref(),
                            pool[qlo].as_ref(),
                            pool[slo].as_ref(),
                            m,
                            in_f,
                        ),
                        None => rec.quant_q8(
                            xb,
                            pool[&qa].as_ref(),
                            pool[&dact].as_ref(),
                            pool[&sact].as_ref(),
                            m,
                            in_f,
                        ),
                    }
                }
                *mmv_memo = Some((*x, m, in_f, tag));
                let (q, d, s) = (
                    pool[&qa].as_ref(),
                    pool[&dact].as_ref(),
                    pool[&sact].as_ref(),
                );
                if let (true, Some((qlo, slo))) = (fused, &lo_bufs) {
                    let (ql, sl) = (pool[qlo].as_ref(), pool[slo].as_ref());
                    if kq {
                        rec.matmul_dp4a_kq_lo(
                            dt,
                            [q, d, s],
                            [ql, sl],
                            w_addr,
                            w_off,
                            out,
                            m,
                            in_f,
                            out_f,
                        );
                    } else if wide {
                        rec.matmul_mmq_wide_lo_at(
                            dt,
                            be_.tuning().gemm_mmq_wide,
                            [q, d, s, ql, sl],
                            w_addr,
                            w_off,
                            out,
                            m,
                            in_f,
                            out_f,
                        );
                    } else {
                        rec.matmul_mmq_lo_at(
                            dt,
                            [q, d, s, ql, sl],
                            w_addr,
                            w_off,
                            out,
                            m,
                            in_f,
                            out_f,
                        );
                    }
                    return Ok(());
                }
                // Each pass reads codes the two-code quantizer wrote where `lo`, so it declares
                // that quantizer: a plain declaration there is a dispatch inconsistent with its
                // inputs in the precision report. Only the 64x64 `mmq` tile runs two-pass: the
                // wide tile is fused whenever `lo`, and every format with a dp4a K-quant GEMM has
                // an `mmq` `_lo` build, which takes it off the dp4a arm above.
                debug_assert!(
                    !lo || !(kq || wide),
                    "the two-pass arm is the 64x64 mmq tile"
                );
                let quant = if lo {
                    crate::precision::Q8_TWO_CODE
                } else {
                    crate::precision::Q8_PLAIN
                };
                let gemm = |q: &dyn Buffer, d: &dyn Buffer, s: &dyn Buffer, o: &dyn Buffer| {
                    if kq {
                        rec.matmul_dp4a_kq(dt, q, d, s, w_addr, w_off, o, m, in_f, out_f);
                    } else if wide {
                        rec.matmul_mmq_wide_at(
                            dt,
                            be_.tuning().gemm_mmq_wide,
                            q,
                            d,
                            s,
                            w_addr,
                            w_off,
                            o,
                            m,
                            in_f,
                            out_f,
                        );
                    } else {
                        rec.matmul_mmq_quant_at(
                            dt, quant, q, d, s, w_addr, w_off, o, m, in_f, out_f,
                        );
                    }
                };
                gemm(q, d, s, out);
                if let (Some((qlo, slo)), Some(lo_out)) = (&lo_bufs, &lo_out) {
                    let lo_out = pool[lo_out].as_ref();
                    gemm(pool[qlo].as_ref(), d, pool[slo].as_ref(), lo_out);
                    // The tiled GEMMs write whole 64-row tiles; only the m real rows are added.
                    rec.add_scaled(
                        lo_out,
                        out,
                        1.0 / crate::recorder::QUANT_Q8_LO_DIV,
                        m * out_f,
                    );
                }
            }
            NcGemm::Fma => rec.matmul_fma_at(dt, xb, w_addr, w_off, out, m, in_f, out_f),
            NcGemm::KqFma { bn, splits } => {
                if splits > 1 {
                    let mpad = m.div_ceil(64) * 64;
                    let pk = pooled(pool, be_, "kq_splitk_part", splits * mpad * out_f * 4)?;
                    rec.matmul_kq_fma_splitk_at(
                        dt,
                        bn,
                        xb,
                        w_addr,
                        w_off,
                        pool[&pk].as_ref(),
                        out,
                        m,
                        in_f,
                        out_f,
                        splits,
                    );
                } else {
                    rec.matmul_kq_fma_at(dt, bn, xb, w_addr, w_off, out, m, in_f, out_f);
                }
            }
        }
        Ok(())
    })
}

/// Tile width and k-slice count of the fp32 K-quant prefill GEMM (`native_gemm_kq_fma.comp`) for
/// an `[m, in_f] x [out_f, in_f]ᵀ` product on a device with `cu` compute units, `shared` bytes of
/// `maxComputeSharedMemorySize` and `max_x` of `maxComputeWorkGroupCount[0]`, or `None` when no
/// build fits that device: no tile's shared memory fits, or the grid is wider than `max_x` even at
/// one k slice (the kernel recovers its tile from `gl_WorkGroupID.x` alone, so its grid cannot be
/// split; k slices past the limit are dropped first). The wide tile is taken only when its shared
/// memory fits and it still gives every compute unit `fill.wide_per_cu` workgroups.
pub(super) fn kq_fma_plan(
    m: usize,
    in_f: usize,
    out_f: usize,
    cu: usize,
    shared: u32,
    max_x: u32,
    fill: KqFmaFill,
) -> Option<(usize, usize)> {
    use crate::gemm::{native_gemm_kq_fma_shared_bytes as shared_bytes, KQ_FMA_BM, KQ_FMA_BN};
    let [narrow, wide] = KQ_FMA_BN;
    let bn = if shared_bytes(wide) <= shared
        && out_f.is_multiple_of(wide)
        && m.div_ceil(KQ_FMA_BM) * (out_f / wide) >= cu * fill.wide_per_cu
    {
        wide
    } else if shared_bytes(narrow) <= shared {
        narrow
    } else {
        return None;
    };
    // Fewer k slices before none: halving keeps every slice K-block aligned.
    let mut splits = kq_fma_split_plan(m, in_f, out_f, bn, cu, fill.split_per_cu);
    while splits > 1 && crate::recorder::kq_fma_grid_x(m, out_f, bn, splits, max_x).is_err() {
        splits /= 2;
    }
    crate::recorder::kq_fma_grid_x(m, out_f, bn, splits, max_x).ok()?;
    Some((bn, splits))
}

/// The most k slices [`kq_fma_split_plan`] gives the fp32 K-quant prefill GEMM.
const KQ_FMA_MAX_SPLITS: usize = 8;

/// Split-K count for the fp32 K-quant prefill GEMM (`native_gemm_kq_fma.comp`): enough k slices
/// (at most [`KQ_FMA_MAX_SPLITS`]) to give each of the device's compute units `per_cu` workgroups
/// at the chosen tile, subject to `in_f % (256 * splits) == 0` so every slice stays K-block
/// aligned. A `per_cu` of 0 always gives one slice.
pub(super) fn kq_fma_split_plan(
    m: usize,
    in_f: usize,
    out_f: usize,
    bn: usize,
    cu: usize,
    per_cu: usize,
) -> usize {
    let grid = (m.div_ceil(crate::gemm::KQ_FMA_BM) * (out_f / bn).max(1)).max(1);
    let mut splits = (cu * per_cu)
        .div_ceil(grid)
        .next_power_of_two()
        .clamp(1, KQ_FMA_MAX_SPLITS);
    while splits > 1 && !in_f.is_multiple_of(256 * splits) {
        splits /= 2;
    }
    splits
}

/// Does the non-coopmat tier's dp4a GEMM for `(dt, m, in_f, out_f, w_off)` take the K-quant
/// register-blocked kernel (`native_gemm_dp4a_kq.comp`) rather than the per-dtype
/// `native_gemm_mmq_*` tile? Only where the tuning parameter `gemm.dp4a_kq` is on. Its shape
/// contract is whole superblocks along k, whole tiles along n, and a 1-D grid inside the
/// guaranteed `maxComputeWorkGroupCount[0]`; at or below `gemm.dp4a_kq_min_rows` (default 64)
/// the smaller mmq tile wastes less.
pub(super) fn dp4a_kq_ok(
    t: &crate::tuning::Tuning,
    dt: infr_core::DType,
    m: usize,
    in_f: usize,
    out_f: usize,
    w_off: usize,
) -> bool {
    let tile = crate::gemm::DP4A_KQ_TILE;
    t.gemm_dp4a_kq
        && m > t.gemm_dp4a_kq_min_rows
        && crate::gemm::native_gemm_dp4a_kq_spv(dt).is_some()
        && in_f.is_multiple_of(256)
        && w_off.is_multiple_of(256)
        && (in_f / 32).is_multiple_of(tile.k_blocks)
        && out_f.is_multiple_of(tile.rows)
        && m.div_ceil(tile.tokens) * (out_f / tile.rows) <= Recorder::MAX_GROUP_COUNT_X as usize
}

/// Does the non-coopmat tier's dp4a GEMM take the wide, low-register `native_gemm_mmq_wide` tile
/// (`gemm.mmq_wide`)? Requires `gemm.mmq_wide != off`, `m >= gemm.mmq_wide_min_m`, `in_f` aligned
/// to 128 (`PQ2_0`) or 64 (all other formats), `out_f % bn == 0`, `w_off` aligned to 256
/// (`Q4_K`/`Q6_K`), 128 (`PQ2_0`), 64 (`Q2_0`), or 32 (`Q5_0`/`Q8_0`), a compiled build for
/// `(dt, tile, lo)`, and shared memory within the device's `max_shared_bytes`.
#[allow(clippy::too_many_arguments)]
pub(super) fn mmq_wide_ok(
    t: &crate::tuning::Tuning,
    max_shared_bytes: usize,
    dt: infr_core::DType,
    lo: bool,
    m: usize,
    in_f: usize,
    out_f: usize,
    w_off: usize,
) -> bool {
    let Some(bn) = t.gemm_mmq_wide.bn() else {
        return false;
    };
    let w_align = match dt {
        infr_core::DType::Q4K | infr_core::DType::Q6K => 256,
        infr_core::DType::Pq2_0 => 128,
        infr_core::DType::Q2_0 => 64,
        _ => 32,
    };
    let k_align = if dt == infr_core::DType::Pq2_0 {
        128
    } else {
        64
    };
    m >= t.gemm_mmq_wide_min_m
        && in_f != 0
        && out_f != 0
        && in_f.is_multiple_of(k_align)
        && out_f.is_multiple_of(bn)
        && w_off.is_multiple_of(w_align)
        && crate::gemm::native_gemm_mmq_wide_spv(dt, t.gemm_mmq_wide, lo).is_some()
        && crate::gemm::mmq_wide_shared_bytes(dt, t.gemm_mmq_wide, lo) <= max_shared_bytes
}

/// `Op::Linear` on an F16 or F32 weight whose bytes start at `w_addr`: a resident weight's own
/// BDA address, or the arena slot a dense-streaming pool staged it into. Both callers go through
/// here, so a streamed float weight runs exactly the kernels its resident twin would, in the same
/// routing. Every kernel here takes its weight's base as a 64-bit address — which is why the slot
/// address is all a streamed weight needs — and the split-K warptile and the fma GEMM also take
/// an element offset (`w_off`) on top of it; the GEMVs and `gemm_proj` take none.
///
/// Routing, in order:
///  • f16 prefill on a coopmat device with `gemm.float_coopmat` on (`m > 1`, `out_f % 64`,
///    `in_f % 32`): the narrow-grid split-K warptile where `split_k_plan` asks for it (the
///    DiffusionGemma SC soft-embedding, m=256, k=262144, n=2816: 58 ms/step on the BN=64
///    `gemm_proj` tile at ~6.5 TFLOPS against llama.cpp's 14.1 ms; the F16 decode is exact, see
///    native_decode.glsl FMT_F16), else the coopmat `matmul_proj`.
///  • any float prefill without coopmat, or with `gemm.float_coopmat` off: the non-coopmat fma
///    warptile (`nc_gemm_choice`).
///  • everything else: the f32 GEMV (`linear_f32r` family) or the f16 GEMV (`linear_f16`, or
///    `linear_f16_noext` on a device without `shaderFloat16`).
///
/// `w_off` (`Op::Linear::w_off`, a row-aligned slice): F32 shifts the base address (DeepSeek V4's
/// grouped output projection, `w_off = g * o_lora_rank * in_f`, is the caller; the synthetic V4
/// fixture's f32 `wo_a` is what the CPU-vs-Vulkan parity test runs). F16 is refused rather than
/// approximated: nothing in the tree produces an f16 `w_off`. `linear_f16` and `gemm_proj` have no
/// offset field, so it would be a shifted base address, and `gemm_proj` and `linear_f16_noext`
/// read the weight as u32 words (4-byte `buffer_reference_align`), which an odd-element shift
/// breaks — an alignment rule every route would have to carry, with nothing to test it.
#[allow(clippy::too_many_arguments)]
pub(super) fn float_linear(
    be_: &VulkanBackend,
    graph: &Graph,
    dt: infr_core::DType,
    w_addr: u64,
    w_off: usize,
    x: &TensorId,
    xb: &dyn Buffer,
    y: &dyn Buffer,
    dst: &TensorId,
    m: usize,
    in_f: usize,
    out_f: usize,
    rec: &Recorder<'_>,
    pool: &mut ScratchPool,
    transient: &mut Vec<Box<dyn Buffer>>,
    memo_prev: Option<(TensorId, usize, usize, &'static str)>,
    mmv_memo: &mut Option<(TensorId, usize, usize, &'static str)>,
    coopmat: bool,
) -> Result<()> {
    let is_f16 = match dt {
        infr_core::DType::F16 => true,
        infr_core::DType::F32 => false,
        _ => {
            return Err(be(format!(
                "vulkan adapter: float Linear dispatch reached with a {dt:?} weight"
            )))
        }
    };
    if w_off != 0 && is_f16 {
        return Err(be(format!(
            "vulkan adapter: Linear w_off on a {dt:?} weight — the f16 Linear routes take no \
             weight offset (see `float_linear`)"
        )));
    }
    let gemm_ok = m > 1 && out_f.is_multiple_of(64) && in_f.is_multiple_of(32);
    // Only f16 has a coopmat GEMM (`gemm_proj` stages the weight as f16 for the matrix cores);
    // an f32 prefill on a coopmat device keeps the row-tiled f32 GEMV.
    //
    // A caller that turned the coopmat tier off, or `gemm.float_coopmat` off for an f16 weight,
    // sees the device as one without it, so the non-coopmat tier (the f32-activation fma GEMM for
    // f16) takes the rows.
    let route_caps = gemm_route_caps(
        be_.caps(),
        dt,
        be_.tuning().gemm_float_coopmat,
        be_.tuning().gemm_quant_coopmat,
        coopmat,
    );
    let is_gemm = is_f16 && gemm_ok && route_caps.is_none() && be_.caps().f16_coopmat();
    let nc = nc_gemm_choice(
        NcTier::with_caps(be_, &route_caps),
        graph,
        dt,
        gemm_ok,
        m,
        in_f,
        out_f,
        w_off,
    );
    // The tiled GEMMs decode a 64-row weight tile that cannot be split into single input rows, so a
    // `>= 2^32`-element weight fails loudly there rather than wrap (issue #77).
    if (is_gemm || nc.is_some())
        && crate::recorder::bda_weight_breaches(dt, in_f, out_f, &be_.cfg().kernels.vulkan)
    {
        return Err(be(format!(
            "vulkan adapter: output-projection tiled GEMM (m={m}, in_f={in_f}, out_f={out_f}, \
             {dt:?}) reads a >= 2^32-element weight — chunked dispatch covers only m=1 decode and \
             the per-row GEMV (issue #77). This is a multi-row lm_head (speculative verify / \
             all-position logits) on a big-vocab model."
        )));
    }
    if is_gemm {
        // Same padded-dst dance as every other tiled GEMM (`with_padded_dst`).
        with_padded_dst(be_, graph, rec, dst, y, m, out_f, transient, |out| {
            let splits = be_.split_k_splits(m, in_f, out_f);
            if splits > 1
                && in_f.is_multiple_of(64)
                && crate::gemm::native_gemm_warp_sk_kernel_name(dt).is_some()
                && be_.cfg().kernels.vulkan.gemm_warp
            {
                let mpad = m.div_ceil(64) * 64;
                let pk = pooled(pool, be_, "splitk_part", splits * mpad * out_f * 4)?;
                rec.matmul_native_splitk(
                    dt,
                    xb,
                    w_addr,
                    w_off,
                    pool[&pk].as_ref(),
                    out,
                    m,
                    in_f,
                    out_f,
                    splits,
                    false,
                );
            } else {
                rec.matmul_proj_at(xb, w_addr, out, m, in_f, out_f);
            }
            Ok(())
        })
    } else if let Some(kind) = nc {
        nc_prefill_gemm(
            be_, graph, kind, dt, w_addr, w_off, x, xb, y, dst, m, in_f, out_f, rec, pool,
            transient, memo_prev, mmv_memo,
        )
    } else if !is_f16 {
        // Full-precision projection weight (gemma4 E2B per-layer inp_gate/proj, DeepSeek V4's
        // grouped output projection, an all-f32 checkpoint): the f16 GEMV would read the f32 bytes
        // as f16 garbage.
        //
        // A `w_off` is a row-aligned slice of the weight (`w_off % in_f == 0`, `Op::Linear::w_off`'s
        // contract) expressed as a shifted base ADDRESS, because `linear_f32r.comp` has no offset
        // field. Alignment: the vec4 variant declares a 16-byte-aligned buffer_reference and is only
        // chosen when `in_f % 4 == 0`, and `w_off` is a whole multiple of `in_f`, so `w_off * 4`
        // bytes is a multiple of 16 exactly when that variant can run. The scalar variants need 4,
        // which any f32 element offset satisfies. Asserted rather than assumed — a violation would
        // read misaligned and is not otherwise detectable.
        if !w_off.is_multiple_of(in_f) {
            return Err(be(format!(
                "vulkan adapter: Linear w_off {w_off} is not a whole multiple of in_f {in_f} — the \
                 f32 GEMV addresses a row-aligned weight slice"
            )));
        }
        rec.linear_f32_at(w_addr + (w_off * 4) as u64, xb, y, m, in_f, out_f);
        Ok(())
    } else if be_.caps().f16 {
        rec.linear_at(w_addr, xb, y, m, in_f, out_f);
        Ok(())
    } else {
        // No shaderFloat16 (implies no coopmat too — f16 is a coopmat prerequisite):
        // linear_f16.comp's `float16_t` read needs the Float16 SPIR-V capability the device lacks.
        // linear_f16_noext.comp is the same dispatch shape reading the f16 weight as packed u32
        // words and unpacking via the CORE `unpackHalf2x16` builtin instead — correctness-first,
        // not perf-tuned (no row-tiling).
        rec.linear_f16_noext_at(w_addr, xb, y, m, in_f, out_f);
        Ok(())
    }
}
