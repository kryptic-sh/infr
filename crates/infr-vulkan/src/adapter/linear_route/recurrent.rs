//! Which DeltaNet kernels an `Op::DeltaNet` takes.

/// The DeltaNet kernels an `Op::DeltaNet` of `rows` rows takes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::adapter) enum DeltaNetRoute {
    /// `deltanet_seq` with its norm and gates passes (`Recorder::deltanet_seq_split`).
    Seq,
    /// `deltanet_chunked_split`: the chunked delta rule with its coopmat prep pass split out.
    ChunkedSplit,
    /// The monolithic `deltanet_chunked` (or its strided build).
    Chunked,
    /// The single-token recurrence (`deltanet`, or `deltanet_strided` for a strided source).
    Serial,
}

/// [`DeltaNetRoute`] for `rows` rows at `head_k`/`head_v` under `deltanet.prefill_mode`: one row
/// always takes the recurrence, and each mode falls down the list (seq, chunked split, chunked)
/// past a kernel that cannot serve the shape — `deltanet_seq` needs `head_k == 128` and `head_v`
/// a multiple of its column block, the split prep pass f16 cooperative matrices. Every route has
/// a strided build, so `Op::DeltaNet::src_stride` does not change the route.
pub(in crate::adapter) fn deltanet_route(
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

/// The KDA kernels an `Op::Kda` of `rows` rows takes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::adapter) enum KdaRoute {
    /// `kda_seq` with `deltanet_norm` (`qscale = 1.0`) and `kda_gates_seq` (`Recorder::kda_seq_split`).
    Seq,
    /// The sub-32 KB chunked kernel (`kda_chunked`, or `kda_chunked_strided`).
    Chunked,
    /// Single-token register decode (`kda_decode`) or the general serial recurrence (`kda`).
    Serial,
}

/// [`KdaRoute`] for `rows` rows at `head_k`/`head_v` under `deltanet.prefill_mode`.
pub(in crate::adapter) fn kda_route(
    mode: crate::tuning::DeltaNetPrefill,
    rows: usize,
    head_k: usize,
    head_v: usize,
) -> KdaRoute {
    use crate::tuning::DeltaNetPrefill as Mode;
    if rows < 2 || mode == Mode::Serial {
        KdaRoute::Serial
    } else if mode == Mode::Seq
        && head_k == 128
        && head_v.is_multiple_of(crate::recorder::DN_SEQ_NCOL)
    {
        KdaRoute::Seq
    } else {
        KdaRoute::Chunked
    }
}
