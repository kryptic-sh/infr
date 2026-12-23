//! The buffers of a tensor-parallel world: one per rank, and how a byte count shards.

use super::*;

/// Device role of a tensor-parallel weight, attached by the TP binder (`tensor_parallel_binder`) so
/// the lowering knows, per weight, how the projection that reads it is sharded.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TpRole {
    /// Column-parallel: each rank owns a contiguous slice of the projection's OUTPUT rows
    /// (`out_f/W`). q/k/v/gate/up. The projection's output activation becomes SHARDED.
    Column,
    /// Row-parallel: each rank owns a slice of the projection's INPUT columns (`in_f/W`), consuming
    /// a sharded input and producing a PARTIAL full-width sum. attn_output / ffn_down. Followed by
    /// an all-reduce.
    Row,
    /// Replicated: the full tensor lives on every rank, identical (norms, biases, embeddings, the
    /// LM head). A projection reading it is replicated (Rep in → Rep out).
    Replicated,
}

/// How a [`TpBuffer`]'s per-rank buffers relate to each other.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum TpKind {
    /// Identical copy on every rank (replicated weights, the residual/positions IO, logits).
    Replica,
    /// A weight sliced per rank (`bufs[r]` is rank `r`'s column/row slice — DIFFERENT bytes).
    Weight(TpRole),
    /// A per-rank KV shard (`bufs[r]` holds rank `r`'s heads' KV — different bytes, same layout).
    Kv,
}

/// A buffer owned by a [`TensorParallelBackend`]: `bufs[r]` is the buffer on rank `r`. Replicas hold
/// identical bytes; weight/KV shards hold each rank's own slice. Always unwrapped to the per-rank
/// inner `VkBuffer` before it reaches a sub-backend.
pub struct TpBuffer {
    pub(super) kind: TpKind,
    pub(super) bufs: Vec<Box<dyn Buffer>>,
}

impl TpBuffer {
    /// A replicated buffer (identical on every rank).
    pub fn replica(bufs: Vec<Box<dyn Buffer>>) -> Box<dyn Buffer> {
        Box::new(TpBuffer {
            kind: TpKind::Replica,
            bufs,
        })
    }

    /// A per-rank sliced weight with the given device role.
    pub fn weight(role: TpRole, bufs: Vec<Box<dyn Buffer>>) -> Box<dyn Buffer> {
        Box::new(TpBuffer {
            kind: TpKind::Weight(role),
            bufs,
        })
    }

    pub(super) fn on(&self, r: usize) -> Result<&dyn Buffer> {
        self.bufs
            .get(r)
            .map(|b| b.as_ref())
            .ok_or_else(|| be(format!("tp: no buffer for rank {r}")))
    }
}

impl Buffer for TpBuffer {
    /// The LOGICAL tensor size (see [`Buffer::len_bytes`]), NOT rank 0's slice: a sharded buffer
    /// reports the SUM over its per-rank buffers, so a caller above the seam sees the same byte
    /// count it would on a single device. Only [`TensorParallelBackend`] itself divides by the
    /// world, and only in `TensorParallelBackend::shard_bytes`.
    ///
    /// This USED to return `bufs[0].len_bytes()` (the per-rank slice), which broke both callers
    /// that mix buffer-derived and config-derived byte counts: `SeamKv::mtp_snapshot_delta` fed
    /// `len_bytes()` back into `alloc(KvCache)`, which sharded the ALREADY-sharded size into
    /// `full/W²` buffers, and then copied `full/W` bytes into them. Summing here is what makes the
    /// alloc/copy round trip (`shard_bytes(tp.len_bytes()) == per-rank size`) hold.
    ///
    /// The sum — rather than `bufs[0].len_bytes() * W` — so a ragged split (if one is ever allowed)
    /// reports what the ranks actually hold instead of an idealized multiple.
    fn len_bytes(&self) -> usize {
        match self.kind {
            // A replica's per-rank buffer IS the whole logical tensor (every rank holds all of it).
            TpKind::Replica => self.bufs[0].len_bytes(),
            TpKind::Kv | TpKind::Weight(_) => self.bufs.iter().map(|b| b.len_bytes()).sum(),
        }
    }
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
    fn device_addr(&self) -> Option<u64> {
        // A weight/KV shard's per-rank inner buffer may carry a BDA, but a TpBuffer is never itself
        // addressed as one contiguous thing — the executor always resolves to a per-rank inner.
        None
    }
}

pub(super) fn as_tp(buf: &dyn Buffer) -> Result<&TpBuffer> {
    buf.as_any()
        .downcast_ref::<TpBuffer>()
        .ok_or_else(|| be("tp: a buffer bound to a TensorParallelBackend was not a TpBuffer"))
}

/// The pure core of [`TensorParallelBackend::shard_bytes`] — logical KV byte count → per-rank byte
/// count over a `w`-way world. Split out from the method purely so it can be unit-tested without
/// opening `w` physical Vulkan devices.
pub(super) fn shard_kv_bytes(bytes: usize, w: usize) -> Result<usize> {
    if !bytes.is_multiple_of(w) {
        return Err(be(format!(
            "tp: KV cache byte count {bytes} not divisible by world {w} (a quantized KV padding \
             not aligned to the head split) — use the default f16 KV under TP"
        )));
    }
    Ok(bytes / w)
}
