//! Opt-in speculative full-forward handoff for GPU-resident paged-MoE decode (`moe.paged_decode_handoff`).
//!
//! A small-m paged-MoE layer whose unrouted experts are not all resident normally blocks to read
//! its router's chosen ids back before it can stage them. When every *routed* expert is already
//! resident that readback is pure overhead: the router's ids (`moe_topk`) and the layer's frozen
//! LUT tape window are both on the GPU, so the layer can check residency there and gate its
//! paged id-GEMVs through [`Recorder::dispatch_indirect`] with zero workgroups on a miss
//! ([`crate::recorder::Recorder::moe_paged_hit`]). The whole forward is recorded speculatively;
//! a single host read of the per-layer miss flags after its submit decides the outcome.
//!
//! A miss means the speculative forward must not be kept: its output is discarded and the
//! synchronous [`execute_static`](super::exec::execute_static) path reruns the forward. Because a
//! decode step mutates persistent state (the KV cache rows its `WriteKv` ops append and the
//! recurrent `Conv1dSilu`/`ShortConv`/`DeltaNet` state buffers), the attempt snapshots exactly
//! those ranges into a backup buffer at recording start and restores them before the fallback
//! runs — so a miss never double-advances state.
//!
//! The hit-check reads the same frozen per-layer LUT tape window the paged kernels read
//! ([`MoePagerSession::lut_window`](crate::pager::MoePagerSession::lut_window)), never the live
//! pool LUT the host keeps mutating while later layers stage, so a hit is decided against the
//! exact placement the dispatches use.

use super::*;
use crate::telemetry::PagedHandoffEvent;
use infr_core::DType;
use std::collections::{HashMap, HashSet};

/// One layer's speculative hit-check state for one forward: arguments and miss flags the
/// per-layer GPU hit-checks write.
pub(super) struct HandoffAttempt {
    /// Indirect dispatch args written by the hit-check shaders: 12 u32 words (three 16-byte
    /// aligned `[gx, gy, gz, pad]` triples for gate, up, down) per layer slot.
    pub(super) args: Box<dyn Buffer>,
    /// One u32 miss flag per layer slot, zeroed before the forward and read back on the host
    /// once it completes.
    pub(super) miss: Box<dyn Buffer>,
    /// Layer slot of every paged `MoeFfn` op in the graph, by graph op index.
    pub(super) slots: HashMap<usize, usize>,
    /// Persistent-state ranges the forward writes and a miss rolls back.
    plan: StatePlan,
    /// Snapshot backup data, allocated on the first recorded forward.
    backup: Option<Box<dyn Buffer>>,
    /// Recorded snapshot copies: state tensor, state byte offset, backup byte offset, length.
    copies: Vec<SnapshotCopy>,
    /// Whether the snapshot copies were recorded into the speculative forward's first recorder.
    recorded: bool,
}

/// Which role/push-constant values one layer's hit-check needs, plus the buffers it writes.
#[derive(Clone, Copy)]
pub(super) struct SpecTarget<'a> {
    pub(super) slot: usize,
    pub(super) args: &'a dyn Buffer,
    pub(super) miss: &'a dyn Buffer,
}

/// The frozen window offsets one speculative layer's hit-check checks and its kernels read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct SpecHit {
    pub(super) slot: usize,
    pub(super) gate_w: u32,
    pub(super) up_w: u32,
    pub(super) down_w: u32,
}

/// One `WriteKv`'s target cache and write geometry (graph-level, before the live position is
/// known).
struct KvWrite {
    cache: TensorId,
    rows: usize,
    row_stride: usize,
    pos: usize,
}

/// The persistent `Input` state a forward can mutate: `WriteKv` row ranges of KV caches plus
/// whole buffers of recurrent/sampler state inputs.
struct StatePlan {
    kv_writes: Vec<KvWrite>,
    whole: Vec<TensorId>,
}

#[derive(Clone, Copy)]
struct SnapshotCopy {
    tid: TensorId,
    state_off: usize,
    backup_off: usize,
    len: usize,
}

/// Byte offset in a layer's `args` block for the id-GEMV of `dispatch` (0 = gate, 1 = up,
/// 2 = down): three 16-byte-aligned triples per 48-byte layer slot.
pub(super) fn spec_args_off(slot: usize, dispatch: u32) -> u64 {
    (slot as u64 * 12 + u64::from(dispatch) * 4) * 4
}

/// Word offset of a layer's 12-word `args` block inside the hit-check's `uint[]` binding.
pub(super) fn spec_args_base(slot: usize) -> u32 {
    (slot * 12) as u32
}

/// Build the persistent-state rollback plan for `graph`, or `None` when this graph is not one
/// the handoff can roll back safely: a written `Input` KV cache whose layout is not a dense
/// F16/F32/BF16 or planar block-aligned Q8_0 `WriteKv` row range, a `WriteKv` whose row stride
/// does not divide its cache, or a second op writing the same cache outside `WriteKv`.
fn state_plan(graph: &Graph) -> Option<StatePlan> {
    let q8_block = infr_core::decode_spec::block_layout(DType::Q8_0).0;
    let mut kv_writes = Vec::new();
    let mut kv_caches = HashSet::new();
    for op in &graph.ops {
        // A compressed attention segment's cache is a persistent in-place input (its layer's
        // compressor writes it), so decline rather than snapshot a range its writes are not
        // bounded to.
        if matches!(op, Op::Attention { comp: Some(_), .. }) {
            return None;
        }
        let Op::WriteKv {
            cache,
            rows,
            row_stride,
            pos,
            ..
        } = op
        else {
            continue;
        };
        if graph.kind(*cache) != TensorKind::Input {
            continue;
        }
        let dtype = graph.desc(*cache).dtype;
        if !matches!(dtype, DType::F16 | DType::F32 | DType::Bf16 | DType::Q8_0) {
            return None;
        }
        if *rows == 0 {
            continue;
        }
        let stride = *row_stride as usize;
        if stride == 0 || !graph.desc(*cache).numel().is_multiple_of(stride) {
            return None;
        }
        if dtype == DType::Q8_0 && !stride.is_multiple_of(q8_block) {
            return None;
        }
        kv_caches.insert(*cache);
        kv_writes.push(KvWrite {
            cache: *cache,
            rows: *rows as usize,
            row_stride: stride,
            pos: *pos as usize,
        });
    }
    let mut whole = Vec::new();
    let mut seen = HashSet::new();
    let in_place = graph.in_place_inputs();
    let mut writes: Vec<TensorId> = Vec::new();
    for op in &graph.ops {
        writes.clear();
        op.visit_io(|_| {}, |t| writes.push(t));
        for &tid in &writes {
            if graph.kind(tid) != TensorKind::Input {
                continue;
            }
            if kv_caches.contains(&tid) {
                if !matches!(op, Op::WriteKv { cache, .. } if *cache == tid) {
                    return None;
                }
                continue;
            }
            // An in-place KV cache written outside a dense `WriteKv` would need a whole-buffer
            // snapshot of a long-lived cache; decline rather than copy it per speculative token.
            if in_place.contains(&tid) {
                return None;
            }
            if seen.insert(tid) {
                whole.push(tid);
            }
        }
    }
    Some(StatePlan { kv_writes, whole })
}

/// Prepare the speculative handoff for one `execute_static` call, or `None` when it does not
/// apply: the tuning switch is off, no MoE pager is active, every paged layer is already wholly
/// resident (the ordinary inline path needs no readback), or the graph's persistent state cannot
/// be rolled back.
pub(super) fn prepare(
    be_: &VulkanBackend,
    graph: &Graph,
    bindings: &Bindings,
) -> Result<Option<HandoffAttempt>> {
    if !be_.tuning().moe_paged_decode_handoff || !be_.moe_paged() || !graph.has_routed_experts() {
        return Ok(None);
    }
    let Some(plan) = state_plan(graph) else {
        return Ok(None);
    };
    let mut slots = HashMap::new();
    let mut any_absent = false;
    {
        let aliases = be_.weight_aliases();
        let guard = be_.moe_pager().lock().expect("moe pager poisoned");
        let Some(sess) = guard.as_ref() else {
            return Ok(None);
        };
        for (idx, op) in graph.ops.iter().enumerate() {
            let Op::MoeFfn {
                gate_exps,
                up_exps,
                down_exps,
                fused_gate_up,
                ungated,
                n_expert,
                ..
            } = op
            else {
                continue;
            };
            let single_gu = *fused_gate_up || *ungated;
            let primary_gate = if *ungated { *up_exps } else { *gate_exps };
            let Some(gate_buf) = bindings.get(primary_gate) else {
                continue;
            };
            let gate_id = crate::pager::buffer_identity(gate_buf);
            if aliases.get(gate_id).is_some() || !sess.is_paged(crate::pager::Role::Gate, gate_id) {
                continue;
            }
            let (up_id, down_id) =
                match (single_gu, bindings.get(*up_exps), bindings.get(*down_exps)) {
                    (true, _, Some(down)) => (gate_id, crate::pager::buffer_identity(down)),
                    (false, Some(up), Some(down)) => (
                        crate::pager::buffer_identity(up),
                        crate::pager::buffer_identity(down),
                    ),
                    _ => continue,
                };
            let n = *n_expert as usize;
            let inline_ok = sess.all_resident(gate_id, n)
                && (single_gu || sess.all_resident(up_id, n))
                && sess.all_resident(down_id, n);
            if !inline_ok {
                any_absent = true;
            }
            let slot = slots.len();
            slots.insert(idx, slot);
        }
    }
    if !any_absent || slots.is_empty() {
        return Ok(None);
    }
    // Every whole-buffer snapshot must be bindable; a missing one is a broken execute anyway.
    if plan.whole.iter().any(|tid| bindings.get(*tid).is_none()) {
        return Ok(None);
    }
    let n_slots = slots.len();
    let args = be_.alloc_uninit((n_slots * 48).max(16), BufferUsage::Activations)?;
    let miss = be_.alloc((n_slots * 4).max(4), BufferUsage::Staging)?;
    be_.note_paged_handoff(PagedHandoffEvent::Attempt);
    Ok(Some(HandoffAttempt {
        args,
        miss,
        slots,
        plan,
        backup: None,
        copies: Vec::new(),
        recorded: false,
    }))
}

impl HandoffAttempt {
    /// The layer's hit-check slot, or `None` for an op that is not a paged MoE layer in this
    /// graph.
    pub(super) fn slot(&self, op_idx: usize) -> Option<usize> {
        self.slots.get(&op_idx).copied()
    }

    /// Record the snapshot copies of every persistent-state range this forward will write into
    /// `rec` before any op is recorded there. `live_pos` is the host-known position of a dynamic
    /// (`RopeMode::Dynamic`) forward, which its `WriteKv` ops write at; `None` uses the ops'
    /// baked positions.
    pub(super) fn record_snapshots(
        &mut self,
        be_: &VulkanBackend,
        graph: &Graph,
        bindings: &Bindings,
        rec: &Recorder<'_>,
        live_pos: Option<usize>,
    ) -> Result<()> {
        let mut copies = Vec::new();
        let mut backup_off = 0usize;
        let q8_block = infr_core::decode_spec::block_layout(DType::Q8_0).0;
        let mut push_range = |tid: TensorId,
                              buf_len: usize,
                              off: usize,
                              len: usize,
                              backup_off: &mut usize|
         -> Result<()> {
            if off.checked_add(len).is_none_or(|end| end > buf_len) {
                return Err(be(format!(
                    "paged handoff: KV cache row range [{off}, +{len}) exceeds the \
                     {buf_len}-byte cache buffer"
                )));
            }
            copies.push(SnapshotCopy {
                tid,
                state_off: off,
                backup_off: *backup_off,
                len,
            });
            *backup_off = backup_off
                .checked_add(len)
                .ok_or_else(|| be("paged handoff: snapshot size overflows"))?;
            Ok(())
        };
        for w in &self.plan.kv_writes {
            let buf = bindings
                .get(w.cache)
                .ok_or_else(|| be(format!("paged handoff: KV cache {} unbound", w.cache.0)))?;
            let dtype = graph.desc(w.cache).dtype;
            let pos = live_pos.unwrap_or(w.pos);
            let numel = graph.desc(w.cache).numel();
            let cap_rows = numel / w.row_stride;
            let pos_r = if cap_rows > 0 { pos % cap_rows } else { pos };
            let segments: [(usize, usize); 2] = if cap_rows > 0 && pos_r + w.rows > cap_rows {
                let first = cap_rows - pos_r;
                [(pos_r, first), (0, w.rows - first)]
            } else {
                [(pos_r, w.rows), (0, 0)]
            };
            if dtype == DType::Q8_0 {
                // Planar Q8_0 KV cache (`store_q8.comp`): int8 codes in bytes `[0, cap)`,
                // followed by f16 block scales in bytes `[cap, cap + (cap / 32) * 2)`.
                for (start_row, n_rows) in segments {
                    if n_rows == 0 {
                        continue;
                    }
                    let code_off = start_row
                        .checked_mul(w.row_stride)
                        .ok_or_else(|| be("paged handoff: Q8_0 KV code offset overflows"))?;
                    let code_len = n_rows
                        .checked_mul(w.row_stride)
                        .ok_or_else(|| be("paged handoff: Q8_0 KV code length overflows"))?;
                    push_range(
                        w.cache,
                        buf.len_bytes(),
                        code_off,
                        code_len,
                        &mut backup_off,
                    )?;
                    let scale_off = (code_off / q8_block)
                        .checked_mul(2)
                        .and_then(|v| numel.checked_add(v))
                        .ok_or_else(|| be("paged handoff: Q8_0 KV scale offset overflows"))?;
                    let scale_len = (code_len / q8_block)
                        .checked_mul(2)
                        .ok_or_else(|| be("paged handoff: Q8_0 KV scale length overflows"))?;
                    push_range(
                        w.cache,
                        buf.len_bytes(),
                        scale_off,
                        scale_len,
                        &mut backup_off,
                    )?;
                }
            } else {
                let elem = dtype
                    .dense_bytes(1)
                    .ok_or_else(|| be("paged handoff: KV cache dtype is not dense"))?;
                for (start_row, n_rows) in segments {
                    if n_rows == 0 {
                        continue;
                    }
                    let off = start_row
                        .checked_mul(w.row_stride)
                        .and_then(|v| v.checked_mul(elem))
                        .ok_or_else(|| be("paged handoff: KV cache snapshot offset overflows"))?;
                    let len = n_rows
                        .checked_mul(w.row_stride)
                        .and_then(|v| v.checked_mul(elem))
                        .ok_or_else(|| be("paged handoff: KV cache snapshot length overflows"))?;
                    push_range(w.cache, buf.len_bytes(), off, len, &mut backup_off)?;
                }
            }
        }
        for &tid in &self.plan.whole {
            let buf = bindings
                .get(tid)
                .ok_or_else(|| be(format!("paged handoff: state tensor {} unbound", tid.0)))?;
            let len = buf.len_bytes();
            if len == 0 {
                continue;
            }
            copies.push(SnapshotCopy {
                tid,
                state_off: 0,
                backup_off,
                len,
            });
            backup_off = backup_off
                .checked_add(len)
                .ok_or_else(|| be("paged handoff: snapshot size overflows"))?;
        }
        let backup = if backup_off > 0 {
            // `rec` (`first`) is still empty here, so `alloc_uninit`'s debug `poison_uninit`
            // one-shot submit is legal before any copy is recorded into it.
            let backup = be_.alloc_uninit(backup_off, BufferUsage::Activations)?;
            for c in &copies {
                let target = bindings
                    .get(c.tid)
                    .expect("snapshot targets were checked bound above");
                rec.copy(target, c.state_off, backup.as_ref(), c.backup_off, c.len);
            }
            Some(backup)
        } else {
            None
        };
        self.backup = backup;
        self.copies = copies;
        self.recorded = true;
        Ok(())
    }

    /// Whether any layer's GPU hit-check reported a miss.
    pub(super) fn has_miss(&self, be_: &VulkanBackend) -> Result<bool> {
        let mut words = vec![0u32; self.slots.len().max(1)];
        be_.download(self.miss.as_ref(), bytemuck::cast_slice_mut(&mut words))
            .map_err(|e| be(e.to_string()))?;
        Ok(words.iter().any(|&w| w != 0))
    }

    /// Restore every snapshotted persistent-state range from the speculative forward's backup,
    /// before the synchronous fallback reruns from the same inputs.
    pub(super) fn restore(&self, be_: &VulkanBackend, bindings: &Bindings) -> Result<()> {
        if !self.recorded {
            return Ok(());
        }
        let Some(backup) = &self.backup else {
            return Ok(());
        };
        let rec = be_.recorder()?;
        for c in &self.copies {
            let target = bindings.get(c.tid).ok_or_else(|| {
                be(format!(
                    "paged handoff: snapshot tensor {} unbound",
                    c.tid.0
                ))
            })?;
            rec.copy(backup.as_ref(), c.backup_off, target, c.state_off, c.len);
        }
        submit_wait(be_, rec)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use infr_core::graph::Graph;
    use infr_core::tensor::TensorDesc;

    fn f32d(n: usize) -> TensorDesc {
        TensorDesc::new(vec![n], DType::F32)
    }

    fn write_kv_graph(cache_dtype: DType, pos: u32, rows: u32) -> Graph {
        let mut g = Graph::new();
        let src = g.input(f32d(4 * rows as usize));
        let cache = g.input(TensorDesc::new(vec![16], cache_dtype));
        g.push(Op::WriteKv {
            src,
            cache,
            rows,
            row_stride: 4,
            pos,
            src_off: 0,
            src_stride: 0,
            bias: None,
        });
        let state = g.input(f32d(8));
        let weight = g.weight(f32d(8));
        let dst = g.internal(f32d(2));
        g.push(Op::Conv1dSilu {
            x: state,
            weight,
            bias: None,
            state,
            dst,
            rows: 1,
            channels: 2,
            kernel: 2,
        });
        g
    }

    #[test]
    fn state_plan_captures_write_kv_ranges_and_whole_recurrent_state() {
        let g = write_kv_graph(DType::F16, 1, 1);
        let plan = state_plan(&g).expect("dense f16 cache is rollbackable");
        assert_eq!(plan.kv_writes.len(), 1);
        assert_eq!(plan.kv_writes[0].rows, 1);
        assert_eq!(plan.kv_writes[0].row_stride, 4);
        assert_eq!(plan.kv_writes[0].pos, 1);
        assert_eq!(
            plan.whole.len(),
            1,
            "the Conv1dSilu state is snapshotted whole"
        );
        assert_eq!(plan.whole[0], TensorId(2));
    }

    #[test]
    fn state_plan_captures_q8_0_kv_ranges_and_declines_unaligned_stride() {
        let mut g = Graph::new();
        let src = g.input(f32d(32));
        let cache = g.input(TensorDesc::new(vec![128], DType::Q8_0));
        g.push(Op::WriteKv {
            src,
            cache,
            rows: 1,
            row_stride: 32,
            pos: 2,
            src_off: 0,
            src_stride: 0,
            bias: None,
        });
        let plan = state_plan(&g).expect("block-aligned planar Q8_0 cache is rollbackable");
        assert_eq!(plan.kv_writes.len(), 1);
        assert_eq!(plan.kv_writes[0].row_stride, 32);
        assert_eq!(plan.kv_writes[0].pos, 2);

        // Unaligned row stride (4 is not a multiple of Q8_0's 32-element block) is declined.
        assert!(
            state_plan(&write_kv_graph(DType::Q8_0, 0, 1)).is_none(),
            "a Q8_0 cache whose row stride is not block-aligned must be declined"
        );
    }

    #[test]
    fn state_plan_declines_quantized_or_aliased_kv_caches() {
        assert!(
            state_plan(&write_kv_graph(DType::Q4_0, 0, 1)).is_none(),
            "a low-bit quantized cache's row byte layout is not supported by handoff rollback"
        );
        let mut g = write_kv_graph(DType::F16, 0, 1);
        let cache = TensorId(1);
        let src = g.input(f32d(4));
        g.push(Op::Copy {
            src,
            src_off: 0,
            dst: cache,
            dst_off: 0,
            n: 4,
        });
        assert!(
            state_plan(&g).is_none(),
            "a second writer outside WriteKv could mutate bytes the row range misses"
        );
    }

    #[test]
    fn state_plan_declines_a_write_whose_stride_does_not_divide_the_cache() {
        let mut g = Graph::new();
        let src = g.input(f32d(8));
        let cache = g.input(TensorDesc::new(vec![10], DType::F16));
        g.push(Op::WriteKv {
            src,
            cache,
            rows: 1,
            row_stride: 4,
            pos: 0,
            src_off: 0,
            src_stride: 0,
            bias: None,
        });
        assert!(state_plan(&g).is_none());
    }

    #[test]
    fn state_plan_declines_an_in_place_cache_not_covered_by_a_dense_write() {
        // A graph whose cache is mutated in place (Attention lists it) with a whole-buffer writer
        // like Copy instead of a dense WriteKv row must decline rather than snapshot the cache.
        let mut g = Graph::new();
        let q = g.input(f32d(4));
        let cache = g.input(TensorDesc::new(vec![16], DType::F16));
        let dst = g.internal(f32d(1));
        let src = g.input(f32d(4));
        g.push(Op::Attention {
            q,
            k_cache: cache,
            v_cache: cache,
            dst,
            rows: 1,
            kv_len: 1,
            n_head: 1,
            n_kv: 1,
            head_dim: 4,
            scale: 1.0,
            mask: AttnMask::Causal,
            pos: 0,
            sinks: None,
            key_bias: None,
            comp: None,
        });
        g.push(Op::Copy {
            src,
            src_off: 0,
            dst: cache,
            dst_off: 0,
            n: 4,
        });
        assert!(state_plan(&g).is_none());
    }

    #[test]
    fn state_plan_declines_compressed_attention_segments() {
        let mut g = Graph::new();
        let q = g.input(f32d(4));
        let cache = g.input(TensorDesc::new(vec![16], DType::F16));
        let comp_cache = g.input(TensorDesc::new(vec![16], DType::F16));
        let dst = g.internal(f32d(1));
        g.push(Op::Attention {
            q,
            k_cache: cache,
            v_cache: cache,
            dst,
            rows: 1,
            kv_len: 1,
            n_head: 1,
            n_kv: 1,
            head_dim: 4,
            scale: 1.0,
            mask: AttnMask::Causal,
            pos: 0,
            sinks: None,
            key_bias: None,
            comp: Some(infr_core::graph::CompSegment {
                cache: comp_cache,
                len: 1,
                ratio: 1,
                bias: None,
            }),
        });
        assert!(
            state_plan(&g).is_none(),
            "a compressed attention segment must be declined"
        );
    }

    #[test]
    fn spec_args_slots_are_16_byte_aligned_and_disjoint() {
        let offs: Vec<u64> = (0..3)
            .flat_map(|slot| (0..3).map(move |d| spec_args_off(slot, d)))
            .collect();
        for (i, a) in offs.iter().enumerate() {
            assert_eq!(a % 16, 0, "args offset {a} is not 16-byte aligned");
            for b in &offs[i + 1..] {
                assert!(a + 12 <= *b, "args window {a} overlaps {b}");
            }
        }
        assert_eq!(spec_args_base(2), 24);
        assert_eq!(spec_args_off(2, 2), 2 * 48 + 32);
    }

    #[test]
    fn hit_check_shader_constants_match_host() {
        let src = include_str!("../../shaders/moe_paged_hit.comp");
        assert!(
            src.contains("layout(local_size_x = 64,"),
            "moe_paged_hit.comp local size drifted from MOE_PAGED_HIT_WG"
        );
        assert_eq!(crate::recorder::MOE_PAGED_HIT_WG, 64);
        let not_res = infr_core::pager::NOT_RESIDENT;
        assert!(
            src.contains(&format!("const uint NOT_RESIDENT = 0x{not_res:08X}u;")),
            "moe_paged_hit.comp NOT_RESIDENT drifted from infr_core::pager::NOT_RESIDENT"
        );
        for field in [
            "n_slots",
            "n_expert",
            "gate_w",
            "up_w",
            "down_w",
            "roles",
            "args_base",
            "miss_slot",
            "gate_gx",
            "gate_gy",
            "up_gx",
            "up_gy",
            "down_gx",
            "down_gy",
        ] {
            assert!(
                src.contains(&format!("uint {field};")),
                "moe_paged_hit.comp push constant {field} missing"
            );
        }
    }
}
