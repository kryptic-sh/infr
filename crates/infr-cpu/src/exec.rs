//! The graph interpreter: the walk over a graph and the dispatch of each op to its family.

use super::*;

/// `assert!` for what a graph says: the op arm returns the message as the backend's error.
macro_rules! ensure {
    ($cond:expr, $($arg:tt)+) => {
        if !$cond {
            return Err(infr_core::error::Error::backend(format!($($arg)+)));
        }
    };
}

mod arithmetic;
mod attention;
mod bindings;
use bindings::bound;
mod data_movement;
mod fusion;
mod key_reduction;
mod kv_write;
mod linear;
mod mla;
mod mla_indexer;
mod moe;
mod norm_rope;
mod recurrent;
mod sample;
mod softmax_linear;
mod sparse_sc;

pub use attention::ATTN_QUERY_BLOCK;
pub use fusion::CpuPlan;
#[cfg(target_arch = "x86_64")]
pub use fusion::add_ordered;
pub use fusion::plan_cpu_fusions;
pub use key_reduction::INDEXER_SCORE_BYTES;
pub use linear::blk32_batch;
#[cfg(target_arch = "x86_64")]
pub use linear::q8_0_decodes_once;
pub use moe::q4k_expert_repack_available;
pub use sample::eb_sample_rows;

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl CpuBackend {
    /// The graph interpreter, compiled once per `CAPPED` (`crate::simd`): every SIMD dispatch in it
    /// takes `::<CAPPED>`, so the uncapped compilation decides the kernel tier from the CPU's
    /// features alone (a constant on a build that has them) and the capped one asks the
    /// `kernels.cpu.max_tier` ceiling at every dispatch, on every thread.
    pub(super) fn execute_with<const CAPPED: bool>(
        &self,
        plan: &dyn Plan,
        bindings: &Bindings,
    ) -> Result<()> {
        let (g, plan_fusion) = if let Some(cp) = plan.as_any().downcast_ref::<CpuPlan>() {
            (&cp.graph, Some(&cp.fusion))
        } else if let Some(gp) = plan.as_any().downcast_ref::<GraphPlan>() {
            (&gp.graph, None)
        } else {
            return Err(infr_core::error::Error::backend(
                "cpu backend: plan is not a CpuPlan or GraphPlan",
            ));
        };
        // The interpreter never replays, and a graph built for replay is wrong when walked: every
        // execute would decode at the baked position (see `Graph::replay_only`).
        if g.replay_only {
            return Err(infr_core::error::Error::Backend(
                "cpu backend: refusing a graph built for record-once decode replay \
                 (Graph::replay_only): this backend walks it statically, which would decode every \
                 token at its baked position"
                    .into(),
            ));
        }
        bindings::check_bindings(g, bindings)?;
        let reference = self.cfg.kernels.cpu.reference;
        // The f32 dots' compilation, chosen once for the whole graph and copied into every op's
        // loops (`kernels::Dots`). Reference mode keeps 8-lane scalar/FMA order bit-exact.
        let dots = Dots::resolve_with::<CAPPED>(reference);

        // The op loop runs on this thread, which takes a share of every pool job: give it the
        // pool's placement for the walk. A graph with a Linear is about to use the pool, so it is
        // built here if it does not exist yet; one without leaves an unbuilt pool unbuilt (the
        // scan is once per walk, not per op).
        let pool_in_use =
            self.pool.get().is_some() || g.ops.iter().any(|op| matches!(op, Op::Linear { .. }));
        let _placed = pool_in_use.then(|| self.pool().place_caller()).flatten();
        #[cfg(test)]
        {
            tests::EXEC_PLACEMENT.set(infr_plat::cpu::current_placement());
            if tests::PANIC_IN_WALK.take() {
                panic!("planted in the walk");
            }
        }

        // f32 working store for every Input/Internal/Output handle (weights are read on demand:
        // norms via the small dequant cache, `Op::Linear` weights streamed row-by-row).
        let mut vals: Vec<Vec<f32>> = vec![Vec::new(); g.tensors.len()];
        // Large op outputs come out of (and replaced tensors go back into) this pool, so a
        // layer reuses the buffers the previous layer freed instead of faulting in fresh pages.
        let mut rc = recycle::Recycler::default();
        // KV-cache tensors (the `cache` of `WriteKv`, the `k_cache`/`v_cache` of `Attention`) are
        // accessed straight from their bound buffers — `WriteKv` writes one row, `Attention` reads
        // `kv_len` rows. They're sized for the WHOLE context (`max_ctx`), so loading them into `vals`
        // (and writing them back) each token would cost O(max_ctx) memory traffic per token instead of
        // O(kv_len) — catastrophic at a large `max_new`. Skip the round-trip for them. Which tensors
        // are written in place is graph semantics, computed once by `Graph::in_place_inputs`; the
        // per-kind classification is the shared `infr_core::exec::Provision` (metal's interpreter
        // makes the identical calls).
        for (id, decl, p) in infr_core::exec::provisions(g) {
            let i = id.0 as usize;
            match p {
                Provision::Zero => vals[i] = rc.zeroed(decl.desc.numel()),
                Provision::Load => {
                    let buf = bound(g, bindings, id)?;
                    let bytes = cpu_buf(buf).read();
                    vals[i] = bytes_to_f32(tensor_slice(&bytes, &decl.desc), decl.desc.dtype);
                }
                // A Weight (lazily dequantized in `weight()`) or an in-place KV Input.
                Provision::Skip => {}
            }
        }

        // The knobs this interpreter loop consults, read ONCE off the backend's config: the loop
        // below runs them per op (`reference`) or per MoeFfn op (`moe_counts`), so resolving them
        // per iteration would be needless work.
        //
        // `prof_ops` is the shared predicate (`INFR_PROF_OPS`, ANDed with warmup suppression), so a
        // bench that suppresses profiling around its untimed warmup keeps that forward out of the
        // table.
        let prof_ops = infr_core::prof::enabled(&self.cfg.prof);
        // The emulated reference's table, read at this graph's phase and id; a graph whose ops
        // the table does not file is refused here, before anything runs.
        let emu = match &self.emulation {
            Some(e) => {
                let phase = *self
                    .phase
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                let id = e
                    .check_graph(phase, g)
                    .map_err(|m| self.refuse(format!("cpu backend: {m}")))?;
                let forward = {
                    let mut run = self
                        .emulated_forwards
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    let n = run.entry((phase, id)).or_insert(0);
                    *n += 1;
                    *n - 1
                };
                // Not a refusal: a forward the GPU run never ran says the two runs' forwards
                // diverged, which no table can answer for.
                e.check_forward(phase, id, forward)
                    .map_err(|m| infr_core::error::Error::Backend(format!("cpu backend: {m}")))?;
                Some((e.as_ref(), phase, id, forward))
            }
            None => None,
        };
        let moe_counts = self.cfg.debug.moe_counts;
        let moe_counts_dump = self.cfg.debug.moe_counts_dump;
        // Labeled with the shared grammar (`infr_core::prof::op_label`), so a cpu-vs-GPU
        // comparison lines up row for row instead of comparing a bare `Linear` against
        // `Linear m=512 1536x1536 Q4K`.
        let mut op_times: HashMap<String, (u64, f64)> = HashMap::new();
        // `WeightReuse::Done`: the experts each paged bank keeps out of the demotion, by the bank
        // buffer's uid ([`paged::done_keep`]).
        let mut kept_experts: HashMap<u64, Vec<usize>> = HashMap::new();
        // The per-op hash tap: `None` unless `debug.cpu_op_hash` is set. An op's writes are
        // recorded at the top of the NEXT iteration (and after the loop for the last op), which
        // keeps the hashing out of the op's timed stretch.
        let mut hash_tap = self
            .cfg
            .debug
            .cpu_op_hash
            .as_deref()
            .map(|path| op_hash::OpHashTap::new(path, &self.op_hash));
        let tap_hash = |vals: &[Vec<f32>], id: TensorId| -> (usize, u64) {
            if g.in_place_inputs().contains(&id) {
                match bindings.get(id) {
                    Some(b) => (
                        g.desc(id).numel(),
                        infr_core::kernel_cache::fnv1a(&cpu_buf(b).read()),
                    ),
                    None => (0, infr_core::kernel_cache::fnv1a(&[])),
                }
            } else {
                op_hash::hash_f32(&vals[id.0 as usize])
            }
        };
        // The test probe (`op_probe`), on an emulated run only. Like the hash tap, it sees an
        // op's writes at the top of the next iteration (and after the loop for the last op).
        let probe = emu.and_then(|(_, phase, graph, forward)| {
            let at = move |op| crate::op_probe::Site {
                phase,
                graph,
                forward,
                op,
            };
            crate::op_probe::active().map(|p| (p, at))
        });
        // Bypass fusion whenever disabled by config or when an observation hook (`emulation`,
        // `op_hash`, `op_probe`, `linear_tap`) expects the unfused IR graph 1:1.
        let use_fusion = self.cfg.kernels.cpu.fuse
            && emu.is_none()
            && hash_tap.is_none()
            && probe.is_none()
            && !linear_tap::active();
        let fusion = use_fusion.then_some(plan_fusion).flatten();
        // Per-tensor quantized activation caches, invalidated whenever a tensor is written.
        let mut q8_cache: Vec<Option<(usize, Vec<Q8>)>> = vec![None; g.tensors.len()];
        let mut q8_32_cache: Vec<Option<(usize, Vec<Q8x32>)>> = vec![None; g.tensors.len()];
        for (op_idx, op) in g.ops.iter().enumerate() {
            if fusion.is_some_and(|f| f.skip.contains(&op_idx)) {
                continue;
            }
            if let Some((p, at)) = &probe {
                if let Some(prev) = op_idx.checked_sub(1) {
                    p.borrow_mut().after(at(prev), g, &mut vals);
                }
                p.borrow_mut().before(at(op_idx), g, &vals);
            }
            if let Some(tap) = hash_tap.as_mut() {
                if let Some(prev) = op_idx.checked_sub(1) {
                    tap.record(g, prev, &g.ops[prev], true, |id| tap_hash(&vals, id));
                }
                tap.record(g, op_idx, op, false, |id| tap_hash(&vals, id));
            }
            let absorbed_op = fusion.and_then(|f| {
                if let Some(&norm_idx) = f.add_rms_norm.get(&op_idx) {
                    Some(&g.ops[norm_idx])
                } else if let Some(&mul_idx) = f.rope_gain.get(&op_idx) {
                    // The fused Rope reads the absorbed MulVec's gain weight.
                    g.ops.get(mul_idx)
                } else if let Some(&mask_idx) = f.indexer_mask.get(&op_idx) {
                    // The fused indexer writes the absorbed TopkMask's mask tensor.
                    g.ops.get(mask_idx)
                } else if f.linear_add.contains_key(&op_idx)
                    || f.moe_add.contains_key(&op_idx)
                    || f.shared_expert_add.contains_key(&op_idx)
                    || f.rms_norm_add.contains_key(&op_idx)
                {
                    g.ops.get(op_idx + 1)
                } else {
                    None
                }
            });
            // Make every PAGED weight this op (and any absorbed op) reads resident, and hold it
            // resident for the op's whole body. It is here and not inside `CpuBuffer::read`
            // because that returns a view, not a `Result`: a failure to page a weight in has to
            // surface before it. The guards drop at the end of the iteration.
            // Empty (and free) for a model with no paged weights, which is every model until
            // `paging.dram` is set.
            let _pins = self.pin_op_weights(op, g, bindings)?;
            let _pins_absorbed = absorbed_op
                .map(|a| self.pin_op_weights(a, g, bindings))
                .transpose()?;
            let __t0 = if prof_ops {
                Some(std::time::Instant::now())
            } else {
                None
            };
            let cx = ExecCtx {
                g,
                bindings,
                vals: &mut vals,
                rc: &mut rc,
                kept_experts: &mut kept_experts,
                q8_cache: &mut q8_cache,
                q8_32_cache: &mut q8_32_cache,
                fusion,
                dots,
                emu,
                op_idx,
                reference,
                prof_ops,
                moe_counts,
                moe_counts_dump,
            };
            let preserved_quant = self.exec_op::<CAPPED>(cx, op)?;
            for out in op
                .io()
                .1
                .into_iter()
                .chain(absorbed_op.into_iter().flat_map(|a| a.io().1))
            {
                if Some(out) != preserved_quant {
                    q8_cache[out.0 as usize] = None;
                    q8_32_cache[out.0 as usize] = None;
                }
            }
            if let Some(t0) = __t0 {
                let e = op_times
                    .entry(infr_core::prof::op_label(op, g))
                    .or_insert((0, 0.0));
                e.0 += 1;
                e.1 += t0.elapsed().as_secs_f64();
            }
        }
        if let Some((p, at)) = &probe
            && let Some(last) = g.ops.len().checked_sub(1)
        {
            p.borrow_mut().after(at(last), g, &mut vals);
        }
        if let Some(mut tap) = hash_tap {
            if let Some(last) = g.ops.len().checked_sub(1) {
                tap.record(g, last, &g.ops[last], true, |id| tap_hash(&vals, id));
            }
            tap.finish()?;
        }
        #[cfg(test)]
        if prof_ops {
            tests::EXEC_TIMED_OPS.set(op_times.keys().cloned().collect());
        }
        if prof_ops {
            // `Unit::Device`: on a host backend the wall time IS the execution time, so these rows
            // are directly comparable to a GPU backend's and belong in the same exit aggregate.
            let mut p = infr_core::prof::OpProf::new("cpu", infr_core::prof::Unit::Device);
            for (label, (calls, secs)) in op_times {
                p.add_n(label, secs * 1e6, calls);
            }
            p.flush();
        }

        if g.weight_reuse == infr_core::graph::WeightReuse::Done {
            demote_paged_reads(g, bindings, &kept_experts);
        }

        // Write back the buffers the model reads after execute: Outputs (logits) and mutated f32
        // Inputs (conv/recurrent state). KV caches were written in place by `WriteKv`, so they're
        // skipped — no full-cache copy. Weights are read-only; positions are I32, unchanged. The
        // predicate is the shared `infr_core::exec::writes_back` (metal selects the same set).
        for id in infr_core::exec::write_back_targets(g) {
            // `alloc` never makes a buffer of no bytes, so an empty tensor's is longer than its
            // value, which the copy would refuse.
            if g.desc(id).numel() == 0 {
                continue;
            }
            if let Some(buf) = bindings.get(id) {
                let mut d = cpu_buf(buf).owned();
                let src: &[u8] = bytemuck::cast_slice(&vals[id.0 as usize]);
                if d.len() != src.len() {
                    return Err(bindings::refused(
                        g,
                        id,
                        format!("is {} bytes, and its buffer is {}", src.len(), d.len()),
                    ));
                }
                d.copy_from_slice(src);
            }
        }
        Ok(())
    }
}

/// What one `exec_op` call works on besides the op itself: the arms share it.
struct ExecCtx<'a> {
    g: &'a Graph,
    bindings: &'a Bindings<'a>,
    vals: &'a mut Vec<Vec<f32>>,
    /// Large op outputs come out of (and replaced tensors go back into) this pool.
    rc: &'a mut recycle::Recycler,
    /// `WeightReuse::Done`: the experts each paged bank keeps out of the demotion, by the bank
    /// buffer's uid ([`paged::done_keep`]).
    kept_experts: &'a mut HashMap<u64, Vec<usize>>,
    /// Per-tensor cached 256-superblock `Q8` activations, `(in_f, rows)`.
    q8_cache: &'a mut Vec<Option<(usize, Vec<Q8>)>>,
    /// Per-tensor cached 32-block `Q8x32` activations, `(in_f, rows)`.
    q8_32_cache: &'a mut Vec<Option<(usize, Vec<Q8x32>)>>,
    /// Active CPU fusion plan for this execution, or `None` when fusion is bypassed.
    fusion: Option<&'a fusion::CpuFusionPlan>,
    dots: Dots,
    emu: Option<EmuForward<'a>>,
    op_idx: usize,
    reference: bool,
    prof_ops: bool,
    moe_counts: bool,
    moe_counts_dump: bool,
}

/// The emulated reference's table, with the phase, graph id and forward number read in it.
type EmuForward<'a> = (
    &'a emulation::Emulation,
    infr_core::precision::Phase,
    u64,
    u32,
);

/// The readers and error mappers the op arms build off the backend.
impl CpuBackend {
    /// Fetch a (cached) dequantized weight.
    fn weight_reader<'a>(
        &'a self,
        g: &'a Graph,
        bindings: &'a Bindings<'a>,
    ) -> impl Fn(TensorId) -> Result<Arc<Vec<f32>>> + Copy + 'a {
        move |id: TensorId| -> Result<Arc<Vec<f32>>> {
            let buf = bound(g, bindings, id)?;
            let key = (cpu_buf(buf).uid, g.desc(id).dtype);
            if let Some(w) = self
                .weight_cache
                .lock()
                .expect("no thread panics while holding this lock")
                .get(&key)
            {
                return Ok(w.clone());
            }
            let bytes = cpu_buf(buf).read();
            Ok(self.cached_weight(key, tensor_slice(&bytes, g.desc(id))))
        }
    }

    /// A part of an op the table holds no precision for is refused where it would be computed:
    /// the GPU run never computed it, or computed it without saying how.
    fn linear_emu_reader<'a>(
        &'a self,
        emu: Option<EmuForward<'a>>,
    ) -> impl Fn(usize, Part) -> Result<LinearEmu> + Copy + 'a {
        move |op_idx: usize, part: Part| -> Result<LinearEmu> {
            let Some((e, phase, id, forward)) = emu else {
                return Ok(LinearEmu::F32);
            };
            e.linear(phase, id, forward, op_idx as u32, part)
                .ok_or_else(|| {
                    self.refuse(format!(
                        "cpu backend: the emulated GPU run filed no {part:?} for {phase:?} op \
                         {op_idx} of graph {id:016x} (forward {forward})"
                    ))
                })
        }
    }

    /// The routed-expert and router arms decode their weights to f32 with no hook for a
    /// rounding, so an emulation that asks for one there is refused rather than skipped.
    fn moe_emu_reader<'a>(
        &'a self,
        emu: Option<EmuForward<'a>>,
    ) -> impl Fn(usize, Part) -> Result<LinearEmu> + Copy + 'a {
        let linear_emu = self.linear_emu_reader(emu);
        move |op_idx: usize, part: Part| -> Result<LinearEmu> {
            let l = linear_emu(op_idx, part)?;
            if l.weight != infr_core::precision::Round::None {
                return Err(self.refuse(format!(
                    "cpu backend: emulation: {part:?} weights rounded to {:?} at op {op_idx}: \
                     the expert and router decode does not emulate a weight rounding",
                    l.weight
                )));
            }
            Ok(l)
        }
    }

    /// The router's own emulation, refused like [`CpuBackend::moe_emu_reader`]'s parts.
    fn router_emu_reader<'a>(
        &'a self,
        emu: Option<EmuForward<'a>>,
    ) -> impl Fn(usize) -> Result<LinearEmu> + Copy + 'a {
        move |op_idx: usize| -> Result<LinearEmu> {
            let Some((e, phase, id, forward)) = emu else {
                return Ok(LinearEmu::F32);
            };
            let l = e.router(phase, id, forward, op_idx as u32).ok_or_else(|| {
                self.refuse(format!(
                    "cpu backend: the emulated GPU run filed no Router for {phase:?} op \
                         {op_idx} of graph {id:016x} (forward {forward})"
                ))
            })?;
            if l.weight != infr_core::precision::Round::None {
                return Err(self.refuse(format!(
                    "cpu backend: emulation: Router weights rounded to {:?} at op {op_idx}: \
                     the expert and router decode does not emulate a weight rounding",
                    l.weight
                )));
            }
            Ok(l)
        }
    }

    /// An attention op the table holds no emulation for is refused for the same reason.
    fn attn_emu_reader<'a>(
        &'a self,
        emu: Option<EmuForward<'a>>,
    ) -> impl Fn(usize) -> Result<attn_emu::AttnEmu> + Copy + 'a {
        move |op_idx: usize| -> Result<attn_emu::AttnEmu> {
            let Some((e, phase, id, forward)) = emu else {
                return Ok(attn_emu::AttnEmu::F32);
            };
            e.attention(phase, id, forward, op_idx as u32)
                .ok_or_else(|| {
                    self.refuse(format!(
                        "cpu backend: the emulated GPU run filed no attention for {phase:?} op \
                         {op_idx} of graph {id:016x} (forward {forward})"
                    ))
                })
        }
    }

    /// An operation the emulation does not support, as this backend's refusal.
    fn emu_err_mapper(
        &self,
    ) -> impl Fn(infr_core::emulate::Unsupported) -> infr_core::error::Error + Copy + '_ {
        |e: infr_core::emulate::Unsupported| self.refuse(format!("cpu backend: emulation: {e}"))
    }

    /// A refusal of op `op_idx`'s emulation.
    fn min_err_mapper(&self, op_idx: usize) -> impl Fn(String) -> infr_core::error::Error + '_ {
        move |m: String| self.refuse(format!("cpu backend: emulation: op {op_idx}: {m}"))
    }

    /// Run ONE graph op over `cx`. Returns `Some(dst)` when the op populated `q8_cache[dst]` /
    /// `q8_32_cache[dst]` directly via fused quantization so the caller preserves that entry.
    fn exec_op<const CAPPED: bool>(&self, cx: ExecCtx<'_>, op: &Op) -> Result<Option<TensorId>> {
        match op {
            Op::GatedAct { .. } => return self.op_gated_act(cx, op),
            Op::GatedActFused { .. } => return self.op_gated_act_fused(cx, op),
            Op::Add { .. } => {
                if let Some(&norm_idx) = cx.fusion.and_then(|f| f.add_rms_norm.get(&cx.op_idx)) {
                    let norm_op = &cx.g.ops[norm_idx];
                    return self.op_add_rms_norm(cx, op, norm_op);
                }
                self.op_add(cx, op)?;
            }
            Op::AddBias { .. } => self.op_add_bias(cx, op)?,
            Op::Scale { .. } => self.op_scale(cx, op)?,
            Op::MulVec { .. } => self.op_mul_vec(cx, op)?,
            Op::Hadamard { .. } | Op::HadamardPerm { .. } => self.op_hadamard(cx, op)?,
            Op::Softcap { .. } => self.op_softcap(cx, op)?,
            Op::EmbedGather { .. } => self.op_embed_gather(cx, op)?,
            Op::GatherI32 { .. } => self.op_gather_i32(cx, op)?,
            Op::Copy { .. } => self.op_copy(cx, op)?,
            Op::CopyStrided { .. } => self.op_copy_strided(cx, op)?,
            Op::ActQuant { .. } => self.op_act_quant(cx, op)?,
            Op::RmsNorm { .. } => {
                if let Some(plan) = cx.fusion.and_then(|f| f.mla_kv.get(&cx.op_idx).copied()) {
                    self.op_mla_kv_norm_rope(cx, plan)?;
                } else if let Some(&fused_add) =
                    cx.fusion.and_then(|f| f.rms_norm_add.get(&cx.op_idx))
                {
                    self.op_fused_rms_norm_add(cx, op, fused_add)?;
                } else {
                    return self.op_rms_norm(cx, op);
                }
            }
            Op::RmsNormAdd { .. } => self.op_rms_norm_add(cx, op)?,
            Op::LayerNorm { .. } => {
                if let Some(plan) = cx
                    .fusion
                    .and_then(|f| f.indexer_kv.get(&cx.op_idx).copied())
                {
                    self.op_indexer_kv_write(cx, plan)?;
                } else {
                    self.op_layer_norm(cx, op)?;
                }
            }
            Op::Softmax { .. } => self.op_softmax(cx, op)?,
            Op::QkNorm { .. } => self.op_qk_norm(cx, op)?,
            Op::GatedRmsNorm { .. } => self.op_gated_rms_norm(cx, op)?,
            Op::Rope { .. } => {
                if let Some(mul_idx) = cx.fusion.and_then(|f| f.rope_gain.get(&cx.op_idx).copied())
                {
                    let g = cx.g;
                    let Some(mul_op) = g.ops.get(mul_idx) else {
                        return Err(self.refuse(format!(
                            "cpu backend: op {}: fused rope_gain lacks its MulVec",
                            cx.op_idx
                        )));
                    };
                    self.op_rope_gain(cx, op, mul_op)?;
                } else {
                    self.op_rope(cx, op)?;
                }
            }
            Op::QkNormRope { .. } => self.op_qk_norm_rope(cx, op)?,
            Op::HyperConnectMix { .. } => self.op_hyper_connect_mix(cx, op)?,
            Op::HyperConnectPre { .. } => self.op_hyper_connect_pre(cx, op)?,
            Op::HyperConnectPost { .. } => self.op_hyper_connect_post(cx, op)?,
            Op::HyperConnectPreGated { .. } => self.op_hyper_connect_pre_gated(cx, op)?,
            Op::HyperConnectPostGated { .. } => self.op_hyper_connect_post_gated(cx, op)?,
            Op::HyperConnectMixIndep { .. } => self.op_hyper_connect_mix_indep(cx, op)?,
            Op::HyperConnectPostIndep { .. } => self.op_hyper_connect_post_indep(cx, op)?,
            Op::Silu { .. } => self.op_silu(cx, op)?,
            Op::Gelu { .. } => self.op_gelu(cx, op)?,
            Op::GeluErf { .. } => self.op_gelu_erf(cx, op)?,
            Op::ReluSquared { .. } => self.op_relu_squared(cx, op)?,
            Op::Xielu { .. } => self.op_xielu(cx, op)?,
            Op::GaussianTopk { .. } => self.op_gaussian_topk(cx, op)?,
            Op::MatchMagnitude { .. } => self.op_match_magnitude(cx, op)?,
            Op::AltupPredict { .. } => self.op_altup_predict(cx, op)?,
            Op::PleGate { .. } => self.op_ple_gate(cx, op)?,
            Op::IndexPool { .. } => self.op_index_pool(cx, op)?,
            Op::IndexPoolSelect { .. } => self.op_index_pool_select::<CAPPED>(cx, op)?,
            Op::Conv1dSilu { .. } => self.op_conv1d_silu(cx, op)?,
            Op::ShortConv { .. } => self.op_short_conv(cx, op)?,
            Op::DeltaNet { .. } => self.op_delta_net(cx, op)?,
            Op::Kda { .. } => self.op_kda(cx, op)?,
            Op::Mamba2 { .. } => self.op_mamba2(cx, op)?,
            Op::Penalties { .. } => self.op_penalties(cx, op)?,
            Op::Sample { .. } => self.op_sample(cx, op)?,
            Op::EbSample { .. } => self.op_eb_sample(cx, op)?,
            Op::ExpSparseSoft { .. } => self.op_exp_sparse_soft(cx, op)?,
            Op::SoftmaxLinear { .. } => self.op_softmax_linear(cx, op)?,
            Op::Argmax { .. } => self.op_argmax(cx, op)?,
            Op::ArgmaxProb { .. } => self.op_argmax_prob(cx, op)?,
            Op::MoeSharedExpertAdd { .. } => self.op_moe_shared_expert_add(cx, op)?,
            Op::AttnRes { .. } => self.op_attn_res(cx, op)?,
            Op::MoeFfn { .. } => self.op_moe_ffn::<CAPPED>(cx, op)?,
            Op::MoeRoute { .. } => self.op_moe_route::<CAPPED>(cx, op)?,
            Op::Linear { .. } => self.op_linear::<CAPPED>(cx, op)?,
            Op::WriteKv { .. } => self.op_write_kv(cx, op)?,
            Op::Attention { .. } => self.op_attention(cx, op)?,
            Op::MsaIndexer { .. } => self.op_msa_indexer::<CAPPED>(cx, op)?,
            Op::MsaAttention { .. } => self.op_msa_attention(cx, op)?,
            Op::AttnTemp { .. } => self.op_attn_temp(cx, op)?,
            Op::Ssmax { .. } => self.op_ssmax(cx, op)?,
            Op::HeadGate { .. } => self.op_head_gate(cx, op)?,
            Op::GatherRows { .. } => self.op_gather_rows(cx, op)?,
            Op::Mla { .. } => self.op_mla(cx, op)?,
            Op::LightningIndexer { .. } => {
                if let Some(mask_idx) = cx
                    .fusion
                    .and_then(|f| f.indexer_mask.get(&cx.op_idx).copied())
                {
                    let g = cx.g;
                    let Some(mask_op) = g.ops.get(mask_idx) else {
                        return Err(self.refuse(format!(
                            "cpu backend: op {}: fused indexer_mask lacks its TopkMask",
                            cx.op_idx
                        )));
                    };
                    self.op_indexer_topk_mask::<CAPPED>(cx, op, mask_op)?;
                } else {
                    self.op_lightning_indexer::<CAPPED>(cx, op)?;
                }
            }
            Op::LightningIndexerCand { .. } => self.op_lightning_indexer_cand::<CAPPED>(cx, op)?,
            Op::TopkMask { .. } => self.op_topk_mask(cx, op)?,
            Op::CompressPool { .. } => self.op_compress_pool(cx, op)?,
        }
        Ok(None)
    }
}

/// Borrow two *distinct* elements of a slice as `(&a, &mut b)` — used by `Op::Copy`,
/// `Op::CopyStrided` and `Op::GatherRows` to read the source in place instead of cloning the whole
/// tensor. Panics if `a == b`: the copies handle the aliasing case separately with a temp, and
/// `check_gather_rows` refuses it.
fn borrow_two_mut<T>(v: &mut [T], a: usize, b: usize) -> (&T, &mut T) {
    assert_ne!(a, b, "borrow_two_mut requires distinct indices");
    if a < b {
        let (lo, hi) = v.split_at_mut(b);
        (&lo[a], &mut hi[0])
    } else {
        let (lo, hi) = v.split_at_mut(a);
        (&hi[0], &mut lo[b])
    }
}

/// Validate a widened f32 table/expert index against `0..limit`: rejects negative values, `NaN`,
/// infinities, non-integral floats, and out-of-range indices instead of letting `as usize`
/// silently clamp negatives/`NaN` to `0` or saturate huge values.
fn checked_row_index(raw: f32, limit: usize, ctx: &str) -> std::result::Result<usize, String> {
    if !raw.is_finite() || raw < 0.0 || raw.fract() != 0.0 {
        return Err(format!("{ctx}: invalid index {raw}"));
    }
    let v = raw as f64;
    if v >= limit as f64 {
        return Err(format!("{ctx}: index {raw} is past {limit} rows"));
    }
    let idx = v as usize;
    if idx >= limit {
        return Err(format!("{ctx}: index {idx} is past {limit} rows"));
    }
    Ok(idx)
}
