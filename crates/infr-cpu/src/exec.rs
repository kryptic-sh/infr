//! The graph interpreter: the walk over a graph and the dispatch of each op to its family.

use super::*;

mod misc;
mod moe;
mod norm_rope;
mod recurrent;
mod sample;

pub use moe::q4k_expert_repack_available;

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl CpuBackend {
    /// The graph interpreter, compiled once per `CAP` (`crate::simd`): every SIMD dispatch in it
    /// takes `::<CAP>`, so the uncapped compilation decides the kernel tier from the CPU's
    /// features alone (a constant on a build that has them) and the capped one asks the
    /// `kernels.cpu.max_tier` ceiling at every dispatch, on every thread.
    pub(super) fn execute_with<const CAP: bool>(
        &self,
        plan: &dyn Plan,
        bindings: &Bindings,
    ) -> Result<()> {
        let g = &plan
            .as_any()
            .downcast_ref::<GraphPlan>()
            .expect("cpu backend: plan is not a GraphPlan")
            .graph;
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
        // The f32 dots' compilation, chosen once for the whole graph and copied into every op's
        // loops (`kernels::Dots`).
        let dots = Dots::resolve::<CAP>();

        // The op loop runs on this thread, which takes a share of every pool job: give it the
        // pool's placement for the walk. A graph with a Linear is about to use the pool, so it is
        // built here if it does not exist yet; one without leaves an unbuilt pool unbuilt (the
        // scan is once per walk, not per op).
        let pool_in_use =
            self.pool.get().is_some() || g.ops.iter().any(|op| matches!(op, Op::Linear { .. }));
        let _placed = pool_in_use.then(|| self.pool().place_caller()).flatten();
        #[cfg(test)]
        tests::EXEC_PLACEMENT.set(infr_plat::cpu::current_placement());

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
                    let buf = bindings.get(id).expect("cpu backend: unbound Input");
                    let bytes = cpu_buf(buf).read();
                    vals[i] = bytes_to_f32(&bytes, decl.desc.dtype);
                }
                // A Weight (lazily dequantized in `weight()`) or an in-place KV Input.
                Provision::Skip => {}
            }
        }

        // The knobs this interpreter loop consults, read ONCE off the backend's config: the loop
        // below runs them per op (`reference`) or per MoeFfn op (`moe_counts`), so a resolve per
        // iteration would be a cost the env reads never had either.
        // The shared predicate (`INFR_PROF_OPS` or `INFR_PROF_OPS`, ANDed with warmup suppression) —
        // this backend used to read `prof.prof_ops` alone, so a bench that suppressed profiling
        // around its untimed warmup still got that forward in the table.
        let prof_ops = infr_core::prof::enabled(&self.cfg.prof);
        let reference = self.cfg.kernels.cpu.reference;
        // The emulated reference's table, read at this graph's phase and id; a graph whose ops
        // the table does not file is refused here, before anything runs.
        let emu = match &self.emulation {
            Some(e) => {
                let phase = if self.decode_phase.load(std::sync::atomic::Ordering::Relaxed) {
                    infr_core::precision::Phase::Decode
                } else {
                    infr_core::precision::Phase::Prefill
                };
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
        // recorded at the top of the NEXT iteration (and after the loop for the last op), so an
        // arm that `continue`s out of the match is still covered.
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
        for (op_idx, op) in g.ops.iter().enumerate() {
            if let Some(tap) = hash_tap.as_mut() {
                if let Some(prev) = op_idx.checked_sub(1) {
                    tap.record(g, prev, &g.ops[prev], true, |id| tap_hash(&vals, id));
                }
                tap.record(g, op_idx, op, false, |id| tap_hash(&vals, id));
            }
            // Make every PAGED weight this op reads resident, and hold it resident for the op's
            // whole body. This is the one fallible point in the interpreter, which is exactly why
            // it is here and not inside `CpuBuffer::read`: that returns a view, not a `Result`, so
            // an I/O failure there could only panic. The guards drop at the end of the iteration.
            // Empty (and free) for a model with no paged weights, which is every model until
            // `paging.dram` is set.
            let _pins = self.pin_op_weights(op, g, bindings)?;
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
                dots,
                emu,
                op_idx,
                reference,
                prof_ops,
                moe_counts,
                moe_counts_dump,
            };
            if !self.exec_op::<CAP>(cx, op)? {
                continue;
            }
            if let Some(t0) = __t0 {
                let e = op_times
                    .entry(infr_core::prof::op_label(op, g))
                    .or_insert((0, 0.0));
                e.0 += 1;
                e.1 += t0.elapsed().as_secs_f64();
            }
        }
        if let Some(mut tap) = hash_tap {
            if let Some(last) = g.ops.len().checked_sub(1) {
                tap.record(g, last, &g.ops[last], true, |id| tap_hash(&vals, id));
            }
            tap.finish()?;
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
            if let Some(buf) = bindings.get(id) {
                let mut d = cpu_buf(buf).owned();
                d.copy_from_slice(bytemuck::cast_slice(&vals[id.0 as usize]));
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
    ) -> impl Fn(TensorId) -> Arc<Vec<f32>> + Copy + 'a {
        move |id: TensorId| -> Arc<Vec<f32>> {
            let buf = bindings.get(id).expect("cpu backend: unbound Weight");
            let key = (cpu_buf(buf).uid, g.desc(id).dtype);
            if let Some(w) = self.weight_cache.lock().unwrap().get(&key) {
                return w.clone();
            }
            let bytes = cpu_buf(buf).read();
            self.cached_weight(key, &bytes)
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

    /// Run ONE graph op over `cx`. `Ok(false)` when the op is done but not to be timed: the
    /// `Linear` routes that leave early, whose time the per-op profile does not count.
    fn exec_op<const CAP: bool>(&self, cx: ExecCtx<'_>, op: &Op) -> Result<bool> {
        match op {
            Op::GatedAct { .. } => return self.op_gated_act(cx, op).map(|()| true),
            Op::GatedActFused { .. } => return self.op_gated_act_fused(cx, op).map(|()| true),
            Op::Add { .. } => return self.op_add(cx, op).map(|()| true),
            Op::AddBias { .. } => return self.op_add_bias(cx, op).map(|()| true),
            Op::Scale { .. } => return self.op_scale(cx, op).map(|()| true),
            Op::MulVec { .. } => return self.op_mul_vec(cx, op).map(|()| true),
            Op::Hadamard { .. } => return self.op_hadamard(cx, op).map(|()| true),
            Op::Softcap { .. } => return self.op_softcap(cx, op).map(|()| true),
            Op::EmbedGather { .. } => return self.op_embed_gather(cx, op).map(|()| true),
            Op::GatherI32 { .. } => return self.op_gather_i32(cx, op).map(|()| true),
            Op::Copy { .. } => return self.op_copy(cx, op).map(|()| true),
            Op::CopyStrided { .. } => return self.op_copy_strided(cx, op).map(|()| true),
            Op::RmsNorm { .. } => return self.op_rms_norm(cx, op).map(|()| true),
            Op::RmsNormAdd { .. } => return self.op_rms_norm_add(cx, op).map(|()| true),
            Op::LayerNorm { .. } => return self.op_layer_norm(cx, op).map(|()| true),
            Op::Softmax { .. } => return self.op_softmax(cx, op).map(|()| true),
            Op::QkNorm { .. } => return self.op_qk_norm(cx, op).map(|()| true),
            Op::GatedRmsNorm { .. } => return self.op_gated_rms_norm(cx, op).map(|()| true),
            Op::Rope { .. } => return self.op_rope(cx, op).map(|()| true),
            Op::QkNormRope { .. } => return self.op_qk_norm_rope(cx, op).map(|()| true),
            Op::HyperConnectMix { .. } => return self.op_hyper_connect_mix(cx, op).map(|()| true),
            Op::HyperConnectPre { .. } => return self.op_hyper_connect_pre(cx, op).map(|()| true),
            Op::HyperConnectPost { .. } => {
                return self.op_hyper_connect_post(cx, op).map(|()| true)
            }
            Op::Conv1dSilu { .. } => return self.op_conv1d_silu(cx, op).map(|()| true),
            Op::ShortConv { .. } => return self.op_short_conv(cx, op).map(|()| true),
            Op::DeltaNet { .. } => return self.op_delta_net(cx, op).map(|()| true),
            Op::Sample { .. } => return self.op_sample(cx, op).map(|()| true),
            Op::Argmax { .. } => return self.op_argmax(cx, op).map(|()| true),
            Op::ArgmaxProb { .. } => return self.op_argmax_prob(cx, op).map(|()| true),
            Op::MoeSharedExpertAdd { .. } => {
                return self.op_moe_shared_expert_add(cx, op).map(|()| true)
            }
            Op::MoeFfn { .. } => return self.op_moe_ffn::<CAP>(cx, op).map(|()| true),
            Op::MoeRoute { .. } => return self.op_moe_route::<CAP>(cx, op).map(|()| true),
            _ => {}
        }
        let ExecCtx {
            g,
            bindings,
            vals,
            rc,
            dots,
            emu,
            op_idx,
            reference,
            ..
        } = cx;
        let weight = self.weight_reader(g, bindings);
        let linear_emu = self.linear_emu_reader(emu);
        let attn_emu = self.attn_emu_reader(emu);
        let emu_err = self.emu_err_mapper();
        let min_err = |op_idx: usize| self.min_err_mapper(op_idx);
        match *op {
            Op::Linear {
                x,
                weight: w,
                dst,
                m,
                in_f,
                out_f,
                w_off,
            } => {
                let (m, in_f, out_f) = (m as usize, in_f as usize, out_f as usize);
                let xs = &vals[x.0 as usize];
                // Stream the (row-major [out_f, in_f]) weight one row at a time straight from the
                // mmap, dequantizing inside the dot — no full f32 materialization. GGUF rows are
                // block-aligned, so each row is an equal `bytes/out_f` slice. Output rows are
                // independent → fan out over the 32 cores with rayon.
                let buf = bindings.get(w).expect("cpu backend: unbound Weight");
                let bytes = cpu_buf(buf).read();
                let dt = g.desc(w).dtype;
                // `w_off` (elements, row-aligned) selects a projection's rows inside a
                // CONCATENATED weight (fused QKV): total rows = declared numel / in_f.
                let total_rows = g.desc(w).numel() / in_f;
                let bpr = bytes.len() / total_rows; // bytes per weight row
                let row0 = w_off as usize / in_f;
                let wbytes: &[u8] = &bytes[row0 * bpr..(row0 + out_f) * bpr];
                let mut out = rc.for_overwrite(m * out_f);
                // The test tap (`linear_tap`): the rows it wants, `None` when it is off.
                let tap_rows = linear_tap::wanted(m);
                let tap = |out: &[f32]| {
                    if let Some(rows) = &tap_rows {
                        self.tap_linear(op_idx, dt, wbytes, bpr, xs, out, m, in_f, out_f, rows);
                    }
                };
                // REFERENCE mode (see `CpuBackend::reference`): decode the weight row to f32 and
                // take a plain f32 dot, so the ONLY error is the weight's own quantization —
                // the int8-activation kernels below carry ~4e-3 relative error, which flips
                // greedy tokens at Q2_K. The float dtypes already take an exact dot, so they
                // stay on their (identical, faster) production arms.
                // An emulated reference (`CpuBackend::reference_emulating`) takes this arm for
                // every dtype its table rounds anything for, and for every dtype under a
                // non-default `SumOrder`.
                let lemu = linear_emu(op_idx, Part::Whole)?;
                let kernel_arm = match emu {
                    Some((e, phase, id, forward)) => e
                        .int8_arm(phase, id, forward, op_idx as u32, lemu)
                        .map_err(min_err(op_idx))?,
                    None => None,
                };
                let order = emu.map(|(e, ..)| e.sum_order());
                let reversed = order == Some(emulation::SumOrder::Reversed);
                // Any other non-default order sums through `SumOrder::explicit_dot`.
                let explicit = order.filter(|o| o.is_explicit());
                if let Some(arm) = kernel_arm {
                    arm.linear(
                        self.pool(),
                        dt,
                        (wbytes, bpr),
                        xs,
                        (m, in_f, out_f),
                        &mut out,
                    )
                    .map_err(min_err(op_idx))?;
                    tap(&out);
                    rc.set(vals, dst.0 as usize, out);
                    return Ok(false);
                }
                if reference
                    && (!matches!(dt, DType::F32 | DType::F16 | DType::Bf16)
                        || !lemu.is_identity(dt)
                        || reversed
                        || explicit.is_some())
                {
                    let emu_xs = lemu.activations(dt, in_f, xs).map_err(emu_err)?;
                    let xd: &[f32] = emu_xs.as_deref().unwrap_or(xs);
                    // `SumOrder::Reversed`: the same dot over both operands reversed along K.
                    let xd_rev: Option<Vec<f32>> = reversed.then(|| {
                        xd.chunks_exact(in_f)
                            .flat_map(|x| x.iter().rev().copied())
                            .collect()
                    });
                    let xd: &[f32] = xd_rev.as_deref().unwrap_or(xd);
                    let min_corr = lemu
                        .min_corrections(dt, in_f, xs)
                        .map_err(min_err(op_idx))?;
                    let mut out_t = rc.zeroed(out_f * m);
                    self.pool().for_chunks_mut(&mut out_t, m, 8, &|o, chunk| {
                        let row = &wbytes[o * bpr..o * bpr + bpr];
                        let mut wf = bytes_to_f32(row, dt);
                        lemu.round_weights(&mut wf);
                        if reversed {
                            wf.reverse();
                        }
                        for r in 0..m {
                            let xr = &xd[r * in_f..r * in_f + in_f];
                            chunk[r] = match explicit {
                                Some(o) => o.explicit_dot(&wf, xr).expect("an explicit order"),
                                None => dots.dot(&wf, xr),
                            };
                        }
                        if let Some(c) = &min_corr {
                            emulation::add_min_term(dt, row, in_f, c, chunk);
                        }
                    });
                    self.pool().for_chunks_mut(&mut out, out_f, 1, &|r, orow| {
                        for (o, dst) in orow.iter_mut().enumerate() {
                            *dst = out_t[o * m + r];
                        }
                    });
                    rc.give(out_t);
                    tap(&out);
                    rc.set(vals, dst.0 as usize, out);
                    return Ok(false);
                }
                // One token (decode) is the hot path. Dispatch on the weight dtype to the fastest
                // per-row kernel: integer Q8×Q4_K/Q6_K dots (quantize the activation once), direct
                // f16/bf16/f32 dots, else fall back to dequant-to-f32 + dot. All fan out over rows.
                if m == 1 {
                    let xrow = &xs[..in_f];
                    // Q8_0 is a NATIVE 32-block weight, so its `in_f` can be a multiple of 32
                    // but not 256 (e.g. gemma3-1b's 1152-dim projections). The 256-superblock
                    // Q8 activation path silently drops the sub-256 tail, so route those to the
                    // native 32-block Q8x32 kernel instead. Every other quant routed through Q8
                    // has a 256-element weight block, so its `in_f` is always 256-aligned.
                    let q8_0_blk32 = dt == DType::Q8_0 && !in_f.is_multiple_of(256);
                    let q8 = (matches!(
                        dt,
                        DType::Q4K
                            | DType::Q6K
                            | DType::Q8_0
                            | DType::Q5K
                            | DType::Iq4Xs
                            | DType::Iq2S
                            | DType::Iq2Xs
                            | DType::Iq2Xxs
                            | DType::Iq1S
                            | DType::Iq1M
                            | DType::Iq3S
                            | DType::Iq3Xxs
                            | DType::Q2K
                            | DType::Q3K
                            | DType::Tq2_0
                            | DType::Tq1_0
                    ) && !q8_0_blk32)
                        .then(|| quantize_q8(xrow));
                    // The native-32-block formats (and sub-256 Q8_0) use the 32-element int8
                    // activation (Q8x32), not the 256-superblock Q8; quantize the single
                    // activation row once. Each of them runs the SAME batch kernel prefill
                    // runs ([`blk32_batch`], so the same whole-block guard), on a one-row
                    // batch, so a row's result does not depend on how many rows share its
                    // `Op::Linear`.
                    let blk32 = blk32_batch::<CAP>(dt, in_f, q8_0_blk32);
                    let q8_32: Option<[Q8x32; 1]> = blk32.is_some().then(|| [quantize_q8_32(xrow)]);
                    // Rows per claimed task: enough tasks for every thread to take two,
                    // but no smaller than `DECODE_ROWS_MIN` (per-row claims would be all
                    // cursor contention) nor larger than `DECODE_ROWS_MAX`.
                    let grain = (out_f / (2 * self.pool().threads()))
                        .clamp(DECODE_ROWS_MIN, DECODE_ROWS_MAX);
                    self.pool().for_chunks_mut(&mut out, 1, grain, &|o, dst_o| {
                        let row = &wbytes[o * bpr..o * bpr + bpr];
                        // The int8 kernels on the 256-element activation: the dense dot,
                        // plus the sparse part's for a row that has one (`vec_dot_hi`).
                        if let Some(q) = q8.as_ref() {
                            let dense = vec_dot_q8_any::<CAP>(dt, row, q, in_f);
                            dst_o[0] = if q.hi.is_empty() {
                                dense
                            } else {
                                dense + vec_dot_hi(dt, row, q, in_f)
                            };
                            return;
                        }
                        if let (Some(kernel), Some(q)) = (blk32, q8_32.as_ref()) {
                            kernel(row, q, in_f, dst_o);
                            return;
                        }
                        dst_o[0] = match dt {
                            DType::F32 => dots.dot(&f32_row(row), xrow),
                            DType::F16 => dots.dot_f16(row, xrow),
                            DType::Bf16 => dots.dot_bf16(row, xrow),
                            _ => dots.dot(&bytes_to_f32(row, dt), xrow),
                        };
                    });
                } else {
                    // PREFILL (m > 1): parallelize over output rows (one weight row per task).
                    // For quant types, use the batched dot kernels: the weight row is decoded
                    // ONCE per output row (inside the batch fn), then the integer dot is
                    // repeated across all m token activations — amortising the expensive
                    // nibble/bit unpacking that the single-token path was redoing m times.
                    //
                    // Layout: out[r * out_f + o].  We accumulate into a transposed buffer
                    // out_t[o * m + r] (contiguous in o-major order) so each parallel chunk
                    // owns a contiguous slice of m floats, then scatter into out at the end.
                    // Parallel: at m=256 canvas rows this collect was ~0.7 ms of SERIAL work
                    // per Linear (31 threads idle) — rows are independent, order preserved by
                    // the indexed collect, bit-identical.
                    // Q8_0 is a native 32-block weight: a sub-256 `in_f` (e.g. gemma3-1b's
                    // 1152-dim projections) must take the 32-block Q8x32 path below, not the
                    // 256-superblock Q8 batch kernel (which drops the sub-256 tail). Skip
                    // building the wasteful 256-block activation in that case.
                    let q8_0_blk32 = dt == DType::Q8_0 && !in_f.is_multiple_of(256);
                    let q8s: Vec<Q8> = if !q8_0_blk32
                        && matches!(
                            dt,
                            DType::Q4K
                                | DType::Q6K
                                | DType::Q8_0
                                | DType::Q5K
                                | DType::Iq4Xs
                                | DType::Iq2S
                                | DType::Iq2Xs
                                | DType::Iq2Xxs
                                | DType::Iq1S
                                | DType::Iq1M
                                | DType::Iq3S
                                | DType::Iq3Xxs
                                | DType::Q2K
                                | DType::Q3K
                                | DType::Tq2_0
                                | DType::Tq1_0
                        ) {
                        self.pool()
                            .collect(m, &|r| quantize_q8(&xs[r * in_f..r * in_f + in_f]))
                    } else {
                        Vec::new()
                    };
                    // AVX-512 VNNI: Q4_K, Q5_K and Q6_K run the packed 8-row GEMM straight
                    // into the row-major output, with no o-major temp to transpose after.
                    let packed = linear_packed_ok::<CAP>(dt, in_f, out_f, m);
                    #[cfg(test)]
                    let packed =
                        packed && !self.per_row_only.load(std::sync::atomic::Ordering::Relaxed);
                    if packed {
                        #[cfg(target_arch = "x86_64")]
                        self.linear_packed::<CAP>(dt, wbytes, in_f, out_f, &q8s, &mut out);
                        #[cfg(not(target_arch = "x86_64"))]
                        unreachable!("linear_packed_ok is false off x86_64");
                    } else {
                        let mut out_t = rc.zeroed(out_f * m);
                        let tiling = self.tiling();
                        // One weight row per unit: the per-row batch kernels' blocking.
                        let per_row = |token_bytes: usize| {
                            tiling.blocks_for(
                                "per-row batch",
                                dt,
                                prefill::Shape {
                                    units: out_f,
                                    unit_rows: 1,
                                    unit_bytes: bpr,
                                    token_bytes,
                                    tile: 1,
                                    kernel: prefill::Kernel::Fixed,
                                    m,
                                },
                            )
                        };
                        let row = |o: usize| &wbytes[o * bpr..o * bpr + bpr];
                        // For Q4_K, use 8-row tiling: each unit is 8 consecutive output rows,
                        // and the kernel loads the Q8 activation zmm ONCE per (block,
                        // nibble-pair), reusing it across all 8 weight rows. This is 4× less
                        // activation traffic than the 2-row path and 8× less than the
                        // single-row path. Remainder rows (out_f % 8) fall through to the
                        // 2-row tile then the 1-row batch.
                        // The 8- and 2-row Q4_K tiles share the activation loads across
                        // their rows only at AVX-512; below it they are the per-row batch
                        // kernel per row, so Q4_K takes the per-row route below instead: the
                        // decode-once kernels at AVX2, the batch kernel at the scalar tier
                        // and off x86-64.
                        #[cfg(target_arch = "x86_64")]
                        let q4k_tiles = dt == DType::Q4K && simd::avx512::<CAP>();
                        #[cfg(not(target_arch = "x86_64"))]
                        let q4k_tiles = false;
                        if q4k_tiles && out_f >= 8 {
                            let groups8 = out_f / 8;
                            let rem = out_f % 8;
                            let (g8_t, rest_t) = out_t.split_at_mut(groups8 * 8 * m);
                            let b8 = tiling.blocks_for(
                                "Q4_K 8-row tile",
                                dt,
                                prefill::Shape {
                                    units: groups8,
                                    unit_rows: 8,
                                    unit_bytes: 8 * bpr,
                                    token_bytes: q8s[0].bytes(),
                                    tile: 1,
                                    kernel: prefill::Kernel::Fixed,
                                    m,
                                },
                            );
                            prefill::for_blocks_mut(self.pool(), g8_t, m, 8, b8, &|g, t, dc| {
                                let o = g * 8;
                                let mut outs = dc.chunks_mut(m).map(|c| &mut c[t.clone()]);
                                let outs: [&mut [f32]; 8] =
                                    std::array::from_fn(|_| outs.next().expect("8 rows"));
                                vec_dot_q4k_batch8::<CAP>(
                                    std::array::from_fn(|i| row(o + i)),
                                    &q8s[t.clone()],
                                    in_f,
                                    outs,
                                );
                            });
                            // Remainder: up to 7 rows → 2-row pairs, then at most 1 odd tail.
                            let pairs_rem = rem / 2;
                            let (g2_t, odd_t) = rest_t.split_at_mut(pairs_rem * 2 * m);
                            if pairs_rem > 0 {
                                self.pool().for_chunks_mut(g2_t, 2 * m, 1, &|pair, dc| {
                                    let o = groups8 * 8 + pair * 2;
                                    let (chunk_a, chunk_b) = dc.split_at_mut(m);
                                    vec_dot_q4k_batch2::<CAP>(
                                        row(o),
                                        row(o + 1),
                                        &q8s,
                                        in_f,
                                        chunk_a,
                                        chunk_b,
                                    );
                                });
                            }
                            if rem % 2 != 0 {
                                vec_dot_q4k_batch::<CAP>(row(out_f - 1), &q8s, in_f, odd_t);
                            }
                        } else if q4k_tiles && out_f >= 2 {
                            // Small out_f < 8: fall back to 2-row tile.
                            let pairs = out_f / 2;
                            let (even_t, odd_t) = out_t.split_at_mut(pairs * 2 * m);
                            self.pool().for_chunks_mut(even_t, 2 * m, 1, &|pair, dc| {
                                let o = pair * 2;
                                let (chunk_a, chunk_b) = dc.split_at_mut(m);
                                vec_dot_q4k_batch2::<CAP>(
                                    row(o),
                                    row(o + 1),
                                    &q8s,
                                    in_f,
                                    chunk_a,
                                    chunk_b,
                                );
                            });
                            if out_f % 2 != 0 {
                                vec_dot_q4k_batch::<CAP>(row(out_f - 1), &q8s, in_f, odd_t);
                            }
                        } else if let Some(kernel) = blk32_batch::<CAP>(dt, in_f, q8_0_blk32) {
                            // The native-32-block weights, and Q8_0 with a sub-256 `in_f`
                            // (whose tail the 256-superblock kernel would drop), on the
                            // Q8x32 activation.
                            let q8s32: Vec<Q8x32> = self
                                .pool()
                                .collect(m, &|r| quantize_q8_32(&xs[r * in_f..r * in_f + in_f]));
                            if !self.linear_rows::<CAP>(dt, in_f, &[], &q8s32, &row, &mut out_t) {
                                let b = per_row(q8s32[0].bytes());
                                prefill::for_blocks_mut(
                                    self.pool(),
                                    &mut out_t,
                                    m,
                                    1,
                                    b,
                                    &|o, t, c| {
                                        kernel(row(o), &q8s32[t.clone()], in_f, &mut c[t]);
                                    },
                                );
                            }
                        } else if !self.linear_rows::<CAP>(dt, in_f, &q8s, &[], &row, &mut out_t) {
                            let token_bytes = q8s.first().map_or(4 * in_f, Q8::bytes);
                            let b = per_row(token_bytes);
                            prefill::for_blocks_mut(
                                self.pool(),
                                &mut out_t,
                                m,
                                1,
                                b,
                                &|o, t, c| {
                                    let (row, chunk) = (row(o), &mut c[t.clone()]);
                                    // Only the int8 arms take `q`: the float ones run on `xs`, and
                                    // `q8s` is empty for them.
                                    let q = || &q8s[t.clone()];
                                    let x = |r: usize| &xs[r * in_f..r * in_f + in_f];
                                    match dt {
                                        DType::Q4K => {
                                            vec_dot_q4k_batch::<CAP>(row, q(), in_f, chunk)
                                        }
                                        DType::Q6K => {
                                            vec_dot_q6k_batch::<CAP>(row, q(), in_f, chunk)
                                        }
                                        DType::Q8_0 => {
                                            vec_dot_q8_0_batch::<CAP>(row, q(), in_f, chunk)
                                        }
                                        DType::Q5K => {
                                            vec_dot_q5k_batch::<CAP>(row, q(), in_f, chunk)
                                        }
                                        DType::Q2K => {
                                            vec_dot_q2k_batch::<CAP>(row, q(), in_f, chunk)
                                        }
                                        DType::Q3K => {
                                            vec_dot_q3k_batch::<CAP>(row, q(), in_f, chunk)
                                        }
                                        DType::Iq4Xs => {
                                            vec_dot_iq4xs_batch::<CAP>(row, q(), in_f, chunk)
                                        }
                                        DType::Iq2S => vec_dot_iq2s_batch(row, q(), in_f, chunk),
                                        DType::Iq2Xs => vec_dot_iq2xs_batch(row, q(), in_f, chunk),
                                        DType::Iq2Xxs => {
                                            vec_dot_iq2xxs_batch(row, q(), in_f, chunk)
                                        }
                                        DType::Iq1S => vec_dot_iq1s_batch(row, q(), in_f, chunk),
                                        DType::Iq1M => vec_dot_iq1m_batch(row, q(), in_f, chunk),
                                        DType::Iq3S => vec_dot_iq3s_batch(row, q(), in_f, chunk),
                                        DType::Iq3Xxs => {
                                            vec_dot_iq3xxs_batch(row, q(), in_f, chunk)
                                        }
                                        DType::Tq2_0 => vec_dot_tq2_0_batch(row, q(), in_f, chunk),
                                        DType::Tq1_0 => vec_dot_tq1_0_batch(row, q(), in_f, chunk),
                                        DType::F32 => {
                                            let w32 = f32_row(row);
                                            for (dst, r) in chunk.iter_mut().zip(t.clone()) {
                                                *dst = dots.dot(&w32, x(r));
                                            }
                                        }
                                        DType::F16 => {
                                            for (dst, r) in chunk.iter_mut().zip(t.clone()) {
                                                *dst = dots.dot_f16(row, x(r));
                                            }
                                        }
                                        DType::Bf16 => {
                                            for (dst, r) in chunk.iter_mut().zip(t.clone()) {
                                                *dst = dots.dot_bf16(row, x(r));
                                            }
                                        }
                                        _ => {
                                            // Dequant the weight row once per token block.
                                            let wf = bytes_to_f32(row, dt);
                                            for (dst, r) in chunk.iter_mut().zip(t.clone()) {
                                                *dst = dots.dot(&wf, x(r));
                                            }
                                        }
                                    }
                                },
                            );
                        }
                        // The sparse activation parts (empty `q8s` on the 32-block and float
                        // routes, so nothing runs there).
                        self.add_hi(dt, wbytes, bpr, in_f, &q8s, &mut out_t);
                        // Transpose out_t[o * m + r] → out[r * out_f + o], parallel over the m output
                        // rows (each gathers its out_f values from the o-major temp). The serial
                        // version was ~20% of the matvec at large out_f × m.
                        self.pool().for_chunks_mut(&mut out, out_f, 1, &|r, orow| {
                            for (o, dst) in orow.iter_mut().enumerate() {
                                *dst = out_t[o * m + r];
                            }
                        });
                        rc.give(out_t);
                    }
                }
                tap(&out);
                rc.set(vals, dst.0 as usize, out);
            }
            Op::WriteKv {
                src,
                cache,
                rows,
                row_stride,
                pos,
            } => {
                let (rows, rs, pos) = (rows as usize, row_stride as usize, pos as usize);
                // The emulated reference stores the source as the GPU's store read it: the
                // f16 a fused RoPE wrote, say, rather than the f32 this graph holds.
                let kv_round = emu.map_or(
                    infr_core::precision::Round::None,
                    |(e, phase, id, forward)| e.kv_source(phase, id, forward, op_idx as u32),
                );
                let rounded: Vec<f32>;
                let s: &[f32] = match kv_round {
                    infr_core::precision::Round::None => &vals[src.0 as usize],
                    r => {
                        rounded = vals[src.0 as usize]
                            .iter()
                            .map(|&v| infr_core::emulate::round(r, v))
                            .collect();
                        &rounded
                    }
                };
                // Write the new row(s) straight into the persistent KV buffer — only `rows` rows
                // touched, not the whole `max_ctx`-sized cache. The cache dtype (f16 to match the
                // GPU and halve memory, or f32) is read from the graph; cast on write.
                let buf = bindings.get(cache).expect("cpu backend: unbound KV cache");
                let mut d = cpu_buf(buf).owned();
                // SWA ring cache: position p lands at row p % cap_rows — the ring only ever
                // recycles rows whose positions the sliding-window mask already excludes (see
                // the seam runner's ring sizing), so this is exact. A write crossing the wrap
                // splits into two contiguous segments `(src_row, dst_row, n_rows)`; on a
                // full-context cache pos < cap_rows and segment 0 is the old single write.
                let cap_rows = g.desc(cache).numel() / rs.max(1);
                let pos_r = if cap_rows > 0 { pos % cap_rows } else { pos };
                let segs: [(usize, usize, usize); 2] = if cap_rows > 0 && pos_r + rows > cap_rows {
                    let r1 = cap_rows - pos_r;
                    [(0, pos_r, r1), (r1, 0, rows - r1)]
                } else {
                    [(0, pos_r, rows), (0, 0, 0)]
                };
                for &(sr, dr, nr) in segs.iter().filter(|&&(_, _, nr)| nr > 0) {
                    let s = &s[sr * rs..sr * rs + nr * rs];
                    let base = dr * rs;
                    let n = nr * rs;
                    match g.desc(cache).dtype {
                        DType::F16 => {
                            let df: &mut [u16] = bytemuck::cast_slice_mut(&mut d);
                            dots.f16_from_f32(&mut df[base..base + n], &s[..n]);
                        }
                        DType::Q8_0 => {
                            // `base`/`n` are element counts and rows are 32-aligned (the runner
                            // gates on it), so blocks never straddle a write.
                            debug_assert!(base % 32 == 0 && n % 32 == 0);
                            let off = base / 32 * 34;
                            crate::kvquant::quantize_q8_0_row(
                                &s[..n],
                                &mut d[off..off + n / 32 * 34],
                            );
                        }
                        DType::Bf16 => {
                            let df: &mut [u16] = bytemuck::cast_slice_mut(&mut d);
                            for i in 0..n {
                                df[base + i] = half::bf16::from_f32(s[i]).to_bits();
                            }
                        }
                        dt @ (DType::Turbo2 | DType::Turbo3 | DType::Turbo4) => {
                            // TurboQuant: each 128-elem group (a head_dim slice) → one block
                            // (L2-norm + WHT + 2/3/4-bit PolarQuant). base/n are 128-aligned (the
                            // runner gates head_dim%128), so blocks never straddle a write.
                            debug_assert!(base % 128 == 0 && n % 128 == 0);
                            let bb = crate::turbo::block_bytes(dt);
                            let blk0 = base / 128;
                            for b in 0..n / 128 {
                                let off = (blk0 + b) * bb;
                                crate::turbo::quantize_block(
                                    dt,
                                    &s[b * 128..b * 128 + 128],
                                    &mut d[off..off + bb],
                                );
                            }
                        }
                        dt if crate::kvquant::supported(dt) => {
                            // Mainline low-bit KV quants (q4_0/q4_1/q5_0/q5_1/iq4_nl): quantize the
                            // f32 activations into 32-elem blocks. base/n are 32-aligned (kv_align_ok).
                            debug_assert!(base % 32 == 0 && n % 32 == 0);
                            let bb = infr_gguf::nbytes(dt, 32);
                            let off = (base / 32) * bb;
                            crate::kvquant::quantize_row(
                                dt,
                                &s[..n],
                                &mut d[off..off + n / 32 * bb],
                            );
                        }
                        _ => {
                            let df: &mut [f32] = bytemuck::cast_slice_mut(&mut d);
                            df[base..base + n].copy_from_slice(&s[..n]);
                        }
                    }
                }
            }
            Op::Attention {
                q,
                k_cache,
                v_cache,
                dst,
                rows,
                kv_len,
                n_head,
                n_kv,
                head_dim,
                scale,
                mask,
                pos,
                sinks,
                key_bias,
                comp,
            } => {
                if let Err(e) = infr_core::graph::check_attention(g, op) {
                    panic!("cpu backend: {e}");
                }
                op_tap::record(op_tap::TappedOp::Attention { rows });
                let (rows, kv_len, nh, nkv, hd) = (
                    rows as usize,
                    kv_len as usize,
                    n_head as usize,
                    n_kv as usize,
                    head_dim as usize,
                );
                // The emulated reference rounds Q, K and V as the GPU kernel read them.
                let attn = attn_emu(op_idx)?;
                let q_rounded: Vec<f32>;
                let qs: &[f32] = if attn.q == infr_core::precision::Round::None {
                    &vals[q.0 as usize]
                } else {
                    q_rounded = {
                        let mut r = vals[q.0 as usize].clone();
                        attn_emu::AttnEmu::round(attn.q, &mut r);
                        r
                    };
                    &q_rounded
                };
                // K/V live in their persistent buffers (f32); borrow them — attention reads only
                // the first `kv_len` rows, never the whole `max_ctx` cache.
                let kbuf = bindings.get(k_cache).expect("cpu backend: unbound k_cache");
                let vbuf = bindings.get(v_cache).expect("cpu backend: unbound v_cache");
                // `k_cache` and `v_cache` stay locked while `comp.cache` and `sinks` are read
                // below; refuse any owned-buffer alias before taking either guard so a second
                // lock on the same non-reentrant mutex cannot deadlock.
                let comp_buf = comp.map(|c| {
                    bindings
                        .get(c.cache)
                        .expect("cpu backend: unbound compressed cache")
                });
                let sinks_buf =
                    sinks.map(|s| bindings.get(s).expect("cpu backend: unbound Weight"));
                let attn_others = [("comp.cache", comp_buf), ("sinks", sinks_buf)];
                check_relock("Op::Attention", ("k_cache", kbuf), &attn_others)
                    .map_err(|m| self.refuse(m))?;
                check_relock("Op::Attention", ("v_cache", vbuf), &attn_others)
                    .map_err(|m| self.refuse(m))?;
                // The valid KV rows, as f32 or read in place. K and V pick their cache dtype
                // INDEPENDENTLY (f16 matches the GPU's f16 KV; Q8_0 blocks dequant via
                // y = d*q) — the inner dot then runs in f32 either way.
                //
                // SWA ring cache: the cache holds only `cap_rows` rows (window + ubatch — see
                // the seam runner's ring sizing) and position j lives at row j % cap_rows.
                // The ring only ever recycles rows whose positions the sliding-window mask
                // (`lo`) already excludes, so the mapping is exact; on a full-context cache
                // kv_len <= cap_rows and everything below is the old identity indexing.
                let cap_rows = g.desc(k_cache).numel() / (nkv * hd).max(1);
                let need = kv_len.min(cap_rows) * nkv * hd;
                // An f16 or f32 side that is not rounded is read where it lies: widening the
                // whole prefix to f32 on every call costs more than the dots that read it.
                // The emulation's rows (`needs_rows`) work on materialized f32, and so does
                // every other dtype.
                let in_place = |cache: TensorId, round| {
                    self.attn_kv_in_place
                        && !attn.needs_rows()
                        && round == infr_core::precision::Round::None
                        && attn_kv::KvRows::readable_in_place(g.desc(cache).dtype)
                };
                let (k_in_place, v_in_place) =
                    (in_place(k_cache, attn.k), in_place(v_cache, attn.v));
                // A read guard is held across the attention only for a side read in place, and
                // one at a time per buffer: an owned buffer's guard is a non-reentrant mutex,
                // and a cache that serves as both K and V (deepseek4, whose attention reads its
                // K rows as V) binds one buffer to both sides, as can two tensors. Such a pair
                // is materialized when they are distinct tensors (each read then drops its
                // guard) and shares K's guard when it is one tensor.
                let same_owned_buffer = v_cache != k_cache
                    && matches!(cpu_buf(kbuf).store, CpuStore::Owned(_))
                    && cpu_buf(kbuf).uid == cpu_buf(vbuf).uid;
                let (k_in_place, v_in_place) = if same_owned_buffer {
                    (false, false)
                } else {
                    (k_in_place, v_in_place)
                };
                #[cfg(test)]
                self.kv_sides_in_place.fetch_add(
                    usize::from(k_in_place) + usize::from(v_in_place && v_cache != k_cache),
                    std::sync::atomic::Ordering::Relaxed,
                );
                let kguard = k_in_place.then(|| cpu_buf(kbuf).read());
                let ks_own = (!k_in_place).then(|| {
                    let mut ks = attn_kv::kv_prefix_f32(
                        self.pool(),
                        rc,
                        &cpu_buf(kbuf).read(),
                        g.desc(k_cache).dtype,
                        need,
                    );
                    attn_emu::AttnEmu::round(attn.k, &mut ks);
                    ks
                });
                let ks = match (&kguard, &ks_own) {
                    (Some(g_), _) => attn_kv::KvRows::in_place(g_, g.desc(k_cache).dtype, need),
                    (None, Some(v)) => attn_kv::KvRows::F32(v),
                    (None, None) => unreachable!("K is read in place or materialized"),
                };
                let vguard = (v_in_place && v_cache != k_cache).then(|| cpu_buf(vbuf).read());
                let vs_own = (!v_in_place && v_cache != k_cache).then(|| {
                    let mut vs = attn_kv::kv_prefix_f32(
                        self.pool(),
                        rc,
                        &cpu_buf(vbuf).read(),
                        g.desc(v_cache).dtype,
                        need,
                    );
                    attn_emu::AttnEmu::round(attn.v, &mut vs);
                    vs
                });
                if v_cache == k_cache && attn.k != attn.v {
                    return Err(self.refuse(format!(
                        "cpu backend: emulation: op {op_idx}: one cache serves as K and V, \
                             which the table rounds differently"
                    )));
                }
                let vs = match (&vguard, &vs_own) {
                    (Some(g_), _) => attn_kv::KvRows::in_place(g_, g.desc(v_cache).dtype, need),
                    (None, Some(v)) => attn_kv::KvRows::F32(v),
                    // One cache serves as both sides, read as K is.
                    (None, None) => ks,
                };
                // DeepSeek V4's compressed segment (`None` everywhere else): its first `len`
                // rows, which serve as both its keys and its values, and its optional
                // `[rows, len]` score bias. See `Op::Attention::comp`.
                let cs = comp.map(|c| {
                    let cbuf = bindings
                        .get(c.cache)
                        .expect("cpu backend: unbound compressed cache");
                    let bias = c.bias.map(|b| &vals[b.0 as usize][..]);
                    let seg = attn_kv::comp_rows(
                        self.pool(),
                        rc,
                        &cpu_buf(cbuf).read(),
                        g.desc(c.cache).dtype,
                        nkv * hd,
                        bias,
                        rows,
                        pos,
                        c,
                    );
                    (seg, bias, c)
                });
                // Per-head attention sinks (V4's `attn_sinks`, `None` everywhere else): one
                // extra logit per head in the max AND the denominator, never in the numerator.
                // See `Op::Attention::sinks`.
                let sk = sinks.map(weight);
                // DeepSeek V4 CSA's additive per-(row, key) top-k score mask (`None` everywhere
                // else) — indexed by KEY POSITION, not the ring row. See `Op::Attention::key_bias`.
                let kbias = key_bias.map(|b| vals[b.0 as usize].clone());
                if cs.is_some()
                    && (attn.k != infr_core::precision::Round::None
                        || attn.v != infr_core::precision::Round::None)
                {
                    return Err(self.refuse(format!(
                        "cpu backend: emulation: op {op_idx}: K or V rounded over a \
                             compressed segment, whose rows this emulation does not round"
                    )));
                }
                let group = nh / nkv;
                // `Causal`/`SlidingWindow` clip the causal END at `abs+1` (per-row, from
                // `pos`); `Canvas` (DiffusionGemma denoise — see `AttnMask::Canvas`'s doc)
                // ignores `pos` entirely and gives every row the SAME fixed bidirectional
                // range `[lo, kv_len)`.
                let (window, canvas_lo) = match mask {
                    AttnMask::Causal => (0usize, None),
                    AttnMask::SlidingWindow(w) => (w, None),
                    AttnMask::Canvas { lo } => (0usize, Some(lo)),
                };
                let mut out = rc.for_overwrite(rows * nh * hd);
                // Each (ti, h) pair writes exactly one hd-sized output slice with no
                // cross-iteration deps → embarrassingly parallel.
                let attend = |ti: usize, h: usize, ob_slice: &mut [f32]| {
                    // The weighted V rows accumulate into this slice from zero.
                    ob_slice.fill(0.0);
                    let kvh = h / group;
                    let qb = (ti * nh + h) * hd;
                    let abs = pos as usize + ti; // absolute position of this query
                    let (lo, hi) = match canvas_lo {
                        // bidirectional: every row attends the same fixed [lo, kv_len).
                        Some(clo) => (clo, kv_len),
                        // causal (± SWA): [lo, abs] — SWA clips lo to abs-window+1.
                        None => {
                            let lo = if window > 0 && abs + 1 > window {
                                abs + 1 - window
                            } else {
                                0
                            };
                            (lo, abs + 1)
                        }
                    };
                    let n_keys = hi - lo;
                    // The compressed keys that can carry weight, scored after the raw ones in
                    // the same buffer so one max, one denominator and one weighted sum cover
                    // both (the reference's concatenated `[raw | compressed]` attention). A
                    // key the bias sets to `-inf` is not scored at all: its exponential is
                    // exactly 0, so leaving it out of the max, the denominator and the sum
                    // changes none of them — llama.cpp's flash attention skips it the same
                    // way.
                    let kept_j: &[u32] = cs.as_ref().map_or(&[], |(seg, _, _)| &seg.keys[ti]);
                    let n_comp = kept_j.len();
                    let mut sc = vec![0f32; n_keys + n_comp];
                    let (sc_raw, sc_comp) = sc.split_at_mut(n_keys);
                    let mut mx = f32::NEG_INFINITY;
                    let qrow = &qs[qb..qb + hd];
                    // Key j's cache row, j % cap_rows on a ring, walked without a division
                    // per key.
                    let ring_rows = |lo: usize| {
                        let mut jr = if cap_rows > 0 { lo % cap_rows } else { lo };
                        std::iter::from_fn(move || {
                            let r = jr;
                            jr += 1;
                            if jr == cap_rows {
                                jr = 0;
                            }
                            Some(r)
                        })
                    };
                    // Raw q·k dots, several keys at a time (`dot_n` overlaps their FMA
                    // chains; each value is bit-identical to a lone `dot`).
                    const KEYS: usize = 4;
                    let krow = |jr: usize| (jr * nkv + kvh) * hd;
                    let mut key_rows = ring_rows(lo);
                    let (quads, tail) = sc_raw.as_chunks_mut::<KEYS>();
                    for quad in quads {
                        let jr: [usize; KEYS] = std::array::from_fn(|_| key_rows.next().unwrap());
                        *quad = ks.dot_n(dots, qrow, jr.map(krow), hd);
                    }
                    for (scj, jr) in tail.iter_mut().zip(key_rows) {
                        *scj = ks.dot(dots, qrow, krow(jr), hd);
                    }
                    for (jj, scj) in sc_raw.iter_mut().enumerate() {
                        let j = lo + jj;
                        *scj *= scale;
                        // The top-k mask joins the score BEFORE the max, at key POSITION `j`
                        // (not the ring row) — same rule as `Op::Mla::key_bias`.
                        if let Some(kbias) = &kbias {
                            *scj += kbias[ti * kv_len + j];
                        }
                        mx = mx.max(*scj);
                    }
                    // Compressed block `j` is the cache's row `j`: no ring, the cache holds
                    // every block. Only the rows some query keeps were converted, at their
                    // `slot`.
                    let crow = |j: u32| {
                        let seg = &cs.as_ref().expect("n_comp > 0 implies comp").0;
                        seg.row(j, kvh, hd, nkv)
                    };
                    let (cquads, ctail) = sc_comp.as_chunks_mut::<KEYS>();
                    let (kquads, ktail) = kept_j.as_chunks::<KEYS>();
                    for (quad, js) in cquads.iter_mut().zip(kquads) {
                        *quad = dots.dot_n(qrow, js.map(crow));
                    }
                    for (scj, &j) in ctail.iter_mut().zip(ktail) {
                        *scj = dots.dot(qrow, crow(j));
                    }
                    let cbias = cs.as_ref().and_then(|(_, b, c)| b.map(|b| (b, c.len)));
                    for (scj, &j) in sc_comp.iter_mut().zip(kept_j) {
                        *scj *= scale;
                        if let Some((b, len)) = cbias {
                            *scj += b[ti * len as usize + j as usize];
                        }
                        mx = mx.max(*scj);
                    }
                    // The sink joins the max first (so a dominating sink can't overflow the
                    // exps), then the denominator — `ggml_compute_forward_soft_max_f32`'s two
                    // `if (sk)` lines, in that order.
                    let sink = sk.as_ref().map(|w| w[h]);
                    if let Some(sv) = sink {
                        mx = mx.max(sv);
                    }
                    // Each score becomes its exponential in place: the denominator sums
                    // them in key order and the weights below divide the same values, so
                    // every exp is taken once.
                    math::exp_sub_slice(&mut sc, mx);
                    let mut l = 0f32;
                    for &s in sc.iter() {
                        l += s;
                    }
                    if let Some(sv) = sink {
                        l += math::exp(sv - mx);
                    }
                    let (e_raw, e_comp) = sc.split_at(n_keys);
                    for (&e, jr) in e_raw.iter().zip(ring_rows(lo)) {
                        let p = e / l;
                        // Independent lanes — vectorizes to FMA.
                        vs.axpy(dots, ob_slice, (jr * nkv + kvh) * hd, hd, p);
                    }
                    // A compressed key's value row is its key row.
                    for (&e, &j) in e_comp.iter().zip(kept_j) {
                        let p = e / l;
                        dots.axpy(ob_slice, crow(j), p);
                    }
                };
                // One task is one head over a block of consecutive query rows, so the block
                // re-reads that head's K/V rows from its core's own cache; with one
                // (row, head) pair per task every query fetched the whole prefix again
                // from the shared L3. Blocks run latest first: under a causal mask a later
                // row attends more keys, and the big tasks are best not left for the tail.
                // Each pair's arithmetic is unchanged, so the output is too.
                let qblk = self.attn_query_block;
                let n_blocks = rows.div_ceil(qblk);
                assert_eq!(out.len(), rows * nh * hd);
                let outp = pool::SendPtr::new(out.as_mut_ptr());
                if attn.needs_rows() {
                    let geometry = attn_emu::Geometry {
                        qs,
                        ks: ks.f32(),
                        vs: vs.f32(),
                        rows,
                        kv_len,
                        nh,
                        nkv,
                        hd,
                        scale,
                        pos: pos as usize,
                        cap_rows,
                        window,
                        canvas_lo,
                        extras: cs.is_some() || sk.is_some() || kbias.is_some(),
                    };
                    attn.attend(self.pool(), dots, &geometry, &mut out)
                        .map_err(|m| {
                            self.refuse(format!("cpu backend: emulation: op {op_idx}: {m}"))
                        })?;
                } else {
                    self.pool().run(n_blocks * nh, &|task| {
                        let blk = n_blocks - 1 - task / nh;
                        let h = task % nh;
                        let t1 = ((blk + 1) * qblk).min(rows);
                        for ti in blk * qblk..t1 {
                            assert!(ti < rows && h < nh, "attention task outside the output");
                            // SAFETY: `(ti, h)` with `ti < rows` and `h < nh` (both asserted) is
                            // in bounds of `out` (asserted length), and each pair belongs to exactly one task,
                            // so no two tasks touch the same slice; `out` outlives the `run`.
                            let ob_slice = unsafe {
                                std::slice::from_raw_parts_mut(
                                    outp.get().add((ti * nh + h) * hd),
                                    hd,
                                )
                            };
                            attend(ti, h, ob_slice);
                        }
                    });
                }
                for own in [ks_own, vs_own].into_iter().flatten() {
                    rc.give(own);
                }
                if let Some((seg, _, _)) = cs {
                    rc.give(seg.rows);
                }
                rc.set(vals, dst.0 as usize, out);
            }
            // Position-dependent attention temperature — see the `Op::AttnTemp` doc.
            // `llm_graph_input_attn_temp::set_input` takes the logarithm in f64 and rounds the
            // factor to f32 once; the logarithm here is the correctly rounded f32 one (the
            // platform's is off limits, `infr_core::math`), and the rest is f64 like there.
            Op::AttnTemp {
                x,
                dst,
                rows,
                n,
                pos,
                floor_scale,
                scale,
                offset,
            } => {
                op_tap::record(op_tap::TappedOp::AttnTemp { rows, pos });
                if floor_scale == 0 {
                    return Err(infr_core::error::Error::backend(
                        "cpu backend: Op::AttnTemp with floor_scale 0".to_string(),
                    ));
                }
                let (rows, n) = (rows as usize, n as usize);
                let xs = &vals[x.0 as usize];
                let mut out = rc.zeroed(rows * n);
                self.pool().for_chunks_mut(&mut out, n, 1, &|r, orow| {
                    let p = u64::from(pos) + r as u64 + u64::from(offset);
                    let k = (p / u64::from(floor_scale)) as f32;
                    let t = (f64::from(math::ln(k + 1.0)) * f64::from(scale) + 1.0) as f32;
                    for (c, o) in orow.iter_mut().enumerate() {
                        *o = xs[r * n + c] * t;
                    }
                });
                rc.set(vals, dst.0 as usize, out);
            }
            // LFM3 attention output gate: one sigmoid per (row, head), broadcast over the
            // head's `head_dim` lanes — see the `Op::HeadGate` doc.
            Op::HeadGate {
                x,
                gate,
                dst,
                rows,
                n_head,
                head_dim,
            } => {
                let (nh, hd) = (n_head as usize, head_dim as usize);
                let xs = &vals[x.0 as usize];
                let gv = &vals[gate.0 as usize]; // [rows, n_head] raw logits
                let mut out = rc.zeroed(rows as usize * nh * hd);
                self.pool().for_chunks_mut(&mut out, hd, 16, &|rh, orow| {
                    let g = math::sigmoid(gv[rh]);
                    for (i, o) in orow.iter_mut().enumerate() {
                        *o = xs[rh * hd + i] * g;
                    }
                });
                rc.set(vals, dst.0 as usize, out);
            }
            Op::GatherRows {
                src,
                idx,
                dst,
                rows,
                idx_off,
                src_stride,
                src_col,
                n,
                group,
                dst_group_stride,
                dst_row_off,
                fill,
            } => {
                let n_src = infr_core::graph::check_gather_rows(g, op)
                    .unwrap_or_else(|e| panic!("cpu {e}"));
                let (rows, idx_off, ss, sc, n) = (
                    rows as usize,
                    idx_off as usize,
                    src_stride as usize,
                    src_col as usize,
                    n as usize,
                );
                let (group, dgs, dro) = (
                    group as usize,
                    dst_group_stride as usize,
                    dst_row_off as usize,
                );
                // Validate every index before mutating `dst`: finite negative values are the
                // fill sentinel, while non-finite (`NaN`/`±inf`), fractional, or out-of-range
                // non-negative values are rejected cleanly instead of clamping to `0`.
                for r in 0..rows {
                    let raw = vals[idx.0 as usize][idx_off + r];
                    if !raw.is_finite() {
                        return Err(self.refuse(format!(
                            "cpu Op::GatherRows: non-finite index {raw} at entry {}",
                            idx_off + r
                        )));
                    }
                    if raw >= 0.0 {
                        checked_row_index(raw, n_src, "cpu Op::GatherRows")
                            .map_err(|m| self.refuse(m))?;
                    }
                }
                // `idx` is an I32 handle, carried here as f32-widened integers. The dtype
                // check makes it a third tensor, so it is set aside while `src` and `dst` are
                // borrowed and put back after.
                let ids = std::mem::take(&mut vals[idx.0 as usize]);
                let (s, d) = borrow_two_mut(vals, src.0 as usize, dst.0 as usize);
                for r in 0..rows {
                    let i = ids[idx_off + r];
                    let row = (r / group) * dgs + dro + r % group;
                    let out = &mut d[row * n..(row + 1) * n];
                    if i < 0.0 {
                        out.fill(fill);
                    } else {
                        let i = i as usize;
                        out.copy_from_slice(&s[i * ss + sc..i * ss + sc + n]);
                    }
                }
                vals[idx.0 as usize] = ids;
            }
            Op::Mla {
                q,
                k_cache,
                wk_b,
                wv_b,
                dst,
                rows,
                kv_len,
                n_head,
                q_head_dim,
                kv_lora_rank,
                qk_nope_dim,
                qk_rope_dim,
                v_head_dim,
                scale,
                mask,
                pos,
                theta,
                freq_factors,
                key_bias,
            } => {
                op_tap::record(op_tap::TappedOp::Mla { rows });
                if let Some(b) = key_bias {
                    if let Err(e) =
                        infr_core::graph::check_score_bias(g, b, rows, kv_len, "Op::Mla key_bias")
                    {
                        panic!("cpu backend: {e}");
                    }
                }
                let (rows, kv_len, nh, qhd, kv_lora, np, qkr, vhd) = (
                    rows as usize,
                    kv_len as usize,
                    n_head as usize,
                    q_head_dim as usize,
                    kv_lora_rank as usize,
                    qk_nope_dim as usize,
                    qk_rope_dim as usize,
                    v_head_dim as usize,
                );
                let key_len = kv_lora + qkr;
                let qs = &vals[q.0 as usize];
                // K cache: one key_len-wide row per token. V = first kv_lora columns of same row.
                let kbuf = bindings.get(k_cache).expect("cpu backend: unbound k_cache");
                // `k_cache` stays locked while `weight` may read `wk_b` and `wv_b`.
                refuse_relock(
                    "Op::Mla",
                    ("k_cache", kbuf),
                    &[("wk_b", bindings.get(wk_b)), ("wv_b", bindings.get(wv_b))],
                );
                let kguard = cpu_buf(kbuf).read();
                let cap_rows = g.desc(k_cache).numel() / key_len.max(1);
                let need = kv_len.min(cap_rows) * key_len;
                let ks = dequant_cache_prefix(&kguard, g.desc(k_cache).dtype, need);
                // Weights: wk_b [n_head, kv_lora, qk_nope], wv_b [n_head, kv_lora, v_head].
                let wk = weight(wk_b);
                let wv = weight(wv_b);
                // Masking
                let (window, canvas_lo) = match mask {
                    AttnMask::Causal => (0usize, None),
                    AttnMask::SlidingWindow(w) => (w, None),
                    AttnMask::Canvas { lo } => (0usize, Some(lo)),
                };
                let hf = qkr / 2; // rope pair count
                let mla_freqs = self.rope_freqs(theta, qkr);
                let ff = freq_factors.map(|f| vals[f.0 as usize].clone());
                // deepseek32's top-k score mask `[rows, kv_len]` (0 on the selected keys,
                // -inf elsewhere) — indexed by KEY POSITION, not by the ring row. `None` on
                // deepseek2, where the arithmetic below is byte-for-byte what it was.
                let kb = key_bias.map(|b| vals[b.0 as usize].clone());
                let mut out = rc.zeroed(rows * nh * vhd);
                self.pool()
                    .for_chunks_mut(&mut out, vhd, 2, &|i, ob_slice| {
                        let ti = i / nh;
                        let h = i % nh;
                        let abs = pos as usize + ti;
                        let (lo, hi) = match canvas_lo {
                            Some(clo) => (clo, kv_len),
                            None => {
                                let lo = if window > 0 && abs + 1 > window {
                                    abs + 1 - window
                                } else {
                                    0
                                };
                                (lo, abs + 1)
                            }
                        };
                        let n_keys = hi - lo;
                        // Build q_full: absorb q_nope, rope q_pe.
                        let qhead_off = (ti * nh + h) * qhd;
                        let q_nope = &qs[qhead_off..qhead_off + np];
                        let q_pe_raw = &qs[qhead_off + np..qhead_off + qhd];
                        // q_absorbed = wk_b[h]^T @ q_nope  (shape [kv_lora])
                        let wk_off = h * kv_lora * np;
                        let mut q_full = vec![0f32; key_len];
                        for j in 0..kv_lora {
                            let mut s = 0f32;
                            for i in 0..np {
                                // wk_b[h][i][j]: element [i][j] of the per-head
                                // [qk_nope_dim, kv_lora_rank] matrix as stored in the GGUF —
                                // i is the FAST (row) dim: flat = i + j*qk_nope_dim.
                                s += wk[wk_off + i + j * np] * q_nope[i];
                            }
                            q_full[j] = s;
                        }
                        // Rope q_pe into q_full[kv_lora..]
                        for p in 0..hf {
                            let (i0, i1) = (2 * p, 2 * p + 1);
                            let (s, c) = math::rope_sin_cos(
                                abs as f32,
                                mla_freqs[p],
                                ff.as_ref().map(|ff| ff[p]),
                            );
                            let a = q_pe_raw[i0];
                            let b = q_pe_raw[i1];
                            q_full[kv_lora + i0] = a * c - b * s;
                            q_full[kv_lora + i1] = a * s + b * c;
                        }
                        // SDPA: dot q_full against each cached K row, softmax, accumulate V.
                        let mut sc = vec![0f32; n_keys];
                        let mut mx = f32::NEG_INFINITY;
                        for (jj, scj) in sc.iter_mut().enumerate() {
                            let j = lo + jj;
                            let jr = if cap_rows > 0 { j % cap_rows } else { j };
                            let krow = jr * key_len;
                            // dot(q_full, K row j), plus the optional top-k mask at key j
                            *scj = dots.dot(&q_full, &ks[krow..krow + key_len]) * scale;
                            if let Some(kb) = &kb {
                                *scj += kb[ti * kv_len + j];
                            }
                            mx = mx.max(*scj);
                        }
                        // Each score becomes its exponential once; the sum and the
                        // weights read the same values.
                        math::exp_sub_slice(&mut sc, mx);
                        let mut l = 0f32;
                        for &e in &sc {
                            l += e;
                        }
                        // Accumulate: V is first kv_lora columns of K. Each key's projected
                        // value row is gathered first, then added in by one `axpy`
                        // (`p.mul_add(v, o)` and `v.mul_add(p, o)` are the same fused value).
                        let mut vrow = vec![0f32; vhd];
                        for (jj, &e) in sc.iter().enumerate() {
                            let j = lo + jj;
                            let jr = if cap_rows > 0 { j % cap_rows } else { j };
                            let p = e / l;
                            let krow = jr * key_len;
                            // attn_out[jj] += p * V[jj] where V[jj] = ks[krow..krow+kv_lora]
                            // Apply wv_b[h] to the accumulated output directly:
                            // ob_slice += p * wv_b[h] @ V[jj]
                            let wv_off = h * kv_lora * vhd;
                            for (o_idx, v) in vrow.iter_mut().enumerate() {
                                let mut vs = 0f32;
                                for a_idx in 0..kv_lora {
                                    // wv_b[h][a_idx][o_idx]: element [a][o] with a the FAST
                                    // (row) dim — flat = a + o*kv_lora (GGUF layout).
                                    vs += wv[wv_off + a_idx + o_idx * kv_lora] * ks[krow + a_idx];
                                }
                                *v = vs;
                            }
                            dots.axpy(&mut ob_slice[..vhd], &vrow, p);
                        }
                    });
                rc.set(vals, dst.0 as usize, out);
            }
            Op::LightningIndexer {
                q,
                k_cache,
                weights,
                dst,
                rows,
                kv_len,
                n_head,
                head_dim,
                top_k,
                scale,
                pos,
                block_ratio,
            } => {
                assert!(
                    block_ratio >= 1,
                    "cpu Op::LightningIndexer: block_ratio 0 — a key covers at least one \
                         position"
                );
                let (rows, kv_len, nh, hd, top_k, pos, block_ratio) = (
                    rows as usize,
                    kv_len as usize,
                    n_head as usize,
                    head_dim as usize,
                    top_k as usize,
                    pos as usize,
                    block_ratio as usize,
                );
                assert!(
                    kv_len > 0 && top_k > 0,
                    "cpu Op::LightningIndexer: kv_len {kv_len} / top_k {top_k} — an indexer \
                         over no keys selects nothing; the caller skips it (and its TopkMask)"
                );
                assert!(
                    top_k <= kv_len,
                    "cpu Op::LightningIndexer: top_k {top_k} exceeds kv_len {kv_len} — there \
                         are not that many keys to name (llama.cpp clamps with \
                         `min(n_kv, n_indexer_top_k)`)"
                );
                let qs = &vals[q.0 as usize];
                let ws = &vals[weights.0 as usize];
                // Indexer K cache: ONE head_dim-wide row per token (MQA), key j at row j — no
                // ring fold (see `Op::LightningIndexer`'s doc: a causal-only mask makes every
                // position back to 0 eligible, so a wrapped cache could not serve this op).
                let kbuf = bindings
                    .get(k_cache)
                    .expect("cpu backend: unbound indexer k_cache");
                let kguard = cpu_buf(kbuf).read();
                let cap_rows = g.desc(k_cache).numel() / hd.max(1);
                assert!(
                    cap_rows >= kv_len,
                    "cpu Op::LightningIndexer: indexer cache holds {cap_rows} rows but kv_len \
                         is {kv_len} — a wrapped indexer cache has already lost keys this op must \
                         score"
                );
                // Causal: a key whose block the query has not completed is not eligible
                // (with one position per key, any key past the query's own position), and
                // the cache holds only kv_len keys. Only the eligible prefix is scored or
                // read — nothing reads the rest.
                let his: Vec<usize> = (0..rows)
                    .map(|ti| ((pos + ti + 1) / block_ratio).min(kv_len))
                    .collect();
                let n_read = his.iter().copied().max().unwrap_or(0) * hd;
                let kdt = g.desc(k_cache).dtype;
                let wide_keys;
                let keys = if kdt == DType::F16 {
                    use half::slice::HalfBitsSliceExt;
                    indexer::Keys::F16(
                        bytemuck::cast_slice::<u8, u16>(&kguard)[..n_read].reinterpret_cast(),
                    )
                } else {
                    wide_keys = dequant_cache_prefix(&kguard, kdt, n_read);
                    indexer::Keys::F32(&wide_keys)
                };
                // Split across the pool by keys, so that one decode row scores on every core.
                // `rows × keys` f32, in a buffer an earlier op of this execute freed when one
                // fits (the previous CSA layer's scores, given back below).
                let buf = rc.for_overwrite(his.iter().copied().max().unwrap_or(0) * rows);
                let sc = indexer::score::<CAP>(self.pool(), buf, qs, ws, keys, nh, hd, scale, &his);
                let mut out = vec![0f32; rows * top_k];
                let tap = indexer_tap::active().then(|| std::sync::Mutex::new(Vec::new()));
                self.pool()
                    .for_chunks_mut(&mut out, top_k, 1, &|ti, slots| {
                        let row: Vec<f32> = (0..his[ti]).map(|j| sc[j * rows + ti]).collect();
                        indexer::select_top_k(&row, slots);
                        if let Some(tap) = &tap {
                            tap.lock().expect("indexer tap lock").push((ti, row));
                        }
                    });
                if let Some(tap) = tap {
                    let mut scored = tap.into_inner().expect("indexer tap lock");
                    scored.sort_by_key(|&(ti, _)| ti);
                    let out = &out;
                    indexer_tap::record(|op| {
                        scored
                            .into_iter()
                            .map(move |(ti, scores)| indexer_tap::IndexerRow {
                                op,
                                pos: pos + ti,
                                kept: out[ti * top_k..(ti + 1) * top_k]
                                    .iter()
                                    .map(|v| v.to_bits())
                                    .collect(),
                                scores,
                            })
                    });
                }
                rc.give(sc);
                rc.set(vals, dst.0 as usize, out);
            }
            Op::TopkMask {
                idx,
                dst,
                rows,
                kv_len,
                top_k,
            } => {
                assert!(
                    kv_len > 0 && top_k > 0,
                    "cpu Op::TopkMask: kv_len {kv_len} / top_k {top_k} — a mask over no keys \
                         selects nothing; the caller skips it"
                );
                let (rows, kv_len, top_k) = (rows as usize, kv_len as usize, top_k as usize);
                let ids = &vals[idx.0 as usize];
                // `rows × kv_len`: the previous CSA layer's mask buffer when one is free.
                let mut out = rc.for_overwrite(rows * kv_len);
                out.fill(f32::NEG_INFINITY);
                for (t, row) in out.chunks_exact_mut(kv_len).enumerate() {
                    for s in 0..top_k {
                        // i32 index carried as a u32 bit pattern in the f32 slot — the
                        // convention `Op::LightningIndexer` writes and `Op::Argmax` uses.
                        let j = ids[t * top_k + s].to_bits() as usize;
                        assert!(
                            j < kv_len,
                            "cpu Op::TopkMask: index {j} at (row {t}, slot {s}) is past \
                                 kv_len {kv_len} — the indices did not come from a matching \
                                 Op::LightningIndexer"
                        );
                        row[j] = 0.0;
                    }
                }
                rc.set(vals, dst.0 as usize, out);
            }
            Op::CompressPool {
                values,
                scores,
                dst,
                blocks,
                window,
                n_embd,
            } => {
                let (blocks, window, ne) = (blocks as usize, window as usize, n_embd as usize);
                assert!(
                    window >= 1 && ne >= 1,
                    "cpu Op::CompressPool: window {window} / n_embd {ne} — a block pools at \
                         least one row of at least one channel"
                );
                let vs = &vals[values.0 as usize];
                let ss = &vals[scores.0 as usize];
                let need = blocks * window * ne;
                assert!(
                    vs.len() >= need && ss.len() >= need,
                    "cpu Op::CompressPool: values {} / scores {} too small for blocks \
                         {blocks}, window {window}, n_embd {ne} (needs {need})",
                    vs.len(),
                    ss.len(),
                );
                let mut out = rc.zeroed(blocks * ne);
                // One chunk per block. Within it every pass walks the window rows in order and
                // the channels contiguously, so the softmax reduces over the STRIDED window
                // axis without ever transposing the slab — the two `ggml_cont`s the reference
                // pays for its permutes.
                self.pool().for_chunks_mut(&mut out, ne, 1, &|b, o| {
                    let vb = &vs[b * window * ne..][..window * ne];
                    let sb = &ss[b * window * ne..][..window * ne];
                    let mut m = vec![f32::NEG_INFINITY; ne];
                    for row in sb.chunks_exact(ne) {
                        for (m, &s) in m.iter_mut().zip(row) {
                            *m = m.max(s);
                        }
                    }
                    let mut den = vec![0f32; ne];
                    let mut es = vec![0f32; ne];
                    for (vr, sr) in vb.chunks_exact(ne).zip(sb.chunks_exact(ne)) {
                        for ((e, &m), &s) in es.iter_mut().zip(m.iter()).zip(sr) {
                            *e = s - m;
                        }
                        math::exp_slice(&mut es);
                        for (d, &e) in den.iter_mut().zip(es.iter()) {
                            *d += e;
                        }
                        dots.mul_add_into(o, vr, &es);
                    }
                    for ((o, &d), &m) in o.iter_mut().zip(den.iter()).zip(m.iter()) {
                        // An all-`-inf` window is `0/0` (`s - m` is `NaN` for every lane): the
                        // op defines it as 0.0 on every backend — see `Op::CompressPool`.
                        *o = if m == f32::NEG_INFINITY { 0.0 } else { *o / d };
                    }
                });
                rc.set(vals, dst.0 as usize, out);
            }
            Op::GatedAct { .. }
            | Op::GatedActFused { .. }
            | Op::Add { .. }
            | Op::AddBias { .. }
            | Op::Scale { .. }
            | Op::MulVec { .. }
            | Op::Hadamard { .. }
            | Op::Softcap { .. }
            | Op::EmbedGather { .. }
            | Op::GatherI32 { .. }
            | Op::Copy { .. }
            | Op::CopyStrided { .. }
            | Op::RmsNorm { .. }
            | Op::RmsNormAdd { .. }
            | Op::LayerNorm { .. }
            | Op::Softmax { .. }
            | Op::QkNorm { .. }
            | Op::GatedRmsNorm { .. }
            | Op::Rope { .. }
            | Op::QkNormRope { .. }
            | Op::HyperConnectMix { .. }
            | Op::HyperConnectPre { .. }
            | Op::HyperConnectPost { .. }
            | Op::Conv1dSilu { .. }
            | Op::ShortConv { .. }
            | Op::DeltaNet { .. }
            | Op::Sample { .. }
            | Op::Argmax { .. }
            | Op::ArgmaxProb { .. }
            | Op::MoeSharedExpertAdd { .. }
            | Op::MoeFfn { .. }
            | Op::MoeRoute { .. } => {
                unreachable!("returned above")
            }
        }
        Ok(true)
    }
}

/// Borrow two *distinct* elements of a slice as `(&a, &mut b)` — used by `Op::Copy`/`CopyStrided`
/// to read the source in place instead of cloning the whole tensor. Panics if `a == b` (callers
/// handle the aliasing case separately with a temp).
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
