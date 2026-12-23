//! The graph interpreter: the walk over a graph and the dispatch of each op to its family.

use super::*;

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
        let ExecCtx {
            g,
            bindings,
            vals,
            rc,
            kept_experts,
            dots,
            emu,
            op_idx,
            reference,
            prof_ops,
            moe_counts,
            moe_counts_dump,
        } = cx;
        let weight = self.weight_reader(g, bindings);
        let linear_emu = self.linear_emu_reader(emu);
        let moe_emu = self.moe_emu_reader(emu);
        let moe_router_emu = self.router_emu_reader(emu);
        let attn_emu = self.attn_emu_reader(emu);
        let emu_err = self.emu_err_mapper();
        let min_err = |op_idx: usize| self.min_err_mapper(op_idx);
        match *op {
            Op::RmsNorm {
                x,
                weight: w,
                dst,
                rows,
                dim,
                eps,
            } => {
                let (rows, dim) = (rows as usize, dim as usize);
                let xs = &vals[x.0 as usize];
                let ws = weight(w);
                // Rows are independent (no cross-row reduction) — spin-pool over rows, same
                // per-row math and order as before (bit-identical, just distributed).
                let mut out = rc.for_overwrite(rows * dim);
                self.pool().for_chunks_mut(&mut out, dim, 4, &|r, orow| {
                    let xrow = &xs[r * dim..r * dim + dim];
                    let ss: f32 = (0..dim).map(|i| xrow[i] * xrow[i]).sum::<f32>() / dim as f32;
                    let s = 1.0 / (ss + eps).sqrt();
                    for i in 0..dim {
                        orow[i] = xrow[i] * s * ws[i];
                    }
                });
                rc.set(vals, dst.0 as usize, out);
            }
            Op::RmsNormAdd {
                x,
                weight: w,
                dst,
                rows,
                dim,
                eps,
            } => {
                let (rows, dim) = (rows as usize, dim as usize);
                let n = rows.checked_mul(dim).ok_or_else(|| {
                        self.refuse(format!(
                            "cpu backend: op {op_idx}: RmsNormAdd rows ({rows}) * dim ({dim}) overflows"
                        ))
                    })?;
                let xs = &vals[x.0 as usize];
                let ws = weight(w);
                let mut dst_vals = rc.copy_of(&vals[dst.0 as usize]);
                if n > 0 {
                    if xs.len() < n {
                        return Err(self.refuse(format!(
                            "cpu backend: op {op_idx}: RmsNormAdd x has {} elements, need {n}",
                            xs.len()
                        )));
                    }
                    if ws.len() < dim {
                        return Err(self.refuse(format!(
                                "cpu backend: op {op_idx}: RmsNormAdd weight has {} elements, need {dim}",
                                ws.len()
                            )));
                    }
                    if dst_vals.len() < n {
                        return Err(self.refuse(format!(
                            "cpu backend: op {op_idx}: RmsNormAdd dst has {} elements, need {n}",
                            dst_vals.len()
                        )));
                    }
                    self.pool()
                        .for_chunks_mut(&mut dst_vals[..n], dim, 4, &|r, drow| {
                            let xrow = &xs[r * dim..r * dim + dim];
                            let ss: f32 =
                                (0..dim).map(|i| xrow[i] * xrow[i]).sum::<f32>() / dim as f32;
                            let s = 1.0 / (ss + eps).sqrt();
                            for i in 0..dim {
                                drow[i] += xrow[i] * s * ws[i];
                            }
                        });
                }
                rc.set(vals, dst.0 as usize, dst_vals);
            }
            Op::LayerNorm {
                x,
                weight: w,
                bias,
                dst,
                rows,
                dim,
                eps,
            } => {
                let (rows, dim) = (rows as usize, dim as usize);
                let xs = &vals[x.0 as usize];
                let ws = weight(w);
                let bs = weight(bias);
                // Mean-centred norm (ggml_norm): biased variance, eps inside the sqrt, then
                // `* weight + bias`. Rows are independent — spin-pool over rows like RmsNorm.
                let mut out = rc.for_overwrite(rows * dim);
                self.pool().for_chunks_mut(&mut out, dim, 4, &|r, orow| {
                    let xrow = &xs[r * dim..r * dim + dim];
                    let mean = xrow.iter().sum::<f32>() / dim as f32;
                    let var =
                        xrow.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / dim as f32;
                    let s = 1.0 / (var + eps).sqrt();
                    for i in 0..dim {
                        orow[i] = (xrow[i] - mean) * s * ws[i] + bs[i];
                    }
                });
                rc.set(vals, dst.0 as usize, out);
            }
            Op::Softmax {
                x,
                dst,
                rows,
                dim,
                scale,
                scale_buf,
            } => {
                let (rows, dim) = (rows as usize, dim as usize);
                // Perf (DiffusionGemma denoise, Vulkan) — see `Op::Softmax::scale_buf`'s doc.
                // CPU never builds a graph with this set (the CPU denoise path keeps its host
                // self-conditioning), but implements it generically rather than panicking.
                let scale = match scale_buf {
                    Some(sb) => vals[sb.0 as usize][0],
                    None => scale,
                };
                let xs = &vals[x.0 as usize];
                let mut out = rc.zeroed(rows * dim);
                self.pool().for_chunks_mut(&mut out, dim, 1, &|r, o| {
                    let row = &xs[r * dim..r * dim + dim];
                    let mx = row.iter().fold(f32::NEG_INFINITY, |m, &v| m.max(v * scale));
                    for (dst_v, &v) in o.iter_mut().zip(row) {
                        *dst_v = v * scale - mx;
                    }
                    math::exp_slice(o);
                    let mut denom = 0f32;
                    for &e in o.iter() {
                        denom += e;
                    }
                    let inv = 1.0 / denom;
                    for dst_v in o.iter_mut() {
                        *dst_v *= inv;
                    }
                });
                rc.set(vals, dst.0 as usize, out);
            }
            Op::QkNorm {
                x,
                weight: w,
                dst,
                rows,
                n_head,
                head_dim,
                eps,
                x_stride,
            } => {
                // Strided reads (qwen35's q+g interleave) are wired only into QkNormRope, and
                // no emitter strides this op; refuse rather than read the rows as packed.
                assert_eq!(x_stride, 0, "QkNorm: strided x is not supported");
                let (rows, nh, hd) = (rows as usize, n_head as usize, head_dim as usize);
                let xs = &vals[x.0 as usize];
                // `None` = V4's weightless Q norm (bare `ggml_rms_norm` per head): the scale is
                // the only factor. The reduction is identical either way.
                let ws = w.map(weight);
                let mut out = rc.zeroed(rows * nh * hd);
                for r in 0..rows {
                    for h in 0..nh {
                        let b = (r * nh + h) * hd;
                        let ss: f32 =
                            (0..hd).map(|i| xs[b + i] * xs[b + i]).sum::<f32>() / hd as f32;
                        let s = 1.0 / (ss + eps).sqrt();
                        match &ws {
                            Some(ws) => {
                                for i in 0..hd {
                                    out[b + i] = xs[b + i] * s * ws[i];
                                }
                            }
                            None => {
                                for i in 0..hd {
                                    out[b + i] = xs[b + i] * s;
                                }
                            }
                        }
                    }
                }
                rc.set(vals, dst.0 as usize, out);
            }
            // Fused per-head RMSNorm + SiLU gate multiply (qwen35 DeltaNet z-gate). Reduction
            // structure is IDENTICAL to the `QkNorm` arm above (bit-stable normalization); the
            // gate multiply is the extra elementwise step `GatedAct(Silu)` would otherwise do
            // as a second op.
            Op::GatedRmsNorm {
                x,
                weight: w,
                gate,
                dst,
                rows,
                n_head,
                head_dim,
                eps,
            } => {
                let (rows, nh, hd) = (rows as usize, n_head as usize, head_dim as usize);
                let xs = &vals[x.0 as usize];
                let zs = &vals[gate.0 as usize];
                let ws = weight(w);
                let mut out = rc.zeroed(rows * nh * hd);
                let mut silu = vec![0f32; hd];
                for r in 0..rows {
                    for h in 0..nh {
                        let b = (r * nh + h) * hd;
                        let ss: f32 =
                            (0..hd).map(|i| xs[b + i] * xs[b + i]).sum::<f32>() / hd as f32;
                        let s = 1.0 / (ss + eps).sqrt();
                        silu.copy_from_slice(&zs[b..b + hd]);
                        math::silu_slice(&mut silu);
                        for i in 0..hd {
                            let normed = xs[b + i] * s * ws[i];
                            out[b + i] = normed * silu[i];
                        }
                    }
                }
                rc.set(vals, dst.0 as usize, out);
            }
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
            Op::Rope {
                x,
                positions,
                dst,
                rows,
                n_head,
                head_dim,
                rope_dim,
                theta,
                freq_factors,
                neox,
                backward,
                x_stride,
            } => {
                // As for QkNorm: only QkNormRope reads strided rows.
                assert_eq!(x_stride, 0, "Rope: strided x is not supported");
                let (rows, nh, hd, rd) = (
                    rows as usize,
                    n_head as usize,
                    head_dim as usize,
                    rope_dim as usize,
                );
                // Borrow the inputs (no clone) — `out` is the single owned copy we mutate and
                // then move into `vals[dst]`; the borrows end before that write (NLL). If
                // dst == x this still holds: `out` is an independent Vec.
                let xs = &vals[x.0 as usize];
                let pos = &vals[positions.0 as usize];
                let ff = freq_factors.map(|f| &vals[f.0 as usize]);
                let mut out = rc.copy_of(xs); // dims beyond rope_dim pass through unchanged
                                              // Pair p's two elements: INTERLEAVED (2p, 2p+1) for llama.cpp's ROPE_TYPE_NORM
                                              // (the llama family, DeepSeek's q_pe/k_pe), SPLIT-HALF (p, p + rope_dim/2) for
                                              // NEOX (deepseek32's lightning indexer). Angles and pass-through tail are the
                                              // same either way — see `Op::Rope::neox`, and QkNormRope for the same pairing
                                              // applied unconditionally.
                let hf = rd / 2;
                // `ggml_rope_ext_back` is this rotation with `sin` negated and `cos`
                // untouched (`sin_sign` in ggml_compute_forward_rope_flt) — the transpose,
                // which is the inverse because nothing scales the magnitude here. See
                // `Op::Rope::backward`.
                let sin_sign = if backward { -1.0 } else { 1.0 };
                // Parallel over rows. A pair's frequency depends only on the op's shape, so
                // it is computed once per op; its angle depends on the row's position and the
                // pair index, never the head, so each row computes its (sin, cos) table once
                // and every head reuses it — the same values the per-head form computed.
                let freqs = self.rope_freqs(theta, rd);
                self.pool()
                    .for_chunks_mut(&mut out[..rows * nh * hd], nh * hd, 1, &|r, orow| {
                        let p0 = pos[r];
                        let sc: Vec<(f32, f32)> = (0..hf)
                            .map(|p| {
                                let (s, c) = math::rope_sin_cos(p0, freqs[p], ff.map(|ff| ff[p]));
                                (s * sin_sign, c)
                            })
                            .collect();
                        let xr = &xs[r * nh * hd..(r + 1) * nh * hd];
                        for h in 0..nh {
                            let b = h * hd;
                            for (p, &(s, c)) in sc.iter().enumerate() {
                                let (i0, i1) = if neox {
                                    (p, p + hf)
                                } else {
                                    (2 * p, 2 * p + 1)
                                };
                                let a = xr[b + i0];
                                let bb = xr[b + i1];
                                orow[b + i0] = a * c - bb * s;
                                orow[b + i1] = a * s + bb * c;
                            }
                        }
                    });
                rc.set(vals, dst.0 as usize, out);
            }
            Op::QkNormRope {
                x,
                weight: w,
                positions,
                dst,
                rows,
                n_head,
                head_dim,
                rope_dim,
                theta,
                eps,
                freq_factors,
                x_stride,
                ..
            } => {
                let (rows, nh, hd, rd) = (
                    rows as usize,
                    n_head as usize,
                    head_dim as usize,
                    rope_dim as usize,
                );
                let raw = &vals[x.0 as usize];
                let x_stride = x_stride as usize;
                // If input is interleaved (stride > 0), extract packed query data per row.
                let xs: std::borrow::Cow<[f32]> = if x_stride > 0 {
                    let mut packed = vec![0f32; rows * nh * hd];
                    for r in 0..rows {
                        let row_base = r * x_stride;
                        for h in 0..nh {
                            let src = row_base + h * 2 * hd; // head h query starts here
                            let dst = (r * nh + h) * hd;
                            packed[dst..dst + hd].copy_from_slice(&raw[src..src + hd]);
                        }
                    }
                    packed.into()
                } else {
                    raw.as_slice().into()
                };
                let xs = &xs;
                let ws = weight(w);
                let pos = &vals[positions.0 as usize];
                let ff = freq_factors.map(|f| &vals[f.0 as usize]);
                let mut out = rc.for_overwrite(rows * nh * hd);
                let hf = rd / 2;
                // Parallel over the m rows. The frequencies depend only on the op's shape
                // (computed once per op); within a row the RoPE angles depend only on the
                // position (not the head), so precompute (cos,sin) per rope index ONCE per row
                // and reuse across all heads — the sin/cos were the bulk and were redone nh×.
                let freqs = self.rope_freqs(theta, rd);
                self.pool()
                    .for_chunks_mut(&mut out, nh * hd, 1, &|r, orow| {
                        let p0 = pos[r];
                        let cs: Vec<(f32, f32)> = (0..hf)
                            .map(|p| {
                                let (s, c) = math::rope_sin_cos(p0, freqs[p], ff.map(|ff| ff[p]));
                                (c, s)
                            })
                            .collect();
                        let xr = &xs[r * nh * hd..r * nh * hd + nh * hd];
                        for h in 0..nh {
                            let b = h * hd;
                            let ss: f32 =
                                (0..hd).map(|i| xr[b + i] * xr[b + i]).sum::<f32>() / hd as f32;
                            let s = 1.0 / (ss + eps).sqrt();
                            for i in 0..hd {
                                orow[b + i] = xr[b + i] * s * ws[i];
                            }
                            for p in 0..hf {
                                let (i0, i1) = (p, p + hf);
                                let (c, sn) = cs[p];
                                let a = orow[b + i0];
                                let bb = orow[b + i1];
                                orow[b + i0] = a * c - bb * sn;
                                orow[b + i1] = a * sn + bb * c;
                            }
                        }
                    });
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
            Op::GatedAct {
                gate,
                up,
                dst,
                rows,
                nff,
                act,
                up_off,
                up_stride,
                gate_stride,
                gate_block_width,
                swiglu_clamp,
                ..
            } => {
                assert!(
                    swiglu_clamp.is_none() || !matches!(act, Activation::Sigmoid),
                    "cpu Op::GatedAct: swiglu_clamp is defined for the gated SiLU/GELU forms \
                         only (llama.cpp clamps in its LLM_FFN_SILU arm); got {act:?}"
                );
                let (rows, nff, up_off, up_stride, gate_stride, gate_block_width) = (
                    rows as usize,
                    nff as usize,
                    up_off as usize,
                    up_stride as usize,
                    gate_stride as usize,
                    gate_block_width as usize,
                );
                let gs = &vals[gate.0 as usize];
                let us = &vals[up.0 as usize];
                let mut out = rc.for_overwrite(rows * nff);
                self.pool().for_chunks_mut(&mut out, nff, 1, &|r, orow| {
                    let gb = if gate_block_width > 0 || gate_stride > 0 {
                        r * gate_stride
                    } else {
                        r * nff
                    };
                    let ub = if up_stride == 0 {
                        r * nff + up_off
                    } else {
                        r * up_stride + up_off
                    };
                    let gate_at = |i: usize| {
                        let gi = if gate_block_width > 0 {
                            let headw = gate_block_width / 2;
                            let head = i / headw;
                            let off = i % headw;
                            gb + head * gate_block_width + headw + off
                        } else {
                            gb + i
                        };
                        gs[gi]
                    };
                    gated_act_row(act, swiglu_clamp, &mut orow[..nff], gate_at, |i| us[ub + i]);
                });
                rc.set(vals, dst.0 as usize, out);
            }
            Op::GatedActFused {
                gu,
                dst,
                rows,
                nff,
                act,
                swiglu_clamp,
            } => {
                assert!(
                    swiglu_clamp.is_none() || !matches!(act, Activation::Sigmoid),
                    "cpu Op::GatedActFused: swiglu_clamp is defined for the gated SiLU/GELU \
                         forms only (llama.cpp clamps in its LLM_FFN_SILU arm); got {act:?}"
                );
                // Combined [rows, 2*nff] gate|up buffer: gate half first, up half second. Rows
                // are independent — spin-pool over rows, bit-identical to the serial version.
                let (rows, nff) = (rows as usize, nff as usize);
                let gus = &vals[gu.0 as usize];
                let mut out = rc.for_overwrite(rows * nff);
                self.pool().for_chunks_mut(&mut out, nff, 1, &|r, orow| {
                    let gb = r * 2 * nff;
                    gated_act_row(
                        act,
                        swiglu_clamp,
                        &mut orow[..nff],
                        |i| gus[gb + i],
                        |i| gus[gb + nff + i],
                    );
                });
                rc.set(vals, dst.0 as usize, out);
            }
            Op::Add { a, b, dst, n } => {
                let n = n as usize;
                // Elementwise with no cross-element dependency — chunked spin-pool, bit-
                // identical. (The oldest form CLONED the whole `a` vector, then added serially:
                // a ~0.7 MB memcpy + a one-thread loop per Add while 31 threads slept.)
                let av = &vals[a.0 as usize];
                let bv = &vals[b.0 as usize];
                let mut out = rc.for_overwrite(n);
                self.pool().for_chunks_mut(&mut out, 4096, 4, &|c, oc| {
                    let base = c * 4096;
                    for (i, o) in oc.iter_mut().enumerate() {
                        *o = av[base + i] + bv[base + i];
                    }
                });
                rc.set(vals, dst.0 as usize, out);
            }
            // Broadcast bias: add the length-`n` `bias` to each of `rows` rows (Qwen2 q/k/v).
            Op::AddBias {
                x,
                bias,
                dst,
                rows,
                n,
            } => {
                let (rows, n) = (rows as usize, n as usize);
                let xs = &vals[x.0 as usize];
                let bv = weight(bias); // bias is a bound weight, not an activation
                                       // Rows independent — spin-pool over rows, bit-identical (no whole-input clone).
                let mut out = rc.zeroed(rows * n);
                self.pool().for_chunks_mut(&mut out, n, 1, &|r, orow| {
                    for (c, o) in orow.iter_mut().enumerate() {
                        *o = xs[r * n + c] + bv[c];
                    }
                });
                rc.set(vals, dst.0 as usize, out);
            }
            Op::Scale { x, dst, s, n } => {
                let n = n as usize;
                let xs = &vals[x.0 as usize];
                // Elementwise — chunked spin-pool, bit-identical (no whole-input clone).
                let mut out = rc.zeroed(n);
                self.pool().for_chunks_mut(&mut out, 4096, 4, &|c, oc| {
                    let base = c * 4096;
                    for (i, o) in oc.iter_mut().enumerate() {
                        *o = xs[base + i] * s;
                    }
                });
                rc.set(vals, dst.0 as usize, out);
            }
            // Broadcast multiply: the length-`n` `vec` scales every one of `rows` rows
            // (diffusion-gemma's router input scale — the multiplicative twin of `AddBias`).
            Op::MulVec {
                x,
                vec: vecid,
                dst,
                rows,
                n,
            } => {
                op_tap::record(op_tap::TappedOp::MulVec { rows, n });
                let (rows, n) = (rows as usize, n as usize);
                let xs = &vals[x.0 as usize];
                let vv = weight(vecid); // vec is a bound weight, not an activation
                                        // Rows independent — spin-pool over rows, bit-identical (no whole-input clone).
                let mut out = rc.zeroed(rows * n);
                self.pool().for_chunks_mut(&mut out, n, 1, &|r, orow| {
                    for (c, o) in orow.iter_mut().enumerate() {
                        *o = xs[r * n + c] * vv[c];
                    }
                });
                rc.set(vals, dst.0 as usize, out);
            }
            // Prism's block Walsh-Hadamard transform — see the `Op::Hadamard` doc. Rows are
            // independent; each is transformed in its own output row, so `dst` may be `x`.
            Op::Hadamard {
                x,
                signs,
                dst,
                rows,
                n,
                block,
                inverse,
            } => {
                infr_core::graph::check_hadamard(g, op)
                    .map_err(|e| infr_core::error::Error::backend(format!("cpu backend: {e}")))?;
                let (rows, n, block) = (rows as usize, n as usize, block as usize);
                let xs = &vals[x.0 as usize];
                let sv = weight(signs);
                let mut out = rc.zeroed(rows * n);
                self.pool().for_chunks_mut(&mut out, n, 1, &|r, orow| {
                    orow.copy_from_slice(&xs[r * n..(r + 1) * n]);
                    if !inverse {
                        orow.iter_mut().zip(&sv[..n]).for_each(|(o, s)| *o *= s);
                    }
                    orow.chunks_exact_mut(block)
                        .for_each(infr_core::graph::hadamard_block);
                    if inverse {
                        orow.iter_mut().zip(&sv[..n]).for_each(|(o, s)| *o *= s);
                    }
                });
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
            // qwen35moe shared-expert combine: `moe` (routed-MoE output) + sigmoid(`gate[r]`) *
            // `shexp` (the shared expert's own dense FFN output), row-broadcast — see the
            // `Op::MoeSharedExpertAdd` doc. Rows independent — spin-pool over rows, mirrors
            // `Op::MulVec` above (bit-identical, no whole-input clone).
            Op::MoeSharedExpertAdd {
                moe,
                shexp,
                gate,
                dst,
                rows,
                n,
            } => {
                let (rows, n) = (rows as usize, n as usize);
                let mv = &vals[moe.0 as usize];
                let sv = &vals[shexp.0 as usize];
                let gv = &vals[gate.0 as usize]; // [rows] raw pre-sigmoid logits
                let mut out = rc.zeroed(rows * n);
                self.pool().for_chunks_mut(&mut out, n, 1, &|r, orow| {
                    let g = math::sigmoid(gv[r]);
                    for (c, o) in orow.iter_mut().enumerate() {
                        *o = mv[r * n + c] + g * sv[r * n + c];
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
            Op::Softcap { x, dst, cap, n } => {
                let n = n as usize;
                let xs = &vals[x.0 as usize];
                // Pure elementwise map (no cross-element dependency) — safe to fan out over
                // rayon with ZERO numeric change. At the lm_head's shape (256 rows × 262144
                // vocab = ~67M `tanh` calls) this was the single most expensive scalar loop in
                // the interpreter outside `Op::Linear`/`Op::MoeFfn`.
                // Chunked (not per-element zip — 67M one-element items is pure plumbing).
                let mut out = rc.zeroed(n);
                self.pool().for_chunks_mut(&mut out, 4096, 4, &|c, oc| {
                    let base = c * 4096;
                    for (i, o) in oc.iter_mut().enumerate() {
                        *o = xs[base + i] / cap;
                    }
                    math::tanh_slice(oc);
                    for o in oc.iter_mut() {
                        *o *= cap;
                    }
                });
                rc.set(vals, dst.0 as usize, out);
            }
            Op::EmbedGather {
                ids,
                table,
                dst,
                rows,
                ne,
                scale,
            } => {
                // Dequantize the selected rows straight from the raw (mmap'd) table bytes —
                // identical math to the load-time dequant that used to build the host f32
                // table, so outputs are bit-equal to the old host-embed path.
                op_tap::record(op_tap::TappedOp::EmbedGather {
                    rows,
                    table: g.desc(table).dtype,
                });
                let (rows, ne) = (rows as usize, ne as usize);
                let buf = bindings.get(table).expect("cpu backend: unbound Weight");
                let bytes = cpu_buf(buf).read();
                let dt = g.desc(table).dtype;
                let total_rows = g.desc(table).numel().checked_div(ne).unwrap_or(0);
                let bpr = bytes.len().checked_div(total_rows).unwrap_or(0);
                let ids_v = vals[ids.0 as usize].clone();
                if ids_v.len() < rows {
                    return Err(self.refuse(format!(
                        "cpu Op::EmbedGather: ids holds {} entries, need {rows}",
                        ids_v.len()
                    )));
                }
                let mut out = rc.zeroed(rows * ne);
                for r in 0..rows {
                    let tok = checked_row_index(ids_v[r], total_rows, "cpu Op::EmbedGather")
                        .map_err(|m| self.refuse(m))?;
                    let start = tok.checked_mul(bpr).ok_or_else(|| {
                        self.refuse(format!(
                            "cpu Op::EmbedGather: byte offset overflow for id {tok}"
                        ))
                    })?;
                    let end = tok
                        .checked_add(1)
                        .and_then(|next| next.checked_mul(bpr))
                        .ok_or_else(|| {
                            self.refuse(format!(
                                "cpu Op::EmbedGather: byte range overflow for id {tok}"
                            ))
                        })?;
                    if end > bytes.len() {
                        return Err(self.refuse(format!(
                            "cpu Op::EmbedGather: id {tok} byte range {start}..{end} exceeds \
                                 table ({} bytes)",
                            bytes.len()
                        )));
                    }
                    let row = bytes_to_f32(&bytes[start..end], dt);
                    for (o, v) in out[r * ne..(r + 1) * ne].iter_mut().zip(&row) {
                        *o = v * scale;
                    }
                }
                rc.set(vals, dst.0 as usize, out);
            }
            Op::GatherI32 {
                ids,
                table,
                dst,
                rows,
                ne,
            } => {
                // `ggml_get_rows` on an I32 table: values are copied, never dequantized. Both
                // `ids` and `dst` are I32 handles, which this interpreter carries as f32-widened
                // plain integers (`bytes_to_f32`'s I32 arm) — the same representation
                // `Op::MoeFfn::expert_ids` reads back.
                let (rows, ne) = (rows as usize, ne as usize);
                let buf = bindings.get(table).expect("cpu backend: unbound Weight");
                let dt = g.desc(table).dtype;
                assert_eq!(
                    dt,
                    DType::I32,
                    "cpu Op::GatherI32: the table must be an I32 tensor"
                );
                // Widen only the ROWS asked for, straight out of the raw (mmap'd) table bytes
                // — same shape as `Op::EmbedGather` above, and for the same reason: the whole
                // table is `n_expert_used * n_vocab` entries and converting all of it per op
                // would allocate megabytes per token to read a handful of integers.
                let bytes = cpu_buf(buf).read();
                let bpr = ne.checked_mul(4).ok_or_else(|| {
                    self.refuse(format!(
                        "cpu Op::GatherI32: row byte stride overflow for ne={ne}"
                    ))
                })?; // I32, one row of `ne`
                let total_rows = bytes.len().checked_div(bpr).unwrap_or(0);
                let ids_v = vals[ids.0 as usize].clone();
                if ids_v.len() < rows {
                    return Err(self.refuse(format!(
                        "cpu Op::GatherI32: ids holds {} entries, need {rows}",
                        ids_v.len()
                    )));
                }
                let mut out = rc.zeroed(rows * ne);
                for r in 0..rows {
                    let tok = checked_row_index(ids_v[r], total_rows, "cpu Op::GatherI32")
                        .map_err(|m| self.refuse(m))?;
                    let start = tok.checked_mul(bpr).ok_or_else(|| {
                        self.refuse(format!(
                            "cpu Op::GatherI32: byte offset overflow for id {tok}"
                        ))
                    })?;
                    let end = tok
                        .checked_add(1)
                        .and_then(|next| next.checked_mul(bpr))
                        .ok_or_else(|| {
                            self.refuse(format!(
                                "cpu Op::GatherI32: byte range overflow for id {tok}"
                            ))
                        })?;
                    if end > bytes.len() {
                        return Err(self.refuse(format!(
                            "cpu Op::GatherI32: id {tok} is past the {total_rows} rows of the \
                                 table"
                        )));
                    }
                    let row = bytes_to_f32(&bytes[start..end], dt);
                    out[r * ne..(r + 1) * ne].copy_from_slice(&row);
                }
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
            Op::Sample {
                x,
                u,
                dst,
                n,
                top_k,
                temp,
                top_p,
            } => {
                // Device-side stochastic sampling — see `sample_token` (top_k == 0 = no
                // truncation; the uniform draw is factored out into the 1-float `u` input).
                let logits = &vals[x.0 as usize][..n as usize];
                let uu = vals[u.0 as usize][0];
                let tok = sample_token(logits, uu, top_k as usize, temp, top_p);
                rc.set(vals, dst.0 as usize, vec![f32::from_bits(tok)]);
            }
            Op::Argmax { x, dst, n, rows } => {
                // Greedy device-side sampling: strict `>` keeps the lowest index on ties —
                // identical to the host sampler's argmax (per row). Each id is stored as a
                // u32 bit-pattern in the f32 slot (the graph's only tensor dtype). rows == 1
                // is the decode loop; rows > 1 is the MTP verify accept (issue #31).
                let n = n as usize;
                let mut out = Vec::with_capacity(rows as usize);
                for r in 0..rows as usize {
                    let xs = &vals[x.0 as usize][r * n..(r + 1) * n];
                    let mut best = f32::NEG_INFINITY;
                    let mut bi = 0u32;
                    for (i, &v) in xs.iter().enumerate() {
                        if v > best {
                            best = v;
                            bi = i as u32;
                        }
                    }
                    out.push(f32::from_bits(bi));
                }
                rc.set(vals, dst.0 as usize, out);
            }
            Op::ArgmaxProb {
                x,
                dst_id,
                dst_prob,
                n,
            } => {
                // Exact reference: this MUST match `infr_llama::mtp::top1_softmax` bit-for-bit
                // (same strict-`>` argmax scan, then the SAME left-to-right `sum_j
                // exp(x[j]-max)` accumulation order) — the CPU backend is the golden oracle the
                // GPU two-stage reduction is checked against (`mtp_head_cpu_vulkan_parity`).
                let n = n as usize;
                let xs = &vals[x.0 as usize][0..n];
                let mut best = f32::NEG_INFINITY;
                let mut bi = 0u32;
                for (i, &v) in xs.iter().enumerate() {
                    if v > best {
                        best = v;
                        bi = i as u32;
                    }
                }
                let mut e = xs.to_vec();
                math::exp_sub_slice(&mut e, best);
                let z: f32 = e.iter().sum();
                rc.set(vals, dst_id.0 as usize, vec![f32::from_bits(bi)]);
                rc.set(vals, dst_prob.0 as usize, vec![1.0 / z]);
            }
            Op::Copy {
                src,
                src_off,
                dst,
                dst_off,
                n,
            } => {
                let (so, dof, n) = (src_off as usize, dst_off as usize, n as usize);
                if src.0 == dst.0 {
                    // Aliasing copy within one tensor: a temp is required (can't borrow the
                    // same Vec mutably and immutably). Clone only the read window.
                    let s = vals[src.0 as usize][so..so + n].to_vec();
                    vals[dst.0 as usize][dof..dof + n].copy_from_slice(&s);
                } else {
                    let (s, d) = borrow_two_mut(vals, src.0 as usize, dst.0 as usize);
                    d[dof..dof + n].copy_from_slice(&s[so..so + n]);
                }
            }
            Op::CopyStrided {
                src,
                src_off,
                src_stride,
                dst,
                dst_off,
                dst_stride,
                rows,
                n,
            } => {
                let (so, ss, dof, ds, n) = (
                    src_off as usize,
                    src_stride as usize,
                    dst_off as usize,
                    dst_stride as usize,
                    n as usize,
                );
                if src.0 == dst.0 {
                    // Aliasing strided copy: clone the source rows (can't hold &s and &mut d on
                    // one Vec). Rare — kept correct rather than fast.
                    let s = vals[src.0 as usize].clone();
                    let d = &mut vals[dst.0 as usize];
                    for r in 0..rows as usize {
                        d[dof + r * ds..dof + r * ds + n]
                            .copy_from_slice(&s[so + r * ss..so + r * ss + n]);
                    }
                } else {
                    let (s, d) = borrow_two_mut(vals, src.0 as usize, dst.0 as usize);
                    for r in 0..rows as usize {
                        d[dof + r * ds..dof + r * ds + n]
                            .copy_from_slice(&s[so + r * ss..so + r * ss + n]);
                    }
                }
            }
            Op::MoeFfn {
                x,
                router_x,
                router,
                gate_exps,
                up_exps,
                down_exps,
                down_scale,
                fused_gate_up,
                dst,
                ne,
                n_expert,
                n_used,
                n_ff_exp,
                scale,
                act,
                gating,
                norm_w,
                weight_before,
                ep_band: _, // EP is a Vulkan-only path; the CPU reference always runs full-expert
                exp_probs_b,
                n_expert_groups,
                n_expert_groups_used,
                expert_ids,
                swiglu_clamp,
            } => {
                // `weight_before` folds the routing weight into gate/up BEFORE the activation,
                // so a clamp alongside it would clamp the weighted values — a combination no
                // reference defines (llama4 has no clamp, V4 has no weight_before).
                assert!(
                    swiglu_clamp.is_none()
                        || (!matches!(act, Activation::Sigmoid) && !weight_before),
                    "cpu Op::MoeFfn: swiglu_clamp is defined for the gated SiLU/GELU forms \
                         with output-side weighting only (llama.cpp clamps in its LLM_FFN_SILU \
                         arm); got act={act:?} weight_before={weight_before}"
                );
                // Hash routing supplies the selection outright, so the two SELECTION-only
                // inputs have nothing left to act on — llama.cpp nulls `exp_probs_b` on a hash
                // layer for exactly this reason. Refuse rather than ignore them silently.
                assert!(
                    expert_ids.is_none() || (exp_probs_b.is_none() && n_expert_groups <= 1),
                    "cpu Op::MoeFfn: expert_ids (hash routing) supplies the selection, so \
                         exp_probs_b (bias: {}) and group routing (groups: {n_expert_groups}) \
                         have nothing to select — they must be absent",
                    exp_probs_b.is_some(),
                );
                let (ne, n_expert, n_used, nffx) = (
                    ne as usize,
                    n_expert as usize,
                    n_used as usize,
                    n_ff_exp as usize,
                );
                if n_expert_groups > 1
                    && n_expert_groups_used > 0
                    && (n_expert == 0 || !n_expert.is_multiple_of(n_expert_groups as usize))
                {
                    return Err(self.refuse(format!(
                        "cpu Op::MoeFfn: n_expert ({n_expert}) is not divisible by \
                             n_expert_groups ({n_expert_groups})"
                    )));
                }
                let xs = rc.copy_of(&vals[x.0 as usize]);
                // `router_x` is usually the SAME tensor as `x` (qwen3moe); diffusion-gemma binds
                // a differently-normalized row (see the `Op::MoeFfn` doc). Clone independently —
                // it may legitimately be a different handle with its own row layout.
                let rxs = rc.copy_of(&vals[router_x.0 as usize]);
                // `x` may hold several rows (the seam's batched prefill): route + run the
                // expert FFN independently per row — the reference semantics for the GPU
                // adapter's GPU-routed batched form.
                let rows = xs.len() / ne;
                let rbuf = bindings.get(router).expect("cpu backend: unbound router");
                let gbuf = bindings
                    .get(gate_exps)
                    .expect("cpu backend: unbound gate_exps");
                let dbuf = bindings
                    .get(down_exps)
                    .expect("cpu backend: unbound down_exps");
                // The router stays locked to the end of the op, the banks from `moe_banks` on;
                // `down_scale` and `exp_probs_b` are read under the router's lock.
                let ubuf_any = (!fused_gate_up)
                    .then(|| bindings.get(up_exps).expect("cpu backend: unbound up_exps"));
                let opt = |id: Option<TensorId>| id.and_then(|id| bindings.get(id));
                refuse_relock(
                    "Op::MoeFfn",
                    ("router", rbuf),
                    &[
                        ("gate_exps", Some(gbuf)),
                        ("up_exps", ubuf_any),
                        ("down_exps", Some(dbuf)),
                        ("down_scale", opt(down_scale)),
                        ("exp_probs_b", opt(exp_probs_b)),
                    ],
                );
                refuse_relock(
                    "Op::MoeFfn",
                    ("gate_exps", gbuf),
                    &[("up_exps", ubuf_any), ("down_exps", Some(dbuf))],
                );
                if let Some(u) = ubuf_any {
                    refuse_relock("Op::MoeFfn", ("up_exps", u), &[("down_exps", Some(dbuf))]);
                }
                let rbytes = cpu_buf(rbuf).read();
                let rdt = g.desc(router).dtype;
                let gdt = g.desc(gate_exps).dtype;
                let ddt = g.desc(down_exps).dtype;
                // Fused: `gate_exps` holds BOTH roles ([ne, 2*n_ff_exp, n_expert], gate rows
                // first); split gets its own separate up_exps/up buffer. The banks themselves
                // are bound only once routing has picked the experts: a bank paged per expert
                // has nothing to read before then.
                let (ubuf, udt) = match ubuf_any {
                    None => (None, gdt),
                    Some(u) => (Some(cpu_buf(u)), g.desc(up_exps).dtype),
                };
                // One expert's byte band in the gate bank: the repack cache's key.
                #[cfg(target_arch = "x86_64")]
                let gst = cpu_buf(gbuf).len_bytes() / n_expert;
                let dscale = down_scale.map(weight); // per-expert scale [n_expert], if any

                // ── Router: ONE batched matvec over every row (router_x is tiny — [n_expert, ne]
                // — so this alone replaces what used to be `rows` separate re-dequants of it),
                // then a per-row softmax + top-`n_used` selection (independent per row, so
                // parallel over rows is safe).
                // Quantized banks take int8 activations at EVERY row count, one row (decode)
                // included: each row is quantized on its own and the expert kernels give a
                // row the same bits in a bucket of any size, so a row's result does not
                // depend on how many rows the op has (`tests/moe_batch_identity.rs`).
                // REFERENCE mode (`CpuBackend::reference`) forces every bank onto
                // `ActsKind::Raw`, so an oracle run has no int8-activation error anywhere.
                let int8_ok = !reference;
                // The emulated reference's three parts: the router, the gate/up GEMMs and the
                // down GEMMs each take their activations as the GPU fed them.
                let remu = moe_emu(op_idx, Part::Router)?;
                let rmin_corr = remu
                    .min_corrections(rdt, ne, &rxs)
                    .map_err(min_err(op_idx))?;
                let rxs = match remu.activations(rdt, ne, &rxs).map_err(emu_err)? {
                    Some(r) => r,
                    None => rxs,
                };
                let pool = self.pool();
                let logits_all: Vec<f32> = moe::router_logits::<CAP>(
                    pool,
                    &rbytes,
                    rdt,
                    ne,
                    n_expert,
                    &rxs,
                    rmin_corr.as_deref(),
                    rows,
                    int8_ok,
                    self.packed_tile(),
                );
                struct RouteRow {
                    /// Selected experts, sorted by DESCENDING router prob — the same order the
                    /// original per-row loop accumulated in. On a HASH-routed layer these are
                    /// the supplied ids in their table order instead (nothing sorts them).
                    idx: Vec<usize>,
                    /// Final per-expert weight (renormalized top-k prob × `scale`), aligned to `idx`.
                    w: Vec<f32>,
                }
                // DeepSeek V4 hash routing: the selection arrives as an already-gathered
                // `[rows, n_used]` I32 tensor, widened to f32 by `bytes_to_f32` like every
                // other integer input, so every selection step below is SKIPPED, not computed
                // and overwritten. The router GEMM above still ran: llama.cpp's `build_moe_ffn`
                // takes the routing WEIGHTS from `ggml_get_rows(probs, selected_experts)` even
                // when the ids are supplied, so the probs are still needed.
                let hash_ids: Option<Vec<usize>> = if let Some(id) = expert_ids {
                    let v = &vals[id.0 as usize];
                    let need = rows.checked_mul(n_used).ok_or_else(|| {
                        self.refuse(format!(
                            "cpu Op::MoeFfn: rows ({rows}) * n_used ({n_used}) overflows"
                        ))
                    })?;
                    if v.len() < need {
                        return Err(self.refuse(format!(
                            "cpu Op::MoeFfn: expert_ids holds {} slots but the op routes \
                                 {rows} rows × {n_used} experts",
                            v.len(),
                        )));
                    }
                    let mut parsed = Vec::with_capacity(need);
                    for r in 0..rows {
                        for k in 0..n_used {
                            let e = checked_row_index(
                                v[r * n_used + k],
                                n_expert,
                                "cpu Op::MoeFfn: hash-routed expert id",
                            )
                            .map_err(|m| {
                                self.refuse(format!(
                                    "{m} at (row {r}, slot {k}) — the ids did not come from a \
                                         matching ffn_gate_tid2eid table"
                                ))
                            })?;
                            parsed.push(e);
                        }
                    }
                    Some(parsed)
                } else {
                    None
                };
                let routes: Vec<RouteRow> = pool.collect(rows, &|r| {
                    let logits = &logits_all[r * n_expert..r * n_expert + n_expert];
                    let probs = moe::router_probs(logits, gating);
                    let idx: Vec<usize> = if let Some(hids) = &hash_ids {
                        // Hash-routed (V4): the token's table row IS the selection. Everything
                        // the `else` branch computes — the biased copy, the group scores, the
                        // sort — exists only to RANK experts, so on this path none of it runs
                        // at all rather than running and being overwritten.
                        hids[r * n_used..(r + 1) * n_used].to_vec()
                    } else {
                        let bias = exp_probs_b.map(weight);
                        let scores = moe::selection_scores(
                            &probs,
                            bias.as_ref().map(|b| &b[..]),
                            n_expert_groups,
                            n_expert_groups_used,
                        );
                        moe::top_experts(&scores, n_used)
                    };
                    // `norm_w`: renormalize the selected weights to sum to 1 before scaling
                    // (softmax MoE); llama4 uses the raw sigmoid prob × scale (no renorm).
                    // Hash routing changes nothing here — llama.cpp reads the weights out of
                    // the same unbiased `probs` at the selected ids on either path.
                    let w: Vec<f32> = if norm_w {
                        let wsum: f32 = idx.iter().map(|&e| probs[e]).sum::<f32>().max(1e-20);
                        idx.iter().map(|&e| probs[e] / wsum * scale).collect()
                    } else {
                        idx.iter().map(|&e| probs[e] * scale).collect()
                    };
                    RouteRow { idx, w }
                });

                // ── Phase 3 (threadpool restructure): the per-expert rayon fan-out became a
                // STAGED pipeline of flat task lists on the spin-pool — the same design the
                // Vulkan backend's single-dispatch-per-stage batched MoE uses. Work is
                // reordered, never re-derived: every kernel sees the same bytes in the same
                // per-output order as the old per-expert calls, so outputs stay bit-identical
                // (the (row, rank) bookkeeping below replays the original per-row summation
                // order exactly like the old `row_slots` scatter did).
                //
                // pair = one (row → expert) routing, grouped contiguously by expert:
                let mut buckets: Vec<(usize, usize, usize)> = Vec::new(); // (expert, p0, count)
                let mut pair_row: Vec<usize> = Vec::new();
                let mut pair_bucket: Vec<u32> = Vec::new();
                let mut pair_local: Vec<u32> = Vec::new();
                // llama4 `weight_before_ffn`: the routing weight per (row→expert) pair, folded
                // into that pair's gate/up activations (stage C) instead of the output (stage E).
                let mut pair_w: Vec<f32> = Vec::new();
                // slot_pair[r][rank] = flat pair index — stage E's replay map.
                let mut slot_pair: Vec<Vec<usize>> = routes
                    .iter()
                    .map(|rr| vec![usize::MAX; rr.idx.len()])
                    .collect();
                {
                    let mut expert_tasks: Vec<Vec<(usize, usize)>> = vec![Vec::new(); n_expert];
                    for (r, rr) in routes.iter().enumerate() {
                        for (rank, &e) in rr.idx.iter().enumerate() {
                            expert_tasks[e].push((r, rank));
                        }
                    }
                    for (e, tasks) in expert_tasks.iter().enumerate() {
                        if tasks.is_empty() {
                            continue;
                        }
                        let p0 = pair_row.len();
                        for (i, &(r, rank)) in tasks.iter().enumerate() {
                            slot_pair[r][rank] = pair_row.len();
                            pair_row.push(r);
                            pair_bucket.push(buckets.len() as u32);
                            pair_local.push(i as u32);
                            pair_w.push(routes[r].w[rank]);
                        }
                        buckets.push((e, p0, pair_row.len() - p0));
                    }
                }
                let n_pairs = pair_row.len();
                // The banks, for exactly the experts routing picked. Gate first, down second,
                // up (split banks only) last.
                let routed: Vec<usize> = buckets.iter().map(|&(e, _, _)| e).collect();
                let mut bank_bufs = vec![cpu_buf(gbuf), cpu_buf(dbuf)];
                bank_bufs.extend(ubuf);
                if g.weight_reuse == infr_core::graph::WeightReuse::Done {
                    let by_count: Vec<(usize, usize)> =
                        buckets.iter().map(|&(e, _, n)| (e, n)).collect();
                    let last = routes.last().map_or(&[][..], |r| &r.idx[..]);
                    for b in &bank_bufs {
                        if let CpuStore::PagedExperts { store, bank, .. } = &b.store {
                            let share = store.done_keep_share(*bank, bank_bufs.len());
                            kept_experts.insert(b.uid, paged::done_keep(last, &by_count, share));
                        }
                    }
                }
                let mut banks = self
                    .moe_banks(&bank_bufs, n_expert, &routed, g.weight_reuse)?
                    .into_iter();
                let (gb, db) = (
                    banks.next().expect("gate bank"),
                    banks.next().expect("down bank"),
                );
                let ub = banks.next();
                // `debug.moe_counts`: print the REAL per-expert row-count distribution
                // for this chunk/layer (this CPU interpreter's top-k routing is bit-identical
                // to the GPU's, so this is a host-side stand-in for reading the GPU's own
                // counts/offsets buffers without a mid-graph readback). Used to check whether
                // `matmul_mmq_experts`' BM=32/64 row-tile heuristic (the recorder,
                // MOE_EXPERT_SMALL_TILE_AVG_ROWS) — picked against a MEAN-BALANCED synthetic
                // distribution — still holds up against real (possibly skewed) routing.
                // `debug.moe_counts_dump` additionally dumps the raw
                // per-expert counts array (for feeding into an isolated GPU tile-choice bench,
                // e.g. `moe_expert_row_tile_bench_real_skew` in infr-vulkan's gemm_bench.rs).
                if moe_counts {
                    let mut counts = vec![0usize; n_expert];
                    for &(e, _, c) in buckets.iter() {
                        counts[e] = c;
                    }
                    let mut sorted = counts.clone();
                    sorted.sort_unstable();
                    let sum: usize = counts.iter().sum();
                    let max = *sorted.last().unwrap_or(&0);
                    let min = *sorted.first().unwrap_or(&0);
                    let mean = sum as f64 / n_expert as f64;
                    let p50 = sorted[n_expert / 2];
                    let p90 = sorted[(n_expert * 9) / 10];
                    let nz = counts.iter().filter(|&&c| c > 0).count();
                    let buckets_hist = [0usize, 4, 8, 16, 24, 32, 48, 64, usize::MAX];
                    let mut hist = vec![0usize; buckets_hist.len() - 1];
                    for &c in counts.iter() {
                        for w in 0..buckets_hist.len() - 1 {
                            if c >= buckets_hist[w] && c < buckets_hist[w + 1] {
                                hist[w] += 1;
                                break;
                            }
                        }
                    }
                    let waste = |bm: usize| -> usize {
                        counts
                            .iter()
                            .map(|&c| c.div_ceil(bm).max(1) * bm - c)
                            .sum::<usize>()
                    };
                    let real_tiles = |bm: usize| -> usize {
                        counts.iter().map(|&c| c.div_ceil(bm)).sum::<usize>()
                    };
                    // per-expert OPTIMAL tile from {16,32,64} (min waste, tie -> larger BM
                    // for fewer real tiles / less fixed per-workgroup overhead):
                    let opt_waste: usize = counts
                        .iter()
                        .map(|&c| {
                            [16usize, 32, 64]
                                .iter()
                                .map(|&bm| c.div_ceil(bm).max(1) * bm - c)
                                .min()
                                .unwrap()
                        })
                        .sum();
                    tracing::info!(
                            "MOE_COUNTS rows={rows} n_expert={n_expert} n_used={n_used} \
                             n_pairs={n_pairs} nonzero={nz} min={min} max={max} mean={mean:.2} \
                             p50={p50} p90={p90} hist(0-3,4-7,8-15,16-23,24-31,32-47,48-63,64+)={hist:?} \
                             waste16={} waste32={} waste64={} waste_opt={opt_waste} \
                             tiles16={} tiles32={} tiles64={}",
                            waste(16),
                            waste(32),
                            waste(64),
                            real_tiles(16),
                            real_tiles(32),
                            real_tiles(64),
                        );
                    if moe_counts_dump {
                        tracing::info!("MOE_COUNTS_RAW {counts:?}");
                    }
                }
                let out_gu = if fused_gate_up { 2 * nffx } else { nffx };
                // o-major output offsets per bucket for the gate_up GEMM stage.
                let mut gu_off = vec![0usize; buckets.len() + 1];
                for (b, &(_, _, count)) in buckets.iter().enumerate() {
                    gu_off[b + 1] = gu_off[b] + out_gu * count;
                }
                // Each bucket's token count, which sizes its blocking (`moe::stage_blocking`)
                // and, with `kernels.cpu.moe_largest_first`, orders its tasks.
                let counts: Vec<usize> = buckets.iter().map(|&(_, _, n)| n).collect();
                let moe_blocking = self.cfg.kernels.cpu.moe_blocking;
                // 8-aligned o-chunks (`moe::GEMM_TASK_ROWS`) per bucket — the flat GEMM task
                // list. Dynamic claiming spreads a straggler expert's chunks over every idle
                // thread, which replaces both the old per-expert fan-out AND its nested
                // straggler split.
                let largest_first = self.cfg.kernels.cpu.moe_largest_first;
                let gemm_tasks = |out_f: usize| moe::gemm_tasks(&counts, out_f, largest_first);
                let tile = self.packed_tile();

                // ── Stage A: gate/up activations, quantized ONCE per distinct row (the old
                // per-expert gather re-quantized a row for every expert it routed to), then
                // cloned per pair so each bucket owns a contiguous slice.
                let t_a = std::time::Instant::now();
                let g_kind = expert_acts_kind(gdt, ne, int8_ok);
                let u_kind = if fused_gate_up {
                    g_kind
                } else {
                    expert_acts_kind(udt, ne, int8_ok)
                };
                let need = |k: ActsKind| g_kind == k || u_kind == k;
                let q8_pairs: Vec<Q8> = if need(ActsKind::Super) {
                    let q8_rows: Vec<Q8> =
                        pool.collect(rows, &|r| quantize_q8(&xs[r * ne..r * ne + ne]));
                    pool.collect(n_pairs, &|p| q8_rows[pair_row[p]].clone())
                } else {
                    Vec::new()
                };
                let q832_pairs: Vec<Q8x32> = if need(ActsKind::Blk32) {
                    let q_rows: Vec<Q8x32> =
                        pool.collect(rows, &|r| quantize_q8_32(&xs[r * ne..r * ne + ne]));
                    pool.collect(n_pairs, &|p| q_rows[pair_row[p]].clone())
                } else {
                    Vec::new()
                };
                // The raw rows of the gate GEMM, and of a split up GEMM where an emulation
                // feeds it other values (a candidate quantizer is picked per weight format),
                // and the emulation's min-term corrections of each.
                let mut g_corr: Option<Vec<f32>> = None;
                let mut u_corr: Option<Vec<f32>> = None;
                let (xin_pairs, xup_pairs): (Vec<f32>, Option<Vec<f32>>) = if need(ActsKind::Raw) {
                    let mut v = vec![0f32; n_pairs * ne];
                    pool.for_chunks_mut(&mut v, ne, 4, &|p, dstrow| {
                        dstrow.copy_from_slice(&xs[pair_row[p] * ne..pair_row[p] * ne + ne]);
                    });
                    let gu = moe_emu(op_idx, Part::ExpertsGateUp)?;
                    g_corr = gu.min_corrections(gdt, ne, &v).map_err(min_err(op_idx))?;
                    if !fused_gate_up {
                        u_corr = gu.min_corrections(udt, ne, &v).map_err(min_err(op_idx))?;
                    }
                    let gate = gu.activations(gdt, ne, &v).map_err(emu_err)?;
                    let up = if fused_gate_up {
                        None
                    } else {
                        gu.activations(udt, ne, &v).map_err(emu_err)?
                    };
                    let up = match (&gate, up) {
                        (_, Some(u)) => Some(u),
                        (Some(_), None) if !fused_gate_up => Some(v.clone()),
                        _ => None,
                    };
                    (gate.unwrap_or(v), up)
                } else {
                    (Vec::new(), None)
                };
                let acts_for = |k: ActsKind, b: usize| -> ExpertActs {
                    let (_, p0, count) = buckets[b];
                    match k {
                        ActsKind::Super => ExpertActs::Super(&q8_pairs[p0..p0 + count]),
                        ActsKind::Blk32 => ExpertActs::Blk32(&q832_pairs[p0..p0 + count]),
                        ActsKind::Raw => ExpertActs::Raw {
                            x: &xin_pairs[p0 * ne..(p0 + count) * ne],
                            min_corr: emulation::corr_rows(&g_corr, ne, p0, count),
                        },
                    }
                };
                let up_raw: &[f32] = xup_pairs.as_deref().unwrap_or(&xin_pairs);
                let up_acts_for = |k: ActsKind, b: usize| -> ExpertActs {
                    match k {
                        ActsKind::Raw => {
                            let (_, p0, count) = buckets[b];
                            ExpertActs::Raw {
                                x: &up_raw[p0 * ne..(p0 + count) * ne],
                                min_corr: emulation::corr_rows(&u_corr, ne, p0, count),
                            }
                        }
                        _ => acts_for(k, b),
                    }
                };
                let t_gather = t_a.elapsed();

                // ── Stage B: gate_up GEMMs, o-major per bucket. Cached ilv packs (fused Q4_K
                // + VNNI only, exactly the old gate) are fetched per bucket up front.
                let t_b = std::time::Instant::now();
                #[cfg(target_arch = "x86_64")]
                let gu_packs: Vec<Option<std::sync::Arc<Q4kPack>>> = {
                    let packable = int8_ok
                        && fused_gate_up
                        && gdt == DType::Q4K
                        && ne.is_multiple_of(256)
                        && (2 * nffx).is_multiple_of(8)
                        && q4k_expert_repack_available();
                    if packable {
                        pool.collect(buckets.len(), &|b| {
                            let e = buckets[b].0;
                            // Keyed by the bank buffer's uid + this expert's byte band inside
                            // it, never the slice address — see `repack::PackKey`.
                            Some(self.q4k_pack_for(
                                (cpu_buf(gbuf).uid, e * gst, gst),
                                gb.expert(e),
                                ne,
                                2 * nffx,
                            ))
                        })
                    } else {
                        vec![None; buckets.len()]
                    }
                };
                #[cfg(not(target_arch = "x86_64"))]
                let gu_packs: Vec<Option<std::sync::Arc<Q4kPack>>> = vec![None; buckets.len()];
                let mut gu_all = rc.for_overwrite(gu_off[buckets.len()]);
                let mut up_all: Vec<f32> = if fused_gate_up {
                    Vec::new()
                } else {
                    rc.for_overwrite(gu_off[buckets.len()])
                };
                // The bytes of one token's activation in a stage's `kind`, which size its token
                // blocks. The f32 activations' sizing is never used: `Raw` is not blocked.
                let token_bytes =
                    |kind: ActsKind, q8: &[Q8], q832: &[Q8x32], in_f: usize| match kind {
                        ActsKind::Super => q8.first().map_or(0, Q8::bytes),
                        ActsKind::Blk32 => q832.first().map_or(0, Q8x32::bytes),
                        ActsKind::Raw => 4 * in_f,
                    };
                {
                    let tasks = gemm_tasks(out_gu);
                    let g_blk = moe::stage_blocking::<CAP>(
                        self.tiling(),
                        gdt,
                        g_kind,
                        ne,
                        token_bytes(g_kind, &q8_pairs, &q832_pairs, ne),
                        &counts,
                        &|b| gu_packs[b].is_some(),
                        moe_blocking,
                        tile,
                    );
                    let gu_ptr = pool::SendPtr::new(gu_all.as_mut_ptr());
                    pool.run(tasks.len(), &|t| {
                        let (b, o0, o1) = tasks[t];
                        let (b, o0, o1) = (b as usize, o0 as usize, o1 as usize);
                        let (e, _, count) = buckets[b];
                        // SAFETY: (bucket, o-range) slices of gu_all are disjoint per task.
                        let dst = unsafe {
                            std::slice::from_raw_parts_mut(
                                gu_ptr.get().add(gu_off[b] + o0 * count),
                                (o1 - o0) * count,
                            )
                        };
                        self.note_expert_task(expert_gemm_range::<CAP>(
                            gb.expert(e),
                            gdt,
                            ne,
                            out_gu,
                            &acts_for(g_kind, b),
                            gu_packs[b].as_deref(),
                            g_blk[b],
                            tile,
                            o0,
                            o1,
                            dst,
                        ));
                    });
                    if !fused_gate_up {
                        let ub = ub.as_ref().expect("split gate/up: up_exps missing");
                        let u_blk = moe::stage_blocking::<CAP>(
                            self.tiling(),
                            udt,
                            u_kind,
                            ne,
                            token_bytes(u_kind, &q8_pairs, &q832_pairs, ne),
                            &counts,
                            &|_| false,
                            moe_blocking,
                            tile,
                        );
                        let up_ptr = pool::SendPtr::new(up_all.as_mut_ptr());
                        pool.run(tasks.len(), &|t| {
                            let (b, o0, o1) = tasks[t];
                            let (b, o0, o1) = (b as usize, o0 as usize, o1 as usize);
                            let (e, _, count) = buckets[b];
                            // SAFETY: disjoint (bucket, o-range) slices, as above.
                            let dst = unsafe {
                                std::slice::from_raw_parts_mut(
                                    up_ptr.get().add(gu_off[b] + o0 * count),
                                    (o1 - o0) * count,
                                )
                            };
                            self.note_expert_task(expert_gemm_range::<CAP>(
                                ub.expert(e),
                                udt,
                                ne,
                                nffx,
                                &up_acts_for(u_kind, b),
                                None,
                                u_blk[b],
                                tile,
                                o0,
                                o1,
                                dst,
                            ));
                        });
                    }
                }
                let t_gate_up = t_b.elapsed();

                // ── Stage C: gated activation per pair (strided o-major reads — the same
                // values the old un-transpose+split produced), quantized straight into the
                // representation the DOWN bank's dtype wants.
                let t_c = std::time::Instant::now();
                let d_kind = expert_acts_kind(ddt, nffx, int8_ok);
                let act_row_of = |p: usize| -> Vec<f32> {
                    let b = pair_bucket[p] as usize;
                    let i = pair_local[p] as usize;
                    let count = buckets[b].2;
                    // llama4 weight-before-FFN: scale gate & up by the pair's routing weight
                    // BEFORE the activation. Exact (`gate`/`up` are linear, so `gate(w·x) =
                    // w·gate(x)`): `silu(w·gate)·(w·up)` == applying `w` to the FFN input.
                    let wp = if weight_before { pair_w[p] } else { 1.0 };
                    let mut row = vec![0f32; nffx];
                    if fused_gate_up {
                        let gu = &gu_all[gu_off[b]..gu_off[b] + 2 * nffx * count];
                        gated_act_row(
                            act,
                            swiglu_clamp,
                            &mut row,
                            |f| wp * gu[f * count + i],
                            |f| wp * gu[(nffx + f) * count + i],
                        );
                    } else {
                        let gt = &gu_all[gu_off[b]..gu_off[b] + nffx * count];
                        let ut = &up_all[gu_off[b]..gu_off[b] + nffx * count];
                        gated_act_row(
                            act,
                            swiglu_clamp,
                            &mut row,
                            |f| wp * gt[f * count + i],
                            |f| wp * ut[f * count + i],
                        );
                    }
                    row
                };
                let mut d_corr: Option<Vec<f32>> = None;
                let (dq8_pairs, dq832_pairs, dact_pairs): (Vec<Q8>, Vec<Q8x32>, Vec<f32>) =
                    match d_kind {
                        ActsKind::Super => (
                            pool.collect(n_pairs, &|p| quantize_q8(&act_row_of(p))),
                            Vec::new(),
                            Vec::new(),
                        ),
                        ActsKind::Blk32 => (
                            Vec::new(),
                            pool.collect(n_pairs, &|p| quantize_q8_32(&act_row_of(p))),
                            Vec::new(),
                        ),
                        ActsKind::Raw => {
                            let mut v = vec![0f32; n_pairs * nffx];
                            pool.for_chunks_mut(&mut v, nffx, 1, &|p, dstrow| {
                                dstrow.copy_from_slice(&act_row_of(p));
                            });
                            let demu = moe_emu(op_idx, Part::ExpertsDown)?;
                            d_corr = demu
                                .min_corrections(ddt, nffx, &v)
                                .map_err(min_err(op_idx))?;
                            let v = demu
                                .activations(ddt, nffx, &v)
                                .map_err(emu_err)?
                                .unwrap_or(v);
                            (Vec::new(), Vec::new(), v)
                        }
                    };
                let dacts_for = |b: usize| -> ExpertActs {
                    let (_, p0, count) = buckets[b];
                    match d_kind {
                        ActsKind::Super => ExpertActs::Super(&dq8_pairs[p0..p0 + count]),
                        ActsKind::Blk32 => ExpertActs::Blk32(&dq832_pairs[p0..p0 + count]),
                        ActsKind::Raw => ExpertActs::Raw {
                            x: &dact_pairs[p0 * nffx..(p0 + count) * nffx],
                            min_corr: emulation::corr_rows(&d_corr, nffx, p0, count),
                        },
                    }
                };
                let t_act = t_c.elapsed();

                // ── Stage D: down GEMMs, each task's o-major block un-transposed straight
                // into its pairs' rows of `y_pairs` with the per-expert `down_scale` folded
                // in (`y = s * raw`, the same scale-then-weight order the old per-expert
                // loop applied). The block is still in cache when it is scattered; a separate
                // un-transpose pass over a whole-layer o-major buffer read a fresh line per
                // element (stride `count`).
                let t_d = std::time::Instant::now();
                let mut y_pairs = rc.for_overwrite(n_pairs * ne);
                {
                    let tasks = gemm_tasks(ne);
                    let d_blk = moe::stage_blocking::<CAP>(
                        self.tiling(),
                        ddt,
                        d_kind,
                        nffx,
                        token_bytes(d_kind, &dq8_pairs, &dq832_pairs, nffx),
                        &counts,
                        &|_| false,
                        moe_blocking,
                        tile,
                    );
                    let y_ptr = pool::SendPtr::new(y_pairs.as_mut_ptr());
                    pool.run(tasks.len(), &|t| {
                        let (b, o0, o1) = tasks[t];
                        let (b, o0, o1) = (b as usize, o0 as usize, o1 as usize);
                        let (e, p0, count) = buckets[b];
                        let s_e = dscale.as_ref().map(|ds| ds[e]);
                        moe::with_block_scratch((o1 - o0) * count, |blk| {
                            self.note_expert_task(expert_gemm_range::<CAP>(
                                db.expert(e),
                                ddt,
                                nffx,
                                ne,
                                &dacts_for(b),
                                None,
                                d_blk[b],
                                tile,
                                o0,
                                o1,
                                blk,
                            ));
                            for i in 0..count {
                                // SAFETY: pair rows `p0..p0 + count` belong to bucket `b`
                                // alone and columns `o0..o1` to this task, so tasks write
                                // disjoint ranges of `y_pairs`, which outlives the `run`.
                                let yrow = unsafe {
                                    std::slice::from_raw_parts_mut(
                                        y_ptr.get().add((p0 + i) * ne + o0),
                                        o1 - o0,
                                    )
                                };
                                for (d, y) in yrow.iter_mut().enumerate() {
                                    *y = match s_e {
                                        Some(s_e) => blk[d * count + i] * s_e,
                                        None => blk[d * count + i],
                                    };
                                }
                            }
                        });
                    });
                }
                let t_down = t_d.elapsed();
                if prof_ops {
                    let (mut bmin, mut bmax, mut single) = (usize::MAX, 0usize, 0usize);
                    for &(_, _, c) in &buckets {
                        bmin = bmin.min(c);
                        bmax = bmax.max(c);
                        single += (c == 1) as usize;
                    }
                    tracing::info!(
                            "[prof-moe] gather {:.2}ms gate_up {:.2}ms act {:.2}ms down {:.2}ms  bucket[min={},max={}] active={} single={}",
                            t_gather.as_secs_f64() * 1e3,
                            t_gate_up.as_secs_f64() * 1e3,
                            t_act.as_secs_f64() * 1e3,
                            t_down.as_secs_f64() * 1e3,
                            bmin,
                            bmax,
                            buckets.len(),
                            single,
                        );
                }

                // ── Stage E: accumulate each row's expert contributions in the SAME order
                // the original per-row loop used (rank order = idx sorted by descending
                // router prob) — bit-identical to the old row_slots scatter+accumulate.
                let mut out = rc.zeroed(rows * ne);
                pool.for_chunks_mut(&mut out, ne, 1, &|r, orow| {
                    let rr = &routes[r];
                    for (rank, &p) in slot_pair[r].iter().enumerate() {
                        debug_assert_ne!(p, usize::MAX);
                        // weight_before already folded the routing weight into stage C.
                        let w_e = if weight_before { 1.0 } else { rr.w[rank] };
                        let y = &y_pairs[p * ne..p * ne + ne];
                        for (o, &yv) in orow.iter_mut().zip(y) {
                            *o += w_e * yv;
                        }
                    }
                });
                rc.set(vals, dst.0 as usize, out);
                for stage in [gu_all, up_all, y_pairs, xs, rxs] {
                    rc.give(stage);
                }
            }
            Op::MoeRoute {
                router_x,
                router,
                exp_probs_b,
                dst_ids,
                dst_scores,
                ne,
                n_expert,
                n_used,
                gating,
                n_expert_groups,
                n_expert_groups_used,
            } => {
                // `Op::MoeFfn`'s selection and nothing after it, through the helpers that op
                // routes with, so the two select the same experts from the same operands.
                let (ne, n_expert, n_used) = (ne as usize, n_expert as usize, n_used as usize);
                if n_expert_groups > 1
                    && n_expert_groups_used > 0
                    && (n_expert == 0 || !n_expert.is_multiple_of(n_expert_groups as usize))
                {
                    return Err(self.refuse(format!(
                        "cpu Op::MoeRoute: n_expert ({n_expert}) is not divisible by \
                             n_expert_groups ({n_expert_groups})"
                    )));
                }
                let rxs = rc.copy_of(&vals[router_x.0 as usize]);
                let rdt = g.desc(router).dtype;
                let remu = moe_router_emu(op_idx)?;
                let rmin_corr = remu
                    .min_corrections(rdt, ne, &rxs)
                    .map_err(min_err(op_idx))?;
                let rxs = match remu.activations(rdt, ne, &rxs).map_err(emu_err)? {
                    Some(r) => r,
                    None => rxs,
                };
                let rows = rxs.len() / ne;
                let rbuf = bindings.get(router).expect("cpu backend: unbound router");
                refuse_relock(
                    "Op::MoeRoute",
                    ("router", rbuf),
                    &[("exp_probs_b", exp_probs_b.and_then(|id| bindings.get(id)))],
                );
                let logits_all = {
                    let rbytes = cpu_buf(rbuf).read();
                    moe::router_logits::<CAP>(
                        self.pool(),
                        &rbytes,
                        rdt,
                        ne,
                        n_expert,
                        &rxs,
                        rmin_corr.as_deref(),
                        rows,
                        !reference,
                        self.packed_tile(),
                    )
                };
                let bias = exp_probs_b.map(weight);
                let mut ids = rc.zeroed(rows * n_used);
                let mut scores_all = dst_scores.map(|_| Vec::with_capacity(rows * n_expert));
                for r in 0..rows {
                    let probs =
                        moe::router_probs(&logits_all[r * n_expert..(r + 1) * n_expert], gating);
                    let scores = moe::selection_scores(
                        &probs,
                        bias.as_ref().map(|b| &b[..]),
                        n_expert_groups,
                        n_expert_groups_used,
                    );
                    for (slot, e) in ids[r * n_used..(r + 1) * n_used]
                        .iter_mut()
                        .zip(moe::top_experts(&scores, n_used))
                    {
                        *slot = f32::from_bits(e as u32);
                    }
                    if let Some(all) = &mut scores_all {
                        all.extend_from_slice(&scores);
                    }
                }
                rc.set(vals, dst_ids.0 as usize, ids);
                if let (Some(id), Some(all)) = (dst_scores, scores_all) {
                    rc.set(vals, id.0 as usize, all);
                }
            }
            Op::Conv1dSilu {
                x,
                weight: w,
                state,
                dst,
                rows,
                channels,
                kernel,
            } => {
                let (rr, cc, kk) = (rows as usize, channels as usize, kernel as usize);
                let ws = weight(w); // [channels, kernel] row-major (per-channel kernel)
                debug_assert_ne!(x, state, "Conv1dSilu reads its own history as input");
                // Taken out for the call so the history can be written while `x` is read.
                let mut st = std::mem::take(&mut vals[state.0 as usize]);
                let mut out = rc.for_overwrite(rr * cc);
                let xs = &vals[x.0 as usize]; // [rows, channels]
                conv1d_silu(self.pool(), xs, &ws, &mut st, &mut out, rr, cc, kk);
                vals[state.0 as usize] = st;
                rc.set(vals, dst.0 as usize, out);
            }
            Op::ShortConv {
                bcx,
                weight: w,
                state,
                dst,
                rows,
                channels,
                kernel,
            } => {
                let (rr, cc, kk) = (rows as usize, channels as usize, kernel as usize);
                let ws = weight(w); // [channels, kernel]
                debug_assert_ne!(bcx, state, "ShortConv reads its own history as input");
                // Taken out for the call so the history can be written while `bcx` is read.
                let mut st = std::mem::take(&mut vals[state.0 as usize]);
                let mut out = rc.for_overwrite(rr * cc);
                short_conv(
                    self.pool(),
                    &vals[bcx.0 as usize],
                    &ws,
                    &mut st,
                    &mut out,
                    rr,
                    cc,
                    kk,
                );
                vals[state.0 as usize] = st;
                rc.set(vals, dst.0 as usize, out);
            }
            Op::DeltaNet {
                q,
                k,
                v,
                b,
                a,
                a_coef,
                dt_bias,
                state,
                dst,
                rows,
                n_vhead,
                n_khead,
                head_k,
                head_v,
                eps,
                src_stride,
                ..
            } => {
                let (rr, nv, nk, kd, vd) = (
                    rows as usize,
                    n_vhead as usize,
                    n_khead as usize,
                    head_k as usize,
                    head_v as usize,
                );
                let qf_raw = vals[q.0 as usize].clone();
                let src_stride = src_stride as usize;
                // For strided DeltaNet, q/k/v share one buffer; extract packed arrays. Only
                // `qf_raw` is read on that path — defer the k/v clones to the non-strided branch
                // that actually consumes them.
                let (qf, kf, vf) = if src_stride > 0 {
                    let mut qv = vec![0f32; rr * nk * kd];
                    let mut kv = vec![0f32; rr * nk * kd];
                    let mut vv = vec![0f32; rr * nv * vd];
                    for t in 0..rr {
                        let row = t * src_stride;
                        qv[t * nk * kd..(t + 1) * nk * kd]
                            .copy_from_slice(&qf_raw[row..row + nk * kd]);
                        kv[t * nk * kd..(t + 1) * nk * kd]
                            .copy_from_slice(&qf_raw[row + nk * kd..row + 2 * nk * kd]);
                        vv[t * nv * vd..(t + 1) * nv * vd].copy_from_slice(
                            &qf_raw[row + 2 * nk * kd..row + 2 * nk * kd + nv * vd],
                        );
                    }
                    (qv, kv, vv)
                } else {
                    let kf_raw = vals[k.0 as usize].clone();
                    let vf_raw = vals[v.0 as usize].clone();
                    (qf_raw, kf_raw, vf_raw)
                };
                // [rows, nk*kd], [rows, nk*kd], [rows, nv*vd]
                let bf = vals[b.0 as usize].clone(); // [rows, nv]
                let af = vals[a.0 as usize].clone();
                let acoef = weight(a_coef);
                let dtb = weight(dt_bias);
                let st = &mut vals[state.0 as usize]; // [nv, kd, vd]
                                                      // The token scan is inherently sequential (state S carries across tokens), but
                                                      // value heads are fully independent — parallelize the per-head t-scan (see
                                                      // `deltanet_scan`). Bit-identical to the old serial nest: same float ops, order.
                let out = deltanet_scan(
                    self.pool(),
                    &qf,
                    &kf,
                    &vf,
                    &bf,
                    &af,
                    &acoef,
                    &dtb,
                    st,
                    rr,
                    nv,
                    nk,
                    kd,
                    vd,
                    eps,
                );
                rc.set(vals, dst.0 as usize, out);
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
            Op::HyperConnectMix {
                mixes,
                scale,
                base,
                pre,
                gates,
                rows,
                hc,
                eps,
                n_iter,
            } => {
                let (rows, hc) = (rows as usize, hc as usize);
                hyper_check_hc(hc, "cpu Op::HyperConnectMix");
                assert!(
                    n_iter >= 1,
                    "cpu Op::HyperConnectMix: n_iter {n_iter} — Sinkhorn runs at least one \
                         normalisation over src"
                );
                let mx = &vals[mixes.0 as usize];
                let sc = weight(scale);
                let bs = weight(base);
                // The head form's `mixes` is the `pre` chunk alone (its `output_hc_fn` is
                // `{hc_dim, hc}`) — see `Op::HyperConnectMix`'s doc.
                let (mix_dim, n_scale) = if gates.is_some() {
                    ((2 + hc) * hc, 3)
                } else {
                    (hc, 1)
                };
                assert!(
                    mx.len() >= rows * mix_dim && sc.len() >= n_scale && bs.len() >= mix_dim,
                    "cpu Op::HyperConnectMix: mixes {} / scale {} / base {} too small for rows \
                         {rows}, hc {hc} (needs {}, {n_scale}, {mix_dim})",
                    mx.len(),
                    sc.len(),
                    bs.len(),
                    rows * mix_dim,
                );
                let mut pre_out = vec![0f32; rows * hc];
                for (t, p) in pre_out.chunks_exact_mut(hc).enumerate() {
                    for (h, o) in p.iter_mut().enumerate() {
                        let z = mx[t * mix_dim + h] * sc[0] + bs[h];
                        // sigmoid, then + eps — the FOURTH eps site (`ggml_scale_bias(pre,
                        // 1.0f, eps)`), distinct from the three inside Sinkhorn.
                        *o = math::sigmoid(z) + eps;
                    }
                }
                // Every output is built before any is stored: `mx`/`sc`/`bs` borrow `vals`.
                let gate_out = gates.map(|infr_core::graph::HyperGates { post, comb }| {
                    let mut post_out = vec![0f32; rows * hc];
                    for (t, p) in post_out.chunks_exact_mut(hc).enumerate() {
                        for (h, o) in p.iter_mut().enumerate() {
                            let z = mx[t * mix_dim + hc + h] * sc[1] + bs[hc + h];
                            // sigmoid, then × 2 — NOT + eps. Adjacent chunk, different tail.
                            *o = 2.0 / (1.0 + math::exp(-z));
                        }
                    }
                    let mut comb_out = vec![0f32; rows * hc * hc];
                    // Rows are independent; each is a `hc*hc` Sinkhorn, so the grain is a whole
                    // token's matrix.
                    self.pool()
                        .for_chunks_mut(&mut comb_out, hc * hc, 8, &|t, m| {
                            // comb's chunk starts at 2*hc and its flat index is `dst + hc*src`
                            // — the same layout Sinkhorn and `Op::HyperConnectPost` read.
                            for (i, o) in m.iter_mut().enumerate() {
                                *o = mx[t * mix_dim + 2 * hc + i] * sc[2] + bs[2 * hc + i];
                            }
                            hyper_sinkhorn(m, hc, eps, n_iter);
                        });
                    (post, post_out, comb, comb_out)
                });
                rc.set(vals, pre.0 as usize, pre_out);
                if let Some((post, post_out, comb, comb_out)) = gate_out {
                    rc.set(vals, post.0 as usize, post_out);
                    rc.set(vals, comb.0 as usize, comb_out);
                }
            }
            Op::HyperConnectPre {
                x,
                weights,
                dst,
                rows,
                hc,
                n_embd,
            } => {
                let (rows, hc, ne) = (rows as usize, hc as usize, n_embd as usize);
                hyper_check_hc(hc, "cpu Op::HyperConnectPre");
                let xs = &vals[x.0 as usize];
                let ws = &vals[weights.0 as usize];
                let mut out = rc.zeroed(rows * ne);
                self.pool().for_chunks_mut(&mut out, ne, 1, &|t, o| {
                    // dst[t, i] = Σ_h x[t, h, i] * w[t, h], h ASCENDING — the accumulation
                    // order llama.cpp's chain of `ggml_add`s builds up.
                    for h in 0..hc {
                        let w = ws[t * hc + h];
                        let xr = &xs[(t * hc + h) * ne..][..ne];
                        dots.axpy(o, xr, w);
                    }
                });
                rc.set(vals, dst.0 as usize, out);
            }
            Op::HyperConnectPost {
                x,
                residual,
                post,
                comb,
                dst,
                rows,
                hc,
                n_embd,
            } => {
                let (rows, hc, ne) = (rows as usize, hc as usize, n_embd as usize);
                hyper_check_hc(hc, "cpu Op::HyperConnectPost");
                let xs = &vals[x.0 as usize];
                let rs = &vals[residual.0 as usize];
                let ps = &vals[post.0 as usize];
                let cs = &vals[comb.0 as usize];
                let mut out = rc.zeroed(rows * hc * ne);
                // One chunk per (token, dst stream).
                self.pool().for_chunks_mut(&mut out, ne, 4, &|c, o| {
                    let (t, d) = (c / hc, c % hc);
                    let xr = &xs[t * ne..][..ne];
                    let g = ps[t * hc + d];
                    for (o, &xv) in o.iter_mut().zip(xr) {
                        *o = xv * g;
                    }
                    for src in 0..hc {
                        // comb[t, dst, src] at `dst + hc*src` — transposing this is the
                        // failure `Op::HyperConnectMix`'s doc warns about.
                        let w = cs[t * hc * hc + d + hc * src];
                        let rr = &rs[(t * hc + src) * ne..][..ne];
                        dots.axpy(o, rr, w);
                    }
                });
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
pub(crate) fn checked_row_index(
    raw: f32,
    limit: usize,
    ctx: &str,
) -> std::result::Result<usize, String> {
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
