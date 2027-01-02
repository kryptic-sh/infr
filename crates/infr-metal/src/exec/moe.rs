//! `run_op`'s arms for mixture of experts.

use super::moe_grouped::{CMM_ID_THREADS, moe_grouped_kernels, takes_grouped};
use super::*;

/// Gated-FFN activation applied to the gate value (the CPU backend's, element by element).
fn act_fn(act: infr_core::graph::Activation, g: f32) -> f32 {
    use infr_core::graph::{Activation, SWIGLU_OAI_ALPHA, SWIGLU_OAI_LIMIT};
    match act {
        Activation::Silu => math::silu(g),
        // gelu_pytorch_tanh: 0.5 g (1 + tanh(√(2/π)·(g + 0.044715 g³)))
        Activation::Gelu => math::gelu_tanh(g),
        Activation::GeluErf => math::gelu_erf(g),
        Activation::Sigmoid => math::sigmoid(g),
        Activation::ReluSquared => {
            let r = g.max(0.0);
            r * r
        }
        Activation::SwigluOai => {
            let gx = g.min(SWIGLU_OAI_LIMIT);
            gx / (1.0 + math::exp(-SWIGLU_OAI_ALPHA * gx))
        }
        Activation::Situ { beta, .. } => (math::tanh(g / beta) * beta) * math::sigmoid(g),
    }
}

/// Full `(gate, up)` gated activation for the host MoE path.
fn gated_act_eval(
    act: infr_core::graph::Activation,
    swiglu_clamp: Option<infr_core::graph::SwigluClamp>,
    g: f32,
    u: f32,
) -> f32 {
    use infr_core::graph::{Activation, SWIGLU_OAI_LIMIT, SwigluClamp};
    match act {
        Activation::SwigluOai => {
            act_fn(act, g) * (u.clamp(-SWIGLU_OAI_LIMIT, SWIGLU_OAI_LIMIT) + 1.0)
        }
        Activation::Situ { linear_beta, .. } => {
            let uy = if linear_beta > 0.0 {
                math::tanh(u / linear_beta) * linear_beta
            } else {
                u
            };
            act_fn(act, g) * uy
        }
        _ => match swiglu_clamp {
            None => act_fn(act, g) * u,
            Some(SwigluClamp::PreAct(l)) => act_fn(act, g.min(l)) * u.clamp(-l, l),
            Some(SwigluClamp::PostAct(l)) => act_fn(act, g).min(l) * u.clamp(-l, l),
        },
    }
}

/// One row's router probabilities across all 4 [`MoeGating`](infr_core::graph::MoeGating) modes,
/// matching the CPU reference (`infr_cpu::moe::routing::router_probs`).
fn host_router_probs(logits: &[f32], gating: infr_core::graph::MoeGating) -> Vec<f32> {
    use infr_core::graph::MoeGating;
    match gating {
        MoeGating::Softmax => {
            let maxl = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let mut p = logits.to_vec();
            math::exp_sub_slice(&mut p, maxl);
            let psum: f32 = p.iter().sum();
            for v in p.iter_mut() {
                *v /= psum;
            }
            p
        }
        MoeGating::Sigmoid => {
            let mut p = logits.to_vec();
            math::sigmoid_slice(&mut p);
            p
        }
        MoeGating::SqrtSoftplus => logits
            .iter()
            .map(|&v| {
                let sp = if v > 20.0 {
                    v
                } else {
                    math::ln(1.0_f32 + math::exp(v))
                };
                sp.max(0.0).sqrt()
            })
            .collect(),
        MoeGating::SoftmaxWeight => logits.to_vec(),
    }
}

/// One row's selection scores: gated probabilities plus optional `exp_probs_b`, with non-selected
/// expert groups masked to `-inf` (matching `infr_cpu::moe::routing::selection_scores`).
fn host_selection_scores(
    probs: &[f32],
    bias: Option<&[f32]>,
    n_expert_groups: usize,
    n_expert_groups_used: usize,
) -> Vec<f32> {
    let n_expert = probs.len();
    let mut sel: Vec<f32> = match bias {
        Some(b) => probs.iter().zip(b).map(|(p, b)| p + b).collect(),
        None => probs.to_vec(),
    };
    if n_expert_groups > 1
        && n_expert_groups_used > 0
        && n_expert > 0
        && n_expert.is_multiple_of(n_expert_groups)
    {
        let n_per = n_expert / n_expert_groups;
        let mut gscores = vec![f32::NEG_INFINITY; n_expert_groups];
        for (g_idx, gscore) in gscores.iter_mut().enumerate() {
            let base = g_idx * n_per;
            let mut best = [f32::NEG_INFINITY; 2];
            for &s in &sel[base..base + n_per] {
                if s > best[0] {
                    best[1] = best[0];
                    best[0] = s;
                } else if s > best[1] {
                    best[1] = s;
                }
            }
            *gscore = best[0] + best[1];
        }
        let mut gidx: Vec<usize> = (0..n_expert_groups).collect();
        gidx.sort_by(|&a, &b| gscores[b].total_cmp(&gscores[a]));
        gidx.truncate(n_expert_groups_used);
        let mut chosen = vec![false; n_expert_groups];
        for &g_idx in &gidx {
            chosen[g_idx] = true;
        }
        for (g_idx, &keep) in chosen.iter().enumerate() {
            if !keep {
                for s in sel[g_idx * n_per..(g_idx + 1) * n_per].iter_mut() {
                    *s = f32::NEG_INFINITY;
                }
            }
        }
    }
    sel
}

/// Top-`n_used` expert indices sorted descending by score (lowest index first on ties).
fn host_top_experts(scores: &[f32], n_used: usize) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..scores.len()).collect();
    idx.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]));
    idx.truncate(n_used);
    idx
}

/// Rows per chunk of the device path, which bounds the expert scratch.
const CHUNK: usize = 256;

/// Scratch pool tag of the grouped path's per-row scales for the down projection's activations
/// (`MetalBackend::scratch_buf` keys one pooled buffer per tag; used by no other caller).
const SCRATCH_MOE_SROW_ACT: u8 = 35;

/// One `Op::MoeFfn` once the refusals have passed, for whichever path takes it.
#[derive(Clone, Copy)]
struct MoeArgs {
    x: TensorId,
    router_x: TensorId,
    router: TensorId,
    gate_exps: TensorId,
    up_exps: TensorId,
    down_exps: TensorId,
    in_scale: Option<TensorId>,
    down_scale: Option<TensorId>,
    fused_gate_up: bool,
    ungated: bool,
    router_ne: usize,
    dst: TensorId,
    ne: usize,
    n_expert: usize,
    n_used: usize,
    nffx: usize,
    scale: f32,
    act: infr_core::graph::Activation,
    gating: infr_core::graph::MoeGating,
    norm_w: bool,
    weight_before: bool,
    n_expert_groups: usize,
    n_expert_groups_used: usize,
    expert_ids: Option<TensorId>,
    exp_probs_b: Option<TensorId>,
    router_b: Option<TensorId>,
    gate_exps_b: Option<TensorId>,
    up_exps_b: Option<TensorId>,
    down_exps_b: Option<TensorId>,
    swiglu_clamp: Option<infr_core::graph::SwigluClamp>,
}

/// What every chunk of the device path shares.
struct MoeStages {
    cap: usize,
    bx: Arc<MtlBuffer>,
    bd: Arc<MtlBuffer>,
    tbl: Arc<MtlBuffer>,
    dummy: Arc<MtlBuffer>,
    gbuf: Option<MtlBuffer>,
    ubuf: Option<MtlBuffer>,
    dbuf: MtlBuffer,
    gate_b: Option<Arc<MtlBuffer>>,
    up_b: Option<Arc<MtlBuffer>>,
    down_b: Option<Arc<MtlBuffer>>,
    down_scale_buf: Option<Arc<MtlBuffer>>,
    gate_t: Arc<MtlBuffer>,
    up_t: Arc<MtlBuffer>,
    act_t: Arc<MtlBuffer>,
    ydown: Arc<MtlBuffer>,
    ids: Arc<MtlBuffer>,
    tpe: Arc<MtlBuffer>,
    srow_x: Option<Arc<MtlBuffer>>,
    act_code: u32,
    gdt: DType,
    udt: DType,
    ddt: DType,
}

/// The rows one device iteration covers: `cr` of them from `row0`.
#[derive(Clone, Copy)]
struct Chunk {
    row0: usize,
    cr: usize,
}

impl MetalBackend {
    pub(super) fn moe_ffn(&self, cx: RunCtx<'_, '_>, op: &Op) -> Result<()> {
        let RunCtx { g, bindings, r, .. } = cx;
        let Op::MoeFfn {
            x,
            router_x,
            router,
            gate_exps,
            up_exps,
            down_exps,
            in_scale,
            down_scale,
            fused_gate_up,
            ungated,
            router_ne,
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
            ep_band: _, // EP is a Vulkan-only path; Metal always runs full-expert
            exp_probs_b,
            n_expert_groups,
            n_expert_groups_used,
            expert_ids,
            swiglu_clamp,
            router_b,
            gate_exps_b,
            up_exps_b,
            down_exps_b,
        } = *op
        else {
            unreachable!("`run_op` sends only `Op::MoeFfn` here");
        };
        policy::check_moe_routing(op).map_err(Error::Unsupported)?;
        // Both paths compute every activation, but clamp only the forms that define a clamp.
        let swiglu_clamp =
            policy::check_gated_clamp("MoeFfn", act, swiglu_clamp).map_err(Error::Unsupported)?;
        let (ne, n_expert, n_used, nffx) = (
            ne as usize,
            n_expert as usize,
            n_used as usize,
            n_ff_exp as usize,
        );
        let r_ne = if router_ne == 0 {
            ne
        } else {
            router_ne as usize
        };
        let x_numel = g.desc(x).numel();
        if !x_numel.is_multiple_of(ne) {
            return Err(Error::Unsupported(format!(
                "Metal Op::MoeFfn: input numel {x_numel} is not divisible by ne {ne}"
            )));
        }
        let rows = x_numel / ne;
        if rows == 0 {
            return Ok(());
        }
        if g.desc(router_x).numel() != rows.saturating_mul(r_ne) {
            return Err(Error::Unsupported(format!(
                "Metal Op::MoeFfn: router_x numel {} != rows {rows} * router_ne {r_ne}",
                g.desc(router_x).numel()
            )));
        }
        if g.desc(dst).numel() < x_numel {
            return Err(Error::Unsupported(format!(
                "Metal Op::MoeFfn: dst numel {} < rows*ne {x_numel}",
                g.desc(dst).numel()
            )));
        }
        if g.desc(router).numel() != r_ne.saturating_mul(n_expert) {
            return Err(Error::Unsupported(format!(
                "Metal Op::MoeFfn: router numel {} != router_ne {r_ne} * n_expert {n_expert}",
                g.desc(router).numel()
            )));
        }
        let check_len = |id: Option<TensorId>, name: &str, want: usize| -> Result<()> {
            if let Some(id) = id {
                let got = g.desc(id).numel();
                if got != want {
                    return Err(Error::Unsupported(format!(
                        "Metal Op::MoeFfn: {name} holds {got} values, needs {want}"
                    )));
                }
            }
            Ok(())
        };
        check_len(exp_probs_b, "exp_probs_b", n_expert)?;
        check_len(router_b, "router_b", n_expert)?;
        check_len(gate_exps_b, "gate_exps_b", n_expert.saturating_mul(nffx))?;
        check_len(up_exps_b, "up_exps_b", n_expert.saturating_mul(nffx))?;
        check_len(down_exps_b, "down_exps_b", n_expert.saturating_mul(ne))?;
        check_len(in_scale, "in_scale", n_expert)?;
        check_len(down_scale, "down_scale", n_expert)?;
        let args = MoeArgs {
            x,
            router_x,
            router,
            gate_exps,
            up_exps,
            down_exps,
            in_scale,
            down_scale,
            fused_gate_up,
            ungated,
            router_ne: r_ne,
            dst,
            ne,
            n_expert,
            n_used,
            nffx,
            scale,
            act,
            gating,
            norm_w,
            weight_before,
            n_expert_groups: n_expert_groups as usize,
            n_expert_groups_used: n_expert_groups_used as usize,
            expert_ids,
            exp_probs_b,
            router_b,
            gate_exps_b,
            up_exps_b,
            down_exps_b,
            swiglu_clamp,
        };
        // Device path for supported quantized/F16/BF16 expert banks: router GEMV -> on-device
        // top-k -> expert-batched GEMV stages picking their weight slices from the device expert
        // table -> fused activation -> down projection + weighted reduce. No expert bytes or
        // activations on the host. Falls back to the host path below for unsupported dtypes such
        // as F32 (or when INFR_METAL_MOE=0); see `moe_ffn_on_device`.
        if moe_ffn_on_device(op, g, self.metal()) {
            return self.moe_ffn_device(op, g, bindings, r, &args);
        }
        self.moe_ffn_host(g, bindings, r, &args)
    }

    /// The on-device MoE path, keeping expert bytes and activations off the host:
    /// route on the device, then run the experts chunk by chunk.
    fn moe_ffn_device(
        &self,
        op: &Op,
        g: &infr_core::graph::Graph,
        bindings: &Bindings,
        r: &mut Resident,
        args: &MoeArgs,
    ) -> Result<()> {
        let MoeArgs {
            x,
            gate_exps,
            up_exps,
            down_exps,
            down_scale,
            fused_gate_up,
            ungated,
            dst,
            ne,
            n_expert,
            n_used,
            nffx,
            act,
            gate_exps_b,
            up_exps_b,
            down_exps_b,
            ..
        } = *args;
        // Rows inferred from the bound activation shape (the seam's batched prefill
        // passes [rows, ne]); each row routes independently.
        let rows = g.desc(x).numel() / ne;
        let ddt = g.desc(down_exps).dtype;
        let gdt = if ungated {
            ddt
        } else {
            g.desc(gate_exps).dtype
        };
        let udt = if fused_gate_up {
            gdt
        } else {
            g.desc(up_exps).dtype
        };
        let bx = self.ensure_device(r, x)?;
        let bd = self.dev_dst(r, dst, rows * ne)?;
        let tbl = self.moe_top_k(g, bindings, r, args, rows)?;
        // Bind raw expert weight buffers directly (all device MoE kernels decode native GGUF
        // blocks or F16/BF16 without host repack).
        let dummy = Arc::new(self.zeros_buf(1)?);
        let gbuf = if ungated {
            None
        } else {
            let b = bindings
                .get(gate_exps)
                .ok_or_else(|| Error::Backend("metal Op::MoeFfn: unbound gate_exps".into()))?;
            Some(metal_buf(b).raw.clone())
        };
        let ubuf = if fused_gate_up {
            None
        } else {
            let b = bindings
                .get(up_exps)
                .ok_or_else(|| Error::Backend("metal Op::MoeFfn: unbound up_exps".into()))?;
            Some(metal_buf(b).raw.clone())
        };
        let dbuf = metal_buf(
            bindings
                .get(down_exps)
                .ok_or_else(|| Error::Backend("metal Op::MoeFfn: unbound down_exps".into()))?,
        )
        .raw
        .clone();
        let gate_b = gate_exps_b
            .map(|id| self.weight_buf(id, CacheUse::NonLinear, g, bindings))
            .transpose()?;
        let up_b = up_exps_b
            .map(|id| self.weight_buf(id, CacheUse::NonLinear, g, bindings))
            .transpose()?;
        let down_b = down_exps_b
            .map(|id| self.weight_buf(id, CacheUse::NonLinear, g, bindings))
            .transpose()?;
        let down_scale_buf = down_scale
            .map(|id| self.weight_buf(id, CacheUse::NonLinear, g, bindings))
            .transpose()?;
        let cap = rows.min(CHUNK);
        let gate_elems = if ungated {
            1
        } else if fused_gate_up {
            cap * n_used * (2 * nffx)
        } else {
            cap * n_used * nffx
        };
        let up_elems = if fused_gate_up {
            1
        } else {
            cap * n_used * nffx
        };
        let gate_t = self.scratch_buf(gate_elems, 2)?;
        let up_t = self.scratch_buf(up_elems, 3)?;
        let act_t = self.scratch_buf(cap * n_used * nffx, 4)?;
        let ydown = self.scratch_buf(cap * n_used * ne, 5)?;
        let act_code = policy::gated_act_code(act);
        // Expert-grouped cooperative GEMM for prefill-width shapes on supported `*_cmm_id`
        // quant formats (split or fused gate/up, with or without `down_scale`, without biases,
        // `ungated`, or `weight_before`). All other shapes run chunked GPU GEMVs.
        let grouped_kerns = moe_grouped_kernels(op, g).filter(|&kerns| {
            takes_grouped(rows, ne, nffx, n_expert, kerns, |kn| {
                let pl = self.pipelines.get(kn).ok()?;
                Some(pl.max_total_threads_per_threadgroup() as usize)
            })
        });
        let ids = self.scratch_buf(n_expert * cap, 6)?;
        let tpe = self.scratch_buf(n_expert, 7)?;
        let srow_x = if grouped_kerns.is_some() {
            Some(self.row_scale_f16(r, &bx, rows, ne, 27)?)
        } else {
            None
        };
        let stages = MoeStages {
            cap,
            bx,
            bd,
            tbl,
            dummy,
            gbuf,
            ubuf,
            dbuf,
            gate_b,
            up_b,
            down_b,
            down_scale_buf,
            gate_t,
            up_t,
            act_t,
            ydown,
            ids,
            tpe,
            srow_x,
            act_code,
            gdt,
            udt,
            ddt,
        };
        for row0 in (0..rows).step_by(CHUNK) {
            let cr = (rows - row0).min(CHUNK);
            let chunk = Chunk { row0, cr };
            if let Some(kerns) = grouped_kerns {
                self.moe_chunk_grouped(r, args, &stages, chunk, kerns)?;
            } else {
                self.moe_chunk_gemv(r, args, &stages, chunk)?;
            }
        }
        r.loc[dst.0 as usize] = Loc::Device;
        Ok(())
    }

    /// Router logits for every row, then each row's selected experts and weights; returns that
    /// table.
    fn moe_top_k(
        &self,
        g: &infr_core::graph::Graph,
        bindings: &Bindings,
        r: &mut Resident,
        args: &MoeArgs,
        rows: usize,
    ) -> Result<Arc<MtlBuffer>> {
        let MoeArgs {
            router_x,
            router,
            router_ne,
            n_expert,
            n_used,
            scale,
            gating,
            norm_w,
            n_expert_groups,
            n_expert_groups_used,
            expert_ids,
            exp_probs_b,
            router_b,
            ..
        } = *args;
        // Router logits for ALL rows (one GEMV-per-(row, expert) dispatch over the
        // dequant-cached router weight), optional router_b add, then per-row top-k into the
        // [rows, 2 * n_used] expert table (idx in slots 0..n_used, f32 weights in n_used..2*n_used).
        let brx = self.ensure_device(r, router_x)?;
        let rw = self.weight_buf(router, CacheUse::NonLinear, g, bindings)?;
        let logits = self.scratch_buf(rows * n_expert, 0)?;
        let pso = self.pipelines.get("linear_f32")?;
        let mut p = (rows as u32).to_ne_bytes().to_vec();
        p.extend_from_slice(&(router_ne as u32).to_ne_bytes());
        p.extend_from_slice(&(n_expert as u32).to_ne_bytes());
        self.encode_tg_w(
            r,
            &pso,
            &[brx.as_ref(), rw.as_ref(), logits.as_ref()],
            1 << 2,
            &p,
            rows * n_expert * 32,
            32,
        );
        if let Some(rb_id) = router_b {
            let rb = self.weight_buf(rb_id, CacheUse::NonLinear, g, bindings)?;
            let pso = self.pipelines.get("add_bias_f32")?;
            let total = rows * n_expert;
            let mut bp = (n_expert as u32).to_ne_bytes().to_vec();
            bp.extend_from_slice(&(total as u32).to_ne_bytes());
            self.encode_w(
                r,
                &pso,
                &[logits.as_ref(), rb.as_ref(), logits.as_ref()],
                1 << 2,
                &bp,
                total,
            );
        }
        let tbl = self.scratch_buf(rows * 2 * n_used, 1)?;
        // Hash routing: the pre-gathered `[rows, n_used]` ids replace the kernel's
        // top-k. Absent, `logits` is rebound as a harmless placeholder the kernel
        // never reads (`hash == 0`) — Metal needs every declared buffer bound.
        let hb = match expert_ids {
            Some(hid) => self.ensure_device_i32(r, g, bindings, hid)?,
            None => logits.clone(),
        };
        // The router bias, or the same harmless placeholder (`has_bias == 0`).
        let bb = match exp_probs_b {
            Some(epb) => self.weight_buf(epb, CacheUse::NonLinear, g, bindings)?,
            None => logits.clone(),
        };
        let pso = self.pipelines.get("moe_topk")?;
        let mut p = (n_expert as u32).to_ne_bytes().to_vec();
        p.extend_from_slice(&(n_used as u32).to_ne_bytes());
        p.extend_from_slice(&scale.to_ne_bytes());
        p.extend_from_slice(&policy::moe_gating_code(gating).to_ne_bytes());
        p.extend_from_slice(&u32::from(norm_w).to_ne_bytes());
        p.extend_from_slice(&u32::from(expert_ids.is_some()).to_ne_bytes());
        p.extend_from_slice(&u32::from(exp_probs_b.is_some()).to_ne_bytes());
        p.extend_from_slice(&(n_expert_groups as u32).to_ne_bytes());
        p.extend_from_slice(&(n_expert_groups_used as u32).to_ne_bytes());
        self.encode_tg_w(
            r,
            &pso,
            &[logits.as_ref(), hb.as_ref(), bb.as_ref(), tbl.as_ref()],
            1 << 3,
            &p,
            rows * 32,
            32,
        );
        Ok(tbl)
    }

    /// One chunk through the expert-grouped cooperative GEMMs.
    fn moe_chunk_grouped(
        &self,
        r: &mut Resident,
        args: &MoeArgs,
        stages: &MoeStages,
        chunk: Chunk,
        kerns: [&'static str; 3],
    ) -> Result<()> {
        let MoeArgs {
            ne,
            n_expert,
            n_used,
            nffx,
            fused_gate_up,
            swiglu_clamp,
            ..
        } = *args;
        let MoeStages {
            ref bx,
            ref bd,
            ref tbl,
            ref dummy,
            ref gbuf,
            ref ubuf,
            ref dbuf,
            ref down_scale_buf,
            ref gate_t,
            ref up_t,
            ref act_t,
            ref ydown,
            ref ids,
            ref tpe,
            ref srow_x,
            cap,
            act_code,
            ..
        } = *stages;
        let Chunk { row0, cr } = chunk;
        let [gate_kn, up_kn, down_kn] = kerns;
        // map: one thread per expert scans the chunk's routing table
        let pso = self.pipelines.get("moe_map")?;
        let mut p = (n_expert as u32).to_ne_bytes().to_vec();
        p.extend_from_slice(&(n_used as u32).to_ne_bytes());
        p.extend_from_slice(&(cr as u32).to_ne_bytes());
        p.extend_from_slice(&(row0 as u32).to_ne_bytes());
        p.extend_from_slice(&(cap as u32).to_ne_bytes());
        self.encode_tg(
            r,
            &pso,
            &[tbl.as_ref(), ids.as_ref(), tpe.as_ref()],
            &p,
            n_expert,
            n_expert,
        );
        let ntt = cr.div_ceil(32);
        let idpack = |in_f: usize, out_f: usize, has_down_scale: bool| -> Vec<u8> {
            let mut p = Vec::with_capacity(28);
            p.extend_from_slice(&(in_f as u32).to_ne_bytes());
            p.extend_from_slice(&(out_f as u32).to_ne_bytes());
            p.extend_from_slice(&(n_used as u32).to_ne_bytes());
            p.extend_from_slice(&(cap as u32).to_ne_bytes());
            p.extend_from_slice(&(row0 as u32).to_ne_bytes());
            p.extend_from_slice(&(ntt as u32).to_ne_bytes());
            p.extend_from_slice(&u32::from(has_down_scale).to_ne_bytes());
            p
        };
        let gemm = |me: &Self,
                    r: &mut Resident,
                    kern: &'static str,
                    xb: &MtlBuffer,
                    codes: &MtlBuffer,
                    db: &MtlBuffer,
                    srow: &MtlBuffer,
                    ds: Option<&MtlBuffer>,
                    in_f: usize,
                    out_f: usize|
         -> Result<()> {
            let pso = me.pipelines.get(kern)?;
            me.encode_tg(
                r,
                &pso,
                &[
                    xb,
                    codes,
                    dummy.as_ref(),
                    dummy.as_ref(),
                    db,
                    ids.as_ref(),
                    tpe.as_ref(),
                    tbl.as_ref(),
                    srow,
                    ds.unwrap_or_else(|| dummy.as_ref()),
                ],
                &idpack(in_f, out_f, ds.is_some()),
                n_expert * ntt * (out_f / 64) * CMM_ID_THREADS,
                CMM_ID_THREADS,
            );
            Ok(())
        };
        let srow_x = srow_x
            .as_ref()
            .expect("grouped MoE computes srow_x before chunk loop");
        if fused_gate_up {
            gemm(
                self,
                r,
                gate_kn,
                bx.as_ref(),
                gbuf.as_ref().expect("fused_gate_up MoE requires gate_exps"),
                gate_t.as_ref(),
                srow_x.as_ref(),
                None,
                ne,
                2 * nffx,
            )?;
        } else {
            gemm(
                self,
                r,
                gate_kn,
                bx.as_ref(),
                gbuf.as_ref().expect("grouped MoE requires gate_exps"),
                gate_t.as_ref(),
                srow_x.as_ref(),
                None,
                ne,
                nffx,
            )?;
            gemm(
                self,
                r,
                up_kn,
                bx.as_ref(),
                ubuf.as_ref().expect("grouped MoE requires up_exps"),
                up_t.as_ref(),
                srow_x.as_ref(),
                None,
                ne,
                nffx,
            )?;
        }
        let pso = self.pipelines.get("gatedact_f32")?;
        let mut p = ((cr * n_used) as u32).to_ne_bytes().to_vec();
        p.extend_from_slice(&(nffx as u32).to_ne_bytes());
        p.extend_from_slice(&act_code.to_ne_bytes());
        if fused_gate_up {
            // Fused gate+up rows are packed as [gate[0..nffx], up[0..nffx]] in `gate_t`.
            p.extend_from_slice(&(nffx as u32).to_ne_bytes()); // up_off
            p.extend_from_slice(&((2 * nffx) as u32).to_ne_bytes()); // up_stride
            p.extend_from_slice(&((2 * nffx) as u32).to_ne_bytes()); // gate_stride
            p.extend_from_slice(&0u32.to_ne_bytes()); // gate_block_width
        } else {
            // up_off + up_stride/gate_stride/gate_block_width — all 0 (packed):
            // the shader reads the full GatedActParams, so every dispatch site
            // must push all of it or the tail fields read garbage.
            p.extend_from_slice(&[0u8; 16]);
        }
        let (clamp_mode, clamp_limit) = policy::gated_clamp_params(swiglu_clamp);
        p.extend_from_slice(&clamp_mode.to_ne_bytes());
        p.extend_from_slice(&clamp_limit.to_ne_bytes());
        let (p0, p1) = policy::gated_act_extra_params(args.act);
        p.extend_from_slice(&p0.to_ne_bytes());
        p.extend_from_slice(&p1.to_ne_bytes());
        let up_in = if fused_gate_up {
            gate_t.as_ref()
        } else {
            up_t.as_ref()
        };
        self.encode(
            r,
            &pso,
            &[gate_t.as_ref(), up_in, act_t.as_ref()],
            &p,
            cr * n_used * nffx,
        );
        let srow_act = self.row_scale_f16(r, act_t, cr * n_used, nffx, SCRATCH_MOE_SROW_ACT)?;
        gemm(
            self,
            r,
            down_kn,
            act_t.as_ref(),
            dbuf,
            ydown.as_ref(),
            srow_act.as_ref(),
            down_scale_buf.as_deref(),
            nffx,
            ne,
        )?;
        let pso = self.pipelines.get("moe_reduce")?;
        let mut p = (ne as u32).to_ne_bytes().to_vec();
        p.extend_from_slice(&(n_used as u32).to_ne_bytes());
        p.extend_from_slice(&(cr as u32).to_ne_bytes());
        p.extend_from_slice(&(row0 as u32).to_ne_bytes());
        p.extend_from_slice(&8u32.to_ne_bytes()); // pre_weighted = true
        self.encode(
            r,
            &pso,
            &[
                ydown.as_ref(),
                bd.as_ref(),
                tbl.as_ref(),
                dummy.as_ref(),
                dummy.as_ref(),
            ],
            &p,
            cr * ne,
        );
        Ok(())
    }

    /// One chunk through the expert-batched GEMVs.
    fn moe_chunk_gemv(
        &self,
        r: &mut Resident,
        args: &MoeArgs,
        stages: &MoeStages,
        chunk: Chunk,
    ) -> Result<()> {
        let MoeArgs {
            ne,
            n_used,
            nffx,
            fused_gate_up,
            ungated,
            weight_before,
            swiglu_clamp,
            ..
        } = *args;
        let MoeStages {
            ref bx,
            ref bd,
            ref tbl,
            ref dummy,
            ref gbuf,
            ref ubuf,
            ref dbuf,
            ref gate_b,
            ref up_b,
            ref down_b,
            ref down_scale_buf,
            ref gate_t,
            ref up_t,
            ref act_t,
            ref ydown,
            act_code,
            gdt,
            udt,
            ddt,
            ..
        } = *stages;
        let Chunk { row0, cr } = chunk;
        let pack = |in_f: usize, out_f: usize, is_down: bool| -> Vec<u8> {
            let mut p = (cr as u32).to_ne_bytes().to_vec();
            p.extend_from_slice(&(in_f as u32).to_ne_bytes());
            p.extend_from_slice(&(out_f as u32).to_ne_bytes());
            p.extend_from_slice(&0u32.to_ne_bytes()); // dshift (native kernels)
            p.extend_from_slice(&(n_used as u32).to_ne_bytes());
            p.extend_from_slice(&(row0 as u32).to_ne_bytes());
            p.extend_from_slice(&u32::from(is_down).to_ne_bytes());
            p
        };
        let dispatch_gemv = |me: &Self,
                             r: &mut Resident,
                             kern: &'static str,
                             rpg: usize,
                             xb: &MtlBuffer,
                             codes: &MtlBuffer,
                             out_b: &MtlBuffer,
                             in_f: usize,
                             out_f: usize,
                             is_down: bool|
         -> Result<()> {
            let pso = me.pipelines.get(kern)?;
            let per_out = out_f.div_ceil(rpg);
            me.encode_tg_w(
                r,
                &pso,
                &[
                    xb,
                    codes,
                    dummy.as_ref(),
                    dummy.as_ref(),
                    out_b,
                    tbl.as_ref(),
                ],
                1 << 4,
                &pack(in_f, out_f, is_down),
                cr * n_used * per_out * 32,
                32,
            );
            Ok(())
        };

        if ungated {
            let uk = moe_expert_kerns(udt).expect("the device path's gate checked");
            dispatch_gemv(
                self,
                r,
                uk.plain,
                uk.rows_per_sg,
                bx.as_ref(),
                ubuf.as_ref().expect("ungated MoE requires up_exps"),
                up_t.as_ref(),
                ne,
                nffx,
                false,
            )?;
        } else if fused_gate_up {
            let gk = moe_expert_kerns(gdt).expect("the device path's gate checked");
            dispatch_gemv(
                self,
                r,
                gk.plain,
                gk.rows_per_sg,
                bx.as_ref(),
                gbuf.as_ref().expect("fused_gate_up MoE requires gate_exps"),
                gate_t.as_ref(),
                ne,
                2 * nffx,
                false,
            )?;
        } else {
            let gk = moe_expert_kerns(gdt).expect("the device path's gate checked");
            let uk = moe_expert_kerns(udt).expect("the device path's gate checked");
            dispatch_gemv(
                self,
                r,
                gk.plain,
                gk.rows_per_sg,
                bx.as_ref(),
                gbuf.as_ref().expect("split MoE requires gate_exps"),
                gate_t.as_ref(),
                ne,
                nffx,
                false,
            )?;
            dispatch_gemv(
                self,
                r,
                uk.plain,
                uk.rows_per_sg,
                bx.as_ref(),
                ubuf.as_ref().expect("split MoE requires up_exps"),
                up_t.as_ref(),
                ne,
                nffx,
                false,
            )?;
        }

        let pso = self.pipelines.get("moe_act_f32")?;
        let (clamp_mode, clamp_limit) = policy::gated_clamp_params(swiglu_clamp);
        let (p0, p1) = policy::gated_act_extra_params(args.act);
        let act_flags = u32::from(fused_gate_up)
            | (u32::from(ungated) << 1)
            | (u32::from(weight_before) << 2)
            | (u32::from(gate_b.is_some()) << 3)
            | (u32::from(up_b.is_some()) << 4);
        let mut ap = (cr as u32).to_ne_bytes().to_vec();
        ap.extend_from_slice(&(n_used as u32).to_ne_bytes());
        ap.extend_from_slice(&(nffx as u32).to_ne_bytes());
        ap.extend_from_slice(&(row0 as u32).to_ne_bytes());
        ap.extend_from_slice(&act_code.to_ne_bytes());
        ap.extend_from_slice(&clamp_mode.to_ne_bytes());
        ap.extend_from_slice(&clamp_limit.to_ne_bytes());
        ap.extend_from_slice(&p0.to_ne_bytes());
        ap.extend_from_slice(&p1.to_ne_bytes());
        ap.extend_from_slice(&act_flags.to_ne_bytes());
        self.encode_w(
            r,
            &pso,
            &[
                gate_t.as_ref(),
                up_t.as_ref(),
                gate_b.as_deref().unwrap_or_else(|| dummy.as_ref()),
                up_b.as_deref().unwrap_or_else(|| dummy.as_ref()),
                tbl.as_ref(),
                act_t.as_ref(),
            ],
            1 << 5,
            &ap,
            cr * n_used * nffx,
        );

        let dk = moe_expert_kerns(ddt).expect("the device path's gate checked");
        let use_pre_weighted =
            dk.acc.is_some() && down_b.is_none() && down_scale_buf.is_none() && !weight_before;
        let down_kern = if use_pre_weighted {
            dk.acc.expect("checked is_some")
        } else {
            dk.plain
        };
        dispatch_gemv(
            self,
            r,
            down_kern,
            dk.rows_per_sg,
            act_t.as_ref(),
            dbuf,
            ydown.as_ref(),
            nffx,
            ne,
            true,
        )?;

        let pso = self.pipelines.get("moe_reduce")?;
        let reduce_flags = u32::from(weight_before)
            | (u32::from(down_b.is_some()) << 1)
            | (u32::from(down_scale_buf.is_some()) << 2)
            | (u32::from(use_pre_weighted) << 3);
        let mut p = (ne as u32).to_ne_bytes().to_vec();
        p.extend_from_slice(&(n_used as u32).to_ne_bytes());
        p.extend_from_slice(&(cr as u32).to_ne_bytes());
        p.extend_from_slice(&(row0 as u32).to_ne_bytes());
        p.extend_from_slice(&reduce_flags.to_ne_bytes());
        self.encode_w(
            r,
            &pso,
            &[
                ydown.as_ref(),
                bd.as_ref(),
                tbl.as_ref(),
                down_b.as_deref().unwrap_or_else(|| dummy.as_ref()),
                down_scale_buf.as_deref().unwrap_or_else(|| dummy.as_ref()),
            ],
            1 << 1,
            &p,
            cr * ne,
        );
        Ok(())
    }

    /// Route on the host, then run each selected expert's matvecs on the GPU, row by row.
    fn moe_ffn_host(
        &self,
        g: &infr_core::graph::Graph,
        bindings: &Bindings,
        r: &mut Resident,
        args: &MoeArgs,
    ) -> Result<()> {
        use infr_core::graph::MoeGating;
        let MoeArgs {
            x,
            router_x,
            router,
            gate_exps,
            up_exps,
            down_exps,
            in_scale,
            down_scale,
            fused_gate_up,
            ungated,
            router_ne,
            dst,
            ne,
            n_expert,
            n_used,
            nffx,
            scale,
            act,
            gating,
            norm_w,
            weight_before,
            n_expert_groups,
            n_expert_groups_used,
            expert_ids,
            exp_probs_b,
            router_b,
            gate_exps_b,
            up_exps_b,
            down_exps_b,
            swiglu_clamp,
        } = *args;
        self.ensure_host(r, g, x)?;
        self.ensure_host(r, g, router_x)?;
        let xs = r.vals[x.0 as usize].clone();
        // Router may read a differently normalized/scaled row or a wider LatentMoE row than `x`.
        let rxs = r.vals[router_x.0 as usize].clone();
        // `x` may hold several rows (the seam's batched prefill) — route + run per row,
        // mirroring the CPU reference's row loop.
        let rows = xs.len() / ne;
        let rw = self.weight_host(router, g, bindings)?;
        let dbuf = metal_buf(
            bindings
                .get(down_exps)
                .ok_or_else(|| Error::Backend("metal Op::MoeFfn: unbound down_exps".into()))?,
        );
        let ddt = g.desc(down_exps).dtype;
        let dsz = Self::tensor_len(dbuf, g.desc(down_exps)) / n_expert;
        let (gbuf, gdt, gst) = if ungated {
            (None, ddt, 0)
        } else {
            let b = metal_buf(
                bindings
                    .get(gate_exps)
                    .ok_or_else(|| Error::Backend("metal Op::MoeFfn: unbound gate_exps".into()))?,
            );
            let dt = g.desc(gate_exps).dtype;
            let s = Self::tensor_len(b, g.desc(gate_exps)) / n_expert;
            (Some(b), dt, s)
        };
        let (ubuf, udt, ust) = if fused_gate_up {
            (None, gdt, 0)
        } else {
            let b = metal_buf(
                bindings
                    .get(up_exps)
                    .ok_or_else(|| Error::Backend("metal Op::MoeFfn: unbound up_exps".into()))?,
            );
            let dt = g.desc(up_exps).dtype;
            let s = Self::tensor_len(b, g.desc(up_exps)) / n_expert;
            (Some(b), dt, s)
        };
        let iscale = in_scale
            .map(|id| self.weight_host(id, g, bindings))
            .transpose()?;
        if let Some(ref s) = iscale
            && s.len() != n_expert
        {
            return Err(Error::Backend(format!(
                "metal Op::MoeFfn: in_scale holds {} elements, expected {n_expert}",
                s.len()
            )));
        }
        let dscale = down_scale
            .map(|id| self.weight_host(id, g, bindings))
            .transpose()?;
        if let Some(ref s) = dscale
            && s.len() != n_expert
        {
            return Err(Error::Backend(format!(
                "metal Op::MoeFfn: down_scale holds {} elements, expected {n_expert}",
                s.len()
            )));
        }
        let router_bias = router_b
            .map(|id| self.weight_host(id, g, bindings))
            .transpose()?;
        let gate_bias = gate_exps_b
            .map(|id| self.weight_host(id, g, bindings))
            .transpose()?;
        let up_bias = up_exps_b
            .map(|id| self.weight_host(id, g, bindings))
            .transpose()?;
        let down_bias = down_exps_b
            .map(|id| self.weight_host(id, g, bindings))
            .transpose()?;
        let hash_ids: Option<Vec<i32>> = expert_ids
            .map(|id| -> Result<Vec<i32>> {
                let need = rows.checked_mul(n_used).ok_or_else(|| {
                    Error::Backend(format!(
                        "metal Op::MoeFfn: rows ({rows}) * n_used ({n_used}) overflows"
                    ))
                })?;
                let i = id.0 as usize;
                if r.loc[i] == Loc::Device {
                    self.flush(r)?;
                    let dev = r.dev[i]
                        .as_ref()
                        .expect("a Device value has a device buffer");
                    if (dev.length() as usize) / 4 < need {
                        return Err(Error::Backend(format!(
                            "metal Op::MoeFfn: expert_ids buffer holds {} slots, need {need}",
                            (dev.length() as usize) / 4
                        )));
                    }
                    Ok(Self::read_i32(dev, need))
                } else if matches!(g.desc(id).dtype, DType::I32 | DType::U32)
                    && let Some(bound) = bindings.get(id)
                {
                    let b = metal_buf(bound);
                    if b.len / 4 < need {
                        return Err(Error::Backend(format!(
                            "metal Op::MoeFfn: expert_ids holds {} slots, need {need}",
                            b.len / 4
                        )));
                    }
                    Ok(Self::read_i32(&b.raw, need))
                } else {
                    self.ensure_host(r, g, id)?;
                    let vals = &r.vals[i];
                    if vals.len() < need {
                        return Err(Error::Backend(format!(
                            "metal Op::MoeFfn: expert_ids holds {} slots, need {need}",
                            vals.len()
                        )));
                    }
                    Ok(vals[..need].iter().map(|&v| v as i32).collect())
                }
            })
            .transpose()?;
        let bias = exp_probs_b
            .map(|id| self.weight_host(id, g, bindings))
            .transpose()?;
        let mut out = vec![0f32; rows * ne];
        for (row, orow) in out.chunks_mut(ne).enumerate() {
            let xr = &xs[row * ne..row * ne + ne];
            let xrr = &rxs[row * router_ne..row * router_ne + router_ne];
            let mut logits: Vec<f32> = (0..n_expert)
                .map(|e| {
                    (0..router_ne)
                        .map(|i| rw[e * router_ne + i] * xrr[i])
                        .sum::<f32>()
                })
                .collect();
            if let Some(rb) = &router_bias {
                for (l, &b) in logits.iter_mut().zip(rb) {
                    *l += b;
                }
            }
            let probs = host_router_probs(&logits, gating);
            // Hash routing (V4): the pre-gathered ids ARE the selection, so the sort
            // below never runs — it exists only to RANK experts.
            let idx: Vec<usize> = match &hash_ids {
                Some(h) => (0..n_used)
                    .map(|k| {
                        let raw = h[row * n_used + k];
                        let e = usize::try_from(raw).map_err(|_| {
                            Error::Backend(format!(
                                "metal Op::MoeFfn: negative hash-routed expert id {raw} at \
                                 (row {row}, slot {k})"
                            ))
                        })?;
                        if e >= n_expert {
                            return Err(Error::Backend(format!(
                                "metal Op::MoeFfn: hash-routed expert id {e} at (row {row}, \
                                 slot {k}) is past n_expert {n_expert}"
                            )));
                        }
                        Ok(e)
                    })
                    .collect::<Result<_>>()?,
                None => {
                    let sel = host_selection_scores(
                        &probs,
                        bias.as_deref(),
                        n_expert_groups,
                        n_expert_groups_used,
                    );
                    host_top_experts(&sel, n_used)
                }
            };
            let weights: Vec<f32> = if gating == MoeGating::SoftmaxWeight {
                let mut sel_logits: Vec<f32> = idx.iter().map(|&e| probs[e]).collect();
                let maxl = sel_logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                math::exp_sub_slice(&mut sel_logits, maxl);
                let wsum: f32 = sel_logits.iter().sum::<f32>().max(1e-20);
                for v in &mut sel_logits {
                    *v = *v / wsum * scale;
                }
                sel_logits
            } else if norm_w {
                let wsum: f32 = idx.iter().map(|&e| probs[e]).sum::<f32>().max(1e-20);
                idx.iter().map(|&e| probs[e] / wsum * scale).collect()
            } else {
                idx.iter().map(|&e| probs[e] * scale).collect()
            };
            for (&e, &w_e) in idx.iter().zip(&weights) {
                let in_s = iscale.as_ref().map_or(1.0, |s| s[e]);
                let wp = in_s * if weight_before { w_e } else { 1.0 };
                let actv: Vec<f32> = if ungated {
                    let ubuf = ubuf.as_ref().expect("ungated MoeFfn: up_exps missing");
                    let uw = bytes_to_f32(&Self::read_bytes_range(ubuf, e * ust, ust), udt)
                        .map_err(|why| undecodable(up_exps, udt, why))?;
                    let mut up = self.gpu_matvec(xr, &uw, ne, nffx)?;
                    if let Some(ub) = &up_bias {
                        for (v, &b) in up.iter_mut().zip(&ub[e * nffx..(e + 1) * nffx]) {
                            *v += b;
                        }
                    }
                    up.into_iter().map(|u| act_fn(act, wp * u)).collect()
                } else {
                    let gbuf = gbuf.as_ref().expect("gated MoeFfn: gate_exps missing");
                    let (gate, up) = if fused_gate_up {
                        let full = bytes_to_f32(&Self::read_bytes_range(gbuf, e * gst, gst), gdt)
                            .map_err(|why| undecodable(gate_exps, gdt, why))?;
                        let full = self.gpu_matvec(xr, &full, ne, 2 * nffx)?;
                        (full[..nffx].to_vec(), full[nffx..].to_vec())
                    } else {
                        let ubuf = ubuf.as_ref().expect("split gate/up: up_exps missing");
                        let gw = bytes_to_f32(&Self::read_bytes_range(gbuf, e * gst, gst), gdt)
                            .map_err(|why| undecodable(gate_exps, gdt, why))?;
                        let uw = bytes_to_f32(&Self::read_bytes_range(ubuf, e * ust, ust), udt)
                            .map_err(|why| undecodable(up_exps, udt, why))?;
                        (
                            self.gpu_matvec(xr, &gw, ne, nffx)?,
                            self.gpu_matvec(xr, &uw, ne, nffx)?,
                        )
                    };
                    let gb = gate_bias.as_ref().map(|b| &b[e * nffx..(e + 1) * nffx]);
                    let ub = up_bias.as_ref().map(|b| &b[e * nffx..(e + 1) * nffx]);
                    (0..nffx)
                        .map(|i| {
                            let g = gate[i] + gb.map_or(0.0, |b| b[i]);
                            let u = up[i] + ub.map_or(0.0, |b| b[i]);
                            gated_act_eval(act, swiglu_clamp, wp * g, wp * u)
                        })
                        .collect()
                };
                let dw = bytes_to_f32(&Self::read_bytes_range(dbuf, e * dsz, dsz), ddt)
                    .map_err(|why| undecodable(down_exps, ddt, why))?;
                let mut y = self.gpu_matvec(&actv, &dw, nffx, ne)?;
                if let Some(db) = &down_bias {
                    for (v, &b) in y.iter_mut().zip(&db[e * ne..(e + 1) * ne]) {
                        *v += b;
                    }
                }
                if let Some(ds) = &dscale {
                    let s = ds[e];
                    for v in y.iter_mut() {
                        *v *= s;
                    }
                }
                let out_w = if weight_before { 1.0 } else { w_e };
                for i in 0..ne {
                    orow[i] += out_w * y[i];
                }
            }
        }
        r.vals[dst.0 as usize] = out;
        r.loc[dst.0 as usize] = Loc::Host;
        Ok(())
    }

    pub(super) fn moe_shared_expert_add(&self, cx: RunCtx<'_, '_>, op: &Op) -> Result<()> {
        let RunCtx { r, .. } = cx;
        let Op::MoeSharedExpertAdd {
            moe,
            shexp,
            gate,
            dst,
            rows,
            n,
        } = *op
        else {
            unreachable!("`run_op` sends only `Op::MoeSharedExpertAdd` here");
        };
        let (rows, n) = (rows as usize, n as usize);
        let total = rows.checked_mul(n).ok_or_else(|| {
            Error::Backend(format!(
                "metal Op::MoeSharedExpertAdd: rows ({rows}) * n ({n}) overflows"
            ))
        })?;
        if total == 0 {
            return Ok(());
        }
        let bm = self.ensure_device(r, moe)?;
        let bs = self.ensure_device(r, shexp)?;
        let bg = match gate {
            Some(gid) => self.ensure_device(r, gid)?,
            None => bm.clone(),
        };
        let bd = self.dev_dst(r, dst, total)?;
        let pso = self.pipelines.get("moe_shared_expert_add_f32")?;
        let mut p = (n as u32).to_ne_bytes().to_vec();
        p.extend_from_slice(&(total as u32).to_ne_bytes());
        p.extend_from_slice(&u32::from(gate.is_some()).to_ne_bytes());
        self.encode_w(
            r,
            &pso,
            &[bm.as_ref(), bs.as_ref(), bg.as_ref(), bd.as_ref()],
            1 << 3,
            &p,
            total,
        );
        r.loc[dst.0 as usize] = Loc::Device;
        Ok(())
    }

    pub(super) fn moe_route(&self, cx: RunCtx<'_, '_>, op: &Op) -> Result<()> {
        let RunCtx { g, bindings, r, .. } = cx;
        let Op::MoeRoute {
            router_x,
            router,
            exp_probs_b,
            router_b,
            dst_ids,
            dst_scores,
            ne,
            n_expert,
            n_used,
            gating,
            n_expert_groups,
            n_expert_groups_used,
        } = *op
        else {
            unreachable!("`run_op` sends only `Op::MoeRoute` here");
        };
        policy::check_moe_routing(op).map_err(Error::Unsupported)?;
        let (ne, n_expert, n_used) = (ne as usize, n_expert as usize, n_used as usize);
        let (n_expert_groups, n_expert_groups_used) =
            (n_expert_groups as usize, n_expert_groups_used as usize);
        let rx_numel = g.desc(router_x).numel();
        if !rx_numel.is_multiple_of(ne) {
            return Err(Error::Unsupported(format!(
                "Metal Op::MoeRoute: router_x numel {rx_numel} is not divisible by ne {ne}"
            )));
        }
        let rows = rx_numel / ne;
        if rows == 0 {
            return Ok(());
        }
        if g.desc(router).numel() != ne.saturating_mul(n_expert) {
            return Err(Error::Unsupported(format!(
                "Metal Op::MoeRoute: router numel {} != ne {ne} * n_expert {n_expert}",
                g.desc(router).numel()
            )));
        }
        let check_len = |id: Option<TensorId>, name: &str, want: usize| -> Result<()> {
            if let Some(id) = id {
                let got = g.desc(id).numel();
                if got != want {
                    return Err(Error::Unsupported(format!(
                        "Metal Op::MoeRoute: {name} holds {got} values, needs {want}"
                    )));
                }
            }
            Ok(())
        };
        check_len(exp_probs_b, "exp_probs_b", n_expert)?;
        check_len(router_b, "router_b", n_expert)?;
        let need_ids = rows.checked_mul(n_used).ok_or_else(|| {
            Error::Backend(format!(
                "Metal Op::MoeRoute: rows ({rows}) * n_used ({n_used}) overflows"
            ))
        })?;
        if g.desc(dst_ids).numel() < need_ids {
            return Err(Error::Unsupported(format!(
                "Metal Op::MoeRoute: dst_ids numel {} < rows*n_used {need_ids}",
                g.desc(dst_ids).numel()
            )));
        }
        let need_scores = rows.checked_mul(n_expert).ok_or_else(|| {
            Error::Backend(format!(
                "Metal Op::MoeRoute: rows ({rows}) * n_expert ({n_expert}) overflows"
            ))
        })?;
        if let Some(ds) = dst_scores
            && g.desc(ds).numel() < need_scores
        {
            return Err(Error::Unsupported(format!(
                "Metal Op::MoeRoute: dst_scores numel {} < rows*n_expert {need_scores}",
                g.desc(ds).numel()
            )));
        }

        if self.metal().moe && n_expert <= 1024 && n_expert_groups <= 64 {
            let brx = self.ensure_device(r, router_x)?;
            let rw = self.weight_buf(router, CacheUse::NonLinear, g, bindings)?;
            let logits = self.scratch_buf(need_scores, 0)?;
            let pso = self.pipelines.get("linear_f32")?;
            let mut p = (rows as u32).to_ne_bytes().to_vec();
            p.extend_from_slice(&(ne as u32).to_ne_bytes());
            p.extend_from_slice(&(n_expert as u32).to_ne_bytes());
            self.encode_tg_w(
                r,
                &pso,
                &[brx.as_ref(), rw.as_ref(), logits.as_ref()],
                1 << 2,
                &p,
                rows * n_expert * 32,
                32,
            );
            if let Some(rb_id) = router_b {
                let rb = self.weight_buf(rb_id, CacheUse::NonLinear, g, bindings)?;
                let pso = self.pipelines.get("add_bias_f32")?;
                let mut bp = (n_expert as u32).to_ne_bytes().to_vec();
                bp.extend_from_slice(&(need_scores as u32).to_ne_bytes());
                self.encode_w(
                    r,
                    &pso,
                    &[logits.as_ref(), rb.as_ref(), logits.as_ref()],
                    1 << 2,
                    &bp,
                    need_scores,
                );
            }
            let bb = match exp_probs_b {
                Some(epb) => self.weight_buf(epb, CacheUse::NonLinear, g, bindings)?,
                None => logits.clone(),
            };
            let bd_ids = self.dev_dst(r, dst_ids, need_ids)?;
            let (bd_scores, wmask) = match dst_scores {
                Some(ds) => (self.dev_dst(r, ds, need_scores)?, (1 << 2) | (1 << 3)),
                None => (Arc::new(self.zeros_buf(1)?), 1 << 2),
            };
            let pso = self.pipelines.get("moe_route")?;
            let mut rp = Vec::with_capacity(28);
            rp.extend_from_slice(&(n_expert as u32).to_ne_bytes());
            rp.extend_from_slice(&(n_used as u32).to_ne_bytes());
            rp.extend_from_slice(&policy::moe_gating_code(gating).to_ne_bytes());
            rp.extend_from_slice(&u32::from(exp_probs_b.is_some()).to_ne_bytes());
            rp.extend_from_slice(&(n_expert_groups as u32).to_ne_bytes());
            rp.extend_from_slice(&(n_expert_groups_used as u32).to_ne_bytes());
            rp.extend_from_slice(&u32::from(dst_scores.is_some()).to_ne_bytes());
            self.encode_tg_w(
                r,
                &pso,
                &[
                    logits.as_ref(),
                    bb.as_ref(),
                    bd_ids.as_ref(),
                    bd_scores.as_ref(),
                ],
                wmask,
                &rp,
                rows * 32,
                32,
            );
            r.loc[dst_ids.0 as usize] = Loc::Device;
            if let Some(ds) = dst_scores {
                r.loc[ds.0 as usize] = Loc::Device;
            }
            return Ok(());
        }

        // Host fallback when the device MoE escape hatch is off or shapes exceed the GPU
        // kernel's fixed per-lane/group tables (`n_expert > 1024` or `n_expert_groups > 64`).
        self.ensure_host(r, g, router_x)?;
        let rxs = r.vals[router_x.0 as usize].clone();
        let rw = self.weight_host(router, g, bindings)?;
        let router_bias = router_b
            .map(|id| self.weight_host(id, g, bindings))
            .transpose()?;
        let bias = exp_probs_b
            .map(|id| self.weight_host(id, g, bindings))
            .transpose()?;
        let mut ids_out = vec![0f32; need_ids];
        let mut scores_out = dst_scores.map(|_| Vec::with_capacity(need_scores));
        for row in 0..rows {
            let xrr = &rxs[row * ne..row * ne + ne];
            let mut logits: Vec<f32> = (0..n_expert)
                .map(|e| (0..ne).map(|i| rw[e * ne + i] * xrr[i]).sum::<f32>())
                .collect();
            if let Some(rb) = &router_bias {
                for (l, &b) in logits.iter_mut().zip(rb) {
                    *l += b;
                }
            }
            let probs = host_router_probs(&logits, gating);
            let scores = host_selection_scores(
                &probs,
                bias.as_deref(),
                n_expert_groups,
                n_expert_groups_used,
            );
            for (slot, e) in ids_out[row * n_used..(row + 1) * n_used]
                .iter_mut()
                .zip(host_top_experts(&scores, n_used))
            {
                *slot = f32::from_bits(e as u32);
            }
            if let Some(all) = &mut scores_out {
                all.extend_from_slice(&scores);
            }
        }
        r.vals[dst_ids.0 as usize] = ids_out;
        r.loc[dst_ids.0 as usize] = Loc::Host;
        if let (Some(ds), Some(all)) = (dst_scores, scores_out) {
            r.vals[ds.0 as usize] = all;
            r.loc[ds.0 as usize] = Loc::Host;
        }
        Ok(())
    }
}
