//! `run_op`'s arms for mixture of experts.

use super::moe_grouped::{CMM_ID_THREADS, cmm_id_kernels, takes_grouped};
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

/// Rows per chunk of the device path, which bounds the expert scratch.
const CHUNK: usize = 256;

/// One `Op::MoeFfn` once the refusals have passed, for whichever path takes it.
#[derive(Clone, Copy)]
struct MoeArgs {
    x: TensorId,
    router_x: TensorId,
    router: TensorId,
    gate_exps: TensorId,
    up_exps: TensorId,
    down_exps: TensorId,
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
    swiglu_clamp: Option<infr_core::graph::SwigluClamp>,
}

/// What every chunk of the device path shares.
struct MoeStages {
    cap: usize,
    bx: Arc<MtlBuffer>,
    bd: Arc<MtlBuffer>,
    tbl: Arc<MtlBuffer>,
    gq: Arc<QuiWeight>,
    uq: Arc<QuiWeight>,
    dq: Arc<QuiWeight>,
    gate_t: Arc<MtlBuffer>,
    up_t: Arc<MtlBuffer>,
    act_t: Arc<MtlBuffer>,
    ydown: Arc<MtlBuffer>,
    ids: Arc<MtlBuffer>,
    tpe: Arc<MtlBuffer>,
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
            router_b: _,
            gate_exps_b: _,
            up_exps_b: _,
            down_exps_b: _,
        } = *op
        else {
            unreachable!("`run_op` sends only `Op::MoeFfn` here");
        };
        // The biases are `None` here: `compile` refuses a graph that sets one.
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
        if g.desc(router).numel() != r_ne * n_expert {
            return Err(Error::Unsupported(format!(
                "Metal Op::MoeFfn: router numel {} != router_ne {r_ne} * n_expert {n_expert}",
                g.desc(router).numel()
            )));
        }
        let args = MoeArgs {
            x,
            router_x,
            router,
            gate_exps,
            up_exps,
            down_exps,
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
            swiglu_clamp,
        };
        // Device path for K-quant experts (the shapes real MoE checkpoints ship): router
        // GEMV -> on-device top-k -> expert-BATCHED GEMV stages picking their weight
        // slices from the device expert table, weighted sum via a final reduce. No
        // expert bytes or activations on the host. Falls back to the host
        // path below for other dtypes (INFR_METAL_MOE=0 forces it); see `moe_ffn_on_device`.
        if moe_ffn_on_device(op, g, self.metal()) {
            return self.moe_ffn_device(g, bindings, r, &args);
        }
        self.moe_ffn_host(g, bindings, r, &args)
    }

    /// The path for K-quant expert banks, which keeps expert bytes and activations off the host:
    /// route on the device, then run the experts chunk by chunk.
    fn moe_ffn_device(
        &self,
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
            dst,
            ne,
            n_expert,
            n_used,
            nffx,
            act,
            ..
        } = *args;
        // Rows inferred from the bound activation shape (the seam's batched prefill
        // passes [rows, ne]); each row routes independently.
        let rows = g.desc(x).numel() / ne;
        let (gdt, udt, ddt) = (
            g.desc(gate_exps).dtype,
            g.desc(up_exps).dtype,
            g.desc(down_exps).dtype,
        );
        let bx = self.ensure_device(r, x)?;
        let bd = self.dev_dst(r, dst, rows * ne)?;
        let tbl = self.moe_top_k(g, bindings, r, args, rows)?;
        // Expert FFN, batched over (chunk rows x selected experts) — one dispatch per
        // stage per chunk; chunking bounds the expert scratch (a full 8k-row prefill
        // would need ~0.5 GB of it).
        let gq = self.weight_qui(gate_exps, g, bindings)?;
        let uq = self.weight_qui(up_exps, g, bindings)?;
        let dq = self.weight_qui(down_exps, g, bindings)?;
        let cap = rows.min(CHUNK);
        let gate_t = self.scratch_buf(cap * n_used * nffx, 2)?;
        let up_t = self.scratch_buf(cap * n_used * nffx, 3)?;
        let act_t = self.scratch_buf(cap * n_used * nffx, 4)?;
        let ydown = self.scratch_buf(cap * n_used * ne, 5)?;
        let act_code = policy::gated_act_code(act);
        // Expert-grouped GEMM for prefill-width rows (the llama.cpp mul_mm_id
        // shape): group the chunk's (token, slot) pairs by expert on-device, then
        // run the cooperative-GEMM tile per expert over its token group — MMA
        // compute instead of one GEMV per pair. Small row counts (decode) take
        // `moe_chunk_gemv`'s GEMV stages.
        let grouped = takes_grouped(
            rows,
            ne,
            nffx,
            n_expert,
            cmm_id_kernels(gdt, udt, ddt),
            |kn| {
                let pl = self.pipelines.get(kn).ok()?;
                Some(pl.max_total_threads_per_threadgroup() as usize)
            },
        );
        let ids = self.scratch_buf(n_expert * cap, 6)?;
        let tpe = self.scratch_buf(n_expert, 7)?;
        let stages = MoeStages {
            cap,
            bx,
            bd,
            tbl,
            gq,
            uq,
            dq,
            gate_t,
            up_t,
            act_t,
            ydown,
            ids,
            tpe,
            act_code,
            gdt,
            udt,
            ddt,
        };
        for row0 in (0..rows).step_by(CHUNK) {
            let cr = (rows - row0).min(CHUNK);
            let chunk = Chunk { row0, cr };
            if grouped {
                self.moe_chunk_grouped(r, args, &stages, chunk)?;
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
            ..
        } = *args;
        // Router logits for ALL rows (one GEMV-per-(row, expert) dispatch over the
        // dequant-cached router weight), then per-row top-k into the [rows, 32]
        // expert table (idx in slots 0..16, f32 weights in 16..32).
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
        let tbl = self.scratch_buf(rows * 32, 1)?;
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
    ) -> Result<()> {
        let MoeArgs {
            ne,
            n_expert,
            n_used,
            nffx,
            swiglu_clamp,
            ..
        } = *args;
        let MoeStages {
            ref bx,
            ref bd,
            ref tbl,
            ref gq,
            ref uq,
            ref dq,
            ref gate_t,
            ref up_t,
            ref act_t,
            ref ydown,
            ref ids,
            ref tpe,
            cap,
            act_code,
            gdt,
            udt,
            ddt,
        } = *stages;
        let Chunk { row0, cr } = chunk;
        let [gate_kn, up_kn, down_kn] = cmm_id_kernels(gdt, udt, ddt);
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
        let idpack = |in_f: usize, out_f: usize| -> Vec<u8> {
            let mut p = (in_f as u32).to_ne_bytes().to_vec();
            p.extend_from_slice(&(out_f as u32).to_ne_bytes());
            p.extend_from_slice(&(n_used as u32).to_ne_bytes());
            p.extend_from_slice(&(cap as u32).to_ne_bytes());
            p.extend_from_slice(&(row0 as u32).to_ne_bytes());
            p.extend_from_slice(&(ntt as u32).to_ne_bytes());
            p
        };
        let gemm = |me: &Self,
                    r: &mut Resident,
                    kern: &'static str,
                    xb: &MtlBuffer,
                    q: &QuiWeight,
                    db: &MtlBuffer,
                    in_f: usize,
                    out_f: usize|
         -> Result<()> {
            let pso = me.pipelines.get(kern)?;
            me.encode_tg(
                r,
                &pso,
                &[
                    xb,
                    &q.codes,
                    &q.scm,
                    &q.dd,
                    db,
                    ids.as_ref(),
                    tpe.as_ref(),
                    tbl.as_ref(),
                ],
                &idpack(in_f, out_f),
                n_expert * ntt * (out_f / 64) * CMM_ID_THREADS,
                CMM_ID_THREADS,
            );
            Ok(())
        };
        gemm(self, r, gate_kn, bx.as_ref(), gq, gate_t.as_ref(), ne, nffx)?;
        gemm(self, r, up_kn, bx.as_ref(), uq, up_t.as_ref(), ne, nffx)?;
        let pso = self.pipelines.get("gatedact_f32")?;
        let mut p = ((cr * n_used) as u32).to_ne_bytes().to_vec();
        p.extend_from_slice(&(nffx as u32).to_ne_bytes());
        p.extend_from_slice(&act_code.to_ne_bytes());
        // up_off + up_stride/gate_stride/gate_block_width — all 0 (packed):
        // the shader reads the full GatedActParams, so every dispatch site
        // must push all of it or the tail fields read garbage.
        p.extend_from_slice(&[0u8; 16]);
        let (clamp_mode, clamp_limit) = policy::gated_clamp_params(swiglu_clamp);
        p.extend_from_slice(&clamp_mode.to_ne_bytes());
        p.extend_from_slice(&clamp_limit.to_ne_bytes());
        let (p0, p1) = policy::gated_act_extra_params(args.act);
        p.extend_from_slice(&p0.to_ne_bytes());
        p.extend_from_slice(&p1.to_ne_bytes());
        self.encode(
            r,
            &pso,
            &[gate_t.as_ref(), up_t.as_ref(), act_t.as_ref()],
            &p,
            cr * n_used * nffx,
        );
        gemm(
            self,
            r,
            down_kn,
            act_t.as_ref(),
            dq,
            ydown.as_ref(),
            nffx,
            ne,
        )?;
        let pso = self.pipelines.get("moe_reduce")?;
        let mut p = (ne as u32).to_ne_bytes().to_vec();
        p.extend_from_slice(&(n_used as u32).to_ne_bytes());
        p.extend_from_slice(&(cr as u32).to_ne_bytes());
        p.extend_from_slice(&(row0 as u32).to_ne_bytes());
        self.encode(r, &pso, &[ydown.as_ref(), bd.as_ref()], &p, cr * ne);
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
            swiglu_clamp,
            ..
        } = *args;
        let MoeStages {
            ref bx,
            ref bd,
            ref tbl,
            ref gq,
            ref uq,
            ref dq,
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
        let pack = |in_f: usize, out_f: usize| -> Vec<u8> {
            let mut p = 1u32.to_ne_bytes().to_vec();
            p.extend_from_slice(&(in_f as u32).to_ne_bytes());
            p.extend_from_slice(&(out_f as u32).to_ne_bytes());
            p.extend_from_slice(&0u32.to_ne_bytes()); // dshift (native kernels)
            p.extend_from_slice(&(n_used as u32).to_ne_bytes());
            p.extend_from_slice(&(row0 as u32).to_ne_bytes());
            p
        };
        let pso = self.pipelines.get(
            moe_expert_kerns(gdt)
                .expect("the device path's gate checked")
                .0,
        )?;
        self.encode_tg_w(
            r,
            &pso,
            &[
                bx.as_ref(),
                &gq.codes,
                &gq.scm,
                &gq.dd,
                gate_t.as_ref(),
                tbl.as_ref(),
            ],
            1 << 4,
            &pack(ne, nffx),
            cr * n_used * (nffx / 2) * 32,
            32,
        );
        let pso = self.pipelines.get(
            moe_expert_kerns(udt)
                .expect("the device path's gate checked")
                .0,
        )?;
        self.encode_tg_w(
            r,
            &pso,
            &[
                bx.as_ref(),
                &uq.codes,
                &uq.scm,
                &uq.dd,
                up_t.as_ref(),
                tbl.as_ref(),
            ],
            1 << 4,
            &pack(ne, nffx),
            cr * n_used * (nffx / 2) * 32,
            32,
        );
        let pso = self.pipelines.get("gatedact_f32")?;
        let mut p = ((cr * n_used) as u32).to_ne_bytes().to_vec();
        p.extend_from_slice(&(nffx as u32).to_ne_bytes());
        p.extend_from_slice(&act_code.to_ne_bytes());
        // up_off + up_stride/gate_stride/gate_block_width — all 0 (packed): the
        // shader reads the full GatedActParams, so every dispatch site must push
        // all of it or the tail fields read garbage.
        p.extend_from_slice(&[0u8; 16]);
        let (clamp_mode, clamp_limit) = policy::gated_clamp_params(swiglu_clamp);
        p.extend_from_slice(&clamp_mode.to_ne_bytes());
        p.extend_from_slice(&clamp_limit.to_ne_bytes());
        let (p0, p1) = policy::gated_act_extra_params(args.act);
        p.extend_from_slice(&p0.to_ne_bytes());
        p.extend_from_slice(&p1.to_ne_bytes());
        self.encode_w(
            r,
            &pso,
            &[gate_t.as_ref(), up_t.as_ref(), act_t.as_ref()],
            1 << 2,
            &p,
            cr * n_used * nffx,
        );
        let pso = self.pipelines.get(
            moe_expert_kerns(ddt)
                .expect("the device path's gate checked")
                .1,
        )?;
        self.encode_tg_w(
            r,
            &pso,
            &[
                act_t.as_ref(),
                &dq.codes,
                &dq.scm,
                &dq.dd,
                ydown.as_ref(),
                tbl.as_ref(),
            ],
            1 << 4,
            &pack(nffx, ne),
            cr * n_used * (ne / 2) * 32,
            32,
        );
        let pso = self.pipelines.get("moe_reduce")?;
        let mut p = (ne as u32).to_ne_bytes().to_vec();
        p.extend_from_slice(&(n_used as u32).to_ne_bytes());
        p.extend_from_slice(&(cr as u32).to_ne_bytes());
        p.extend_from_slice(&(row0 as u32).to_ne_bytes());
        self.encode_w(r, &pso, &[ydown.as_ref(), bd.as_ref()], 1 << 1, &p, cr * ne);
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
        let dbuf = metal_buf(bindings.get(down_exps).expect("metal: unbound down_exps"));
        let ddt = g.desc(down_exps).dtype;
        let dsz = Self::tensor_len(dbuf, g.desc(down_exps)) / n_expert;
        let (gbuf, gdt, gst) = if ungated {
            (None, ddt, 0)
        } else {
            let b = metal_buf(bindings.get(gate_exps).expect("metal: unbound gate_exps"));
            let dt = g.desc(gate_exps).dtype;
            let s = Self::tensor_len(b, g.desc(gate_exps)) / n_expert;
            (Some(b), dt, s)
        };
        let (ubuf, udt, ust) = if fused_gate_up {
            (None, gdt, 0)
        } else {
            let b = metal_buf(bindings.get(up_exps).expect("metal: unbound up_exps"));
            let dt = g.desc(up_exps).dtype;
            let s = Self::tensor_len(b, g.desc(up_exps)) / n_expert;
            (Some(b), dt, s)
        };
        let dscale = down_scale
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
            let logits: Vec<f32> = (0..n_expert)
                .map(|e| {
                    (0..router_ne)
                        .map(|i| rw[e * router_ne + i] * xrr[i])
                        .sum::<f32>()
                })
                .collect();
            let probs: Vec<f32> = match gating {
                MoeGating::Softmax => {
                    let maxl = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                    let mut p = logits.clone();
                    math::exp_sub_slice(&mut p, maxl);
                    let psum: f32 = p.iter().sum();
                    for v in p.iter_mut() {
                        *v /= psum;
                    }
                    p
                }
                MoeGating::Sigmoid => {
                    let mut p = logits.clone();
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
                MoeGating::SoftmaxWeight => logits.clone(),
            };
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
                    let mut sel: Vec<f32> = match &bias {
                        Some(b) => probs.iter().zip(b).map(|(p, b)| p + b).collect(),
                        None => probs.clone(),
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
                    let mut idx: Vec<usize> = (0..n_expert).collect();
                    idx.sort_by(|&a, &b| sel[b].total_cmp(&sel[a]));
                    idx.truncate(n_used);
                    idx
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
                let wp = if weight_before { w_e } else { 1.0 };
                let actv: Vec<f32> = if ungated {
                    let ubuf = ubuf.as_ref().expect("ungated MoeFfn: up_exps missing");
                    let uw = bytes_to_f32(&Self::read_bytes_range(ubuf, e * ust, ust), udt)
                        .map_err(|why| undecodable(up_exps, udt, why))?;
                    let up = self.gpu_matvec(xr, &uw, ne, nffx)?;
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
                    (0..nffx)
                        .map(|i| gated_act_eval(act, swiglu_clamp, wp * gate[i], wp * up[i]))
                        .collect()
                };
                let dw = bytes_to_f32(&Self::read_bytes_range(dbuf, e * dsz, dsz), ddt)
                    .map_err(|why| undecodable(down_exps, ddt, why))?;
                let mut y = self.gpu_matvec(&actv, &dw, nffx, ne)?;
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
        let total = rows * n;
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

    pub(super) fn moe_route(&self) -> Result<()> {
        // The router's selection on its own, which only the teacher-forced tolerance
        // comparison emits (`SeamModel::forced_logits`); that harness drives the CPU and
        // Vulkan seams and has no Metal arm. Refused by name, so a Metal arm added there
        // fails here and not with a silently unwritten selection.
        Err(Error::Unsupported(
            "Metal Op::MoeRoute (the tolerance comparison's routing readback) not \
             implemented"
                .into(),
        ))
    }
}
