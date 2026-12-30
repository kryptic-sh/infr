//! [`MtpHeadSession`]: a session over the head's own 1-layer KV.

use super::*;

fn apply_mtp_weight_scales(
    g: &mut infr_core::graph::Graph,
    handles: &[TensorId],
    scales: &[Option<f32>],
) {
    let map: std::collections::HashMap<TensorId, f32> = handles
        .iter()
        .copied()
        .zip(scales.iter().copied())
        .filter_map(|(id, s)| s.map(|v| (id, v)))
        .collect();
    crate::seam::apply_weight_scales(g, &map);
}

/// Cached device-side MTP head weights and KV buffers reusable across turns on the same backend.
///
/// Owns only `'static` device buffers (no borrow of the backend), so a persistent caller such as
/// `DenseSeamChat` can keep it beside its `VulkanBackend` and avoid re-uploading
/// head weights into `BdaWeightArena` on every turn.
pub struct MtpHeadCache {
    own_embed: Option<Vec<f32>>,
    wbufs: Vec<Box<dyn Buffer>>,
    wspecs: Vec<(DType, usize)>,
    wscales: Vec<Option<f32>>,
    k_cache: Box<dyn Buffer>,
    v_cache: Box<dyn Buffer>,
    max_ctx: usize,
    embed_buf: Option<Box<dyn Buffer>>,
    embed_dtype: DType,
}

impl MtpHeadCache {
    /// Upload the head weights and allocate a 1-layer f16 KV cache on `be`.
    pub(super) fn build(
        be: &dyn Backend,
        bind_weight: &BindWeightFn,
        g: &Gguf,
        cfg: &crate::Config,
        head: &MtpHeadWeights,
        max_ctx: usize,
    ) -> Result<Self> {
        let own_embed = resolve_own_embed_table(g, head)?;
        let (wbufs, wspecs, wscales) = upload_mtp_head_bufs(be, bind_weight, g, cfg, head)?;
        let kvrow = cfg.n_kv * cfg.head_dim;
        let mtp_layer = cfg.n_layer.saturating_sub(1);
        let k_cache = be
            .alloc_kv(max_ctx * kvrow * 2, mtp_layer) // f16 KV — 2 bytes/elem
            .map_err(|e| anyhow!("{e}"))?;
        let v_cache = be
            .alloc_kv(max_ctx * kvrow * 2, mtp_layer)
            .map_err(|e| anyhow!("{e}"))?;
        let (embed_buf, embed_dtype) = build_embed_chain_buf(be, bind_weight, g, cfg, head)?;
        Ok(Self {
            own_embed,
            wbufs,
            wspecs,
            wscales,
            k_cache,
            v_cache,
            max_ctx,
            embed_buf,
            embed_dtype,
        })
    }

    /// Construct on the CPU reference backend (zero-copy mmap weight upload).
    pub(crate) fn new_cpu(
        cpu_be: &infr_cpu::CpuBackend,
        g: &Gguf,
        cfg: &crate::Config,
        head: &MtpHeadWeights,
        max_ctx: usize,
    ) -> Result<Self> {
        let bind = cpu_head_bind(cpu_be);
        Self::build(cpu_be, &*bind, g, cfg, head, max_ctx)
    }

    /// Construct on a Vulkan backend using its standard weight binder.
    #[cfg(vulkan_backend)]
    pub(crate) fn new_vulkan(
        vk: &infr_vulkan::VulkanBackend,
        g: &Gguf,
        cfg: &crate::Config,
        head: &MtpHeadWeights,
        max_ctx: usize,
    ) -> Result<Self> {
        let bind = crate::seam::vulkan_upload_bind(vk, g, cfg);
        Self::build(vk, &*bind, g, cfg, head, max_ctx)
    }

    /// The KV capacity of this cached head.
    #[cfg(test)]
    pub(crate) fn max_ctx(&self) -> usize {
        self.max_ctx
    }

    /// Grow the head's 1-layer KV cache if `need_ctx > self.max_ctx` without re-uploading any
    /// weight buffers, preserving `keep_rows` materialized KV rows (`0..keep_rows`).
    pub(crate) fn ensure_ctx(
        &mut self,
        be: &dyn Backend,
        cfg: &crate::Config,
        need_ctx: usize,
        keep_rows: usize,
    ) -> Result<()> {
        if need_ctx <= self.max_ctx {
            return Ok(());
        }
        let kvrow = cfg.n_kv * cfg.head_dim;
        let mtp_layer = cfg.n_layer.saturating_sub(1);
        let k_cache = be
            .alloc_kv(need_ctx * kvrow * 2, mtp_layer)
            .map_err(|e| anyhow!("{e}"))?;
        let v_cache = be
            .alloc_kv(need_ctx * kvrow * 2, mtp_layer)
            .map_err(|e| anyhow!("{e}"))?;
        let copy_rows = keep_rows.min(self.max_ctx);
        if copy_rows > 0 && kvrow > 0 {
            let elems = copy_rows * kvrow;
            let cap = need_ctx * kvrow;
            be.copy_kv_prefix(
                self.k_cache.as_ref(),
                k_cache.as_ref(),
                DType::F16,
                elems,
                cap,
            )
            .map_err(|e| anyhow!("{e}"))?;
            be.copy_kv_prefix(
                self.v_cache.as_ref(),
                v_cache.as_ref(),
                DType::F16,
                elems,
                cap,
            )
            .map_err(|e| anyhow!("{e}"))?;
        }
        self.k_cache = k_cache;
        self.v_cache = v_cache;
        self.max_ctx = need_ctx;
        Ok(())
    }
}

/// Persistent per-slot draft state for cross-turn MTP KV reuse.
///
/// Invariant: `MtpHeadCache`'s 1-layer KV rows `0..cached.len()` hold the target
/// `(token, shifted_h)` states for `cached`, and when `!cached.is_empty()`, `pending_h` holds
/// the target post-`output_norm` hidden state at position `cached.len() - 1`.
#[derive(Default, Clone)]
pub struct MtpDraftState {
    pub(crate) cached: Vec<u32>,
    pub(crate) pending_h: Vec<f32>,
}

impl MtpDraftState {
    /// Forget the head's materialized tokens and pending hidden row while keeping the cache
    /// buffers and uploaded weights intact.
    pub(crate) fn clear(&mut self) {
        self.cached.clear();
        self.pending_h.clear();
    }
}

fn cpu_head_bind<'a>(cpu_be: &'a infr_cpu::CpuBackend) -> Box<BindWeightFn<'a>> {
    Box::new(move |_name, tb, dt, _n| match tb {
        crate::seam::WBytes::Mmap(tb) => Ok((cpu_be.map_weight(tb), dt)),
        other => {
            let v = other.materialize();
            let buf = cpu_be
                .alloc(v.len().max(1), BufferUsage::Weights)
                .map_err(|e| anyhow!("{e}"))?;
            cpu_be
                .upload(buf.as_ref(), &v)
                .map_err(|e| anyhow!("{e}"))?;
            Ok((buf, dt))
        }
    })
}

enum MtpHeadStore<'a> {
    Owned(MtpHeadCache),
    Borrowed(&'a mut MtpHeadCache),
}

impl MtpHeadStore<'_> {
    fn get(&self) -> &MtpHeadCache {
        match self {
            Self::Owned(c) => c,
            Self::Borrowed(c) => c,
        }
    }
}

/// A live MTP head: the head's OWN uploaded weights + its OWN 1-layer KV (independent of the
/// trunk's — `docs/models/mtp.md`'s "The driver" section), driven by
/// `forward`/`catch_up`/`draft`. Borrows the
/// backend and the host embedding table for its lifetime (mirrors `seam`'s session
/// structs) — construct via [`new_cpu`](Self::new_cpu) / `new_vulkan` or
/// `from_cache`.
pub struct MtpHeadSession<'a> {
    pub(super) be: &'a dyn Backend,
    pub(super) cfg: crate::Config,
    /// The engine configuration the head reads its own knobs from — today just
    /// `spec.gpu_draft_prob` ([`gpu_draft_prob_enabled`](Self::gpu_draft_prob_enabled)). Borrowed
    /// from the driver, which borrows it from the `SeamModel` (R4/R6).
    pub(super) ec: &'a crate::EngineConfig,
    /// Main model `token_embd` fallback when `store.own_embed` is `None`.
    fallback_embed: &'a [f32],
    store: MtpHeadStore<'a>,
    /// Perf instrumentation (issue #33, `INFR_PROF_STAGES=1` — see
    /// `generate_mtp_spec_vulkan`'s doc on the per-call rebuild cost this is meant to quantify):
    /// cumulative seconds spent building+compiling a fresh [`Graph`] per [`forward`](Self::forward)
    /// call vs executing it, reset by [`take_timing`](Self::take_timing).
    pub(super) build_secs: f64,
    exec_secs: f64,
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl<'a> MtpHeadSession<'a> {
    /// Construct over the CPU reference backend (zero-copy mmap weight upload — mirrors
    /// `CpuBinding` in `seam/model/diffusion_gemma.rs`, i.e. `cpu_upload_bind`).
    pub fn new_cpu(
        cpu_be: &'a infr_cpu::CpuBackend,
        g: &Gguf,
        cfg: &crate::Config,
        ec: &'a crate::EngineConfig,
        head: &MtpHeadWeights,
        embed_table: &'a [f32],
        max_ctx: usize,
    ) -> Result<Self> {
        let bind = cpu_head_bind(cpu_be);
        Self::build(cpu_be, &*bind, g, cfg, ec, head, embed_table, max_ctx)
    }

    /// Construct over the Vulkan backend (padded upload — mirrors
    /// `VulkanBinding` in `seam/model/diffusion_gemma.rs`, which calls `vulkan_moe_binder`).
    #[cfg(vulkan_backend)]
    pub fn new_vulkan(
        vk: &'a infr_vulkan::VulkanBackend,
        g: &Gguf,
        cfg: &crate::Config,
        ec: &'a crate::EngineConfig,
        head: &MtpHeadWeights,
        embed_table: &'a [f32],
        max_ctx: usize,
    ) -> Result<Self> {
        let bind = crate::seam::vulkan_upload_bind(vk, g, cfg);
        Self::build(vk, &*bind, g, cfg, ec, head, embed_table, max_ctx)
    }

    /// Construct over the Metal backend (raw native-dtype upload — mirrors
    /// `SeamModel::generate_metal_session`'s weight closure).
    #[cfg(metal_backend)]
    pub fn new_metal(
        mtl: &'a infr_metal::MetalBackend,
        g: &Gguf,
        cfg: &crate::Config,
        ec: &'a crate::EngineConfig,
        head: &MtpHeadWeights,
        embed_table: &'a [f32],
        max_ctx: usize,
    ) -> Result<Self> {
        Self::build(
            mtl,
            &|_name, tb, dt, _n| {
                let buf = mtl
                    .alloc(tb.len().max(1), BufferUsage::Weights)
                    .map_err(|e| anyhow!("{e}"))?;
                mtl.upload(buf.as_ref(), &tb.materialize())
                    .map_err(|e| anyhow!("{e}"))?;
                Ok((buf, dt))
            },
            g,
            cfg,
            ec,
            head,
            embed_table,
            max_ctx,
        )
    }

    /// Borrow an existing [`MtpHeadCache`] on `be` without re-uploading any weights.
    pub(super) fn from_cache(
        be: &'a dyn Backend,
        cfg: &crate::Config,
        ec: &'a crate::EngineConfig,
        cache: &'a mut MtpHeadCache,
        embed_table: &'a [f32],
    ) -> Self {
        Self {
            be,
            cfg: cfg.clone(),
            ec,
            fallback_embed: embed_table,
            store: MtpHeadStore::Borrowed(cache),
            build_secs: 0.0,
            exec_secs: 0.0,
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "each is a separate input of a session, from a different owner"
    )]
    pub(super) fn build(
        be: &'a dyn Backend,
        bind_weight: &BindWeightFn,
        g: &Gguf,
        cfg: &crate::Config,
        ec: &'a crate::EngineConfig,
        head: &MtpHeadWeights,
        embed_table: &'a [f32],
        max_ctx: usize,
    ) -> Result<Self> {
        let cache = MtpHeadCache::build(be, bind_weight, g, cfg, head, max_ctx)?;
        Ok(Self {
            be,
            cfg: cfg.clone(),
            ec,
            fallback_embed: embed_table,
            store: MtpHeadStore::Owned(cache),
            build_secs: 0.0,
            exec_secs: 0.0,
        })
    }

    /// The embedding row of `token`. The id is the tokenizer's, which can name more ids than the
    /// table has rows.
    fn embed_row(&self, token: u32) -> Result<&[f32]> {
        let ne = self.cfg.n_embd;
        let table: &[f32] = self
            .store
            .get()
            .own_embed
            .as_deref()
            .unwrap_or(self.fallback_embed);
        table.chunks_exact(ne).nth(token as usize).ok_or_else(|| {
            anyhow!(
                "MTP head: token {token} has no embedding row (the table has {})",
                table.len() / ne
            )
        })
    }

    /// Drain the cumulative build-vs-exec timing since the last call (or construction) —
    /// `generate_mtp_spec_vulkan`'s `INFR_PROF_STAGES=1` breakdown reads this once per spec cycle.
    pub fn take_timing(&mut self) -> (f64, f64) {
        (
            std::mem::take(&mut self.build_secs),
            std::mem::take(&mut self.exec_secs),
        )
    }

    /// One head forward over `rows = tokens.len()` `(token, h_target)` pairs at absolute KV
    /// positions `start_pos..start_pos+rows` (`docs/models/mtp.md`'s "The head, exactly"
    /// forward pseudocode — see
    /// `build_mtp_graph`'s doc for the op-level port). Returns `(logits [rows*vocab], h_mtp
    /// [rows*ne])`. `WriteKv` OVERWRITES any existing rows at these positions (a re-draft's next
    /// `catch_up`/`draft` at the same positions is expected to do exactly this — `docs/models/mtp.md`'s
    /// "The driver" section, last paragraph).
    pub fn forward(
        &mut self,
        tokens: &[u32],
        h_rows: &[f32],
        start_pos: usize,
        want_logits: bool,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let rows = tokens.len();
        let ne = self.cfg.n_embd;
        anyhow::ensure!(
            h_rows.len() == rows * ne,
            "MTP head forward: h_rows length {} != rows*ne {}",
            h_rows.len(),
            rows * ne
        );
        let store = self.store.get();
        anyhow::ensure!(
            start_pos + rows <= store.max_ctx,
            "MTP head forward: KV overflow ({start_pos}+{rows} > max_ctx {})",
            store.max_ctx
        );

        let mut e_raw = Vec::with_capacity(rows * ne);
        for &t in tokens {
            e_raw.extend_from_slice(self.embed_row(t)?);
        }
        let positions: Vec<i32> = (start_pos as i32..(start_pos + rows) as i32).collect();

        let t_build = std::time::Instant::now();
        let (mut graph, h) = build_mtp_graph(
            &self.cfg,
            &store.wspecs,
            store.max_ctx,
            rows,
            start_pos,
            false,
            want_logits,
        );
        apply_mtp_weight_scales(&mut graph, &h.weights, &store.wscales);
        let plan = self.be.compile(&graph).map_err(|e| anyhow!("{e}"))?;
        self.build_secs += t_build.elapsed().as_secs_f64();

        let t_exec = std::time::Instant::now();
        let e_buf = self
            .be
            .alloc(rows * ne * 4, BufferUsage::Staging)
            .map_err(|e| anyhow!("{e}"))?;
        let h_buf = self
            .be
            .alloc(rows * ne * 4, BufferUsage::Staging)
            .map_err(|e| anyhow!("{e}"))?;
        let pos_buf = self
            .be
            .alloc(rows * 4, BufferUsage::Staging)
            .map_err(|e| anyhow!("{e}"))?;
        // KV-only catch-up (`want_logits == false`): no lm_head output to read back.
        // Written directly: allocated per call for `rows` rows, which no reserve prices. Bounded
        // device-side staging is in the backlog.
        let logits_out = match h.logits {
            Some(_) => Some(crate::seam::logits::HostLogits::direct(
                self.be,
                rows * self.cfg.vocab * 4,
            )?),
            None => None,
        };
        let hmtp_buf = self
            .be
            .alloc(rows * ne * 4, BufferUsage::Readback)
            .map_err(|e| anyhow!("{e}"))?;

        self.be
            .upload(e_buf.as_ref(), bytemuck::cast_slice(&e_raw))
            .map_err(|e| anyhow!("{e}"))?;
        self.be
            .upload(h_buf.as_ref(), bytemuck::cast_slice(h_rows))
            .map_err(|e| anyhow!("{e}"))?;
        self.be
            .upload(pos_buf.as_ref(), bytemuck::cast_slice(&positions))
            .map_err(|e| anyhow!("{e}"))?;

        let mut b = Bindings::new();
        b.bind(h.e_raw, e_buf.as_ref());
        b.bind(h.h_in, h_buf.as_ref());
        b.bind(h.positions, pos_buf.as_ref());
        b.bind(h.k_cache, store.k_cache.as_ref());
        b.bind(h.v_cache, store.v_cache.as_ref());
        for (i, wid) in h.weights.iter().enumerate() {
            b.bind(*wid, store.wbufs[i].as_ref());
        }
        if let (Some(lid), Some(out)) = (h.logits, logits_out.as_ref()) {
            b.bind(lid, out.target());
        }
        b.bind(h.h_mtp, hmtp_buf.as_ref());

        self.be.execute(plan.as_ref(), &b)?;

        let mut logits = Vec::new();
        if let Some(out) = logits_out.as_ref() {
            logits = vec![0f32; rows * self.cfg.vocab];
            out.read(self.be, &mut logits)?;
        }
        let mut h_mtp = vec![0f32; rows * ne];
        self.be
            .download(hmtp_buf.as_ref(), bytemuck::cast_slice_mut(&mut h_mtp))
            .map_err(|e| anyhow!("{e}"))?;
        self.exec_secs += t_exec.elapsed().as_secs_f64();
        Ok((logits, h_mtp))
    }

    /// One SELF-CHAINING draft step (`draft`'s inner loop body): forward `tok`/`h_row` at `pos`
    /// and return `(id, prob, h_mtp)` — the drafted token id, its softmax top-1 probability, and
    /// the head's own hidden output to feed the NEXT step. Issue #33 follow-up to de35727's
    /// GPU-resident VERIFY accept: when the backend advertises `Capabilities::argmax_prob` (and
    /// `INFR_GPU_DRAFT_PROB` isn't `0`), builds the FUSED graph (`build_mtp_graph`'s
    /// `fuse_prob`) so only 8 bytes read back instead of the whole `[vocab]` logits row — the
    /// profiler-measured dominant per-step draft cost was the host `top1_softmax` scan this
    /// replaces (~650-700us on a 151936-token vocab), not the download bytes themselves
    /// (~25-50us), so the fused reduce kills both in one pass. Falls back to
    /// [`forward`](Self::forward) + [`top1_softmax`] otherwise (Metal, or the A/B escape) —
    /// bit-identical results either way (both compute the SAME argmax; `DEFAULT_P_MIN == 0.0`
    /// means the `prob` value alone can never flip a `prob < p_min` decision, so the two paths'
    /// accept/reject/token stream is provably identical on the shipped default — see
    /// `Op::ArgmaxProb`'s doc on the reduction-order caveat for a future nonzero `p_min`).
    pub(super) fn forward_draft(
        &mut self,
        tok: u32,
        h_row: &[f32],
        pos: usize,
    ) -> Result<(u32, f32, Vec<f32>)> {
        if !self.gpu_draft_prob_enabled() {
            let (logits, h_mtp) = self.forward(&[tok], h_row, pos, true)?;
            let (id, p) = top1_softmax(&logits);
            return Ok((id, p, h_mtp));
        }

        let ne = self.cfg.n_embd;
        anyhow::ensure!(
            h_row.len() == ne,
            "MTP head forward_draft: h_row length {} != ne {ne}",
            h_row.len()
        );
        let store = self.store.get();
        anyhow::ensure!(
            pos < store.max_ctx,
            "MTP head forward_draft: KV overflow ({pos}+1 > max_ctx {})",
            store.max_ctx
        );

        // Validate `tok` before building/compiling the graph so an out-of-range id fails fast.
        let _ = self.embed_row(tok)?;
        let positions = [pos as i32];

        let t_build = std::time::Instant::now();
        let (mut graph, h) =
            build_mtp_graph(&self.cfg, &store.wspecs, store.max_ctx, 1, pos, true, true);
        apply_mtp_weight_scales(&mut graph, &h.weights, &store.wscales);
        let plan = self.be.compile(&graph).map_err(|e| anyhow!("{e}"))?;
        self.build_secs += t_build.elapsed().as_secs_f64();

        let e_raw = self.embed_row(tok)?;
        let t_exec = std::time::Instant::now();
        let e_buf = self
            .be
            .alloc(ne * 4, BufferUsage::Staging)
            .map_err(|e| anyhow!("{e}"))?;
        let h_buf = self
            .be
            .alloc(ne * 4, BufferUsage::Staging)
            .map_err(|e| anyhow!("{e}"))?;
        let pos_buf = self
            .be
            .alloc(4, BufferUsage::Staging)
            .map_err(|e| anyhow!("{e}"))?;
        let hmtp_buf = self
            .be
            .alloc(ne * 4, BufferUsage::Readback)
            .map_err(|e| anyhow!("{e}"))?;
        let id_buf = self
            .be
            .alloc(4, BufferUsage::Readback)
            .map_err(|e| anyhow!("{e}"))?;
        let prob_buf = self
            .be
            .alloc(4, BufferUsage::Readback)
            .map_err(|e| anyhow!("{e}"))?;

        self.be
            .upload(e_buf.as_ref(), bytemuck::cast_slice(e_raw))
            .map_err(|e| anyhow!("{e}"))?;
        self.be
            .upload(h_buf.as_ref(), bytemuck::cast_slice(h_row))
            .map_err(|e| anyhow!("{e}"))?;
        self.be
            .upload(pos_buf.as_ref(), bytemuck::cast_slice(&positions))
            .map_err(|e| anyhow!("{e}"))?;

        let (id_out, prob_out) = h
            .id_prob
            .expect("build_mtp_graph(fuse_prob=true) always sets id_prob");

        let mut b = Bindings::new();
        b.bind(h.e_raw, e_buf.as_ref());
        b.bind(h.h_in, h_buf.as_ref());
        b.bind(h.positions, pos_buf.as_ref());
        b.bind(h.k_cache, store.k_cache.as_ref());
        b.bind(h.v_cache, store.v_cache.as_ref());
        for (i, wid) in h.weights.iter().enumerate() {
            b.bind(*wid, store.wbufs[i].as_ref());
        }
        // NOTE: `h.logits` is Internal in the fused graph (never bound — see build_mtp_graph's
        // doc); only h_mtp + the two 8-byte accept outputs cross the bus.
        b.bind(h.h_mtp, hmtp_buf.as_ref());
        b.bind(id_out, id_buf.as_ref());
        b.bind(prob_out, prob_buf.as_ref());

        self.be.execute(plan.as_ref(), &b)?;

        let mut h_mtp = vec![0f32; ne];
        self.be
            .download(hmtp_buf.as_ref(), bytemuck::cast_slice_mut(&mut h_mtp))
            .map_err(|e| anyhow!("{e}"))?;
        // Device-side accept ids/probs (mirrors the decode loop's Op::Argmax/Op::Sample readback
        // in seam/runner/decode.rs): raw 4-byte little-endian id, plain f32 prob.
        let mut idb = [0u8; 4];
        self.be
            .download(id_buf.as_ref(), &mut idb)
            .map_err(|e| anyhow!("{e}"))?;
        let id = u32::from_le_bytes(idb);
        let mut pb = [0u8; 4];
        self.be
            .download(prob_buf.as_ref(), &mut pb)
            .map_err(|e| anyhow!("{e}"))?;
        let prob = f32::from_le_bytes(pb);
        self.exec_secs += t_exec.elapsed().as_secs_f64();

        Ok((id, prob, h_mtp))
    }

    /// Whether [`forward_draft`](Self::forward_draft) should build the fused `Op::ArgmaxProb`
    /// graph: the backend must advertise the capability, and the `spec.gpu_draft_prob` A/B escape
    /// (`INFR_GPU_DRAFT_PROB` — byte-identity verification against the host
    /// `top1_softmax` path) must be on.
    fn gpu_draft_prob_enabled(&self) -> bool {
        self.be.capabilities().argmax_prob && self.ec.spec.gpu_draft_prob
    }

    /// Whether [`draft_chain`](Self::draft_chain) can run: the head's embedding table uploaded as
    /// a device Weight (see `build_embed_chain_buf`) — `None` when the backend/dtype doesn't
    /// support on-device `Op::EmbedGather` for this table (Metal today, or an unsupported quant
    /// format). Callers gate the fused-chain fast path on this and fall back to [`draft()`].
    pub fn can_draft_chain(&self) -> bool {
        self.store.get().embed_buf.is_some()
    }

    /// The self-chained greedy draft loop (issue #33 follow-up to `forward_draft`'s per-step
    /// fusion): unrolls `n_steps` copies of the head forward into ONE [`Graph`]
    /// (`build_mtp_draft_chain_graph`) — id/`h_mtp` chained device-side via
    /// `Op::EmbedGather`/internal tensors instead of the old `draft()`'s `n_steps` sequential
    /// submit→wait→readback round-trips — compiles + executes it ONCE, and downloads the
    /// `n_steps` drafted ids in one pass. Measured baseline: `n_max = 6` round-trips cost ~9ms/
    /// cycle on Qwen3.5-9B, ~0.9ms/step of which is pure submit/wait/readback/alloc overhead (not
    /// compute) — fusing to one submission is expected to roughly halve draft wall time.
    ///
    /// ## Correctness
    /// `crate::seam::model::spec_accept` (the VERIFY step every caller of `draft`/`draft_chain`
    /// runs the candidates through) only ever COMMITS a token the trunk's own greedy argmax
    /// independently confirms — the draft candidates are a proposal, never committed directly.
    /// That means the draft head's numerics can only ever affect α (how many of its guesses the
    /// trunk happens to agree with), NEVER which tokens land in the output stream: the committed
    /// stream is provably trunk-greedy regardless of whether the draft ran as `n_steps` separate
    /// calls or one fused chain. The fixed `n_steps`-long unroll (no early exit mid-chain) is valid
    /// because greedy drafting uses `DEFAULT_P_MIN == 0.0` and a softmax top-1 probability is
    /// always `> 0.0`, so `draft`'s `if p < p_min { break }` NEVER fires in practice — every greedy
    /// draft call already runs the full `n_max` steps today, so unrolling exactly that many steps
    /// changes nothing observable. Finally, `Op::EmbedGather` here reads the SAME embedding table
    /// (`w_embd`, uploaded from the identical GGUF tensor `build_embed_chain_buf` resolves) the
    /// host-side `forward_draft`/`draft` path reads via `embed_table` — same bytes, same dequant —
    /// so α should match or improve, never regress from a table mismatch.
    ///
    /// Requires [`can_draft_chain`](Self::can_draft_chain); panics (via `expect`) if called
    /// without checking it first — callers MUST gate on `can_draft_chain()` (see
    /// `generate_mtp_spec_core`'s greedy branch).
    pub fn draft_chain(
        &mut self,
        id_last: u32,
        pending_h: &[f32],
        n_past: usize,
        n_steps: usize,
    ) -> Result<Vec<u32>> {
        let ne = self.cfg.n_embd;
        anyhow::ensure!(
            pending_h.len() == ne,
            "MTP head draft_chain: pending_h length {} != ne {ne}",
            pending_h.len()
        );
        let store = self.store.get();
        anyhow::ensure!(
            n_past + n_steps <= store.max_ctx,
            "MTP head draft_chain: KV overflow ({n_past}+{n_steps} > max_ctx {})",
            store.max_ctx
        );
        anyhow::ensure!(n_steps > 0, "MTP head draft_chain: n_steps must be > 0");

        let t_build = std::time::Instant::now();
        let (mut graph, h) = build_mtp_draft_chain_graph(
            &self.cfg,
            &store.wspecs,
            store.embed_dtype,
            store.max_ctx,
            n_steps,
            n_past,
        );
        apply_mtp_weight_scales(&mut graph, &h.weights, &store.wscales);
        let plan = self.be.compile(&graph).map_err(|e| anyhow!("{e}"))?;
        self.build_secs += t_build.elapsed().as_secs_f64();

        let t_exec = std::time::Instant::now();
        let id0_buf = self
            .be
            .alloc(4, BufferUsage::Staging)
            .map_err(|e| anyhow!("{e}"))?;
        let h0_buf = self
            .be
            .alloc(ne * 4, BufferUsage::Staging)
            .map_err(|e| anyhow!("{e}"))?;
        let mut pos_bufs = Vec::with_capacity(n_steps);
        for _ in 0..n_steps {
            pos_bufs.push(
                self.be
                    .alloc(4, BufferUsage::Staging)
                    .map_err(|e| anyhow!("{e}"))?,
            );
        }
        let mut id_bufs = Vec::with_capacity(n_steps);
        for _ in 0..n_steps {
            id_bufs.push(
                self.be
                    .alloc(4, BufferUsage::Readback)
                    .map_err(|e| anyhow!("{e}"))?,
            );
        }

        self.be
            .upload(id0_buf.as_ref(), bytemuck::cast_slice(&[id_last as i32]))
            .map_err(|e| anyhow!("{e}"))?;
        self.be
            .upload(h0_buf.as_ref(), bytemuck::cast_slice(pending_h))
            .map_err(|e| anyhow!("{e}"))?;
        for (s, pos_buf) in pos_bufs.iter().enumerate() {
            let p = (n_past + s) as i32;
            self.be
                .upload(pos_buf.as_ref(), bytemuck::cast_slice(&[p]))
                .map_err(|e| anyhow!("{e}"))?;
        }

        let embed_buf = store
            .embed_buf
            .as_ref()
            .expect("draft_chain requires can_draft_chain() to be checked by the caller")
            .as_ref();

        let mut b = Bindings::new();
        b.bind(h.id0, id0_buf.as_ref());
        b.bind(h.h0, h0_buf.as_ref());
        b.bind(h.k_cache, store.k_cache.as_ref());
        b.bind(h.v_cache, store.v_cache.as_ref());
        for (i, wid) in h.weights.iter().enumerate() {
            b.bind(*wid, store.wbufs[i].as_ref());
        }
        b.bind(h.w_embd, embed_buf);
        for (pos_id, pos_buf) in h.pos_s.iter().zip(pos_bufs.iter()) {
            b.bind(*pos_id, pos_buf.as_ref());
        }
        for (id_id, id_buf) in h.ids.iter().zip(id_bufs.iter()) {
            b.bind(*id_id, id_buf.as_ref());
        }

        self.be.execute(plan.as_ref(), &b)?;

        let mut out = Vec::with_capacity(n_steps);
        for buf in &id_bufs {
            let mut idb = [0u8; 4];
            self.be
                .download(buf.as_ref(), &mut idb)
                .map_err(|e| anyhow!("{e}"))?;
            out.push(u32::from_le_bytes(idb));
        }
        self.exec_secs += t_exec.elapsed().as_secs_f64();

        Ok(out)
    }
}
