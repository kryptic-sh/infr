//! The forward's resident state: where each tensor's value lives, the device buffers it is held
//! in, and the cached forms of the bound weights.

use super::*;
use infr_core::tensor::TensorDesc;
use std::fmt::Write;

/// Every quantization with a native Metal Linear kernel that reads the raw GGUF blocks, as
/// `(dtype, kernel, needs kernels.metal.kquant_native)`. `weight_qui` picks its kernel from here
/// and the working-set refusal in `weight_buf` lists its formats from here, so neither can drift.
pub(super) const NATIVE_QUANT_KERNELS: &[(DType, &str, bool)] = &[
    (DType::Q4K, "linear_q4k", false),
    (DType::Q5K, "linear_q5k", true),
    (DType::Q2K, "linear_q2k", true),
    (DType::Q3K, "linear_q3k", true),
    (DType::Q6K, "linear_q6k", false),
    (DType::Q8_0, "linear_q8_0", false),
    (DType::Q5_0, "linear_q5_0", false),
    (DType::Q4_0, "linear_q4_0", false),
    (DType::Q5_1, "linear_q5_1", false),
    (DType::Q4_1, "linear_q4_1", false),
    (DType::Mxfp4, "linear_mxfp4", false),
    (DType::Nvfp4, "linear_nvfp4", false),
    (DType::Q2_0, "linear_q2_0", false),
    (DType::Pq2_0, "linear_pq2_0", false),
    (DType::Tq2_0, "linear_tq2_0", false),
    (DType::Tq1_0, "linear_tq1_0", false),
    (DType::Ptq1_0, "linear_ptq1_0", false),
    (DType::Q1_0, "linear_q1_0", false),
    (DType::Pq1_0, "linear_pq1_0", false),
    (DType::Iq4Xs, "linear_iq4xs", false),
    (DType::Iq4Nl, "linear_iq4nl", false),
    (DType::Iq2Xxs, "linear_iq2xxs", false),
    (DType::Iq3Xxs, "linear_iq3xxs", false),
    (DType::Iq3S, "linear_iq3s", false),
    (DType::Iq2S, "linear_iq2s", false),
    (DType::Iq2Xs, "linear_iq2xs", false),
    (DType::Iq1S, "linear_iq1s", false),
    (DType::Iq1M, "linear_iq1m", false),
];

/// The native kernel for `dt`, or `None` when it has none (or its switch, `kquant_native`, is off).
pub(super) fn native_quant_kernel(dt: DType, kquant_native: bool) -> Option<&'static str> {
    NATIVE_QUANT_KERNELS
        .iter()
        .find(|&&(d, _, gated)| d == dt && (kquant_native || !gated))
        .map(|&(_, kern, _)| kern)
}

/// What a `weight_buf` caller reads the f32 copy for, which decides what its refusal can truthfully
/// say about the cause.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum CacheUse {
    /// A `Linear` weight that took the dequant-to-f32 fallback instead of a native kernel.
    LinearFallback,
    /// Any other op's weight (norm scale, bias, router, conv, Mla `wk_b`/`wv_b`, ...): those ops
    /// read f32 whatever the dtype, and no switch changes that.
    NonLinear,
}

/// Why `weight_buf` would hold a `dt` tensor at f32, and the natively supported quantizations as
/// context. Pure, so the wording is testable; the working-set check itself needs a device.
pub(super) fn f32_cache_cause(dt: DType, usage: CacheUse, m: &MetalCfg) -> String {
    let gated = |dt: DType| {
        NATIVE_QUANT_KERNELS
            .iter()
            .any(|&(d, _, gated)| d == dt && gated)
    };
    let float_switch = match dt {
        DType::F16 => Some(("f16_native", m.f16_native)),
        DType::Bf16 => Some(("bf16_native", m.bf16_native)),
        DType::F32 => Some(("f32_native", m.f32_native)),
        _ => None,
    };
    let cause = match (usage, float_switch) {
        (CacheUse::NonLinear, _) => format!(
            "this {dt:?} tensor belongs to an op that reads its weights at f32; there is no \
             native path for it"
        ),
        (CacheUse::LinearFallback, Some((key, false))) => format!(
            "the native {dt:?} Linear kernel is switched off (kernels.metal.{key}=false), so \
             its weights are cached at f32"
        ),
        (CacheUse::LinearFallback, _) if !m.kquant_native && gated(dt) => format!(
            "{dt:?} has a native Metal kernel only with kernels.metal.kquant_native on, and it \
             is off, so its weights are cached at f32"
        ),
        (CacheUse::LinearFallback, Some((_, true))) => {
            format!("a native {dt:?} Linear kernel exists, but this weight took the f32 fallback")
        }
        (CacheUse::LinearFallback, None) if native_quant_kernel(dt, true).is_some() => {
            format!("a native {dt:?} kernel exists, but this weight took the f32 fallback")
        }
        (CacheUse::LinearFallback, None) => {
            format!("{dt:?} has no native Metal kernel, so its weights are cached at f32")
        }
    };
    let native: Vec<String> = NATIVE_QUANT_KERNELS
        .iter()
        .filter(|&&(_, _, gated)| m.kquant_native || !gated)
        .map(|&(d, _, _)| format!("{d:?}"))
        .collect();
    let mut advice = format!("Natively supported quantizations: {}.", native.join(" / "));
    if !m.kquant_native {
        let off: Vec<String> = NATIVE_QUANT_KERNELS
            .iter()
            .filter(|&&(_, _, gated)| gated)
            .map(|&(d, _, _)| format!("{d:?}"))
            .collect();
        let _ = write!(
            advice,
            " {} are also native with kernels.metal.kquant_native on.",
            off.join(" / ")
        );
    }
    format!("{cause}. {advice}")
}

/// A quantized weight in the compact FACTORED device form (`infr_gguf::dequant::Factored`):
/// bit-packed codes (4/6/8-bit, chosen by the format's max code), one `(sc, m)` i16 pair per
/// 16-element block, and one `(d, dmin)` f16 pair per `dblk` elements, so
/// `weight = (d*sc)*code + (dmin*m)` — bit-for-bit the `dequant` reference (same f32 multiplies).
/// Q4_K lands at ~6.1 bpw resident and Q6_K at ~8.1, vs 32 for a dequant-to-f32 weight; decode
/// GEMV is bound on exactly this stream.
pub struct QuiWeight {
    pub(super) codes: MtlBuffer,
    pub(super) scm: MtlBuffer,
    pub(super) dd: MtlBuffer,
    /// Kernel matching the code packing: `linear_quik4`/`linear_quik6`/`linear_quik8`.
    pub(super) kern: &'static str,
    /// log2(elements per `(d, dmin)` pair): 5 for legacy 32-element blocks, 8 for K-quants.
    pub(super) dshift: u32,
}

/// Where a tensor's current value lives. GPU ops keep their results on the device and only pay a
/// CPU↔GPU round-trip when a host-side op (or the final write-back) actually needs the bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Loc {
    Host,
    Device,
}

/// Cached per-row half-cast scale (`srow`, scratch tag 27) for `(src, m, k)`.
/// Holding both `Arc<MtlBuffer>`s ensures neither `MTLBuffer` address can be recycled while
/// cached; invalidated on any write to `src` or `srow` and cleared in `flush`.
pub(super) struct SrowCache {
    pub(super) src: Arc<MtlBuffer>,
    pub(super) m: usize,
    pub(super) k: usize,
    pub(super) srow: Arc<MtlBuffer>,
}

/// Per-forward execution state: the host mirror (`vals`), a device buffer per tensor (`dev`), where
/// each tensor currently lives (`loc`), and the open command buffer that batches consecutive GPU
/// ops so they share a single commit + wait instead of one per op. When `tape` is armed, every
/// encoded dispatch is also recorded for decode replay (see [`Tape`]), and `posbuf` carries the
/// bound positions buffer the dynamic-pos kernels read.
pub(super) struct Resident {
    pub(super) vals: Vec<Vec<f32>>,
    pub(super) dev: Vec<Option<Arc<MtlBuffer>>>,
    pub(super) loc: Vec<Loc>,
    /// Device buffers checked out from (or newly allocated for) [`MetalBackend::dev_pool`] during
    /// this non-recording forward; returned to `dev_pool` after the trailing `flush` succeeds.
    /// Direct-bound `Input`/`Output` buffers are never placed here.
    pub(super) pooled: Vec<Arc<MtlBuffer>>,
    pub(super) cb: Option<Retained<ProtocolObject<dyn MTLCommandBuffer>>>,
    pub(super) enc: Option<Retained<ProtocolObject<dyn MTLComputeCommandEncoder>>>,
    pub(super) tape: Option<Vec<TapeEntry>>,
    pub(super) posbuf: Option<MtlBuffer>,
    /// Linear→Add residual fusion (see [`fusion_cfg`]): Linear op index → (residual tensor, final
    /// dst). The absorbed `Add`s are in the walk's skip set, which lives with the walk
    /// (`run_graph`'s local, handed to `infr_core::exec::run_ops`) rather than here — only the
    /// `Linear` arm reads `fused`.
    pub(super) fused: std::collections::HashMap<usize, (TensorId, TensorId)>,
    /// GPU-counter sampling state (`prof.metal_device_time=counters`): the timestamp sample
    /// buffers (one more each time the batch fills the last, kept for the next batch) and the
    /// batch's (kernel, sample pair) log. Each dispatch is its own sampled encoder.
    pub(super) csb: Vec<Retained<ProtocolObject<dyn MTLCounterSampleBuffer>>>,
    pub(super) counters: CounterLog,
    /// Host-read override of the graph's baked position (see `run_graph`): the seam's replay
    /// loop re-executes one compiled decode graph (baked pos=0) and only rewrites the bound
    /// positions buffer, so on any decode-shaped graph the position-consuming ops (Attention,
    /// WriteKv) must take the CURRENT position — the tape path reads it on the GPU; this covers
    /// every graph the tape can't (MoE, gemma shapes, hd without a dyn instantiation).
    pub(super) dynpos: Option<u32>,
    /// Cached per-row half-cast scale (`srow`, scratch tag 27) for `(src, m, k)`.
    pub(super) srow_cache: Option<SrowCache>,
}

/// Reinterpret raw buffer bytes as `f32` per `dtype` (dequantizing quant/f16/bf16, widening integer
/// tensors). The host-side "read a tensor's value", matching `infr-cpu`'s `bytes_to_f32`.
pub(super) fn bytes_to_f32(bytes: &[u8], dtype: DType) -> Result<Vec<f32>> {
    // Decoded per element, never cast: a weight slice of the GGUF mapping is only as aligned as the
    // file's `general.alignment`, which may be below 4.
    Ok(match dtype {
        DType::I32 => bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| i32::from_le_bytes(c) as f32)
            .collect(),
        DType::U32 => bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| u32::from_le_bytes(c) as f32)
            .collect(),
        DType::I64 => bytes
            .as_chunks::<8>()
            .0
            .iter()
            .map(|&c| i64::from_le_bytes(c) as f32)
            .collect(),
        // F32 / F16 / Bf16 / quants: the shared host dequant.
        other => dequant_block(other, bytes)?,
    })
}

/// The error for a tensor whose bytes do not decode, naming the tensor and its format.
pub(super) fn undecodable(id: TensorId, dtype: DType, why: impl std::fmt::Display) -> Error {
    Error::Backend(format!(
        "metal backend: decoding tensor {} ({dtype:?}): {why}",
        id.0
    ))
}

impl MetalBackend {
    // ---- small device-buffer helpers (StorageModeShared = CPU-visible on Apple Silicon) ----

    /// A device buffer initialized from an f32 host slice.
    pub(super) fn f32_buf(&self, data: &[f32]) -> Result<MtlBuffer> {
        let buf = new_shared_buffer(&self.device, data.len().max(1) * 4)?;
        // SAFETY: the new buffer holds at least `data.len()` f32s and nothing else refers to it.
        unsafe {
            std::ptr::copy_nonoverlapping(data.as_ptr(), buf.contents() as *mut f32, data.len());
        }
        Ok(buf)
    }

    /// [`infr_core::math::rope_freqs`]`(theta, rope_dim)` in a device buffer, the per-pair
    /// frequencies every rotary kernel binds so each angle matches the CPU reference's
    /// `pos * freq` bit for bit. Uploaded on first use of a `(theta, rope_dim)` shape and kept
    /// for the backend's life so recorded decode-replay tapes never outlive it.
    pub(super) fn rope_freq_table(&self, theta: f32, rope_dim: usize) -> Result<Arc<MtlBuffer>> {
        let mut tables = self
            .rope_freq_tables
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(b) = tables.get(&(theta.to_bits(), rope_dim)) {
            return Ok(Arc::clone(b));
        }
        let freqs = infr_core::math::rope_freqs(theta, rope_dim);
        let b = Arc::new(self.f32_buf(&freqs)?);
        tables.insert((theta.to_bits(), rope_dim), Arc::clone(&b));
        Ok(b)
    }

    /// A zeroed device buffer of `n` f32s.
    pub(super) fn zeros_buf(&self, n: usize) -> Result<MtlBuffer> {
        let bytes = n
            .max(1)
            .checked_mul(4)
            .ok_or_else(|| crate::be(format!("zeros_buf: {n} f32s overflows usize bytes")))?;
        let buf = new_shared_buffer(&self.device, bytes)?;
        // MTLBuffer contents are not guaranteed zeroed by Metal; fulfill the zero-init contract.
        // SAFETY: the new buffer is `bytes` long.
        unsafe { std::ptr::write_bytes(buf.contents() as *mut u8, 0u8, bytes) };
        Ok(buf)
    }

    /// A reusable op-scratch buffer of at least `n` f32s (see `MetalBackend::scratch`): the tag's
    /// pooled buffer, replaced by a larger one when it is too small. Keyed on the tag alone, not
    /// the size, so a size that changes per call (the KV dequant prepass grows with `kv_len`)
    /// reuses one buffer instead of pooling one per size for the backend's life. Contents are
    /// whatever the last user left: every caller overwrites the elements it reads.
    pub(super) fn scratch_buf(&self, n: usize, tag: u8) -> Result<Arc<MtlBuffer>> {
        let mut pool = self.scratch.lock().unwrap();
        let have = pool.get(&tag).map(|(cap, _)| *cap);
        let max = self.device.maxBufferLength() / 4;
        if let Some(cap) = policy::scratch_capacity(have, n, max) {
            pool.insert(tag, (cap, Arc::new(self.zeros_buf(cap)?)));
        }
        Ok(pool[&tag].1.clone())
    }

    /// Read `n` f32s out of a device buffer.
    ///
    /// # Panics
    ///
    /// When `buf` is shorter than `n` f32s.
    pub(super) fn read_f32(buf: &MtlBuffer, n: usize) -> Vec<f32> {
        assert!(
            buf.length() as usize / 4 >= n,
            "a device buffer of {} bytes holds fewer than {n} f32s",
            buf.length()
        );
        let mut out = vec![0f32; n];
        // SAFETY: the buffer holds `n` f32s (asserted), shared and page-aligned. The executor's
        // caller holds `MetalBackend::access`, and every GPU write to it has been waited for.
        unsafe {
            std::ptr::copy_nonoverlapping(buf.contents() as *const f32, out.as_mut_ptr(), n);
        }
        out
    }

    /// Read `n` i32s out of a device buffer.
    ///
    /// # Panics
    ///
    /// When `buf` is shorter than `n` i32s.
    pub(super) fn read_i32(buf: &MtlBuffer, n: usize) -> Vec<i32> {
        assert!(
            buf.length() as usize / 4 >= n,
            "a device buffer of {} bytes holds fewer than {n} i32s",
            buf.length()
        );
        let mut out = vec![0i32; n];
        // SAFETY: the buffer holds `n` i32s (asserted), shared and page-aligned. The executor's
        // caller holds `MetalBackend::access`, and every GPU write to it has been waited for.
        unsafe {
            std::ptr::copy_nonoverlapping(buf.contents() as *const i32, out.as_mut_ptr(), n);
        }
        out
    }

    /// Ensure an integer (`I32` / `U32`) tensor's raw 32-bit device buffer is available:
    /// - If already on device (`Loc::Device`), returns its device buffer directly (raw 32-bit
    ///   integer words written by an earlier GPU op).
    /// - Else if it is a bound `I32` / `U32` input, returns the bound buffer directly rather than
    ///   uploading the `f32`-widened host mirror.
    /// - Otherwise falls back to [`Self::ensure_device`].
    pub(super) fn ensure_device_i32(
        &self,
        r: &mut Resident,
        g: &infr_core::graph::Graph,
        bindings: &Bindings,
        id: TensorId,
    ) -> Result<Arc<MtlBuffer>> {
        let i = id.0 as usize;
        if r.loc[i] == Loc::Device
            && let Some(dev) = &r.dev[i]
        {
            return Ok(dev.clone());
        }
        if matches!(g.desc(id).dtype, DType::I32 | DType::U32)
            && let Some(bound) = bindings.get(id)
        {
            return Ok(Arc::new(metal_buf(bound).raw.clone()));
        }
        self.ensure_device(r, id)
    }

    /// Ensure a tensor's value is a device buffer (uploading from the host mirror if needed), and
    /// return it. Tensors already produced on-device are returned as-is — no round-trip.
    pub(super) fn ensure_device(&self, r: &mut Resident, id: TensorId) -> Result<Arc<MtlBuffer>> {
        let i = id.0 as usize;
        if r.dev[i].is_none() || r.loc[i] == Loc::Host {
            r.srow_cache = None;
            r.dev[i] = Some(Arc::new(self.f32_buf(&r.vals[i])?));
            r.loc[i] = Loc::Device;
        }
        Ok(r.dev[i].clone().expect("filled just above"))
    }

    /// An uninitialized device buffer of `n` f32s (for `dev_dst` kernels that overwrite every
    /// element they produce, avoiding an O(n) CPU memset on 100+ MiB activation buffers in release
    /// builds). Debug builds poison with `0xFF` (= NaN as f32), matching
    /// [`MetalBackend::alloc_uninit`](crate::MetalBackend::alloc_uninit), so partial-write bugs
    /// surface loudly in tests.
    fn uninit_buf(&self, n: usize) -> Result<MtlBuffer> {
        let bytes = n
            .max(1)
            .checked_mul(4)
            .ok_or_else(|| crate::be(format!("uninit_buf: {n} f32s overflows usize bytes")))?;
        let buf = new_shared_buffer(&self.device, bytes)?;
        #[cfg(debug_assertions)]
        // SAFETY: `buf` is a freshly allocated shared-storage buffer of `bytes` bytes.
        unsafe {
            std::ptr::write_bytes(buf.contents() as *mut u8, 0xFFu8, bytes);
        }
        Ok(buf)
    }

    /// Take a best-fit reusable buffer of at least `need_bytes` from [`MetalBackend::dev_pool`].
    fn take_pooled_buf(&self, need_bytes: usize) -> Option<Arc<MtlBuffer>> {
        let mut pool = self.dev_pool.lock().unwrap();
        let idx = policy::pick_pooled_buf_index(
            pool.entries.iter().map(|(_, b)| b.length() as usize),
            need_bytes,
        )?;
        let (_, buf) = pool.entries.swap_remove(idx);
        #[cfg(debug_assertions)]
        // SAFETY: `buf` was returned to `dev_pool` after `flush` completed, so no GPU work
        // references it and `MetalBackend::access` serializes all forwards.
        unsafe {
            std::ptr::write_bytes(buf.contents() as *mut u8, 0xFFu8, buf.length() as usize);
        }
        Some(buf)
    }

    /// Advance the pool's forward generation, evict entries idle for more than
    /// [`policy::POOL_IDLE_FORWARDS_MAX`] forwards, and return this forward's pooled buffers
    /// tagged with the new generation (once the trailing `flush` has completed and no GPU work
    /// references them). Preserves reuse across interleaved graphs (e.g. a DiffusionGemma
    /// `denoise` step and a standalone sampler graph) while bounding growth on monotonically
    /// growing intermediates (e.g. MLA `TopkMask`).
    pub(super) fn return_pooled_bufs(&self, r: &mut Resident) {
        let mut pool = self.dev_pool.lock().unwrap();
        pool.forward_gen = pool.forward_gen.saturating_add(1);
        let fwd_gen = pool.forward_gen;
        pool.entries
            .retain(|(last_used, _)| policy::pool_entry_survives(*last_used, fwd_gen));
        for buf in r.pooled.drain(..) {
            pool.entries.push((fwd_gen, buf));
        }
    }

    /// Get (or allocate / reuse from [`MetalBackend::dev_pool`]) the device output buffer for a
    /// tensor, sized for `n` f32s. Callers overwrite every element they produce (ops that read
    /// prior values of `dst` — `Copy`, `CopyStrided`, `GatherRows`, `RmsNormAdd` — prepare `dst`
    /// via `ensure_device` or upload `r.vals[i]` before reaching here).
    pub(super) fn dev_dst(
        &self,
        r: &mut Resident,
        id: TensorId,
        n: usize,
    ) -> Result<Arc<MtlBuffer>> {
        let i = id.0 as usize;
        let min_bytes = n
            .checked_mul(4)
            .ok_or_else(|| crate::be(format!("dev_dst: {n} f32s overflows usize bytes")))?;
        let big_enough = matches!(&r.dev[i], Some(b) if b.length() as usize >= min_bytes);
        if !big_enough {
            let need_bytes = min_bytes.max(4);
            let buf = if r.tape.is_some() {
                // Recording a decode replay tape: the tape retains its own buffers for its
                // lifetime, so keep them out of `dev_pool`.
                Arc::new(self.zeros_buf(n)?)
            } else {
                let b = match self.take_pooled_buf(need_bytes) {
                    Some(pooled) => pooled,
                    None => Arc::new(self.uninit_buf(n)?),
                };
                r.pooled.push(Arc::clone(&b));
                b
            };
            r.dev[i] = Some(buf);
        }
        let out = r.dev[i].clone().expect("filled just above");
        if matches!(&r.srow_cache, Some(c) if c.src.as_ptr() == out.as_ptr()) {
            r.srow_cache = None;
        }
        Ok(out)
    }

    /// Ensure a tensor's value is in the host mirror `vals`, flushing the batch and downloading
    /// from the device if the latest value lives there. This is the only place a GPU→host stall
    /// happens.
    pub(super) fn ensure_host(
        &self,
        r: &mut Resident,
        g: &infr_core::graph::Graph,
        id: TensorId,
    ) -> Result<()> {
        let i = id.0 as usize;
        if r.loc[i] == Loc::Device {
            self.flush(r)?;
            let n = g.desc(id).numel();
            let dev = r.dev[i]
                .as_ref()
                .expect("a Device value has a device buffer");
            r.vals[i] = Self::read_f32(dev, n);
            r.loc[i] = Loc::Host;
        }
        Ok(())
    }

    /// Fetch a dequantized weight as a device f32 buffer, cached by the bound buffer's identity
    /// (`BufId`), not its address.
    ///
    /// GUARDED against silent OOM corruption: this cache stores the weight at 4 bytes/element,
    /// ballooning a quant tensor 4-8x. A Linear reaches it only for an F16/BF16/F32 weight whose
    /// native float kernel is switched off (`kernels.metal.{f16,bf16,f32}_native`; quantized
    /// Linear weights go through `weight_qui`, which falls back to the compact factored form).
    /// The non-Linear weights (norm scales, biases, ...) always come here. That can push a model
    /// that FITS in its stored form past the GPU working set, and Metal shared-storage
    /// allocation doesn't fail there: it silently corrupts under pressure (observed: a 4B
    /// IQ4_XS ballooned to 16 GB on a 12.9 GB working set and generated garbage with no error).
    /// Exceeding the budget is now a hard error naming the cause (`usage`).
    pub(super) fn weight_buf(
        &self,
        id: TensorId,
        usage: CacheUse,
        g: &infr_core::graph::Graph,
        bindings: &Bindings,
    ) -> Result<Arc<MtlBuffer>> {
        let buf = metal_buf(bindings.get(id).expect("metal backend: unbound Weight"));
        // Key on the UNDERLYING MTLBuffer, not the wrapper: the runner rebuilds its bindings map
        // per prefill graph, so wrapper addresses change every forward and a wrapper-keyed cache
        // re-repacks each one — hundreds of ms per forward on a factored-format checkpoint. The
        // MTLBuffer lives as long as the uploaded weight, so it is stable across forwards.
        //
        // But its `contents()` POINTER is only the slot, never the identity — Metal re-hands a
        // released buffer's address to the next allocation, and this cache does not retain the
        // weight it dequantized from, so nothing keeps that address occupied. `buf.id()` carries
        // the allocation's uid alongside, and a hit is served only when it matches; see `idcache`.
        let key = buf.id();
        if let Some(w) = self.weight_cache.lock().unwrap().get(key) {
            return Ok(w.clone());
        }
        let dt = g.desc(id).dtype;
        let want = (g.desc(id).numel() * 4) as u64;
        let used = self.device.currentAllocatedSize() as u64;
        let budget = self.device.recommendedMaxWorkingSetSize();
        if budget > 0 && used + want > budget {
            let cause = f32_cache_cause(dt, usage, self.metal());
            return Err(Error::Backend(format!(
                "dequant-cached f32 weight would exceed the GPU working set: \
                 {:.2} GiB allocated + {:.2} GiB for this {dt:?} tensor > {:.2} GiB budget. \
                 {cause} The total no longer fits, and proceeding would corrupt silently. \
                 Use a smaller quantization or run this checkpoint on the CPU backend \
                 (INFR_DEV=cpu).",
                used as f64 / (1u64 << 30) as f64,
                want as f64 / (1u64 << 30) as f64,
                budget as f64 / (1u64 << 30) as f64,
            )));
        }
        let bytes = Self::read_tensor(buf, g.desc(id));
        let f = bytes_to_f32(&bytes, dt).map_err(|e| undecodable(id, dt, e))?;
        let w = Arc::new(self.f32_buf(&f)?);
        self.weight_cache.lock().unwrap().insert(key, w.clone());
        Ok(w)
    }

    /// A device buffer initialized from a raw byte slice.
    fn bytes_buf(&self, data: &[u8]) -> Result<MtlBuffer> {
        let buf = new_shared_buffer(&self.device, data.len().max(1))?;
        // SAFETY: the new buffer holds at least `data.len()` bytes and nothing else refers to it.
        unsafe {
            std::ptr::copy_nonoverlapping(data.as_ptr(), buf.contents() as *mut u8, data.len());
        }
        Ok(buf)
    }

    /// Build (or fetch from cache) a quantized weight in on-device form. A format with a native
    /// kernel (`NATIVE_QUANT_KERNELS`) binds the weight buffer as it is, its raw GGUF blocks: no
    /// host repack, no extra residency, and the weight stream stays at the format's true size.
    /// Every other one goes through the factored form (`dequant_factored`), codes bit-packed to
    /// the narrowest width the format's max code fits. Decode GEMV is bound on the weight byte
    /// stream, so every bit shaved here is throughput.
    pub(super) fn weight_qui(
        &self,
        id: TensorId,
        g: &infr_core::graph::Graph,
        bindings: &Bindings,
    ) -> Result<Arc<QuiWeight>> {
        let buf = metal_buf(bindings.get(id).expect("metal backend: unbound Weight"));
        // Identity of the underlying buffer — see `weight_buf` for why neither the wrapper address
        // nor the MTLBuffer's `contents()` pointer will do. (The native-kernel arm below happens to
        // retain the weight's MTLBuffer in `QuiWeight::codes`, which pins its address for as long
        // as the entry lives; the factored `linear_quik*` arm copies the bytes out and retains
        // nothing, so that arm has the same exposure as `weight_buf`.)
        let key = buf.id();
        if let Some(w) = self.qui_cache.lock().unwrap().get(key) {
            return Ok(w.clone());
        }
        // `kernels.metal.kquant_native` off routes the K-quants that `NATIVE_QUANT_KERNELS` gates
        // on it back through the factored quik path (A/B + escape hatch). Q5_K reuses Q4_K's cheap
        // 6-bit scale extraction; Q2_K is affine (per-16 4-bit scale+min) and Q3_K is signed
        // (per-16 6-bit aux-shuffled scale + hmask high bit) — all decode the raw GGUF block so the
        // narrower stream (2.5 / 3.44 bpw) is what the decode GEMV is bound on, no host repack.
        let kq_native = self.metal().kquant_native;
        let native_kern = native_quant_kernel(g.desc(id).dtype, kq_native);
        if let Some(kern) = native_kern {
            // The kernel never reads scm/dd for native formats; bind tiny dummies.
            let w = Arc::new(QuiWeight {
                codes: buf.raw.clone(),
                scm: self.zeros_buf(1)?,
                dd: self.zeros_buf(1)?,
                kern,
                dshift: 0,
            });
            self.qui_cache.lock().unwrap().insert(key, w.clone());
            return Ok(w);
        }
        let bytes = Self::read_tensor(buf, g.desc(id));
        let dt = g.desc(id).dtype;
        let f =
            infr_gguf::dequant::dequant_factored(dt, &bytes).map_err(|e| undecodable(id, dt, e))?;
        let maxcode = f.codes.iter().copied().max().unwrap_or(0);
        let (kern, codes_bytes): (&'static str, Vec<u8>) = if maxcode < 16 {
            // two codes per byte, low nibble first
            (
                "linear_quik4",
                f.codes
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|p| p[0] | (p[1] << 4))
                    .collect(),
            )
        } else if maxcode < 64 {
            // four codes per three bytes, LSB-first 6-bit stream
            (
                "linear_quik6",
                f.codes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .flat_map(|c| {
                        [
                            c[0] | (c[1] << 6),
                            (c[1] >> 2) | (c[2] << 4),
                            (c[2] >> 4) | (c[3] << 2),
                        ]
                    })
                    .collect(),
            )
        } else {
            ("linear_quik8", f.codes)
        };
        let w = Arc::new(QuiWeight {
            codes: self.bytes_buf(&codes_bytes)?,
            scm: self.bytes_buf(bytemuck::cast_slice(&f.scm))?,
            dd: self.bytes_buf(bytemuck::cast_slice(
                &f.dd.iter().map(|h| h.to_bits()).collect::<Vec<u16>>(),
            ))?,
            kern,
            dshift: f.dblk.trailing_zeros(),
        });
        self.qui_cache.lock().unwrap().insert(key, w.clone());
        Ok(w)
    }

    /// The bytes of `buf` to decode as `desc`'s tensor. An empty tensor's buffer still has the
    /// backend's minimum size: a block format holds nothing in it, and the decode would refuse it
    /// as a partial block. A plain dtype reads it as whole elements, which the write-back of an
    /// empty input copies out again.
    pub(super) fn read_tensor(buf: &crate::MetalBuffer, desc: &TensorDesc) -> Vec<u8> {
        let len = if desc.dtype.dense_bytes(0).is_some() {
            buf.len
        } else {
            Self::tensor_len(buf, desc)
        };
        Self::read_bytes_range(buf, 0, len)
    }

    /// How many bytes of `buf` hold `desc`'s tensor: none for an empty one, whatever the backend's
    /// minimum size made it. What a per-expert stride is divided from.
    pub(super) fn tensor_len(buf: &crate::MetalBuffer, desc: &TensorDesc) -> usize {
        if desc.numel() == 0 { 0 } else { buf.len }
    }

    /// Read `len` bytes at `off` from a buffer's (unified-memory) contents.
    ///
    /// # Panics
    ///
    /// When the range is not inside the buffer.
    pub(super) fn read_bytes_range(buf: &crate::MetalBuffer, off: usize, len: usize) -> Vec<u8> {
        assert!(
            off.checked_add(len).is_some_and(|end| end <= buf.len),
            "bytes {off}+{len} are outside a buffer of {}",
            buf.len
        );
        let mut v = vec![0u8; len];
        // SAFETY: the range is inside the buffer (asserted), and `v` is a new allocation. The
        // executor's caller holds `MetalBackend::access`, so nothing writes the buffer meanwhile.
        unsafe {
            std::ptr::copy_nonoverlapping(
                (buf.raw.contents() as *const u8).add(off),
                v.as_mut_ptr(),
                len,
            );
        }
        v
    }

    /// Dequantize a bound weight to host f32 (small weights: norm/conv/router-adjacent gains).
    pub(super) fn weight_host(
        &self,
        id: TensorId,
        g: &infr_core::graph::Graph,
        bindings: &Bindings,
    ) -> Result<Vec<f32>> {
        let buf = metal_buf(bindings.get(id).expect("metal backend: unbound Weight"));
        let desc = g.desc(id);
        bytes_to_f32(&Self::read_tensor(buf, desc), desc.dtype)
            .map_err(|e| undecodable(id, desc.dtype, e))
    }
}
