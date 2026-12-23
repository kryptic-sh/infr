//! Encoding kernel dispatches into command buffers, committing them and waiting for them.

use super::*;

/// Wait for a committed command buffer, then fail if Metal finished it in the error state.
/// `waitUntilCompleted` returns for a failed buffer as it does for a good one, so without this
/// check a faulted GPU run hands back whatever the buffer happened to leave in memory.
pub(super) fn wait_checked(cb: &CommandBufferRef) -> Result<()> {
    cb.wait_until_completed();
    if cb.status() != MTLCommandBufferStatus::Error {
        return Ok(());
    }
    use objc::runtime::Object;
    use objc::{msg_send, sel, sel_impl};
    // SAFETY: `error` and `localizedDescription` are plain getters on a finished buffer; both
    // results are checked for null before use, and `UTF8String` is copied out before the
    // autorelease pool the callers hold can drain.
    let why = unsafe {
        let err: *mut Object = msg_send![cb, error];
        if err.is_null() {
            "no error object".to_string()
        } else {
            let desc: *mut Object = msg_send![err, localizedDescription];
            let utf8: *const std::os::raw::c_char = if desc.is_null() {
                std::ptr::null()
            } else {
                msg_send![desc, UTF8String]
            };
            if utf8.is_null() {
                "no description".to_string()
            } else {
                std::ffi::CStr::from_ptr(utf8)
                    .to_string_lossy()
                    .into_owned()
            }
        }
    };
    Err(Error::Backend(format!(
        "metal: command buffer failed: {why}"
    )))
}

impl MetalBackend {
    /// Encode one kernel dispatch and block until it completes (correctness-first: every op is its
    /// own command buffer, so ops run strictly in graph order with no manual barriers). `data_bufs`
    /// bind to buffer indices `0..k`; `params` (packed scalars) binds at index `k`.
    pub(super) fn dispatch(
        &self,
        pso: &Pso,
        data_bufs: &[&MtlBuffer],
        params: &[u8],
        threads: usize,
    ) -> Result<()> {
        if threads == 0 {
            return Ok(());
        }
        objc::rc::autoreleasepool(|| {
            let cb = self.queue.new_command_buffer();
            let enc = cb.new_compute_command_encoder();
            self.note_dispatch(pso, DispatchVia::Encode);
            enc.set_compute_pipeline_state(pso);
            for (i, b) in data_bufs.iter().enumerate() {
                enc.set_buffer(i as u64, Some(b), 0);
            }
            if !params.is_empty() {
                enc.set_bytes(
                    data_bufs.len() as u64,
                    params.len() as u64,
                    params.as_ptr() as *const c_void,
                );
            }
            let tg = (pso.max_total_threads_per_threadgroup() as usize).min(threads.max(1)) as u64;
            enc.dispatch_threads(MTLSize::new(threads as u64, 1, 1), MTLSize::new(tg, 1, 1));
            enc.end_encoding();
            let t0 = self.profiling_enabled().then(std::time::Instant::now);
            cb.commit();
            let waited = wait_checked(cb);
            if let Some(t0) = t0 {
                // Wall time of one op's commit + GPU schedule + wait barrier.
                self.prof.lock().unwrap().add_dispatch(t0.elapsed());
            }
            waited
        })
    }

    /// Encode one kernel into the batch's shared command buffer (lazily opened) WITHOUT committing.
    /// Metal's automatic hazard tracking inserts the needed barriers between kernels that touch the
    /// same buffers, so the batch runs in graph order inside a single CPU↔GPU round-trip.
    pub(super) fn encode(
        &self,
        r: &mut Resident,
        pso: &Pso,
        bufs: &[&MtlBuffer],
        params: &[u8],
        threads: usize,
    ) {
        // Auto threadgroup: as wide as the pipeline allows (good for the big elementwise grids).
        self.encode_tg(r, pso, bufs, params, threads, 0);
    }

    /// `encode` with a write mask — see `encode_tg_w`.
    pub(super) fn encode_w(
        &self,
        r: &mut Resident,
        pso: &Pso,
        bufs: &[&MtlBuffer],
        wmask: u32,
        params: &[u8],
        threads: usize,
    ) {
        self.encode_tg_w(r, pso, bufs, wmask, params, threads, 0);
    }

    /// As `encode`, but with an explicit threadgroup width (`tg`; 0 = auto). The simdgroup-GEMV
    /// kernels pass 32 (one simdgroup per threadgroup) so a matvec launches `out_f` threadgroups
    /// instead of a handful of wide ones — far more threadgroups for the GPU's cores to interleave,
    /// which hides the memory latency the tiny per-output dot would otherwise stall on.
    pub(super) fn encode_tg(
        &self,
        r: &mut Resident,
        pso: &Pso,
        bufs: &[&MtlBuffer],
        params: &[u8],
        threads: usize,
        tg: usize,
    ) {
        // No write annotation: recorded as writes-everything, so replay serializes around it.
        self.encode_tg_w(r, pso, bufs, u32::MAX, params, threads, tg);
    }

    /// `encode_tg` with an explicit WRITE mask (bit i = `bufs[i]` is written by the dispatch).
    /// The mask only matters on the decode replay tape, where it drives exact barrier placement
    /// under the concurrent encoder — un-annotated dispatches replay serialized.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per part of the encoded dispatch"
    )]
    pub(super) fn encode_tg_w(
        &self,
        r: &mut Resident,
        pso: &Pso,
        bufs: &[&MtlBuffer],
        wmask: u32,
        params: &[u8],
        threads: usize,
        tg: usize,
    ) {
        let with_offs: Vec<(&MtlBuffer, u64)> = bufs.iter().map(|b| (*b, 0)).collect();
        self.encode_tg_off(r, pso, &with_offs, wmask, params, threads, tg);
    }

    /// As `encode_tg_w`, but each buffer binds at a byte offset — the fused-QKV Linear slices
    /// bind the shared concatenated weight at each projection's row offset (`Op::Linear.w_off`).
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per part of the encoded dispatch"
    )]
    pub(super) fn encode_tg_off(
        &self,
        r: &mut Resident,
        pso: &Pso,
        bufs: &[(&MtlBuffer, u64)],
        wmask: u32,
        params: &[u8],
        threads: usize,
        tg: usize,
    ) {
        if threads == 0 {
            return;
        }
        if r.enc.is_none() {
            if r.cb.is_none() {
                r.cb = Some(self.queue.new_command_buffer().to_owned());
            }
            let cb = r.cb.as_ref().expect("opened just above");
            // Counter profiling: every encoder carries a stage-boundary timestamp pair, so each
            // op's GPU time is measured IN CONTEXT (the batch still commits once). The walk ends
            // the encoder between ops; everything an op encodes lands in its encoder(s).
            r.enc = Some(if let Some(set) = self.active_counter_set() {
                const CSB_CAPACITY: u64 = 4096;
                if r.csb.is_none() {
                    let d = metal::CounterSampleBufferDescriptor::new();
                    d.set_counter_set(set);
                    d.set_sample_count(CSB_CAPACITY);
                    d.set_storage_mode(metal::MTLStorageMode::Shared);
                    r.csb = self
                        .device
                        .new_counter_sample_buffer_with_descriptor(&d)
                        .ok();
                }
                match r.csb.as_ref() {
                    Some(csb) if r.csb_idx + 2 <= CSB_CAPACITY => {
                        let desc = metal::ComputePassDescriptor::new();
                        let att = desc
                            .sample_buffer_attachments()
                            .object_at(0)
                            .expect("a pass descriptor has a fixed array of attachments");
                        att.set_sample_buffer(csb);
                        att.set_start_of_encoder_sample_index(r.csb_idx);
                        att.set_end_of_encoder_sample_index(r.csb_idx + 1);
                        r.op_samples.push((r.cur_op, r.csb_idx));
                        r.csb_idx += 2;
                        cb.compute_command_encoder_with_descriptor(desc).to_owned()
                    }
                    _ => cb.new_compute_command_encoder().to_owned(),
                }
            } else {
                cb.new_compute_command_encoder().to_owned()
            });
        }
        let enc = r.enc.as_ref().expect("opened just above");
        self.note_dispatch(pso, DispatchVia::Encode);
        enc.set_compute_pipeline_state(pso);
        for (i, (b, off)) in bufs.iter().enumerate() {
            enc.set_buffer(i as u64, Some(b), *off);
        }
        if !params.is_empty() {
            enc.set_bytes(
                bufs.len() as u64,
                params.len() as u64,
                params.as_ptr() as *const c_void,
            );
        }
        let cap = pso.max_total_threads_per_threadgroup() as usize;
        let tgw = if tg == 0 { cap } else { tg.min(cap) }.min(threads.max(1)) as u64;
        enc.dispatch_threads(MTLSize::new(threads as u64, 1, 1), MTLSize::new(tgw, 1, 1));
        if let Some(tape) = r.tape.as_mut() {
            tape.push(TapeEntry {
                pso: pso.clone(),
                bufs: bufs.iter().map(|(b, _)| (*b).clone()).collect(),
                offs: bufs.iter().map(|(_, off)| *off).collect(),
                wmask,
                params: params.to_vec(),
                threads,
                tg,
            });
        }
    }

    /// Close the open batch: end encoding, commit, and wait. A no-op if nothing is buffered.
    pub(super) fn flush(&self, r: &mut Resident) -> Result<()> {
        if let Some(enc) = r.enc.take() {
            enc.end_encoding();
        }
        if let Some(cb) = r.cb.take() {
            let t0 = self.profiling_enabled().then(std::time::Instant::now);
            cb.commit();
            // A failed buffer is reported after the counter state below is reset, so the next
            // batch does not resolve this one's samples; its samples are not read, as the
            // buffer's timestamps are not trustworthy.
            let waited = wait_checked(&cb);
            if let Some(t0) = t0 {
                self.prof.lock().unwrap().add_dispatch(t0.elapsed());
            }
            // Counter mode: the batch is done — resolve this batch's stage-boundary timestamp
            // pairs and attribute per op. The samples are GPU-clock ticks, not wall time:
            // calibrate ticks→ns by bracketing the wait with two CPU/GPU timestamp
            // correlations (sampleTimestamps) and using their ratio.
            if r.csb_idx > 0 {
                if let Some(csb) = r.csb.as_ref().filter(|_| waited.is_ok()) {
                    let (mut cpu1, mut gpu1) = (0u64, 0u64);
                    self.device.sample_timestamps(&mut cpu1, &mut gpu1);
                    let ns_per_tick = {
                        // one correlation before this resolve and the one cached from init
                        let (c0, g0) = self.ts_base;
                        if gpu1 > g0 && cpu1 > c0 {
                            (cpu1 - c0) as f64 / (gpu1 - g0) as f64
                        } else {
                            1.0
                        }
                    };
                    let ts = Self::resolve_counters(csb, r.csb_idx);
                    if self.cfg.prof.metal_debug {
                        tracing::info!(
                            "ns_per_tick={ns_per_tick:.4} first samples: {:?}",
                            &ts[..8.min(ts.len())]
                        );
                    }
                    let mut pr = self.prof.lock().unwrap();
                    for &(name, i) in &r.op_samples {
                        if i as usize + 1 >= ts.len() {
                            break;
                        }
                        let (a, b) = (ts[i as usize], ts[i as usize + 1]);
                        if b > a && a != u64::MAX && b != u64::MAX {
                            let ns = ((b - a) as f64 * ns_per_tick) as u64;
                            pr.add_op_gpu(name, std::time::Duration::from_nanos(ns));
                        }
                    }
                }
                r.csb_idx = 0;
                r.op_samples.clear();
            }
            return waited;
        }
        Ok(())
    }

    /// Resolve a counter-sample range to raw u64 timestamps. metal-rs 0.33's
    /// `resolve_counter_range` computes its copy size from an EMPTY vec (0 bytes) and then
    /// `set_len`s over uninitialized memory — this reads the returned NSData directly.
    fn resolve_counters(csb: &metal::CounterSampleBufferRef, len: u64) -> Vec<u64> {
        use objc::{msg_send, sel, sel_impl};
        // SAFETY: `resolveCounterRange:` takes an `NSRange` and returns nil or an `NSData`,
        // whose `bytes` are valid for `length`; the copy is bounded by it and by `out`. The
        // caller passes no more than the sample buffer holds.
        unsafe {
            let range = metal::NSRange {
                location: 0,
                length: len,
            };
            let data: *mut objc::runtime::Object = msg_send![csb, resolveCounterRange: range];
            if data.is_null() {
                return Vec::new();
            }
            let bytes: *const u8 = msg_send![data, bytes];
            let nbytes: usize = msg_send![data, length];
            let n = (nbytes / 8).min(len as usize);
            if n == 0 || bytes.is_null() {
                return Vec::new();
            }
            let mut out = vec![0u64; n];
            std::ptr::copy_nonoverlapping(bytes, out.as_mut_ptr() as *mut u8, n * 8);
            out
        }
    }

    /// Single-row matmul on the GPU: `out[out_f] = x[in_f] · Wᵀ`, W row-major [out_f, in_f] f32.
    pub(super) fn gpu_matvec(
        &self,
        x: &[f32],
        w: &[f32],
        in_f: usize,
        out_f: usize,
    ) -> Result<Vec<f32>> {
        let bx = self.f32_buf(x)?;
        let bw = self.f32_buf(w)?;
        let bd = self.zeros_buf(out_f)?;
        let pso = self.pipelines.get("linear_f32")?;
        let mut p = 1u32.to_ne_bytes().to_vec(); // m = 1
        p.extend_from_slice(&(in_f as u32).to_ne_bytes());
        p.extend_from_slice(&(out_f as u32).to_ne_bytes());
        self.dispatch(&pso, &[&bx, &bw, &bd], &p, out_f * 32)?; // 32 lanes/output — see linear_f32
        Ok(Self::read_f32(&bd, out_f))
    }
}
