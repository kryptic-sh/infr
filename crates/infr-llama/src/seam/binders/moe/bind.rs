//! Binding each weight as the placement decided, and releasing the mapped pages of what was
//! uploaded.

use super::*;

/// What the weight binder keeps of the placement: it is called once per uploaded weight.
pub(super) struct MoeBinder<'a> {
    pub(super) vk: &'a infr_vulkan::VulkanBackend,
    pub(super) g: &'a Gguf,
    pub(super) cfg: &'a Config,
    pub(super) n_paged: usize,
    /// The layers whose banks stay resident in a paged placement.
    pub(super) unpaged: std::collections::BTreeSet<usize>,
    pub(super) dense_plan: DensePlan,
    pub(super) dense_host: Vec<Option<std::sync::Arc<infr_core::hostpager::HostPager>>>,
    pub(super) moe_host: Vec<MoeHost>,
    pub(super) releaser: Option<PageReleaser>,
}

impl MoeBinder<'_> {
    /// Bind one weight: streamed, paged or uploaded, as the placement decided.
    pub(super) fn bind(
        &self,
        name: &str,
        tb: WBytes,
        dt: DType,
        numel: usize,
    ) -> AResult<(Box<dyn Buffer>, DType)> {
        // Raw upload for EVERY dtype — the file's bytes go straight to VRAM (u32-padded) and the
        // kernel reads/dequants the native dtype in-shader. F16 → f16 coopmat GEMM / f16 GEMV;
        // F32 stays native (rmsnorm/qk_norm_rope read f32); bf16 → in-shader expand (bf16 is the
        // top 16 bits of an f32, EXACT; the warp GEMM narrows to f16 for the matrix cores like
        // every other format); quant weights → raw blocks. No host dtype conversion on any path.
        //
        // Paged: register this layer's mmap bytes with the pager and bind a tiny
        // placeholder instead of uploading the full bank — the Vulkan adapter recognizes the
        // placeholder's identity (see `infr_vulkan::pager`'s module doc) and diverts to the
        // paged executor split at execute time. `down_scale`/router/every other tensor of a
        // paged layer is unaffected — only the `_exps` weight banks divert here.
        // Dense layer streaming: bind a tiny placeholder and register the group's ZERO-COPY mmap
        // segments with the dense session instead of uploading (the adapter recognizes the
        // placeholder's identity at execute time and dispatches against the pool arena — see
        // `infr_vulkan::pager`'s dense-session doc). The `tb` byte-length check is the drift
        // guard between this plan's group enumeration and the runner's actual upload grouping
        // (`fuse_*_decision` keeps them aligned; a mismatch here is a bug, caught loudly).
        if let Some((pool, block_id, comps)) = self.dense_plan.get(name) {
            return self.bind_streamed(*pool, *block_id, comps, name, &tb, dt, numel);
        }
        if let Some((l, role, bytes)) = paged_bank_bytes(name, self.n_paged, &self.unpaged, &tb)? {
            return self.bind_paged_expert(l, role, bytes, name, dt, numel);
        }
        self.upload_resident(name, tb, dt, numel)
    }

    /// Register a streamed group with the dense session and bind its placeholder.
    #[expect(
        clippy::too_many_arguments,
        reason = "each argument is a separate fact of the weight group being bound"
    )]
    fn bind_streamed(
        &self,
        pool: usize,
        block_id: u32,
        comps: &[String],
        name: &str,
        tb: &WBytes,
        dt: DType,
        numel: usize,
    ) -> AResult<(Box<dyn Buffer>, DType)> {
        let Self { vk, g, cfg, .. } = *self;
        // The same u32 element cap the resident upload below applies: a streamed group runs
        // the same kernels, and the float ones index their weight in u32 elements.
        check_bda_element_cap(name, "tensor", numel)?;
        if let Some((in_f, out_f)) = dense_weight_dims(g, cfg, name, numel) {
            check_bda_dense_chunk_cap(name, dt, in_f, out_f, &vk.cfg().kernels.vulkan)?;
        }
        // With a host tier under this pool, the group's bytes are read from the model file on
        // demand instead of faulted in through the mmap. `file_ranges` is `None` for bytes the
        // loader REWROTE and for a tensor `infr-gguf` built at load, neither of which is on
        // disk — those keep their in-memory source even when a tier exists. Neither is a
        // normal path here: the eligibility filter excludes rewritten groups, and the groups
        // are the projection weights, which are never built.
        let host = self.dense_host.get(pool).and_then(|h| h.as_ref());
        let (bytes, plan_bytes) = match (host, tb.file_ranges()) {
            (Some(h), Some(ranges)) => {
                let total: usize = ranges.iter().map(|(_, l)| l).sum();
                h.register(infr_core::blockio::BlockDesc {
                    id: block_id,
                    extents: ranges
                        .iter()
                        .map(|&(offset, len)| infr_core::blockio::BlockExtent { offset, len })
                        .collect(),
                })
                .map_err(|e| anyhow!("{e}"))?;
                (infr_vulkan::pager::DenseBytes::Host, total)
            }
            _ => {
                let segments: Vec<std::sync::Arc<dyn AsRef<[u8]> + Send + Sync>> = comps
                    .iter()
                    .map(|c| {
                        Ok(
                            std::sync::Arc::new(g.tensor_bytes_arc(c).map_err(|e| anyhow!("{e}"))?)
                                as std::sync::Arc<dyn AsRef<[u8]> + Send + Sync>,
                        )
                    })
                    .collect::<AResult<_>>()?;
                let total = segments.iter().map(|s| s.as_ref().as_ref().len()).sum();
                (infr_vulkan::pager::DenseBytes::Mmap(segments), total)
            }
        };
        if plan_bytes != tb.len() {
            return Err(anyhow!(
                "dense streaming plan out of sync with the upload order for {name}: plan \
                 bytes {plan_bytes} != uploaded bytes {}",
                tb.len()
            ));
        }
        let placeholder = vk
            .alloc_uninit(4, BufferUsage::Weights)
            .map_err(|e| anyhow!("{e}"))?;
        let buf_id = infr_vulkan::pager::buffer_identity(placeholder.as_ref());
        vk.register_dense_stream(
            pool,
            buf_id,
            infr_vulkan::pager::DenseSource { bytes, block_id },
        )
        .map_err(|e| anyhow!("{e}"))?;
        Ok((placeholder, dt))
    }

    /// Register one paged expert bank with the MoE session and bind its placeholder.
    fn bind_paged_expert(
        &self,
        l: usize,
        role: infr_vulkan::pager::Role,
        bytes: &TensorBytes,
        name: &str,
        dt: DType,
        numel: usize,
    ) -> AResult<(Box<dyn Buffer>, DType)> {
        let Self { vk, cfg, .. } = *self;
        let n_expert = cfg
            .moe
            .as_ref()
            .expect("a paged tensor implies an MoE config")
            .n_expert
            .max(1);
        // The ADDRESSING UNIT of a stacked bank is ONE per-expert slice, not the whole
        // bank (the arena kernels index `arena + expert * stride`), so the whole-bank
        // element count may legitimately exceed 2^32 while each slice must not.
        check_bda_element_cap(name, "per-expert slice", numel / n_expert)?;
        let stride_bytes = bytes.len() / n_expert;
        let placeholder = vk
            .alloc_uninit(4, BufferUsage::Weights)
            .map_err(|e| anyhow!("{e}"))?;
        let buf_id = infr_vulkan::pager::buffer_identity(placeholder.as_ref());
        let layer_base = (l * n_expert) as u32;
        // With a host tier under this pool, register the bank's experts INDIVIDUALLY — one
        // block per expert, at its own file offset within the bank, under the same global
        // id the arena uses. That is what lets a routed miss read one expert instead of
        // faulting in the whole bank through the mapping.
        let host = self
            .moe_host
            .iter()
            .find(|&&(r, sb, _)| r == role && sb == stride_bytes)
            .and_then(|(_, _, h)| h.as_ref());
        let source_bytes =
            match host {
                Some(h) => {
                    let (base, len) = bytes.file_range().ok_or_else(|| {
                        anyhow!("MoE host tier: {name} was built at load and is in no file")
                    })?;
                    if len != stride_bytes * n_expert {
                        return Err(anyhow!(
                            "MoE host tier: {name}'s file range is {len} bytes, but the pool \
                             expects {n_expert} x {stride_bytes}"
                        ));
                    }
                    for e in 0..n_expert {
                        h.register(infr_core::blockio::BlockDesc {
                            id: layer_base + e as u32,
                            extents: vec![infr_core::blockio::BlockExtent {
                                offset: base + (e * stride_bytes) as u64,
                                len: stride_bytes,
                            }],
                        })
                        .map_err(|e| anyhow!("{e}"))?;
                    }
                    infr_vulkan::pager::ExpertBytes::Host
                }
                None => infr_vulkan::pager::ExpertBytes::Mmap(std::sync::Arc::new(bytes.clone())
                    as std::sync::Arc<dyn AsRef<[u8]> + Send + Sync>),
            };
        let source = infr_vulkan::pager::ExpertSource {
            bytes: source_bytes,
            stride_bytes,
            layer_base,
        };
        vk.register_paged_expert(role, buf_id, source, n_expert)
            .map_err(|e| anyhow!("{e}"))?;
        // Retain the layer's identities in the order they were registered, with the bytes
        // a resident promotion of this role takes, so the safe-point policy can ask for the
        // next un-promoted layer without scanning the tensor set.
        vk.note_paged_layer(l, buf_id, stride_bytes as u64 * n_expert as u64);
        Ok((placeholder, dt))
    }

    /// Upload an ordinary weight into its own buffer.
    fn upload_resident(
        &self,
        name: &str,
        tb: WBytes,
        dt: DType,
        numel: usize,
    ) -> AResult<(Box<dyn Buffer>, DType)> {
        let Self { vk, g, cfg, .. } = *self;
        // Ordinary (non-paged, non-streamed) weight. A RESIDENT stacked expert bank addresses ONE
        // per-expert slice at a time (the arena kernels index `arena + expert * stride`), exactly
        // like the paged path above — so its whole-bank element count may legitimately exceed 2^32
        // while each per-expert slice must not: weights are u64 BDA-addressed, so the slice is the
        // unit the cap is on. Every non-expert weight is one whole-tensor addressing unit.
        if moe_role_of(name).is_some() {
            let n_expert = cfg
                .moe
                .as_ref()
                .expect("an expert-bank tensor implies an MoE config")
                .n_expert
                .max(1);
            check_bda_element_cap(name, "per-expert slice", numel / n_expert)?;
        } else if chunk_covered_dense_tensor(name) {
            // lm_head / embedding tables (issue #77): read ONLY by chunk-covered dispatches (the
            // output projection's decode GEMV + Op::EmbedGather), which split a >= 2^32-element
            // tensor into output-row chunks at DISPATCH, so the whole-tensor element cap no longer
            // applies. `bda_weight_alloc`'s 4 GiB BYTE cap still bounds the single contiguous
            // allocation (this over-cap table must fit — a quantized 256k-vocab lm_head), and a
            // multi-row lm_head GEMM (MTP verify / all-position logits) is still caught loudly at
            // dispatch (the adapter's tiled-GEMM breach guard). Every OTHER dense tensor below
            // keeps the loud whole-tensor element cap.
            if let Some((in_f, out_f)) = dense_weight_dims(g, cfg, name, numel) {
                check_bda_dense_chunk_cap(name, dt, in_f, out_f, &vk.cfg().kernels.vulkan)?;
            }
        } else {
            check_bda_element_cap(name, "tensor", numel)?;
            if let Some((in_f, out_f)) = dense_weight_dims(g, cfg, name, numel) {
                check_bda_dense_chunk_cap(name, dt, in_f, out_f, &vk.cfg().kernels.vulkan)?;
            }
        }
        if let WBytes::Mmap(ref tb_mmap) = tb
            && let Some(buf) = vk
                .import_weight(std::sync::Arc::new(tb_mmap.clone()))
                .map_err(|e| anyhow!("{e}"))?
        {
            return Ok((buf, dt));
        }
        let bytes = tb.materialize();
        let padded = infr_vulkan::linear::pad_to_u32_align(&bytes);
        // alloc_uninit: the `upload` right below writes the buffer's FULL extent (it is sized to
        // exactly `padded.len()`), so the calloc contract's zero-fill is dead work — and an
        // expensive kind: on the device-local path it costs a `vkCmdFillBuffer` over the whole
        // model plus a submit + `queue_wait_idle` PER TENSOR, doubling the load's stall count.
        let buf = vk
            .alloc_uninit(padded.len(), BufferUsage::Weights)
            .map_err(|e| anyhow!("{e}"))?;
        vk.upload(buf.as_ref(), &padded)
            .map_err(|e| anyhow!("{e}"))?;
        drop(padded);
        drop(bytes);
        if let Some(r) = &self.releaser {
            r.release(name, tb);
        }
        Ok((buf, dt))
    }
}

/// Hands the mapped pages of weights that now live in VRAM back to the OS file cache
/// (`paging.release_uploaded`), on a thread of its own so the trim stays off the load's critical
/// path. Measured on Windows (2026-11-16): about 0.3 s for the 3.46 GB LFM3-1.7B F16 file
/// inline, against an 8 s load. Dropping it closes the queue and joins the thread, which by then
/// (the binder lives for the whole first generation) has long finished.
///
/// Only the resident upload path sends weights here: a paged or streamed weight is read through
/// the mapping again on every miss, so its pages are the pager's to keep. `Owned` bytes have
/// nothing to release: they are a load-time rewrite with no mapped form, and the source pages that
/// rewrite read are not tracked. A host reader that touches a released weight later (a CPU leg on
/// the same model, the host embedding gather) faults it back in once and keeps it until a later
/// binder for the same model uploads, and so releases, that weight again.
pub(super) struct PageReleaser {
    tx: Option<std::sync::mpsc::Sender<(String, Vec<TensorBytes>)>>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl PageReleaser {
    /// Start the release thread; if the OS refuses one, releases happen inline on the caller.
    pub(super) fn new() -> Self {
        let (tx, rx) = std::sync::mpsc::channel::<(String, Vec<TensorBytes>)>();
        match std::thread::Builder::new()
            .name("infr-release-mapped".into())
            .spawn(move || {
                for (name, views) in rx {
                    release_mapped_pages(&name, &views);
                }
            }) {
            Ok(thread) => Self {
                tx: Some(tx),
                thread: Some(thread),
            },
            Err(e) => {
                tracing::debug!("no thread for releasing mapped pages, releasing inline: {e}");
                Self {
                    tx: None,
                    thread: None,
                }
            }
        }
    }

    /// Queue `tb`'s mapped views for release (or release them now, without a thread).
    fn release(&self, name: &str, tb: WBytes) {
        let views = match tb {
            WBytes::Mmap(t) => vec![t],
            WBytes::Concat(parts) => parts,
            WBytes::Owned(_) => return,
        };
        match &self.tx {
            // A send fails only once the thread is gone, which takes a panic in it; the views come
            // back in the error and are released here instead.
            Some(tx) => {
                if let Err(std::sync::mpsc::SendError((name, views))) =
                    tx.send((name.to_owned(), views))
                {
                    release_mapped_pages(&name, &views);
                }
            }
            None => release_mapped_pages(name, &views),
        }
    }
}

impl Drop for PageReleaser {
    fn drop(&mut self) {
        drop(self.tx.take());
        if let Some(t) = self.thread.take()
            && t.join().is_err()
        {
            tracing::warn!("the mapped-page release thread panicked");
        }
    }
}

/// Release one weight's mapped views (see [`PageReleaser`]). A release that fails costs host
/// memory, never correctness, so it is logged rather than failing the load; an unsupported
/// platform is logged once per weight at debug level.
fn release_mapped_pages(name: &str, views: &[TensorBytes]) {
    for v in views {
        match v.release_resident() {
            Ok(()) => {}
            Err(e) if e.kind() == std::io::ErrorKind::Unsupported => {
                tracing::debug!("{name}: mapped pages kept resident: {e}");
                return;
            }
            Err(e) => {
                tracing::warn!("{name}: releasing its mapped pages after the upload failed: {e}");
                return;
            }
        }
    }
}

/// Resolve `(layer, role, mapped_bytes)` for a paged expert bank, returning `None` when `name`
/// stays resident and refusing any non-`WBytes::Mmap` bank before it can fall through to a
/// whole-bank resident upload past the pager's VRAM budget.
pub(super) fn paged_bank_bytes<'a>(
    name: &str,
    n_paged: usize,
    unpaged: &std::collections::BTreeSet<usize>,
    tb: &'a WBytes,
) -> AResult<Option<(usize, infr_vulkan::pager::Role, &'a TensorBytes)>> {
    let Some((l, role)) = paged_bank(name, n_paged, unpaged) else {
        return Ok(None);
    };
    let WBytes::Mmap(bytes) = tb else {
        let kind = match tb {
            WBytes::Owned(_) => "owned",
            WBytes::Concat(_) => "concat",
            WBytes::Mmap(_) => unreachable!(),
        };
        return Err(anyhow!(
            "{name}: a paged expert bank needs its mapped bytes (got {kind}, {} bytes)",
            tb.len()
        ));
    };
    Ok(Some((l, role, bytes)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use infr_testkit::gguf::{Fill, SyntheticModel, TempGguf, TensorSpec};
    use std::collections::BTreeSet;

    #[test]
    fn a_paged_expert_bank_without_mmap_bytes_is_refused() {
        let bank = |name: &str| TensorSpec::new(name, vec![64, 4], Fill::Quant(DType::Q8_0));
        let fixture = TempGguf::write(
            "moe-binder-mmap-guard",
            &SyntheticModel {
                meta: vec![],
                tensors: vec![
                    bank("blk.0.ffn_gate_exps.weight"),
                    bank("blk.0.ffn_up_exps.weight"),
                    bank("blk.0.ffn_down_exps.weight"),
                    bank("blk.1.ffn_gate_up_exps.weight"),
                ],
            },
        );
        let g = Gguf::open(fixture.path()).expect("open fixture");
        let gate_tb = g
            .tensor_bytes_arc("blk.0.ffn_gate_exps.weight")
            .expect("mapped gate_exps");
        let up_tb = g
            .tensor_bytes_arc("blk.0.ffn_up_exps.weight")
            .expect("mapped up_exps");
        let unpaged = BTreeSet::from([1usize]);

        for (name, tb) in [
            ("blk.0.ffn_gate_exps.weight", WBytes::Owned(vec![0u8; 64])),
            ("blk.0.ffn_up_exps.weight", WBytes::Owned(vec![0u8; 64])),
            ("blk.0.ffn_down_exps.weight", WBytes::Owned(vec![0u8; 64])),
            (
                "blk.0.ffn_gate_exps.weight",
                WBytes::Concat(vec![gate_tb.clone(), up_tb]),
            ),
        ] {
            let err = paged_bank_bytes(name, 2, &unpaged, &tb)
                .err()
                .unwrap_or_else(|| panic!("{name}: expected non-mmap paged bank to be refused"));
            let msg = err.to_string();
            assert!(
                msg.contains(name) && msg.contains("needs its mapped bytes"),
                "{msg}"
            );
        }

        let (layer, role, _) = paged_bank_bytes(
            "blk.0.ffn_gate_exps.weight",
            2,
            &unpaged,
            &WBytes::Mmap(gate_tb),
        )
        .expect("mapped paged bank succeeds")
        .expect("layer 0 is paged");
        assert_eq!(layer, 0);
        assert_eq!(role, infr_vulkan::pager::Role::Gate);

        // Resident layers (`unpaged` or `>= n_paged`) and non-bank tensors stay resident.
        for name in [
            "blk.1.ffn_gate_up_exps.weight",
            "blk.2.ffn_down_exps.weight",
            "blk.0.ffn_gate_inp.weight",
        ] {
            assert!(
                paged_bank_bytes(name, 2, &unpaged, &WBytes::Owned(vec![0u8; 64]))
                    .expect("non-paged tensor does not error")
                    .is_none(),
                "{name} should stay resident"
            );
        }
    }
}
