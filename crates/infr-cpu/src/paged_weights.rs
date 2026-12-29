//! How this backend binds mapped and paged weights, and holds them resident for an op.

use super::*;

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl CpuBackend {
    /// Wrap a zero-copy GGUF mmap view as a read-only weight buffer (no allocation, no `memcpy`).
    pub fn map_weight(&self, bytes: TensorBytes) -> Box<dyn Buffer> {
        Box::new(CpuBuffer::mapped_buf(bytes))
    }

    /// Wrap a registered paged weight (see [`paged::PagedWeights`]) as a read-only weight buffer.
    /// Nothing is read here: the bytes arrive on the first pin.
    pub fn paged_weight(
        &self,
        store: Arc<paged::PagedWeights>,
        id: paged::PagedId,
        nbytes: usize,
    ) -> Box<dyn Buffer> {
        self.paged_weights
            .store(true, std::sync::atomic::Ordering::Release);
        Box::new(CpuBuffer {
            uid: next_buffer_uid(),
            store: CpuStore::Paged { store, id, nbytes },
        })
    }

    /// Wrap an expert bank registered per expert (see [`paged::PagedWeights::register_experts`])
    /// as a read-only weight buffer. Nothing is read here: `Op::MoeFfn` pins the experts it routes
    /// to.
    pub fn paged_experts_weight(
        &self,
        store: Arc<paged::PagedWeights>,
        bank: paged::PagedExperts,
        nbytes: usize,
    ) -> Box<dyn Buffer> {
        self.paged_weights
            .store(true, std::sync::atomic::Ordering::Release);
        Box::new(CpuBuffer {
            uid: next_buffer_uid(),
            store: CpuStore::PagedExperts {
                store,
                bank,
                nbytes,
            },
        })
    }

    /// Whether any weight buffer built for this backend reads through the host pager.
    pub(crate) fn has_paged_weights(&self) -> bool {
        self.paged_weights
            .load(std::sync::atomic::Ordering::Acquire)
    }

    /// Pin every paged weight `op` READS, returning guards that keep them resident until dropped.
    ///
    /// Driven by [`Op::io`], the same exhaustive enumeration the multi-device pipeline executor
    /// uses — so a new `Op` variant cannot forget to declare its reads here without also failing
    /// that. A weight an op reads without listing panics at `CpuBuffer::read` rather than silently
    /// reading an evicted slot.
    ///
    /// An expert bank paged per expert is skipped for `Op::MoeFfn`, which pins its routed experts
    /// itself ([`Self::moe_banks`]) — which ones is not known until its router has run. Any other op
    /// naming one is refused: nothing else reads a bank, and reading all of it would defeat the
    /// point of paging it by expert.
    pub(crate) fn pin_op_weights<'b>(
        &self,
        op: &Op,
        g: &Graph,
        bindings: &'b Bindings<'b>,
    ) -> Result<Vec<infr_core::hostpager::Pin<'b>>> {
        // Every paged buffer comes from `paged_weight` / `paged_experts_weight`; when neither
        // has run, no operand can be paged, so skip the timing, `op.io()` and binding lookups.
        if !self.has_paged_weights() {
            return Ok(Vec::new());
        }
        let mut pins = Vec::new();
        let t0 = std::time::Instant::now();
        let mut waited_on: Option<&paged::PagedWeights> = None;
        for id in op.io().0 {
            let Some(buf) = bindings.get(id) else {
                continue;
            };
            // Not every bound operand is a `CpuBuffer` in every test harness; a non-CPU buffer
            // cannot be paged, so it is simply not ours to pin.
            let Some(cb) = buf.as_any().downcast_ref::<CpuBuffer>() else {
                continue;
            };
            match &cb.store {
                CpuStore::Paged { store, id, .. } => {
                    pins.push(store.pin_as(*id, paged::whole_insert(g.weight_reuse))?);
                    waited_on = Some(store);
                }
                CpuStore::PagedExperts { .. } if matches!(op, Op::MoeFfn { .. }) => {}
                CpuStore::PagedExperts { .. } => {
                    return Err(infr_core::error::Error::backend(format!(
                        "cpu backend: {} reads an expert bank paged per expert, which only \
                         Op::MoeFfn can read",
                        infr_core::prof::op_label(op, g)
                    )));
                }
                CpuStore::Owned(_) | CpuStore::Mapped(_) => {}
                #[cfg(test)]
                CpuStore::Unaligned { .. } => {}
            }
        }
        if let Some(store) = waited_on {
            store.note_wait(t0.elapsed());
        }
        Ok(pins)
    }

    /// The expert banks of one `Op::MoeFfn`, ready to read for the experts in `routed`.
    ///
    /// A bank paged per expert gets exactly those experts pinned, and nothing else read; any other
    /// bank is read whole. The pins of every bank go out in one wave on
    /// [`infr_core::blockio::IO_FANOUT`] threads of their own, so a decode step's misses — a few
    /// experts in each of three banks — are read concurrently rather than one after another. Not
    /// on the compute pool: a run held to one compute thread (`-t 1`) would otherwise read one
    /// expert at a time. More lanes than that would only queue on the file's handles.
    ///
    /// Which end of the recency order they go to is [`paged::expert_insert`]'s call: the most
    /// recent for a decode step, the cold end for a chunk that sweeps most of every bank.
    pub(crate) fn moe_banks<'b>(
        &self,
        bufs: &[&'b CpuBuffer],
        n_expert: usize,
        routed: &[usize],
        reuse: infr_core::graph::WeightReuse,
    ) -> Result<Vec<Bank<'b>>> {
        let mut jobs: Vec<(usize, usize)> = Vec::new();
        let mut store: Option<&'b paged::PagedWeights> = None;
        for (i, b) in bufs.iter().enumerate() {
            if let CpuStore::PagedExperts { store: s, bank, .. } = &b.store {
                if bank.n_expert() != n_expert {
                    return Err(infr_core::error::Error::backend(format!(
                        "cpu Op::MoeFfn: a bank registered with {} experts is routed over {n_expert}",
                        bank.n_expert()
                    )));
                }
                jobs.extend(routed.iter().map(|&e| (i, e)));
                store = Some(s);
            }
        }
        let mut pinned: Vec<Vec<Option<infr_core::hostpager::Pin<'b>>>> = bufs
            .iter()
            .map(|b| match b.store {
                CpuStore::PagedExperts { .. } => (0..n_expert).map(|_| None).collect(),
                _ => Vec::new(),
            })
            .collect();
        if let Some(store) = store {
            let t0 = std::time::Instant::now();
            let insert = paged::expert_insert(routed.len(), n_expert, reuse);
            let lanes = infr_core::blockio::IO_FANOUT.min(jobs.len());
            let jobs = &jobs;
            let pin_lane = &|lane: usize| {
                jobs.iter()
                    .skip(lane)
                    .step_by(lanes)
                    .map(|&(i, e)| {
                        let CpuStore::PagedExperts { store, bank, .. } = &bufs[i].store else {
                            unreachable!("only per-expert banks were queued");
                        };
                        (i, e, store.pin_expert(*bank, e, insert))
                    })
                    .collect::<Vec<_>>()
            };
            // The calling thread takes lane 0, so a single-lane wave spawns nothing.
            let got = std::thread::scope(|s| {
                let others: Vec<_> = (1..lanes)
                    .map(|lane| s.spawn(move || pin_lane(lane)))
                    .collect();
                let mut got = pin_lane(0);
                for h in others {
                    // The lane's own panic, not a generic one: it names what failed.
                    got.extend(h.join().unwrap_or_else(|p| std::panic::resume_unwind(p)));
                }
                got
            });
            store.note_wait(t0.elapsed());
            for (i, e, pin) in got {
                pinned[i][e] = Some(pin?);
            }
        }
        Ok(bufs
            .iter()
            .zip(pinned)
            .map(|(b, pins)| match b.store {
                CpuStore::PagedExperts { .. } => Bank::Experts(pins),
                _ => {
                    let bytes = b.read();
                    let stride = bytes.len() / n_expert;
                    #[cfg(test)]
                    let stride = if self
                        .double_whole_bank_stride
                        .load(std::sync::atomic::Ordering::Relaxed)
                    {
                        2 * stride
                    } else {
                        stride
                    };
                    Bank::Whole { bytes, stride }
                }
            })
            .collect())
    }
}

/// [`infr_core::graph::WeightReuse::Done`]: make every paged weight some op of `g` read the next
/// victim of its pool — a whole weight, and every expert of a bank paged per expert but those
/// `keep` names for that bank ([`paged::done_keep`]) — so the reads that follow evict what this
/// graph was the last to need before anything still live.
pub fn demote_paged_reads(g: &Graph, bindings: &Bindings, keep: &HashMap<u64, Vec<usize>>) {
    let mut seen = std::collections::HashSet::new();
    for op in &g.ops {
        for id in op.io().0 {
            let Some(cb) = bindings
                .get(id)
                .and_then(|b| b.as_any().downcast_ref::<CpuBuffer>())
            else {
                continue;
            };
            if !seen.insert(cb.uid) {
                continue;
            }
            match &cb.store {
                CpuStore::Paged { store, id, .. } => store.demote(*id),
                CpuStore::PagedExperts { store, bank, .. } => {
                    store.demote_experts(*bank, keep.get(&cb.uid).map_or(&[][..], |k| &k[..]))
                }
                CpuStore::Owned(_) | CpuStore::Mapped(_) => {}
                #[cfg(test)]
                CpuStore::Unaligned { .. } => {}
            }
        }
    }
}
