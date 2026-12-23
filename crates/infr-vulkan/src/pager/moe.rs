//! The mixture-of-experts paging session.

use super::*;

// ─── MoE expert-bank paging session (slice 2: wiring into the execution path) ─────────────────
//
// [`GpuPager`] in `pager/mod.rs` is the block-agnostic host<->VRAM cache; this module and
// `pager/fill.rs` are the MoE-specific glue: one [`GpuPager`] POOL per (expert role, per-expert
// byte size) pair, a table mapping a bound weight BUFFER's identity to where its layer's expert
// bytes live (the mmap'd GGUF or the pool's host tier), and the one persistent staging ring every
// pool's uploads share.
//
// Why (role, slot_bytes) pools and not one pager per role: the arena/LUT design requires every
// block sharing an arena to have the SAME byte size (fixed slot offsets + a word-base LUT), and
// the GEMV/GEMM kernels additionally assume the layer's dtype when decoding a slot's bytes. Two
// shapes break a naive per-role pager:
//   - MIXED-dtype roles: unsloth-dynamic (UD) quants bump a SUBSET of layers' banks to a wider
//     format for quality (gemma-4-MoE: down = Q5_1 on 29 layers + Q8_0 on 1; DiffusionGemma:
//     down = Q5_0/Q8_0 16/14; Qwen3.6-UD: down mixes Q4_K/Q6_K). Slot sizes differ per dtype, so
//     one arena can't hold both — but a pool PER byte-size can: each layer registers into the
//     pool matching its own per-expert byte size, and a dispatch only ever reads ids of ONE
//     layer (whose dtype it knows statically from the graph), so blocks of different dtypes that
//     happen to share a byte size may even share a pool safely.
//   - FUSED gate_up banks (gemma-4 MoE / DiffusionGemma `ffn_gate_up_exps`): a fused expert is
//     just a BIGGER uniform block ([ne, 2*n_ff_exp] instead of [ne, n_ff_exp]) — it pages under
//     `Role::Gate` with its own slot size, and the model simply has no `Role::Up` pool.
// Every pool shares the same GLOBAL block-id space (`layer_index * n_expert + local_id`), so the
// paged kernels' `lut[layer_base + expert]` hop is unchanged — a pool's LUT just holds
// NOT_RESIDENT for the layers that live in other pools (they are never asked for).
//
// Design note (see the task doc): `Op::MoeFfn` carries NO `paged` flag. A paged layer's graph is
// byte-for-byte the same shape as a resident one (same tensor roles, same op) — only the ACTUAL
// buffer bound at `gate_exps`/`up_exps`/`down_exps` differs (a tiny placeholder vs the full
// upload). Threading a per-layer paging flag through `generate_dense_backend` (~20 parameters, 16
// call sites shared by CPU/Vulkan/Metal) to recompute at every graph-build call is a much bigger,
// riskier diff than keying off the buffer ACTUALLY bound at execute time — which the adapter
// already has in hand via `Bindings`. So the placement decision lives entirely on this side: the
// seam registers each paged layer's source bytes once at weight-load time, keyed by the stable
// identity of the (tiny, otherwise-unread) placeholder buffer it bound in place of a real upload;
// `execute_static` looks up that identity when it meets a `MoeFfn` op, and only diverts to the
// segmented paged path on a hit. CPU and Metal never call any of this — zero changes there.

/// One paged expert role. A FUSED gate_up bank registers under `Gate` (see the module-section doc
/// above); a fused model simply has no `Up` sources. Roles with mixed per-expert byte sizes
/// across layers span several pools — the (role, slot_bytes) pair, not the role alone, names a
/// pool.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Role {
    Gate,
    Up,
    Down,
}

impl Role {
    pub(super) fn name(self) -> &'static str {
        match self {
            Role::Gate => "gate",
            Role::Up => "up",
            Role::Down => "down",
        }
    }
}

/// Which tier one paged layer's per-role expert bank is read from.
///
/// Either way, "expert `e` is the `e`-th equal-size contiguous slice" holds for every GGUF MoE bank
/// in this codebase (`Op::MoeFfn`'s doc), so `stride_bytes` locates any expert with no
/// quant-format-specific math — the two arms differ only in whether that slice is reached through
/// the mapping or read from the file.
#[derive(Clone)]
pub enum ExpertBytes {
    /// One zero-copy view of the whole per-layer bank; expert `e` is the `e`-th equal-size slice.
    Mmap(Arc<dyn AsRef<[u8]> + Send + Sync>),
    /// The pool's host DRAM tier ([`MoePoolSpec::host`]), which holds ONE BLOCK PER EXPERT under
    /// the same global id the arena uses (`layer_base + local_id`). The bank is never viewed whole
    /// on this path — an expert is read from the model file on its own, which is what lets a model
    /// far larger than host RAM route through a bounded arena.
    Host,
}

/// Where one paged layer's per-role expert bank lives ([`ExpertBytes`]), plus the byte stride of
/// ONE expert within it. The mmap arm keeps the bank alive via `Arc` — see `infr_gguf::TensorBytes`,
/// which that trait object mirrors without infr-vulkan taking a dependency on infr-gguf.
#[derive(Clone)]
pub struct ExpertSource {
    pub bytes: ExpertBytes,
    pub stride_bytes: usize,
    /// This layer's offset into the role's shared LUT/arena block-id space
    /// (`layer_index * n_expert`) — turns a per-layer LOCAL expert id (what the router/top-k
    /// produces, `0..n_expert`) into a GLOBAL `BlockId` unique across every paged layer of this
    /// role, so one `Pager`/LUT can hold experts from many layers at once.
    pub layer_base: u32,
}

/// One arena pool: every block in it shares `slot_bytes` (see the section doc above for why the
/// pool key is `(role, slot_bytes)`, not the role alone).
pub(super) struct Pool {
    role: Role,
    pub(super) slot_bytes: usize,
    pub(super) pager: GpuPager,
    /// This pool's tier BELOW VRAM, holding one block per expert (see [`ExpertBytes::Host`]), or
    /// `None` to read every miss from the mmap.
    pub(super) host: Option<Arc<HostPager>>,
}

/// [`MoePagerSession`]'s per-tensor registration table and the per-pool expert counts derived from
/// it. Pure bookkeeping — no device, no buffers — so the promotion path's register/take-back
/// arithmetic is testable without a GPU (see `commit_promotion`).
pub(super) struct Registrations {
    /// `buffer_identity(placeholder)` -> (role, pool index, this layer's expert source, its expert
    /// count — what `stage_role` checks a routed id against), for every PAGED `_exps` tensor. A
    /// non-paged layer's gate/up/down buffer is never registered here — the adapter's lookup
    /// simply misses and falls through to the ordinary resident-weight path.
    pub(super) sources: HashMap<usize, (Role, usize, ExpertSource, u32)>,
    /// Per pool: how many experts are registered into it — the experts of every layer
    /// [`MoePagerSession::register`] placed there. A pool with a slot for each of them never
    /// displaces one block to admit another (see [`MoePagerSession::request_fills`]).
    pub(super) registered: Vec<usize>,
}

impl Registrations {
    pub(super) fn new(n_pools: usize) -> Self {
        Self {
            sources: HashMap::new(),
            registered: vec![0; n_pools],
        }
    }

    /// Record `buf_id` as `pool`'s, giving back the experts an earlier registration of the same
    /// tensor held.
    pub(super) fn insert(
        &mut self,
        buf_id: usize,
        role: Role,
        pool: usize,
        source: ExpertSource,
        n_expert: u32,
    ) {
        if let Some((_, old_pool, _, old_n)) =
            self.sources.insert(buf_id, (role, pool, source, n_expert))
        {
            self.registered[old_pool] -= old_n as usize;
        }
        self.registered[pool] += n_expert as usize;
    }

    /// Take every role of one layer out together. All of them at once, because the adapter's
    /// paged check reads only the gate role: unregistering the gate alone would send the layer
    /// down the resident arm while `up`/`down` were still served by the pager.
    pub(super) fn unregister_layer(&mut self, buf_ids: &[usize]) {
        for &buf_id in buf_ids {
            if let Some((_, pool, _, n)) = self.sources.remove(&buf_id) {
                self.registered[pool] -= n as usize;
            }
        }
    }

    /// Every registered role of one layer, as `(buf_id, role, source, n_expert)`, in `buf_ids`
    /// order. A tensor named twice in `buf_ids` (a fused gate_up bank binds the same placeholder to
    /// `gate_exps` and `up_exps`) appears once: the session registered it once.
    pub(super) fn layer_banks(&self, buf_ids: &[usize]) -> Vec<(usize, Role, ExpertSource, usize)> {
        let mut seen = std::collections::HashSet::new();
        buf_ids
            .iter()
            .filter(|b| seen.insert(**b))
            .filter_map(|&b| {
                self.sources
                    .get(&b)
                    .map(|(role, _, src, n)| (b, *role, src.clone(), *n as usize))
            })
            .collect()
    }
}

/// One model's whole paged-MoE session: the `(role, slot_bytes)` arena pools + the shared
/// persistent staging ring their uploads reuse (the bandwidth probe's headline finding — see
/// `pager/mod.rs`'s module doc and `tests/bandwidth_probe.rs`). Lives on the `VulkanBackend` HANDLE
/// (NOT `VulkanShared` — the session's buffers hold `Arc<VulkanShared>` clones, and parking it on
/// the shared state made an Arc cycle that leaked the device's whole VRAM footprint until process
/// exit; see the `moe_pager` field doc in lib.rs) for as long as the backend that loaded the
/// paged model lives (`VulkanBackend::init_moe_pager`); `None` for every non-paged model — zero
/// cost, zero behavior change on the common (fits-in-VRAM) path.
pub struct MoePagerSession {
    pub(super) pools: Vec<Pool>,
    /// Which placeholder tensors are paged, and each pool's expert count (see [`Registrations`]).
    regs: Registrations,
    /// Pinned staging RING for the recorded-upload path ([`GpuPager::touch_staged`]): two
    /// fence-rotated halves of [`Self::ring_half_bytes`] each, so the CPU stages the next
    /// segment's misses while the GPU executes the previous one (see
    /// the ring rotation in the adapter's `execute_paged_moe`). Sized by
    /// [`MoePagerLayout::ring_bytes`].
    pub(super) ring: Box<dyn Buffer>,
    pub(super) ring_half_bytes: usize,
    /// LUT tape: an append-only run of frozen per-(layer, role) LUT windows (`n_expert` u32 slot
    /// indices each, written by [`Self::lut_window`]). Dispatches read `tape[window + local_id]`
    /// instead of the live pool LUT, so host-side staging for LATER layers can keep mutating the
    /// mirror while EARLIER layers' recorded-but-in-flight dispatches still read a consistent
    /// view — the in-flight-LUT rule that a single mutable device LUT cannot satisfy once
    /// several layers record into one submission. The cursor is the adapter's (reset only after
    /// a full drain).
    tape: Box<dyn Buffer>,
    tape_words: usize,
    pub(super) print_stats: bool,
    /// Whether a `paging.trace` write failure was already reported (see [`flush_traces`]).
    pub(super) trace_failure_reported: bool,
    /// Filling experts no token routed to ([`Self::request_fills`]).
    pub(super) fills: Fills,
}

/// One pool's spec in [`MoePagerLayout`]: slot counts are INDEPENDENT per pool. Each pool's arena
/// is a `bufferDeviceAddress` buffer (`48ad9c1`) addressed by 64-bit pointer — no per-arena
/// `maxStorageBufferRange` ceiling — but per-pool sizing
/// still matters because of unequal per-expert sizes (Scout: gate/up 13.8 MB, down 18 MB): a
/// shared slot count is dragged down to fit the LARGEST pool's per-slot bytes within the VRAM
/// budget and strands budget the smaller pools could have used as real hit rate (Scout: uniform
/// 238 slots everywhere left ~6 GB of a 19 GB budget unused; per-pool sizing gives gate/up 312
/// each). Each pool has its own LRU/LUT and `stage_role` resolves pools independently, so unequal
/// counts are correctness-neutral — a pool with fewer slots just misses more often. Computed by
/// the caller (budget-driven count, then per-pool split — see `seam::moe_fit::moe_pool_slots`).
pub struct MoePoolSpec {
    pub role: Role,
    pub slot_bytes: usize,
    pub n_slots: usize,
    /// This pool's host DRAM tier, or `None` to keep every miss on the mmap (the fast path).
    /// Registered with one block per (layer, expert) under the same global id the arena uses, so
    /// the two tiers need no mapping between them — see [`ExpertBytes::Host`].
    pub host: Option<Arc<HostPager>>,
}

/// Fixed layout for [`MoePagerSession::new`] — sizes every arena/LUT UP FRONT, before any tensor
/// is registered. This split (layout now, registration per tensor later) matters for sequencing:
/// the session must exist and answer `is_paged`/`Backend::moe_paged` truthy BEFORE the seam's
/// weight-load closure runs (so a paged tensor's placeholder buffer is recognized the very first
/// time the adapter executes a graph, not just after the whole model is loaded) — see
/// `infr-llama`'s `generate_dense_vulkan_session` for the call order this enables.
pub struct MoePagerLayout {
    /// Total distinct experts nameable per pool's LUT = `n_paged_layers * n_expert` — the GLOBAL
    /// id space every pool shares (a pool only ever resolves ids of the layers registered into
    /// it; other layers' entries stay `NOT_RESIDENT`).
    pub n_blocks: usize,
    pub pools: Vec<MoePoolSpec>,
    /// Total bytes for the pinned upload ring (two fence-rotated halves — see
    /// [`MoePagerSession`]'s `ring` field). `0` picks the default
    /// ([`ring_bytes`]); either way each half is floored at the largest pool slot so one
    /// miss always fits. The seam's budget math subtracts this before splitting arena shares.
    pub ring_bytes: usize,
}

/// Resident replacements for paged expert banks (plan 14, slice A): the identity (see
/// [`buffer_identity`]) of the placeholder buffer one paged `_exps` tensor was bound to -> the
/// resident `BufferUsage::Weights` buffer that now holds that tensor's bytes. The adapter consults
/// it whenever it resolves a bound tensor, so the resident arm reads the promoted bank instead of
/// the placeholder.
///
/// Empty for every run that never promotes a layer, which is the whole hot path's cost: the
/// adapter takes one uncontended read lock per forward, sees the empty map and passes `None` down,
/// so every resolution is one `None` branch. A promotion takes the same lock for its insert, and
/// `VulkanBackend::weight_aliases` holds the read side for a whole forward — so a bank's bytes
/// cannot move under a dispatch that is already recording.
#[derive(Default)]
pub struct WeightAliases {
    resident: HashMap<usize, Box<dyn Buffer>>,
    /// Bumped by every [`Self::install`]. A decode recording carries the revision it resolved its
    /// expert banks at: the recording bakes the buffer handles, and an install after it replaces
    /// (and drops) a buffer it baked, so a tape is replayable only while [`Self::admits`] its
    /// revision. `0` for every run that never promotes a layer.
    revision: u64,
}

impl WeightAliases {
    /// Install `resident` (`buf_id` -> buffer) as replacements, dropping any buffer it replaces.
    /// Every install moves the revision: a recording made before it can not replay after it.
    pub(crate) fn install(&mut self, resident: Vec<(usize, Box<dyn Buffer>)>) {
        for (buf_id, buffer) in resident {
            drop(self.resident.insert(buf_id, buffer));
        }
        self.revision += 1;
    }

    /// The buffer that replaced `buf_id`'s bytes — `None` for every tensor, on every run that
    /// never promotes a layer.
    pub fn get(&self, buf_id: usize) -> Option<&dyn Buffer> {
        self.resident.get(&buf_id).map(|b| b.as_ref())
    }

    /// Whether any alias is installed — the check that decides whether a forward passes the map
    /// down to `resolve` at all.
    pub(crate) fn is_empty(&self) -> bool {
        self.resident.is_empty()
    }

    /// How many installs this map has had; the revision a recording made now would carry.
    pub(crate) fn revision(&self) -> u64 {
        self.revision
    }

    /// Whether a recording made at `recorded` still describes what the map resolves to: only a
    /// recording from the current revision does. An install after the recording replaced a buffer
    /// its descriptors baked, so that tape must not be replayed.
    pub(crate) fn admits(&self, recorded: u64) -> bool {
        recorded == self.revision
    }
}

/// Commit one promoted layer: alias each of its placeholders to the resident buffer that now holds
/// its bytes, then take the layer out of the pager. Aliases go in FIRST — a forward that lands
/// between the two must find the alias (resident arm) rather than the registration (paged arm) for
/// bytes that are now in the resident buffer; the reverse order would leave the resident arm
/// reading the placeholder.
///
/// `resident` is `Err` when an allocation or an upload was refused. Then nothing at all changes:
/// no alias is installed, and the layer stays registered and paged, so the run keeps working
/// exactly as it did before the attempt. Split out of [`MoePagerSession`] (no device in its inputs)
/// so that rule is testable without a GPU.
pub(super) fn commit_promotion(
    aliases: &mut WeightAliases,
    regs: &mut Registrations,
    buf_ids: &[usize],
    resident: Result<Vec<(usize, Box<dyn Buffer>)>>,
) -> Result<()> {
    aliases.install(resident?);
    regs.unregister_layer(buf_ids);
    Ok(())
}

impl MoePagerSession {
    /// [`GpuPager::forget_unsubmitted`] over every pool: recording `serial` is being discarded.
    /// The fill staging slots its copies would have read are free again.
    pub fn forget_unsubmitted(&mut self, serial: u64) {
        for p in &mut self.pools {
            p.pager.forget_unsubmitted(serial);
        }
        self.release_staged_fills(|s| s == serial);
    }

    pub fn new(vk: &VulkanBackend, layout: MoePagerLayout) -> Result<Self> {
        let mut pools = Vec::with_capacity(layout.pools.len());
        let mut max_slot = 4usize;
        let trace = TraceFile::for_config(vk.cfg().paging.trace.as_deref())?;
        for spec in &layout.pools {
            // MoE pools are pointer-addressed (`bufferDeviceAddress`) — no per-arena SSBO cap.
            let mut pager = GpuPager::new(vk, layout.n_blocks, spec.n_slots, spec.slot_bytes)?;
            if let Some(t) = &trace {
                let label = format!("moe {}/{}B", spec.role.name(), spec.slot_bytes);
                if let Some(h) = &spec.host {
                    h.trace_to(t, format!("{label} host"), layout.n_blocks)?;
                }
                pager.trace_to(
                    t,
                    PoolInfo {
                        tier: Tier::Vram,
                        label,
                        n_blocks: layout.n_blocks,
                    },
                )?;
            }
            pools.push(Pool {
                role: spec.role,
                slot_bytes: spec.slot_bytes,
                pager,
                host: spec.host.clone(),
            });
            max_slot = max_slot.max(spec.slot_bytes);
        }
        // Each ring half must hold the largest slot, or `touch_staged` could never make progress
        // on that pool (the adapter rotates halves when one fills; a slot bigger than a half
        // would fit in neither).
        let ring_total = if layout.ring_bytes > 0 {
            layout.ring_bytes
        } else {
            // 0 budget → the clamp floor; the configured `paging.ring` override still wins.
            ring_bytes(0, vk.cfg().paging.ring)
        };
        let ring_half_bytes = (ring_total / 2).max(max_slot);
        let ring = vk.alloc_uninit(2 * ring_half_bytes, BufferUsage::Staging)?;
        // One graph's windows = paged layers x roles x n_expert words (Scout: 48 x 3 x 16 = 2.3k)
        // — 64k words (256 KiB) leaves an order of magnitude of headroom; `lut_window` hard-errors
        // on overflow rather than wrapping into a region an in-flight segment may still read.
        let tape_words = 64 * 1024;
        let tape = vk.alloc_uninit(tape_words * 4, BufferUsage::Staging)?;
        Ok(Self {
            pools,
            regs: Registrations::new(layout.pools.len()),
            ring,
            ring_half_bytes,
            tape,
            tape_words,
            print_stats: vk.cfg().paging.stats,
            trace_failure_reported: false,
            fills: Fills::default(),
        })
    }

    /// Register one paged layer's `role` tensor — called from the seam's weight-load closure
    /// (once per paged `_exps` tensor) instead of uploading it. `buf_id` is the placeholder
    /// buffer's identity (see [`buffer_identity`]); `source` is where its bytes actually live.
    /// The pool is picked by `(role, source.stride_bytes)` — errors if the layout has no matching
    /// pool (a seam sizing bug: the layout enumeration and this registration must derive the slot
    /// size from the same tensor bytes).
    ///
    /// `n_expert` is how many experts this layer's bank holds, checked against the tier below when
    /// there is one: every one of the layer's blocks must already be registered there, or a routed
    /// id would fail only later, mid-generation, on the first miss that names it.
    pub fn register(
        &mut self,
        role: Role,
        buf_id: usize,
        source: ExpertSource,
        n_expert: usize,
    ) -> Result<()> {
        let pool = self
            .pools
            .iter()
            .position(|p| p.role == role && p.slot_bytes == source.stride_bytes)
            .ok_or_else(|| {
                be(format!(
                    "moe pager: no ({:?}, {} B/expert) pool in the layout for this tensor",
                    role, source.stride_bytes,
                ))
            })?;
        // The layer is one block group of its pool, which is what makes the decode fast path's
        // residency check and recency upkeep one call per layer instead of one per expert
        // (`all_resident`, `touch_all_hits`). Its experts must be exactly one group.
        if n_expert == 0 || !source.layer_base.is_multiple_of(n_expert as u32) {
            return Err(be(format!(
                "moe pager: layer base {} is not a whole number of {n_expert}-expert layers",
                source.layer_base
            )));
        }
        self.pools[pool].pager.group_by(n_expert as u32)?;
        if matches!(source.bytes, ExpertBytes::Host) {
            let host = self.pools[pool].host.as_ref().ok_or_else(|| {
                be(format!(
                    "moe pager: pool ({role:?}, {} B) has no host tier for a host-backed bank",
                    source.stride_bytes,
                ))
            })?;
            for e in 0..n_expert as u32 {
                let id = source.layer_base + e;
                match host.block_bytes(id) {
                    Some(n) if n == source.stride_bytes => {}
                    other => {
                        return Err(be(format!(
                            "moe pager: expert block {id} is {other:?} bytes in the host tier, \
                             expected {}",
                            source.stride_bytes
                        )))
                    }
                }
            }
        }
        self.regs
            .insert(buf_id, role, pool, source, n_expert as u32);
        Ok(())
    }

    /// Every registered role of one paged layer, in `buf_ids` order, with each role's placeholder
    /// identity: `(buf_id, role, where its bytes live, n_expert)`. `buf_ids` are the layer's
    /// `_exps` tensors' placeholder identities (see [`buffer_identity`]). A tensor named twice (a
    /// fused gate_up bank binds one handle to `gate_exps` and `up_exps`) appears once — the layer
    /// registered it once. Empty for a layer that is resident or already promoted.
    pub fn layer_banks(&self, buf_ids: &[usize]) -> Vec<(usize, Role, ExpertSource, usize)> {
        self.regs.layer_banks(buf_ids)
    }

    /// [`Self::layer_banks`] without the placeholder identity: what a caller sizing a resident
    /// copy from needs — each role, where the pager serves its bytes, and its expert count.
    pub fn layer_sources(&self, buf_ids: &[usize]) -> Vec<(Role, ExpertSource, usize)> {
        self.regs
            .layer_banks(buf_ids)
            .into_iter()
            .map(|(_, role, source, n_expert)| (role, source, n_expert))
            .collect()
    }

    /// Take one layer out of the pager — every role of it together, because the adapter's paged
    /// check reads only the gate role (`MoeFfn`'s `gate_exps`); unregistering the gate alone would
    /// send the layer down the resident arm while `up`/`down` were still served by the pager. Each
    /// pool's registered count drops by the experts it held, so `holds_every_expert` and
    /// `fills_layer` see the smaller set from here on. The layer's blocks stay in their arena slots
    /// — nothing dispatches them again, and an ordinary miss of a still-paged layer overwrites
    /// them — and its fill cursor goes with the registration.
    ///
    /// Call [`Self::stop_fills`] first: a fill already posted for these blocks would otherwise be
    /// admitted into the arena after the layer left the session.
    pub fn unregister_layer(&mut self, buf_ids: &[usize]) {
        for &buf_id in buf_ids {
            if let Some((_, _, src, _)) = self.regs.sources.get(&buf_id) {
                self.fills.layers.remove(&src.layer_base);
            }
        }
        self.regs.unregister_layer(buf_ids);
    }

    /// `buf_id`'s whole expert bank in host memory, read from exactly where the pager serves it:
    /// the mmap'd bank copied out, or the pool's host tier read one expert at a time with the same
    /// [`HostPager::read`] a miss uses. It never reads the arena, so the bytes a promotion uploads
    /// do not depend on which experts happen to be resident at that moment.
    pub fn bank_bytes(&self, buf_id: usize) -> Result<Vec<u8>> {
        let (_, pool, src, n) = self
            .regs
            .sources
            .get(&buf_id)
            .ok_or_else(|| be("moe pager: bank of an unregistered buffer"))?;
        let total = src.stride_bytes.checked_mul(*n as usize).ok_or_else(|| {
            be(format!(
                "moe pager: a {n}-expert bank of {} bytes each overflows",
                src.stride_bytes
            ))
        })?;
        let mut bytes = vec![0u8; total];
        match &src.bytes {
            ExpertBytes::Mmap(bank) => {
                let bank = expert_bytes(bank);
                let got = bank.get(..total).ok_or_else(|| {
                    be(format!(
                        "moe pager: a layer bank of {total} bytes is longer than its {}-byte source",
                        bank.len()
                    ))
                })?;
                bytes.copy_from_slice(got);
            }
            ExpertBytes::Host => {
                let host = self.pools[*pool].host.as_ref().ok_or_else(|| {
                    be(format!(
                        "moe pager: expert bank {buf_id} is host-backed but its pool has no host tier"
                    ))
                })?;
                for e in 0..*n as usize {
                    let at = e * src.stride_bytes;
                    host.read(
                        src.layer_base + e as u32,
                        &mut bytes[at..at + src.stride_bytes],
                    )?;
                }
            }
        }
        Ok(bytes)
    }

    /// Stop the background fill reader and take back every fill it was asked for, because the
    /// session is about to stop owning a layer ([`Self::unregister_layer`]): a job already posted
    /// would be read for blocks the pager no longer holds, and the reader is writing into staging
    /// memory the promotion is about to free.
    ///
    /// [`Self::end_forward`] stops the reader only when that forward asked for nothing; this stops
    /// it regardless, which is what a promotion between forwards needs. Like `end_forward` it
    /// hands the reader back rather than stopping it here — dropping the returned value joins its
    /// thread, so drop it after releasing the session's lock. A recording whose staged copy may
    /// still read that thread's memory keeps the reader (and its held slots) alive until
    /// [`Self::fills_copied`] reports it ran.
    pub fn stop_fills(&mut self) -> StoppedFillReader {
        let fills = &mut self.fills;
        if let Some(reader) = &fills.reader {
            drop(reader.cancel_queued());
        }
        fills.in_flight.clear();
        fills.layers.clear();
        fills.asked = false;
        if fills.staged.is_empty() {
            StoppedFillReader(fills.reader.take())
        } else {
            StoppedFillReader(None)
        }
    }

    /// Commit one promoted layer: alias each of its placeholders to the resident buffer that now
    /// holds its bytes ([`commit_promotion`]).
    ///
    /// `resident` is `Err` when an allocation or an upload was refused. Then nothing at all
    /// changes: no alias is installed, and the layer stays registered and paged, so the run keeps
    /// working exactly as it did before the attempt — promotion is an optimization a run may
    /// never get.
    pub(crate) fn commit_promotion(
        &mut self,
        aliases: &mut WeightAliases,
        buf_ids: &[usize],
        resident: Result<Vec<(usize, Box<dyn Buffer>)>>,
    ) -> Result<()> {
        commit_promotion(aliases, &mut self.regs, buf_ids, resident)
    }

    /// Whether the pager still serves a layer: `false` once every registered layer has been
    /// promoted, which is when the session has nothing left to do (plan 14, slice D).
    pub fn has_paged_layers(&self) -> bool {
        !self.regs.sources.is_empty()
    }

    /// Stop the session for good, once [`Self::has_paged_layers`] is false: stop the fill reader so
    /// the session can be dropped. `Some` is the reader to drop OUTSIDE the session's lock (it
    /// joins the thread, waiting for a read in progress); `None` means the session must be kept,
    /// because an in-flight recording still reads a fill staging slot (`Fills::staged`) whose
    /// memory belongs to that reader — freeing it under the recording would read freed memory.
    pub fn retire(&mut self) -> Option<StoppedFillReader> {
        if !self.fills.staged.is_empty() {
            return None;
        }
        Some(self.stop_fills())
    }

    /// Whether `buf_id` (see [`buffer_identity`]) is a registered paged tensor of `role` — the
    /// adapter's per-`MoeFfn` dispatch check.
    pub fn is_paged(&self, role: Role, buf_id: usize) -> bool {
        self.regs
            .sources
            .get(&buf_id)
            .is_some_and(|(r, ..)| *r == role)
    }

    /// The shared upload ring / its per-half capacity (see the `ring` field's doc). The CURSOR
    /// into it lives with the adapter's per-execute stream state, not here.
    pub fn ring(&self) -> &dyn Buffer {
        self.ring.as_ref()
    }

    pub fn ring_half_bytes(&self) -> usize {
        self.ring_half_bytes
    }

    /// The LUT tape buffer every windowed dispatch binds (see the `tape` field's doc).
    pub fn tape(&self) -> &dyn Buffer {
        self.tape.as_ref()
    }

    /// Whether ALL `n_expert` experts of `buf_id`'s layer are resident in its pool — the
    /// no-readback inline gate for a small-m (decode) layer: when true, any routing the GPU
    /// picks is covered, so the host needs no routing knowledge at all. O(1): the layer is one
    /// block group of its pool, whose resident count the pager keeps (`Pager::group_is_resident`).
    /// `false` for an unregistered buffer, or an `n_expert` other than the layer registered with.
    pub fn all_resident(&self, buf_id: usize, n_expert: usize) -> bool {
        match self.regs.sources.get(&buf_id) {
            Some((_, pool, src, n)) if *n as usize == n_expert => {
                self.pools[*pool].pager.is_group_resident(src.layer_base)
            }
            _ => false,
        }
    }

    /// Recency upkeep for an inline-recorded (no-readback) layer, in one call: the layer's
    /// experts are touched as one group (`Pager::touch_group`), which leaves the pool exactly as
    /// an MRU touch of every one of them in id order would — the same hits counted and the same
    /// recency order — without the per-expert work. Callers gate on [`Self::all_resident`]; a
    /// layer that is not wholly resident is an error, and touches nothing. No uploads and no LUT
    /// mutation (the property that makes inline recording safe while earlier segments are still in
    /// flight).
    ///
    /// The upkeep is what keeps a layer used every token wholly resident: a miss elsewhere evicts
    /// the least recently used block, and without it a fully resident layer's experts would age
    /// from the moment it last missed, become the victims, and send the layer down the split path
    /// (a blocking readback) on its next token. It is not what makes the step safe to record —
    /// the batch opened here is closed by the next `begin_batch` on the pool before any touch, and
    /// the slots the window names are ordered against later copies by the adapter's barriers.
    pub fn touch_all_hits(&mut self, buf_id: usize, n_expert: usize) -> Result<()> {
        let (_, pool, src, n) = self
            .regs
            .sources
            .get(&buf_id)
            .ok_or_else(|| be("moe pager: touch on an unregistered buffer"))?;
        if *n as usize != n_expert {
            return Err(be(format!(
                "moe pager: touch of {n_expert} experts on a {n}-expert layer"
            )));
        }
        let layer_base = src.layer_base;
        let pager = &mut self.pools[*pool].pager;
        pager.begin_batch();
        if !pager.pager.touch_group(layer_base) {
            return Err(be(format!(
                "moe pager: touch_all_hits on layer base {layer_base}, which is not wholly \
                 resident (the all_resident gate was not checked)"
            )));
        }
        Ok(())
    }

    /// Open a touch batch on `buf_id`'s pool — call once per (layer, role) residency resolution,
    /// BEFORE the first [`Self::stage_role`] call of that batch (rotations re-call `stage_role`
    /// WITHIN the same batch; the epoch protection must span them).
    pub fn begin_batch(&mut self, buf_id: usize) -> Result<()> {
        let (_, pool, ..) = self
            .regs
            .sources
            .get(&buf_id)
            .ok_or_else(|| be("moe pager: begin_batch on an unregistered buffer"))?;
        self.pools[*pool].pager.begin_batch();
        Ok(())
    }

    /// Stage `local_ids`' residency for `buf_id`'s layer through `rec`-recorded ring→arena
    /// copies: hits are marked MRU, misses memcpy into the ring at `half_base + *cursor` and
    /// record the slot copy ([`GpuPager::touch_staged`]). Stops when the current ring half can't
    /// hold the next miss and returns how many ids were FULLY staged — the caller rotates the
    /// ring (submitting the recorder, fencing the half) and re-calls with the remainder; an
    /// expert's bytes are never split across a rotation. Progress is guaranteed: a half holds at
    /// least one slot of every pool (asserted at construction).
    ///
    /// Within-batch eviction safety (`infr_core::pager::Pager`'s invariant) holds across
    /// rotations: a rotation performs no touches, and every id staged earlier in this batch is
    /// MRU-protected from the batch's later touches exactly as in the one-shot path.
    /// `scan` selects the residency policy: `true` = the touch-all full-set sweep (batched
    /// prefill) → scan-resistant cold-end insertion; `false` = classic LRU (decode's routed-only
    /// readback path). See `infr_core::pager::Pager::touch_cold`.
    #[allow(clippy::too_many_arguments)]
    pub fn stage_role(
        &mut self,
        rec: &crate::recorder::Recorder<'_>,
        half_base: usize,
        cursor: &mut usize,
        buf_id: usize,
        local_ids: &[u32],
        scan: bool,
    ) -> Result<usize> {
        let (pool_idx, stride, layer_base, bytes_arc) = {
            let (_, pool, src, n_expert) = self
                .regs
                .sources
                .get(&buf_id)
                .ok_or_else(|| be("moe pager: stage on an unregistered buffer"))?;
            // Refused before anything is touched. On the host-backed path nothing else would
            // catch it: `layer_base + lid` past this layer's experts is a valid block of the NEXT
            // layer, which would be read and cached as if this layer had asked for it.
            if let Some(&lid) = local_ids.iter().find(|&&lid| lid >= *n_expert) {
                return Err(be(format!(
                    "moe pager: expert id {lid} out of range for a {n_expert}-expert layer"
                )));
            }
            let arc = match &src.bytes {
                ExpertBytes::Mmap(a) => Some(Arc::clone(a)),
                ExpertBytes::Host => None,
            };
            (*pool, src.stride_bytes, src.layer_base, arc)
        };
        let bank = bytes_arc.as_ref().map(expert_bytes);
        // Disjoint field borrows (the pool mutably, the ring by ref) — destructure once.
        let Self {
            pools,
            ring,
            ring_half_bytes,
            ..
        } = self;
        let Pool { pager, host, .. } = &mut pools[pool_idx];
        let half_bytes = *ring_half_bytes;
        debug_assert!(
            half_bytes >= pager.slot_bytes(),
            "ring half smaller than a slot (construction floor violated)"
        );
        for (i, &lid) in local_ids.iter().enumerate() {
            let id = layer_base + lid;
            if !pager.is_resident(id) && *cursor + pager.slot_bytes() > half_bytes {
                return Ok(i); // half full — caller rotates and continues from here
            }
            let ring_off = half_base + *cursor;
            // Everything that can be checked without the tier below is checked before the touch
            // (the id range above, the bank slice here); only producing the bytes goes into the
            // miss-only `fill`.
            *cursor += match bank {
                Some(bytes) => {
                    let off = lid as usize * stride;
                    let slice = bytes.get(off..off + stride).ok_or_else(|| {
                        be("moe pager: expert id out of range for this layer's bank")
                    })?;
                    pager.touch_staged(rec, ring.as_ref(), ring_off, id, scan, |dst| {
                        copy_block(slice, dst)
                    })?
                }
                None => {
                    let host = host
                        .as_ref()
                        .ok_or_else(|| be(format!("moe pager: expert {id} has no host tier")))?;
                    if host.caches() {
                        // Tier below, under the SAME insertion policy the arena above uses for this
                        // batch: a full-set prefill sweep inserts cold, a routed decode touch MRU.
                        // It sees only the arena's misses, as the dense path's tier below does.
                        let insert = if scan { Insert::Cold } else { Insert::Mru };
                        pager.touch_staged(rec, ring.as_ref(), ring_off, id, scan, |dst| {
                            copy_block(&host.pin(id, insert)?, dst)
                        })?
                    } else {
                        // Unified memory: nothing is cached below, so read the expert straight
                        // into the ring rather than through an arena that does not exist — one
                        // copy instead of the read-then-copy a host arena would cost.
                        pager.touch_staged(rec, ring.as_ref(), ring_off, id, scan, |dst| {
                            host.fill(id, dst).map(|_| ())
                        })?
                    }
                }
            };
        }
        Ok(local_ids.len())
    }

    /// Whether `buf_id`'s pool has a slot for every expert registered into it (every layer's, not
    /// only this one's) — the condition [`Self::request_fills`] requires. `false` for an
    /// unregistered buffer.
    pub fn holds_every_expert(&self, buf_id: usize) -> bool {
        self.regs.sources.get(&buf_id).is_some_and(|(_, pool, ..)| {
            self.regs.registered[*pool] <= self.pools[*pool].pager.n_slots()
        })
    }

    /// Whether the layer whose roles' tensors are `buf_ids` fills: every role's pool holds every
    /// expert registered into it ([`Self::holds_every_expert`]), and filling has not been turned
    /// off (the reader died or could not start).
    pub fn fills_layer(&self, buf_ids: &[usize]) -> bool {
        !self.fills.off && buf_ids.iter().all(|&b| self.holds_every_expert(b))
    }

    /// Ask the background reader for the absent experts of one layer — `buf_ids` are its roles'
    /// tensors — so that a later [`Self::stage_ready_fills`] can admit them and the layer becomes
    /// wholly resident without a token ever routing to them: the decode path with no router
    /// readback ([`Self::all_resident`]). Experts are asked for in id order, every role of one id
    /// before the next, so the layer completes as a unit; each layer keeps a cursor, so a request
    /// looks only at experts it has not passed before. An expert is read from wherever a miss
    /// would read it — the bank in memory or the mapping, or the tier below through
    /// [`HostPager::read`], which neither pins nor keeps a copy there (its pool never evicts, so a
    /// copy below would never be read again) — straight into the reader's staging buffer, on the
    /// reader's thread. The buffer's slots ([`FILL_AHEAD_BYTES`]) bound what is asked for and not
    /// yet admitted. `vk` allocates that buffer on the first request.
    ///
    /// Demand reads come first: a layer's call requests nothing unless no expert was missed, in
    /// any pool, since that layer's previous call — a whole forward, every other layer's routing
    /// included — and a call that finds a miss takes back every request the reader has not
    /// started on. So the reader competes for the drive, and for the host's memory bandwidth, with
    /// a decode that is still warming its routed set for at most the read in progress.
    ///
    /// Refused unless every role's pool has a slot for every expert registered into it
    /// ([`Self::holds_every_expert`]): only then is a fill certain never to evict, nor to take a
    /// slot a routed expert would later have to evict something else to get. Does nothing once
    /// filling is off ([`Self::fills_layer`]); a reader that cannot be started turns it off with a
    /// warning rather than failing the forward, which needs no fill.
    pub fn request_fills(&mut self, vk: &VulkanBackend, buf_ids: &[usize]) -> Result<()> {
        if !buf_ids.iter().all(|&b| self.holds_every_expert(b)) {
            return Err(be(
                "moe pager: fill requested for a pool that cannot hold all its registered experts",
            ));
        }
        // (pool, layer base, expert count, source) per role; registered, per the check above.
        let roles: Vec<(usize, u32, u32, &ExpertSource)> = buf_ids
            .iter()
            .filter_map(|b| self.regs.sources.get(b))
            .map(|(_, pool, src, n)| (*pool, src.layer_base, *n, src))
            .collect();
        let Some(&(_, layer, ..)) = roles.first() else {
            return Ok(());
        };
        if roles.iter().any(|&(_, base, ..)| base != layer) {
            return Err(be(
                "moe pager: fill requested across tensors of different layers",
            ));
        }
        self.fills.asked = true;
        if self.fills.off {
            return Ok(());
        }
        let demand = self.demand_misses();
        let Self { pools, fills, .. } = self;
        let st = fills.layers.entry(layer).or_default();
        if st.quiet.replace(demand) != Some(demand) {
            // A token missed since this layer last asked: take back what the reader has not
            // started on, so it reads nothing more while routed experts are still being read.
            let Some(reader) = &fills.reader else {
                return Ok(());
            };
            let Some(jobs) = reader.cancel_queued() else {
                Self::fill_reader_died(fills);
                return Ok(());
            };
            for job in jobs {
                fills.in_flight.remove(&(job.pool, job.id));
                if let Some(l) = fills.layers.get_mut(&job.layer) {
                    l.in_flight -= 1;
                    l.cursor = l.cursor.min(job.id - job.layer);
                }
            }
            return Ok(());
        }
        if fills.reader.is_none() {
            let slot_bytes = pools.iter().map(|p| p.slot_bytes).max().unwrap_or(4);
            let n_slots = fill_slot_count(slot_bytes);
            // Host memory the GPU reads over the bus (`HostWeights`), not the ReBAR VRAM a
            // `Staging` buffer gets: it stays out of the VRAM budget, and the reader's writes stay
            // off the bus (measured no slower; `docs/plan/06-pager-eviction.md`).
            let started = vk
                .alloc_uninit(n_slots * slot_bytes, BufferUsage::HostWeights)
                .and_then(|b| FillReader::spawn(FillMemory::Gpu(b), slot_bytes, n_slots));
            match started {
                Ok(r) => fills.reader = Some(r),
                Err(e) => {
                    // Fills only save readbacks; a decode without them is the decode as before.
                    Self::fills_off(fills, e);
                    return Ok(());
                }
            }
        }
        let reader = fills.reader.as_ref().expect("started above");
        let mut room = reader
            .n_slots
            .saturating_sub(fills.in_flight.len() + fills.staged.len());
        let st = fills.layers.get_mut(&layer).expect("inserted above");
        let n_expert = roles.iter().map(|&(.., n, _)| n).min().unwrap_or(0);
        if room == 0 {
            return Ok(());
        }
        if st.cursor >= n_expert {
            if st.in_flight > 0 {
                return Ok(()); // every absent expert is asked for already
            }
            // Passed every expert with nothing in flight, yet the layer is not wholly resident
            // (the caller is on the readback arm): something came back out — a fill whose
            // recording was discarded — so look again from the start.
            st.cursor = 0;
        }
        let mut jobs = Vec::new();
        'scan: while st.cursor < n_expert {
            let lid = st.cursor;
            for &(pool_idx, base, _, src) in &roles {
                let pool = &pools[pool_idx];
                let id = base + lid;
                if pool.pager.is_resident(id) || fills.in_flight.contains(&(pool_idx, id)) {
                    continue;
                }
                if room == 0 {
                    break 'scan;
                }
                let from = match &src.bytes {
                    ExpertBytes::Mmap(bank) => FillFrom::Bank {
                        bank: Arc::clone(bank),
                        offset: lid as usize * src.stride_bytes,
                    },
                    ExpertBytes::Host => {
                        FillFrom::Host(Arc::clone(pool.host.as_ref().ok_or_else(|| {
                            be(format!("moe pager: expert {id} has no host tier"))
                        })?))
                    }
                };
                fills.in_flight.insert((pool_idx, id));
                st.in_flight += 1;
                room -= 1;
                jobs.push(FillJob {
                    pool: pool_idx,
                    layer,
                    id,
                    len: src.stride_bytes,
                    from,
                });
            }
            st.cursor += 1;
        }
        if !jobs.is_empty() && !reader.post(jobs) {
            Self::fill_reader_died(fills);
        }
        Ok(())
    }

    /// Admit every expert the background reader has finished reading ([`Self::request_fills`])
    /// into a free slot of its pool ([`GpuPager::fill_staged`]): each one's copy from the reader's
    /// staging buffer into its arena slot is recorded through `rec`, between two
    /// `arena_stream_barrier`s — so it is ordered after every arena read recorded before this
    /// call, and every dispatch recorded after it, in this recording or a later one, reads the
    /// filled bytes. An expert some token routed to while it was being read is already resident
    /// and is dropped. Returns how many were admitted.
    ///
    /// A fill that cannot be admitted — its read failed, or its pool refused it — never fails the
    /// caller's forward, which needs no fill: its staging slot is released, the others are
    /// admitted, and filling is turned off for the session with one warning. A token that does
    /// route to an expert that cannot be read still fails, through the demand path.
    ///
    /// The staging slots stay held until [`Self::fills_copied`] reports `rec` complete or
    /// [`Self::forget_unsubmitted`] reports it discarded — only then may the reader write them
    /// again.
    pub fn stage_ready_fills(&mut self, rec: &crate::recorder::Recorder<'_>) -> Result<usize> {
        let Self { pools, fills, .. } = self;
        let Some(reader) = fills.reader.as_ref().filter(|_| !fills.off) else {
            return Ok(0);
        };
        // Checked before anything is taken off the queue, so an error here strands no read.
        let Some(src) = reader.buffer() else {
            return Err(be("moe pager: fill staging memory is not a device buffer"));
        };
        let Some(ready) = reader.take_ready() else {
            Self::fill_reader_died(fills);
            return Ok(0);
        };
        let (mut admitted, mut free, mut failed) = (0, Vec::new(), None);
        for r in ready {
            fills.in_flight.remove(&(r.pool, r.id));
            if let Some(l) = fills.layers.get_mut(&r.layer) {
                l.in_flight -= 1;
            }
            if let Err(e) = r.read {
                free.push(r.slot);
                failed.get_or_insert(e);
                continue;
            }
            let pager = &mut pools[r.pool].pager;
            if pager.is_resident(r.id) {
                free.push(r.slot);
                continue;
            }
            if admitted == 0 {
                rec.arena_stream_barrier();
            }
            match pager.fill_staged(rec, src, r.slot * reader.slot_bytes, r.id) {
                Ok(_) => {
                    fills.staged.push((rec.serial(), r.slot));
                    admitted += 1;
                }
                Err(e) => {
                    free.push(r.slot);
                    failed.get_or_insert(e);
                }
            }
        }
        if admitted > 0 {
            rec.arena_stream_barrier();
        }
        if !free.is_empty() && !reader.release(free) {
            Self::fill_reader_died(fills);
        }
        if let Some(e) = failed {
            Self::fills_off(fills, format_args!("a fill could not be admitted: {e}"));
        }
        Ok(admitted)
    }

    /// Every recording up to `serial` (a `Recorder::serial`) has completed or been discarded: the
    /// adapter calls this once it has waited the queue idle after submitting recording `serial`,
    /// recordings being submitted in the order they were made. The fill staging slots their
    /// copies read ([`Self::stage_ready_fills`]) are free for the reader again.
    pub fn fills_copied(&mut self, serial: u64) {
        self.release_staged_fills(|s| s <= serial);
    }

    /// Free the fill staging slots whose copies went into a recording `done` accepts — one that
    /// has completed or will never run.
    fn release_staged_fills(&mut self, done: impl Fn(u64) -> bool) {
        let fills = &mut self.fills;
        let mut free = Vec::new();
        fills.staged.retain(|&(s, slot)| {
            if done(s) {
                free.push(slot);
            }
            !done(s)
        });
        if free.is_empty() {
            return;
        }
        match &fills.reader {
            Some(r) if !fills.off => {
                if !r.release(free) {
                    Self::fill_reader_died(fills);
                }
            }
            // A dead reader's memory outlives it until no recorded copy reads it.
            _ if fills.staged.is_empty() => fills.reader = None,
            _ => {}
        }
    }

    /// The forward that just ended asked for no fill ([`Self::request_fills`]) — every layer that
    /// could fill was wholly resident, or a prefill sweep staged all its experts — so whatever the
    /// reader still holds or is reading is for experts already resident: stop it and free its
    /// memory. Called by the adapter after each forward. A later forward that finds a layer not
    /// wholly resident again (a discarded recording took fills back) starts a new reader.
    ///
    /// The reader is handed back rather than stopped here: dropping the returned value stops it,
    /// which waits for a read in progress, so the caller drops it after releasing the session's
    /// lock and no other forward waits on that read.
    pub fn end_forward(&mut self) -> StoppedFillReader {
        let fills = &mut self.fills;
        if std::mem::take(&mut fills.asked) || fills.reader.is_none() || !fills.staged.is_empty() {
            return StoppedFillReader(None);
        }
        fills.in_flight.clear();
        fills.layers.clear();
        StoppedFillReader(fills.reader.take())
    }

    /// Staging slots of the background reader that are not free: a read in progress or finished
    /// and not yet admitted, or admitted with its copy not yet known to have run. `0` once the
    /// reader is stopped, its memory freed.
    pub fn fill_slots_held(&self) -> usize {
        match &self.fills.reader {
            None => 0,
            Some(r) => r
                .queue()
                .map_or(self.fills.staged.len(), |q| r.n_slots - q.free.len()),
        }
    }

    /// Experts asked of the background reader and neither admitted nor taken back yet.
    pub fn fills_pending(&self) -> usize {
        self.fills.in_flight.len()
    }

    /// Whether the background fill reader is running ([`Self::request_fills`] starts it,
    /// [`Self::end_forward`] stops it).
    pub fn fill_reader_active(&self) -> bool {
        self.fills.reader.is_some() && !self.fills.off
    }

    /// The reader thread ended or poisoned its queue — only a panic does either:
    /// [`Self::fills_off`].
    fn fill_reader_died(fills: &mut Fills) {
        Self::fills_off(fills, "the background fill reader stopped unexpectedly");
    }

    /// Turn fills off for good, saying why once; the forwards go on reading router ids back where
    /// a layer is not wholly resident, as they would with no fills. The reader is told to read
    /// nothing more, and its memory is freed once no recorded copy reads it.
    fn fills_off(fills: &mut Fills, why: impl std::fmt::Display) {
        if !fills.off {
            tracing::warn!("[moe pager] background filling is off for this session: {why}");
        }
        fills.off = true;
        if let Some(r) = &fills.reader {
            // What it has not started is dropped; a dead reader answers `None`, with nothing to
            // take back.
            drop(r.cancel_queued());
        }
        fills.in_flight.clear();
        fills.layers.clear();
        if fills.staged.is_empty() {
            fills.reader = None;
        }
    }

    /// Experts admitted by [`Self::stage_ready_fills`] across every pool, since the session was
    /// created.
    pub fn fills(&self) -> u64 {
        self.pools.iter().map(|p| p.pager.fills()).sum()
    }

    /// Misses of every pool that were not fills: the experts tokens routed to and found absent.
    fn demand_misses(&self) -> u64 {
        self.pools
            .iter()
            .map(|p| p.pager.stats().misses)
            .sum::<u64>()
            - self.fills()
    }

    /// Freeze `buf_id`'s layer LUT window — `n_expert` slot indices starting at its `layer_base`,
    /// copied from the pool's host mirror into the tape at `*tape_cursor` — and return the tape
    /// word offset the layer's dispatches pass as `lut_base` (`lut[base + local_id]`). Must be
    /// called AFTER every `stage_role` call for that (layer, role) batch completed (the
    /// within-batch LUT rule: the window must reflect every id the batch touched). Errors on
    /// tape overflow instead of wrapping — a wrapped window could alias one an in-flight segment
    /// still reads (the cursor only resets after a full drain; see the `tape` field's doc).
    pub fn lut_window(
        &mut self,
        tape_cursor: &mut usize,
        buf_id: usize,
        n_expert: usize,
    ) -> Result<u32> {
        let (_, pool, src, _) = self
            .regs
            .sources
            .get(&buf_id)
            .ok_or_else(|| be("moe pager: lut_window on an unregistered buffer"))?;
        if *tape_cursor + n_expert > self.tape_words {
            return Err(be(format!(
                "moe pager: LUT tape overflow ({} + {n_expert} > {} words) — one drain cycle \
                 recorded more layer windows than the tape holds",
                *tape_cursor, self.tape_words,
            )));
        }
        let window = self.pools[*pool]
            .pager
            .lut_words(src.layer_base as usize, n_expert);
        // The tape is session-owned Staging (persistently mapped) and the region written is
        // fresh this drain cycle — no in-flight reader can see a partial window.
        let base = as_vk_buf(self.tape.as_ref())?
            .mapped_ptr()
            .ok_or_else(|| be("pager LUT tape is not persistently mapped"))?;
        unsafe {
            std::ptr::copy_nonoverlapping(
                window.as_ptr(),
                base.add(*tape_cursor * 4).cast::<u32>(),
                n_expert,
            );
        }
        let w = *tape_cursor as u32;
        *tape_cursor += n_expert;
        Ok(w)
    }

    fn pool_of(&self, buf_id: usize) -> Result<&Pool> {
        let (_, pool, ..) = self
            .regs
            .sources
            .get(&buf_id)
            .ok_or_else(|| be("moe pager: arena/lut lookup on an unregistered buffer"))?;
        Ok(&self.pools[*pool])
    }

    /// The arena buffer `buf_id`'s pool dispatches against (callers gate on [`Self::is_paged`]
    /// first — this errors on an unregistered buffer).
    pub fn arena(&self, buf_id: usize) -> Result<&dyn Buffer> {
        Ok(self.pool_of(buf_id)?.pager.arena_buffer())
    }

    /// `buf_id`'s pool arena's 64-bit `VkDeviceAddress` — the base the paged kernels scale the LUT
    /// slot index onto (`arena_addr + slot * slot_bytes`). Passed to the shader as a push constant.
    pub fn arena_addr(&self, buf_id: usize) -> Result<u64> {
        Ok(self.pool_of(buf_id)?.pager.arena_addr())
    }

    /// `buf_id`'s pool per-slot byte stride — the multiplier the paged kernels apply to the LUT
    /// slot index (see [`Self::arena_addr`]).
    pub fn slot_bytes(&self, buf_id: usize) -> Result<usize> {
        Ok(self.pool_of(buf_id)?.slot_bytes)
    }

    /// [`Self::arena`]'s LUT twin.
    pub fn lut(&self, buf_id: usize) -> Result<&dyn Buffer> {
        Ok(self.pool_of(buf_id)?.pager.lut_buffer())
    }

    /// Aggregate stats across every pool of `role` (the pool split is a capacity detail; the
    /// hit/miss story reads per role).
    pub fn stats(&self, role: Role) -> PagerStats {
        let mut agg = PagerStats::default();
        for p in self.pools.iter().filter(|p| p.role == role) {
            let s = p.pager.stats();
            agg.hits += s.hits;
            agg.misses += s.misses;
            agg.evictions += s.evictions;
        }
        agg
    }

    /// `paging.trace`: hand every pool's buffered trace events, and its host tier's, to the trace
    /// file. Called where the stats are printed, so the trace on disk covers what the printed
    /// counters cover. Every pool is flushed even after one fails; the first failure is returned
    /// the first time only, since a failed trace stays failed and this runs after every generation.
    pub fn flush_trace(&mut self) -> Result<()> {
        let pools = self
            .pools
            .iter_mut()
            .map(|p| (&mut p.pager, p.host.as_ref()));
        flush_traces(pools, &mut self.trace_failure_reported)
    }

    /// `paging.stats` (`INFR_PAGER_STATS=1`): print each pool's hit/miss/eviction counters. Called
    /// after generation finishes (see the CLI's bench/run/serve exit paths) — cheap enough to
    /// always compute, only printed when asked.
    pub fn print_stats_if_enabled(&self) {
        if !self.print_stats {
            return;
        }
        for p in &self.pools {
            let s = p.pager.stats();
            tracing::info!(
                "[moe pager] {}/{:.1}MB: {} fills={} slots={}",
                p.role.name(),
                p.slot_bytes as f64 / 1e6,
                stats_suffix(&s),
                p.pager.fills(),
                p.pager.n_slots(),
            );
            // The tier below, when there is one. Its READS are the line that matters: an arena miss
            // this absorbed never touched the disk, and nothing else here tells those two apart.
            if let Some(h) = &p.host {
                let hs = h.stats();
                tracing::info!(
                    "[moe pager]   host/{}: {} slots={} reads={} {:.2}GB from disk",
                    p.role.name(),
                    stats_suffix(&hs.pager),
                    h.n_slots(),
                    hs.reads,
                    hs.bytes_read as f64 / 1e9,
                );
            }
        }
    }

    /// Per-pool `(role, VRAM residency, host tier)` counters, in pool order — the MoE twin of
    /// [`DensePagerSession::pool_stats`], and for the same reason: a tier transition that never
    /// runs is indistinguishable from one that works without these.
    pub fn pool_stats(
        &self,
    ) -> Vec<(
        Role,
        PagerStats,
        Option<infr_core::hostpager::HostPagerStats>,
    )> {
        self.pools
            .iter()
            .map(|p| (p.role, p.pager.stats(), p.host.as_ref().map(|h| h.stats())))
            .collect()
    }
}

/// `VulkanBackend::moe_pager`'s field type — a `Mutex` since `stage_role` mutates the LRU/arena and
/// the adapter calls it from `execute_static` (`&VulkanBackend`, not `&mut`).
pub type MoePagerCell = Mutex<Option<MoePagerSession>>;
