//! Which tensors the MoE session pages and which were promoted to resident buffers: the
//! registration table, the weight aliases and the commit that moves a layer from one to the other.

use super::*;

/// [`MoePagerSession`]'s per-tensor registration table and the per-pool expert counts derived from
/// it. Pure bookkeeping — no device, no buffers — so the promotion path's register/take-back
/// arithmetic is testable without a GPU (see `commit_promotion`).
pub(in crate::pager) struct Registrations {
    /// `buffer_identity(placeholder)` -> (role, pool index, this layer's expert source, its expert
    /// count — what `stage_role` checks a routed id against), for every PAGED `_exps` tensor. A
    /// non-paged layer's gate/up/down buffer is never registered here — the adapter's lookup
    /// simply misses and falls through to the ordinary resident-weight path.
    pub(in crate::pager) sources: HashMap<usize, (Role, usize, ExpertSource, u32)>,
    /// Per pool: how many experts are registered into it — the experts of every layer
    /// [`MoePagerSession::register`] placed there. A pool with a slot for each of them never
    /// displaces one block to admit another (see [`MoePagerSession::request_fills`]).
    pub(in crate::pager) registered: Vec<usize>,
}

impl Registrations {
    pub(in crate::pager) fn new(n_pools: usize) -> Self {
        Self {
            sources: HashMap::new(),
            registered: vec![0; n_pools],
        }
    }

    /// Record `buf_id` as `pool`'s, giving back the experts an earlier registration of the same
    /// tensor held.
    pub(in crate::pager) fn insert(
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
    pub(in crate::pager) fn unregister_layer(&mut self, buf_ids: &[usize]) {
        for &buf_id in buf_ids {
            if let Some((_, pool, _, n)) = self.sources.remove(&buf_id) {
                self.registered[pool] -= n as usize;
            }
        }
    }

    /// Every registered role of one layer, as `(buf_id, role, source, n_expert)`, in `buf_ids`
    /// order. A tensor named twice in `buf_ids` (a fused gate_up bank binds the same placeholder to
    /// `gate_exps` and `up_exps`) appears once: the session registered it once.
    pub(in crate::pager) fn layer_banks(
        &self,
        buf_ids: &[usize],
    ) -> Vec<(usize, Role, ExpertSource, usize)> {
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
pub(in crate::pager) fn commit_promotion(
    aliases: &mut WeightAliases,
    regs: &mut Registrations,
    buf_ids: &[usize],
    resident: Result<Vec<(usize, Box<dyn Buffer>)>>,
) -> Result<()> {
    aliases.install(resident?);
    regs.unregister_layer(buf_ids);
    Ok(())
}
