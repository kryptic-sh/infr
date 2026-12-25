//! Whole-layer A/B streaming of one MoE layer through the pager ring halves.
//!
//! On a device whose staging ring is device-local host-visible (ReBAR or unified memory), a
//! `touch_all` prefill can write a whole layer's expert banks into one ring half and dispatch the
//! non-LUT expert kernels straight against that half's 64-bit address, alternating halves so the
//! CPU writes of layer `l+1` overlap the GPU's execution of layer `l`. A layer that does not fit
//! one half, or a ring that landed in host RAM, keeps the per-expert ring/LUT path.
//!
//! This path copies expert bytes straight into the mapped ring half and skips the per-expert
//! arena LRU bookkeeping (`begin_batch`, `touch_staged`, `request_fills`): the non-LUT kernels
//! read only the staging ring, so arena residency and the LUT tape are never consulted.

use super::*;

/// The placeholder identities of one paged MoE layer's role tensors, in dispatch order.
#[derive(Clone, Copy, Debug)]
pub struct LayerRoles {
    pub gate: usize,
    pub up: Option<usize>,
    pub down: usize,
}

/// One role's slice in a [`WholeLayerLayout`]: its registered expert bank, contiguous in the A/B
/// ring half at `offset` with per-expert byte stride `stride_bytes`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RoleSlot {
    pub buf_id: usize,
    pub offset: usize,
    pub stride_bytes: u32,
    pub n_expert: usize,
}

/// One whole MoE layer packed into an A/B ring half (see
/// [`MoePagerSession::whole_layer_layout`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WholeLayerLayout {
    pub gate: RoleSlot,
    pub up: Option<RoleSlot>,
    pub down: RoleSlot,
    pub total_bytes: usize,
}

/// The staged whole layer's per-role dispatch addresses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WholeLayerBank {
    pub gate: RoleBank,
    pub up: Option<RoleBank>,
    pub down: RoleBank,
}

/// One role bank's 64-bit base address and per-expert byte stride for the non-LUT kernels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RoleBank {
    pub addr: u64,
    pub stride_bytes: u32,
}

/// A role source as a layer layout sees it.
#[derive(Clone, Copy)]
struct RoleSrc {
    buf_id: usize,
    stride_bytes: usize,
    n_expert: usize,
}

/// Place one role source at `*next` inside a half of `ring_half_bytes`, or `None` when its stride
/// or size cannot be represented or it would not fit.
fn place(src: RoleSrc, next: &mut usize, ring_half_bytes: usize) -> Option<RoleSlot> {
    if src.n_expert == 0 || src.stride_bytes == 0 || !src.stride_bytes.is_multiple_of(4) {
        return None;
    }
    let stride_bytes = u32::try_from(src.stride_bytes).ok()?;
    let bytes = src.stride_bytes.checked_mul(src.n_expert)?;
    let offset = *next;
    *next = next.checked_add(bytes)?;
    (*next <= ring_half_bytes).then_some(RoleSlot {
        buf_id: src.buf_id,
        offset,
        stride_bytes,
        n_expert: src.n_expert,
    })
}

/// Pack one layer's role banks into one ring half. `None` when the ring is not device-local
/// (ReBAR/UMA) or the whole layer does not fit one half.
fn pack_layout(
    ring_device_local: bool,
    ring_half_bytes: usize,
    gate: RoleSrc,
    up: Option<RoleSrc>,
    down: RoleSrc,
) -> Option<WholeLayerLayout> {
    if !ring_device_local {
        return None;
    }
    let mut next = 0usize;
    let gate = place(gate, &mut next, ring_half_bytes)?;
    let up = match up {
        Some(src) => Some(place(src, &mut next, ring_half_bytes)?),
        None => None,
    };
    let down = place(down, &mut next, ring_half_bytes)?;
    Some(WholeLayerLayout {
        gate,
        up,
        down,
        total_bytes: next,
    })
}

impl MoePagerSession {
    /// Whether the staging ring landed in device-local host-visible memory, so whole-layer A/B
    /// prefill streaming can read a ring half directly on the GPU.
    pub fn layer_stream_enabled(&self) -> bool {
        self.ring_device_local
    }

    /// Whole-layer A/B prefill layers staged through the ring so far (tests/diagnostics).
    pub fn layer_stream_layers(&self) -> u64 {
        self.layer_stream_layers
    }

    /// Frozen per-(layer, role) LUT windows written to the tape so far. Stays `0` for a forward
    /// whose `touch_all` layers all took the non-LUT whole-layer A/B path.
    pub fn lut_windows(&self) -> u64 {
        self.lut_windows
    }

    fn role_src(&self, buf_id: usize, role: Role, n_expert: usize) -> Result<RoleSrc> {
        let (reg_role, _, src, n) = self
            .regs
            .sources
            .get(&buf_id)
            .ok_or_else(|| be("moe pager: whole-layer layout on an unregistered buffer"))?;
        if *reg_role != role {
            return Err(be(format!(
                "moe pager: whole-layer layout expected a {role:?} bank, got a {reg_role:?} one"
            )));
        }
        if *n as usize != n_expert {
            return Err(be(format!(
                "moe pager: whole-layer layout of {n_expert} experts on a {n}-expert layer"
            )));
        }
        Ok(RoleSrc {
            buf_id,
            stride_bytes: src.stride_bytes,
            n_expert,
        })
    }

    /// The layout of one whole MoE layer inside one A/B ring half, or `None` when the layer must
    /// take the existing per-expert ring/LUT path: the ring is not device-local (no ReBAR/UMA
    /// device-local host-visible staging), or the layer's role banks together exceed one half.
    pub fn whole_layer_layout(
        &self,
        roles: LayerRoles,
        n_expert: usize,
    ) -> Result<Option<WholeLayerLayout>> {
        let gate = self.role_src(roles.gate, Role::Gate, n_expert)?;
        let up = roles
            .up
            .map(|id| self.role_src(id, Role::Up, n_expert))
            .transpose()?;
        let down = self.role_src(roles.down, Role::Down, n_expert)?;
        Ok(pack_layout(
            self.ring_device_local,
            self.ring_half_bytes,
            gate,
            up,
            down,
        ))
    }

    /// Fill ring half `half` (0 or 1) with one whole layer's expert banks by direct CPU writes into
    /// the mapped ring, and return each role's dispatch address. The caller must have waited the
    /// recording that last read this half (the adapter rotates the stream first). `ExpertBytes::Mmap`
    /// banks are copied straight from their mapping; `ExpertBytes::Host` banks are read one expert
    /// at a time through the pool's host tier into the mapping, keeping host RAM bounded. No
    /// per-expert arena LRU bookkeeping runs here (`begin_batch`, `touch_staged`, `request_fills`):
    /// the kernels read this ring half only.
    pub fn stage_whole_layer(
        &mut self,
        half: usize,
        layout: &WholeLayerLayout,
    ) -> Result<WholeLayerBank> {
        if !self.ring_device_local {
            return Err(be(
                "moe pager: whole-layer A/B staging requires a device-local staging ring",
            ));
        }
        if half >= 2 {
            return Err(be(format!("moe pager: ring half {half} is not 0 or 1")));
        }
        if layout.total_bytes > self.ring_half_bytes {
            return Err(be(format!(
                "moe pager: a {}-byte layer does not fit a {}-byte ring half",
                layout.total_bytes, self.ring_half_bytes
            )));
        }
        let half_base = half
            .checked_mul(self.ring_half_bytes)
            .ok_or_else(|| be("moe pager: ring half offset overflows"))?;
        let (ring_ptr, ring_len) = {
            let ring = as_vk_buf(self.ring.as_ref())?;
            let ptr = ring
                .mapped_ptr()
                .ok_or_else(|| be("pager staging ring is not persistently mapped"))?;
            (ptr, ring.len_bytes())
        };
        if half_base
            .checked_add(layout.total_bytes)
            .is_none_or(|end| end > ring_len)
        {
            return Err(be(format!(
                "moe pager: layer region [{half_base}, {half_base}+{}) does not fit the \
                 {ring_len}-byte ring",
                layout.total_bytes
            )));
        }
        for slot in [Some(layout.gate), layout.up, Some(layout.down)]
            .into_iter()
            .flatten()
        {
            self.copy_role_to_ring(ring_ptr, half_base, slot)?;
        }
        let base_addr = self
            .ring_addr
            .checked_add(half_base as u64)
            .ok_or_else(|| be("moe pager: ring address overflows"))?;
        let bank = |slot: RoleSlot| -> Result<RoleBank> {
            Ok(RoleBank {
                addr: base_addr
                    .checked_add(slot.offset as u64)
                    .ok_or_else(|| be("moe pager: role address overflows"))?,
                stride_bytes: slot.stride_bytes,
            })
        };
        let gate = bank(layout.gate)?;
        let up = layout.up.as_ref().map(|s| bank(*s)).transpose()?;
        let down = bank(layout.down)?;
        self.layer_stream_layers += 1;
        Ok(WholeLayerBank { gate, up, down })
    }

    /// Copy one role's registered bank into the ring mapping at `half_base + slot.offset`.
    fn copy_role_to_ring(&self, ring_ptr: *mut u8, half_base: usize, slot: RoleSlot) -> Result<()> {
        let (_, pool, src, n) = self
            .regs
            .sources
            .get(&slot.buf_id)
            .ok_or_else(|| be("moe pager: whole-layer staging on an unregistered buffer"))?;
        if *n as usize != slot.n_expert || src.stride_bytes != slot.stride_bytes as usize {
            return Err(be(
                "moe pager: whole-layer layout does not match the registered expert source",
            ));
        }
        let stride = slot.stride_bytes as usize;
        let total = stride
            .checked_mul(slot.n_expert)
            .ok_or_else(|| be("moe pager: whole-layer role bank size overflows"))?;
        let at = half_base
            .checked_add(slot.offset)
            .ok_or_else(|| be("moe pager: whole-layer role offset overflows"))?;
        if at
            .checked_add(total)
            .is_none_or(|end| end > self.ring.len_bytes())
        {
            return Err(be(
                "moe pager: whole-layer role bank exceeds the staging ring",
            ));
        }
        // SAFETY: `[at, at + total)` lies inside the persistently mapped ring (checked above), is
        // the half's own region the caller waited for (see `stage_whole_layer`), and the session
        // lock keeps other CPU writers out. The GPU reads only after the caller submits the
        // recording made after this call, and this half's previous recording completed.
        let dst = unsafe { std::slice::from_raw_parts_mut(ring_ptr.add(at), total) };
        match &src.bytes {
            ExpertBytes::Mmap(bank) => {
                let bank = expert_bytes(bank);
                let src = bank.get(..total).ok_or_else(|| {
                    be(format!(
                        "moe pager: a {}-expert bank of {stride} bytes per expert is longer than \
                         its {}-byte source",
                        slot.n_expert,
                        bank.len()
                    ))
                })?;
                // SAFETY: `dst` is `total` writable bytes in the ring mapping and `src` is `total`
                // bytes in another host mapping; neither overlaps the other.
                unsafe { copy_to_mapped(src, dst.as_mut_ptr(), STAGE_PAR_MIN, STAGE_CHUNK) };
            }
            ExpertBytes::Host => {
                let host = self.pools[*pool]
                    .host
                    .as_ref()
                    .ok_or_else(|| be("moe pager: a host-backed bank has no host tier"))?;
                for lid in 0..slot.n_expert {
                    let id = src.layer_base + lid as u32;
                    let at = lid * stride;
                    host.fill(id, &mut dst[at..at + stride]).map_err(|e| {
                        be(format!("moe pager: whole-layer read of expert {id}: {e}"))
                    })?;
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn src(buf_id: usize, stride_bytes: usize, n_expert: usize) -> RoleSrc {
        RoleSrc {
            buf_id,
            stride_bytes,
            n_expert,
        }
    }

    #[test]
    fn whole_layer_layout_packs_role_banks_contiguously_into_one_half() {
        let layout = pack_layout(true, 96, src(1, 8, 4), Some(src(2, 8, 4)), src(3, 8, 4))
            .expect("a whole layer exactly filling one half");
        assert_eq!(layout.gate.offset, 0);
        assert_eq!(layout.up.expect("split up role").offset, 32);
        assert_eq!(layout.down.offset, 64);
        assert_eq!(layout.total_bytes, 96);
        assert_eq!(layout.gate.stride_bytes, 8);
        assert_eq!(layout.down.n_expert, 4);
    }

    #[test]
    fn whole_layer_layout_handles_a_fused_gate_up_bank() {
        let layout =
            pack_layout(true, 64, src(1, 8, 4), None, src(2, 8, 4)).expect("a fused layer");
        assert!(layout.up.is_none());
        assert_eq!(layout.down.offset, 32);
        assert_eq!(layout.total_bytes, 64);
    }

    #[test]
    fn whole_layer_layout_rejects_a_layer_that_does_not_fit_one_half() {
        assert!(pack_layout(true, 95, src(1, 8, 4), Some(src(2, 8, 4)), src(3, 8, 4)).is_none());
    }

    #[test]
    fn whole_layer_layout_requires_a_device_local_ring() {
        assert!(pack_layout(false, 1024, src(1, 8, 4), Some(src(2, 8, 4)), src(3, 8, 4)).is_none());
    }

    #[test]
    fn whole_layer_layout_rejects_unusable_strides_and_bank_sizes() {
        // A stride off the 4-byte word grid, zero experts, a stride past u32, and a bank total
        // that overflows.
        assert!(pack_layout(true, usize::MAX, src(1, 3, 4), None, src(2, 4, 1)).is_none());
        assert!(pack_layout(true, usize::MAX, src(1, 4, 0), None, src(2, 4, 1)).is_none());
        assert!(
            pack_layout(
                true,
                usize::MAX,
                src(1, u32::MAX as usize + 4, 1),
                None,
                src(2, 4, 1)
            )
            .is_none()
        );
        assert!(
            pack_layout(
                true,
                usize::MAX,
                src(1, 8, usize::MAX / 4 + 1),
                None,
                src(2, 4, 1)
            )
            .is_none()
        );
    }
}
