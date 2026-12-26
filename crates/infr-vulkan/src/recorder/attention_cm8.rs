//! The flash prefill attention on 8x8x16 cooperative matrices (`attn_flash_cm8`).

use super::attention_prefill::{PREFILL_TILE_PUSH_BYTES, prefill_tile_push};
use super::*;

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl VulkanBackend {
    /// The `attn_flash_cm8` pipeline of an op's shape, and the query rows its workgroup holds;
    /// `None` for a head dim it has no build for.
    fn attn_cm8_kernel(&self, nh: usize, nkv: usize, hd: usize) -> Option<(ComputeKernel, usize)> {
        let gqa = crate::kernels::attn_gqa_heads(self.tuning().attn_nc_fa_gqa_heads, nh, nkv);
        let (name, spv, rows) = crate::kernels::attn_flash_cm8_spv(hd, gqa)?;
        let push = PREFILL_TILE_PUSH_BYTES as u32;
        let k = self.kernel_sg(name, spv, 4, push, crate::caps::CM8_SUBGROUP);
        Some((k, rows))
    }

    /// Whether `attn_flash_cm8` takes the prefill of this shape: [`Self::attn_cm8_ready`], a build
    /// for the head dim, shared memory for it, and a pipeline the driver made. The pipeline is the
    /// one the op then dispatches, so asking costs nothing, and a driver that verified the layout
    /// but refuses the kernel (its workgroup or subgroup limits, or an error of its own) keeps
    /// `attn_nc_fa` instead of failing the forward. A refused build is not tried again.
    pub(crate) fn attn_cm8_takes(&self, nh: usize, nkv: usize, hd: usize) -> bool {
        if !(self.attn_cm8_ready()
            && crate::kernels::flash_cm8_admits(hd, self.max_shared_memory_bytes()))
        {
            return false;
        }
        let gqa = crate::kernels::attn_gqa_heads(self.tuning().attn_nc_fa_gqa_heads, nh, nkv);
        let Some((name, ..)) = crate::kernels::attn_flash_cm8_spv(hd, gqa) else {
            return false;
        };
        let refused = || {
            self.shared
                .cm8_refused
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
        };
        if refused().contains(&name) {
            return false;
        }
        let Some((k, _)) = self.attn_cm8_kernel(nh, nkv, hd) else {
            return false;
        };
        if k.pipeline == vk::Pipeline::null() {
            tracing::warn!(
                "[infr] attn_flash.cm8: the driver refused {name} ({}); its prefill attention \
                 stays on attn_nc_fa",
                self.build_error(&k)
            );
            refused().push(name);
            return false;
        }
        true
    }
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl Recorder<'_> {
    /// [`Recorder::attention_prefill_nc_fa`] on 8x8x16 f16 cooperative matrices
    /// (`attn_flash_cm8.comp`), for head dims 128 and 256: the same arguments, masks, ring caches
    /// and unpadded `q` and `attn`, with probabilities rounded to f16 on their way into P·V, as
    /// the other cooperative-matrix flash kernels round them. A workgroup takes
    /// `attn_nc_fa.gqa_heads` heads of one kv group; every build folds a row at the same
    /// keys. The caller asks `VulkanBackend::attn_cm8_takes` first: the kernel reads accumulator
    /// elements by the layout the probe verified.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub fn attention_prefill_cm8(
        &self,
        q: &dyn Buffer,
        kc: &dyn Buffer,
        vc: &dyn Buffer,
        attn: &dyn Buffer,
        rows: usize,
        kv_len: usize,
        nh: usize,
        nkv: usize,
        hd: usize,
        pos: usize,
        window: usize,
        scale: f32,
        cap: usize,
    ) {
        let gqa = crate::kernels::attn_gqa_heads(self.tuning().attn_nc_fa_gqa_heads, nh, nkv);
        let (k, bm) = self
            .be
            .attn_cm8_kernel(nh, nkv, hd)
            .expect("attention_prefill_cm8: head dim 128 or 256");
        let p = prefill_tile_push(rows, kv_len, nh, nkv, hd, pos, window, scale, cap);
        // One workgroup per (query tile, group of gqa heads), reading only `gl_WorkGroupID`. The
        // float tile's prior is pessimistic for a matrix unit.
        let groups = (rows.div_ceil(bm / gqa) * (nh / gqa)) as u32;
        if rows > 1 {
            self.work_next(
                crate::work::Family::FloatTile,
                4 * rows as u64 * kv_len as u64 * hd as u64 * nh as u64,
                crate::work::Split::Flat,
            );
        }
        self.math(om::attn_flash_cm8(hd));
        self.dispatch(
            k,
            &[Self::vkb(q), Self::vkb(kc), Self::vkb(vc), Self::vkb(attn)],
            1,
            &p,
            groups,
        );
    }
}
