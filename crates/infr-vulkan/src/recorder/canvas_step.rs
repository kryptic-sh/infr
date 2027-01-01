//! `Recorder`'s DiffusionGemma canvas step: the `dg_canvas_step.comp` dispatch
//! (`Backend::canvas_step`).

use super::*;
use infr_core::eb_step::{CanvasStepBufs, MAX_ROWS, STATE_WORDS, StepParams};

impl Recorder<'_> {
    /// One entropy-bound canvas step (docs/models/diffusion-gemma.md,
    /// [`Backend::canvas_step`](infr_core::backend::Backend::canvas_step)): the acceptance over
    /// the `rows`-row canvas, the renoise choice, the canvas update and the stop test, in one
    /// 256-thread workgroup (thread `t` owns row `t`). The arithmetic, and why it is arithmetic
    /// this kernel can take: [`infr_core::eb_step`].
    ///
    /// Every per-row buffer holds at least `rows` four-byte words and the state pair at least
    /// [`STATE_WORDS`]: the kernel reads and writes exactly that, so a buffer shorter than its
    /// part is refused here rather than read past.
    pub fn canvas_step(&self, bufs: &CanvasStepBufs<'_>, params: &StepParams) -> Result<()> {
        let rows = params.rows;
        if !(1..=MAX_ROWS).contains(&rows) {
            return Err(be(format!(
                "canvas_step: a canvas of {rows} rows is outside the kernel's 1..={MAX_ROWS}"
            )));
        }
        for (what, buf) in [
            ("entropy", bufs.entropy),
            ("argmax", bufs.argmax),
            ("sampled", bufs.sampled),
            ("renoise", bufs.renoise),
            ("prev_argmax", bufs.prev_argmax),
            ("canvas_out", bufs.canvas_out),
            ("accepted", bufs.accepted),
        ] {
            let need = rows * 4;
            if buf.len_bytes() < need {
                return Err(be(format!(
                    "canvas_step: {what} holds {} bytes, {need} needed for {rows} rows",
                    buf.len_bytes()
                )));
            }
        }
        for (what, buf) in [("state_in", bufs.state_in), ("state_out", bufs.state_out)] {
            let need = STATE_WORDS * 4;
            if buf.len_bytes() < need {
                return Err(be(format!(
                    "canvas_step: {what} holds {} bytes, {need} needed for the state",
                    buf.len_bytes()
                )));
            }
        }
        let k = self.be.kernel(
            "dg_canvas_step",
            crate::kernels::dg_canvas_step_spv(),
            9,
            16,
        );
        let mut push = [0u8; 16];
        push[0..4].copy_from_slice(&(rows as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(params.stability_threshold as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&params.bound.to_ne_bytes());
        push[12..16].copy_from_slice(&params.confidence_threshold.to_ne_bytes());
        // Tag the dispatch as plumbing in the precision log (`Recorder::neutral`): the kernel
        // does no matrix or attention arithmetic and rounds nothing, so it has no precision
        // descriptor to declare.
        self.neutral();
        self.dispatch3(
            k,
            &[
                Self::vkb(bufs.entropy),
                Self::vkb(bufs.argmax),
                Self::vkb(bufs.sampled),
                Self::vkb(bufs.renoise),
                Self::vkb(bufs.prev_argmax),
                Self::vkb(bufs.state_in),
                Self::vkb(bufs.state_out),
                Self::vkb(bufs.canvas_out),
                Self::vkb(bufs.accepted),
            ],
            3,
            &push,
            1,
            1,
            1,
        );
        Ok(())
    }
}
