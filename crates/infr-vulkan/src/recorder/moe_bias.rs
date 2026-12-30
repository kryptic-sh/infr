//! The `Recorder`'s dispatches for the routed experts' biases: `Activation::SwigluOai` with the
//! per-expert gate and up biases, the expert sums with the down bias, and the bucket scatter that
//! names each packed row's expert for them.

use infr_core::graph::{SWIGLU_OAI_ALPHA, SWIGLU_OAI_LIMIT};

use super::*;

/// The gate and up projections an activation reads.
#[derive(Clone, Copy)]
pub enum GateUp<'a> {
    /// Separate `[rows, nff]` buffers.
    Split(&'a dyn Buffer, &'a dyn Buffer),
    /// One `[rows, 2 * nff]` buffer, the gate half of each row first.
    Fused(&'a dyn Buffer),
}

/// The per-expert biases an activation adds: `gate` and `up` are `[n_expert, nff]`, and
/// `row_expert` names the expert of each row. With neither bias, `row_expert` is not read.
#[derive(Clone, Copy)]
pub struct ActBias<'a> {
    pub gate: Option<&'a dyn Buffer>,
    pub up: Option<&'a dyn Buffer>,
    pub row_expert: Option<&'a dyn Buffer>,
}

/// The Q8 buffers a fused activation quantizes its output into (`quant_q8`'s).
#[derive(Clone, Copy)]
pub struct Q8Out<'a> {
    pub qa: &'a dyn Buffer,
    pub dact: &'a dyn Buffer,
    pub sact: &'a dyn Buffer,
}

/// The down bias of an expert sum: `bias` is `[n_expert, ne]` and `ids` the `[rows, n_used]`
/// selection `moe_topk` wrote.
#[derive(Clone, Copy)]
pub struct DownBias<'a> {
    pub bias: &'a dyn Buffer,
    pub ids: &'a dyn Buffer,
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl<'a> Recorder<'a> {
    /// `Activation::SwigluOai` over `rows` rows of `nff` elements into `y`, the expert biases
    /// added first (the `swiglu_oai_mul*` builds of `silu_mul.comp` / `silu_mul_fused.comp`).
    /// With `q8` the output is also quantized in the same dispatch, and the caller guarantees
    /// `nff % 32 == 0`.
    pub fn swiglu_oai_mul(
        &self,
        gate_up: GateUp<'_>,
        bias: ActBias<'_>,
        y: &dyn Buffer,
        q8: Option<Q8Out<'_>>,
        rows: usize,
        nff: usize,
    ) -> Result<()> {
        let n = rows * nff;
        let has = [bias.gate.is_some(), bias.up.is_some()];
        let unused = self.be.unused_binding()?;
        if (has[0] || has[1]) && bias.row_expert.is_none() {
            return Err(be(
                "vulkan recorder: swiglu_oai_mul has expert biases and no expert per row",
            ));
        }
        // The split builds count elements and take the row width; the fused ones count rows.
        let fused = matches!(gate_up, GateUp::Fused(_));
        let count = if fused { rows } else { n };
        let mut binds = Vec::with_capacity(9);
        match gate_up {
            GateUp::Split(gate, up) => binds.extend([Self::vkb(gate), Self::vkb(up)]),
            GateUp::Fused(gu) => binds.push(Self::vkb(gu)),
        }
        binds.extend([
            Self::vkb(bias.gate.unwrap_or(unused)),
            Self::vkb(bias.up.unwrap_or(unused)),
            Self::vkb(bias.row_expert.unwrap_or(unused)),
            Self::vkb(y),
        ]);
        let mut push = [0u8; 24];
        push[0..4].copy_from_slice(&(count as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(nff as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&u32::from(has[0]).to_ne_bytes());
        push[12..16].copy_from_slice(&u32::from(has[1]).to_ne_bytes());
        push[16..20].copy_from_slice(&SWIGLU_OAI_ALPHA.to_ne_bytes());
        push[20..24].copy_from_slice(&SWIGLU_OAI_LIMIT.to_ne_bytes());
        let groups = (n as u32).div_ceil(64);
        // Each build is bound beside its own dispatch: the quantizing ones pin the subgroup
        // width their block sums are taken at, the plain ones use no subgroup op.
        match q8 {
            None => {
                let (name, spv) = if fused {
                    (
                        "swiglu_oai_mul_fused",
                        crate::kernels::swiglu_oai_mul_fused_spv(),
                    )
                } else {
                    ("swiglu_oai_mul", crate::kernels::swiglu_oai_mul_spv())
                };
                let k = self.be.kernel(name, spv, binds.len(), 24);
                self.neutral();
                self.dispatch_wide(k, &binds, 1, &push, groups);
            }
            Some(q) => {
                binds.extend([Self::vkb(q.qa), Self::vkb(q.dact), Self::vkb(q.sact)]);
                let (name, spv) = if fused {
                    (
                        "swiglu_oai_mul_fused_q8",
                        crate::kernels::swiglu_oai_mul_fused_q8_spv(),
                    )
                } else {
                    ("swiglu_oai_mul_q8", crate::kernels::swiglu_oai_mul_q8_spv())
                };
                let k = self
                    .be
                    .kernel_params(name, spv, binds.len(), 24, self.wg64_q8_params());
                self.rounds_tail(Rounds::ActInt8(Q8_PLAIN), Outputs::RESULT_THEN_Q8);
                self.dispatch_wide(k, &binds, 4, &push, groups);
            }
        }
        Ok(())
    }

    /// [`Self::swiglu_oai_mul`] with fused two-code `quant_q8_lo` output (`-DSWIGLU_OAI -DQ8
    /// -DACT_LO`). Caller guarantees `nff % 32 == 0`.
    #[expect(
        clippy::too_many_arguments,
        reason = "gate/up, bias, outputs, and shape"
    )]
    pub fn swiglu_oai_mul_q8_lo(
        &self,
        gate_up: GateUp<'_>,
        bias: ActBias<'_>,
        y: &dyn Buffer,
        q8: Q8Out<'_>,
        qlo: &dyn Buffer,
        slo: &dyn Buffer,
        rows: usize,
        nff: usize,
    ) -> Result<()> {
        let n = rows * nff;
        let has = [bias.gate.is_some(), bias.up.is_some()];
        let unused = self.be.unused_binding()?;
        if (has[0] || has[1]) && bias.row_expert.is_none() {
            return Err(be(
                "vulkan recorder: swiglu_oai_mul_q8_lo has expert biases and no expert per row",
            ));
        }
        let fused = matches!(gate_up, GateUp::Fused(_));
        let count = if fused { rows } else { n };
        let mut binds = Vec::with_capacity(11);
        match gate_up {
            GateUp::Split(gate, up) => binds.extend([Self::vkb(gate), Self::vkb(up)]),
            GateUp::Fused(gu) => binds.push(Self::vkb(gu)),
        }
        binds.extend([
            Self::vkb(bias.gate.unwrap_or(unused)),
            Self::vkb(bias.up.unwrap_or(unused)),
            Self::vkb(bias.row_expert.unwrap_or(unused)),
            Self::vkb(y),
            Self::vkb(q8.qa),
            Self::vkb(q8.dact),
            Self::vkb(q8.sact),
            Self::vkb(qlo),
            Self::vkb(slo),
        ]);
        let mut push = [0u8; 24];
        push[0..4].copy_from_slice(&(count as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(nff as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&u32::from(has[0]).to_ne_bytes());
        push[12..16].copy_from_slice(&u32::from(has[1]).to_ne_bytes());
        push[16..20].copy_from_slice(&SWIGLU_OAI_ALPHA.to_ne_bytes());
        push[20..24].copy_from_slice(&SWIGLU_OAI_LIMIT.to_ne_bytes());
        let groups = (n as u32).div_ceil(64);
        let (name, spv) = if fused {
            (
                "swiglu_oai_mul_fused_q8_lo",
                crate::kernels::swiglu_oai_mul_fused_q8_lo_spv(),
            )
        } else {
            (
                "swiglu_oai_mul_q8_lo",
                crate::kernels::swiglu_oai_mul_q8_lo_spv(),
            )
        };
        let k = self
            .be
            .kernel_params(name, spv, binds.len(), 24, self.wg64_q8_params());
        self.rounds_tail(Rounds::ActInt8(Q8_TWO_CODE), Outputs::RESULT_THEN_Q8_LO);
        self.dispatch_wide(k, &binds, 6, &push, groups);
        Ok(())
    }

    /// [`Self::moe_bucket_scatter`] without a down scale, also writing each packed row's expert
    /// into `bucket_ids` (`moe_bucket_scatter.comp`'s `-DBUCKET_IDS`).
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub fn moe_bucket_scatter_ids(
        &self,
        tok_ids: &dyn Buffer,
        tok_wts: &dyn Buffer,
        offsets: &dyn Buffer,
        fill: &dyn Buffer,
        bucket_rows: &dyn Buffer,
        bucket_wts: &dyn Buffer,
        inv_pos: &dyn Buffer,
        bucket_ids: &dyn Buffer,
        dscale: Option<&dyn Buffer>,
        n_pairs: usize,
        n_used: usize,
    ) {
        let (name, spv): (_, _) = match dscale {
            Some(_) => (
                "moe_bucket_scatter_scaled_ids",
                crate::kernels::moe_bucket_scatter_scaled_ids_spv(),
            ),
            None => (
                "moe_bucket_scatter_ids",
                crate::kernels::moe_bucket_scatter_ids_spv(),
            ),
        };
        let nb = if dscale.is_some() { 9 } else { 8 };
        let k = self.be.kernel(name, spv, nb, 8);
        let mut push = [0u8; 8];
        push[0..4].copy_from_slice(&(n_pairs as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(n_used as u32).to_ne_bytes());
        let mut bufs = vec![Self::vkb(tok_ids), Self::vkb(tok_wts), Self::vkb(offsets)];
        if let Some(ds) = dscale {
            bufs.push(Self::vkb(ds));
        }
        bufs.extend_from_slice(&[
            Self::vkb(fill),
            Self::vkb(bucket_rows),
            Self::vkb(bucket_wts),
            Self::vkb(inv_pos),
            Self::vkb(bucket_ids),
        ]);
        self.neutral();
        self.dispatch_wide(k, &bufs, 5, &push, (n_pairs as u32).div_ceil(64));
    }

    /// [`Self::moe_scatter_reduce`] (or, with `residual` and its `dst_is_a`,
    /// [`Self::moe_scatter_reduce_res`]) with each assignment's down output biased.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub fn moe_scatter_reduce_bias(
        &self,
        y_all: &dyn Buffer,
        bucket_wts: &dyn Buffer,
        inv_pos: &dyn Buffer,
        down: DownBias<'_>,
        residual: Option<(&dyn Buffer, bool)>,
        dst: &dyn Buffer,
        rows: usize,
        ne: usize,
        n_used: usize,
    ) {
        let (name, spv) = match residual {
            None => (
                "moe_scatter_reduce_bias",
                crate::kernels::moe_scatter_reduce_bias_spv(),
            ),
            Some(_) => (
                "moe_scatter_reduce_bias_res",
                crate::kernels::moe_scatter_reduce_bias_res_spv(),
            ),
        };
        let mut push = [0u8; 20];
        push[0..4].copy_from_slice(&(rows as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(ne as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(n_used as u32).to_ne_bytes());
        let mut binds = vec![
            Self::vkb(y_all),
            Self::vkb(bucket_wts),
            Self::vkb(inv_pos),
            Self::vkb(down.ids),
            Self::vkb(down.bias),
        ];
        let push_len = if let Some((res, dst_is_a)) = residual {
            binds.push(Self::vkb(res));
            push[16..20].copy_from_slice(&u32::from(dst_is_a).to_ne_bytes());
            20
        } else {
            16
        };
        binds.push(Self::vkb(dst));
        let k = self.be.kernel(name, spv, binds.len(), push_len as u32);
        self.neutral();
        self.dispatch_wide(
            k,
            &binds,
            1,
            &push[..push_len],
            ((rows * ne) as u32).div_ceil(64),
        );
    }

    /// [`Self::moe_accumulate`] (or, with `residual` and its `dst_is_a`,
    /// [`Self::moe_accumulate_res`]) with each slot's down output biased.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant, and what sizes the grid"
    )]
    pub fn moe_accumulate_bias(
        &self,
        y: &dyn Buffer,
        wts: &dyn Buffer,
        down: DownBias<'_>,
        residual: Option<(&dyn Buffer, bool)>,
        dst: &dyn Buffer,
        ne: usize,
        n_used: usize,
        rows: usize,
    ) {
        let (name, spv) = match residual {
            None => (
                "moe_accumulate_bias",
                crate::kernels::moe_accumulate_bias_spv(),
            ),
            Some(_) => (
                "moe_accumulate_bias_res",
                crate::kernels::moe_accumulate_bias_res_spv(),
            ),
        };
        let mut push = [0u8; 16];
        push[0..4].copy_from_slice(&(ne as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(n_used as u32).to_ne_bytes());
        let mut binds = vec![
            Self::vkb(y),
            Self::vkb(wts),
            Self::vkb(down.ids),
            Self::vkb(down.bias),
        ];
        let push_len = if let Some((res, dst_is_a)) = residual {
            binds.push(Self::vkb(res));
            push[12..16].copy_from_slice(&u32::from(dst_is_a).to_ne_bytes());
            16
        } else {
            12
        };
        binds.push(Self::vkb(dst));
        let k = self.be.kernel(name, spv, binds.len(), push_len as u32);
        self.neutral();
        self.dispatch3(
            k,
            &binds,
            1,
            &push[..push_len],
            (ne as u32).div_ceil(256),
            rows as u32,
            1,
        );
    }
}
