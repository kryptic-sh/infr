//! The `Recorder`'s standalone activation and per-layer n-gram embedding gate ops
//! (`Op::Silu`, `Op::PleGate`).

use super::*;

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl<'a> Recorder<'a> {
    /// Elementwise SiLU activation (`silu.comp`, `Op::Silu`): `dst[i] = x[i] / (1 + exp(-x[i]))`.
    /// In-place safe — bind `x == dst`.
    pub fn silu(&self, x: &dyn Buffer, dst: &dyn Buffer, n: u32) {
        if n == 0 {
            return;
        }
        let k = self.be.kernel("silu", crate::kernels::silu_spv(), 2, 4);
        let push = n.to_ne_bytes();
        self.neutral();
        self.dispatch_wide(
            k,
            &[Self::vkb(x), Self::vkb(dst)],
            1,
            &push,
            n.div_ceil(256),
        );
    }

    /// Elementwise squared ReLU activation (`relu_squared.comp`, `Op::ReluSquared`):
    /// `dst[i] = max(x[i], 0)^2`. In-place safe — bind `x == dst`.
    pub fn relu_squared(&self, x: &dyn Buffer, dst: &dyn Buffer, n: u32) {
        if n == 0 {
            return;
        }
        let k = self
            .be
            .kernel("relu_squared", crate::kernels::relu_squared_spv(), 2, 4);
        let push = n.to_ne_bytes();
        self.neutral();
        self.dispatch_wide(
            k,
            &[Self::vkb(x), Self::vkb(dst)],
            1,
            &push,
            n.div_ceil(256),
        );
    }

    /// Fused squared ReLU + Q8 activation quantizer (`relu_squared.comp -DQ8`): writes both
    /// `dst` (`f32`) and `(qa, dact, sact)` in one dispatch. Caller guarantees `n % 32 == 0`.
    pub fn relu_squared_q8(
        &self,
        x: &dyn Buffer,
        dst: &dyn Buffer,
        qa: &dyn Buffer,
        dact: &dyn Buffer,
        sact: &dyn Buffer,
        n: usize,
    ) {
        debug_assert!(n.is_multiple_of(32), "relu_squared_q8 requires n % 32 == 0");
        if n == 0 {
            return;
        }
        let k = self.be.kernel_sg(
            "relu_squared_q8",
            crate::kernels::relu_squared_q8_spv(),
            5,
            4,
            32,
        );
        let push = (n as u32).to_ne_bytes();
        self.rounds_tail(Rounds::ActInt8(Q8_PLAIN), Outputs::RESULT_THEN_Q8);
        self.dispatch_wide(
            k,
            &[
                Self::vkb(x),
                Self::vkb(dst),
                Self::vkb(qa),
                Self::vkb(dact),
                Self::vkb(sact),
            ],
            4,
            &push,
            (n as u32).div_ceil(64),
        );
    }

    /// Per-layer n-gram hash embedding gate (`ple_gate.comp`, `Op::PleGate`): single-pass
    /// coalesced `vec4` + subgroup-reduction kernel, one workgroup per `(row, hc)`.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub fn ple_gate(
        &self,
        key: &dyn Buffer,
        query: &dyn Buffer,
        value: &dyn Buffer,
        hc_scale: Option<&dyn Buffer>,
        valid: Option<&dyn Buffer>,
        dst: &dyn Buffer,
        rows: u32,
        hc: u32,
        n_embd: u32,
        copysign: bool,
    ) -> Result<()> {
        let total_rh = rows.checked_mul(hc).ok_or_else(|| {
            be(format!(
                "ple_gate: {rows} x {hc} exceeds ple_gate.comp's u32 workgroup index"
            ))
        })?;
        total_rh.checked_mul(n_embd).ok_or_else(|| {
            be(format!(
                "ple_gate: {rows} x {hc} x {n_embd} elements exceed ple_gate.comp's u32 element index"
            ))
        })?;
        if total_rh == 0 || n_embd == 0 {
            return Ok(());
        }
        let flags = u32::from(copysign)
            | (u32::from(hc_scale.is_some()) << 1)
            | (u32::from(valid.is_some()) << 2);
        let inv_sqrt = 1.0f32 / (n_embd as f32).sqrt();
        let k = self
            .be
            .kernel_sg("ple_gate", crate::kernels::ple_gate_spv(), 6, 20, 32);
        let mut push = [0u8; 20];
        push[0..4].copy_from_slice(&rows.to_ne_bytes());
        push[4..8].copy_from_slice(&hc.to_ne_bytes());
        push[8..12].copy_from_slice(&n_embd.to_ne_bytes());
        push[12..16].copy_from_slice(&flags.to_ne_bytes());
        push[16..20].copy_from_slice(&inv_sqrt.to_ne_bytes());
        let hs = hc_scale.unwrap_or(key);
        let val = valid.unwrap_or(key);
        self.neutral();
        self.dispatch_wide(
            k,
            &[
                Self::vkb(key),
                Self::vkb(query),
                Self::vkb(value),
                Self::vkb(hs),
                Self::vkb(val),
                Self::vkb(dst),
            ],
            1,
            &push,
            total_rh,
        );
        Ok(())
    }
}
