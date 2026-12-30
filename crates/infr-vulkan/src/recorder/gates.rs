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

    /// Activation sparsity (`gaussian_topk.comp`, `Op::GaussianTopk`): per-row mean/sample-std
    /// threshold `dst[r, i] = max(x[r, i] - (mean + std * std_mul), 0)`. One workgroup per row;
    /// in-place safe (`x == dst`).
    pub fn gaussian_topk(
        &self,
        x: &dyn Buffer,
        dst: &dyn Buffer,
        rows: u32,
        dim: u32,
        std_mul: f32,
    ) -> Result<()> {
        if dim < 2 || !std_mul.is_finite() {
            return Err(be(format!(
                "gaussian_topk: dim ({dim}) must be >= 2 and std_mul ({std_mul}) must be finite"
            )));
        }
        rows.checked_mul(dim).ok_or_else(|| {
            be(format!(
                "gaussian_topk: {rows} x {dim} exceeds gaussian_topk.comp's u32 element index"
            ))
        })?;
        if rows == 0 {
            return Ok(());
        }
        let k = self.be.kernel_params(
            "gaussian_topk",
            crate::kernels::gaussian_topk_spv(),
            2,
            12,
            self.wg256_params(),
        );
        let mut push = [0u8; 12];
        push[0..4].copy_from_slice(&rows.to_ne_bytes());
        push[4..8].copy_from_slice(&dim.to_ne_bytes());
        push[8..12].copy_from_slice(&std_mul.to_ne_bytes());
        self.neutral();
        self.dispatch_wide(k, &[Self::vkb(x), Self::vkb(dst)], 1, &push, rows);
        Ok(())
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
        let k = self.be.kernel_params(
            "relu_squared_q8",
            crate::kernels::relu_squared_q8_spv(),
            5,
            4,
            self.wg64_q8_params(),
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

    /// Elementwise GELU tanh-approx activation (`gelu.comp`, `Op::Gelu`). In-place safe (`x == dst`).
    pub fn gelu(&self, x: &dyn Buffer, dst: &dyn Buffer, n: u32) {
        if n == 0 {
            return;
        }
        let k = self.be.kernel("gelu", crate::kernels::gelu_spv(), 2, 4);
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

    /// Fused GELU tanh-approx + Q8 activation quantizer (`gelu.comp -DQ8`): writes both `dst`
    /// (`f32`) and `(qa, dact, sact)` in one dispatch. Caller guarantees `n % 32 == 0`.
    pub fn gelu_q8(
        &self,
        x: &dyn Buffer,
        dst: &dyn Buffer,
        qa: &dyn Buffer,
        dact: &dyn Buffer,
        sact: &dyn Buffer,
        n: usize,
    ) {
        debug_assert!(n.is_multiple_of(32), "gelu_q8 requires n % 32 == 0");
        if n == 0 {
            return;
        }
        let k = self.be.kernel_params(
            "gelu_q8",
            crate::kernels::gelu_q8_spv(),
            5,
            4,
            self.wg64_q8_params(),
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

    /// Elementwise exact GELU activation (`gelu.comp -DERF`, `Op::GeluErf`). In-place safe
    /// (`x == dst`).
    pub fn gelu_erf(&self, x: &dyn Buffer, dst: &dyn Buffer, n: u32) {
        if n == 0 {
            return;
        }
        let k = self
            .be
            .kernel("gelu_erf", crate::kernels::gelu_erf_spv(), 2, 4);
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

    /// Fused exact GELU + Q8 activation quantizer (`gelu.comp -DERF -DQ8`): writes both `dst`
    /// (`f32`) and `(qa, dact, sact)` in one dispatch. Caller guarantees `n % 32 == 0`.
    pub fn gelu_erf_q8(
        &self,
        x: &dyn Buffer,
        dst: &dyn Buffer,
        qa: &dyn Buffer,
        dact: &dyn Buffer,
        sact: &dyn Buffer,
        n: usize,
    ) {
        debug_assert!(n.is_multiple_of(32), "gelu_erf_q8 requires n % 32 == 0");
        if n == 0 {
            return;
        }
        let k = self.be.kernel_params(
            "gelu_erf_q8",
            crate::kernels::gelu_erf_q8_spv(),
            5,
            4,
            self.wg64_q8_params(),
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

    /// Elementwise xIELU activation (`xielu.comp`, `Op::Xielu`, `apertus`). In-place safe — bind
    /// `x == dst`. Precomputes `alpha_n_eff = beta + softplus(alpha_n)` and
    /// `alpha_p_eff = softplus(alpha_p)` once on the host.
    #[expect(
        clippy::too_many_arguments,
        reason = "bindings and the four xIELU layer parameters"
    )]
    pub fn xielu(
        &self,
        x: &dyn Buffer,
        dst: &dyn Buffer,
        n: u32,
        alpha_n: f32,
        alpha_p: f32,
        beta: f32,
        eps: f32,
    ) {
        if n == 0 {
            return;
        }
        let alpha_n_eff = beta + infr_core::math::softplus(alpha_n);
        let alpha_p_eff = infr_core::math::softplus(alpha_p);
        let k = self.be.kernel("xielu", crate::kernels::xielu_spv(), 2, 20);
        let mut push = [0u8; 20];
        push[0..4].copy_from_slice(&n.to_ne_bytes());
        push[4..8].copy_from_slice(&alpha_n_eff.to_ne_bytes());
        push[8..12].copy_from_slice(&alpha_p_eff.to_ne_bytes());
        push[12..16].copy_from_slice(&beta.to_ne_bytes());
        push[16..20].copy_from_slice(&eps.to_ne_bytes());
        self.neutral();
        self.dispatch_wide(
            k,
            &[Self::vkb(x), Self::vkb(dst)],
            1,
            &push,
            n.div_ceil(256),
        );
    }

    /// Fused xIELU + Q8 activation quantizer (`xielu.comp -DQ8`): writes both `dst` (`f32`) and
    /// `(qa, dact, sact)` in one dispatch. Caller guarantees `n % 32 == 0`.
    #[expect(
        clippy::too_many_arguments,
        reason = "five bindings, element count, and four xIELU layer parameters"
    )]
    pub fn xielu_q8(
        &self,
        x: &dyn Buffer,
        dst: &dyn Buffer,
        qa: &dyn Buffer,
        dact: &dyn Buffer,
        sact: &dyn Buffer,
        n: u32,
        alpha_n: f32,
        alpha_p: f32,
        beta: f32,
        eps: f32,
    ) {
        debug_assert!(n.is_multiple_of(32), "xielu_q8 requires n % 32 == 0");
        if n == 0 {
            return;
        }
        let alpha_n_eff = beta + infr_core::math::softplus(alpha_n);
        let alpha_p_eff = infr_core::math::softplus(alpha_p);
        let k = self.be.kernel_params(
            "xielu_q8",
            crate::kernels::xielu_q8_spv(),
            5,
            20,
            self.wg64_q8_params(),
        );
        let mut push = [0u8; 20];
        push[0..4].copy_from_slice(&n.to_ne_bytes());
        push[4..8].copy_from_slice(&alpha_n_eff.to_ne_bytes());
        push[8..12].copy_from_slice(&alpha_p_eff.to_ne_bytes());
        push[12..16].copy_from_slice(&beta.to_ne_bytes());
        push[16..20].copy_from_slice(&eps.to_ne_bytes());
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
            n.div_ceil(64),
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
        let k = self.be.kernel_params(
            "ple_gate",
            crate::kernels::ple_gate_spv(),
            6,
            20,
            self.wg256_params(),
        );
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

    /// Situ activation over separate `gate`/`up` buffers (`silu_mul.comp -DSITU`).
    pub fn situ_mul(
        &self,
        gate: &dyn Buffer,
        up: &dyn Buffer,
        y: &dyn Buffer,
        n: usize,
        beta: f32,
        linear_beta: f32,
    ) {
        self.situ_mul_strided(gate, up, y, n, 0, 0, 0, beta, linear_beta);
    }

    /// Situ activation over separate `gate`/`up` buffers with optional per-row `gate_stride` /
    /// `gate_block_width` (`silu_mul.comp -DSITU`).
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub fn situ_mul_strided(
        &self,
        gate: &dyn Buffer,
        up: &dyn Buffer,
        y: &dyn Buffer,
        n: usize,
        row_width: usize,
        gate_stride: usize,
        gate_block_width: usize,
        beta: f32,
        linear_beta: f32,
    ) {
        if n == 0 {
            return;
        }
        let k = self
            .be
            .kernel("situ_mul", crate::kernels::situ_mul_spv(), 3, 36);
        let mut push = [0u8; 36];
        push[0..4].copy_from_slice(&(n as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(row_width as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&(gate_stride as u32).to_ne_bytes());
        push[20..24].copy_from_slice(&(row_width as u32).to_ne_bytes());
        push[24..28].copy_from_slice(&(gate_block_width as u32).to_ne_bytes());
        push[28..32].copy_from_slice(&beta.to_ne_bytes());
        push[32..36].copy_from_slice(&linear_beta.to_ne_bytes());
        self.neutral();
        self.dispatch_wide(
            k,
            &[Self::vkb(gate), Self::vkb(up), Self::vkb(y)],
            1,
            &push,
            (n as u32).div_ceil(64),
        );
    }

    /// Situ + fused `quant_q8` over separate contiguous `gate`/`up` buffers
    /// (`silu_mul.comp -DSITU -DQ8`). Caller guarantees `n % 32 == 0`.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub fn situ_mul_q8(
        &self,
        gate: &dyn Buffer,
        up: &dyn Buffer,
        y: &dyn Buffer,
        qa: &dyn Buffer,
        dact: &dyn Buffer,
        sact: &dyn Buffer,
        n: usize,
        beta: f32,
        linear_beta: f32,
    ) {
        self.situ_mul_q8_strided(gate, up, y, qa, dact, sact, n, 0, 0, 0, beta, linear_beta);
    }

    /// Situ + fused `quant_q8` over separate `gate`/`up` buffers with optional per-row
    /// `gate_stride` / `gate_block_width` (`silu_mul.comp -DSITU -DQ8`).
    /// Caller guarantees `n % 32 == 0`.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub fn situ_mul_q8_strided(
        &self,
        gate: &dyn Buffer,
        up: &dyn Buffer,
        y: &dyn Buffer,
        qa: &dyn Buffer,
        dact: &dyn Buffer,
        sact: &dyn Buffer,
        n: usize,
        row_width: usize,
        gate_stride: usize,
        gate_block_width: usize,
        beta: f32,
        linear_beta: f32,
    ) {
        self.situ_mul_q8_inner(
            gate,
            up,
            y,
            qa,
            dact,
            sact,
            None,
            n,
            row_width,
            gate_stride,
            gate_block_width,
            beta,
            linear_beta,
        );
    }

    /// Situ + fused two-code `quant_q8_lo` over separate contiguous `gate`/`up` buffers
    /// (`silu_mul.comp -DSITU -DQ8 -DACT_LO`). Caller guarantees `n % 32 == 0`.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub fn situ_mul_q8_lo(
        &self,
        gate: &dyn Buffer,
        up: &dyn Buffer,
        y: &dyn Buffer,
        qa: &dyn Buffer,
        dact: &dyn Buffer,
        sact: &dyn Buffer,
        qlo: &dyn Buffer,
        slo: &dyn Buffer,
        n: usize,
        beta: f32,
        linear_beta: f32,
    ) {
        self.situ_mul_q8_inner(
            gate,
            up,
            y,
            qa,
            dact,
            sact,
            Some((qlo, slo)),
            n,
            0,
            0,
            0,
            beta,
            linear_beta,
        );
    }

    /// Situ + fused two-code `quant_q8_lo` over separate `gate`/`up` buffers with optional per-row
    /// `gate_stride` / `gate_block_width` (`silu_mul.comp -DSITU -DQ8 -DACT_LO`).
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub fn situ_mul_q8_strided_lo(
        &self,
        gate: &dyn Buffer,
        up: &dyn Buffer,
        y: &dyn Buffer,
        qa: &dyn Buffer,
        dact: &dyn Buffer,
        sact: &dyn Buffer,
        qlo: &dyn Buffer,
        slo: &dyn Buffer,
        n: usize,
        row_width: usize,
        gate_stride: usize,
        gate_block_width: usize,
        beta: f32,
        linear_beta: f32,
    ) {
        self.situ_mul_q8_inner(
            gate,
            up,
            y,
            qa,
            dact,
            sact,
            Some((qlo, slo)),
            n,
            row_width,
            gate_stride,
            gate_block_width,
            beta,
            linear_beta,
        );
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    fn situ_mul_q8_inner(
        &self,
        gate: &dyn Buffer,
        up: &dyn Buffer,
        y: &dyn Buffer,
        qa: &dyn Buffer,
        dact: &dyn Buffer,
        sact: &dyn Buffer,
        lo: Option<(&dyn Buffer, &dyn Buffer)>,
        n: usize,
        row_width: usize,
        gate_stride: usize,
        gate_block_width: usize,
        beta: f32,
        linear_beta: f32,
    ) {
        debug_assert!(
            n.is_multiple_of(32),
            "situ_mul_q8_strided requires n % 32 == 0"
        );
        if n == 0 {
            return;
        }
        let (name, spv) = if lo.is_some() {
            ("situ_mul_q8_lo", crate::kernels::situ_mul_q8_lo_spv())
        } else {
            ("situ_mul_q8", crate::kernels::situ_mul_q8_spv())
        };
        let n_lo = if lo.is_some() { 2 } else { 0 };
        let k = self
            .be
            .kernel_params(name, spv, 6 + n_lo, 36, self.wg64_q8_params());
        let mut push = [0u8; 36];
        push[0..4].copy_from_slice(&(n as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(row_width as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&(gate_stride as u32).to_ne_bytes());
        push[20..24].copy_from_slice(&(row_width as u32).to_ne_bytes());
        push[24..28].copy_from_slice(&(gate_block_width as u32).to_ne_bytes());
        push[28..32].copy_from_slice(&beta.to_ne_bytes());
        push[32..36].copy_from_slice(&linear_beta.to_ne_bytes());
        let mut binds = Vec::with_capacity(6 + n_lo);
        binds.extend([
            Self::vkb(gate),
            Self::vkb(up),
            Self::vkb(y),
            Self::vkb(qa),
            Self::vkb(dact),
            Self::vkb(sact),
        ]);
        if let Some((qlo, slo)) = lo {
            binds.extend([Self::vkb(qlo), Self::vkb(slo)]);
            self.rounds_tail(Rounds::ActInt8(Q8_TWO_CODE), Outputs::RESULT_THEN_Q8_LO);
            self.dispatch_wide(k, &binds, 6, &push, (n as u32).div_ceil(64));
        } else {
            self.rounds_tail(Rounds::ActInt8(Q8_PLAIN), Outputs::RESULT_THEN_Q8);
            self.dispatch_wide(k, &binds, 4, &push, (n as u32).div_ceil(64));
        }
    }

    /// Fused Situ over a combined `gu` `[rows, 2*nff]` -> `y` `[rows, nff]`
    /// (`silu_mul_fused.comp -DSITU`).
    pub fn situ_mul_fused(
        &self,
        gu: &dyn Buffer,
        y: &dyn Buffer,
        rows: usize,
        nff: usize,
        beta: f32,
        linear_beta: f32,
    ) {
        let total = rows * nff;
        if total == 0 {
            return;
        }
        let k = self.be.kernel(
            "situ_mul_fused",
            crate::kernels::situ_mul_fused_spv(),
            2,
            16,
        );
        let mut push = [0u8; 16];
        push[0..4].copy_from_slice(&(rows as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(nff as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&beta.to_ne_bytes());
        push[12..16].copy_from_slice(&linear_beta.to_ne_bytes());
        self.neutral();
        self.dispatch_wide(
            k,
            &[Self::vkb(gu), Self::vkb(y)],
            1,
            &push,
            (total as u32).div_ceil(64),
        );
    }

    /// Fused Situ + `quant_q8` over a combined `gu` `[rows, 2*nff]` -> `y` `[rows, nff]`
    /// (`silu_mul_fused.comp -DSITU -DQ8`). Caller guarantees `nff % 32 == 0`.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub fn situ_mul_fused_q8(
        &self,
        gu: &dyn Buffer,
        y: &dyn Buffer,
        qa: &dyn Buffer,
        dact: &dyn Buffer,
        sact: &dyn Buffer,
        rows: usize,
        nff: usize,
        beta: f32,
        linear_beta: f32,
    ) {
        debug_assert!(
            nff.is_multiple_of(32),
            "situ_mul_fused_q8 requires nff % 32 == 0"
        );
        let total = rows * nff;
        if total == 0 {
            return;
        }
        let k = self.be.kernel_params(
            "situ_mul_fused_q8",
            crate::kernels::situ_mul_fused_q8_spv(),
            5,
            16,
            self.wg64_q8_params(),
        );
        let mut push = [0u8; 16];
        push[0..4].copy_from_slice(&(rows as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(nff as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&beta.to_ne_bytes());
        push[12..16].copy_from_slice(&linear_beta.to_ne_bytes());
        self.rounds_tail(Rounds::ActInt8(Q8_PLAIN), Outputs::RESULT_THEN_Q8);
        self.dispatch_wide(
            k,
            &[
                Self::vkb(gu),
                Self::vkb(y),
                Self::vkb(qa),
                Self::vkb(dact),
                Self::vkb(sact),
            ],
            4,
            &push,
            (total as u32).div_ceil(64),
        );
    }

    /// Fused Situ + two-code `quant_q8_lo` over a combined `gu` `[rows, 2*nff]` -> `y`
    /// `[rows, nff]` (`silu_mul_fused.comp -DSITU -DQ8 -DACT_LO`). Caller guarantees
    /// `nff % 32 == 0`.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub fn situ_mul_fused_q8_lo(
        &self,
        gu: &dyn Buffer,
        y: &dyn Buffer,
        qa: &dyn Buffer,
        dact: &dyn Buffer,
        sact: &dyn Buffer,
        qlo: &dyn Buffer,
        slo: &dyn Buffer,
        rows: usize,
        nff: usize,
        beta: f32,
        linear_beta: f32,
    ) {
        debug_assert!(
            nff.is_multiple_of(32),
            "situ_mul_fused_q8_lo requires nff % 32 == 0"
        );
        let total = rows * nff;
        if total == 0 {
            return;
        }
        let k = self.be.kernel_params(
            "situ_mul_fused_q8_lo",
            crate::kernels::situ_mul_fused_q8_lo_spv(),
            7,
            16,
            self.wg64_q8_params(),
        );
        let mut push = [0u8; 16];
        push[0..4].copy_from_slice(&(rows as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(nff as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&beta.to_ne_bytes());
        push[12..16].copy_from_slice(&linear_beta.to_ne_bytes());
        self.rounds_tail(Rounds::ActInt8(Q8_TWO_CODE), Outputs::RESULT_THEN_Q8_LO);
        self.dispatch_wide(
            k,
            &[
                Self::vkb(gu),
                Self::vkb(y),
                Self::vkb(qa),
                Self::vkb(dact),
                Self::vkb(sact),
                Self::vkb(qlo),
                Self::vkb(slo),
            ],
            6,
            &push,
            (total as u32).div_ceil(64),
        );
    }
}
