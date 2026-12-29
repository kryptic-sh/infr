//! The `Recorder`'s Kimi Delta Attention (`Op::Kda`) dispatches: single-token register decode,
//! token-serial register prefill, sub-32 KB chunked prefill, and the general serial fallback.

use super::*;

/// The shared memory `kda_chunked.comp` declares: f32 `kn`/`qn`/`gg` over its chunk of 16 rows
/// of `DN_MAX_KD` key dims, `aa` (16x16), `dl` (16x32), `bb`/`nrm` (16 each), and `red` (256).
pub const KDA_CHUNKED_SHARED_BYTES: u32 =
    ((3 * 16 * DN_MAX_KD + 16 * 16 + 16 * 32 + 2 * 16 + 256) * 4) as u32;

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl<'a> Recorder<'a> {
    /// General token-serial KDA recurrence (`shaders/kda.comp`, contiguous or `-DSTRIDED`).
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub fn kda(
        &self,
        q: &dyn Buffer,
        k: &dyn Buffer,
        v: &dyn Buffer,
        blog: &dyn Buffer,
        alpha: &dyn Buffer,
        acoef: &dyn Buffer,
        dtbias: &dyn Buffer,
        state: &dyn Buffer,
        out: &dyn Buffer,
        rows: usize,
        nv: usize,
        nk: usize,
        kd: usize,
        vd: usize,
        eps: f32,
        gate_lower_bound: Option<f32>,
        src_stride: usize,
    ) {
        let strided = src_stride > 0;
        let (name, spv, push_len) = if strided {
            ("kda_strided", crate::kernels::kda_strided_spv(), 40usize)
        } else {
            ("kda", crate::kernels::kda_spv(), 36usize)
        };
        assert_shared_limit(name, "kd", kd, DN_MAX_KD);
        let kern = self.be.kernel(name, spv, 9, push_len as u32);
        let (has_lb, lb) = match gate_lower_bound {
            Some(v) => (1u32, v),
            None => (0u32, 0.0f32),
        };
        let mut push = [0u8; 40];
        push[0..4].copy_from_slice(&(rows as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(nv as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(nk as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(kd as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&(vd as u32).to_ne_bytes());
        push[20..24].copy_from_slice(&eps.to_ne_bytes());
        push[24..28].copy_from_slice(&(1.0f32 / (kd as f32).sqrt()).to_ne_bytes());
        push[28..32].copy_from_slice(&has_lb.to_ne_bytes());
        push[32..36].copy_from_slice(&lb.to_ne_bytes());
        if strided {
            push[36..40].copy_from_slice(&(src_stride as u32).to_ne_bytes());
        }
        let n_blk = vd.div_ceil(32);
        self.neutral();
        self.dispatch(
            kern,
            &[
                Self::vkb(q),
                Self::vkb(k),
                Self::vkb(v),
                Self::vkb(blog),
                Self::vkb(alpha),
                Self::vkb(acoef),
                Self::vkb(dtbias),
                Self::vkb(state),
                Self::vkb(out),
            ],
            2, // state (in/out) + out
            &push[..push_len],
            (nv * n_blk) as u32,
        );
    }

    /// Single-token (`rows == 1`), 0-LDS, 0-barrier KDA decode at `kd == 128` and
    /// `DN_DECODE_NCOL | vd`. See `shaders/kda_decode.comp`.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub fn kda_decode(
        &self,
        q: &dyn Buffer,
        k: &dyn Buffer,
        v: &dyn Buffer,
        blog: &dyn Buffer,
        alpha: &dyn Buffer,
        acoef: &dyn Buffer,
        dtbias: &dyn Buffer,
        state: &dyn Buffer,
        out: &dyn Buffer,
        nv: usize,
        nk: usize,
        kd: usize,
        vd: usize,
        eps: f32,
        gate_lower_bound: Option<f32>,
        strided: bool,
    ) {
        assert!(
            kd == 128,
            "kda_decode: kd={kd}, its shader takes kd=128 only (RPL=4 register shards); \
             the caller falls back"
        );
        debug_assert!(
            vd.is_multiple_of(DN_DECODE_NCOL),
            "kda_decode's NCOL={DN_DECODE_NCOL} column blocking needs NCOL | vd, got vd={vd}"
        );
        let (name, spv) = if strided {
            (
                "kda_decode_strided",
                crate::kernels::kda_decode_strided_spv(),
            )
        } else {
            ("kda_decode", crate::kernels::kda_decode_spv())
        };
        let kern = self.be.kernel_params(
            name,
            spv,
            9,
            28,
            crate::spec::KernelParams::single(self.native_sg(), 1),
        );
        let (has_lb, lb) = match gate_lower_bound {
            Some(v) => (1u32, v),
            None => (0u32, 0.0f32),
        };
        let mut push = [0u8; 28];
        push[0..4].copy_from_slice(&(nv as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(nk as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(vd as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&eps.to_ne_bytes());
        push[16..20].copy_from_slice(&(1.0f32 / (kd as f32).sqrt()).to_ne_bytes());
        push[20..24].copy_from_slice(&has_lb.to_ne_bytes());
        push[24..28].copy_from_slice(&lb.to_ne_bytes());
        self.neutral();
        self.dispatch(
            kern,
            &[
                Self::vkb(q),
                Self::vkb(k),
                Self::vkb(v),
                Self::vkb(blog),
                Self::vkb(alpha),
                Self::vkb(acoef),
                Self::vkb(dtbias),
                Self::vkb(state),
                Self::vkb(out),
            ],
            2, // state (in/out) + out
            &push,
            (nv * (vd / DN_DECODE_NCOL)) as u32,
        );
    }

    /// Chunked KDA prefill (chunk size C = 16, sub-32 KB LDS). See `shaders/kda_chunked.comp`.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub fn kda_chunked(
        &self,
        q: &dyn Buffer,
        k: &dyn Buffer,
        v: &dyn Buffer,
        blog: &dyn Buffer,
        alpha: &dyn Buffer,
        acoef: &dyn Buffer,
        dtbias: &dyn Buffer,
        state: &dyn Buffer,
        out: &dyn Buffer,
        rows: usize,
        nv: usize,
        nk: usize,
        kd: usize,
        vd: usize,
        eps: f32,
        gate_lower_bound: Option<f32>,
        src_stride: usize,
    ) {
        assert_shared_limit("kda_chunked", "kd", kd, DN_MAX_KD);
        let strided = src_stride > 0;
        let (name, spv, push_len) = if strided {
            (
                "kda_chunked_strided",
                crate::kernels::kda_chunked_strided_spv(),
                40usize,
            )
        } else {
            ("kda_chunked", crate::kernels::kda_chunked_spv(), 36usize)
        };
        let kern = self.be.kernel(name, spv, 9, push_len as u32);
        let (has_lb, lb) = match gate_lower_bound {
            Some(v) => (1u32, v),
            None => (0u32, 0.0f32),
        };
        let mut push = [0u8; 40];
        push[0..4].copy_from_slice(&(rows as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(nv as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(nk as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(kd as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&(vd as u32).to_ne_bytes());
        push[20..24].copy_from_slice(&eps.to_ne_bytes());
        push[24..28].copy_from_slice(&(1.0f32 / (kd as f32).sqrt()).to_ne_bytes());
        push[28..32].copy_from_slice(&has_lb.to_ne_bytes());
        push[32..36].copy_from_slice(&lb.to_ne_bytes());
        if strided {
            push[36..40].copy_from_slice(&(src_stride as u32).to_ne_bytes());
        }
        let n_blk = vd.div_ceil(32);
        self.neutral();
        self.dispatch(
            kern,
            &[
                Self::vkb(q),
                Self::vkb(k),
                Self::vkb(v),
                Self::vkb(blog),
                Self::vkb(alpha),
                Self::vkb(acoef),
                Self::vkb(dtbias),
                Self::vkb(state),
                Self::vkb(out),
            ],
            2, // state (in/out) + out
            &push[..push_len],
            (nv * n_blk) as u32,
        );
    }

    /// Token-serial KDA prefill with register-resident state (`deltanet_norm` with `qscale = 1.0`
    /// + `kda_gates_seq` + `kda_seq`). Mirrors [`Self::deltanet_seq_split`] at `kd == 128`.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub fn kda_seq_split(
        &self,
        q: &dyn Buffer,
        k: &dyn Buffer,
        v: &dyn Buffer,
        blog: &dyn Buffer,
        alpha: &dyn Buffer,
        acoef: &dyn Buffer,
        dtbias: &dyn Buffer,
        state: &dyn Buffer,
        out: &dyn Buffer,
        kn: &dyn Buffer,
        qn: &dyn Buffer,
        bet: &dyn Buffer,
        dec: &dyn Buffer,
        rows: usize,
        nv: usize,
        nk: usize,
        kd: usize,
        vd: usize,
        eps: f32,
        gate_lower_bound: Option<f32>,
        src_stride: usize,
    ) {
        debug_assert!(
            vd.is_multiple_of(DN_SEQ_NCOL),
            "kda_seq's NCOL={DN_SEQ_NCOL} column blocking needs NCOL | vd, got vd={vd}"
        );
        let strided = src_stride > 0;
        // pass 1: norm — reuse deltanet_norm[_strided] with qscale = 1.0 (KDA applies 1/sqrt(kd)
        // as a post-scale on the output).
        let (norm_name, norm_spv, norm_push) = if strided {
            (
                "deltanet_norm_strided",
                crate::kernels::deltanet_norm_strided_spv(),
                24usize,
            )
        } else {
            (
                "deltanet_norm",
                crate::kernels::deltanet_norm_spv(),
                20usize,
            )
        };
        let kn_k = self.be.kernel_params(
            norm_name,
            norm_spv,
            4,
            norm_push as u32,
            crate::spec::KernelParams::single(self.native_sg(), 1),
        );
        let mut p1 = [0u8; 24];
        p1[0..4].copy_from_slice(&(rows as u32).to_ne_bytes());
        p1[4..8].copy_from_slice(&(nk as u32).to_ne_bytes());
        p1[8..12].copy_from_slice(&(kd as u32).to_ne_bytes());
        p1[12..16].copy_from_slice(&eps.to_ne_bytes());
        p1[16..20].copy_from_slice(&1.0f32.to_ne_bytes());
        if strided {
            p1[20..24].copy_from_slice(&(src_stride as u32).to_ne_bytes());
        }
        self.neutral();
        self.dispatch_wide(
            kn_k,
            &[Self::vkb(q), Self::vkb(k), Self::vkb(kn), Self::vkb(qn)],
            2, // kn, qn
            &p1[..norm_push],
            (rows * nk) as u32,
        );

        // pass 2: gates — flat rows * nv * kd grid, 256 threads per workgroup.
        let kg = self
            .be
            .kernel("kda_gates_seq", crate::kernels::kda_gates_seq_spv(), 6, 20);
        let (has_lb, lb) = match gate_lower_bound {
            Some(v) => (1u32, v),
            None => (0u32, 0.0f32),
        };
        let mut p2 = [0u8; 20];
        p2[0..4].copy_from_slice(&(rows as u32).to_ne_bytes());
        p2[4..8].copy_from_slice(&(nv as u32).to_ne_bytes());
        p2[8..12].copy_from_slice(&(kd as u32).to_ne_bytes());
        p2[12..16].copy_from_slice(&has_lb.to_ne_bytes());
        p2[16..20].copy_from_slice(&lb.to_ne_bytes());
        self.neutral();
        self.dispatch_wide(
            kg,
            &[
                Self::vkb(blog),
                Self::vkb(alpha),
                Self::vkb(acoef),
                Self::vkb(dtbias),
                Self::vkb(bet),
                Self::vkb(dec),
            ],
            2, // bet, dec
            &p2,
            (rows * nv * kd).div_ceil(256) as u32,
        );

        // pass 3: seq scan — one 32-lane workgroup per (value head, NCOL state columns).
        let (seq_name, seq_spv, seq_push) = if strided {
            (
                "kda_seq_strided",
                crate::kernels::kda_seq_strided_spv(),
                28usize,
            )
        } else {
            ("kda_seq", crate::kernels::kda_seq_spv(), 24usize)
        };
        let ks = self.be.kernel_params(
            seq_name,
            seq_spv,
            7,
            seq_push as u32,
            crate::spec::KernelParams::single(self.native_sg(), 1),
        );
        let mut p3 = [0u8; 28];
        p3[0..4].copy_from_slice(&(rows as u32).to_ne_bytes());
        p3[4..8].copy_from_slice(&(nv as u32).to_ne_bytes());
        p3[8..12].copy_from_slice(&(nk as u32).to_ne_bytes());
        p3[12..16].copy_from_slice(&(kd as u32).to_ne_bytes());
        p3[16..20].copy_from_slice(&(vd as u32).to_ne_bytes());
        p3[20..24].copy_from_slice(&(1.0f32 / (kd as f32).sqrt()).to_ne_bytes());
        if strided {
            p3[24..28].copy_from_slice(&(src_stride as u32).to_ne_bytes());
        }
        self.neutral();
        self.dispatch(
            ks,
            &[
                Self::vkb(kn),
                Self::vkb(qn),
                Self::vkb(v),
                Self::vkb(bet),
                Self::vkb(dec),
                Self::vkb(state),
                Self::vkb(out),
            ],
            2, // state (in/out) + out
            &p3[..seq_push],
            (nv * (vd / DN_SEQ_NCOL)) as u32,
        );
    }
}
