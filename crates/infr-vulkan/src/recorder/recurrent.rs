//! The `Recorder`'s recurrent mixers: the DeltaNet scans in their token-serial, chunked and split
//! forms, and the causal short convolutions with their conv-state handling.

use super::*;

/// K extent of one f16 coopmat fragment in `deltanet_prep.comp` (`#define DN_PREP_KSTEP`).
pub const DN_PREP_KSTEP: usize = 16;

/// The shared memory `deltanet_chunked.comp` declares: f32 `kn`/`qn` over its chunk of 32 rows
/// of `DN_MAX_KD` key dims, two 32x32 solve tiles, five per-row scalars and `red`.
pub const DELTANET_CHUNKED_SHARED_BYTES: u32 =
    ((2 * 32 * DN_MAX_KD + 2 * 32 * 32 + 5 * 32 + 256) * 4) as u32;

/// The shared memory `deltanet_prep.comp`, the coopmat chunked-split route's peak, declares: f32
/// `kn`/`qn`/`red`/`nrm` and f16 `knf`/`qnf`, over a chunk of 32 rows of `DN_MAX_KD` key dims.
pub const DELTANET_SPLIT_SHARED_BYTES: u32 =
    ((2 * 32 * DN_MAX_KD + 256 + 32) * 4 + 2 * 32 * DN_MAX_KD * 2) as u32;

/// The shared memory the non-coopmat FMA build of `deltanet_prep.comp` (`-DNO_COOPMAT`) declares:
/// f32 `kn` (`32 × 129`), half-chunk `qn` (`16 × 129`), `red` (`256`) and `nrm` (`32`), sub-32 KB.
pub const DELTANET_PREP_NC_SHARED_BYTES: u32 =
    (((32 + 16) * (DN_MAX_KD + 1) + 256 + 32) * 4) as u32;

/// The shared memory `deltanet_scan.comp -DQ8` (`COLS = 32`) declares: f32 `ss` (`DN_MAX_KD × 32`),
/// `aa` (`32 × 32`), `dl` (`32 × 32`), and `bb`/`gs`/`wj` (`3 × 32`), sub-32 KB.
pub const DELTANET_SCAN_Q8_SHARED_BYTES: u32 =
    ((DN_MAX_KD * 32 + 32 * 32 + 32 * 32 + 3 * 32) * 4) as u32;

/// Fused Q8 output triplet `(qa, dact, sact)` passed to the `-DQ8` DeltaNet builds.
type Q8Out<'b> = (&'b dyn Buffer, &'b dyn Buffer, &'b dyn Buffer);

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl<'a> Recorder<'a> {
    /// Gated-DeltaNet recurrence, one token (qwen35/qwen3next SSM). The persistent `state` buffer
    /// `[nv*kd*vd]` is updated in place; `out` is `[nv*vd]`. One workgroup per value head; the
    /// `nk` q/k heads broadcast tiled (`h % nk`) or grouped (`h / (nv / nk)` when `grouped_heads`).
    /// See shaders/deltanet.comp.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub fn deltanet(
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
        grouped_heads: bool,
    ) {
        self.deltanet_serial_impl(
            0,
            grouped_heads,
            q,
            k,
            v,
            blog,
            alpha,
            acoef,
            dtbias,
            state,
            out,
            None,
            rows,
            nv,
            nk,
            kd,
            vd,
            eps,
        );
    }

    /// Fused `-DQ8` variant of [`Self::deltanet`]: writes `out` and `(qa, dact, sact)` in one
    /// dispatch (`vd % 32 == 0`, `Shape::Pinned(32)`).
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub fn deltanet_q8(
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
        qa: &dyn Buffer,
        dact: &dyn Buffer,
        sact: &dyn Buffer,
        rows: usize,
        nv: usize,
        nk: usize,
        kd: usize,
        vd: usize,
        eps: f32,
        grouped_heads: bool,
    ) {
        self.deltanet_serial_impl(
            0,
            grouped_heads,
            q,
            k,
            v,
            blog,
            alpha,
            acoef,
            dtbias,
            state,
            out,
            Some((qa, dact, sact)),
            rows,
            nv,
            nk,
            kd,
            vd,
            eps,
        );
    }

    /// Strided DeltaNet: q/k/v read from same source buffer at offsets 0, nk*kd, 2*nk*kd.
    /// Env-gated via INFR_DELTA_STRIDED=1. Push constants 32B (adds src_stride to standard).
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub fn deltanet_strided(
        &self,
        q: &dyn Buffer, // all three are the same convout buffer when strided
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
        src_stride: usize,
        grouped_heads: bool,
    ) {
        self.deltanet_serial_impl(
            src_stride,
            grouped_heads,
            q,
            k,
            v,
            blog,
            alpha,
            acoef,
            dtbias,
            state,
            out,
            None,
            rows,
            nv,
            nk,
            kd,
            vd,
            eps,
        );
    }

    /// Fused `-DQ8` variant of [`Self::deltanet_strided`].
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub fn deltanet_strided_q8(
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
        qa: &dyn Buffer,
        dact: &dyn Buffer,
        sact: &dyn Buffer,
        rows: usize,
        nv: usize,
        nk: usize,
        kd: usize,
        vd: usize,
        eps: f32,
        src_stride: usize,
        grouped_heads: bool,
    ) {
        self.deltanet_serial_impl(
            src_stride,
            grouped_heads,
            q,
            k,
            v,
            blog,
            alpha,
            acoef,
            dtbias,
            state,
            out,
            Some((qa, dact, sact)),
            rows,
            nv,
            nk,
            kd,
            vd,
            eps,
        );
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    fn deltanet_serial_impl(
        &self,
        src_stride: usize,
        grouped_heads: bool,
        q: &dyn Buffer,
        k: &dyn Buffer,
        v: &dyn Buffer,
        blog: &dyn Buffer,
        alpha: &dyn Buffer,
        acoef: &dyn Buffer,
        dtbias: &dyn Buffer,
        state: &dyn Buffer,
        out: &dyn Buffer,
        q8: Option<Q8Out<'_>>,
        rows: usize,
        nv: usize,
        nk: usize,
        kd: usize,
        vd: usize,
        eps: f32,
    ) {
        let strided = src_stride > 0;
        let (name, spv, push_len) = match (strided, grouped_heads, q8.is_some()) {
            (false, false, false) => ("deltanet", crate::kernels::deltanet_spv(), 28usize),
            (true, false, false) => (
                "deltanet_strided",
                crate::kernels::deltanet_strided_spv(),
                32usize,
            ),
            (false, true, false) => (
                "deltanet_grouped",
                crate::kernels::deltanet_grouped_spv(),
                28usize,
            ),
            (true, true, false) => (
                "deltanet_grouped_strided",
                crate::kernels::deltanet_grouped_strided_spv(),
                32usize,
            ),
            (false, false, true) => ("deltanet_q8", crate::kernels::deltanet_q8_spv(), 28usize),
            (true, false, true) => (
                "deltanet_strided_q8",
                crate::kernels::deltanet_strided_q8_spv(),
                32usize,
            ),
            (false, true, true) => (
                "deltanet_grouped_q8",
                crate::kernels::deltanet_grouped_q8_spv(),
                28usize,
            ),
            (true, true, true) => (
                "deltanet_grouped_strided_q8",
                crate::kernels::deltanet_grouped_strided_q8_spv(),
                32usize,
            ),
        };
        assert_shared_limit(name, "kd", kd, DN_MAX_KD);
        let mut push = [0u8; 32];
        push[0..4].copy_from_slice(&(rows as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(nv as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(nk as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(kd as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&(vd as u32).to_ne_bytes());
        push[20..24].copy_from_slice(&eps.to_ne_bytes());
        push[24..28].copy_from_slice(&(1.0f32 / (kd as f32).sqrt()).to_ne_bytes());
        if strided {
            push[28..32].copy_from_slice(&(src_stride as u32).to_ne_bytes());
        }
        if let Some((qa, dact, sact)) = q8 {
            debug_assert!(
                vd.is_multiple_of(32),
                "{name}: fused Q8 requires vd % 32 == 0, got vd={vd}"
            );
            let params = self.sg32_params();
            let n_blk = vd.div_ceil(params.sg as usize);
            let kern = self
                .be
                .kernel_params(name, spv, 12, push_len as u32, params);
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
                    Self::vkb(qa),
                    Self::vkb(dact),
                    Self::vkb(sact),
                ],
                5, // state (in/out) + out + qa + dact + sact
                &push[..push_len],
                (nv * n_blk) as u32,
            );
        } else {
            // One workgroup per (value head, block of 32 state columns); local_size_x=32.
            let n_blk = vd.div_ceil(32);
            let kern = self.be.kernel(name, spv, 9, push_len as u32);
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
    }

    /// Single-token (`rows == 1`), 0-LDS, 0-barrier gated-DeltaNet decode at `kd == 128` and
    /// `DN_DECODE_NCOL | vd`. Each 32-lane workgroup owns `DN_DECODE_NCOL` state columns in
    /// registers and reduces over `kd` with `subgroupAdd` (`Shape::Pinned(32)`).
    /// See `shaders/deltanet_decode.comp`.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub fn deltanet_decode(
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
        grouped_heads: bool,
    ) {
        self.deltanet_decode_impl(
            false,
            grouped_heads,
            q,
            k,
            v,
            blog,
            alpha,
            acoef,
            dtbias,
            state,
            out,
            None,
            nv,
            nk,
            kd,
            vd,
            eps,
        );
    }

    /// Fused `-DQ8` variant of [`Self::deltanet_decode`].
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub fn deltanet_decode_q8(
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
        qa: &dyn Buffer,
        dact: &dyn Buffer,
        sact: &dyn Buffer,
        nv: usize,
        nk: usize,
        kd: usize,
        vd: usize,
        eps: f32,
        grouped_heads: bool,
    ) {
        self.deltanet_decode_impl(
            false,
            grouped_heads,
            q,
            k,
            v,
            blog,
            alpha,
            acoef,
            dtbias,
            state,
            out,
            Some((qa, dact, sact)),
            nv,
            nk,
            kd,
            vd,
            eps,
        );
    }

    /// Strided variant of [`Self::deltanet_decode`]: `q`, `k`, and `v` come from the same
    /// packed single-row buffer at offsets `0`, `nk*kd`, `2*nk*kd`.
    /// See `shaders/deltanet_decode.comp` (`-DSTRIDED`).
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub fn deltanet_decode_strided(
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
        grouped_heads: bool,
    ) {
        self.deltanet_decode_impl(
            true,
            grouped_heads,
            q,
            k,
            v,
            blog,
            alpha,
            acoef,
            dtbias,
            state,
            out,
            None,
            nv,
            nk,
            kd,
            vd,
            eps,
        );
    }

    /// Fused `-DQ8` variant of [`Self::deltanet_decode_strided`].
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub fn deltanet_decode_strided_q8(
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
        qa: &dyn Buffer,
        dact: &dyn Buffer,
        sact: &dyn Buffer,
        nv: usize,
        nk: usize,
        kd: usize,
        vd: usize,
        eps: f32,
        grouped_heads: bool,
    ) {
        self.deltanet_decode_impl(
            true,
            grouped_heads,
            q,
            k,
            v,
            blog,
            alpha,
            acoef,
            dtbias,
            state,
            out,
            Some((qa, dact, sact)),
            nv,
            nk,
            kd,
            vd,
            eps,
        );
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    fn deltanet_decode_impl(
        &self,
        strided: bool,
        grouped_heads: bool,
        q: &dyn Buffer,
        k: &dyn Buffer,
        v: &dyn Buffer,
        blog: &dyn Buffer,
        alpha: &dyn Buffer,
        acoef: &dyn Buffer,
        dtbias: &dyn Buffer,
        state: &dyn Buffer,
        out: &dyn Buffer,
        q8: Option<Q8Out<'_>>,
        nv: usize,
        nk: usize,
        kd: usize,
        vd: usize,
        eps: f32,
    ) {
        assert!(
            kd == 128,
            "deltanet_decode: kd={kd}, its shader takes kd=128 only (RPL=4 register shards); \
             the caller falls back"
        );
        debug_assert!(
            vd.is_multiple_of(DN_DECODE_NCOL),
            "deltanet_decode's NCOL={DN_DECODE_NCOL} column blocking needs NCOL | vd, got vd={vd}"
        );
        let (name, spv) = match (strided, grouped_heads, q8.is_some()) {
            (false, false, false) => ("deltanet_decode", crate::kernels::deltanet_decode_spv()),
            (true, false, false) => (
                "deltanet_decode_strided",
                crate::kernels::deltanet_decode_strided_spv(),
            ),
            (false, true, false) => (
                "deltanet_decode_grouped",
                crate::kernels::deltanet_decode_grouped_spv(),
            ),
            (true, true, false) => (
                "deltanet_decode_grouped_strided",
                crate::kernels::deltanet_decode_grouped_strided_spv(),
            ),
            (false, false, true) => (
                "deltanet_decode_q8",
                crate::kernels::deltanet_decode_q8_spv(),
            ),
            (true, false, true) => (
                "deltanet_decode_strided_q8",
                crate::kernels::deltanet_decode_strided_q8_spv(),
            ),
            (false, true, true) => (
                "deltanet_decode_grouped_q8",
                crate::kernels::deltanet_decode_grouped_q8_spv(),
            ),
            (true, true, true) => (
                "deltanet_decode_grouped_strided_q8",
                crate::kernels::deltanet_decode_grouped_strided_q8_spv(),
            ),
        };
        let mut push = [0u8; 20];
        push[0..4].copy_from_slice(&(nv as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(nk as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(vd as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&eps.to_ne_bytes());
        push[16..20].copy_from_slice(&(1.0f32 / (kd as f32).sqrt()).to_ne_bytes());
        if let Some((qa, dact, sact)) = q8 {
            debug_assert!(
                vd.is_multiple_of(32),
                "{name}: fused Q8 requires vd % 32 == 0, got vd={vd}"
            );
            let kern = self
                .be
                .kernel_params(name, spv, 12, 20, self.deltanet_q8_params());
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
                    Self::vkb(qa),
                    Self::vkb(dact),
                    Self::vkb(sact),
                ],
                5, // state (in/out) + out + qa + dact + sact
                &push,
                (nv * (vd / 32)) as u32,
            );
        } else {
            let kern = self.be.kernel_params(
                name,
                spv,
                9,
                20,
                crate::spec::KernelParams::single(self.native_sg(), 1),
            );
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
    }

    /// CHUNKED gated-DeltaNet (chunkwise delta rule, C=32, one chunk when rows < 32): per 32-token
    /// chunk the recurrence collapses to dense matmuls + one unit-lower-triangular solve, so the
    /// state is traversed ⌈rows/32⌉ times instead of `rows`. Same signature/bindings as `deltanet`;
    /// math validated against the sequential form in tests/chunked_delta_math.rs (including a
    /// partial-chunk case). Use for rows ≥ 2 — prefill AND the MTP verify batch (m≈2-19 rows), which
    /// measurably beats the sequential kernel down to rows=2 (rows==1 decode keeps the sequential
    /// kernel; see the call site in adapter/lower/recurrent.rs for why). See
    /// shaders/deltanet_chunked.comp (`-DSTRIDED` reads q/k/v from the packed conv output).
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant, and what picks the kernel"
    )]
    pub fn deltanet_chunked(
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
        src_stride: usize,
        grouped_heads: bool,
    ) {
        self.deltanet_chunked_impl(
            q,
            k,
            v,
            blog,
            alpha,
            acoef,
            dtbias,
            state,
            out,
            None,
            rows,
            nv,
            nk,
            kd,
            vd,
            eps,
            src_stride,
            grouped_heads,
        );
    }

    /// Fused `-DQ8` variant of [`Self::deltanet_chunked`].
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant, and what picks the kernel"
    )]
    pub fn deltanet_chunked_q8(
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
        qa: &dyn Buffer,
        dact: &dyn Buffer,
        sact: &dyn Buffer,
        rows: usize,
        nv: usize,
        nk: usize,
        kd: usize,
        vd: usize,
        eps: f32,
        src_stride: usize,
        grouped_heads: bool,
    ) {
        self.deltanet_chunked_impl(
            q,
            k,
            v,
            blog,
            alpha,
            acoef,
            dtbias,
            state,
            out,
            Some((qa, dact, sact)),
            rows,
            nv,
            nk,
            kd,
            vd,
            eps,
            src_stride,
            grouped_heads,
        );
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant, and what picks the kernel"
    )]
    fn deltanet_chunked_impl(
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
        q8: Option<Q8Out<'_>>,
        rows: usize,
        nv: usize,
        nk: usize,
        kd: usize,
        vd: usize,
        eps: f32,
        src_stride: usize,
        grouped_heads: bool,
    ) {
        assert_shared_limit("deltanet_chunked", "kd", kd, DN_MAX_KD);
        let strided = src_stride > 0;
        let (name, spv, push_len) = match (strided, grouped_heads, q8.is_some()) {
            (false, false, false) => (
                "deltanet_chunked",
                crate::kernels::deltanet_chunked_spv(),
                28usize,
            ),
            (true, false, false) => (
                "deltanet_chunked_strided",
                crate::kernels::deltanet_chunked_strided_spv(),
                32usize,
            ),
            (false, true, false) => (
                "deltanet_chunked_grouped",
                crate::kernels::deltanet_chunked_grouped_spv(),
                28usize,
            ),
            (true, true, false) => (
                "deltanet_chunked_grouped_strided",
                crate::kernels::deltanet_chunked_grouped_strided_spv(),
                32usize,
            ),
            (false, false, true) => (
                "deltanet_chunked_q8",
                crate::kernels::deltanet_chunked_q8_spv(),
                28usize,
            ),
            (true, false, true) => (
                "deltanet_chunked_strided_q8",
                crate::kernels::deltanet_chunked_strided_q8_spv(),
                32usize,
            ),
            (false, true, true) => (
                "deltanet_chunked_grouped_q8",
                crate::kernels::deltanet_chunked_grouped_q8_spv(),
                28usize,
            ),
            (true, true, true) => (
                "deltanet_chunked_grouped_strided_q8",
                crate::kernels::deltanet_chunked_grouped_strided_q8_spv(),
                32usize,
            ),
        };
        let mut push = [0u8; 32];
        push[0..4].copy_from_slice(&(rows as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(nv as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(nk as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(kd as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&(vd as u32).to_ne_bytes());
        push[20..24].copy_from_slice(&eps.to_ne_bytes());
        push[24..28].copy_from_slice(&(1.0f32 / (kd as f32).sqrt()).to_ne_bytes());
        if strided {
            push[28..32].copy_from_slice(&(src_stride as u32).to_ne_bytes());
        }
        // One workgroup per (value head, block of 32 state columns); local_size_x=256.
        let n_blk = vd.div_ceil(32);
        if let Some((qa, dact, sact)) = q8 {
            debug_assert!(
                vd.is_multiple_of(32),
                "{name}: fused Q8 requires vd % 32 == 0, got vd={vd}"
            );
            let kern =
                self.be
                    .kernel_params(name, spv, 12, push_len as u32, self.wg256_q8_params());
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
                    Self::vkb(qa),
                    Self::vkb(dact),
                    Self::vkb(sact),
                ],
                5, // state (in/out) + out + qa + dact + sact
                &push[..push_len],
                (nv * n_blk) as u32,
            );
        } else {
            let kern = self.be.kernel(name, spv, 9, push_len as u32);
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
    }

    /// Chunked gated-DeltaNet prefill, SPLIT variant (prep + gates + scan): the chunk-parallel
    /// work (q/k normalization, intra-chunk D=K̂K̂ᵀ / Dq=Q̂K̂ᵀ dot matrices, gates) is hoisted into
    /// two fully-parallel passes, so the sequential scan pass does ONLY state-coupled work — which
    /// parallelizes cleanly over small column blocks (COLS=16 → nv·(vd/16) workgroups). The
    /// monolithic `deltanet_chunked` duplicated that shared work per column block (~37% of it).
    /// `src_stride > 0` selects the `-DSTRIDED` prep/scan builds reading q/k/v from the packed conv
    /// output.
    /// Scratch (caller-alloc'd, alloc_uninit-safe — every read slot is written by prep/gates):
    /// kn/qn [rows·nk·kd] f32, dk/dq [nchunk·nk·C·C] f32, betag/gg [nchunk·nv·C] f32, C=32.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant, and what picks the kernel"
    )]
    pub fn deltanet_chunked_split(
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
        dk: &dyn Buffer,
        dq: &dyn Buffer,
        betag: &dyn Buffer,
        gg: &dyn Buffer,
        rows: usize,
        nv: usize,
        nk: usize,
        kd: usize,
        vd: usize,
        eps: f32,
        src_stride: usize,
        grouped_heads: bool,
    ) {
        self.deltanet_chunked_split_impl(
            q,
            k,
            v,
            blog,
            alpha,
            acoef,
            dtbias,
            state,
            out,
            None,
            kn,
            qn,
            dk,
            dq,
            betag,
            gg,
            rows,
            nv,
            nk,
            kd,
            vd,
            eps,
            src_stride,
            grouped_heads,
        );
    }

    /// Fused `-DQ8` variant of [`Self::deltanet_chunked_split`].
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant, and what picks the kernel"
    )]
    pub fn deltanet_chunked_split_q8(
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
        qa: &dyn Buffer,
        dact: &dyn Buffer,
        sact: &dyn Buffer,
        kn: &dyn Buffer,
        qn: &dyn Buffer,
        dk: &dyn Buffer,
        dq: &dyn Buffer,
        betag: &dyn Buffer,
        gg: &dyn Buffer,
        rows: usize,
        nv: usize,
        nk: usize,
        kd: usize,
        vd: usize,
        eps: f32,
        src_stride: usize,
        grouped_heads: bool,
    ) {
        self.deltanet_chunked_split_impl(
            q,
            k,
            v,
            blog,
            alpha,
            acoef,
            dtbias,
            state,
            out,
            Some((qa, dact, sact)),
            kn,
            qn,
            dk,
            dq,
            betag,
            gg,
            rows,
            nv,
            nk,
            kd,
            vd,
            eps,
            src_stride,
            grouped_heads,
        );
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant, and what picks the kernel"
    )]
    fn deltanet_chunked_split_impl(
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
        q8: Option<Q8Out<'_>>,
        kn: &dyn Buffer,
        qn: &dyn Buffer,
        dk: &dyn Buffer,
        dq: &dyn Buffer,
        betag: &dyn Buffer,
        gg: &dyn Buffer,
        rows: usize,
        nv: usize,
        nk: usize,
        kd: usize,
        vd: usize,
        eps: f32,
        src_stride: usize,
        grouped_heads: bool,
    ) {
        assert_shared_limit("deltanet_chunked_split", "kd", kd, DN_MAX_KD);
        let nchunk = rows.div_ceil(32);
        let strided = src_stride > 0;
        // pass 1: prep — (chunk, k-head) grid. Use the coopmat build when f16 coopmat,
        // kd % 16 == 0, and >= DELTANET_SPLIT_SHARED_BYTES LDS are available; otherwise use
        // the sub-32 KB non-coopmat FMA build (`-DNO_COOPMAT`).
        let use_coopmat = self.be.caps().f16_coopmat()
            && kd.is_multiple_of(DN_PREP_KSTEP)
            && self.be.max_shared_memory_bytes() >= DELTANET_SPLIT_SHARED_BYTES;
        let (prep_name, prep_spv, prep_push) = match (use_coopmat, strided) {
            (true, false) => (
                "deltanet_prep",
                crate::kernels::deltanet_prep_spv(),
                20usize,
            ),
            (true, true) => (
                "deltanet_prep_strided",
                crate::kernels::deltanet_prep_strided_spv(),
                24usize,
            ),
            (false, false) => (
                "deltanet_prep_nc",
                crate::kernels::deltanet_prep_nc_spv(),
                20usize,
            ),
            (false, true) => (
                "deltanet_prep_nc_strided",
                crate::kernels::deltanet_prep_nc_strided_spv(),
                24usize,
            ),
        };
        let kp = if use_coopmat {
            self.be
                .kernel_sg(prep_name, prep_spv, 6, prep_push as u32, 32)
        } else {
            self.be.kernel(prep_name, prep_spv, 6, prep_push as u32)
        };
        let mut p1 = [0u8; 24];
        p1[0..4].copy_from_slice(&(rows as u32).to_ne_bytes());
        p1[4..8].copy_from_slice(&(nk as u32).to_ne_bytes());
        p1[8..12].copy_from_slice(&(kd as u32).to_ne_bytes());
        p1[12..16].copy_from_slice(&eps.to_ne_bytes());
        p1[16..20].copy_from_slice(&(1.0f32 / (kd as f32).sqrt()).to_ne_bytes());
        if strided {
            p1[20..24].copy_from_slice(&(src_stride as u32).to_ne_bytes());
        }
        if use_coopmat {
            self.math(om::f16_operand(infr_core::DType::F32));
        } else {
            self.neutral();
        }
        self.dispatch(
            kp,
            &[
                Self::vkb(q),
                Self::vkb(k),
                Self::vkb(kn),
                Self::vkb(qn),
                Self::vkb(dk),
                Self::vkb(dq),
            ],
            4, // kn, qn, dk, dq
            &p1[..prep_push],
            (nchunk * nk) as u32,
        );
        // pass 2: gates — (chunk, value-head) grid, specialized via `params.glsl`.
        // At P_SG = 64 each workgroup packs 2 chunks (`units_per_wg = P_SG / 32`).
        let gates_sg = self.native_sg();
        let kg = self.be.kernel_params(
            "deltanet_gates",
            crate::kernels::deltanet_gates_spv(),
            6,
            8,
            crate::spec::KernelParams::single(gates_sg, 1),
        );
        let mut p2 = [0u8; 8];
        p2[0..4].copy_from_slice(&(rows as u32).to_ne_bytes());
        p2[4..8].copy_from_slice(&(nv as u32).to_ne_bytes());
        self.neutral();
        self.dispatch(
            kg,
            &[
                Self::vkb(blog),
                Self::vkb(alpha),
                Self::vkb(acoef),
                Self::vkb(dtbias),
                Self::vkb(betag),
                Self::vkb(gg),
            ],
            2, // betag, gg
            &p2,
            ((nchunk * nv) as u32).div_ceil((gates_sg / 32).max(1)),
        );
        // pass 3: scan — (value head, column block) grid, sequential over chunks inside
        let (scan_name, scan_spv, scan_push) = match (strided, grouped_heads, q8.is_some()) {
            (false, false, false) => (
                "deltanet_scan",
                crate::kernels::deltanet_scan_spv(),
                20usize,
            ),
            (true, false, false) => (
                "deltanet_scan_strided",
                crate::kernels::deltanet_scan_strided_spv(),
                24usize,
            ),
            (false, true, false) => (
                "deltanet_scan_grouped",
                crate::kernels::deltanet_scan_grouped_spv(),
                20usize,
            ),
            (true, true, false) => (
                "deltanet_scan_grouped_strided",
                crate::kernels::deltanet_scan_grouped_strided_spv(),
                24usize,
            ),
            (false, false, true) => (
                "deltanet_scan_q8",
                crate::kernels::deltanet_scan_q8_spv(),
                20usize,
            ),
            (true, false, true) => (
                "deltanet_scan_strided_q8",
                crate::kernels::deltanet_scan_strided_q8_spv(),
                24usize,
            ),
            (false, true, true) => (
                "deltanet_scan_grouped_q8",
                crate::kernels::deltanet_scan_grouped_q8_spv(),
                20usize,
            ),
            (true, true, true) => (
                "deltanet_scan_grouped_strided_q8",
                crate::kernels::deltanet_scan_grouped_strided_q8_spv(),
                24usize,
            ),
        };
        let mut p3 = [0u8; 24];
        p3[0..4].copy_from_slice(&(rows as u32).to_ne_bytes());
        p3[4..8].copy_from_slice(&(nv as u32).to_ne_bytes());
        p3[8..12].copy_from_slice(&(nk as u32).to_ne_bytes());
        p3[12..16].copy_from_slice(&(kd as u32).to_ne_bytes());
        p3[16..20].copy_from_slice(&(vd as u32).to_ne_bytes());
        if strided {
            p3[20..24].copy_from_slice(&(src_stride as u32).to_ne_bytes());
        }
        if let Some((qa, dact, sact)) = q8 {
            debug_assert!(
                vd.is_multiple_of(32),
                "{scan_name}: fused Q8 requires vd % 32 == 0, got vd={vd}"
            );
            let ks = self.be.kernel_params(
                scan_name,
                scan_spv,
                12,
                scan_push as u32,
                self.wg256_q8_params(),
            );
            let n_blk = vd / 32; // COLS=32 when Q8
            self.neutral();
            self.dispatch(
                ks,
                &[
                    Self::vkb(v),
                    Self::vkb(kn),
                    Self::vkb(qn),
                    Self::vkb(dk),
                    Self::vkb(dq),
                    Self::vkb(betag),
                    Self::vkb(gg),
                    Self::vkb(state),
                    Self::vkb(out),
                    Self::vkb(qa),
                    Self::vkb(dact),
                    Self::vkb(sact),
                ],
                5, // state (in/out) + out + qa + dact + sact
                &p3[..scan_push],
                (nv * n_blk) as u32,
            );
        } else {
            let ks = self.be.kernel_params(
                scan_name,
                scan_spv,
                9,
                scan_push as u32,
                self.wg256_params(),
            );
            let n_blk = vd.div_ceil(8); // COLS=8, keep in sync with deltanet_scan.comp
            self.neutral();
            self.dispatch(
                ks,
                &[
                    Self::vkb(v),
                    Self::vkb(kn),
                    Self::vkb(qn),
                    Self::vkb(dk),
                    Self::vkb(dq),
                    Self::vkb(betag),
                    Self::vkb(gg),
                    Self::vkb(state),
                    Self::vkb(out),
                ],
                2, // state (in/out) + out
                &p3[..scan_push],
                (nv * n_blk) as u32,
            );
        }
    }

    /// Token-serial gated-DeltaNet prefill with the state column REGISTER-resident (norm + gates +
    /// seq). This is the default prefill path at `kd == 128`; `deltanet_chunked_split` remains the
    /// fallback (and the `deltanet.prefill_mode = chunked_split` A/B).
    ///
    /// The chunked delta rule does not actually do less arithmetic than the plain recurrence (~420M
    /// vs ~402M FMA per layer at qwen35/Ornith dims) — it only shortens the dependency chain, and it
    /// pays for that with LDS-resident state, unrollable-blocking runtime trip counts, ~96 workgroup
    /// barriers, and just nv·(vd/8)=256 workgroups. This form keeps the state in registers, uses
    /// single-subgroup workgroups (zero barriers; the two kd-contractions are subgroupAdd), and
    /// launches nv·vd = 2048 workgroups at the same total thread count. See deltanet_seq.comp.
    ///
    /// Scratch (caller-alloc'd, alloc_uninit-safe — every read slot is written by norm/gates):
    /// kn/qn `[rows·nk·kd]` f32, bet/dec `[rows·nv]` f32. No dk/dq — the D/Dq chunk dot matrices
    /// exist only for the chunked triangular solve, which this path does not perform.
    /// `src_stride > 0` selects the `-DSTRIDED` norm/seq builds reading q/k/v from the packed conv
    /// output.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant, and what picks the kernel"
    )]
    pub fn deltanet_seq_split(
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
        src_stride: usize,
        grouped_heads: bool,
    ) {
        self.deltanet_seq_split_impl(
            q,
            k,
            v,
            blog,
            alpha,
            acoef,
            dtbias,
            state,
            out,
            None,
            kn,
            qn,
            bet,
            dec,
            rows,
            nv,
            nk,
            kd,
            vd,
            eps,
            src_stride,
            grouped_heads,
        );
    }

    /// Fused `-DQ8` variant of [`Self::deltanet_seq_split`].
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant, and what picks the kernel"
    )]
    pub fn deltanet_seq_split_q8(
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
        qa: &dyn Buffer,
        dact: &dyn Buffer,
        sact: &dyn Buffer,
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
        src_stride: usize,
        grouped_heads: bool,
    ) {
        self.deltanet_seq_split_impl(
            q,
            k,
            v,
            blog,
            alpha,
            acoef,
            dtbias,
            state,
            out,
            Some((qa, dact, sact)),
            kn,
            qn,
            bet,
            dec,
            rows,
            nv,
            nk,
            kd,
            vd,
            eps,
            src_stride,
            grouped_heads,
        );
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant, and what picks the kernel"
    )]
    fn deltanet_seq_split_impl(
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
        q8: Option<Q8Out<'_>>,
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
        src_stride: usize,
        grouped_heads: bool,
    ) {
        assert!(
            kd == 128,
            "deltanet_seq_split: kd={kd}, its shader takes kd=128 only (RPL=4 register shards)"
        );
        debug_assert!(
            vd.is_multiple_of(DN_SEQ_NCOL),
            "deltanet_seq's NCOL={DN_SEQ_NCOL} column blocking needs NCOL | vd, got vd={vd}"
        );
        let strided = src_stride > 0;
        // pass 1: norm — (token, k-head) grid, 32 lanes each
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
        p1[16..20].copy_from_slice(&(1.0f32 / (kd as f32).sqrt()).to_ne_bytes());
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
        // pass 2: gates — flat rows·nv grid, 256 threads per workgroup
        let kg = self.be.kernel(
            "deltanet_gates_seq",
            crate::kernels::deltanet_gates_seq_spv(),
            6,
            8,
        );
        let mut p2 = [0u8; 8];
        p2[0..4].copy_from_slice(&(rows as u32).to_ne_bytes());
        p2[4..8].copy_from_slice(&(nv as u32).to_ne_bytes());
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
            (rows * nv).div_ceil(256) as u32,
        );
        // pass 3: seq scan
        let (seq_name, seq_spv, seq_push) = match (strided, grouped_heads, q8.is_some()) {
            (false, false, false) => ("deltanet_seq", crate::kernels::deltanet_seq_spv(), 20usize),
            (true, false, false) => (
                "deltanet_seq_strided",
                crate::kernels::deltanet_seq_strided_spv(),
                24usize,
            ),
            (false, true, false) => (
                "deltanet_seq_grouped",
                crate::kernels::deltanet_seq_grouped_spv(),
                20usize,
            ),
            (true, true, false) => (
                "deltanet_seq_grouped_strided",
                crate::kernels::deltanet_seq_grouped_strided_spv(),
                24usize,
            ),
            (false, false, true) => (
                "deltanet_seq_q8",
                crate::kernels::deltanet_seq_q8_spv(),
                20usize,
            ),
            (true, false, true) => (
                "deltanet_seq_strided_q8",
                crate::kernels::deltanet_seq_strided_q8_spv(),
                24usize,
            ),
            (false, true, true) => (
                "deltanet_seq_grouped_q8",
                crate::kernels::deltanet_seq_grouped_q8_spv(),
                20usize,
            ),
            (true, true, true) => (
                "deltanet_seq_grouped_strided_q8",
                crate::kernels::deltanet_seq_grouped_strided_q8_spv(),
                24usize,
            ),
        };
        let mut p3 = [0u8; 24];
        p3[0..4].copy_from_slice(&(rows as u32).to_ne_bytes());
        p3[4..8].copy_from_slice(&(nv as u32).to_ne_bytes());
        p3[8..12].copy_from_slice(&(nk as u32).to_ne_bytes());
        p3[12..16].copy_from_slice(&(kd as u32).to_ne_bytes());
        p3[16..20].copy_from_slice(&(vd as u32).to_ne_bytes());
        if strided {
            p3[20..24].copy_from_slice(&(src_stride as u32).to_ne_bytes());
        }
        if let Some((qa, dact, sact)) = q8 {
            debug_assert!(
                vd.is_multiple_of(32),
                "{seq_name}: fused Q8 requires vd % 32 == 0, got vd={vd}"
            );
            let ks = self.be.kernel_params(
                seq_name,
                seq_spv,
                10,
                seq_push as u32,
                self.deltanet_q8_params(),
            );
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
                    Self::vkb(qa),
                    Self::vkb(dact),
                    Self::vkb(sact),
                ],
                5, // state (in/out) + out + qa + dact + sact
                &p3[..seq_push],
                (nv * (vd / 32)) as u32,
            );
        } else {
            let ks = self.be.kernel_params(
                seq_name,
                seq_spv,
                7,
                seq_push as u32,
                crate::spec::KernelParams::single(self.native_sg(), 1),
            );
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

    /// Causal depthwise conv1d + SiLU, one token (qwen35 SSM input conv). The per-channel history
    /// `state` `[(kconv-1)*cc]` is updated in place; `out` is `[cc]`. See shaders/conv1d_silu.comp.
    /// Resident-BDA route: `w.device_addr()` `Some` forks to the `-DSTREAMED` twin (the only
    /// weight build — see [`Self::conv1d_silu_at`]'s doc).
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub fn conv1d_silu(
        &self,
        qkv: &dyn Buffer,
        w: &dyn Buffer,
        state: &dyn Buffer,
        out: &dyn Buffer,
        rows: usize,
        cc: usize,
        kconv: usize,
    ) {
        self.conv1d_silu_biased(qkv, w, None, state, out, rows, cc, kconv);
    }

    /// Biased or unbiased depthwise causal conv1d + SiLU, token-serial.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub fn conv1d_silu_biased(
        &self,
        qkv: &dyn Buffer,
        w: &dyn Buffer,
        bias: Option<&dyn Buffer>,
        state: &dyn Buffer,
        out: &dyn Buffer,
        rows: usize,
        cc: usize,
        kconv: usize,
    ) {
        let arena_addr = w
            .device_addr()
            .expect("resident-BDA weight: conv1d_silu requires a u64 BDA device address");
        self.conv_seq_at(
            ConvKind::Silu,
            qkv,
            arena_addr,
            bias,
            state,
            out,
            rows,
            cc,
            kconv,
        );
    }

    /// BATCH depthwise conv1d + SiLU (rows ≥ kconv-1): pass 1 computes ALL rows·cc outputs in
    /// parallel from the virtual sequence [state ‖ qkv] (the sequential kernel walked the rows
    /// one by one, shuffling the history each token); pass 2 rebuilds the history from the last
    /// kconv-1 input rows. The recorder's hazard tracking orders pass 2 after pass 1 (pass 1
    /// reads the old state pass 2 overwrites). See shaders/conv1d_silu_par.comp / conv1d_shift.comp.
    /// Resident-BDA route: `w.device_addr()` `Some` forks pass 1 to the `-DSTREAMED` twin (the
    /// only weight build — see [`Self::conv1d_silu_batch_at`]'s doc); pass 2 never reads the
    /// weight, so it is unaffected.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub fn conv1d_silu_batch(
        &self,
        qkv: &dyn Buffer,
        w: &dyn Buffer,
        state: &dyn Buffer,
        out: &dyn Buffer,
        rows: usize,
        cc: usize,
        kconv: usize,
    ) {
        self.conv1d_silu_batch_biased(qkv, w, None, state, out, rows, cc, kconv);
    }

    /// Biased or unbiased batch depthwise causal conv1d + SiLU (pass 1 parallel + pass 2 shift).
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub fn conv1d_silu_batch_biased(
        &self,
        qkv: &dyn Buffer,
        w: &dyn Buffer,
        bias: Option<&dyn Buffer>,
        state: &dyn Buffer,
        out: &dyn Buffer,
        rows: usize,
        cc: usize,
        kconv: usize,
    ) {
        let arena_addr = w
            .device_addr()
            .expect("resident-BDA weight: conv1d_silu_batch requires a u64 BDA device address");
        self.conv_batch_at(
            ConvKind::Silu,
            qkv,
            arena_addr,
            bias,
            state,
            out,
            rows,
            cc,
            kconv,
        );
    }

    /// Arena-addressed body of [`Self::conv1d_silu`] (the qwen35 SSM input conv weight read
    /// through a typed 64-bit buffer_reference — see `shaders/conv1d_silu.comp`'s STREAMED doc).
    /// Binding 1 (the old resident build's weight SSBO) takes a harmless FILLER (`qkv`).
    /// Production routes here through [`Self::conv1d_silu`] (the weight's own BDA address);
    /// parity tests call it directly with an explicit arena address.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub fn conv1d_silu_at(
        &self,
        qkv: &dyn Buffer,
        arena_addr: u64,
        state: &dyn Buffer,
        out: &dyn Buffer,
        rows: usize,
        cc: usize,
        kconv: usize,
    ) {
        self.conv_seq_at(
            ConvKind::Silu,
            qkv,
            arena_addr,
            None,
            state,
            out,
            rows,
            cc,
            kconv,
        );
    }

    /// LFM's gated short convolution (`Op::ShortConv`), token-serial: `bcx` is the
    /// `[rows, 3*cc]` B | C | X in-projection, `out` `[rows, cc]` is C ⊙ conv(B ⊙ X), and the
    /// history `state` `[(kconv-1)*cc]` (of B ⊙ X) is updated in place. The `-DSHORTCONV` build of
    /// `shaders/conv1d_silu.comp`, weight read through its BDA address like [`Self::conv1d_silu`].
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub fn shortconv(
        &self,
        bcx: &dyn Buffer,
        w: &dyn Buffer,
        state: &dyn Buffer,
        out: &dyn Buffer,
        rows: usize,
        cc: usize,
        kconv: usize,
    ) {
        let arena_addr = w
            .device_addr()
            .expect("resident-BDA weight: shortconv requires a u64 BDA device address");
        self.conv_seq_at(
            ConvKind::Short,
            bcx,
            arena_addr,
            None,
            state,
            out,
            rows,
            cc,
            kconv,
        );
    }

    /// [`Self::shortconv`] for `rows ≥ kconv-1`: every output in parallel, then the history
    /// rebuilt from the last `kconv-1` rows — the [`Self::conv1d_silu_batch`] two-pass shape.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub fn shortconv_batch(
        &self,
        bcx: &dyn Buffer,
        w: &dyn Buffer,
        state: &dyn Buffer,
        out: &dyn Buffer,
        rows: usize,
        cc: usize,
        kconv: usize,
    ) {
        let arena_addr = w
            .device_addr()
            .expect("resident-BDA weight: shortconv_batch requires a u64 BDA device address");
        self.conv_batch_at(
            ConvKind::Short,
            bcx,
            arena_addr,
            None,
            state,
            out,
            rows,
            cc,
            kconv,
        );
    }

    /// LFM's gated short convolution + `quant_q8` (`conv1d_silu.comp`'s `-DSHORTCONV -DQ8`
    /// build): `out` and `(qa, dact, sact)` in one dispatch, bit-identical to [`Self::shortconv`]
    /// followed by [`Self::quant_q8`]. Caller guarantees `cc > 0 && cc % 32 == 0` and
    /// `rows * cc` fits `u32`.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant, and the token-serial output"
    )]
    pub fn shortconv_q8(
        &self,
        bcx: &dyn Buffer,
        w: &dyn Buffer,
        state: &dyn Buffer,
        out: &dyn Buffer,
        qa: &dyn Buffer,
        dact: &dyn Buffer,
        sact: &dyn Buffer,
        rows: usize,
        cc: usize,
        kconv: usize,
    ) {
        let arena_addr = w
            .device_addr()
            .expect("resident-BDA weight: shortconv_q8 requires a u64 BDA device address");
        let params = self.wg256_q8_params();
        let kern = self.be.kernel_params(
            "shortconv_q8",
            crate::kernels::shortconv_q8_spv(),
            7,
            20,
            params,
        );
        let mut push = [0u8; 20];
        push[0..4].copy_from_slice(&(rows as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(cc as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(kconv as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(arena_addr as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&((arena_addr >> 32) as u32).to_ne_bytes());
        self.rounds_tail(
            Rounds::ActInt8(Q8_PLAIN),
            Outputs {
                full: 2,
                rounded: 3,
            },
        );
        self.dispatch(
            kern,
            &[
                Self::vkb(bcx),
                Self::vkb(bcx),
                Self::vkb(state),
                Self::vkb(out),
                Self::vkb(qa),
                Self::vkb(dact),
                Self::vkb(sact),
            ],
            5, // state (in/out), out, qa, dact, sact
            &push,
            (cc as u32).div_ceil(params.sg * params.warps),
        );
    }

    /// [`Self::shortconv_q8`] for `rows ≥ kconv-1`: pass 1 quantizes all outputs into
    /// `(qa, dact, sact)`, then pass 2 rebuilds the history — the [`Self::shortconv_batch`]
    /// shape on the `-DQ8` build. Caller guarantees `cc > 0 && cc % 32 == 0`.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub fn shortconv_batch_q8(
        &self,
        bcx: &dyn Buffer,
        w: &dyn Buffer,
        state: &dyn Buffer,
        out: &dyn Buffer,
        qa: &dyn Buffer,
        dact: &dyn Buffer,
        sact: &dyn Buffer,
        rows: usize,
        cc: usize,
        kconv: usize,
    ) {
        let arena_addr = w
            .device_addr()
            .expect("resident-BDA weight: shortconv_batch_q8 requires a u64 BDA device address");
        self.shortconv_par_q8_at(bcx, arena_addr, state, out, qa, dact, sact, rows, cc, kconv);
        self.conv_shift(ConvKind::Short, bcx, state, rows, cc, kconv);
    }

    /// The `-DQ8` pass-1 dispatch of [`Self::shortconv_batch_q8`] (a dispatch helper of its own so
    /// the rounding mark covers only the narrow output).
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    fn shortconv_par_q8_at(
        &self,
        bcx: &dyn Buffer,
        arena_addr: u64,
        state: &dyn Buffer,
        out: &dyn Buffer,
        qa: &dyn Buffer,
        dact: &dyn Buffer,
        sact: &dyn Buffer,
        rows: usize,
        cc: usize,
        kconv: usize,
    ) {
        let mut push = [0u8; 20];
        push[0..4].copy_from_slice(&(rows as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(cc as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(kconv as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(arena_addr as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&((arena_addr >> 32) as u32).to_ne_bytes());
        let params = self.wg256_q8_params();
        let k1 = self.be.kernel_params(
            "shortconv_par_q8",
            crate::kernels::shortconv_par_q8_spv(),
            7,
            20,
            params,
        );
        self.rounds_tail(Rounds::ActInt8(Q8_PLAIN), Outputs::RESULT_THEN_Q8);
        self.dispatch_wide(
            k1,
            &[
                Self::vkb(bcx),
                Self::vkb(bcx),
                Self::vkb(state),
                Self::vkb(out),
                Self::vkb(qa),
                Self::vkb(dact),
                Self::vkb(sact),
            ],
            4, // out, qa, dact, sact
            &push,
            ((rows * cc) as u32).div_ceil(params.sg * params.warps),
        );
    }

    /// The token-serial conv dispatch [`Self::conv1d_silu_at`] and [`Self::shortconv`] share;
    /// `kind` picks the shader build.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant, and what picks the kernel"
    )]
    fn conv_seq_at(
        &self,
        kind: ConvKind,
        qkv: &dyn Buffer,
        arena_addr: u64,
        bias: Option<&dyn Buffer>,
        state: &dyn Buffer,
        out: &dyn Buffer,
        rows: usize,
        cc: usize,
        kconv: usize,
    ) {
        let kern = match (kind, bias.is_some()) {
            (ConvKind::Silu, false) => {
                self.be
                    .kernel("conv1d_silu", crate::kernels::conv1d_silu_spv(), 4, 20)
            }
            (ConvKind::Silu, true) => self.be.kernel(
                "conv1d_silu_bias",
                crate::kernels::conv1d_silu_bias_spv(),
                4,
                20,
            ),
            (ConvKind::Short, _) => {
                debug_assert!(bias.is_none(), "shortconv does not take a bias");
                self.be
                    .kernel("shortconv", crate::kernels::shortconv_spv(), 4, 20)
            }
        };
        let mut push = [0u8; 20];
        push[0..4].copy_from_slice(&(rows as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(cc as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(kconv as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(arena_addr as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&((arena_addr >> 32) as u32).to_ne_bytes());
        let b1 = bias.unwrap_or(qkv);
        self.neutral();
        self.dispatch(
            kern,
            &[
                Self::vkb(qkv),
                Self::vkb(b1),
                Self::vkb(state),
                Self::vkb(out),
            ],
            2, // state (in/out) + out
            &push,
            (cc as u32).div_ceil(256),
        );
    }

    /// Arena-addressed body of [`Self::conv1d_silu_batch`]'s pass-1 dispatch (see
    /// `shaders/conv1d_silu_par.comp`'s STREAMED doc). Pass 2 (`conv1d_shift`) never reads the
    /// weight, so it stays the same dispatch regardless of the weight's residency — both legs
    /// share it. Binding 1 takes a harmless FILLER (`qkv`). Production routes here through
    /// [`Self::conv1d_silu_batch`] (the weight's own BDA address); parity tests call it directly
    /// with an explicit arena address.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub fn conv1d_silu_batch_at(
        &self,
        qkv: &dyn Buffer,
        arena_addr: u64,
        state: &dyn Buffer,
        out: &dyn Buffer,
        rows: usize,
        cc: usize,
        kconv: usize,
    ) {
        self.conv_batch_at(
            ConvKind::Silu,
            qkv,
            arena_addr,
            None,
            state,
            out,
            rows,
            cc,
            kconv,
        );
    }

    /// The two-pass batch conv dispatch [`Self::conv1d_silu_batch_at`] and
    /// [`Self::shortconv_batch`] share; `kind` picks the shader builds.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant, and what picks the kernel"
    )]
    fn conv_batch_at(
        &self,
        kind: ConvKind,
        qkv: &dyn Buffer,
        arena_addr: u64,
        bias: Option<&dyn Buffer>,
        state: &dyn Buffer,
        out: &dyn Buffer,
        rows: usize,
        cc: usize,
        kconv: usize,
    ) {
        debug_assert!(rows >= kconv - 1, "the batch conv needs rows ≥ kconv-1");
        let mut push = [0u8; 20];
        push[0..4].copy_from_slice(&(rows as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(cc as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(kconv as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(arena_addr as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&((arena_addr >> 32) as u32).to_ne_bytes());
        let k1 = match (kind, bias.is_some()) {
            (ConvKind::Silu, false) => self.be.kernel(
                "conv1d_silu_par",
                crate::kernels::conv1d_silu_par_spv(),
                4,
                20,
            ),
            (ConvKind::Silu, true) => self.be.kernel(
                "conv1d_silu_par_bias",
                crate::kernels::conv1d_silu_par_bias_spv(),
                4,
                20,
            ),
            (ConvKind::Short, _) => {
                debug_assert!(bias.is_none(), "shortconv does not take a bias");
                self.be
                    .kernel("shortconv_par", crate::kernels::shortconv_par_spv(), 4, 20)
            }
        };
        let b1 = bias.unwrap_or(qkv);
        self.neutral();
        self.dispatch_wide(
            k1,
            &[
                Self::vkb(qkv),
                Self::vkb(b1),
                Self::vkb(state),
                Self::vkb(out),
            ],
            1, // out only (state is read-only here)
            &push,
            ((rows * cc) as u32).div_ceil(256),
        );
        self.conv_shift(kind, qkv, state, rows, cc, kconv);
    }

    /// Pass 2 of the two-pass batch conv: rebuild the per-channel history from the last
    /// `kconv - 1` input rows.
    fn conv_shift(
        &self,
        kind: ConvKind,
        qkv: &dyn Buffer,
        state: &dyn Buffer,
        rows: usize,
        cc: usize,
        kconv: usize,
    ) {
        let mut push2 = [0u8; 12];
        push2[0..4].copy_from_slice(&(rows as u32).to_ne_bytes());
        push2[4..8].copy_from_slice(&(cc as u32).to_ne_bytes());
        push2[8..12].copy_from_slice(&(kconv as u32).to_ne_bytes());
        let k2 = match kind {
            ConvKind::Silu => {
                self.be
                    .kernel("conv1d_shift", crate::kernels::conv1d_shift_spv(), 2, 12)
            }
            ConvKind::Short => self.be.kernel(
                "shortconv_shift",
                crate::kernels::shortconv_shift_spv(),
                2,
                12,
            ),
        };
        self.neutral();
        self.dispatch_wide(
            k2,
            &[Self::vkb(qkv), Self::vkb(state)],
            1, // state out
            &push2,
            (((kconv - 1) * cc) as u32).div_ceil(256),
        );
    }

    /// Mamba-2 scalar-decay selective state-space scan (`mamba2.comp`, `Op::Mamba2`).
    /// Mutates `state` (`[nh, hd, ds]`) in place and writes `dst` (`[rows, nh, hd]`).
    /// Selects the pinned-32 0-LDS `mamba2_d128` build when `ds == 128` and `hd` is even,
    /// otherwise the wave-portable `mamba2` build (register-resident for `ds <= 256`).
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub fn mamba2(
        &self,
        x: &dyn Buffer,
        b: &dyn Buffer,
        c: &dyn Buffer,
        dt: &dyn Buffer,
        a: &dyn Buffer,
        d: &dyn Buffer,
        dt_bias: &dyn Buffer,
        state: &dyn Buffer,
        dst: &dyn Buffer,
        rows: usize,
        nh: usize,
        hd: usize,
        ds: usize,
        ng: usize,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let total_ch = nh
            .checked_mul(hd)
            .and_then(|v| u32::try_from(v).ok())
            .ok_or_else(|| {
                be(format!(
                    "mamba2: n_head ({nh}) * head_dim ({hd}) exceeds u32 workgroup count"
                ))
            })?;
        let mut push = [0u8; 20];
        push[0..4].copy_from_slice(&(rows as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(nh as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(hd as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(ds as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&(ng as u32).to_ne_bytes());
        let bufs = [
            Self::vkb(x),
            Self::vkb(b),
            Self::vkb(c),
            Self::vkb(dt),
            Self::vkb(a),
            Self::vkb(d),
            Self::vkb(dt_bias),
            Self::vkb(state),
            Self::vkb(dst),
        ];
        let d128_params = crate::spec::KernelParams::single(self.native_sg(), 1);
        let fast_d128 = ds == 128
            && hd.is_multiple_of(2)
            && self.be.admits(
                crate::kernels::mamba2_d128_spv(),
                crate::spec::Shape::Params(d128_params),
            );
        if fast_d128 {
            let k = self.be.kernel_params(
                "mamba2_d128",
                crate::kernels::mamba2_d128_spv(),
                9,
                20,
                d128_params,
            );
            self.neutral();
            self.dispatch_wide(k, &bufs, 2, &push, total_ch / 2);
        } else {
            let k = self.be.kernel_params(
                "mamba2",
                crate::kernels::mamba2_spv(),
                9,
                20,
                self.wg64_native_params(),
            );
            self.neutral();
            self.dispatch_wide(k, &bufs, 2, &push, total_ch);
        }
        Ok(())
    }
}
