//! The EXL3 trellis kernels' part of the recorder (plan 31 S7d): `exl3_dequant.comp`, the trellis
//! to the exact fp16 `W_hat` for the f16 GEMM, and `exl3_mmv.comp`, the decode GEMV over the
//! trellis itself. Both take the weight as the stored int16 tensor read as little-endian u32
//! words, `[in / 16, out / 16]` tiles of `8 * bits` words each. The Hadamard rotations around them
//! are graph ops (`Recorder::hadamard`); nothing here applies a scale or a rotation.

use super::*;

/// The bit widths per weight the kernels decode (`infr_gguf::exl3::BITS`).
const EXL3_BITS: std::ops::RangeInclusive<usize> = infr_gguf::exl3::BITS;
/// Workgroup widths of `exl3_dequant`, in tiles: the values `exl3_dequant.tiles` admits, each a
/// build of `build.rs`.
const EXL3_DEQUANT_TILES: [usize; 3] = [2, 4, 8];
/// Workgroup widths of `exl3_mmv`, in 16-column strips: the values `exl3_mmv.warps` admits.
const EXL3_MMV_WARPS: [usize; 3] = [1, 2, 4];

macro_rules! build_spv {
    ($name:literal) => {{
        const BYTES: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/", $name, ".spv"));
        static S: std::sync::OnceLock<Vec<u32>> = std::sync::OnceLock::new();
        (
            $name,
            S.get_or_init(|| crate::gemm::spv_words(BYTES)).as_slice(),
        )
    }};
}

/// The `exl3_dequant` build of `tiles` tiles per workgroup.
fn exl3_dequant_spv(tiles: usize) -> Option<(&'static str, &'static [u32])> {
    Some(match tiles {
        2 => build_spv!("exl3_dequant_t2"),
        4 => build_spv!("exl3_dequant_t4"),
        8 => build_spv!("exl3_dequant_t8"),
        _ => return None,
    })
}

/// The `exl3_mmv` build of `warps` strips per workgroup.
fn exl3_mmv_spv(warps: usize) -> Option<(&'static str, &'static [u32])> {
    Some(match warps {
        1 => build_spv!("exl3_mmv_w1"),
        2 => build_spv!("exl3_mmv_w2"),
        4 => build_spv!("exl3_mmv_w4"),
        _ => return None,
    })
}

/// The geometry both kernels need: a 16-multiple on each side, a width the format packs, and every
/// index the shaders form in `u32` in range. Returns the tile grid `(in / 16, out / 16)`.
fn check_exl3(what: &str, in_f: usize, out_f: usize, bits: usize) -> Result<(usize, usize)> {
    let tile = infr_gguf::exl3::TILE;
    if !EXL3_BITS.contains(&bits) {
        return Err(be(format!("{what}: {bits} bits is not a width EXL3 packs")));
    }
    if in_f == 0 || out_f == 0 || !in_f.is_multiple_of(tile) || !out_f.is_multiple_of(tile) {
        return Err(be(format!(
            "{what}: [{in_f}, {out_f}] is not a non-empty multiple of {tile} on each side"
        )));
    }
    // The dequantizer addresses its output by element, the GEMV the trellis by tile word.
    let tiles = (in_f / tile) * (out_f / tile);
    let fits = in_f
        .checked_mul(out_f)
        .is_some_and(|e| u32::try_from(e).is_ok())
        && tiles
            .checked_mul(8 * bits)
            .is_some_and(|w| u32::try_from(w).is_ok());
    if !fits {
        return Err(be(format!(
            "{what}: [{in_f}, {out_f}] at {bits} bits exceeds the shader's u32 indices"
        )));
    }
    Ok((in_f / tile, out_f / tile))
}

/// `buf` holds at least `bytes`: the kernels index the buffers they are given unguarded, so a
/// short one is refused here, naming it.
fn need_bytes(what: &str, name: &str, buf: &dyn Buffer, bytes: usize) -> Result<()> {
    if buf.len_bytes() < bytes {
        return Err(be(format!(
            "{what}: {name} holds {} bytes, the kernel reads or writes {bytes}",
            buf.len_bytes()
        )));
    }
    Ok(())
}

impl Recorder<'_> {
    /// Expand the trellis `trellis` (`[in_f / 16, out_f / 16]` tiles at `bits` bits) into the
    /// fp16 `W_hat` in `dst`, `out_f` rows of `in_f` values, two to a u32 (GGUF order, the layout
    /// of an f16 weight), bit for bit what `infr_gguf::exl3::dequant_exl3_rotated` makes. Takes
    /// `exl3_dequant.tiles` tiles per workgroup.
    pub fn exl3_dequant(
        &self,
        trellis: &dyn Buffer,
        dst: &dyn Buffer,
        in_f: usize,
        out_f: usize,
        bits: usize,
    ) -> Result<()> {
        self.exl3_dequant_tiles(
            trellis,
            dst,
            in_f,
            out_f,
            bits,
            self.tuning().exl3_dequant_tiles,
        )
    }

    /// [`Self::exl3_dequant`] at an explicit `tiles` (2, 4 or 8) per workgroup.
    pub fn exl3_dequant_tiles(
        &self,
        trellis: &dyn Buffer,
        dst: &dyn Buffer,
        in_f: usize,
        out_f: usize,
        bits: usize,
        tiles: usize,
    ) -> Result<()> {
        let (tk, tn) = check_exl3("exl3_dequant", in_f, out_f, bits)?;
        let Some((name, spv)) = exl3_dequant_spv(tiles) else {
            return Err(be(format!(
                "exl3_dequant: {tiles} tiles per workgroup is not one of {EXL3_DEQUANT_TILES:?}"
            )));
        };
        let n_tiles = tk * tn;
        need_bytes(
            "exl3_dequant",
            "the trellis",
            trellis,
            n_tiles * 8 * bits * 4,
        )?;
        need_bytes("exl3_dequant", "dst", dst, in_f * out_f * 2)?;
        let k = self.be.kernel(name, spv, 2, 16);
        let mut pc = Vec::with_capacity(16);
        for w in [in_f, out_f, bits, n_tiles] {
            pc.extend_from_slice(&(w as u32).to_ne_bytes());
        }
        // The f16 `W_hat` is the format's own definition, bit-exact with the host, not a rounding
        // this dispatch adds to a model's arithmetic: neutral. The GEMM that reads it as its
        // weight declares `Weight::F16 { exact: true }` (plan 31 S7d-3; `precision.rs`'s
        // `Narrow::Exact`).
        self.neutral();
        self.dispatch_wide(
            k,
            &[Self::vkb(trellis), Self::vkb(dst)],
            1,
            &pc,
            n_tiles.div_ceil(tiles) as u32,
        );
        Ok(())
    }

    /// Declare that the dispatch recorded next reads `scratch`, the buffer [`Self::exl3_dequant`]
    /// wrote, by device address. The f16 GEMM takes its weight as an address, so none of its
    /// bindings names the scratch and the hazard tracker would not order the GEMM after the
    /// dequantizer, nor the next dequantizer after the GEMM: this records the read, which barriers
    /// after the write and makes the next write a write-after-read.
    pub fn read_by_address(&self, scratch: &dyn Buffer) {
        self.sync(&[Self::vkb(scratch).buffer], &[], false);
    }

    /// The k ranges [`Self::exl3_mmv`] cuts an `in_f`-wide input into by default:
    /// `exl3_mmv.split_k`, but never more than the input has 16-row tiles. The partials buffer
    /// it takes, when this is above 1, holds `splits * out_f` f32 values.
    pub fn exl3_mmv_splits(&self, in_f: usize) -> usize {
        self.tuning()
            .exl3_mmv_split_k
            .min(in_f / infr_gguf::exl3::TILE)
            .max(1)
    }

    /// Decode GEMV over the trellis: `y[0..out_f] = x[0..in_f] · W_hat`, `x` an f32 activation
    /// already rotated by `Op::Hadamard` and `y` still in the rotated basis. `W_hat` is decoded in
    /// registers at the fp16 value [`Self::exl3_dequant`] stores. With `splits > 1` the k ranges
    /// write `splits` planes of `out_f` f32 into `partials` (at least `splits * out_f * 4`
    /// bytes), which `splitk_reduce` sums into `y`; with 1 `y` is written directly and `partials`
    /// is not touched. Takes `exl3_mmv.warps` strips per workgroup.
    #[allow(clippy::too_many_arguments)]
    pub fn exl3_mmv(
        &self,
        trellis: &dyn Buffer,
        x: &dyn Buffer,
        partials: &dyn Buffer,
        y: &dyn Buffer,
        in_f: usize,
        out_f: usize,
        bits: usize,
        splits: usize,
    ) -> Result<()> {
        self.exl3_mmv_warps(
            trellis,
            x,
            partials,
            y,
            in_f,
            out_f,
            bits,
            splits,
            self.tuning().exl3_mmv_warps,
        )
    }

    /// [`Self::exl3_mmv`] at an explicit `warps` (1, 2 or 4) strips per workgroup.
    #[allow(clippy::too_many_arguments)]
    pub fn exl3_mmv_warps(
        &self,
        trellis: &dyn Buffer,
        x: &dyn Buffer,
        partials: &dyn Buffer,
        y: &dyn Buffer,
        in_f: usize,
        out_f: usize,
        bits: usize,
        splits: usize,
        warps: usize,
    ) -> Result<()> {
        let (tk, tn) = check_exl3("exl3_mmv", in_f, out_f, bits)?;
        if splits == 0 || splits > tk {
            return Err(be(format!(
                "exl3_mmv: {splits} k ranges over {tk} tiles of the input"
            )));
        }
        let Some((name, spv)) = exl3_mmv_spv(warps) else {
            return Err(be(format!(
                "exl3_mmv: {warps} warps per workgroup is not one of {EXL3_MMV_WARPS:?}"
            )));
        };
        need_bytes("exl3_mmv", "the trellis", trellis, tk * tn * 8 * bits * 4)?;
        need_bytes("exl3_mmv", "x", x, in_f * 4)?;
        need_bytes("exl3_mmv", "y", y, out_f * 4)?;
        if splits > 1 {
            need_bytes("exl3_mmv", "partials", partials, splits * out_f * 4)?;
        }
        let groups = tn.div_ceil(warps) * splits;
        let Ok(groups) = u32::try_from(groups) else {
            return Err(be(format!("exl3_mmv: {groups} workgroups exceed u32")));
        };
        let k = self.be.kernel(name, spv, 3, 16);
        let mut pc = Vec::with_capacity(16);
        for w in [in_f, out_f, bits, splits] {
            pc.extend_from_slice(&(w as u32).to_ne_bytes());
        }
        let out = if splits == 1 { y } else { partials };
        self.math(om::F32_LINEAR);
        self.dispatch_wide(
            k,
            &[Self::vkb(trellis), Self::vkb(x), Self::vkb(out)],
            1,
            &pc,
            groups,
        );
        if splits > 1 {
            let rk = self
                .be
                .kernel("splitk_reduce", crate::gemm::splitk_reduce_spv(), 2, 12);
            let mut rp = Vec::with_capacity(12);
            for w in [out_f, splits, out_f] {
                rp.extend_from_slice(&(w as u32).to_ne_bytes());
            }
            self.neutral();
            self.dispatch_wide(
                rk,
                &[Self::vkb(partials), Self::vkb(y)],
                1,
                &rp,
                out_f.div_ceil(SPLITK_REDUCE_WG) as u32,
            );
        }
        Ok(())
    }
}
