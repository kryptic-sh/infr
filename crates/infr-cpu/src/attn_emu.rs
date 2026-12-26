//! The emulated reference's attention: the roundings a GPU attention kernel
//! declared (`infr_core::precision::Precision::Attention`), applied to the CPU's `Op::Attention`.
//!
//! Q, K and V are rounded where the arms in `exec/` read them ([`AttnEmu::round`]). A kernel
//! that also rounds its scores or probabilities, scales Q before the dot, or runs an online
//! softmax over blocks of keys takes the rows of this module ([`AttnEmu::attend`]) in place of
//! the reference's own, which it leaves alone:
//!
//! - The three-pass cooperative-matrix attention (`attn_qk`, `attn_softmax`, `attn_pv`): Q scaled
//!   and rounded to f16 again, f32 scores that carry no later scale, the row's softmax over those
//!   scores, and f16 probabilities (`exp(s - max) · (1 / sum)`) into P·V.
//! - The flash kernels (`attn_flash_softmax.glsl`): f32 scores against a running max that moves
//!   with each block of [`AttnEmu::kv_tile`] keys, f16 probabilities against that max into P·V, the
//!   row's sum over the probabilities before they round, and the sum and the output rescaled by
//!   `exp(old max - new max)` when the max moves. They are causal, and their blocks start at key 0.
//! - A block-wise kernel that also reads a sliding window declares its blocks on a fixed grid of
//!   key positions ([`AttnEmu::kv_tile_aligned`]), so a row's blocks follow from its window alone.
//!
//! **Not reproduced:** the summation order of a dot, of a row's sum and of P·V (a cooperative
//! matrix, a subgroup reduction and a split-K partition each sum in an order of their own), the
//! flash kernels' split-K boundaries (each split restarts its running max, and the combine
//! merges them), the GPU's `exp` and reciprocal (the emulation's are correctly rounded), and a
//! multiply and add the driver contracts into an fma. Compressed segments, sinks and key biases
//! have no kernel that rounds anything, so a table that rounds past Q, K and V refuses them.

use crate::kernels::Dots;
use crate::pool::SpinPool;
use infr_core::DType;
use infr_core::emulate;
use infr_core::math;
use infr_core::precision::{KvRead, Precision, Round, Rounds};

/// The running max a flash kernel starts a row at (`mrow[r] = -1e30`).
const FLASH_MAX_INIT: f32 = -1e30;

/// How one attention op is emulated.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttnEmu {
    /// What Q is rounded to.
    pub q: Round,
    /// What K is rounded to on its way into the dot.
    pub k: Round,
    /// What V is rounded to on its way into P·V.
    pub v: Round,
    /// What the scores are rounded to.
    pub s: Round,
    /// What the probabilities are rounded to.
    pub p: Round,
    /// Q is multiplied by the score scale and rounded to f16 again, so the dot is the score.
    pub q_scaled: bool,
    /// The keys per block of an online softmax, or `None` for one over the whole row.
    pub kv_tile: Option<usize>,
    /// The blocks lie on multiples of `kv_tile` key positions, so a windowed row has them too.
    pub kv_tile_aligned: bool,
}

impl AttnEmu {
    /// The f32 reference: nothing rounded.
    pub const F32: Self = Self {
        q: Round::None,
        k: Round::None,
        v: Round::None,
        s: Round::None,
        p: Round::None,
        q_scaled: false,
        kv_tile: None,
        kv_tile_aligned: false,
    };

    /// `precision`, the one the attention op `name` declared, as an emulation. `rounds` are the
    /// roundings the op's other dispatches wrote and `kv` the KV formats it read.
    pub(crate) fn from_precision(
        name: &str,
        precision: Precision,
        rounds: &[(Rounds, &str)],
        kv: &[DType],
    ) -> Result<Self, String> {
        let Precision::Attention {
            q,
            k,
            v,
            s,
            p,
            q_scaled,
            kv_tile,
            kv_tile_aligned,
            ..
        } = precision
        else {
            return Err(format!("an attention op declared {precision:?}"));
        };
        let emu = |k, v| Self {
            q,
            k,
            v,
            s,
            p,
            q_scaled,
            kv_tile: kv_tile.map(|t| t as usize),
            kv_tile_aligned,
        };
        if name == "Mla" {
            // `mla.comp` computes in f32 throughout, so anything else is a declaration this
            // emulation was not written for.
            let all_f32 = Self::F32;
            return if emu(Round::None, Round::None) == all_f32
                && k == KvRead::Stored
                && v == KvRead::Stored
            {
                Ok(all_f32)
            } else {
                Err(format!("Mla declared {precision:?}, not f32 throughout"))
            };
        }
        if kv_tile == Some(0) {
            return Err("an attention op declared a block of 0 keys".into());
        }
        if kv_tile_aligned && kv_tile.is_none() {
            return Err("an attention op declared aligned blocks of keys and no block".into());
        }
        if q == Round::F16Exp15 || s == Round::F16Exp15 {
            return Err(format!(
                "an attention op declared {precision:?}: a query or a score passes 2, where \
                 F16Exp15 holds only infinity"
            ));
        }
        // A dequantize prepass, or the cast of an f32 cache, leaves the f16 scratch the kernel
        // reads. The report does not say which side it holds, which only matters when the two
        // sides are in different formats.
        let scratch = rounds
            .iter()
            .any(|(r, _)| matches!(r, Rounds::KvDequantF16 | Rounds::F16));
        if scratch && kv.len() > 1 {
            return Err(format!(
                "K and V are in different formats ({kv:?}) and the op wrote an f16 scratch: \
                 which side it holds is not filed"
            ));
        }
        let read = |r: KvRead| {
            if scratch || r == KvRead::F16Inline {
                Round::F16
            } else {
                Round::None
            }
        };
        Ok(emu(read(k), read(v)))
    }

    /// Whether the rows of [`Self::attend`] compute this, rather than the reference's own over
    /// rounded Q, K and V.
    pub(crate) fn needs_rows(&self) -> bool {
        self.s != Round::None || self.p != Round::None || self.q_scaled || self.kv_tile.is_some()
    }

    /// `xs` rounded as `r` declares.
    pub(crate) fn round(r: Round, xs: &mut [f32]) {
        if r != Round::None {
            for x in xs {
                *x = emulate::round(r, *x);
            }
        }
    }

    /// Every (query row, head) of `g` attended, into `out` (`[rows, n_head, head_dim]`). `g`'s
    /// Q, K and V are already rounded. Refused where this table rounds past Q, K and V and `g`
    /// has what no kernel that does so reads.
    pub(crate) fn attend(
        &self,
        pool: &SpinPool,
        dots: Dots,
        g: &Geometry,
        out: &mut [f32],
    ) -> Result<(), String> {
        if g.extras {
            return Err(
                "attention rounding scores or probabilities over a compressed segment, sinks or \
                 a key bias: no kernel declares it"
                    .into(),
            );
        }
        if self.kv_tile.is_some() && g.canvas_lo.is_some() {
            return Err(
                "an online softmax over blocks declared on a bidirectional mask: the flash \
                 kernels are causal only"
                    .into(),
            );
        }
        if self.kv_tile.is_some() && g.window > 0 && !self.kv_tile_aligned {
            return Err(
                "an online softmax over blocks declared on a windowed mask without saying where \
                 the blocks lie: a flash kernel that does not is causal only"
                    .into(),
            );
        }
        assert_eq!(out.len(), g.rows * g.nh * g.hd);
        pool.for_chunks_mut(out, g.hd, g.nh, &|c, o| {
            self.row(dots, g, c / g.nh, c % g.nh, o)
        });
        Ok(())
    }

    /// Query row `ti` of head `h`, into `o` (`head_dim` long).
    fn row(&self, dots: Dots, g: &Geometry, ti: usize, h: usize, o: &mut [f32]) {
        o.fill(0.0);
        let kvh = h / (g.nh / g.nkv);
        let abs = g.pos + ti;
        let (lo, hi) = match g.canvas_lo {
            Some(lo) => (lo, g.kv_len),
            None if g.window > 0 && abs + 1 > g.window => (abs + 1 - g.window, abs + 1),
            None => (0, abs + 1),
        };
        if hi <= lo {
            return;
        }
        let q = &g.qs[(ti * g.nh + h) * g.hd..][..g.hd];
        let scaled: Vec<f32>;
        let q = if self.q_scaled {
            scaled = q
                .iter()
                .map(|&x| emulate::round(Round::F16, x * g.scale))
                .collect();
            &scaled
        } else {
            q
        };
        // Key `j`'s cache row, `j % cap_rows` on a ring.
        let at = |j: usize| {
            let r = if g.cap_rows > 0 { j % g.cap_rows } else { j };
            (r * g.nkv + kvh) * g.hd
        };
        let score = |j: usize| {
            let raw = dots.dot(q, &g.ks[at(j)..][..g.hd]);
            emulate::round(self.s, if self.q_scaled { raw } else { raw * g.scale })
        };
        let value = |j: usize| &g.vs[at(j)..][..g.hd];
        match self.kv_tile {
            None => {
                let mut e: Vec<f32> = (lo..hi).map(score).collect();
                let max = e.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                math::exp_sub_slice(&mut e, max);
                let inv = 1.0 / e.iter().sum::<f32>();
                for (j, &x) in (lo..hi).zip(&e) {
                    dots.axpy(o, value(j), emulate::round(self.p, x * inv));
                }
            }
            Some(tile) => {
                let (mut max, mut sum) = (FLASH_MAX_INIT, 0.0f32);
                let mut e = vec![0.0f32; tile];
                // A causal row starts at key 0, on the grid either way.
                let start = if self.kv_tile_aligned {
                    lo - lo % tile
                } else {
                    lo
                };
                for grid in (start..hi).step_by(tile) {
                    let (b0, b1) = (grid.max(lo), (grid + tile).min(hi));
                    let e = &mut e[..b1 - b0];
                    for (x, j) in e.iter_mut().zip(b0..b1) {
                        *x = score(j);
                    }
                    let new_max = e.iter().fold(max, |m, &s| m.max(s));
                    let corr = math::exp(max - new_max);
                    math::exp_sub_slice(e, new_max);
                    sum = sum * corr + e.iter().sum::<f32>();
                    o.iter_mut().for_each(|x| *x *= corr);
                    for (j, &x) in (b0..b1).zip(&*e) {
                        dots.axpy(o, value(j), emulate::round(self.p, x));
                    }
                    max = new_max;
                }
                if sum > 0.0 {
                    o.iter_mut().for_each(|x| *x /= sum);
                } else {
                    o.fill(0.0);
                }
            }
        }
    }
}

/// What [`AttnEmu::attend`] reads of one `Op::Attention`.
pub struct Geometry<'a> {
    /// `[rows, n_head, head_dim]`.
    pub qs: &'a [f32],
    /// The cache rows, `[cache rows, n_kv, head_dim]`.
    pub ks: &'a [f32],
    pub vs: &'a [f32],
    pub rows: usize,
    pub kv_len: usize,
    pub nh: usize,
    pub nkv: usize,
    pub hd: usize,
    pub scale: f32,
    /// The absolute position of query row 0.
    pub pos: usize,
    /// The cache's rows when it is a ring, else 0 or any count that holds every key.
    pub cap_rows: usize,
    /// The sliding window's span, 0 for none.
    pub window: usize,
    /// A bidirectional mask's first key.
    pub canvas_lo: Option<usize>,
    /// The op has a compressed segment, sinks or a key bias.
    pub extras: bool,
}

#[cfg(test)]
#[path = "attn_emu/attn_emu_tests.rs"]
mod tests;
