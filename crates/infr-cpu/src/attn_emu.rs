//! The emulated reference's attention (plan 23 S3c2): the roundings a GPU attention kernel
//! declared (`infr_core::precision::Precision::Attention`), applied to the CPU's `Op::Attention`.
//!
//! Q, K and V are rounded where the arms of `lib.rs` read them ([`AttnEmu::round`]). A kernel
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
//!   `exp(old max - new max)` when the max moves.
//!
//! **Not reproduced:** the summation order of a dot, of a row's sum and of P·V (a cooperative
//! matrix, a subgroup reduction and a split-K partition each sum in an order of their own), the
//! flash kernels' split-K boundaries (each split restarts its running max, and the combine
//! merges them), the GPU's `exp` and reciprocal (the emulation's are correctly rounded), and a
//! multiply and add the driver contracts into an fma. Compressed segments, sinks and key biases
//! have no kernel that rounds anything, so a table that rounds past Q, K and V refuses them.

use crate::kernels::Dots;
use crate::pool::SpinPool;
use infr_core::emulate;
use infr_core::math;
use infr_core::precision::{KvRead, Precision, Round, Rounds};
use infr_core::DType;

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
}

impl AttnEmu {
    /// The f32 reference: nothing rounded.
    pub const F32: AttnEmu = AttnEmu {
        q: Round::None,
        k: Round::None,
        v: Round::None,
        s: Round::None,
        p: Round::None,
        q_scaled: false,
        kv_tile: None,
    };

    /// `precision`, the one the attention op `name` declared, as an emulation. `rounds` are the
    /// roundings the op's other dispatches wrote and `kv` the KV formats it read.
    pub(crate) fn from_precision(
        name: &str,
        precision: Precision,
        rounds: &[(Rounds, &str)],
        kv: &[DType],
    ) -> Result<AttnEmu, String> {
        let Precision::Attention {
            q,
            k,
            v,
            s,
            p,
            q_scaled,
            kv_tile,
            ..
        } = precision
        else {
            return Err(format!("an attention op declared {precision:?}"));
        };
        let emu = |k, v| AttnEmu {
            q,
            k,
            v,
            s,
            p,
            q_scaled,
            kv_tile: kv_tile.map(|t| t as usize),
        };
        if name == "Mla" {
            // `mla.comp` computes in f32 throughout, so anything else is a declaration this
            // emulation was not written for.
            let all_f32 = AttnEmu::F32;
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
        if self.kv_tile.is_some() && (g.window > 0 || g.canvas_lo.is_some()) {
            return Err(
                "an online softmax over blocks declared on a windowed or bidirectional mask: the \
                 flash kernels are causal only"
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
                for b0 in (lo..hi).step_by(tile) {
                    let b1 = (b0 + tile).min(hi);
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
pub(crate) struct Geometry<'a> {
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
mod tests {
    use super::*;
    use infr_core::config::CpuCfg;
    use infr_core::precision::Acc;

    fn declared(
        q: Round,
        k: KvRead,
        v: KvRead,
        s: Round,
        p: Round,
        q_scaled: bool,
        kv_tile: Option<u32>,
    ) -> Precision {
        Precision::Attention {
            q,
            k,
            v,
            s,
            p,
            acc: Acc::F32,
            q_scaled,
            kv_tile,
        }
    }

    /// One query row at position `keys - 1` over `keys` keys of one head of width 1, scoring
    /// `score[j]`, valued `value[j]`, with a scale of 1: the row `emu` computes.
    fn one_row(emu: AttnEmu, score: &[f32], value: &[f32]) -> f32 {
        let g = Geometry {
            qs: &[1.0],
            ks: score,
            vs: value,
            rows: 1,
            kv_len: score.len(),
            nh: 1,
            nkv: 1,
            hd: 1,
            scale: 1.0,
            pos: score.len() - 1,
            cap_rows: 0,
            window: 0,
            canvas_lo: None,
            extras: false,
        };
        let mut o = [0.0f32];
        emu.row(Dots::resolve::<false>(), &g, 0, 0, &mut o);
        o[0]
    }

    const FLASH: AttnEmu = AttnEmu {
        p: Round::F16,
        kv_tile: Some(2),
        ..AttnEmu::F32
    };
    const SCORES: [f32; 4] = [0.0, 1.0, 2.0, 3.0];
    const VALUES: [f32; 4] = [1.0, 2.0, 3.0, 5.0];

    fn f16(x: f64) -> f64 {
        f64::from(half::f16::from_f64(x).to_f32())
    }

    /// The online softmax over blocks of `tile` keys with f16 probabilities against each block's
    /// running max and the row's sum over the unrounded ones, in f64.
    fn online(tile: usize) -> f64 {
        let (mut max, mut sum, mut o) = (-1e30f64, 0.0f64, 0.0f64);
        for (s, v) in SCORES.chunks(tile).zip(VALUES.chunks(tile)) {
            let new_max = s.iter().fold(max, |m, &x| m.max(f64::from(x)));
            let corr = (max - new_max).exp();
            let e: Vec<f64> = s.iter().map(|&x| (f64::from(x) - new_max).exp()).collect();
            sum = sum * corr + e.iter().sum::<f64>();
            o = o * corr
                + e.iter()
                    .zip(v)
                    .map(|(&e, &v)| f16(e) * f64::from(v))
                    .sum::<f64>();
            max = new_max;
        }
        o / sum
    }

    /// Known answer: [`SCORES`] in blocks of [`FLASH`]'s `kv_tile`. The first block's probabilities round
    /// against its own max (1), not the row's (3), and its sum and output are rescaled by
    /// `exp(1 - 3)` when the second block moves the max.
    ///
    /// The answer written out: both blocks' weights are `e^-1, 1` (P `0.367919921875, 1`), so the
    /// row is `(e^-2·(P_0 + 2) + 3·P_0 + 5) / ((1 + e^-1)(1 + e^-2))`. `infr-vulkan`'s
    /// `the_reference_rounds_p_against_each_blocks_running_max` asserts the same literal, so a
    /// drift on either side goes red.
    #[test]
    fn a_two_block_online_row_matches_the_hand_worked_answer() {
        const TWO_BLOCK_ROW: f64 = 4.136648720443889;
        const ONE_BLOCK_ROW: f64 = 4.1366892933128945;
        let want = online(2);
        assert!((want - TWO_BLOCK_ROW).abs() < 1e-12, "{want}");
        let got = f64::from(one_row(FLASH, &SCORES, &VALUES));
        assert!((got - want).abs() < 1e-6, "{got} against {want}");
        // One block is the row's softmax at once: a different answer, so the blocks matter.
        let whole = online(4);
        assert!((whole - ONE_BLOCK_ROW).abs() < 1e-12, "{whole}");
        assert!((want - whole).abs() > 1e-5, "{want} against {whole}");
        let got4 = f64::from(one_row(
            AttnEmu {
                kv_tile: Some(4),
                ..FLASH
            },
            &SCORES,
            &VALUES,
        ));
        assert!((got4 - whole).abs() < 1e-6, "{got4} against {whole}");
    }

    /// Each rounding of a row moves its output: with it off the answer is another one. The base
    /// turns every lever on, score rounding included, which no shipped kernel declares (the
    /// three-pass attention keeps its scores in f32), so that the emulation's own `s` stays
    /// covered for a table that declares it.
    #[test]
    fn each_rounding_of_a_row_moves_the_output() {
        let scores = [0.37, 1.13, 0.81, 2.29, 1.71, 0.53];
        let values = [0.9, -1.3, 2.1, 0.7, -0.4, 1.6];
        let base = AttnEmu {
            s: Round::F16,
            p: Round::F16,
            q_scaled: true,
            ..AttnEmu::F32
        };
        let run = |e: AttnEmu| {
            let g = |scale| Geometry {
                qs: &[1.7],
                ks: &scores,
                vs: &values,
                rows: 1,
                kv_len: 6,
                nh: 1,
                nkv: 1,
                hd: 1,
                scale,
                pos: 5,
                cap_rows: 0,
                window: 0,
                canvas_lo: None,
                extras: false,
            };
            let mut o = [0.0f32];
            e.row(Dots::resolve::<false>(), &g(0.3779), 0, 0, &mut o);
            o[0]
        };
        let b = run(base);
        for (name, flipped) in [
            (
                "scores",
                AttnEmu {
                    s: Round::None,
                    ..base
                },
            ),
            (
                "probabilities",
                AttnEmu {
                    p: Round::None,
                    ..base
                },
            ),
            (
                "scaled Q",
                AttnEmu {
                    q_scaled: false,
                    ..base
                },
            ),
            (
                "bf16 scores",
                AttnEmu {
                    s: Round::Bf16,
                    ..base
                },
            ),
            (
                "blocks",
                AttnEmu {
                    kv_tile: Some(2),
                    ..base
                },
            ),
        ] {
            assert_ne!(run(flipped).to_bits(), b.to_bits(), "{name}");
        }
    }

    /// Known answer for a three-pass row with a sliding window: the window keeps the last
    /// [`WINDOW`] keys, the score is the f16 scaled Q times the key left in f32, and each
    /// probability is the f16 of `exp(s - max) * (1 / sum)`, worked in f64.
    #[test]
    fn a_three_pass_row_with_a_window_matches_the_hand_worked_answer() {
        const WINDOW: usize = 3;
        let (q, scale) = (1.5f32, 0.3779f32);
        let keys = [2.0f32, -1.0, 0.5, 1.1, 2.3, 1.7];
        let values = [9.0f32, 8.0, 7.0, 1.0, -2.0, 3.5];
        let (pos, lo) = (keys.len() - 1, keys.len() - WINDOW);
        let qs = f16(f64::from(q) * f64::from(scale));
        let s: Vec<f64> = keys[lo..].iter().map(|&k| qs * f64::from(k)).collect();
        let max = s.iter().fold(f64::NEG_INFINITY, |m, &x| m.max(x));
        let e: Vec<f64> = s.iter().map(|&x| (x - max).exp()).collect();
        let inv = 1.0 / e.iter().sum::<f64>();
        let want: f64 = e
            .iter()
            .zip(&values[lo..])
            .map(|(&e, &v)| f16(e * inv) * f64::from(v))
            .sum();
        let g = Geometry {
            qs: &[q],
            ks: &keys,
            vs: &values,
            rows: 1,
            kv_len: keys.len(),
            nh: 1,
            nkv: 1,
            hd: 1,
            scale,
            pos,
            cap_rows: 0,
            window: WINDOW,
            canvas_lo: None,
            extras: false,
        };
        let emu = AttnEmu {
            p: Round::F16,
            q_scaled: true,
            ..AttnEmu::F32
        };
        let mut o = [0.0f32];
        emu.row(Dots::resolve::<false>(), &g, 0, 0, &mut o);
        assert!(
            (f64::from(o[0]) - want).abs() < 1e-6,
            "{} against {want}",
            o[0]
        );
    }

    /// Known answer: Q, already f16, is scaled and rounded to f16 again before the dot, so the
    /// scores are that rounded Q times each key, with no later scale.
    #[test]
    fn a_scaled_q_is_rounded_to_f16_again() {
        let (q, scale) = (f16(1.7), 0.3779f32);
        let (keys, values) = ([0.9f32, 2.9], [1.0f32, 4.0]);
        let softmax = |q: f64| {
            let e: Vec<f64> = keys.iter().map(|&k| (q * f64::from(k)).exp()).collect();
            let o: f64 = e.iter().zip(values).map(|(&e, v)| e * f64::from(v)).sum();
            o / e.iter().sum::<f64>()
        };
        let rounded = softmax(f16(q * f64::from(scale)));
        let unrounded = softmax(q * f64::from(scale));
        assert!(
            (rounded - unrounded).abs() > 1e-5,
            "{rounded} against {unrounded}"
        );
        let g = Geometry {
            qs: &[q as f32],
            ks: &keys,
            vs: &values,
            rows: 1,
            kv_len: 2,
            nh: 1,
            nkv: 1,
            hd: 1,
            scale,
            pos: 1,
            cap_rows: 0,
            window: 0,
            canvas_lo: None,
            extras: false,
        };
        let emu = AttnEmu {
            q_scaled: true,
            ..AttnEmu::F32
        };
        let mut o = [0.0f32];
        emu.row(Dots::resolve::<false>(), &g, 0, 0, &mut o);
        assert!(
            (f64::from(o[0]) - rounded).abs() < 1e-6,
            "{} against {rounded}",
            o[0]
        );
    }

    #[test]
    fn a_declaration_becomes_the_roundings_its_kernel_applies() {
        let f32s = |q, k, v| declared(q, k, v, Round::None, Round::None, false, None);
        let ok = |name, p, rounds: &[(Rounds, &str)], kv: &[DType]| {
            AttnEmu::from_precision(name, p, rounds, kv)
        };
        let stored = KvRead::Stored;
        // A plain f16 cache, read as stored: Q only.
        assert_eq!(
            ok(
                "Attention",
                f32s(Round::F16, stored, stored),
                &[],
                &[DType::F16]
            ),
            Ok(AttnEmu {
                q: Round::F16,
                ..AttnEmu::F32
            })
        );
        // Decoded and rounded inside the kernel, one side or both.
        assert_eq!(
            ok(
                "Attention",
                f32s(Round::F16, KvRead::F16Inline, stored),
                &[],
                &[DType::Q8_0, DType::F16]
            ),
            Ok(AttnEmu {
                q: Round::F16,
                k: Round::F16,
                ..AttnEmu::F32
            })
        );
        // An f16 scratch the op wrote (a dequantize prepass, or the cast of an f32 cache).
        for scratch in [Rounds::KvDequantF16, Rounds::F16] {
            let e = ok(
                "Attention",
                f32s(Round::F16, stored, stored),
                &[(scratch, "k")],
                &[DType::Q8_0],
            )
            .unwrap();
            assert_eq!((e.k, e.v), (Round::F16, Round::F16), "{scratch:?}");
            // Which side the scratch holds is not filed: two formats refuse it.
            let err = ok(
                "Attention",
                f32s(Round::F16, stored, stored),
                &[(scratch, "k")],
                &[DType::Q8_0, DType::F16],
            )
            .unwrap_err();
            assert!(err.contains("which side"), "{err}");
        }
        // Flash: f16 probabilities per block of the declared width.
        let flash = declared(
            Round::F16,
            stored,
            stored,
            Round::None,
            Round::F16,
            false,
            Some(64),
        );
        assert_eq!(
            ok("Attention", flash, &[], &[DType::F16]),
            Ok(AttnEmu {
                q: Round::F16,
                p: Round::F16,
                kv_tile: Some(64),
                ..AttnEmu::F32
            })
        );
        // The three-pass attention: scaled Q, f32 scores, f16 probabilities.
        let split = declared(
            Round::F16,
            stored,
            stored,
            Round::None,
            Round::F16,
            true,
            None,
        );
        let e = ok(
            "Attention",
            split,
            &[(Rounds::ProbsF16, "softmax")],
            &[DType::F16],
        )
        .unwrap();
        assert!(e.q_scaled && e.s == Round::None && e.p == Round::F16 && e.needs_rows());
        assert!(ok(
            "Attention",
            declared(
                Round::F16,
                stored,
                stored,
                Round::None,
                Round::F16,
                false,
                Some(0)
            ),
            &[],
            &[]
        )
        .is_err());
    }

    #[test]
    fn mla_declaring_anything_but_f32_is_refused() {
        let stored = KvRead::Stored;
        let all_f32 = declared(
            Round::None,
            stored,
            stored,
            Round::None,
            Round::None,
            false,
            None,
        );
        assert_eq!(
            AttnEmu::from_precision("Mla", all_f32, &[], &[DType::F16]),
            Ok(AttnEmu::F32)
        );
        for other in [
            declared(
                Round::F16,
                stored,
                stored,
                Round::None,
                Round::None,
                false,
                None,
            ),
            declared(
                Round::None,
                KvRead::F16Inline,
                stored,
                Round::None,
                Round::None,
                false,
                None,
            ),
            declared(
                Round::None,
                stored,
                stored,
                Round::None,
                Round::F16,
                false,
                None,
            ),
            declared(
                Round::None,
                stored,
                stored,
                Round::F16,
                Round::None,
                true,
                None,
            ),
            declared(
                Round::None,
                stored,
                stored,
                Round::None,
                Round::None,
                false,
                Some(64),
            ),
        ] {
            let err = AttnEmu::from_precision("Mla", other, &[], &[DType::F16]).unwrap_err();
            assert!(err.contains("not f32 throughout"), "{other:?}: {err}");
        }
    }

    #[test]
    fn rounding_past_q_k_and_v_refuses_what_no_kernel_does() {
        let pool = SpinPool::new(&CpuCfg::default());
        let g = |extras, window, canvas_lo| Geometry {
            qs: &[1.0],
            ks: &[1.0],
            vs: &[1.0],
            rows: 1,
            kv_len: 1,
            nh: 1,
            nkv: 1,
            hd: 1,
            scale: 1.0,
            pos: 0,
            cap_rows: 0,
            window,
            canvas_lo,
            extras,
        };
        let dots = Dots::resolve::<false>();
        let mut out = [0.0f32];
        assert!(FLASH
            .attend(&pool, dots, &g(false, 0, None), &mut out)
            .is_ok());
        let err = FLASH
            .attend(&pool, dots, &g(true, 0, None), &mut out)
            .unwrap_err();
        assert!(err.contains("compressed segment"), "{err}");
        let err = FLASH
            .attend(&pool, dots, &g(false, 4, None), &mut out)
            .unwrap_err();
        assert!(err.contains("causal only"), "{err}");
        let err = FLASH
            .attend(&pool, dots, &g(false, 0, Some(0)), &mut out)
            .unwrap_err();
        assert!(err.contains("causal only"), "{err}");
        // The three-pass attention reads a window.
        let split = AttnEmu {
            s: Round::F16,
            p: Round::F16,
            q_scaled: true,
            ..AttnEmu::F32
        };
        assert!(split
            .attend(&pool, dots, &g(false, 4, None), &mut out)
            .is_ok());
    }
}
