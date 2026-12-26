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
        kv_tile_aligned: false,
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
    assert!(
        ok(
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
        .is_err()
    );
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
    assert!(
        FLASH
            .attend(&pool, dots, &g(false, 0, None), &mut out)
            .is_ok()
    );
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
    // Blocks on a fixed grid of keys take a window, and still no canvas.
    let grid = AttnEmu {
        kv_tile_aligned: true,
        ..FLASH
    };
    assert!(
        grid.attend(&pool, dots, &g(false, 4, None), &mut out)
            .is_ok()
    );
    let err = grid
        .attend(&pool, dots, &g(false, 0, Some(0)), &mut out)
        .unwrap_err();
    assert!(
        err.contains("bidirectional") && !err.contains("windowed"),
        "{err}"
    );
    // The three-pass attention reads a window.
    let split = AttnEmu {
        s: Round::F16,
        p: Round::F16,
        q_scaled: true,
        ..AttnEmu::F32
    };
    assert!(
        split
            .attend(&pool, dots, &g(false, 4, None), &mut out)
            .is_ok()
    );
}

/// Known answer: [`SCORES`] under a window of 3, so keys 1 to 3, in blocks of 2 on the grid of key
/// positions: key 1 alone, then keys 2 and 3. Blocks counted from the row's first key would be 1
/// and 2, then 3, and round another probability.
#[test]
fn a_windowed_row_folds_on_the_grid_of_key_positions() {
    let row = |emu: AttnEmu, window| {
        let g = Geometry {
            qs: &[1.0],
            ks: &SCORES,
            vs: &VALUES,
            rows: 1,
            kv_len: 4,
            nh: 1,
            nkv: 1,
            hd: 1,
            scale: 1.0,
            pos: 3,
            cap_rows: 0,
            window,
            canvas_lo: None,
            extras: false,
        };
        let mut o = [0.0f32];
        emu.row(Dots::resolve::<false>(), &g, 0, 0, &mut o);
        o[0]
    };
    let grid = AttnEmu {
        kv_tile_aligned: true,
        ..FLASH
    };
    let e1 = (-1.0f64).exp();
    let p = f16(e1);
    let sum = e1 * e1 + e1 + 1.0;
    let on_grid = (e1 * e1 * VALUES[1] as f64 + p * VALUES[2] as f64 + VALUES[3] as f64) / sum;
    let from_first = (e1 * (p * VALUES[1] as f64 + VALUES[2] as f64) + VALUES[3] as f64) / sum;
    assert!((on_grid - from_first).abs() > 1e-5, "the two walks agree");
    let got = f64::from(row(grid, 3));
    assert!((got - on_grid).abs() < 1e-6, "{got} against {on_grid}");
    // A causal row lies on the grid already: the same bits with and without it.
    assert_eq!(row(grid, 0).to_bits(), row(FLASH, 0).to_bits());
}

/// Aligned blocks need a block.
#[test]
fn aligned_blocks_without_a_width_are_refused() {
    let mut bad = declared(
        Round::F16,
        KvRead::Stored,
        KvRead::Stored,
        Round::None,
        Round::None,
        false,
        None,
    );
    let Precision::Attention {
        kv_tile_aligned, ..
    } = &mut bad
    else {
        unreachable!("an attention declaration")
    };
    *kv_tile_aligned = true;
    let err = AttnEmu::from_precision("Attention", bad, &[], &[DType::F16]).unwrap_err();
    assert!(err.contains("aligned"), "{err}");
}

/// The scaled f16 of a probability holds only infinity from about 2 on, so an op that declares it
/// for its query or its scores is refused; for the probabilities it is taken.
#[test]
fn the_scaled_f16_is_taken_for_probabilities_alone() {
    let take = |q, s, p| {
        let prec = declared(q, KvRead::Stored, KvRead::Stored, s, p, false, Some(32));
        AttnEmu::from_precision("Attention", prec, &[], &[DType::F16])
    };
    let exp15 = Round::F16Exp15;
    assert!(take(Round::F16, Round::None, exp15).is_ok());
    for (q, s) in [(exp15, Round::None), (Round::F16, exp15)] {
        let err = take(q, s, Round::None).unwrap_err();
        assert!(err.contains("F16Exp15"), "{err}");
    }
}
