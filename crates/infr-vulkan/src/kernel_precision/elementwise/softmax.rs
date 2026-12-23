//! The softcap, softmax and argmax families.

use super::*;

// ─── softcap ──────────────────────────────────────────────────────────────────────────────────

/// Logits over `[-30, 30)`, the range `logits_tail.rs`'s timing draws, with every 97th at ±400
/// so the shader's clamp of `x / cap` runs too.
pub(super) fn logits(n: usize, seed: u64) -> Vec<f32> {
    let mut rng = Lcg::new(seed);
    (0..n)
        .map(|i| match i % 97 {
            0 => 400.0,
            1 => -400.0,
            _ => uniform(&mut rng, -30.0, 30.0),
        })
        .collect()
}

/// `softcap.comp`: `cap * safe_tanh(x / cap)`.
pub(super) fn softcap_reference(x: &[f32], cap: f32) -> Vec<Bounded> {
    let c = Bounded::exact(cap);
    x.iter()
        .map(|&v| {
            c.mul(
                Bounded::exact(v)
                    .div(c)
                    .clamp(-SAFE_TANH_MAX_ARG, SAFE_TANH_MAX_ARG)
                    .tanh(),
            )
        })
        .collect()
}

pub(super) fn run_softcap(be: &VulkanBackend, x: &[f32], cap: f32) -> Vec<f32> {
    let n = x.len();
    let mut g = Graph::new();
    let xi = f32_input(&mut g, n);
    let dst = f32_output(&mut g, n);
    g.push(Op::Softcap {
        x: xi,
        dst,
        cap,
        n: n as u32,
    });
    run(be, &g, &[(xi, bytes(x))], dst, n)
}

pub(super) fn softcap_cases() -> Vec<Case> {
    [
        (1000usize, 30.0f32),
        (262_144, 30.0),
        (262_145, 30.0),
        (4096, 50.0),
    ]
    .into_iter()
    .map(|(n, cap)| Case {
        family: "softcap",
        label: format!("n={n} cap={cap}"),
        stems: &["softcap"],
        tune: &[],
        run: Box::new(move |be| {
            let x = logits(n, 3 + n as u64);
            let got = run_softcap(be, &x, cap);
            let want = softcap_reference(&x, cap);
            Outcome {
                got,
                mag: own_mag(&want),
                want,
                floor: None,
                conforming: None,
                row_sums: None,
            }
        }),
    })
    .collect()
}

// ─── softmax ──────────────────────────────────────────────────────────────────────────────────

/// `softmax.comp`'s threads per row.
pub(super) const SOFTMAX_THREADS: usize = 256;

/// The reference of a row-wise softmax of `x` (`rows` rows of `dim`) at `scale`, the host
/// evaluation in the kernel's shape with `exp32`, and each row's host reciprocal of its sum
/// ([`RowSums`]). Every exponent `x·scale − max` is above -87 on these inputs, so no weight is
/// subnormal.
pub(super) fn softmax_reference(
    x: &[f32],
    dim: usize,
    scale: f32,
    exp32: fn(f32) -> f32,
) -> (Vec<Bounded>, RowSums) {
    let (mut want, mut host, mut invs, mut contraction) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let s = Bounded::exact(scale);
    for row in x.chunks(dim) {
        // The max of the rounded products is the rounded product of the max: the kernel's `m0`,
        // exact. Any shift cancels in the softmax, so it adds no error of its own.
        let m0 = row.iter().map(|&v| v * scale).fold(-1e30f32, f32::max);
        let m = Bounded::exact(m0);
        let e: Vec<Bounded> = row
            .iter()
            .map(|&v| Bounded::exact(v).mul(s).sub(m).exp())
            .collect();
        let inv = Bounded::exact(1.0).div(Bounded::sum(e.iter().copied()));
        want.extend(e.iter().map(|&e| e.mul(inv)));
        let e32: Vec<f32> = row.iter().map(|&v| exp32(v * scale - m0)).collect();
        let inv32 = 1.0 / workgroup_sum(&e32, SOFTMAX_THREADS);
        host.extend(e32.iter().map(|e| e * inv32));
        invs.push(f64::from(inv32));
        // An argument contracted into an fma at one `exp` site and rounded at the other differs
        // by the unfused less the fused value, which moves that weight by as much, relatively.
        let tot: f64 = e.iter().map(|e| e.v).sum();
        contraction.push(
            row.iter()
                .zip(&e)
                .map(|(&v, e)| {
                    let d = (v * scale - m0) - v.mul_add(scale, -m0);
                    e.v / tot * f64::from(d.abs()) / U32
                })
                .sum(),
        );
    }
    (
        want,
        RowSums {
            dim,
            host,
            inv: invs,
            contraction,
        },
    )
}

/// Run a softmax of `x` over rows of `dim` at `scale`, from a device buffer where `dynamic`.
pub(super) fn run_softmax(
    be: &VulkanBackend,
    x: &[f32],
    dim: usize,
    scale: f32,
    dynamic: bool,
) -> Vec<f32> {
    let n = x.len();
    let mut g = Graph::new();
    let xi = f32_input(&mut g, n);
    let sb = dynamic.then(|| f32_input(&mut g, 1));
    let dst = f32_output(&mut g, n);
    g.push(Op::Softmax {
        x: xi,
        dst,
        rows: (n / dim) as u32,
        dim: dim as u32,
        scale: if dynamic { 1.0 } else { scale },
        scale_buf: sb,
    });
    let mut bound = vec![(xi, bytes(x))];
    if let Some(sb) = sb {
        bound.push((sb, bytes(&[scale])));
    }
    run(be, &g, &bound, dst, n)
}

/// The softmax cases: rows, width, scale, and whether the scale comes from a buffer.
pub(super) const SOFTMAX_SHAPES: [(usize, usize, f32, bool); 3] = [
    (64, 1000, 1.0, false),
    (4, 32_768, 0.7, false),
    (16, 4096, 0.5, true),
];

/// A softmax case's logits: uniform over `[-30, 30)`.
pub(super) fn softmax_x(rows: usize, dim: usize) -> Vec<f32> {
    let mut rng = Lcg::new(0x50f7 ^ dim as u64);
    (0..rows * dim)
        .map(|_| uniform(&mut rng, -30.0, 30.0))
        .collect()
}

pub(super) fn softmax_cases() -> Vec<Case> {
    SOFTMAX_SHAPES
        .into_iter()
        .map(|(rows, dim, scale, dynamic)| Case {
            family: "softmax",
            label: format!(
                "rows={rows} dim={dim} scale={scale}{}",
                if dynamic { " from a buffer" } else { "" }
            ),
            stems: if dynamic {
                &["softmax_dyn"]
            } else {
                &["softmax"]
            },
            tune: &[],
            run: Box::new(move |be| {
                let x = softmax_x(rows, dim);
                let got = run_softmax(be, &x, dim, scale, dynamic);
                let (want, sums) = softmax_reference(&x, dim, scale, host_exp);
                Outcome {
                    got,
                    mag: own_mag(&want),
                    want,
                    floor: None,
                    conforming: None,
                    row_sums: Some(sums),
                }
            }),
        })
        .collect()
}

// ─── argmax ───────────────────────────────────────────────────────────────────────────────────

/// `argmax.comp`'s sentinel: a logit at or below it never wins.
const ARGMAX_SENTINEL: f32 = -1e30;

/// Where the sentinel case puts each row's largest value.
const SENTINEL_PEAK: usize = 100;

/// The index `argmax.comp` returns for `row`: the lowest index of its largest logit above the
/// sentinel, or the highest such index where `highest` (the planted wrong tie rule), and 0 when
/// no logit is above the sentinel.
pub(super) fn argmax_reference(row: &[f32], highest: bool) -> u32 {
    let mut best = (ARGMAX_SENTINEL, 0usize);
    for (i, &v) in row.iter().enumerate() {
        if v > best.0 || (highest && v == best.0 && v > ARGMAX_SENTINEL) {
            best = (v, i);
        }
    }
    best.1 as u32
}

/// Logits whose maximum is planted three times in each row (a third of the way in, half of that,
/// and near the end), so the tie rule decides the answer.
pub(super) fn argmax_inputs(n: usize, rows: usize) -> Vec<f32> {
    let mut v = logits(n * rows, 7 + n as u64);
    for r in 0..rows {
        let row = &mut v[r * n..(r + 1) * n];
        let m = row.iter().copied().fold(f32::MIN, f32::max) + 1.0;
        row[n / 3 + r] = m;
        row[n - 1 - r] = m;
        row[(n / 3 + r) / 2] = m;
    }
    v
}

/// The ids `Op::Argmax` returns for `x`, as integers.
pub(super) fn run_argmax(be: &VulkanBackend, x: &[f32], n: usize, rows: usize) -> Vec<u32> {
    let mut g = Graph::new();
    let xi = f32_input(&mut g, n * rows);
    let dst = f32_output(&mut g, rows);
    g.push(Op::Argmax {
        x: xi,
        dst,
        n: n as u32,
        rows: rows as u32,
    });
    run(be, &g, &[(xi, bytes(x))], dst, rows)
        .iter()
        .map(|v| v.to_bits())
        .collect()
}

/// Ids as exact outputs: every id here is under 2^24, so an f32 holds it.
fn ids_as_outputs(ids: impl IntoIterator<Item = u32>) -> Vec<f32> {
    ids.into_iter().map(|i| i as f32).collect()
}

pub(super) fn argmax_cases() -> Vec<Case> {
    let mut out = Vec::new();
    for n in [1000usize, 1024, 4096, 151_936, 262_144, 262_145] {
        for rows in [1usize, 3] {
            out.push(Case {
                family: "argmax",
                label: format!("n={n} rows={rows}"),
                stems: &["argmax_part", "argmax"],
                tune: &[],
                run: Box::new(move |be| {
                    let x = argmax_inputs(n, rows);
                    let got = ids_as_outputs(run_argmax(be, &x, n, rows));
                    let want: Vec<Bounded> = x
                        .chunks(n)
                        .map(|row| Bounded::exact(argmax_reference(row, false) as f32))
                        .collect();
                    Outcome {
                        got,
                        mag: vec![0.0; rows],
                        want,
                        floor: None,
                        conforming: None,
                        row_sums: None,
                    }
                }),
            });
        }
    }
    // Rows with nothing above the sentinel: far below it everywhere, with the row's largest value
    // at `SENTINEL_PEAK`, at the sentinel in one row and between it and the rest in the other. A
    // plain argmax gives `SENTINEL_PEAK`; the shaders give 0.
    out.push(Case {
        family: "argmax",
        label: "n=4096 rows=2 at and below the sentinel".into(),
        stems: &["argmax_part", "argmax"],
        tune: &[],
        run: Box::new(|be| {
            let n = 4096;
            let mut x = vec![3.0 * ARGMAX_SENTINEL; 2 * n];
            x[SENTINEL_PEAK] = ARGMAX_SENTINEL;
            x[n + SENTINEL_PEAK] = 2.0 * ARGMAX_SENTINEL;
            for row in x.chunks(n) {
                let plain = (0..n).max_by(|&a, &b| row[a].total_cmp(&row[b])).unwrap();
                assert_eq!(plain, SENTINEL_PEAK, "a plain argmax must disagree with 0");
            }
            let got = ids_as_outputs(run_argmax(be, &x, n, 2));
            let want: Vec<Bounded> = x
                .chunks(n)
                .map(|row| Bounded::exact(argmax_reference(row, false) as f32))
                .collect();
            assert!(want.iter().all(|w| w.v == 0.0), "the reference gives 0");
            Outcome {
                got,
                mag: vec![0.0; 2],
                want,
                floor: None,
                conforming: None,
                row_sums: None,
            }
        }),
    });
    out
}
