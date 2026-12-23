//! The plumbing family: the data-movement and single-rounding ops, their cases and references.

use super::*;

/// Which data-movement or single-rounding op a case runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Plumb {
    Add,
    AddBias,
    MulVec,
    Scale,
    EmbedF16,
    EmbedBf16,
    CopyStrided,
}

impl Plumb {
    fn stems(self) -> &'static [&'static str] {
        match self {
            Plumb::Add => &["add"],
            Plumb::AddBias => &["add_bias"],
            Plumb::MulVec => &["mul_vec"],
            Plumb::Scale => &["scale"],
            Plumb::EmbedF16 => &["embed_gather_f16"],
            Plumb::EmbedBf16 => &["embed_gather_bf16"],
            Plumb::CopyStrided => &["copy_strided"],
        }
    }
}

const PLUMB_ROWS: usize = 8;
const PLUMB_N: usize = 1000;
/// A scale that rounds most products: not a power of two.
const PLUMB_SCALE: f32 = 1.7;
/// The embedding table's rows and width.
const EMBED_VOCAB: usize = 64;
const EMBED_NE: usize = 256;
/// The strided copy's source row stride, wider than the row it copies.
const COPY_STRIDE: usize = 1024;

/// Run a plumbing case and its reference.
fn plumb_outcome(be: &VulkanBackend, kind: Plumb) -> Outcome {
    let mut rng = Lcg::new(0x91b ^ kind as u64);
    let n = PLUMB_ROWS * PLUMB_N;
    let mut g = Graph::new();
    let (got, want): (Vec<f32>, Vec<Bounded>) = match kind {
        Plumb::Add | Plumb::AddBias | Plumb::MulVec => {
            let a = spread(&mut rng, n, 4.0);
            let blen = if kind == Plumb::Add { n } else { PLUMB_N };
            let b = spread(&mut rng, blen, 4.0);
            let (ai, dst) = (f32_input(&mut g, n), f32_output(&mut g, n));
            let bi = if kind == Plumb::Add {
                f32_input(&mut g, n)
            } else {
                f32_weight(&mut g, blen)
            };
            let (rows, cols) = (PLUMB_ROWS as u32, PLUMB_N as u32);
            g.push(match kind {
                Plumb::Add => Op::Add {
                    a: ai,
                    b: bi,
                    dst,
                    n: n as u32,
                },
                Plumb::AddBias => Op::AddBias {
                    x: ai,
                    bias: bi,
                    dst,
                    rows,
                    n: cols,
                },
                _ => Op::MulVec {
                    x: ai,
                    vec: bi,
                    dst,
                    rows,
                    n: cols,
                },
            });
            let got = run(be, &g, &[(ai, bytes(&a)), (bi, bytes(&b))], dst, n);
            let want = a
                .iter()
                .enumerate()
                .map(|(i, &x)| {
                    let (x, y) = (Bounded::exact(x), Bounded::exact(b[i % blen]));
                    if kind == Plumb::MulVec {
                        x.mul(y)
                    } else {
                        x.add(y)
                    }
                })
                .collect();
            (got, want)
        }
        Plumb::Scale => {
            let x = spread(&mut rng, n, 4.0);
            let (xi, dst) = (f32_input(&mut g, n), f32_output(&mut g, n));
            g.push(Op::Scale {
                x: xi,
                dst,
                s: PLUMB_SCALE,
                n: n as u32,
            });
            let got = run(be, &g, &[(xi, bytes(&x))], dst, n);
            let s = Bounded::exact(PLUMB_SCALE);
            (got, x.iter().map(|&v| Bounded::exact(v).mul(s)).collect())
        }
        Plumb::EmbedF16 | Plumb::EmbedBf16 => {
            let (dtype, table): (DType, Vec<f32>) = {
                let t = spread(&mut rng, EMBED_VOCAB * EMBED_NE, 4.0);
                if kind == Plumb::EmbedF16 {
                    (
                        DType::F16,
                        t.iter().map(|&v| f16::from_f32(v).to_f32()).collect(),
                    )
                } else {
                    (
                        DType::Bf16,
                        t.iter().map(|&v| bf16::from_f32(v).to_f32()).collect(),
                    )
                }
            };
            let tbytes: Vec<u8> = if dtype == DType::F16 {
                infr_testkit::f16_bytes(&table)
            } else {
                table
                    .iter()
                    .flat_map(|&v| bf16::from_f32(v).to_bits().to_le_bytes())
                    .collect()
            };
            let ids: Vec<i32> = (0..PLUMB_ROWS)
                .map(|r| ((r * 37 + 5) % EMBED_VOCAB) as i32)
                .collect();
            let ti = g.weight(TensorDesc::new(vec![EMBED_VOCAB, EMBED_NE], dtype));
            let ii = g.input(TensorDesc::new(vec![PLUMB_ROWS], DType::I32));
            let dst = f32_output(&mut g, PLUMB_ROWS * EMBED_NE);
            g.push(Op::EmbedGather {
                ids: ii,
                table: ti,
                dst,
                rows: PLUMB_ROWS as u32,
                ne: EMBED_NE as u32,
                scale: PLUMB_SCALE,
            });
            let ibytes = ids.iter().flat_map(|i| i.to_le_bytes()).collect();
            let got = run(
                be,
                &g,
                &[(ti, tbytes), (ii, ibytes)],
                dst,
                PLUMB_ROWS * EMBED_NE,
            );
            let s = Bounded::exact(PLUMB_SCALE);
            let want = ids
                .iter()
                .flat_map(|&id| {
                    let at = id as usize * EMBED_NE;
                    table[at..at + EMBED_NE].to_vec()
                })
                .map(|v| Bounded::exact(v).mul(s))
                .collect();
            (got, want)
        }
        Plumb::CopyStrided => {
            let src = spread(&mut rng, PLUMB_ROWS * COPY_STRIDE, 4.0);
            let si = f32_input(&mut g, src.len());
            let dst = f32_output(&mut g, n);
            g.push(Op::CopyStrided {
                src: si,
                src_off: 3,
                src_stride: COPY_STRIDE as u32,
                dst,
                dst_off: 0,
                dst_stride: PLUMB_N as u32,
                rows: PLUMB_ROWS as u32,
                n: PLUMB_N as u32,
            });
            let got = run(be, &g, &[(si, bytes(&src))], dst, n);
            let want = (0..n)
                .map(|i| Bounded::exact(src[3 + (i / PLUMB_N) * COPY_STRIDE + i % PLUMB_N]))
                .collect();
            (got, want)
        }
    };
    Outcome {
        got,
        mag: own_mag(&want),
        want,
        floor: None,
        conforming: None,
        row_sums: None,
    }
}

pub(super) fn plumbing_cases() -> Vec<Case> {
    use Plumb::*;
    [
        Add,
        AddBias,
        MulVec,
        Scale,
        EmbedF16,
        EmbedBf16,
        CopyStrided,
    ]
    .into_iter()
    .map(|kind| Case {
        family: "plumbing",
        label: format!("{kind:?}"),
        stems: kind.stems(),
        tune: &[],
        run: Box::new(move |be| plumb_outcome(be, kind)),
    })
    .collect()
}
