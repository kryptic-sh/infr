//! `Op::Hadamard`.

use super::*;

// ── Op::Hadamard (prism.hadamard) ────────────────────────────────────────────────────────────

/// The block of the Bonsai 2 files (`prism.hadamard.block_size`).
const HADAMARD_BLOCK: usize = 512;

/// Largest |a - b| allowed between the butterfly and the dense product at [`HADAMARD_BLOCK`]:
/// the two sum the same terms in different orders.
const HADAMARD_DENSE_TOL: f32 = 1e-5;

/// The unnormalized Sylvester-Walsh-Hadamard matrix of order `n`, row-major: entry `(r, c)` is
/// `-1` where `r & c` has an odd number of bits set. The dense matrix the Prism reference
/// multiplies by, written here apart from every backend's butterfly.
fn sylvester(n: usize) -> Vec<f32> {
    (0..n * n)
        .map(|i| {
            if ((i / n) & (i % n)).count_ones() % 2 == 1 {
                -1.0
            } else {
                1.0
            }
        })
        .collect()
}

/// A scaled sign vector of `n`: signs that are not all one, times `1/√block`, as the runner
/// uploads them.
fn hadamard_signs(n: usize, block: usize) -> Vec<f32> {
    let s = 1.0 / (block as f32).sqrt();
    (0..n)
        .map(|i| if (i * 7 + i / 3) % 5 < 2 { -s } else { s })
        .collect()
}

/// The shape of one `Op::Hadamard` case.
#[derive(Clone, Copy)]
struct HadamardCase {
    rows: usize,
    n: usize,
    block: usize,
    inverse: bool,
}

/// `Op::Hadamard` of `case` on `be`; `in_place` runs it with `dst == x` on an internal copy of
/// the input.
fn hadamard_op(
    be: &dyn Backend,
    x: &[f32],
    signs: &[f32],
    case: HadamardCase,
    in_place: bool,
) -> Vec<f32> {
    let HadamardCase {
        rows,
        n,
        block,
        inverse,
    } = case;
    let total = rows * n;
    let mut g = Graph::new();
    let xi = g.input(f32d(total));
    let sw = g.weight(f32d(n));
    let out = g.output(f32d(total));
    let op = |x, dst| Op::Hadamard {
        x,
        signs: sw,
        dst,
        rows: rows as u32,
        n: n as u32,
        block: block as u32,
        inverse,
    };
    if in_place {
        let h = g.internal(f32d(total));
        let copy = |src, dst| Op::Copy {
            src,
            src_off: 0,
            dst,
            dst_off: 0,
            n: total as u32,
        };
        g.push(copy(xi, h));
        g.push(op(h, h));
        g.push(copy(h, out));
    } else {
        g.push(op(xi, out));
    }
    run(be, &g, &[(xi, x)], &[(sw, signs)], out, total)
}

/// The dense form the runner used before `Op::Hadamard`: the signs as an `Op::MulVec` and the
/// ±1 matrix as an f32 `Op::Linear` over block-wide rows, in the op's order.
fn hadamard_dense(be: &dyn Backend, x: &[f32], signs: &[f32], case: HadamardCase) -> Vec<f32> {
    let HadamardCase {
        rows,
        n,
        block,
        inverse,
    } = case;
    let total = rows * n;
    let mut g = Graph::new();
    let xi = g.input(f32d(total));
    let sw = g.weight(f32d(n));
    let mat = g.weight(f32d(block * block));
    let tmp = g.internal(f32d(total));
    let out = g.output(f32d(total));
    let mul = |x, dst| Op::MulVec {
        x,
        vec: sw,
        dst,
        rows: rows as u32,
        n: n as u32,
    };
    let lin = |x, dst| Op::Linear {
        x,
        weight: mat,
        dst,
        m: (total / block) as u32,
        in_f: block as u32,
        out_f: block as u32,
        w_off: 0,
    };
    if inverse {
        g.push(lin(xi, tmp));
        g.push(mul(tmp, out));
    } else {
        g.push(mul(xi, tmp));
        g.push(lin(tmp, out));
    }
    let h = sylvester(block);
    run(be, &g, &[(xi, x)], &[(sw, signs), (mat, &h)], out, total)
}

/// On the CPU, `Op::Hadamard` is the dense signs-and-matrix product it replaced, forward and
/// inverse, out of place and in place, and the inverse undoes the forward.
#[test]
fn hadamard_matches_the_dense_transform_on_cpu() {
    let cpu = infr_cpu::CpuBackend::new();
    let fwd = HadamardCase {
        rows: 3,
        n: 2 * HADAMARD_BLOCK,
        block: HADAMARD_BLOCK,
        inverse: false,
    };
    let x = synth(fwd.rows * fwd.n, 5);
    let signs = hadamard_signs(fwd.n, fwd.block);
    for inverse in [false, true] {
        let case = HadamardCase { inverse, ..fwd };
        let dense = hadamard_dense(&cpu, &x, &signs, case);
        for in_place in [false, true] {
            let err = maxerr(&hadamard_op(&cpu, &x, &signs, case, in_place), &dense);
            assert!(
                err < HADAMARD_DENSE_TOL,
                "inverse={inverse} in_place={in_place}: {err:e} from the dense product"
            );
        }
    }
    // The inverse undoes the forward, also at the widest block the op takes.
    let max = infr_core::graph::HADAMARD_MAX_BLOCK as usize;
    for block in [HADAMARD_BLOCK, max] {
        let fwd = HadamardCase {
            rows: 2,
            n: 2 * block,
            block,
            inverse: false,
        };
        let x = synth(fwd.rows * fwd.n, 7);
        let signs = hadamard_signs(fwd.n, block);
        let z = hadamard_op(&cpu, &x, &signs, fwd, false);
        let inv = HadamardCase {
            inverse: true,
            ..fwd
        };
        let err = maxerr(&hadamard_op(&cpu, &z, &signs, inv, false), &x);
        assert!(
            err < HADAMARD_DENSE_TOL,
            "block {block}: the inverse is {err:e} off the input"
        );
    }
}

/// On Vulkan, `Op::Hadamard` is the CPU's bits: both run the butterfly in the order the op fixes.
/// The shapes cover each build the host picks by block size, where the device runs it. The narrow
/// one packs several small blocks into a workgroup's chunk, with a ragged last chunk. The builds
/// for wider blocks take one block per workgroup: 256 and the widest block, `HADAMARD_MAX_BLOCK`,
/// take the wide build, 512 and 1024 their shuffle builds (the wide one on a device without
/// them). Shapes with more workgroups than one row of a dispatch grid holds run the split grid.
/// Which build ran, and what a split grid writes, are held in `infr-vulkan`. Only the plain
/// builds run here; `hadamard_q8_matches_separate_hadamard_and_quant_q8_bit_for_bit` holds the q8
/// twins to them.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn hadamard_vulkan_is_the_cpu_bits() {
    let Some(vk) = gpu() else {
        return;
    };
    let cpu = infr_cpu::CpuBackend::new();
    let max = infr_core::graph::HADAMARD_MAX_BLOCK as usize;
    for (rows, n, block) in [
        (3, 2 * HADAMARD_BLOCK, HADAMARD_BLOCK),
        (2, 2 * max, max),
        (1, 3 * 64, 64),
        (2_200_000, 4, 2),
        // The wide build, several blocks to a row (a workgroup each), and a grid of more of them
        // than a row holds.
        (7, 3 * 256, 256),
        (70_001, 256, 256),
        // 512 and 1024, each also past one row of the grid.
        (70_001, 512, 512),
        (3, 2 * 1024, 1024),
        (70_001, 1024, 1024),
        // The narrow build's widest block (EXL3's), alone in a chunk and with a ragged last one.
        (3, 2 * 128, 128),
        (5, 3 * 128, 128),
    ] {
        let x = synth(rows * n, 9);
        let signs = hadamard_signs(n, block);
        for inverse in [false, true] {
            let case = HadamardCase {
                rows,
                n,
                block,
                inverse,
            };
            for in_place in [false, true] {
                let c = hadamard_op(&cpu, &x, &signs, case, in_place);
                let v = hadamard_op(&vk, &x, &signs, case, in_place);
                let differ = c
                    .iter()
                    .zip(&v)
                    .filter(|(a, b)| a.to_bits() != b.to_bits())
                    .count();
                assert_eq!(
                    differ,
                    0,
                    "rows={rows} n={n} block={block} inverse={inverse} in_place={in_place}: \
                     Vulkan differs from the CPU (max {:e})",
                    maxerr(&c, &v)
                );
            }
        }
    }
}
