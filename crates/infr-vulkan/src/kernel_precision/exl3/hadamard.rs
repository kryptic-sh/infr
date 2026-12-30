//! The Hadamard family: the butterflies, the bound and floor they carry through, and the
//! standalone transforms' cases.

use super::*;

/// The rotation block of EXL3 (`infr_gguf::exl3::HADAMARD_BLOCK`), which `exl3_mmv_had_w*` and
/// `exl3_reduce_had` hard-code.
pub(super) const BLOCK: usize = infr_gguf::exl3::HADAMARD_BLOCK;

/// The unnormalized Walsh-Hadamard butterflies over `blk` (`hadamard.glsl`'s `HAD_STAGES`):
/// stride 1, 2, … up to half the block, each pair `(a, b)` replaced by `f(a, b)`. The pairs of
/// one stage are disjoint, so the order within a stage does not matter.
pub(super) fn butterflies<T: Copy>(blk: &mut [T], f: impl Fn(T, T) -> (T, T)) {
    let mut len = 1;
    while len < blk.len() {
        for i in (0..blk.len()).filter(|i| i % (2 * len) < len) {
            (blk[i], blk[i + len]) = f(blk[i], blk[i + len]);
        }
        len *= 2;
    }
}

/// One rotation block in all three forms the cases need: the bound (each `±` a rounded add),
/// the host's f32 evaluation in the kernel's one order, and each output's magnitude (the sum of
/// its inputs' magnitudes).
fn rotate_block(b: &mut [Bounded], f: &mut [f32], m: &mut [f64]) {
    butterflies(b, |a, c| (a.add(c), a.sub(c)));
    butterflies(f, |a, c| (a + c, a - c));
    butterflies(m, |a, c| (a + c, a + c));
}

/// What a case's outputs are held to: each output's bound and magnitude, and the host's
/// evaluation in the kernel's order (the floor).
pub(super) struct Want {
    pub(super) bounded: Vec<Bounded>,
    pub(super) mag: Vec<f64>,
    pub(super) host: Vec<f32>,
}

/// `x` as it is, exact.
pub(super) fn as_is(x: &[f32]) -> Want {
    Want {
        bounded: x.iter().map(|&v| Bounded::exact(v)).collect(),
        mag: x.iter().map(|&v| f64::from(v).abs()).collect(),
        host: x.to_vec(),
    }
}

/// `x` times `scale` elementwise (each product rounded once), as a [`Want`].
pub(super) fn scaled(x: &[f32], scale: impl Fn(usize) -> f32) -> Want {
    Want {
        bounded: (0..x.len())
            .map(|i| Bounded::exact(x[i]).mul(Bounded::exact(scale(i))))
            .collect(),
        mag: (0..x.len())
            .map(|i| f64::from(x[i]).abs() * f64::from(scale(i)).abs())
            .collect(),
        host: (0..x.len()).map(|i| x[i] * scale(i)).collect(),
    }
}

/// `w` through the butterflies of every `block`-wide block.
pub(super) fn rotate(mut w: Want, block: usize) -> Want {
    for ((b, f), m) in w
        .bounded
        .chunks_mut(block)
        .zip(w.host.chunks_mut(block))
        .zip(w.mag.chunks_mut(block))
    {
        rotate_block(b, f, m);
    }
    w
}

/// `got` against `w` with its floor, and the order figure of the kernel's one order. The
/// Hadamard kernels have no product that feeds an add in one expression (each multiply is stored
/// before the butterflies read it, or is the last step), so no contraction is open to a driver,
/// and each butterfly is one add or subtract: the floor is the only conforming order. So is
/// `exl3_reduce_had`'s at one or two planes ([`Mmv::judge_reduce`]).
pub(super) fn judge_one_order(got: &[f32], w: &Want) -> Judged {
    Judged {
        score: Some(bounded_score(
            got,
            &w.bounded,
            &w.mag,
            &|_| 0.0,
            Some(&w.host),
        )),
        rms: true,
        fail: None,
        note: "one conforming order".into(),
        order: order_figures(got, &[(WRITTEN, w.host.clone())]),
    }
}

/// One standalone Hadamard transform: `rows` rows of `n`, in `block`-wide blocks, the signs
/// applied before the butterflies (forward) or after them (inverse).
#[derive(Clone, Copy)]
pub(super) struct Had {
    pub(super) rows: usize,
    pub(super) n: usize,
    pub(super) block: usize,
    pub(super) inverse: bool,
}

impl Had {
    /// The build `Recorder::hadamard` takes for the block on `be`: the narrow build up to
    /// [`BLOCK`], the shuffle builds where `takes_shuffle_build` admits them, and the wide
    /// `hadamard` build otherwise.
    fn stem(self, be: &crate::VulkanBackend) -> &'static str {
        if self.block <= BLOCK {
            "hadamard_s128"
        } else if crate::recorder::takes_shuffle_build(be, self.block, false) {
            match self.block {
                crate::recorder::HADAMARD_S512_BLOCK => "hadamard_s512",
                crate::recorder::HADAMARD_S1024_BLOCK => "hadamard_s1024",
                _ => unreachable!("only blocks 512 and 1024 take a shuffle build"),
            }
        } else {
            "hadamard"
        }
    }

    pub(super) fn inputs(self) -> (Vec<f32>, Vec<f32>) {
        let mut rng = Lcg::new((self.rows * self.n + self.block) as u64 + u64::from(self.inverse));
        let x = (0..self.rows * self.n)
            .map(|_| rng.value(false, 3.0))
            .collect();
        let signs = (0..self.n).map(|_| rng.value(false, 1.0)).collect();
        (x, signs)
    }

    /// The transform of `x`, forward or inverse as `inverse` says (the plant asks for the
    /// direction the GPU did not run).
    pub(super) fn want(self, x: &[f32], signs: &[f32], inverse: bool) -> Want {
        let sign = |i: usize| signs[i % self.n];
        if inverse {
            let mut w = rotate(as_is(x), self.block);
            for (i, ((b, f), m)) in w
                .bounded
                .iter_mut()
                .zip(&mut w.host)
                .zip(&mut w.mag)
                .enumerate()
            {
                *b = b.mul(Bounded::exact(sign(i)));
                *f *= sign(i);
                *m *= f64::from(sign(i)).abs();
            }
            w
        } else {
            rotate(scaled(x, sign), self.block)
        }
    }

    pub(super) fn run(
        self,
        be: &crate::VulkanBackend,
        x: &[f32],
        signs: &[f32],
    ) -> Result<Vec<f32>, String> {
        let bx = up_f32(be, x, BufferUsage::Activations);
        let bs = up_f32(be, signs, BufferUsage::Activations);
        let y = zeros(be, x.len() * 4);
        record(be, |rec| {
            rec.hadamard(
                bx.as_ref(),
                bs.as_ref(),
                y.as_ref(),
                self.rows,
                self.n,
                self.block,
                self.inverse,
                None,
            )
            .map_err(|e| e.to_string())
        })?;
        Ok(down_f32(be, y.as_ref(), x.len()))
    }
}

/// The narrow build at blocks below, at and (by rows) across its 128-element chunk, the last
/// chunk partial; the wide build up to its largest block, including the tile boundary and both
/// multi-tile counts.
pub(super) const HADS: [(usize, usize, usize); 8] = [
    (5, 96, 32),
    (3, 384, 64),
    (3, 384, BLOCK),
    (2, 512, 256),
    (3, 1024, 512),
    (2, 2048, 1024),
    (1, 2048, 2048),
    (1, 4096, 4096),
];

pub(super) fn had_case(h: Had, be: &crate::VulkanBackend) -> DirectCase {
    let stem = h.stem(be);
    DirectCase {
        family: "hadamard",
        label: format!(
            "{} rows={} n={} block={}",
            if h.inverse { "inverse" } else { "forward" },
            h.rows,
            h.n,
            h.block
        ),
        stems: vec![stem],
        judged: stem,
        tune: &[],
        prec: None,
        run: Box::new(move |be| {
            let (x, signs) = h.inputs();
            let got = h.run(be, &x, &signs)?;
            Ok(judge_one_order(&got, &h.want(&x, &signs, h.inverse)))
        }),
    }
}
