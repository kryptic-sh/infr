//! `Op::EbSample`, the entropy-bound sample DiffusionGemma's denoise loop takes of its canvas
//! logits: the CPU reference and Vulkan against the op's definition computed in f64.

use super::*;

/// One `[rows, n]` case: every row's logits, its uniform draw and the shared temperature divisor.
struct Case {
    name: &'static str,
    n: usize,
    logits: Vec<f32>,
    u: Vec<f32>,
    temp_inv: f32,
}

/// The index each row samples, stated by the case itself beside the reference's.
type Sampled = Vec<u32>;

/// A row of small noise with `hot` positions set, the shape of a model's logits.
fn peaked(n: usize, salt: usize, hot: &[(usize, f32)]) -> Vec<f32> {
    let mut row = synth(n, salt);
    for &(i, v) in hot {
        row[i] = v;
    }
    row
}

fn cases() -> Vec<(Case, Sampled)> {
    let mut v = Vec::new();

    v.push((
        Case {
            name: "one row",
            n: 4,
            logits: vec![0.0, 3.0, 1.0, 2.0],
            u: vec![0.5],
            temp_inv: 1.0,
        },
        vec![1],
    ));

    let n = 1000;
    let hot = [(17usize, 20.0f32), (511, 20.5), (900, 19.5)];
    v.push((
        Case {
            name: "several rows",
            n,
            logits: (0..3).flat_map(|r| peaked(n, r, &hot)).collect(),
            u: vec![0.1, 0.5, 0.9],
            temp_inv: 0.7,
        },
        vec![17, 511, 900],
    ));

    // Two equal maxima: the argmax is the lower index, and the draw walks them in index order.
    let tied = [(40usize, 20.0f32), (300, 20.0)];
    v.push((
        Case {
            name: "ties",
            n: 513,
            logits: (0..2).flat_map(|r| peaked(513, r, &tied)).collect(),
            u: vec![0.25, 0.75],
            temp_inv: 1.3,
        },
        vec![40, 300],
    ));

    // A flat row: `e = 1` everywhere, so the draw `(k + 0.5) / n` lands on `k`. The GPU's last
    // pass gives each of 256 threads a chunk of `ceil(n / 256)` logits; the rows take the last
    // logit of one chunk, the first of the next, and both ends of the row, with `n` a multiple
    // of the chunk and not.
    for n in [1024usize, 1001] {
        let chunk = n.div_ceil(256);
        let picks = [0, chunk - 1, chunk, 100 * chunk - 1, 100 * chunk, n - 1];
        v.push((
            Case {
                name: "flat rows at chunk boundaries",
                n,
                logits: vec![0.25; picks.len() * n],
                u: picks.iter().map(|&k| (k as f32 + 0.5) / n as f32).collect(),
                temp_inv: 2.0,
            },
            picks.iter().map(|&k| k as u32).collect(),
        ));
    }

    // Near ties and draws exactly on chunk boundaries: tied maxima in different chunks and
    // inside one chunk, plus flat rows whose draw lands on the last element of a chunk.
    let n = 2048;
    let chunk = n / 256;
    let mut logits = vec![-1000.0f32; 4 * n];
    logits[5] = 5.0;
    logits[1500] = 5.0;
    logits[n + 7] = 5.0;
    logits[n + 1500] = 5.0 - f32::EPSILON * 8.0;
    for r in 2..4 {
        for v in 0..n {
            logits[r * n + v] = 0.25;
        }
    }
    let picks = [
        (3 * chunk) as f32 / n as f32,
        (100 * chunk) as f32 / n as f32,
    ];
    v.push((
        Case {
            name: "near ties and draws on chunk boundaries",
            n,
            logits,
            u: vec![0.25, 0.75, picks[0], picks[1]],
            temp_inv: 1.0,
        },
        vec![5, 1500, 23, 799],
    ));

    // One logit far above the rest: every other exponential underflows to zero.
    let n = 777;
    v.push((
        Case {
            name: "an extreme value",
            n,
            logits: (0..2)
                .flat_map(|r| peaked(n, r, &[(n - 1 - r, 1000.0)]))
                .collect(),
            u: vec![0.5, 0.999],
            temp_inv: 1.0,
        },
        vec![776, 775],
    ));

    // Pass 3 rounding fall-through: with `n = 512`, chunk 0 is `[0, 2)` (sum 1.0) and chunk 1 is
    // `[2, 4)` (`e[2] ≈ 7.5e-8`, between 0.5 and 1 ULP of 1.0). Chunk 2 adds ~6.2e-8 + 1.0 so
    // `u = 0.5` puts `target` at `1.0 + 2^-23`. `running + sval[1]` rounds up to `1.0 + 2^-23`,
    // selecting chunk 1, while `sval[1] < target - running` (= 2^-23) — the rescan must still
    // pick token 2 instead of falling through to `n - 1`.
    let n = 512;
    let mut logits = vec![-1000.0f32; n];
    logits[0] = 0.0;
    logits[2] = -16.4;
    logits[4] = -16.6;
    logits[5] = 0.0;
    v.push((
        Case {
            name: "chunk rounding fall-through",
            n,
            logits,
            u: vec![0.5],
            temp_inv: 1.0,
        },
        vec![2],
    ));
    v
}

/// The op's definition in f64: `(argmax, entropy, sampled, max z, Z)` of one row.
fn definition(row: &[f32], temp_inv: f32, u: f32) -> (u32, f64, u32, f64, f64) {
    let z: Vec<f64> = row
        .iter()
        .map(|&x| f64::from(x) * f64::from(temp_inv))
        .collect();
    let m = z.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let argmax = z.iter().position(|&z| z == m).expect("a maximum") as u32;
    let e: Vec<f64> = z.iter().map(|&z| (z - m).exp()).collect();
    let total: f64 = e.iter().sum();
    let entropy = -e
        .iter()
        .map(|&e| e / total)
        .filter(|&p| p > 0.0)
        .map(|p| p * p.ln())
        .sum::<f64>();
    let target = f64::from(u) * total;
    let mut cum = 0.0;
    let sampled = e
        .iter()
        .position(|&e| {
            cum += e;
            cum >= target
        })
        .unwrap_or_else(|| row.len() - 1) as u32;
    (argmax, entropy, sampled, m, total)
}

/// Run the case as one `Op::EbSample` graph on `be` and hold each row to the definition: ids
/// exactly, entropy within 1e-4 or one part in a thousand.
fn check(be: &dyn Backend, case: &Case, want_sampled: &[u32]) {
    let (rows, n) = (case.u.len(), case.n);
    assert_eq!(case.logits.len(), rows * n, "{}", case.name);
    let mut g = Graph::new();
    let x = g.input(TensorDesc::new(vec![rows, n], DType::F32));
    let draws = g.input(f32d(rows + 1));
    let [argmax, entropy, sampled, max, z] = [(); 5].map(|()| g.output(f32d(rows)));
    g.push(Op::EbSample {
        x,
        draws,
        dst_argmax: argmax,
        dst_entropy: entropy,
        dst_sampled: sampled,
        dst_max: Some(max),
        dst_z: Some(z),
        rows: rows as u32,
        n: n as u32,
    });
    let mut drawn = case.u.clone();
    drawn.push(case.temp_inv);

    let upload = |data: &[f32]| {
        let buf = be
            .alloc(data.len() * 4, BufferUsage::Activations)
            .expect("alloc in");
        be.upload(buf.as_ref(), bytemuck::cast_slice(data)).unwrap();
        buf
    };
    let (xb, db) = (upload(&case.logits), upload(&drawn));
    let outs = [argmax, entropy, sampled, max, z].map(|id| {
        let buf = be
            .alloc(rows * 4, BufferUsage::Readback)
            .expect("alloc out");
        (id, buf)
    });
    let mut b = Bindings::new();
    b.bind(x, xb.as_ref());
    b.bind(draws, db.as_ref());
    for (id, buf) in &outs {
        b.bind(*id, buf.as_ref());
    }
    let plan = be.compile(&g).expect("compile");
    be.execute(plan.as_ref(), &b).expect("execute");
    let [argmax, entropy, sampled, max, z] = outs.map(|(_, buf)| {
        let mut words = vec![0u32; rows];
        be.download(buf.as_ref(), bytemuck::cast_slice_mut(&mut words))
            .unwrap();
        words
    });

    for r in 0..rows {
        let row = &case.logits[r * n..(r + 1) * n];
        let (want_argmax, want_entropy, want, want_max, want_z) =
            definition(row, case.temp_inv, case.u[r]);
        let what = format!("{} {}, n={n}, row {r}", be.name(), case.name);
        assert_eq!(want, want_sampled[r], "{what}: the case is not as stated");
        assert_eq!(argmax[r], want_argmax, "{what}: argmax");
        assert_eq!(sampled[r], want, "{what}: sampled");
        let got = f64::from(f32::from_bits(entropy[r]));
        let err = (got - want_entropy).abs();
        assert!(
            err < 1e-4 || err < 1e-3 * want_entropy.abs(),
            "{what}: entropy {got}, want {want_entropy}"
        );
        let got_max = f64::from(f32::from_bits(max[r]));
        assert_eq!(got_max, f64::from(want_max as f32), "{what}: max z");
        let got_z = f64::from(f32::from_bits(z[r]));
        let zerr = (got_z - want_z).abs();
        assert!(
            zerr < 1e-4 || zerr < 1e-3 * want_z.abs(),
            "{what}: Z {got_z}, want {want_z}"
        );
    }
}

#[test]
fn eb_sample_matches_its_definition_on_the_cpu() {
    let cpu = infr_cpu::CpuBackend::new();
    for (case, sampled) in &cases() {
        check(&cpu, case, sampled);
    }
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn eb_sample_parity() {
    let Some(vk) = gpu() else {
        return;
    };
    for (case, sampled) in &cases() {
        check(&vk, case, sampled);
    }
}
