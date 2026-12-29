use super::*;
use infr_core::tensor::TensorDesc;

/// `Op::HadamardPerm` loads each destination head `k * rep + r` from source head `r * nk + k`
/// before the destination-order signs and the forward butterfly.
#[test]
fn hadamard_perm_maps_grouped_heads_before_the_transform() {
    let be = CpuBackend::new();
    let upload = |v: &[f32]| {
        let b = be
            .alloc(std::mem::size_of_val(v).max(4), BufferUsage::Activations)
            .unwrap();
        be.upload(b.as_ref(), bytemuck::cast_slice(v)).unwrap();
        b
    };
    let run = |rows: usize,
               n: usize,
               block: u32,
               hd: u32,
               nk: u32,
               rep: u32,
               x: &[f32],
               signs: &[f32]|
     -> Vec<f32> {
        let mut g = Graph::new();
        let xt = g.input(TensorDesc::new(vec![rows, n], DType::F32));
        let st = g.weight(TensorDesc::new(vec![n], DType::F32));
        let dst = g.output(TensorDesc::new(vec![rows, n], DType::F32));
        g.push(Op::HadamardPerm {
            x: xt,
            signs: st,
            dst,
            rows: rows as u32,
            n: n as u32,
            block,
            inverse: false,
            hd,
            nk,
            rep,
        });
        let xb = upload(x);
        let sb = upload(signs);
        let db = be.alloc(rows * n * 4, BufferUsage::Activations).unwrap();
        let mut bind = Bindings::new();
        bind.bind(xt, xb.as_ref());
        bind.bind(st, sb.as_ref());
        bind.bind(dst, db.as_ref());
        let plan = be.compile(&g).unwrap();
        be.execute(plan.as_ref(), &bind).unwrap();
        let mut raw = vec![0u8; rows * n * 4];
        be.download(db.as_ref(), &mut raw).unwrap();
        bytemuck::cast_slice(&raw).to_vec()
    };

    // block = 1: the butterfly is the identity, so the output is exactly the permuted input
    // carrying the destination-order signs.
    let (rows, hd, nk, rep) = (2usize, 2u32, 2u32, 3u32);
    let n = hd as usize * nk as usize * rep as usize;
    let x: Vec<f32> = (0..rows * n).map(|i| (i + 1) as f32).collect();
    let signs: Vec<f32> = (0..n)
        .map(|i| if i % 3 == 0 { -2.0 } else { 1.5 })
        .collect();
    let got = run(rows, n, 1, hd, nk, rep, &x, &signs);
    for row in 0..rows {
        for col in 0..n {
            let head = col / hd as usize;
            let lane = col % hd as usize;
            let k = head / rep as usize;
            let r = head % rep as usize;
            let src = (r * nk as usize + k) * hd as usize + lane;
            let want = x[row * n + src] * signs[col];
            assert_eq!(
                got[row * n + col].to_bits(),
                want.to_bits(),
                "row {row} col {col}"
            );
        }
    }

    // block = 4: the permutation runs before the signs and the forward butterfly.
    let (hd, nk, rep) = (2u32, 2u32, 2u32);
    let n = 8usize;
    let x: Vec<f32> = (0..rows * n).map(|i| i as f32 * 0.25 - 1.5).collect();
    let signs: Vec<f32> = (0..n)
        .map(|i| if i % 2 == 0 { 1.0 } else { -0.5 })
        .collect();
    let got = run(rows, n, 4, hd, nk, rep, &x, &signs);
    for row in 0..rows {
        let mut want: Vec<f32> = (0..n)
            .map(|col| {
                let head = col / hd as usize;
                let lane = col % hd as usize;
                let k = head / rep as usize;
                let r = head % rep as usize;
                let src = (r * nk as usize + k) * hd as usize + lane;
                x[row * n + src] * signs[col]
            })
            .collect();
        for blk in want.as_chunks_mut::<4>().0 {
            let mut len = 1;
            while len < 4 {
                for i in (0..4).filter(|i| i % (2 * len) < len) {
                    let (a, b) = (blk[i], blk[i + len]);
                    blk[i] = a + b;
                    blk[i + len] = a - b;
                }
                len *= 2;
            }
        }
        for col in 0..n {
            assert_eq!(
                got[row * n + col].to_bits(),
                want[col].to_bits(),
                "block-4 row {row} col {col}"
            );
        }
    }
}

fn run_ssmax(
    [rows, n_head, head_dim]: [usize; 3],
    pos: u32,
    x: &[f32],
    s: &[f32],
    b: &[f32],
    in_place: bool,
) -> Vec<f32> {
    let be = CpuBackend::new();
    let upload = |v: &[f32]| {
        let buf = be
            .alloc(std::mem::size_of_val(v).max(4), BufferUsage::Activations)
            .unwrap();
        be.upload(buf.as_ref(), bytemuck::cast_slice(v)).unwrap();
        buf
    };
    let mut g = Graph::new();
    let xt = g.input(TensorDesc::new(vec![rows, n_head * head_dim], DType::F32));
    let st = g.weight(TensorDesc::new(vec![n_head], DType::F32));
    let bt = g.weight(TensorDesc::new(vec![n_head], DType::F32));
    let dst = if in_place {
        xt
    } else {
        g.output(TensorDesc::new(vec![rows, n_head * head_dim], DType::F32))
    };
    g.push(Op::Ssmax {
        x: xt,
        s: st,
        b: bt,
        dst,
        rows: rows as u32,
        n_head: n_head as u32,
        head_dim: head_dim as u32,
        pos,
    });
    let xb = upload(x);
    let sb = upload(s);
    let bb = upload(b);
    let db = (!in_place).then(|| be.alloc(x.len() * 4, BufferUsage::Activations).unwrap());
    let mut bind = Bindings::new();
    bind.bind(xt, xb.as_ref())
        .bind(st, sb.as_ref())
        .bind(bt, bb.as_ref());
    if let Some(db) = &db {
        bind.bind(dst, db.as_ref());
    }
    let plan = be.compile(&g).unwrap();
    be.execute(plan.as_ref(), &bind).unwrap();
    let mut raw = vec![0u8; x.len() * 4];
    be.download(db.as_deref().unwrap_or_else(|| xb.as_ref()), &mut raw)
        .unwrap();
    bytemuck::cast_slice(&raw).to_vec()
}

#[test]
fn ssmax_with_zero_scale_and_unit_bias_is_bit_identical_to_the_input() {
    let (rows, nh, hd) = (4usize, 3usize, 5usize);
    let x: Vec<f32> = (0..rows * nh * hd)
        .map(|i| (i as f32 - 25.0) * 0.125)
        .collect();
    let s = vec![0.0; nh];
    let b = vec![1.0; nh];
    for (pos, in_place) in [(0, false), (7, true)] {
        let got = run_ssmax([rows, nh, hd], pos, &x, &s, &b, in_place);
        for (i, (&g, &w)) in got.iter().zip(&x).enumerate() {
            assert_eq!(
                g.to_bits(),
                w.to_bits(),
                "pos={pos} in_place={in_place} [{i}]"
            );
        }
    }
}

#[test]
fn ssmax_scales_each_head_by_position_and_flips_signs_when_factor_is_negative() {
    let (rows, nh, hd, pos) = (3usize, 2usize, 4usize, 2u32);
    let x: Vec<f32> = (0..rows * nh * hd)
        .map(|i| if i % 2 == 0 { 1.5 } else { -0.75 } + (i as f32) * 0.1)
        .collect();
    // Head 0 has negative scale so at pos >= 2 its factor is negative and flips signs; head 1
    // stays positive.
    let s = vec![-1.5, 0.4];
    let b = vec![0.25, 1.0];
    let got = run_ssmax([rows, nh, hd], pos, &x, &s, &b, true);
    for r in 0..rows {
        let p = (pos as usize + r) as f32;
        let ln_p1 = infr_core::math::ln(p + 1.0);
        for h in 0..nh {
            let factor = s[h] * ln_p1 + b[h];
            if h == 0 {
                assert!(
                    factor < 0.0,
                    "row {r} head 0 factor {factor} should be negative"
                );
            } else {
                assert!(
                    factor > 0.0,
                    "row {r} head 1 factor {factor} should be positive"
                );
            }
            for d in 0..hd {
                let idx = (r * nh + h) * hd + d;
                let want = x[idx] * factor;
                assert_eq!(got[idx].to_bits(), want.to_bits(), "r={r} h={h} d={d}");
                if x[idx] != 0.0 && h == 0 {
                    assert_ne!(got[idx].is_sign_positive(), x[idx].is_sign_positive());
                }
            }
        }
    }
}
