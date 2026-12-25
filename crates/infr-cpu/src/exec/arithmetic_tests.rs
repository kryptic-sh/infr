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
