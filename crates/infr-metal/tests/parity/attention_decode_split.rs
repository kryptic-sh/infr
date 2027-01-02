//! Multi-threadgroup split-KV decode attention parity for `f16` `head_dim = 256`.

use super::*;

/// Multi-threadgroup split-KV decode parity (`attnvec_split_f16kv_hd256` +
/// `attnvec_split_reduce_f32`) for under-subscribed `f16` `head_dim = 256` launches:
/// `nh = 1` (32 splits, full `tg_w[32]`), `nh = 2` (16 splits), `nh = 4`/`8`,
/// uneven tail `kv = 130`, wrapped long SWA ring (`window = 2048`, `cap_rows = 2048`,
/// `kv_len = 2500`), linear `window = 2048`, and masked non-finite `V` (`+Inf`/`NaN`).
#[test]
#[ignore = "requires a Metal GPU"]
fn attention_decode_split_hd256_parity() {
    let be = MetalBackend::new().expect("metal backend");
    let cpu = CpuBackend::new();
    let split_kern = "attnvec_split_f16kv_hd256";
    let reduce_kern = "attnvec_split_reduce_f32";
    let vec_kern = "attnvec_f16kv_hd256";
    if let Err(why) = be.kernel_fits(split_kern, 256) {
        infr_testkit::not_exercised("attention_decode_split_hd256_parity", &why);
        return;
    }
    if let Err(why) = be.kernel_fits(reduce_kern, 32) {
        infr_testkit::not_exercised("attention_decode_split_hd256_parity", &why);
        return;
    }

    struct SplitCase {
        what: &'static str,
        nh: usize,
        nkv: usize,
        kv_len: usize,
        cap_rows: usize,
        pos: usize,
        mask: AttnMask,
        dead_slots: Vec<usize>,
        seed: u64,
    }

    let cases = [
        SplitCase {
            what: "nh=1 nkv=1 kv=130 causal (32 splits, 27 empty)",
            nh: 1,
            nkv: 1,
            kv_len: 130,
            cap_rows: 144,
            pos: 129,
            mask: AttnMask::Causal,
            dead_slots: (130..144).collect(),
            seed: 1208,
        },
        SplitCase {
            what: "nh=1 nkv=1 kv=1024 causal (32 splits)",
            nh: 1,
            nkv: 1,
            kv_len: 1024,
            cap_rows: 1040,
            pos: 1023,
            mask: AttnMask::Causal,
            dead_slots: (1024..1040).collect(),
            seed: 1206,
        },
        SplitCase {
            what: "nh=2 nkv=1 kv=512 causal (16 splits)",
            nh: 2,
            nkv: 1,
            kv_len: 512,
            cap_rows: 528,
            pos: 511,
            mask: AttnMask::Causal,
            dead_slots: (512..528).collect(),
            seed: 1207,
        },
        SplitCase {
            what: "nh=3 nkv=1 kv=512 causal (10 splits)",
            nh: 3,
            nkv: 1,
            kv_len: 512,
            cap_rows: 528,
            pos: 511,
            mask: AttnMask::Causal,
            dead_slots: (512..528).collect(),
            seed: 1209,
        },
        SplitCase {
            what: "nh=4 nkv=1 kv=512 causal",
            nh: 4,
            nkv: 1,
            kv_len: 512,
            cap_rows: 528,
            pos: 511,
            mask: AttnMask::Causal,
            dead_slots: (512..528).collect(),
            seed: 1201,
        },
        SplitCase {
            what: "nh=8 nkv=2 kv=1024 causal",
            nh: 8,
            nkv: 2,
            kv_len: 1024,
            cap_rows: 1040,
            pos: 1023,
            mask: AttnMask::Causal,
            dead_slots: (1024..1040).collect(),
            seed: 1202,
        },
        SplitCase {
            what: "nh=4 nkv=1 kv=130 uneven tail causal",
            nh: 4,
            nkv: 1,
            kv_len: 130,
            cap_rows: 144,
            pos: 129,
            mask: AttnMask::Causal,
            dead_slots: (130..144).collect(),
            seed: 1203,
        },
        SplitCase {
            what: "nh=4 nkv=1 kv=2500 window=2048 wrapped ring",
            nh: 4,
            nkv: 1,
            kv_len: 2500,
            cap_rows: 2048,
            pos: 2499,
            mask: AttnMask::SlidingWindow(2048),
            // Live keys are 452..=2499 (2048 keys), filling every slot in the 2048-row ring.
            dead_slots: vec![],
            seed: 1204,
        },
        SplitCase {
            what: "nh=4 nkv=1 kv=2100 window=2048 linear masked lo",
            nh: 4,
            nkv: 1,
            kv_len: 2100,
            cap_rows: 2112,
            pos: 2099,
            mask: AttnMask::SlidingWindow(2048),
            // Keys 0..52 are below `lo = 52`; keys 2100..2112 are past causal end.
            dead_slots: (0..52).chain(2100..2112).collect(),
            seed: 1205,
        },
    ];

    let tol = 1e-5f32;
    let hd = 256usize;
    let mut overall_worst = 0.0f32;
    let mut first_fail: Option<String> = None;

    for c in &cases {
        let q = rand_f32(c.nh * hd, c.seed);
        let k = rand_f32(c.cap_rows * c.nkv * hd, c.seed + 1);
        let v_base = rand_f32(c.cap_rows * c.nkv * hd, c.seed + 2);
        let row_elems = c.nkv * hd;
        let plants: &[f32] = if c.dead_slots.is_empty() {
            &[0.0]
        } else {
            &[0.0, f32::INFINITY, f32::NAN]
        };
        for &plant in plants {
            let mut v = v_base.clone();
            for &slot in &c.dead_slots {
                v[slot * row_elems..(slot + 1) * row_elems].fill(plant);
            }
            let mut g = Graph::new();
            let qt = g.input(TensorDesc::new(vec![1, c.nh, hd], DType::F32));
            let kc = g.input(TensorDesc::new(vec![c.cap_rows, c.nkv, hd], DType::F16));
            let vc = g.input(TensorDesc::new(vec![c.cap_rows, c.nkv, hd], DType::F16));
            let dst = g.output(TensorDesc::new(vec![1, c.nh, hd], DType::F32));
            g.push(Op::Attention {
                q: qt,
                k_cache: kc,
                v_cache: vc,
                dst,
                rows: 1,
                kv_len: c.kv_len as u32,
                n_head: c.nh as u32,
                n_kv: c.nkv as u32,
                head_dim: hd as u32,
                scale: 1.0 / (hd as f32).sqrt(),
                mask: c.mask,
                pos: c.pos as u32,
                sinks: None,
                key_bias: None,
                comp: None,
            });
            let bound = vec![
                (qt, f32_bytes(&q)),
                (kc, f16_bytes(&k)),
                (vc, f16_bytes(&v)),
            ];
            let want = run(&cpu, &g, &bound, dst, c.nh * hd);
            be.observe_dispatches(true);
            let got = run(&be, &g, &bound, dst, c.nh * hd);
            be.assert_kernel_dispatched(split_kern);
            be.assert_kernel_dispatched(reduce_kern);
            assert!(
                !be.dispatched_kernel_names().contains(&vec_kern),
                "{}: routing unexpectedly dispatched {vec_kern}",
                c.what
            );
            be.observe_dispatches(false);

            let mut case_worst = 0.0f32;
            let mut nonfinite: Option<(usize, f32)> = None;
            let mut worst_elem = (0usize, 0.0f32, 0.0f32);
            for (i, (&w, &m)) in want.iter().zip(&got).enumerate() {
                if !m.is_finite() {
                    if nonfinite.is_none() {
                        nonfinite = Some((i, m));
                    }
                    continue;
                }
                let err = (w - m).abs() / w.abs().max(1.0);
                if err > case_worst {
                    case_worst = err;
                    worst_elem = (i, w, m);
                }
            }
            overall_worst = overall_worst.max(case_worst);
            if let Some((i, m)) = nonfinite {
                if first_fail.is_none() {
                    first_fail = Some(format!(
                        "{}: plant={plant} elem {i} is non-finite ({m})",
                        c.what
                    ));
                }
            } else if case_worst > tol && first_fail.is_none() {
                let (i, w, m) = worst_elem;
                first_fail = Some(format!(
                    "{}: plant={plant} worst elem {i}: cpu={w} metal={m} rel_err={case_worst:.6e} > {tol:.1e}",
                    c.what
                ));
            }
        }
    }
    eprintln!("attention_decode_split_hd256_parity max_err={overall_worst:.6e}");
    if let Some(msg) = first_fail {
        panic!("{msg}");
    }
}

/// Live `NaN` in `q` (all scores `NaN`) or in all 32 keys of the first live block of a
/// simdgroup must propagate to a non-finite output on both static `attnvec_split_f16kv_hd256`
/// and dynamic replay `attnvec_dyn_split_f16kv_hd256`, matching `attnvec_body`.
#[test]
#[ignore = "requires a Metal GPU"]
fn attention_decode_split_hd256_propagates_live_nan() {
    let be = MetalBackend::new().expect("metal backend");
    let split_kern = "attnvec_split_f16kv_hd256";
    let dyn_kern = "attnvec_dyn_split_f16kv_hd256";
    let reduce_kern = "attnvec_split_reduce_f32";
    for (kern, need) in [(split_kern, 256), (dyn_kern, 256), (reduce_kern, 32)] {
        if let Err(why) = be.kernel_fits(kern, need) {
            infr_testkit::not_exercised("attention_decode_split_hd256_propagates_live_nan", &why);
            return;
        }
    }

    let (nh, nkv, hd) = (4usize, 1usize, 256usize);
    let (kv_len, cap_rows, pos) = (512usize, 528usize, 511usize);
    let row_elems = nkv * hd;
    let q_finite = rand_f32(nh * hd, 1301);
    let k_finite = rand_f32(cap_rows * row_elems, 1302);
    let v_finite = rand_f32(cap_rows * row_elems, 1303);

    let mut q_nan = q_finite.clone();
    q_nan.fill(f32::NAN);

    // Fill all 32 rows of block 0 (first live block of split 0, simdgroup 0) with NaN.
    let mut k_first_blk_nan = k_finite.clone();
    k_first_blk_nan[..32 * row_elems].fill(f32::NAN);

    let mut failures = Vec::new();

    // Static path: both cases must produce non-finite outputs.
    for (what, q, k) in [
        ("static nan q", &q_nan, &k_finite),
        ("static nan first live block k", &q_finite, &k_first_blk_nan),
    ] {
        let mut g = Graph::new();
        let qt = g.input(TensorDesc::new(vec![1, nh, hd], DType::F32));
        let kc = g.input(TensorDesc::new(vec![cap_rows, nkv, hd], DType::F16));
        let vc = g.input(TensorDesc::new(vec![cap_rows, nkv, hd], DType::F16));
        let dst = g.output(TensorDesc::new(vec![1, nh, hd], DType::F32));
        g.push(Op::Attention {
            q: qt,
            k_cache: kc,
            v_cache: vc,
            dst,
            rows: 1,
            kv_len: kv_len as u32,
            n_head: nh as u32,
            n_kv: nkv as u32,
            head_dim: hd as u32,
            scale: 1.0 / (hd as f32).sqrt(),
            mask: AttnMask::Causal,
            pos: pos as u32,
            sinks: None,
            key_bias: None,
            comp: None,
        });
        let bound = vec![
            (qt, f32_bytes(q)),
            (kc, f16_bytes(k)),
            (vc, f16_bytes(&v_finite)),
        ];
        be.observe_dispatches(true);
        let got = run(&be, &g, &bound, dst, nh * hd);
        be.assert_kernel_dispatched(split_kern);
        be.assert_kernel_dispatched(reduce_kern);
        be.observe_dispatches(false);
        if let Some(pos_fin) = got.iter().position(|x| x.is_finite()) {
            let finite_count = got.iter().filter(|x| x.is_finite()).count();
            failures.push(format!(
                "{what}: {finite_count}/{} finite (first at {pos_fin}: {})",
                got.len(),
                got[pos_fin]
            ));
        }
    }

    // Dynamic replay path: Op::QkNormRope introduces the positions buffer so Op::Attention
    // selects `attnvec_dyn_split_f16kv_hd256`.
    let rope_x = rand_f32(hd, 1304);
    let rope_w = rand_f32(hd, 1305);
    let mut g = Graph::new();
    let rx = g.input(TensorDesc::new(vec![1, 1, hd], DType::F32));
    let rw = g.weight(TensorDesc::new(vec![hd], DType::F32));
    let positions = g.input(TensorDesc::new(vec![1], DType::I32));
    let roped = g.internal(TensorDesc::new(vec![1, 1, hd], DType::F32));
    g.push(Op::QkNormRope {
        x: rx,
        weight: rw,
        positions,
        dst: roped,
        rows: 1,
        n_head: 1,
        head_dim: hd as u32,
        rope_dim: hd as u32,
        theta: 1e4,
        eps: 1e-6,
        freq_factors: None,
        x_stride: 0,
        x_off: 0,
        x_head_stride: 0,
    });
    let qt = g.input(TensorDesc::new(vec![1, nh, hd], DType::F32));
    let kc = g.input(TensorDesc::new(vec![cap_rows, nkv, hd], DType::F16));
    let vc = g.input(TensorDesc::new(vec![cap_rows, nkv, hd], DType::F16));
    let dst = g.output(TensorDesc::new(vec![1, nh, hd], DType::F32));
    g.push(Op::Attention {
        q: qt,
        k_cache: kc,
        v_cache: vc,
        dst,
        rows: 1,
        kv_len: kv_len as u32,
        n_head: nh as u32,
        n_kv: nkv as u32,
        head_dim: hd as u32,
        scale: 1.0 / (hd as f32).sqrt(),
        mask: AttnMask::Causal,
        pos: pos as u32,
        sinks: None,
        key_bias: None,
        comp: None,
    });

    let mb_rx = be.alloc(hd * 4, BufferUsage::Activations).unwrap();
    let mb_rw = be.alloc(hd * 4, BufferUsage::Activations).unwrap();
    let mb_p = be.alloc(4, BufferUsage::Activations).unwrap();
    let mb_q = be.alloc(nh * hd * 4, BufferUsage::Activations).unwrap();
    let mb_k = be
        .alloc(cap_rows * row_elems * 2, BufferUsage::Activations)
        .unwrap();
    let mb_v = be
        .alloc(cap_rows * row_elems * 2, BufferUsage::Activations)
        .unwrap();
    let mb_out = be.alloc(nh * hd * 4, BufferUsage::Activations).unwrap();
    be.upload(mb_rx.as_ref(), &f32_bytes(&rope_x)).unwrap();
    be.upload(mb_rw.as_ref(), &f32_bytes(&rope_w)).unwrap();
    be.upload(mb_p.as_ref(), &i32_bytes(&[pos as i32])).unwrap();
    be.upload(mb_v.as_ref(), &f16_bytes(&v_finite)).unwrap();

    let mut binds = Bindings::new();
    binds.bind(rx, mb_rx.as_ref());
    binds.bind(rw, mb_rw.as_ref());
    binds.bind(positions, mb_p.as_ref());
    binds.bind(qt, mb_q.as_ref());
    binds.bind(kc, mb_k.as_ref());
    binds.bind(vc, mb_v.as_ref());
    binds.bind(dst, mb_out.as_ref());

    let plan = be.compile(&g).unwrap();
    be.observe_dispatches(true);
    for (idx, (what, q, k)) in [
        ("dyn nan q", &q_nan, &k_finite),
        ("dyn nan first live block k", &q_finite, &k_first_blk_nan),
    ]
    .into_iter()
    .enumerate()
    {
        be.upload(mb_q.as_ref(), &f32_bytes(q)).unwrap();
        be.upload(mb_k.as_ref(), &f16_bytes(k)).unwrap();
        be.execute(plan.as_ref(), &binds).unwrap();
        be.sync().unwrap();
        if idx == 0 {
            be.assert_kernel_dispatched(dyn_kern);
            be.assert_kernel_dispatched(reduce_kern);
        } else {
            be.assert_kernel_replayed(dyn_kern);
            be.assert_kernel_replayed(reduce_kern);
        }
        let mut bytes = vec![0u8; nh * hd * 4];
        be.download(mb_out.as_ref(), &mut bytes).unwrap();
        let got = bytemuck::cast_slice::<u8, f32>(&bytes);
        if let Some(pos_fin) = got.iter().position(|x| x.is_finite()) {
            let finite_count = got.iter().filter(|x| x.is_finite()).count();
            failures.push(format!(
                "{what}: {finite_count}/{} finite (first at {pos_fin}: {})",
                got.len(),
                got[pos_fin]
            ));
        }
    }
    be.observe_dispatches(false);
    assert!(
        failures.is_empty(),
        "live NaN not propagated in {} subcase(s):\n{}",
        failures.len(),
        failures.join("\n")
    );
}
