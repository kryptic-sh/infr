use super::*;
use infr_core::backend::{Buffer, BufferUsage};

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}
fn softplus(x: f32) -> f32 {
    x.max(0.0) + (-x.abs()).exp().ln_1p()
}
fn det(n: usize, seed: f32) -> Vec<f32> {
    (0..n).map(|i| (i as f32 * 0.137 + seed).sin()).collect()
}
fn dev(be: &VulkanBackend, data: &[f32]) -> Box<dyn Buffer> {
    let b = be
        .alloc((data.len() * 4).max(4), BufferUsage::Activations)
        .unwrap();
    be.upload(b.as_ref(), bytemuck::cast_slice(data)).unwrap();
    b
}
fn read(be: &VulkanBackend, buf: &dyn Buffer, n: usize) -> Vec<f32> {
    let mut bytes = vec![0u8; n * 4];
    be.download(buf, &mut bytes).unwrap();
    bytemuck::cast_slice(&bytes).to_vec()
}
fn maxerr(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, infr_testkit::nan_max)
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn softcap_matches_cpu() {
    let Some(be) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
        return;
    };
    let (n, cap) = (100usize, 30.0f32);
    let x = det(n, 0.5);
    let out_cpu: Vec<f32> = x.iter().map(|&v| cap * (v / cap).tanh()).collect();
    let xb = dev(&be, &x);
    let ob = be.alloc(n * 4, BufferUsage::Activations).unwrap();
    let rec = be.recorder().unwrap();
    rec.softcap(xb.as_ref(), ob.as_ref(), cap, n);
    rec.finish().unwrap();
    let out_gpu = read(&be, ob.as_ref(), n);
    let e = maxerr(&out_cpu, &out_gpu);
    assert!(e < 1e-4, "softcap err {e}");
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn deltanet_matches_cpu() {
    let Some(be) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
        return;
    };
    let (nv, nk, kd, vd) = (4usize, 2usize, 8usize, 8usize);
    let eps = 1e-6f32;
    let q = det(nk * kd, 0.1);
    let k = det(nk * kd, 0.7);
    let v = det(nv * vd, 1.3);
    let blog = det(nv, 2.0);
    let alpha = det(nv, 0.5);
    let acoef: Vec<f32> = (0..nv).map(|i| -(0.2 + 0.1 * i as f32)).collect();
    let dtbias = det(nv, -0.3);
    let state0 = det(nv * kd * vd, 0.05);

    // CPU reference (mirrors shaders/deltanet.comp + the qwen35 CPU mixer).
    let qscale = 1.0 / (kd as f32).sqrt();
    let mut s = state0.clone();
    let mut out_cpu = vec![0f32; nv * vd];
    for h in 0..nv {
        let khid = h % nk;
        let mut qh = q[khid * kd..khid * kd + kd].to_vec();
        let mut kh = k[khid * kd..khid * kd + kd].to_vec();
        let qn = (qh.iter().map(|x| x * x).sum::<f32>() + eps).sqrt();
        let kn = (kh.iter().map(|x| x * x).sum::<f32>() + eps).sqrt();
        for x in qh.iter_mut() {
            *x = *x / qn * qscale;
        }
        for x in kh.iter_mut() {
            *x /= kn;
        }
        let beta = sigmoid(blog[h]);
        let decay = (acoef[h] * softplus(alpha[h] + dtbias[h])).exp();
        let sb = h * kd * vd;
        for d in 0..vd {
            let mut kvv = 0.0;
            for kk in 0..kd {
                let sv = s[sb + kk * vd + d] * decay;
                s[sb + kk * vd + d] = sv;
                kvv += kh[kk] * sv;
            }
            let delta = (v[h * vd + d] - kvv) * beta;
            let mut o = 0.0;
            for kk in 0..kd {
                let sv = s[sb + kk * vd + d] + kh[kk] * delta;
                s[sb + kk * vd + d] = sv;
                o += qh[kk] * sv;
            }
            out_cpu[h * vd + d] = o;
        }
    }

    let (qb, kb, vb) = (dev(&be, &q), dev(&be, &k), dev(&be, &v));
    let (bb, ab) = (dev(&be, &blog), dev(&be, &alpha));
    let (acb, dtb) = (dev(&be, &acoef), dev(&be, &dtbias));
    let sbuf = dev(&be, &state0);
    let ob = be.alloc(nv * vd * 4, BufferUsage::Activations).unwrap();
    let rec = be.recorder().unwrap();
    rec.deltanet(
        qb.as_ref(),
        kb.as_ref(),
        vb.as_ref(),
        bb.as_ref(),
        ab.as_ref(),
        acb.as_ref(),
        dtb.as_ref(),
        sbuf.as_ref(),
        ob.as_ref(),
        1, // rows: single-token decode
        nv,
        nk,
        kd,
        vd,
        eps,
        false,
    );
    rec.finish().unwrap();
    let out_gpu = read(&be, ob.as_ref(), nv * vd);
    let s_gpu = read(&be, sbuf.as_ref(), nv * kd * vd);
    assert!(
        maxerr(&out_cpu, &out_gpu) < 1e-4,
        "deltanet out err {}",
        maxerr(&out_cpu, &out_gpu)
    );
    assert!(
        maxerr(&s, &s_gpu) < 1e-4,
        "deltanet state err {}",
        maxerr(&s, &s_gpu)
    );
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn deltanet_decode_matches_cpu_and_deltanet() {
    let Some(be) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
        return;
    };
    if !be.kernel_limits().admits(
        crate::kernels::deltanet_decode_spv(),
        crate::spec::Shape::Pinned(32),
        be.shared.wave64,
    ) {
        return;
    }
    let (nv, nk, kd, vd) = (4usize, 2usize, 128usize, 128usize);
    let eps = 1e-6f32;
    let q = det(nk * kd, 0.1);
    let k = det(nk * kd, 0.7);
    let v = det(nv * vd, 1.3);
    let blog = det(nv, 2.0);
    let alpha = det(nv, 0.5);
    let acoef: Vec<f32> = (0..nv).map(|i| -(0.2 + 0.1 * i as f32)).collect();
    let dtbias = det(nv, -0.3);
    let state0 = det(nv * kd * vd, 0.05);

    // CPU reference (mirrors shaders/deltanet.comp + shaders/deltanet_decode.comp).
    let qscale = 1.0 / (kd as f32).sqrt();
    let mut s_cpu = state0.clone();
    let mut out_cpu = vec![0f32; nv * vd];
    for h in 0..nv {
        let khid = h % nk;
        let mut qh = q[khid * kd..khid * kd + kd].to_vec();
        let mut kh = k[khid * kd..khid * kd + kd].to_vec();
        let qn = (qh.iter().map(|x| x * x).sum::<f32>() + eps).sqrt();
        let kn = (kh.iter().map(|x| x * x).sum::<f32>() + eps).sqrt();
        for x in qh.iter_mut() {
            *x = *x / qn * qscale;
        }
        for x in kh.iter_mut() {
            *x /= kn;
        }
        let beta = sigmoid(blog[h]);
        let decay = (acoef[h] * softplus(alpha[h] + dtbias[h])).exp();
        let sb = h * kd * vd;
        for d in 0..vd {
            let mut kvv = 0.0;
            for kk in 0..kd {
                let sv = s_cpu[sb + kk * vd + d] * decay;
                s_cpu[sb + kk * vd + d] = sv;
                kvv += kh[kk] * sv;
            }
            let delta = (v[h * vd + d] - kvv) * beta;
            let mut o = 0.0;
            for kk in 0..kd {
                let sv = s_cpu[sb + kk * vd + d] + kh[kk] * delta;
                s_cpu[sb + kk * vd + d] = sv;
                o += qh[kk] * sv;
            }
            out_cpu[h * vd + d] = o;
        }
    }

    let (qb, kb, vb) = (dev(&be, &q), dev(&be, &k), dev(&be, &v));
    let (bb, ab) = (dev(&be, &blog), dev(&be, &alpha));
    let (acb, dtb) = (dev(&be, &acoef), dev(&be, &dtbias));

    // 1. Baseline deltanet.comp
    let s_base = dev(&be, &state0);
    let o_base = be.alloc(nv * vd * 4, BufferUsage::Activations).unwrap();
    let rec = be.recorder().unwrap();
    rec.deltanet(
        qb.as_ref(),
        kb.as_ref(),
        vb.as_ref(),
        bb.as_ref(),
        ab.as_ref(),
        acb.as_ref(),
        dtb.as_ref(),
        s_base.as_ref(),
        o_base.as_ref(),
        1,
        nv,
        nk,
        kd,
        vd,
        eps,
        false,
    );
    rec.finish().unwrap();
    let out_base = read(&be, o_base.as_ref(), nv * vd);
    let state_base = read(&be, s_base.as_ref(), nv * kd * vd);

    // 2. Contiguous 0-LDS deltanet_decode.comp
    let s_dec = dev(&be, &state0);
    let o_dec = be.alloc(nv * vd * 4, BufferUsage::Activations).unwrap();
    let rec = be.recorder().unwrap();
    rec.deltanet_decode(
        qb.as_ref(),
        kb.as_ref(),
        vb.as_ref(),
        bb.as_ref(),
        ab.as_ref(),
        acb.as_ref(),
        dtb.as_ref(),
        s_dec.as_ref(),
        o_dec.as_ref(),
        nv,
        nk,
        kd,
        vd,
        eps,
        false,
    );
    rec.finish().unwrap();
    let out_dec = read(&be, o_dec.as_ref(), nv * vd);
    let state_dec = read(&be, s_dec.as_ref(), nv * kd * vd);

    // 3. Strided 0-LDS deltanet_decode_strided.comp (packed [q | k | v])
    let mut packed = Vec::with_capacity(2 * nk * kd + nv * vd);
    packed.extend_from_slice(&q);
    packed.extend_from_slice(&k);
    packed.extend_from_slice(&v);
    let qkvb = dev(&be, &packed);
    let s_str = dev(&be, &state0);
    let o_str = be.alloc(nv * vd * 4, BufferUsage::Activations).unwrap();
    let rec = be.recorder().unwrap();
    rec.deltanet_decode_strided(
        qkvb.as_ref(),
        qkvb.as_ref(),
        qkvb.as_ref(),
        bb.as_ref(),
        ab.as_ref(),
        acb.as_ref(),
        dtb.as_ref(),
        s_str.as_ref(),
        o_str.as_ref(),
        nv,
        nk,
        kd,
        vd,
        eps,
        false,
    );
    rec.finish().unwrap();
    let out_str = read(&be, o_str.as_ref(), nv * vd);
    let state_str = read(&be, s_str.as_ref(), nv * kd * vd);

    assert!(
        maxerr(&out_cpu, &out_dec) < 1e-4,
        "deltanet_decode out vs cpu err {}",
        maxerr(&out_cpu, &out_dec)
    );
    assert!(
        maxerr(&s_cpu, &state_dec) < 1e-4,
        "deltanet_decode state vs cpu err {}",
        maxerr(&s_cpu, &state_dec)
    );
    assert!(
        maxerr(&out_base, &out_dec) < 1e-4,
        "deltanet_decode out vs deltanet err {}",
        maxerr(&out_base, &out_dec)
    );
    assert!(
        maxerr(&state_base, &state_dec) < 1e-4,
        "deltanet_decode state vs deltanet err {}",
        maxerr(&state_base, &state_dec)
    );
    assert!(
        maxerr(&out_cpu, &out_str) < 1e-4,
        "deltanet_decode_strided out vs cpu err {}",
        maxerr(&out_cpu, &out_str)
    );
    assert!(
        maxerr(&s_cpu, &state_str) < 1e-4,
        "deltanet_decode_strided state vs cpu err {}",
        maxerr(&s_cpu, &state_str)
    );
    assert_eq!(
        out_dec, out_str,
        "deltanet_decode_strided out differed from contiguous deltanet_decode"
    );
    assert_eq!(
        state_dec, state_str,
        "deltanet_decode_strided state differed from contiguous deltanet_decode"
    );
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn deltanet_grouped_heads_matches_cpu_and_differs_from_tiled() {
    let Some(be) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
        return;
    };
    if !be.kernel_limits().admits(
        crate::kernels::deltanet_decode_grouped_spv(),
        crate::spec::Shape::Pinned(32),
        be.shared.wave64,
    ) {
        return;
    }
    // Non-power-of-two ratio nv / nk = 3 so grouped (h / 3) differs from tiled (h % 2) on h = 1..=4.
    let (nv, nk, kd, vd) = (6usize, 2usize, 128usize, 128usize);
    let eps = 1e-6f32;
    let q = det(nk * kd, 0.25);
    let k = det(nk * kd, 0.85);
    let v = det(nv * vd, 1.45);
    let blog = det(nv, 2.1);
    let alpha = det(nv, 0.4);
    let acoef: Vec<f32> = (0..nv).map(|i| -(0.2 + 0.08 * i as f32)).collect();
    let dtbias = det(nv, -0.35);
    let state0 = det(nv * kd * vd, 0.07);

    let qscale = 1.0 / (kd as f32).sqrt();
    let mut s_cpu = state0.clone();
    let mut out_cpu = vec![0f32; nv * vd];
    let group_size = nv / nk;
    for h in 0..nv {
        let khid = h / group_size;
        let mut qh = q[khid * kd..khid * kd + kd].to_vec();
        let mut kh = k[khid * kd..khid * kd + kd].to_vec();
        let qn = (qh.iter().map(|x| x * x).sum::<f32>() + eps).sqrt();
        let kn = (kh.iter().map(|x| x * x).sum::<f32>() + eps).sqrt();
        for x in qh.iter_mut() {
            *x = *x / qn * qscale;
        }
        for x in kh.iter_mut() {
            *x /= kn;
        }
        let beta = sigmoid(blog[h]);
        let decay = (acoef[h] * softplus(alpha[h] + dtbias[h])).exp();
        let sb = h * kd * vd;
        for d in 0..vd {
            let mut kvv = 0.0;
            for kk in 0..kd {
                let sv = s_cpu[sb + kk * vd + d] * decay;
                s_cpu[sb + kk * vd + d] = sv;
                kvv += kh[kk] * sv;
            }
            let delta = (v[h * vd + d] - kvv) * beta;
            let mut o = 0.0;
            for kk in 0..kd {
                let sv = s_cpu[sb + kk * vd + d] + kh[kk] * delta;
                s_cpu[sb + kk * vd + d] = sv;
                o += qh[kk] * sv;
            }
            out_cpu[h * vd + d] = o;
        }
    }

    let (qb, kb, vb) = (dev(&be, &q), dev(&be, &k), dev(&be, &v));
    let (bb, ab) = (dev(&be, &blog), dev(&be, &alpha));
    let (acb, dtb) = (dev(&be, &acoef), dev(&be, &dtbias));
    let mut packed = Vec::with_capacity(2 * nk * kd + nv * vd);
    packed.extend_from_slice(&q);
    packed.extend_from_slice(&k);
    packed.extend_from_slice(&v);
    let qkvb = dev(&be, &packed);

    let run_one = |which: u8, grouped: bool| -> (Vec<f32>, Vec<f32>) {
        let sbuf = dev(&be, &state0);
        let obuf = be.alloc(nv * vd * 4, BufferUsage::Activations).unwrap();
        let rec = be.recorder().unwrap();
        match which {
            0 => rec.deltanet(
                qb.as_ref(),
                kb.as_ref(),
                vb.as_ref(),
                bb.as_ref(),
                ab.as_ref(),
                acb.as_ref(),
                dtb.as_ref(),
                sbuf.as_ref(),
                obuf.as_ref(),
                1,
                nv,
                nk,
                kd,
                vd,
                eps,
                grouped,
            ),
            1 => rec.deltanet_strided(
                qkvb.as_ref(),
                qkvb.as_ref(),
                qkvb.as_ref(),
                bb.as_ref(),
                ab.as_ref(),
                acb.as_ref(),
                dtb.as_ref(),
                sbuf.as_ref(),
                obuf.as_ref(),
                1,
                nv,
                nk,
                kd,
                vd,
                eps,
                2 * nk * kd + nv * vd,
                grouped,
            ),
            2 => rec.deltanet_decode(
                qb.as_ref(),
                kb.as_ref(),
                vb.as_ref(),
                bb.as_ref(),
                ab.as_ref(),
                acb.as_ref(),
                dtb.as_ref(),
                sbuf.as_ref(),
                obuf.as_ref(),
                nv,
                nk,
                kd,
                vd,
                eps,
                grouped,
            ),
            _ => rec.deltanet_decode_strided(
                qkvb.as_ref(),
                qkvb.as_ref(),
                qkvb.as_ref(),
                bb.as_ref(),
                ab.as_ref(),
                acb.as_ref(),
                dtb.as_ref(),
                sbuf.as_ref(),
                obuf.as_ref(),
                nv,
                nk,
                kd,
                vd,
                eps,
                grouped,
            ),
        }
        rec.finish().unwrap();
        (
            read(&be, obuf.as_ref(), nv * vd),
            read(&be, sbuf.as_ref(), nv * kd * vd),
        )
    };

    let (o_base, s_base) = run_one(0, true);
    let (o_str, s_str) = run_one(1, true);
    let (o_dec, s_dec) = run_one(2, true);
    let (o_dec_str, s_dec_str) = run_one(3, true);
    let (o_tiled, _) = run_one(2, false);

    for (label, og, sg) in [
        ("deltanet_grouped", &o_base, &s_base),
        ("deltanet_grouped_strided", &o_str, &s_str),
        ("deltanet_decode_grouped", &o_dec, &s_dec),
        ("deltanet_decode_grouped_strided", &o_dec_str, &s_dec_str),
    ] {
        assert!(
            maxerr(&out_cpu, og) < 1e-4,
            "{label} out err {}",
            maxerr(&out_cpu, og)
        );
        assert!(
            maxerr(&s_cpu, sg) < 1e-4,
            "{label} state err {}",
            maxerr(&s_cpu, sg)
        );
    }
    assert_eq!(o_dec, o_dec_str, "grouped decode strided vs contiguous out");
    assert_eq!(
        s_dec, s_dec_str,
        "grouped decode strided vs contiguous state"
    );
    assert!(
        maxerr(&o_dec, &o_tiled) > 1e-3,
        "grouped and tiled decode produced nearly identical outputs: {}",
        maxerr(&o_dec, &o_tiled)
    );
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn conv1d_silu_matches_cpu() {
    let Some(be) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
        return;
    };
    let (cc, kconv) = (40usize, 4usize);
    let qkv = det(cc, 0.2);
    let w = det(cc * kconv, 1.1);
    let state0 = det((kconv - 1) * cc, 0.3);

    // CPU reference (mirrors shaders/conv1d_silu.comp).
    let mut st = state0.clone();
    let mut out_cpu = vec![0f32; cc];
    let km1 = kconv - 1;
    for ch in 0..cc {
        let mut acc = 0.0;
        for k in 0..km1 {
            acc += st[k * cc + ch] * w[ch * kconv + k];
        }
        acc += qkv[ch] * w[ch * kconv + km1];
        out_cpu[ch] = acc * sigmoid(acc);
        for k in 0..km1 - 1 {
            st[k * cc + ch] = st[(k + 1) * cc + ch];
        }
        st[(km1 - 1) * cc + ch] = qkv[ch];
    }

    let xb = dev(&be, &qkv);
    // `rec.conv1d_silu` resolves the weight's own BDA device address (resident-BDA — see that
    // fn's doc), so `wb` must be a real `BufferUsage::Weights` allocation, not a plain
    // activation buffer (which has no `device_addr()`).
    let wb = be.upload_weight(&w).unwrap();
    let sbuf = dev(&be, &state0);
    let ob = be.alloc(cc * 4, BufferUsage::Activations).unwrap();
    let rec = be.recorder().unwrap();
    rec.conv1d_silu(
        xb.as_ref(),
        wb.as_ref(),
        sbuf.as_ref(),
        ob.as_ref(),
        1, // rows: single-token decode
        cc,
        kconv,
    );
    rec.finish().unwrap();
    let out_gpu = read(&be, ob.as_ref(), cc);
    let s_gpu = read(&be, sbuf.as_ref(), (kconv - 1) * cc);
    assert!(
        maxerr(&out_cpu, &out_gpu) < 1e-5,
        "conv out err {}",
        maxerr(&out_cpu, &out_gpu)
    );
    assert!(
        maxerr(&st, &s_gpu) < 1e-5,
        "conv state err {}",
        maxerr(&st, &s_gpu)
    );
}
