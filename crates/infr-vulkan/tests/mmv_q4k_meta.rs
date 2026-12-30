#![cfg(not(target_os = "macos"))]
//! Exact scalar/packed Q4_K and Q5_K metadata parity, including two-output, OUTS4 tails, all row
//! caps (`_m4`, `_m16`), fused residuals, and `FUSE_QUANT` builds.
//! Run headlessly with INFR_DEV=VulkanN; GPU workloads must run serially. The bandwidth bench
//! times only under `INFR_MEASURE=1`.
use infr_core::DType;
use infr_core::backend::{Backend, Buffer, BufferUsage};
use infr_vulkan::{Recorder, VulkanBackend};
use std::collections::BTreeSet;

#[expect(
    dead_code,
    reason = "this program uses part of the shared bench support"
)]
mod bench_support;

fn weights(dtype: DType, in_f: usize, out_f: usize, base: usize, seed: u32) -> Vec<u8> {
    let bpb = match dtype {
        DType::Q4K => 144usize,
        DType::Q5K => 176usize,
        other => panic!("unsupported dtype {other:?}"),
    };
    let mut bytes: Vec<u8> = (0..(base + in_f * out_f) / 256 * bpb)
        .map(|i| ((i as u32).wrapping_mul(2654435761).wrapping_add(seed) >> 24) as u8)
        .collect();
    let scales = [0.0, -0.0, 0.000001, -0.000001, 0.004, -0.007, 0.25, 0.75];
    for (i, block) in bytes.chunks_exact_mut(bpb).enumerate() {
        block[0..2].copy_from_slice(&half::f16::from_f32(scales[i % scales.len()]).to_le_bytes());
        block[2..4]
            .copy_from_slice(&half::f16::from_f32(scales[(i + 3) % scales.len()]).to_le_bytes());
        // Exercise all bit positions of the six-bit scale/min fields, not just small scales.
        if i % 5 == 0 {
            block[4..16].fill(0xff);
        } else if i % 5 == 1 {
            block[4..16].fill(0);
        }
    }
    bytes
}

fn upload(be: &VulkanBackend, bytes: &[u8], usage: BufferUsage) -> Box<dyn Buffer> {
    let buf = be.alloc(bytes.len(), usage).unwrap();
    be.upload(buf.as_ref(), bytes).unwrap();
    buf
}

struct Inputs {
    qa: Box<dyn Buffer>,
    dact: Box<dyn Buffer>,
    sact: Box<dyn Buffer>,
    residual: Box<dyn Buffer>,
    y: Box<dyn Buffer>,
}

impl Inputs {
    fn new(be: &VulkanBackend, rows: usize, in_f: usize, out_f: usize) -> Self {
        // Identical prequantized operands isolate weight unpacking from the quantizer.
        let qa: Vec<i8> = (0..rows * in_f)
            .map(|i| ((i * 37 % 255) as i32 - 127) as i8)
            .collect();
        let dact: Vec<half::f16> = (0..rows * in_f / 32)
            .map(|i| half::f16::from_f32(0.003 + (i % 11) as f32 * 0.001))
            .collect();
        let sact: Vec<i16> = qa
            .as_chunks::<32>()
            .0
            .iter()
            .map(|q| q.iter().map(|&v| i16::from(v)).sum())
            .collect();
        let dact: Vec<u16> = dact.iter().map(|v| v.to_bits()).collect();
        let residual: Vec<f32> = (0..rows * out_f)
            .map(|i| (i % 23) as f32 * 0.025 - 0.25)
            .collect();
        Self {
            qa: upload(be, bytemuck::cast_slice(&qa), BufferUsage::Activations),
            dact: upload(be, bytemuck::cast_slice(&dact), BufferUsage::Activations),
            sact: upload(be, bytemuck::cast_slice(&sact), BufferUsage::Activations),
            residual: upload(
                be,
                bytemuck::cast_slice(&residual),
                BufferUsage::Activations,
            ),
            y: be
                .alloc(
                    rows * out_f * std::mem::size_of::<f32>(),
                    BufferUsage::Activations,
                )
                .unwrap(),
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per input the case varies"
    )]
    fn record(
        &self,
        rec: &Recorder,
        dtype: DType,
        w: &dyn Buffer,
        base: usize,
        rows: usize,
        in_f: usize,
        out_f: usize,
        res: bool,
    ) {
        rec.linear_mmv_mrow(
            dtype,
            w,
            base,
            self.qa.as_ref(),
            self.dact.as_ref(),
            self.sact.as_ref(),
            res.then_some(self.residual.as_ref()),
            self.y.as_ref(),
            rows,
            in_f,
            out_f,
        );
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per input the case varies"
    )]
    fn run(
        &self,
        be: &VulkanBackend,
        dtype: DType,
        w: &dyn Buffer,
        base: usize,
        rows: usize,
        in_f: usize,
        out_f: usize,
        res: bool,
    ) -> Vec<u32> {
        let rec = be.recorder().unwrap();
        self.record(&rec, dtype, w, base, rows, in_f, out_f, res);
        rec.finish().unwrap();
        let mut bits = vec![0u32; rows * out_f];
        be.download(self.y.as_ref(), bytemuck::cast_slice_mut(&mut bits))
            .unwrap();
        assert!(bits.iter().all(|&b| f32::from_bits(b).is_finite()));
        bits
    }
}

/// The kernel [`Recorder::linear_mmv_mrow`] must pick, restated from the naming scheme instead of
/// read out of the selector: rows past 8 have no four-outputs build (`_m16`), `_m4` is the rows<=4
/// specialization, `_res` the fused residual, and `_packed_meta` is built for every Q4_K and Q5_K
/// layout when the knob is on. `o4` is the layout this run is expected to take (the fixtures pick
/// widths where every device class agrees), not a lane heuristic restated here.
fn expected_kernel(
    dtype: DType,
    rows: usize,
    res: bool,
    m4: bool,
    o4: bool,
    packed: bool,
) -> String {
    let fmt = match dtype {
        DType::Q4K => "q4k",
        DType::Q5K => "q5k",
        other => panic!("unsupported dtype {other:?}"),
    };
    let mut name = format!("native_mmv_mrow_{fmt}");
    if rows > 8 {
        name.push_str("_m16");
        if res {
            name.push_str("_res");
        }
        if packed {
            name.push_str("_packed_meta");
        }
        return name;
    }
    if o4 {
        name.push_str("_o4");
    }
    if rows <= 4 && m4 {
        name.push_str("_m4");
    }
    if res {
        name.push_str("_res");
    }
    if packed {
        name.push_str("_packed_meta");
    }
    name
}

/// The kernel a run added, which is the only evidence about that run's selection:
/// [`VulkanBackend::built_kernel_names`] accumulates over the backend's life, so a name an earlier
/// case built would let a silent fallback here pass.
fn check_selection(
    be: &VulkanBackend,
    before: &[&'static str],
    seen: &mut BTreeSet<String>,
    expected: String,
    ctx: &str,
) {
    let had: BTreeSet<&str> = before.iter().copied().collect();
    let added: Vec<&str> = be
        .built_kernel_names()
        .into_iter()
        .filter(|n| !had.contains(n))
        .collect();
    assert!(
        added.is_empty() || added == [expected.as_str()],
        "{ctx}: the run added {added:?}, expected only {expected}"
    );
    // The variant has to appear the first time a case needs it; afterwards a run that adds nothing
    // is the expected reuse.
    if seen.insert(expected.clone()) {
        assert!(
            added.contains(&expected.as_str()),
            "{ctx}: the first case needing {expected} did not build it (added {added:?})"
        );
    }
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn packed_metadata_matches_scalar_exact() {
    // `wide` takes the four-outputs layout at every width (`mmv_mrow.o4_all_widths`, an
    // integrated GPU's default), so the packed build also runs at the widths of 2048 and over that
    // an integrated GPU reaches by default, on either device class.
    for dtype in [DType::Q4K, DType::Q5K] {
        let fmt = if dtype == DType::Q4K { "q4k" } else { "q5k" };
        for (m4, o4, wide) in [
            (true, true, false),
            (false, true, false),
            (true, true, true),
            (false, true, true),
            (true, false, false),
            (false, false, false),
        ] {
            let configure = |vk: &mut infr_core::config::VulkanCfg, packed: bool| {
                vk.tune.pin("mmv_mrow.q4k_packed_meta", &packed.to_string());
                // One row on the build several rows take, whatever a device's rows say: the one-row
                // builds are `int8_mmv`'s and `mmv_row1_bit_identical`'s.
                vk.tune.pin("mmv_mrow.m1_decode", "false");
                vk.tune.pin("mmv_mrow.m4", &m4.to_string());
                if wide {
                    vk.tune.pin("mmv_mrow.o4_all_widths", "true");
                } else if !o4 {
                    vk.tune.pin("mmv_mrow.o4_all_widths", "false");
                    vk.tune.pin("mmv_mrow.o4_max_in_f", "0");
                }
            };
            let old = bench_support::backend_with(|vk| configure(vk, false));
            let new = bench_support::backend_with(|vk| configure(vk, true));
            let (mut seen_old, mut seen_new) = (BTreeSet::new(), BTreeSet::new());
            // Nonzero element offsets retain the 256-element super-block alignment. The two-output
            // leg covers every K width, including ones whose `nsub = in_f/32` is not a multiple of
            // 64. The plain four-outputs leg stays under 2048 wide, where both device classes take
            // OUTS4; the wide leg sets `o4_all_widths`, so it takes OUTS4 at 2048 and over on
            // either. Either way the expectation below holds on both device classes.
            let shapes: &[(usize, usize, usize)] = if wide {
                &[
                    (2048, 3, 256),
                    (2560, 5, 768),
                    (2816, 66, 256),
                    (6144, 3, 0),
                    (11008, 5, 768),
                ]
            } else if o4 {
                &[(256, 1, 0), (1536, 3, 256), (1024, 5, 512)]
            } else {
                &[
                    (256, 1, 0),
                    (1536, 3, 256),
                    (2560, 5, 768),
                    (2816, 66, 256),
                    (11008, 5, 768),
                    (2048, 3, 256),
                    (6144, 3, 0),
                ]
            };
            for &(in_f, out_f, base) in shapes {
                let bytes = weights(dtype, in_f, out_f, base, 17);
                let w_old = upload(&old, &bytes, BufferUsage::Weights);
                let w_new = upload(&new, &bytes, BufferUsage::Weights);
                let mut decode = None;
                for rows in [1, 2, 3, 4, 5, 8, 9, 16] {
                    let x_old = Inputs::new(&old, rows, in_f, out_f);
                    let x_new = Inputs::new(&new, rows, in_f, out_f);
                    for res in [false, true] {
                        let before = (old.built_kernel_names(), new.built_kernel_names());
                        let want =
                            x_old.run(&old, dtype, w_old.as_ref(), base, rows, in_f, out_f, res);
                        let got =
                            x_new.run(&new, dtype, w_new.as_ref(), base, rows, in_f, out_f, res);
                        assert_eq!(
                            got, want,
                            "{dtype:?} k={in_f} n={out_f} base={base} rows={rows} res={res} \
                             m4={m4} o4={o4}"
                        );
                        // Bit parity alone is vacuous if both configurations select scalar kernels.
                        let ctx =
                            format!("{dtype:?} rows={rows} res={res} m4={m4} o4={o4} packed=false");
                        check_selection(
                            &old,
                            &before.0,
                            &mut seen_old,
                            expected_kernel(dtype, rows, res, m4, o4, false),
                            &ctx,
                        );
                        let ctx =
                            format!("{dtype:?} rows={rows} res={res} m4={m4} o4={o4} packed=true");
                        check_selection(
                            &new,
                            &before.1,
                            &mut seen_new,
                            expected_kernel(dtype, rows, res, m4, o4, true),
                            &ctx,
                        );
                        // rows>8 uses the two-output m16 reduction; the decode/verify bit-identity
                        // invariant applies within the same output layout (rows <= 8).
                        if !res && rows <= 8 {
                            if let Some(ref row0) = decode {
                                assert_eq!(&got[..out_f], row0);
                            } else {
                                decode = Some(got[..out_f].to_vec());
                            }
                        }
                    }
                }
            }
            assert!(
                !old.built_kernel_names()
                    .iter()
                    .any(|n| n.ends_with("_packed_meta"))
            );
            let m16_name = format!("native_mmv_mrow_{fmt}_m16_packed_meta");
            assert!(
                new.built_kernel_names().contains(&m16_name.as_str()),
                "missing {m16_name}"
            );
            let expected_suffixes: &[&str] = if o4 {
                &[
                    "_o4_packed_meta",
                    "_o4_m4_packed_meta",
                    "_o4_m4_res_packed_meta",
                ]
            } else {
                &["_packed_meta", "_m4_packed_meta", "_m4_res_packed_meta"]
            };
            for suf in expected_suffixes {
                if m4 || !suf.contains("_m4") {
                    let name = format!("native_mmv_mrow_{fmt}{suf}");
                    assert!(
                        new.built_kernel_names().contains(&name.as_str()),
                        "missing {name}"
                    );
                }
            }
        }
    }
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn packed_metadata_fuseq_matches_scalar_exact() {
    for o4 in [false, true] {
        let configure = |vk: &mut infr_core::config::VulkanCfg, packed: bool| {
            vk.tune.pin("mmv_mrow.q4k_packed_meta", &packed.to_string());
            vk.tune.pin("mmv_mrow.o4_all_widths", &o4.to_string());
            if !o4 {
                vk.tune.pin("mmv_mrow.o4_max_in_f", "0");
            }
        };
        let old = bench_support::backend_with(|vk| configure(vk, false));
        let new = bench_support::backend_with(|vk| configure(vk, true));
        let (mut seen_old, mut seen_new) = (BTreeSet::new(), BTreeSet::new());
        for &(in_f, out_f, base) in &[(256usize, 1usize, 0usize), (1536, 3, 256), (2560, 5, 768)] {
            let bytes = weights(DType::Q4K, in_f, out_f, base, 29);
            let w_old = upload(&old, &bytes, BufferUsage::Weights);
            let w_new = upload(&new, &bytes, BufferUsage::Weights);
            for rows in [1usize, 2, 4] {
                let x_vals: Vec<f32> = (0..rows * in_f)
                    .map(|i| ((i * 29 % 199) as f32 - 99.0) * 0.013)
                    .collect();
                let res_vals: Vec<f32> =
                    (0..out_f).map(|i| (i % 23) as f32 * 0.025 - 0.25).collect();
                let x_old = upload(
                    &old,
                    bytemuck::cast_slice(&x_vals),
                    BufferUsage::Activations,
                );
                let x_new = upload(
                    &new,
                    bytemuck::cast_slice(&x_vals),
                    BufferUsage::Activations,
                );
                let r_old = upload(
                    &old,
                    bytemuck::cast_slice(&res_vals),
                    BufferUsage::Activations,
                );
                let r_new = upload(
                    &new,
                    bytemuck::cast_slice(&res_vals),
                    BufferUsage::Activations,
                );
                let y_old = old
                    .alloc(
                        rows * out_f * std::mem::size_of::<f32>(),
                        BufferUsage::Activations,
                    )
                    .unwrap();
                let y_new = new
                    .alloc(
                        rows * out_f * std::mem::size_of::<f32>(),
                        BufferUsage::Activations,
                    )
                    .unwrap();
                for res in [false, true] {
                    if res && rows != 1 {
                        continue;
                    }
                    let before = (old.built_kernel_names(), new.built_kernel_names());
                    let run_one = |be: &VulkanBackend,
                                   w: &dyn Buffer,
                                   x: &dyn Buffer,
                                   r: &dyn Buffer,
                                   y: &dyn Buffer| {
                        let rec = be.recorder().unwrap();
                        rec.linear_mmv_mrow_fuseq(
                            DType::Q4K,
                            w,
                            base,
                            x,
                            res.then_some(r),
                            y,
                            rows,
                            in_f,
                            out_f,
                        );
                        rec.finish().unwrap();
                        let mut bits = vec![0u32; rows * out_f];
                        be.download(y, bytemuck::cast_slice_mut(&mut bits)).unwrap();
                        assert!(bits.iter().all(|&b| f32::from_bits(b).is_finite()));
                        bits
                    };
                    let want = run_one(
                        &old,
                        w_old.as_ref(),
                        x_old.as_ref(),
                        r_old.as_ref(),
                        y_old.as_ref(),
                    );
                    let got = run_one(
                        &new,
                        w_new.as_ref(),
                        x_new.as_ref(),
                        r_new.as_ref(),
                        y_new.as_ref(),
                    );
                    assert_eq!(
                        got, want,
                        "Q4K fuseq k={in_f} n={out_f} base={base} rows={rows} res={res} o4={o4}"
                    );
                    let expected = |packed: bool| {
                        let mut s = String::from("native_mmv_mrow_q4k");
                        if o4 {
                            s.push_str("_o4");
                        }
                        s.push_str("_m4");
                        if res {
                            s.push_str("_res");
                        }
                        s.push_str("_fuseq");
                        if packed {
                            s.push_str("_packed_meta");
                        }
                        s
                    };
                    let ctx = format!("fuseq rows={rows} res={res} o4={o4} packed=false");
                    check_selection(&old, &before.0, &mut seen_old, expected(false), &ctx);
                    let ctx = format!("fuseq rows={rows} res={res} o4={o4} packed=true");
                    check_selection(&new, &before.1, &mut seen_new, expected(true), &ctx);
                }
            }
        }
        assert!(
            !old.built_kernel_names()
                .iter()
                .any(|n| n.ends_with("_packed_meta"))
        );
        let expected_names: &[&str] = if o4 {
            &[
                "native_mmv_mrow_q4k_o4_m4_fuseq_packed_meta",
                "native_mmv_mrow_q4k_o4_m4_res_fuseq_packed_meta",
            ]
        } else {
            &[
                "native_mmv_mrow_q4k_m4_fuseq_packed_meta",
                "native_mmv_mrow_q4k_m4_res_fuseq_packed_meta",
            ]
        };
        for name in expected_names {
            assert!(new.built_kernel_names().contains(name), "missing {name}");
        }
    }
}

#[test]
#[ignore = "requires a Vulkan GPU (bounded serial perf micro-bench)"]
fn packed_metadata_bw() {
    if infr_testkit::measurement_only() {
        return;
    }
    use std::cell::Cell;
    let old = bench_support::backend_with(|vk| {
        vk.tune.pin("mmv_mrow.q4k_packed_meta", "false");
    });
    let new = bench_support::backend_with(|vk| {
        vk.tune.pin("mmv_mrow.q4k_packed_meta", "true");
    });
    let shapes = if old.capabilities().integrated {
        vec![(1536, 1024), (1024, 2048)]
    } else {
        vec![(1536, 2048), (1024, 8192), (1536, 1024)]
    };
    for (in_f, out_f) in shapes {
        let banks = if old.capabilities().integrated { 1 } else { 4 };
        let wbytes = in_f * out_f / 256 * 144;
        let source: Vec<_> = (0..banks)
            .map(|i| weights(DType::Q4K, in_f, out_f, 0, i as u32 * 123))
            .collect();
        let w_old: Vec<_> = source
            .iter()
            .map(|b| upload(&old, b, BufferUsage::Weights))
            .collect();
        let w_new: Vec<_> = source
            .iter()
            .map(|b| upload(&new, b, BufferUsage::Weights))
            .collect();
        let x_old = Inputs::new(&old, 1, in_f, out_f);
        let x_new = Inputs::new(&new, 1, in_f, out_f);
        // Interleave old/new/new/old in one process. Four discrete-device banks reduce L2
        // reuse but do not guarantee a cold cache; times include recording/submit/wait.
        for (label, be, w, x) in [
            ("scalar", &old, &w_old, &x_old),
            ("packed", &new, &w_new, &x_new),
            ("packed", &new, &w_new, &x_new),
            ("scalar", &old, &w_old, &x_old),
        ] {
            let next = Cell::new(0usize);
            let timing = bench_support::time(be, label, 64, |rec| {
                let i = next.get();
                next.set(i + 1);
                x.record(
                    rec,
                    DType::Q4K,
                    w[i % banks].as_ref(),
                    0,
                    1,
                    in_f,
                    out_f,
                    false,
                );
            });
            let us = timing
                .expect("bounded submission")
                .mean_us()
                .expect("complete bounded samples");
            println!(
                "Q4K {in_f}x{out_f} {label}: {us:.2} us/op, {:.1} effective weight GB/s \
                 (prequantized, banks={banks})",
                wbytes as f64 / us / 1000.0
            );
        }
    }
}
