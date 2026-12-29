//! GEMMs: the native and projection GEMMs, split-K, chunked GEMV and tile choice.

use super::*;

/// `splitk_reduce.comp` against a host emulation of its in-order f32 plane sum, bit for bit.
/// The planes mix magnitudes so order matters.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn splitk_reduce_matches_its_host_sum() {
    let (splits, n_elems) = (8usize, 4096usize);
    let be = VulkanBackend::new().unwrap();
    let mut rng = rngr::Lcg32::new(0x9e37_79b9);
    let parts: Vec<f32> = (0..splits * n_elems)
        .map(|i| {
            let v = (rng.next_u32() >> 8) as f32 / (1u32 << 24) as f32 - 0.25;
            if i / n_elems == 0 { v * 1e4 } else { v }
        })
        .collect();
    let want: Vec<f32> = (0..n_elems)
        .map(|i| (0..splits).fold(0f32, |a, s| a + parts[s * n_elems + i]))
        .collect();
    let reversed: Vec<f32> = (0..n_elems)
        .map(|i| {
            (0..splits)
                .rev()
                .fold(0f32, |a, s| a + parts[s * n_elems + i])
        })
        .collect();
    assert!(
        want.iter().zip(&reversed).any(|(a, b)| a != b),
        "the planes do not separate the two orders"
    );
    let pb = be.alloc(parts.len() * 4, BufferUsage::Activations).unwrap();
    be.upload(pb.as_ref(), bytemuck::cast_slice(&parts))
        .unwrap();
    let out = be.alloc(n_elems * 4, BufferUsage::Readback).unwrap();
    let rec = be.recorder().unwrap();
    let k = be.kernel("splitk_reduce", crate::kernels::splitk_reduce_spv(), 2, 12);
    let mut push = [0u8; 12];
    push[0..4].copy_from_slice(&(n_elems as u32).to_ne_bytes());
    push[4..8].copy_from_slice(&(splits as u32).to_ne_bytes());
    push[8..12].copy_from_slice(&(n_elems as u32).to_ne_bytes());
    rec.dispatch_wide(
        k,
        &[Recorder::vkb(pb.as_ref()), Recorder::vkb(out.as_ref())],
        1,
        &push,
        (n_elems as u32).div_ceil(SPLITK_REDUCE_WG as u32),
    );
    rec.finish().unwrap();
    let mut got = vec![0f32; n_elems];
    be.download(out.as_ref(), bytemuck::cast_slice_mut(&mut got))
        .unwrap();
    let differ = got
        .iter()
        .zip(want.iter())
        .filter(|(g, w)| g.to_bits() != w.to_bits())
        .count();
    assert_eq!(
        differ, 0,
        "splitk_reduce: {differ} of {n_elems} differ from its host sum"
    );
}

/// The prefill MMQ / int8-coopmat GEMMs floor K to whole 32-element blocks in the shader, so
/// an off-grid K must be refused at the entry point rather than silently dropping its tail
/// (or, below one block, producing zeros). Each entry is called with an off-grid `k` and must
/// fail the recording with `Recorder::native_k_fits`'s message before anything is dispatched.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn mmq_gemm_entries_reject_off_grid_k() {
    use infr_core::DType;
    let be = be_with(|_| {});
    let buf = || be.alloc(1 << 16, BufferUsage::KvCache).unwrap();
    let (qa, dact, sact, w, c, aux) = (buf(), buf(), buf(), buf(), buf(), buf());
    let (qa, dact, sact, w, c, aux) = (
        qa.as_ref(),
        dact.as_ref(),
        sact.as_ref(),
        w.as_ref(),
        c.as_ref(),
        aux.as_ref(),
    );
    let addr = w.device_addr().unwrap();
    let (m, k, n) = (1, 16usize, 64);
    assert!(
        !k.is_multiple_of(32),
        "k must be off the 32-element block grid"
    );
    let rec = be.recorder().unwrap();
    type Call<'a> = Box<dyn Fn() + 'a>;
    let entries: Vec<(&str, Call)> = vec![
        (
            "matmul_mmq_q4k",
            Box::new(|| {
                rec.matmul_mmq_q4k(qa, dact, sact, w, 0, c, m, k, n);
                raise_recording_error(&rec);
            }),
        ),
        (
            "matmul_mmq_q6k",
            Box::new(|| {
                rec.matmul_mmq_q6k(qa, dact, w, 0, c, m, k, n);
                raise_recording_error(&rec);
            }),
        ),
        (
            "matmul_mmq_at",
            Box::new(|| {
                rec.matmul_mmq_at(DType::Q8_0, qa, dact, sact, addr, 0, c, m, k, n);
                raise_recording_error(&rec);
            }),
        ),
        (
            "matmul_i8cm_q8_0",
            Box::new(|| {
                rec.matmul_i8cm_q8_0(qa, dact, w, 0, c, m, k, n);
                raise_recording_error(&rec);
            }),
        ),
        (
            "matmul_i8cm_q8_0_at",
            Box::new(|| {
                rec.matmul_i8cm_q8_0_at(qa, dact, addr, 0, c, m, k, n);
                raise_recording_error(&rec);
            }),
        ),
        (
            "matmul_i8cm_q8_0_rowscale",
            Box::new(|| {
                rec.matmul_i8cm_q8_0_rowscale(qa, dact, w, 0, c, m, k, n);
                raise_recording_error(&rec);
            }),
        ),
        (
            "matmul_mmq_experts",
            Box::new(|| {
                rec.matmul_mmq_experts(
                    DType::Q8_0,
                    "test",
                    qa,
                    dact,
                    None,
                    w,
                    0,
                    k * n,
                    aux,
                    aux,
                    c,
                    m,
                    k,
                    n,
                    1,
                    1,
                );
                raise_recording_error(&rec);
            }),
        ),
        (
            "matmul_mmq_experts_paged",
            Box::new(|| {
                rec.matmul_mmq_experts_paged(
                    DType::Q8_0,
                    "test",
                    qa,
                    dact,
                    None,
                    addr,
                    1 << 12,
                    aux,
                    0,
                    aux,
                    aux,
                    c,
                    m,
                    k,
                    n,
                    1,
                    1,
                );
                raise_recording_error(&rec);
            }),
        ),
    ];
    for (name, call) in &entries {
        let err = std::panic::catch_unwind(std::panic::AssertUnwindSafe(call))
            .expect_err(&format!("{name}: K = {k} was dispatched"));
        let msg = err.downcast_ref::<String>().map_or_default(String::as_str);
        assert!(
            msg.contains("native-block K must be a nonzero multiple of 32"),
            "{name}: panicked for another reason: {msg}"
        );
    }
    drop(entries);
    rec.finish().unwrap();
}

/// The dense tiled GEMMs without matrix units (`matmul_mmq_at` for every
/// `MOE_MMQ_DTYPES` build, `matmul_fma_at`, the resident `matmul_mmq_q4k` / `matmul_mmq_q6k`)
/// record through `dispatch_wide`, and their shaders rebuild the flat tile index from the 2-D
/// grid. With the split point lowered, each must take the split and write exactly the bytes
/// the unsplit grid writes, with `GUARD` sentinel bytes past every buffer left unchanged by
/// both runs. One shape's tile count is a multiple of the split width; the other's is not, so
/// its split grid ends in padding workgroups, which must exit without writing.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn nc_gemm_split_grid_matches_unsplit() {
    use infr_core::DType;
    use std::cell::Cell;
    // Lowered split point; the GEMM tile is 64x64.
    const SPLIT_AT: u32 = 3;
    const K: usize = 256;
    const N: usize = 2 * 64;
    // 3 and 4 row tiles of 2 column tiles: 6 tiles (two whole rows of the split grid) and 8
    // (a third row holding one padding workgroup). Neither is a whole number of row tiles.
    const MS: [usize; 2] = [2 * 64 + 5, 3 * 64 + 5];
    const _: () = assert!((MS[0].div_ceil(64) * (N / 64)).is_multiple_of(SPLIT_AT as usize));
    const _: () = assert!(!(MS[1].div_ceil(64) * (N / 64)).is_multiple_of(SPLIT_AT as usize));
    const GUARD: usize = 1024;
    const SENTINEL: u32 = 0xDEAD_BEEF;

    let be = be_with(|_| {});
    // Every byte below 0x61, so each f16 / bf16 / fp8 / E8M0 scale and float weight built from
    // them is finite, and an output is a number a misplaced tile would change.
    let fill = |bytes: usize, salt: usize| -> Vec<u8> {
        (0..bytes)
            .map(|i| ((i * 37 + salt * 11) % 97) as u8)
            .collect()
    };
    let alloc = |data: &[u8], usage: BufferUsage| {
        let b = be.alloc(data.len() + GUARD, usage).unwrap();
        let mut init = data.to_vec();
        init.extend(SENTINEL.to_ne_bytes().iter().cycle().take(GUARD));
        be.upload(b.as_ref(), &init).unwrap();
        b
    };
    type Gemm<'a> = Box<dyn Fn(&Recorder, &[&dyn Buffer], usize) + 'a>;
    type Sizes = Box<dyn Fn(usize) -> Vec<usize>>;
    // (name, the device can run it, bytes of each buffer at m rows — the output last, call)
    let mut cases: Vec<(String, bool, Sizes, Gemm)> = Vec::new();
    let i8 = be.caps().i8_dot;
    // qa (int8 rows), dact, sact (i16 per 32-block), weight, c: the activation rows and the
    // output padded to whole 64-row tiles, as the mmq callers allocate them.
    let mmq_bufs = |dt: DType| -> Sizes {
        let (be_, bb) = infr_core::decode_spec::block_layout(dt);
        Box::new(move |m: usize| {
            let mpad = m.div_ceil(64) * 64;
            vec![
                mpad * K,
                mpad * K / 32 * 2,
                mpad * K / 32 * 2,
                N * K / be_ * bb,
                mpad * N * 4,
            ]
        })
    };
    for &dt in infr_core::tensor::MOE_MMQ_DTYPES {
        cases.push((
            format!("matmul_mmq_at {dt:?}"),
            i8,
            mmq_bufs(dt),
            Box::new(move |r: &Recorder, b: &[&dyn Buffer], m: usize| {
                let w = b[3].device_addr().unwrap();
                r.matmul_mmq_at(dt, b[0], b[1], b[2], w, 0, b[4], m, K, N)
            }),
        ));
    }
    cases.push((
        "matmul_mmq_q4k".into(),
        i8,
        mmq_bufs(DType::Q4K),
        Box::new(|r: &Recorder, b: &[&dyn Buffer], m: usize| {
            r.matmul_mmq_q4k(b[0], b[1], b[2], b[3], 0, b[4], m, K, N)
        }),
    ));
    cases.push((
        "matmul_mmq_q6k".into(),
        i8,
        mmq_bufs(DType::Q6K),
        Box::new(|r: &Recorder, b: &[&dyn Buffer], m: usize| {
            r.matmul_mmq_q6k(b[0], b[1], b[3], 0, b[4], m, K, N)
        }),
    ));
    for dt in [DType::F16, DType::Bf16, DType::F32] {
        cases.push((
            format!("matmul_fma_at {dt:?}"),
            true,
            // a (f32 rows; the kernel stages rows >= m as zeros), weight, c.
            Box::new(move |m: usize| {
                vec![
                    m * K * 4,
                    N * K * dt.dense_bytes(1).unwrap(),
                    m.div_ceil(64) * 64 * N * 4,
                ]
            }),
            Box::new(move |r: &Recorder, b: &[&dyn Buffer], m: usize| {
                let w = b[1].device_addr().unwrap();
                r.matmul_fma_at(dt, b[0], w, 0, b[2], None, m, K, N)
            }),
        ));
    }
    let run = |sizes: &[usize], gemm: &Gemm, m: usize, split: Option<u32>| {
        let live: Vec<_> = sizes
            .iter()
            .enumerate()
            .map(|(j, &bytes)| {
                let usage = if j + 1 == sizes.len() {
                    BufferUsage::Activations
                } else {
                    BufferUsage::Weights
                };
                alloc(&fill(bytes, j), usage)
            })
            .collect();
        WIDE_SPLIT_AT.with(|c| c.set(split));
        WIDE_SPLITS.with(|c| c.set(0));
        let rec = be.recorder().unwrap();
        let refs: Vec<&dyn Buffer> = live.iter().map(|b| b.as_ref()).collect();
        gemm(&rec, &refs, m);
        rec.finish().unwrap();
        WIDE_SPLIT_AT.with(|c| c.set(None));
        let out: Vec<Vec<u8>> = live
            .iter()
            .zip(sizes)
            .map(|(b, bytes)| {
                let mut v = vec![0u8; bytes + GUARD];
                be.download(b.as_ref(), &mut v).unwrap();
                v
            })
            .collect();
        (out, WIDE_SPLITS.with(Cell::get))
    };
    let mut ran = 0;
    for (name, offered, sizes, gemm) in &cases {
        if !offered {
            infr_testkit::note_skip(&format_args!("{name} needs packed int8 dot"));
            continue;
        }
        for m in MS {
            let sizes = sizes(m);
            let (whole, n_whole) = run(&sizes, gemm, m, None);
            let (split, n_split) = run(&sizes, gemm, m, Some(SPLIT_AT));
            assert_eq!(n_whole, 0, "{name} m={m}: the grid split below the limit");
            assert!(n_split > 0, "{name} m={m}: the grid was never split");
            for (i, (w, s)) in whole.iter().zip(&split).enumerate() {
                for (run_name, v) in [("whole", w), ("split", s)] {
                    let (tail, _) = v[sizes[i]..].as_chunks::<4>();
                    assert!(
                        tail.iter().all(|t| *t == SENTINEL.to_ne_bytes()),
                        "{name} m={m}: the {run_name} grid wrote past buffer {i}"
                    );
                }
            }
            // The output is the last buffer of every case: `c` at index 4 for the mmq GEMMs
            // (after qa, dact, sact, weight) and at index 2 for `matmul_fma_at` (after a,
            // weight). Only its first `sizes[c]` bytes are the GEMM's; the guard follows.
            let c = sizes.len() - 1;
            assert!(
                whole[c][..sizes[c]] != fill(sizes[c], c)[..],
                "{name} m={m}: the GEMM left its output as it was"
            );
            assert!(
                whole[c] == split[c],
                "{name} m={m}: the split grid wrote different bytes"
            );
            ran += 1;
        }
    }
    assert!(ran > 0, "no GEMM ran");
}

/// `matmul_float_cm8_at` writes the same bits from a grid `dispatch_wide` split in two dimensions
/// as from the flat one, and nothing past its output from either:
/// [`nc_gemm_split_grid_matches_unsplit`] for the 8x8x16 float GEMM. It has inputs of its own
/// because that test's byte patterns, read as f32 activations, overflow f16, and an output of
/// infinities would hide a misplaced tile.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn float_cm8_split_grid_matches_unsplit() {
    use infr_core::DType;
    const NAME: &str = "float_cm8_split_grid_matches_unsplit";
    const SPLIT_AT: u32 = 3;
    const GUARD: usize = 256;
    const K: usize = 48;
    // Two column tiles each: 128 stores whole fragments straight to the output, and 70, no multiple
    // of 4, clips every one of them through shared memory.
    const NS: [usize; 2] = [128, 64 + 6];
    // 6 tiles fill two rows of the split grid; 8 leave one padding workgroup in a third.
    const MS: [usize; 2] = [2 * 64 + 5, 3 * 64 + 5];
    let be = be_with(|vk| vk.tune.pin("gemm.float_cm8", "true"));
    if !be.caps().f16_coopmat_8x8() {
        eprintln!("skip: this device has no usable 8x8x16 f16 cooperative matrix");
        return;
    }
    let sentinel = f32::from_bits(0xDEAD_BEEF);
    let w: Vec<f32> = (0..NS[0] * K)
        .map(|i| (i as f32 * 0.031).sin() * 0.4)
        .collect();
    for dt in [DType::F16, DType::Bf16] {
        if dt == DType::Bf16 && !be.caps().bf16_coopmat_8x8() {
            infr_testkit::not_exercised(NAME, "no 8x8x16 bf16 cooperative matrix");
            continue;
        }
        let wb: Vec<u8> = w
            .iter()
            .flat_map(|&v| match dt {
                DType::F16 => half::f16::from_f32(v).to_le_bytes(),
                _ => half::bf16::from_f32(v).to_le_bytes(),
            })
            .collect();
        let w_buf = be.alloc(wb.len(), BufferUsage::Weights).unwrap();
        be.upload(w_buf.as_ref(), &wb).unwrap();
        for (m, n) in MS.into_iter().flat_map(|m| NS.map(|n| (m, n))) {
            // No two rows alike, so a tile written in another's place changes the output.
            let x: Vec<f32> = (0..m * K).map(|i| (i as f32 * 0.017).sin()).collect();
            let x_buf = be.alloc(m * K * 4, BufferUsage::Activations).unwrap();
            be.upload(x_buf.as_ref(), bytemuck::cast_slice(&x)).unwrap();
            let tiles = (m.div_ceil(64) * n.div_ceil(64)) as u32;
            let run = |split: Option<u32>| {
                let out = be
                    .alloc((m * n + GUARD) * 4, BufferUsage::Activations)
                    .unwrap();
                let init = vec![sentinel; m * n + GUARD];
                be.upload(out.as_ref(), bytemuck::cast_slice(&init))
                    .unwrap();
                let (n_split, _) = record_counting_grids(&be, split, |rec| {
                    let w_addr = w_buf.device_addr().unwrap();
                    rec.matmul_float_cm8_at(dt, x_buf.as_ref(), w_addr, 0, out.as_ref(), m, K, n);
                });
                assert_eq!(
                    n_split,
                    u32::from(split.is_some()),
                    "{dt:?} m={m} n={n} {tiles} tiles"
                );
                let bits: Vec<u32> = download_f32(&be, out.as_ref(), m * n + GUARD)
                    .iter()
                    .map(|v| v.to_bits())
                    .collect();
                let (body, guard) = bits.split_at(m * n);
                assert!(
                    guard.iter().all(|&b| b == sentinel.to_bits()),
                    "{dt:?} m={m} n={n} split={split:?}: wrote past the output"
                );
                assert!(
                    body.iter()
                        .all(|&b| b != sentinel.to_bits() && f32::from_bits(b).is_finite()),
                    "{dt:?} m={m} n={n} split={split:?}: an element was not written or is not finite"
                );
                body.to_vec()
            };
            assert!(
                run(None) == run(Some(SPLIT_AT)),
                "{dt:?} m={m} n={n}: the split grid wrote different bits"
            );
        }
    }
}

/// `gemm.coopmat_fresh_acc` picks the `_fa` twin of the f16 projection GEMM `matmul_proj_at`
/// dispatches and leaves the tile pick alone: off (the default) is `native_gemm_f16` and
/// `native_gemm_warp_f16`, on is their twins, at each shape, and every name is a built kernel.
#[test]
fn fresh_acc_picks_the_twin_of_the_projection_gemm() {
    use crate::tuning::tests::{fixture_tuning, fixture_tuning_env};
    let off = fixture_tuning("unknown");
    let on = fixture_tuning_env("unknown", &[("INFR_TUNE", "gemm.coopmat_fresh_acc=true")]);
    // Under `gemm_proj.warp_min_m`, at it, and a width that is not whole 256 tiles.
    for (m, n, plain) in [
        (64, 4096, "native_gemm_f16"),
        (768, 4096, "native_gemm_warp_f16"),
        (768, 4160, "native_gemm_f16"),
    ] {
        assert_eq!(gemm_proj_kernel(&off, m, n), plain, "m={m} n={n} off");
        let twin = format!("{plain}_fa");
        assert_eq!(gemm_proj_kernel(&on, m, n), twin, "m={m} n={n} on");
        assert!(
            crate::precision_table::BUILT_STEMS.contains(&twin.as_str()),
            "`{twin}` is not built"
        );
    }
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn native_gemm_mmq_q6k_matches_cpu() {
    // Q6_K dp4a GEMM vs a CPU reference: build a synthetic Q6_K weight (q6 ∈ 0..63, i8 sub-scale
    // per 16, f16 super-scale per 256), pack it into the 210-byte block layout, and check the
    // int8-dot GEMM matches the dequantized matmul. k must be a multiple of 256 (a Q6_K superblock)
    // so each column's k packs into whole blocks — exactly the real (down-proj) layout.
    let be = VulkanBackend::new().unwrap();
    let (m, k, n) = (70usize, 256usize, 128usize); // m not %64 → padding; k = 1 superblock; n%64
    let nblk = k / 32;
    let mpad = m.div_ceil(64) * 64;
    let nsb = k / 256; // superblocks per column
    let a: Vec<f32> = (0..m * k)
        .map(|i| ((i % 23) as f32 - 11.0) * 0.04)
        .collect();
    // q6 quants, per-16 i8 scales, per-256 f16 super-scale (weight g = col*k + kk).
    // NOT 64-periodic: the original `i*13 % 64` satisfied q6[p+64]==q6[p], which made the
    // shader's og=1/og=2 ql-source transposition (fixed 2026-07, see the .comp) invisible —
    // the `(i/64)*31` term breaks the period so a nibble-map regression fails loudly here.
    let q6: Vec<u32> = (0..n * k)
        .map(|i| ((i * 13 + (i / 64) * 31) % 64) as u32)
        .collect();
    let sc: Vec<i8> = (0..n * k / 16)
        .map(|b| ((b % 11) as i32 - 5) as i8)
        .collect();
    let d: Vec<half::f16> = (0..n * nsb)
        .map(|b| half::f16::from_f32(0.008 + (b % 5) as f32 * 0.001))
        .collect();
    // pack into 210-byte Q6_K blocks: [ql[128]][qh[64]][i8 scales[16]][f16 d]
    let mut blk = vec![0u8; n * nsb * 210];
    let sc_index = |g: usize| -> usize {
        // global i8-scale index for weight g, mirroring the shader's sc_idx within the superblock
        let p = g % 256;
        let (hf, ph) = (p / 128, p % 128);
        let (og, l) = (ph / 32, ph % 32);
        (g / 256) * 16 + hf * 8 + l / 16 + 2 * og
    };
    for (col, _) in (0..n).map(|c| (c, ())) {
        for sbk in 0..nsb {
            let base = (col * nsb + sbk) * 210;
            for p in 0..256usize {
                let g = col * k + sbk * 256 + p;
                let q = q6[g];
                let (hf, ph) = (p / 128, p % 128);
                let (og, l) = (ph / 32, ph % 32);
                let lo = hf * 64;
                let qh_byte = base + 128 + hf * 32 + l;
                match og {
                    0 => blk[base + lo + l] |= (q & 0xF) as u8,
                    1 => blk[base + lo + l + 32] |= (q & 0xF) as u8,
                    2 => blk[base + lo + l] |= ((q & 0xF) << 4) as u8,
                    _ => blk[base + lo + l + 32] |= ((q & 0xF) << 4) as u8,
                }
                blk[qh_byte] |= (((q >> 4) & 3) << (2 * og)) as u8;
            }
            // i8 scales at +192, f16 d at +208
            for s in 0..16 {
                blk[base + 192 + s] = sc[(col * nsb + sbk) * 16 + s] as u8;
            }
            let db = d[col * nsb + sbk].to_bits().to_le_bytes();
            blk[base + 208] = db[0];
            blk[base + 209] = db[1];
        }
    }
    let dq =
        |g: usize| -> f32 { d[g / 256].to_f32() * sc[sc_index(g)] as f32 * (q6[g] as f32 - 32.0) };

    let upf = |v: &[f32]| {
        let b = be.alloc(v.len() * 4, BufferUsage::Staging).unwrap();
        be.upload(b.as_ref(), bytemuck::cast_slice(v)).unwrap();
        b
    };
    let ba = upf(&a);
    let bw = be.upload_weight_bytes(&blk).unwrap();
    let bc = be.alloc(mpad * n * 4, BufferUsage::Readback).unwrap();
    let qa = be.alloc(mpad * k, BufferUsage::Activations).unwrap();
    let dact = be.alloc(mpad * nblk * 2, BufferUsage::Activations).unwrap();
    let sact = be.alloc(mpad * nblk * 2, BufferUsage::Activations).unwrap();

    let rec = be.recorder().unwrap();
    rec.quant_q8(ba.as_ref(), qa.as_ref(), dact.as_ref(), sact.as_ref(), m, k);
    rec.matmul_mmq_q6k(
        qa.as_ref(),
        dact.as_ref(),
        bw.as_ref(),
        0,
        bc.as_ref(),
        m,
        k,
        n,
    );
    rec.finish().unwrap();
    let mut bytes = vec![0u8; mpad * n * 4];
    be.download(bc.as_ref(), &mut bytes).unwrap();
    let got: &[f32] = bytemuck::cast_slice(&bytes);
    let mut e = 0f32;
    for r in 0..m {
        for col in 0..n {
            let want: f32 = (0..k).map(|x| a[r * k + x] * dq(col * k + x)).sum();
            e = infr_testkit::nan_max(e, (got[r * n + col] - want).abs());
        }
    }
    println!("native_gemm_mmq_q6k max_err={e:e}");
    assert!(e < 2e-2, "native_gemm_mmq_q6k mismatch: {e}"); // int8 activation quant tolerance
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn matmul_proj_matches_cpu() {
    let be = VulkanBackend::new().unwrap();
    if !crate::test_has_f16_coopmat(&be, "matmul_proj_matches_cpu") {
        return;
    }
    let (m, k, n) = (800usize, 64usize, 256usize); // m≥768 & not %64 → warp path + padding; n%256
    let mpad = m.div_ceil(64) * 64;
    let a: Vec<f32> = (0..m * k).map(|i| ((i % 17) as f32 - 8.0) * 0.05).collect();
    // weight W[N,K] (row-major [out,in]), f16-rounded
    let w: Vec<f32> = (0..n * k)
        .map(|i| half::f16::from_f32(((i * 13 % 23) as f32 - 11.0) * 0.02).to_f32())
        .collect();
    let upf = |v: &[f32]| {
        let b = be.alloc(v.len() * 4, BufferUsage::Staging).unwrap();
        be.upload(b.as_ref(), bytemuck::cast_slice(v)).unwrap();
        b
    };
    let ba = upf(&a);
    let bc = be.alloc(mpad * n * 4, BufferUsage::Readback).unwrap();
    let cpu = |label: &str, c: &[f32]| {
        let mut e = 0f32;
        for r in 0..m {
            for col in 0..n {
                let want: f32 = (0..k).map(|x| a[r * k + x] * w[col * k + x]).sum();
                e = infr_testkit::nan_max(e, (c[r * n + col] - want).abs());
            }
        }
        println!("matmul_proj {label} max_err={e:e}");
        assert!(e < 5e-3, "matmul_proj {label} mismatch: {e}");
    };

    // --- f16 weights ---
    let wf16: Vec<u16> = w
        .iter()
        .map(|&x| half::f16::from_f32(x).to_bits())
        .collect();
    let bw = be.upload_weight_bytes(bytemuck::cast_slice(&wf16)).unwrap();
    let rec = be.recorder().unwrap();
    rec.matmul_proj(ba.as_ref(), bw.as_ref(), bc.as_ref(), m, k, n);
    rec.finish().unwrap();
    let mut bytes = vec![0u8; mpad * n * 4];
    be.download(bc.as_ref(), &mut bytes).unwrap();
    cpu("f16", bytemuck::cast_slice(&bytes));
}

/// The F16-weight SPLIT-K warptile (DG slice-7: the SC soft-embedding GEMM's route — deep k,
/// narrow n, m below the wide-warp gate) vs a host reference on the SAME f16-rounded weights.
/// m=70 (not %64) exercises the padded-row store; splits=4 exercises the partial planes +
/// fixed-order reduce; k=2048 gives each split multiple BK=64 stages.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn matmul_native_splitk_f16_matches_cpu() {
    let be = VulkanBackend::new().unwrap();
    if !crate::test_has_f16_coopmat(&be, "matmul_native_splitk_f16_matches_cpu") {
        return;
    }
    let (m, k, n, splits) = (70usize, 2048usize, 256usize, 4usize);
    let mpad = m.div_ceil(64) * 64;
    let a: Vec<f32> = (0..m * k).map(|i| ((i % 17) as f32 - 8.0) * 0.05).collect();
    let w: Vec<f32> = (0..n * k)
        .map(|i| half::f16::from_f32(((i * 13 % 23) as f32 - 11.0) * 0.02).to_f32())
        .collect();
    let wf16: Vec<u16> = w
        .iter()
        .map(|&x| half::f16::from_f32(x).to_bits())
        .collect();
    let ba = be.alloc(a.len() * 4, BufferUsage::Staging).unwrap();
    be.upload(ba.as_ref(), bytemuck::cast_slice(&a)).unwrap();
    let bw = be.upload_weight_bytes(bytemuck::cast_slice(&wf16)).unwrap();
    let pk = be
        .alloc(splits * mpad * n * 4, BufferUsage::Activations)
        .unwrap();
    let bc = be.alloc(mpad * n * 4, BufferUsage::Readback).unwrap();
    let rec = be.recorder().unwrap();
    rec.matmul_native_splitk(
        infr_core::DType::F16,
        ba.as_ref(),
        bw.device_addr().unwrap(),
        0,
        pk.as_ref(),
        bc.as_ref(),
        m,
        k,
        n,
        splits,
        false,
    );
    rec.finish().unwrap();
    let mut bytes = vec![0u8; mpad * n * 4];
    be.download(bc.as_ref(), &mut bytes).unwrap();
    let got: &[f32] = bytemuck::cast_slice(&bytes);
    let mut e = 0f32;
    for r in 0..m {
        for col in 0..n {
            let want: f32 = (0..k).map(|x| a[r * k + x] * w[col * k + x]).sum();
            e = infr_testkit::nan_max(e, (got[r * n + col] - want).abs());
        }
    }
    println!("matmul_native_splitk f16 max_err={e:e}");
    assert!(e < 5e-2, "matmul_native_splitk f16 mismatch: {e}"); // f16 A rounding at k=2048
}

/// The IQ4_NL warp-GEMM family vs a CPU dequant reference — wide (BN=256), n128, n128_ag,
/// sk, and sk_ag tiles. Synthetic IQ4_NL blocks ([f16 d][u8 qs[16]] = 18 bytes / 32 elems,
/// value = d·kvalues[nibble]). Two row counts cover the swizzled warp grid: m = 70 (not %64;
/// two row tiles, one partial group of two, with the padded rows exercised) at k = 1024,
/// n = 16384 (wide gate ceil(70/64)·(16384/256) = 128), and m = 300 (five row tiles, a full
/// four-tile group plus a one-tile tail group) at k = 256, n = 6656 (wide grid 5·26 = 130 ≥
/// 128). The host reference rounds A to f16 first — every warp tile does (stage or A_GLOBAL
/// cast).
#[test]
#[ignore = "requires a Vulkan GPU"]
fn native_gemm_warp_iq4nl_matches_cpu() {
    const KV: [i32; 16] = [
        -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
    ];
    let be = VulkanBackend::new().unwrap();
    if !crate::test_has_f16_coopmat(&be, "native_gemm_warp_iq4nl_matches_cpu") {
        return;
    }

    // (m, k, n_max): the swizzled grid's row-tile groups at the wide gate. m = 70 is two tiles
    // (one partial group, mg = min(4, 2) = 2); m = 300 is five (a full group of four plus a
    // one-tile tail group, mg = 1). The m = 300 pass takes a smaller k and n so the
    // host-reference check stays cheap in a debug build: k = 256 is eight IQ4_NL blocks (four
    // 64-wide k-stages on the narrow tiles, eight 32-wide on the wide one) and n = 6656 puts its
    // wide grid at 5·26 = 130 ≥ 128.
    for (m, k, n_max) in [(70usize, 1024usize, 16384usize), (300, 256, 6656)] {
        // weight element g = col*k + kk; blocks packed col-major contiguous
        let q: Vec<u32> = (0..n_max * k).map(|i| (i * 7 % 16) as u32).collect();
        let nblk = n_max * k / 32;
        let d: Vec<half::f16> = (0..nblk)
            .map(|b| half::f16::from_f32(0.01 + (b % 7) as f32 * 0.002))
            .collect();
        let mut blk = vec![0u8; nblk * 18];
        for b in 0..nblk {
            let db = d[b].to_bits().to_le_bytes();
            blk[b * 18] = db[0];
            blk[b * 18 + 1] = db[1];
            for j in 0..16 {
                blk[b * 18 + 2 + j] = (q[b * 32 + j] | (q[b * 32 + 16 + j] << 4)) as u8;
            }
        }
        let dq = |g: usize| -> f32 { d[g / 32].to_f32() * KV[q[g] as usize] as f32 };
        let bw = be.upload_weight_bytes(&blk).unwrap();

        let mpad = m.div_ceil(64) * 64;
        let a: Vec<f32> = (0..m * k)
            .map(|i| half::f16::from_f32(((i % 23) as f32 - 11.0) * 0.04).to_f32())
            .collect();
        let ba = be.alloc(a.len() * 4, BufferUsage::Staging).unwrap();
        be.upload(ba.as_ref(), bytemuck::cast_slice(&a)).unwrap();
        let a16 = be.alloc(mpad * k * 2, BufferUsage::Activations).unwrap();
        {
            let rec = be.recorder().unwrap();
            rec.store_f16(ba.as_ref(), a16.as_ref(), m * k, 0);
            rec.finish().unwrap();
        }
        let check = |bc: &dyn Buffer, n: usize, label: &str| {
            let mut bytes = vec![0u8; mpad * n * 4];
            be.download(bc, &mut bytes).unwrap();
            let got: &[f32] = bytemuck::cast_slice(&bytes);
            let mut e = 0f32;
            for r in 0..m {
                for col in 0..n {
                    let want: f32 = (0..k).map(|x| a[r * k + x] * dq(col * k + x)).sum();
                    e = infr_testkit::nan_max(e, (got[r * n + col] - want).abs());
                }
            }
            println!("native_gemm_warp_iq4nl m={m} {label} max_err={e:e}");
            assert!(
                e < 5e-2,
                "native_gemm_warp_iq4nl m={m} {label} mismatch: {e}"
            );
        };

        // wide BN=256 tile (grid gate: ceil(m/64)·(n_max/256) = 128 at m=70, 130 at m=300)
        let bc = be.alloc(mpad * n_max * 4, BufferUsage::Readback).unwrap();
        {
            let rec = be.recorder().unwrap();
            rec.matmul_native(
                infr_core::DType::Iq4Nl,
                ba.as_ref(),
                bw.as_ref(),
                bc.as_ref(),
                m,
                k,
                n_max,
            );
            rec.finish().unwrap();
        }
        check(bc.as_ref(), n_max, "wide");
        // n128 tile (n=128: below the wide gate, n%128==0)
        let n = 128usize;
        let bc = be.alloc(mpad * n * 4, BufferUsage::Readback).unwrap();
        {
            let rec = be.recorder().unwrap();
            rec.matmul_native(
                infr_core::DType::Iq4Nl,
                ba.as_ref(),
                bw.as_ref(),
                bc.as_ref(),
                m,
                k,
                n,
            );
            rec.finish().unwrap();
        }
        check(bc.as_ref(), n, "n128");
        // n128_ag (A pre-cast to f16)
        let bc = be.alloc(mpad * n * 4, BufferUsage::Readback).unwrap();
        {
            let rec = be.recorder().unwrap();
            rec.matmul_native_f16a(
                infr_core::DType::Iq4Nl,
                a16.as_ref(),
                bw.device_addr().unwrap(),
                0,
                bc.as_ref(),
                m,
                k,
                n,
            );
            rec.finish().unwrap();
        }
        check(bc.as_ref(), n, "n128_ag");
        // sk (split-K, f32 A) and sk_ag (split-K, f16 A)
        let splits = 4usize;
        let pk = be
            .alloc(splits * mpad * n * 4, BufferUsage::Activations)
            .unwrap();
        for (a_is_f16, label) in [(false, "sk"), (true, "sk_ag")] {
            let bc = be.alloc(mpad * n * 4, BufferUsage::Readback).unwrap();
            let ab: &dyn Buffer = if a_is_f16 { a16.as_ref() } else { ba.as_ref() };
            let rec = be.recorder().unwrap();
            rec.matmul_native_splitk(
                infr_core::DType::Iq4Nl,
                ab,
                bw.device_addr().unwrap(),
                0,
                pk.as_ref(),
                bc.as_ref(),
                m,
                k,
                n,
                splits,
                a_is_f16,
            );
            rec.finish().unwrap();
            check(bc.as_ref(), n, label);
        }
    }
}

// ── chunked dense GEMV parity (issue #77) ────────────────────────────────────────────────────
// Proves the DISPATCH-level output-row chunking (`dispatch_gemv_chunked`) is BITWISE-identical
// to the single unchunked dispatch of the SAME kernel — the whole guarantee that lets a
// `>= 2^32`-element lm_head/embed run without widening any in-kernel index. Forces chunking on a
// small synthetic weight via the thread-local cap override (`with_bda_chunk_caps`), so it needs
// no `>4 GiB` tensor. Runs under the validation layer with zero VUIDs (same as the sibling
// weight_addr_parity suite). Covers m=1 (decode, the always-run path) and m>1 (the per-input-row
// decompose), a remainder tail (non-divisible row count), and the non-zero arena offset.
fn synth_w_bytes(n: usize, seed: usize) -> Vec<u8> {
    (0..n)
        .map(|i| {
            let h = (i.wrapping_mul(2654435761) ^ seed.wrapping_mul(40503)) >> 7;
            (h % 0x40) as u8
        })
        .collect()
}

/// One chunked-vs-unchunked leg: dispatch `linear_native_at` unchunked (production caps) and
/// chunked (a forced elem cap of ~`chunk_rows` rows) against the SAME arena weight, return both
/// output-bit vectors. `arena_prefix` parks the weight behind a garbage prefix at a non-zero
/// arena offset (exercises the folded chunk base + the address split together).
fn chunked_gemv_bits(
    be: &VulkanBackend,
    dtype: infr_core::DType,
    rows: usize,
    in_f: usize,
    out_f: usize,
    chunk_rows: usize,
    arena_prefix: usize,
) -> (Vec<u32>, Vec<u32>) {
    use infr_core::backend::BufferUsage;
    let (be_blk, bb) = infr_gguf::block_layout(dtype);
    let w_bytes = (in_f * out_f) / be_blk * bb;
    let w = synth_w_bytes(w_bytes, in_f * 31 + out_f * 7 + rows);
    let x: Vec<f32> = (0..rows * in_f)
        .map(|i| ((i % 17) as f32 - 8.0) * 0.05)
        .collect();
    let x_buf = be.alloc(rows * in_f * 4, BufferUsage::Activations).unwrap();
    be.upload(x_buf.as_ref(), bytemuck::cast_slice(&x)).unwrap();
    // Weight parked at a block-aligned, 256-aligned non-zero offset in a shared arena.
    let prefix = arena_prefix.div_ceil(bb.max(256)) * bb.max(256);
    let prefix = prefix.div_ceil(256) * 256;
    let mut backing = synth_w_bytes(prefix, 0xBAD);
    backing.extend_from_slice(&w);
    let (arena, addr0) = be.alloc_arena_bda(backing.len()).unwrap();
    be.upload(arena.as_ref(), &backing).unwrap();
    let addr = addr0 + prefix as u64;

    let run = |chunked: bool| -> Vec<u32> {
        let y = be
            .alloc(rows * out_f * 4, BufferUsage::Activations)
            .unwrap();
        let rec = be.recorder().unwrap();
        let go = || {
            rec.linear_native_at(
                dtype,
                addr,
                0,
                x_buf.as_ref(),
                y.as_ref(),
                rows,
                in_f,
                out_f,
            )
        };
        if chunked {
            // Force ~chunk_rows rows/chunk (byte cap left wide so the element cap drives it).
            with_bda_chunk_caps((chunk_rows * in_f + 1) as u64, u64::MAX, go);
        } else {
            go();
        }
        rec.finish().unwrap();
        let mut out = vec![0u8; rows * out_f * 4];
        be.download(y.as_ref(), &mut out).unwrap();
        bytemuck::cast_slice::<u8, u32>(&out).to_vec()
    };
    (run(false), run(true))
}

fn assert_chunk_parity(
    be: &VulkanBackend,
    dtype: infr_core::DType,
    rows: usize,
    in_f: usize,
    out_f: usize,
    chunk_rows: usize,
    off: usize,
) {
    // Sanity: this shape MUST actually split under the forced cap (else the test proves nothing).
    let chunks = bda_out_f_chunks(
        dtype,
        in_f,
        out_f,
        0,
        (chunk_rows * in_f + 1) as u64,
        u64::MAX,
    )
    .unwrap();
    assert!(
        chunks.len() >= 2,
        "{dtype:?} r{rows} {in_f}x{out_f}: forced cap did not split (got {} chunk)",
        chunks.len()
    );
    let (unchunked, chunked) = chunked_gemv_bits(be, dtype, rows, in_f, out_f, chunk_rows, off);
    assert!(
        unchunked.iter().any(|&b| b != 0),
        "{dtype:?} r{rows} {in_f}x{out_f}: unchunked output is all zeros — kernel not exercised"
    );
    assert_eq!(
        unchunked,
        chunked,
        "{dtype:?} r{rows} {in_f}x{out_f} chunk_rows={chunk_rows} off={off}: chunked dispatch \
         ({} chunks) is NOT bitwise-identical to the unchunked dispatch",
        chunks.len()
    );
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn chunked_dense_gemv_matches_unchunked() {
    let be = VulkanBackend::new().unwrap();
    for dtype in [
        infr_core::DType::Q4K,
        infr_core::DType::Q6K,
        infr_core::DType::Q8_0,
    ] {
        // m=1 decode, even split (256 rows → 4×64) at arena offset 0.
        assert_chunk_parity(&be, dtype, 1, 512, 256, 64, 0);
        // m=1 decode, REMAINDER tail (200 rows → 64,64,64,8), non-zero arena offset.
        assert_chunk_parity(&be, dtype, 1, 512, 200, 64, 4096);
        // m>1 (per-input-row decompose), out_f 64-aligned, non-zero offset.
        assert_chunk_parity(&be, dtype, 3, 512, 256, 64, 8192);
    }
}

/// The F16 builds take their grid from `gemv.f16_rows`, in the chunked dispatch too: each chunk
/// launches its own rows over the four a workgroup owns, rounded up, and a tail that is not a
/// whole number of workgroups is still written.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn chunked_f16_gemv_matches_unchunked() {
    let be = be_with(|cfg| cfg.tune.pin("gemv.f16_rows", "4"));
    let dtype = infr_core::DType::F16;
    let ((), grids) = crate::recorder::capture_test_grids(|| {
        // Chunks are whole numbers of `BDA_CHUNK_ROW_ALIGN` rows: 64, 64, 64 and a tail of 11.
        assert_chunk_parity(&be, dtype, 1, 512, 203, 64, 4096);
        assert_chunk_parity(&be, dtype, 3, 512, 256, 64, 8192);
    });
    let grid = |groups: u32| ("native_f16_rm4", [groups, 1, 1]);
    // Each leg dispatches unchunked, then chunked.
    let mut want = vec![
        grid(51),
        grid(16),
        grid(16),
        grid(16),
        grid(3),
        grid(3 * 64),
    ];
    want.extend([grid(16); 3 * 4]);
    assert_eq!(grids, want);
}

#[test]
fn gemm_warp_tile_choice_respects_tuning() {
    use crate::tuning::tests::{fixture_tuning, fixture_tuning_env};
    let def = fixture_tuning("unknown");

    // Defaults reproduce prior hardcoded thresholds (bm32 <= 24, bm16 <= 16, wide_tile = false).
    assert_eq!(gemm_warp_tile_choice(&def, 16, 4096), (false, true, true));
    assert_eq!(gemm_warp_tile_choice(&def, 24, 4096), (false, true, false));
    assert_eq!(gemm_warp_tile_choice(&def, 25, 4096), (false, false, false));
    assert_eq!(
        gemm_warp_tile_choice(&def, 512, 4096),
        (false, false, false)
    );
    assert!(gemm_warp_use_wide_off(&def, 512, 4096)); // wide_grid = 8 * 16 = 128
    assert!(!gemm_warp_use_wide_off(&def, 512, 2048)); // wide_grid = 8 * 8 = 64

    // Tuning overrides for bm32_max_m / bm16_max_m (0 disables each tier).
    let no_bm16 = fixture_tuning_env("unknown", &[("INFR_TUNE", "gemm_warp.bm16_max_m=0")]);
    assert_eq!(
        gemm_warp_tile_choice(&no_bm16, 8, 4096),
        (false, true, false)
    );
    let no_bm32 = fixture_tuning_env("unknown", &[("INFR_TUNE", "gemm_warp.bm32_max_m=0")]);
    assert_eq!(
        gemm_warp_tile_choice(&no_bm32, 8, 4096),
        (false, false, false)
    );

    // Tuning overrides for wide_tile and wide_min_grid.
    let wide_on = fixture_tuning_env(
        "unknown",
        &[(
            "INFR_TUNE",
            "gemm_warp.wide_tile=true,gemm_warp.wide_min_grid=64",
        )],
    );
    assert_eq!(
        gemm_warp_tile_choice(&wide_on, 512, 2048),
        (true, false, false)
    );
    assert!(gemm_warp_use_wide_off(&wide_on, 512, 2048));
    assert!(!gemm_warp_use_wide_off(&wide_on, 256, 2048)); // wide_grid = 4 * 8 = 32
    let wide = fixture_tuning_env("unknown", &[("INFR_TUNE", "gemm_warp.wide_tile=true")]);
    assert_eq!(
        gemm_warp_tile_choice(&wide, 512, 4096),
        (true, false, false)
    );
}

/// Wide float FMA prefill GEMM (`native_gemm_fma_wide_{f16,bf16,f32}_{t64,t128}`) parity against
/// `matmul_fma_at` and an f64 CPU reference across direct (`splits == 1`) and split-K
/// (`splits > 1`) dispatches, non-128-multiple row counts (`m = 65, 130, 512`), and aligned
/// non-zero `w_base` offsets. Also verifies that writes stay strictly inside `ceil(m/64)*64` rows.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn matmul_fma_wide_matches_fma_and_cpu() {
    use infr_core::DType;
    let Some(be) = infr_testkit::gpu_or_skip(crate::VulkanBackend::new()) else {
        infr_testkit::note_skip(&"no Vulkan device");
        return;
    };
    let max_shared = be.caps().max_shared_memory_bytes;
    let mut ran = 0usize;

    for dt in [DType::F16, DType::Bf16, DType::F32] {
        for bn in crate::kernels::FMA_WIDE_BN {
            if crate::kernels::native_gemm_fma_wide_shared_bytes(bn) > max_shared {
                continue;
            }
            for &(m, k, n, w_base, splits) in &[
                (65usize, 128usize, 128usize, 0usize, 1usize),
                (130, 256, 256, 0, 1),
                (130, 256, 128, 32, 1),
                (512, 256, 256, 0, 1),
                (65, 256, 128, 0, 4),
                (130, 256, 256, 8, 4),
                (512, 256, 256, 0, 2),
            ] {
                let total_elems = w_base + n * k;
                let mut w_f32 = Vec::with_capacity(total_elems);
                let mut w_bytes = Vec::with_capacity(total_elems * dt.dense_bytes(1).unwrap());
                for i in 0..total_elems {
                    let raw = ((i as u32).wrapping_mul(2654435761) >> 16) as i16 as f32 / 65536.0;
                    match dt {
                        DType::F16 => {
                            let h = half::f16::from_f32(raw);
                            w_f32.push(h.to_f32());
                            w_bytes.extend_from_slice(&h.to_le_bytes());
                        }
                        DType::Bf16 => {
                            let b = half::bf16::from_f32(raw);
                            w_f32.push(b.to_f32());
                            w_bytes.extend_from_slice(&b.to_le_bytes());
                        }
                        DType::F32 => {
                            w_f32.push(raw);
                            w_bytes.extend_from_slice(&raw.to_le_bytes());
                        }
                        _ => unreachable!(),
                    }
                }
                let x: Vec<f32> = (0..m * k)
                    .map(|i| ((i as f32) * 0.17).sin() * 0.25 - 0.03)
                    .collect();

                let x_buf = be.alloc(m * k * 4, BufferUsage::Activations).unwrap();
                be.upload(x_buf.as_ref(), bytemuck::cast_slice(&x)).unwrap();
                let w_buf = be.alloc(w_bytes.len(), BufferUsage::Weights).unwrap();
                be.upload(w_buf.as_ref(), &w_bytes).unwrap();
                let w_addr = w_buf.device_addr().unwrap();

                let mpad = m.div_ceil(64) * 64;
                let sentinel = f32::from_bits(0xDEAD_BEEF);
                let init = vec![sentinel; (mpad + 1) * n];
                let out_ref = be.alloc(mpad * n * 4, BufferUsage::Activations).unwrap();
                let out_wide = be
                    .alloc((mpad + 1) * n * 4, BufferUsage::Activations)
                    .unwrap();
                be.upload(out_wide.as_ref(), bytemuck::cast_slice(&init))
                    .unwrap();

                let parts = (splits > 1).then(|| {
                    be.alloc(splits * mpad * n * 4, BufferUsage::Activations)
                        .unwrap()
                });

                let rec = be.recorder().unwrap();
                rec.matmul_fma_at(
                    dt,
                    x_buf.as_ref(),
                    w_addr,
                    w_base,
                    out_ref.as_ref(),
                    None,
                    m,
                    k,
                    n,
                );
                if let Some(p) = &parts {
                    rec.matmul_fma_wide_splitk_at(
                        dt,
                        bn,
                        x_buf.as_ref(),
                        w_addr,
                        w_base,
                        p.as_ref(),
                        out_wide.as_ref(),
                        m,
                        k,
                        n,
                        splits,
                    );
                } else {
                    rec.matmul_fma_wide_at(
                        dt,
                        bn,
                        x_buf.as_ref(),
                        w_addr,
                        w_base,
                        out_wide.as_ref(),
                        None,
                        m,
                        k,
                        n,
                    );
                }
                rec.finish().unwrap();

                let mut got_ref = vec![0f32; mpad * n];
                be.download(out_ref.as_ref(), bytemuck::cast_slice_mut(&mut got_ref))
                    .unwrap();
                let mut got_wide = vec![0f32; (mpad + 1) * n];
                be.download(out_wide.as_ref(), bytemuck::cast_slice_mut(&mut got_wide))
                    .unwrap();

                assert!(
                    got_wide[mpad * n..]
                        .iter()
                        .all(|v| v.to_bits() == sentinel.to_bits()),
                    "{dt:?} t{bn} m={m} k={k} n={n} w_base={w_base} splits={splits}: wrote past mpad={mpad}"
                );

                for r in 0..m {
                    for o in 0..n {
                        let cpu: f64 = w_f32[w_base + o * k..w_base + (o + 1) * k]
                            .iter()
                            .zip(&x[r * k..(r + 1) * k])
                            .map(|(&w, &a)| f64::from(w) * f64::from(a))
                            .sum();
                        let g = got_wide[r * n + o];
                        let rf = got_ref[r * n + o];
                        assert!(
                            g.is_finite()
                                && (f64::from(g) - cpu).abs() < 1e-4 + 1e-4 * cpu.abs()
                                && (g - rf).abs() < 1e-4 + 1e-4 * rf.abs(),
                            "{dt:?} t{bn} m={m} k={k} n={n} w_base={w_base} splits={splits} \
                             at ({r},{o}): wide={g} fma={rf} cpu={cpu}"
                        );
                    }
                }
                ran += 1;
            }
        }
    }
    assert!(ran > 0, "no wide FMA build fit device shared memory");
}

/// The fp32 quantized-weight prefill GEMM reads its weight by 64-bit address alone, so a weight
/// staged into an arena slot (the streamed route) writes exactly the bytes the resident one does,
/// and so does the same dispatch recorded again: every format, both tile widths, the direct tile
/// and split-K, at a row count with a partial last tile and padding rows. The split-K output is
/// not compared with the direct one: its slices sum in another order, which the precision cases
/// bound instead.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn kq_fma_gemm_streamed_matches_resident_and_repeats() {
    use infr_core::DType::*;
    // 130 rows: one full 128-row tile and a 2-row one, the output padded to 192 rows.
    const M: usize = 130;
    const N: usize = 128;
    // The arena slot's offset in bytes: a multiple of the streaming ring's alignment.
    const SLOT: usize = 3 * 256;
    let be = be_with(|_| {});
    let shared = be.caps().max_shared_memory_bytes;
    let download = |b: &dyn Buffer, bytes: usize| {
        let mut v = vec![0u8; bytes];
        be.download(b, &mut v).unwrap();
        v
    };
    let mut ran = 0;
    for (dt, block) in [
        (Q4K, 256),
        (Q5K, 256),
        (Q6K, 256),
        (Q3K, 256),
        (Q2K, 256),
        (Iq4Xs, 256),
        (Q4_0, 32),
        (Q5_0, 32),
        (Q8_0, 32),
        (Q4_1, 32),
        (Q5_1, 32),
        (Iq4Nl, 32),
    ] {
        // 1536 = 6 superblocks (two slices); 896 and 1152 are what the 32-element rule is for.
        let shapes: &[(usize, usize)] = if block == 256 {
            &[(1536, 2)]
        } else {
            &[(896, 4), (1152, 4)]
        };
        for &(k, splits) in shapes {
            let w_base = block;
            let mut w = infr_testkit::synth_weight(dt, w_base + N * k, 17);
            // Whole words plus the tail a kernel's wide loads may round up into.
            w.resize(w.len().next_multiple_of(4) + 16, 0);
            let resident = be.alloc(w.len(), BufferUsage::Weights).unwrap();
            be.upload(resident.as_ref(), &w).unwrap();
            let arena = be.alloc(SLOT + w.len(), BufferUsage::Weights).unwrap();
            let mut staged = vec![0xA5u8; SLOT];
            staged.extend_from_slice(&w);
            be.upload(arena.as_ref(), &staged).unwrap();
            let x = infr_testkit::gen_f32(M * k, 5);
            let a = be.alloc(M * k * 4, BufferUsage::Activations).unwrap();
            be.upload(a.as_ref(), &infr_testkit::f32_bytes(&x)).unwrap();
            let mpad = M.div_ceil(64) * 64;
            for bn in crate::kernels::KQ_FMA_BN {
                if crate::kernels::native_gemm_kq_fma_shared_bytes(bn) > shared {
                    infr_testkit::note_skip(&format_args!("{dt:?} t{bn}: shared memory too small"));
                    continue;
                }
                for s in [1, splits] {
                    let run = |addr: u64| {
                        let c = be.alloc(mpad * N * 4, BufferUsage::Activations).unwrap();
                        let part = be
                            .alloc(s * mpad * N * 4, BufferUsage::Activations)
                            .unwrap();
                        let rec = be.recorder().unwrap();
                        if s == 1 {
                            rec.matmul_kq_fma_at(
                                dt,
                                bn,
                                a.as_ref(),
                                addr,
                                w_base,
                                c.as_ref(),
                                M,
                                k,
                                N,
                            );
                        } else {
                            rec.matmul_kq_fma_splitk_at(
                                dt,
                                bn,
                                a.as_ref(),
                                addr,
                                w_base,
                                part.as_ref(),
                                c.as_ref(),
                                M,
                                k,
                                N,
                                s,
                            );
                        }
                        rec.finish().unwrap();
                        download(c.as_ref(), M * N * 4)
                    };
                    let what = format!("{dt:?} t{bn} k={k} s={s}");
                    let first = run(resident.device_addr().unwrap());
                    assert!(
                        first.iter().any(|&b| b != 0),
                        "{what}: the GEMM left its output zero"
                    );
                    assert!(
                        first == run(resident.device_addr().unwrap()),
                        "{what}: two runs differ"
                    );
                    assert!(
                        first == run(arena.device_addr().unwrap() + SLOT as u64),
                        "{what}: the streamed weight's output differs from the resident one's"
                    );
                    ran += 1;
                }
            }
        }
    }
    assert!(ran > 0, "no GEMM ran");
}

/// The fused self-conditioning softmax GEMM (`native_gemm_fma_wide_f16_{t64,t128}_sc`,
/// `Op::SoftmaxLinear`) against an f64 CPU reference of `p = exp(x·t − max) / z` projected onto
/// the f16 weight, across both tile widths, direct and split-K dispatches, a partial last row
/// tile (`m = 65, 130`) and a 1-element temperature buffer; and no write past `ceil(m/64)*64`
/// rows.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn matmul_fma_wide_sc_matches_cpu() {
    let Some(be) = infr_testkit::gpu_or_skip(crate::VulkanBackend::new()) else {
        infr_testkit::note_skip(&"no Vulkan device");
        return;
    };
    let max_shared = be.caps().max_shared_memory_bytes;
    let mut ran = 0usize;

    for bn in crate::kernels::FMA_WIDE_BN {
        if crate::kernels::native_gemm_fma_wide_shared_bytes(bn) > max_shared
            || crate::kernels::native_gemm_fma_wide_sc_spv(bn).is_none()
        {
            continue;
        }
        for &(m, k, n, splits) in &[
            (65usize, 128usize, 128usize, 1usize),
            (130, 256, 256, 1),
            (130, 256, 128, 4),
            (512, 256, 256, 2),
        ] {
            let mut w_f32 = Vec::with_capacity(n * k);
            let mut w_bytes = Vec::with_capacity(n * k * 2);
            for i in 0..n * k {
                let raw = ((i as u32).wrapping_mul(2654435761) >> 16) as i16 as f32 / 65536.0;
                let h = half::f16::from_f32(raw);
                w_f32.push(h.to_f32());
                w_bytes.extend_from_slice(&h.to_le_bytes());
            }
            // f32 logits, and a `max`/`z` pair the CPU reference normalises the same rows with.
            let x: Vec<f32> = (0..m * k)
                .map(|i| ((i as f32) * 0.17).sin() * 3.0 - 0.03)
                .collect();
            let temp_inv = 1.25f32;
            let mut max = vec![0f32; m];
            let mut z = vec![0f32; m];
            for r in 0..m {
                let row = &x[r * k..(r + 1) * k];
                let mx = row
                    .iter()
                    .fold(f32::NEG_INFINITY, |a, &v| a.max(v * temp_inv));
                let sum: f64 = row
                    .iter()
                    .map(|&v| (f64::from(v) * f64::from(temp_inv) - f64::from(mx)).exp())
                    .sum();
                max[r] = mx;
                z[r] = sum as f32;
            }

            let x_buf = be.alloc(m * k * 4, BufferUsage::Activations).unwrap();
            be.upload(x_buf.as_ref(), bytemuck::cast_slice(&x)).unwrap();
            let max_buf = be.alloc(m * 4, BufferUsage::Activations).unwrap();
            be.upload(max_buf.as_ref(), bytemuck::cast_slice(&max))
                .unwrap();
            let z_buf = be.alloc(m * 4, BufferUsage::Activations).unwrap();
            be.upload(z_buf.as_ref(), bytemuck::cast_slice(&z)).unwrap();
            let sbuf = be.alloc(4, BufferUsage::Activations).unwrap();
            be.upload(sbuf.as_ref(), bytemuck::cast_slice(&[temp_inv]))
                .unwrap();
            let w_buf = be.alloc(w_bytes.len(), BufferUsage::Weights).unwrap();
            be.upload(w_buf.as_ref(), &w_bytes).unwrap();
            let w_addr = w_buf.device_addr().unwrap();

            let mpad = m.div_ceil(64) * 64;
            let sentinel = f32::from_bits(0xDEAD_BEEF);
            let init = vec![sentinel; (mpad + 1) * n];
            let out = be
                .alloc((mpad + 1) * n * 4, BufferUsage::Activations)
                .unwrap();
            be.upload(out.as_ref(), bytemuck::cast_slice(&init))
                .unwrap();
            let parts = (splits > 1).then(|| {
                be.alloc(splits * mpad * n * 4, BufferUsage::Activations)
                    .unwrap()
            });

            let rec = be.recorder().unwrap();
            if let Some(p) = &parts {
                rec.matmul_fma_wide_sc_splitk_at(
                    bn,
                    x_buf.as_ref(),
                    max_buf.as_ref(),
                    z_buf.as_ref(),
                    sbuf.as_ref(),
                    w_addr,
                    0,
                    p.as_ref(),
                    out.as_ref(),
                    m,
                    k,
                    n,
                    splits,
                );
            } else {
                rec.matmul_fma_wide_sc_at(
                    bn,
                    x_buf.as_ref(),
                    max_buf.as_ref(),
                    z_buf.as_ref(),
                    sbuf.as_ref(),
                    w_addr,
                    0,
                    out.as_ref(),
                    m,
                    k,
                    n,
                );
            }
            rec.finish().unwrap();

            let mut got = vec![0f32; (mpad + 1) * n];
            be.download(out.as_ref(), bytemuck::cast_slice_mut(&mut got))
                .unwrap();
            assert!(
                got[mpad * n..]
                    .iter()
                    .all(|v| v.to_bits() == sentinel.to_bits()),
                "t{bn} m={m} k={k} n={n} splits={splits}: wrote past mpad={mpad}"
            );
            for r in 0..m {
                let p_row: Vec<f64> = (0..k)
                    .map(|v| {
                        (f64::from(x[r * k + v]) * f64::from(temp_inv) - f64::from(max[r])).exp()
                            / f64::from(z[r])
                    })
                    .collect();
                for o in 0..n {
                    let cpu: f64 = w_f32[o * k..(o + 1) * k]
                        .iter()
                        .zip(&p_row)
                        .map(|(&w, &p)| f64::from(w) * p)
                        .sum();
                    let g = got[r * n + o];
                    assert!(
                        g.is_finite() && (f64::from(g) - cpu).abs() < 1e-4 + 1e-4 * cpu.abs(),
                        "t{bn} m={m} k={k} n={n} splits={splits} at ({r},{o}): gpu={g} cpu={cpu}"
                    );
                }
            }
            ran += 1;
        }
    }
    assert!(ran > 0, "no fused softmax build fit device shared memory");
}
