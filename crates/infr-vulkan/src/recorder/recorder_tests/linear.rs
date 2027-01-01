//! The GEMV and projection-GEMM shape picks.

use super::*;

/// The multi-row and streamed `Linear+Add` paths select their `-DUSE_RES` builds: the int8
/// multi-row GEMVs across every row band (decode, narrow, default and m16), the f32 dequant
/// multi-row GEMV, and the dense mmq / fma prefill GEMMs. A streamed weight takes the same
/// `_at` recorders through its slot address, so the build selection is identical.
#[test]
fn fused_add_residual_builds_are_selected_for_multi_row_and_streamed_shapes() {
    use crate::recorder::{MmvO4, mmv_mrow_variant};
    use infr_core::DType;
    let o4 = MmvO4 {
        max_in_f: 0,
        all_widths: true,
        m4: true,
        q4k_packed_meta: false,
        m1_decode: false,
    };
    for rows in [2usize, 4, 8, 9, 16] {
        let (name, _, _) = mmv_mrow_variant(DType::Q4K, rows, 256, true, o4)
            .unwrap_or_else(|| panic!("no residual mrow build for rows={rows}"));
        assert!(
            name.ends_with("_res"),
            "rows={rows} picked non-residual {name}"
        );
    }
    for dt in [DType::Q4K, DType::Q8_0, DType::Tq2_0, DType::Iq2S] {
        let (name, _) = crate::kernels::native_mrow_spv(dt, true)
            .unwrap_or_else(|| panic!("no residual native mrow build for {dt:?}"));
        assert!(name.ends_with("_res"), "{dt:?}: {name}");
        let (name, _) = crate::kernels::native_mrow_m16_spv(dt, true)
            .unwrap_or_else(|| panic!("no residual native mrow m16 build for {dt:?}"));
        assert!(name.ends_with("_m16_res"), "{dt:?}: {name}");
    }
    for dt in [DType::Q4K, DType::Q8_0] {
        let (name, _) = crate::kernels::native_mmv_mrow_variant_spv(dt, false, false, true)
            .unwrap_or_else(|| panic!("no residual int8 mrow build for {dt:?}"));
        assert!(name.ends_with("_res"), "{dt:?}: {name}");
        let (name, _) = crate::kernels::native_mmv_mrow_m16_spv(dt, true)
            .unwrap_or_else(|| panic!("no residual m16 build for {dt:?}"));
        assert!(name.ends_with("_m16_res"), "{dt:?}: {name}");
        let (name, _) = crate::kernels::native_gemm_mmq_dense_spv(dt, true)
            .unwrap_or_else(|| panic!("no residual dense mmq build for {dt:?}"));
        assert!(name.ends_with("_res"), "{dt:?}: {name}");
    }
    for dt in [DType::F16, DType::Bf16, DType::F32] {
        let (name, _) = crate::kernels::native_gemm_fma_spv(dt, true)
            .unwrap_or_else(|| panic!("no residual fma build for {dt:?}"));
        assert!(name.ends_with("_res"), "{dt:?}: {name}");
        for bn in crate::kernels::FMA_WIDE_BN {
            let (name, _) = crate::kernels::native_gemm_fma_wide_spv(dt, bn, true)
                .unwrap_or_else(|| panic!("no residual wide fma build for {dt:?} bn={bn}"));
            assert!(name.ends_with("_res"), "{dt:?} bn={bn}: {name}");
        }
    }
    for warps in [1usize, 2, 4] {
        let (name, _) = crate::recorder::exl3::exl3_mmv_mrow_spv(warps, true)
            .unwrap_or_else(|| panic!("no residual exl3 mrow build for warps={warps}"));
        assert!(name.ends_with("_res"), "warps={warps}: {name}");
    }
}

/// The GEMV and projection-GEMM shape picks read their tuning parameters: at the defaults they
/// pick what the hardcoded thresholds did, and an override moves the pick.
#[test]
fn gemv_and_proj_shape_picks_follow_tuning() {
    use crate::tuning::tests::{fixture_tuning, fixture_tuning_env};
    use infr_core::DType::Q6K;
    let def = fixture_tuning("unknown");
    let tuned = |tune: &str| fixture_tuning_env("unknown", &[("INFR_TUNE", tune)]);

    // `gemm_proj.warp_min_m`: 768 rows by default, and the output must be whole 256 tiles.
    assert!(gemm_proj_warp(&def, 768, 4096));
    assert!(!gemm_proj_warp(&def, 767, 4096));
    assert!(!gemm_proj_warp(&def, 768, 4160));
    let proj = tuned("gemm_proj.warp_min_m=256");
    assert!(gemm_proj_warp(&proj, 256, 4096));
    assert!(!gemm_proj_warp(&proj, 255, 4096));

    // `gemv_kq_fma.rows` / `min_wg_per_cu`: at in_f = 768 a 4-row workgroup runs 3 k-items
    // over 8 slots and an 8-row one 6, so 8 rows fill the pass better wherever the grid
    // leaves enough workgroups per CU.
    assert_eq!(kq_fma_gemv_rows(&def, 16, 768, 4096), 8);
    // 512 outputs → 64 eight-row workgroups, under 4 per CU on 32 CUs.
    assert_eq!(kq_fma_gemv_rows(&def, 32, 768, 512), 4);
    let wg2 = tuned("gemv_kq_fma.min_wg_per_cu=2");
    assert_eq!(kq_fma_gemv_rows(&wg2, 32, 768, 512), 8);
    assert_eq!(
        kq_fma_gemv_rows(&tuned("gemv_kq_fma.rows=4"), 16, 768, 4096),
        4
    );
    assert_eq!(
        kq_fma_gemv_rows(&tuned("gemv_kq_fma.rows=8"), 32, 768, 512),
        8
    );

    // `gemv_f32.mo_tpo_log2`: 6 for rows of 512+ floats, 5 below, unless pinned.
    assert_eq!(f32_mo_tpo_log2(&def, 512), 6);
    assert_eq!(f32_mo_tpo_log2(&def, 508), 5);
    assert_eq!(f32_mo_tpo_log2(&tuned("gemv_f32.mo_tpo_log2=7"), 512), 7);
    assert_eq!(f32_mo_tpo_log2(&tuned("gemv_f32.mo_tpo_log2=4"), 508), 4);

    // `gemv_id_sg.{min_out, max_out, rows}` govern the expert route on their own: the dense
    // band's parameters no longer move it.
    assert_eq!(native_id_sg_choice(Q6K, 4096, 2048, &def), Some(2));
    assert_eq!(
        native_id_sg_choice(infr_core::DType::Mxfp4, 2880, 2880, &def),
        Some(2)
    );
    assert_eq!(native_id_sg_choice(Q6K, 4096, 1024, &def), None);
    assert_eq!(native_id_sg_choice(Q6K, 4096, 16384, &def), None);
    let id = tuned("gemv_id_sg.min_out=512,gemv_id_sg.max_out=16384,gemv_id_sg.rows=4");
    assert_eq!(native_id_sg_choice(Q6K, 4096, 1024, &id), Some(4));
    assert_eq!(native_id_sg_choice(Q6K, 4096, 16384, &id), Some(4));
    let dense = tuned("gemv_sg.min_out=512,gemv_sg.rows=4");
    assert_eq!(native_id_sg_choice(Q6K, 4096, 1024, &dense), None);
    assert_eq!(native_id_sg_choice(Q6K, 4096, 2048, &dense), Some(2));

    // `gemv_f32.mrow` and `gemv_f32.v4`: default to on, and disabling either moves the pick.
    assert_eq!(f32_gemv_kernel_name(&def, 1, 128), "native_gemv_f32_mo");
    assert_eq!(
        f32_gemv_kernel_name(&def, 4, 128),
        "native_gemv_f32_mrow4_v4"
    );
    assert_eq!(
        f32_gemv_kernel_name(&def, 8, 128),
        "native_gemv_f32_mrow8_v4"
    );
    assert_eq!(
        f32_gemv_kernel_name(&tuned("gemv_f32.v4=false"), 1, 128),
        "native_gemv_f32"
    );
    assert_eq!(
        f32_gemv_kernel_name(&tuned("gemv_f32.v4=false"), 8, 128),
        "native_gemv_f32_mrow8"
    );
    assert_eq!(
        f32_gemv_kernel_name(&tuned("gemv_f32.mrow=false"), 4, 128),
        "native_gemv_f32"
    );
    assert_eq!(
        f32_gemv_kernel_name(&tuned("gemv_f32.mrow=false,gemv_f32.v4=false"), 8, 128),
        "native_gemv_f32"
    );
}

/// Each entry whose shader keeps a slot per activation row, or reads an expert's weights as words,
/// refuses a dispatch past that limit, before anything is dispatched.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn entries_refuse_a_dispatch_past_the_shader_limits() {
    use infr_core::DType;
    let be = be_with(|_| {});
    let buf = || be.alloc(1 << 16, BufferUsage::KvCache).unwrap();
    let (x, w, y, ids, aux) = (buf(), buf(), buf(), buf(), buf());
    let (x, w, y, ids, aux) = (
        x.as_ref(),
        w.as_ref(),
        y.as_ref(),
        ids.as_ref(),
        aux.as_ref(),
    );
    let addr = w.device_addr().unwrap();
    let (k, n) = (32usize, 64);
    let rec = be.recorder().unwrap();
    let entries: Vec<Refusal> = vec![
        (
            "linear_native_mrow_at",
            format!("rows={}", GEMV_MROW_ROWS + 1),
            Box::new(|| {
                let rows = GEMV_MROW_ROWS + 1;
                rec.linear_native_mrow_at(DType::Bf16, addr, 0, x, None, y, rows, k, n)
            }),
        ),
        (
            "linear_native_mrow_at",
            format!("rows={}", GEMV_MROW_M16_ROWS + 1),
            Box::new(|| {
                let rows = GEMV_MROW_M16_ROWS + 1;
                rec.linear_native_mrow_at(DType::Q8_0, addr, 0, x, None, y, rows, k, n)
            }),
        ),
        (
            "linear_native_mrow_at",
            format!("rows={}", GEMV_MROW_M16_ROWS + 1),
            Box::new(|| {
                let rows = GEMV_MROW_M16_ROWS + 1;
                rec.linear_native_mrow_at(DType::F16, addr, 0, x, None, y, rows, k, n)
            }),
        ),
        (
            "linear_mmv_mrow_at",
            format!("rows={}", MMV_MROW_M16_ROWS + 1),
            Box::new(|| {
                let rows = MMV_MROW_M16_ROWS + 1;
                rec.linear_mmv_mrow_at(DType::Q4K, addr, 0, x, aux, aux, None, y, rows, k, n)
            }),
        ),
        (
            "linear_mmv_mrow_fuseq_at",
            format!("rows={}", MMV_MROW_M4_ROWS + 1),
            Box::new(|| {
                let rows = MMV_MROW_M4_ROWS + 1;
                rec.linear_mmv_mrow_fuseq_at(DType::Q4K, addr, 0, x, None, y, rows, k, n)
            }),
        ),
        (
            "linear_mmv_mrow_fuseq_at",
            "fused residual is decode-only (got rows=2)".into(),
            Box::new(|| rec.linear_mmv_mrow_fuseq_at(DType::Q4K, addr, 0, x, Some(x), y, 2, k, n)),
        ),
        (
            "matmul_mmq_experts",
            "not a multiple of 4".into(),
            Box::new(|| {
                rec.matmul_mmq_experts(
                    DType::Q8_0,
                    "test",
                    x,
                    aux,
                    None,
                    w,
                    0,
                    k,
                    aux,
                    aux,
                    y,
                    1,
                    k,
                    n,
                    1,
                    1,
                );
                raise_recording_error(&rec);
            }),
        ),
        (
            "linear_native_id",
            "not a multiple of 4".into(),
            Box::new(|| {
                rec.linear_native_id(DType::Q8_0, w, ids, 0, k, x, y, 1, k, n);
                raise_recording_error(&rec);
            }),
        ),
        (
            "linear_native_id_multi",
            "not a multiple of 4".into(),
            Box::new(|| {
                rec.linear_native_id_multi(DType::Q8_0, w, ids, 1, k, x, false, y, k, n, 1);
                raise_recording_error(&rec);
            }),
        ),
        (
            "linear_mmv_id_multi_q4k",
            format!("expert stride {k}"),
            Box::new(|| {
                rec.linear_mmv_id_multi_q4k(w, x, aux, aux, ids, 1, k, y, k, n);
                raise_recording_error(&rec);
            }),
        ),
    ];
    assert_each_refuses(&entries);
    drop(entries);
    rec.finish().unwrap();
}

/// Run `call` on bindings of the `lens` bytes, then once more with each in turn four bytes
/// short: the first records and runs, and each other fails the recording naming the short one.
fn assert_refuses_each_short<const N: usize>(
    be: &VulkanBackend,
    kernel: &str,
    lens: [(&str, usize); N],
    call: impl Fn(&Recorder, [&dyn Buffer; N]),
) {
    for short in std::iter::once(None).chain((0..N).map(Some)) {
        let bufs: [_; N] = std::array::from_fn(|i| {
            let len = lens[i].1 - if short == Some(i) { 4 } else { 0 };
            be.alloc(len, BufferUsage::Activations).unwrap()
        });
        let rec = be.recorder().unwrap();
        call(&rec, bufs.each_ref().map(|b| b.as_ref()));
        let Some(i) = short else {
            rec.finish().unwrap();
            continue;
        };
        let (what, need) = lens[i];
        let err = rec
            .finish()
            .expect_err(&format!("{kernel}: dispatched past a short `{what}`"))
            .to_string();
        let says = format!(
            "{kernel}: `{what}` holds {} bytes and the dispatch takes {need}",
            need - 4
        );
        assert!(err.contains(&says), "{err}");
    }
}

/// Each expert GEMV entry holds every binding to the bytes its dispatch reads or writes. The
/// sizes are written out here, so a wrong figure in the recorder fails too.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn expert_gemv_entries_refuse_each_short_binding() {
    use infr_core::DType;
    let be = be_with(|_| {});
    let (in_f, out_f, rows, n_used) = (256usize, 4usize, 2usize, 2usize);
    // All zero, as are the activations, ids and LUT: every dispatch reads expert 0.
    let arena = be.alloc(1 << 14, BufferUsage::Weights).unwrap();
    let addr = arena.device_addr().unwrap();
    let q8_stride = (in_f * out_f / 32 * 34) as u32;
    let q4k_stride = (in_f * out_f / 256 * 144) as u32;
    // One row of f32 activations in and out.
    let (x1, y1) = (in_f * 4, out_f * 4);

    assert_refuses_each_short(
        &be,
        "linear_native_id_at",
        [("ids", 2 * 4), ("x", rows * x1), ("y", rows * y1)],
        |rec, [ids, x, y]| {
            rec.linear_native_id_at(
                DType::Q8_0,
                addr,
                q8_stride,
                ids,
                1,
                x,
                y,
                rows,
                in_f,
                out_f,
            )
        },
    );
    assert_refuses_each_short(
        &be,
        "linear_native_id_multi_at",
        [
            ("ids", rows * n_used * 4),
            ("x", rows * n_used * x1),
            ("y", rows * n_used * y1),
        ],
        |rec, [ids, x, y]| {
            rec.linear_native_id_multi_at(
                DType::Q8_0,
                addr,
                q8_stride,
                ids,
                n_used,
                x,
                true,
                y,
                in_f,
                out_f,
                rows,
            )
        },
    );
    assert_refuses_each_short(
        &be,
        "linear_native_id_paged",
        [
            ("ids", 2 * 4),
            ("x", rows * x1),
            ("y", rows * y1),
            ("lut", 2 * 4),
        ],
        |rec, [ids, x, y, lut]| {
            rec.linear_native_id_paged(
                DType::Q8_0,
                addr,
                q8_stride,
                lut,
                ids,
                1,
                1,
                x,
                y,
                rows,
                in_f,
                out_f,
            )
        },
    );
    assert_refuses_each_short(
        &be,
        "linear_native_id_multi_paged",
        [
            ("ids", rows * n_used * 4),
            ("x", rows * x1),
            ("y", rows * n_used * y1),
            ("lut", 2 * 4),
        ],
        |rec, [ids, x, y, lut]| {
            rec.linear_native_id_multi_paged(
                DType::Q8_0,
                addr,
                q8_stride,
                lut,
                ids,
                n_used,
                1,
                x,
                false,
                y,
                in_f,
                out_f,
                rows,
            )
        },
    );
    // One row: the int8 activation, two f16 figures a 32-element block, the ids and the output.
    assert_refuses_each_short(
        &be,
        "linear_mmv_id_multi_q4k_at",
        [
            ("qa", in_f),
            ("dact", in_f / 32 * 2),
            ("sact", in_f / 32 * 2),
            ("ids", n_used * 4),
            ("y", n_used * y1),
        ],
        |rec, [qa, dact, sact, ids, y]| {
            rec.linear_mmv_id_multi_q4k_at(
                addr, q4k_stride, qa, dact, sact, ids, n_used, y, in_f, out_f,
            )
        },
    );
}

/// The row-tile int8 GEMV (`native_mmv_mrow.comp`'s `-DROW_TILES`) writes the same bits from a grid
/// `dispatch_wide` split in two dimensions as from the flat one, every row of the output, and
/// nothing past it: at whole row tiles and a short last one, and at an odd output count, whose last
/// workgroup of each tile has one output. The two-code twin (`-DACT_LO`) is held to the same.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn row_tiles_gemv_split_grid_matches_unsplit() {
    use infr_core::DType;
    const SPLIT_AT: u32 = 5;
    const GUARD: usize = 64;
    const IN_F: usize = 1024;
    const NBLK: usize = IN_F / 32;
    let be = be_with(|_| {});
    if !be.caps().i8_dot {
        infr_testkit::note_skip(&"the row-tile int8 GEMV: no int8 dot");
        return;
    }
    let sentinel = f32::from_bits(0xDEAD_BEEF);
    let up = |bytes: &[u8], usage| {
        let b = be.alloc(bytes.len(), usage).unwrap();
        be.upload(b.as_ref(), bytes).unwrap();
        b
    };
    for (m, out_f) in [(48usize, 16usize), (33, 16), (45, 15)] {
        // A Q8_0 block: an f16 scale, then 32 signed codes, none of them alike along a row.
        let w: Vec<u8> = (0..out_f * NBLK)
            .flat_map(|b| {
                let d = half::f16::from_f32(0.01 + 0.0003 * (b % 41) as f32).to_le_bytes();
                d.into_iter()
                    .chain((0..32).map(move |j| ((b * 7 + j * 13) % 255) as u8))
            })
            .collect();
        let w = up(&crate::linear::pad_to_u32_align(&w), BufferUsage::Weights);
        let qa: Vec<u8> = (0..m * IN_F)
            .map(|i| ((i * 31 + i / IN_F) % 251) as u8)
            .collect();
        let dact: Vec<u8> = (0..m * NBLK)
            .flat_map(|i| half::f16::from_f32(0.02 + 0.0007 * (i % 53) as f32).to_le_bytes())
            .collect();
        let (qa, dact) = (
            up(&qa, BufferUsage::Activations),
            up(&dact, BufferUsage::Activations),
        );
        // Q8_0 has no minimum term, so the block sums do not enter.
        let sact = up(&vec![0u8; m * NBLK * 2], BufferUsage::Activations);
        let run = |two_codes: bool, split: Option<u32>| {
            let y = up(
                bytemuck::cast_slice(&vec![sentinel; m * out_f + GUARD]),
                BufferUsage::Activations,
            );
            let (n_split, _) = record_counting_grids(&be, split, |rec| {
                // Any codes do as second codes here: the first ones again.
                let codes = if two_codes {
                    RowTileCodes::Two { qlo: qa.as_ref() }
                } else {
                    RowTileCodes::One {
                        sact: sact.as_ref(),
                    }
                };
                rec.linear_mmv_mrow_row_tiles_at(
                    DType::Q8_0,
                    codes,
                    w.device_addr().unwrap(),
                    0,
                    qa.as_ref(),
                    dact.as_ref(),
                    y.as_ref(),
                    m,
                    IN_F,
                    out_f,
                );
            });
            assert_eq!(n_split, u32::from(split.is_some()), "m={m} out_f={out_f}");
            let bits: Vec<u32> = download_f32(&be, y.as_ref(), m * out_f + GUARD)
                .iter()
                .map(|v| v.to_bits())
                .collect();
            let (body, guard) = bits.split_at(m * out_f);
            assert!(
                guard.iter().all(|&b| b == sentinel.to_bits()),
                "m={m} out_f={out_f} split={split:?}: wrote past the output"
            );
            assert!(
                body.iter()
                    .all(|&b| b != sentinel.to_bits() && f32::from_bits(b).is_finite()),
                "m={m} out_f={out_f} split={split:?}: an element was not written"
            );
            body.to_vec()
        };
        let [one, two] = [false, true].map(|two_codes| {
            let flat = run(two_codes, None);
            assert!(
                flat == run(two_codes, Some(SPLIT_AT)),
                "m={m} out_f={out_f} two_codes={two_codes}: the split grid wrote different bits"
            );
            flat
        });
        assert!(
            one != two,
            "m={m} out_f={out_f}: the second codes add nothing"
        );
    }
}
