//! The non-coopmat flash (`nc_fa`) prefill attention.

use super::*;

/// The shapes the `attn_nc_fa` tests run: causal / windowed / ring-wrapped / GQA configs on
/// every HD_MAX build.
const NC_FA_SHAPES: &[NcFaShape] = &[
    // causal, GQA, rows not a tile multiple (pad-row guards), hd128 build
    (100, 160, 4, 2, 128, 0, 0.0, None),
    // multi-block kv, qwen3-shaped
    (448, 2000, 16, 8, 128, 0, 0.0, None),
    // sliding window on a full-context cache + non-default scale (gemma4 pushes 1.0)
    (100, 300, 4, 2, 128, 64, 1.0, None),
    // hd=64 (BK tail guards: hd < the build's HD_MAX)
    (80, 300, 9, 3, 64, 0, 0.0, None),
    // Head dims off the 64-dim V chunk, hd128 build: 96 leaves the second V chunk half
    // full; 80 leaves a partial QK chunk as well, here windowed.
    (100, 300, 4, 2, 96, 0, 0.0, None),
    (100, 300, 4, 1, 80, 64, 0.0, None),
    // hd256 build at 192: the build's last V chunk lies wholly past the head and is skipped.
    (96, 288, 8, 4, 192, 0, 0.0, None),
    // hd256 build, windowed (gemma4 SWA shape)
    (96, 400, 8, 4, 256, 128, 1.0, None),
    // hd512 build (BM=16 tile)
    (70, 200, 2, 1, 512, 0, 0.0, None),
    // RING cache wrapped past capacity (kv_len > ring rows): window 64, ring 192 —
    // union span (kvend - first tile's window base) = 163 <= 192, the runner's invariant
    (100, 260, 4, 2, 128, 64, 0.0, Some(192)),
    // ring + hd256 + gemma scale
    (96, 288, 8, 4, 256, 96, 1.0, Some(192)),
    // gemma-4-12b mid-prefill ubatch chunk, EXACT runner shapes (INFR_UBATCH=256): SWA layer
    // (hd 256, window 1024, ring = round64(window+ubatch) = 1280, wrapped: kv_len 1536)…
    (256, 1536, 16, 8, 256, 1024, 1.0, Some(1280)),
    // …and the paired global layer (hd 512, BM=16 build, full-context cache, deep pos)
    (256, 1536, 16, 1, 512, 0, 1.0, None),
    // GQA-shared tiles (`attn_nc_fa.gqa_heads`). Four heads per kv head, rows a multiple of
    // neither 8 nor 16 and kv_len of no 64-key block
    (100, 300, 8, 2, 128, 0, 0.0, None),
    // four heads per kv head, windowed: the window base of a 16- or 8-row tile differs from
    // the one-head 32-row tile's, so the block start must come from the latter
    (130, 700, 8, 2, 128, 50, 0.0, None),
    // four heads per kv head on a wrapped ring
    (100, 260, 8, 2, 128, 64, 0.0, Some(192)),
    // hd256 build, four heads per kv head, windowed on a wrapped ring: window + rows = 224
    // <= 256 ring rows, so no row's window reaches a recycled row (the runner's invariant)
    (96, 400, 8, 2, 256, 128, 1.0, Some(256)),
    // hd512 build (BM=16: 4- and 8-row tiles), four heads per kv head, windowed
    (37, 211, 4, 1, 512, 48, 1.0, None),
    // six heads per kv head (gqa_heads 4 narrows to 2), a short partial tile
    (21, 333, 12, 2, 64, 0, 0.0, None),
    // MHA: every gqa_heads value narrows to 1
    (50, 130, 4, 4, 128, 0, 0.0, None),
];

/// A backend opened from the test environment with `attn_nc_fa.pv_unroll8` forced to
/// `pv_unroll8` and `attn_nc_fa.gqa_heads` to `gqa_heads`, at `attn_nc_fa.rows` 32.
fn nc_fa_backend(pv_unroll8: bool, gqa_heads: usize) -> VulkanBackend {
    nc_fa_backend_rows(pv_unroll8, gqa_heads, 32)
}

/// [`nc_fa_backend`] with `attn_nc_fa.rows` forced to `rows`.
fn nc_fa_backend_rows(pv_unroll8: bool, gqa_heads: usize, rows: usize) -> VulkanBackend {
    let gqa = gqa_heads.to_string();
    let rows_s = rows.to_string();
    let cfg = infr_testkit::gpu_env::env_config_with_tune(&[
        (
            "attn_nc_fa.pv_unroll8",
            if pv_unroll8 { "true" } else { "false" },
        ),
        ("attn_nc_fa.gqa_heads", gqa.as_str()),
        ("attn_nc_fa.rows", rows_s.as_str()),
    ]);
    let be = VulkanBackend::new_with(std::sync::Arc::new(cfg)).unwrap();
    assert_eq!(be.tuning().attn_nc_fa_pv_unroll8, pv_unroll8);
    assert_eq!(be.tuning().attn_nc_fa_gqa_heads, gqa_heads);
    assert_eq!(be.tuning().attn_nc_fa_rows, rows);
    be
}

/// Whether `be`'s device holds the 64-row `attn_nc_fa` builds' shared memory; says so when not,
/// for the tests that need those builds to skip.
fn nc_fa_rows64_fits(be: &VulkanBackend) -> bool {
    let fits = be.max_shared_memory_bytes() >= crate::kernels::NC_FA_ROWS64_SHARED_BYTES;
    if !fits {
        infr_testkit::note_skip(&format_args!(
            "the device has {} B of shared memory, the 64-row attn_nc_fa builds need {} B",
            be.max_shared_memory_bytes(),
            crate::kernels::NC_FA_ROWS64_SHARED_BYTES
        ));
    }
    fits
}

/// The `attn_nc_fa` builds `be` has created, sorted.
fn nc_fa_built(be: &VulkanBackend) -> Vec<&'static str> {
    let mut v: Vec<&str> = be
        .shared
        .kernels
        .lock()
        .unwrap()
        .keys()
        .copied()
        .filter(|n| n.starts_with("attn_nc_fa"))
        .collect();
    v.sort_unstable();
    v
}

/// The kernels that take a hyperbolic tangent (`safe_tanh.glsl`) stay finite and match the
/// host at gate and logit values far past tanh's saturation: the fused GeGLU
/// (`gelu_mul_fused`), the strided GeGLU (`gelu_mul_off`, `silu_mul.comp -DGELU`) and the
/// logit softcap. A driver whose `tanh` overflows for a large argument fails it without the
/// clamp. The E2B gate (`e2b_gate.comp`) is not driven: it reads its weight through a
/// resident arena this test does not build, and it calls the same helper on the same GELU
/// expression.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn safe_tanh_saturates_like_tanh() {
    let be = VulkanBackend::new_with(std::sync::Arc::new(crate::test_config())).unwrap();
    let g = [
        0.0f32, 1.0, -1.0, 5.0, 9.0, 12.0, 16.8, -16.8, 30.0, -30.0, 100.0, -100.0,
    ];
    let n = g.len();
    let gelu = |x: f32| 0.5 * x * (1.0 + (0.797_884_6f32 * (x + 0.044715 * x * x * x)).tanh());
    let read = |y: &dyn Buffer| -> Vec<f32> {
        let mut bytes = vec![0u8; n * 4];
        be.download(y, &mut bytes).unwrap();
        bytemuck::cast_slice(&bytes).to_vec()
    };
    let check = |name: &str, got: &[f32], want: &[f32]| {
        for ((x, a), b) in g.iter().zip(got).zip(want) {
            assert!(a.is_finite(), "{name} at {x}: non-finite {a}");
            let err = (a - b).abs() / b.abs().max(1.0);
            assert!(err < 1e-5, "{name} at {x}: GPU {a}, host {b}");
        }
    };
    let want_gelu: Vec<f32> = g.iter().map(|&x| gelu(x)).collect();

    // Fused GeGLU over gate||up, up = 1.
    let mut gu = g.to_vec();
    gu.extend(std::iter::repeat_n(1.0f32, n));
    let gu = upf32(&be, &gu);
    let y = be.alloc(n * 4, BufferUsage::Readback).unwrap();
    let rec = be.recorder().unwrap();
    rec.gelu_mul_fused(gu.as_ref(), y.as_ref(), 1, n, None);
    rec.finish().unwrap();
    check("gelu_mul_fused", &read(y.as_ref()), &want_gelu);

    // Strided GeGLU over separate gate and up buffers, read flat.
    let gate = upf32(&be, &g);
    let up = upf32(&be, &vec![1.0f32; n]);
    let y = be.alloc(n * 4, BufferUsage::Readback).unwrap();
    let rec = be.recorder().unwrap();
    rec.gelu_mul_off(gate.as_ref(), up.as_ref(), 0, 0, n, 0, 0, 0, y.as_ref(), n);
    rec.finish().unwrap();
    check("gelu_mul_off", &read(y.as_ref()), &want_gelu);

    // Softcap: cap = 1 puts the tanh argument at the values themselves.
    let x = upf32(&be, &g);
    let y = be.alloc(n * 4, BufferUsage::Readback).unwrap();
    let rec = be.recorder().unwrap();
    rec.softcap(x.as_ref(), y.as_ref(), 1.0, n);
    rec.finish().unwrap();
    let want_cap: Vec<f32> = g.iter().map(|x| x.tanh()).collect();
    check("softcap", &read(y.as_ref()), &want_cap);
}

/// Non-coopmat fma flash prefill (`attn_nc_fa`): host-reference parity over
/// [`NC_FA_SHAPES`], in both P·V loop shapes (`attn_nc_fa.pv_unroll8` on and off) and at
/// every `attn_nc_fa.gqa_heads`, PLUS same-dispatch-3x bitwise determinism (the mmq
/// barrier-race lesson — goldens can't catch intra-dispatch races). Runs on any GPU: the
/// kernel uses no coopmat and no subgroup ops.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn attention_prefill_nc_fa_matches_cpu() {
    // Every configuration sees the same inputs, so each shape's host reference is computed
    // once and checked against all of them.
    let backends: Vec<VulkanBackend> = [true, false]
        .into_iter()
        .flat_map(|pv_unroll8| [1, 2, 4].map(|gqa_heads| nc_fa_backend(pv_unroll8, gqa_heads)))
        .collect();
    for &shape in NC_FA_SHAPES {
        let (q_len, kv_len, nh, nkv, hd, window, scale, _) = shape;
        let (q, k, v) = nc_fa_inputs(shape);
        let want = attn_kv_cpu(
            &q,
            &k,
            &v,
            q_len,
            nh,
            nkv,
            hd,
            kv_len - q_len,
            window,
            scale,
        );
        for be in &backends {
            run_attn_nc_fa(be, shape, (&q, &k, &v), &want);
        }
    }
}

/// GQA-shared tiles (`attn_nc_fa.gqa_heads` 2 and 4, the `_g2`/`_g4` builds) agree with the
/// one-head tiles bit for bit on one device and one input, over every shape in
/// [`NC_FA_SHAPES`] (partial tiles, kv lengths off the 64-key block, windows, wrapped rings,
/// every head-dim build, two to sixteen heads per kv head and MHA), in both P·V loop shapes.
/// Each row's sums run in the same order in both, and the shared tile walks the one-head
/// tile's key blocks, so no tolerance is owed. It also checks which builds ran: a shape whose
/// heads per kv head the count does not divide narrows it (`kernels::attn_gqa_heads`).
#[test]
#[ignore = "requires a Vulkan GPU"]
fn attention_prefill_nc_fa_gqa_is_bit_identical() {
    for pv_unroll8 in [true, false] {
        let one = nc_fa_backend(pv_unroll8, 1);
        for gqa_heads in [2, 4] {
            let shared = nc_fa_backend(pv_unroll8, gqa_heads);
            for &shape in NC_FA_SHAPES {
                let (q, k, v) = nc_fa_inputs(shape);
                let want = nc_fa_dispatch(&one, shape, &q, &k, &v, 1).remove(0);
                let got = nc_fa_dispatch(&shared, shape, &q, &k, &v, 1).remove(0);
                let mismatch = got
                    .iter()
                    .zip(&want)
                    .position(|(a, b)| a.to_bits() != b.to_bits());
                let ndiff = got
                    .iter()
                    .zip(&want)
                    .filter(|(a, b)| a.to_bits() != b.to_bits())
                    .count();
                assert_eq!(
                    mismatch,
                    None,
                    "attn_nc_fa {shape:?} pv_unroll8={pv_unroll8}: gqa_heads={gqa_heads} \
                     differs from 1 at element {mismatch:?} ({ndiff} of {} differ)",
                    got.len()
                );
            }
            // Every head-dim ceiling ran in its GQA build, some shape fell back to the one-head
            // build, and with 4 some shape narrowed to 2.
            let built = nc_fa_built(&shared);
            let suffix = format!("_g{gqa_heads}");
            let pv = if pv_unroll8 { "" } else { "_pvfull" };
            for ceil in [128, 256, 512] {
                let name = format!("attn_nc_fa_hd{ceil}{pv}{suffix}");
                assert!(
                    built.contains(&name.as_str()),
                    "gqa_heads={gqa_heads}: {name} never ran: {built:?}"
                );
            }
            assert!(
                built.iter().any(|n| !n.contains("_g")),
                "gqa_heads={gqa_heads}: no shape fell back to the one-head build: {built:?}"
            );
            if gqa_heads == 4 {
                assert!(
                    built.iter().any(|n| n.ends_with("_g2")),
                    "gqa_heads=4: no shape narrowed to 2: {built:?}"
                );
            }
        }
        assert!(nc_fa_built(&one).iter().all(|n| !n.contains("_g")));
    }
}

/// Shapes the 64-row tile adds to [`NC_FA_SHAPES`]: a windowed layer whose tiles sit deep in
/// the context, where the block start moves from tile to tile (two heads per kv head, rows a
/// multiple of neither 32 nor 64, kv_len off the 64-key block), an hd256 prompt off every
/// boundary, and a wrapped ring with four heads per kv head and a window below the tile.
const NC_FA_ROWS64_SHAPES: &[NcFaShape] = &[
    (300, 900, 8, 4, 128, 100, 0.0, None),
    (97, 777, 4, 2, 256, 0, 0.0, None),
    (200, 1000, 8, 2, 128, 33, 1.0, Some(320)),
];

/// The 64-row tile (`attn_nc_fa.rows = 64`, the `_r64` builds) agrees with the 32-row tile bit
/// for bit on one device and one input, over every shape in [`NC_FA_SHAPES`] and
/// [`NC_FA_ROWS64_SHAPES`] (partial tiles, kv lengths crossing the 64-key block, windows deep
/// in the context, wrapped rings, every head dim, g1 narrowing and MHA) at `gqa_heads` 2 and
/// 4, in both P·V loop shapes. Each row's QK, softmax and PV sums run in the same order and its
/// blocks start where the one-head tile's do, so no tolerance is owed. It also checks the
/// 64-row builds ran for the shapes that take them, and no 32-row backend ran one.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn attention_prefill_nc_fa_rows64_is_bit_identical() {
    if !nc_fa_rows64_fits(&VulkanBackend::new().unwrap()) {
        return;
    }
    for pv_unroll8 in [true, false] {
        for gqa_heads in [2, 4] {
            let rows32 = nc_fa_backend_rows(pv_unroll8, gqa_heads, 32);
            let rows64 = nc_fa_backend_rows(pv_unroll8, gqa_heads, 64);
            for &shape in NC_FA_SHAPES.iter().chain(NC_FA_ROWS64_SHAPES) {
                let (q, k, v) = nc_fa_inputs(shape);
                let want = nc_fa_dispatch(&rows32, shape, &q, &k, &v, 1).remove(0);
                let got = nc_fa_dispatch(&rows64, shape, &q, &k, &v, 1).remove(0);
                let mismatch = got
                    .iter()
                    .zip(&want)
                    .position(|(a, b)| a.to_bits() != b.to_bits());
                let ndiff = got
                    .iter()
                    .zip(&want)
                    .filter(|(a, b)| a.to_bits() != b.to_bits())
                    .count();
                assert_eq!(
                    mismatch,
                    None,
                    "attn_nc_fa {shape:?} pv_unroll8={pv_unroll8} gqa_heads={gqa_heads}: \
                     rows=64 differs from 32 at element {mismatch:?} ({ndiff} of {} differ)",
                    got.len()
                );
            }
            let built = nc_fa_built(&rows64);
            let pv = if pv_unroll8 { "" } else { "_pvfull" };
            for ceil in [128, 256] {
                let name = format!("attn_nc_fa_hd{ceil}{pv}_g{gqa_heads}_r64");
                assert!(
                    built.contains(&name.as_str()),
                    "gqa_heads={gqa_heads}: {name} never ran: {built:?}"
                );
            }
            assert!(
                built.iter().any(|n| !n.ends_with("_r64")),
                "gqa_heads={gqa_heads}: no shape fell back to a 32-row build: {built:?}"
            );
            assert!(
                built
                    .iter()
                    .filter(|n| n.contains("hd512"))
                    .all(|n| !n.ends_with("_r64")),
                "{built:?}"
            );
            assert!(
                nc_fa_built(&rows32).iter().all(|n| !n.ends_with("_r64")),
                "a rows=32 backend ran a 64-row build"
            );
        }
    }
}

/// Which build and grid `attention_prefill_nc_fa` dispatches: the 32-row GQA build by default
/// (`attn_nc_fa.rows` 32), the `_r64` twin with the parameter at 64 — one workgroup per 32
/// rows of each of two heads instead of per 16 — and the 32-row build at 64 where no 64-row
/// tile exists (one head a workgroup, hd=512). Read from the dispatches the recorder issued,
/// not from the outputs.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn attention_prefill_nc_fa_rows_selects_the_build_and_grid() {
    if !nc_fa_rows64_fits(&VulkanBackend::new().unwrap()) {
        return;
    }
    let default = VulkanBackend::new().unwrap();
    assert_eq!(
        default.tuning().attn_nc_fa_rows,
        32,
        "attn_nc_fa.rows is not 32 by default here; unset INFR_TUNE"
    );
    assert_eq!(
        default.tuning().attn_nc_fa_gqa_heads,
        2,
        "attn_nc_fa.gqa_heads is not 2 by default here; unset INFR_TUNE"
    );
    assert!(default.tuning().attn_nc_fa_pv_unroll8);
    let dispatched = |be: &VulkanBackend, shape: NcFaShape| {
        let (q, k, v) = nc_fa_inputs(shape);
        let (_, grids) =
            crate::recorder::capture_test_grids(|| nc_fa_dispatch(be, shape, &q, &k, &v, 1));
        grids
    };
    // (q_len, kv_len, nh, nkv, hd, window, scale, ring): 4 heads per kv head, so both 2 and 4
    // heads a workgroup are taken
    let shape = (100, 300, 8, 2, 128, 0, 0.0, None);
    let rows64 = nc_fa_backend_rows(true, 2, 64);
    for (be, kernel, groups) in [
        // ceil(100 / 16 rows a head) * (8 / 2 heads) workgroups, and ceil(100 / 32) * 4
        (&default, "attn_nc_fa_hd128_g2", 28),
        (&rows64, "attn_nc_fa_hd128_g2_r64", 16),
    ] {
        assert_eq!(
            dispatched(be, shape),
            [(kernel, [groups, 1, 1])],
            "rows={}",
            be.tuning().attn_nc_fa_rows
        );
    }
    // Four heads a workgroup: 8 rows a head at 32, 16 at 64.
    assert_eq!(
        dispatched(&nc_fa_backend_rows(true, 4, 32), shape),
        [("attn_nc_fa_hd128_g4", [13 * 2, 1, 1])]
    );
    assert_eq!(
        dispatched(&nc_fa_backend_rows(true, 4, 64), shape),
        [("attn_nc_fa_hd128_g4_r64", [7 * 2, 1, 1])]
    );
    // hd 256 and the unrolled-whole P·V loop take their own twins.
    assert_eq!(
        dispatched(
            &nc_fa_backend_rows(false, 2, 64),
            (96, 288, 8, 4, 192, 0, 0.0, None)
        ),
        [("attn_nc_fa_hd256_pvfull_g2_r64", [3 * 4, 1, 1])]
    );
    // No 64-row tile: one head a workgroup (MHA narrows gqa_heads to 1) and hd=512.
    assert_eq!(
        dispatched(
            &nc_fa_backend_rows(true, 2, 64),
            (50, 130, 4, 4, 128, 0, 0.0, None)
        ),
        [("attn_nc_fa_hd128", [2 * 4, 1, 1])]
    );
    assert_eq!(
        dispatched(
            &nc_fa_backend_rows(true, 2, 64),
            (70, 200, 2, 1, 512, 0, 0.0, None)
        ),
        [("attn_nc_fa_hd512_g2", [9, 1, 1])]
    );
}

/// The two P·V loop shapes of `attn_nc_fa` sum the same products in the same order, so on one
/// device and one input they agree bit for bit, over every shape in [`NC_FA_SHAPES`] and at
/// every `attn_nc_fa.gqa_heads`: one dispatch per build, no host reference
/// (`attention_prefill_nc_fa_matches_cpu` holds both builds to it). Both sides pin
/// `attn_nc_fa.gqa_heads` and `attn_nc_fa.pv_unroll8`, so a change of either default leaves
/// the comparison as it is; it also asserts the tuning default is `pv_unroll8 = true`.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn attention_prefill_nc_fa_pv_unroll_is_bit_identical() {
    assert!(
        VulkanBackend::new().unwrap().tuning().attn_nc_fa_pv_unroll8,
        "attn_nc_fa.pv_unroll8 is off by default here; unset INFR_TUNE"
    );
    for gqa_heads in [1, 2, 4] {
        let unroll8 = nc_fa_backend(true, gqa_heads);
        let full = nc_fa_backend(false, gqa_heads);
        for &shape in NC_FA_SHAPES {
            let (q, k, v) = nc_fa_inputs(shape);
            let want = nc_fa_dispatch(&unroll8, shape, &q, &k, &v, 1).remove(0);
            let got = nc_fa_dispatch(&full, shape, &q, &k, &v, 1).remove(0);
            let mismatch = got
                .iter()
                .zip(&want)
                .position(|(a, b)| a.to_bits() != b.to_bits());
            assert_eq!(
                mismatch, None,
                "attn_nc_fa gqa_heads={gqa_heads} {shape:?}: the PV_FULL_UNROLL build \
                 differs at element {mismatch:?}"
            );
        }
        // Which builds each backend created: every head-dim ceiling ran at this GQA width,
        // each in its own loop shape and in no other.
        let g = if gqa_heads > 1 {
            format!("_g{gqa_heads}")
        } else {
            String::new()
        };
        for (be, pv) in [(&unroll8, ""), (&full, "_pvfull")] {
            let built = nc_fa_built(be);
            for ceil in [128, 256, 512] {
                let name = format!("attn_nc_fa_hd{ceil}{pv}{g}");
                assert!(
                    built.contains(&name.as_str()),
                    "gqa_heads={gqa_heads}: {name} never ran: {built:?}"
                );
            }
            assert!(
                built
                    .iter()
                    .all(|n| n.contains("_pvfull") == !pv.is_empty()),
                "gqa_heads={gqa_heads}: a build of the other loop shape ran: {built:?}"
            );
        }
    }
}

/// A key the causal, window or `kv_len` mask removes contributes exactly nothing to
/// `attn_nc_fa`'s output, so a non-finite V there leaves the row finite, as it leaves the
/// host reference (which never reads it). Planted: `+inf` and NaN rows of V inside `kv_len`
/// past some rows' causal end, NaN below a windowed row's base, and non-finite K and V rows
/// past `kv_len` (what a rewind leaves). Every row whose reference is finite must match it.
/// Runs every head-dim build in both P·V loop shapes, at every `attn_nc_fa.gqa_heads` and at
/// both `attn_nc_fa.rows` where a 64-row build exists, and checks those builds ran. The
/// one-head cases come last, so the others report first.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn attention_prefill_nc_fa_masked_nonfinite_v() {
    const SHAPES: &[NcFaShape] = &[
        (100, 300, 4, 2, 128, 0, 0.0, None),
        (100, 300, 4, 2, 128, 64, 1.0, None),
        (130, 700, 8, 2, 128, 50, 0.0, None),
        (96, 400, 8, 2, 256, 128, 1.0, None),
        (37, 211, 4, 1, 512, 48, 1.0, None),
        (100, 260, 8, 2, 128, 64, 0.0, Some(192)),
    ];
    let rows64 = nc_fa_rows64_fits(&VulkanBackend::new().unwrap());
    for pv_unroll8 in [true, false] {
        for (gqa_heads, rows) in [(2, 32), (2, 64), (4, 32), (4, 64), (1, 32)] {
            if rows == 64 && !rows64 {
                continue;
            }
            let be = nc_fa_backend_rows(pv_unroll8, gqa_heads, rows);
            for &shape in SHAPES {
                let (q_len, kv_len, nh, nkv, hd, window, scale, ring_rows) = shape;
                let pos = kv_len - q_len;
                let rw = nkv * hd;
                let (q, k, v0) = nc_fa_inputs(shape);
                for (windowed, stale) in
                    [(false, false), (false, true), (true, false), (true, true)]
                {
                    if windowed && window == 0 {
                        continue;
                    }
                    let mut v = v0.clone();
                    if windowed {
                        // Nine positions below the last row's window base: masked for the
                        // last nine rows, inside the first block their tiles walk, and live
                        // (poisoning them) for the rows from it to nine before the end.
                        plant_row(&mut v, rw, pos + q_len - window - 9, f32::NAN);
                    } else {
                        // Masked for the rows before each, live for the rows from it on.
                        plant_row(&mut v, rw, pos + q_len / 2, f32::INFINITY);
                        plant_row(&mut v, rw, pos + q_len / 4, f32::NAN);
                    }
                    let want = attn_kv_cpu(&q, &k, &v, q_len, nh, nkv, hd, pos, window, scale);
                    // A full-context cache gets 64 rows past kv_len, zero when fresh and
                    // non-finite after a rewind; a ring has no rows past it.
                    let rcap = ring_rows.unwrap_or(kv_len + 64);
                    if stale && ring_rows.is_some() {
                        continue;
                    }
                    let mut kr = vec![0f32; rcap * rw];
                    let mut vr = vec![0f32; rcap * rw];
                    for j in 0..kv_len {
                        let r = j % rcap;
                        kr[r * rw..(r + 1) * rw].copy_from_slice(&k[j * rw..(j + 1) * rw]);
                        vr[r * rw..(r + 1) * rw].copy_from_slice(&v[j * rw..(j + 1) * rw]);
                    }
                    if stale {
                        for j in kv_len..rcap {
                            let x = if j % 2 == 0 {
                                f32::NAN
                            } else {
                                f32::NEG_INFINITY
                            };
                            plant_row(&mut kr, rw, j, x);
                            plant_row(&mut vr, rw, j, x);
                        }
                    }
                    let got =
                        nc_fa_dispatch_cache(&be, shape, &q, &kr, &vr, rcap * rw, 1).remove(0);
                    let label = format!(
                        "attn_nc_fa pv_unroll8={pv_unroll8} gqa_heads={gqa_heads} rows={rows} \
                         {shape:?} windowed={windowed} stale={stale}"
                    );
                    let (compared, poisoned) =
                        finite_rows_match(&label, &got, &want, hd, nh, 5e-3, |_| false);
                    println!("{label}: {compared} slices match, {poisoned} poisoned");
                    assert!(compared > 0 && poisoned > 0, "{label}: nothing planted");
                }
            }
            let built = nc_fa_built(&be);
            let pv = if pv_unroll8 { "" } else { "_pvfull" };
            let g = if gqa_heads > 1 {
                format!("_g{gqa_heads}")
            } else {
                String::new()
            };
            for ceil in [128, 256, 512] {
                let r64 = if rows == 64 && ceil <= 256 {
                    "_r64"
                } else {
                    ""
                };
                let name = format!("attn_nc_fa_hd{ceil}{pv}{g}{r64}");
                assert!(
                    built.contains(&name.as_str()),
                    "{name} never ran: {built:?}"
                );
            }
            if rows == 64 {
                // Every GQA build up to hd 256 is a 64-row one, whatever width the layer
                // narrowed to.
                let narrow: Vec<_> = built
                    .iter()
                    .filter(|n| {
                        (n.starts_with("attn_nc_fa_hd128") || n.starts_with("attn_nc_fa_hd256"))
                            && !n.ends_with("_r64")
                    })
                    .collect();
                assert!(
                    narrow.is_empty(),
                    "32-row builds ran at rows=64: {narrow:?} of {built:?}"
                );
            }
        }
    }
}

/// Uploads `q`, `k`, `v` (from [`nc_fa_inputs`]) for one [`NcFaShape`], records `runs`
/// `attention_prefill_nc_fa` dispatches on `be` into separate outputs, and returns each output.
fn nc_fa_dispatch(
    be: &VulkanBackend,
    shape: NcFaShape,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    runs: usize,
) -> Vec<Vec<f32>> {
    let (_, kv_len, _, nkv, hd, _, _, ring_rows) = shape;
    // Build the cache buffers in RING layout: position j lives at row j % rcap, ascending j
    // so later positions overwrite recycled rows (exactly what the runner's ring writes do).
    // rcap = kv_len for the full-context configs (the modulo is an identity there).
    let rcap = ring_rows.unwrap_or(kv_len);
    let rw = nkv * hd;
    let mut kr = vec![0f32; rcap * rw];
    let mut vr = vec![0f32; rcap * rw];
    for j in 0..kv_len {
        let r = j % rcap;
        kr[r * rw..(r + 1) * rw].copy_from_slice(&k[j * rw..(j + 1) * rw]);
        vr[r * rw..(r + 1) * rw].copy_from_slice(&v[j * rw..(j + 1) * rw]);
    }
    nc_fa_dispatch_cache(be, shape, q, &kr, &vr, rcap * rw, runs)
}

/// [`nc_fa_dispatch`] over caches already in their cache layout: `kr`/`vr` hold whole cache
/// rows (position `j` at row `j % (cap / (nkv·hd))`), and may run past `kv_len`.
fn nc_fa_dispatch_cache(
    be: &VulkanBackend,
    (q_len, kv_len, nh, nkv, hd, window, scale, _): NcFaShape,
    q: &[f32],
    kr: &[f32],
    vr: &[f32],
    cap: usize,
    runs: usize,
) -> Vec<Vec<f32>> {
    let pos_offset = kv_len - q_len;
    let bq = upf16(be, q);
    let bk = upf16(be, kr);
    let bv = upf16(be, vr);
    // dst is NOT tile-padded — the kernel guards pad-row writes (no Internal requirement)
    let outs: Vec<_> = (0..runs)
        .map(|_| {
            be.alloc(q_len * nh * hd * 4, BufferUsage::Readback)
                .unwrap()
        })
        .collect();
    let rec = be.recorder().unwrap();
    for o in &outs {
        rec.attention_prefill_nc_fa(
            bq.as_ref(),
            bk.as_ref(),
            bv.as_ref(),
            o.as_ref(),
            q_len,
            kv_len,
            nh,
            nkv,
            hd,
            pos_offset,
            window,
            scale,
            cap,
        );
    }
    rec.finish().unwrap();
    outs.iter()
        .map(|o| {
            let mut bytes = vec![0u8; q_len * nh * hd * 4];
            be.download(o.as_ref(), &mut bytes).unwrap();
            bytemuck::cast_slice(&bytes).to_vec()
        })
        .collect()
}

/// Runs one [`NcFaShape`] on `be` three times over `inputs` (its [`nc_fa_inputs`]) and checks
/// the three outputs agree bit for bit and the first is within the bound of `want`, the host
/// reference over the logical (position-ordered) K/V: the ring layout must be invisible.
fn run_attn_nc_fa(
    be: &VulkanBackend,
    shape: NcFaShape,
    (q, k, v): (&[f32], &[f32], &[f32]),
    want: &[f32],
) {
    let (q_len, kv_len, nh, nkv, hd, window, _, ring_rows) = shape;
    let pv_unroll8 = be.tuning().attn_nc_fa_pv_unroll8;
    let gqa_heads = be.tuning().attn_nc_fa_gqa_heads;
    let tag = format!(
        "attn_nc_fa pv_unroll8={pv_unroll8} gqa_heads={gqa_heads} q={q_len} kv={kv_len} \
         nh={nh}/{nkv} hd={hd} win={window} ring={ring_rows:?}"
    );
    let outs = nc_fa_dispatch(be, shape, q, k, v, 3);
    let got = &outs[0];
    assert!(
        got.iter().all(|x| x.is_finite()),
        "{tag}: non-finite output"
    );
    for (run, other) in outs.iter().enumerate().skip(1) {
        let ndiff = got.iter().zip(other).filter(|(a, b)| a != b).count();
        assert_eq!(
            ndiff, 0,
            "{tag}: nondeterministic — dispatch 0 vs {run}: {ndiff} differ"
        );
    }
    let err = got
        .iter()
        .zip(want)
        .map(|(a, b)| (a - b).abs())
        .fold(0f32, infr_testkit::nan_max);
    println!("{tag} max_err={err:e}");
    assert!(err < 5e-3, "{tag}: mismatch: {err}");
}

/// The work bound cuts the non-coopmat flash prefill (`attn_nc_fa`, one workgroup per query
/// tile and head group) into ranges of its grid, each in a submit of its own, bit-identical to
/// the whole dispatch: one backend with the bound off, one with a budget and prior so small
/// that the dispatch is cut, with one head per workgroup and with GQA-shared tiles. Runs on
/// any GPU, natively and under `INFR_FORCE_WAVE64`.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn attention_prefill_nc_fa_cut_is_bit_identical() {
    let (q_len, kv_len, nh, nkv, hd) = (448, 2000, 16, 8, 128);
    let tuned = |tune: &str| {
        let mut cfg = crate::test_config();
        cfg.kernels.vulkan.force_wave64 |= infr_testkit::gpu_env::force_wave64();
        cfg.kernels.vulkan.tune = infr_core::config::tune::TuneMap {
            entries: infr_core::config::tune::parse_list(tune).expect("tune list"),
        };
        VulkanBackend::new_with(std::sync::Arc::new(cfg)).unwrap()
    };
    let synth = |n: usize, salt: usize| -> Vec<f32> {
        (0..n)
            .map(|i| (((i * 13 + salt) % 29) as f32 - 14.0) * 0.05)
            .collect()
    };
    let (q, k, v) = (
        r16(&synth(q_len * nh * hd, 1)),
        r16(&synth(kv_len * nkv * hd, 2)),
        r16(&synth(kv_len * nkv * hd, 3)),
    );
    let run = |be: &VulkanBackend| -> Vec<f32> {
        let (bq, bk, bv) = (upf16(be, &q), upf16(be, &k), upf16(be, &v));
        let out = be
            .alloc(q_len * nh * hd * 4, BufferUsage::Readback)
            .unwrap();
        let rec = be.recorder().unwrap();
        rec.attention_prefill_nc_fa(
            bq.as_ref(),
            bk.as_ref(),
            bv.as_ref(),
            out.as_ref(),
            q_len,
            kv_len,
            nh,
            nkv,
            hd,
            kv_len - q_len,
            0,
            0.0,
            kv_len * nkv * hd,
        );
        rec.finish().unwrap();
        let mut bytes = vec![0u8; q_len * nh * hd * 4];
        be.download(out.as_ref(), &mut bytes).unwrap();
        bytemuck::cast_slice(&bytes).to_vec()
    };
    // Both tilings: one head per workgroup, and GQA-shared tiles (4 narrows to the `_g2`
    // build here, two heads per kv head).
    for gqa in ["1", "4"] {
        let whole = tuned(&format!("submit.budget_ms=0,attn_nc_fa.gqa_heads={gqa}"));
        let want = run(&whole);
        assert_eq!(whole.work_splits(), 0);
        let cut = tuned(&format!(
            "submit.budget_ms=1,submit.prior_gflops=1,attn_nc_fa.gqa_heads={gqa}"
        ));
        let got = run(&cut);
        println!(
            "attn_nc_fa gqa_heads={gqa} cut: {} dispatch(es) cut, {} submit(s) opened",
            cut.work_splits(),
            cut.segment_cuts().work
        );
        assert_eq!(cut.split_kernels().len(), 1, "{:?}", cut.split_kernels());
        assert!(cut.segment_cuts().work > 0, "the ranges shared one submit");
        let mismatch = got
            .iter()
            .zip(&want)
            .position(|(a, b)| a.to_bits() != b.to_bits());
        assert_eq!(
            mismatch, None,
            "cut attn_nc_fa gqa_heads={gqa} differs at element {mismatch:?}"
        );
    }
}

/// A recording that has already failed submits nothing more, also where the work bound cuts a
/// later dispatch into ranges that would each get a submit of their own.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn a_failed_recording_is_not_submitted_by_a_work_cut() {
    let (q_len, kv_len, nh, nkv, hd) = (448, 2000, 16, 8, 128);
    let mut cfg = crate::test_config();
    cfg.kernels.vulkan.tune = infr_core::config::tune::TuneMap {
        entries: infr_core::config::tune::parse_list("submit.budget_ms=1,submit.prior_gflops=1")
            .expect("tune list"),
    };
    let be = VulkanBackend::new_with(std::sync::Arc::new(cfg)).unwrap();
    let q = upf16(&be, &vec![0.5; q_len * nh * hd]);
    let kv = upf16(&be, &vec![0.5; kv_len * nkv * hd]);
    let out = be
        .alloc(q_len * nh * hd * 4, BufferUsage::Activations)
        .unwrap();
    let rec = be.recorder().unwrap();
    crate::TEST_KERNEL_FAIL.with(|k| k.set(Some("scale")));
    rec.scale(out.as_ref(), 2.0, 64);
    crate::TEST_KERNEL_FAIL.with(|k| k.set(None));
    rec.attention_prefill_nc_fa(
        q.as_ref(),
        kv.as_ref(),
        kv.as_ref(),
        out.as_ref(),
        q_len,
        kv_len,
        nh,
        nkv,
        hd,
        kv_len - q_len,
        0,
        0.0,
        kv_len * nkv * hd,
    );
    let why = rec.finish().expect_err("the recording failed").to_string();
    assert!(why.contains("\"scale\""), "{why}");
    assert!(be.work_splits() > 0, "no dispatch was cut");
    assert_eq!(
        be.segment_cuts().work,
        0,
        "a failed recording was submitted"
    );
}

/// A dispatch cut into ranges binds again in each new command buffer. A descriptor set that
/// cannot be allocated there fails the recording.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn a_failed_descriptor_set_allocation_at_a_work_cut_fails_the_recording() {
    let (q_len, kv_len, nh, nkv, hd) = (448, 2000, 16, 8, 128);
    let mut cfg = crate::test_config();
    cfg.kernels.vulkan.push_desc = false;
    cfg.kernels.vulkan.tune = infr_core::config::tune::TuneMap {
        entries: infr_core::config::tune::parse_list("submit.budget_ms=1,submit.prior_gflops=1")
            .expect("tune list"),
    };
    let be = VulkanBackend::new_with(std::sync::Arc::new(cfg)).unwrap();
    let q = upf16(&be, &vec![0.5; q_len * nh * hd]);
    let kv = upf16(&be, &vec![0.5; kv_len * nkv * hd]);
    let out = be
        .alloc(q_len * nh * hd * 4, BufferUsage::Activations)
        .unwrap();
    let rec = be.recorder().unwrap();
    // The dispatch's own set, and none for the buffer its second range opens.
    crate::TEST_DESC_SETS_LEFT.with(|n| n.set(Some(1)));
    rec.attention_prefill_nc_fa(
        q.as_ref(),
        kv.as_ref(),
        kv.as_ref(),
        out.as_ref(),
        q_len,
        kv_len,
        nh,
        nkv,
        hd,
        kv_len - q_len,
        0,
        0.0,
        kv_len * nkv * hd,
    );
    crate::TEST_DESC_SETS_LEFT.with(|n| n.set(None));
    let why = rec.finish().expect_err("the recording failed").to_string();
    assert!(why.contains("descriptor set"), "{why}");
    assert!(be.segment_cuts().work > 0, "no range opened a new buffer");
}

/// A `DISPATCH_BASE` twin pipeline build that fails when a dispatch is cut records the error
/// without submitting or leaking transient pools, and leaves the backend able to cut the next
/// recording cleanly.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn a_failed_dispatch_base_twin_build_at_a_work_cut_fails_the_recording() {
    let (q_len, kv_len, nh, nkv, hd) = (448, 2000, 16, 8, 128);
    let mut cfg = crate::test_config();
    cfg.kernels.vulkan.push_desc = false;
    cfg.prof.ops = true;
    cfg.kernels.vulkan.tune = infr_core::config::tune::TuneMap {
        entries: infr_core::config::tune::parse_list("submit.budget_ms=1,submit.prior_gflops=1")
            .expect("tune list"),
    };
    let Some(be) =
        infr_testkit::gpu_or_skip_noted(VulkanBackend::new_with(std::sync::Arc::new(cfg)))
    else {
        return; // no GPU — self-skip
    };
    let q = upf16(&be, &vec![0.5; q_len * nh * hd]);
    let kv = upf16(&be, &vec![0.5; kv_len * nkv * hd]);
    let out = be
        .alloc(q_len * nh * hd * 4, BufferUsage::Activations)
        .unwrap();
    let before_freed = crate::TEST_TRANSIENTS_FREED.with(std::cell::Cell::get);

    let rec = be.recorder().unwrap();
    let fail = crate::TwinBuildFailGuard::set();
    rec.attention_prefill_nc_fa(
        q.as_ref(),
        kv.as_ref(),
        kv.as_ref(),
        out.as_ref(),
        q_len,
        kv_len,
        nh,
        nkv,
        hd,
        kv_len - q_len,
        0,
        0.0,
        kv_len * nkv * hd,
    );
    drop(fail);

    let why = rec
        .finish()
        .expect_err("a failed twin build must fail the recording")
        .to_string();
    assert!(
        why.contains("DISPATCH_BASE twin of kernel"),
        "unexpected error: {why}"
    );
    assert_eq!(be.work_splits(), 0, "a failed twin build must not split");
    assert_eq!(
        be.segment_cuts().work,
        0,
        "a failed twin build must not submit"
    );
    assert_eq!(
        crate::TEST_TRANSIENTS_FREED.with(std::cell::Cell::get),
        before_freed + 1,
        "transient pools must be freed on twin-build failure"
    );
    assert_eq!(
        be.shared.cmd_pools.idle(),
        be.shared.cmd_pools.live(),
        "command buffer leaked on twin-build failure"
    );

    let rec = be.recorder().unwrap();
    rec.attention_prefill_nc_fa(
        q.as_ref(),
        kv.as_ref(),
        kv.as_ref(),
        out.as_ref(),
        q_len,
        kv_len,
        nh,
        nkv,
        hd,
        kv_len - q_len,
        0,
        0.0,
        kv_len * nkv * hd,
    );
    rec.finish()
        .expect("the next recording must build its twin and run");
    assert!(be.work_splits() > 0, "the recovery dispatch was not cut");
    assert!(
        be.segment_cuts().work > 0,
        "the recovery dispatch did not submit work cuts"
    );
    assert_eq!(be.shared.cmd_pools.idle(), be.shared.cmd_pools.live());
}

/// One `attn_nc_fa` microbenchmark cell: `(label, rows, kv_len, nh, nkv, hd, window, ring
/// rows)`; the query rows sit at the end of the context (`pos = kv_len - rows`).
type NcFaBenchCell = (
    &'static str,
    usize,
    usize,
    usize,
    usize,
    usize,
    usize,
    Option<usize>,
);

/// The `attn_nc_fa` microbenchmark's cells: each model shape at a shallow, an 8K-deep and a
/// 32K-deep context, 512 query rows (one prefill ubatch), and the attention of a 512-token prompt
/// behind 16384 tokens. The windowed shape reads a ring
/// cache sized as the runner sizes it (window plus ubatch, rounded up to 64 rows).
const NC_FA_BENCH_CELLS: &[NcFaBenchCell] = &[
    ("qwen3-1.7b nh16/8 hd128", 512, 512, 16, 8, 128, 0, None),
    ("qwen3-1.7b nh16/8 hd128", 512, 8192, 16, 8, 128, 0, None),
    ("qwen3-1.7b nh16/8 hd128", 512, 32768, 16, 8, 128, 0, None),
    ("qwen3-1.7b nh16/8 hd128", 512, 16896, 16, 8, 128, 0, None),
    ("gemma3-1b nh4/1 hd256", 512, 16896, 4, 1, 256, 0, None),
    (
        "gemma3-1b nh4/1 hd256",
        512,
        16896,
        4,
        1,
        256,
        512,
        Some(1024),
    ),
    ("qwen3-8b nh32/8 hd128", 512, 512, 32, 8, 128, 0, None),
    ("qwen3-8b nh32/8 hd128", 512, 8192, 32, 8, 128, 0, None),
    ("qwen3-8b nh32/8 hd128", 512, 32768, 32, 8, 128, 0, None),
    ("gemma-swa nh16/8 hd256", 512, 512, 16, 8, 256, 1024, None),
    (
        "gemma-swa nh16/8 hd256",
        512,
        8192,
        16,
        8,
        256,
        1024,
        Some(1536),
    ),
    (
        "gemma-swa nh16/8 hd256",
        512,
        32768,
        16,
        8,
        256,
        1024,
        Some(1536),
    ),
];

/// An ESTIMATED fp32 FMA peak of `be`'s device in GFLOP/s, or `None` when it cannot be
/// derived: compute units × 64 lanes × 2 FLOPs × the highest shader clock the kernel driver
/// lists. Single-issue: it does not count RDNA3/RDNA4 dual issue. Vulkan reports no clock, so
/// this reads Linux amdgpu's `pp_dpm_sclk` of the one DRM card whose PCI vendor and device
/// ids match the Vulkan device's (two matching cards, another OS or another driver: `None`).
fn nc_fa_bench_peak_estimate(be: &VulkanBackend) -> Option<f64> {
    let cu = be.caps().compute_units;
    if cu == 0 {
        return None;
    }
    // SAFETY: the backend owns a live instance and physical device for its whole lifetime.
    let props = unsafe {
        be.shared
            .instance
            .get_physical_device_properties(be.shared.physical_device)
    };
    let hex = |p: &std::path::Path| -> Option<u32> {
        let s = std::fs::read_to_string(p).ok()?;
        u32::from_str_radix(s.trim().trim_start_matches("0x"), 16).ok()
    };
    let mut clocks = Vec::new();
    for card in std::fs::read_dir("/sys/class/drm").ok()?.flatten() {
        let name = card.file_name().to_string_lossy().into_owned();
        if !name.starts_with("card") || name.contains('-') {
            continue;
        }
        let dev = card.path().join("device");
        if hex(&dev.join("vendor")) != Some(props.vendor_id)
            || hex(&dev.join("device")) != Some(props.device_id)
        {
            continue;
        }
        let sclk = std::fs::read_to_string(dev.join("pp_dpm_sclk")).ok()?;
        let mhz = sclk
            .lines()
            .filter_map(|l| {
                let v = l.split(':').nth(1)?.trim();
                v.split("Mhz").next()?.trim().parse::<f64>().ok()
            })
            .fold(0f64, f64::max);
        clocks.push(mhz);
    }
    match clocks[..] {
        [mhz] if mhz > 0.0 => Some(f64::from(cu) * 64.0 * 2.0 * mhz / 1e3),
        _ => None,
    }
}

/// Times `attention_prefill_nc_fa` on [`NC_FA_BENCH_CELLS`] and prints, per cell, the median
/// wall time of one dispatch in its own submit (after a warm-up dispatch) and two rates: one
/// over the recorder's `work_next` count, `4 · rows · kv_len · hd · nh`, which counts the keys
/// the causal and window masks leave dead as well, and one over the live keys alone, given as
/// a fraction of an ESTIMATED device peak ([`nc_fa_bench_peak_estimate`]). The wall time
/// covers creating the recorder, recording, submitting and waiting on the fence as well as
/// the kernel, a fixed cost that weighs most on the shallow cells. The work bound is off
/// (`submit.budget_ms = 0`) so each dispatch runs whole; other tuning comes from the
/// environment (`INFR_TUNE`), which is how two builds are compared. Where `attn_flash_cm8` takes
/// the cell (`attn_flash.cm8`), it is timed as well, with how many times faster it is. A
/// measurement, not a check: it asserts nothing.
#[test]
#[ignore = "requires a Vulkan GPU; a microbenchmark"]
fn attention_prefill_nc_fa_bench() {
    if infr_testkit::measurement_only() {
        return;
    }
    let cfg = infr_testkit::gpu_env::env_config_with_tune(&[("submit.budget_ms", "0")]);
    let be = VulkanBackend::new_with(std::sync::Arc::new(cfg)).unwrap();
    let peak = nc_fa_bench_peak_estimate(&be);
    println!(
        "attn_nc_fa bench on {} ({} CU), pv_unroll8={} gqa_heads={}; peak ESTIMATE {}",
        be.caps().name,
        be.caps().compute_units,
        be.tuning().attn_nc_fa_pv_unroll8,
        be.tuning().attn_nc_fa_gqa_heads,
        match peak {
            Some(p) => format!("{p:.0} GFLOP/s (CU x 64 lanes x 2 x max sclk, single-issue)"),
            None => "unknown".to_string(),
        }
    );
    println!(
        "ms: wall time of record + submit + fence wait for one dispatch (host overhead \
         included); first rate: 4*rows*kv_len*hd*nh FLOPs (counts masked-dead keys); live \
         keys: 4*hd*nh per attended key; median of the timed runs"
    );
    for &(label, rows, kv_len, nh, nkv, hd, window, ring_rows) in NC_FA_BENCH_CELLS {
        let rcap = ring_rows.unwrap_or(kv_len);
        let synth = |n: usize, salt: usize| -> Vec<f32> {
            (0..n)
                .map(|i| (((i * 13 + salt) % 29) as f32 - 14.0) * 0.05)
                .collect()
        };
        let up = |v: &[f32], usage| {
            let bits: Vec<u16> = v
                .iter()
                .map(|&x| half::f16::from_f32(x).to_bits())
                .collect();
            let b = be.alloc(bits.len() * 2, usage).unwrap();
            be.upload(b.as_ref(), bytemuck::cast_slice(&bits)).unwrap();
            b
        };
        let bq = up(&synth(rows * nh * hd, 1), BufferUsage::Activations);
        let bk = up(&synth(rcap * nkv * hd, 2), BufferUsage::KvCache);
        let bv = up(&synth(rcap * nkv * hd, 3), BufferUsage::KvCache);
        let out = be
            .alloc(rows * nh * hd * 4, BufferUsage::Activations)
            .unwrap();
        let time = |cm8: bool| {
            let once = || {
                let rec = be.recorder().unwrap();
                let t0 = std::time::Instant::now();
                if cm8 {
                    rec.attention_prefill_cm8(
                        bq.as_ref(),
                        bk.as_ref(),
                        bv.as_ref(),
                        out.as_ref(),
                        rows,
                        kv_len,
                        nh,
                        nkv,
                        hd,
                        kv_len - rows,
                        window,
                        0.0,
                        rcap * nkv * hd,
                    );
                } else {
                    rec.attention_prefill_nc_fa(
                        bq.as_ref(),
                        bk.as_ref(),
                        bv.as_ref(),
                        out.as_ref(),
                        rows,
                        kv_len,
                        nh,
                        nkv,
                        hd,
                        kv_len - rows,
                        window,
                        0.0,
                        rcap * nkv * hd,
                    );
                }
                rec.finish().unwrap();
                t0.elapsed().as_secs_f64() * 1e3
            };
            once();
            let runs = if kv_len >= 32768 { 3 } else { 5 };
            let mut ms: Vec<f64> = (0..runs).map(|_| once()).collect();
            ms.sort_by(f64::total_cmp);
            (ms[runs / 2], ms)
        };
        let (med, ms) = time(false);
        let gflop = 4.0 * (rows * kv_len * hd * nh) as f64 / 1e9;
        let rate = gflop / (med / 1e3);
        // The keys each row attends to (causal end, window base), for a rate a windowed cell
        // can be compared by.
        let live: usize = (kv_len - rows..kv_len)
            .map(|p| {
                if window > 0 {
                    (p + 1).min(window)
                } else {
                    p + 1
                }
            })
            .sum();
        let live_rate = 4.0 * (live * hd * nh) as f64 / 1e9 / (med / 1e3);
        println!(
            "{label:<24} rows {rows:>4} kv {kv_len:>5} pos {:>5}: {med:>9.2} ms  \
             {rate:>7.1} GFLOP/s  live keys {live_rate:>6.1} GFLOP/s {}  (runs {ms:.2?})",
            kv_len - rows,
            match peak {
                Some(p) => format!("{:>5.1}% of est. peak", 100.0 * live_rate / p),
                None => "peak unknown".to_string(),
            },
        );
        if be.attn_cm8_takes(nh, nkv, hd) {
            let (matrix, ms) = time(true);
            println!(
                "{:<24} attn_flash_cm8: {matrix:>9.2} ms, {:.2}x  (runs {ms:.2?})",
                "",
                med / matrix
            );
        }
    }
}

/// One canvas-mask (`AttnMask::Canvas`) bidirectional `attn_nc_fa` launch: `(rows, kv_len, nh,
/// nkv, hd)`; the query rows are the canvas rows at the end of the context.
type CanvasShape = (usize, usize, usize, usize, usize);

/// Uploads `q`/`k`/`v` f16 for one [`CanvasShape`], records one bidirectional `attn_nc_fa`
/// dispatch on `be` under `mask_type`/`mask_param`, and returns the f32 output.
fn nc_fa_bidir_dispatch(
    be: &VulkanBackend,
    (rows, kv_len, nh, nkv, hd): CanvasShape,
    mask_type: u32,
    mask_param: u32,
) -> Vec<f32> {
    let synth = |n: usize, salt: usize| -> Vec<f32> {
        (0..n)
            .map(|i| (((i * 13 + salt) % 29) as f32 - 14.0) * 0.05)
            .collect()
    };
    let (q, k, v) = (
        r16(&synth(rows * nh * hd, 1)),
        r16(&synth(kv_len * nkv * hd, 2)),
        r16(&synth(kv_len * nkv * hd, 3)),
    );
    let (bq, bk, bv) = (upf16(be, &q), upf16(be, &k), upf16(be, &v));
    let out = be.alloc(rows * nh * hd * 4, BufferUsage::Readback).unwrap();
    let rec = be.recorder().unwrap();
    rec.attention_prefill_nc_fa_bidir_impl(
        bq.as_ref(),
        bk.as_ref(),
        bv.as_ref(),
        out.as_ref(),
        rows,
        kv_len,
        nh,
        nkv,
        hd,
        kv_len - rows,
        mask_type,
        mask_param,
        1.0,
        kv_len * nkv * hd,
    );
    rec.finish().unwrap();
    let mut bytes = vec![0u8; rows * nh * hd * 4];
    be.download(out.as_ref(), &mut bytes).unwrap();
    bytemuck::cast_slice(&bytes).to_vec()
}

/// A backend whose tuning forces `attn_nc_fa.canvas_tile` to `tile`.
fn nc_fa_bidir_backend(tile: bool) -> VulkanBackend {
    let cfg = infr_testkit::gpu_env::env_config_with_tune(&[(
        "attn_nc_fa.canvas_tile",
        if tile { "true" } else { "false" },
    )]);
    let be = VulkanBackend::new_with(std::sync::Arc::new(cfg)).unwrap();
    assert_eq!(be.tuning().attn_nc_fa_canvas_tile, tile);
    be
}

/// The tiled Canvas bidirectional `attn_nc_fa` build (`_r32` over hd 512) shares one staged K/V
/// stream over the tile's rows without changing any row's sums, so on one device and one input it
/// agrees with the base tile bit for bit, over canvas shapes with partial tiles, `lo` offsets and
/// shallow-to-deep kv lengths; the hd=256 canvas layers keep their base tile. It also checks which
/// builds each backend ran, and that a non-Canvas bidirectional mask keeps the base build with
/// the tile on.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn attention_prefill_nc_fa_bidir_tiled_is_bit_identical() {
    let base = nc_fa_bidir_backend(false);
    let tiled = nc_fa_bidir_backend(true);
    const SHAPES: &[CanvasShape] = &[
        (256, 264, 16, 2, 512),
        (256, 520, 16, 2, 512),
        (256, 1024, 16, 2, 512),
        (256, 4096, 16, 2, 512),
        (64, 264, 16, 2, 512),
        (100, 300, 8, 2, 512),
        // The hd=256 layers have no tiled build and keep the base tile with the switch on.
        (256, 264, 16, 8, 256),
        (256, 520, 16, 8, 256),
    ];
    for &shape in SHAPES {
        let (rows, kv_len, ..) = shape;
        for lo in [0, (kv_len - rows) / 2] {
            let want = nc_fa_bidir_dispatch(&base, shape, 0, lo as u32);
            let got = nc_fa_bidir_dispatch(&tiled, shape, 0, lo as u32);
            let mismatch = got
                .iter()
                .zip(&want)
                .position(|(a, b)| a.to_bits() != b.to_bits());
            let ndiff = got
                .iter()
                .zip(&want)
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            assert_eq!(
                mismatch,
                None,
                "attn_nc_fa_bidir {shape:?} lo {lo}: the tiled build differs from the base at \
                 element {mismatch:?} ({ndiff} of {} differ)",
                got.len()
            );
        }
    }
    let built = nc_fa_built(&tiled);
    assert!(
        built.contains(&"attn_nc_fa_bidir_hd512_r32"),
        "tiled backend: the _r32 build never ran: {built:?}"
    );
    assert!(
        built.contains(&"attn_nc_fa_bidir_hd256"),
        "tiled backend: the hd=256 layers did not run their base build: {built:?}"
    );
    assert!(
        built.iter().all(|n| !n.ends_with("_r64")),
        "tiled backend ran an unexpected build: {built:?}"
    );
    let base_built = nc_fa_built(&base);
    assert!(
        base_built
            .iter()
            .all(|n| !n.ends_with("_r64") && !n.ends_with("_r32")),
        "the base backend ran a tiled build: {base_built:?}"
    );
    // Every non-Canvas bidirectional mask keeps the base build with the tile switch on.
    for (shape, base_name) in [
        ((256, 520, 16, 8, 256), "attn_nc_fa_bidir_hd256"),
        ((256, 520, 16, 2, 512), "attn_nc_fa_bidir_hd512"),
    ] {
        let fresh = nc_fa_bidir_backend(true);
        for (mask_type, mask_param) in [(1u32, 16u32), (2, 8.0f32.to_bits()), (3, 16)] {
            nc_fa_bidir_dispatch(&fresh, shape, mask_type, mask_param);
        }
        assert_eq!(
            nc_fa_built(&fresh),
            [base_name],
            "{shape:?}: a non-Canvas bidirectional mask took a tiled build"
        );
    }
}

/// Which build and grid a bidirectional `attn_nc_fa` launch dispatches: the Canvas tile switch
/// picks the tiled `_r32` build, twice the rows a workgroup, for hd 257..=512 (halving the
/// workgroups), while a partial tile, a non-Canvas mask and head dims without a tiled build keep
/// the base build. Read from the dispatches the recorder issued.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn attention_prefill_nc_fa_bidir_tile_takes_the_canvas_gate() {
    let be = nc_fa_bidir_backend(true);
    let dispatched = |shape: CanvasShape, mask_type: u32, mask_param: u32| {
        let (_, grids) = crate::recorder::capture_test_grids(|| {
            nc_fa_bidir_dispatch(&be, shape, mask_type, mask_param)
        });
        grids
    };
    // hd=256 has no tiled build: base 32-row tiles = ceil(256/32)*16 = 128 workgroups at any
    // depth.
    for kv_len in [264, 520, 1024] {
        assert_eq!(
            dispatched((256, kv_len, 16, 8, 256), 0, 0),
            [("attn_nc_fa_bidir_hd256", [128, 1, 1])]
        );
    }
    // hd=512: base 16-row tiles = ceil(256/16)*16 = 256 workgroups; tiled 32-row = 8*16 = 128.
    assert_eq!(
        dispatched((256, 264, 16, 2, 512), 0, 0),
        [("attn_nc_fa_bidir_hd512_r32", [128, 1, 1])]
    );
    assert_eq!(
        dispatched((256, 520, 16, 2, 512), 0, 0),
        [("attn_nc_fa_bidir_hd512_r32", [128, 1, 1])]
    );
    // A non-Canvas mask, fewer rows than a tiled tile, and a head dim with no tiled build keep
    // the base tile.
    assert_eq!(
        dispatched((256, 520, 16, 2, 512), 1, 16),
        [("attn_nc_fa_bidir_hd512", [256, 1, 1])]
    );
    assert_eq!(
        dispatched((256, 520, 16, 8, 256), 1, 16),
        [("attn_nc_fa_bidir_hd256", [128, 1, 1])]
    );
    assert_eq!(
        dispatched((31, 520, 8, 2, 512), 0, 0),
        [("attn_nc_fa_bidir_hd512", [16, 1, 1])]
    );
    assert_eq!(
        dispatched((256, 1024, 8, 4, 128), 0, 0),
        [("attn_nc_fa_bidir_hd128", [64, 1, 1])]
    );
}

/// One `attn_nc_fa_bidir` microbenchmark cell: `(label, rows, kv_len, nh, nkv, hd, lo)`; the
/// canvas rows sit at the end of the context (`pos = kv_len - rows`) under the Canvas mask
/// over `[lo, kv_len)`.
type NcFaBidirBenchCell = (&'static str, usize, usize, usize, usize, usize, usize);

/// The bidirectional microbenchmark's cells: the DiffusionGemma canvas shapes (256 canvas rows,
/// 16 query heads; the sliding-window layers hd=256 over 8 KV heads, the global layers hd=512
/// over 2) at a shallow prompt (`P = 8`), a grown context and the deep global span, plus a
/// sliding-window layer at depth (window 1024, prompt 3840).
const NC_FA_BIDIR_BENCH_CELLS: &[NcFaBidirBenchCell] = &[
    ("dg-swa hd256 kv264", 256, 264, 16, 8, 256, 0),
    ("dg-swa hd256 kv520", 256, 520, 16, 8, 256, 0),
    ("dg-swa hd256 kv1024", 256, 1024, 16, 8, 256, 0),
    ("dg-swa hd256 kv4096 lo2817", 256, 4096, 16, 8, 256, 2817),
    ("dg-global hd512 kv264", 256, 264, 16, 2, 512, 0),
    ("dg-global hd512 kv520", 256, 520, 16, 2, 512, 0),
    ("dg-global hd512 kv1024", 256, 1024, 16, 2, 512, 0),
    ("dg-global hd512 kv4096", 256, 4096, 16, 2, 512, 0),
];

/// Times `attention_prefill_nc_fa_bidir_impl` on [`NC_FA_BIDIR_BENCH_CELLS`] and prints, per
/// cell, the median GPU segment time and wall time of one dispatch (after a warm-up dispatch) and
/// the rate over the live keys `[lo, kv_len)`. The GPU figure is the segment's opening-to-closing
/// timestamp interval, so it is the kernel without the host record, submit or fence cost; the wall
/// figure covers creating the recorder, recording, submitting and waiting on the fence. The work
/// bound is off (`submit.budget_ms = 0`) so the dispatch runs whole; other tuning comes from the
/// environment (`INFR_TUNE`), which is how two builds are compared. A measurement, not a check: it
/// asserts nothing.
#[test]
#[ignore = "requires a Vulkan GPU; a microbenchmark"]
fn attention_prefill_nc_fa_bidir_bench() {
    if infr_testkit::measurement_only() {
        return;
    }
    let cfg = infr_testkit::gpu_env::env_config_with_tune(&[("submit.budget_ms", "0")]);
    let be = VulkanBackend::new_with(std::sync::Arc::new(cfg)).unwrap();
    println!(
        "attn_nc_fa_bidir bench on {} ({} CU), canvas_tile={}",
        be.caps().name,
        be.caps().compute_units,
        be.tuning().attn_nc_fa_canvas_tile,
    );
    println!(
        "ms: one dispatch in its own submit; gpu = segment GPU time (the kernel), wall = record + \
         submit + fence wait; rate: 4 * rows * live_keys * hd * nh FLOPs over gpu; median of the \
         timed runs"
    );
    for &(label, rows, kv_len, nh, nkv, hd, lo) in NC_FA_BIDIR_BENCH_CELLS {
        let synth = |n: usize, salt: usize| -> Vec<f32> {
            (0..n)
                .map(|i| (((i * 13 + salt) % 29) as f32 - 14.0) * 0.05)
                .collect()
        };
        let bits = |v: &[f32]| -> Vec<u16> {
            v.iter()
                .map(|&x| half::f16::from_f32(x).to_bits())
                .collect()
        };
        let up = |v: &[u16], usage| {
            let b = be.alloc(v.len() * 2, usage).unwrap();
            be.upload(b.as_ref(), bytemuck::cast_slice(v)).unwrap();
            b
        };
        let bq = up(&bits(&synth(rows * nh * hd, 1)), BufferUsage::Activations);
        let bk = up(&bits(&synth(kv_len * nkv * hd, 2)), BufferUsage::KvCache);
        let bv = up(&bits(&synth(kv_len * nkv * hd, 3)), BufferUsage::KvCache);
        let out = be
            .alloc(rows * nh * hd * 4, BufferUsage::Activations)
            .unwrap();
        let once = || -> (f64, f64) {
            let rec = be.recorder().unwrap();
            let t0 = std::time::Instant::now();
            rec.attention_prefill_nc_fa_bidir_impl(
                bq.as_ref(),
                bk.as_ref(),
                bv.as_ref(),
                out.as_ref(),
                rows,
                kv_len,
                nh,
                nkv,
                hd,
                kv_len - rows,
                0,
                lo as u32,
                0.0,
                kv_len * nkv * hd,
            );
            let gpu = rec.finish_timed().unwrap();
            let wall = t0.elapsed().as_secs_f64() * 1e3;
            // A queue family without timestamps reports no GPU figure; the wall time then stands
            // in for it.
            let gpu = gpu.map_or(wall, |ns| ns as f64 / 1e6);
            (wall, gpu)
        };
        once();
        let mut runs: Vec<(f64, f64)> = (0..5).map(|_| once()).collect();
        runs.sort_by(|a, b| a.1.total_cmp(&b.1));
        let (wall, gpu) = runs[2];
        let live = kv_len - lo;
        let gflop = 4.0 * (rows * live * hd * nh) as f64 / 1e9;
        let rate = gflop / (gpu / 1e3);
        println!(
            "{label:<28} rows {rows:>4} kv {kv_len:>5} lo {lo:>5}: gpu {gpu:>7.3} ms  \
             wall {wall:>7.3} ms  {rate:>7.1} GFLOP/s  (gpu runs {:.3?})",
            runs.iter().map(|r| r.1).collect::<Vec<_>>()
        );
    }
}
